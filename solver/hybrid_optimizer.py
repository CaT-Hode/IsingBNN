import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from models.bnn import BinaryConv2d, BinaryLinear
from solver.quantization import augment_couplings, quantize_augmented_couplings


@dataclass(frozen=True, slots=True)
class BinaryLayerUpdate:
    name: str
    old_weight: torch.Tensor
    new_weight: torch.Tensor


@dataclass(frozen=True, slots=True)
class BinaryUpdateSnapshot:
    stage: str
    layers: tuple[BinaryLayerUpdate, ...]


def _dynamo_disable(function):
    dynamo = getattr(torch, "_dynamo", None)
    disable = getattr(dynamo, "disable", None)
    if callable(disable):
        return disable(function)
    return function


class DynamicTargetQUBOOptimizer:
    """
    Hybrid Quantum-Classical Optimizer using Dynamic Target-QUBO.
    
    GPU-Accelerated Critical Path:
    1. Gram matrix J = X^T X computed entirely on GPU
    2. All K bias vectors h_k assembled as a single [K, N] tensor on GPU
    3. Ising solver runs all K problems as one batched GPU operation
    4. No CPU/numpy transfers until final weight injection
    """
    def __init__(
        self,
        model,
        ising_solver,
        eta=0.1,
        gamma=0.0,
        target_ema_decay=0.99,
        target_rms_floor=1e-8,
        target_step_rms_max=0.25,
        stage_wise=True,
        force_scale_mode="theoretical_bound",
        diagnostics=False,
        diagnostics_interval=1,
        int_mac_diagnostics=False,
        int_mac_diagnostics_interval=1,
        int_mac_force_multiplier=-2.0,
        int_mac_beta_multiplier=1.0,
        coupling_quant_method="none",
        coupling_quant_bits=8,
        accumulator_bits: int = 0,
        accumulator_mu: float = 0.25,
        accumulator_deadzone: float = 0.25,
    ):
        self.model = model
        self.ising_solver = ising_solver
        self.eta = eta
        self.schedule_epoch = 0
        self.gamma = float(0.0 if gamma is None else gamma)
        if self.gamma < 0.0:
            raise ValueError("gamma must be non-negative")
        if accumulator_bits not in {0, 4}:
            raise ValueError("accumulator_bits must be 0 or 4")
        self.accumulator_bits = int(accumulator_bits)
        self.accumulator_mu = float(accumulator_mu)
        if not math.isfinite(self.accumulator_mu) or self.accumulator_mu < 0.0:
            raise ValueError("accumulator_mu must be finite and non-negative")
        self.accumulator_deadzone = float(accumulator_deadzone)
        if not math.isfinite(self.accumulator_deadzone) or not 0.0 <= self.accumulator_deadzone < 1.0:
            raise ValueError("accumulator_deadzone must be finite and in [0, 1)")
        self._accumulators = {}
        self.target_ema_decay = float(target_ema_decay)
        if not 0.0 <= self.target_ema_decay < 1.0:
            raise ValueError("target_ema_decay must be in [0, 1)")
        self.target_rms_floor = float(target_rms_floor)
        if not math.isfinite(self.target_rms_floor) or self.target_rms_floor < 0.0:
            raise ValueError("target_rms_floor must be finite and non-negative")
        self.target_step_rms_max = None if target_step_rms_max is None else float(target_step_rms_max)
        if self.target_step_rms_max is not None and (
            not math.isfinite(self.target_step_rms_max) or self.target_step_rms_max <= 0.0
        ):
            raise ValueError("target_step_rms_max must be finite and positive, or None")
        self._target_second_moment = {}
        self._target_rms_diagnostics = {}
        self.stage_wise = bool(stage_wise)
        self.force_scale_mode = force_scale_mode
        self.diagnostics = diagnostics
        self.diagnostics_interval = max(1, int(diagnostics_interval))
        self.int_mac_diagnostics = int_mac_diagnostics
        self.int_mac_diagnostics_interval = max(1, int(int_mac_diagnostics_interval))
        self.int_mac_force_multiplier = float(int_mac_force_multiplier)
        self.int_mac_beta_multiplier = float(int_mac_beta_multiplier)
        self.coupling_quant_method = coupling_quant_method
        self.coupling_quant_bits = coupling_quant_bits
        self._diagnostic_step_index = 0
        self._int_mac_step_index = 0
        self._diagnostic_epoch = {}
        self._int_mac_epoch = {}
        self._quantization_epoch = {}
        self._compute_epoch = {}
        self.record = {}
        self.layer_force_scales = {}
        self.layer_effective_gammas = {}
        self._layer_stages = self._build_layer_stages()
        ordered_stages = tuple(dict.fromkeys(self._layer_stages.values()))
        self.stage_names = ordered_stages if self.stage_wise else ("all",)
        self._stage_index = 0
        self.stage_update_counts = {stage: 0 for stage in self.stage_names}
        
        self._register_hooks()

    def _register_hooks(self):
        for name, module in self._iter_binary_modules():
            module.register_forward_hook(self._get_forward_hook(name))
            module.register_full_backward_hook(self._get_backward_hook(name))

    def _iter_binary_modules(self):
        for name, module in self.model.named_modules():
            if isinstance(module, (BinaryConv2d, BinaryLinear)):
                yield name, module

    def _build_layer_stages(self):
        stages = {}
        for name, _module in self._iter_binary_modules():
            stages[name] = name.split(".", 1)[0]
        return stages

    @property
    def active_stage(self):
        return self.stage_names[self._stage_index]

    def _state_controls(self):
        return {
            "gamma": self.gamma,
            "target_ema_decay": self.target_ema_decay,
            "target_rms_floor": self.target_rms_floor,
            "target_step_rms_max": self.target_step_rms_max,
            "stage_wise": self.stage_wise,
            "force_scale_mode": self.force_scale_mode,
            "coupling_quant_method": self.coupling_quant_method,
            "coupling_quant_bits": self.coupling_quant_bits,
            "accumulator_bits": self.accumulator_bits,
            "accumulator_mu": self.accumulator_mu,
            "accumulator_deadzone": self.accumulator_deadzone,
        }

    def _accumulator_state_dict(self):
        if self.accumulator_bits == 0:
            return {}
        accumulators = {}
        for name, module in self._iter_binary_modules():
            value = self._accumulators.get(name)
            if value is None:
                value = torch.zeros(
                    self._accumulator_shape(module),
                    dtype=torch.int8,
                    device=module.weight.device,
                )
            accumulators[name] = value.detach().clone()
        return accumulators

    def state_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "controls": self._state_controls(),
            "trajectory": {
                "eta": self.eta,
                "schedule_epoch": self.schedule_epoch,
                "stage_index": self._stage_index,
                "stage_update_counts": dict(self.stage_update_counts),
                "diagnostic_step_index": self._diagnostic_step_index,
                "int_mac_step_index": self._int_mac_step_index,
            },
            "target_second_moment": {
                name: value.detach().clone()
                for name, value in self._target_second_moment.items()
            },
            "accumulators": self._accumulator_state_dict(),
            "layer_force_scales": copy.deepcopy(self.layer_force_scales),
            "layer_effective_gammas": copy.deepcopy(self.layer_effective_gammas),
            "solver": {
                "num_sweeps": self.ising_solver.num_sweeps,
                "beta_init": self.ising_solver.beta_init,
                "beta_final": self.ising_solver.beta_final,
                "beta_schedule": self.ising_solver.beta_schedule,
                "update_prob": self.ising_solver.update_prob,
                "update_mode": self.ising_solver.update_mode,
            },
        }

    @staticmethod
    def _require_state_mapping(value, label):
        if not isinstance(value, Mapping):
            raise ValueError(f"{label} must be a mapping")
        return value

    @staticmethod
    def _require_state_keys(value, expected_keys, label):
        actual_keys = set(value)
        expected_keys = set(expected_keys)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            unexpected = sorted(actual_keys - expected_keys)
            raise ValueError(
                f"invalid {label} keys: missing={missing}, unexpected={unexpected}"
            )

    @staticmethod
    def _require_non_negative_state_index(value, label):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{label} must be a non-negative integer")
        return value

    @staticmethod
    def _target_second_moment_shape(module):
        if isinstance(module, BinaryLinear):
            return (1, module.out_features)
        if isinstance(module, BinaryConv2d):
            return (1, module.out_channels, 1, 1)
        raise TypeError(f"Unsupported binary module type: {type(module)!r}")

    @staticmethod
    def _accumulator_shape(module):
        return (module.weight.shape[0], module.weight[0].numel())

    def _validate_layer_tensor_state(
        self,
        values,
        binary_layers,
        *,
        label,
        expected_dtype,
        shape_for_module,
    ):
        values = self._require_state_mapping(values, label)
        restored = {}
        for layer_name, value in values.items():
            if layer_name not in binary_layers:
                raise ValueError(f"unknown {label} layer name: {layer_name!r}")
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"{label} for {layer_name!r} must be a tensor")
            if value.dtype != expected_dtype:
                raise ValueError(
                    f"{label} dtype for {layer_name!r} must be {expected_dtype}, got {value.dtype}"
                )
            expected_shape = tuple(shape_for_module(binary_layers[layer_name]))
            if tuple(value.shape) != expected_shape:
                raise ValueError(
                    f"{label} shape for {layer_name!r} must be {expected_shape}, got {tuple(value.shape)}"
                )
            restored[layer_name] = value.detach().clone().to(
                device=binary_layers[layer_name].weight.device
            )
        return restored

    @staticmethod
    def _validate_layer_summary_state(values, binary_layers, label):
        values = DynamicTargetQUBOOptimizer._require_state_mapping(values, label)
        for layer_name, summary in values.items():
            if layer_name not in binary_layers:
                raise ValueError(f"unknown {label} layer name: {layer_name!r}")
            if not isinstance(summary, Mapping):
                raise ValueError(f"{label} for {layer_name!r} must be a mapping")
        return copy.deepcopy(dict(values))

    @staticmethod
    def _validate_solver_state(solver_state):
        DynamicTargetQUBOOptimizer._require_state_keys(
            solver_state,
            {
                "num_sweeps",
                "beta_init",
                "beta_final",
                "beta_schedule",
                "update_prob",
                "update_mode",
            },
            "solver",
        )
        num_sweeps = solver_state["num_sweeps"]
        if (
            isinstance(num_sweeps, bool)
            or not isinstance(num_sweeps, int)
            or num_sweeps <= 0
        ):
            raise ValueError("solver num_sweeps must be a positive integer")
        for name in ("beta_init", "beta_final", "update_prob"):
            value = solver_state[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"solver {name} must be finite")
        if solver_state["beta_schedule"] not in {"linear", "cosine"}:
            raise ValueError(
                f"unsupported solver beta_schedule: {solver_state['beta_schedule']!r}"
            )
        if solver_state["update_mode"] not in {"probabilistic", "even_odd", "checkerboard"}:
            raise ValueError(
                f"unsupported solver update_mode: {solver_state['update_mode']!r}"
            )
        update_prob = float(solver_state["update_prob"])
        if solver_state["update_mode"] == "probabilistic" and not 0.0 < update_prob <= 1.0:
            raise ValueError("solver update_prob must be in (0, 1]")
        minimum_sweeps = (
            math.ceil(1.0 / update_prob)
            if solver_state["update_mode"] == "probabilistic"
            else 2
        )
        if num_sweeps < minimum_sweeps:
            raise ValueError(
                f"solver num_sweeps={num_sweeps} is too low; minimum is {minimum_sweeps}"
            )
        return dict(solver_state)

    def _validated_state_dict(self, state):
        state = self._require_state_mapping(state, "optimizer state")
        self._require_state_keys(
            state,
            {
                "schema_version",
                "controls",
                "trajectory",
                "target_second_moment",
                "accumulators",
                "layer_force_scales",
                "layer_effective_gammas",
                "solver",
            },
            "optimizer state",
        )
        if type(state["schema_version"]) is not int or state["schema_version"] != 1:
            raise ValueError(
                f"unsupported optimizer state schema_version: {state['schema_version']!r}"
            )

        controls = self._require_state_mapping(state["controls"], "controls")
        expected_controls = self._state_controls()
        self._require_state_keys(controls, expected_controls, "controls")
        for name, expected in expected_controls.items():
            actual = controls[name]
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError(
                    f"optimizer control mismatch for {name}: checkpoint={actual!r}, current={expected!r}"
                )

        trajectory = self._require_state_mapping(state["trajectory"], "trajectory")
        self._require_state_keys(
            trajectory,
            {
                "eta",
                "schedule_epoch",
                "stage_index",
                "stage_update_counts",
                "diagnostic_step_index",
                "int_mac_step_index",
            },
            "trajectory",
        )
        eta = trajectory["eta"]
        if isinstance(eta, bool) or not isinstance(eta, (int, float)) or not math.isfinite(eta):
            raise ValueError("trajectory eta must be finite")
        schedule_epoch = self._require_non_negative_state_index(
            trajectory["schedule_epoch"], "schedule_epoch"
        )
        stage_index = self._require_non_negative_state_index(
            trajectory["stage_index"], "stage_index"
        )
        if stage_index >= len(self.stage_names):
            raise ValueError(
                f"stage_index {stage_index} is out of range for {len(self.stage_names)} stages"
            )
        stage_update_counts = self._require_state_mapping(
            trajectory["stage_update_counts"], "stage_update_counts"
        )
        self._require_state_keys(
            stage_update_counts, self.stage_names, "stage_update_counts"
        )
        validated_stage_counts = {
            stage: self._require_non_negative_state_index(
                stage_update_counts[stage], f"stage_update_counts[{stage!r}]"
            )
            for stage in self.stage_names
        }
        diagnostic_step_index = self._require_non_negative_state_index(
            trajectory["diagnostic_step_index"], "diagnostic_step_index"
        )
        int_mac_step_index = self._require_non_negative_state_index(
            trajectory["int_mac_step_index"], "int_mac_step_index"
        )

        binary_layers = dict(self._iter_binary_modules())
        target_second_moment = self._validate_layer_tensor_state(
            state["target_second_moment"],
            binary_layers,
            label="target second moment",
            expected_dtype=torch.float32,
            shape_for_module=self._target_second_moment_shape,
        )
        accumulator_state = self._require_state_mapping(
            state["accumulators"], "accumulator"
        )
        expected_accumulator_layers = (
            binary_layers if self.accumulator_bits == 4 else {}
        )
        accumulators = self._validate_layer_tensor_state(
            accumulator_state,
            binary_layers,
            label="accumulator",
            expected_dtype=torch.int8,
            shape_for_module=self._accumulator_shape,
        )
        self._require_state_keys(
            accumulator_state, expected_accumulator_layers, "accumulator"
        )
        layer_force_scales = self._validate_layer_summary_state(
            state["layer_force_scales"], binary_layers, "layer_force_scales"
        )
        layer_effective_gammas = self._validate_layer_summary_state(
            state["layer_effective_gammas"], binary_layers, "layer_effective_gammas"
        )
        solver_state = self._validate_solver_state(
            self._require_state_mapping(state["solver"], "solver")
        )

        return {
            "eta": eta,
            "schedule_epoch": schedule_epoch,
            "stage_index": stage_index,
            "stage_update_counts": validated_stage_counts,
            "diagnostic_step_index": diagnostic_step_index,
            "int_mac_step_index": int_mac_step_index,
            "target_second_moment": target_second_moment,
            "accumulators": accumulators,
            "layer_force_scales": layer_force_scales,
            "layer_effective_gammas": layer_effective_gammas,
            "solver": solver_state,
        }

    def validate_state_dict(self, state) -> None:
        self._validated_state_dict(state)

    def load_state_dict(self, state) -> None:
        validated = self._validated_state_dict(state)
        self.eta = validated["eta"]
        self.schedule_epoch = validated["schedule_epoch"]
        self._stage_index = validated["stage_index"]
        self.stage_update_counts = validated["stage_update_counts"]
        self._diagnostic_step_index = validated["diagnostic_step_index"]
        self._int_mac_step_index = validated["int_mac_step_index"]
        self._target_second_moment = validated["target_second_moment"]
        self._accumulators = validated["accumulators"]
        self.layer_force_scales = validated["layer_force_scales"]
        self.layer_effective_gammas = validated["layer_effective_gammas"]

        solver_state = validated["solver"]
        self.ising_solver.num_sweeps = solver_state["num_sweeps"]
        self.ising_solver.update_prob = solver_state["update_prob"]
        self.ising_solver.update_mode = solver_state["update_mode"]
        self.ising_solver.set_beta_schedule(
            beta_init=solver_state["beta_init"],
            beta_final=solver_state["beta_final"],
            beta_schedule=solver_state["beta_schedule"],
        )

    def _is_active_layer(self, name):
        return not self.stage_wise or self._layer_stages.get(name) == self.active_stage

    def state_summary(self):
        target_rms = {}
        for layer_name, second_moment in self._target_second_moment.items():
            rms = torch.sqrt(second_moment.detach())
            target_rms[layer_name] = {
                "mean": float(rms.mean().item()),
                "min": float(rms.min().item()),
                "max": float(rms.max().item()),
            }
        target_rms_divisor = {}
        target_floor_hit_rate = {}
        target_normalized_rms = {}
        target_step_rms_before = {}
        target_step_rms = {}
        target_step_clip_rate = {}
        for layer_name, diagnostics in self._target_rms_diagnostics.items():
            target_rms_divisor[layer_name] = self._rms_summary(diagnostics["divisor"])
            target_floor_hit_rate[layer_name] = float(diagnostics["floor_hit_rate"])
            target_normalized_rms[layer_name] = self._rms_summary(diagnostics["normalized_rms"])
            target_step_rms_before[layer_name] = self._rms_summary(diagnostics["target_step_rms_before"])
            target_step_rms[layer_name] = self._rms_summary(diagnostics["target_step_rms"])
            target_step_clip_rate[layer_name] = float(diagnostics["target_step_clip_rate"])
        return {
            "active_stage": self.active_stage,
            "stage_names": list(self.stage_names),
            "stage_update_counts": dict(self.stage_update_counts),
            "effective_gamma": dict(self.layer_effective_gammas),
            "target_rms": target_rms,
            "target_rms_divisor": target_rms_divisor,
            "target_floor_hit_rate": target_floor_hit_rate,
            "target_normalized_rms": target_normalized_rms,
            "target_step_rms_before": target_step_rms_before,
            "target_step_rms": target_step_rms,
            "target_step_clip_rate": target_step_clip_rate,
        }

    @staticmethod
    def _rms_summary(value):
        value = value.detach()
        return {
            "mean": float(value.mean().item()),
            "min": float(value.min().item()),
            "max": float(value.max().item()),
        }

    def _get_forward_hook(self, name):
        def hook(module, input, output):
            if not self._is_active_layer(name):
                return
            if name not in self.record:
                self.record[name] = {}
            self.record[name]['X'] = input[0].detach()
        return _dynamo_disable(hook)

    def _get_backward_hook(self, name):
        def hook(module, grad_input, grad_output):
            if not self._is_active_layer(name):
                return
            self.record[name]['dZ'] = grad_output[0].detach()
        return _dynamo_disable(hook)

    def reset_diagnostics(self):
        self._diagnostic_epoch = {}
        self._int_mac_epoch = {}
        self._quantization_epoch = {}
        self._compute_epoch = {}

    def flush_diagnostics(self):
        if not self.diagnostics:
            return None
        payload = {}
        for layer_name, accumulator in self._diagnostic_epoch.items():
            count = max(accumulator.get("count", 0), 1)
            layer_payload = {
                key: value / count
                for key, value in accumulator.items()
                if key not in {"count", "beta_force_abs_max"}
            }
            layer_payload["num_records"] = accumulator.get("count", 0)
            layer_payload["beta_force_abs_max"] = accumulator.get("beta_force_abs_max", 0.0)
            if layer_name in self.layer_force_scales:
                layer_payload.update(self.layer_force_scales[layer_name])
            payload[layer_name] = layer_payload
        self._diagnostic_epoch = {}
        return payload or None

    @staticmethod
    def _empty_distribution_accumulator():
        return {
            "count": 0,
            "sum": 0.0,
            "sq_sum": 0.0,
            "min": None,
            "max": None,
            "abs_max": 0.0,
            "overflow_int16_count": 0,
            "overflow_int24_count": 0,
            "overflow_int32_count": 0,
            "abs_hist_counts": None,
            "abs_hist_labels": None,
            "signed_hist_counts": None,
            "signed_hist_labels": None,
        }

    @staticmethod
    def _merge_distribution(accumulator, stats):
        count = int(stats.get("count") or 0)
        if count <= 0:
            return
        mean = float(stats.get("mean") or 0.0)
        std = float(stats.get("std") or 0.0)
        accumulator["count"] += count
        accumulator["sum"] += mean * count
        accumulator["sq_sum"] += (std * std + mean * mean) * count
        min_value = float(stats.get("min") or 0.0)
        max_value = float(stats.get("max") or 0.0)
        accumulator["min"] = min_value if accumulator["min"] is None else min(accumulator["min"], min_value)
        accumulator["max"] = max_value if accumulator["max"] is None else max(accumulator["max"], max_value)
        accumulator["abs_max"] = max(accumulator["abs_max"], float(stats.get("abs_max") or 0.0))
        for key in ["overflow_int16_count", "overflow_int24_count", "overflow_int32_count"]:
            accumulator[key] += int(stats.get(key) or 0)
        for key in ["abs_hist_counts", "signed_hist_counts"]:
            counts = stats.get(key)
            if not counts:
                continue
            if accumulator[key] is None:
                accumulator[key] = [0 for _ in counts]
            accumulator[key] = [current + int(incoming) for current, incoming in zip(accumulator[key], counts, strict=True)]
        for key in ["abs_hist_labels", "signed_hist_labels"]:
            if accumulator[key] is None and stats.get(key):
                accumulator[key] = list(stats[key])

    @staticmethod
    def _percentile_from_abs_hist(counts, labels, percentile: float):
        if not counts:
            return None
        total = sum(counts)
        if total <= 0:
            return 0.0
        threshold = total * percentile / 100.0
        cumulative = 0
        for index, count in enumerate(counts):
            cumulative += count
            if cumulative >= threshold:
                if not labels:
                    return float(index)
                label = labels[min(index, len(labels) - 1)]
                if "," in label and ")" in label:
                    upper = label.split(",", 1)[1].split(")", 1)[0].replace("inf", "Infinity")
                    try:
                        return float(upper)
                    except ValueError:
                        return None
                if "[" in label:
                    lower = label.split("[", 1)[1].split(",", 1)[0].replace("inf", "Infinity")
                    try:
                        return float(lower)
                    except ValueError:
                        return None
                return None
        return None

    @classmethod
    def _finalize_distribution(cls, accumulator):
        count = int(accumulator.get("count") or 0)
        if count <= 0:
            return {"count": 0}
        mean = accumulator["sum"] / count
        variance = max(accumulator["sq_sum"] / count - mean * mean, 0.0)
        abs_max = float(accumulator["abs_max"])
        required_bits = 1 if abs_max <= 0 else int(torch.ceil(torch.log2(torch.tensor(abs_max + 1.0))).item() + 1)
        payload = {
            "count": count,
            "mean": float(mean),
            "std": float(variance ** 0.5),
            "min": float(accumulator["min"]),
            "max": float(accumulator["max"]),
            "abs_max": abs_max,
            "required_signed_accumulator_bits": required_bits,
            "overflow_int16_count": int(accumulator["overflow_int16_count"]),
            "overflow_int24_count": int(accumulator["overflow_int24_count"]),
            "overflow_int32_count": int(accumulator["overflow_int32_count"]),
            "overflow_int16_rate": float(accumulator["overflow_int16_count"] / count),
            "overflow_int24_rate": float(accumulator["overflow_int24_count"] / count),
            "overflow_int32_rate": float(accumulator["overflow_int32_count"] / count),
            "abs_hist_counts": accumulator["abs_hist_counts"] or [],
            "abs_hist_labels": accumulator["abs_hist_labels"] or [],
            "signed_hist_counts": accumulator["signed_hist_counts"] or [],
            "signed_hist_labels": accumulator["signed_hist_labels"] or [],
        }
        for percentile in [50.0, 90.0, 95.0, 99.0, 99.9]:
            key = f"abs_p{str(percentile).replace('.', '_')}"
            payload[key] = cls._percentile_from_abs_hist(
                payload["abs_hist_counts"],
                payload["abs_hist_labels"],
                percentile,
            )
        return payload

    @staticmethod
    def _scalar_stats(values):
        if not values:
            return None
        tensor = torch.tensor(values, dtype=torch.float64)
        return {
            "count": int(tensor.numel()),
            "mean": float(tensor.mean().item()),
            "std": float(tensor.std(unbiased=False).item()),
            "min": float(tensor.min().item()),
            "max": float(tensor.max().item()),
            "p50": float(torch.quantile(tensor, 0.50).item()),
            "p90": float(torch.quantile(tensor, 0.90).item()),
            "p99": float(torch.quantile(tensor, 0.99).item()),
        }

    def flush_int_mac_diagnostics(self):
        if not self.int_mac_diagnostics:
            return None
        payload = {}
        for layer_name, accumulator in self._int_mac_epoch.items():
            layer_payload = {
                "num_records": accumulator.get("count", 0),
                "method": accumulator.get("method"),
                "bits": accumulator.get("bits"),
                "source": accumulator.get("source"),
                "encoding": accumulator.get("encoding"),
                "qmin": accumulator.get("qmin"),
                "qmax": accumulator.get("qmax"),
                "force_multiplier": accumulator.get("force_multiplier"),
                "beta_effective_multiplier": accumulator.get("beta_effective_multiplier"),
                "scale_stats": self._scalar_stats(accumulator.get("scale_values") or []),
                "zero_point_stats": self._scalar_stats(accumulator.get("zero_point_values") or []),
                "scale_events": accumulator.get("scale_events") or [],
            }
            for key in ["mac_int_pre_scale", "force_int_pre_scale", "initial_force_int_pre_scale"]:
                layer_payload[key] = self._finalize_distribution(accumulator[key])
            payload[layer_name] = layer_payload
        self._int_mac_epoch = {}
        return payload or None

    def flush_quantization_stats(self):
        payload = {}
        for layer_name, accumulator in self._quantization_epoch.items():
            count = max(accumulator.get("count", 0), 1)
            layer_payload = {"num_records": accumulator.get("count", 0)}
            for key, value in accumulator.items():
                if key == "count":
                    continue
                if key in {"method", "bits", "source"} or key.endswith("_fp8_dtype"):
                    layer_payload[key] = value
                elif key == "quantized_element_ops":
                    layer_payload[key] = value
                    layer_payload[f"{key}_per_batch"] = value / count
                elif key.endswith("_max") or key in {"max_abs_error", "scale_max"}:
                    layer_payload[key] = value
                elif isinstance(value, (int, float)):
                    layer_payload[key] = value / count
                else:
                    layer_payload[key] = value
            payload[layer_name] = layer_payload
        self._quantization_epoch = {}
        return payload or None

    def flush_compute_stats(self):
        payload = {}
        for layer_name, accumulator in self._compute_epoch.items():
            count = max(accumulator.get("count", 0), 1)
            layer_payload = {"num_records": accumulator.get("count", 0)}
            for key, value in accumulator.items():
                if key == "count":
                    continue
                if key.endswith("_per_batch"):
                    layer_payload[key] = value / count
                elif isinstance(value, (int, float)):
                    layer_payload[key] = value
                else:
                    layer_payload[key] = value
            payload[layer_name] = layer_payload
        self._compute_epoch = {}
        return payload or None

    def _should_collect_diagnostics(self) -> bool:
        if not self.diagnostics:
            return False
        return self._diagnostic_step_index % self.diagnostics_interval == 0

    def _should_collect_int_mac_diagnostics(self) -> bool:
        if not self.int_mac_diagnostics:
            return False
        return self._int_mac_step_index % self.int_mac_diagnostics_interval == 0

    def _record_diagnostics(self, layer_name, diagnostic_payload):
        if not self.diagnostics or layer_name is None or not diagnostic_payload:
            return
        accumulator = self._diagnostic_epoch.setdefault(layer_name, {"count": 0})
        accumulator["count"] += 1
        for key, value in diagnostic_payload.items():
            if value is None:
                continue
            if key == "beta_force_abs_max":
                accumulator[key] = max(accumulator.get(key, float("-inf")), float(value))
            else:
                accumulator[key] = accumulator.get(key, 0.0) + float(value)

    def _record_int_mac_diagnostics(self, layer_name, diagnostic_payload):
        if not self.int_mac_diagnostics or layer_name is None or not diagnostic_payload:
            return
        accumulator = self._int_mac_epoch.setdefault(
            layer_name,
            {
                "count": 0,
                "scale_values": [],
                "zero_point_values": [],
                "scale_events": [],
                "mac_int_pre_scale": self._empty_distribution_accumulator(),
                "force_int_pre_scale": self._empty_distribution_accumulator(),
                "initial_force_int_pre_scale": self._empty_distribution_accumulator(),
            },
        )
        accumulator["count"] += 1
        for key in ["method", "bits", "source", "encoding", "qmin", "qmax"]:
            accumulator[key] = diagnostic_payload.get(key)
        accumulator["force_multiplier"] = diagnostic_payload.get("force_multiplier")
        accumulator["beta_effective_multiplier"] = diagnostic_payload.get("beta_effective_multiplier")
        scale = diagnostic_payload.get("scale")
        if scale is not None:
            accumulator["scale_values"].append(float(scale))
        zero_point = diagnostic_payload.get("zero_point")
        if zero_point is not None:
            accumulator["zero_point_values"].append(float(zero_point))
        accumulator["scale_events"].append(
            {
                "layer": layer_name,
                "record_index": accumulator["count"],
                "method": diagnostic_payload.get("method"),
                "bits": diagnostic_payload.get("bits"),
                "source": diagnostic_payload.get("source"),
                "encoding": diagnostic_payload.get("encoding"),
                "scale": scale,
                "scale_min": diagnostic_payload.get("scale_min"),
                "scale_max": diagnostic_payload.get("scale_max"),
                "zero_point": zero_point,
                "qmin": diagnostic_payload.get("qmin"),
                "qmax": diagnostic_payload.get("qmax"),
                "force_multiplier": diagnostic_payload.get("force_multiplier"),
                "beta_effective_multiplier": diagnostic_payload.get("beta_effective_multiplier"),
            }
        )
        for key in ["mac_int_pre_scale", "force_int_pre_scale", "initial_force_int_pre_scale"]:
            self._merge_distribution(accumulator[key], diagnostic_payload.get(key) or {})

    def _record_quantization(self, layer_name, quant_stats):
        if layer_name is None or not quant_stats:
            return
        accumulator = self._quantization_epoch.setdefault(layer_name, {"count": 0})
        accumulator["count"] += 1
        accumulator["method"] = quant_stats.get("method")
        accumulator["bits"] = quant_stats.get("bits")
        accumulator["source"] = quant_stats.get("source")
        accumulator["quantized_element_ops"] = accumulator.get("quantized_element_ops", 0.0) + float(
            quant_stats.get("quantized_element_ops") or 0.0
        )
        for key in ["mse", "relative_mse", "zero_rate", "saturation_rate", "scale_mean", "scale_min"]:
            if key in quant_stats and quant_stats[key] is not None:
                accumulator[key] = accumulator.get(key, 0.0) + float(quant_stats[key])
        for key in ["max_abs_error", "scale_max"]:
            if key in quant_stats and quant_stats[key] is not None:
                accumulator[key] = max(accumulator.get(key, 0.0), float(quant_stats[key]))
        if "fp8_dtype" in quant_stats:
            accumulator["fp8_dtype"] = quant_stats["fp8_dtype"]
        for side in ["J", "H"]:
            side_stats = quant_stats.get(side, {})
            for key in ["mse", "relative_mse", "zero_rate", "saturation_rate", "scale_mean", "scale_min"]:
                if key in side_stats and side_stats[key] is not None:
                    accumulator[f"{side}_{key}"] = accumulator.get(f"{side}_{key}", 0.0) + float(side_stats[key])
            for key in ["max_abs_error", "scale_max"]:
                if key in side_stats and side_stats[key] is not None:
                    flat_key = f"{side}_{key}_max"
                    accumulator[flat_key] = max(accumulator.get(flat_key, 0.0), float(side_stats[key]))
            if "fp8_dtype" in side_stats:
                accumulator[f"{side}_fp8_dtype"] = side_stats["fp8_dtype"]
        joint_stats = quant_stats.get("joint", {})
        if joint_stats:
            accumulator["joint_source"] = joint_stats.get("source")
            for key in ["scale", "scale_mean", "scale_min", "log_min", "log_max", "zero_point", "augmented_elements"]:
                if key in joint_stats and joint_stats[key] is not None:
                    accumulator[f"joint_{key}"] = accumulator.get(f"joint_{key}", 0.0) + float(joint_stats[key])
            for key in ["scale_max"]:
                if key in joint_stats and joint_stats[key] is not None:
                    flat_key = f"joint_{key}"
                    accumulator[flat_key] = max(accumulator.get(flat_key, 0.0), float(joint_stats[key]))

    def _record_compute_proxy(self, layer_name, *, M, D, K, sweeps):
        if layer_name is None:
            return
        d_ext = D + 1
        j_mac = M * D * D
        h_mac = M * D * K
        initial_force_mac = K * D * D
        solver_mac = K * d_ext * d_ext * (1 + 2 * sweeps)
        pbit_element_ops = K * d_ext * sweeps
        j_aug_memory_writes = K * d_ext * d_ext
        j_aug_elements = K * d_ext * d_ext
        logical_bytes_per_element = (
            4 if self.coupling_quant_method == "none" else math.ceil(self.coupling_quant_bits / 8)
        )
        j_aug_logical_bytes = j_aug_elements * logical_bytes_per_element
        quant_element_ops = D * D + K * D
        accumulator = self._compute_epoch.setdefault(layer_name, {"count": 0})
        accumulator["count"] += 1
        accumulator["M"] = M
        accumulator["D"] = D
        accumulator["K"] = K
        accumulator["sweeps"] = sweeps
        for key, value in {
            "ising_j_mac": j_mac,
            "ising_h_mac": h_mac,
            "ising_initial_force_mac": initial_force_mac,
            "ising_solver_mac": solver_mac,
            "ising_pbit_element_ops": pbit_element_ops,
            "ising_j_aug_memory_writes": j_aug_memory_writes,
            "ising_j_aug_elements": j_aug_elements,
            "ising_j_aug_logical_bytes": j_aug_logical_bytes,
            "ising_quant_element_ops_proxy": quant_element_ops,
        }.items():
            accumulator[key] = accumulator.get(key, 0.0) + float(value)
            accumulator[f"{key}_per_batch"] = accumulator.get(f"{key}_per_batch", 0.0) + float(value)

    def step(self, *, capture_weights: bool = False) -> BinaryUpdateSnapshot | None:
        """
        Perform one block-coordinate update using the batched Ising Solver.
        Features adaptive gradient normalization for Z_tilde objective target generation.
        """
        collect_diagnostics = self._should_collect_diagnostics()
        collect_int_mac_diagnostics = self._should_collect_int_mac_diagnostics()
        updated_stage = self.active_stage
        changed_layers = []
        updated = False
        for name, module in self._iter_binary_modules():
            if not self._is_active_layer(name):
                continue
            rec = self._layer_record(name)
            if rec is None:
                continue

            X = rec["X"]
            dZ = rec["dZ"]
            W_old = module.weight.detach()
            Z_tilde = self._binary_target(name, module, X, dZ, W_old)
            new_W = self._solve_binary_batched(
                module,
                X,
                Z_tilde,
                W_old,
                name,
                collect_diagnostics,
                collect_int_mac_diagnostics,
            )

            if capture_weights and torch.any(W_old != new_W).item():
                changed_layers.append(
                    BinaryLayerUpdate(
                        name=name,
                        old_weight=W_old.clone(),
                        new_weight=new_W.detach().clone(),
                    )
                )

            with torch.no_grad():
                module.weight.data.copy_(new_W)
            updated = True

        self.record.clear()
        if updated:
            self.stage_update_counts[self.active_stage] += 1
            self._stage_index = (self._stage_index + 1) % len(self.stage_names)
        self._diagnostic_step_index += 1
        self._int_mac_step_index += 1
        if not changed_layers:
            return None
        return BinaryUpdateSnapshot(stage=updated_stage, layers=tuple(changed_layers))

    def _layer_record(self, layer_name):
        rec = self.record.get(layer_name, None)
        if not rec or "X" not in rec or "dZ" not in rec:
            return None
        return rec

    @staticmethod
    def _sign_no_zero(weight):
        weight_bin = torch.sign(weight)
        weight_bin[weight_bin == 0] = 1.0
        return weight_bin

    def _binary_target(self, layer_name, module, X, dZ, W_old):
        W_old_bin = self._sign_no_zero(W_old)
        if isinstance(module, BinaryLinear):
            scale = module.scale.detach().abs().view(1, -1).clamp_min(1e-8)
            Z_binary = F.linear(X.reshape(X.size(0), -1), W_old_bin, None)
            grad_binary = dZ.reshape(dZ.size(0), -1) * scale
        elif isinstance(module, BinaryConv2d):
            scale = module.scale.detach().abs().view(1, -1, 1, 1).clamp_min(1e-8)
            Z_binary = F.conv2d(
                X,
                W_old_bin,
                None,
                module.stride,
                module.padding,
                module.dilation,
                module.groups,
            )
            grad_binary = dZ * scale
        else:
            raise TypeError(f"Unsupported module type for binary target: {type(module)!r}")

        return Z_binary - self._target_step(layer_name, module, grad_binary)

    def _target_step(self, layer_name, module, grad_binary):
        divisor = self._update_target_rms(layer_name, module, grad_binary)
        normalized = self._normalize_target_gradient(grad_binary, divisor)
        target_step = self.eta * normalized
        target_step, target_step_rms_before, target_step_rms = self._clip_channel_rms(
            target_step, module, self.target_step_rms_max
        )

        reduce_dims = self._target_reduce_dims(module)
        normalized_rms = torch.sqrt(
            normalized.detach().float().square().mean(dim=reduce_dims, keepdim=True)
        )
        diagnostics = self._target_rms_diagnostics[layer_name]
        diagnostics["normalized_rms"] = normalized_rms
        diagnostics["target_step_rms_before"] = target_step_rms_before
        diagnostics["target_step_rms"] = target_step_rms
        diagnostics["target_step_clip_rate"] = (
            0.0
            if self.target_step_rms_max is None
            else (target_step_rms_before > self.target_step_rms_max).float().mean().item()
        )
        return target_step

    @staticmethod
    def _clip_channel_rms(value, module, max_rms):
        reduce_dims = DynamicTargetQUBOOptimizer._target_reduce_dims(module)
        before = torch.sqrt(value.detach().float().square().mean(dim=reduce_dims, keepdim=True))
        if max_rms is None:
            return value, before, before
        max_rms = float(max_rms)
        if not math.isfinite(max_rms) or max_rms <= 0.0:
            raise ValueError("max_rms must be finite and positive, or None")
        scale = (max_rms / before.clamp_min(torch.finfo(before.dtype).tiny)).clamp_max(1.0)
        clipped = value * scale.to(value.dtype)
        after = torch.sqrt(clipped.detach().float().square().mean(dim=reduce_dims, keepdim=True))
        return clipped, before, after

    @staticmethod
    def _normalize_target_gradient(grad_binary, divisor):
        safe_divisor = divisor.masked_fill(divisor == 0, 1.0)
        return grad_binary / safe_divisor

    @staticmethod
    def _target_reduce_dims(module):
        if isinstance(module, BinaryLinear):
            return (0,)
        if isinstance(module, BinaryConv2d):
            return (0, 2, 3)
        raise TypeError(f"Unsupported module type for target RMS: {type(module)!r}")

    def _update_target_rms(self, layer_name, module, grad_binary):
        reduce_dims = self._target_reduce_dims(module)

        second_moment = grad_binary.detach().float().square().mean(dim=reduce_dims, keepdim=True)
        previous = self._target_second_moment.get(layer_name)
        if previous is None or previous.shape != second_moment.shape or previous.device != second_moment.device:
            updated = second_moment
        else:
            updated = previous.mul(self.target_ema_decay).add(second_moment, alpha=1.0 - self.target_ema_decay)
        self._target_second_moment[layer_name] = updated
        raw_rms = torch.sqrt(updated).to(dtype=grad_binary.dtype)
        divisor = raw_rms.clamp_min(self.target_rms_floor)
        normalized = self._normalize_target_gradient(grad_binary, divisor)
        normalized_rms = torch.sqrt(
            normalized.detach().float().square().mean(dim=reduce_dims, keepdim=True)
        )
        self._target_rms_diagnostics[layer_name] = {
            "divisor": divisor,
            "floor_hit_rate": (raw_rms < self.target_rms_floor).float().mean().item(),
            "normalized_rms": normalized_rms,
            "target_step_rms_before": normalized_rms * abs(float(self.eta)),
            "target_step_rms": normalized_rms * abs(float(self.eta)),
            "target_step_clip_rate": 0.0,
        }
        return divisor

    @staticmethod
    def _fan_in(module) -> int:
        if isinstance(module, BinaryLinear):
            return module.in_features
        if isinstance(module, BinaryConv2d):
            kernel_h, kernel_w = module.kernel_size
            return (module.in_channels // module.groups) * kernel_h * kernel_w
        raise TypeError(f"Unsupported module type for force scaling: {type(module)!r}")

    def _record_force_scale(self, layer_name, module, force_scale, *, force_rms=None):
        key = layer_name or str(id(module))
        payload = {
            "fan_in": self._fan_in(module),
            "force_scale": float(force_scale),
            "force_scale_mode": self.force_scale_mode,
        }
        if force_rms is not None:
            payload["force_rms"] = float(force_rms)
        self.layer_force_scales[key] = payload

    def _force_scale(self, module, layer_name=None, force=None):
        if self.force_scale_mode == "none":
            self._record_force_scale(layer_name, module, 1.0)
            return 1.0
        fan_in = self._fan_in(module)
        if fan_in <= 0:
            raise ValueError("fan_in must be positive")
        if self.force_scale_mode == "theoretical_bound":
            force_scale = 1.0 / fan_in
            self._record_force_scale(layer_name, module, force_scale)
            return force_scale
        if self.force_scale_mode == "batch_rms":
            if force is None:
                raise ValueError("batch_rms force scaling requires the current force tensor")
            force_rms = torch.sqrt(torch.mean(force.detach() * force.detach()) + 1e-12).item()
            force_scale = 1.0 / max(force_rms, 1e-12)
            self._record_force_scale(layer_name, module, force_scale, force_rms=force_rms)
            return force_scale
        raise ValueError(f"Unsupported force scale mode: {self.force_scale_mode}")

    @staticmethod
    def _gram_matrix(X_mat):
        return (X_mat.t() @ X_mat) / X_mat.shape[0]

    def _qubo_bias(self, X_mat, Z_mat):
        XtZ = (X_mat.t() @ Z_mat) / X_mat.shape[0]
        return -2.0 * XtZ.t()

    @staticmethod
    def _conv_normal_equations(X, Z, module, max_patch_rows=65536):
        output_positions = Z.shape[-2] * Z.shape[-1]
        batch_chunk = max(1, int(max_patch_rows) // max(output_positions, 1))
        fan_in = module.weight.shape[1] * module.weight.shape[2] * module.weight.shape[3]
        output_channels = module.weight.shape[0]
        gram_sum = X.new_zeros((fan_in, fan_in))
        cross_sum = X.new_zeros((fan_in, output_channels))
        row_count = 0

        for start in range(0, X.shape[0], batch_chunk):
            stop = min(start + batch_chunk, X.shape[0])
            patches = F.unfold(
                X[start:stop],
                kernel_size=module.kernel_size,
                dilation=module.dilation,
                padding=module.padding,
                stride=module.stride,
            )
            X_chunk = patches.transpose(1, 2).reshape(-1, fan_in)
            Z_chunk = Z[start:stop].permute(0, 2, 3, 1).reshape(-1, output_channels)
            gram_sum.add_(X_chunk.t() @ X_chunk)
            cross_sum.add_(X_chunk.t() @ Z_chunk)
            row_count += X_chunk.shape[0]

        if row_count == 0:
            raise ValueError("cannot build convolutional QUBO from an empty batch")
        return gram_sum / row_count, -2.0 * (cross_sum / row_count).t()

    @staticmethod
    def _gradient_residual(J, H, W_old_bin) -> torch.Tensor:
        return H + 2.0 * (J @ W_old_bin.t()).t()

    def _apply_hamming_field(self, J, H, W_old_bin):
        h_grad = self._gradient_residual(J, H, W_old_bin)
        residual_rms = torch.sqrt(
            h_grad.detach().float().square().mean(dim=1, keepdim=True)
        )
        effective_gamma = self.gamma * residual_rms
        return H - effective_gamma.to(H.dtype) * W_old_bin, effective_gamma

    def _accumulate_votes(
        self,
        layer_name,
        residual,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual_rms = torch.sqrt(
            residual.detach().float().square().mean(dim=1, keepdim=True)
        )
        normalized = residual / residual_rms.clamp_min(torch.finfo(residual_rms.dtype).tiny)
        vote = torch.where(
            normalized.abs() >= self.accumulator_deadzone,
            -torch.sign(normalized),
            torch.zeros_like(normalized),
        ).to(torch.int8)
        state = self._accumulators.get(layer_name)
        if state is None or state.shape != vote.shape or state.device != vote.device:
            state = torch.zeros_like(vote, dtype=torch.int8)
        state = (state.to(torch.int16) + vote.to(torch.int16)).clamp(-7, 7).to(torch.int8)
        self._accumulators[layer_name] = state
        return state, vote, residual_rms

    def _apply_memory_fields(
        self,
        layer_name,
        J,
        H,
        W_old_bin,
        *,
        collect_diagnostics=True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        residual = self._gradient_residual(J, H, W_old_bin)
        if self.accumulator_bits == 0:
            residual_rms = torch.sqrt(
                residual.detach().float().square().mean(dim=1, keepdim=True)
            )
            effective_gamma = self.gamma * residual_rms
            H_total = H - effective_gamma.to(H.dtype) * W_old_bin
            metrics = (
                {
                    "mean_abs": 0.0,
                    "saturation_rate": 0.0,
                    "nonzero_vote_rate": 0.0,
                    "vote_sign_agreement": 0.0,
                }
                if collect_diagnostics
                else {}
            )
            return H_total, effective_gamma, metrics

        state, vote, residual_rms = self._accumulate_votes(layer_name, residual)
        effective_gamma = self.gamma * residual_rms
        accumulator_field = (
            -self.accumulator_mu * residual_rms * state.to(residual_rms.dtype) / 7.0
        )
        H_total = (
            H
            - effective_gamma.to(H.dtype) * W_old_bin
            + accumulator_field.to(H.dtype)
        )

        if not collect_diagnostics:
            return H_total, effective_gamma, {}

        nonzero_vote = vote != 0
        nonzero_vote_count = int(nonzero_vote.sum().item())
        if nonzero_vote_count:
            vote_sign_agreement = (
                (torch.sign(state.to(torch.float32)) == vote.to(torch.float32))[nonzero_vote]
                .float()
                .mean()
                .item()
            )
        else:
            vote_sign_agreement = 0.0
        metrics = {
            "mean_abs": state.float().abs().mean().item(),
            "saturation_rate": (state.abs() == 7).float().mean().item(),
            "nonzero_vote_rate": nonzero_vote.float().mean().item(),
            "vote_sign_agreement": vote_sign_agreement,
        }
        return H_total, effective_gamma, metrics

    def _reset_changed_accumulator(
        self,
        layer_name,
        old_weight,
        new_weight,
        *,
        collect_diagnostics=True,
    ) -> float:
        state = self._accumulators.get(layer_name)
        if self.accumulator_bits == 0 or state is None:
            return 0.0
        changed = old_weight.to(device=state.device) != new_weight.to(device=state.device)
        if changed.shape != state.shape:
            self._accumulators[layer_name] = torch.zeros_like(
                new_weight,
                dtype=torch.int8,
                device=state.device,
            )
            return 1.0
        self._accumulators[layer_name] = torch.where(changed, torch.zeros_like(state), state)
        return changed.float().mean().item() if collect_diagnostics else 0.0

    def _solve_ising_tensor(
        self,
        J_aug,
        init_states,
        dev,
        *,
        force_scale=1.0,
        layer_name=None,
        diagnostics=False,
        int_mac_diagnostics=False,
        int_mac_meta=None,
        memory_metrics=None,
    ):
        kwargs = {
            "init_states": init_states,
            "force_scale": force_scale,
            "diagnostics": diagnostics,
        }
        if int_mac_diagnostics:
            kwargs["int_mac_diagnostics"] = True
            kwargs["int_mac_meta"] = int_mac_meta
        result = self.ising_solver.solve_batch(J_aug, **kwargs)
        diagnostic_payload = getattr(self.ising_solver, "last_diagnostics", None)
        reset_rate = 0.0
        if memory_metrics is not None:
            reset_rate = self._reset_changed_accumulator(
                layer_name,
                init_states,
                result,
                collect_diagnostics=diagnostics,
            )
        if diagnostics:
            accepted_hamming_distance = (
                result.to(device=init_states.device) != init_states
            ).float().mean(dim=1).mean()
            diagnostic_payload = dict(diagnostic_payload or {})
            diagnostic_payload["accepted_hamming_distance"] = accepted_hamming_distance
            if memory_metrics is not None:
                diagnostic_payload.update(
                    accumulator_mean_abs=memory_metrics["mean_abs"],
                    accumulator_saturation_rate=memory_metrics["saturation_rate"],
                    accumulator_nonzero_vote_rate=memory_metrics["nonzero_vote_rate"],
                    accumulator_vote_sign_agreement=memory_metrics["vote_sign_agreement"],
                    accumulator_reset_rate=reset_rate,
                )
        self._record_diagnostics(layer_name, diagnostic_payload)
        self._record_int_mac_diagnostics(layer_name, getattr(self.ising_solver, "last_int_mac_diagnostics", None))
        return result.to(dtype=torch.float32, device=dev)

    def _quantize_couplings(self, J_aug, layer_name, *, int_mac_diagnostics=False):
        result = quantize_augmented_couplings(
            J_aug,
            method=self.coupling_quant_method,
            bits=self.coupling_quant_bits,
        )
        int_meta = None
        if int_mac_diagnostics and result.code is not None and result.scale is not None:
            int_meta = {
                "method": self.coupling_quant_method,
                "bits": self.coupling_quant_bits,
                "source": "augmented_fixed_spin",
                "encoding": "affine" if result.zero_point is not None else "symmetric",
                "scale": result.scale.detach(),
                "zero_point": None if result.zero_point is None else result.zero_point.detach(),
                "qmin": result.qmin,
                "qmax": result.qmax,
                "J_aug_code": result.code.detach(),
                "force_multiplier": self.int_mac_force_multiplier,
                "beta_effective_multiplier": self.int_mac_beta_multiplier,
            }
        self._record_quantization(layer_name, result.stats)
        return result.value, int_meta

    def _solve_direct_binary_problem(
        self,
        X_mat,
        Z_mat,
        W_old_flat,
        module,
        dev,
        output_shape,
        layer_name=None,
        diagnostics=False,
        int_mac_diagnostics=False,
    ):
        J = self._gram_matrix(X_mat)
        H = self._qubo_bias(X_mat, Z_mat)
        return self._solve_direct_binary_couplings(
            J,
            H,
            W_old_flat,
            module,
            dev,
            output_shape,
            sample_count=X_mat.shape[0],
            layer_name=layer_name,
            diagnostics=diagnostics,
            int_mac_diagnostics=int_mac_diagnostics,
        )

    def _solve_direct_binary_couplings(
        self,
        J,
        H,
        W_old_flat,
        module,
        dev,
        output_shape,
        *,
        sample_count,
        layer_name=None,
        diagnostics=False,
        int_mac_diagnostics=False,
    ):
        W_old_bin = self._sign_no_zero(W_old_flat)
        H, effective_gamma, memory_metrics = self._apply_memory_fields(
            layer_name,
            J,
            H,
            W_old_bin,
            collect_diagnostics=diagnostics,
        )
        if layer_name is not None:
            self.layer_effective_gammas[layer_name] = self._rms_summary(effective_gamma)
        J_aug_complete = augment_couplings(J, H)
        J_aug, int_meta = self._quantize_couplings(
            J_aug_complete,
            layer_name,
            int_mac_diagnostics=int_mac_diagnostics,
        )
        fixed_spin = torch.ones(W_old_bin.shape[0], 1, dtype=W_old_bin.dtype, device=W_old_bin.device)
        initial_state_aug = torch.cat([W_old_bin, fixed_spin], dim=1)
        initial_force = -2.0 * torch.bmm(
            initial_state_aug.unsqueeze(1),
            J_aug.transpose(1, 2),
        ).squeeze(1)[:, :-1]
        self._record_compute_proxy(
            layer_name,
            M=sample_count,
            D=J.shape[0],
            K=H.shape[0],
            sweeps=getattr(self.ising_solver, "num_sweeps", 0),
        )
        result = self._solve_ising_tensor(
            J_aug,
            W_old_bin,
            dev,
            force_scale=self._force_scale(module, layer_name, force=initial_force),
            layer_name=layer_name,
            diagnostics=diagnostics,
            int_mac_diagnostics=int_mac_diagnostics and int_meta is not None,
            int_mac_meta=int_meta,
            memory_metrics=memory_metrics,
        )
        return result.reshape(output_shape)

    def _solve_binary_batched(self, module, X, Z_tilde, W_old, layer_name=None, diagnostics=False, int_mac_diagnostics=False):
        dev = X.device
        if isinstance(module, BinaryLinear):
            return self._solve_linear_batched(X, Z_tilde, W_old, module, dev, layer_name, diagnostics, int_mac_diagnostics)
        if isinstance(module, BinaryConv2d):
            return self._solve_conv2d_batched(X, Z_tilde, W_old, module, dev, layer_name, diagnostics, int_mac_diagnostics)
        raise TypeError(f"Unsupported binary module type: {type(module)!r}")

    def _solve_linear_batched(self, X, Z_tilde, W_old, module, dev, layer_name=None, diagnostics=False, int_mac_diagnostics=False):
        """
        Batched solve for Linear layer.
        J is shared (Gram matrix), H is [dout, din] — one row per output neuron.
        """
        X_2d = X.reshape(X.size(0), -1)              # [N, din]
        Z_2d = Z_tilde.reshape(Z_tilde.size(0), -1)  # [N, dout]

        return self._solve_direct_binary_problem(
            X_2d,
            Z_2d,
            W_old,
            module,
            dev,
            W_old.shape,
            layer_name,
            diagnostics,
            int_mac_diagnostics,
        )

    def _solve_conv2d_batched(self, X, Z_tilde, W_old, module, dev, layer_name=None, diagnostics=False, int_mac_diagnostics=False):
        """
        Batched solve for Conv2d layer.
        im2col unfold -> shared J, per-filter h vectors -> single batched solve.
        """
        Cout = module.weight.shape[0]

        J, H = self._conv_normal_equations(X, Z_tilde, module)
        return self._solve_direct_binary_couplings(
            J,
            H,
            W_old.reshape(Cout, -1),
            module,
            dev,
            W_old.shape,
            sample_count=X.shape[0] * Z_tilde.shape[-2] * Z_tilde.shape[-1],
            layer_name=layer_name,
            diagnostics=diagnostics,
            int_mac_diagnostics=int_mac_diagnostics,
        )

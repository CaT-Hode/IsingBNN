import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from models.bnn import BinaryConv2d, BinaryLinear
from solver.diagnostics import IsingDiagnosticsRecorder
from solver.quantization import (
    FACTORED_SUPPORTED_METHODS,
    augment_couplings,
    materialize_split_pin_j_aug_int8,
    quantize_augmented_couplings,
    quantize_factored_couplings,
)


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
    Hybrid Ising-Classical Optimizer for direct {-1, +1} binary weight updates.

    GPU-Accelerated Critical Path:
    1. Chunked Gram matrix J = X^T X / M and residual r = (2/M) X^T target_step computed on GPU
    2. Shared-J0 factored whole-J_aug quantization avoids K-way J replication
    3. Batched cuBLAS GEMM pSA solver reuses JS across sweeps with zero hot-path CPU syncs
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
        residual_scale_mode: str = "none",
        residual_alpha: float = 1.0,
        accumulator_scale_mode: str = "residual_rms",
        accumulator_eta_floor: float = 0.0,
        fixed_spin_pins: int = 1,
        h_clip_ratio: float | None = None,
        quant_field_correction: bool = False,
    ):
        self.model = model
        self.ising_solver = ising_solver
        self.eta = eta
        self._initial_eta = float(eta)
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
        if residual_scale_mode not in {"none", "curvature_aligned", "curvature_aligned_diag"}:
            raise ValueError(f"Unsupported residual_scale_mode: {residual_scale_mode!r}")
        self.residual_scale_mode = residual_scale_mode
        self.residual_alpha = float(residual_alpha)
        if not math.isfinite(self.residual_alpha) or self.residual_alpha < 0.0:
            raise ValueError("residual_alpha must be finite and non-negative")
        if accumulator_scale_mode not in {"residual_rms", "curvature_aligned"}:
            raise ValueError(f"Unsupported accumulator_scale_mode: {accumulator_scale_mode!r}")
        self.accumulator_scale_mode = accumulator_scale_mode
        self.accumulator_eta_floor = float(accumulator_eta_floor)
        if not math.isfinite(self.accumulator_eta_floor) or not 0.0 <= self.accumulator_eta_floor <= 1.0:
            raise ValueError("accumulator_eta_floor must be finite and in [0, 1]")
        if type(fixed_spin_pins) is not int or fixed_spin_pins <= 0:
            raise ValueError("fixed_spin_pins must be a positive integer")
        self.fixed_spin_pins = fixed_spin_pins
        self.h_clip_ratio = None if h_clip_ratio is None else float(h_clip_ratio)
        if self.h_clip_ratio is not None and (
            not math.isfinite(self.h_clip_ratio) or self.h_clip_ratio <= 0.0
        ):
            raise ValueError("h_clip_ratio must be finite and positive, or None")
        self.quant_field_correction = bool(quant_field_correction)
        self._accumulators = {}
        self._force_rms_ema = {}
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
        self._recorder = IsingDiagnosticsRecorder()
        self.record = {}
        self.layer_force_scales = {}
        self._layer_effective_gammas = {}
        self._effective_gamma_tensors = {}
        self._layer_stages = self._build_layer_stages()
        ordered_stages = tuple(dict.fromkeys(self._layer_stages.values()))
        self.stage_names = ordered_stages if self.stage_wise else ("all",)
        self._stage_index = 0
        self.stage_update_counts = {stage: 0 for stage in self.stage_names}

        self._register_hooks()

    @property
    def layer_effective_gammas(self):
        if self._effective_gamma_tensors:
            for layer_name, tensor in self._effective_gamma_tensors.items():
                self._layer_effective_gammas[layer_name] = self._rms_summary(tensor)
            self._effective_gamma_tensors.clear()
        return self._layer_effective_gammas

    @layer_effective_gammas.setter
    def layer_effective_gammas(self, value):
        self._effective_gamma_tensors.clear()
        self._layer_effective_gammas = dict(value)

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
        controls = {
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
        # Only include Phase B controls when non-default so schema-v1 legacy checkpoints stay compatible.
        if self.residual_scale_mode != "none":
            controls["residual_scale_mode"] = self.residual_scale_mode
        if self.residual_alpha != 1.0:
            controls["residual_alpha"] = self.residual_alpha
        if self.accumulator_scale_mode != "residual_rms":
            controls["accumulator_scale_mode"] = self.accumulator_scale_mode
        if self.accumulator_eta_floor != 0.0:
            controls["accumulator_eta_floor"] = self.accumulator_eta_floor
        if self.fixed_spin_pins != 1:
            controls["fixed_spin_pins"] = self.fixed_spin_pins
        if self.h_clip_ratio is not None:
            controls["h_clip_ratio"] = self.h_clip_ratio
        if self.quant_field_correction:
            controls["quant_field_correction"] = self.quant_field_correction
        return controls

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

    @staticmethod
    def _scalar_float(value) -> float:
        return float(value.item()) if isinstance(value, torch.Tensor) else float(value)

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
            target_floor_hit_rate[layer_name] = self._scalar_float(diagnostics["floor_hit_rate"])
            target_normalized_rms[layer_name] = self._rms_summary(diagnostics["normalized_rms"])
            target_step_rms_before[layer_name] = self._rms_summary(diagnostics["target_step_rms_before"])
            target_step_rms[layer_name] = self._rms_summary(diagnostics["target_step_rms"])
            target_step_clip_rate[layer_name] = self._scalar_float(diagnostics["target_step_clip_rate"])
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
            self.record[name]["X"] = input[0].detach()
        return _dynamo_disable(hook)

    def _get_backward_hook(self, name):
        def hook(module, grad_input, grad_output):
            if not self._is_active_layer(name):
                return
            self.record[name]["dZ"] = grad_output[0].detach()
        return _dynamo_disable(hook)

    def reset_diagnostics(self):
        self._recorder.reset()

    def flush_diagnostics(self):
        return self._recorder.flush_diagnostics(
            enabled=self.diagnostics,
            layer_force_scales=self.layer_force_scales,
        )

    def flush_int_mac_diagnostics(self):
        return self._recorder.flush_int_mac(enabled=self.int_mac_diagnostics)

    def flush_quantization_stats(self):
        return self._recorder.flush_quantization()

    def flush_compute_stats(self):
        return self._recorder.flush_compute()

    def _should_collect_diagnostics(self) -> bool:
        if not self.diagnostics:
            return False
        return self._diagnostic_step_index % self.diagnostics_interval == 0

    def _should_collect_int_mac_diagnostics(self) -> bool:
        if not self.int_mac_diagnostics:
            return False
        return self._int_mac_step_index % self.int_mac_diagnostics_interval == 0

    def _record_diagnostics(self, layer_name, diagnostic_payload):
        if not self.diagnostics:
            return
        self._recorder.record_solver(layer_name, diagnostic_payload)

    def _record_int_mac_diagnostics(self, layer_name, diagnostic_payload):
        if not self.int_mac_diagnostics:
            return
        self._recorder.record_int_mac(layer_name, diagnostic_payload)

    def _record_quantization(self, layer_name, quant_stats):
        self._recorder.record_quantization(layer_name, quant_stats)

    def _record_compute_proxy(self, layer_name, *, M, D, K, sweeps, fixed_spin_pins: int = 1):
        self._recorder.record_compute_proxy(
            layer_name,
            M=M,
            D=D,
            K=K,
            sweeps=sweeps,
            coupling_quant_method=self.coupling_quant_method,
            coupling_quant_bits=self.coupling_quant_bits,
            fixed_spin_pins=fixed_spin_pins,
        )

    def step(self, *, capture_weights: bool = False) -> BinaryUpdateSnapshot | None:
        """Perform one block-coordinate update using the batched Ising Solver."""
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
            target_step = self._compute_target_step(name, module, dZ)
            new_W = self._solve_binary_from_step(
                module,
                X,
                target_step,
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
        return torch.where(weight >= 0, torch.ones_like(weight), -torch.ones_like(weight))

    def _scaled_grad_binary(self, module, dZ):
        if isinstance(module, BinaryLinear):
            scale = module.scale.detach().abs().view(1, -1).clamp_min(1e-8)
            return dZ.reshape(dZ.size(0), -1) * scale
        if isinstance(module, BinaryConv2d):
            scale = module.scale.detach().abs().view(1, -1, 1, 1).clamp_min(1e-8)
            return dZ * scale
        raise TypeError(f"Unsupported module type for binary target: {type(module)!r}")

    def _compute_target_step(self, layer_name, module, dZ):
        grad_binary = self._scaled_grad_binary(module, dZ)
        return self._target_step(layer_name, module, grad_binary)

    def _binary_target(self, layer_name, module, X, dZ, W_old):
        W_old_bin = self._sign_no_zero(W_old)
        if isinstance(module, BinaryLinear):
            Z_binary = F.linear(X.reshape(X.size(0), -1), W_old_bin, None)
        elif isinstance(module, BinaryConv2d):
            Z_binary = F.conv2d(
                X,
                W_old_bin,
                None,
                module.stride,
                module.padding,
                module.dilation,
                module.groups,
            )
        else:
            raise TypeError(f"Unsupported module type for binary target: {type(module)!r}")
        grad_binary = self._scaled_grad_binary(module, dZ)
        return Z_binary - self._target_step(layer_name, module, grad_binary)

    def _target_step(self, layer_name, module, grad_binary):
        divisor = self._update_target_rms(layer_name, module, grad_binary)
        normalized = self._normalize_target_gradient(grad_binary, divisor)
        target_step = self.eta * normalized
        target_step, target_step_rms_before, target_step_rms = self._clip_channel_rms(
            target_step, module, self.target_step_rms_max
        )

        abs_eta = abs(float(self.eta))
        normalized_rms = (
            target_step_rms_before / abs_eta
            if abs_eta > 0.0
            else torch.sqrt(
                normalized.detach().float().square().mean(
                    dim=self._target_reduce_dims(module), keepdim=True
                )
            )
        )
        diagnostics = self._target_rms_diagnostics[layer_name]
        diagnostics["normalized_rms"] = normalized_rms
        diagnostics["target_step_rms_before"] = target_step_rms_before
        diagnostics["target_step_rms"] = target_step_rms
        diagnostics["target_step_clip_rate"] = (
            0.0
            if self.target_step_rms_max is None
            else (target_step_rms_before > self.target_step_rms_max).float().mean()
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
        after = before.clamp_max(max_rms)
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
        zero_rms = torch.zeros_like(second_moment)
        self._target_rms_diagnostics[layer_name] = {
            "divisor": divisor,
            "floor_hit_rate": (raw_rms < self.target_rms_floor).float().mean(),
            "normalized_rms": zero_rms,
            "target_step_rms_before": zero_rms,
            "target_step_rms": zero_rms,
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
        if self.force_scale_mode == "sqrt_fan_in":
            force_scale = 1.0 / math.sqrt(fan_in)
            self._record_force_scale(layer_name, module, force_scale)
            return force_scale
        if self.force_scale_mode == "batch_rms":
            if force is None:
                raise ValueError("batch_rms force scaling requires the current force tensor")
            force_rms = torch.sqrt(torch.mean(force.detach() * force.detach()) + 1e-12).item()
            force_scale = 1.0 / max(force_rms, 1e-12)
            self._record_force_scale(layer_name, module, force_scale, force_rms=force_rms)
            return force_scale
        if self.force_scale_mode == "ema_force_rms":
            if force is None:
                raise ValueError("ema_force_rms force scaling requires the current force tensor")
            batch_rms = torch.sqrt(torch.mean(force.detach().float().square()) + 1e-12)
            key = layer_name or str(id(module))
            prev = self._force_rms_ema.get(key)
            if prev is None or prev.device != batch_rms.device:
                updated = batch_rms
            else:
                updated = prev.mul(0.95).add(batch_rms, alpha=0.05)
            self._force_rms_ema[key] = updated
            force_rms_val = float(updated.clamp_min(1e-6).item())
            force_scale = 1.0 / force_rms_val
            self._record_force_scale(layer_name, module, force_scale, force_rms=force_rms_val)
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
    def _conv_gram_and_residual(X, target_step, module, max_patch_rows=65536):
        """Accumulate J = X^T X / M and r = (2/M) X^T target_step directly without extra conv2d."""
        output_positions = target_step.shape[-2] * target_step.shape[-1]
        batch_chunk = max(1, int(max_patch_rows) // max(output_positions, 1))
        fan_in = module.weight.shape[1] * module.weight.shape[2] * module.weight.shape[3]
        output_channels = module.weight.shape[0]
        gram_sum = X.new_zeros((fan_in, fan_in))
        residual_sum = X.new_zeros((fan_in, output_channels))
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
            step_chunk = target_step[start:stop].permute(0, 2, 3, 1).reshape(-1, output_channels)
            gram_sum.add_(X_chunk.t() @ X_chunk)
            residual_sum.add_(X_chunk.t() @ step_chunk)
            row_count += X_chunk.shape[0]

        if row_count == 0:
            raise ValueError("cannot build convolutional QUBO from an empty batch")
        return gram_sum / row_count, 2.0 * (residual_sum / row_count).t()

    @staticmethod
    def _gradient_residual(J, H, W_old_bin) -> torch.Tensor:
        return H + 2.0 * (W_old_bin @ J)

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

    def _eta_schedule_factor(self) -> float:
        if self._initial_eta <= 0.0:
            return 1.0
        return max(0.0, float(self.eta) / self._initial_eta)

    def _apply_memory_fields(
        self,
        layer_name,
        J,
        H,
        W_old_bin,
        *,
        precomputed_residual=None,
        collect_diagnostics=True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        residual = (
            precomputed_residual
            if precomputed_residual is not None
            else self._gradient_residual(J, H, W_old_bin)
        )
        curvature_aligned = self.residual_scale_mode in {"curvature_aligned", "curvature_aligned_diag"}
        per_coord_diag = self.residual_scale_mode == "curvature_aligned_diag"
        acc_curvature_aligned = self.accumulator_scale_mode == "curvature_aligned"

        if curvature_aligned or acc_curvature_aligned:
            if per_coord_diag:
                diag_scale = J.detach().diag().float().clamp_min(1e-4).unsqueeze(0)
            else:
                diag_scale = J.detach().diag().float().mean().clamp_min(1e-4)
            eta_factor = self._eta_schedule_factor()
            acc_eta_factor = self.accumulator_eta_floor + (1.0 - self.accumulator_eta_floor) * eta_factor
        else:
            diag_scale = None
            eta_factor = 1.0
            acc_eta_factor = 1.0

        # Base linear field: in curvature_aligned mode, align channel-normalized residual
        # to the single-bit quadratic curvature barrier 2*J_diag (annealed with eta_factor).
        if curvature_aligned:
            res_rms_raw = torch.sqrt(
                residual.detach().float().square().mean(dim=1, keepdim=True)
            )
            nonzero_mask = res_rms_raw > 1e-12
            safe_rms = res_rms_raw.clamp_min(1e-12)
            normalized_res = torch.where(nonzero_mask, residual.float() / safe_rms, torch.zeros_like(residual.float()))
            base_h_anchor = H - residual  # == -2 * (W_old_bin @ J)
            scaled_residual = (self.residual_alpha * eta_factor) * diag_scale * normalized_res
            H_base = base_h_anchor + scaled_residual.to(H.dtype)
        else:
            H_base = H

        if self.accumulator_bits == 0:
            if curvature_aligned:
                effective_gamma = (self.gamma * diag_scale).expand(H.shape[0], H.shape[1] if per_coord_diag else 1)
            else:
                residual_rms = torch.sqrt(
                    residual.detach().float().square().mean(dim=1, keepdim=True)
                )
                effective_gamma = self.gamma * residual_rms
            H_total = H_base - effective_gamma.to(H.dtype) * W_old_bin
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
        if curvature_aligned:
            effective_gamma = (self.gamma * diag_scale).expand(H.shape[0], H.shape[1] if per_coord_diag else 1)
        else:
            effective_gamma = self.gamma * residual_rms

        if acc_curvature_aligned:
            acc_scale = (self.accumulator_mu * acc_eta_factor) * diag_scale
            accumulator_field = -acc_scale * state.to(residual_rms.dtype) / 7.0
        else:
            accumulator_field = (
                -self.accumulator_mu * residual_rms * state.to(residual_rms.dtype) / 7.0
            )
        H_total = (
            H_base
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

    def _finalize_solve_result(
        self,
        result,
        init_states,
        dev,
        *,
        layer_name,
        diagnostics,
        memory_metrics,
    ):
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
        self._record_int_mac_diagnostics(
            layer_name, getattr(self.ising_solver, "last_int_mac_diagnostics", None)
        )
        return result.to(dtype=torch.float32, device=dev)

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
        fixed_spin_pins=1,
    ):
        kwargs = {
            "init_states": init_states,
            "force_scale": force_scale,
            "diagnostics": diagnostics,
        }
        if int_mac_diagnostics:
            kwargs["int_mac_diagnostics"] = True
            kwargs["int_mac_meta"] = int_mac_meta
        if fixed_spin_pins != 1:
            kwargs["fixed_spin_pins"] = fixed_spin_pins
        result = self.ising_solver.solve_batch(J_aug, **kwargs)
        return self._finalize_solve_result(
            result,
            init_states,
            dev,
            layer_name=layer_name,
            diagnostics=diagnostics,
            memory_metrics=memory_metrics,
        )

    def _quantize_couplings(
        self,
        J_aug,
        layer_name,
        *,
        int_mac_diagnostics=False,
        collect_stats=True,
    ):
        result = quantize_augmented_couplings(
            J_aug,
            method=self.coupling_quant_method,
            bits=self.coupling_quant_bits,
            collect_stats=collect_stats,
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

    def _can_use_factored_path(self, *, int_mac_diagnostics: bool) -> bool:
        return (
            not int_mac_diagnostics
            and hasattr(self.ising_solver, "solve_batch_factored")
            and self.coupling_quant_method in FACTORED_SUPPORTED_METHODS
            and "_force_scale" not in self.__dict__
        )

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
        precomputed_residual=None,
    ):
        W_old_bin = self._sign_no_zero(W_old_flat)
        H, effective_gamma, memory_metrics = self._apply_memory_fields(
            layer_name,
            J,
            H,
            W_old_bin,
            precomputed_residual=precomputed_residual,
            collect_diagnostics=diagnostics,
        )
        if layer_name is not None:
            self._effective_gamma_tensors[layer_name] = effective_gamma.detach()

        if self.h_clip_ratio is not None:
            diag_scale = J.detach().diag().float().mean().clamp_min(1e-4)
            h_limit = self.h_clip_ratio * math.sqrt(float(J.shape[0])) * diag_scale
            H = H.clamp(-h_limit.to(H.dtype), h_limit.to(H.dtype))

        pins = self.fixed_spin_pins
        self._record_compute_proxy(
            layer_name,
            M=sample_count,
            D=J.shape[0],
            K=H.shape[0],
            sweeps=getattr(self.ising_solver, "num_sweeps", 0),
            fixed_spin_pins=pins,
        )

        use_qcf = (
            self.quant_field_correction
            and self.coupling_quant_method == "int_sym_augmented"
        )
        if self._can_use_factored_path(int_mac_diagnostics=int_mac_diagnostics):
            quantized = quantize_factored_couplings(
                J,
                H,
                method=self.coupling_quant_method,
                bits=self.coupling_quant_bits,
                fixed_spin_pins=pins,
                collect_stats=diagnostics,
                balanced_pin_rounding=use_qcf,
                quant_field_correction_W=W_old_bin if use_qcf else None,
            )
            self._record_quantization(layer_name, quantized.stats)
            initial_force = None
            if self.force_scale_mode in {"batch_rms", "ema_force_rms"}:
                initial_force = -2.0 * (
                    W_old_bin @ quantized.J0_value.t()
                    + float(quantized.fixed_spin_pins) * quantized.half_h_value
                )
            force_scale = self._force_scale(module, layer_name, force=initial_force)
            result = self.ising_solver.solve_batch_factored(
                quantized.J0_value,
                quantized.half_h_value,
                init_states=W_old_bin,
                force_scale=force_scale,
                diagnostics=diagnostics,
                fixed_spin_pins=quantized.fixed_spin_pins,
            )
            solved = self._finalize_solve_result(
                result,
                W_old_bin,
                dev,
                layer_name=layer_name,
                diagnostics=diagnostics,
                memory_metrics=memory_metrics,
            )
            return solved.reshape(output_shape)

        if use_qcf:
            q_dense = materialize_split_pin_j_aug_int8(
                J,
                H,
                bits=self.coupling_quant_bits,
                fixed_spin_pins=pins,
                quant_field_correction_W=W_old_bin,
                collect_stats=diagnostics or int_mac_diagnostics,
            )
            self._record_quantization(layer_name, q_dense.stats)
            J_aug = q_dense.value
            int_meta = None
            if int_mac_diagnostics and q_dense.code is not None and q_dense.scale is not None:
                int_meta = {
                    "method": self.coupling_quant_method,
                    "bits": self.coupling_quant_bits,
                    "source": "augmented_fixed_spin",
                    "encoding": "symmetric",
                    "scale": q_dense.scale.detach(),
                    "zero_point": None,
                    "qmin": q_dense.qmin,
                    "qmax": q_dense.qmax,
                    "J_aug_code": q_dense.code.detach(),
                    "force_multiplier": self.int_mac_force_multiplier,
                    "beta_effective_multiplier": self.int_mac_beta_multiplier,
                }
        else:
            J_aug_complete = augment_couplings(J, H, fixed_spin_pins=pins)
            J_aug, int_meta = self._quantize_couplings(
                J_aug_complete,
                layer_name,
                int_mac_diagnostics=int_mac_diagnostics,
                collect_stats=diagnostics or int_mac_diagnostics,
            )
        initial_force = None
        if self.force_scale_mode in {"batch_rms", "ema_force_rms"} or "_force_scale" in self.__dict__:
            fixed_spin = torch.ones(W_old_bin.shape[0], pins, dtype=W_old_bin.dtype, device=W_old_bin.device)
            initial_state_aug = torch.cat([W_old_bin, fixed_spin], dim=1)
            initial_force = -2.0 * torch.bmm(
                initial_state_aug.unsqueeze(1),
                J_aug.transpose(1, 2),
            ).squeeze(1)[:, :-pins]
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
            fixed_spin_pins=pins,
        )
        return result.reshape(output_shape)

    def _solve_binary_from_step(
        self,
        module,
        X,
        target_step,
        W_old,
        layer_name=None,
        diagnostics=False,
        int_mac_diagnostics=False,
    ):
        dev = X.device
        if isinstance(module, BinaryLinear):
            X_2d = X.reshape(X.size(0), -1)
            step_2d = target_step.reshape(target_step.size(0), -1)
            W_old_bin = self._sign_no_zero(W_old)
            J = self._gram_matrix(X_2d)
            residual = 2.0 * ((X_2d.t() @ step_2d) / X_2d.shape[0]).t()
            H = residual - 2.0 * (W_old_bin @ J)
            return self._solve_direct_binary_couplings(
                J,
                H,
                W_old,
                module,
                dev,
                W_old.shape,
                sample_count=X_2d.shape[0],
                layer_name=layer_name,
                diagnostics=diagnostics,
                int_mac_diagnostics=int_mac_diagnostics,
                precomputed_residual=residual,
            )
        if isinstance(module, BinaryConv2d):
            Cout = module.weight.shape[0]
            W_old_flat = W_old.reshape(Cout, -1)
            W_old_bin = self._sign_no_zero(W_old_flat)
            J, residual = self._conv_gram_and_residual(X, target_step, module)
            H = residual - 2.0 * (W_old_bin @ J)
            return self._solve_direct_binary_couplings(
                J,
                H,
                W_old_flat,
                module,
                dev,
                W_old.shape,
                sample_count=X.shape[0] * target_step.shape[-2] * target_step.shape[-1],
                layer_name=layer_name,
                diagnostics=diagnostics,
                int_mac_diagnostics=int_mac_diagnostics,
                precomputed_residual=residual,
            )
        raise TypeError(f"Unsupported binary module type: {type(module)!r}")

    def _solve_binary_batched(
        self,
        module,
        X,
        Z_tilde,
        W_old,
        layer_name=None,
        diagnostics=False,
        int_mac_diagnostics=False,
    ):
        dev = X.device
        if isinstance(module, BinaryLinear):
            return self._solve_linear_batched(
                X, Z_tilde, W_old, module, dev, layer_name, diagnostics, int_mac_diagnostics
            )
        if isinstance(module, BinaryConv2d):
            return self._solve_conv2d_batched(
                X, Z_tilde, W_old, module, dev, layer_name, diagnostics, int_mac_diagnostics
            )
        raise TypeError(f"Unsupported binary module type: {type(module)!r}")

    def _solve_linear_batched(
        self, X, Z_tilde, W_old, module, dev, layer_name=None, diagnostics=False, int_mac_diagnostics=False
    ):
        X_2d = X.reshape(X.size(0), -1)
        Z_2d = Z_tilde.reshape(Z_tilde.size(0), -1)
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

    def _solve_conv2d_batched(
        self, X, Z_tilde, W_old, module, dev, layer_name=None, diagnostics=False, int_mac_diagnostics=False
    ):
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

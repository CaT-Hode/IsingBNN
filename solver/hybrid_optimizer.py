import torch
import torch.nn.functional as F

from models.bnn import BinaryConv2d, BinaryLinear
from solver.quantization import quantize_couplings, quantize_couplings_with_int_metadata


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
        gamma=None,
        target_domain="binary_unscaled",
        force_scale_mode="theoretical_bound",
        force_bound_coeff=None,
        force_target_bound=None,
        diagnostics=False,
        diagnostics_interval=1,
        int_mac_diagnostics=False,
        int_mac_diagnostics_interval=1,
        int_mac_force_multiplier=-2.0,
        int_mac_beta_multiplier=1.0,
        coupling_quant_method="none",
        coupling_quant_bits=8,
        coupling_quant_target="both",
    ):
        self.model = model
        self.ising_solver = ising_solver
        self.eta = eta
        self.ignored_gamma = gamma
        self.target_domain = target_domain
        self.force_scale_mode = force_scale_mode
        self.force_bound_coeff = force_bound_coeff
        self.force_target_bound = force_target_bound
        self.ignored_force_scale_multiplier = force_bound_coeff is not None or force_target_bound is not None
        self.diagnostics = diagnostics
        self.diagnostics_interval = max(1, int(diagnostics_interval))
        self.int_mac_diagnostics = int_mac_diagnostics
        self.int_mac_diagnostics_interval = max(1, int(int_mac_diagnostics_interval))
        self.int_mac_force_multiplier = float(int_mac_force_multiplier)
        self.int_mac_beta_multiplier = float(int_mac_beta_multiplier)
        self.coupling_quant_method = coupling_quant_method
        self.coupling_quant_bits = coupling_quant_bits
        self.coupling_quant_target = coupling_quant_target
        self._diagnostic_step_index = 0
        self._int_mac_step_index = 0
        self._diagnostic_epoch = {}
        self._int_mac_epoch = {}
        self._quantization_epoch = {}
        self._compute_epoch = {}
        self.record = {}
        self.layer_force_scales = {}
        
        self._register_hooks()

    def _register_hooks(self):
        for name, module in self._iter_binary_modules():
            module.register_forward_hook(self._get_forward_hook(name))
            module.register_full_backward_hook(self._get_backward_hook(name))

    def _iter_binary_modules(self):
        for name, module in self.model.named_modules():
            if isinstance(module, (BinaryConv2d, BinaryLinear)):
                yield name, module

    def _get_forward_hook(self, name):
        def hook(module, input, output):
            if name not in self.record:
                self.record[name] = {}
            self.record[name]['X'] = input[0].detach()
            self.record[name]['Z'] = output.detach()
        return _dynamo_disable(hook)

    def _get_backward_hook(self, name):
        def hook(module, grad_input, grad_output):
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
                if key in {"method", "bits", "target"} or key.endswith("_fp8_dtype"):
                    layer_payload[key] = value
                elif key == "quantized_element_ops":
                    layer_payload[key] = value
                    layer_payload[f"{key}_per_batch"] = value / count
                elif key.endswith("_max"):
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
        accumulator["target"] = quant_stats.get("target")
        accumulator["quantized_element_ops"] = accumulator.get("quantized_element_ops", 0.0) + float(
            quant_stats.get("quantized_element_ops") or 0.0
        )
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
            "ising_quant_element_ops_proxy": quant_element_ops,
        }.items():
            accumulator[key] = accumulator.get(key, 0.0) + float(value)
            accumulator[f"{key}_per_batch"] = accumulator.get(f"{key}_per_batch", 0.0) + float(value)

    def step(self):
        """
        Perform one block-coordinate update using the batched Ising Solver.
        Features adaptive gradient normalization for Z_tilde objective target generation.
        """
        collect_diagnostics = self._should_collect_diagnostics()
        collect_int_mac_diagnostics = self._should_collect_int_mac_diagnostics()
        for name, module in self._iter_binary_modules():
            rec = self._layer_record(name)
            if rec is None:
                continue

            X = rec["X"]
            dZ = rec["dZ"]
            W_old = module.weight.detach()
            Z_tilde = self._binary_target(module, X, dZ, W_old)
            new_W = self._solve_binary_batched(
                module,
                X,
                Z_tilde,
                W_old,
                name,
                collect_diagnostics,
                collect_int_mac_diagnostics,
            )

            with torch.no_grad():
                module.weight.data.copy_(new_W)

        self.record.clear()
        self._diagnostic_step_index += 1
        self._int_mac_step_index += 1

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

    def _binary_target(self, module, X, dZ, W_old):
        if self.target_domain != "binary_unscaled":
            raise ValueError(f"Unsupported ising target domain: {self.target_domain}")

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

        grad_binary_norm = grad_binary / (grad_binary.std() + 1e-8)
        return Z_binary - self.eta * grad_binary_norm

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
            "ignored_force_scale_multiplier": self.ignored_force_scale_multiplier,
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

    def _solve_ising_tensor(
        self,
        J,
        H,
        init_states,
        dev,
        *,
        force_scale=1.0,
        layer_name=None,
        diagnostics=False,
        int_mac_diagnostics=False,
        int_mac_meta=None,
    ):
        kwargs = {
            "init_states": init_states,
            "force_scale": force_scale,
            "diagnostics": diagnostics,
        }
        if int_mac_diagnostics:
            kwargs["int_mac_diagnostics"] = True
            kwargs["int_mac_meta"] = int_mac_meta
        result = self.ising_solver.solve_batch(J, H, **kwargs)
        self._record_diagnostics(layer_name, getattr(self.ising_solver, "last_diagnostics", None))
        self._record_int_mac_diagnostics(layer_name, getattr(self.ising_solver, "last_int_mac_diagnostics", None))
        return torch.as_tensor(result, dtype=torch.float32, device=dev)

    def _quantize_couplings(self, J, H, layer_name, *, int_mac_diagnostics=False):
        if int_mac_diagnostics:
            J_q, H_q, stats, int_meta = quantize_couplings_with_int_metadata(
                J,
                H,
                method=self.coupling_quant_method,
                bits=self.coupling_quant_bits,
                target=self.coupling_quant_target,
            )
        else:
            J_q, H_q, stats = quantize_couplings(
                J,
                H,
                method=self.coupling_quant_method,
                bits=self.coupling_quant_bits,
                target=self.coupling_quant_target,
            )
            int_meta = None
        if int_meta is not None:
            int_meta = dict(int_meta)
            int_meta["force_multiplier"] = self.int_mac_force_multiplier
            int_meta["beta_effective_multiplier"] = self.int_mac_beta_multiplier
        self._record_quantization(layer_name, stats)
        return J_q, H_q, int_meta

    @staticmethod
    def _continuous_binary_stats(W_old, dims):
        mean = W_old.mean(dim=dims, keepdim=True)
        alpha = (W_old - mean).abs().mean(dim=dims, keepdim=True) + 1e-8
        alpha_flat = alpha.reshape(W_old.shape[0], 1)
        W_prox = (W_old - mean).reshape(W_old.shape[0], -1) / alpha_flat
        return mean, alpha, alpha_flat, W_prox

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
        W_old_bin = self._sign_no_zero(W_old_flat)
        H = self._qubo_bias(X_mat, Z_mat)
        J, H, int_meta = self._quantize_couplings(J, H, layer_name, int_mac_diagnostics=int_mac_diagnostics)
        initial_force = -2.0 * (W_old_bin @ J.t()) - H
        self._record_compute_proxy(
            layer_name,
            M=X_mat.shape[0],
            D=X_mat.shape[1],
            K=H.shape[0],
            sweeps=getattr(self.ising_solver, "num_sweeps", 0),
        )
        result = self._solve_ising_tensor(
            J,
            H,
            W_old_bin,
            dev,
            force_scale=self._force_scale(module, layer_name, force=initial_force),
            layer_name=layer_name,
            diagnostics=diagnostics,
            int_mac_diagnostics=int_mac_diagnostics and int_meta is not None,
            int_mac_meta=int_meta,
        )
        return result.reshape(output_shape)

    def _solve_shadow_binary_problem(self, X_mat, Z_mat, W_old, dev, dims):
        J = self._gram_matrix(X_mat)
        mean, alpha, alpha_flat, W_prox = self._continuous_binary_stats(W_old, dims)
        Z_mat_norm = Z_mat / alpha_flat.t()
        H = self._qubo_bias(X_mat, Z_mat_norm)

        init_states = torch.sign(W_prox)
        result = self._solve_ising_tensor(J, H, init_states, dev)
        return result.reshape(W_old.shape) * alpha + mean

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

        if getattr(module, "direct", False):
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

        return self._solve_shadow_binary_problem(X_2d, Z_2d, W_old, dev, dims=1)

    def _solve_conv2d_batched(self, X, Z_tilde, W_old, module, dev, layer_name=None, diagnostics=False, int_mac_diagnostics=False):
        """
        Batched solve for Conv2d layer.
        im2col unfold -> shared J, per-filter h vectors -> single batched solve.
        """
        _, Cin, _, _ = X.shape
        Cout, _, K_H, K_W = module.weight.shape
        fan_in = Cin * K_H * K_W
        
        # im2col on GPU
        X_unfold = F.unfold(X, kernel_size=module.kernel_size, 
                            dilation=module.dilation, 
                            padding=module.padding, 
                            stride=module.stride) 
        X_mat = X_unfold.transpose(1, 2).reshape(-1, fan_in)       # [N*L, fan_in]
        Z_mat = Z_tilde.permute(0, 2, 3, 1).reshape(-1, Cout)     # [N*L, Cout]

        if getattr(module, "direct", False):
            return self._solve_direct_binary_problem(
                X_mat,
                Z_mat,
                W_old.reshape(Cout, -1),
                module,
                dev,
                W_old.shape,
                layer_name,
                diagnostics,
                int_mac_diagnostics,
            )

        return self._solve_shadow_binary_problem(X_mat, Z_mat, W_old, dev, dims=(1, 2, 3))

    def _solve_fixed_point_batched(self, X, Z_tilde, W_old, module, dev):
        return self._solve_int8_fixed_point_batched(X, Z_tilde, W_old, module, dev)

    def _solve_int8_fixed_point_batched(self, X, Z_tilde, W_old, module, dev):
        """
        Bit-Expansion solver for INT8 Fixed-Point layers.
        Maps each INT8 weight to 7 binary spins (symmetric [-127, 127] mapping).

        Reserved for future INT8 Ising experiments; the current training path
        only wires BinaryConv2d/BinaryLinear through binary_unscaled QUBO.
        """
        # 1. Prepare base problem dimensions and unfolded inputs
        if isinstance(module, torch.nn.Conv2d):
            _, Cin, _, _ = X.shape
            Cout, _, K_H, K_W = module.weight.shape
            fan_in = Cin * K_H * K_W
            X_unfold = F.unfold(X, kernel_size=module.kernel_size, dilation=module.dilation, 
                                padding=module.padding, stride=module.stride)
            X_mat = X_unfold.transpose(1, 2).reshape(-1, fan_in)
            Z_mat = Z_tilde.permute(0, 2, 3, 1).reshape(-1, Cout)
        else: # Linear
            X_mat = X.view(X.size(0), -1)
            Z_mat = Z_tilde.view(Z_tilde.size(0), -1)
            Cout, fan_in = W_old.shape
            
        M = X_mat.shape[0]
        
        # 2. BNext Dynamic Scale Calculation (Per Channel/Filter)
        # scaling_factor = 2 * mean(|W|)
        W_orig = W_old.reshape(Cout, fan_in)
        scaling_factor = 2.0 * torch.mean(torch.abs(W_orig), dim=1, keepdim=True).detach()
        W_norm = W_orig / (scaling_factor + 1e-8)
        
        # max_val = max(|W_norm|)
        max_val = torch.amax(torch.abs(W_norm), dim=1, keepdim=True).detach()
        total_scale = (scaling_factor * max_val) + 1e-8  # [Cout, 1]
        
        # 3. Bit coefficients (Symmetric 7-bit: [-127, 127])
        # Mapping w = total_scale * sum( (2^k/127) * s_k )
        bits = 7
        c = torch.tensor([2**i for i in range(bits)], dtype=torch.float32, device=dev) / 127.0
        
        # 4. Normalize Base Problem by Total Scale
        # Adjust Z_tilde to isolate the sum(c_u s_u) part
        Z_mat_norm = Z_mat / total_scale.t() # [N_batch*L, Cout] / [1, Cout]
        
        # J_base = X^T X / M
        J_base = (X_mat.t() @ X_mat) / M  # [fan_in, fan_in]
        
        # H_base = -2.0 * (X^T @ Z_mat_norm) / M
        H_base = -2.0 * (X_mat.t() @ Z_mat_norm) / M  # [fan_in, Cout]
        
        # 5. Bit-Expansion Hamiltonian 
        ccT = c.unsqueeze(1) @ c.unsqueeze(0)  # [bits, bits]
        J_exp = torch.kron(J_base, ccT)
        
        # Expanded H [Cout, fan_in * 7]
        # W_prox = (W_orig / total_scale) - normalizing shadow weights to [-1, 1]
        W_prox = (W_orig - W_orig.mean(dim=1, keepdim=True)) / total_scale
        H_comp = H_base.t()  # [Cout, fan_in]
        H_exp = torch.kron(H_comp, c)  # [Cout, fan_in * bits]
        
        # 6. Map shadow weights to bitwise initial states (Warm start)
        W_init_val = (W_prox * 127.0).clamp(-127, 127).round().long()
        init_states = []
        for v in W_init_val: # per filter
            bits_list = []
            for i in range(fan_in):
                # Decompose int v_i into 7 spins
                val = v[i].item()
                spins = []
                # Greedily decompose from largest bit
                for b in range(bits-1, -1, -1):
                    power = 2**b
                    if val >= power:
                        spins.append(1.0)
                        val -= power
                    elif val <= -power:
                        spins.append(-1.0)
                        val += power
                    else:
                        spins.append(1.0 if val >= 0 else -1.0)
                bits_list.append(torch.tensor(spins[::-1], device=dev))
            init_states.append(torch.cat(bits_list))
        init_states = torch.stack(init_states) # [Cout, fan_in * 7]
        
        # 6. Solve Expanded Ising Problem
        result_bits = self.ising_solver.solve_batch(J_exp, H_exp, init_states=init_states)
        result_bits = torch.tensor(result_bits, dtype=torch.float32, device=dev) # [Cout, fan_in * 7]
        
        # 8. Recompose weights from bits: w = total_scale * sum(c_u * s_u)
        s_reshaped = result_bits.view(Cout, fan_in, bits)
        w_norm_recomposed = (s_reshaped * c).sum(dim=2) # [Cout, fan_in]
        
        w_recomposed = w_norm_recomposed * total_scale
        return w_recomposed.reshape(W_old.shape)

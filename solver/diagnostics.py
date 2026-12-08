from __future__ import annotations

import math

import torch


class IsingDiagnosticsRecorder:
    """Epoch-level accumulator for Ising solver, INT-MAC, quantization, and compute diagnostics."""

    def __init__(self) -> None:
        self.diagnostic_epoch: dict[str, dict] = {}
        self.int_mac_epoch: dict[str, dict] = {}
        self.quantization_epoch: dict[str, dict] = {}
        self.compute_epoch: dict[str, dict] = {}

    def reset(self) -> None:
        self.diagnostic_epoch = {}
        self.int_mac_epoch = {}
        self.quantization_epoch = {}
        self.compute_epoch = {}

    @staticmethod
    def _empty_distribution_accumulator() -> dict:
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
    def _merge_distribution(accumulator: dict, stats: dict) -> None:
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
        for key in ("overflow_int16_count", "overflow_int24_count", "overflow_int32_count"):
            accumulator[key] += int(stats.get(key) or 0)
        for key in ("abs_hist_counts", "signed_hist_counts"):
            counts = stats.get(key)
            if not counts:
                continue
            if accumulator[key] is None:
                accumulator[key] = [0 for _ in counts]
            accumulator[key] = [
                current + int(incoming)
                for current, incoming in zip(accumulator[key], counts, strict=True)
            ]
        for key in ("abs_hist_labels", "signed_hist_labels"):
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
    def _finalize_distribution(cls, accumulator: dict) -> dict:
        count = int(accumulator.get("count") or 0)
        if count <= 0:
            return {"count": 0}
        mean = accumulator["sum"] / count
        variance = max(accumulator["sq_sum"] / count - mean * mean, 0.0)
        abs_max = float(accumulator["abs_max"])
        required_bits = 1 if abs_max <= 0 else int(math.ceil(math.log2(abs_max + 1.0)) + 1)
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
        for percentile in (50.0, 90.0, 95.0, 99.0, 99.9):
            key = f"abs_p{str(percentile).replace('.', '_')}"
            payload[key] = cls._percentile_from_abs_hist(
                payload["abs_hist_counts"],
                payload["abs_hist_labels"],
                percentile,
            )
        return payload

    @staticmethod
    def _scalar_stats(values: list[float]) -> dict | None:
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

    def record_solver(self, layer_name: str | None, diagnostic_payload: dict | None) -> None:
        if layer_name is None or not diagnostic_payload:
            return
        accumulator = self.diagnostic_epoch.setdefault(layer_name, {"count": 0})
        accumulator["count"] += 1
        for key, value in diagnostic_payload.items():
            if value is None:
                continue
            scalar = float(value.item()) if isinstance(value, torch.Tensor) else float(value)
            if key == "beta_force_abs_max":
                accumulator[key] = max(accumulator.get(key, float("-inf")), scalar)
            else:
                accumulator[key] = accumulator.get(key, 0.0) + scalar

    def record_int_mac(self, layer_name: str | None, diagnostic_payload: dict | None) -> None:
        if layer_name is None or not diagnostic_payload:
            return
        accumulator = self.int_mac_epoch.setdefault(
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
        for key in ("method", "bits", "source", "encoding", "qmin", "qmax"):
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
        for key in ("mac_int_pre_scale", "force_int_pre_scale", "initial_force_int_pre_scale"):
            self._merge_distribution(accumulator[key], diagnostic_payload.get(key) or {})

    def record_quantization(self, layer_name: str | None, quant_stats: dict | None) -> None:
        if layer_name is None or not quant_stats:
            return
        accumulator = self.quantization_epoch.setdefault(layer_name, {"count": 0})
        accumulator["count"] += 1
        accumulator["method"] = quant_stats.get("method")
        accumulator["bits"] = quant_stats.get("bits")
        accumulator["source"] = quant_stats.get("source")
        if "fixed_spin_pins" in quant_stats:
            accumulator["fixed_spin_pins"] = quant_stats["fixed_spin_pins"]
        accumulator["quantized_element_ops"] = accumulator.get("quantized_element_ops", 0.0) + float(
            quant_stats.get("quantized_element_ops") or 0.0
        )
        for key in ("mse", "relative_mse", "zero_rate", "saturation_rate", "scale_mean", "scale_min"):
            if key in quant_stats and quant_stats[key] is not None:
                accumulator[key] = accumulator.get(key, 0.0) + float(quant_stats[key])
        for key in ("max_abs_error", "scale_max"):
            if key in quant_stats and quant_stats[key] is not None:
                accumulator[key] = max(accumulator.get(key, 0.0), float(quant_stats[key]))
        if "fp8_dtype" in quant_stats:
            accumulator["fp8_dtype"] = quant_stats["fp8_dtype"]

    def record_compute_proxy(
        self,
        layer_name: str | None,
        *,
        M: int,
        D: int,
        K: int,
        sweeps: int,
        coupling_quant_method: str,
        coupling_quant_bits: int,
        fixed_spin_pins: int = 1,
    ) -> None:
        if layer_name is None:
            return
        d_ext = D + fixed_spin_pins
        j_mac = M * D * D
        h_mac = M * D * K
        initial_force_mac = K * D * D
        solver_mac = K * d_ext * d_ext * (1 + 2 * sweeps)
        pbit_element_ops = K * d_ext * sweeps
        j_aug_memory_writes = K * d_ext * d_ext
        j_aug_elements = K * d_ext * d_ext
        logical_bytes_per_element = (
            4 if coupling_quant_method == "none" else math.ceil(coupling_quant_bits / 8)
        )
        j_aug_logical_bytes = j_aug_elements * logical_bytes_per_element
        quant_element_ops = D * D + K * D
        accumulator = self.compute_epoch.setdefault(layer_name, {"count": 0})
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

    def flush_diagnostics(self, *, enabled: bool, layer_force_scales: dict) -> dict | None:
        if not enabled:
            return None
        payload = {}
        for layer_name, accumulator in self.diagnostic_epoch.items():
            count = max(accumulator.get("count", 0), 1)
            layer_payload = {
                key: value / count
                for key, value in accumulator.items()
                if key not in {"count", "beta_force_abs_max"}
            }
            layer_payload["num_records"] = accumulator.get("count", 0)
            layer_payload["beta_force_abs_max"] = accumulator.get("beta_force_abs_max", 0.0)
            if layer_name in layer_force_scales:
                layer_payload.update(layer_force_scales[layer_name])
            payload[layer_name] = layer_payload
        self.diagnostic_epoch = {}
        return payload or None

    def flush_int_mac(self, *, enabled: bool) -> dict | None:
        if not enabled:
            return None
        payload = {}
        for layer_name, accumulator in self.int_mac_epoch.items():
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
            for key in ("mac_int_pre_scale", "force_int_pre_scale", "initial_force_int_pre_scale"):
                layer_payload[key] = self._finalize_distribution(accumulator[key])
            payload[layer_name] = layer_payload
        self.int_mac_epoch = {}
        return payload or None

    def flush_quantization(self) -> dict | None:
        payload = {}
        for layer_name, accumulator in self.quantization_epoch.items():
            count = max(accumulator.get("count", 0), 1)
            layer_payload = {"num_records": accumulator.get("count", 0)}
            for key, value in accumulator.items():
                if key == "count":
                    continue
                if key in {"method", "bits", "source", "fixed_spin_pins"} or key.endswith("_fp8_dtype"):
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
        self.quantization_epoch = {}
        return payload or None

    def flush_compute(self) -> dict | None:
        payload = {}
        for layer_name, accumulator in self.compute_epoch.items():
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
        self.compute_epoch = {}
        return payload or None

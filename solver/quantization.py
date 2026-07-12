from __future__ import annotations

import math
from dataclasses import dataclass

import torch


EPS = 1e-12


@dataclass(frozen=True)
class QuantizedTensor:
    value: torch.Tensor
    stats: dict
    code: torch.Tensor | None = None
    centered_code: torch.Tensor | None = None
    scale: torch.Tensor | None = None
    zero_point: torch.Tensor | None = None
    qmin: int | None = None
    qmax: int | None = None


def _base_stats(original: torch.Tensor, quantized: torch.Tensor, *, method: str, bits: int | None, target: str, scale=None) -> dict:
    diff = quantized - original
    mse = torch.mean(diff * diff).item() if original.numel() else 0.0
    denom = torch.mean(original.detach() * original.detach()).item() if original.numel() else 0.0
    zero_rate = torch.mean((quantized == 0).float()).item() if quantized.numel() else 0.0
    payload = {
        "method": method,
        "bits": bits,
        "target": target,
        "mse": float(mse),
        "relative_mse": float(mse / max(denom, EPS)),
        "max_abs_error": float(diff.detach().abs().max().item()) if diff.numel() else 0.0,
        "zero_rate": float(zero_rate),
    }
    if scale is not None:
        if isinstance(scale, torch.Tensor):
            payload["scale_mean"] = float(scale.detach().float().mean().item())
            payload["scale_min"] = float(scale.detach().float().min().item())
            payload["scale_max"] = float(scale.detach().float().max().item())
        else:
            payload["scale"] = float(scale)
    return payload


def _joint_stats(J: torch.Tensor, H: torch.Tensor, *, method: str, bits: int, target: str, scale=None, zero_point=None, source: str) -> dict:
    payload = {
        "method": method,
        "bits": bits,
        "target": target,
        "source": source,
    }
    if scale is not None:
        if isinstance(scale, torch.Tensor):
            payload["scale_mean"] = float(scale.detach().float().mean().item())
            payload["scale_min"] = float(scale.detach().float().min().item())
            payload["scale_max"] = float(scale.detach().float().max().item())
        else:
            payload["scale"] = float(scale)
    if zero_point is not None:
        payload["zero_point"] = float(zero_point.detach().float().item() if isinstance(zero_point, torch.Tensor) else zero_point)
    payload["J_elements"] = int(J.numel())
    payload["H_elements"] = int(H.numel())
    return payload


def _round_stochastic(x: torch.Tensor) -> torch.Tensor:
    lower = torch.floor(x)
    prob = (x - lower).clamp(0.0, 1.0)
    return lower + (torch.rand_like(prob) < prob).to(x.dtype)


def _int_sym_tensor(x: torch.Tensor, bits: int, *, stochastic: bool = False) -> QuantizedTensor:
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax
    if qmax <= 0:
        raise ValueError("symmetric quantization requires at least 2 bits")
    max_abs = x.detach().abs().max()
    scale = max_abs / qmax if max_abs > 0 else x.new_tensor(1.0)
    scaled = x / scale
    rounded = _round_stochastic(scaled) if stochastic else torch.round(scaled)
    q = rounded.clamp(qmin, qmax)
    y = q * scale
    stats = _base_stats(x, y, method="int_sym_tensor", bits=bits, target="", scale=scale)
    stats["saturation_rate"] = float(torch.mean((q.abs() >= qmax).float()).item()) if q.numel() else 0.0
    return QuantizedTensor(y, stats, code=q, centered_code=q, scale=scale, qmin=qmin, qmax=qmax)


def _int_sym_with_scale(x: torch.Tensor, bits: int, scale: torch.Tensor, *, method: str, stochastic: bool = False) -> QuantizedTensor:
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax
    if qmax <= 0:
        raise ValueError("symmetric quantization requires at least 2 bits")
    scaled = x / scale
    rounded = _round_stochastic(scaled) if stochastic else torch.round(scaled)
    q = rounded.clamp(qmin, qmax)
    y = q * scale
    stats = _base_stats(x, y, method=method, bits=bits, target="", scale=scale)
    stats["saturation_rate"] = float(torch.mean((q.abs() >= qmax).float()).item()) if q.numel() else 0.0
    return QuantizedTensor(y, stats, code=q, centered_code=q, scale=scale, qmin=qmin, qmax=qmax)


def _int_sym_rows(x: torch.Tensor, bits: int, *, stochastic: bool = False) -> QuantizedTensor:
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax
    if qmax <= 0:
        raise ValueError("symmetric quantization requires at least 2 bits")
    max_abs = x.detach().abs().amax(dim=1, keepdim=True)
    scale = torch.where(max_abs > 0, max_abs / qmax, torch.ones_like(max_abs))
    scaled = x / scale
    rounded = _round_stochastic(scaled) if stochastic else torch.round(scaled)
    q = rounded.clamp(qmin, qmax)
    y = q * scale
    stats = _base_stats(x, y, method="int_sym_row_h", bits=bits, target="", scale=scale)
    stats["saturation_rate"] = float(torch.mean((q.abs() >= qmax).float()).item()) if q.numel() else 0.0
    return QuantizedTensor(y, stats, code=q, centered_code=q, scale=scale, qmin=qmin, qmax=qmax)


def _int_affine_tensor(x: torch.Tensor, bits: int) -> QuantizedTensor:
    qmin = 0
    qmax = 2**bits - 1
    min_val = x.detach().min()
    max_val = x.detach().max()
    span = max_val - min_val
    if span <= 0:
        y = x.detach().clone()
        stats = _base_stats(x, y, method="int_affine_tensor", bits=bits, target="", scale=1.0)
        zero_point = x.new_tensor(0.0)
        q = torch.zeros_like(x)
        stats["saturation_rate"] = 0.0
        return QuantizedTensor(
            y,
            stats,
            code=q,
            centered_code=q,
            scale=x.new_tensor(1.0),
            zero_point=zero_point,
            qmin=qmin,
            qmax=qmax,
        )
    scale = span / (qmax - qmin)
    zero_point = torch.round(qmin - min_val / scale)
    q = torch.round(x / scale + zero_point).clamp(qmin, qmax)
    y = (q - zero_point) * scale
    stats = _base_stats(x, y, method="int_affine_tensor", bits=bits, target="", scale=scale)
    stats["zero_point"] = float(zero_point.item())
    stats["saturation_rate"] = float(torch.mean(((q <= qmin) | (q >= qmax)).float()).item()) if q.numel() else 0.0
    return QuantizedTensor(
        y,
        stats,
        code=q,
        centered_code=q - zero_point,
        scale=scale,
        zero_point=zero_point,
        qmin=qmin,
        qmax=qmax,
    )


def _int_affine_with_params(x: torch.Tensor, bits: int, scale: torch.Tensor, zero_point: torch.Tensor, *, method: str) -> QuantizedTensor:
    qmin = 0
    qmax = 2**bits - 1
    q = torch.round(x / scale + zero_point).clamp(qmin, qmax)
    y = (q - zero_point) * scale
    stats = _base_stats(x, y, method=method, bits=bits, target="", scale=scale)
    stats["zero_point"] = float(zero_point.detach().item())
    stats["saturation_rate"] = float(torch.mean(((q <= qmin) | (q >= qmax)).float()).item()) if q.numel() else 0.0
    return QuantizedTensor(
        y,
        stats,
        code=q,
        centered_code=q - zero_point,
        scale=scale,
        zero_point=zero_point,
        qmin=qmin,
        qmax=qmax,
    )


def _log2_sym_tensor(x: torch.Tensor, bits: int) -> QuantizedTensor:
    levels = 2 ** (bits - 1) - 1
    if levels <= 0:
        raise ValueError("log2 quantization requires at least 2 bits")
    abs_x = x.detach().abs()
    max_abs = abs_x.max()
    if max_abs <= 0:
        y = torch.zeros_like(x)
        stats = _base_stats(x, y, method="log2_sym_tensor", bits=bits, target="", scale=1.0)
        stats["saturation_rate"] = 0.0
        return QuantizedTensor(y, stats)
    nonzero = abs_x[abs_x > 0]
    min_abs = torch.quantile(nonzero.float(), 0.01).to(x.device).clamp_min(max_abs / (2.0 ** max(levels - 1, 1)))
    log_min = torch.log2(min_abs)
    log_max = torch.log2(max_abs)
    if float(log_max - log_min) < EPS:
        y = torch.sign(x) * max_abs
    else:
        step = (log_max - log_min) / max(levels - 1, 1)
        log_mag = torch.log2(abs_x.clamp_min(float(min_abs.item())))
        q = torch.round((log_mag - log_min) / step).clamp(0, levels - 1)
        mag = torch.pow(2.0, log_min + q * step)
        y = torch.sign(x) * mag
        y = torch.where(abs_x < min_abs * 0.5, torch.zeros_like(y), y)
    stats = _base_stats(x, y, method="log2_sym_tensor", bits=bits, target="", scale=None)
    stats["saturation_rate"] = float(torch.mean((y.detach().abs() >= max_abs).float()).item()) if y.numel() else 0.0
    stats["log_min"] = float(log_min.item())
    stats["log_max"] = float(log_max.item())
    return QuantizedTensor(y, stats)


def _log2_quantize_with_grid(x: torch.Tensor, bits: int, log_min: torch.Tensor, log_max: torch.Tensor, min_abs: torch.Tensor, max_abs: torch.Tensor, *, method: str) -> QuantizedTensor:
    levels = 2 ** (bits - 1) - 1
    if levels <= 0:
        raise ValueError("log2 quantization requires at least 2 bits")
    abs_x = x.detach().abs()
    if max_abs <= 0:
        y = torch.zeros_like(x)
    elif float(log_max - log_min) < EPS:
        y = torch.sign(x) * max_abs
    else:
        step = (log_max - log_min) / max(levels - 1, 1)
        log_mag = torch.log2(abs_x.clamp_min(float(min_abs.item())))
        q = torch.round((log_mag - log_min) / step).clamp(0, levels - 1)
        mag = torch.pow(2.0, log_min + q * step)
        y = torch.sign(x) * mag
        y = torch.where(abs_x < min_abs * 0.5, torch.zeros_like(y), y)
    stats = _base_stats(x, y, method=method, bits=bits, target="", scale=None)
    stats["saturation_rate"] = float(torch.mean((y.detach().abs() >= max_abs).float()).item()) if y.numel() else 0.0
    stats["log_min"] = float(log_min.item())
    stats["log_max"] = float(log_max.item())
    return QuantizedTensor(y, stats)


def _shared_vector(J: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    return torch.cat([J.detach().reshape(-1), H.detach().reshape(-1)])


def _augment_couplings_for_quant(J: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    N = J.shape[0]
    K = H.shape[0]
    J_base = J.clone()
    J_base.fill_diagonal_(0.0)
    J_aug = J.new_zeros((K, N + 1, N + 1))
    J_aug[:, :N, :N] = J_base
    half_h = 0.5 * H
    J_aug[:, :N, N] = half_h
    J_aug[:, N, :N] = half_h
    return J_aug


def _int_meta_from_result(
    *,
    method: str,
    bits: int,
    source: str,
    result: QuantizedTensor | None = None,
    J_result: QuantizedTensor | None = None,
    H_result: QuantizedTensor | None = None,
) -> dict | None:
    if result is not None:
        if result.centered_code is None or result.scale is None:
            return None
        encoding = "affine" if result.zero_point is not None else "symmetric"
        return {
            "method": method,
            "bits": bits,
            "source": source,
            "encoding": encoding,
            "scale": result.scale.detach(),
            "zero_point": None if result.zero_point is None else result.zero_point.detach(),
            "qmin": result.qmin,
            "qmax": result.qmax,
            "J_aug_code": result.centered_code.detach(),
        }

    if J_result is None or H_result is None:
        return None
    if J_result.centered_code is None or H_result.centered_code is None or J_result.scale is None:
        return None
    encoding = "affine" if J_result.zero_point is not None else "symmetric"
    return {
        "method": method,
        "bits": bits,
        "source": source,
        "encoding": encoding,
        "scale": J_result.scale.detach(),
        "zero_point": None if J_result.zero_point is None else J_result.zero_point.detach(),
        "qmin": J_result.qmin,
        "qmax": J_result.qmax,
        "J_code": J_result.centered_code.detach(),
        "H_code": H_result.centered_code.detach(),
    }


def _split_augmented(J_aug_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    N = J_aug_q.shape[-1] - 1
    J_q = J_aug_q[0, :N, :N]
    H_q = 2.0 * J_aug_q[:, :N, N]
    return J_q, H_q


def _shared_symmetric_quantize(J: torch.Tensor, H: torch.Tensor, *, bits: int, method: str, stochastic: bool = False) -> tuple[torch.Tensor, torch.Tensor, dict]:
    qmax = 2 ** (bits - 1) - 1
    combined = _shared_vector(J, H)
    max_abs = combined.abs().max()
    scale = max_abs / qmax if max_abs > 0 else J.new_tensor(1.0)
    J_result = _int_sym_with_scale(J, bits, scale, method=method, stochastic=stochastic)
    H_result = _int_sym_with_scale(H, bits, scale, method=method, stochastic=stochastic)
    stats = _compose_stats(J, H, J_result, H_result, method=method, bits=bits, target="both")
    stats["joint"] = _joint_stats(J, H, method=method, bits=bits, target="both", scale=scale, source="shared_jh")
    return J_result.value, H_result.value, stats


def _shared_affine_quantize(J: torch.Tensor, H: torch.Tensor, *, bits: int, method: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    qmin = 0
    qmax = 2**bits - 1
    combined = _shared_vector(J, H)
    min_val = combined.min()
    max_val = combined.max()
    span = max_val - min_val
    if span <= 0:
        J_q = J.detach().clone()
        H_q = H.detach().clone()
        J_result = QuantizedTensor(J_q, _base_stats(J, J_q, method=method, bits=bits, target="J", scale=1.0))
        H_result = QuantizedTensor(H_q, _base_stats(H, H_q, method=method, bits=bits, target="H", scale=1.0))
        stats = _compose_stats(J, H, J_result, H_result, method=method, bits=bits, target="both")
        stats["joint"] = _joint_stats(J, H, method=method, bits=bits, target="both", scale=1.0, zero_point=0.0, source="shared_jh")
        return J_q, H_q, stats
    scale = span / (qmax - qmin)
    zero_point = torch.round(qmin - min_val / scale)
    J_result = _int_affine_with_params(J, bits, scale, zero_point, method=method)
    H_result = _int_affine_with_params(H, bits, scale, zero_point, method=method)
    stats = _compose_stats(J, H, J_result, H_result, method=method, bits=bits, target="both")
    stats["joint"] = _joint_stats(J, H, method=method, bits=bits, target="both", scale=scale, zero_point=zero_point, source="shared_jh")
    return J_result.value, H_result.value, stats


def _shared_log2_quantize(J: torch.Tensor, H: torch.Tensor, *, bits: int, method: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    levels = 2 ** (bits - 1) - 1
    combined_abs = _shared_vector(J, H).abs()
    max_abs = combined_abs.max()
    if max_abs <= 0:
        min_abs = max_abs
        log_min = J.new_tensor(0.0)
        log_max = J.new_tensor(0.0)
    else:
        nonzero = combined_abs[combined_abs > 0]
        min_abs = torch.quantile(nonzero.float(), 0.01).to(J.device).clamp_min(max_abs / (2.0 ** max(levels - 1, 1)))
        log_min = torch.log2(min_abs)
        log_max = torch.log2(max_abs)
    J_result = _log2_quantize_with_grid(J, bits, log_min, log_max, min_abs, max_abs, method=method)
    H_result = _log2_quantize_with_grid(H, bits, log_min, log_max, min_abs, max_abs, method=method)
    stats = _compose_stats(J, H, J_result, H_result, method=method, bits=bits, target="both")
    stats["joint"] = _joint_stats(J, H, method=method, bits=bits, target="both", source="shared_jh")
    stats["joint"]["log_min"] = float(log_min.item())
    stats["joint"]["log_max"] = float(log_max.item())
    return J_result.value, H_result.value, stats


def _augmented_quantize(J: torch.Tensor, H: torch.Tensor, *, bits: int, method: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    base_method = method.replace("_augmented", "")
    J_aug = _augment_couplings_for_quant(J, H)
    if base_method == "int_sym":
        result = _int_sym_tensor(J_aug, bits)
    elif base_method == "int_sym_stochastic":
        result = _int_sym_tensor(J_aug, bits, stochastic=True)
    elif base_method == "int_affine":
        result = _int_affine_tensor(J_aug, bits)
    elif base_method == "log2_sym":
        result = _log2_sym_tensor(J_aug, bits)
    else:
        raise ValueError(f"Unsupported augmented coupling quantization method: {method}")
    J_q, H_q = _split_augmented(result.value)
    J_stats = _base_stats(J, J_q, method=method, bits=bits, target="J")
    H_stats = _base_stats(H, H_q, method=method, bits=bits, target="H")
    for key in ["saturation_rate", "scale_mean", "scale_min", "scale_max", "scale", "zero_point", "log_min", "log_max"]:
        if key in result.stats:
            J_stats[key] = result.stats[key]
            H_stats[key] = result.stats[key]
    joint_stats = _joint_stats(
        J,
        H,
        method=method,
        bits=bits,
        target="both",
        source="augmented_fixed_spin",
        scale=result.scale,
        zero_point=result.zero_point,
    )
    stats = {
        "method": method,
        "bits": bits,
        "target": "both",
        "J": J_stats,
        "H": H_stats,
        "quantized_element_ops": int(J_aug.numel()),
        "total_elements": int(J_aug.numel()),
        "joint": joint_stats,
    }
    stats["joint"]["augmented_elements"] = int(J_aug.numel())
    return J_q, H_q, stats


def _fp8_roundtrip(x: torch.Tensor, dtype: torch.dtype, method: str) -> QuantizedTensor:
    y = x.to(dtype).to(torch.float32)
    stats = _base_stats(x, y, method=method, bits=8, target="", scale=None)
    finite = torch.isfinite(y)
    stats["saturation_rate"] = float(torch.mean((~finite).float()).item()) if y.numel() else 0.0
    stats["fp8_dtype"] = str(dtype).replace("torch.", "")
    return QuantizedTensor(y, stats)


def _quantize_one(x: torch.Tensor, *, method: str, bits: int) -> QuantizedTensor:
    if method == "none":
        y = x
        stats = _base_stats(x, y, method=method, bits=bits, target="")
        stats["saturation_rate"] = 0.0
        return QuantizedTensor(y, stats)
    if method == "int_sym_tensor":
        return _int_sym_tensor(x, bits)
    if method == "int_sym_stochastic_row_h":
        return _int_sym_tensor(x, bits, stochastic=True)
    if method == "int_affine_tensor":
        return _int_affine_tensor(x, bits)
    if method == "log2_sym_tensor":
        return _log2_sym_tensor(x, bits)
    if method == "fp8_e4m3":
        return _fp8_roundtrip(x, torch.float8_e4m3fn, method)
    if method == "fp8_e5m2":
        return _fp8_roundtrip(x, torch.float8_e5m2, method)
    raise ValueError(f"Unsupported coupling quantization method: {method}")


def _compose_stats(
    J: torch.Tensor,
    H: torch.Tensor,
    J_result: QuantizedTensor,
    H_result: QuantizedTensor,
    *,
    method: str,
    bits: int,
    target: str,
) -> dict:
    J_stats = dict(J_result.stats)
    H_stats = dict(H_result.stats)
    J_stats["target"] = "J"
    H_stats["target"] = "H"
    total_elements = J.numel() + H.numel()
    quantized_elements = (J.numel() if target in {"both", "J_only"} and method != "none" else 0) + (
        H.numel() if target in {"both", "H_only"} and method != "none" else 0
    )
    return {
        "method": method,
        "bits": bits,
        "target": target,
        "J": J_stats,
        "H": H_stats,
        "quantized_element_ops": int(quantized_elements),
        "total_elements": int(total_elements),
    }


def quantize_couplings(
    J: torch.Tensor,
    H: torch.Tensor,
    *,
    method: str = "none",
    bits: int = 8,
    target: str = "both",
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    if target not in {"both", "J_only", "H_only"}:
        raise ValueError(f"Unsupported coupling quantization target: {target}")
    if method in {"fp8_e4m3", "fp8_e5m2"} and bits != 8:
        raise ValueError("fp8 coupling quantization requires bits=8")
    if bits not in {4, 6, 8}:
        raise ValueError("coupling quantization bits must be one of {4, 6, 8}")
    shared_methods = {
        "int_sym_shared_jh",
        "int_sym_stochastic_shared_jh",
        "int_affine_shared_jh",
        "log2_sym_shared_jh",
        "int_sym_augmented",
        "int_sym_stochastic_augmented",
        "int_affine_augmented",
        "log2_sym_augmented",
    }
    if method in shared_methods and target != "both":
        raise ValueError(f"{method} requires target='both' because J and H share one quantization domain")

    if method == "int_sym_shared_jh":
        return _shared_symmetric_quantize(J, H, bits=bits, method=method)
    if method == "int_sym_stochastic_shared_jh":
        return _shared_symmetric_quantize(J, H, bits=bits, method=method, stochastic=True)
    if method == "int_affine_shared_jh":
        return _shared_affine_quantize(J, H, bits=bits, method=method)
    if method == "log2_sym_shared_jh":
        return _shared_log2_quantize(J, H, bits=bits, method=method)
    if method in {"int_sym_augmented", "int_sym_stochastic_augmented", "int_affine_augmented", "log2_sym_augmented"}:
        return _augmented_quantize(J, H, bits=bits, method=method)

    if method == "none":
        J_q = J
        H_q = H
        J_stats = _base_stats(J, J_q, method=method, bits=bits, target="J")
        H_stats = _base_stats(H, H_q, method=method, bits=bits, target="H")
        J_stats["saturation_rate"] = 0.0
        H_stats["saturation_rate"] = 0.0
    else:
        if target in {"both", "J_only"}:
            J_result = _quantize_one(J, method=method if method != "int_sym_row_h" else "int_sym_tensor", bits=bits)
            J_q, J_stats = J_result.value, J_result.stats
        else:
            J_q = J
            J_stats = _base_stats(J, J_q, method="none", bits=bits, target="J")
            J_stats["saturation_rate"] = 0.0
        if target in {"both", "H_only"}:
            if method in {"int_sym_row_h", "int_sym_stochastic_row_h"}:
                H_result = _int_sym_rows(H, bits, stochastic=method == "int_sym_stochastic_row_h")
            else:
                H_result = _quantize_one(H, method=method, bits=bits)
            H_q, H_stats = H_result.value, H_result.stats
        else:
            H_q = H
            H_stats = _base_stats(H, H_q, method="none", bits=bits, target="H")
            H_stats["saturation_rate"] = 0.0

    J_stats["target"] = "J"
    H_stats["target"] = "H"
    total_elements = J.numel() + H.numel()
    quantized_elements = (J.numel() if target in {"both", "J_only"} and method != "none" else 0) + (
        H.numel() if target in {"both", "H_only"} and method != "none" else 0
    )
    stats = {
        "method": method,
        "bits": bits,
        "target": target,
        "J": J_stats,
        "H": H_stats,
        "quantized_element_ops": int(quantized_elements),
        "total_elements": int(total_elements),
    }
    return J_q, H_q, stats


def quantize_couplings_with_int_metadata(
    J: torch.Tensor,
    H: torch.Tensor,
    *,
    method: str = "none",
    bits: int = 8,
    target: str = "both",
) -> tuple[torch.Tensor, torch.Tensor, dict, dict | None]:
    """Quantize J/H and preserve integer codes for hardware-domain diagnostics.

    The returned J/H tensors are the same dequantized float tensors used by the
    current training path. The metadata is diagnostic-only and is intentionally
    provided only for single-domain integer methods that can map to one global
    quantization parameter set.
    """
    if target not in {"both", "J_only", "H_only"}:
        raise ValueError(f"Unsupported coupling quantization target: {target}")
    if method in {"fp8_e4m3", "fp8_e5m2"} and bits != 8:
        raise ValueError("fp8 coupling quantization requires bits=8")
    if bits not in {4, 6, 8}:
        raise ValueError("coupling quantization bits must be one of {4, 6, 8}")
    shared_methods = {
        "int_sym_shared_jh",
        "int_sym_stochastic_shared_jh",
        "int_affine_shared_jh",
        "log2_sym_shared_jh",
        "int_sym_augmented",
        "int_sym_stochastic_augmented",
        "int_affine_augmented",
        "log2_sym_augmented",
    }
    if method in shared_methods and target != "both":
        raise ValueError(f"{method} requires target='both' because J and H share one quantization domain")

    if method == "int_sym_shared_jh":
        qmax = 2 ** (bits - 1) - 1
        combined = _shared_vector(J, H)
        max_abs = combined.abs().max()
        scale = max_abs / qmax if max_abs > 0 else J.new_tensor(1.0)
        J_result = _int_sym_with_scale(J, bits, scale, method=method)
        H_result = _int_sym_with_scale(H, bits, scale, method=method)
        stats = _compose_stats(J, H, J_result, H_result, method=method, bits=bits, target="both")
        stats["joint"] = _joint_stats(J, H, method=method, bits=bits, target="both", scale=scale, source="shared_jh")
        return J_result.value, H_result.value, stats, _int_meta_from_result(
            method=method,
            bits=bits,
            source="shared_jh",
            J_result=J_result,
            H_result=H_result,
        )

    if method == "int_sym_stochastic_shared_jh":
        qmax = 2 ** (bits - 1) - 1
        combined = _shared_vector(J, H)
        max_abs = combined.abs().max()
        scale = max_abs / qmax if max_abs > 0 else J.new_tensor(1.0)
        J_result = _int_sym_with_scale(J, bits, scale, method=method, stochastic=True)
        H_result = _int_sym_with_scale(H, bits, scale, method=method, stochastic=True)
        stats = _compose_stats(J, H, J_result, H_result, method=method, bits=bits, target="both")
        stats["joint"] = _joint_stats(J, H, method=method, bits=bits, target="both", scale=scale, source="shared_jh")
        return J_result.value, H_result.value, stats, _int_meta_from_result(
            method=method,
            bits=bits,
            source="shared_jh",
            J_result=J_result,
            H_result=H_result,
        )

    if method == "int_affine_shared_jh":
        qmin = 0
        qmax = 2**bits - 1
        combined = _shared_vector(J, H)
        min_val = combined.min()
        max_val = combined.max()
        span = max_val - min_val
        if span <= 0:
            scale = J.new_tensor(1.0)
            zero_point = J.new_tensor(0.0)
        else:
            scale = span / (qmax - qmin)
            zero_point = torch.round(qmin - min_val / scale)
        J_result = _int_affine_with_params(J, bits, scale, zero_point, method=method)
        H_result = _int_affine_with_params(H, bits, scale, zero_point, method=method)
        stats = _compose_stats(J, H, J_result, H_result, method=method, bits=bits, target="both")
        stats["joint"] = _joint_stats(
            J,
            H,
            method=method,
            bits=bits,
            target="both",
            scale=scale,
            zero_point=zero_point,
            source="shared_jh",
        )
        return J_result.value, H_result.value, stats, _int_meta_from_result(
            method=method,
            bits=bits,
            source="shared_jh",
            J_result=J_result,
            H_result=H_result,
        )

    if method in {"int_sym_augmented", "int_sym_stochastic_augmented", "int_affine_augmented"}:
        base_method = method.replace("_augmented", "")
        J_aug = _augment_couplings_for_quant(J, H)
        if base_method == "int_sym":
            result = _int_sym_tensor(J_aug, bits)
        elif base_method == "int_sym_stochastic":
            result = _int_sym_tensor(J_aug, bits, stochastic=True)
        elif base_method == "int_affine":
            result = _int_affine_tensor(J_aug, bits)
        else:  # pragma: no cover - guarded by method set above
            raise ValueError(f"Unsupported augmented coupling quantization method: {method}")
        J_q, H_q = _split_augmented(result.value)
        J_stats = _base_stats(J, J_q, method=method, bits=bits, target="J")
        H_stats = _base_stats(H, H_q, method=method, bits=bits, target="H")
        for key in ["saturation_rate", "scale_mean", "scale_min", "scale_max", "scale", "zero_point"]:
            if key in result.stats:
                J_stats[key] = result.stats[key]
                H_stats[key] = result.stats[key]
        stats = {
            "method": method,
            "bits": bits,
            "target": "both",
            "J": J_stats,
            "H": H_stats,
            "quantized_element_ops": int(J_aug.numel()),
            "total_elements": int(J_aug.numel()),
            "joint": _joint_stats(
                J,
                H,
                method=method,
                bits=bits,
                target="both",
                source="augmented_fixed_spin",
                scale=result.scale,
                zero_point=result.zero_point,
            ),
        }
        stats["joint"]["augmented_elements"] = int(J_aug.numel())
        return J_q, H_q, stats, _int_meta_from_result(
            method=method,
            bits=bits,
            source="augmented_fixed_spin",
            result=result,
        )

    J_q, H_q, stats = quantize_couplings(J, H, method=method, bits=bits, target=target)
    return J_q, H_q, stats, None

from __future__ import annotations

from dataclasses import dataclass

import torch


EPS = 1e-12
SUPPORTED_AUGMENTED_METHODS = (
    "none",
    "fp8_e4m3",
    "fp8_e5m2",
    "int_sym_augmented",
    "int_affine_augmented",
    "int_sym_stochastic_augmented",
    "log2_sym_augmented",
)


@dataclass(frozen=True)
class AugmentedQuantization:
    value: torch.Tensor
    stats: dict
    code: torch.Tensor | None = None
    scale: torch.Tensor | None = None
    zero_point: torch.Tensor | None = None
    qmin: int | None = None
    qmax: int | None = None


def augment_couplings(J: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Build complete fixed-spin augmented coupling matrices.

    J is shared by all output channels and H contains one field row per
    channel. The returned tensor is the exact object consumed by quantization
    and by the pSA solver.
    """
    if J.ndim != 2 or J.shape[0] != J.shape[1]:
        raise ValueError("J must be a square matrix")
    if H.ndim != 2 or H.shape[1] != J.shape[0]:
        raise ValueError("H must have shape [K, N] matching J")
    if J.device != H.device:
        raise ValueError("J and H must be on the same device")

    size = J.shape[0]
    channels = H.shape[0]
    J_base = J.clone()
    J_base.fill_diagonal_(0.0)
    J_aug = J.new_zeros((channels, size + 1, size + 1))
    J_aug[:, :size, :size] = J_base
    half_h = H.to(dtype=J.dtype) * 0.5
    J_aug[:, :size, size] = half_h
    J_aug[:, size, :size] = half_h
    return J_aug


def _statistics(
    original: torch.Tensor,
    quantized: torch.Tensor,
    *,
    method: str,
    bits: int,
    scale: torch.Tensor | None = None,
    zero_point: torch.Tensor | None = None,
    saturation_rate: float = 0.0,
) -> dict:
    difference = quantized - original
    mse = difference.square().mean().item() if original.numel() else 0.0
    denominator = original.detach().square().mean().item() if original.numel() else 0.0
    stats = {
        "method": method,
        "bits": bits,
        "source": "augmented_fixed_spin",
        "mse": float(mse),
        "relative_mse": float(mse / max(denominator, EPS)),
        "max_abs_error": float(difference.detach().abs().max().item()) if difference.numel() else 0.0,
        "zero_rate": float((quantized == 0).float().mean().item()) if quantized.numel() else 0.0,
        "saturation_rate": float(saturation_rate),
        "total_elements": int(original.numel()),
        "quantized_element_ops": int(original.numel() if method != "none" else 0),
    }
    if scale is not None:
        detached = scale.detach().float()
        stats.update(
            scale_mean=float(detached.mean().item()),
            scale_min=float(detached.min().item()),
            scale_max=float(detached.max().item()),
        )
    if zero_point is not None:
        stats["zero_point"] = float(zero_point.detach().float().mean().item())
    return stats


def _stochastic_round(value: torch.Tensor) -> torch.Tensor:
    lower = torch.floor(value)
    probability = (value - lower).clamp_(0.0, 1.0)
    return lower + (torch.rand_like(probability) < probability).to(value.dtype)


def _quantize_symmetric(
    J_aug: torch.Tensor,
    *,
    method: str,
    bits: int,
    stochastic: bool,
) -> AugmentedQuantization:
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax
    max_abs = J_aug.detach().abs().max()
    scale = max_abs / qmax if max_abs > 0 else J_aug.new_tensor(1.0)
    scaled = J_aug / scale
    rounded = _stochastic_round(scaled) if stochastic else torch.round(scaled)
    code = rounded.clamp_(qmin, qmax)
    value = code * scale
    saturation_rate = float((code.abs() >= qmax).float().mean().item()) if code.numel() else 0.0
    return AugmentedQuantization(
        value=value,
        stats=_statistics(
            J_aug,
            value,
            method=method,
            bits=bits,
            scale=scale,
            saturation_rate=saturation_rate,
        ),
        code=code,
        scale=scale,
        qmin=qmin,
        qmax=qmax,
    )


def _quantize_affine(
    J_aug: torch.Tensor,
    *,
    method: str,
    bits: int,
) -> AugmentedQuantization:
    qmin = 0
    qmax = 2**bits - 1
    minimum = J_aug.detach().min()
    maximum = J_aug.detach().max()
    span = maximum - minimum
    if span <= 0:
        scale = J_aug.new_tensor(1.0)
        zero_point = J_aug.new_tensor(0.0)
        code = torch.zeros_like(J_aug)
        value = J_aug.detach().clone()
        saturation_rate = 0.0
    else:
        scale = span / (qmax - qmin)
        zero_point = torch.round(qmin - minimum / scale)
        raw_code = torch.round(J_aug / scale + zero_point).clamp_(qmin, qmax)
        code = raw_code - zero_point
        value = code * scale
        saturation_rate = float(
            ((raw_code <= qmin) | (raw_code >= qmax)).float().mean().item()
        )

    return AugmentedQuantization(
        value=value,
        stats=_statistics(
            J_aug,
            value,
            method=method,
            bits=bits,
            scale=scale,
            zero_point=zero_point,
            saturation_rate=saturation_rate,
        ),
        code=code,
        scale=scale,
        zero_point=zero_point,
        qmin=qmin,
        qmax=qmax,
    )


def _quantize_log2(
    J_aug: torch.Tensor,
    *,
    method: str,
    bits: int,
) -> AugmentedQuantization:
    magnitude = J_aug.detach().abs()
    nonzero = magnitude[magnitude > 0]
    if nonzero.numel() == 0:
        value = J_aug.detach().clone()
        stats = _statistics(J_aug, value, method=method, bits=bits)
        stats.update(log_min=0.0, log_max=0.0)
        return AugmentedQuantization(value=value, stats=stats)

    levels = 2 ** (bits - 1) - 1
    maximum = nonzero.max()
    minimum = torch.quantile(nonzero.float(), 0.01).to(J_aug.device)
    minimum = minimum.clamp_min(maximum / (2.0 ** max(levels - 1, 1)))
    log_min = torch.log2(minimum)
    log_max = torch.log2(maximum)
    step = (log_max - log_min) / max(levels - 1, 1)
    safe_step = torch.where(step.abs() > EPS, step, torch.ones_like(step))
    indices = torch.round((torch.log2(magnitude.clamp_min(minimum)) - log_min) / safe_step)
    indices = indices.clamp_(0, max(levels - 1, 0))
    quantized_magnitude = torch.pow(2.0, log_min + indices * safe_step)
    value = torch.sign(J_aug) * quantized_magnitude
    value = torch.where(magnitude > 0, value, torch.zeros_like(value))
    stats = _statistics(J_aug, value, method=method, bits=bits)
    stats.update(log_min=float(log_min.item()), log_max=float(log_max.item()))
    return AugmentedQuantization(value=value, stats=stats)


def _quantize_fp8(
    J_aug: torch.Tensor,
    *,
    method: str,
    dtype: torch.dtype,
) -> AugmentedQuantization:
    value = J_aug.to(dtype).to(torch.float32)
    finite = torch.isfinite(value)
    saturation_rate = float((~finite).float().mean().item()) if value.numel() else 0.0
    stats = _statistics(
        J_aug,
        value,
        method=method,
        bits=8,
        saturation_rate=saturation_rate,
    )
    stats["fp8_dtype"] = str(dtype).replace("torch.", "")
    return AugmentedQuantization(value=value, stats=stats)


def quantize_augmented_couplings(
    J_aug: torch.Tensor,
    *,
    method: str = "none",
    bits: int = 8,
) -> AugmentedQuantization:
    """Quantize one complete J_aug tensor in the hardware storage domain."""
    if J_aug.ndim != 3 or J_aug.shape[-1] != J_aug.shape[-2]:
        raise ValueError("J_aug must have shape [K, N+1, N+1]")
    if method not in SUPPORTED_AUGMENTED_METHODS:
        raise ValueError(f"Unsupported whole-J_aug quantization method: {method}")
    if bits not in {4, 6, 8}:
        raise ValueError("coupling quantization bits must be one of {4, 6, 8}")
    if method in {"fp8_e4m3", "fp8_e5m2"} and bits != 8:
        raise ValueError("fp8 coupling quantization requires bits=8")

    if method == "none":
        value = J_aug
        return AugmentedQuantization(
            value=value,
            stats=_statistics(J_aug, value, method=method, bits=bits),
        )
    if method == "int_sym_augmented":
        return _quantize_symmetric(J_aug, method=method, bits=bits, stochastic=False)
    if method == "int_sym_stochastic_augmented":
        return _quantize_symmetric(J_aug, method=method, bits=bits, stochastic=True)
    if method == "int_affine_augmented":
        return _quantize_affine(J_aug, method=method, bits=bits)
    if method == "log2_sym_augmented":
        return _quantize_log2(J_aug, method=method, bits=bits)
    if method == "fp8_e4m3":
        return _quantize_fp8(J_aug, method=method, dtype=torch.float8_e4m3fn)
    return _quantize_fp8(J_aug, method=method, dtype=torch.float8_e5m2)

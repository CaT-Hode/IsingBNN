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
FACTORED_SUPPORTED_METHODS = (
    "none",
    "fp8_e4m3",
    "fp8_e5m2",
    "int_sym_augmented",
    "int_affine_augmented",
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


@dataclass(frozen=True)
class FactoredAugmentedQuantization:
    """Memory-efficient exact factored representation of complete J_aug.

    Represents K copies of shared N x N coupling J0_value plus symmetric
    fixed-spin wings half_h_value [K, N] repeated across fixed_spin_pins
    columns/rows, with an m x m zero block in the bottom-right corner.
    """

    J0_value: torch.Tensor
    half_h_value: torch.Tensor
    fixed_spin_pins: int
    stats: dict
    J0_code: torch.Tensor | None = None
    half_h_code: torch.Tensor | None = None
    scale: torch.Tensor | None = None
    zero_point: torch.Tensor | None = None
    qmin: int | None = None
    qmax: int | None = None


def _validate_fixed_spin_pins(fixed_spin_pins: int) -> int:
    if type(fixed_spin_pins) is not int or fixed_spin_pins <= 0:
        raise ValueError("fixed_spin_pins must be a positive integer")
    return fixed_spin_pins


def _validate_method_and_bits(method: str, bits: int) -> None:
    if method not in SUPPORTED_AUGMENTED_METHODS:
        raise ValueError(f"Unsupported whole-J_aug quantization method: {method}")
    if bits not in {4, 6, 8}:
        raise ValueError("coupling quantization bits must be one of {4, 6, 8}")
    if method in {"fp8_e4m3", "fp8_e5m2"} and bits != 8:
        raise ValueError("fp8 coupling quantization requires bits=8")


def augment_couplings(
    J: torch.Tensor,
    H: torch.Tensor,
    *,
    fixed_spin_pins: int = 1,
) -> torch.Tensor:
    """Build complete fixed-spin augmented coupling matrices.

    J is shared by all output channels and H contains one field row per
    channel. With fixed_spin_pins=m, H/2 is split uniformly across m fixed +1
    spins (H / (2*m) per column), preserving the exact Ising energy while
    reducing the dynamic range ratio between H and J by m.
    """
    pins = _validate_fixed_spin_pins(fixed_spin_pins)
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
    J_aug = J.new_zeros((channels, size + pins, size + pins))
    J_aug[:, :size, :size] = J_base
    half_h_pin = H.to(dtype=J.dtype) * (0.5 / pins)
    if pins == 1:
        J_aug[:, :size, size] = half_h_pin
        J_aug[:, size, :size] = half_h_pin
    else:
        J_aug[:, :size, size:] = half_h_pin.unsqueeze(-1).expand(-1, -1, pins)
        J_aug[:, size:, :size] = half_h_pin.unsqueeze(1).expand(-1, pins, -1)
    return J_aug


def _minimal_stats(
    *,
    total_elements: int,
    method: str,
    bits: int,
    fixed_spin_pins: int = 1,
) -> dict:
    return {
        "method": method,
        "bits": bits,
        "source": "augmented_fixed_spin",
        "fixed_spin_pins": fixed_spin_pins,
        "total_elements": int(total_elements),
        "quantized_element_ops": int(total_elements if method != "none" else 0),
    }


def _statistics(
    original: torch.Tensor,
    quantized: torch.Tensor,
    *,
    method: str,
    bits: int,
    scale: torch.Tensor | None = None,
    zero_point: torch.Tensor | None = None,
    saturation_rate: float = 0.0,
    collect_stats: bool = True,
) -> dict:
    total_elements = int(original.numel())
    if not collect_stats:
        return _minimal_stats(
            total_elements=total_elements,
            method=method,
            bits=bits,
        )
    difference = quantized - original
    mse = difference.square().mean().item() if total_elements else 0.0
    denominator = original.detach().square().mean().item() if total_elements else 0.0
    stats = {
        "method": method,
        "bits": bits,
        "source": "augmented_fixed_spin",
        "mse": float(mse),
        "relative_mse": float(mse / max(denominator, EPS)),
        "max_abs_error": float(difference.detach().abs().max().item()) if total_elements else 0.0,
        "zero_rate": float((quantized == 0).float().mean().item()) if total_elements else 0.0,
        "saturation_rate": float(saturation_rate),
        "total_elements": total_elements,
        "quantized_element_ops": int(total_elements if method != "none" else 0),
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


def _factored_statistics(
    J0_orig: torch.Tensor,
    J0_quant: torch.Tensor,
    hh_orig: torch.Tensor,
    hh_quant: torch.Tensor,
    *,
    channels: int,
    fixed_spin_pins: int,
    method: str,
    bits: int,
    scale: torch.Tensor | None = None,
    zero_point: torch.Tensor | None = None,
    saturation_count: torch.Tensor | None = None,
    collect_stats: bool = False,
) -> dict:
    size = int(J0_orig.shape[0])
    total_elements = channels * (size + fixed_spin_pins) * (size + fixed_spin_pins)
    if not collect_stats:
        return _minimal_stats(
            total_elements=total_elements,
            method=method,
            bits=bits,
            fixed_spin_pins=fixed_spin_pins,
        )

    diff_j = J0_quant - J0_orig
    diff_h = hh_quant - hh_orig
    wing_weight = 2 * fixed_spin_pins
    corner_zeros = channels * fixed_spin_pins * fixed_spin_pins

    if total_elements:
        err_sq_sum = (
            channels * diff_j.square().sum()
            + wing_weight * diff_h.square().sum()
        )
        orig_sq_sum = (
            channels * J0_orig.detach().square().sum()
            + wing_weight * hh_orig.detach().square().sum()
        )
        mse = float((err_sq_sum / total_elements).item())
        denominator = float((orig_sq_sum / total_elements).item())
        max_abs_err = float(
            torch.maximum(
                diff_j.detach().abs().max() if diff_j.numel() else diff_j.new_tensor(0.0),
                diff_h.detach().abs().max() if diff_h.numel() else diff_h.new_tensor(0.0),
            ).item()
        )
        zero_count = (
            channels * (J0_quant == 0).sum()
            + wing_weight * (hh_quant == 0).sum()
            + corner_zeros
        )
        zero_rate = float((zero_count.float() / total_elements).item())
        saturation_rate = (
            0.0
            if saturation_count is None
            else float((saturation_count.float() / total_elements).item())
        )
    else:
        mse = 0.0
        denominator = 0.0
        max_abs_err = 0.0
        zero_rate = 0.0
        saturation_rate = 0.0

    stats = {
        "method": method,
        "bits": bits,
        "source": "augmented_fixed_spin",
        "fixed_spin_pins": fixed_spin_pins,
        "mse": mse,
        "relative_mse": float(mse / max(denominator, EPS)),
        "max_abs_error": max_abs_err,
        "zero_rate": zero_rate,
        "saturation_rate": saturation_rate,
        "total_elements": int(total_elements),
        "quantized_element_ops": int(total_elements if method != "none" else 0),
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
    collect_stats: bool = True,
) -> AugmentedQuantization:
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax
    max_abs = J_aug.detach().abs().max()
    scale = torch.where(max_abs > 0, max_abs / qmax, J_aug.new_tensor(1.0))
    scaled = J_aug / scale
    rounded = _stochastic_round(scaled) if stochastic else torch.round(scaled)
    code = rounded.clamp_(qmin, qmax)
    value = code * scale
    saturation_rate = (
        float((code.abs() >= qmax).float().mean().item())
        if collect_stats and code.numel()
        else 0.0
    )
    return AugmentedQuantization(
        value=value,
        stats=_statistics(
            J_aug,
            value,
            method=method,
            bits=bits,
            scale=scale,
            saturation_rate=saturation_rate,
            collect_stats=collect_stats,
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
    collect_stats: bool = True,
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
        saturation_rate = (
            float(((raw_code <= qmin) | (raw_code >= qmax)).float().mean().item())
            if collect_stats
            else 0.0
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
            collect_stats=collect_stats,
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
    collect_stats: bool = True,
) -> AugmentedQuantization:
    magnitude = J_aug.detach().abs()
    nonzero = magnitude[magnitude > 0]
    if nonzero.numel() == 0:
        value = J_aug.detach().clone()
        stats = _statistics(
            J_aug, value, method=method, bits=bits, collect_stats=collect_stats
        )
        if collect_stats:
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
    stats = _statistics(
        J_aug, value, method=method, bits=bits, collect_stats=collect_stats
    )
    if collect_stats:
        stats.update(log_min=float(log_min.item()), log_max=float(log_max.item()))
    return AugmentedQuantization(value=value, stats=stats)


def _quantize_fp8(
    J_aug: torch.Tensor,
    *,
    method: str,
    dtype: torch.dtype,
    collect_stats: bool = True,
) -> AugmentedQuantization:
    value = J_aug.to(dtype).to(torch.float32)
    saturation_rate = (
        float((~torch.isfinite(value)).float().mean().item())
        if collect_stats and value.numel()
        else 0.0
    )
    stats = _statistics(
        J_aug,
        value,
        method=method,
        bits=8,
        saturation_rate=saturation_rate,
        collect_stats=collect_stats,
    )
    stats["fp8_dtype"] = str(dtype).replace("torch.", "")
    return AugmentedQuantization(value=value, stats=stats)


def quantize_augmented_couplings(
    J_aug: torch.Tensor,
    *,
    method: str = "none",
    bits: int = 8,
    collect_stats: bool = True,
) -> AugmentedQuantization:
    """Quantize one complete J_aug tensor in the hardware storage domain."""
    if J_aug.ndim != 3 or J_aug.shape[-1] != J_aug.shape[-2]:
        raise ValueError("J_aug must have shape [K, N+1, N+1]")
    _validate_method_and_bits(method, bits)

    if method == "none":
        value = J_aug
        return AugmentedQuantization(
            value=value,
            stats=_statistics(
                J_aug, value, method=method, bits=bits, collect_stats=collect_stats
            ),
        )
    if method == "int_sym_augmented":
        return _quantize_symmetric(
            J_aug, method=method, bits=bits, stochastic=False, collect_stats=collect_stats
        )
    if method == "int_sym_stochastic_augmented":
        return _quantize_symmetric(
            J_aug, method=method, bits=bits, stochastic=True, collect_stats=collect_stats
        )
    if method == "int_affine_augmented":
        return _quantize_affine(
            J_aug, method=method, bits=bits, collect_stats=collect_stats
        )
    if method == "log2_sym_augmented":
        return _quantize_log2(
            J_aug, method=method, bits=bits, collect_stats=collect_stats
        )
    if method == "fp8_e4m3":
        return _quantize_fp8(
            J_aug, method=method, dtype=torch.float8_e4m3fn, collect_stats=collect_stats
        )
    return _quantize_fp8(
        J_aug, method=method, dtype=torch.float8_e5m2, collect_stats=collect_stats
    )


def materialize_split_pin_j_aug_int8(
    J: torch.Tensor,
    H: torch.Tensor,
    *,
    bits: int = 8,
    fixed_spin_pins: int = 1,
    quant_field_correction_W: torch.Tensor | None = None,
    collect_stats: bool = True,
) -> AugmentedQuantization:
    """Materialize an explicit single-scale symmetric INT matrix [K, N+m, N+m]
    with balanced split-pin distribution and optional quantization-consistent field.

    Every entry of `code` is an integer in [-qmax, qmax] sharing one scalar `scale`,
    strictly symmetric with zero diagonal and zero m x m corner.
    """
    pins = _validate_fixed_spin_pins(fixed_spin_pins)
    _validate_method_and_bits("int_sym_augmented", bits)
    if J.ndim != 2 or J.shape[0] != J.shape[1]:
        raise ValueError("J must be a square matrix")
    if H.ndim != 2 or H.shape[1] != J.shape[0]:
        raise ValueError("H must have shape [K, N] matching J")
    if J.device != H.device:
        raise ValueError("J and H must be on the same device")

    size = int(J.shape[0])
    channels = int(H.shape[0])
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax
    J0 = J.clone()
    J0.fill_diagonal_(0.0)
    H_f = H.to(dtype=J.dtype)
    half_h_raw = H_f * (0.5 / pins)
    max_abs = torch.maximum(J0.detach().abs().max(), half_h_raw.detach().abs().max())
    denom = float(max(qmax - 1, 1)) if quant_field_correction_W is not None else float(qmax)
    scale = torch.where(max_abs > 0, max_abs / denom, J0.new_tensor(1.0))

    J0_code = torch.round(J0 / scale).clamp_(qmin, qmax)
    J0_val = J0_code * scale
    if quant_field_correction_W is not None:
        H_eff = H_f + 2.0 * (quant_field_correction_W.to(dtype=J.dtype) @ (J0 - J0_val).t())
    else:
        H_eff = H_f

    total_code = torch.round((0.5 * H_eff) / scale).clamp_(pins * qmin, pins * qmax)
    q_low = torch.floor(total_code / float(pins))
    rem = (total_code - q_low * float(pins)).to(torch.int64)
    pin_idx = torch.arange(pins, device=J.device, dtype=torch.int64).view(1, 1, pins)
    pin_codes = torch.where(pin_idx < rem.unsqueeze(-1), q_low.unsqueeze(-1) + 1.0, q_low.unsqueeze(-1))
    pin_codes = pin_codes.clamp_(qmin, qmax)

    code = J0.new_zeros((channels, size + pins, size + pins))
    code[:, :size, :size] = J0_code
    code[:, :size, size:] = pin_codes
    code[:, size:, :size] = pin_codes.transpose(1, 2)
    value = code * scale

    J_aug_ref = augment_couplings(J, H_eff, fixed_spin_pins=pins)
    sat_rate = (
        float((code.abs() >= qmax).float().mean().item())
        if collect_stats and code.numel()
        else 0.0
    )
    stats = _statistics(
        J_aug_ref,
        value,
        method="int_sym_augmented",
        bits=bits,
        scale=scale,
        saturation_rate=sat_rate,
        collect_stats=collect_stats,
    )
    stats["fixed_spin_pins"] = pins
    return AugmentedQuantization(
        value=value,
        stats=stats,
        code=code,
        scale=scale,
        qmin=qmin,
        qmax=qmax,
    )


def quantize_factored_couplings(
    J: torch.Tensor,
    H: torch.Tensor,
    *,
    method: str = "none",
    bits: int = 8,
    fixed_spin_pins: int = 1,
    collect_stats: bool = False,
    balanced_pin_rounding: bool = False,
    quant_field_correction_W: torch.Tensor | None = None,
) -> FactoredAugmentedQuantization:
    """Quantize complete J_aug using shared-J0 factored tensors without K-way replication.

    Mathematically identical to quantize_augmented_couplings(augment_couplings(J, H,
    fixed_spin_pins=fixed_spin_pins), method=method, bits=bits) for all methods in
    FACTORED_SUPPORTED_METHODS, while using O(N^2 + K*N) instead of O(K*(N+m)^2) memory.

    When method == "int_sym_augmented" and balanced_pin_rounding=True (optionally with
    quant_field_correction_W), mathematically identical to materialize_split_pin_j_aug_int8:
    all entries remain single-scale INT8 in [-qmax, qmax] while distributing rounding across
    the m fixed-spin columns (m x finer effective H resolution) and compensating 2*W_old*(J0-J0_q).
    """
    pins = _validate_fixed_spin_pins(fixed_spin_pins)
    if J.ndim != 2 or J.shape[0] != J.shape[1]:
        raise ValueError("J must be a square matrix")
    if H.ndim != 2 or H.shape[1] != J.shape[0]:
        raise ValueError("H must have shape [K, N] matching J")
    if J.device != H.device:
        raise ValueError("J and H must be on the same device")
    _validate_method_and_bits(method, bits)
    if method not in FACTORED_SUPPORTED_METHODS:
        raise ValueError(f"Method {method!r} does not support exact factored quantization")

    channels = int(H.shape[0])
    J0 = J.clone()
    J0.fill_diagonal_(0.0)
    H_f = H.to(dtype=J.dtype)
    half_h = H_f * (0.5 / pins)
    wing_weight = 2 * pins

    if method == "none":
        stats = _factored_statistics(
            J0,
            J0,
            half_h,
            half_h,
            channels=channels,
            fixed_spin_pins=pins,
            method=method,
            bits=bits,
            collect_stats=collect_stats,
        )
        return FactoredAugmentedQuantization(
            J0_value=J0,
            half_h_value=half_h,
            fixed_spin_pins=pins,
            stats=stats,
        )

    if method == "int_sym_augmented":
        qmax = 2 ** (bits - 1) - 1
        qmin = -qmax
        use_qcf = quant_field_correction_W is not None
        use_balanced = bool(balanced_pin_rounding) and pins > 1
        max_abs = torch.maximum(J0.detach().abs().max(), half_h.detach().abs().max())
        denom = float(max(qmax - 1, 1)) if use_qcf else float(qmax)
        scale = torch.where(max_abs > 0, max_abs / denom, J0.new_tensor(1.0))
        J0_code = torch.round(J0 / scale).clamp_(qmin, qmax)
        J0_val = J0_code * scale
        if use_qcf:
            H_eff = H_f + 2.0 * (quant_field_correction_W.to(dtype=J.dtype) @ (J0 - J0_val).t())
            half_h_eff = H_eff * (0.5 / pins)
        else:
            H_eff = H_f
            half_h_eff = half_h

        if use_balanced:
            total_code = torch.round((0.5 * H_eff) / scale).clamp_(pins * qmin, pins * qmax)
            hh_val = (total_code * scale) / float(pins)
            hh_code = total_code / float(pins)
            if collect_stats:
                size = int(J0.shape[0])
                total_elements = channels * (size + pins) * (size + pins)
                q_low = torch.floor(total_code / float(pins))
                rem = total_code - q_low * float(pins)
                n_low = float(pins) - rem
                q_high = (q_low + 1.0).clamp_(qmin, qmax)
                diff_j = J0_val - J0
                err_low = q_low * scale - half_h_eff
                err_high = q_high * scale - half_h_eff
                err_sq_sum = (
                    channels * diff_j.square().sum()
                    + 2.0 * (n_low * err_low.square() + rem * err_high.square()).sum()
                )
                orig_sq_sum = (
                    channels * J0.detach().square().sum()
                    + wing_weight * half_h_eff.detach().square().sum()
                )
                mse = float((err_sq_sum / total_elements).item()) if total_elements else 0.0
                denom_sq = float((orig_sq_sum / total_elements).item()) if total_elements else 0.0
                max_err_low = torch.where(n_low > 0, err_low.detach().abs(), err_low.new_zeros(())).max()
                max_err_high = torch.where(rem > 0, err_high.detach().abs(), err_high.new_zeros(())).max()
                max_abs_err = float(
                    torch.maximum(diff_j.detach().abs().max(), torch.maximum(max_err_low, max_err_high)).item()
                ) if total_elements else 0.0
                zero_wings = 2.0 * (n_low * (q_low == 0).to(q_low.dtype) + rem * (q_high == 0).to(q_low.dtype)).sum()
                zero_count = channels * (J0_val == 0).sum() + zero_wings + channels * pins * pins
                sat_wings = 2.0 * (
                    n_low * (q_low.abs() >= qmax).to(q_low.dtype)
                    + rem * (q_high.abs() >= qmax).to(q_low.dtype)
                ).sum()
                sat_count = channels * (J0_code.abs() >= qmax).sum() + sat_wings
                detached_scale = scale.detach().float()
                stats = {
                    "method": method,
                    "bits": bits,
                    "source": "augmented_fixed_spin",
                    "fixed_spin_pins": pins,
                    "mse": mse,
                    "relative_mse": float(mse / max(denom_sq, EPS)),
                    "max_abs_error": max_abs_err,
                    "zero_rate": float((zero_count.float() / total_elements).item()) if total_elements else 0.0,
                    "saturation_rate": float((sat_count.float() / total_elements).item()) if total_elements else 0.0,
                    "total_elements": int(total_elements),
                    "quantized_element_ops": int(total_elements),
                    "scale_mean": float(detached_scale.mean().item()),
                    "scale_min": float(detached_scale.min().item()),
                    "scale_max": float(detached_scale.max().item()),
                }
            else:
                size = int(J0.shape[0])
                stats = _minimal_stats(
                    total_elements=channels * (size + pins) * (size + pins),
                    method=method,
                    bits=bits,
                    fixed_spin_pins=pins,
                )
        else:
            hh_code = torch.round(half_h_eff / scale).clamp_(qmin, qmax)
            hh_val = hh_code * scale
            sat_count = (
                channels * (J0_code.abs() >= qmax).sum()
                + wing_weight * (hh_code.abs() >= qmax).sum()
                if collect_stats
                else None
            )
            stats = _factored_statistics(
                J0,
                J0_val,
                half_h_eff,
                hh_val,
                channels=channels,
                fixed_spin_pins=pins,
                method=method,
                bits=bits,
                scale=scale,
                saturation_count=sat_count,
                collect_stats=collect_stats,
            )
        return FactoredAugmentedQuantization(
            J0_value=J0_val,
            half_h_value=hh_val,
            fixed_spin_pins=pins,
            stats=stats,
            J0_code=J0_code,
            half_h_code=hh_code,
            scale=scale,
            qmin=qmin,
            qmax=qmax,
        )

    if method == "int_affine_augmented":
        qmin = 0
        qmax = 2**bits - 1
        zero = J0.new_tensor(0.0)
        # Diagonal of J0 and the m x m fixed-spin corner are identically zero.
        minimum = torch.minimum(torch.minimum(J0.detach().min(), half_h.detach().min()), zero)
        maximum = torch.maximum(torch.maximum(J0.detach().max(), half_h.detach().max()), zero)
        span = maximum - minimum
        positive_span = span > 0
        safe_span = torch.where(positive_span, span, J0.new_tensor(1.0))
        scale = torch.where(positive_span, safe_span / (qmax - qmin), J0.new_tensor(1.0))
        zero_point = torch.where(positive_span, torch.round(qmin - minimum / scale), zero)
        J0_raw = torch.round(J0 / scale + zero_point).clamp_(qmin, qmax)
        hh_raw = torch.round(half_h / scale + zero_point).clamp_(qmin, qmax)
        J0_code = torch.where(positive_span, J0_raw - zero_point, torch.zeros_like(J0))
        hh_code = torch.where(positive_span, hh_raw - zero_point, torch.zeros_like(half_h))
        J0_val = torch.where(positive_span, J0_code * scale, J0.detach())
        hh_val = torch.where(positive_span, hh_code * scale, half_h.detach())
        if collect_stats:
            corner_raw = torch.round(zero_point).clamp_(qmin, qmax)
            corner_sat = channels * pins * pins * ((corner_raw <= qmin) | (corner_raw >= qmax)).long()
            sat_count = torch.where(
                positive_span,
                channels * ((J0_raw <= qmin) | (J0_raw >= qmax)).sum()
                + wing_weight * ((hh_raw <= qmin) | (hh_raw >= qmax)).sum()
                + corner_sat,
                zero.long(),
            )
        else:
            sat_count = None
        stats = _factored_statistics(
            J0,
            J0_val,
            half_h,
            hh_val,
            channels=channels,
            fixed_spin_pins=pins,
            method=method,
            bits=bits,
            scale=scale,
            zero_point=zero_point,
            saturation_count=sat_count,
            collect_stats=collect_stats,
        )
        return FactoredAugmentedQuantization(
            J0_value=J0_val,
            half_h_value=hh_val,
            fixed_spin_pins=pins,
            stats=stats,
            J0_code=J0_code,
            half_h_code=hh_code,
            scale=scale,
            zero_point=zero_point,
            qmin=qmin,
            qmax=qmax,
        )

    dtype = torch.float8_e4m3fn if method == "fp8_e4m3" else torch.float8_e5m2
    J0_val = J0.to(dtype).to(torch.float32)
    hh_val = half_h.to(dtype).to(torch.float32)
    sat_count = (
        channels * (~torch.isfinite(J0_val)).sum()
        + wing_weight * (~torch.isfinite(hh_val)).sum()
        if collect_stats
        else None
    )
    stats = _factored_statistics(
        J0,
        J0_val,
        half_h,
        hh_val,
        channels=channels,
        fixed_spin_pins=pins,
        method=method,
        bits=8,
        saturation_count=sat_count,
        collect_stats=collect_stats,
    )
    stats["fp8_dtype"] = str(dtype).replace("torch.", "")
    return FactoredAugmentedQuantization(
        J0_value=J0_val,
        half_h_value=hh_val,
        fixed_spin_pins=pins,
        stats=stats,
    )

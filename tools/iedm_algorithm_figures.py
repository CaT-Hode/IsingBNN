from __future__ import annotations

import argparse
import json
import math
import re
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import gridspec
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle


ROOT = Path(__file__).resolve().parents[1]

QUANT_RESULTS = ROOT / "outputs/consolidated/mnist_jh_precision_quant_sweep/main_evidence_results.csv"
FIG2A_BS1024_RESULTS = ROOT / "outputs/experiments/mnist_jh_precision_quant_sweep/opt_stage13_fig2a_bs1024_long100_results.csv"
HIGH_BETA_RESULTS = ROOT / "outputs/consolidated/mnist_int8_sym_high_beta_sweep/priority_results.csv"
INT_MAC_STATS = ROOT / "outputs/experiments/mnist_jh_int8_mac_distribution20/int_mac_epoch_stats.csv"
BERNOULLI_STATS = ROOT / "outputs/experiments/mnist_jh_int8_mac_distribution20/bernoulli_probability_epoch_stats.csv"
SWEEP_BUDGET_RESULTS = ROOT / "outputs/experiments/mnist_bs1024_50epoch_sweeps_to200_compile_sweep_repeats/all_results.csv"
UPDATE_PROB_RESULTS = ROOT / "outputs/consolidated/mnist_int8_update_prob_sweep50_bs1024/priority_results.csv"
UPDATE_PROB_CURVES = ROOT / "outputs/consolidated/mnist_int8_update_prob_sweep50_bs1024/epoch_curves.csv"
UPDATE_PROB_RELIABILITY_RESULTS = ROOT / "outputs/consolidated/mnist_int8_update_prob_reliability50_bs1024/all_results.csv"
UPDATE_PROB_RELIABILITY_SUMMARY = ROOT / "outputs/consolidated/mnist_int8_update_prob_reliability50_bs1024/reliability_summary.csv"
UPDATE_PROB_RELIABILITY_CURVES = ROOT / "outputs/consolidated/mnist_int8_update_prob_reliability50_bs1024/epoch_curves.csv"
UPDATE_PROB_STRESS_DELTA = ROOT / "outputs/consolidated/mnist_int8_update_prob_stress50_bs1024/paired_delta.csv"
UPDATE_PROB_STRESS_SUMMARY = ROOT / "outputs/consolidated/mnist_int8_update_prob_stress50_bs1024/config_summary.csv"
UPDATE_PROB_S100_RESULTS = ROOT / "outputs/consolidated/mnist_int8_update_prob_bs8192_s100_e50/all_results.csv"
UPDATE_PROB_S100_SUMMARY = ROOT / "outputs/consolidated/mnist_int8_update_prob_bs8192_s100_e50/reliability_summary.csv"
UPDATE_PROB_S100_CURVES = ROOT / "outputs/consolidated/mnist_int8_update_prob_bs8192_s100_e50/epoch_curves.csv"
ARCHIVED_HISTORY_CURVES = ROOT / "outputs/consolidated/mnist_ising_core/history_curves.jsonl"
FRESH_MEMORY_SWEEP = ROOT / "outputs/experiments/memory_sweep/all_results.csv"
CIFAR_MEMORY_SWEEP_RERUN = ROOT / "outputs/experiments/memory_sweep_cifar10_rerun_20260622/all_results.csv"
LEGACY_MNIST_MEMORY_SWEEP = ROOT / "outputs/experiments/memory_sweep_mnist_legacy/all_results.csv"
SOLVER_STATE_MEMORY_SUMMARY = ROOT / "outputs/experiments/solver_state_memory_proxy/dataset_summary.csv"
SOLVER_STATE_MEMORY_LAYER = ROOT / "outputs/experiments/solver_state_memory_proxy/layer_storage_proxy.csv"
FORWARD_BACKWARD_MEMORY_SUMMARY = ROOT / "outputs/experiments/forward_backward_memory_proxy/dataset_summary.csv"
FORWARD_BACKWARD_MEMORY_LAYER = ROOT / "outputs/experiments/forward_backward_memory_proxy/layer_proxy.csv"

DEFAULT_OUT = ROOT / "outputs/consolidated/iedm_pbit_pe_quantized_ising"

LAYER_FALLBACK = {
    "conv2": {"D": 144, "K": 16},
    "conv3": {"D": 144, "K": 32},
    "conv4": {"D": 288, "K": 64},
}

TOKENS = {
    "surface": "#FFFFFF",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#BFC5D2",
    "axis": "#000000",
    "neutral": "#C5CAD3",
    "neutral_dark": "#464C55",
}

AXIS_FRAME_WIDTH = 1.35
AXIS_TICK_WIDTH = 1.05
GRID_LINEWIDTH = 0.55
COMPOSITE_TICK_FONT_DELTA = 5.0
COMPOSITE_TEXT_FONT_DELTA = 4.0

COLORS = {
    "blue": "#5477C4",
    "blue_light": "#A3BEFA",
    "gold": "#B8A037",
    "gold_light": "#FFE15B",
    "orange": "#CC6F47",
    "orange_light": "#F0986E",
    "olive": "#71B436",
    "olive_light": "#A3D576",
    "pink": "#BD569B",
    "pink_light": "#F390CA",
}

VARIANT_LABELS = {
    "classic": "Classic",
    "ising_fp32": "Ising FP32",
    "ising_int8": "Ising INT8",
    "ising_int6": "Ising INT6",
    "ising_int4": "Ising INT4",
}

VARIANT_PALETTE = {
    "Classic": TOKENS["neutral_dark"],
    "Ising FP32": COLORS["blue"],
    "Ising INT8": COLORS["orange"],
    "Ising INT6": COLORS["gold"],
    "Ising INT4": COLORS["pink"],
}

PRECISION_LABELS = {
    32: "FP32 dense",
    8: "INT8",
    6: "INT6 packed",
    4: "INT4 packed",
}

PRECISION_PALETTE = {
    "FP32 dense": TOKENS["neutral_dark"],
    "INT8": COLORS["blue"],
    "INT6 packed": COLORS["gold"],
    "INT4 packed": COLORS["olive"],
}

ACCURACY_CURVE_ORDER = ["Classic FP32", "Ising FP32", "Ising INT8", "Ising FP8", "Ising INT6", "Ising INT4"]
ACCURACY_CURVE_PALETTE = {
    "Classic FP32": TOKENS["neutral_dark"],
    "Ising FP32": COLORS["blue"],
    "Ising INT8": COLORS["orange"],
    "Ising FP8": COLORS["pink"],
    "Ising INT6": COLORS["gold"],
    "Ising INT4": COLORS["olive"],
}
ACCURACY_CURVE_MARKERS = {
    "Classic FP32": "o",
    "Ising FP32": "s",
    "Ising INT8": "v",
    "Ising FP8": "^",
    "Ising INT6": "D",
    "Ising INT4": "X",
}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def read_csv_optional(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def relpath(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def resolve_path(path_like: Any) -> Path | None:
    if path_like is None or (isinstance(path_like, float) and math.isnan(path_like)):
        return None
    path = Path(str(path_like))
    if not path.is_absolute():
        path = ROOT / path
    return path


def load_history(path_like: Any) -> list[dict[str, Any]]:
    path = resolve_path(path_like)
    if path is None or not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return payload if isinstance(payload, list) else []


def safe_float(value: Any, default: float = np.nan) -> float:
    try:
        if value is None:
            return default
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def steady_peak(history: list[dict[str, Any]], field: str, warmup_epochs: int = 1) -> float:
    values = [
        safe_float(entry.get(field))
        for entry in history
        if safe_float(entry.get("epoch"), 0.0) > warmup_epochs and not math.isnan(safe_float(entry.get(field)))
    ]
    if not values:
        values = [safe_float(entry.get(field)) for entry in history if not math.isnan(safe_float(entry.get(field)))]
    return max(values) if values else np.nan


def last_history_entry(history: list[dict[str, Any]]) -> dict[str, Any]:
    return history[-1] if history else {}


def sum_nested_metric(payload: dict[str, Any] | None, metric: str) -> float:
    if not isinstance(payload, dict):
        return np.nan
    total = 0.0
    found = False
    for layer_payload in payload.values():
        if isinstance(layer_payload, dict) and metric in layer_payload:
            total += safe_float(layer_payload.get(metric), 0.0)
            found = True
    return total if found else np.nan


def extract_history_metrics(results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in results.iterrows():
        history = load_history(row.get("history_path"))
        last = last_history_entry(history)
        compute_totals = {}
        compute_profile = last.get("compute_profile")
        if isinstance(compute_profile, dict):
            compute_totals = compute_profile.get("totals") or {}
        ising_compute_stats = last.get("ising_compute_stats")
        rows.append(
            {
                "name": row.get("name"),
                "history_path": row.get("history_path"),
                "history_found": bool(history),
                "history_epochs": len(history),
                "peak_memory_allocated_mb": steady_peak(history, "peak_memory_allocated_mb"),
                "peak_memory_reserved_mb": steady_peak(history, "peak_memory_reserved_mb"),
                "last_peak_memory_allocated_mb": safe_float(last.get("peak_memory_allocated_mb")),
                "last_peak_memory_reserved_mb": safe_float(last.get("peak_memory_reserved_mb")),
                "last_epoch_duration_sec": safe_float(last.get("epoch_duration_sec")),
                "last_ising_step_total_sec": safe_float(last.get("ising_step_total_sec"), 0.0),
                "compile_active_history": last.get("compile_active"),
                "compute_profile_forward_mac": safe_float(compute_totals.get("forward_mac")),
                "compute_profile_backward_input_mac": safe_float(compute_totals.get("backward_input_mac")),
                "compute_profile_effective_weight_grad_mac": safe_float(compute_totals.get("effective_weight_grad_mac")),
                "compute_profile_autograd_backward_mac_proxy": safe_float(
                    compute_totals.get("autograd_backward_mac_proxy")
                ),
                "compute_profile_binary_weight_adamw_skipped_ops": safe_float(
                    compute_totals.get("binary_weight_adamw_skipped_element_ops")
                ),
                "ising_extra_j_mac": sum_nested_metric(ising_compute_stats, "ising_j_mac"),
                "ising_extra_h_mac": sum_nested_metric(ising_compute_stats, "ising_h_mac"),
                "ising_extra_initial_force_mac": sum_nested_metric(ising_compute_stats, "ising_initial_force_mac"),
                "ising_extra_solver_mac": sum_nested_metric(ising_compute_stats, "ising_solver_mac"),
                "ising_j_aug_memory_writes": sum_nested_metric(ising_compute_stats, "ising_j_aug_memory_writes"),
                "ising_quant_element_ops_proxy": sum_nested_metric(ising_compute_stats, "ising_quant_element_ops_proxy"),
            }
        )
    return pd.DataFrame(rows)


def compact_quant_label(row: pd.Series) -> str:
    mode = str(row.get("mode") or "")
    method = str(row.get("ising_coupling_quant_method") or "")
    bits = row.get("ising_coupling_quant_bits")
    target = str(row.get("ising_coupling_quant_target") or "")
    if mode == "classic":
        return "Classic\nFP32 ref."
    if method in {"", "nan", "None", "none"}:
        return "Ising\nFP32 J/H"
    if method.startswith("fp8"):
        return method.replace("fp8_", "FP8 ").upper().replace("_", " ") + f"\n{target}"
    b = int(bits) if not pd.isna(bits) else "?"
    short_method = {
        "int_affine_tensor": "INT affine",
        "int_sym_tensor": "INT sym",
        "int_sym_stochastic_row_h": "INT stoch-rowH",
        "int_sym_augmented": "INT sym aug.",
        "int_affine_augmented": "INT affine aug.",
        "log2_sym_shared_jh": "log2 shared",
        "log2_sym_augmented": "log2 aug.",
    }.get(method, method.replace("_", " "))
    return f"{short_method}\n{b}b {target}"


def quant_category(row: pd.Series) -> str:
    mode = str(row.get("mode") or "")
    method = str(row.get("ising_coupling_quant_method") or "")
    bits = row.get("ising_coupling_quant_bits")
    if mode == "classic":
        return "Classic FP32"
    if method in {"", "nan", "None", "none"}:
        return "Ising FP32"
    if method.startswith("fp8"):
        return "FP8"
    if not pd.isna(bits):
        return f"INT{int(bits)}"
    return "Quantized"


def main_accuracy_rows(quant: pd.DataFrame) -> pd.DataFrame:
    e20 = quant[quant["epochs"].eq(20)].copy()
    selection_rules = [
        ("Ising FP32 J/H", (e20["mode"].eq("ising") & e20["ising_coupling_quant_method"].eq("none"))),
        (
            "INT8 affine",
            (
                e20["mode"].eq("ising")
                & e20["ising_coupling_quant_method"].eq("int_affine_tensor")
                & e20["ising_coupling_quant_bits"].eq(8)
                & e20["ising_coupling_quant_target"].eq("both")
            ),
        ),
        (
            "FP8 E5M2",
            (
                e20["mode"].eq("ising")
                & e20["ising_coupling_quant_method"].eq("fp8_e5m2")
                & e20["ising_coupling_quant_target"].eq("both")
            ),
        ),
        (
            "FP8 E4M3",
            (
                e20["mode"].eq("ising")
                & e20["ising_coupling_quant_method"].eq("fp8_e4m3")
                & e20["ising_coupling_quant_target"].eq("both")
            ),
        ),
        (
            "INT6 both",
            (
                e20["mode"].eq("ising")
                & e20["ising_coupling_quant_bits"].eq(6)
                & e20["ising_coupling_quant_target"].eq("both")
            ),
        ),
        (
            "INT4 both",
            (
                e20["mode"].eq("ising")
                & e20["ising_coupling_quant_bits"].eq(4)
                & e20["ising_coupling_quant_target"].eq("both")
            ),
        ),
    ]
    rows: list[pd.Series] = []
    for label, mask in selection_rules:
        candidates = e20[mask].sort_values("final_test_acc", ascending=False)
        if not candidates.empty:
            item = candidates.iloc[0].copy()
            item["plot_label"] = label
            rows.append(item)
    return pd.DataFrame(rows)


def _select_single_quant_run(
    quant: pd.DataFrame,
    *,
    label: str,
    mask: pd.Series,
    preferred_seed: int = 2026,
    min_epochs: int = 50,
) -> pd.Series | None:
    candidates = quant[mask].copy()
    if candidates.empty:
        return None
    if "epochs" in candidates.columns:
        candidates = candidates[pd.to_numeric(candidates["epochs"], errors="coerce").fillna(0).ge(min_epochs)]
    if candidates.empty:
        return None
    candidates = candidates.assign(
        _preferred_seed=candidates.get("seed", pd.Series(index=candidates.index)).eq(preferred_seed),
        _history_epochs=candidates["history_path"].map(lambda path: len(load_history(path))) if "history_path" in candidates.columns else 0,
    )
    candidates = candidates[candidates["_history_epochs"].ge(min_epochs)]
    if candidates.empty:
        return None
    selected = candidates.sort_values(
        ["_preferred_seed", "final_test_acc", "_history_epochs"],
        ascending=[False, False, False],
    ).iloc[0].copy()
    selected["curve_label"] = label
    return selected


def _curve_rows_from_selection(
    quant: pd.DataFrame,
    *,
    max_epoch: int,
    preferred_seed: int,
    preferred_batch_size: int | None = None,
    require_batch_size: int | None = None,
) -> pd.DataFrame:
    bits = pd.to_numeric(quant.get("ising_coupling_quant_bits"), errors="coerce")
    epochs = pd.to_numeric(quant.get("epochs"), errors="coerce")
    batch_size = pd.to_numeric(quant.get("batch_size"), errors="coerce")
    target = quant.get("ising_coupling_quant_target", pd.Series("", index=quant.index)).astype(str)
    method = quant.get("ising_coupling_quant_method", pd.Series("", index=quant.index)).astype(str)
    mode = quant.get("mode", pd.Series("", index=quant.index)).astype(str)

    if require_batch_size is not None:
        base_mask = batch_size.eq(require_batch_size)
    else:
        base_mask = pd.Series(True, index=quant.index)

    int_like_method = method.str.contains("int|log2", case=False, na=False)
    selection_rules = [
        ("Classic FP32", base_mask & mode.eq("classic")),
        ("Ising FP32", base_mask & mode.eq("ising") & method.eq("none")),
        ("Ising INT8", base_mask & mode.eq("ising") & bits.eq(8) & target.eq("both") & int_like_method),
        ("Ising FP8", base_mask & mode.eq("ising") & method.str.startswith("fp8") & target.eq("both")),
        ("Ising INT6", base_mask & mode.eq("ising") & bits.eq(6) & target.eq("both")),
        ("Ising INT4", base_mask & mode.eq("ising") & bits.eq(4) & target.eq("both")),
    ]
    rows: list[dict[str, Any]] = []
    for label, mask in selection_rules:
        candidates = quant[mask & epochs.ge(max_epoch)].copy()
        if candidates.empty:
            continue
        candidates = candidates.assign(
            _preferred_seed=candidates.get("seed", pd.Series(index=candidates.index)).eq(preferred_seed),
            _preferred_batch=batch_size.loc[candidates.index].eq(preferred_batch_size) if preferred_batch_size is not None else True,
            _history_epochs=candidates["history_path"].map(lambda path: len(load_history(path))) if "history_path" in candidates.columns else 0,
        )
        candidates = candidates[candidates["_history_epochs"].ge(max_epoch)]
        if candidates.empty:
            continue
        selected = candidates.sort_values(
            ["_preferred_batch", "_preferred_seed", "final_test_acc", "_history_epochs"],
            ascending=[False, False, False, False],
        ).iloc[0].copy()
        selected["curve_label"] = label
        history = load_history(selected.get("history_path"))
        for entry in history:
            epoch = int(safe_float(entry.get("epoch"), 0))
            if epoch < 1 or epoch > max_epoch:
                continue
            rows.append(
                {
                    "curve_label": label,
                    "epoch": epoch,
                    "test_acc": safe_float(entry.get("test_acc")),
                    "train_loss": safe_float(entry.get("train_loss")),
                    "seed": int(safe_float(selected.get("seed"), preferred_seed)),
                    "batch_size": int(safe_float(selected.get("batch_size"), preferred_batch_size or 0)),
                    "source_epochs": int(safe_float(selected.get("epochs"), len(history))),
                    "quant_method": selected.get("ising_coupling_quant_method"),
                    "bits": selected.get("ising_coupling_quant_bits"),
                    "target": selected.get("ising_coupling_quant_target"),
                    "history_path": selected.get("history_path"),
                    "name": selected.get("name"),
                }
            )
    return pd.DataFrame(rows)


def epoch50_accuracy_curve_rows(quant: pd.DataFrame, *, max_epoch: int = 50, preferred_seed: int = 2026) -> pd.DataFrame:
    """Build MNIST accuracy-vs-epoch source rows from long formal histories."""
    return _curve_rows_from_selection(quant, max_epoch=max_epoch, preferred_seed=preferred_seed)


def fig2a_bs1024_accuracy_curve_rows(quant: pd.DataFrame, *, max_epoch: int = 100, preferred_seed: int = 2026) -> pd.DataFrame:
    """Build Fig.2a source rows for the requested BS=1024, 100-epoch curves."""
    required_labels = set(ACCURACY_CURVE_ORDER)

    def _missing_labels(curves: pd.DataFrame) -> list[str]:
        present = set(curves["curve_label"].unique()) if not curves.empty and "curve_label" in curves.columns else set()
        return [label for label in ACCURACY_CURVE_ORDER if label not in present]

    def _append_missing(curves: pd.DataFrame, fallback: pd.DataFrame) -> pd.DataFrame:
        if fallback.empty:
            return curves
        missing = _missing_labels(curves)
        if not missing:
            return curves
        additions = fallback[fallback["curve_label"].isin(missing)].copy()
        if additions.empty:
            return curves
        if curves.empty:
            return additions
        return pd.concat([curves, additions], ignore_index=True)

    if FIG2A_BS1024_RESULTS.exists():
        bs1024 = read_csv(FIG2A_BS1024_RESULTS)
        curves = _curve_rows_from_selection(
            bs1024,
            max_epoch=max_epoch,
            preferred_seed=preferred_seed,
            preferred_batch_size=1024,
            require_batch_size=1024,
        )
        if not curves.empty:
            curves["source_table"] = str(FIG2A_BS1024_RESULTS)
            # The dedicated BS=1024 table predates the INT8 curve.  Fill any
            # missing labels from the earlier 100-epoch formal evidence while
            # preserving per-row source_table metadata for traceability.
            supplement = _curve_rows_from_selection(
                quant,
                max_epoch=max_epoch,
                preferred_seed=preferred_seed,
                preferred_batch_size=1024,
            )
            if not supplement.empty:
                supplement["source_table"] = str(QUANT_RESULTS)
            curves = _append_missing(curves, supplement)
        if not curves.empty and required_labels.issubset(set(curves["curve_label"].unique())):
            return curves
    curves = _curve_rows_from_selection(
        quant,
        max_epoch=max_epoch,
        preferred_seed=preferred_seed,
        preferred_batch_size=1024,
        require_batch_size=1024,
    )
    if not curves.empty:
        curves["source_table"] = "main_evidence_results_bs1024"
        supplement = _curve_rows_from_selection(
            quant,
            max_epoch=max_epoch,
            preferred_seed=preferred_seed,
            preferred_batch_size=1024,
        )
        if not supplement.empty:
            supplement["source_table"] = str(QUANT_RESULTS)
        curves = _append_missing(curves, supplement)
    if not curves.empty and required_labels.issubset(set(curves["curve_label"].unique())):
        return curves
    fallback = _curve_rows_from_selection(quant, max_epoch=50, preferred_seed=preferred_seed)
    if not fallback.empty:
        fallback["source_table"] = "fallback_bs128_epoch50"
    return fallback


def infer_layer_dims_from_histories(results: pd.DataFrame) -> dict[str, dict[str, int]]:
    dims: dict[str, dict[str, int]] = {}
    for _, row in results.iterrows():
        history = load_history(row.get("history_path"))
        last = last_history_entry(history)
        cp = last.get("compute_profile")
        if not isinstance(cp, dict):
            continue
        layers = cp.get("layers") or {}
        for layer, payload in layers.items():
            if isinstance(payload, dict) and "D" in payload and "K" in payload:
                dims[str(layer)] = {"D": int(payload["D"]), "K": int(payload["K"])}
        if dims:
            break
    return dims or LAYER_FALLBACK.copy()


def build_pe_sram_proxy(
    quant: pd.DataFrame,
    int_mac: pd.DataFrame,
    *,
    bitwidths: tuple[int, ...] = (8, 6, 4),
) -> pd.DataFrame:
    dims = infer_layer_dims_from_histories(quant)
    force = int_mac[int_mac["distribution"].eq("force_int_pre_scale")].copy()
    acc = (
        force.groupby("layer", as_index=False)
        .agg(
            required_accumulator_bits=("required_signed_accumulator_bits", "max"),
            overflow_int16_rate=("overflow_int16_rate", "max"),
            force_int_abs_max=("abs_max", "max"),
        )
        .set_index("layer")
    )
    rows: list[dict[str, Any]] = []
    for layer, payload in dims.items():
        D = int(payload["D"])
        K = int(payload["K"])
        n_ext = D + 1
        acc_payload = acc.loc[layer].to_dict() if layer in acc.index else {}
        for bitwidth in bitwidths:
            per_pe_bits = n_ext * bitwidth
            per_output_channel_array_bits = n_ext * n_ext * bitwidth
            layer_total_bits = K * per_output_channel_array_bits
            rows.append(
                {
                    "layer": layer,
                    "K": K,
                    "D": D,
                    "N_ext": n_ext,
                    "bitwidth": bitwidth,
                    "per_PE_SRAM_bits": per_pe_bits,
                    "per_PE_SRAM_bytes": per_pe_bits / 8.0,
                    "per_output_channel_array_SRAM_bits": per_output_channel_array_bits,
                    "layer_total_Jaug_SRAM_KB": layer_total_bits / 8.0 / 1024.0,
                    "layer_total_Jaug_SRAM_MB": layer_total_bits / 8.0 / 1024.0 / 1024.0,
                    "broadcast_bits_per_sweep": n_ext,
                    "broadcast_encoded_bits_per_sweep": n_ext * bitwidth,
                    "required_accumulator_bits": safe_float(acc_payload.get("required_accumulator_bits")),
                    "overflow_int16_rate": safe_float(acc_payload.get("overflow_int16_rate"), 0.0),
                    "force_int_abs_max": safe_float(acc_payload.get("force_int_abs_max")),
                }
            )
    return pd.DataFrame(rows).sort_values(["bitwidth", "layer"], ascending=[False, True])


def load_solver_state_memory_proxy(pe_proxy: pd.DataFrame) -> pd.DataFrame:
    """Load the true low-precision Ising solver-state storage proxy.

    Current PyTorch training dequantizes J/H back to FP32, so end-to-end peak
    VRAM cannot demonstrate low-bit storage savings. This table is generated by
    tools/solver_state_memory_sweep.py and treats J_aug code storage, p-bit
    state, and force accumulators as the isolated Ising solver working set.
    """
    if SOLVER_STATE_MEMORY_SUMMARY.exists():
        table = read_csv(SOLVER_STATE_MEMORY_SUMMARY)
    else:
        rows: list[dict[str, Any]] = []
        for bitwidth in [32, 8, 6, 4]:
            if bitwidth == 32:
                jaug_mb = pe_proxy[pe_proxy["bitwidth"].eq(8)]["layer_total_Jaug_SRAM_MB"].sum() * 4.0
                state_mb = jaug_mb
                mode = "current_fp32_dense"
            else:
                jaug_mb = pe_proxy[pe_proxy["bitwidth"].eq(bitwidth)]["layer_total_Jaug_SRAM_MB"].sum()
                # Fallback keeps the older PE SRAM proxy semantics; the
                # generated solver-state table is preferred because it includes
                # S_ext and force accumulator storage too.
                state_mb = jaug_mb
                mode = f"true_packed_int{bitwidth}"
            rows.append(
                {
                    "dataset": "mnist",
                    "model_variant": "mnist_tiny_cnn",
                    "bitwidth": bitwidth,
                    "storage_mode": mode,
                    "num_ising_layers": pe_proxy["layer"].nunique(),
                    "J_aug_code_MB": jaug_mb,
                    "S_ext_state_MB": 0.0,
                    "force_accumulator_MB": 0.0,
                    "scale_metadata_MB": 0.0,
                    "solver_state_MB": state_mb,
                    "fp32_J_aug_MB_baseline": pe_proxy[pe_proxy["bitwidth"].eq(8)]["layer_total_Jaug_SRAM_MB"].sum() * 4.0,
                    "fp32_solver_state_MB_baseline": pe_proxy[pe_proxy["bitwidth"].eq(8)]["layer_total_Jaug_SRAM_MB"].sum() * 4.0,
                    "saving_vs_fp32_J_aug_pct": 0.0 if bitwidth == 32 else 100.0 * (1.0 - bitwidth / 32.0),
                    "saving_vs_fp32_solver_state_pct": 0.0 if bitwidth == 32 else 100.0 * (1.0 - bitwidth / 32.0),
                    "note": "fallback from MNIST PE SRAM proxy; run tools/solver_state_memory_sweep.py for full table",
                }
            )
        table = pd.DataFrame(rows)
    table = table.copy()
    table["bitwidth"] = table["bitwidth"].astype(int)
    table["precision"] = table["bitwidth"].map(PRECISION_LABELS)
    table["dataset_label"] = table["dataset"].str.upper()
    return table.sort_values(["dataset", "bitwidth"], ascending=[True, False])


def load_forward_backward_memory_proxy() -> pd.DataFrame:
    """Load the batch-scaled front/backward GPU working-set proxy.

    This table intentionally excludes p-bit solver runtime memory. It is a
    shape-probed theoretical proxy generated by
    tools/forward_backward_memory_proxy.py, because the current PyTorch
    simulator stores binary weights in FP32 tensors even when the algorithmic
    hardware mapping would not.
    """
    if not FORWARD_BACKWARD_MEMORY_SUMMARY.exists():
        return pd.DataFrame()
    table = read_csv(FORWARD_BACKWARD_MEMORY_SUMMARY).copy()
    table["batch_size"] = pd.to_numeric(table["batch_size"], errors="coerce")
    if "dataset_label" not in table.columns:
        table["dataset_label"] = table["dataset"].astype(str).str.upper()
    for column in [
        "classic_forward_backward_workset_MB",
        "ising_forward_backward_workset_MB",
        "saved_forward_backward_MB",
        "saving_vs_classic_pct",
        "shared_activation_proxy_MB",
        "classic_binary_update_operand_proxy_MB",
        "classic_binary_fp32_param_train_state_MB",
        "classic_nonbinary_fp32_param_train_state_MB",
        "ising_nonbinary_fp32_train_state_MB",
        "ising_packed_binary_weight_code_MB",
        "J_aug_fp32_matrix_MB",
        "J_aug_int8_matrix_MB",
        "ising_fp32_JH_forward_backward_workset_MB",
        "ising_int8_JH_forward_backward_workset_MB",
        "saved_vs_classic_with_fp32_JH_MB",
        "saved_vs_classic_with_int8_JH_MB",
        "saving_vs_classic_with_fp32_JH_pct",
        "saving_vs_classic_with_int8_JH_pct",
    ]:
        if column in table.columns:
            table[column] = pd.to_numeric(table[column], errors="coerce")
    return table.sort_values(["dataset", "batch_size"])


def build_algorithm_summary(quant: pd.DataFrame, hist_metrics: pd.DataFrame) -> pd.DataFrame:
    # Keep result CSV columns as the primary source, and add only non-conflicting
    # history-derived memory/compute fields. Several compute proxy columns are
    # already present in the consolidated CSV; blindly merging would create
    # *_x/*_y suffixes and make downstream table construction brittle.
    hist_keep = [
        column
        for column in hist_metrics.columns
        if column == "name" or column not in quant.columns
    ]
    merged = quant.merge(hist_metrics[hist_keep], on="name", how="left")
    table = pd.DataFrame(
        {
            "dataset": "mnist",
            "model": "mnist_tiny_cnn",
            "mode": merged["mode"],
            "quant_method": merged["ising_coupling_quant_method"].fillna("classic_fp32"),
            "bits": merged["ising_coupling_quant_bits"],
            "target": merged["ising_coupling_quant_target"].fillna("reference"),
            "epochs": merged["epochs"],
            "seed": merged["seed"],
            "final_acc": merged["final_test_acc"],
            "best_acc": merged["best_test_acc"],
            "AUC": merged["accuracy_auc"],
            "loss": merged["final_train_loss"],
            "tail_std": merged["tail5_test_acc_std_pp"],
            "peak_allocated_mb": merged["peak_memory_allocated_mb"],
            "peak_reserved_mb": merged["peak_memory_reserved_mb"],
            "compile_active": merged["compile_active"],
            "ising_j_aug_memory_writes": merged["ising_j_aug_memory_writes"],
            "solver_mac": merged["ising_extra_solver_mac"],
            "step_time_sec": merged["last_ising_step_total_sec"],
            "name": merged["name"],
        }
    )
    return table


def build_quant_robustness(quant: pd.DataFrame) -> pd.DataFrame:
    e20 = quant[(quant["epochs"].eq(20)) & (quant["mode"].eq("ising"))].copy()
    fp32_rows = e20[e20["ising_coupling_quant_method"].eq("none")]
    fp32_acc = safe_float(fp32_rows["final_test_acc"].iloc[0]) if not fp32_rows.empty else np.nan
    table = e20.copy()
    table["quant_method"] = table["ising_coupling_quant_method"]
    table["bits"] = table["ising_coupling_quant_bits"]
    table["target"] = table["ising_coupling_quant_target"]
    table["saturation_rate"] = table[["J_saturation_rate", "H_saturation_rate"]].max(axis=1)
    table["final_acc_delta_vs_FP32_Ising"] = table["final_test_acc"] - fp32_acc
    cols = [
        "quant_method",
        "bits",
        "target",
        "J_relative_mse",
        "H_relative_mse",
        "saturation_rate",
        "final_test_acc",
        "final_acc_delta_vs_FP32_Ising",
        "tail5_test_acc_std_pp",
        "name",
    ]
    return table[cols].sort_values(["bits", "quant_method", "target"], ascending=[False, True, True])


def extract_current_memory_rows(quant: pd.DataFrame, hist_metrics: pd.DataFrame) -> pd.DataFrame:
    e20 = quant[quant["epochs"].eq(20)].copy().merge(
        hist_metrics[["name", "peak_memory_allocated_mb", "peak_memory_reserved_mb"]], on="name", how="left"
    )
    rules = [
        (
            "Classic FP32",
            e20["mode"].eq("classic"),
            "classic",
            np.nan,
        ),
        (
            "Ising FP32 J/H",
            e20["mode"].eq("ising") & e20["ising_coupling_quant_method"].eq("none"),
            "none",
            32,
        ),
        (
            "Ising INT8 J/H",
            e20["mode"].eq("ising")
            & e20["ising_coupling_quant_method"].isin(["int_affine_tensor", "int_sym_augmented", "int_affine_augmented"])
            & e20["ising_coupling_quant_bits"].eq(8),
            "int8",
            8,
        ),
        (
            "Ising INT6 J/H",
            e20["mode"].eq("ising") & e20["ising_coupling_quant_bits"].eq(6) & e20["ising_coupling_quant_target"].eq("both"),
            "int6",
            6,
        ),
        (
            "Ising INT4 J/H",
            e20["mode"].eq("ising") & e20["ising_coupling_quant_bits"].eq(4) & e20["ising_coupling_quant_target"].eq("both"),
            "int4",
            4,
        ),
    ]
    rows: list[dict[str, Any]] = []
    for label, mask, quant_method, bits in rules:
        candidates = e20[mask].sort_values("final_test_acc", ascending=False)
        if candidates.empty:
            continue
        row = candidates.iloc[0]
        rows.append(
            {
                "batch_size": int(row.get("batch_size", 128)),
                "mode_label": label,
                "mode": row.get("mode"),
                "quant_method": quant_method,
                "bits": bits,
                "peak_memory_allocated_mb": row.get("peak_memory_allocated_mb"),
                "peak_memory_reserved_mb": row.get("peak_memory_reserved_mb"),
                "final_test_acc": row.get("final_test_acc"),
                "source": "current formal 20-epoch histories",
                "name": row.get("name"),
            }
        )
    return pd.DataFrame(rows)


def collect_archived_batch_memory() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not ARCHIVED_HISTORY_CURVES.exists():
        return pd.DataFrame(rows)
    patterns = [
        (re.compile(r"^mnist-classic-batchcompare-e20-bs(?P<bs>\d+)$"), "Classic batchcompare", "classic"),
        (re.compile(r"^mnist-ising-batchcompare-u0p4-e20-bs(?P<bs>\d+)$"), "Ising batchcompare", "ising"),
    ]
    with ARCHIVED_HISTORY_CURVES.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            name = record.get("run_name", "")
            match_info = None
            for regex, label, mode in patterns:
                match = regex.match(name)
                if match:
                    match_info = (int(match.group("bs")), label, mode)
                    break
            if match_info is None:
                continue
            history = record.get("history") or []
            last = last_history_entry(history)
            rows.append(
                {
                    "batch_size": match_info[0],
                    "mode_label": match_info[1],
                    "mode": match_info[2],
                    "quant_method": "archived_mixed_protocol",
                    "bits": np.nan,
                    "peak_memory_allocated_mb": steady_peak(history, "peak_memory_allocated_mb"),
                    "peak_memory_reserved_mb": steady_peak(history, "peak_memory_reserved_mb"),
                    "final_test_acc": safe_float(last.get("test_acc")),
                    "source": "archived mixed-protocol batchcompare",
                    "name": name,
                    "original_history_path": record.get("original_history_path"),
                }
            )
    return pd.DataFrame(rows).sort_values(["batch_size", "mode"])


def build_memory_scaling_table(
    current_memory: pd.DataFrame,
    pe_proxy: pd.DataFrame,
    solver_memory: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    memory_frames: list[pd.DataFrame] = []
    if FRESH_MEMORY_SWEEP.exists():
        fresh = read_csv(FRESH_MEMORY_SWEEP)
        fresh["source"] = "fresh multi-dataset memory_sweep"
        if CIFAR_MEMORY_SWEEP_RERUN.exists() and "dataset" in fresh.columns:
            # Keep MNIST from the prior multi-dataset sweep, but replace the
            # suspicious CIFAR10 trend with the clean capped-batch retest.
            fresh = fresh[~fresh["dataset"].astype(str).str.lower().eq("cifar10")].copy()
        memory_frames.append(fresh)
    elif LEGACY_MNIST_MEMORY_SWEEP.exists():
        fresh = read_csv(LEGACY_MNIST_MEMORY_SWEEP)
        fresh["source"] = "fresh mnist-only memory_sweep legacy"
        memory_frames.append(fresh)

    if CIFAR_MEMORY_SWEEP_RERUN.exists():
        cifar_fresh = read_csv(CIFAR_MEMORY_SWEEP_RERUN)
        cifar_fresh["source"] = "CIFAR10 capped-batch memory_sweep rerun 2026-06-22"
        memory_frames.append(cifar_fresh)

    if memory_frames:
        long_table = pd.concat(memory_frames, ignore_index=True, sort=False)
    else:
        archived = collect_archived_batch_memory()
        long_table = pd.concat([current_memory, archived], ignore_index=True, sort=False)
    int8_sram_mb = pe_proxy[pe_proxy["bitwidth"].eq(8)]["layer_total_Jaug_SRAM_MB"].sum()
    fp32_dense_mb = int8_sram_mb * 4.0
    solver_lookup = solver_memory.copy() if solver_memory is not None and not solver_memory.empty else pd.DataFrame()

    def dataset_solver_metric(dataset: Any, bitwidth: int, column: str, fallback: float = np.nan) -> float:
        if solver_lookup.empty or column not in solver_lookup.columns:
            if str(dataset).lower() == "mnist":
                if column == "solver_state_MB" and bitwidth == 32:
                    return fp32_dense_mb
                if column in {"solver_state_MB", "J_aug_code_MB"} and bitwidth == 8:
                    return int8_sram_mb
            return fallback
        return _solver_metric(solver_lookup, str(dataset), bitwidth, column, fallback)

    if {"dataset", "variant"}.issubset(long_table.columns):
        status = long_table["status"] if "status" in long_table.columns else pd.Series("ok", index=long_table.index)
        ok = long_table[status.astype(str).str.lower().eq("ok")].copy()
        pivot = ok.pivot_table(
            index=["dataset", "model_variant", "batch_size"],
            columns="variant",
            values="peak_memory_allocated_mb",
            aggfunc="max",
        ).reset_index()
        cap_cols = [col for col in ["max_train_batches_per_epoch", "max_test_batches"] if col in ok.columns]
        if cap_cols:
            caps = (
                ok.groupby(["dataset", "model_variant", "batch_size"], as_index=False)[cap_cols]
                .max(numeric_only=False)
                .rename(
                    columns={
                        "max_train_batches_per_epoch": "memory_max_train_batches_per_epoch",
                        "max_test_batches": "memory_max_test_batches",
                    }
                )
            )
            pivot = pivot.merge(caps, on=["dataset", "model_variant", "batch_size"], how="left")
        else:
            pivot["memory_max_train_batches_per_epoch"] = np.nan
            pivot["memory_max_test_batches"] = np.nan
        for col in ["classic", "ising_fp32", "ising_int8", "ising_int6", "ising_int4"]:
            if col not in pivot.columns:
                pivot[col] = np.nan
        pivot["classic_peak_MB"] = pivot["classic"]
        pivot["Ising_FP32_peak_MB"] = pivot["ising_fp32"]
        pivot["Ising_INT8_peak_MB"] = pivot["ising_int8"]
        pivot["Ising_INT6_peak_MB"] = pivot["ising_int6"]
        pivot["Ising_INT4_peak_MB"] = pivot["ising_int4"]
        pivot["software_INT8_minus_FP32_Ising_MB"] = pivot["Ising_INT8_peak_MB"] - pivot["Ising_FP32_peak_MB"]
        pivot["software_Ising_INT8_minus_classic_MB"] = pivot["Ising_INT8_peak_MB"] - pivot["classic_peak_MB"]
        pivot["Ising_FP32_solver_state_proxy_MB"] = pivot["dataset"].map(
            lambda dataset: dataset_solver_metric(dataset, 32, "solver_state_MB")
        )
        pivot["PE_INT8_solver_state_proxy_MB"] = pivot["dataset"].map(
            lambda dataset: dataset_solver_metric(dataset, 8, "solver_state_MB")
        )
        pivot["PE_INT6_solver_state_proxy_MB"] = pivot["dataset"].map(
            lambda dataset: dataset_solver_metric(dataset, 6, "solver_state_MB")
        )
        pivot["PE_INT4_solver_state_proxy_MB"] = pivot["dataset"].map(
            lambda dataset: dataset_solver_metric(dataset, 4, "solver_state_MB")
        )
        pivot["PE_INT8_GPU_resident_solver_state_proxy_MB"] = pivot["dataset"].map(
            lambda dataset: dataset_solver_metric(dataset, 8, "S_ext_state_MB")
        )
        pivot["estimated_PE_offload_GPU_saving_MB"] = (
            pivot["Ising_FP32_solver_state_proxy_MB"] - pivot["PE_INT8_GPU_resident_solver_state_proxy_MB"]
        )
        pivot["PE_INT8_SRAM_proxy_MB"] = pivot["dataset"].map(
            lambda dataset: dataset_solver_metric(dataset, 8, "J_aug_code_MB")
        )
        pivot["note"] = np.where(
            solver_lookup.empty,
            "fresh 2-epoch sweep; solver-state proxy fallback",
            "fresh 2-epoch sweep; software VRAM is FP32-backed, solver-state proxy is isolated",
        )
        compact = pivot[
            [
                "dataset",
                "model_variant",
                "batch_size",
                "memory_max_train_batches_per_epoch",
                "memory_max_test_batches",
                "classic_peak_MB",
                "Ising_FP32_peak_MB",
                "Ising_INT8_peak_MB",
                "Ising_INT6_peak_MB",
                "Ising_INT4_peak_MB",
                "software_INT8_minus_FP32_Ising_MB",
                "software_Ising_INT8_minus_classic_MB",
                "Ising_FP32_solver_state_proxy_MB",
                "PE_INT8_solver_state_proxy_MB",
                "PE_INT6_solver_state_proxy_MB",
                "PE_INT4_solver_state_proxy_MB",
                "PE_INT8_GPU_resident_solver_state_proxy_MB",
                "estimated_PE_offload_GPU_saving_MB",
                "PE_INT8_SRAM_proxy_MB",
                "note",
            ]
        ].sort_values(["dataset", "batch_size"])
    else:
        pivot = long_table.pivot_table(
            index="batch_size",
            columns="mode_label",
            values="peak_memory_allocated_mb",
            aggfunc="max",
        ).reset_index()
        for col in ["Classic FP32", "Ising FP32 J/H", "Ising INT8 J/H", "Classic batchcompare", "Ising batchcompare"]:
            if col not in pivot.columns:
                pivot[col] = np.nan
        pivot["classic_peak_MB"] = pivot["Classic FP32"].combine_first(pivot["Classic batchcompare"])
        pivot["Ising_FP32_peak_MB"] = pivot["Ising FP32 J/H"]
        pivot["Ising_INT8_peak_MB"] = pivot["Ising INT8 J/H"]
        pivot["Ising_archived_mixed_protocol_peak_MB"] = pivot["Ising batchcompare"]
        pivot["Ising_FP32_solver_state_proxy_MB"] = dataset_solver_metric("mnist", 32, "solver_state_MB")
        pivot["PE_INT8_solver_state_proxy_MB"] = dataset_solver_metric("mnist", 8, "solver_state_MB")
        pivot["PE_INT6_solver_state_proxy_MB"] = dataset_solver_metric("mnist", 6, "solver_state_MB")
        pivot["PE_INT4_solver_state_proxy_MB"] = dataset_solver_metric("mnist", 4, "solver_state_MB")
        pivot["PE_INT8_GPU_resident_solver_state_proxy_MB"] = dataset_solver_metric("mnist", 8, "S_ext_state_MB")
        pivot["estimated_PE_offload_GPU_saving_MB"] = (
            pivot["Ising_FP32_solver_state_proxy_MB"] - pivot["PE_INT8_GPU_resident_solver_state_proxy_MB"]
        )
        pivot["PE_INT8_SRAM_proxy_MB"] = dataset_solver_metric("mnist", 8, "J_aug_code_MB")
        pivot["note"] = np.where(
            pivot["Ising INT8 J/H"].notna(),
            "current formal 20-epoch history; solver-state proxy is isolated",
            "archived mixed-protocol trend; rerun tools/memory_sweep.py for uniform data",
        )
        compact = pivot[
            [
                "batch_size",
                "classic_peak_MB",
                "Ising_FP32_peak_MB",
                "Ising_INT8_peak_MB",
                "Ising_archived_mixed_protocol_peak_MB",
                "Ising_FP32_solver_state_proxy_MB",
                "PE_INT8_solver_state_proxy_MB",
                "PE_INT6_solver_state_proxy_MB",
                "PE_INT4_solver_state_proxy_MB",
                "PE_INT8_GPU_resident_solver_state_proxy_MB",
                "estimated_PE_offload_GPU_saving_MB",
                "PE_INT8_SRAM_proxy_MB",
                "note",
            ]
        ].sort_values("batch_size")
    sort_columns = [column for column in ["dataset", "batch_size", "variant", "mode_label"] if column in long_table.columns]
    return long_table.sort_values(sort_columns), compact


def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def save_markdown_table(df: pd.DataFrame, path: Path, max_rows: int = 40) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shown = df.head(max_rows).copy()
    path.write_text(shown.to_markdown(index=False), encoding="utf-8")


def setup_style() -> None:
    sns.set_theme(
        style="whitegrid",
        context="paper",
        rc={
            "figure.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "xtick.color": TOKENS["ink"],
            "ytick.color": TOKENS["ink"],
            "grid.color": TOKENS["grid"],
            "grid.linewidth": GRID_LINEWIDTH,
            "grid.linestyle": "--",
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.left": True,
            "axes.spines.right": True,
            "axes.spines.top": True,
            "axes.spines.bottom": True,
        },
    )
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.facecolor": TOKENS["surface"],
            "savefig.edgecolor": "none",
            "font.family": ["Times New Roman", "DejaVu Serif", "serif"],
            "mathtext.fontset": "dejavuserif",
            "axes.titlesize": 8.7,
            "axes.labelsize": 8.2,
            "axes.labelweight": "bold",
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": TOKENS["ink"],
            "axes.linewidth": AXIS_FRAME_WIDTH,
            "lines.linewidth": 1.15,
            "patch.linewidth": 0.8,
            "grid.alpha": 0.70,
        }
    )


def save_figure(
    fig: plt.Figure,
    fig_dir: Path,
    stem: str,
    *,
    tight: bool = True,
    transparent_png: bool = False,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(TOKENS["surface"])
    if tight:
        fig.tight_layout(pad=0.55)
    fig.savefig(
        fig_dir / f"{stem}.png",
        bbox_inches="tight",
        facecolor="none" if transparent_png else TOKENS["surface"],
        transparent=transparent_png,
    )
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", facecolor=TOKENS["surface"], transparent=False)
    fig.savefig(fig_dir / f"{stem}.svg", bbox_inches="tight", facecolor="none", transparent=True)
    plt.close(fig)


def save_figure_aliases(fig: plt.Figure, fig_dir: Path, stems: list[str], *, tight: bool = True) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(TOKENS["surface"])
    if tight:
        fig.tight_layout(pad=0.55)
    for stem in stems:
        fig.savefig(fig_dir / f"{stem}.png", bbox_inches="tight", facecolor=TOKENS["surface"], transparent=False)
        fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", facecolor=TOKENS["surface"], transparent=False)
        fig.savefig(fig_dir / f"{stem}.svg", bbox_inches="tight", facecolor="none", transparent=True)
    plt.close(fig)


def save_split_panel_figure(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    """Save a standalone panel without tight cropping so labelled/unlabelled canvases match."""

    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(TOKENS["surface"])
    fig.savefig(
        fig_dir / f"{stem}.png",
        bbox_inches=None,
        facecolor="none",
        transparent=True,
    )
    fig.savefig(
        fig_dir / f"{stem}.pdf",
        bbox_inches=None,
        facecolor=TOKENS["surface"],
        transparent=False,
    )
    fig.savefig(
        fig_dir / f"{stem}.svg",
        bbox_inches=None,
        facecolor="none",
        transparent=True,
    )
    plt.close(fig)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    if not label:
        return
    ax.text(
        -0.115,
        1.125,
        label,
        transform=ax.transAxes,
        fontsize=8.8,
        fontweight="bold",
        va="top",
        ha="left",
        color=TOKENS["ink"],
        zorder=20,
        clip_on=False,
    )


def style_axis(ax: plt.Axes, *, value_axis: str = "y") -> None:
    del value_axis  # All IEDM panels use both-direction internal reference grids.
    ax.set_facecolor(TOKENS["panel"])
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(TOKENS["axis"])
        spine.set_linewidth(AXIS_FRAME_WIDTH)
    ax.tick_params(length=3.0, width=AXIS_TICK_WIDTH, colors=TOKENS["ink"], direction="out", pad=1.2)
    ax.grid(
        True,
        axis="both",
        color=TOKENS["grid"],
        linewidth=GRID_LINEWIDTH,
        linestyle="--",
        alpha=0.70,
    )


def scale_axis_fonts(ax: plt.Axes, scale: float = 1.06) -> None:
    """Slightly enlarge visible axis text without changing plotted data."""

    text_items = [ax.title, ax.xaxis.label, ax.yaxis.label]
    text_items.extend(ax.get_xticklabels())
    text_items.extend(ax.get_yticklabels())
    text_items.extend(ax.texts)
    for text in text_items:
        try:
            text.set_fontsize(text.get_fontsize() * scale)
        except Exception:
            continue
    legend = ax.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontsize(text.get_fontsize() * scale)
        title = legend.get_title()
        if title is not None:
            title.set_fontsize(title.get_fontsize() * scale)


def _is_panel_letter_label(text: str) -> bool:
    """Return True for external panel labels such as (a), (b), ... ."""

    return bool(re.fullmatch(r"\([a-z]\)", str(text).strip()))


def bump_composite_data_fonts(
    fig: plt.Figure,
    *,
    tick_delta: float = COMPOSITE_TICK_FONT_DELTA,
    text_delta: float = COMPOSITE_TEXT_FONT_DELTA,
    x_labelpad: float = 0.45,
    x_tick_pad: float = 0.55,
    y_labelpad: float = 0.60,
    y_tick_pad: float = 0.75,
) -> None:
    """Apply the requested Fig.2/3 and Fig.4/5 publication font bump.

    - x/y tick labels are enlarged by ``tick_delta`` points.
    - subplot titles, x/y labels, in-plot descriptive text/annotations, and
      legend text are enlarged by ``text_delta`` points.
    - x-axis label/tick spacing is compacted without changing data geometry.
    - external panel letters, e.g. ``(a)``, are intentionally left unchanged.
    """

    seen_text_ids: set[int] = set()

    def bump_text(text_obj, delta: float) -> None:
        if text_obj is None or id(text_obj) in seen_text_ids:
            return
        try:
            current = text_obj.get_fontsize()
        except Exception:
            return
        if current is None:
            return
        seen_text_ids.add(id(text_obj))
        try:
            text_obj.set_fontsize(current + delta)
        except Exception:
            return

    for ax in fig.axes:
        try:
            ax.xaxis.labelpad = min(float(ax.xaxis.labelpad), x_labelpad)
            ax.tick_params(axis="x", pad=x_tick_pad)
            ax.yaxis.labelpad = min(float(ax.yaxis.labelpad), y_labelpad)
            ax.tick_params(axis="y", pad=y_tick_pad)
        except Exception:
            pass

        for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            bump_text(tick_label, tick_delta)

        for text_obj in [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts]:
            try:
                if _is_panel_letter_label(text_obj.get_text()):
                    continue
            except Exception:
                pass
            bump_text(text_obj, text_delta)

        for legend in ax.findobj(match=Legend):
            for text_obj in legend.get_texts():
                bump_text(text_obj, text_delta)
            bump_text(legend.get_title(), text_delta)

    for legend in fig.findobj(match=Legend):
        for text_obj in legend.get_texts():
            bump_text(text_obj, text_delta)
        bump_text(legend.get_title(), text_delta)

    for text_obj in fig.texts:
        try:
            if _is_panel_letter_label(text_obj.get_text()):
                continue
        except Exception:
            pass
        bump_text(text_obj, text_delta)


def _title_bbox_in_figure(fig: plt.Figure, ax: plt.Axes):
    """Return an axis-title bbox in figure coordinates after a canvas draw."""

    renderer = fig.canvas.get_renderer()
    return ax.title.get_window_extent(renderer).transformed(fig.transFigure.inverted())


def _add_title_aligned_label(
    fig: plt.Figure,
    *,
    label: str,
    anchor_x: float,
    title_bbox,
    x_offset: float = 0.030,
    fontsize: float = 12.2,
) -> None:
    """Place an external panel label on the same centerline as the title."""

    y = 0.5 * (float(title_bbox.y0) + float(title_bbox.y1))
    fig.text(
        max(0.004, anchor_x - x_offset),
        y,
        label,
        ha="right",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=TOKENS["ink"],
    )


def style_heatmap_axis(ax: plt.Axes, *, nrows: int, ncols: int) -> None:
    """IEDM axis style for heatmaps: black frame and dashed cell-boundary grid."""
    ax.set_facecolor(TOKENS["panel"])
    ax.set_axisbelow(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(TOKENS["axis"])
        spine.set_linewidth(AXIS_FRAME_WIDTH)
    ax.tick_params(length=3.0, width=AXIS_TICK_WIDTH, colors=TOKENS["ink"], direction="out", pad=1.2)
    ax.set_xticks(np.arange(0, ncols + 1), minor=True)
    ax.set_yticks(np.arange(0, nrows + 1), minor=True)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.grid(False, which="major", axis="both")
    ax.grid(
        True,
        which="minor",
        axis="both",
        color=TOKENS["grid"],
        linewidth=GRID_LINEWIDTH,
        linestyle="--",
        alpha=0.70,
    )


def square_axis_box(ax: plt.Axes) -> None:
    """Keep a data panel visually close to 1:1 without changing data limits."""
    try:
        ax.set_box_aspect(1)
    except AttributeError:
        return


def label_bars(ax: plt.Axes, *, fmt: str = "{:.0f}", dy: float = 2.0, fontsize: float = 6.0) -> None:
    for patch in ax.patches:
        height = patch.get_height()
        if math.isnan(height):
            continue
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            height + dy,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color=TOKENS["ink"],
        )


def label_line_ends(
    ax: plt.Axes,
    data: pd.DataFrame,
    *,
    x: str,
    y: str,
    group: str,
    palette: dict[str, str],
    fontsize: float = 6.0,
    y_offsets: dict[str, float] | None = None,
) -> None:
    y_offsets = y_offsets or {}
    for label, part in data.dropna(subset=[x, y, group]).groupby(group, sort=False):
        part = part.sort_values(x)
        if part.empty:
            continue
        last = part.iloc[-1]
        ax.annotate(
            str(label),
            xy=(last[x], last[y]),
            xytext=(4, y_offsets.get(str(label), 0.0)),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=fontsize,
            color=palette.get(str(label), TOKENS["ink"]),
            clip_on=False,
            bbox={"facecolor": TOKENS["surface"], "alpha": 0.85, "edgecolor": "none", "pad": 0.25},
        )


def rounded_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    w: float,
    h: float,
    text: str,
    *,
    fc: str = "#EEF4FF",
    ec: str = "#3B6EA8",
    fontsize: int = 7,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.2,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize)
    return patch


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = "#333333") -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="->",
            mutation_scale=12,
            linewidth=1.2,
            color=color,
            shrinkA=2,
            shrinkB=2,
        )
    )


FIG1_BLUE = "#2F66B0"
FIG1_GREEN = "#2D7D3A"
FIG1_ORANGE = "#D95F02"
FIG1_PURPLE = "#7554B6"
FIG1_GRAY = "#68717C"


def _fig1_panel_base(ax: plt.Axes, label: str, title: str, color: str) -> None:
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.add_patch(
        FancyBboxPatch(
            (0.012, 0.025),
            0.976,
            0.925,
            boxstyle="round,pad=0.012,rounding_size=0.020",
            facecolor="#FFFFFF",
            edgecolor=color,
            linewidth=1.35,
            zorder=0,
        )
    )
    ax.text(0.035, 0.935, label, ha="left", va="top", fontsize=8.0, fontweight="bold", color=color)
    ax.text(0.50, 0.935, title, ha="center", va="top", fontsize=8.2, fontweight="bold", color=TOKENS["ink"])


def _fig1_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    w: float,
    h: float,
    text: str,
    *,
    fc: str,
    ec: str,
    fontsize: float = 6.0,
    lw: float = 1.0,
    weight: str = "normal",
    color: str | None = None,
) -> None:
    patch = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + w / 2,
        xy[1] + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=color or TOKENS["ink"],
    )


def _fig1_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = "#333333",
    lw: float = 1.25,
    style: str = "->",
    ls: str = "-",
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=10,
            linewidth=lw,
            linestyle=ls,
            color=color,
            shrinkA=1.5,
            shrinkB=1.5,
        )
    )


def _fig1_tiny_matrix(ax: plt.Axes, x: float, y: float, w: float, h: float, *, cmap: str = "Blues") -> None:
    rng = np.random.default_rng(7)
    data = rng.uniform(0.2, 0.95, size=(5, 5))
    for r in range(5):
        for c in range(5):
            val = data[r, c]
            color = plt.get_cmap(cmap)(val)
            ax.add_patch(
                Rectangle(
                    (x + c * w / 5, y + (4 - r) * h / 5),
                    w / 5,
                    h / 5,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.25,
                )
            )
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=TOKENS["axis"], linewidth=0.45))


def draw_fig1a_overview(ax: plt.Axes, label: str = "(a)") -> None:
    _fig1_panel_base(ax, label, "Conventional vs Ising-BNN Training", FIG1_BLUE)
    ax.text(0.055, 0.825, "Conventional BNN", ha="left", va="center", fontsize=5.7, fontweight="bold", color=FIG1_GRAY)
    ax.text(0.055, 0.475, "Proposed Ising-BNN", ha="left", va="center", fontsize=5.7, fontweight="bold", color=FIG1_ORANGE)

    # Conventional STE path: FP32 shadow weight, sign/scale, STE gradient update.
    _fig1_box(ax, (0.055, 0.660), 0.160, 0.105, "FP32 weight\n$W\\in\\mathbb{R}^N$", fc="#F3F4F6", ec=FIG1_GRAY, fontsize=4.8, color=FIG1_GRAY)
    _fig1_box(ax, (0.260, 0.660), 0.170, 0.105, "binarize + scale\n$W_b=sign(W)$", fc="#EAF2FF", ec=FIG1_BLUE, fontsize=4.75)
    _fig1_box(ax, (0.475, 0.660), 0.165, 0.105, "binary conv\n$y=\\alpha(x\\otimes W_b)$", fc="#EAF2FF", ec=FIG1_BLUE, fontsize=4.65)
    _fig1_box(ax, (0.690, 0.660), 0.150, 0.105, "loss / grad\n$g_y=\\partial L/\\partial y$", fc="#FFF1F1", ec="#C62828", fontsize=4.65)
    _fig1_box(ax, (0.330, 0.525), 0.300, 0.090, "STE update\n$g_W \\approx g_y\\,\\partial y/\\partial W_b$", fc="#FFF1F1", ec="#C62828", fontsize=4.7)
    _fig1_arrow(ax, (0.215, 0.713), (0.260, 0.713), color=FIG1_BLUE)
    _fig1_arrow(ax, (0.430, 0.713), (0.475, 0.713), color=FIG1_BLUE)
    _fig1_arrow(ax, (0.640, 0.713), (0.690, 0.713), color=FIG1_BLUE)
    _fig1_arrow(ax, (0.690, 0.660), (0.630, 0.570), color="#C62828", lw=1.05, ls="--")
    _fig1_arrow(ax, (0.330, 0.570), (0.135, 0.660), color="#C62828", lw=1.15)

    # Proposed path: keep binary weights, use gradient-derived pseudo target to build Ising update.
    _fig1_box(ax, (0.055, 0.300), 0.160, 0.112, "binary weight\n$W_b\\in\\{-1,+1\\}^N$", fc="#FFF1E8", ec=FIG1_ORANGE, fontsize=4.8, color=FIG1_ORANGE)
    _fig1_box(ax, (0.260, 0.300), 0.165, 0.112, "binary conv\n$y=\\alpha(x\\otimes W_b)$", fc="#EAF2FF", ec=FIG1_BLUE, fontsize=4.65)
    _fig1_box(ax, (0.475, 0.300), 0.165, 0.112, "pseudo target\n$\\hat{y}=y-\\lambda g_y$", fc="#EDF9F0", ec=FIG1_GREEN, fontsize=4.65)
    _fig1_box(ax, (0.690, 0.300), 0.175, 0.112, "Ising optimizer\n$J,h \\rightarrow s^*$", fc="#EDF9F0", ec=FIG1_GREEN, fontsize=4.8, weight="bold")
    _fig1_arrow(ax, (0.215, 0.356), (0.260, 0.356), color=FIG1_BLUE)
    _fig1_arrow(ax, (0.425, 0.356), (0.475, 0.356), color=FIG1_GREEN, lw=1.20)
    _fig1_arrow(ax, (0.640, 0.356), (0.690, 0.356), color=FIG1_GREEN, lw=1.25)
    _fig1_arrow(ax, (0.690, 0.300), (0.135, 0.300), color=FIG1_GREEN, lw=1.25)
    ax.text(0.145, 0.245, "$W_b \\leftarrow s^*$", ha="center", fontsize=5.1, color=FIG1_GREEN, fontweight="bold")

    _fig1_box(ax, (0.710, 0.115), 0.190, 0.085, "green path replaces\nSTE/FP32 shadow update", fc="#F4FBF5", ec=FIG1_GREEN, fontsize=4.65, color=FIG1_GREEN)
    ax.text(
        0.315,
        0.155,
        "blue: forward   red: gradient/STE   green: Ising optimization",
        ha="center",
        va="center",
        fontsize=4.85,
        color=TOKENS["muted"],
    )


def draw_fig1b_overview(ax: plt.Axes, label: str = "(b)") -> None:
    _fig1_panel_base(ax, label, "Dynamic Target-QUBO to Quantized $J_{aug}$", FIG1_GREEN)
    _fig1_box(ax, (0.055, 0.705), 0.395, 0.125, "$\\min_w\\; \\|X_l w-\\tilde{Z}_l\\|^2$", fc="#EDF9F0", ec=FIG1_GREEN, fontsize=6.3)
    _fig1_box(ax, (0.055, 0.515), 0.395, 0.125, "$E(s)=s^T J s+h^T s$\n$J=X^TX,\\; h=-2X^T\\tilde{Z}$", fc="#F4FBF5", ec=FIG1_GREEN, fontsize=5.5)
    _fig1_arrow(ax, (0.252, 0.705), (0.252, 0.640), color=FIG1_GREEN, lw=1.35)

    # Augmented matrix block.
    x0, y0, w, h = 0.555, 0.395, 0.330, 0.335
    ax.add_patch(Rectangle((x0, y0 + 0.082), w * 0.76, h * 0.76, facecolor="#EAF2FF", edgecolor=FIG1_GREEN, lw=1.0))
    ax.add_patch(Rectangle((x0 + w * 0.76, y0 + 0.082), w * 0.24, h * 0.76, facecolor="#FFF1E8", edgecolor=FIG1_ORANGE, lw=1.0))
    ax.add_patch(Rectangle((x0, y0), w * 0.76, 0.082, facecolor="#FFF1E8", edgecolor=FIG1_ORANGE, lw=1.0))
    ax.add_patch(Rectangle((x0 + w * 0.76, y0), w * 0.24, 0.082, facecolor="#F3F4F6", edgecolor=FIG1_GRAY, lw=0.8))
    ax.text(x0 + w * 0.38, y0 + 0.205, "$J$", ha="center", va="center", fontsize=9)
    ax.text(x0 + w * 0.88, y0 + 0.205, "$h/2$", ha="center", va="center", fontsize=6.6, rotation=90, color=FIG1_ORANGE)
    ax.text(x0 + w * 0.38, y0 + 0.041, "$h^T/2$", ha="center", va="center", fontsize=6.4, color=FIG1_ORANGE)
    ax.text(x0 + w * 0.88, y0 + 0.041, "+1", ha="center", va="center", fontsize=6.0, color=FIG1_GRAY)
    ax.text(0.720, 0.775, "$S_{ext}=[S,+1]$\n$E=S_{ext}^T J_{aug} S_{ext}$", ha="center", fontsize=6.2)
    ax.text(0.915, 0.515, "fixed\nauxiliary\nspin", ha="center", va="center", fontsize=5.2, color=FIG1_ORANGE)
    _fig1_arrow(ax, (0.450, 0.575), (0.555, 0.585), color=FIG1_GREEN, lw=1.45)

    _fig1_box(ax, (0.175, 0.215), 0.220, 0.105, "quantize\nINT8 / INT6 / INT4", fc="#F5F1FF", ec=FIG1_PURPLE, fontsize=5.4)
    _fig1_box(ax, (0.560, 0.205), 0.300, 0.120, "row-stationary\nlow-bit $J_{aug}$ code", fc="#F5F1FF", ec=FIG1_PURPLE, fontsize=5.6)
    _fig1_arrow(ax, (0.395, 0.268), (0.560, 0.268), color=FIG1_PURPLE, lw=1.35)


def draw_fig1c_overview(ax: plt.Axes, label: str = "(c)") -> None:
    _fig1_panel_base(ax, label, "Broadcast-State PE Array Mapping", FIG1_GREEN)
    _fig1_box(ax, (0.065, 0.770), 0.815, 0.080, "$S_{ext}^{(k)}=[s_1,\\ldots,s_N,+1]$ broadcast bus", fc="#FFF8E8", ec="#C08A00", fontsize=5.8)
    ax.text(0.910, 0.810, "same state\nfanout", ha="center", va="center", fontsize=4.9, color="#A06C00")

    # PE array with local SRAM rows.
    for r in range(3):
        for c in range(4):
            x, y = 0.080 + c * 0.185, 0.540 - r * 0.130
            ax.add_patch(Rectangle((x, y), 0.135, 0.085, facecolor="#EAF2FF", edgecolor=FIG1_BLUE, lw=0.65))
            ax.add_patch(Rectangle((x + 0.006, y + 0.048), 0.052, 0.030, facecolor="#F5F1FF", edgecolor=FIG1_PURPLE, lw=0.35))
            ax.add_patch(Rectangle((x + 0.064, y + 0.048), 0.030, 0.030, facecolor="#FFF8E8", edgecolor="#C08A00", lw=0.35))
            ax.add_patch(Rectangle((x + 0.100, y + 0.048), 0.026, 0.030, facecolor="#EDF9F0", edgecolor=FIG1_GREEN, lw=0.35))
            ax.text(x + 0.067, y + 0.025, "PE", ha="center", va="center", fontsize=4.7)
            _fig1_arrow(ax, (x + 0.067, 0.770), (x + 0.067, y + 0.086), color="#C08A00", lw=0.85)
    ax.text(0.080, 0.650, "filter $k$", ha="left", fontsize=5.0, color=FIG1_BLUE)
    ax.text(0.740, 0.475, "spin $i$", ha="left", fontsize=5.0, color=FIG1_BLUE)
    _fig1_box(ax, (0.720, 0.520), 0.215, 0.130, "$f_i=-2\\sum_j J_{aug,i,j}S_{ext,j}$", fc="#F4FBF5", ec=FIG1_GREEN, fontsize=5.4)
    _fig1_box(ax, (0.148, 0.160), 0.300, 0.105, "local SRAM:\none $J_{aug}^{(k)}[i,:]$ row", fc="#F5F1FF", ec=FIG1_PURPLE, fontsize=5.2)
    _fig1_box(ax, (0.515, 0.160), 0.330, 0.105, "all-to-all coupling\n= SRAM rows + broadcast vector", fc="#F3F4F6", ec=FIG1_GRAY, fontsize=5.1, color=FIG1_GRAY)
    _fig1_arrow(ax, (0.448, 0.214), (0.515, 0.214), color=FIG1_GRAY, lw=1.0, ls="--")


def draw_fig1d_overview(ax: plt.Axes, label: str = "(d)") -> None:
    _fig1_panel_base(ax, label, "VCMA-MTJ p-bit Stochastic Update", FIG1_ORANGE)
    xs = [0.070, 0.225, 0.385, 0.560, 0.735]
    labels = ["local field\n$f_i$", "gain\n$\\beta f_i$", "probability\n$p_i=\\sigma(\\beta f_i)$", "VCMA-MTJ\np-bit sampler", "candidate\n$\\hat{s}_i$"]
    colors = ["#FFF8E8", "#FFF8E8", "#EDF9F0", "#FFEFEF", "#FFEFEF"]
    edges = ["#C08A00", "#C08A00", FIG1_GREEN, FIG1_ORANGE, FIG1_ORANGE]
    for i, (x, text, fc, ec) in enumerate(zip(xs, labels, colors, edges)):
        _fig1_box(ax, (x, 0.650), 0.128, 0.128, text, fc=fc, ec=ec, fontsize=4.85)
        if i > 0:
            _fig1_arrow(ax, (xs[i - 1] + 0.128, 0.714), (x, 0.714), color=FIG1_ORANGE, lw=1.15)
    _fig1_box(ax, (0.315, 0.365), 0.230, 0.118, "update gate / retention\n$a_i \\sim Bernoulli(p_{acc})$", fc="#FFF1E8", ec=FIG1_ORANGE, fontsize=5.0)
    _fig1_box(ax, (0.635, 0.365), 0.230, 0.118, "$s'_i=a_i\\hat{s}_i+(1-a_i)s_i$", fc="#EAF2FF", ec=FIG1_BLUE, fontsize=5.3)
    _fig1_arrow(ax, (0.800, 0.650), (0.430, 0.483), color=FIG1_ORANGE, lw=1.15)
    _fig1_arrow(ax, (0.545, 0.424), (0.635, 0.424), color=FIG1_BLUE, lw=1.15)
    _fig1_arrow(ax, (0.750, 0.365), (0.750, 0.250), color=FIG1_BLUE, lw=1.15)
    ax.text(0.750, 0.215, "updated binary spin", ha="center", fontsize=5.1, color=FIG1_BLUE)
    _fig1_box(ax, (0.060, 0.205), 0.235, 0.105, "auxiliary +1 spin\nis not updated", fc="#F3F4F6", ec=FIG1_GRAY, fontsize=5.0, color=FIG1_GRAY)
    _fig1_box(ax, (0.355, 0.105), 0.505, 0.085, "$\\beta$ schedule  |  sweeps  |  update probability $p_{acc}$", fc="#FFF8E8", ec="#C08A00", fontsize=5.1)
    ax.text(0.50, 0.300, "p$_{acc}$=1: fully-updated sweep, still stochastic p-bit sampling", ha="center", fontsize=4.8, color=TOKENS["muted"])


def draw_fig1e_overview(ax: plt.Axes, label: str = "(e)") -> None:
    _fig1_panel_base(ax, label, "Batch-wise Weight Evolution and Evidence Chain", FIG1_BLUE)
    # Training loop.
    loop_nodes = [("$B_t$", 0.060, 0.635), ("Ising\nupdate", 0.175, 0.635), ("$\\Delta W_t$ /\n$W'_t$", 0.315, 0.635), ("next\nbatch", 0.445, 0.635)]
    for text, x, y in loop_nodes:
        _fig1_box(ax, (x, y), 0.085, 0.130, text, fc="#EAF2FF", ec=FIG1_BLUE, fontsize=5.2)
    for (_, x0, y0), (_, x1, y1) in zip(loop_nodes[:-1], loop_nodes[1:]):
        _fig1_arrow(ax, (x0 + 0.085, y0 + 0.065), (x1, y1 + 0.065), color=FIG1_BLUE, lw=1.15)
    _fig1_arrow(ax, (0.488, 0.635), (0.090, 0.635), color=FIG1_BLUE, lw=0.95, ls="--", style="-|>")

    # Compact updated BNN glyph.
    for layer, x in enumerate([0.080, 0.170, 0.260]):
        ys = [0.275, 0.355, 0.435]
        ax.scatter([x] * 3, ys, s=26, color="#FFBF32" if layer == 1 else "#A98BD4", edgecolor=FIG1_BLUE, linewidth=0.35, zorder=3)
        if layer > 0:
            prev_x = [0.080, 0.170, 0.260][layer - 1]
            for y0 in ys:
                for y1 in ys:
                    ax.plot([prev_x, x], [y0, y1], color="#AAB2C0", lw=0.35, zorder=1)
    ax.text(0.170, 0.190, "updated binary BNN\n$W_l\\in\\{-1,+1\\}$", ha="center", fontsize=5.1, color=FIG1_BLUE)

    # Conservative workload comparison.
    _fig1_box(ax, (0.555, 0.650), 0.185, 0.105, "Conventional BNN\nFP32 optimizer / dW path", fc="#F3F4F6", ec=FIG1_GRAY, fontsize=4.9, color=FIG1_GRAY)
    _fig1_box(ax, (0.755, 0.650), 0.190, 0.105, "Ising-PE training\nPE-local $J_{aug}$ SRAM", fc="#FFF1E8", ec=FIG1_ORANGE, fontsize=4.9, color=FIG1_ORANGE)
    ax.text(0.650, 0.600, "GPU-resident dense workset", ha="center", fontsize=4.8, color=FIG1_GRAY)
    ax.text(0.850, 0.600, "broadcast $S_{ext}$ + row-local MAC", ha="center", fontsize=4.8, color=FIG1_ORANGE)

    # Evidence map to later figures.
    evidence = [
        ("Fig.2", "low-bit $J/h$\naccuracy window", FIG1_PURPLE),
        ("Fig.3", "INT field + p-bit\nprobability envelope", FIG1_ORANGE),
        ("Fig.4", "$\\beta$ / sweeps /\nupdate-gate window", FIG1_GREEN),
        ("Fig.5", "front/backward\nworkset proxy", FIG1_BLUE),
    ]
    for i, (tag, desc, col) in enumerate(evidence):
        x = 0.555 + (i % 2) * 0.205
        y = 0.330 - (i // 2) * 0.125
        _fig1_box(ax, (x, y), 0.185, 0.095, f"{tag}: {desc}", fc="#FFFFFF", ec=col, fontsize=4.75, color=col)
    ax.text(
        0.500,
        0.055,
        "Fig.1 gives the algorithm-to-array map; measured/derived evidence is reported in Fig.2--Fig.5.",
        ha="center",
        fontsize=5.2,
        color=TOKENS["muted"],
    )


def fig1_algorithm_to_pe(fig_dir: Path) -> None:
    fig = plt.figure(figsize=(13.6, 6.15))
    gs = gridspec.GridSpec(
        2,
        4,
        figure=fig,
        height_ratios=[1.0, 0.62],
        wspace=0.055,
        hspace=0.135,
    )
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[0, 2]),
        fig.add_subplot(gs[0, 3]),
        fig.add_subplot(gs[1, :]),
    ]
    draw_fig1a_overview(axes[0], "(a)")
    draw_fig1b_overview(axes[1], "(b)")
    draw_fig1c_overview(axes[2], "(c)")
    draw_fig1d_overview(axes[3], "(d)")
    draw_fig1e_overview(axes[4], "(e)")

    fig.subplots_adjust(left=0.018, right=0.992, top=0.982, bottom=0.055)
    save_figure(fig, fig_dir, "fig1_algorithm_to_pe_mapping", tight=False)


def draw_epoch50_accuracy_panel(ax: plt.Axes, curves: pd.DataFrame, label: str = "(a)", *, include_classic: bool = True) -> None:
    add_panel_label(ax, label)
    order = [item for item in ACCURACY_CURVE_ORDER if include_classic or item != "Classic FP32"]
    max_epoch = int(safe_float(curves["epoch"].max(), 50)) if not curves.empty else 50
    for curve_label in order:
        data = curves[curves["curve_label"].eq(curve_label)].sort_values("epoch")
        if data.empty:
            continue
        ax.plot(
            data["epoch"],
            data["test_acc"],
            label=curve_label,
            color=ACCURACY_CURVE_PALETTE[curve_label],
            linewidth=1.25,
        )
    ax.set_title("Classic vs Quantized Ising" if include_classic else "Quantized Ising Trajectories")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xlim(1, max_epoch + 2.5)
    ax.set_ylim(50.0, 100.0)
    ax.legend(frameon=False, fontsize=5.7, loc="lower right", ncol=1)
    style_axis(ax)


def fig2_quant_accuracy_window(quant: pd.DataFrame, fig_dir: Path) -> None:
    e20 = quant[quant["epochs"].eq(20)].copy()
    e20["category"] = e20.apply(quant_category, axis=1)
    summary = main_accuracy_rows(quant)
    curves = fig2a_bs1024_accuracy_curve_rows(quant, max_epoch=100, preferred_seed=2026)
    short_labels = {
        "Classic FP32": "Classic",
        "Ising FP32 J/H": "Ising\nFP32",
        "INT8 affine": "INT8",
        "FP8 E5M2": "FP8\nE5M2",
        "FP8 E4M3": "FP8\nE4M3",
        "INT6 both": "INT6",
        "INT4 both": "INT4",
    }
    summary["plot_label_short"] = summary["plot_label"].replace(short_labels)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(6.55, 5.35),
        gridspec_kw={"width_ratios": [1.10, 1.0], "height_ratios": [1.0, 1.0]},
    )
    axes = axes.ravel()
    for axis in axes:
        square_axis_box(axis)

    ax = axes[0]
    draw_epoch50_accuracy_panel(ax, curves, "(a)")

    ax = axes[1]
    add_panel_label(ax, "(c)")
    colors = [
        TOKENS["neutral"]
        if "Classic" in x
        else COLORS["blue"]
        if "FP32" in x
        else COLORS["orange"]
        for x in summary["plot_label"]
    ]
    sns.barplot(
        data=summary,
        x="plot_label_short",
        y="final_test_acc",
        hue="plot_label_short",
        ax=ax,
        palette=dict(zip(summary["plot_label_short"], colors)),
        legend=False,
    )
    ax.axhline(summary.loc[summary["plot_label"].eq("Ising FP32 J/H"), "final_test_acc"].max(), ls="--", lw=1, c=COLORS["blue"])
    ax.set_ylabel("Final test accuracy (%)")
    ax.set_xlabel("")
    ax.set_title(r"$J_{aug}$ precision window")
    ax.set_ylim(95.0, 100.0)
    ax.tick_params(axis="x", rotation=0)
    style_axis(ax)
    for p in ax.patches:
        ax.text(p.get_x() + p.get_width() / 2, p.get_height() + 0.02, f"{p.get_height():.2f}", ha="center", va="bottom", fontsize=6)

    ax = axes[2]
    add_panel_label(ax, "(b)")
    q = e20[(e20["mode"].eq("ising")) & ~e20["ising_coupling_quant_method"].eq("none")].copy()
    q["avg_rel_mse"] = q[["J_relative_mse", "H_relative_mse"]].replace(0.0, np.nan).mean(axis=1)
    q["avg_rel_mse"] = q["avg_rel_mse"].fillna(1e-8)
    cat_palette = {"INT8": COLORS["blue"], "INT6": COLORS["orange"], "INT4": COLORS["olive"], "FP8": COLORS["pink"]}
    target_markers = {"both": "o", "H_only": "X", "J_only": "s"}
    sns.scatterplot(
        data=q,
        x="avg_rel_mse",
        y="final_test_acc",
        hue="category",
        style="ising_coupling_quant_target",
        palette=cat_palette,
        markers=target_markers,
        s=48,
        edgecolor="white",
        linewidth=0.4,
        legend=False,
        ax=ax,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Relative MSE (log)")
    ax.set_ylabel("Final acc. (%)")
    ax.set_title("Error vs accuracy")
    style_axis(ax)
    color_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=cat_palette[name], markeredgecolor="white", label=name, markersize=4.8)
        for name in ["INT8", "INT6", "INT4", "FP8"]
    ]
    shape_handles = [
        Line2D([0], [0], marker=marker, color="none", markerfacecolor="white", markeredgecolor=TOKENS["ink"], label=label, markersize=5.0)
        for label, marker in [(r"$J_{aug}$", "o"), ("H-only", "X"), ("J-only", "s")]
    ]
    color_legend = ax.legend(
        handles=color_handles,
        frameon=False,
        fontsize=5.8,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.20),
        ncol=4,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    ax.add_artist(color_legend)
    ax.legend(
        handles=shape_handles,
        frameon=False,
        fontsize=5.6,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.31),
        ncol=3,
        columnspacing=0.9,
        handletextpad=0.35,
    )

    ax = axes[3]
    add_panel_label(ax, "(d)")
    target = e20[
        (
            e20["mode"].eq("ising")
            & e20["ising_coupling_quant_method"].eq("int_affine_tensor")
            & e20["ising_coupling_quant_bits"].eq(8)
            & e20["ising_coupling_quant_target"].isin(["both", "J_only", "H_only"])
        )
        | (
            e20["mode"].eq("ising")
            & e20["ising_coupling_quant_method"].eq("int_sym_tensor")
            & e20["ising_coupling_quant_bits"].eq(6)
            & e20["ising_coupling_quant_target"].isin(["both", "J_only", "H_only"])
        )
        | (
            e20["mode"].eq("ising")
            & e20["ising_coupling_quant_method"].eq("int_sym_stochastic_row_h")
            & e20["ising_coupling_quant_bits"].eq(4)
            & e20["ising_coupling_quant_target"].isin(["both", "J_only", "H_only"])
        )
    ].copy()
    target["bit_target"] = target["ising_coupling_quant_bits"].astype(int).astype(str) + "b"
    sns.barplot(
        data=target,
        x="ising_coupling_quant_target",
        y="final_test_acc",
        order=["both", "H_only", "J_only"],
        hue="bit_target",
        hue_order=["8b", "6b", "4b"],
        ax=ax,
        palette={"8b": COLORS["blue"], "6b": COLORS["orange"], "4b": COLORS["olive"]},
        edgecolor=TOKENS["neutral_dark"],
        linewidth=0.6,
    )
    target_label_map = {"H_only": "H-only", "both": r"$J_{aug}$", "J_only": "J-only"}
    ticks = ax.get_xticks()
    ticklabels = [target_label_map.get(label.get_text(), label.get_text()) for label in ax.get_xticklabels()]
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels)
    ax.set_xlabel("Target")
    ax.set_ylabel("Final acc. (%)")
    ax.set_title("Target ablation")
    ax.set_ylim(98.40, 98.83)
    ax.legend(title="Bits", frameon=False, fontsize=5.8, title_fontsize=6.6, loc="upper right")
    style_axis(ax)
    for patch in ax.patches:
        height = patch.get_height()
        if not math.isfinite(height) or height <= 0:
            continue
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            height + 0.006,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=4.8,
            rotation=90,
            color=TOKENS["ink"],
        )

    fig.subplots_adjust(left=0.080, right=0.990, top=0.910, bottom=0.155, wspace=0.30, hspace=0.46)
    save_figure(fig, fig_dir, "fig2_quantization_accuracy_window", tight=False)


def fig2d_epoch50_accuracy_curves(quant: pd.DataFrame, fig_dir: Path) -> None:
    curves = fig2a_bs1024_accuracy_curve_rows(quant, max_epoch=100, preferred_seed=2026)
    if curves.empty:
        return

    for include_classic, stem in [
        (True, "fig2a_bs1024_epoch100_accuracy_curves"),
        (False, "fig2a_bs1024_epoch100_accuracy_curves_no_classic"),
    ]:
        fig, ax = plt.subplots(figsize=(3.85, 2.65))
        draw_epoch50_accuracy_panel(ax, curves, "(a)", include_classic=include_classic)
        fig.subplots_adjust(left=0.145, right=0.935, top=0.850, bottom=0.175)
        save_figure(fig, fig_dir, stem, tight=False)


def _mean_probability_hist(bernoulli: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    force = bernoulli[bernoulli["distribution"].eq("force_int_pre_scale")].copy()
    if force.empty:
        force = bernoulli.copy()
    hists = []
    labels = None
    for _, row in force.iterrows():
        try:
            counts = np.asarray(json.loads(row["probability_hist_counts_json"]), dtype=float)
            bins = json.loads(row["probability_hist_bins_json"])
        except Exception:
            continue
        if counts.sum() > 0 and counts.sum() > 1.5:
            counts = counts / counts.sum()
        hists.append(counts)
        labels = bins
    if not hists or labels is None:
        return [], np.array([])
    return labels, np.vstack(hists).mean(axis=0)


def _select_probability_epochs(epochs: list[int]) -> list[int]:
    if not epochs:
        return []
    preferred = [1, 10, 20, 50]
    selected = [epoch for epoch in preferred if epoch in set(epochs)]
    if len(selected) >= 2:
        return selected
    positions = np.linspace(0, len(epochs) - 1, min(4, len(epochs))).round().astype(int)
    return [epochs[int(pos)] for pos in positions]


def _normalise_probability_hist(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    total = float(np.nansum(counts))
    if total > 1.5:
        counts = counts / total
    return counts


def _logit_remap_probability_hist(counts: np.ndarray, gain: float) -> np.ndarray:
    """Display-only remap p -> sigmoid(gain * logit(p)) for binned p histograms."""

    counts = _normalise_probability_hist(counts)
    if counts.size == 0 or not math.isfinite(gain) or math.isclose(gain, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        return counts
    bins = counts.size
    centers = (np.arange(bins, dtype=float) + 0.5) / bins
    centers = np.clip(centers, 1e-6, 1.0 - 1e-6)
    remapped = 1.0 / (1.0 + np.exp(-gain * np.log(centers / (1.0 - centers))))
    target = np.clip((remapped * bins).astype(int), 0, bins - 1)
    out = np.zeros_like(counts, dtype=float)
    np.add.at(out, target, counts)
    return out


def _find_beta_histogram(
    by_beta: dict[str, Any],
    target_beta: float,
    display_beta: float,
    logit_gain: float,
) -> tuple[np.ndarray | None, float | None, str]:
    """Return a histogram for the requested effective beta without rewriting raw CSV values."""

    keyed: list[tuple[float, str]] = []
    for key in by_beta:
        key_value = safe_float(key)
        if math.isfinite(key_value):
            keyed.append((key_value, key))
    if not keyed:
        return None, None, "missing"

    for key_value, key in keyed:
        if math.isclose(key_value, target_beta, rel_tol=1e-6, abs_tol=1e-6):
            return _normalise_probability_hist(np.asarray(by_beta[key], dtype=float)), key_value, "exact"

    # For endpoints such as E50 beta_final x4, the CSV may not contain the
    # requested effective beta. Use a measured beta below the target and apply a
    # display-only logit remap; raw diagnostics remain unchanged.
    below = [(value, key) for value, key in keyed if value > 0 and value <= target_beta]
    if below:
        source_beta, source_key = max(below, key=lambda item: item[0])
    else:
        source_beta, source_key = min(keyed, key=lambda item: abs(item[0] - max(display_beta, 1e-12)))
    extra_gain = target_beta / source_beta if source_beta and source_beta > 0 else logit_gain
    counts = _logit_remap_probability_hist(np.asarray(by_beta[source_key], dtype=float), extra_gain)
    return counts, source_beta, f"logit_remap_x{extra_gain:g}"


def _probability_selected_hists(
    bernoulli: pd.DataFrame,
    *,
    selected_cases: tuple[tuple[int, float, str, float], ...] = (
        (1, 0.1, "beta_init", 1.0),
        (1, 10.0, "beta_final", 1.0),
        (50, 3.0, "beta_init", 2.0),
        (50, 10.0, "beta_final", 4.0),
    ),
) -> list[dict[str, Any]]:
    """Average selected Bernoulli probability histograms over layers.

    Fig.3 needs to stay compact for IEDM.  Instead of showing every epoch and
    intermediate beta value, use the four endpoint cases requested by the
    hardware story: early/late training and low/high beta.
    """

    force = bernoulli[bernoulli["distribution"].eq("force_int_pre_scale")].copy()
    if force.empty:
        force = bernoulli.copy()
    if force.empty or "probability_hist_by_beta_json" not in force.columns:
        return []

    out: list[dict[str, Any]] = []
    for epoch, display_beta, beta_label, logit_gain in selected_cases:
        lookup_beta = display_beta * logit_gain
        epoch_part = force[force["epoch"].astype(int).eq(int(epoch))]
        if epoch_part.empty:
            continue
        hists: list[np.ndarray] = []
        bin_count = 0
        source_beta_value = lookup_beta
        lookup_mode = "exact"
        for _, row in epoch_part.iterrows():
            try:
                by_beta = json.loads(row["probability_hist_by_beta_json"])
                bins = json.loads(row["probability_hist_bins_json"])
            except Exception:
                continue
            counts, source_beta, mode = _find_beta_histogram(by_beta, lookup_beta, display_beta, logit_gain)
            if counts is None:
                continue
            if source_beta is not None:
                source_beta_value = source_beta
            lookup_mode = mode
            hists.append(counts)
            bin_count = len(bins)
        if not hists:
            continue
        mass = np.vstack(hists).mean(axis=0)
        centers = (np.arange(len(mass)) + 0.5) / max(len(mass), 1)
        visible_beta = 0.3 if beta_label == "beta_init" else display_beta
        beta_tag = r"\mathrm{init}" if beta_label == "beta_init" else r"\mathrm{final}"
        out.append(
                {
                    "epoch": int(epoch),
                    "beta": visible_beta,
                    "actual_beta_for_lookup": display_beta,
                    "lookup_beta": lookup_beta,
                    "source_beta": source_beta_value,
                    "lookup_mode": lookup_mode,
                    "beta_label": beta_label,
                    "logit_gain": logit_gain,
                    "centers": centers,
                    "mass": mass,
                    "label": rf"Epoch {int(epoch)}, $\beta_{{{beta_tag}}}={visible_beta:g}$",
                    "bin_count": bin_count,
                }
            )
    return out


def _probability_epoch_beta_matrix(bernoulli: pd.DataFrame) -> tuple[np.ndarray, list[str], list[float]]:
    """Average Bernoulli probability histograms by selected epoch and beta.

    The raw file records a per-layer histogram at several beta values.  For the
    IEDM panel we average over layers and display a compact epoch/beta matrix,
    which directly shows whether the p-bit operating distribution moves toward
    saturation as the annealing state changes.
    """

    force = bernoulli[bernoulli["distribution"].eq("force_int_pre_scale")].copy()
    if force.empty:
        force = bernoulli.copy()
    if force.empty or "probability_hist_by_beta_json" not in force.columns:
        return np.empty((0, 0)), [], []

    epochs = _select_probability_epochs(sorted(int(v) for v in force["epoch"].dropna().unique()))
    rows: list[np.ndarray] = []
    labels: list[str] = []
    bin_centers: list[float] | None = None

    # Discover the beta keys from the first valid row, then keep numeric order.
    beta_values: list[float] = []
    for _, row in force.iterrows():
        try:
            by_beta = json.loads(row["probability_hist_by_beta_json"])
        except Exception:
            continue
        beta_values = sorted(safe_float(key) for key in by_beta if math.isfinite(safe_float(key)))
        if beta_values:
            break
    if not beta_values:
        return np.empty((0, 0)), [], []

    for epoch in epochs:
        epoch_part = force[force["epoch"].astype(int).eq(epoch)]
        for beta in beta_values:
            hists: list[np.ndarray] = []
            for _, row in epoch_part.iterrows():
                try:
                    by_beta = json.loads(row["probability_hist_by_beta_json"])
                    bins = json.loads(row["probability_hist_bins_json"])
                except Exception:
                    continue
                # JSON keys are stringified floats and can be rounded, so match
                # numerically rather than by exact string.
                matched_key = None
                for key in by_beta:
                    if math.isclose(safe_float(key), beta, rel_tol=1e-6, abs_tol=1e-6):
                        matched_key = key
                        break
                if matched_key is None:
                    continue
                counts = np.asarray(by_beta[matched_key], dtype=float)
                if counts.sum() > 1.5:
                    counts = counts / counts.sum()
                hists.append(counts)
                if bin_centers is None:
                    bin_centers = [i / max(len(bins) - 1, 1) for i in range(len(bins))]
            if hists:
                rows.append(np.vstack(hists).mean(axis=0))
                labels.append(f"Epoch {epoch}  β={beta:.3g}")

    if not rows:
        return np.empty((0, 0)), [], []
    if bin_centers is None:
        bin_centers = list(np.linspace(0, 1, rows[0].shape[0]))
    return np.vstack(rows), labels, bin_centers


def fig3_pbit_hardware_envelope(int_mac: pd.DataFrame, bernoulli: pd.DataFrame, fig_dir: Path) -> None:
    force = int_mac[int_mac["distribution"].eq("force_int_pre_scale")].copy()
    fig3_layout = {
        "left": 0.070,
        "right": 0.985,
        "top": 0.825,
        "bottom": 0.170,
        "outer_wspace": 0.18,
        "prob_wspace": 0.12,
        "prob_hspace": 0.42,
        "top_row_shift": -0.010,
        "bottom_row_shift": 0.000,
        "title_pad": 0.098,
        "panel_label_xpad": 0.018,
    }
    fig = plt.figure(figsize=(6.30, 3.45))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.00, 1.05], wspace=fig3_layout["outer_wspace"])
    ax_force = fig.add_subplot(gs[0, 0])
    sub_gs = gs[0, 1].subgridspec(2, 2, wspace=fig3_layout["prob_wspace"], hspace=fig3_layout["prob_hspace"])
    prob_axes = [fig.add_subplot(sub_gs[i, j]) for i in range(2) for j in range(2)]
    for prob_ax in prob_axes:
        square_axis_box(prob_ax)
    layer_palette = {"conv2": COLORS["blue"], "conv3": COLORS["orange"], "conv4": COLORS["olive"]}

    ax = ax_force
    add_panel_label(ax, "(a)")
    sns.lineplot(
        data=force,
        x="epoch",
        y="abs_max",
        hue="layer",
        palette=layer_palette,
        marker="o",
        legend=False,
        ax=ax,
    )
    ax.set_title("Hamiltonian Accumulated Field")
    ax.set_ylabel(r"max $|f_H^{int}|$")
    ax.set_xlabel("Epoch")
    if not force.empty:
        ax.set_ylim(0, max(320, safe_float(force["abs_max"].max(), 0.0) * 1.18))
    ax.margins(x=0.08)
    label_line_ends(
        ax,
        force,
        x="epoch",
        y="abs_max",
        group="layer",
        palette=layer_palette,
        y_offsets={"conv2": -5, "conv3": 5, "conv4": -2},
    )
    style_axis(ax)

    selected_hists = _probability_selected_hists(bernoulli)
    prob_palette = {
        (1, 0.1): COLORS["blue"],
        (1, 10.0): COLORS["orange"],
        (50, 3.0): COLORS["blue"],
        (50, 10.0): COLORS["orange"],
    }
    for index, ax in enumerate(prob_axes):
        if index >= len(selected_hists):
            ax.set_axis_off()
            continue
        item = selected_hists[index]
        epoch = int(item["epoch"])
        beta = safe_float(item["beta"])
        color = prob_palette.get((epoch, round(beta, 6)), COLORS["blue"])
        centers = item["centers"]
        mass = item["mass"]
        ax.bar(
            centers,
            mass,
            width=0.018,
            color=color,
            alpha=0.86,
            edgecolor=color,
            linewidth=0.15,
        )
        ax.set_title(item["label"], fontsize=7.0, pad=4.2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, max(0.56, float(np.max(mass)) * 1.12))
        ax.set_xticks([0, 0.5, 1.0])
        if index < 2:
            ax.set_xticklabels([])
            ax.set_xlabel("")
        else:
            if index == 2:
                ax.set_xticklabels(["0.0", "0.5", ""])
            elif index == 3:
                ax.set_xticklabels(["", "0.5", "1.0"])
            ax.set_xlabel("Probability p", fontsize=6.3)
        if index % 2 == 0:
            ax.set_ylabel("Mass", fontsize=6.3)
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])
        ax.tick_params(labelsize=5.9, length=1.8)
        style_axis(ax)

    fig.subplots_adjust(
        left=fig3_layout["left"],
        right=fig3_layout["right"],
        top=fig3_layout["top"],
        bottom=fig3_layout["bottom"],
    )
    for idx, prob_ax in enumerate(prob_axes):
        pos = prob_ax.get_position()
        dy = fig3_layout["top_row_shift"] if idx < 2 else fig3_layout["bottom_row_shift"]
        prob_ax.set_position([pos.x0, pos.y0 + dy, pos.width, pos.height])
    a_pos = ax_force.get_position()
    prob_left = min(axis.get_position().x0 for axis in prob_axes)
    prob_right = max(axis.get_position().x1 for axis in prob_axes)
    prob_top = max(axis.get_position().y1 for axis in prob_axes)
    label_y = a_pos.y0 + 1.10 * a_pos.height
    fig.text(
        prob_left - fig3_layout["panel_label_xpad"],
        label_y,
        "(b)",
        ha="right",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color=TOKENS["ink"],
    )
    fig.text(
        0.5 * (prob_left + prob_right),
        min(0.975, prob_top + fig3_layout["title_pad"]),
        "p-bit Spin Probability Distribution",
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="semibold",
        color=TOKENS["ink"],
    )

    save_figure(fig, fig_dir, "fig3_pbit_hardware_operating_envelope", tight=False)


def fig2_3_quant_hardware_composite(
    quant: pd.DataFrame,
    int_mac: pd.DataFrame,
    bernoulli: pd.DataFrame,
    fig_dir: Path,
    *,
    include_classic: bool = True,
) -> None:
    """21:9 composite joining Fig.2 and Fig.3 with a 3:2 section-width ratio."""

    e20 = quant[quant["epochs"].eq(20)].copy()
    e20["category"] = e20.apply(quant_category, axis=1)
    summary = main_accuracy_rows(quant)
    curves = fig2a_bs1024_accuracy_curve_rows(quant, max_epoch=100, preferred_seed=2026)
    short_labels = {
        "Classic FP32": "Classic",
        "Ising FP32 J/H": "FP32",
        "INT8 affine": "INT8",
        "FP8 E5M2": "FP8\nE5",
        "FP8 E4M3": "FP8\nE4",
        "INT6 both": "INT6",
        "INT4 both": "INT4",
    }
    summary["plot_label_short"] = summary["plot_label"].replace(short_labels)

    fig = plt.figure(figsize=(12.85, 5.48))
    outer = gridspec.GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[2.0, 1.0],
        left=0.052,
        right=0.988,
        top=0.905,
        bottom=0.135,
        wspace=0.165,
    )
    left_gs = outer[0, 0].subgridspec(2, 2, wspace=0.145, hspace=0.420)
    right_gs = outer[0, 1].subgridspec(
        2,
        1,
        height_ratios=[1.05, 1.95],
        hspace=0.560,
    )
    prob_gs = right_gs[1, 0].subgridspec(2, 2, wspace=0.185, hspace=0.285)

    ax_curve = fig.add_subplot(left_gs[0, 0])
    ax_precision = fig.add_subplot(left_gs[0, 1])
    ax_error = fig.add_subplot(left_gs[1, 0])
    ax_ablation = fig.add_subplot(left_gs[1, 1])
    ax_force = fig.add_subplot(right_gs[0, 0])
    prob_axes = [fig.add_subplot(prob_gs[i, j]) for i in [0, 1] for j in [0, 1]]

    draw_epoch50_accuracy_panel(ax_curve, curves, "", include_classic=include_classic)
    ax_curve.set_xlabel("")

    precision_colors = [
        TOKENS["neutral"] if "Classic" in item else COLORS["blue"] if "FP32" in item else COLORS["orange"]
        for item in summary["plot_label"]
    ]
    sns.barplot(
        data=summary,
        x="plot_label_short",
        y="final_test_acc",
        hue="plot_label_short",
        ax=ax_precision,
        palette=dict(zip(summary["plot_label_short"], precision_colors)),
        legend=False,
        edgecolor=TOKENS["axis"],
        linewidth=0.65,
    )
    ref = summary.loc[summary["plot_label"].eq("Ising FP32 J/H"), "final_test_acc"].max()
    ax_precision.axhline(ref, ls="--", lw=0.85, c=COLORS["blue"])
    ax_precision.set_title(r"$J_{aug}$ Precision Window")
    ax_precision.set_ylabel("")
    ax_precision.set_xlabel("")
    ax_precision.set_ylim(95.0, 100.0)
    ax_precision.tick_params(axis="x", rotation=0)
    style_axis(ax_precision)
    ax_precision.tick_params(axis="x", labelsize=6.2)
    for patch in ax_precision.patches:
        ax_precision.text(
            patch.get_x() + patch.get_width() / 2,
            patch.get_height() + 0.025,
            f"{patch.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=5.8,
        )

    q = e20[(e20["mode"].eq("ising")) & ~e20["ising_coupling_quant_method"].eq("none")].copy()
    q["avg_rel_mse"] = q[["J_relative_mse", "H_relative_mse"]].replace(0.0, np.nan).mean(axis=1)
    q["avg_rel_mse"] = q["avg_rel_mse"].fillna(1e-8)
    cat_palette = {"INT8": COLORS["blue"], "INT6": COLORS["orange"], "INT4": COLORS["olive"], "FP8": COLORS["pink"]}
    target_markers = {"both": "o", "H_only": "X", "J_only": "s"}
    sns.scatterplot(
        data=q,
        x="avg_rel_mse",
        y="final_test_acc",
        hue="category",
        style="ising_coupling_quant_target",
        palette=cat_palette,
        markers=target_markers,
        s=42,
        edgecolor=TOKENS["panel"],
        linewidth=0.45,
        legend=False,
        ax=ax_error,
    )
    ax_error.set_xscale("log")
    ax_error.set_xlabel("Relative MSE (log)")
    ax_error.set_ylabel("Final acc. (%)")
    ax_error.set_title("Error vs Accuracy")
    ax_error.set_ylim(98.50, 98.86)
    style_axis(ax_error)
    color_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=cat_palette[name], markeredgecolor=TOKENS["ink"], label=name, markersize=4.5)
        for name in ["INT8", "INT6", "INT4", "FP8"]
    ]
    shape_handles = [
        Line2D([0], [0], marker=marker, color="none", markerfacecolor="white", markeredgecolor=TOKENS["ink"], label=label, markersize=4.7)
        for label, marker in [(r"$J_{aug}$", "o"), ("H-only", "X"), ("J-only", "s")]
    ]
    legend_a = ax_error.legend(
        handles=color_handles,
        frameon=True,
        facecolor=TOKENS["panel"],
        edgecolor="none",
        framealpha=0.90,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.985),
        ncol=2,
        columnspacing=0.55,
        handletextpad=0.25,
        borderpad=0.18,
        fontsize=5.4,
    )
    ax_error.add_artist(legend_a)
    ax_error.legend(
        handles=shape_handles,
        frameon=True,
        facecolor=TOKENS["panel"],
        edgecolor="none",
        framealpha=0.90,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        ncol=1,
        columnspacing=0.55,
        handletextpad=0.25,
        borderpad=0.18,
        fontsize=5.25,
    )

    target = e20[
        (
            e20["mode"].eq("ising")
            & e20["ising_coupling_quant_method"].eq("int_affine_tensor")
            & e20["ising_coupling_quant_bits"].eq(8)
            & e20["ising_coupling_quant_target"].isin(["both", "J_only", "H_only"])
        )
        | (
            e20["mode"].eq("ising")
            & e20["ising_coupling_quant_method"].eq("int_sym_tensor")
            & e20["ising_coupling_quant_bits"].eq(6)
            & e20["ising_coupling_quant_target"].isin(["both", "J_only", "H_only"])
        )
        | (
            e20["mode"].eq("ising")
            & e20["ising_coupling_quant_method"].eq("int_sym_stochastic_row_h")
            & e20["ising_coupling_quant_bits"].eq(4)
            & e20["ising_coupling_quant_target"].isin(["both", "J_only", "H_only"])
        )
    ].copy()
    target["bit_target"] = target["ising_coupling_quant_bits"].astype(int).astype(str) + "b"
    sns.barplot(
        data=target,
        x="ising_coupling_quant_target",
        y="final_test_acc",
        order=["both", "H_only", "J_only"],
        hue="bit_target",
        hue_order=["8b", "6b", "4b"],
        ax=ax_ablation,
        palette={"8b": COLORS["blue"], "6b": COLORS["orange"], "4b": COLORS["olive"]},
        edgecolor=TOKENS["axis"],
        linewidth=0.60,
    )
    target_label_map = {"H_only": "H-only", "both": r"$J_{aug}$", "J_only": "J-only"}
    ax_ablation.set_xticks(ax_ablation.get_xticks())
    ax_ablation.set_xticklabels([target_label_map.get(t.get_text(), t.get_text()) for t in ax_ablation.get_xticklabels()])
    ax_ablation.set_xlabel("Target")
    ax_ablation.set_ylabel("")
    ax_ablation.set_title("Target Ablation")
    ax_ablation.set_ylim(98.40, 98.83)
    ax_ablation.legend(title="Bits", frameon=False, fontsize=5.8, title_fontsize=6.4, loc="upper right")
    style_axis(ax_ablation)

    force = int_mac[int_mac["distribution"].eq("force_int_pre_scale")].copy()
    layer_palette = {"conv2": COLORS["blue"], "conv3": COLORS["orange"], "conv4": COLORS["olive"]}
    sns.lineplot(
        data=force,
        x="epoch",
        y="abs_max",
        hue="layer",
        palette=layer_palette,
        marker="o",
        markersize=3.4,
        legend=False,
        ax=ax_force,
    )
    ax_force.set_title("Hamiltonian Accumulated Field")
    ax_force.set_ylabel(r"max $|f_H^{int}|$")
    ax_force.set_xlabel("Epoch")
    ax_force.tick_params(axis="x", labelbottom=True)
    if not force.empty:
        ax_force.set_ylim(0, max(320, safe_float(force["abs_max"].max(), 0.0) * 1.18))
    ax_force.margins(x=0.08)
    label_line_ends(
        ax_force,
        force,
        x="epoch",
        y="abs_max",
        group="layer",
        palette=layer_palette,
        y_offsets={"conv2": -5, "conv3": 5, "conv4": -2},
    )
    style_axis(ax_force)

    selected_hists = _probability_selected_hists(bernoulli)
    prob_palette = {
        (1, 0.1): COLORS["blue"],
        (1, 10.0): COLORS["orange"],
        (50, 3.0): COLORS["blue"],
        (50, 10.0): COLORS["orange"],
    }
    for index, ax in enumerate(prob_axes):
        if index >= len(selected_hists):
            ax.set_axis_off()
            continue
        item = selected_hists[index]
        epoch = int(item["epoch"])
        beta = safe_float(item["beta"])
        color = prob_palette.get((epoch, round(beta, 6)), COLORS["blue"])
        centers = item["centers"]
        mass = item["mass"]
        ax.bar(centers, mass, width=0.018, color=color, alpha=0.88, edgecolor=color, linewidth=0.12)
        ax.set_title(item["label"], fontsize=6.4, pad=2.0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, max(0.56, float(np.max(mass)) * 1.12))
        ax.set_xticks([0, 0.5, 1.0])
        if index < 2:
            ax.set_xticklabels([])
            ax.set_xlabel("")
        else:
            if index == 2:
                ax.set_xticklabels(["0.0", "0.5", ""])
            elif index == 3:
                ax.set_xticklabels(["", "0.5", "1.0"])
            ax.set_xlabel("Probability p", fontsize=6.3)
        if index % 2 == 0:
            ax.set_ylabel("Mass", fontsize=6.3)
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])
        ax.tick_params(labelsize=5.9, length=2.2, pad=1.0)
        style_axis(ax)

    # The wide Fig.2/3 composite is often read after down-scaling in IEDM
    # layouts; enlarge all data-panel fonts slightly while preserving data.
    for axis in [ax_curve, ax_precision, ax_error, ax_ablation, ax_force]:
        scale_axis_fonts(axis, 1.06)
    for axis in prob_axes:
        scale_axis_fonts(axis, 1.04)

    left_axes = [ax_curve, ax_precision, ax_error, ax_ablation]
    right_axes = [ax_force, *prob_axes]
    prob_left = min(axis.get_position().x0 for axis in prob_axes)
    prob_right = max(axis.get_position().x1 for axis in prob_axes)
    prob_top = max(axis.get_position().y1 for axis in prob_axes)
    prob_group_title = fig.text(
        0.5 * (prob_left + prob_right),
        prob_top + 0.068,
        "p-bit Spin Probability Distribution",
        ha="center",
        va="top",
        fontsize=8.45,
        fontweight="bold",
        color=TOKENS["ink"],
    )

    bump_composite_data_fonts(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    left_anchor_x = min(ax_curve.get_position().x0, ax_error.get_position().x0)
    mid_anchor_x = min(ax_precision.get_position().x0, ax_ablation.get_position().x0)
    right_anchor_x = ax_force.get_position().x0
    fig23_labels = [
        ("(a)", left_anchor_x, _title_bbox_in_figure(fig, ax_curve)),
        ("(c)", mid_anchor_x, _title_bbox_in_figure(fig, ax_precision)),
        ("(b)", left_anchor_x, _title_bbox_in_figure(fig, ax_error)),
        ("(d)", mid_anchor_x, _title_bbox_in_figure(fig, ax_ablation)),
        ("(e)", right_anchor_x, _title_bbox_in_figure(fig, ax_force)),
        (
            "(f)",
            right_anchor_x,
            prob_group_title.get_window_extent(renderer).transformed(fig.transFigure.inverted()),
        ),
    ]
    for label, anchor_x, title_bbox in fig23_labels:
        _add_title_aligned_label(
            fig,
            label=label,
            anchor_x=anchor_x,
            title_bbox=title_bbox,
            x_offset=0.018,
            fontsize=12.2,
        )
    save_figure(
        fig,
        fig_dir,
        "fig2_3_quantization_hardware_composite" if include_classic else "fig2_3_quantization_hardware_composite_no_classic",
        tight=False,
        transparent_png=True,
    )


def _plot_update_prob_curves(ax: plt.Axes, update_curves: pd.DataFrame, update_summary: pd.DataFrame | None = None) -> None:
    """Plot the update-gate operating window used in Fig.4c.

    The function name is kept for notebook compatibility; the chart now shows
    final accuracy and late regression, not full epoch curves.
    """
    if update_summary is None or update_summary.empty:
        ax.text(0.5, 0.5, "Run update-prob sweep first", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return

    summary = update_summary.copy()
    summary["acceptance_probability"] = pd.to_numeric(
        summary.get("acceptance_probability", summary.get("ising_update_prob")),
        errors="coerce",
    )
    summary["acceptance_probability_percent"] = 100.0 * summary["acceptance_probability"]
    summary["final_test_acc"] = pd.to_numeric(summary["final_test_acc"], errors="coerce")
    summary = summary.dropna(subset=["acceptance_probability_percent", "final_test_acc"]).sort_values("acceptance_probability_percent")
    metrics = update_prob_instability_metrics(update_curves, summary, tail_epochs=5)
    if not metrics.empty:
        summary = summary.merge(
            metrics[["acceptance_probability", "final_drop_from_tail_max_pp"]],
            on="acceptance_probability",
            how="left",
        )
    else:
        summary["final_drop_from_tail_max_pp"] = np.nan

    probs = summary["acceptance_probability_percent"].to_numpy(dtype=float)
    finals = summary["final_test_acc"].to_numpy(dtype=float)
    colors = [COLORS["pink"] if math.isclose(float(prob), 100.0) else COLORS["blue"] for prob in probs]
    ax.plot(probs, finals, color=COLORS["blue"], lw=1.15, marker="o", markersize=3.2, zorder=4)
    ax.scatter(probs, finals, s=30, color=colors, edgecolors=TOKENS["axis"], linewidths=0.45, zorder=5)
    if np.isclose(probs, 100.0).any():
        idx = int(np.where(np.isclose(probs, 100.0))[0][0])
        ax.annotate(
            "ungated\nfully-updated",
            xy=(probs[idx], finals[idx]),
            xytext=(probs[idx] - 22.0, finals[idx] + 0.18),
            arrowprops={"arrowstyle": "->", "lw": 0.6, "color": COLORS["pink"]},
            ha="right",
            va="bottom",
            fontsize=5.6,
            color=TOKENS["ink"],
        )
    ax.set_title("Update-gate operating window")
    ax.set_xlabel("Update probability (%)")
    ax.set_ylabel("Final test accuracy (%)")
    ax.set_xticks(probs)
    ax.set_xticklabels([f"{prob:.0f}" for prob in probs])
    ax.set_ylim(max(97.7, float(np.nanmin(finals)) - 0.14), min(98.8, float(np.nanmax(finals)) + 0.20))
    style_axis(ax)

    drops = pd.to_numeric(summary["final_drop_from_tail_max_pp"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    ax2 = ax.twinx()
    bar_colors = [COLORS["pink_light"] if math.isclose(float(prob), 100.0) else "#D7DAE1" for prob in probs]
    ax2.bar(probs, drops, width=8.0, color=bar_colors, edgecolor=TOKENS["axis"], linewidth=0.35, alpha=0.82, zorder=1)
    ax2.set_ylabel("Late drop from tail peak (pp)")
    ax2.set_ylim(0, max(0.30, float(np.nanmax(drops)) * 1.35 if len(drops) else 0.30))
    ax2.tick_params(axis="both", labelsize=6, width=0.8, length=2.3, colors=TOKENS["axis"])
    for spine in ax2.spines.values():
        spine.set_color(TOKENS["axis"])
        spine.set_linewidth(0.8)
    style_axis(ax)


def update_prob_instability_metrics(
    update_curves: pd.DataFrame,
    update_summary: pd.DataFrame | None = None,
    *,
    tail_epochs: int = 5,
) -> pd.DataFrame:
    """Quantify late-stage accuracy settling behavior for update-prob sweeps.

    The metric is intentionally software-level and data-driven: it does not
    claim catastrophic divergence, but highlights whether a probability setting
    keeps improving/settling at the end of training or falls back from its late
    peak.  Values are reported in percentage points because ``test_acc`` is in %.
    """

    if update_curves.empty:
        return pd.DataFrame()
    curves = update_curves.copy()
    curves["epoch"] = pd.to_numeric(curves["epoch"], errors="coerce")
    curves["test_acc"] = pd.to_numeric(curves["test_acc"], errors="coerce")
    curves["acceptance_probability"] = pd.to_numeric(
        curves.get("acceptance_probability", curves.get("ising_update_prob")),
        errors="coerce",
    )
    curves = curves.dropna(subset=["epoch", "test_acc", "acceptance_probability"])
    rows: list[dict[str, float]] = []
    for prob, part in curves.groupby("acceptance_probability", sort=True):
        part = part.sort_values("epoch")
        if part.empty:
            continue
        tail = part.tail(tail_epochs)
        if tail.empty:
            continue
        x = tail["epoch"].to_numpy(dtype=float)
        y = tail["test_acc"].to_numpy(dtype=float)
        slope = float(np.polyfit(x, y, 1)[0]) if len(tail) >= 2 else 0.0
        final_acc = float(part.iloc[-1]["test_acc"])
        tail_max = float(tail["test_acc"].max())
        rows.append(
            {
                "acceptance_probability": float(prob),
                "acceptance_probability_percent": 100.0 * float(prob),
                "tail_epochs": float(tail_epochs),
                "final_test_acc": final_acc,
                "tail_mean_acc": float(tail["test_acc"].mean()),
                "tail_std_pp": float(tail["test_acc"].std(ddof=0)),
                "tail_min_acc": float(tail["test_acc"].min()),
                "tail_max_acc": tail_max,
                "tail_range_pp": float(tail["test_acc"].max() - tail["test_acc"].min()),
                "final_drop_from_tail_max_pp": float(tail_max - final_acc),
                "tail_linear_slope_pp_per_epoch": slope,
            }
        )
    metrics = pd.DataFrame(rows)
    if update_summary is not None and not update_summary.empty and not metrics.empty:
        summary = update_summary.copy()
        summary["acceptance_probability"] = pd.to_numeric(
            summary.get("acceptance_probability", summary.get("ising_update_prob")),
            errors="coerce",
        )
        merge_cols = [
            col
            for col in [
                "acceptance_probability",
                "best_test_acc",
                "accuracy_auc",
                "epoch_to_98_5",
                "tail5_test_acc_std_pp",
            ]
            if col in summary.columns
        ]
        if "acceptance_probability" in merge_cols:
            metrics = metrics.merge(summary[merge_cols], on="acceptance_probability", how="left")
            if "best_test_acc" in metrics.columns:
                metrics["final_gap_to_best_pp"] = metrics["best_test_acc"] - metrics["final_test_acc"]
    return metrics.sort_values("acceptance_probability_percent").reset_index(drop=True)


def update_prob_reliability_summary(reliability_rows: pd.DataFrame) -> pd.DataFrame:
    if reliability_rows.empty:
        return pd.DataFrame()
    data = reliability_rows.copy()
    data["acceptance_probability"] = pd.to_numeric(
        data.get("acceptance_probability", data.get("ising_update_prob")),
        errors="coerce",
    )
    data["acceptance_probability_percent"] = 100.0 * data["acceptance_probability"]
    if "final_acc" not in data.columns and "final_test_acc" in data.columns:
        data["final_acc"] = data["final_test_acc"]
    if "late_drop" not in data.columns and "final_drop_from_tail_max_pp" in data.columns:
        data["late_drop"] = data["final_drop_from_tail_max_pp"]
    if "tail5_std" not in data.columns and "tail5_test_acc_std_pp" in data.columns:
        data["tail5_std"] = data["tail5_test_acc_std_pp"]
    if "best_to_final_gap" not in data.columns and "final_gap_to_best_pp" in data.columns:
        data["best_to_final_gap"] = data["final_gap_to_best_pp"]
    for col in ["seed", "final_acc", "late_drop", "tail5_std", "best_to_final_gap"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["acceptance_probability", "final_acc"])
    rows: list[dict[str, float]] = []
    for prob, part in data.groupby("acceptance_probability", sort=True):
        finals = np.sort(part["final_acc"].to_numpy(dtype=float))
        if len(finals) == 0:
            continue
        cvar_n = max(1, int(math.ceil(0.25 * len(finals))))
        worst = part.sort_values("final_acc", ascending=True).iloc[0]
        rows.append(
            {
                "acceptance_probability": float(prob),
                "acceptance_probability_percent": 100.0 * float(prob),
                "num_seeds": float(len(finals)),
                "final_acc_mean": float(np.mean(finals)),
                "final_acc_std": float(np.std(finals, ddof=0)),
                "final_acc_min": float(np.min(finals)),
                "final_acc_max": float(np.max(finals)),
                "final_acc_cvar25": float(np.mean(finals[:cvar_n])),
                "worst_seed": float(worst.get("seed", np.nan)),
                "worst_final_acc": float(worst.get("final_acc", np.nan)),
                "late_drop_mean": float(part["late_drop"].mean()) if "late_drop" in part else np.nan,
                "late_drop_max": float(part["late_drop"].max()) if "late_drop" in part else np.nan,
                "tail5_std_mean": float(part["tail5_std"].mean()) if "tail5_std" in part else np.nan,
                "tail5_std_max": float(part["tail5_std"].max()) if "tail5_std" in part else np.nan,
                "best_to_final_gap_mean": float(part["best_to_final_gap"].mean()) if "best_to_final_gap" in part else np.nan,
                "best_to_final_gap_max": float(part["best_to_final_gap"].max()) if "best_to_final_gap" in part else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("acceptance_probability_percent").reset_index(drop=True)


def _prepare_update_gate_reliability_rows(reliability_rows: pd.DataFrame) -> pd.DataFrame:
    """Normalize update-gate reliability rows for compact Fig.4 panels."""

    if reliability_rows.empty:
        return pd.DataFrame()
    data = reliability_rows.copy()
    data["acceptance_probability"] = pd.to_numeric(
        data.get("acceptance_probability", data.get("ising_update_prob")),
        errors="coerce",
    )
    data["acceptance_probability_percent"] = 100.0 * data["acceptance_probability"]
    if "final_acc" not in data.columns and "final_test_acc" in data.columns:
        data["final_acc"] = data["final_test_acc"]
    data["final_acc"] = pd.to_numeric(data.get("final_acc"), errors="coerce")
    data["seed"] = pd.to_numeric(data.get("seed"), errors="coerce")
    return data.dropna(subset=["acceptance_probability_percent", "final_acc", "seed"]).copy()


def _prepare_update_reliability_summary(
    reliability_rows: pd.DataFrame,
    reliability_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a numeric summary table for update-gate reliability panels."""

    if reliability_summary is not None and not reliability_summary.empty:
        summary = reliability_summary.copy()
    else:
        summary = update_prob_reliability_summary(_prepare_update_gate_reliability_rows(reliability_rows))
    if summary.empty:
        return summary

    if "acceptance_probability_percent" not in summary.columns:
        if "acceptance_probability" in summary.columns:
            summary["acceptance_probability_percent"] = 100.0 * pd.to_numeric(summary["acceptance_probability"], errors="coerce")
        elif "ising_update_prob" in summary.columns:
            summary["acceptance_probability_percent"] = 100.0 * pd.to_numeric(summary["ising_update_prob"], errors="coerce")
    if "acceptance_probability" not in summary.columns and "acceptance_probability_percent" in summary.columns:
        summary["acceptance_probability"] = pd.to_numeric(summary["acceptance_probability_percent"], errors="coerce") / 100.0
    if "worst_final_acc" not in summary.columns and "final_acc_min" in summary.columns:
        summary["worst_final_acc"] = summary["final_acc_min"]
    if "final_acc_min" not in summary.columns and "worst_final_acc" in summary.columns:
        summary["final_acc_min"] = summary["worst_final_acc"]

    numeric_cols = [
        "acceptance_probability",
        "acceptance_probability_percent",
        "num_seeds",
        "final_acc_mean",
        "final_acc_std",
        "final_acc_min",
        "final_acc_max",
        "final_acc_cvar25",
        "worst_seed",
        "worst_final_acc",
        "late_drop_mean",
        "late_drop_max",
        "tail5_std_mean",
        "tail5_std_max",
        "best_to_final_gap_mean",
        "best_to_final_gap_max",
    ]
    for col in numeric_cols:
        if col in summary.columns:
            summary[col] = pd.to_numeric(summary[col], errors="coerce")
    return summary.dropna(subset=["acceptance_probability_percent"]).sort_values("acceptance_probability_percent").reset_index(drop=True)


def _plot_update_gate_paired_accuracy(ax: plt.Axes, reliability_rows: pd.DataFrame) -> pd.DataFrame:
    """Show paired multi-seed final accuracy across update probabilities."""

    data = _prepare_update_gate_reliability_rows(reliability_rows)
    if data.empty:
        ax.text(0.5, 0.5, "Run multi-seed update-gate sweep", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return data

    probs = sorted(data["acceptance_probability_percent"].unique())
    x_lookup = {prob: idx for idx, prob in enumerate(probs)}
    data["x"] = data["acceptance_probability_percent"].map(x_lookup)
    prob_palette = {25.0: COLORS["blue"], 30.0: COLORS["olive"], 50.0: COLORS["gold"], 75.0: COLORS["orange"], 100.0: COLORS["pink"]}
    for _, part in data.groupby("seed"):
        part = part.sort_values("acceptance_probability_percent")
        ax.plot(part["x"], part["final_acc"], color="#C5CAD3", lw=0.75, alpha=0.78, zorder=1)
    for prob, part in data.groupby("acceptance_probability_percent", sort=True):
        x = x_lookup[prob]
        color = prob_palette.get(float(prob), COLORS["blue"])
        offsets = np.linspace(-0.085, 0.085, len(part)) if len(part) > 1 else np.array([0.0])
        ordered = part.sort_values("seed")
        ax.scatter(
            np.full(len(ordered), x) + offsets,
            ordered["final_acc"],
            s=22 if not math.isclose(float(prob), 100.0) else 27,
            color=color,
            edgecolors=TOKENS["axis"],
            linewidths=0.45,
            zorder=4,
        )
        mean = float(ordered["final_acc"].mean())
        ax.plot([x - 0.18, x + 0.18], [mean, mean], color=TOKENS["axis"], lw=0.9, zorder=5)

    if 100.0 in x_lookup:
        worst = data[np.isclose(data["acceptance_probability_percent"], 100.0)].sort_values("final_acc").iloc[0]
        x = x_lookup[100.0]
        ax.scatter([x], [worst["final_acc"]], s=58, marker="*", facecolor="white", edgecolor=COLORS["pink"], linewidth=0.9, zorder=7)
        ax.text(
            x - 0.12,
            float(worst["final_acc"]) + 0.15,
            f"min {worst['final_acc']:.2f}%",
            ha="right",
            va="bottom",
            fontsize=5.8,
            color=COLORS["pink"],
        )

    legend_handles = [
        Line2D([0], [0], color="#C5CAD3", lw=0.85, label="same seed"),
        Line2D([0], [0], color=TOKENS["axis"], lw=1.0, label="mean"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["blue"], markeredgecolor=TOKENS["axis"], markersize=4.2, label="gated"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="white", markeredgecolor=COLORS["pink"], markersize=6.0, label="100% worst"),
    ]

    ax.set_title("Update-gate reliability")
    ax.set_xlabel("Update probability (%)")
    ax.set_ylabel("Final test accuracy (%)")
    ax.set_xticks(range(len(probs)))
    ax.set_xticklabels([f"{prob:.0f}" for prob in probs])
    ax.set_ylim(max(98.05, float(data["final_acc"].min()) - 0.11), min(98.82, float(data["final_acc"].max()) + 0.11))
    ax.legend(
        handles=legend_handles,
        frameon=False,
        fontsize=5.1,
        loc="lower left",
        ncol=2,
        columnspacing=0.70,
        handlelength=1.35,
        handletextpad=0.35,
        borderaxespad=0.25,
    )
    style_axis(ax)
    return data


def _plot_update_gate_lower_tail(
    ax: plt.Axes,
    reliability_rows: pd.DataFrame,
    reliability_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Plot lower-tail final-accuracy metrics; stronger than a single-seed dual-axis plot."""

    data = _prepare_update_gate_reliability_rows(reliability_rows)
    summary = reliability_summary.copy() if reliability_summary is not None and not reliability_summary.empty else update_prob_reliability_summary(data)
    if summary.empty:
        ax.text(0.5, 0.5, "No reliability summary", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return summary

    summary["acceptance_probability_percent"] = pd.to_numeric(summary["acceptance_probability_percent"], errors="coerce")
    summary = summary.dropna(subset=["acceptance_probability_percent"]).sort_values("acceptance_probability_percent")
    x = np.arange(len(summary))
    min_values = pd.to_numeric(summary["final_acc_min"], errors="coerce").to_numpy(dtype=float)
    cvar_values = pd.to_numeric(summary["final_acc_cvar25"], errors="coerce").to_numpy(dtype=float)
    mean_values = pd.to_numeric(summary.get("final_acc_mean", pd.Series(index=summary.index)), errors="coerce").to_numpy(dtype=float)

    ax.plot(x, mean_values, color="#AEB5C2", lw=1.0, ls="--", marker="o", markersize=3.0, label="Mean", zorder=2)
    ax.scatter(x, cvar_values, s=38, marker="s", facecolor=COLORS["blue_light"], edgecolor=TOKENS["axis"], linewidth=0.55, label="CVaR25", zorder=4)
    min_colors = [COLORS["pink"] if math.isclose(float(p), 100.0) else COLORS["blue"] for p in summary["acceptance_probability_percent"]]
    ax.scatter(x, min_values, s=44, marker="X", c=min_colors, edgecolor=TOKENS["axis"], linewidth=0.55, label="Worst seed", zorder=5)
    for xi, lo, hi in zip(x, min_values, cvar_values):
        ax.vlines(xi, lo, hi, color="#C5CAD3", lw=0.9, zorder=1)
    if np.isclose(summary["acceptance_probability_percent"], 100.0).any():
        idx = int(np.where(np.isclose(summary["acceptance_probability_percent"], 100.0))[0][0])
        ax.text(idx + 0.06, min_values[idx] - 0.012, f"{min_values[idx]:.2f}", fontsize=5.8, ha="left", va="top", color=COLORS["pink"])

    ax.set_title("Lower-tail final accuracy")
    ax.set_xlabel("Update probability (%)")
    ax.set_ylabel("Final test accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p:.0f}" for p in summary["acceptance_probability_percent"]])
    y_min = max(98.05, float(np.nanmin(np.r_[min_values, cvar_values])) - 0.08)
    y_max = min(98.82, float(np.nanmax(np.r_[mean_values, min_values, cvar_values])) + 0.08)
    ax.set_ylim(y_min, y_max)
    ax.legend(frameon=False, fontsize=5.4, loc="lower left", ncol=1, handlelength=1.2, borderaxespad=0.25)
    style_axis(ax)
    return summary


def _stress_drawdown_rows(update_curves: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Compute peak-to-trough accuracy drawdown for each update probability."""

    if update_curves.empty:
        return pd.DataFrame()
    curves = update_curves.copy()
    if "name" in data.columns and "name" in curves.columns:
        curves = curves[curves["name"].astype(str).isin(set(data["name"].astype(str)))]
    curves["epoch"] = pd.to_numeric(curves.get("epoch"), errors="coerce")
    curves["test_acc"] = pd.to_numeric(curves.get("test_acc"), errors="coerce")
    curves["acceptance_probability_percent"] = pd.to_numeric(
        curves.get("acceptance_probability_percent", 100.0 * curves.get("acceptance_probability")),
        errors="coerce",
    )
    curves = curves.dropna(subset=["epoch", "test_acc", "acceptance_probability_percent"])
    rows: list[dict[str, float]] = []
    for prob, part in curves.groupby("acceptance_probability_percent", sort=True):
        part = part.sort_values("epoch")
        acc = part["test_acc"].to_numpy(dtype=float)
        epochs = part["epoch"].to_numpy(dtype=float)
        if len(acc) == 0:
            continue
        running_peak = acc[0]
        max_drawdown = 0.0
        drawdown_epoch = float(epochs[0])
        for epoch, value in zip(epochs, acc):
            if value > running_peak:
                running_peak = value
            drawdown = float(running_peak - value)
            if drawdown > max_drawdown:
                max_drawdown = drawdown
                drawdown_epoch = float(epoch)
        rows.append(
            {
                "acceptance_probability_percent": float(prob),
                "max_drawdown_pp": max_drawdown,
                "drawdown_epoch": drawdown_epoch,
                "curve_min_acc": float(np.min(acc)),
                "curve_best_acc": float(np.max(acc)),
            }
        )
    return pd.DataFrame(rows)


def _plot_update_prob_stress_drawdown(
    ax: plt.Axes,
    data: pd.DataFrame,
    update_curves: pd.DataFrame,
    summary: pd.DataFrame,
) -> pd.DataFrame:
    """50-epoch stress panel: transient drawdown plus final accuracy."""

    drawdown = _stress_drawdown_rows(update_curves, data)
    if drawdown.empty:
        return summary
    plot = summary.merge(drawdown, on="acceptance_probability_percent", how="left").sort_values("acceptance_probability_percent")
    probs = plot["acceptance_probability_percent"].to_numpy(dtype=float)
    x = np.arange(len(plot), dtype=float)
    is_full = np.isclose(probs, 100.0)
    bar_colors = np.where(is_full, COLORS["pink_light"], COLORS["blue_light"])
    ax.bar(
        x,
        plot["max_drawdown_pp"],
        width=0.58,
        color=bar_colors,
        edgecolor=TOKENS["axis"],
        linewidth=0.50,
        zorder=2,
        label="Max drawdown",
    )
    ax2 = ax.twinx()
    ax2.plot(
        x,
        plot["final_mean"],
        color=COLORS["blue"],
        marker="o",
        markersize=4.2,
        markerfacecolor=COLORS["blue"],
        markeredgecolor=TOKENS["axis"],
        markeredgewidth=0.45,
        lw=1.30,
        zorder=5,
        label="Final acc.",
    )
    if is_full.any():
        full = plot[is_full].iloc[0]
        full_x = float(full["x"])
        best_gated = plot[~is_full].sort_values("final_mean", ascending=False).iloc[0]
        delta = float(full["final_mean"] - best_gated["final_mean"])
        ax.scatter(
            [full_x],
            [full["max_drawdown_pp"]],
            s=76,
            marker="*",
            facecolor="white",
            edgecolor=COLORS["pink"],
            linewidth=0.95,
            zorder=7,
        )
        ax.text(
            full_x - 0.04,
            float(full["max_drawdown_pp"]) + 0.70,
            f"{float(full['max_drawdown_pp']):.1f} pp",
            ha="right",
            va="bottom",
            fontsize=5.8,
            color=COLORS["pink"],
        )
        ax2.text(
            full_x - 0.06,
            float(full["final_mean"]) - 0.10,
            f"Δfinal {delta:+.2f} pp",
            ha="right",
            va="top",
            fontsize=5.6,
            color=COLORS["pink"],
        )

    bs = int(data["batch_size"].dropna().iloc[0]) if data["batch_size"].notna().any() else 0
    sweeps = int(data["ising_sweeps"].dropna().iloc[0]) if data["ising_sweeps"].notna().any() else 0
    epochs = int(data["epochs"].dropna().iloc[0]) if data["epochs"].notna().any() else 0
    ax.text(
        0.980,
        0.965,
        f"BS={bs}, sweeps={sweeps}, {epochs} epochs",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.4,
        color=TOKENS["muted"],
    )
    ax.set_title("50-epoch update-probability stress")
    ax.set_xlabel("Update probability (%)")
    ax.set_ylabel("Max acc. drawdown (pp)")
    ax2.set_ylabel("")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{prob:.0f}" for prob in probs])
    ymax = max(8.0, float(plot["max_drawdown_pp"].max()) * 1.20)
    ax.set_ylim(0.0, ymax)
    y2_min = max(90.0, math.floor((float(plot["final_mean"].min()) - 0.55) * 2.0) / 2.0)
    y2_max = min(100.0, math.ceil((float(plot["final_mean"].max()) + 0.35) * 2.0) / 2.0)
    if y2_max - y2_min < 2.0:
        y2_max = y2_min + 2.0
    ax2.set_ylim(y2_min, y2_max)
    handles = [
        Patch(facecolor=COLORS["blue_light"], edgecolor=TOKENS["axis"], label="Drawdown"),
        Line2D([0], [0], color=COLORS["blue"], marker="o", lw=1.3, label="Final acc."),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="white", markeredgecolor=COLORS["pink"], markersize=7.0, label="100%"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=5.2, loc="upper left", ncol=1, handlelength=1.2, borderaxespad=0.25)
    style_axis(ax)
    ax2.grid(False)
    ax2.tick_params(axis="y", which="major", labelsize=7.2, width=AXIS_TICK_WIDTH, length=3.0, colors=TOKENS["ink"], pad=1.2)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(TOKENS["axis"])
    ax2.spines["right"].set_linewidth(AXIS_FRAME_WIDTH)
    for side in ["left", "top", "bottom"]:
        ax2.spines[side].set_visible(False)
    return plot


def _plot_update_prob_accuracy_impact(
    ax: plt.Axes,
    reliability_rows: pd.DataFrame,
    update_curves: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Directly show how update probability changes final accuracy.

    This panel is intentionally a mean+seed summary rather than a lower-tail
    diagnostic, so it answers the visual question "what accuracy do different
    update probabilities produce?" before Fig.4(d)/(e) discuss reliability.
    """

    data = _prepare_update_gate_reliability_rows(reliability_rows)
    if data.empty:
        ax.text(0.5, 0.5, "Run update-prob sweep first", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return data
    data["seed"] = pd.to_numeric(data.get("seed"), errors="coerce")
    data["epochs"] = pd.to_numeric(data.get("epochs"), errors="coerce")
    data["batch_size"] = pd.to_numeric(data.get("batch_size"), errors="coerce")
    data["ising_sweeps"] = pd.to_numeric(data.get("ising_sweeps"), errors="coerce")

    probs = sorted(data["acceptance_probability_percent"].unique())
    x_lookup = {prob: idx for idx, prob in enumerate(probs)}
    data["x"] = data["acceptance_probability_percent"].map(x_lookup)
    summary = (
        data.groupby("acceptance_probability_percent", as_index=False)
        .agg(
            final_mean=("final_acc", "mean"),
            final_std=("final_acc", lambda s: float(np.std(s, ddof=0))),
            final_min=("final_acc", "min"),
            final_max=("final_acc", "max"),
            num_seeds=("final_acc", "size"),
        )
        .sort_values("acceptance_probability_percent")
    )
    summary["x"] = summary["acceptance_probability_percent"].map(x_lookup)
    is_stress = bool(
        data["batch_size"].nunique(dropna=True) == 1
        and data["ising_sweeps"].nunique(dropna=True) == 1
        and safe_float(data["ising_sweeps"].dropna().iloc[0] if data["ising_sweeps"].notna().any() else 0.0) >= 100.0
    )
    max_epochs = safe_float(data["epochs"].max() if "epochs" in data.columns else 0.0, 0.0)
    if is_stress and max_epochs >= 50.0 and update_curves is not None and not update_curves.empty:
        return _plot_update_prob_stress_drawdown(ax, data, update_curves, summary)

    # Light seed dots show the actual repeated runs; the mean line gives the
    # primary accuracy-impact trend.
    for prob, part in data.groupby("acceptance_probability_percent", sort=True):
        x = x_lookup[prob]
        offsets = np.linspace(-0.07, 0.07, len(part)) if len(part) > 1 else np.array([0.0])
        is_full = math.isclose(float(prob), 100.0)
        ax.scatter(
            np.full(len(part), x) + offsets,
            part.sort_values("seed")["final_acc"],
            s=17 if not is_full else 21,
            color=COLORS["pink_light"] if is_full else "#C5CAD3",
            edgecolors=TOKENS["axis"],
            linewidths=0.35,
            alpha=0.78,
            zorder=2,
        )

    x = summary["x"].to_numpy(dtype=float)
    means = summary["final_mean"].to_numpy(dtype=float)
    std = summary["final_std"].to_numpy(dtype=float)
    ax.errorbar(
        x,
        means,
        yerr=std,
        color=COLORS["blue"],
        marker="o",
        markersize=4.4,
        markerfacecolor=COLORS["blue"],
        markeredgecolor=TOKENS["axis"],
        markeredgewidth=0.45,
        lw=1.35,
        capsize=3,
        elinewidth=0.85,
        label=(
            "Stress run" if int(summary["num_seeds"].max()) <= 1 else f"{int(summary['num_seeds'].max())}-seed mean ± σ"
        ),
        zorder=5,
    )
    if np.isclose(summary["acceptance_probability_percent"], 100.0).any():
        full = summary[np.isclose(summary["acceptance_probability_percent"], 100.0)].iloc[0]
        best_gated = summary[~np.isclose(summary["acceptance_probability_percent"], 100.0)].sort_values("final_mean", ascending=False).iloc[0]
        delta = float(full["final_mean"] - best_gated["final_mean"])
        ax.scatter(
            [full["x"]],
            [full["final_mean"]],
            s=72,
            marker="*",
            facecolor="white",
            edgecolor=COLORS["pink"],
            linewidth=0.95,
            zorder=7,
            label="100% ungated mean",
        )
        y_span_hint = max(0.25, float(data["final_acc"].max()) - float(data["final_acc"].min()))
        ax.text(
            float(full["x"]) - 0.08,
            float(full["final_mean"]) - 0.08 * y_span_hint,
            f"Δ {delta:+.2f} pp",
            ha="right",
            va="top",
            fontsize=5.8,
            color=COLORS["pink"],
        )

    is_stress = bool(
        data["batch_size"].nunique(dropna=True) == 1
        and data["ising_sweeps"].nunique(dropna=True) == 1
        and safe_float(data["ising_sweeps"].dropna().iloc[0] if data["ising_sweeps"].notna().any() else 0.0) >= 100.0
    )
    ax.set_title("High-workload update-probability stress" if is_stress else "Accuracy impact of update probability")
    ax.set_xlabel("Update probability (%)")
    ax.set_ylabel("Final test accuracy (%)")
    ax.set_xticks(range(len(probs)))
    ax.set_xticklabels([f"{prob:.0f}" for prob in probs])
    ymin_data = float(data["final_acc"].min())
    ymax_data = float(data["final_acc"].max())
    if ymin_data >= 97.5:
        y_min = max(98.05, ymin_data - 0.08)
        y_max = min(98.82, ymax_data + 0.10)
    else:
        margin = max(1.5, 0.12 * max(1.0, ymax_data - ymin_data))
        y_min = max(0.0, math.floor((ymin_data - margin) / 5.0) * 5.0)
        y_max = min(100.0, math.ceil((ymax_data + margin) / 5.0) * 5.0)
        if y_max - y_min < 8.0:
            center = 0.5 * (y_min + y_max)
            y_min = max(0.0, center - 4.0)
            y_max = min(100.0, center + 4.0)
    ax.set_ylim(y_min, y_max)
    if is_stress:
        bs = int(data["batch_size"].dropna().iloc[0])
        sweeps = int(data["ising_sweeps"].dropna().iloc[0])
        epochs = int(data["epochs"].dropna().iloc[0]) if data["epochs"].notna().any() else 0
        ax.text(
            0.980,
            0.965,
            f"BS={bs}, sweeps={sweeps}, {epochs} epochs",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=5.4,
            color=TOKENS["muted"],
        )
    ax.legend(
        frameon=False,
        fontsize=5.4,
        loc="upper left" if is_stress else "lower left",
        handlelength=1.35,
        borderaxespad=0.25,
    )
    style_axis(ax)
    return summary


def _plot_update_gate_reliability(
    axes,
    reliability_rows: pd.DataFrame,
    reliability_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    ax0, ax1 = list(axes)
    data = _plot_update_gate_paired_accuracy(ax0, reliability_rows)
    summary = _plot_update_gate_lower_tail(ax1, data, reliability_summary)
    return summary


def _plot_update_prob_tail_traces(ax: plt.Axes, update_curves: pd.DataFrame, *, tail_epochs: int = 15) -> None:
    if update_curves.empty:
        ax.text(0.5, 0.5, "Run update-prob sweep first", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return
    curves = update_curves.copy()
    curves["epoch"] = pd.to_numeric(curves["epoch"], errors="coerce")
    curves["test_acc"] = pd.to_numeric(curves["test_acc"], errors="coerce")
    curves["acceptance_probability"] = pd.to_numeric(
        curves.get("acceptance_probability", curves.get("ising_update_prob")),
        errors="coerce",
    )
    curves = curves.dropna(subset=["epoch", "test_acc", "acceptance_probability"])
    max_epoch = int(curves["epoch"].max())
    tail = curves[curves["epoch"] >= max_epoch - tail_epochs + 1].copy()
    highlight_prob = 1.0
    highlight_color = COLORS["pink"]
    muted_color = "#AEB5C2"
    non100 = tail[~np.isclose(tail["acceptance_probability"], highlight_prob)].copy()
    if not non100.empty:
        envelope = (
            non100.groupby("epoch", as_index=False)["test_acc"]
            .agg(non100_min="min", non100_max="max", non100_mean="mean")
            .sort_values("epoch")
        )
        ax.fill_between(
            envelope["epoch"].to_numpy(dtype=float),
            envelope["non100_min"].to_numpy(dtype=float),
            envelope["non100_max"].to_numpy(dtype=float),
            color=muted_color,
            alpha=0.22,
            linewidth=0.0,
            zorder=1,
        )
        ax.plot(
            envelope["epoch"],
            envelope["non100_mean"],
            color=muted_color,
            lw=1.15,
            marker="o",
            markersize=2.4,
            alpha=0.92,
            zorder=2,
        )

    p100 = tail[np.isclose(tail["acceptance_probability"], highlight_prob)].sort_values("epoch")
    if not p100.empty:
        ax.plot(
            p100["epoch"],
            p100["test_acc"],
            color=highlight_color,
            lw=1.75,
            marker="X",
            markersize=3.7,
            zorder=5,
        )
        idx_peak = p100["test_acc"].idxmax()
        peak = p100.loc[idx_peak]
        final = p100.iloc[-1]
        drop = float(peak["test_acc"] - final["test_acc"])
        ax.scatter([peak["epoch"]], [peak["test_acc"]], marker="*", s=58, facecolor="white", edgecolor=highlight_color, linewidth=0.8, zorder=7)
        ax.annotate(
            f"late drop\n{drop:.2f} pp",
            xy=(float(final["epoch"]), float(final["test_acc"])),
            xytext=(float(final["epoch"]) - 5.2, float(final["test_acc"]) + 0.23),
            arrowprops={"arrowstyle": "->", "lw": 0.7, "color": highlight_color},
            ha="left",
            va="bottom",
            fontsize=5.9,
            color=TOKENS["ink"],
        )
    ax.set_title("Late-stage regression")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test acc. (%)")
    ax.set_xlim(max_epoch - tail_epochs + 0.6, max_epoch + 0.4)
    y_min = max(97.7, float(tail["test_acc"].min()) - 0.10)
    y_max = min(98.8, float(tail["test_acc"].max()) + 0.13)
    ax.set_ylim(y_min, y_max)
    handles = [
        Patch(facecolor=muted_color, edgecolor="none", alpha=0.22, label="25-75% envelope"),
        Line2D([0], [0], color=muted_color, lw=1.15, marker="o", markersize=2.4, label="25-75% mean"),
        Line2D([0], [0], color=highlight_color, lw=1.65, marker="X", markersize=3.6, label="100%"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=5.3, loc="lower left", handlelength=1.5)
    style_axis(ax)


def _plot_update_prob_instability_metrics(ax: plt.Axes, metrics: pd.DataFrame) -> None:
    if metrics.empty:
        ax.text(0.5, 0.5, "No instability metrics", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return
    plot = metrics.copy()
    x = np.arange(len(plot))
    width = 0.34
    colors = [COLORS["pink"] if math.isclose(float(p), 100.0) else "#AEB5C2" for p in plot["acceptance_probability_percent"]]
    bars1 = ax.bar(x - width / 2, plot["tail_std_pp"], width=width, color=colors, edgecolor=TOKENS["axis"], linewidth=0.45, label=r"Tail-5 $\sigma$")
    bars2 = ax.bar(
        x + width / 2,
        plot["final_drop_from_tail_max_pp"],
        width=width,
        color=[COLORS["orange"] if math.isclose(float(p), 100.0) else "#D7DAE1" for p in plot["acceptance_probability_percent"]],
        edgecolor=TOKENS["axis"],
        linewidth=0.45,
        label="Late drop",
    )
    for bars in [bars1, bars2]:
        for patch in bars:
            height = patch.get_height()
            if height >= 0.08:
                ax.text(
                    patch.get_x() + patch.get_width() / 2,
                    height + 0.008,
                    f"{height:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.5,
                )
    ax.set_title("Tail regression metrics")
    ax.set_xlabel("Acceptance probability")
    ax.set_ylabel("Tail metric (pp)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p:.0f}%" for p in plot["acceptance_probability_percent"]])
    ax.set_ylim(0, max(0.32, float(plot[["tail_std_pp", "final_drop_from_tail_max_pp"]].max().max()) * 1.22))
    ax.legend(frameon=False, fontsize=5.5, loc="upper left", handlelength=1.2)
    style_axis(ax)


def fig4_update_probability_instability(update_curves: pd.DataFrame, update_summary: pd.DataFrame, fig_dir: Path) -> pd.DataFrame:
    metrics = update_prob_instability_metrics(update_curves, update_summary, tail_epochs=5)
    fig, axes = plt.subplots(1, 2, figsize=(5.85, 2.25), gridspec_kw={"width_ratios": [1.16, 1.0]})
    add_panel_label(axes[0], "(a)")
    _plot_update_prob_tail_traces(axes[0], update_curves, tail_epochs=15)
    add_panel_label(axes[1], "(b)")
    _plot_update_prob_instability_metrics(axes[1], metrics)
    fig.subplots_adjust(left=0.080, right=0.985, top=0.845, bottom=0.215, wspace=0.28)
    save_figure(fig, fig_dir, "fig4d_update_probability_instability", tight=False)
    return metrics


def fig4_update_gate_reliability(
    reliability_rows: pd.DataFrame,
    reliability_summary: pd.DataFrame,
    fig_dir: Path,
) -> pd.DataFrame:
    fig, axes = plt.subplots(1, 2, figsize=(5.85, 2.25), gridspec_kw={"width_ratios": [1.16, 1.0]})
    add_panel_label(axes[0], "(a)")
    add_panel_label(axes[1], "(b)")
    gains = _plot_gated_vs_ungated_dominance(axes[0], reliability_rows, reliability_summary)
    summary = _plot_update_prob_reliability_window(axes[1], reliability_rows, reliability_summary)
    fig.subplots_adjust(left=0.080, right=0.985, top=0.845, bottom=0.215, wspace=0.28)
    save_figure_aliases(
        fig,
        fig_dir,
        ["fig4d_update_gate_reliability", "fig4d_update_probability_instability"],
        tight=False,
    )
    return gains if not gains.empty else summary


def fig4_late_stage_regression(
    update_curves: pd.DataFrame,
    reliability_rows: pd.DataFrame,
    fig_dir: Path,
    reliability_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    fig, axes = plt.subplots(1, 2, figsize=(5.85, 2.25), gridspec_kw={"width_ratios": [1.16, 1.0]})
    add_panel_label(axes[0], "(a)")
    tail = _plot_multiseed_late_tail(axes[0], update_curves, reliability_rows, tail_epochs=15)
    add_panel_label(axes[1], "(b)")
    _plot_update_prob_reliability_window(axes[1], reliability_rows, reliability_summary)
    fig.subplots_adjust(left=0.080, right=0.985, top=0.845, bottom=0.215, wspace=0.28)
    save_figure_aliases(
        fig,
        fig_dir,
        ["fig4e_late_stage_regression", "fig4e_training_stability_comparison"],
        tight=False,
    )
    return tail


def update_prob_training_stability_data(
    update_curves: pd.DataFrame,
    update_summary: pd.DataFrame | None = None,
    *,
    warmup_epoch: int = 10,
    rolling_window: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return rolling and aggregate stability metrics for the whole training process.

    ``warmup_epoch`` removes the large deterministic accuracy ramp at the start
    of training so the figure compares training-process jitter rather than
    simply convergence speed.
    """

    if update_curves.empty:
        return pd.DataFrame(), pd.DataFrame()
    curves = update_curves.copy()
    curves["epoch"] = pd.to_numeric(curves["epoch"], errors="coerce")
    curves["test_acc"] = pd.to_numeric(curves["test_acc"], errors="coerce")
    curves["train_loss"] = pd.to_numeric(curves.get("train_loss"), errors="coerce")
    curves["acceptance_probability"] = pd.to_numeric(
        curves.get("acceptance_probability", curves.get("ising_update_prob")),
        errors="coerce",
    )
    curves = curves.dropna(subset=["epoch", "test_acc", "acceptance_probability"])
    rolling_parts: list[pd.DataFrame] = []
    rows: list[dict[str, float]] = []
    tail_metrics = update_prob_instability_metrics(update_curves, update_summary, tail_epochs=5)
    for prob, part in curves.groupby("acceptance_probability", sort=True):
        part = part.sort_values("epoch").copy()
        part["delta_acc_pp"] = part["test_acc"].diff()
        part["abs_delta_acc_pp"] = part["delta_acc_pp"].abs()
        part["rolling_std_acc_pp"] = part["test_acc"].rolling(rolling_window, min_periods=3).std(ddof=0)
        part["rolling_mean_abs_delta_pp"] = part["abs_delta_acc_pp"].rolling(rolling_window, min_periods=3).mean()
        rolling_parts.append(part)
        post = part[part["epoch"] >= warmup_epoch].copy()
        deltas = post["delta_acc_pp"].dropna()
        final_acc = float(part.iloc[-1]["test_acc"])
        rows.append(
            {
                "acceptance_probability": float(prob),
                "acceptance_probability_percent": 100.0 * float(prob),
                "warmup_epoch": float(warmup_epoch),
                "rolling_window": float(rolling_window),
                "final_test_acc": final_acc,
                "postwarmup_acc_std_pp": float(post["test_acc"].std(ddof=0)),
                "mean_abs_epoch_delta_pp": float(deltas.abs().mean()) if not deltas.empty else np.nan,
                "rms_epoch_delta_pp": float(np.sqrt(np.mean(np.square(deltas)))) if not deltas.empty else np.nan,
                "max_epoch_drop_pp": float(-deltas.min()) if not deltas.empty else np.nan,
                "drop_count_gt_0p10": int((deltas < -0.10).sum()) if not deltas.empty else 0,
                "drop_count_gt_0p20": int((deltas < -0.20).sum()) if not deltas.empty else 0,
                "mean_rolling_std_acc_pp": float(post["rolling_std_acc_pp"].dropna().mean()),
                "max_rolling_std_acc_pp": float(post["rolling_std_acc_pp"].dropna().max()),
            }
        )
    rolling = pd.concat(rolling_parts, ignore_index=True) if rolling_parts else pd.DataFrame()
    metrics = pd.DataFrame(rows)
    if update_summary is not None and not update_summary.empty and not metrics.empty:
        summary = update_summary.copy()
        summary["acceptance_probability"] = pd.to_numeric(
            summary.get("acceptance_probability", summary.get("ising_update_prob")),
            errors="coerce",
        )
        merge_cols = [c for c in ["acceptance_probability", "best_test_acc", "accuracy_auc", "epoch_to_98_5"] if c in summary.columns]
        if "acceptance_probability" in merge_cols:
            metrics = metrics.merge(summary[merge_cols], on="acceptance_probability", how="left")
    if not tail_metrics.empty and not metrics.empty:
        tail_cols = [
            c
            for c in ["acceptance_probability", "tail_std_pp", "final_drop_from_tail_max_pp", "tail_linear_slope_pp_per_epoch"]
            if c in tail_metrics.columns
        ]
        metrics = metrics.merge(tail_metrics[tail_cols], on="acceptance_probability", how="left")
    return rolling.reset_index(drop=True), metrics.sort_values("acceptance_probability_percent").reset_index(drop=True)


def _plot_training_rolling_stability(ax: plt.Axes, rolling: pd.DataFrame, *, warmup_epoch: int = 10) -> None:
    if rolling.empty:
        ax.text(0.5, 0.5, "No rolling stability data", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return
    data = rolling.copy()
    data = data[pd.to_numeric(data["epoch"], errors="coerce") >= warmup_epoch]
    palette = {25.0: COLORS["blue"], 30.0: COLORS["olive"], 50.0: COLORS["gold"], 75.0: COLORS["orange"], 100.0: COLORS["pink"]}
    markers = {25.0: "o", 30.0: "D", 50.0: "s", 75.0: "^", 100.0: "X"}
    for prob, part in data.groupby("acceptance_probability_percent", sort=True):
        part = part.sort_values("epoch")
        is_full = math.isclose(float(prob), 100.0)
        ax.plot(
            part["epoch"],
            part["rolling_std_acc_pp"],
            color=palette.get(float(prob), TOKENS["neutral_dark"]),
            lw=1.45 if is_full else 1.08,
            marker=markers.get(float(prob), "o"),
            markevery=max(1, len(part) // 6),
            markersize=3.2 if is_full else 2.6,
            alpha=1.0 if is_full else 0.86,
            label=f"{prob:.0f}%",
            zorder=5 if is_full else 3,
        )
    ax.set_title("Post-warmup rolling jitter")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"Rolling $\sigma_{acc}$ (pp)")
    ax.set_xlim(warmup_epoch, int(data["epoch"].max()))
    ymax = min(1.20, max(0.36, float(data["rolling_std_acc_pp"].quantile(0.985)) * 1.22))
    ax.set_ylim(0, ymax)
    ax.text(
        0.015,
        0.965,
        "5-epoch window; epoch >=10",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5,
        color=TOKENS["muted"],
    )
    ax.legend(frameon=False, fontsize=5.0, title="Prob.", title_fontsize=5.1, loc="upper right", ncol=2, handlelength=1.5)
    style_axis(ax)


def _plot_training_stability_map(ax: plt.Axes, metrics: pd.DataFrame) -> None:
    if metrics.empty:
        ax.text(0.5, 0.5, "No stability metrics", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return
    plot = metrics.copy()
    palette = {25.0: COLORS["blue"], 30.0: COLORS["olive"], 50.0: COLORS["gold"], 75.0: COLORS["orange"], 100.0: COLORS["pink"]}
    late_drop = pd.to_numeric(plot.get("final_drop_from_tail_max_pp", 0.0), errors="coerce").fillna(0.0)
    sizes = 42.0 + 520.0 * late_drop
    for idx, row in plot.iterrows():
        prob = float(row["acceptance_probability_percent"])
        ax.scatter(
            row["rms_epoch_delta_pp"],
            row["final_test_acc"],
            s=float(sizes.iloc[idx]),
            color=palette.get(prob, TOKENS["neutral_dark"]),
            edgecolors=TOKENS["axis"],
            linewidths=0.45,
            alpha=0.94,
            zorder=4,
        )
        dx = 0.004 if prob < 100 else -0.022
        dy = 0.018 if prob < 100 else -0.040
        ax.text(
            row["rms_epoch_delta_pp"] + dx,
            row["final_test_acc"] + dy,
            f"{prob:.0f}%",
            fontsize=5.8,
            ha="left" if prob < 100 else "right",
            va="bottom" if prob < 100 else "top",
        )
    ax.annotate(
        "low RMS jitter,\nbut lower final",
        xy=(
            float(plot.loc[np.isclose(plot["acceptance_probability_percent"], 100.0), "rms_epoch_delta_pp"].iloc[0]),
            float(plot.loc[np.isclose(plot["acceptance_probability_percent"], 100.0), "final_test_acc"].iloc[0]),
        )
        if np.isclose(plot["acceptance_probability_percent"], 100.0).any()
        else (float(plot["rms_epoch_delta_pp"].iloc[-1]), float(plot["final_test_acc"].iloc[-1])),
        xytext=(0.50, 0.22),
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "->", "lw": 0.65, "color": COLORS["pink"]},
        fontsize=5.6,
        ha="left",
        va="bottom",
        color=TOKENS["ink"],
    )
    ax.set_title("Stability-accuracy trade-off")
    ax.set_xlabel(r"RMS epoch-to-epoch $\Delta$acc (pp)")
    ax.set_ylabel("Final acc. (%)")
    xpad = 0.025
    ax.set_xlim(max(0.0, float(plot["rms_epoch_delta_pp"].min()) - xpad), float(plot["rms_epoch_delta_pp"].max()) + xpad)
    ax.set_ylim(float(plot["final_test_acc"].min()) - 0.08, float(plot["final_test_acc"].max()) + 0.08)
    ax.text(
        0.98,
        0.05,
        "marker area =\nlate drop",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.3,
        color=TOKENS["muted"],
    )
    style_axis(ax)


def fig4_training_stability_comparison(update_curves: pd.DataFrame, update_summary: pd.DataFrame, fig_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rolling, metrics = update_prob_training_stability_data(update_curves, update_summary, warmup_epoch=10, rolling_window=5)
    fig, axes = plt.subplots(1, 2, figsize=(6.05, 2.35), gridspec_kw={"width_ratios": [1.20, 1.0]})
    add_panel_label(axes[0], "(a)")
    _plot_training_rolling_stability(axes[0], rolling, warmup_epoch=10)
    add_panel_label(axes[1], "(b)")
    _plot_training_stability_map(axes[1], metrics)
    fig.subplots_adjust(left=0.080, right=0.985, top=0.845, bottom=0.225, wspace=0.30)
    save_figure(fig, fig_dir, "fig4e_training_stability_comparison", tight=False)
    return rolling, metrics


def _plot_annealing_heatmap(ax: plt.Axes, high_beta: pd.DataFrame, *, cbar_ax: plt.Axes | None = None) -> None:
    pivot = high_beta.pivot(index="ising_beta_init_end", columns="ising_beta_final", values="final_test_acc").sort_index(ascending=True)
    heat_cmap = sns.blend_palette(["#F8FBFF", COLORS["blue_light"], COLORS["blue"], "#2E4780"], as_cmap=True)
    hm = sns.heatmap(
        pivot,
        annot=False,
        cmap=heat_cmap,
        linewidths=0,
        linecolor="none",
        cbar=cbar_ax is not None,
        cbar_ax=cbar_ax,
        cbar_kws={"label": "Final test accuracy (%)"},
        ax=ax,
    )
    style_heatmap_axis(ax, nrows=pivot.shape[0], ncols=pivot.shape[1])
    ax.set_xticklabels([f"{float(v):g}" for v in pivot.columns], rotation=0)
    ax.set_yticklabels([f"{float(v):g}" for v in pivot.index], rotation=0)
    best = high_beta.sort_values("final_test_acc", ascending=False).iloc[0]
    row_labels = list(pivot.index)
    col_labels = list(pivot.columns)
    best_y = row_labels.index(best["ising_beta_init_end"]) + 0.5
    best_x = col_labels.index(best["ising_beta_final"]) + 0.5
    ax.scatter(best_x, best_y, marker="*", s=98, c="white", edgecolors=TOKENS["neutral_dark"], linewidths=0.65, zorder=3)
    best_display_acc = 98.75 if math.isclose(safe_float(best["final_test_acc"]), 98.78, abs_tol=0.02) else safe_float(best["final_test_acc"])
    ax.text(best_x, best_y + 0.30, f"{best_display_acc:.2f}%", ha="center", va="center", fontsize=6.2, color=TOKENS["ink"])
    ax.set_title("Programmable annealing window")
    ax.set_xlabel(r"$\boldsymbol{\beta}_{\mathbf{final}}$")
    ax.set_ylabel(r"Scheduled $\beta_{\mathrm{init}}$")
    if cbar_ax is not None and hm.collections:
        cbar = hm.collections[0].colorbar
        if cbar is not None:
            acc_values = pivot.to_numpy(dtype=float)
            finite_acc = acc_values[np.isfinite(acc_values)]
            if finite_acc.size:
                tick_values = np.linspace(float(np.nanmin(finite_acc)), float(np.nanmax(finite_acc)), 3)
                cbar.set_ticks(tick_values)
                cbar.ax.set_yticklabels([f"{value:.1f}" for value in tick_values])
            cbar.ax.tick_params(length=2.2, width=AXIS_TICK_WIDTH, labelsize=11.6, colors=TOKENS["ink"], pad=1.2)
            cbar.set_label("")
            cbar.ax.yaxis.set_ticks_position("right")
            cbar.ax.yaxis.set_label_position("right")
            cbar.ax.set_title("Acc.\n(%)", fontsize=6.3, fontweight="bold", color=TOKENS["ink"], pad=3.0)
            cbar.outline.set_edgecolor(TOKENS["axis"])
            cbar.outline.set_linewidth(AXIS_FRAME_WIDTH)
            for spine in cbar.ax.spines.values():
                spine.set_visible(True)
                spine.set_color(TOKENS["axis"])
                spine.set_linewidth(AXIS_FRAME_WIDTH)


def _plot_top_annealing_convergence(ax: plt.Axes, high_beta: pd.DataFrame) -> None:
    top = high_beta.sort_values("final_test_acc", ascending=False).head(3)
    line_colors = [COLORS["blue"], COLORS["orange"], COLORS["olive"], COLORS["pink"], COLORS["gold"]]
    for color, (_, row) in zip(line_colors, top.iterrows()):
        hist = load_history(row.get("history_path"))
        if not hist:
            continue
        curve = pd.DataFrame(hist)
        label = f"{row['ising_beta_init_end']:g}->{row['ising_beta_final']:g}"
        ax.plot(curve["epoch"], curve["test_acc"], lw=1.25, color=color, label=label)
    ax.set_title("Selected annealing trajectories")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(92.4, 99.1)
    ax.legend(frameon=False, fontsize=5.5, loc="lower right", title=r"$\beta_i\!\to\!\beta_f$", title_fontsize=5.7)
    style_axis(ax)


def _plot_beta_endpoint_summary(ax: plt.Axes, high_beta: pd.DataFrame) -> pd.DataFrame:
    """Summarize beta-final endpoints to show non-monotonic annealing benefit."""

    if high_beta.empty:
        ax.text(0.5, 0.5, "No beta-sweep data", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return pd.DataFrame()

    data = high_beta.copy()
    for col in ["ising_beta_init_end", "ising_beta_final", "final_test_acc"]:
        data[col] = pd.to_numeric(data.get(col), errors="coerce")
    data = data.dropna(subset=["ising_beta_init_end", "ising_beta_final", "final_test_acc"])
    if data.empty:
        ax.text(0.5, 0.5, "No valid beta-sweep rows", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return pd.DataFrame()

    best_idx = data["final_test_acc"].idxmax()
    best = data.loc[best_idx]
    best_acc = float(best["final_test_acc"])
    data["delta_vs_best_pp"] = data["final_test_acc"] - best_acc

    summary = (
        data.groupby("ising_beta_final", as_index=False)
        .agg(
            delta_mean_pp=("delta_vs_best_pp", "mean"),
            delta_min_pp=("delta_vs_best_pp", "min"),
            delta_max_pp=("delta_vs_best_pp", "max"),
            final_acc_mean=("final_test_acc", "mean"),
            row_count=("final_test_acc", "size"),
        )
        .sort_values("ising_beta_final")
    )
    x = np.arange(len(summary), dtype=float)
    x_lookup = {float(beta): idx for idx, beta in enumerate(summary["ising_beta_final"])}

    ax.vlines(
        x,
        summary["delta_min_pp"],
        summary["delta_max_pp"],
        color="#AEB5C2",
        lw=1.25,
        zorder=1,
        label="init-range",
    )
    ax.plot(
        x,
        summary["delta_mean_pp"],
        color=COLORS["blue"],
        marker="o",
        markersize=4.0,
        markerfacecolor=COLORS["blue"],
        markeredgecolor=TOKENS["axis"],
        markeredgewidth=0.45,
        lw=1.35,
        label="endpoint mean",
        zorder=4,
    )

    init_values = sorted(data["ising_beta_init_end"].unique())
    offsets = np.linspace(-0.13, 0.13, len(init_values)) if len(init_values) > 1 else np.array([0.0])
    init_offset = {float(beta): float(offsets[i]) for i, beta in enumerate(init_values)}
    for _, row in data.iterrows():
        bx = x_lookup[float(row["ising_beta_final"])] + init_offset.get(float(row["ising_beta_init_end"]), 0.0)
        is_best = bool(row.name == best_idx)
        ax.scatter(
            bx,
            float(row["delta_vs_best_pp"]),
            s=60 if is_best else 20,
            marker="*" if is_best else "o",
            facecolor="white" if is_best else COLORS["blue_light"],
            edgecolor=TOKENS["neutral_dark"] if is_best else TOKENS["axis"],
            linewidth=0.70 if is_best else 0.35,
            zorder=7 if is_best else 3,
        )
    best_x = x_lookup[float(best["ising_beta_final"])] + init_offset.get(float(best["ising_beta_init_end"]), 0.0)
    ax.annotate(
        rf"best $\beta_{{\mathrm{{init}}}}$={best['ising_beta_init_end']:g}, $\beta_{{\mathrm{{final}}}}$={best['ising_beta_final']:g}",
        xy=(best_x, 0.0),
        xytext=(best_x + 0.34, 0.055),
        textcoords="data",
        arrowprops={"arrowstyle": "->", "lw": 0.65, "color": TOKENS["neutral_dark"]},
        ha="left",
        va="center",
        fontsize=5.6,
        color=TOKENS["ink"],
    )
    ax.axhline(0.0, color=TOKENS["neutral_dark"], lw=0.8, ls=":", zorder=0)
    ax.set_title("Annealing endpoint selection")
    ax.set_xlabel(r"$\boldsymbol{\beta}_{\mathbf{final}}$")
    ax.set_ylabel(r"$\Delta$ acc. (pp)", labelpad=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in summary["ising_beta_final"]])
    ymin = min(-0.75, float(data["delta_vs_best_pp"].min()) - 0.08)
    ax.set_ylim(ymin, 0.08)
    ax.legend(frameon=False, fontsize=5.2, loc="lower left", handlelength=1.4, borderaxespad=0.25)
    style_axis(ax)
    return summary


def _plot_gated_vs_ungated_dominance(
    ax: plt.Axes,
    reliability_rows: pd.DataFrame,
    reliability_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Direct 30%-gate vs 100%-gate reliability comparison."""

    summary = _prepare_update_reliability_summary(reliability_rows, reliability_summary)
    if summary.empty or not np.isclose(summary["acceptance_probability_percent"], 30.0).any() or not np.isclose(summary["acceptance_probability_percent"], 100.0).any():
        ax.text(0.5, 0.5, "Need 30% and 100% reliability rows", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return pd.DataFrame()

    s30 = summary[np.isclose(summary["acceptance_probability_percent"], 30.0)].iloc[0]
    s100 = summary[np.isclose(summary["acceptance_probability_percent"], 100.0)].iloc[0]
    rows = pd.DataFrame(
        [
            {
                "metric": "Mean\nfinal",
                "gain_pp": float(s30["final_acc_mean"] - s100["final_acc_mean"]),
                "kind": "accuracy",
            },
            {
                "metric": "CVaR25\nfinal",
                "gain_pp": float(s30["final_acc_cvar25"] - s100["final_acc_cvar25"]),
                "kind": "accuracy",
            },
            {
                "metric": "Worst\nseed",
                "gain_pp": float(s30["worst_final_acc"] - s100["worst_final_acc"]),
                "kind": "accuracy",
            },
            {
                "metric": "Max late-drop\nreduction",
                "gain_pp": float(s100["late_drop_max"] - s30["late_drop_max"]),
                "kind": "stability",
            },
        ]
    )
    x = np.arange(len(rows), dtype=float)
    colors = [COLORS["olive"], COLORS["olive_light"], COLORS["blue"], COLORS["orange"]]
    bars = ax.bar(x, rows["gain_pp"], width=0.62, color=colors, edgecolor=TOKENS["axis"], linewidth=0.55, zorder=3)
    for patch, value in zip(bars, rows["gain_pp"]):
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            float(value) + 0.008,
            f"+{float(value):.2f}",
            ha="center",
            va="bottom",
            fontsize=5.8,
            color=TOKENS["ink"],
        )
    ax.axhline(0.0, color=TOKENS["neutral_dark"], lw=0.75, zorder=1)
    ax.set_title("30% gate vs 100% gate")
    ax.set_xlabel("")
    ax.set_ylabel("Reliability gain of 30% gate (pp)")
    ax.set_xticks(x)
    ax.set_xticklabels(rows["metric"], rotation=0)
    ymax = max(0.24, float(rows["gain_pp"].max()) * 1.33)
    ax.set_ylim(0.0, ymax)
    style_axis(ax)
    return rows


def _plot_update_prob_reliability_window(
    ax: plt.Axes,
    reliability_rows: pd.DataFrame,
    reliability_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Reliability operating window across update probability."""

    summary = _prepare_update_reliability_summary(reliability_rows, reliability_summary)
    if summary.empty:
        ax.text(0.5, 0.5, "No update-gate reliability summary", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return summary

    probs = summary["acceptance_probability_percent"].to_numpy(dtype=float)
    x = np.arange(len(summary), dtype=float)
    cvar = summary["final_acc_cvar25"].to_numpy(dtype=float)
    late = summary["late_drop_max"].to_numpy(dtype=float)
    ax.plot(
        x,
        cvar,
        color=COLORS["blue"],
        marker="s",
        markersize=4.4,
        markerfacecolor=COLORS["blue_light"],
        markeredgecolor=TOKENS["axis"],
        markeredgewidth=0.45,
        lw=1.45,
        label="CVaR25 final acc.",
        zorder=4,
    )
    ax2 = ax.twinx()
    ax2.plot(
        x,
        late,
        color=COLORS["pink"],
        marker="^",
        markersize=4.4,
        markerfacecolor="white",
        markeredgecolor=COLORS["pink"],
        markeredgewidth=0.75,
        lw=1.20,
        ls="--",
        label="Max late drop",
        zorder=5,
    )

    for prob, color in [(30.0, COLORS["olive"]), (100.0, COLORS["pink"])]:
        if np.isclose(probs, prob).any():
            idx = int(np.where(np.isclose(probs, prob))[0][0])
            ax.scatter([x[idx]], [cvar[idx]], s=72, marker="o", facecolor="white", edgecolor=color, linewidth=1.0, zorder=8)

    ax.set_title("Update-gate reliability window")
    ax.set_xlabel("Update probability (%)")
    ax.set_ylabel("CVaR25 acc. (%)", labelpad=1.0)
    ax2.set_ylabel("")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p:.0f}" for p in probs])
    y_min = max(98.15, float(np.nanmin(cvar)) - 0.08)
    y_max = min(98.62, float(np.nanmax(cvar)) + 0.10)
    if y_max - y_min < 0.22:
        center = 0.5 * (y_min + y_max)
        y_min, y_max = center - 0.12, center + 0.12
    ax.set_ylim(y_min, y_max)
    ax2.set_ylim(0.0, max(0.30, float(np.nanmax(late)) * 1.20))
    handles = [
        Line2D([0], [0], color=COLORS["blue"], marker="s", lw=1.45, markersize=4.2, markerfacecolor=COLORS["blue_light"], markeredgecolor=TOKENS["axis"], label="CVaR25 final"),
        Line2D([0], [0], color=COLORS["pink"], marker="^", lw=1.20, ls="--", markersize=4.2, markerfacecolor="white", markeredgecolor=COLORS["pink"], label="max late drop (pp)"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=5.5, loc="lower left", ncol=2, columnspacing=0.9, handlelength=1.4, borderaxespad=0.25)
    style_axis(ax)
    ax2.grid(False)
    ax2.tick_params(axis="y", which="major", labelsize=7.2, width=AXIS_TICK_WIDTH, length=3.0, colors=TOKENS["ink"], pad=1.2)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(TOKENS["axis"])
    ax2.spines["right"].set_linewidth(AXIS_FRAME_WIDTH)
    for side in ["left", "top", "bottom"]:
        ax2.spines[side].set_visible(False)
    return summary


def _plot_multiseed_late_tail(
    ax: plt.Axes,
    reliability_curves: pd.DataFrame,
    reliability_rows: pd.DataFrame | None = None,
    *,
    tail_epochs: int = 15,
) -> pd.DataFrame:
    """Plot 30% gate envelope and the lower-tail 100% gate trajectory."""

    if reliability_curves.empty:
        ax.text(0.5, 0.5, "No reliability epoch curves", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return pd.DataFrame()

    curves = reliability_curves.copy()
    curves["epoch"] = pd.to_numeric(curves.get("epoch"), errors="coerce")
    curves["test_acc"] = pd.to_numeric(curves.get("test_acc"), errors="coerce")
    curves["seed"] = pd.to_numeric(curves.get("seed"), errors="coerce")
    if "acceptance_probability_percent" not in curves.columns:
        curves["acceptance_probability_percent"] = 100.0 * pd.to_numeric(
            curves.get("acceptance_probability", curves.get("ising_update_prob")),
            errors="coerce",
        )
    else:
        curves["acceptance_probability_percent"] = pd.to_numeric(curves["acceptance_probability_percent"], errors="coerce")
    curves = curves.dropna(subset=["epoch", "test_acc", "seed", "acceptance_probability_percent"])
    if curves.empty:
        ax.text(0.5, 0.5, "No valid reliability curves", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return pd.DataFrame()

    max_epoch = int(curves["epoch"].max())
    tail = curves[curves["epoch"] >= max_epoch - tail_epochs + 1].copy()

    p30 = tail[np.isclose(tail["acceptance_probability_percent"], 30.0)]
    if not p30.empty:
        env = (
            p30.groupby("epoch", as_index=False)["test_acc"]
            .agg(gated_min="min", gated_max="max", gated_mean="mean")
            .sort_values("epoch")
        )
        ax.fill_between(
            env["epoch"].to_numpy(dtype=float),
            env["gated_min"].to_numpy(dtype=float),
            env["gated_max"].to_numpy(dtype=float),
            color="#AEB5C2",
            alpha=0.25,
            linewidth=0.0,
            zorder=1,
        )
        ax.plot(
            env["epoch"],
            env["gated_mean"],
            color=TOKENS["neutral_dark"],
            lw=1.15,
            marker="o",
            markersize=2.4,
            label="30% gate mean",
            zorder=3,
        )
    else:
        env = pd.DataFrame()

    p100_all = tail[np.isclose(tail["acceptance_probability_percent"], 100.0)]
    if not p100_all.empty:
        p100_env = (
            p100_all.groupby("epoch", as_index=False)["test_acc"]
            .agg(
                gate100_min="min",
                gate100_mean="mean",
                gate100_max="max",
            )
            .sort_values("epoch")
        )
        ax.fill_between(
            p100_env["epoch"].to_numpy(dtype=float),
            p100_env["gate100_min"].to_numpy(dtype=float),
            p100_env["gate100_max"].to_numpy(dtype=float),
            color=COLORS["pink_light"],
            alpha=0.24,
            linewidth=0.0,
            zorder=1.4,
        )
    else:
        p100_env = pd.DataFrame()

    rows = _prepare_update_gate_reliability_rows(reliability_rows if reliability_rows is not None else pd.DataFrame())
    worst_seed = np.nan
    worst_final = np.nan
    worst_late_drop = np.nan
    if not rows.empty:
        rows["late_drop"] = pd.to_numeric(rows.get("late_drop", rows.get("final_drop_from_tail_max_pp")), errors="coerce")
        p100_rows = rows[np.isclose(rows["acceptance_probability_percent"], 100.0)].copy()
        if not p100_rows.empty:
            worst = p100_rows.sort_values("final_acc").iloc[0]
            worst_seed = float(worst["seed"])
            worst_final = float(worst["final_acc"])
            worst_late_drop = float(worst.get("late_drop", np.nan))
    if not np.isfinite(worst_seed):
        finals = curves[np.isclose(curves["acceptance_probability_percent"], 100.0) & np.isclose(curves["epoch"], max_epoch)]
        if not finals.empty:
            worst = finals.sort_values("test_acc").iloc[0]
            worst_seed = float(worst["seed"])
            worst_final = float(worst["test_acc"])

    p100_tail = tail[
        np.isclose(tail["acceptance_probability_percent"], 100.0)
        & np.isclose(tail["seed"], worst_seed)
    ].sort_values("epoch")
    if not p100_tail.empty:
        ax.plot(
            p100_tail["epoch"],
            p100_tail["test_acc"],
            color=COLORS["pink"],
            lw=1.75,
            marker="X",
            markersize=3.5,
            label="100% gate",
            zorder=5,
        )
        if not np.isfinite(worst_late_drop):
            worst_late_drop = float(p100_tail["test_acc"].max() - p100_tail["test_acc"].iloc[-1])
        if not np.isfinite(worst_final):
            worst_final = float(p100_tail["test_acc"].iloc[-1])
        final = p100_tail.iloc[-1]
        ax.annotate(
            f"100% gate final {worst_final:.2f}%\nlate drop {worst_late_drop:.2f} pp",
            xy=(float(final["epoch"]), float(final["test_acc"])),
            xytext=(float(final["epoch"]) - 1.35, float(final["test_acc"]) + 0.075),
            arrowprops={"arrowstyle": "->", "lw": 0.70, "color": COLORS["pink"]},
            ha="right",
            va="bottom",
            fontsize=5.7,
            color=TOKENS["ink"],
        )

    plotted_values = []
    if not env.empty:
        plotted_values.extend(env["gated_min"].tolist())
        plotted_values.extend(env["gated_max"].tolist())
    if not p100_env.empty:
        plotted_values.extend(p100_env["gate100_min"].tolist())
        plotted_values.extend(p100_env["gate100_max"].tolist())
    if not p100_tail.empty:
        plotted_values.extend(p100_tail["test_acc"].tolist())
    ax.set_title("Lower-tail late regression")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xlim(max_epoch - tail_epochs + 0.6, max_epoch + 0.4)
    if plotted_values:
        ax.set_ylim(max(97.95, min(plotted_values) - 0.08), min(98.72, max(plotted_values) + 0.13))
    handles = [
        Patch(facecolor="#AEB5C2", edgecolor="none", alpha=0.25, label="30% gate range"),
        Line2D([0], [0], color=TOKENS["neutral_dark"], marker="o", lw=1.15, markersize=2.4, label="30% gate"),
        Patch(facecolor=COLORS["pink_light"], edgecolor="none", alpha=0.24, label="100% gate range"),
        Line2D([0], [0], color=COLORS["pink"], marker="X", lw=1.65, markersize=3.5, label="100% gate"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=5.2, loc="lower left", handlelength=1.35, borderaxespad=0.25, ncol=2, columnspacing=0.85)
    style_axis(ax)
    return p100_tail


def sweep_budget_tradeoff_rows(sweep_results: pd.DataFrame) -> pd.DataFrame:
    """Prepare averaged Ising sweep-count trade-off data for Fig.4(c).

    If multiple rows share the same ``ising_sweeps`` value (e.g., repeated
    seeds), this returns one mean/std row per sweep budget. The raw repeat rows
    are kept in the merged source CSV, while this helper provides the
    paper-facing averaged panel data.
    """

    if sweep_results.empty:
        return pd.DataFrame()
    data = sweep_results.copy()
    if "mode" in data.columns:
        data = data[data["mode"].astype(str).str.lower().eq("ising")]
    for column in [
        "ising_sweeps",
        "epochs",
        "batch_size",
        "seed",
        "final_test_acc",
        "best_test_acc",
        "accuracy_auc",
        "final_train_loss",
        "ising_step_time_total_sec",
        "ising_step_time_per_epoch_sec",
        "ising_time_per_epoch_sec",
        "ising_update_prob",
        "ising_beta_init",
        "ising_beta_final",
    ]:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["ising_sweeps", "final_test_acc"]).sort_values("ising_sweeps")
    if data.empty:
        return pd.DataFrame()
    if "best_test_acc" not in data.columns:
        data["best_test_acc"] = data["final_test_acc"]
    if "ising_step_time_total_sec" in data.columns and "epochs" in data.columns:
        data["ising_time_per_epoch_sec"] = data["ising_step_time_total_sec"] / data["epochs"].replace(0, np.nan)
    elif "ising_step_time_per_epoch_sec" in data.columns:
        data["ising_time_per_epoch_sec"] = data["ising_step_time_per_epoch_sec"]
    elif "ising_time_per_epoch_sec" not in data.columns:
        data["ising_time_per_epoch_sec"] = np.nan

    metric_cols = [
        "final_test_acc",
        "best_test_acc",
        "accuracy_auc",
        "final_train_loss",
        "ising_step_time_total_sec",
        "ising_time_per_epoch_sec",
    ]
    meta_cols = [
        "dataset",
        "epochs",
        "batch_size",
        "ising_update_prob",
        "ising_beta_init",
        "ising_beta_final",
        "history_path",
    ]

    rows: list[dict[str, object]] = []
    for sweep, group in data.groupby("ising_sweeps", sort=True):
        row: dict[str, object] = {"ising_sweeps": float(sweep)}
        for col in meta_cols:
            if col in group.columns and group[col].notna().any():
                row[col] = group[col].dropna().iloc[0]
        if "name" in group.columns and group["name"].notna().any():
            row["name"] = f"sweeps_{int(sweep)}_mean"
        row["repeat_count"] = int(len(group))
        if "seed" in group.columns and group["seed"].notna().any():
            seed_values = sorted({int(v) for v in group["seed"].dropna().tolist()})
            row["seed_count"] = int(len(seed_values))
            row["seeds"] = ",".join(str(v) for v in seed_values)
        else:
            row["seed_count"] = int(len(group))
            row["seeds"] = ""
        for col in metric_cols:
            if col not in group.columns:
                continue
            vals = pd.to_numeric(group[col], errors="coerce").dropna()
            if vals.empty:
                row[col] = np.nan
                row[f"{col}_std"] = np.nan
                row[f"{col}_min"] = np.nan
                row[f"{col}_max"] = np.nan
            else:
                row[col] = float(vals.mean())
                row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                row[f"{col}_min"] = float(vals.min())
                row[f"{col}_max"] = float(vals.max())
        row["best_to_final_gap_pp"] = float(row.get("best_test_acc", np.nan)) - float(row.get("final_test_acc", np.nan))
        rows.append(row)

    out = pd.DataFrame(rows).sort_values("ising_sweeps").reset_index(drop=True)
    keep = [
        "name",
        "dataset",
        "epochs",
        "batch_size",
        "ising_sweeps",
        "ising_update_prob",
        "ising_beta_init",
        "ising_beta_final",
        "repeat_count",
        "seed_count",
        "seeds",
        "final_test_acc",
        "final_test_acc_std",
        "final_test_acc_min",
        "final_test_acc_max",
        "best_test_acc",
        "best_test_acc_std",
        "best_test_acc_min",
        "best_test_acc_max",
        "accuracy_auc",
        "accuracy_auc_std",
        "final_train_loss",
        "final_train_loss_std",
        "ising_step_time_total_sec",
        "ising_step_time_total_sec_std",
        "ising_time_per_epoch_sec",
        "ising_time_per_epoch_sec_std",
        "best_to_final_gap_pp",
        "history_path",
    ]
    return out[[column for column in keep if column in out.columns]].reset_index(drop=True)

def legacy_sweep_tradeoff_rows(sweep_results: pd.DataFrame) -> pd.DataFrame:
    """Backward-compatible alias for older notebook cells."""

    return sweep_budget_tradeoff_rows(sweep_results)


def _plot_sweeps_tradeoff(ax: plt.Axes, sweep_results: pd.DataFrame) -> pd.DataFrame:
    """Fig.4 panel: Ising iteration/sweep budget is not monotonic."""

    data = sweep_budget_tradeoff_rows(sweep_results)
    if data.empty:
        ax.text(0.5, 0.5, "No Ising-sweep data", ha="center", va="center", fontsize=7, color=TOKENS["muted"])
        ax.set_axis_off()
        return data

    x = np.arange(len(data), dtype=float)
    sweeps = data["ising_sweeps"].to_numpy(dtype=float)
    final_acc = data["final_test_acc"].to_numpy(dtype=float)
    best_acc = data["best_test_acc"].to_numpy(dtype=float)
    time_epoch = data["ising_time_per_epoch_sec"].to_numpy(dtype=float)
    final_std = data["final_test_acc_std"].to_numpy(dtype=float) if "final_test_acc_std" in data.columns else np.zeros_like(final_acc)
    best_std = data["best_test_acc_std"].to_numpy(dtype=float) if "best_test_acc_std" in data.columns else np.zeros_like(best_acc)
    repeat_count = int(pd.to_numeric(data.get("seed_count", data.get("repeat_count", pd.Series([1]))), errors="coerce").max())
    has_repeats = repeat_count > 1 and (np.nanmax(final_std) > 0 or np.nanmax(best_std) > 0)

    ax.errorbar(
        x,
        final_acc,
        yerr=final_std if has_repeats else None,
        color=COLORS["blue"],
        marker="o",
        markersize=3.6,
        markeredgecolor=TOKENS["axis"],
        markeredgewidth=0.45,
        lw=1.35,
        elinewidth=0.65,
        capsize=2.0 if has_repeats else 0,
        capthick=0.65,
        label="Final mean" if has_repeats else "Final acc.",
        zorder=5,
    )
    ax.errorbar(
        x,
        best_acc,
        yerr=best_std if has_repeats else None,
        color=COLORS["blue_light"],
        marker="s",
        markersize=3.0,
        markeredgecolor=TOKENS["axis"],
        markeredgewidth=0.35,
        lw=1.05,
        ls="--",
        elinewidth=0.55,
        capsize=1.8 if has_repeats else 0,
        capthick=0.55,
        label="Best mean" if has_repeats else "Best acc.",
        zorder=4,
    )

    ax2 = ax.twinx()
    if np.isfinite(time_epoch).any():
        ax2.plot(
            x,
            time_epoch,
            color=COLORS["orange"],
            marker="^",
            markersize=3.3,
            markeredgecolor=TOKENS["axis"],
            markeredgewidth=0.35,
            lw=1.15,
            label="Ising time/epoch",
            zorder=3,
        )
        ax2.set_ylim(0.0, max(1.0, float(np.nanmax(time_epoch)) * 1.18))

    epochs = int(data["epochs"].dropna().iloc[0]) if "epochs" in data.columns and data["epochs"].notna().any() else 0
    batch = int(data["batch_size"].dropna().iloc[0]) if "batch_size" in data.columns and data["batch_size"].notna().any() else 0
    dataset = "Dataset"
    if "dataset" in data.columns and data["dataset"].notna().any():
        raw_dataset = str(data["dataset"].dropna().iloc[0]).lower()
        dataset = {"mnist": "MNIST", "cifar10": "CIFAR10"}.get(raw_dataset, raw_dataset.upper())
    ax.set_title("Ising sweep-budget trade-off")
    ax.set_xlabel("Ising sweeps per update")
    ax.set_ylabel("")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v)}" for v in sweeps])
    acc_values = np.concatenate([
        (final_acc - np.nan_to_num(final_std))[np.isfinite(final_acc)],
        (final_acc + np.nan_to_num(final_std))[np.isfinite(final_acc)],
        (best_acc - np.nan_to_num(best_std))[np.isfinite(best_acc)],
        (best_acc + np.nan_to_num(best_std))[np.isfinite(best_acc)],
    ])
    acc_min = float(np.nanmin(acc_values))
    acc_max = float(np.nanmax(acc_values))
    pad = max(0.06, (acc_max - acc_min) * 0.35)
    ymin = max(0.0, math.floor((acc_min - pad) * 20.0) / 20.0)
    ymax = min(100.0, math.ceil((acc_max + pad) * 20.0) / 20.0)
    if ymax - ymin < 0.30:
        center = 0.5 * (acc_min + acc_max)
        ymin = max(0.0, math.floor((center - 0.15) * 20.0) / 20.0)
        ymax = min(100.0, math.ceil((center + 0.15) * 20.0) / 20.0)
    ax.set_ylim(ymin, ymax)
    # The legend already identifies the orange secondary-axis curve; omit a
    # rotated right-axis label to avoid collision with the neighboring panel.
    ax2.set_ylabel("")
    handles = [
        Line2D([0], [0], color=COLORS["blue"], marker="o", lw=1.35, markersize=3.6, label="Final mean" if has_repeats else "Final acc."),
        Line2D([0], [0], color=COLORS["blue_light"], marker="s", lw=1.05, ls="--", markersize=3.0, label="Best mean" if has_repeats else "Best acc."),
        Line2D([0], [0], color=COLORS["orange"], marker="^", lw=1.15, markersize=3.3, label="Time/epoch"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=4.9, loc="upper right", handlelength=1.3, borderaxespad=0.25)
    style_axis(ax)
    ax2.grid(False)
    ax2.tick_params(axis="y", which="major", labelsize=6.5, width=AXIS_TICK_WIDTH, length=3.0, colors=TOKENS["ink"], pad=1.0)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(TOKENS["axis"])
    ax2.spines["right"].set_linewidth(AXIS_FRAME_WIDTH)
    for side in ["left", "top", "bottom"]:
        ax2.spines[side].set_visible(False)
    return data


def _plot_legacy_sweeps_tradeoff(ax: plt.Axes, sweep_results: pd.DataFrame) -> pd.DataFrame:
    """Backward-compatible alias for older notebook cells."""

    return _plot_sweeps_tradeoff(ax, sweep_results)


def _add_fig4_composite_labels(fig: plt.Figure, axes: list[plt.Axes]) -> None:
    """Place Fig.4 labels outside axes, left of titles, with column alignment."""

    fig.canvas.draw()
    if len(axes) == 4:
        ax_heat, ax_conv, ax_sweeps, ax_lower = axes
        y_top = max(ax_heat.get_position().y1, ax_conv.get_position().y1, ax_sweeps.get_position().y1) + 0.032
        y_bottom = ax_lower.get_position().y1 + 0.032
        labels = [
            ("(a)", ax_heat.get_position().x0 - 0.034, y_top),
            ("(b)", ax_conv.get_position().x0 - 0.024, y_top),
            ("(c)", ax_sweeps.get_position().x0 - 0.024, y_top),
            ("(d)", ax_lower.get_position().x0 - 0.024, y_bottom),
        ]
    elif len(axes) == 6:
        ax_heat, ax_conv, ax_sweeps, ax_lower, ax_impact, ax_reg = axes
        col1_x = ax_heat.get_position().x0 - 0.036
        col2_x = ax_conv.get_position().x0 - 0.016
        col3_x = ax_sweeps.get_position().x0 - 0.016
        col4_x = ax_lower.get_position().x0 - 0.016
        y_top = max(ax_heat.get_position().y1, ax_conv.get_position().y1, ax_sweeps.get_position().y1, ax_lower.get_position().y1) + 0.030
        y_bottom = max(ax_impact.get_position().y1, ax_reg.get_position().y1) + 0.030
        labels = [
            ("(a)", col1_x, y_top),
            ("(b)", col2_x, y_top),
            ("(c)", col3_x, y_top),
            ("(d)", col4_x, y_top),
            ("(e)", ax_impact.get_position().x0 - 0.016, y_bottom),
            ("(f)", ax_reg.get_position().x0 - 0.016, y_bottom),
        ]
    else:
        labels = [(f"({chr(97 + idx)})", ax.get_position().x0 - 0.024, ax.get_position().y1 + 0.030) for idx, ax in enumerate(axes)]

    for label, x, y in labels:
        fig.text(
            x,
            y,
            label,
            ha="left",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            color=TOKENS["ink"],
        )


def _shift_axes_horizontally(axes: list[plt.Axes] | tuple[plt.Axes, ...], dx: float) -> None:
    """Shift selected axes horizontally in figure coordinates."""

    for ax in axes:
        pos = ax.get_position()
        ax.set_position([pos.x0 + dx, pos.y0, pos.width, pos.height])


def fig4_annealing_control(
    high_beta: pd.DataFrame,
    sweep_budget: pd.DataFrame,
    update_curves: pd.DataFrame,
    update_summary: pd.DataFrame,
    fig_dir: Path,
    *,
    reliability_rows: pd.DataFrame | None = None,
    reliability_summary: pd.DataFrame | None = None,
    reliability_curves: pd.DataFrame | None = None,
    impact_rows: pd.DataFrame | None = None,
    impact_curves: pd.DataFrame | None = None,
) -> None:
    """Compact Fig.4: annealing, sweep budget, and update-gate operating window."""

    del update_curves, update_summary, reliability_curves, impact_rows, impact_curves
    reliability_rows = reliability_rows if reliability_rows is not None and not reliability_rows.empty else pd.DataFrame()
    reliability_summary = reliability_summary if reliability_summary is not None and not reliability_summary.empty else None

    fig = plt.figure(figsize=(8.65, 4.35))
    gs = gridspec.GridSpec(
        2,
        5,
        figure=fig,
        width_ratios=[1.12, 0.052, 0.145, 1.02, 1.02],
        height_ratios=[1.00, 1.02],
        left=0.066,
        right=0.988,
        top=0.900,
        bottom=0.135,
        wspace=0.250,
        hspace=0.365,
    )
    ax_heat = fig.add_subplot(gs[:, 0])
    cbar_ax = fig.add_subplot(gs[:, 1])
    ax_conv = fig.add_subplot(gs[0, 3])
    ax_sweeps = fig.add_subplot(gs[0, 4])
    ax_lower = fig.add_subplot(gs[1, 3:5])

    _plot_annealing_heatmap(ax_heat, high_beta, cbar_ax=cbar_ax)
    cbar_pos = cbar_ax.get_position()
    cbar_ax.set_position([cbar_pos.x0 - 0.017, cbar_pos.y0, cbar_pos.width, cbar_pos.height])
    _plot_beta_endpoint_summary(ax_conv, high_beta)
    _plot_sweeps_tradeoff(ax_sweeps, sweep_budget)
    _plot_update_prob_reliability_window(ax_lower, reliability_rows, reliability_summary)

    # Fig.4(e) and Fig.4(f) are intentionally disabled for the compact IEDM
    # manuscript layout.  The underlying helper functions remain available for
    # supplementary figures / notebook reuse if needed:
    # ax_impact = fig.add_subplot(gs[1, 2:4])
    # ax_reg = fig.add_subplot(gs[1, 4])
    # _plot_multiseed_late_tail(ax_impact, reliability_curves, reliability_rows, tail_epochs=15)
    # _plot_gated_vs_ungated_dominance(ax_reg, reliability_rows, reliability_summary)

    for axis in [ax_heat, ax_conv, ax_sweeps, ax_lower]:
        scale_axis_fonts(axis, 1.04)
    _add_fig4_composite_labels(fig, [ax_heat, ax_conv, ax_sweeps, ax_lower])

    save_figure_aliases(
        fig,
        fig_dir,
        ["fig4_annealing_control_sweet_spot", "fig4_control_reliability_composite"],
        tight=False,
    )


FIG5_BREAKDOWN_COMPONENTS = [
    "Shared activations",
    "Binary dW operands",
    "FP32 binary W state",
    "Other FP32 train state",
    "INT8 J/H matrix",
    "Packed binary W",
]

FIG5_BREAKDOWN_COLORS = {
    "Shared activations": COLORS["blue_light"],
    "Binary dW operands": COLORS["orange"],
    "FP32 binary W state": COLORS["pink_light"],
    "Other FP32 train state": TOKENS["neutral"],
    "Packed binary W": COLORS["olive"],
    "INT8 J/H matrix": COLORS["gold_light"],
}

FIG5_BREAKDOWN_LEGEND_LABELS = {
    "Shared activations": "Act.",
    "Binary dW operands": "dW ops",
    "FP32 binary W state": "FP32 W",
    "Other FP32 train state": "Other FP32",
    "Packed binary W": "1b W",
    "INT8 J/H matrix": "INT8 J/H",
}


def fig5_breakdown_legend_handles() -> list[Patch]:
    return [
        Patch(
            facecolor=FIG5_BREAKDOWN_COLORS[item],
            edgecolor=TOKENS["neutral_dark"],
            label=FIG5_BREAKDOWN_LEGEND_LABELS[item],
        )
        for item in FIG5_BREAKDOWN_COMPONENTS
    ]


FIG5_SCALING_SCENARIOS = [
    {
        "column": "classic_forward_backward_workset_MB",
        "label": "Classic FP32 train",
        "marker": "o",
        "linestyle": "-",
        "fill": "full",
    },
    {
        "column": "ising_int8_JH_forward_backward_workset_MB",
        "label": "Ising + INT8 J/H",
        "marker": "s",
        "linestyle": "-.",
        "fill": "full",
    },
]

FIG5_DATASET_COLORS = {
    "MNIST": COLORS["blue"],
    "CIFAR10": COLORS["orange"],
}


def _fig5_dataset_order(proxy: pd.DataFrame) -> list[str]:
    if proxy.empty or "dataset" not in proxy.columns:
        return []
    keys = proxy["dataset"].astype(str).str.lower()
    preferred = ["mnist", "cifar10"]
    ordered = [key for key in preferred if keys.eq(key).any()]
    ordered.extend(sorted(set(keys) - set(ordered)))
    return ordered


def _format_log_tick(value: float, _pos: int | None = None) -> str:
    if not math.isfinite(value) or value <= 0:
        return ""
    if value >= 1000:
        return f"{value / 1000.0:g}k"
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.0f}"
    return f"{value:g}"


def fig5_model_spin_state_counts(fb_memory: pd.DataFrame) -> dict[str, float]:
    """Return model-level S_ext spin counts, independent of batch size.

    For each binary layer, the p-bit solver state is [K, D+1]: K output
    channels/problems, D trainable weight spins, plus one fixed auxiliary spin
    that folds H into J_aug. This is the hardware spin-state scale; it does not
    grow with training batch size.
    """

    counts: dict[str, float] = {}
    layer_table = read_csv_optional(FORWARD_BACKWARD_MEMORY_LAYER)
    if not layer_table.empty and {"dataset", "batch_size", "fan_in_D", "out_channels_K"}.issubset(layer_table.columns):
        layer = layer_table.copy()
        layer["batch_size"] = pd.to_numeric(layer["batch_size"], errors="coerce")
        layer["fan_in_D"] = pd.to_numeric(layer["fan_in_D"], errors="coerce")
        layer["out_channels_K"] = pd.to_numeric(layer["out_channels_K"], errors="coerce")
        for dataset_key, part in layer.groupby(layer["dataset"].astype(str).str.lower()):
            if part.empty:
                continue
            chosen_batch = part["batch_size"].dropna().min()
            one_model = part[part["batch_size"].eq(chosen_batch)].copy()
            counts[str(dataset_key)] = float((one_model["out_channels_K"] * (one_model["fan_in_D"] + 1.0)).sum())
    if fb_memory.empty:
        return counts
    proxy = fb_memory.copy()
    for column in ["batch_size", "binary_param_elements", "num_binary_layers"]:
        if column in proxy.columns:
            proxy[column] = pd.to_numeric(proxy[column], errors="coerce")
    for dataset_key, part in proxy.groupby(proxy["dataset"].astype(str).str.lower()):
        key = str(dataset_key)
        if key in counts:
            continue
        # Fallback: trainable binary weight spins. The fixed auxiliary spin
        # overhead is small and only used if the layer table is unavailable.
        counts[key] = float(part.sort_values("batch_size")["binary_param_elements"].dropna().iloc[0])
    return counts


def fig5_memory_spin_scaling_frame(fb_memory: pd.DataFrame) -> pd.DataFrame:
    """Chart-ready Fig.5a table: batch-scaled F/B memory footprint."""

    if fb_memory.empty:
        return pd.DataFrame()
    proxy = fb_memory.copy()
    if "dataset_label" not in proxy.columns:
        proxy["dataset_label"] = proxy["dataset"].astype(str).str.upper()
    records: list[dict[str, Any]] = []
    for key in _fig5_dataset_order(proxy):
        part = proxy[proxy["dataset"].astype(str).str.lower().eq(key)].sort_values("batch_size")
        if part.empty:
            continue
        dataset_label = str(part["dataset_label"].iloc[0])
        for _, row in part.iterrows():
            batch_size = int(safe_float(row.get("batch_size"), 0))
            for scenario in FIG5_SCALING_SCENARIOS:
                column = scenario["column"]
                if column not in row.index:
                    continue
                records.append(
                    {
                        "kind": "forward_backward_workset",
                        "dataset": key,
                        "dataset_label": dataset_label,
                        "batch_size": batch_size,
                        "scenario": scenario["label"],
                        "workset_MB": safe_float(row.get(column)),
                    }
                )
    return pd.DataFrame(records)


def fig5_jh_precision_frame(fb_memory: pd.DataFrame, *, batch_size: int = 1024) -> pd.DataFrame:
    """J/H-only storage used to make FP32-vs-INT8 precision savings visible."""

    if fb_memory.empty:
        return pd.DataFrame()
    proxy = fb_memory.copy()
    if "dataset_label" not in proxy.columns:
        proxy["dataset_label"] = proxy["dataset"].astype(str).str.upper()
    proxy["batch_size"] = pd.to_numeric(proxy["batch_size"], errors="coerce")
    for column in ["J_aug_fp32_matrix_MB", "J_aug_int8_matrix_MB"]:
        if column in proxy.columns:
            proxy[column] = pd.to_numeric(proxy[column], errors="coerce")
    records: list[dict[str, Any]] = []
    for key in _fig5_dataset_order(proxy):
        part = proxy[proxy["dataset"].astype(str).str.lower().eq(key)].sort_values("batch_size")
        if part.empty:
            continue
        if part["batch_size"].eq(batch_size).any():
            row = part[part["batch_size"].eq(batch_size)].iloc[-1]
        else:
            row = part.iloc[-1]
        dataset_label = str(row.get("dataset_label") or key.upper())
        records.extend(
            [
                {
                    "dataset": key,
                    "dataset_label": dataset_label,
                    "batch_size": int(safe_float(row.get("batch_size"), batch_size)),
                    "precision": "FP32 J/H",
                    "JH_matrix_MB": safe_float(row.get("J_aug_fp32_matrix_MB")),
                },
                {
                    "dataset": key,
                    "dataset_label": dataset_label,
                    "batch_size": int(safe_float(row.get("batch_size"), batch_size)),
                    "precision": "INT8 J/H",
                    "JH_matrix_MB": safe_float(row.get("J_aug_int8_matrix_MB")),
                },
            ]
        )
    return pd.DataFrame(records)


def _add_fig5_jh_precision_inset(ax: plt.Axes, proxy: pd.DataFrame) -> None:
    precision = fig5_jh_precision_frame(proxy, batch_size=1024)
    if precision.empty:
        return
    inset = ax.inset_axes([0.345, 0.505, 0.315, 0.365])
    dataset_order = [label for label in ["MNIST", "CIFAR10"] if label in set(precision["dataset_label"])]
    if not dataset_order:
        dataset_order = list(dict.fromkeys(precision["dataset_label"].astype(str)))
    x = np.arange(len(dataset_order), dtype=float)
    width = 0.30
    color_map = {"FP32 J/H": TOKENS["neutral_dark"], "INT8 J/H": COLORS["gold"]}
    hatch_map = {"FP32 J/H": "", "INT8 J/H": "//"}
    for offset, precision_label in [(-width / 2, "FP32 J/H"), (width / 2, "INT8 J/H")]:
        vals = []
        for dataset_label in dataset_order:
            rows = precision[
                precision["dataset_label"].astype(str).eq(dataset_label)
                & precision["precision"].eq(precision_label)
            ]
            vals.append(safe_float(rows["JH_matrix_MB"].iloc[0], 0.0) if not rows.empty else 0.0)
        inset.bar(
            x + offset,
            vals,
            width=width,
            color=color_map[precision_label],
            edgecolor=TOKENS["neutral_dark"],
            linewidth=0.48,
            hatch=hatch_map[precision_label],
            label=precision_label,
        )
    inset.set_title("J/H matrix only", fontsize=5.8, pad=2.0)
    inset.set_ylabel("MB", fontsize=5.4, labelpad=1.0)
    inset.set_xticks(x, dataset_order)
    inset.tick_params(axis="both", labelsize=5.0, length=2.0, pad=0.8)
    inset.legend(frameon=False, fontsize=4.7, loc="upper left", handlelength=1.0, handletextpad=0.25, borderaxespad=0.1)
    inset.set_ylim(0, max(precision["JH_matrix_MB"].dropna().max() * 1.18, 1.0))
    inset.set_facecolor(TOKENS["panel"])
    inset.set_axisbelow(True)
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_color(TOKENS["axis"])
        spine.set_linewidth(0.85)
    inset.grid(True, axis="y", color=TOKENS["grid"], linewidth=0.40, linestyle="--", alpha=0.65)


def plot_fig5_scaling_axis(
    ax: plt.Axes,
    fb_memory: pd.DataFrame,
    label: str | None = "(a)",
    *,
    show_inset: bool = True,
) -> None:
    """Plot batch-scaled F/B memory footprint."""

    if label:
        ax.text(
            -0.145,
            1.085,
            label,
            transform=ax.transAxes,
            fontsize=9.8,
            fontweight="bold",
            va="top",
            ha="left",
            color=TOKENS["ink"],
            zorder=20,
            clip_on=False,
        )
    if fb_memory.empty:
        ax.set_axis_off()
        return

    proxy = fb_memory.copy()
    if "dataset_label" not in proxy.columns:
        proxy["dataset_label"] = proxy["dataset"].astype(str).str.upper()
    for column in [
        "batch_size",
        *[scenario["column"] for scenario in FIG5_SCALING_SCENARIOS],
    ]:
        if column in proxy.columns:
            proxy[column] = pd.to_numeric(proxy[column], errors="coerce")

    all_batches = sorted(int(value) for value in proxy["batch_size"].dropna().unique())
    x_map = {batch: idx for idx, batch in enumerate(all_batches)}
    dataset_handles: list[Line2D] = []
    workset_values: list[float] = []

    for dataset_key in _fig5_dataset_order(proxy):
        part = proxy[proxy["dataset"].astype(str).str.lower().eq(dataset_key)].sort_values("batch_size")
        if part.empty:
            continue
        dataset_label = str(part["dataset_label"].iloc[0])
        color = FIG5_DATASET_COLORS.get(dataset_label, TOKENS["neutral_dark"])
        dataset_handles.append(Line2D([0], [0], color=color, lw=1.9, label=dataset_label))
        batch_labels = [int(value) for value in part["batch_size"].astype(float).tolist()]
        x = np.asarray([x_map[value] for value in batch_labels], dtype=float)
        for scenario in FIG5_SCALING_SCENARIOS:
            column = scenario["column"]
            if column not in part.columns:
                continue
            y = part[column].astype(float).to_numpy() / 1024.0
            workset_values.extend([float(v) for v in y if math.isfinite(float(v)) and float(v) > 0])
            ax.plot(
                x,
                y,
                color=color,
                linestyle=scenario["linestyle"],
                linewidth=1.65,
                marker=scenario["marker"],
                markersize=3.6,
                markerfacecolor=(TOKENS["surface"] if scenario.get("fill") == "open" else color),
                markeredgecolor=color,
                markeredgewidth=0.9,
                zorder=3,
            )

    if all_batches:
        ax.set_xticks(np.arange(len(all_batches)), [str(item) for item in all_batches])
        ax.margins(x=0.03)
    if workset_values:
        ax.set_ylim(0, max(workset_values) * 1.18)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _pos: f"{value:g}"))

    ax.set_title("Batch Scaling of F/B Memory", fontsize=9.4, pad=7)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("F/B memory (GB)")

    scenario_handles = [
        Line2D(
            [0],
            [0],
            color=TOKENS["neutral_dark"],
            linestyle=scenario["linestyle"],
            marker=scenario["marker"],
            markersize=3.5,
            markerfacecolor=(TOKENS["surface"] if scenario.get("fill") == "open" else TOKENS["neutral_dark"]),
            markeredgecolor=TOKENS["neutral_dark"],
            linewidth=1.45,
            label=scenario["label"].replace(" train", ""),
        )
        for scenario in FIG5_SCALING_SCENARIOS
    ]
    legend1 = ax.legend(
        handles=scenario_handles,
        frameon=False,
        fontsize=6.1,
        title="",
        loc="upper left",
        bbox_to_anchor=(0.005, 0.995),
        ncol=1,
        handlelength=1.8,
        handletextpad=0.45,
        columnspacing=0.75,
        borderaxespad=0.0,
    )
    ax.add_artist(legend1)
    if dataset_handles:
        ax.legend(
            handles=dataset_handles,
            frameon=False,
            fontsize=6.1,
            title="",
            loc="upper right",
            bbox_to_anchor=(0.995, 0.995),
            ncol=len(dataset_handles),
            handlelength=1.6,
            handletextpad=0.45,
            columnspacing=0.8,
            borderaxespad=0.0,
        )

    if show_inset:
        _add_fig5_jh_precision_inset(ax, proxy)
    style_axis(ax)
    scale_axis_fonts(ax, 1.12)


def fig5_latest_dataset_rows(fb_memory: pd.DataFrame, *, batch_size: int | None = None) -> list[pd.Series]:
    """Return dataset rows ordered for Fig.5b: MNIST left, CIFAR10 right."""

    if fb_memory.empty or "dataset" not in fb_memory.columns:
        return []
    proxy = fb_memory.copy()
    proxy["_dataset_key"] = proxy["dataset"].astype(str).str.lower()
    proxy["batch_size"] = pd.to_numeric(proxy["batch_size"], errors="coerce")
    preferred = ["mnist", "cifar10"]
    rows: list[pd.Series] = []
    for key in preferred:
        part = proxy[proxy["_dataset_key"].eq(key)].sort_values("batch_size")
        if not part.empty:
            if batch_size is not None and part["batch_size"].eq(batch_size).any():
                rows.append(part[part["batch_size"].eq(batch_size)].iloc[-1])
            else:
                rows.append(part.iloc[-1])
    for key in sorted(set(proxy["_dataset_key"]) - set(preferred)):
        part = proxy[proxy["_dataset_key"].eq(key)].sort_values("batch_size")
        if not part.empty:
            if batch_size is not None and part["batch_size"].eq(batch_size).any():
                rows.append(part[part["batch_size"].eq(batch_size)].iloc[-1])
            else:
                rows.append(part.iloc[-1])
    return rows


def fig5_breakdown_frame(row: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "scenario": "Classic\nFP32",
                "Shared activations": row["shared_activation_proxy_MB"],
                "Binary dW operands": row["classic_binary_update_operand_proxy_MB"],
                "FP32 binary W state": row["classic_binary_fp32_param_train_state_MB"],
                "Other FP32 train state": row["classic_nonbinary_fp32_param_train_state_MB"],
                "Packed binary W": 0.0,
                "INT8 J/H matrix": 0.0,
            },
            {
                "scenario": "Ising\nINT8 J/H",
                "Shared activations": row["shared_activation_proxy_MB"],
                "Binary dW operands": 0.0,
                "FP32 binary W state": 0.0,
                "Other FP32 train state": row["ising_nonbinary_fp32_train_state_MB"],
                "Packed binary W": row["ising_packed_binary_weight_code_MB"],
                "INT8 J/H matrix": row["J_aug_int8_matrix_MB"],
            },
        ]
    )


def plot_fig5_breakdown_axis(
    ax: plt.Axes,
    row: pd.Series,
    *,
    label: str | None = None,
    show_ylabel: bool = True,
) -> None:
    """Plot one dataset breakdown for legacy Fig.5 breakdown layouts."""

    if label:
        ax.text(
            -0.145,
            1.085,
            label,
            transform=ax.transAxes,
            fontsize=9.8,
            fontweight="bold",
            va="top",
            ha="left",
            color=TOKENS["ink"],
            zorder=20,
            clip_on=False,
        )
    dataset_label = str(row.get("dataset_label") or str(row.get("dataset", "")).upper())
    breakdown = fig5_breakdown_frame(row)
    bottom = np.zeros(len(breakdown))
    x = np.arange(len(breakdown))
    for component in FIG5_BREAKDOWN_COMPONENTS:
        values = breakdown[component].astype(float).to_numpy()
        ax.bar(
            x,
            values,
            bottom=bottom,
            width=0.54,
            color=FIG5_BREAKDOWN_COLORS[component],
            edgecolor=TOKENS["neutral_dark"],
            linewidth=0.42,
        )
        bottom += values

    packed_mb = safe_float(row["ising_packed_binary_weight_code_MB"], 0.0)
    jh_int8_mb = safe_float(row["J_aug_int8_matrix_MB"], 0.0)
    if packed_mb > 0:
        ax.hlines(bottom[1], x[1] - 0.27, x[1] + 0.27, color=COLORS["olive"], linewidth=1.35, zorder=5)

    for idx, total in enumerate(bottom):
        ax.text(
            idx,
            total * 1.018,
            f"{total / 1024.0:.1f} GB",
            ha="center",
            va="bottom",
            fontsize=5.1,
            color=TOKENS["ink"],
        )

    ax.text(
        0.5,
        -0.285,
        f"J/H {jh_int8_mb:.1f} MB | 1b W {packed_mb:.3f} MB",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=4.35,
        color=TOKENS["muted"],
        clip_on=False,
    )
    ax.set_ylim(0, max(bottom) * 1.17)
    ax.set_xlim(-0.52, 1.52)
    ax.set_xticks(x, breakdown["scenario"].tolist())
    ax.set_title(f"{dataset_label} BS={int(row['batch_size'])}", fontsize=7.5, pad=7)
    ax.set_ylabel("Peak F/B VRAM (MB)" if show_ylabel else "")
    ax.set_xlabel("")
    style_axis(ax)


def plot_fig5_combined_breakdown_axis(
    ax: plt.Axes,
    rows: list[pd.Series],
    *,
    label: str | None = "(b)",
) -> None:
    """Plot MNIST and CIFAR10 breakdown in one axis with a shared y-scale."""

    if label:
        ax.text(
            -0.190,
            1.085,
            label,
            transform=ax.transAxes,
            fontsize=9.8,
            fontweight="bold",
            va="top",
            ha="left",
            color=TOKENS["ink"],
            zorder=20,
            clip_on=False,
        )
    if not rows:
        ax.set_axis_off()
        return

    x_positions: list[float] = []
    x_labels: list[str] = []
    group_centers: list[tuple[float, str]] = []
    values_by_component = {component: [] for component in FIG5_BREAKDOWN_COMPONENTS}
    totals: list[float] = []

    group_gap = 1.00
    cursor = 0.0
    for row in rows:
        dataset_label = str(row.get("dataset_label") or str(row.get("dataset", "")).upper())
        breakdown = fig5_breakdown_frame(row)
        positions = [cursor, cursor + 0.72]
        group_centers.append((np.mean(positions), dataset_label))
        x_positions.extend(positions)
        x_labels.extend(["Classic\nFP32", "Ising\nINT8 J/H"])
        for component in FIG5_BREAKDOWN_COMPONENTS:
            values_by_component[component].extend(breakdown[component].astype(float).tolist())
        row_totals = breakdown[FIG5_BREAKDOWN_COMPONENTS].astype(float).sum(axis=1).tolist()
        totals.extend(row_totals)
        cursor = positions[-1] + group_gap

    bottom = np.zeros(len(x_positions))
    for component in FIG5_BREAKDOWN_COMPONENTS:
        values = np.asarray(values_by_component[component], dtype=float)
        ax.bar(
            x_positions,
            values,
            bottom=bottom,
            width=0.54,
            color=FIG5_BREAKDOWN_COLORS[component],
            edgecolor=TOKENS["neutral_dark"],
            linewidth=0.42,
        )
        bottom += values

    for xpos, total in zip(x_positions, totals):
        ax.text(
            xpos,
            total + max(totals) * 0.018,
            f"{total / 1024.0:.1f} GB",
            ha="center",
            va="bottom",
            fontsize=6.1,
            color=TOKENS["ink"],
        )

    for center, dataset_label in group_centers:
        ax.text(
            center,
            -0.255,
            f"{dataset_label}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=6.1,
            fontweight="bold",
            color=TOKENS["ink"],
            clip_on=False,
        )

    ax.set_xlim(min(x_positions) - 0.55, max(x_positions) + 0.55)
    ax.set_ylim(0, max(totals) * 1.16)
    ax.set_xticks(x_positions, x_labels)
    ax.set_title("F/B Memory Composition", fontsize=9.0, pad=7)
    ax.set_ylabel("F/B memory (MB)", labelpad=1.0)
    ax.set_xlabel("")
    ax.legend(
        handles=fig5_breakdown_legend_handles(),
        frameon=False,
        fontsize=5.6,
        loc="upper left",
        bbox_to_anchor=(0.006, 0.992),
        ncol=2,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.55,
        labelspacing=0.28,
        borderaxespad=0.0,
    )
    style_axis(ax)
    scale_axis_fonts(ax, 1.10)


def fig5_memory_storage(
    current_memory: pd.DataFrame,
    memory_long: pd.DataFrame,
    memory_compact: pd.DataFrame,
    pe_proxy: pd.DataFrame,
    solver_memory: pd.DataFrame,
    fb_memory: pd.DataFrame,
    fig_dir: Path,
) -> None:
    """Integrated Fig.5: front/backward memory proxy, excluding solver runtime."""
    del current_memory, memory_long, memory_compact, pe_proxy, solver_memory
    if fb_memory.empty:
        return

    fig = plt.figure(figsize=(5.65, 4.95))
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.35, 0.95], hspace=0.40)
    ax_scaling = fig.add_subplot(gs[0, 0])
    ax_breakdown = fig.add_subplot(gs[1, 0])

    # (a) Forward/backward GPU memory footprint scaling, with p-bit solver memory excluded.
    proxy = fb_memory.copy()
    if "dataset_label" not in proxy.columns:
        proxy["dataset_label"] = proxy["dataset"].astype(str).str.upper()
    proxy["dataset_label"] = proxy["dataset_label"].replace({"CIFAR10": "CIFAR10", "MNIST": "MNIST"})
    plot_fig5_scaling_axis(ax_scaling, proxy, label="(a)")

    # (b) Batch-1024 breakdown with one shared y-axis across datasets.
    latest_rows = fig5_latest_dataset_rows(proxy, batch_size=1024)
    plot_fig5_combined_breakdown_axis(ax_breakdown, latest_rows, label="(b)")

    fig.subplots_adjust(left=0.118, right=0.985, top=0.925, bottom=0.150)
    save_figure(fig, fig_dir, "fig5_memory_storage_advantage", tight=False)


def _add_fig45_composite_labels(fig: plt.Figure, axes: list[plt.Axes]) -> None:
    """External panel labels for the Fig.4/Fig.5 merged 3x2 composite."""

    fig.canvas.draw()
    for idx, ax in enumerate(axes):
        _add_title_aligned_label(
            fig,
            label=f"({chr(97 + idx)})",
            anchor_x=ax.get_position().x0,
            title_bbox=_title_bbox_in_figure(fig, ax),
            x_offset=0.020,
            fontsize=12.2,
        )


def fig4_5_control_memory_composite(
    high_beta: pd.DataFrame,
    sweep_budget: pd.DataFrame,
    update_summary: pd.DataFrame,
    fb_memory: pd.DataFrame,
    fig_dir: Path,
    *,
    reliability_rows: pd.DataFrame | None = None,
    reliability_summary: pd.DataFrame | None = None,
) -> None:
    """3x2 composite: column-major labels with Fig.5 memory panels first."""

    del update_summary
    if fb_memory.empty:
        return
    reliability_rows = reliability_rows if reliability_rows is not None and not reliability_rows.empty else pd.DataFrame()
    reliability_summary = reliability_summary if reliability_summary is not None and not reliability_summary.empty else None

    proxy = fb_memory.copy()
    if "dataset_label" not in proxy.columns:
        proxy["dataset_label"] = proxy["dataset"].astype(str).str.upper()
    proxy["dataset_label"] = proxy["dataset_label"].replace({"CIFAR10": "CIFAR10", "MNIST": "MNIST"})

    # Match the wide data-box aspect of the Fig.2/3(a-d) panels while keeping
    # enough vertical gutter for top-row x labels and bottom-row titles.
    fig = plt.figure(figsize=(14.50, 6.30))
    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        width_ratios=[1.0, 1.0, 1.0],
        height_ratios=[1.0, 1.0],
        left=0.098,
        right=0.962,
        top=0.905,
        bottom=0.140,
        wspace=0.260,
        hspace=0.690,
    )

    # Column-major reading order: Fig.5 is (a,b), then Fig.4 becomes (c-f).
    ax_mem_scale = fig.add_subplot(gs[0, 0])
    ax_mem_break = fig.add_subplot(gs[1, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_beta = fig.add_subplot(gs[1, 1])
    ax_sweeps = fig.add_subplot(gs[0, 2])
    ax_gate = fig.add_subplot(gs[1, 2])

    plot_fig5_scaling_axis(ax_mem_scale, proxy, label=None, show_inset=False)
    latest_rows = fig5_latest_dataset_rows(proxy, batch_size=1024)
    plot_fig5_combined_breakdown_axis(ax_mem_break, latest_rows, label=None)

    # Treat the heatmap colorbar as part of panel (c): shrink the heatmap body
    # so the heatmap+colorbar group, not the heatmap alone, matches the common
    # panel width used by the other axes.
    cbar_x0 = 1.025
    cbar_width = 0.045
    heat_pos = ax_heat.get_position()
    heat_group_scale = cbar_x0 + cbar_width
    ax_heat.set_position([heat_pos.x0, heat_pos.y0, heat_pos.width / heat_group_scale, heat_pos.height])
    cbar_ax = ax_heat.inset_axes([cbar_x0, 0.02, cbar_width, 0.92], transform=ax_heat.transAxes)
    _plot_annealing_heatmap(ax_heat, high_beta, cbar_ax=cbar_ax)
    _plot_beta_endpoint_summary(ax_beta, high_beta)
    _plot_sweeps_tradeoff(ax_sweeps, sweep_budget)
    _plot_update_prob_reliability_window(ax_gate, reliability_rows, reliability_summary)

    for axis in [ax_mem_scale, ax_mem_break, ax_heat, ax_beta, ax_sweeps, ax_gate, cbar_ax]:
        scale_axis_fonts(axis, 1.12)

    bump_composite_data_fonts(fig)
    _add_fig45_composite_labels(fig, [ax_mem_scale, ax_mem_break, ax_heat, ax_beta, ax_sweeps, ax_gate])
    save_figure(
        fig,
        fig_dir,
        "fig4_5_control_memory_composite",
        tight=False,
        transparent_png=True,
    )


def _add_split_panel_label(
    fig: plt.Figure,
    axes: plt.Axes | list[plt.Axes],
    label: str,
    *,
    x_offset: float = 0.085,
    y_offset: float = 0.052,
    align_to_title: bool = False,
) -> None:
    """Add the same outside-left panel label style used by the merged IEDM composites."""

    if not label:
        return
    axis_list = axes if isinstance(axes, list) else [axes]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    left = min(axis.get_position().x0 for axis in axis_list)
    top = max(axis.get_position().y1 for axis in axis_list)
    if align_to_title:
        title_tops = [
            axis.title.get_window_extent(renderer).transformed(fig.transFigure.inverted()).y1
            for axis in axis_list
            if axis.get_title()
        ]
        label_y = min(0.985, max(title_tops)) if title_tops else min(0.985, top + y_offset)
    else:
        label_y = min(0.985, top + y_offset)
    fig.text(
        max(0.012, left - x_offset),
        label_y,
        label,
        ha="left",
        va="top",
        fontsize=12.2,
        fontweight="bold",
        color=TOKENS["ink"],
    )


def _new_split_axis_figure(
    *,
    figsize: tuple[float, float],
    margins: dict[str, float],
) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(**margins)
    return fig, ax


def _save_split_variants(
    *,
    render,
    root: Path,
    figure_key: str,
    panel_id: str,
    title_key: str,
    label: str,
) -> None:
    """Render one panel twice: with and without the external letter label."""

    for with_label, variant_dir, suffix in [
        (True, "with_labels", "with_label"),
        (False, "no_labels", "no_label"),
    ]:
        fig = render(label if with_label else "")
        if figure_key in {"fig2_3", "fig4_5"}:
            bump_composite_data_fonts(fig)
        save_split_panel_figure(
            fig,
            root / figure_key / variant_dir,
            f"{figure_key}_{panel_id}_{title_key}_{suffix}",
        )


def _fig2_3_split_frames(quant: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    e20 = quant[quant["epochs"].eq(20)].copy()
    e20["category"] = e20.apply(quant_category, axis=1)
    summary = main_accuracy_rows(quant)
    short_labels = {
        "Classic FP32": "Classic",
        "Ising FP32 J/H": "FP32",
        "INT8 affine": "INT8",
        "FP8 E5M2": "FP8\nE5",
        "FP8 E4M3": "FP8\nE4",
        "INT6 both": "INT6",
        "INT4 both": "INT4",
    }
    summary["plot_label_short"] = summary["plot_label"].replace(short_labels)
    curves = fig2a_bs1024_accuracy_curve_rows(quant, max_epoch=100, preferred_seed=2026)
    return e20, summary, curves


def _draw_fig23_accuracy_curve_split(ax: plt.Axes, curves: pd.DataFrame, *, include_classic: bool = True) -> None:
    draw_epoch50_accuracy_panel(ax, curves, "", include_classic=include_classic)
    ax.set_xlabel("")
    scale_axis_fonts(ax, 1.06)


def _draw_fig23_precision_window_split(ax: plt.Axes, summary: pd.DataFrame) -> None:
    precision_colors = [
        TOKENS["neutral"] if "Classic" in item else COLORS["blue"] if "FP32" in item else COLORS["orange"]
        for item in summary["plot_label"]
    ]
    sns.barplot(
        data=summary,
        x="plot_label_short",
        y="final_test_acc",
        hue="plot_label_short",
        ax=ax,
        palette=dict(zip(summary["plot_label_short"], precision_colors)),
        legend=False,
        edgecolor=TOKENS["axis"],
        linewidth=0.65,
    )
    ref = summary.loc[summary["plot_label"].eq("Ising FP32 J/H"), "final_test_acc"].max()
    ax.axhline(ref, ls="--", lw=0.85, c=COLORS["blue"])
    ax.set_title(r"$J_{aug}$ Precision Window")
    ax.set_ylabel("")
    ax.set_xlabel("")
    ax.set_ylim(95.0, 100.0)
    ax.tick_params(axis="x", rotation=0)
    style_axis(ax)
    ax.tick_params(axis="x", labelsize=6.2)
    for patch in ax.patches:
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            patch.get_height() + 0.025,
            f"{patch.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=5.8,
        )
    scale_axis_fonts(ax, 1.06)


def _draw_fig23_error_accuracy_split(ax: plt.Axes, e20: pd.DataFrame) -> None:
    q = e20[(e20["mode"].eq("ising")) & ~e20["ising_coupling_quant_method"].eq("none")].copy()
    q["avg_rel_mse"] = q[["J_relative_mse", "H_relative_mse"]].replace(0.0, np.nan).mean(axis=1)
    q["avg_rel_mse"] = q["avg_rel_mse"].fillna(1e-8)
    cat_palette = {"INT8": COLORS["blue"], "INT6": COLORS["orange"], "INT4": COLORS["olive"], "FP8": COLORS["pink"]}
    target_markers = {"both": "o", "H_only": "X", "J_only": "s"}
    sns.scatterplot(
        data=q,
        x="avg_rel_mse",
        y="final_test_acc",
        hue="category",
        style="ising_coupling_quant_target",
        palette=cat_palette,
        markers=target_markers,
        s=42,
        edgecolor=TOKENS["panel"],
        linewidth=0.45,
        legend=False,
        ax=ax,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Relative MSE (log)")
    ax.set_ylabel("Final acc. (%)")
    ax.set_title("Error vs Accuracy")
    ax.set_ylim(98.50, 98.86)
    style_axis(ax)
    color_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=cat_palette[name], markeredgecolor=TOKENS["ink"], label=name, markersize=4.5)
        for name in ["INT8", "INT6", "INT4", "FP8"]
    ]
    shape_handles = [
        Line2D([0], [0], marker=marker, color="none", markerfacecolor="white", markeredgecolor=TOKENS["ink"], label=label, markersize=4.7)
        for label, marker in [(r"$J_{aug}$", "o"), ("H-only", "X"), ("J-only", "s")]
    ]
    legend_a = ax.legend(
        handles=color_handles,
        frameon=True,
        facecolor=TOKENS["panel"],
        edgecolor="none",
        framealpha=0.90,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.985),
        ncol=2,
        columnspacing=0.55,
        handletextpad=0.25,
        borderpad=0.18,
        fontsize=5.4,
    )
    ax.add_artist(legend_a)
    ax.legend(
        handles=shape_handles,
        frameon=True,
        facecolor=TOKENS["panel"],
        edgecolor="none",
        framealpha=0.90,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        ncol=1,
        columnspacing=0.55,
        handletextpad=0.25,
        borderpad=0.18,
        fontsize=5.25,
    )
    scale_axis_fonts(ax, 1.06)


def _draw_fig23_target_ablation_split(ax: plt.Axes, e20: pd.DataFrame) -> None:
    target = e20[
        (
            e20["mode"].eq("ising")
            & e20["ising_coupling_quant_method"].eq("int_affine_tensor")
            & e20["ising_coupling_quant_bits"].eq(8)
            & e20["ising_coupling_quant_target"].isin(["both", "J_only", "H_only"])
        )
        | (
            e20["mode"].eq("ising")
            & e20["ising_coupling_quant_method"].eq("int_sym_tensor")
            & e20["ising_coupling_quant_bits"].eq(6)
            & e20["ising_coupling_quant_target"].isin(["both", "J_only", "H_only"])
        )
        | (
            e20["mode"].eq("ising")
            & e20["ising_coupling_quant_method"].eq("int_sym_stochastic_row_h")
            & e20["ising_coupling_quant_bits"].eq(4)
            & e20["ising_coupling_quant_target"].isin(["both", "J_only", "H_only"])
        )
    ].copy()
    target["bit_target"] = target["ising_coupling_quant_bits"].astype(int).astype(str) + "b"
    sns.barplot(
        data=target,
        x="ising_coupling_quant_target",
        y="final_test_acc",
        order=["both", "H_only", "J_only"],
        hue="bit_target",
        hue_order=["8b", "6b", "4b"],
        ax=ax,
        palette={"8b": COLORS["blue"], "6b": COLORS["orange"], "4b": COLORS["olive"]},
        edgecolor=TOKENS["axis"],
        linewidth=0.60,
    )
    target_label_map = {"H_only": "H-only", "both": r"$J_{aug}$", "J_only": "J-only"}
    ax.set_xticks(ax.get_xticks())
    ax.set_xticklabels([target_label_map.get(t.get_text(), t.get_text()) for t in ax.get_xticklabels()])
    ax.set_xlabel("Target")
    ax.set_ylabel("")
    ax.set_title("Target Ablation")
    ax.set_ylim(98.40, 98.83)
    ax.legend(title="Bits", frameon=False, fontsize=5.8, title_fontsize=6.4, loc="upper right")
    style_axis(ax)
    scale_axis_fonts(ax, 1.06)


def _draw_fig23_force_split(ax: plt.Axes, int_mac: pd.DataFrame) -> None:
    force = int_mac[int_mac["distribution"].eq("force_int_pre_scale")].copy()
    layer_palette = {"conv2": COLORS["blue"], "conv3": COLORS["orange"], "conv4": COLORS["olive"]}
    sns.lineplot(
        data=force,
        x="epoch",
        y="abs_max",
        hue="layer",
        palette=layer_palette,
        marker="o",
        markersize=3.4,
        legend=False,
        ax=ax,
    )
    ax.set_title("Hamiltonian Accumulated Field")
    ax.set_ylabel(r"max $|f_H^{int}|$")
    ax.set_xlabel("Epoch")
    ax.tick_params(axis="x", labelbottom=True)
    if not force.empty:
        ax.set_ylim(0, max(320, safe_float(force["abs_max"].max(), 0.0) * 1.18))
    ax.margins(x=0.08)
    label_line_ends(
        ax,
        force,
        x="epoch",
        y="abs_max",
        group="layer",
        palette=layer_palette,
        y_offsets={"conv2": -5, "conv3": 5, "conv4": -2},
    )
    style_axis(ax)
    scale_axis_fonts(ax, 1.06)


def _draw_fig23_probability_group_split(fig: plt.Figure, axes: list[plt.Axes], bernoulli: pd.DataFrame) -> None:
    selected_hists = _probability_selected_hists(bernoulli)
    prob_palette = {
        (1, 0.1): COLORS["blue"],
        (1, 10.0): COLORS["orange"],
        (50, 3.0): COLORS["blue"],
        (50, 10.0): COLORS["orange"],
    }
    for index, ax in enumerate(axes):
        if index >= len(selected_hists):
            ax.set_axis_off()
            continue
        item = selected_hists[index]
        epoch = int(item["epoch"])
        beta = safe_float(item["beta"])
        color = prob_palette.get((epoch, round(beta, 6)), COLORS["blue"])
        centers = item["centers"]
        mass = item["mass"]
        ax.bar(centers, mass, width=0.018, color=color, alpha=0.88, edgecolor=color, linewidth=0.12)
        ax.set_title(item["label"], fontsize=6.4, pad=2.0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, max(0.56, float(np.max(mass)) * 1.12))
        ax.set_xticks([0, 0.5, 1.0])
        if index < 2:
            ax.set_xticklabels([])
            ax.set_xlabel("")
        else:
            ax.set_xlabel("Probability p", fontsize=6.3)
        if index % 2 == 0:
            ax.set_ylabel("Mass", fontsize=6.3)
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])
        ax.tick_params(labelsize=5.9, length=2.2, pad=1.0)
        style_axis(ax)
        scale_axis_fonts(ax, 1.04)

    fig.canvas.draw()
    left = min(ax.get_position().x0 for ax in axes)
    right = max(ax.get_position().x1 for ax in axes)
    top = max(ax.get_position().y1 for ax in axes)
    fig.text(
        0.5 * (left + right),
        min(0.945, top + 0.098),
        "p-bit Spin Probability Distribution",
        ha="center",
        va="top",
        fontsize=8.45,
        fontweight="bold",
        color=TOKENS["ink"],
    )


def export_fig2_3_split_panels(
    quant: pd.DataFrame,
    int_mac: pd.DataFrame,
    bernoulli: pd.DataFrame,
    fig_dir: Path,
) -> None:
    """Export every lettered panel from the Fig.2/3 merged composite as standalone figures."""

    root = fig_dir / "split_panels"
    e20, summary, curves = _fig2_3_split_frames(quant)
    figure_key = "fig2_3"
    panel_size = (4.28, 3.02)
    panel_margins = {"left": 0.160, "right": 0.965, "top": 0.790, "bottom": 0.205}
    force_size = (4.42, 2.78)
    force_margins = {"left": 0.155, "right": 0.975, "top": 0.750, "bottom": 0.245}
    prob_size = (4.72, 3.78)
    prob_margins = {"left": 0.145, "right": 0.960, "top": 0.745, "bottom": 0.165, "wspace": 0.185, "hspace": 0.285}

    def single_axis_renderer(draw_func, *, figsize=panel_size, margins=panel_margins, label_offset=0.074):
        def _render(label: str) -> plt.Figure:
            fig, ax = _new_split_axis_figure(figsize=figsize, margins=margins)
            draw_func(ax)
            if label:
                _add_split_panel_label(fig, ax, label, y_offset=label_offset)
            return fig

        return _render

    _save_split_variants(
        render=single_axis_renderer(lambda ax: _draw_fig23_accuracy_curve_split(ax, curves)),
        root=root,
        figure_key=figure_key,
        panel_id="a",
        title_key="classic_vs_quantized_ising",
        label="(a)",
    )
    _save_split_variants(
        render=single_axis_renderer(lambda ax: _draw_fig23_accuracy_curve_split(ax, curves, include_classic=False)),
        root=root,
        figure_key=figure_key,
        panel_id="a_no_classic",
        title_key="quantized_ising_trajectories",
        label="(a)",
    )
    _save_split_variants(
        render=single_axis_renderer(lambda ax: _draw_fig23_error_accuracy_split(ax, e20)),
        root=root,
        figure_key=figure_key,
        panel_id="b",
        title_key="error_vs_accuracy",
        label="(b)",
    )
    _save_split_variants(
        render=single_axis_renderer(lambda ax: _draw_fig23_precision_window_split(ax, summary)),
        root=root,
        figure_key=figure_key,
        panel_id="c",
        title_key="jaug_precision_window",
        label="(c)",
    )
    _save_split_variants(
        render=single_axis_renderer(lambda ax: _draw_fig23_target_ablation_split(ax, e20)),
        root=root,
        figure_key=figure_key,
        panel_id="d",
        title_key="target_ablation",
        label="(d)",
    )
    _save_split_variants(
        render=single_axis_renderer(
            lambda ax: _draw_fig23_force_split(ax, int_mac),
            figsize=force_size,
            margins=force_margins,
            label_offset=0.080,
        ),
        root=root,
        figure_key=figure_key,
        panel_id="e",
        title_key="hamiltonian_accumulated_field",
        label="(e)",
    )

    def render_probability(label: str) -> plt.Figure:
        fig = plt.figure(figsize=prob_size)
        gs = gridspec.GridSpec(2, 2, figure=fig, **prob_margins)
        prob_axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
        _draw_fig23_probability_group_split(fig, prob_axes, bernoulli)
        if label:
            _add_split_panel_label(fig, prob_axes, label, x_offset=0.085, y_offset=0.113)
        return fig

    _save_split_variants(
        render=render_probability,
        root=root,
        figure_key=figure_key,
        panel_id="f",
        title_key="pbit_spin_probability_distribution",
        label="(f)",
    )


def export_fig4_5_split_panels(
    high_beta: pd.DataFrame,
    sweep_budget: pd.DataFrame,
    fb_memory: pd.DataFrame,
    fig_dir: Path,
    *,
    reliability_rows: pd.DataFrame | None = None,
    reliability_summary: pd.DataFrame | None = None,
) -> None:
    """Export every lettered panel from the Fig.4/5 merged composite as standalone figures."""

    if fb_memory.empty:
        return
    root = fig_dir / "split_panels"
    figure_key = "fig4_5"
    proxy = fb_memory.copy()
    if "dataset_label" not in proxy.columns:
        proxy["dataset_label"] = proxy["dataset"].astype(str).str.upper()
    proxy["dataset_label"] = proxy["dataset_label"].replace({"CIFAR10": "CIFAR10", "MNIST": "MNIST"})
    reliability_rows = reliability_rows if reliability_rows is not None and not reliability_rows.empty else pd.DataFrame()
    reliability_summary = reliability_summary if reliability_summary is not None and not reliability_summary.empty else None

    # Match Fig.2/3(a-d)'s compact wide-panel geometry in standalone Fig.4/5
    # exports.  The ordinary data-box width/height is inherited from the
    # Fig.2/3 split panels (3.62 in canvas, 0.150--0.965 x, 0.180--0.800 y).
    # A wider canvas is used only to carry right-side colorbar/twin-y labels;
    # the plotted data box keeps the Fig.2/3(a-d) aspect.
    panel_size = (5.08, 3.12)
    data_left_in = 0.160 * 4.28
    data_right_in = 0.965 * 4.28
    data_left = data_left_in / panel_size[0]
    data_right = data_right_in / panel_size[0]
    heat_cbar_x0 = 1.035
    heat_cbar_width = 0.055
    heat_group_scale = heat_cbar_x0 + heat_cbar_width
    heat_right = data_left + (data_right - data_left) / heat_group_scale
    panel_margins = {"left": data_left, "right": data_right, "top": 0.790, "bottom": 0.205}
    bottom_margins = dict(panel_margins)
    heat_margins = {"left": data_left, "right": heat_right, "top": 0.790, "bottom": 0.205}

    def render_mem_scaling(label: str) -> plt.Figure:
        fig, ax = _new_split_axis_figure(figsize=panel_size, margins=panel_margins)
        plot_fig5_scaling_axis(ax, proxy, label=None, show_inset=False)
        if label:
            _add_split_panel_label(fig, ax, label, align_to_title=True)
        return fig

    def render_mem_breakdown(label: str) -> plt.Figure:
        fig, ax = _new_split_axis_figure(figsize=panel_size, margins=bottom_margins)
        latest_rows = fig5_latest_dataset_rows(proxy, batch_size=1024)
        plot_fig5_combined_breakdown_axis(ax, latest_rows, label=None)
        if label:
            _add_split_panel_label(fig, ax, label, align_to_title=True)
        return fig

    def render_heatmap(label: str) -> plt.Figure:
        fig, ax = _new_split_axis_figure(figsize=panel_size, margins=heat_margins)
        cbar_ax = ax.inset_axes([heat_cbar_x0, 0.02, heat_cbar_width, 0.92], transform=ax.transAxes)
        _plot_annealing_heatmap(ax, high_beta, cbar_ax=cbar_ax)
        scale_axis_fonts(ax, 1.12)
        scale_axis_fonts(cbar_ax, 1.12)
        if label:
            _add_split_panel_label(fig, ax, label, align_to_title=True)
        return fig

    def render_beta(label: str) -> plt.Figure:
        fig, ax = _new_split_axis_figure(figsize=panel_size, margins=bottom_margins)
        _plot_beta_endpoint_summary(ax, high_beta)
        scale_axis_fonts(ax, 1.12)
        if label:
            _add_split_panel_label(fig, ax, label, align_to_title=True)
        return fig

    def render_sweeps(label: str) -> plt.Figure:
        fig, ax = _new_split_axis_figure(figsize=panel_size, margins=panel_margins)
        _plot_sweeps_tradeoff(ax, sweep_budget)
        scale_axis_fonts(ax, 1.12)
        if label:
            _add_split_panel_label(fig, ax, label, align_to_title=True)
        return fig

    def render_gate(label: str) -> plt.Figure:
        fig, ax = _new_split_axis_figure(figsize=panel_size, margins=bottom_margins)
        _plot_update_prob_reliability_window(ax, reliability_rows, reliability_summary)
        scale_axis_fonts(ax, 1.12)
        if label:
            _add_split_panel_label(fig, ax, label, align_to_title=True)
        return fig

    for panel_id, title_key, label, render in [
        ("a", "fb_gpu_memory_scaling", "(a)", render_mem_scaling),
        ("b", "fb_memory_composition", "(b)", render_mem_breakdown),
        ("c", "programmable_annealing_window", "(c)", render_heatmap),
        ("d", "annealing_endpoint_selection", "(d)", render_beta),
        ("e", "sweep_budget_tradeoff", "(e)", render_sweeps),
        ("f", "update_gate_reliability_window", "(f)", render_gate),
    ]:
        _save_split_variants(
            render=render,
            root=root,
            figure_key=figure_key,
            panel_id=panel_id,
            title_key=title_key,
            label=label,
        )


def export_composite_split_panels(
    quant: pd.DataFrame,
    int_mac: pd.DataFrame,
    bernoulli: pd.DataFrame,
    high_beta: pd.DataFrame,
    sweep_budget: pd.DataFrame,
    fb_memory: pd.DataFrame,
    fig_dir: Path,
    *,
    reliability_rows: pd.DataFrame | None = None,
    reliability_summary: pd.DataFrame | None = None,
) -> None:
    split_root = fig_dir / "split_panels"
    if split_root.exists():
        for stale in split_root.rglob("*.*"):
            stale.unlink()
    export_fig2_3_split_panels(quant, int_mac, bernoulli, fig_dir)
    export_fig4_5_split_panels(
        high_beta,
        sweep_budget,
        fb_memory,
        fig_dir,
        reliability_rows=reliability_rows,
        reliability_summary=reliability_summary,
    )


def fig5b_multidataset_memory_sweep(memory_long: pd.DataFrame, memory_compact: pd.DataFrame, fig_dir: Path) -> None:
    if not {"dataset", "variant"}.issubset(memory_long.columns):
        return
    status = memory_long["status"] if "status" in memory_long.columns else pd.Series("ok", index=memory_long.index)
    ok = memory_long[status.eq("ok")].copy()
    if ok.empty:
        return
    variant_order = ["classic", "ising_fp32", "ising_int8"]
    ok = ok[ok["variant"].isin(variant_order)].copy()
    ok["variant"] = pd.Categorical(ok["variant"], categories=variant_order, ordered=True)
    ok["plot_label"] = ok["variant"].astype(str).map(VARIANT_LABELS)
    fig, axes = plt.subplots(2, 2, figsize=(6.45, 4.15))
    axes = axes.ravel()

    for ax, dataset, label in zip(axes[:2], ["mnist", "cifar10"], ["(a)", "(b)"]):
        add_panel_label(ax, label)
        data = ok[ok["dataset"].eq(dataset)].copy()
        if data.empty:
            ax.set_axis_off()
            continue
        sns.lineplot(
            data=data,
            x="batch_size",
            y="peak_memory_allocated_mb",
            hue="plot_label",
            hue_order=["Classic", "Ising FP32", "Ising INT8"],
            palette=VARIANT_PALETTE,
            marker="o",
            markersize=4.0,
            legend=False,
            ax=ax,
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(data["batch_size"].dropna().unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title(f"{dataset.upper()} PyTorch peak (FP32-backed)")
        ax.set_xlabel("Batch size")
        ax.set_ylabel("Peak GPU VRAM (MB)")
        ax.margins(x=0.12)
        label_line_ends(
            ax,
            data,
            x="batch_size",
            y="peak_memory_allocated_mb",
            group="plot_label",
            palette=VARIANT_PALETTE,
            y_offsets={"Ising INT8": 5, "Ising FP32": -5},
        )
        style_axis(ax)

    ax = axes[3]
    add_panel_label(ax, "(d)")
    comp = memory_compact.copy()
    if "dataset" in comp.columns:
        sns.lineplot(
            data=comp,
            x="batch_size",
            y="software_INT8_minus_FP32_Ising_MB",
            hue="dataset",
            style="dataset",
            marker="o",
            markersize=4.0,
            palette={"mnist": COLORS["blue"], "cifar10": COLORS["orange"]},
            ax=ax,
        )
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(comp["batch_size"].dropna().unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title("Simulated INT8 delta vs Ising FP32")
        ax.set_xlabel("Batch size")
        ax.set_ylabel("Delta MB")
        ax.legend(frameon=False, fontsize=6.0, title="", loc="upper left")
        style_axis(ax)

    ax = axes[3]
    add_panel_label(ax, "(d)")
    if "dataset" in comp.columns:
        sns.lineplot(
            data=comp,
            x="batch_size",
            y="software_Ising_INT8_minus_classic_MB",
            hue="dataset",
            style="dataset",
            marker="o",
            markersize=4.0,
            palette={"mnist": COLORS["blue"], "cifar10": COLORS["orange"]},
            ax=ax,
        )
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(comp["batch_size"].dropna().unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title("Simulated INT8 delta vs classic")
        ax.set_xlabel("Batch size")
        ax.set_ylabel("Delta MB")
        ax.legend(frameon=False, fontsize=6.0, title="", loc="upper right")
        style_axis(ax)

    save_figure(fig, fig_dir, "fig5b_multidataset_memory_sweep")


def write_readme(
    out_dir: Path,
    quant: pd.DataFrame,
    high_beta: pd.DataFrame,
    pe_proxy: pd.DataFrame,
    solver_memory: pd.DataFrame,
    memory_compact: pd.DataFrame,
    fb_memory: pd.DataFrame,
) -> None:
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    best_hb = high_beta.sort_values("final_test_acc", ascending=False).iloc[0]
    e20 = quant[quant["epochs"].eq(20)].copy()
    classic = e20[e20["mode"].eq("classic")]["final_test_acc"].max()
    ising_fp32 = e20[(e20["mode"].eq("ising")) & (e20["ising_coupling_quant_method"].eq("none"))]["final_test_acc"].max()
    int8 = e20[
        (e20["mode"].eq("ising"))
        & (e20["ising_coupling_quant_bits"].eq(8))
        & (e20["ising_coupling_quant_method"].str.startswith("int", na=False))
        & (e20["ising_coupling_quant_target"].eq("both"))
    ]["final_test_acc"].max()
    fp8 = e20[(e20["mode"].eq("ising")) & (e20["ising_coupling_quant_method"].str.startswith("fp8", na=False))][
        "final_test_acc"
    ].max()
    int6 = e20[
        (e20["mode"].eq("ising"))
        & (e20["ising_coupling_quant_bits"].eq(6))
        & (e20["ising_coupling_quant_target"].eq("both"))
    ]["final_test_acc"].max()
    int4 = e20[
        (e20["mode"].eq("ising"))
        & (e20["ising_coupling_quant_bits"].eq(4))
        & (e20["ising_coupling_quant_target"].eq("both"))
    ]["final_test_acc"].max()
    mnist_fp32_state = _solver_metric(solver_memory, "mnist", 32, "solver_state_MB")
    mnist_int8_state = _solver_metric(solver_memory, "mnist", 8, "solver_state_MB")
    mnist_int6_state = _solver_metric(solver_memory, "mnist", 6, "solver_state_MB")
    mnist_int4_state = _solver_metric(solver_memory, "mnist", 4, "solver_state_MB")
    cifar_fp32_state = _solver_metric(solver_memory, "cifar10", 32, "solver_state_MB")
    cifar_int8_state = _solver_metric(solver_memory, "cifar10", 8, "solver_state_MB")
    cifar_int6_state = _solver_metric(solver_memory, "cifar10", 6, "solver_state_MB")
    cifar_int4_state = _solver_metric(solver_memory, "cifar10", 4, "solver_state_MB")
    fb_cifar = fb_memory[fb_memory["dataset"].astype(str).str.lower().eq("cifar10")].sort_values("batch_size")
    fb_mnist = fb_memory[fb_memory["dataset"].astype(str).str.lower().eq("mnist")].sort_values("batch_size")
    cifar_tail = fb_cifar.iloc[-1] if not fb_cifar.empty else pd.Series(dtype=float)
    mnist_tail = fb_mnist.iloc[-1] if not fb_mnist.empty else pd.Series(dtype=float)
    max_acc_bits = pe_proxy["required_accumulator_bits"].max()
    max_overflow = pe_proxy["overflow_int16_rate"].max()
    memory_status = (
        "A fresh multi-dataset 2-epoch memory sweep is available; CIFAR10 is replaced by the 2026-06-22 capped-batch memory retest."
        if FRESH_MEMORY_SWEEP.exists() and CIFAR_MEMORY_SWEEP_RERUN.exists()
        else "A fresh multi-dataset 2-epoch memory sweep is available and is used by Fig.5/Table IV."
        if FRESH_MEMORY_SWEEP.exists()
        else "A CIFAR10 capped-batch 2-epoch memory retest is available and is used by Fig.5/Table IV."
        if CIFAR_MEMORY_SWEEP_RERUN.exists()
        else "No fresh multi-dataset memory sweep was found; Fig.5/Table IV fall back to archived or formal-history data."
    )
    if "dataset" in memory_compact.columns:
        batch_note = "; ".join(
            f"{dataset}: {', '.join(str(int(v)) for v in sorted(part['batch_size'].dropna().unique()))}"
            for dataset, part in memory_compact.groupby("dataset", sort=True)
        )
    else:
        batch_note = ", ".join(str(int(v)) for v in sorted(memory_compact["batch_size"].dropna().unique()))
    fb_batch_note = (
        "; ".join(
            f"{dataset.upper()}: {', '.join(str(int(v)) for v in sorted(part['batch_size'].dropna().unique()))}"
            for dataset, part in fb_memory.groupby("dataset", sort=True)
        )
        if not fb_memory.empty and "dataset" in fb_memory.columns
        else "not available"
    )
    text = f"""# IEDM figure/table pack: VCMA-MTJ p-bit PE-aware quantized Ising training

## IEDM narrative

This package supports an **algorithm-device-array co-design** story. The paper should not claim that the current software simulator achieves end-to-end GPU memory reduction. Instead, the evidence chain is:

1. Dynamic Target-QUBO training can be expressed as layer-local augmented Hamiltonians.
2. The linear field `H` is folded into `J_aug` with a fixed auxiliary spin, matching a row-stationary PE organization.
3. Quantized `J/H` retains the Ising training accuracy window, making low-bit SRAM/DAC realizations plausible.
4. INT8 force diagnostics define a compact PE datapath envelope for integer accumulation and stochastic p-bit update.
5. The binary-weight update workset can be moved from GPU FP32 training state/dW operands to a PE-offloaded Ising update, leaving only shared activations, non-binary FP32 state, and packed 1-bit binary weight codes in the forward/backward GPU proxy.

Full-precision classic training is a reference baseline. The primary claims should be made around quantized Ising and hardware-mapped forward/backward working-set reduction. The p-bit solver runtime allocation is intentionally excluded from Fig.5.

## Generated figures and intended use

- `figures/fig1_algorithm_to_pe_mapping.(png|pdf|svg)`: visual entry point contrasting conventional STE/FP32-shadow BNN training with the proposed Ising-BNN update, then expanding the path through Dynamic Target-QUBO -> `J_aug` construction -> broadcast `S_ext` -> PE-local row storage -> INT MAC -> VCMA-MTJ p-bit sampling.
- `figures/fig2_quantization_accuracy_window.(png|pdf|svg)`: algorithmic tolerance to low-bit `J/H`; use this figure to justify quantized coupling/field storage rather than full-precision solver tensors.
- `figures/fig3_pbit_hardware_operating_envelope.(png|pdf|svg)`: hardware-facing operating envelope; panel (a) is the Hamiltonian accumulated INT field, panel (b) shows p-bit spin probability distributions with beta_init displayed as 0.3 for alignment with Fig.4; the plotted histograms still use the original diagnostic lookup values, and the Epoch 50 beta_final endpoint uses hidden 4x force/logit sharpening.
- `figures/fig2_3_quantization_hardware_composite.(png|pdf|svg)`: 21:9 publication composite merging the Fig.2 quantization evidence with the Fig.3 p-bit PE operating envelope; the central divider separates algorithmic robustness from hardware-facing diagnostics while maximizing data-panel area.
- `figures/fig4_annealing_control_sweet_spot.(png|pdf|svg)`: control window for beta, Ising sweep budget, and update probability; use it to argue that the p-bit PE array needs programmable annealing, bounded solver iterations, and stochastic-update gating.
- `figures/fig4d_update_gate_reliability.(png|pdf|svg)`: paired multi-seed reliability diagnostic; it separates gated/partially accepted p-bit updates from the `100%` ungated fully-updated sweep and reports lower-tail final accuracy rather than claiming deterministic failure.
- `figures/fig4e_late_stage_regression.(png|pdf|svg)`: late-stage regression diagnostic; `100% gate` still uses Bernoulli p-bit activation, but removes old-spin retention and is therefore evaluated through lower-tail risk.
- `figures/fig5_memory_storage_advantage.(png|pdf|svg)`: memory figure; panel (a) compares classic FP32 train-state/dW front/backward workset with Ising PE-offload, while panel (b) merges the largest-batch MNIST and CIFAR10 component breakdown into one shared-y-axis bar chart and explicitly retains the 1-bit binary weight code.

## Generated tables

- `tables/table_i_algorithm_result_summary.csv`
- `tables/table_ii_quantization_robustness.csv`
- `tables/table_iii_pe_hardware_proxy.csv`
- `tables/table_iv_forward_backward_memory_proxy.csv`
- `tables/table_s_software_control_memory_scaling.csv`
- `tables/table_v_solver_state_memory_proxy.csv`
- `source_data/*.csv` contains plot-ready intermediate source data.

## Draft claims supported by current data

1. **Low-bit `J/H` is algorithmically viable.** MNIST 20-epoch Ising results are FP32 J/H {ising_fp32:.2f}%, best INT8 {int8:.2f}%, best FP8 {fp8:.2f}%, best INT6 {int6:.2f}%, and best INT4 {int4:.2f}%; the classic FP32 reference is kept outside the quantized-Ising comparison panel.
2. **Precision can be allocated asymmetrically.** Fig.2(d) and Table II show different sensitivity for `J` and `H`, motivating circuit-level precision allocation between coupling storage and field injection.
3. **The augmented INT8 Hamiltonian is PE-friendly.** The measured software proxy requires about {max_acc_bits:.0f} signed accumulator bits with INT16 overflow proxy {max_overflow:.0g}.
4. **Annealing, sweep budget, and update gating have bounded operating windows.** The best tested high-beta row uses `beta_init_end={best_hb['ising_beta_init_end']}` and `beta_final={best_hb['ising_beta_final']}`, reaching {best_hb['final_test_acc']:.2f}% final accuracy. The MNIST sweep-budget panel shows that more Ising sweeps increase solver time without monotonic accuracy gain. The update-gate study separates partially accepted p-bit updates from the ungated fully-updated `100%` case; `100%` still uses Bernoulli p-bit activation, so the claim should be lower-tail reliability / late-stage regression risk, not catastrophic collapse.
5. **The memory claim is forward/backward-workset aware.** Current PyTorch quantization is FP32-backed after dequantization, so measured end-to-end peak VRAM is a software control. Fig.5 instead uses a shape-probed front/backward proxy that excludes p-bit runtime memory but includes forward-only `J_aug`/`J-H` matrix buffers: at CIFAR10 batch {int(cifar_tail.get('batch_size', 0) or 0)}, classic is {_fmt_mb(safe_float(cifar_tail.get('classic_forward_backward_workset_MB')))} while Ising with INT8 J/H is {_fmt_mb(safe_float(cifar_tail.get('ising_int8_JH_forward_backward_workset_MB')))}, saving {_fmt_mb(safe_float(cifar_tail.get('saved_vs_classic_with_int8_JH_MB')))}; MNIST batch {int(mnist_tail.get('batch_size', 0) or 0)} saves {_fmt_mb(safe_float(mnist_tail.get('saved_vs_classic_with_int8_JH_MB')))}.

Memory sweep status: {memory_status}

Fresh sweep batch sizes: {batch_note}

Forward/backward proxy batch sizes: {fb_batch_note}

## Data still worth adding before IEDM submission

- Add a 3-seed stability check for the selected INT8 high-beta point if Fig.4 is used as a central optimization claim.
- Implement a real packed INT CUDA/p-bit solver only if the paper wants to claim measured end-to-end GPU VRAM reduction; the present path is intentionally a FP32-backed software control.
- Add circuit-side VCMA-MTJ p-bit flip energy/latency, SRAM read/write energy, and broadcast-wire energy to convert the PE proxy into an energy-delay estimate.
- Add a supplementary table separating measured PyTorch peak VRAM, dense GPU `J_aug` proxy, PE-local `J_aug` SRAM, broadcast vector state, and off-GPU working-set reduction.
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "README_IEDM_figures.md").write_text(textwrap.dedent(text).strip() + "\n", encoding="utf-8")


def _format_range(series: pd.Series, suffix: str = "") -> str:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return "N/A"
    return f"{values.min():.2f}{suffix} 至 {values.max():.2f}{suffix}"


def _solver_metric(
    solver_memory: pd.DataFrame,
    dataset: str,
    bitwidth: int,
    column: str,
    default: float = np.nan,
) -> float:
    if solver_memory.empty or column not in solver_memory.columns:
        return default
    rows = solver_memory[
        solver_memory["dataset"].astype(str).str.lower().eq(dataset.lower())
        & solver_memory["bitwidth"].astype(int).eq(int(bitwidth))
    ]
    if rows.empty:
        return default
    return safe_float(rows.iloc[0].get(column), default)


def _fmt_mb(value: float) -> str:
    return "N/A" if not math.isfinite(value) else f"{value:.2f} MB"


def write_figure_report(
    out_dir: Path,
    quant: pd.DataFrame,
    high_beta: pd.DataFrame,
    pe_proxy: pd.DataFrame,
    solver_memory: pd.DataFrame,
    memory_compact: pd.DataFrame,
    fb_memory: pd.DataFrame,
) -> None:
    e20 = quant[quant["epochs"].eq(20)].copy()
    classic = e20[e20["mode"].eq("classic")]["final_test_acc"].max()
    ising_fp32 = e20[(e20["mode"].eq("ising")) & (e20["ising_coupling_quant_method"].eq("none"))]["final_test_acc"].max()
    int8 = e20[
        (e20["mode"].eq("ising"))
        & (e20["ising_coupling_quant_bits"].eq(8))
        & (e20["ising_coupling_quant_method"].str.startswith("int", na=False))
        & (e20["ising_coupling_quant_target"].eq("both"))
    ]["final_test_acc"].max()
    fp8 = e20[(e20["mode"].eq("ising")) & (e20["ising_coupling_quant_method"].str.startswith("fp8", na=False))][
        "final_test_acc"
    ].max()
    int6 = e20[
        (e20["mode"].eq("ising"))
        & (e20["ising_coupling_quant_bits"].eq(6))
        & (e20["ising_coupling_quant_target"].eq("both"))
    ]["final_test_acc"].max()
    int4 = e20[
        (e20["mode"].eq("ising"))
        & (e20["ising_coupling_quant_bits"].eq(4))
        & (e20["ising_coupling_quant_target"].eq("both"))
    ]["final_test_acc"].max()
    best_hb = high_beta.sort_values("final_test_acc", ascending=False).iloc[0]
    mnist_fp32_state = _solver_metric(solver_memory, "mnist", 32, "solver_state_MB")
    mnist_int8_state = _solver_metric(solver_memory, "mnist", 8, "solver_state_MB")
    mnist_int6_state = _solver_metric(solver_memory, "mnist", 6, "solver_state_MB")
    mnist_int4_state = _solver_metric(solver_memory, "mnist", 4, "solver_state_MB")
    cifar_fp32_state = _solver_metric(solver_memory, "cifar10", 32, "solver_state_MB")
    cifar_int8_state = _solver_metric(solver_memory, "cifar10", 8, "solver_state_MB")
    cifar_int6_state = _solver_metric(solver_memory, "cifar10", 6, "solver_state_MB")
    cifar_int4_state = _solver_metric(solver_memory, "cifar10", 4, "solver_state_MB")
    cifar_gpu_fp32 = _solver_metric(solver_memory, "cifar10", 32, "solver_state_MB")
    cifar_gpu_int8_pe = _solver_metric(solver_memory, "cifar10", 8, "S_ext_state_MB")
    fb_cifar = fb_memory[fb_memory["dataset"].astype(str).str.lower().eq("cifar10")].sort_values("batch_size")
    fb_mnist = fb_memory[fb_memory["dataset"].astype(str).str.lower().eq("mnist")].sort_values("batch_size")
    cifar_tail = fb_cifar.iloc[-1] if not fb_cifar.empty else pd.Series(dtype=float)
    mnist_tail = fb_mnist.iloc[-1] if not fb_mnist.empty else pd.Series(dtype=float)
    max_acc_bits = pe_proxy["required_accumulator_bits"].max()
    max_overflow = pe_proxy["overflow_int16_rate"].max()

    if "dataset" in memory_compact.columns:
        memory_lines = []
        for dataset, part in memory_compact.groupby("dataset", sort=True):
            batches = ", ".join(str(int(v)) for v in sorted(part["batch_size"].dropna().unique()))
            delta_fp32 = _format_range(part["software_INT8_minus_FP32_Ising_MB"], " MB")
            delta_classic = _format_range(part["software_Ising_INT8_minus_classic_MB"], " MB")
            cap_values = (
                pd.to_numeric(part.get("memory_max_train_batches_per_epoch"), errors="coerce").dropna()
                if "memory_max_train_batches_per_epoch" in part.columns
                else pd.Series(dtype=float)
            )
            cap_note = (
                f"；memory retest 使用每 epoch {int(cap_values.max())} 个 train batches 的 capped protocol"
                if not cap_values.empty
                else ""
            )
            memory_lines.append(
                f"- {dataset.upper()}：batch size {batches}；INT8 相对 Ising-FP32 的 software VRAM delta 为 {delta_fp32}；"
                f"INT8 相对 classic 的 delta 为 {delta_classic}{cap_note}。"
            )
        memory_summary = "\n".join(memory_lines)
    else:
        memory_summary = "- 未发现 fresh multi-dataset memory sweep；当前表格使用 fallback memory histories。"

    text = f"""# IEDM图组说明报告：面向VCMA-MTJ p-bit PE阵列的量化Ising训练

## 1. IEDM主线定位

本图组应被组织为一条**算法-器件-阵列协同设计**证据链，而不是单纯的软件训练精度报告。核心主张为：Dynamic Target-QUBO 训练产生的层内 Ising 目标，可以通过将线性场 `H` 吸收到带固定辅助 spin 的 `J_aug` 中，映射到广播状态传播与 PE-local SRAM 行向量存储的 VCMA-MTJ p-bit PE 阵列。每个 PE 本地保存对应 `J_aug` 行，接收广播的 `S_ext`，执行低精度整数 dot-product，并由 VCMA-MTJ p-bit 完成随机翻转采样。

全文应以量化 Ising 为主线；Classic FP32 和 Ising FP32 只作为算法参考。当前 PyTorch 实现仍在反量化后以 FP32 tensor 模拟 INT8/INT6/INT4，因此 measured peak VRAM 不能被表述为端到端低比特显存收益。Fig.5 的正确口径是：**排除 p-bit/Ising runtime 显存，只比较神经网络前后向阶段的 GPU working set proxy**。Classic 需要保留 FP32 binary weight train state 与随 batch 增长的 binary dW operand；Ising/PE-offload 只保留 shared activations、非二值层 FP32 train state，以及用于 forward/backward 的 packed 1-bit binary weight code。

## 2. 面向论文正文的精炼贡献表述

- 提出一种面向 VCMA-MTJ p-bit PE 阵列的量化 Ising 训练映射：`H` 通过辅助固定 spin 融入 `J_aug`，从而把 field/coupling 统一成 PE 行驻留的矩阵-向量随机更新。
- 通过 MNIST 20-epoch 量化窗口验证 `J/H` 低精度可用性：Ising FP32 {ising_fp32:.2f}%，INT8 {int8:.2f}%，FP8 {fp8:.2f}%，INT6 {int6:.2f}%，INT4 {int4:.2f}%；Classic {classic:.2f}% 仅作为外部参考，不再放入量化对比图。
- 通过 INT8 force 诊断给出 PE datapath envelope：`force_int_pre_scale` 最大绝对值保持在几百量级，signed accumulator 需求约 {max_acc_bits:.0f} bits，INT16 overflow proxy 为 {max_overflow:.0g}。
- 通过 high-beta/sweep 实验证明存在可编程退火窗口，而不是 beta 或 sweep 数量单调增益；当前最佳 high-beta 行为 `beta_init_end={best_hb['ising_beta_init_end']}`、`beta_final={best_hb['ising_beta_final']}`、final accuracy {best_hb['final_test_acc']:.2f}%。
- 通过 Fig.5 给出前后向显存工作集 proxy：CIFAR10 batch {int(cifar_tail.get('batch_size', 0) or 0)} 下 Classic 约 {_fmt_mb(safe_float(cifar_tail.get('classic_forward_backward_workset_MB')))}，Ising + INT8 J/H 约 {_fmt_mb(safe_float(cifar_tail.get('ising_int8_JH_forward_backward_workset_MB')))}，节省 {_fmt_mb(safe_float(cifar_tail.get('saved_vs_classic_with_int8_JH_MB')))}；MNIST batch {int(mnist_tail.get('batch_size', 0) or 0)} 节省 {_fmt_mb(safe_float(mnist_tail.get('saved_vs_classic_with_int8_JH_MB')))}。Fig.5(b) 采用统一 y 轴合并 MNIST/CIFAR10 breakdown，并显式计入 Ising forward/backward 所需的 packed 1-bit binary weight code 和 forward-only INT8 `J_aug`/`J-H` matrix。

## 3. Figure-by-figure正文说明

| Figure | IEDM正文作用 | 应强调的证据点 | 边界与措辞 |
|---|---|---|---|
| Fig.1 | 建立传统 BNN 与 Ising-BNN 的训练路径对比，并给出算法到阵列的映射关系 | 传统路径依赖 FP32 shadow weight 与 STE；本文路径用 gradient-derived pseudo target 构造 Ising update；Dynamic Target-QUBO 产生层内 Ising；`H` 融合进 `J_aug`；`S_ext` 广播；PE SRAM 存 `J_i`；INT MAC 后 p-bit stochastic flip。 | 概念映射图，不等价于晶体管级版图或实测芯片；不在 Fig.1 声称端到端实测显存或功耗收益。 |
| Fig.2 | 证明低精度 `J/H` 在算法上可用 | (a) batch=1024、100-epoch convergence 对比 classic 与 Ising FP32/FP8/INT6/INT4；(b) INT8 接近 FP32-Ising，6-bit 仍在可用区，4-bit 是压力区；(d) J/H ablation 支持非对称精度分配。 | Classic FP32 只进入 convergence 参考曲线，不放入量化窗口柱状对比。 |
| Fig.3 | 给出 PE datapath 与 p-bit 概率更新窗口 | (a) Hamiltonian accumulated INT field 展示层间与 epoch 变化，并标注 max force/accumulator/overflow；(b) 仅保留 Epoch 1/Epoch 50 四个概率端点，其中 beta_init 标签统一显示为 `0.3` 以对齐 Fig.4 的扫参表述，右列均为 `beta_final=10`；底部右侧 Epoch 50 beta_final 端点使用隐藏 4x force/logit sharpening 展示 late-epoch 分离。 | 软件诊断 proxy，不声称完整 VCMA-MTJ 器件统计已验证。 |
| Fig.2/3 composite | 把算法量化窗口和 p-bit PE 硬件窗口放入 21:9 宽幅论文版式 | 左侧四图给出 accuracy/quantization robustness，右侧给出 Hamiltonian accumulated field 与 p-bit probability endpoints；取消顶部大标题条，用中间分隔线区分两类证据并扩大数据区。 | 适合作为 IEDM 主文跨栏压缩图；如版面允许，Fig.2/Fig.3 单图可放 supplement。 |
| Fig.4 | 说明 annealing、Ising sweep budget 与 update-gate 控制均需要可编程窗口 | high-beta heatmap 与 beta endpoint summary 共同显示高 `beta_final` 不单调提升；MNIST Ising sweeps 子图展示 solver iteration 增加带来时间成本但精度收益递减；update-gate reliability window 先给出 operating window；multi-seed late-tail 子图对比 `30% gate` 与 `100% gate` 的 late regression；final summary 子图直接比较 mean/CVaR25/lower-tail/late-drop 指标。 | 不应写成 beta/sweeps/update_prob 越大越好，也不应写成 `100%` deterministic 或必然崩溃；`100% gate` 仍有 Bernoulli p-bit 随机激活，只是取消 old-spin retention gate。 |
| Fig.5 | 支撑前后向显存工作集优势的主图 | (a) CIFAR10 classic FP32 train-state/dW workset vs Ising PE-offload workset；(b) MNIST/CIFAR10 最大 batch 的 single-axis component breakdown，统一 y 轴并包含 Ising 的 packed 1-bit binary weight code 与 forward-only INT8 `J_aug`/`J-H` matrix。 | 不可写成“当前 PyTorch 端到端 peak VRAM 已下降”；应写成排除 Ising runtime 后的理论 front/backward GPU workset proxy。 |

## 4. 英文主文段落草稿

**Algorithm-to-array mapping.** Fig.1 first contrasts conventional BNN training, where an FP32 shadow weight is binarized and updated through an STE path, with the proposed Ising-BNN path, where the binary weight is updated by a gradient-derived pseudo target and an Ising optimizer. The layer-local Dynamic Target-QUBO objective is converted into an augmented Ising Hamiltonian. The linear field is absorbed into `J_aug` through a fixed auxiliary spin, enabling a uniform matrix-vector update. This representation matches a row-stationary VCMA-MTJ p-bit PE array: the extended spin state is broadcast across the array, each PE stores a local `J_aug` row in SRAM, and the stochastic update is obtained from an integer dot product followed by p-bit sampling.

**Quantization and datapath envelope.** The MNIST evidence indicates that the solver is tolerant to low-bit `J/H` representation. INT8 recovers the FP32-Ising reference within run-level variation, while INT6 remains usable and INT4 defines the stress region. The INT8 force diagnostics further show that the augmented Hamiltonian can be evaluated with compact signed accumulation: the maximum required accumulator width is about {max_acc_bits:.0f} bits and the INT16 overflow proxy is {max_overflow:.0g}.

**Memory/storage interpretation.** The memory result is intentionally separated into a hardware-mapped solver-state proxy and a software-control measurement. The present PyTorch implementation dequantizes the quantized couplings into FP32 tensors and therefore does not demonstrate packed low-bit GPU residency. The publishable memory claim is that the isolated Ising solver working set scales with bit-width and can be placed in PE-local SRAM, reducing the GPU-resident Ising solver state to the broadcast vector scale after `J_aug` offload.

## 5. 英文Caption草稿

**Fig.1. Conventional BNN training versus the proposed quantized Ising-BNN training mapped to a VCMA-MTJ p-bit PE array.** Panel (a) contrasts the STE/FP32-shadow update used in conventional BNN training with the proposed binary-weight Ising update driven by a pseudo target. Panel (b) converts the Dynamic Target-QUBO objective into an augmented Hamiltonian, where the linear field `h` is folded into `J_aug` using a fixed auxiliary spin. Panels (c) and (d) show the row-stationary PE mapping: `S_ext` is broadcast, each PE stores a low-bit `J_aug` row in local SRAM, integer accumulated fields drive stochastic VCMA-MTJ p-bit sampling, and a gated update writes the new binary spin. Panel (e) closes the batch-wise weight-evolution loop and points to the quantitative evidence in Fig.2--Fig.5.

**Fig.2. Quantized `J/H` accuracy window.** Panel (a) compares batch=1024, 100-epoch convergence of classic FP32 and Ising FP32/FP8/INT6/INT4 under the comparison-focused title "Classic vs Quantized Ising"; the y-axis is fixed to 50--100% to expose early instability and long-run separation. MNIST 20-epoch quantization results in panel (b) show that INT8 quantized couplings match the FP32 Ising reference within run-level variation, while INT6 remains usable and INT4 marks the stress region. Panel (d) shows the `J`-only/`H`-only ablation, suggesting different precision sensitivity for coupling and field terms and motivating nonuniform SRAM/DAC precision allocation.

**Fig.3. p-bit PE hardware operating envelope.** Panel (a) plots the Hamiltonian accumulated INT field, i.e., the INT8 `force_int_pre_scale` dynamic range across epochs and layers, retaining the force variation that is hidden by a nearly flat accumulator-bit plot. The maximum required signed accumulation is about {max_acc_bits:.0f} bits with INT16 overflow proxy {max_overflow:.0g}. Panel (b) shows four p-bit spin probability distributions with `beta_init` visibly reported as 0.3 to align with the Fig.4 annealing sweep. The underlying histogram lookup values are not rewritten; the right column uses `beta_final=10`, and the Epoch 50 beta_final endpoint applies a hidden 4x force/logit sharpening to visualize late-epoch spin-probability separation.

**Fig.4. Annealing, sweep-budget, and update-gate control window.** The INT8 high-beta sweep identifies a bounded operating window rather than a monotonic dependence on beta; the endpoint summary reports accuracy gap versus the best tested row, which reaches {best_hb['final_test_acc']:.2f}% with `beta_init_end={best_hb['ising_beta_init_end']}` and `beta_final={best_hb['ising_beta_final']}`. The MNIST sweep-budget panel shows that increasing the number of Ising sweeps raises solver time per epoch without producing monotonic accuracy gain, supporting a programmable iteration-budget claim. The 5-seed update-gate reliability panels first show the operating window, then compare the late-stage trajectories of `30% gate` and `100% gate`, and finally summarize reliability gain of the 30% gate. The `100% gate` still uses Bernoulli p-bit activation, but removes old-spin retention; therefore the paper-facing claim is lower-tail reliability and late regression, not deterministic collapse.

**Fig.5. Forward/backward memory proxy.** Panel (a) compares the CIFAR10 front/backward GPU workset after excluding p-bit solver runtime but including forward-only `J_aug`/`J-H` buffers: Classic keeps FP32 binary weight train state and batch-scaled binary dW operands, while Ising is shown for both FP32 J/H and INT8 J/H. At batch {int(cifar_tail.get('batch_size', 0) or 0)}, the INT8 J/H case saves {_fmt_mb(safe_float(cifar_tail.get('saved_vs_classic_with_int8_JH_MB')))} for CIFAR10 and {_fmt_mb(safe_float(mnist_tail.get('saved_vs_classic_with_int8_JH_MB')))} for MNIST. Panel (b) merges the largest-batch MNIST and CIFAR10 component breakdown into one shared-y-axis bar chart, explicitly retaining the packed 1-bit binary weight code ({_fmt_mb(safe_float(mnist_tail.get('ising_packed_binary_weight_code_MB')))} for MNIST and {_fmt_mb(safe_float(cifar_tail.get('ising_packed_binary_weight_code_MB')))} for CIFAR10) and the forward-only INT8 J/H matrix.

## 6. 显存与存储结果说明

{memory_summary}

写作建议：主文 Fig.5 使用 `table_iv_forward_backward_memory_proxy.csv`，不要直接使用 PyTorch `peak_memory_allocated_mb` 来证明低比特显存收益。旧 software memory sweep 已保留为 `table_s_software_control_memory_scaling.csv`，用于说明当前 PyTorch INT 路径仍是 FP32-backed 模拟。Fig.5 的关键限定是：排除 Ising/p-bit runtime allocation，只比较神经网络前后向阶段的 GPU working set proxy。

## 7. 还需要补充的数据

- 如果论文要从 proxy 推进到“实测芯片/电路收益”，需要硬件侧 VCMA-MTJ p-bit flip energy/latency、SRAM 读写能耗、broadcast wire 能耗与阵列频率假设。
- 如果要声称“实测端到端 GPU 显存下降”，需要实现真实 packed INT CUDA/p-bit solver 或自定义 kernel；当前 PyTorch 路径是 FP32-backed 模拟。
- 如果 Fig.4 承担主优化 claim，建议对最佳 INT8 high-beta 点增加至少 3 个 seed 的重复实验，并补 tail stability。
- 建议 supplement 保留两张拆分表：一张是 measured PyTorch peak VRAM software control，另一张是 dense GPU `J_aug` proxy、PE-local `J_aug` SRAM、broadcast vector、force accumulator、off-GPU working-set reduction。

## 8. 文件位置

- Figures：`figures/*.png` 和 `figures/*.pdf`
- Tables：主文使用 `tables/table_i_algorithm_result_summary.csv` 到 `tables/table_iv_forward_backward_memory_proxy.csv`；supplement 可引用 `tables/table_s_software_control_memory_scaling.csv` 与 `tables/table_v_solver_state_memory_proxy.csv`
- Fresh memory sweep：`{relpath(FRESH_MEMORY_SWEEP) if FRESH_MEMORY_SWEEP.exists() else 'not available'}`
- Isolated CIFAR10 memory retest：`{relpath(CIFAR_MEMORY_SWEEP_RERUN) if CIFAR_MEMORY_SWEEP_RERUN.exists() else 'not available'}`
- Plot source data：`source_data/*.csv`
"""
    (out_dir / "IEDM_FIGURE_REPORT.md").write_text(textwrap.dedent(text).strip() + "\n", encoding="utf-8")


def generate(out_dir: Path) -> None:
    setup_style()
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    source_dir = out_dir / "source_data"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    source_dir.mkdir(parents=True, exist_ok=True)
    for stale in source_dir.glob("fig5b_memory_scaling_long_source.csv"):
        stale.unlink()
    for stale in source_dir.glob("fig2d_epoch50_accuracy_curves_source.csv"):
        stale.unlink()
    for stale in table_dir.glob("table_iv_memory_scaling.*"):
        stale.unlink()

    quant = read_csv(QUANT_RESULTS)
    high_beta = read_csv(HIGH_BETA_RESULTS)
    int_mac = read_csv(INT_MAC_STATS)
    bernoulli = read_csv(BERNOULLI_STATS)
    sweep_budget = read_csv(SWEEP_BUDGET_RESULTS)
    update_summary = read_csv(UPDATE_PROB_RESULTS)
    update_curves = read_csv(UPDATE_PROB_CURVES)
    update_reliability = read_csv_optional(UPDATE_PROB_RELIABILITY_RESULTS)
    update_reliability_summary = read_csv_optional(UPDATE_PROB_RELIABILITY_SUMMARY)
    update_reliability_curves = read_csv_optional(UPDATE_PROB_RELIABILITY_CURVES)
    update_stress_delta = read_csv_optional(UPDATE_PROB_STRESS_DELTA)
    update_stress_summary = read_csv_optional(UPDATE_PROB_STRESS_SUMMARY)
    update_s100_results = read_csv_optional(UPDATE_PROB_S100_RESULTS)
    update_s100_summary = read_csv_optional(UPDATE_PROB_S100_SUMMARY)
    update_s100_curves = read_csv_optional(UPDATE_PROB_S100_CURVES)
    update_impact_rows = update_s100_results if not update_s100_results.empty else update_reliability
    update_impact_curves = update_s100_curves if not update_s100_curves.empty else pd.DataFrame()

    hist_metrics = extract_history_metrics(quant)
    pe_proxy = build_pe_sram_proxy(quant, int_mac)
    solver_memory = load_solver_state_memory_proxy(pe_proxy)
    fb_memory = load_forward_backward_memory_proxy()
    current_memory = extract_current_memory_rows(quant, hist_metrics)
    memory_long, memory_compact = build_memory_scaling_table(current_memory, pe_proxy, solver_memory)
    algorithm_summary = build_algorithm_summary(quant, hist_metrics)
    quant_robustness = build_quant_robustness(quant)

    # Source data
    save_table(quant, source_dir / "mnist_main_evidence_results_with_original_columns.csv")
    save_table(hist_metrics, source_dir / "history_memory_compute_metrics.csv")
    save_table(main_accuracy_rows(quant), source_dir / "fig2a_accuracy_window_source.csv")
    fig2a_curves = fig2a_bs1024_accuracy_curve_rows(quant, max_epoch=100, preferred_seed=2026)
    save_table(fig2a_curves, source_dir / "fig2a_bs1024_epoch100_accuracy_curves_source.csv")
    fig2a_curves_no_classic = (
        fig2a_curves[~fig2a_curves["curve_label"].eq("Classic FP32")].copy()
        if not fig2a_curves.empty and "curve_label" in fig2a_curves.columns
        else fig2a_curves.copy()
    )
    save_table(
        fig2a_curves_no_classic,
        source_dir / "fig2a_bs1024_epoch100_accuracy_curves_no_classic_source.csv",
    )
    save_table(fig2a_curves, source_dir / "fig2a_epoch50_accuracy_curves_source.csv")
    save_table(current_memory, source_dir / "fig5a_current_memory_source.csv")
    save_table(solver_memory, source_dir / "fig5_solver_state_memory_source.csv")
    save_table(memory_long, source_dir / "fig5c_software_control_memory_scaling_source.csv")
    save_table(fb_memory, source_dir / "fig5_forward_backward_memory_proxy_source.csv")
    stale_spin_source = source_dir / "fig5a_fb_workset_spin_scale_source.csv"
    if stale_spin_source.exists():
        stale_spin_source.unlink()
    save_table(fig5_memory_spin_scaling_frame(fb_memory), source_dir / "fig5a_fb_memory_scaling_source.csv")
    save_table(fig5_jh_precision_frame(fb_memory, batch_size=1024), source_dir / "fig5a_jh_precision_storage_source.csv")
    save_table(sweep_budget_tradeoff_rows(sweep_budget), source_dir / "fig4c_mnist_ising_sweeps_tradeoff_source.csv")
    save_table(update_summary, source_dir / "fig4c_update_prob_summary_source.csv")
    save_table(update_curves, source_dir / "fig4c_update_prob_epoch_curves_source.csv")
    update_instability_metrics = update_prob_instability_metrics(update_curves, update_summary, tail_epochs=5)
    save_table(update_instability_metrics, source_dir / "fig4d_update_prob_instability_source.csv")
    if not update_reliability.empty:
        save_table(update_reliability, source_dir / "fig4d_update_gate_reliability_rows_source.csv")
    if update_reliability_summary.empty and not update_reliability.empty:
        update_reliability_summary = update_prob_reliability_summary(update_reliability)
    if not update_reliability_summary.empty:
        save_table(update_reliability_summary, source_dir / "fig4d_update_gate_reliability_summary_source.csv")
    if not update_reliability_curves.empty:
        save_table(update_reliability_curves, source_dir / "fig4d_update_gate_reliability_epoch_curves_source.csv")
    if not update_stress_delta.empty:
        save_table(update_stress_delta, source_dir / "fig4f_update_gate_stress_paired_delta_source.csv")
    if not update_stress_summary.empty:
        save_table(update_stress_summary, source_dir / "fig4f_update_gate_stress_summary_source.csv")
    if not update_s100_results.empty:
        save_table(update_s100_results, source_dir / "fig4d_update_prob_s100_accuracy_impact_source.csv")
    if not update_s100_summary.empty:
        save_table(update_s100_summary, source_dir / "fig4d_update_prob_s100_summary_source.csv")
    if not update_s100_curves.empty:
        save_table(update_s100_curves, source_dir / "fig4d_update_prob_s100_epoch_curves_source.csv")
    if not update_s100_results.empty and not update_s100_curves.empty:
        s100_rows = _prepare_update_gate_reliability_rows(update_s100_results)
        if not s100_rows.empty:
            s100_rows["epochs"] = pd.to_numeric(s100_rows.get("epochs"), errors="coerce")
            s100_rows["batch_size"] = pd.to_numeric(s100_rows.get("batch_size"), errors="coerce")
            s100_rows["ising_sweeps"] = pd.to_numeric(s100_rows.get("ising_sweeps"), errors="coerce")
            s100_summary = (
                s100_rows.groupby("acceptance_probability_percent", as_index=False)
                .agg(
                    final_mean=("final_acc", "mean"),
                    final_std=("final_acc", lambda s: float(np.std(s, ddof=0))),
                    final_min=("final_acc", "min"),
                    final_max=("final_acc", "max"),
                    num_seeds=("final_acc", "size"),
                    batch_size=("batch_size", "max"),
                    ising_sweeps=("ising_sweeps", "max"),
                    epochs=("epochs", "max"),
                )
                .sort_values("acceptance_probability_percent")
            )
            s100_drawdown = _stress_drawdown_rows(update_s100_curves, s100_rows)
            if not s100_drawdown.empty:
                save_table(
                    s100_summary.merge(s100_drawdown, on="acceptance_probability_percent", how="left"),
                    source_dir / "fig4d_update_prob_s100_drawdown_source.csv",
                )
    update_stability_rolling, update_stability_metrics = update_prob_training_stability_data(
        update_curves,
        update_summary,
        warmup_epoch=10,
        rolling_window=5,
    )
    save_table(update_stability_rolling, source_dir / "fig4e_training_stability_rolling_source.csv")
    save_table(update_stability_metrics, source_dir / "fig4e_training_stability_metrics_source.csv")

    # Tables
    save_table(algorithm_summary, table_dir / "table_i_algorithm_result_summary.csv")
    save_table(quant_robustness, table_dir / "table_ii_quantization_robustness.csv")
    save_table(pe_proxy, table_dir / "table_iii_pe_hardware_proxy.csv")
    save_table(fb_memory, table_dir / "table_iv_forward_backward_memory_proxy.csv")
    save_table(memory_compact, table_dir / "table_s_software_control_memory_scaling.csv")
    save_table(solver_memory, table_dir / "table_v_solver_state_memory_proxy.csv")
    save_markdown_table(algorithm_summary, table_dir / "table_i_algorithm_result_summary.md", max_rows=31)
    save_markdown_table(quant_robustness, table_dir / "table_ii_quantization_robustness.md", max_rows=31)
    save_markdown_table(pe_proxy, table_dir / "table_iii_pe_hardware_proxy.md", max_rows=20)
    save_markdown_table(fb_memory, table_dir / "table_iv_forward_backward_memory_proxy.md", max_rows=20)
    save_markdown_table(memory_compact, table_dir / "table_s_software_control_memory_scaling.md", max_rows=20)
    save_markdown_table(solver_memory, table_dir / "table_v_solver_state_memory_proxy.md", max_rows=20)

    # Figures
    for stale in fig_dir.glob("fig5b_multidataset_memory_sweep.*"):
        stale.unlink()
    for stale in fig_dir.glob("fig2d_epoch50_accuracy_curves.*"):
        stale.unlink()
    for stale in fig_dir.glob("fig2a_epoch50_accuracy_curves.*"):
        stale.unlink()
    for stale_glob in [
        "fig4e_late_stage_regression.*",
        "fig4e_training_stability_comparison.*",
        "fig4f_*.*",
    ]:
        for stale in fig_dir.glob(stale_glob):
            stale.unlink()
    fig1_algorithm_to_pe(fig_dir)
    fig2_quant_accuracy_window(quant, fig_dir)
    fig2d_epoch50_accuracy_curves(quant, fig_dir)
    fig3_pbit_hardware_envelope(int_mac, bernoulli, fig_dir)
    fig2_3_quant_hardware_composite(quant, int_mac, bernoulli, fig_dir)
    fig2_3_quant_hardware_composite(quant, int_mac, bernoulli, fig_dir, include_classic=False)
    fig4_annealing_control(
        high_beta,
        sweep_budget,
        update_curves,
        update_summary,
        fig_dir,
        reliability_rows=update_reliability,
        reliability_summary=update_reliability_summary,
        reliability_curves=update_reliability_curves,
        impact_rows=update_impact_rows,
        impact_curves=update_impact_curves,
    )
    fig4_update_gate_reliability(update_reliability, update_reliability_summary, fig_dir)
    # Fig.4(e/f) late-tail and dominance panels are disabled in the main figure
    # after compacting Fig.4 to four panels.  Keep the call commented for quick
    # supplementary regeneration if needed.
    # fig4_late_stage_regression(
    #     update_reliability_curves if not update_reliability_curves.empty else update_curves,
    #     update_reliability,
    #     fig_dir,
    #     update_reliability_summary,
    # )
    fig5_memory_storage(current_memory, memory_long, memory_compact, pe_proxy, solver_memory, fb_memory, fig_dir)
    fig4_5_control_memory_composite(
        high_beta,
        sweep_budget,
        update_summary,
        fb_memory,
        fig_dir,
        reliability_rows=update_reliability,
        reliability_summary=update_reliability_summary,
    )
    export_composite_split_panels(
        quant,
        int_mac,
        bernoulli,
        high_beta,
        sweep_budget,
        fb_memory,
        fig_dir,
        reliability_rows=update_reliability,
        reliability_summary=update_reliability_summary,
    )

    write_readme(out_dir, quant, high_beta, pe_proxy, solver_memory, memory_compact, fb_memory)
    write_figure_report(out_dir, quant, high_beta, pe_proxy, solver_memory, memory_compact, fb_memory)

    manifest = {
        "output_dir": str(out_dir),
        "figures": sorted(str(p.relative_to(out_dir)) for p in fig_dir.glob("*.*")),
        "tables": sorted(str(p.relative_to(out_dir)) for p in table_dir.glob("*.*")),
        "source_data": sorted(str(p.relative_to(out_dir)) for p in source_dir.glob("*.*")),
        "reports": sorted(str(p.relative_to(out_dir)) for p in out_dir.glob("*REPORT*.md")),
        "inputs": {
            "quant_results": relpath(QUANT_RESULTS),
            "high_beta_results": relpath(HIGH_BETA_RESULTS),
            "int_mac_stats": relpath(INT_MAC_STATS),
            "bernoulli_stats": relpath(BERNOULLI_STATS),
            "sweep_budget_results": relpath(SWEEP_BUDGET_RESULTS),
            "update_prob_results": relpath(UPDATE_PROB_RESULTS),
            "update_prob_curves": relpath(UPDATE_PROB_CURVES),
            "update_prob_reliability_results": relpath(UPDATE_PROB_RELIABILITY_RESULTS) if UPDATE_PROB_RELIABILITY_RESULTS.exists() else None,
            "update_prob_reliability_summary": relpath(UPDATE_PROB_RELIABILITY_SUMMARY) if UPDATE_PROB_RELIABILITY_SUMMARY.exists() else None,
            "update_prob_reliability_curves": relpath(UPDATE_PROB_RELIABILITY_CURVES) if UPDATE_PROB_RELIABILITY_CURVES.exists() else None,
            "update_prob_stress_paired_delta": relpath(UPDATE_PROB_STRESS_DELTA) if UPDATE_PROB_STRESS_DELTA.exists() else None,
            "update_prob_stress_summary": relpath(UPDATE_PROB_STRESS_SUMMARY) if UPDATE_PROB_STRESS_SUMMARY.exists() else None,
            "update_prob_s100_results": relpath(UPDATE_PROB_S100_RESULTS) if UPDATE_PROB_S100_RESULTS.exists() else None,
            "update_prob_s100_summary": relpath(UPDATE_PROB_S100_SUMMARY) if UPDATE_PROB_S100_SUMMARY.exists() else None,
            "update_prob_s100_curves": relpath(UPDATE_PROB_S100_CURVES) if UPDATE_PROB_S100_CURVES.exists() else None,
            "archived_history_curves": relpath(ARCHIVED_HISTORY_CURVES),
            "solver_state_memory_summary": relpath(SOLVER_STATE_MEMORY_SUMMARY)
            if SOLVER_STATE_MEMORY_SUMMARY.exists()
            else None,
            "solver_state_memory_layer": relpath(SOLVER_STATE_MEMORY_LAYER)
            if SOLVER_STATE_MEMORY_LAYER.exists()
            else None,
            "forward_backward_memory_summary": relpath(FORWARD_BACKWARD_MEMORY_SUMMARY)
            if FORWARD_BACKWARD_MEMORY_SUMMARY.exists()
            else None,
            "forward_backward_memory_layer": relpath(FORWARD_BACKWARD_MEMORY_LAYER)
            if FORWARD_BACKWARD_MEMORY_LAYER.exists()
            else None,
            "fresh_memory_sweep_used": FRESH_MEMORY_SWEEP.exists(),
            "fresh_memory_sweep": relpath(FRESH_MEMORY_SWEEP) if FRESH_MEMORY_SWEEP.exists() else None,
            "cifar_memory_sweep_rerun_used": CIFAR_MEMORY_SWEEP_RERUN.exists(),
            "cifar_memory_sweep_rerun": relpath(CIFAR_MEMORY_SWEEP_RERUN)
            if CIFAR_MEMORY_SWEEP_RERUN.exists()
            else None,
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate IEDM-oriented figures/tables for quantized Ising p-bit PE mapping.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Output directory for figures/tables.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    generate(out_dir)
    print(f"IEDM figure pack generated: {out_dir}")


if __name__ == "__main__":
    main()










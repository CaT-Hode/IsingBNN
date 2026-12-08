"""Evidence-first figures combining legacy and shallow-wide Ising results.

The figures are deliberately organized around claims (architecture lift,
algorithm-vs-quantization decomposition, and hardware Pareto behavior), not
around parameter sweeps.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "consolidated" / "iedm_recent_evidence"
PHASE3 = ROOT / "outputs/cifar_shallow_wide_ising/phase3"
LEGACY = ROOT / "outputs/modernized_ising_comparison/formal50/all_results.csv"

COLORS = {
    "classic": "#1f2937",
    "no_accumulator_low": "#2563eb",
    "accumulator_low": "#d97706",
    "accumulator_unquantized": "#059669",
    "legacy_ising": "#9ca3af",
}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.6,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    new = pd.read_csv(PHASE3 / "all_results.csv")
    old = pd.read_csv(LEGACY, encoding="utf-8-sig")
    return new, old


def fig_ising_path_progression(new: pd.DataFrame, old: pd.DataFrame) -> None:
    old_cifar = old[old.dataset.eq("cifar10")]
    old_mean = old_cifar.groupby("variant", as_index=False).final_test_acc.mean()
    old_map = dict(zip(old_mean.variant, old_mean.final_test_acc))
    new_mean = new.groupby("variant", as_index=False).final_test_acc.mean()
    new_map = dict(zip(new_mean.variant, new_mean.final_test_acc))

    labels = ["Legacy Ising\n(BResNet20)", "Shallow-wide\nINT8 + acc.", "Shallow-wide\nunquantized J_aug"]
    values = [old_map["ising_modernized"], new_map["accumulator_low"], new_map["accumulator_unquantized"]]
    colors = [COLORS["legacy_ising"], COLORS["accumulator_low"], COLORS["accumulator_unquantized"]]

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, width=0.68)
    ax.axhline(62.04, color="#dc2626", ls="--", lw=1.0, label="62.04% absolute target")
    ax.set_ylim(55, 87)
    ax.set_ylabel("Mean CIFAR-10 final accuracy (%)")
    ax.set_xticks(x, labels)
    ax.set_title("Accuracy recovery through hardware-aligned Ising refinements")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.annotate(
        f"+{new_map['accumulator_low'] - old_map['ising_modernized']:.2f} pp",
        xy=(1, new_map["accumulator_low"]),
        xytext=(3, 68.0),
        ha="center",
        arrowprops={"arrowstyle": "-", "lw": 1.0, "color": COLORS["accumulator_low"]},
        color=COLORS["accumulator_low"],
    )
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    save(fig, "fig_ising_path_progression_without_classic")


def fig_causal_decomposition(new: pd.DataFrame) -> None:
    means = new.groupby("variant").final_test_acc.mean()
    stages = [
        ("Whole-J_aug\nINT8, no acc.", means["no_accumulator_low"], COLORS["no_accumulator_low"]),
        ("+ 4-bit\naccumulator", means["accumulator_low"], COLORS["accumulator_low"]),
        ("Remove INT8\nquantization", means["accumulator_unquantized"], COLORS["accumulator_unquantized"]),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    x = np.arange(len(stages))
    vals = [v for _, v, _ in stages]
    colors = [c for _, _, c in stages]
    bars = ax.bar(x, vals, color=colors, width=0.62)
    ax.set_ylim(58, 86)
    ax.set_ylabel("Mean final accuracy (%)")
    ax.set_xticks(x, [n for n, _, _ in stages])
    ax.set_title("Causal decomposition inside the Ising path")
    for i, (b, v) in enumerate(zip(bars, vals)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.38, f"{v:.2f}", ha="center", fontsize=8)
        if i:
            delta = vals[i] - vals[i - 1]
            ax.annotate(
                f"{delta:+.2f} pp",
                xy=(i - 0.5, (vals[i] + vals[i - 1]) / 2),
                xytext=(i - 0.5, 83.5 if i == 1 else 69.0),
                ha="center",
                color=colors[i],
                arrowprops={"arrowstyle": "-", "lw": 1.0, "color": colors[i]},
            )
    ax.text(
        0.02,
        0.03,
        "Fixed seeds, model, schedule and pSA path; comparison is restricted to the Ising path.",
        transform=ax.transAxes,
        fontsize=8,
        color="#4b5563",
    )
    fig.tight_layout()
    save(fig, "fig_causal_decomposition_accumulator_vs_quantization")


def fig_pareto(new: pd.DataFrame, old: pd.DataFrame) -> None:
    new_cifar = new.groupby("variant", as_index=False).agg(
        accuracy=("final_test_acc", "mean"),
        time=("mean_ising_time_per_sweep_sec", "mean"),
        memory=("peak_memory_reserved_mb", "mean"),
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels = {
        "no_accumulator_low": "Shallow-wide INT8, no acc.",
        "accumulator_low": "Shallow-wide INT8 + 4-bit acc.",
        "accumulator_unquantized": "Shallow-wide unquantized J_aug",
    }
    for _, r in new_cifar.iterrows():
        if r.variant == "classic":
            continue
        ax.scatter(
            r.time * 1000,
            r.accuracy,
            s=max(45, r.memory / 18),
            c=COLORS[r.variant],
            edgecolor="white",
            linewidth=0.7,
            label=labels.get(r.variant, r.variant),
        )
    ax.axhline(62.04, color="#dc2626", ls="--", lw=1.0, label="62.04% target")
    ax.set_xlabel("Measured Ising time per sweep (ms)")
    ax.set_ylabel("Mean final accuracy (%)")
    ax.set_title("Shallow-wide Ising operating envelope")
    ax.text(
        0.02,
        0.04,
        "Same architecture, 3 seeds; bubble area ∝ reserved VRAM.\n"
        "Software timing is per sweep and is not silicon latency.",
        transform=ax.transAxes,
        fontsize=7.5,
        color="#4b5563",
    )
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_accuracy_latency_memory_pareto")


def fig_hardware_envelope() -> None:
    """Pair a reproducible storage proxy with reported p-bit operating points."""
    table = pd.read_csv(
        ROOT / "outputs/consolidated/iedm_pbit_pe_quantized_ising/tables/table_v_solver_state_memory_proxy.csv"
    )
    table = table[table.storage_mode.isin(["current_fp32_dense", "true_packed_int8", "true_packed_int4"])]
    pivot = table.pivot(index="dataset_label", columns="precision", values="solver_state_MB")
    order = ["FP32 dense", "INT8", "INT4 packed"]
    pivot = pivot.reindex(columns=order)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.6, 3.7), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(pivot.index))
    width = 0.24
    for i, precision in enumerate(order):
        label = "INT4" if precision == "INT4 packed" else precision
        bars = ax0.bar(x + (i - 1) * width, pivot[precision], width, label=label,
                       color=["#9ca3af", COLORS["accumulator_low"], COLORS["accumulator_unquantized"]][i])
        for b, v in zip(bars, pivot[precision]):
            ax0.text(b.get_x() + b.get_width() / 2, v * 1.04, f"{v:.1f}", ha="center", fontsize=7)
    ax0.set_yscale("log")
    ax0.set_ylabel("Resident solver-state proxy (MB, log scale)")
    ax0.set_xticks(x, ["CIFAR-10", "MNIST"])
    ax0.set_title("Whole-$J_{aug}$ storage pressure")
    ax0.legend(frameon=False, loc="upper left")
    ax0.text(0.02, 0.03, "Projection from packed solver-state layout;\nnot CUDA allocator memory.", transform=ax0.transAxes,
             fontsize=7.2, color="#4b5563")

    metrics = [
        ("p-bit Hamming\nerror", 0.52, 1.0, "#2563eb"),
        ("probability\nRMSE", 0.018, 0.05, "#059669"),
        ("PE power\n(μW)", 25.65, 30.0, "#d97706"),
    ]
    y = np.arange(len(metrics))
    vals = [m[1] / m[2] for m in metrics]
    ax1.barh(y, vals, color=[m[3] for m in metrics], alpha=0.9)
    ax1.set_yticks(y, [m[0] for m in metrics])
    ax1.set_xlim(0, 1.05)
    ax1.set_xlabel("Normalized to stated operating bound")
    ax1.set_title("VCMA-MTJ p-bit operating points")
    for yi, (label, value, bound, _) in zip(y, metrics):
        ax1.text(min(value / bound + 0.03, 0.98), yi, f"{value:g}", va="center", fontsize=8)
    ax1.text(
        0.02,
        0.03,
        "Reported device-level points: 70-nm VCMA-MTJ,\nTMR >167%; values require silicon-level validation.",
        transform=ax1.transAxes,
        fontsize=7.2,
        color="#4b5563",
    )
    fig.suptitle("Hardware-aligned Ising evidence: precision, storage and p-bit quality", y=1.02, fontsize=11)
    fig.tight_layout()
    save(fig, "fig_hardware_aligned_operating_envelope")


def fig_mnist_quantization_window() -> None:
    quant_path = ROOT / "outputs/consolidated/mnist_jh_precision_quant_sweep/main_evidence_results.csv"
    q = pd.read_csv(quant_path)
    q = q[(q["epochs"] == 20) & q["mode"].eq("ising")].copy()
    rows = []
    for _, r in q.iterrows():
        method = str(r.ising_coupling_quant_method)
        bits = r.ising_coupling_quant_bits
        if method == "none":
            label, color = "FP32 J/H", "#6b7280"
        elif method == "int_sym_augmented":
            label, color = "INT8 symmetric", COLORS["accumulator_low"]
        elif method == "fp8_e5m2":
            label, color = "FP8 E5M2", "#2563eb"
        elif method == "fp8_e4m3":
            label, color = "FP8 E4M3", "#7c3aed"
        elif method == "int_sym_stochastic_row_h":
            label, color = "INT4 stochastic", "#dc2626"
        else:
            continue
        rows.append((label, float(r.final_test_acc), color))
    summary = pd.DataFrame(rows, columns=["label", "accuracy", "color"]).groupby("label", as_index=False).accuracy.mean()
    order = ["FP32 J/H", "INT8 symmetric", "FP8 E5M2", "FP8 E4M3", "INT4 stochastic"]
    summary["order"] = summary.label.map({x: i for i, x in enumerate(order)})
    summary = summary.sort_values("order")
    palette = {"FP32 J/H": "#6b7280", "INT8 symmetric": COLORS["accumulator_low"], "FP8 E5M2": "#2563eb", "FP8 E4M3": "#7c3aed", "INT4 stochastic": "#dc2626"}
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    x = np.arange(len(summary))
    bars = ax.bar(x, summary.accuracy, color=[palette[v] for v in summary.label], width=0.62)
    ax.set_ylim(97.8, 99.0)
    ax.set_ylabel("Mean MNIST final accuracy (%)")
    ax.set_xticks(x, summary.label)
    ax.set_title("MNIST Ising quantization window: near-flat accuracy across low-bit formats")
    for b, v in zip(bars, summary.accuracy):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", fontsize=8)
    ax.text(0.02, 0.03, "Ising configurations only; no Classic comparison in this panel.", transform=ax.transAxes, fontsize=8, color="#4b5563")
    fig.tight_layout()
    save(fig, "fig_mnist_ising_quantization_window")


def fig_trajectories(new: pd.DataFrame) -> None:
    variant_dirs = {
        "no_accumulator_low": "ising_acc0_qint_sym_augmented_p3fe8000000000000_s4_mu0000000000000000",
        "accumulator_low": "ising_acc4_qint_sym_augmented_p3fe8000000000000_s4_mu3fd0000000000000",
        "accumulator_unquantized": "ising_acc4_qnone_p3fe8000000000000_s4_mu3fd0000000000000",
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for variant, stem in variant_dirs.items():
        curves = []
        for seed in (2026, 2027, 2028):
            matches = list((PHASE3 / "runs").glob(f"cifar_shallow_wide_phase3_{stem}_e50_seed{seed}/history.json"))
            if not matches:
                continue
            hist = json.loads(matches[0].read_text())
            curves.append([float(r["test_acc"]) for r in hist])
        arr = np.asarray(curves)
        if arr.size == 0:
            continue
        mean = arr.mean(axis=0)
        lo, hi = arr.min(axis=0), arr.max(axis=0)
        epochs = np.arange(1, arr.shape[1] + 1)
        ax.plot(epochs, mean, lw=2.0, color=COLORS[variant], label=variant.replace("_", " "))
        ax.fill_between(epochs, lo, hi, color=COLORS[variant], alpha=0.12, linewidth=0)
    ax.axhline(62.04, color="#dc2626", ls="--", lw=1.0, label="62.04% target")
    ax.axvline(35, color="#6b7280", ls=":", lw=0.9)
    ax.text(35.5, 84.0, "late-training window", color="#6b7280", fontsize=8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Three-seed training trajectories: endpoint gain vs late-stage stability")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_three_seed_training_trajectories")


def main() -> None:
    style()
    new, old = load_data()
    fig_ising_path_progression(new, old)
    fig_causal_decomposition(new)
    fig_pareto(new, old)
    fig_hardware_envelope()
    fig_mnist_quantization_window()
    fig_trajectories(new)
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()

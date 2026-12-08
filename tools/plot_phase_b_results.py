"""Publication-grade plotting utilities for Phase B ablations and convergence studies.

Usage examples:
    # Plot 15-epoch Phase B diagnostic ablation overview:
    python -m tools.plot_phase_b_results ablation \
        --results_dir outputs/ising_phase_b_ablation \
        --out_dir outputs/plots/phase_b_ablation

    # Plot extended convergence trajectories from history JSON files:
    python -m tools.plot_phase_b_results convergence \
        --run "BNext Classic STE=outputs/convergence_50ep/runs/classic_bnext/history.json" \
        --run "BNext v2 INT8=outputs/convergence_50ep/runs/v2_bnext_int8/history.json" \
        --out_dir outputs/plots/convergence_50ep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


PALETTE = [
    "#1F2937",  # charcoal (Classic STE reference)
    "#2563EB",  # cobalt blue (Flagship Ising INT8)
    "#DC2626",  # crimson (Upgraded / variant)
    "#059669",  # emerald
    "#D97706",  # amber
    "#7C3AED",  # violet
    "#0891B2",  # teal
    "#6B7280",  # slate gray (Frozen control)
]

CASE_STYLE: dict[str, dict[str, Any]] = {
    "ctrl0_frozen_sw": {"label": "Frozen SW (Control)", "color": "#9CA3AF", "ls": "--", "lw": 1.6},
    "ctrl1_phase3_int8_sw": {"label": "Legacy Phase3 SW (1-pin INT8)", "color": "#DC2626", "ls": ":", "lw": 1.8},
    "exp2b_curv_int8_p16_sw": {"label": "Phase B SW Mild (16-pin INT8)", "color": "#F59E0B", "ls": "-.", "lw": 1.8},
    "exp2c_curv_strong_int8_p16_sw": {"label": "Phase B SW v2 (16-pin INT8)", "color": "#D97706", "ls": "-", "lw": 2.1},
    "exp3a_frozen_bnext": {"label": "Frozen BNext (Control)", "color": "#6B7280", "ls": "--", "lw": 1.7},
    "exp3b_curv_int8_p16_bnext": {"label": "Phase B BNext Mild (16-pin INT8)", "color": "#0891B2", "ls": "-.", "lw": 1.9},
    "exp3d_curv_strong_int8_p16_bnext": {"label": "Phase B BNext v2 (16-pin INT8)", "color": "#2563EB", "ls": "-", "lw": 2.4},
    "exp3c_classic_bnext": {"label": "Classic STE BNext (Ref)", "color": "#111827", "ls": "-", "lw": 2.2},
    "c0_base_v2_p16": {"label": "v2 Baseline (16-pin, clip=3)", "color": "#6B7280", "ls": "--", "lw": 1.8},
    "c1_qcf_noclip_p16": {"label": "v2 + QCF Split-Pin (16-pin)", "color": "#0891B2", "ls": "-.", "lw": 1.9},
    "c2_qcf_diag_floor_p16": {"label": "QCF + Diag + Floor=0.82 (16-pin)", "color": "#F59E0B", "ls": ":", "lw": 1.8},
    "c3_allstage_qcf_diag_floor_p16": {"label": "All-Stage + Floor=0.84 (16-pin)", "color": "#7C3AED", "ls": "-.", "lw": 1.9},
    "c4_qcf_diag_floor_p32": {"label": "QCF + Diag + Floor=0.82 (32-pin)", "color": "#D97706", "ls": ":", "lw": 1.8},
    "c7_stagewise_qcf_diag_settle_p16": {"label": "v3-Fast Stage-Wise QCF (16-pin)", "color": "#059669", "ls": "-", "lw": 2.1},
    "c6_allstage_qcf_diag_settle_p16": {"label": "v3 Flagship All-Stage QCF (16-pin)", "color": "#2563EB", "ls": "-", "lw": 2.5},
    "ref_classic_bnext": {"label": "Classic STE BNext (Ref)", "color": "#111827", "ls": "-", "lw": 2.2},
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI", "sans-serif"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "semibold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.dpi": 160,
            "savefig.dpi": 300,
        }
    )


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.pdf"]
    for path in paths:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return paths


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _find_history_for_case(results_dir: Path, case_name: str) -> Path | None:
    runs_dir = results_dir / "runs"
    if not runs_dir.exists():
        return None
    matches = sorted(runs_dir.glob(f"{case_name}*/history.json"))
    if matches:
        return matches[0]
    direct = runs_dir / case_name / "history.json"
    return direct if direct.exists() else None


def _extract_stage_hamming_series(history: list[dict[str, Any]]) -> dict[str, list[float]]:
    stages: dict[str, list[float]] = {}
    for entry in history:
        diag = entry.get("ising_diagnostics") or {}
        per_stage: dict[str, list[float]] = {}
        for layer_name, stats in diag.items():
            if not isinstance(stats, dict) or "accepted_hamming_distance" not in stats:
                continue
            stage = layer_name.split(".")[0]
            per_stage.setdefault(stage, []).append(float(stats["accepted_hamming_distance"]))
        for stage, vals in per_stage.items():
            stages.setdefault(stage, []).append(float(np.mean(vals)))
    return stages


def _extract_max_zero_rate_series(history: list[dict[str, Any]]) -> list[float]:
    series: list[float] = []
    for entry in history:
        qstats = entry.get("ising_quantization_stats") or {}
        max_zr = 0.0
        for stats in qstats.values():
            if isinstance(stats, dict):
                zr = stats.get("zero_rate")
                if zr is not None:
                    max_zr = max(max_zr, float(zr))
        series.append(max_zr)
    return series


def plot_ablation_overview(
    results_dir: Path,
    out_dir: Path,
    title: str = "Phase B/C Diagnostic Ablation: Whole-J_aug INT8 Ising Optimization",
) -> list[Path]:
    configure_style()
    summary_path = results_dir / "ablation_results.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing ablation summary: {summary_path}")
    rows: list[dict[str, Any]] = _load_json(summary_path)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    ax_curve, ax_bar, ax_stage, ax_delta = axes.ravel()

    # Panel (a): Test accuracy trajectories across epochs
    for idx, row in enumerate(rows):
        name = row["name"]
        hist_path = _find_history_for_case(results_dir, name)
        if hist_path is None:
            continue
        hist = _load_json(hist_path)
        epochs = [int(item["epoch"]) for item in hist]
        accs = [float(item["test_acc"]) for item in hist]
        style = CASE_STYLE.get(
            name,
            {"label": name, "color": PALETTE[idx % len(PALETTE)], "ls": "-", "lw": 1.8},
        )
        ax_curve.plot(
            epochs,
            accs,
            label=f"{style['label']} ({accs[-1]:.2f}%)",
            color=style["color"],
            linestyle=style["ls"],
            linewidth=style["lw"],
            marker="o",
            markersize=3.2,
        )
    ax_curve.set_title("(a) Test Accuracy Trajectories (CIFAR-10)")
    ax_curve.set_xlabel("Epoch")
    ax_curve.set_ylabel("Test Accuracy (%)")
    ax_curve.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=1)

    # Panel (b): Final Test Accuracy bar chart
    names = [r["name"] for r in rows]
    labels = [CASE_STYLE.get(n, {}).get("label", n) for n in names]
    final_accs = [float(r["final_test_acc"]) for r in rows]
    bar_colors = [CASE_STYLE.get(n, {}).get("color", PALETTE[i % len(PALETTE)]) for i, n in enumerate(names)]
    y_pos = np.arange(len(rows))
    bars = ax_bar.barh(y_pos, final_accs, color=bar_colors, alpha=0.88, edgecolor="#111827", linewidth=0.5)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(50.0, max(final_accs) + 6.0)
    ax_bar.set_xlabel("Final Test Accuracy (%)")
    ax_bar.set_title("(b) Final Accuracy & Wall-Clock Speed")
    for bar, row in zip(bars, rows):
        val = float(row["final_test_acc"])
        sec = float(row.get("mean_epoch_sec", 0.0))
        ax_bar.text(
            val + 0.35,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}% ({sec:.1f}s/ep)",
            va="center",
            fontsize=8.0,
            color="#111827",
        )

    # Panel (c): Per-stage (or mean vs late) accepted Hamming distance for active Ising runs
    active_stage_ising = [
        r for r in rows
        if r.get("mode") == "ising" and r.get("stage_acc_ham") not in (None, "", "{}")
    ]
    active_phase_c_ising = [
        r for r in rows
        if r.get("mode") == "ising" and "late_acc_ham" in r
    ]
    if active_stage_ising:
        stage_names = ["layer1", "layer2", "layer3"]
        x = np.arange(len(active_stage_ising))
        width = 0.24
        stage_colors = ["#2563EB", "#059669", "#D97706"]
        for s_idx, stage in enumerate(stage_names):
            vals = []
            for row in active_stage_ising:
                raw_map = row["stage_acc_ham"]
                parsed = json.loads(raw_map) if isinstance(raw_map, str) else dict(raw_map)
                vals.append(float(parsed.get(stage, 0.0)) * 100.0)
            ax_stage.bar(
                x + (s_idx - 1) * width,
                vals,
                width=width,
                label=stage,
                color=stage_colors[s_idx],
                alpha=0.88,
            )
        ax_stage.set_xticks(x)
        ax_stage.set_xticklabels(
            [CASE_STYLE.get(r["name"], {}).get("label", r["name"]).replace(" (", "\n(") for r in active_stage_ising],
            fontsize=7.6,
            rotation=15,
            ha="right",
        )
        ax_stage.set_ylabel("Mean Accepted Flip Rate (%)")
        ax_stage.set_title("(c) Per-Stage Binary Unfreezing & INT8 Zero-Rate")
        max_bar = max((p.get_height() for p in ax_stage.patches), default=1.0)
        ax_stage.set_ylim(0.0, max_bar * 1.24)
        ax_stage.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.92, fontsize=7.8)

        ax_zr = ax_stage.twinx()
        zr_vals = [float(r.get("max_zero_rate", 0.0)) * 100.0 for r in active_stage_ising]
        ax_zr.plot(x, zr_vals, color="#DC2626", marker="D", lw=1.8, markersize=5.5, label="Max INT8 zero-rate (%)")
        ax_zr.set_ylim(0.0, max(zr_vals) * 1.22 if max(zr_vals) > 0 else 1.0)
        ax_zr.set_ylabel("Max INT8 Zero-Rate (%)", color="#DC2626")
        ax_zr.tick_params(axis="y", labelcolor="#DC2626")
        ax_zr.spines["top"].set_visible(False)
        ax_zr.grid(False)
        ax_zr.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)
    elif active_phase_c_ising:
        x = np.arange(len(active_phase_c_ising))
        width = 0.34
        mean_vals = [float(r.get("mean_acc_ham", 0.0)) * 100.0 for r in active_phase_c_ising]
        late_vals = [float(r.get("late_acc_ham", 0.0)) * 100.0 for r in active_phase_c_ising]
        ax_stage.bar(x - width / 2, mean_vals, width=width, label="Overall Flip Rate (%)", color="#2563EB", alpha=0.88)
        ax_stage.bar(x + width / 2, late_vals, width=width, label="Late-Epoch Flip Rate (%)", color="#D97706", alpha=0.88)
        ax_stage.set_xticks(x)
        ax_stage.set_xticklabels(
            [CASE_STYLE.get(r["name"], {}).get("label", r["name"]) for r in active_phase_c_ising],
            fontsize=7.3,
            rotation=22,
            ha="right",
        )
        max_bar = max(max(mean_vals, default=0.5), max(late_vals, default=0.5))
        ax_stage.set_ylim(0.0, max_bar * 1.28)
        ax_stage.set_ylabel("Accepted Hamming Flip Rate (%)")
        ax_stage.set_title("(c) Overall vs Late-Epoch Settling & INT8 Zero-Rate")
        ax_stage.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)

        ax_zr = ax_stage.twinx()
        zr_vals = [float(r.get("max_zero_rate", 0.0)) * 100.0 for r in active_phase_c_ising]
        ax_zr.plot(x, zr_vals, color="#DC2626", marker="D", lw=1.8, markersize=5.0, label="Max INT8 zero-rate (%)")
        ax_zr.set_ylim(0.0, max(zr_vals) * 1.28 if max(zr_vals) > 0 else 1.0)
        ax_zr.set_ylabel("Max INT8 Zero-Rate (%)", color="#DC2626")
        ax_zr.tick_params(axis="y", labelcolor="#DC2626")
        ax_zr.spines["top"].set_visible(False)
        ax_zr.grid(False)
        ax_zr.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)
    else:
        ax_stage.text(0.5, 0.5, "No active Ising stage diagnostics found", ha="center", va="center")

    # Panel (d): Isolated Ising step loss delta (current vs next batch)
    delta_rows = [r for r in rows if r.get("mean_cur_loss_delta") is not None]
    if delta_rows:
        x = np.arange(len(delta_rows))
        width = 0.34
        cur_vals = [float(r["mean_cur_loss_delta"]) for r in delta_rows]
        nxt_vals = [float(r["mean_nxt_loss_delta"] or 0.0) for r in delta_rows]
        bars_cur = ax_delta.bar(x - width / 2, cur_vals, width=width, label="Current-batch ΔL", color="#2563EB", alpha=0.88)
        bars_nxt = ax_delta.bar(x + width / 2, nxt_vals, width=width, label="Next-batch ΔL", color="#7C3AED", alpha=0.85)
        ax_delta.axhline(0.0, color="#111827", linewidth=1.0)
        ax_delta.set_yscale("symlog", linthresh=0.025)
        ax_delta.set_xticks(x)
        ax_delta.set_xticklabels(
            [CASE_STYLE.get(r["name"], {}).get("label", r["name"]) for r in delta_rows],
            fontsize=7.3,
            rotation=22,
            ha="right",
        )
        for bar, val in list(zip(bars_cur, cur_vals)) + list(zip(bars_nxt, nxt_vals)):
            va = "bottom" if val >= 0 else "top"
            offset = 0.0018 if val >= 0 else -0.0018
            ax_delta.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + offset,
                f"{val:+.3f}",
                ha="center",
                va=va,
                fontsize=6.6,
                color="#111827",
                rotation=0,
            )
        ax_delta.set_ylabel("Isolated Loss Delta (symlog; negative = descent)")
        ax_delta.set_title("(d) Isolated Ising Step Loss Deltas")
        ax_delta.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)
    else:
        ax_delta.text(0.5, 0.5, "No loss diagnostic records found", ha="center", va="center")

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_figure(fig, out_dir, "phase_b_ablation_overview")


def plot_convergence_dynamics(
    runs: list[tuple[str, Path]],
    out_dir: Path,
    title: str = "Extended Convergence Dynamics (CIFAR-10 INT8 Ising vs Classic STE)",
) -> list[Path]:
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    ax_acc, ax_loss, ax_ham, ax_delta = axes.ravel()

    for idx, (label, path) in enumerate(runs):
        history = _load_json(path)
        epochs = [int(item["epoch"]) for item in history]
        test_acc = [float(item["test_acc"]) for item in history]
        train_loss = [float(item["train_loss"]) for item in history]
        color = PALETTE[idx % len(PALETTE)]
        best_acc = max(test_acc)
        final_acc = test_acc[-1]

        ax_acc.plot(
            epochs,
            test_acc,
            label=f"{label} (final {final_acc:.2f}%, best {best_acc:.2f}%)",
            color=color,
            linewidth=2.0,
        )
        ax_loss.plot(epochs, train_loss, label=label, color=color, linewidth=1.9)

        stage_series = _extract_stage_hamming_series(history)
        if stage_series:
            mean_ham = np.mean(np.vstack([np.asarray(v) for v in stage_series.values()]), axis=0) * 100.0
            ax_ham.plot(epochs[: len(mean_ham)], mean_ham, label=f"{label} (mean)", color=color, linewidth=1.9)
            if len(runs) <= 3:
                for s_name, ls in (("layer1", ":"), ("layer2", "--"), ("layer3", "-.")):
                    if s_name in stage_series:
                        vals = np.asarray(stage_series[s_name]) * 100.0
                        ax_ham.plot(
                            epochs[: len(vals)],
                            vals,
                            label=f"{label} {s_name}",
                            color=color,
                            linestyle=ls,
                            linewidth=1.1,
                            alpha=0.72,
                        )

        cur_deltas = []
        nxt_deltas = []
        delta_epochs = []
        for item in history:
            upd = item.get("ising_update_loss")
            if isinstance(upd, dict) and upd.get("current_batch_loss_delta") is not None:
                delta_epochs.append(int(item["epoch"]))
                cur_deltas.append(float(upd["current_batch_loss_delta"]))
                nxt_deltas.append(float(upd.get("next_batch_loss_delta") or 0.0))
        if delta_epochs:
            ax_delta.plot(delta_epochs, cur_deltas, label=f"{label} ΔL_cur", color=color, linewidth=1.8)
            ax_delta.plot(
                delta_epochs,
                nxt_deltas,
                label=f"{label} ΔL_nxt",
                color=color,
                linestyle="--",
                linewidth=1.4,
                alpha=0.85,
            )

    ax_acc.set_title("(a) Test Accuracy Convergence")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Test Accuracy (%)")
    ax_acc.legend(loc="lower right", frameon=True, framealpha=0.92)

    ax_loss.set_title("(b) Training Loss Convergence")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.legend(loc="upper right", frameon=True, framealpha=0.92)

    ax_ham.set_title("(c) Binary Weight Flip Rate Across Training")
    ax_ham.set_xlabel("Epoch")
    ax_ham.set_ylabel("Accepted Hamming Flip Rate (%)")
    if ax_ham.has_data():
        ax_ham.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.5)
    else:
        ax_ham.text(0.5, 0.5, "No Ising flip-rate diagnostics in selected histories", ha="center", va="center")

    ax_delta.axhline(0.0, color="#111827", linewidth=0.9)
    ax_delta.set_title("(d) Isolated Ising Step Loss Deltas (ΔL_cur & ΔL_nxt)")
    ax_delta.set_xlabel("Epoch")
    ax_delta.set_ylabel("Loss Delta (negative = descent)")
    if ax_delta.has_data():
        ax_delta.legend(loc="best", frameon=True, framealpha=0.9, fontsize=7.5)
    else:
        ax_delta.text(0.5, 0.5, "No isolated loss deltas in selected histories", ha="center", va="center")

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_figure(fig, out_dir, "convergence_dynamics")


def parse_run_specs(specs: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for raw in specs:
        if "=" not in raw:
            path = Path(raw)
            parsed.append((path.parent.name, path))
        else:
            label, path_str = raw.split("=", 1)
            parsed.append((label.strip(), Path(path_str.strip())))
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot Phase B ablation and convergence study figures.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_ablation = subparsers.add_parser("ablation", help="Plot Phase B/C ablation overview from ablation_results.json.")
    p_ablation.add_argument("--results_dir", type=Path, required=True)
    p_ablation.add_argument("--out_dir", type=Path, required=True)
    p_ablation.add_argument("--title", type=str, default="Phase B/C Diagnostic Ablation: Whole-J_aug INT8 Ising Optimization")

    p_conv = subparsers.add_parser("convergence", help="Plot extended convergence dynamics from history JSON files.")
    p_conv.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run specification in 'Label=path/to/history.json' format (repeatable).",
    )
    p_conv.add_argument("--out_dir", type=Path, required=True)
    p_conv.add_argument("--title", type=str, default="Extended Convergence Dynamics (CIFAR-10 INT8 Ising vs Classic STE)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "ablation":
        saved = plot_ablation_overview(args.results_dir, args.out_dir, title=args.title)
    else:
        saved = plot_convergence_dynamics(parse_run_specs(args.run), args.out_dir, title=args.title)
    for path in saved:
        print(f"Saved figure: {path}")


if __name__ == "__main__":
    main()

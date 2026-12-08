from __future__ import annotations

import json
import math
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from tools import iedm_algorithm_figures as ig


TOKENS = ig.TOKENS
COLORS = ig.COLORS
VARIANT_LABELS = ig.VARIANT_LABELS
VARIANT_PALETTE = ig.VARIANT_PALETTE
PRECISION_LABELS = ig.PRECISION_LABELS
PRECISION_PALETTE = ig.PRECISION_PALETTE


def draw_fig1a(ax: plt.Axes, label: str = "(a)") -> None:
    ig.draw_fig1a_overview(ax, label)


def draw_fig1b(ax: plt.Axes, label: str = "(b)") -> None:
    ig.draw_fig1b_overview(ax, label)


def draw_fig1c(ax: plt.Axes, label: str = "(c)") -> None:
    ig.draw_fig1c_overview(ax, label)


def draw_fig1d(ax: plt.Axes, label: str = "(d)") -> None:
    ig.draw_fig1d_overview(ax, label)


def draw_fig1e(ax: plt.Axes, label: str = "(e)") -> None:
    ig.draw_fig1e_overview(ax, label)


def draw_fig2a(ax: plt.Axes, fig2_summary: pd.DataFrame, label: str = "(c)") -> None:
    ig.add_panel_label(ax, label)
    colors = [
        TOKENS["neutral"] if "Classic" in x else COLORS["blue"] if "FP32" in x else COLORS["orange"]
        for x in fig2_summary["plot_label"]
    ]
    sns.barplot(
        data=fig2_summary,
        x="plot_label_short",
        y="final_test_acc",
        hue="plot_label_short",
        ax=ax,
        palette=dict(zip(fig2_summary["plot_label_short"], colors)),
        legend=False,
    )
    ref = fig2_summary.loc[fig2_summary["plot_label"].eq("Ising FP32 J/H"), "final_test_acc"].max()
    ax.axhline(ref, ls="--", lw=1, c=COLORS["blue"])
    ax.set_ylabel("Final test accuracy (%)")
    ax.set_xlabel("")
    ax.set_title(r"$J_{aug}$ precision window")
    ax.set_ylim(95.0, 100.0)
    ax.tick_params(axis="x", rotation=0)
    ig.style_axis(ax)
    for p in ax.patches:
        ax.text(p.get_x() + p.get_width() / 2, p.get_height() + 0.02, f"{p.get_height():.2f}", ha="center", va="bottom", fontsize=6)


def draw_fig2b(ax: plt.Axes, e20: pd.DataFrame, label: str = "(b)", *, add_legend: bool = True) -> list[Line2D]:
    ig.add_panel_label(ax, label)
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
    ig.style_axis(ax)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=cat_palette[name], markeredgecolor="white", label=name, markersize=4.8)
        for name in ["INT8", "INT6", "INT4", "FP8"]
    ]
    shape_handles = [
        Line2D([0], [0], marker=marker, color="none", markerfacecolor="white", markeredgecolor=TOKENS["ink"], label=label, markersize=5.0)
        for label, marker in [(r"$J_{aug}$", "o"), ("H-only", "X"), ("J-only", "s")]
    ]
    if add_legend:
        color_legend = ax.legend(
            handles=handles,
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
    return [*handles, *shape_handles]


def draw_fig2c(ax: plt.Axes, e20: pd.DataFrame, label: str = "(d)") -> None:
    ig.add_panel_label(ax, label)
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
    ig.style_axis(ax)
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


def draw_fig2d(ax: plt.Axes, epoch50_curves: pd.DataFrame, label: str = "(a)", *, include_classic: bool = True) -> None:
    ig.add_panel_label(ax, label)
    order = ["Classic FP32", "Ising FP32", "Ising INT8", "Ising FP8", "Ising INT6", "Ising INT4"]
    if not include_classic:
        order = [item for item in order if item != "Classic FP32"]
    palette = {
        "Classic FP32": TOKENS["neutral_dark"],
        "Ising FP32": COLORS["blue"],
        "Ising INT8": COLORS["orange"],
        "Ising FP8": COLORS["pink"],
        "Ising INT6": COLORS["gold"],
        "Ising INT4": COLORS["olive"],
    }
    max_epoch = int(ig.safe_float(epoch50_curves["epoch"].max(), 50)) if not epoch50_curves.empty else 50
    for curve_label in order:
        data = epoch50_curves[epoch50_curves["curve_label"].eq(curve_label)].sort_values("epoch")
        if data.empty:
            continue
        ax.plot(
            data["epoch"],
            data["test_acc"],
            label=curve_label,
            color=palette[curve_label],
            linewidth=1.25,
        )
    ax.set_title("Classic vs Quantized Ising" if include_classic else "Quantized Ising Trajectories")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xlim(1, max_epoch + 2.5)
    ax.set_ylim(50.0, 100.0)
    ax.legend(frameon=False, fontsize=5.7, loc="lower right", ncol=1)
    ig.style_axis(ax)


def draw_fig3a(ax: plt.Axes, int_mac: pd.DataFrame, label: str = "(a)") -> None:
    force = int_mac[int_mac["distribution"].eq("force_int_pre_scale")].copy()
    layer_palette = {"conv2": COLORS["blue"], "conv3": COLORS["orange"], "conv4": COLORS["olive"]}
    ig.add_panel_label(ax, label)
    sns.lineplot(data=force, x="epoch", y="abs_max", hue="layer", palette=layer_palette, marker="o", legend=False, ax=ax)
    ax.set_title("Hamiltonian Accumulated Field")
    ax.set_ylabel(r"max $|f_H^{int}|$")
    ax.set_xlabel("Epoch")
    if not force.empty:
        ax.set_ylim(0, max(320, ig.safe_float(force["abs_max"].max(), 0.0) * 1.18))
    ax.margins(x=0.08)
    ig.label_line_ends(ax, force, x="epoch", y="abs_max", group="layer", palette=layer_palette, y_offsets={"conv2": -5, "conv3": 5, "conv4": -2})
    ig.style_axis(ax)


def probability_selected_hists(
    bernoulli_df: pd.DataFrame,
    *,
    selected_cases: tuple[tuple[int, float, str, float], ...] = (
        (1, 0.1, "beta_init", 1.0),
        (1, 10.0, "beta_final", 1.0),
        (50, 3.0, "beta_init", 2.0),
        (50, 10.0, "beta_final", 4.0),
    ),
) -> list[dict[str, Any]]:
    force_df = bernoulli_df[bernoulli_df["distribution"].eq("force_int_pre_scale")].copy()
    if force_df.empty:
        force_df = bernoulli_df.copy()
    if force_df.empty or "probability_hist_by_beta_json" not in force_df.columns:
        return []
    out: list[dict[str, Any]] = []
    for epoch, display_beta, beta_label, logit_gain in selected_cases:
        lookup_beta = display_beta * logit_gain
        epoch_part = force_df[force_df["epoch"].astype(int).eq(int(epoch))]
        if epoch_part.empty:
            continue
        hists: list[np.ndarray] = []
        source_beta_value = lookup_beta
        lookup_mode = "exact"
        for _, row in epoch_part.iterrows():
            try:
                by_beta = json.loads(row["probability_hist_by_beta_json"])
            except Exception:
                continue
            counts, source_beta, mode = ig._find_beta_histogram(by_beta, lookup_beta, display_beta, logit_gain)
            if counts is None:
                continue
            if source_beta is not None:
                source_beta_value = source_beta
            lookup_mode = mode
            hists.append(counts)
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
                    "label": rf"Epoch {epoch}, $\beta_{{{beta_tag}}}={visible_beta:g}$",
                }
            )
    return out


def draw_fig3b(prob_axes: list[plt.Axes] | np.ndarray, bernoulli: pd.DataFrame, fig: plt.Figure | None = None, *, label: str = "(b)") -> None:
    axes = list(np.ravel(prob_axes))
    selected_hists = probability_selected_hists(bernoulli)
    prob_palette = {(1, 0.1): COLORS["blue"], (1, 10.0): COLORS["orange"], (50, 3.0): COLORS["blue"], (50, 10.0): COLORS["orange"]}
    for index, ax in enumerate(axes):
        if index == 0 and fig is None and label:
            ig.add_panel_label(ax, label)
        if index >= len(selected_hists):
            ax.set_axis_off()
            continue
        item = selected_hists[index]
        epoch = int(item["epoch"])
        beta = ig.safe_float(item["beta"])
        color = prob_palette.get((epoch, round(beta, 6)), COLORS["blue"])
        centers = item["centers"]
        mass = item["mass"]
        ax.bar(centers, mass, width=0.018, color=color, alpha=0.86, edgecolor=color, linewidth=0.15)
        ax.set_title(item["label"], fontsize=7.0, pad=4.2)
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
        ax.tick_params(labelsize=5.9, length=1.8, pad=1.0)
        ig.style_axis(ax)
    if fig is not None:
        fig.canvas.draw()
        visible_axes = [axis for axis in axes if axis.get_visible()]
        prob_left = min(axis.get_position().x0 for axis in visible_axes)
        prob_right = max(axis.get_position().x1 for axis in visible_axes)
        prob_top = max(axis.get_position().y1 for axis in visible_axes)
        fig.text(
            prob_left - 0.018,
            min(0.975, prob_top + 0.080),
            label,
            ha="right",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color=TOKENS["ink"],
        )
        fig.text(
            0.5 * (prob_left + prob_right),
            min(0.985, prob_top + 0.110),
            "p-bit Spin Probability Distribution",
            ha="center",
            va="top",
            fontsize=8.6,
            fontweight="semibold",
            color=TOKENS["ink"],
        )


def draw_fig4a(ax: plt.Axes, high_beta: pd.DataFrame, label: str = "(a)") -> None:
    ig.add_panel_label(ax, label)
    ig._plot_annealing_heatmap(ax, high_beta, cbar_ax=None)


def draw_fig4b(ax: plt.Axes, high_beta: pd.DataFrame, label: str = "(b)") -> None:
    ig.add_panel_label(ax, label)
    ig._plot_beta_endpoint_summary(ax, high_beta)


def draw_fig4c_sweeps(ax: plt.Axes, sweep_budget: pd.DataFrame, label: str = "(c)") -> None:
    ig.add_panel_label(ax, label)
    ig._plot_sweeps_tradeoff(ax, sweep_budget)


def draw_fig4c(
    ax: plt.Axes,
    reliability_rows: pd.DataFrame,
    reliability_summary: pd.DataFrame | None = None,
    label: str = "(f)",
) -> None:
    ig.add_panel_label(ax, label)
    ig._plot_gated_vs_ungated_dominance(ax, reliability_rows, reliability_summary)


def draw_fig4d_accuracy(
    ax: plt.Axes,
    reliability_rows: pd.DataFrame,
    reliability_summary: pd.DataFrame | None = None,
    update_curves: pd.DataFrame | None = None,
    label: str = "(d)",
) -> None:
    ig.add_panel_label(ax, label)
    del update_curves
    ig._plot_update_prob_reliability_window(ax, reliability_rows, reliability_summary)


def draw_fig4d(
    axes,
    reliability_rows: pd.DataFrame,
    reliability_summary: pd.DataFrame | None = None,
    label_left: str = "(a)",
    label_right: str = "(b)",
) -> pd.DataFrame:
    ax0, ax1 = list(axes)
    ig.add_panel_label(ax0, label_left)
    ig.add_panel_label(ax1, label_right)
    gains = ig._plot_gated_vs_ungated_dominance(ax0, reliability_rows, reliability_summary)
    summary = ig._plot_update_prob_reliability_window(ax1, reliability_rows, reliability_summary)
    return gains if not gains.empty else summary


def draw_fig4e(
    axes,
    update_curves: pd.DataFrame,
    reliability_rows: pd.DataFrame | None = None,
    label_left: str = "(a)",
    label_right: str = "(b)",
) -> pd.DataFrame:
    ax0, ax1 = list(axes)
    ig.add_panel_label(ax0, label_left)
    tail = ig._plot_multiseed_late_tail(ax0, update_curves, reliability_rows, tail_epochs=15)
    ig.add_panel_label(ax1, label_right)
    ig._plot_update_prob_reliability_window(ax1, reliability_rows if reliability_rows is not None else pd.DataFrame())
    return tail


def _main_fig5_dataset(fb_memory: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    proxy = fb_memory.copy()
    if "dataset_label" not in proxy.columns:
        proxy["dataset_label"] = proxy["dataset"].astype(str).str.upper()
    main_dataset = "cifar10" if proxy["dataset"].astype(str).str.lower().eq("cifar10").any() else str(proxy["dataset"].iloc[0])
    main = proxy[proxy["dataset"].astype(str).str.lower().eq(main_dataset)].copy()
    return main, str(main["dataset_label"].iloc[0])


def draw_fig5a(ax: plt.Axes, fb_memory: pd.DataFrame, label: str = "(a)") -> None:
    ig.plot_fig5_scaling_axis(ax, fb_memory, label=label)


def draw_fig5_saving_legacy(ax: plt.Axes, fb_memory: pd.DataFrame, label: str = "(legacy)") -> None:
    ig.add_panel_label(ax, label)
    saving = fb_memory.copy()
    if "dataset_label" not in saving.columns:
        saving["dataset_label"] = saving["dataset"].astype(str).str.upper()
    palette = {"CIFAR10": COLORS["orange"], "MNIST": COLORS["blue"]}
    sns.lineplot(
        data=saving,
        x="batch_size",
        y="saved_vs_classic_with_int8_JH_MB",
        hue="dataset_label",
        style="dataset_label",
        hue_order=[item for item in ["CIFAR10", "MNIST"] if item in set(saving["dataset_label"])],
        marker="o",
        markersize=3.6,
        linewidth=1.45,
        palette=palette,
        ax=ax,
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(saving["batch_size"].dropna().unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("Batch-scaled saving", fontsize=7.8, pad=7)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Peak VRAM saving (MB)")
    ax.legend(frameon=False, fontsize=5.2, title="", loc="upper left", handlelength=1.4)
    for _, row in saving.sort_values("batch_size").groupby("dataset_label").tail(1).iterrows():
        ax.text(row["batch_size"] * 1.04, row["saved_vs_classic_with_int8_JH_MB"], f"{row['saved_vs_classic_with_int8_JH_MB'] / 1024.0:.1f} GB", ha="left", va="center", fontsize=5.0, color=palette.get(row["dataset_label"], TOKENS["ink"]))
    ig.style_axis(ax)


def draw_fig5b(ax: plt.Axes, fb_memory: pd.DataFrame, label: str = "(b)") -> None:
    latest_rows = ig.fig5_latest_dataset_rows(fb_memory, batch_size=1024)
    ig.plot_fig5_combined_breakdown_axis(ax, latest_rows, label=label)


def draw_fig5c(axes: plt.Axes | list[plt.Axes] | np.ndarray, fb_memory: pd.DataFrame, label: str = "(b)") -> None:
    """Backward-compatible alias for old notebook cells."""

    ax = axes if isinstance(axes, plt.Axes) else list(np.ravel(axes))[0]
    draw_fig5b(ax, fb_memory, label)



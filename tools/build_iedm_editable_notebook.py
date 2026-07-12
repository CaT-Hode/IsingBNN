from __future__ import annotations

import inspect
import json
import math
import textwrap
from pathlib import Path

from matplotlib import gridspec

from tools import iedm_editable_panels as panels


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/consolidated/iedm_pbit_pe_quantized_ising"
NOTEBOOK_PATH = OUT / "IEDM_Figures_Editable.ipynb"
NOTEBOOK_EXPORT_DIR = OUT / "notebook_exports"

QUANT_RESULTS = ROOT / "outputs/consolidated/mnist_jh_precision_quant_sweep/main_evidence_results.csv"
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
FIG2_SOURCE = OUT / "source_data/fig2a_accuracy_window_source.csv"
FIG2A_CURVES_SOURCE = OUT / "source_data/fig2a_bs1024_epoch100_accuracy_curves_source.csv"
FIG5_FB_MEMORY = OUT / "source_data/fig5_forward_backward_memory_proxy_source.csv"


FIGURE_SIZES = {
    "fig1_panel": [3.35, 3.05],
    "fig1e_panel": [13.2, 2.35],
    "fig1_full": [13.6, 6.15],
    "fig2a_panel": [3.85, 2.65],
    "fig2_panel": [3.05, 2.55],
    "fig2_full": [6.55, 5.35],
    "fig3a_panel": [3.05, 2.35],
    "fig3b_panel": [4.10, 2.45],
    "fig3_full": [6.30, 3.45],
    "fig4a_panel": [3.10, 3.55],
    "fig4bc_panel": [3.10, 2.00],
    "fig4c_panel": [3.35, 2.10],
    "fig4d_panel": [5.85, 2.25],
    "fig4e_panel": [5.85, 2.25],
    "fig4_full": [8.65, 4.35],
    "fig4_5_full": [12.60, 6.38],
    "fig5a_panel": [5.20, 2.65],
    "fig5b_panel": [5.20, 2.35],
    "fig5_full": [5.65, 4.95],
}


FIGURE_LAYOUTS = {
    "fig1_full_adjust": {"left": 0.018, "right": 0.992, "top": 0.982, "bottom": 0.055, "wspace": 0.055, "hspace": 0.135},
    "fig2_full_adjust": {"left": 0.080, "right": 0.990, "top": 0.910, "bottom": 0.155, "wspace": 0.30, "hspace": 0.46},
    "fig2a_adjust": {"left": 0.145, "right": 0.935, "top": 0.850, "bottom": 0.175},
    "fig3_full": {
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
    },
    "fig3b_panel": {
        "left": 0.115,
        "right": 0.985,
        "top": 0.790,
        "bottom": 0.170,
        "wspace": 0.12,
        "hspace": 0.34,
        "top_row_shift": -0.018,
        "bottom_row_shift": 0.000,
        "title_pad": 0.110,
        "panel_label_xpad": 0.018,
    },
    "fig4_full_adjust": {"left": 0.066, "right": 0.988, "top": 0.900, "bottom": 0.135, "wspace": 0.250, "hspace": 0.365},
    "fig4_5_full_adjust": {"left": 0.046, "right": 0.990, "top": 0.900, "bottom": 0.128, "outer_wspace": 0.145, "left_wspace": 0.238, "left_hspace": 0.355, "right_hspace": 0.340},
    "fig5_full_adjust": {"left": 0.118, "right": 0.985, "top": 0.925, "bottom": 0.150, "hspace": 0.40},
}


def lines(text: str) -> list[str]:
    return textwrap.dedent(text).strip("\n").splitlines(True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": lines(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines(text),
    }


def src(*funcs) -> str:
    return "\n\n\n".join(textwrap.dedent(inspect.getsource(func)).strip("\n") for func in funcs)


def panel_cell(title: str, source: str, demo: str, stem: str | None = None) -> list[dict]:
    demo_text = textwrap.dedent(demo).strip("\n")
    if stem:
        export_line = f'export_fig(fig, "{stem}")'
        if "show_fig(fig)" in demo_text:
            demo_text = demo_text.replace("show_fig(fig)", f"{export_line}\nshow_fig(fig)")
        else:
            demo_text = demo_text + f"\n{export_line}"
    return [
        md(f"### {title}"),
        code(source + "\n\n\n" + demo_text),
    ]


setup_code = r"""
%matplotlib inline
from pathlib import Path
import json
import math
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
try:
    from IPython.display import Image as IPyImage
    from IPython.display import display
except Exception:
    IPyImage = None
    def display(obj):
        return None

from tools import iedm_algorithm_figures as ig

ROOT = Path.cwd()
if not (ROOT / "tools" / "iedm_algorithm_figures.py").exists():
    ROOT = Path(r"D:\Study\Computer Science\Ising\TrainingAccelerate")

OUT = ROOT / "outputs" / "consolidated" / "iedm_pbit_pe_quantized_ising"
NOTEBOOK_FIG_DIR = OUT / "notebook_exports"
NOTEBOOK_FIG_DIR.mkdir(parents=True, exist_ok=True)

QUANT_RESULTS = ROOT / "outputs/consolidated/mnist_jh_precision_quant_sweep/main_evidence_results.csv"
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
FIG2_SOURCE = OUT / "source_data/fig2a_accuracy_window_source.csv"
FIG2A_CURVES_SOURCE = OUT / "source_data/fig2a_bs1024_epoch100_accuracy_curves_source.csv"
FIG5_FB_MEMORY = OUT / "source_data/fig5_forward_backward_memory_proxy_source.csv"
TABLE_V_SOLVER_MEMORY = OUT / "tables/table_v_solver_state_memory_proxy.csv"

# =========================
# Editable figure parameters
# =========================
# 你主要改这里即可：figsize 控制长宽比；layout 控制边距和子图间距。
# 例如把 FIGURE_SIZES["fig3_full"] 改成 [6.2, 2.7] 可让 Fig.3 更窄/更高。
FIGURE_SIZES = __FIGURE_SIZES_JSON__

FIGURE_LAYOUTS = __FIGURE_LAYOUTS_JSON__

def size(name: str) -> tuple[float, float]:
    return tuple(FIGURE_SIZES[name])

def apply_adjust(fig: plt.Figure, name: str, **overrides) -> None:
    params = dict(FIGURE_LAYOUTS.get(name, {}))
    params.update(overrides)
    allowed = {"left", "right", "top", "bottom", "wspace", "hspace"}
    fig.subplots_adjust(**{key: value for key, value in params.items() if key in allowed})

def shift_axes_by_row(axes, *, top_shift: float = 0.0, bottom_shift: float = 0.0) -> None:
    flat = list(np.ravel(axes))
    for idx, ax in enumerate(flat):
        pos = ax.get_position()
        dy = top_shift if idx < 2 else bottom_shift
        ax.set_position([pos.x0, pos.y0 + dy, pos.width, pos.height])

def add_group_title(
    fig: plt.Figure,
    axes,
    title: str,
    *,
    label: str | None = None,
    title_pad: float = 0.08,
    label_xpad: float = 0.018,
    label_y: float | None = None,
):
    flat = [ax for ax in list(np.ravel(axes)) if ax.get_visible()]
    left = min(ax.get_position().x0 for ax in flat)
    right = max(ax.get_position().x1 for ax in flat)
    top = max(ax.get_position().y1 for ax in flat)
    if label is not None:
        fig.text(
            left - label_xpad,
            top + title_pad if label_y is None else label_y,
            label,
            ha="right",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color=TOKENS["ink"],
        )
    fig.text(
        0.5 * (left + right),
        min(0.985, top + title_pad),
        title,
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="semibold",
        color=TOKENS["ink"],
    )

TOKENS = ig.TOKENS
COLORS = ig.COLORS
VARIANT_LABELS = ig.VARIANT_LABELS
VARIANT_PALETTE = ig.VARIANT_PALETTE
PRECISION_LABELS = ig.PRECISION_LABELS
PRECISION_PALETTE = ig.PRECISION_PALETTE

def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")

def read_csv_optional(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")

def show_fig(fig: plt.Figure) -> plt.Figure:
    fig.patch.set_facecolor(TOKENS["surface"])
    display(fig)
    return fig

def export_fig(fig: plt.Figure, stem: str, *, tight: bool = False) -> None:
    NOTEBOOK_FIG_DIR.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout(pad=0.55)
    fig.savefig(NOTEBOOK_FIG_DIR / f"{stem}.png", bbox_inches="tight", facecolor=TOKENS["surface"], transparent=False)
    fig.savefig(NOTEBOOK_FIG_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor=TOKENS["surface"], transparent=False)
    fig.savefig(NOTEBOOK_FIG_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="none", transparent=True)
    print("saved:", NOTEBOOK_FIG_DIR / f"{stem}.png", "|", NOTEBOOK_FIG_DIR / f"{stem}.svg")

ig.setup_style()
print("ROOT =", ROOT)
print("Exports ->", NOTEBOOK_FIG_DIR)
"""

setup_code = setup_code.replace(
    "__FIGURE_SIZES_JSON__",
    json.dumps(FIGURE_SIZES, ensure_ascii=False, indent=4),
).replace(
    "__FIGURE_LAYOUTS_JSON__",
    json.dumps(FIGURE_LAYOUTS, ensure_ascii=False, indent=4),
)


data_code = r"""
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
fig2_summary = read_csv(FIG2_SOURCE)
epoch50_curves = read_csv(FIG2A_CURVES_SOURCE)
solver_memory = read_csv(TABLE_V_SOLVER_MEMORY)
fb_memory = read_csv(FIG5_FB_MEMORY)

e20 = quant[quant["epochs"].eq(20)].copy()

def quant_category(row: pd.Series) -> str:
    method = str(row.get("ising_coupling_quant_method") or "")
    bits = ig.safe_float(row.get("ising_coupling_quant_bits"))
    if method.startswith("fp8"):
        return "FP8"
    if method.startswith("int") or method.startswith("log2"):
        return f"INT{int(bits)}" if math.isfinite(bits) else "INT"
    if method == "none":
        return "FP32"
    return "Other"

e20["category"] = e20.apply(quant_category, axis=1)
fig2_summary["plot_label_short"] = fig2_summary["plot_label"].replace({
    "Classic FP32": "Classic",
    "Ising FP32 J/H": "Ising\nFP32",
    "INT8 affine": "INT8",
    "FP8 E5M2": "FP8\nE5M2",
    "FP8 E4M3": "FP8\nE4M3",
    "INT6 both": "INT6",
    "INT4 both": "INT4",
})
solver_memory["precision"] = solver_memory["bitwidth"].map(PRECISION_LABELS)
if "dataset_label" not in solver_memory.columns:
    solver_memory["dataset_label"] = solver_memory["dataset"].astype(str).str.upper()

print("quant rows:", len(quant))
print("high_beta rows:", len(high_beta))
print("int_mac rows:", len(int_mac), "| bernoulli rows:", len(bernoulli))
print("forward/backward memory rows:", len(fb_memory), "| solver memory rows:", len(solver_memory))
print(
    "update-gate reliability rows:", len(update_reliability),
    "| stress pairs:", len(update_stress_delta),
    "| s100 stress rows:", len(update_s100_results),
)
"""


fig1_full = r"""
layout = FIGURE_LAYOUTS["fig1_full_adjust"]
fig = plt.figure(figsize=size("fig1_full"))
gs = gridspec.GridSpec(2, 4, figure=fig, height_ratios=[1.0, 0.62], wspace=layout["wspace"], hspace=layout["hspace"])
axes = [
    fig.add_subplot(gs[0, 0]),
    fig.add_subplot(gs[0, 1]),
    fig.add_subplot(gs[0, 2]),
    fig.add_subplot(gs[0, 3]),
    fig.add_subplot(gs[1, :]),
]
draw_fig1a(axes[0], "(a)")
draw_fig1b(axes[1], "(b)")
draw_fig1c(axes[2], "(c)")
draw_fig1d(axes[3], "(d)")
draw_fig1e(axes[4], "(e)")
apply_adjust(fig, "fig1_full_adjust")
export_fig(fig, "fig1_algorithm_to_pe_mapping_notebook")
show_fig(fig)
"""

fig2_full = r"""
fig, axes = plt.subplots(2, 2, figsize=size("fig2_full"), gridspec_kw={"width_ratios": [1.10, 1.0], "height_ratios": [1.0, 1.0]})
axes = axes.ravel()
for axis in axes:
    ig.square_axis_box(axis)
draw_fig2d(axes[0], epoch50_curves, "(a)")
draw_fig2a(axes[1], fig2_summary, "(b)")
draw_fig2b(axes[2], e20, "(c)", add_legend=True)
draw_fig2c(axes[3], e20, "(d)")
apply_adjust(fig, "fig2_full_adjust")
export_fig(fig, "fig2_quantization_accuracy_window_notebook")
show_fig(fig)
"""

fig2d_full = r"""
fig, ax = plt.subplots(figsize=size("fig2a_panel"))
draw_fig2d(ax, epoch50_curves, "(a)")
apply_adjust(fig, "fig2a_adjust")
export_fig(fig, "fig2a_bs1024_epoch100_accuracy_curves_notebook")
show_fig(fig)
"""

fig2d_no_classic_full = r"""
fig, ax = plt.subplots(figsize=size("fig2a_panel"))
draw_fig2d(ax, epoch50_curves, "(a)", include_classic=False)
apply_adjust(fig, "fig2a_adjust")
export_fig(fig, "fig2a_bs1024_epoch100_accuracy_curves_no_classic_notebook")
show_fig(fig)
"""

fig3_full = r"""
layout = FIGURE_LAYOUTS["fig3_full"]
fig = plt.figure(figsize=size("fig3_full"))
gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.00, 1.05], wspace=layout["outer_wspace"])
ax_force = fig.add_subplot(gs[0, 0])
sub_gs = gs[0, 1].subgridspec(2, 2, wspace=layout["prob_wspace"], hspace=layout["prob_hspace"])
prob_axes = [fig.add_subplot(sub_gs[i, j]) for i in range(2) for j in range(2)]
ig.square_axis_box(ax_force)
for axis in prob_axes:
    ig.square_axis_box(axis)
draw_fig3a(ax_force, int_mac, "(a)")
draw_fig3b(prob_axes, bernoulli, None, label="(b)")
apply_adjust(fig, "fig3_full")
shift_axes_by_row(prob_axes, top_shift=layout["top_row_shift"], bottom_shift=layout["bottom_row_shift"])
a_pos = ax_force.get_position()
add_group_title(
    fig,
    prob_axes,
    "p-bit Spin Probability Distribution",
    label="(b)",
    title_pad=layout["title_pad"],
    label_xpad=layout["panel_label_xpad"],
    label_y=a_pos.y0 + 1.10 * a_pos.height,
)
export_fig(fig, "fig3_pbit_hardware_operating_envelope_notebook")
show_fig(fig)
"""

fig2_3_full = r"""
ig.fig2_3_quant_hardware_composite(quant, int_mac, bernoulli, NOTEBOOK_FIG_DIR)
combined_path = NOTEBOOK_FIG_DIR / "fig2_3_quantization_hardware_composite.png"
if IPyImage is not None:
    display(IPyImage(filename=str(combined_path)))
print("saved:", combined_path)
"""

fig4_full = r"""
fig = plt.figure(figsize=size("fig4_full"))
layout = FIGURE_LAYOUTS["fig4_full_adjust"]
gs = gridspec.GridSpec(
    2,
    5,
    figure=fig,
    width_ratios=[1.12, 0.052, 0.145, 1.02, 1.02],
    height_ratios=[1.00, 1.02],
    left=layout["left"],
    right=layout["right"],
    top=layout["top"],
    bottom=layout["bottom"],
    wspace=layout["wspace"],
    hspace=layout["hspace"],
)
ax_heat = fig.add_subplot(gs[:, 0])
cbar_ax = fig.add_subplot(gs[:, 1])
ax_conv = fig.add_subplot(gs[0, 3])
ax_sweeps = fig.add_subplot(gs[0, 4])
ax_lower = fig.add_subplot(gs[1, 3:5])
ig._plot_annealing_heatmap(ax_heat, high_beta, cbar_ax=cbar_ax)
ig._plot_beta_endpoint_summary(ax_conv, high_beta)
ig._plot_sweeps_tradeoff(ax_sweeps, sweep_budget)
ig._plot_update_prob_reliability_window(ax_lower, update_reliability, update_reliability_summary)
cbar_pos = cbar_ax.get_position()
cbar_ax.set_position([cbar_pos.x0 - 0.017, cbar_pos.y0, cbar_pos.width, cbar_pos.height])
# Fig.4(e/f) disabled in the main compact layout:
# ax_impact = fig.add_subplot(gs[1, 2:4])
# ax_reg = fig.add_subplot(gs[1, 4])
# ig._plot_multiseed_late_tail(ax_impact, update_reliability_curves, update_reliability, tail_epochs=15)
# ig._plot_gated_vs_ungated_dominance(ax_reg, update_reliability, update_reliability_summary)
ig._add_fig4_composite_labels(fig, [ax_heat, ax_conv, ax_sweeps, ax_lower])
export_fig(fig, "fig4_annealing_control_sweet_spot_notebook")
show_fig(fig)
"""

fig4_5_full = r"""
ig.fig4_5_control_memory_composite(
    high_beta,
    sweep_budget,
    update_summary,
    fb_memory,
    NOTEBOOK_FIG_DIR,
    reliability_rows=update_reliability,
    reliability_summary=update_reliability_summary,
)
combined_path = NOTEBOOK_FIG_DIR / "fig4_5_control_memory_composite.png"
if IPyImage is not None:
    display(IPyImage(filename=str(combined_path)))
print("saved:", combined_path)
"""

fig4d_full = r"""
fig, axes = plt.subplots(1, 2, figsize=size("fig4d_panel"), gridspec_kw={"width_ratios": [1.16, 1.0]})
draw_fig4d(axes, update_reliability, update_reliability_summary, "(a)", "(b)")
fig.subplots_adjust(left=0.080, right=0.985, top=0.845, bottom=0.215, wspace=0.28)
export_fig(fig, "fig4d_update_gate_reliability_notebook")
show_fig(fig)
"""

fig4e_full = r"""
fig, axes = plt.subplots(1, 2, figsize=size("fig4e_panel"), gridspec_kw={"width_ratios": [1.16, 1.0]})
draw_fig4e(axes, update_reliability_curves, update_reliability, "(a)", "(b)")
fig.subplots_adjust(left=0.080, right=0.985, top=0.845, bottom=0.215, wspace=0.28)
export_fig(fig, "fig4e_late_stage_regression_notebook")
show_fig(fig)
"""

fig5_full = r"""
fig = plt.figure(figsize=size("fig5_full"))
layout = FIGURE_LAYOUTS["fig5_full_adjust"]
gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.35, 0.95], hspace=layout["hspace"])
ax0 = fig.add_subplot(gs[0, 0])
ax1 = fig.add_subplot(gs[1, 0])
draw_fig5a(ax0, fb_memory, "(a)")
draw_fig5b(ax1, fb_memory, "(b)")
apply_adjust(fig, "fig5_full_adjust")
export_fig(fig, "fig5_memory_storage_advantage_notebook")
show_fig(fig)
"""

all_full = "\n\n".join(
    [
        fig1_full.replace('show_fig(fig)', 'plt.close(fig)'),
        fig2_full.replace('show_fig(fig)', 'plt.close(fig)'),
        fig2d_full.replace('show_fig(fig)', 'plt.close(fig)'),
        fig2d_no_classic_full.replace('show_fig(fig)', 'plt.close(fig)'),
        fig3_full.replace('show_fig(fig)', 'plt.close(fig)'),
        fig4_full.replace('show_fig(fig)', 'plt.close(fig)'),
        # Fig.4(e/f) supplementary cells are intentionally not part of regenerate-all.
        fig5_full.replace('show_fig(fig)', 'plt.close(fig)'),
        fig4_5_full,
    ]
)


def build_cells() -> list[dict]:
    cells: list[dict] = [
        md(
            """
            # IEDM Editable Figure Notebook

            本 notebook 汇总 Fig.1--Fig.5 的生图 Python 逻辑，并按 **每个子图一个 code cell、每张大图一个 code cell** 组织，便于逐个修改。

            - 单独 panel cell：定义 `draw_figXa(...)` 并立即显示该 panel；
            - full figure cell：复用前面的 panel 函数，导出整张图；
            - 默认导出 PNG/PDF/SVG 到 `outputs/consolidated/iedm_pbit_pe_quantized_ising/notebook_exports/`，不会覆盖正式 `figures/` 目录。
            - 图尺寸和布局集中在第一个 code cell 的 `FIGURE_SIZES` / `FIGURE_LAYOUTS`；优先改这里，而不是逐个翻 cell 找 `figsize`。

            修改建议：先改 panel cell，再运行对应 full figure cell；确认后再手动复制导出的 PNG/PDF/SVG。
            """
        ),
        code(setup_code),
        code(data_code),
    ]

    cells += [md("## Fig.1 Algorithm-to-PE Mapping")]
    cells += panel_cell("Fig.1a Conventional vs Ising-BNN Training", src(panels.draw_fig1a), "fig, ax = plt.subplots(figsize=size('fig1_panel'))\ndraw_fig1a(ax)\nshow_fig(fig)", "fig1a_conventional_vs_ising_bnn_training_panel")
    cells += panel_cell("Fig.1b Dynamic Target-QUBO to Quantized J_aug", src(panels.draw_fig1b), "fig, ax = plt.subplots(figsize=size('fig1_panel'))\ndraw_fig1b(ax)\nshow_fig(fig)", "fig1b_dynamic_target_qubo_to_quantized_jaug_panel")
    cells += panel_cell("Fig.1c Broadcast-State PE Array", src(panels.draw_fig1c), "fig, ax = plt.subplots(figsize=size('fig1_panel'))\ndraw_fig1c(ax)\nshow_fig(fig)", "fig1c_broadcast_state_pe_array_panel")
    cells += panel_cell("Fig.1d VCMA-MTJ p-bit update", src(panels.draw_fig1d), "fig, ax = plt.subplots(figsize=size('fig1_panel'))\ndraw_fig1d(ax)\nshow_fig(fig)", "fig1d_vcma_mtj_pbit_update_panel")
    cells += panel_cell("Fig.1e Weight evolution and evidence map", src(panels.draw_fig1e), "fig, ax = plt.subplots(figsize=size('fig1e_panel'))\ndraw_fig1e(ax)\nshow_fig(fig)", "fig1e_weight_evolution_evidence_map_panel")
    cells += [md("### Fig.1 full composite"), code(fig1_full)]

    cells += [md("## Fig.2 Quantization Accuracy Window")]
    cells += panel_cell("Fig.2a Classic vs Quantized Ising", src(panels.draw_fig2d), "fig, ax = plt.subplots(figsize=size('fig2a_panel'))\ndraw_fig2d(ax, epoch50_curves, '(a)')\nshow_fig(fig)", "fig2a_bs1024_epoch100_accuracy_panel")
    cells += panel_cell("Fig.2b Precision window", src(panels.draw_fig2a), "fig, ax = plt.subplots(figsize=size('fig2_panel'))\ndraw_fig2a(ax, fig2_summary, '(b)')\nshow_fig(fig)", "fig2b_precision_window_panel")
    cells += panel_cell("Fig.2c Error vs accuracy", src(panels.draw_fig2b), "fig, ax = plt.subplots(figsize=size('fig2_panel'))\ndraw_fig2b(ax, e20, '(c)', add_legend=True)\nshow_fig(fig)", "fig2c_error_vs_accuracy_panel")
    cells += panel_cell("Fig.2d Target ablation", src(panels.draw_fig2c), "fig, ax = plt.subplots(figsize=size('fig2_panel'))\ndraw_fig2c(ax, e20, '(d)')\nshow_fig(fig)", "fig2d_target_ablation_panel")
    cells += [md("### Fig.2 full composite"), code(fig2_full)]
    cells += [md("### Fig.2a standalone"), code(fig2d_full)]
    cells += [md("### Fig.2a standalone without classic"), code(fig2d_no_classic_full)]

    cells += [md("## Fig.3 p-bit Hardware Operating Envelope")]
    cells += panel_cell("Fig.3a INT force dynamic range", src(panels.draw_fig3a), "fig, ax = plt.subplots(figsize=size('fig3a_panel'))\ndraw_fig3a(ax, int_mac)\nshow_fig(fig)", "fig3a_int_force_range_panel")
    cells += panel_cell(
        "Fig.3b p-bit spin probability distribution",
        src(panels.probability_selected_hists, panels.draw_fig3b),
        "layout = FIGURE_LAYOUTS['fig3b_panel']\nfig, axes = plt.subplots(2, 2, figsize=size('fig3b_panel'))\ndraw_fig3b(axes, bernoulli, None, label='')\napply_adjust(fig, 'fig3b_panel')\nshift_axes_by_row(axes, top_shift=layout['top_row_shift'], bottom_shift=layout['bottom_row_shift'])\nadd_group_title(fig, axes, 'p-bit Spin Probability Distribution', label='(b)', title_pad=layout['title_pad'], label_xpad=layout['panel_label_xpad'])\nshow_fig(fig)",
        "fig3b_pbit_probability_endpoints_panel",
    )
    cells += [md("### Fig.3 full composite"), code(fig3_full)]
    cells += [md("## Fig.2/3 21:9 composite"), code(fig2_3_full)]

    cells += [md("## Fig.4 Annealing and Update-Gate Reliability")]
    cells += panel_cell("Fig.4a INT8 high-beta heatmap", src(panels.draw_fig4a), "fig, ax = plt.subplots(figsize=size('fig4a_panel'))\ndraw_fig4a(ax, high_beta)\nshow_fig(fig)", "fig4a_int8_high_beta_heatmap_panel")
    cells += panel_cell("Fig.4b Annealing endpoint selection", src(panels.draw_fig4b), "fig, ax = plt.subplots(figsize=size('fig4bc_panel'))\ndraw_fig4b(ax, high_beta)\nshow_fig(fig)", "fig4b_annealing_endpoint_selection_panel")
    cells += panel_cell("Fig.4c Ising sweep-budget trade-off", src(panels.draw_fig4c_sweeps), "fig, ax = plt.subplots(figsize=size('fig4bc_panel'))\ndraw_fig4c_sweeps(ax, sweep_budget)\nshow_fig(fig)", "fig4c_ising_sweep_budget_tradeoff_panel")
    cells += panel_cell("Fig.4d Update-gate reliability window", src(panels.draw_fig4d_accuracy), "fig, ax = plt.subplots(figsize=size('fig4c_panel'))\ndraw_fig4d_accuracy(ax, update_reliability, update_reliability_summary, label='(d)')\nshow_fig(fig)", "fig4d_update_gate_reliability_window_panel")
    # Fig.4(e/f) supplementary late-tail/dominance panels are intentionally disabled in the main notebook flow.
    cells += [md("### Fig.4 full composite"), code(fig4_full)]

    cells += [md("## Fig.5 Forward/Backward Memory Proxy")]
    cells += panel_cell("Fig.5a F/B memory scaling", src(panels.draw_fig5a), "fig, ax = plt.subplots(figsize=size('fig5a_panel'))\ndraw_fig5a(ax, fb_memory)\nfig.subplots_adjust(left=0.125, right=0.985, top=0.865, bottom=0.190)\nshow_fig(fig)", "fig5a_fb_workset_scaling_panel")
    cells += panel_cell("Fig.5b batch-1024 memory composition", src(panels.draw_fig5b), "fig, ax = plt.subplots(figsize=size('fig5b_panel'))\ndraw_fig5b(ax, fb_memory)\nfig.subplots_adjust(left=0.125, right=0.985, top=0.855, bottom=0.285)\nshow_fig(fig)", "fig5b_workset_breakdown_panel")
    cells += [md("### Fig.5 full composite"), code(fig5_full)]
    cells += [md("## Fig.4/5 21:9 composite"), code(fig4_5_full)]

    cells += [
        md(
            """
            ## Optional: regenerate all full figures

            运行下面这个 cell 会按当前 notebook 中已经修改过的 panel 函数重新导出 Fig.1--Fig.5 notebook 版本。
            """
        ),
        code(all_full),
    ]
    return cells


def export_static_panel_figures() -> None:
    """Export compact standalone panel figures next to the editable notebook.

    The notebook cells also export the same panels when run interactively.  This
    direct export path keeps the generated artifact folder immediately usable
    after `tools/build_iedm_editable_notebook.py` finishes.
    """

    import matplotlib.pyplot as plt
    import pandas as pd

    from tools import iedm_algorithm_figures as ig

    required = [
        QUANT_RESULTS,
        HIGH_BETA_RESULTS,
        INT_MAC_STATS,
        BERNOULLI_STATS,
        SWEEP_BUDGET_RESULTS,
        FIG2_SOURCE,
        FIG2A_CURVES_SOURCE,
        FIG5_FB_MEMORY,
        UPDATE_PROB_RESULTS,
        UPDATE_PROB_CURVES,
        UPDATE_PROB_RELIABILITY_RESULTS,
        UPDATE_PROB_RELIABILITY_SUMMARY,
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        print("Skipped standalone panel export; missing source files:")
        for path in missing:
            print(" -", path)
        return

    NOTEBOOK_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    ig.setup_style()
    for stale_glob in [
        "fig4c_update_prob_accuracy_impact_panel.*",
        "fig4c_update_gate_reliability_panel.*",
        "fig4c_update_probability_sweep_panel.*",
        "fig4d_update_gate_reliability_panel.*",
        "fig4e_late_stage_regression_panel.*",
        "fig4e_late_stage_regression_notebook.*",
        "fig4f_gated_vs_ungated_dominance_panel.*",
    ]:
        for stale in NOTEBOOK_EXPORT_DIR.glob(stale_glob):
            stale.unlink()

    quant = pd.read_csv(QUANT_RESULTS, encoding="utf-8-sig")
    high_beta = pd.read_csv(HIGH_BETA_RESULTS, encoding="utf-8-sig")
    int_mac = pd.read_csv(INT_MAC_STATS, encoding="utf-8-sig")
    bernoulli = pd.read_csv(BERNOULLI_STATS, encoding="utf-8-sig")
    sweep_budget = pd.read_csv(SWEEP_BUDGET_RESULTS, encoding="utf-8-sig")
    update_summary = pd.read_csv(UPDATE_PROB_RESULTS, encoding="utf-8-sig")
    update_curves = pd.read_csv(UPDATE_PROB_CURVES, encoding="utf-8-sig")
    update_reliability = pd.read_csv(UPDATE_PROB_RELIABILITY_RESULTS, encoding="utf-8-sig")
    update_reliability_summary = pd.read_csv(UPDATE_PROB_RELIABILITY_SUMMARY, encoding="utf-8-sig")
    update_reliability_curves = pd.read_csv(UPDATE_PROB_RELIABILITY_CURVES, encoding="utf-8-sig")
    update_s100_results = ig.read_csv_optional(UPDATE_PROB_S100_RESULTS)
    update_s100_curves = ig.read_csv_optional(UPDATE_PROB_S100_CURVES)
    update_impact_rows = update_s100_results if not update_s100_results.empty else update_reliability
    update_impact_curves = update_s100_curves if not update_s100_curves.empty else pd.DataFrame()
    fig2_summary = pd.read_csv(FIG2_SOURCE, encoding="utf-8-sig")
    epoch50_curves = pd.read_csv(FIG2A_CURVES_SOURCE, encoding="utf-8-sig")
    fb_memory = pd.read_csv(FIG5_FB_MEMORY, encoding="utf-8-sig")
    e20 = quant[quant["epochs"].eq(20)].copy()

    def quant_category(row) -> str:
        method = str(row.get("ising_coupling_quant_method") or "")
        bits = ig.safe_float(row.get("ising_coupling_quant_bits"))
        if method.startswith("fp8"):
            return "FP8"
        if method.startswith("int") or method.startswith("log2"):
            return f"INT{int(bits)}" if math.isfinite(bits) else "INT"
        if method == "none":
            return "FP32"
        return "Other"

    e20["category"] = e20.apply(quant_category, axis=1)
    fig2_summary["plot_label_short"] = fig2_summary["plot_label"].replace(
        {
            "Classic FP32": "Classic",
            "Ising FP32 J/H": "Ising\nFP32",
            "INT8 affine": "INT8",
            "FP8 E5M2": "FP8\nE5M2",
            "FP8 E4M3": "FP8\nE4M3",
            "INT6 both": "INT6",
            "INT4 both": "INT4",
        }
    )

    def export_fig(fig, stem: str) -> None:
        fig.patch.set_facecolor(ig.TOKENS["surface"])
        for ext in ("png", "pdf"):
            fig.savefig(
                NOTEBOOK_EXPORT_DIR / f"{stem}.{ext}",
                bbox_inches="tight",
                facecolor=ig.TOKENS["surface"],
                transparent=False,
            )
        fig.savefig(
            NOTEBOOK_EXPORT_DIR / f"{stem}.svg",
            bbox_inches="tight",
            facecolor="none",
            transparent=True,
        )
        plt.close(fig)

    panel_specs = [
        ("fig1a_conventional_vs_ising_bnn_training_panel", FIGURE_SIZES["fig1_panel"], lambda ax: panels.draw_fig1a(ax)),
        ("fig1b_dynamic_target_qubo_to_quantized_jaug_panel", FIGURE_SIZES["fig1_panel"], lambda ax: panels.draw_fig1b(ax)),
        ("fig1c_broadcast_state_pe_array_panel", FIGURE_SIZES["fig1_panel"], lambda ax: panels.draw_fig1c(ax)),
        ("fig1d_vcma_mtj_pbit_update_panel", FIGURE_SIZES["fig1_panel"], lambda ax: panels.draw_fig1d(ax)),
        ("fig1e_weight_evolution_evidence_map_panel", FIGURE_SIZES["fig1e_panel"], lambda ax: panels.draw_fig1e(ax)),
        ("fig2a_bs1024_epoch100_accuracy_panel", FIGURE_SIZES["fig2a_panel"], lambda ax: panels.draw_fig2d(ax, epoch50_curves, "(a)")),
        ("fig2a_bs1024_epoch100_accuracy_no_classic_panel", FIGURE_SIZES["fig2a_panel"], lambda ax: panels.draw_fig2d(ax, epoch50_curves, "(a)", include_classic=False)),
        ("fig2b_precision_window_panel", FIGURE_SIZES["fig2_panel"], lambda ax: panels.draw_fig2a(ax, fig2_summary, "(b)")),
        ("fig2c_error_vs_accuracy_panel", FIGURE_SIZES["fig2_panel"], lambda ax: panels.draw_fig2b(ax, e20, "(c)", add_legend=True)),
        ("fig2d_target_ablation_panel", FIGURE_SIZES["fig2_panel"], lambda ax: panels.draw_fig2c(ax, e20, "(d)")),
        ("fig3a_int_force_range_panel", FIGURE_SIZES["fig3a_panel"], lambda ax: panels.draw_fig3a(ax, int_mac)),
        ("fig4a_int8_high_beta_heatmap_panel", FIGURE_SIZES["fig4a_panel"], lambda ax: panels.draw_fig4a(ax, high_beta)),
        ("fig4b_annealing_endpoint_selection_panel", FIGURE_SIZES["fig4bc_panel"], lambda ax: panels.draw_fig4b(ax, high_beta)),
        ("fig4c_ising_sweep_budget_tradeoff_panel", FIGURE_SIZES["fig4bc_panel"], lambda ax: panels.draw_fig4c_sweeps(ax, sweep_budget)),
        ("fig4d_update_gate_reliability_window_panel", FIGURE_SIZES["fig4c_panel"], lambda ax: panels.draw_fig4d_accuracy(ax, update_reliability, update_reliability_summary, label="(d)")),
        # Fig.4(e/f) supplementary panels disabled for the compact main layout.
        ("fig5a_fb_workset_scaling_panel", FIGURE_SIZES["fig5a_panel"], lambda ax: panels.draw_fig5a(ax, fb_memory)),
    ]
    for stem, figsize, drawer in panel_specs:
        fig, ax = plt.subplots(figsize=figsize)
        drawer(ax)
        export_fig(fig, stem)

    # Fig.4(e/f) standalone supplementary exports disabled in this compact figure pass.

    fig = plt.figure(figsize=FIGURE_SIZES["fig4_full"])
    layout = FIGURE_LAYOUTS["fig4_full_adjust"]
    gs = gridspec.GridSpec(
        2,
        5,
        figure=fig,
        width_ratios=[1.12, 0.052, 0.145, 1.02, 1.02],
        height_ratios=[1.00, 1.02],
        left=layout["left"],
        right=layout["right"],
        top=layout["top"],
        bottom=layout["bottom"],
        wspace=layout["wspace"],
        hspace=layout["hspace"],
    )
    ax_heat = fig.add_subplot(gs[:, 0])
    cbar_ax = fig.add_subplot(gs[:, 1])
    ax_conv = fig.add_subplot(gs[0, 3])
    ax_sweeps = fig.add_subplot(gs[0, 4])
    ax_lower = fig.add_subplot(gs[1, 3:5])
    ig._plot_annealing_heatmap(ax_heat, high_beta, cbar_ax=cbar_ax)
    ig._plot_beta_endpoint_summary(ax_conv, high_beta)
    ig._plot_sweeps_tradeoff(ax_sweeps, sweep_budget)
    ig._plot_update_prob_reliability_window(ax_lower, update_reliability, update_reliability_summary)
    cbar_pos = cbar_ax.get_position()
    cbar_ax.set_position([cbar_pos.x0 - 0.017, cbar_pos.y0, cbar_pos.width, cbar_pos.height])
    # Fig.4(e/f) disabled in the main compact layout.
    ig._add_fig4_composite_labels(fig, [ax_heat, ax_conv, ax_sweeps, ax_lower])
    export_fig(fig, "fig4_annealing_control_sweet_spot_notebook")

    for stale in NOTEBOOK_EXPORT_DIR.glob("fig5b_batch_scaled_saving_panel.*"):
        stale.unlink()
    for stale in NOTEBOOK_EXPORT_DIR.glob("fig5c_workset_breakdown_panel.*"):
        stale.unlink()

    fig, ax = plt.subplots(figsize=FIGURE_SIZES["fig5b_panel"])
    panels.draw_fig5b(ax, fb_memory)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.855, bottom=0.285)
    export_fig(fig, "fig5b_workset_breakdown_panel")

    fig = plt.figure(figsize=FIGURE_SIZES["fig5_full"])
    layout = FIGURE_LAYOUTS["fig5_full_adjust"]
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.35, 0.95], hspace=layout["hspace"])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0])
    panels.draw_fig5a(ax0, fb_memory, "(a)")
    panels.draw_fig5b(ax1, fb_memory, "(b)")
    fig.subplots_adjust(**{key: value for key, value in layout.items() if key in {"left", "right", "top", "bottom", "wspace", "hspace"}})
    export_fig(fig, "fig5_memory_storage_advantage_notebook")

    ig.fig4_5_control_memory_composite(
        high_beta,
        sweep_budget,
        update_summary,
        fb_memory,
        NOTEBOOK_EXPORT_DIR,
        reliability_rows=update_reliability,
        reliability_summary=update_reliability_summary,
    )

    fig, axes = plt.subplots(2, 2, figsize=FIGURE_SIZES["fig3b_panel"])
    panels.draw_fig3b(axes, bernoulli, None, label="")
    layout = FIGURE_LAYOUTS["fig3b_panel"]
    allowed = {"left", "right", "top", "bottom", "wspace", "hspace"}
    fig.subplots_adjust(**{key: value for key, value in layout.items() if key in allowed})
    for idx, ax in enumerate(list(axes.ravel())):
        pos = ax.get_position()
        dy = layout["top_row_shift"] if idx < 2 else layout["bottom_row_shift"]
        ax.set_position([pos.x0, pos.y0 + dy, pos.width, pos.height])
    visible = [ax for ax in list(axes.ravel()) if ax.get_visible()]
    left = min(ax.get_position().x0 for ax in visible)
    right = max(ax.get_position().x1 for ax in visible)
    top = max(ax.get_position().y1 for ax in visible)
    fig.text(left - layout["panel_label_xpad"], min(0.975, top + layout["title_pad"] - 0.026), "(b)", ha="right", va="top", fontsize=8.8, fontweight="bold", color=ig.TOKENS["ink"])
    fig.text(0.5 * (left + right), min(0.985, top + layout["title_pad"]), "p-bit Spin Probability Distribution", ha="center", va="top", fontsize=8.6, fontweight="semibold", color=ig.TOKENS["ink"])
    export_fig(fig, "fig3b_pbit_probability_endpoints_panel")

    print(f"Exported standalone panel PNG/PDF/SVG files -> {NOTEBOOK_EXPORT_DIR}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": build_cells(),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")
    print(f"Cells: {len(nb['cells'])}")
    export_static_panel_figures()


if __name__ == "__main__":
    main()



from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from data_pipeline import build_dataloaders
from main import build_criterion, build_model
from models.bnn import BinaryConv2d, BinaryLinear, configure_binary_layers_for_ising
from solver.cuda_ising import PBitCUDAIsingMachine
from solver.hybrid_optimizer import DynamicTargetQUBOOptimizer
from solver.quantization import quantize_couplings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "consolidated" / "iedm_pbit_pe_quantized_ising"


TOKENS = {
    "panel": "#FFFFFF",
    "ink": "#111827",
    "muted": "#4B5563",
    "grid": "#D1D5DB",
}


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Segoe UI", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "dejavusans",
            "figure.facecolor": "none",
            "savefig.facecolor": "none",
            "savefig.edgecolor": "none",
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": "black",
            "axes.linewidth": 1.8,
            "axes.titleweight": "semibold",
            "axes.labelcolor": TOKENS["ink"],
            "xtick.color": TOKENS["ink"],
            "ytick.color": TOKENS["ink"],
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


class _NoOpIsingSolver:
    """Only used so DynamicTargetQUBOOptimizer can register real runtime hooks."""

    num_sweeps = 0


def _module_by_name(model: torch.nn.Module, layer_name: str) -> torch.nn.Module:
    modules = dict(model.named_modules())
    if layer_name not in modules:
        available = [name for name, module in modules.items() if isinstance(module, (BinaryConv2d, BinaryLinear))]
        raise ValueError(f"Unknown layer {layer_name!r}. Binary layers: {available}")
    module = modules[layer_name]
    if not isinstance(module, (BinaryConv2d, BinaryLinear)):
        raise TypeError(f"Layer {layer_name!r} is {type(module)!r}, not BinaryConv2d/BinaryLinear")
    return module


@torch.no_grad()
def _pick_channel(j_aug: torch.Tensor, mode: str, requested: int | None) -> int:
    if requested is not None:
        if requested < 0 or requested >= j_aug.shape[0]:
            raise ValueError(f"channel must be in [0, {j_aug.shape[0] - 1}], got {requested}")
        return int(requested)
    mode = mode.lower()
    if mode == "first":
        return 0
    if mode == "max_abs":
        return int(j_aug.abs().sum(dim=(1, 2)).argmax().item())
    if mode == "max_h":
        h_half = j_aug[:, :-1, -1]
        return int(h_half.abs().sum(dim=1).argmax().item())
    raise ValueError(f"Unsupported channel selection mode: {mode}")


def _select_plot_indices(n_spins: int, crop: int, include_aux: bool) -> list[int]:
    """Return plotted spin indices, optionally reserving the last slot for aux +1."""

    if crop <= 0 or crop >= n_spins + 1:
        return list(range(n_spins + 1))

    if include_aux:
        n_regular = max(crop - 1, 1)
        return list(range(min(n_regular, n_spins))) + [n_spins]
    return list(range(min(crop, n_spins + 1)))


def _build_runtime_j_aug(args: argparse.Namespace) -> dict:
    _seed_everything(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    train_loader, _ = build_dataloaders(
        args.dataset,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        num_workers=args.num_workers,
        drop_last_train=True,
    )
    model = build_model(args.dataset, device, model_variant=args.model_variant)
    configure_binary_layers_for_ising(model, enabled=True, scale_grad=True)
    model.train()

    # The optimizer object is used here only to reuse the exact runtime hooks and
    # Dynamic Target-QUBO helper methods. No p-bit solve is launched.
    optimizer = DynamicTargetQUBOOptimizer(
        model,
        _NoOpIsingSolver(),
        eta=args.eta,
        target_domain="binary_unscaled",
        force_scale_mode="theoretical_bound",
        coupling_quant_method=args.quant_method,
        coupling_quant_bits=args.bits,
        coupling_quant_target=args.quant_target,
    )

    criterion = build_criterion()
    data, target = next(iter(train_loader))
    data = data.to(device, non_blocking=True)
    target = target.to(device, non_blocking=True)

    model.zero_grad(set_to_none=True)
    output = model(data)
    loss = criterion(output, target)
    loss.backward()

    module = _module_by_name(model, args.layer)
    rec = optimizer.record.get(args.layer)
    if not rec or "X" not in rec or "dZ" not in rec:
        raise RuntimeError(f"Forward/backward hooks did not capture X and dZ for layer {args.layer!r}")

    X = rec["X"]
    dZ = rec["dZ"]
    W_old = module.weight.detach()
    Z_tilde = optimizer._binary_target(module, X, dZ, W_old)

    if isinstance(module, BinaryConv2d):
        cout, cin_per_group, kernel_h, kernel_w = module.weight.shape
        fan_in = cin_per_group * kernel_h * kernel_w
        X_unfold = F.unfold(
            X,
            kernel_size=module.kernel_size,
            dilation=module.dilation,
            padding=module.padding,
            stride=module.stride,
        )
        X_mat = X_unfold.transpose(1, 2).reshape(-1, fan_in)
        Z_mat = Z_tilde.permute(0, 2, 3, 1).reshape(-1, cout)
        output_channels = cout
    else:
        X_mat = X.reshape(X.size(0), -1)
        Z_mat = Z_tilde.reshape(Z_tilde.size(0), -1)
        output_channels = module.out_features

    J = optimizer._gram_matrix(X_mat)
    H = optimizer._qubo_bias(X_mat, Z_mat)

    quant_stats = None
    J_plot_source = J
    H_plot_source = H
    if args.quant_method != "none":
        J_plot_source, H_plot_source, quant_stats = quantize_couplings(
            J,
            H,
            method=args.quant_method,
            bits=args.bits,
            target=args.quant_target,
        )

    # Use the same augmentation routine consumed by the p-bit CUDA solver:
    # J_aug = [[J with zero diagonal, h/2], [h^T/2, 0]].
    j_aug = PBitCUDAIsingMachine._augment_couplings(J_plot_source, H_plot_source)
    channel = _pick_channel(j_aug, args.channel_select, args.channel)
    indices = _select_plot_indices(J.shape[0], args.crop, args.include_aux)

    full_matrix = j_aug[channel].detach().cpu().numpy()
    plot_matrix = full_matrix[np.ix_(indices, indices)]
    h_vector = H[channel].detach().cpu().numpy()

    metadata = {
        "dataset": args.dataset,
        "model_variant": args.model_variant,
        "layer": args.layer,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "eta": args.eta,
        "device": str(device),
        "loss": float(loss.detach().cpu().item()),
        "channel": int(channel),
        "channel_select": args.channel_select if args.channel is None else "explicit",
        "K_output_channels": int(output_channels),
        "D_fan_in": int(J.shape[0]),
        "J_aug_dim": int(j_aug.shape[-1]),
        "plotted_dim": int(plot_matrix.shape[0]),
        "include_auxiliary_spin": bool(args.include_aux and indices[-1] == J.shape[0]),
        "plotted_indices": [int(index) for index in indices],
        "matrix_kind": "quantized_augmented" if args.quant_method != "none" else "fp32_runtime_augmented",
        "quant_method": args.quant_method,
        "bits": int(args.bits),
        "quant_target": args.quant_target,
        "J_abs_max": float(J.detach().abs().max().cpu().item()),
        "H_abs_max": float(H.detach().abs().max().cpu().item()),
        "J_aug_abs_max": float(j_aug.detach().abs().max().cpu().item()),
        "J_aug_mean": float(j_aug.detach().mean().cpu().item()),
        "J_aug_std": float(j_aug.detach().std().cpu().item()),
    }
    if quant_stats is not None:
        metadata["quant_stats"] = quant_stats

    return {
        "J": J.detach().cpu().numpy(),
        "H": H.detach().cpu().numpy(),
        "H_channel": h_vector,
        "J_aug_full_channel": full_matrix,
        "J_aug_plot": plot_matrix,
        "indices": indices,
        "metadata": metadata,
    }


def _write_csv_matrix(path: Path, matrix: np.ndarray, indices: Iterable[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if indices is None:
        np.savetxt(path, matrix, delimiter=",")
        return
    indices = list(indices)
    header = ",".join(["idx"] + [str(index) for index in indices])
    rows = np.column_stack([np.asarray(indices, dtype=float), matrix])
    np.savetxt(path, rows, delimiter=",", header=header, comments="")


def _output_suffix(metadata: dict) -> str:
    if metadata["matrix_kind"] == "quantized_augmented":
        return f"_{metadata['quant_method']}_{metadata['bits']}b_{metadata['quant_target']}"
    return ""


def _plot_j_aug_heatmap(result: dict, args: argparse.Namespace, figure_dir: Path) -> list[Path]:
    _configure_matplotlib()
    matrix = result["J_aug_plot"]
    metadata = result["metadata"]
    indices = result["indices"]

    nonzero_abs = np.abs(matrix[np.abs(matrix) > 0])
    vmax = float(np.quantile(nonzero_abs, args.color_quantile)) if nonzero_abs.size else 1.0
    vmax = max(vmax, 1e-12)
    if args.force_symmetric_range:
        vmax = max(vmax, float(np.max(np.abs(matrix))))

    cmap = LinearSegmentedColormap.from_list(
        "iedm_signed_jaug",
        ["#1F4E8C", "#EAF1FE", "#FFFFFF", "#FFE7C2", "#B45524"],
        N=256,
    )
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig_size = (args.width, args.height)
    fig, ax = plt.subplots(figsize=fig_size, dpi=args.dpi)
    im = ax.imshow(matrix, cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(args.frame_width)

    dim = matrix.shape[0]
    if dim <= args.max_tick_labels:
        tick_positions = np.arange(dim)
        tick_labels = ["aux" if index == metadata["D_fan_in"] else str(index) for index in indices]
    else:
        tick_positions = np.unique(
            np.clip(
                np.array([0, dim // 4, dim // 2, 3 * dim // 4, dim - 1], dtype=int),
                0,
                dim - 1,
            )
        )
        tick_labels = ["aux" if indices[pos] == metadata["D_fan_in"] else str(indices[pos]) for pos in tick_positions]

    if args.clean:
        # Clean Fig.1 inset mode: no title, no axis labels, no tick numbers,
        # and no text annotations.  The matrix geometry, black frame, aux
        # boundary, and colorbar remain as visual cues.
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")
    else:
        ax.set_xticks(tick_positions)
        ax.set_yticks(tick_positions)
        ax.set_xticklabels(tick_labels, fontsize=args.tick_fontsize)
        # Keep the auxiliary column label on x only; the bottom-left y="aux" tick
        # otherwise collides with the x=0 tick in the compact IEDM-sized panel.
        y_tick_labels = ["" if label == "aux" else label for label in tick_labels]
        ax.set_yticklabels(y_tick_labels, fontsize=args.tick_fontsize)
        ax.tick_params(axis="both", which="major", pad=1.0, length=3.0, width=1.2)

        ax.set_xlabel("Spin index $j$", fontsize=args.label_fontsize, labelpad=2)
        ax.set_ylabel("Spin index $i$", fontsize=args.label_fontsize, labelpad=2)
        ax.set_title(
            r"Runtime augmented coupling $J_{\rm aug}^{(k)}$",
            fontsize=args.title_fontsize,
            color=TOKENS["ink"],
            pad=8,
        )

    if metadata["include_auxiliary_spin"]:
        aux_pos = dim - 1
        ax.axhline(aux_pos - 0.5, color="black", linewidth=1.2)
        ax.axvline(aux_pos - 0.5, color="black", linewidth=1.2)

    ax.set_xlim(-0.5, dim - 0.5)
    ax.set_ylim(dim - 0.5, -0.5)

    if not args.clean:
        subtitle = (
            f"{metadata['dataset'].upper()} / {metadata['model_variant']} / {metadata['layer']} / "
            f"k={metadata['channel']} / D+1={metadata['J_aug_dim']}"
        )
        fig.text(
            0.5,
            0.045,
            subtitle,
            ha="center",
            va="bottom",
            fontsize=args.subtitle_fontsize,
            color=TOKENS["muted"],
        )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
    cbar.outline.set_linewidth(1.2)
    cbar.outline.set_edgecolor("black")
    if args.clean:
        cbar.set_ticks([])
        cbar.ax.set_ylabel("")
        cbar.ax.tick_params(length=0)
        fig.subplots_adjust(left=0.035, right=0.885, top=0.985, bottom=0.035)
    else:
        cbar.set_ticks([-vmax, 0.0, vmax])
        cbar.set_ticklabels([r"$-$", "0", r"$+$"])
        cbar.ax.tick_params(labelsize=args.tick_fontsize, length=2.5, width=1.0, pad=1.5)
        cbar.set_label("Coupling value", fontsize=args.label_fontsize, labelpad=4)
        fig.subplots_adjust(left=0.16, right=0.86, top=0.88, bottom=0.16)

    figure_dir.mkdir(parents=True, exist_ok=True)
    suffix = _output_suffix(metadata)
    stem = args.figure_stem + suffix
    paths = []
    for extension in ("png", "pdf", "svg"):
        path = figure_dir / f"{stem}.{extension}"
        fig.savefig(path, dpi=args.dpi, transparent=args.transparent, bbox_inches="tight", pad_inches=0.02)
        paths.append(path)
    plt.close(fig)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot a real runtime Dynamic Target-QUBO augmented coupling matrix J_aug.",
    )
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "cifar10"])
    parser.add_argument("--model-variant", default="mnist_tiny_cnn")
    parser.add_argument("--layer", default="conv2")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--eta", type=float, default=0.4)
    parser.add_argument("--channel", type=int, default=None)
    parser.add_argument("--channel-select", default="max_abs", choices=["first", "max_abs", "max_h"])
    parser.add_argument("--crop", type=int, default=40, help="Displayed dimension. If --include-aux, last slot is aux +1.")
    parser.add_argument("--include-aux", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quant-method", default="none")
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--quant-target", default="both")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--figure-stem", default="fig1_real_jaug_heatmap")
    parser.add_argument("--clean", action=argparse.BooleanOptionalAction, default=True,
                        help="Hide all titles, axis text, tick labels, colorbar text, and subtitles.")
    parser.add_argument("--width", type=float, default=3.15)
    parser.add_argument("--height", type=float, default=3.25)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--transparent", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--frame-width", type=float, default=1.9)
    parser.add_argument("--title-fontsize", type=float, default=9.4)
    parser.add_argument("--subtitle-fontsize", type=float, default=7.6)
    parser.add_argument("--label-fontsize", type=float, default=8.5)
    parser.add_argument("--tick-fontsize", type=float, default=7.4)
    parser.add_argument("--annotation-fontsize", type=float, default=7.4)
    parser.add_argument("--max-tick-labels", type=int, default=18)
    parser.add_argument("--color-quantile", type=float, default=0.95)
    parser.add_argument("--force-symmetric-range", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if not (0.5 <= args.color_quantile <= 1.0):
        raise ValueError("--color-quantile must be in [0.5, 1.0]")
    if args.crop < 2:
        raise ValueError("--crop must be >= 2")
    return args


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    figure_dir = out_dir / "figures"
    source_dir = out_dir / "source_data"

    result = _build_runtime_j_aug(args)
    metadata = result["metadata"]
    metadata["color_quantile"] = float(args.color_quantile)
    metadata["clean_figure"] = bool(args.clean)
    metadata["color_scale_note"] = (
        "Heatmap colors are clipped symmetrically at the selected nonzero absolute-value quantile "
        "unless --force-symmetric-range is enabled; source CSV stores unclipped values."
    )
    suffix = _output_suffix(metadata)

    source_dir.mkdir(parents=True, exist_ok=True)
    _write_csv_matrix(source_dir / f"real_jaug_full_channel_matrix{suffix}.csv", result["J_aug_full_channel"])
    _write_csv_matrix(source_dir / f"real_jaug_plotted_matrix{suffix}.csv", result["J_aug_plot"], result["indices"])
    _write_csv_matrix(source_dir / f"real_j_matrix{suffix}.csv", result["J"])
    _write_csv_matrix(source_dir / f"real_h_matrix{suffix}.csv", result["H"])

    with (source_dir / f"real_jaug_heatmap_metadata{suffix}.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)

    paths = _plot_j_aug_heatmap(result, args, figure_dir)
    print("Generated real runtime J_aug heatmap:")
    for path in paths:
        print(f"  {path}")
    print("Source data:")
    print(f"  {source_dir / f'real_jaug_full_channel_matrix{suffix}.csv'}")
    print(f"  {source_dir / f'real_jaug_plotted_matrix{suffix}.csv'}")
    print(f"  {source_dir / f'real_jaug_heatmap_metadata{suffix}.json'}")
    print(
        "Metadata: "
        f"dataset={metadata['dataset']}, model={metadata['model_variant']}, "
        f"layer={metadata['layer']}, k={metadata['channel']}, "
        f"D+1={metadata['J_aug_dim']}, plotted={metadata['plotted_dim']}x{metadata['plotted_dim']}"
    )


if __name__ == "__main__":
    main()

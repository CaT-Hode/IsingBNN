from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
from typing import Any

import torch

from main import build_model, resolve_model_variant
from models.bnn import BinaryConv2d, BinaryLinear


OUTPUT_DIR = Path("outputs/experiments/solver_state_memory_proxy")
LAYER_CSV = OUTPUT_DIR / "layer_storage_proxy.csv"
SUMMARY_CSV = OUTPUT_DIR / "dataset_summary.csv"
MICROBENCH_CSV = OUTPUT_DIR / "cuda_allocation_microbench.csv"
MANIFEST_JSON = OUTPUT_DIR / "manifest.json"

DEFAULT_DATASETS = ["mnist", "cifar10"]
DEFAULT_MODEL_VARIANTS = {
    "mnist": "mnist_tiny_cnn",
    "cifar10": "bresnet20",
}
DEFAULT_BITS = [32, 8, 6, 4]


def _bytes_to_mb(value: float) -> float:
    return float(value) / (1024.0**2)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _binary_layer_dims(dataset: str, model_variant: str) -> list[dict[str, Any]]:
    device = torch.device("cpu")
    resolved_variant = resolve_model_variant(dataset, model_variant)
    model = build_model(dataset, device, model_variant=resolved_variant)
    rows: list[dict[str, Any]] = []
    for name, module in model.named_modules():
        if isinstance(module, BinaryConv2d):
            kh, kw = module.kernel_size
            d = int((module.in_channels // module.groups) * kh * kw)
            k = int(module.out_channels)
            layer_type = "BinaryConv2d"
        elif isinstance(module, BinaryLinear):
            d = int(module.in_features)
            k = int(module.out_features)
            layer_type = "BinaryLinear"
        else:
            continue
        n_ext = d + 1
        rows.append(
            {
                "dataset": dataset,
                "model_variant": resolved_variant,
                "layer": name,
                "layer_type": layer_type,
                "D": d,
                "K": k,
                "N_ext": n_ext,
                "J_aug_elements": int(k * n_ext * n_ext),
                "S_ext_elements": int(k * n_ext),
            }
        )
    return rows


def _storage_rows_for_layer(
    layer: dict[str, Any],
    *,
    bitwidths: list[int],
    accumulator_bits: int,
    scale_bits_per_layer: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    j_aug_elements = int(layer["J_aug_elements"])
    s_ext_elements = int(layer["S_ext_elements"])

    fp32_jaug_bytes = j_aug_elements * 4
    fp32_s_bytes = s_ext_elements * 4
    fp32_force_bytes = s_ext_elements * 4
    fp32_solver_state_bytes = fp32_jaug_bytes + fp32_s_bytes + fp32_force_bytes

    for bitwidth in bitwidths:
        if bitwidth == 32:
            code_bytes = fp32_jaug_bytes
            state_bytes = fp32_s_bytes
            force_bytes = fp32_force_bytes
            metadata_bytes = 0
            storage_mode = "current_fp32_dense"
            packed = False
        else:
            code_bytes = _ceil_div(j_aug_elements * bitwidth, 8)
            state_bytes = _ceil_div(s_ext_elements, 8)
            force_bytes = _ceil_div(s_ext_elements * accumulator_bits, 8)
            metadata_bytes = _ceil_div(scale_bits_per_layer, 8)
            storage_mode = f"true_packed_int{bitwidth}"
            packed = bitwidth not in {8, 16, 32}

        solver_state_bytes = code_bytes + state_bytes + force_bytes + metadata_bytes
        rows.append(
            {
                **layer,
                "bitwidth": bitwidth,
                "storage_mode": storage_mode,
                "packed_subbyte": packed,
                "accumulator_bits": accumulator_bits if bitwidth != 32 else 32,
                "scale_bits_per_layer": scale_bits_per_layer if bitwidth != 32 else 0,
                "J_aug_code_bytes": code_bytes,
                "S_ext_state_bytes": state_bytes,
                "force_accumulator_bytes": force_bytes,
                "scale_metadata_bytes": metadata_bytes,
                "solver_state_bytes": solver_state_bytes,
                "fp32_J_aug_bytes_baseline": fp32_jaug_bytes,
                "fp32_solver_state_bytes_baseline": fp32_solver_state_bytes,
                "J_aug_code_MB": _bytes_to_mb(code_bytes),
                "solver_state_MB": _bytes_to_mb(solver_state_bytes),
                "fp32_J_aug_MB_baseline": _bytes_to_mb(fp32_jaug_bytes),
                "fp32_solver_state_MB_baseline": _bytes_to_mb(fp32_solver_state_bytes),
                "saving_vs_fp32_J_aug_pct": 100.0 * (1.0 - code_bytes / max(fp32_jaug_bytes, 1)),
                "saving_vs_fp32_solver_state_pct": 100.0
                * (1.0 - solver_state_bytes / max(fp32_solver_state_bytes, 1)),
            }
        )
    return rows


def build_storage_tables(
    *,
    datasets: list[str],
    model_variants: dict[str, str],
    bitwidths: list[int],
    accumulator_bits: int,
    scale_bits_per_layer: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    layer_rows: list[dict[str, Any]] = []
    for dataset in datasets:
        model_variant = model_variants.get(dataset, DEFAULT_MODEL_VARIANTS[dataset])
        for layer in _binary_layer_dims(dataset, model_variant):
            layer_rows.extend(
                _storage_rows_for_layer(
                    layer,
                    bitwidths=bitwidths,
                    accumulator_bits=accumulator_bits,
                    scale_bits_per_layer=scale_bits_per_layer,
                )
            )

    summary_rows: list[dict[str, Any]] = []
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in layer_rows:
        key = (str(row["dataset"]), str(row["model_variant"]), int(row["bitwidth"]))
        groups.setdefault(key, []).append(row)
    for (dataset, model_variant, bitwidth), rows in sorted(groups.items()):
        fp32_jaug = sum(float(row["fp32_J_aug_bytes_baseline"]) for row in rows)
        fp32_state = sum(float(row["fp32_solver_state_bytes_baseline"]) for row in rows)
        jaug_code = sum(float(row["J_aug_code_bytes"]) for row in rows)
        state = sum(float(row["solver_state_bytes"]) for row in rows)
        force = sum(float(row["force_accumulator_bytes"]) for row in rows)
        s_ext = sum(float(row["S_ext_state_bytes"]) for row in rows)
        metadata = sum(float(row["scale_metadata_bytes"]) for row in rows)
        summary_rows.append(
            {
                "dataset": dataset,
                "model_variant": model_variant,
                "bitwidth": bitwidth,
                "storage_mode": rows[0]["storage_mode"],
                "num_ising_layers": len(rows),
                "total_J_aug_elements": int(sum(int(row["J_aug_elements"]) for row in rows)),
                "J_aug_code_MB": _bytes_to_mb(jaug_code),
                "S_ext_state_MB": _bytes_to_mb(s_ext),
                "force_accumulator_MB": _bytes_to_mb(force),
                "scale_metadata_MB": _bytes_to_mb(metadata),
                "solver_state_MB": _bytes_to_mb(state),
                "fp32_J_aug_MB_baseline": _bytes_to_mb(fp32_jaug),
                "fp32_solver_state_MB_baseline": _bytes_to_mb(fp32_state),
                "saving_vs_fp32_J_aug_pct": 100.0 * (1.0 - jaug_code / max(fp32_jaug, 1.0)),
                "saving_vs_fp32_solver_state_pct": 100.0 * (1.0 - state / max(fp32_state, 1.0)),
                "note": (
                    "FP32 dense J_aug used by current PyTorch solver"
                    if bitwidth == 32
                    else "True low-precision resident solver-state proxy; current training dequantizes to FP32"
                ),
            }
        )
    return layer_rows, summary_rows


def _reset_cuda() -> torch.device | None:
    if not torch.cuda.is_available():
        return None
    gc.collect()
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    return device


def _alloc_bytes(num_bytes: int, *, device: torch.device) -> torch.Tensor:
    # A byte-addressed allocation keeps the microbenchmark about storage footprint,
    # not about PyTorch's current compute dtype choices.
    return torch.empty((int(num_bytes),), dtype=torch.uint8, device=device)


def cuda_allocation_microbench(summary_rows: list[dict[str, Any]], *, repeat: int = 1) -> list[dict[str, Any]]:
    device = _reset_cuda()
    if device is None:
        return []
    rows: list[dict[str, Any]] = []
    mb = 1024.0**2
    for row in summary_rows:
        for component, num_bytes in [
            ("J_aug_code_only", int(round(float(row["J_aug_code_MB"]) * mb))),
            ("solver_state_total", int(round(float(row["solver_state_MB"]) * mb))),
        ]:
            device = _reset_cuda()
            if device is None:
                break
            before_alloc = torch.cuda.memory_allocated(device)
            tensors = [_alloc_bytes(num_bytes, device=device) for _ in range(max(1, repeat))]
            torch.cuda.synchronize(device)
            peak_alloc = torch.cuda.max_memory_allocated(device)
            measured_delta = peak_alloc - before_alloc
            rows.append(
                {
                    "dataset": row["dataset"],
                    "model_variant": row["model_variant"],
                    "bitwidth": row["bitwidth"],
                    "storage_mode": row["storage_mode"],
                    "component": component,
                    "repeat": repeat,
                    "requested_bytes_per_repeat": num_bytes,
                    "requested_total_MB": _bytes_to_mb(num_bytes * max(1, repeat)),
                    "measured_cuda_allocated_delta_MB": _bytes_to_mb(measured_delta),
                    "cuda_device": torch.cuda.get_device_name(device),
                    "note": "Byte-addressed allocation microbenchmark; not an end-to-end training peak.",
                }
            )
            del tensors
            _reset_cuda()
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_model_variants(items: list[str] | None) -> dict[str, str]:
    mapping = dict(DEFAULT_MODEL_VARIANTS)
    if not items:
        return mapping
    for item in items:
        if ":" not in item:
            raise ValueError(f"Expected DATASET:MODEL_VARIANT, got {item!r}")
        dataset, variant = item.split(":", 1)
        mapping[dataset.lower()] = variant
    return mapping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate true low-precision Ising solver-state memory proxy tables."
    )
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS, choices=sorted(DEFAULT_MODEL_VARIANTS))
    parser.add_argument(
        "--model-variants",
        nargs="+",
        default=None,
        help="Optional DATASET:MODEL_VARIANT overrides, e.g. mnist:mnist_tiny_cnn cifar10:bresnet20.",
    )
    parser.add_argument("--bits", nargs="+", type=int, default=DEFAULT_BITS, help="Storage bit-widths to evaluate.")
    parser.add_argument("--accumulator-bits", type=int, default=16, help="Force accumulator width for INT storage proxy.")
    parser.add_argument(
        "--scale-bits-per-layer",
        type=int,
        default=32,
        help="Metadata bits for the shared scale in int_sym_augmented storage.",
    )
    parser.add_argument("--skip-cuda-microbench", action="store_true", help="Only write analytical proxy tables.")
    parser.add_argument("--microbench-repeat", type=int, default=1, help="Repeat byte allocation to amplify tiny cases.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bitwidths = sorted(set(args.bits), reverse=True)
    unsupported = [bit for bit in bitwidths if bit not in {32, 8, 6, 4}]
    if unsupported:
        raise ValueError(f"Unsupported bit-widths: {unsupported}; expected subset of {{32, 8, 6, 4}}")

    layer_rows, summary_rows = build_storage_tables(
        datasets=[item.lower() for item in args.datasets],
        model_variants=parse_model_variants(args.model_variants),
        bitwidths=bitwidths,
        accumulator_bits=int(args.accumulator_bits),
        scale_bits_per_layer=int(args.scale_bits_per_layer),
    )
    microbench_rows = [] if args.skip_cuda_microbench else cuda_allocation_microbench(
        summary_rows,
        repeat=int(args.microbench_repeat),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(layer_rows, LAYER_CSV)
    write_csv(summary_rows, SUMMARY_CSV)
    write_csv(microbench_rows, MICROBENCH_CSV)
    manifest = {
        "output_dir": str(OUTPUT_DIR),
        "layer_csv": str(LAYER_CSV),
        "summary_csv": str(SUMMARY_CSV),
        "microbench_csv": str(MICROBENCH_CSV),
        "datasets": args.datasets,
        "bits": bitwidths,
        "accumulator_bits": args.accumulator_bits,
        "scale_bits_per_layer": args.scale_bits_per_layer,
        "cuda_microbench": bool(microbench_rows),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "notes": [
            "Current training quantization is FP32-backed after dequantization.",
            "These tables quantify true low-precision resident Ising solver-state storage.",
            "Packed INT6/INT4 use ceil(bit_count / 8) byte-addressed storage.",
        ],
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"solver-state memory proxy written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

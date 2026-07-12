from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from main import build_model, resolve_model_variant
from models.bnn import BinaryConv2d, BinaryLinear


OUTPUT_DIR = Path("outputs/experiments/forward_backward_memory_proxy")
SUMMARY_CSV = OUTPUT_DIR / "dataset_summary.csv"
LAYER_CSV = OUTPUT_DIR / "layer_proxy.csv"
MANIFEST_CSV = OUTPUT_DIR / "manifest.csv"

DEFAULT_DATASETS = ["mnist", "cifar10"]
DEFAULT_BATCH_SIZES = [64, 128, 256, 512, 1024]
DEFAULT_MODEL_VARIANTS = {
    "mnist": "mnist_tiny_cnn",
    "cifar10": "bresnet20",
}
INPUT_SHAPES = {
    "mnist": (1, 28, 28),
    "cifar10": (3, 32, 32),
}

BYTES_FP32 = 4
ADAMW_TRAIN_STATE_COPIES = 4  # weight, grad, first moment, second moment


def _bytes_to_mb(value: float) -> float:
    return float(value) / (1024.0**2)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _tensor_numel(value: Any) -> int:
    if torch.is_tensor(value):
        return int(value.numel())
    if isinstance(value, (list, tuple)):
        return sum(_tensor_numel(item) for item in value)
    if isinstance(value, dict):
        return sum(_tensor_numel(item) for item in value.values())
    return 0


def _is_leaf(module: nn.Module) -> bool:
    return not any(True for _ in module.children())


def _binary_param_ids(model: nn.Module) -> set[int]:
    ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, (BinaryConv2d, BinaryLinear)):
            ids.update(id(param) for param in module.parameters(recurse=False))
    return ids


def _param_counts(model: nn.Module) -> dict[str, int]:
    binary_ids = _binary_param_ids(model)
    binary = 0
    nonbinary = 0
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if id(param) in binary_ids:
            binary += int(param.numel())
        else:
            nonbinary += int(param.numel())
    return {
        "binary_param_elements": binary,
        "nonbinary_param_elements": nonbinary,
        "total_param_elements": binary + nonbinary,
    }


def _binary_layer_payload(name: str, module: nn.Module, inputs: tuple[Any, ...], output: Any) -> dict[str, Any] | None:
    if not inputs or not torch.is_tensor(inputs[0]) or not torch.is_tensor(output):
        return None
    inp = inputs[0]
    out = output
    if isinstance(module, BinaryConv2d):
        kh, kw = module.kernel_size
        fan_in = int((module.in_channels // module.groups) * kh * kw)
        out_positions = int(out.shape[2] * out.shape[3])
        out_channels = int(module.out_channels)
        layer_type = "BinaryConv2d"
    elif isinstance(module, BinaryLinear):
        fan_in = int(module.in_features)
        out_positions = 1
        out_channels = int(module.out_features)
        layer_type = "BinaryLinear"
    else:
        return None
    batch = int(inp.shape[0])
    input_operand_elements = int(batch * out_positions * fan_in)
    grad_output_operand_elements = int(batch * out_positions * out_channels)
    update_operand_elements = input_operand_elements + grad_output_operand_elements
    weight_elements = int(sum(param.numel() for param in module.parameters(recurse=False)))
    j_aug_elements = int(out_channels * (fan_in + 1) * (fan_in + 1))
    return {
        "layer": name,
        "layer_type": layer_type,
        "batch_size": batch,
        "fan_in_D": fan_in,
        "out_channels_K": out_channels,
        "out_positions": out_positions,
        "binary_weight_elements": weight_elements,
        "classic_update_input_operand_elements": input_operand_elements,
        "classic_update_grad_output_operand_elements": grad_output_operand_elements,
        "classic_update_operand_elements": update_operand_elements,
        "classic_update_operand_MB": _bytes_to_mb(update_operand_elements * BYTES_FP32),
        "J_aug_elements": j_aug_elements,
        "J_aug_fp32_matrix_MB": _bytes_to_mb(j_aug_elements * 4),
        "J_aug_int8_matrix_MB": _bytes_to_mb(_ceil_div(j_aug_elements * 8, 8)),
    }


def probe_model(dataset: str, model_variant: str, batch_size: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dataset = dataset.lower()
    resolved_variant = resolve_model_variant(dataset, model_variant)
    model = build_model(dataset, torch.device("cpu"), model_variant=resolved_variant)
    model.train()

    activation_elements = 0
    layer_rows: list[dict[str, Any]] = []
    handles = []

    def hook(name: str, module: nn.Module):
        def _inner(mod: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            nonlocal activation_elements
            activation_elements += _tensor_numel(output)
            payload = _binary_layer_payload(name, mod, inputs, output)
            if payload is not None:
                layer_rows.append(payload)

        return _inner

    for name, module in model.named_modules():
        if _is_leaf(module):
            handles.append(module.register_forward_hook(hook(name, module)))

    input_shape = INPUT_SHAPES[dataset]
    dummy = torch.zeros((int(batch_size), *input_shape), dtype=torch.float32)
    with torch.no_grad():
        _ = model(dummy)
    for handle in handles:
        handle.remove()

    counts = _param_counts(model)
    binary_param_elements = counts["binary_param_elements"]
    nonbinary_param_elements = counts["nonbinary_param_elements"]
    total_param_elements = counts["total_param_elements"]
    classic_update_operand_elements = sum(int(row["classic_update_operand_elements"]) for row in layer_rows)
    j_aug_elements = sum(int(row["J_aug_elements"]) for row in layer_rows)

    shared_activation_bytes = activation_elements * BYTES_FP32
    classic_param_state_bytes = total_param_elements * BYTES_FP32 * ADAMW_TRAIN_STATE_COPIES
    classic_binary_param_state_bytes = binary_param_elements * BYTES_FP32 * ADAMW_TRAIN_STATE_COPIES
    classic_nonbinary_param_state_bytes = nonbinary_param_elements * BYTES_FP32 * ADAMW_TRAIN_STATE_COPIES
    classic_update_operand_bytes = classic_update_operand_elements * BYTES_FP32

    ising_nonbinary_param_state_bytes = classic_nonbinary_param_state_bytes
    ising_packed_binary_weight_bytes = _ceil_div(binary_param_elements, 8)
    j_aug_fp32_matrix_bytes = j_aug_elements * 4
    j_aug_int8_matrix_bytes = _ceil_div(j_aug_elements * 8, 8)

    classic_total = shared_activation_bytes + classic_param_state_bytes + classic_update_operand_bytes
    ising_total = shared_activation_bytes + ising_nonbinary_param_state_bytes + ising_packed_binary_weight_bytes
    ising_fp32_jh_total = ising_total + j_aug_fp32_matrix_bytes
    ising_int8_jh_total = ising_total + j_aug_int8_matrix_bytes
    saved = classic_total - ising_total
    saved_fp32_jh = classic_total - ising_fp32_jh_total
    saved_int8_jh = classic_total - ising_int8_jh_total

    summary = {
        "dataset": dataset,
        "dataset_label": dataset.upper(),
        "model_variant": resolved_variant,
        "batch_size": int(batch_size),
        "num_binary_layers": len(layer_rows),
        "activation_elements_proxy": activation_elements,
        "binary_param_elements": binary_param_elements,
        "nonbinary_param_elements": nonbinary_param_elements,
        "total_param_elements": total_param_elements,
        "classic_update_operand_elements": classic_update_operand_elements,
        "J_aug_elements": j_aug_elements,
        "shared_activation_proxy_MB": _bytes_to_mb(shared_activation_bytes),
        "classic_fp32_param_train_state_MB": _bytes_to_mb(classic_param_state_bytes),
        "classic_binary_fp32_param_train_state_MB": _bytes_to_mb(classic_binary_param_state_bytes),
        "classic_nonbinary_fp32_param_train_state_MB": _bytes_to_mb(classic_nonbinary_param_state_bytes),
        "classic_binary_update_operand_proxy_MB": _bytes_to_mb(classic_update_operand_bytes),
        "classic_forward_backward_workset_MB": _bytes_to_mb(classic_total),
        "ising_nonbinary_fp32_train_state_MB": _bytes_to_mb(ising_nonbinary_param_state_bytes),
        "ising_packed_binary_weight_code_MB": _bytes_to_mb(ising_packed_binary_weight_bytes),
        "J_aug_fp32_matrix_MB": _bytes_to_mb(j_aug_fp32_matrix_bytes),
        "J_aug_int8_matrix_MB": _bytes_to_mb(j_aug_int8_matrix_bytes),
        "ising_forward_backward_workset_MB": _bytes_to_mb(ising_total),
        "ising_fp32_JH_forward_backward_workset_MB": _bytes_to_mb(ising_fp32_jh_total),
        "ising_int8_JH_forward_backward_workset_MB": _bytes_to_mb(ising_int8_jh_total),
        "saved_forward_backward_MB": _bytes_to_mb(saved),
        "saved_vs_classic_with_fp32_JH_MB": _bytes_to_mb(saved_fp32_jh),
        "saved_vs_classic_with_int8_JH_MB": _bytes_to_mb(saved_int8_jh),
        "saving_vs_classic_pct": 100.0 * saved / classic_total if classic_total > 0 else 0.0,
        "saving_vs_classic_with_fp32_JH_pct": 100.0 * saved_fp32_jh / classic_total if classic_total > 0 else 0.0,
        "saving_vs_classic_with_int8_JH_pct": 100.0 * saved_int8_jh / classic_total if classic_total > 0 else 0.0,
        "method_note": (
            "Shape-probed front/backward GPU workset proxy. Classic includes FP32 binary weight train state "
            "and batch-scaled binary dW operand proxy; Ising PE-offload excludes p-bit solver runtime and "
            "keeps only packed 1-bit binary weight codes plus non-binary FP32 train state on GPU. J_aug "
            "stores fused J/H matrices as forward-only buffers and does not carry gradient or optimizer state."
        ),
    }
    layer_rows = [
        {
            "dataset": dataset,
            "dataset_label": dataset.upper(),
            "model_variant": resolved_variant,
            **row,
        }
        for row in layer_rows
    ]
    return summary, layer_rows


def build_tables(
    *,
    datasets: list[str],
    model_variants: dict[str, str],
    batch_sizes: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    layers: list[dict[str, Any]] = []
    for dataset in datasets:
        variant = model_variants.get(dataset, DEFAULT_MODEL_VARIANTS[dataset])
        for batch_size in batch_sizes:
            summary, layer_rows = probe_model(dataset, variant, batch_size)
            summaries.append(summary)
            layers.extend(layer_rows)
    return summaries, layers


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_model_variant(values: list[str] | None) -> dict[str, str]:
    mapping = dict(DEFAULT_MODEL_VARIANTS)
    if not values:
        return mapping
    for item in values:
        if ":" not in item:
            raise ValueError(f"Expected DATASET:VARIANT for --model-variant, got {item!r}")
        dataset, variant = item.split(":", 1)
        mapping[dataset.lower()] = variant
    return mapping


def main() -> None:
    global OUTPUT_DIR, SUMMARY_CSV, LAYER_CSV, MANIFEST_CSV

    parser = argparse.ArgumentParser(description="Build theoretical forward/backward GPU workset proxy tables.")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS, choices=sorted(DEFAULT_DATASETS))
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=DEFAULT_BATCH_SIZES)
    parser.add_argument("--model-variant", action="append", default=None, help="Override as DATASET:VARIANT.")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    OUTPUT_DIR = args.out_dir
    SUMMARY_CSV = OUTPUT_DIR / "dataset_summary.csv"
    LAYER_CSV = OUTPUT_DIR / "layer_proxy.csv"
    MANIFEST_CSV = OUTPUT_DIR / "manifest.csv"

    model_variants = parse_model_variant(args.model_variant)
    summaries, layers = build_tables(
        datasets=[dataset.lower() for dataset in args.datasets],
        model_variants=model_variants,
        batch_sizes=[int(item) for item in args.batch_sizes],
    )
    write_csv(summaries, SUMMARY_CSV)
    write_csv(layers, LAYER_CSV)
    write_csv(
        [
            {
                "summary_csv": str(SUMMARY_CSV),
                "layer_csv": str(LAYER_CSV),
                "datasets": ",".join(args.datasets),
                "batch_sizes": ",".join(str(item) for item in args.batch_sizes),
                "formula": (
                    "classic = shared activations + FP32 train state + binary dW operand proxy; "
                    "ising = shared activations + non-binary FP32 train state + packed 1-bit binary W code; "
                    "p-bit solver runtime memory is excluded."
                ),
            }
        ],
        MANIFEST_CSV,
    )
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {LAYER_CSV}")


if __name__ == "__main__":
    main()

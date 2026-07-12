from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path("outputs/torchinductor_cache").resolve()))
os.environ.setdefault("TRITON_CACHE_DIR", str(Path("outputs/triton_cache").resolve()))

import torch

from training import TrainConfig, run_training


OUTPUT_DIR = Path("outputs/experiments/memory_sweep_mnist_legacy")
REPORT_CSV = OUTPUT_DIR / "all_results.csv"
SEED = 2026
DEFAULT_BATCH_SIZES = [64, 128, 256, 512, 1024]


def _safe(value: Any) -> str:
    return str(value).replace(".", "p").replace("-", "m").replace(" ", "")


def _history_path(name: str) -> Path:
    return OUTPUT_DIR / "histories" / f"{name}.json"


def _checkpoint_path(name: str) -> Path:
    return OUTPUT_DIR / "checkpoints" / f"{name}.pt"


def _status_path(name: str) -> Path:
    return OUTPUT_DIR / "status" / f"{name}.json"


def _read_history(path: Path) -> list[dict[str, Any]] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, list) else None


def _history_valid(history: list[dict[str, Any]] | None, epochs: int) -> bool:
    return (
        isinstance(history, list)
        and len(history) >= epochs
        and all(entry.get("compile_active") is True for entry in history)
        and all("peak_memory_allocated_mb" in entry for entry in history)
    )


def _steady_peak(history: list[dict[str, Any]], field: str, warmup_epochs: int = 1) -> float:
    values = []
    for entry in history:
        epoch = float(entry.get("epoch", 0) or 0)
        if epoch <= warmup_epochs:
            continue
        value = entry.get(field)
        if value is not None:
            values.append(float(value))
    if not values:
        values = [float(entry[field]) for entry in history if entry.get(field) is not None]
    return max(values) if values else 0.0


def build_candidates(
    *,
    batch_sizes: list[int],
    epochs: int,
    include_frozen_scale: bool,
) -> list[dict[str, Any]]:
    variants = [
        {
            "tag": "classic",
            "mode": "classic",
            "quant_method": "classic_fp32",
            "bits": None,
            "target": "reference",
            "compute_profile_scale_mode": "actual",
        },
        {
            "tag": "ising_fp32",
            "mode": "ising",
            "quant_method": "none",
            "bits": 32,
            "target": "both",
            "compute_profile_scale_mode": "actual",
        },
        {
            "tag": "ising_int8",
            "mode": "ising",
            "quant_method": "int_sym_augmented",
            "bits": 8,
            "target": "both",
            "compute_profile_scale_mode": "actual",
        },
        {
            "tag": "ising_int6",
            "mode": "ising",
            "quant_method": "int_sym_augmented",
            "bits": 6,
            "target": "both",
            "compute_profile_scale_mode": "actual",
        },
        {
            "tag": "ising_int4",
            "mode": "ising",
            "quant_method": "int_sym_augmented",
            "bits": 4,
            "target": "both",
            "compute_profile_scale_mode": "actual",
        },
    ]
    if include_frozen_scale:
        variants.append(
            {
                "tag": "ising_int8_frozen_scale",
                "mode": "ising",
                "quant_method": "int_sym_augmented",
                "bits": 8,
                "target": "both",
                "compute_profile_scale_mode": "frozen_scale_control",
            }
        )
    candidates: list[dict[str, Any]] = []
    for bs in batch_sizes:
        for variant in variants:
            name = f"mnist_memory_{variant['tag']}_bs{bs}_e{epochs}_seed{SEED}"
            candidate = {
                "name": name,
                "batch_size": bs,
                "epochs": epochs,
                "seed": SEED,
                "dataset": "mnist",
                "model_variant": "mnist_tiny_cnn",
                "lr": 0.006,
                "num_workers": 0,
                "drop_last_train": True,
                "ema_decay": None,
                "compile_model": True,
                "mode": variant["mode"],
                "quant_method": variant["quant_method"],
                "bits": variant["bits"],
                "target": variant["target"],
                "compute_profile_scale_mode": variant["compute_profile_scale_mode"],
            }
            if variant["mode"] == "ising":
                candidate.update(
                    {
                        "ising_sweeps": 4,
                        "ising_beta_init": 0.1,
                        "ising_beta_final": 10.0,
                        "ising_beta_sweep_schedule": "cosine",
                        "ising_beta_init_schedule": "cosine_epoch",
                        "ising_beta_init_end": 0.3,
                        "ising_update_prob": 0.3,
                        "ising_update_mode": "probabilistic",
                        "ising_eta": 0.4,
                        "ising_eta_schedule": "lr_ratio",
                        "ising_target_domain": "binary_unscaled",
                        "ising_force_scale_mode": "theoretical_bound",
                    }
                )
            candidates.append(candidate)
    return candidates


def summarize(candidate: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
    last = history[-1] if history else {}
    test_accs = [float(entry.get("test_acc", 0.0) or 0.0) for entry in history]
    train_losses = [float(entry.get("train_loss", 0.0) or 0.0) for entry in history]
    return {
        "name": candidate["name"],
        "batch_size": candidate["batch_size"],
        "mode": candidate["mode"],
        "quant_method": candidate["quant_method"],
        "bits": candidate["bits"],
        "target": candidate["target"],
        "epochs": candidate["epochs"],
        "seed": candidate["seed"],
        "compile_active": last.get("compile_active"),
        "compute_profile_scale_mode": candidate["compute_profile_scale_mode"],
        "peak_memory_allocated_mb": _steady_peak(history, "peak_memory_allocated_mb"),
        "peak_memory_reserved_mb": _steady_peak(history, "peak_memory_reserved_mb"),
        "final_test_acc_short": float(last.get("test_acc", 0.0) or 0.0),
        "best_test_acc_short": max(test_accs) if test_accs else 0.0,
        "train_loss_short": float(last.get("train_loss", 0.0) or 0.0),
        "min_train_loss_short": min(train_losses) if train_losses else 0.0,
        "epoch_duration_last_sec": float(last.get("epoch_duration_sec", 0.0) or 0.0),
        "ising_step_total_last_sec": float(last.get("ising_step_total_sec", 0.0) or 0.0),
        "history_path": str(_history_path(candidate["name"])),
        "warmup_epochs_excluded_from_peak": 1,
    }


def _cleanup_checkpoints(name: str) -> None:
    checkpoint_dir = OUTPUT_DIR / "checkpoints"
    if not checkpoint_dir.exists():
        return
    root = OUTPUT_DIR.resolve()
    for path in checkpoint_dir.glob(f"{name}*.pt"):
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise RuntimeError(f"Refusing to delete checkpoint outside output dir: {resolved}")
        resolved.unlink(missing_ok=True)


def run_sweep(
    *,
    batch_sizes: list[int],
    epochs: int,
    reuse: bool,
    dry_run: bool,
    max_runs: int | None,
    keep_checkpoints: bool,
    include_frozen_scale: bool,
) -> list[dict[str, Any]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "histories").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "checkpoints").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "status").mkdir(parents=True, exist_ok=True)
    candidates = build_candidates(batch_sizes=batch_sizes, epochs=epochs, include_frozen_scale=include_frozen_scale)
    if dry_run:
        print(f"Dry run: {len(candidates)} candidates")
        for index, candidate in enumerate(candidates, start=1):
            print(
                f"[{index:02d}/{len(candidates):02d}] bs={candidate['batch_size']} mode={candidate['mode']} "
                f"quant={candidate['quant_method']} bits={candidate['bits']} name={candidate['name']}"
            )
        return []

    rows: list[dict[str, Any]] = []
    completed = 0
    for index, candidate in enumerate(candidates, start=1):
        history_path = _history_path(candidate["name"])
        history = _read_history(history_path)
        if reuse and _history_valid(history, epochs):
            print(f"[{index}/{len(candidates)}] reuse {candidate['name']}")
            rows.append(summarize(candidate, history or []))
            continue
        if max_runs is not None and completed >= max_runs:
            print(f"max_runs={max_runs} reached; stopping before {candidate['name']}")
            break
        print(f"[{index}/{len(candidates)}] run {candidate['name']}")
        config_kwargs = {
            "experiment_name": candidate["name"],
            "mode": candidate["mode"],
            "dataset": candidate["dataset"],
            "model_variant": candidate["model_variant"],
            "epochs": candidate["epochs"],
            "batch_size": candidate["batch_size"],
            "lr": candidate["lr"],
            "num_workers": candidate["num_workers"],
            "drop_last_train": candidate["drop_last_train"],
            "seed": candidate["seed"],
            "history_path": str(history_path),
            "checkpoint_path": str(_checkpoint_path(candidate["name"])),
            "status_path": str(_status_path(candidate["name"])),
            "ema_decay": candidate["ema_decay"],
            "compile_model": candidate["compile_model"],
            "compute_profile": False,
            "compute_profile_scale_mode": candidate["compute_profile_scale_mode"],
        }
        if candidate["mode"] == "ising":
            config_kwargs.update(
                {
                    "ising_sweeps": candidate["ising_sweeps"],
                    "ising_beta_init": candidate["ising_beta_init"],
                    "ising_beta_final": candidate["ising_beta_final"],
                    "ising_beta_sweep_schedule": candidate["ising_beta_sweep_schedule"],
                    "ising_beta_init_schedule": candidate["ising_beta_init_schedule"],
                    "ising_beta_init_end": candidate["ising_beta_init_end"],
                    "ising_update_prob": candidate["ising_update_prob"],
                    "ising_update_mode": candidate["ising_update_mode"],
                    "ising_eta": candidate["ising_eta"],
                    "ising_eta_schedule": candidate["ising_eta_schedule"],
                    "ising_target_domain": candidate["ising_target_domain"],
                    "ising_force_scale_mode": candidate["ising_force_scale_mode"],
                    "ising_coupling_quant_method": candidate["quant_method"],
                    "ising_coupling_quant_bits": 8 if candidate["bits"] is None else int(candidate["bits"]),
                    "ising_coupling_quant_target": candidate["target"],
                }
            )
        run_training(TrainConfig(**config_kwargs))
        history = _read_history(history_path) or []
        rows.append(summarize(candidate, history))
        completed += 1
        if not keep_checkpoints:
            _cleanup_checkpoints(candidate["name"])
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if rows:
        write_results(rows)
    return rows


def write_results(rows: list[dict[str, Any]]) -> None:
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "name",
        "batch_size",
        "mode",
        "quant_method",
        "bits",
        "target",
        "epochs",
        "seed",
        "compile_active",
        "compute_profile_scale_mode",
        "peak_memory_allocated_mb",
        "peak_memory_reserved_mb",
        "final_test_acc_short",
        "best_test_acc_short",
        "train_loss_short",
        "min_train_loss_short",
        "epoch_duration_last_sec",
        "ising_step_total_last_sec",
        "history_path",
        "warmup_epochs_excluded_from_peak",
    ]
    with REPORT_CSV.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"memory sweep results written to {REPORT_CSV}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Short MNIST memory sweep for IEDM Fig.5.")
    parser.add_argument("--epochs", type=int, default=3, help="Short run length; epoch 1 is treated as warm-up for peak memory.")
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=DEFAULT_BATCH_SIZES,
        help="Batch sizes to sweep.",
    )
    parser.add_argument("--reuse", action="store_true", help="Reuse valid histories if present.")
    parser.add_argument("--dry-run", action="store_true", help="Print candidates without running training.")
    parser.add_argument("--max-runs", type=int, default=None, help="Optional cap for incremental execution.")
    parser.add_argument("--keep-checkpoints", action="store_true", help="Do not delete generated checkpoints.")
    parser.add_argument(
        "--include-frozen-scale",
        action="store_true",
        help="Also run frozen_scale_control as a memory upper-bound/supplemental row.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_sweep(
        batch_sizes=args.batch_sizes,
        epochs=args.epochs,
        reuse=args.reuse,
        dry_run=args.dry_run,
        max_runs=args.max_runs,
        keep_checkpoints=args.keep_checkpoints,
        include_frozen_scale=args.include_frozen_scale,
    )


if __name__ == "__main__":
    main()

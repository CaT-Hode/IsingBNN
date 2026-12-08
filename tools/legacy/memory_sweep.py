from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path("outputs/torchinductor_cache").resolve()))
os.environ.setdefault("TRITON_CACHE_DIR", str(Path("outputs/triton_cache").resolve()))

import torch

from training import TrainConfig, run_training


OUTPUT_DIR = Path("outputs/experiments/memory_sweep")
REPORT_CSV = OUTPUT_DIR / "all_results.csv"

DATASET_DEFAULTS: dict[str, dict[str, Any]] = {
    # Matches the IEDM algorithm figure protocol: short run, first epoch as warm-up.
    "mnist": {
        "model_variant": "mnist_tiny_cnn",
        "lr": 0.006,
        "batch_sizes": [64, 128, 256],
        "ising_sweeps": 4,
        "ising_beta_init": 0.1,
        "ising_beta_final": 10.0,
        "ising_beta_sweep_schedule": "cosine",
        "ising_beta_init_schedule": "cosine_epoch",
        "ising_beta_init_end": 0.3,
        "ising_update_prob": 0.3,
        "ising_update_mode": "probabilistic",
        "ising_eta": 0.4,
        "ising_gamma": None,
        "ising_eta_schedule": "lr_ratio",
        "ising_force_scale_mode": "theoretical_bound",
    },
    # Uses the CIFAR sweep protocol family already present in the project.
    "cifar10": {
        "model_variant": "bresnet20",
        "lr": 0.01,
        "batch_sizes": [64, 128, 256],
        "ising_sweeps": 5,
        "ising_beta_init": 0.01,
        "ising_beta_final": 1.0,
        "ising_beta_sweep_schedule": "cosine",
        "ising_beta_init_schedule": "constant",
        "ising_beta_init_end": None,
        "ising_update_prob": 0.25,
        "ising_update_mode": "probabilistic",
        "ising_eta": 0.4,
        "ising_gamma": 0.01,
        "ising_eta_schedule": "lr_ratio",
        "ising_force_scale_mode": "theoretical_bound",
    },
}

VARIANT_DEFAULTS: dict[str, dict[str, Any]] = {
    "classic": {
        "mode": "classic",
        "quant_method": "classic_fp32",
        "bits": None,
        "target": "reference",
        "compute_profile_scale_mode": "actual",
    },
    "ising_fp32": {
        "mode": "ising",
        "quant_method": "none",
        "bits": 32,
        "target": "both",
        "compute_profile_scale_mode": "actual",
    },
    "ising_int8": {
        "mode": "ising",
        "quant_method": "int_sym_augmented",
        "bits": 8,
        "target": "both",
        "compute_profile_scale_mode": "actual",
    },
    "ising_int6": {
        "mode": "ising",
        "quant_method": "int_sym_augmented",
        "bits": 6,
        "target": "both",
        "compute_profile_scale_mode": "actual",
    },
    "ising_int4": {
        "mode": "ising",
        "quant_method": "int_sym_augmented",
        "bits": 4,
        "target": "both",
        "compute_profile_scale_mode": "actual",
    },
    "ising_int8_frozen_scale": {
        "mode": "ising",
        "quant_method": "int_sym_augmented",
        "bits": 8,
        "target": "both",
        "compute_profile_scale_mode": "frozen_scale_control",
    },
}


def set_output_dir(path: Path) -> None:
    """Update module-level output paths.

    The original sweep wrote to a fixed directory.  For memory experiments this
    is brittle because retests can silently mix with old histories.  Keeping the
    globals preserves the existing helper functions while making clean reruns
    explicit from the CLI.
    """

    global OUTPUT_DIR, REPORT_CSV
    OUTPUT_DIR = path
    REPORT_CSV = OUTPUT_DIR / "all_results.csv"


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


def _current_cuda_peak_mb() -> tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    mb = 1024**2
    device = torch.device("cuda")
    return (
        round(torch.cuda.max_memory_allocated(device) / mb, 2),
        round(torch.cuda.max_memory_reserved(device) / mb, 2),
    )


def parse_dataset_batch_sizes(values: list[str] | None) -> dict[str, list[int]]:
    if not values:
        return {}
    mapping: dict[str, list[int]] = {}
    for item in values:
        if ":" not in item:
            raise ValueError(f"Expected DATASET:BS,BS for --dataset-batch-sizes, got {item!r}")
        dataset, raw_sizes = item.split(":", 1)
        dataset = dataset.lower()
        sizes = [int(part) for part in raw_sizes.split(",") if part.strip()]
        if not sizes:
            raise ValueError(f"No batch sizes provided for {dataset!r}")
        mapping[dataset] = sizes
    return mapping


def build_candidates(
    *,
    datasets: list[str],
    variants: list[str],
    default_batch_sizes: list[int] | None,
    dataset_batch_sizes: dict[str, list[int]],
    epochs: int,
    seed: int,
    compile_model: bool,
    compute_profile: bool,
    max_train_batches_per_epoch: int | None,
    max_test_batches: int | None,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for dataset in datasets:
        dataset = dataset.lower()
        if dataset not in DATASET_DEFAULTS:
            raise ValueError(f"Unsupported dataset {dataset!r}; choose from {sorted(DATASET_DEFAULTS)}")
        dataset_defaults = DATASET_DEFAULTS[dataset]
        batch_sizes = dataset_batch_sizes.get(dataset) or default_batch_sizes or dataset_defaults["batch_sizes"]
        for batch_size in batch_sizes:
            for variant_name in variants:
                if variant_name not in VARIANT_DEFAULTS:
                    raise ValueError(f"Unsupported variant {variant_name!r}; choose from {sorted(VARIANT_DEFAULTS)}")
                variant = VARIANT_DEFAULTS[variant_name]
                bits_label = "fp32" if variant["bits"] is None else f"b{variant['bits']}"
                name = (
                    "memory_"
                    f"{dataset}_{dataset_defaults['model_variant']}_"
                    f"{variant_name}_{bits_label}_bs{batch_size}_e{epochs}_seed{seed}"
                )
                candidate = {
                    "name": name,
                    "dataset": dataset,
                    "model_variant": dataset_defaults["model_variant"],
                    "batch_size": int(batch_size),
                    "epochs": int(epochs),
                    "seed": int(seed),
                    "compile_model": bool(compile_model),
                    "compute_profile": bool(compute_profile),
                    "max_train_batches_per_epoch": max_train_batches_per_epoch,
                    "max_test_batches": max_test_batches,
                    "lr": dataset_defaults["lr"],
                    "num_workers": 0,
                    "drop_last_train": True,
                    "ema_decay": None,
                    "mode": variant["mode"],
                    "variant": variant_name,
                    "quant_method": variant["quant_method"],
                    "bits": variant["bits"],
                    "target": variant["target"],
                    "compute_profile_scale_mode": variant["compute_profile_scale_mode"],
                    **{key: value for key, value in dataset_defaults.items() if key.startswith("ising_")},
                }
                candidates.append(candidate)
    return candidates


def summarize(candidate: dict[str, Any], history: list[dict[str, Any]], *, status: str, error: str = "") -> dict[str, Any]:
    last = history[-1] if history else {}
    test_accs = [float(entry.get("test_acc", 0.0) or 0.0) for entry in history]
    train_losses = [float(entry.get("train_loss", 0.0) or 0.0) for entry in history]
    peak_allocated = _steady_peak(history, "peak_memory_allocated_mb") if history else 0.0
    peak_reserved = _steady_peak(history, "peak_memory_reserved_mb") if history else 0.0
    if status != "ok" and torch.cuda.is_available():
        runtime_allocated, runtime_reserved = _current_cuda_peak_mb()
        peak_allocated = max(peak_allocated, runtime_allocated)
        peak_reserved = max(peak_reserved, runtime_reserved)
    return {
        "status": status,
        "error": error[:1000],
        "name": candidate["name"],
        "dataset": candidate["dataset"],
        "model_variant": candidate["model_variant"],
        "batch_size": candidate["batch_size"],
        "mode": candidate["mode"],
        "variant": candidate["variant"],
        "quant_method": candidate["quant_method"],
        "bits": candidate["bits"],
        "target": candidate["target"],
        "epochs": candidate["epochs"],
        "seed": candidate["seed"],
        "compile_requested": candidate["compile_model"],
        "compile_active": last.get("compile_active"),
        "compute_profile": candidate["compute_profile"],
        "compute_profile_scale_mode": candidate["compute_profile_scale_mode"],
        "peak_memory_allocated_mb": peak_allocated,
        "peak_memory_reserved_mb": peak_reserved,
        "final_test_acc_short": float(last.get("test_acc", 0.0) or 0.0),
        "best_test_acc_short": max(test_accs) if test_accs else 0.0,
        "train_loss_short": float(last.get("train_loss", 0.0) or 0.0),
        "min_train_loss_short": min(train_losses) if train_losses else 0.0,
        "epoch_duration_last_sec": float(last.get("epoch_duration_sec", 0.0) or 0.0),
        "ising_step_total_last_sec": float(last.get("ising_step_total_sec", 0.0) or 0.0),
        "ising_sweeps": candidate.get("ising_sweeps") if candidate["mode"] == "ising" else None,
        "ising_beta_init": candidate.get("ising_beta_init") if candidate["mode"] == "ising" else None,
        "ising_beta_final": candidate.get("ising_beta_final") if candidate["mode"] == "ising" else None,
        "ising_update_prob": candidate.get("ising_update_prob") if candidate["mode"] == "ising" else None,
        "ising_eta": candidate.get("ising_eta") if candidate["mode"] == "ising" else None,
        "history_path": str(_history_path(candidate["name"])),
        "warmup_epochs_excluded_from_peak": 1,
        "max_train_batches_per_epoch": candidate.get("max_train_batches_per_epoch"),
        "max_test_batches": candidate.get("max_test_batches"),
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


def _reset_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(torch.device("cuda"))


def run_one(candidate: dict[str, Any], *, keep_checkpoints: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    history_path = _history_path(candidate["name"])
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
        "compute_profile": candidate["compute_profile"],
        "compute_profile_scale_mode": candidate["compute_profile_scale_mode"],
        "max_train_batches_per_epoch": candidate.get("max_train_batches_per_epoch"),
        "max_test_batches": candidate.get("max_test_batches"),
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
                "ising_gamma": candidate["ising_gamma"],
                "ising_eta_schedule": candidate["ising_eta_schedule"],
                "ising_target_domain": "binary_unscaled",
                "ising_force_scale_mode": candidate["ising_force_scale_mode"],
                "ising_coupling_quant_method": candidate["quant_method"],
                "ising_coupling_quant_bits": 8 if candidate["bits"] in {None, 32} else int(candidate["bits"]),
                "ising_coupling_quant_target": candidate["target"],
            }
        )

    _reset_cuda()
    run_training(TrainConfig(**config_kwargs))
    history = _read_history(history_path) or []
    row = summarize(candidate, history, status="ok")
    if not keep_checkpoints:
        _cleanup_checkpoints(candidate["name"])
    _reset_cuda()
    return row, history


def write_results(rows: list[dict[str, Any]]) -> None:
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "status",
        "error",
        "name",
        "dataset",
        "model_variant",
        "batch_size",
        "mode",
        "variant",
        "quant_method",
        "bits",
        "target",
        "epochs",
        "seed",
        "compile_requested",
        "compile_active",
        "compute_profile",
        "compute_profile_scale_mode",
        "peak_memory_allocated_mb",
        "peak_memory_reserved_mb",
        "final_test_acc_short",
        "best_test_acc_short",
        "train_loss_short",
        "min_train_loss_short",
        "epoch_duration_last_sec",
        "ising_step_total_last_sec",
        "ising_sweeps",
        "ising_beta_init",
        "ising_beta_final",
        "ising_update_prob",
        "ising_eta",
        "history_path",
        "warmup_epochs_excluded_from_peak",
        "max_train_batches_per_epoch",
        "max_test_batches",
    ]
    with REPORT_CSV.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"memory sweep results written to {REPORT_CSV}")


def _row_from_child_csv(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return rows[0] if rows else None


def run_sweep_isolated(
    *,
    datasets: list[str],
    variants: list[str],
    default_batch_sizes: list[int] | None,
    dataset_batch_sizes: dict[str, list[int]],
    epochs: int,
    seed: int,
    compile_model: bool,
    compute_profile: bool,
    max_train_batches_per_epoch: int | None,
    max_test_batches: int | None,
    reuse: bool,
    dry_run: bool,
    max_runs: int | None,
    keep_checkpoints: bool,
    continue_on_error: bool,
) -> list[dict[str, Any]]:
    """Run each candidate in a fresh Python process.

    This avoids cross-run CUDA/torch.compile state when the goal is a clean
    measured peak-memory control curve.  The parent process writes one aggregate
    CSV under OUTPUT_DIR, while each child stores its history under an isolated
    subdirectory.
    """

    candidates = build_candidates(
        datasets=datasets,
        variants=variants,
        default_batch_sizes=default_batch_sizes,
        dataset_batch_sizes=dataset_batch_sizes,
        epochs=epochs,
        seed=seed,
        compile_model=compile_model,
        compute_profile=compute_profile,
        max_train_batches_per_epoch=max_train_batches_per_epoch,
        max_test_batches=max_test_batches,
    )
    if dry_run:
        print(f"Dry isolated run: {len(candidates)} candidates")
        for index, candidate in enumerate(candidates, start=1):
            print(
                f"[{index:02d}/{len(candidates):02d}] "
                f"{candidate['dataset']} {candidate['model_variant']} bs={candidate['batch_size']} "
                f"variant={candidate['variant']} quant={candidate['quant_method']} bits={candidate['bits']} "
                f"compile={candidate['compile_model']} name={candidate['name']}"
            )
        return []

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    child_root = OUTPUT_DIR / "isolated_runs"
    child_root.mkdir(parents=True, exist_ok=True)
    log_root = OUTPUT_DIR / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()

    rows: list[dict[str, Any]] = []
    completed_runs = 0
    for index, candidate in enumerate(candidates, start=1):
        if max_runs is not None and completed_runs >= max_runs:
            print(f"max_runs={max_runs} reached; stopping before {candidate['name']}")
            break
        child_dir = child_root / candidate["name"]
        child_csv = child_dir / "all_results.csv"
        if reuse:
            cached = _row_from_child_csv(child_csv)
            if cached is not None and str(cached.get("status", "")).lower() == "ok":
                print(f"[{index}/{len(candidates)}] reuse isolated {candidate['name']}")
                rows.append(cached)
                continue

        cmd = [
            sys.executable,
            str(script),
            "--datasets",
            candidate["dataset"],
            "--variants",
            candidate["variant"],
            "--batch-sizes",
            str(candidate["batch_size"]),
            "--epochs",
            str(epochs),
            "--seed",
            str(seed),
            "--out-dir",
            str(child_dir),
            "--max-runs",
            "1",
        ]
        if not compile_model:
            cmd.append("--no-compile")
        if compute_profile:
            cmd.append("--compute-profile")
        if max_train_batches_per_epoch is not None:
            cmd.extend(["--max-train-batches-per-epoch", str(max_train_batches_per_epoch)])
        if max_test_batches is not None:
            cmd.extend(["--max-test-batches", str(max_test_batches)])
        if keep_checkpoints:
            cmd.append("--keep-checkpoints")
        if not continue_on_error:
            cmd.append("--stop-on-error")

        print(f"[{index}/{len(candidates)}] isolated run {candidate['name']}")
        log_path = log_root / f"{candidate['name']}.log"
        with log_path.open("w", encoding="utf-8") as log_handle:
            completed = subprocess.run(
                cmd,
                cwd=script.parents[1],
                text=True,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
        row = _row_from_child_csv(child_csv)
        if completed.returncode != 0 and row is None:
            row = {
                "status": "error",
                "error": f"child process exited with code {completed.returncode}",
                "name": candidate["name"],
                "dataset": candidate["dataset"],
                "model_variant": candidate["model_variant"],
                "batch_size": candidate["batch_size"],
                "mode": candidate["mode"],
                "variant": candidate["variant"],
                "quant_method": candidate["quant_method"],
                "bits": candidate["bits"],
                "target": candidate["target"],
                "epochs": candidate["epochs"],
                "seed": candidate["seed"],
                "compile_requested": candidate["compile_model"],
                "compile_active": None,
                "compute_profile": candidate["compute_profile"],
                "compute_profile_scale_mode": candidate["compute_profile_scale_mode"],
                "peak_memory_allocated_mb": 0.0,
                "peak_memory_reserved_mb": 0.0,
                "final_test_acc_short": 0.0,
                "best_test_acc_short": 0.0,
                "train_loss_short": 0.0,
                "min_train_loss_short": 0.0,
                "epoch_duration_last_sec": 0.0,
                "ising_step_total_last_sec": 0.0,
                "ising_sweeps": candidate.get("ising_sweeps") if candidate["mode"] == "ising" else None,
                "ising_beta_init": candidate.get("ising_beta_init") if candidate["mode"] == "ising" else None,
                "ising_beta_final": candidate.get("ising_beta_final") if candidate["mode"] == "ising" else None,
                "ising_update_prob": candidate.get("ising_update_prob") if candidate["mode"] == "ising" else None,
                "ising_eta": candidate.get("ising_eta") if candidate["mode"] == "ising" else None,
                "history_path": str(child_dir / "histories" / f"{candidate['name']}.json"),
                "warmup_epochs_excluded_from_peak": 1,
                "max_train_batches_per_epoch": candidate.get("max_train_batches_per_epoch"),
                "max_test_batches": candidate.get("max_test_batches"),
            }
        elif completed.returncode != 0 and not continue_on_error:
            raise RuntimeError(f"Isolated child failed for {candidate['name']} with exit code {completed.returncode}")
        if row is None:
            raise RuntimeError(f"Isolated child did not produce {child_csv}")
        rows.append(row)
        completed_runs += 1
        write_results(rows)
    return rows


def run_sweep(
    *,
    datasets: list[str],
    variants: list[str],
    default_batch_sizes: list[int] | None,
    dataset_batch_sizes: dict[str, list[int]],
    epochs: int,
    seed: int,
    compile_model: bool,
    compute_profile: bool,
    max_train_batches_per_epoch: int | None,
    max_test_batches: int | None,
    reuse: bool,
    dry_run: bool,
    max_runs: int | None,
    keep_checkpoints: bool,
    continue_on_error: bool,
) -> list[dict[str, Any]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "histories").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "checkpoints").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "status").mkdir(parents=True, exist_ok=True)
    candidates = build_candidates(
        datasets=datasets,
        variants=variants,
        default_batch_sizes=default_batch_sizes,
        dataset_batch_sizes=dataset_batch_sizes,
        epochs=epochs,
        seed=seed,
        compile_model=compile_model,
        compute_profile=compute_profile,
        max_train_batches_per_epoch=max_train_batches_per_epoch,
        max_test_batches=max_test_batches,
    )
    if dry_run:
        print(f"Dry run: {len(candidates)} candidates")
        for index, candidate in enumerate(candidates, start=1):
            print(
                f"[{index:02d}/{len(candidates):02d}] "
                f"{candidate['dataset']} {candidate['model_variant']} bs={candidate['batch_size']} "
                f"variant={candidate['variant']} quant={candidate['quant_method']} bits={candidate['bits']} "
                f"compile={candidate['compile_model']} name={candidate['name']}"
            )
        return []

    rows: list[dict[str, Any]] = []
    completed_runs = 0
    for index, candidate in enumerate(candidates, start=1):
        history_path = _history_path(candidate["name"])
        history = _read_history(history_path)
        if reuse and _history_valid(history, epochs):
            print(f"[{index}/{len(candidates)}] reuse {candidate['name']}")
            rows.append(summarize(candidate, history or [], status="ok"))
            continue
        if max_runs is not None and completed_runs >= max_runs:
            print(f"max_runs={max_runs} reached; stopping before {candidate['name']}")
            break
        print(
            f"[{index}/{len(candidates)}] run {candidate['name']} "
            f"({candidate['dataset']}, bs={candidate['batch_size']}, {candidate['variant']})"
        )
        try:
            row, _ = run_one(candidate, keep_checkpoints=keep_checkpoints)
        except Exception as exc:  # noqa: BLE001 - this is an experiment runner.
            error_text = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            print(f"ERROR in {candidate['name']}: {error_text}")
            history = _read_history(history_path) or []
            row = summarize(candidate, history, status="error", error=error_text)
            _reset_cuda()
            if not continue_on_error:
                rows.append(row)
                write_results(rows)
                raise
        rows.append(row)
        completed_runs += 1
        write_results(rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-dataset short GPU memory sweep for quantized Ising training.")
    parser.add_argument("--datasets", nargs="+", default=["mnist", "cifar10"], choices=sorted(DATASET_DEFAULTS))
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["classic", "ising_fp32", "ising_int8", "ising_int6", "ising_int4"],
        choices=sorted(VARIANT_DEFAULTS),
    )
    parser.add_argument("--epochs", type=int, default=2, help="Short run length; epoch 1 is treated as warm-up.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Shared batch sizes for all datasets. If omitted, dataset defaults are used.",
    )
    parser.add_argument(
        "--dataset-batch-sizes",
        nargs="+",
        default=None,
        help="Dataset-specific sizes, e.g. mnist:64,128,256 cifar10:64,128.",
    )
    parser.add_argument("--reuse", action="store_true", help="Reuse valid histories if present.")
    parser.add_argument("--dry-run", action="store_true", help="Print candidates without running training.")
    parser.add_argument("--max-runs", type=int, default=None, help="Optional cap for incremental execution.")
    parser.add_argument("--keep-checkpoints", action="store_true", help="Do not delete generated checkpoints.")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile for diagnostic-only runs.")
    parser.add_argument("--compute-profile", action="store_true", help="Enable compute_profile in each short run.")
    parser.add_argument(
        "--max-train-batches-per-epoch",
        type=int,
        default=None,
        help="Cap train batches per epoch for memory-only sweeps. Default uses the full training loader.",
    )
    parser.add_argument(
        "--max-test-batches",
        type=int,
        default=None,
        help="Cap test batches for memory-only sweeps. Accuracy is only a smoke metric when capped.",
    )
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR, help="Output directory for this memory sweep.")
    parser.add_argument(
        "--isolated",
        action="store_true",
        help="Run each candidate in a fresh Python process and aggregate results.",
    )
    parser.add_argument("--stop-on-error", action="store_true", help="Abort at first failed run instead of recording error rows.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else Path.cwd() / args.out_dir
    set_output_dir(out_dir)
    runner = run_sweep_isolated if args.isolated else run_sweep
    runner(
        datasets=args.datasets,
        variants=args.variants,
        default_batch_sizes=args.batch_sizes,
        dataset_batch_sizes=parse_dataset_batch_sizes(args.dataset_batch_sizes),
        epochs=args.epochs,
        seed=args.seed,
        compile_model=not args.no_compile,
        compute_profile=args.compute_profile,
        max_train_batches_per_epoch=args.max_train_batches_per_epoch,
        max_test_batches=args.max_test_batches,
        reuse=args.reuse,
        dry_run=args.dry_run,
        max_runs=args.max_runs,
        keep_checkpoints=args.keep_checkpoints,
        continue_on_error=not args.stop_on_error,
    )


if __name__ == "__main__":
    main()

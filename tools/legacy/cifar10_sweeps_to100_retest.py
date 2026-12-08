from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "outputs" / "torchinductor_cache" / "sweeps_to100_retest"))

import torch

from training import TrainConfig, run_training


DEFAULT_PROFILE = "cifar10_bs1024_50epoch_sweeps_to100_compile_sweep"
DEFAULT_SWEEPS = [5, 10, 20, 40, 60, 80, 100]
TRAIN_SIZES = {"mnist": 60_000, "cifar10": 50_000}
DEFAULT_MODEL_VARIANTS = {"mnist": "mnist_tiny_cnn", "cifar10": "bresnet20"}
DATASET_LABELS = {"mnist": "MNIST", "cifar10": "CIFAR10"}


def _safe(value: Any, default: float = math.nan) -> float:
    try:
        if value is None:
            return default
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _read_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return payload if isinstance(payload, list) else []


def _history_valid(history: list[dict[str, Any]], *, epochs: int, sweeps: int, step_interval: int | None) -> bool:
    if len(history) != epochs:
        return False
    if not history:
        return False
    last = history[-1]
    # Older histories may not contain sweeps; new retest histories should.
    if "ising_step_interval" in last:
        last_interval = last.get("ising_step_interval")
        if step_interval is None:
            if last_interval not in {None, "", 0, 1}:
                return False
        elif int(_safe(last_interval, -1)) != int(step_interval):
            return False
    if "ising_sweeps" in last and int(_safe(last.get("ising_sweeps"), -1)) != int(sweeps):
        return False
    return True


def _epoch_to(history: list[dict[str, Any]], threshold: float) -> int | None:
    for entry in history:
        if _safe(entry.get("test_acc")) >= threshold:
            return int(_safe(entry.get("epoch"), 0))
    return None


def _summarize(candidate: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
    final = history[-1] if history else {}
    test_acc = [_safe(entry.get("test_acc")) for entry in history if math.isfinite(_safe(entry.get("test_acc")))]
    train_loss = [_safe(entry.get("train_loss")) for entry in history if math.isfinite(_safe(entry.get("train_loss")))]
    ising_times = [_safe(entry.get("ising_step_total_sec"), 0.0) for entry in history]
    epoch_times = [_safe(entry.get("epoch_duration_sec"), 0.0) for entry in history]
    ising_counts = [_safe(entry.get("ising_step_count"), 0.0) for entry in history]
    peak_alloc = [_safe(entry.get("peak_memory_allocated_mb")) for entry in history if math.isfinite(_safe(entry.get("peak_memory_allocated_mb")))]
    peak_reserved = [_safe(entry.get("peak_memory_reserved_mb")) for entry in history if math.isfinite(_safe(entry.get("peak_memory_reserved_mb")))]
    return {
        "name": candidate["name"],
        "mode": "ising",
        "dataset": candidate["dataset"],
        "model_variant": candidate["model_variant"],
        "epochs": candidate["epochs"],
        "batch_size": candidate["batch_size"],
        "seed": candidate["seed"],
        "lr": candidate["lr"],
        "initial_lr": history[0].get("lr") if history else candidate["lr"],
        "final_epoch_lr": final.get("lr"),
        "compile_active": final.get("compile_active") if "compile_active" in final else final.get("compile_model"),
        "compile_dynamic_effective": final.get("compile_dynamic_effective"),
        "final_test_acc": test_acc[-1] if test_acc else None,
        "best_test_acc": max(test_acc) if test_acc else None,
        "accuracy_auc": sum(test_acc) if test_acc else None,
        "final_train_loss": train_loss[-1] if train_loss else None,
        "min_train_loss": min(train_loss) if train_loss else None,
        "loss_drop": (train_loss[0] - train_loss[-1]) if len(train_loss) >= 2 else None,
        "epoch_to_30": _epoch_to(history, 30.0),
        "epoch_to_40": _epoch_to(history, 40.0),
        "epoch_to_50": _epoch_to(history, 50.0),
        "epoch_to_60": _epoch_to(history, 60.0),
        "ising_sweeps": candidate["ising_sweeps"],
        "ising_effective_updates_per_step": candidate["ising_sweeps"] * candidate["ising_update_prob"],
        "ising_beta_init": candidate["ising_beta_init"],
        "ising_beta_final": candidate["ising_beta_final"],
        "ising_beta_sweep_schedule": candidate["ising_beta_sweep_schedule"],
        "ising_update_prob": candidate["ising_update_prob"],
        "ising_update_mode": candidate["ising_update_mode"],
        "ising_eta": candidate["ising_eta"],
        "ising_gamma": candidate["ising_gamma"],
        "ising_eta_schedule": candidate["ising_eta_schedule"],
        "ising_step_interval": candidate["ising_step_interval"],
        "ising_force_scale_mode": candidate["ising_force_scale_mode"],
        "ising_force_bound_coeff": candidate["ising_force_bound_coeff"],
        "ising_force_target_bound": candidate["ising_force_target_bound"],
        "ising_step_count_total": sum(ising_counts),
        "ising_step_time_total_sec": sum(ising_times),
        "ising_step_time_per_epoch_sec": (sum(ising_times) / len(history)) if history else None,
        "final_epoch_duration_sec": epoch_times[-1] if epoch_times else None,
        "mean_epoch_duration_sec": (sum(epoch_times) / len(epoch_times)) if epoch_times else None,
        "peak_memory_allocated_mb": max(peak_alloc) if peak_alloc else None,
        "peak_memory_reserved_mb": max(peak_reserved) if peak_reserved else None,
        "history_path": str(candidate["history_path"].relative_to(ROOT)),
    }


def _write_rows(rows: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_ready = [{key: (str(value) if isinstance(value, Path) else value) for key, value in row.items()} for row in rows]
    (output_dir / "all_results.json").write_text(json.dumps(json_ready, indent=2, ensure_ascii=False), encoding="utf-8")
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with (output_dir / "all_results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    priority = sorted(rows, key=lambda row: (_safe(row.get("final_test_acc"), -1.0), _safe(row.get("best_test_acc"), -1.0)), reverse=True)
    with (output_dir / "priority_results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(priority)


def _plot(rows: list[dict[str, Any]], output_dir: Path) -> None:
    if not rows:
        return
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(rows).sort_values("ising_sweeps")
    fig, ax1 = plt.subplots(figsize=(6.6, 3.4))
    ax2 = ax1.twinx()
    ax1.plot(data["ising_sweeps"], data["final_test_acc"], marker="o", label="Final acc.")
    ax1.plot(data["ising_sweeps"], data["best_test_acc"], marker="s", ls="--", label="Best acc.")
    ax2.plot(data["ising_sweeps"], data["ising_step_time_per_epoch_sec"], color="#CC6F47", marker="^", label="Ising time/epoch")
    dataset = str(data["dataset"].iloc[0]).lower() if "dataset" in data.columns and len(data) else "dataset"
    dataset_label = DATASET_LABELS.get(dataset, dataset.upper())
    ax1.set_xlabel("Ising sweeps per update")
    ax1.set_ylabel(f"{dataset_label} test accuracy (%)")
    ax2.set_ylabel("Ising time / epoch (s)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(plot_dir / "sweeps_to100_bs1024_e50_tradeoff.png", dpi=220)
    fig.savefig(plot_dir / "sweeps_to100_bs1024_e50_tradeoff.svg")
    plt.close(fig)


def _write_report(rows: list[dict[str, Any]], output_dir: Path) -> None:
    if not rows:
        return
    ranked = sorted(rows, key=lambda row: (_safe(row.get("final_test_acc"), -1.0), _safe(row.get("best_test_acc"), -1.0)), reverse=True)
    dataset = str(ranked[0].get("dataset", "dataset")).lower()
    dataset_label = DATASET_LABELS.get(dataset, dataset.upper())
    lines = [
        f"# {dataset_label} batch1024 50epoch Ising sweeps-to-100 retest",
        "",
        f"- dataset: {dataset_label}",
        f"- model: {ranked[0]['model_variant']}",
        f"- batch_size: {ranked[0]['batch_size']}",
        f"- epochs: {ranked[0]['epochs']}",
        f"- seed: {ranked[0]['seed']}",
        f"- Ising step interval: {ranked[0]['ising_step_interval']} batches (keeps about two Ising updates per epoch under drop_last=True)",
        "",
        "## Ranking",
        "",
    ]
    for idx, row in enumerate(ranked, start=1):
        lines.append(
            f"{idx}. `{row['name']}`: final={_safe(row['final_test_acc']):.2f}%, "
            f"best={_safe(row['best_test_acc']):.2f}%, AUC={_safe(row['accuracy_auc']):.2f}, "
            f"loss={_safe(row['final_train_loss']):.4f}, sweeps={int(row['ising_sweeps'])}, "
            f"time/epoch={_safe(row['ising_step_time_per_epoch_sec']):.3f}s"
        )
    lines += [
        "",
        "## Plot",
        "",
        "- `plots/sweeps_to100_bs1024_e50_tradeoff.png`",
    ]
    (output_dir / "analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _candidate(output_dir: Path, *, sweeps: int, args: argparse.Namespace, step_interval: int | None) -> dict[str, Any]:
    name = f"sweeps_to100_bs1024_e50_s{sweeps}"
    return {
        "name": name,
        "dataset": args.dataset,
        "model_variant": args.model_variant,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "lr": args.lr,
        "ising_sweeps": int(sweeps),
        "ising_beta_init": args.beta_init,
        "ising_beta_final": args.beta_final,
        "ising_beta_sweep_schedule": args.beta_sweep_schedule,
        "ising_beta_init_schedule": args.beta_init_schedule,
        "ising_beta_init_end": args.beta_init_end,
        "ising_update_prob": args.update_prob,
        "ising_update_mode": args.update_mode,
        "ising_eta": args.eta,
        "ising_gamma": args.gamma,
        "ising_eta_schedule": args.eta_schedule,
        "ising_step_interval": step_interval,
        "ising_force_scale_mode": args.force_scale_mode,
        "ising_force_bound_coeff": args.force_bound_coeff,
        "ising_force_target_bound": args.force_target_bound,
        "ising_coupling_quant_method": args.coupling_quant_method,
        "ising_coupling_quant_bits": args.coupling_quant_bits,
        "ising_coupling_quant_target": args.coupling_quant_target,
        "history_path": output_dir / "histories" / f"{name}.json",
        "checkpoint_path": output_dir / "checkpoints" / f"{name}.pt",
        "status_path": output_dir / "status" / f"{name}.json",
    }


def _train_payload(candidate: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "experiment_name": None,
        "mode": "ising",
        "dataset": candidate["dataset"],
        "model_variant": candidate["model_variant"],
        "epochs": candidate["epochs"],
        "batch_size": candidate["batch_size"],
        "lr": candidate["lr"],
        "data_dir": "./data",
        "num_workers": candidate["num_workers"],
        "drop_last_train": True,
        "seed": candidate["seed"],
        "history_path": str(candidate["history_path"]),
        "checkpoint_path": str(candidate["checkpoint_path"]),
        "status_path": str(candidate["status_path"]),
        "ema_decay": None,
        "ising_sweeps": candidate["ising_sweeps"],
        "ising_beta_init": candidate["ising_beta_init"],
        "ising_beta_final": candidate["ising_beta_final"],
        "ising_beta_sweep_schedule": candidate["ising_beta_sweep_schedule"],
        "ising_beta_init_schedule": candidate["ising_beta_init_schedule"],
        "ising_beta_init_end": candidate["ising_beta_init_end"],
        "ising_update_prob": candidate["ising_update_prob"],
        "ising_update_mode": candidate["ising_update_mode"],
        "ising_step_interval": candidate["ising_step_interval"],
        "ising_eta": candidate["ising_eta"],
        "ising_gamma": candidate["ising_gamma"],
        "ising_eta_schedule": candidate["ising_eta_schedule"],
        "ising_force_scale_mode": candidate["ising_force_scale_mode"],
        "ising_force_bound_coeff": candidate["ising_force_bound_coeff"],
        "ising_force_target_bound": candidate["ising_force_target_bound"],
        "ising_target_domain": "binary_unscaled",
        "ising_coupling_quant_method": candidate["ising_coupling_quant_method"],
        "ising_coupling_quant_bits": candidate["ising_coupling_quant_bits"],
        "ising_coupling_quant_target": candidate["ising_coupling_quant_target"],
        "compile_model": True,
        "compile_dynamic": None,
    }
    return payload


def run(args: argparse.Namespace) -> Path:
    output_dir = ROOT / "outputs" / "experiments" / args.profile
    output_dir.mkdir(parents=True, exist_ok=True)
    for child in ["histories", "checkpoints", "status", "plots"]:
        (output_dir / child).mkdir(parents=True, exist_ok=True)

    step_interval = None if args.every_batch else args.ising_step_interval
    if step_interval is None and not args.every_batch:
        train_batches = TRAIN_SIZES[args.dataset] // args.batch_size
        step_interval = max(1, train_batches // 2)

    candidates = [_candidate(output_dir, sweeps=sweeps, args=args, step_interval=step_interval) for sweeps in args.sweeps]
    (output_dir / "candidate_grid.json").write_text(
        json.dumps([{key: (str(value) if isinstance(value, Path) else value) for key, value in candidate.items()} for candidate in candidates], indent=2),
        encoding="utf-8",
    )

    rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates, start=1):
        print(f"[{index}/{len(candidates)}] {candidate['name']} sweeps={candidate['ising_sweeps']} interval={candidate['ising_step_interval']}", flush=True)
        history = _read_history(candidate["history_path"])
        if not (args.reuse and _history_valid(history, epochs=args.epochs, sweeps=candidate["ising_sweeps"], step_interval=step_interval)):
            payload = _train_payload(candidate)
            (candidate["status_path"].parent / f"{candidate['name']}_config.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            run_training(TrainConfig(**payload))
            history = _read_history(candidate["history_path"])
        if not _history_valid(history, epochs=args.epochs, sweeps=candidate["ising_sweeps"], step_interval=step_interval):
            raise RuntimeError(f"Invalid or incomplete history for {candidate['name']}: {candidate['history_path']}")
        rows.append(_summarize(candidate, history))
        _write_rows(rows, output_dir)
        _plot(rows, output_dir)
        _write_report(rows, output_dir)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Retest Ising sweeps-to-100 at batch=1024, epoch=50.")
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--dataset", choices=sorted(TRAIN_SIZES), default="cifar10")
    parser.add_argument("--model-variant", dest="model_variant", default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--sweeps", type=int, nargs="+", default=DEFAULT_SWEEPS)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--beta-init", type=float, default=0.01)
    parser.add_argument("--beta-final", type=float, default=1.0)
    parser.add_argument("--beta-sweep-schedule", default="cosine", choices=["linear", "cosine"])
    parser.add_argument("--beta-init-schedule", default="constant", choices=["constant", "cosine_epoch"])
    parser.add_argument("--beta-init-end", type=float, default=None)
    parser.add_argument("--update-prob", type=float, default=0.25)
    parser.add_argument("--update-mode", default="probabilistic", choices=["probabilistic", "even_odd", "checkerboard"])
    parser.add_argument("--eta", type=float, default=0.4)
    parser.add_argument("--gamma", type=float, default=0.01)
    parser.add_argument("--eta-schedule", default="lr_ratio", choices=["legacy_decay", "constant", "lr_ratio"])
    parser.add_argument("--force-scale-mode", default="theoretical_bound", choices=["theoretical_bound", "none", "batch_rms"])
    parser.add_argument("--force-bound-coeff", type=float, default=3.0)
    parser.add_argument("--force-target-bound", type=float, default=1.0)
    parser.add_argument("--coupling-quant-method", default="none")
    parser.add_argument("--coupling-quant-bits", type=int, default=8)
    parser.add_argument("--coupling-quant-target", default="both")
    parser.add_argument("--ising-step-interval", type=int, default=None, help="Default keeps about two Ising updates per epoch.")
    parser.add_argument("--every-batch", action="store_true", help="Disable step interval and run Ising after every train batch.")
    parser.add_argument("--reuse", action="store_true", help="Reuse completed histories.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.model_variant = args.model_variant or DEFAULT_MODEL_VARIANTS[args.dataset]
    args.num_workers = args.num_workers if args.num_workers is not None else (0 if args.dataset == "mnist" else 2)
    output_dir = run(args)
    print(f"wrote {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

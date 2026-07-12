from __future__ import annotations

import argparse
import csv
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from training import TrainConfig, run_training


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "modernized_ising_comparison"


@dataclass(frozen=True)
class ExperimentCase:
    dataset: str
    variant: str
    seed: int
    epochs: int

    @property
    def name(self) -> str:
        return f"{self.dataset}_{self.variant}_e{self.epochs}_seed{self.seed}"


def build_cases(*, epochs: int, seeds: tuple[int, ...]) -> list[ExperimentCase]:
    return [
        ExperimentCase(dataset=dataset, variant=variant, seed=seed, epochs=epochs)
        for dataset in ("mnist", "cifar10")
        for seed in seeds
        for variant in ("classic", "ising_channel_rms_all_layers", "ising_modernized")
    ]


def _dataset_settings(dataset: str) -> dict:
    if dataset == "mnist":
        return {
            "model_variant": "mnist_tiny_cnn",
            "batch_size": 1024,
            "lr": 0.006,
            "ising_beta_init": 0.1,
            "ising_beta_final": 10.0,
            "ising_beta_init_schedule": "cosine_epoch",
            "ising_beta_init_end": 0.3,
            "ising_update_prob": 0.3,
            "ising_eta": 0.4,
        }
    if dataset == "cifar10":
        return {
            "model_variant": "bresnet20",
            "batch_size": 256,
            "lr": 0.01,
            "ising_beta_init": 1.0,
            "ising_beta_final": 10.0,
            "ising_beta_init_schedule": "constant",
            "ising_beta_init_end": None,
            "ising_update_prob": 0.75,
            "ising_eta": 0.25,
        }
    raise ValueError(f"Unsupported dataset: {dataset}")


def config_for_case(
    case: ExperimentCase,
    *,
    output_dir: Path,
    max_train_batches: int | None = None,
    max_test_batches: int | None = None,
) -> TrainConfig:
    settings = _dataset_settings(case.dataset)
    run_dir = output_dir / "runs" / case.name
    is_classic = case.variant == "classic"
    is_modernized = case.variant == "ising_modernized"
    return TrainConfig(
        experiment_name=case.name,
        mode="classic" if is_classic else "ising",
        dataset=case.dataset,
        model_variant=settings["model_variant"],
        epochs=case.epochs,
        batch_size=settings["batch_size"],
        lr=settings["lr"],
        num_workers=2,
        seed=case.seed,
        history_path=str(run_dir / "history.json"),
        checkpoint_path=str(run_dir / "model.pt"),
        status_path=str(run_dir / "status.json"),
        ising_sweeps=4,
        ising_beta_init=settings["ising_beta_init"],
        ising_beta_final=settings["ising_beta_final"],
        ising_beta_sweep_schedule="cosine",
        ising_beta_init_schedule=settings["ising_beta_init_schedule"],
        ising_beta_init_end=settings["ising_beta_init_end"],
        ising_update_prob=settings["ising_update_prob"],
        ising_update_mode="probabilistic",
        ising_eta=settings["ising_eta"],
        ising_eta_schedule="lr_ratio",
        ising_gamma=0.1 if is_modernized else 0.0,
        ising_target_ema_decay=0.99,
        ising_stage_wise=is_modernized,
        ising_force_scale_mode="theoretical_bound",
        ising_coupling_quant_method="int_sym_augmented",
        ising_coupling_quant_bits=8,
        compile_model=False,
        max_train_batches_per_epoch=max_train_batches,
        max_test_batches=max_test_batches,
    )


def _load_complete_history(path: Path, epochs: int) -> list[dict] | None:
    if not path.exists():
        return None
    history = json.loads(path.read_text(encoding="utf-8"))
    if not history or int(history[-1].get("epoch", 0)) < epochs:
        return None
    return history


def _summarize(case: ExperimentCase, history: list[dict], *, history_path: Path) -> dict:
    accuracies = [float(row["test_acc"]) for row in history]
    losses = [float(row["train_loss"]) for row in history]
    second_half = accuracies[len(accuracies) // 2 :]
    final = history[-1]
    return {
        **asdict(case),
        "name": case.name,
        "mode": "classic" if case.variant == "classic" else "ising",
        "final_test_acc": accuracies[-1],
        "best_test_acc": max(accuracies),
        "accuracy_auc": sum(accuracies),
        "best_to_final_gap_pp": max(accuracies) - accuracies[-1],
        "max_second_half_drop_pp": max(second_half) - min(second_half),
        "final_train_loss": losses[-1],
        "mean_epoch_duration_sec": statistics.fmean(float(row["epoch_duration_sec"]) for row in history),
        "mean_ising_step_sec": statistics.fmean(float(row["ising_step_total_sec"]) for row in history),
        "peak_memory_allocated_mb": max(float(row["peak_memory_allocated_mb"]) for row in history),
        "stage_update_counts": json.dumps(
            (final.get("ising_optimizer_state") or {}).get("stage_update_counts") or {},
            sort_keys=True,
        ),
        "history_path": str(history_path),
    }


def run_case(
    case: ExperimentCase,
    *,
    output_dir: Path,
    force: bool,
    max_train_batches: int | None,
    max_test_batches: int | None,
) -> dict:
    config = config_for_case(
        case,
        output_dir=output_dir,
        max_train_batches=max_train_batches,
        max_test_batches=max_test_batches,
    )
    history_path = Path(config.history_path)
    history = None if force else _load_complete_history(history_path, case.epochs)
    if history is None:
        result = run_training(config)
        history = result["history"]
    return _summarize(case, history, history_path=history_path)


def _write_results(output_dir: Path, cases: list[ExperimentCase], rows: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_manifest.json").write_text(
        json.dumps([asdict(case) | {"name": case.name} for case in cases], indent=2),
        encoding="utf-8",
    )
    if rows:
        with (output_dir / "all_results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    grouped = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["variant"]), []).append(row)
    summary = []
    for (dataset, variant), group in grouped.items():
        summary.append(
            {
                "dataset": dataset,
                "variant": variant,
                "n": len(group),
                "final_test_acc_mean": statistics.fmean(row["final_test_acc"] for row in group),
                "final_test_acc_std": statistics.stdev(row["final_test_acc"] for row in group) if len(group) > 1 else 0.0,
                "epoch_duration_mean_sec": statistics.fmean(row["mean_epoch_duration_sec"] for row in group),
                "peak_memory_mean_mb": statistics.fmean(row["peak_memory_allocated_mb"] for row in group),
            }
        )
    if summary:
        with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired classic and Ising modernization experiments.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026])
    parser.add_argument("--datasets", nargs="+", choices=["mnist", "cifar10"], default=["mnist", "cifar10"])
    parser.add_argument("--variants", nargs="+", choices=["classic", "ising_channel_rms_all_layers", "ising_modernized"], default=["classic", "ising_channel_rms_all_layers", "ising_modernized"])
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cases = [
        case
        for case in build_cases(epochs=args.epochs, seeds=tuple(args.seeds))
        if case.dataset in args.datasets and case.variant in args.variants
    ]
    rows = []
    failures = []
    for case in cases:
        print(f"\n=== {case.name} ===", flush=True)
        try:
            rows.append(
                run_case(
                    case,
                    output_dir=args.output_dir,
                    force=args.force,
                    max_train_batches=args.max_train_batches,
                    max_test_batches=args.max_test_batches,
                )
            )
        except Exception as exc:
            failures.append({"name": case.name, "error": repr(exc)})
            print(f"FAILED: {exc!r}", flush=True)
        finally:
            _write_results(args.output_dir, cases, rows)
            (args.output_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    if failures:
        raise SystemExit(f"{len(failures)} experiment(s) failed")


if __name__ == "__main__":
    main()

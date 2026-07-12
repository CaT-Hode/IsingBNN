
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path("outputs/torchinductor_cache").resolve()))
os.environ.setdefault("TRITON_CACHE_DIR", str(Path("outputs/triton_cache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from training import TrainConfig, run_training


OUTPUT_DIR = Path("outputs/experiments/mnist_int8_update_prob_sweep50_bs1024")
REPORT_DIR = Path("outputs/consolidated/mnist_int8_update_prob_sweep50_bs1024")
DOC_PATH = Path("docs/MNIST_INT8_UpdateProb_AcceptanceSweep50_BS1024.md")
SEED = 2026
EPOCHS = 50
UPDATE_PROBS = [0.25, 0.30, 0.50, 0.75, 1.00]

# Fixed operating point: the best 20-epoch INT8 high-beta region used in IEDM Fig.4.
BASE = {
    "dataset": "mnist",
    "model_variant": "mnist_tiny_cnn",
    "mode": "ising",
    "epochs": EPOCHS,
    "batch_size": 1024,
    "lr": 0.006,
    "num_workers": 0,
    "drop_last_train": True,
    "seed": SEED,
    "ema_decay": None,
    "compile_model": True,
    "ising_sweeps": 4,
    "ising_beta_init": 0.1,
    "ising_beta_final": 10.0,
    "ising_beta_sweep_schedule": "cosine",
    "ising_beta_init_schedule": "cosine_epoch",
    "ising_beta_init_end": 0.3,
    "ising_update_mode": "probabilistic",
    "ising_eta": 0.4,
    "ising_eta_schedule": "lr_ratio",
    "ising_target_domain": "binary_unscaled",
    "ising_force_scale_mode": "theoretical_bound",
    "ising_coupling_quant_method": "int_sym_augmented",
    "ising_coupling_quant_bits": 8,
    "ising_coupling_quant_target": "both",
    "ising_diagnostics": False,
    "ising_int_mac_diagnostics": False,
}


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


def _ensure_history_update_metadata(
    path: Path,
    history: list[dict[str, Any]] | None,
    *,
    update_prob: float,
) -> list[dict[str, Any]] | None:
    """Backfill update/acceptance probability into older histories.

    Earlier TrainingAccelerate histories logged the update mode but not the
    numeric `ising_update_prob`.  The sweep path/name is generated from the
    candidate, so it is safe to stamp the missing scalar before reuse checks.
    If a history already contains a conflicting value, leave it untouched and
    let `_history_valid` reject it.
    """
    if not isinstance(history, list):
        return history
    changed = False
    for entry in history:
        if not isinstance(entry, dict):
            continue
        existing = entry.get("ising_update_prob", entry.get("acceptance_probability"))
        if existing is None:
            entry["ising_update_prob"] = float(update_prob)
            entry["acceptance_probability"] = float(update_prob)
            changed = True
            continue
        try:
            observed = float(existing)
        except (TypeError, ValueError):
            continue
        if math.isclose(observed, update_prob, rel_tol=0.0, abs_tol=1e-9):
            if "ising_update_prob" not in entry:
                entry["ising_update_prob"] = float(update_prob)
                changed = True
            if "acceptance_probability" not in entry:
                entry["acceptance_probability"] = float(update_prob)
                changed = True
    if changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    return history


def _numbers(values) -> list[float]:
    out: list[float] = []
    for value in values:
        try:
            if value is not None and math.isfinite(float(value)):
                out.append(float(value))
        except (TypeError, ValueError):
            pass
    return out


def _history_valid(history: list[dict[str, Any]] | None, *, epochs: int, update_prob: float) -> bool:
    if not isinstance(history, list) or len(history) < epochs:
        return False
    view = history[:epochs]
    if not all(entry.get("compile_active") is True for entry in view):
        return False
    last = view[-1]
    try:
        observed = float(last.get("ising_update_prob", last.get("acceptance_probability")))
    except (TypeError, ValueError):
        return False
    return math.isclose(observed, update_prob, rel_tol=0.0, abs_tol=1e-9)


def _tail_std(values: list[float], n: int = 5) -> float:
    import statistics

    tail = values[-n:]
    return float(statistics.pstdev(tail)) if len(tail) > 1 else 0.0


def _max_second_half_drop(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    start = len(values) // 2
    return max((max(values[i] - values[i + 1], 0.0) for i in range(start, len(values) - 1)), default=0.0)


def _epoch_to(values: list[float], threshold: float) -> int | None:
    for index, value in enumerate(values, start=1):
        if value >= threshold:
            return index
    return None


def _auc(values: list[float]) -> float:
    return float(sum(values))


def _steady_peak(history: list[dict[str, Any]], field: str, warmup_epochs: int = 1) -> float:
    values = []
    for entry in history:
        try:
            epoch = float(entry.get("epoch", 0) or 0)
            value = float(entry.get(field))
        except (TypeError, ValueError):
            continue
        if epoch > warmup_epochs and math.isfinite(value):
            values.append(value)
    if not values:
        values = _numbers(entry.get(field) for entry in history)
    return max(values) if values else 0.0


def build_candidates(update_probs: list[float], *, epochs: int = EPOCHS) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for update_prob in update_probs:
        min_sweeps = int(math.ceil(1.0 / update_prob))
        if BASE["ising_sweeps"] < min_sweeps:
            raise ValueError(
                f"update_prob={update_prob} needs at least {min_sweeps} sweeps; "
                f"current sweeps={BASE['ising_sweeps']}"
            )
        name = (
            "mnist_int8sym_updateprob50_bs1024_"
            f"up{_safe(update_prob)}_"
            f"bi{_safe(BASE['ising_beta_init'])}to{_safe(BASE['ising_beta_init_end'])}_"
            f"bf{_safe(BASE['ising_beta_final'])}_"
            f"s{BASE['ising_sweeps']}_seed{SEED}"
        )
        candidate = dict(BASE)
        candidate.update(
            {
                "name": name,
                "profile": "update_prob_sweep50",
                "epochs": epochs,
                "ising_update_prob": float(update_prob),
                "acceptance_probability": float(update_prob),
            }
        )
        candidates.append(candidate)
    return candidates


def summarize(candidate: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
    view = history[: int(candidate["epochs"])]
    accs = _numbers(entry.get("test_acc") for entry in view)
    losses = _numbers(entry.get("train_loss") for entry in view)
    durations = _numbers(entry.get("epoch_duration_sec") for entry in view)
    ising_times = _numbers(entry.get("ising_step_total_sec") for entry in view)
    last = view[-1]
    beta_current = _numbers(entry.get("ising_beta_init_current") for entry in view)
    update_prob = float(candidate["ising_update_prob"])
    return {
        "profile": candidate.get("profile"),
        "name": candidate["name"],
        "dataset": candidate["dataset"],
        "mode": candidate["mode"],
        "model_variant": candidate["model_variant"],
        "epochs": candidate["epochs"],
        "seed": candidate["seed"],
        "batch_size": candidate["batch_size"],
        "lr": candidate["lr"],
        "compile_model": candidate["compile_model"],
        "compile_active": all(entry.get("compile_active") is True for entry in view),
        "drop_last_train": last.get("drop_last_train"),
        "train_batches_per_epoch": last.get("train_batches_per_epoch"),
        "acceptance_probability": update_prob,
        "acceptance_probability_percent": 100.0 * update_prob,
        "ising_update_prob": update_prob,
        "ising_update_mode": candidate["ising_update_mode"],
        "ising_sweeps": candidate["ising_sweeps"],
        "expected_updated_fraction_per_sweep": update_prob,
        "expected_unupdated_after_sweeps": float((1.0 - update_prob) ** float(candidate["ising_sweeps"])),
        "ising_beta_init": candidate["ising_beta_init"],
        "ising_beta_init_end": candidate["ising_beta_init_end"],
        "ising_beta_init_schedule": candidate["ising_beta_init_schedule"],
        "ising_beta_init_current_final": beta_current[-1] if beta_current else None,
        "ising_beta_final": candidate["ising_beta_final"],
        "ising_beta_sweep_schedule": candidate["ising_beta_sweep_schedule"],
        "ising_eta": candidate["ising_eta"],
        "ising_eta_schedule": candidate["ising_eta_schedule"],
        "ising_force_scale_mode": candidate["ising_force_scale_mode"],
        "ising_coupling_quant_method": candidate["ising_coupling_quant_method"],
        "ising_coupling_quant_bits": candidate["ising_coupling_quant_bits"],
        "ising_coupling_quant_target": candidate["ising_coupling_quant_target"],
        "final_test_acc": accs[-1] if accs else None,
        "best_test_acc": max(accs) if accs else None,
        "accuracy_auc": _auc(accs),
        "final_train_loss": losses[-1] if losses else None,
        "min_train_loss": min(losses) if losses else None,
        "epoch_to_98": _epoch_to(accs, 98.0),
        "epoch_to_98_5": _epoch_to(accs, 98.5),
        "epoch_to_99": _epoch_to(accs, 99.0),
        "tail5_test_acc_std_pp": _tail_std(accs),
        "max_second_half_drop_pp": _max_second_half_drop(accs),
        "mean_epoch_duration_sec": sum(durations) / len(durations) if durations else None,
        "final_epoch_duration_sec": durations[-1] if durations else None,
        "ising_step_time_total_sec": sum(ising_times),
        "final_ising_step_total_sec": ising_times[-1] if ising_times else None,
        "peak_memory_allocated_mb": _steady_peak(view, "peak_memory_allocated_mb"),
        "peak_memory_reserved_mb": _steady_peak(view, "peak_memory_reserved_mb"),
        "history_path": str(_history_path(candidate["name"])),
    }


def _curve_rows(rows: list[dict[str, Any]], histories: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    by_name = {row["name"]: row for row in rows}
    for name, history in histories.items():
        row = by_name.get(name)
        if row is None:
            continue
        for entry in history[: int(row["epochs"])]:
            out.append(
                {
                    "name": name,
                    "epoch": int(entry.get("epoch") or 0),
                    "test_acc": entry.get("test_acc"),
                    "train_loss": entry.get("train_loss"),
                    "acceptance_probability": row["acceptance_probability"],
                    "acceptance_probability_percent": row["acceptance_probability_percent"],
                    "ising_update_prob": row["ising_update_prob"],
                    "ising_sweeps": row["ising_sweeps"],
                    "ising_beta_init_current": entry.get("ising_beta_init_current"),
                    "ising_step_total_sec": entry.get("ising_step_total_sec"),
                    "epoch_duration_sec": entry.get("epoch_duration_sec"),
                }
            )
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _rank_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            float(row.get("final_test_acc") or 0.0),
            float(row.get("best_test_acc") or 0.0),
            float(row.get("accuracy_auc") or 0.0),
            -float(row.get("tail5_test_acc_std_pp") or 999.0),
            -float(row.get("final_train_loss") or 999.0),
        ),
        reverse=True,
    )


def _plot_curves(rows: list[dict[str, Any]], histories: dict[str, list[dict[str, Any]]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    palette = {
        0.25: "#5477C4",
        0.30: "#71B436",
        0.50: "#B8A037",
        0.75: "#CC6F47",
        1.00: "#BD569B",
    }
    for row in sorted(rows, key=lambda item: float(item["acceptance_probability"])):
        history = histories.get(row["name"]) or _read_history(Path(row["history_path"])) or []
        label = f"{float(row['acceptance_probability_percent']):.0f}%"
        ax.plot(
            [entry.get("epoch") for entry in history[: int(row["epochs"])]],
            [entry.get("test_acc") for entry in history[: int(row["epochs"])]],
            marker="o",
            markersize=2.2,
            linewidth=1.2,
            color=palette.get(round(float(row["acceptance_probability"]), 2)),
            label=label,
        )
    ax.set_title("Update-probability / acceptance sweep")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(95.0, 99.4)
    ax.grid(True, axis="both", linestyle=(0, (2, 2)), linewidth=0.45, alpha=0.75)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#000000")
        spine.set_linewidth(0.8)
    ax.legend(title="Prob.", frameon=False, ncol=3, fontsize=7, title_fontsize=7, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"update_prob_accuracy_curves.{ext}", dpi=300, facecolor="white", transparent=False)
    plt.close(fig)


def _plot_summary(rows: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda item: float(item["acceptance_probability"]))
    x = [float(row["acceptance_probability_percent"]) for row in ordered]
    final = [float(row["final_test_acc"] or 0.0) for row in ordered]
    best = [float(row["best_test_acc"] or 0.0) for row in ordered]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.plot(x, final, marker="o", color="#5477C4", linewidth=1.4, label="Final")
    ax.plot(x, best, marker="s", color="#CC6F47", linewidth=1.2, label="Best")
    for xi, yi in zip(x, final, strict=True):
        ax.text(xi, yi + 0.025, f"{yi:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_title("Final/best accuracy vs acceptance probability")
    ax.set_xlabel("Acceptance probability (%)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xticks(x)
    ymin = max(95.0, min(final + best) - 0.25)
    ymax = min(100.0, max(final + best) + 0.25)
    ax.set_ylim(ymin, ymax)
    ax.grid(True, axis="both", linestyle=(0, (2, 2)), linewidth=0.45, alpha=0.75)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#000000")
        spine.set_linewidth(0.8)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"update_prob_final_best_summary.{ext}", dpi=300, facecolor="white", transparent=False)
    plt.close(fig)


def _write_report(rows: list[dict[str, Any]]) -> None:
    ranked = _rank_rows(rows)
    top = ranked[0] if ranked else None
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# MNIST INT8 Update Probability / Acceptance Sweep (50 Epoch)",
        "",
        "## Protocol",
        "",
        "- Dataset/model: MNIST / `mnist_tiny_cnn`.",
        "- Quantized Ising: `int_sym_augmented`, 8-bit, target=`both`.",
        "- Fixed annealing point: `sweeps=4`, `beta_init=0.1`, `beta_init_end=0.3`, `beta_final=10`, `cosine_epoch`.",
        "- Swept variable: `ising_update_prob`, interpreted here as update/acceptance probability. Includes 100%.",
        "- Training: 50 epochs, seed=2026, batch size=1024, `compile_model=True`.",
        "",
        "## Summary",
        "",
    ]
    if top:
        lines.append(
            f"- Best final accuracy: p={float(top['acceptance_probability_percent']):.0f}% "
            f"with final={float(top['final_test_acc']):.2f}%, best={float(top['best_test_acc']):.2f}%."
        )
    lines.extend(
        [
            "",
            "| p (%) | final acc | best acc | AUC | epoch to 98.5 | tail5 std | final loss | expected stale after 4 sweeps |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sorted(rows, key=lambda item: float(item["acceptance_probability"])):
        lines.append(
            f"| {float(row['acceptance_probability_percent']):.0f} | "
            f"{float(row['final_test_acc']):.2f} | {float(row['best_test_acc']):.2f} | "
            f"{float(row['accuracy_auc']):.2f} | {row.get('epoch_to_98_5') or ''} | "
            f"{float(row['tail5_test_acc_std_pp']):.3f} | {float(row['final_train_loss']):.4f} | "
            f"{100.0 * float(row['expected_unupdated_after_sweeps']):.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- `{OUTPUT_DIR / 'all_results.csv'}`",
            f"- `{OUTPUT_DIR / 'epoch_curves.csv'}`",
            f"- `{OUTPUT_DIR / 'plots'}`",
            f"- `{REPORT_DIR / 'priority_results.csv'}`",
        ]
    )
    DOC_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_outputs(rows: list[dict[str, Any]], histories: dict[str, list[dict[str, Any]]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ranked = _rank_rows(rows)
    curves = _curve_rows(rows, histories)
    for root in (OUTPUT_DIR, REPORT_DIR):
        _write_csv(root / "all_results.csv", rows)
        _write_json(root / "all_results.json", rows)
        _write_csv(root / "priority_results.csv", ranked)
        _write_json(root / "priority_results.json", ranked)
        _write_csv(root / "epoch_curves.csv", curves)
        _write_json(root / "candidate_grid.json", build_candidates(UPDATE_PROBS))
    _plot_curves(rows, histories, OUTPUT_DIR / "plots")
    _plot_summary(rows, OUTPUT_DIR / "plots")
    if (REPORT_DIR / "plots").exists():
        shutil.rmtree(REPORT_DIR / "plots", ignore_errors=True)
    shutil.copytree(OUTPUT_DIR / "plots", REPORT_DIR / "plots")
    _write_report(rows)


def _cleanup_checkpoints(name: str) -> None:
    checkpoint_dir = OUTPUT_DIR / "checkpoints"
    if not checkpoint_dir.exists():
        return
    root = OUTPUT_DIR.resolve()
    for path in checkpoint_dir.glob(f"{name}*.pt"):
        resolved = path.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise RuntimeError(f"Refusing to delete checkpoint outside output dir: {resolved}") from exc
        resolved.unlink(missing_ok=True)


def run_candidates(candidates: list[dict[str, Any]], *, reuse: bool, dry_run: bool, max_runs: int | None) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    if max_runs is not None:
        candidates = candidates[:max_runs]
    if dry_run:
        for index, candidate in enumerate(candidates, start=1):
            print(
                f"{index:03d} {candidate['name']} p={candidate['ising_update_prob']} "
                f"epochs={candidate['epochs']} beta={candidate['ising_beta_init']}->"
                f"{candidate['ising_beta_init_end']} / {candidate['ising_beta_final']}"
            )
        print(f"Total candidates: {len(candidates)}")
        return [], {}

    train_fields = set(TrainConfig.__dataclass_fields__)
    rows: list[dict[str, Any]] = []
    histories: dict[str, list[dict[str, Any]]] = {}
    for index, candidate in enumerate(candidates, start=1):
        name = candidate["name"]
        history_path = _history_path(name)
        checkpoint_path = _checkpoint_path(name)
        status_path = _status_path(name)
        history = _read_history(history_path)
        history = _ensure_history_update_metadata(
            history_path,
            history,
            update_prob=float(candidate["ising_update_prob"]),
        )
        if reuse and _history_valid(history, epochs=int(candidate["epochs"]), update_prob=float(candidate["ising_update_prob"])):
            print(f"[{index}/{len(candidates)}] reuse: {name}", flush=True)
        else:
            print(f"[{index}/{len(candidates)}] run: {name}", flush=True)
            payload = {key: value for key, value in candidate.items() if key in train_fields}
            payload["history_path"] = str(history_path)
            payload["checkpoint_path"] = str(checkpoint_path)
            payload["status_path"] = str(status_path)
            run_training(TrainConfig(**payload))
            history = _read_history(history_path)
            history = _ensure_history_update_metadata(
                history_path,
                history,
                update_prob=float(candidate["ising_update_prob"]),
            )
            _cleanup_checkpoints(name)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if not _history_valid(history, epochs=int(candidate["epochs"]), update_prob=float(candidate["ising_update_prob"])):
            raise RuntimeError(f"Invalid or incomplete history for {name}")
        rows.append(summarize(candidate, history or []))
        histories[name] = history or []
    return rows, histories


def main() -> int:
    parser = argparse.ArgumentParser(description="MNIST INT8 50-epoch update probability / acceptance sweep.")
    parser.add_argument("--reuse", action="store_true", help="Reuse complete histories.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument(
        "--update-probs",
        type=float,
        nargs="+",
        default=UPDATE_PROBS,
        help="Update/acceptance probabilities to sweep. Include 1.0 for 100%.",
    )
    args = parser.parse_args()
    probs = sorted(dict.fromkeys(float(value) for value in args.update_probs))
    if 1.0 not in probs:
        raise ValueError("The sweep must include update_prob=1.0 (100%).")
    candidates = build_candidates(probs, epochs=args.epochs)
    rows, histories = run_candidates(candidates, reuse=args.reuse, dry_run=args.dry_run, max_runs=args.max_runs)
    if not args.dry_run:
        write_outputs(rows, histories)
        shutil.rmtree(OUTPUT_DIR / "checkpoints", ignore_errors=True)
        print(f"Wrote {OUTPUT_DIR / 'all_results.csv'}")
        print(f"Wrote {OUTPUT_DIR / 'epoch_curves.csv'}")
        print(f"Wrote {OUTPUT_DIR / 'plots'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

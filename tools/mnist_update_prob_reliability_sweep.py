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

import torch

from training import TrainConfig, run_training


EPOCHS = 50
UPDATE_PROBS = [0.25, 0.30, 0.50, 0.75, 1.00]
RELIABILITY_SEEDS = [2026, 2027, 2028, 2029, 2030]
STRESS_SEEDS = [2026, 2027, 2028]
STRESS_BETA_INIT_ENDS = [0.3, 1.0, 3.0]
STRESS_BETA_FINALS = [3.0, 10.0]
STRESS_UPDATE_PROBS = [0.30, 1.00]

BASE_EXPERIMENT_DIR = Path("outputs/experiments/mnist_int8_update_prob_sweep50_bs1024")
RELIABILITY_REPORT_DIR = Path("outputs/consolidated/mnist_int8_update_prob_reliability50_bs1024")
STRESS_EXPERIMENT_DIR = Path("outputs/experiments/mnist_int8_update_prob_stress50_bs1024")
STRESS_REPORT_DIR = Path("outputs/consolidated/mnist_int8_update_prob_stress50_bs1024")

BASE = {
    "dataset": "mnist",
    "model_variant": "mnist_tiny_cnn",
    "mode": "ising",
    "epochs": EPOCHS,
    "batch_size": 1024,
    "lr": 0.006,
    "num_workers": 0,
    "drop_last_train": True,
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


def _numbers(values) -> list[float]:
    out: list[float] = []
    for value in values:
        try:
            result = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(result):
            out.append(result)
    return out


def _read_history(path: Path) -> list[dict[str, Any]] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, list) else None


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


def _history_path(candidate: dict[str, Any]) -> Path:
    return Path(candidate["_output_dir"]) / "histories" / f"{candidate['name']}.json"


def _checkpoint_path(candidate: dict[str, Any]) -> Path:
    return Path(candidate["_output_dir"]) / "checkpoints" / f"{candidate['name']}.pt"


def _status_path(candidate: dict[str, Any]) -> Path:
    return Path(candidate["_output_dir"]) / "status" / f"{candidate['name']}.json"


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


def _ensure_history_update_metadata(
    path: Path,
    history: list[dict[str, Any]] | None,
    *,
    update_prob: float,
) -> list[dict[str, Any]] | None:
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


def _tail(values: list[float], n: int = 5) -> list[float]:
    return values[-n:] if values else []


def _pstdev(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    return float(math.sqrt(sum((value - mean) ** 2 for value in values) / len(values)))


def _epoch_to(values: list[float], threshold: float) -> int | None:
    for index, value in enumerate(values, start=1):
        if value >= threshold:
            return index
    return None


def _max_second_half_drop(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    start = len(values) // 2
    return max((max(values[i] - values[i + 1], 0.0) for i in range(start, len(values) - 1)), default=0.0)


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


def _cleanup_checkpoints(candidate: dict[str, Any]) -> None:
    checkpoint_dir = Path(candidate["_output_dir"]) / "checkpoints"
    if not checkpoint_dir.exists():
        return
    root = Path(candidate["_output_dir"]).resolve()
    for path in checkpoint_dir.glob(f"{candidate['name']}*.pt"):
        resolved = path.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise RuntimeError(f"Refusing to delete checkpoint outside output dir: {resolved}") from exc
        resolved.unlink(missing_ok=True)


def _candidate_name(candidate: dict[str, Any]) -> str:
    prefix = candidate["_name_prefix"]
    return (
        f"{prefix}_up{_safe(candidate['ising_update_prob'])}_"
        f"bi{_safe(candidate['ising_beta_init'])}to{_safe(candidate['ising_beta_init_end'])}_"
        f"bf{_safe(candidate['ising_beta_final'])}_"
        f"s{candidate['ising_sweeps']}_seed{candidate['seed']}"
    )


def _make_candidate(
    *,
    seed: int,
    update_prob: float,
    beta_init_end: float,
    beta_final: float,
    profile: str,
    output_dir: Path,
    name_prefix: str,
    run_group: str,
    epochs: int,
    batch_size: int | None = None,
    ising_sweeps: int | None = None,
    lr: float | None = None,
) -> dict[str, Any]:
    candidate = dict(BASE)
    if batch_size is not None:
        candidate["batch_size"] = int(batch_size)
    if ising_sweeps is not None:
        candidate["ising_sweeps"] = int(ising_sweeps)
    if lr is not None:
        candidate["lr"] = float(lr)
    min_sweeps = int(math.ceil(1.0 / update_prob))
    if int(candidate["ising_sweeps"]) < min_sweeps:
        raise ValueError(f"update_prob={update_prob} needs at least {min_sweeps} sweeps")
    candidate.update(
        {
            "epochs": epochs,
            "seed": int(seed),
            "ising_update_prob": float(update_prob),
            "acceptance_probability": float(update_prob),
            "ising_beta_init_end": float(beta_init_end),
            "ising_beta_final": float(beta_final),
            "profile": profile,
            "_output_dir": str(output_dir),
            "_name_prefix": name_prefix,
            "run_group": run_group,
        }
    )
    candidate["name"] = _candidate_name(candidate)
    return candidate


def reliability_candidates(seeds: list[int], update_probs: list[float], *, epochs: int) -> list[dict[str, Any]]:
    return [
        _make_candidate(
            seed=seed,
            update_prob=prob,
            beta_init_end=0.3,
            beta_final=10.0,
            profile="update_prob_reliability50",
            output_dir=BASE_EXPERIMENT_DIR,
            name_prefix="mnist_int8sym_updateprob50_bs1024",
            run_group="reliability",
            epochs=epochs,
        )
        for seed in seeds
        for prob in update_probs
    ]


def stress_candidates(
    seeds: list[int],
    beta_init_ends: list[float],
    beta_finals: list[float],
    update_probs: list[float],
    *,
    epochs: int,
) -> list[dict[str, Any]]:
    return [
        _make_candidate(
            seed=seed,
            update_prob=prob,
            beta_init_end=beta_init_end,
            beta_final=beta_final,
            profile="update_prob_stress50",
            output_dir=STRESS_EXPERIMENT_DIR,
            name_prefix="mnist_int8sym_updateprobstress50_bs1024",
            run_group="stress",
            epochs=epochs,
        )
        for seed in seeds
        for beta_init_end in beta_init_ends
        for beta_final in beta_finals
        for prob in update_probs
    ]


def custom_reliability_candidates(
    seeds: list[int],
    update_probs: list[float],
    *,
    epochs: int,
    batch_size: int,
    ising_sweeps: int,
    output_dir: Path,
    name_prefix: str,
    profile: str,
    beta_init_end: float,
    beta_final: float,
    lr: float | None = None,
) -> list[dict[str, Any]]:
    """Build a one-off reliability grid without overwriting the formal 1024/s4 data."""

    return [
        _make_candidate(
            seed=seed,
            update_prob=prob,
            beta_init_end=beta_init_end,
            beta_final=beta_final,
            profile=profile,
            output_dir=output_dir,
            name_prefix=name_prefix,
            run_group="custom_reliability",
            epochs=epochs,
            batch_size=batch_size,
            ising_sweeps=ising_sweeps,
            lr=lr,
        )
        for seed in seeds
        for prob in update_probs
    ]


def summarize(candidate: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
    view = history[: int(candidate["epochs"])]
    accs = _numbers(entry.get("test_acc") for entry in view)
    losses = _numbers(entry.get("train_loss") for entry in view)
    durations = _numbers(entry.get("epoch_duration_sec") for entry in view)
    ising_times = _numbers(entry.get("ising_step_total_sec") for entry in view)
    beta_current = _numbers(entry.get("ising_beta_init_current") for entry in view)
    tail = _tail(accs, 5)
    final_acc = accs[-1] if accs else None
    best_acc = max(accs) if accs else None
    tail_max = max(tail) if tail else None
    tail_min = min(tail) if tail else None
    late_drop = (tail_max - final_acc) if tail and final_acc is not None else None
    best_gap = (best_acc - final_acc) if best_acc is not None and final_acc is not None else None
    last = view[-1]
    update_prob = float(candidate["ising_update_prob"])
    return {
        "profile": candidate.get("profile"),
        "run_group": candidate.get("run_group"),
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
        "final_acc": final_acc,
        "final_test_acc": final_acc,
        "best_acc": best_acc,
        "best_test_acc": best_acc,
        "AUC": float(sum(accs)) if accs else None,
        "accuracy_auc": float(sum(accs)) if accs else None,
        "final_loss": losses[-1] if losses else None,
        "final_train_loss": losses[-1] if losses else None,
        "min_train_loss": min(losses) if losses else None,
        "epoch_to_98": _epoch_to(accs, 98.0),
        "epoch_to_98_5": _epoch_to(accs, 98.5),
        "epoch_to_99": _epoch_to(accs, 99.0),
        "tail5_std": _pstdev(tail),
        "tail5_test_acc_std_pp": _pstdev(tail),
        "tail_range": (tail_max - tail_min) if tail_max is not None and tail_min is not None else None,
        "tail_range_pp": (tail_max - tail_min) if tail_max is not None and tail_min is not None else None,
        "late_drop": late_drop,
        "final_drop_from_tail_max_pp": late_drop,
        "best_to_final_gap": best_gap,
        "final_gap_to_best_pp": best_gap,
        "max_second_half_drop_pp": _max_second_half_drop(accs),
        "mean_epoch_duration_sec": sum(durations) / len(durations) if durations else None,
        "final_epoch_duration_sec": durations[-1] if durations else None,
        "ising_step_time_total_sec": sum(ising_times),
        "final_ising_step_total_sec": ising_times[-1] if ising_times else None,
        "peak_memory_allocated_mb": _steady_peak(view, "peak_memory_allocated_mb"),
        "peak_memory_reserved_mb": _steady_peak(view, "peak_memory_reserved_mb"),
        "history_path": str(_history_path(candidate)),
    }


def curve_rows(rows: list[dict[str, Any]], histories: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    by_name = {row["name"]: row for row in rows}
    for name, history in histories.items():
        row = by_name.get(name)
        if row is None:
            continue
        for entry in history[: int(row["epochs"])]:
            out.append(
                {
                    "profile": row.get("profile"),
                    "run_group": row.get("run_group"),
                    "name": name,
                    "seed": row["seed"],
                    "epoch": int(entry.get("epoch") or 0),
                    "test_acc": entry.get("test_acc"),
                    "train_loss": entry.get("train_loss"),
                    "acceptance_probability": row["acceptance_probability"],
                    "acceptance_probability_percent": row["acceptance_probability_percent"],
                    "ising_update_prob": row["ising_update_prob"],
                    "ising_sweeps": row["ising_sweeps"],
                    "ising_beta_init": row["ising_beta_init"],
                    "ising_beta_init_end": row["ising_beta_init_end"],
                    "ising_beta_final": row["ising_beta_final"],
                    "ising_beta_init_current": entry.get("ising_beta_init_current"),
                    "ising_step_total_sec": entry.get("ising_step_total_sec"),
                    "epoch_duration_sec": entry.get("epoch_duration_sec"),
                }
            )
    return out


def reliability_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    probs = sorted({float(row["acceptance_probability"]) for row in rows})
    for prob in probs:
        part = [row for row in rows if math.isclose(float(row["acceptance_probability"]), prob)]
        finals = sorted(float(row["final_acc"]) for row in part if row.get("final_acc") is not None)
        if not finals:
            continue
        cvar_n = max(1, math.ceil(0.25 * len(finals)))
        worst = min(part, key=lambda row: float(row["final_acc"]))
        out.append(
            {
                "acceptance_probability": prob,
                "acceptance_probability_percent": 100.0 * prob,
                "num_seeds": len(finals),
                "final_acc_mean": sum(finals) / len(finals),
                "final_acc_std": _pstdev(finals),
                "final_acc_min": finals[0],
                "final_acc_max": finals[-1],
                "final_acc_cvar25": sum(finals[:cvar_n]) / cvar_n,
                "worst_seed": worst["seed"],
                "worst_final_acc": worst["final_acc"],
                "late_drop_mean": sum(float(row["late_drop"]) for row in part) / len(part),
                "late_drop_max": max(float(row["late_drop"]) for row in part),
                "tail5_std_mean": sum(float(row["tail5_std"]) for row in part) / len(part),
                "tail5_std_max": max(float(row["tail5_std"]) for row in part),
                "best_to_final_gap_mean": sum(float(row["best_to_final_gap"]) for row in part) / len(part),
                "best_to_final_gap_max": max(float(row["best_to_final_gap"]) for row in part),
            }
        )
    return out


def stress_paired_delta(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    grouped: dict[tuple[int, float, float], dict[float, dict[str, Any]]] = {}
    for row in rows:
        key = (int(row["seed"]), float(row["ising_beta_init_end"]), float(row["ising_beta_final"]))
        grouped.setdefault(key, {})[float(row["acceptance_probability"])] = row
    for (seed, beta_init_end, beta_final), part in sorted(grouped.items()):
        if 0.30 not in part or 1.00 not in part:
            continue
        gated = part[0.30]
        ungated = part[1.00]
        out.append(
            {
                "seed": seed,
                "ising_beta_init_end": beta_init_end,
                "ising_beta_final": beta_final,
                "gated_prob": 0.30,
                "ungated_prob": 1.00,
                "final_acc_delta_ungated_minus_gated": float(ungated["final_acc"]) - float(gated["final_acc"]),
                "late_drop_delta_ungated_minus_gated": float(ungated["late_drop"]) - float(gated["late_drop"]),
                "tail5_std_delta_ungated_minus_gated": float(ungated["tail5_std"]) - float(gated["tail5_std"]),
                "best_to_final_gap_delta_ungated_minus_gated": float(ungated["best_to_final_gap"]) - float(gated["best_to_final_gap"]),
                "gated_final_acc": gated["final_acc"],
                "ungated_final_acc": ungated["final_acc"],
                "gated_late_drop": gated["late_drop"],
                "ungated_late_drop": ungated["late_drop"],
                "gated_tail5_std": gated["tail5_std"],
                "ungated_tail5_std": ungated["tail5_std"],
                "gated_history_path": gated["history_path"],
                "ungated_history_path": ungated["history_path"],
            }
        )
    return out


def stress_config_summary(paired: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    configs = sorted({(float(row["ising_beta_init_end"]), float(row["ising_beta_final"])) for row in paired})
    for beta_init_end, beta_final in configs:
        part = [
            row
            for row in paired
            if math.isclose(float(row["ising_beta_init_end"]), beta_init_end)
            and math.isclose(float(row["ising_beta_final"]), beta_final)
        ]
        if not part:
            continue
        final_deltas = [float(row["final_acc_delta_ungated_minus_gated"]) for row in part]
        late_deltas = [float(row["late_drop_delta_ungated_minus_gated"]) for row in part]
        tail_deltas = [float(row["tail5_std_delta_ungated_minus_gated"]) for row in part]
        out.append(
            {
                "ising_beta_init_end": beta_init_end,
                "ising_beta_final": beta_final,
                "num_pairs": len(part),
                "mean_final_acc_delta_ungated_minus_gated": sum(final_deltas) / len(final_deltas),
                "min_final_acc_delta_ungated_minus_gated": min(final_deltas),
                "max_final_acc_delta_ungated_minus_gated": max(final_deltas),
                "fraction_ungated_worse_final": sum(delta < 0 for delta in final_deltas) / len(final_deltas),
                "mean_late_drop_delta_ungated_minus_gated": sum(late_deltas) / len(late_deltas),
                "mean_tail5_std_delta_ungated_minus_gated": sum(tail_deltas) / len(tail_deltas),
            }
        )
    return out


def run_candidates(
    candidates: list[dict[str, Any]],
    *,
    reuse: bool,
    dry_run: bool,
    max_runs: int | None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    if max_runs is not None:
        candidates = candidates[:max_runs]
    if dry_run:
        for index, candidate in enumerate(candidates, start=1):
            print(
                f"{index:03d} {candidate['name']} "
                f"seed={candidate['seed']} p={candidate['ising_update_prob']} "
                f"beta={candidate['ising_beta_init']}->{candidate['ising_beta_init_end']} / "
                f"{candidate['ising_beta_final']} output={candidate['_output_dir']}"
            )
        print(f"Total candidates: {len(candidates)}")
        return [], {}

    train_fields = set(TrainConfig.__dataclass_fields__)
    rows: list[dict[str, Any]] = []
    histories: dict[str, list[dict[str, Any]]] = {}
    for index, candidate in enumerate(candidates, start=1):
        history_path = _history_path(candidate)
        history = _read_history(history_path)
        history = _ensure_history_update_metadata(
            history_path,
            history,
            update_prob=float(candidate["ising_update_prob"]),
        )
        if reuse and _history_valid(history, epochs=int(candidate["epochs"]), update_prob=float(candidate["ising_update_prob"])):
            print(f"[{index}/{len(candidates)}] reuse: {candidate['name']}", flush=True)
        else:
            print(f"[{index}/{len(candidates)}] run: {candidate['name']}", flush=True)
            payload = {key: value for key, value in candidate.items() if key in train_fields}
            payload["history_path"] = str(history_path)
            payload["checkpoint_path"] = str(_checkpoint_path(candidate))
            payload["status_path"] = str(_status_path(candidate))
            run_training(TrainConfig(**payload))
            history = _read_history(history_path)
            history = _ensure_history_update_metadata(
                history_path,
                history,
                update_prob=float(candidate["ising_update_prob"]),
            )
            _cleanup_checkpoints(candidate)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if not _history_valid(history, epochs=int(candidate["epochs"]), update_prob=float(candidate["ising_update_prob"])):
            raise RuntimeError(f"Invalid or incomplete history for {candidate['name']}")
        rows.append(summarize(candidate, history or []))
        histories[candidate["name"]] = history or []
    return rows, histories


def write_reliability_outputs_to(
    rows: list[dict[str, Any]],
    histories: dict[str, list[dict[str, Any]]],
    report_dir: Path,
) -> None:
    curves = curve_rows(rows, histories)
    summary = reliability_summary(rows)
    _write_csv(report_dir / "all_results.csv", rows)
    _write_json(report_dir / "all_results.json", rows)
    _write_csv(report_dir / "epoch_curves.csv", curves)
    _write_csv(report_dir / "reliability_summary.csv", summary)
    _write_json(report_dir / "candidate_grid.json", rows)


def write_reliability_outputs(rows: list[dict[str, Any]], histories: dict[str, list[dict[str, Any]]]) -> None:
    write_reliability_outputs_to(rows, histories, RELIABILITY_REPORT_DIR)


def write_stress_outputs(rows: list[dict[str, Any]], histories: dict[str, list[dict[str, Any]]]) -> None:
    curves = curve_rows(rows, histories)
    paired = stress_paired_delta(rows)
    summary = stress_config_summary(paired)
    _write_csv(STRESS_REPORT_DIR / "all_results.csv", rows)
    _write_json(STRESS_REPORT_DIR / "all_results.json", rows)
    _write_csv(STRESS_REPORT_DIR / "epoch_curves.csv", curves)
    _write_csv(STRESS_REPORT_DIR / "paired_delta.csv", paired)
    _write_csv(STRESS_REPORT_DIR / "config_summary.csv", summary)
    _write_json(STRESS_REPORT_DIR / "candidate_grid.json", rows)
    shutil.rmtree(STRESS_EXPERIMENT_DIR / "checkpoints", ignore_errors=True)


def _parse_ints(values: list[str]) -> list[int]:
    return [int(value) for value in values]


def main() -> int:
    parser = argparse.ArgumentParser(description="MNIST INT8 update-gate reliability and stress sweeps.")
    parser.add_argument("--phase", choices=["reliability", "stress", "both", "custom"], default="both")
    parser.add_argument("--reuse", action="store_true", help="Reuse complete histories and only run missing/invalid ones.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", default=[str(seed) for seed in RELIABILITY_SEEDS])
    parser.add_argument("--update-probs", type=float, nargs="+", default=UPDATE_PROBS)
    parser.add_argument("--stress-seeds", nargs="+", default=[str(seed) for seed in STRESS_SEEDS])
    parser.add_argument("--stress-beta-init-ends", type=float, nargs="+", default=STRESS_BETA_INIT_ENDS)
    parser.add_argument("--stress-beta-finals", type=float, nargs="+", default=STRESS_BETA_FINALS)
    parser.add_argument("--batch-size", type=int, default=BASE["batch_size"], help="Custom phase batch size.")
    parser.add_argument("--ising-sweeps", type=int, default=BASE["ising_sweeps"], help="Custom phase Ising sweeps per update.")
    parser.add_argument("--lr", type=float, default=None, help="Optional custom phase learning rate override.")
    parser.add_argument("--beta-init-end", type=float, default=0.3, help="Custom phase scheduled beta_init endpoint.")
    parser.add_argument("--beta-final", type=float, default=10.0, help="Custom phase beta_final.")
    parser.add_argument(
        "--custom-experiment-dir",
        type=Path,
        default=None,
        help="Custom phase experiment directory. Defaults to outputs/experiments/<custom-name>.",
    )
    parser.add_argument(
        "--custom-report-dir",
        type=Path,
        default=None,
        help="Custom phase report directory. Defaults to outputs/consolidated/<custom-name>.",
    )
    parser.add_argument(
        "--custom-name",
        default=None,
        help="Custom phase name stem used for directories and run names.",
    )
    args = parser.parse_args()

    if args.phase in {"reliability", "both"}:
        seeds = _parse_ints(args.seeds)
        update_probs = sorted(dict.fromkeys(float(value) for value in args.update_probs))
        if 1.0 not in update_probs:
            raise ValueError("Reliability sweep must include update_prob=1.0")
        candidates = reliability_candidates(seeds, update_probs, epochs=args.epochs)
        rows, histories = run_candidates(candidates, reuse=args.reuse, dry_run=args.dry_run, max_runs=args.max_runs)
        if not args.dry_run:
            write_reliability_outputs(rows, histories)
            print(f"Wrote {RELIABILITY_REPORT_DIR / 'all_results.csv'}")
            print(f"Wrote {RELIABILITY_REPORT_DIR / 'reliability_summary.csv'}")

    if args.phase in {"stress", "both"}:
        seeds = _parse_ints(args.stress_seeds)
        candidates = stress_candidates(
            seeds,
            [float(value) for value in args.stress_beta_init_ends],
            [float(value) for value in args.stress_beta_finals],
            STRESS_UPDATE_PROBS,
            epochs=args.epochs,
        )
        rows, histories = run_candidates(candidates, reuse=args.reuse, dry_run=args.dry_run, max_runs=args.max_runs)
        if not args.dry_run:
            write_stress_outputs(rows, histories)
            print(f"Wrote {STRESS_REPORT_DIR / 'all_results.csv'}")
            print(f"Wrote {STRESS_REPORT_DIR / 'paired_delta.csv'}")

    if args.phase == "custom":
        seeds = _parse_ints(args.seeds)
        update_probs = sorted(dict.fromkeys(float(value) for value in args.update_probs))
        if 1.0 not in update_probs:
            raise ValueError("Custom reliability sweep must include update_prob=1.0")
        custom_name = args.custom_name or f"mnist_int8_update_prob_bs{args.batch_size}_s{args.ising_sweeps}"
        experiment_dir = args.custom_experiment_dir or Path("outputs/experiments") / custom_name
        report_dir = args.custom_report_dir or Path("outputs/consolidated") / custom_name
        candidates = custom_reliability_candidates(
            seeds,
            update_probs,
            epochs=args.epochs,
            batch_size=args.batch_size,
            ising_sweeps=args.ising_sweeps,
            output_dir=experiment_dir,
            name_prefix=custom_name,
            profile=custom_name,
            beta_init_end=args.beta_init_end,
            beta_final=args.beta_final,
            lr=args.lr,
        )
        rows, histories = run_candidates(candidates, reuse=args.reuse, dry_run=args.dry_run, max_runs=args.max_runs)
        if not args.dry_run:
            write_reliability_outputs_to(rows, histories, report_dir)
            print(f"Wrote {report_dir / 'all_results.csv'}")
            print(f"Wrote {report_dir / 'reliability_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

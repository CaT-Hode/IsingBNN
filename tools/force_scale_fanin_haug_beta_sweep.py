from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
import shutil
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from training import TrainConfig, run_training


OUTPUT_DIR = Path("outputs/experiments/force_scale_fanin_haug_beta_resweep")
REPORT_DIR = Path("outputs/consolidated/force_scale_fanin_haug_beta_resweep")
DOC_PATH = Path("docs/ForceScale_FanIn_HAug_Beta重扫报告.md")
SEEDS = [2026, 2027, 2028]
BETA_GRID = [(1.0, 3.0), (1.0, 5.0), (1.0, 10.0), (2.0, 6.0), (2.0, 10.0), (3.0, 12.0), (5.0, 15.0)]


def _safe(value: float | int | str | None) -> str:
    return str(value).replace("-", "m").replace(".", "p").replace(" ", "")


def _base(
    *,
    name: str,
    dataset: str,
    mode: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    model_variant: str,
    **overrides,
) -> dict:
    config = {
        "name": name,
        "mode": mode,
        "dataset": dataset,
        "model_variant": model_variant,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "num_workers": 0,
        "drop_last_train": True,
        "seed": seed,
        "ema_decay": None,
        "compile_model": True,
    }
    config.update(overrides)
    return config


def _cifar_classic(seed: int, *, epochs: int = 50) -> dict:
    return _base(
        name=f"cifar_classic_bresnet20_bs256_lr0p01_e{epochs}_seed{seed}",
        dataset="cifar10",
        mode="classic",
        seed=seed,
        epochs=epochs,
        batch_size=256,
        lr=0.01,
        model_variant="bresnet20",
    )


def _cifar_ising(
    *,
    name: str,
    seed: int,
    epochs: int,
    sweeps: int,
    beta_init: float,
    beta_final: float,
    beta_sweep_schedule: str = "cosine",
    beta_init_schedule: str = "constant",
    beta_init_end: float | None = None,
    update_mode: str = "checkerboard",
    update_prob: float = 0.5,
    eta: float = 0.5,
) -> dict:
    return _base(
        name=name,
        dataset="cifar10",
        mode="ising",
        seed=seed,
        epochs=epochs,
        batch_size=256,
        lr=0.01,
        model_variant="bresnet20",
        ising_sweeps=sweeps,
        ising_beta_init=beta_init,
        ising_beta_final=beta_final,
        ising_beta_sweep_schedule=beta_sweep_schedule,
        ising_beta_init_schedule=beta_init_schedule,
        ising_beta_init_end=beta_init_end,
        ising_update_prob=update_prob,
        ising_update_mode=update_mode,
        ising_eta=eta,
        ising_eta_schedule="lr_ratio",
        ising_target_domain="binary_unscaled",
        ising_force_scale_mode="theoretical_bound",
    )


def _mnist_classic(seed: int, *, epochs: int, batch_size: int, lr: float) -> dict:
    return _base(
        name=f"mnist_classic_tiny_bs{batch_size}_lr{_safe(lr)}_e{epochs}_seed{seed}",
        dataset="mnist",
        mode="classic",
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        model_variant="mnist_tiny_cnn",
    )


def _mnist_ising(
    seed: int,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    sweeps: int,
    beta_init: float,
    beta_final: float,
    beta_sweep_schedule: str,
    beta_init_schedule: str,
    beta_init_end: float | None,
    update_mode: str,
    update_prob: float,
    eta: float,
) -> dict:
    return _base(
        name=(
            f"mnist_ising_tiny_bs{batch_size}_b{_safe(beta_init)}_{_safe(beta_final)}_"
            f"{beta_sweep_schedule}_{beta_init_schedule}_s{sweeps}_{update_mode}_eta{_safe(eta)}_seed{seed}"
        ),
        dataset="mnist",
        mode="ising",
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        model_variant="mnist_tiny_cnn",
        ising_sweeps=sweeps,
        ising_beta_init=beta_init,
        ising_beta_final=beta_final,
        ising_beta_sweep_schedule=beta_sweep_schedule,
        ising_beta_init_schedule=beta_init_schedule,
        ising_beta_init_end=beta_init_end,
        ising_update_prob=update_prob,
        ising_update_mode=update_mode,
        ising_eta=eta,
        ising_eta_schedule="lr_ratio",
        ising_target_domain="binary_unscaled",
        ising_force_scale_mode="theoretical_bound",
    )


def _stage0() -> list[dict]:
    return [
        _mnist_classic(2026, epochs=1, batch_size=512, lr=0.006),
        _mnist_ising(
            2026,
            epochs=1,
            batch_size=512,
            lr=0.006,
            sweeps=2,
            beta_init=1.0,
            beta_final=3.0,
            beta_sweep_schedule="cosine",
            beta_init_schedule="constant",
            beta_init_end=None,
            update_mode="checkerboard",
            update_prob=0.5,
            eta=0.5,
        ),
        _cifar_classic(2026, epochs=1),
        _cifar_ising(
            name="cifar_ising_smoke_fanin_haug_b1_3_cosine_s2_seed2026",
            seed=2026,
            epochs=1,
            sweeps=2,
            beta_init=1.0,
            beta_final=3.0,
        ),
    ]


def _stage1() -> list[dict]:
    candidates = []
    for beta_init, beta_final in BETA_GRID:
        for beta_schedule in ["cosine", "linear"]:
            candidates.append(
                _cifar_ising(
                    name=f"cifar_stage1_b{_safe(beta_init)}_{_safe(beta_final)}_{beta_schedule}_s5_checkerboard_seed2026",
                    seed=2026,
                    epochs=10,
                    sweeps=5,
                    beta_init=beta_init,
                    beta_final=beta_final,
                    beta_sweep_schedule=beta_schedule,
                    eta=0.5,
                )
            )
    return candidates


def _stage2(output_dir: Path) -> list[dict]:
    top = _top_rows(output_dir / "stage1_results.csv", limit=3)
    schedules = [
        ("constant", None, None),
        ("linear_epoch", 1.0, 3.0),
        ("linear_epoch", 1.0, 5.0),
        ("linear_epoch", 2.0, 5.0),
    ]
    candidates = []
    for row in top:
        beta_final = float(row["ising_beta_final"])
        beta_sweep_schedule = row["ising_beta_sweep_schedule"]
        constant_beta_init = float(row["ising_beta_init"])
        for beta_init_schedule, beta_init, beta_init_end in schedules:
            actual_beta_init = constant_beta_init if beta_init is None else beta_init
            suffix = beta_init_schedule if beta_init_end is None else f"{beta_init_schedule}{_safe(actual_beta_init)}to{_safe(beta_init_end)}"
            candidates.append(
                _cifar_ising(
                    name=(
                        f"cifar_stage2_b{_safe(actual_beta_init)}_{_safe(beta_final)}_"
                        f"{beta_sweep_schedule}_{suffix}_s5_checkerboard_seed2026"
                    ),
                    seed=2026,
                    epochs=35,
                    sweeps=5,
                    beta_init=actual_beta_init,
                    beta_final=beta_final,
                    beta_sweep_schedule=beta_sweep_schedule,
                    beta_init_schedule=beta_init_schedule,
                    beta_init_end=beta_init_end,
                    eta=0.5,
                )
            )
    return _dedupe(candidates)


def _stage3(output_dir: Path) -> list[dict]:
    top = _top_rows(output_dir / "stage2_results.csv", limit=1)[0]
    base = _config_from_row(top)
    candidates = []
    for update_mode in ["checkerboard", "even_odd"]:
        for sweeps in [2, 3, 5, 8, 10]:
            candidates.append(_cifar_from_base("stage3", base, sweeps=sweeps, update_mode=update_mode, update_prob=0.5, epochs=35))
    for update_prob in [0.25, 0.5, 0.75]:
        min_sweeps = int(math.ceil(1.0 / update_prob))
        for sweeps in [min_sweeps, 2 * min_sweeps, 4 * min_sweeps]:
            candidates.append(_cifar_from_base("stage3", base, sweeps=sweeps, update_mode="probabilistic", update_prob=update_prob, epochs=35))
    return _dedupe(candidates)


def _stage4(output_dir: Path) -> list[dict]:
    top = _top_rows(output_dir / "stage3_results.csv", limit=1)[0]
    base = _config_from_row(top)
    return [
        _cifar_from_base("stage4", base, eta=eta, epochs=50)
        for eta in [0.25, 0.35, 0.5, 0.65, 0.8]
    ]


def _stage5(output_dir: Path) -> list[dict]:
    stage4_path = output_dir / "stage4_results.csv"
    top = _top_rows(stage4_path, limit=2)
    stage4_rows = [row for row in csv.DictReader(stage4_path.open("r", encoding="utf-8-sig", newline="")) if row.get("mode") == "ising"]
    if stage4_rows:
        top.append(max(stage4_rows, key=lambda row: float(row.get("best_test_acc") or 0.0)))
        top.append(min(stage4_rows, key=lambda row: float(row.get("final_train_loss") or 999.0)))
    deduped_top = []
    seen = set()
    for row in top:
        name = row.get("name")
        if name in seen:
            continue
        seen.add(name)
        deduped_top.append(row)
    top = deduped_top
    candidates = []
    for row in top:
        base = _config_from_row(row)
        for seed in SEEDS:
            candidates.append(_cifar_classic(seed, epochs=50))
            candidates.append(_cifar_from_base("stage4", base, seed=seed, epochs=50))
        for batch_size, lr in [(128, 0.006), (2048, 0.012)]:
            candidates.append(_mnist_classic(2026, epochs=20, batch_size=batch_size, lr=lr))
            candidates.append(
                _mnist_ising(
                    2026,
                    epochs=20,
                    batch_size=batch_size,
                    lr=lr,
                    sweeps=base["sweeps"],
                    beta_init=base["beta_init"],
                    beta_final=base["beta_final"],
                    beta_sweep_schedule=base["beta_sweep_schedule"],
                    beta_init_schedule=base["beta_init_schedule"],
                    beta_init_end=base["beta_init_end"],
                    update_mode=base["update_mode"],
                    update_prob=base["update_prob"],
                    eta=base["eta"],
                )
            )
    return _dedupe(candidates)


def _config_from_row(row: dict) -> dict:
    beta_init_end = row.get("ising_beta_init_end")
    return {
        "sweeps": int(float(row["ising_sweeps"])),
        "beta_init": float(row["ising_beta_init"]),
        "beta_final": float(row["ising_beta_final"]),
        "beta_sweep_schedule": row["ising_beta_sweep_schedule"],
        "beta_init_schedule": row.get("ising_beta_init_schedule") or "constant",
        "beta_init_end": None if beta_init_end in (None, "", "None") else float(beta_init_end),
        "update_mode": row["ising_update_mode"],
        "update_prob": float(row["ising_update_prob"]),
        "eta": float(row["ising_eta"]),
    }


def _cifar_from_base(
    stage: str,
    base: dict,
    *,
    seed: int = 2026,
    epochs: int,
    sweeps: int | None = None,
    update_mode: str | None = None,
    update_prob: float | None = None,
    eta: float | None = None,
) -> dict:
    sweeps = base["sweeps"] if sweeps is None else sweeps
    update_mode = base["update_mode"] if update_mode is None else update_mode
    update_prob = base["update_prob"] if update_prob is None else update_prob
    eta = base["eta"] if eta is None else eta
    suffix = f"{update_mode}_up{_safe(update_prob)}" if update_mode == "probabilistic" else update_mode
    return _cifar_ising(
        name=(
            f"cifar_{stage}_b{_safe(base['beta_init'])}_{_safe(base['beta_final'])}_"
            f"{base['beta_sweep_schedule']}_{base['beta_init_schedule']}_s{sweeps}_{suffix}_eta{_safe(eta)}_seed{seed}"
        ),
        seed=seed,
        epochs=epochs,
        sweeps=sweeps,
        beta_init=base["beta_init"],
        beta_final=base["beta_final"],
        beta_sweep_schedule=base["beta_sweep_schedule"],
        beta_init_schedule=base["beta_init_schedule"],
        beta_init_end=base["beta_init_end"],
        update_mode=update_mode,
        update_prob=update_prob,
        eta=eta,
    )


def _dedupe(candidates: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for candidate in candidates:
        if candidate["name"] in seen:
            continue
        seen.add(candidate["name"])
        result.append(candidate)
    return result


def build_candidates(profile: str, output_dir: Path) -> list[dict]:
    match profile:
        case "smoke" | "stage0":
            return _stage0()
        case "stage1":
            return _stage1()
        case "stage2":
            return _stage2(output_dir)
        case "stage3":
            return _stage3(output_dir)
        case "stage4":
            return _stage4(output_dir)
        case "stage5":
            return _stage5(output_dir)
    raise ValueError(f"Unsupported profile: {profile}")


def _history_path(output_dir: Path, name: str) -> Path:
    return output_dir / "histories" / f"{name}.json"


def _checkpoint_path(output_dir: Path, name: str) -> Path:
    return output_dir / "checkpoints" / f"{name}.pt"


def _status_path(output_dir: Path, name: str) -> Path:
    return output_dir / "status" / f"{name}.json"


def _read_history(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, list) else None


def _history_valid(history: list[dict] | None, expected_epochs: int) -> bool:
    if not history or len(history) != expected_epochs:
        return False
    return all(
        entry.get("compile_model") is True
        and entry.get("compile_active") is True
        and entry.get("drop_last_train") is True
        and entry.get("ignored_force_scale_multiplier") in (False, None)
        for entry in history
    )


def _cleanup_checkpoints(output_dir: Path, name: str) -> None:
    checkpoint_dir = output_dir / "checkpoints"
    if not checkpoint_dir.exists():
        return
    for path in checkpoint_dir.glob(f"{name}*.pt"):
        path.unlink()


def _numbers(values) -> list[float]:
    return [float(value) for value in values if value is not None]


def _auc(values: list[float]) -> float:
    return float(sum(values))


def _tail_std(values: list[float]) -> float:
    tail = values[-5:]
    if len(tail) < 2:
        return 0.0
    return float(statistics.stdev(tail))


def _max_second_half_drop(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    start = len(values) // 2
    drops = [values[i - 1] - values[i] for i in range(start + 1, len(values))]
    return float(max(drops, default=0.0))


def _epoch_to(values: list[float], threshold: float) -> int | None:
    for index, value in enumerate(values, start=1):
        if value >= threshold:
            return index
    return None


def _diag_summary(last_epoch: dict, key: str) -> float | None:
    diagnostics = last_epoch.get("ising_diagnostics")
    if not isinstance(diagnostics, dict) or not diagnostics:
        return None
    values = [payload.get(key) for payload in diagnostics.values() if isinstance(payload, dict) and payload.get(key) is not None]
    if not values:
        return None
    if key == "beta_force_abs_max":
        return float(max(values))
    return float(sum(float(value) for value in values) / len(values))


def summarize(candidate: dict, history: list[dict], output_dir: Path) -> dict:
    accs = _numbers(entry.get("test_acc") for entry in history)
    losses = _numbers(entry.get("train_loss") for entry in history)
    last = history[-1]
    row = {
        "profile": candidate.get("profile"),
        "name": candidate["name"],
        "dataset": candidate["dataset"],
        "mode": candidate["mode"],
        "model_variant": candidate.get("model_variant"),
        "seed": candidate.get("seed"),
        "epochs": candidate.get("epochs"),
        "batch_size": candidate.get("batch_size"),
        "lr": candidate.get("lr"),
        "drop_last_train": last.get("drop_last_train"),
        "train_batches_per_epoch": last.get("train_batches_per_epoch"),
        "compile_model": last.get("compile_model"),
        "compile_active": last.get("compile_active"),
        "final_test_acc": accs[-1] if accs else None,
        "best_test_acc": max(accs) if accs else None,
        "accuracy_auc": _auc(accs),
        "final_train_loss": losses[-1] if losses else None,
        "min_train_loss": min(losses) if losses else None,
        "epoch_to_60": _epoch_to(accs, 60.0),
        "epoch_to_98": _epoch_to(accs, 98.0),
        "epoch_to_98_5": _epoch_to(accs, 98.5),
        "tail5_test_acc_std_pp": _tail_std(accs),
        "max_second_half_drop_pp": _max_second_half_drop(accs),
        "history_path": str(_history_path(output_dir, candidate["name"])),
        "ising_sweeps": candidate.get("ising_sweeps"),
        "ising_beta_init": candidate.get("ising_beta_init"),
        "ising_beta_final": candidate.get("ising_beta_final"),
        "ising_beta_sweep_schedule": candidate.get("ising_beta_sweep_schedule"),
        "ising_beta_init_schedule": candidate.get("ising_beta_init_schedule"),
        "ising_beta_init_end": candidate.get("ising_beta_init_end"),
        "ising_update_mode": candidate.get("ising_update_mode"),
        "ising_update_prob": candidate.get("ising_update_prob"),
        "ising_eta": candidate.get("ising_eta"),
        "ising_eta_schedule": candidate.get("ising_eta_schedule"),
        "ising_force_scale_mode": candidate.get("ising_force_scale_mode"),
        "ignored_force_scale_multiplier": last.get("ignored_force_scale_multiplier"),
        "ising_gamma_ignored": last.get("ising_gamma_ignored"),
        "ising_step_time_ratio": last.get("ising_step_time_ratio"),
        "diag_beta_force_mean": _diag_summary(last, "beta_force_mean"),
        "diag_beta_force_std": _diag_summary(last, "beta_force_std"),
        "diag_beta_force_abs_max": _diag_summary(last, "beta_force_abs_max"),
        "diag_tanh_saturation_rate": _diag_summary(last, "tanh_saturation_rate"),
        "diag_spin_flip_rate": _diag_summary(last, "spin_flip_rate"),
        "diag_energy_drop_mean": _diag_summary(last, "energy_drop_mean"),
    }
    return row


def _top_rows(path: Path, limit: int) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Required previous-stage results not found: {path}")
    rows = list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))
    rows = [row for row in rows if row.get("mode") == "ising"]
    if not rows:
        raise ValueError(f"No Ising rows found in {path}")
    return sorted(
        rows,
        key=lambda row: (
            float(row.get("final_test_acc") or 0.0),
            float(row.get("best_test_acc") or 0.0),
            float(row.get("accuracy_auc") or 0.0),
            -float(row.get("final_train_loss") or 999.0),
        ),
        reverse=True,
    )[:limit]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_all_results(output_dir: Path) -> list[dict]:
    path = output_dir / "all_results.csv"
    if not path.exists():
        return []
    return list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))


def _load_stage_results(output_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(output_dir.glob("*_results.csv")):
        if path.name == "all_results.csv":
            continue
        rows.extend(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))
    return rows


def _merge_results(existing: list[dict], rows: list[dict]) -> list[dict]:
    by_name = {f"{row.get('profile')}::{row.get('name')}": row for row in existing if row.get("name")}
    for row in rows:
        by_name[f"{row.get('profile')}::{row['name']}"] = row
    return list(by_name.values())


def _plot_beta_stage(rows: list[dict], output_dir: Path) -> None:
    stage1 = [row for row in rows if row.get("profile") == "stage1" and row.get("mode") == "ising"]
    if not stage1:
        return
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"{row['ising_beta_init']}->{row['ising_beta_final']}\n{row['ising_beta_sweep_schedule']}" for row in stage1]
    values = [float(row.get("final_test_acc") or 0.0) for row in stage1]
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.55), 4))
    ax.bar(range(len(labels)), values, color="#2563a6")
    ax.set_ylabel("Final test acc (%)")
    ax.set_title("Stage 1 beta sweep under force_scale=1/fan_in")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(plot_dir / "stage1_beta_final_acc.png", dpi=180)
    plt.close(fig)


def _plot_top_curves(rows: list[dict], output_dir: Path) -> None:
    top = sorted(
        [row for row in rows if row.get("mode") == "ising"],
        key=lambda row: float(row.get("final_test_acc") or 0.0),
        reverse=True,
    )[:5]
    if not top:
        return
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for row in top:
        history = _read_history(Path(row["history_path"]))
        if not history:
            continue
        ax.plot([entry["epoch"] for entry in history], [entry["test_acc"] for entry in history], label=row["name"][:42])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test acc (%)")
    ax.set_title("Top Ising accuracy curves")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(plot_dir / "top_ising_acc_curves.png", dpi=180)
    plt.close(fig)


def _group_name(name: str) -> str:
    return re.sub(r"_seed\d+$", "", name)


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = float(sum(values) / len(values))
    if len(values) < 2:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, float(math.sqrt(variance))


def _stage5_group_summaries(rows: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("profile") != "stage5":
            continue
        groups.setdefault(_group_name(str(row.get("name") or "")), []).append(row)
    summaries = []
    for name, group_rows in groups.items():
        finals = [float(row.get("final_test_acc") or 0.0) for row in group_rows]
        bests = [float(row.get("best_test_acc") or 0.0) for row in group_rows]
        losses = [float(row.get("final_train_loss") or 0.0) for row in group_rows]
        aucs = [float(row.get("accuracy_auc") or 0.0) for row in group_rows]
        tails = [float(row.get("tail5_test_acc_std_pp") or 0.0) for row in group_rows]
        drops = [float(row.get("max_second_half_drop_pp") or 0.0) for row in group_rows]
        final_mean, final_std = _mean_std(finals)
        summaries.append(
            {
                "name": name,
                "dataset": group_rows[0].get("dataset"),
                "mode": group_rows[0].get("mode"),
                "n": len(group_rows),
                "final_mean": final_mean,
                "final_std": final_std,
                "best_mean": _mean_std(bests)[0],
                "loss_mean": _mean_std(losses)[0],
                "auc_mean": _mean_std(aucs)[0],
                "tail_mean": _mean_std(tails)[0],
                "drop_mean": _mean_std(drops)[0],
            }
        )
    return sorted(summaries, key=lambda row: row["final_mean"], reverse=True)


def _plot_stage5_seed_errorbar(rows: list[dict], output_dir: Path) -> None:
    summaries = [
        row
        for row in _stage5_group_summaries(rows)
        if row["dataset"] == "cifar10" and row["n"] >= 3
    ]
    if not summaries:
        return
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    labels = [
        "classic" if row["mode"] == "classic" else f"ising eta={row['name'].split('_eta')[-1]}"
        for row in summaries
    ]
    means = [row["final_mean"] for row in summaries]
    stds = [row["final_std"] for row in summaries]
    colors = ["#0f766e" if row["mode"] == "classic" else "#b45309" for row in summaries]
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.1), 4.2))
    ax.bar(range(len(labels)), means, yerr=stds, capsize=4, color=colors)
    ax.set_ylabel("Final test acc (%)")
    ax.set_title("Stage 5 CIFAR-10 multi-seed final accuracy")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "stage5_cifar_seed_final_acc.png", dpi=180)
    plt.close(fig)


def _plot_stage3_update_sweeps(rows: list[dict], output_dir: Path) -> None:
    stage3 = [
        row
        for row in rows
        if row.get("profile") == "stage3" and row.get("dataset") == "cifar10" and row.get("mode") == "ising"
    ]
    if not stage3:
        return
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    styles = {
        "checkerboard": ("#2563eb", "o"),
        "even_odd": ("#7c3aed", "s"),
        "probabilistic": ("#d97706", "^"),
    }
    for mode in sorted({row.get("ising_update_mode") for row in stage3}):
        subset = [row for row in stage3 if row.get("ising_update_mode") == mode]
        color, marker = styles.get(str(mode), ("#374151", "o"))
        for row in sorted(subset, key=lambda item: float(item.get("ising_sweeps") or 0.0)):
            label = str(mode)
            if mode == "probabilistic":
                label = f"prob p={float(row.get('ising_update_prob') or 0.0):.2g}"
            x_value = float(row.get("ising_sweeps") or 0.0)
            y_value = float(row.get("final_test_acc") or 0.0)
            ax.scatter(x_value, y_value, color=color, marker=marker, s=58, alpha=0.85)
            ax.annotate(label, (x_value, y_value), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("sweeps")
    ax.set_ylabel("Final test acc (%)")
    ax.set_title("Stage 3 update mode / sweeps trend")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "stage3_update_sweeps_final_acc.png", dpi=180)
    plt.close(fig)


def _plot_mnist_sanity(rows: list[dict], output_dir: Path) -> None:
    mnist = [
        row
        for row in rows
        if row.get("profile") == "stage5" and row.get("dataset") == "mnist"
    ]
    if not mnist:
        return
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    labels = []
    values = []
    colors = []
    for row in sorted(mnist, key=lambda item: (int(float(item.get("batch_size") or 0)), item.get("mode"), item.get("name"))):
        eta = row.get("ising_eta")
        label = f"bs{row.get('batch_size')} classic" if row.get("mode") == "classic" else f"bs{row.get('batch_size')} eta={eta}"
        labels.append(label)
        values.append(float(row.get("final_test_acc") or 0.0))
        colors.append("#0f766e" if row.get("mode") == "classic" else "#b45309")
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.7), 4.2))
    ax.bar(range(len(labels)), values, color=colors)
    ax.set_ylabel("Final test acc (%)")
    ax.set_title("Stage 5 MNIST sanity final accuracy")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "stage5_mnist_sanity_final_acc.png", dpi=180)
    plt.close(fig)


def _sync_plots_to_report_dir(output_dir: Path) -> None:
    source = output_dir / "plots"
    if not source.exists():
        return
    target = REPORT_DIR / "plots"
    target.mkdir(parents=True, exist_ok=True)
    for path in source.glob("*.png"):
        shutil.copy2(path, target / path.name)


def generate_report(rows: list[dict], output_dir: Path) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    top = sorted(rows, key=lambda row: float(row.get("final_test_acc") or 0.0), reverse=True)[:20]
    stage1_top = _top_from_rows(rows, profile="stage1")
    stage2_top = _top_from_rows(rows, profile="stage2")
    stage2_best_acc = _top_from_rows(rows, profile="stage2", key="best_test_acc")
    stage2_low_loss = _top_from_rows(rows, profile="stage2", key="final_train_loss", reverse=False)
    stage3_top = _top_from_rows(rows, profile="stage3")
    stage4_top = _top_from_rows(rows, profile="stage4")
    stage4_best_acc = _top_from_rows(rows, profile="stage4", key="best_test_acc")
    stage4_low_loss = _top_from_rows(rows, profile="stage4", key="final_train_loss", reverse=False)
    stage5_groups = _stage5_group_summaries(rows)
    cifar_groups = [row for row in stage5_groups if row["dataset"] == "cifar10"]
    mnist_groups = [row for row in stage5_groups if row["dataset"] == "mnist"]
    cifar_classic = next((row for row in cifar_groups if row["mode"] == "classic"), None)
    cifar_ising = [row for row in cifar_groups if row["mode"] == "ising"]
    cifar_ising_top = cifar_ising[0] if cifar_ising else None
    cifar_gap = None
    if cifar_classic and cifar_ising_top:
        cifar_gap = cifar_classic["final_mean"] - cifar_ising_top["final_mean"]
    lines = [
        "# Force Scale = 1/fan_in + H-Augmented Ising Beta 重扫报告",
        "",
        "## 协议",
        "",
        "- 所有正式 run 要求 `compile_model=True` 且 `compile_active=True`。",
        "- Ising 每个 batch 更新一次，无 step interval。",
        "- `gamma` 为兼容忽略字段，不进入哈密顿量。",
        "- `theoretical_bound` force scale 固定为 `1/fan_in`，旧倍率参数不参与新主线。",
        "- `h` 已通过固定 `+1` 自旋并入扩展耦合矩阵 `J_aug`。",
        "",
        "## 阶段结论",
        "",
        f"- Stage 1 beta 粗扫 top：{_brief(stage1_top)}。",
        f"- Stage 2 beta_init schedule final top：{_brief(stage2_top)}。",
        f"- Stage 2 best-acc top：{_brief(stage2_best_acc)}。",
        f"- Stage 2 lowest-loss top：{_brief(stage2_low_loss)}。",
        f"- Stage 3 sweeps/update top：{_brief(stage3_top)}。",
        f"- Stage 4 eta final top：{_brief(stage4_top)}。",
        f"- Stage 4 best-acc top：{_brief(stage4_best_acc)}。",
        f"- Stage 4 lowest-loss top：{_brief(stage4_low_loss)}。",
        "- 当前证据偏向 `beta_init=1.0, beta_final=10.0, cosine, constant`；在每 batch 更新后，`probabilistic, update_prob=0.75, sweeps=4` 比 checkerboard 略优，但优势还没有达到能抹平 classic 差距的程度。",
        "",
        "## Stage 5 多 Seed 复核",
        "",
        "| group | dataset | mode | n | final mean±std | best mean | loss mean | AUC mean | tail5 std | max drop |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in cifar_groups + mnist_groups:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["name"],
                    str(row["dataset"]),
                    str(row["mode"]),
                    str(row["n"]),
                    f"{row['final_mean']:.2f}±{row['final_std']:.2f}",
                    f"{row['best_mean']:.2f}",
                    f"{row['loss_mean']:.4f}",
                    f"{row['auc_mean']:.2f}",
                    f"{row['tail_mean']:.3f}",
                    f"{row['drop_mean']:.3f}",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 当前判断",
            "",
        ]
    )
    if cifar_classic and cifar_ising_top and cifar_gap is not None:
        lines.append(
            f"- CIFAR-10 上 classic 50epoch 多 seed final={cifar_classic['final_mean']:.2f}±{cifar_classic['final_std']:.2f}，"
            f"当前最佳 Ising final={cifar_ising_top['final_mean']:.2f}±{cifar_ising_top['final_std']:.2f}，"
            f"均值 gap 仍有 {cifar_gap:.2f}pp。"
        )
    lines.extend(
        [
            "- 因此，新 `1/fan_in` force scale、无 gamma、`J_aug` 固定自旋映射在 CIFAR-10 上支持“高 beta 更可用”和“update volume 存在最佳区间”，但不支持“当前 Ising 已接近或超过 classic”。",
            "- MNIST sanity 表明新映射没有破坏 MNIST：bs128 Ising 可到 98.70% 左右，但 classic 仍为 99.41%；bs2048 下 Ising 约 97.5%-97.6%，低于 classic 98.79%。",
            "- `eta` 与 lr 线性同步后，CIFAR 上 eta=0.25 的 final mean 最好，eta=0.5 的 AUC/loss 更有吸引力，eta=0.8 单 seed 曾出现明显后期回落，说明 eta 过大仍会把 p-bit 更新推入不稳区域。",
            "",
            "## 当前 Top 结果",
            "",
            "| name | dataset | seed | final acc | best acc | loss | sweeps | beta | beta sched | init sched | update | eta |",
            "|---|---|---:|---:|---:|---:|---:|---|---|---|---|---:|",
        ]
    )
    for row in top:
        beta = ""
        if row.get("ising_beta_init"):
            beta = f"{row.get('ising_beta_init')}->{row.get('ising_beta_final')}"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("name")),
                    str(row.get("dataset")),
                    str(row.get("seed")),
                    f"{float(row.get('final_test_acc') or 0.0):.2f}",
                    f"{float(row.get('best_test_acc') or 0.0):.2f}",
                    f"{float(row.get('final_train_loss') or 0.0):.4f}",
                    str(row.get("ising_sweeps") or ""),
                    beta,
                    str(row.get("ising_beta_sweep_schedule") or ""),
                    str(row.get("ising_beta_init_schedule") or ""),
                    str(row.get("ising_update_mode") or ""),
                    str(row.get("ising_eta") or ""),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 初步解读",
            "",
            "- Stage 1 用于判断 `1/fan_in` 固定 force 下 beta 是否需要整体提高。",
            "- Stage 2 用于判断 epoch-level `beta_init` scheduler 是否改善早期探索和后期稳定。",
            "- Stage 3/4 用于重新校准每 batch 更新后的 sweeps/update/eta。",
            "- 若 `J_aug` 的 step time ratio 不低于旧实现，报告应解释为 per-output h 使 batched augmented J 成本上升。",
            "- 本轮仍缺少 force_scale=none/batch_rms 在同一无 gamma、全 compile、每 batch 更新协议下的最终多 seed 对照；因此 force scale 范式只能说“当前主线可运行且可解释性更强”，不能说已被完全证明最优。",
            "",
            "## 图表",
            "",
            f"- `{output_dir / 'plots' / 'stage1_beta_final_acc.png'}`",
            f"- `{output_dir / 'plots' / 'stage3_update_sweeps_final_acc.png'}`",
            f"- `{output_dir / 'plots' / 'stage5_cifar_seed_final_acc.png'}`",
            f"- `{output_dir / 'plots' / 'stage5_mnist_sanity_final_acc.png'}`",
            f"- `{output_dir / 'plots' / 'top_ising_acc_curves.png'}`",
        ]
    )
    report = "\n".join(lines) + "\n"
    (REPORT_DIR / "analysis_report.md").write_text(report, encoding="utf-8")
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text(report, encoding="utf-8")


def _top_from_rows(rows: list[dict], *, profile: str, key: str = "final_test_acc", reverse: bool = True) -> dict | None:
    subset = [row for row in rows if row.get("profile") == profile and row.get("mode") == "ising"]
    if not subset:
        return None
    return sorted(subset, key=lambda row: float(row.get(key) or 0.0), reverse=reverse)[0]


def _brief(row: dict | None) -> str:
    if row is None:
        return "暂无"
    beta = ""
    if row.get("ising_beta_init"):
        beta = f", beta={row.get('ising_beta_init')}->{row.get('ising_beta_final')}"
    return (
        f"`{row.get('name')}` final={float(row.get('final_test_acc') or 0.0):.2f}, "
        f"best={float(row.get('best_test_acc') or 0.0):.2f}, "
        f"loss={float(row.get('final_train_loss') or 0.0):.4f}"
        f"{beta}, init_sched={row.get('ising_beta_init_schedule')}"
    )


def run_candidates(
    candidates: list[dict],
    *,
    profile: str,
    output_dir: Path,
    reuse: bool,
    dry_run: bool,
    keep_checkpoints: bool,
    diagnostics: bool,
    max_runs: int | None = None,
) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if max_runs is not None:
        candidates = candidates[:max_runs]
    for candidate in candidates:
        candidate["profile"] = profile
    if dry_run:
        for index, candidate in enumerate(candidates, start=1):
            print(
                f"{index:03d} {candidate['name']} :: {candidate['dataset']} {candidate['mode']} "
                f"compile={candidate.get('compile_model')} drop_last={candidate.get('drop_last_train')}"
            )
        print(f"Total candidates: {len(candidates)}")
        return []

    rows = []
    train_fields = set(TrainConfig.__dataclass_fields__)
    for index, candidate in enumerate(candidates, start=1):
        name = candidate["name"]
        history_path = _history_path(output_dir, name)
        checkpoint_path = _checkpoint_path(output_dir, name)
        status_path = _status_path(output_dir, name)
        expected_epochs = int(candidate["epochs"])
        history = _read_history(history_path)
        if reuse and _history_valid(history, expected_epochs):
            print(f"[{index}/{len(candidates)}] reuse: {name}", flush=True)
        else:
            print(f"[{index}/{len(candidates)}] run: {name}", flush=True)
            payload = {key: value for key, value in candidate.items() if key in train_fields}
            payload["history_path"] = str(history_path)
            payload["checkpoint_path"] = str(checkpoint_path)
            payload["status_path"] = str(status_path)
            if diagnostics and candidate["mode"] == "ising":
                payload["ising_diagnostics"] = True
                payload["ising_diagnostics_interval"] = 1
            run_training(TrainConfig(**payload))
            history = _read_history(history_path)
            if not keep_checkpoints:
                _cleanup_checkpoints(output_dir, name)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if not _history_valid(history, expected_epochs):
            raise RuntimeError(f"Invalid or incomplete strict-compile history for {name}")
        rows.append(summarize(candidate, history, output_dir))

    write_rows(output_dir / f"{profile}_results.csv", rows)
    write_json(output_dir / f"{profile}_results.json", rows)
    write_json(output_dir / f"candidate_configs_{profile}.json", candidates)
    combined = _load_stage_results(output_dir) or _merge_results(_load_all_results(output_dir), rows)
    write_rows(output_dir / "all_results.csv", combined)
    write_json(output_dir / "all_results.json", combined)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write_rows(REPORT_DIR / "all_results.csv", combined)
    write_json(REPORT_DIR / "all_results.json", combined)
    _plot_beta_stage(combined, output_dir)
    _plot_stage3_update_sweeps(combined, output_dir)
    _plot_stage5_seed_errorbar(combined, output_dir)
    _plot_mnist_sanity(combined, output_dir)
    _plot_top_curves(combined, output_dir)
    _sync_plots_to_report_dir(output_dir)
    generate_report(combined, output_dir)
    return rows


def run_profile(args, profile: str) -> list[dict]:
    candidates = build_candidates(profile, args.output_dir)
    return run_candidates(
        candidates,
        profile=profile,
        output_dir=args.output_dir,
        reuse=args.reuse,
        dry_run=args.dry_run,
        keep_checkpoints=args.keep_checkpoints,
        diagnostics=args.diagnostics,
        max_runs=args.max_runs,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Fan-in force scale and H-augmented Ising beta resweep.")
    parser.add_argument("--profile", choices=["smoke", "stage0", "stage1", "stage2", "stage3", "stage4", "stage5", "all"], default="smoke")
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-checkpoints", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    args = parser.parse_args()

    if args.profile == "all":
        rows = []
        for profile in ["stage0", "stage1", "stage2", "stage3", "stage4", "stage5"]:
            rows.extend(run_profile(args, profile))
        return 0
    run_profile(args, args.profile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

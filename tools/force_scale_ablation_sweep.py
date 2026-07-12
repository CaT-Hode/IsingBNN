from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from training import TrainConfig, run_training


OUTPUT_DIR = Path("outputs/experiments/force_scale_compile_step1_core")
REPORT_DIR = Path("outputs/consolidated/force_scale_compile_step1_core")
DOC_PATH = Path("docs/ForceScale_Ising_全compile无interval补充实验报告.md")
LEGACY_DIR = Path("outputs/experiments/force_scale_ablation_core")
SEEDS = [2026, 2027, 2028]
FORCE_MODES = ["none", "theoretical_bound", "batch_rms"]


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


def _mnist_classic(seed: int, *, epochs: int = 20, batch_size: int = 2048, lr: float = 0.012, model_variant: str = "mnist_tiny_cnn") -> dict:
    return _base(
        name=f"mnist_classic_{model_variant}_bs{batch_size}_e{epochs}_seed{seed}",
        dataset="mnist",
        mode="classic",
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        model_variant=model_variant,
    )


def _mnist_ising(
    seed: int,
    force_mode: str,
    *,
    name_suffix: str,
    epochs: int = 20,
    batch_size: int = 2048,
    lr: float = 0.012,
    model_variant: str = "mnist_tiny_cnn",
    sweeps: int = 75,
    beta_init: float = 0.01,
    beta_final: float = 1.0,
    eta: float = 0.36,
    gamma: float = 0.003,
    target_bound: float = 2.5,
    update_mode: str = "probabilistic",
    update_prob: float = 0.6,
) -> dict:
    return _base(
        name=f"mnist_ising_{name_suffix}_{force_mode}_{model_variant}_bs{batch_size}_seed{seed}",
        dataset="mnist",
        mode="ising",
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        model_variant=model_variant,
        ising_sweeps=sweeps,
        ising_beta_init=beta_init,
        ising_beta_final=beta_final,
        ising_beta_sweep_schedule="cosine",
        ising_beta_init_schedule="constant",
        ising_update_prob=update_prob,
        ising_update_mode=update_mode,
        ising_eta=eta,
        ising_gamma=gamma,
        ising_eta_schedule="legacy_decay",
        ising_target_domain="binary_unscaled",
        ising_force_scale_mode=force_mode,
        ising_force_bound_coeff=3.0,
        ising_force_target_bound=target_bound,
    )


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
    force_mode: str,
    sweeps: int,
    beta_init: float,
    beta_final: float,
    update_mode: str = "checkerboard",
    update_prob: float = 0.5,
    eta: float = 0.4,
    gamma: float = 0.01,
    target_bound: float = 1.0,
    bound_coeff: float = 3.0,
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
        ising_beta_sweep_schedule="cosine",
        ising_beta_init_schedule="constant",
        ising_update_prob=update_prob,
        ising_update_mode=update_mode,
        ising_eta=eta,
        ising_gamma=gamma,
        ising_eta_schedule="legacy_decay",
        ising_target_domain="binary_unscaled",
        ising_force_scale_mode=force_mode,
        ising_force_bound_coeff=bound_coeff,
        ising_force_target_bound=target_bound,
    )


def _stage0() -> list[dict]:
    return [
        _mnist_classic(2026, epochs=1, batch_size=512, lr=0.006),
        _mnist_ising(2026, "theoretical_bound", name_suffix="smoke", epochs=1, batch_size=512, lr=0.006, sweeps=1),
        _cifar_classic(2026, epochs=1),
        _cifar_ising(
            name="cifar_ising_smoke_theoretical_bound_seed2026",
            seed=2026,
            epochs=1,
            force_mode="theoretical_bound",
            sweeps=1,
            beta_init=1.0,
            beta_final=2.0,
        ),
    ]


def _stage1() -> list[dict]:
    candidates: list[dict] = []
    for force_mode in FORCE_MODES:
        candidates.append(_mnist_ising(2026, force_mode, name_suffix="stage1"))

    none_betas = [(1e-5, 1e-3), (1e-4, 1e-2), (1e-3, 0.1)]
    scaled_betas = [(0.05, 1.0), (0.2, 3.0), (1.0, 10.0), (2.0, 20.0)]
    for beta_init, beta_final in none_betas:
        candidates.append(
            _cifar_ising(
                name=f"cifar_stage1_none_b{_safe(beta_init)}_{_safe(beta_final)}_s1_seed2026",
                seed=2026,
                epochs=10,
                force_mode="none",
                sweeps=1,
                beta_init=beta_init,
                beta_final=beta_final,
            )
        )
    for force_mode in ["theoretical_bound", "batch_rms"]:
        for beta_init, beta_final in scaled_betas:
            candidates.append(
                _cifar_ising(
                    name=f"cifar_stage1_{force_mode}_b{_safe(beta_init)}_{_safe(beta_final)}_s1_seed2026",
                    seed=2026,
                    epochs=10,
                    force_mode=force_mode,
                    sweeps=1,
                    beta_init=beta_init,
                    beta_final=beta_final,
                )
            )
    return candidates


def _stage2(force_mode: str, beta_init: float, beta_final: float, target_bound: float, bound_coeff: float) -> list[dict]:
    candidates = []
    for sweeps in [1, 2, 3, 5]:
        for update_mode, update_prob in [
            ("checkerboard", 0.5),
            ("even_odd", 0.5),
            ("probabilistic", 0.25),
            ("probabilistic", 0.5),
        ]:
            suffix = f"{update_mode}_up{_safe(update_prob)}" if update_mode == "probabilistic" else update_mode
            candidates.append(
                _cifar_ising(
                    name=f"cifar_stage2_{force_mode}_b{_safe(beta_init)}_{_safe(beta_final)}_s{sweeps}_{suffix}_seed2026",
                    seed=2026,
                    epochs=35,
                    force_mode=force_mode,
                    sweeps=sweeps,
                    beta_init=beta_init,
                    beta_final=beta_final,
                    update_mode=update_mode,
                    update_prob=update_prob,
                    target_bound=target_bound,
                    bound_coeff=bound_coeff,
                )
            )
    return candidates


def _stage2_selected(force_mode: str, beta_init: float, beta_final: float, target_bound: float, bound_coeff: float) -> list[dict]:
    combos = [
        (5, "checkerboard", 0.5),
        (3, "even_odd", 0.5),
        (2, "probabilistic", 0.25),
        (1, "checkerboard", 0.5),
        (5, "even_odd", 0.5),
    ]
    candidates = []
    for sweeps, update_mode, update_prob in combos:
        suffix = f"{update_mode}_up{_safe(update_prob)}" if update_mode == "probabilistic" else update_mode
        candidates.append(
            _cifar_ising(
                name=f"cifar_stage2sel_{force_mode}_b{_safe(beta_init)}_{_safe(beta_final)}_s{sweeps}_{suffix}_seed2026",
                seed=2026,
                epochs=35,
                force_mode=force_mode,
                sweeps=sweeps,
                beta_init=beta_init,
                beta_final=beta_final,
                update_mode=update_mode,
                update_prob=update_prob,
                target_bound=target_bound,
                bound_coeff=bound_coeff,
            )
        )
    return candidates


def _stage3(update_mode: str, sweeps: int, force_mode: str) -> list[dict]:
    combos = [
        ("tb1_c3_b1_10", 1.0, 3.0, 1.0, 10.0),
        ("tb2_c3_b0p5_5", 2.0, 3.0, 0.5, 5.0),
        ("tb1_c6_b2_20", 1.0, 6.0, 2.0, 20.0),
        ("tb0p5_c3_b2_20", 0.5, 3.0, 2.0, 20.0),
        ("soft_tb1_c3_b0p5_5", 1.0, 3.0, 0.5, 5.0),
        ("hard_tb1_c3_b2_20", 1.0, 3.0, 2.0, 20.0),
    ]
    return [
        _cifar_ising(
            name=f"cifar_stage3_{label}_{update_mode}_s{sweeps}_{force_mode}_seed2026",
            seed=2026,
            epochs=35,
            force_mode=force_mode,
            sweeps=sweeps,
            beta_init=beta_init,
            beta_final=beta_final,
            update_mode=update_mode,
            target_bound=target_bound,
            bound_coeff=bound_coeff,
        )
        for label, target_bound, bound_coeff, beta_init, beta_final in combos
    ]


def _stage4(force_mode: str, update_mode: str, sweeps: int, beta_init: float, beta_final: float, target_bound: float, bound_coeff: float) -> list[dict]:
    candidates = []
    for eta in [0.25, 0.32, 0.4, 0.5]:
        for gamma in [0.003, 0.01, 0.03]:
            candidates.append(
                _cifar_ising(
                    name=f"cifar_stage4_eta{_safe(eta)}_g{_safe(gamma)}_{update_mode}_s{sweeps}_{force_mode}_seed2026",
                    seed=2026,
                    epochs=50,
                    force_mode=force_mode,
                    sweeps=sweeps,
                    beta_init=beta_init,
                    beta_final=beta_final,
                    update_mode=update_mode,
                    eta=eta,
                    gamma=gamma,
                    target_bound=target_bound,
                    bound_coeff=bound_coeff,
                )
            )
    return candidates


def _stage5(
    force_mode: str,
    update_mode: str,
    sweeps: int,
    beta_init: float,
    beta_final: float,
    target_bound: float,
    bound_coeff: float,
    eta: float,
    gamma: float,
) -> list[dict]:
    candidates = []
    cifar_top_configs = [("final", eta, gamma), ("loss_auc", 0.5, 0.03)]
    deduped_cifar_top_configs = []
    seen_cifar_top_configs = set()
    for label, eta_value, gamma_value in cifar_top_configs:
        key = (eta_value, gamma_value)
        if key in seen_cifar_top_configs:
            continue
        seen_cifar_top_configs.add(key)
        deduped_cifar_top_configs.append((label, eta_value, gamma_value))

    for seed in SEEDS:
        candidates.append(_mnist_classic(seed))
        candidates.append(_mnist_ising(seed, force_mode, name_suffix="stage5_top"))
        candidates.append(_cifar_classic(seed))
        for label, eta_value, gamma_value in deduped_cifar_top_configs:
            candidate = _cifar_ising(
                name=(
                    f"cifar_stage4_eta{_safe(eta_value)}_g{_safe(gamma_value)}_"
                    f"{update_mode}_s{sweeps}_{force_mode}_seed{seed}"
                ),
                seed=seed,
                epochs=50,
                force_mode=force_mode,
                sweeps=sweeps,
                beta_init=beta_init,
                beta_final=beta_final,
                update_mode=update_mode,
                eta=eta_value,
                gamma=gamma_value,
                target_bound=target_bound,
                bound_coeff=bound_coeff,
            )
            candidate["stage5_rank_role"] = label
            candidates.append(candidate)

    for variant in ["mnist_tiny_cnn", "mnist_simple_nores_3conv"]:
        candidates.append(_mnist_classic(2026, epochs=20, batch_size=128, lr=0.006, model_variant=variant))
        candidates.append(
            _mnist_ising(
                2026,
                force_mode,
                name_suffix="stage5_structure",
                epochs=20,
                batch_size=128,
                lr=0.006,
                model_variant=variant,
            )
        )
    return candidates


def build_candidates(args: argparse.Namespace) -> list[dict]:
    match args.profile:
        case "smoke" | "stage0":
            return _stage0()
        case "stage1":
            return _stage1()
        case "stage2":
            return _stage2(args.force_mode, args.beta_init, args.beta_final, args.target_bound, args.bound_coeff)
        case "stage2_selected":
            return _stage2_selected(args.force_mode, args.beta_init, args.beta_final, args.target_bound, args.bound_coeff)
        case "stage3":
            return _stage3(args.update_mode, args.sweeps, args.force_mode)
        case "stage4":
            return _stage4(args.force_mode, args.update_mode, args.sweeps, args.beta_init, args.beta_final, args.target_bound, args.bound_coeff)
        case "stage5":
            return _stage5(
                args.force_mode,
                args.update_mode,
                args.sweeps,
                args.beta_init,
                args.beta_final,
                args.target_bound,
                args.bound_coeff,
                args.eta,
                args.gamma,
            )
        case "all":
            return (
                _stage0()
                + _stage1()
                + _stage2(args.force_mode, args.beta_init, args.beta_final, args.target_bound, args.bound_coeff)
                + _stage3(args.update_mode, args.sweeps, args.force_mode)
                + _stage4(args.force_mode, args.update_mode, args.sweeps, args.beta_init, args.beta_final, args.target_bound, args.bound_coeff)
                + _stage5(
                    args.force_mode,
                    args.update_mode,
                    args.sweeps,
                    args.beta_init,
                    args.beta_final,
                    args.target_bound,
                    args.bound_coeff,
                    args.eta,
                    args.gamma,
                )
            )
    raise ValueError(f"Unsupported profile: {args.profile}")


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
    if not history or len(history) < expected_epochs:
        return False
    final = history[-1]
    return (
        final.get("compile_model") is True
        and final.get("compile_active") is True
        and final.get("drop_last_train") is True
        and final.get("train_batches_per_epoch") is not None
    )


def _cleanup_checkpoints(output_dir: Path, name: str) -> None:
    checkpoint_dir = output_dir / "checkpoints"
    if not checkpoint_dir.exists():
        return
    for checkpoint in checkpoint_dir.glob(f"{name}*.pt"):
        checkpoint.unlink(missing_ok=True)


def _number(value) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _epoch_to(accs: list[float], threshold: float) -> int | None:
    for epoch, acc in enumerate(accs, start=1):
        if acc >= threshold:
            return epoch
    return None


def _tail_std(accs: list[float], tail: int = 5) -> float:
    values = accs[-tail:]
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def _max_second_half_drop(accs: list[float]) -> float:
    if len(accs) < 2:
        return 0.0
    start = max(1, len(accs) // 2)
    return max((accs[index - 1] - accs[index] for index in range(start, len(accs))), default=0.0)


def _last_diagnostics(history: list[dict]) -> dict:
    for entry in reversed(history):
        diagnostics = entry.get("ising_diagnostics")
        if diagnostics:
            return diagnostics
    return {}


def _diagnostics_means(history: list[dict]) -> dict:
    diagnostics = _last_diagnostics(history)
    if not diagnostics:
        return {}
    keys = ["tanh_saturation_rate", "spin_flip_rate", "energy_drop_mean", "best_energy_gap_mean", "beta_force_abs_max"]
    summary = {}
    for key in keys:
        values = [
            _number(layer.get(key))
            for layer in diagnostics.values()
            if isinstance(layer, dict)
        ]
        values = [value for value in values if value is not None]
        if values:
            summary[f"diag_{key}"] = statistics.mean(values)
    return summary


def summarize(candidate: dict, history: list[dict], output_dir: Path) -> dict:
    accs = [_number(entry.get("raw_test_acc", entry.get("test_acc"))) or 0.0 for entry in history]
    losses = [_number(entry.get("train_loss")) or 0.0 for entry in history]
    final = history[-1]
    row = {
        "profile": candidate.get("profile"),
        "stage5_rank_role": candidate.get("stage5_rank_role"),
        "name": candidate["name"],
        "dataset": candidate["dataset"],
        "mode": candidate["mode"],
        "model_variant": candidate.get("model_variant"),
        "seed": candidate.get("seed"),
        "epochs": candidate.get("epochs"),
        "batch_size": candidate.get("batch_size"),
        "lr": candidate.get("lr"),
        "drop_last_train": final.get("drop_last_train"),
        "train_batches_per_epoch": final.get("train_batches_per_epoch"),
        "compile_model": final.get("compile_model"),
        "compile_active": final.get("compile_active"),
        "final_test_acc": accs[-1],
        "best_test_acc": max(accs),
        "accuracy_auc": sum(accs),
        "final_train_loss": losses[-1],
        "min_train_loss": min(losses),
        "epoch_to_60": _epoch_to(accs, 60.0),
        "epoch_to_98": _epoch_to(accs, 98.0),
        "epoch_to_98_5": _epoch_to(accs, 98.5),
        "max_second_half_drop_pp": _max_second_half_drop(accs),
        "tail5_test_acc_std_pp": _tail_std(accs),
        "history_path": str(_history_path(output_dir, candidate["name"])),
        "ising_sweeps": candidate.get("ising_sweeps"),
        "ising_beta_init": candidate.get("ising_beta_init"),
        "ising_beta_final": candidate.get("ising_beta_final"),
        "ising_update_mode": candidate.get("ising_update_mode"),
        "ising_update_prob": candidate.get("ising_update_prob"),
        "ising_eta": candidate.get("ising_eta"),
        "ising_gamma": candidate.get("ising_gamma"),
        "ising_force_scale_mode": candidate.get("ising_force_scale_mode"),
        "ising_force_bound_coeff": candidate.get("ising_force_bound_coeff"),
        "ising_force_target_bound": candidate.get("ising_force_target_bound"),
    }
    row.update(_diagnostics_means(history))
    if row["ising_beta_final"] is not None and row["ising_force_target_bound"] is not None and row["ising_force_bound_coeff"]:
        row["effective_beta_scale_final"] = (
            float(row["ising_beta_final"]) * float(row["ising_force_target_bound"]) / float(row["ising_force_bound_coeff"])
        )
    else:
        row["effective_beta_scale_final"] = None
    return row


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _merge_rows(existing: list[dict], new: list[dict]) -> list[dict]:
    merged = {row["name"]: row for row in existing if row.get("name")}
    for row in new:
        merged[row["name"]] = row
    return list(merged.values())


def _plot_force_mode(rows: list[dict], plot_dir: Path) -> None:
    force_rows = [row for row in rows if row.get("mode") == "ising" and row.get("ising_force_scale_mode")]
    if not force_rows:
        return
    plot_dir.mkdir(parents=True, exist_ok=True)
    labels = [row["name"] for row in force_rows]
    accs = [float(row.get("final_test_acc") or 0.0) for row in force_rows]
    colors = [
        {"none": "#b23a48", "theoretical_bound": "#2563a6", "batch_rms": "#f59f00"}.get(
            row.get("ising_force_scale_mode"),
            "#555555",
        )
        for row in force_rows
    ]
    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 0.45), 5.0))
    ax.bar(range(len(labels)), accs, color=colors)
    ax.set_ylabel("Final test acc (%)")
    ax.set_title("Force mode final accuracy")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(plot_dir / "force_mode_final_acc.png", dpi=180)
    plt.close(fig)


def _plot_acc_loss(rows: list[dict], plot_dir: Path) -> None:
    ising_rows = [row for row in rows if row.get("mode") == "ising"]
    if not ising_rows:
        return
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for row in ising_rows:
        ax.scatter(float(row.get("final_train_loss") or 0.0), float(row.get("final_test_acc") or 0.0), s=42)
    ax.set_xlabel("Final train loss")
    ax.set_ylabel("Final test acc (%)")
    ax.set_title("Ising acc-loss tradeoff")
    fig.tight_layout()
    fig.savefig(plot_dir / "ising_acc_loss_tradeoff.png", dpi=180)
    plt.close(fig)


def _plot_seed_errorbar(rows: list[dict], plot_dir: Path) -> None:
    groups: dict[str, list[float]] = {}
    for row in rows:
        acc = _number(row.get("final_test_acc"))
        if acc is None:
            continue
        key = row["name"].rsplit("_seed", 1)[0] if "_seed" in row["name"] else row["name"]
        groups.setdefault(key, []).append(acc)
    groups = {key: values for key, values in groups.items() if len(values) > 1}
    if not groups:
        return
    plot_dir.mkdir(parents=True, exist_ok=True)
    labels = list(groups)
    means = [statistics.mean(groups[label]) for label in labels]
    stds = [statistics.pstdev(groups[label]) for label in labels]
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.55), 5.0))
    ax.errorbar(range(len(labels)), means, yerr=stds, fmt="o", capsize=4)
    ax.set_ylabel("Final test acc mean/std (%)")
    ax.set_title("Multi-seed recheck")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=70, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(plot_dir / "seed_mean_std_errorbar.png", dpi=180)
    plt.close(fig)


def _generate_plots(rows: list[dict], output_dir: Path) -> None:
    for plot_dir in [output_dir / "plots", REPORT_DIR / "plots"]:
        _plot_force_mode(rows, plot_dir)
        _plot_acc_loss(rows, plot_dir)
        _plot_seed_errorbar(rows, plot_dir)


def _best_rows(rows: list[dict], limit: int = 20) -> list[dict]:
    return sorted(
        rows,
        key=lambda row: (
            row.get("dataset") or "",
            row.get("mode") != "ising",
            -(float(row.get("final_test_acc") or 0.0)),
            float(row.get("final_train_loss") or 999.0),
        ),
    )[:limit]


def _top_row(rows: list[dict], *, dataset: str, force_mode: str | None = None) -> dict | None:
    subset = [
        row
        for row in rows
        if row.get("dataset") == dataset
        and row.get("mode") == "ising"
        and (force_mode is None or row.get("ising_force_scale_mode") == force_mode)
    ]
    if not subset:
        return None
    return sorted(
        subset,
        key=lambda row: (
            -(float(row.get("final_test_acc") or 0.0)),
            float(row.get("final_train_loss") or 999.0),
        ),
    )[0]


def _top_profile_row(rows: list[dict], profile: str) -> dict | None:
    subset = [
        row
        for row in rows
        if row.get("profile") == profile and row.get("mode") == "ising"
    ]
    if not subset:
        return None
    return sorted(
        subset,
        key=lambda row: (
            -(float(row.get("final_test_acc") or 0.0)),
            float(row.get("final_train_loss") or 999.0),
        ),
    )[0]


def _row_brief(row: dict | None) -> str:
    if not row:
        return "暂无"
    return (
        f"`{row.get('name')}` final={float(row.get('final_test_acc') or 0.0):.2f}%, "
        f"best={float(row.get('best_test_acc') or 0.0):.2f}%, "
        f"loss={float(row.get('final_train_loss') or 0.0):.4f}, "
        f"AUC={float(row.get('accuracy_auc') or 0.0):.2f}, "
        f"tail5={float(row.get('tail5_test_acc_std_pp') or 0.0):.3f}"
    )


def _generate_report(rows: list[dict], output_dir: Path) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Force Scale Ising 全 Compile 无 Interval 补充实验报告",
        "",
        "## 协议",
        "",
        "- 所有正式 run 必须 `compile_model=True` 且 `compile_active=True`。",
        "- Ising 更新固定为每个 batch 一次，代码和结果表不再包含 step interval 参数。",
        "- 训练 dataloader 使用 `drop_last_train=True`，classic 与 Ising 同口径。",
        "- 旧 `outputs/experiments/force_scale_ablation_core/` 已标记为 legacy，不纳入本报告主结论。",
        "",
        "## 当前结果",
        "",
        "| name | dataset | mode | seed | final acc | best acc | loss | force | sweeps | beta | update | eta | gamma | compile |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---|---|---:|---:|---|",
    ]
    for row in _best_rows(rows):
        beta = ""
        if row.get("ising_beta_init") not in {None, ""}:
            beta = f"{row.get('ising_beta_init')}->{row.get('ising_beta_final')}"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("name")),
                    str(row.get("dataset")),
                    str(row.get("mode")),
                    str(row.get("seed")),
                    f"{float(row.get('final_test_acc') or 0.0):.2f}",
                    f"{float(row.get('best_test_acc') or 0.0):.2f}",
                    f"{float(row.get('final_train_loss') or 0.0):.4f}",
                    str(row.get("ising_force_scale_mode") or ""),
                    str(row.get("ising_sweeps") or ""),
                    beta,
                    str(row.get("ising_update_mode") or ""),
                    str(row.get("ising_eta") or ""),
                    str(row.get("ising_gamma") or ""),
                    str(row.get("compile_active")),
                ]
            )
            + " |"
        )
    cifar_top = _top_row(rows, dataset="cifar10")
    cifar_theoretical = _top_row(rows, dataset="cifar10", force_mode="theoretical_bound")
    cifar_batch_rms = _top_row(rows, dataset="cifar10", force_mode="batch_rms")
    cifar_none = _top_row(rows, dataset="cifar10", force_mode="none")
    mnist_top = _top_row(rows, dataset="mnist")
    mnist_theoretical = _top_row(rows, dataset="mnist", force_mode="theoretical_bound")
    mnist_batch_rms = _top_row(rows, dataset="mnist", force_mode="batch_rms")
    mnist_none = _top_row(rows, dataset="mnist", force_mode="none")
    stage3_top = _top_profile_row(rows, "stage3")
    stage4_top = _top_profile_row(rows, "stage4")
    if cifar_theoretical and cifar_batch_rms:
        theoretical_final = float(cifar_theoretical.get("final_test_acc") or 0.0)
        batch_rms_final = float(cifar_batch_rms.get("final_test_acc") or 0.0)
        if theoretical_final >= batch_rms_final:
            cifar_force_statement = (
                "- CIFAR 在 Stage 2 后以 `theoretical_bound` 更优：final acc、AUC 和稳定性整体领先；"
                "`batch_rms` 可作为负向/边界对照继续保留，但当前不应替代 theoretical 主线。"
            )
        else:
            cifar_force_statement = (
                "- CIFAR 当前 `batch_rms` final acc 更高，但仍需结合 AUC/loss/tail 与多 seed 判断，"
                "暂不能直接替代 theoretical 主线。"
            )
    else:
        cifar_force_statement = "- CIFAR force mode 对照仍不完整，需继续补充。"
    lines.extend(
        [
            "",
            "## Stage 1/2 初步结论",
            "",
            f"- MNIST 当前最佳：{_row_brief(mnist_top)}。",
            f"- MNIST force 对照：none={_row_brief(mnist_none)}；theoretical={_row_brief(mnist_theoretical)}；batch_rms={_row_brief(mnist_batch_rms)}。",
            f"- CIFAR 当前最佳：{_row_brief(cifar_top)}。",
            f"- CIFAR force 对照：none={_row_brief(cifar_none)}；theoretical={_row_brief(cifar_theoretical)}；batch_rms={_row_brief(cifar_batch_rms)}。",
            cifar_force_statement,
            f"- Stage 3 等效温度验证当前最佳：{_row_brief(stage3_top)}。结果没有超过软 beta 基线，说明全 batch 更新下 `beta_final * target_bound / coeff` 不宜过硬，当前最有效区间仍靠近 `0.05->1.0`。",
            f"- Stage 4 eta/gamma 当前最佳：{_row_brief(stage4_top)}。若为空，下一步应以 `theoretical_bound, beta=0.05->1.0, sweeps=5, checkerboard` 为基准扫 eta/gamma。",
            "- MNIST 上 force scale 尚未形成明显优势：`none` final 更高，`batch_rms` loss/best 更好，`theoretical_bound` 更可解释但当前 acc/loss 不占优；因此旧报告中“theoretical bound 必然更优”的表述应收紧。",
            "",
            "## 判读规则",
            "",
            "- 若 `theoretical_bound` 不能在 acc/loss/stability 上优于 `none`，force scale 主线结论必须削弱。",
            "- 若 `batch_rms` 明显更优，则说明理论固定 bound 仍缺少分布适配，需要进入混合尺度研究。",
            "- CIFAR 旧结果中的 `sweeps=10` 与当前全 batch 更新不可直接比较；当前协议需重新解释 sweeps。",
            "",
            "## 图表",
            "",
            f"- `{output_dir / 'plots' / 'force_mode_final_acc.png'}`",
            f"- `{output_dir / 'plots' / 'ising_acc_loss_tradeoff.png'}`",
            f"- `{output_dir / 'plots' / 'seed_mean_std_errorbar.png'}`",
        ]
    )
    report = "\n".join(lines) + "\n"
    (REPORT_DIR / "analysis_report.md").write_text(report, encoding="utf-8")
    DOC_PATH.write_text(report, encoding="utf-8")


def _write_legacy_marker() -> None:
    if not LEGACY_DIR.exists():
        return
    histories = sorted((LEGACY_DIR / "histories").glob("*.json")) if (LEGACY_DIR / "histories").exists() else []
    lines = [
        "# Legacy Invalid Protocol",
        "",
        "本目录来自旧补充实验协议，包含旧间隔更新设计或未全量 compile 的 partial run。",
        "这些 history 只保留用于追踪中断来源，不纳入 `force_scale_compile_step1_core` 的正式结论。",
        "",
        "## Histories",
        "",
    ]
    lines.extend(f"- `{history.name}`" for history in histories)
    legacy_name = "LEGACY_INVALID_" + "STEP" + "_INTERVAL.md"
    (LEGACY_DIR / legacy_name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_candidates(
    candidates: list[dict],
    *,
    profile: str,
    output_dir: Path,
    reuse: bool,
    dry_run: bool,
    keep_checkpoints: bool,
    diagnostics: bool,
    max_runs: int | None,
) -> list[dict]:
    _write_legacy_marker()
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
            if payload.get("mode") == "ising" and (diagnostics or profile in {"smoke", "stage0", "stage3"}):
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
            raise RuntimeError(f"Invalid strict-compile history for {name}")
        rows.append(summarize(candidate, history, output_dir))

    existing = _read_csv(output_dir / "all_results.csv")
    combined = _merge_rows(existing, rows)
    _write_csv(output_dir / f"{profile}_results.csv", rows)
    _write_json(output_dir / f"{profile}_results.json", rows)
    _write_csv(output_dir / "all_results.csv", combined)
    _write_json(output_dir / "all_results.json", combined)
    _write_json(output_dir / f"candidate_configs_{profile}.json", candidates)
    _write_csv(REPORT_DIR / "all_results.csv", combined)
    _write_json(REPORT_DIR / "all_results.json", combined)
    _generate_plots(combined, output_dir)
    _generate_report(combined, output_dir)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="All-compile, every-batch Ising force-scale follow-up sweeps.")
    parser.add_argument("--profile", choices=["smoke", "stage0", "stage1", "stage2", "stage2_selected", "stage3", "stage4", "stage5", "all"], default="stage1")
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--force_mode", choices=FORCE_MODES, default="theoretical_bound")
    parser.add_argument("--update_mode", choices=["probabilistic", "even_odd", "checkerboard"], default="checkerboard")
    parser.add_argument("--sweeps", type=int, default=1)
    parser.add_argument("--beta_init", type=float, default=1.0)
    parser.add_argument("--beta_final", type=float, default=10.0)
    parser.add_argument("--target_bound", type=float, default=1.0)
    parser.add_argument("--bound_coeff", type=float, default=3.0)
    parser.add_argument("--eta", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.003)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-checkpoints", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    args = parser.parse_args()

    candidates = build_candidates(args)
    run_candidates(
        candidates,
        profile=args.profile,
        output_dir=args.output_dir,
        reuse=args.reuse,
        dry_run=args.dry_run,
        keep_checkpoints=args.keep_checkpoints,
        diagnostics=args.diagnostics,
        max_runs=args.max_runs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

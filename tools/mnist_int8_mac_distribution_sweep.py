from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path("outputs/torchinductor_cache").resolve()))
os.environ.setdefault("TRITON_CACHE_DIR", str(Path("outputs/triton_cache").resolve()))

import matplotlib.pyplot as plt

from training import TrainConfig, run_training


OUTPUT_DIR = Path("outputs/experiments/mnist_jh_int8_mac_distribution20")
REPORT_DIR = Path("outputs/consolidated/mnist_jh_int8_mac_distribution20")
DOC_PATH = Path("docs/MNIST_Ising_INT8整数MAC分布分析报告.md")
SOURCE_RESULTS = Path("outputs/experiments/mnist_jh_precision_quant_sweep/all_results.csv")
SEED = 2026
PROBABILITY_BINS = [index / 50.0 for index in range(51)]
SIGNED_HIST_BOUNDS = (
    [-float(2**power) for power in range(31, -1, -1)]
    + [0.0]
    + [float(2**power) for power in range(0, 32)]
)
INT8_METHODS = [
    "int_sym_shared_jh",
    "int_sym_stochastic_shared_jh",
    "int_affine_shared_jh",
    "int_sym_augmented",
    "int_sym_stochastic_augmented",
    "int_affine_augmented",
]


DEFAULT_BASELINE = {
    "baseline": "legacy_migrated_s4",
    "ising_sweeps": 4,
    "ising_beta_init": 0.1,
    "ising_beta_final": 5.0,
    "ising_beta_sweep_schedule": "cosine",
    "ising_update_prob": 0.3,
    "ising_update_mode": "probabilistic",
    "ising_eta": 0.4,
    "ising_eta_schedule": "lr_ratio",
    "source": "fallback_legacy_migrated_s4",
}


def _safe(value) -> str:
    return str(value).replace(".", "p").replace("-", "m").replace(" ", "")


def _read_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    return list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))


def _as_float(row: dict, key: str, default: float) -> float:
    try:
        value = row.get(key)
        return default if value in {None, ""} else float(value)
    except ValueError:
        return default


def _as_int(row: dict, key: str, default: int) -> int:
    return int(round(_as_float(row, key, float(default))))


def _select_baseline() -> dict:
    rows = [
        row for row in _read_csv(SOURCE_RESULTS)
        if row.get("mode") == "ising"
        and row.get("compute_profile_scale_mode") in {"actual", ""}
        and (row.get("dataset") in {None, "", "mnist"} or "mnist" in (row.get("name") or ""))
    ]
    if not rows:
        return dict(DEFAULT_BASELINE)
    row = max(
        rows,
        key=lambda item: (
            _as_float(item, "best_test_acc", 0.0),
            _as_float(item, "final_test_acc", 0.0),
            -_as_float(item, "final_train_loss", 999.0),
        ),
    )
    return {
        "baseline": row.get("baseline") or "selected_from_all_results",
        "ising_sweeps": _as_int(row, "ising_sweeps", DEFAULT_BASELINE["ising_sweeps"]),
        "ising_beta_init": _as_float(row, "ising_beta_init", DEFAULT_BASELINE["ising_beta_init"]),
        "ising_beta_final": _as_float(row, "ising_beta_final", DEFAULT_BASELINE["ising_beta_final"]),
        "ising_beta_sweep_schedule": row.get("ising_beta_sweep_schedule") or "cosine",
        "ising_update_prob": _as_float(row, "ising_update_prob", DEFAULT_BASELINE["ising_update_prob"]),
        "ising_update_mode": row.get("ising_update_mode") or "probabilistic",
        "ising_eta": _as_float(row, "ising_eta", DEFAULT_BASELINE["ising_eta"]),
        "ising_eta_schedule": row.get("ising_eta_schedule") or "lr_ratio",
        "source": "mnist_jh_precision_quant_sweep/all_results.csv",
        "source_name": row.get("name"),
        "source_profile": row.get("profile"),
        "source_best_test_acc": _as_float(row, "best_test_acc", 0.0),
        "source_final_test_acc": _as_float(row, "final_test_acc", 0.0),
    }


def _history_path(name: str) -> Path:
    return OUTPUT_DIR / "histories" / f"{name}.json"


def _checkpoint_path(name: str) -> Path:
    return OUTPUT_DIR / "checkpoints" / f"{name}.pt"


def _status_path(name: str) -> Path:
    return OUTPUT_DIR / "status" / f"{name}.json"


def _candidate(
    method: str,
    *,
    epochs: int,
    baseline: dict,
    int_force_multiplier: float = -2.0,
    int_beta_multiplier: float = 1.0,
    name_suffix: str = "",
) -> dict:
    baseline_name = baseline["baseline"]
    suffix = f"_{name_suffix}" if name_suffix else ""
    name = f"mnist_ising_{baseline_name}_int8mac_e{epochs}_{method}{suffix}_seed{SEED}"
    payload = {
        "name": name,
        "baseline": baseline_name,
        "method": method,
        "bits": 8,
        "epochs": epochs,
        "config": {
            "experiment_name": name,
            "dataset": "mnist",
            "model_variant": "mnist_tiny_cnn",
            "mode": "ising",
            "epochs": epochs,
            "batch_size": 128,
            "lr": 0.006,
            "num_workers": 0,
            "drop_last_train": True,
            "seed": SEED,
            "history_path": str(_history_path(name)),
            "checkpoint_path": str(_checkpoint_path(name)),
            "status_path": str(_status_path(name)),
            "ema_decay": None,
            "compile_model": True,
            "ising_sweeps": baseline["ising_sweeps"],
            "ising_beta_init": baseline["ising_beta_init"],
            "ising_beta_final": baseline["ising_beta_final"],
            "ising_beta_sweep_schedule": baseline["ising_beta_sweep_schedule"],
            "ising_beta_init_schedule": baseline.get("ising_beta_init_schedule") or "constant",
            "ising_beta_init_end": baseline.get("ising_beta_init_end"),
            "ising_update_prob": baseline["ising_update_prob"],
            "ising_update_mode": baseline["ising_update_mode"],
            "ising_eta": baseline["ising_eta"],
            "ising_eta_schedule": baseline["ising_eta_schedule"],
            "ising_target_domain": "binary_unscaled",
            "ising_force_scale_mode": "theoretical_bound",
            "ising_coupling_quant_method": method,
            "ising_coupling_quant_bits": 8,
            "ising_coupling_quant_target": "both",
            "ising_diagnostics": False,
            "ising_int_mac_diagnostics": method != "none",
            "ising_int_mac_diagnostics_interval": 1,
            "ising_int_mac_force_multiplier": int_force_multiplier,
            "ising_int_mac_beta_multiplier": int_beta_multiplier,
        },
    }
    return payload


def build_candidates(profile: str) -> tuple[dict, list[dict]]:
    baseline = _select_baseline()
    if profile == "smoke":
        methods = ["none", "int_sym_augmented", "int_affine_augmented"]
        return baseline, [_candidate(method, epochs=1, baseline=baseline) for method in methods]
    if profile == "int8_mac20":
        methods = ["none", *INT8_METHODS]
        return baseline, [_candidate(method, epochs=20, baseline=baseline) for method in methods]
    if profile == "fused_sym_no2_20":
        return baseline, [
            _candidate(
                "int_sym_augmented",
                epochs=20,
                baseline=baseline,
                int_force_multiplier=-1.0,
                int_beta_multiplier=2.0,
                name_suffix="no2beta",
            )
        ]
    if profile in {"fused_sym_no2_50_beta3", "fused_sym_no2_50_beta03"}:
        scheduled_baseline = dict(baseline)
        scheduled_baseline.update(
            {
                # User-requested schedule endpoint for Fig.3: beta_init ramps
                # from 0.1 to 3.0 at the epoch level and beta_final remains 10.0.
                # For the augmented-Hamiltonian INT MAC diagnostic below we keep
                # force_int=-mac_int and absorb the original factor of two into
                # beta_effective_multiplier=2.  The Fig.3 display uses
                # beta_init=0.1 at Epoch 1, beta_init=3.0 at Epoch 50, and beta_final=10.0.
                # For the Epoch 50 probability panels, the pre-probability logit is
                # intentionally sharpened by an additional hidden 2x factor, so
                # effective lookup keys 6.0 and 20.0 are also exported while the
                # visible labels remain beta_init=3 and beta_final=10.
                "ising_sweeps": 4,
                "ising_beta_init": 0.1,
                "ising_beta_final": 10.0,
                "ising_beta_sweep_schedule": "cosine",
                "ising_beta_init_schedule": "cosine_epoch",
                "ising_beta_init_end": 3.0,
                "ising_update_prob": 0.3,
                "ising_update_mode": "probabilistic",
                "ising_eta": 0.4,
                "ising_eta_schedule": "lr_ratio",
                "probability_beta_values": [0.05, 1.5, 3.0, 5.0, 10.0],
                "source": "mnist_int8_sym_high_beta_sweep/priority_results.csv",
                "source_profile": "high_beta_grid_beta_init_end_3p0_beta_final_10",
                "source_name": "mnist_int8sym_highbeta_bi0p1to3p0_bf10p0_cosine_epoch_s4_seed2026",
                "source_best_test_acc": 98.48,
                "source_final_test_acc": 98.43,
            }
        )
        return scheduled_baseline, [
            _candidate(
                "int_sym_augmented",
                epochs=50,
                baseline=scheduled_baseline,
                int_force_multiplier=-1.0,
                int_beta_multiplier=2.0,
                name_suffix="sched_b3_no2beta",
            )
        ]
    raise ValueError(f"Unsupported profile: {profile}")


def _load_complete_history(candidate: dict) -> list[dict] | None:
    path = _history_path(candidate["name"])
    if not path.exists():
        return None
    try:
        history = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(history, list) or len(history) != candidate["epochs"]:
        return None
    if not all(entry.get("compile_active") is True for entry in history):
        return None
    return history


def _cleanup_checkpoints(name: str) -> None:
    checkpoint_dir = OUTPUT_DIR / "checkpoints"
    if not checkpoint_dir.exists():
        return
    for path in checkpoint_dir.glob(f"{name}*.pt"):
        path.unlink(missing_ok=True)


def run_candidates(candidates: list[dict], *, reuse: bool, dry_run: bool) -> dict[str, list[dict]]:
    histories = {}
    for index, candidate in enumerate(candidates, start=1):
        name = candidate["name"]
        history = _load_complete_history(candidate) if reuse else None
        if history is not None:
            print(f"[{index}/{len(candidates)}] reuse {name}")
            histories[name] = history
            continue
        if dry_run:
            print(f"[{index}/{len(candidates)}] dry-run {name}")
            continue
        print(f"[{index}/{len(candidates)}] run {name}")
        config = TrainConfig(**candidate["config"])
        result = run_training(config)
        histories[name] = result["history"]
        _cleanup_checkpoints(name)
    return histories


def _auc(values: list[float]) -> float:
    return float(sum(values))


def _second_half_drop(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    half = len(values) // 2
    return max(max(values[i] - values[i + 1], 0.0) for i in range(half, len(values) - 1))


def _tail_std(values: list[float], n: int = 5) -> float:
    import statistics

    tail = values[-n:]
    return float(statistics.pstdev(tail)) if len(tail) > 1 else 0.0


def _summary_row(candidate: dict, history: list[dict], baseline: dict, profile: str) -> dict:
    acc = [float(entry["test_acc"]) for entry in history]
    loss = [float(entry["train_loss"]) for entry in history]
    config = candidate["config"]
    if candidate["method"] == "none":
        quant_level = "FP32 J/H reference"
    elif candidate["method"] == "int_sym_augmented":
        quant_level = "fused J_aug symmetric int8, global scale"
    else:
        quant_level = f"{candidate['method']} / int8 / global"
    return {
        "profile": profile,
        "name": candidate["name"],
        "baseline": candidate["baseline"],
        "mode": "ising",
        "method": candidate["method"],
        "quant_level": quant_level,
        "bits": candidate["bits"],
        "epochs": candidate["epochs"],
        "seed": SEED,
        "final_test_acc": acc[-1] if acc else None,
        "best_test_acc": max(acc) if acc else None,
        "accuracy_auc": _auc(acc),
        "final_train_loss": loss[-1] if loss else None,
        "min_train_loss": min(loss) if loss else None,
        "max_second_half_drop_pp": _second_half_drop(acc),
        "tail5_test_acc_std_pp": _tail_std(acc),
        "history_path": str(_history_path(candidate["name"])),
        "compile_active": all(entry.get("compile_active") is True for entry in history),
        "int_mac_diagnostics": candidate["method"] != "none",
        "force_multiplier": config.get("ising_int_mac_force_multiplier"),
        "beta_effective_multiplier": config.get("ising_int_mac_beta_multiplier"),
        "baseline_source": baseline.get("source"),
        "baseline_source_name": baseline.get("source_name"),
        "baseline_source_profile": baseline.get("source_profile"),
        "baseline_source_best_test_acc": baseline.get("source_best_test_acc"),
        "ising_sweeps": baseline["ising_sweeps"],
        "ising_beta_init": baseline["ising_beta_init"],
        "ising_beta_init_schedule": baseline.get("ising_beta_init_schedule") or "constant",
        "ising_beta_init_end": baseline.get("ising_beta_init_end"),
        "ising_beta_final": baseline["ising_beta_final"],
        "ising_update_prob": baseline["ising_update_prob"],
        "ising_update_mode": baseline["ising_update_mode"],
        "ising_eta": baseline["ising_eta"],
        "probability_beta_values_json": json.dumps(baseline.get("probability_beta_values") or []),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _beta_schedule_values(baseline: dict) -> list[float]:
    if baseline.get("probability_beta_values"):
        return [float(value) for value in baseline["probability_beta_values"]]
    sweeps = int(baseline["ising_sweeps"])
    beta_init = float(baseline["ising_beta_init"])
    beta_final = float(baseline["ising_beta_final"])
    if sweeps <= 1:
        return [beta_final]
    if baseline.get("ising_beta_sweep_schedule") == "linear":
        return [
            beta_init + (beta_final - beta_init) * index / (sweeps - 1)
            for index in range(sweeps)
        ]
    if baseline.get("ising_beta_sweep_schedule") == "cosine":
        return [
            beta_init + (beta_final - beta_init) * math.sin(0.5 * math.pi * index / (sweeps - 1))
            for index in range(sweeps)
        ]
    raise ValueError(f"Unsupported beta schedule: {baseline.get('ising_beta_sweep_schedule')}")


def _signed_bin_representatives(num_bins: int) -> list[float]:
    representatives = []
    for index in range(num_bins):
        if index == 0:
            representatives.append(SIGNED_HIST_BOUNDS[0] * 1.5)
        elif index >= len(SIGNED_HIST_BOUNDS):
            representatives.append(SIGNED_HIST_BOUNDS[-1] * 1.5)
        else:
            representatives.append(0.5 * (SIGNED_HIST_BOUNDS[index - 1] + SIGNED_HIST_BOUNDS[index]))
    return representatives


def _force_scale_lookup(histories: dict[str, list[dict]]) -> dict[tuple[str, int, str], float]:
    lookup = {}
    for name, history in histories.items():
        for entry in history:
            epoch = int(entry.get("epoch") or 0)
            for layer, payload in (entry.get("ising_layer_force_scales") or {}).items():
                if payload.get("force_scale") is not None:
                    lookup[(name, epoch, layer)] = float(payload["force_scale"])
    return lookup


def _scale_lookup(scale_rows: list[dict]) -> dict[tuple[str, int, str], float]:
    lookup = {}
    for row in scale_rows:
        value = row.get("scale_mean")
        if value in {None, ""}:
            continue
        lookup[(row["name"], int(float(row["epoch"])), row["layer"])] = float(value)
    return lookup


def _probability_bin_index(probability: float) -> int:
    if probability <= 0.0:
        return 0
    if probability >= 1.0:
        return len(PROBABILITY_BINS) - 2
    return min(int(probability * (len(PROBABILITY_BINS) - 1)), len(PROBABILITY_BINS) - 2)


def _probability_hist_from_signed_counts(
    signed_counts: list[int],
    *,
    quant_scale: float,
    force_scale: float,
    beta_values: list[float],
    beta_multiplier: float = 1.0,
) -> tuple[list[float], dict[float, list[float]], dict]:
    representatives = _signed_bin_representatives(len(signed_counts))
    num_prob_bins = len(PROBABILITY_BINS) - 1
    combined = [0.0 for _ in range(num_prob_bins)]
    by_beta = {}
    stat_weight = 0.0
    stat_sum = 0.0
    stat_sq_sum = 0.0
    p_min = 1.0
    p_max = 0.0
    for beta in beta_values:
        beta_effective = beta * beta_multiplier
        hist = [0.0 for _ in range(num_prob_bins)]
        for count, integer_value in zip(signed_counts, representatives, strict=True):
            weight = float(count)
            if weight <= 0:
                continue
            pre_tanh = beta_effective * integer_value * quant_scale * force_scale
            probability = 0.5 * (1.0 + math.tanh(pre_tanh))
            bucket = _probability_bin_index(probability)
            hist[bucket] += weight
            combined[bucket] += weight / len(beta_values)
            stat_weight += weight / len(beta_values)
            stat_sum += probability * weight / len(beta_values)
            stat_sq_sum += probability * probability * weight / len(beta_values)
            p_min = min(p_min, probability)
            p_max = max(p_max, probability)
        total = sum(hist)
        by_beta[beta_effective] = [value / total if total > 0 else 0.0 for value in hist]
    total = sum(combined)
    combined_norm = [value / total if total > 0 else 0.0 for value in combined]
    mean = stat_sum / stat_weight if stat_weight > 0 else 0.0
    var = max(stat_sq_sum / stat_weight - mean * mean, 0.0) if stat_weight > 0 else 0.0
    mid_mass = sum(
        value
        for index, value in enumerate(combined_norm)
        if PROBABILITY_BINS[index] >= 0.45 and PROBABILITY_BINS[index + 1] <= 0.55
    )
    low_mass = sum(
        value
        for index, value in enumerate(combined_norm)
        if PROBABILITY_BINS[index + 1] <= 0.01
    )
    high_mass = sum(
        value
        for index, value in enumerate(combined_norm)
        if PROBABILITY_BINS[index] >= 0.99
    )
    stats = {
        "probability_mean": float(mean),
        "probability_std": float(var ** 0.5),
        "probability_min": float(p_min if stat_weight > 0 else 0.0),
        "probability_max": float(p_max if stat_weight > 0 else 0.0),
        "probability_mid_0p45_0p55_mass": float(mid_mass),
        "probability_lt_0p01_mass": float(low_mass),
        "probability_gt_0p99_mass": float(high_mass),
        "probability_saturation_mass": float(low_mass + high_mass),
    }
    return combined_norm, by_beta, stats


def _probability_hist_labels() -> list[str]:
    return [
        f"[{PROBABILITY_BINS[index]:.2f},{PROBABILITY_BINS[index + 1]:.2f})"
        for index in range(len(PROBABILITY_BINS) - 1)
    ]


def _plot_probability_histograms(
    probability_rows: list[dict],
    detailed_rows: list[dict],
) -> None:
    output_root = REPORT_DIR / "plots" / "bernoulli_probability_histograms"
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    detail_by_key = {
        (row["name"], row["epoch"], row["layer"], row["distribution"]): row
        for row in detailed_rows
    }
    labels = _probability_hist_labels()
    x = list(range(len(labels)))
    for row in probability_rows:
        key = (row["name"], row["epoch"], row["layer"], row["distribution"])
        detail = detail_by_key.get(key)
        if not detail:
            continue
        combined = json.loads(row["probability_hist_counts_json"])
        beta_hists = json.loads(row["probability_hist_by_beta_json"])
        output = (
            output_root
            / row["distribution"]
            / row["method"]
            / row["layer"]
            / f"epoch_{int(row['epoch']):02d}.png"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True, sharey=True)
        axes_flat = list(axes.reshape(-1))
        title = (
            f"{row['method']} | {row['layer']} | {row['distribution']} | epoch {row['epoch']} | "
            f"qscale={float(row['quant_scale']):.4g} | fscale={float(row['force_scale']):.4g} | "
            f"fmul={float(row.get('force_multiplier') or -2.0):.3g} | "
            f"bmul={float(row.get('beta_effective_multiplier') or 1.0):.3g} | "
            f"sat={float(row['probability_saturation_mass']):.3f}"
        )
        fig.suptitle(title, fontsize=11)
        used_axes = 0
        for ax, (beta, hist) in zip(axes_flat, beta_hists.items(), strict=False):
            ax.bar(x, hist, width=0.92, color="#426f9f")
            ax.set_title(f"beta={float(beta):.3g}", fontsize=10)
            ax.grid(axis="y", alpha=0.2)
            used_axes += 1
        combined_ax = axes_flat[used_axes]
        combined_ax.bar(x, combined, width=0.92, color="#a65f2b")
        combined_ax.set_title("combined beta-weighted", fontsize=10)
        used_axes += 1
        for ax in axes_flat[used_axes:]:
            ax.set_visible(False)
        for ax in axes_flat[:used_axes]:
            ax.set_ylim(0.0, max(max(combined), 0.05) * 1.2)
            ax.set_ylabel("probability mass")
            tick_positions = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49]
            ax.set_xticks(tick_positions)
            ax.set_xticklabels([labels[index] for index in tick_positions], rotation=45, ha="right", fontsize=7)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(output, dpi=150)
        plt.close(fig)


def _write_probability_outputs(
    histories: dict[str, list[dict]],
    dist_rows: list[dict],
    scale_rows: list[dict],
    baseline: dict,
) -> list[dict]:
    beta_values = _beta_schedule_values(baseline)
    quant_scales = _scale_lookup(scale_rows)
    force_scales = _force_scale_lookup(histories)
    rows = []
    detailed_rows = []
    labels = _probability_hist_labels()
    for row in dist_rows:
        if row.get("distribution") not in {"force_int_pre_scale", "initial_force_int_pre_scale"}:
            continue
        if row.get("method") in {None, "", "none"}:
            continue
        name = row["name"]
        epoch = int(float(row["epoch"]))
        layer = row["layer"]
        quant_scale = quant_scales.get((name, epoch, layer))
        force_scale = force_scales.get((name, epoch, layer))
        if quant_scale is None or force_scale is None:
            continue
        force_multiplier = float(row.get("force_multiplier") or -2.0)
        beta_multiplier = float(row.get("beta_effective_multiplier") or 1.0)
        signed_counts = json.loads(row.get("signed_hist_counts_json") or "[]")
        combined, by_beta, stats = _probability_hist_from_signed_counts(
            signed_counts,
            quant_scale=quant_scale,
            force_scale=force_scale,
            beta_values=beta_values,
            beta_multiplier=beta_multiplier,
        )
        beta_effective_values = [beta * beta_multiplier for beta in beta_values]
        payload = {
            "name": name,
            "epoch": epoch,
            "layer": layer,
            "method": row["method"],
            "bits": row["bits"],
            "source": row["source"],
            "encoding": row["encoding"],
            "distribution": row["distribution"],
            "quant_scale": quant_scale,
            "force_scale": force_scale,
            "force_multiplier": force_multiplier,
            "beta_effective_multiplier": beta_multiplier,
            "beta_values_json": json.dumps(beta_values),
            "beta_effective_values_json": json.dumps(beta_effective_values),
            "probability_hist_bins_json": json.dumps(labels),
            "probability_hist_counts_json": json.dumps(combined),
            "probability_hist_by_beta_json": json.dumps({f"{beta:.8g}": hist for beta, hist in by_beta.items()}),
            **stats,
        }
        rows.append(payload)
        detailed_rows.append(payload)
    _write_csv(OUTPUT_DIR / "bernoulli_probability_epoch_stats.csv", rows)
    with (OUTPUT_DIR / "bernoulli_probability_epoch_stats.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    _plot_probability_histograms(rows, detailed_rows)
    return rows


def _dist_row(base: dict, dist_name: str, dist: dict) -> dict:
    row = dict(base)
    row["distribution"] = dist_name
    for key in [
        "count",
        "mean",
        "std",
        "min",
        "max",
        "abs_max",
        "abs_p50_0",
        "abs_p90_0",
        "abs_p95_0",
        "abs_p99_0",
        "abs_p99_9",
        "required_signed_accumulator_bits",
        "overflow_int16_rate",
        "overflow_int24_rate",
        "overflow_int32_rate",
    ]:
        row[key] = dist.get(key)
    row["abs_hist_counts_json"] = json.dumps(dist.get("abs_hist_counts") or [], ensure_ascii=False)
    row["abs_hist_labels_json"] = json.dumps(dist.get("abs_hist_labels") or [], ensure_ascii=False)
    row["signed_hist_counts_json"] = json.dumps(dist.get("signed_hist_counts") or [], ensure_ascii=False)
    row["signed_hist_labels_json"] = json.dumps(dist.get("signed_hist_labels") or [], ensure_ascii=False)
    return row


def extract_int_mac_rows(candidates: list[dict], histories: dict[str, list[dict]]) -> tuple[list[dict], list[dict], list[dict]]:
    dist_rows = []
    scale_rows = []
    scale_events = []
    for candidate in candidates:
        history = histories.get(candidate["name"])
        if not history:
            continue
        for entry in history:
            epoch = int(entry["epoch"])
            diagnostics = entry.get("ising_int_mac_diagnostics") or {}
            for layer, payload in diagnostics.items():
                base = {
                    "name": candidate["name"],
                    "epoch": epoch,
                    "layer": layer,
                    "method": payload.get("method") or candidate["method"],
                    "bits": payload.get("bits") or candidate["bits"],
                    "source": payload.get("source"),
                    "encoding": payload.get("encoding"),
                    "qmin": payload.get("qmin"),
                    "qmax": payload.get("qmax"),
                    "force_multiplier": payload.get("force_multiplier"),
                    "beta_effective_multiplier": payload.get("beta_effective_multiplier"),
                }
                for dist_name in ["mac_int_pre_scale", "force_int_pre_scale", "initial_force_int_pre_scale"]:
                    dist_rows.append(_dist_row(base, dist_name, payload.get(dist_name) or {}))
                scale_stats = payload.get("scale_stats") or {}
                zero_stats = payload.get("zero_point_stats") or {}
                scale_rows.append(
                    {
                        **base,
                        "scale_count": scale_stats.get("count"),
                        "scale_mean": scale_stats.get("mean"),
                        "scale_std": scale_stats.get("std"),
                        "scale_min": scale_stats.get("min"),
                        "scale_max": scale_stats.get("max"),
                        "scale_p50": scale_stats.get("p50"),
                        "scale_p90": scale_stats.get("p90"),
                        "scale_p99": scale_stats.get("p99"),
                        "zero_point_mean": zero_stats.get("mean") if zero_stats else None,
                        "zero_point_std": zero_stats.get("std") if zero_stats else None,
                        "zero_point_min": zero_stats.get("min") if zero_stats else None,
                        "zero_point_max": zero_stats.get("max") if zero_stats else None,
                        "force_multiplier": base.get("force_multiplier"),
                        "beta_effective_multiplier": base.get("beta_effective_multiplier"),
                    }
                )
                for event in payload.get("scale_events") or []:
                    scale_events.append(
                        {
                            "name": candidate["name"],
                            "epoch": epoch,
                            **event,
                        }
                    )
    return dist_rows, scale_rows, scale_events


def write_outputs(profile: str, baseline: dict, candidates: list[dict], histories: dict[str, list[dict]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [_summary_row(candidate, histories[candidate["name"]], baseline, profile) for candidate in candidates if candidate["name"] in histories]
    dist_rows, scale_rows, scale_events = extract_int_mac_rows(candidates, histories)
    _write_csv(OUTPUT_DIR / "all_results.csv", rows)
    _write_json(OUTPUT_DIR / "all_results.json", rows)
    _write_csv(OUTPUT_DIR / "int_mac_epoch_stats.csv", dist_rows)
    _write_csv(OUTPUT_DIR / "scale_epoch_stats.csv", scale_rows)
    _write_json(REPORT_DIR / "baseline_selection.json", baseline)
    with (OUTPUT_DIR / "int_mac_epoch_stats.jsonl").open("w", encoding="utf-8") as handle:
        for row in dist_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (OUTPUT_DIR / "scale_events.jsonl").open("w", encoding="utf-8") as handle:
        for row in scale_events:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    probability_rows = _write_probability_outputs(histories, dist_rows, scale_rows, baseline)
    try:
        _write_plots(histories, dist_rows, scale_rows)
    except PermissionError as exc:
        print(f"[warning] skip diagnostic plot refresh because a previous image file is locked: {exc}")
    _write_report(rows, dist_rows, scale_rows, probability_rows, baseline, profile)


def _plot_lines(rows: list[dict], *, y_key: str, title: str, output: Path, filter_fn) -> None:
    selected = [row for row in rows if filter_fn(row) and row.get(y_key) not in {None, ""}]
    if not selected:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    groups = {}
    for row in selected:
        groups.setdefault(row["method"], []).append(row)
    for method, group in groups.items():
        by_epoch = {}
        for row in group:
            epoch = int(row["epoch"])
            by_epoch.setdefault(epoch, []).append(float(row[y_key]))
        epochs = sorted(by_epoch)
        values = [max(by_epoch[epoch]) for epoch in epochs]
        ax.plot(epochs, values, marker="o", label=method)
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel(y_key)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _compact_hist_window(counts: list[int], labels: list[str], *, padding: int = 2) -> tuple[list[int], list[str], int]:
    nonzero = [index for index, count in enumerate(counts) if int(count) > 0]
    if not nonzero:
        return counts, labels, 0
    start = max(min(nonzero) - padding, 0)
    end = min(max(nonzero) + padding + 1, len(counts))
    return counts[start:end], labels[start:end], start


def _plot_hist_axis(ax, counts: list[int], labels: list[str], *, title: str) -> None:
    counts, labels, offset = _compact_hist_window(counts, labels)
    x = list(range(len(counts)))
    ax.bar(x, counts, width=0.92, color="#3b6ea8")
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("count")
    ax.grid(axis="y", alpha=0.2)
    if counts and max(counts) / max(min([count for count in counts if count > 0], default=1), 1) > 100:
        ax.set_yscale("log")
    if not labels:
        return
    tick_step = max(1, len(labels) // 8)
    tick_positions = list(range(0, len(labels), tick_step))
    if len(labels) - 1 not in tick_positions:
        tick_positions.append(len(labels) - 1)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(
        [f"{offset + position}: {labels[position]}" for position in tick_positions],
        rotation=35,
        ha="right",
        fontsize=7,
    )


def _write_epoch_histogram_plots(dist_rows: list[dict]) -> None:
    histogram_dir = REPORT_DIR / "plots" / "histograms"
    if histogram_dir.exists():
        shutil.rmtree(histogram_dir)
    histogram_dir.mkdir(parents=True, exist_ok=True)
    for row in dist_rows:
        if row.get("method") in {None, "", "none"}:
            continue
        signed_counts = json.loads(row.get("signed_hist_counts_json") or "[]")
        signed_labels = json.loads(row.get("signed_hist_labels_json") or "[]")
        abs_counts = json.loads(row.get("abs_hist_counts_json") or "[]")
        abs_labels = json.loads(row.get("abs_hist_labels_json") or "[]")
        if not signed_counts and not abs_counts:
            continue
        method = row["method"]
        layer = row["layer"]
        distribution = row["distribution"]
        epoch = int(float(row["epoch"]))
        output = histogram_dir / distribution / method / layer / f"epoch_{epoch:02d}.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 1, figsize=(11, 7.5))
        title = (
            f"{method} | {layer} | {distribution} | epoch {epoch} "
            f"| abs_max={float(row.get('abs_max') or 0.0):.0f} "
            f"| p99={float(row.get('abs_p99_0') or 0.0):.0f} "
            f"| bits={row.get('required_signed_accumulator_bits')}"
        )
        fig.suptitle(title, fontsize=11)
        _plot_hist_axis(axes[0], signed_counts, signed_labels, title="signed integer value histogram")
        _plot_hist_axis(axes[1], abs_counts, abs_labels, title="absolute integer value histogram")
        axes[1].set_xlabel("histogram bin")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(output, dpi=150)
        plt.close(fig)


def _write_plots(histories: dict[str, list[dict]], dist_rows: list[dict], scale_rows: list[dict]) -> None:
    plot_dir = REPORT_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, history in histories.items():
        label = name.split("_int8mac_", 1)[-1].replace(f"_seed{SEED}", "")
        ax.plot([entry["epoch"] for entry in history], [entry["test_acc"] for entry in history], label=label)
    ax.set_title("MNIST int8 J/H MAC diagnostic runs - test accuracy")
    ax.set_xlabel("epoch")
    ax.set_ylabel("test acc (%)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "test_acc_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, history in histories.items():
        label = name.split("_int8mac_", 1)[-1].replace(f"_seed{SEED}", "")
        ax.plot([entry["epoch"] for entry in history], [entry["train_loss"] for entry in history], label=label)
    ax.set_title("MNIST int8 J/H MAC diagnostic runs - train loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("train loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "train_loss_comparison.png", dpi=180)
    plt.close(fig)

    _plot_lines(
        dist_rows,
        y_key="abs_max",
        title="force_int_pre_scale abs max by epoch",
        output=plot_dir / "force_int_absmax_by_epoch.png",
        filter_fn=lambda row: row.get("distribution") == "force_int_pre_scale",
    )
    _plot_lines(
        dist_rows,
        y_key="required_signed_accumulator_bits",
        title="required signed accumulator bits by epoch",
        output=plot_dir / "required_bits_by_epoch.png",
        filter_fn=lambda row: row.get("distribution") == "force_int_pre_scale",
    )
    _plot_lines(
        scale_rows,
        y_key="scale_mean",
        title="quant scale by epoch",
        output=plot_dir / "scale_by_epoch.png",
        filter_fn=lambda row: True,
    )
    _write_epoch_histogram_plots(dist_rows)


def _write_report(
    rows: list[dict],
    dist_rows: list[dict],
    scale_rows: list[dict],
    probability_rows: list[dict],
    baseline: dict,
    profile: str,
) -> None:
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    ranked = sorted(rows, key=lambda row: (row.get("final_test_acc") or 0.0, row.get("best_test_acc") or 0.0), reverse=True)
    max_bits = {}
    for row in dist_rows:
        if row.get("distribution") != "force_int_pre_scale":
            continue
        method = row.get("method")
        value = row.get("required_signed_accumulator_bits")
        if value in {None, ""}:
            continue
        max_bits[method] = max(max_bits.get(method, 0), int(float(value)))
    max_scale = {}
    for row in scale_rows:
        method = row.get("method")
        value = row.get("scale_max")
        if value in {None, ""}:
            continue
        max_scale[method] = max(max_scale.get(method, 0.0), float(value))
    force_by_method_layer = {}
    for row in dist_rows:
        if row.get("distribution") != "force_int_pre_scale":
            continue
        key = (row.get("method"), row.get("layer"))
        entry = force_by_method_layer.setdefault(
            key,
            {
                "max_abs": 0.0,
                "max_p99": 0.0,
                "max_bits": 0,
                "max_int16_overflow": 0.0,
            },
        )
        entry["max_abs"] = max(entry["max_abs"], float(row.get("abs_max") or 0.0))
        entry["max_p99"] = max(entry["max_p99"], float(row.get("abs_p99_0") or 0.0))
        entry["max_bits"] = max(entry["max_bits"], int(float(row.get("required_signed_accumulator_bits") or 0)))
        entry["max_int16_overflow"] = max(entry["max_int16_overflow"], float(row.get("overflow_int16_rate") or 0.0))
    scale_by_method_layer = {}
    for row in scale_rows:
        key = (row.get("method"), row.get("layer"))
        entry = scale_by_method_layer.setdefault(
            key,
            {
                "scale_min": float("inf"),
                "scale_mean": 0.0,
                "scale_max": 0.0,
                "zero_point_mean": row.get("zero_point_mean"),
            },
        )
        entry["scale_min"] = min(entry["scale_min"], float(row.get("scale_min") or 0.0))
        entry["scale_mean"] = max(entry["scale_mean"], float(row.get("scale_mean") or 0.0))
        entry["scale_max"] = max(entry["scale_max"], float(row.get("scale_max") or 0.0))
        if row.get("zero_point_mean") not in {None, ""}:
            entry["zero_point_mean"] = row.get("zero_point_mean")
    for entry in scale_by_method_layer.values():
        if entry["scale_min"] == float("inf"):
            entry["scale_min"] = 0.0
    prob_by_method_layer = {}
    for row in probability_rows:
        if row.get("distribution") != "force_int_pre_scale":
            continue
        key = (row.get("method"), row.get("layer"))
        entry = prob_by_method_layer.setdefault(
            key,
            {
                "max_saturation": 0.0,
                "max_mid_mass": 0.0,
                "mean_sum": 0.0,
                "count": 0,
            },
        )
        entry["max_saturation"] = max(entry["max_saturation"], float(row.get("probability_saturation_mass") or 0.0))
        entry["max_mid_mass"] = max(entry["max_mid_mass"], float(row.get("probability_mid_0p45_0p55_mass") or 0.0))
        entry["mean_sum"] += float(row.get("probability_mean") or 0.0)
        entry["count"] += 1

    lines = [
        "# MNIST Ising INT8 J/H 整数 MAC 分布分析报告",
        "",
        f"- profile: `{profile}`",
        f"- baseline source: `{baseline.get('source')}`",
        f"- baseline: `{baseline.get('baseline')}`, sweeps `{baseline.get('ising_sweeps')}`, beta `{baseline.get('ising_beta_init')} -> {baseline.get('ising_beta_final')}`, update_prob `{baseline.get('ising_update_prob')}`, eta `{baseline.get('ising_eta')}`",
        "",
        "## 统计口径",
        "",
        "- 训练仍使用 fake-quant dequant 后的浮点 `J/H`，不把 solver 改成真实 int kernel。",
        "- 本报告统计的是量化码域的 `mac_int_pre_scale` 与 `force_int_pre_scale`，位置在 p-bit sweep 的 MAC 之后、乘量化 scale / force_scale / beta 之前、进入 `tanh` 之前。",
        "- affine 方法统一使用 `q - zero_point` 的 centered code，否则 zero-point 会被错误计入物理耦合和偏置场。",
        "- augmented 方法先构造固定 `+1` 辅助 spin 的 `J_aug`，再整体量化，是本轮最贴近硬件映射的口径。",
        "",
        "## 训练结果摘要",
        "",
        "| 方法 | final acc | best acc | final loss | accumulator bits(max) | max scale |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in ranked:
        method = row["method"]
        lines.append(
            f"| `{method}` | {row.get('final_test_acc'):.2f} | {row.get('best_test_acc'):.2f} | "
            f"{row.get('final_train_loss'):.4f} | {max_bits.get(method, '')} | {max_scale.get(method, 0.0):.6g} |"
        )
    lines.extend(
        [
            "",
            "## 每层整数 force 分布上界",
            "",
            "| 方法 | 层 | force abs_max | force abs_p99(bin) | signed bits | int16 overflow max | scale mean | scale max | zero-point mean |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for (method, layer), stats in sorted(force_by_method_layer.items()):
        scale_stats = scale_by_method_layer.get((method, layer), {})
        zero_point = scale_stats.get("zero_point_mean")
        zero_point_text = "" if zero_point in {None, ""} else f"{float(zero_point):.3f}"
        lines.append(
            f"| `{method}` | `{layer}` | {stats['max_abs']:.0f} | {stats['max_p99']:.0f} | "
            f"{stats['max_bits']} | {stats['max_int16_overflow']:.3g} | "
            f"{scale_stats.get('scale_mean', 0.0):.6g} | {scale_stats.get('scale_max', 0.0):.6g} | {zero_point_text} |"
        )
    lines.extend(
        [
            "",
            "## Bernoulli 概率分布上界",
            "",
            "`p = (1 + tanh(beta_effective * force_int * quant_scale * force_scale)) / 2`。其中 `beta_effective = beta * beta_effective_multiplier`。在 fused symmetric augmented profile 中，`force_int = -mac_int`，原先的因子 2 由 `beta_effective_multiplier=2` 承担。由于原始数据是 epoch 聚合 signed histogram，这里的概率分布按 histogram bin 代表值重建；它用于判断概率饱和趋势，不等同于逐样本无损统计。",
            "",
            "| 方法 | 层 | mean p(avg) | max saturation mass | max mid 0.45-0.55 mass |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for (method, layer), stats in sorted(prob_by_method_layer.items()):
        mean = stats["mean_sum"] / max(stats["count"], 1)
        lines.append(
            f"| `{method}` | `{layer}` | {mean:.4f} | {stats['max_saturation']:.4f} | {stats['max_mid_mass']:.4f} |"
        )
    if profile in {"fused_sym_no2_20", "fused_sym_no2_50_beta3", "fused_sym_no2_50_beta03"}:
        lines.extend(
            [
                "",
                "## 本次量化方式",
                "",
                "- `int_sym_augmented`：先把每个输出通道对应的 `H` 通过固定 `+1` 辅助 spin 融入 `J_aug`，再对整个 `J_aug` 使用一套全局对称 INT8 scale。",
                "- 整数 MAC 口径：`mac_int_pre_scale = S_ext @ J_aug_code.T`。",
                "- 整数 force 口径：`force_int_pre_scale = -mac_int_pre_scale[:, :N]`，不再包含原先的 `2`。",
                "- 概率重建口径：`beta_effective = 2 * beta`，因此 `beta_effective * force_int` 与旧的 `beta * (-2 * mac_int)` 等效。",
                "- 实际训练仍使用 fake-quant dequant 后的浮点 `J/H` 和原 solver 方程；本次调整的是硬件整数统计与概率解释口径。",
            ]
        )
        if profile in {"fused_sym_no2_50_beta3", "fused_sym_no2_50_beta03"}:
            lines.extend(
                [
                    "- 本 profile 采用用户指定的 epoch-level schedule：`beta_init=0.1`, `beta_init_schedule=cosine_epoch`, `beta_init_end=3.0`, `beta_final=10`。",
                    "- Fig.3b 导出硬件展示端点 `beta_init=0.1/3.0` 与 `beta_final=10`；Epoch 50 概率图对 pre-probability logit 隐含使用 2x sharpening，因此额外导出有效键 `6/20`。",
                ]
            )
    else:
        lines.extend(
            [
                "",
                "## 方法差异说明",
                "",
                "- `int_sym_shared_jh` / `int_sym_stochastic_shared_jh`：J 与 H 拼接后共享一个对称 scale，整数 force 用 `-2 * (S @ J_code.T) - H_code` 统计。",
                "- `int_affine_shared_jh`：J 与 H 共享 affine scale 和 zero-point，统计时使用 centered code `q - zero_point`。",
                "- `int_sym_augmented` / `int_sym_stochastic_augmented`：先把 H 通过固定 `+1` spin 融入 `J_aug`，再整体对称量化，整数 MAC 直接来自 `S_ext @ J_aug_code.T`。",
                "- `int_affine_augmented`：在同一个 `J_aug` 域做 affine 量化，统计时同样使用 centered code。",
                "- `stochastic` 方法的分布包含训练过程中的随机舍入噪声；本轮 seed 固定为 2026，因此结果可复现，但不代表多 seed 方差。",
            ]
        )
    lines.extend(
        [
            "",
            "## 输出文件",
            "",
            f"- `{OUTPUT_DIR / 'int_mac_epoch_stats.csv'}`",
            f"- `{OUTPUT_DIR / 'int_mac_epoch_stats.jsonl'}`",
            f"- `{OUTPUT_DIR / 'scale_epoch_stats.csv'}`",
            f"- `{OUTPUT_DIR / 'scale_events.jsonl'}`",
            f"- `{OUTPUT_DIR / 'bernoulli_probability_epoch_stats.csv'}`",
            f"- `{OUTPUT_DIR / 'bernoulli_probability_epoch_stats.jsonl'}`",
            f"- `{REPORT_DIR / 'plots'}`",
            f"- `{REPORT_DIR / 'plots' / 'histograms'}`：逐 epoch / 逐层 / 逐方法整数直方图，每张图包含 signed 与 absolute 两个口径。",
            f"- `{REPORT_DIR / 'plots' / 'bernoulli_probability_histograms'}`：逐 epoch / 逐层 / 逐方法 Bernoulli 概率直方图。",
            "",
            "## 初步判断",
            "",
            "- `required_signed_accumulator_bits` 是硬件 accumulator 位宽设计的主参考，应优先看 `force_int_pre_scale` 的全层最大值。",
            "- `scale_mean/scale_max` 用于解释同样 int8 code 范围下不同方法的真实浮点有效场幅度。",
            "- 本次只保留 fused `J_aug` 对称 INT8 口径，不再把 shared/row/channel-wise 方法纳入同一张统计表。",
        ]
    )
    DOC_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="MNIST int8 J/H integer MAC distribution sweep.")
    parser.add_argument(
        "--profile",
        default="int8_mac20",
        choices=["smoke", "int8_mac20", "fused_sym_no2_20", "fused_sym_no2_50_beta3", "fused_sym_no2_50_beta03"],
    )
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    baseline, candidates = build_candidates(args.profile)
    print(json.dumps({"profile": args.profile, "baseline": baseline, "num_candidates": len(candidates)}, ensure_ascii=False, indent=2))
    histories = run_candidates(candidates, reuse=args.reuse, dry_run=args.dry_run)
    if not args.dry_run:
        write_outputs(args.profile, baseline, candidates, histories)
        if (OUTPUT_DIR / "checkpoints").exists():
            shutil.rmtree(OUTPUT_DIR / "checkpoints", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

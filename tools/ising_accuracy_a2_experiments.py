from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import tempfile
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from training import TrainConfig, run_training


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "ising_accuracy_a2"
PROTECTED_FORMAL50_OUTPUT = PROJECT_ROOT / "outputs" / "modernized_ising_comparison" / "formal50"
QUANT_METHODS = ("none", "int_sym_augmented")
ETA_VALUES = (0.05, 0.10, 0.25)
GAMMA_VALUES = (0.0, 0.02, 0.05, 0.10)
PAIRED_METRICS = (
    "final_test_acc",
    "best_test_acc",
    "accuracy_auc",
    "best_to_final_gap_pp",
    "max_second_half_drop_pp",
    "worst_tail5_test_acc",
    "tail5_test_acc_std",
    "mean_target_raw_rms",
    "mean_target_floor_hit_rate",
    "mean_target_step_rms",
    "mean_hamming_distance",
    "mean_spin_flip_rate",
    "mean_quant_relative_mse",
    "mean_quant_zero_rate",
    "mean_epoch_duration_sec",
    "mean_ising_step_sec",
)
GAMMA_GATE_THRESHOLDS = {
    "max_relative_mean_auc_loss": 0.01,
    "max_mean_final_accuracy_loss_pp": 0.5,
    "requires_mean_late_drop_improvement": True,
    "requires_mean_worst_tail5_improvement": True,
}


def _validate_output_dir(output_dir: Path) -> Path:
    resolved = Path(output_dir).resolve()
    protected = PROTECTED_FORMAL50_OUTPUT.resolve()
    if resolved == protected or protected in resolved.parents:
        raise ValueError(f"output_dir is inside immutable modernized formal50 output tree: {resolved}")
    return resolved


def load_auto_selection(selection_input: Path, *, expected_phase: str) -> dict:
    selection = _load_selection(selection_input)
    actual_phase = selection.get("phase")
    expected_basis = {
        "eta": "deployable_int8_only",
        "gamma": "deployable_int8_stability_non_regression_gate",
    }.get(expected_phase)
    if expected_basis is None:
        raise ValueError(f"Unsupported auto-selection phase: {expected_phase}")
    if actual_phase != expected_phase:
        raise ValueError(f"Auto selection expected {expected_phase} phase, found {actual_phase}")
    if selection.get("selection_basis") != expected_basis:
        raise ValueError(f"Auto selection has invalid {expected_phase} provenance")

    selected_eta = _require_finite_selection_number(selection, "selected_eta")
    if expected_phase == "eta":
        ranking = selection.get("ranking")
        if not isinstance(ranking, list) or not ranking or not isinstance(ranking[0], Mapping):
            raise ValueError("Eta selection requires non-empty ranking evidence")
        evidence_eta = _require_finite_selection_number(ranking[0], "eta")
        if evidence_eta != selected_eta:
            raise ValueError("selected_eta is inconsistent with eta ranking evidence")
        return selection

    selected_gamma = _require_finite_selection_number(selection, "selected_gamma")
    evidence = selection.get("evidence")
    if not isinstance(evidence, list) or not evidence or not all(isinstance(item, Mapping) for item in evidence):
        raise ValueError("Gamma selection requires non-empty evidence")
    evidence_etas = {_require_finite_selection_number(item, "eta") for item in evidence}
    if evidence_etas != {selected_eta}:
        raise ValueError("selected_eta is inconsistent with gamma evidence")
    matching = [item for item in evidence if _require_finite_selection_number(item, "gamma") == selected_gamma]
    fallback = selection.get("fallback_to_zero")
    if not isinstance(fallback, bool):
        raise ValueError("Gamma selection requires boolean fallback_to_zero provenance")
    if fallback:
        if selected_gamma != 0.0 or not matching:
            raise ValueError("Gamma fallback selection is inconsistent with evidence")
    elif not any(item.get("qualifies") is True for item in matching):
        raise ValueError("selected_gamma is inconsistent with qualifying gamma evidence")
    return selection


def _require_finite_selection_number(payload: Mapping, key: str) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"Auto selection requires finite numeric {key}")
    return float(value)


def _number_token(value: float) -> str:
    return format(float(value), ".12g").replace("-", "m").replace(".", "p")


@dataclass(frozen=True)
class ExperimentCase:
    dataset: str
    eta: float
    gamma: float
    quant_method: str
    epochs: int
    seed: int

    @property
    def quant_label(self) -> str:
        return "none" if self.quant_method == "none" else "int8"

    @property
    def name(self) -> str:
        return (
            f"{self.dataset}_eta{_number_token(self.eta)}_gamma{_number_token(self.gamma)}_"
            f"{self.quant_label}_e{self.epochs}_seed{self.seed}"
        )


def build_cases(
    phase: str,
    datasets: tuple[str, ...],
    epochs: int,
    seeds: tuple[int, ...],
    selected_eta: float | None = None,
    selected_gamma: float | None = None,
) -> list[ExperimentCase]:
    phase = phase.lower()
    if phase == "smoke":
        etas, gammas = (0.10,), (0.02,)
    elif phase == "eta":
        etas, gammas = ETA_VALUES, (0.0,)
    elif phase == "gamma":
        if selected_eta is None:
            raise ValueError("gamma phase requires selected_eta")
        etas, gammas = (float(selected_eta),), GAMMA_VALUES
    elif phase == "formal":
        missing = [name for name, value in (("selected_eta", selected_eta), ("selected_gamma", selected_gamma)) if value is None]
        if missing:
            raise ValueError(f"formal phase requires selected_eta and selected_gamma; missing {', '.join(missing)}")
        etas, gammas = (float(selected_eta),), (float(selected_gamma),)
    else:
        raise ValueError(f"Unsupported phase: {phase}")
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    unsupported = sorted(set(datasets) - {"mnist", "cifar10"})
    if unsupported:
        raise ValueError(f"Unsupported datasets: {unsupported}")
    return [
        ExperimentCase(dataset, eta, gamma, quant_method, epochs, seed)
        for dataset in datasets
        for eta in etas
        for gamma in gammas
        for seed in seeds
        for quant_method in QUANT_METHODS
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
        }
    raise ValueError(f"Unsupported dataset: {dataset}")


def build_config(
    case: ExperimentCase,
    output_dir: Path,
    *,
    max_train_batches: int | None = None,
    max_test_batches: int | None = None,
) -> TrainConfig:
    settings = _dataset_settings(case.dataset)
    run_dir = Path(output_dir) / "runs" / case.name
    return TrainConfig(
        experiment_name=case.name,
        mode="ising",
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
        ising_eta=case.eta,
        ising_eta_schedule="lr_ratio",
        ising_gamma=case.gamma,
        ising_target_ema_decay=0.99,
        ising_target_rms_floor=1e-8,
        ising_target_step_rms_max=0.25,
        ising_stage_wise=True,
        ising_force_scale_mode="theoretical_bound",
        ising_diagnostics=True,
        ising_diagnostics_interval=1,
        ising_coupling_quant_method=case.quant_method,
        ising_coupling_quant_bits=8,
        compile_model=False,
        max_train_batches_per_epoch=max_train_batches,
        max_test_batches=max_test_batches,
    )


def _load_complete_history(path: Path, epochs: int) -> list[dict] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, list) or not payload or not all(isinstance(row, dict) for row in payload):
        return None
    try:
        epoch_numbers = [int(row["epoch"]) for row in payload]
    except (KeyError, TypeError, ValueError):
        return None
    if epoch_numbers != list(range(1, epochs + 1)):
        return None
    return payload


def _finite_values(values: Iterable[object]) -> list[float]:
    result = []
    for value in values:
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
            result.append(float(value))
    return result


def _nested_values(history: Sequence[Mapping], container_key: str, metric_key: str, *, summary_key: str | None = None) -> list[float]:
    values = []
    for epoch in history:
        container = epoch.get(container_key) or {}
        if not isinstance(container, Mapping):
            continue
        for layer in container.values():
            if not isinstance(layer, Mapping):
                continue
            value = layer.get(metric_key)
            if summary_key is not None and isinstance(value, Mapping):
                value = value.get(summary_key)
            values.extend(_finite_values((value,)))
    return values


def _state_values(history: Sequence[Mapping], metric_key: str, *, summary_key: str | None = None) -> list[float]:
    values = []
    for epoch in history:
        state = epoch.get("ising_optimizer_state") or {}
        layers = state.get(metric_key) or {}
        if not isinstance(layers, Mapping):
            continue
        for value in layers.values():
            if summary_key is not None and isinstance(value, Mapping):
                value = value.get(summary_key)
            values.extend(_finite_values((value,)))
    return values


def _mean_or_none(values: Iterable[object]) -> float | None:
    finite = _finite_values(values)
    return statistics.fmean(finite) if finite else None


def _max_second_half_drop(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    start = len(values) // 2
    return max((max(values[index] - values[index + 1], 0.0) for index in range(start, len(values) - 1)), default=0.0)


def summarize_history(case: ExperimentCase, history: list[dict], history_path: Path) -> dict:
    accuracies = _finite_values(row.get("test_acc") for row in history)
    losses = _finite_values(row.get("train_loss") for row in history)
    if len(accuracies) != len(history) or len(losses) != len(history):
        raise ValueError(f"History for {case.name} has missing or non-finite accuracy/loss")
    tail5 = accuracies[-5:]
    hamming = _nested_values(history, "ising_diagnostics", "accepted_hamming_distance")
    return {
        **asdict(case),
        "name": case.name,
        "quant_label": case.quant_label,
        "final_test_acc": accuracies[-1],
        "best_test_acc": max(accuracies),
        "accuracy_auc": sum(accuracies),
        "best_to_final_gap_pp": max(accuracies) - accuracies[-1],
        "max_second_half_drop_pp": _max_second_half_drop(accuracies),
        "worst_tail5_test_acc": min(tail5),
        "tail5_test_acc_std": statistics.pstdev(tail5),
        "final_train_loss": losses[-1],
        "mean_target_raw_rms": _mean_or_none(_state_values(history, "target_rms", summary_key="mean")),
        "mean_target_floor_hit_rate": _mean_or_none(_state_values(history, "target_floor_hit_rate")),
        "mean_target_step_rms": _mean_or_none(_state_values(history, "target_step_rms", summary_key="mean")),
        "max_target_step_rms": max(_state_values(history, "target_step_rms", summary_key="max"), default=None),
        "mean_hamming_distance": _mean_or_none(hamming),
        "mean_spin_flip_rate": _mean_or_none(_nested_values(history, "ising_diagnostics", "spin_flip_rate")),
        "mean_quant_relative_mse": _mean_or_none(_nested_values(history, "ising_quantization_stats", "relative_mse")),
        "mean_quant_zero_rate": _mean_or_none(_nested_values(history, "ising_quantization_stats", "zero_rate")),
        "mean_quantized_element_ops": _mean_or_none(_nested_values(history, "ising_quantization_stats", "quantized_element_ops")),
        "mean_epoch_duration_sec": _mean_or_none(row.get("epoch_duration_sec") for row in history),
        "mean_ising_step_sec": _mean_or_none(row.get("ising_step_total_sec") for row in history),
        "ising_gamma_scale_mode": history[-1].get("ising_gamma_scale_mode"),
        "history_path": str(history_path),
    }


def run_case(
    case: ExperimentCase,
    *,
    output_dir: Path,
    force: bool = False,
    max_train_batches: int | None = None,
    max_test_batches: int | None = None,
) -> dict:
    output_dir = _validate_output_dir(output_dir)
    config = build_config(
        case,
        output_dir,
        max_train_batches=max_train_batches,
        max_test_batches=max_test_batches,
    )
    history_path = Path(config.history_path)
    history = None if force else _load_complete_history(history_path, case.epochs)
    if history is None:
        result = run_training(config)
        history = result["history"]
    return summarize_history(case, history, history_path)


def build_paired_deltas(rows: Sequence[Mapping]) -> list[dict]:
    pairs: dict[tuple, dict[str, Mapping]] = {}
    for row in rows:
        key = (row["dataset"], float(row["eta"]), float(row["gamma"]), int(row["seed"]))
        pairs.setdefault(key, {})[str(row["quant_method"])] = row
    output = []
    for key in sorted(pairs):
        modes = pairs[key]
        if set(modes) != set(QUANT_METHODS):
            continue
        none, int8 = modes["none"], modes["int_sym_augmented"]
        paired = {"dataset": key[0], "eta": key[1], "gamma": key[2], "seed": key[3]}
        for metric in PAIRED_METRICS:
            none_value, int8_value = none.get(metric), int8.get(metric)
            paired[f"{metric}_none"] = none_value
            paired[f"{metric}_int8"] = int8_value
            paired[f"{metric}_delta_int8_minus_none"] = (
                float(int8_value) - float(none_value)
                if isinstance(none_value, (int, float)) and isinstance(int8_value, (int, float))
                else None
            )
        output.append(paired)
    return output


def _group_mean(rows: Sequence[Mapping], metric: str) -> float:
    values = _finite_values(row.get(metric) for row in rows)
    if len(values) != len(rows) or not values:
        raise ValueError(f"Selection metric {metric} is missing or non-finite")
    return statistics.fmean(values)


def _deployable_rows(rows: Sequence[Mapping]) -> list[Mapping]:
    required = ("accuracy_auc", "final_test_acc", "max_second_half_drop_pp", "worst_tail5_test_acc")
    deployable = []
    for row in rows:
        if row.get("quant_method") != "int_sym_augmented":
            continue
        if not all(_finite_values((row.get(metric),)) for metric in required):
            continue
        hamming, flips = row.get("mean_hamming_distance"), row.get("mean_spin_flip_rate")
        finite_flips = _finite_values((flips,))
        if hamming == 0.0 or not finite_flips or finite_flips[0] <= 0.0:
            continue
        deployable.append(row)
    return deployable


def _cohort(rows: Iterable[Mapping]) -> set[tuple[str, int]]:
    return {(str(row["dataset"]), int(row["seed"])) for row in rows}


def _has_exact_cohort(rows: Sequence[Mapping], expected: set[tuple[str, int]]) -> bool:
    return len(rows) == len(expected) and _cohort(rows) == expected


def _configuration_rows(rows: Sequence[Mapping], parameter: str) -> dict[tuple[float, str], list[Mapping]]:
    grouped: dict[tuple[float, str], list[Mapping]] = {}
    for row in rows:
        grouped.setdefault((float(row[parameter]), str(row["quant_method"])), []).append(row)
    return grouped


def select_eta(rows: Sequence[Mapping]) -> dict:
    expected_cohort = _cohort(rows)
    raw_grouped = _configuration_rows(rows, "eta")
    grouped: dict[float, list[Mapping]] = {}
    for row in _deployable_rows(rows):
        grouped.setdefault(float(row["eta"]), []).append(row)
    grouped = {
        eta: group
        for eta, group in grouped.items()
        if _has_exact_cohort(group, expected_cohort)
        and _has_exact_cohort(raw_grouped.get((eta, "none"), ()), expected_cohort)
        and _has_exact_cohort(raw_grouped.get((eta, "int_sym_augmented"), ()), expected_cohort)
    }
    if not grouped:
        raise ValueError("No finite, non-frozen deployable INT8 eta cases")
    ranking = []
    for eta, group in grouped.items():
        ranking.append(
            {
                "eta": eta,
                "n": len(group),
                "mean_accuracy_auc": _group_mean(group, "accuracy_auc"),
                "mean_final_test_acc": _group_mean(group, "final_test_acc"),
                "mean_max_second_half_drop_pp": _group_mean(group, "max_second_half_drop_pp"),
                "worst_seed_final_test_acc": min(float(row["final_test_acc"]) for row in group),
                "mean_spin_flip_rate": _mean_or_none(row.get("mean_spin_flip_rate") for row in group),
                "mean_hamming_distance": _mean_or_none(row.get("mean_hamming_distance") for row in group),
            }
        )
    ranking.sort(
        key=lambda item: (
            -item["mean_accuracy_auc"],
            -item["mean_final_test_acc"],
            item["mean_max_second_half_drop_pp"],
            -item["worst_seed_final_test_acc"],
            item["eta"],
        )
    )
    return {
        "phase": "eta",
        "selected_eta": ranking[0]["eta"],
        "selection_basis": "deployable_int8_only",
        "ranking_rule": [
            "mean_accuracy_auc_desc",
            "mean_final_test_acc_desc",
            "mean_max_second_half_drop_pp_asc",
            "worst_seed_final_test_acc_desc",
            "eta_asc",
        ],
        "ranking": ranking,
    }


def select_gamma(rows: Sequence[Mapping], *, selected_eta: float) -> dict:
    raw_grouped = _configuration_rows(rows, "gamma")
    grouped: dict[float, list[Mapping]] = {}
    for row in _deployable_rows(rows):
        grouped.setdefault(float(row["gamma"]), []).append(row)
    if 0.0 not in grouped:
        raise ValueError("Gamma selection requires deployable INT8 gamma=0 control rows")
    evidence = []
    control = grouped[0.0]
    control_cohort = _cohort(control)
    if (
        not control_cohort
        or not _has_exact_cohort(control, control_cohort)
        or not _has_exact_cohort(raw_grouped.get((0.0, "none"), ()), control_cohort)
        or not _has_exact_cohort(raw_grouped.get((0.0, "int_sym_augmented"), ()), control_cohort)
    ):
        raise ValueError("Gamma zero control requires identical complete none and INT8 cohorts")
    control_auc = _group_mean(control, "accuracy_auc")
    control_final = _group_mean(control, "final_test_acc")
    control_drop = _group_mean(control, "max_second_half_drop_pp")
    control_tail = _group_mean(control, "worst_tail5_test_acc")
    for gamma in sorted(grouped):
        group = grouped[gamma]
        mean_auc = _group_mean(group, "accuracy_auc")
        mean_final = _group_mean(group, "final_test_acc")
        mean_drop = _group_mean(group, "max_second_half_drop_pp")
        mean_tail = _group_mean(group, "worst_tail5_test_acc")
        relative_auc_loss = (control_auc - mean_auc) / abs(control_auc) if control_auc else math.inf
        final_loss = control_final - mean_final
        cohort_complete = (
            _has_exact_cohort(group, control_cohort)
            and _has_exact_cohort(raw_grouped.get((gamma, "none"), ()), control_cohort)
            and _has_exact_cohort(raw_grouped.get((gamma, "int_sym_augmented"), ()), control_cohort)
        )
        qualifies = (
            gamma > 0.0
            and cohort_complete
            and mean_drop < control_drop
            and mean_tail > control_tail
            and relative_auc_loss <= GAMMA_GATE_THRESHOLDS["max_relative_mean_auc_loss"]
            and final_loss <= GAMMA_GATE_THRESHOLDS["max_mean_final_accuracy_loss_pp"]
        )
        evidence.append(
            {
                "gamma": gamma,
                "eta": float(selected_eta),
                "n": len(group),
                "cohort_complete": cohort_complete,
                "cohort": [{"dataset": dataset, "seed": seed} for dataset, seed in sorted(_cohort(group))],
                "mean_accuracy_auc": mean_auc,
                "mean_final_test_acc": mean_final,
                "mean_max_second_half_drop_pp": mean_drop,
                "mean_worst_tail5_test_acc": mean_tail,
                "relative_mean_auc_loss_vs_gamma0": relative_auc_loss,
                "mean_final_accuracy_loss_pp_vs_gamma0": final_loss,
                "late_drop_improvement_pp_vs_gamma0": control_drop - mean_drop,
                "worst_tail5_improvement_pp_vs_gamma0": mean_tail - control_tail,
                "qualifies": qualifies,
            }
        )
    qualifying = [entry for entry in evidence if entry["qualifies"]]
    qualifying.sort(
        key=lambda item: (
            -item["mean_final_test_acc"],
            -item["mean_accuracy_auc"],
            item["mean_max_second_half_drop_pp"],
            -item["mean_worst_tail5_test_acc"],
            item["gamma"],
        )
    )
    chosen = qualifying[0]["gamma"] if qualifying else 0.0
    return {
        "phase": "gamma",
        "selected_eta": float(selected_eta),
        "selected_gamma": chosen,
        "selection_basis": "deployable_int8_stability_non_regression_gate",
        "fallback_to_zero": not qualifying,
        "gate_thresholds": dict(GAMMA_GATE_THRESHOLDS),
        "ranking_rule_for_qualifying_positive_gamma": [
            "mean_final_test_acc_desc",
            "mean_accuracy_auc_desc",
            "mean_max_second_half_drop_pp_asc",
            "mean_worst_tail5_test_acc_desc",
            "gamma_asc",
        ],
        "evidence": evidence,
    }


def write_selection(output_dir: Path, selection: Mapping) -> Path:
    output_dir = _validate_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "selection.json"
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=output_dir)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(selection, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return path


def _write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    if not rows:
        if path.exists():
            path.unlink()
        return
    fieldnames = list(rows[0])
    extra = sorted({key for row in rows for key in row} - set(fieldnames))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames + extra)
        writer.writeheader()
        writer.writerows(rows)


def write_results(output_dir: Path, cases: Sequence[ExperimentCase], rows: Sequence[Mapping], failures: Sequence[Mapping]) -> None:
    output_dir = _validate_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = [asdict(case) | {"name": case.name} for case in cases]
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_csv(output_dir / "all_results.csv", rows)
    paired = build_paired_deltas(rows)
    _write_csv(output_dir / "summary.csv", paired)
    _write_csv(output_dir / "paired_deltas.csv", paired)
    (output_dir / "failures.json").write_text(
        json.dumps(list(failures), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _load_selection(selection_input: Path) -> dict:
    path = Path(selection_input) / "selection.json"
    try:
        selection = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read prior selection: {path}") from exc
    if not isinstance(selection, dict):
        raise ValueError(f"Prior selection must be a JSON object: {path}")
    return selection


def _resolve_selection(
    value: str | None,
    key: str,
    selection_input: Path | None,
    *,
    expected_phase: str | None = None,
    auto_selection: Mapping | None = None,
) -> float | None:
    if value is None:
        return None
    if value != "auto":
        try:
            resolved = float(value)
        except ValueError as exc:
            raise ValueError(f"{key} must be numeric or auto") from exc
        if not math.isfinite(resolved):
            raise ValueError(f"{key} must be finite")
        return resolved
    if selection_input is None:
        raise ValueError(f"{key}=auto requires --selection-input")
    if expected_phase is None:
        raise ValueError(f"{key}=auto is not valid for this phase")
    selection = auto_selection or load_auto_selection(selection_input, expected_phase=expected_phase)
    return _require_finite_selection_number(selection, key)


def _selection_for_phase(phase: str, rows: Sequence[Mapping], selected_eta: float | None) -> dict | None:
    if phase == "eta":
        return select_eta(rows)
    if phase == "gamma":
        if selected_eta is None:
            raise ValueError("gamma selection requires selected_eta")
        return select_gamma(rows, selected_eta=selected_eta)
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run paired Ising Accuracy A2 experiments.")
    parser.add_argument("--phase", choices=["smoke", "eta", "gamma", "formal"], required=True)
    parser.add_argument("--datasets", nargs="+", choices=["mnist", "cifar10"], default=["mnist", "cifar10"])
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--selected-eta", default=None)
    parser.add_argument("--selected-gamma", default=None)
    parser.add_argument("--selection-input", type=Path, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    try:
        args.output_dir = _validate_output_dir(args.output_dir)
        auto_requested = args.selected_eta == "auto" or args.selected_gamma == "auto"
        auto_phase = "eta" if args.phase == "gamma" else "gamma" if args.phase == "formal" else None
        if auto_requested and auto_phase is None:
            raise ValueError("auto selection is only valid for gamma and formal phases")
        auto_selection = (
            load_auto_selection(args.selection_input, expected_phase=auto_phase)
            if auto_requested and args.selection_input is not None and auto_phase is not None
            else None
        )
        selected_eta = _resolve_selection(
            args.selected_eta,
            "selected_eta",
            args.selection_input,
            expected_phase=auto_phase,
            auto_selection=auto_selection,
        )
        selected_gamma = _resolve_selection(
            args.selected_gamma,
            "selected_gamma",
            args.selection_input,
            expected_phase=auto_phase,
            auto_selection=auto_selection,
        )
        if auto_selection is not None and args.phase == "formal":
            source_eta = _require_finite_selection_number(auto_selection, "selected_eta")
            source_gamma = _require_finite_selection_number(auto_selection, "selected_gamma")
            if selected_eta is not None and selected_eta != source_eta:
                raise ValueError("selected_eta is inconsistent with auto-selection source")
            if selected_gamma is not None and selected_gamma != source_gamma:
                raise ValueError("selected_gamma is inconsistent with auto-selection source")
        cases = build_cases(
            args.phase,
            tuple(args.datasets),
            args.epochs,
            tuple(args.seeds),
            selected_eta=selected_eta,
            selected_gamma=selected_gamma,
        )
    except ValueError as exc:
        parser.error(str(exc))

    rows: list[dict] = []
    failures: list[dict] = []
    selection_path = args.output_dir / "selection.json"
    if selection_path.exists():
        selection_path.unlink()
    write_results(args.output_dir, cases, rows, failures)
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
            failures.append({"name": case.name, "error": repr(exc), "traceback": traceback.format_exc()})
            print(f"FAILED: {exc!r}", flush=True)
        finally:
            write_results(args.output_dir, cases, rows, failures)

    if not failures:
        selection = _selection_for_phase(args.phase, rows, selected_eta)
        if selection is not None:
            write_selection(args.output_dir, selection)
    if failures:
        print(f"{len(failures)} experiment(s) failed", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

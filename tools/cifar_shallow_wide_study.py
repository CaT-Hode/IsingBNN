from __future__ import annotations

import hashlib
import json
import math
import statistics
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from training import TrainConfig


ARCHITECTURE = "cifar_shallow_wide"
PHASE1_UPDATE_PROBS = (0.25, 0.3, 0.5, 0.75)
PHASE1_MU_VALUES = (0.125, 0.25, 0.5)
PHASE_DIAGNOSTIC_INTERVALS = {
    "phase0": 1,
    "phase1": 10,
    "phase2": 50,
    "phase3": 50,
}


def inspect_phase0_model_contract() -> dict[str, int]:
    from models.bnn import BinaryConv2d, CIFARShallowWideBNN

    model = CIFARShallowWideBNN()
    return {
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "binary_convolutions": sum(
            isinstance(module, BinaryConv2d) for module in model.modules()
        ),
    }


def _number_token(value: float) -> str:
    normalized = 0.0 if float(value) == 0.0 else float(value)
    return struct.pack(">d", normalized).hex()


def _finite_float(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _positive_int(value: object, *, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_history_value(value: object, *, name: str) -> float:
    try:
        return _finite_float(value, name=name)
    except ValueError as exc:
        raise ValueError(f"History contains non-finite or missing {name}") from exc


def _weighted_history_delta(
    history: Sequence[Mapping[str, object]],
    *,
    delta_key: str,
    count_key: str,
) -> tuple[float | None, int]:
    total = 0.0
    count = 0
    for epoch in history:
        payload = epoch.get("ising_update_loss")
        if not isinstance(payload, Mapping):
            continue
        raw_count = payload.get(count_key, 0)
        if type(raw_count) is not int or raw_count < 0:
            raise ValueError(f"History contains invalid {count_key}")
        if raw_count == 0:
            continue
        delta = _finite_history_value(payload.get(delta_key), name=delta_key)
        total += delta * raw_count
        count += raw_count
    return (total / count if count else None), count


def _weighted_layer_metric(
    history: Sequence[Mapping[str, object]],
    *,
    container_key: str,
    metric_key: str,
) -> tuple[float | None, int]:
    weighted_sum = 0.0
    total_records = 0
    for epoch in history:
        container = epoch.get(container_key)
        if container is None:
            continue
        if not isinstance(container, Mapping):
            raise ValueError(f"History contains invalid {container_key}")
        for layer_name, payload in container.items():
            if not isinstance(payload, Mapping):
                raise ValueError(
                    f"History contains invalid {container_key}.{layer_name}"
                )
            value = payload.get(metric_key)
            if value is None:
                continue
            records = payload.get("num_records", 1)
            if type(records) is not int or records < 0:
                raise ValueError(
                    f"History contains invalid {container_key}.{layer_name}.num_records"
                )
            if records == 0:
                continue
            finite = _finite_history_value(
                value, name=f"{container_key}.{layer_name}.{metric_key}"
            )
            weighted_sum += finite * records
            total_records += records
    return (
        weighted_sum / total_records if total_records else None,
        total_records,
    )


def _history_sum(
    history: Sequence[Mapping[str, object]],
    *,
    container_key: str,
    metric_key: str,
) -> float:
    total = 0.0
    for epoch in history:
        container = epoch.get(container_key)
        if container is None:
            continue
        if not isinstance(container, Mapping):
            raise ValueError(f"History contains invalid {container_key}")
        for layer_name, payload in container.items():
            if not isinstance(payload, Mapping):
                raise ValueError(
                    f"History contains invalid {container_key}.{layer_name}"
                )
            value = payload.get(metric_key)
            if value is not None:
                total += _finite_history_value(
                    value, name=f"{container_key}.{layer_name}.{metric_key}"
                )
    return total


def _max_late_drop(values: Sequence[float]) -> float:
    start = len(values) // 2
    return max(
        (
            max(values[index] - values[index + 1], 0.0)
            for index in range(start, len(values) - 1)
        ),
        default=0.0,
    )


def _complete_j_aug_evidence(
    case: "StudyCase",
    history: Sequence[Mapping[str, object]],
) -> bool | None:
    if case.mode != "ising":
        return None
    observed = False
    logical_bytes_per_element = 4 if case.quant_method == "none" else 1
    for epoch in history:
        compute = epoch.get("ising_compute_stats")
        quantization = epoch.get("ising_quantization_stats")
        if (
            not isinstance(compute, Mapping)
            or not compute
            or not isinstance(quantization, Mapping)
            or set(compute) != set(quantization)
        ):
            return False
        for layer_name, compute_payload in compute.items():
            quant_payload = quantization.get(layer_name)
            if not isinstance(compute_payload, Mapping) or not isinstance(
                quant_payload, Mapping
            ):
                return False
            records = compute_payload.get("num_records")
            width = compute_payload.get("D")
            channels = compute_payload.get("K")
            if (
                type(records) is not int
                or records <= 0
                or type(width) is not int
                or width <= 0
                or type(channels) is not int
                or channels <= 0
            ):
                return False
            expected_elements = records * channels * (width + 1) ** 2
            elements = _finite_history_value(
                compute_payload.get("ising_j_aug_elements"),
                name=f"ising_compute_stats.{layer_name}.ising_j_aug_elements",
            )
            logical_bytes = _finite_history_value(
                compute_payload.get("ising_j_aug_logical_bytes"),
                name=(
                    f"ising_compute_stats.{layer_name}."
                    "ising_j_aug_logical_bytes"
                ),
            )
            quantized_ops = _finite_history_value(
                quant_payload.get("quantized_element_ops"),
                name=(
                    f"ising_quantization_stats.{layer_name}."
                    "quantized_element_ops"
                ),
            )
            expected_quantized_ops = (
                0 if case.quant_method == "none" else expected_elements
            )
            if (
                elements != expected_elements
                or logical_bytes != expected_elements * logical_bytes_per_element
                or quant_payload.get("source") != "augmented_fixed_spin"
                or quant_payload.get("method") != case.quant_method
                or quantized_ops != expected_quantized_ops
            ):
                return False
            observed = True
    return observed


def _post_clip_target_rms(
    history: Sequence[Mapping[str, object]],
) -> tuple[float | None, int]:
    maximum: float | None = None
    count = 0
    for epoch in history:
        state = epoch.get("ising_optimizer_state")
        if not isinstance(state, Mapping):
            continue
        layer_summaries = state.get("target_step_rms")
        if not isinstance(layer_summaries, Mapping):
            continue
        for layer_name, summary in layer_summaries.items():
            if not isinstance(summary, Mapping):
                raise ValueError(
                    f"History contains invalid target_step_rms.{layer_name}"
                )
            for key in ("mean", "min", "max"):
                _finite_history_value(
                    summary.get(key), name=f"target_step_rms.{layer_name}.{key}"
                )
            layer_max = float(summary["max"])
            maximum = layer_max if maximum is None else max(maximum, layer_max)
            count += 1
    return maximum, count


def summarize_history(
    case: "StudyCase",
    history: Sequence[Mapping[str, object]],
    history_path: Path,
    fingerprint: Mapping[str, object],
) -> dict:
    if not history:
        raise ValueError(f"History for {case.name} is incomplete")
    epochs = [row.get("epoch") for row in history]
    if epochs != list(range(1, case.epochs + 1)):
        raise ValueError(f"History for {case.name} is incomplete")
    fingerprint_sha = fingerprint.get("sha256")
    if not isinstance(fingerprint_sha, str) or len(fingerprint_sha) != 64:
        raise ValueError("canonical fingerprint must contain a SHA-256 digest")
    if history[-1].get("trajectory_fingerprint") != fingerprint_sha:
        raise ValueError(f"History for {case.name} has invalid fingerprint provenance")

    accuracies = [
        _finite_history_value(row.get("test_acc"), name="test_acc")
        for row in history
    ]
    losses = [
        _finite_history_value(row.get("train_loss"), name="train_loss")
        for row in history
    ]
    current_delta, current_count = _weighted_history_delta(
        history,
        delta_key="current_batch_loss_delta",
        count_key="current_batch_count",
    )
    next_delta, next_count = _weighted_history_delta(
        history,
        delta_key="next_batch_loss_delta",
        count_key="next_batch_count",
    )
    total_ising_seconds = sum(
        _finite_history_value(
            row.get("ising_step_total_sec", 0.0), name="ising_step_total_sec"
        )
        for row in history
    )
    total_ising_steps = 0
    for row in history:
        steps = row.get("ising_step_count", 0)
        if type(steps) is not int or steps < 0:
            raise ValueError("History contains invalid ising_step_count")
        total_ising_steps += steps
    accepted_hamming, accepted_records = _weighted_layer_metric(
        history,
        container_key="ising_diagnostics",
        metric_key="accepted_hamming_distance",
    )
    proposal_flip, proposal_records = _weighted_layer_metric(
        history,
        container_key="ising_diagnostics",
        metric_key="spin_flip_rate",
    )
    initial_energy, _ = _weighted_layer_metric(
        history,
        container_key="ising_diagnostics",
        metric_key="initial_energy_mean",
    )
    final_energy, _ = _weighted_layer_metric(
        history,
        container_key="ising_diagnostics",
        metric_key="final_energy_mean",
    )
    best_energy, _ = _weighted_layer_metric(
        history,
        container_key="ising_diagnostics",
        metric_key="best_energy_mean",
    )
    energy_drop, _ = _weighted_layer_metric(
        history,
        container_key="ising_diagnostics",
        metric_key="energy_drop_mean",
    )
    accumulator_mean_abs, _ = _weighted_layer_metric(
        history,
        container_key="ising_diagnostics",
        metric_key="accumulator_mean_abs",
    )
    accumulator_saturation, _ = _weighted_layer_metric(
        history,
        container_key="ising_diagnostics",
        metric_key="accumulator_saturation_rate",
    )
    accumulator_reset, _ = _weighted_layer_metric(
        history,
        container_key="ising_diagnostics",
        metric_key="accumulator_reset_rate",
    )
    max_post_clip_target_rms, post_clip_target_rms_count = (
        _post_clip_target_rms(history) if case.mode == "ising" else (None, 0)
    )
    complete_j_aug_evidence = _complete_j_aug_evidence(case, history)
    if case.mode == "ising" and (
        accepted_records == 0
        or proposal_records == 0
        or accepted_hamming is None
        or proposal_flip is None
        or initial_energy is None
        or final_energy is None
        or best_energy is None
        or energy_drop is None
    ):
        raise ValueError(
            f"History for {case.name} has missing or frozen Ising diagnostics"
        )
    peak_allocated = max(
        _finite_history_value(
            row.get("peak_memory_allocated_mb", 0.0),
            name="peak_memory_allocated_mb",
        )
        for row in history
    )
    peak_reserved = max(
        _finite_history_value(
            row.get("peak_memory_reserved_mb", 0.0),
            name="peak_memory_reserved_mb",
        )
        for row in history
    )
    device_total = max(
        _finite_history_value(
            row.get("device_total_memory_mb", 0.0),
            name="device_total_memory_mb",
        )
        for row in history
    )
    tail = accuracies[-min(5, len(accuracies)) :]
    return {
        **asdict(case),
        "name": case.name,
        "variant": case.variant,
        "complete": True,
        "fingerprint_valid": True,
        "config_fingerprint": fingerprint_sha,
        "trajectory_fingerprint": fingerprint_sha,
        "history_path": str(Path(history_path)),
        "accuracy_auc": sum(accuracies),
        "final_test_acc": accuracies[-1],
        "best_test_acc": max(accuracies),
        "worst_tail_accuracy": min(tail),
        "late_drop_pp": _max_late_drop(accuracies),
        "final_train_loss": losses[-1],
        "current_batch_loss_count": current_count,
        "mean_current_batch_loss_delta": current_delta,
        "next_batch_loss_count": next_count,
        "mean_next_batch_loss_delta": next_delta,
        "mean_ising_step_sec": (
            total_ising_seconds / total_ising_steps if total_ising_steps else 0.0
        ),
        "mean_ising_time_per_sweep_sec": (
            total_ising_seconds / (total_ising_steps * case.sweeps)
            if total_ising_steps and case.mode == "ising"
            else 0.0
        ),
        "mean_accepted_hamming": accepted_hamming,
        "accepted_hamming_record_count": accepted_records,
        "mean_proposal_spin_flip_rate": proposal_flip,
        "proposal_spin_flip_record_count": proposal_records,
        "mean_initial_energy": initial_energy,
        "mean_final_energy": final_energy,
        "mean_best_energy": best_energy,
        "mean_energy_drop": energy_drop,
        "mean_accumulator_abs": accumulator_mean_abs,
        "mean_accumulator_saturation_rate": accumulator_saturation,
        "mean_accumulator_reset_rate": accumulator_reset,
        "complete_j_aug_evidence": complete_j_aug_evidence,
        "post_clip_target_rms_count": post_clip_target_rms_count,
        "max_post_clip_target_rms": max_post_clip_target_rms,
        "quantized_element_ops": _history_sum(
            history,
            container_key="ising_quantization_stats",
            metric_key="quantized_element_ops",
        ),
        "j_aug_elements": _history_sum(
            history,
            container_key="ising_compute_stats",
            metric_key="ising_j_aug_elements",
        ),
        "j_aug_logical_bytes": _history_sum(
            history,
            container_key="ising_compute_stats",
            metric_key="ising_j_aug_logical_bytes",
        ),
        "peak_memory_allocated_mb": peak_allocated,
        "peak_memory_reserved_mb": peak_reserved,
        "device_total_memory_mb": device_total,
        "frozen": (
            case.mode == "ising"
            and accepted_hamming == 0.0
            and proposal_flip is not None
            and proposal_flip > 0.0
        ),
    }


def evaluate_phase0_gate(
    rows: Sequence[Mapping[str, object]],
    *,
    model_contract: Mapping[str, object] | None = None,
) -> dict:
    contract = (
        inspect_phase0_model_contract()
        if model_contract is None
        else dict(model_contract)
    )
    total_parameters = contract.get("total_parameters")
    binary_convolutions = contract.get("binary_convolutions")
    if total_parameters != 284_464:
        raise ValueError(
            f"Phase 0 model parameter count must be 284464, got {total_parameters}"
        )
    if binary_convolutions != 8:
        raise ValueError(
            f"Phase 0 binary convolution count must be 8, got {binary_convolutions}"
        )
    if len(rows) != 3:
        raise ValueError(f"Phase 0 requires exactly 3 rows, got {len(rows)}")

    expected_variants = {"classic", "no_accumulator_low", "accumulator_low"}
    variants = {row.get("variant") for row in rows}
    if variants != expected_variants:
        raise ValueError(f"Phase 0 variants are invalid: {sorted(map(str, variants))}")
    rows_by_variant = {str(row["variant"]): row for row in rows}
    expected_configs = {
        "classic": {
            "mode": "classic",
            "quant_method": "none",
            "accumulator_bits": 0,
            "accumulator_mu": 0.0,
            "update_prob": 1.0,
            "sweeps": 1,
        },
        "no_accumulator_low": {
            "mode": "ising",
            "quant_method": "int_sym_augmented",
            "accumulator_bits": 0,
            "accumulator_mu": 0.0,
            "update_prob": 0.5,
            "sweeps": 4,
        },
        "accumulator_low": {
            "mode": "ising",
            "quant_method": "int_sym_augmented",
            "accumulator_bits": 4,
            "accumulator_mu": 0.25,
            "update_prob": 0.5,
            "sweeps": 4,
        },
    }
    for variant, expected in expected_configs.items():
        row = rows_by_variant[variant]
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Phase 0 {variant} configuration is invalid")
    if {row.get("epochs") for row in rows} != {2}:
        raise ValueError("Phase 0 requires exactly two target epochs")
    if len({row.get("seed") for row in rows}) != 1:
        raise ValueError("Phase 0 cases must use one matched seed")

    memory_ratios: dict[str, float] = {}
    for row in rows:
        name = row.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Phase 0 row is missing name")
        if row.get("phase") != "phase0":
            raise ValueError(f"Phase 0 row has wrong phase: {name}")
        if row.get("complete") is not True or row.get("fingerprint_valid") is not True:
            raise ValueError(f"Phase 0 row is incomplete or fingerprint-invalid: {name}")
        _finite_float(row.get("final_test_acc"), name=f"{name}.final_test_acc")
        _finite_float(row.get("final_train_loss"), name=f"{name}.final_train_loss")

        quantized_ops = _finite_float(
            row.get("quantized_element_ops"), name=f"{name}.quantized_element_ops"
        )
        quant_method = row.get("quant_method")
        if quant_method == "int_sym_augmented" and quantized_ops <= 0.0:
            raise ValueError(f"Phase 0 INT8 row has zero quantized operations: {name}")
        if quant_method == "none" and quantized_ops != 0.0:
            raise ValueError(
                f"Phase 0 unquantized row has nonzero quantized operations: {name}"
            )

        if row.get("mode") == "ising":
            if row.get("complete_j_aug_evidence") is not True:
                raise ValueError(f"Phase 0 row lacks complete J_aug evidence: {name}")
            post_clip_count = row.get("post_clip_target_rms_count")
            if type(post_clip_count) is not int or post_clip_count <= 0:
                raise ValueError(f"Phase 0 row lacks post-clip RMS evidence: {name}")
            max_post_clip = _finite_float(
                row.get("max_post_clip_target_rms"),
                name=f"{name}.max_post_clip_target_rms",
            )
            if max_post_clip < 0.0 or max_post_clip > 0.25 + 1e-7:
                raise ValueError(f"Phase 0 post-clip RMS is outside [0, 0.25]: {name}")
            for metric, label in (
                ("mean_accumulator_saturation_rate", "saturation"),
                ("mean_accumulator_reset_rate", "reset"),
            ):
                value = _finite_float(row.get(metric), name=f"{name}.{metric}")
                if not 0.0 <= value <= 1.0:
                    raise ValueError(
                        f"Phase 0 accumulator {label} diagnostic is outside [0, 1]: {name}"
                    )

        allocated = _finite_float(
            row.get("peak_memory_allocated_mb"),
            name=f"{name}.peak_memory_allocated_mb",
        )
        reserved = _finite_float(
            row.get("peak_memory_reserved_mb"),
            name=f"{name}.peak_memory_reserved_mb",
        )
        capacity = _finite_float(
            row.get("device_total_memory_mb"),
            name=f"{name}.device_total_memory_mb",
        )
        if allocated < 0.0 or reserved < 0.0 or capacity <= 0.0:
            raise ValueError(f"Phase 0 CUDA memory metrics are invalid: {name}")
        ratio = reserved / capacity
        if ratio > 0.9:
            raise ValueError(f"Phase 0 reserved CUDA memory exceeds 90%: {name}")
        memory_ratios[name] = ratio

    return {
        "passed": True,
        "case_count": len(rows),
        "case_names": sorted(memory_ratios),
        "model_contract": {
            "total_parameters": total_parameters,
            "binary_convolutions": binary_convolutions,
        },
        "reserved_memory_ratio_by_case": dict(sorted(memory_ratios.items())),
        "max_reserved_memory_ratio": max(memory_ratios.values()),
    }


_PHASE1_RANKING_METRICS = (
    "accuracy_auc",
    "final_test_acc",
    "worst_tail_accuracy",
    "late_drop_pp",
    "mean_ising_step_sec",
    "update_prob",
    "sweeps",
    "accumulator_mu",
)


def rank_phase1_candidates(rows: Sequence[Mapping[str, object]]) -> list[dict]:
    if not rows:
        raise ValueError("Phase 1 ranking requires at least one candidate")
    names: set[str] = set()
    candidates: list[dict] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Phase 1 candidate must be a mapping")
        name = row.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Phase 1 candidate is missing name")
        if name in names:
            raise ValueError(f"Duplicate Phase 1 candidate: {name}")
        names.add(name)
        if row.get("complete") is not True:
            raise ValueError(f"Phase 1 candidate {name} is incomplete")
        if row.get("frozen") is not False:
            raise ValueError(f"Phase 1 candidate {name} is frozen")
        if row.get("fingerprint_valid") is not True:
            raise ValueError(f"Phase 1 candidate {name} has invalid fingerprint")
        candidate = dict(row)
        for metric in _PHASE1_RANKING_METRICS:
            candidate[metric] = _finite_float(
                candidate.get(metric), name=f"{name}.{metric}"
            )
        count = candidate.get("next_batch_loss_count")
        if type(count) is not int or count < 0:
            raise ValueError(f"{name}.next_batch_loss_count must be non-negative")
        candidates.append(candidate)

    use_loss = all(row["next_batch_loss_count"] >= 20 for row in candidates)
    if use_loss:
        for row in candidates:
            row["mean_next_batch_loss_delta"] = _finite_float(
                row.get("mean_next_batch_loss_delta"),
                name=f"{row['name']}.mean_next_batch_loss_delta",
            )
    candidates.sort(
        key=lambda row: (
            -row["accuracy_auc"],
            -row["final_test_acc"],
            -row["worst_tail_accuracy"],
            row["late_drop_pp"],
            row["mean_next_batch_loss_delta"] if use_loss else 0.0,
            row["mean_ising_step_sec"],
            row["update_prob"],
            row["sweeps"],
            row["accumulator_mu"],
        )
    )
    return [
        row | {"rank": rank, "loss_ranking_used": use_loss}
        for rank, row in enumerate(candidates, start=1)
    ]


def _canonical_digest(payload: object) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _row_fingerprint(row: Mapping[str, object]) -> str:
    return _canonical_digest(
        {key: value for key, value in row.items() if key != "row_fingerprint"}
    )


def _config_fingerprint(row: Mapping[str, object]) -> str:
    value = row.get("config_fingerprint")
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value.lower())
    ):
        raise ValueError(
            f"Candidate {row.get('name')!r} has invalid configuration fingerprint"
        )
    return value.lower()


def _source_provenance(rows: Sequence[Mapping[str, object]]) -> dict:
    row_fingerprints: dict[str, str] = {}
    config_fingerprints: dict[str, str] = {}
    for row in rows:
        name = row.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Selection source row is missing name")
        if name in row_fingerprints:
            raise ValueError(f"Duplicate selection source row: {name}")
        row_fingerprints[name] = _row_fingerprint(row)
        config_fingerprints[name] = _config_fingerprint(row)
    row_fingerprints = dict(sorted(row_fingerprints.items()))
    config_fingerprints = dict(sorted(config_fingerprints.items()))
    source_payload = [
        {
            "name": name,
            "row_fingerprint": row_fingerprints[name],
            "config_fingerprint": config_fingerprints[name],
        }
        for name in row_fingerprints
    ]
    return {
        "source_row_fingerprints": row_fingerprints,
        "source_config_fingerprints": config_fingerprints,
        "source_fingerprint": _canonical_digest(source_payload),
    }


def validate_selection_provenance(
    selection: Mapping[str, object],
    rows: Sequence[Mapping[str, object]],
    *,
    expected_phase: str | None = None,
) -> Mapping[str, object]:
    if not isinstance(selection, Mapping):
        raise ValueError("selection must be a mapping")
    if expected_phase is not None and selection.get("phase") != expected_phase:
        raise ValueError(
            f"Selection provenance expected {expected_phase}, found "
            f"{selection.get('phase')}"
        )
    actual = _source_provenance(rows)
    expected_configs = selection.get("source_config_fingerprints")
    if expected_configs != actual["source_config_fingerprints"]:
        raise ValueError("Selection configuration fingerprint provenance changed")
    expected_rows = selection.get("source_row_fingerprints")
    if expected_rows != actual["source_row_fingerprints"]:
        raise ValueError("Selection source row provenance changed")
    if selection.get("source_fingerprint") != actual["source_fingerprint"]:
        raise ValueError("Selection aggregate source fingerprint changed")
    return selection


def select_phase1(rows: Sequence[Mapping[str, object]]) -> dict:
    ranking = rank_phase1_candidates(rows)
    selected = ranking[0]
    provenance = _source_provenance(rows)
    return {
        "phase": "phase1",
        "selection_basis": "deterministic_low_sweep_int8",
        "ranking_rule": [
            "accuracy_auc_desc",
            "final_test_acc_desc",
            "worst_tail_accuracy_desc",
            "late_drop_pp_asc",
            "mean_next_batch_loss_delta_asc_if_all_cases_have_20",
            "mean_ising_step_sec_asc",
            "update_prob_asc",
            "sweeps_asc",
            "accumulator_mu_asc",
        ],
        "loss_ranking_used": ranking[0]["loss_ranking_used"],
        "selected_low": {
            "update_prob": selected["update_prob"],
            "sweeps": int(selected["sweeps"]),
            "accumulator_mu": selected["accumulator_mu"],
        },
        "ranking": ranking,
        **provenance,
    }


_PHASE2_COHORT_METRICS = (
    "accuracy_auc",
    "final_test_acc",
    "worst_tail_accuracy",
    "late_drop_pp",
)


def _phase2_candidate(row: Mapping[str, object]) -> bool:
    return (
        row.get("mode") == "ising"
        and row.get("quant_method") == "int_sym_augmented"
        and row.get("accumulator_bits") == 4
        and row.get("sweeps") in {4, 8}
    )


def _validate_phase2_row(row: Mapping[str, object]) -> None:
    name = row.get("name")
    if row.get("complete") is not True:
        raise ValueError(f"Phase 2 candidate {name} is incomplete")
    if row.get("frozen") is not False:
        raise ValueError(f"Phase 2 candidate {name} is frozen")
    if row.get("fingerprint_valid") is not True:
        raise ValueError(f"Phase 2 candidate {name} has invalid fingerprint")
    _config_fingerprint(row)
    for metric in _PHASE2_COHORT_METRICS:
        _finite_float(row.get(metric), name=f"{name}.{metric}")
    count = row.get("next_batch_loss_count")
    if type(count) is not int or count < 0:
        raise ValueError(f"{name}.next_batch_loss_count must be non-negative")
    if count:
        _finite_float(
            row.get("mean_next_batch_loss_delta"),
            name=f"{name}.mean_next_batch_loss_delta",
        )


def select_phase2(
    rows: Sequence[Mapping[str, object]],
    phase1_selection: Mapping[str, object],
) -> dict:
    phase1_low = _selected_low(phase1_selection)
    if phase1_selection.get("phase") != "phase1":
        raise ValueError("Phase 2 requires Phase 1 selection provenance")
    prior_source = phase1_selection.get("source_fingerprint")
    if not isinstance(prior_source, str) or len(prior_source) != 64:
        raise ValueError("Phase 1 selection is missing source fingerprint")

    names: set[str] = set()
    classic_by_seed: dict[int, Mapping[str, object]] = {}
    grouped: dict[tuple[float, int, float], dict[int, Mapping[str, object]]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Phase 2 row must be a mapping")
        name = row.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Phase 2 row is missing name")
        if name in names:
            raise ValueError(f"Duplicate Phase 2 row: {name}")
        names.add(name)
        if row.get("mode") == "classic":
            if row.get("complete") is not True or row.get("fingerprint_valid") is not True:
                raise ValueError(f"Phase 2 classic row {name} is invalid")
            _config_fingerprint(row)
            _finite_float(row.get("final_test_acc"), name=f"{name}.final_test_acc")
            seed = row.get("seed")
            if type(seed) is not int or seed in classic_by_seed:
                raise ValueError(f"Duplicate or invalid Phase 2 classic seed: {seed}")
            classic_by_seed[seed] = row
        elif _phase2_candidate(row):
            _validate_phase2_row(row)
            seed = row.get("seed")
            if type(seed) is not int:
                raise ValueError(f"Phase 2 candidate {name} has invalid seed")
            key = (
                _finite_float(row.get("update_prob"), name=f"{name}.update_prob"),
                int(row["sweeps"]),
                _finite_float(
                    row.get("accumulator_mu"), name=f"{name}.accumulator_mu"
                ),
            )
            cohort = grouped.setdefault(key, {})
            if seed in cohort:
                raise ValueError(f"Duplicate Phase 2 candidate cohort seed: {key}, {seed}")
            cohort[seed] = row

    if not classic_by_seed or not grouped:
        raise ValueError("Phase 2 selection requires classic and deployable cohorts")
    expected_seeds = set(classic_by_seed)
    for key, cohort in grouped.items():
        if set(cohort) != expected_seeds:
            raise ValueError(f"Phase 2 candidate cohort is incomplete: {key}")

    all_candidate_rows = [
        row for cohort in grouped.values() for row in cohort.values()
    ]
    use_loss = all(
        row["next_batch_loss_count"] >= 20 for row in all_candidate_rows
    )
    ranking: list[dict] = []
    classic_mean = statistics.fmean(
        _finite_float(row["final_test_acc"], name="classic.final_test_acc")
        for row in classic_by_seed.values()
    )
    for (update_prob, sweeps, accumulator_mu), cohort_by_seed in grouped.items():
        cohort = list(cohort_by_seed.values())
        mean_final = statistics.fmean(float(row["final_test_acc"]) for row in cohort)
        mean_loss = (
            statistics.fmean(
                float(row["mean_next_batch_loss_delta"]) for row in cohort
            )
            if all(row["next_batch_loss_count"] > 0 for row in cohort)
            else None
        )
        ranking.append(
            {
                "update_prob": update_prob,
                "sweeps": sweeps,
                "accumulator_mu": accumulator_mu,
                "seeds": sorted(cohort_by_seed),
                "case_count": len(cohort),
                "mean_final_test_acc": mean_final,
                "gap_pp": classic_mean - mean_final,
                "mean_accuracy_auc": statistics.fmean(
                    float(row["accuracy_auc"]) for row in cohort
                ),
                "mean_worst_tail_accuracy": statistics.fmean(
                    float(row["worst_tail_accuracy"]) for row in cohort
                ),
                "mean_late_drop_pp": statistics.fmean(
                    float(row["late_drop_pp"]) for row in cohort
                ),
                "mean_next_batch_loss_delta": mean_loss,
                "loss_ranking_used": use_loss,
            }
        )
    ranking.sort(
        key=lambda cohort: (
            -cohort["mean_final_test_acc"],
            cohort["gap_pp"],
            -cohort["mean_accuracy_auc"],
            -cohort["mean_worst_tail_accuracy"],
            cohort["mean_late_drop_pp"],
            cohort["mean_next_batch_loss_delta"] if use_loss else 0.0,
            cohort["sweeps"],
            cohort["update_prob"],
            cohort["accumulator_mu"],
        )
    )
    selected = ranking[0]
    selected_low = {
        "update_prob": selected["update_prob"],
        "sweeps": selected["sweeps"],
        "accumulator_mu": selected["accumulator_mu"],
    }
    selected_gate_rows = [
        row
        for row in rows
        if row.get("complete") is True
        and row.get("fingerprint_valid") is True
        and row.get("frozen") is False
        and row.get("accumulator_bits") == 4
        and row.get("quant_method") == "int_sym_augmented"
        and row.get("update_prob") == selected_low["update_prob"]
        and row.get("accumulator_mu") == selected_low["accumulator_mu"]
        and row.get("sweeps") in {selected_low["sweeps"], 100}
    ]
    high_sweep_gate = evaluate_high_sweep_gate(
        selected_gate_rows, selected_low
    )
    return {
        "phase": "phase2",
        "selection_basis": "deterministic_low_sweep_int8",
        "prior_phase1_source_fingerprint": prior_source,
        "phase1_selected_low": {
            "update_prob": phase1_low[0],
            "sweeps": phase1_low[1],
            "accumulator_mu": phase1_low[2],
        },
        "selected_low": selected_low,
        "loss_ranking_used": use_loss,
        "ranking_rule": [
            "mean_final_test_acc_desc",
            "gap_pp_asc",
            "mean_accuracy_auc_desc",
            "mean_worst_tail_accuracy_desc",
            "mean_late_drop_pp_asc",
            "mean_next_batch_loss_delta_asc_if_all_cases_have_20",
            "sweeps_asc",
            "update_prob_asc",
            "accumulator_mu_asc",
        ],
        "ranking": ranking,
        "high_sweep_gate": high_sweep_gate,
        **_source_provenance(rows),
    }


def _gate_mean(rows: Sequence[Mapping[str, object]], metric: str) -> float:
    return statistics.fmean(
        _finite_float(row.get(metric), name=f"high_sweep_gate.{metric}")
        for row in rows
    )


def evaluate_high_sweep_gate(
    rows: Sequence[Mapping[str, object]],
    selected_low: Mapping[str, object],
) -> dict:
    if not isinstance(selected_low, Mapping):
        raise ValueError("selected_low must be a mapping")
    try:
        update_prob = selected_low["update_prob"]
        sweeps = selected_low["sweeps"]
        accumulator_mu = selected_low["accumulator_mu"]
    except KeyError as exc:
        raise ValueError(f"selected_low is missing {exc.args[0]}") from exc
    selected_prob, selected_sweeps, selected_mu = _validate_selected_low_values(
        update_prob,
        sweeps,
        accumulator_mu=accumulator_mu,
    )

    low_rows: list[Mapping[str, object]] = []
    high_rows: list[Mapping[str, object]] = []
    identities: set[tuple[object, object]] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("high-sweep gate rows must be mappings")
        identity = (row.get("variant"), row.get("seed"))
        if identity in identities:
            raise ValueError(f"Duplicate high-sweep gate row: {identity}")
        identities.add(identity)
        if row.get("accumulator_bits") != 4:
            continue
        row_prob = _finite_float(
            row.get("update_prob"), name="high_sweep_gate.update_prob"
        )
        row_mu = _finite_float(
            row.get("accumulator_mu"), name="high_sweep_gate.accumulator_mu"
        )
        if row_prob != selected_prob or row_mu != selected_mu:
            continue
        row_sweeps = row.get("sweeps")
        if row_sweeps == selected_sweeps:
            low_rows.append(row)
        elif row_sweeps == 100:
            high_rows.append(row)

    empty_routes = {
        "auc_relative_gain": False,
        "final_accuracy_gain": False,
        "hamming_loss": False,
    }
    if not low_rows or not high_rows:
        return {
            "advanced": False,
            "available": False,
            "reason": "matched low/100-sweep evidence is incomplete",
            "routes": empty_routes,
            "auc_route": False,
            "accuracy_route": False,
            "hamming_route": False,
            "evidence": {
                "selected_low": {
                    "update_prob": selected_prob,
                    "sweeps": selected_sweeps,
                    "accumulator_mu": selected_mu,
                },
                "low_case_count": len(low_rows),
                "high_case_count": len(high_rows),
            },
        }
    low_seeds = {row.get("seed") for row in low_rows}
    high_seeds = {row.get("seed") for row in high_rows}
    if low_seeds != high_seeds or len(low_rows) != len(high_rows):
        return {
            "advanced": False,
            "available": False,
            "reason": "low/100-sweep seed cohorts do not match",
            "routes": empty_routes,
            "auc_route": False,
            "accuracy_route": False,
            "hamming_route": False,
            "evidence": {
                "selected_low": {
                    "update_prob": selected_prob,
                    "sweeps": selected_sweeps,
                    "accumulator_mu": selected_mu,
                },
                "low_seeds": sorted(low_seeds),
                "high_seeds": sorted(high_seeds),
            },
        }

    auc_low = _gate_mean(low_rows, "accuracy_auc")
    auc_100 = _gate_mean(high_rows, "accuracy_auc")
    if auc_low <= 0.0:
        raise ValueError("high-sweep gate requires positive low-sweep AUC")
    final_low = _gate_mean(low_rows, "final_test_acc")
    final_100 = _gate_mean(high_rows, "final_test_acc")
    hamming_low = _gate_mean(low_rows, "mean_accepted_hamming")
    hamming_100 = _gate_mean(high_rows, "mean_accepted_hamming")
    next_low = _gate_mean(low_rows, "mean_next_batch_loss_delta")
    next_100 = _gate_mean(high_rows, "mean_next_batch_loss_delta")
    counts: list[int] = []
    for row in (*low_rows, *high_rows):
        count = row.get("next_batch_loss_count")
        if type(count) is not int or count < 0:
            raise ValueError(
                "high-sweep gate next_batch_loss_count must be non-negative"
            )
        counts.append(count)
    matched_loss_count = min(counts)

    auc_relative_gain = (auc_100 - auc_low) / auc_low
    final_gain_pp = final_100 - final_low
    final_regression_pp = final_low - final_100
    hamming_threshold = max(1.25 * hamming_low, hamming_low + 0.001)
    auc_route = auc_relative_gain >= 0.01
    accuracy_route = final_gain_pp >= 1.0
    hamming_route = (
        hamming_100 >= hamming_threshold
        and next_100 <= next_low - 0.005
        and next_100 <= 0.0
        and final_regression_pp <= 0.5
        and matched_loss_count >= 20
    )
    routes = {
        "auc_relative_gain": auc_route,
        "final_accuracy_gain": accuracy_route,
        "hamming_loss": hamming_route,
    }
    return {
        "advanced": any(routes.values()),
        "available": True,
        "routes": routes,
        "auc_route": auc_route,
        "accuracy_route": accuracy_route,
        "hamming_route": hamming_route,
        "evidence": {
            "selected_low": {
                "update_prob": selected_prob,
                "sweeps": selected_sweeps,
                "accumulator_mu": selected_mu,
            },
            "seeds": sorted(low_seeds),
            "auc_low": auc_low,
            "auc_100": auc_100,
            "auc_relative_gain": auc_relative_gain,
            "final_low": final_low,
            "final_100": final_100,
            "final_gain_pp": final_gain_pp,
            "final_regression_pp": final_regression_pp,
            "hamming_low": hamming_low,
            "hamming_100": hamming_100,
            "hamming_threshold": hamming_threshold,
            "next_batch_loss_delta_low": next_low,
            "next_batch_loss_delta_100": next_100,
            "matched_loss_count": matched_loss_count,
            "auc_relative_gain_threshold": 0.01,
            "final_accuracy_gain_threshold_pp": 1.0,
            "next_batch_loss_improvement_threshold": 0.005,
            "max_final_regression_pp": 0.5,
            "minimum_loss_observations_per_case": 20,
        },
    }


@dataclass(frozen=True, slots=True)
class HardwareTimingAssumptions:
    sweep_latency_ns: float
    matrix_load_bandwidth_gbps: float
    parallel_output_channels: int

    def __post_init__(self) -> None:
        latency = _finite_float(
            self.sweep_latency_ns, name="sweep_latency_ns"
        )
        bandwidth = _finite_float(
            self.matrix_load_bandwidth_gbps,
            name="matrix_load_bandwidth_gbps",
        )
        channels = _positive_int(
            self.parallel_output_channels,
            name="parallel_output_channels",
        )
        if latency <= 0.0:
            raise ValueError("sweep_latency_ns must be positive")
        if bandwidth <= 0.0:
            raise ValueError("matrix_load_bandwidth_gbps must be positive")
        object.__setattr__(self, "sweep_latency_ns", latency)
        object.__setattr__(self, "matrix_load_bandwidth_gbps", bandwidth)
        object.__setattr__(self, "parallel_output_channels", channels)


def project_pbit_time(
    layer_stats: Sequence[Mapping[str, object]],
    assumptions: HardwareTimingAssumptions,
) -> dict:
    if not isinstance(assumptions, HardwareTimingAssumptions):
        raise ValueError("assumptions must be HardwareTimingAssumptions")
    total_load_seconds = 0.0
    total_solve_seconds = 0.0
    for index, layer in enumerate(layer_stats):
        if not isinstance(layer, Mapping):
            raise ValueError(f"layer_stats[{index}] must be a mapping")
        calls = _positive_int(
            layer.get("num_records"), name=f"layer_stats[{index}].num_records"
        )
        channels = _positive_int(
            layer.get("K"), name=f"layer_stats[{index}].K"
        )
        sweeps = _positive_int(
            layer.get("sweeps"), name=f"layer_stats[{index}].sweeps"
        )
        logical_bytes = _finite_float(
            layer.get("ising_j_aug_logical_bytes_per_batch"),
            name=(
                f"layer_stats[{index}]."
                "ising_j_aug_logical_bytes_per_batch"
            ),
        )
        if logical_bytes < 0.0:
            raise ValueError("logical matrix bytes must be non-negative")
        waves = math.ceil(channels / assumptions.parallel_output_channels)
        load_seconds = logical_bytes / (
            assumptions.matrix_load_bandwidth_gbps * 1e9
        )
        solve_seconds = (
            waves * sweeps * assumptions.sweep_latency_ns * 1e-9
        )
        total_load_seconds += calls * load_seconds
        total_solve_seconds += calls * solve_seconds
    return {
        "timing_kind": "projected_sensitivity",
        "measured": False,
        "projected_pbit_seconds": total_load_seconds + total_solve_seconds,
        "projected_matrix_load_seconds": total_load_seconds,
        "projected_solve_seconds": total_solve_seconds,
        "sweep_latency_ns": assumptions.sweep_latency_ns,
        "matrix_load_bandwidth_gbps": (
            assumptions.matrix_load_bandwidth_gbps
        ),
        "parallel_output_channels": assumptions.parallel_output_channels,
    }


@dataclass(frozen=True, slots=True)
class StudyCase:
    phase: str
    mode: str
    quant_method: str
    accumulator_bits: int
    accumulator_mu: float
    update_prob: float
    sweeps: int
    epochs: int
    seed: int

    def __post_init__(self) -> None:
        if self.phase not in PHASE_DIAGNOSTIC_INTERVALS:
            raise ValueError(f"Unsupported phase: {self.phase}")
        if self.mode not in {"classic", "ising"}:
            raise ValueError(f"Unsupported mode: {self.mode}")
        if self.quant_method not in {"none", "int_sym_augmented"}:
            raise ValueError(f"Unsupported quant_method: {self.quant_method}")
        if type(self.accumulator_bits) is not int:
            raise ValueError("accumulator_bits must be a built-in int")
        if self.accumulator_bits not in {0, 4}:
            raise ValueError("accumulator_bits must be 0 or 4")

        accumulator_mu = _finite_float(
            self.accumulator_mu, name="accumulator_mu"
        )
        if accumulator_mu < 0.0:
            raise ValueError("accumulator_mu must be non-negative")
        if accumulator_mu == 0.0:
            accumulator_mu = 0.0
        update_prob = _finite_float(self.update_prob, name="update_prob")
        if not 0.0 < update_prob <= 1.0:
            raise ValueError("update_prob must be in (0, 1]")
        object.__setattr__(self, "accumulator_mu", accumulator_mu)
        object.__setattr__(self, "update_prob", update_prob)
        _positive_int(self.sweeps, name="sweeps")
        _positive_int(self.epochs, name="epochs")
        _positive_int(self.seed, name="seed")

        if self.mode == "classic" and (
            self.quant_method != "none"
            or self.accumulator_bits != 0
            or accumulator_mu != 0.0
            or update_prob != 1.0
            or self.sweeps != 1
        ):
            raise ValueError(
                "classic cases require quant_method='none', accumulator_bits=0, "
                "accumulator_mu=0.0, update_prob=1.0, and sweeps=1"
            )
        minimum = math.ceil(1.0 / update_prob)
        if self.mode == "ising" and self.sweeps < minimum:
            raise ValueError(
                f"sweeps={self.sweeps} is below ceil(1/update_prob)={minimum}"
            )

    @property
    def name(self) -> str:
        return (
            f"{ARCHITECTURE}_{self.phase}_{self.mode}_acc{self.accumulator_bits}_"
            f"q{self.quant_method}_p{_number_token(self.update_prob)}_"
            f"s{self.sweeps}_mu{_number_token(self.accumulator_mu)}_"
            f"e{self.epochs}_seed{self.seed}"
        )

    @property
    def variant(self) -> str:
        if self.mode == "classic":
            return "classic"
        if self.sweeps == 100:
            return (
                "accumulator_100"
                if self.accumulator_bits == 4
                else "no_accumulator_100"
            )
        if self.accumulator_bits == 0:
            return "no_accumulator_low"
        if self.quant_method == "none":
            return "accumulator_unquantized"
        return "accumulator_low"


def build_config(
    case: StudyCase,
    output_dir: Path,
    diagnostics_interval: int,
    max_train_batches: int | None,
    max_test_batches: int | None,
) -> TrainConfig:
    expected_interval = PHASE_DIAGNOSTIC_INTERVALS[case.phase]
    if diagnostics_interval != expected_interval:
        raise ValueError(
            f"{case.phase} requires diagnostics_interval={expected_interval}"
        )
    if type(diagnostics_interval) is not int or diagnostics_interval <= 0:
        raise ValueError("diagnostics_interval must be a positive integer")

    run_dir = Path(output_dir) / "runs" / case.name
    is_ising = case.mode == "ising"
    return TrainConfig(
        experiment_name=case.name,
        mode=case.mode,
        dataset="cifar10",
        model_variant=ARCHITECTURE,
        epochs=case.epochs,
        batch_size=256,
        lr=0.01,
        num_workers=2,
        drop_last_train=True,
        seed=case.seed,
        history_path=str(run_dir / "history.json"),
        checkpoint_path=str(run_dir / "model.pt"),
        status_path=str(run_dir / "status.json"),
        weight_decay=1e-4,
        stem_dropout=0.08,
        head_dropout=0.2,
        label_smoothing=0.0,
        ising_sweeps=case.sweeps,
        ising_beta_init=1.0,
        ising_beta_final=10.0,
        ising_beta_sweep_schedule="cosine",
        ising_beta_init_schedule="constant",
        ising_beta_init_end=None,
        ising_update_prob=case.update_prob,
        ising_update_mode="probabilistic",
        ising_eta=0.1,
        ising_eta_schedule="lr_ratio",
        ising_gamma=0.1,
        ising_target_ema_decay=0.99,
        ising_target_rms_floor=1e-8,
        ising_target_step_rms_max=0.25,
        ising_stage_wise=True,
        ising_force_scale_mode="theoretical_bound",
        ising_diagnostics=is_ising,
        ising_diagnostics_interval=1,
        ising_int_mac_diagnostics=False,
        ising_coupling_quant_method=case.quant_method,
        ising_coupling_quant_bits=8,
        ising_accumulator_bits=case.accumulator_bits,
        ising_accumulator_mu=case.accumulator_mu,
        ising_accumulator_deadzone=0.25,
        ising_loss_diagnostics=is_ising,
        ising_loss_diagnostics_interval=diagnostics_interval,
        compile_model=False,
        max_train_batches_per_epoch=max_train_batches,
        max_test_batches=max_test_batches,
    )


def _classic_case(phase: str, *, epochs: int, seed: int) -> StudyCase:
    return StudyCase(
        phase=phase,
        mode="classic",
        quant_method="none",
        accumulator_bits=0,
        accumulator_mu=0.0,
        update_prob=1.0,
        sweeps=1,
        epochs=epochs,
        seed=seed,
    )


def _ising_case(
    phase: str,
    *,
    quant_method: str = "int_sym_augmented",
    accumulator_bits: int,
    accumulator_mu: float,
    update_prob: float,
    sweeps: int,
    epochs: int,
    seed: int,
) -> StudyCase:
    return StudyCase(
        phase=phase,
        mode="ising",
        quant_method=quant_method,
        accumulator_bits=accumulator_bits,
        accumulator_mu=accumulator_mu,
        update_prob=update_prob,
        sweeps=sweeps,
        epochs=epochs,
        seed=seed,
    )


def build_phase0_cases(*, epochs: int, seed: int) -> tuple[StudyCase, ...]:
    return (
        _classic_case("phase0", epochs=epochs, seed=seed),
        _ising_case(
            "phase0",
            accumulator_bits=0,
            accumulator_mu=0.0,
            update_prob=0.5,
            sweeps=4,
            epochs=epochs,
            seed=seed,
        ),
        _ising_case(
            "phase0",
            accumulator_bits=4,
            accumulator_mu=0.25,
            update_prob=0.5,
            sweeps=4,
            epochs=epochs,
            seed=seed,
        ),
    )


def build_phase1_radius_cases(*, epochs: int, seed: int) -> tuple[StudyCase, ...]:
    return tuple(
        _ising_case(
            "phase1",
            accumulator_bits=4,
            accumulator_mu=0.25,
            update_prob=update_prob,
            sweeps=4,
            epochs=epochs,
            seed=seed,
        )
        for update_prob in PHASE1_UPDATE_PROBS
    )


def build_phase1_sweep8_cases(
    selected_update_probs: tuple[float, ...],
    *,
    epochs: int,
    seed: int,
) -> tuple[StudyCase, ...]:
    if len(selected_update_probs) != 2:
        raise ValueError(
            "phase1 sweep-8 requires exactly two selected update probabilities"
        )
    if len(set(selected_update_probs)) != 2:
        raise ValueError("phase1 sweep-8 update probabilities must be distinct")
    if any(
        update_prob not in PHASE1_UPDATE_PROBS
        for update_prob in selected_update_probs
    ):
        raise ValueError(
            "phase1 sweep-8 update probabilities must come from the radius screen"
        )
    return tuple(
        _ising_case(
            "phase1",
            accumulator_bits=4,
            accumulator_mu=0.25,
            update_prob=update_prob,
            sweeps=8,
            epochs=epochs,
            seed=seed,
        )
        for update_prob in selected_update_probs
    )


def build_phase1_mu_cases(
    selected_update_prob: float,
    selected_sweeps: int,
    *,
    epochs: int,
    seed: int,
) -> tuple[StudyCase, ...]:
    _validate_selected_low_values(
        selected_update_prob, selected_sweeps, accumulator_mu=0.25
    )
    return tuple(
        _ising_case(
            "phase1",
            accumulator_bits=4,
            accumulator_mu=accumulator_mu,
            update_prob=selected_update_prob,
            sweeps=selected_sweeps,
            epochs=epochs,
            seed=seed,
        )
        for accumulator_mu in (0.125, 0.5)
    )


def build_phase1_control_cases(
    selected_update_prob: float,
    selected_sweeps: int,
    selected_mu: float,
    *,
    epochs: int,
    seed: int,
) -> tuple[StudyCase, ...]:
    _validate_selected_low_values(
        selected_update_prob, selected_sweeps, accumulator_mu=selected_mu
    )
    return (
        _ising_case(
            "phase1",
            accumulator_bits=0,
            accumulator_mu=0.0,
            update_prob=selected_update_prob,
            sweeps=selected_sweeps,
            epochs=epochs,
            seed=seed,
        ),
        _ising_case(
            "phase1",
            accumulator_bits=4,
            accumulator_mu=selected_mu,
            update_prob=selected_update_prob,
            sweeps=100,
            epochs=epochs,
            seed=seed,
        ),
        _ising_case(
            "phase1",
            accumulator_bits=0,
            accumulator_mu=0.0,
            update_prob=selected_update_prob,
            sweeps=100,
            epochs=epochs,
            seed=seed,
        ),
    )


def _validate_selected_low_values(
    update_prob: object,
    sweeps: object,
    *,
    accumulator_mu: object,
) -> tuple[float, int, float]:
    selected_prob = _finite_float(update_prob, name="selected_low.update_prob")
    selected_mu = _finite_float(
        accumulator_mu, name="selected_low.accumulator_mu"
    )
    selected_sweeps = _positive_int(sweeps, name="selected_low.sweeps")
    if selected_prob not in PHASE1_UPDATE_PROBS:
        raise ValueError(
            "selected_low.update_prob must come from the phase1 radius screen"
        )
    if selected_sweeps not in {4, 8}:
        raise ValueError("selected_low.sweeps must be 4 or 8")
    if selected_mu not in PHASE1_MU_VALUES:
        raise ValueError(
            "selected_low.accumulator_mu must come from the phase1 mu screen"
        )
    return selected_prob, selected_sweeps, selected_mu


def _selected_low(selection: Mapping[str, object]) -> tuple[float, int, float]:
    if not isinstance(selection, Mapping):
        raise ValueError("selection must be a mapping")
    payload = selection.get("selected_low")
    if not isinstance(payload, Mapping):
        raise ValueError("selection requires selected_low mapping")
    missing = {
        "update_prob",
        "sweeps",
        "accumulator_mu",
    } - set(payload)
    if missing:
        raise ValueError(f"selected_low is missing {', '.join(sorted(missing))}")
    return _validate_selected_low_values(
        payload["update_prob"],
        payload["sweeps"],
        accumulator_mu=payload["accumulator_mu"],
    )


def _validated_formal_seeds(seeds: tuple[int, ...]) -> tuple[int, ...]:
    if len(seeds) != 3:
        raise ValueError("phase2/phase3 require exactly three seeds")
    if len(set(seeds)) != 3:
        raise ValueError("phase2/phase3 seeds must be distinct")
    for seed in seeds:
        _positive_int(seed, name="seed")
    return seeds


def _matched_cases(
    phase: str,
    *,
    update_prob: float,
    sweeps: int,
    accumulator_mu: float,
    epochs: int,
    seed: int,
    include_unquantized: bool,
    include_high_sweep: bool,
) -> tuple[StudyCase, ...]:
    cases = [
        _classic_case(phase, epochs=epochs, seed=seed),
        _ising_case(
            phase,
            accumulator_bits=0,
            accumulator_mu=0.0,
            update_prob=update_prob,
            sweeps=sweeps,
            epochs=epochs,
            seed=seed,
        ),
        _ising_case(
            phase,
            accumulator_bits=4,
            accumulator_mu=accumulator_mu,
            update_prob=update_prob,
            sweeps=sweeps,
            epochs=epochs,
            seed=seed,
        ),
    ]
    if include_unquantized:
        cases.append(
            _ising_case(
                phase,
                quant_method="none",
                accumulator_bits=4,
                accumulator_mu=accumulator_mu,
                update_prob=update_prob,
                sweeps=sweeps,
                epochs=epochs,
                seed=seed,
            )
        )
    if include_high_sweep:
        cases.append(
            _ising_case(
                phase,
                accumulator_bits=4,
                accumulator_mu=accumulator_mu,
                update_prob=update_prob,
                sweeps=100,
                epochs=epochs,
                seed=seed,
            )
        )
    return tuple(cases)


def build_phase2_cases(
    selection: Mapping[str, object],
    *,
    epochs: int,
    seeds: tuple[int, ...],
) -> tuple[StudyCase, ...]:
    update_prob, sweeps, accumulator_mu = _selected_low(selection)
    return tuple(
        case
        for seed in _validated_formal_seeds(seeds)
        for case in _matched_cases(
            "phase2",
            update_prob=update_prob,
            sweeps=sweeps,
            accumulator_mu=accumulator_mu,
            epochs=epochs,
            seed=seed,
            include_unquantized=False,
            include_high_sweep=True,
        )
    )


def build_phase3_cases(
    selection: Mapping[str, object],
    *,
    epochs: int,
    seeds: tuple[int, ...],
) -> tuple[StudyCase, ...]:
    update_prob, sweeps, accumulator_mu = _selected_low(selection)
    gate = selection.get("high_sweep_gate")
    if not isinstance(gate, Mapping) or type(gate.get("advanced")) is not bool:
        raise ValueError("selection requires high_sweep_gate.advanced boolean")
    include_high_sweep = gate["advanced"]
    return tuple(
        case
        for seed in _validated_formal_seeds(seeds)
        for case in _matched_cases(
            "phase3",
            update_prob=update_prob,
            sweeps=sweeps,
            accumulator_mu=accumulator_mu,
            epochs=epochs,
            seed=seed,
            include_unquantized=True,
            include_high_sweep=include_high_sweep,
        )
    )

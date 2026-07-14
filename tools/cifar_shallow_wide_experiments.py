from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Mapping, Sequence

import torch

from training import run_training
from training_state import trajectory_fingerprint
from tools.cifar_shallow_wide_study import (
    PHASE_DIAGNOSTIC_INTERVALS,
    StudyCase,
    build_config,
    build_phase0_cases,
    build_phase1_control_cases,
    build_phase1_mu_cases,
    build_phase1_radius_cases,
    build_phase1_sweep8_cases,
    build_phase2_cases,
    build_phase3_cases,
    evaluate_phase0_gate,
    rank_phase1_candidates,
    select_phase1,
    select_phase2,
    summarize_history,
    validate_selection_provenance,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "cifar_shallow_wide_ising"
IMMUTABLE_OUTPUT_ROOTS = (
    PROJECT_ROOT / "outputs" / "modernized_ising_comparison" / "formal50",
    PROJECT_ROOT / "outputs" / "ising_accuracy_a2",
)


def validate_output_dir(output_dir: Path) -> Path:
    resolved = Path(output_dir).resolve()
    for immutable_root in IMMUTABLE_OUTPUT_ROOTS:
        protected = immutable_root.resolve()
        if resolved == protected or protected in resolved.parents:
            raise ValueError(
                f"output_dir is inside immutable output tree: {resolved}"
            )
    return resolved


def _read_json(path: Path, *, description: str) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {description}: {path}") from exc


def validate_complete_case(
    case: StudyCase,
    history_path: Path,
    status_path: Path,
    fingerprint: Mapping[str, object],
) -> list[dict] | None:
    history_path = Path(history_path)
    status_path = Path(status_path)
    if not history_path.exists() and not status_path.exists():
        return None
    history = (
        _read_json(history_path, description="case history")
        if history_path.exists()
        else None
    )
    status = (
        _read_json(status_path, description="case status")
        if status_path.exists()
        else None
    )
    if history is not None and (
        not isinstance(history, list)
        or not all(isinstance(row, dict) for row in history)
    ):
        raise ValueError(f"Case history must be a list of objects: {history_path}")
    if status is not None and not isinstance(status, dict):
        raise ValueError(f"Case status must be an object: {status_path}")

    if history is not None:
        expected_prefix = list(range(1, len(history) + 1))
        epochs = [row.get("epoch") for row in history]
        if epochs != expected_prefix or len(history) > case.epochs:
            raise ValueError(f"Case history has invalid epoch sequence: {history_path}")
        for row in history:
            for metric in ("test_acc", "train_loss"):
                value = row.get(metric)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    raise ValueError(
                        f"Case history contains non-finite {metric}: {history_path}"
                    )

    exact_history = history is not None and len(history) == case.epochs
    completed_status = status is not None and status.get("stage") == "completed"
    if exact_history and completed_status:
        summarize_history(case, history, history_path, fingerprint)
        return history
    if completed_status:
        raise ValueError("Completed case status has incomplete history")
    return None


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _json_text(payload: object) -> str:
    return json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"


def _csv_text(rows: Sequence[Mapping[str, object]]) -> str:
    if not rows:
        return ""
    fieldnames = list(rows[0])
    fieldnames.extend(
        sorted({key for row in rows for key in row} - set(fieldnames))
    )
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output,
        fieldnames=fieldnames,
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def atomic_write_results(
    output_dir: Path,
    *,
    manifest: Sequence[Mapping[str, object]],
    rows: Sequence[Mapping[str, object]],
    failures: Sequence[Mapping[str, object]],
    status: Mapping[str, object],
    selection: Mapping[str, object],
) -> dict[str, Path]:
    output_dir = validate_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "manifest": output_dir / "run_manifest.json",
        "results": output_dir / "all_results.csv",
        "failures": output_dir / "failures.json",
        "status": output_dir / "status.json",
        "selection": output_dir / "selection.json",
    }
    _atomic_write_text(paths["manifest"], _json_text(list(manifest)))
    _atomic_write_text(paths["results"], _csv_text(rows))
    _atomic_write_text(paths["failures"], _json_text(list(failures)))
    _atomic_write_text(paths["status"], _json_text(dict(status)))
    _atomic_write_text(paths["selection"], _json_text(dict(selection)))
    return paths


def _results_digest(rows: Sequence[Mapping[str, object]]) -> str:
    return hashlib.sha256(_csv_text(rows).encode("utf-8")).hexdigest()


def _bind_results_digest(
    selection: Mapping[str, object],
    rows: Sequence[Mapping[str, object]],
) -> dict:
    return dict(selection) | {"results_sha256": _results_digest(rows)}


def load_selection_input(
    selection_input: Path,
    *,
    expected_phase: str,
) -> dict:
    selection_dir = Path(selection_input).resolve()
    selection = _read_json(
        selection_dir / "selection.json", description="selection input"
    )
    if not isinstance(selection, dict):
        raise ValueError("selection input must be a JSON object")
    if selection.get("phase") != expected_phase:
        raise ValueError(
            f"selection input expected {expected_phase}, found {selection.get('phase')}"
        )
    results_path = selection_dir / "all_results.csv"
    try:
        results_bytes = results_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Cannot read selection source results: {results_path}") from exc
    expected_digest = selection.get("results_sha256")
    actual_digest = hashlib.sha256(results_bytes).hexdigest()
    if expected_digest != actual_digest:
        raise ValueError("selection source results changed")
    selected_low = selection.get("selected_low")
    if not isinstance(selected_low, Mapping):
        raise ValueError("selection input is missing selected_low")
    source_fingerprint = selection.get("source_fingerprint")
    if not isinstance(source_fingerprint, str) or len(source_fingerprint) != 64:
        raise ValueError("selection input is missing source provenance")
    return selection


def _case_manifest(cases: Sequence[StudyCase]) -> list[dict]:
    return [asdict(case) | {"name": case.name, "variant": case.variant} for case in cases]


def _case_runtime(
    case: StudyCase,
    output_dir: Path,
    *,
    max_train_batches: int | None,
    max_test_batches: int | None,
) -> tuple[object, dict[str, object], Path, Path, Path]:
    config = build_config(
        case,
        output_dir,
        diagnostics_interval=PHASE_DIAGNOSTIC_INTERVALS[case.phase],
        max_train_batches=max_train_batches,
        max_test_batches=max_test_batches,
    )
    fingerprint = trajectory_fingerprint(config)
    history_path = Path(config.history_path)
    status_path = Path(config.status_path)
    checkpoint_path = Path(config.checkpoint_path)
    return config, fingerprint, history_path, status_path, checkpoint_path


def run_case(
    case: StudyCase,
    *,
    output_dir: Path,
    max_train_batches: int | None = None,
    max_test_batches: int | None = None,
) -> dict:
    output_dir = validate_output_dir(output_dir)
    config, fingerprint, history_path, status_path, checkpoint_path = _case_runtime(
        case,
        output_dir,
        max_train_batches=max_train_batches,
        max_test_batches=max_test_batches,
    )
    complete = validate_complete_case(
        case, history_path, status_path, fingerprint
    )
    if complete is not None:
        return summarize_history(case, complete, history_path, fingerprint)

    any_partial = history_path.exists() or status_path.exists()
    if checkpoint_path.exists():
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(
                f"Cannot read partial checkpoint for {case.name}: {checkpoint_path}"
            ) from exc
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"Partial checkpoint for {case.name} is invalid")
        if checkpoint.get("trajectory_fingerprint") != fingerprint:
            raise ValueError(
                f"Partial checkpoint fingerprint mismatch for {case.name}"
            )
        config.resume_from = str(checkpoint_path)
    elif any_partial:
        raise ValueError(
            f"Partial case artifacts exist without checkpoint for {case.name}"
        )

    result = run_training(config)
    history = result.get("history")
    if not isinstance(history, list):
        raise ValueError(f"Training returned invalid history for {case.name}")
    complete = validate_complete_case(
        case, history_path, status_path, fingerprint
    )
    if complete is None:
        raise ValueError(
            f"Training did not produce durable completed artifacts for {case.name}"
        )
    return summarize_history(case, complete, history_path, fingerprint)


def _failure_payload(
    case: StudyCase,
    exc: Exception,
    *,
    output_dir: Path,
    max_train_batches: int | None,
    max_test_batches: int | None,
) -> dict:
    try:
        _config, fingerprint, _history, _status, _checkpoint = _case_runtime(
            case,
            output_dir,
            max_train_batches=max_train_batches,
            max_test_batches=max_test_batches,
        )
        fingerprint_sha = fingerprint.get("sha256")
    except Exception:
        fingerprint_sha = None
    return {
        "name": case.name,
        "phase": case.phase,
        "variant": case.variant,
        "optional_reference": case.sweeps == 100,
        "fingerprint": fingerprint_sha,
        "error": repr(exc),
        "traceback": traceback.format_exc(),
    }


class PhaseExecutionError(RuntimeError):
    pass


def _write_phase_state(
    output_dir: Path,
    *,
    cases: Sequence[StudyCase],
    rows: Sequence[Mapping[str, object]],
    failures: Sequence[Mapping[str, object]],
    status: Mapping[str, object],
    selection: Mapping[str, object],
) -> dict[str, Path]:
    bound_selection = _bind_results_digest(selection, rows)
    return atomic_write_results(
        output_dir,
        manifest=_case_manifest(cases),
        rows=rows,
        failures=failures,
        status=status,
        selection=bound_selection,
    )


def _run_group(
    cases: Sequence[StudyCase],
    *,
    output_dir: Path,
    manifest: list[StudyCase],
    rows: list[dict],
    failures: list[dict],
    selection: Mapping[str, object],
    subphase: str,
    case_runner: Callable[..., dict],
    max_train_batches: int | None,
    max_test_batches: int | None,
    optional_100_sweep: bool = False,
) -> None:
    for case in cases:
        manifest.append(case)
        print(f"\n=== {case.name} ===", flush=True)
        required_failure: Exception | None = None
        try:
            rows.append(
                case_runner(
                    case,
                    output_dir=output_dir,
                    max_train_batches=max_train_batches,
                    max_test_batches=max_test_batches,
                )
            )
        except Exception as exc:
            failures.append(
                _failure_payload(
                    case,
                    exc,
                    output_dir=output_dir,
                    max_train_batches=max_train_batches,
                    max_test_batches=max_test_batches,
                )
            )
            print(f"FAILED: {exc!r}", flush=True)
            if not (optional_100_sweep and case.sweeps == 100):
                required_failure = exc
        finally:
            _write_phase_state(
                output_dir,
                cases=manifest,
                rows=rows,
                failures=failures,
                status={
                    "phase": case.phase,
                    "stage": "failed" if required_failure is not None else "running",
                    "subphase": subphase,
                    "completed_cases": len(rows),
                    "failure_count": len(failures),
                },
                selection=selection,
            )
        if required_failure is not None:
            raise PhaseExecutionError(
                f"Required case failed in {subphase}: {case.name}"
            ) from required_failure


def run_phase0(
    *,
    output_dir: Path,
    epochs: int,
    seed: int,
    max_train_batches: int | None,
    max_test_batches: int | None,
    case_runner: Callable[..., dict] = run_case,
    model_contract: Mapping[str, object] | None = None,
) -> dict:
    output_dir = validate_output_dir(output_dir)
    cases = build_phase0_cases(epochs=epochs, seed=seed)
    manifest: list[StudyCase] = []
    rows: list[dict] = []
    failures: list[dict] = []
    selection = {"phase": "phase0", "selection_basis": "not_applicable"}
    _write_phase_state(
        output_dir,
        cases=cases,
        rows=rows,
        failures=failures,
        status={"phase": "phase0", "stage": "running", "subphase": "smoke"},
        selection=selection,
    )
    _run_group(
        cases,
        output_dir=output_dir,
        manifest=manifest,
        rows=rows,
        failures=failures,
        selection=selection,
        subphase="smoke",
        case_runner=case_runner,
        max_train_batches=max_train_batches,
        max_test_batches=max_test_batches,
    )
    try:
        phase0_gate = evaluate_phase0_gate(rows, model_contract=model_contract)
    except ValueError as exc:
        status = {
            "phase": "phase0",
            "stage": "failed",
            "completed_cases": len(rows),
            "failure_count": len(failures),
            "phase0_gate_passed": False,
            "phase0_gate_error": str(exc),
        }
        _write_phase_state(
            output_dir,
            cases=manifest,
            rows=rows,
            failures=failures,
            status=status,
            selection=selection,
        )
        raise PhaseExecutionError("Phase 0 contract gate failed") from exc
    status = {
        "phase": "phase0",
        "stage": "completed",
        "completed_cases": len(rows),
        "failure_count": len(failures),
        "phase0_gate_passed": True,
        "phase0_gate": phase0_gate,
    }
    _write_phase_state(
        output_dir,
        cases=manifest,
        rows=rows,
        failures=failures,
        status=status,
        selection=selection,
    )
    return {"cases": tuple(manifest), "rows": rows, "failures": failures, "selection": selection, "status": status}


def _low_phase1_rows(rows: Sequence[Mapping[str, object]]) -> list[dict]:
    return [
        dict(row)
        for row in rows
        if row.get("mode") == "ising"
        and row.get("quant_method") == "int_sym_augmented"
        and row.get("accumulator_bits") == 4
        and row.get("sweeps") in {4, 8}
    ]


def run_phase1(
    *,
    output_dir: Path,
    epochs: int,
    seed: int,
    max_train_batches: int | None,
    max_test_batches: int | None,
    case_runner: Callable[..., dict] = run_case,
) -> dict:
    output_dir = validate_output_dir(output_dir)
    manifest: list[StudyCase] = []
    rows: list[dict] = []
    failures: list[dict] = []
    selection: dict = {"phase": "phase1", "selection_basis": "pending"}

    radius = build_phase1_radius_cases(epochs=epochs, seed=seed)
    _run_group(
        radius, output_dir=output_dir, manifest=manifest, rows=rows,
        failures=failures, selection=selection, subphase="radius",
        case_runner=case_runner, max_train_batches=max_train_batches,
        max_test_batches=max_test_batches,
    )
    radius_ranking = rank_phase1_candidates(rows)
    top_probs = tuple(float(row["update_prob"]) for row in radius_ranking[:2])
    selection = select_phase1(rows) | {
        "subphase": "radius",
        "top_update_probs": list(top_probs),
    }
    validate_selection_provenance(selection, rows, expected_phase="phase1")
    _write_phase_state(
        output_dir, cases=manifest, rows=rows, failures=failures,
        status={"phase": "phase1", "stage": "running", "subphase": "radius_selected"},
        selection=selection,
    )

    sweep8 = build_phase1_sweep8_cases(top_probs, epochs=epochs, seed=seed)
    _run_group(
        sweep8, output_dir=output_dir, manifest=manifest, rows=rows,
        failures=failures, selection=selection, subphase="sweep8",
        case_runner=case_runner, max_train_batches=max_train_batches,
        max_test_batches=max_test_batches,
    )
    selection = select_phase1(_low_phase1_rows(rows)) | {"subphase": "sweep8_selected"}
    best = selection["selected_low"]
    mu_cases = build_phase1_mu_cases(
        float(best["update_prob"]), int(best["sweeps"]), epochs=epochs, seed=seed
    )
    _run_group(
        mu_cases, output_dir=output_dir, manifest=manifest, rows=rows,
        failures=failures, selection=selection, subphase="mu",
        case_runner=case_runner, max_train_batches=max_train_batches,
        max_test_batches=max_test_batches,
    )
    low_rows = _low_phase1_rows(rows)
    selection = select_phase1(low_rows) | {"subphase": "low_selected"}
    validate_selection_provenance(selection, low_rows, expected_phase="phase1")
    selected = selection["selected_low"]
    controls = build_phase1_control_cases(
        float(selected["update_prob"]),
        int(selected["sweeps"]),
        float(selected["accumulator_mu"]),
        epochs=epochs,
        seed=seed,
    )
    _run_group(
        controls, output_dir=output_dir, manifest=manifest, rows=rows,
        failures=failures, selection=selection, subphase="controls",
        case_runner=case_runner, max_train_batches=max_train_batches,
        max_test_batches=max_test_batches, optional_100_sweep=True,
    )
    required_failures = [failure for failure in failures if not failure["optional_reference"]]
    if required_failures:
        raise PhaseExecutionError("Phase 1 has required failures")
    status = {
        "phase": "phase1",
        "stage": "completed" if not failures else "completed_with_optional_failures",
        "completed_cases": len(rows),
        "failure_count": len(failures),
    }
    final_selection = _bind_results_digest(selection, rows)
    _write_phase_state(
        output_dir, cases=manifest, rows=rows, failures=failures,
        status=status, selection=selection,
    )
    return {"cases": tuple(manifest), "rows": rows, "failures": failures, "selection": final_selection, "status": status}


def _run_formal_phase(
    phase: str,
    *,
    output_dir: Path,
    epochs: int,
    seeds: tuple[int, ...],
    selection_input: Path,
    max_train_batches: int | None,
    max_test_batches: int | None,
    case_runner: Callable[..., dict],
) -> dict:
    prior_phase = "phase1" if phase == "phase2" else "phase2"
    prior = load_selection_input(selection_input, expected_phase=prior_phase)
    cases = (
        build_phase2_cases(prior, epochs=epochs, seeds=seeds)
        if phase == "phase2"
        else build_phase3_cases(prior, epochs=epochs, seeds=seeds)
    )
    output_dir = validate_output_dir(output_dir)
    manifest: list[StudyCase] = []
    rows: list[dict] = []
    failures: list[dict] = []
    pending_selection = {
        "phase": phase,
        "selection_basis": "pending",
        "selected_low": dict(prior["selected_low"]),
        "source_fingerprint": prior["source_fingerprint"],
    }
    _run_group(
        cases, output_dir=output_dir, manifest=manifest, rows=rows,
        failures=failures, selection=pending_selection, subphase="formal_matrix",
        case_runner=case_runner, max_train_batches=max_train_batches,
        max_test_batches=max_test_batches, optional_100_sweep=True,
    )
    required_failures = [failure for failure in failures if not failure["optional_reference"]]
    if required_failures:
        raise PhaseExecutionError(f"{phase} has required failures")

    if phase == "phase2":
        selection = select_phase2(rows, prior)
        validate_selection_provenance(selection, rows, expected_phase="phase2")
    else:
        selection = {
            "phase": "phase3",
            "selection_basis": "validated_phase2_input",
            "selected_low": dict(prior["selected_low"]),
            "high_sweep_gate": dict(prior["high_sweep_gate"]),
            "source_fingerprint": prior["source_fingerprint"],
            "prior_results_sha256": prior["results_sha256"],
        }
    status = {
        "phase": phase,
        "stage": "completed" if not failures else "completed_with_optional_failures",
        "completed_cases": len(rows),
        "failure_count": len(failures),
    }
    final_selection = _bind_results_digest(selection, rows)
    _write_phase_state(
        output_dir, cases=manifest, rows=rows, failures=failures,
        status=status, selection=selection,
    )
    return {"cases": tuple(manifest), "rows": rows, "failures": failures, "selection": final_selection, "status": status}


def run_phase2(**kwargs) -> dict:
    return _run_formal_phase("phase2", **kwargs)


def run_phase3(**kwargs) -> dict:
    return _run_formal_phase("phase3", **kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the shallow-wide CIFAR-10 Ising accuracy study."
    )
    parser.add_argument(
        "--phase", required=True, choices=("phase0", "phase1", "phase2", "phase3")
    )
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--seeds", required=True, type=int, nargs="+")
    parser.add_argument("--selection-input", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    output_dir = args.output_dir or DEFAULT_OUTPUT_ROOT / args.phase
    try:
        if args.phase in {"phase0", "phase1"}:
            if len(args.seeds) != 1:
                raise ValueError(f"{args.phase} requires exactly one seed")
            runner = run_phase0 if args.phase == "phase0" else run_phase1
            outcome = runner(
                output_dir=output_dir,
                epochs=args.epochs,
                seed=args.seeds[0],
                max_train_batches=args.max_train_batches,
                max_test_batches=args.max_test_batches,
            )
        else:
            if args.selection_input is None:
                raise ValueError(f"{args.phase} requires --selection-input")
            runner = run_phase2 if args.phase == "phase2" else run_phase3
            outcome = runner(
                output_dir=output_dir,
                epochs=args.epochs,
                seeds=tuple(args.seeds),
                selection_input=args.selection_input,
                max_train_batches=args.max_train_batches,
                max_test_batches=args.max_test_batches,
                case_runner=run_case,
            )
    except (ValueError, PhaseExecutionError) as exc:
        print(f"ERROR: {exc}", flush=True)
        return 1
    required_failures = [
        failure
        for failure in outcome["failures"]
        if not failure.get("optional_reference")
    ]
    return 1 if required_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

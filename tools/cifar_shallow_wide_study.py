from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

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

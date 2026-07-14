import math
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from tools.cifar_shallow_wide_study import (
    StudyCase,
    build_config,
    build_phase0_cases,
    build_phase1_control_cases,
    build_phase1_mu_cases,
    build_phase1_radius_cases,
    build_phase1_sweep8_cases,
    build_phase2_cases,
    build_phase3_cases,
)


def valid_selection(*, high_sweep_advanced=False):
    return {
        "phase": "phase2",
        "selected_low": {
            "update_prob": 0.5,
            "sweeps": 8,
            "accumulator_mu": 0.25,
        },
        "high_sweep_gate": {"advanced": high_sweep_advanced},
        "source_fingerprint": "a" * 64,
    }


def case_signature(case):
    return (
        case.mode,
        case.quant_method,
        case.accumulator_bits,
        case.accumulator_mu,
        case.update_prob,
        case.sweeps,
        case.epochs,
        case.seed,
    )


class IntSubclass(int):
    pass


def test_study_case_is_frozen_slotted_and_has_a_canonical_name():
    case = StudyCase(
        phase="phase1",
        mode="ising",
        quant_method="int_sym_augmented",
        accumulator_bits=4,
        accumulator_mu=0.25,
        update_prob=0.5,
        sweeps=4,
        epochs=5,
        seed=2026,
    )

    assert not hasattr(case, "__dict__")
    with pytest.raises(FrozenInstanceError):
        case.sweeps = 8
    assert case.name == (
        "cifar_shallow_wide_phase1_ising_acc4_qint_sym_augmented_"
        "p3fe0000000000000_s4_mu3fd0000000000000_e5_seed2026"
    )


def test_case_names_and_paths_losslessly_distinguish_close_float_values(tmp_path):
    base = StudyCase(
        phase="phase1",
        mode="ising",
        quant_method="int_sym_augmented",
        accumulator_bits=4,
        accumulator_mu=0.25,
        update_prob=0.50000000000001,
        sweeps=4,
        epochs=5,
        seed=2026,
    )
    close_prob = replace(base, update_prob=0.50000000000002)
    close_mu = replace(base, accumulator_mu=0.25000000000001)
    identical = replace(base)

    assert base.name != close_prob.name
    assert base.name != close_mu.name
    assert base.name == identical.name
    paths = {
        build_config(case, tmp_path, 10, None, None).history_path
        for case in (base, close_prob, close_mu)
    }
    assert len(paths) == 3


def test_case_name_changes_for_every_trajectory_varying_case_field():
    base = StudyCase(
        phase="phase1",
        mode="ising",
        quant_method="int_sym_augmented",
        accumulator_bits=4,
        accumulator_mu=0.25,
        update_prob=0.5,
        sweeps=4,
        epochs=5,
        seed=2026,
    )
    variants = (
        replace(base, phase="phase2"),
        replace(
            base,
            mode="classic",
            quant_method="none",
            accumulator_bits=0,
            accumulator_mu=0.0,
            update_prob=1.0,
            sweeps=1,
        ),
        replace(base, quant_method="none"),
        replace(base, accumulator_bits=0),
        replace(base, accumulator_mu=0.5),
        replace(base, update_prob=0.75),
        replace(base, sweeps=8),
        replace(base, epochs=20),
        replace(base, seed=2027),
    )

    assert len({base.name, *(case.name for case in variants)}) == 10


def test_phase0_contains_exactly_three_smoke_cases_in_contract_order():
    cases = build_phase0_cases(epochs=2, seed=2026)

    assert [case_signature(case) for case in cases] == [
        ("classic", "none", 0, 0.0, 1.0, 1, 2, 2026),
        ("ising", "int_sym_augmented", 0, 0.0, 0.5, 4, 2, 2026),
        ("ising", "int_sym_augmented", 4, 0.25, 0.5, 4, 2, 2026),
    ]


def test_phase1_sequential_subphases_have_exact_eleven_cases():
    radius = build_phase1_radius_cases(epochs=5, seed=2026)
    sweep8 = build_phase1_sweep8_cases((0.25, 0.5), epochs=5, seed=2026)
    alternate_mu = build_phase1_mu_cases(0.5, 8, epochs=5, seed=2026)
    controls = build_phase1_control_cases(
        0.5, 8, 0.25, epochs=5, seed=2026
    )

    assert [case_signature(case) for case in radius] == [
        ("ising", "int_sym_augmented", 4, 0.25, prob, 4, 5, 2026)
        for prob in (0.25, 0.3, 0.5, 0.75)
    ]
    assert [case_signature(case) for case in sweep8] == [
        ("ising", "int_sym_augmented", 4, 0.25, prob, 8, 5, 2026)
        for prob in (0.25, 0.5)
    ]
    assert [case_signature(case) for case in alternate_mu] == [
        ("ising", "int_sym_augmented", 4, mu, 0.5, 8, 5, 2026)
        for mu in (0.125, 0.5)
    ]
    assert [case_signature(case) for case in controls] == [
        ("ising", "int_sym_augmented", 0, 0.0, 0.5, 8, 5, 2026),
        ("ising", "int_sym_augmented", 4, 0.25, 0.5, 100, 5, 2026),
        ("ising", "int_sym_augmented", 0, 0.0, 0.5, 100, 5, 2026),
    ]
    assert len(radius + sweep8 + alternate_mu + controls) == 11


def test_phase1_sweep8_builder_requires_exactly_two_selected_radius_values():
    with pytest.raises(ValueError, match="exactly two"):
        build_phase1_sweep8_cases((0.25,), epochs=5, seed=2026)
    with pytest.raises(ValueError, match="distinct"):
        build_phase1_sweep8_cases((0.25, 0.25), epochs=5, seed=2026)


def test_phase2_has_four_exact_matched_variants_for_each_seed():
    cases = build_phase2_cases(
        valid_selection(), epochs=20, seeds=(2026, 2027, 2028)
    )

    expected_per_seed = [
        ("classic", "none", 0, 0.0, 1.0, 1),
        ("ising", "int_sym_augmented", 0, 0.0, 0.5, 8),
        ("ising", "int_sym_augmented", 4, 0.25, 0.5, 8),
        ("ising", "int_sym_augmented", 4, 0.25, 0.5, 100),
    ]
    assert [case_signature(case) for case in cases] == [
        (*variant, 20, seed)
        for seed in (2026, 2027, 2028)
        for variant in expected_per_seed
    ]
    assert len(cases) == 12


def test_phase3_has_twelve_base_cases_and_only_gated_high_sweep_cases():
    base = build_phase3_cases(
        valid_selection(high_sweep_advanced=False),
        epochs=50,
        seeds=(2026, 2027, 2028),
    )
    advanced = build_phase3_cases(
        valid_selection(high_sweep_advanced=True),
        epochs=50,
        seeds=(2026, 2027, 2028),
    )

    expected_base_per_seed = [
        ("classic", "none", 0, 0.0, 1.0, 1),
        ("ising", "int_sym_augmented", 0, 0.0, 0.5, 8),
        ("ising", "int_sym_augmented", 4, 0.25, 0.5, 8),
        ("ising", "none", 4, 0.25, 0.5, 8),
    ]
    assert [case_signature(case) for case in base] == [
        (*variant, 50, seed)
        for seed in (2026, 2027, 2028)
        for variant in expected_base_per_seed
    ]
    assert [case_signature(case) for case in advanced] == [
        (*variant, 50, seed)
        for seed in (2026, 2027, 2028)
        for variant in (
            *expected_base_per_seed,
            ("ising", "int_sym_augmented", 4, 0.25, 0.5, 100),
        )
    ]
    assert len(base) == 12
    assert len(advanced) == 15


def test_build_config_freezes_a2_cifar_controls_and_output_paths(tmp_path):
    case = StudyCase(
        phase="phase3",
        mode="ising",
        quant_method="none",
        accumulator_bits=4,
        accumulator_mu=0.5,
        update_prob=0.5,
        sweeps=8,
        epochs=50,
        seed=2027,
    )

    config = build_config(case, tmp_path, 50, 12, 3)
    run_dir = Path(tmp_path) / "runs" / case.name

    assert config.experiment_name == case.name
    assert config.mode == "ising"
    assert config.dataset == "cifar10"
    assert config.model_variant == "cifar_shallow_wide"
    assert config.epochs == 50
    assert config.batch_size == 256
    assert config.lr == pytest.approx(0.01)
    assert config.weight_decay == pytest.approx(1e-4)
    assert config.label_smoothing == pytest.approx(0.0)
    assert config.seed == 2027
    assert config.history_path == str(run_dir / "history.json")
    assert config.checkpoint_path == str(run_dir / "model.pt")
    assert config.status_path == str(run_dir / "status.json")
    assert config.ising_sweeps == 8
    assert config.ising_beta_init == pytest.approx(1.0)
    assert config.ising_beta_final == pytest.approx(10.0)
    assert config.ising_beta_sweep_schedule == "cosine"
    assert config.ising_beta_init_schedule == "constant"
    assert config.ising_beta_init_end is None
    assert config.ising_update_prob == pytest.approx(0.5)
    assert config.ising_update_mode == "probabilistic"
    assert config.ising_eta == pytest.approx(0.1)
    assert config.ising_eta_schedule == "lr_ratio"
    assert config.ising_gamma == pytest.approx(0.1)
    assert config.ising_target_ema_decay == pytest.approx(0.99)
    assert config.ising_target_rms_floor == pytest.approx(1e-8)
    assert config.ising_target_step_rms_max == pytest.approx(0.25)
    assert config.ising_stage_wise is True
    assert config.ising_force_scale_mode == "theoretical_bound"
    assert config.ising_coupling_quant_method == "none"
    assert config.ising_coupling_quant_bits == 8
    assert config.ising_accumulator_bits == 4
    assert config.ising_accumulator_mu == pytest.approx(0.5)
    assert config.ising_accumulator_deadzone == pytest.approx(0.25)
    assert config.ising_diagnostics is True
    assert config.ising_loss_diagnostics is True
    assert config.ising_loss_diagnostics_interval == 50
    assert config.max_train_batches_per_epoch == 12
    assert config.max_test_batches == 3
    assert config.compile_model is False


@pytest.mark.parametrize(
    ("phase", "interval"),
    (("phase0", 1), ("phase1", 10), ("phase2", 50), ("phase3", 50)),
)
def test_build_config_enforces_the_exact_phase_loss_interval(
    tmp_path, phase, interval
):
    case = StudyCase(
        phase=phase,
        mode="ising",
        quant_method="int_sym_augmented",
        accumulator_bits=4,
        accumulator_mu=0.25,
        update_prob=0.5,
        sweeps=4,
        epochs=2,
        seed=2026,
    )

    config = build_config(case, tmp_path, interval, None, None)
    assert config.ising_loss_diagnostics_interval == interval
    with pytest.raises(
        ValueError, match=f"requires diagnostics_interval={interval}"
    ):
        build_config(case, tmp_path, interval + 1, None, None)


def test_classic_config_uses_matched_training_controls_and_disables_ising(
    tmp_path,
):
    case = build_phase0_cases(epochs=2, seed=2026)[0]

    config = build_config(case, tmp_path, 1, 4, 2)

    assert config.mode == "classic"
    assert config.model_variant == "cifar_shallow_wide"
    assert config.batch_size == 256
    assert config.lr == pytest.approx(0.01)
    assert config.weight_decay == pytest.approx(1e-4)
    assert config.label_smoothing == pytest.approx(0.0)
    assert config.ising_coupling_quant_method == "none"
    assert config.ising_accumulator_bits == 0
    assert config.ising_diagnostics is False
    assert config.ising_int_mac_diagnostics is False
    assert config.ising_loss_diagnostics is False


@pytest.mark.parametrize(
    "changes",
    (
        {"quant_method": "int_sym_augmented"},
        {"accumulator_bits": 4},
        {"accumulator_mu": 0.25},
        {"update_prob": 0.5},
        {"sweeps": 4},
    ),
    ids=(
        "quant_method",
        "accumulator_bits",
        "accumulator_mu",
        "update_prob",
        "sweeps",
    ),
)
def test_classic_case_rejects_noncanonical_public_controls(changes):
    classic = build_phase0_cases(epochs=2, seed=2026)[0]

    with pytest.raises(ValueError, match="classic cases require"):
        replace(classic, **changes)


@pytest.mark.parametrize(
    "accumulator_bits",
    (False, True, 0.0, 4.0, "0", "4", IntSubclass(0), IntSubclass(4)),
    ids=(
        "false",
        "true",
        "float-zero",
        "float-four",
        "string-zero",
        "string-four",
        "int-subclass-zero",
        "int-subclass-four",
    ),
)
def test_accumulator_bits_rejects_every_non_builtin_int(accumulator_bits):
    with pytest.raises(ValueError, match="accumulator_bits must be a built-in int"):
        StudyCase(
            phase="phase1",
            mode="ising",
            quant_method="int_sym_augmented",
            accumulator_bits=accumulator_bits,
            accumulator_mu=0.25,
            update_prob=0.5,
            sweeps=4,
            epochs=5,
            seed=2026,
        )


@pytest.mark.parametrize(
    "accumulator_bits",
    (False, 0.0),
    ids=("false", "float-zero"),
)
def test_non_builtin_zero_bits_cannot_alias_canonical_classic(accumulator_bits):
    classic = build_phase0_cases(epochs=2, seed=2026)[0]

    with pytest.raises(ValueError, match="accumulator_bits must be a built-in int"):
        replace(classic, accumulator_bits=accumulator_bits)


@pytest.mark.parametrize("accumulator_bits", (0, 4))
def test_accumulator_bits_accepts_exact_builtin_zero_and_four(accumulator_bits):
    case = StudyCase(
        phase="phase1",
        mode="ising",
        quant_method="int_sym_augmented",
        accumulator_bits=accumulator_bits,
        accumulator_mu=0.25,
        update_prob=0.5,
        sweeps=4,
        epochs=5,
        seed=2026,
    )

    assert case.accumulator_bits == accumulator_bits
    assert type(case.accumulator_bits) is int


def test_case_normalizes_semantically_equivalent_negative_zero():
    classic = replace(
        build_phase0_cases(epochs=2, seed=2026)[0],
        accumulator_mu=-0.0,
    )

    assert math.copysign(1.0, classic.accumulator_mu) == 1.0
    assert classic.name == build_phase0_cases(epochs=2, seed=2026)[0].name


def test_coverage_rejects_sweeps_below_ceil_inverse_update_probability():
    with pytest.raises(
        ValueError,
        match=r"sweeps=4 is below ceil\(1/update_prob\)=7",
    ):
        StudyCase(
            phase="phase1",
            mode="ising",
            quant_method="int_sym_augmented",
            accumulator_bits=4,
            accumulator_mu=0.25,
            update_prob=0.15,
            sweeps=4,
            epochs=5,
            seed=2026,
        )


def test_every_built_ising_case_satisfies_solver_coverage():
    selection = valid_selection(high_sweep_advanced=True)
    cases = (
        build_phase0_cases(epochs=2, seed=2026)
        + build_phase1_radius_cases(epochs=5, seed=2026)
        + build_phase1_sweep8_cases((0.25, 0.5), epochs=5, seed=2026)
        + build_phase1_mu_cases(0.5, 8, epochs=5, seed=2026)
        + build_phase1_control_cases(0.5, 8, 0.25, epochs=5, seed=2026)
        + build_phase2_cases(selection, epochs=20, seeds=(2026, 2027, 2028))
        + build_phase3_cases(selection, epochs=50, seeds=(2026, 2027, 2028))
    )

    assert all(
        case.mode != "ising" or case.sweeps * case.update_prob >= 1.0
        for case in cases
    )
    assert len({case.name for case in cases}) == len(cases)

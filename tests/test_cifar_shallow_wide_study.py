import importlib
import hashlib
import json
import math
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

import tools.cifar_shallow_wide_study as study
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


def candidate_row(*, name, next_count, next_delta):
    return {
        "name": name,
        "complete": True,
        "frozen": False,
        "fingerprint_valid": True,
        "accuracy_auc": 300.0,
        "final_test_acc": 65.0,
        "worst_tail_accuracy": 62.0,
        "late_drop_pp": 1.0,
        "next_batch_loss_count": next_count,
        "mean_next_batch_loss_delta": next_delta,
        "mean_ising_step_sec": 0.1,
        "update_prob": 0.5,
        "sweeps": 4,
        "accumulator_mu": 0.25,
    }


def study_case():
    return StudyCase(
        phase="phase1",
        mode="ising",
        quant_method="int_sym_augmented",
        accumulator_bits=4,
        accumulator_mu=0.25,
        update_prob=0.5,
        sweeps=4,
        epochs=2,
        seed=2026,
    )


def valid_history(*, current_delta, next_delta):
    return [
        {
            "epoch": epoch,
            "test_acc": 60.0 + epoch,
            "train_loss": 1.0 / epoch,
            "trajectory_fingerprint": "b" * 64,
            "ising_update_loss": {
                "current_batch_loss_delta": current_delta,
                "current_batch_count": 1,
                "next_batch_loss_delta": next_delta,
                "next_batch_count": 1,
            },
            "ising_diagnostics": {
                "layer1.0": {
                    "num_records": 1,
                    "accepted_hamming_distance": 0.002,
                    "spin_flip_rate": 0.1,
                    "initial_energy_mean": 2.0,
                    "final_energy_mean": 1.5,
                    "best_energy_mean": 1.0,
                    "energy_drop_mean": 1.0,
                }
            },
        }
        for epoch in (1, 2)
    ]


def fingerprint():
    return {"sha256": "b" * 64, "payload": {"epochs": 2}}


def selected_low_payload():
    return {"update_prob": 0.5, "sweeps": 4, "accumulator_mu": 0.25}


def gate_rows(
    *,
    auc_relative_gain=0.0,
    final_gain_pp=0.0,
    hamming_low=0.002,
    hamming_100=0.002,
    next_low=0.0,
    next_100=0.0,
    final_regression_pp=0.0,
    matched_loss_count=20,
):
    low_final = 65.0
    high_final = low_final + final_gain_pp - final_regression_pp
    common = {
        "seed": 2026,
        "accumulator_bits": 4,
        "accumulator_mu": 0.25,
        "update_prob": 0.5,
        "next_batch_loss_count": matched_loss_count,
    }
    return [
        common
        | {
            "variant": "accumulator_low",
            "sweeps": 4,
            "accuracy_auc": 100.0,
            "final_test_acc": low_final,
            "mean_accepted_hamming": hamming_low,
            "mean_next_batch_loss_delta": next_low,
        },
        common
        | {
            "variant": "accumulator_100",
            "sweeps": 100,
            "accuracy_auc": 100.0 * (1.0 + auc_relative_gain),
            "final_test_acc": high_final,
            "mean_accepted_hamming": hamming_100,
            "mean_next_batch_loss_delta": next_100,
        },
    ]


def provenance_candidate(
    *,
    name,
    update_prob=0.5,
    sweeps=4,
    accumulator_mu=0.25,
    final_test_acc=65.0,
    next_count=20,
    next_delta=-0.01,
):
    row = candidate_row(
        name=name, next_count=next_count, next_delta=next_delta
    )
    row.update(
        update_prob=update_prob,
        sweeps=sweeps,
        accumulator_mu=accumulator_mu,
        final_test_acc=final_test_acc,
        config_fingerprint=(name.encode("utf-8").hex() + "0" * 64)[:64],
        fingerprint_valid=True,
        accumulator_bits=4,
        quant_method="int_sym_augmented",
        mode="ising",
    )
    return row


def phase2_row(
    *,
    variant,
    seed,
    final_test_acc,
    update_prob=0.5,
    sweeps=4,
    accumulator_mu=0.25,
    next_count=20,
    next_delta=-0.01,
):
    accumulator = variant.startswith("accumulator")
    classic = variant == "classic"
    return {
        "name": f"{variant}-{seed}-{update_prob}-{sweeps}-{accumulator_mu}",
        "variant": variant,
        "seed": seed,
        "complete": True,
        "frozen": False,
        "fingerprint_valid": True,
        "config_fingerprint": (
            f"{variant}-{seed}-{update_prob}-{sweeps}-{accumulator_mu}".encode().hex()
            + "0" * 64
        )[:64],
        "mode": "classic" if classic else "ising",
        "quant_method": "none" if classic else "int_sym_augmented",
        "accumulator_bits": 4 if accumulator else 0,
        "accumulator_mu": accumulator_mu if accumulator else 0.0,
        "update_prob": 1.0 if classic else update_prob,
        "sweeps": 1 if classic else sweeps,
        "accuracy_auc": 300.0 + final_test_acc,
        "final_test_acc": final_test_acc,
        "worst_tail_accuracy": final_test_acc - 1.0,
        "late_drop_pp": 0.5,
        "next_batch_loss_count": next_count,
        "mean_next_batch_loss_delta": next_delta,
        "mean_ising_step_sec": 0.0 if classic else 0.1,
        "mean_accepted_hamming": 0.002 if not classic else 0.0,
    }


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


def test_loss_ranking_is_all_or_none_across_candidates():
    complete = candidate_row(name="a", next_count=20, next_delta=-0.01)
    incomplete = candidate_row(name="b", next_count=19, next_delta=-1.0)

    ranking = study.rank_phase1_candidates([complete, incomplete])

    assert ranking[0]["loss_ranking_used"] is False
    assert ranking[1]["loss_ranking_used"] is False


def test_summary_uses_post_minus_pre_sign_and_rejects_nonfinite_history(
    tmp_path,
):
    history = valid_history(current_delta=-0.02, next_delta=-0.01)

    row = study.summarize_history(
        study_case(), history, tmp_path / "history.json", fingerprint()
    )

    assert row["mean_current_batch_loss_delta"] == pytest.approx(-0.02)
    assert row["mean_next_batch_loss_delta"] == pytest.approx(-0.01)
    history[-1]["test_acc"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        study.summarize_history(
            study_case(), history, tmp_path / "history.json", fingerprint()
        )


def test_high_sweep_gate_accepts_each_exact_route():
    auc = study.evaluate_high_sweep_gate(
        gate_rows(auc_relative_gain=0.01), selected_low_payload()
    )
    accuracy = study.evaluate_high_sweep_gate(
        gate_rows(final_gain_pp=1.0), selected_low_payload()
    )
    hamming = study.evaluate_high_sweep_gate(
        gate_rows(
            hamming_low=0.002,
            hamming_100=0.003,
            next_low=0.0,
            next_100=-0.005,
            final_regression_pp=0.5,
            matched_loss_count=20,
        ),
        selected_low_payload(),
    )

    assert auc["advanced"] is True
    assert auc["routes"] == {
        "auc_relative_gain": True,
        "final_accuracy_gain": False,
        "hamming_loss": False,
    }
    assert accuracy["routes"]["final_accuracy_gain"] is True
    assert hamming["routes"]["hamming_loss"] is True
    assert hamming["evidence"]["matched_loss_count"] == 20
    assert hamming["evidence"]["final_regression_pp"] == pytest.approx(0.5)


def test_high_sweep_hamming_route_rejects_insufficient_loss_evidence():
    gate = study.evaluate_high_sweep_gate(
        gate_rows(
            hamming_low=0.002,
            hamming_100=0.003,
            next_low=0.0,
            next_100=-0.01,
            matched_loss_count=19,
        ),
        selected_low_payload(),
    )

    assert gate["advanced"] is False
    assert gate["routes"]["hamming_loss"] is False


def test_phase1_ranking_uses_exact_values_and_the_full_tie_break_order():
    exact_winner = candidate_row(name="exact", next_count=20, next_delta=-0.1)
    exact_winner["accuracy_auc"] = 300.00000000000006
    rounded_loser = candidate_row(name="rounded", next_count=20, next_delta=-1.0)
    low_probability = candidate_row(name="low-p", next_count=20, next_delta=-0.1)
    low_probability["accuracy_auc"] = 299.0
    high_probability = candidate_row(name="high-p", next_count=20, next_delta=-0.1)
    high_probability["accuracy_auc"] = 299.0
    high_probability["update_prob"] = 0.75

    ranking = study.rank_phase1_candidates(
        [rounded_loser, high_probability, low_probability, exact_winner]
    )

    assert [row["name"] for row in ranking] == [
        "exact",
        "rounded",
        "low-p",
        "high-p",
    ]
    assert all(row["loss_ranking_used"] is True for row in ranking)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda row: row.update(complete=False), "incomplete"),
        (lambda row: row.update(frozen=True), "frozen"),
        (lambda row: row.update(fingerprint_valid=False), "fingerprint"),
        (lambda row: row.update(final_test_acc=float("inf")), "finite"),
    ),
)
def test_phase1_ranking_rejects_invalid_candidates(mutation, message):
    row = candidate_row(name="invalid", next_count=20, next_delta=-0.1)
    mutation(row)

    with pytest.raises(ValueError, match=message):
        study.rank_phase1_candidates([row])


def test_phase1_ranking_requires_explicit_valid_fingerprint():
    row = candidate_row(name="missing-fingerprint-validity", next_count=20, next_delta=-0.1)
    row.pop("fingerprint_valid")

    with pytest.raises(ValueError, match="fingerprint"):
        study.rank_phase1_candidates([row])


def test_phase1_ranking_rejects_duplicate_rows():
    row = candidate_row(name="duplicate", next_count=20, next_delta=-0.1)

    with pytest.raises(ValueError, match="Duplicate"):
        study.rank_phase1_candidates([row, dict(row)])


def test_hardware_timing_projection_is_frozen_explicit_sensitivity_math():
    assumptions = study.HardwareTimingAssumptions(
        sweep_latency_ns=10.0,
        matrix_load_bandwidth_gbps=100.0,
        parallel_output_channels=4,
    )
    layers = [
        {
            "num_records": 2,
            "K": 5,
            "sweeps": 3,
            "ising_j_aug_logical_bytes_per_batch": 1000.0,
        },
        {
            "num_records": 1,
            "K": 4,
            "sweeps": 2,
            "ising_j_aug_logical_bytes_per_batch": 2000.0,
        },
    ]

    projection = study.project_pbit_time(layers, assumptions)

    assert projection["projected_matrix_load_seconds"] == pytest.approx(4e-8)
    assert projection["projected_solve_seconds"] == pytest.approx(1.4e-7)
    assert projection["projected_pbit_seconds"] == pytest.approx(1.8e-7)
    assert projection["timing_kind"] == "projected_sensitivity"
    assert projection["measured"] is False
    with pytest.raises(FrozenInstanceError):
        assumptions.sweep_latency_ns = 1.0


def test_phase1_selection_carries_immutable_row_and_config_provenance():
    rows = [
        provenance_candidate(name="winner", final_test_acc=66.0),
        provenance_candidate(name="runner-up", final_test_acc=65.0),
    ]

    selection = study.select_phase1(rows)

    assert selection["phase"] == "phase1"
    assert selection["selection_basis"] == "deterministic_low_sweep_int8"
    assert selection["selected_low"] == selected_low_payload()
    assert set(selection["source_row_fingerprints"]) == {"winner", "runner-up"}
    assert set(selection["source_config_fingerprints"]) == {
        "winner",
        "runner-up",
    }
    assert len(selection["source_fingerprint"]) == 64
    assert (
        study.validate_selection_provenance(
            selection, rows, expected_phase="phase1"
        )
        is selection
    )

    changed = [dict(row) for row in rows]
    changed[0]["final_test_acc"] += 0.00000000000001
    with pytest.raises(ValueError, match="source row"):
        study.validate_selection_provenance(
            selection, changed, expected_phase="phase1"
        )


def test_phase1_selection_invalidates_changed_config_fingerprint():
    rows = [provenance_candidate(name="winner")]
    selection = study.select_phase1(rows)
    changed = [dict(rows[0], config_fingerprint="f" * 64)]

    with pytest.raises(ValueError, match="configuration fingerprint"):
        study.validate_selection_provenance(
            selection, changed, expected_phase="phase1"
        )


def test_phase2_selection_uses_exact_cohorts_and_all_or_none_loss():
    rows = []
    for seed in (2026, 2027, 2028):
        rows.append(
            phase2_row(
                variant="classic", seed=seed, final_test_acc=70.0
            )
        )
        rows.append(
            phase2_row(
                variant="accumulator_low",
                seed=seed,
                final_test_acc=65.0,
                update_prob=0.5,
                next_count=20,
                next_delta=-0.01,
            )
        )
        rows.append(
            phase2_row(
                variant="accumulator_low",
                seed=seed,
                final_test_acc=64.0,
                update_prob=0.75,
                next_count=19 if seed == 2028 else 20,
                next_delta=-1.0,
            )
        )
    phase1 = study.select_phase1(
        [provenance_candidate(name="phase1-source")]
    )

    selection = study.select_phase2(rows, phase1)

    assert selection["selected_low"] == selected_low_payload()
    assert [cohort["update_prob"] for cohort in selection["ranking"]] == [
        0.5,
        0.75,
    ]
    assert all(
        cohort["loss_ranking_used"] is False
        for cohort in selection["ranking"]
    )


def test_phase2_selection_rejects_duplicate_and_incomplete_low_cohorts():
    classic = [
        phase2_row(variant="classic", seed=seed, final_test_acc=70.0)
        for seed in (2026, 2027, 2028)
    ]
    low = [
        phase2_row(
            variant="accumulator_low", seed=seed, final_test_acc=65.0
        )
        for seed in (2026, 2027, 2028)
    ]
    phase1 = study.select_phase1(
        [provenance_candidate(name="phase1-source")]
    )

    with pytest.raises(ValueError, match="Duplicate"):
        study.select_phase2([*classic, *low, dict(low[-1])], phase1)
    with pytest.raises(ValueError, match="cohort"):
        study.select_phase2([*classic, *low[:-1]], phase1)


def test_validate_complete_case_requires_exact_epochs_status_and_fingerprint(
    tmp_path,
):
    experiments = importlib.import_module(
        "tools.cifar_shallow_wide_experiments"
    )
    case = study_case()
    history_path = tmp_path / "history.json"
    status_path = tmp_path / "status.json"
    history_path.write_text(
        json.dumps(valid_history(current_delta=-0.02, next_delta=-0.01)),
        encoding="utf-8",
    )
    status_path.write_text(
        json.dumps({"stage": "completed"}), encoding="utf-8"
    )

    loaded = experiments.validate_complete_case(
        case, history_path, status_path, fingerprint()
    )

    assert loaded == valid_history(current_delta=-0.02, next_delta=-0.01)
    invalid = json.loads(history_path.read_text(encoding="utf-8"))
    invalid[-1]["trajectory_fingerprint"] = "c" * 64
    history_path.write_text(json.dumps(invalid), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        experiments.validate_complete_case(
            case, history_path, status_path, fingerprint()
        )


def test_validate_output_dir_rejects_both_immutable_trees_before_writes():
    experiments = importlib.import_module(
        "tools.cifar_shallow_wide_experiments"
    )

    for root in experiments.IMMUTABLE_OUTPUT_ROOTS:
        child = root / "task8-must-not-exist"
        with pytest.raises(ValueError, match="immutable"):
            experiments.validate_output_dir(child)
        assert not child.exists()


def test_atomic_write_results_replaces_all_five_artifacts_deterministically(
    tmp_path, monkeypatch
):
    experiments = importlib.import_module(
        "tools.cifar_shallow_wide_experiments"
    )
    destinations = []
    real_replace = experiments.os.replace

    def recording_replace(source, destination):
        destinations.append(Path(destination).name)
        return real_replace(source, destination)

    monkeypatch.setattr(experiments.os, "replace", recording_replace)
    payload = {
        "manifest": [{"name": "case-b"}, {"name": "case-a"}],
        "rows": [{"name": "case-a", "value": 1.25}],
        "failures": [],
        "status": {"phase": "phase0", "stage": "completed"},
        "selection": {"phase": "phase0", "selection_basis": "not_applicable"},
    }

    experiments.atomic_write_results(tmp_path, **payload)
    first = {
        path.name: path.read_bytes()
        for path in tmp_path.iterdir()
        if path.is_file()
    }
    experiments.atomic_write_results(tmp_path, **payload)
    second = {
        path.name: path.read_bytes()
        for path in tmp_path.iterdir()
        if path.is_file()
    }

    assert set(first) == {
        "run_manifest.json",
        "all_results.csv",
        "failures.json",
        "status.json",
        "selection.json",
    }
    assert first == second
    assert set(destinations) == set(first)
    assert not list(tmp_path.glob(".*.tmp"))


def runner_row(case):
    score = (
        500.0
        - 10.0 * float(case.update_prob)
        - 0.01 * float(case.sweeps)
        - abs(float(case.accumulator_mu) - 0.25)
    )
    if case.mode == "classic":
        score = 520.0
    return {
        "phase": case.phase,
        "mode": case.mode,
        "quant_method": case.quant_method,
        "accumulator_bits": case.accumulator_bits,
        "accumulator_mu": case.accumulator_mu,
        "update_prob": case.update_prob,
        "sweeps": case.sweeps,
        "epochs": case.epochs,
        "seed": case.seed,
        "name": case.name,
        "variant": case.variant,
        "complete": True,
        "frozen": False,
        "fingerprint_valid": True,
        "config_fingerprint": hashlib.sha256(case.name.encode()).hexdigest(),
        "trajectory_fingerprint": hashlib.sha256(case.name.encode()).hexdigest(),
        "accuracy_auc": score,
        "final_test_acc": score / 10.0,
        "best_test_acc": score / 10.0,
        "worst_tail_accuracy": score / 10.0 - 0.5,
        "late_drop_pp": 0.25,
        "final_train_loss": 1.0,
        "current_batch_loss_count": 20,
        "mean_current_batch_loss_delta": -0.01,
        "next_batch_loss_count": 20,
        "mean_next_batch_loss_delta": -0.01,
        "mean_ising_step_sec": 0.1 if case.mode == "ising" else 0.0,
        "mean_ising_time_per_sweep_sec": 0.001 if case.mode == "ising" else 0.0,
        "mean_accepted_hamming": 0.003 if case.mode == "ising" else None,
        "mean_proposal_spin_flip_rate": 0.1 if case.mode == "ising" else None,
        "complete_j_aug_evidence": True if case.mode == "ising" else None,
        "post_clip_target_rms_count": 1 if case.mode == "ising" else 0,
        "max_post_clip_target_rms": 0.25 if case.mode == "ising" else None,
        "mean_accumulator_saturation_rate": 0.01 if case.mode == "ising" else None,
        "mean_accumulator_reset_rate": 0.02 if case.mode == "ising" else None,
        "quantized_element_ops": 100.0 if case.quant_method == "int_sym_augmented" else 0.0,
        "peak_memory_allocated_mb": 256.0,
        "peak_memory_reserved_mb": 512.0,
        "device_total_memory_mb": 8192.0,
    }


def test_phase0_gate_accepts_exact_model_and_three_case_contract():
    rows = [
        runner_row(case)
        for case in build_phase0_cases(epochs=2, seed=2026)
    ]

    gate = study.evaluate_phase0_gate(
        rows,
        model_contract={"total_parameters": 284_464, "binary_convolutions": 8},
    )

    assert gate["passed"] is True
    assert gate["case_count"] == 3
    assert gate["max_reserved_memory_ratio"] == pytest.approx(0.0625)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("complete_j_aug_evidence", False, "complete J_aug"),
        ("post_clip_target_rms_count", 0, "post-clip"),
        ("mean_accumulator_saturation_rate", 1.01, "saturation"),
        ("mean_accumulator_reset_rate", -0.01, "reset"),
        ("quantized_element_ops", 0.0, "quantized"),
        ("peak_memory_reserved_mb", 7_500.0, "90%"),
        ("sweeps", 8, "configuration"),
    ),
)
def test_phase0_gate_rejects_invalid_ising_contract(field, value, message):
    rows = [
        runner_row(case)
        for case in build_phase0_cases(epochs=2, seed=2026)
    ]
    rows[-1][field] = value

    with pytest.raises(ValueError, match=message):
        study.evaluate_phase0_gate(
            rows,
            model_contract={"total_parameters": 284_464, "binary_convolutions": 8},
        )


@pytest.mark.parametrize(
    ("contract", "message"),
    (
        ({"total_parameters": 284_463, "binary_convolutions": 8}, "parameter"),
        ({"total_parameters": 284_464, "binary_convolutions": 7}, "binary"),
    ),
)
def test_phase0_gate_rejects_wrong_model_contract(contract, message):
    rows = [
        runner_row(case)
        for case in build_phase0_cases(epochs=2, seed=2026)
    ]

    with pytest.raises(ValueError, match=message):
        study.evaluate_phase0_gate(rows, model_contract=contract)


def test_phase0_runner_records_passed_gate(tmp_path):
    experiments = importlib.import_module("tools.cifar_shallow_wide_experiments")

    outcome = experiments.run_phase0(
        output_dir=tmp_path,
        epochs=2,
        seed=2026,
        max_train_batches=1,
        max_test_batches=1,
        case_runner=lambda case, **_kwargs: runner_row(case),
        model_contract={"total_parameters": 284_464, "binary_convolutions": 8},
    )

    assert outcome["status"]["phase0_gate_passed"] is True
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["phase0_gate"]["passed"] is True


def test_summary_marks_frozen_from_accepted_hamming_and_proposal_flip(tmp_path):
    case = study_case()
    history = valid_history(current_delta=-0.01, next_delta=-0.01)
    for row in history:
        row["ising_step_count"] = 1
        row["ising_step_total_sec"] = 0.4
        row["ising_diagnostics"] = {
            "layer1.0": {
                "num_records": 2,
                "accepted_hamming_distance": 0.0,
                "spin_flip_rate": 0.25,
                "initial_energy_mean": 2.0,
                "final_energy_mean": 1.5,
                "best_energy_mean": 1.0,
                "energy_drop_mean": 1.0,
            }
        }

    summary = study.summarize_history(
        case, history, tmp_path / "history.json", fingerprint()
    )

    assert summary["variant"] == "accumulator_low"
    assert summary["frozen"] is True
    assert summary["mean_accepted_hamming"] == 0.0
    assert summary["mean_proposal_spin_flip_rate"] == pytest.approx(0.25)
    assert summary["mean_ising_time_per_sweep_sec"] == pytest.approx(0.1)


def test_summary_rejects_missing_ising_diagnostic_path(tmp_path):
    history = valid_history(current_delta=-0.01, next_delta=-0.01)
    for row in history:
        row.pop("ising_diagnostics")
    with pytest.raises(ValueError, match="missing or frozen Ising diagnostics"):
        study.summarize_history(
            study_case(), history, tmp_path / "history.json", fingerprint()
        )


def test_summary_derives_complete_j_aug_and_post_clip_rms_evidence(tmp_path):
    history = valid_history(current_delta=-0.01, next_delta=-0.01)
    for row in history:
        row["ising_compute_stats"] = {
            "layer1.0": {
                "num_records": 1,
                "D": 2,
                "K": 3,
                "ising_j_aug_elements": 27.0,
                "ising_j_aug_logical_bytes": 27.0,
            }
        }
        row["ising_quantization_stats"] = {
            "layer1.0": {
                "num_records": 1,
                "method": "int_sym_augmented",
                "source": "augmented_fixed_spin",
                "quantized_element_ops": 27.0,
            }
        }
        row["ising_optimizer_state"] = {
            "target_step_rms": {
                "layer1.0": {"mean": 0.1, "min": 0.05, "max": 0.25}
            }
        }

    summary = study.summarize_history(
        study_case(), history, tmp_path / "history.json", fingerprint()
    )

    assert summary["complete_j_aug_evidence"] is True
    assert summary["post_clip_target_rms_count"] == 2
    assert summary["max_post_clip_target_rms"] == pytest.approx(0.25)

    history[-1]["ising_compute_stats"]["layer1.0"]["ising_j_aug_elements"] = 26.0
    invalid = study.summarize_history(
        study_case(), history, tmp_path / "history.json", fingerprint()
    )
    assert invalid["complete_j_aug_evidence"] is False


def test_run_case_skips_exact_complete_history_and_rejects_partial_mismatch(
    tmp_path, monkeypatch
):
    experiments = importlib.import_module("tools.cifar_shallow_wide_experiments")
    case = build_phase0_cases(epochs=1, seed=2026)[0]
    config = build_config(case, tmp_path, 1, 1, 1)
    canonical = experiments.trajectory_fingerprint(config)
    history = [
        {
            "epoch": 1,
            "test_acc": 50.0,
            "train_loss": 1.0,
            "trajectory_fingerprint": canonical["sha256"],
        }
    ]
    Path(config.history_path).parent.mkdir(parents=True, exist_ok=True)
    Path(config.history_path).write_text(json.dumps(history), encoding="utf-8")
    Path(config.status_path).write_text(
        json.dumps({"stage": "completed"}), encoding="utf-8"
    )
    monkeypatch.setattr(
        experiments,
        "run_training",
        lambda _config: pytest.fail("complete case must not retrain"),
    )

    row = experiments.run_case(
        case, output_dir=tmp_path, max_train_batches=1, max_test_batches=1
    )
    assert row["final_test_acc"] == 50.0

    Path(config.status_path).write_text(
        json.dumps({"stage": "running"}), encoding="utf-8"
    )
    import torch

    torch.save(
        {"trajectory_fingerprint": {"sha256": "0" * 64}},
        config.checkpoint_path,
    )
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        experiments.run_case(
            case, output_dir=tmp_path, max_train_batches=1, max_test_batches=1
        )


def test_run_case_requires_durable_completed_artifacts_after_training(
    tmp_path, monkeypatch
):
    experiments = importlib.import_module("tools.cifar_shallow_wide_experiments")
    case = build_phase0_cases(epochs=1, seed=2026)[0]
    config = build_config(case, tmp_path, 1, 1, 1)
    canonical = experiments.trajectory_fingerprint(config)
    returned_history = [
        {
            "epoch": 1,
            "test_acc": 50.0,
            "train_loss": 1.0,
            "trajectory_fingerprint": canonical["sha256"],
        }
    ]
    monkeypatch.setattr(
        experiments,
        "run_training",
        lambda _config: {"history": returned_history},
    )

    with pytest.raises(ValueError, match="durable completed artifacts"):
        experiments.run_case(
            case, output_dir=tmp_path, max_train_batches=1, max_test_batches=1
        )


def test_selection_input_detects_changed_results(tmp_path):
    experiments = importlib.import_module("tools.cifar_shallow_wide_experiments")
    rows = [runner_row(build_phase1_radius_cases(epochs=5, seed=2026)[0])]
    selection = study.select_phase1(rows)
    experiments._write_phase_state(
        tmp_path,
        cases=build_phase1_radius_cases(epochs=5, seed=2026)[:1],
        rows=rows,
        failures=[],
        status={"phase": "phase1", "stage": "completed"},
        selection=selection,
    )
    loaded = experiments.load_selection_input(tmp_path, expected_phase="phase1")
    assert loaded["selected_low"] == selection["selected_low"]

    with (tmp_path / "all_results.csv").open("a", encoding="utf-8") as handle:
        handle.write("changed\n")
    with pytest.raises(ValueError, match="results changed"):
        experiments.load_selection_input(tmp_path, expected_phase="phase1")


def test_phase1_runner_is_sequential_and_optional_100_failures_do_not_block(
    tmp_path,
):
    experiments = importlib.import_module("tools.cifar_shallow_wide_experiments")
    calls = []

    def fake_runner(case, **_kwargs):
        calls.append(case)
        if case.sweeps == 100:
            raise RuntimeError("optional high-sweep failure")
        return runner_row(case)

    outcome = experiments.run_phase1(
        output_dir=tmp_path,
        epochs=5,
        seed=2026,
        max_train_batches=1,
        max_test_batches=1,
        case_runner=fake_runner,
    )

    assert len(calls) == 11
    assert [case.sweeps for case in calls[:4]] == [4, 4, 4, 4]
    assert [case.sweeps for case in calls[4:6]] == [8, 8]
    assert [case.accumulator_mu for case in calls[6:8]] == [0.125, 0.5]
    assert [case.variant for case in calls[8:]] == [
        "no_accumulator_low",
        "accumulator_100",
        "no_accumulator_100",
    ]
    assert len(outcome["rows"]) == 9
    assert len(outcome["failures"]) == 2
    assert outcome["status"]["stage"] == "completed_with_optional_failures"
    assert outcome["selection"]["selected_low"]["sweeps"] in {4, 8}
    assert len(outcome["selection"]["results_sha256"]) == 64
    assert len(json.loads((tmp_path / "run_manifest.json").read_text())) == 11


def test_required_case_failure_persists_failed_status(tmp_path):
    experiments = importlib.import_module("tools.cifar_shallow_wide_experiments")

    def fail_required(_case, **_kwargs):
        raise RuntimeError("required failure")

    with pytest.raises(experiments.PhaseExecutionError):
        experiments.run_phase0(
            output_dir=tmp_path,
            epochs=2,
            seed=2026,
            max_train_batches=1,
            max_test_batches=1,
            case_runner=fail_required,
        )
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["stage"] == "failed"


def test_phase2_and_phase3_runner_use_validated_prior_selection(tmp_path):
    experiments = importlib.import_module("tools.cifar_shallow_wide_experiments")
    phase1_dir = tmp_path / "phase1"
    phase2_dir = tmp_path / "phase2"
    phase3_dir = tmp_path / "phase3"

    phase1 = experiments.run_phase1(
        output_dir=phase1_dir,
        epochs=5,
        seed=2026,
        max_train_batches=1,
        max_test_batches=1,
        case_runner=lambda case, **_kwargs: runner_row(case),
    )
    assert len(phase1["rows"]) == 11
    phase2 = experiments.run_phase2(
        output_dir=phase2_dir,
        epochs=20,
        seeds=(2026, 2027, 2028),
        selection_input=phase1_dir,
        max_train_batches=1,
        max_test_batches=1,
        case_runner=lambda case, **_kwargs: runner_row(case),
    )
    assert len(phase2["cases"]) == 12
    assert phase2["selection"]["phase"] == "phase2"
    phase3 = experiments.run_phase3(
        output_dir=phase3_dir,
        epochs=50,
        seeds=(2026, 2027, 2028),
        selection_input=phase2_dir,
        max_train_batches=1,
        max_test_batches=1,
        case_runner=lambda case, **_kwargs: runner_row(case),
    )
    expected = 15 if phase2["selection"]["high_sweep_gate"]["advanced"] else 12
    assert len(phase3["cases"]) == expected
    assert phase3["selection"]["phase"] == "phase3"

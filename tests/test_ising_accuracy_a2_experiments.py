from __future__ import annotations

import json
from pathlib import Path

import pytest

import tools.ising_accuracy_a2_experiments as experiments
from tools.ising_accuracy_a2_experiments import (
    ExperimentCase,
    _load_complete_history,
    _validate_output_dir,
    build_cases,
    build_config,
    build_paired_deltas,
    load_auto_selection,
    select_eta,
    select_gamma,
    summarize_history,
    write_selection,
)


def test_eta_phase_pairs_quantized_and_unquantized_cases():
    cases = build_cases("eta", ("cifar10",), 20, (2026, 2027, 2028))

    assert len(cases) == 18
    assert {c.eta for c in cases} == {0.05, 0.10, 0.25}
    assert {c.gamma for c in cases} == {0.0}
    assert {c.quant_method for c in cases} == {"none", "int_sym_augmented"}


def test_gamma_phase_includes_zero_control_and_paired_quantization():
    cases = build_cases(
        "gamma",
        ("cifar10",),
        20,
        (2026,),
        selected_eta=0.10,
    )

    assert len(cases) == 8
    assert {c.gamma for c in cases} == {0.0, 0.02, 0.05, 0.10}


def test_later_phase_requires_explicit_selection():
    with pytest.raises(ValueError, match="selected_eta"):
        build_cases("gamma", ("cifar10",), 20, (2026,))
    with pytest.raises(ValueError, match="selected_eta.*selected_gamma"):
        build_cases("formal", ("mnist", "cifar10"), 50, (2026,))


def test_case_name_and_a2_config_encode_immutable_case(tmp_path):
    case = ExperimentCase("cifar10", 0.1, 0.02, "int_sym_augmented", 20, 2026)

    assert case.name == "cifar10_eta0p1_gamma0p02_int8_e20_seed2026"
    config = build_config(case, tmp_path)

    assert Path(config.history_path).parent.name == case.name
    assert config.ising_eta == pytest.approx(0.1)
    assert config.ising_gamma == pytest.approx(0.02)
    assert config.ising_target_rms_floor == pytest.approx(1e-8)
    assert config.ising_target_step_rms_max == pytest.approx(0.25)
    assert config.ising_stage_wise is True
    assert config.ising_coupling_quant_method == "int_sym_augmented"
    assert config.ising_coupling_quant_bits == 8
    assert config.ising_update_mode == "probabilistic"
    assert config.ising_diagnostics is True


def test_resume_accepts_only_readable_complete_history(tmp_path):
    path = tmp_path / "history.json"
    assert _load_complete_history(path, 2) is None

    path.write_text("not json", encoding="utf-8")
    assert _load_complete_history(path, 2) is None

    path.write_text(json.dumps([{"epoch": 1}]), encoding="utf-8")
    assert _load_complete_history(path, 2) is None

    complete = [{"epoch": 1}, {"epoch": 2}]
    path.write_text(json.dumps(complete), encoding="utf-8")
    assert _load_complete_history(path, 2) == complete


def _history(accuracies=(70.0, 75.0, 73.0, 76.0, 74.0)):
    rows = []
    for epoch, accuracy in enumerate(accuracies, 1):
        rows.append(
            {
                "epoch": epoch,
                "test_acc": accuracy,
                "train_loss": 1.0 / epoch,
                "epoch_duration_sec": 10.0 + epoch,
                "ising_step_total_sec": 2.0 + epoch,
                "ising_optimizer_state": {
                    "target_rms": {"conv": {"mean": 0.01 * epoch}},
                    "target_floor_hit_rate": {"conv": 0.1 * epoch},
                    "target_step_rms": {"conv": {"mean": 0.02 * epoch}},
                },
                "ising_diagnostics": {
                    "conv": {
                        "accepted_hamming_distance": 3.0 * epoch,
                        "spin_flip_rate": 0.01 * epoch,
                    }
                },
                "ising_quantization_stats": {
                    "conv": {"relative_mse": 0.001 * epoch, "zero_rate": 0.2}
                },
            }
        )
    return rows


def test_summary_computes_accuracy_tail_hardware_and_timing_metrics(tmp_path):
    case = ExperimentCase("cifar10", 0.1, 0.0, "int_sym_augmented", 5, 2026)

    row = summarize_history(case, _history(), tmp_path / "history.json")

    assert row["final_test_acc"] == pytest.approx(74.0)
    assert row["best_test_acc"] == pytest.approx(76.0)
    assert row["accuracy_auc"] == pytest.approx(368.0)
    assert row["best_to_final_gap_pp"] == pytest.approx(2.0)
    assert row["max_second_half_drop_pp"] == pytest.approx(2.0)
    assert row["worst_tail5_test_acc"] == pytest.approx(70.0)
    assert row["tail5_test_acc_std"] == pytest.approx(2.059126, rel=1e-5)
    assert row["mean_target_raw_rms"] == pytest.approx(0.03)
    assert row["mean_target_floor_hit_rate"] == pytest.approx(0.3)
    assert row["mean_target_step_rms"] == pytest.approx(0.06)
    assert row["mean_hamming_distance"] == pytest.approx(9.0)
    assert row["mean_spin_flip_rate"] == pytest.approx(0.03)
    assert row["mean_quant_relative_mse"] == pytest.approx(0.003)
    assert row["mean_quant_zero_rate"] == pytest.approx(0.2)
    assert row["mean_epoch_duration_sec"] == pytest.approx(13.0)
    assert row["mean_ising_step_sec"] == pytest.approx(5.0)


def test_second_half_drop_is_chronological_not_the_tail_range(tmp_path):
    case = ExperimentCase("cifar10", 0.1, 0.0, "int_sym_augmented", 5, 2026)

    row = summarize_history(case, _history((60.0, 65.0, 70.0, 75.0, 80.0)), tmp_path / "history.json")

    assert row["max_second_half_drop_pp"] == pytest.approx(0.0)


def test_generic_hamming_or_flip_diagnostics_are_not_accepted_hamming(tmp_path):
    case = ExperimentCase("cifar10", 0.1, 0.0, "int_sym_augmented", 5, 2026)
    history = _history()
    for epoch in history:
        epoch["ising_diagnostics"]["conv"].pop("accepted_hamming_distance")
        epoch["ising_diagnostics"]["conv"]["hamming_distance"] = 99.0

    row = summarize_history(case, history, tmp_path / "history.json")

    assert row["mean_hamming_distance"] is None
    assert row["mean_spin_flip_rate"] == pytest.approx(0.03)


def test_summary_exposes_accepted_hamming_independently_of_spin_flip_rate(tmp_path):
    case = ExperimentCase("cifar10", 0.1, 0.0, "int_sym_augmented", 1, 2026)
    history = _history((70.0,))
    history[0]["ising_diagnostics"]["conv"] = {
        "accepted_hamming_distance": 0.375,
        "spin_flip_rate": 0.875,
        "num_records": 1,
    }

    row = summarize_history(case, history, tmp_path / "history.json")

    assert row["mean_hamming_distance"] == pytest.approx(0.375)
    assert row["mean_spin_flip_rate"] == pytest.approx(0.875)


def _result(quant_method, *, eta=0.1, gamma=0.0, seed=2026, auc=100.0, final=80.0, drop=2.0, tail=78.0):
    return {
        "dataset": "cifar10",
        "eta": eta,
        "gamma": gamma,
        "quant_method": quant_method,
        "seed": seed,
        "accuracy_auc": auc,
        "final_test_acc": final,
        "max_second_half_drop_pp": drop,
        "worst_tail5_test_acc": tail,
        "best_test_acc": final + 1.0,
        "best_to_final_gap_pp": 1.0,
        "tail5_test_acc_std": 0.5,
        "mean_target_raw_rms": 0.1,
        "mean_target_floor_hit_rate": 0.0,
        "mean_target_step_rms": 0.2,
        "mean_hamming_distance": 3.0,
        "mean_spin_flip_rate": 0.2,
        "mean_quant_relative_mse": 0.01 if quant_method != "none" else 0.0,
        "mean_quant_zero_rate": 0.2 if quant_method != "none" else 0.0,
        "mean_epoch_duration_sec": 10.0,
        "mean_ising_step_sec": 4.0,
    }


def test_paired_deltas_are_int8_minus_none_for_each_matched_case():
    none = _result("none", auc=100.0, final=80.0)
    int8 = _result("int_sym_augmented", auc=98.0, final=79.5)

    paired = build_paired_deltas([int8, none])

    assert len(paired) == 1
    assert paired[0]["dataset"] == "cifar10"
    assert paired[0]["accuracy_auc_delta_int8_minus_none"] == pytest.approx(-2.0)
    assert paired[0]["final_test_acc_delta_int8_minus_none"] == pytest.approx(-0.5)


def test_eta_selection_uses_only_deployable_int8_and_deterministic_ranking():
    rows = []
    for eta, auc, final, drop in ((0.05, 100.0, 80.0, 1.0), (0.1, 101.0, 79.0, 2.0), (0.25, 101.0, 81.0, 3.0)):
        for seed in (2026, 2027):
            rows.append(_result("int_sym_augmented", eta=eta, seed=seed, auc=auc, final=final, drop=drop))
            rows.append(_result("none", eta=eta, seed=seed, auc=999.0, final=99.0, drop=0.0))

    selection = select_eta(rows)

    assert selection["selected_eta"] == pytest.approx(0.25)
    assert selection["selection_basis"] == "deployable_int8_only"
    assert [entry["eta"] for entry in selection["ranking"]] == [0.25, 0.1, 0.05]


def test_eta_selection_rejects_frozen_case_when_accepted_hamming_is_unavailable():
    frozen = _result("int_sym_augmented") | {
        "mean_hamming_distance": None,
        "mean_spin_flip_rate": 0.0,
    }

    with pytest.raises(ValueError, match="non-frozen"):
        select_eta([frozen])


@pytest.mark.parametrize("flip_rate", [None, float("nan"), float("inf")])
def test_eta_selection_rejects_missing_or_nonfinite_flip_rate_when_hamming_is_unavailable(flip_rate):
    invalid = _result("int_sym_augmented") | {
        "mean_hamming_distance": None,
        "mean_spin_flip_rate": flip_rate,
    }

    with pytest.raises(ValueError, match="non-frozen"):
        select_eta([invalid])


def test_eta_selection_does_not_let_incomplete_high_scoring_configuration_beat_full_cohort():
    rows = []
    for seed in (2026, 2027, 2028):
        rows.extend(
            [
                _result("none", eta=0.05, seed=seed, auc=100.0, final=80.0),
                _result("int_sym_augmented", eta=0.05, seed=seed, auc=100.0, final=80.0),
                _result("none", eta=0.25, seed=seed, auc=99.0, final=79.0),
                _result("int_sym_augmented", eta=0.25, seed=seed, auc=99.0, final=79.0),
            ]
        )
    rows.extend(
        [
            _result("none", eta=0.1, seed=2026, auc=999.0, final=99.0),
            _result("int_sym_augmented", eta=0.1, seed=2026, auc=999.0, final=99.0),
        ]
    )

    selection = select_eta(rows)

    assert selection["selected_eta"] == pytest.approx(0.05)
    assert {entry["eta"] for entry in selection["ranking"]} == {0.05, 0.25}


def test_eta_selection_rejects_duplicate_rows_in_an_apparently_full_cohort():
    rows = []
    for eta, auc in ((0.05, 100.0), (0.1, 99.0)):
        for seed in (2026, 2027, 2028):
            for quant in ("none", "int_sym_augmented"):
                rows.append(_result(quant, eta=eta, seed=seed, auc=auc, final=80.0))
    rows.append(_result("int_sym_augmented", eta=0.05, seed=2026, auc=999.0, final=99.0))

    selection = select_eta(rows)

    assert selection["selected_eta"] == pytest.approx(0.1)


def test_gamma_selection_requires_identical_full_cohort_to_gamma_zero():
    rows = []
    for seed in (2026, 2027, 2028):
        for quant in ("none", "int_sym_augmented"):
            rows.append(_result(quant, gamma=0.0, seed=seed, auc=100.0, final=80.0, drop=4.0, tail=75.0))
            rows.append(_result(quant, gamma=0.05, seed=seed, auc=99.5, final=79.8, drop=3.0, tail=76.0))
    for quant in ("none", "int_sym_augmented"):
        rows.append(_result(quant, gamma=0.02, seed=2026, auc=110.0, final=90.0, drop=1.0, tail=85.0))

    selection = select_gamma(rows, selected_eta=0.1)

    assert selection["selected_gamma"] == pytest.approx(0.05)
    incomplete = next(entry for entry in selection["evidence"] if entry["gamma"] == pytest.approx(0.02))
    assert incomplete["qualifies"] is False
    assert incomplete["cohort_complete"] is False


def test_gamma_selection_rejects_same_size_but_mismatched_seed_cohort():
    rows = []
    for seed in (2026, 2027, 2028):
        for quant in ("none", "int_sym_augmented"):
            rows.append(_result(quant, gamma=0.0, seed=seed, auc=100.0, final=80.0, drop=4.0, tail=75.0))
    for seed in (2026, 2029, 2030):
        for quant in ("none", "int_sym_augmented"):
            rows.append(_result(quant, gamma=0.02, seed=seed, auc=100.0, final=80.0, drop=2.0, tail=77.0))

    selection = select_gamma(rows, selected_eta=0.1)

    assert selection["selected_gamma"] == pytest.approx(0.0)
    candidate = next(entry for entry in selection["evidence"] if entry["gamma"] == pytest.approx(0.02))
    assert candidate["cohort_complete"] is False


def test_gamma_selection_applies_stability_and_non_regression_gate():
    rows = []
    for seed in (2026, 2027):
        rows.extend(
            [
                _result("none", gamma=0.0, seed=seed, auc=100.0, final=80.0, drop=4.0, tail=75.0),
                _result("int_sym_augmented", gamma=0.0, seed=seed, auc=100.0, final=80.0, drop=4.0, tail=75.0),
                _result("none", gamma=0.02, seed=seed, auc=99.2, final=79.6, drop=3.0, tail=76.0),
                _result("int_sym_augmented", gamma=0.02, seed=seed, auc=99.2, final=79.6, drop=3.0, tail=76.0),
                _result("none", gamma=0.05, seed=seed, auc=98.0, final=80.2, drop=2.0, tail=77.0),
                _result("int_sym_augmented", gamma=0.05, seed=seed, auc=98.0, final=80.2, drop=2.0, tail=77.0),
                _result("none", gamma=0.10, seed=seed, auc=100.1, final=80.1, drop=4.0, tail=76.0),
                _result("int_sym_augmented", gamma=0.10, seed=seed, auc=100.1, final=80.1, drop=4.0, tail=76.0),
            ]
        )

    selection = select_gamma(rows, selected_eta=0.1)

    assert selection["selected_gamma"] == pytest.approx(0.02)
    assert selection["fallback_to_zero"] is False
    assert selection["gate_thresholds"] == {
        "max_relative_mean_auc_loss": 0.01,
        "max_mean_final_accuracy_loss_pp": 0.5,
        "requires_mean_late_drop_improvement": True,
        "requires_mean_worst_tail5_improvement": True,
    }


def test_gamma_selection_falls_back_to_zero_and_selection_json_is_stable(tmp_path):
    rows = [
        _result("none", gamma=0.0, auc=100.0, final=80.0, drop=2.0, tail=78.0),
        _result("int_sym_augmented", gamma=0.0, auc=100.0, final=80.0, drop=2.0, tail=78.0),
        _result("none", gamma=0.02, auc=100.0, final=80.0, drop=3.0, tail=77.0),
        _result("int_sym_augmented", gamma=0.02, auc=100.0, final=80.0, drop=3.0, tail=77.0),
    ]

    selection = select_gamma(rows, selected_eta=0.1)
    path = write_selection(tmp_path, selection)
    first = path.read_bytes()
    write_selection(tmp_path, selection)

    assert selection["selected_gamma"] == pytest.approx(0.0)
    assert selection["fallback_to_zero"] is True
    assert path.read_bytes() == first
    assert json.loads(first)["selected_eta"] == pytest.approx(0.1)


def test_failed_rerun_invalidates_stale_selection(tmp_path, monkeypatch):
    (tmp_path / "selection.json").write_text('{"selected_eta": 0.25}', encoding="utf-8")

    def fail_case(*args, **kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(experiments, "run_case", fail_case)
    result = experiments.main(
        [
            "--phase", "eta",
            "--datasets", "cifar10",
            "--epochs", "20",
            "--seeds", "2026",
            "--output-dir", str(tmp_path),
        ]
    )

    assert result == 1
    assert not (tmp_path / "selection.json").exists()
    failures = json.loads((tmp_path / "failures.json").read_text(encoding="utf-8"))
    assert len(failures) == 6


def test_resume_rejects_non_exact_epoch_sequences(tmp_path):
    path = tmp_path / "history.json"
    path.write_text(json.dumps([{"epoch": 1}, {"epoch": 3}]), encoding="utf-8")

    assert _load_complete_history(path, 2) is None


@pytest.mark.parametrize(
    "output_dir",
    [
        Path(r"D:\Study\Computer Science\Ising\TrainingAccelerate\outputs\modernized_ising_comparison\formal50"),
        Path(r"D:\Study\Computer Science\Ising\TrainingAccelerate\outputs\modernized_ising_comparison\formal50\nested"),
    ],
)
def test_protected_formal50_output_tree_is_rejected_before_writes(output_dir):
    with pytest.raises(ValueError, match="immutable.*formal50"):
        _validate_output_dir(output_dir)


def test_selection_writer_rejects_protected_tree_before_creating_files(tmp_path, monkeypatch):
    protected = tmp_path / "formal50"
    output_dir = protected / "nested"
    monkeypatch.setattr(experiments, "PROTECTED_FORMAL50_OUTPUT", protected)

    with pytest.raises(ValueError, match="immutable.*formal50"):
        write_selection(output_dir, {"phase": "eta", "selected_eta": 0.1})

    assert not output_dir.exists()


@pytest.mark.parametrize("invalid", [True, float("nan"), float("inf"), float("-inf")])
def test_auto_selection_rejects_boolean_and_nonfinite_selected_values(tmp_path, invalid):
    (tmp_path / "selection.json").write_text(
        json.dumps(
            {
                "phase": "eta",
                "selection_basis": "deployable_int8_only",
                "selected_eta": invalid,
                "ranking": [{"eta": invalid}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="finite numeric selected_eta"):
        load_auto_selection(tmp_path, expected_phase="eta")


def test_auto_selection_rejects_wrong_phase_or_eta_evidence_provenance(tmp_path):
    path = tmp_path / "selection.json"
    path.write_text(
        json.dumps(
            {
                "phase": "gamma",
                "selection_basis": "deployable_int8_stability_non_regression_gate",
                "selected_eta": 0.1,
                "selected_gamma": 0.02,
                "evidence": [{"eta": 0.1, "gamma": 0.02, "qualifies": True}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected eta.*gamma"):
        load_auto_selection(tmp_path, expected_phase="eta")

    path.write_text(
        json.dumps(
            {
                "phase": "eta",
                "selection_basis": "deployable_int8_only",
                "selected_eta": 0.1,
                "ranking": [{"eta": 0.25}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="selected_eta.*ranking"):
        load_auto_selection(tmp_path, expected_phase="eta")


def test_gamma_auto_selection_validates_eta_and_gamma_against_evidence(tmp_path):
    (tmp_path / "selection.json").write_text(
        json.dumps(
            {
                "phase": "gamma",
                "selection_basis": "deployable_int8_stability_non_regression_gate",
                "selected_eta": 0.1,
                "selected_gamma": 0.02,
                "fallback_to_zero": False,
                "evidence": [{"eta": 0.25, "gamma": 0.02, "qualifies": True}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="selected_eta.*evidence"):
        load_auto_selection(tmp_path, expected_phase="gamma")


def test_write_selection_uses_sibling_atomic_replace_and_cleans_temp_on_failure(tmp_path, monkeypatch):
    replaced = []
    original_replace = experiments.os.replace

    def spy_replace(source, target):
        replaced.append((Path(source), Path(target)))
        original_replace(source, target)

    monkeypatch.setattr(experiments.os, "replace", spy_replace)
    path = write_selection(tmp_path, {"phase": "eta", "selected_eta": 0.1})

    assert path.exists()
    assert len(replaced) == 1
    assert replaced[0][0].parent == tmp_path
    assert replaced[0][1] == path

    def fail_replace(source, target):
        raise OSError("replace failed")

    monkeypatch.setattr(experiments.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        write_selection(tmp_path, {"phase": "eta", "selected_eta": 0.25})
    assert json.loads(path.read_text(encoding="utf-8"))["selected_eta"] == pytest.approx(0.1)
    assert not list(tmp_path.glob("*.tmp"))

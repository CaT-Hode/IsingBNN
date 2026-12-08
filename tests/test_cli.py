import json
import importlib.util
import math
import subprocess
import sys
from pathlib import Path
import textwrap

import pytest
import torch
import training

from main import _train_config_from_namespace, build_parser
from training import (
    TrainConfig,
    _epoch_history,
    _resolve_ising_beta_init,
    alias_checkpoint_paths,
    default_best_checkpoint_path,
    default_checkpoint_path,
    default_history_path,
    default_latest_checkpoint_path,
)

ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str):
    return subprocess.run(
        [sys.executable, "main.py", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )


def test_cli_help_smoke():
    result = _run("--help")
    assert "train" in result.stdout
    assert "test" in result.stdout
    assert "plot" in result.stdout
    assert "tune" in result.stdout


def test_train_and_test_smoke(tmp_path):
    history_path = tmp_path / "smoke_history.json"
    checkpoint_path = tmp_path / "smoke_model.pt"

    train_result = _run(
        "train",
        "--mode",
        "classic",
        "--dataset",
        "mnist",
        "--epochs",
        "1",
        "--batch_size",
        "512",
        "--num_workers",
        "0",
        "--history_path",
        str(history_path),
        "--checkpoint_path",
        str(checkpoint_path),
    )

    assert history_path.exists()
    assert checkpoint_path.exists()
    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert len(history) == 1
    assert "Checkpoint saved to" in train_result.stdout

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    assert checkpoint["dataset"] == "mnist"
    assert checkpoint["mode"] == "classic"
    assert checkpoint["best_model_state_dict"] is not None
    assert history[0]["trajectory_fingerprint"] == checkpoint[
        "trajectory_fingerprint"
    ]["sha256"]

    test_result = _run(
        "test",
        "--checkpoint_path",
        str(checkpoint_path),
        "--batch_size",
        "512",
        "--num_workers",
        "0",
    )
    assert "Accuracy:" in test_result.stdout

    best_result = _run(
        "test",
        "--checkpoint_path",
        str(checkpoint_path.with_name("smoke_model_best.pt")),
        "--batch_size",
        "512",
        "--num_workers",
        "0",
    )
    assert "Accuracy:" in best_result.stdout


def test_default_output_conventions():
    config = TrainConfig(mode="ising", dataset="mnist")
    assert default_history_path(config).endswith("outputs/history/mnist_ising.json")
    assert default_checkpoint_path(config).endswith("outputs/checkpoints/mnist_ising.pt")
    assert default_latest_checkpoint_path(config).endswith("outputs/checkpoints/mnist_ising_latest.pt")
    assert default_best_checkpoint_path(config).endswith("outputs/checkpoints/mnist_ising_best.pt")
    latest_path, best_path = alias_checkpoint_paths(config, "tmp/model.pt")
    assert Path(latest_path).as_posix().endswith("tmp/model_latest.pt")
    assert Path(best_path).as_posix().endswith("tmp/model_best.pt")


def test_cli_exposes_modernized_ising_controls_and_rejects_split_quantization():
    parser = build_parser()
    args = parser.parse_args(
        [
            "train",
            "--ising_gamma",
            "0.15",
            "--ising_target_ema_decay",
            "0.95",
            "--no-ising_stage_wise",
            "--ising_coupling_quant_method",
            "int_sym_augmented",
        ]
    )
    config = _train_config_from_namespace(args)

    assert config.ising_gamma == pytest.approx(0.15)
    assert config.ising_target_ema_decay == pytest.approx(0.95)
    assert config.ising_stage_wise is False
    assert config.ising_coupling_quant_method == "int_sym_augmented"

    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--ising_coupling_quant_target", "J_only"])


def test_cli_parses_a2_scale_controls():
    args = build_parser().parse_args(
        [
            "train",
            "--mode",
            "ising",
            "--dataset",
            "mnist",
            "--ising_target_rms_floor",
            "1e-9",
            "--ising_target_step_rms_max",
            "0.15",
        ]
    )
    config = _train_config_from_namespace(args)

    assert config.ising_target_rms_floor == pytest.approx(1e-9)
    assert config.ising_target_step_rms_max == pytest.approx(0.15)


def test_cli_parses_accumulator_and_loss_diagnostic_controls():
    parser = build_parser()
    args = parser.parse_args(
        [
            "train",
            "--mode",
            "ising",
            "--dataset",
            "cifar10",
            "--model_variant",
            "cifar_shallow_wide",
            "--ising_accumulator_bits",
            "4",
            "--ising_accumulator_mu",
            "0.5",
            "--ising_accumulator_deadzone",
            "0.25",
            "--ising_loss_diagnostics",
            "--ising_loss_diagnostics_interval",
            "10",
        ]
    )
    config = _train_config_from_namespace(args)

    assert config.ising_accumulator_bits == 4
    assert config.ising_accumulator_mu == pytest.approx(0.5)
    assert config.ising_accumulator_deadzone == pytest.approx(0.25)
    assert config.ising_loss_diagnostics is True
    assert config.ising_loss_diagnostics_interval == 10


@pytest.mark.parametrize("interval", ["0", "-1"])
def test_cli_rejects_non_positive_loss_diagnostic_interval(interval, capsys):
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(
            ["train", "--ising_loss_diagnostics_interval", interval]
        )

    assert (
        "ising_loss_diagnostics_interval must be a positive integer"
        in capsys.readouterr().err
    )


def test_toml_loss_diagnostic_interval_is_validated_before_training_setup(
    monkeypatch,
    tmp_path,
):
    config_path = tmp_path / "invalid_loss_interval.toml"
    config_path.write_text(
        textwrap.dedent(
            """
            [training]
            mode = "ising"
            dataset = "mnist"
            ising_loss_diagnostics = true
            ising_loss_diagnostics_interval = 0
            """
        ).strip(),
        encoding="utf-8",
    )
    args = build_parser().parse_args(["train", "--config", str(config_path)])
    config = _train_config_from_namespace(args)
    monkeypatch.setattr(
        training,
        "build_dataloaders",
        lambda **_kwargs: pytest.fail("invalid TOML reached training setup"),
    )

    with pytest.raises(
        ValueError,
        match="ising_loss_diagnostics_interval must be a positive integer",
    ):
        training.run_training(config)


def test_accumulator_and_loss_diagnostic_controls_are_recorded_in_history():
    config = TrainConfig(
        mode="ising",
        ising_accumulator_bits=4,
        ising_accumulator_mu=0.5,
        ising_accumulator_deadzone=0.25,
        ising_loss_diagnostics=True,
        ising_loss_diagnostics_interval=10,
    )
    loss_summary = {
        "current_batch_loss_delta": -0.125,
        "current_batch_count": 2,
        "next_batch_loss_delta": -0.25,
        "next_batch_count": 1,
    }

    history = _epoch_history(
        epoch=1,
        avg_loss=0.5,
        raw_test_acc=90.0,
        ema_test_acc=None,
        best_test_acc=90.0,
        current_lr=1e-3,
        current_ising_eta=0.2,
        current_ising_beta_init=0.1,
        current_ising_layer_force_scales=None,
        current_ising_state=None,
        current_ising_diagnostics=None,
        current_ising_int_mac_diagnostics=None,
        current_ising_quantization_stats=None,
        current_ising_compute_stats=None,
        current_ising_update_loss=loss_summary,
        compute_profile_summary=None,
        config=config,
        compile_active=False,
        train_batches_per_epoch=2,
        measured_train_batches=2,
        epoch_duration_sec=1.0,
        forward_total_sec=0.1,
        backward_total_sec=0.2,
        adam_step_total_sec=0.1,
        ising_step_count=2,
        ising_step_total_sec=0.5,
        device=torch.device("cpu"),
    )

    assert history["ising_accumulator_bits"] == 4
    assert history["ising_accumulator_mu"] == pytest.approx(0.5)
    assert history["ising_accumulator_deadzone"] == pytest.approx(0.25)
    assert history["ising_loss_diagnostics"] is True
    assert history["ising_loss_diagnostics_interval"] == 10
    assert history["ising_update_loss"] == loss_summary
    assert history["device_total_memory_mb"] == 0.0
    json.dumps(history, allow_nan=False)


def test_a2_scale_controls_and_gamma_scale_mode_are_recorded_in_history():
    config = TrainConfig(
        mode="ising",
        ising_target_rms_floor=1e-9,
        ising_target_step_rms_max=0.15,
    )

    history = _epoch_history(
        epoch=1,
        avg_loss=0.5,
        raw_test_acc=90.0,
        ema_test_acc=None,
        best_test_acc=90.0,
        current_lr=1e-3,
        current_ising_eta=0.2,
        current_ising_beta_init=0.1,
        current_ising_layer_force_scales=None,
        current_ising_state=None,
        current_ising_diagnostics=None,
        current_ising_int_mac_diagnostics=None,
        current_ising_quantization_stats=None,
        current_ising_compute_stats=None,
        current_ising_update_loss=None,
        compute_profile_summary=None,
        config=config,
        compile_active=False,
        train_batches_per_epoch=1,
        measured_train_batches=1,
        epoch_duration_sec=1.0,
        forward_total_sec=0.1,
        backward_total_sec=0.2,
        adam_step_total_sec=0.1,
        ising_step_count=1,
        ising_step_total_sec=0.5,
        device=torch.device("cpu"),
    )

    assert history["ising_target_rms_floor"] == pytest.approx(1e-9)
    assert history["ising_target_step_rms_max"] == pytest.approx(0.15)
    assert history["ising_gamma_scale_mode"] == "residual_rms"


def test_phase_timer_accumulates_cpu_time_without_device_synchronization(monkeypatch):
    timestamps = iter([10.0, 10.25])
    monkeypatch.setattr(training.time, "perf_counter", lambda: next(timestamps))
    timer = training._PhaseTimer(torch.device("cpu"))

    token = timer.start("forward")
    timer.stop(token)

    assert timer.resolve() == {"forward": pytest.approx(0.25)}


def test_modernized_experiment_matrix_is_paired_across_datasets_and_seeds():
    spec = importlib.util.find_spec("tools.modernized_ising_comparison")
    assert spec is not None
    from tools.modernized_ising_comparison import build_cases

    cases = build_cases(epochs=50, seeds=(2026, 2027, 2028))

    assert len(cases) == 18
    assert {case.dataset for case in cases} == {"mnist", "cifar10"}
    assert {case.variant for case in cases} == {
        "classic",
        "ising_channel_rms_all_layers",
        "ising_modernized",
    }
    for dataset in {"mnist", "cifar10"}:
        for seed in {2026, 2027, 2028}:
            paired = [case for case in cases if case.dataset == dataset and case.seed == seed]
            assert len(paired) == 3


def test_cosine_epoch_beta_init_schedule_values():
    config = TrainConfig(
        mode="ising",
        dataset="mnist",
        epochs=5,
        ising_beta_init=0.1,
        ising_beta_init_schedule="cosine_epoch",
        ising_beta_init_end=10.0,
    )

    first = _resolve_ising_beta_init(config, 0)
    middle = _resolve_ising_beta_init(config, 2)
    last = _resolve_ising_beta_init(config, 4)

    assert first == 0.1
    assert math.isclose(middle, 0.1 + 9.9 * math.sin(math.pi / 4), rel_tol=1e-12)
    assert not math.isclose(middle, 0.1 + 9.9 * 0.5, rel_tol=1e-12)
    assert math.isclose(last, 10.0, rel_tol=1e-12)


def test_cli_accepts_cosine_epoch_beta_init_schedule():
    args = build_parser().parse_args(
        [
            "train",
            "--mode",
            "ising",
            "--dataset",
            "mnist",
            "--ising_beta_init_schedule",
            "cosine_epoch",
            "--ising_beta_init_end",
            "10.0",
        ]
    )
    config = _train_config_from_namespace(args)

    assert config.ising_beta_init_schedule == "cosine_epoch"
    assert config.ising_beta_init_end == 10.0


def test_train_from_config_file(tmp_path):
    config_path = tmp_path / "train.toml"
    history_path = tmp_path / "config_history.json"
    checkpoint_path = tmp_path / "config_model.pt"
    config_path.write_text(
        textwrap.dedent(
            f"""
            [training]
            mode = "classic"
            dataset = "mnist"
            epochs = 1
            batch_size = 512
            num_workers = 0
            history_path = "{history_path.as_posix()}"
            checkpoint_path = "{checkpoint_path.as_posix()}"
            """
        ).strip(),
        encoding="utf-8",
    )

    result = _run("train", "--config", str(config_path))
    assert history_path.exists()
    assert checkpoint_path.exists()
    assert checkpoint_path.with_name("config_model_latest.pt").exists()
    assert checkpoint_path.with_name("config_model_best.pt").exists()
    assert "Checkpoint saved to" in result.stdout


def test_experiment_directory_outputs():
    experiment_name = "pytest-experiment-layout"
    run_dir = ROOT / "outputs" / "runs" / experiment_name
    if run_dir.exists():
        for item in run_dir.iterdir():
            item.unlink()
        run_dir.rmdir()

    try:
        result = _run(
            "train",
            "--experiment_name",
            experiment_name,
            "--mode",
            "classic",
            "--dataset",
            "mnist",
            "--epochs",
            "1",
            "--batch_size",
            "512",
            "--num_workers",
            "0",
        )
        assert (run_dir / "history.json").exists()
        assert (run_dir / "checkpoint.pt").exists()
        assert (run_dir / "checkpoint_latest.pt").exists()
        assert (run_dir / "checkpoint_best.pt").exists()
        assert "outputs/runs/pytest-experiment-layout/checkpoint.pt" in result.stdout.replace("\\", "/")
    finally:
        if run_dir.exists():
            for item in run_dir.iterdir():
                item.unlink()
            run_dir.rmdir()


def test_resume_training_uses_total_target_epochs(tmp_path):
    checkpoint_path = tmp_path / "resume_model.pt"
    history_path = tmp_path / "resume_history.json"
    config_path = tmp_path / "resume.toml"
    config_path.write_text(
        textwrap.dedent(
            f"""
            [training]
            mode = "classic"
            dataset = "mnist"
            epochs = 2
            batch_size = 512
            num_workers = 0
            seed = 2026
            max_train_batches_per_epoch = 1
            max_test_batches = 1
            history_path = "{history_path.as_posix()}"
            checkpoint_path = "{checkpoint_path.as_posix()}"
            """
        ).strip(),
        encoding="utf-8",
    )
    config = TrainConfig(
        mode="classic",
        dataset="mnist",
        epochs=2,
        batch_size=512,
        num_workers=0,
        seed=2026,
        max_train_batches_per_epoch=1,
        max_test_batches=1,
        history_path=str(history_path),
        checkpoint_path=str(checkpoint_path),
    )

    def interrupt_after_first_epoch(completed_epoch, _checkpoint_path):
        assert completed_epoch == 1
        raise RuntimeError("simulated CLI interruption")

    with pytest.raises(RuntimeError, match="simulated CLI interruption"):
        training.run_training(config, epoch_checkpoint_callback=interrupt_after_first_epoch)

    _run(
        "train",
        "--config",
        str(config_path),
        "--resume_from",
        str(checkpoint_path),
    )

    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert len(history) == 2
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["next_epoch"] == 2


def test_ising_hooks_have_backward_data_accepts_x_and_dz_without_z():
    class _StubOptimizer:
        def __init__(self, record):
            self.record = record

    assert training._ising_hooks_have_backward_data(None) is True
    assert training._ising_hooks_have_backward_data(
        _StubOptimizer({"conv2": {"X": torch.zeros(1), "dZ": torch.zeros(1)}})
    ) is True
    assert training._ising_hooks_have_backward_data(
        _StubOptimizer({"conv2": {"X": torch.zeros(1)}})
    ) is False
    assert training._ising_hooks_have_backward_data(_StubOptimizer({})) is False


def test_recommended_toml_configs_load_and_build_valid_pipelines():
    from main import build_model, build_optimizers

    expected_configs = {
        "train_mnist_ising.toml": ("mnist", "mnist_tiny_cnn", 0, 4, 1, "none", True, False),
        "train_cifar_shallow_wide_ising.toml": ("cifar10", "cifar_shallow_wide", 4, 4, 1, "none", True, False),
        "train_cifar_shallow_wide_ising_stable.toml": ("cifar10", "cifar_shallow_wide", 0, 4, 1, "none", True, False),
        "train_cifar_bresnet20_ising.toml": ("cifar10", "bresnet20", 0, 4, 1, "none", True, False),
        "train_cifar_shallow_wide_ising_v2.toml": ("cifar10", "cifar_shallow_wide", 4, 10, 16, "curvature_aligned", True, False),
        "train_cifar_bnext_ising_v2.toml": ("cifar10", "cifar_shallow_wide_bnext", 4, 10, 16, "curvature_aligned", True, False),
        "train_cifar_bnext_ising_v3_fast.toml": ("cifar10", "cifar_shallow_wide_bnext", 4, 10, 16, "curvature_aligned_diag", True, True),
        "train_cifar_bnext_ising_v3.toml": ("cifar10", "cifar_shallow_wide_bnext", 4, 10, 16, "curvature_aligned_diag", False, True),
    }
    parser = build_parser()
    for filename, (dataset, variant, acc_bits, sweeps, pins, res_mode, stage_wise, qcf) in expected_configs.items():
        config_path = ROOT / "configs" / filename
        assert config_path.exists(), f"Missing recommended config: {filename}"
        args = parser.parse_args(["train", "--config", str(config_path)])
        config = _train_config_from_namespace(args)

        assert config.mode == "ising"
        assert config.dataset == dataset
        assert config.model_variant == variant
        assert config.ising_sweeps == sweeps
        assert config.ising_stage_wise is stage_wise
        assert config.ising_gamma == pytest.approx(0.1)
        assert config.ising_target_rms_floor == pytest.approx(1e-8)
        assert config.ising_target_step_rms_max == pytest.approx(0.25)
        assert config.ising_coupling_quant_method == "int_sym_augmented"
        assert config.ising_coupling_quant_bits == 8
        assert config.ising_accumulator_bits == acc_bits
        assert config.ising_fixed_spin_pins == pins
        assert config.ising_residual_scale_mode == res_mode
        assert config.ising_quant_field_correction is qcf

        model = build_model(config.dataset, torch.device("cpu"), model_variant=config.model_variant)
        adam_opt, ising_opt = build_optimizers(
            model=model,
            mode=config.mode,
            lr=config.lr,
            ising_sweeps=config.ising_sweeps,
            ising_beta_init=config.ising_beta_init,
            ising_beta_final=config.ising_beta_final,
            ising_beta_sweep_schedule=config.ising_beta_sweep_schedule,
            ising_update_prob=config.ising_update_prob,
            ising_eta=config.ising_eta,
            ising_gamma=config.ising_gamma,
            ising_target_ema_decay=config.ising_target_ema_decay,
            ising_target_rms_floor=config.ising_target_rms_floor,
            ising_target_step_rms_max=config.ising_target_step_rms_max,
            ising_stage_wise=config.ising_stage_wise,
            ising_update_mode=config.ising_update_mode,
            ising_force_scale_mode=config.ising_force_scale_mode,
            ising_coupling_quant_method=config.ising_coupling_quant_method,
            ising_coupling_quant_bits=config.ising_coupling_quant_bits,
            ising_accumulator_bits=config.ising_accumulator_bits,
            ising_accumulator_mu=config.ising_accumulator_mu,
            ising_accumulator_deadzone=config.ising_accumulator_deadzone,
            ising_residual_scale_mode=config.ising_residual_scale_mode,
            ising_residual_alpha=config.ising_residual_alpha,
            ising_accumulator_scale_mode=config.ising_accumulator_scale_mode,
            ising_accumulator_eta_floor=config.ising_accumulator_eta_floor,
            ising_fixed_spin_pins=config.ising_fixed_spin_pins,
            ising_h_clip_ratio=config.ising_h_clip_ratio,
            ising_quant_field_correction=config.ising_quant_field_correction,
        )
        assert adam_opt is not None
        assert ising_opt is not None
        assert ising_opt.accumulator_bits == acc_bits
        assert ising_opt.fixed_spin_pins == pins
        assert ising_opt.quant_field_correction is qcf


def test_tuning_components_follow_direct_binary_and_whole_jaug_contract():
    from models.bnn import BinaryConv2d, BinaryLinear
    from tools.tuning import _build_tuning_components

    device = torch.device("cpu")
    model, adam_optimizer, ising_optimizer, criterion = _build_tuning_components(
        num_sweeps=4,
        update_prob=0.3,
        eta=0.4,
        batch_size=64,
        device=device,
    )

    adam_param_ids = {
        id(param)
        for group in adam_optimizer.param_groups
        for param in group["params"]
    }
    for module in model.modules():
        if isinstance(module, (BinaryConv2d, BinaryLinear)):
            assert module.direct is True
            assert module.weight.requires_grad is False
            assert id(module.weight) not in adam_param_ids
            assert id(module.scale) in adam_param_ids

    assert ising_optimizer.stage_wise is True
    assert ising_optimizer.gamma == pytest.approx(0.1)
    assert ising_optimizer.target_rms_floor == pytest.approx(1e-8)
    assert ising_optimizer.target_step_rms_max == pytest.approx(0.25)
    assert ising_optimizer.coupling_quant_method == "int_sym_augmented"
    assert ising_optimizer.coupling_quant_bits == 8

    inputs = torch.randn(2, 1, 28, 28, device=device)
    targets = torch.tensor([0, 1], dtype=torch.long, device=device)
    adam_optimizer.zero_grad()
    loss = criterion(model(inputs), targets)
    loss.backward()
    adam_optimizer.step()
    ising_optimizer.step()
    assert ising_optimizer.stage_update_counts[ising_optimizer.stage_names[0]] == 1

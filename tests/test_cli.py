import json
import math
import subprocess
import sys
from pathlib import Path
import textwrap

import torch

from main import _train_config_from_namespace, build_parser
from training import (
    TrainConfig,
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


def test_default_output_conventions():
    config = TrainConfig(mode="ising", dataset="mnist")
    assert default_history_path(config).endswith("outputs/history/mnist_ising.json")
    assert default_checkpoint_path(config).endswith("outputs/checkpoints/mnist_ising.pt")
    assert default_latest_checkpoint_path(config).endswith("outputs/checkpoints/mnist_ising_latest.pt")
    assert default_best_checkpoint_path(config).endswith("outputs/checkpoints/mnist_ising_best.pt")
    latest_path, best_path = alias_checkpoint_paths(config, "tmp/model.pt")
    assert Path(latest_path).as_posix().endswith("tmp/model_latest.pt")
    assert Path(best_path).as_posix().endswith("tmp/model_best.pt")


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


def test_resume_training_extends_history(tmp_path):
    checkpoint_path = tmp_path / "resume_model.pt"
    history_path = tmp_path / "resume_history.json"

    _run(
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

    _run(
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
        "--resume_from",
        str(checkpoint_path),
    )

    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert len(history) == 2

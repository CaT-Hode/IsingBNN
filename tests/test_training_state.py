import json
import random
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import data_pipeline
import training
from models.bnn import BinaryConv2d, BinaryLinear
from solver.hybrid_optimizer import DynamicTargetQUBOOptimizer
from training import TestConfig as EvaluationConfig
from training import TrainConfig
from training_state import (
    atomic_torch_save,
    atomic_write_json,
    capture_dataloader_state,
    capture_rng_state,
    restore_dataloader_state,
    restore_rng_state,
    trajectory_fingerprint,
)


class _StateSolver:
    def __init__(self):
        self.num_sweeps = 4
        self.beta_init = 1.0
        self.beta_final = 10.0
        self.beta_schedule = "cosine"
        self.update_prob = 0.5
        self.update_mode = "probabilistic"
        self.schedule_updates = []

    def set_beta_schedule(self, *, beta_init=None, beta_final=None, beta_schedule=None):
        if beta_init is not None:
            self.beta_init = beta_init
        if beta_final is not None:
            self.beta_final = beta_final
        if beta_schedule is not None:
            self.beta_schedule = beta_schedule
        self.schedule_updates.append((self.beta_init, self.beta_final, self.beta_schedule))

    def solve_batch(self, J_aug, init_states=None, **_kwargs):
        return init_states.clone()


def _linear_optimizer(*, accumulator_bits=4, **kwargs):
    model = nn.Sequential(BinaryLinear(3, 2, bias=False))
    return DynamicTargetQUBOOptimizer(
        model,
        _StateSolver(),
        accumulator_bits=accumulator_bits,
        **kwargs,
    )


def test_ising_optimizer_state_round_trip_restores_full_trajectory():
    model = nn.Sequential(BinaryLinear(3, 2, bias=False))
    source = DynamicTargetQUBOOptimizer(
        model,
        _StateSolver(),
        eta=0.07,
        accumulator_bits=4,
        accumulator_mu=0.5,
        accumulator_deadzone=0.25,
    )
    source._target_second_moment["0"] = torch.tensor([[1.0, 4.0]])
    source._accumulators["0"] = torch.tensor(
        [[1, -3, 7], [0, 2, -1]], dtype=torch.int8
    )
    source._stage_index = 0
    source.stage_update_counts["0"] = 9
    source._diagnostic_step_index = 17
    source._int_mac_step_index = 11
    source.schedule_epoch = 3
    source.layer_force_scales["0"] = {
        "fan_in": 3,
        "force_scale": 1.0 / 3.0,
        "force_scale_mode": "theoretical_bound",
    }
    source.layer_effective_gammas["0"] = {
        "mean": 0.25,
        "min": 0.125,
        "max": 0.5,
    }

    restored_solver = _StateSolver()
    restored_solver.num_sweeps = 1
    restored_solver.beta_init = 0.1
    restored_solver.beta_final = 1.0
    restored_solver.beta_schedule = "linear"
    restored_solver.update_prob = 1.0
    restored_solver.update_mode = "synchronous"
    restored = DynamicTargetQUBOOptimizer(
        model,
        restored_solver,
        accumulator_bits=4,
        accumulator_mu=0.5,
        accumulator_deadzone=0.25,
    )
    restored.load_state_dict(source.state_dict())

    assert restored.eta == pytest.approx(0.07)
    assert restored.schedule_epoch == 3
    assert restored._stage_index == 0
    assert restored.stage_update_counts == {"0": 9}
    assert restored._diagnostic_step_index == 17
    assert restored._int_mac_step_index == 11
    assert torch.equal(restored._accumulators["0"], source._accumulators["0"])
    assert torch.equal(
        restored._target_second_moment["0"], source._target_second_moment["0"]
    )
    assert restored.layer_force_scales == source.layer_force_scales
    assert restored.layer_effective_gammas == source.layer_effective_gammas
    assert restored_solver.num_sweeps == 4
    assert restored_solver.update_prob == pytest.approx(0.5)
    assert restored_solver.update_mode == "probabilistic"
    assert restored_solver.schedule_updates == [(1.0, 10.0, "cosine")]


def test_ising_optimizer_state_rejects_missing_or_wrong_accumulator_shape():
    opt = _linear_optimizer()
    state = opt.state_dict()
    state["accumulators"] = {"0": torch.zeros(2, 4, dtype=torch.int8)}
    with pytest.raises(ValueError, match="accumulator shape"):
        opt.load_state_dict(state)


def test_ising_optimizer_state_rejects_control_mismatch():
    source = _linear_optimizer(accumulator_bits=4)
    disabled = _linear_optimizer(accumulator_bits=0)
    with pytest.raises(ValueError, match="accumulator_bits"):
        disabled.load_state_dict(source.state_dict())


def test_ising_optimizer_state_materializes_zero_accumulator_for_every_layer():
    model = nn.Sequential(
        BinaryLinear(3, 2, bias=False),
        BinaryLinear(2, 1, bias=False),
    )
    opt = DynamicTargetQUBOOptimizer(model, _StateSolver(), accumulator_bits=4)

    accumulators = opt.state_dict()["accumulators"]

    assert set(accumulators) == {"0", "1"}
    assert torch.equal(accumulators["0"], torch.zeros(2, 3, dtype=torch.int8))
    assert torch.equal(accumulators["1"], torch.zeros(1, 2, dtype=torch.int8))


def test_ising_optimizer_state_rejects_empty_four_bit_accumulator_map():
    opt = _linear_optimizer(accumulator_bits=4)
    state = opt.state_dict()
    state["accumulators"] = {}

    with pytest.raises(ValueError, match="accumulator keys"):
        opt.load_state_dict(state)


def test_ising_optimizer_state_rejects_partial_four_bit_accumulator_map():
    model = nn.Sequential(
        BinaryLinear(3, 2, bias=False),
        BinaryLinear(2, 1, bias=False),
    )
    opt = DynamicTargetQUBOOptimizer(model, _StateSolver(), accumulator_bits=4)
    state = opt.state_dict()
    state["accumulators"] = {"0": torch.zeros(2, 3, dtype=torch.int8)}

    with pytest.raises(ValueError, match="accumulator keys"):
        opt.load_state_dict(state)


def test_ising_optimizer_state_requires_empty_accumulator_map_when_disabled():
    opt = _linear_optimizer(accumulator_bits=0)
    state = opt.state_dict()
    assert state["accumulators"] == {}
    state["accumulators"] = {"0": torch.zeros(2, 3, dtype=torch.int8)}

    with pytest.raises(ValueError, match="accumulator keys"):
        opt.load_state_dict(state)


def test_ising_optimizer_state_rejects_boolean_schema_version():
    opt = _linear_optimizer()
    state = opt.state_dict()
    state["schema_version"] = True

    with pytest.raises(ValueError, match="schema_version"):
        opt.load_state_dict(state)


@pytest.mark.parametrize(
    ("section", "value", "message"),
    [
        ("accumulators", {"missing": torch.zeros(2, 3, dtype=torch.int8)}, "layer name"),
        ("target_second_moment", {"missing": torch.zeros(1, 2)}, "layer name"),
        (
            "layer_force_scales",
            {"missing": {"fan_in": 3}},
            "layer name",
        ),
    ],
)
def test_ising_optimizer_state_rejects_unknown_layer_names(section, value, message):
    opt = _linear_optimizer()
    state = opt.state_dict()
    state[section] = value
    with pytest.raises(ValueError, match=message):
        opt.load_state_dict(state)


@pytest.mark.parametrize(
    ("section", "tensor", "message"),
    [
        ("accumulators", torch.zeros(2, 3, dtype=torch.int16), "accumulator dtype"),
        ("target_second_moment", torch.zeros(1, 2, dtype=torch.float64), "target second moment dtype"),
    ],
)
def test_ising_optimizer_state_rejects_wrong_tensor_dtypes(section, tensor, message):
    opt = _linear_optimizer()
    state = opt.state_dict()
    state[section] = {"0": tensor}
    with pytest.raises(ValueError, match=message):
        opt.load_state_dict(state)


def test_ising_optimizer_state_rejects_wrong_target_second_moment_shape():
    opt = _linear_optimizer()
    state = opt.state_dict()
    state["target_second_moment"] = {"0": torch.zeros(2)}
    with pytest.raises(ValueError, match="target second moment shape"):
        opt.load_state_dict(state)


@pytest.mark.parametrize(
    ("trajectory_update", "message"),
    [
        ({"stage_index": 1}, "stage_index"),
        ({"stage_update_counts": {"missing": 0}}, "stage_update_counts"),
    ],
)
def test_ising_optimizer_state_rejects_invalid_stage_state(trajectory_update, message):
    opt = _linear_optimizer()
    state = opt.state_dict()
    state["trajectory"].update(trajectory_update)
    with pytest.raises(ValueError, match=message):
        opt.load_state_dict(state)


def test_ising_optimizer_state_accepts_flattened_convolution_accumulator_shape():
    model = nn.Sequential(BinaryConv2d(2, 3, kernel_size=2, bias=False))
    source = DynamicTargetQUBOOptimizer(
        model,
        _StateSolver(),
        accumulator_bits=4,
    )
    source._accumulators["0"] = torch.zeros(3, 8, dtype=torch.int8)
    source._target_second_moment["0"] = torch.zeros(1, 3, 1, 1)
    restored = DynamicTargetQUBOOptimizer(
        model,
        _StateSolver(),
        accumulator_bits=4,
    )

    restored.load_state_dict(source.state_dict())

    assert restored._accumulators["0"].shape == (3, 8)
    assert restored._target_second_moment["0"].shape == (1, 3, 1, 1)


def test_ising_optimizer_state_restores_unused_update_probability_for_even_odd_mode():
    source = _linear_optimizer()
    source.ising_solver.num_sweeps = 2
    source.ising_solver.update_mode = "even_odd"
    source.ising_solver.update_prob = 0.0
    restored = _linear_optimizer()

    restored.load_state_dict(source.state_dict())

    assert restored.ising_solver.update_mode == "even_odd"
    assert restored.ising_solver.update_prob == pytest.approx(0.0)


def test_rng_state_round_trip_covers_python_numpy_torch_and_cuda():
    state = capture_rng_state()
    expected = (random.random(), np.random.random(), torch.rand(3))
    expected_cuda = torch.rand(3, device="cuda") if torch.cuda.is_available() else None

    restore_rng_state(state)

    actual = (random.random(), np.random.random(), torch.rand(3))
    actual_cuda = torch.rand(3, device="cuda") if torch.cuda.is_available() else None
    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])
    if expected_cuda is not None:
        assert torch.equal(actual_cuda, expected_cuda)


def test_rng_restore_validates_every_component_before_mutating_live_rng():
    target = capture_rng_state()
    random.random()
    np.random.random()
    torch.rand(3)
    if torch.cuda.is_available():
        torch.rand(3, device="cuda")
    before = capture_rng_state()
    malformed = deepcopy(target)
    malformed["numpy"]["state"] = ["not-an-integer"]

    with pytest.raises(ValueError, match="NumPy RNG state"):
        restore_rng_state(malformed)

    assert_nested_equal(capture_rng_state(), before)


def test_trajectory_fingerprint_changes_for_trajectory_controls():
    base = TrainConfig(
        dataset="cifar10",
        model_variant="cifar_shallow_wide",
        epochs=20,
        seed=2026,
    )
    changed = replace(base, ising_accumulator_mu=0.5)

    assert trajectory_fingerprint(base)["sha256"] != trajectory_fingerprint(changed)["sha256"]


def test_trajectory_fingerprint_ignores_output_locations_but_tracks_target_epochs(tmp_path):
    base = TrainConfig(epochs=2, seed=2026)
    relocated = replace(
        base,
        experiment_name="relocated",
        history_path=str(tmp_path / "history.json"),
        checkpoint_path=str(tmp_path / "checkpoint.pt"),
        status_path=str(tmp_path / "status.json"),
        resume_from=str(tmp_path / "resume.pt"),
    )

    assert trajectory_fingerprint(relocated) == trajectory_fingerprint(base)
    assert trajectory_fingerprint(replace(base, epochs=3))["sha256"] != trajectory_fingerprint(base)["sha256"]


def test_atomic_torch_save_replaces_sibling_file(tmp_path):
    path = tmp_path / "checkpoint.pt"

    atomic_torch_save(path, {"value": torch.tensor([3])})

    assert torch.load(path, weights_only=True)["value"].item() == 3
    assert list(tmp_path.glob(".checkpoint.pt.*.tmp")) == []


def test_atomic_write_json_replaces_sibling_file(tmp_path):
    path = tmp_path / "history.json"

    atomic_write_json(path, {"epochs": [1, 2]})

    assert path.read_text(encoding="utf-8").endswith("\n")
    assert list(tmp_path.glob(".history.json.*.tmp")) == []


def test_dataloader_state_round_trip_restores_owned_generator_and_sampler_type():
    dataset = TensorDataset(torch.arange(8))
    source_generator = torch.Generator().manual_seed(2026)
    source = DataLoader(dataset, batch_size=2, shuffle=True, generator=source_generator)
    state = capture_dataloader_state(source)
    expected = list(iter(source.sampler))
    restore_dataloader_state(source, state)
    actual = list(iter(source.sampler))

    assert actual == expected
    assert state["sampler"]["type"].endswith("RandomSampler")


def test_dataloader_restore_validates_all_generators_before_mutating_shared_generator():
    dataset = TensorDataset(torch.arange(8))
    generator = torch.Generator().manual_seed(2026)
    loader = DataLoader(dataset, batch_size=2, shuffle=True, generator=generator)
    target = capture_dataloader_state(loader)
    list(iter(loader.sampler))
    before = capture_dataloader_state(loader)
    malformed = deepcopy(target)
    malformed["sampler"]["generator_state"] = torch.zeros(1, dtype=torch.uint8)

    with pytest.raises(ValueError, match="Sampler generator state"):
        restore_dataloader_state(loader, malformed)

    assert_nested_equal(capture_dataloader_state(loader), before)


def test_training_dataloader_owns_a_seeded_generator(monkeypatch):
    dataset = TensorDataset(torch.arange(8))
    monkeypatch.setattr(data_pipeline, "build_datasets", lambda *_args, **_kwargs: (dataset, dataset))

    first, _ = data_pipeline.build_dataloaders("mnist", batch_size=2, num_workers=0, seed=2026)
    second, _ = data_pipeline.build_dataloaders("mnist", batch_size=2, num_workers=0, seed=2026)

    assert first.generator is not None
    assert first.sampler.generator is first.generator
    assert list(iter(first.sampler)) == list(iter(second.sampler))


class TinyResumeBNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(BinaryLinear(2, 2, bias=False))
        self.fc = nn.Linear(2, 2, bias=False)

    def forward(self, x):
        return self.fc(self.layer1(x))


def tiny_loaders(*, batch_size, seed, **_kwargs):
    inputs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]])
    targets = torch.tensor([0, 1, 0, 1])
    dataset = TensorDataset(inputs, targets)
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    test = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return train, test


def mathematical_history(history):
    ignored = {
        "epoch_duration_sec",
        "forward_total_sec",
        "backward_total_sec",
        "adam_step_total_sec",
        "ising_step_total_sec",
        "ising_step_avg_sec",
        "ising_step_time_ratio",
        "peak_memory_allocated_mb",
        "peak_memory_reserved_mb",
    }
    return [{key: value for key, value in row.items() if key not in ignored} for row in history]


def assert_nested_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            assert_nested_equal(actual_item, expected_item)
    else:
        assert actual == expected


def _replace_first_floating_tensor(state, replacement):
    key = next(key for key, value in state.items() if value.is_floating_point())
    state[key] = replacement(state[key])


def _corrupt_model_dtype(checkpoint):
    _replace_first_floating_tensor(checkpoint["model_state_dict"], lambda value: value.double())


def _corrupt_best_model_dtype(checkpoint):
    _replace_first_floating_tensor(checkpoint["best_model_state_dict"], lambda value: value.double())


def _corrupt_ema_dtype(checkpoint):
    _replace_first_floating_tensor(checkpoint["ema_state_dict"], lambda value: value.double())


def _corrupt_adam_moment_shape(checkpoint):
    parameter_state = next(iter(checkpoint["adam_state_dict"]["state"].values()))
    value = parameter_state["exp_avg"]
    parameter_state["exp_avg"] = torch.zeros(value.numel() + 1, dtype=value.dtype)


def _corrupt_scheduler_state(checkpoint):
    checkpoint["scheduler_state_dict"] = {}


def _corrupt_ising_accumulator(checkpoint):
    checkpoint["ising_state_dict"]["accumulators"]["layer1.0"] = torch.zeros(
        2, 3, dtype=torch.int8
    )


def _corrupt_loader_generator(checkpoint):
    checkpoint["dataloader_state"]["sampler"]["generator_state"] = torch.zeros(
        1, dtype=torch.uint8
    )


def _corrupt_numpy_rng(checkpoint):
    checkpoint["rng_state"]["numpy"]["state"] = ["not-an-integer"]


def test_interrupted_and_uninterrupted_ising_training_resume_exactly(monkeypatch, tmp_path):
    monkeypatch.setattr(
        training,
        "build_model",
        lambda _dataset, device, **_kwargs: TinyResumeBNN().to(device),
    )
    monkeypatch.setattr(training, "build_dataloaders", tiny_loaders)

    common = dict(
        mode="ising",
        dataset="mnist",
        model_variant="mnist_tiny_cnn",
        epochs=2,
        batch_size=2,
        seed=2026,
        ising_sweeps=2,
        ising_update_prob=0.5,
        ising_accumulator_bits=4,
        ising_accumulator_mu=0.25,
        ising_accumulator_deadzone=0.25,
        ising_loss_diagnostics=True,
        ising_loss_diagnostics_interval=1,
        ema_decay=0.9,
        compile_model=False,
    )
    full_config = TrainConfig(
        **common,
        history_path=str(tmp_path / "full_history.json"),
        checkpoint_path=str(tmp_path / "full_checkpoint.pt"),
        status_path=str(tmp_path / "full_status.json"),
    )
    interrupted_config = TrainConfig(
        **common,
        history_path=str(tmp_path / "resumed_history.json"),
        checkpoint_path=str(tmp_path / "resumed_checkpoint.pt"),
        status_path=str(tmp_path / "resumed_status.json"),
    )

    uninterrupted = training.run_training(full_config)

    def interrupt_after_first_epoch(completed_epoch, checkpoint_path):
        assert completed_epoch == 1
        durable_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        assert durable_checkpoint["next_epoch"] == 1
        assert len(json.loads(Path(interrupted_config.history_path).read_text(encoding="utf-8"))) == 1
        status = json.loads(Path(interrupted_config.status_path).read_text(encoding="utf-8"))
        assert status["current_epoch"] == 1
        raise RuntimeError("simulated interruption")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        training.run_training(
            interrupted_config,
            epoch_checkpoint_callback=interrupt_after_first_epoch,
        )

    resume_config = replace(
        interrupted_config,
        resume_from=interrupted_config.checkpoint_path,
    )
    real_torch_load = torch.load

    def require_safe_load(*args, **kwargs):
        assert kwargs.get("weights_only") is True
        return real_torch_load(*args, **kwargs)

    monkeypatch.setattr(training.torch, "load", require_safe_load)
    resumed = training.run_training(resume_config)
    full_checkpoint = torch.load(full_config.checkpoint_path, map_location="cpu", weights_only=True)
    resumed_checkpoint = torch.load(resume_config.checkpoint_path, map_location="cpu", weights_only=True)

    assert mathematical_history(resumed["history"]) == mathematical_history(uninterrupted["history"])
    assert_nested_equal(resumed_checkpoint["model_state_dict"], full_checkpoint["model_state_dict"])
    assert_nested_equal(resumed_checkpoint["best_model_state_dict"], full_checkpoint["best_model_state_dict"])
    assert resumed_checkpoint["best_test_acc"] == full_checkpoint["best_test_acc"]
    assert_nested_equal(resumed_checkpoint["adam_state_dict"], full_checkpoint["adam_state_dict"])
    assert_nested_equal(resumed_checkpoint["ising_state_dict"], full_checkpoint["ising_state_dict"])
    assert_nested_equal(resumed_checkpoint["scheduler_state_dict"], full_checkpoint["scheduler_state_dict"])
    assert_nested_equal(resumed_checkpoint["ema_state_dict"], full_checkpoint["ema_state_dict"])
    assert resumed_checkpoint["ema_update_step"] == full_checkpoint["ema_update_step"]
    assert_nested_equal(resumed_checkpoint["rng_state"], full_checkpoint["rng_state"])
    assert_nested_equal(resumed_checkpoint["dataloader_state"], full_checkpoint["dataloader_state"])
    assert resumed_checkpoint["next_epoch"] == full_checkpoint["next_epoch"] == 2
    assert (
        resumed_checkpoint["loss_diagnostic_step_index"]
        == full_checkpoint["loss_diagnostic_step_index"]
        == 4
    )


def test_resume_rejects_invalid_schema_fingerprint_and_missing_state(monkeypatch, tmp_path):
    monkeypatch.setattr(
        training,
        "build_model",
        lambda _dataset, device, **_kwargs: TinyResumeBNN().to(device),
    )
    monkeypatch.setattr(training, "build_dataloaders", tiny_loaders)
    config = TrainConfig(
        mode="ising",
        dataset="mnist",
        model_variant="mnist_tiny_cnn",
        epochs=1,
        batch_size=2,
        seed=2026,
        ising_sweeps=2,
        ising_update_prob=0.5,
        ising_accumulator_bits=4,
        checkpoint_path=str(tmp_path / "valid.pt"),
        history_path=str(tmp_path / "history.json"),
    )
    training.run_training(config)
    checkpoint = torch.load(config.checkpoint_path, map_location="cpu", weights_only=True)

    invalid_schema = deepcopy(checkpoint)
    invalid_schema["schema_version"] = 1
    invalid_schema_path = tmp_path / "invalid_schema.pt"
    atomic_torch_save(invalid_schema_path, invalid_schema)
    with pytest.raises(ValueError, match="schema_version"):
        training.run_training(replace(config, resume_from=str(invalid_schema_path)))

    missing_adam = deepcopy(checkpoint)
    del missing_adam["adam_state_dict"]
    missing_adam_path = tmp_path / "missing_adam.pt"
    atomic_torch_save(missing_adam_path, missing_adam)
    with pytest.raises(ValueError, match="missing checkpoint state"):
        training.run_training(replace(config, resume_from=str(missing_adam_path)))

    with pytest.raises(ValueError, match="trajectory fingerprint"):
        training.run_training(
            replace(
                config,
                ising_accumulator_mu=0.5,
                resume_from=config.checkpoint_path,
            )
        )

    invalid_accumulator = deepcopy(checkpoint)
    invalid_accumulator["ising_state_dict"]["accumulators"]["layer1.0"] = torch.zeros(
        2, 3, dtype=torch.int8
    )
    invalid_accumulator_path = tmp_path / "invalid_accumulator.pt"
    atomic_torch_save(invalid_accumulator_path, invalid_accumulator)
    with pytest.raises(ValueError, match="accumulator shape"):
        training.run_training(replace(config, resume_from=str(invalid_accumulator_path)))


@pytest.mark.parametrize(
    ("case_name", "corrupt", "message"),
    [
        ("model_dtype", _corrupt_model_dtype, "model state_dict dtype"),
        ("best_model_dtype", _corrupt_best_model_dtype, "best model state_dict dtype"),
        ("ema_dtype", _corrupt_ema_dtype, "EMA state_dict dtype"),
        ("adam_shape", _corrupt_adam_moment_shape, "AdamW.*exp_avg shape"),
        ("empty_scheduler", _corrupt_scheduler_state, "scheduler state"),
        ("ising_shape", _corrupt_ising_accumulator, "accumulator shape"),
        ("loader_generator", _corrupt_loader_generator, "Sampler generator state"),
        ("numpy_rng", _corrupt_numpy_rng, "NumPy RNG state"),
    ],
)
def test_resume_validates_every_component_before_model_or_status_mutation(
    monkeypatch,
    tmp_path,
    case_name,
    corrupt,
    message,
):
    monkeypatch.setattr(
        training,
        "build_model",
        lambda _dataset, device, **_kwargs: TinyResumeBNN().to(device),
    )
    monkeypatch.setattr(training, "build_dataloaders", tiny_loaders)
    config = TrainConfig(
        mode="ising",
        dataset="mnist",
        model_variant="mnist_tiny_cnn",
        epochs=1,
        batch_size=2,
        seed=2026,
        ising_sweeps=2,
        ising_update_prob=0.5,
        ising_accumulator_bits=4,
        ema_decay=0.9,
        checkpoint_path=str(tmp_path / f"{case_name}.pt"),
        history_path=str(tmp_path / f"{case_name}_history.json"),
        status_path=str(tmp_path / f"{case_name}_status.json"),
    )
    training.run_training(config)
    checkpoint = torch.load(config.checkpoint_path, map_location="cpu", weights_only=True)
    corrupt(checkpoint)
    atomic_torch_save(config.checkpoint_path, checkpoint)
    sentinel_status = {"sentinel": case_name}
    atomic_write_json(config.status_path, sentinel_status)
    built_models = []
    initial_states = []

    def capture_build(_dataset, device, **_kwargs):
        model = TinyResumeBNN().to(device)
        built_models.append(model)
        initial_states.append(deepcopy(model.state_dict()))
        return model

    monkeypatch.setattr(training, "build_model", capture_build)

    with pytest.raises(ValueError, match=message):
        training.run_training(replace(config, resume_from=config.checkpoint_path))

    assert torch.equal(
        built_models[-1].state_dict()["fc.weight"],
        initial_states[-1]["fc.weight"],
    )
    assert json.loads(Path(config.status_path).read_text(encoding="utf-8")) == sentinel_status


def test_resume_rejects_model_architecture_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(
        training,
        "build_model",
        lambda _dataset, device, **_kwargs: TinyResumeBNN().to(device),
    )
    monkeypatch.setattr(training, "build_dataloaders", tiny_loaders)
    config = TrainConfig(
        mode="classic",
        dataset="mnist",
        model_variant="mnist_tiny_cnn",
        epochs=1,
        batch_size=2,
        seed=2026,
        checkpoint_path=str(tmp_path / "valid.pt"),
        history_path=str(tmp_path / "history.json"),
    )
    training.run_training(config)
    monkeypatch.setattr(
        training,
        "build_model",
        lambda _dataset, device, **_kwargs: nn.Linear(2, 2, bias=False).to(device),
    )

    with pytest.raises(RuntimeError, match="state_dict"):
        training.run_training(replace(config, resume_from=config.checkpoint_path))


def test_relocated_resume_materializes_best_alias_when_no_new_best(monkeypatch, tmp_path):
    monkeypatch.setattr(
        training,
        "build_model",
        lambda _dataset, device, **_kwargs: TinyResumeBNN().to(device),
    )
    monkeypatch.setattr(training, "build_dataloaders", tiny_loaders)
    monkeypatch.setattr(training, "evaluate_model", lambda *_args, **_kwargs: 50.0)
    source = TrainConfig(
        mode="classic",
        dataset="mnist",
        model_variant="mnist_tiny_cnn",
        epochs=2,
        batch_size=2,
        seed=2026,
        checkpoint_path=str(tmp_path / "source.pt"),
        history_path=str(tmp_path / "source_history.json"),
        status_path=str(tmp_path / "source_status.json"),
    )

    with pytest.raises(RuntimeError, match="simulated interruption"):
        training.run_training(
            source,
            epoch_checkpoint_callback=lambda *_args: (_ for _ in ()).throw(
                RuntimeError("simulated interruption")
            ),
        )

    relocated = replace(
        source,
        checkpoint_path=str(tmp_path / "relocated.pt"),
        history_path=str(tmp_path / "relocated_history.json"),
        status_path=str(tmp_path / "relocated_status.json"),
        resume_from=source.checkpoint_path,
    )
    result = training.run_training(relocated)

    for key in ("checkpoint_path", "latest_checkpoint_path", "best_checkpoint_path", "history_path"):
        assert Path(result[key]).exists(), key
    current = torch.load(result["checkpoint_path"], map_location="cpu", weights_only=True)
    best = torch.load(result["best_checkpoint_path"], map_location="cpu", weights_only=True)
    assert current["next_epoch"] == 2
    assert best["artifact_type"] == "evaluation_only"
    assert best["schema_version"] == 1
    assert_nested_equal(best["model_state_dict"], current["best_model_state_dict"])
    assert len(json.loads(Path(result["history_path"]).read_text(encoding="utf-8"))) == 2
    status = json.loads(Path(relocated.status_path).read_text(encoding="utf-8"))
    assert status["stage"] == "completed"


def test_already_complete_relocated_resume_materializes_every_output(monkeypatch, tmp_path):
    monkeypatch.setattr(
        training,
        "build_model",
        lambda _dataset, device, **_kwargs: TinyResumeBNN().to(device),
    )
    monkeypatch.setattr(training, "build_dataloaders", tiny_loaders)
    source = TrainConfig(
        mode="classic",
        dataset="mnist",
        model_variant="mnist_tiny_cnn",
        epochs=1,
        batch_size=2,
        seed=2026,
        checkpoint_path=str(tmp_path / "complete_source.pt"),
        history_path=str(tmp_path / "complete_source_history.json"),
        status_path=str(tmp_path / "complete_source_status.json"),
    )
    training.run_training(source)
    relocated = replace(
        source,
        checkpoint_path=str(tmp_path / "complete_relocated.pt"),
        history_path=str(tmp_path / "complete_relocated_history.json"),
        status_path=str(tmp_path / "complete_relocated_status.json"),
        resume_from=source.checkpoint_path,
    )

    result = training.run_training(relocated)

    for key in ("checkpoint_path", "latest_checkpoint_path", "best_checkpoint_path", "history_path"):
        assert Path(result[key]).exists(), key
    current = torch.load(result["checkpoint_path"], map_location="cpu", weights_only=True)
    latest = torch.load(result["latest_checkpoint_path"], map_location="cpu", weights_only=True)
    best = torch.load(result["best_checkpoint_path"], map_location="cpu", weights_only=True)
    assert current["next_epoch"] == latest["next_epoch"] == 1
    assert best["artifact_type"] == "evaluation_only"
    assert best["schema_version"] == 1
    assert_nested_equal(best["model_state_dict"], current["best_model_state_dict"])
    assert json.loads(Path(relocated.status_path).read_text(encoding="utf-8"))["stage"] == "completed"


def test_best_alias_is_evaluation_only_and_current_latest_remain_coherent(monkeypatch, tmp_path):
    monkeypatch.setattr(
        training,
        "build_model",
        lambda _dataset, device, **_kwargs: TinyResumeBNN().to(device),
    )
    monkeypatch.setattr(training, "build_dataloaders", tiny_loaders)
    monkeypatch.setattr(
        training,
        "build_test_loader",
        lambda **kwargs: tiny_loaders(
            batch_size=kwargs["batch_size"],
            seed=2026,
        )[1],
    )
    config = TrainConfig(
        mode="classic",
        dataset="mnist",
        model_variant="mnist_tiny_cnn",
        epochs=1,
        batch_size=2,
        seed=2026,
        checkpoint_path=str(tmp_path / "coherent.pt"),
        history_path=str(tmp_path / "coherent_history.json"),
        status_path=str(tmp_path / "coherent_status.json"),
    )
    result = training.run_training(config)
    current = torch.load(result["checkpoint_path"], map_location="cpu", weights_only=True)
    latest = torch.load(result["latest_checkpoint_path"], map_location="cpu", weights_only=True)
    best = torch.load(result["best_checkpoint_path"], map_location="cpu", weights_only=True)

    assert_nested_equal(latest, current)
    assert current["schema_version"] == 2
    assert "artifact_type" not in current
    assert set(best) == {
        "artifact_type",
        "schema_version",
        "model_state_dict",
        "dataset",
        "mode",
        "config",
        "best_test_acc",
    }
    assert best["artifact_type"] == "evaluation_only"
    assert best["schema_version"] == 1
    assert_nested_equal(best["model_state_dict"], current["best_model_state_dict"])
    evaluation = training.run_evaluation(
        EvaluationConfig(
            checkpoint_path=result["best_checkpoint_path"],
            batch_size=2,
            num_workers=0,
        )
    )
    assert evaluation["accuracy"] == pytest.approx(current["best_test_acc"])


def test_best_evaluation_artifact_is_rejected_for_resume_before_outputs_mutate(monkeypatch, tmp_path):
    monkeypatch.setattr(
        training,
        "build_model",
        lambda _dataset, device, **_kwargs: TinyResumeBNN().to(device),
    )
    monkeypatch.setattr(training, "build_dataloaders", tiny_loaders)
    source = TrainConfig(
        mode="classic",
        dataset="mnist",
        model_variant="mnist_tiny_cnn",
        epochs=1,
        batch_size=2,
        seed=2026,
        checkpoint_path=str(tmp_path / "source.pt"),
        history_path=str(tmp_path / "source_history.json"),
    )
    result = training.run_training(source)
    status_path = tmp_path / "resume_status.json"
    sentinel = {"sentinel": "evaluation-only"}
    atomic_write_json(status_path, sentinel)
    resume = replace(
        source,
        checkpoint_path=str(tmp_path / "resume.pt"),
        history_path=str(tmp_path / "resume_history.json"),
        status_path=str(status_path),
        resume_from=result["best_checkpoint_path"],
    )

    def fail_if_model_is_built(*_args, **_kwargs):
        raise AssertionError("evaluation-only resume should be rejected before model construction")

    monkeypatch.setattr(training, "build_model", fail_if_model_is_built)

    with pytest.raises(ValueError, match="evaluation-only.*not resumable"):
        training.run_training(resume)

    assert not Path(resume.checkpoint_path).exists()
    assert not Path(resume.history_path).exists()
    assert json.loads(status_path.read_text(encoding="utf-8")) == sentinel


def test_zero_max_train_batches_is_rejected_before_outputs_mutate(monkeypatch, tmp_path):
    monkeypatch.setattr(
        training,
        "build_model",
        lambda _dataset, device, **_kwargs: TinyResumeBNN().to(device),
    )
    monkeypatch.setattr(training, "build_dataloaders", tiny_loaders)
    status_path = tmp_path / "zero_max_status.json"
    sentinel = {"sentinel": "zero-max"}
    atomic_write_json(status_path, sentinel)
    config = TrainConfig(
        mode="classic",
        dataset="mnist",
        model_variant="mnist_tiny_cnn",
        epochs=1,
        batch_size=2,
        seed=2026,
        max_train_batches_per_epoch=0,
        checkpoint_path=str(tmp_path / "zero_max.pt"),
        history_path=str(tmp_path / "zero_max_history.json"),
        status_path=str(status_path),
    )

    with pytest.raises(ValueError, match="zero training batches"):
        training.run_training(config)

    assert not Path(config.checkpoint_path).exists()
    assert not Path(config.history_path).exists()
    assert json.loads(status_path.read_text(encoding="utf-8")) == sentinel


@pytest.mark.parametrize("interval", [True, 0, -1, 1.5, "2"])
def test_invalid_loss_diagnostic_interval_is_rejected_before_outputs_mutate(
    monkeypatch,
    tmp_path,
    interval,
):
    monkeypatch.setattr(
        training,
        "build_dataloaders",
        lambda **_kwargs: pytest.fail("invalid interval reached data setup"),
    )
    monkeypatch.setattr(
        training,
        "build_model",
        lambda *_args, **_kwargs: pytest.fail("invalid interval reached model setup"),
    )
    status_path = tmp_path / "invalid_interval_status.json"
    sentinel = {"sentinel": "invalid-loss-interval"}
    atomic_write_json(status_path, sentinel)
    config = TrainConfig(
        mode="ising",
        dataset="mnist",
        model_variant="mnist_tiny_cnn",
        epochs=1,
        ising_loss_diagnostics=True,
        ising_loss_diagnostics_interval=interval,
        checkpoint_path=str(tmp_path / "invalid_interval.pt"),
        history_path=str(tmp_path / "invalid_interval_history.json"),
        status_path=str(status_path),
    )

    with pytest.raises(
        ValueError,
        match="ising_loss_diagnostics_interval must be a positive integer",
    ):
        training.run_training(config)

    assert not Path(config.checkpoint_path).exists()
    assert not Path(config.history_path).exists()
    assert json.loads(status_path.read_text(encoding="utf-8")) == sentinel


def test_zero_length_drop_last_loader_is_rejected_before_outputs_mutate(monkeypatch, tmp_path):
    inputs = torch.tensor([[1.0, 0.0]])
    targets = torch.tensor([0])
    dataset = TensorDataset(inputs, targets)

    def zero_length_loaders(*, batch_size, **_kwargs):
        train = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True)
        test = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        assert len(train) == 0
        return train, test

    monkeypatch.setattr(
        training,
        "build_model",
        lambda _dataset, device, **_kwargs: TinyResumeBNN().to(device),
    )
    monkeypatch.setattr(training, "build_dataloaders", zero_length_loaders)
    status_path = tmp_path / "zero_loader_status.json"
    sentinel = {"sentinel": "zero-loader"}
    atomic_write_json(status_path, sentinel)
    config = TrainConfig(
        mode="classic",
        dataset="mnist",
        model_variant="mnist_tiny_cnn",
        epochs=1,
        batch_size=2,
        seed=2026,
        checkpoint_path=str(tmp_path / "zero_loader.pt"),
        history_path=str(tmp_path / "zero_loader_history.json"),
        status_path=str(status_path),
    )

    with pytest.raises(ValueError, match="zero training batches"):
        training.run_training(config)

    assert not Path(config.checkpoint_path).exists()
    assert not Path(config.history_path).exists()
    assert json.loads(status_path.read_text(encoding="utf-8")) == sentinel

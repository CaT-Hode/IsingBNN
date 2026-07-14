import json
import math
import random

import numpy as np
import pytest
import torch
import torch.nn as nn

from models.bnn import BinaryLinear
from solver.hybrid_optimizer import BinaryLayerUpdate, BinaryUpdateSnapshot
from training_diagnostics import LossDeltaTracker, apply_snapshot, isolated_loss
from training_state import capture_rng_state, restore_rng_state


class _RandomConsumingCrossEntropy(nn.CrossEntropyLoss):
    def forward(self, input, target):
        random.random()
        np.random.random()
        torch.rand(1)
        return super().forward(input, target)


def _next_random_values():
    return random.random(), np.random.random(), torch.rand(4)


def test_isolated_loss_preserves_training_flags_bn_buffers_and_global_rng():
    model = nn.Sequential(
        nn.Linear(4, 4),
        nn.BatchNorm1d(4),
        nn.Dropout(0.5),
        nn.Linear(4, 2),
    )
    model.train()
    model[1].eval()
    data = torch.randn(4, 4)
    target = torch.tensor([0, 1, 0, 1])
    flags = [module.training for module in model.modules()]
    bn_buffers = {
        name: buffer.detach().clone()
        for name, buffer in model[1].named_buffers()
    }
    rng_state = capture_rng_state()

    value = isolated_loss(model, _RandomConsumingCrossEntropy(), data, target)

    assert math.isfinite(value)
    assert [module.training for module in model.modules()] == flags
    assert all(
        torch.equal(dict(model[1].named_buffers())[name], expected)
        for name, expected in bn_buffers.items()
    )
    actual_random_values = _next_random_values()
    restore_rng_state(rng_state)
    expected_random_values = _next_random_values()
    assert actual_random_values[:2] == expected_random_values[:2]
    assert torch.equal(actual_random_values[2], expected_random_values[2])


def test_isolated_loss_clears_binary_eval_cache_before_restoring_train_mode():
    layer = BinaryLinear(2, 2, bias=False)
    model = nn.Sequential(layer)
    model.train()

    value = isolated_loss(
        model,
        nn.CrossEntropyLoss(),
        torch.eye(2),
        torch.tensor([0, 1]),
    )

    assert math.isfinite(value)
    assert model.training is True
    assert layer.training is True
    assert layer._fixed_weight is None


class _EvalCacheModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = BinaryLinear(2, 2, bias=False)
        self.raise_in_forward = False
        with torch.no_grad():
            self.layer.weight.copy_(
                torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
            )

    def forward(self, data):
        output = self.layer(data)
        if self.raise_in_forward:
            torch.rand(1)
            raise RuntimeError("model failure")
        return output


class _RaisingCriterion(nn.Module):
    def forward(self, output, target):
        torch.rand(1)
        raise RuntimeError("criterion failure")


def _assert_random_state_matches(rng_state):
    actual_random_values = _next_random_values()
    restore_rng_state(rng_state)
    expected_random_values = _next_random_values()
    assert actual_random_values[:2] == expected_random_values[:2]
    assert torch.equal(actual_random_values[2], expected_random_values[2])


def test_isolated_loss_restores_preexisting_binary_eval_cache_after_success():
    model = _EvalCacheModel()
    model.eval()
    cached_weight = model.layer._fixed_weight
    cached_value = cached_weight.clone()

    value = isolated_loss(
        model,
        nn.CrossEntropyLoss(),
        torch.eye(2),
        torch.tensor([0, 1]),
    )

    assert math.isfinite(value)
    assert model.training is False
    assert model.layer.training is False
    assert model.layer._fixed_weight is cached_weight
    assert torch.equal(model.layer._fixed_weight, cached_value)


@pytest.mark.parametrize("failure_source", ["model", "criterion"])
def test_isolated_loss_restores_eval_cache_flags_and_rng_after_exception(
    failure_source,
):
    model = _EvalCacheModel()
    model.eval()
    cached_weight = model.layer._fixed_weight
    cached_value = cached_weight.clone()
    model.raise_in_forward = failure_source == "model"
    criterion = (
        _RaisingCriterion()
        if failure_source == "criterion"
        else nn.CrossEntropyLoss()
    )
    rng_state = capture_rng_state()

    with pytest.raises(RuntimeError, match=f"{failure_source} failure"):
        isolated_loss(model, criterion, torch.eye(2), torch.tensor([0, 1]))

    assert model.training is False
    assert model.layer.training is False
    assert model.layer._fixed_weight is cached_weight
    assert torch.equal(model.layer._fixed_weight, cached_value)
    _assert_random_state_matches(rng_state)


class TinyBinaryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(BinaryLinear(2, 2, bias=False))
        with torch.no_grad():
            self.layer1[0].scale.fill_(1.0)
        self.layer1[0].set_direct(True)

    def forward(self, x):
        return self.layer1(x)


def test_snapshot_applies_old_and_new_weights_without_replacing_parameter():
    model = TinyBinaryModel()
    old_weight = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    new_weight = -old_weight
    snapshot = BinaryUpdateSnapshot(
        stage="layer1",
        layers=(BinaryLayerUpdate("layer1.0", old_weight, new_weight),),
    )
    parameter = model.layer1[0].weight

    apply_snapshot(model, snapshot, use_old=True)
    assert model.layer1[0].weight is parameter
    assert torch.equal(parameter, old_weight)

    apply_snapshot(model, snapshot, use_old=False)
    assert model.layer1[0].weight is parameter
    assert torch.equal(parameter, new_weight)


def test_snapshot_invalidates_eval_cache_so_forwards_observe_old_and_new_weights():
    layer = BinaryLinear(2, 2, bias=False)
    model = nn.Sequential(layer)
    old_weight = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    new_weight = -old_weight
    with torch.no_grad():
        layer.weight.copy_(new_weight)
    model.eval()
    data = torch.eye(2)
    initial_new_output = model(data).clone()
    assert layer._fixed_weight is not None
    snapshot = BinaryUpdateSnapshot(
        stage="0",
        layers=(BinaryLayerUpdate("0", old_weight, new_weight),),
    )

    apply_snapshot(model, snapshot, use_old=True)
    old_output = model(data).clone()
    apply_snapshot(model, snapshot, use_old=False)
    final_new_output = model(data).clone()

    assert model.training is False
    assert layer.training is False
    assert torch.equal(old_output, data @ old_weight.t())
    assert torch.equal(initial_new_output, data @ new_weight.t())
    assert torch.equal(final_new_output, initial_new_output)
    assert not torch.equal(old_output, final_new_output)


def test_next_batch_delta_is_post_minus_pre_and_restores_new_weights():
    model = TinyBinaryModel()
    old_weight = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    new_weight = -old_weight
    model.layer1[0].weight.data.copy_(new_weight)
    criterion = nn.CrossEntropyLoss()
    data = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    target = torch.tensor([0, 1])
    snapshot = BinaryUpdateSnapshot(
        stage="layer1",
        layers=(BinaryLayerUpdate("layer1.0", old_weight, new_weight),),
    )
    apply_snapshot(model, snapshot, use_old=False)
    new_loss = isolated_loss(model, criterion, data, target)
    apply_snapshot(model, snapshot, use_old=True)
    old_loss = isolated_loss(model, criterion, data, target)
    apply_snapshot(model, snapshot, use_old=False)

    tracker = LossDeltaTracker()
    tracker.add_next(new_loss - old_loss)

    assert tracker.summary()["next_batch_loss_delta"] == pytest.approx(
        new_loss - old_loss
    )
    assert tracker.summary()["next_batch_count"] == 1
    assert torch.equal(model.layer1[0].weight, new_weight)


def test_loss_delta_tracker_averages_current_and_next_and_is_json_safe():
    tracker = LossDeltaTracker()
    assert tracker.summary() == {
        "current_batch_loss_delta": None,
        "current_batch_count": 0,
        "next_batch_loss_delta": None,
        "next_batch_count": 0,
    }
    json.dumps(tracker.summary(), allow_nan=False)

    tracker.add_current(-0.2)
    tracker.add_current(0.1)
    tracker.add_next(-0.4)
    summary = tracker.summary()

    assert summary["current_batch_loss_delta"] == pytest.approx(-0.05)
    assert summary["current_batch_count"] == 2
    assert summary["next_batch_loss_delta"] == pytest.approx(-0.4)
    assert summary["next_batch_count"] == 1
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize(
    ("add_method", "sum_name", "count_name"),
    [
        ("add_current", "current_sum", "current_count"),
        ("add_next", "next_sum", "next_count"),
    ],
)
def test_loss_delta_tracker_rejects_finite_overflow_without_partial_mutation(
    add_method,
    sum_name,
    count_name,
):
    tracker = LossDeltaTracker()
    add = getattr(tracker, add_method)
    add(1e308)

    with pytest.raises(ValueError, match="running loss delta sum must be finite"):
        add(1e308)

    assert getattr(tracker, sum_name) == 1e308
    assert getattr(tracker, count_name) == 1
    json.dumps(tracker.summary(), allow_nan=False)

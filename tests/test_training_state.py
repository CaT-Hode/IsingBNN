import pytest
import torch
import torch.nn as nn

from models.bnn import BinaryConv2d, BinaryLinear
from solver.hybrid_optimizer import DynamicTargetQUBOOptimizer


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

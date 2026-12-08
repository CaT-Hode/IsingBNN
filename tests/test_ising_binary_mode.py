from unittest.mock import patch

import torch
import torch.nn.functional as F
import pytest

from main import build_model, build_optimizers
from models.bnn import (
    BinaryConv2d,
    BinaryLinear,
    iter_binary_scale_parameters,
    iter_binary_weight_parameters,
)
from solver import quantization
from solver.hybrid_optimizer import (
    BinaryUpdateSnapshot,
    DynamicTargetQUBOOptimizer,
)


def _build_optimizers(model, mode="ising"):
    return build_optimizers(
        model=model,
        mode=mode,
        lr=0.001,
        ising_sweeps=2,
        ising_beta_init=0.1,
        ising_beta_final=1.0,
        ising_beta_sweep_schedule="cosine",
        ising_update_prob=0.5,
        ising_eta=0.1,
        ising_gamma=0.01,
        weight_decay=1e-4,
    )


def test_augmented_quantization_contract_api_exists():
    assert hasattr(quantization, "AugmentedQuantization")
    assert hasattr(quantization, "augment_couplings")
    assert hasattr(quantization, "quantize_augmented_couplings")


@pytest.mark.parametrize(
    "method",
    [
        "none",
        "fp8_e4m3",
        "fp8_e5m2",
        "int_sym_augmented",
        "int_affine_augmented",
        "int_sym_stochastic_augmented",
        "log2_sym_augmented",
    ],
)
def test_augmented_quantization_contract_quantizes_complete_matrix(method):
    J = torch.tensor([[9.0, 1.25], [1.25, -7.0]])
    H = torch.tensor([[2.0, -3.0], [-4.0, 5.0]])

    J_aug = quantization.augment_couplings(J, H)
    result = quantization.quantize_augmented_couplings(J_aug, method=method, bits=8)

    assert J_aug.shape == (2, 3, 3)
    assert torch.count_nonzero(torch.diagonal(J_aug, dim1=-2, dim2=-1)) == 0
    assert torch.equal(J_aug[:, :2, 2], 0.5 * H)
    assert torch.equal(J_aug[:, 2, :2], 0.5 * H)
    assert result.value.shape == J_aug.shape
    assert result.stats["source"] == "augmented_fixed_spin"
    assert result.stats["total_elements"] == J_aug.numel()


@pytest.mark.parametrize("method", ["int_sym_augmented", "int_affine_augmented"])
def test_augmented_quantization_contract_integer_code_reconstructs_value(method):
    J = torch.tensor([[0.0, 1.25], [1.25, 0.0]])
    H = torch.tensor([[2.0, -3.0], [-4.0, 5.0]])
    J_aug = quantization.augment_couplings(J, H)

    result = quantization.quantize_augmented_couplings(J_aug, method=method, bits=8)

    assert result.code is not None
    assert result.scale is not None
    assert torch.allclose(result.code * result.scale, result.value)


def test_augmented_solver_contract_returns_device_local_tensor():
    from solver.cuda_ising import PBitCUDAIsingMachine

    J = torch.tensor([[0.0, -1.0], [-1.0, 0.0]])
    H = torch.tensor([[0.25, -0.5], [-0.75, 0.5]])
    J_aug = quantization.augment_couplings(J, H)
    init_states = torch.ones(2, 2)
    solver = PBitCUDAIsingMachine(
        num_sweeps=2,
        beta_init=0.1,
        beta_final=1.0,
        update_prob=1.0,
        device=torch.device("cpu"),
    )

    result = solver.solve_batch(J_aug, init_states=init_states)

    assert isinstance(result, torch.Tensor)
    assert result.device == J_aug.device
    assert result.shape == init_states.shape
    assert torch.all(solver.last_fixed_spin_values == 1)


def test_ising_optimizer_excludes_binary_weights_from_adamw():
    model = build_model("mnist", torch.device("cpu"))
    binary_weights = list(iter_binary_weight_parameters(model))
    binary_scales = list(iter_binary_scale_parameters(model))

    adam_optimizer, ising_optimizer = _build_optimizers(model, mode="ising")

    assert ising_optimizer is not None
    adam_parameter_ids = {
        id(parameter)
        for group in adam_optimizer.param_groups
        for parameter in group["params"]
    }
    assert binary_weights
    for weight in binary_weights:
        assert id(weight) not in adam_parameter_ids
        assert weight.requires_grad is False
        assert torch.all((weight == -1.0) | (weight == 1.0))
    for scale in binary_scales:
        assert id(scale) in adam_parameter_ids


def test_classic_optimizer_trains_binary_weights_and_excludes_scales_from_adamw():
    model = build_model("mnist", torch.device("cpu"))
    binary_weights = list(iter_binary_weight_parameters(model))
    binary_scales = list(iter_binary_scale_parameters(model))

    adam_optimizer, ising_optimizer = _build_optimizers(model, mode="classic")

    assert ising_optimizer is None
    adam_parameter_ids = {
        id(parameter)
        for group in adam_optimizer.param_groups
        for parameter in group["params"]
    }
    assert binary_weights
    assert binary_scales
    assert all(id(parameter) in adam_parameter_ids for parameter in binary_weights)
    assert all(id(parameter) not in adam_parameter_ids for parameter in binary_scales)


def test_classic_binary_conv_uses_detached_dynamic_alpha_not_scale():
    layer = BinaryConv2d(1, 1, kernel_size=1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
        layer.scale.fill_(7.0)
    layer.train()

    x = torch.ones(1, 1, 1, 1, requires_grad=True)
    output = layer(x)
    output.sum().backward()

    assert torch.allclose(output, torch.zeros_like(output))
    assert layer.scale.grad is None


def test_direct_binary_conv_keeps_input_gradient_without_weight_gradient():
    layer = BinaryConv2d(1, 1, kernel_size=1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
        layer.scale.fill_(1.0)
    layer.set_direct(True)

    x = torch.ones(1, 1, 2, 2, requires_grad=True)
    output = layer(x)

    assert torch.allclose(output, torch.ones_like(output))
    output.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))
    assert layer.weight.grad is None


def test_actual_ising_direct_effective_weight_requires_grad_through_scale():
    layer = BinaryConv2d(1, 1, kernel_size=1, bias=False)
    layer.set_direct(True, scale_grad=True)

    weight = layer.fixed_weight()

    assert weight.requires_grad is True
    x = torch.ones(1, 1, 2, 2, requires_grad=True)
    layer(x).sum().backward()
    assert x.grad is not None
    assert layer.scale.grad is not None
    assert layer.weight.grad is None


def test_frozen_scale_control_removes_effective_weight_gradient_but_keeps_input_gradient():
    layer = BinaryConv2d(1, 1, kernel_size=1, bias=False)
    layer.set_direct(True, scale_grad=False)

    weight = layer.fixed_weight()

    assert weight.requires_grad is False
    x = torch.ones(1, 1, 2, 2, requires_grad=True)
    layer(x).sum().backward()
    assert x.grad is not None
    assert layer.scale.grad is None
    assert layer.weight.grad is None


def test_eval_materializes_binary_conv_weight_once():
    layer = BinaryConv2d(1, 1, kernel_size=1, bias=False)
    calls = 0
    original_bin_weight = layer.bin_weight

    def counted_bin_weight():
        nonlocal calls
        calls += 1
        return original_bin_weight()

    layer.bin_weight = counted_bin_weight
    layer.eval()

    x = torch.ones(1, 1, 2, 2)
    first = layer(x)
    second = layer(x)

    assert calls == 1
    assert torch.allclose(first, second)


def test_train_clears_eval_binary_conv_cache():
    layer = BinaryConv2d(1, 1, kernel_size=1, bias=False)
    layer.eval()
    cached = layer._fixed_weight

    layer.train()

    assert cached is not None
    assert layer._fixed_weight is None


class _AllNegativeSolver:
    def solve_batch(self, J_aug, init_states=None, force_scale=1.0, diagnostics=False):
        self.last_diagnostics = None
        return -torch.ones_like(init_states)


class _CaptureSolver:
    def __init__(self):
        self.calls = []
        self.last_diagnostics = None

    def solve_batch(self, J_aug, init_states=None, force_scale=1.0, diagnostics=False):
        trainable_n = J_aug.shape[-1] - 1
        self.calls.append({
            "J_aug": J_aug.detach().clone(),
            "J": J_aug[0, :trainable_n, :trainable_n].detach().clone(),
            "H": (2.0 * J_aug[:, :trainable_n, -1]).detach().clone(),
            "init_states": init_states.detach().clone(),
            "force_scale": force_scale,
            "diagnostics": diagnostics,
        })
        return init_states.detach().clone()


class _RecordingResultSolver:
    def __init__(self, result):
        self.result = result
        self.last_diagnostics = {"spin_flip_rate": 0.875}

    def solve_batch(self, J_aug, init_states=None, force_scale=1.0, diagnostics=False):
        return self.result.detach().clone()


def test_optimizer_records_accepted_solution_hamming_distance_once():
    init_states = torch.tensor([
        [1.0, -1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0, 1.0],
    ])
    accepted = torch.tensor([
        [-1.0, 1.0, 1.0, -1.0],
        [-1.0, -1.0, -1.0, 1.0],
    ])
    optimizer = DynamicTargetQUBOOptimizer(
        model=torch.nn.Sequential(),
        ising_solver=_RecordingResultSolver(accepted),
        diagnostics=True,
    )

    optimizer._solve_ising_tensor(
        torch.zeros(2, 5, 5),
        init_states,
        torch.device("cpu"),
        layer_name="linear",
        diagnostics=True,
    )

    diagnostics = optimizer.flush_diagnostics()["linear"]
    assert diagnostics["accepted_hamming_distance"] == 3.0 / 8.0
    assert diagnostics["num_records"] == 1


def test_optimizer_records_zero_accepted_solution_hamming_distance():
    init_states = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    optimizer = DynamicTargetQUBOOptimizer(
        model=torch.nn.Sequential(),
        ising_solver=_RecordingResultSolver(init_states),
        diagnostics=True,
    )

    optimizer._solve_ising_tensor(
        torch.zeros(1, 5, 5),
        init_states,
        torch.device("cpu"),
        layer_name="linear",
        diagnostics=True,
    )

    diagnostics = optimizer.flush_diagnostics()["linear"]
    assert diagnostics["accepted_hamming_distance"] == 0.0
    assert diagnostics["num_records"] == 1


def test_direct_binary_ising_step_writes_pure_spins():
    layer = BinaryLinear(2, 1, bias=False)
    layer.set_direct(True)
    model = torch.nn.Sequential(layer)
    optimizer = DynamicTargetQUBOOptimizer(
        model=model,
        ising_solver=_AllNegativeSolver(),
        eta=0.1,
        gamma=0.0,
    )
    optimizer.record = {
        "0": {
            "X": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            "Z": torch.tensor([[0.0], [0.0]]),
            "dZ": torch.tensor([[1.0], [-1.0]]),
        }
    }

    result = optimizer.step()

    assert result is None
    assert torch.all(layer.weight == -1.0)


def test_step_snapshot_contains_only_changed_layers_from_active_stage():
    class SnapshotModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = torch.nn.Sequential(
                BinaryLinear(2, 2, bias=False),
                BinaryLinear(2, 2, bias=False),
            )
            self.layer2 = torch.nn.Sequential(BinaryLinear(2, 2, bias=False))
            for module in self.modules():
                if isinstance(module, BinaryLinear):
                    module.set_direct(True)
            with torch.no_grad():
                self.layer1[0].weight.fill_(1.0)
                self.layer1[1].weight.fill_(-1.0)
                self.layer2[0].weight.fill_(1.0)

        def forward(self, x):
            return self.layer2(self.layer1(x))

    model = SnapshotModel()
    optimizer = DynamicTargetQUBOOptimizer(
        model=model,
        ising_solver=_AllNegativeSolver(),
        eta=0.1,
        gamma=0.0,
        stage_wise=True,
    )
    record = {
        "X": torch.eye(2),
        "dZ": torch.ones(2, 2),
    }
    optimizer.record = {
        "layer1.0": dict(record),
        "layer1.1": dict(record),
        "layer2.0": dict(record),
    }

    snapshot = optimizer.step(capture_weights=True)

    assert isinstance(snapshot, BinaryUpdateSnapshot)
    assert snapshot.stage == "layer1"
    assert [layer.name for layer in snapshot.layers] == ["layer1.0"]
    update = snapshot.layers[0]
    assert torch.all(update.old_weight == 1.0)
    assert torch.all(update.new_weight == -1.0)
    assert update.old_weight.data_ptr() != model.layer1[0].weight.data_ptr()
    assert update.new_weight.data_ptr() != model.layer1[0].weight.data_ptr()
    assert torch.all(model.layer1[0].weight == -1.0)
    assert torch.all(model.layer1[1].weight == -1.0)
    assert torch.all(model.layer2[0].weight == 1.0)
    assert optimizer.active_stage == "layer2"


def test_zero_change_step_returns_no_delayed_snapshot():
    layer = BinaryLinear(2, 2, bias=False)
    layer.set_direct(True)
    with torch.no_grad():
        layer.weight.fill_(-1.0)
    optimizer = DynamicTargetQUBOOptimizer(
        model=torch.nn.Sequential(layer),
        ising_solver=_AllNegativeSolver(),
        eta=0.1,
        gamma=0.0,
    )
    optimizer.record = {
        "0": {
            "X": torch.eye(2),
            "dZ": torch.ones(2, 2),
        }
    }

    snapshot = optimizer.step(capture_weights=True)

    assert snapshot is None
    assert torch.all(layer.weight == -1.0)


def test_direct_binary_target_uses_unscaled_output_and_scaled_gradient():
    layer = BinaryLinear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, 1.0], [-1.0, 1.0]]))
        layer.scale.copy_(torch.tensor([[2.0], [10.0]]))
    layer.set_direct(True)
    model = torch.nn.Sequential(layer)
    solver = _CaptureSolver()
    optimizer = DynamicTargetQUBOOptimizer(
        model=model,
        ising_solver=solver,
        eta=0.5,
        gamma=0.0,
        target_step_rms_max=None,
        force_scale_mode="none",
    )
    X = torch.eye(2)
    dZ = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    optimizer.record = {
        "0": {
            "X": X,
            "Z": torch.empty_like(dZ),
            "dZ": dZ,
        }
    }

    optimizer.step()

    W_bin = torch.tensor([[1.0, 1.0], [-1.0, 1.0]])
    Z_binary = X @ W_bin.t()
    grad_binary = dZ * torch.tensor([[2.0, 10.0]])
    channel_rms = torch.sqrt(torch.mean(grad_binary.square(), dim=0, keepdim=True) + 1e-8)
    Z_tilde = Z_binary - 0.5 * grad_binary / channel_rms
    expected_h = -2.0 * ((X.t() @ Z_tilde) / X.shape[0]).t()
    assert torch.allclose(solver.calls[0]["H"], expected_h)


def test_hamming_field_uses_gradient_residual_per_channel():
    optimizer = DynamicTargetQUBOOptimizer(
        torch.nn.Sequential(),
        _CaptureSolver(),
        gamma=0.5,
    )
    J = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
    w_old = torch.tensor([[1.0, -1.0], [-1.0, -1.0]])
    h_grad = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    H = -2.0 * (J @ w_old.t()).t() + h_grad

    actual, effective, _ = optimizer._apply_memory_fields("layer", J, H, w_old)

    expected = 0.5 * torch.sqrt(h_grad.square().mean(dim=1, keepdim=True))
    assert torch.allclose(effective, expected)
    assert torch.allclose(actual, H - expected * w_old)


def test_four_bit_accumulator_votes_cancel_saturate_and_respect_deadzone():
    opt = DynamicTargetQUBOOptimizer(
        torch.nn.Sequential(),
        _CaptureSolver(),
        accumulator_bits=4,
        accumulator_mu=0.25,
        accumulator_deadzone=0.25,
    )
    residual = torch.tensor([[4.0, 0.0, -4.0, 0.5]])

    for _ in range(10):
        state, vote, _ = opt._accumulate_votes("layer", residual)

    assert state.dtype == torch.int8
    assert state.tolist() == [[-7, 0, 7, 0]]
    assert vote.tolist() == [[-1, 0, 1, 0]]

    state, _, _ = opt._accumulate_votes("layer", -residual)
    assert state.tolist() == [[-6, 0, 6, 0]]


def test_accumulator_and_hamming_use_the_same_unregularized_residual():
    opt = DynamicTargetQUBOOptimizer(
        torch.nn.Sequential(),
        _CaptureSolver(),
        gamma=0.1,
        accumulator_bits=4,
        accumulator_mu=0.25,
        accumulator_deadzone=0.0,
    )
    J = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
    old = torch.tensor([[1.0, -1.0]])
    residual = torch.tensor([[3.0, -4.0]])
    H = residual - 2.0 * (J @ old.t()).t()

    actual, effective_gamma, metrics = opt._apply_memory_fields("layer", J, H, old)

    rms = torch.sqrt(residual.square().mean(dim=1, keepdim=True))
    expected_state = torch.tensor([[-1, 1]], dtype=torch.int8)
    expected_acc = -0.25 * rms * expected_state / 7.0
    expected = H - 0.1 * rms * old + expected_acc
    assert torch.allclose(actual, expected)
    assert torch.allclose(effective_gamma, 0.1 * rms)
    assert metrics["nonzero_vote_rate"] == pytest.approx(1.0)


def test_changed_bits_reset_and_unchanged_bits_persist():
    opt = DynamicTargetQUBOOptimizer(
        torch.nn.Sequential(),
        _CaptureSolver(),
        accumulator_bits=4,
    )
    opt._accumulators["layer"] = torch.tensor([[3, -2, 1]], dtype=torch.int8)

    rate = opt._reset_changed_accumulator(
        "layer",
        torch.tensor([[1.0, -1.0, 1.0]]),
        torch.tensor([[-1.0, -1.0, 1.0]]),
    )

    assert opt._accumulators["layer"].tolist() == [[0, -2, 1]]
    assert rate == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("keyword", "value", "message"),
    [
        ("accumulator_bits", 3, "accumulator_bits must be 0 or 4"),
        ("accumulator_mu", -0.1, "accumulator_mu must be finite and non-negative"),
        ("accumulator_mu", float("inf"), "accumulator_mu must be finite and non-negative"),
        ("accumulator_deadzone", -0.1, "accumulator_deadzone must be finite and in [0, 1)"),
        ("accumulator_deadzone", 1.0, "accumulator_deadzone must be finite and in [0, 1)"),
    ],
)
def test_accumulator_constructor_validation(keyword, value, message):
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace(")", r"\)")):
        DynamicTargetQUBOOptimizer(
            torch.nn.Sequential(),
            _CaptureSolver(),
            **{keyword: value},
        )


def test_disabled_accumulator_preserves_hamming_field_bit_for_bit():
    opt = DynamicTargetQUBOOptimizer(
        torch.nn.Sequential(),
        _CaptureSolver(),
        gamma=0.5,
        accumulator_bits=0,
    )
    J = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
    old = torch.tensor([[1.0, -1.0], [-1.0, -1.0]])
    residual = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    H = residual - 2.0 * (J @ old.t()).t()

    expected_gamma = 0.5 * torch.sqrt(residual.square().mean(dim=1, keepdim=True))
    expected_h = H - expected_gamma * old
    actual_h, actual_gamma, metrics = opt._apply_memory_fields("layer", J, H, old)

    assert torch.equal(actual_h, expected_h)
    assert torch.equal(actual_gamma, expected_gamma)
    assert metrics["nonzero_vote_rate"] == 0.0
    assert opt._accumulators == {}


def test_unsampled_disabled_memory_fields_do_not_scalarize_diagnostic_metrics():
    opt = DynamicTargetQUBOOptimizer(
        torch.nn.Sequential(),
        _CaptureSolver(),
        gamma=0.5,
        accumulator_bits=0,
        diagnostics=False,
    )
    J = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
    old = torch.tensor([[1.0, -1.0]])
    residual = torch.tensor([[3.0, 4.0]])
    H = residual - 2.0 * (J @ old.t()).t()
    expected_gamma = 0.5 * torch.sqrt(residual.square().mean(dim=1, keepdim=True))
    expected_h = H - expected_gamma * old

    with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected host sync")):
        actual_h, actual_gamma, metrics = opt._apply_memory_fields(
            "layer",
            J,
            H,
            old,
            collect_diagnostics=False,
        )

    assert torch.equal(actual_h, expected_h)
    assert torch.equal(actual_gamma, expected_gamma)
    assert metrics == {}
    assert opt._accumulators == {}


def test_unsampled_accumulator_reset_does_not_scalarize_reset_rate():
    opt = DynamicTargetQUBOOptimizer(
        torch.nn.Sequential(),
        _CaptureSolver(),
        accumulator_bits=4,
        diagnostics=False,
    )
    opt._accumulators["layer"] = torch.tensor([[3, -2, 1]], dtype=torch.int8)

    with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected host sync")):
        rate = opt._reset_changed_accumulator(
            "layer",
            torch.tensor([[1.0, -1.0, 1.0]]),
            torch.tensor([[-1.0, -1.0, 1.0]]),
            collect_diagnostics=False,
        )

    assert opt._accumulators["layer"].tolist() == [[0, -2, 1]]
    assert rate == 0.0


def test_zero_residual_has_zero_vote_and_field_and_preserves_accumulator():
    opt = DynamicTargetQUBOOptimizer(
        torch.nn.Sequential(),
        _CaptureSolver(),
        gamma=0.5,
        accumulator_bits=4,
        accumulator_mu=0.25,
        accumulator_deadzone=0.0,
    )
    J = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
    old = torch.tensor([[1.0, -1.0]])
    H = -2.0 * (J @ old.t()).t()
    initial_state = torch.tensor([[3, -2]], dtype=torch.int8)
    opt._accumulators["layer"] = initial_state.clone()

    state, vote, residual_rms = opt._accumulate_votes("layer", torch.zeros_like(H))
    actual_h, effective_gamma, metrics = opt._apply_memory_fields("layer", J, H, old)

    assert torch.equal(vote, torch.zeros_like(vote))
    assert torch.equal(state, initial_state)
    assert torch.equal(opt._accumulators["layer"], initial_state)
    assert torch.equal(residual_rms, torch.zeros_like(residual_rms))
    assert torch.equal(effective_gamma, torch.zeros_like(effective_gamma))
    assert torch.equal(actual_h, H)
    assert torch.isfinite(actual_h).all()
    assert metrics["nonzero_vote_rate"] == 0.0


@pytest.mark.parametrize("coupling_method", ["int_sym_augmented", "none"])
def test_hamming_trust_region_sends_complete_augmented_couplings_to_solver(coupling_method):
    layer = BinaryLinear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))
        layer.scale.fill_(1.0)
    layer.set_direct(True)
    X = torch.eye(2)
    dZ = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    model = torch.nn.Sequential(layer)
    solver = _CaptureSolver()
    optimizer = DynamicTargetQUBOOptimizer(
        model=model,
        ising_solver=solver,
        eta=0.5,
        gamma=0.25,
        target_step_rms_max=None,
        force_scale_mode="none",
        coupling_quant_method=coupling_method,
        coupling_quant_bits=8,
    )
    optimizer.record = {"0": {"X": X, "Z": torch.empty_like(dZ), "dZ": dZ}}

    W_old_bin = optimizer._sign_no_zero(layer.weight.detach())
    Z_tilde = optimizer._binary_target("0", layer, X, dZ, layer.weight.detach())
    J = optimizer._gram_matrix(X)
    H = optimizer._qubo_bias(X, Z_tilde)
    expected_h, effective_gamma, _ = optimizer._apply_memory_fields("0", J, H, W_old_bin)
    expected_aug = quantization.augment_couplings(J, expected_h)
    expected_solver_input = quantization.quantize_augmented_couplings(
        expected_aug,
        method=coupling_method,
        bits=8,
    ).value

    optimizer.step()

    assert torch.allclose(solver.calls[0]["J_aug"], expected_solver_input)
    quant_stats = optimizer.flush_quantization_stats()["0"]
    expected_element_ops = 0 if coupling_method == "none" else expected_aug.numel()
    assert quant_stats["quantized_element_ops"] == expected_element_ops
    summary = optimizer.state_summary()["effective_gamma"]["0"]
    assert summary == pytest.approx({
        "mean": effective_gamma.mean().item(),
        "min": effective_gamma.min().item(),
        "max": effective_gamma.max().item(),
    })


def test_accumulator_diagnostics_merge_into_one_solver_record():
    layer = BinaryLinear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, -1.0]]))
        layer.scale.fill_(1.0)
    layer.set_direct(True)
    optimizer = DynamicTargetQUBOOptimizer(
        torch.nn.Sequential(layer),
        _CaptureSolver(),
        gamma=0.1,
        accumulator_bits=4,
        accumulator_mu=0.25,
        accumulator_deadzone=0.0,
        diagnostics=True,
        force_scale_mode="none",
    )
    J = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
    H = torch.tensor([[1.0, -2.0]])

    optimizer._solve_direct_binary_couplings(
        J,
        H,
        layer.weight.detach(),
        layer,
        torch.device("cpu"),
        layer.weight.shape,
        sample_count=3,
        layer_name="0",
        diagnostics=True,
    )

    diagnostics = optimizer.flush_diagnostics()["0"]
    assert diagnostics["num_records"] == 1
    assert diagnostics["accumulator_mean_abs"] > 0.0
    assert diagnostics["accumulator_saturation_rate"] == 0.0
    assert diagnostics["accumulator_nonzero_vote_rate"] == 1.0
    assert diagnostics["accumulator_vote_sign_agreement"] == 1.0
    assert diagnostics["accumulator_reset_rate"] == 0.0


@pytest.mark.parametrize(
    ("method", "expected_bytes_per_element"),
    [("none", 4), ("int_sym_augmented", 1)],
)
def test_compute_proxy_records_complete_augmented_storage(method, expected_bytes_per_element):
    optimizer = DynamicTargetQUBOOptimizer(
        torch.nn.Sequential(),
        _CaptureSolver(),
        coupling_quant_method=method,
        coupling_quant_bits=8,
    )

    optimizer._record_compute_proxy("layer", M=5, D=2, K=3, sweeps=4)

    stats = optimizer.flush_compute_stats()["layer"]
    expected_elements = 3 * (2 + 1) ** 2
    assert stats["ising_j_aug_elements"] == expected_elements
    assert stats["ising_j_aug_logical_bytes"] == expected_elements * expected_bytes_per_element


def test_per_channel_ema_rms_linear_and_conv_recurrence():
    linear = BinaryLinear(2, 2, bias=False)
    optimizer = DynamicTargetQUBOOptimizer(
        model=torch.nn.Sequential(linear),
        ising_solver=_CaptureSolver(),
        eta=0.1,
        gamma=0.0,
        target_ema_decay=0.5,
    )
    linear_grad_1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    linear_grad_2 = torch.tensor([[2.0, 1.0], [2.0, 5.0]])

    linear_rms_1 = optimizer._update_target_rms("linear", linear, linear_grad_1)
    linear_rms_2 = optimizer._update_target_rms("linear", linear, linear_grad_2)

    linear_m2_1 = torch.mean(linear_grad_1.square(), dim=0, keepdim=True)
    linear_m2_2 = torch.mean(linear_grad_2.square(), dim=0, keepdim=True)
    assert linear_rms_1.shape == (1, 2)
    assert torch.allclose(linear_rms_1, torch.sqrt(linear_m2_1 + 1e-8))
    assert torch.allclose(linear_rms_2, torch.sqrt(0.5 * linear_m2_1 + 0.5 * linear_m2_2 + 1e-8))

    conv = BinaryConv2d(1, 2, kernel_size=1, bias=False)
    conv_grad = torch.arange(1.0, 17.0).reshape(2, 2, 2, 2)
    conv_optimizer = DynamicTargetQUBOOptimizer(
        model=torch.nn.Sequential(conv),
        ising_solver=_CaptureSolver(),
        eta=0.1,
        gamma=0.0,
        target_ema_decay=0.5,
    )

    conv_rms = conv_optimizer._update_target_rms("conv", conv, conv_grad)

    expected_conv = torch.sqrt(torch.mean(conv_grad.square(), dim=(0, 2, 3), keepdim=True) + 1e-8)
    assert conv_rms.shape == (1, 2, 1, 1)
    assert torch.allclose(conv_rms, expected_conv)


def test_target_rms_floor_is_in_rms_domain():
    model = torch.nn.Sequential(BinaryLinear(2, 1, bias=False))
    optimizer = DynamicTargetQUBOOptimizer(
        model,
        _CaptureSolver(),
        eta=0.1,
        target_ema_decay=0.0,
        target_rms_floor=1e-8,
        target_step_rms_max=None,
    )
    grad = torch.tensor([[1e-7], [3e-7]])

    step = optimizer._target_step("0", model[0], grad)

    raw_rms = torch.sqrt(grad.square().mean(dim=0, keepdim=True))
    assert torch.allclose(step, 0.1 * grad / raw_rms)
    assert optimizer.state_summary()["target_floor_hit_rate"]["0"] == pytest.approx(0.0)


@pytest.mark.parametrize("value", [-1.0, float("nan")])
def test_target_rms_floor_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        DynamicTargetQUBOOptimizer(
            torch.nn.Sequential(),
            _CaptureSolver(),
            target_rms_floor=value,
        )


def test_zero_target_rms_floor_keeps_zero_gradient_finite():
    model = torch.nn.Sequential(BinaryLinear(2, 1, bias=False))
    optimizer = DynamicTargetQUBOOptimizer(
        model,
        _CaptureSolver(),
        eta=0.1,
        target_ema_decay=0.0,
        target_rms_floor=0.0,
        target_step_rms_max=None,
    )
    grad = torch.zeros(2, 1)

    step = optimizer._target_step("0", model[0], grad)

    assert torch.equal(step, torch.zeros_like(grad))
    summary = optimizer.state_summary()
    assert summary["target_normalized_rms"]["0"]["mean"] == pytest.approx(0.0)
    assert summary["target_step_rms"]["0"]["mean"] == pytest.approx(0.0)


def test_target_step_clip_is_per_output_channel():
    value = torch.tensor([[3.0, 0.1], [4.0, 0.1]])

    clipped, before, after = DynamicTargetQUBOOptimizer._clip_channel_rms(
        value, BinaryLinear(2, 2, bias=False), 1.0
    )

    assert before.flatten().tolist() == pytest.approx([3.5355339, 0.1])
    assert after.flatten().tolist() == pytest.approx([1.0, 0.1])
    assert clipped[:, 1].tolist() == pytest.approx(value[:, 1].tolist())


def test_conv_target_step_clip_reduces_batch_and_spatial_dims():
    value = torch.full((2, 3, 2, 2), 2.0)

    clipped, _, after = DynamicTargetQUBOOptimizer._clip_channel_rms(
        value, BinaryConv2d(3, 3, 1, bias=False), 0.25
    )

    assert torch.allclose(after, torch.full((1, 3, 1, 1), 0.25))
    assert torch.allclose(clipped, torch.full_like(value, 0.25))


def test_target_step_clip_none_disables_limiting():
    value = torch.tensor([[3.0, 0.1], [4.0, 0.1]])

    clipped, before, after = DynamicTargetQUBOOptimizer._clip_channel_rms(
        value, BinaryLinear(2, 2, bias=False), None
    )

    assert torch.equal(clipped, value)
    assert torch.equal(after, before)


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_target_step_clip_rejects_invalid_numeric_limits(value):
    with pytest.raises(ValueError):
        DynamicTargetQUBOOptimizer._clip_channel_rms(
            torch.ones(2, 1), BinaryLinear(1, 1, bias=False), value
        )


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_target_step_rms_max_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        DynamicTargetQUBOOptimizer(
            torch.nn.Sequential(),
            _CaptureSolver(),
            target_step_rms_max=value,
        )


def test_target_step_records_pre_post_clip_rms_and_channel_rate():
    model = torch.nn.Sequential(BinaryLinear(2, 2, bias=False))
    optimizer = DynamicTargetQUBOOptimizer(
        model,
        _CaptureSolver(),
        eta=2.0,
        target_ema_decay=0.0,
        target_step_rms_max=0.25,
    )
    grad = torch.tensor([[3.0, 0.1], [4.0, 0.1]])

    step = optimizer._target_step("0", model[0], grad)

    summary = optimizer.state_summary()
    assert summary["target_step_rms_before"]["0"]["mean"] == pytest.approx(2.0)
    assert summary["target_step_rms"]["0"]["max"] == pytest.approx(0.25)
    assert summary["target_step_clip_rate"]["0"] == pytest.approx(1.0)
    assert torch.sqrt(step.square().mean(dim=0)).tolist() == pytest.approx([0.25, 0.25])


def test_stage_wise_alternating_updates_one_top_level_stage_per_step():
    class ThreeStageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = torch.nn.Sequential(BinaryLinear(2, 2, bias=False))
            self.layer2 = torch.nn.Sequential(BinaryLinear(2, 2, bias=False))
            self.layer3 = torch.nn.Sequential(BinaryLinear(2, 2, bias=False))
            for module in self.modules():
                if isinstance(module, BinaryLinear):
                    with torch.no_grad():
                        module.weight.fill_(1.0)
                        module.scale.fill_(1.0)
                    module.set_direct(True)

        def forward(self, x):
            return self.layer3(self.layer2(self.layer1(x)))

    model = ThreeStageModel()
    optimizer = DynamicTargetQUBOOptimizer(
        model=model,
        ising_solver=_AllNegativeSolver(),
        eta=0.1,
        gamma=0.0,
        stage_wise=True,
    )

    model(torch.ones(2, 2, requires_grad=True)).sum().backward()
    assert set(optimizer.record) == {"layer1.0"}
    assert set(optimizer.record["layer1.0"]) == {"X", "dZ"}
    optimizer.step()

    assert optimizer.stage_names == ("layer1", "layer2", "layer3")
    assert optimizer.active_stage == "layer2"
    assert optimizer.stage_update_counts == {"layer1": 1, "layer2": 0, "layer3": 0}
    assert torch.all(model.layer1[0].weight == -1.0)
    assert torch.all(model.layer2[0].weight == 1.0)
    assert torch.all(model.layer3[0].weight == 1.0)
    summary = optimizer.state_summary()
    assert summary["active_stage"] == "layer2"
    assert summary["stage_update_counts"] == {"layer1": 1, "layer2": 0, "layer3": 0}
    assert "layer1.0" in summary["target_rms"]


def test_chunked_normal_equations_match_full_unfold_reference():
    layer = BinaryConv2d(2, 3, kernel_size=3, padding=1, bias=False)
    optimizer = DynamicTargetQUBOOptimizer(
        model=torch.nn.Sequential(layer),
        ising_solver=_CaptureSolver(),
        eta=0.1,
        gamma=0.0,
    )
    X = torch.randn(4, 2, 5, 5)
    Z = torch.randn(4, 3, 5, 5)
    unfolded = F.unfold(X, kernel_size=3, padding=1)
    X_mat = unfolded.transpose(1, 2).reshape(-1, 18)
    Z_mat = Z.permute(0, 2, 3, 1).reshape(-1, 3)
    expected_J = X_mat.t() @ X_mat / X_mat.shape[0]
    expected_H = -2.0 * (X_mat.t() @ Z_mat / X_mat.shape[0]).t()

    J, H = optimizer._conv_normal_equations(X, Z, layer, max_patch_rows=30)

    assert torch.allclose(J, expected_J, atol=1e-6, rtol=1e-5)
    assert torch.allclose(H, expected_H, atol=1e-6, rtol=1e-5)


def test_theoretical_force_scale_uses_inverse_fan_in():
    layer = BinaryConv2d(32, 1, kernel_size=3, bias=False)
    layer.set_direct(True)
    optimizer = DynamicTargetQUBOOptimizer(
        model=torch.nn.Sequential(layer),
        ising_solver=_CaptureSolver(),
    )

    assert optimizer._fan_in(layer) == 3 * 3 * 32
    assert optimizer._force_scale(layer, "conv") == 1.0 / (3 * 3 * 32)
    assert optimizer.layer_force_scales["conv"]["fan_in"] == 288


def test_batch_rms_force_scale_uses_current_force_rms():
    layer = BinaryLinear(2, 1, bias=False)
    layer.set_direct(True)
    optimizer = DynamicTargetQUBOOptimizer(
        model=torch.nn.Sequential(layer),
        ising_solver=_CaptureSolver(),
        force_scale_mode="batch_rms",
    )
    force = torch.tensor([[3.0, 4.0]])
    expected_rms = torch.sqrt(torch.mean(force * force)).item()

    scale = optimizer._force_scale(layer, "linear", force=force)

    assert scale == 1.0 / expected_rms
    assert optimizer.layer_force_scales["linear"]["force_rms"] == expected_rms


def test_direct_binary_initial_force_uses_quantized_j_h():
    layer = BinaryLinear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, -1.0]]))
        layer.scale.fill_(1.0)
    layer.set_direct(True)
    solver = _CaptureSolver()
    optimizer = DynamicTargetQUBOOptimizer(
        model=torch.nn.Sequential(layer),
        ising_solver=solver,
        eta=0.1,
        force_scale_mode="none",
        coupling_quant_method="int_sym_augmented",
        coupling_quant_bits=4,
    )
    captured_force = {}
    original_force_scale = optimizer._force_scale

    def capture_force(module, layer_name=None, force=None):
        captured_force["force"] = force.detach().clone()
        return original_force_scale(module, layer_name, force=force)

    optimizer._force_scale = capture_force
    X = torch.tensor([[0.25, 1.0], [1.0, -0.5], [-0.75, 0.5]])
    dZ = torch.tensor([[0.2], [-0.3], [0.7]])
    optimizer.record = {"0": {"X": X, "Z": torch.empty_like(dZ), "dZ": dZ}}

    W_bin = optimizer._sign_no_zero(layer.weight.detach())
    Z_tilde = optimizer._binary_target("0", layer, X, dZ, layer.weight.detach())
    J = optimizer._gram_matrix(X)
    H = optimizer._qubo_bias(X, Z_tilde)
    J_aug = quantization.augment_couplings(J, H)
    J_aug_q = quantization.quantize_augmented_couplings(
        J_aug,
        method="int_sym_augmented",
        bits=4,
    ).value
    S_aug = torch.cat([W_bin, torch.ones(W_bin.shape[0], 1)], dim=1)
    expected_force = -2.0 * torch.bmm(S_aug.unsqueeze(1), J_aug_q.transpose(1, 2)).squeeze(1)[:, :-1]

    optimizer.step()

    assert torch.allclose(solver.calls[0]["J_aug"], J_aug_q)
    assert torch.allclose(captured_force["force"], expected_force)
    quant_stats = optimizer.flush_quantization_stats()["0"]
    assert quant_stats["method"] == "int_sym_augmented"
    assert quant_stats["bits"] == 4
    assert quant_stats["source"] == "augmented_fixed_spin"
    assert quant_stats["quantized_element_ops"] == J_aug.numel()
    assert quant_stats["quantized_element_ops_per_batch"] == J_aug.numel()


def test_compute_profiler_conv_and_linear_mac_proxy():
    from training import _ComputeProfiler

    model = torch.nn.Sequential(
        BinaryConv2d(1, 2, kernel_size=3, padding=1, bias=False),
        torch.nn.Flatten(),
        BinaryLinear(2 * 4 * 4, 3, bias=False),
    )
    profiler = _ComputeProfiler(model, mode="classic", scale_mode="actual", interval=1)
    profiler.begin_epoch()
    profiler.begin_batch(0)
    model(torch.ones(5, 1, 4, 4))
    profiler.end_batch()
    summary = profiler.summary()
    profiler.close()

    conv = summary["layers"]["0"]
    linear = summary["layers"]["2"]
    assert conv["forward_mac"] == 5 * 16 * 2 * 9
    assert conv["effective_weight_grad_mac"] == conv["forward_mac"]
    assert linear["forward_mac"] == 5 * 1 * 3 * (2 * 4 * 4)
    assert summary["totals"]["autograd_backward_mac_proxy"] == (
        summary["totals"]["backward_input_mac"] + summary["totals"]["effective_weight_grad_mac"]
    )


def test_solver_applies_force_scale_inside_pbit_activation():
    from solver.cuda_ising import PBitCUDAIsingMachine

    solver = PBitCUDAIsingMachine(
        num_sweeps=1,
        beta_init=1.0,
        beta_final=1.0,
        beta_schedule="linear",
        update_prob=1.0,
        device=torch.device("cpu"),
    )
    J = torch.zeros(1, 1)
    H = torch.tensor([[-100.0]])
    init = torch.tensor([[-1.0]])

    torch.manual_seed(0)
    J_aug = quantization.augment_couplings(J, H)
    unscaled = solver.solve_batch(J_aug, init_states=init, force_scale=0.0)
    torch.manual_seed(0)
    scaled = solver.solve_batch(J_aug, init_states=init, force_scale=1.0)

    assert unscaled[0, 0] == -1.0
    assert scaled[0, 0] == 1.0


def test_solver_records_compact_diagnostics_when_requested():
    from solver.cuda_ising import PBitCUDAIsingMachine

    solver = PBitCUDAIsingMachine(
        num_sweeps=2,
        beta_init=1.0,
        beta_final=2.0,
        beta_schedule="linear",
        update_prob=1.0,
        device=torch.device("cpu"),
    )
    J = torch.zeros(2, 2)
    H = torch.tensor([[-1.0, 1.0]])
    init = torch.tensor([[-1.0, 1.0]])

    solver.solve_batch(
        quantization.augment_couplings(J, H),
        init_states=init,
        force_scale=1.0,
        diagnostics=True,
    )

    diagnostics = solver.last_diagnostics
    assert diagnostics is not None
    assert "beta_force_mean" in diagnostics
    assert "tanh_saturation_rate" in diagnostics
    assert "spin_flip_rate" in diagnostics
    assert "energy_drop_mean" in diagnostics


def test_solver_records_integer_mac_diagnostics_before_scale_and_tanh():
    from solver.cuda_ising import PBitCUDAIsingMachine

    solver = PBitCUDAIsingMachine(
        num_sweeps=2,
        beta_init=1.0,
        beta_final=1.0,
        beta_schedule="linear",
        update_prob=1.0,
        device=torch.device("cpu"),
    )
    J = torch.tensor([[0.0, 0.25], [0.25, 0.0]])
    H = torch.tensor([[1.0, -1.0]])
    init = torch.tensor([[1.0, -1.0]])
    result = quantization.quantize_augmented_couplings(
        quantization.augment_couplings(J, H),
        method="int_sym_augmented",
        bits=8,
    )
    meta = {
        "method": "int_sym_augmented",
        "bits": 8,
        "source": "augmented_fixed_spin",
        "encoding": "symmetric",
        "scale": result.scale,
        "zero_point": result.zero_point,
        "qmin": result.qmin,
        "qmax": result.qmax,
        "J_aug_code": result.code,
        "force_multiplier": -2.0,
        "beta_effective_multiplier": 1.0,
    }

    solver.solve_batch(
        result.value,
        init_states=init,
        force_scale=1.0,
        int_mac_diagnostics=True,
        int_mac_meta=meta,
    )

    diagnostics = solver.last_int_mac_diagnostics
    assert diagnostics is not None
    assert diagnostics["source"] == "augmented_fixed_spin"
    assert diagnostics["force_int_pre_scale"]["count"] == 2 * H.shape[0] * J.shape[0]
    assert diagnostics["initial_force_int_pre_scale"]["count"] == H.shape[0] * J.shape[0]
    assert diagnostics["force_int_pre_scale"]["required_signed_accumulator_bits"] >= 1


def test_augmented_int_mac_diagnostics_can_fold_factor_two_into_beta():
    from solver.cuda_ising import PBitCUDAIsingMachine

    solver = PBitCUDAIsingMachine(
        num_sweeps=1,
        beta_init=1.0,
        beta_final=1.0,
        beta_schedule="linear",
        update_prob=1.0,
        device=torch.device("cpu"),
    )
    J = torch.tensor([[0.0, 0.25], [0.25, 0.0]])
    H = torch.tensor([[1.0, -1.0]])
    init = torch.tensor([[1.0, -1.0]])
    result = quantization.quantize_augmented_couplings(
        quantization.augment_couplings(J, H),
        method="int_sym_augmented",
        bits=8,
    )
    meta = {
        "method": "int_sym_augmented",
        "bits": 8,
        "source": "augmented_fixed_spin",
        "encoding": "symmetric",
        "scale": result.scale,
        "zero_point": result.zero_point,
        "qmin": result.qmin,
        "qmax": result.qmax,
        "J_aug_code": result.code,
    }
    meta["force_multiplier"] = -1.0
    meta["beta_effective_multiplier"] = 2.0

    solver.solve_batch(
        result.value,
        init_states=init,
        force_scale=1.0,
        int_mac_diagnostics=True,
        int_mac_meta=meta,
    )

    diagnostics = solver.last_int_mac_diagnostics
    assert diagnostics is not None
    assert diagnostics["force_multiplier"] == -1.0
    assert diagnostics["beta_effective_multiplier"] == 2.0
    assert diagnostics["force_int_pre_scale"]["min"] == -diagnostics["mac_int_pre_scale"]["max"]
    assert diagnostics["force_int_pre_scale"]["max"] == -diagnostics["mac_int_pre_scale"]["min"]


def test_solver_augmented_hamiltonian_matches_explicit_h_energy():
    from solver.cuda_ising import PBitCUDAIsingMachine

    J = torch.tensor([[0.0, 0.25], [0.25, 0.0]])
    H = torch.tensor([[1.5, -0.5], [-0.25, 0.75]])
    S = torch.tensor([[1.0, -1.0], [-1.0, -1.0]])
    J_aug = quantization.augment_couplings(J, H)
    S_aug = torch.cat([S, torch.ones(S.shape[0], 1)], dim=1)

    explicit = (S * (S @ J)).sum(dim=1) + (H * S).sum(dim=1)
    augmented = PBitCUDAIsingMachine._energy(J_aug, S_aug)

    assert torch.allclose(augmented, explicit)


def test_solver_keeps_augmented_fixed_spin_at_one():
    from solver.cuda_ising import PBitCUDAIsingMachine

    solver = PBitCUDAIsingMachine(
        num_sweeps=2,
        beta_init=1.0,
        beta_final=1.0,
        update_prob=1.0,
        device=torch.device("cpu"),
    )
    J = torch.zeros(2, 2)
    H = torch.tensor([[10.0, -10.0]])
    init = torch.tensor([[-1.0, 1.0]])

    solver.solve_batch(
        quantization.augment_couplings(J, H),
        init_states=init,
        force_scale=1.0,
    )

    assert torch.all(solver.last_fixed_spin_values == 1.0)


def test_solver_rejects_too_few_sweeps_for_update_coverage():
    from solver.cuda_ising import PBitCUDAIsingMachine

    with pytest.raises(ValueError, match="minimum is 2"):
        PBitCUDAIsingMachine(num_sweeps=1, update_mode="checkerboard", device=torch.device("cpu"))

    with pytest.raises(ValueError, match="minimum is 4"):
        PBitCUDAIsingMachine(
            num_sweeps=3,
            update_mode="probabilistic",
            update_prob=0.25,
            device=torch.device("cpu"),
        )


def test_eta_lr_ratio_schedule_tracks_learning_rate_linearly():
    from training import _update_ising_eta

    class _Optimizer:
        eta = 0.5

    optimizer = _Optimizer()
    _update_ising_eta(optimizer, "lr_ratio", initial_eta=0.5, initial_lr=0.01, next_lr=0.0025)

    assert optimizer.eta == pytest.approx(0.125)


def test_solver_supports_fixed_even_odd_update_mask():
    from solver.cuda_ising import PBitCUDAIsingMachine

    solver = PBitCUDAIsingMachine(
        num_sweeps=2,
        update_mode="even_odd",
        device=torch.device("cpu"),
    )

    first = solver._update_mask(2, 5, 0)
    second = solver._update_mask(2, 5, 1)

    assert torch.equal(first[0], torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0]))
    assert torch.equal(first[0], first[1])
    assert torch.equal(second[0], torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0]))


def test_solver_supports_fixed_checkerboard_update_mask():
    from solver.cuda_ising import PBitCUDAIsingMachine

    solver = PBitCUDAIsingMachine(
        num_sweeps=2,
        update_mode="checkerboard",
        device=torch.device("cpu"),
    )

    mask = solver._update_mask(2, 4, 0)

    expected = torch.tensor([
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
    ])
    assert torch.equal(mask, expected)


@pytest.mark.parametrize(
    ("method", "bits", "pins"),
    [
        ("none", 8, 1),
        ("int_sym_augmented", 8, 1),
        ("int_sym_augmented", 6, 1),
        ("int_sym_augmented", 8, 4),
        ("int_affine_augmented", 8, 1),
        ("int_affine_augmented", 8, 4),
        ("fp8_e4m3", 8, 1),
        ("fp8_e5m2", 8, 1),
    ],
)
def test_factored_quantization_matches_dense_whole_jaug(method, bits, pins):
    from solver import quantization

    torch.manual_seed(7)
    N, K = 12, 5
    A = torch.randn(N, N)
    J = (A + A.t()) * 0.25
    H = torch.randn(K, N) * 3.0

    dense_aug = quantization.augment_couplings(J, H, fixed_spin_pins=pins)
    dense_q = quantization.quantize_augmented_couplings(
        dense_aug, method=method, bits=bits, collect_stats=True
    )
    fac_q = quantization.quantize_factored_couplings(
        J, H, method=method, bits=bits, fixed_spin_pins=pins, collect_stats=True
    )

    assert torch.allclose(fac_q.J0_value, dense_q.value[0, :N, :N], atol=1e-6)
    assert torch.allclose(fac_q.half_h_value, dense_q.value[:, :N, N], atol=1e-6)
    assert fac_q.stats["total_elements"] == dense_q.stats["total_elements"]
    assert fac_q.stats["quantized_element_ops"] == dense_q.stats["quantized_element_ops"]
    assert fac_q.stats["mse"] == pytest.approx(dense_q.stats["mse"], rel=1e-5, abs=1e-7)
    assert fac_q.stats["relative_mse"] == pytest.approx(dense_q.stats["relative_mse"], rel=1e-5, abs=1e-7)
    assert fac_q.stats["max_abs_error"] == pytest.approx(dense_q.stats["max_abs_error"], rel=1e-5, abs=1e-7)
    assert fac_q.stats["zero_rate"] == pytest.approx(dense_q.stats["zero_rate"], rel=1e-5, abs=1e-7)
    assert fac_q.stats["saturation_rate"] == pytest.approx(dense_q.stats["saturation_rate"], rel=1e-5, abs=1e-7)


@pytest.mark.parametrize("pins", [1, 4])
def test_factored_solver_matches_dense_solver_deterministic(pins):
    from solver.cuda_ising import PBitCUDAIsingMachine
    from solver import quantization

    torch.manual_seed(11)
    N, K = 16, 4
    A = torch.randn(N, N) * 0.1
    J = A + A.t()
    H = torch.randn(K, N) * 2.0
    init = torch.where(torch.randn(K, N) >= 0, 1.0, -1.0)

    dense_q = quantization.quantize_augmented_couplings(
        quantization.augment_couplings(J, H, fixed_spin_pins=pins),
        method="int_sym_augmented",
        bits=8,
    )
    fac_q = quantization.quantize_factored_couplings(
        J, H, method="int_sym_augmented", bits=8, fixed_spin_pins=pins
    )

    solver_dense = PBitCUDAIsingMachine(
        num_sweeps=4, beta_init=2.0, beta_final=10.0,
        update_mode="even_odd", device=torch.device("cpu"),
    )
    solver_fac = PBitCUDAIsingMachine(
        num_sweeps=4, beta_init=2.0, beta_final=10.0,
        update_mode="even_odd", device=torch.device("cpu"),
    )

    # Fix R = 2*0.5 - 1 = 0 so both solvers follow identical deterministic trajectories.
    def _half_rand(*shape, device=None, **_kwargs):
        return torch.full(shape, 0.5, device=device)

    with patch("solver.cuda_ising.torch.rand", side_effect=_half_rand):
        out_dense = solver_dense.solve_batch(
            dense_q.value, init_states=init, force_scale=1.0 / N, diagnostics=True, fixed_spin_pins=pins
        )
        out_fac = solver_fac.solve_batch_factored(
            fac_q.J0_value, fac_q.half_h_value, init_states=init, force_scale=1.0 / N, diagnostics=True, fixed_spin_pins=pins
        )

    assert torch.equal(out_fac, out_dense)
    assert solver_fac.last_diagnostics["initial_energy_mean"] == pytest.approx(
        solver_dense.last_diagnostics["initial_energy_mean"], rel=1e-5, abs=1e-5
    )
    assert solver_fac.last_diagnostics["best_energy_mean"] == pytest.approx(
        solver_dense.last_diagnostics["best_energy_mean"], rel=1e-5, abs=1e-5
    )


def test_direct_residual_matches_binary_target_normal_equations():
    torch.manual_seed(3)
    conv = BinaryConv2d(4, 3, kernel_size=3, padding=1, bias=False)
    conv.set_direct(True)
    opt = DynamicTargetQUBOOptimizer(torch.nn.Sequential(conv), _CaptureSolver(), eta=0.2)
    X = torch.where(torch.randn(5, 4, 6, 6) >= 0, 1.0, -1.0)
    dZ = torch.randn(5, 3, 6, 6)
    W_old = conv.weight.detach()
    W_bin = opt._sign_no_zero(W_old.reshape(3, -1))

    target_step = opt._compute_target_step("0", conv, dZ)
    J_new, r_new = opt._conv_gram_and_residual(X, target_step, conv)
    H_new = r_new - 2.0 * (W_bin @ J_new)

    Z_bin = torch.nn.functional.conv2d(X, opt._sign_no_zero(W_old), None, conv.stride, conv.padding)
    J_old, H_old = opt._conv_normal_equations(X, Z_bin - target_step, conv)
    r_old = opt._gradient_residual(J_old, H_old, W_bin)

    assert torch.allclose(J_new, J_old, atol=1e-5)
    assert torch.allclose(H_new, H_old, atol=1e-4)
    assert torch.allclose(r_new, r_old, atol=1e-4)


def test_post_conv_and_linear_direct_scaling_matches_pre_scaling_grads():
    torch.manual_seed(17)
    conv = BinaryConv2d(3, 4, kernel_size=3, padding=1, bias=False)
    conv.set_direct(True, scale_grad=True)
    x = torch.randn(2, 3, 5, 5, requires_grad=True)
    out = conv(x)
    out.square().sum().backward()
    x_grad_post = x.grad.clone()
    s_grad_post = conv.scale.grad.clone()
    assert conv.weight.grad is None

    x_ref = x.detach().clone().requires_grad_(True)
    s_ref = conv.scale.detach().clone().requires_grad_(True)
    out_ref = torch.nn.functional.conv2d(
        x_ref, conv.weight * s_ref.abs(), None, conv.stride, conv.padding
    )
    out_ref.square().sum().backward()

    assert torch.allclose(out, out_ref, atol=1e-5)
    assert torch.allclose(x_grad_post, x_ref.grad, atol=1e-5)
    assert torch.allclose(s_grad_post, s_ref.grad, atol=1e-5)


def test_factored_step_has_zero_host_item_syncs_when_diagnostics_disabled():
    from solver.cuda_ising import PBitCUDAIsingMachine

    torch.manual_seed(23)
    conv = BinaryConv2d(4, 3, kernel_size=3, padding=1, bias=False)
    conv.set_direct(True)
    model = torch.nn.Sequential(conv)
    solver = PBitCUDAIsingMachine(
        num_sweeps=4, beta_init=1.0, beta_final=10.0,
        update_prob=0.5, device=torch.device("cpu"),
    )
    opt = DynamicTargetQUBOOptimizer(
        model, solver, eta=0.1, gamma=0.1,
        coupling_quant_method="int_sym_augmented", coupling_quant_bits=8,
        accumulator_bits=4, diagnostics=False,
    )
    x = torch.where(torch.randn(4, 4, 6, 6) >= 0, 1.0, -1.0)
    loss = model(x).square().mean()
    loss.backward()

    with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected host sync")):
        opt.step()

    summary = opt.state_summary()
    assert "0" in summary["effective_gamma"]
    assert "0" in opt.layer_effective_gammas


def test_curvature_aligned_bop_momentum_unfreezes_and_lowers_loss():
    from solver.cuda_ising import PBitCUDAIsingMachine

    torch.manual_seed(31)
    layer = BinaryLinear(16, 4, bias=False)
    layer.set_direct(True)
    with torch.no_grad():
        layer.scale.fill_(1.0)
        w_target = torch.where(torch.randn_like(layer.weight) >= 0, 1.0, -1.0)
        # Initialize opposite to target so gradient pressure is unambiguous.
        layer.weight.copy_(-w_target)

    model = torch.nn.Sequential(layer)
    solver = PBitCUDAIsingMachine(
        num_sweeps=8,
        beta_init=1.5,
        beta_final=6.0,
        update_prob=0.15,
        device=torch.device("cpu"),
    )
    opt = DynamicTargetQUBOOptimizer(
        model,
        solver,
        eta=0.1,
        gamma=0.1,
        force_scale_mode="ema_force_rms",
        coupling_quant_method="int_sym_augmented",
        coupling_quant_bits=8,
        accumulator_bits=4,
        accumulator_mu=2.0,
        accumulator_deadzone=0.25,
        residual_scale_mode="curvature_aligned",
        residual_alpha=1.0,
        accumulator_scale_mode="curvature_aligned",
        fixed_spin_pins=8,
        diagnostics=True,
    )

    X = torch.where(torch.randn(128, 16) >= 0, 1.0, -1.0)
    Y = torch.nn.functional.linear(X, w_target)
    initial_loss = torch.nn.functional.mse_loss(model(X), Y).item()
    initial_w = layer.weight.detach().clone()

    for _ in range(12):
        model.zero_grad()
        loss = torch.nn.functional.mse_loss(model(X), Y)
        loss.backward()
        opt.step()

    final_loss = torch.nn.functional.mse_loss(model(X), Y).item()
    hamming = (layer.weight.detach() != initial_w).float().mean().item()
    assert hamming > 0.10
    assert final_loss < initial_loss * 0.5


def test_m_pin_fixed_spin_reduces_j0_int8_quantization_error():
    from solver import quantization

    torch.manual_seed(41)
    N, K = 64, 16
    X = torch.where(torch.randn(256, N) >= 0, 1.0, -1.0)
    J = (X.t() @ X) / X.shape[0]
    W = torch.where(torch.randn(K, N) >= 0, 1.0, -1.0)
    H = -2.0 * (W @ J)

    q_p1 = quantization.quantize_factored_couplings(
        J, H, method="int_sym_augmented", bits=8, fixed_spin_pins=1, collect_stats=True
    )
    q_p16 = quantization.quantize_factored_couplings(
        J, H, method="int_sym_augmented", bits=8, fixed_spin_pins=16, collect_stats=True
    )
    J0 = J.clone()
    J0.fill_diagonal_(0.0)
    mse_j_p1 = (q_p1.J0_value - J0).square().mean().item()
    mse_j_p16 = (q_p16.J0_value - J0).square().mean().item()

    assert mse_j_p16 < mse_j_p1 * 0.1
    assert q_p16.stats["zero_rate"] < q_p1.stats["zero_rate"]


def test_phase_b_defaults_preserve_legacy_trajectory_fingerprint():
    from training import TrainConfig
    from training_state import trajectory_fingerprint

    legacy_cfg = TrainConfig(
        mode="ising",
        dataset="cifar10",
        model_variant="cifar_shallow_wide",
        epochs=50,
        batch_size=256,
        lr=0.01,
        seed=2026,
        ising_sweeps=4,
        ising_beta_init=1.0,
        ising_beta_final=10.0,
        ising_update_prob=0.75,
        ising_eta=0.1,
        ising_gamma=0.1,
        ising_coupling_quant_method="int_sym_augmented",
        ising_accumulator_bits=4,
        ising_loss_diagnostics=True,
        ising_loss_diagnostics_interval=50,
    )
    fp_default = trajectory_fingerprint(legacy_cfg)
    assert "ising_residual_scale_mode" not in fp_default["payload"]["train_config"]
    assert "ising_fixed_spin_pins" not in fp_default["payload"]["train_config"]

    phase_b_cfg = TrainConfig(
        mode="ising",
        dataset="cifar10",
        model_variant="cifar_shallow_wide",
        epochs=50,
        batch_size=256,
        lr=0.01,
        seed=2026,
        ising_sweeps=4,
        ising_beta_init=1.0,
        ising_beta_final=10.0,
        ising_update_prob=0.75,
        ising_eta=0.1,
        ising_gamma=0.1,
        ising_coupling_quant_method="int_sym_augmented",
        ising_accumulator_bits=4,
        ising_loss_diagnostics=True,
        ising_loss_diagnostics_interval=50,
        ising_residual_scale_mode="curvature_aligned",
        ising_fixed_spin_pins=16,
    )
    fp_phase_b = trajectory_fingerprint(phase_b_cfg)
    assert fp_phase_b["sha256"] != fp_default["sha256"]
    assert fp_phase_b["payload"]["train_config"]["ising_residual_scale_mode"] == "curvature_aligned"
    assert fp_phase_b["payload"]["train_config"]["ising_fixed_spin_pins"] == 16
    assert "ising_accumulator_eta_floor" not in fp_default["payload"]["train_config"]
    assert "ising_quant_field_correction" not in fp_default["payload"]["train_config"]


def test_qcf_balanced_split_pin_matches_explicit_single_scale_int8_j_aug():
    import math
    from solver.quantization import (
        materialize_split_pin_j_aug_int8,
        quantize_factored_couplings,
    )

    torch.manual_seed(7)
    N, K, pins = 128, 12, 16
    X = torch.sign(torch.randn(512, N))
    X[X == 0] = 1.0
    J = (X.t() @ X) / X.shape[0]
    W_old = torch.sign(torch.randn(K, N))
    W_old[W_old == 0] = 1.0
    residual = 0.5 * torch.randn(K, N)
    H = residual - 2.0 * (W_old @ J)

    dense_q = materialize_split_pin_j_aug_int8(
        J, H, bits=8, fixed_spin_pins=pins, quant_field_correction_W=W_old, collect_stats=True
    )
    factored_q = quantize_factored_couplings(
        J,
        H,
        method="int_sym_augmented",
        bits=8,
        fixed_spin_pins=pins,
        collect_stats=True,
        balanced_pin_rounding=True,
        quant_field_correction_W=W_old,
    )

    # Verify strict single-scale symmetric INT8 contract on explicit J_aug
    assert dense_q.code is not None
    assert torch.equal(dense_q.code, dense_q.code.round())
    assert int(dense_q.code.min().item()) >= -127
    assert int(dense_q.code.max().item()) <= 127
    assert torch.equal(dense_q.code, dense_q.code.transpose(1, 2))
    assert torch.all(dense_q.code[:, N:, N:] == 0)
    assert torch.allclose(dense_q.scale, factored_q.scale)

    # Verify factored initial force matches explicit dense J_aug bit-for-bit
    fixed = torch.ones(K, pins, dtype=W_old.dtype)
    s_aug = torch.cat([W_old, fixed], dim=1)
    f_dense = -2.0 * torch.bmm(s_aug.unsqueeze(1), dense_q.value.transpose(1, 2)).squeeze(1)[:, :-pins]
    f_factored = -2.0 * (W_old @ factored_q.J0_value.t() + float(pins) * factored_q.half_h_value)
    assert torch.allclose(f_dense, f_factored, atol=1e-5)

    # Verify factored stats match materialized dense J_aug stats
    for key in ("mse", "relative_mse", "max_abs_error", "zero_rate", "saturation_rate", "scale_mean"):
        assert math.isclose(factored_q.stats[key], dense_q.stats[key], rel_tol=1e-5, abs_tol=1e-6), key

    # Verify huge initial-force error reduction vs naive identical-pin INT8
    J0 = J.clone()
    J0.fill_diagonal_(0.0)
    f_exact = -2.0 * (W_old @ J0.t() + 0.5 * H)
    naive_q = quantize_factored_couplings(
        J, H, method="int_sym_augmented", bits=8, fixed_spin_pins=pins, collect_stats=False
    )
    f_naive = -2.0 * (W_old @ naive_q.J0_value.t() + float(pins) * naive_q.half_h_value)
    err_naive = (f_naive - f_exact).abs().mean().item()
    err_qcf = (f_factored - f_exact).abs().mean().item()
    assert err_qcf < err_naive * 0.15


def test_curvature_aligned_diag_and_accumulator_eta_floor():
    from models.bnn import configure_binary_layers_for_ising
    from solver.cuda_ising import PBitCUDAIsingMachine

    torch.manual_seed(11)
    model = torch.nn.Sequential(BinaryLinear(4, 2, bias=False))
    configure_binary_layers_for_ising(model, enabled=True)
    solver = PBitCUDAIsingMachine(num_sweeps=6, beta_init=2.0, beta_final=6.0, update_prob=0.5)
    opt = DynamicTargetQUBOOptimizer(
        model,
        solver,
        eta=0.1,
        gamma=0.1,
        stage_wise=False,
        residual_scale_mode="curvature_aligned_diag",
        residual_alpha=1.2,
        accumulator_bits=4,
        accumulator_mu=2.6,
        accumulator_scale_mode="curvature_aligned",
        accumulator_eta_floor=0.85,
        quant_field_correction=True,
        coupling_quant_method="int_sym_augmented",
        fixed_spin_pins=16,
    )
    # Construct J with non-uniform diagonal [0.25, 1.0, 2.0, 4.0]
    J = torch.diag(torch.tensor([0.25, 1.0, 2.0, 4.0]))
    W_old = torch.ones(2, 4)
    res = torch.ones(2, 4)  # normalized_res = +1 everywhere
    H_raw = res - 2.0 * (W_old @ J)

    # Saturate accumulator to -7 (pushing positive field) and decay eta -> 0
    opt._accumulators["0"] = torch.full((2, 4), -7, dtype=torch.int8)
    opt.eta = 0.0
    H_total, eff_gamma, _ = opt._apply_memory_fields(
        "0", J, H_raw, W_old, precomputed_residual=res, collect_diagnostics=False
    )
    # At eta=0: residual contribution vanishes (0), accumulator keeps 0.85*mu*J_diag_i
    # Note: _accumulate_votes added -1 vote to -7 -> still clamped at -7
    expected_drive = (2.6 * 0.85) * J.diag().unsqueeze(0) - 0.1 * J.diag().unsqueeze(0) * W_old
    actual_drive = H_total + 2.0 * (W_old @ J)
    assert torch.allclose(actual_drive, expected_drive, atol=1e-5)
    # Per-coordinate effective_gamma scales proportionally with J_diag_i
    assert torch.allclose(eff_gamma[0], 0.1 * J.diag(), atol=1e-6)
    # Controls serialize cleanly when non-default
    state = opt.state_dict()
    assert state["controls"]["accumulator_eta_floor"] == 0.85
    assert state["controls"]["quant_field_correction"] is True
    opt.load_state_dict(state)

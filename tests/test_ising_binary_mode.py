import torch
import pytest

from main import build_model, build_optimizers
from models.bnn import (
    BinaryConv2d,
    BinaryLinear,
    QuantizeINT8Linear,
    iter_binary_scale_parameters,
    iter_binary_weight_parameters,
)
from solver.hybrid_optimizer import DynamicTargetQUBOOptimizer
from solver.quantization import quantize_couplings, quantize_couplings_with_int_metadata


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
    def solve_batch(self, J, H, init_states=None, force_scale=1.0, diagnostics=False):
        self.last_diagnostics = None
        return -torch.ones_like(H).cpu().numpy()


class _CaptureSolver:
    def __init__(self):
        self.calls = []
        self.last_diagnostics = None

    def solve_batch(self, J, H, init_states=None, force_scale=1.0, diagnostics=False):
        self.calls.append({
            "J": J.detach().clone(),
            "H": H.detach().clone(),
            "init_states": init_states.detach().clone(),
            "force_scale": force_scale,
            "diagnostics": diagnostics,
        })
        return init_states.detach().cpu().numpy()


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

    optimizer.step()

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
    Z_tilde = Z_binary - 0.5 * grad_binary / (grad_binary.std() + 1e-8)
    expected_h = -2.0 * ((X.t() @ Z_tilde) / X.shape[0]).t()
    assert torch.allclose(solver.calls[0]["H"], expected_h)


def test_gamma_is_accepted_but_ignored_in_direct_qubo_bias():
    layer = BinaryLinear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0]]))
        layer.scale.fill_(1.0)
    layer.set_direct(True)
    X = torch.eye(2)
    dZ = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    calls = []

    for gamma in [None, 999.0]:
        model = torch.nn.Sequential(layer)
        solver = _CaptureSolver()
        optimizer = DynamicTargetQUBOOptimizer(
            model=model,
            ising_solver=solver,
            eta=0.5,
            gamma=gamma,
            force_scale_mode="none",
        )
        optimizer.record = {"0": {"X": X, "Z": torch.empty_like(dZ), "dZ": dZ}}
        optimizer.step()
        calls.append(solver.calls[0]["H"])

    assert torch.allclose(calls[0], calls[1])


def test_theoretical_force_scale_uses_only_fan_in_and_ignores_multiplier():
    layer = BinaryConv2d(32, 1, kernel_size=3, bias=False)
    layer.set_direct(True)
    optimizer = DynamicTargetQUBOOptimizer(
        model=torch.nn.Sequential(layer),
        ising_solver=_CaptureSolver(),
        force_bound_coeff=3.0,
        force_target_bound=1.0,
    )

    assert optimizer._fan_in(layer) == 3 * 3 * 32
    assert optimizer._force_scale(layer, "conv") == 1.0 / (3 * 3 * 32)
    assert optimizer.layer_force_scales["conv"]["fan_in"] == 288
    assert optimizer.layer_force_scales["conv"]["ignored_force_scale_multiplier"] is True


def test_batch_rms_force_scale_uses_current_force_rms():
    layer = BinaryLinear(2, 1, bias=False)
    layer.set_direct(True)
    optimizer = DynamicTargetQUBOOptimizer(
        model=torch.nn.Sequential(layer),
        ising_solver=_CaptureSolver(),
        force_scale_mode="batch_rms",
        force_bound_coeff=2.0,
        force_target_bound=3.0,
    )
    force = torch.tensor([[3.0, 4.0]])
    expected_rms = torch.sqrt(torch.mean(force * force)).item()

    scale = optimizer._force_scale(layer, "linear", force=force)

    assert scale == 1.0 / expected_rms
    assert optimizer.layer_force_scales["linear"]["force_rms"] == expected_rms


def test_coupling_quantization_none_preserves_j_h():
    J = torch.tensor([[0.0, 0.25], [0.25, 0.0]])
    H = torch.tensor([[0.1, -0.3], [0.7, -1.1]])

    J_q, H_q, stats = quantize_couplings(J, H, method="none", bits=8, target="both")

    assert torch.equal(J_q, J)
    assert torch.equal(H_q, H)
    assert stats["J"]["mse"] == 0.0
    assert stats["H"]["mse"] == 0.0


def test_coupling_quantization_int_and_fp8_roundtrip_to_float32():
    J = torch.tensor([[0.0, 0.123], [0.456, -0.789]])
    H = torch.tensor([[0.111, -0.222], [0.333, -0.444]])

    J_i, H_i, int_stats = quantize_couplings(J, H, method="int_sym_row_h", bits=4, target="both")
    J_f, H_f, fp8_stats = quantize_couplings(J, H, method="fp8_e4m3", bits=8, target="both")

    assert J_i.dtype == torch.float32
    assert H_i.dtype == torch.float32
    assert J_f.dtype == torch.float32
    assert H_f.dtype == torch.float32
    assert int_stats["J"]["saturation_rate"] >= 0.0
    assert fp8_stats["H"]["fp8_dtype"] == "float8_e4m3fn"


def test_shared_jh_quantization_uses_one_scale_for_j_and_h():
    J = torch.tensor([[0.0, 0.125], [1.5, -2.0]])
    H = torch.tensor([[0.25, -0.5], [3.0, -4.0]])

    J_q, H_q, stats = quantize_couplings(J, H, method="int_sym_shared_jh", bits=8, target="both")

    assert J_q.dtype == torch.float32
    assert H_q.dtype == torch.float32
    assert stats["joint"]["source"] == "shared_jh"
    assert stats["J"]["scale_mean"] == pytest.approx(stats["H"]["scale_mean"])
    expected_scale = torch.cat([J.abs().reshape(-1), H.abs().reshape(-1)]).max().item() / 127.0
    assert stats["joint"]["scale_mean"] == pytest.approx(expected_scale)


def test_shared_symmetric_int_mac_codes_reconstruct_dequantized_force():
    J = torch.tensor([[0.0, 0.125], [1.5, -2.0]])
    H = torch.tensor([[0.25, -0.5], [3.0, -4.0]])
    S = torch.tensor([[1.0, -1.0], [-1.0, -1.0]])

    J_q, H_q, _stats, meta = quantize_couplings_with_int_metadata(
        J,
        H,
        method="int_sym_shared_jh",
        bits=8,
        target="both",
    )

    force_int = -2.0 * (S @ meta["J_code"].t()) - meta["H_code"]
    force_float = -2.0 * (S @ J_q.t()) - H_q
    assert meta["source"] == "shared_jh"
    assert meta["encoding"] == "symmetric"
    assert torch.allclose(force_int * meta["scale"], force_float)


def test_shared_affine_int_mac_uses_centered_codes():
    J = torch.tensor([[0.0, 0.125], [1.5, -2.0]])
    H = torch.tensor([[0.25, -0.5], [3.0, -4.0]])
    S = torch.tensor([[1.0, -1.0], [-1.0, -1.0]])

    J_q, H_q, _stats, meta = quantize_couplings_with_int_metadata(
        J,
        H,
        method="int_affine_shared_jh",
        bits=8,
        target="both",
    )

    force_int = -2.0 * (S @ meta["J_code"].t()) - meta["H_code"]
    force_float = -2.0 * (S @ J_q.t()) - H_q
    assert meta["encoding"] == "affine"
    assert meta["zero_point"] is not None
    assert torch.allclose(force_int * meta["scale"], force_float)


def test_augmented_quantization_merges_h_into_fixed_spin_couplings():
    J = torch.tensor([[0.2, 0.125], [1.5, -2.0]])
    H = torch.tensor([[0.25, -0.5], [3.0, -4.0]])

    J_q, H_q, stats = quantize_couplings(J, H, method="int_sym_augmented", bits=8, target="both")

    assert J_q.dtype == torch.float32
    assert H_q.dtype == torch.float32
    assert stats["joint"]["source"] == "augmented_fixed_spin"
    assert stats["joint"]["augmented_elements"] == H.shape[0] * (J.shape[0] + 1) ** 2
    assert torch.allclose(torch.diag(J_q), torch.zeros(J.shape[0]))


def test_augmented_int_mac_codes_reconstruct_dequantized_force():
    from solver.cuda_ising import PBitCUDAIsingMachine

    J = torch.tensor([[0.2, 0.125], [1.5, -2.0]])
    H = torch.tensor([[0.25, -0.5], [3.0, -4.0]])
    S = torch.tensor([[1.0, -1.0], [-1.0, -1.0]])

    J_q, H_q, _stats, meta = quantize_couplings_with_int_metadata(
        J,
        H,
        method="int_affine_augmented",
        bits=8,
        target="both",
    )

    S_ext = torch.cat([S, torch.ones(S.shape[0], 1)], dim=1)
    mac_int = torch.bmm(S_ext.unsqueeze(1), meta["J_aug_code"].transpose(1, 2)).squeeze(1)
    force_int = -2.0 * mac_int[:, :S.shape[1]]
    J_aug_q = PBitCUDAIsingMachine._augment_couplings(J_q, H_q)
    mac_float = torch.bmm(S_ext.unsqueeze(1), J_aug_q.transpose(1, 2)).squeeze(1)
    force_float = -2.0 * mac_float[:, :S.shape[1]]
    assert meta["source"] == "augmented_fixed_spin"
    assert torch.allclose(force_int * meta["scale"], force_float)


def test_shared_and_augmented_quantization_require_both_target():
    J = torch.eye(2)
    H = torch.ones(1, 2)

    with pytest.raises(ValueError, match="target='both'"):
        quantize_couplings(J, H, method="int_sym_shared_jh", bits=8, target="J_only")
    with pytest.raises(ValueError, match="target='both'"):
        quantize_couplings(J, H, method="int_sym_augmented", bits=8, target="H_only")


def test_stochastic_coupling_quantization_reproducible_with_seed():
    J = torch.tensor([[0.0, 0.123], [0.456, -0.789]])
    H = torch.tensor([[0.111, -0.222], [0.333, -0.444]])

    torch.manual_seed(123)
    first = quantize_couplings(J, H, method="int_sym_stochastic_row_h", bits=4, target="both")
    torch.manual_seed(123)
    second = quantize_couplings(J, H, method="int_sym_stochastic_row_h", bits=4, target="both")

    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])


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
        coupling_quant_method="int_sym_tensor",
        coupling_quant_bits=4,
        coupling_quant_target="both",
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
    Z_tilde = optimizer._binary_target(layer, X, dZ, layer.weight.detach())
    J = optimizer._gram_matrix(X)
    H = optimizer._qubo_bias(X, Z_tilde)
    J_q, H_q, _ = quantize_couplings(J, H, method="int_sym_tensor", bits=4, target="both")
    expected_force = -2.0 * (W_bin @ J_q.t()) - H_q

    optimizer.step()

    assert torch.allclose(solver.calls[0]["J"], J_q)
    assert torch.allclose(solver.calls[0]["H"], H_q)
    assert torch.allclose(captured_force["force"], expected_force)
    quant_stats = optimizer.flush_quantization_stats()["0"]
    assert quant_stats["method"] == "int_sym_tensor"
    assert quant_stats["bits"] == 4
    assert quant_stats["target"] == "both"
    assert quant_stats["quantized_element_ops"] == 6
    assert quant_stats["quantized_element_ops_per_batch"] == 6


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
    unscaled = solver.solve_batch(J, H, init_states=init, force_scale=0.0)
    torch.manual_seed(0)
    scaled = solver.solve_batch(J, H, init_states=init, force_scale=1.0)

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

    solver.solve_batch(J, H, init_states=init, force_scale=1.0, diagnostics=True)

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
    J_q, H_q, _stats, meta = quantize_couplings_with_int_metadata(
        J,
        H,
        method="int_sym_augmented",
        bits=8,
        target="both",
    )

    solver.solve_batch(
        J_q,
        H_q,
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
    J_q, H_q, _stats, meta = quantize_couplings_with_int_metadata(
        J,
        H,
        method="int_sym_augmented",
        bits=8,
        target="both",
    )
    meta = dict(meta)
    meta["force_multiplier"] = -1.0
    meta["beta_effective_multiplier"] = 2.0

    solver.solve_batch(
        J_q,
        H_q,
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
    J_aug = PBitCUDAIsingMachine._augment_couplings(J, H)
    S_aug = torch.cat([S, torch.ones(S.shape[0], 1)], dim=1)

    explicit = PBitCUDAIsingMachine._energy_from_j_h(J, H, S)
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

    solver.solve_batch(J, H, init_states=init, force_scale=1.0)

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


def test_int8_fixed_point_path_remains_callable():
    layer = QuantizeINT8Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.25, -0.5]]))
    solver = _CaptureSolver()
    optimizer = DynamicTargetQUBOOptimizer(
        model=torch.nn.Sequential(),
        ising_solver=solver,
        gamma=0.01,
    )

    X = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    Z_tilde = torch.tensor([[0.25], [-0.25]])
    new_weight = optimizer._solve_int8_fixed_point_batched(
        X,
        Z_tilde,
        layer.weight.detach(),
        layer,
        torch.device("cpu"),
    )

    assert new_weight.shape == layer.weight.shape
    assert solver.calls[0]["J"].shape == (14, 14)
    assert solver.calls[0]["H"].shape == (1, 14)

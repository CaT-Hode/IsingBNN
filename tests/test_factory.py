import torch

from main import build_model, learning_rate_details, resolve_learning_rate, resolve_model_variant
from models.bnn import BinaryConv2d, BinaryLinear


def test_resolve_learning_rate_explicit_override():
    assert resolve_learning_rate("mnist", "ising", 0.123, batch_size=128) == 0.123


def test_resolve_learning_rate_classic_defaults():
    assert resolve_learning_rate("mnist", "classic", None, batch_size=128) == 0.001
    assert resolve_learning_rate("cifar10", "classic", None, batch_size=128) == 0.005


def test_resolve_learning_rate_ising_uses_same_base_rule():
    assert resolve_learning_rate("mnist", "ising", None, batch_size=128) == 0.001
    assert resolve_learning_rate("cifar10", "ising", None, batch_size=128) == 0.005


def test_resolve_learning_rate_ising_matches_classic():
    assert resolve_learning_rate("mnist", "ising", None, batch_size=64) == resolve_learning_rate("mnist", "classic", None, batch_size=64)
    assert resolve_learning_rate("cifar10", "ising", None, batch_size=256) == resolve_learning_rate("cifar10", "classic", None, batch_size=256)


def test_resolve_learning_rate_scales_with_batch_size():
    small_batch_lr = resolve_learning_rate("mnist", "classic", None, batch_size=32)
    ref_batch_lr = resolve_learning_rate("mnist", "classic", None, batch_size=128)
    large_batch_lr = resolve_learning_rate("mnist", "classic", None, batch_size=512)

    assert small_batch_lr == 0.0005
    assert ref_batch_lr == 0.001
    assert large_batch_lr == 0.002


def test_learning_rate_details_for_adaptive_rule():
    details = learning_rate_details("mnist", "ising", None, batch_size=512)
    assert details["source"] == "adaptive"
    assert details["base_lr"] == 0.001
    assert details["batch_scale"] == 2.0
    assert details["final_lr"] == 0.002


def test_learning_rate_details_for_explicit_override():
    details = learning_rate_details("cifar10", "classic", 0.123, batch_size=64)
    assert details["source"] == "explicit"
    assert details["base_lr"] == 0.005
    assert details["batch_scale"] == 0.7071067811865476
    assert details["final_lr"] == 0.123


def test_build_model_default_mnist_variant_is_unchanged():
    model = build_model("mnist", torch.device("cpu"))

    assert type(model).__name__ == "MNISTTinyCNN"


def test_cifar10_default_variant_resolves_to_bresnet20():
    model = build_model("cifar10", torch.device("cpu"))

    assert resolve_model_variant("cifar10", "mnist_tiny_cnn") == "bresnet20"
    assert type(model).__name__ == "BResNet20"


def test_cifar_shallow_wide_shape_depth_and_parameter_budget():
    model = build_model(
        "cifar10", torch.device("cpu"), model_variant="cifar_shallow_wide"
    )
    binary_convs = [m for m in model.modules() if isinstance(m, BinaryConv2d)]
    binary_weights = sum(m.weight.numel() for m in binary_convs)
    total_parameters = sum(p.numel() for p in model.parameters())

    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10)
    assert len(binary_convs) == 8
    assert binary_weights == 269_568
    assert total_parameters == 284_464
    assert 0.8 * 275_776 <= total_parameters <= 1.2 * 275_776
    assert all(hasattr(model, name) for name in ("layer1", "layer2", "layer3"))


def test_cifar_default_and_shallow_wide_resolution_are_distinct():
    assert resolve_model_variant("cifar10", "mnist_tiny_cnn") == "bresnet20"
    assert resolve_model_variant("cifar10", "cifar_shallow_wide") == "cifar_shallow_wide"
    assert resolve_model_variant("cifar10", "cifar_shallow_wide_bnext") == "cifar_shallow_wide_bnext"


def test_cifar_shallow_wide_bnext_shape_and_binary_ratio():
    model = build_model(
        "cifar10", torch.device("cpu"), model_variant="cifar_shallow_wide_bnext"
    )
    binary_convs = [m for m in model.modules() if isinstance(m, BinaryConv2d)]
    binary_weights = sum(m.weight.numel() for m in binary_convs)
    total_parameters = sum(p.numel() for p in model.parameters())

    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10)
    assert len(binary_convs) == 8
    assert binary_weights == 269_568
    assert binary_weights / total_parameters > 0.90
    assert all(hasattr(model, name) for name in ("layer1", "layer2", "layer3"))


def test_simple_nores_mnist_variant_shape_and_binary_layer_count():
    model = build_model("mnist", torch.device("cpu"), model_variant="mnist_simple_nores_3conv")
    binary_layers = [module for module in model.modules() if isinstance(module, (BinaryConv2d, BinaryLinear))]
    output = model(torch.randn(4, 1, 28, 28))

    assert output.shape == (4, 10)
    assert len(binary_layers) == 2


def test_simple_nores_mnist_variant_has_no_skip_or_add_bn_modules():
    model = build_model("mnist", torch.device("cpu"), model_variant="mnist_simple_nores_3conv")
    module_names = {name for name, _ in model.named_modules()}

    assert not any("skip" in name or "add_bn" in name for name in module_names)
    assert not any(name.startswith("skip_scale") for name in vars(model))

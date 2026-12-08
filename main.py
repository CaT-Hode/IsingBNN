from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from models.bnn import (
    BResNet20,
    CIFARShallowWideBNN,
    CIFARShallowWideBNext,
    MNISTSimpleNoRes3Conv,
    MNISTTinyCNN,
    configure_binary_layers_for_ising,
    iter_binary_scale_parameters,
    iter_binary_weight_parameters,
)
from solver.cuda_ising import PBitCUDAIsingMachine
from solver.hybrid_optimizer import DynamicTargetQUBOOptimizer

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 compatibility
    import tomli as tomllib


# When this file is executed as `python main.py`, modules imported by training.py
# still need to resolve `import main` to this already-loaded module.
sys.modules.setdefault("main", sys.modules[__name__])


BASE_LR = {
    "mnist": 0.001,
    "cifar10": 0.005,
}

MODEL_VARIANTS = [
    "mnist_tiny_cnn",
    "mnist_simple_nores_3conv",
    "bresnet20",
    "cifar_shallow_wide",
    "cifar_shallow_wide_bnext",
]
_CIFAR10_BRESNET20_ALIASES = {"mnist_tiny_cnn", "bresnet20", "cifar_bresnet20"}


def _normalized_dataset(dataset: str) -> str:
    normalized = dataset.lower()
    if normalized not in BASE_LR:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return normalized


def learning_rate_details(dataset: str, mode: str, lr: float | None, batch_size: int = 128) -> dict:
    normalized_dataset = _normalized_dataset(dataset)
    batch_scale = (batch_size / 128.0) ** 0.5
    clamped_batch_scale = min(max(batch_scale, 0.5), 2.0)
    base_lr = BASE_LR[normalized_dataset]
    if lr is not None:
        return {
            "dataset": normalized_dataset,
            "mode": mode,
            "batch_size": batch_size,
            "base_lr": base_lr,
            "raw_batch_scale": batch_scale,
            "batch_scale": clamped_batch_scale,
            "final_lr": lr,
            "source": "explicit",
        }

    return {
        "dataset": normalized_dataset,
        "mode": mode,
        "batch_size": batch_size,
        "base_lr": base_lr,
        "raw_batch_scale": batch_scale,
        "batch_scale": clamped_batch_scale,
        "final_lr": base_lr * clamped_batch_scale,
        "source": "adaptive",
    }


def resolve_learning_rate(dataset: str, mode: str, lr: float | None, batch_size: int = 128) -> float:
    return learning_rate_details(dataset, mode, lr, batch_size=batch_size)["final_lr"]


def resolve_model_variant(dataset: str, model_variant: str) -> str:
    dataset = _normalized_dataset(dataset)
    if dataset == "mnist":
        if model_variant in {"mnist_tiny_cnn", "mnist_simple_nores_3conv"}:
            return model_variant
        raise ValueError(f"Unsupported MNIST model_variant: {model_variant}")
    if dataset == "cifar10":
        if model_variant in _CIFAR10_BRESNET20_ALIASES:
            return "bresnet20"
        if model_variant in {"cifar_shallow_wide", "cifar_shallow_wide_bnext"}:
            return model_variant
        raise ValueError(f"Unsupported CIFAR-10 model_variant: {model_variant}")
    raise AssertionError(f"Unhandled dataset: {dataset}")


def build_model(
    dataset: str,
    device: torch.device,
    *,
    stem_dropout: float = 0.08,
    head_dropout: float = 0.2,
    model_variant: str = "mnist_tiny_cnn",
) -> nn.Module:
    dataset = _normalized_dataset(dataset)
    model_variant = resolve_model_variant(dataset, model_variant)
    if dataset == "mnist":
        if model_variant == "mnist_tiny_cnn":
            return MNISTTinyCNN(num_classes=10, stem_dropout=stem_dropout, head_dropout=head_dropout).to(device)
        if model_variant == "mnist_simple_nores_3conv":
            return MNISTSimpleNoRes3Conv(num_classes=10, stem_dropout=stem_dropout, head_dropout=head_dropout).to(device)
        raise ValueError(f"Unsupported MNIST model_variant: {model_variant}")
    if dataset == "cifar10":
        if model_variant == "bresnet20":
            return BResNet20(num_classes=10).to(device)
        if model_variant == "cifar_shallow_wide":
            return CIFARShallowWideBNN(num_classes=10).to(device)
        if model_variant == "cifar_shallow_wide_bnext":
            return CIFARShallowWideBNext(num_classes=10).to(device)
        raise ValueError(f"Unsupported CIFAR-10 model_variant: {model_variant}")
    raise AssertionError(f"Unhandled dataset: {dataset}")


def _adamw_excluding(model: nn.Module, excluded_parameters, lr: float, weight_decay: float) -> optim.AdamW:
    excluded_ids = {id(parameter) for parameter in excluded_parameters}
    parameters = [parameter for parameter in model.parameters() if id(parameter) not in excluded_ids]
    return optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)


def build_optimizers(
    model: nn.Module,
    mode: str,
    lr: float,
    ising_sweeps: int,
    ising_beta_init: float,
    ising_beta_final: float,
    ising_beta_sweep_schedule: str,
    ising_update_prob: float,
    ising_eta: float,
    ising_gamma: float = 0.0,
    ising_target_ema_decay: float = 0.99,
    ising_target_rms_floor: float = 1e-8,
    ising_target_step_rms_max: float | None = 0.25,
    ising_stage_wise: bool = True,
    ising_update_mode: str = "probabilistic",
    ising_force_scale_mode: str = "theoretical_bound",
    ising_diagnostics: bool = False,
    ising_diagnostics_interval: int = 1,
    ising_int_mac_diagnostics: bool = False,
    ising_int_mac_diagnostics_interval: int = 1,
    ising_int_mac_force_multiplier: float = -2.0,
    ising_int_mac_beta_multiplier: float = 1.0,
    ising_coupling_quant_method: str = "none",
    ising_coupling_quant_bits: int = 8,
    ising_accumulator_bits: int = 0,
    ising_accumulator_mu: float = 0.25,
    ising_accumulator_deadzone: float = 0.25,
    ising_residual_scale_mode: str = "none",
    ising_residual_alpha: float = 1.0,
    ising_accumulator_scale_mode: str = "residual_rms",
    ising_accumulator_eta_floor: float = 0.0,
    ising_fixed_spin_pins: int = 1,
    ising_h_clip_ratio: float | None = None,
    ising_quant_field_correction: bool = False,
    compute_profile_scale_mode: str = "actual",
    weight_decay: float = 1e-4,
):
    if mode == "ising":
        configure_binary_layers_for_ising(
            model,
            enabled=True,
            scale_grad=compute_profile_scale_mode != "frozen_scale_control",
        )
        ising_solver = PBitCUDAIsingMachine(
            num_sweeps=ising_sweeps,
            beta_init=ising_beta_init,
            beta_final=ising_beta_final,
            beta_schedule=ising_beta_sweep_schedule,
            update_prob=ising_update_prob,
            update_mode=ising_update_mode,
        )
        ising_optimizer = DynamicTargetQUBOOptimizer(
            model=model,
            ising_solver=ising_solver,
            eta=ising_eta,
            gamma=ising_gamma,
            target_ema_decay=ising_target_ema_decay,
            target_rms_floor=ising_target_rms_floor,
            target_step_rms_max=ising_target_step_rms_max,
            stage_wise=ising_stage_wise,
            force_scale_mode=ising_force_scale_mode,
            diagnostics=ising_diagnostics,
            diagnostics_interval=ising_diagnostics_interval,
            int_mac_diagnostics=ising_int_mac_diagnostics,
            int_mac_diagnostics_interval=ising_int_mac_diagnostics_interval,
            int_mac_force_multiplier=ising_int_mac_force_multiplier,
            int_mac_beta_multiplier=ising_int_mac_beta_multiplier,
            coupling_quant_method=ising_coupling_quant_method,
            coupling_quant_bits=ising_coupling_quant_bits,
            accumulator_bits=ising_accumulator_bits,
            accumulator_mu=ising_accumulator_mu,
            accumulator_deadzone=ising_accumulator_deadzone,
            residual_scale_mode=ising_residual_scale_mode,
            residual_alpha=ising_residual_alpha,
            accumulator_scale_mode=ising_accumulator_scale_mode,
            accumulator_eta_floor=ising_accumulator_eta_floor,
            fixed_spin_pins=ising_fixed_spin_pins,
            h_clip_ratio=ising_h_clip_ratio,
            quant_field_correction=ising_quant_field_correction,
        )
        return _adamw_excluding(model, iter_binary_weight_parameters(model), lr, weight_decay), ising_optimizer

    configure_binary_layers_for_ising(model, enabled=False, scale_grad=True)
    return _adamw_excluding(model, iter_binary_scale_parameters(model), lr, weight_decay), None


def build_criterion(label_smoothing: float = 0.0) -> nn.Module:
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def load_toml_config(config_path: str) -> dict:
    with Path(config_path).open("rb") as handle:
        data = tomllib.load(handle)

    training = data.get("training", {})
    if not isinstance(training, dict):
        raise ValueError("The [training] section must be a table.")
    return training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trainingaccelerate",
        description="Modern CLI for Ising-accelerated BNN training and evaluation.",
    )
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Train a model.")
    _add_train_arguments(train_parser)

    test_parser = subparsers.add_parser("test", help="Evaluate a saved checkpoint.")
    test_parser.add_argument("--checkpoint_path", required=True, help="Checkpoint generated by the train command.")
    test_parser.add_argument("--dataset", choices=["mnist", "cifar10"], default=None, help="Override dataset from checkpoint.")
    test_parser.add_argument(
        "--model_variant",
        choices=MODEL_VARIANTS,
        default=None,
        help="Override model variant from checkpoint.",
    )
    test_parser.add_argument("--batch_size", type=int, default=128, help="Evaluation batch size.")
    test_parser.add_argument("--data_dir", type=str, default="./data", help="Dataset cache directory.")
    test_parser.add_argument("--num_workers", type=int, default=2, help="Number of dataloader workers.")
    _add_compile_arguments(test_parser)

    plot_parser = subparsers.add_parser("plot", help="Plot training histories.")
    plot_parser.add_argument("--files", nargs="+", required=True, help="JSON history files.")
    plot_parser.add_argument("--labels", nargs="+", required=True, help="Labels for every history file.")
    plot_parser.add_argument("--output", type=str, default="outputs/plots/comparison.png", help="Output image path.")

    tune_parser = subparsers.add_parser("tune", help="Run a lightweight parameter search.")
    tune_parser.add_argument("--output", type=str, default="outputs/tuning/tuning_results.json", help="Result JSON path.")
    tune_parser.add_argument("--data_dir", type=str, default="./data", help="Dataset cache directory.")
    tune_parser.add_argument("--batch_size", type=int, default=64, help="Batch size for tuning.")
    tune_parser.add_argument("--num_workers", type=int, default=2, help="Number of dataloader workers.")

    return parser


def _add_train_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None, help="Optional TOML config file. Reads values from [training].")
    parser.add_argument("--experiment_name", type=str, default=argparse.SUPPRESS, help="Optional experiment name. Outputs go to outputs/runs/<experiment_name>/")
    parser.add_argument("--mode", type=str, default=argparse.SUPPRESS, choices=["classic", "ising"], help="Training mode.")
    parser.add_argument("--model_variant", type=str, default=argparse.SUPPRESS, choices=MODEL_VARIANTS, help="Model architecture variant.")
    parser.add_argument("--epochs", type=int, default=argparse.SUPPRESS, help="Number of epochs.")
    parser.add_argument("--batch_size", type=int, default=argparse.SUPPRESS, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=argparse.SUPPRESS, help="Optional manual learning rate.")
    parser.add_argument("--dataset", type=str, default=argparse.SUPPRESS, choices=["mnist", "cifar10"], help="Dataset name.")
    parser.add_argument("--data_dir", type=str, default=argparse.SUPPRESS, help="Dataset cache directory.")
    parser.add_argument("--num_workers", type=int, default=argparse.SUPPRESS, help="Number of dataloader workers.")
    parser.add_argument("--drop_last_train", type=_optional_bool, default=argparse.SUPPRESS, help="Drop the final partial training batch.")
    parser.add_argument("--seed", type=int, default=argparse.SUPPRESS, help="Optional random seed for Python, NumPy, Torch, and CUDA.")
    parser.add_argument("--history_path", type=str, default=argparse.SUPPRESS, help="Optional JSON path for history.")
    parser.add_argument("--checkpoint_path", type=str, default=argparse.SUPPRESS, help="Optional checkpoint output path.")
    parser.add_argument("--resume_from", type=str, default=argparse.SUPPRESS, help="Resume training from an existing checkpoint.")
    parser.add_argument("--ema_decay", type=_optional_float, default=argparse.SUPPRESS, help="EMA target decay. Use 'none' to disable EMA evaluation.")
    parser.add_argument("--weight_decay", type=float, default=argparse.SUPPRESS, help="AdamW weight decay.")
    parser.add_argument("--stem_dropout", type=float, default=argparse.SUPPRESS, help="MNIST stem dropout probability.")
    parser.add_argument("--head_dropout", type=float, default=argparse.SUPPRESS, help="MNIST head dropout probability.")
    parser.add_argument("--label_smoothing", type=float, default=argparse.SUPPRESS, help="Cross-entropy label smoothing.")
    parser.add_argument("--ising_sweeps", type=int, default=argparse.SUPPRESS, help="Number of sweeps for the Ising solver.")
    parser.add_argument("--ising_beta_init", type=float, default=argparse.SUPPRESS, help="Initial beta for annealing.")
    parser.add_argument("--ising_beta_final", type=float, default=argparse.SUPPRESS, help="Final beta for annealing.")
    parser.add_argument("--ising_beta_sweep_schedule", type=str, default=argparse.SUPPRESS, choices=["linear", "cosine"], help="Beta schedule within each Ising solve.")
    parser.add_argument("--ising_beta_init_schedule", type=str, default=argparse.SUPPRESS, choices=["constant", "linear_epoch", "cosine_epoch"], help="Schedule for the initial beta across epochs.")
    parser.add_argument("--ising_beta_init_end", type=float, default=argparse.SUPPRESS, help="Final beta_init value for linear_epoch scheduling.")
    parser.add_argument("--ising_update_prob", type=float, default=argparse.SUPPRESS, help="P-bit update probability.")
    parser.add_argument(
        "--ising_update_mode",
        type=str,
        default=argparse.SUPPRESS,
        choices=["probabilistic", "even_odd", "checkerboard"],
        help="P-bit update mask mode.",
    )
    parser.add_argument("--ising_step_interval", type=int, default=argparse.SUPPRESS, help="Run the Ising optimizer every N train batches. Default/1 means every batch.")
    parser.add_argument("--ising_eta", type=float, default=argparse.SUPPRESS, help="Target propagation learning rate.")
    parser.add_argument("--ising_gamma", type=float, default=argparse.SUPPRESS, help="Layer-normalized Hamming trust-region strength.")
    parser.add_argument("--ising_target_ema_decay", type=float, default=argparse.SUPPRESS, help="Per-output-channel target-gradient EMA decay.")
    parser.add_argument("--ising_target_rms_floor", type=float, default=argparse.SUPPRESS, help="Minimum per-output-channel target-gradient RMS divisor.")
    parser.add_argument("--ising_target_step_rms_max", type=float, default=argparse.SUPPRESS, help="Maximum per-output-channel target-step RMS.")
    parser.add_argument("--ising_stage_wise", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS, help="Alternate Ising updates across top-level binary stages.")
    parser.add_argument("--ising_eta_schedule", type=str, default=argparse.SUPPRESS, choices=["legacy_decay", "constant", "lr_ratio"], help="Schedule for Ising eta.")
    parser.add_argument(
        "--ising_force_scale_mode",
        type=str,
        default=argparse.SUPPRESS,
        choices=["theoretical_bound", "sqrt_fan_in", "ema_force_rms", "none", "batch_rms"],
        help="Force scaling mode applied inside the p-bit tanh.",
    )
    parser.add_argument("--ising_diagnostics", action="store_true", default=argparse.SUPPRESS, help="Record compact per-layer Ising solver diagnostics in history.")
    parser.add_argument("--ising_diagnostics_interval", type=int, default=argparse.SUPPRESS, help="Collect Ising diagnostics every N optimizer steps.")
    parser.add_argument("--ising_int_mac_diagnostics", action="store_true", default=argparse.SUPPRESS, help="Record integer-domain Ising MAC distributions before quant scale, force scale, beta, and tanh.")
    parser.add_argument("--ising_int_mac_diagnostics_interval", type=int, default=argparse.SUPPRESS, help="Collect integer MAC diagnostics every N optimizer steps.")
    parser.add_argument("--ising_int_mac_force_multiplier", type=float, default=argparse.SUPPRESS, help="Integer diagnostic force multiplier applied to MAC values. Use -1.0 to fold the factor 2 into beta.")
    parser.add_argument("--ising_int_mac_beta_multiplier", type=float, default=argparse.SUPPRESS, help="Multiplier applied to beta when reconstructing diagnostic probability histograms.")
    parser.add_argument(
        "--ising_coupling_quant_method",
        type=str,
        default=argparse.SUPPRESS,
        choices=[
            "none",
            "int_sym_augmented",
            "int_sym_stochastic_augmented",
            "int_affine_augmented",
            "log2_sym_augmented",
            "fp8_e4m3",
            "fp8_e5m2",
        ],
        help="Whole-J_aug quantization method used by the Ising solver.",
    )
    parser.add_argument("--ising_coupling_quant_bits", type=int, default=argparse.SUPPRESS, choices=[4, 6, 8], help="Whole-J_aug quantization bit width.")
    parser.add_argument("--ising_accumulator_bits", type=int, default=argparse.SUPPRESS, choices=[0, 4], help="Signed residual-vote accumulator bit width. Use 0 to disable or 4 to enable.")
    parser.add_argument("--ising_accumulator_mu", type=float, default=argparse.SUPPRESS, help="Accumulator field strength multiplier.")
    parser.add_argument("--ising_accumulator_deadzone", type=float, default=argparse.SUPPRESS, help="Residual deadzone as a fraction of per-output residual RMS.")
    parser.add_argument(
        "--ising_residual_scale_mode",
        type=str,
        default=argparse.SUPPRESS,
        choices=["none", "curvature_aligned", "curvature_aligned_diag"],
        help="How the local gradient residual is scaled relative to quadratic curvature J_diag.",
    )
    parser.add_argument("--ising_residual_alpha", type=float, default=argparse.SUPPRESS, help="Curvature-aligned residual field coefficient.")
    parser.add_argument(
        "--ising_accumulator_scale_mode",
        type=str,
        default=argparse.SUPPRESS,
        choices=["residual_rms", "curvature_aligned"],
        help="Scaling domain for the 4-bit accumulator field.",
    )
    parser.add_argument("--ising_accumulator_eta_floor", type=float, default=argparse.SUPPRESS, help="Minimum floor in [0, 1] on accumulator eta annealing factor to avoid late-epoch hard freeze.")
    parser.add_argument("--ising_fixed_spin_pins", type=_positive_int, default=argparse.SUPPRESS, help="Number of fixed +1 spin columns sharing H/(2*m) in whole-J_aug.")
    parser.add_argument("--ising_h_clip_ratio", type=_optional_float, default=argparse.SUPPRESS, help="Optional outlier clamp ratio on H relative to sqrt(N)*J_diag.")
    parser.add_argument("--ising_quant_field_correction", action="store_true", default=argparse.SUPPRESS, help="Enable quantization-consistent field correction with balanced split-pin INT8 rounding in whole-J_aug.")
    parser.add_argument("--ising_freeze_binary_control", action="store_true", default=argparse.SUPPRESS, help="Keep binary weights frozen at initialization (continuous-only lower-bound control).")
    parser.add_argument("--ising_loss_diagnostics", action="store_true", default=argparse.SUPPRESS, help="Sample isolated current- and next-batch loss deltas for Ising updates.")
    parser.add_argument("--ising_loss_diagnostics_interval", type=_positive_int, default=argparse.SUPPRESS, help="Sample Ising update loss every N actual Ising optimizer steps.")
    parser.add_argument("--compute_profile", action="store_true", default=argparse.SUPPRESS, help="Record compute/timing proxy metrics in history.")
    parser.add_argument("--compute_profile_interval", type=int, default=argparse.SUPPRESS, help="Record compute profile every N batches.")
    parser.add_argument("--compute_profile_scale_mode", type=str, default=argparse.SUPPRESS, choices=["actual", "frozen_scale_control"], help="Keep current Ising scale-gradient semantics or run frozen-scale compute control.")
    _add_compile_arguments(parser)


def _add_compile_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--compile_model", action="store_true", default=argparse.SUPPRESS, help="Use torch.compile for model forward passes.")
    parser.add_argument("--compile_backend", type=str, default=argparse.SUPPRESS, help="torch.compile backend, e.g. inductor.")
    parser.add_argument("--compile_mode", type=_optional_string, default=argparse.SUPPRESS, help="torch.compile mode, or none.")
    parser.add_argument("--compile_fullgraph", action="store_true", default=argparse.SUPPRESS, help="Require full graph compilation.")
    parser.add_argument(
        "--compile_dynamic",
        type=_optional_bool,
        default=argparse.SUPPRESS,
        help="torch.compile dynamic option. Auto/none defaults to dynamic shape compilation in this project.",
    )


def _train_config_from_namespace(args: argparse.Namespace):
    from training import TrainConfig

    train_fields = tuple(TrainConfig.__dataclass_fields__)
    config_values = {}
    if args.config:
        config_values.update(load_toml_config(args.config))

    cli_values = {
        field: getattr(args, field)
        for field in train_fields
        if hasattr(args, field)
    }

    for key, value in cli_values.items():
        if value is not None:
            config_values[key] = value

    return TrainConfig(**config_values)


def _optional_float(value: str) -> float | None:
    if value.lower() in {"none", "null", "off"}:
        return None
    return float(value)


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "ising_loss_diagnostics_interval must be a positive integer"
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            "ising_loss_diagnostics_interval must be a positive integer"
        )
    return parsed


def _optional_string(value: str) -> str | None:
    if value.lower() in {"none", "null", "off"}:
        return None
    return value


def _optional_bool(value: str) -> bool | None:
    normalized = value.lower()
    if normalized in {"none", "null", "auto"}:
        return None
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError("Expected one of true, false, none.")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command is None:
        build_parser().print_help()
        return 0

    if args.command == "train":
        from training import run_training

        run_training(_train_config_from_namespace(args))
        return 0

    if args.command == "test":
        from training import TestConfig, run_evaluation

        run_evaluation(
            TestConfig(
                checkpoint_path=args.checkpoint_path,
                dataset=args.dataset,
                model_variant=args.model_variant,
                batch_size=args.batch_size,
                data_dir=args.data_dir,
                num_workers=args.num_workers,
                compile_model=getattr(args, "compile_model", False),
                compile_backend=getattr(args, "compile_backend", "inductor"),
                compile_mode=getattr(args, "compile_mode", None),
                compile_fullgraph=getattr(args, "compile_fullgraph", False),
                compile_dynamic=getattr(args, "compile_dynamic", None),
            )
        )
        return 0

    if args.command == "plot":
        from tools.plotting import plot_histories

        plot_histories(args.files, args.labels, args.output)
        return 0

    if args.command == "tune":
        from tools.tuning import run_tuning

        run_tuning(output_path=args.output, data_dir=args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers)
        return 0

    raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

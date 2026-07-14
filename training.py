from __future__ import annotations

import itertools
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from copy import deepcopy
from typing import Callable, Mapping

import numpy as np
import torch
from torch.optim import lr_scheduler
from tqdm import tqdm

from data_pipeline import build_dataloaders, build_test_loader
from main import build_criterion, build_model, build_optimizers, learning_rate_details, resolve_model_variant
from models.bnn import BinaryConv2d, BinaryLinear, configure_binary_layers_for_ising
from training_diagnostics import LossDeltaTracker, apply_snapshot, isolated_loss
from training_state import (
    atomic_torch_save,
    atomic_write_json,
    capture_dataloader_state,
    capture_rng_state,
    restore_dataloader_state,
    restore_rng_state,
    trajectory_fingerprint,
    validate_dataloader_state,
    validate_rng_state,
)


def _progress_kwargs(*, leave: bool = False) -> dict:
    return {
        "leave": leave,
        "dynamic_ncols": True,
        "ascii": True,
        "mininterval": 2.0,
        "maxinterval": 5.0,
        "disable": not sys.stderr.isatty(),
    }


def _log(message: str) -> None:
    print(message, flush=True)


class _PhaseTimer:
    """Accumulate phase timings without synchronizing the CUDA pipeline."""

    def __init__(self, device: torch.device):
        self.device = device
        self._seconds = {}
        self._cuda_events = []

    def start(self, phase: str):
        if self.device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return phase, event
        return phase, time.perf_counter()

    def stop(self, token) -> None:
        phase, start = token
        if self.device.type == "cuda":
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._cuda_events.append((phase, start, end))
            return
        self._seconds[phase] = self._seconds.get(phase, 0.0) + (time.perf_counter() - start)

    def resolve(self) -> dict[str, float]:
        if self._cuda_events:
            torch.cuda.synchronize(self.device)
            for phase, start, end in self._cuda_events:
                seconds = start.elapsed_time(end) / 1000.0
                self._seconds[phase] = self._seconds.get(phase, 0.0) + seconds
            self._cuda_events.clear()
        return dict(self._seconds)


class _ComputeProfiler:
    def __init__(self, model, *, mode: str, scale_mode: str, interval: int):
        self.mode = mode
        self.scale_mode = scale_mode
        self.interval = max(1, int(interval))
        self.active = False
        self.current_batch_index = 0
        self.epoch = {}
        self.handles = []
        for name, module in model.named_modules():
            if isinstance(module, (BinaryConv2d, BinaryLinear)):
                self.handles.append(module.register_forward_hook(self._hook(name)))

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def begin_epoch(self) -> None:
        self.epoch = {}

    def begin_batch(self, batch_index: int) -> None:
        self.current_batch_index = batch_index
        self.active = batch_index % self.interval == 0

    def end_batch(self) -> None:
        self.active = False

    def _hook(self, name):
        def hook(module, inputs, output):
            if not self.active:
                return
            x = inputs[0]
            if isinstance(module, BinaryConv2d):
                B = int(x.shape[0])
                K = int(module.out_channels)
                kernel_h, kernel_w = module.kernel_size
                D = int((module.in_channels // module.groups) * kernel_h * kernel_w)
                L = int(output.shape[2] * output.shape[3])
                layer_type = "BinaryConv2d"
            elif isinstance(module, BinaryLinear):
                B = int(x.shape[0])
                K = int(module.out_features)
                D = int(module.in_features)
                L = 1
                layer_type = "BinaryLinear"
            else:
                return
            forward_mac = B * L * K * D
            backward_input_mac = forward_mac
            if self.mode == "ising" and self.scale_mode == "frozen_scale_control":
                effective_weight_grad_required = False
                effective_weight_grad_mac = 0
            else:
                # Classic and actual Ising both build an effective weight requiring
                # gradient: classic via STE shadow weights, Ising via learnable scale.
                effective_weight_grad_required = True
                effective_weight_grad_mac = forward_mac
            binary_weight_elements = K * D
            payload = self.epoch.setdefault(
                name,
                {
                    "layer_type": layer_type,
                    "count": 0,
                    "B": B,
                    "L": L,
                    "D": D,
                    "K": K,
                    "forward_mac": 0.0,
                    "backward_input_mac": 0.0,
                    "effective_weight_grad_mac": 0.0,
                    "binary_weight_adamw_element_ops": 0.0,
                    "binary_weight_adamw_skipped_element_ops": 0.0,
                    "effective_weight_grad_required": effective_weight_grad_required,
                },
            )
            payload["count"] += 1
            payload["forward_mac"] += float(forward_mac)
            payload["backward_input_mac"] += float(backward_input_mac)
            payload["effective_weight_grad_mac"] += float(effective_weight_grad_mac)
            if self.mode == "classic":
                payload["binary_weight_adamw_element_ops"] += float(binary_weight_elements)
            elif self.mode == "ising":
                payload["binary_weight_adamw_skipped_element_ops"] += float(binary_weight_elements)
            payload["effective_weight_grad_required"] = (
                payload["effective_weight_grad_required"] or effective_weight_grad_required
            )
        dynamo = getattr(torch, "_dynamo", None)
        if dynamo is not None and hasattr(dynamo, "disable"):
            return dynamo.disable(hook)
        return hook

    def summary(self) -> dict | None:
        if not self.epoch:
            return None
        layers = {}
        totals = {
            "forward_mac": 0.0,
            "backward_input_mac": 0.0,
            "effective_weight_grad_mac": 0.0,
            "autograd_backward_mac_proxy": 0.0,
            "binary_weight_adamw_element_ops": 0.0,
            "binary_weight_adamw_skipped_element_ops": 0.0,
        }
        effective_weight_grad_required = False
        for name, payload in self.epoch.items():
            count = max(payload["count"], 1)
            layer_payload = dict(payload)
            layer_payload["forward_mac_per_profiled_batch"] = payload["forward_mac"] / count
            layer_payload["backward_input_mac_per_profiled_batch"] = payload["backward_input_mac"] / count
            layer_payload["effective_weight_grad_mac_per_profiled_batch"] = payload["effective_weight_grad_mac"] / count
            layer_payload["autograd_backward_mac_proxy_per_profiled_batch"] = (
                layer_payload["backward_input_mac_per_profiled_batch"]
                + layer_payload["effective_weight_grad_mac_per_profiled_batch"]
            )
            layers[name] = layer_payload
            totals["forward_mac"] += payload["forward_mac"]
            totals["backward_input_mac"] += payload["backward_input_mac"]
            totals["effective_weight_grad_mac"] += payload["effective_weight_grad_mac"]
            totals["binary_weight_adamw_element_ops"] += payload["binary_weight_adamw_element_ops"]
            totals["binary_weight_adamw_skipped_element_ops"] += payload["binary_weight_adamw_skipped_element_ops"]
            effective_weight_grad_required = effective_weight_grad_required or payload["effective_weight_grad_required"]
        totals["autograd_backward_mac_proxy"] = totals["backward_input_mac"] + totals["effective_weight_grad_mac"]
        return {
            "enabled": True,
            "interval": self.interval,
            "mode": self.mode,
            "scale_mode": self.scale_mode,
            "effective_weight_grad_required": effective_weight_grad_required,
            "layers": layers,
            "totals": totals,
        }


@dataclass
class TrainConfig:
    experiment_name: str | None = None
    mode: str = "ising"
    dataset: str = "mnist"
    model_variant: str = "mnist_tiny_cnn"
    epochs: int = 5
    batch_size: int = 128
    lr: float | None = None
    data_dir: str = "./data"
    num_workers: int = 2
    drop_last_train: bool = True
    seed: int | None = None
    history_path: str | None = None
    checkpoint_path: str | None = None
    status_path: str | None = None
    resume_from: str | None = None
    ema_decay: float | None = None
    weight_decay: float = 1e-4
    stem_dropout: float = 0.08
    head_dropout: float = 0.2
    label_smoothing: float = 0.0
    ising_sweeps: int = 300
    ising_beta_init: float = 0.1
    ising_beta_final: float = 5.0
    ising_beta_sweep_schedule: str = "cosine"
    ising_beta_init_schedule: str = "constant"
    ising_beta_init_end: float | None = None
    ising_update_prob: float = 0.3
    ising_update_mode: str = "probabilistic"
    ising_step_interval: int | None = None
    ising_eta: float = 0.4
    ising_gamma: float = 0.0
    ising_target_ema_decay: float = 0.99
    ising_target_rms_floor: float = 1e-8
    ising_target_step_rms_max: float | None = 0.25
    ising_stage_wise: bool = True
    ising_eta_schedule: str = "lr_ratio"
    ising_force_scale_mode: str = "theoretical_bound"
    ising_diagnostics: bool = False
    ising_diagnostics_interval: int = 1
    ising_int_mac_diagnostics: bool = False
    ising_int_mac_diagnostics_interval: int = 1
    ising_int_mac_force_multiplier: float = -2.0
    ising_int_mac_beta_multiplier: float = 1.0
    ising_coupling_quant_method: str = "none"
    ising_coupling_quant_bits: int = 8
    ising_accumulator_bits: int = 0
    ising_accumulator_mu: float = 0.25
    ising_accumulator_deadzone: float = 0.25
    ising_loss_diagnostics: bool = False
    ising_loss_diagnostics_interval: int = 1
    compute_profile: bool = False
    compute_profile_interval: int = 1
    compute_profile_scale_mode: str = "actual"
    compile_model: bool = False
    compile_backend: str = "inductor"
    compile_mode: str | None = None
    compile_fullgraph: bool = False
    compile_dynamic: bool | None = None
    max_train_batches_per_epoch: int | None = None
    max_test_batches: int | None = None


@dataclass
class TestConfig:
    checkpoint_path: str
    dataset: str | None = None
    model_variant: str | None = None
    batch_size: int = 128
    data_dir: str = "./data"
    num_workers: int = 2
    compile_model: bool = False
    compile_backend: str = "inductor"
    compile_mode: str | None = None
    compile_fullgraph: bool = False
    compile_dynamic: bool | None = None


def default_history_path(config: TrainConfig) -> str:
    return _run_path(config, "history.json", "history", ".json")


def default_checkpoint_path(config: TrainConfig) -> str:
    return _run_path(config, "checkpoint.pt", "checkpoints", ".pt")


def default_latest_checkpoint_path(config: TrainConfig) -> str:
    return _run_path(config, "checkpoint_latest.pt", "checkpoints", "_latest.pt")


def default_best_checkpoint_path(config: TrainConfig) -> str:
    return _run_path(config, "checkpoint_best.pt", "checkpoints", "_best.pt")


def _run_path(config: TrainConfig, run_name: str, folder: str, suffix: str) -> str:
    if config.experiment_name:
        return f"outputs/runs/{config.experiment_name}/{run_name}"
    return f"outputs/{folder}/{config.dataset}_{config.mode}{suffix}"


def alias_checkpoint_paths(config: TrainConfig, checkpoint_path: str) -> tuple[str, str]:
    source = Path(checkpoint_path)
    if checkpoint_path == default_checkpoint_path(config):
        return default_latest_checkpoint_path(config), default_best_checkpoint_path(config)
    return (
        str(source.with_name(f"{source.stem}_latest{source.suffix}")),
        str(source.with_name(f"{source.stem}_best{source.suffix}")),
    )


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_random_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_model(model, data_loader, device, *, max_batches: int | None = None) -> float:
    model.eval()
    correct = 0
    total = 0
    progress = tqdm(data_loader, desc="[Test]", **_progress_kwargs(leave=False))
    with torch.no_grad():
        for batch_index, (data, target) in enumerate(progress):
            if max_batches is not None and batch_index >= max_batches:
                break
            data = data.to(device)
            target = target.to(device)
            output = model(data)
            predictions = output.argmax(dim=1, keepdim=True)
            correct += predictions.eq(target.view_as(predictions)).sum().item()
            total += target.size(0)
            progress.set_postfix(Acc=f"{100.0 * correct / total:.2f}%")
    return 100.0 * correct / total if total else 0.0


def _build_ema_model(model, decay: float | None):
    if decay is None:
        return None
    ema_model = deepcopy(model)
    ema_model.eval()
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)
    return ema_model


def _update_ema_model(ema_model, model, decay: float | None) -> None:
    if ema_model is None or decay is None:
        return
    with torch.no_grad():
        ema_parameters = dict(ema_model.named_parameters())
        model_parameters = dict(model.named_parameters())
        for key, ema_tensor in ema_parameters.items():
            model_tensor = model_parameters[key].detach()
            ema_tensor.mul_(decay).add_(model_tensor, alpha=1.0 - decay)

        ema_buffers = dict(ema_model.named_buffers())
        model_buffers = dict(model.named_buffers())
        for key, ema_tensor in ema_buffers.items():
            ema_tensor.copy_(model_buffers[key].detach())


def _compute_ema_decay(target_decay: float | None, update_step: int) -> float | None:
    if target_decay is None:
        return None
    warmup_decay = (1.0 + update_step) / (10.0 + update_step)
    return min(target_decay, warmup_decay)


def _memory_stats(device: torch.device) -> dict:
    if device.type != "cuda":
        return {
            "peak_memory_allocated_mb": 0.0,
            "peak_memory_reserved_mb": 0.0,
            "device_total_memory_mb": 0.0,
        }
    mb = 1024 ** 2
    return {
        "peak_memory_allocated_mb": round(torch.cuda.max_memory_allocated(device) / mb, 2),
        "peak_memory_reserved_mb": round(torch.cuda.max_memory_reserved(device) / mb, 2),
        "device_total_memory_mb": round(
            torch.cuda.get_device_properties(device).total_memory / mb,
            2,
        ),
    }


def _effective_compile_dynamic(config) -> bool | None:
    dynamic = getattr(config, "compile_dynamic", None)
    if dynamic is None:
        return True
    return dynamic


def _configure_torch_compile_for_project() -> list[str]:
    changes = []
    try:
        if torch.get_float32_matmul_precision() != "high":
            torch.set_float32_matmul_precision("high")
            changes.append("float32_matmul_precision=high")
    except Exception as exc:
        _log(
            "WARNING: could not adjust torch float32 matmul precision "
            f"({type(exc).__name__}: {exc})."
        )

    dynamo = getattr(torch, "_dynamo", None)
    dynamo_config = getattr(dynamo, "config", None)
    inductor = getattr(torch, "_inductor", None)
    inductor_config = getattr(inductor, "config", None)

    if inductor_config is not None and sys.platform == "win32":
        try:
            if getattr(inductor_config.cpp, "vec_isa_ok", None) is not False:
                inductor_config.cpp.vec_isa_ok = False
                changes.append("inductor.cpp.vec_isa_ok=False")
        except Exception as exc:
            _log(
                "WARNING: could not adjust torch._inductor "
                f"cpp.vec_isa_ok ({type(exc).__name__}: {exc})."
            )
        try:
            if getattr(inductor_config, "disable_cpp_codegen", None) is not True:
                inductor_config.disable_cpp_codegen = True
                changes.append("inductor.disable_cpp_codegen=True")
        except Exception as exc:
            _log(
                "WARNING: could not adjust torch._inductor "
                f"disable_cpp_codegen ({type(exc).__name__}: {exc})."
            )

    if dynamo_config is not None:
        dynamic_shape_settings = {
            "force_parameter_static_shapes": False,
            "force_nn_module_property_static_shapes": False,
        }
        for name, target_value in dynamic_shape_settings.items():
            if not hasattr(dynamo_config, name):
                continue
            try:
                if getattr(dynamo_config, name) != target_value:
                    setattr(dynamo_config, name, target_value)
                    changes.append(f"{name}={target_value}")
            except Exception as exc:
                _log(
                    "WARNING: could not adjust torch._dynamo "
                    f"{name} ({type(exc).__name__}: {exc})."
                )

        if hasattr(dynamo_config, "cache_size_limit"):
            try:
                if dynamo_config.cache_size_limit < 64:
                    dynamo_config.cache_size_limit = 64
                    changes.append("cache_size_limit=64")
            except Exception as exc:
                _log(
                    "WARNING: could not adjust torch._dynamo "
                    f"cache_size_limit ({type(exc).__name__}: {exc})."
                )
    return changes


def _compile_model_if_requested(model, config) -> tuple[object, bool]:
    if not getattr(config, "compile_model", False):
        return model, False
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is unavailable, but compile_model=True was requested.")
    effective_dynamic = _effective_compile_dynamic(config)
    compile_changes = _configure_torch_compile_for_project()
    try:
        compiled_model = torch.compile(
            model,
            backend=config.compile_backend,
            mode=config.compile_mode,
            fullgraph=config.compile_fullgraph,
            dynamic=effective_dynamic,
        )
    except Exception as exc:
        raise RuntimeError(
            f"torch.compile setup failed with compile_model=True ({type(exc).__name__}: {exc})."
        ) from exc
    if compile_changes:
        _log("torch.compile project settings: " + ", ".join(compile_changes))
    _log(
        "torch.compile enabled: "
        f"backend={config.compile_backend} "
        f"mode={config.compile_mode} "
        f"fullgraph={config.compile_fullgraph} "
        f"dynamic={effective_dynamic} "
        f"requested_dynamic={config.compile_dynamic}"
    )
    return compiled_model, True


def _ising_hooks_have_backward_data(ising_optimizer) -> bool:
    if ising_optimizer is None:
        return True
    return any(
        "X" in record and "Z" in record and "dZ" in record
        for record in ising_optimizer.record.values()
    )


def _forward_backward(forward_model, criterion, data, target):
    output = forward_model(data)
    loss = criterion(output, target)
    loss.backward()
    return output, loss


def _update_ising_eta(ising_optimizer, schedule: str, initial_eta: float, initial_lr: float, next_lr: float) -> None:
    if ising_optimizer is None:
        return
    match schedule:
        case "legacy_decay":
            ising_optimizer.eta *= 0.92
        case "lr_ratio":
            if initial_lr <= 0:
                raise ValueError("initial_lr must be positive for lr_ratio Ising eta scheduling")
            ising_optimizer.eta = initial_eta * (next_lr / initial_lr)
        case "constant":
            ising_optimizer.eta = initial_eta
        case _:
            raise ValueError(f"Unsupported ising_eta_schedule: {schedule}")


def _resolve_ising_beta_init(config: TrainConfig, absolute_epoch: int) -> float | None:
    if config.mode != "ising":
        return None
    match config.ising_beta_init_schedule:
        case "constant":
            return config.ising_beta_init
        case "linear_epoch":
            beta_end = config.ising_beta_init if config.ising_beta_init_end is None else config.ising_beta_init_end
            progress = absolute_epoch / max(config.epochs - 1, 1)
            return config.ising_beta_init + (beta_end - config.ising_beta_init) * progress
        case "cosine_epoch":
            beta_end = config.ising_beta_init if config.ising_beta_init_end is None else config.ising_beta_init_end
            progress = absolute_epoch / max(config.epochs - 1, 1)
            return config.ising_beta_init + (beta_end - config.ising_beta_init) * math.sin(0.5 * math.pi * progress)
        case _:
            raise ValueError(f"Unsupported ising_beta_init_schedule: {config.ising_beta_init_schedule}")


def _update_ising_beta_schedule(ising_optimizer, config: TrainConfig, absolute_epoch: int) -> float | None:
    if ising_optimizer is None:
        return None
    ising_optimizer.schedule_epoch = absolute_epoch
    beta_init = _resolve_ising_beta_init(config, absolute_epoch)
    if beta_init is None:
        return None
    solver = ising_optimizer.ising_solver
    if hasattr(solver, "set_beta_schedule"):
        solver.set_beta_schedule(
            beta_init=beta_init,
            beta_final=config.ising_beta_final,
            beta_schedule=config.ising_beta_sweep_schedule,
        )
    else:
        solver.beta_init = beta_init
        solver.beta_final = config.ising_beta_final
        if config.ising_beta_sweep_schedule == "linear":
            solver._betas = torch.linspace(solver.beta_init, solver.beta_final, solver.num_sweeps, device=solver.device)
        elif config.ising_beta_sweep_schedule == "cosine":
            progress = torch.linspace(0.0, 1.0, solver.num_sweeps, device=solver.device)
            solver._betas = solver.beta_init + (solver.beta_final - solver.beta_init) * (
                torch.sin(0.5 * torch.pi * progress)
            )
        else:
            raise ValueError(f"Unsupported ising_beta_sweep_schedule: {config.ising_beta_sweep_schedule}")
    return beta_init


def _epoch_history(
    *,
    epoch: int,
    avg_loss: float,
    raw_test_acc: float,
    ema_test_acc: float | None,
    best_test_acc: float,
    current_lr: float,
    current_ising_eta: float | None,
    current_ising_beta_init: float | None,
    current_ising_layer_force_scales: dict | None,
    current_ising_state: dict | None,
    current_ising_diagnostics: dict | None,
    current_ising_int_mac_diagnostics: dict | None,
    current_ising_quantization_stats: dict | None,
    current_ising_compute_stats: dict | None,
    current_ising_update_loss: dict | None,
    compute_profile_summary: dict | None,
    config: TrainConfig,
    compile_active: bool,
    train_batches_per_epoch: int,
    measured_train_batches: int,
    epoch_duration_sec: float,
    forward_total_sec: float,
    backward_total_sec: float,
    adam_step_total_sec: float,
    ising_step_count: int,
    ising_step_total_sec: float,
    device: torch.device,
) -> dict:
    ising_ratio = ising_step_total_sec / epoch_duration_sec if epoch_duration_sec > 0 else 0.0
    return {
        "epoch": epoch,
        "model_variant": config.model_variant,
        "seed": config.seed,
        "train_loss": avg_loss,
        "test_acc": raw_test_acc,
        "raw_test_acc": raw_test_acc,
        "ema_test_acc": ema_test_acc,
        "best_test_acc_so_far": best_test_acc,
        "lr": current_lr,
        "drop_last_train": config.drop_last_train,
        "train_batches_per_epoch": train_batches_per_epoch,
        "measured_train_batches": measured_train_batches,
        "max_train_batches_per_epoch": config.max_train_batches_per_epoch,
        "max_test_batches": config.max_test_batches,
        "ising_eta": current_ising_eta,
        "ising_eta_schedule": config.ising_eta_schedule if config.mode == "ising" else None,
        "ising_gamma": config.ising_gamma if config.mode == "ising" else None,
        "ising_gamma_scale_mode": "residual_rms" if config.mode == "ising" else None,
        "ising_target_ema_decay": config.ising_target_ema_decay if config.mode == "ising" else None,
        "ising_target_rms_floor": config.ising_target_rms_floor if config.mode == "ising" else None,
        "ising_target_step_rms_max": config.ising_target_step_rms_max if config.mode == "ising" else None,
        "ising_stage_wise": config.ising_stage_wise if config.mode == "ising" else None,
        "ising_beta_init_current": current_ising_beta_init,
        "ising_beta_init_schedule": config.ising_beta_init_schedule if config.mode == "ising" else None,
        "ising_beta_init_end": config.ising_beta_init_end if config.mode == "ising" else None,
        "ising_beta_final": config.ising_beta_final if config.mode == "ising" else None,
        "ising_beta_sweep_schedule": config.ising_beta_sweep_schedule if config.mode == "ising" else None,
        "ising_update_prob": config.ising_update_prob if config.mode == "ising" else None,
        "acceptance_probability": config.ising_update_prob if config.mode == "ising" else None,
        "ising_update_mode": config.ising_update_mode if config.mode == "ising" else None,
        "ising_step_interval": config.ising_step_interval if config.mode == "ising" else None,
        "ising_force_scale_mode": config.ising_force_scale_mode if config.mode == "ising" else None,
        "ising_coupling_quant_method": config.ising_coupling_quant_method if config.mode == "ising" else None,
        "ising_coupling_quant_bits": config.ising_coupling_quant_bits if config.mode == "ising" else None,
        "ising_accumulator_bits": config.ising_accumulator_bits if config.mode == "ising" else None,
        "ising_accumulator_mu": config.ising_accumulator_mu if config.mode == "ising" else None,
        "ising_accumulator_deadzone": config.ising_accumulator_deadzone if config.mode == "ising" else None,
        "ising_loss_diagnostics": config.ising_loss_diagnostics if config.mode == "ising" else None,
        "ising_loss_diagnostics_interval": config.ising_loss_diagnostics_interval if config.mode == "ising" else None,
        "ising_update_loss": current_ising_update_loss,
        "ising_layer_force_scales": current_ising_layer_force_scales,
        "ising_optimizer_state": current_ising_state,
        "ising_diagnostics_enabled": config.ising_diagnostics if config.mode == "ising" else None,
        "ising_diagnostics_interval": config.ising_diagnostics_interval if config.mode == "ising" else None,
        "ising_diagnostics": current_ising_diagnostics,
        "ising_int_mac_diagnostics_enabled": config.ising_int_mac_diagnostics if config.mode == "ising" else None,
        "ising_int_mac_diagnostics_interval": config.ising_int_mac_diagnostics_interval if config.mode == "ising" else None,
        "ising_int_mac_force_multiplier": config.ising_int_mac_force_multiplier if config.mode == "ising" else None,
        "ising_int_mac_beta_multiplier": config.ising_int_mac_beta_multiplier if config.mode == "ising" else None,
        "ising_int_mac_diagnostics": current_ising_int_mac_diagnostics,
        "ising_quantization_stats": current_ising_quantization_stats,
        "ising_compute_stats": current_ising_compute_stats,
        "ising_step_count": ising_step_count,
        "ising_step_total_sec": round(ising_step_total_sec, 4),
        "ising_step_avg_sec": round(ising_step_total_sec / ising_step_count, 6) if ising_step_count else 0.0,
        "ising_step_time_ratio": round(ising_ratio, 6),
        "compute_profile_enabled": config.compute_profile,
        "compute_profile_interval": config.compute_profile_interval,
        "compute_profile_scale_mode": config.compute_profile_scale_mode,
        "compute_profile": compute_profile_summary,
        "forward_total_sec": round(forward_total_sec, 4),
        "backward_total_sec": round(backward_total_sec, 4),
        "adam_step_total_sec": round(adam_step_total_sec, 4),
        "compile_model": config.compile_model,
        "compile_active": compile_active,
        "compile_backend": config.compile_backend if config.compile_model else None,
        "compile_mode": config.compile_mode if config.compile_model else None,
        "compile_fullgraph": config.compile_fullgraph if config.compile_model else None,
        "compile_dynamic": config.compile_dynamic if config.compile_model else None,
        "compile_dynamic_effective": _effective_compile_dynamic(config) if config.compile_model else None,
        "ema_decay": config.ema_decay,
        "epoch_duration_sec": round(epoch_duration_sec, 4),
        **_memory_stats(device),
    }


def _save_history(history: list[dict], history_path: str) -> None:
    atomic_write_json(history_path, history)


def _save_status(payload: dict, status_path: str | None) -> None:
    if not status_path:
        return
    atomic_write_json(status_path, payload)


def _save_checkpoint(
    payload: dict,
    checkpoint_path: str,
) -> None:
    atomic_torch_save(checkpoint_path, payload)


_REQUIRED_CHECKPOINT_KEYS = {
    "schema_version",
    "trajectory_fingerprint",
    "next_epoch",
    "model_state_dict",
    "best_model_state_dict",
    "best_test_acc",
    "adam_state_dict",
    "scheduler_state_dict",
    "ising_state_dict",
    "ema_state_dict",
    "ema_update_step",
    "loss_diagnostic_step_index",
    "rng_state",
    "dataloader_state",
    "history",
    "config",
}

_EVALUATION_ARTIFACT_TYPE = "evaluation_only"
_EVALUATION_ARTIFACT_SCHEMA_VERSION = 1


def _validate_checkpoint_header(checkpoint, fingerprint: dict, target_epochs: int) -> int:
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Resume checkpoint must contain a mapping")
    if type(checkpoint.get("schema_version")) is not int or checkpoint.get("schema_version") != 2:
        raise ValueError("Resume checkpoint schema_version must be 2")
    missing = _REQUIRED_CHECKPOINT_KEYS - set(checkpoint)
    if missing:
        raise ValueError(f"Resume checkpoint is missing checkpoint state: {sorted(missing)}")
    if checkpoint["trajectory_fingerprint"] != fingerprint:
        raise ValueError("Resume checkpoint trajectory fingerprint does not match the requested training trajectory")
    next_epoch = checkpoint["next_epoch"]
    if type(next_epoch) is not int or not 0 <= next_epoch <= target_epochs:
        raise ValueError("Resume checkpoint next_epoch is outside the requested total target")
    history = checkpoint["history"]
    if not isinstance(history, list) or len(history) != next_epoch:
        raise ValueError("Resume checkpoint history length must equal next_epoch")
    for key in ("ema_update_step", "loss_diagnostic_step_index"):
        value = checkpoint[key]
        if type(value) is not int or value < 0:
            raise ValueError(f"Resume checkpoint {key} must be a non-negative integer")
    return next_epoch


def _validate_nonempty_training_trajectory(config: TrainConfig, train_loader) -> None:
    if type(config.epochs) is not int or config.epochs <= 0:
        raise ValueError("Training configuration would process zero training batches")
    available_batches = len(train_loader)
    if type(available_batches) is not int or available_batches <= 0:
        raise ValueError("Training loader would process zero training batches per epoch")
    max_batches = config.max_train_batches_per_epoch
    if max_batches is not None and (type(max_batches) is not int or max_batches <= 0):
        raise ValueError("Training configuration would process zero training batches per epoch")


def _validate_loss_diagnostic_interval(config: TrainConfig) -> None:
    interval = config.ising_loss_diagnostics_interval
    if type(interval) is not int or interval <= 0:
        raise ValueError(
            "ising_loss_diagnostics_interval must be a positive integer"
        )


def _effective_train_batches(loader, max_batches) -> int:
    available_batches = len(loader)
    if max_batches is None:
        return available_batches
    return min(available_batches, max_batches)


def _iter_training_batches(loader, max_batches):
    return itertools.islice(loader, _effective_train_batches(loader, max_batches))


def _loss_diagnostic_eligible(
    step_index: int,
    batch_index: int,
    effective_batches: int,
    interval: int,
) -> bool:
    return step_index % interval == 0 and batch_index < effective_batches - 1


def _validate_model_state(model, state, *, name: str) -> None:
    expected = model.state_dict()
    if not isinstance(state, Mapping) or set(state) != set(expected):
        raise RuntimeError(f"{name} state_dict keys do not match the requested model architecture")
    for key, expected_tensor in expected.items():
        value = state[key]
        if not isinstance(value, torch.Tensor) or value.shape != expected_tensor.shape:
            raise RuntimeError(
                f"{name} state_dict tensor shape for {key!r} must be "
                f"{tuple(expected_tensor.shape)}"
            )
        if value.dtype != expected_tensor.dtype:
            raise ValueError(
                f"{name} state_dict dtype for {key!r} must be "
                f"{expected_tensor.dtype}, got {value.dtype}"
            )


def _validate_adam_state(adam_optimizer, state, *, next_epoch: int) -> None:
    if not isinstance(state, Mapping) or set(state) != {"state", "param_groups"}:
        raise ValueError("AdamW state must contain exact state and param_groups sections")
    saved_groups = state["param_groups"]
    saved_parameter_states = state["state"]
    current_state = adam_optimizer.state_dict()
    current_groups = current_state["param_groups"]
    live_groups = adam_optimizer.param_groups
    if not isinstance(saved_groups, list) or len(saved_groups) != len(current_groups):
        raise ValueError("AdamW param_groups do not match the receiving optimizer")
    if not isinstance(saved_parameter_states, Mapping):
        raise ValueError("AdamW parameter state must be a mapping")

    parameter_by_saved_id = {}
    for group_index, (saved_group, current_group, live_group) in enumerate(
        zip(saved_groups, current_groups, live_groups, strict=True)
    ):
        if not isinstance(saved_group, Mapping) or set(saved_group) != set(current_group):
            raise ValueError(f"AdamW param_groups[{group_index}] keys do not match")
        saved_ids = saved_group["params"]
        live_parameters = live_group["params"]
        if (
            not isinstance(saved_ids, list)
            or len(saved_ids) != len(live_parameters)
            or any(type(identifier) is not int for identifier in saved_ids)
        ):
            raise ValueError(f"AdamW param_groups[{group_index}] parameter layout does not match")
        for key, current_value in current_group.items():
            if key in {"params", "lr"}:
                continue
            if type(saved_group[key]) is not type(current_value) or saved_group[key] != current_value:
                raise ValueError(f"AdamW param_groups[{group_index}][{key!r}] does not match")
        learning_rate = saved_group["lr"]
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not math.isfinite(learning_rate):
            raise ValueError(f"AdamW param_groups[{group_index}] lr must be finite")
        for saved_id, parameter in zip(saved_ids, live_parameters, strict=True):
            if saved_id in parameter_by_saved_id:
                raise ValueError(f"AdamW duplicate parameter id {saved_id}")
            parameter_by_saved_id[saved_id] = parameter

    saved_state_ids = set(saved_parameter_states)
    if any(type(identifier) is not int for identifier in saved_state_ids):
        raise ValueError("AdamW parameter state ids must be integers")
    if not saved_state_ids <= set(parameter_by_saved_id):
        raise ValueError("AdamW parameter state contains unknown parameter ids")
    if next_epoch > 0 and saved_state_ids != set(parameter_by_saved_id):
        raise ValueError("AdamW parameter state must cover every receiving parameter")
    for parameter_id, parameter_state in saved_parameter_states.items():
        parameter = parameter_by_saved_id[parameter_id]
        group = next(
            group for group in saved_groups if parameter_id in group["params"]
        )
        expected_keys = {"step", "exp_avg", "exp_avg_sq"}
        if group["amsgrad"]:
            expected_keys.add("max_exp_avg_sq")
        if not isinstance(parameter_state, Mapping) or set(parameter_state) != expected_keys:
            raise ValueError(f"AdamW state[{parameter_id}] keys must be {sorted(expected_keys)}")
        step = parameter_state["step"]
        if (
            not isinstance(step, torch.Tensor)
            or step.numel() != 1
            or not step.is_floating_point()
            or not torch.isfinite(step).all().item()
            or step.item() < 0
        ):
            raise ValueError(f"AdamW state[{parameter_id}] step must be a finite scalar tensor")
        for moment_name in expected_keys - {"step"}:
            moment = parameter_state[moment_name]
            if not isinstance(moment, torch.Tensor) or moment.shape != parameter.shape:
                actual_shape = None if not isinstance(moment, torch.Tensor) else tuple(moment.shape)
                raise ValueError(
                    f"AdamW state[{parameter_id}] {moment_name} shape must be "
                    f"{tuple(parameter.shape)}, got {actual_shape}"
                )
            if moment.dtype != parameter.dtype:
                raise ValueError(
                    f"AdamW state[{parameter_id}] {moment_name} dtype must be "
                    f"{parameter.dtype}, got {moment.dtype}"
                )


def _validate_scheduler_state(scheduler, state, *, next_epoch: int, adam_state) -> None:
    expected = scheduler.state_dict()
    if not isinstance(state, Mapping) or set(state) != set(expected):
        raise ValueError("scheduler state keys do not match CosineAnnealingLR")
    for key in ("T_max", "eta_min", "base_lrs", "verbose"):
        if type(state[key]) is not type(expected[key]) or state[key] != expected[key]:
            raise ValueError(f"scheduler state {key!r} does not match the configured scheduler")
    if type(state["last_epoch"]) is not int or state["last_epoch"] != next_epoch:
        raise ValueError("scheduler state last_epoch must equal next_epoch")
    if type(state["_step_count"]) is not int or state["_step_count"] != next_epoch + 1:
        raise ValueError("scheduler state _step_count must equal next_epoch + 1")
    if type(state["_get_lr_called_within_step"]) is not bool:
        raise ValueError("scheduler state _get_lr_called_within_step must be boolean")
    last_lrs = state["_last_lr"]
    if (
        not isinstance(last_lrs, list)
        or len(last_lrs) != len(adam_state["param_groups"])
        or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in last_lrs)
    ):
        raise ValueError("scheduler state _last_lr must contain one finite value per param group")
    for group_index, (last_lr, group) in enumerate(
        zip(last_lrs, adam_state["param_groups"], strict=True)
    ):
        if group["lr"] != last_lr:
            raise ValueError(
                f"scheduler state _last_lr[{group_index}] must match AdamW param-group lr"
            )


def _validate_checkpoint_components(
    checkpoint,
    *,
    fingerprint,
    config,
    model,
    adam_optimizer,
    scheduler,
    ising_optimizer,
    ema_model,
    train_loader,
) -> int:
    next_epoch = _validate_checkpoint_header(checkpoint, fingerprint, config.epochs)
    _validate_model_state(model, checkpoint["model_state_dict"], name="model")
    _validate_model_state(model, checkpoint["best_model_state_dict"], name="best model")
    _validate_adam_state(adam_optimizer, checkpoint["adam_state_dict"], next_epoch=next_epoch)
    _validate_scheduler_state(
        scheduler,
        checkpoint["scheduler_state_dict"],
        next_epoch=next_epoch,
        adam_state=checkpoint["adam_state_dict"],
    )
    saved_ising_state = checkpoint["ising_state_dict"]
    if (ising_optimizer is None) != (saved_ising_state is None):
        raise ValueError("Resume checkpoint Ising optimizer presence does not match mode")
    if ising_optimizer is not None:
        ising_optimizer.validate_state_dict(saved_ising_state)
    saved_ema_state = checkpoint["ema_state_dict"]
    if (ema_model is None) != (saved_ema_state is None):
        raise ValueError("Resume checkpoint EMA presence does not match configuration")
    if ema_model is not None:
        _validate_model_state(ema_model, saved_ema_state, name="EMA")
    validate_dataloader_state(train_loader, checkpoint["dataloader_state"])
    validate_rng_state(checkpoint["rng_state"])
    return next_epoch


def _checkpoint_payload(
    *,
    config: TrainConfig,
    fingerprint: dict,
    next_epoch: int,
    model,
    best_model_state_dict,
    best_test_acc: float,
    adam_optimizer,
    scheduler,
    ising_optimizer,
    ema_model,
    ema_update_step: int,
    loss_diagnostic_step_index: int,
    train_loader,
    history: list[dict],
) -> dict:
    return {
        "schema_version": 2,
        "trajectory_fingerprint": fingerprint,
        "next_epoch": next_epoch,
        "model_state_dict": model.state_dict(),
        "best_model_state_dict": best_model_state_dict,
        "best_test_acc": best_test_acc,
        "adam_state_dict": adam_optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "ising_state_dict": None if ising_optimizer is None else ising_optimizer.state_dict(),
        "ema_state_dict": None if ema_model is None else ema_model.state_dict(),
        "ema_update_step": ema_update_step,
        "loss_diagnostic_step_index": loss_diagnostic_step_index,
        "rng_state": capture_rng_state(),
        "dataloader_state": capture_dataloader_state(train_loader),
        "history": history,
        "config": asdict(config),
        "dataset": config.dataset,
        "mode": config.mode,
    }


def _best_evaluation_artifact(
    *,
    config: TrainConfig,
    best_model_state_dict,
    best_test_acc: float,
) -> dict:
    return {
        "artifact_type": _EVALUATION_ARTIFACT_TYPE,
        "schema_version": _EVALUATION_ARTIFACT_SCHEMA_VERSION,
        "model_state_dict": best_model_state_dict,
        "dataset": config.dataset,
        "mode": config.mode,
        "config": asdict(config),
        "best_test_acc": best_test_acc,
    }


def run_training(
    config: TrainConfig,
    *,
    epoch_checkpoint_callback: Callable[[int, Path], None] | None = None,
) -> dict:
    _validate_loss_diagnostic_interval(config)
    config.dataset = config.dataset.lower()
    config.model_variant = resolve_model_variant(config.dataset, config.model_variant)
    fingerprint = trajectory_fingerprint(config)
    resume_checkpoint = None
    if config.resume_from:
        resume_checkpoint = torch.load(config.resume_from, map_location="cpu", weights_only=True)
        if (
            isinstance(resume_checkpoint, Mapping)
            and resume_checkpoint.get("artifact_type") == _EVALUATION_ARTIFACT_TYPE
        ):
            raise ValueError("evaluation-only checkpoint artifact is not resumable")
    _set_random_seed(config.seed)
    device = get_device()
    lr_info = learning_rate_details(config.dataset, config.mode, config.lr, batch_size=config.batch_size)
    learning_rate = lr_info["final_lr"]
    history_path = config.history_path or default_history_path(config)
    checkpoint_path = config.checkpoint_path or default_checkpoint_path(config)
    latest_checkpoint_path, best_checkpoint_path = alias_checkpoint_paths(config, checkpoint_path)
    train_loader, test_loader = build_dataloaders(
        dataset_name=config.dataset,
        batch_size=config.batch_size,
        data_dir=config.data_dir,
        num_workers=config.num_workers,
        drop_last_train=config.drop_last_train,
        seed=config.seed,
    )
    _validate_nonempty_training_trajectory(config, train_loader)
    model = build_model(
        config.dataset,
        device,
        stem_dropout=config.stem_dropout,
        head_dropout=config.head_dropout,
        model_variant=config.model_variant,
    )
    criterion = build_criterion(label_smoothing=config.label_smoothing)
    adam_optimizer, ising_optimizer = build_optimizers(
        model=model,
        mode=config.mode,
        lr=learning_rate,
        ising_sweeps=config.ising_sweeps,
        ising_beta_init=config.ising_beta_init,
        ising_beta_final=config.ising_beta_final,
        ising_beta_sweep_schedule=config.ising_beta_sweep_schedule,
        ising_update_prob=config.ising_update_prob,
        ising_update_mode=config.ising_update_mode,
        ising_eta=config.ising_eta,
        ising_gamma=config.ising_gamma,
        ising_target_ema_decay=config.ising_target_ema_decay,
        ising_target_rms_floor=config.ising_target_rms_floor,
        ising_target_step_rms_max=config.ising_target_step_rms_max,
        ising_stage_wise=config.ising_stage_wise,
        ising_force_scale_mode=config.ising_force_scale_mode,
        ising_diagnostics=config.ising_diagnostics,
        ising_diagnostics_interval=config.ising_diagnostics_interval,
        ising_int_mac_diagnostics=config.ising_int_mac_diagnostics,
        ising_int_mac_diagnostics_interval=config.ising_int_mac_diagnostics_interval,
        ising_int_mac_force_multiplier=config.ising_int_mac_force_multiplier,
        ising_int_mac_beta_multiplier=config.ising_int_mac_beta_multiplier,
        ising_coupling_quant_method=config.ising_coupling_quant_method,
        ising_coupling_quant_bits=config.ising_coupling_quant_bits,
        ising_accumulator_bits=config.ising_accumulator_bits,
        ising_accumulator_mu=config.ising_accumulator_mu,
        ising_accumulator_deadzone=config.ising_accumulator_deadzone,
        compute_profile_scale_mode=config.compute_profile_scale_mode,
        weight_decay=config.weight_decay,
    )
    forward_model, compile_active = _compile_model_if_requested(model, config)
    compute_profiler = _ComputeProfiler(
        model,
        mode=config.mode,
        scale_mode=config.compute_profile_scale_mode,
        interval=config.compute_profile_interval,
    ) if config.compute_profile else None
    ising_compile_hooks_verified = config.mode != "ising" or not compile_active
    scheduler = lr_scheduler.CosineAnnealingLR(adam_optimizer, T_max=config.epochs)
    initial_learning_rate = learning_rate
    initial_ising_eta = config.ising_eta
    ema_model = _build_ema_model(model, config.ema_decay)
    ema_update_step = 0
    loss_diagnostic_step_index = 0
    history: list[dict] = []
    best_test_acc = float("-inf")
    best_model_state_dict = deepcopy(model.state_dict())
    start_epoch = 0

    if resume_checkpoint is not None:
        start_epoch = _validate_checkpoint_components(
            resume_checkpoint,
            fingerprint=fingerprint,
            config=config,
            model=model,
            adam_optimizer=adam_optimizer,
            scheduler=scheduler,
            ising_optimizer=ising_optimizer,
            ema_model=ema_model,
            train_loader=train_loader,
        )
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        adam_optimizer.load_state_dict(resume_checkpoint["adam_state_dict"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        saved_ising_state = resume_checkpoint["ising_state_dict"]
        if ising_optimizer is not None:
            ising_optimizer.load_state_dict(saved_ising_state)
        saved_ema_state = resume_checkpoint["ema_state_dict"]
        if ema_model is not None:
            ema_model.load_state_dict(saved_ema_state)
        history = deepcopy(resume_checkpoint["history"])
        best_test_acc = resume_checkpoint["best_test_acc"]
        best_model_state_dict = deepcopy(resume_checkpoint["best_model_state_dict"])
        ema_update_step = resume_checkpoint["ema_update_step"]
        loss_diagnostic_step_index = resume_checkpoint["loss_diagnostic_step_index"]
        restore_dataloader_state(train_loader, resume_checkpoint["dataloader_state"])
        restore_rng_state(resume_checkpoint["rng_state"])
        _log(f"Resuming from checkpoint: {config.resume_from}")
        _log(f"Resumed epochs: {start_epoch}")

    _log(f"=== Starting Training in {config.mode.upper()} Mode ===")
    _log(f"Using device: {device}")
    _log(
        f"Dataset: {config.dataset} | Model: {config.model_variant} | "
        f"Batch Size: {config.batch_size} | LR: {learning_rate} | "
        f"drop_last_train={config.drop_last_train} | train_batches={len(train_loader)}"
    )
    _log(
        "Regularization: "
        f"weight_decay={config.weight_decay} "
        f"stem_dropout={config.stem_dropout} "
        f"head_dropout={config.head_dropout} "
        f"label_smoothing={config.label_smoothing} "
        f"ema_decay={config.ema_decay} "
        f"seed={config.seed}"
    )
    _log(
        "Compile: "
        f"requested={config.compile_model} "
        f"active={compile_active} "
        f"backend={config.compile_backend} "
        f"mode={config.compile_mode} "
        f"fullgraph={config.compile_fullgraph} "
        f"dynamic={_effective_compile_dynamic(config) if config.compile_model else None} "
        f"requested_dynamic={config.compile_dynamic}"
    )
    if config.mode == "ising":
        _log(
            "Ising solver: "
            "type=pbit "
            f"sweeps={config.ising_sweeps} "
            f"beta={config.ising_beta_init}->{config.ising_beta_final} "
            f"beta_sweep_schedule={config.ising_beta_sweep_schedule} "
            f"beta_init_schedule={config.ising_beta_init_schedule} "
            f"beta_init_end={config.ising_beta_init_end} "
            f"update_prob={config.ising_update_prob} "
            f"update_mode={config.ising_update_mode} "
            f"step_interval={config.ising_step_interval} "
            f"eta_initial={config.ising_eta} "
            f"eta_schedule={config.ising_eta_schedule} "
            f"gamma={config.ising_gamma} "
            "gamma_scale_mode=residual_rms "
            f"target_ema_decay={config.ising_target_ema_decay} "
            f"target_rms_floor={config.ising_target_rms_floor} "
            f"target_step_rms_max={config.ising_target_step_rms_max} "
            f"stage_wise={config.ising_stage_wise} "
            f"ising_update_frequency={'every_batch' if not config.ising_step_interval or config.ising_step_interval <= 1 else 'interval'} "
            f"force_scale_mode={config.ising_force_scale_mode} "
            "force_scale_formula=1/fan_in "
            f"diagnostics={config.ising_diagnostics} "
            f"diagnostics_interval={config.ising_diagnostics_interval} "
            f"int_mac_diagnostics={config.ising_int_mac_diagnostics} "
            f"int_mac_diagnostics_interval={config.ising_int_mac_diagnostics_interval} "
            f"int_mac_force_multiplier={config.ising_int_mac_force_multiplier} "
            f"int_mac_beta_multiplier={config.ising_int_mac_beta_multiplier} "
            f"coupling_quant={config.ising_coupling_quant_method}/"
            f"{config.ising_coupling_quant_bits}bit "
            f"accumulator_bits={config.ising_accumulator_bits} "
            f"accumulator_mu={config.ising_accumulator_mu} "
            f"accumulator_deadzone={config.ising_accumulator_deadzone} "
            "accumulator_formula=H_total-H=-gamma*residual_rms*W_old-mu*residual_rms*A/7 "
            f"loss_diagnostics={config.ising_loss_diagnostics} "
            f"loss_diagnostics_interval={config.ising_loss_diagnostics_interval} "
            f"compute_profile={config.compute_profile} "
            f"compute_profile_scale_mode={config.compute_profile_scale_mode}"
        )
    if lr_info["source"] == "explicit":
        _log(
            "LR source: explicit override "
            f"(dataset base={lr_info['base_lr']:.6f}, batch_scale={lr_info['batch_scale']:.4f}, final={lr_info['final_lr']:.6f})"
        )
    else:
        _log(
            "LR source: adaptive default "
            f"(dataset base={lr_info['base_lr']:.6f}, batch_scale={lr_info['batch_scale']:.4f}, final={lr_info['final_lr']:.6f})"
        )
    _save_status(
        {
            "stage": "running",
            "experiment_name": config.experiment_name,
            "mode": config.mode,
            "dataset": config.dataset,
            "model_variant": config.model_variant,
            "batch_size": config.batch_size,
            "drop_last_train": config.drop_last_train,
            "train_batches_per_epoch": len(train_loader),
            "ising_step_interval": config.ising_step_interval if config.mode == "ising" else None,
            "seed": config.seed,
            "epochs": config.epochs,
            "current_epoch": start_epoch,
            "best_test_acc_so_far": None if best_test_acc == float("-inf") else best_test_acc,
            "history_path": history_path,
            "checkpoint_path": checkpoint_path,
            "compile_requested": config.compile_model,
            "compile_active": compile_active,
            "compile_dynamic_effective": _effective_compile_dynamic(config) if config.compile_model else None,
        },
        config.status_path,
    )

    for epoch in range(start_epoch, config.epochs):
        epoch_start = time.perf_counter()
        current_ising_beta_init = _update_ising_beta_schedule(ising_optimizer, config, epoch)
        if ising_optimizer is not None and hasattr(ising_optimizer, "reset_diagnostics"):
            ising_optimizer.reset_diagnostics()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        if forward_model is not model and hasattr(forward_model, "train"):
            forward_model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        processed_batches = 0
        ising_step_count = 0
        loss_delta_tracker = LossDeltaTracker()
        pending_loss_snapshot = None
        phase_timer = _PhaseTimer(device)
        if compute_profiler is not None:
            compute_profiler.begin_epoch()
        current_lr = adam_optimizer.param_groups[0]["lr"]
        current_ising_eta = ising_optimizer.eta if ising_optimizer is not None else None
        effective_train_batches = _effective_train_batches(
            train_loader,
            config.max_train_batches_per_epoch,
        )
        progress = tqdm(
            _iter_training_batches(train_loader, config.max_train_batches_per_epoch),
            total=effective_train_batches,
            desc=f"Epoch {epoch + 1}/{config.epochs} [Train]",
            **_progress_kwargs(leave=False),
        )

        for batch_index, (data, target) in enumerate(progress):
            data = data.to(device)
            target = target.to(device)
            if pending_loss_snapshot is not None:
                new_loss = isolated_loss(model, criterion, data, target)
                apply_snapshot(model, pending_loss_snapshot, use_old=True)
                try:
                    old_loss = isolated_loss(model, criterion, data, target)
                finally:
                    apply_snapshot(model, pending_loss_snapshot, use_old=False)
                loss_delta_tracker.add_next(new_loss - old_loss)
                pending_loss_snapshot = None
            adam_optimizer.zero_grad()

            if compute_profiler is not None:
                compute_profiler.begin_batch(batch_index)
            forward_token = phase_timer.start("forward")
            output = forward_model(data)
            loss = criterion(output, target)
            phase_timer.stop(forward_token)

            backward_token = phase_timer.start("backward")
            loss.backward()
            phase_timer.stop(backward_token)
            if compute_profiler is not None:
                compute_profiler.end_batch()

            if compile_active and config.mode == "ising" and not ising_compile_hooks_verified:
                if _ising_hooks_have_backward_data(ising_optimizer):
                    ising_compile_hooks_verified = True
                else:
                    raise RuntimeError(
                        "torch.compile did not trigger Ising QUBO hooks; "
                        "strict compile mode forbids eager fallback."
                    )

            predictions = output.argmax(dim=1, keepdim=True)
            correct += predictions.eq(target.view_as(predictions)).sum().item()
            total += target.size(0)

            adam_token = phase_timer.start("adam")
            adam_optimizer.step()
            phase_timer.stop(adam_token)
            should_step_ising = (
                ising_optimizer is not None
                and (
                    config.ising_step_interval is None
                    or config.ising_step_interval <= 1
                    or batch_index % int(config.ising_step_interval) == 0
                )
            )
            if should_step_ising:
                loss_diagnostic_eligible = (
                    config.ising_loss_diagnostics
                    and _loss_diagnostic_eligible(
                        loss_diagnostic_step_index,
                        batch_index,
                        effective_train_batches,
                        config.ising_loss_diagnostics_interval,
                    )
                )
                pre_ising_loss = (
                    isolated_loss(model, criterion, data, target)
                    if loss_diagnostic_eligible
                    else None
                )
                ising_token = phase_timer.start("ising")
                changed_snapshot = ising_optimizer.step(
                    capture_weights=loss_diagnostic_eligible
                )
                phase_timer.stop(ising_token)
                ising_step_count += 1
                loss_diagnostic_step_index += 1
                if loss_diagnostic_eligible:
                    post_ising_loss = isolated_loss(model, criterion, data, target)
                    loss_delta_tracker.add_current(post_ising_loss - pre_ising_loss)
                    if changed_snapshot is not None:
                        pending_loss_snapshot = changed_snapshot
            ema_update_step += 1
            _update_ema_model(ema_model, model, _compute_ema_decay(config.ema_decay, ema_update_step))

            total_loss += loss.item()
            processed_batches += 1
            progress.set_postfix(
                LR=f"{current_lr:.5f}",
                Loss=f"{total_loss / max(processed_batches, 1):.4f}",
                Acc=f"{100.0 * correct / total:.2f}%",
            )

        assert pending_loss_snapshot is None
        scheduler.step()
        _update_ising_eta(
            ising_optimizer,
            config.ising_eta_schedule,
            initial_ising_eta,
            initial_learning_rate,
            adam_optimizer.param_groups[0]["lr"],
        )

        phase_totals = phase_timer.resolve()
        forward_total_sec = phase_totals.get("forward", 0.0)
        backward_total_sec = phase_totals.get("backward", 0.0)
        adam_step_total_sec = phase_totals.get("adam", 0.0)
        ising_step_total_sec = phase_totals.get("ising", 0.0)
        avg_loss = total_loss / max(processed_batches, 1)
        raw_test_acc = evaluate_model(forward_model, test_loader, device, max_batches=config.max_test_batches)
        ema_test_acc = (
            evaluate_model(ema_model, test_loader, device, max_batches=config.max_test_batches)
            if ema_model is not None
            else None
        )
        current_ising_diagnostics = (
            ising_optimizer.flush_diagnostics()
            if ising_optimizer is not None and hasattr(ising_optimizer, "flush_diagnostics")
            else None
        )
        current_ising_int_mac_diagnostics = (
            ising_optimizer.flush_int_mac_diagnostics()
            if ising_optimizer is not None and hasattr(ising_optimizer, "flush_int_mac_diagnostics")
            else None
        )
        current_ising_quantization_stats = (
            ising_optimizer.flush_quantization_stats()
            if ising_optimizer is not None and hasattr(ising_optimizer, "flush_quantization_stats")
            else None
        )
        current_ising_compute_stats = (
            ising_optimizer.flush_compute_stats()
            if ising_optimizer is not None and hasattr(ising_optimizer, "flush_compute_stats")
            else None
        )
        compute_profile_summary = compute_profiler.summary() if compute_profiler is not None else None
        _log(
            f"Epoch {epoch + 1}/{config.epochs} - "
            f"Train Loss: {avg_loss:.4f} - Raw Test Accuracy: {raw_test_acc:.2f}%"
            + (f" - EMA Test Accuracy: {ema_test_acc:.2f}%" if ema_test_acc is not None else "")
        )

        history.append(_epoch_history(
            epoch=epoch + 1,
            avg_loss=avg_loss,
            raw_test_acc=raw_test_acc,
            ema_test_acc=ema_test_acc,
            best_test_acc=best_test_acc,
            current_lr=current_lr,
            current_ising_eta=current_ising_eta,
            current_ising_beta_init=current_ising_beta_init,
            current_ising_layer_force_scales=(
                dict(ising_optimizer.layer_force_scales) if ising_optimizer is not None else None
            ),
            current_ising_state=(
                ising_optimizer.state_summary()
                if ising_optimizer is not None and hasattr(ising_optimizer, "state_summary")
                else None
            ),
            current_ising_diagnostics=current_ising_diagnostics,
            current_ising_int_mac_diagnostics=current_ising_int_mac_diagnostics,
            current_ising_quantization_stats=current_ising_quantization_stats,
            current_ising_compute_stats=current_ising_compute_stats,
            current_ising_update_loss=(
                loss_delta_tracker.summary() if config.mode == "ising" else None
            ),
            compute_profile_summary=compute_profile_summary,
            config=config,
            compile_active=compile_active,
            train_batches_per_epoch=len(train_loader),
            measured_train_batches=processed_batches,
            epoch_duration_sec=time.perf_counter() - epoch_start,
            forward_total_sec=forward_total_sec,
            backward_total_sec=backward_total_sec,
            adam_step_total_sec=adam_step_total_sec,
            ising_step_count=ising_step_count,
            ising_step_total_sec=ising_step_total_sec,
            device=device,
        ))
        history[-1]["trajectory_fingerprint"] = fingerprint["sha256"]

        is_new_best = raw_test_acc > best_test_acc
        if is_new_best:
            best_test_acc = raw_test_acc
            best_model_state_dict = deepcopy(model.state_dict())
            history[-1]["best_test_acc_so_far"] = best_test_acc

        _save_history(history, history_path)
        _save_status(
            {
                "stage": "running",
                "experiment_name": config.experiment_name,
                "mode": config.mode,
                "dataset": config.dataset,
                "model_variant": config.model_variant,
                "batch_size": config.batch_size,
                "drop_last_train": config.drop_last_train,
                "train_batches_per_epoch": len(train_loader),
                "seed": config.seed,
                "epochs": config.epochs,
                "current_epoch": epoch + 1,
                "latest_epoch": history[-1],
                "best_test_acc_so_far": best_test_acc,
                "history_path": history_path,
                "checkpoint_path": checkpoint_path,
                "compile_requested": config.compile_model,
                "compile_active": compile_active,
                "compile_dynamic_effective": _effective_compile_dynamic(config) if config.compile_model else None,
            },
            config.status_path,
        )

        checkpoint_payload = _checkpoint_payload(
            config=config,
            fingerprint=fingerprint,
            next_epoch=epoch + 1,
            model=model,
            best_model_state_dict=best_model_state_dict,
            best_test_acc=best_test_acc,
            adam_optimizer=adam_optimizer,
            scheduler=scheduler,
            ising_optimizer=ising_optimizer,
            ema_model=ema_model,
            ema_update_step=ema_update_step,
            loss_diagnostic_step_index=loss_diagnostic_step_index,
            train_loader=train_loader,
            history=history,
        )
        _save_checkpoint(checkpoint_payload, checkpoint_path)
        _save_checkpoint(checkpoint_payload, latest_checkpoint_path)
        if is_new_best:
            _save_checkpoint(
                _best_evaluation_artifact(
                    config=config,
                    best_model_state_dict=best_model_state_dict,
                    best_test_acc=best_test_acc,
                ),
                best_checkpoint_path,
            )
        _log(f"Checkpoint saved to {checkpoint_path}")
        if epoch_checkpoint_callback is not None:
            epoch_checkpoint_callback(epoch + 1, Path(checkpoint_path))

    completed_status = {
        "stage": "completed",
        "experiment_name": config.experiment_name,
        "mode": config.mode,
        "dataset": config.dataset,
        "model_variant": config.model_variant,
        "batch_size": config.batch_size,
        "drop_last_train": config.drop_last_train,
        "train_batches_per_epoch": len(train_loader),
        "ising_step_interval": config.ising_step_interval if config.mode == "ising" else None,
        "seed": config.seed,
        "epochs": config.epochs,
        "current_epoch": config.epochs,
        "final_test_acc": history[-1]["test_acc"] if history else None,
        "best_test_acc_so_far": best_test_acc if history else None,
        "history_path": history_path,
        "checkpoint_path": checkpoint_path,
        "latest_checkpoint_path": latest_checkpoint_path,
        "best_checkpoint_path": best_checkpoint_path,
        "compile_requested": config.compile_model,
        "compile_active": compile_active,
        "compile_dynamic_effective": _effective_compile_dynamic(config) if config.compile_model else None,
    }
    _save_history(history, history_path)
    _save_status(completed_status, config.status_path)
    completed_checkpoint = _checkpoint_payload(
        config=config,
        fingerprint=fingerprint,
        next_epoch=config.epochs,
        model=model,
        best_model_state_dict=best_model_state_dict,
        best_test_acc=best_test_acc,
        adam_optimizer=adam_optimizer,
        scheduler=scheduler,
        ising_optimizer=ising_optimizer,
        ema_model=ema_model,
        ema_update_step=ema_update_step,
        loss_diagnostic_step_index=loss_diagnostic_step_index,
        train_loader=train_loader,
        history=history,
    )
    best_checkpoint = _best_evaluation_artifact(
        config=config,
        best_model_state_dict=best_model_state_dict,
        best_test_acc=best_test_acc,
    )
    _save_checkpoint(completed_checkpoint, checkpoint_path)
    _save_checkpoint(completed_checkpoint, latest_checkpoint_path)
    _save_checkpoint(best_checkpoint, best_checkpoint_path)
    _log(f"History saved to {history_path}")
    _log(f"Checkpoint saved to {checkpoint_path}")
    _log(f"Latest checkpoint updated at {latest_checkpoint_path}")
    _log(f"Best checkpoint updated at {best_checkpoint_path}")
    if compute_profiler is not None:
        compute_profiler.close()

    return {
        "history": history,
        "final_test_acc": history[-1]["test_acc"] if history else None,
        "best_test_acc": best_test_acc if history else None,
        "device": str(device),
        "history_path": history_path,
        "checkpoint_path": checkpoint_path,
        "latest_checkpoint_path": latest_checkpoint_path,
        "best_checkpoint_path": best_checkpoint_path,
        "compile_active": compile_active,
        "compile_dynamic_effective": _effective_compile_dynamic(config) if config.compile_model else None,
    }


def run_evaluation(config: TestConfig) -> dict:
    device = get_device()
    checkpoint = torch.load(config.checkpoint_path, map_location=device)
    dataset = config.dataset or checkpoint["dataset"]
    checkpoint_config = checkpoint.get("config") or {}
    model_variant = resolve_model_variant(
        dataset,
        config.model_variant or checkpoint_config.get("model_variant", "mnist_tiny_cnn"),
    )
    test_loader = build_test_loader(
        dataset_name=dataset,
        batch_size=config.batch_size,
        data_dir=config.data_dir,
        num_workers=config.num_workers,
    )
    model = build_model(dataset, device, model_variant=model_variant)
    model.load_state_dict(checkpoint["model_state_dict"])
    if checkpoint.get("mode") == "ising":
        configure_binary_layers_for_ising(model, enabled=True)
    forward_model, compile_active = _compile_model_if_requested(model, config)
    test_acc = evaluate_model(forward_model, test_loader, device)
    _log(f"Checkpoint: {config.checkpoint_path}")
    _log(f"Dataset: {dataset}")
    _log(f"Model: {model_variant}")
    _log(f"Compile active: {compile_active}")
    _log(f"Accuracy: {test_acc:.2f}%")
    return {
        "checkpoint_path": config.checkpoint_path,
        "dataset": dataset,
        "model_variant": model_variant,
        "accuracy": test_acc,
        "device": str(device),
        "compile_active": compile_active,
    }

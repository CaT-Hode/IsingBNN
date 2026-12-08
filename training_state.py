from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


_FINGERPRINT_SCHEMA_VERSION = 1
_DATA_PIPELINE_VERSION = 1
_OPERATIONAL_CONFIG_FIELDS = {
    "experiment_name",
    "history_path",
    "checkpoint_path",
    "status_path",
    "resume_from",
}
_COMPAT_DEFAULT_CONFIG_FIELDS = {
    "ising_residual_scale_mode": "none",
    "ising_residual_alpha": 1.0,
    "ising_accumulator_scale_mode": "residual_rms",
    "ising_accumulator_eta_floor": 0.0,
    "ising_fixed_spin_pins": 1,
    "ising_h_clip_ratio": None,
    "ising_quant_field_correction": False,
    "ising_freeze_binary_control": False,
}


def capture_rng_state() -> dict[str, object]:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "state": numpy_state[1].tolist(),
            "position": int(numpy_state[2]),
            "has_gaussian": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else [],
    }


def _validate_torch_rng_tensor(value, expected, *, label: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{label} must be a tensor")
    if value.device.type != "cpu" or value.dtype != torch.uint8 or value.shape != expected.shape:
        raise ValueError(
            f"{label} must be a CPU uint8 tensor with shape {tuple(expected.shape)}"
        )


def validate_rng_state(state: Mapping[str, object]) -> None:
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    if not isinstance(state, Mapping) or set(state) != required:
        raise ValueError(f"RNG state keys must be exactly {sorted(required)}")
    try:
        random.Random().setstate(state["python"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid Python RNG state") from exc

    numpy_state = state["numpy"]
    if not isinstance(numpy_state, Mapping) or set(numpy_state) != {
        "bit_generator",
        "state",
        "position",
        "has_gaussian",
        "cached_gaussian",
    }:
        raise ValueError("Unsupported or incomplete NumPy RNG state")
    raw_numpy_values = numpy_state["state"]
    if (
        numpy_state["bit_generator"] != "MT19937"
        or not isinstance(raw_numpy_values, (list, tuple))
        or len(raw_numpy_values) != 624
        or any(
            type(value) is not int or not 0 <= value <= np.iinfo(np.uint32).max
            for value in raw_numpy_values
        )
        or type(numpy_state["position"]) is not int
        or not 0 <= numpy_state["position"] <= 624
        or type(numpy_state["has_gaussian"]) is not int
        or numpy_state["has_gaussian"] not in {0, 1}
        or isinstance(numpy_state["cached_gaussian"], bool)
        or not isinstance(numpy_state["cached_gaussian"], (int, float))
        or not math.isfinite(numpy_state["cached_gaussian"])
    ):
        raise ValueError("Invalid NumPy RNG state")
    validated_numpy_state = (
        numpy_state["bit_generator"],
        np.asarray(raw_numpy_values, dtype=np.uint32),
        numpy_state["position"],
        numpy_state["has_gaussian"],
        numpy_state["cached_gaussian"],
    )
    try:
        np.random.RandomState().set_state(validated_numpy_state)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid NumPy RNG state") from exc

    cpu_generator = torch.Generator(device="cpu")
    _validate_torch_rng_tensor(
        state["torch_cpu"],
        cpu_generator.get_state(),
        label="Torch CPU RNG state",
    )
    try:
        cpu_generator.set_state(state["torch_cpu"])
    except RuntimeError as exc:
        raise ValueError("Invalid Torch CPU RNG state") from exc

    cuda_states = state["torch_cuda"]
    if not isinstance(cuda_states, (list, tuple)):
        raise ValueError("Torch CUDA RNG state must be a list")
    expected_cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if len(cuda_states) != expected_cuda_count:
        raise ValueError(
            f"Torch CUDA RNG state count must be {expected_cuda_count}, got {len(cuda_states)}"
        )
    for device_index, cuda_state in enumerate(cuda_states):
        generator = torch.Generator(device=f"cuda:{device_index}")
        label = f"Torch CUDA RNG state[{device_index}]"
        _validate_torch_rng_tensor(cuda_state, generator.get_state(), label=label)
        try:
            generator.set_state(cuda_state)
        except RuntimeError as exc:
            raise ValueError(f"Invalid {label}") from exc


def restore_rng_state(state: Mapping[str, object]) -> None:
    validate_rng_state(state)
    numpy_state = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state(
        (
            numpy_state["bit_generator"],
            np.asarray(numpy_state["state"], dtype=np.uint32),
            numpy_state["position"],
            numpy_state["has_gaussian"],
            numpy_state["cached_gaussian"],
        )
    )
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _generator_state(generator) -> torch.Tensor | None:
    if generator is None:
        return None
    if not isinstance(generator, torch.Generator):
        raise TypeError(f"Expected torch.Generator, got {type(generator).__name__}")
    return generator.get_state().clone()


def _sampler_type(sampler) -> str:
    sampler_class = type(sampler)
    return f"{sampler_class.__module__}.{sampler_class.__qualname__}"


def capture_dataloader_state(loader) -> dict[str, object]:
    sampler = loader.sampler
    return {
        "schema_version": 1,
        "loader_generator_state": _generator_state(getattr(loader, "generator", None)),
        "sampler": {
            "type": _sampler_type(sampler),
            "generator_state": _generator_state(getattr(sampler, "generator", None)),
        },
    }


def _validate_generator_state(generator, saved_state, *, owner: str) -> None:
    if saved_state is None:
        if generator is not None:
            raise ValueError(f"{owner} generator presence does not match checkpoint")
        return
    if not isinstance(generator, torch.Generator):
        raise ValueError(f"{owner} is missing the checkpointed torch.Generator")
    expected = generator.get_state()
    if (
        not isinstance(saved_state, torch.Tensor)
        or saved_state.device.type != "cpu"
        or saved_state.dtype != torch.uint8
        or saved_state.shape != expected.shape
    ):
        raise ValueError(
            f"{owner} generator state must be a CPU uint8 tensor with shape {tuple(expected.shape)}"
        )
    temporary = torch.Generator(device=generator.device)
    try:
        temporary.set_state(saved_state)
    except RuntimeError as exc:
        raise ValueError(f"Invalid {owner} generator state") from exc


def validate_dataloader_state(loader, state: Mapping[str, object]) -> None:
    required = {"schema_version", "loader_generator_state", "sampler"}
    if (
        not isinstance(state, Mapping)
        or set(state) != required
        or type(state["schema_version"]) is not int
        or state["schema_version"] != 1
    ):
        raise ValueError("Unsupported or incomplete DataLoader state")
    sampler_state = state["sampler"]
    if not isinstance(sampler_state, Mapping) or set(sampler_state) != {"type", "generator_state"}:
        raise ValueError("Unsupported or incomplete sampler state")
    sampler = loader.sampler
    current_sampler_type = _sampler_type(sampler)
    if sampler_state["type"] != current_sampler_type:
        raise ValueError(
            f"Sampler type mismatch: checkpoint={sampler_state['type']!r}, current={current_sampler_type!r}"
        )
    loader_generator = getattr(loader, "generator", None)
    sampler_generator = getattr(sampler, "generator", None)
    _validate_generator_state(
        loader_generator,
        state["loader_generator_state"],
        owner="DataLoader",
    )
    _validate_generator_state(
        sampler_generator,
        sampler_state["generator_state"],
        owner="Sampler",
    )
    if (
        loader_generator is not None
        and loader_generator is sampler_generator
        and not torch.equal(
            state["loader_generator_state"],
            sampler_state["generator_state"],
        )
    ):
        raise ValueError("Shared DataLoader and sampler generator states must match")


def restore_dataloader_state(loader, state: Mapping[str, object]) -> None:
    validate_dataloader_state(loader, state)
    loader_generator = getattr(loader, "generator", None)
    sampler_generator = getattr(loader.sampler, "generator", None)
    if loader_generator is not None:
        loader_generator.set_state(state["loader_generator_state"])
    if sampler_generator is not None and sampler_generator is not loader_generator:
        sampler_generator.set_state(state["sampler"]["generator_state"])


def trajectory_fingerprint(config) -> dict[str, object]:
    config_payload = {
        key: value
        for key, value in asdict(config).items()
        if key not in _OPERATIONAL_CONFIG_FIELDS
        and not (
            key in _COMPAT_DEFAULT_CONFIG_FIELDS
            and value == _COMPAT_DEFAULT_CONFIG_FIELDS[key]
        )
    }
    payload = {
        "fingerprint_schema_version": _FINGERPRINT_SCHEMA_VERSION,
        "data_pipeline_version": _DATA_PIPELINE_VERSION,
        "train_config": config_payload,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {
        "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "payload": payload,
    }


def _temporary_path(path: Path) -> tuple[int, Path]:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    return descriptor, Path(temporary_name)


def atomic_write_json(path: str | Path, payload: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_path = _temporary_path(output_path)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def atomic_torch_save(path: str | Path, payload: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_path = _temporary_path(output_path)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def atomic_copy_file(source: str | Path, target: str | Path) -> None:
    source_path = Path(source)
    output_path = Path(target)
    if source_path.resolve() == output_path.resolve():
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_path = _temporary_path(output_path)
    try:
        with source_path.open("rb") as reader, os.fdopen(descriptor, "wb") as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


REQUIRED_CHECKPOINT_KEYS = {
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

EVALUATION_ARTIFACT_TYPE = "evaluation_only"
EVALUATION_ARTIFACT_SCHEMA_VERSION = 1


def validate_checkpoint_header(checkpoint, fingerprint: dict, target_epochs: int) -> int:
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Resume checkpoint must contain a mapping")
    if type(checkpoint.get("schema_version")) is not int or checkpoint.get("schema_version") != 2:
        raise ValueError("Resume checkpoint schema_version must be 2")
    missing = REQUIRED_CHECKPOINT_KEYS - set(checkpoint)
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


def validate_model_state(model, state, *, name: str) -> None:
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


def validate_adam_state(adam_optimizer, state, *, next_epoch: int) -> None:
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


def validate_scheduler_state(scheduler, state, *, next_epoch: int, adam_state) -> None:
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


def validate_checkpoint_components(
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
    next_epoch = validate_checkpoint_header(checkpoint, fingerprint, config.epochs)
    validate_model_state(model, checkpoint["model_state_dict"], name="model")
    validate_model_state(model, checkpoint["best_model_state_dict"], name="best model")
    validate_adam_state(adam_optimizer, checkpoint["adam_state_dict"], next_epoch=next_epoch)
    validate_scheduler_state(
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
        validate_model_state(ema_model, saved_ema_state, name="EMA")
    validate_dataloader_state(train_loader, checkpoint["dataloader_state"])
    validate_rng_state(checkpoint["rng_state"])
    return next_epoch


def build_checkpoint_payload(
    *,
    config,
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


def build_best_evaluation_artifact(
    *,
    config,
    best_model_state_dict,
    best_test_acc: float,
) -> dict:
    return {
        "artifact_type": EVALUATION_ARTIFACT_TYPE,
        "schema_version": EVALUATION_ARTIFACT_SCHEMA_VERSION,
        "model_state_dict": best_model_state_dict,
        "dataset": config.dataset,
        "mode": config.mode,
        "config": asdict(config),
        "best_test_acc": best_test_acc,
    }

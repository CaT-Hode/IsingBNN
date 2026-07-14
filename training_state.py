from __future__ import annotations

import hashlib
import json
import math
import os
import random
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

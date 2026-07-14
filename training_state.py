from __future__ import annotations

import hashlib
import json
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


def restore_rng_state(state: Mapping[str, object]) -> None:
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    if set(state) != required:
        raise ValueError(f"RNG state keys must be exactly {sorted(required)}")
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    if not isinstance(numpy_state, Mapping) or set(numpy_state) != {
        "bit_generator",
        "state",
        "position",
        "has_gaussian",
        "cached_gaussian",
    }:
        raise ValueError("Unsupported or incomplete NumPy RNG state")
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
    cuda_states = state["torch_cuda"]
    if cuda_states:
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint contains CUDA RNG state but CUDA is unavailable")
        torch.cuda.set_rng_state_all(cuda_states)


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


def _restore_generator_state(generator, saved_state, *, owner: str) -> None:
    if saved_state is None:
        if generator is not None:
            raise ValueError(f"{owner} generator presence does not match checkpoint")
        return
    if not isinstance(generator, torch.Generator):
        raise ValueError(f"{owner} is missing the checkpointed torch.Generator")
    generator.set_state(saved_state)


def restore_dataloader_state(loader, state: Mapping[str, object]) -> None:
    required = {"schema_version", "loader_generator_state", "sampler"}
    if set(state) != required or type(state["schema_version"]) is not int or state["schema_version"] != 1:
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
    _restore_generator_state(
        getattr(loader, "generator", None),
        state["loader_generator_state"],
        owner="DataLoader",
    )
    _restore_generator_state(
        getattr(sampler, "generator", None),
        sampler_state["generator_state"],
        owner="Sampler",
    )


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

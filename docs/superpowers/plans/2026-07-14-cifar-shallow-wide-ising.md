# CIFAR-10 Shallow-Wide Ising BNN Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and formally evaluate a parameter-matched shallow-wide CIFAR-10 BNN with a hardware-compatible signed 4-bit persistent Ising accumulator, targeting a matched Classic-minus-Ising final-accuracy gap of at most 8 pp while keeping Ising accuracy at or above 62.04%.

**Architecture:** `CIFARShallowWideBNN` preserves the existing three-stage model and stage-wise optimizer boundary while reducing the binary depth from eighteen to eight convolutions. `DynamicTargetQUBOOptimizer` owns the vectorized residual vote, signed 4-bit state, Hamming field, complete fixed-spin `J_aug`, whole-matrix quantization, and serializable optimizer state. Training-state and isolated-loss helpers are split from `training.py`, while a two-file study runner separates experiment orchestration from deterministic case/selection mathematics.

**Tech Stack:** Python 3.13, PyTorch/CUDA, torchvision, pytest, argparse, dataclasses, JSON/CSV, PowerShell.

## Global Constraints

- The new model is `CIFARShallowWideBNN` with widths `[32, 64, 112]`, blocks `[2, 1, 1]`, eight binary 3x3 convolutions, 269,568 binary weights, and 284,464 total parameters.
- The new total parameter count must remain within current BResNet20 +/-20%.
- Always construct the complete fixed-spin `J_aug`.
- Hardware cases apply one whole-`J_aug` symmetric INT8 quantization operation.
- Software-reference cases use the same complete `J_aug` with quantization disabled.
- Preserve stage-wise alternating updates and probabilistic parallel pSA.
- Do not add Metropolis, serial proposal acceptance, split J/H quantization, or a second accumulator decay path.
- The persistent state is one signed 4-bit value per binary weight, represented by `torch.int8` values in `[-7, 7]`.
- Changed binary weights reset their corresponding accumulator entries to zero; unchanged entries persist.
- Existing outputs under `outputs/modernized_ising_comparison/formal50/` and `outputs/ising_accuracy_a2/` are immutable.
- `epochs` is a total target epoch count; all eta, beta, and LR schedules use absolute epoch positions after resume.
- Run every Python command through `.venv\Scripts\python.exe`.
- Keep the user-owned untracked `scratch/` directory untouched.

---

## File Map

- Modify `models/bnn.py`: add the shallow-wide CIFAR-10 model.
- Modify `main.py`: model resolution, optimizer construction, and CLI controls.
- Modify `solver/hybrid_optimizer.py`: accumulator mathematics, update snapshots, diagnostics, and optimizer serialization.
- Modify `data_pipeline.py`: explicit training generator ownership for exact epoch-boundary resume.
- Modify `training.py`: total-target epochs, loss-diagnostic scheduling, full checkpoint integration, history, and logs.
- Create `training_state.py`: configuration fingerprints, RNG/dataloader capture, and atomic checkpoint/JSON persistence.
- Create `training_diagnostics.py`: RNG- and mode-preserving loss measurement and delayed next-batch accounting.
- Modify `pyproject.toml`: package the two new top-level modules.
- Modify `tests/test_factory.py`: shallow-wide factory and parameter-budget tests.
- Modify `tests/test_ising_binary_mode.py`: accumulator formula, reset, diagnostics, and complete-`J_aug` ordering tests.
- Create `tests/test_training_state.py`: optimizer round-trip and exact interrupted/resumed trajectory tests.
- Create `tests/test_training_diagnostics.py`: isolated current/next-batch loss tests.
- Modify `tests/test_cli.py`: CLI, total-target resume, history, and checkpoint schema tests.
- Create `tools/cifar_shallow_wide_study.py`: immutable case definitions, summaries, rankings, gates, and provenance validation.
- Create `tools/cifar_shallow_wide_experiments.py`: sequential phase execution and atomic result/failure output.
- Create `tests/test_cifar_shallow_wide_study.py`: exact phase matrices, ranking, gates, protection, and resume validation.
- Create `docs/CIFAR_Shallow_Wide_Ising_Report.md`: final evidence report after Phase 3.
- Update `.superpowers/sdd/progress.md`: local execution and review checkpoints; this file remains local if ignored by Git.

## Stable Interfaces

```python
# solver/hybrid_optimizer.py
@dataclass(frozen=True, slots=True)
class BinaryLayerUpdate:
    name: str
    old_weight: torch.Tensor
    new_weight: torch.Tensor

@dataclass(frozen=True, slots=True)
class BinaryUpdateSnapshot:
    stage: str
    layers: tuple[BinaryLayerUpdate, ...]

class DynamicTargetQUBOOptimizer:
    def step(self, *, capture_weights: bool = False) -> BinaryUpdateSnapshot | None: ...
    def state_dict(self) -> dict[str, object]: ...
    def load_state_dict(self, state: Mapping[str, object]) -> None: ...

# training.py
def run_training(
    config: TrainConfig,
    *,
    epoch_checkpoint_callback: Callable[[int, Path], None] | None = None,
) -> dict: ...

# tools/cifar_shallow_wide_study.py
@dataclass(frozen=True, slots=True)
class StudyCase: ...

def build_phase0_cases(*, epochs: int, seed: int) -> tuple[StudyCase, ...]: ...
def build_phase2_cases(selection: Mapping[str, object], *, epochs: int, seeds: tuple[int, ...]) -> tuple[StudyCase, ...]: ...
def build_phase3_cases(selection: Mapping[str, object], *, epochs: int, seeds: tuple[int, ...]) -> tuple[StudyCase, ...]: ...
```

### Task 1: Add the parameter-matched shallow-wide model

**Files:**
- Modify: `models/bnn.py:502-591`
- Modify: `main.py:8-113`
- Test: `tests/test_factory.py`

**Interfaces:**
- Add `CIFARShallowWideBNN(num_classes: int = 10)`.
- Add canonical model variant `cifar_shallow_wide` without changing the current CIFAR-10 default alias resolution to `bresnet20`.
- Preserve top-level module names `layer1`, `layer2`, and `layer3`.

- [ ] **Step 1: Write failing architecture and factory tests**

```python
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
```

- [ ] **Step 2: Verify the tests fail before implementation**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_factory.py -k "shallow_wide or default_and" -v
```

Expected: collection or assertion failure because the new variant and model do not exist.

- [ ] **Step 3: Implement the model and explicit factory branch**

```python
class CIFARShallowWideBNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_channels = 32
        self.conv1 = QuantizeINT8Conv2d(3, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.layer1 = self._make_layer(32, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, blocks=1, stride=2)
        self.layer3 = self._make_layer(112, blocks=1, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(112, num_classes, bias=False)

    def _make_layer(self, out_channels, blocks, stride):
        layers = [BNextBlock(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels
        layers.extend(BNextBlock(out_channels, out_channels, 1) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.bn1(self.conv1(x))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(self.flatten(self.pool(x)))
```

Add `cifar_shallow_wide` to `MODEL_VARIANTS`, return it unchanged in `resolve_model_variant`, and instantiate it only in the matching CIFAR branch.

- [ ] **Step 4: Verify the complete model/factory suite**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_factory.py -v
```

Expected: all factory tests pass; the old CIFAR default remains `BResNet20`.

- [ ] **Step 5: Commit**

```powershell
git add models/bnn.py main.py tests/test_factory.py
git commit -m "feat: add shallow-wide CIFAR BNN"
```

### Task 2: Implement signed 4-bit residual accumulation before complete augmentation

**Files:**
- Modify: `solver/hybrid_optimizer.py:18-153,538-948`
- Test: `tests/test_ising_binary_mode.py`

**Interfaces:**
- Constructor controls: `accumulator_bits: int = 0`, `accumulator_mu: float = 0.25`, `accumulator_deadzone: float = 0.25`.
- Allowed bits are exactly `0` and `4`.
- Add `_gradient_residual(J, H, W_old_bin) -> Tensor`.
- Add `_accumulate_votes(layer_name, residual) -> tuple[Tensor, Tensor, Tensor]` returning the updated `int8` state, ternary vote, and per-output residual RMS.
- Add `_apply_memory_fields(layer_name, J, H, W_old_bin) -> tuple[Tensor, Tensor, dict]`.
- Add `_reset_changed_accumulator(layer_name, old_weight, new_weight) -> float` returning reset rate.

- [ ] **Step 1: Write failing exact-mathematics tests**

```python
def test_four_bit_accumulator_votes_cancel_saturate_and_respect_deadzone():
    opt = DynamicTargetQUBOOptimizer(
        nn.Sequential(), _CaptureSolver(), accumulator_bits=4,
        accumulator_mu=0.25, accumulator_deadzone=0.25,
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
        nn.Sequential(), _CaptureSolver(), gamma=0.1,
        accumulator_bits=4, accumulator_mu=0.25, accumulator_deadzone=0.0,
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
        nn.Sequential(), _CaptureSolver(), accumulator_bits=4
    )
    opt._accumulators["layer"] = torch.tensor([[3, -2, 1]], dtype=torch.int8)
    rate = opt._reset_changed_accumulator(
        "layer", torch.tensor([[1.0, -1.0, 1.0]]), torch.tensor([[-1.0, -1.0, 1.0]])
    )
    assert opt._accumulators["layer"].tolist() == [[0, -2, 1]]
    assert rate == pytest.approx(1 / 3)
```

- [ ] **Step 2: Verify red**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_ising_binary_mode.py -k "accumulator" -v
```

Expected: failures for missing constructor arguments and helper methods.

- [ ] **Step 3: Implement validation and vectorized state updates**

```python
if accumulator_bits not in {0, 4}:
    raise ValueError("accumulator_bits must be 0 or 4")
if not math.isfinite(float(accumulator_mu)) or accumulator_mu < 0.0:
    raise ValueError("accumulator_mu must be finite and non-negative")
if not math.isfinite(float(accumulator_deadzone)) or not 0.0 <= accumulator_deadzone < 1.0:
    raise ValueError("accumulator_deadzone must be finite and in [0, 1)")

residual_rms = torch.sqrt(residual.detach().float().square().mean(dim=1, keepdim=True))
normalized = residual / residual_rms.clamp_min(torch.finfo(residual_rms.dtype).tiny)
vote = torch.where(
    normalized.abs() >= self.accumulator_deadzone,
    -torch.sign(normalized),
    torch.zeros_like(normalized),
).to(torch.int8)
state = self._accumulators.get(layer_name, torch.zeros_like(vote, dtype=torch.int8))
state = (state.to(torch.int16) + vote.to(torch.int16)).clamp(-7, 7).to(torch.int8)
self._accumulators[layer_name] = state
```

Compute `residual = H + 2(Jw)` exactly once, then apply both fields before `_quantize_couplings`. Disabled mode must return the same Hamming-adjusted `H` bit-for-bit as the current path.

- [ ] **Step 4: Add accumulator diagnostics without changing solver record counts**

Merge these scalar values into the same sampled diagnostic record that contains proposal and accepted Hamming metrics:

```python
{
    "accumulator_mean_abs": state.float().abs().mean(),
    "accumulator_saturation_rate": (state.abs() == 7).float().mean(),
    "accumulator_nonzero_vote_rate": (vote != 0).float().mean(),
    "accumulator_vote_sign_agreement": agreement,
    "accumulator_reset_rate": reset_rate,
}
```

The diagnostic merge must not increment `_diagnostic_epoch[layer]["count"]` twice for one solver call.

Extend `_record_compute_proxy` with `ising_j_aug_elements` and `ising_j_aug_logical_bytes`. `ising_j_aug_elements` is `K * (D + 1) ** 2`; logical bytes are one per element for whole-J_aug INT8 and four per element for the unquantized FP32 reference. The runner computes measured time per sweep from `ising_step_total_sec / (ising_step_count * sweeps)`.

- [ ] **Step 5: Prove complete `J_aug` ordering for disabled, INT8, and unquantized cases**

Extend the recording-solver test so its expected matrix is:

```python
H_total, _, _ = opt._apply_memory_fields("layer", J, H, old)
expected_complete = augment_couplings(J, H_total)
expected_solver_input = quantize_augmented_couplings(
    expected_complete, method=method, bits=8
).value
assert torch.allclose(solver.last_j_aug, expected_solver_input)
```

Parameterize `method` over `none` and `int_sym_augmented`, and assert that quantization statistics report zero element operations for `none` and exactly the complete augmented element count for INT8.

- [ ] **Step 6: Verify and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_ising_binary_mode.py -k "accumulator or hamming or augmented" -v
git add solver/hybrid_optimizer.py tests/test_ising_binary_mode.py
git commit -m "feat: add persistent four-bit Ising accumulator"
```

### Task 3: Make the complete Ising optimizer trajectory serializable

**Files:**
- Modify: `solver/hybrid_optimizer.py`
- Create: `tests/test_training_state.py`

**Interfaces:**
- Add `DynamicTargetQUBOOptimizer.state_dict() -> dict[str, object]` with schema version 1.
- Add `DynamicTargetQUBOOptimizer.load_state_dict(state) -> None` with strict configuration, layer-name, shape, and stage validation.
- Persist current eta, absolute schedule epoch, target second moments, accumulator tensors, stage index/counts, diagnostic indices, layer scale summaries, and pSA solver schedule controls.

- [ ] **Step 1: Write the failing round-trip test**

```python
class _StateSolver:
    def __init__(self):
        self.num_sweeps = 4
        self.beta_init = 1.0
        self.beta_final = 10.0
        self.beta_schedule = "cosine"
        self.update_prob = 0.5
        self.update_mode = "probabilistic"

    def set_beta_schedule(self, *, beta_init=None, beta_final=None, beta_schedule=None):
        if beta_init is not None:
            self.beta_init = beta_init
        if beta_final is not None:
            self.beta_final = beta_final
        if beta_schedule is not None:
            self.beta_schedule = beta_schedule

    def solve_batch(self, J_aug, init_states=None, **_kwargs):
        return init_states.clone()


def test_ising_optimizer_state_round_trip_restores_full_trajectory():
    model = nn.Sequential(BinaryLinear(3, 2, bias=False))
    source = DynamicTargetQUBOOptimizer(
        model, _StateSolver(), eta=0.07, accumulator_bits=4,
        accumulator_mu=0.5, accumulator_deadzone=0.25,
    )
    source._target_second_moment["0"] = torch.tensor([[1.0, 4.0]])
    source._accumulators["0"] = torch.tensor([[1, -3, 7], [0, 2, -1]], dtype=torch.int8)
    source._stage_index = 0
    source.stage_update_counts["0"] = 9
    source._diagnostic_step_index = 17
    source._int_mac_step_index = 11
    source.schedule_epoch = 3

    restored = DynamicTargetQUBOOptimizer(
        model, _StateSolver(), accumulator_bits=4,
        accumulator_mu=0.5, accumulator_deadzone=0.25,
    )
    restored.load_state_dict(source.state_dict())

    assert restored.eta == pytest.approx(0.07)
    assert restored.schedule_epoch == 3
    assert restored.stage_update_counts == {"0": 9}
    assert restored._diagnostic_step_index == 17
    assert torch.equal(restored._accumulators["0"], source._accumulators["0"])
    assert torch.equal(restored._target_second_moment["0"], source._target_second_moment["0"])
```

- [ ] **Step 2: Write failing strict-load tests**

```python
def test_ising_optimizer_state_rejects_missing_or_wrong_accumulator_shape():
    model = nn.Sequential(BinaryLinear(3, 2, bias=False))
    opt = DynamicTargetQUBOOptimizer(model, _StateSolver(), accumulator_bits=4)
    state = opt.state_dict()
    state["accumulators"] = {"0": torch.zeros(2, 4, dtype=torch.int8)}
    with pytest.raises(ValueError, match="accumulator shape"):
        opt.load_state_dict(state)


def test_ising_optimizer_state_rejects_control_mismatch():
    model = nn.Sequential(BinaryLinear(3, 2, bias=False))
    source = DynamicTargetQUBOOptimizer(model, _StateSolver(), accumulator_bits=4)
    disabled = DynamicTargetQUBOOptimizer(model, _StateSolver(), accumulator_bits=0)
    with pytest.raises(ValueError, match="accumulator_bits"):
        disabled.load_state_dict(source.state_dict())
```

- [ ] **Step 3: Verify red**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_training_state.py -k "optimizer_state" -v
```

- [ ] **Step 4: Implement a versioned state dictionary**

```python
return {
    "schema_version": 1,
    "controls": {
        "gamma": self.gamma,
        "target_ema_decay": self.target_ema_decay,
        "target_rms_floor": self.target_rms_floor,
        "target_step_rms_max": self.target_step_rms_max,
        "stage_wise": self.stage_wise,
        "force_scale_mode": self.force_scale_mode,
        "coupling_quant_method": self.coupling_quant_method,
        "coupling_quant_bits": self.coupling_quant_bits,
        "accumulator_bits": self.accumulator_bits,
        "accumulator_mu": self.accumulator_mu,
        "accumulator_deadzone": self.accumulator_deadzone,
    },
    "trajectory": {
        "eta": self.eta,
        "schedule_epoch": self.schedule_epoch,
        "stage_index": self._stage_index,
        "stage_update_counts": dict(self.stage_update_counts),
        "diagnostic_step_index": self._diagnostic_step_index,
        "int_mac_step_index": self._int_mac_step_index,
    },
    "target_second_moment": {k: v.detach().clone() for k, v in self._target_second_moment.items()},
    "accumulators": {k: v.detach().clone() for k, v in self._accumulators.items()},
    "solver": {
        "num_sweeps": self.ising_solver.num_sweeps,
        "beta_init": self.ising_solver.beta_init,
        "beta_final": self.ising_solver.beta_final,
        "beta_schedule": self.ising_solver.beta_schedule,
        "update_prob": self.ising_solver.update_prob,
        "update_mode": self.ising_solver.update_mode,
    },
}
```

Load tensors onto the corresponding binary layer's weight device, require `torch.int8` accumulator storage, validate flattened weight shapes, and call `set_beta_schedule` after restoring the solver schedule.

- [ ] **Step 5: Verify and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_training_state.py -k "optimizer_state" -v
git add solver/hybrid_optimizer.py tests/test_training_state.py
git commit -m "feat: serialize complete Ising optimizer state"
```

### Task 4: Add atomic exact-resume infrastructure and total-target epoch semantics

**Files:**
- Create: `training_state.py`
- Modify: `data_pipeline.py`
- Modify: `training.py:207-312,316-326,514-574,677-728,728-1178`
- Modify: `pyproject.toml`
- Modify: `tests/test_training_state.py`
- Modify: `tests/test_cli.py:323-366`

**Interfaces:**
- Add `capture_rng_state()`, `restore_rng_state(state)`, `capture_dataloader_state(loader)`, `restore_dataloader_state(loader, state)`, `trajectory_fingerprint(config)`, `atomic_write_json(path, payload)`, and `atomic_torch_save(path, payload)`.
- Add the five trajectory fields `ising_accumulator_bits`, `ising_accumulator_mu`, `ising_accumulator_deadzone`, `ising_loss_diagnostics`, and `ising_loss_diagnostics_interval` to `TrainConfig` here so the schema and fingerprint are complete before CLI exposure in Task 6.
- `run_training` saves a schema-v2 full-state checkpoint after every completed epoch.
- Resume requires the same trajectory fingerprint and starts at `checkpoint["next_epoch"]`.
- `config.epochs` is the final target count, so `range(start_epoch, config.epochs)` is the only epoch loop.

- [ ] **Step 1: Write failing RNG, fingerprint, and atomic-write tests**

```python
def test_rng_state_round_trip_covers_python_numpy_torch_and_cuda():
    state = capture_rng_state()
    expected = (random.random(), np.random.random(), torch.rand(3))
    restore_rng_state(state)
    actual = (random.random(), np.random.random(), torch.rand(3))
    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])


def test_trajectory_fingerprint_changes_for_trajectory_controls():
    base = TrainConfig(dataset="cifar10", model_variant="cifar_shallow_wide", epochs=20, seed=2026)
    changed = replace(base, ising_accumulator_mu=0.5)
    assert trajectory_fingerprint(base)["sha256"] != trajectory_fingerprint(changed)["sha256"]


def test_atomic_torch_save_replaces_sibling_file(tmp_path):
    path = tmp_path / "checkpoint.pt"
    atomic_torch_save(path, {"value": torch.tensor([3])})
    assert torch.load(path, weights_only=False)["value"].item() == 3
    assert list(tmp_path.glob(".checkpoint.pt.*.tmp")) == []
```

- [ ] **Step 2: Verify red**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_training_state.py -k "rng_state or fingerprint or atomic" -v
```

- [ ] **Step 3: Implement canonical provenance and atomic persistence**

Use a sorted compact JSON payload and SHA-256:

```python
canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
return {"sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(), "payload": payload}
```

The payload includes model/dataset/data-pipeline version, batch/drop controls, AdamW/cosine controls, every Ising/quantization/accumulator control, diagnostics cadence, seed, compile controls, and total target epochs. Atomic writers create a same-directory temporary file, flush and `fsync`, then call `os.replace` and remove leftovers in `finally`.

- [ ] **Step 4: Give the training loader an explicit generator**

```python
generator = torch.Generator()
generator.manual_seed(int(seed) if seed is not None else torch.initial_seed())
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    generator=generator,
    num_workers=num_workers,
    drop_last=drop_last_train,
)
```

Pass `config.seed` from `run_training`. Capture and restore both `loader.generator` and `loader.sampler.generator` when present; record sampler type even when it has no additional state.

- [ ] **Step 5: Write the failing interrupted-versus-uninterrupted Ising test**

Use these deterministic fixtures and monkeypatch `training.build_model`/`training.build_dataloaders`:

```python
class TinyResumeBNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(BinaryLinear(2, 2, bias=False))
        self.fc = nn.Linear(2, 2, bias=False)

    def forward(self, x):
        return self.fc(self.layer1(x))


def tiny_loaders(*, batch_size, seed, **_kwargs):
    inputs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]])
    targets = torch.tensor([0, 1, 0, 1])
    dataset = TensorDataset(inputs, targets)
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    test = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    return train, test


def mathematical_history(history):
    ignored = {"epoch_duration_sec", "forward_total_sec", "backward_total_sec",
               "adam_step_total_sec", "ising_step_total_sec", "ising_step_avg_sec",
               "peak_memory_allocated_mb", "peak_memory_reserved_mb"}
    return [{k: v for k, v in row.items() if k not in ignored} for row in history]


def assert_nested_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            assert_nested_equal(actual_item, expected_item)
    else:
        assert actual == expected
```

Run one two-epoch reference. Run a second two-epoch job whose `epoch_checkpoint_callback` raises after epoch 1, then resume it with the same two-epoch configuration and saved checkpoint.

```python
assert mathematical_history(resumed["history"]) == mathematical_history(uninterrupted["history"])
assert_nested_equal(resumed_checkpoint["model_state_dict"], full_checkpoint["model_state_dict"])
assert_nested_equal(resumed_checkpoint["adam_state_dict"], full_checkpoint["adam_state_dict"])
assert_nested_equal(resumed_checkpoint["ising_state_dict"], full_checkpoint["ising_state_dict"])
assert resumed_checkpoint["scheduler_state_dict"] == full_checkpoint["scheduler_state_dict"]
assert resumed_checkpoint["next_epoch"] == full_checkpoint["next_epoch"] == 2
```

Use `TrainConfig(mode="ising", dataset="mnist", model_variant="mnist_tiny_cnn", epochs=2, batch_size=2, seed=2026, ising_sweeps=2, ising_update_prob=0.5, ising_accumulator_bits=4, ising_accumulator_mu=0.25, ising_accumulator_deadzone=0.25, compile_model=False)` with separate paths for the reference and interrupted jobs. The history comparison excludes only the listed wall-clock and peak-memory fields; all mathematical fields must match exactly.

- [ ] **Step 6: Replace the legacy partial checkpoint with the complete schema**

Save these keys after each epoch, after atomic history/status writes:

```python
{
    "schema_version": 2,
    "trajectory_fingerprint": fingerprint,
    "next_epoch": epoch + 1,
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
}
```

Restore model, AdamW, scheduler, Ising optimizer, EMA, all indices, dataloader state, and finally RNG state after all constructors and state loads have consumed randomness. Reject schema, fingerprint, missing state, architecture, and accumulator-shape mismatches.

- [ ] **Step 7: Correct absolute schedules and the existing resume CLI test**

Change beta helpers to accept `absolute_epoch`; set `ising_optimizer.schedule_epoch = absolute_epoch`; retain `CosineAnnealingLR(T_max=config.epochs)` and restore its state. Replace the legacy additive resume test with a total-target test whose interrupted checkpoint was created with the same final `epochs=2` configuration.

- [ ] **Step 8: Verify and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_training_state.py tests/test_cli.py -k "resume or checkpoint or rng or fingerprint or atomic" -v
git add training_state.py data_pipeline.py training.py pyproject.toml tests/test_training_state.py tests/test_cli.py
git commit -m "feat: make training resume trajectory exact"
```

### Task 5: Add isolated current- and next-batch loss diagnostics

**Files:**
- Create: `training_diagnostics.py`
- Modify: `solver/hybrid_optimizer.py:538-576,830-899`
- Modify: `pyproject.toml`
- Create: `tests/test_training_diagnostics.py`

**Interfaces:**
- Add `BinaryLayerUpdate` and `BinaryUpdateSnapshot` dataclasses.
- `step(capture_weights=False)` returns a snapshot only when requested and only copies the old/new tensors of the active stage.
- Add `isolated_loss(model, criterion, data, target) -> float`.
- Add `apply_snapshot(model, snapshot, *, use_old: bool) -> None`.
- Add `LossDeltaTracker` with current/next sums, counts, and JSON-safe `summary()`.

- [ ] **Step 1: Write failing isolation tests**

```python
def test_isolated_loss_preserves_training_flags_bn_state_and_rng():
    model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Dropout(0.5), nn.Linear(4, 2))
    model.train()
    data = torch.randn(4, 4)
    target = torch.tensor([0, 1, 0, 1])
    flags = [module.training for module in model.modules()]
    bn_mean = model[1].running_mean.clone()
    rng = capture_rng_state()

    value = isolated_loss(model, nn.CrossEntropyLoss(), data, target)

    assert math.isfinite(value)
    assert [module.training for module in model.modules()] == flags
    assert torch.equal(model[1].running_mean, bn_mean)
    expected = torch.rand(4)
    restore_rng_state(rng)
    assert torch.equal(torch.rand(4), expected)
```

- [ ] **Step 2: Write failing snapshot and loss-sign tests**

```python
class TinyBinaryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(BinaryLinear(2, 2, bias=False))

    def forward(self, x):
        return self.layer1(x)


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
    assert tracker.summary()["next_batch_loss_delta"] == pytest.approx(new_loss - old_loss)
    assert torch.equal(model.layer1[0].weight, new_weight)
```

- [ ] **Step 3: Verify red**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_training_diagnostics.py -v
```

- [ ] **Step 4: Implement isolated evaluation**

```python
flags = [(module, module.training) for module in model.modules()]
rng_state = capture_rng_state()
try:
    model.eval()
    with torch.inference_mode():
        return float(criterion(model(data), target).item())
finally:
    for module, flag in flags:
        module.training = flag
    restore_rng_state(rng_state)
```

Clear any binary eval cache through the existing binary-layer `train` hook before restoring individual flags, so isolated evaluation cannot leak cached weights into normal training.

- [ ] **Step 5: Return changed active-stage snapshots without serial acceptance**

Inside `step`, copy `W_old` only when `capture_weights=True`; after the normal fully parallel solve, append the old/new pair only when at least one spin changed. Weight injection and accumulator reset remain vectorized. Do not compare candidate losses and do not reject any returned pSA solution. A zero-change update may contribute a current-batch zero delta but creates no delayed next-batch observation.

- [ ] **Step 6: Verify and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_training_diagnostics.py tests/test_ising_binary_mode.py -k "snapshot or isolated or accumulator" -v
git add training_diagnostics.py solver/hybrid_optimizer.py pyproject.toml tests/test_training_diagnostics.py tests/test_ising_binary_mode.py
git commit -m "feat: measure isolated Ising loss deltas"
```

### Task 6: Wire accumulator and sampled loss diagnostics through CLI, training, history, and checkpoints

**Files:**
- Modify: `main.py:116-186,203-368`
- Modify: `training.py:207-264,576-675,728-1178`
- Modify: `tests/test_cli.py`
- Modify: `tests/test_training_diagnostics.py`

**Interfaces:**
- Expose and wire the `TrainConfig` accumulator/loss fields introduced in Task 4 through argparse, optimizer construction, logs, training, and history.
- Add `_effective_train_batches(loader, max_batches) -> int`, `_iter_training_batches(loader, max_batches)`, and `_loss_diagnostic_eligible(step_index, batch_index, effective_batches, interval) -> bool` so a shortened epoch never fetches an extra batch.
- Store `ising_update_loss` and accumulator controls in every epoch history row.

- [ ] **Step 1: Write failing CLI/config/history tests**

```python
def test_cli_parses_accumulator_and_loss_diagnostic_controls():
    parser = build_parser()
    args = parser.parse_args([
        "train", "--mode", "ising", "--dataset", "cifar10",
        "--model_variant", "cifar_shallow_wide",
        "--ising_accumulator_bits", "4",
        "--ising_accumulator_mu", "0.5",
        "--ising_accumulator_deadzone", "0.25",
        "--ising_loss_diagnostics",
        "--ising_loss_diagnostics_interval", "10",
    ])
    config = _train_config_from_namespace(args)
    assert config.ising_accumulator_bits == 4
    assert config.ising_accumulator_mu == pytest.approx(0.5)
    assert config.ising_accumulator_deadzone == pytest.approx(0.25)
    assert config.ising_loss_diagnostics is True
    assert config.ising_loss_diagnostics_interval == 10
```

Extend the short history test to assert the five controls plus current/next loss counts and deltas.

- [ ] **Step 2: Verify red**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_cli.py -k "accumulator or loss_diagnostic" -v
```

- [ ] **Step 3: Add parser, dataclass, constructor, log, and history wiring**

Use `choices=[0, 4]` for bits and existing dataclass-field parsing for TOML. Pass all three accumulator fields into `DynamicTargetQUBOOptimizer`. Log the exact accumulator formula controls and diagnostic interval. Include `device_total_memory_mb` in CUDA history alongside allocated/reserved peak memory.

- [ ] **Step 4: Integrate the delayed diagnostic without consuming another batch**

At the beginning of each normal batch, resolve the prior snapshot against the already fetched batch. After AdamW and before Ising, sample the current-batch pre-loss only when:

```python
eligible = (
    config.ising_loss_diagnostics
    and should_step_ising
    and loss_diagnostic_step_index % config.ising_loss_diagnostics_interval == 0
    and batch_index < effective_train_batches - 1
)
```

Iterate with `itertools.islice(train_loader, effective_train_batches)` rather than fetching and breaking on the next batch. Then run the normal Ising step with `capture_weights=eligible`, compute post-minus-pre on the current batch, and store a nonempty changed-layer snapshot for the next loop iteration. Increment and checkpoint `loss_diagnostic_step_index` after every actual Ising optimizer step, including a final-batch step that is excluded from sampling. Assert no snapshot remains after the last processed batch.

- [ ] **Step 5: Test final-batch exclusion and iterator preservation**

```python
class CountingBatches:
    def __init__(self, count):
        self.count = count
        self.fetched = 0

    def __len__(self):
        return self.count

    def __iter__(self):
        for index in range(self.count):
            self.fetched += 1
            yield torch.tensor([[float(index)]]), torch.tensor([0])


def test_shortened_epoch_does_not_fetch_or_sample_past_final_processed_batch():
    loader = CountingBatches(3)
    batches = list(_iter_training_batches(loader, max_batches=2))
    assert len(batches) == 2
    assert loader.fetched == 2
    assert _loss_diagnostic_eligible(0, 0, 2, 1) is True
    assert _loss_diagnostic_eligible(1, 1, 2, 1) is False
```

The short `run_training` integration test uses the same limit and asserts the history contains one current-batch sample and, when the pSA update changed at least one spin, one resolved next-batch sample on batch 1.

- [ ] **Step 6: Verify and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_cli.py tests/test_training_diagnostics.py tests/test_training_state.py -v
git add main.py training.py tests/test_cli.py tests/test_training_diagnostics.py tests/test_training_state.py
git commit -m "feat: wire Ising accumulator study controls"
```

### Task 7: Define immutable study cases and exact phase matrices

**Files:**
- Create: `tools/cifar_shallow_wide_study.py`
- Create: `tests/test_cifar_shallow_wide_study.py`

**Interfaces:**
- Add frozen, slotted `StudyCase` with `phase`, `mode`, `quant_method`, `accumulator_bits`, `accumulator_mu`, `update_prob`, `sweeps`, `epochs`, and `seed`.
- Add `build_config(case, output_dir, diagnostics_interval, max_train_batches, max_test_batches) -> TrainConfig`.
- Add exact phase builders; Phase 1 sub-builders are sequential and accept validated selections rather than expanding a Cartesian product.

- [ ] **Step 1: Write failing phase-matrix tests**

```python
def valid_selection(*, high_sweep_advanced=False):
    return {
        "phase": "phase2",
        "selected_low": {"update_prob": 0.5, "sweeps": 8, "accumulator_mu": 0.25},
        "high_sweep_gate": {"advanced": high_sweep_advanced},
        "source_fingerprint": "a" * 64,
    }


def test_phase0_contains_exactly_three_smoke_cases():
    cases = build_phase0_cases(epochs=2, seed=2026)
    assert len(cases) == 3
    assert [(c.mode, c.accumulator_bits, c.quant_method) for c in cases] == [
        ("classic", 0, "none"),
        ("ising", 0, "int_sym_augmented"),
        ("ising", 4, "int_sym_augmented"),
    ]


def test_phase1_sequential_subphases_total_eleven_cases():
    radius = build_phase1_radius_cases(epochs=5, seed=2026)
    sweep8 = build_phase1_sweep8_cases((0.25, 0.5), epochs=5, seed=2026)
    alternate_mu = build_phase1_mu_cases(0.5, 8, epochs=5, seed=2026)
    controls = build_phase1_control_cases(0.5, 8, 0.25, epochs=5, seed=2026)
    assert len(radius) == 4
    assert len(sweep8) == 2
    assert len(alternate_mu) == 2
    assert len(controls) == 3
    assert len(radius + sweep8 + alternate_mu + controls) == 11


def test_phase2_and_phase3_have_exact_matched_cohorts():
    selection = valid_selection(high_sweep_advanced=False)
    assert len(build_phase2_cases(selection, epochs=20, seeds=(2026, 2027, 2028))) == 12
    assert len(build_phase3_cases(selection, epochs=50, seeds=(2026, 2027, 2028))) == 12
    selection = valid_selection(high_sweep_advanced=True)
    assert len(build_phase3_cases(selection, epochs=50, seeds=(2026, 2027, 2028))) == 15
```

- [ ] **Step 2: Verify red**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_cifar_shallow_wide_study.py -k "phase" -v
```

- [ ] **Step 3: Implement canonical names and frozen A2 configuration**

Case names encode architecture, mode, accumulator, quantization, update probability, sweeps, mu, epochs, and seed. CIFAR configuration is fixed to batch 256, LR 0.01, eta 0.1 with LR-ratio scheduling, gamma 0.1, target EMA 0.99, RMS floor `1e-8`, target-step cap 0.25, beta `1.0 -> 10.0`, cosine sweep schedule, constant epoch schedule, weight decay `1e-4`, no label smoothing, probabilistic updates, stage-wise scheduling, and theoretical `1/fan_in` force scaling.

Set loss-diagnostic intervals to 1 for Phase 0, 10 for Phase 1, and 50 for Phase 2/3. Classic cases disable Ising-only controls. Unquantized cases still use complete `J_aug` with `coupling_quant_method="none"`.

- [ ] **Step 4: Enforce the solver coverage inequality in every case**

```python
minimum = math.ceil(1.0 / case.update_prob)
if case.mode == "ising" and case.sweeps < minimum:
    raise ValueError(
        f"sweeps={case.sweeps} is below ceil(1/update_prob)={minimum}"
    )
```

- [ ] **Step 5: Verify and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_cifar_shallow_wide_study.py -k "phase or case or config or coverage" -v
git add tools/cifar_shallow_wide_study.py tests/test_cifar_shallow_wide_study.py
git commit -m "feat: define shallow-wide Ising study matrix"
```

### Task 8: Implement deterministic summaries, selection, high-sweep gate, provenance, and resumable orchestration

**Files:**
- Modify: `tools/cifar_shallow_wide_study.py`
- Create: `tools/cifar_shallow_wide_experiments.py`
- Modify: `tests/test_cifar_shallow_wide_study.py`

**Interfaces:**
- Add `summarize_history(case, history, history_path, fingerprint) -> dict`.
- Add `rank_phase1_candidates(rows)`, `select_phase1(rows)`, `select_phase2(rows, phase1_selection)`, and `evaluate_high_sweep_gate(rows, selected_low) -> dict`.
- Add frozen `HardwareTimingAssumptions(sweep_latency_ns, matrix_load_bandwidth_gbps, parallel_output_channels)` and `project_pbit_time(layer_stats, assumptions) -> dict`.
- Add `validate_complete_case`, `validate_selection_provenance`, `validate_output_dir`, `atomic_write_results`, and `run_case`.
- CLI phases are `phase0`, `phase1`, `phase2`, and `phase3`.
- Selection files carry the deployable configuration under `selected_low = {"update_prob": float, "sweeps": int, "accumulator_mu": float}`; Phase 2 adds `high_sweep_gate` without renaming those fields.

- [ ] **Step 1: Write failing summary and all-or-none loss-ranking tests**

```python
def candidate_row(*, name, next_count, next_delta):
    return {
        "name": name,
        "complete": True,
        "frozen": False,
        "accuracy_auc": 300.0,
        "final_test_acc": 65.0,
        "worst_tail_accuracy": 62.0,
        "late_drop_pp": 1.0,
        "next_batch_loss_count": next_count,
        "mean_next_batch_loss_delta": next_delta,
        "mean_ising_step_sec": 0.1,
        "update_prob": 0.5,
        "sweeps": 4,
        "accumulator_mu": 0.25,
    }


def study_case():
    return StudyCase(
        phase="phase1", mode="ising", quant_method="int_sym_augmented",
        accumulator_bits=4, accumulator_mu=0.25, update_prob=0.5,
        sweeps=4, epochs=2, seed=2026,
    )


def valid_history(*, current_delta, next_delta):
    return [
        {
            "epoch": epoch,
            "test_acc": 60.0 + epoch,
            "train_loss": 1.0 / epoch,
            "trajectory_fingerprint": "b" * 64,
            "ising_update_loss": {
                "current_batch_loss_delta": current_delta,
                "current_batch_count": 1,
                "next_batch_loss_delta": next_delta,
                "next_batch_count": 1,
            },
        }
        for epoch in (1, 2)
    ]


def fingerprint():
    return {"sha256": "b" * 64, "payload": {"epochs": 2}}


def test_loss_ranking_is_all_or_none_across_candidates():
    complete = candidate_row(name="a", next_count=20, next_delta=-0.01)
    incomplete = candidate_row(name="b", next_count=19, next_delta=-1.0)
    ranking = rank_phase1_candidates([complete, incomplete])
    assert ranking[0]["loss_ranking_used"] is False
    assert ranking[1]["loss_ranking_used"] is False


def test_summary_uses_post_minus_pre_sign_and_rejects_nonfinite_history(tmp_path):
    history = valid_history(current_delta=-0.02, next_delta=-0.01)
    row = summarize_history(study_case(), history, tmp_path / "history.json", fingerprint())
    assert row["mean_current_batch_loss_delta"] == pytest.approx(-0.02)
    assert row["mean_next_batch_loss_delta"] == pytest.approx(-0.01)
    history[-1]["test_acc"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        summarize_history(study_case(), history, tmp_path / "history.json", fingerprint())
```

- [ ] **Step 2: Write failing exact high-sweep-gate tests**

```python
def selected_low():
    return {"update_prob": 0.5, "sweeps": 4, "accumulator_mu": 0.25}


def gate_rows(
    *, auc_relative_gain=0.0, final_gain_pp=0.0,
    hamming_low=0.002, hamming_100=0.002,
    next_low=0.0, next_100=0.0,
    final_regression_pp=0.0, matched_loss_count=20,
):
    low_final = 65.0
    high_final = low_final + final_gain_pp - final_regression_pp
    common = {"seed": 2026, "accumulator_bits": 4, "accumulator_mu": 0.25,
              "update_prob": 0.5, "next_batch_loss_count": matched_loss_count}
    return [
        common | {"variant": "accumulator_low", "sweeps": 4,
                  "accuracy_auc": 100.0, "final_test_acc": low_final,
                  "mean_accepted_hamming": hamming_low,
                  "mean_next_batch_loss_delta": next_low},
        common | {"variant": "accumulator_100", "sweeps": 100,
                  "accuracy_auc": 100.0 * (1.0 + auc_relative_gain),
                  "final_test_acc": high_final,
                  "mean_accepted_hamming": hamming_100,
                  "mean_next_batch_loss_delta": next_100},
    ]


def test_high_sweep_gate_accepts_each_exact_route():
    assert evaluate_high_sweep_gate(gate_rows(auc_relative_gain=0.01), selected_low())["advanced"]
    assert evaluate_high_sweep_gate(gate_rows(final_gain_pp=1.0), selected_low())["advanced"]
    assert evaluate_high_sweep_gate(
        gate_rows(hamming_low=0.002, hamming_100=0.003, next_low=0.0,
                  next_100=-0.005, final_regression_pp=0.5, matched_loss_count=20),
        selected_low(),
    )["advanced"]


def test_high_sweep_hamming_route_rejects_insufficient_loss_evidence():
    gate = evaluate_high_sweep_gate(
        gate_rows(hamming_low=0.002, hamming_100=0.003, next_low=0.0,
                  next_100=-0.01, final_regression_pp=0.0, matched_loss_count=19),
        selected_low(),
    )
    assert gate["advanced"] is False
```

- [ ] **Step 3: Implement exact lexicographic rankings**

Phase 1 key:

```python
key = (
    -row["accuracy_auc"],
    -row["final_test_acc"],
    -row["worst_tail_accuracy"],
    row["late_drop_pp"],
    row["mean_next_batch_loss_delta"] if use_loss else 0.0,
    row["mean_ising_step_sec"],
    row["update_prob"],
    row["sweeps"],
    row["accumulator_mu"],
)
```

Phase 2 deployable low-sweep cohort key:

```python
key = (
    -cohort["mean_final_test_acc"],
    cohort["gap_pp"],
    -cohort["mean_accuracy_auc"],
    -cohort["mean_worst_tail_accuracy"],
    cohort["mean_late_drop_pp"],
    cohort["mean_next_batch_loss_delta"] if use_loss else 0.0,
    cohort["sweeps"],
    cohort["update_prob"],
    cohort["accumulator_mu"],
)
```

Use full-precision values. Reject missing, duplicate, non-finite, frozen, incomplete, or fingerprint-invalid rows before ranking. Define frozen as zero accepted Hamming with a finite positive proposal flip rate.

- [ ] **Step 4: Implement the three exact 100-sweep advancement routes**

```python
auc_route = (auc_100 - auc_low) / auc_low >= 0.01
accuracy_route = final_100 - final_low >= 1.0
hamming_route = (
    hamming_100 >= max(1.25 * hamming_low, hamming_low + 0.001)
    and next_100 <= next_low - 0.005
    and next_100 <= 0.0
    and final_low - final_100 <= 0.5
    and matched_loss_count >= 20
)
```

Store each Boolean route and every unrounded input in the gate evidence.

- [ ] **Step 5: Add a transparent hardware timing projection instead of presenting CUDA time as chip time**

```python
def project_pbit_time(layer_stats, assumptions):
    total_seconds = 0.0
    for layer in layer_stats:
        calls = int(layer["num_records"])
        channels = int(layer["K"])
        waves = math.ceil(channels / assumptions.parallel_output_channels)
        load_seconds = layer["ising_j_aug_logical_bytes_per_batch"] / (
            assumptions.matrix_load_bandwidth_gbps * 1e9
        )
        solve_seconds = waves * layer["sweeps"] * assumptions.sweep_latency_ns * 1e-9
        total_seconds += calls * (load_seconds + solve_seconds)
    return {
        "projected_pbit_seconds": total_seconds,
        "sweep_latency_ns": assumptions.sweep_latency_ns,
        "matrix_load_bandwidth_gbps": assumptions.matrix_load_bandwidth_gbps,
        "parallel_output_channels": assumptions.parallel_output_channels,
    }
```

Unit-test the formula with two small layers and exact expected load/solve components. The final report evaluates a clearly labeled sensitivity grid (`sweep_latency_ns` in `{1, 10, 100}`, bandwidth in `{64, 256, 1024}` GB/s, and parallel output channels in `{16, 64, 112}`) and never describes it as measured hardware latency. Report measured PyTorch/CUDA time in a separate table.

- [ ] **Step 6: Protect immutable outputs and validate resumable cases**

Resolve paths before creating directories and reject a path equal to or below either immutable root. A case is complete only when history epochs equal `1..case.epochs`, all required metrics are finite, the final history fingerprint matches the canonical case fingerprint, and the status file says `completed`. A readable partial checkpoint with matching fingerprint resumes; a mismatched checkpoint fails rather than silently restarting.

- [ ] **Step 7: Implement atomic phase orchestration**

The CLI writes `run_manifest.json`, `all_results.csv`, `failures.json`, `status.json`, and `selection.json`. Phase 1 runs four radius cases, writes and validates the top-two selection, runs two sweep-8 cases, selects the current best, runs two alternate-mu cases, selects the best low-sweep accumulator case, then runs one no-accumulator low-sweep control and the matched accumulator/no-accumulator 100-sweep references. Failures append structured name, phase, exception, traceback, and fingerprint fields while preserving complete cases.

- [ ] **Step 8: Verify and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_cifar_shallow_wide_study.py -v
git add tools/cifar_shallow_wide_study.py tools/cifar_shallow_wide_experiments.py tests/test_cifar_shallow_wide_study.py
git commit -m "feat: orchestrate resumable shallow-wide study"
```

### Task 9: Run implementation verification and the three-case Phase 0 gate

**Files:**
- Update locally: `.superpowers/sdd/progress.md`
- Runtime only: `outputs/cifar_shallow_wide_ising/phase0/`

**Interfaces:**
- Phase 0 rejects an OOM, non-finite metric, wrong parameter count, wrong binary depth, missing complete-`J_aug` evidence, missing post-clip RMS, invalid saturation/reset diagnostics, INT8 zero quantized operations, unquantized nonzero operations, or peak CUDA reserved memory above 90% of device capacity.

- [ ] **Step 1: Run focused and full tests**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_factory.py tests/test_ising_binary_mode.py tests/test_training_state.py tests/test_training_diagnostics.py tests/test_cli.py tests/test_cifar_shallow_wide_study.py -v
& '.venv\Scripts\python.exe' -m pytest -v
```

Expected: all tests pass.

- [ ] **Step 2: Run tracked-source compilation and whitespace checks**

```powershell
$trackedPython = git ls-files '*.py'
& '.venv\Scripts\python.exe' -m py_compile $trackedPython
git diff --check
```

Expected: both commands exit 0 with no error output.

- [ ] **Step 3: Run the bounded Phase 0 matrix**

```powershell
& '.venv\Scripts\python.exe' -m tools.cifar_shallow_wide_experiments `
  --phase phase0 --epochs 2 --seeds 2026 `
  --max-train-batches 2 --max-test-batches 1 `
  --output-dir outputs/cifar_shallow_wide_ising/phase0
```

Expected: exactly 3 rows, `failures.json` is `[]`, and `status.json` records `phase0_gate_passed=true`.

- [ ] **Step 4: Independently validate the gate artifacts**

```powershell
$rows = Import-Csv 'outputs\cifar_shallow_wide_ising\phase0\all_results.csv'
$failures = Get-Content 'outputs\cifar_shallow_wide_ising\phase0\failures.json' -Raw | ConvertFrom-Json
$status = Get-Content 'outputs\cifar_shallow_wide_ising\phase0\status.json' -Raw | ConvertFrom-Json
if ($rows.Count -ne 3 -or $failures.Count -ne 0 -or -not $status.phase0_gate_passed) { throw 'Phase 0 gate failed' }
```

- [ ] **Step 5: Record the execution checkpoint**

Append test commands/results, the three case names, peak allocated/reserved memory, device capacity ratio, and gate verdict to `.superpowers/sdd/progress.md`. Do not add ignored runtime outputs to Git.

### Task 10: Run the sequential eleven-case Phase 1 screen

**Files:**
- Update locally: `.superpowers/sdd/progress.md`
- Runtime only: `outputs/cifar_shallow_wide_ising/phase1/`

- [ ] **Step 1: Execute Phase 1**

```powershell
& '.venv\Scripts\python.exe' -m tools.cifar_shallow_wide_experiments `
  --phase phase1 --epochs 5 --seeds 2026 `
  --output-dir outputs/cifar_shallow_wide_ising/phase1
```

Expected: exactly 11 complete rows and zero failures.

- [ ] **Step 2: Validate row identities and selection provenance**

```powershell
$rows = Import-Csv 'outputs\cifar_shallow_wide_ising\phase1\all_results.csv'
$selection = Get-Content 'outputs\cifar_shallow_wide_ising\phase1\selection.json' -Raw | ConvertFrom-Json
if ($rows.Count -ne 11) { throw "Expected 11 rows, found $($rows.Count)" }
if ($selection.phase -ne 'phase1' -or $selection.selection_basis -ne 'deterministic_low_sweep_int8') { throw 'Invalid Phase 1 selection provenance' }
```

- [ ] **Step 3: Review the evidence before Phase 2**

Confirm exact subphase counts `4+2+2+1+2`, finite accuracy/loss/timing metrics, valid proposal and accepted-Hamming diagnostics, and the matched no-accumulator/accumulator 100-sweep pair. Record the selected update probability, sweeps, mu, all-or-none loss-ranking decision, and row/fingerprint digests in `.superpowers/sdd/progress.md`.

### Task 11: Run the twelve-case, three-seed Phase 2 confirmation and high-sweep gate

**Files:**
- Update locally: `.superpowers/sdd/progress.md`
- Runtime only: `outputs/cifar_shallow_wide_ising/phase2/`

- [ ] **Step 1: Execute Phase 2 from the validated Phase 1 selection**

```powershell
& '.venv\Scripts\python.exe' -m tools.cifar_shallow_wide_experiments `
  --phase phase2 --epochs 20 --seeds 2026 2027 2028 `
  --selection-input outputs/cifar_shallow_wide_ising/phase1 `
  --output-dir outputs/cifar_shallow_wide_ising/phase2
```

Expected: exactly 12 rows, three matched seeds for Classic, no-accumulator low-sweep INT8, accumulator low-sweep INT8, and accumulator 100-sweep INT8; zero failures.

- [ ] **Step 2: Validate matched cohorts and high-sweep evidence**

```powershell
$rows = Import-Csv 'outputs\cifar_shallow_wide_ising\phase2\all_results.csv'
$failures = Get-Content 'outputs\cifar_shallow_wide_ising\phase2\failures.json' -Raw | ConvertFrom-Json
$selection = Get-Content 'outputs\cifar_shallow_wide_ising\phase2\selection.json' -Raw | ConvertFrom-Json
if ($rows.Count -ne 12 -or $failures.Count -ne 0) { throw 'Phase 2 cohort is incomplete' }
if ($selection.phase -ne 'phase2' -or $null -eq $selection.high_sweep_gate) { throw 'Missing Phase 2 gate provenance' }
```

- [ ] **Step 3: Review deployable and 100-sweep conclusions**

Record per-seed and mean Classic-minus-Ising gaps, accumulator-minus-no-accumulator deltas, AUC/tail/late-drop results, accepted Hamming, energy, current/next-batch loss alignment, time per sweep, and the exact high-sweep gate route. Preserve a failed 100-sweep case as a non-blocking reference while allowing a valid low-sweep selection to proceed.

### Task 12: Run formal50, write the report, and complete the branch review

**Files:**
- Create: `docs/CIFAR_Shallow_Wide_Ising_Report.md`
- Update locally: `.superpowers/sdd/progress.md`
- Runtime only: `outputs/cifar_shallow_wide_ising/phase3/`

- [ ] **Step 1: Reconfirm immutable legacy evidence before execution**

```powershell
$legacy = Get-FileHash 'outputs\modernized_ising_comparison\formal50\all_results.csv' -Algorithm SHA256
if ($legacy.Hash -ne '3965938B887220C964F1871B837E85E3F67794AF72DD27AC2E1D9A52C34EAE97') { throw 'Legacy formal50 baseline changed' }
```

- [ ] **Step 2: Execute Phase 3 from the validated Phase 2 selection**

```powershell
& '.venv\Scripts\python.exe' -m tools.cifar_shallow_wide_experiments `
  --phase phase3 --epochs 50 --seeds 2026 2027 2028 `
  --selection-input outputs/cifar_shallow_wide_ising/phase2 `
  --output-dir outputs/cifar_shallow_wide_ising/phase3
```

Expected: 12 rows when the high-sweep gate is false or 15 rows when it is true, with zero failures and three matched seeds per variant.

- [ ] **Step 3: Validate the two primary success conditions and all ablations**

Compute `gap_pp = mean_classic_final_accuracy - mean_ising_final_accuracy` from unrounded rows. Success requires `gap_pp <= 8.0` and mean low-sweep accumulator INT8 final accuracy `>= 62.04`. Compare the new matched means directly with the immutable legacy BResNet20 values (Classic 81.18%, A2 INT8 62.04%, gap 19.13 pp). Separately report accumulator versus no accumulator, whole-`J_aug` INT8 versus complete unquantized `J_aug`, 4/8/100-sweep accuracy-latency Pareto, accepted Hamming/energy, loss alignment, software timing, projected p-bit hardware timing, and peak memory.

- [ ] **Step 4: Write the evidence-backed report**

The report contains:

1. architecture and parameter comparison;
2. accumulator derivation and hardware mapping;
3. Phase 0 memory/contract gate;
4. Phase 1 selection table and provenance;
5. Phase 2 paired three-seed table and high-sweep gate;
6. Phase 3 Classic/no-accumulator/accumulator/unquantized results;
7. primary success verdict using both gap and absolute-accuracy conditions;
8. accuracy-latency-memory and software/projected-hardware timing tables;
9. limitations, especially that unquantized and 100-sweep software cases are references rather than deployment recommendations;
10. exact commands, seeds, fingerprints, Git commit, and immutable legacy hash.

- [ ] **Step 5: Run final verification**

```powershell
& '.venv\Scripts\python.exe' -m pytest -v
$trackedPython = git ls-files '*.py'
& '.venv\Scripts\python.exe' -m py_compile $trackedPython
git diff --check
$legacy = Get-FileHash 'outputs\modernized_ising_comparison\formal50\all_results.csv' -Algorithm SHA256
if ($legacy.Hash -ne '3965938B887220C964F1871B837E85E3F67794AF72DD27AC2E1D9A52C34EAE97') { throw 'Legacy formal50 baseline changed' }
```

Expected: all tests and compilation pass, no whitespace errors, and the legacy hash is unchanged.

- [ ] **Step 6: Perform final branch review and commit the report**

Review `git diff 7ffca6d...HEAD`, confirm `scratch/` remains untouched, verify no ignored output was staged, and check every report number against `all_results.csv`/`selection.json`.

```powershell
git status --short
git diff --check
git add docs/CIFAR_Shallow_Wide_Ising_Report.md
git commit -m "docs: report shallow-wide Ising study"
```

---

## Execution Review Gates

- After Tasks 1-3: review mathematical signs, tensor shapes, disabled-mode identity, and absence of serial acceptance.
- After Tasks 4-6: review exact resume, absolute schedules, RNG/data-loader restoration, loss-diagnostic isolation, and checkpoint atomicity.
- After Tasks 7-8: review exact case counts, ranking keys, loss all-or-none rule, high-sweep threshold equality, and immutable-path rejection.
- After Task 9: no longer experiment may start unless Phase 0 passes the CUDA memory and complete-`J_aug` contract gate.
- After Task 10: Phase 2 may use only a validated Phase 1 selection with source-row fingerprints.
- After Task 11: Phase 3 may add the 100-sweep cohort only when the recorded exact gate passes.
- After Task 12: completion requires full tests, source compilation, clean diff check, unchanged legacy hash, report-number audit, and final branch review.

## Execution status (2026-07-15)

Task 12 completed on the dedicated branch. Phase 3 produced 12/12 matched rows with zero failures; the absolute-accuracy condition passed and the <=8 pp gap condition did not. The final report is `docs/CIFAR_Shallow_Wide_Ising_Report.md`. Verification passed with 277 tests, tracked-source compilation, `git diff --check`, unchanged legacy formal50 SHA-256, and an independent report-number audit.

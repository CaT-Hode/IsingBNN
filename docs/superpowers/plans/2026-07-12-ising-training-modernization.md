# Ising Training Modernization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a hardware-compatible Hamming trust region, per-channel EMA-RMS targets, stage-wise alternating updates, and a leaner GPU execution path while quantizing the complete `J_aug` tensor as one unit.

**Architecture:** `DynamicTargetQUBOOptimizer` owns target statistics, stage selection, normal-equation construction, and the Hamming field shift. `solver.quantization` becomes a whole-`J_aug` API, and `PBitCUDAIsingMachine` consumes that augmented tensor directly and returns device-local tensors. Training exposes only meaningful controls and records stage/proximal/EMA/timing diagnostics.

**Tech Stack:** Python 3.12, PyTorch, pytest, TOML CLI configuration, CUDA when available.

## Global Constraints

- Do not add Metropolis acceptance; preserve parallel pSA proposals and probabilistic masks.
- Construct and quantize the complete `J_aug` tensor before solver execution.
- Backward compatibility with split J/H quantizers and dead CLI options is not required.
- Follow red-green-refactor for every behavior change.
- Do not change MNIST or CIFAR-10 model architectures in this plan.

---

### Task 1: Whole-`J_aug` quantization API

**Files:**
- Modify: `solver/quantization.py`
- Modify: `tests/test_ising_binary_mode.py`

**Interfaces:**
- Produces: `AugmentedQuantization(value, stats, code, scale, zero_point)`
- Produces: `augment_couplings(J: Tensor, H: Tensor) -> Tensor`
- Produces: `quantize_augmented_couplings(J_aug: Tensor, method: str, bits: int, *, integer_metadata: bool = False) -> AugmentedQuantization`

- [ ] **Step 1: Write failing whole-matrix tests**

Add tests that construct known J/H values, call `augment_couplings`, and assert that every supported method quantizes the full `[K, D+1, D+1]` tensor. Assert that deprecated split-target arguments are rejected and integer codes reconstruct the returned quantized value.

- [ ] **Step 2: Run the targeted tests and verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_ising_binary_mode.py -k "augmented_quantization_contract" -q`

Expected: failure because the new dataclass and API do not exist.

- [ ] **Step 3: Implement the minimal whole-matrix API**

Use one immutable result type:

```python
@dataclass(frozen=True)
class AugmentedQuantization:
    value: torch.Tensor
    stats: dict
    code: torch.Tensor | None = None
    scale: torch.Tensor | None = None
    zero_point: torch.Tensor | None = None
```

Retain only `none`, `fp8_e4m3`, `fp8_e5m2`, `int_sym_augmented`, `int_affine_augmented`, `int_sym_stochastic_augmented`, and `log2_sym_augmented`. Delete split J/H composition code and aliases.

- [ ] **Step 4: Run targeted tests and verify GREEN**

Run the command from Step 2. Expected: all selected tests pass.

### Task 2: Tensor-only augmented pSA solver

**Files:**
- Modify: `solver/cuda_ising.py`
- Modify: `tests/test_ising_binary_mode.py`
- Modify: `tests/test_ising.py`

**Interfaces:**
- Consumes: quantized `J_aug: Tensor[K, D+1, D+1]`
- Produces: `solve_batch(J_aug, init_states=None, ...) -> Tensor[K, D]` on the caller device

- [ ] **Step 1: Write failing solver-contract tests**

Assert that `solve_batch` accepts `J_aug`, never returns NumPy, preserves device placement, holds the last auxiliary spin at +1, and keeps probabilistic pSA updates parallel.

- [ ] **Step 2: Verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_ising.py tests/test_ising_binary_mode.py -k "augmented_solver_contract or device_local" -q`

Expected: failures from the old J/H signature and NumPy return.

- [ ] **Step 3: Implement the tensor-only solver**

Remove internal J/H augmentation and return `best_S[:, :-1]` directly. Keep `_solve_batch_pbit`, fixed-spin enforcement, diagnostics, and whole-matrix integer MAC diagnostics. Remove duplicate single-problem NumPy conversion.

- [ ] **Step 4: Verify GREEN**

Run the command from Step 2 and confirm all selected tests pass.

### Task 3: Trust region and per-channel EMA-RMS targets

**Files:**
- Modify: `solver/hybrid_optimizer.py`
- Modify: `tests/test_ising_binary_mode.py`

**Interfaces:**
- Produces: `_precondition_target(layer_name, module, Z_binary, grad_binary) -> Tensor`
- Produces: `_apply_hamming_field(H, W_old_bin) -> tuple[Tensor, float]`
- Constructor controls: `gamma: float = 0.0`, `target_ema_decay: float = 0.99`

- [ ] **Step 1: Write failing recurrence and field-shift tests**

Test Conv reduction over `(N,H,W)`, Linear reduction over `N`, first-observation initialization, the second EMA update, invalid decay/gamma validation, and `H - gamma * rms(H) * W_old_bin`.

- [ ] **Step 2: Verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_ising_binary_mode.py -k "ema_rms or hamming_trust" -q`

Expected: failures because these behaviors do not exist.

- [ ] **Step 3: Implement target state and proximal field**

Replace global `grad_binary.std()` normalization with per-channel EMA-RMS broadcasting. Apply the normalized Hamming shift after H construction and before `augment_couplings`. Record effective gamma and EMA summaries per layer.

- [ ] **Step 4: Verify GREEN**

Run the command from Step 2 and confirm all selected tests pass.

### Task 4: Stage-wise alternating hooks and updates

**Files:**
- Modify: `solver/hybrid_optimizer.py`
- Modify: `tests/test_ising_binary_mode.py`

**Interfaces:**
- Produces: `stage_names: tuple[str, ...]`
- Produces: `active_stage: str`
- Produces: `stage_update_counts: dict[str, int]`
- Constructor control: `stage_wise: bool = True`

- [ ] **Step 1: Write failing deterministic-stage tests**

Test BResNet grouping into `layer1/layer2/layer3`, MNIST top-level grouping, inactive-hook filtering, one-stage weight changes, round-robin advancement, and the all-layer ablation when `stage_wise=False`.

- [ ] **Step 2: Verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_ising_binary_mode.py -k "stage_wise" -q`

Expected: failures because stage grouping and filtering do not exist.

- [ ] **Step 3: Implement stage ownership**

Compute groups once during optimizer construction. Hooks ignore inactive names. `step()` iterates only active names, clears records, increments the active count, and advances after a successful update.

- [ ] **Step 4: Verify GREEN**

Run the command from Step 2 and confirm all selected tests pass.

### Task 5: Runtime simplification and chunked normal equations

**Files:**
- Modify: `solver/hybrid_optimizer.py`
- Modify: `training.py`
- Modify: `tests/test_ising_binary_mode.py`

**Interfaces:**
- Produces: `_conv_normal_equations(X, Z, module, max_patch_rows=65536) -> tuple[J, H]`
- Produces: epoch timing totals from CPU timers or deferred CUDA event pairs

- [ ] **Step 1: Write failing chunk-equivalence and hook-memory tests**

Compare chunked J/H with a small unchunked `F.unfold` reference. Assert hooks store only `X` and `dZ`, not `Z`.

- [ ] **Step 2: Verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_ising_binary_mode.py -k "chunked_normal_equations or hook_record" -q`

Expected: missing helper and retained `Z` failures.

- [ ] **Step 3: Implement chunked accumulation and deferred timing**

Unfold input in batch chunks chosen from output spatial size and `max_patch_rows`, accumulate `X^T X` and `X^T Z`, and normalize once. Replace phase-level CUDA synchronizations with CUDA event pairs resolved once at epoch end.

- [ ] **Step 4: Delete dead optimizer branches and verify GREEN**

Remove unused shadow binary/fixed-point methods and duplicate helpers. Run the command from Step 2.

### Task 6: Lean configuration and history contract

**Files:**
- Modify: `main.py`
- Modify: `training.py`
- Modify: `configs/train_mnist_ising.toml`
- Modify: `tests/test_cli.py`
- Modify: `tests/test_factory.py`
- Modify: `tests/test_ising_binary_mode.py`

**Interfaces:**
- CLI/config: `ising_gamma`, `ising_target_ema_decay`, `ising_stage_wise`
- Removes: `ising_target_domain`, `ising_force_bound_coeff`, `ising_force_target_bound`, `ising_coupling_quant_target`, split quantization choices

- [ ] **Step 1: Write failing CLI/factory tests**

Assert new defaults and options, active gamma forwarding, Boolean stage-wise parsing, allowed whole-augmented methods, and rejection/removal of dead options.

- [ ] **Step 2: Verify RED**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_cli.py tests/test_factory.py tests/test_ising_binary_mode.py -k "gamma or ema or stage or quant" -q`

- [ ] **Step 3: Simplify configuration and history**

Wire the three controls through `TrainConfig`, CLI/TOML, `build_optimizers`, logs, status, checkpoints, and history. Replace ignored fields with active stage/proximal/EMA summaries.

- [ ] **Step 4: Verify GREEN and run full regression**

Run: `.\.venv\Scripts\python.exe -m pytest -q`

Expected: zero failures.

### Task 7: Smoke and formal MNIST/CIFAR-10 experiments

**Files:**
- Create: `tools/modernized_ising_comparison.py`
- Generate ignored outputs under: `outputs/modernized_ising_comparison/`

**Interfaces:**
- Produces: per-run histories, `all_results.csv`, `summary.csv`, `run_manifest.json`, and a Markdown report

- [ ] **Step 1: Write a dry-run/test for experiment matrix generation**

Add a test that verifies paired classic, Ising ablation, and modernized Ising cases for both datasets and seeds `2026, 2027, 2028` without launching training.

- [ ] **Step 2: Verify RED, implement the runner, verify GREEN**

Run the dry-run test before and after implementation. The runner must resume completed cases and record failures explicitly.

- [ ] **Step 3: Run 3-epoch smoke tests**

Run one seed for each dataset and mode with capped diagnostics first, then uncapped 3-epoch runs. Require finite losses, valid history, active stage rotation, and whole-`J_aug` quantization records.

- [ ] **Step 4: Run formal 50-epoch three-seed experiments**

Execute classic, Ising ablation, and modernized Ising cases for MNIST and CIFAR-10. Do not substitute failed cases.

- [ ] **Step 5: Aggregate and verify results**

Report accuracy, AUC, late drop, runtime, Ising time, and peak GPU memory. Re-run `.\.venv\Scripts\python.exe -m pytest -q` and compile all tracked Python files before completion.

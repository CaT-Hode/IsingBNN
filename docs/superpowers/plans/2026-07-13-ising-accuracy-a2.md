# Ising Accuracy A2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Correct target RMS scaling, add residual-scaled Hamming regularization, and quantify the remaining whole-`J_aug` INT8 loss against matched unquantized references.

**Architecture:** `DynamicTargetQUBOOptimizer` remains the owner of target construction, trust-field construction, and diagnostics. Training configuration wires two new scale controls. A resumable experiment runner creates paired `none` and `int_sym_augmented/8-bit` cases with identical seeds and A2 settings.

**Tech Stack:** Python 3.13, PyTorch/CUDA, torchvision, pytest, argparse/TOML, CSV/JSON.

## Global Constraints

- Always construct the complete fixed-spin `J_aug`.
- Hardware-target cases apply one whole-`J_aug` INT8 quantization call.
- Reference cases use the same complete `J_aug` with `coupling_quant_method="none"`.
- Preserve stage-wise alternating and parallel probabilistic pSA updates.
- Do not add Metropolis or serial accept/reject logic.
- Do not add split J/H quantization or old full-`H` gamma compatibility.
- RMS-domain floor defaults to `1e-8`; target-step RMS maximum defaults to `0.25`.
- Existing formal50 output directories are immutable.
- Run Python through `.venv\Scripts\python.exe`.

---

## File Map

- Modify `solver/hybrid_optimizer.py`: RMS normalization, target-step limiting, residual Hamming field, diagnostics.
- Modify `main.py`: constructor wiring and CLI.
- Modify `training.py`: `TrainConfig`, logs, history.
- Modify `configs/train_mnist_ising.toml`: explicit A2 defaults.
- Modify `tests/test_ising_binary_mode.py`: mathematical and whole-`J_aug` tests.
- Modify `tests/test_cli.py`: configuration/history tests.
- Create `tools/ising_accuracy_a2_experiments.py`: paired, resumable experiment runner.
- Create `tests/test_ising_accuracy_a2_experiments.py`: case and summary tests.
- Create `docs/Ising_Accuracy_A2_Report.md`: final evidence report.

### Task 1: Correct target RMS normalization

**Files:**
- Modify: `solver/hybrid_optimizer.py:26-58,104-119,549-588`
- Test: `tests/test_ising_binary_mode.py:348-398`

**Interfaces:**
- Add constructor fields `target_rms_floor: float = 1e-8` and `target_step_rms_max: float | None = 0.25`.
- Add `_target_step(layer_name, module, grad_binary) -> Tensor`.
- Expose raw RMS, divisor, floor-hit rate, normalized RMS, and target-step RMS in `state_summary()`.

- [ ] **Step 1: Write failing RMS-domain tests**

```python
def test_target_rms_floor_is_in_rms_domain():
    model = nn.Sequential(BinaryLinear(2, 1, bias=False))
    opt = DynamicTargetQUBOOptimizer(
        model, RecordingSolver(), eta=0.1,
        target_ema_decay=0.0, target_rms_floor=1e-8,
        target_step_rms_max=None,
    )
    grad = torch.tensor([[1e-7], [3e-7]])
    step = opt._target_step("0", model[0], grad)
    raw_rms = torch.sqrt(grad.square().mean(dim=0, keepdim=True))
    assert torch.allclose(step, 0.1 * grad / raw_rms)
    assert opt.state_summary()["target_floor_hit_rate"]["0"] == pytest.approx(0.0)


@pytest.mark.parametrize("value", [-1.0, float("nan")])
def test_target_rms_floor_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        DynamicTargetQUBOOptimizer(
            nn.Sequential(), RecordingSolver(), target_rms_floor=value
        )
```

- [ ] **Step 2: Verify red**

Run:

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_ising_binary_mode.py -k "target_rms_floor" -v
```

Expected: FAIL because the new argument and method do not exist.

- [ ] **Step 3: Implement RMS-domain flooring**

```python
raw_rms = torch.sqrt(updated).to(dtype=grad_binary.dtype)
divisor = raw_rms.clamp_min(self.target_rms_floor)
normalized = grad_binary / divisor
```

Validate that the floor is finite and non-negative. Remove `sqrt(updated + 1e-8)`.

- [ ] **Step 4: Verify green and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_ising_binary_mode.py -k "target_rms" -v
git add solver/hybrid_optimizer.py tests/test_ising_binary_mode.py
git commit -m "fix: normalize Ising targets in the RMS domain"
```

### Task 2: Add per-channel target-step limiting

**Files:**
- Modify: `solver/hybrid_optimizer.py:549-588`
- Test: `tests/test_ising_binary_mode.py`

**Interfaces:**
- Add `_clip_channel_rms(value, module, max_rms) -> tuple[Tensor, Tensor, Tensor]`.
- `None` disables limiting; numeric limits must be finite and positive.

- [ ] **Step 1: Write failing linear/conv tests**

```python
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
```

- [ ] **Step 2: Verify red**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_ising_binary_mode.py -k "target_step_clip" -v
```

- [ ] **Step 3: Implement channel-RMS rescaling**

```python
reduce_dims = (0,) if isinstance(module, BinaryLinear) else (0, 2, 3)
before = torch.sqrt(value.detach().float().square().mean(dim=reduce_dims, keepdim=True))
scale = (max_rms / before.clamp_min(torch.finfo(before.dtype).tiny)).clamp_max(1.0)
clipped = value * scale.to(value.dtype)
after = torch.sqrt(clipped.detach().float().square().mean(dim=reduce_dims, keepdim=True))
```

Record pre/post RMS and clipped-channel rate.

- [ ] **Step 4: Verify and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_ising_binary_mode.py -k "target_step or target_rms" -v
git add solver/hybrid_optimizer.py tests/test_ising_binary_mode.py
git commit -m "feat: bound per-channel Ising target steps"
```

### Task 3: Implement residual-scaled Hamming

**Files:**
- Modify: `solver/hybrid_optimizer.py:667-672,750-790`
- Test: `tests/test_ising_binary_mode.py:429-485`

**Interfaces:**
- Replace with `_apply_hamming_field(J, H, W_old_bin) -> tuple[Tensor, Tensor]`.
- Effective gamma is per-output `[K,1]`.

- [ ] **Step 1: Write the exact formula test**

```python
def test_hamming_field_uses_gradient_residual_per_channel():
    opt = DynamicTargetQUBOOptimizer(nn.Sequential(), RecordingSolver(), gamma=0.5)
    J = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
    w_old = torch.tensor([[1.0, -1.0], [-1.0, -1.0]])
    h_grad = torch.tensor([[3.0, 4.0], [0.0, 2.0]])
    H = -2.0 * (J @ w_old.t()).t() + h_grad

    actual, effective = opt._apply_hamming_field(J, H, w_old)
    expected = 0.5 * torch.sqrt(h_grad.square().mean(dim=1, keepdim=True))
    assert torch.allclose(effective, expected)
    assert torch.allclose(actual, H - expected * w_old)
```

- [ ] **Step 2: Verify red**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_ising_binary_mode.py -k "gradient_residual_per_channel" -v
```

- [ ] **Step 3: Implement residual scaling**

```python
h_grad = H + 2.0 * (J @ W_old_bin.t()).t()
residual_rms = torch.sqrt(h_grad.detach().float().square().mean(dim=1, keepdim=True))
effective = self.gamma * residual_rms
H_prox = H - effective.to(H.dtype) * W_old_bin
```

Store mean/min/max effective gamma per layer.

- [ ] **Step 4: Prove complete `J_aug` ordering**

Extend the recording-solver integration test:

```python
expected_aug = augment_couplings(J, expected_h)
expected_quantized = quantize_augmented_couplings(
    expected_aug, method="int_sym_augmented", bits=8
).value
assert torch.allclose(recording_solver.last_j_aug, expected_quantized)
```

Also run the same test with `method="none"` and assert the complete unquantized `J_aug` reaches the solver.

- [ ] **Step 5: Verify and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_ising_binary_mode.py -k "hamming or augmented" -v
git add solver/hybrid_optimizer.py tests/test_ising_binary_mode.py
git commit -m "feat: scale Hamming trust from the gradient residual"
```

### Task 4: Wire A2 configuration and history

**Files:**
- Modify: `main.py:122-178,254-277`
- Modify: `training.py:207-253,574-656,747-771,840-868`
- Modify: `configs/train_mnist_ising.toml`
- Test: `tests/test_cli.py:91-125,158-205`

**Interfaces:**
- Add `TrainConfig.ising_target_rms_floor: float = 1e-8`.
- Add `TrainConfig.ising_target_step_rms_max: float | None = 0.25`.
- Record `ising_gamma_scale_mode="residual_rms"`.

- [ ] **Step 1: Write failing CLI/history tests**

```python
def test_cli_parses_a2_scale_controls():
    config = parse_train_config([
        "train", "--mode", "ising", "--dataset", "mnist",
        "--ising_target_rms_floor", "1e-9",
        "--ising_target_step_rms_max", "0.15",
    ])
    assert config.ising_target_rms_floor == pytest.approx(1e-9)
    assert config.ising_target_step_rms_max == pytest.approx(0.15)
```

Extend history assertions for both values and `residual_rms`.

- [ ] **Step 2: Verify red**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_cli.py -k "a2 or scale_controls or gamma_scale" -v
```

- [ ] **Step 3: Add dataclass fields, CLI flags, optimizer wiring, history, and logs**

```python
parser.add_argument("--ising_target_rms_floor", type=float, default=argparse.SUPPRESS)
parser.add_argument("--ising_target_step_rms_max", type=float, default=argparse.SUPPRESS)
```

- [ ] **Step 4: Verify and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_cli.py tests/test_ising_binary_mode.py -q
git add main.py training.py configs/train_mnist_ising.toml tests/test_cli.py
git commit -m "feat: expose A2 target scale controls"
```

### Task 5: Build paired A2 experiment runner

**Files:**
- Create: `tools/ising_accuracy_a2_experiments.py`
- Create: `tests/test_ising_accuracy_a2_experiments.py`

**Interfaces:**
- Add `ExperimentCase`, `build_cases(phase, datasets, epochs, seeds, selected_eta=None, selected_gamma=None)`, and `build_config(case, output_dir)`.
- Write deterministic phase decisions to `selection.json`; later phases accept
  `--selected-eta auto` and `--selected-gamma auto` with an explicit prior
  results directory.
- Quantization variants are `none` and `int_sym_augmented` with 8 bits.

- [ ] **Step 1: Write failing matrix tests**

```python
def test_eta_phase_pairs_quantized_and_unquantized_cases():
    cases = build_cases("eta", ("cifar10",), 20, (2026, 2027, 2028))
    assert len(cases) == 18
    assert {c.eta for c in cases} == {0.05, 0.10, 0.25}
    assert {c.gamma for c in cases} == {0.0}
    assert {c.quant_method for c in cases} == {"none", "int_sym_augmented"}


def test_gamma_phase_includes_zero_control_and_paired_quantization():
    cases = build_cases(
        "gamma", ("cifar10",), 20, (2026,),
        selected_eta=0.10,
    )
    assert len(cases) == 8
    assert {c.gamma for c in cases} == {0.0, 0.02, 0.05, 0.10}
```

- [ ] **Step 2: Verify red**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_ising_accuracy_a2_experiments.py -v
```

- [ ] **Step 3: Implement cases and immutable output naming**

Names must include dataset, eta, gamma, quantization, epochs, and seed. Resume only completed cases with readable history. Write exceptions to `failures.json`.

All A2 cases set:

```python
ising_target_rms_floor=1e-8
ising_target_step_rms_max=0.25
ising_stage_wise=True
ising_coupling_quant_bits=8
ising_update_mode="probabilistic"
```

- [ ] **Step 4: Add paired decision metrics and deterministic selection**

Compute final/best accuracy, AUC, best-to-final gap, max second-half drop, worst tail-5 accuracy, tail-5 standard deviation, raw RMS, floor-hit rate, target-step RMS, Hamming distance, flip rate, quantization relative MSE/zero rate, epoch time, and Ising time. Summary must include paired `INT8 - none` deltas by dataset/eta/gamma/seed. Eta selection ranks deployable INT8 cases by mean AUC descending, final accuracy descending, late drop ascending, worst-seed final accuracy descending, then eta ascending. Gamma selection applies the stability/non-regression gate from Task 7 and writes the selected values plus evidence to `selection.json`.

- [ ] **Step 5: Verify and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_ising_accuracy_a2_experiments.py -q
git add tools/ising_accuracy_a2_experiments.py tests/test_ising_accuracy_a2_experiments.py
git commit -m "feat: add paired A2 accuracy experiments"
```

### Task 6: Full verification and Phase-0 smoke

**Files:**
- Modify only files already in scope if failures expose defects.
- Output: `outputs/ising_accuracy_a2/smoke/`.

- [ ] **Step 1: Run targeted and full tests**

```powershell
& '.venv\Scripts\python.exe' -m pytest tests/test_ising_binary_mode.py tests/test_cli.py tests/test_ising_accuracy_a2_experiments.py -q
& '.venv\Scripts\python.exe' -m pytest -q
```

Expected: zero failures.

- [ ] **Step 2: Run four paired smoke cases**

```powershell
& '.venv\Scripts\python.exe' tools/ising_accuracy_a2_experiments.py --phase smoke --datasets mnist cifar10 --epochs 2 --seeds 2026 --max-train-batches 8 --max-test-batches 2 --output-dir outputs/ising_accuracy_a2/smoke
```

Expected: 2 datasets × 2 quantization modes = 4 completed rows; `failures.json=[]`.

- [ ] **Step 3: Validate smoke invariants**

Assert finite loss/accuracy, floor-hit rate below 1.0 after initialization, post-clip target RMS `<=0.25001`, nonnegative Hamming distance, `ising_gamma_scale_mode=residual_rms`, complete `J_aug` stats for both modes, and quantized-element operations equal zero only for `none`.

- [ ] **Step 4: Route smoke defects back to their owning task**

If smoke fails, stop the experiment phase, add a failing regression test to
Task 1–5 as appropriate, implement the minimal fix, rerun the focused and full
suite, and commit with the owning task's commit message. Do not create an
unscoped smoke-fix commit.

### Task 7: Eta and residual-gamma calibration

**Outputs:**
- `outputs/ising_accuracy_a2/eta20/`
- `outputs/ising_accuracy_a2/gamma20/`

- [ ] **Step 1: Run eta calibration**

```powershell
& '.venv\Scripts\python.exe' tools/ising_accuracy_a2_experiments.py --phase eta --datasets cifar10 --epochs 20 --seeds 2026 2027 2028 --output-dir outputs/ising_accuracy_a2/eta20
```

Expected: 3 eta × 2 quantization modes × 3 seeds = 18 rows, zero failures.

- [ ] **Step 2: Select eta**

Rank hardware-target INT8 cases by mean AUC, final accuracy, late drop, and worst-seed final accuracy. Use the paired unquantized rows to report quantization loss, not to select a nondeployable winner. Reject frozen or non-finite cases.

- [ ] **Step 3: Run gamma calibration**

```powershell
& '.venv\Scripts\python.exe' tools/ising_accuracy_a2_experiments.py --phase gamma --datasets cifar10 --epochs 20 --seeds 2026 2027 2028 --selected-eta auto --selection-input outputs/ising_accuracy_a2/eta20 --output-dir outputs/ising_accuracy_a2/gamma20
```

Expected: 4 gamma × 2 quantization modes × 3 seeds = 24 rows, zero failures.

- [ ] **Step 4: Select A2 gamma**

A positive gamma must improve late-drop/tail risk without materially reducing INT8 AUC or final accuracy versus gamma zero. If none passes, report that residual Hamming is unsupported and retain gamma zero as the accuracy control rather than forcing A2 success.

### Task 8: Formal paired confirmation and report

**Files:**
- Output: `outputs/ising_accuracy_a2/formal50/`
- Create: `docs/Ising_Accuracy_A2_Report.md`

- [ ] **Step 1: Run selected settings on MNIST and CIFAR-10**

```powershell
& '.venv\Scripts\python.exe' tools/ising_accuracy_a2_experiments.py --phase formal --datasets mnist cifar10 --epochs 50 --seeds 2026 2027 2028 --selected-eta auto --selected-gamma auto --selection-input outputs/ising_accuracy_a2/gamma20 --output-dir outputs/ising_accuracy_a2/formal50
```

Expected: 2 datasets × 2 quantization modes × 3 seeds = 12 rows, zero failures.

- [ ] **Step 2: Compare against immutable formal50 baselines**

Join by dataset/seed against `outputs/modernized_ising_comparison/formal50/all_results.csv`. Report paired A2-vs-current and INT8-vs-none deltas for accuracy, AUC, late drop, tail risk, runtime, memory, RMS diagnostics, Hamming distance, flip rate, and quantization error.

- [ ] **Step 3: Write report with conservative claims**

State separately whether A2 improves target optimization, whether residual gamma improves stability, and how much whole-`J_aug` INT8 costs relative to none. The unquantized case is a software reference, never a hardware deployment result.

- [ ] **Step 4: Final verification and commit**

```powershell
& '.venv\Scripts\python.exe' -m pytest -q
git diff --check
git status --short --branch
git add docs/Ising_Accuracy_A2_Report.md
git commit -m "docs: report paired Ising accuracy A2 results"
```

---

## Plan Self-Review

- Spec coverage: target floor, clipping, residual gamma, diagnostics, paired unquantized references, whole-`J_aug` INT8, smoke, calibration, formal confirmation, and failure handling all have explicit tasks.
- Placeholder scan: no unresolved placeholder tokens, generic error-handling
  steps, unspecified test requests, or measured-value substitutions remain;
  phase decisions flow through validated `selection.json` files.
- Type consistency: constructor fields and helper signatures are identical across tasks.
- Hardware boundary: both references construct complete `J_aug`; only the target case quantizes it, and the pSA solver API is unchanged.

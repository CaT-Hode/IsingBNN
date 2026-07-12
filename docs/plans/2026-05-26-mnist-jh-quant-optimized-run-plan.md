# MNIST J/H Quantization Optimized Run Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 在 MNIST Ising direct 路径中系统评估 J/H 低精度量化，覆盖 int8/int6/int4、fp8、J/H target 消融、计算量统计与 100epoch 长程复核。

**Architecture:** 量化只发生在 raw `J/H` 进入 solver 前，不改变模型、学习率、p-bit 更新和 actual 训练语义。实验采用门控式运行：先选 baseline，再在强 baseline 上完整跑 bit/method 网格，再做跨 baseline 和 20/100epoch 复核。

**Tech Stack:** PyTorch, torch.compile/inductor, fake quantize-dequantize J/H, CSV/JSON history, matplotlib plots.

---

### Task 1: Protocol Smoke

**Files:**
- Use: `tools/mnist_jh_precision_quant_sweep.py`
- Output: `outputs/experiments/mnist_jh_precision_quant_sweep/`

**Command**

```powershell
uv run python tools\mnist_jh_precision_quant_sweep.py --profile smoke --reuse
```

**Expected**

- 13 个 1epoch run。
- 每个 history 都满足 `compile_model=True`, `compile_active=True`, `drop_last_train=True`。
- actual Ising 的 `effective_weight_grad_required=True`。
- frozen-scale control 的 `effective_weight_grad_required=False`。

### Task 2: Baseline Gate

**Purpose:** 先比较 `current` 与 `legacy_migrated_s4` 的非量化 5epoch 表现，避免对弱 baseline 做完整量化网格。

**Command**

```powershell
uv run python tools\mnist_jh_precision_quant_sweep.py --profile opt_stage1_baseline --reuse
```

**Expected**

- 3 个 run：classic 5epoch、current none、legacy_migrated_s4 none。
- 后续 `opt_stage2_broad` 自动选择 final/best/AUC/loss 联合排序更优的 baseline。

### Task 3: Full Bit/Method Sweep On Selected Baseline

**Purpose:** 这是 int6/int4 的主筛选阶段。覆盖所有 int/log 方法的 8/6/4bit，并单独比较 fp8_e4m3/fp8_e5m2。

**Command**

```powershell
uv run python tools\mnist_jh_precision_quant_sweep.py --profile opt_stage2_broad --reuse
```

**Expected**

- 18 个 5epoch Ising run：`none`、5 类 int/log 方法 x `[8,6,4]`、2 类 fp8。
- 输出 bit-vs-acc 图和 fp8-vs-int8 图。

### Task 4: Cross-Baseline Check

**Purpose:** 把 `none / best int8 / best int6 / best int4 / fp8_e4m3 / fp8_e5m2` 迁移到另一个 baseline，判断量化结论是否依赖 baseline 参数。

**Command**

```powershell
uv run python tools\mnist_jh_precision_quant_sweep.py --profile opt_stage3_cross --reuse
```

**Expected**

- 约 6 个 5epoch run；如果前序结果缺失，只会生成 fallback 候选，必须先补 Task 2-3。

### Task 5: Formal 20epoch Review

**Purpose:** 将短程筛选提升到正式口径，强制包含非量化、最佳 int8、最佳 int6、最佳 int4、fp8_e4m3、fp8_e5m2 和 classic。

**Command**

```powershell
uv run python tools\mnist_jh_precision_quant_sweep.py --profile opt_stage4_formal20 --reuse
```

**Expected**

- 约 7-10 个 20epoch run。
- 以 final/best acc、AUC、loss、tail5 std、second-half drop、compute proxy 联合排序。

### Task 6: J/H Target Sensitivity

**Purpose:** 对最佳 int6 与 int4 测 `both/J_only/H_only`，拆分低比特误差来自 J 还是 H。

**Command**

```powershell
uv run python tools\mnist_jh_precision_quant_sweep.py --profile opt_stage5_target --reuse
```

**Expected**

- 最多 6 个 20epoch run。
- 若 `J_only` 明显优于 `H_only`，说明 H 更敏感；反之说明 J 的谱结构更敏感。

### Task 7: Frozen Scale Compute Control

**Purpose:** 只估计计算上限，不参与主线 accuracy 排名。

**Command**

```powershell
uv run python tools\mnist_jh_precision_quant_sweep.py --profile opt_stage6_frozen --reuse
```

**Expected**

- 约 2 个 5epoch run。
- 检查 frozen-scale 是否实际把 effective weight grad MAC 降为 0，以及 accuracy 是否明显崩坏。

### Task 8: Long 100epoch Run

**Purpose:** 将最佳量化 Ising、非量化 Ising 与 classic 扩展到连续 100epoch。

**Command**

```powershell
uv run python tools\mnist_jh_precision_quant_sweep.py --profile opt_stage7_long100 --reuse
```

**Expected**

- 3 个 100epoch run。
- 正式比较长期 final/best/AUC/loss/stability。

### Task 9: Multi-Seed Confirmation

**Purpose:** 对 100epoch 进入项补 seed 2027/2028，形成 mean/std 结论。

**Command**

```powershell
uv run python tools\mnist_jh_precision_quant_sweep.py --profile opt_stage8_multiseed --reuse
```

**Expected**

- seed 2026 复用 Task 8，新增 seeds 2027/2028。
- 报告中按 mean/std 写最终结论。

### One-Command Run

仅在确认机器可持续运行时使用：

```powershell
uv run python tools\mnist_jh_precision_quant_sweep.py --profile optimized_all --reuse
```

### Verification

```powershell
uv run python -m py_compile tools\mnist_jh_precision_quant_sweep.py training.py solver\hybrid_optimizer.py solver\quantization.py
uv run pytest tests -q
```

### Notes

- int6/int4 不在 smoke 里；它们从 `opt_stage2_broad` 开始完整进入实验矩阵。
- `frozen_scale_control` 改变训练语义，只用于计算量上限。
- 所有正式结论必须来自完整连续 run，不接受拼接 history。

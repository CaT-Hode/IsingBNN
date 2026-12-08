# Phase A & Phase B 架构加速、曲率对齐 INT8 算法与 BNext 实验报告

> **实证口径边界**：本报告中的 INT8 量化均为 PyTorch 浮点域 fake quantize-dequantize，用于严格验证单标度整矩阵 `J_aug` INT8 硬件映射的数值鲁棒性与精度边界，软件实测 CUDA 耗时与显存不等同于真实整数内核或 VCMA-MTJ 物理芯片实测指标。本节消融数据为单种子（`seed=2026`）15-epoch 诊断消融结果，用于指导后续 50-epoch 长程收敛与多种子正式确认。

---

## 1. 背景与根因诊断

对既有 Phase 3 与 A2 50-epoch 冻结实验日志的深度审计揭示了此前 CIFAR-10 Ising 与 Classic 之间 `19.92 pp` 精度差距的真实根因：

1. **未量化 Ising 实际处于 0/50 轮二值冻结态**：`accepted_hamming = 0.000000` 贯穿全部 50 轮，训练过程仅靠连续层（Stem/Head/Shortcut/BN/scale）学习（`65.24%`）。原因在于单自旋翻转能垒为 $4 J_{ii} \approx 4.0$，而 `target_step_rms_max = 0.25` 对应的局部残差场 $|r|_{\text{rms}} \approx 0.0008\text{–}0.0031$，比能垒低 300×–2500×。
2. **单列固定自旋整矩阵 INT8 动态范围劫持**：在 $H = r - 2 W_{\text{old}} J$ 中，外场半值 $|H/2| \approx 5\text{–}24$，而 $J$ 非对角耦合 $|J_{\text{off}}| \approx 0.19\text{–}0.84$。单列固定自旋（`pins=1`）下的整矩阵 `J_aug` 单标度 INT8 量化使 `layer3` 出现 `max_zero_rate = 0.998` 与严重噪声翻转（`dL_cur = +0.231`, `dL_nxt = +0.538`）。
3. **力标度 `1/fan_in` 压制深层更新**：在 `layer3`（`fan_in = 1008`）中 `beta * force` 被压缩至 `0.0017–0.0167`，叠加高并行更新率 `update_prob = 0.75` 导致退火低效。

---

## 2. Phase A：零误差纯工程加速与架构精简

在不改变默认超参及既有 `trajectory_fingerprint` 的前提下，完成了 4 项工程重构：

1. **零复制因子化整矩阵量化与单 GEMM pSA**（`solver/quantization.py`、`solver/cuda_ising.py`）：
   - `quantize_factored_couplings` 与 `solve_batch_factored` 利用 $J_0$ 跨 $K$ 个输出通道共享的结构，消除 `[K, N+m, N+m]` 的 $K$ 倍复制，并以单次 cuBLAS `S @ J0_t` 与跨 sweep `JS` 缓存将矩阵乘从 `1 + 2S` 次降至 `1 + S` 次。
2. **直接残差投影与零同步热路径**（`solver/hybrid_optimizer.py`）：
   - 通过 `_conv_gram_and_residual` 直接由 $r = \frac{2}{M} X^\top \Delta Z$ 构造 $H = r - 2 W_{\text{old}} J$，省去所有二值层冗余二次 `F.conv2d`；将热路径 `.item()` / `.cpu()` 同步降至 0。
3. **后置 `scale` 乘法消除二值权重梯度 MACs**（`models/bnn.py`）：
   - `BinaryConv2d` / `BinaryLinear` 在 `direct` 模式下改为 `F.conv2d(x, W_bin) * scale`，前向与 `fixed_weight()` 等价而反向彻底免除 `conv2d_backward_weight`。
4. **模块拆分与死代码清理**：
   - 拆出 `solver/diagnostics.py`（`IsingDiagnosticsRecorder`），迁移 checkpoint 校验/构造至 `training_state.py`，移除 `QuantizeINT8Linear` / `MNISTBNextLight` 死类，启用 `pin_memory` + `persistent_workers` + `atomic_copy_file` 去重落盘。

### Phase A GPU 实测加速对比（CIFAR-10, `bs=256`, `stage_wise=True`）

| 测试项 | 改造前 | Phase A 改造后 | 变化 |
|---|---:|---:|---|
| `layer3.0.conv2` 求解器单次调用（`K=112, N=1008, S=4`） | `33.94 ms` | `1.83 ms` | **18.6× 加速** |
| 二值卷积前向+反向（后置 `scale`） | `0.411 ms` | `0.321 ms` | **1.28× 加速** |
| 端到端 10-batch `ising_step` 均值 | `49.8 ms/batch` | `20.5 ms/batch` | **2.43× 加速** |
| 端到端峰值显存 `peak_alloc` / `peak_res` | `4,643.5 MB` / `6,780.0 MB` | `1,143.1 MB` / `1,558.0 MB` | **-75.4% / -77.0%** |
| 完整单 Epoch 耗时（CIFAR-10 Shallow-Wide） | `39.27 s/ep` | `11.43–13.29 s/ep` | **3.0×–3.44× 加速** |

---

## 3. Phase B：曲率对齐 BOP、16-Pin 整矩阵 INT8 与 BNext 架构

1. **曲率对齐残差与 4-bit BOP 动量**：引入 `ising_residual_scale_mode="curvature_aligned"`（`alpha=1.4`）与 `ising_accumulator_scale_mode="curvature_aligned"`（`mu=2.6`），按局部曲率 $J_{\text{diag}}$ 对齐翻转能垒，并随 `_eta_schedule_factor()` 余弦退火。
2. **多固定自旋列整矩阵 INT8（`m=16`）与外场离群裁剪**：引入 `ising_fixed_spin_pins=16` 与 `ising_h_clip_ratio=3.0`，将 $H/2$ 均摊至 $m=16$ 个固定 `+1` 自旋列（每列 $H/(2m)$），严格维持 **100% 单标度整矩阵 `J_aug` INT8 契约**，将 `max_zero_rate` 由 `0.1075–0.998` 压降至 `0.004`。
3. **自适应力标度与低更新率退火**：引入 `ising_force_scale_mode="ema_force_rms"`，配合 `sweeps=10`、`beta 1.5 -> 6.0`、`update_prob=0.10`。
4. **真 BNext 架构（`CIFARShallowWideBNext`）**：在 `models/bnn.py` 实现 `InfoRCP2d` 通道重耦合门控、逐卷积残差与 `AvgPool2d` 下采样，维持 `91.5%` 二值权重占比（`269,568` 二值参数 + ~10k Info-RCP 连续门控参数）。

---

## 4. 15-Epoch 诊断消融实验结果（CIFAR-10, `seed=2026`）

前置 3-epoch 探针已验证多 pin 必要性：同配置下 `pins=1` INT8 仅 `38.79%`（`dL_cur=+0.0236, dL_nxt=+0.0385`），切换至 `pins=16` 立刻升至 `48.68%`（`dL_cur=-0.0068, dL_nxt=-0.0041`，净增 `+9.89 pp`）。

完整 8 组 15-epoch 消融对比（脚本：`tools/ising_phase_b_ablation.py`）：

| 用例 | 模型 | 配置 | Final Acc | AUC | Late Drop | Stage Flip (`L1/L2/L3`) | Max `qz` | `dL_cur` | `dL_nxt` | Epoch 耗时 | Peak Alloc |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `ctrl0_frozen_sw` | `shallow_wide` | 冻结二值下界 | `59.16%` | `770.4` | `0.12 pp` | `0 / 0 / 0` | `0.000` | — | — | `9.85 s` | `1,295 MB` |
| `ctrl1_phase3_int8_sw` | `shallow_wide` | 旧 Phase 3 INT8（1-pin） | `57.70%` | `727.5` | `0.43 pp` | `0 / 0 / 0.0161` | `0.1075` | `+0.2308` | `+0.5375` | `13.29 s` | `1,294 MB` |
| `exp2b_curv_int8_p16_sw` | `shallow_wide` | 温和驱动 (`α=0.8, μ=2.0, m=16`) | `66.14%` | `867.7` | `4.82 pp` | `0.0010 / 0.0009 / 0.0005` | `0.0055` | `-0.0045` | `+0.0006` | `13.03 s` | `1,294 MB` |
| **`exp2c_curv_strong_int8_p16_sw`** | `shallow_wide` | **强驱动 v2 (`α=1.4, μ=2.6, m=16`)** | **`68.50%`** | **`891.1`** | **`0.18 pp`** | **`0.0050 / 0.0037 / 0.0021`** | **`0.0046`** | **`-0.0162`** | `+0.0025` | **`11.43 s`** | `1,294 MB` |
| `exp3a_frozen_bnext` | `bnext` | 冻结二值 BNext | `70.62%` | `917.6` | `2.48 pp` | `0 / 0 / 0` | `0.000` | — | — | `12.78 s` | `1,422 MB` |
| `exp3b_curv_int8_p16_bnext` | `bnext` | 温和驱动 (`m=16`) | `74.12%` | `985.9` | `1.41 pp` | `0.0009 / 0.0010 / 0.0006` | `0.0038` | `-0.0036` | `+0.0015` | `14.72 s` | `1,420 MB` |
| **`exp3d_curv_strong_int8_p16_bnext`** | **`bnext`** | **v2 旗舰整矩阵 16-pin INT8** | **`76.65%`** | **`1010.6`** | **`1.04 pp`** | **`0.0057 / 0.0035 / 0.0023`** | **`0.0041`** | **`-0.0189`** | **`-0.0025`** | **`11.93 s`** | `1,421 MB` |
| `exp3c_classic_bnext` | `bnext` | Classic STE 参考上界 | `81.18%` | `1061.2` | `0.01 pp` | — | — | — | — | `8.81 s` | `1,140 MB` |

对应标准化配方已沉淀至 `configs/train_cifar_bnext_ising_v2.toml` 与 `configs/train_cifar_shallow_wide_ising_v2.toml`，后续长程收敛与数学精调结果将在第 5 节持续补充。

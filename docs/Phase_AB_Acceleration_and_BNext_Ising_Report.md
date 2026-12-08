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

对应标准化配方已沉淀至 `configs/train_cifar_bnext_ising_v2.toml` 与 `configs/train_cifar_shallow_wide_ising_v2.toml`。

---

## 5. 50-Epoch 长程收敛观察与 Phase C 整矩阵 INT8 数学优化（v3）

为观察完整余弦退火收敛趋势并挖掘 INT8 精度边界内的数学可优化空间，我们在 `CIFARShallowWideBNext`（`seed=2026`）上完成了 **50-epoch 基线收敛追踪 → 实测误差拆解 → 25-epoch 受控数学消融 → 50-epoch v3 确认** 全链条验证。

### 5.1 50-Epoch v2 基线暴露的两大数学瓶颈

1. **INT8 初始力抵消噪声与等值多 pin 舍入误差**：
   在完整 `J_aug` 单标度对称 INT8（`scale = s`）下，由于外场 $H = -2 W_{\text{old}} J + \tilde{r}_{\text{mem}}$，在初态 $w = W_{\text{old}}$ 处存在两项显著量化误差：
   $$f_{\text{INT8}}(W_{\text{old}}) - f_{\text{exact}}(W_{\text{old}}) = \underbrace{-2 W_{\text{old}}(\hat{J}_0 - J_0)}_{O(\sqrt{N} \cdot s)} \;\underbrace{-\; (2 m \hat{h} - H)}_{O(m \cdot s)}$$
   在 50-epoch 已训练 checkpoint 上实测（`m=16`, `h_clip_ratio=3.0`），`layer3.0.conv1` 初始力噪声高达 **`Err_std = 0.5538, Err_max = 2.0082`**（达到整条翻转能垒 $2 J_{\text{diag}} \approx 1.84$ 量级！）。
2. **余弦退火后半程硬冻结与分阶段吞吐瓶颈**：
   - 在 v2 50-epoch 轨迹中，Epoch 35–50 期间 `eta_factor -> 0` 使 `layer1/layer2` 提前进入 `0.00000` 冻结，同时 `stage_wise=True` 使每层仅获得 AdamW 1/3 的更新次数（65 次/轮 vs 195 次/轮）。

### 5.2 三项严格单标度整矩阵 INT8 数学改进

1. **量化一致外场（QCF）+ 平衡拆分多 pin 编码（`ising_quant_field_correction=true`, `h_clip_ratio=None`）**：
   - **QCF**：使用已量化 $\hat{J}_0$ 构造补偿外场 $H_{\text{QCF}} = H + 2 W_{\text{old}}(J_0 - \hat{J}_0)$，消除 $O(\sqrt{N}\cdot s)$ 抵消噪声（预留 1 LSB 余量 `denom = qmax - 1` 保证零截断饱和）。
   - **平衡拆分多 pin**：将总整数预算 $Q = \operatorname{clip}(\operatorname{round}(\tfrac{1}{2} H_{\text{QCF}} / s), -m q_{\max}, +m q_{\max})$ 拆为 $r = Q \bmod m$ 列存放 $\lfloor Q/m \rfloor + 1$、其余 $m - r$ 列存放 $\lfloor Q/m \rfloor$。矩阵 `[K, N+m, N+m]` 的每个元素仍严格为单标度 `[-127, 127]` INT8 整数，但 $H$ 的有效舍入误差由 $\pm m s$ 降至 $\pm s$（免费获得 **4-bit / 16×** 外场精度）。
   - **实测已训练 BNext checkpoint 初始力误差对比（`m=16`, 严格同单标度 INT8）**：

| 层 | $N$ | 当前 `Err_std` / `Err_max` | **QCF + 拆分 pin `Err_std` / `Err_max`** | 误差缩减倍数 |
|---|---:|---:|---:|---:|
| `layer1.0.conv1` | 288 | `0.1557` / `0.5710` | **`0.0066` / `0.0116`** | **23.4× / 49.4×** |
| `layer2.0.conv2` | 576 | `0.2737` / `1.3434` | **`0.0096` / `0.1074`** | **28.6× / 12.5×** |
| `layer3.0.conv1` | 576 | `0.5538` / `2.0082` | **`0.0128` / `0.3494`** | **43.4× / 5.7×** |
| `layer3.0.conv2` | 1008 | `0.3932` / `1.8332` | **`0.0111` / `0.1649`** | **35.5× / 11.1×** |

2. **逐坐标对角曲率对齐（`ising_residual_scale_mode="curvature_aligned_diag"`）**：
   以 `[1, N]` 向量 `J.diag()` 取代层均值标量，使 `3×3` 卷积角点（$J_{ii}=0.766$）、边点（$0.875$）与中心点（$1.000$）严格对齐各自的局部翻转能垒 $2 J_{ii}$。
3. **调参规律发现：延长中程探索窗口 + 保证尾期自然收口 + 全阶段更新**：
   25-epoch 受控消融清晰揭示了关键物理规律（`tools/ising_phase_c_math_ablation.py`）：

### 5.3 25-Epoch 受控数学消融矩阵（`CIFARShallowWideBNext`, `seed=2026`）

| 用例 | 关键改动 | Final Acc | Best Acc | Train Loss | AUC | Late Drop | `late_ham` | `dL_cur` | `dL_nxt` | 耗时/ep |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c0_base_v2_p16` | v2 基线 (`stage_wise=True, m=16, clip=3`) | `79.22%` | `79.22%` | `0.5147` | `1772.4` | `2.11 pp` | `0.00002` | `-0.0151` | `+0.0006` | `16.9 s` |
| `c1_qcf_noclip_p16` | **+ QCF & 平衡拆分 pin（无 clip, 同 `m=16`）** | **`79.68%`** | **`79.68%`** | `0.5087` | `1773.2` | **`0.39 pp`** | `0.00000` | `-0.0160` | **`-0.0028`** | `17.7 s` |
| `c2_qcf_diag_floor_p16` | + `diag` + `acc_eta_floor=0.82`（尾期过活跃反例） | `78.64%` | `79.01%` | `0.5462` | `1760.4` | `0.41 pp` | `0.00359` | `-0.0279` | `+0.0019` | `17.7 s` |
| `c4_qcf_diag_floor_p32` | 同 `c2` 改 `m=32`（`+0.30 pp`, `qz` 减半至 `0.0028`） | `78.94%` | `79.44%` | `0.5401` | `1762.1` | `0.72 pp` | `0.00368` | `-0.0280` | `+0.0031` | `17.0 s` |
| `c3_allstage_qcf_diag_floor_p16` | `stage_wise=False` + `acc_floor=0.84`（尾期扰动） | `80.74%` | `81.37%` | `0.4760` | `1832.9` | `2.38 pp` | `0.00318` | `-0.0511` | `-0.0007` | `36.0 s` |
| **`c7_stagewise_qcf_diag_settle_p16`** | **快分阶段 v3 (`QCF+diag+μ=3.2+自然收口`)** | **`80.58%`** | **`80.58%`** | **`0.4851`** | **`1793.8`** | **`0.31 pp`** | `0.00000` | `-0.0220` | `+0.0024` | **`15.8 s`** |
| **`c6_allstage_qcf_diag_settle_p16`** | **旗舰全阶段 v3 (`stage_wise=False+QCF+diag+μ=3.2+自然收口`)** | **`82.94%`** | **`82.94%`** | **`0.4167`** | **`1835.2`** | `2.90 pp` | `0.00000` | **`-0.0477`** | **`-0.0019`** | `34.8 s` |
| `ref_classic_bnext` | Classic STE 参考上界 | `83.88%` | `84.02%` | `0.3288` | `1885.2` | `0.22 pp` | — | — | — | `12.3 s` |

> **核心调参机制结论**：在退火末期强制维持 `acc_eta_floor >= 0.82` 会让二值权重在 `lr -> 0` 时持续翻转（`late_ham ≈ 0.0036`），破坏 BN 统计量与连续层精调；正确做法是保持 **`acc_eta_floor = 0.0`**，通过适度提高 `accumulator_mu`（`2.6 -> 3.2`）配合 `beta_init` 余弦升温（`1.5 -> 3.0`）将有效探索窗延展至前 ~65% 轮次，同时让最后 ~25% 轮次自然收口至 `late_ham = 0.00000`。

### 5.4 50-Epoch 长程收敛最终对比（CIFAR-10, `CIFARShallowWideBNext`, `seed=2026`）

| 方法 / 配方 | 协议与精度 | Final Acc | Best Acc | vs Classic 差距 | Train Loss | AUC (50ep) | Late Drop | Max `qz` | 耗时/ep | Peak Alloc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧 Phase 3 基线 (`ShallowWideBNN`) | 1-pin INT8 + 4-bit acc (3-seed) | `63.33%` | — | `-19.92 pp` | — | — | `4.82 pp` | `0.998` | `39.3 s` | `4,644 MB` |
| `v2` (`train_cifar_bnext_ising_v2.toml`) | 16-pin INT8, `stage_wise=True` | `82.29%` | `82.29%` | `-3.27 pp` | `0.3969` | `3754.8` | `2.05 pp` | `0.0046` | `16.8 s` | `1,421 MB` |
| **`v3-fast`** (`train_cifar_bnext_ising_v3_fast.toml`) | **16-pin QCF+SplitPin INT8, `stage_wise=True`** | **`83.22%`** | **`83.22%`** | **`-2.34 pp`** | **`0.3738`** | **`3756.1`** | **`0.79 pp`** | `0.0082` | **`15.7 s`** | **`1,421 MB`** |
| **`v3` 旗舰** (`train_cifar_bnext_ising_v3.toml`) | **16-pin QCF+SplitPin INT8, `stage_wise=False`** | **`84.87%`** | **`85.02%`** | **`-0.69 pp`** | **`0.3243`** | **`3862.0`** | **`0.61 pp`** | **`0.0047`** | `34.1 s` | `1,701 MB` |
| `Classic STE BNext` | FP32 潜权重 + STE 参考上界 | `85.56%` | `85.68%` | `0.00 pp` | `0.2258` | `3965.2` | `0.54 pp` | — | `12.2 s` | `1,141 MB` |

- **收敛趋势清晰平稳**：`v3` 旗舰在 Epoch 25 即达 `80.67%`（反超同时期 Classic `79.95%`），Epoch 40 达 `84.75%`（距 Classic `84.84%` 仅 `0.09 pp`），Epoch 45–50 稳定收敛在 **`84.84%–84.90%`**（best **`85.02%`**，终态 **`84.87%`**），在严格单标度整矩阵 16-pin INT8 约束下将与 FP32-STE 的差距由最初的 `19.92 pp` 压缩至 **`0.69 pp`**！
- **后续可进一步探索的数学方向**（均在 INT8 精度边界内）：
  1. 在 `v3` 上执行 3-seed 正式多种子确认（并测试 `m=32` 在 50-epoch 下的额外 `~0.3 pp` 收益）；
  2. 为 `stage_wise=True` 探索「跨步累加器投票持续累积」（非活跃 stage 仍接收当前 batch 的 4-bit 投票但不启动求解器），有望以 `stage_wise=True` 的 `15.7 s/ep` 耗时逼近 `stage_wise=False` 的 `84.87%` 精度；
  3. 对 `J` 引入轻度 Tikhonov 对角阻尼 $J_{\text{reg}} = J + \lambda \bar{J}_{\text{diag}} I$（仅改对角能垒、零改动 `J_0` 硬件矩阵），进一步抑制病态 batch 的非对角耦合放大。

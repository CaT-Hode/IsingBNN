# MNIST Ising J/H 精度量化与计算量分析报告

## 协议

- J/H 量化点固定为 raw `J/H` 进入 solver 前。
- 当前 actual Ising 不声称省掉 effective weight-gradient 主 MAC，因为 scale 仍可训练。
- `frozen_scale_control` 是改变训练语义的计算上限对照，不作为主线 accuracy 结论。
- 所有正式 run 要求 `compile_model=True`, `compile_active=True`, `drop_last_train=True`。
- `legacy_migrated_s4` 只迁移旧 beta/update_prob/eta 取向；sweeps 改为 4，以适配当前每 batch 更新协议。
- 当前保留的 curated profile：opt_stage10_int8_shared_aug_formal20, opt_stage11_global_quant_long100, opt_stage12_int8_target_formal20, opt_stage2_broad, opt_stage3_cross, opt_stage4_formal20, opt_stage5_target, opt_stage8_multiseed, opt_stage9_int8_shared_aug。
- 数据整理：原始记录 `106` 条；curated 记录 `65` 条；正式主证据 `33` 条；5epoch 筛选/交叉验证 `32` 条；排除/降级干扰项 `41` 条。
- 当前若只包含 smoke/profile stage0，则尚未产生 int6/int4 结果；int6/int4 从 Stage1 开始正式进入矩阵。

## 数据整理规则

- `all_results.csv/json` 保留全部原始结果，用于追溯和复算。
- `curated_results.csv/json` 排除 smoke、legacy full stage、baseline gate、frozen-scale compute control、被 multi-seed 覆盖的单 seed 长程，以及同一配置的低优先级重复记录。
- `main_evidence_results.csv/json` 是主结论口径：只保留正式 20epoch 复核、J/H target 消融、int8 共享/augmented 20epoch 复核、100epoch 多 seed 结果。
- `screening_results.csv/json` 只保留 5epoch broad/cross/int8 补充筛选结果，用于解释候选来源，不进入主排序。
- `excluded_results.csv/json` 记录被排除项和 `exclusion_reason`，避免数据被静默删除。
- frozen-scale 仍保留在单独的计算上限对照表，不参与 accuracy 主排序。

## 测试项目方法与目的

| 项目 | 训练长度 | 方法 | 目的 |
|---|---:|---|---|
| Smoke / Stage0 | 1 epoch | classic、current Ising、legacy_migrated_s4 Ising；量化只抽样 none、int_sym_row_h 8bit、fp8_e4m3；同时包含 actual 与 frozen_scale_control。 | 验证 strict compile、history 字段、J/H 量化插入点、compute profile、frozen-scale 对照都能跑通。该阶段不是精度结论，只是协议和管线校验。 |
| Stage1 | 5 epochs | classic 5epoch；两套 Ising baseline 各测试 none、5 类 int/log 量化方法的 8/6/4bit、fp8_e4m3、fp8_e5m2。 | 低预算筛选 J/H 精度敏感性，明确 int8 是否基本无损、int6 是否可用、int4 是否仍稳定，并比较 int8 与 fp8 的差别。 |
| Stage2 | 20 epochs | 从 Stage1 每套 baseline 选择 top 6，并强制包含 none、最佳 int8、fp8_e4m3、fp8_e5m2、最佳 6bit、最佳 4bit；另对少量 frozen-scale 项做短程对照。 | 把 Stage1 的短程趋势提升到正式 20epoch 口径，避免只用 5epoch 早期曲线判断最终精度和 loss。 |
| Stage3 | 20 epochs | 对每套 baseline 的最佳 6bit 与最佳 4bit，分别测试 quant target = both、J_only、H_only。 | 分离 J 与 H 的量化敏感性：判断性能下降主要来自耦合矩阵 J 的谱结构失真，还是来自偏置场 H 的目标驱动误差。 |
| Stage4 | 100 epochs | 选择最佳量化 Ising、非量化 Ising、classic 连续训练 100epoch；frozen-scale 只有在 20epoch 不崩坏时才进入。 | 验证最佳量化配置的长期稳定性、收敛速度、tail 波动和最终泛化，不把短程最佳误判为长期最优。 |
| Stage5 | 100 epochs / multi-seed | 对 Stage4 进入项补 seeds 2027、2028，seed 2026 复用完整 run。 | 把单次 run 结论提升为 mean/std 统计口径，避免 seed 偶然性主导 J/H 精度结论。 |

## 优化运行方案

| 项目 | 训练长度 | 方法 | 目的 |
|---|---:|---|---|
| opt_stage1_baseline | 5 epochs | classic + 两套 Ising baseline 的 `none`。 | 先确认量化前的更优 Ising 基线，避免对明显较弱 baseline 做完整 8/6/4bit 网格。 |
| opt_stage2_broad | 5 epochs | 对 opt_stage1 选出的最佳 baseline 跑完整 J/H 网格：none、5 类 int/log 方法 x 8/6/4bit、fp8_e4m3、fp8_e5m2。 | 这是 int6/int4 的主筛选阶段；在单一强 baseline 上完整比较 bit 宽度和量化方法。 |
| opt_stage3_cross | 5 epochs | 把 opt_stage2 的 none、最佳 int8、最佳 int6、最佳 int4、fp8_e4m3、fp8_e5m2 迁移到另一个 baseline。 | 检查量化结论是否依赖 baseline 参数，避免把 baseline 偶然性误判为量化方法优劣。 |
| opt_stage4_formal20 | 20 epochs | 从 opt_stage2/3 选择 top 与强制类别：none、best int8、best int6、best int4、fp8_e4m3、fp8_e5m2，加 classic。 | 正式复核短程筛选结果，按 final/best/AUC/loss/stability 与 compute proxy 联合排序。 |
| opt_stage5_target | 20 epochs | 对 opt_stage4 中最佳 int6 与 int4 测 `both/J_only/H_only`。 | 拆分 J 与 H 哪个对低比特更敏感，形成可解释结论。 |
| opt_stage6_frozen | 5 epochs | 仅对 opt_stage4 最佳 none 与最佳量化项跑 frozen_scale_control。 | 估计去掉 effective weight-gradient 后的计算上限，不进入主线 accuracy 排名。 |
| opt_stage7_long100 | 100 epochs | classic、最佳非量化 Ising、最佳量化 Ising 连续 100epoch。 | 验证长期稳定性和最佳量化配置是否仍优于/接近非量化。 |
| opt_stage8_multiseed | 100 epochs / seeds 2026-2028 | 对 opt_stage7 进入项补多 seed。 | 输出 mean/std，避免单 seed 偶然性。 |
| opt_stage9_int8_shared_aug | 5 epochs | 在更优 Ising baseline 上补测 int8 的旧分离量化、J/H 共享 scale 量化、固定辅助 spin 的 augmented J 量化。 | 修正 J/H 独立 scale 的物理口径问题，比较同一套量化系数与 H 融入 J 后的 int8 表现。 |
| opt_stage10_int8_shared_aug_formal20 | 20 epochs | 从 opt_stage9 中强制选 none、最佳旧分离、最佳 shared_jh、最佳 augmented 和总体 top 结果做正式复核。 | 验证 int8 新口径是否只在 5epoch 有短期优势，还是能在 20epoch 保持。 |
| opt_stage12_int8_target_formal20 | 20 epochs | 对主文 Fig.2(c) 使用的最佳 INT8 affine J/H 配置补 `both/J_only/H_only` target 消融。 | 补齐 8bit target ablation，使 8/6/4bit 均可比较 J 与 H 的单独量化敏感性。 |

## 量化方法说明

| 方法 | 具体做法 | 测试目的 |
|---|---|---|
| `none` | 不量化 J/H | 提供非量化上界参考，所有量化结果都应与它比较 acc、loss、AUC、quant error 与耗时。 |
| `int_sym_tensor` | 全 tensor 对称整数量化 | J/H 各自使用整体 absmax scale，方法简单，适合评估统一 scale 下的低比特鲁棒性。 |
| `int_sym_row_h` | J 使用 tensor 对称量化，H 使用逐行对称量化 | H 按输出通道/卷积核行自适应 scale，通常更贴近每个输出通道不同目标强度。 |
| `int_sym_stochastic_row_h` | 逐行 H 的随机舍入对称量化 | 测试随机舍入是否能降低低比特确定性舍入偏差，重点观察 6bit/4bit。 |
| `int_affine_tensor` | 全 tensor 非对称 affine 量化 | 允许零点偏移，测试 J/H 分布非对称时是否优于对称量化。 |
| `log2_sym_tensor` | log2 对称量化 | 保留数量级而非线性间隔，测试 J/H 大动态范围下的硬件友好近似。 |
| `int_sym_shared_jh` | J/H 拼接后使用同一个对称 int scale | 避免 J 与 H 各自独立 scale，测试同一量化系数下的 Hamiltonian 输入稳定性。 |
| `int_sym_stochastic_shared_jh` | J/H 共享对称 int scale 并随机舍入 | 测试共享 scale 下随机舍入是否能缓解 int8 阶跃误差。 |
| `int_affine_shared_jh` | J/H 拼接后使用同一个 affine scale 和 zero-point | 测试非对称分布下，同一套 affine 量化参数是否优于对称共享 scale。 |
| `log2_sym_shared_jh` | J/H 拼接后使用同一个 log2 网格 | 测试共享 log2 量化网格对大动态范围 J/H 的影响。 |
| `int_sym_augmented` | 先构造固定 +1 辅助 spin 的 J_aug，再整体对称 int8 量化 | 把 H 融入扩展耦合矩阵后量化，保证 H 与 J 位于同一 Hamiltonian 矩阵域。 |
| `int_sym_stochastic_augmented` | J_aug 整体对称 int8 随机舍入 | 测试 augmented Hamiltonian 域内随机舍入对 p-bit 更新的影响。 |
| `int_affine_augmented` | J_aug 整体 affine int8 量化 | 测试 H 融入 J 后的非对称 affine 表示。 |
| `log2_sym_augmented` | J_aug 整体 log2 int8 量化 | 测试 fixed-spin augmented 矩阵中数量级量化的可用性。 |
| `fp8_e4m3` | FP8 E4M3 fake quant | 8bit 浮点对照，尾数更多，通常更关注中等范围精度。 |
| `fp8_e5m2` | FP8 E5M2 fake quant | 8bit 浮点对照，指数范围更大，测试 J/H 动态范围较宽时是否比 E4M3 更稳。 |

## Bit 宽度与 Target 设计

- int/log 方法的正式 bit 宽度为 `[8, 6, 4]`；其中 int6/int4 不在 smoke 抽样中，位于 Stage1/Stage2/Stage3。
- `8bit`：验证是否基本无损，并与 fp8_e4m3/fp8_e5m2 做同位宽比较。
- `6bit`：目标是判断 J/H 是否存在可用的中低精度区间，若 acc 距 none 不超过 0.30pp，可视为可用低精度候选。
- `4bit`：压力测试，用于观察低比特是否导致 tanh force 饱和、energy 更新失真、acc/loss 不稳定。
- `target=both`：同时量化 J 与 H，是主线硬件低精度假设。
- `target=J_only/H_only`：Stage3 使用，用来拆分 J 与 H 对性能下降的贡献。

## Baseline 与 Compute Control

- `classic`：同模型、同 batch、同 lr 的常规 AdamW 训练参考，用于比较 accuracy/loss 和真实 wall-clock。
- `current`：当前较新的 Ising 参数起点，使用 `beta=1.0->10.0, sweeps=4, update_prob=0.75, eta=0.25`。
- `legacy_migrated_s4`：保留旧参数方向 `beta=0.1->5.0, update_prob=0.3, eta=0.4`，但把 sweeps 从旧协议的 300 迁移为每 batch 协议下的 4。
- `actual`：当前真实训练语义，scale 可训练，因此 effective weight 仍需要 autograd gradient。
- `frozen_scale_control`：冻结/detach scale 的计算上限对照，用于估计省掉 effective weight-gradient 后的可能上界，不纳入主线 accuracy 结论。

## 关键结论

- 20epoch 正式结果中，classic 仍明显领先：`99.46%` final acc；Ising 最佳量化项为 `current / fp8_e5m2 / 8bit / both`，final acc 为 `98.75%`；非量化 Ising `legacy_migrated_s4 / none` 为 `98.70%`。
- 100epoch 多 seed 结果中，classic final acc 为 `99.550 ± 0.035%`；非量化 Ising 为 `99.027 ± 0.087%`；最佳量化 Ising `fp8_e5m2` 为 `98.957 ± 0.040%`。量化没有长期崩坏，但没有超过非量化 Ising，更没有超过 classic。
- 8bit 量化整体接近无损：5epoch 粗筛中 `int_affine_tensor 8bit` 一度高于 none；20epoch 中 `fp8_e5m2 8bit` 是最佳量化正式项。
- 6bit 可用但取决于方法与 target：`int_sym_tensor 6bit both` 20epoch final acc 为 `98.64%`，`H_only` 达 `98.73%`，说明在该配置下 J 的低比特量化更敏感。
- 4bit 未完全崩坏，但更适合视为压力测试：`int_sym_stochastic_row_h 4bit both` 20epoch final acc 为 `98.54%`，低于 6/8bit 和 none。
- FP8 对比中，`fp8_e5m2` 在正式 20epoch 与 100epoch 长程中优于 `fp8_e4m3`；这说明当前 J/H 动态范围下，更大的指数范围比更多尾数更重要。
- 计算量结论必须保守：actual Ising 真实语义中 `effective_weight_grad_required=True`，不能声称省掉卷积/线性 effective weight-gradient 主 MAC；frozen-scale 只提供改变训练语义后的计算上限对照。
- Hard-field 校验：存在违规 run：mnist_ising_legacy_migrated_s4_e100_bs1024_none_b8_both_actual_seed2026, mnist_ising_current_e100_bs1024_fp8_e5m2_b8_both_actual_seed2026, mnist_ising_legacy_migrated_s4_e100_bs1024_log2_sym_augmented_b6_both_actual_seed2026, mnist_ising_legacy_migrated_s4_e100_bs1024_int_affine_augmented_b4_both_actual_seed2026

## 100epoch 多 Seed 复核


| group | seeds | final acc | best acc | AUC | final loss | tail5 std pp | max drop pp |
|---|---|---:|---:|---:|---:|---:|---:|
| classic / no J-H quant | 2026, 2027, 2028 | 99.550 ± 0.035 | 99.603 ± 0.015 | 9925.41 ± 3.12 | 0.0239 ± 0.0020 | 0.039 ± 0.003 | 0.160 ± 0.000 |
| legacy_migrated_s4 / none / FP32 J-H | 2026, 2027, 2028 | 99.027 ± 0.087 | 99.157 ± 0.040 | 9867.18 ± 2.99 | 0.0685 ± 0.0045 | 0.046 ± 0.025 | 0.223 ± 0.021 |
| current / FP8 E5M2 / 8bit / both | 2026, 2027, 2028 | 98.957 ± 0.040 | 99.087 ± 0.059 | 9860.04 ± 6.15 | 0.0727 ± 0.0038 | 0.028 ± 0.013 | 0.377 ± 0.196 |

## 量化级别区别与影响分析

量化级别的主要差异不是只体现在最终 bit 数，而是体现在两个方面：一是 `J/H` 数值误差进入 p-bit solver 后会改变 force 与 energy 排序；二是不同表示法对动态范围和舍入噪声的偏好不同。因此本节同时看 final acc、loss、`J_relative_mse/H_relative_mse` 和 J/H target 消融。


### 5epoch broad sweep：bit/method 粗筛

| level | runs | mean final | best final | best config | mean loss | mean J rel MSE | mean H rel MSE |
|---|---:|---:|---:|---|---:|---:|---:|
| none / FP32 J-H | 1 | 97.79 | 97.79 | legacy_migrated_s4 / none / FP32 J-H / none | 0.1865 | 0.000000 | 0.000000 |
| 8bit int/log | 5 | 97.73 | 98.11 | legacy_migrated_s4 / integer / 8bit / both / int_affine_tensor | 0.1788 | 0.000195 | 0.000180 |
| FP8 E4M3 / 8bit | 1 | 97.72 | 97.72 | legacy_migrated_s4 / FP8 E4M3 / 8bit / both / fp8_e4m3 | 0.1801 | 0.002163 | 0.002182 |
| FP8 E5M2 / 8bit | 1 | 97.69 | 97.69 | legacy_migrated_s4 / FP8 E5M2 / 8bit / both / fp8_e5m2 | 0.1864 | 0.008536 | 0.008221 |
| 6bit int/log | 5 | 97.55 | 97.78 | legacy_migrated_s4 / integer / 6bit / both / int_sym_tensor | 0.1874 | 0.003329 | 0.003451 |
| 4bit int/log | 5 | 96.97 | 97.56 | legacy_migrated_s4 / integer / 4bit / both / int_sym_stochastic_row_h | 0.2316 | 0.048449 | 0.052933 |

### 20epoch formal：正式复核

| level | runs | mean final | best final | best config | mean loss | mean J rel MSE | mean H rel MSE |
|---|---:|---:|---:|---|---:|---:|---:|
| none / FP32 J-H | 1 | 98.70 | 98.70 | legacy_migrated_s4 / none / FP32 J-H / none | 0.1031 | 0.000000 | 0.000000 |
| 8bit int/log | 1 | 98.71 | 98.71 | legacy_migrated_s4 / integer / 8bit / both / int_affine_tensor | 0.1042 | 0.000086 | 0.000138 |
| FP8 E4M3 / 8bit | 1 | 98.57 | 98.57 | current / FP8 E4M3 / 8bit / both / fp8_e4m3 | 0.1082 | 0.002094 | 0.002144 |
| FP8 E5M2 / 8bit | 1 | 98.75 | 98.75 | current / FP8 E5M2 / 8bit / both / fp8_e5m2 | 0.1069 | 0.008690 | 0.008179 |
| 6bit int/log | 1 | 98.64 | 98.64 | legacy_migrated_s4 / integer / 6bit / both / int_sym_tensor | 0.1012 | 0.001884 | 0.002663 |
| 4bit int/log | 1 | 98.54 | 98.54 | current / integer / 4bit / both / int_sym_stochastic_row_h | 0.1128 | 0.064610 | 0.023796 |

### 20epoch target ablation：J/H 敏感性

| level | runs | mean final | best final | best config | mean loss | mean J rel MSE | mean H rel MSE |
|---|---:|---:|---:|---|---:|---:|---:|
| 6bit int/log | 3 | 98.64 | 98.73 | legacy_migrated_s4 / integer / 6bit / H_only / int_sym_tensor | 0.1061 | 0.001216 | 0.001918 |
| 4bit int/log | 3 | 98.55 | 98.59 | current / integer / 4bit / J_only / int_sym_stochastic_row_h | 0.1124 | 0.047739 | 0.016548 |

### int8 supplementary：共享 scale 与 augmented 固定自旋

| level | runs | mean final | best final | best config | mean loss | mean J rel MSE | mean H rel MSE |
|---|---:|---:|---:|---|---:|---:|---:|
| none / FP32 J-H | 2 | 98.25 | 98.70 | legacy_migrated_s4 / none / FP32 J-H / none | 0.1448 | 0.000000 | 0.000000 |
| 8bit int/log | 6 | 97.89 | 98.71 | legacy_migrated_s4 / integer / 8bit / both / int_affine_tensor | 0.1663 | 0.000177 | 0.000173 |
| 8bit shared J-H scale | 5 | 97.05 | 98.69 | legacy_migrated_s4 / log2 shared J-H scale / 8bit / both / log2_sym_shared_jh | 0.2239 | 0.124864 | 0.000460 |
| 8bit augmented fixed-spin | 5 | 97.86 | 98.64 | legacy_migrated_s4 / integer augmented fixed-spin / 8bit / both / int_affine_augmented | 0.1689 | 0.141250 | 0.000357 |

### 分级结论

- `8bit int`：20epoch 中最佳 int8 为 `int_affine_tensor`，final acc `98.71%`，相对 none `+0.01pp`。其 `J/H` relative MSE 约为 `0.000086/0.000138`，误差处于 1e-4 量级，基本不会破坏 solver 排序。
- `6bit int`：20epoch both 量化 final acc `98.64%`，相对 none `-0.06pp`；`J/H` relative MSE 上升到 1e-3 量级。它仍可用，但已经开始受方法和 target 影响。
- `4bit int`：20epoch both 量化 final acc `98.54%`，相对 none `-0.16pp`；`J/H` relative MSE 达到约 `0.0646/0.0238`。它没有崩坏，但更像低精度压力测试，而不是当前最优部署点。
- `FP8`：E5M2 final acc `98.75%`，E4M3 `98.57%`，E5M2 高 `+0.18pp`。E4M3 的 relative MSE 更低，但 E5M2 训练更好，说明本实验里动态范围覆盖比局部尾数精度更关键。
- `int8 新口径补充`：旧分离量化最佳为 `int_affine_tensor`，final/best `98.71/98.71%`；共享 J/H scale 最佳为 `log2_sym_shared_jh`，final/best `98.69/98.78%`；augmented 固定自旋最佳为 `int_affine_augmented`，final/best `98.64/98.64%`。当前证据显示 shared/augmented 物理口径更一致，但没有在 final acc 上超过旧分离 `int_affine_tensor`；`log2_sym_shared_jh` 的 best acc 更高，可作为后续长程候选。
- `6bit target`：`H_only` final acc `98.73%` 高于 `J_only` `98.55%`。在该配置下，单独量化 H 更安全，说明 J 的低比特扰动对耦合结构和 energy 排序更敏感。
- `4bit target`：`J_only` final acc `98.59%`，`H_only` `98.53%`，差距很小。4bit 下主要问题已经不是单一 J/H 哪个更差，而是整体量化噪声较大。

### 理论解释

- `J` 决定自旋之间的耦合结构，低比特误差会改变局部 basin 的形状；当 bit 从 8 降到 6/4 时，误差从近似无感逐步变成会影响 energy 排序的结构性噪声。
- `H` 是目标驱动偏置场，量化误差更像对每个输出通道的外场扰动。H 量化通常更容易被 beta/eta 的后续更新吸收；但在 4bit 下，H 与 J 的误差都会进入 `tanh(beta * force)`，可能放大成离散翻转差异。
- `int_affine_tensor` 在 8bit 粗筛中表现好，说明 J/H 分布并非严格零均值对称，允许 zero-point 的 affine 量化能减少系统偏移。低 bit 时 affine/对称/随机舍入之间差异变大，方法选择比 8bit 更重要。
- `fp8_e5m2` 的 relative MSE 高于 E4M3 但 acc 更好，说明 solver 对少量大幅值耦合/偏置比较敏感；保住动态范围有时比降低平均平方误差更重要。
- 这些结果仍是 fake quantize-dequantize，不等价于真实 int/fp8 kernel 的硬件收益；它证明的是 solver 输入精度的可忍受范围，不直接证明端到端加速。

## 20epoch 正式复核

| run context | mode/baseline | quant level | method | final | best | AUC | loss |
|---|---|---|---|---:|---:|---:|---:|
| opt_stage4_formal20 / e20 / seed2026 | classic | classic / no J-H quant |  | 99.46 | 99.46 | 1976.51 | 0.0381 |
| opt_stage4_formal20 / e20 / seed2026 | ising / current | FP8 E5M2 / 8bit / both | fp8_e5m2 | 98.75 | 98.75 | 1957.03 | 0.1069 |
| opt_stage4_formal20 / e20 / seed2026 | ising / legacy_migrated_s4 | integer / 8bit / both | int_affine_tensor | 98.71 | 98.71 | 1958.76 | 0.1042 |
| opt_stage4_formal20 / e20 / seed2026 | ising / legacy_migrated_s4 | none / FP32 J-H | none | 98.70 | 98.70 | 1956.89 | 0.1031 |
| opt_stage4_formal20 / e20 / seed2026 | ising / legacy_migrated_s4 | integer / 6bit / both | int_sym_tensor | 98.64 | 98.67 | 1957.83 | 0.1012 |
| opt_stage4_formal20 / e20 / seed2026 | ising / current | FP8 E4M3 / 8bit / both | fp8_e4m3 | 98.57 | 98.72 | 1957.99 | 0.1082 |
| opt_stage4_formal20 / e20 / seed2026 | ising / current | integer / 4bit / both | int_sym_stochastic_row_h | 98.54 | 98.54 | 1956.89 | 0.1128 |

## 5epoch Bit/Method 粗筛 Top

| run context | mode/baseline | quant level | method | final | best | AUC | loss |
|---|---|---|---|---:|---:|---:|---:|
| opt_stage2_broad / e5 / seed2026 | ising / legacy_migrated_s4 | integer / 8bit / both | int_affine_tensor | 98.11 | 98.11 | 484.49 | 0.1715 |
| opt_stage2_broad / e5 / seed2026 | ising / legacy_migrated_s4 | none / FP32 J-H | none | 97.79 | 97.79 | 482.50 | 0.1865 |
| opt_stage2_broad / e5 / seed2026 | ising / legacy_migrated_s4 | integer / 6bit / both | int_sym_tensor | 97.78 | 97.78 | 483.21 | 0.1877 |
| opt_stage2_broad / e5 / seed2026 | ising / legacy_migrated_s4 | FP8 E4M3 / 8bit / both | fp8_e4m3 | 97.72 | 97.72 | 482.76 | 0.1801 |
| opt_stage2_broad / e5 / seed2026 | ising / legacy_migrated_s4 | integer / 8bit / both | int_sym_tensor | 97.70 | 97.70 | 483.06 | 0.1782 |
| opt_stage2_broad / e5 / seed2026 | ising / legacy_migrated_s4 | FP8 E5M2 / 8bit / both | fp8_e5m2 | 97.69 | 97.69 | 472.42 | 0.1864 |
| opt_stage2_broad / e5 / seed2026 | ising / legacy_migrated_s4 | log2 int-like / 8bit / both | log2_sym_tensor | 97.66 | 97.66 | 484.11 | 0.1786 |
| opt_stage2_broad / e5 / seed2026 | ising / legacy_migrated_s4 | integer / 6bit / both | int_sym_stochastic_row_h | 97.64 | 97.64 | 483.04 | 0.1855 |
| opt_stage2_broad / e5 / seed2026 | ising / legacy_migrated_s4 | integer / 8bit / both | int_sym_stochastic_row_h | 97.62 | 97.62 | 483.17 | 0.1871 |
| opt_stage2_broad / e5 / seed2026 | ising / legacy_migrated_s4 | integer / 8bit / both | int_sym_row_h | 97.57 | 97.57 | 482.86 | 0.1784 |

## 跨 Baseline 复核 Top

| run context | mode/baseline | quant level | method | final | best | AUC | loss |
|---|---|---|---|---:|---:|---:|---:|
| opt_stage3_cross / e5 / seed2026 | ising / current | FP8 E4M3 / 8bit / both | fp8_e4m3 | 97.83 | 97.83 | 484.34 | 0.1801 |
| opt_stage3_cross / e5 / seed2026 | ising / current | FP8 E5M2 / 8bit / both | fp8_e5m2 | 97.71 | 97.71 | 483.48 | 0.1834 |
| opt_stage3_cross / e5 / seed2026 | ising / current | integer / 6bit / both | int_sym_tensor | 97.58 | 97.58 | 482.53 | 0.1855 |
| opt_stage3_cross / e5 / seed2026 | ising / current | integer / 4bit / both | int_sym_stochastic_row_h | 97.57 | 97.57 | 479.93 | 0.1970 |
| opt_stage3_cross / e5 / seed2026 | ising / current | none / FP32 J-H | none | 97.51 | 97.51 | 483.48 | 0.1818 |
| opt_stage3_cross / e5 / seed2026 | ising / current | integer / 8bit / both | int_affine_tensor | 97.35 | 97.71 | 482.09 | 0.1822 |

## J/H Target 消融

| run context | mode/baseline | quant level | method | final | best | AUC | loss |
|---|---|---|---|---:|---:|---:|---:|
| opt_stage5_target / e20 / seed2026 | ising / legacy_migrated_s4 | integer / 6bit / H_only | int_sym_tensor | 98.73 | 98.78 | 1958.89 | 0.1089 |
| opt_stage5_target / e20 / seed2026 | ising / legacy_migrated_s4 | integer / 6bit / both | int_sym_tensor | 98.64 | 98.67 | 1957.83 | 0.1012 |
| opt_stage5_target / e20 / seed2026 | ising / current | integer / 4bit / J_only | int_sym_stochastic_row_h | 98.59 | 98.60 | 1957.60 | 0.1070 |
| opt_stage5_target / e20 / seed2026 | ising / legacy_migrated_s4 | integer / 6bit / J_only | int_sym_tensor | 98.55 | 98.68 | 1953.20 | 0.1083 |
| opt_stage5_target / e20 / seed2026 | ising / current | integer / 4bit / both | int_sym_stochastic_row_h | 98.54 | 98.54 | 1956.89 | 0.1128 |
| opt_stage5_target / e20 / seed2026 | ising / current | integer / 4bit / H_only | int_sym_stochastic_row_h | 98.53 | 98.54 | 1959.13 | 0.1173 |

## Int8 共享 Scale / Augmented 补充测试

| run context | mode/baseline | quant level | method | final | best | AUC | loss |
|---|---|---|---|---:|---:|---:|---:|
| opt_stage10_int8_shared_aug_formal20 / e20 / seed2026 | classic | classic / no J-H quant |  | 99.46 | 99.46 | 1976.51 | 0.0381 |
| opt_stage10_int8_shared_aug_formal20 / e20 / seed2026 | ising / legacy_migrated_s4 | integer / 8bit / both | int_affine_tensor | 98.71 | 98.71 | 1958.76 | 0.1042 |
| opt_stage10_int8_shared_aug_formal20 / e20 / seed2026 | ising / legacy_migrated_s4 | none / FP32 J-H | none | 98.70 | 98.70 | 1956.89 | 0.1031 |
| opt_stage10_int8_shared_aug_formal20 / e20 / seed2026 | ising / legacy_migrated_s4 | log2 shared J-H scale / 8bit / both | log2_sym_shared_jh | 98.69 | 98.78 | 1960.49 | 0.1069 |
| opt_stage10_int8_shared_aug_formal20 / e20 / seed2026 | ising / legacy_migrated_s4 | integer augmented fixed-spin / 8bit / both | int_affine_augmented | 98.64 | 98.64 | 1958.88 | 0.1064 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | integer / 8bit / both | int_affine_tensor | 98.11 | 98.11 | 484.49 | 0.1715 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | integer augmented fixed-spin / 8bit / both | int_affine_augmented | 98.00 | 98.00 | 479.96 | 0.1864 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | log2 shared J-H scale / 8bit / both | log2_sym_shared_jh | 97.97 | 97.97 | 482.94 | 0.1825 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | none / FP32 J-H | none | 97.79 | 97.79 | 482.50 | 0.1865 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | integer augmented fixed-spin / 8bit / both | int_sym_stochastic_augmented | 97.78 | 97.78 | 479.88 | 0.1876 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | integer / 8bit / both | int_sym_tensor | 97.70 | 97.70 | 483.06 | 0.1782 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | log2 int-like / 8bit / both | log2_sym_tensor | 97.66 | 97.66 | 484.11 | 0.1786 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | integer / 8bit / both | int_sym_stochastic_row_h | 97.62 | 97.62 | 483.17 | 0.1871 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | integer / 8bit / both | int_sym_row_h | 97.57 | 97.57 | 482.86 | 0.1784 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | log2 augmented fixed-spin / 8bit / both | log2_sym_augmented | 97.48 | 97.64 | 481.46 | 0.1777 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | integer augmented fixed-spin / 8bit / both | int_sym_augmented | 97.40 | 97.40 | 483.56 | 0.1865 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | integer shared J-H scale / 8bit / both | int_sym_shared_jh | 97.08 | 97.08 | 480.96 | 0.2500 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | integer shared J-H scale / 8bit / both | int_sym_stochastic_shared_jh | 96.01 | 96.01 | 477.11 | 0.3124 |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising / legacy_migrated_s4 | integer shared J-H scale / 8bit / both | int_affine_shared_jh | 95.49 | 96.37 | 475.48 | 0.2676 |

## 全局统一量化 100epoch 对比

| run context | mode/baseline | quant level | method | final | best | AUC | loss |
|---|---|---|---|---:|---:|---:|---:|
| opt_stage11_global_quant_long100 / e100 / seed2026 | classic | classic / no J-H quant |  | 99.57 | 99.59 | 9929.02 | 0.0259 |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising / legacy_migrated_s4 | integer augmented fixed-spin / 8bit / both | int_affine_augmented | 99.06 | 99.13 | 9866.69 | 0.0693 |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising / legacy_migrated_s4 | log2 shared J-H scale / 8bit / both | log2_sym_shared_jh | 99.05 | 99.17 | 9866.98 | 0.0718 |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising / legacy_migrated_s4 | log2 augmented fixed-spin / 6bit / both | log2_sym_augmented | 99.02 | 99.10 | 9861.59 | 0.0779 |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising / legacy_migrated_s4 | log2 augmented fixed-spin / 8bit / both | log2_sym_augmented | 98.97 | 99.10 | 9863.38 | 0.0750 |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising / legacy_migrated_s4 | none / FP32 J-H | none | 98.93 | 99.11 | 9866.66 | 0.0712 |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising / current | FP8 E5M2 / 8bit / both | fp8_e5m2 | 98.92 | 99.11 | 9861.88 | 0.0732 |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising / legacy_migrated_s4 | integer augmented fixed-spin / 4bit / both | int_affine_augmented | 98.90 | 98.90 | 9793.77 | 0.0894 |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising / legacy_migrated_s4 | log2 shared J-H scale / 6bit / both | log2_sym_shared_jh | 98.85 | 99.00 | 9853.72 | 0.0860 |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising / legacy_migrated_s4 | integer augmented fixed-spin / 6bit / both | int_affine_augmented | 98.73 | 98.86 | 9689.93 | 0.0946 |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising / legacy_migrated_s4 | log2 shared J-H scale / 4bit / both | log2_sym_shared_jh | 98.68 | 98.74 | 9809.04 | 0.0916 |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising / legacy_migrated_s4 | log2 augmented fixed-spin / 4bit / both | log2_sym_augmented | 98.53 | 98.56 | 9798.85 | 0.1107 |

## 100epoch 单 Seed 长程

| run context | mode/baseline | quant level | method | final | best | AUC | loss |
|---|---|---|---|---:|---:|---:|---:|
| opt_stage7_long100 / e100 / seed2026 | classic | classic / no J-H quant |  | 99.57 | 99.59 | 9929.02 | 0.0259 |
| opt_stage7_long100 / e100 / seed2026 | ising / legacy_migrated_s4 | none / FP32 J-H | none | 98.93 | 99.11 | 9866.66 | 0.0712 |
| opt_stage7_long100 / e100 / seed2026 | ising / current | FP8 E5M2 / 8bit / both | fp8_e5m2 | 98.92 | 99.11 | 9861.88 | 0.0732 |

## Actual 正式主证据结果

| run context | mode | baseline | quant level | method | final | best | loss | scale_mode | backward_sec | ising_sec | ew_grad_required |
|---|---|---|---|---|---:|---:|---:|---|---:|---:|---|
| opt_stage8_multiseed / e100 / seed2027 | classic |  | classic / no J-H quant |  | 99.57 | 99.60 | 0.0237 | actual | 3.4508 | 0.0 | True |
| opt_stage8_multiseed / e100 / seed2026 | classic |  | classic / no J-H quant |  | 99.57 | 99.59 | 0.0259 | actual | 3.5505 | 0.0 | True |
| opt_stage8_multiseed / e100 / seed2028 | classic |  | classic / no J-H quant |  | 99.51 | 99.62 | 0.0219 | actual | 3.434 | 0.0 | True |
| opt_stage10_int8_shared_aug_formal20 / e20 / seed2026 | classic |  | classic / no J-H quant |  | 99.46 | 99.46 | 0.0381 | actual | 3.4458 | 0.0 | True |
| opt_stage8_multiseed / e100 / seed2027 | ising | legacy_migrated_s4 | none / FP32 J-H | none | 99.10 | 99.18 | 0.0633 | actual | 1.8325 | 14.6366 | True |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising | legacy_migrated_s4 | integer augmented fixed-spin / 8bit / both | int_affine_augmented | 99.06 | 99.13 | 0.0693 | actual | 3.0317 | 30.2516 | True |
| opt_stage8_multiseed / e100 / seed2028 | ising | legacy_migrated_s4 | none / FP32 J-H | none | 99.05 | 99.18 | 0.0711 | actual | 1.8625 | 14.8111 | True |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising | legacy_migrated_s4 | log2 shared J-H scale / 8bit / both | log2_sym_shared_jh | 99.05 | 99.17 | 0.0718 | actual | 2.034 | 19.4597 | True |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising | legacy_migrated_s4 | log2 augmented fixed-spin / 6bit / both | log2_sym_augmented | 99.02 | 99.10 | 0.0779 | actual | 2.4111 | 26.1163 | True |
| opt_stage8_multiseed / e100 / seed2027 | ising | current | FP8 E5M2 / 8bit / both | fp8_e5m2 | 99.00 | 99.13 | 0.0687 | actual | 1.8281 | 15.123 | True |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising | legacy_migrated_s4 | log2 augmented fixed-spin / 8bit / both | log2_sym_augmented | 98.97 | 99.10 | 0.0750 | actual | 1.4565 | 16.3022 | True |
| opt_stage8_multiseed / e100 / seed2028 | ising | current | FP8 E5M2 / 8bit / both | fp8_e5m2 | 98.95 | 99.02 | 0.0763 | actual | 2.0325 | 16.5525 | True |
| opt_stage8_multiseed / e100 / seed2026 | ising | legacy_migrated_s4 | none / FP32 J-H | none | 98.93 | 99.11 | 0.0712 | actual | 1.7936 | 14.2532 | True |
| opt_stage8_multiseed / e100 / seed2026 | ising | current | FP8 E5M2 / 8bit / both | fp8_e5m2 | 98.92 | 99.11 | 0.0732 | actual | 1.8044 | 14.7991 | True |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising | legacy_migrated_s4 | integer augmented fixed-spin / 4bit / both | int_affine_augmented | 98.90 | 98.90 | 0.0894 | actual | 3.0687 | 30.49 | True |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising | legacy_migrated_s4 | log2 shared J-H scale / 6bit / both | log2_sym_shared_jh | 98.85 | 99.00 | 0.0860 | actual | 3.9404 | 30.5778 | True |
| opt_stage4_formal20 / e20 / seed2026 | ising | current | FP8 E5M2 / 8bit / both | fp8_e5m2 | 98.75 | 98.75 | 0.1069 | actual | 1.8022 | 14.8392 | True |
| opt_stage11_global_quant_long100 / e100 / seed2026 | ising | legacy_migrated_s4 | integer augmented fixed-spin / 6bit / both | int_affine_augmented | 98.73 | 98.86 | 0.0946 | actual | 3.1749 | 31.4569 | True |
| opt_stage5_target / e20 / seed2026 | ising | legacy_migrated_s4 | integer / 6bit / H_only | int_sym_tensor | 98.73 | 98.78 | 0.1089 | actual | 1.8189 | 14.6145 | True |
| opt_stage10_int8_shared_aug_formal20 / e20 / seed2026 | ising | legacy_migrated_s4 | integer / 8bit / both | int_affine_tensor | 98.71 | 98.71 | 0.1042 | actual | 2.3788 | 20.2235 | True |

## 5epoch 筛选结果（不参与主排序）

| run context | mode | baseline | quant level | method | final | best | loss | scale_mode | backward_sec | ising_sec | ew_grad_required |
|---|---|---|---|---|---:|---:|---:|---|---:|---:|---|
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising | legacy_migrated_s4 | integer / 8bit / both | int_affine_tensor | 98.11 | 98.11 | 0.1715 | actual | 1.6741 | 14.9632 | True |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising | legacy_migrated_s4 | integer augmented fixed-spin / 8bit / both | int_affine_augmented | 98.00 | 98.00 | 0.1864 | actual | 1.7231 | 15.7061 | True |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising | legacy_migrated_s4 | log2 shared J-H scale / 8bit / both | log2_sym_shared_jh | 97.97 | 97.97 | 0.1825 | actual | 1.7489 | 16.7224 | True |
| opt_stage3_cross / e5 / seed2026 | ising | current | FP8 E4M3 / 8bit / both | fp8_e4m3 | 97.83 | 97.83 | 0.1801 | actual | 2.0864 | 16.5323 | True |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising | legacy_migrated_s4 | none / FP32 J-H | none | 97.79 | 97.79 | 0.1865 | actual | 1.7012 | 13.5424 | True |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising | legacy_migrated_s4 | integer augmented fixed-spin / 8bit / both | int_sym_stochastic_augmented | 97.78 | 97.78 | 0.1876 | actual | 1.7005 | 15.7079 | True |
| opt_stage2_broad / e5 / seed2026 | ising | legacy_migrated_s4 | integer / 6bit / both | int_sym_tensor | 97.78 | 97.78 | 0.1877 | actual | 1.6689 | 14.577 | True |
| opt_stage2_broad / e5 / seed2026 | ising | legacy_migrated_s4 | FP8 E4M3 / 8bit / both | fp8_e4m3 | 97.72 | 97.72 | 0.1801 | actual | 1.7027 | 14.1348 | True |
| opt_stage3_cross / e5 / seed2026 | ising | current | FP8 E5M2 / 8bit / both | fp8_e5m2 | 97.71 | 97.71 | 0.1834 | actual | 2.1625 | 17.3226 | True |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising | legacy_migrated_s4 | integer / 8bit / both | int_sym_tensor | 97.70 | 97.70 | 0.1782 | actual | 1.698 | 14.6652 | True |
| opt_stage2_broad / e5 / seed2026 | ising | legacy_migrated_s4 | FP8 E5M2 / 8bit / both | fp8_e5m2 | 97.69 | 97.69 | 0.1864 | actual | 1.6555 | 13.9064 | True |
| opt_stage9_int8_shared_aug / e5 / seed2026 | ising | legacy_migrated_s4 | log2 int-like / 8bit / both | log2_sym_tensor | 97.66 | 97.66 | 0.1786 | actual | 1.6587 | 16.1848 | True |

## Frozen Scale 计算上限对照

| run context | mode | baseline | quant level | method | final | best | loss | scale_mode | backward_sec | ising_sec | ew_grad_required |
|---|---|---|---|---|---:|---:|---:|---|---:|---:|---|
| opt_stage6_frozen / e5 / seed2026 | ising | legacy_migrated_s4 | none / FP32 J-H | none | 97.99 | 97.99 | 0.1774 | frozen_scale_control | 1.3599 | 14.8369 | False |
| opt_stage6_frozen / e5 / seed2026 | ising | current | FP8 E5M2 / 8bit / both | fp8_e5m2 | 97.76 | 97.76 | 0.1749 | frozen_scale_control | 1.4354 | 15.4133 | False |

## 计算量口径

- actual Ising 中二值权重不进入 AdamW，但 effective weight 仍通过 learnable scale 参与梯度，因此不自动省掉 conv/linear effective weight-gradient 主计算。
- frozen_scale_control 若显示 `effective_weight_grad_required=False`，只能作为理论计算上限对照。
- BinaryConv2d/BinaryLinear autograd MAC proxy：forward 为 `B * L * K * D`，backward input 为同量级，actual 的 effective weight grad 也为同量级；frozen-scale 控制组将 effective weight grad 记为 0。
- Ising post-backward 额外 MAC proxy：`J=X^T X` 为 `M * D^2`，`H=X^T Z` 为 `M * D * K`，`initial_force` 为 `K * D^2`，solver 为 `K * (D+1)^2 * (1 + 2*sweeps)`。
- J/H 量化是 fake quantize-dequantize；当前统计的是精度损失和 element-op/memory proxy，不代表已经使用真实 int/fp8 solver kernel。
- wall-clock 优先于 MAC proxy；MAC proxy 只用于解释 J/H 构造和 p-bit solver 的额外成本。

## 图表

- `outputs\experiments\mnist_jh_precision_quant_sweep\plots\bits_vs_final_acc.png`
- `outputs\experiments\mnist_jh_precision_quant_sweep\plots\compute_time_stack.png`
- `outputs\experiments\mnist_jh_precision_quant_sweep\plots\fp8_vs_int8.png`
- `outputs\experiments\mnist_jh_precision_quant_sweep\plots\global_quant_long100_test_acc.png`
- `outputs\experiments\mnist_jh_precision_quant_sweep\plots\global_quant_long100_train_loss.png`

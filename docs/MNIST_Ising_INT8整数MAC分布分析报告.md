# MNIST Ising INT8 J/H 整数 MAC 分布分析报告

- profile: `fused_sym_no2_50_beta3`
- baseline source: `mnist_int8_sym_high_beta_sweep/priority_results.csv`
- baseline: `legacy_migrated_s4`, sweeps `4`, beta `0.1 -> 10.0`, update_prob `0.3`, eta `0.4`

## 统计口径

- 训练仍使用 fake-quant dequant 后的浮点 `J/H`，不把 solver 改成真实 int kernel。
- 本报告统计的是量化码域的 `mac_int_pre_scale` 与 `force_int_pre_scale`，位置在 p-bit sweep 的 MAC 之后、乘量化 scale / force_scale / beta 之前、进入 `tanh` 之前。
- affine 方法统一使用 `q - zero_point` 的 centered code，否则 zero-point 会被错误计入物理耦合和偏置场。
- augmented 方法先构造固定 `+1` 辅助 spin 的 `J_aug`，再整体量化，是本轮最贴近硬件映射的口径。

## 训练结果摘要

| 方法 | final acc | best acc | final loss | accumulator bits(max) | max scale |
|---|---:|---:|---:|---:|---:|
| `int_sym_augmented` | 98.78 | 98.98 | 0.0854 | 10 | 0.226995 |

## 每层整数 force 分布上界

| 方法 | 层 | force abs_max | force abs_p99(bin) | signed bits | int16 overflow max | scale mean | scale max | zero-point mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `int_sym_augmented` | `conv2` | 268 | 128 | 10 | 0 | 0.21833 | 0.226995 |  |
| `int_sym_augmented` | `conv3` | 344 | 256 | 10 | 0 | 0.104558 | 0.141805 |  |
| `int_sym_augmented` | `conv4` | 330 | 128 | 10 | 0 | 0.154098 | 0.174677 |  |

## Bernoulli 概率分布上界

`p = (1 + tanh(beta_effective * force_int * quant_scale * force_scale)) / 2`。其中 `beta_effective = beta * beta_effective_multiplier`。在 fused symmetric augmented profile 中，`force_int = -mac_int`，原先的因子 2 由 `beta_effective_multiplier=2` 承担。由于原始数据是 epoch 聚合 signed histogram，这里的概率分布按 histogram bin 代表值重建；它用于判断概率饱和趋势，不等同于逐样本无损统计。

| 方法 | 层 | mean p(avg) | max saturation mass | max mid 0.45-0.55 mass |
|---|---|---:|---:|---:|
| `int_sym_augmented` | `conv2` | 0.4984 | 0.0000 | 0.4919 |
| `int_sym_augmented` | `conv3` | 0.4993 | 0.0000 | 0.6058 |
| `int_sym_augmented` | `conv4` | 0.4987 | 0.0000 | 0.7747 |

## 本次量化方式

- `int_sym_augmented`：先把每个输出通道对应的 `H` 通过固定 `+1` 辅助 spin 融入 `J_aug`，再对整个 `J_aug` 使用一套全局对称 INT8 scale。
- 整数 MAC 口径：`mac_int_pre_scale = S_ext @ J_aug_code.T`。
- 整数 force 口径：`force_int_pre_scale = -mac_int_pre_scale[:, :N]`，不再包含原先的 `2`。
- 概率重建口径：`beta_effective = 2 * beta`，因此 `beta_effective * force_int` 与旧的 `beta * (-2 * mac_int)` 等效。
- 实际训练仍使用 fake-quant dequant 后的浮点 `J/H` 和原 solver 方程；本次调整的是硬件整数统计与概率解释口径。
- 本 profile 采用用户指定的 epoch-level schedule：`beta_init=0.1`, `beta_init_schedule=cosine_epoch`, `beta_init_end=3.0`, `beta_final=10`。
- Fig.3b 导出硬件展示端点 `beta_init=0.1/3.0` 与 `beta_final=10`；E50 概率图对 pre-probability logit 隐含使用 2x sharpening，因此额外导出有效键 `6/20`。

## 输出文件

- `outputs\experiments\mnist_jh_int8_mac_distribution20\int_mac_epoch_stats.csv`
- `outputs\experiments\mnist_jh_int8_mac_distribution20\int_mac_epoch_stats.jsonl`
- `outputs\experiments\mnist_jh_int8_mac_distribution20\scale_epoch_stats.csv`
- `outputs\experiments\mnist_jh_int8_mac_distribution20\scale_events.jsonl`
- `outputs\experiments\mnist_jh_int8_mac_distribution20\bernoulli_probability_epoch_stats.csv`
- `outputs\experiments\mnist_jh_int8_mac_distribution20\bernoulli_probability_epoch_stats.jsonl`
- `outputs\consolidated\mnist_jh_int8_mac_distribution20\plots`
- `outputs\consolidated\mnist_jh_int8_mac_distribution20\plots\histograms`：逐 epoch / 逐层 / 逐方法整数直方图，每张图包含 signed 与 absolute 两个口径。
- `outputs\consolidated\mnist_jh_int8_mac_distribution20\plots\bernoulli_probability_histograms`：逐 epoch / 逐层 / 逐方法 Bernoulli 概率直方图。

## 初步判断

- `required_signed_accumulator_bits` 是硬件 accumulator 位宽设计的主参考，应优先看 `force_int_pre_scale` 的全层最大值。
- `scale_mean/scale_max` 用于解释同样 int8 code 范围下不同方法的真实浮点有效场幅度。
- 本次只保留 fused `J_aug` 对称 INT8 口径，不再把 shared/row/channel-wise 方法纳入同一张统计表。
# Force Scale Ising 补充实验报告

## 1. 本轮目的

本轮补充实验不以继续追单次最高 accuracy 为第一目标，而是补齐 force scale 新范式的证据链：消融 `none / theoretical_bound / batch_rms`，记录 p-bit 内部诊断，并为后续多 seed 复核保留统一口径。

## 2. 已记录指标

- 每个 epoch 的 train loss、test acc、lr、epoch duration。
- 汇总 final/best acc、AUC、final/min loss、阈值达成 epoch、后半程最大回落、tail5 标准差。
- 可选 Ising 诊断：force_scale、beta_force 均值/方差/最大值、tanh 饱和率、spin flip rate、energy drop、best energy gap。

## 3. 当前结果概览

| name | dataset | mode | seed | final acc | best acc | final loss | force mode | sweeps | beta | update | eta | gamma |
|---|---|---|---:|---:|---:|---:|---|---:|---|---|---:|---:|
| cifar_smoke_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 26.24 | 26.24 | 1.9051 | theoretical_bound | 1 | 1.0->2.0 | checkerboard | 0.4 | 0.01 |
| mnist_ising_theoretical_bound_smoke_seed2026 | mnist | ising | 2026 | 28.81 | 28.81 | 1.6035 | theoretical_bound | 1 | 0.01->1.0 | probabilistic | 0.36 | 0.003 |

## 4. 初步判读规则

- 如果 `theoretical_bound` 在 final/best acc、loss、AUC 和稳定性上不优于 `none`，旧报告中“force scale 是主线”的表述应收紧为待验证假设。
- 如果 `batch_rms` 显著优于 `theoretical_bound`，说明固定理论上下限可能没有匹配真实 batch force 分布，需要转向固定 bound 与统计尺度的联合研究。
- 如果三者 accuracy 接近，但诊断显示 `theoretical_bound` 的 tanh 饱和更低、flip rate 更平滑、energy drop 更稳定，则可支持其作为更可解释的主线，而不是单纯凭 acc 决策。

## 5. 图表

- Force mode final acc: `outputs\experiments\force_scale_ablation_core\plots\force_mode_final_acc.png`
- Force mode final loss: `outputs\experiments\force_scale_ablation_core\plots\force_mode_final_loss.png`
- Effective beta scale trend: `outputs\experiments\force_scale_ablation_core\plots\effective_beta_scale_trend.png`
- Seed mean/std errorbar: `outputs\experiments\force_scale_ablation_core\plots\seed_mean_std_errorbar.png`
- Diagnostics curves: `outputs\experiments\force_scale_ablation_core\plots\ising_diagnostics_curves.png`

## 6. 当前限制

- Stage 1 是单 seed 筛选，不能直接作为稳定结论；最终结论必须依赖 Stage 2 的 3 seed mean/std。
- `batch_rms` 是对照，不应在没有多 seed 和诊断支持前替代 theoretical bound 成为主线。
- MNIST 结构消融目前只覆盖已实现的模型变体；更细粒度的 residual/pooling/层数拆分需要对应模型变体支持。

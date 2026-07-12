# MNIST Ising 全过程实验报告

## 1. 研究目标与正式口径

本项目持续围绕 MNIST 二值神经网络训练比较 classic AdamW 与纯 p-bit Ising/QUBO 更新。正式结果优先采用连续 20 epoch，不把 resume 片段拼接成正式曲线；评估不只看 best acc，还联合看 final acc、accuracy AUC、train loss、前期上涨速度、后半程回落和末 5 epoch 波动。

后续边界已经固定：`ising_blend`、`ising_adam_binary_lr_scale` 等 hybrid 路径违背研究初衷，只作为历史边界证据，不进入当前主线结论；Metropolis 没有胜过 p-bit，因此主线仍是 p-bit 概率退火。

## 2. 全过程时间线

| 阶段 | 实验目录 | 核心结论 |
| --- | --- | --- |
| 早期参数扫 | mnist_ising_parameter_sweep / mnist_ising_20epoch_stability | 5 epoch 曾出现 Ising 小幅高于 early classic，但 20 epoch 正式口径下未全面超过。 |
| batch 扩展 | mnist_batch_size_comparison / mnist_lr_profile_batch_gap_noema | batch 增大不会自然放大 Ising 优势，classic 在更好网络和 LR 后迅速拉开。 |
| BS4096 | mnist_bs4096_ising_tuning / lr_eta_study | hybrid 结果被排除；纯 p-bit 中 lr/eta/gamma 联动是核心矛盾。 |
| BS1024 | mnist_bs1024_lr0p012_ising_tuning / beta_sweeps_schedule | classic final=99.29%, best=99.34%, AUC=1856.19, loss=0.0474, stable=True；pure Ising final=98.58%, best=98.58%, AUC=1819.47, loss=0.1135, stable=True。 |
| BS2048 binary target | mnist_bs2048_binary_target_* | 采用 binary_unscaled target + theoretical_bound force scale 后，pure Ising 最好约 final=98.27%, best=98.27%, AUC=1766.38, loss=0.1398, stable=True。 |
| BS128 结构 | mnist_bs128_refactor / avgpool / simple_nores | simple no-residual classic final=99.19%, best=99.31%, AUC=1867.54, loss=0.0491, stable=True，Ising final=96.42%, best=96.42%, AUC=1785.05, loss=0.3153, stable=True，说明残差/结构稳定性对 Ising 更关键。 |

## 3. 不同 batch 下的 classic / Ising 走势

![batch_summary](../../outputs/consolidated/mnist_ising_core/plots/batch_classic_vs_ising_summary.png)

| batch | lr | classic | pure Ising | final gap |
| --- | --- | --- | --- | --- |
| 128 | 0.0060 | final=99.06%, best=99.06%, AUC=1862.79, loss=0.0604, stable=True | final=98.88%, best=98.89%, AUC=1849.85, loss=0.0852, stable=True | -0.18pp |
| 256 | 0.0100 | final=99.41%, best=99.42%, AUC=1873.00, loss=0.0333, stable=True | final=98.87%, best=98.89%, AUC=1855.45, loss=0.0799, stable=True | -0.54pp |
| 512 | 0.0120 | final=99.47%, best=99.47%, AUC=1860.73, loss=0.0359, stable=True | final=98.83%, best=98.83%, AUC=1854.25, loss=0.0947, stable=True | -0.64pp |
| 1024 | 0.0120 | final=99.20%, best=99.35%, AUC=1858.38, loss=0.0448, stable=True | final=98.13%, best=98.25%, AUC=1824.02, loss=0.1212, stable=False | -1.07pp |
| 2048 | 0.0120 | final=99.09%, best=99.09%, AUC=1816.02, loss=0.0660, stable=True | final=97.79%, best=98.13%, AUC=1804.16, loss=0.1527, stable=True | -1.30pp |
| 4096 | 0.0120 | final=98.42%, best=98.46%, AUC=1793.69, loss=0.0944, stable=True | final=96.24%, best=96.47%, AUC=1663.60, loss=0.2176, stable=True | -2.18pp |

整体看，classic 在网络结构和 LR profile 重构后提升明显。Ising 在大 batch 下没有自然获得优势，原因并不是 QUBO 子问题无法求解，而是每 epoch 有效 step 数减少后，离散投影带来的单次扰动更难被后续 batch 修正。

## 4. BS1024：beta 与 sweeps 的系统测试

![bs1024_schedule](../../outputs/consolidated/mnist_ising_core/plots/bs1024_beta_sweeps_schedule.png)

| schedule | best params | metrics |
| --- | --- | --- |
| linear | sw=90, beta=0.1->5.0, init_sched=constant | final=98.58%, best=98.58%, AUC=1819.47, loss=0.1135, stable=True |
| cosine | sw=300, beta=0.1->5.0, init_sched=constant | final=98.54%, best=98.54%, AUC=1822.47, loss=0.1093, stable=False |

修正后的 cosine 采用 `sin(pi * t / 2)`，即初期 beta 上涨快、后期收束慢。它使早期更快进入利用，但并没有让高 sweeps 必然胜出。低到中等 sweeps 往往已经足够；过多 sweeps 会把当前 batch 的 QUBO 解优化得更坚决，却不一定提升泛化。

## 5. BS2048：binary target + 理论 force bound 后的重扫

![bs2048_tradeoff](../../outputs/consolidated/mnist_ising_core/plots/bs2048_acc_loss_tradeoff.png)

![bs2048_nohybrid_curves](../../outputs/consolidated/mnist_ising_core/plots/bs2048_nohybrid_top_curves.png)

| phase | params | metrics |
| --- | --- | --- |
| stage3_update_amount | sw=75, u=0.6, eta=0.36, g=0.003, beta=0.01->1.0, fb=2.5 | final=98.27%, best=98.27%, AUC=1766.38, loss=0.1398, stable=True |
| stage5_confirm | sw=75, u=0.6, eta=0.414, g=0.003, beta=0.01->1.0, fb=2.5 | final=98.08%, best=98.08%, AUC=1793.79, loss=0.1401, stable=True |
| stage3_update_amount | sw=60, u=0.6, eta=0.36, g=0.003, beta=0.01->1.0, fb=2.5 | final=98.02%, best=98.11%, AUC=1781.40, loss=0.1437, stable=True |
| stage2_beta_bound | sw=90, u=0.5, eta=0.36, g=0.003, beta=0.01->1.0, fb=2.5 | final=98.08%, best=98.08%, AUC=1803.75, loss=0.1446, stable=True |
| stage3_update_amount | sw=90, u=0.35, eta=0.36, g=0.003, beta=0.01->1.0, fb=2.5 | final=98.04%, best=98.04%, AUC=1774.11, loss=0.1462, stable=True |
| stage4_schedule_frequency | sw=75, u=0.6, eta=0.414, g=0.003, beta=0.01->1.0, fb=2.5 | final=98.26%, best=98.26%, AUC=1762.02, loss=0.1466, stable=True |
| stage2_beta_bound | sw=90, u=0.5, eta=0.36, g=0.003, beta=0.008->0.8, fb=3.5 | final=98.05%, best=98.05%, AUC=1773.07, loss=0.1509, stable=True |
| stage1_eta_gamma | sw=90, u=0.5, eta=0.36, g=0.003, beta=0.01->1.0, fb=3.0 | final=98.02%, best=98.02%, AUC=1804.83, loss=0.1540, stable=True |

这一阶段的计算范式发生了关键变化：Ising target 改为不含 learnable scale 的 `Z_binary = A @ W_spin`，force 进入 `tanh(beta * force * force_scale)` 前按理论 fan-in 缩放。于是旧 `beta=0.1->5.0` 与新 beta 范围不可比，beta 必须重新大范围搜索。

BS2048 的 no-hybrid loss-focused finetune 是目前最接近可用主线的一组结果。它能稳定达到约 98% 量级，但 train loss 仍显著高于 classic，说明离散更新已经能形成可泛化分类器，但优化目标的可微连续收敛质量仍不如 AdamW。

## 6. BS128：网络结构改变后的结果

![bs128_architecture](../../outputs/consolidated/mnist_ising_core/plots/bs128_architecture_curves.png)

simple no-residual 3-conv 模型让 classic 仍达到很高精度，但 Ising 大幅落后。这是一个重要负结果：去掉 residual/skip 后，classic 的连续优化仍能适应简化结构，而 Ising 的层级离散更新更依赖结构缓冲、BN 统计稳定和残差路径提供的误差旁路。

## 7. 当前总判断

- Classic 仍是 MNIST 20 epoch 正式口径下最强基线，尤其在改进网络结构和 batch-specific LR 后。
- 纯 p-bit Ising 的最好方向来自 BS2048 binary target + theoretical force bound + no-hybrid loss finetune，而不是早期 hybrid 或传统 Metropolis。
- Ising 的核心矛盾不是单个参数能否调到极致，而是 `lr / eta / beta / sweeps / update_prob / gamma` 对“探索到利用”和“离散跳跃幅度”的联合控制。
- 降低 train loss 是后续最重要目标之一；只追 final acc 容易选到泛化尚可但优化质量不足的配置。

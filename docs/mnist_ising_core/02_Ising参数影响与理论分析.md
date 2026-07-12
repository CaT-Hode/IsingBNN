# Ising 参数影响与理论分析

## 1. 当前最佳 no-hybrid 配置概览

| source | experiment | batch | metrics | params |
| --- | --- | --- | --- | --- |
| mnist_lr_profile_batch_gap_noema | mnist-ising-bs128-avgpool3block-noema-lr0p006-base-e20 | 128 | final=98.88%, best=98.89%, AUC=1849.85, loss=0.0852, stable=True | sw=300, beta=0.1->5.0, u=0.3, eta=0.4, g=0.01, fb=- |
| mnist_lr_profile_batch_gap_noema | mnist-ising-lrprofile-bs256-lr0p01-e20 | 256 | final=98.87%, best=98.89%, AUC=1855.45, loss=0.0799, stable=True | sw=300, beta=0.1->5.0, u=0.3, eta=0.4, g=0.01, fb=- |
| mnist_lr_profile_batch_gap_noema | mnist-ising-lrprofile-bs512-lr0p012-e20 | 512 | final=98.83%, best=98.83%, AUC=1854.25, loss=0.0947, stable=True | sw=300, beta=0.1->5.0, u=0.3, eta=0.4, g=0.01, fb=- |
| mnist_bs1024_beta_sweeps_schedule_noema | mnist-ising-bs1024-beta-sweep-stage1-sweeps-linear-90-sw90-bi0p1-bf5p0-b | 1024 | final=98.58%, best=98.58%, AUC=1819.47, loss=0.1135, stable=True | sw=90, beta=0.1->5.0, u=0.3, eta=0.6, g=0.01, fb=- |
| mnist_bs1024_lr0p012_ising_tuning | mnist-ising-bs1024-lr0p012-single-eta-0p6-sw300-bi0p1-bf5p0-bisconstant- | 1024 | final=98.57%, best=98.57%, AUC=1836.25, loss=0.1092, stable=True | sw=300, beta=0.1->5.0, u=0.3, eta=0.6, g=0.01, fb=- |
| mnist_bs1024_lr0p012_ising_tuning | mnist-ising-bs1024-lr0p012-eta0p6-beta-sched-sw300-bi0p1-bf5p0-bislinear | 1024 | final=98.56%, best=98.56%, AUC=1813.64, loss=0.1140, stable=True | sw=300, beta=0.1->5.0, u=0.3, eta=0.6, g=0.01, fb=- |
| mnist_bs1024_beta_sweeps_schedule_noema | mnist-ising-bs1024-beta-sweep-stage5-epochbeta-cosine-0p2to0p8-sw300-bi0 | 1024 | final=98.52%, best=98.55%, AUC=1831.23, loss=0.1127, stable=True | sw=300, beta=0.2->5.0, u=0.3, eta=0.6, g=0.01, fb=- |
| mnist_bs1024_lr0p012_ising_tuning | mnist-ising-bs1024-lr0p012-eta0p6-beta-sched-sw300-bi0p05-bf5p0-bislinea | 1024 | final=98.52%, best=98.52%, AUC=1842.18, loss=0.1073, stable=True | sw=300, beta=0.05->5.0, u=0.3, eta=0.6, g=0.01, fb=- |
| mnist_bs1024_beta_sweeps_schedule_noema | mnist-ising-bs1024-beta-sweep-stage2-betainit-linear-0p3-sw90-bi0p3-bf5p | 1024 | final=98.52%, best=98.52%, AUC=1830.10, loss=0.1118, stable=True | sw=90, beta=0.3->5.0, u=0.3, eta=0.6, g=0.01, fb=- |
| mnist_bs1024_lr0p012_ising_tuning | mnist-ising-bs1024-lr0p012-single-betafinal-6p5-sw300-bi0p1-bf6p5-biscon | 1024 | final=98.52%, best=98.52%, AUC=1824.14, loss=0.1158, stable=True | sw=300, beta=0.1->6.5, u=0.3, eta=0.4, g=0.01, fb=- |
| mnist_bs1024_lr0p012_ising_tuning | mnist-ising-bs1024-lr0p012-single-betainit-0p02-sw300-bi0p02-bf5p0-bisco | 1024 | final=98.51%, best=98.51%, AUC=1839.09, loss=0.1184, stable=True | sw=300, beta=0.02->5.0, u=0.3, eta=0.4, g=0.01, fb=- |
| mnist_bs1024_beta_sweeps_schedule_noema | mnist-ising-bs1024-beta-sweep-stage1-sweeps-cosine-220-sw220-bi0p1-bf5p0 | 1024 | final=98.51%, best=98.51%, AUC=1827.66, loss=0.1177, stable=True | sw=220, beta=0.1->5.0, u=0.3, eta=0.6, g=0.01, fb=- |

## 2. batch_size

`batch_size` 同时改变统计稳定性和每 epoch 更新步数。大 batch 让 `X^T X` 与 `H` 的估计更稳定，但 MNIST 每个 epoch 的 batch 数显著减少；当 Ising 一次更新造成不利离散跳跃时，后续可修正机会变少。因此大 batch 不会自动带来 Ising 优势，反而更容易暴露离散投影的不稳定。

## 3. lr

classic 与 Ising 使用相同 AdamW `lr` 才公平。对 Ising 来说，AdamW 主要更新非二值参数、scale、BN、threshold、PReLU、stem/head 等连续部分；二值卷积权重由 p-bit QUBO 更新。因此 `lr` 与 `ising_eta` 相关但不等价。提高 `lr` 能改善连续部分收敛，但若 `eta` 与 beta 同时偏强，会放大离散目标追踪的振荡。

## 4. sweeps

`sweeps` 是每次 p-bit 求解 QUBO 的退火步数。更高 sweeps 会更充分利用当前 batch 的局部目标，但不必然提升验证集泛化。BS1024/BS2048 数据都暗示存在有效区间：过低 sweeps 求解不足，过高 sweeps 容易让当前 batch 的局部解过硬。force bound 后，较低 sweeps 也可能足够，因为 beta 与 force scale 已经控制了更新硬度。

## 5. update_prob

`update_prob` 控制每个 sweep 中 p-bit 被更新的概率。它越接近 1，更新越接近大规模同步翻转；在稠密耦合的 QUBO 中，同步性太强可能引发振荡或过早锁定。较低到中等值保留异步随机性，通常更利于探索；但太低又会导致有效更新不足。理论 force bound 后，高 `update_prob` 变得比旧尺度下更可测试，但仍需要由 loss 与 tail stability 共同判断。

![bs2048_update_prob](../../outputs/consolidated/mnist_ising_core/plots/bs2048_update_prob_effect.png)

## 6. eta

`ising_eta` 用于构造局部目标，近似形式是 `Z_tilde = Z - eta * dZ` 或当前 binary target 范式下的目标偏移强度。它不是 AdamW 学习率，而是激活目标空间里的“信用分配步长”。`eta` 偏低时 Ising 子问题变化太小，训练慢；偏高时目标跨越过大，QUBO 会把权重推向不稳定离散解。后续更有价值的方向是带下界或分段的 eta schedule，而不是简单令 `eta = c * lr`。

## 7. gamma

`ising_gamma` 是 proximal / trust-region 项，惩罚新二值权重偏离旧权重。它越大，单次离散更新越保守，train loss 可能下降慢但曲线更稳；过小则容易快速追当前 batch 目标并导致 test acc 波动。大 batch 下 `gamma` 的稳定作用更明显，因为每个 epoch 的修正机会更少。

## 8. beta_init / beta_final

`beta` 是进入 `tanh(beta * force * force_scale)` 的逆温度，控制从随机探索到确定利用的转换。`beta_init` 太低时早期几乎随机，收敛慢；太高时早期探索不足，容易 basin 锁定。`beta_final` 太低时末期不够硬，权重不能充分利用局部目标；太高时会把当前 batch 的 QUBO 解锁得过死。

binary_unscaled target + theoretical force bound 后，beta 的物理意义改变了：实际硬度由 `beta * target_bound / (force_bound_coeff * fan_in)` 决定，旧的 `0.1->5.0` 不能直接迁移。

## 9. beta_sweep_schedule

`linear` 在 sweep 内匀速增加 beta。当前修正后的 `cosine` 是 `sin(pi*t/2)`，初期上涨快、后期收束慢。这使求解器更快从探索进入利用，同时在后段避免继续急剧变硬。实验结果显示 cosine 可以改善部分早期利用，但并没有消除 sweeps 过高导致的局部过拟合风险。

## 10. beta_init_schedule

`beta_init_schedule` 是跨 epoch 改变每次退火初始 beta 的机制。它试图让训练早期更探索、后期更确定。测试到 `0.8/1.0` 的 scheduler 后，主要风险是 early basin lock：若初始 beta 随 epoch 提升过快，后续 QUBO 会越来越不愿跳出早期离散结构。

## 11. target_bound / force_bound_coeff

理论 force scale 使用 `force_scale = target_bound / (force_bound_coeff * fan_in)`，其中卷积 fan-in 为 `kernel_h * kernel_w * in_channels/groups`。这不是统计最大最小值归一化，而是固定理论上限，目的是让不同层的 force 在进入 tanh 前具有可比较尺度。`target_bound` 越大，等效 beta 越大；`force_bound_coeff` 越大，等效 beta 越小。因此 `target_bound * beta / force_bound_coeff` 是理解新范式温度的关键量。

## 12. eta_schedule / step_interval

`eta_schedule` 控制 eta 随训练过程变化：`legacy_decay` 是固定衰减，`constant` 保持不变，`lr_ratio` 跟随 AdamW LR。实验中 `lr_ratio` 没有稳定胜出，原因是 AdamW LR 与 Ising 目标强度不在同一空间；后期 LR 变小时 eta 也变得过弱，可能让 Ising 失去修正能力。

`step_interval` 控制多少个 batch 触发一次 Ising 更新。它能降低更新频率，但不是 hybrid/blend；它不会把一次离散替换变成连续小步。因此它只能缓解扰动频率，不能解决单次跳跃幅度。

## 13. 网络结构与残差

simple no-residual 3-conv 的负结果说明：Ising 更新比 classic 更依赖网络结构提供的稳定缓冲。残差/skip 路径、BN 和适当池化能让二值层被替换后仍有连续路径保持特征分布，降低每层离散更新对全局输出的冲击。去掉 residual 后，classic 仍能通过连续梯度适应，但 Ising 的块坐标离散更新更容易破坏层间协同。

## 14. 理论解释

Ising 训练把每层二值权重更新转化为局部 QUBO。这个子问题的最优解是“当前 batch、当前激活、当前伪目标”下的离散最优，不等同于全数据泛化最优。参数调优本质上是在控制三件事：

1. 探索强度：由 beta、target_bound、update_prob、sweeps 决定。
2. 离散步长：由 eta、gamma、step_interval 和网络结构共同决定。
3. 与连续训练的耦合：由 AdamW lr、eta_schedule、BN/scale/threshold 的连续更新共同决定。

当探索太强，train loss 和 acc 上涨慢；当利用太强，当前 batch QUBO 会过早锁定；当离散步长过大，test acc 尾部波动明显；当 proximal 过强，模型保守且 loss 难降。当前所有实验共同指向一个结论：纯 p-bit Ising 不是“把 QUBO 解得越好越好”，而是要把 QUBO 求解强度限制在能帮助连续训练轨迹的范围内。

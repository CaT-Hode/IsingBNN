# MNIST / CIFAR-10 纯 p-bit Ising 训练实验总报告

## 0. 报告口径

本报告汇总当前项目中 MNIST 与 CIFAR-10 的主要实验结果，重点解释 Ising 相关参数的功能、实验效果和理论含义。文中只把 no-hybrid 纯 p-bit Ising 作为主线结论；早期 `ising_blend`、`ising_adam_binary_lr_scale` 等 hybrid / blend / Adam-binary 辅助路径只作为历史边界证据，不纳入最终推荐。

正式评价不只看 best test acc，还联合看 final test acc、accuracy AUC、train loss、达到阈值速度、后半程回落和末端波动。MNIST 的正式主线主要是连续 20 epoch；CIFAR-10 当前主线是 bs256 下逐步从 5/10/20/35 epoch 推到 50 epoch。

核心数据源：

- MNIST 归档：`outputs/consolidated/mnist_ising_core/`
- MNIST 中文分报告：`docs/mnist_ising_core/`
- CIFAR-10 实验目录：`outputs/experiments/cifar10_*`
- 本报告图表：`outputs/consolidated/ising_mnist_cifar_report/plots/`

## 1. 总览结论

![mnist_cifar_gap](../outputs/consolidated/ising_mnist_cifar_report/plots/mnist_cifar_final_gap_summary.png)

当前总体结论可以压缩为三句话：

1. MNIST 上，纯 p-bit Ising 能稳定接近 classic，部分设置可到 98% 以上，但在正式 20 epoch、同 lr / 同 batch / no-hybrid 口径下仍没有系统性超过 classic。
2. CIFAR-10 上，Ising 从早期 46% 左右逐步提升到 63% 左右，说明参数方向有效，但距离 classic 50epoch 的 81.70% 仍有显著差距。
3. 影响 Ising 的核心不是单个超参，而是 `beta / sweeps / update_mode / eta / gamma / force_scale / lr / 网络结构` 共同控制“探索、利用、离散步长和层间稳定性”。

代表性最终结果：

| 数据集 / 设置 | classic final | Ising final | gap | Ising 当前代表配置 |
|---|---:|---:|---:|---|
| MNIST bs128 | 99.06 | 98.88 | -0.18pp | sw=300, beta=0.1->5.0, u=0.3, eta=0.4 |
| MNIST bs256 | 99.41 | 98.87 | -0.54pp | sw=300, beta=0.1->5.0, u=0.3, eta=0.4 |
| MNIST bs1024 | 99.20 | 98.13 | -1.07pp | raised-lr baseline |
| MNIST bs2048 | 99.09 | 98.27 左右 | 约 -0.8pp | binary target + theoretical force bound |
| MNIST bs4096 | 98.42 | 96.24 | -2.18pp | raised-lr baseline |
| CIFAR-10 bs256 50epoch | 81.70 | 63.09 | -18.61pp | beta=1.0->10.0, sweeps=10, checkerboard |

## 2. 方法差异：classic 与 Ising 的训练流程

classic 路径是常规 AdamW 训练。模型前向得到 logits，loss 反向传播后，所有可训练参数由 AdamW 连续更新。二值卷积层仍通过项目里的二值化/STE 机制参与训练，但权重更新本质上是连续优化器负责。

Ising 路径保留同样的前向、loss、反向传播和连续参数 AdamW 更新，但对二值卷积权重增加一条 p-bit QUBO 更新路径。每隔 `step_interval` 个 batch，对指定二值层构造局部 QUBO：用当前输入激活 `A`、反向梯度 `dZ`、当前二值权重 `W_spin` 构造目标，然后由 Ising solver 给出新的二值权重。连续参数如 BN、scale、阈值、PReLU、stem/head 等仍由 AdamW 更新。

当前 no-hybrid 主线的关键设定：

- target 使用 `binary_unscaled`：`Z_binary = A @ W_spin`，不再把 learnable scale 混入 Ising target。
- backward 中保留 scale 对梯度的影响：`grad_binary = dZ * abs(scale).detach()`。
- force 使用理论 bound：`force_scale = target_bound / (force_bound_coeff * fan_in)`。
- p-bit 更新为 `S_prop = sign(R + tanh(beta * force * force_scale))`。
- energy / best-state 仍按原始 QUBO 评价，不对 energy 做 force scale。

这意味着 Ising 更新不是 AdamW 的替代品，而是二值层上的块坐标式离散优化器。它能把某一层在当前 batch 上推向更符合局部目标的二值解，但这个局部最优不一定等于全数据集泛化最优。

## 3. MNIST 实验总结

### 3.1 batch size 走势

![mnist_batch](../outputs/consolidated/mnist_ising_core/plots/batch_classic_vs_ising_summary.png)

MNIST raised-lr batch sweep 的结果显示，batch 增大不会自然带来 Ising 优势。bs128/256/512 上 Ising 与 classic 接近，但 bs1024 之后 gap 扩大。

| batch | lr | classic final | Ising final | Ising loss | 结论 |
|---:|---:|---:|---:|---:|---|
| 128 | 0.006 | 99.06 | 98.88 | 0.0852 | 最接近 classic |
| 256 | 0.010 | 99.41 | 98.87 | 0.0799 | classic 提升更大 |
| 512 | 0.012 | 99.47 | 98.83 | 0.0947 | gap 继续扩大 |
| 1024 | 0.012 | 99.20 | 98.13 | 0.1212 | Ising 稳定性下降 |
| 2048 | 0.012 | 99.09 | 约 98.27 | 约 0.14 | binary target 后恢复到 98% |
| 4096 | 0.012 | 98.42 | 96.24 | 0.2176 | 大 batch 下离散修正不足 |

理论解释：大 batch 会让当前 batch 的统计量更稳定，但每个 epoch 的更新步数减少。对于 Ising，单次二值替换带来的不利扰动需要后续 batch 修正；batch 越大，每 epoch 的修正机会越少。因此大 batch 不必然有利。

### 3.2 BS1024 beta / sweeps / schedule

![mnist_bs1024](../outputs/consolidated/mnist_ising_core/plots/bs1024_beta_sweeps_schedule.png)

BS1024 阶段重点比较了 `linear` 与修正后的 `cosine` sweep 内退火，以及不同 `sweeps`、`beta_init`、`beta_final`。

| schedule | 代表最优 | final | best | AUC | loss | 结论 |
|---|---|---:|---:|---:|---:|---|
| linear | sw=90, beta=0.1->5.0 | 98.58 | 98.58 | 1819.47 | 0.1135 | 稳定、final 最强 |
| cosine | sw=300, beta=0.1->5.0 | 98.54 | 98.54 | 1822.47 | 0.1093 | loss 更低但稳定性略差 |

修正后的 `cosine` 使用 `sin(pi*t/2)`，即初期 beta 上涨快、后期收束慢。它让 p-bit 更快进入利用区间，但没有让高 sweeps 必然胜出。MNIST BS1024 的结果说明：QUBO 子问题不是解得越充分越好，过高 sweeps 可能过度追随当前 batch。

### 3.3 BS2048 binary target + theoretical force bound

![mnist_bs2048_tradeoff](../outputs/consolidated/mnist_ising_core/plots/bs2048_acc_loss_tradeoff.png)

![mnist_bs2048_curves](../outputs/consolidated/mnist_ising_core/plots/bs2048_nohybrid_top_curves.png)

BS2048 的关键变化是从 scaled target 改到 `binary_unscaled target + theoretical_bound force_scale`。这使 beta 的物理意义发生变化，旧 `0.1->5.0` 不再可直接迁移。

代表结果：

| 配置 | final | best | AUC | loss | 说明 |
|---|---:|---:|---:|---:|---|
| sw=75, u=0.6, eta=0.36, gamma=0.003, beta=0.01->1.0, target_bound=2.5 | 98.27 | 98.27 | 1766.38 | 0.1398 | final acc 代表最优 |
| sw=75, u=0.6, eta=0.414, gamma=0.003, beta=0.01->1.0 | 98.08 | 98.08 | 1793.79 | 0.1401 | AUC 更好 |
| sw=60, u=0.6, eta=0.36, gamma=0.003 | 98.02 | 98.11 | 1781.40 | 0.1437 | 低 sweeps 也可用 |

这一阶段的负/正证据都很重要：理论 force bound 能让不同层的 force 尺度更可比，并让 beta 搜索变得有物理含义；但 train loss 仍显著高于 classic，说明局部离散优化仍不如连续 AdamW 在全局 loss 上平滑收敛。

### 3.4 update_prob 的作用

![mnist_update_prob](../outputs/consolidated/mnist_ising_core/plots/bs2048_update_prob_effect.png)

`update_prob` 控制每个 sweep 中有多少 p-bit 被更新。它越大，越接近同步更新；越小，越接近稀疏异步更新。理论 force bound 后，高 `update_prob` 比旧尺度下更可测试，因为 `tanh` 输入不会轻易爆硬。但实验仍显示中等区间更稳：太小有效更新不足，太大容易过度响应当前 batch。

### 3.5 网络结构：残差的重要性

![mnist_bs128_arch](../outputs/consolidated/mnist_ising_core/plots/bs128_architecture_curves.png)

simple no-residual 3-conv 结构是重要负结果。classic 在简化结构下仍能通过连续梯度达到高精度，但 Ising 明显退化。这说明残差/skip、BN、池化设计对 Ising 更重要：它们为离散权重替换提供层间缓冲，让特征分布不至于在单次 p-bit 更新后突变。

## 4. CIFAR-10 实验总结

### 4.1 从 5epoch 到 50epoch 的调参轨迹

![cifar_progression](../outputs/consolidated/ising_mnist_cifar_report/plots/cifar_ising_progression.png)

![cifar_loss_progression](../outputs/consolidated/ising_mnist_cifar_report/plots/cifar_ising_loss_progression.png)

CIFAR-10 难度明显高于 MNIST。初始 bs256 compile sweep 中，Ising 只有 46% 左右；经过 force scale、beta 范围、update mode、checkerboard 和 sweeps 调整，50epoch 下提升到 63% 左右。

| 阶段 | 代表最优 Ising | final | best | loss | 主要变化 |
|---|---|---:|---:|---:|---|
| 5epoch base | dense update | 46.96 | 46.96 | 1.4803 | 初始 CIFAR 路径验证 |
| 10epoch base | update_prob=0.25, soft beta, s5 | 52.57 | 52.57 | 1.3224 | 低 update_prob 更好 |
| 20epoch push60 | beta=0.01->1, u=0.25, s5, lr=0.01 | 57.45 | 57.45 | 1.2011 | lr 提升有效 |
| 35epoch stage2 | same core | 61.88 | 62.36 | 1.0904 | 首次稳定过 60 |
| 35epoch checkerboard s3 | beta_init scheduler 0.005->0.03, final=1 | 62.11 | 62.11 | 1.0909 | 固定 parity 更新有效 |
| 35epoch high beta | beta_init 0.02->0.15, final=5 | 62.91 | 62.91 | 1.0681 | force scale 后需更大 beta |
| 50epoch beta sweep | beta_init 0.02->0.25, final=6.5, s3 | 62.92 | 62.92 | 1.0361 | 更大 beta 降 loss |
| 50epoch high-beta sweeps | static beta=1.0->10.0, s10 | 63.09 | 63.09 | 1.0440 | 大 beta 下 s10 final 最强 |

### 4.2 force scale 后 beta 绝对范围需要变大

![cifar_beta_tradeoff](../outputs/experiments/cifar10_bs256_50epoch_checkerboard_s3_best_vs_classic_compile/plots/force_scaled_beta50_beta_tradeoff.png)

在 force scale 开启后，进入 p-bit 的实际硬度是 `beta * force * force_scale`。当 `force_scale = target_bound / (force_bound_coeff * fan_in)` 把层内 force 压到理论可控范围后，旧的 beta 绝对值偏小。CIFAR-10 50epoch 的结果验证了这一点：

| beta 设置 | final | best | AUC | loss | 结论 |
|---|---:|---:|---:|---:|---|
| beta_init 0.02->0.15, final=5.0 | 61.67 | 61.83 | 2682.26 | 1.0759 | 50epoch 下偏软 |
| beta_init 0.02->0.25, final=6.5 | 62.92 | 62.92 | 2725.45 | 1.0361 | 当前 scheduler 最优 |
| beta_init 0.05->0.30, final=10.0 | 62.81 | 62.88 | 2743.76 | 1.0491 | AUC 高，末端略波动 |
| static beta=1.0->10.0 | 62.16 | 62.89 | 2713.09 | 1.0468 | 高起点可用但 final 回落 |

结论：大 beta 是必要方向，但不是无限增大。低起点、逐渐提高的 `beta_init_schedule` 更利于早期探索；静态高 beta 更容易早期偏硬，best acc 可高但 final 不稳。

### 4.3 大 beta 下 sweeps 的影响

![cifar_sweeps_trend](../outputs/experiments/cifar10_bs256_50epoch_checkerboard_highbeta1p0_sweeps_compile/plots/highbeta_sweeps_metric_trends.png)

![cifar_sweeps_curves](../outputs/experiments/cifar10_bs256_50epoch_checkerboard_highbeta1p0_sweeps_compile/plots/highbeta_sweeps_acc_curves.png)

在 static `beta=1.0->10.0` 下扫描 `sweeps=1,2,3,5,7,8,9,10,12,15`，结果不是单调的。

| sweeps | final | best | AUC | loss | 说明 |
|---:|---:|---:|---:|---:|---|
| 1 | 62.87 | 63.32 | 2699.29 | 1.0475 | best 最高，final 回落 |
| 2 | 57.11 | 60.06 | 2577.39 | 1.1030 | 明显负例 |
| 3 | 62.16 | 62.89 | 2713.09 | 1.0468 | 稳但 final 不高 |
| 5 | 62.37 | 62.96 | 2734.78 | 1.0604 | AUC 尚可 |
| 8 | 62.16 | 62.45 | 2718.66 | 1.0517 | tail 稳 |
| 10 | 63.09 | 63.09 | 2733.01 | 1.0440 | final 最优 |
| 12 | 62.49 | 62.99 | 2777.26 | 1.0385 | AUC/loss 最优，tail 波动更大 |
| 15 | 61.38 | 62.51 | 2718.47 | 1.0546 | 过多 sweeps 回落 |

`s2` 的负结果很有启发。checkerboard 更新每个 sweep 会交替 parity；`s2` 正好让两个 parity 各更新一次，在高 beta 下可能快速形成“完整但过硬”的局部响应。`s1` 只更新半个 parity，保留更多随机性，因此反而 best 更高。`s10/s12` 能更充分利用当前 batch，但超过有效区间后，额外求解不再转化为更好泛化。

## 5. 参数功能与实验效果

### 5.1 `batch_size`

功能：控制每个 batch 的统计稳定性和每 epoch 的更新次数。

效果：MNIST 中 bs128/256/512 的 Ising 与 classic 较接近，大 batch 后 gap 扩大。CIFAR 当前固定 bs256。大 batch 会降低每 epoch 修正机会，Ising 的离散跳跃更难被后续 batch 平滑掉。

取向：MNIST 可在 128-512 区间寻找平衡；CIFAR 当前不宜过早扩大 batch，应先解决离散更新质量。

### 5.2 AdamW `lr`

功能：更新连续参数，也影响二值层周边的 BN、scale、threshold、PReLU、stem/head。

效果：MNIST raised-lr profile 明显提升 classic，也让 Ising 更公平；CIFAR 从默认 lr 到 `0.01` 后 Ising 过 60%。但 `lr` 与 `ising_eta` 不同空间，不能简单绑定。

取向：classic 和 Ising 必须同 lr 对齐；后续可用 `lr` 固定后调 Ising 参数，避免把优化器优势误判成 Ising 优势。

### 5.3 `sweeps`

功能：每次 p-bit 求解 QUBO 的内部迭代/退火步数。

效果：MNIST BS1024/BS2048 显示低到中等 sweeps 已经足够，高 sweeps 不必然好。CIFAR 大 beta 下 `s10` final 最优，`s12` AUC/loss 最优，`s15` 回落。

取向：`sweeps` 应看作“局部 QUBO 利用强度”，不是越高越好。小数据/稳定目标可较低；CIFAR 高 beta 下 10-12 值得继续微调。

### 5.4 `update_prob`

功能：probabilistic 模式下每个 sweep 被更新的 spin 比例。

效果：CIFAR 早期 `update_prob=0.25` 明显优于更密集同步更新。MNIST theoretical force bound 后较高 update_prob 可用，但中等值仍更稳。

取向：低到中等概率保留异步性，避免稠密耦合下同步振荡。接近 1 会变成大规模同步翻转，可能过早锁定。

### 5.5 `update_mode`

功能：决定哪些 spin 在每个 sweep 中更新。

- `probabilistic`：按 `update_prob` 随机更新。
- `even_odd`：按 spin 列索引奇偶交替。
- `checkerboard`：按二维 row/column parity 交替，适合把批内多个 QUBO 问题和权重位置一起做固定交错更新。

效果：CIFAR 中 `checkerboard` 与高 beta 配合后显著超过早期 probabilistic；20epoch 粗扫里 `even_odd s3` 曾是短程最优，但 35/50epoch 后 checkerboard 更适合继续推进。

取向：当前 CIFAR 主线采用 `checkerboard`；MNIST 仍以 p-bit 概率模式和理论 force bound 主线为主。

### 5.6 `eta`

功能：控制局部 target 偏移强度，可理解为激活空间里的 Ising 学习步长。

效果：MNIST 中 eta 过低训练慢，过高会让离散目标跨越太大。CIFAR 当前多轮固定 `eta=0.4`，下一步应围绕 high-beta `s10/s12` 调低或细扫 eta，以降低后半程回落。

取向：`eta` 不是 AdamW lr。它应与 beta、gamma 联动：beta 越硬，eta 过大越危险。

### 5.7 `gamma`

功能：proximal / trust-region 项，惩罚新二值权重偏离旧权重。

效果：MNIST BS2048 no-hybrid loss finetune 中小 `gamma=0.003` 比默认 0.01 更利于降 loss。gamma 太大保守，太小则容易追 batch 目标导致波动。

取向：在高 beta 或大 sweeps 下，可适当提高 gamma 控制跳跃；在 loss 降不动时，可降低 gamma 增加可塑性。

### 5.8 `beta_init` / `beta_final`

功能：p-bit 逆温度，控制 `tanh(beta * force * force_scale)` 的硬度。低 beta 探索强，高 beta 利用强。

效果：MNIST 旧尺度下常见 `0.1->5.0`；binary target + force bound 后旧范围不可比。CIFAR force-scaled 后，`0.02->0.25, final=6.5` 和 static `1.0->10.0` 都证明 beta 绝对范围必须增大。

取向：不要只看 `beta_final`，要看有效硬度 `beta * target_bound / (force_bound_coeff * fan_in)`。低起点 scheduler 更利于探索，静态高起点更容易早锁定。

### 5.9 `beta_sweep_schedule`

功能：控制一次 QUBO solve 内 beta 从 init 到 final 的上升方式。

效果：`linear` 匀速升温；修正后的 `cosine = sin(pi*t/2)` 是初期快、后期慢。MNIST BS1024 显示 cosine 可改善早期利用和 loss，但不保证 final 稳定胜出。

取向：cosine 更适合 force-scaled 后需要快速进入利用的场景；linear 更可控。

### 5.10 `beta_init_schedule`

功能：跨 epoch 改变每次退火初始 beta，使训练早期探索、后期更确定。

效果：MNIST 中过高地调到 0.8/1.0 有 early basin lock 风险。CIFAR `0.02->0.25, final=6.5` 说明适度提高 beta_init 能明显提升 50epoch 表现。

取向：scheduler 需要跟 epoch 数匹配。同一个 `0.02->0.15` 在 35epoch 与 50epoch 的实际中期硬度不同，不能直接复用。

### 5.11 `force_scale_mode` / `target_bound` / `force_bound_coeff`

功能：控制进入 `tanh` 前的 force 理论尺度。当前主线为 `theoretical_bound`：

```text
force_scale = target_bound / (force_bound_coeff * fan_in)
fan_in = kernel_h * kernel_w * in_channels / groups
```

效果：它不是统计 max/min 归一化，而是固定理论上限，让不同层的 force 尺度可比。引入后 beta 需要重新大范围搜索。

取向：`target_bound` 越大，等效 beta 越大；`force_bound_coeff` 越大，等效 beta 越小。后续调参应把 `target_bound * beta / force_bound_coeff` 看作一个组合温度尺度。

### 5.12 `eta_schedule`

功能：控制 eta 随训练变化。已有选项包括 `legacy_decay`、`constant`、`lr_ratio`。

效果：`lr_ratio` 没有稳定胜出，因为 AdamW lr 与 Ising target 偏移不是同一个空间。后期 lr 过低时，eta 跟着过低可能让 Ising 失去修正能力。

取向：当前主线保留 `legacy_decay`；后续可尝试有下界的分段 eta schedule。

### 5.13 `step_interval`

功能：每隔多少 batch 执行一次 Ising 更新。

效果：它降低离散更新频率，但不会把离散替换变成连续小步。CIFAR 当前 `step_interval=97`，约每 epoch 2 次 Ising 更新。

取向：若 tail 波动大，可以增大 interval 降低扰动频率；若训练太慢，可以减小 interval，但要联合 gamma/eta 控制单次跳跃。

### 5.14 正则参数：`weight_decay` / `dropout` / `label_smoothing`

功能：控制泛化与过拟合。MNIST 早期曾加入这些入口用于稳定曲线。

效果：适度正则能压低 test acc 波动，但不能从根本上解决 Ising 的离散目标追踪问题。CIFAR 当前保持默认正则，避免通过调正则掩盖 Ising 参数效果。

取向：在目标是比较 Ising 优化机制时，不宜频繁改正则；应优先固定正则后调 Ising 参数。

### 5.15 网络结构 / residual / pooling

功能：提供层间稳定路径和特征分布缓冲。

效果：MNIST simple no-residual 负结果说明 Ising 比 classic 更依赖 residual/BN/skip。classic 能靠连续梯度适应结构简化，Ising 的离散层替换更容易破坏层间协同。

取向：对 Ising 友好的结构应保留 residual 或等价缓冲路径，避免每次二值层更新直接改变整个网络的表示链路。

## 6. 理论解释：为什么会出现这些现象

Ising 更新把每层二值权重的训练变成局部 QUBO。这个 QUBO 的解是“当前 batch、当前激活、当前伪目标”的离散最优，而不是全数据分布上的连续最优。因此参数调优的本质是在控制局部最优对全局训练轨迹的干扰程度。

可以把参数分成四类：

| 类别 | 参数 | 控制对象 |
|---|---|---|
| 温度/探索 | `beta_init/final`, `beta_schedule`, `target_bound`, `force_bound_coeff` | p-bit 从随机到确定的硬度 |
| 更新量 | `sweeps`, `update_prob`, `update_mode`, `step_interval` | 每次 Ising solve 的有效 spin 更新数 |
| 目标步长 | `eta`, `eta_schedule`, `gamma` | 离散目标偏移和 trust region |
| 训练耦合 | `lr`, 正则, BN/scale/threshold, 网络结构 | 连续参数与二值更新的协同 |

当 beta 太低或 sweeps 太低，Ising 主要提供随机扰动，训练慢。  
当 beta 太高、sweeps 太高或 update 太同步，Ising 会把当前 batch 的局部 QUBO 解锁得太硬，泛化不一定好。  
当 eta 太大或 gamma 太小，单次二值更新跨越太大，test acc tail 波动明显。  
当 eta 太小或 gamma 太大，模型过度保守，train loss 难降。  
当网络没有 residual/BN 缓冲，二值层替换的分布冲击会直接传递到后续层。

因此，纯 p-bit Ising 的目标不是“把 QUBO 解到最优”，而是“让 QUBO 解在训练轨迹中提供合适强度的离散修正”。这也是为什么 CIFAR-10 中 `sweeps=10` 优于 `sweeps=15`，MNIST 中高 sweeps 不总是胜出，且 force scale 后 beta 必须重新搜索。

## 7. 当前最佳方向与后续建议

MNIST：

- 最稳方向仍是 `binary_unscaled target + theoretical_bound force scale + no-hybrid p-bit`。
- BS2048 的 loss-focused finetune 是当前最有研究价值的主线。
- 后续应继续降低 train loss，而不是只追 final acc。
- 大 batch 不应默认扩大，应优先在 bs128-512 上验证参数机制。

CIFAR-10：

- 当前最好 final：`beta=1.0->10.0, sweeps=10, checkerboard, eta=0.4, gamma=0.01`，final `63.09%`。
- 当前最好 AUC/loss 候选：`beta=1.0->10.0, sweeps=12`，AUC `2777.26`，loss `1.0385`。
- 下一轮建议围绕 `s10/s12` 调 `eta/gamma`，目标是保留 63% final，同时降低后半程回落。
- 另一个方向是把 `beta_init_schedule 0.02->0.25, final=6.5` 与 `sweeps=10/12` 交叉测试，看低起点探索和高 sweeps 利用能否兼得。

跨任务总结：

- MNIST 证明纯 p-bit Ising 可以接近 classic，但要精细控制温度和离散步长。
- CIFAR-10 证明同一机制在更复杂视觉任务上仍可逐步提升，但当前优化效率远低于 classic。
- 真正的瓶颈不是 solver 是否能运行，而是局部 QUBO 更新与全局深度网络训练目标之间的耦合。

## 8. 图表索引

MNIST：

- `outputs/consolidated/mnist_ising_core/plots/batch_classic_vs_ising_summary.png`
- `outputs/consolidated/mnist_ising_core/plots/bs1024_beta_sweeps_schedule.png`
- `outputs/consolidated/mnist_ising_core/plots/bs2048_acc_loss_tradeoff.png`
- `outputs/consolidated/mnist_ising_core/plots/bs2048_nohybrid_top_curves.png`
- `outputs/consolidated/mnist_ising_core/plots/bs2048_update_prob_effect.png`
- `outputs/consolidated/mnist_ising_core/plots/bs128_architecture_curves.png`

CIFAR-10：

- `outputs/consolidated/ising_mnist_cifar_report/plots/cifar_ising_progression.png`
- `outputs/consolidated/ising_mnist_cifar_report/plots/cifar_ising_loss_progression.png`
- `outputs/experiments/cifar10_bs256_50epoch_checkerboard_s3_best_vs_classic_compile/plots/force_scaled_beta50_beta_tradeoff.png`
- `outputs/experiments/cifar10_bs256_50epoch_checkerboard_highbeta1p0_sweeps_compile/plots/highbeta_sweeps_metric_trends.png`
- `outputs/experiments/cifar10_bs256_50epoch_checkerboard_highbeta1p0_sweeps_compile/plots/highbeta_sweeps_acc_curves.png`
- `outputs/experiments/cifar10_bs256_50epoch_checkerboard_highbeta1p0_sweeps_compile/plots/highbeta_sweeps_loss_curves.png`

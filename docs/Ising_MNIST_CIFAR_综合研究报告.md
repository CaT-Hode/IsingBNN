# MNIST / CIFAR-10 纯 p-bit Ising 训练综合研究报告

生成日期：2026-05-11

## 摘要

本报告合并项目中已有的 MNIST、CIFAR-10、force scale、全 compile、无 interval、固定 fan-in force scale 与 H-augmented Hamiltonian 相关中文报告，形成当前阶段的统一研究口径。

当前最重要的结论是：纯 p-bit Ising 更新已经能在 MNIST 上稳定接近 classic AdamW，在 CIFAR-10 上也从早期约 46% 提升到 62%-63% 区间；但在严格正式口径下，它仍没有超过 classic。最新 CIFAR-10 多 seed 复核中，classic 50epoch final test acc 为 `80.88±0.32%`，当前最佳 Ising 为 `62.67±0.60%`，均值 gap 约 `18.21pp`。MNIST 最新 sanity 中，bs128 classic 为 `99.41%`，Ising 最好为 `98.70%`；bs2048 classic 为 `98.79%`，Ising 最好约 `97.64%`。

因此，本项目当前的研究价值不应表述为“Ising 已经优于 classic”，而应表述为：在二值神经网络中，p-bit/Ising 可以作为一种局部离散权重更新机制稳定运行，并且其行为能通过 `beta / force_scale / sweeps / update_mode / eta / 网络结构` 被系统调控；真正瓶颈在于“当前 batch 的局部 QUBO 最优”与“全数据分布上的深度网络泛化目标”之间仍存在较大错配。

## 1. 报告来源与证据等级

本报告整合的主要文档与数据源如下：

| 来源 | 内容 | 当前用途 |
|---|---|---|
| `docs/mnist_ising_core/01_MNIST_Ising全过程实验报告.md` | MNIST 20epoch、batch sweep、BS1024、BS2048、结构实验 | MNIST 主线历史证据 |
| `docs/mnist_ising_core/02_Ising参数影响与理论分析.md` | Ising 参数功能和理论解释 | 参数功能解释基础 |
| `docs/MNIST_CIFAR_Ising_完整实验报告.md` | MNIST + CIFAR 阶段性总报告 | 跨数据集历史总结 |
| `docs/ForceScale_Ising_补充实验报告.md` | force scale 消融计划与初始诊断口径 | 批判性补充实验框架 |
| `docs/ForceScale_Ising_全compile无interval补充实验报告.md` | 全 compile、每 batch 更新、force mode 对照 | 新协议前一阶段证据 |
| `docs/ForceScale_FanIn_HAug_Beta重扫报告.md` | 无 gamma、`1/fan_in`、`J_aug`、多 seed 复核 | 当前最新主线 |
| `outputs/consolidated/mnist_ising_core/` | MNIST 合并指标、history、图表 | MNIST 归档源 |
| `outputs/consolidated/force_scale_compile_step1_core/` | 全 compile 无 interval force scale 对照 | legacy-to-current 过渡证据 |
| `outputs/consolidated/force_scale_fanin_haug_beta_resweep/` | 最新 fan-in/H-augmented 实验 | 当前最高优先级证据 |

为避免把历史探索误当成最终结论，本报告使用以下证据等级：

| 等级 | 定义 | 使用方式 |
|---|---|---|
| A | 全 compile、无 step interval、no-hybrid、多 seed 或严格连续正式 run | 当前主结论优先依据 |
| B | 全 compile、无 interval、单 seed 筛选 | 参数方向证据 |
| C | 早期 MNIST 20epoch/no EMA/旧 force scale 或旧 scheduler | 历史趋势证据 |
| D | hybrid/blend/Adam-binary、resume 拼接、旧 step_interval、未严格 compile | 仅作边界证据，不纳入主结论 |

## 2. 当前正式协议

### 2.1 研究边界

当前主线只考虑纯 p-bit Ising，不再使用以下路径：

- `ising_blend`
- `ising_adam_binary_lr_scale`
- Adam-binary 辅助步
- 连续权重混合更新
- Metropolis 替代 p-bit，因历史测试未优于 p-bit

这些历史结果只说明某些混合策略或替代求解器可能改变边界，但不属于本研究的核心目标。

### 2.2 最新训练口径

最新主线采用：

- `compile_model=True`，正式 run 必须 `compile_active=True`。
- `drop_last_train=True`，减少动态 batch shape 引发的重编译。
- Ising 每个 batch 更新一次，`step_interval` 已从 active code/API/报告主线中移除。
- `gamma` 为兼容忽略字段，不进入哈密顿量。
- force scale 主线固定为 `force_scale = 1 / fan_in`。
- `h` 并入扩展耦合矩阵 `J_aug`，额外固定自旋恒为 `+1`。
- `eta_schedule=lr_ratio` 作为默认：`eta_epoch = eta_initial * current_lr / initial_lr`。
- checkerboard/even_odd 最小 `sweeps=2`；probabilistic 最小 `sweeps=ceil(1/update_prob)`，保证每个自旋至少有一次或期望一次更新机会。

### 2.3 classic 与 Ising 训练流程差异

classic 训练是标准 AdamW 路径：前向得到 logits，计算 loss，反向传播后由 AdamW 更新全部可训练连续参数。二值卷积层仍通过项目中的二值化/STE 机制参与训练，但权重更新本质上由连续优化器完成。

Ising 训练保留同样的前向、loss、反向传播和连续参数 AdamW 更新，但对二值卷积权重增加一条局部 QUBO/p-bit 更新路径。每个 batch 后，针对二值层构造局部二次能量，将当前输入激活、反向梯度、当前二值权重映射为 Ising/QUBO 问题，再由 p-bit solver 给出新的二值权重。BN、scale、threshold、RPReLU、stem/head 等连续参数仍由 AdamW 负责。

这意味着 Ising 不是 AdamW 的替代品，而是二值卷积权重上的离散块坐标更新器。它能在当前 batch 的局部目标上快速改变二值权重，但这个局部目标并不等价于全数据集泛化目标。

## 3. 哈密顿映射与范式演化

### 3.1 早期 scaled target 范式

早期 Ising target 包含 learnable scale，导致不同层、不同训练阶段的 QUBO 数值尺度与模型内部 scale 强耦合。这个阶段能跑通，并在 MNIST 小规模 sweep 中观察到 Ising 可接近 classic，但参数解释性较弱。

### 3.2 binary_unscaled target + theoretical bound

之后 target 改为：

```text
Z_binary = A @ W_spin
```

不再把 learnable scale 混入 direct target；backward 中仍保留 scale 对梯度的影响。force 进入 `tanh` 前用理论 bound 缩放：

```text
force_scale = target_bound / (force_bound_coeff * fan_in)
fan_in = kernel_h * kernel_w * in_channels / groups
```

该范式使不同层 force 的理论尺度可比，也让 beta 的解释转向有效温度：

```text
effective_temperature_scale ~ beta * target_bound / force_bound_coeff
```

但这也导致旧的 `beta=0.1->5.0` 与新范式不可直接比较，必须重新大范围搜索 beta。

### 3.3 固定 `1/fan_in` + 无 gamma + H-augmented 当前范式

最新范式进一步收紧：

```text
force_scale = 1 / fan_in
```

旧 `target_bound` / `force_bound_coeff` 被视为与 beta 功能重叠，因此从新主线移除。`gamma` proximal 惩罚项也被去除，只作为兼容字段记录。线性项 `h` 通过额外固定自旋并入扩展耦合矩阵：

```text
S_aug = [S, 1]
E(S) = S^T J S + h^T S
E(S_aug) = S_aug^T J_aug S_aug
J_aug[:N, N] = 0.5 * h
J_aug[N, :N] = 0.5 * h
S_aug[N] = 1, fixed
```

这一变化的好处是能量计算与 best-state 选择统一到扩展矩阵形式，并减少单独处理 `h` 的逻辑分支。其代价是矩阵维度增加一维，实际是否加速取决于 batch、层宽和 batched matmul 成本。

## 4. 核心结果总览

### 4.1 当前最重要的最终对比

| 数据集 / 协议 | classic | Ising | gap | 说明 |
|---|---:|---:|---:|---|
| MNIST bs128，最新 fan-in sanity，20epoch | 99.41 | 98.70 | -0.71pp | Ising 未破坏 MNIST，但仍低于 classic |
| MNIST bs2048，最新 fan-in sanity，20epoch | 98.79 | 97.64 | -1.15pp | 大 batch 下 Ising gap 扩大 |
| CIFAR-10 bs256，最新 fan-in 多 seed，50epoch | 80.88±0.32 | 62.67±0.60 | -18.21pp | Ising 仍明显落后 |
| MNIST bs2048，旧 binary target + theoretical bound | 99.09 | 98.27 | -0.82pp | 历史 MNIST 最接近的 no-hybrid 方向之一 |
| CIFAR-10，旧 theoretical_bound + gamma 阶段 | 约 81 | 63.12 单 seed | 约 -18pp | force scale 有效，但非最终协议 |

### 4.2 关键图表

MNIST batch 走势：

![MNIST batch summary](../outputs/consolidated/mnist_ising_core/plots/batch_classic_vs_ising_summary.png)

MNIST BS1024 beta/sweeps/schedule：

![MNIST bs1024 beta sweeps](../outputs/consolidated/mnist_ising_core/plots/bs1024_beta_sweeps_schedule.png)

MNIST BS2048 acc-loss tradeoff：

![MNIST bs2048 tradeoff](../outputs/consolidated/mnist_ising_core/plots/bs2048_acc_loss_tradeoff.png)

CIFAR-10 历史提升轨迹：

![CIFAR progression](../outputs/consolidated/ising_mnist_cifar_report/plots/cifar_ising_progression.png)

最新 CIFAR-10 多 seed final acc：

![CIFAR seed final acc](../outputs/consolidated/force_scale_fanin_haug_beta_resweep/plots/stage5_cifar_seed_final_acc.png)

最新 Stage3 update/sweeps 趋势：

![Stage3 update sweeps](../outputs/consolidated/force_scale_fanin_haug_beta_resweep/plots/stage3_update_sweeps_final_acc.png)

最新 MNIST sanity：

![MNIST fanin sanity](../outputs/consolidated/force_scale_fanin_haug_beta_resweep/plots/stage5_mnist_sanity_final_acc.png)

## 5. MNIST 实验总结

### 5.1 batch size 走势

早期 MNIST raised-lr batch sweep 显示，Ising 在 bs128/256/512 可以接近 classic，但 batch 增大后 gap 扩大。

| batch | lr | classic final | Ising final | Ising loss | 结论 |
|---:|---:|---:|---:|---:|---|
| 128 | 0.006 | 99.06 | 98.88 | 0.0852 | 最接近 classic 的历史 batch |
| 256 | 0.010 | 99.41 | 98.87 | 0.0799 | classic 提升更明显 |
| 512 | 0.012 | 99.47 | 98.83 | 0.0947 | gap 继续扩大 |
| 1024 | 0.012 | 99.20 | 98.13 | 0.1212 | Ising 稳定性下降 |
| 2048 | 0.012 | 99.09 | 98.27 左右 | 约 0.14 | binary target 后恢复到 98% |
| 4096 | 0.012 | 98.42 | 96.24 | 0.2176 | 大 batch 下明显落后 |

解释：大 batch 提高了 batch 统计稳定性，但减少了每 epoch 更新次数。Ising 的一次二值更新是离散跳跃，如果某次跳跃方向对泛化不利，较少的后续 batch 修正机会会放大问题。

### 5.2 BS1024 beta/sweeps/schedule

BS1024 阶段修正了 cosine 退火：使用 `sin(pi*t/2)`，使 beta 初期上涨快、后期收束慢。结果显示：

| schedule | 代表配置 | final | best | AUC | loss | 判断 |
|---|---|---:|---:|---:|---:|---|
| linear | sweeps=90, beta=0.1->5.0 | 98.58 | 98.58 | 1819.47 | 0.1135 | final 更强且稳定 |
| cosine | sweeps=300, beta=0.1->5.0 | 98.54 | 98.54 | 1822.47 | 0.1093 | loss 更低但稳定性略差 |

重要结论是：QUBO 子问题不是解得越充分越好。高 sweeps 可能过度追随当前 batch，降低泛化收益。

### 5.3 BS2048 binary target 与 loss-focused finetune

BS2048 是 MNIST 上最有研究价值的 no-hybrid 阶段之一。采用 `binary_unscaled target + theoretical_bound force_scale` 后，pure Ising 可以稳定到 98% 以上。

| 配置摘要 | final | best | AUC | loss | 说明 |
|---|---:|---:|---:|---:|---|
| sw=75, u=0.6, eta=0.36, gamma=0.003, beta=0.01->1.0, target_bound=2.5 | 98.27 | 98.27 | 1766.38 | 0.1398 | final acc 历史代表 |
| sw=75, u=0.6, eta=0.414, gamma=0.003, beta=0.01->1.0 | 98.08 | 98.08 | 1793.79 | 0.1401 | AUC 更好 |
| sw=60, u=0.6, eta=0.36, gamma=0.003 | 98.02 | 98.11 | 1781.40 | 0.1437 | 低 sweeps 也可用 |

不过 train loss 仍明显高于 classic。这个结果说明 Ising 可以形成可泛化分类器，但优化质量、收敛平滑性和可微目标下降仍不如 AdamW。

### 5.4 网络结构消融

simple no-residual 3-conv 是重要负结果。classic 在简化结构下仍能达到高精度，而 Ising 明显退化。历史结果显示：

| 模型 | classic final | Ising final | 结论 |
|---|---:|---:|---|
| simple no-residual 3conv | 99.19 | 96.42 | 去残差后 Ising 大幅退化 |
| 当前残差/BN/缓冲结构 | 99% 左右 | 98%+ | Ising 更可用 |

这说明 Ising 比 classic 更依赖 residual、BN、skip 或等价缓冲路径。连续优化能逐层适应结构变化，但离散权重替换会造成特征分布突变；残差路径能缓冲这种突变。

## 6. CIFAR-10 实验总结

### 6.1 历史提升轨迹

CIFAR-10 难度明显高于 MNIST。Ising 从早期 5epoch/10epoch 的 46%-52% 逐步提升到 62%-63% 区间，说明参数方向有效，但距离 classic 仍很远。

| 阶段 | 代表配置 | final | best | loss | 主要变化 |
|---|---|---:|---:|---:|---|
| 5epoch base | 初始 compile sweep | 46.96 | 46.96 | 1.4803 | 跑通 CIFAR 路径 |
| 10epoch base | update_prob=0.25, soft beta, s5 | 52.57 | 52.57 | 1.3224 | 低 update_prob 更好 |
| 20epoch push60 | beta=0.01->1, u=0.25, s5, lr=0.01 | 57.45 | 57.45 | 1.2011 | lr 提升有效 |
| 35epoch stage2 | same core | 61.88 | 62.36 | 1.0904 | 首次稳定过 60 |
| 35epoch checkerboard s3 | beta_init scheduler, final=1 | 62.11 | 62.11 | 1.0909 | 固定 parity 更新有效 |
| 35epoch high beta | beta_init 0.02->0.15, final=5 | 62.91 | 62.91 | 1.0681 | force scale 后 beta 需变大 |
| 50epoch high beta | static beta=1.0->10.0, s10 | 63.09 | 63.09 | 1.0440 | 旧阶段单 seed final 最强 |

### 6.2 全 compile 无 interval force scale 对照

全 compile 无 interval 阶段要求每个 batch 都执行 Ising 更新，并引入 force mode 对照。该阶段最重要的发现是：CIFAR 上 `theoretical_bound` 显著优于 `none` 和 `batch_rms`，但 MNIST 上优势不稳定。

| 数据集 | force mode | 代表结果 | 判断 |
|---|---|---|---|
| CIFAR-10 | none | final 约 53.35 | 明显偏弱 |
| CIFAR-10 | theoretical_bound | final 可到 63.12 单 seed | 当前旧 force 阶段最好 |
| CIFAR-10 | batch_rms | final 约 60.83 | 可用但低于 theoretical |
| MNIST | none / batch_rms / theoretical | 结论混合 | 不足以证明 theoretical 一定最优 |

这迫使报告收紧早期表述：force scale 是有价值的主线，但不能说“理论 bound 已被完全证明最优”。它在 CIFAR 上证据强，在 MNIST 上仍需同协议复核。

### 6.3 固定 `1/fan_in` + H-augmented 最新结果

最新阶段去掉 gamma、去掉 force multiplier，并将 `h` 并入 `J_aug`。在这一新范式下，CIFAR 重新大范围搜索 beta、sweeps、update mode、eta。

阶段结果：

| 阶段 | top 配置 | final | best | loss | 结论 |
|---|---|---:|---:|---:|---|
| Stage1 beta 粗扫 | beta=1.0->10.0, cosine, checkerboard, s5 | 53.53 | 53.53 | 1.2947 | 高 beta 起点可用 |
| Stage2 beta init schedule | beta=1.0->10.0, constant, s5 | 61.89 | 61.89 | 1.0866 | constant final 最好 |
| Stage2 best/loss | beta=1.0->10.0, linear_epoch 1->5 | 61.38 | 62.37 | 1.0824 | best/loss 有优势但 tail 不稳 |
| Stage3 sweeps/update | probabilistic up=0.75, sweeps=4 | 62.15 | 62.27 | 1.0811 | 每 batch 更新下 probabilistic 追上/略超 checkerboard |
| Stage4 eta single seed | eta=0.25 | 62.12 | 62.34 | 1.0709 | final 最好 |
| Stage4 best acc | eta=0.35 | 61.94 | 62.96 | 1.0501 | best 最高 |
| Stage4 lowest loss | eta=0.5 | 62.09 | 62.63 | 1.0415 | loss 最低 |

多 seed 复核：

| group | n | final mean±std | best mean | loss mean | AUC mean | tail5 std | max drop |
|---|---:|---:|---:|---:|---:|---:|---:|
| classic | 3 | 80.88±0.32 | 81.21 | 0.4504 | 3598.52 | 0.370 | 2.273 |
| Ising eta=0.25 | 3 | 62.67±0.60 | 62.86 | 1.0550 | 2771.62 | 0.514 | 4.417 |
| Ising eta=0.5 | 3 | 62.51±0.63 | 62.90 | 1.0532 | 2784.67 | 0.586 | 2.893 |
| Ising eta=0.35 | 3 | 62.07±0.91 | 62.95 | 1.0503 | 2789.68 | 0.491 | 2.567 |
| Ising eta=0.65 | 3 | 61.94±0.27 | 62.79 | 1.0584 | 2765.97 | 0.864 | 2.827 |

结论：`eta=0.25` 是 final mean 最优，`eta=0.5` 在 AUC 和 loss 上更有吸引力，`eta=0.35` best mean 更高。三者差距不大，但都远低于 classic。

## 7. 参数功能、实验效果与取值取向

### 7.1 `batch_size`

功能：控制 batch 统计稳定性和每 epoch 更新次数。

实验效果：MNIST bs128-512 中 Ising 接近 classic，bs1024 以上 gap 扩大。CIFAR 当前主线固定 bs256。

取向：Ising 不应盲目扩大 batch。大 batch 降低 per-epoch 修正次数，会放大单次离散更新造成的分布扰动。

### 7.2 AdamW `lr`

功能：更新连续参数，包括 BN、scale、threshold、PReLU、stem/head，以及非 Ising 控制的参数。

实验效果：MNIST raised-lr profile 提升 classic，也让比较更公平；CIFAR lr=0.01 是过 60% 的关键前提。

取向：classic 和 Ising 必须同 lr 对齐；之后再调 Ising 参数，避免把连续优化器收益误判成 Ising 收益。

### 7.3 `eta`

功能：控制 Ising 伪目标的偏移强度，是激活目标空间里的离散学习步长。

实验效果：eta 太小训练慢，eta 太大使局部 QUBO 目标跨越过大。最新 CIFAR 中 eta=0.25 final mean 最好，eta=0.5 loss/AUC 更好，eta=0.8 单 seed 明显回落。

取向：在无 gamma 后，eta 承担了更多 trust-region 职能。它应与 lr 有关系，但不宜被简单等同于 lr；当前 `lr_ratio` 是合理起点，但未来可能需要带下界或分段 schedule。

### 7.4 `sweeps`

功能：控制每次 QUBO/p-bit 求解的内部更新步数。

实验效果：MNIST 中低到中等 sweeps 往往足够；CIFAR 旧 high-beta 阶段 s10 final 最好、s12 AUC/loss 最好、s15 回落；最新每 batch 更新协议中 `probabilistic up=0.75, sweeps=4` 最好。

取向：sweeps 是局部利用强度，不是越高越好。每 batch 更新后，旧 `sweeps=10, interval≈97` 不能直接等价为新协议的 `sweeps=10`。

### 7.5 `update_prob`

功能：probabilistic 模式下每个 sweep 中被更新的自旋比例。

实验效果：低到中等 `update_prob` 保留异步性，避免同步振荡；最新 fan-in 阶段 `update_prob=0.75, sweeps=4` 在 CIFAR 上多 seed 被保留下来，说明 force scale 收紧后较高概率也可以用。

取向：`update_prob` 接近 1 会接近同步更新，可能过早锁定；太低则有效更新不足。必须与 sweeps 一起看有效更新量。

### 7.6 `update_mode`

功能：决定每个 sweep 更新哪些自旋。

| 模式 | 含义 | 实验观察 |
|---|---|---|
| probabilistic | 按概率随机更新 | 最新 fan-in 阶段 `up=0.75, sweeps=4` 最好 |
| even_odd | 按列奇偶交替 | 曾在短程实验中有效，但长期不稳定胜出 |
| checkerboard | 按位置 parity 交替 | 旧 force scale/high beta 阶段表现强，适合稳定 parity 更新 |

取向：update mode 的优劣依赖 beta、sweeps 和是否每 batch 更新。旧结论“checkerboard 最强”已经被削弱为“在旧 beta/force/interval 口径下较强”。

### 7.7 `beta_init` / `beta_final`

功能：p-bit 逆温度，控制 `tanh(beta * force * force_scale)` 从探索到利用的硬度。

实验效果：旧 MNIST 多使用 `0.1->5.0`；force scale 改变后，CIFAR 需要更大 beta，最新 fan-in 阶段 `1.0->10.0` 成为主线。beta 太低偏随机，太高会早期锁定或 tail 回落。

取向：beta 必须和 force scale 一起解释。固定 `1/fan_in` 后，beta 绝对值需要重新搜索，不能沿用旧范围。

### 7.8 `beta_sweep_schedule`

功能：控制一次 solve 内 beta 如何从 init 到 final。

实验效果：修正后的 cosine 使用 `sin(pi*t/2)`，初期快、后期慢。它能更快进入利用区间，但并不保证 final 优于 linear。

取向：cosine 适合需要快速利用的场景；linear 更可控。当前 CIFAR fan-in 主线偏向 cosine。

### 7.9 `beta_init_schedule`

功能：跨 epoch 调整每次退火的初始 beta。

实验效果：旧 CIFAR 中 `0.02->0.25, final=6.5` 有效；最新 fan-in 阶段 `linear_epoch 1->5` best/loss 有优势，但 final 不如 constant 稳。

取向：scheduler 可以改善 early exploration 与后期利用的平衡，但过快提高 beta_init 会造成 basin lock。

### 7.10 `force_scale`

功能：控制进入 tanh 前 force 的尺度，让不同层的有效温度可比。

历史阶段：

```text
force_scale = target_bound / (force_bound_coeff * fan_in)
```

当前阶段：

```text
force_scale = 1 / fan_in
```

实验效果：CIFAR 上 theoretical bound 明显优于 none/batch_rms；MNIST 上结论更混合。最新 fan-in 范式可运行并可解释，但仍缺少 `none/batch_rms` 在同一无 gamma、全 compile、每 batch 更新协议下的最终多 seed 对照。

取向：不能再说 force scale 已完全证明最优，只能说它是当前更可解释且在 CIFAR 上更有效的主线。

### 7.11 `gamma`

功能：历史上是 proximal/trust-region 惩罚项，控制新二值权重偏离旧权重的程度。

实验效果：旧 BS2048 loss-focused 阶段小 gamma 有助于平衡 loss 和稳定性。但用户已要求去除 gamma，目前 active 映射中 `gamma` 不参与计算。

取向：gamma 的稳定作用现在应由 eta、beta、sweeps、update mode 和网络结构承担。历史 gamma 结果只能说明“trust-region 机制有价值”，不能作为当前主线参数。

### 7.12 `step_interval`

功能：历史上控制每隔多少 batch 执行一次 Ising 更新。

实验效果：旧 CIFAR 中 interval 让每 epoch 约 2 次 Ising 更新，降低离散扰动频率。但这与当前“每 batch 更新”协议不可比较。

取向：已完全移除，不再纳入当前主线。

### 7.13 网络结构

功能：提供离散更新后的特征分布缓冲。

实验效果：simple no-residual 对 Ising 是明显负例。残差、BN、skip、合适 pooling 对 Ising 的重要性高于 classic。

取向：研究 Ising 优化机制时，不应把网络结构过度简化；应保留足够的缓冲路径，否则离散更新误差会直接传播。

## 8. 理论解释

### 8.1 局部 QUBO 与全局泛化目标的错配

Ising 每次更新求解的是：

```text
当前 batch + 当前激活 + 当前伪目标 下的局部二值权重问题
```

而 classic AdamW 优化的是全训练分布上的可微目标估计。即使 QUBO 在当前 batch 上能量下降，也不保证 test acc、AUC 或 train loss 在后续 epoch 更好。

这解释了为什么：

- sweeps 不是越高越好；
- beta 不是越硬越好；
- update_prob 接近 1 不一定更强；
- best acc 高的配置 final acc 可能回落；
- train loss 常常显著高于 classic。

### 8.2 探索、利用与离散步长

可以把 Ising 参数归入四类：

| 类别 | 参数 | 控制对象 |
|---|---|---|
| 温度/探索 | `beta_init/final`, `beta_sweep_schedule`, `beta_init_schedule`, `force_scale` | p-bit 从随机到确定的硬度 |
| 有效更新量 | `sweeps`, `update_prob`, `update_mode` | 单次 solve 中多少自旋获得更新机会 |
| 目标步长 | `eta`, 历史 `gamma` | 离散目标偏移与 trust region |
| 训练耦合 | AdamW `lr`, BN/scale/threshold, 网络结构 | 连续参数与离散权重协同 |

当探索太强，训练慢；当利用太强，当前 batch 的局部 QUBO 会过早锁死；当 eta 太大，离散目标跨越太远；当网络没有残差缓冲，单层权重替换会直接扰动后续特征分布。

### 8.3 force scale 为什么改变 beta 量级

旧公式中 force 可能随 fan-in 和层内统计量增长，beta 较小也可能使 `tanh(beta * force)` 饱和。加入理论 force scale 后，进入 tanh 的量被压到可解释范围，因此旧 beta 会偏软。固定 `1/fan_in` 后，beta 的作用更接近“全局温度旋钮”，需要大范围重扫。

### 8.4 H-augmented 的意义与限制

将 h 并入 `J_aug` 的理论意义是统一能量形式：

```text
E = S_aug^T J_aug S_aug
```

这减少了 solver 中对线性项的特殊处理，也让固定自旋承担偏置项。但它不是免费的加速：矩阵维度增加一维，且不同 output/channel 的 h 仍不同，所以实际速度收益取决于 batched matmul 是否抵消了维度增加。

## 9. 哪些结论被支持、削弱或推翻

### 9.1 被支持的结论

- p-bit Ising 可以在 MNIST 上稳定接近 classic。
- CIFAR-10 上，force scale、beta 范围、update mode、eta 调整能显著提高 Ising，从 46% 左右提升到 62%-63%。
- `sweeps` 和 `update_prob` 控制的是有效更新量，存在最佳区间。
- Ising 更依赖 residual/BN/skip 等结构缓冲。
- force scale 改变后 beta 必须重新搜索。

### 9.2 被削弱的结论

- “theoretical force scale 必然最优”：CIFAR 上证据强，但 MNIST 和最新无 gamma 同协议消融仍不足。
- “checkerboard 是最终最佳 update mode”：旧阶段成立，最新 fan-in 每 batch 更新下 probabilistic up=0.75 更强。
- “高 sweeps 能提升效果”：多个阶段显示高 sweeps 可能过拟合当前 batch。
- “eta 应简单绑定 lr”：`lr_ratio` 合理但并未证明最优。

### 9.3 被推翻或不再采用的结论

- hybrid/blend/Adam-binary 路径不纳入研究主线。
- resume 拼接曲线不作为正式结果。
- step_interval 旧结果不能解释当前每 batch 更新协议。
- gamma 旧结论不能直接迁移到当前无 gamma 映射。

## 10. 当前不足与后续实验建议

### 10.1 仍不足的证据

1. 最新 `1/fan_in + no gamma + J_aug` 范式下，还没有完成 `force_scale=none/batch_rms/theoretical` 的同协议多 seed 对照。
2. MNIST 最新 fan-in sanity 只有单 seed，不能完全评估方差。
3. CIFAR 的 train loss 与 classic gap 很大，说明当前 Ising 主要提升 acc，但优化质量不足。
4. 诊断指标虽已记录，但还没有系统分析 `tanh_saturation_rate / spin_flip_rate / energy_drop` 与最终泛化之间的相关性。
5. 网络结构结论仍主要来自 MNIST；CIFAR 上是否需要专门为 Ising 设计结构尚未验证。

### 10.2 建议的下一轮实验

优先级 1：最新范式 force scale 消融。

- 固定 `no gamma + J_aug + every batch + compile`。
- CIFAR bs256，50epoch，seeds 2026/2027/2028。
- 比较 `none`、`batch_rms`、`1/fan_in`。
- 重点看 final acc、loss、AUC、tail5、diagnostics。

优先级 2：围绕 eta=0.25/0.5 的 loss-focused 调参。

- 固定 beta=1.0->10.0、probabilistic up=0.75、sweeps=4。
- 测 `eta=0.2,0.25,0.3,0.4,0.5`。
- 同时测试 beta_final `8,10,12`，观察 loss 与 tail 回落。

优先级 3：diagnostics 机制分析。

- 绘制每层 `beta_force_mean/std/max`。
- 绘制 `tanh_saturation_rate` 与 test acc 回落的关系。
- 统计 `spin_flip_rate` 是否在后期过低或过高。
- 比较 energy drop 大小与泛化是否一致。

优先级 4：结构适配。

- 在 CIFAR 上测试更强残差缓冲、更多 BN 稳定路径或更温和的二值层替换策略。
- 目标不是提高 classic，而是降低 Ising 离散更新对后续层分布的冲击。

## 11. 最终结论

截至当前阶段，纯 p-bit Ising 训练已经从“能否运行”推进到“能否解释和系统调控”的阶段。MNIST 证明了它可以接近 classic，CIFAR 证明了在复杂任务上调参方向能带来持续提升。但严格地说，当前所有正式证据都不支持“Ising 已超过 classic”。

更准确的研究结论是：

1. Ising 更新是一种有研究价值的局部离散优化机制。
2. 它的有效性高度依赖温度尺度、更新量、目标步长和网络结构缓冲。
3. force scale 与 beta 的共同设计是当前最核心的物理/数值问题。
4. 当前瓶颈不是 solver 本身，而是局部 QUBO 目标与全局深度学习目标之间的耦合。
5. 下一阶段应从“追最高 acc”转向“解释 diagnostics、降低 train loss、验证 force scale 消融、多 seed 稳定复核”。

## 12. 附：核心图表与数据索引

MNIST：

- `outputs/consolidated/mnist_ising_core/all_results_merged.csv`
- `outputs/consolidated/mnist_ising_core/plots/batch_classic_vs_ising_summary.png`
- `outputs/consolidated/mnist_ising_core/plots/bs1024_beta_sweeps_schedule.png`
- `outputs/consolidated/mnist_ising_core/plots/bs2048_acc_loss_tradeoff.png`
- `outputs/consolidated/mnist_ising_core/plots/bs2048_nohybrid_top_curves.png`
- `outputs/consolidated/mnist_ising_core/plots/bs2048_update_prob_effect.png`
- `outputs/consolidated/mnist_ising_core/plots/bs128_architecture_curves.png`

CIFAR 与跨数据集：

- `outputs/consolidated/ising_mnist_cifar_report/plots/cifar_ising_progression.png`
- `outputs/consolidated/ising_mnist_cifar_report/plots/cifar_ising_loss_progression.png`
- `outputs/consolidated/ising_mnist_cifar_report/plots/mnist_cifar_final_gap_summary.png`

force scale / 全 compile：

- `outputs/consolidated/force_scale_compile_step1_core/all_results.csv`
- `outputs/consolidated/force_scale_compile_step1_core/plots/force_mode_final_acc.png`
- `outputs/consolidated/force_scale_compile_step1_core/plots/ising_acc_loss_tradeoff.png`
- `outputs/consolidated/force_scale_compile_step1_core/plots/seed_mean_std_errorbar.png`

最新 fan-in / H-augmented：

- `outputs/consolidated/force_scale_fanin_haug_beta_resweep/all_results.csv`
- `outputs/consolidated/force_scale_fanin_haug_beta_resweep/analysis_report.md`
- `outputs/consolidated/force_scale_fanin_haug_beta_resweep/plots/stage1_beta_final_acc.png`
- `outputs/consolidated/force_scale_fanin_haug_beta_resweep/plots/stage3_update_sweeps_final_acc.png`
- `outputs/consolidated/force_scale_fanin_haug_beta_resweep/plots/stage5_cifar_seed_final_acc.png`
- `outputs/consolidated/force_scale_fanin_haug_beta_resweep/plots/stage5_mnist_sanity_final_acc.png`
- `outputs/consolidated/force_scale_fanin_haug_beta_resweep/plots/top_ising_acc_curves.png`

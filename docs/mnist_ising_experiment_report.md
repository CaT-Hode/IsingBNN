# MNIST Ising 加速训练实验总结报告

## 1. 实验目标与口径

本项目围绕 MNIST 二值神经网络训练，比较 classic AdamW 训练与 Ising/QUBO 目标更新的训练效果。正式比较尽量采用连续 20 epoch，不拼接 resume 曲线。评估指标不只看 best test accuracy，还包括 final test accuracy、accuracy AUC、前 10 epoch train loss 下降速度、epoch_to_85/90/92、后半程回落与末 5 epoch 方差。

后续研究边界已经收紧：`ising_blend` 与 `ising_adam_binary_lr_scale` 属于 hybrid 机制，已经从训练代码中删除；Metropolis 传统模拟退火没有优于 p-bit，也已不作为后续主线。当前后续研究对象固定为 p-bit 概率退火形式的纯 Ising 更新。

## 2. 关键图表

### 2.1 不同 batch size 下 classic 与初始 Ising 的趋势

![batch_size_final_auc](D:/Study/Computer Science/Ising/TrainingAccelerate/outputs/experiments/mnist_ising_final_report/batch_size_final_auc.png)

### 2.2 batch=128 下重要 Ising 参数曲线

![bs128_parameter_curves](D:/Study/Computer Science/Ising/TrainingAccelerate/outputs/experiments/mnist_ising_final_report/bs128_parameter_curves.png)

### 2.3 batch=4096 下纯 p-bit 的 AdamW LR / Ising eta 曲线

![bs4096_lr_eta_curves](D:/Study/Computer Science/Ising/TrainingAccelerate/outputs/experiments/mnist_ising_final_report/bs4096_lr_eta_curves.png)

### 2.4 eta schedule 对比

![bs4096_eta_schedule_curves](D:/Study/Computer Science/Ising/TrainingAccelerate/outputs/experiments/mnist_ising_final_report/bs4096_eta_schedule_curves.png)

### 2.5 LR / eta / schedule 散点图

![bs4096_lr_eta_scatter](D:/Study/Computer Science/Ising/TrainingAccelerate/outputs/experiments/mnist_ising_final_report/bs4096_lr_eta_scatter.png)

### 2.6 已排除 hybrid 的边界证据

![bs4096_excluded_hybrid_boundary](D:/Study/Computer Science/Ising/TrainingAccelerate/outputs/experiments/mnist_ising_final_report/bs4096_excluded_hybrid_boundary.png)

这张图仅作为历史边界证据：hybrid 曾经把 4096 batch 的 AUC、best acc 推得更高，但它违背当前研究初衷，因此不作为后续方案。

## 3. 不同 batch size 的总体结果

| batch | classic final/best | Ising baseline final/best | delta final | Ising AUC |
| --- | --- | --- | --- | --- |
| 256 | 95.98/95.98 | 88.16/91.99 | -7.82 | 1459.89 |
| 512 | 96.07/96.07 | 89.92/91.33 | -6.15 | 1416.79 |
| 1024 | 93.60/94.27 | 84.43/90.13 | -9.17 | 1438.37 |
| 2048 | 92.85/92.85 | 77.91/86.89 | -14.94 | 1291.17 |
| 4096 | 90.50/90.50 | 80.76/83.30 | -9.74 | 920.39 |

从 batch size 维度看，classic 在 256/512 仍然非常强，final accuracy 约 96%。随着 batch 增大到 1024/2048/4096，classic 也开始下降，但纯 Ising 的下降更明显。最初的纯 Ising 配置在 4096 下 final 只有 80.76%，说明大 batch 并不会自然放大 Ising 优势，反而会放大离散更新带来的不稳定。

## 4. batch=128 的 Ising 参数影响

| experiment | params | metrics |
| --- | --- | --- |
| mnist-ising-refined-01-beta_init0p25-e20-bs128 | sw=120, bi=0.25, bf=5.0, u=0.4, eta=0.2, gamma=0.01 | final/best=92.60/92.60, AUC=1615.40, loss10=1.0640, stable=False |
| mnist-ising-broad-beta_init-0p4-e20-bs128 | sw=120, bi=0.4, bf=5.0, u=0.4, eta=0.2, gamma=0.01 | final/best=92.31/92.39, AUC=1560.25, loss10=0.9705, stable=True |
| mnist-ising-refined-beta_init0p30-e20-bs128 | sw=120, bi=0.3, bf=5.0, u=0.4, eta=0.2, gamma=0.01 | final/best=92.38/92.38, AUC=1633.36, loss10=0.9552, stable=True |
| mnist-ising-broad-gamma-0p1-e20-bs128 | sw=120, bi=0.1, bf=5.0, u=0.4, eta=0.2, gamma=0.1 | final/best=92.29/92.29, AUC=1616.52, loss10=1.0312, stable=True |
| mnist-ising-local-update_prob-0p4-e20-bs128 | sw=120, bi=0.1, bf=5.0, u=0.4, eta=0.2, gamma=0.01 | final/best=92.24/92.24, AUC=1671.86, loss10=0.9727, stable=True |
| mnist-ising-bestparams-continuous-e20-bs128 | sw=120, bi=0.1, bf=5.0, u=0.5, eta=0.2, gamma=0.01 | final/best=92.02/92.24, AUC=1615.72, loss10=0.9754, stable=True |
| mnist-ising-broad-gamma-0p001-e20-bs128 | sw=120, bi=0.1, bf=5.0, u=0.4, eta=0.2, gamma=0.001 | final/best=91.61/92.15, AUC=1612.40, loss10=0.9647, stable=True |
| mnist-ising-broad-eta-0p05-e20-bs128 | sw=120, bi=0.1, bf=5.0, u=0.4, eta=0.05, gamma=0.01 | final/best=91.87/92.06, AUC=1615.96, loss10=0.9947, stable=False |

batch=128 下，Ising 曲线整体比 4096 稳定得多。比较清晰的现象是：

- `update_prob=0.4` 比初始 `0.5` 更好，AUC 最高之一，说明 p-bit 并行更新不宜过同步。
- `beta_init=0.25-0.30` 明显优于默认 `0.1`，说明小 batch 噪声下需要稍早进入确定性退火。
- `gamma=0.05-0.10` 能改善 AUC 或稳定性，但过高会使更新过保守。
- `eta=0.05` 太弱，`eta=0.4` 偏强，`eta=0.2` 是相对稳健的中心。
- `beta_final=2.0` 退火不够硬，`beta_final=10.0` 又容易过硬，`5.0` 是目前最均衡的终温。

虽然 batch=128 的 Ising 仍未超过 classic 的 final/best acc，但它能展现相对稳定的离散优化行为，说明 Ising 子问题本身是可用的；主要瓶颈不是求解器失效，而是与梯度训练轨迹的耦合方式。

## 5. batch=4096：纯 p-bit LR / eta 研究

清理 hybrid 后，新的 4096 研究集中在 AdamW `lr`、`ising_eta`、`ising_eta_schedule` 三者关系。

| experiment | lr/eta/schedule | metrics |
| --- | --- | --- |
| mnist-ising-lreta-bs4096-lr0p004-eta0p4-etaschedlegacy_decay-g0p05-step1-sw120-bi0p1-bf5p0-u0p4-e20-bs4096 | lr=0.004, eta=0.4, sched=legacy_decay, step=1, gamma=0.05 | final/best=87.53/87.53, AUC=1085.88, loss10=1.2785, stable=False |
| mnist-ising-lreta-bs4096-lr0p003-eta0p2-etaschedlegacy_decay-g0p05-step1-sw120-bi0p1-bf5p0-u0p4-e20-bs4096 | lr=0.003, eta=0.2, sched=legacy_decay, step=1, gamma=0.05 | final/best=86.76/86.76, AUC=980.13, loss10=1.2471, stable=False |
| mnist-ising-lreta-bs4096-lr0p002-eta0p2-etaschedlr_ratio-g0p05-step8-sw120-bi0p1-bf5p0-u0p4-e20-bs4096 | lr=0.002, eta=0.2, sched=lr_ratio, step=8, gamma=0.05 | final/best=86.56/86.56, AUC=957.63, loss10=1.1787, stable=False |
| mnist-ising-lreta-bs4096-lr0p003-eta0p3-etaschedlr_ratio-g0p05-step1-sw120-bi0p1-bf5p0-u0p4-e20-bs4096 | lr=0.003, eta=0.3, sched=lr_ratio, step=1, gamma=0.05 | final/best=85.70/86.51, AUC=1191.26, loss10=1.2149, stable=False |
| mnist-ising-lreta-bs4096-lr0p002-eta0p2-etaschedlegacy_decay-g0p05-step8-sw120-bi0p1-bf5p0-u0p4-e20-bs4096 | lr=0.002, eta=0.2, sched=legacy_decay, step=8, gamma=0.05 | final/best=85.36/85.36, AUC=1111.46, loss10=1.1710, stable=False |
| mnist-ising-lreta-bs4096-lr0p002-eta0p2-etaschedconstant-g0p05-step1-sw120-bi0p1-bf5p0-u0p4-e20-bs4096 | lr=0.002, eta=0.2, sched=constant, step=1, gamma=0.05 | final/best=84.15/84.15, AUC=1121.26, loss10=1.1423, stable=False |
| mnist-ising-lreta-bs4096-lr0p004-eta0p2-etaschedlegacy_decay-g0p05-step1-sw120-bi0p1-bf5p0-u0p4-e20-bs4096 | lr=0.004, eta=0.2, sched=legacy_decay, step=1, gamma=0.05 | final/best=82.39/82.39, AUC=992.05, loss10=1.2626, stable=False |
| mnist-ising-lreta-bs4096-lr0p002-eta0p3-etaschedlegacy_decay-g0p05-step1-sw120-bi0p1-bf5p0-u0p4-e20-bs4096 | lr=0.002, eta=0.3, sched=legacy_decay, step=1, gamma=0.05 | final/best=81.92/81.92, AUC=1034.66, loss10=0.9974, stable=False |
| mnist-ising-lreta-bs4096-lradaptive-eta0p2-etaschedlegacy_decay-g0p05-step1-sw120-bi0p1-bf5p0-u0p4-e20-bs4096 | lr=adaptive, eta=0.2, sched=legacy_decay, step=1, gamma=0.05 | final/best=81.05/82.35, AUC=1043.09, loss10=1.1151, stable=False |
| mnist-ising-lreta-bs4096-lr0p002-eta0p1-etaschedlegacy_decay-g0p05-step1-sw120-bi0p1-bf5p0-u0p4-e20-bs4096 | lr=0.002, eta=0.1, sched=legacy_decay, step=1, gamma=0.05 | final/best=79.12/79.12, AUC=1070.02, loss10=1.1034, stable=False |

当前纯 p-bit 最好 final 配置：

- experiment: `mnist-ising-lreta-bs4096-lr0p004-eta0p4-etaschedlegacy_decay-g0p05-step1-sw120-bi0p1-bf5p0-u0p4-e20-bs4096`
- metrics: final/best=87.53/87.53, AUC=1085.88, loss10=1.2785, stable=False
- classic 4096: final/best=90.50/90.50, AUC=1433.89, loss10=1.4217, stable=False

重要发现：

- `lr=0.001` 明显欠训练，final 仅约 70-79%，即使 `lr_ratio` 曲线更平滑，也无法补足收敛速度。
- `lr=0.002` 是默认 adaptive LR。此时 `eta=0.2 constant` 比旧的 `legacy_decay` 好很多，final 从 57.74 提高到 84.15，说明隐藏的 `eta *= 0.92` 在 4096 下并不总是合适。
- `lr=0.003, eta=0.2, legacy_decay` 把 final 推到 86.76，是较好的纯 p-bit 中间点。
- `lr=0.004, eta=0.4, legacy_decay` 得到最高 pure final 87.53，但波动仍大，AUC 低于 classic。
- `lr_ratio` 不稳定地提高部分中期 best，但 final 往往不稳。它的问题可能是 cosine LR 后期快速变小，导致 eta 后期也过小，Ising 失去修正能力；在高 LR 下，早期 eta 又过激，容易产生大幅翻转。

因此，从目前数据看，`ising_eta` 不应简单线性绑定 AdamW LR。更合理的方向可能是“有下界的 lr_ratio”或“分段 schedule”：早期 eta 跟 LR 保持适中比例，中后期不继续衰减到过低。

## 6. Ising 参数功能与经验取向

### `ising_sweeps`

表示每次 Ising 子问题退火步数。更多 sweeps 代表更充分地优化当前 batch 的 QUBO，但也更容易过拟合当前 batch 的离散目标。实验中 `120` 是相对稳健点，`60` 往往不够，`180/240/300` 未稳定带来收益。

### `ising_beta_init`

退火初始逆温度。越大，越早进入确定性。batch=128 下 `0.25-0.30` 优于 `0.1`；过高则减少探索。4096 下 beta_init 不是主矛盾，主要矛盾是离散更新幅度与频率。

### `ising_beta_final`

退火终止逆温度。`5.0` 最均衡。`2.0` 过软，`10.0/15.0` 过硬，容易锁死当前 batch 的局部解。

### `ising_update_prob`

p-bit 部分同步更新概率。`0.4` 是目前最可靠值。过低更新不足，过高会接近同步翻转，稠密 QUBO 中容易出现振荡。

### `ising_eta`

构造目标 `Z_tilde = Z - eta * normalized_grad` 的步长。它不是 AdamW LR，但与 AdamW LR 共同决定“连续梯度目标”和“离散投影目标”的相对强度。实验中 `0.2` 是中心值；4096 下 `eta` 简单按 LR 放大到 `0.3/0.4` 不稳定，说明 eta 更像 Ising 子问题的目标强度，而不是常规学习率。

### `ising_gamma`

proximal penalty，约束新解不要离旧权重太远。`0.01` 偏自由，`0.05` 在 4096 下明显更稳。理论上它相当于离散优化中的信任域项。

### `ising_step_interval`

每多少个 batch 做一次 Ising 更新。4096 下每个 epoch batch 数很少，减少 Ising 频率有时能降低扰动，但由于每次仍是全量替换，单纯增大 interval 并不必然稳定。它不能完全替代被删除的 blend。

### `ising_eta_schedule`

- `legacy_decay`: 每 epoch 固定乘 0.92。小 batch 下可作为退火式减弱；4096 下可能后期 eta 过低或与 LR 不匹配。
- `constant`: 保持 eta 不变。4096 的 `lr=0.002, eta=0.2` 中明显优于 legacy。
- `lr_ratio`: eta 跟随 AdamW cosine LR。理论上优雅，但实验中没有稳定胜出，可能需要下界或 warmup。

## 7. 理论分析：为什么 batch 越大，Ising 越难直接胜出

Ising 子问题使用当前 batch 的输入激活构造 Gram 矩阵 `J = X^T X / M`，并通过梯度目标构造线性项 `H`。其目标是直接为二值权重寻找一个离散解。这带来两个后果：

第一，batch 越大，`J/H` 的统计估计更稳定，但每 epoch 的优化步数更少。4096 batch 下 MNIST 每 epoch 只有约 15 个 batch，一次错误的离散投影需要很多后续 step 修正，但实际没有足够 step。

第二，Ising 更新是离散跳跃，不像 AdamW 是连续小步。大 batch 已经降低了 SGD 噪声，训练轨迹更依赖平滑收敛；这时频繁全量离散替换会破坏连续轨迹，导致 raw test acc 出现大幅跳变。

第三，p-bit 退火本身不是越强越好。更高 beta、更多 sweeps、过高 update_prob 都会让当前 batch 的 QUBO 解更“坚决”，但当前 batch QUBO 的最优解不一定对应验证集泛化最优。因此，过强求解会产生“局部离散过拟合”。

第四，`eta` 与 AdamW LR 的关系不是一阶等价。AdamW LR 作用于参数空间的连续梯度步；`eta` 作用于激活目标空间的伪目标生成，再通过 QUBO 映射到离散权重。中间经过 `X^T X`、归一化梯度、proximal 项和退火求解，因此 `eta ≈ c * lr` 只能作为假设，不能直接成立。

## 8. 当前结论

在保留纯 p-bit Ising、删除 hybrid 后，4096 batch 的最好结果仍未超过 classic。当前 pure Ising 最好 final 为 87.53%，classic 为 90.50%。但实验已经明确了后续方向：

- 4096 下不宜降低 AdamW LR 到 0.001，会欠训练。
- `lr=0.003-0.004` 更能推动 final，但波动仍需控制。
- `eta` 不应简单随 LR 线性放大。
- `constant eta` 在部分配置下比旧的 0.92 decay 更好。
- `lr_ratio` 需要改造成有下界或分段策略才值得继续。
- `gamma=0.05` 比 `0.01` 更适合大 batch 的信任域控制。
- 纯 Ising 若要超过 classic，下一步应研究 `eta schedule with floor`、`late-stage eta recovery`、`gamma schedule`，以及不违背研究初衷的 Ising 内部稳定机制，而不是重新引入 hybrid。


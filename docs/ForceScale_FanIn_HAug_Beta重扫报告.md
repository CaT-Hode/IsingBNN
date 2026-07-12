# Force Scale = 1/fan_in + H-Augmented Ising Beta 重扫报告

## 协议

- 所有正式 run 要求 `compile_model=True` 且 `compile_active=True`。
- Ising 每个 batch 更新一次，无 step interval。
- `gamma` 为兼容忽略字段，不进入哈密顿量。
- `theoretical_bound` force scale 固定为 `1/fan_in`，旧倍率参数不参与新主线。
- `h` 已通过固定 `+1` 自旋并入扩展耦合矩阵 `J_aug`。

## 阶段结论

- Stage 1 beta 粗扫 top：`cifar_stage1_b1p0_10p0_cosine_s5_checkerboard_seed2026` final=53.53, best=53.53, loss=1.2947, beta=1.0->10.0, init_sched=constant。
- Stage 2 beta_init schedule final top：`cifar_stage2_b1p0_10p0_cosine_constant_s5_checkerboard_seed2026` final=61.89, best=61.89, loss=1.0866, beta=1.0->10.0, init_sched=constant。
- Stage 2 best-acc top：`cifar_stage2_b1p0_10p0_cosine_linear_epoch1p0to5p0_s5_checkerboard_seed2026` final=61.38, best=62.37, loss=1.0824, beta=1.0->10.0, init_sched=linear_epoch。
- Stage 2 lowest-loss top：`cifar_stage2_b1p0_10p0_cosine_linear_epoch1p0to5p0_s5_checkerboard_seed2026` final=61.38, best=62.37, loss=1.0824, beta=1.0->10.0, init_sched=linear_epoch。
- Stage 3 sweeps/update top：`cifar_stage3_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p5_seed2026` final=62.15, best=62.27, loss=1.0811, beta=1.0->10.0, init_sched=constant。
- Stage 4 eta final top：`cifar_stage4_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p25_seed2026` final=62.12, best=62.34, loss=1.0709, beta=1.0->10.0, init_sched=constant。
- Stage 4 best-acc top：`cifar_stage4_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p35_seed2026` final=61.94, best=62.96, loss=1.0501, beta=1.0->10.0, init_sched=constant。
- Stage 4 lowest-loss top：`cifar_stage4_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p5_seed2026` final=62.09, best=62.63, loss=1.0415, beta=1.0->10.0, init_sched=constant。
- 当前证据偏向 `beta_init=1.0, beta_final=10.0, cosine, constant`；在每 batch 更新后，`probabilistic, update_prob=0.75, sweeps=4` 比 checkerboard 略优，但优势还没有达到能抹平 classic 差距的程度。

## Stage 5 多 Seed 复核

| group | dataset | mode | n | final mean±std | best mean | loss mean | AUC mean | tail5 std | max drop |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| cifar_classic_bresnet20_bs256_lr0p01_e50 | cifar10 | classic | 3 | 80.88±0.32 | 81.21 | 0.4504 | 3598.52 | 0.370 | 2.273 |
| cifar_stage4_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p25 | cifar10 | ising | 3 | 62.67±0.60 | 62.86 | 1.0550 | 2771.62 | 0.514 | 4.417 |
| cifar_stage4_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p5 | cifar10 | ising | 3 | 62.51±0.63 | 62.90 | 1.0532 | 2784.67 | 0.586 | 2.893 |
| cifar_stage4_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p35 | cifar10 | ising | 3 | 62.07±0.91 | 62.95 | 1.0503 | 2789.68 | 0.491 | 2.567 |
| cifar_stage4_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p65 | cifar10 | ising | 3 | 61.94±0.27 | 62.79 | 1.0584 | 2765.97 | 0.864 | 2.827 |
| mnist_classic_tiny_bs128_lr0p006_e20 | mnist | classic | 1 | 99.41±0.00 | 99.42 | 0.0401 | 1977.97 | 0.052 | 0.070 |
| mnist_classic_tiny_bs2048_lr0p012_e20 | mnist | classic | 1 | 98.79±0.00 | 98.86 | 0.0722 | 1926.92 | 0.185 | 0.490 |
| mnist_ising_tiny_bs128_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p25 | mnist | ising | 1 | 98.70±0.00 | 98.70 | 0.1042 | 1957.10 | 0.036 | 0.130 |
| mnist_ising_tiny_bs128_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p35 | mnist | ising | 1 | 98.67±0.00 | 98.71 | 0.1016 | 1958.39 | 0.036 | 0.320 |
| mnist_ising_tiny_bs128_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p65 | mnist | ising | 1 | 98.60±0.00 | 98.69 | 0.1022 | 1956.64 | 0.068 | 0.090 |
| mnist_ising_tiny_bs128_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p5 | mnist | ising | 1 | 98.58±0.00 | 98.73 | 0.1062 | 1958.42 | 0.059 | 0.170 |
| mnist_ising_tiny_bs2048_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p35 | mnist | ising | 1 | 97.64±0.00 | 97.86 | 0.1830 | 1882.51 | 0.081 | 0.120 |
| mnist_ising_tiny_bs2048_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p25 | mnist | ising | 1 | 97.62±0.00 | 97.62 | 0.1889 | 1868.65 | 0.097 | 0.570 |
| mnist_ising_tiny_bs2048_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p5 | mnist | ising | 1 | 97.51±0.00 | 97.59 | 0.1860 | 1879.76 | 0.120 | 0.270 |
| mnist_ising_tiny_bs2048_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p65 | mnist | ising | 1 | 97.50±0.00 | 97.67 | 0.1827 | 1870.09 | 0.423 | 0.860 |

## 当前判断

- CIFAR-10 上 classic 50epoch 多 seed final=80.88±0.32，当前最佳 Ising final=62.67±0.60，均值 gap 仍有 18.21pp。
- 因此，新 `1/fan_in` force scale、无 gamma、`J_aug` 固定自旋映射在 CIFAR-10 上支持“高 beta 更可用”和“update volume 存在最佳区间”，但不支持“当前 Ising 已接近或超过 classic”。
- MNIST sanity 表明新映射没有破坏 MNIST：bs128 Ising 可到 98.70% 左右，但 classic 仍为 99.41%；bs2048 下 Ising 约 97.5%-97.6%，低于 classic 98.79%。
- `eta` 与 lr 线性同步后，CIFAR 上 eta=0.25 的 final mean 最好，eta=0.5 的 AUC/loss 更有吸引力，eta=0.8 单 seed 曾出现明显后期回落，说明 eta 过大仍会把 p-bit 更新推入不稳区域。

## 当前 Top 结果

| name | dataset | seed | final acc | best acc | loss | sweeps | beta | beta sched | init sched | update | eta |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|---:|
| mnist_classic_tiny_bs128_lr0p006_e20_seed2026 | mnist | 2026 | 99.41 | 99.42 | 0.0401 |  |  |  |  |  |  |
| mnist_classic_tiny_bs2048_lr0p012_e20_seed2026 | mnist | 2026 | 98.79 | 98.86 | 0.0722 |  |  |  |  |  |  |
| mnist_ising_tiny_bs128_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p25_seed2026 | mnist | 2026 | 98.70 | 98.70 | 0.1042 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.25 |
| mnist_ising_tiny_bs128_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p35_seed2026 | mnist | 2026 | 98.67 | 98.71 | 0.1016 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.35 |
| mnist_ising_tiny_bs128_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p65_seed2026 | mnist | 2026 | 98.60 | 98.69 | 0.1022 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.65 |
| mnist_ising_tiny_bs128_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p5_seed2026 | mnist | 2026 | 98.58 | 98.73 | 0.1062 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.5 |
| mnist_ising_tiny_bs2048_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p35_seed2026 | mnist | 2026 | 97.64 | 97.86 | 0.1830 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.35 |
| mnist_ising_tiny_bs2048_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p25_seed2026 | mnist | 2026 | 97.62 | 97.62 | 0.1889 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.25 |
| mnist_ising_tiny_bs2048_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p5_seed2026 | mnist | 2026 | 97.51 | 97.59 | 0.1860 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.5 |
| mnist_ising_tiny_bs2048_b1p0_10p0_cosine_constant_s4_probabilistic_eta0p65_seed2026 | mnist | 2026 | 97.50 | 97.67 | 0.1827 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.65 |
| mnist_classic_tiny_bs512_lr0p006_e1_seed2026 | mnist | 2026 | 92.42 | 92.42 | 0.7160 |  |  |  |  |  |  |
| mnist_ising_tiny_bs512_b1p0_3p0_cosine_constant_s2_checkerboard_eta0p5_seed2026 | mnist | 2026 | 81.91 | 81.91 | 1.1284 | 2 | 1.0->3.0 | cosine | constant | checkerboard | 0.5 |
| cifar_classic_bresnet20_bs256_lr0p01_e50_seed2027 | cifar10 | 2027 | 81.10 | 81.40 | 0.4491 |  |  |  |  |  |  |
| cifar_classic_bresnet20_bs256_lr0p01_e50_seed2028 | cifar10 | 2028 | 81.02 | 81.32 | 0.4495 |  |  |  |  |  |  |
| cifar_classic_bresnet20_bs256_lr0p01_e50_seed2026 | cifar10 | 2026 | 80.51 | 80.92 | 0.4525 |  |  |  |  |  |  |
| cifar_stage4_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p25_seed2027 | cifar10 | 2027 | 63.31 | 63.31 | 1.0434 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.25 |
| cifar_stage4_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p5_seed2027 | cifar10 | 2027 | 63.23 | 63.62 | 1.0503 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.5 |
| cifar_stage4_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p35_seed2028 | cifar10 | 2028 | 63.04 | 63.04 | 1.0515 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.35 |
| cifar_stage4_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p25_seed2028 | cifar10 | 2028 | 62.57 | 62.94 | 1.0507 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.25 |
| cifar_stage4_b1p0_10p0_cosine_constant_s4_probabilistic_up0p75_eta0p5_seed2028 | cifar10 | 2028 | 62.20 | 62.46 | 1.0677 | 4 | 1.0->10.0 | cosine | constant | probabilistic | 0.5 |

## 初步解读

- Stage 1 用于判断 `1/fan_in` 固定 force 下 beta 是否需要整体提高。
- Stage 2 用于判断 epoch-level `beta_init` scheduler 是否改善早期探索和后期稳定。
- Stage 3/4 用于重新校准每 batch 更新后的 sweeps/update/eta。
- 若 `J_aug` 的 step time ratio 不低于旧实现，报告应解释为 per-output h 使 batched augmented J 成本上升。
- 本轮仍缺少 force_scale=none/batch_rms 在同一无 gamma、全 compile、每 batch 更新协议下的最终多 seed 对照；因此 force scale 范式只能说“当前主线可运行且可解释性更强”，不能说已被完全证明最优。

## 图表

- `outputs\experiments\force_scale_fanin_haug_beta_resweep\plots\stage1_beta_final_acc.png`
- `outputs\experiments\force_scale_fanin_haug_beta_resweep\plots\stage3_update_sweeps_final_acc.png`
- `outputs\experiments\force_scale_fanin_haug_beta_resweep\plots\stage5_cifar_seed_final_acc.png`
- `outputs\experiments\force_scale_fanin_haug_beta_resweep\plots\stage5_mnist_sanity_final_acc.png`
- `outputs\experiments\force_scale_fanin_haug_beta_resweep\plots\top_ising_acc_curves.png`

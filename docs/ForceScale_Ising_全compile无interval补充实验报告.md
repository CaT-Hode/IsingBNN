# Force Scale Ising 全 Compile 无 Interval 补充实验报告

## 协议

- 所有正式 run 必须 `compile_model=True` 且 `compile_active=True`。
- Ising 更新固定为每个 batch 一次，代码和结果表不再包含 step interval 参数。
- 训练 dataloader 使用 `drop_last_train=True`，classic 与 Ising 同口径。
- 旧 `outputs/experiments/force_scale_ablation_core/` 已标记为 legacy，不纳入本报告主结论。

## 当前结果

| name | dataset | mode | seed | final acc | best acc | loss | force | sweeps | beta | update | eta | gamma | compile |
|---|---|---|---:|---:|---:|---:|---|---:|---|---|---:|---:|---|
| cifar_stage4_eta0p5_g0p03_checkerboard_s5_theoretical_bound_seed2027 | cifar10 | ising | 2027 | 63.12 | 63.35 | 1.0459 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.5 | 0.03 | True |
| cifar_stage4_eta0p5_g0p003_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 63.04 | 63.04 | 1.0568 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.5 | 0.003 | True |
| cifar_stage4_eta0p25_g0p003_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 62.93 | 62.93 | 1.0480 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.25 | 0.003 | True |
| cifar_stage4_eta0p5_g0p03_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 62.82 | 63.44 | 1.0326 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.5 | 0.03 | True |
| cifar_stage4_eta0p5_g0p03_checkerboard_s5_theoretical_bound_seed2028 | cifar10 | ising | 2028 | 62.76 | 62.76 | 1.0538 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.5 | 0.03 | True |
| cifar_stage4_eta0p25_g0p03_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 62.75 | 62.75 | 1.0671 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.25 | 0.03 | True |
| cifar_stage4_eta0p5_g0p003_checkerboard_s5_theoretical_bound_seed2027 | cifar10 | ising | 2027 | 62.74 | 63.44 | 1.0307 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.5 | 0.003 | True |
| cifar_stage4_eta0p5_g0p003_checkerboard_s5_theoretical_bound_seed2028 | cifar10 | ising | 2028 | 62.66 | 62.79 | 1.0489 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.5 | 0.003 | True |
| cifar_stage4_eta0p25_g0p01_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 62.54 | 62.71 | 1.0467 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.25 | 0.01 | True |
| cifar_stage4_eta0p4_g0p003_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 62.37 | 62.44 | 1.0608 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.4 | 0.003 | True |
| cifar_stage4_eta0p32_g0p003_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 62.20 | 62.49 | 1.0601 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.32 | 0.003 | True |
| cifar_stage2_theoretical_bound_b0p05_1p0_s5_checkerboard_seed2026 | cifar10 | ising | 2026 | 62.20 | 62.20 | 1.0826 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.4 | 0.01 | True |
| cifar_stage4_eta0p5_g0p01_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 62.06 | 62.09 | 1.0623 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.5 | 0.01 | True |
| cifar_stage2_theoretical_bound_b0p05_1p0_s3_even_odd_seed2026 | cifar10 | ising | 2026 | 61.66 | 61.66 | 1.0949 | theoretical_bound | 3 | 0.05->1.0 | even_odd | 0.4 | 0.01 | True |
| cifar_stage4_eta0p32_g0p01_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 61.59 | 62.55 | 1.0521 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.32 | 0.01 | True |
| cifar_stage3_tb1_c3_b1_10_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 61.41 | 61.58 | 1.0885 | theoretical_bound | 5 | 1.0->10.0 | checkerboard | 0.4 | 0.01 | True |
| cifar_stage4_eta0p32_g0p03_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 61.24 | 61.61 | 1.0921 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.32 | 0.03 | True |
| cifar_stage3_soft_tb1_c3_b0p5_5_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 61.18 | 61.29 | 1.1026 | theoretical_bound | 5 | 0.5->5.0 | checkerboard | 0.4 | 0.01 | True |
| cifar_stage4_eta0p4_g0p03_checkerboard_s5_theoretical_bound_seed2026 | cifar10 | ising | 2026 | 60.96 | 60.96 | 1.0802 | theoretical_bound | 5 | 0.05->1.0 | checkerboard | 0.4 | 0.03 | True |
| cifar_stage2_theoretical_bound_b0p05_1p0_s5_even_odd_seed2026 | cifar10 | ising | 2026 | 60.95 | 60.95 | 1.0968 | theoretical_bound | 5 | 0.05->1.0 | even_odd | 0.4 | 0.01 | True |

## Stage 1/2 初步结论

- MNIST 当前最佳：`mnist_ising_stage5_structure_theoretical_bound_mnist_tiny_cnn_bs128_seed2026` final=98.71%, best=98.71%, loss=0.1099, AUC=1955.83, tail5=0.050。
- MNIST force 对照：none=`mnist_ising_stage1_none_mnist_tiny_cnn_bs2048_seed2026` final=97.68%, best=97.68%, loss=0.1907, AUC=1875.49, tail5=0.104；theoretical=`mnist_ising_stage5_structure_theoretical_bound_mnist_tiny_cnn_bs128_seed2026` final=98.71%, best=98.71%, loss=0.1099, AUC=1955.83, tail5=0.050；batch_rms=`mnist_ising_stage1_batch_rms_mnist_tiny_cnn_bs2048_seed2026` final=97.61%, best=97.77%, loss=0.1892, AUC=1854.08, tail5=0.079。
- CIFAR 当前最佳：`cifar_stage4_eta0p5_g0p03_checkerboard_s5_theoretical_bound_seed2027` final=63.12%, best=63.35%, loss=1.0459, AUC=2781.33, tail5=0.462。
- CIFAR force 对照：none=`cifar_stage1_none_b0p0001_0p01_s1_seed2026` final=53.35%, best=53.35%, loss=1.3060, AUC=461.01, tail5=2.136；theoretical=`cifar_stage4_eta0p5_g0p03_checkerboard_s5_theoretical_bound_seed2027` final=63.12%, best=63.35%, loss=1.0459, AUC=2781.33, tail5=0.462；batch_rms=`cifar_stage2sel_batch_rms_b1p0_10p0_s5_even_odd_seed2026` final=60.83%, best=61.50%, loss=1.0829, AUC=1876.12, tail5=0.617。
- CIFAR 在 Stage 2 后以 `theoretical_bound` 更优：final acc、AUC 和稳定性整体领先；`batch_rms` 可作为负向/边界对照继续保留，但当前不应替代 theoretical 主线。
- Stage 3 等效温度验证当前最佳：`cifar_stage3_tb1_c3_b1_10_checkerboard_s5_theoretical_bound_seed2026` final=61.41%, best=61.58%, loss=1.0885, AUC=1899.95, tail5=0.765。结果没有超过软 beta 基线，说明全 batch 更新下 `beta_final * target_bound / coeff` 不宜过硬，当前最有效区间仍靠近 `0.05->1.0`。
- Stage 4 eta/gamma 当前最佳：`cifar_stage4_eta0p25_g0p003_checkerboard_s5_theoretical_bound_seed2026` final=62.93%, best=62.93%, loss=1.0480, AUC=2793.51, tail5=0.811。若为空，下一步应以 `theoretical_bound, beta=0.05->1.0, sweeps=5, checkerboard` 为基准扫 eta/gamma。
- MNIST 上 force scale 尚未形成明显优势：`none` final 更高，`batch_rms` loss/best 更好，`theoretical_bound` 更可解释但当前 acc/loss 不占优；因此旧报告中“theoretical bound 必然更优”的表述应收紧。

## 判读规则

- 若 `theoretical_bound` 不能在 acc/loss/stability 上优于 `none`，force scale 主线结论必须削弱。
- 若 `batch_rms` 明显更优，则说明理论固定 bound 仍缺少分布适配，需要进入混合尺度研究。
- CIFAR 旧结果中的 `sweeps=10` 与当前全 batch 更新不可直接比较；当前协议需重新解释 sweeps。

## 图表

- `outputs\experiments\force_scale_compile_step1_core\plots\force_mode_final_acc.png`
- `outputs\experiments\force_scale_compile_step1_core\plots\ising_acc_loss_tradeoff.png`
- `outputs\experiments\force_scale_compile_step1_core\plots\seed_mean_std_errorbar.png`

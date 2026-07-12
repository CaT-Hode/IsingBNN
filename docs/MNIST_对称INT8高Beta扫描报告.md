# MNIST 对称 INT8 高 Beta 扫描报告

## 实验口径

- 数据集与模型：MNIST / `mnist_tiny_cnn`。
- 训练：`batch_size=128`, `lr=0.006`, `epochs=20`, `seed=2026`, `compile_model=True`, `drop_last_train=True`。
- Ising 固定参数：`sweeps=4`, `update_mode=probabilistic`, `update_prob=0.3`, `eta=0.4`, `eta_schedule=lr_ratio`。
- 量化固定为融合 `J/h` 的全局对称 INT8：`int_sym_augmented/8bit/both`。
- 高 beta 正式网格：`beta_init=0.1`, `beta_init_schedule=cosine_epoch`, `beta_init_end in [0.1,0.3,1,3,5,10]`, `beta_final in [10,20,50,100]`。

## 结果摘要

- 正式高 beta run 数：24。
- reference run 数：1，reference `0.1->5.0 constant` 只用于曲线参照，不参与主排名。
- Top final acc：`beta_init_end=0.3`, `beta_final=10.0`, final `98.78%`, best `98.78%`, loss `0.1124`。
- 高 beta_final(50/100) 平均 final acc：98.528；低 beta_final(10/20) 平均 final acc：98.564。
- 高 beta_init_end(5/10) 平均 final acc：98.490；低 beta_init_end(0.1/0.3/1) 平均 final acc：98.575。

## Top 排名

| rank | beta_init_end | beta_final | final acc | best acc | AUC | final loss | tail5 std | max drop | epoch_to_98.5 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.3 | 10 | 98.78 | 98.78 | 1959.08 | 0.1124 | 0.027 | 0.090 | 12 |
| 2 | 0.1 | 10 | 98.73 | 98.76 | 1953.79 | 0.1058 | 0.084 | 0.130 | 13 |
| 3 | 10 | 100 | 98.67 | 98.67 | 1957.56 | 0.1284 | 0.070 | 0.080 | 12 |
| 4 | 3 | 50 | 98.66 | 98.70 | 1955.78 | 0.1132 | 0.043 | 0.130 | 14 |
| 5 | 1 | 20 | 98.66 | 98.70 | 1951.71 | 0.1111 | 0.101 | 0.070 | 17 |
| 6 | 1 | 50 | 98.65 | 98.66 | 1954.87 | 0.1031 | 0.017 | 0.070 | 14 |
| 7 | 3 | 20 | 98.65 | 98.65 | 1957.21 | 0.1136 | 0.070 | 0.330 | 10 |
| 8 | 0.1 | 20 | 98.62 | 98.76 | 1955.26 | 0.1072 | 0.077 | 0.190 | 14 |
| 9 | 0.3 | 50 | 98.60 | 98.73 | 1954.86 | 0.1085 | 0.064 | 0.100 | 14 |
| 10 | 1 | 10 | 98.58 | 98.67 | 1957.62 | 0.1208 | 0.141 | 0.380 | 10 |
| 11 | 0.1 | 100 | 98.58 | 98.58 | 1953.51 | 0.1094 | 0.043 | 0.240 | 13 |
| 12 | 3 | 100 | 98.55 | 98.65 | 1955.23 | 0.1181 | 0.080 | 0.330 | 17 |

## 初步分析

- 若 `beta_final=50/100` 的平均 acc 或 tail 稳定性弱于 `10/20`，说明过高 sweep 内 beta 已经开始让 p-bit 更新过硬，探索不足。
- 若 `beta_init_end=5/10` 的 AUC 或早期阈值 epoch 变差，说明 epoch-level `cosine_epoch` 升温过强，早期 basin 锁定风险上升。
- 若高 beta 只提高 best acc 但 final acc / loss / tail stability 不同步改善，应优先视为偶发峰值而非有效主线。

## 输出文件

- `outputs\experiments\mnist_int8_sym_high_beta_sweep\all_results.csv`
- `outputs\experiments\mnist_int8_sym_high_beta_sweep\priority_results.csv`
- `outputs\consolidated\mnist_int8_sym_high_beta_sweep\plots`
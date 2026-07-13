# Ising Accuracy A2：Formal50 配对验证报告

## 技术结论

A2 完成了预定的数学修正与硬件约束验证，但结果应分成“已解决”“部分改善”和“仍未解决”三部分理解。

- **目标尺度修正已按设计生效。** 所有正式实验均使用 RMS-domain floor、per-channel target-step RMS cap、residual-scaled Hamming、stage-wise alternating 和 parallel probabilistic pSA。12/12 个 formal50 案例完成，失败数为 0；观测到的最大 target-step RMS 不超过 `0.25000002`。
- **`eta=0.1, gamma=0.1` 通过了 20-epoch 三 seed 的部署侧 INT8 选择 gate。** 相比 `gamma=0`，`gamma=0.1` 将 CIFAR-10 INT8 平均最大单 epoch late-drop 降低 1.973 pp、平均 worst-tail5 提高 1.627 pp；平均最终准确率只降低 0.233 pp，AUC 反而提高 0.814%。
- **Formal50 仅确认了有限的稳定性收益，没有确认 CIFAR-10 精度突破。** A2 INT8 的 CIFAR-10 最终准确率为 `62.04 ± 0.17%`，比旧 `ising_modernized` 高 0.21 pp，但 AUC 低 66.06，最佳准确率低 0.34 pp。相对 classic 的最终准确率仍低 19.13 pp。
- **完整 `J_aug` INT8 对最终准确率的平均损失很小，但对 CIFAR-10 训练轨迹有可见影响。** INT8 相对匹配的 unquantized complete-`J_aug` reference，在 MNIST 上最终准确率降低 0.073 pp，在 CIFAR-10 上降低 0.040 pp；但 CIFAR-10 AUC 平均降低 86.46，worst-tail5 降低 0.717 pp。
- **当前首要瓶颈已从 target 尺度转移到 pSA proposal 与能量选择的失配。** CIFAR-10 INT8 的 proposal spin-flip rate 约为 52.0%，但 accepted Hamming distance 仅约 0.144%；unquantized reference 的 accepted Hamming 记录为 0。大量并行 proposal 没有转化为被采用的权重变化，这是下一阶段比继续增加 Hamming 强度更值得优化的问题。

因此，A2 最合理的论文表述是：**修复了目标归一化的数学定义，建立了 whole-`J_aug` INT8 与 unquantized complete-`J_aug` 的严格配对基线，并证明 residual Hamming 可改善短期风险指标；但尚未证明 CIFAR-10 的整体优化质量或最终精度显著提高。**

## 实验范围与比较口径

| 阶段 | Dataset | Epochs | Seeds | 候选/模式 | 完成情况 |
|---|---|---:|---|---|---:|
| Eta calibration | CIFAR-10 | 20 | 2026–2028 | `eta={0.05,0.1,0.25}` × none/INT8 | 18/18 |
| Gamma calibration | CIFAR-10 | 20 | 2026–2028 | `gamma={0,0.02,0.05,0.1}` × none/INT8 | 24/24 |
| Formal confirmation | MNIST、CIFAR-10 | 50 | 2026–2028 | selected A2 × none/INT8 | 12/12 |

所有 A2 案例共同满足以下边界：

1. 始终构造完整 fixed-spin `J_aug`。
2. `int_sym_augmented` 对整个 `J_aug` 进行一次 8-bit 对称量化。
3. `none` 使用相同的完整 `J_aug`，仅关闭量化，作为软件参考。
4. 保留 stage-wise alternating 和 probabilistic parallel pSA。
5. 不使用 Metropolis 或串行 accept/reject 更新。
6. `target_rms_floor=1e-8`，`target_step_rms_max=0.25`。

本文中的 late-drop 定义为：训练后半段相邻 epoch 中最大的准确率下降。旧 formal50 CSV 使用的是后半段极差；为保证可比性，本报告从旧 history 重新计算了 A2 定义下的 late-drop。

## Eta 与 Gamma 选择

### `eta=0.1` 在部署侧 INT8 cohort 中占优

| Eta | INT8 mean AUC | INT8 final accuracy | Mean late-drop | Worst-seed final |
|---:|---:|---:|---:|---:|
| 0.05 | 989.93 | 56.49% | 2.52 pp | 54.64% |
| **0.10** | **1013.26** | **58.13%** | **1.01 pp** | **56.68%** |
| 0.25 | 981.82 | 56.63% | 8.97 pp | 55.93% |

选择只使用 deployable INT8 cohort；none rows 仅用于估计量化损失，不参与选择不可部署的 winner。

### `gamma=0.1` 通过稳定性与 non-regression gate

| Gamma | INT8 final | INT8 AUC | Mean late-drop | Mean worst-tail5 | Gate |
|---:|---:|---:|---:|---:|---|
| 0 | 57.31% | 979.98 | 4.09 pp | 53.96% | Control |
| 0.02 | 56.99% | 988.42 | **1.60 pp** | 54.81% | Pass |
| 0.05 | 57.82% | 975.03 | 4.85 pp | **55.80%** | Fail: late-drop |
| **0.10** | **57.07%** | **987.96** | 2.12 pp | 55.59% | **Selected** |

`gamma=0.02` 和 `gamma=0.1` 均满足 gate。确定性排序优先最终准确率、AUC、late-drop、tail risk，再按 gamma 从小到大，因此选择 `gamma=0.1`。

这个结论只证明 20-epoch calibration window 内的风险改善。它不是 residual Hamming 在所有训练长度和数据集上的普遍最优证明。

## Formal50 主结果

以下均为三个 seeds 的 mean ± sample standard deviation。

| Dataset | `J_aug` mode | Final accuracy | Best accuracy | Accuracy AUC | Late-drop | Worst-tail5 |
|---|---|---:|---:|---:|---:|---:|
| MNIST | none | 98.497 ± 0.100% | 98.557 ± 0.090% | 4842.37 ± 17.80 | 0.393 ± 0.278 pp | 98.320 ± 0.147% |
| MNIST | whole-`J_aug` INT8 | 98.423 ± 0.081% | 98.530 ± 0.017% | 4838.31 ± 18.14 | 0.423 ± 0.306 pp | 98.377 ± 0.055% |
| CIFAR-10 | none | 62.083 ± 0.973% | 62.867 ± 0.202% | 2793.31 ± 14.75 | 2.893 ± 1.892 pp | 61.407 ± 0.835% |
| CIFAR-10 | whole-`J_aug` INT8 | 62.043 ± 0.170% | 62.250 ± 0.326% | 2706.85 ± 23.78 | 3.440 ± 1.804 pp | 60.690 ± 0.950% |

MNIST 的 none/INT8 结果基本重合。CIFAR-10 的最终均值也接近，但 INT8 的 AUC、best accuracy 和 tail5 更差，说明只看最终 epoch 会低估量化对训练过程的影响。

## Whole-`J_aug` INT8 相对 unquantized reference

下表为逐 seed 配对后 `INT8 - none` 的平均差值。

| Dataset | Final | Best | AUC | Late-drop | Worst-tail5 | Epoch time | Ising time |
|---|---:|---:|---:|---:|---:|---:|---:|
| MNIST | -0.073 pp | -0.027 pp | -4.06 | +0.030 pp | +0.057 pp | -0.697 s | -0.032 s |
| CIFAR-10 | -0.040 pp | -0.617 pp | -86.46 | +0.547 pp | -0.717 pp | +1.007 s | +1.077 s |

三 seed 的 CIFAR-10 final delta 分别为 `+0.98、-0.44、-0.66 pp`。平均量化损失接近零，但 seed 间方向不一致，因此不能声称 INT8 提高了准确率。更可靠的结论是：**whole-`J_aug` INT8 保住了最终均值，但降低了 CIFAR-10 的优化路径质量。**

## A2 INT8 相对旧 `ising_modernized`

旧对照来自不可修改的 `outputs/modernized_ising_comparison/formal50/all_results.csv`，按 dataset/seed 与 A2 INT8 配对。其 SHA-256 在 Task 8 前后均为：

`3965938B887220C964F1871B837E85E3F67794AF72DD27AC2E1D9A52C34EAE97`

| Dataset | Metric | Old modernized | A2 INT8 | Paired delta |
|---|---|---:|---:|---:|
| MNIST | Final accuracy | 98.543% | 98.423% | -0.120 pp |
| MNIST | Accuracy AUC | 4832.62 | 4838.31 | +5.69 |
| MNIST | Late-drop | 0.317 pp | 0.423 pp | +0.107 pp |
| MNIST | Mean epoch time | 18.630 s | 14.366 s | -4.264 s |
| MNIST | Mean Ising time | 1.296 s | 1.201 s | -0.095 s |
| CIFAR-10 | Final accuracy | 61.833% | 62.043% | +0.210 pp |
| CIFAR-10 | Accuracy AUC | 2772.91 | 2706.85 | -66.06 |
| CIFAR-10 | Late-drop | 4.093 pp | 3.440 pp | -0.653 pp |
| CIFAR-10 | Mean epoch time | 31.441 s | 31.325 s | -0.116 s |
| CIFAR-10 | Mean Ising time | 9.221 s | 12.241 s | +3.020 s |

A2 在 CIFAR-10 上给出小幅 final 与 late-drop 改善，但 AUC 下降，说明训练早中期质量没有改善。MNIST AUC 略升但 final 略降。结合三 seed 样本量，这些结果支持“稳定性方向有信号”，不支持“整体精度显著提升”。

相对 classic，A2 INT8 的最终准确率差距仍为：

- MNIST：`-0.977 pp`
- CIFAR-10：`-19.133 pp`

CIFAR-10 的主要研究问题仍然是 Ising update 的优化有效性，而不是 INT8 最终精度损失。

## 数学与求解器诊断

| Dataset | Mode | Raw target RMS | Floor-hit rate | Mean target-step RMS | Max target-step RMS | Accepted Hamming | Spin-flip rate | Quant. relative MSE | Quant. zero rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST | none | 2.52e-7 | 0.27% | 0.05615 | 0.25000002 | 0 | 48.76% | 0 | 0.58% |
| MNIST | INT8 | 2.51e-7 | 0.92% | 0.05569 | 0.25000002 | 0.0039% | 48.71% | 0.00429 | 9.46% |
| CIFAR-10 | none | 3.54e-7 | 8.77% | 0.04665 | 0.25000001 | 0 | 53.86% | 0 | 0.44% |
| CIFAR-10 | INT8 | 3.44e-7 | 9.16% | 0.04635 | 0.25000000 | 0.1437% | 52.00% | 0.00864 | 30.92% |

### Target RMS 修正是数值有效的，但不是充分条件

RMS floor 不再以 variance-domain 常数混入平方根，target-step cap 也严格限制在 0.25。CIFAR-10 约 9% 的 channel/step 命中 floor，表明小梯度 channel 并不少见；但 cap 后均值约 0.046，未出现大面积饱和。

这些数据证明实现符合新的数学定义，却不能单独证明收敛更优，因为 formal50 同时改变了 target normalization、residual gamma 和相关诊断路径。

### Residual Hamming 有稳定性信号，但 accepted update 过少

INT8 的 accepted Hamming 明显小于 proposal spin-flip rate。尤其在 CIFAR-10 中，proposal 平均翻转约 52% spins，而最终被采用的 Hamming 仅约 0.144%。unquantized reference 的 accepted Hamming 聚合为 0。

这意味着当前 pSA 每次仍以高并行方式生成 proposal，但 proposal 半径可能过大，导致 best-state 选择经常保留初始权重。继续提高 gamma 很可能进一步冻结更新，而不是提高精度。

这个诊断不要求引入 Metropolis。更合适的方向是在保留并行 mask 的前提下，控制 proposal 的统计半径和 local-field 尺度。

## Runtime 与 memory 的可解释范围

软件 formal50 显示：

- MNIST INT8 平均 epoch time 为 14.37 s，Ising time 为 1.20 s。
- CIFAR-10 INT8 平均 epoch time 为 31.32 s，Ising time 为 12.24 s。
- CIFAR-10 INT8 比 none 多约 1.01 s/epoch，增加部分几乎全部来自 Ising step。

这些是当前 PyTorch fake-quant/dequant 软件路径的时间，不是 VCMA-MTJ p-bit PE 阵列的真实训练速度。

history 中存在 `peak_memory_allocated_mb`，但正式案例在同一 Python/CUDA 进程中顺序运行。CIFAR-10 的 allocated/reserved memory 随案例顺序明显累积，并在最后一个 INT8 案例发生 allocator 状态变化，因此 memory 数据不满足独立配对测量条件。本报告不据此声称 A2 或 INT8 节省 GPU memory。

若要获得可信 memory 对比，应将每个 formal case 放入独立子进程，在进程启动后 reset peak stats，并同时记录：

1. peak allocated；
2. peak reserved；
3. complete `J_aug` logical bytes；
4. packed INT8 hardware residency projection；
5. solver temporary-buffer bytes。

## 对硬件速度仿真的建议

当前软件 wall time 无法直接外推 p-bit PE 阵列。建议新增事件级硬件 timing model，输入每层真实 `J_aug` 尺寸和本次实验记录的 update 次数，输出每 epoch latency 与能耗区间。

最低可用模型应包含：

- PE 数量与每个 PE 的并行 p-bit 数；
- 每 sweep 的 local-field accumulation cycles；
- SRAM/NoC 对 `J_aug` 与 spin state 的带宽；
- DAC/VCMA pulse、relaxation、sense 和 latch latency；
- beta schedule 的 sweep 数；
- stage-wise active layer 的实际 update count；
- host-to-array、array-to-host 与 batch pipeline overlap；
- whole-`J_aug` INT8 存储和加载，不使用软件 fake-quant 时间。

应分别报告理想 compute-bound、SRAM-bound 和保守 measured-device 三种情景，而不是给出一个无误差条的“硬件加速倍数”。

## 下一阶段精度优化优先级

### 1. 优先收缩 proposal 半径，而不是继续提高 gamma

在保持 parallel probabilistic pSA 的前提下，扫描：

- `update_prob={0.10,0.25,0.50,0.75}`；
- stage-dependent update probability；
- beta-final 与 sweep 数的联合网格；
- persistent p-bit state，而不是每 batch 从高半径 proposal 重新开始。

选择指标应新增 accepted Hamming operating window。建议先以 `0.5%–5%` 的 normalized accepted Hamming 作为探索区间，而不是把 proposal spin-flip rate 当作实际权重更新率。

### 2. 将 proposal 质量与模型精度解耦诊断

每层同时记录：

- initial、final、best energy；
- proposal Hamming；
- accepted Hamming；
- target residual alignment；
- 更新前后 mini-batch loss delta；
- 接受更新后的下一 batch loss delta。

这可以判断问题来自 pSA 没找到更低能量、QUBO target 与真实网络 loss 不一致，还是量化改变了能量排序。

### 3. CIFAR-10 需要独立的训练质量增强

在不改变硬件 `J_aug` contract 的前提下，优先测试：

- 更长的 A2 eta schedule 或前期较大、后期较小的 eta；
- stage-specific eta/update probability；
- 保留现有整体量化的 quantization-aware scale calibration；
- CIFAR-10 augmentation、label smoothing 和学习率 schedule 的配对消融；
- 在相同 seeds 下增加到至少 5 seeds，避免三 seed 中单个反向结果主导均值。

不得将软件 none reference 包装为硬件结果，也不应因短期 final accuracy 上升而忽略 AUC 和 tail risk。

## 局限性与进一步问题

1. 所有均值只有三个 seeds；本报告是描述性配对分析，不提供显著性或因果结论。
2. Eta/Gamma 在 CIFAR-10 20-epoch 窗口选择，再用于 MNIST/CIFAR-10 formal50，存在 selection-window 与 dataset-transfer 风险。
3. 新旧 runner 对 late-drop 的原始定义不同；本报告已从 history 重算，但旧 CSV 数值不能直接引用为同一指标。
4. memory 受同进程 CUDA allocator 状态污染，必须独立进程复测。
5. 当前 whole-`J_aug` INT8 是 fake quantize-dequantize 路径；它验证数值鲁棒性和硬件数据格式，不代表真实整数 kernel 或 VCMA-MTJ 阵列速度。
6. unquantized reference 的 accepted Hamming 为 0 值需要进一步区分“真实无 accepted update”和“诊断聚合语义”；在澄清前，不应将该值解释为硬件行为。

进一步需要回答的问题是：降低并行 proposal 半径后，accepted Hamming 是否进入非零 operating window，并同时提高 CIFAR-10 AUC、best accuracy 和 final accuracy；如果不能，则误差更可能来自 QUBO surrogate 与网络 loss 的不一致，而不是量化或 Hamming 系数。

## 数据与复现位置

- A2 Eta：`outputs/ising_accuracy_a2/eta20/`
- A2 Gamma：`outputs/ising_accuracy_a2/gamma20/`
- A2 Formal50：`outputs/ising_accuracy_a2/formal50/`
- 匹配 INT8-vs-none：`outputs/ising_accuracy_a2/formal50/paired_deltas.csv`
- 不可修改旧基线：`outputs/modernized_ising_comparison/formal50/`
- 实验 runner：`tools/ising_accuracy_a2_experiments.py`
- 数学与硬件约束设计：`docs/superpowers/specs/2026-07-13-ising-accuracy-a2-design.md`
- 实施计划：`docs/superpowers/plans/2026-07-13-ising-accuracy-a2.md`

# Legacy Pre-Modernization Sweep Scripts

本目录归档了 Modernization（完整固定自旋增广矩阵 `J_aug` 单次量化契约）之前编写的 10 个历史扫描脚本：

- `cifar10_sweeps_to100_retest.py`
- `force_scale_ablation_sweep.py`
- `force_scale_fanin_haug_beta_sweep.py`
- `memory_sweep.py`
- `mnist_int8_mac_distribution_sweep.py`
- `mnist_int8_sym_high_beta_sweep.py`
- `mnist_jh_precision_quant_sweep.py`
- `mnist_memory_sweep.py`
- `mnist_update_prob_reliability_sweep.py`
- `mnist_update_prob_sweep.py`

## 归档原因

1. 这些脚本在构造 `TrainConfig(**payload)` 时仍传递已移除的历史字段（`ising_target_domain`、`ising_coupling_quant_target`），或依赖旧协议中的 `J_only` / `H_only` / 独立 `J/H` 量化接口，因此**不能直接用于当前主线训练重跑**。
2. 它们对应的历史实验产物已冻结保存在 `outputs/experiments/` 与 `outputs/consolidated/` 中，仍可供 `tools/iedm_algorithm_figures.py` 等只读图表脚本读取分析，不应修改既有历史结果文件。

## 现役替代入口

新实验请统一使用主线 CLI 与现役编排器：

- 单次标准训练：`main.py train --config configs/train_mnist_ising.toml` 或 `configs/train_cifar_shallow_wide_ising.toml`
- Modernization 对照：`tools/modernized_ising_comparison.py`
- A2 配对校准与验证：`tools/ising_accuracy_a2_experiments.py`
- CIFAR Shallow-Wide Phase 0–3 研究：`tools/cifar_shallow_wide_experiments.py`

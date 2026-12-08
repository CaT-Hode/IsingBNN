# IsingBNN (TrainingAccelerate)

[![Python](https://img.shields.io/badge/Python-3.13%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B_CUDA12.4-red)](https://pytorch.org/)
[![uv](https://img.shields.io/badge/managed_by-uv-purple)](https://github.com/astral-sh/uv)

面向硬件对齐 p-bit 退火阵列的二值神经网络（BNN）混合训练框架。连续参数（INT8 Stem、FP32 Head、Shortcut、BN、RSign、RPReLU、BNext Info-RCP 及二值层可学习缩放 `scale`）由 `AdamW` 更新；二值层 `±1` 权重采用直接二值更新，经每通道 EMA-RMS 局部目标、曲率对齐残差与 4-bit 持久 BOP 累加器、多固定自旋列（$m$-pin）完整增广矩阵 `J_aug` 单标度对称 INT8 量化，以及零复制因子化 cuBLAS GEMM pSA 求解器直接更新。

> 运行过程中生成的 history、checkpoint、图像和日志统一落到 `outputs/`，属于运行时产物，不纳入长期代码版本控制。

## 项目结构

```text
IsingBNN/
├── configs/                 # 经正式实验与消融验证的标准化 TOML 配方
│   ├── train_cifar_bnext_ising_v3.toml          # CIFAR-10 BNext v3 旗舰全阶段 QCF 16-pin INT8（50ep 84.87%）
│   ├── train_cifar_bnext_ising_v3_fast.toml     # CIFAR-10 BNext v3-fast 分阶段 QCF 16-pin INT8（50ep 83.22%）
│   ├── train_cifar_bnext_ising_v2.toml          # CIFAR-10 BNext v2 16-pin INT8（50ep 82.29%）
│   ├── train_cifar_shallow_wide_ising_v2.toml   # CIFAR-10 Shallow-Wide v2 16-pin INT8
│   ├── train_mnist_ising.toml                   # MNIST 标准部署配方
│   ├── train_cifar_shallow_wide_ising.toml      # Phase 3 历史基线（4-bit acc）
│   ├── train_cifar_shallow_wide_ising_stable.toml
│   └── train_cifar_bresnet20_ising.toml
├── docs/                    # 理论推导、正式实验报告、论文草稿（docs/manuscript/）与项目交接
├── models/                  # BNN 层与网络（MNISTTinyCNN / BResNet20 / CIFARShallowWideBNN / CIFARShallowWideBNext）
├── solver/                  # 零复制因子化 J_aug 量化、cuBLAS GEMM pSA、诊断记录器与局部 Ising 优化器
├── tools/                   # 实验编排器与全套论文/诊断绘图脚本（旧协议脚本归档于 tools/legacy/）
│   ├── plotting.py                      # 通用训练历史对比曲线（main.py plot）
│   ├── plot_phase_b_results.py          # Phase B 消融总览与长程收敛动力学绘图
│   ├── plot_real_jaug_heatmap.py        # 真实 J_aug 矩阵热力图与 INT8 量化可视化
│   ├── iedm_algorithm_figures.py        # IEDM 主图与算法/硬件全套图表生成
│   ├── iedm_editable_panels.py          # 模块化可编辑子图绘制面板
│   ├── iedm_recent_evidence_figures.py  # Shallow-Wide vs Legacy 证据链图表
│   ├── build_iedm_editable_notebook.py  # 生成可交互调参的 IEDM_Figures_Editable.ipynb
│   ├── ising_phase_b_ablation.py        # Phase B 消融与 50-epoch 收敛基线编排器
│   ├── ising_phase_c_math_ablation.py   # Phase C INT8 数学优化与 50-epoch v3 验证编排器
│   └── ...                              # 历史正式实验编排器与显存分析工具
├── tests/                   # 全量单元测试与回归套件（299 tests）
├── data_pipeline.py         # 数据集与确定性 DataLoader 构建
├── training.py              # 训练、评估、checkpoint 与可选 torch.compile 主循环
├── training_state.py        # schema-v2 事务性精确续训、完整 RNG 状态与轨迹指纹
├── training_diagnostics.py  # 隔离 Ising 更新前后损失差诊断（不污染 BN/RNG/eval cache）
├── main.py                  # 统一 CLI、TOML 配置加载与模型/优化器工厂
└── pyproject.toml
```

## 推荐训练配方（最有效主线）

所有推荐配方均满足统一硬件契约：直接 `±1` 二值更新、完整 `J_aug` 单标度对称 INT8 量化（`int_sym_augmented`, 8-bit）、每通道 EMA-RMS 局部目标、残差缩放 Hamming 信任域、`stage_wise=true` 分阶段轮换及并行概率 pSA 求解器（无 Metropolis）。

| 配置文件 | 数据集 / 模型 | 协议版本 | 参考表现 | 适用场景 |
|---|---|---|---|---|
| [`configs/train_cifar_bnext_ising_v3.toml`](configs/train_cifar_bnext_ising_v3.toml) | CIFAR-10 / `cifar_shallow_wide_bnext` | Phase C v3（全阶段 + QCF 平衡拆分 16-pin INT8 + 逐坐标曲率） | **50ep 达 84.87% / best 85.02%**（vs Classic 85.56%，gap **0.69 pp**，late-drop 0.61 pp） | **CIFAR-10 最高精度整矩阵 INT8 旗舰配方** |
| [`configs/train_cifar_bnext_ising_v3_fast.toml`](configs/train_cifar_bnext_ising_v3_fast.toml) | CIFAR-10 / `cifar_shallow_wide_bnext` | Phase C v3-fast（`stage_wise=true` + QCF 平衡拆分 16-pin INT8） | **50ep 达 83.22%**（vs Classic 85.56%，gap **2.34 pp**，late-drop 0.79 pp，15.7s/ep） | **CIFAR-10 速度/精度平衡主力配方** |
| [`configs/train_cifar_bnext_ising_v2.toml`](configs/train_cifar_bnext_ising_v2.toml) | CIFAR-10 / `cifar_shallow_wide_bnext` | Phase B v2（曲率对齐 BOP + 16-pin INT8 + `ema_force_rms`） | **50ep 达 82.29%**（15ep 76.65%，16.8s/ep） | Phase B 基线对照 |
| [`configs/train_cifar_shallow_wide_ising_v2.toml`](configs/train_cifar_shallow_wide_ising_v2.toml) | CIFAR-10 / `cifar_shallow_wide` | Phase B v2（曲率对齐 BOP + 16-pin INT8 + `ema_force_rms`） | **15ep 达 68.50%**（超同 15ep 旧 Phase 3 +10.80 pp，late-drop 0.18 pp，11.4s/ep） | 原浅宽架构同口径 v2 升级 |
| [`configs/train_mnist_ising.toml`](configs/train_mnist_ising.toml) | MNIST / `mnist_tiny_cnn` | Modernization / A2（4 sweeps, 1-pin INT8） | **50ep 98.42–98.54%**（Classic 99.40%，3-seed） | MNIST 标准部署配方 |
| [`configs/train_cifar_shallow_wide_ising.toml`](configs/train_cifar_shallow_wide_ising.toml) | CIFAR-10 / `cifar_shallow_wide` | Phase 3 基线（4 sweeps, 1-pin INT8, 4-bit acc） | **50ep 63.33%** INT8 / 65.24% unquantized（3-seed） | Phase 3 历史报告复现 |
| [`configs/train_cifar_shallow_wide_ising_stable.toml`](configs/train_cifar_shallow_wide_ising_stable.toml) | CIFAR-10 / `cifar_shallow_wide` | Phase 3 无累加器对照 | **50ep 62.44%**（AUC 2739.6，late-drop 3.86 pp，3-seed） | Phase 3 稳健历史对照 |
| [`configs/train_cifar_bresnet20_ising.toml`](configs/train_cifar_bresnet20_ising.toml) | CIFAR-10 / `bresnet20` | A2 formal50 基线 | **50ep 62.04%** INT8 / 62.08% unquantized（3-seed） | A2 BResNet20 历史对照 |

> **实证口径边界**：当前 INT8 量化路径为 PyTorch 浮点域 fake quantize-dequantize，用于验证数值格式与精度鲁棒性；软件实测 CUDA 峰值显存与端到端耗时并不等同于真实整数内核或 VCMA-MTJ 阵列芯片加速。

## 使用方式

### 推荐入口

```bash
uv run python main.py --help
# 安装/同步项目后也可使用 console script:
uv run trainingaccelerate --help
```

### 使用推荐配置文件训练

命令行显式传入的参数会覆盖 TOML 配置文件中的对应字段（例如缩短 `--epochs` 做烟测或固定 `--seed`）：

```bash
# CIFAR-10 BNext v3 旗舰配方（全阶段 + QCF 平衡拆分 16-pin INT8，50ep 达 84.87%）
uv run python main.py train --config configs/train_cifar_bnext_ising_v3.toml --seed 2026

# CIFAR-10 BNext v3-fast 快速配方（分阶段 + QCF 平衡拆分 16-pin INT8，50ep 达 83.22%，15.7s/ep）
uv run python main.py train --config configs/train_cifar_bnext_ising_v3_fast.toml --seed 2026

# CIFAR-10 Shallow-Wide v2 整矩阵 16-pin INT8 配方
uv run python main.py train --config configs/train_cifar_shallow_wide_ising_v2.toml --seed 2026

# MNIST 标准部署配方
uv run python main.py train --config configs/train_mnist_ising.toml --seed 2026
```

### 按实验目录训练与默认输出

默认产物路径：
- history: `outputs/history/<dataset>_<mode>.json`
- primary checkpoint（完整 schema-v2 续训轨迹）: `outputs/checkpoints/<dataset>_<mode>.pt`
- latest checkpoint（与 primary 同步）: `outputs/checkpoints/<dataset>_<mode>_latest.pt`
- best checkpoint（仅供 `test` 评估的权重快照，**禁止用于 `--resume_from` 续训**）: `outputs/checkpoints/<dataset>_<mode>_best.pt`

传入 `--experiment_name <name>` 时，全部产物统一归集到 `outputs/runs/<name>/`。

### 精确续训（Schema-v2 Exact Resume）

`training_state.py` 完整保存模型、最佳权重、AdamW、LR scheduler、Ising EMA-RMS 与 4-bit 累加器、EMA 模型、Python/NumPy/Torch/CUDA/DataLoader RNG 状态及 `trajectory_fingerprint`，支持中断后逐位复现续训（`--epochs` 语义为总目标 epoch 数）：

```bash
uv run python main.py train \
  --config configs/train_cifar_bnext_ising_v2.toml \
  --epochs 50 \
  --seed 2026 \
  --resume_from outputs/checkpoints/cifar10_ising_latest.pt
```

### 评估、全套绘图脚本与现役实验编排器

```bash
# 评估 checkpoint
uv run python main.py test --checkpoint_path outputs/checkpoints/cifar10_ising_best.pt

# 1) 通用训练曲线对比
uv run python main.py plot \
  --files outputs/history/ising_50.json outputs/history/classic_50.json \
  --labels "Ising-INT8" "Classical-STE" \
  --output outputs/plots/comparison_plot.png

# 2) Phase B 消融总览与长程收敛动力学绘图
uv run python -m tools.plot_phase_b_results ablation \
  --results_dir outputs/ising_phase_b_ablation \
  --out_dir outputs/plots/phase_b_ablation

uv run python -m tools.plot_phase_b_results convergence \
  --run "BNext Classic=outputs/runs/classic/history.json" \
  --run "BNext INT8 v2=outputs/runs/ising_v2/history.json" \
  --out_dir outputs/plots/convergence

# 3) 论文全套图表与热力图脚本
uv run python -m tools.plot_real_jaug_heatmap --help
uv run python -m tools.iedm_algorithm_figures --help
uv run python -m tools.iedm_recent_evidence_figures
uv run python -m tools.build_iedm_editable_notebook

# 4) 轻量调参与正式实验编排器
uv run python main.py tune --output outputs/tuning/tuning_results.json
uv run python -m tools.ising_phase_c_math_ablation --help
uv run python -m tools.ising_phase_b_ablation --help
uv run python -m tools.modernized_ising_comparison --help
uv run python -m tools.ising_accuracy_a2_experiments --help
uv run python -m tools.cifar_shallow_wide_experiments --help
```

### 默认学习率规则

如果不通过配置文件或 `--lr` 显式指定学习率，项目使用统一自适应规则（classic 与 ising 完全一致）：
- 基准：`mnist=0.001`，`cifar10=0.005`
- 按 `batch_size` 平方根缩放：`sqrt(batch_size / 128)`，裁剪在 `[0.5, 2.0]`

### 可选 `torch.compile`

默认关闭，可通过 `--compile_model` 开启（默认 `compile_dynamic=True`）：

```bash
uv run python main.py train --config configs/train_mnist_ising.toml --compile_model
```

## 测试

安装开发依赖后运行全量回归套件：

```bash
uv sync --dev
uv run pytest -q
```

测试覆盖求解器、CLI 与全部推荐 TOML 配方、模型工厂、直接二值/A2/4-bit 累加器数学边界、schema-v2 事务性精确续训、隔离损失诊断，以及 A2 / Shallow-Wide 实验编排器。

## 更多文档

建议先看 [`docs/README.md`](docs/README.md)，按顺序阅读正式实验报告、项目交接文档与数学推导笔记。

# TrainingAccelerate

[![Python](https://img.shields.io/badge/Python-3.13%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B_CUDA12.4-red)](https://pytorch.org/)
[![uv](https://img.shields.io/badge/managed_by-uv-purple)](https://github.com/astral-sh/uv)

基于 Dynamic Target-QUBO 与伊辛机求解的二值神经网络训练框架。项目采用根目录化程序布局，训练、测试、绘图和调参通过统一 CLI 管理；运行过程中生成的 history、checkpoint、图像和日志统一落到 `outputs/`，这些内容属于运行时产物，不作为长期文档保留。

## 项目结构

```text
TrainingAccelerate/  # project root
├── configs/
├── docs/
├── outputs/
├── tests/
├── models/
├── solver/
├── tools/
├── data/
├── data_pipeline.py
├── training.py
├── main.py
├── pyproject.toml
└── README.md
```

### 代码目录

- `main.py`: 统一命令行入口、TOML 配置加载、模型/损失/优化器工厂与默认学习率规则
- `training.py`: 训练、测试、resume、checkpoint 管理与可选 `torch.compile`
- `data_pipeline.py`: 数据集与 DataLoader 构建
- `models/`: 模型定义
- `solver/`: 伊辛求解器与 QUBO 优化器
- `tools/`: 绘图与调参工具

### 配置目录

- `configs/train_mnist_ising.toml`: 训练配置示例

### 文档目录

- `docs/research/`: 方法论、研究叙事、整体思想
- `docs/notes/`: 数学推导、实现笔记、设计细节
- `docs/README.md`: 文档阅读入口与写作约定

### 输出目录

- `outputs/`: 运行时产物根目录
- `outputs/runs/<experiment_name>/`: 按实验组织的独立 history / checkpoint 输出
- `outputs/history/`, `outputs/plots/`, `outputs/tuning/`: 通用工具输出

这些目录默认不应作为长期仓库内容保留；如需复现实验，应通过命令重新生成。

## 使用方式

### 推荐入口

```bash
uv run python main.py --help
# 安装/同步项目后也可使用 console script:
uv run trainingaccelerate --help
```

### 默认学习率规则

如果没有显式传入 `--lr`，项目会使用统一的自适应规则：

- classic 与 ising 完全一致
- 数据集基准：`mnist=0.001`，`cifar10=0.005`
- 按 `batch_size` 做平方根缩放：`sqrt(batch_size / 128)`
- 缩放范围限制在 `[0.5, 2.0]`

这意味着 `ising` 和 `classic` 在默认学习率上没有任何特殊分支。

### 训练

默认会自动保存：
- history: `outputs/history/<dataset>_<mode>.json`
- primary checkpoint: `outputs/checkpoints/<dataset>_<mode>.pt`
- latest checkpoint: `outputs/checkpoints/<dataset>_<mode>_latest.pt`
- best checkpoint: `outputs/checkpoints/<dataset>_<mode>_best.pt`

```bash
uv run python main.py train --mode ising --dataset mnist --epochs 5
uv run python main.py train --mode classic --dataset mnist --epochs 5
```

### 按实验目录训练

```bash
uv run python main.py train \
  --experiment_name mnist-ising-baseline \
  --mode ising \
  --dataset mnist \
  --epochs 5
```

这会把产物统一放到：
- `outputs/runs/mnist-ising-baseline/history.json`
- `outputs/runs/mnist-ising-baseline/checkpoint.pt`
- `outputs/runs/mnist-ising-baseline/checkpoint_latest.pt`
- `outputs/runs/mnist-ising-baseline/checkpoint_best.pt`

### Resume 训练

```bash
uv run python main.py train \
  --mode ising \
  --dataset mnist \
  --epochs 3 \
  --resume_from outputs/checkpoints/mnist_ising_latest.pt
```

### 使用配置文件训练

```bash
uv run python main.py train --config configs/train_mnist_ising.toml
```

命令行显式传入的参数会覆盖配置文件中的值。

### 测试

```bash
uv run python main.py test --checkpoint_path outputs/checkpoints/mnist_ising_best.pt
```

### 绘图

```bash
uv run python main.py plot \
  --files outputs/history/ising_20.json outputs/history/classic_20.json \
  --labels "Ising-Hybrid" "Classical-STE" \
  --output outputs/plots/comparison_plot.png
```

### 调参

```bash
uv run python main.py tune --output outputs/tuning/tuning_results.json
```

### 可选 torch.compile

默认关闭，classic 模式可以显式启用；Ising 模式会在 hooks 不兼容时自动回退 eager：

```bash
uv run python main.py train --mode classic --dataset mnist --epochs 5 --compile_model
```

启用 compile 时，项目会默认使用动态 batch shape，并调整 Dynamo 的参数 shape guard/cache 设置，以避免 MNIST 最后一个小 batch、BinaryConv2d 多通道实例复用、Ising hook 记录导致的 cache-limit 重编译 warning。若需要关闭动态 shape，可显式传入：

```bash
uv run python main.py train --mode classic --dataset mnist --epochs 5 --compile_model --compile_dynamic false
```

## 测试

安装开发依赖后运行：

```bash
uv sync --dev
uv run pytest -q
```

测试覆盖：
- Ising 求解器基础行为
- CLI 帮助命令 smoke test
- 训练/测试命令的最小闭环 smoke test
- 配置文件训练 smoke test
- 默认输出路径与 checkpoint 命名约定
- experiment 输出目录约定
- resume 训练会扩展历史记录
- 默认学习率规则

## 更多文档

建议先看 [`docs/README.md`](docs/README.md)，再按顺序阅读研究文档和数学笔记。

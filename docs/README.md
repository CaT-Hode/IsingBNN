# 文档总览

`docs/` 保留长期有价值的材料：正式多种子实验报告、项目交接总览、方法论说明、数学推导笔记与设计规格文档。

## 推荐阅读顺序

1. [`docs/Phase_AB_Acceleration_and_BNext_Ising_Report.md`](Phase_AB_Acceleration_and_BNext_Ising_Report.md)
   最新 Phase A 零复制因子化加速与 Phase B 曲率对齐 BOP、16-pin 整矩阵 INT8、真 BNext 架构消融及长程收敛报告。
2. [`docs/项目会话总结与交接.md`](项目会话总结与交接.md)
   汇总全项目演进脉络、现役代码边界、实证数据口径与后续工作优先级，适合快速全面上手。
3. 三份历史 3-seed 50-epoch 正式实验报告（按代码演进顺序）：
   - [`docs/Ising_Training_Modernization_50Epoch_Report.md`](Ising_Training_Modernization_50Epoch_Report.md)：完整 `J_aug` 单次量化、每通道 EMA-RMS 与 `stage_wise` 分阶段轮换验证。
   - [`docs/Ising_Accuracy_A2_Report.md`](Ising_Accuracy_A2_Report.md)：RMS-domain floor、目标步长上限裁剪、残差缩放 Hamming 信任域与 INT8/unquantized 严格配对基线。
   - [`docs/CIFAR_Shallow_Wide_Ising_Report.md`](CIFAR_Shallow_Wide_Ising_Report.md)：`CIFARShallowWideBNN` 浅宽架构、持久 4-bit 累加器与 Phase 0–3 正式评估。
4. 理论与数学基础：
   - [`docs/research/基于伊辛机加速神经网络训练的混合量子新范式.md`](research/基于伊辛机加速神经网络训练的混合量子新范式.md)
   - [`docs/notes/ising_mapping_math.md`](notes/ising_mapping_math.md)

## 目录说明

- `docs/manuscript/`：论文正文草稿与 IEDM 图注修订文档（`IEDM_Fig6_Fig7_revised_captions.md`、`section_ii_ising_training_intro.md`、`draft_blue_replacements_fig2_3_fig4_fig5.md`）。
- `docs/superpowers/specs/` 与 `docs/superpowers/plans/`：Modernization、A2 与 Shallow-Wide 阶段的设计规格与实施计划。
- `docs/research/`：研究动机与总体方法论叙事。
- `docs/notes/`：局部回归映射、固定自旋增广与近端项数学推导。
- 其余历史阶段报告（如量化扫描、高 beta 扫描、更新概率扫描等）保留用于追溯历史实验口径；对应旧协议脚本已归档在 [`tools/legacy/`](../tools/legacy/README.md)。

## 编写约定

- 长期保留的说明文档放在 `docs/`，不要把临时运行日志或一次性分析截图提交到这里。
- 运行结果、曲线、checkpoint、调参输出统一视为运行时产物，放在 `outputs/`，并通过 `.gitignore` 忽略。
- 论文稿件与图表数据引用必须严格区分旧 split-J/H 协议与现役完整 `J_aug` 协议，以及离线显存 proxy 与 PyTorch 实测峰值显存口径。

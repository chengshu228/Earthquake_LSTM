# 地震目录的时序建模与历史回溯检验

从一条条地震记录中提取时空特征，用 LSTM 对比不同区域划分和时间窗口下的模型表现。**建议从南加州的完整处理流程开始**，再对照日本和川滇地区的脚本。

[南加州实验](California_V2/) · [目录格式](readme_catalog.md) · [论文与回溯结果](https://chengshu228.github.io/papers/california/) · [English guide](#english-guide) · [Study and results](https://chengshu228.github.io/en/papers/california/)

*Earthquake catalogue processing and retrospective evaluation of sequence models. These research experiments are intended for historical analysis only.*

## 读懂南加州实验

| 研究步骤 | 对应文件 | 需要核对的内容 |
| --- | --- | --- |
| 整理事件 | [合并目录](California_V2/merge_catalog.py) · [筛选事件](California_V2/filter_catalog_California.py) | 区域边界、时间范围和最低震级 |
| 构造特征 | [单区块](California_V2/generate_seismic_factor1.py) · [六区块](California_V2/generate_seismic_factor6.py) | 两种空间划分下的 17 项候选地震因子 |
| 训练与比较 | [模型](California_V2/ANN.py) · [分折](California_V2/lstm-fold.py) · [按序切分](California_V2/lstm-split.py) · [加权](California_V2/lstm-split-weight.py) | 样本窗口、训练边界和事件权重 |
| 查看过程 | [特征图](California_V2/plot-seismic_factor.py) · [损失曲线](California_V2/plot-loss.py) | 特征变化和收敛过程 |

历史版本见 [California](California/)。其他区域可从 [日本目录处理](Japan/catalog.py) 和 [川滇实验](chuandian/predict_new.py) 进入。

## 从代码到论文

论文选用 **11 项时空特征**，与脚本生成的候选因子数有区别。南加州研究以截至 2002 年 3 月的记录训练，在随后至 2021 年 9 月的历史回溯中，模型 2 对 6 级及以上地震的 R 评分为 **0.62**。该结果只适用于文中指定的历史区间和评价规则，不能据此判断实时预报能力或作出防灾决策。

复现前按[目录说明](California_V2/README.md)准备 SCEDC 历史数据，检查 [config.py](California_V2/config.py) 中的数据位置、时间范围和参数。仓库没有附带完整原始目录。

Wang, Y., Zhang, H., Shi, Y., & **Cheng, S.** (2025). Medium-term prediction of earthquakes in Southern California using LSTM neural network. Journal of University of Chinese Academy of Sciences, 42(2), 199–208. [DOI 10.7523/j.ucas.2023.068](https://doi.org/10.7523/j.ucas.2023.068) · [中文研究介绍](https://chengshu228.github.io/papers/california/)

相关研究 · [川滇地区](https://chengshu228.github.io/papers/sichuan/) · [汶川地震](https://chengshu228.github.io/papers/wenchuan/)

## English guide

Start in [California_V2](California_V2/). Before training, obtain the historical SCEDC catalogue described in the [data notes](California_V2/README.md) and update paths and dates in [config.py](California_V2/config.py). The full event catalogue is external.

1. Merge and filter the events. Compare the [one-region](California_V2/generate_seismic_factor1.py) and [six-region](California_V2/generate_seismic_factor6.py) feature generators.
2. Record the region, magnitude cut-off, time window and feature subset. The scripts compute 17 candidate factors. The paper used 11.
3. Inspect the [chronological split](California_V2/lstm-split.py) before comparing it with the [weighted variant](California_V2/lstm-split-weight.py). Check that training events precede the evaluation period.

The paper reports an R score of 0.62 for model 2 on magnitude 6+ events in the historical evaluation ending in September 2021. This retrospective result does not establish operational forecasting performance.

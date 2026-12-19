# CFLR 与 CFRST 的 10% 标记实验

复用 [CFKD](../cfkd/README.md) 的原始 CodeBERT、512 token、A/B 两折、共享分类头和标记代码蒸馏所得 Before SSL。42 复用 A8、原始折外分数和冻结 CLS，另外两个种子复用 CFKD 的 A/B 权重和标记 CLS，只补算缺少的 U 表征。逐项核对样本编号、折成员、更新预算、验证选模和冻结头权重。冻结初始教师的 U 概率只用于置信度筛选和相邻配对。TA 以原头在 B 上、TB 以原头在 A 上分别确定五个近等频区域，同分不拆分，原边界用于 U。

所有第二阶段共享验证选定的单模型、固定的共享分类头（关闭其 Dropout）和全编码器更新。每步按相同顺序抽 8 P、8 N，按标记先验加权计算 PN。ReVeal、Devign、DiverseVul 各更新 461、551、7328 步。AdamW 学习率 2e-5，权重衰减 0.01，10% 线性预热后线性衰减，梯度裁剪 1，BF16。每 25% 保存，验证 PR-AUC 最大者入选，同分取早，验证 MCC 确定测试阈值。每个检查点只用单学生推理。

## 训练和比较口径

- CFLR 用正负 logit 差 s，损失为 sigmoid(s_low − s_high)。区域折外正例率 π ≤ 0.5 时估计 (R_PU − π/2)/(1−π)，否则估计 (R_UN − (1−π)/2)/π。两式依赖组内类条件分布一致及同类对期望为 1/2。两分支各占一半，U 均匀遍历使各组按 U 质量加权。每个参照类的抽样和除以其期望入批数 8 × 组内该类数 / 全部标记该类数。无参照的组贡献零，保留原分母。没有给 U 指定类别。
- Global PU-Rank 使用全局先验和全部批内 P×U。Local PU-Rank 固定使用 PU 方向。Local PN-Rank 按两折的 U 区域占比加权组内 P×N，校正两类参照抽样，不编码 U。若 Local PU 与 CFLR 的配置、逐步抽样、校正系数和常数项均一致，直接引用同一检查点，reused_from 标记来源，耗时和显存沿用该次运行。三组及 CFLR 均为 PN + 0.5 倍排序风险。
- CFRST 在每折每组中对单位 CLS 分类别求均值，再归一化为中心。相对分数为与正负中心的余弦差。按两折组号交集，在各交集内按原教师概率稳定排序，取所有相邻对，排除教师同分、缺中心和任一相对分数同分。两个相对分数方向一致才训练。目标为 PN + 0.5 × mean softplus(s_low − s_high)。Shuffled 在交集内联合打乱两路相对分数与函数的对应关系，保留原候选顺序。打乱后关系数较多时随机截到原数量，较少时保留全部。两组均循环随机抽取每步 16 对，匹配更新数和 U 曝光。
- PN Continuation 仅计算 PN。Standard PNU 固定为 0.5 PN + 0.5 nnNU。Standard SSL 用冻结教师置信度 ≥ 0.70 的硬伪标签，PN 加 0.5 倍伪标签 BCE。两组均每步 32 U。PU 和 PNU 按同一置换遍历 U，尾批从开头补齐。置信度组和相对排序组重复抽取有效样本，实际不同函数数和计算量有差异。两组纯标记对照每步只编码 16 条。Stage 1 Only 不做续训。
- [逐种子成绩和曝光](metrics.csv) · [均值和样本标准差](aggregate.csv) · [区域统计](groups.csv) · [候选和有效关系](pairs.csv) · [逐种子增量](paired.csv) · [配对汇总](contrasts.csv)。seconds 包含训练、验证、保存与重载验证。peak_mib 为 PyTorch 峰值分配量，历史未记录的留空。共享准备耗时与显存按数据集和种子只计一次。
- 同一数据集全部续训和选模完成后才进行隐藏标签诊断。对 CFLR 和 PU 对照，统计实际抽到的非零权重比较，另按校正系数加权。CFRST 在实际训练的去重关系上判断方向，纠正率以教师排错的异类对为分母，新增错误率以教师排对的异类对为分母。候选覆盖率为排除同分、缺中心后的对数除以组内相邻对总数，一致率以候选为分母，冲突率以保留关系为分母。

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_crossfit_rank reveal devign --arms cflr
CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_crossfit_rank reveal devign --arms cfrst
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_crossfit_rank reveal --arms pn pnu ssl global_pu local_pn local_pu cfrst_shuffled
CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_crossfit_rank devign --arms pn pnu ssl global_pu local_pn local_pu cfrst_shuffled
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_crossfit_rank diversevul --arms cflr cfrst
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_crossfit_rank diversevul --arms pn pnu ssl global_pu local_pn local_pu cfrst_shuffled
python -m scripts.summarize_crossfit_rank --partial
```

## ReVeal 和 Devign 的三种子判断

- 两个数据集上，Stage 1 Only 的平均测试 PR-AUC 都高于 CFLR 和 CFRST。ReVeal 的所有区域都选择 P>U，CFLR 与 Local PU-Rank 相同。和 Global PU-Rank 相比，实际比较中异类比例从 90.34% 降到 88.97%。Devign 的异类比例从 54.29% 增至 57.91%，CFLR 的平均 PR-AUC 高于固定方向，但 PR-AUC 和 MCC 都低于同起点 Standard SSL。
- ReVeal 的 CFRST 相对打乱组，平均 PR-AUC 和 MCC 均下降。Devign 的 PR-AUC 提高 0.0040，MCC 下降 0.0159。两个数据集上的异类对排序准确率分别为 52.96% 和 50.80%，打乱组分别为 50.35% 和 50.01%。这组差异不足以支持稳定的纠错能力。
- ReVeal 的初始教师在筛选前相邻分数块的异类对中平均只排对 20.82%。按同分块内均匀取端点计算，期望正确数与期望异类数之比平均为 50.51%。原始行序影响了选中哪些相邻对。实际训练对上较高的纠正率不能直接解释为相对分数具备可靠的纠错能力。Devign 的两种统计都接近 50%。下方按种子列出原始分母。

<!-- rank tables -->

已有 63/90 组测试成绩，含 9 个第一阶段模型。仅汇总已完成的种子，单种子不计算标准差。

| 数据集 | 方法 | 种子数 | MCC | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| reveal | Stage 1 Only | 3 | 0.2869 ± 0.0124 | 0.3638 ± 0.0121 | 0.2912 ± 0.0632 | 0.5333 ± 0.1307 | 0.7649 ± 0.0094 | 0.2995 ± 0.0053 |
| reveal | PN Continuation | 3 | 0.2616 ± 0.0147 | 0.3358 ± 0.0040 | 0.3269 ± 0.0831 | 0.3965 ± 0.1501 | 0.7049 ± 0.0398 | 0.2739 ± 0.0148 |
| reveal | Standard PNU | 3 | 0.2821 ± 0.0193 | 0.3638 ± 0.0187 | 0.3268 ± 0.0119 | 0.4132 ± 0.0504 | 0.7385 ± 0.0116 | 0.2717 ± 0.0175 |
| reveal | Standard SSL | 3 | 0.2600 ± 0.0195 | 0.3341 ± 0.0385 | 0.3253 ± 0.0563 | 0.3819 ± 0.1373 | 0.7236 ± 0.0257 | 0.2752 ± 0.0207 |
| reveal | Global PU-Rank | 3 | 0.2589 ± 0.0341 | 0.3316 ± 0.0483 | 0.3189 ± 0.0698 | 0.4035 ± 0.1700 | 0.7184 ± 0.0334 | 0.2621 ± 0.0238 |
| reveal | Local PN-Rank | 3 | 0.2628 ± 0.0281 | 0.3236 ± 0.0361 | 0.3363 ± 0.1135 | 0.4264 ± 0.2622 | 0.7065 ± 0.0387 | 0.2650 ± 0.0188 |
| reveal | Local PU-Rank | 3 | 0.2444 ± 0.0498 | 0.3143 ± 0.0707 | 0.3229 ± 0.0572 | 0.3528 ± 0.1632 | 0.7132 ± 0.0334 | 0.2663 ± 0.0399 |
| reveal | CFLR | 3 | 0.2444 ± 0.0498 | 0.3143 ± 0.0707 | 0.3229 ± 0.0572 | 0.3528 ± 0.1632 | 0.7132 ± 0.0334 | 0.2663 ± 0.0399 |
| reveal | CFRST | 3 | 0.2699 ± 0.0213 | 0.3522 ± 0.0211 | 0.2936 ± 0.0579 | 0.4750 ± 0.1162 | 0.7538 ± 0.0153 | 0.2918 ± 0.0063 |
| reveal | CFRST-Shuffled | 3 | 0.2727 ± 0.0172 | 0.3484 ± 0.0076 | 0.2938 ± 0.0886 | 0.5049 ± 0.1615 | 0.7488 ± 0.0228 | 0.2962 ± 0.0031 |
| devign | Stage 1 Only | 3 | 0.2199 ± 0.0497 | 0.1697 ± 0.0646 | 0.9765 ± 0.0067 | 0.0938 ± 0.0381 | 0.5796 ± 0.0059 | 0.5869 ± 0.0090 |
| devign | PN Continuation | 3 | 0.2361 ± 0.0204 | 0.1953 ± 0.0074 | 0.9610 ± 0.0470 | 0.1087 ± 0.0040 | 0.5641 ± 0.0007 | 0.5785 ± 0.0040 |
| devign | Standard PNU | 3 | 0.2460 ± 0.0226 | 0.2092 ± 0.0092 | 0.9612 ± 0.0482 | 0.1174 ± 0.0051 | 0.5588 ± 0.0075 | 0.5800 ± 0.0042 |
| devign | Standard SSL | 3 | 0.2522 ± 0.0105 | 0.2154 ± 0.0075 | 0.9667 ± 0.0184 | 0.1212 ± 0.0046 | 0.5691 ± 0.0013 | 0.5846 ± 0.0055 |
| devign | Global PU-Rank | 3 | 0.2284 ± 0.0126 | 0.2017 ± 0.0097 | 0.9246 ± 0.0228 | 0.1132 ± 0.0060 | 0.5646 ± 0.0066 | 0.5767 ± 0.0039 |
| devign | Local PN-Rank | 3 | 0.2231 ± 0.0159 | 0.2224 ± 0.0014 | 0.8736 ± 0.0434 | 0.1275 ± 0.0019 | 0.5597 ± 0.0063 | 0.5747 ± 0.0010 |
| devign | Local PU-Rank | 3 | 0.2024 ± 0.0438 | 0.2129 ± 0.0259 | 0.8486 ± 0.1406 | 0.1230 ± 0.0212 | 0.5650 ± 0.0025 | 0.5766 ± 0.0090 |
| devign | CFLR | 3 | 0.2379 ± 0.0126 | 0.2050 ± 0.0117 | 0.9457 ± 0.0138 | 0.1150 ± 0.0072 | 0.5687 ± 0.0029 | 0.5822 ± 0.0029 |
| devign | CFRST | 3 | 0.2290 ± 0.0258 | 0.1931 ± 0.0341 | 0.9445 ± 0.0071 | 0.1078 ± 0.0210 | 0.5714 ± 0.0205 | 0.5855 ± 0.0198 |
| devign | CFRST-Shuffled | 3 | 0.2449 ± 0.0220 | 0.1999 ± 0.0229 | 0.9779 ± 0.0195 | 0.1114 ± 0.0140 | 0.5671 ± 0.0058 | 0.5815 ± 0.0025 |
| diversevul | Stage 1 Only | 3 | 0.1864 ± 0.0090 | 0.2261 ± 0.0122 | 0.1544 ± 0.0251 | 0.4559 ± 0.1007 | 0.7410 ± 0.0085 | 0.1639 ± 0.0040 |

### 同种子配对差值

差值为新方法减对照。括号中是严格胜出的种子数。

| 数据集 | 方法 | 对照 | ΔMCC | ΔPR-AUC |
|---|---|---|---:|---:|
| reveal | CFLR | Stage 1 Only | -0.0425 (1/3) | -0.0332 (0/3) |
| reveal | CFLR | PN Continuation | -0.0172 (1/3) | -0.0076 (1/3) |
| reveal | CFLR | Standard PNU | -0.0377 (1/3) | -0.0055 (2/3) |
| reveal | CFLR | Standard SSL | -0.0155 (1/3) | -0.0089 (1/3) |
| reveal | CFLR | Global PU-Rank | -0.0144 (1/3) | +0.0042 (2/3) |
| reveal | CFLR | Local PN-Rank | -0.0184 (1/3) | +0.0013 (1/3) |
| reveal | CFLR | Local PU-Rank | +0.0000 (0/3) | +0.0000 (0/3) |
| reveal | CFLR | CFRST | -0.0254 (1/3) | -0.0255 (1/3) |
| reveal | CFLR | CFRST-Shuffled | -0.0282 (1/3) | -0.0299 (1/3) |
| reveal | CFRST | Stage 1 Only | -0.0171 (0/3) | -0.0078 (0/3) |
| reveal | CFRST | PN Continuation | +0.0083 (1/3) | +0.0179 (3/3) |
| reveal | CFRST | Standard PNU | -0.0123 (1/3) | +0.0200 (3/3) |
| reveal | CFRST | Standard SSL | +0.0099 (2/3) | +0.0166 (2/3) |
| reveal | CFRST | Global PU-Rank | +0.0110 (2/3) | +0.0296 (3/3) |
| reveal | CFRST | Local PN-Rank | +0.0071 (2/3) | +0.0268 (3/3) |
| reveal | CFRST | Local PU-Rank | +0.0254 (2/3) | +0.0255 (2/3) |
| reveal | CFRST | CFLR | +0.0254 (2/3) | +0.0255 (2/3) |
| reveal | CFRST | CFRST-Shuffled | -0.0028 (1/3) | -0.0045 (1/3) |
| devign | CFLR | Stage 1 Only | +0.0180 (1/3) | -0.0047 (1/3) |
| devign | CFLR | PN Continuation | +0.0018 (1/3) | +0.0037 (3/3) |
| devign | CFLR | Standard PNU | -0.0081 (1/3) | +0.0022 (2/3) |
| devign | CFLR | Standard SSL | -0.0143 (0/3) | -0.0024 (0/3) |
| devign | CFLR | Global PU-Rank | +0.0095 (3/3) | +0.0055 (3/3) |
| devign | CFLR | Local PN-Rank | +0.0148 (3/3) | +0.0075 (3/3) |
| devign | CFLR | Local PU-Rank | +0.0355 (3/3) | +0.0056 (2/3) |
| devign | CFLR | CFRST | +0.0089 (2/3) | -0.0034 (2/3) |
| devign | CFLR | CFRST-Shuffled | -0.0070 (1/3) | +0.0006 (2/3) |
| devign | CFRST | Stage 1 Only | +0.0091 (1/3) | -0.0013 (1/3) |
| devign | CFRST | PN Continuation | -0.0071 (1/3) | +0.0071 (1/3) |
| devign | CFRST | Standard PNU | -0.0170 (0/3) | +0.0056 (1/3) |
| devign | CFRST | Standard SSL | -0.0232 (0/3) | +0.0010 (1/3) |
| devign | CFRST | Global PU-Rank | +0.0006 (2/3) | +0.0088 (1/3) |
| devign | CFRST | Local PN-Rank | +0.0059 (2/3) | +0.0109 (2/3) |
| devign | CFRST | Local PU-Rank | +0.0266 (1/3) | +0.0090 (1/3) |
| devign | CFRST | CFLR | -0.0089 (1/3) | +0.0034 (1/3) |
| devign | CFRST | CFRST-Shuffled | -0.0159 (0/3) | +0.0040 (1/3) |

### 对照判断

- reveal CFLR 的mcc 均值未超过 PN Continuation、Standard PNU、Standard SSL、Global PU-Rank、Local PN-Rank、Local PU-Rank，pr_auc 均值未超过 PN Continuation、Standard PNU、Standard SSL、Local PU-Rank。
- reveal CFRST 的mcc 均值未超过 Standard PNU、CFRST-Shuffled，pr_auc 均值未超过 CFRST-Shuffled。
- devign CFLR 的mcc 均值未超过 Standard PNU、Standard SSL，pr_auc 均值未超过 Standard SSL。
- devign CFRST 的mcc 均值未超过 PN Continuation、Standard PNU、Standard SSL、CFRST-Shuffled，pr_auc 均值超过全部指定对照。
- diversevul CFLR 尚缺完整的三种子配对对照。
- diversevul CFRST 尚缺完整的三种子配对对照。

### 训练关系的事后诊断

[逐种子分母与诊断指标](diagnostics.csv)。只读取已完成全部方法及选模的数据集。

| 数据集 | 种子 | 方法 | 关系数 | 异类占比 | 异类排序准确率 | 教师准确率 | 纠正率 | 新增错误率 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| reveal | 42 | Global PU-Rank | 118016 | 0.9034 | — | — | — | — |
| reveal | 42 | Local PU-Rank | 23894 | 0.8892 | — | — | — | — |
| reveal | 42 | CFLR | 23894 | 0.8892 | — | — | — | — |
| reveal | 42 | CFRST | 2392 | 0.2981 | 0.5470 | 0.2440 | 0.5417 | 0.4368 |
| reveal | 42 | CFRST-Shuffled | 2392 | 0.3018 | 0.4958 | 0.2659 | 0.5000 | 0.5156 |
| reveal | 1234 | Global PU-Rank | 118016 | 0.9033 | — | — | — | — |
| reveal | 1234 | Local PU-Rank | 23788 | 0.8904 | — | — | — | — |
| reveal | 1234 | CFLR | 23788 | 0.8904 | — | — | — | — |
| reveal | 1234 | CFRST | 2310 | 0.2784 | 0.5350 | 0.1617 | 0.5306 | 0.4423 |
| reveal | 1234 | CFRST-Shuffled | 2310 | 0.2913 | 0.5215 | 0.1352 | 0.5103 | 0.4066 |
| reveal | 123456 | Global PU-Rank | 118016 | 0.9034 | — | — | — | — |
| reveal | 123456 | Local PU-Rank | 23238 | 0.8896 | — | — | — | — |
| reveal | 123456 | CFLR | 23238 | 0.8896 | — | — | — | — |
| reveal | 123456 | CFRST | 2323 | 0.2828 | 0.5068 | 0.2116 | 0.5116 | 0.5108 |
| reveal | 123456 | CFRST-Shuffled | 2323 | 0.2768 | 0.4930 | 0.1913 | 0.4942 | 0.5122 |
| devign | 42 | Global PU-Rank | 141056 | 0.5429 | — | — | — | — |
| devign | 42 | Local PU-Rank | 28211 | 0.5203 | — | — | — | — |
| devign | 42 | CFLR | 24261 | 0.5814 | — | — | — | — |
| devign | 42 | CFRST | 6764 | 0.4664 | 0.5040 | 0.5021 | 0.5099 | 0.5019 |
| devign | 42 | CFRST-Shuffled | 6764 | 0.4548 | 0.5120 | 0.5052 | 0.5283 | 0.5039 |
| devign | 1234 | Global PU-Rank | 141056 | 0.5428 | — | — | — | — |
| devign | 1234 | Local PU-Rank | 28311 | 0.5276 | — | — | — | — |
| devign | 1234 | CFLR | 24831 | 0.5798 | — | — | — | — |
| devign | 1234 | CFRST | 5493 | 0.4582 | 0.5066 | 0.5133 | 0.5037 | 0.4907 |
| devign | 1234 | CFRST-Shuffled | 5493 | 0.4648 | 0.5029 | 0.4924 | 0.4877 | 0.4813 |
| devign | 123456 | Global PU-Rank | 141056 | 0.5428 | — | — | — | — |
| devign | 123456 | Local PU-Rank | 28132 | 0.5306 | — | — | — | — |
| devign | 123456 | CFLR | 25347 | 0.5760 | — | — | — | — |
| devign | 123456 | CFRST | 6053 | 0.4760 | 0.5134 | 0.5165 | 0.5097 | 0.4832 |
| devign | 123456 | CFRST-Shuffled | 6053 | 0.4751 | 0.4854 | 0.4937 | 0.4973 | 0.5268 |

### 教师同分与相邻配对

在区域交集内，先检查所有相邻不同教师分数的分界，再考虑相对分数筛选。稳定排序取低分块最后一行与高分块第一行。若同分块内部行序和类别有关，即使排除了同分对，两个端点仍可能有偏。均匀列按块内各取一行时的期望正确数除以期望异类数计算。该诊断不改变训练关系，也不代表重新训练的结果。

| 数据集 | 种子 | 分界数 | 涉及同分块 | 稳定排序异类数 | 教师准确率 | 块内均匀时教师准确率 |
|---|---:|---:|---:|---:|---:|---:|
| reveal | 42 | 4375 | 2697 | 1331 | 0.2502 | 0.5051 |
| reveal | 1234 | 4242 | 3333 | 1231 | 0.1698 | 0.5058 |
| reveal | 123456 | 4697 | 3295 | 1309 | 0.2047 | 0.5045 |
| devign | 42 | 13105 | 4885 | 6052 | 0.5078 | 0.5012 |
| devign | 1234 | 10712 | 4970 | 4983 | 0.5067 | 0.5017 |
| devign | 123456 | 12573 | 4983 | 6003 | 0.5046 | 0.5008 |

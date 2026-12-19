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

<!-- rank tables -->

已有 21/90 组测试成绩，含 9 个第一阶段模型。仅汇总已完成的种子，单种子不计算标准差。

| 数据集 | 方法 | 种子数 | MCC | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| reveal | Stage 1 Only | 3 | 0.2869 ± 0.0124 | 0.3638 ± 0.0121 | 0.2912 ± 0.0632 | 0.5333 ± 0.1307 | 0.7649 ± 0.0094 | 0.2995 ± 0.0053 |
| reveal | CFLR | 3 | 0.2444 ± 0.0498 | 0.3143 ± 0.0707 | 0.3229 ± 0.0572 | 0.3528 ± 0.1632 | 0.7132 ± 0.0334 | 0.2663 ± 0.0399 |
| reveal | CFRST | 3 | 0.2699 ± 0.0213 | 0.3522 ± 0.0211 | 0.2936 ± 0.0579 | 0.4750 ± 0.1162 | 0.7538 ± 0.0153 | 0.2918 ± 0.0063 |
| devign | Stage 1 Only | 3 | 0.2199 ± 0.0497 | 0.1697 ± 0.0646 | 0.9765 ± 0.0067 | 0.0938 ± 0.0381 | 0.5796 ± 0.0059 | 0.5869 ± 0.0090 |
| devign | CFLR | 3 | 0.2379 ± 0.0126 | 0.2050 ± 0.0117 | 0.9457 ± 0.0138 | 0.1150 ± 0.0072 | 0.5687 ± 0.0029 | 0.5822 ± 0.0029 |
| devign | CFRST | 3 | 0.2290 ± 0.0258 | 0.1931 ± 0.0341 | 0.9445 ± 0.0071 | 0.1078 ± 0.0210 | 0.5714 ± 0.0205 | 0.5855 ± 0.0198 |
| diversevul | Stage 1 Only | 3 | 0.1864 ± 0.0090 | 0.2261 ± 0.0122 | 0.1544 ± 0.0251 | 0.4559 ± 0.1007 | 0.7410 ± 0.0085 | 0.1639 ± 0.0040 |

### 同种子配对差值

差值为新方法减对照。括号中是严格胜出的种子数。

| 数据集 | 方法 | 对照 | ΔMCC | ΔPR-AUC |
|---|---|---|---:|---:|
| reveal | CFLR | Stage 1 Only | -0.0425 (1/3) | -0.0332 (0/3) |
| reveal | CFLR | CFRST | -0.0254 (1/3) | -0.0255 (1/3) |
| reveal | CFRST | Stage 1 Only | -0.0171 (0/3) | -0.0078 (0/3) |
| reveal | CFRST | CFLR | +0.0254 (2/3) | +0.0255 (2/3) |
| devign | CFLR | Stage 1 Only | +0.0180 (1/3) | -0.0047 (1/3) |
| devign | CFLR | CFRST | +0.0089 (2/3) | -0.0034 (2/3) |
| devign | CFRST | Stage 1 Only | +0.0091 (1/3) | -0.0013 (1/3) |
| devign | CFRST | CFLR | -0.0089 (1/3) | +0.0034 (1/3) |

### 对照判断

- reveal CFLR 尚缺完整的三种子配对对照。
- reveal CFRST 尚缺完整的三种子配对对照。
- devign CFLR 尚缺完整的三种子配对对照。
- devign CFRST 尚缺完整的三种子配对对照。
- diversevul CFLR 尚缺完整的三种子配对对照。
- diversevul CFRST 尚缺完整的三种子配对对照。

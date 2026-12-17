# 交叉拟合的未标记联合分类风险

## 实验协议

使用 ReVeal、Devign、DiverseVul，种子 42，10% 标记预算。复用 [crossfit_probe](../crossfit_probe/README.md) 的 A/B、EA/EB 及有效 CLS 缓存。EA 冻结后在 B 上训练分类头，EB 冻结后在 A 上训练分类头。两个头的正负类别先验分别由各自可见标记估计。验证时取两路正类概率的算术平均，整体和各分支分别用验证集最大 MCC 确定阈值。验证 PR-AUC 为主要指标。

每个分支每步使用 8 个正例和 8 个负例，沿用上一轮类别内无放回循环抽样、分类头初始化、Dropout 序列、AdamW、学习率 `2e-5`、10% 预热及 BF16。ReVeal 和 Devign 各训练 359 步，DiverseVul 训练 2,443 步。每个头独立进行梯度裁剪。训练共同反传，按每头的梯度单位更新，因此反传标量为报告目标的两倍，维持原 BCE 的梯度尺度和梯度裁剪口径。

| 方法 | 标记样本损失 | 未标记项 |
|---|---|---|
| ① BCE | 两分支类别先验加权 BCE 的均值 | 无 |
| ② Brier | 两分支类别先验加权 Brier 的均值 | 无 |
| ③ Consistency | Brier | `+D`，同函数配对 |
| ④ Joint Risk | Brier | `−D`，同函数配对 |
| ⑤ Shuffled | Brier | `−D`，固定打乱配对 |

`D = mean((p_EA − p_EB)²) / 4`。③④⑤每步在 U 中均匀无放回抽取 32 个函数，三组共用 EA 的抽样序列。③④两边使用同函数，⑤的 EB 通过种子固定的无固定点置换取对应函数。U 为训练集中 A∪B 之外的全部函数。D 前向关闭 Dropout，梯度传至两头。①②仅在训练结束后对 U 推理，供诊断参照。隐藏参考标签不进入 U 缓存、抽样和损失计算。

对同一个带标签的函数，`(((p_EA + p_EB)/2) − y)²` 精确等于两分支平方误差的均值减去逐样本 D。④用两份分离标记估计前项，用未标记函数估计后项。该恒等式在同输入、同预测定义下成立。实验中监督前向保持原 Dropout，D 使用确定性预测，因此仍需实测风险估计和泛化表现。

每组保存验证整体及两分支指标、十段等步数损失均值，以及完整 U 上的真实配对和打乱配对 D、平均概率、预测方差、0.5 阈值分歧与正例比例。集成增益定义为平均概率的分数减去两个单分支中同指标的最高分。逐步损失、逐样本预测和全量 CLS 缓存保留在本地。

三个数据集的 BCE 两路验证概率均与上一轮逐样本完全一致。ReVeal、Devign、DiverseVul 的完整 U 分别为 14,746、17,619、234,481 条，实际训练抽到的不同函数数分别为 7,984、8,470、66,421。训练结束后的 U 诊断覆盖各自的完整池。

## 验证集结果

| 数据集 | 方法 | PR-AUC | ROC-AUC | MCC | Brier 风险 |
|---|---|---:|---:|---:|---:|
| ReVeal | BCE | 0.24829 | 0.76194 | 0.26484 | 0.08487 |
| ReVeal | Brier | 0.24006 | 0.75509 | 0.25535 | 0.08500 |
| ReVeal | Consistency | 0.24464 | 0.76094 | 0.25808 | 0.08450 |
| ReVeal | Joint Risk | 0.22267 | 0.73009 | 0.22143 | 0.08672 |
| ReVeal | Shuffled | 0.22127 | 0.73263 | 0.23672 | 0.08792 |
| Devign | BCE | 0.56636 | 0.55878 | 0.20385 | 0.24413 |
| Devign | Brier | 0.56619 | 0.55866 | 0.20487 | 0.24360 |
| Devign | Consistency | 0.56628 | 0.55789 | 0.20638 | 0.24267 |
| Devign | Joint Risk | 0.56055 | 0.55572 | 0.18343 | 0.24714 |
| Devign | Shuffled | 0.55639 | 0.55708 | 0.17566 | 0.25826 |
| DiverseVul | BCE | 0.15435 | 0.74404 | 0.18571 | 0.04818 |
| DiverseVul | Brier | 0.15135 | 0.73667 | 0.17946 | 0.04841 |
| DiverseVul | Consistency | 0.15458 | 0.74138 | 0.18438 | 0.04846 |
| DiverseVul | Joint Risk | 0.14244 | 0.72709 | 0.17121 | 0.04855 |
| DiverseVul | Shuffled | 0.14390 | 0.72916 | 0.16986 | 0.04867 |

| 数据集 | PR-AUC ②−① | PR-AUC ④−② | PR-AUC ④−③ | PR-AUC ④−⑤ | PR-AUC ④−① |
|---|---:|---:|---:|---:|---:|
| ReVeal | −0.00823 | −0.01739 | −0.02197 | +0.00140 | −0.02562 |
| Devign | −0.00017 | −0.00564 | −0.00573 | +0.00416 | −0.00581 |
| DiverseVul | −0.00300 | −0.00891 | −0.01214 | −0.00146 | −0.01191 |

- **平方损失的收益有限。** Brier 相对 BCE 的 PR-AUC 在三个数据集均下降，Devign 的变化很小。Consistency 相对 Brier 的 PR-AUC 全部回升，只有 DiverseVul 略高于 BCE（+0.00023）。
- **减去 D 后，集成表现下降。** Joint Risk 在三个数据集上的 PR-AUC、ROC-AUC、MCC 均低于 BCE、Brier 和 Consistency，验证集实际 Brier 风险也均高于这三组。相对 Brier，六个分支有五个 PR-AUC 下降，其中 DiverseVul 的 EB 从 0.1330 降至 0.1077。Joint Risk 相对最佳单分支的集成 PR-AUC 增益分别为 +0.01013、+0.00003、+0.01135，均小于 Brier 的对应集成增益。
- **真实配对的收益缺乏跨数据集支持。** 相对固定打乱，Joint Risk 在 ReVeal 和 Devign 的 PR-AUC 略好，在 DiverseVul 略差，三个数据集的 ROC-AUC 都更低。这个单种子对照无法支持真实配对带来稳定判别收益。

## 分歧与损失诊断

| 数据集 | U 上真实配对 D，Brier | Consistency | Joint Risk | Shuffled | Joint Risk 的 EA / EB 平均漏洞概率 |
|---|---:|---:|---:|---:|---:|
| ReVeal | 0.001959 | 0.001153 | 0.004039 | 0.004828 | 0.1163 / 0.0717 |
| Devign | 0.002655 | 0.001691 | 0.040271 | 0.037836 | 0.2729 / 0.6427 |
| DiverseVul | 0.000430 | 0.000278 | 0.002224 | 0.002025 | 0.0861 / 0.0313 |

Joint Risk 将真实配对 D 放大至 Brier 的 2.06、15.17、5.17 倍。Devign 的 D 中有 84.9% 来自两路均值差的平方项 `((mean(p_EA) − mean(p_EB))² / 4)`。两路以 0.5 为阈值的相异预测比例从 25.0% 增至 68.4%，集成均值仍约为 0.458。DiverseVul 同样出现两路均值偏移，集成均值变化仅约 +0.001。集成均值掩盖了分支分化。

例如 Devign 的 Joint Risk 训练目标从首段 0.26503 降到末段 0.22116，监督项从 0.28018 降到 0.26175，D 从 0.01515 升到 0.04060。末段监督项仍高于 Brier 的 0.22789，验证集 Brier 风险也从 Brier 的 0.24360 增至 0.24714。三个数据集均出现末段 Joint Risk 目标低于 Brier、监督项却更高的情况。结果支持“负分歧项容易奖励分支分化”的解释，并未验证这种分化能提高检测能力。

[整体与分支差值](contrasts.csv) · [集成增益](ensemble_gain.csv)

| 数据集 | 整体与分支指标 | 完整 U 诊断 | 训练损失 |
|---|---|---|---|
| ReVeal | [指标](reveal/metrics.csv) | [未标记统计](reveal/unlabeled.csv) | [十段均值](reveal/losses.csv) |
| Devign | [指标](devign/metrics.csv) | [未标记统计](devign/unlabeled.csv) | [十段均值](devign/losses.csv) |
| DiverseVul | [指标](diversevul/metrics.csv) | [未标记统计](diversevul/unlabeled.csv) | [十段均值](diversevul/losses.csv) |

## 复现

```bash
CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_crossfit_risk
```

[实验脚本](../../scripts/run_crossfit_risk.py) · [ReVeal 配置](reveal/config.json) · [Devign 配置](devign/config.json) · [DiverseVul 配置](diversevul/config.json)

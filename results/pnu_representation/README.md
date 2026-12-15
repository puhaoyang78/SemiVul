# 少标注下的冻结 CLS 与全参数 PN/PNU

ReVeal、Devign、DiverseVul 使用原划分、5% 标记、种子 42。两类起点分别为原始 CodeBERT 和现有全训练集五轮 MLM。冻结组缓存 eval 模式最后一层 CLS，每种起点的 PN/PNU 共用缓存，保留原 RoBERTa 分类头及其训练期 Dropout。各组的初始分类头逐项相同。

三套数据分别训练 359、359、2,443 步，沿用原优化器和预热配置。每步样本均按同一顺序取 8P、8N、16U。PN 损失只使用 P/N，PNU 使用既定 nnNU 混合风险。各组的步数、先验、P/N/U 采样量及对应输入 token 数均与历史对照一致。阈值由验证集最大 MCC 确定，再用于标记集和测试集。

共 24 组，其中 9 组复用旧权重、训练曲线及验证/测试预测，再补算标记集。补跑了 12 组冻结对照和 3 组五轮 MLM 起点的全参数 PN。

## 测试集

| 数据集 | 起点 | 编码器 | 目标 | MCC | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---:|---:|---:|---:|
| ReVeal | CodeBERT | 冻结 | PN | 0.2108 | 0.3075 | 0.7172 | 0.2199 |
| ReVeal | CodeBERT | 冻结 | PNU | 0.0785 | 0.2141 | 0.5880 | 0.1388 |
| ReVeal | CodeBERT | 全参数 | PN | 0.1336 | 0.1232 | 0.5630 | 0.1606 |
| ReVeal | CodeBERT | 全参数 | PNU | 0.1282 | 0.2395 | 0.6373 | 0.1599 |
| ReVeal | 五轮 MLM | 冻结 | PN | 0.1988 | 0.2940 | 0.7014 | 0.2047 |
| ReVeal | 五轮 MLM | 冻结 | PNU | 0.1494 | 0.2597 | 0.6593 | 0.1646 |
| ReVeal | 五轮 MLM | 全参数 | PN | 0.1962 | 0.2300 | 0.5710 | 0.2012 |
| ReVeal | 五轮 MLM | 全参数 | PNU | 0.1711 | 0.2705 | 0.6911 | 0.2185 |
| Devign | CodeBERT | 冻结 | PN | 0.1289 | 0.0705 | 0.5430 | 0.5247 |
| Devign | CodeBERT | 冻结 | PNU | 0.1307 | 0.0945 | 0.5464 | 0.5304 |
| Devign | CodeBERT | 全参数 | PN | 0.1769 | 0.1281 | 0.5390 | 0.5438 |
| Devign | CodeBERT | 全参数 | PNU | 0.1583 | 0.1349 | 0.5412 | 0.5455 |
| Devign | 五轮 MLM | 冻结 | PN | 0.0714 | 0.0264 | 0.5563 | 0.5280 |
| Devign | 五轮 MLM | 冻结 | PNU | 0.0847 | 0.0552 | 0.5586 | 0.5299 |
| Devign | 五轮 MLM | 全参数 | PN | 0.2416 | 0.1961 | 0.5332 | 0.5606 |
| Devign | 五轮 MLM | 全参数 | PNU | 0.2480 | 0.2169 | 0.5626 | 0.5809 |
| DiverseVul | CodeBERT | 冻结 | PN | 0.1623 | 0.1858 | 0.7126 | 0.1278 |
| DiverseVul | CodeBERT | 冻结 | PNU | 0.1603 | 0.1890 | 0.6980 | 0.1119 |
| DiverseVul | CodeBERT | 全参数 | PN | 0.1134 | 0.1643 | 0.6212 | 0.1002 |
| DiverseVul | CodeBERT | 全参数 | PNU | 0.1548 | 0.1939 | 0.7153 | 0.1338 |
| DiverseVul | 五轮 MLM | 冻结 | PN | 0.1586 | 0.1883 | 0.7200 | 0.1359 |
| DiverseVul | 五轮 MLM | 冻结 | PNU | 0.1201 | 0.1550 | 0.6623 | 0.0867 |
| DiverseVul | 五轮 MLM | 全参数 | PN | 0.1224 | 0.1774 | 0.5960 | 0.1040 |
| DiverseVul | 五轮 MLM | 全参数 | PNU | 0.1615 | 0.1981 | 0.7122 | 0.1546 |

## 成对比较

| 数据集 | 冻结 PN 下 MLM 对 PR-AUC 的影响 | 全参数 PN 下 MLM 对 PR-AUC 的影响 | 五轮 MLM＋冻结下 PNU 对 PR-AUC 的影响 | 五轮 MLM＋全参数下 PNU 对 PR-AUC 的影响 |
|---|---:|---:|---:|---:|
| ReVeal | -0.0152 | +0.0406 | -0.0401 | +0.0173 |
| Devign | +0.0033 | +0.0168 | +0.0019 | +0.0204 |
| DiverseVul | +0.0080 | +0.0038 | -0.0491 | +0.0506 |

### 结果解读

- **五轮 MLM 的收益主要体现在微调后。** 冻结＋PN 时，五轮 MLM 相比原 CodeBERT 的 PR-AUC 有升有降，三套数据的测试 MCC 都下降。全参数 PNU 时，五轮 MLM 在三套数据的测试 MCC 和 PR-AUC 均有改善。这里测的是原分类头在短程预算下对缓存 CLS 的利用能力。
- **PNU 的效果取决于编码器是否参与更新。** 在五轮 MLM 起点下，全参数组切换到 PNU 后，三个数据集的测试 PR-AUC 分别增加 0.0173、0.0204、0.0506。冻结时 ReVeal 和 DiverseVul 的 PR-AUC 分别下降 0.0401、0.0491。Devign 冻结组变化较小。阈值指标并不完全一致，ReVeal 全参数组的测试 MCC 从 0.1962 降至 0.1711。Devign 全参数组的验证 PR-AUC 从 0.5421 降至 0.5375，测试 PR-AUC 则升高。
- **标记集拟合程度与泛化分开观察。** 五轮 MLM 起点下，全参数 PN 在 ReVeal 和 DiverseVul 的标记集 PR-AUC 分别达到 0.9992、0.9418，验证 PR-AUC 为 0.1553、0.1111。切换到全参数 PNU 后，两套数据的标记集 PR-AUC 降至 0.3908、0.1631，验证 PR-AUC 升至 0.1994、0.1585。这一结果与 PNU 缓和对训练标记的拟合相符，结论限于种子 42 和当前预算。

各组的标记集、验证集、测试集指标和逐步损失位置见下表。标记集是训练中使用的同一批标注。不同目标函数的平均损失不能直接比较。

- [ReVeal 指标与损失索引](reveal/seed42/label5/metrics.csv)
- [Devign 指标与损失索引](devign/seed42/label5/metrics.csv)
- [DiverseVul 指标与损失索引](diversevul/seed42/label5/metrics.csv)

```bash
CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_pnu_representation reveal devign diversevul
```

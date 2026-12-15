# 下游 PN/PNU 编码器的重新训练分类头诊断

复用上一轮的 12 个全参数检查点，覆盖三个数据集、两个预训练起点和 PN/PNU 两种源模型。缓存每个源编码器的最后一层 CLS。所有探针使用原 CodeBERT 分类头，以种子 42 重新初始化，使用同一份 5% 标记集训练。每步抽取 8P 和 8N，ReVeal、Devign 各 359 步，DiverseVul 2,443 步。沿用学习率、预热和验证集最大 MCC 阈值。验证与测试样本只用于推理。

## 测试集性能

| 数据集 | 预训练起点 | 源编码器训练目标 | MCC | F1 | ROC-AUC | PR-AUC |
|---|---|---|---:|---:|---:|---:|
| ReVeal | 原始 CodeBERT | PN | 0.1323 | 0.1230 | 0.6060 | 0.1826 |
| ReVeal | 原始 CodeBERT | PNU | 0.1175 | 0.2349 | 0.6379 | 0.1588 |
| ReVeal | 五轮 MLM | PN | 0.2054 | 0.2440 | 0.5636 | 0.1932 |
| ReVeal | 五轮 MLM | PNU | 0.1834 | 0.2787 | 0.6935 | 0.2141 |
| Devign | 原始 CodeBERT | PN | 0.1506 | 0.1272 | 0.5399 | 0.5427 |
| Devign | 原始 CodeBERT | PNU | 0.1548 | 0.0982 | 0.5415 | 0.5420 |
| Devign | 五轮 MLM | PN | 0.2394 | 0.1932 | 0.5306 | 0.5587 |
| Devign | 五轮 MLM | PNU | 0.2515 | 0.2185 | 0.5630 | 0.5810 |
| DiverseVul | 原始 CodeBERT | PN | 0.1051 | 0.1390 | 0.5016 | 0.0865 |
| DiverseVul | 原始 CodeBERT | PNU | 0.1613 | 0.1956 | 0.7205 | 0.1353 |
| DiverseVul | 五轮 MLM | PN | 0.1136 | 0.1465 | 0.5137 | 0.0948 |
| DiverseVul | 五轮 MLM | PNU | 0.1678 | 0.2053 | 0.7163 | 0.1565 |

## PNU 源编码器相对 PN 的差值

| 数据集 | 预训练起点 | 源模型测试 ΔPR-AUC | 重训分类头验证 ΔPR-AUC | 重训分类头测试 ΔPR-AUC | 重训分类头测试 ΔMCC |
|---|---|---:|---:|---:|---:|
| ReVeal | 原始 CodeBERT | -0.0007 | +0.0117 | -0.0238 | -0.0148 |
| ReVeal | 五轮 MLM | +0.0173 | +0.0469 | +0.0209 | -0.0221 |
| Devign | 原始 CodeBERT | +0.0017 | -0.0116 | -0.0008 | +0.0041 |
| Devign | 五轮 MLM | +0.0204 | -0.0043 | +0.0222 | +0.0121 |
| DiverseVul | 原始 CodeBERT | +0.0336 | +0.0611 | +0.0488 | +0.0563 |
| DiverseVul | 五轮 MLM | +0.0506 | +0.0621 | +0.0616 | +0.0542 |

五轮 MLM 起点下，换掉原分类头后，PNU 编码器在三个测试集上仍有 PR-AUC 优势。这说明差异可以通过冻结的 CLS 表征传递给仅用真实标记训练的新分类头。原始 CodeBERT 起点下，只有 DiverseVul 在重训后保留明确的正向差异。Devign 的五轮 MLM 条件下验证 PR-AUC 略降，ReVeal 的测试 MCC 也下降。结果限于一种分类头、一组训练预算和种子 42。

每个数据集保存标记集、验证集和测试集的完整指标。逐步损失、新分类头、CLS 缓存和逐样本预测留在本地对应目录。

- [ReVeal 指标](reveal/seed42/label5/trained_encoder_probe/metrics.csv)
- [Devign 指标](devign/seed42/label5/trained_encoder_probe/metrics.csv)
- [DiverseVul 指标](diversevul/seed42/label5/trained_encoder_probe/metrics.csv)

```bash
CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_pnu_representation --probe-trained reveal devign diversevul
```

# 正式基线记录

[训练协议与环境](../../baselines/README.md) · [逐次运行和状态](seed_runs.csv) · [逐种子测试及 ReVeal 去重视图](seed_metrics.csv) · [均值与样本标准差](aggregate.csv)

低标注方法使用同一划分和种子。Supervised、Standard SSL、LP 按共享三轮初训教师和三次续训末选模。PNU 按四个均衡采样 epoch 末选模。全监督按五个 epoch 末选模。每组取验证 PR-AUC 最大者，同分选早，验证集最大 MCC 决定阈值。ReVeal 去重视图仅作补充，主表使用完整独立测试集。

PILOT、SSVD 保留原始官方协议。SSVD 有 17 个学生、3 个仅教师和 7 个无教师检查点的记录。无检查点的实验保留实际耗时和状态。训练总时间与分项见 [seed_runs.csv](seed_runs.csv)，验证、建图和伪标签生成时间已含在总时间中。单组总计包括应分摊的完整教师成本，不能直接相加作为队列实际运行时间。[旧记录](previous.csv)不进入新表。

<!-- formal tables -->

共 171 组，116 组待完成。仅教师的分数单列。缺失的成绩不补零，单种子不计算样本标准差。

| 数据集 | 标记 | 方法 | 有成绩种子数 | MCC | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| ReVeal | 5% | Supervised | 0/3 | — | — | — | — | — | — |
| ReVeal | 5% | Standard SSL | 0/3 | — | — | — | — | — | — |
| ReVeal | 5% | PNU | 0/3 | — | — | — | — | — | — |
| ReVeal | 5% | LP | 0/3 | — | — | — | — | — | — |
| ReVeal | 5% | PILOT | 3/3 | 0.2143 ± 0.0231 | 0.3014 ± 0.0153 | 0.2233 ± 0.0309 | 0.5264 ± 0.1889 | 0.7133 ± 0.0175 | 0.2390 ± 0.0210 |
| ReVeal | 5% | SSVD | 3/3 | 0.1887 ± 0.0456 | 0.2607 ± 0.0419 | 0.2964 ± 0.1533 | 0.3285 ± 0.1567 | 0.6542 ± 0.0362 | 0.2239 ± 0.0220 |
| ReVeal | 10% | Supervised | 0/3 | — | — | — | — | — | — |
| ReVeal | 10% | Standard SSL | 0/3 | — | — | — | — | — | — |
| ReVeal | 10% | PNU | 0/3 | — | — | — | — | — | — |
| ReVeal | 10% | LP | 0/3 | — | — | — | — | — | — |
| ReVeal | 10% | PILOT | 3/3 | 0.1938 ± 0.0360 | 0.2674 ± 0.0479 | 0.2205 ± 0.0594 | 0.5271 ± 0.3137 | 0.6604 ± 0.1077 | 0.2049 ± 0.0370 |
| ReVeal | 10% | SSVD | 3/3 | 0.2408 ± 0.0175 | 0.3193 ± 0.0133 | 0.3058 ± 0.0908 | 0.3847 ± 0.1206 | 0.6446 ± 0.1035 | 0.2479 ± 0.0361 |
| ReVeal | 30% | Supervised | 0/3 | — | — | — | — | — | — |
| ReVeal | 30% | Standard SSL | 0/3 | — | — | — | — | — | — |
| ReVeal | 30% | PNU | 0/3 | — | — | — | — | — | — |
| ReVeal | 30% | LP | 0/3 | — | — | — | — | — | — |
| ReVeal | 30% | PILOT | 3/3 | 0.2563 ± 0.0206 | 0.3369 ± 0.0195 | 0.2336 ± 0.0246 | 0.6125 ± 0.0485 | 0.7489 ± 0.0164 | 0.2832 ± 0.0151 |
| ReVeal | 30% | SSVD | 3/3 | 0.2647 ± 0.0494 | 0.3459 ± 0.0469 | 0.3167 ± 0.0534 | 0.3972 ± 0.0962 | 0.7104 ± 0.0802 | 0.2924 ± 0.0363 |
| ReVeal | 100% | Full Supervised | 1/3 | 0.4514 | 0.5033 | 0.3897 | 0.7104 | 0.8716 | 0.5542 |
| Devign | 5% | Supervised | 0/3 | — | — | — | — | — | — |
| Devign | 5% | Standard SSL | 0/3 | — | — | — | — | — | — |
| Devign | 5% | PNU | 0/3 | — | — | — | — | — | — |
| Devign | 5% | LP | 0/3 | — | — | — | — | — | — |
| Devign | 5% | PILOT | 3/3 | 0.0152 ± 0.0213 | 0.2741 ± 0.1772 | 0.4737 ± 0.0250 | 0.2300 ± 0.2040 | 0.5096 ± 0.0060 | 0.4680 ± 0.0083 |
| Devign | 5% | SSVD | 3/3 | 0.0634 ± 0.1164 | 0.3240 ± 0.2351 | 0.6037 ± 0.2812 | 0.3488 ± 0.3959 | 0.5377 ± 0.0542 | 0.5100 ± 0.0609 |
| Devign | 10% | Supervised | 0/3 | — | — | — | — | — | — |
| Devign | 10% | Standard SSL | 0/3 | — | — | — | — | — | — |
| Devign | 10% | PNU | 0/3 | — | — | — | — | — | — |
| Devign | 10% | LP | 0/3 | — | — | — | — | — | — |
| Devign | 10% | PILOT | 3/3 | 0.0291 ± 0.0046 | 0.4738 ± 0.0326 | 0.4733 ± 0.0046 | 0.4784 ± 0.0736 | 0.5193 ± 0.0102 | 0.4751 ± 0.0096 |
| Devign | 10% | SSVD | 2/3 | 0.1654 ± 0.0113 | 0.1472 ± 0.0575 | 0.8695 ± 0.1624 | 0.0818 ± 0.0360 | 0.5391 ± 0.0103 | 0.5311 ± 0.0167 |
| Devign | 10% | SSVD（仅教师） | 1/3 | 0.0459 | 0.1807 | 0.5281 | 0.1090 | 0.5294 | 0.4913 |
| Devign | 30% | Supervised | 0/3 | — | — | — | — | — | — |
| Devign | 30% | Standard SSL | 0/3 | — | — | — | — | — | — |
| Devign | 30% | PNU | 0/3 | — | — | — | — | — | — |
| Devign | 30% | LP | 0/3 | — | — | — | — | — | — |
| Devign | 30% | PILOT | 3/3 | 0.0277 ± 0.0443 | 0.3085 ± 0.2604 | 0.5175 ± 0.0549 | 0.3697 ± 0.4801 | 0.5445 ± 0.0079 | 0.4983 ± 0.0086 |
| Devign | 30% | SSVD | 1/3 | 0.1338 | 0.0851 | 0.8929 | 0.0447 | 0.5769 | 0.5438 |
| Devign | 30% | SSVD（仅教师） | 2/3 | 0.1597 ± 0.1392 | 0.2870 ± 0.0886 | 0.7390 ± 0.3210 | 0.1962 ± 0.0979 | 0.5559 ± 0.0377 | 0.5422 ± 0.0693 |
| Devign | 100% | Full Supervised | 0/3 | — | — | — | — | — | — |
| DiverseVul | 5% | Supervised | 0/3 | — | — | — | — | — | — |
| DiverseVul | 5% | Standard SSL | 0/3 | — | — | — | — | — | — |
| DiverseVul | 5% | PNU | 0/3 | — | — | — | — | — | — |
| DiverseVul | 5% | LP | 0/3 | — | — | — | — | — | — |
| DiverseVul | 5% | PILOT | 3/3 | 0.1341 ± 0.0176 | 0.1674 ± 0.0237 | 0.0974 ± 0.0184 | 0.6594 ± 0.1703 | 0.6860 ± 0.0309 | 0.0985 ± 0.0173 |
| DiverseVul | 5% | SSVD | 1/3 | 0.0756 | 0.1420 | 0.0900 | 0.3366 | 0.6341 | 0.0922 |
| DiverseVul | 10% | Supervised | 0/3 | — | — | — | — | — | — |
| DiverseVul | 10% | Standard SSL | 0/3 | — | — | — | — | — | — |
| DiverseVul | 10% | PNU | 0/3 | — | — | — | — | — | — |
| DiverseVul | 10% | LP | 0/3 | — | — | — | — | — | — |
| DiverseVul | 10% | PILOT | 3/3 | 0.1554 ± 0.0055 | 0.1994 ± 0.0093 | 0.1311 ± 0.0169 | 0.4481 ± 0.1116 | 0.7191 ± 0.0079 | 0.1244 ± 0.0073 |
| DiverseVul | 10% | SSVD | 1/3 | 0.1454 | 0.1866 | 0.1143 | 0.5071 | 0.6815 | 0.1112 |
| DiverseVul | 30% | Supervised | 0/3 | — | — | — | — | — | — |
| DiverseVul | 30% | Standard SSL | 0/3 | — | — | — | — | — | — |
| DiverseVul | 30% | PNU | 0/3 | — | — | — | — | — | — |
| DiverseVul | 30% | LP | 0/3 | — | — | — | — | — | — |
| DiverseVul | 30% | PILOT | 3/3 | 0.1925 ± 0.0082 | 0.2319 ± 0.0051 | 0.1549 ± 0.0058 | 0.4639 ± 0.0428 | 0.7508 ± 0.0038 | 0.1563 ± 0.0111 |
| DiverseVul | 30% | SSVD | 0/3 | — | — | — | — | — | — |
| DiverseVul | 100% | Full Supervised | 0/3 | — | — | — | — | — | — |

### 未生成学生成绩或尚未完成的组

| 数据集 | 标记 | 种子 | 方法 | 状态 | 学生更新 |
|---|---:|---:|---|---|---:|
| ReVeal | 5% | 42 | Supervised | pending | — |
| ReVeal | 5% | 42 | Standard SSL | pending | — |
| ReVeal | 5% | 42 | LP | pending | — |
| ReVeal | 5% | 42 | PNU | pending | — |
| ReVeal | 10% | 42 | Supervised | pending | — |
| ReVeal | 10% | 42 | Standard SSL | pending | — |
| ReVeal | 10% | 42 | LP | pending | — |
| ReVeal | 10% | 42 | PNU | pending | — |
| ReVeal | 30% | 42 | Supervised | pending | — |
| ReVeal | 30% | 42 | Standard SSL | pending | — |
| ReVeal | 30% | 42 | LP | pending | — |
| ReVeal | 30% | 42 | PNU | pending | — |
| ReVeal | 5% | 1234 | Supervised | pending | — |
| ReVeal | 5% | 1234 | Standard SSL | pending | — |
| ReVeal | 5% | 1234 | LP | pending | — |
| ReVeal | 5% | 1234 | PNU | pending | — |
| ReVeal | 10% | 1234 | Supervised | pending | — |
| ReVeal | 10% | 1234 | Standard SSL | pending | — |
| ReVeal | 10% | 1234 | LP | pending | — |
| ReVeal | 10% | 1234 | PNU | pending | — |
| ReVeal | 30% | 1234 | Supervised | pending | — |
| ReVeal | 30% | 1234 | Standard SSL | pending | — |
| ReVeal | 30% | 1234 | LP | pending | — |
| ReVeal | 30% | 1234 | PNU | pending | — |
| ReVeal | 100% | 1234 | Full Supervised | pending | — |
| ReVeal | 5% | 123456 | Supervised | pending | — |
| ReVeal | 5% | 123456 | Standard SSL | pending | — |
| ReVeal | 5% | 123456 | LP | pending | — |
| ReVeal | 5% | 123456 | PNU | pending | — |
| ReVeal | 10% | 123456 | Supervised | pending | — |
| ReVeal | 10% | 123456 | Standard SSL | pending | — |
| ReVeal | 10% | 123456 | LP | pending | — |
| ReVeal | 10% | 123456 | PNU | pending | — |
| ReVeal | 30% | 123456 | Supervised | pending | — |
| ReVeal | 30% | 123456 | Standard SSL | pending | — |
| ReVeal | 30% | 123456 | LP | pending | — |
| ReVeal | 30% | 123456 | PNU | pending | — |
| ReVeal | 100% | 123456 | Full Supervised | pending | — |
| Devign | 5% | 42 | Supervised | pending | — |
| Devign | 5% | 42 | Standard SSL | pending | — |
| Devign | 5% | 42 | LP | pending | — |
| Devign | 5% | 42 | PNU | pending | — |
| Devign | 10% | 42 | Supervised | pending | — |
| Devign | 10% | 42 | Standard SSL | pending | — |
| Devign | 10% | 42 | LP | pending | — |
| Devign | 10% | 42 | PNU | pending | — |
| Devign | 30% | 42 | Supervised | pending | — |
| Devign | 30% | 42 | Standard SSL | pending | — |
| Devign | 30% | 42 | LP | pending | — |
| Devign | 30% | 42 | PNU | pending | — |
| Devign | 30% | 42 | SSVD | teacher_only/self_training_early_stop | 150 |
| Devign | 100% | 42 | Full Supervised | pending | — |
| Devign | 5% | 1234 | Supervised | pending | — |
| Devign | 5% | 1234 | Standard SSL | pending | — |
| Devign | 5% | 1234 | LP | pending | — |
| Devign | 5% | 1234 | PNU | pending | — |
| Devign | 10% | 1234 | Supervised | pending | — |
| Devign | 10% | 1234 | Standard SSL | pending | — |
| Devign | 10% | 1234 | LP | pending | — |
| Devign | 10% | 1234 | PNU | pending | — |
| Devign | 30% | 1234 | Supervised | pending | — |
| Devign | 30% | 1234 | Standard SSL | pending | — |
| Devign | 30% | 1234 | LP | pending | — |
| Devign | 30% | 1234 | PNU | pending | — |
| Devign | 30% | 1234 | SSVD | teacher_only/self_training_early_stop | 150 |
| Devign | 100% | 1234 | Full Supervised | pending | — |
| Devign | 5% | 123456 | Supervised | pending | — |
| Devign | 5% | 123456 | Standard SSL | pending | — |
| Devign | 5% | 123456 | LP | pending | — |
| Devign | 5% | 123456 | PNU | pending | — |
| Devign | 10% | 123456 | Supervised | pending | — |
| Devign | 10% | 123456 | Standard SSL | pending | — |
| Devign | 10% | 123456 | LP | pending | — |
| Devign | 10% | 123456 | PNU | pending | — |
| Devign | 10% | 123456 | SSVD | teacher_only/self_training_early_stop | 150 |
| Devign | 30% | 123456 | Supervised | pending | — |
| Devign | 30% | 123456 | Standard SSL | pending | — |
| Devign | 30% | 123456 | LP | pending | — |
| Devign | 30% | 123456 | PNU | pending | — |
| Devign | 100% | 123456 | Full Supervised | pending | — |
| DiverseVul | 5% | 42 | Supervised | pending | — |
| DiverseVul | 5% | 42 | Standard SSL | pending | — |
| DiverseVul | 5% | 42 | LP | pending | — |
| DiverseVul | 5% | 42 | PNU | pending | — |
| DiverseVul | 5% | 42 | SSVD | no_teacher_checkpoint | 0 |
| DiverseVul | 10% | 42 | Supervised | pending | — |
| DiverseVul | 10% | 42 | Standard SSL | pending | — |
| DiverseVul | 10% | 42 | LP | pending | — |
| DiverseVul | 10% | 42 | PNU | pending | — |
| DiverseVul | 10% | 42 | SSVD | no_teacher_checkpoint | 0 |
| DiverseVul | 30% | 42 | Supervised | pending | — |
| DiverseVul | 30% | 42 | Standard SSL | pending | — |
| DiverseVul | 30% | 42 | LP | pending | — |
| DiverseVul | 30% | 42 | PNU | pending | — |
| DiverseVul | 30% | 42 | SSVD | no_teacher_checkpoint | 0 |
| DiverseVul | 100% | 42 | Full Supervised | pending | — |
| DiverseVul | 5% | 1234 | Supervised | pending | — |
| DiverseVul | 5% | 1234 | Standard SSL | pending | — |
| DiverseVul | 5% | 1234 | LP | pending | — |
| DiverseVul | 5% | 1234 | PNU | pending | — |
| DiverseVul | 5% | 1234 | SSVD | no_teacher_checkpoint | 0 |
| DiverseVul | 10% | 1234 | Supervised | pending | — |
| DiverseVul | 10% | 1234 | Standard SSL | pending | — |
| DiverseVul | 10% | 1234 | LP | pending | — |
| DiverseVul | 10% | 1234 | PNU | pending | — |
| DiverseVul | 30% | 1234 | Supervised | pending | — |
| DiverseVul | 30% | 1234 | Standard SSL | pending | — |
| DiverseVul | 30% | 1234 | LP | pending | — |
| DiverseVul | 30% | 1234 | PNU | pending | — |
| DiverseVul | 30% | 1234 | SSVD | no_teacher_checkpoint | 0 |
| DiverseVul | 100% | 1234 | Full Supervised | pending | — |
| DiverseVul | 5% | 123456 | Supervised | pending | — |
| DiverseVul | 5% | 123456 | Standard SSL | pending | — |
| DiverseVul | 5% | 123456 | LP | pending | — |
| DiverseVul | 5% | 123456 | PNU | pending | — |
| DiverseVul | 10% | 123456 | Supervised | pending | — |
| DiverseVul | 10% | 123456 | Standard SSL | pending | — |
| DiverseVul | 10% | 123456 | LP | pending | — |
| DiverseVul | 10% | 123456 | PNU | pending | — |
| DiverseVul | 10% | 123456 | SSVD | no_teacher_checkpoint | 0 |
| DiverseVul | 30% | 123456 | Supervised | pending | — |
| DiverseVul | 30% | 123456 | Standard SSL | pending | — |
| DiverseVul | 30% | 123456 | LP | pending | — |
| DiverseVul | 30% | 123456 | PNU | pending | — |
| DiverseVul | 30% | 123456 | SSVD | no_teacher_checkpoint | 0 |
| DiverseVul | 100% | 123456 | Full Supervised | pending | — |

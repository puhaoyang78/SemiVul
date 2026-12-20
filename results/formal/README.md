# 原始 CodeBERT 正式基线

固定训练、验证、测试划分。每个种子复用 10% 的标记编号，5% 按类别抽取其一半，30% 沿用原扩充规则。逐项检查 5% ⊂ 10% ⊂ 30%。全监督使用全部训练标签，每个种子只计算一次。各方法保持原训练预算和选模规则，统一按验证 MCC 选阈值。协议细节见[原始单种子记录](../README.md#正式基线对比原始-codebert种子-42)。

[逐次运行和状态](seed_runs.csv) · [逐种子指标及 ReVeal 去重视图](seed_metrics.csv) · [测试集均值和样本标准差](aggregate.csv)

PILOT 只使用可见正例。SSVD 完整保留官方教师、学生、采样和早停逻辑。无教师检查点时无成绩，未晋级时只报告教师参考。旧短程结果不参与汇总。历史耗时由原计时或文件时间估算，未记录的峰值显存留空。新运行的 peak_mib 为 PyTorch 峰值分配量。

以下命令以 ReVeal 为例，其他数据集只替换名称。按队列运行时每次指定一个比例。

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.run_baseline_benchmarks reveal --arm supervised standard --percent 5 --seed 1234 123456 --no-full
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/tmp/semivul-pilot-ase-runtime python -m scripts.run_formal_pilot reveal --seed 1234 123456 --percent 10 5 30
CUDA_VISIBLE_DEVICES=0 python -m scripts.run_formal_ssvd reveal --seed 1234 123456 --percent 10 5 30
python -m scripts.analyze_formal --partial
```

<!-- formal tables -->

共 117 组，45 组待完成。仅教师的分数单列。缺失的成绩不补零，单种子不计算样本标准差。

| 数据集 | 标记 | 方法 | 有成绩种子数 | MCC | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| ReVeal | 5% | Supervised | 1/3 | 0.1978 | 0.2365 | 0.3739 | 0.1729 | 0.6269 | 0.2046 |
| ReVeal | 5% | Standard SSL | 1/3 | 0.2193 | 0.3020 | 0.1950 | 0.6687 | 0.7365 | 0.2541 |
| ReVeal | 5% | PILOT | 1/3 | 0.2382 | 0.3152 | 0.2049 | 0.6833 | 0.7251 | 0.2516 |
| ReVeal | 5% | SSVD | 1/3 | 0.1363 | 0.2502 | 0.1803 | 0.4083 | 0.6174 | 0.2027 |
| ReVeal | 10% | Supervised | 3/3 | 0.2548 ± 0.0168 | 0.3207 ± 0.0167 | 0.3208 ± 0.1027 | 0.4278 ± 0.2546 | 0.7343 ± 0.0183 | 0.2744 ± 0.0099 |
| ReVeal | 10% | Standard SSL | 3/3 | 0.2470 ± 0.0195 | 0.3227 ± 0.0382 | 0.2979 ± 0.0643 | 0.4153 ± 0.1715 | 0.7281 ± 0.0229 | 0.2749 ± 0.0130 |
| ReVeal | 10% | PILOT | 2/3 | 0.2145 ± 0.0069 | 0.2946 ± 0.0115 | 0.1867 ± 0.0138 | 0.7063 ± 0.0648 | 0.7223 ± 0.0116 | 0.2262 ± 0.0029 |
| ReVeal | 10% | SSVD | 2/3 | 0.2399 ± 0.0247 | 0.3122 ± 0.0070 | 0.3255 ± 0.1191 | 0.3542 ± 0.1532 | 0.6250 ± 0.1383 | 0.2302 ± 0.0270 |
| ReVeal | 30% | Supervised | 3/3 | 0.3281 ± 0.0196 | 0.4000 ± 0.0261 | 0.3170 ± 0.0575 | 0.5736 ± 0.1083 | 0.8051 ± 0.0022 | 0.3471 ± 0.0082 |
| ReVeal | 30% | Standard SSL | 3/3 | 0.3277 ± 0.0199 | 0.4033 ± 0.0185 | 0.3247 ± 0.0419 | 0.5424 ± 0.0470 | 0.8028 ± 0.0038 | 0.3447 ± 0.0049 |
| ReVeal | 30% | PILOT | 1/3 | 0.2548 | 0.3306 | 0.2200 | 0.6646 | 0.7572 | 0.2800 |
| ReVeal | 30% | SSVD | 1/3 | 0.2255 | 0.3032 | 0.3181 | 0.2896 | 0.6259 | 0.2548 |
| ReVeal | 100% | Full Supervised | 3/3 | 0.3417 ± 0.0042 | 0.4078 ± 0.0040 | 0.2971 ± 0.0061 | 0.6507 ± 0.0156 | 0.8103 ± 0.0047 | 0.3625 ± 0.0072 |
| Devign | 5% | Supervised | 1/3 | 0.1403 | 0.1456 | 0.7692 | 0.0804 | 0.5285 | 0.5247 |
| Devign | 5% | Standard SSL | 1/3 | 0.1437 | 0.1920 | 0.7168 | 0.1108 | 0.5438 | 0.5433 |
| Devign | 5% | PILOT | 1/3 | 0.0005 | 0.1045 | 0.4583 | 0.0590 | 0.5035 | 0.4592 |
| Devign | 5% | SSVD | 1/3 | -0.0380 | 0.2349 | 0.4169 | 0.1635 | 0.4776 | 0.4446 |
| Devign | 10% | Supervised | 3/3 | 0.2135 ± 0.0433 | 0.1834 ± 0.0395 | 0.9172 ± 0.0654 | 0.1022 ± 0.0237 | 0.5555 ± 0.0059 | 0.5627 ± 0.0098 |
| Devign | 10% | Standard SSL | 3/3 | 0.2274 ± 0.0444 | 0.1753 ± 0.0530 | 0.9824 ± 0.0153 | 0.0968 ± 0.0315 | 0.5678 ± 0.0037 | 0.5756 ± 0.0122 |
| Devign | 10% | PILOT | 2/3 | 0.0274 ± 0.0049 | 0.4849 ± 0.0371 | 0.4716 ± 0.0050 | 0.5031 ± 0.0847 | 0.5150 ± 0.0099 | 0.4701 ± 0.0055 |
| Devign | 10% | SSVD | 1/3 | 0.1734 | 0.1065 | 0.9844 | 0.0563 | 0.5318 | 0.5429 |
| Devign | 30% | Supervised | 3/3 | 0.2607 ± 0.0025 | 0.2183 ± 0.0054 | 0.9860 ± 0.0137 | 0.1227 ± 0.0036 | 0.5948 ± 0.0118 | 0.6067 ± 0.0139 |
| Devign | 30% | Standard SSL | 3/3 | 0.2681 ± 0.0068 | 0.2263 ± 0.0126 | 0.9911 ± 0.0097 | 0.1278 ± 0.0082 | 0.6028 ± 0.0077 | 0.6161 ± 0.0072 |
| Devign | 30% | PILOT | 1/3 | 0.0540 | 0.1667 | 0.5473 | 0.0983 | 0.5534 | 0.5075 |
| Devign | 30% | SSVD | 0/3 | — | — | — | — | — | — |
| Devign | 30% | SSVD（仅教师） | 1/3 | 0.2581 | 0.2243 | 0.9660 | 0.1269 | 0.5825 | 0.5912 |
| Devign | 100% | Full Supervised | 3/3 | 0.2625 ± 0.0049 | 0.2143 ± 0.0067 | 1.0000 ± 0.0000 | 0.1200 ± 0.0042 | 0.6241 ± 0.0094 | 0.6387 ± 0.0064 |
| DiverseVul | 5% | Supervised | 1/3 | 0.1511 | 0.1882 | 0.1140 | 0.5399 | 0.6991 | 0.1171 |
| DiverseVul | 5% | Standard SSL | 1/3 | 0.1566 | 0.1919 | 0.1163 | 0.5481 | 0.7081 | 0.1240 |
| DiverseVul | 5% | PILOT | 1/3 | 0.1460 | 0.1837 | 0.1104 | 0.5459 | 0.7043 | 0.1112 |
| DiverseVul | 5% | SSVD | 0/3 | — | — | — | — | — | — |
| DiverseVul | 10% | Supervised | 3/3 | 0.1853 ± 0.0087 | 0.2176 ± 0.0080 | 0.1367 ± 0.0067 | 0.5344 ± 0.0228 | 0.7411 ± 0.0068 | 0.1610 ± 0.0047 |
| DiverseVul | 10% | Standard SSL | 3/3 | 0.1811 ± 0.0183 | 0.2163 ± 0.0190 | 0.1380 ± 0.0183 | 0.5144 ± 0.0691 | 0.7396 ± 0.0113 | 0.1537 ± 0.0105 |
| DiverseVul | 10% | PILOT | 1/3 | 0.1536 | 0.1887 | 0.1136 | 0.5568 | 0.7133 | 0.1159 |
| DiverseVul | 10% | SSVD | 0/3 | — | — | — | — | — | — |
| DiverseVul | 30% | Supervised | 3/3 | 0.1864 ± 0.0216 | 0.2219 ± 0.0282 | 0.1450 ± 0.0297 | 0.5113 ± 0.0988 | 0.7382 ± 0.0222 | 0.1537 ± 0.0282 |
| DiverseVul | 30% | Standard SSL | 3/3 | 0.1918 ± 0.0230 | 0.2263 ± 0.0266 | 0.1468 ± 0.0256 | 0.5157 ± 0.0645 | 0.7448 ± 0.0189 | 0.1626 ± 0.0218 |
| DiverseVul | 30% | PILOT | 1/3 | 0.1900 | 0.2274 | 0.1486 | 0.4847 | 0.7518 | 0.1452 |
| DiverseVul | 30% | SSVD | 0/3 | — | — | — | — | — | — |
| DiverseVul | 100% | Full Supervised | 3/3 | 0.2044 ± 0.0066 | 0.2436 ± 0.0084 | 0.1673 ± 0.0152 | 0.4577 ± 0.0556 | 0.7646 ± 0.0049 | 0.1773 ± 0.0068 |

### 未生成学生成绩或尚未完成的组

| 数据集 | 标记 | 种子 | 方法 | 状态 | 学生更新 |
|---|---:|---:|---|---|---:|
| ReVeal | 5% | 1234 | Supervised | pending | — |
| ReVeal | 5% | 1234 | Standard SSL | pending | — |
| ReVeal | 5% | 1234 | PILOT | pending | — |
| ReVeal | 5% | 1234 | SSVD | pending | — |
| ReVeal | 30% | 1234 | PILOT | pending | — |
| ReVeal | 30% | 1234 | SSVD | pending | — |
| ReVeal | 5% | 123456 | Supervised | pending | — |
| ReVeal | 5% | 123456 | Standard SSL | pending | — |
| ReVeal | 5% | 123456 | PILOT | pending | — |
| ReVeal | 5% | 123456 | SSVD | pending | — |
| ReVeal | 10% | 123456 | PILOT | pending | — |
| ReVeal | 10% | 123456 | SSVD | pending | — |
| ReVeal | 30% | 123456 | PILOT | pending | — |
| ReVeal | 30% | 123456 | SSVD | pending | — |
| Devign | 30% | 42 | SSVD | teacher_only/self_training_early_stop | 150 |
| Devign | 5% | 1234 | Supervised | pending | — |
| Devign | 5% | 1234 | Standard SSL | pending | — |
| Devign | 5% | 1234 | PILOT | pending | — |
| Devign | 5% | 1234 | SSVD | pending | — |
| Devign | 10% | 1234 | SSVD | pending | — |
| Devign | 30% | 1234 | PILOT | pending | — |
| Devign | 30% | 1234 | SSVD | pending | — |
| Devign | 5% | 123456 | Supervised | pending | — |
| Devign | 5% | 123456 | Standard SSL | pending | — |
| Devign | 5% | 123456 | PILOT | pending | — |
| Devign | 5% | 123456 | SSVD | pending | — |
| Devign | 10% | 123456 | PILOT | pending | — |
| Devign | 10% | 123456 | SSVD | pending | — |
| Devign | 30% | 123456 | PILOT | pending | — |
| Devign | 30% | 123456 | SSVD | pending | — |
| DiverseVul | 5% | 42 | SSVD | no_teacher_checkpoint | 0 |
| DiverseVul | 10% | 42 | SSVD | no_teacher_checkpoint | 0 |
| DiverseVul | 30% | 42 | SSVD | no_teacher_checkpoint | 0 |
| DiverseVul | 5% | 1234 | Supervised | pending | — |
| DiverseVul | 5% | 1234 | Standard SSL | pending | — |
| DiverseVul | 5% | 1234 | PILOT | pending | — |
| DiverseVul | 5% | 1234 | SSVD | pending | — |
| DiverseVul | 10% | 1234 | PILOT | pending | — |
| DiverseVul | 10% | 1234 | SSVD | pending | — |
| DiverseVul | 30% | 1234 | PILOT | pending | — |
| DiverseVul | 30% | 1234 | SSVD | pending | — |
| DiverseVul | 5% | 123456 | Supervised | pending | — |
| DiverseVul | 5% | 123456 | Standard SSL | pending | — |
| DiverseVul | 5% | 123456 | PILOT | pending | — |
| DiverseVul | 5% | 123456 | SSVD | pending | — |
| DiverseVul | 10% | 123456 | PILOT | pending | — |
| DiverseVul | 10% | 123456 | SSVD | pending | — |
| DiverseVul | 30% | 123456 | PILOT | pending | — |
| DiverseVul | 30% | 123456 | SSVD | pending | — |

# CFKD（Cross-Fitted Knowledge Distillation）

CFKD 在 ReVeal、Devign、DiverseVul 的固定划分上使用 10% 标注，种子为 42、1234、123456。每个种子沿用正式统一基线的标记函数编号。A 折按已有的 nested_half 规则从 10% 标记中逐类抽取一半，B 折取其余标记函数。原生 CodeBERT 输入 512 token，使用 BF16、AdamW、学习率 2e-5、权重衰减 0.01、10% 预热和梯度裁剪 1。

两个编码器分别接受自身训练折的真实标签监督，每步各抽 8 个正例和 8 个负例。保留旧 A 折训练的匹配前向设置，其中额外的未标记输入不进入损失。B 折沿用普通 PN 训练。共享头在两折的全部折外 CLS 表征上学习，正负样本各抽 16 个，使用真实类别先验加权。编码器及共享头的训练更新数为 ReVeal 359、Devign 359、DiverseVul 2,443。

第一阶段从原始 CodeBERT 初始化单学生，冻结共享分类头，在标记代码上忽略标签。学生同时学习双分支平均预测概率的 KL 和共享头 dense+tanh 层平均表征的 MSE。第二阶段以验证 PR-AUC 最优的单学生为起点。它生成整套未标记代码的固定概率，供学生进行自蒸馏。标记代码上的 KL 和 MSE 约束保留。默认每次更新使用 32 条标记代码和 32 条未标记代码，各损失权重为 1，KL 温度为 1。半监督阶段使用原局部长度分桶顺序。第二阶段继续冻结共享头，最终只有一套编码器和分类头参与推理。

两个蒸馏阶段各使用相当于完整 U 一轮的更新数，即 461、551、7,328。四个保存阶段为 25%、50%、75%、100%。检查点按验证 PR-AUC 选择，同分取较早的阶段。分类阈值按同一检查点的验证 MCC 最大值确定，直接用于测试。种子 42 的 CFKD 和 Before SSL 检查点已通过协议核验，复用历史训练和测试结果。

## 消融

| 方法 | 变化 |
|---|---|
| CFKD | 完整交叉拟合、联合蒸馏和未标记自蒸馏 |
| w/o Cross-Fitting | 共享头使用编码器对自身监督折提取的 CLS 表征。重训共享头和两个后续蒸馏阶段 |
| w/o Feature Distillation | 两个蒸馏阶段均移除 MSE。保留标记代码和未标记代码上的相应概率 KL |
| w/o Unlabeled Data | 从同一 Before SSL 初始化。半监督预算内只训练标记代码 KL 和 MSE |
| w/o Labeled Retention | 从同一 Before SSL 初始化。半监督预算内只训练未标记自蒸馏 KL |
| Before SSL | 直接评估同一个半监督阶段初始化模型 |

各续训消融匹配更新次数、优化器和学习率调度。w/o Unlabeled Data 的标记代码批次与 CFKD 相同，w/o Labeled Retention 的未标记代码批次与 CFKD 相同。由于移除了对应前向和损失，计算量随实际输入变化。CFKD 与 w/o Unlabeled Data 的配对差值衡量固定更新预算下增加未标记代码的贡献。与 Before SSL 的差值同时包含续训带来的变化。

## 复现

从仓库根目录运行以下命令。数据路径、CodeBERT 路径和划分沿用已归档的统一基线。种子 42 另外读取原交叉拟合检查点、共享分类头和未标记预测缓存，路径见各组配置及 `final.json` 的 `reused_from` 字段。

~~~bash
python -u -m scripts.run_cfkd reveal devign diversevul --seed 42 1234 123456
python -u -m scripts.run_cfkd reveal devign diversevul --seed 42 1234 123456 --evaluate
python -m scripts.summarize_cfkd
~~~

可用 --methods 按组分配设备。相同配置可复用已完成阶段、目标缓存和检查点。通过每组 final.json 的 checkpoint 字段定位单模型，用原有 CodeBERT 预测入口加载。

~~~bash
python -m scripts.run_crossfit_ssl predict --checkpoint "$CFKD_CHECKPOINT" --code-file "$SOURCE_FILE"
~~~

[逐种子验证与测试](metrics.csv) · [均值与样本标准差](aggregate.csv) · [配对消融](paired_differences.csv) · [已有基线逐种子测试](baseline_tests.csv) · [已有基线汇总](baseline_aggregate.csv)

## 消融结论

- **交叉拟合。** 完整组在九个配对种子的测试 PR-AUC 和 ROC-AUC 上均优于同折分类头对照。三个数据集的平均测试 PR-AUC 分别提高 0.02062、0.01281、0.02399。共享头是两组的主要干预位置，两阶段训练预算一致。在现有设置下，使用折外表征训练共享分类头有最稳定的支持。
- **表征蒸馏。** 保留 MSE 相对只蒸馏预测概率的测试 PR-AUC 平均变化为 +0.00444、−0.00101、−0.00089。ReVeal 的平均收益主要来自种子 42 的 +0.03101，另外两个种子下降。DiverseVul 的三个种子均有小幅下降。现有证据支持保留完整历史配置作为正式对照，表征 MSE 的独立收益尚未跨种子复现。
- **未标记代码。** 相对从同一检查点出发、以同一标记序列训练同样步数的对照，加入未标记自蒸馏使 ReVeal 测试 PR-AUC 平均提高 0.00616（2/3 个种子），Devign 下降 0.00284，DiverseVul 变化 +0.00008。固定末步和各自最佳阶段的验证 PR-AUC 差值方向相同。Devign 的验证 PR-AUC 和测试 MCC 在三个种子均提高，但测试 ROC-AUC 在三个种子均下降。控制更新次数后，未标记分支的收益随数据集和评价指标变化。
- **标记知识保持。** 相对只在未标记代码上自蒸馏，保留标记蒸馏使 ReVeal 的测试 PR-AUC 平均提高 0.00722（2/3），Devign 平均下降 0.00528（0/3），DiverseVul 平均提高 0.00065（1/3）。相对 Before SSL，完整半监督阶段的平均测试 PR-AUC 差值为 +0.00765、−0.00311、+0.00021。这个阶段对照包含续训的影响，未标记代码的贡献由同预算对照估计。
- **种子波动。** Devign 的种子 123456 在共享头双教师的验证 PR-AUC 上为 0.5151，其余两种子为 0.5672 和 0.5730。Before SSL 延续了这一差距。结果表明该波动在半监督阶段之前已经出现，现有对照无法进一步归因于标记样本构成或编码器优化。
- **已有基线。** CFKD 的平均测试 PR-AUC 在三个数据集均高于存档的三种子统一基线。各数据集最强统一基线分别为 Standard SSL、Standard SSL 和 Supervised，差值为 +0.03223、+0.00815、+0.00315。这个比较沿用数据划分、10% 标记集和测试口径。训练预算随方法而异，PILOT 只使用可见正标签。后续正式复现和 MLM+PNU 的种子 42 结果单列。

## 三种子结果

均值和标准差按种子汇总，标准差采用样本标准差。测试使用验证 PR-AUC 选定的检查点及其验证 MCC 阈值。

| 数据集 | 方法 | 验证 PR-AUC | 测试 PR-AUC | 测试 ROC-AUC | 测试 MCC |
|---|---|---:|---:|---:|---:|
| ReVeal | CFKD | 0.2652 ± 0.0099 | 0.3072 ± 0.0077 | 0.7680 ± 0.0077 | 0.2944 ± 0.0217 |
| ReVeal | w/o Cross-Fitting | 0.2463 ± 0.0127 | 0.2866 ± 0.0088 | 0.7437 ± 0.0199 | 0.2782 ± 0.0369 |
| ReVeal | w/o Feature Distillation | 0.2630 ± 0.0159 | 0.3027 ± 0.0210 | 0.7671 ± 0.0071 | 0.2860 ± 0.0104 |
| ReVeal | w/o Unlabeled Data | 0.2610 ± 0.0048 | 0.3010 ± 0.0016 | 0.7642 ± 0.0115 | 0.2873 ± 0.0171 |
| ReVeal | w/o Labeled Retention | 0.2678 ± 0.0021 | 0.3000 ± 0.0042 | 0.7647 ± 0.0118 | 0.2821 ± 0.0131 |
| ReVeal | Before SSL | 0.2664 ± 0.0033 | 0.2995 ± 0.0053 | 0.7649 ± 0.0094 | 0.2869 ± 0.0124 |
| Devign | CFKD | 0.5628 ± 0.0410 | 0.5837 ± 0.0089 | 0.5745 ± 0.0029 | 0.2353 ± 0.0335 |
| Devign | w/o Cross-Fitting | 0.5675 ± 0.0286 | 0.5709 ± 0.0065 | 0.5637 ± 0.0033 | 0.2070 ± 0.0170 |
| Devign | w/o Feature Distillation | 0.5628 ± 0.0316 | 0.5847 ± 0.0070 | 0.5768 ± 0.0049 | 0.2263 ± 0.0389 |
| Devign | w/o Unlabeled Data | 0.5570 ± 0.0391 | 0.5866 ± 0.0068 | 0.5790 ± 0.0054 | 0.2208 ± 0.0451 |
| Devign | w/o Labeled Retention | 0.5627 ± 0.0416 | 0.5890 ± 0.0099 | 0.5785 ± 0.0033 | 0.2340 ± 0.0332 |
| Devign | Before SSL | 0.5550 ± 0.0421 | 0.5869 ± 0.0090 | 0.5796 ± 0.0059 | 0.2199 ± 0.0497 |
| DiverseVul | CFKD | 0.1672 ± 0.0021 | 0.1641 ± 0.0061 | 0.7413 ± 0.0100 | 0.1840 ± 0.0114 |
| DiverseVul | w/o Cross-Fitting | 0.1389 ± 0.0018 | 0.1401 ± 0.0081 | 0.6923 ± 0.0236 | 0.1514 ± 0.0207 |
| DiverseVul | w/o Feature Distillation | 0.1676 ± 0.0027 | 0.1650 ± 0.0058 | 0.7457 ± 0.0084 | 0.1876 ± 0.0049 |
| DiverseVul | w/o Unlabeled Data | 0.1698 ± 0.0023 | 0.1640 ± 0.0038 | 0.7425 ± 0.0085 | 0.1843 ± 0.0115 |
| DiverseVul | w/o Labeled Retention | 0.1671 ± 0.0027 | 0.1635 ± 0.0040 | 0.7380 ± 0.0098 | 0.1813 ± 0.0056 |
| DiverseVul | Before SSL | 0.1675 ± 0.0008 | 0.1639 ± 0.0040 | 0.7410 ± 0.0085 | 0.1864 ± 0.0090 |

所有六项指标见 [三种子汇总](aggregate.csv)。

### 配对消融

下表为 CFKD 减对应消融的测试 PR-AUC。括号内为三个配对种子中差值为正的个数。

| 对照 | ReVeal | Devign | DiverseVul |
|---|---:|---:|---:|
| w/o Cross-Fitting | +0.02062（3/3） | +0.01281（3/3） | +0.02399（3/3） |
| w/o Feature Distillation | +0.00444（1/3） | -0.00101（1/3） | -0.00089（0/3） |
| w/o Unlabeled Data | +0.00616（2/3） | -0.00284（1/3） | +0.00008（1/3） |
| w/o Labeled Retention | +0.00722（2/3） | -0.00528（0/3） | +0.00065（1/3） |
| Before SSL | +0.00765（2/3） | -0.00311（0/3） | +0.00021（1/3） |

在固定为 100% 更新进度的验证检查点上，CFKD 相对 w/o Unlabeled Data 的平均 PR-AUC 差值依数据集顺序为 +0.00287、+0.00615、-0.00278。两个方法的更新数和标记样本序列相同。

### 已有测试基线

三个种子的历史统一基线使用同一协议版本。种子 42 的后续正式复现及 MLM+PNU 单独统计。
PILOT 的可见标签只有正类。DiverseVul 10% 的正式 SSVD 缺少可用教师，历史统一版预测独立列出。

| 数据集 | 方法 | 协议 | 可用种子 | 测试 PR-AUC | 测试 MCC |
|---|---|---|---:|---:|---:|
| ReVeal | CFKD | CFKD | 3 | 0.3072 ± 0.0077 | 0.2944 ± 0.0217 |
| Devign | CFKD | CFKD | 3 | 0.5837 ± 0.0089 | 0.2353 ± 0.0335 |
| DiverseVul | CFKD | CFKD | 3 | 0.1641 ± 0.0061 | 0.1840 ± 0.0114 |
| ReVeal | Supervised | archived unified CodeBERT | 3 | 0.2744 ± 0.0099 | 0.2548 ± 0.0168 |
| ReVeal | Standard SSL | archived unified CodeBERT | 3 | 0.2749 ± 0.0130 | 0.2470 ± 0.0195 |
| ReVeal | PILOT | archived unified CodeBERT | 3 | 0.2058 ± 0.0334 | 0.2104 ± 0.0158 |
| ReVeal | SSVD | archived unified CodeBERT | 3 | 0.2178 ± 0.0120 | 0.2069 ± 0.0140 |
| Devign | Supervised | archived unified CodeBERT | 3 | 0.5627 ± 0.0098 | 0.2135 ± 0.0433 |
| Devign | Standard SSL | archived unified CodeBERT | 3 | 0.5756 ± 0.0122 | 0.2274 ± 0.0444 |
| Devign | PILOT | archived unified CodeBERT | 3 | 0.4597 ± 0.0042 | 0.0192 ± 0.0268 |
| Devign | SSVD | archived unified CodeBERT | 3 | 0.4728 ± 0.0203 | 0.0488 ± 0.0253 |
| DiverseVul | Supervised | archived unified CodeBERT | 3 | 0.1610 ± 0.0047 | 0.1853 ± 0.0087 |
| DiverseVul | Standard SSL | archived unified CodeBERT | 3 | 0.1537 ± 0.0105 | 0.1811 ± 0.0183 |
| DiverseVul | PILOT | archived unified CodeBERT | 3 | 0.0860 ± 0.0089 | 0.1229 ± 0.0210 |
| DiverseVul | SSVD | archived unified CodeBERT | 3 | 0.1468 ± 0.0121 | 0.1763 ± 0.0053 |
| ReVeal | Supervised | formal CodeBERT | 1 | 0.2637 | 0.2456 |
| ReVeal | Standard SSL | formal CodeBERT | 1 | 0.2602 | 0.2251 |
| ReVeal | PILOT | formal CodeBERT | 1 | 0.2282 | 0.2193 |
| ReVeal | SSVD | formal CodeBERT | 1 | 0.2111 | 0.2574 |
| ReVeal | MLM → PNU | all-train MLM 1000 updates | 1 | 0.2553 | 0.2365 |
| Devign | Supervised | formal CodeBERT | 1 | 0.5708 | 0.2097 |
| Devign | Standard SSL | formal CodeBERT | 1 | 0.5858 | 0.2382 |
| Devign | PILOT | formal CodeBERT | 1 | 0.4661 | 0.0239 |
| Devign | SSVD | formal CodeBERT | 1 | 0.5429 | 0.1734 |
| Devign | MLM → PNU | all-train MLM 1000 updates | 1 | 0.5845 | 0.2351 |
| DiverseVul | Supervised | formal CodeBERT | 1 | 0.1621 | 0.1783 |
| DiverseVul | Standard SSL | formal CodeBERT | 1 | 0.1464 | 0.1776 |
| DiverseVul | PILOT | formal CodeBERT | 1 | 0.1159 | 0.1536 |
| DiverseVul | SSVD | formal CodeBERT | 0 | — | — |
| DiverseVul | MLM → PNU | all-train MLM 1000 updates | 1 | 0.1279 | 0.1450 |

更多指标与原始归档路径见 [已有基线测试](baseline_tests.csv)。

# 交叉拟合教师和 10% 全标记教师的互补性

同一批可见标签可以训练两种教师。交叉拟合将两个编码器各自没见过标签的函数表征用于学习共享分类头。普通监督让一个编码器和独立分类头共同学习全部可见正负例。实验先检查两种训练方式的错误是否互补，再检查把两类概率一起传给单模型时，未标记代码是否有独立贡献。

## 教师与判定条件

复用 [CFKD](../cfkd/README.md) 的数据、原始 CodeBERT、512 token、10% 标记编号和 A/B 两折。三个划分种子为 42、1234、123456。没有额外 MLM、额外标签或按数据集调权。

- EA、EB 表示两个原始编码器接同一冻结共享头 H。H 用 EA(B) 和 EB(A) 学习。CF 是两路概率的算术均值。用验证 CLS 重算两路输出并逐元素核对归档均值，同时核对 H 与 Before SSL 的分类头权重。L 上的两路平均仅用于蒸馏，包含同折预测。
- Full 指普通 BCE 教师。按源行号和标签核对全部 10% 标记样本，复用统一基线指向的原始 teacher_BCE，独立分类头随编码器端到端更新。未使用监督续训模型或 100% 标签。CF 和 Full 都用原协议固定末步教师。Full 在 ReVeal、Devign 为 359 步，每步 16 条，在 DiverseVul 为 2443 步，每步 32 条。AdamW 学习率 2e-5，权重衰减 0.01，10% 线性预热后线性衰减，梯度裁剪 1，BF16。
- 固定每个种子的所有标记编号，用相同 BCE 训练程序将随机种子分别加 1、加 2，得到 Alt1、Alt2。Mix = 0.5 CF + 0.5 Full，Homo = 0.5 Full + 0.25 Alt1 + 0.25 Alt2。两者底层均有三个编码器，权重相同。Homo2 = 0.5 Full + 0.5 Alt1，另对照两个直接预测源。教师的训练样本分配、分类头和总训练成本仍有差别。
- 旧版普通监督评估将验证和测试输入合并后按长度组批。BF16 对组批敏感。本轮只对验证集独立推理，三名普通教师使用相同组批，原 Full 两次重载的概率须逐项相同。各目录 replay.json 记录与旧表验证部分的差别。Before SSL 和 CFKD 读取原验证 PR-AUC 最优的单模型，对照归档阈值、验证概率和重载结果。
- 验证集 PR-AUC 用项目梯形积分。各模型分别以验证 MCC 最大值确定阈值。先完成三数据集、三种子全部教师诊断，再看 Mix 减 CF 的配对验证 PR-AUC。至少两个数据集三种子均值严格为正，且三个数据集等权均值严格为正，才允许学生训练。判定使用未舍入数值。

## 诊断口径

[逐种子六指标](teacher_metrics.csv) · [均值与样本标准差](teacher_aggregate.csv) · [Mix 减各对照](teacher_paired.csv) · [配对增量汇总](teacher_contrasts.csv) · [新增教师训练用量](teacher_usage.csv)

- [预测相关性](correlation.csv)和[汇总](correlation_aggregate.csv)给出 Pearson、Spearman。比较 EA 与 EB、Full 与 Alt1、CF 与 Full，对应的实际融合分别是 CF、Homo2、Mix。
- [分类重叠](correctness.csv)和[汇总](correctness_aggregate.csv)按真实正负类别分别统计。a_only、b_only、both_right、both_wrong 的分母均为该类全部样本。n_fused_correct 给出融合后在各子集内判对的数量。oracle_accuracy 假设逐样本都能选到正确一方。
- [异类排序](ranking.csv)和[汇总](ranking_aggregate.csv)覆盖验证集所有正负样本对，列出双方正确、同分、错误的九格计数。同分对 AUC 贡献 0.5。oracle_auc 逐对取更高得分，可能无法用单一排序实现。actual_gain_vs_a 才是融合相对第一方的实际 ROC-AUC 增量。
- [固定审查量](review.csv)和[汇总](review_aggregate.csv)在每种方法前 50、100、200 条中统计独有、共同和实际融合找回的正例。同分按种子生成的公共随机次序处理。两份列表的并集可能超过预算，不能当作相同预算下的可实现收益。
- 各表均逐数据集对三个种子取算术均值和样本标准差。配对差值先在同一数据集、同一标记划分内相减，再汇总。

## 运行

从仓库根目录在 vul-detect 环境运行。只指定一张空闲卡。可用 `--datasets` 指定数据集，已有完成记录的任务直接复用。仅全量教师汇总产生判定文件。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python -u -m scripts.run_crossfit_mix --teachers
python -m scripts.summarize_crossfit_mix --teachers
```

## 教师验证结果

下表为三种子验证 PR-AUC。完整判定须等待三套数据全部完成。

| 数据集 | CF | Full | Homo | Mix | Mix − CF | Mix − Full | Mix − Homo | Before SSL | CFKD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ReVeal | 0.23083 | 0.24423 | 0.24665 | 0.24602 | +0.01518 | +0.00179 | −0.00064 | 0.26644 | 0.26520 |
| Devign | 0.55147 | 0.56338 | 0.57144 | 0.56299 | +0.01151 | −0.00039 | −0.00845 | 0.55501 | 0.56282 |

ReVeal 的正例中，平均有 12.62% 仅 CF 判对、11.11% 仅 Full 判对，29.57% 两者均错。异类对逐对择优的理论 ROC-AUC 为 0.84606，实际从 CF 的 0.75818 提高到 0.77479。审查前 200 条时，两个教师平均分别独有 16.67 和 22.67 个正例，Mix 平均找回 59.67 个，少于 Full 的 60.33 个。Mix 的验证 PR-AUC 高于两个单独预测源，未超过同类型集成。

Devign 两名教师的验证 MCC 最优阈值都倾向判负，平均共同漏掉 90.91% 的正例。分别审查前 200 条时，CF、Full 平均独有 35.33、43.33 个正例，但融合找回 143.33 个，少于 Full 的 146.33 个。逐对择优的 ROC-AUC 为 0.66361，Mix 实际为 0.55646，Full 已达到 0.55645。Mix 的 PR-AUC 相比 CF 提高，仍低于 Full 和 Homo。

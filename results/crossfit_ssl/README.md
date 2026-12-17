# 交叉拟合的单模型半监督实验

使用 ReVeal、Devign、DiverseVul，种子 42，原有 A/B 两折与 10% 标记预算。输入为 CodeBERT 的 512 token，优化沿用 AdamW、`2e-5` 学习率、10% 预热、BF16 和类别先验加权。训练和报告使用原训练与验证划分。验证 PR-AUC 最大的阶段用于选择模型，同分选择较早阶段。阈值按验证 MCC 最大化确定。

## 判别知识蒸馏

EA 和 EB 保持冻结。原始 CLS 上训练的共享头 H 复现 [crossfit_probe](../crossfit_probe/README.md) 的 pooled CLS 结果，并保存用于学生训练。学生从原始 CodeBERT 初始化，只更新全部编码器参数。H 在学生侧冻结并关闭 Dropout。H 的 dense+tanh 以及最终输出分别用于 MSE 和温度 1 的 KL。两项梯度均以学生 CLS 为测量位置。

| 组别 | 定义 |
|---|---|
| A0 | 既有 10% 端到端 PN |
| A1 | 既有 10% 冻结 CodeBERT 分类头 |
| A2 | 既有独立分类头交叉集成 |
| A3 | 共享头交叉集成，重训并逐样本校验 |
| A4 | EA、EB 对应编码器参数等权平均，加共享头 |
| A5 | 完整 U 上的 KL 蒸馏 |
| A6 | 完整 U 上的判别表征 MSE 蒸馏 |
| A7 | 完整 U 上的 KL + MSE |
| A8 | 在 L 上忽略标签的同预算 KL + MSE |

A0–A3 保留上一轮的解读预算。A5–A8 每步 32 个函数，更新次数统一为 `ceil(|U|/32)`。A5–A7 遍历同一个随机置换，末尾用置换开头补齐一批。A8 在 L 上无放回循环抽取等量函数。两组教师目标均从归档 CLS 生成，学生对代码原文反传。按阶段保存与教师的概率相关、KL 及判别表征 MSE。A3、A4 和学生均在同一验证子集测量单函数平均推理耗时。

推理基准对 A3 分别调用两次 CodeBERT，每个模型对象持有一份相同的 H。按测量对象合计为 249,294,340 个参数，H 只计一次时为 248,702,210 个。单模型为 124,647,170 个参数。

共享头的最后投影是仿射变换。将平均表征投影后取概率，数学上会得到平均 logit 的概率；概率教师直接平均两路概率。在三个验证集上，两种目标的平均绝对概率差依次为 0.00270、0.00101、0.00204。因此可以分开比较 KL 与 MSE 的效果，但这里的目标值差异本身很小。

## 预测辅助风险

原生 TA/TB 使用归档 EA/EB 检查点中的原始分类头。EA 曾在匹配批次上前向未标记代码，PN 梯度仅来自 A。EB 的监督更新仅使用 B。A 的折外输出由 TB 计算，B 的折外输出由 TA 计算，U 取两路平均。B6 在每个未被其编码器监督的标记折内再分两个子折，同折内使用对侧子折的头预测。U 使用四个头的平均概率。

折外隔离按原数据划分的源记录核对。[既有审计](../label_reuse_probe/README.md)记录 ReVeal 和 DiverseVul 的 B 中分别有 12 条和 36 条与 A 的 512-token 输入相同。保留指定 A/B 意味着这部分内容相同的记录仍可能共享标签相关信号。

| 组别 | 定义 |
|---|---|
| B0 | 匹配更新步数的 PN |
| B1 | 匹配更新步数的 PNU，沿用历史验证选定分支及截断 |
| B2 | 监督 BCE + 0.5 × U 软标签 BCE |
| B3 | 训练内预测校正，权重 0.5 |
| B4 | 严格折外预测校正，权重 0.5 |
| B5 | 严格折外校正加在线辅助权重 |
| B6 | 增强折外预测校正，权重 0.5 |

B0–B6 共享每步 8 正、8 负的标记序列和更新次数。需要 U 的各组共享 32 个未标记样本的批次序列。监督损失与校正损失复用同一标记前向和类别权重。B5 使用分类头最后一层的解析梯度，按前几批的中心化 EMA `Cov(g,d)` 与 `Var(d)` 计算本批权重。EMA 衰减为 0.95，代数稳定常数为 `1e-12`。前两批固定 0.5，等有两个历史观测后启用估计。预测校正不截断。训练记录负目标、极端 logit、梯度范数和辅助梯度比例。这个代理与 NeurIPS 论文的一维在线学习算法不同，分折构造也不以统计置信区间为目标。[Prediction-Powered Semi-Supervised Learning with Online Power Tuning](https://proceedings.neurips.cc/paper_files/paper/2025/hash/9cc0e5d8a29b755ef6e52a3b5322feb5-Abstract-Conference.html) · [Cross-Prediction-Powered Inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC11009639/)

## 运行与加载

从仓库根目录运行。需要本地 CodeBERT、A/B 标记归档、EA/EB 和上一轮的 `crossfit_probe` 与 `crossfit_risk` 缓存。每个方向可独立启动，启动相同命令可从已有状态继续。发布结果只包含指标、配置和分析，模型、缓存及逐样本预测保留在本地。

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_crossfit_ssl distill reveal devign diversevul
CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_crossfit_ssl risk reveal devign diversevul
python -m scripts.summarize_crossfit_ssl
```

训练保存 25%、50%、75%、100% 的可独立加载 CodeBERT 检查点。`final.json` 中的 `checkpoint` 指向选定模型。加载只需要该检查点和待评价的源函数。

```bash
python -m scripts.run_crossfit_ssl predict --device cpu --checkpoint "$SEMIVUL_CHECKPOINT" --code-file "$SEMIVUL_FUNCTION"
```

[结果汇总](summary.md) · [蒸馏与风险训练入口](../../scripts/run_crossfit_ssl.py)

## 蒸馏方向结果

三套数据的 27 个蒸馏方向组别均已验收。概率蒸馏 A5 在 ReVeal、Devign、DiverseVul 的验证 PR-AUC 分别为 0.25254、0.57279、0.16171。相比共享头教师 A3 分别提高 0.00901、0.00583、0.00739，也全部高于直接参数平均 A4。纯表征蒸馏 A6 仅在 DiverseVul 略高于 A5。联合蒸馏 A7 全部高于 A4，但与 A5 的差值方向不一致。

同预算的 A7 减 A8 在三套数据上分别为 −0.02144、+0.00089 和 −0.00387。这个受控对照没有发现完整 U 相对于重复使用标记代码的稳定收益。证据支持将多个教师的预测能力迁移到单个编码器。它对额外未标记语料的独立贡献支持不足。A5 的本机验证子集耗时为 1.84–2.01 毫秒／函数，教师集成为 3.72–3.75 毫秒／函数。

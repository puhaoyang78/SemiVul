# 正式比较方法

各方法共享 [固定划分](../splits/) 和标记预算。CrossVul 训练程序不导入下列半监督入口。正式基线保留各自的训练、选样和选模规则。最后统一用验证集最大 MCC 确定分类阈值。

## 原始代码和环境

在 CrossVul 环境安装基线附加包。PILOT 依赖原版 Transformers AdamW，单独准备依赖目录，避免改变主方法与 SSVD 的环境。以下命令在仓库根目录执行。

```bash
python -m pip install -r baselines/requirements.txt
git clone https://github.com/Eshe0922/PILOT.git baselines/PILOT
git -C baselines/PILOT checkout --detach b4202dc5cef101a0301d2ffa6b34f7ed4f46d3fb
git clone https://github.com/GuanchengLin/SSVD.git baselines/SSVD
git -C baselines/SSVD checkout --detach fbb437e7203c7c216189a2506795c4560d48f5cc
export PILOT_RUNTIME=/tmp/semivul-pilot-ase-runtime
python -m pip install --target "$PILOT_RUNTIME" --no-deps transformers==4.30.2 tokenizers==0.13.3 pytorch-metric-learning==2.2.0
```

## 训练

在原 Standard SSL 和 Supervised 训练目录完整的环境中，先执行下列命令。初次扫描把缺少新选模记录的组标为待完成。队列只在空闲 GPU 上分派任务，独占任务锁，逐组串行验证并更新结果。维护者加 `--publish` 可逐组提交并核对远端。队列结束后完整复核原始划分、候选和已选预测。

```bash
python -m tests.test_formal_codebert
python -m scripts.analyze_formal --partial
python -u -m scripts.run_paper_queue --baselines-only
```

可在一张空闲卡上独立运行一个划分。PNU、LP、Supervised、Standard SSL 分别使用 `pnu`、`lp`、`supervised`、`standard`，支持 5%、10%、30%。`full` 只接受 100%。

```bash
export CUDA_VISIBLE_DEVICES=1
python -u -m scripts.run_formal_codebert reveal --percent 10 --seed 42 --method pnu
python -u -m scripts.run_formal_codebert reveal --percent 10 --seed 42 --method lp
python -u -m scripts.run_formal_codebert reveal --percent 100 --seed 42 --method full
PYTHONPATH="$PILOT_RUNTIME" python -u -m scripts.run_formal_pilot reveal --percent 5 --seed 1234
python -u -m scripts.run_formal_ssvd reveal --percent 5 --seed 1234
python -m scripts.analyze_formal --partial
python -m scripts.summarize
```

### 验证选模

除 PILOT、SSVD 外，按下表固定验证次数。取验证 PR-AUC 最大者，同分取最早，再用该模型的验证 MCC 最大阈值评价独立测试集。验证期间保存、恢复模型模式和随机数状态。训练不因中间结果提前停止。各候选的验证指标与逐样本概率在方法目录下的 `validation.json` 和 `candidates.csv` 中，入选信息、成本、测试结果分别见 `usage.json`、`final.json` 和 `final_predictions.csv`。

| 方法 | 候选 |
|---|---|
| Supervised、Standard SSL、LP | 初始监督教师、第 1、2、3 轮结束 |
| PNU、VulFold（仓库名 CrossVul） | 总步数的 25%、50%、75%、100%，向上取整 |
| Full Supervised | 第 1 至第 5 轮结束 |

- **Supervised 与 Standard SSL** 共用初始标记 BCE 教师，含原配置中的 `archived_teacher`。小数据集每批 16 条，DiverseVul 每批 32 条。教师至少训练 359 或 2443 步并覆盖一轮标记数据，随后三轮每轮 256 步。Supervised 使用原标记集，Standard SSL 每轮从 2048 条候选中取置信度至少 0.70 的至多 512 条，联合真实标签训练。原训练入口为 `scripts.run_baseline_benchmarks`。重选只读四个已有权重。原训练时间从[既有记录](../results/formal/previous.csv)读取，不从当前文件时间戳重新估计。
- **PNU** 借鉴 [Sakai 等](https://proceedings.mlr.press/v70/sakai17a.html) 和 [Kiryo 等](https://arxiv.org/abs/1703.00593)，复用历史 CodeBERT 的 nnNU 分支。每批 8P、8N、16U，先验 π 只取可见正例比例。正类损失为 softplus(−s)，负类损失为 softplus(s)，s 为正负 logit 差。PN 是两类条件损失的先验加权和。nnNU 是负类监督项加 max(0, U 上的正类损失均值 − (1−π) × N 上的正类损失均值)。两项风险等权。ReVeal、Devign、DiverseVul 分别更新 359、359、2443 步。没有 MLM、交叉拟合或蒸馏。
- **LP** 采用 [Iscen 等的算法 1](https://openaccess.thecvf.com/content_CVPR_2019/papers/Iscen_Label_Propagation_for_Deep_Semi-Supervised_Learning_CVPR_2019_paper.pdf#page=4)。从同一初始监督教师开始。每轮仅为训练集提取最后一层 CLS 并做 L2 归一化，分块精确搜索 50 个非自身近邻。正余弦相似度取三次方，以 A + Aᵀ 对称化并按度对称归一化为 W。以可见标签独热编码为 Y，其余行置零，用至多 20 次共轭梯度迭代解 (I − 0.99W)Z = Y。逐行归一化非负分数后取最大类。置信度为 1 − H/log 2，按最大值归一化，真实标记置信度固定为 1。类别权重按真实标记和伪标签合计频数取倒数，归一至两类均值为 1。无传播信号的未标记样本权重为零，不计入类别频数。每批一半真实标记、一半未标记，使用两种权重的乘积加权交叉熵。每轮 256 步，三轮重新建图并按 Standard SSL 重置优化器和调度器。
- **Full Supervised** 从原始 CodeBERT 开始，每轮打乱后按长度分桶，最后一批保留，每个训练样本每轮恰好出现一次。AdamW 和线性学习率调度器跨五轮连续运行，前 10% 预热。旧单轮结果仅供核对。
- 新训练均使用原始 CodeBERT 或指定的监督教师、512 token、BF16、AdamW、学习率 2e-5、权重衰减 0.01、梯度裁剪 1.0。LP 与全监督批量沿用普通监督。权重不纳入 Git。
- **PILOT** 只接收可见正例，其他训练记录都不提供真实标签。遵循发布实现的初训、可靠负例识别、重训、最多五轮扩张及最终混合对比学习，三个完整训练阶段各五轮。原验证选模逻辑保留。输入按官方方式规范化空白。适配器处理指定 GPU、单样本维度、空正例列表、原始行号记录和固定验证输入，移除训练中的测试调用。
- **SSVD** 使用 LineVul 文本实现。教师以 CE 训练，学生保留原 NRCE、辅助真实监督及三元组损失。IG_class 在 8000 条候选池上做 20 次 MC dropout，按类抽取 25%，最多 15 轮。保留官方 f1acc 停止和晋级规则。仅教师、无学生更新、采样缺类或无教师检查点分别记录。缺少有效教师时不给成绩，教师分数不并入学生均值。

现有结果从保存的预测和正式配置核对。完整训练档案的检查入口为 `scripts.analyze_formal`，它需要本地训练权重和分轮选样文件。发布的逐样本预测和汇总可以在没有权重的情况下使用。正式结果见[基线记录](../results/formal/README.md)。

## 推理成本

新选模任务在首次独立测试时同步计时。下列命令只补充未计时的原协议基线，逐个加载已选检查点，预热一批后计时整个测试集的前向和概率收集，不计加载与分词。使用原方法的精度、批量和填充方式。计时结果写入 `results/formal/inference.csv`，已计时的检查点会跳过。缺少有效检查点时不计时。可用 `--seed 42` 指定种子。

```bash
export CUDA_VISIBLE_DEVICES=1
python -m scripts.measure_baselines codebert
PYTHONPATH="$PILOT_RUNTIME" python -m scripts.measure_baselines pilot
python -m scripts.measure_baselines ssvd
python -m scripts.summarize
```

部分归档的普通基线曾将验证和测试合并按长度组批。单独计时测试集可能改变 BF16 的舍入，表中同时记录与归档概率的平均和最大绝对差。主表始终采用原选模记录及对应的逐样本预测。不同精度和批量的耗时反映各自实际实现。

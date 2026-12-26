# CrossVul

VulFold 在代码和结果表中沿用 CrossVul 名称。当前实验统一按样本量计算更新预算，进度见[独立测试主表](results/README.md)。

CrossVul 研究如何在标注有限时训练函数级漏洞检测器。下游学习只需要当前预算内的正负样本和独立验证集。最终模型是一个 CodeBERT 编码器和一个二分类头。

[独立测试集主表和消融](results/README.md) · [基线协议](baselines/README.md) · [正式基线状态](results/formal/README.md) · [Devign 诊断](results/devign/README.md) · [固定划分与标记编号](splits/)

## 方法

1. **Cross-Fitted Representation Learning**。将标记集 L 按类别分层，分成互斥且尽量等大的 A 和 B。两个编码器 EA、EB 各自从原始 CodeBERT 开始，只用对应折的真实标签监督微调。冻结后，用 EA 编码 B，用 EB 编码 A。将这两部分折外 CLS 与各自标签合并，训练共享分类头 H。
2. **Knowledge Distillation**。固定两个编码器和 H，对 L 的每个函数同时取两路输出。令 q 为两路类别概率的平均，h 为 H 中 dense 后经过 tanh 的两路隐藏向量的平均。单学生从原始 CodeBERT 开始，继承并冻结 H，关闭头部 Dropout。仅更新学生编码器，以温度 1 最小化 KL(q ‖ p) + MSE(h, h_student)。学生不再计算真实标签分类损失。

H 的训练严格使用折外特征。蒸馏目标同时使用两路分支，其中一路见过该函数的标签。训练过程无额外未标记样本、伪标签或继续预训练。推理只需所选学生目录。设计动机见[已见与未见表征及共享头泛化实验](results/motivation/README.md)。

## 独立测试结果

[正式主表与消融](results/README.md)按种子 42、1234、123456 报告均值和样本标准差，缺少成绩时显示实际种子数。相同标记编号的差值见[配对表](results/paired.csv)。[耗时与显存](results/costs.csv)和[逐种子明细](results/per_seed.csv)列出每种方法独立运行所需的成本。旧训练记录保留在原路径，变更前的汇总可从 Git 提交 `24aff72` 查阅。

## 环境与数据

使用 Python 3.11、CUDA 和支持 BF16 的单张 GPU。固定依赖见 [requirements.txt](requirements.txt)。将原始 CodeBERT 权重、配置和分词器放在同一目录。脚本从本地加载模型。

```bash
python -m pip install -r requirements.txt
export CODEBERT=/path/to/codebert-base
export CROSSVUL_DATA=/path/to/datasets
```

按以下相对路径放置数据。仓库提供源行号和标记编号，代码原文由数据持有者在本地准备。

| 数据集 | 相对路径 | 源行号与固定划分 | 训练 / 验证 / 测试 |
|---|---|---|---:|
| ReVeal | `reveal/non-vulnerables.json`、`reveal/vulnerables.json` | 按负例、正例顺序拼接，编号从 1 开始。沿用固定随机划分 | 16384 / 1803 / 4547 |
| Devign | `devign/croft_consistent_unique.json` | 原数据 UID 加 1。保留一致、唯一记录，剔除规范化重复组，按提交分组划分 | 19577 / 2447 / 2447 |
| DiverseVul | `diversevul/diversevul_20230702.json` | JSONL 行号从 1 开始。沿用提交、CVE、规范化代码隔离划分 | 260534 / 32996 / 32550 |

Devign 的清洗输入可由 `python -m scripts.prepare_devign /path/to/40838765.zip` 从 Croft 发布包和 `devign/dataset.json` 生成。每个数据集、每个种子共用固定的训练、验证和测试集。`splits/<dataset>/seed<seed>/label{5,10,30}.csv` 严格嵌套，同一预算的正式对照共享编号。PILOT 按其协议只取其中的正例。

## 训练与测试

从仓库根目录运行。下例使用 ReVeal、10% 标记、种子 42。第一条命令只准备本次标记集和验证集。若已有两个 JSONL 文件，可直接运行训练命令。每行至少含唯一整数 `source_row`、字符串 `code` 和二元整数 `label`。

```bash
export CUDA_VISIBLE_DEVICES=0
OUT=results/vulfold/reveal/seed42/label10
python -m scripts.prepare_data reveal --seed 42 --percent 10
python -u -m scripts.train_crossvul reveal --seed 42 --percent 10 \
  --train data/reveal/seed42/label10.jsonl --valid data/reveal/valid.jsonl --output "$OUT"
python -m scripts.prepare_data reveal --test
python -m scripts.evaluate_crossvul --output "$OUT" --test data/reveal/test.jsonl
python -m scripts.summarize
```

### 10% 对照与消融

在训练和评价命令中使用相同的 `--method`。各组共用同一预算下的两个折编码器和折划分。普通单编码器 Supervised 采用[正式基线协议](baselines/README.md)。

| 参数 | 方法 | 训练与推理 |
|---|---|---|
| `crossvul` | CrossVul | 训练折外共享头，蒸馏时冻结该头 |
| `direct` | Direct CF-KD | 用 EB 和其原始头为 A 预测，用 EA 和其原始头为 B 预测。新学生从原始 CodeBERT 和随机初始化的可训练分类头开始，只计算 KL |
| `within` | w/o Cross-Fitting | 改用 EA(A)、EB(B) 训练共享头并重新蒸馏 |
| `ensemble` | w/o Distillation | 直接使用两个冻结编码器和折外共享头的平均概率 |
| `unfrozen` | w/o Head Freezing | 继承同一个折外共享头，允许学生编码器和头共同更新。教师、KL 与 MSE 目标都保持不变 |

Direct CF-KD 借鉴 Enhanced KD 的交叉拟合思路，作为本文设计的直接对照，不代表完整复现。它不使用共享分类头或表征损失。所有学生保持分类头 Dropout 关闭，均不额外计算真实标签损失。使用共享头的消融先完成相应的 CrossVul 训练。

已有九组 10% 的正式权重、标记和验证文件及独立测试文件后，可用下列命令集中运行两个学生对照。它只补齐 `direct` 和 `unfrozen`，在各自选模完成后才评价测试集。两组的实际损失权重、头部初始化与参数更新记录位于对应目录的 `training.json`。Direct CF-KD 的 `targets.csv` 逐条记录教师来源和折外概率。

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_student_controls
python -m scripts.summarize
```

训练目录包含折成员、配置、编码器用量和每种方法的选模记录。主模型保存在 `crossvul/student/`，可直接用 Transformers 的 `AutoTokenizer` 与 `AutoModelForSequenceClassification` 加载。按 512 token 截断，取二分类 softmax 的正类分量，以 `crossvul/training.json` 的 `selected.threshold` 判定。已完成的记录可复核，权重和中间优化器状态不纳入 Git。独立重训请使用空的输出目录。

## 协议

| 项目 | 固定设置 |
|---|---|
| 初始化与优化 | 原始 CodeBERT，512 token，AdamW，学习率 2e-5，权重衰减 0.01，10% 线性预热再线性衰减，梯度裁剪 1.0 |
| 每折编码器 | 每步 8 正例、8 负例，按该折真实正负比例加权二元交叉熵 |
| 共享头 | 每步 16 正例、16 负例，按全部可见标记集的类别先验加权 |
| 监督轮次 | 每折和共享头各训练 3 个均衡采样 epoch，每轮更新 ceil(对应多数类条数 / 每批单类条数) 步 |
| 学生 | 每轮独立洗牌，保留短尾批，每步最多 32 条。共 9 × ceil(标记条数 / 32) 步 |
| 选择 | 25%、50%、75%、100% 进度评价验证集。PR-AUC 最大者入选，同分选早。阈值最大化验证 MCC |

主表只报告锁定检查点和阈值后的独立测试结果。PR-AUC 使用精确率与召回率曲线的梯形积分。Hit@100 为前 100 条中的正例数，边界同分按均匀抽取的期望计数。Recall@1% FPR 是测试 ROC 上误报率不超过 1% 的最高可达召回率，仅作排序诊断。固定阈值的混淆矩阵按 TN、FP、FN、TP 记录。对相同标记种子的结果先做差，再计算平均值和样本标准差。

均衡采样中，每类分别洗牌，无放回取完后再循环。每轮先完成上轮未抽完的循环，在新循环中优先打乱抽取本轮尚未访问的编号，保证两类都被完整遍历。多数类末批跨循环补齐，补齐数记为 `majority_padding`。PNU 的 U 池单独打乱并无放回循环。训练前的[采样模拟](results/sampling.csv)和[实际覆盖率](results/coverage.csv)按阶段、轮次和划分对齐。

## 执行全矩阵

在有原始数据、权重和[已完成官方基线档案](baselines/README.md)的机器上运行下列命令。队列只分派本轮需要训练的模型，PILOT、SSVD 和已完成的五轮全监督保留。双卡各运行一项任务，同一划分内共用教师或折编码器。先完成 5% 标注的 45 组实验，检查四个验证点和九组新旧 VulFold 配对，发布后再继续其他预算。可用 `python -m scripts.summarize_five` 单独复核该阶段。重新启动同一命令可接续结果，续训基线从轮末恢复，PNU 和全监督从 epoch 末恢复，蒸馏从最近的进度点恢复。维护者加 `--publish` 可逐组核验、提交并推送。最终复核整个矩阵并重算动机与 Devign 诊断。

```bash
python -m tests.test_crossvul
python -m tests.test_formal_codebert
python -m scripts.check_sampling
python -m scripts.analyze_formal --partial
python -m scripts.summarize
python -u -m scripts.run_paper_queue
```

所有折编码器、共享头和学生分别按各自总步数调度。训练成本计入训练与验证分词、编码器训练、冻结特征提取、共享头、目标生成、蒸馏及验证选模。去掉蒸馏时只计入双教师构建和验证。Direct CF-KD 复用双路 CLS 并计入完整特征提取时间，只用原始折外头生成目标。共享的上游成本在各方法单独运行的总时间中各计一次，不可直接相加估算队列墙钟时间。推理成本在预热后单独测量。

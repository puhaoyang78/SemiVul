# CrossVul

CrossVul 研究如何在标注有限时训练函数级漏洞检测器。下游学习只需要当前预算内的正负样本和独立验证集。最终模型是一个 CodeBERT 编码器和一个二分类头。

[独立测试集主表和消融](results/README.md) · [基线协议](baselines/README.md) · [正式基线状态](results/formal/README.md) · [Devign 诊断](results/devign/README.md) · [固定划分与标记编号](splits/)

## 方法

1. **Cross-Fitted Representation Learning**。将标记集 L 按类别分层，分成互斥且尽量等大的 A 和 B。两个编码器 EA、EB 各自从原始 CodeBERT 开始，只用对应折的真实标签监督微调。冻结后，用 EA 编码 B，用 EB 编码 A。将这两部分折外 CLS 与各自标签合并，训练共享分类头 H。
2. **Knowledge Distillation**。固定两个编码器和 H，对 L 的每个函数同时取两路输出。令 q 为两路类别概率的平均，h 为 H 中 dense 后经过 tanh 的两路隐藏向量的平均。单学生从原始 CodeBERT 开始，继承并冻结 H，关闭头部 Dropout。仅更新学生编码器，以温度 1 最小化 KL(q ‖ p) + MSE(h, h_student)。学生不再计算真实标签分类损失。

H 的训练严格使用折外特征。蒸馏目标同时使用两路分支，其中一路见过该函数的标签。训练过程无额外未标记样本、伪标签或继续预训练。推理只需所选学生目录。设计动机见[已见与未见表征及共享头泛化实验](results/motivation/README.md)。

## 独立测试结果

下表为种子 42、1234、123456 的 PR-AUC 均值 ± 样本标准差。每次训练只在验证集上选模和确定分类阈值。

| 数据集 | 5% 标记 | 10% 标记 | 30% 标记 |
|---|---:|---:|---:|
| ReVeal | 0.26524 ± 0.01676 | 0.29936 ± 0.00690 | 0.32927 ± 0.02247 |
| Devign | 0.55239 ± 0.01105 | 0.58030 ± 0.01718 | 0.61531 ± 0.00802 |
| DiverseVul | 0.15789 ± 0.00639 | 0.16567 ± 0.00524 | 0.18071 ± 0.00244 |

### 同标记预算下的比较

下表给出 CrossVul 减去各对照的测试 PR-AUC。按数据集、标记比例和种子一一配对，每对等权。100% Supervised 单列为参考。

| 对照 | 可配对次数 | CrossVul 更高 | 平均差值 |
|---|---:|---:|---:|
| Supervised | 27 | 23 | +0.01853 |
| Standard SSL | 27 | 19 | +0.01053 |
| PILOT | 27 | 26 | +0.06651 |
| SSVD 学生 | 17 | 16 | +0.04903 |

三套数据在 5% 和 10% 下，CrossVul 的平均 PR-AUC 都高于 Supervised、Standard SSL 和 PILOT。优势大小随数据集变化。比如 5% 下相对 Standard SSL，DiverseVul 的均值提高 0.03417，Devign 仅提高 0.00258，且 Devign 只有一个种子更高。30% 下 ReVeal 低于 Supervised 0.01778，Devign 低于 Standard SSL 0.00078，DiverseVul 高于 Standard SSL 0.01811。

SSVD 的 27 组中，17 组保留了学生，Devign 有 3 组只保留教师，DiverseVul 有 7 组没有教师检查点。后两类均不参与学生配对。DiverseVul 30% 没有可比较的 SSVD 学生。各组分母和结果见[正式基线记录](results/formal/README.md)。

### 10% 标记的直接对照与消融

每列为三个种子的平均测试 PR-AUC。去掉交叉拟合时改用折内特征训练共享头。去掉蒸馏时直接使用共享头下双教师的平均概率。

| 数据集 | Supervised | Standard SSL | Direct CF-KD | 去掉交叉拟合 | 去掉蒸馏 | 解冻分类头 | CrossVul |
|---|---:|---:|---:|---:|---:|---:|---:|
| ReVeal | 0.27436 | 0.27495 | 0.23156 | 0.27168 | 0.26665 | 0.28914 | 0.29936 |
| Devign | 0.56271 | 0.57559 | 0.56379 | 0.57009 | 0.57384 | 0.58199 | 0.58030 |
| DiverseVul | 0.16097 | 0.15367 | 0.13211 | 0.14436 | 0.15349 | 0.16484 | 0.16567 |

按相同种子配对，CrossVul 的 PR-AUC 在 9 次比较中全部超过折内训练版本，8 次超过双教师。Devign 种子 123456 的双教师高出 0.00131。九组等权平均，单学生推理每条函数用时 1.10 毫秒，双教师用时 2.20 毫秒。在 RTX 4090 上用 BF16、批量 128 和动态填充测量，计时包含组批和概率收集，排除分词、加载及预热。

CrossVul 相对 Direct CF-KD 的 PR-AUC 在九次配对中均更高，平均提高 0.03929。两种方法在教师来源、分类头及蒸馏目标上都有差异，这个比较只能说明整体差异。单独检查冻结分类头时，九次配对中仅五次冻结更高。ReVeal 的平均增量为 0.01021，主要来自种子 42 的 0.03143，另两个种子略有下降。Devign 解冻后均值提高 0.00169。DiverseVul 冻结后均值提高 0.00083。现有结果不支持冻结分类头能稳定提升所有数据集的结论。

Devign 在 10% 下的 PR-AUC 高于 Standard SSL，MCC 和 F1 均值则低于该对照。详见[各方法主表](results/README.md)、[逐种子差值](results/paired.csv)和[按种子配对的均值](results/deltas.csv)。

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
OUT=results/crossvul/reveal/seed42/label10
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
| 固定监督预算 | 每个编码器和共享头各自更新 359 步，DiverseVul 沿用原监督预算各 2443 步。所有比例相同 |
| 学生 | 每轮独立洗牌，9 轮连续组批，每步最多 32 条。共 ceil(9 × 标记条数 / 32) 步 |
| 选择 | 25%、50%、75%、100% 进度评价验证集。PR-AUC 最大者入选，同分选早。阈值最大化验证 MCC |

主表只报告锁定检查点和阈值后的独立测试结果。PR-AUC 使用精确率与召回率曲线的梯形积分。Hit@100 为前 100 条中的正例数，边界同分按均匀抽取的期望计数。Recall@1% FPR 是测试 ROC 上误报率不超过 1% 的最高可达召回率，仅作排序诊断。固定阈值的混淆矩阵按 TN、FP、FN、TP 记录。对相同标记种子的结果先做差，再计算平均值和样本标准差。

在本地完成[官方基线环境](baselines/README.md)准备后，`python -u -m scripts.run_paper_queue` 按论文顺序执行全矩阵。所有 CrossVul 主实验和消融在物理卡 0 串行执行。物理卡 1 专用于正式基线。先完成全部九组种子 42 的主实验，再并行运行其他种子的主实验与消融、缺失基线。最后汇总 Devign 诊断。队列会跳过已完成任务，学生在季度检查点续跑。每组测试后更新汇总。仅仓库维护者需要使用 `--publish` 自动提交并推送结果。

`python -m tests.test_crossvul` 检查 27 个标记预算、分层折、采样、原始分支头的折外预测、蒸馏目标及参数更新。在 CUDA 可用时还用微型随机模型和合成函数检查从训练到独立评价的完整路径。

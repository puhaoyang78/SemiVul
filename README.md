# SemiVul

[10% 标记的 CFLR、CFRST 与同起点对照](results/crossfit_rank/README.md) · [原始 CodeBERT 正式多种子基线](results/formal/README.md)

SemiVul 用 CodeBERT 研究低标注漏洞检测。实验协议、结果表和图见 [实验结果](results/README.md)。

CFKD（Cross-Fitted Knowledge Distillation）通过交叉拟合教师和固定学生的未标记自蒸馏训练单模型。正式入口、三种子消融协议和运行命令见 [CFKD 实验报告](results/cfkd/README.md)。

## 论文实验队列

当前使用 `python -u -m scripts.run_paper_queue --gpu 1 --publish` 串行补齐原实验，将 GPU0 留给新方法验证。省略 `--gpu` 时，队列先在 GPU0、GPU1 上分别训练 CFLR、CFRST，再运行 ReVeal 和 Devign 的对照及正式基线。默认双卡队列进入 DiverseVul 阶段后只用 GPU0。加 `--publish` 会在每阶段结束后提交指定结果表和小型 JSON，并推送到 origin/main。重新执行会检查已完成的任务，训练日志在 `results/crossfit_rank/gpu{0,1}.log`。新方法从最近一次保存的优化器状态恢复。PILOT 复用已完成的训练阶段，SSVD 复用已完成的教师，两者中断的迭代部分从该阶段起点重新执行。正式环境依赖见[基线说明](results/formal/README.md)。

## 半监督基线复现

PILOT 和 SSVD 使用已核对的完整训练协议。此前采用统一 CodeBERT 设置的短程实验留作历史记录。 [原论文协议、运行情况和结果](results/README.md#原论文协议复现) · [官方源码版本](baselines/README.md)

## 未标记数据分布与弱标签

实验使用 512 token、10% 初始标记数据和一轮 BCE 后续训练。ReVeal 与 Devign 复用原有划分和每个种子的 BCE 教师及等预算监督组。CleanVul 读取数据根目录下 `cleanvul/vulnerability_score_{1,2,3,4}.csv`。本轮使用作者的 [Hugging Face 发布版本](https://huggingface.co/datasets/yikun-li/CleanVul/tree/74b2fda1c51eea0f99987df6924ca60c6e9f92d2)。Devign 的清洗数据准备命令见下文。

```bash
pip install -r requirements.txt
# 仅在尚无对应种子的 BCE 教师及匹配监督组预测时运行前两行
python -m scripts.run_factorial reveal --bce-reference --seed 42 1234 123456 --output results/factorial_reveal --device cuda:0
python -m scripts.run_factorial devign --bce-reference --seed 42 1234 123456 --output results/factorial_devign --device cuda:0
python -m scripts.run_prior reveal --seed 42 1234 123456 --device cuda:0
python -m scripts.run_prior devign --seed 42 1234 123456 --device cuda:0
python -m scripts.run_weak --seed 42 1234 123456 --release hf_74b2fda1 --device cuda:0
python -m scripts.analyze_prior_weak
```

`--bce-reference` 只生成 BCE 教师和匹配监督组。`run_prior` 默认从 `results/factorial_reveal` 和 `results/factorial_devign` 读取二者。阈值校准和指标由共享评估代码完成。各组的配置、逐样本划分和预测保存在本地运行目录，仓库提供汇总结果。

## 数据

共享数据根目录为 `/home/PublicData/PHY-data/vul_detect/data`。实验直接读取归档与原始文件。

| 数据集 | 本地文件 | 漏洞 / 非漏洞 | CWE 和划分 |
| --- | --- | ---: | --- |
| ReVeal | `reveal/{vulnerables,non-vulnerables}.json` | 2,240 / 20,494 | JSON 数组，`code`、`hash`、`project`、`size`。只有两个项目，样本文件无 CWE 字段或划分标识。 |
| DiverseVul | `diversevul/diversevul_20230702.json` | 18,945 / 311,547 | JSONL，函数、标签、项目、提交和 `cwe`。原始正例中 16,109 条有数值型 CWE，覆盖 150 类。按项目与提交连接本地 metadata 后为 16,216 条、151 类。该补充信息来自提交层，本地文件无预定义划分。 |
| ICVul | `icvul/ICVul-Dataset.zip` | 6,276 / 9,120 | 官方 ZIP 内有五张关系表，无预定义划分。`function_info.csv` 的 `before_change` 决定标签，`hash` 连接修复提交，取该提交的项目、CVE 及数值型 CWE。`NVD-CWE-Other` 等占位值计为未知。 [官方归档](https://drive.google.com/file/d/1Bnnb7kJa8GEfyESIAuGXj2z0g8FvXgRk/view) · [数据论文](https://arxiv.org/abs/2505.08503) |

ICVul 去除 5 条完全重复的函数代码后保留 15,391 条。按项目分组，以种子 42 生成 256 个候选划分，仅按样本数选取最接近 80∶10∶10 的一组。训练、验证、测试分别为 12,209、1,688、1,494 条，三者之间无项目、提交或 CVE 重叠。初始标签按训练类比例分层抽取，每类取约 5%，得到 256 个正例与 354 个负例。

## 历史实验（ICVul CWE 覆盖）

| 组别 | 训练数据 |
| --- | --- |
| Supervised | 610 条初始标记样本，同时作为共享教师。 |
| Random Pseudo-labeling | 初始集加上按教师预测类别分层随机抽取的伪标签。 |
| Confidence Pseudo-labeling | 初始集加上按教师对其预测标签的概率在各类内排名最前的伪标签。 |
| Oracle-Correct | 初始集加上按类随机抽取的预测正确样本。 |
| Oracle-Diverse | 使用 Oracle-Correct 的同一组负例。正例限定为预测正确的样本，逐次最大化新增 CWE 数，再优先选当前计数最小的类型；并列用固定随机顺序。 |

四个扩充组均加入 256 个伪标正例与 354 个伪标负例。Random 和 Confidence 选择函数只接收教师输出、配额和随机种子。真实隐藏标签只用于 Oracle 筛选或事后统计。CWE 用于 Oracle-Diverse 选样和结果分析。模型训练输入为函数文本、可见标签和当前组的伪标签。

五组从同一 CodeBERT 权重和随机种子初始化，使用最多 512 token（含特殊 token）、动态填充、批量 16、AdamW 学习率 `2e-5`，权重衰减 `0.01`，10% 线性 warm-up 和相同的 229 次参数更新。每个模型使用验证集最大 MCC 选定分类阈值；教师的同一个阈值用于生成全部伪标签。测试报告 MCC、F1、Precision、Recall 和梯形积分 PR-AUC。CWE 报告按真正例统计，一个函数可以关联多个 CWE。函数按其最少见的已知 CWE 归入 `unseen`（初始计数 0）、`sparse`（1–2）或 `frequent`（≥3），缺少数值型 CWE 的函数归入 `unknown`。

```bash
pip install -r requirements.txt
python -m scripts.run_icvul --device cuda:0 --output results/icvul_seed42
```

入口默认使用本地 `/home/PublicData/PHY-data/resource/codebert-base`，可用 `--data` 和 `--model` 指定其他本地路径。输出目录需为新路径。每次运行保存配置、逐样本划分、伪标签及审计字段、各组验证和测试预测，以及汇总指标。官方基线的来源、数据格式和训练设置见 [baselines/README.md](baselines/README.md)。

首轮结果见 [ICVul 动机实验](results/README.md)。

## 冷启动与表征不一致实验

```bash
python -m scripts.run_motivation icvul --output results/icvul_motivation --device cuda:0
python -m scripts.run_motivation reveal --output results/reveal_motivation --device cuda:0
python -m scripts.analyze_motivation results/icvul_motivation results/reveal_motivation --output results/motivation_seed42
```

`--percent 5 10` 或 `--percent 30 100` 可将同一数据集的训练分到不同 GPU，使用不同输出目录，再将各目录交给分析入口。`associations.json` 记录阶段对照的触发条件。如果触发，使用 `--stages` 和包含 10% 教师的已有输出目录运行阶段对照，然后重新汇总。 [实验协议和结果](results/README.md)

## BCE 与 SupCon 的两阶段对照

Devign 数据目录需要已有原始 `dataset.json` 和由 Croft 复现包生成的 `croft_consistent_unique.json`。仅在清洗交集缺失时执行前两行。

```bash
curl -fL https://ndownloader.figshare.com/files/40838765 -o /tmp/croft-reproduction.zip
python -m scripts.prepare_devign /tmp/croft-reproduction.zip
python -m scripts.run_factorial reveal --device cuda:0 --output results/factorial_reveal
python -m scripts.run_factorial devign --device cuda:1 --output results/factorial_devign
python -m scripts.analyze_factorial results/factorial_reveal results/factorial_devign --output results/factorial_summary
```

`--seed` 可指定其中一个或多个种子。使用相同配置与输出路径再次运行可继续缺失的实验组。 [实验协议和结果](results/README.md)

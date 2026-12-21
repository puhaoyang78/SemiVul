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

主实验和消融结束后，可用 `python -u -m scripts.run_paper_queue --baselines-only` 在两张卡上补齐基线。队列按 `results/formal/seed_runs.csv` 中的待完成状态分派，用 `nvidia-smi` 和 `fuser` 核对设备占用和任务文件的持有进程。优先执行 5% 的 Supervised 与 Standard SSL，两者在同一任务中共用教师。随后由空闲卡领取 PILOT 或 SSVD。任务锁保护正在执行的训练，SSVD 正常退出但无教师检查点的记录也视为已完成。两张卡共享一个汇总和发布流程。维护者加 `--publish` 可在每次完成后提交并核对远端。

以下示例指定一张空闲卡。每个命令对应一个划分和预算。论文使用的标记预算为 5%、10%、30%，另有使用全部训练标签的参考组。

```bash
export CUDA_VISIBLE_DEVICES=1
python -u -m scripts.run_baseline_benchmarks reveal --percent 5 --seed 1234
python -u -m scripts.run_baseline_benchmarks reveal --percent 100 --seed 1234
PYTHONPATH="$PILOT_RUNTIME" python -u -m scripts.run_formal_pilot reveal --percent 5 --seed 1234
python -u -m scripts.run_formal_ssvd reveal --percent 5 --seed 1234
python -m scripts.analyze_formal --partial
python -m scripts.summarize
```

- **Supervised 与 Standard SSL** 从同一个标记 BCE 教师开始。两个小数据集每步 16 条，DiverseVul 每步 32 条。教师至少完成 359 或 2443 步，并覆盖一轮标记数据。学生再分三轮各更新 256 步。Supervised 保留原标记集。Standard SSL 每轮按固定随机种子抽取 2048 条候选，置信度至少 0.70，最多取 512 条，使用当轮伪标签和真实标记。两组都报告末轮。100% Supervised 从原始权重遍历完整训练集一轮。
- **PILOT** 只接收可见正例，其他训练记录都不提供真实标签。遵循发布实现的初训、可靠负例识别、重训、最多五轮扩张及最终混合对比学习，三个完整训练阶段各五轮。原验证选模逻辑保留。输入按官方方式规范化空白。适配器处理指定 GPU、单样本维度、空正例列表、原始行号记录和固定验证输入，移除训练中的测试调用。
- **SSVD** 使用 LineVul 文本实现。教师以 CE 训练，学生保留原 NRCE、辅助真实监督及三元组损失。IG_class 在 8000 条候选池上做 20 次 MC dropout，按类抽取 25%，最多 15 轮。保留官方 f1acc 停止和晋级规则。仅教师、无学生更新、采样缺类或无教师检查点分别记录。缺少有效教师时不给成绩，教师分数不并入学生均值。

现有结果从保存的预测和正式配置核对。完整训练档案的检查入口为 `scripts.analyze_formal`，它需要本地训练权重和分轮选样文件。发布的逐样本预测和汇总可以在没有权重的情况下使用。正式结果见[基线记录](../results/formal/README.md)。

## 推理成本

下列命令逐个加载已选检查点，预热一批后计时整个测试集的前向和概率收集，不计加载与分词。使用原方法的精度、批量和填充方式。计时结果写入 `results/formal/inference.csv`，已计时的检查点会跳过。缺少有效检查点时不计时。可用 `--seed 42` 指定种子。

```bash
export CUDA_VISIBLE_DEVICES=1
python -m scripts.measure_baselines codebert
PYTHONPATH="$PILOT_RUNTIME" python -m scripts.measure_baselines pilot
python -m scripts.measure_baselines ssvd
python -m scripts.summarize
```

部分归档的普通基线曾将验证和测试合并按长度组批。单独计时测试集可能改变 BF16 的舍入，表中同时记录与归档概率的平均和最大绝对差。主表始终采用原选模记录及对应的逐样本预测。不同精度和批量的耗时反映各自实际实现。

# 官方基线

| 方法 | 论文 | 官方仓库 | 本地版本 |
| --- | --- | --- | --- |
| PILOT | [When Less is Enough, ASE 2023](https://arxiv.org/abs/2308.10523) | [Eshe0922/PILOT](https://github.com/Eshe0922/PILOT) | `b4202dc5cef101a0301d2ffa6b34f7ed4f46d3fb` |
| SSVD | [Less Is More, TOSEM 34(3)](https://doi.org/10.1145/3699602) | [GuanchengLin/SSVD](https://github.com/GuanchengLin/SSVD) | `fbb437e7203c7c216189a2506795c4560d48f5cc` |

```bash
git clone https://github.com/Eshe0922/PILOT.git baselines/PILOT
git -C baselines/PILOT checkout --detach b4202dc5cef101a0301d2ffa6b34f7ed4f46d3fb
git clone https://github.com/GuanchengLin/SSVD.git baselines/SSVD
git -C baselines/SSVD checkout --detach fbb437e7203c7c216189a2506795c4560d48f5cc
```

## PILOT

PILOT 采用正例–未标注学习。`run.py` 首先用少量已标记正例和暂赋负标签的未标注数据微调 CodeBERT。`Select` 为每个未标注样本计算到已标记正例近邻的距离和、到局部正例原型的距离，两项都超过阈值时标为可靠负例。随后用已标记正例和可靠负例继续微调，再按预测分数逐轮加入可靠正负例。最终用分类损失和两种对比损失（NT-Xent、SupCon）共同训练，损失实现在 `model.py`。

`dataset/` 的三个压缩包提供 `train.txt`、`valid.txt`、`test.txt`，每行用 `<CODESPLIT>` 分隔标签、ID 和代码。论文使用 FFmpeg+QEMU、ReVeal 和 Fan et al. 数据，PU 设置每轮抽取训练正例的 30% 并报告三次均值。监督设置使用随机 8∶1∶1 划分。各次微调最多 5 个 epoch，学习率 `2e-5`，批量 32。

## SSVD

SSVD 先用有限标注数据训练教师，再迭代产生伪标签并训练学生。论文用 MC dropout 多次预测，以预测熵与各次预测熵均值之差衡量不确定性，按确定性加权抽样，并用抗噪交叉熵和抗噪三元组损失训练。论文明确讨论了只使用最高确定性样本可能导致学习信号有限和过拟合。这里的 Confidence 实验只检验预测概率排序机制。

LineVul 文本入口为 `build_teacher.py` 和 `build_student.py`。`LineVul_SSVD/dataset.py` 从 pickle 读取 `text`、`label`，并在内存中维护伪标签和方差。ReVeal 入口使用图数据。当前文本配置为 `IG_class`、20 次 MC dropout、0.25 采样比例和 8,000 条候选池。`sampler.py` 走按类排序的实现，论文描述的是确定性加权抽样。该源码版本的 LineVul 训练调用解包八项，但同目录采样器只返回六项，README 提及的 `ssl_data` 目录也未随该提交提供。

论文用 LineVul 和 ReVeal 作骨干，在 Devign、Big-Vul、ReVeal 和 Juliet 上比较。Big-Vul 按时间 8∶1∶1 划分并运行十次，其他三个数据集使用两次五折交叉验证。论文的主要对比使用 10% 已标注数据，比例实验覆盖 10%、30%、50%、70% 和 100%。论文设置为 30 次 MC dropout、25% 采样比例、报告至少 25 次教师–学生迭代，仓库的 LineVul 默认配置为 20 次 MC dropout、自训练至多 15 轮。

# 官方基线

原论文协议、配置差异和训练状态见 [复现报告](../results/README.md#原论文协议复现)。本页同时保留此前统一对照使用的实现说明。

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

PILOT 采用正例–未标注学习。`run.py` 首先用少量已标记正例和暂赋负标签的未标注数据微调 CodeBERT。函数表征由首尾两个上下文层的 CLS 向量相加获得。`Select` 使用约占已知正例 30% 的近邻，计算欧氏距离和以及到这些近邻均值的 L1 距离，两项都超过阈值时标为可靠负例。第二阶段使用已标记正例和可靠负例，从预训练权重重新训练。逐轮扩张从第二阶段的验证集最佳权重开始，用已赋标签样本的负预测分数约 80% 分位决定负候选，再按正例先验分配新增伪正例数量。最后再次从预训练权重开始，用分类损失与 NT-Xent、SupCon 共同训练，两项对比损失的混合系数可学习。损失实现在 `model.py`。

`dataset/` 的三个压缩包提供 `train.txt`、`valid.txt`、`test.txt`，每行用 `<CODESPLIT>` 分隔标签、ID 和代码。论文使用 FFmpeg+QEMU、ReVeal 和 Fan et al. 数据，PU 设置每轮抽取训练正例的 30% 并报告三次均值。监督设置使用随机 8∶1∶1 划分。各次微调最多 5 个 epoch，学习率 `2e-5`，批量 32。

## SSVD

SSVD 先用有限标注数据训练教师，再迭代产生伪标签并训练学生。论文用 MC dropout 多次预测，以预测熵与各次预测熵均值之差衡量不确定性，按确定性加权抽样，并用抗噪交叉熵和抗噪三元组损失训练。论文明确讨论了只使用最高确定性样本可能导致学习信号有限和过拟合。这里的 Confidence 实验只检验预测概率排序机制。

LineVul 文本入口为 `build_teacher.py` 和 `build_student.py`。`LineVul_SSVD/dataset.py` 从 pickle 读取 `text`、`label`，并在内存中维护伪标签和方差。ReVeal 入口使用图数据。当前文本配置为 `IG_class`、20 次 MC dropout、0.25 采样比例和 8,000 条候选池。`sampler.py` 以 MC 多数投票确定类别，在每个预测类内按 `1 − IG` 加权抽样。单轮可重复抽中，已选样本在后续轮次排除。学生使用抗噪交叉熵、真实标签交叉熵和含预测方差的抗噪三元组损失，按选中池的一次遍历累计梯度。该源码版本的 LineVul 训练调用解包八项，但同目录采样器只返回六项，README 提及的 `ssl_data` 目录也未随该提交提供。

论文用 LineVul 和 ReVeal 作骨干，在 Devign、Big-Vul、ReVeal 和 Juliet 上比较。Big-Vul 按时间 8∶1∶1 划分并运行十次，其他三个数据集使用两次五折交叉验证。论文的主要对比使用 10% 已标注数据，比例实验覆盖 10%、30%、50%、70% 和 100%。论文设置为 30 次 MC dropout、25% 采样比例、报告至少 25 次教师–学生迭代，仓库的 LineVul 默认配置为 20 次 MC dropout、自训练至多 15 轮。

统一对照直接调用发布版的 `NRCE`。当模型赋给伪标签类别的概率低于分位阈值时，分类项使用线性延拓。学生目标另包含权重为 0.1 的真实标签交叉熵和权重为 0.75 的抗噪三元组损失。发布实现把类别权重扩展为 `[B, 1]`，再与 `[B]` 损失相乘。后续取均值时，批内逐样本分类项得到共同的平均权重。发布版 `IG_class` 在缺少任一预测类别时跳过当轮。如果候选中两类都有，但 25% 配额取整导致一类零抽中，统一适配将送入 `NRCE` 的零计数置为 1，避免发布公式除以零。抽到的样本和伪标签按原样记录。

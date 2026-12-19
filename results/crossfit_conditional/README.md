# 交叉拟合教师的类别条件蒸馏

从交叉拟合共享头的两路概率取均值，学生只在 U 上学习。这样蒸馏输入都没有参与两个折编码器或共享头的标签训练。共享头仍用 EA(B) 和 EB(A) 的折外表征训练。该头见过所有标记，不用它对 L 的输出做折外评估。

## 假设与对照

在种子 42 的验证集上，ReVeal、Devign、DiverseVul 双教师预测的正类平均概率分别为 0.0901、0.4614、0.0506。逐函数概率 KL 同时惩罚类别占比误差和各类内概率分配误差。为单独检验两种作用，参考 [Li 等的类别条件蒸馏](https://proceedings.mlr.press/v235/li24ao.html)，在每批 32 个函数上按类别归一化师生概率。这里检验交叉拟合和未标记输入下的迁移效果，不主张类别条件蒸馏本身是新方法。

令 qᵢᶜ 是教师对函数 i 预测的类别 c 概率。令 mᶜ = meanᵢ qᵢᶜ，Qᵢᶜ = qᵢᶜ / Σⱼ qⱼᶜ。学生对应为 n 和 P。写 Dᶜ = KL(Qᶜ ‖ Pᶜ)。逐函数平均 KL 等于 KL(m ‖ n) + Σᶜ mᶜDᶜ。每个类别的 D 描述其概率在不同函数之间的相对分配。仅匹配 D 不保证绝对概率校准，仍按验证 MCC 选阈值。

| 方法 | 训练输入与目标 |
|---|---|
| balanced | U，正负两类 D 的算术平均 |
| prior | U，按 m 加权两类 D，单独对照类别等权 |
| pointwise | U，逐函数 KL。种子 42 复用 A5，和 prior 比较可检验去掉边际项的作用 |
| no_u | 同一 balanced 损失，输入改成循环抽取 L，忽略标签。教师目标包含同折分支 |
| within | 同一 balanced 损失，U 不变，共享头改用同折表征训练 |
| shuffled | 同一 balanced 损失，U 不变，错排教师目标与函数的对应关系 |

六组都从原始 CodeBERT 初始化学生，冻结各自的共享头，编码器端到端训练。仅用 10% 标记划分训练教师，不增加 MLM。蒸馏每步 32 条，使用 CFKD 第一阶段的更新次数、AdamW、学习率调度、512 token 和四个验证点，按验证 PR-AUC 选模，同分取早。A5 还记录表征距离及梯度统计，不将其计入优化目标。各组匹配前向样本数和更新数，实际 token 数与有效不同函数数另列。

第一轮用 ReVeal、Devign 的种子 42 做验证筛选。先要求 balanced 在两个数据集上的平均验证 PR-AUC 分别高于五项消融。另列 Before SSL 和 CFKD，检查完整模型表现。未通过不扩种子、不为选择方案查看测试集。条件 KL 与教师边际占比在整份验证集上计算，只作机制诊断。

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_crossfit_joint reveal devign --conditional --seed 42
python -m scripts.summarize_crossfit_joint reveal devign --conditional --seed 42
```

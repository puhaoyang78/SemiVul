# 交叉拟合后只在未标记函数上蒸馏

[原 A5](../crossfit_ssl/README.md) 是[联合蒸馏](../crossfit_joint/README.md)的去 L 对照。它只保留两项操作。先用折外表征学习共享头，再让单个学生在从未参与标签训练的 U 上复现双教师的平均概率。这里补足 A5 本身的消融，检查简化后哪些部分仍有必要。A5 是已有方法。种子 42 的历史测试成绩已公开，本轮不将其当作新的独立验证证据。

- pointwise 为 A5。种子 42 复用原归档，其他种子使用同一逐函数 KL。
- no_u 在标记函数上进行同预算的逐函数 KL，输入来自 L 但学生忽略真实标签。复用 CFKD 的去特征蒸馏初始学生，教师目标中含同折分支，不用于严格折外分析。
- within 保留 U 的逐函数 KL，共享头改用同折表征训练。
- shuffled 保留折外训练的共享头，对 U 目标作固定无不动点置换。
- Before SSL 也只使用标记代码蒸馏，另有表征 MSE。完整 CFKD 还会进行第二阶段自蒸馏。二者作为强对照单列。若只超过 KL 的 no_u，却落后于同预算 Before SSL，不据此宣称额外未标记数据优于已有的标记蒸馏方案。

复用原始 CodeBERT、512 token、10% 标记、两折和交叉拟合共享头。每步 32 条，每个学生训练相当于 U 一轮的更新数，全程冻结共享头。沿用同一 AdamW 和调度，按验证 PR-AUC 选定四个检查点之一，按该点验证 MCC 确定阈值。种子 42 的 A5 另记录特征距离和梯度，不将它们计入损失。报告的 KL 以交叉拟合共享头的验证集预测为统一参照。

第一轮在 ReVeal 和 Devign 种子 42 上补齐消融。平均验证 PR-AUC 需同时超过 no_u、within、shuffled，才检查另外两个种子是否复现。单种子初筛不作有效性结论，额外种子需独立报告。对照成绩完整保留。

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_crossfit_joint reveal devign --pointwise --seed 42
python -m scripts.summarize_crossfit_joint reveal devign --pointwise --seed 42
```

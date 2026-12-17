"""Summarize completed cross-fitted experiments without reading the test split."""

import argparse
from math import ceil, exp, isfinite
from pathlib import Path

import numpy as np

from scripts.run_crossfit_risk import ROOT as RISK_CACHE
from scripts.run_crossfit_ssl import BOUNDED, DATASETS, NO_U, RISK, ROOT, STATE_EXPERIMENT
from scripts.run_icvul import write_csv
from scripts.run_pnu_representation import read
from src.evaluation import CLASSIFICATION_METRICS

ARMS = {'distill': tuple(f'A{i}' for i in range(9)), 'risk': RISK}
BOUNDED_COMPARISON = ('B0', 'B4', *BOUNDED)
STATE_COMPARISON = ('B0', 'B2', 'B4', 'B7', *STATE_EXPERIMENT)
CLASS_CORRECTION = ('positive_teacher_error', 'negative_teacher_error',
                    'positive_correction_strength', 'negative_correction_strength')
STATE_DIAGNOSTICS = ('state_penalty', 'positive_gate', 'negative_gate', *CLASS_CORRECTION)
PAIRS = [('A5', 'A3'), ('A6', 'A5'), ('A7', 'A3'), ('A7', 'A4'), ('A7', 'A8'),
         ('A7', 'A0'), ('A7', 'A5'), ('A7', 'A6'), ('B4', 'B0'), ('B4', 'B1'), ('B4', 'B2'),
         ('B4', 'B3'), ('B5', 'B4'), ('B6', 'B4'), ('B7', 'B0'), ('B7', 'B4'), ('B7', 'B8'), ('B7', 'B9'),
         ('B10', 'B0'), ('B10', 'B2'), ('B10', 'B4'), ('B10', 'B7'), ('B10', 'B11'), ('B10', 'B12'), ('B4', 'B13')]


def collect(root):
    results, status = {}, {}
    for dataset in DATASETS:
        for idea, arms in ARMS.items():
            for arm in arms:
                run = root / dataset / idea / arm
                final = run / 'final.json'
                key = dataset, arm
                if final.is_file():
                    results[key] = read(final)
                    status[key] = '完成'
                elif (run / 'failure.json').is_file():
                    failure = read(run / 'failure.json')
                    status[key] = f"失败，更新 {failure['step']} 出现非有限值"
                elif (run / 'validation.json').is_file():
                    stage = read(run / 'validation.json')[-1]
                    status[key] = f"已验证至 {stage['training_percent']}%"
                else:
                    status[key] = '等待完整结果'
    return results, status


def verify_complete(root):
    results, status = collect(root)
    if len(results) != len(status):
        missing = [f'{dataset}/{arm}' for dataset, arm in status if (dataset, arm) not in results]
        raise ValueError('Incomplete matrix: ' + ', '.join(missing))
    for (dataset, arm), result in results.items():
        if (result['dataset'], result['arm']) != (dataset, arm):
            raise ValueError(f'Mismatched result provenance for {dataset}/{arm}')
        if arm in ('A0', 'A1', 'A2', 'A3'):
            if arm == 'A3' and read(root / dataset / 'distill/pooled_teacher/replay.json')['max_probability_difference'] != 0:
                raise ValueError(f'Pooled-teacher replay differs for {dataset}')
            continue
        saved = Path(result['checkpoint'])
        if not result['reload_exact'] or not all((saved / p).is_file() for p in
                ('model.safetensors', 'config.json', 'tokenizer.json', 'decision.json')):
            raise ValueError(f'Incomplete standalone checkpoint in {saved}')
        if arm == 'A4':
            continue
        pool = read(RISK_CACHE / dataset / 'config.json')['unlabeled_count']
        steps = ceil(pool / 32)
        phases, usage = result['validation'], result['usage']
        uses_u = arm not in NO_U
        if ([p['training_percent'] for p in phases] != [25, 50, 75, 100]
                or not all(isfinite(p[k]) for p in phases for k in (*CLASSIFICATION_METRICS, 'brier'))
                or result['selected'] != max(phases, key=lambda p: p['pr_auc']) or result['last'] != phases[-1]
                or usage['steps'] != steps or usage['unlabeled_distinct'] != (pool if uses_u else 0)
                or usage['unlabeled_draws'] != (steps*32 if uses_u else 0)
                or usage['labeled_draws'] != (steps*16 if arm.startswith('B') else 0)
                or usage['label_ignored_draws'] != (steps*32 if arm == 'A8' else 0)):
            raise ValueError(f'Mismatched budget or stage selection for {dataset}/{arm}')
        if arm in (*BOUNDED, *STATE_EXPERIMENT):
            directory = root / dataset / 'risk'
            cfg = read(directory / arm / 'config.json')
            source = read(directory / 'B4/config.json')
            exposure = results[dataset, 'B4' if uses_u else 'B0']['usage']
            if ({k: cfg[k] for k in source} != source
                    or usage['unpadded_tokens'] != exposure['unpadded_tokens']
                    or [q['padded_tokens'] for q in usage['quarter_means']]
                    != [q['padded_tokens'] for q in exposure['quarter_means']]):
                raise ValueError(f'Configuration or sample exposure differs from the reference for {dataset}/{arm}')
        if arm in STATE_EXPERIMENT:
            fields = CLASS_CORRECTION if arm == 'B13' else STATE_DIAGNOSTICS
            if not all(isfinite(p[k]) for p in usage['quarter_means'] for k in fields):
                raise ValueError(f'Missing state-adaptive loss records for {dataset}/{arm}')
    print(f'Verified all {len(results)} groups, budgets, model selections and deployable checkpoints', flush=True)


def risk_stages(root, results, arms, filename, extra_diagnostics=()):
    metrics = ('pr_auc', 'roc_auc', 'mcc', 'f1', 'brier', 'mean_probability', 'threshold')
    diagnostics = ('supervised', 'u_risk', 'correction', 'loss', 'g_norm', 'd_norm', 'effective_aux_ratio',
                   'gradient_cosine', 'gradient_norm', 'max_abs_logit', 'extreme_fraction',
                   'negative_aux', 'negative_objective', *extra_diagnostics)
    fields = ('dataset', 'arm', 'training_percent', 'step', 'selected', 'last', *metrics,
              'validation_extreme_fraction', 'validation_extreme_low', 'validation_extreme_high', *diagnostics)
    rows = []
    lower = 1 / (1 + exp(10))
    for ds in DATASETS:
        for arm in arms:
            result = results.get((ds, arm))
            if not result:
                continue
            for phase, quarter in zip(result['validation'], result['usage']['quarter_means'], strict=True):
                step = phase['step']
                scores = root / ds / 'risk' / arm / f'update_{step}' / 'validation.npy'
                extremes = (None, None, None)
                if scores.is_file():
                    p = np.load(scores)
                    low, high = float(np.mean(p <= lower)), float(np.mean(p >= 1 - lower))
                    extremes = (low + high, low, high)
                rows.append((ds, arm, phase['training_percent'], step, phase == result['selected'],
                             phase == result['last'], *(phase[k] for k in metrics), *extremes,
                             *(quarter.get(k) for k in diagnostics)))
    if rows:
        write_csv(root / filename, fields, rows, lineterminator='\n')


def summarize(root=ROOT):
    results, status = collect(root)
    risk_stages(root, results, BOUNDED_COMPARISON, 'bounded_stages.csv')
    risk_stages(root, results, STATE_COMPARISON, 'state_adaptive_stages.csv', STATE_DIAGNOSTICS)
    if results:
        rows = [dict(dataset=dataset, arm=arm, stage=kind, **result[kind])
                for (dataset, arm), result in results.items() for kind in ('selected', 'last')]
        fields = ('dataset', 'arm', 'stage', 'step', 'threshold', *CLASSIFICATION_METRICS,
                  'brier', 'mean_probability', 'teacher_kl', 'teacher_repr_mse', 'teacher_correlation')
        write_csv(root / 'metrics.csv', fields, ((r.get(f) for f in fields) for r in rows), lineterminator='\n')
    contrasts = []
    for arm, reference in PAIRS:
        for dataset in DATASETS:
            if (dataset, arm) in results and (dataset, reference) in results:
                a, b = (results[dataset, key]['selected'] for key in (arm, reference))
                contrasts.append(dict(dataset=dataset, arm=arm, reference=reference,
                                      **{m: a[m] - b[m] for m in (*CLASSIFICATION_METRICS, 'brier')}))
    if contrasts:
        write_csv(root / 'contrasts.csv', tuple(contrasts[0]), (r.values() for r in contrasts), lineterminator='\n')

    lines = ['# 两个交叉拟合方案的验证结果', '',
             f'已完成 {len(results)}/{len(status)} 个组别。表中选定阶段以验证 PR-AUC 决定，完整结果见 [指标表](metrics.csv)。', '']
    for idea, arms in ARMS.items():
        title = 'Idea 1 交叉判别蒸馏' if idea == 'distill' else 'Idea 2 交叉预测辅助风险'
        lines += [f'## {title}', '', '| 数据集 | 组别 | 状态 | PR-AUC | ROC-AUC | MCC | F1 | Precision | Recall | 末步 PR-AUC |',
                  '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for dataset in DATASETS:
            for arm in arms:
                result = results.get((dataset, arm))
                row = [dataset, arm, status[dataset, arm]]
                if result:
                    row[2] = f'[{row[2]}]({dataset}/{idea}/{arm}/final.json)'
                    row += [f"{result['selected'][key]:.5f}" for key in ('pr_auc', 'roc_auc', 'mcc', 'f1', 'precision', 'recall')]
                    row.append(f"{result['last']['pr_auc']:.5f}")
                else:
                    row += ['—'] * 7
                lines.append('| ' + ' | '.join(row) + ' |')
        lines.append('')

    lines += ['## 消融与横向比较', '', '| 对照 | ReVeal ΔPR-AUC | Devign ΔPR-AUC | DiverseVul ΔPR-AUC |',
              '|---|---:|---:|---:|']
    for arm, ref in PAIRS:
        delta = {r['dataset']: r['pr_auc'] for r in contrasts if r['arm'] == arm and r['reference'] == ref}
        lines.append('| ' + ' | '.join([f'{arm} − {ref}'] + [f'{delta[d]:+.5f}' if d in delta else '—' for d in DATASETS]) + ' |')
    lines += ['', '下表按验证 PR-AUC 在已完成的各方向学生中取最高值。', '',
              '| 数据集 | A3 教师 PR-AUC | 蒸馏学生最高值 | B0 PN PR-AUC | 风险方法 B2–B13 最高值 |',
              '|---|---:|---:|---:|---:|']
    for ds in DATASETS:
        cells = []
        for block in (('A3',), ARMS['distill'][5:], ('B0',), ARMS['risk'][2:]):
            candidates = [results[ds, arm] for arm in block if (ds, arm) in results]
            best = max(candidates, key=lambda r: r['selected']['pr_auc']) if candidates else None
            cells.append(f"{best['selected']['pr_auc']:.5f} ({best['arm']})" if best else '—')
        lines.append('| ' + ' | '.join([ds, *cells]) + ' |')
    lines += ['', '## 训练动态与推理开销', '',
              '单组 JSON 保存 25%、50%、75%、100% 的验证指标、选定阶段、末步结果、分段梯度和损失。'
              '[有界校正阶段表](bounded_stages.csv) 汇总 B0、B4、B7、B8、B9 的验证指标和梯度诊断。'
              '[状态感知校正阶段表](state_adaptive_stages.csv) 汇总 B10–B13 及对应基线。', '',
              '| 数据集 | 组别 | 训练秒数 | 参数量 | 推理毫秒／函数 |', '|---|---|---:|---:|---:|']
    for (dataset, arm), r in results.items():
        inference = r.get('inference')
        if inference:
            duration = f"{r['usage']['seconds']:.1f}" if 'usage' in r else '—'
            lines.append(f"| {dataset} | {arm} | {duration} | {inference['parameters']:,} | "
                         f"{inference['latency_ms_per_function']:.3f} |")
    lines += ['', '## 蒸馏诊断', '',
              '| 数据集 | 组别 | 验证教师相关性 | 验证 KL | 验证判别 MSE | 末段 KL 梯度 | 末段 MSE 梯度 |',
              '|---|---|---:|---:|---:|---:|---:|']
    for ds in DATASETS:
        for arm in ARMS['distill'][5:]:
            result = results.get((ds, arm))
            if result:
                selected, end = result['selected'], result['usage']['quarter_means'][-1]
                r = selected['teacher_correlation']
                correlation = f'{r:.4f}' if r is not None else '—'
                lines.append(f"| {ds} | {arm} | {correlation} | {selected['teacher_kl']:.5f} | "
                             f"{selected['teacher_repr_mse']:.5f} | {end['cls_kl_gradient']:.5f} | "
                             f"{end['cls_mse_gradient']:.5f} |")
    lines += ['', '梯度为两个蒸馏分量各自在学生 CLS 处的范数。训练秒数按学生流程度量，教师准备独立于各学生对照。',
              '', '## 预测辅助风险诊断', '',
              '| 数据集 | 辅助预测 | 训练内 PR-AUC | 折外 PR-AUC | 验证 PR-AUC | 验证 Brier |',
              '|---|---|---:|---:|---:|---:|']
    for ds in DATASETS:
        quality = root / ds / 'risk' / 'teacher_quality.json'
        if quality.is_file():
            q = read(quality)
            for source, l in [('native', 'fold'), ('enhanced', 'enhanced')]:
                v, fold = q['valid_' + source], q['labeled_' + l]
                inside = f"{q['labeled_in']['pr_auc']:.5f}" if source == 'native' else '—'
                lines.append(f"| {ds} | {source} | {inside} | {fold['pr_auc']:.5f} | {v['pr_auc']:.5f} | {v['brier']:.5f} |")
    lines += ['', '| 数据集 | 校正组 | 末段 λ | 末段辅助梯度比 | 负目标占比 | 最大绝对 logit |',
              '|---|---|---:|---:|---:|---:|']
    for ds in DATASETS:
        for arm in ('B3', 'B4', 'B5', 'B6', *BOUNDED, *STATE_EXPERIMENT):
            result = results.get((ds, arm))
            if result:
                phases = result['usage']['quarter_means']
                end = phases[-1]
                negative = sum(p['negative_objective'] * p['updates'] for p in phases) / result['usage']['steps']
                maximum = max(p['max_abs_logit'] for p in phases)
                lines.append(f"| {ds} | {arm} | {end['lambda_value']:.4f} | {end['effective_aux_ratio']:.4f} | "
                             f"{negative:.2%} | {maximum:.2f} |")
    lines += ['', '主要假设采用配对差值判断。', '']
    for arm, ref, message in [('A7', 'A3', '联合蒸馏保留集成性能'), ('A7', 'A4', '联合蒸馏优于直接参数平均'),
                              ('A7', 'A8', '额外未标记代码的蒸馏价值'), ('B4', 'B0', '折外校正相对监督的增益'),
                              ('B4', 'B3', '严格折外预测相对训练内预测的增益'), ('B5', 'B4', '自适应权重的增益'),
                              ('B6', 'B4', '增强教师的增益')]:
        deltas = [r['pr_auc'] for r in contrasts if r['arm'] == arm and r['reference'] == ref]
        if deltas:
            lines.append(f'- {message}（{arm} − {ref}）在 {sum(x > 0 for x in deltas)}/{len(deltas)} 个已配对数据集为正，平均增量 {sum(deltas)/len(deltas):+.5f}。')
    for ds in DATASETS:
        risk = results.get((ds, 'B4'))
        if risk:
            q = risk['usage']['quarter_means'][-1]
            lines.append(f"- {ds} 的 B4 末段共有 {q['negative_objective']:.1%} 更新为负目标，辅助梯度与监督梯度的范数比"
                         f"均值为 {q['effective_aux_ratio']:.2f}，验证选定值到末步的 PR-AUC 变化为 "
                         f"{risk['last']['pr_auc'] - risk['selected']['pr_auc']:+.5f}。")
    lines += ['', '单模型保存与加载检查见各组 `reload_exact`。比较仅使用种子 42 的验证集。', '']
    (root / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-complete', action='store_true')
    args = parser.parse_args()
    summarize()
    if args.verify_complete:
        verify_complete(ROOT)

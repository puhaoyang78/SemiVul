"""Check the complete experiment matrix and compute post-training risk diagnostics."""

from collections import defaultdict
from math import ceil, isfinite
from statistics import mean, stdev

import numpy as np
import torch

from scripts.crossfit_ssl_data import CrossFitInputs
from scripts.run_baseline_benchmarks import SEEDS
from scripts.run_cfkd import ROOT as CFKD
from scripts.run_crossfit_ssl import BATCH, DATASETS
from scripts.run_icvul import read_csv, write_csv
from scripts.run_matched_pnu_crossfit import FOLDS, HEADS, MODES, ROOT, fold_schedules
from scripts.run_pnu_representation import read
from scripts.summarize_cfkd import BASELINES, aggregate
from src.evaluation import CLASSIFICATION_METRICS as METRICS

ARMS = dict(zip(((mode, head) for head in HEADS for mode in MODES), range(1, 7), strict=True))
NAMES = ('PN + 同折头', 'PNU + 同折头', 'Matched PNU + 同折头',
         'PN + 交叉拟合', 'PNU + 交叉拟合', 'Matched PNU + 交叉拟合')
TITLES = dict(reveal='ReVeal', devign='Devign', diversevul='DiverseVul')
DIAGNOSTICS = ('cosine_distance', 'negative_cancellation_mae', 'raw_positive_risk_mae',
               'clipped_positive_risk_mae', 'clipped_positive_risk_bias', 'clipping_rate',
               'true_positive_rate', 'no_positive_batch_rate')


def write(name, rows):
    columns = tuple(rows[0])
    write_csv(ROOT / f'{name}.csv', columns, ((r.get(k) for k in columns) for r in rows), lineterminator='\n')


def checkpoints(result, steps):
    valid = result['validation']
    if ([r['step'] for r in valid] != [ceil(steps*k/4) for k in range(1, 5)]
            or result['selected'] != max(valid, key=lambda x: x['pr_auc'])):
        raise ValueError('Checkpoint stages or validation selection differ')
    return valid


def collect():
    rows, stages = [], []
    for ds in DATASETS:
        for seed in SEEDS:
            out = ROOT / ds / f'seed{seed}'
            cfg = read(out / 'config.json')['cfkd']
            steps = cfg['fold_training']['steps']
            for mode in MODES:
                for fold in FOLDS:
                    d = out / mode / 'encoders' / fold
                    result = read(d / 'selection.json')
                    with_u = mode != 'pn'
                    fold_cfg = read(d / 'config.json')
                    if (result['usage']['sample_draws'] != dict(positive=8*steps, negative=8*steps,
                                                                unlabeled=(16*steps if with_u else 0))
                            or result['usage']['updates'] != steps
                            or fold_cfg['objective'] != ('nnnu' if with_u else 'pn')
                            or fold_cfg['uses_unlabeled'] != with_u
                            or fold_cfg['classification'] != dict(cfg['fold_training'],
                                                                  batch_size=32 if with_u else 16)
                            or result['usage']['prior'] != cfg['folds'][fold]['1']/sum(cfg['folds'][fold].values())
                            or not (d / 'selected/model.safetensors').is_file()):
                        raise ValueError(f'Encoder training or selection differs in {d}')
                    checkpoints(result, steps)
                for scheme in HEADS:
                    d = out / mode / scheme
                    arm = ARMS[mode, scheme]
                    test = read(d / 'test.json')
                    teacher = read(d / 'teacher.json')
                    student = read(d / 'student/final.json')
                    student_cfg = read(d / 'student/config.json')
                    usage = student['usage']
                    if (not student['reload_exact'] or usage['steps'] != cfg['steps']
                            or usage['labeled_draws'] != 0 or usage['unlabeled_draws'] != 0
                            or usage['label_ignored_draws'] != cfg['steps']*BATCH
                            or student_cfg['model'] != cfg['fold_training']['model']
                            or student_cfg['distillation_phase'] != 'teacher_to_student'
                            or not student_cfg['feature_distillation']
                            or not (d / 'head.pt').is_file()):
                        raise ValueError(f'Distillation protocol differs in {d}')
                    n_pos = sum(n['1'] for n in cfg['folds'].values())
                    n_neg = sum(n['0'] for n in cfg['folds'].values())
                    for kind, result, budget in [('teacher', teacher, steps), ('student', student, cfg['steps'])]:
                        chosen = result['selected']
                        for split, scores in [('valid', chosen), ('test', test[kind])]:
                            if scores['threshold'] != chosen['threshold'] or not all(isfinite(scores[k]) for k in METRICS):
                                raise ValueError(f'Invalid {split} scores or threshold in {d}')
                            rows.append(dict(dataset=ds, seed=seed, arm=arm, encoder=mode, head=scheme, model=kind,
                                             split=split, step=chosen['step'], visible_positive=n_pos,
                                             visible_negative=n_neg, threshold=scores['threshold'],
                                             **{k: scores[k] for k in METRICS}))
                        for quarter, score in enumerate(checkpoints(result, budget), 1):
                            stages.append(dict(dataset=ds, seed=seed, arm=arm, model=kind, step=score['step'],
                                               percent=25*quarter, selected=score == chosen,
                                               **{k: score[k] for k in (*METRICS, 'threshold')}))
    return rows, stages


def batch_risks(logits, truth, prior):
    loss = np.logaddexp(0, -np.asarray(logits, dtype=np.float64))
    n, u = loss[:, 8:16], loss[:, 16:]
    a = (u*truth).mean(axis=1)
    b = (u*(1-truth)).mean(axis=1)
    c = (1-prior)*n.mean(axis=1)
    raw = u.mean(axis=1)-c
    np.testing.assert_allclose(raw-a, b-c, atol=1e-12)
    clipped = np.maximum(raw, 0)
    return raw, dict(negative_cancellation_mae=np.abs(b-c).mean(),
                     raw_positive_risk_mae=np.abs(raw-a).mean(),
                     clipped_positive_risk_mae=np.abs(clipped-a).mean(),
                     clipped_positive_risk_bias=(clipped-a).mean(), clipping_rate=(raw < 0).mean(),
                     true_positive_rate=truth.mean(), no_positive_batch_rate=(truth.sum(axis=1) == 0).mean())


def diagnose():
    """Read the true U labels only after every checkpoint and threshold is locked."""
    rows = []
    for ds in DATASETS:
        for seed in SEEDS:
            out = ROOT / ds / f'seed{seed}'
            data = CrossFitInputs(ds, out, torch.device('cpu'), seed)
            data.cfg = read(out / 'config.json')['cfkd']['fold_training']
            with np.load(out / 'matching/batches.npz') as match:
                for fold, labels in zip(FOLDS, (data.a, data.b), strict=True):
                    _, _, u = fold_schedules(data, labels)
                    perm = match[f'{fold}_order']
                    np.testing.assert_array_equal(np.sort(perm), np.arange(len(u)))
                    np.testing.assert_array_equal(np.sort(u[perm].ravel()), np.sort(u.ravel()))
                    if set(u.ravel()) & data.labels.keys():
                        raise ValueError('A visible label entered the diagnostic U schedule')
                    for mode, order, side in [('pnu', np.arange(len(u)), 'natural'),
                                              ('matched_pnu', perm, 'matched')]:
                        directory = out / mode / 'encoders' / fold
                        y = np.asarray([[data.rows[i].label for i in batch] for batch in u[order]])
                        margin = np.load(directory / 'training_margins.npy')
                        if margin.shape != (len(u), 32):
                            raise ValueError(f'Invalid training margins in {directory}')
                        result = read(directory / 'selection.json')
                        raw, errors = batch_risks(margin, y, result['usage']['prior'])
                        reference = [float(r['nu_correction']) for r in read_csv(directory / 'risks.csv')]
                        np.testing.assert_allclose(raw, reference, atol=2e-6)
                        rows.append(dict(dataset=ds, seed=seed, fold=fold, encoder=mode,
                                         updates=len(u), unique_u=np.unique(u).size,
                                         cosine_distance=float(match[f'{fold}_{side}'].mean()),
                                         **{k: float(v) for k, v in errors.items()}))
    return rows


def summaries(rows, risks):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['dataset'], r['arm'], r['model'], r['split']].append(r)
    table = [dict(dataset=d, arm=a, method=NAMES[a-1], model=m, split=s, seeds=len(group),
                  **aggregate(group)) for (d, a, m, s), group in sorted(grouped.items())]
    idx = {(r['dataset'], r['seed'], r['model'], r['split'], r['arm']): r for r in rows}
    pairs = []
    cfkd = {(r['dataset'], int(r['seed']), r['split']): r for r in read_csv(CFKD / 'metrics.csv') if r['method']=='CFKD'}
    keys = sorted({k[:4] for k in idx})
    for d, seed, kind, split in keys:
        a = {i: idx[d, seed, kind, split, i] for i in range(1, 7)}
        contrasts = {'⑤−④': (5, 4), '⑥−⑤': (6, 5), '⑥−③': (6, 3), '②−①': (2, 1), '③−②': (3, 2)}
        differences = {name: {k: a[right][k]-a[left][k] for k in METRICS}
                       for name, (right, left) in contrasts.items()}
        differences['(⑤−④)−(②−①)'] = {k: differences['⑤−④'][k]-differences['②−①'][k] for k in METRICS}
        if kind == 'student':
            differences['⑥−CFKD'] = {k: a[6][k]-float(cfkd[d, seed, split][k]) for k in METRICS}
        pairs.extend(dict(dataset=d, seed=seed, model=kind, split=split, comparison=name, **v)
                     for name, v in differences.items())
    risk_summary = []
    for ds in DATASETS:
        for mode in MODES[1:]:
            for key in DIAGNOSTICS:
                per_seed = [mean(r[key] for r in risks if (r['dataset'], r['seed'], r['encoder']) == (ds, seed, mode))
                            for seed in SEEDS]
                risk_summary.append(dict(dataset=ds, encoder=mode, metric=key, mean=mean(per_seed), std=stdev(per_seed)))
    return table, pairs, risk_summary


def report(results, pairs, risks, baselines):
    def fmt(result, metric):
        return f"{result[metric+'_mean']:.5f} ± {result[metric+'_std']:.5f}"

    lines = ['## 三种子结果', '',
             '表内为均值与样本标准差。六项指标和两个划分的完整数值见 [aggregate.csv](aggregate.csv)。', '',
             '| 数据集 | 方法 | 教师验证 PR-AUC | 教师测试 PR-AUC | 学生验证 PR-AUC | 学生测试 PR-AUC | 学生测试 MCC |',
             '|---|---|---:|---:|---:|---:|---:|']
    rows = {(r['dataset'], r['arm'], r['model'], r['split']): r for r in results}
    for ds in DATASETS:
        for arm in range(1, 7):
            tv, tt, sv, st = (rows[ds, arm, kind, split] for kind in ('teacher', 'student') for split in ('valid', 'test'))
            lines.append('| ' + ' | '.join([TITLES[ds], NAMES[arm-1], *(fmt(x, 'pr_auc') for x in (tv, tt, sv, st)),
                                            fmt(st, 'mcc')]) + ' |')

    lines += ['', '### 学生配对差值', '', '括号为测试 PR-AUC 的正增益种子数。', '',
              '| 对照 | ReVeal | Devign | DiverseVul |', '|---|---:|---:|---:|']
    for name in ('⑤−④', '⑥−⑤', '⑥−③', '②−①', '③−②', '(⑤−④)−(②−①)', '⑥−CFKD'):
        cells = []
        for ds in DATASETS:
            scores = [x['pr_auc'] for x in pairs if (x['dataset'],x['model'],x['split'],x['comparison']) ==
                      (ds,'student','test',name)]
            cells.append(f'{mean(scores):+.5f}（{sum(x>0 for x in scores)}/3）')
        lines.append('| ' + ' | '.join([name, *cells]) + ' |')

    lines += ['', '### 训练批次风险诊断', '',
              '每个种子先对两折取均值，再汇总三个种子。风险来自各自训练轨迹中更新前的 logits。', '',
              '| 数据集 | 方法 | 批次余弦距离 | 负例抵消 MAE | 截断后正例风险 MAE | 截断率 |',
              '|---|---|---:|---:|---:|---:|']
    idx = {(r['dataset'],r['encoder'],r['metric']): r for r in risks}
    for ds in DATASETS:
        for mode in MODES[1:]:
            fs = [idx[ds,mode,k] for k in ('cosine_distance','negative_cancellation_mae',
                                          'clipped_positive_risk_mae','clipping_rate')]
            lines.append('| ' + ' | '.join([TITLES[ds], mode, *(f"{r['mean']:.5f} ± {r['std']:.5f}" for r in fs)]) + ' |')

    lines += ['', '### 已有同条件基线', '',
              '沿用 10% 标记与原划分。历史统一跑法与种子 42 的后续正式复现分别记录。PILOT 仅使用正标签。', '',
              '| 数据集 | 方法 | 协议 | 有效种子 | 测试 PR-AUC | 测试 MCC |', '|---|---|---|---:|---:|---:|']
    for r in baselines:
        if r['protocol'] not in ('CFKD','archived unified CodeBERT'):
            continue
        pr, mcc = (f"{float(r[k+'_mean']):.5f} ± {float(r[k+'_std']):.5f}" for k in ('pr_auc','mcc'))
        lines.append('| ' + ' | '.join((TITLES[r['dataset']], r['method'], r['protocol'],
                                       r['evaluated_seeds'], pr, mcc)) + ' |')
    lines += ['', '所有历史协议的测试结果见 [baseline_tests.csv](baseline_tests.csv)。', '']
    path = ROOT / 'README.md'
    prefix = path.read_text().split('## 三种子结果', 1)[0].rstrip()
    path.write_text(prefix+'\n\n'+'\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    rows, stages = collect()
    assert len(rows) == 216 and len(stages) == 432
    risks = diagnose()
    assert len(risks) == 36
    table, pairs, risk_summary = summaries(rows, risks)
    methods = {'CFKD', *BASELINES.values()}
    baselines = [r for r in read_csv(CFKD/'baseline_aggregate.csv') if r['method'] in methods]
    tests = [r for r in read_csv(CFKD/'baseline_tests.csv') if r['method'] in methods]
    for key, data in [('metrics', rows), ('validation_stages', stages), ('aggregate', table),
                      ('paired_differences', pairs), ('risk_diagnostics', risks),
                      ('risk_aggregate', risk_summary), ('baseline_tests', tests)]:
        write(key, data)
    report(table, pairs, risk_summary, baselines)
    print(f'Verified {len(rows)//4} configurations, {len(stages)} validation stages and {len(risks)} fold diagnostics.')

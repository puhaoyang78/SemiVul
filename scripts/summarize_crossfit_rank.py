"""Recheck the selected stages and report matched test contrasts and post-selection diagnostics."""

import argparse
from math import ceil
from statistics import mean, stdev

import numpy as np

from scripts.run_crossfit_rank import ARMS, BEFORE, CFKD, DATASETS, MAIN, ROOT, SEEDS, inputs, read, schedule
from scripts.run_crossfit_ssl import step_orders
from scripts.run_icvul import write_csv
from src.evaluation import CLASSIFICATION_METRICS as KEYS, evaluate, validation_threshold

NAMES = {BEFORE:'Stage 1 Only', 'pn':'PN Continuation', 'pnu':'Standard PNU', 'ssl':'Standard SSL',
         'global_pu':'Global PU-Rank', 'local_pn':'Local PN-Rank', 'local_pu':'Local PU-Rank',
         'cflr':'CFLR', 'cfrst':'CFRST', 'cfrst_shuffled':'CFRST-Shuffled'}


def table(name, records):
    if records:
        keys = list(dict.fromkeys(k for r in records for k in r))
        write_csv(ROOT/f'{name}.csv', keys, ([r.get(k,'') for k in keys] for r in records), lineterminator='\n')


def measures(values):
    stats = dict(n_seeds=len(values), seeds=','.join(str(x['seed']) for x in values))
    for k in KEYS:
        scores = [v[k] for v in values]
        stats[k] = mean(scores)
        stats[k+'_sd'] = stdev(scores) if len(scores)>1 else None
    return stats


def result(dataset, seed, arm, folder, base):
    run = read(folder/'final.json')
    test = read(folder/'test.json')
    best = max(run['validation'], key=lambda v:v['pr_auc'])
    steps = read(base/'config.json')['steps']
    checkpoint = run['checkpoint']
    if (best != run['selected'] or not run['reload_exact'] or best['threshold'] != test['threshold']
            or (test['dataset'],test['seed'],test['method']) != (dataset,seed,arm)
            or [v['step'] for v in run['validation']] != [ceil(steps*i/4) for i in range(1,5)]
            or run['usage']['steps'] != steps):
        raise ValueError(f'Selection mismatch in {folder}')
    if arm != BEFORE:
        cfg = read(folder/'config.json')
        origin = folder
        if 'reused_from' in run:
            origin = folder.parent/'cflr'
            if arm!='local_pu' or run['reused_from']!=str(origin) or best!=read(origin/'final.json')['selected']:
                raise ValueError(f'Invalid reuse in {folder}')
        if (cfg['model'] != read(base/BEFORE/'final.json')['checkpoint'] or not cfg['frozen_head']
                or cfg['steps'] != steps or cfg['seed'] != seed or run['usage']['labeled_draws'] != steps*16
                or checkpoint != str(origin/f"update_{best['step']}")):
            raise ValueError(f'Mismatched continuation in {folder}')
    return dict(dataset=dataset,seed=seed,method=arm,step=best['step'],validation_pr_auc=best['pr_auc'],
                threshold=test['threshold'],test_count=test['n'],test_positive=test['positives'],
                **{k:test[k] for k in KEYS},checkpoint=checkpoint,reused_from=run.get('reused_from'),
                **{k:v for k,v in run['usage'].items() if k!='quarter_means'})


def fraction(number, total):
    return float(number/total) if total else None


def tie_boundaries(groups, teacher, truth):
    """Post-selection check of stable tie breaking before any relative-score filtering."""
    total = tied = correct = wrong = 0
    expected_correct = expected_wrong = 0.
    for cell in np.unique(groups.T,axis=0):
        ids = np.flatnonzero((groups.T==cell).all(1))
        ids = ids[np.argsort(teacher[ids],kind='stable')]
        starts = np.r_[0, np.flatnonzero(np.diff(teacher[ids]))+1]
        sizes = np.diff(np.r_[starts, len(ids)])
        positive = np.add.reduceat(truth[ids],starts)/sizes
        # Each boundary takes the last row of one tie block and first row of the next.
        low, high = truth[ids[starts[1:]-1]], truth[ids[starts[1:]]]
        total += len(low)
        tied += int(((sizes[:-1]>1) | (sizes[1:]>1)).sum())
        correct += int((high>low).sum())
        wrong += int((high<low).sum())
        expected_correct += float(((1-positive[:-1])*positive[1:]).sum())
        expected_wrong += float((positive[:-1]*(1-positive[1:])).sum())
    return dict(boundaries=total, boundaries_with_ties=tied, stable_cross_class=correct+wrong,
                stable_correct=correct, stable_accuracy=fraction(correct,correct+wrong),
                uniform_cross_class=expected_correct+expected_wrong, uniform_correct=expected_correct,
                uniform_accuracy=fraction(expected_correct,expected_correct+expected_wrong))


def diagnose(dataset, seed, path):
    # Called only when all nine continuation arms and all seeds of this dataset are selected.
    data, _, _, cfg = inputs(dataset,seed,'cpu')
    test_ids = data.splits['test']
    y = np.array([data.rows[i].label for i in test_ids])
    for arm in ARMS:
        folder = path/arm
        saved = read(folder/'test.json')
        check = read(folder/'final.json')
        if 'reused_from' in check:
            folder = path/'cflr'
        for phase in check['validation']:
            p = np.load(folder/f"update_{phase['step']}/validation.npy")
            np.testing.assert_allclose(validation_threshold(data.y_valid,p),phase['threshold'])
            np.testing.assert_allclose(evaluate(data.y_valid,p,phase['threshold'])['pr_auc'],phase['pr_auc'])
        test = evaluate(y,np.load(folder/'test.npy'),saved['threshold'])
        np.testing.assert_allclose([test[k] for k in KEYS],[saved[k] for k in KEYS])
    truth = np.asarray([data.rows[i].label for i in data.pool])
    steps = cfg['steps']
    _, u, _ = step_orders(data,steps)
    uy = truth[np.searchsorted(data.pool,u)]
    shared = dict(dataset=dataset,seed=seed)
    with np.load(path/'relations.npz') as cache:
        for key, ids in data.target_ids().items():
            np.testing.assert_array_equal(cache[key],ids)
        global_rate = float((uy==0).mean())
        for arm in ('global_pu','local_pu','cflr'):
            if arm == 'global_pu':
                count, hits = uy.size*8, int((uy==0).sum())*8
                weighted = global_rate
            else:
                _, (w,_), usage = schedule(data,arm,steps,cache)
                mask = uy[:,None,:] != np.repeat([1,0],8)[None,:,None]
                count, hits = usage['comparisons'], int(np.count_nonzero(w[mask]))
                weighted = fraction(w[mask].sum(dtype=float),w.sum(dtype=float))
            rate = fraction(hits,count)
            yield dict(**shared,method=arm,comparisons=count,cross_class=hits,same_class=count-hits,
                       cross_class_rate=rate,same_class_rate=fraction(count-hits,count),
                       weighted_cross_class_rate=weighted,delta_vs_global=rate-global_rate if count else None)
        for arm in ('cfrst','cfrst_shuffled'):
            (_, draws, _), _, _ = schedule(data,arm,steps,cache)
            pairs = np.unique(np.searchsorted(data.pool,draws).reshape(-1,2),axis=0)
            high, low = pairs.T
            different = truth[high] != truth[low]
            relative_right = truth[high]>truth[low]
            agrees = cache['teacher'][high]>cache['teacher'][low]
            teacher_right = different & (agrees==relative_right)
            teacher_errors = different & ~teacher_right
            fixed = int((teacher_errors & relative_right).sum())
            added = int((teacher_right & ~relative_right).sum())
            boundaries = tie_boundaries(cache['gu'],cache['teacher'],truth) if arm=='cfrst' else {}
            yield dict(**shared,**boundaries,method=arm,comparisons=len(pairs),cross_class=int(different.sum()),
                       same_class=int((~different).sum()),cross_class_rate=float(different.mean()),
                       teacher_errors=int(teacher_errors.sum()),teacher_correct=int(teacher_right.sum()),
                       fixed=fixed,added=added,correction_rate=fraction(fixed,teacher_errors.sum()),
                       new_error_rate=fraction(added,teacher_right.sum()),
                       relative_accuracy=fraction(relative_right.sum(),different.sum()),
                       teacher_accuracy=fraction(teacher_right.sum(),different.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    metrics, aggregates, deltas, contrasts, diagnostics, preparation, groups = [], [], [], [], [], [], []
    for dataset in DATASETS:
        by_arm = {a:{} for a in NAMES}
        for seed in SEEDS:
            base = CFKD/dataset/f'seed{seed}'
            out = ROOT/dataset/f'seed{seed}'
            if (out/'preparation.json').exists():
                prep = read(out/'preparation.json')
                for branch in ('TA','TB'):
                    for group in prep[branch]['groups']:
                        groups.append(dict(dataset=dataset,seed=seed,branch=branch,**group))
                for a in ('cfrst','cfrst_shuffled'):
                    preparation.append(dict(dataset=dataset,seed=seed,method=a,**prep[a],
                                            shared_seconds=prep['seconds'],shared_peak_mib=prep['peak_mib']))
            for arm in NAMES:
                folder = (base if arm==BEFORE else out)/arm
                if not (folder/'test.json').exists():
                    if args.partial:
                        continue
                    raise FileNotFoundError(folder/'test.json')
                entry = result(dataset,seed,arm,folder,base)
                metrics.append(entry)
                by_arm[arm][seed] = entry
        for arm, values in by_arm.items():
            if values:
                aggregates.append(dict(dataset=dataset,method=arm,**measures(list(values.values()))))
        for arm in MAIN:
            for ref in NAMES:
                if ref == arm:
                    continue
                pairs = [dict(dataset=dataset,method=arm,reference=ref,seed=seed,
                              **{k:by_arm[arm][seed][k]-by_arm[ref][seed][k] for k in KEYS})
                         for seed in SEEDS if seed in by_arm[arm] and seed in by_arm[ref]]
                if pairs:
                    deltas.extend(pairs)
                    contrasts.append(dict(dataset=dataset,method=arm,reference=ref,**measures(pairs),
                                          **{k+'_wins':sum(p[k]>0 for p in pairs) for k in KEYS}))
        if all(len(v)==len(SEEDS) for v in by_arm.values()):
            for seed in SEEDS:
                diagnostics.extend(diagnose(dataset,seed,ROOT/dataset/f'seed{seed}'))
    for name, rows in [('metrics',metrics),('aggregate',aggregates),('paired',deltas),('contrasts',contrasts),
                       ('groups',groups),('pairs',preparation),('diagnostics',diagnostics)]:
        table(name,rows)
    report = ROOT/'README.md'
    marker = '<!-- rank tables -->'
    intro, _ = report.read_text().split(marker)
    lines = [intro+marker,'',f'已有 {len(metrics)}/90 组测试成绩，含 9 个第一阶段模型。仅汇总已完成的种子，单种子不计算标准差。',
             '', '| 数据集 | 方法 | 种子数 | MCC | F1 | Precision | Recall | ROC-AUC | PR-AUC |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in aggregates:
        values = [f'{r[k]:.4f}' + (f" ± {r[k+'_sd']:.4f}" if r['n_seeds']>1 else '') for k in KEYS]
        lines.append(f"| {r['dataset']} | {NAMES[r['method']]} | {r['n_seeds']} | "+' | '.join(values)+' |')
    lines.extend(['','### 同种子配对差值','','差值为新方法减对照。括号中是严格胜出的种子数。','',
                  '| 数据集 | 方法 | 对照 | ΔMCC | ΔPR-AUC |','|---|---|---|---:|---:|'])
    for c in contrasts:
        values = [f"{c[k]:+.4f} ({c[k+'_wins']}/{c['n_seeds']})" for k in ('mcc','pr_auc')]
        lines.append(f"| {c['dataset']} | {NAMES[c['method']]} | {NAMES[c['reference']]} | "+' | '.join(values)+' |')
    lines += ['', '### 对照判断','']
    for d in DATASETS:
        for a in MAIN:
            refs = ['pn','pnu','ssl']+(['global_pu','local_pn','local_pu'] if a=='cflr' else ['cfrst_shuffled'])
            matched = [r for r in contrasts if r['dataset']==d and r['method']==a and r['reference'] in refs
                       and r['n_seeds']==len(SEEDS)]
            if len(matched)!=len(refs):
                lines.append(f"- {d} {NAMES[a]} 尚缺完整的三种子配对对照。")
                continue
            text = []
            for k in ('mcc','pr_auc'):
                missed = [NAMES[r['reference']] for r in matched if r[k]<=0]
                text.append(k+' 均值'+('未超过 '+'、'.join(missed) if missed else '超过全部指定对照'))
            lines.append(f"- {d} {NAMES[a]} 的"+'，'.join(text)+'。')
    if diagnostics:
        lines += ['', '### 训练关系的事后诊断', '', '[逐种子分母与诊断指标](diagnostics.csv)。只读取已完成全部方法及选模的数据集。','',
                  '| 数据集 | 种子 | 方法 | 关系数 | 异类占比 | 异类排序准确率 | 教师准确率 | 纠正率 | 新增错误率 |',
                  '|---|---:|---|---:|---:|---:|---:|---:|---:|']
        for r in diagnostics:
            v = [f'{r[k]:.4f}' if r.get(k) is not None else '—' for k in
                 ('cross_class_rate','relative_accuracy','teacher_accuracy','correction_rate','new_error_rate')]
            lines.append(f"| {r['dataset']} | {r['seed']} | {NAMES[r['method']]} | {r['comparisons']} | "+' | '.join(v)+' |')
        lines += ['', '### 教师同分与相邻配对', '',
                  '在区域交集内，先检查所有相邻不同教师分数的分界，再考虑相对分数筛选。稳定排序取低分块最后一行与高分块第一行。若同分块内部行序和类别有关，即使排除了同分对，两个端点仍可能有偏。均匀列按块内各取一行时的期望正确数除以期望异类数计算。该诊断不改变训练关系，也不代表重新训练的结果。','',
                  '| 数据集 | 种子 | 分界数 | 涉及同分块 | 稳定排序异类数 | 教师准确率 | 块内均匀时教师准确率 |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for r in diagnostics:
            if r['method']=='cfrst':
                values = [f'{r[k]:.4f}' if r[k] is not None else '—' for k in ('stable_accuracy','uniform_accuracy')]
                lines.append(f"| {r['dataset']} | {r['seed']} | {r['boundaries']} | {r['boundaries_with_ties']} | "
                             f"{r['stable_cross_class']} | "+' | '.join(values)+' |')
    report.write_text('\n'.join(lines)+'\n')
    print(len(metrics),'test results,',len(deltas),'paired differences,',len(diagnostics),'diagnostics')


if __name__=='__main__':
    main()

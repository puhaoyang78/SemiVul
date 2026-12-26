"""Recompute selected CrossVul tests and pair them with verified formal runs."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from src.data import DATASETS, RATES, SEEDS, labels_for, split_ids
from src.evaluation import CLASSIFICATION_METRICS, measures, validation_threshold
from src.io_utils import read_csv, read_json, table, write_csv

ROOT = Path('results')
METHODS = {'crossvul': 'CrossVul', 'within': 'w/o Cross-Fitting', 'ensemble': 'w/o Distillation',
           'direct': 'Direct CF-KD', 'unfrozen': 'w/o Head Freezing'}
KEYS = (*CLASSIFICATION_METRICS, 'hits_100', 'recall_fpr_1pct')
BASE = ('Supervised', 'Standard SSL', 'PNU', 'LP', 'PILOT', 'SSVD')
TITLES = dict(reveal='ReVeal', devign='Devign', diversevul='DiverseVul')


def experiment(dataset, seed, rate, method, parts):
    out = ROOT/'vulfold'/dataset/f'seed{seed}/label{rate}'
    folder = out/method
    if not (folder/'test.json').exists():
        return
    cfg = read_json(out/'config.json')
    train = read_json(folder/'training.json')
    selection = train['selected']
    assignments = read_csv(out/'folds.csv')
    labels = labels_for(dataset, seed, rate)
    if (len(assignments) != len(labels) or {int(r['source_row']): int(r['label']) for r in assignments} != labels
            or (cfg['dataset'], cfg['seed'], cfg['percent'], cfg['samples']) != (dataset, seed, rate, len(labels))):
        raise ValueError(f'Wrong training membership in {out}')
    if method != 'ensemble':
        expected = [(cfg['student']['steps']*k+3)//4 for k in range(1,5)]
        if [r['step'] for r in train['validation']]!=expected:
            raise ValueError(f'Unexpected validation steps in {folder}')
        if (not train['reload_exact'] or len(train['validation']) != 4
                or selection != max(train['validation'], key=lambda r: r['pr_auc'])
                or train['draws'] != len(labels)*9 or train['steps'] != 9*((len(labels)+31)//32)):
            raise ValueError(f'Invalid training or selection record in {folder}')
    if method in ('direct','unfrozen'):
        direct = method=='direct'
        if (train['student'] != dict(cfg['student'], mse=0. if direct else 1.) or not train['head_updated']
                or train['head_dropout'] or train['head_initialization'] != ('fresh' if direct else 'shared')):
            raise ValueError(f'Unexpected student control in {folder}')
        if direct:
            targets = read_csv(folder/'targets.csv')
            if ([(r['source_row'],r['teacher']) for r in targets] !=
                    [(r['source_row'],'EB' if r['fold']=='A' else 'EA') for r in assignments]
                    or not all(0<=float(r['probability'])<=1 for r in targets)):
                raise ValueError(f'Invalid out-of-fold targets in {folder}')
    report = read_json(folder/'test.json')
    for split, record in (('valid', selection), ('test', report)):
        rows = read_csv(folder/f'{split}.csv')
        if [int(r['source_row']) for r in rows] != parts[split]:
            raise ValueError(f'Wrong {split} IDs in {folder}')
        prob = np.array([float(r['probability']) for r in rows])
        truth = np.array([int(r['label']) for r in rows])
        if split == 'valid' and validation_threshold(truth, prob) != selection['threshold']:
            raise ValueError(f'Wrong threshold in {folder}')
        for k, value in measures(truth, prob, selection['threshold']).items():
            if abs(record[k]-value) > 1e-12:
                raise ValueError(f'Invalid {split} {k} in {folder}')
    components = ('preparation_seconds','encoder_seconds','features_seconds','head_seconds','target_seconds','seconds')
    if not np.isclose(train['total_seconds'],sum(train.get(k,0) for k in components)):
        raise ValueError(f'Incorrect training time in {folder}')
    return dict(dataset=dataset, seed=seed, percent=rate, method=METHODS[method], status='complete',
                **report, training_seconds=train['total_seconds'], time_source='stage_timer', peak_mib=train['peak_mib'],
                **{k:train.get(k,0) for k in components[:-1]},
                distillation_seconds=train['seconds'] if method!='ensemble' else 0,
                ensemble_validation_seconds=train['seconds'] if method=='ensemble' else 0,
                updates=sum(cfg[k]['steps'] for k in ('EA','EB'))+train['steps']+
                        (0 if method=='direct' else cfg['head']['steps']),
                selected_step=selection.get('step'), valid_pr_auc=selection['pr_auc'],
                selection_policy='fixed_ensemble' if method=='ensemble' else 'max_valid_pr_auc_earliest')


def baselines():
    runs = read_csv(ROOT/'formal/seed_runs.csv')
    path = ROOT/'formal/inference.csv'
    costs = {r['checkpoint']: r for r in read_csv(path)} if path.is_file() else {}
    identity = ('dataset','seed','percent','method')
    source = {tuple(r[k] for k in identity): r for r in runs}
    for row in read_csv(ROOT/'formal/seed_metrics.csv'):
        if row['view'] != 'test':
            continue
        run = source[tuple(row[k] for k in identity)]
        method = row['method']
        if row['status'].startswith('teacher_only'):
            method = 'SSVD teacher only'
        meta = read_json(Path(run['predictions'].replace('_predictions.csv', '.json')))
        (tn, fp), (fn, tp) = meta['test']['confusion_matrix']
        if method not in ('PILOT','SSVD','SSVD teacher only'):
            if (not run.get('selection_policy') or
                    (method!='Full Supervised' and '/epochs/' not in run['config'])):
                raise ValueError('Rebuild the formal index with scripts.analyze_formal --partial')
        if run.get('selection_policy'):
            cost = read_json(Path(run['config']).parent/'usage.json')['inference']
            if cost['n']!=int(row['n']):
                raise ValueError(f"Test count mismatch for {run['checkpoint']}")
            cost = dict(cost,**{k:row[k] for k in (*identity,'n')})
        else:
            cost = costs.get(run['checkpoint'])
        if cost and any(cost[k] != row[k] for k in (*identity, 'n')):
            raise ValueError(f"Inconsistent inference record for {run['checkpoint']}")
        timing = {k: cost[k] for k in ('encoders','parameters','inference_seconds','ms_per_function',
                                        'peak_inference_mib')} if cost else {}
        yield dict(dataset=row['dataset'], seed=int(row['seed']), percent=int(row['percent']),
                   method=method, status=row['status'], n=int(row['n']), positives=int(row['positives']),
                   **{k: float(row[k]) for k in ('threshold', *KEYS)}, tn=tn, fp=fp, fn=fn, tp=tp,
                   predicted_positive_rate=(tp+fp)/int(row['n']), training_seconds=run['seconds'],
                   time_source=run['time_source'], peak_mib=run['peak_mib'], valid_pr_auc=meta['valid']['pr_auc'],
                   selection_policy=run.get('selection_policy') or 'official',
                   selected_step=run.get('selected_step'),selected_round=run.get('selected_round'),
                   selected_epoch=run.get('selected_epoch'),updates=run['updates'],
                   **{k:run.get(k) for k in ('preparation_seconds','teacher_seconds','continuation_seconds',
                                             'pseudo_seconds','feature_seconds','graph_seconds','propagation_seconds')},
                   validation_seconds=run.get('validation_seconds'),**timing)


def aggregate(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row['dataset'], row['percent'], row[field]].append(row)
    result = []
    for (dataset, rate, method), records in groups.items():
        seeds = [r['seed'] for r in records]
        if len(set(seeds)) != len(records):
            raise ValueError('Duplicate seed')
        out = dict(dataset=dataset, percent=rate, n_seeds=len(seeds), seeds=','.join(map(str, seeds)))
        out[field] = method
        for k in KEYS:
            values = [r[k] for r in records]
            out[k] = mean(values)
            out[k+'_sd'] = stdev(values) if len(values) > 1 else None
            if field == 'control':
                out[k+'_wins'] = sum(v > 0 for v in values)
        result.append(out)
    return result


def first_round(tests):
    index = {(r['dataset'], r['percent'], r['method']): r for r in tests if r['seed']==42}
    lines = ['## 首轮独立测试对照（种子 42）', '',
             '每行使用同一组标记编号。Δ 为 CrossVul 减去该行在相应指标上最高的有效同预算基线，'
             '按未舍入的数值计算。正值表示 CrossVul 领先。单种子结果不代表三种子均值。', '',
             'SSVD 的 † 表示只得到教师，— 表示未生成有效检查点。两种情况都不参与该行最强对照的计算。', '']
    scores = [('pr_auc', 'PR-AUC'), ('mcc', 'MCC'), ('f1', 'F1')]
    for key, title in scores:
        lines.extend([f'### {title}', '',
                      '| 数据集 | 标记 | Supervised | Standard SSL | PNU | LP | PILOT | SSVD | CrossVul | Δ |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for dataset in DATASETS:
            for rate in RATES:
                main = index.get((dataset, rate, 'CrossVul'))
                if not main:
                    continue
                controls = [index.get((dataset, rate, name)) for name in BASE]
                cells = [f'{r[key]:.5f}' if r else '—' for r in controls]
                teacher = index.get((dataset, rate, 'SSVD teacher only'))
                if teacher:
                    cells[-1] = f"{teacher[key]:.5f}†"
                top = max((r[key] for r in controls if r),default=None)
                gain = '—' if top is None else f'{main[key]-top:+.5f}'
                lines.append(f'| {TITLES[dataset]} | {rate}% | ' + ' | '.join(cells) +
                             f" | {main[key]:.5f} | {gain} |")
        lines.append('')
    lines.extend(['### 100% Supervised 参考', '', '| 数据集 | PR-AUC | MCC | F1 |', '|---|---:|---:|---:|'])
    for dataset in DATASETS:
        ref = index.get((dataset, 100, 'Full Supervised'))
        if ref:
            lines.append(f'| {TITLES[dataset]} | ' + ' | '.join(f'{ref[k]:.5f}' for k, _ in scores) + ' |')
    return lines


def render(summary, tests, pairs):
    index = {(r['dataset'],r['percent'],r['method']): r for r in summary}
    def cell(r, key):
        if not r:
            return '—'
        return f'{r[key]:.5f}' + (f" ± {r[key+'_sd']:.5f}" if r[key+'_sd'] is not None else '')
    main = [r for r in tests if r['method']=='CrossVul']
    progress = sum(r['seed']==42 for r in main)
    columns = ('pr_auc','mcc','f1','precision','recall','roc_auc','hits_100','recall_fpr_1pct')
    header = 'n | PR-AUC | MCC | F1 | Precision | Recall | ROC-AUC | Hit@100 | Recall@1% FPR |'
    text = ['# CrossVul 独立测试集结果', '',
            f'主实验完成 {len(main)}/27，种子 42 完成 {progress}/9。'
            f'三项额外消融完成 {sum(r["method"].startswith("w/o") for r in tests)}/27。'
            f'Direct CF-KD 完成 {sum(r["method"]=="Direct CF-KD" for r in tests)}/9。', '',
            'VulFold 在本仓库沿用 CrossVul 名称。Supervised、Standard SSL 和 LP 在初始教师及三轮末选模，'
            'PNU 按四个均衡采样轮末选模，VulFold 按学生训练的25%、50%、75%、100% 进度点选模。100% Supervised 从五轮中选择。均取验证 PR-AUC 最高者，并列取最早。'
            'PILOT、SSVD 保持官方规则。本表不读取旧步数协议的成绩或时间。', '',
            '[逐种子、混淆矩阵与成本](per_seed.csv) · [均值与样本标准差](aggregate.csv) · '
            '[正式基线状态](formal/README.md) · [耗时与显存](costs.csv) · [实际均衡采样](coverage.csv)', '',
            '[同种子增量](paired.csv) · [配对汇总](deltas.csv)' if pairs else '第一个主模型完成后开始配对。', '',
            'PR-AUC 为梯形积分。每项仅汇总有成绩的种子，单次结果不计算标准差。SSVD 仅教师另列。'
            '表中 — 表示未完成或无有效模型，详细原因见基线状态。', '',
            '## 主表', '', '| 数据集 | 标记 | 方法 | '+header,
            '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for dataset in DATASETS:
        for rate in (*RATES, 100):
            names = ('Full Supervised',) if rate == 100 else (*BASE, 'SSVD teacher only', 'CrossVul')
            if rate == 10:
                names = (*names[:-1], METHODS['direct'], 'CrossVul')
            for method in names:
                row = index.get((dataset,rate,method))
                if method == 'SSVD teacher only' and not row:
                    continue
                values = [cell(row,k) for k in columns]
                text.append(f"| {TITLES[dataset]} | {rate}% | {method} | {row['n_seeds'] if row else 0} | "+' | '.join(values)+' |')
    text.extend(['','## 10% 消融', '', '| 数据集 | 方法 | '+header,'|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for dataset in DATASETS:
        for method in ('CrossVul', METHODS['within'], METHODS['ensemble'], METHODS['unfrozen'], 'Supervised'):
            row = index.get((dataset,10,method))
            text.append(f"| {TITLES[dataset]} | {method} | {row['n_seeds'] if row else 0} | " +
                        ' | '.join(cell(row,k) for k in columns)+' |')
    text.extend(['', '## 同一划分的主方法减对照', '',
                 '只对两组都有成绩的相同种子做差，随后计算均值和样本标准差。不同种子数的主表均值不能直接相减。', '',
                 '| 数据集 | 标记 | 对照 | 种子 | Δ PR-AUC | Δ MCC | PR-AUC 提高次数 |','|---|---:|---|---|---:|---:|---:|'])
    for row in pairs:
        text.append(f"| {TITLES[row['dataset']]} | {row['percent']}% | {row['control']} | {row['seeds']} | "
                    f"{cell(row,'pr_auc')} | {cell(row,'mcc')} | {row['pr_auc_wins']}/{row['n_seeds']} |")
    if (ROOT/'full_paired.csv').exists():
        text.extend(['','[各预算主方法减 100% 全监督](full_paired.csv) · [跨预算参考差值汇总](full_deltas.csv)'])
    if sum(r['percent']==5 and r['method'] in ('CrossVul','Supervised','Standard SSL','LP','PNU') for r in tests)==45:
        text.extend(['','[5% 逐种子指标、学习曲线和 VulFold 新旧协议配对](five_percent/README.md)'])
    if progress == len(DATASETS)*len(RATES):
        text.extend(['', *first_round(tests)])
    (ROOT/'README.md').write_text('\n'.join(text)+'\n')


def full_comparisons(rows, main):
    # The 100% reference uses more supervision and is never a same-budget control.
    full = {(r['dataset'],r['seed']):r for r in rows if r['method']=='Full Supervised'}
    pairs = []
    for (dataset,rate,seed),row in main.items():
        ref = full.get((dataset,seed))
        if ref:
            pairs.append(dict(dataset=dataset,percent=rate,seed=seed,control='Full Supervised (100%)',
                              **{k:row[k]-ref[k] for k in KEYS}))
    write_pairs('full_',pairs)


def write_pairs(prefix,pairs):
    for name,values in [('paired',pairs),('deltas',aggregate(pairs,'control'))]:
        path = ROOT/f'{prefix}{name}.csv'
        if values:
            table(path,values)
        else:
            header = ('dataset','percent','seed','control',*KEYS) if name=='paired' else (
                'dataset','percent','n_seeds','seeds','control',*(k+suffix for k in KEYS for suffix in ('','_sd','_wins')))
            write_csv(path,header,[])


def check_coverage():
    actual = []
    for row in read_csv(ROOT/'sampling.csv'):
        d,s,p,role = (row[k] for k in ('dataset','seed','percent','stage'))
        if role=='PNU':
            path = ROOT/'formal'/d/f'seed{s}/label{p}/epochs/pnu/usage.json'
            key = 'sampling'
        else:
            out = ROOT/'vulfold'/d/f'seed{s}/label{p}'
            path = out/'crossvul/training.json' if role=='head' else out/role/'usage.json'
            key = 'head_epochs' if role=='head' else 'epochs'
        if not path.is_file():
            continue
        observed = read_json(path)[key][int(row['epoch'])-1]
        if any(str(v)!=row[k] for k,v in observed.items()) or observed['coverage']!=1:
            raise ValueError(f'Observed sampling differs from preflight in {path}')
        actual.append(row)
    if actual:
        table(ROOT/'coverage.csv',actual)
    else:
        write_csv(ROOT/'coverage.csv',row.keys(),[])
    print(len(actual),'balanced epochs matched the preflight')


def costs(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['dataset'],r['percent'],r['method']].append(r)
    output = []
    for (d,p,m),runs in groups.items():
        row = dict(dataset=d,percent=p,method=m,seeds=','.join(str(r['seed']) for r in runs))
        for name in ('updates','training_seconds','inference_seconds','ms_per_function','peak_mib','peak_inference_mib'):
            values = [float(r[name]) for r in runs if r.get(name) not in (None,'')]
            row[name+'_n'] = len(values)
            row[name] = mean(values) if values else None
            row[name+'_sd'] = stdev(values) if len(values)>1 else None
        output.append(row)
    table(ROOT/'costs.csv',output)


def main():
    rows = list(baselines())
    for dataset in DATASETS:
        parts = split_ids(dataset)
        for rate in RATES:
            for seed in SEEDS:
                for method in METHODS if rate == 10 else ('crossvul',):
                    result = experiment(dataset, seed, rate, method, parts)
                    if result:
                        rows.append(result)
    full = {(r['dataset'],r['percent'],r['seed']): r for r in rows if r['method']=='CrossVul'}
    pairs = []
    for row in rows:
        key = row['dataset'],row['percent'],row['seed']
        if key in full and row['method'] not in ('CrossVul','SSVD teacher only'):
            pairs.append(dict(dataset=key[0], percent=key[1], seed=key[2], control=row['method'],
                              **{k: full[key][k]-row[k] for k in KEYS}))
    check_coverage()
    costs(rows)
    full_comparisons(rows,full)
    summary = aggregate(rows,'method')
    contrasts = aggregate(pairs,'control')
    table(ROOT/'per_seed.csv',rows)
    table(ROOT/'aggregate.csv',summary)
    write_pairs('',pairs)
    render(summary, rows, contrasts)
    print(len(full), 'primary experiments,', len(pairs), 'matched comparisons')


if __name__ == '__main__':
    main()

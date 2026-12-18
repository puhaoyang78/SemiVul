"""Verify and summarize all CFKD seeds and archived 10% baseline tests."""

from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from scripts.run_cfkd import BEFORE, FULL, METHODS, NO_CF, NO_FEATURE, NO_L, NO_U, ROOT
from scripts.run_crossfit_ssl import BATCH, DATASETS
from scripts.run_factorial import SEEDS
from scripts.run_icvul import read_csv, write_csv
from scripts.run_pnu_representation import read
from src.evaluation import CLASSIFICATION_METRICS

NAMES = {FULL: 'CFKD', NO_CF: 'w/o Cross-Fitting', NO_FEATURE: 'w/o Feature Distillation',
         NO_U: 'w/o Unlabeled Data', NO_L: 'w/o Labeled Retention', BEFORE: 'Before SSL'}
BASELINES = {'supervised': 'Supervised', 'standard': 'Standard SSL', 'pilot': 'PILOT', 'ssvd': 'SSVD'}


def write(name, records):
    fields = tuple(records[0])
    write_csv(ROOT / (name + '.csv'), fields, ((r.get(k) for k in fields) for r in records), lineterminator='\n')


def collect():
    rows, stages = [], []
    for dataset in DATASETS:
        for seed in SEEDS:
            base = ROOT / dataset / f'seed{seed}'
            cfg = read(base / 'config.json')
            positive = sum(counts['1'] for counts in cfg['folds'].values())
            negative = sum(counts['0'] for counts in cfg['folds'].values())
            results = {name: read(base / name / 'final.json') for name in METHODS}
            before = results[BEFORE]['checkpoint']
            draws = cfg['steps']*BATCH
            for name, result in results.items():
                directory = base / name
                config = read(directory / 'config.json')
                usage = result['usage']
                full_exposure = name not in (BEFORE, NO_U)
                test = read(directory / 'test.json')
                valid = result['selected']
                checkpoint = Path(result['checkpoint'])
                if ((test['dataset'], test['seed'], test['method']) != (dataset, seed, name)
                        or config['steps'] != cfg['steps'] or config['seed'] != seed
                        or not result['reload_exact'] or not (checkpoint / 'model.safetensors').is_file()
                        or result['selected'] != max(result['validation'], key=lambda x: x['pr_auc'])
                        or test['threshold'] != valid['threshold']
                        or usage['steps'] != cfg['steps'] or usage['labeled_draws'] != 0
                        or usage['unlabeled_draws'] != (draws if full_exposure else 0)
                        or usage['unlabeled_distinct'] != (cfg['unlabeled_count'] if full_exposure else 0)
                        or usage['label_ignored_draws'] != (0 if name == NO_L else draws)
                        or [x['training_percent'] for x in result['validation']] != [25, 50, 75, 100]):
                    raise ValueError(f'Mismatched protocol or result for {directory}')
                if name in (FULL, NO_U, NO_L) and config['model'] != before:
                    raise ValueError(f'Matched SSL ablation has a different initializer in {directory}')
                if name != BEFORE and config['feature_distillation'] != (name != NO_FEATURE):
                    raise ValueError(f'Unexpected representation supervision in {directory}')
                if name in (NO_CF, NO_FEATURE):
                    earlier = base / 'initial_students' / name
                    early_cfg = read(earlier / 'config.json')
                    if (early_cfg['feature_distillation'] != (name != NO_FEATURE)
                            or config['model'] != read(earlier / 'final.json')['checkpoint']):
                        raise ValueError(f'Incorrect initial ablation phase in {directory}')
                if name in (NO_CF, NO_FEATURE, FULL):
                    reference = results[FULL]['usage']
                    if (usage['unpadded_tokens'] != reference['unpadded_tokens']
                            or [q['padded_tokens'] for q in usage['quarter_means']]
                            != [q['padded_tokens'] for q in reference['quarter_means']]):
                        raise ValueError(f'Mismatched exposure in {directory}')
                for split, score in (('valid', valid), ('test', test)):
                    if not all(isfinite(score[k]) for k in CLASSIFICATION_METRICS):
                        raise ValueError(f'Nonfinite {split} scores in {directory}')
                    rows.append(dict(dataset=dataset, seed=seed, method=NAMES[name], split=split,
                                     selected_step=valid['step'], selected_percent=valid['training_percent'],
                                     visible_positive=positive, visible_negative=negative,
                                     threshold=score['threshold'], **{k: score[k] for k in CLASSIFICATION_METRICS},
                                     reused=bool(result.get('reused_from')), checkpoint=str(checkpoint)))
                stages.extend(dict(dataset=dataset, seed=seed, method=NAMES[name], step=x['step'],
                                   training_percent=x['training_percent'], selected=x == valid, threshold=x['threshold'],
                                   **{k: x[k] for k in CLASSIFICATION_METRICS}) for x in result['validation'])
    return rows, stages


def summarize(rows):
    output, pairs = [], []
    for dataset in DATASETS:
        for split in ('valid', 'test'):
            local = [r for r in rows if (r['dataset'], r['split']) == (dataset, split)]
            reference = {r['seed']: r for r in local if r['method'] == NAMES[FULL]}
            for method in NAMES.values():
                group = [r for r in local if r['method'] == method]
                output.append(dict(dataset=dataset, method=method, split=split, seeds=len(group),
                                   **aggregate(group)))
                if method != NAMES[FULL]:
                    pairs.extend(dict(dataset=dataset, seed=r['seed'], comparison='CFKD − ' + method, split=split,
                                      **{k: reference[r['seed']][k]-r[k] for k in CLASSIFICATION_METRICS}) for r in group)
    write('aggregate', output)
    write('paired_differences', pairs)
    return output, pairs


def aggregate(rows):
    values = {}
    for k in CLASSIFICATION_METRICS:
        scores = [float(r[k]) for r in rows if r[k] not in (None, '')]
        values[k + '_mean'] = mean(scores) if scores else None
        values[k + '_std'] = stdev(scores) if len(scores) > 1 else None
    return values


def compare_baselines(cfkd):
    unified = Path('results/baseline_reproduction/analysis/metrics.csv')
    history = Path('results/crossfit_ssl/historical_test.csv')
    rows = []
    for r in cfkd:
        if r['split'] == 'test' and r['method'] == NAMES[FULL]:
            rows.append(dict(dataset=r['dataset'], seed=r['seed'], method=r['method'], protocol='CFKD',
                             visible_positive=r['visible_positive'], visible_negative=r['visible_negative'],
                             **{k: r[k] for k in CLASSIFICATION_METRICS}, source='metrics.csv'))
    for r in read_csv(unified):
        if r['label_pct'] == '10' and int(r['seed']) in SEEDS and r['method'] in BASELINES:
            rows.append(dict(dataset=r['dataset'], seed=int(r['seed']), method=BASELINES[r['method']],
                             protocol='archived unified CodeBERT',
                             visible_positive=r['visible_positive'], visible_negative=r['visible_negative'],
                             **{k: r[k] for k in CLASSIFICATION_METRICS}, source=str(unified)))
    for r in read_csv(history):
        if r['percent'] == '10' and (r['method'] == 'MLM → PNU'
                                    or r['method'] in BASELINES.values() and r['protocol'] == 'formal CodeBERT'):
            rows.append(dict(dataset=r['dataset'], seed=42, method=r['method'],
                             protocol=r['protocol'], visible_positive=r['positive'], visible_negative=r['negative'],
                             **{k: r[k] for k in CLASSIFICATION_METRICS}, source=r['source']))
    write('baseline_tests', rows)
    output = []
    for dataset, method, protocol in dict.fromkeys((r['dataset'], r['method'], r['protocol']) for r in rows):
        group = [r for r in rows if (r['dataset'], r['method'], r['protocol']) == (dataset, method, protocol)]
        output.append(dict(dataset=dataset, method=method, protocol=protocol,
                           evaluated_seeds=sum(r['pr_auc'] not in (None, '') for r in group),
                           **aggregate(group)))
    write('baseline_aggregate', output)
    return output


def report(results, pairs, stages, baselines):
    def fmt(row, metric):
        m, s = row[metric + '_mean'], row[metric + '_std']
        return '—' if m is None else f'{m:.4f}' if s is None else f'{m:.4f} ± {s:.4f}'

    titles = dict(reveal='ReVeal', devign='Devign', diversevul='DiverseVul')
    indexed = {(r['dataset'], r['method'], r['split']): r for r in results}
    lines = ['## 三种子结果', '',
             '均值和标准差按种子汇总，标准差采用样本标准差。测试使用验证 PR-AUC 选定的检查点及其验证 MCC 阈值。', '',
             '| 数据集 | 方法 | 验证 PR-AUC | 测试 PR-AUC | 测试 ROC-AUC | 测试 MCC |',
             '|---|---|---:|---:|---:|---:|']
    for dataset in DATASETS:
        for method in NAMES.values():
            v, t = (indexed[dataset, method, split] for split in ('valid', 'test'))
            lines.append('| ' + ' | '.join((titles[dataset], method, fmt(v, 'pr_auc'),
                                            *(fmt(t, metric) for metric in ('pr_auc', 'roc_auc', 'mcc')))) + ' |')
    lines += ['', '所有六项指标见 [三种子汇总](aggregate.csv)。', '',
              '### 配对消融', '',
              '下表为 CFKD 减对应消融的测试 PR-AUC。括号内为三个配对种子中差值为正的个数。', '',
              '| 对照 | ReVeal | Devign | DiverseVul |',
              '|---|---:|---:|---:|']
    for method in (NO_CF, NO_FEATURE, NO_U, NO_L, BEFORE):
        values = []
        for dataset in DATASETS:
            scores = [x['pr_auc'] for x in pairs if (x['dataset'], x['split'], x['comparison']) ==
                      (dataset, 'test', 'CFKD − ' + NAMES[method])]
            values.append(f'{mean(scores):+.5f}（{sum(s > 0 for s in scores)}/3）')
        lines.append('| ' + ' | '.join([NAMES[method], *values]) + ' |')
    last = {(r['dataset'], r['seed'], r['method']): r['pr_auc'] for r in stages if r['training_percent'] == 100}
    gain = [mean(last[d, seed, NAMES[FULL]]-last[d, seed, NAMES[NO_U]] for seed in SEEDS) for d in DATASETS]
    lines += ['', '在固定为 100% 更新进度的验证检查点上，CFKD 相对 w/o Unlabeled Data 的平均 PR-AUC 差值'
              + '依数据集顺序为 ' + '、'.join(f'{v:+.5f}' for v in gain) + '。两个方法的更新数和标记样本序列相同。',
              '', '### 已有测试基线', '',
              '三个种子的历史统一基线使用同一协议版本。种子 42 的后续正式复现及 MLM+PNU 单独统计。',
              'PILOT 的可见标签只有正类。DiverseVul 10% 的正式 SSVD 缺少可用教师，历史统一版预测独立列出。', '',
              '| 数据集 | 方法 | 协议 | 可用种子 | 测试 PR-AUC | 测试 MCC |',
              '|---|---|---|---:|---:|---:|']
    for b in baselines:
        lines.append('| ' + ' | '.join([titles[b['dataset']], b['method'], b['protocol'], str(b['evaluated_seeds']),
                                        fmt(b, 'pr_auc'), fmt(b, 'mcc')]) + ' |')
    lines += ['', '更多指标与原始归档路径见 [已有基线测试](baseline_tests.csv)。', '']
    path = ROOT / 'README.md'
    prefix = path.read_text(encoding='utf-8').split('## 三种子结果', 1)[0].rstrip()
    path.write_text(prefix + '\n\n' + '\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    rows, stages = collect()
    write('metrics', rows)
    write('validation_stages', stages)
    results, pairs = summarize(rows)
    baselines = compare_baselines(rows)
    report(results, pairs, stages, baselines)
    print(f'Verified {len(rows)//2} method/seed comparisons and {len(stages)} validation stages')

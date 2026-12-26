"""Verify formal checkpoints and selection records and regenerate the three comparison tables."""
import argparse
import json
from datetime import datetime
from math import ceil
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from scripts.formal_data import ARCHIVE, CODEBERT, DATASETS, RATES, ROOT, SEEDS, read_data
from src.io_utils import read_csv, write_csv
from src.evaluation import CLASSIFICATION_METRICS, budgeted_ranking, evaluate
from src.evaluation import validation_threshold
from scripts.run_baseline_benchmarks import confidence_selection

NAMES = {'full':'Full Supervised', 'supervised':'Supervised', 'standard':'Standard SSL', 'pilot':'PILOT', 'ssvd':'SSVD'}
TITLES = {'devign':'Devign','reveal':'ReVeal','diversevul':'DiverseVul'}
KEYS = (*CLASSIFICATION_METRICS, 'recall_fpr_1pct', 'hits_100')


def read(path):
    return json.loads(path.read_text())


def check(condition, path):
    if not condition:
        raise ValueError(f'Protocol or artifact mismatch in {path}')


def evaluate_saved(path, predictions, reference, split_sets):
    report = json.loads(path.read_text())
    records = read_csv(predictions)
    for split in ('valid', 'test'):
        items = [record for record in records if record['split'] == split]
        ids = [int(record['source_row']) for record in items]
        if len(ids) != len(split_sets[split]) or set(ids) != split_sets[split]:
            raise ValueError(f'Prediction membership mismatch in {predictions}')
        truth = [reference[i] for i in ids]
        if truth != [int(record['label']) for record in items]:
            raise ValueError(f'Prediction references disagree in {predictions}')
        scores = np.asarray([float(record['probability']) for record in items])
        if split == 'valid' and not np.isclose(validation_threshold(truth, scores), report['threshold']):
            raise ValueError(f'Threshold was not selected by the recorded validation rule in {path}')
        verified = evaluate(truth, scores, report['threshold'])
        if any(not np.isclose(verified[key], report[split][key]) for key in CLASSIFICATION_METRICS):
            raise ValueError(f'Cannot recompute the saved {split} metrics in {path}')
    return report


def archived(dataset, rate, rows, parts, labels, seed):
    root = ARCHIVE/dataset/f'seed{seed}'/f'label{rate}'
    if not all((root/f'{arm}.json').exists() for arm in ('supervised','standard')):
        for arm in ('supervised','standard'):
            yield arm, root, None, dict(status='pending')
        return
    check({int(a['source_row']): int(a['label']) for a in read_csv(root/'labeled.csv')}
          == {rows[i].source_row:y for i,y in labels.items()}, root)
    cfg = read(root/'config.json')
    batch = 32 if dataset=='diversevul' else 16
    steps = max(2443 if dataset=='diversevul' else 359, ceil(len(labels)/batch))
    settings = dict(model=str(CODEBERT), dataset=dataset, seed=seed, binary_bce=True, max_length=512,
                    learning_rate=2e-5, weight_decay=.01, batch_size=batch)
    for k,v in dict(settings, percent=rate, teacher_steps=steps, rounds=3, steps=256, confidence=.70,
                    panel_size=2048, visible_pn={'0':len(labels)-sum(labels.values()),'1':sum(labels.values())}).items():
        check(cfg[k]==v, root)
    teacher = root/'teacher'
    begin = root/'config.json'
    time_source = 'mtime_estimate'
    if rate==10 and cfg.get('archived_teacher'):
        teacher = Path(cfg['archived_teacher'])
        source = read(teacher.parent/'config.json')
        begin = teacher.parent/'labeled.csv'
        if dataset=='diversevul':
            check(source['split_file']=='results/event_runs/diversevul/splits.csv' and source['checkpoint']==str(teacher), teacher)
            check(all(source[k]==v for k,v in read(teacher.parent/'training_config.json').items()),teacher)
            settings.pop('dataset')
        check(all(source[k]==v for k,v in settings.items()) and source.get('teacher_steps',source['steps'])==steps
              and source.get('supcon_weight',0)==0, teacher)
        check({int(r['source_row']):int(r['label']) for r in read_csv(begin)}
              == {rows[i].source_row:y for i,y in labels.items()}, teacher)
        # Subsequent review runs could rewrite labeled.csv. Use the archived interval.
        interval, = (r for r in read_csv(ROOT/'teacher_intervals.csv') if r['teacher']==str(teacher))
        shared = (datetime.fromisoformat(interval['weights_utc']) -
                  datetime.fromisoformat(interval['start_utc'])).total_seconds()
        time_source = interval['time_source']
    else:
        if rate==30 and dataset=='diversevul':
            # The config preceded a separate SSVD run. This teacher started after writing the labels.
            begin = root/'labeled.csv'
        shared = (teacher/'model.safetensors').stat().st_mtime - begin.stat().st_mtime
    check((teacher/'model.safetensors').is_file(),teacher)
    check(shared>0,teacher)
    pool = sorted(set(parts['train'])-labels.keys())
    counts = [0,0]
    distinct = set()
    for r in (1,2,3):
        path = root/f'standard_round{r:02d}.csv'
        records = read_csv(path)
        panel = sorted(np.random.default_rng(seed+r).choice(pool,2048,replace=False))
        check([int(a['source_row']) for a in records]==[rows[i].source_row for i in panel],path)
        prob = np.array([float(a['probability']) for a in records])
        pred, _, chosen = confidence_selection(prob,.70,512)
        check(np.array_equal(pred,[int(a['prediction']) for a in records]),path)
        check(np.array_equal(np.bincount(chosen,minlength=len(records)),[int(a['times_selected']) for a in records]), path)
        distinct.update(panel[i] for i in chosen)
        for c in (0,1):
            counts[c] += int((pred[chosen]==c).sum())
        check((root/f'standard_round{r:02d}'/'model.safetensors').is_file(),root)
        check((root/('supervised' if r==3 else f'supervised_round{r:02d}')/'model.safetensors').is_file(),root)
    for arm, previous, last in [('supervised','teacher','supervised'), ('standard','supervised','standard_round03')]:
        checkpoint = root/last/'model.safetensors'
        if arm=='standard':
            check(read(root/'standard_checkpoint.json')['path']==str(checkpoint.parent),checkpoint)
        elapsed = checkpoint.stat().st_mtime - (root/f'{previous}.json').stat().st_mtime
        check(elapsed>0, checkpoint)
        resource = root/f'{arm}_usage.json'
        measured = read(resource) if resource.is_file() else {}
        yield arm,root,arm,dict(status='complete',peak_mib=measured.get('peak_mib'),updates=steps+768,rounds=3,epochs=None,teacher_updates=steps,
                              pseudo_positive=counts[1] if arm=='standard' else 0,
                              pseudo_negative=counts[0] if arm=='standard' else 0,
                              pseudo_unique=len(distinct) if arm=='standard' else 0,
                              seconds=measured.get('seconds',round(elapsed+shared,1)),
                              time_source='stage_timer' if measured else time_source,
                              continuation_seconds=round(elapsed,1), teacher_seconds=round(shared,1), checkpoint=str(checkpoint), teacher=str(teacher))


def official(dataset, rate, rows, labels, train, seed):
    for arm in ('pilot','ssvd'):
        root = ROOT/dataset/f'seed{seed}'/f'label{rate}'/arm
        if not (root/'usage.json').exists():
            yield arm,root,None,dict(status='pending')
            continue
        cfg = read(root/'config.json')
        stats = read(root/'usage.json')
        small = arm=='pilot'
        check(cfg['positive_labels']==sum(labels.values()) and cfg['negative_labels']==(0 if small else len(labels)-sum(labels.values())), root)
        history = stats['stages']
        check(sum(s['updates'] for s in history)==stats['updates'], root)
        rounds = [s for s in history if s['stage'].startswith('round' if small else 'select')]
        details = dict(peak_mib=stats.get('peak_mib'))
        if small:
            check(cfg['dataset']==dataset and cfg['percent']==rate and cfg['epoch']==5 and cfg['block_size']==512 and cfg['model']==str(CODEBERT) and cfg['seed']==seed, root)
            check([s['stage'] for s in history if s.get('epochs')==5]==['initial','retrain','mixed'],root)
            check({int(r['source_row']) for r in read_csv(root/'anchors.csv')}=={rows[i].source_row for i,y in labels.items() if y},root)
            mixed = read_csv(root/'mixed_labels.csv')
            check(len(mixed)==history[-1]['examples'] and sum(int(a['label']) for a in mixed)
                  ==cfg['positive_labels']+stats['pseudo_positive']-stats['overlap'], root/'mixed_labels.csv')
            check(len(rounds)==5 or rounds[-1]['remaining']==0,root)
            check(all(s['updates']==ceil(s['examples']/32)*s['epochs'] for s in history if 'epochs' in s),root)
            anchors = {rows[i].source_row for i,y in labels.items() if y}
            mixed_ids = {int(a['source_row']) for a in mixed}
            check(anchors <= mixed_ids <= {rows[i].source_row for i in train},root)
            details['pseudo_unique'] = len(mixed_ids-anchors)
            check(details['pseudo_unique']==stats['pseudo_positive']+stats['pseudo_negative']-stats['overlap'],root)
            status='complete'
        else:
            check(cfg['data']['slice']==dataset and cfg['data']['label_rate']==rate/100 and cfg['train']['random_seed']==seed and cfg['train']['transformers_model_name']==str(CODEBERT)
                  and cfg['data']['max_seq_len']==512 and cfg['sampling']==dict(sampling_scheme='IG_class',
                    mc_dropout_iters=20,sampling_rate=.25,eval_pool_size=8000),root)
            if not stats['checkpoint']:
                check(stats['status']=='no_teacher_checkpoint' and len(history)==1 and history[0]['saves']==0,root)
                yield arm,root,None,dict(status=stats['status'],updates=stats['updates'],seconds=stats['seconds'],
                                        time_source='stage_timer',teacher_seconds=round(history[0]['seconds'],1),
                                        teacher_updates=history[0]['updates'],student_rounds=0,student_saves=0,
                                        epochs=history[0]['epochs'],rounds=0,config=str(root/'config.json'),
                                        pseudo_positive=0,pseudo_negative=0,pseudo_unique=0,student_updates=0,**details)
                continue
            status=stats['status'] if stats['promoted'] else 'teacher_only/'+stats['status']
            pool = {rows[i].source_row for i in train if i not in labels}
            selected = set()
            for n,s in enumerate(rounds,1):
                if s['missing_class']:
                    check(s['positive']==s['negative']==0,root)
                    continue
                picks = read_csv(root/f'round_{n:02d}_selected.csv')
                current = {int(r['source_row']) for r in picks}
                check(current <= pool and current.isdisjoint(selected) and len(picks)==s['positive']+s['negative']
                      and sum(int(r['label']) for r in picks)==s['positive'],root)
                selected.update(current)
                check(len(selected)==s['distinct'],root)
            students = [s for s in history if s['stage'].startswith('student')]
            if not students:
                status = 'teacher_only/no_student_updates/'+stats['status']
            check(history[0]['updates']==ceil(len(labels)/26)*history[0]['epochs'],root)
            check(all(s['updates']==s['epochs'] for s in students),root)
            check(stats['promoted']==any(s['saves'] for s in students),root)
            check(len(rounds)<=15 and (stats['status']!='round_limit' or len(rounds)==15),root)
            details.update(pseudo_unique=len(selected),student_rounds=len(students),
                           empty_rounds=sum(s['negative']+s['positive']==0 for s in rounds),
                           student_updates=sum(s['updates'] for s in students),
                           student_saves=sum(s['saves'] for s in students),
                           promoted=stats['promoted'],teacher=str(root/'teacher.pth'))
        check(Path(stats['checkpoint']).is_file(),root)
        yield arm,root,'final',dict(status=status, updates=stats['updates'],rounds=len(rounds),
            epochs=sum(s.get('epochs',0) for s in history), teacher_updates=history[0]['updates'],
            pseudo_positive=stats['pseudo_positive'], pseudo_negative=stats['pseudo_negative'],
            seconds=round(stats['seconds'],1),time_source='stage_timer',teacher_seconds=round(history[0]['seconds'],1),
            checkpoint=stats['checkpoint'],**details)


def full_reference(dataset, seed, parts):
    root = ARCHIVE/dataset/f'seed{seed}'
    if not (root/'full.json').is_file():
        yield 'full',root,None,dict(status='pending')
        return
    cfg = read(root/'full_config.json')
    batch = 32 if dataset=='diversevul' else 16
    steps = ceil(len(parts['train'])/batch)
    settings = dict(dataset=dataset, seed=seed, model=str(CODEBERT), max_length=512, binary_bce=True,
                    batch_size=batch, steps=steps, warmup_steps=round(steps/10), learning_rate=2e-5, weight_decay=.01)
    weight = root/'full/model.safetensors'
    check(weight.is_file() and all(cfg[k]==v for k,v in settings.items()),root)
    elapsed = weight.stat().st_mtime-(root/'full_config.json').stat().st_mtime
    check(elapsed>0,root)
    yield 'full',root,'full',dict(status='complete',updates=steps,seconds=round(elapsed,1),
                                time_source='mtime_estimate',checkpoint=str(weight))


def collect(dataset, seed):
    rows, parts, budgets = read_data(dataset, seed)
    splits = {s:{rows[i].source_row for i in parts[s]} for s in ('valid','test')}
    y = {rows[i].source_row:rows[i].label for s in splits for i in parts[s]}
    views = {'test':splits['test']}
    if dataset=='reveal':
        from collections import Counter
        text = [' '.join(r.code.split()) for r in rows]
        development = {text[i] for i in parts['train']+parts['valid']}
        counts = Counter(text[i] for i in parts['test'])
        views['dedup'] = {rows[i].source_row for i in parts['test'] if text[i] not in development and counts[text[i]]==1}
        check(views['dedup'] < splits['test'],dataset)
    budgets[100] = {i:rows[i].label for i in parts['train']}
    for rate, labels in budgets.items():
        sources = (full_reference(dataset,seed,parts) if rate==100 else
                   [*archived(dataset,rate,rows,parts,labels,seed), *official(dataset,rate,rows,labels,parts['train'],seed)])
        for arm,folder,name,stats in sources:
            run = dict(dataset=dataset, seed=seed, percent=rate, method=NAMES[arm], positive=sum(labels.values()),
                       negative=0 if arm=='pilot' else len(labels)-sum(labels.values()), **stats)
            results = []
            if name:
                path = folder/f'{name}_predictions.csv'
                report = evaluate_saved(folder/f'{name}.json',path,y,splits)
                scores = {int(a['source_row']):float(a['probability']) for a in read_csv(path) if a['split']=='test'}
                run.update(threshold=report['threshold'], predictions=str(path),config=str(folder/('full_config.json' if arm=='full' else 'config.json')))
                for view, ids in views.items():
                    truth, prob = [y[i] for i in ids], np.array([scores[i] for i in ids])
                    check(((prob>=0)&(prob<=1)).all(),path)
                    met = evaluate(truth,prob,run['threshold'])
                    ranked = budgeted_ranking(truth,prob)
                    results.append(dict(dataset=dataset,seed=seed,percent=rate,method=NAMES[arm],view=view,status=run['status'],
                                        n=len(ids), positives=sum(truth),threshold=run['threshold'],
                                        **{k:met[k] for k in CLASSIFICATION_METRICS},
                                        recall_fpr_1pct=ranked['roc_recall_100bp'], hits_100=ranked['top_100_recall']*sum(truth)))
            print(dataset,seed,rate,NAMES[arm],run['status'],flush=True)
            yield run,results


def summary(groups):
    for dataset in DATASETS:
        for rate in (*RATES,100):
            for arm, name in NAMES.items():
                if (rate==100) != (arm=='full'):
                    continue
                selected = [(r, scores) for r,scores in groups if (r['dataset'],r['percent'],r['method'])==(dataset,rate,name)]
                check({r['seed'] for r,_ in selected}==set(SEEDS),dataset)
                for role in (['student','teacher_only'] if arm=='ssvd' else ['model']):
                    scores = [score for run,values in selected for score in values if score['view']=='test'
                              and (role=='teacher_only') == run['status'].startswith('teacher_only')]
                    if not scores and role=='teacher_only':
                        continue
                    row = dict(dataset=dataset, percent=rate, method=name, role=role, n=len(scores),
                               seeds=','.join(str(v['seed']) for v in scores))
                    for key in KEYS:
                        values = [v[key] for v in scores]
                        row[key] = mean(values) if values else None
                        row[key+'_sd'] = stdev(values) if len(values)>1 else None
                    yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true',help='Display explicitly pending entries while training')
    args = parser.parse_args()
    groups = [pair for dataset in DATASETS for seed in SEEDS for pair in collect(dataset, seed)]
    runs = [r for r,_ in groups]
    check(len(runs)==len(DATASETS)*len(SEEDS)*(len(RATES)*4+1),ROOT)
    pending = sum(r['status']=='pending' for r in runs)
    check(args.partial or not pending, ROOT)
    aggregate = list(summary(groups))
    for file,records in [('seed_runs',runs),('seed_metrics',[s for _,scores in groups for s in scores]),('aggregate',aggregate)]:
        keys = list(dict.fromkeys(k for r in records for k in r))
        write_csv(ROOT/f'{file}.csv', keys, ([r.get(k,'') for k in keys] for r in records))
    report = ROOT/'README.md'
    marker = '<!-- formal tables -->'
    intro, _ = report.read_text().split(marker)
    lines = [intro+marker,'',f'共 {len(runs)} 组，{pending} 组待完成。仅教师的分数单列。缺失的成绩不补零，单种子不计算样本标准差。','',
             '| 数据集 | 标记 | 方法 | 有成绩种子数 | MCC | F1 | Precision | Recall | ROC-AUC | PR-AUC |',
             '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in aggregate:
        name = row['method'] + ('（仅教师）' if row['role']=='teacher_only' else '')
        values = [('—' if not row['n'] else f'{row[k]:.4f}' + (f" ± {row[k+'_sd']:.4f}" if row['n']>1 else ''))
                  for k in CLASSIFICATION_METRICS]
        lines.append(f"| {TITLES[row['dataset']]} | {row['percent']}% | {name} | {row['n']}/3 | "+' | '.join(values)+' |')
    lines.extend(['','### 未生成学生成绩或尚未完成的组','','| 数据集 | 标记 | 种子 | 方法 | 状态 | 学生更新 |','|---|---:|---:|---|---|---:|'])
    for r in runs:
        if r['status']=='pending' or (r['method']=='SSVD' and not r.get('promoted')):
            lines.append(f"| {TITLES[r['dataset']]} | {r['percent']}% | {r['seed']} | {r['method']} | {r['status']} | {r.get('student_updates','—')} |")
    report.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()

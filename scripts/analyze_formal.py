"""Verify formal checkpoints and selection records and regenerate the three comparison tables."""
import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np

from scripts.analyze_factorial import reveal_unique_test
from scripts.analyze_pnu import evaluate_saved
from scripts.formal_data import ARCHIVE, CODEBERT, DATASETS, RATES, ROOT, read_data
from scripts.run_icvul import read_csv, write_csv
from src.evaluation import CLASSIFICATION_METRICS, budgeted_ranking, evaluate
from src.events import DIVERSE_SPLIT
from src.selection import confidence_selection

NAMES = {'supervised':'Supervised', 'standard':'Standard SSL', 'pilot':'PILOT', 'ssvd':'SSVD'}
TITLES = {'devign':'Devign','reveal':'ReVeal','diversevul':'DiverseVul'}
KEYS = (*CLASSIFICATION_METRICS, 'recall_fpr_1pct', 'hits_100')
TITLE = '## 正式基线对比，原始 CodeBERT，种子 42'
END = '<!-- end formal baselines -->'


def read(path):
    return json.loads(path.read_text())


def check(condition, path):
    if not condition:
        raise ValueError(f'Protocol or artifact mismatch in {path}')


def archived(dataset, rate, rows, parts, labels):
    root = ARCHIVE/dataset/'seed42'/f'label{rate}'
    cfg = read(root/'config.json')
    batch = 32 if dataset=='diversevul' else 16
    steps = max(2443 if dataset=='diversevul' else 359, ceil(len(labels)/batch))
    settings = dict(model=str(CODEBERT), dataset=dataset, seed=42, binary_bce=True, max_length=512,
                    learning_rate=2e-5, weight_decay=.01, batch_size=batch)
    for k,v in dict(settings, percent=rate, teacher_steps=steps, rounds=3, steps=256, confidence=.70,
                    panel_size=2048, visible_pn={'0':len(labels)-sum(labels.values()),'1':sum(labels.values())}).items():
        check(cfg[k]==v, root)
    teacher = root/'teacher'
    begin = root/'config.json'
    if rate==10:
        teacher = Path(cfg['archived_teacher'])
        source = read(teacher.parent/'config.json')
        begin = teacher.parent/'labeled.csv'
        if dataset=='diversevul':
            check(source['split_file']==str(DIVERSE_SPLIT/'splits.csv') and source['checkpoint']==str(teacher), teacher)
            settings.pop('dataset')
        check(all(source[k]==v for k,v in settings.items()) and source.get('teacher_steps',source['steps'])==steps
              and source.get('supcon_weight',0)==0, teacher)
        check({int(r['source_row']):int(r['label']) for r in read_csv(begin)}
              == {rows[i].source_row:y for i,y in labels.items()}, teacher)
    elif rate==30 and dataset=='diversevul':
        # The config preceded a separate SSVD run. This teacher started after writing the labels.
        begin = root/'labeled.csv'
    check((teacher/'model.safetensors').is_file(),teacher)
    shared = (teacher/'model.safetensors').stat().st_mtime - begin.stat().st_mtime
    check(shared>0, teacher)
    pool = sorted(set(parts['train'])-labels.keys())
    counts = [0,0]
    distinct = set()
    for r in (1,2,3):
        path = root/f'standard_round{r:02d}.csv'
        records = read_csv(path)
        panel = sorted(np.random.default_rng(42+r).choice(pool,2048,replace=False))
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
        yield arm,root,arm,dict(status='archived',updates=steps+768,rounds=3,epochs=None,teacher_updates=steps,
                              pseudo_positive=counts[1] if arm=='standard' else 0,
                              pseudo_negative=counts[0] if arm=='standard' else 0,
                              pseudo_unique=len(distinct) if arm=='standard' else 0,
                              seconds=round(elapsed+shared,1), time_source='mtime_estimate',
                              teacher_seconds=round(shared,1), checkpoint=str(checkpoint), teacher=str(teacher))


def official(dataset, rate, rows, labels, train):
    for arm in ('pilot','ssvd'):
        root = ROOT/dataset/'seed42'/f'label{rate}'/arm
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
        details = {}
        if small:
            check(cfg['epoch']==5 and cfg['block_size']==512 and cfg['model']==str(CODEBERT) and cfg['seed']==42, root)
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
            check(cfg['train']['random_seed']==42 and cfg['train']['transformers_model_name']==str(CODEBERT)
                  and cfg['data']['max_seq_len']==512 and cfg['sampling']==dict(sampling_scheme='IG_class',
                    mc_dropout_iters=20,sampling_rate=.25,eval_pool_size=8000),root)
            if not stats['checkpoint']:
                yield arm,root,None,dict(status=stats['status'],updates=stats['updates'],seconds=stats['seconds'],
                                        epochs=history[0]['epochs'],rounds=0,config=str(root/'config.json'),
                                        pseudo_positive=0,pseudo_negative=0,student_updates=0)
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


def collect(dataset):
    rows, parts, budgets = read_data(dataset)
    splits = {s:{rows[i].source_row for i in parts[s]} for s in ('valid','test')}
    y = {rows[i].source_row:rows[i].label for s in splits for i in parts[s]}
    views = {'test':splits['test']}
    if dataset=='reveal':
        views['dedup'] = reveal_unique_test()
        check(views['dedup'] < splits['test'],dataset)
    for rate, labels in budgets.items():
        sources = [*archived(dataset,rate,rows,parts,labels), *official(dataset,rate,rows,labels,parts['train'])]
        for arm,folder,name,stats in sources:
            run = dict(dataset=dataset, percent=rate, method=NAMES[arm], positive=sum(labels.values()),
                       negative=0 if arm=='pilot' else len(labels)-sum(labels.values()), **stats)
            results = []
            if name:
                path = folder/f'{name}_predictions.csv'
                report = evaluate_saved(folder/f'{name}.json',path,y,splits)
                scores = {int(a['source_row']):float(a['probability']) for a in read_csv(path) if a['split']=='test'}
                run.update(threshold=report['threshold'], predictions=str(path),config=str(folder/'config.json'))
                for view, ids in views.items():
                    truth, prob = [y[i] for i in ids], np.array([scores[i] for i in ids])
                    check(((prob>=0)&(prob<=1)).all(),path)
                    met = evaluate(truth,prob,run['threshold'])
                    ranked = budgeted_ranking(truth,prob)
                    results.append(dict(dataset=dataset,percent=rate,method=NAMES[arm],view=view,status=run['status'],
                                        n=len(ids), positives=sum(truth),threshold=run['threshold'],
                                        **{k:met[k] for k in CLASSIFICATION_METRICS},
                                        recall_fpr_1pct=ranked['roc_recall_100bp'], hits_100=ranked['top_100_recall']*sum(truth)))
            print(dataset,rate,NAMES[arm],run['status'],flush=True)
            yield run,results


def tables(groups):
    lines = []
    for rate in RATES:
        lines.extend([f'### {rate}% 标注', '', '| 数据集 | 方法 | 可见正 / 负 | MCC | F1 | Precision | Recall | ROC-AUC | PR-AUC | R@1% | Hit@100 |',
                      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for run,scores in groups:
            if run['percent']!=rate:
                continue
            method = run['method']
            if run['status'].startswith('teacher_only'):
                method += '（仅教师）'
            if 'failed' in run['status']:
                method += '（训练失败）'
            for s in scores or [None]:
                dataset = TITLES[run['dataset']] + (' 去重' if s and s['view']=='dedup' else '')
                values = [f'{s[k]:.4f}' for k in KEYS[:-1]]+[f'{s["hits_100"]:.2f}'] if s else [run['status']]+['—']*7
                lines.append(f"| {dataset} | {method} | {run['positive']} / {run['negative']} | "+' | '.join(values)+' |')
        lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true',help='Display explicitly pending entries while training')
    args = parser.parse_args()
    groups = [pair for dataset in DATASETS for pair in collect(dataset)]
    check(len(groups)==36 and (args.partial or all(r['status']!='pending' for r,_ in groups)), ROOT)
    for file,records in [('runs',[r for r,_ in groups]),('metrics',[s for _,scores in groups for s in scores])]:
        keys = list(dict.fromkeys(k for r in records for k in r))
        write_csv(ROOT/f'{file}.csv', keys, ([r.get(k,'') for k in keys] for r in records), lineterminator='\n')
    report = Path('results/README.md')
    text = report.read_text()
    before, after = text.split('### 5% 标注\n',1) if TITLE in text else (None,None)
    if before is None or TITLE not in before or END not in after:
        raise ValueError('Missing formal section in results/README.md')
    report.write_text(before+tables(groups)+'\n'+END+after.split(END,1)[1])


if __name__=='__main__':
    main()

"""Summarize context recovery, frozen CLS readout and matched transfer effects."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr
from transformers import AutoTokenizer

from scripts.diagnose_context import RADIUS, ROOT
from scripts.diagnose_pretraining import ROOT as PREVIOUS, checkpoints
from scripts.diagnose_transfer import arms
from scripts.run_icvul import CODEBERT, read_csv, write_csv
from scripts.run_pnu import DATASETS, SEED
from scripts.run_pnu_tapt import MLM

MODELS = ('L','U','All','All5')
VIEWS = ('crop','local_position','local32','full')
TITLES = ('ReVeal','Devign','DiverseVul')


def save(path, records):
    write_csv(path,tuple(records[0]),(r.values() for r in records),lineterminator='\n')


def verify_exposure(dataset):
    sources = {'L':'labeled_train','U':'unlabeled_train','All':'all_train'}
    for name,folder in checkpoints(dataset).items():
        cfg = json.loads((folder/'config.json').read_text())
        if cfg['mlm']!=MLM or cfg['mlm_source']!=sources[name]:
            raise ValueError(f'Wrong continued-pretraining comparison in {folder}')
    plans = arms(dataset)
    fields = ('updates','prior','sample_draws','unique_samples','tokens')
    for rate in (5,10):
        names = [n for n,(_,p) in plans.items() if p==rate]
        exposures = []
        for name in names:
            path,_ = plans[name]
            data = json.loads(path.with_name(path.name+'_usage.json').read_text())
            exposures.append(tuple(data[k] for k in fields))
        if any(u!=exposures[0] for u in exposures):
            raise ValueError(f'Unmatched classification exposures for {dataset} at {rate}%')
    raw,_ = plans['raw_full']
    adapted,_ = plans['All_full']
    from_raw = json.loads(raw.with_name('full_config.json').read_text())
    from_mlm = json.loads((adapted.parent/'config.json').read_text())
    if any(from_mlm[k]!=v for k,v in from_raw.items()):
        raise ValueError(f'Mismatched full-label controls for {dataset}')


def numbers(rows, key):
    return np.asarray([float(r[key]) for r in rows])


def choice(gap):
    return np.where(np.abs(gap)<=1e-5,.5,gap>0)


def hits(rows):
    return np.array([r['hit']=='True' for r in rows])


def ci(values):
    rng = np.random.default_rng(SEED)
    resample = values[rng.integers(len(values),size=(2000,len(values)))].mean(1)
    return np.quantile(resample,[.025,.975])


def context(dataset, out, tokenizer):
    blocks, audits = {}, []
    for model in MODELS:
        records = read_csv(out/f'context_{model}.csv')
        blocks[model] = {}
        for kind in ('contrast','ordinary'):
            for view in (VIEWS if kind=='contrast' else ('crop','full')):
                rows = [r for r in records if (r['kind'],r['view'])==(kind,view)]
                blocks[model][kind,view] = rows
                correct = hits(rows)
                rank = choice(numbers(rows,'gap'))
                cls_rank = choice(numbers(rows,'cls_gap'))
                paired = kind=='contrast'
                subset = (numbers(rows,'target_outside')==0) & (numbers(rows,'alternative_outside')==0)
                audits.append(dict(dataset=dataset,model=model,kind=kind,view=view,n=len(rows),
                    accuracy=correct.mean(),ce=numbers(rows,'ce').mean(),
                    choice=rank.mean() if paired else '',both=(rank.reshape(-1,2)==1).all(1).mean() if paired else '',
                    cls_choice=cls_rank.mean() if paired else '',
                    cls_both=(cls_rank.reshape(-1,2)==1).all(1).mean() if paired else '',
                    no_repeat_n=int(subset.sum()),
                    no_repeat_choice=rank[subset].mean() if paired and subset.any() else ''))
                if paired and view=='crop':
                    if not np.allclose(numbers(rows,'gap').reshape(-1,2).sum(1),0,atol=1e-5):
                        raise ValueError('Identical short windows should enforce opposite crop scores')
    base = blocks['L']['contrast','full']
    if any(tokenizer.decode([int(r['target'])]).strip()==tokenizer.decode([int(r['alternative'])]).strip()
           for r in base):
        raise ValueError('Pair matched targets differing only in whitespace')
    paired_ids = lambda rows: [(r['pair'],r['source_row'],r['target_pos'],r['target'],r['alternative']) for r in rows]
    if any(paired_ids(base)!=paired_ids(blocks[m]['contrast',v]) for m in MODELS for v in VIEWS):
        raise ValueError('Mismatched pair membership or targets')
    changes = []
    for model in MODELS:
        cases = blocks[model]
        crop,full = (cases['contrast',v] for v in ('crop','full'))
        a,b = map(hits,(crop,full))
        full_choice = choice(numbers(full,'gap'))
        full_cls = choice(numbers(full,'cls_gap'))
        delta = (full_choice-choice(numbers(crop,'gap'))).reshape(-1,2).mean(1)
        lo,hi = ci(delta)
        changes.append(dict(dataset=dataset,model=model,pairs=len(delta),delta_choice=delta.mean(),
                            low=lo,high=hi,rescued=(~a&b).mean(),harmed=(a&~b).mean(),
                            cls_delta=full_cls.mean()-.5))
    for model in ('U','All','All5'):
        for key in ('gap','cls_gap'):
            a = choice(numbers(base,key))
            b = choice(numbers(blocks[model]['contrast','full'],key))
            delta = (b-a).reshape(-1,2).mean(1)
            lo,hi = ci(delta)
            changes.append(dict(dataset=dataset,model=f'{model}-L:{key}',pairs=len(delta),delta_choice=delta.mean(),
                                low=lo,high=hi,rescued='',harmed='',cls_delta=''))

    pair_meta = read_csv(out/'pairs.csv')
    a = choice(numbers(base,'gap')).reshape(-1,2)
    chosen = blocks['All']['contrast','full']
    b = choice(numbers(chosen,'gap')).reshape(-1,2)
    c = hits(blocks['All']['contrast','crop']).reshape(-1,2)
    d = hits(chosen).reshape(-1,2)
    # Pick the first seeded pair in each predeclared outcome category, with its reference IDs.
    categories = {'context_rescue':(~c&d).all(1), 'corpus_gain':(b==1).all(1)&~(a==1).all(1),
                  'corpus_regression':(a==1).all(1)&~(b==1).all(1),
                  'context_harm':(c&~d).any(1)}
    examples = []
    with np.load(PREVIOUS/dataset/'validation.npz') as saved:
        lookup = {k:x for k,x in zip(saved['ids'],saved['x'],strict=True)}
    for category,mask in categories.items():
        if not mask.any():
            continue
        k = np.flatnonzero(mask)[0]
        for i in (2*k,2*k+1):
            row = chosen[i]
            source, pos = int(row['source_row']),int(row['target_pos'])
            x = lookup[source][pos-RADIUS:pos+RADIUS+1].copy()
            x[RADIUS] = tokenizer.mask_token_id
            examples.append(dict(dataset=dataset,case=category,project=pair_meta[k]['project'],
                                 pair=int(k),row=source,target_position=pos,
                                 window=repr(tokenizer.decode(x.tolist())),
                                 target=repr(tokenizer.decode([int(row['target'])])),
                                 alternative=repr(tokenizer.decode([int(row['alternative'])])),
                                 other_target_occurrences=row['target_outside'],
                                 local_top1=int(c[k,i%2]),full_top1=int(d[k,i%2]),
                                 L_gap=base[i]['gap'],All_gap=row['gap'],All_cls_gap=row['cls_gap']))
    return audits,changes,examples


def factorial(records):
    by = {(r['dataset'],r['model'],r['kind'],r['split']):float(r['pr_auc']) for r in records}
    effects = []
    for dataset in DATASETS:
        for kind,split in [('CLS','valid'),('archived_head','valid_clean')]:
            def get(name):
                return by[dataset,name,kind,split]
            def diff(name,left,right):
                effects.append(dict(dataset=dataset,kind=kind,contrast=name,delta_pr_auc=get(left)-get(right)))
            for obj in ('pn','pnu'):
                diff(f'L-raw:{obj}',f'L_{obj}5',f'raw_{obj}5')
                diff(f'U-L:{obj}',f'U_{obj}5',f'L_{obj}5')
                diff(f'All-L:{obj}',f'All_{obj}5',f'L_{obj}5')
                diff(f'All5-All:{obj}',f'All5_{obj}5',f'All_{obj}5')
            for model in ('raw','L','U','All','All5'):
                diff(f'PNU-PN:{model}',f'{model}_pnu5',f'{model}_pn5')
            for model in ('U','All'):
                effects.append(dict(dataset=dataset,kind=kind,contrast=f'({model}-L)x(PNU-PN)',
                   delta_pr_auc=(get(f'{model}_pnu5')-get(f'{model}_pn5'))-(get('L_pnu5')-get('L_pn5'))))
            for model in ('raw','All'):
                diff(f'PN10-PN5:{model}',f'{model}_pn10',f'{model}_pn5')
                diff(f'full-PN10:{model}',f'{model}_full',f'{model}_pn10')
    return effects


def correlations(dataset,out):
    """Compare paired recovery changes to improvements on each function."""
    base = PREVIOUS/dataset
    with np.load(base/'validation.npz') as v, np.load(base/'recovery_L.npz') as left, np.load(base/'recovery_All.npz') as right:
        n = v['mask'].sum(1)
        improvement = np.bincount(np.repeat(np.arange(len(n)),n),
                                  left['ce']-right['ce'],minlength=len(n))/n
        lookup = dict(zip(v['ids'],improvement,strict=True))
    result, examples = [], []
    for obj in ('pn','pnu'):
        left,right = (read_csv(out/f'probe_{arm}_{obj}5.csv') for arm in ('L','All'))
        ids = [int(r['source_row']) for r in left]
        y = numbers(left,'label')
        if ids!=[int(r['source_row']) for r in right] or not np.array_equal(y,numbers(right,'label')):
            raise ValueError('Mismatch in per-function transfer cohort')
        change = np.array([lookup[i] for i in ids])
        for field in ('cls_margin','native_probability'):
            before,after = numbers(left,field),numbers(right,field)
            delta = (after-before)*(2*y-1)
            rank_delta = (rankdata(after)-rankdata(before))*(2*y-1)/len(y)
            for key,improvement in [(field,delta),(field+'_rank',rank_delta)]:
                for group,mask in [('all',np.ones(len(y),bool)),('negative',y==0),('positive',y==1)]:
                    result.append(dict(dataset=dataset,objective=obj,score=key,group=group,n=int(mask.sum()),
                        spearman=float(spearmanr(change[mask],improvement[mask]).statistic)))
            if field=='native_probability':
                for name,condition in [('aligned',delta>.01),('counterexample',delta<-.01)]:
                    eligible = np.flatnonzero((change>.05)&condition)
                    if len(eligible):
                        i = eligible[np.argmax(change[eligible])]
                        examples.append(dict(dataset=dataset,objective=obj,case=name,row=ids[i],label=int(y[i]),
                                             recovery_ce_drop=change[i],L_probability=left[i][field],
                                             All_probability=right[i][field]))
    return result,examples


def plot(lex, reconstruction, rep):
    fig, axes = plt.subplots(1,3,figsize=(12.8,3.9),constrained_layout=True)
    for dataset,label in zip(DATASETS,TITLES,strict=True):
        a = {r['corpus']:float(r['ambiguity_rate'])*100 for r in lex if r['dataset']==dataset}
        axes[0].plot(('L','All seen','All pool'),[a[n] for n in ('L','All_seen','All')],marker='o',label=label)
        selected = {(r['model'],r['view']):float(r['choice'])*100 for r in reconstruction
                   if r['dataset']==dataset and r['kind']=='contrast'}
        axes[1].plot(('Crop','±4 + pos.','±32 + pos.','Full'),
                     [selected['All',v] for v in VIEWS],marker='o',label=label)
        metric = {r['model']:float(r['pr_auc']) for r in rep
                  if r['dataset']==dataset and r['kind']=='CLS' and r['split']=='valid'}
        names = ('raw','All','All_pn5','All_pnu5','All_pn10','All_full')
        axes[2].plot(('Raw','MLM','PN5','PNU5','PN10','Full'),[metric[n]-metric['raw'] for n in names],
                     marker='o',label=label)
    for ax,title,y in zip(axes,('Training coverage of contrast templates','Two-choice MLM recovery','Fixed CLS readout on validation'),
                          ('Multi-target query templates (%)','Accuracy (%)','PR-AUC change vs CodeBERT'),strict=True):
        ax.set_title(title,fontsize=10)
        ax.set_ylabel(y)
        ax.grid(axis='y',alpha=.25)
    axes[0].legend(frameon=False)
    axes[1].tick_params(axis='x',labelrotation=25)
    axes[2].tick_params(axis='x',labelrotation=25)
    fig.savefig(ROOT/'diagnostics.png',dpi=160)


def main():
    tokenizer = AutoTokenizer.from_pretrained(CODEBERT,local_files_only=True)
    lex, recon, changes, examples, rep, cor, transfer_cases = [],[],[],[],[],[],[]
    for dataset in DATASETS:
        verify_exposure(dataset)
        out = ROOT/dataset
        a,b,c = context(dataset,out,tokenizer)
        lex.extend(read_csv(out/'lexical.csv'))
        recon.extend(a)
        changes.extend(b)
        examples.extend(c)
        rep.extend(read_csv(out/'transfer.csv'))
        scores,cases = correlations(dataset,out)
        cor.extend(scores)
        transfer_cases.extend(cases)
    for file,records in [('lexical',lex),('recovery',recon),('paired_changes',changes),('examples',examples),
                         ('representation',rep),('factorial',factorial(rep)),('correlations',cor),
                         ('transfer_examples',transfer_cases)]:
        save(ROOT/f'{file}.csv',records)
    plot(lex,recon,rep)


if __name__=='__main__':
    main()

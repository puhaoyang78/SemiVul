"""Aggregate validation-only recovery, paired ranking and training-pool coverage."""
import csv

import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

from scripts.analyze_factorial import read_json
from scripts.diagnose_pretraining import ROOT, checkpoints
from scripts.run_baseline_benchmarks import OUTPUT as UNIFIED
from scripts.run_icvul import read_csv, write_csv
from scripts.run_pnu import DATASETS, ROOT as PNU
from scripts.run_pnu_rank import OUTPUT as RAW
from scripts.run_pnu_representativeness import ROOT as ALL


def validation(path):
    with path.open(newline='') as f:
        return [r for r in csv.DictReader(f) if r['split']=='valid']


def predictions(dataset, out, ids):
    suffix = dataset+'/seed42'
    full = UNIFIED/suffix
    adapted = ALL/suffix
    paths = {'raw5':(RAW/suffix/'label5','pn'), 'all5':(adapted/'label5/random','pn'),
             'raw10':(out,'raw10'), 'all10':(adapted/'label10','pn'),
             'raw100':(full,'full'), 'all100':(adapted/'label100','full')}
    for arm,path in checkpoints(dataset).items():
        if arm!='All':
            for objective in ('pn','pnu'):
                paths[arm+'_'+objective] = (path,'tapt_'+objective)
    ref = {int(r['source_row']):int(r['label']) for r in validation(PNU/suffix/'reference_labels.csv')}
    p = {}
    for name,(folder,arm) in paths.items():
        records = validation(folder/f'{arm}_predictions.csv')
        observed = {int(r['source_row']):int(r['label']) for r in records}
        if len(records)!=len(ref) or observed!=ref:
            raise ValueError(f'Validation references differ in {folder}/{arm}')
        by_id = {int(r['source_row']):float(r['probability']) for r in records}
        p[name] = np.array([by_id[i] for i in ids])
        if not np.all((p[name]>=0)&(p[name]<=1)):
            raise ValueError(f'Invalid probabilities in {folder}/{arm}')
    for group in [('raw5','all5','L_pn','U_pn','L_pnu','U_pnu'),('raw10','all10')]:
        usage = [read_json(paths[k][0]/(paths[k][1]+'_usage.json')) for k in group]
        if any(u[key]!=usage[0][key] for u in usage for key in ('sample_draws','updates','tokens','prior','unique_samples')):
            raise ValueError('Classification exposures differ')
    cfg = read_json(adapted/'label100/config.json')
    if any(cfg[k]!=v for k,v in read_json(full/'full_config.json').items()):
        raise ValueError('Full supervision references differ')
    return np.array([ref[i] for i in ids]),p


def paired(out,ids,y,prob,data):
    pairs = read_csv(out/'pairs.csv')
    position = {i:j for j,i in enumerate(ids)}
    def indices(field):
        return np.array([position[int(r[field])] for r in pairs])
    pos = indices('positive')
    rows = np.repeat(np.arange(len(ids)),data['mask'].sum(1))
    with np.load(out/'recovery_L.npz') as l, np.load(out/'recovery_U.npz') as u:
        gain = np.bincount(rows,weights=l['ce']-u['ce'],minlength=len(ids))
    scores = np.array([float(r['j_nearest']) for r in pairs])
    better = gain[pos]+gain[indices('nearest')]>0
    groups = {'all':np.ones(len(pairs),bool),'nearest_top10pct':scores>=np.quantile(scores,.90),
              'J>=0.50':scores>=.50,'lower_nearest_pair_ce':better,'other_nearest_pairs':~better}
    for group,keep in groups.items():
        if not keep.any():
            continue
        for field in ('random','nearest'):
            neg = indices(field)
            if not (y[pos].all() and not y[neg].any()):
                raise ValueError('Invalid validation pair')
            mean_j = np.mean([float(r['j_'+field]) for r,k in zip(pairs,keep,strict=True) if k])
            for name,p in prob.items():
                d = (p[pos]-p[neg])[keep]
                yield dict(group=group,negative=field,model=name,n=len(d),distinct_negative=len(set(neg[keep])),
                           jaccard=mean_j,correct=int((d>0).sum()),ties=int((d==0).sum()),
                           accuracy=float((d>0).mean()+.5*(d==0).mean()))


def recovery(out, data, targets):
    freq = data['train'][targets]
    unseen = data['L'][targets]==0
    new = data['U'][targets]>0
    selectors = {'all':freq>=0,'unseen':freq==0,'1-9':(freq>0)&(freq<10),'10-99':(freq>=10)&(freq<100),
                 '100-999':(freq>=100)&(freq<1000),'1000+':freq>=1000,
                 'absent_L_seen_U':unseen&new, 'seen_L_and_U':~unseen&new}
    for arm in ('L','U','All'):
        with np.load(out/f'recovery_{arm}.npz') as result:
            hit,ce = result['correct'],result['ce']
        if len(hit)!=len(targets) or len(ce)!=len(targets):
            raise ValueError('Target counts differ')
        for group,mask in selectors.items():
            if mask.any():
                yield dict(model=arm,group=group,n=int(mask.sum()),types=len(np.unique(targets[mask])),
                           accuracy=hit[mask].mean(),ce=ce[mask].mean(dtype=np.float64))


def covered(out,data,ids,y,p):
    records = read_csv(out/'coverage.csv')
    if [int(r['source_row']) for r in records]!=list(ids):
        raise ValueError('Mismatched coverage membership')
    def col(k):
        return np.array([float(r[k]) for r in records])
    l,u = col('L_top5'),col('U_seen_top5')
    low = l<np.median(l)
    rich = u>=np.median(u)
    groups = {'all':l>=0, 'lowL_highU':low&rich, 'lowL_lowU':low&~rich,
              'highL_highU':~low&rich, 'highL_lowU':~low&~rich,
              'noL5U_at30':(col('L_max')<.30)&(col('U_seen_count30')>=5)}
    targets = data['mask'].sum(1)
    rows = np.repeat(np.arange(len(ids)),targets)
    hit = {}
    for arm in ('L','U','All'):
        with np.load(out/f'recovery_{arm}.npz') as z:
            hit[arm] = np.bincount(rows,weights=z['correct'],minlength=len(ids))
    for group,mask in groups.items():
        if not mask.any():
            continue
        stats = dict(group=group,n=int(mask.sum()),positive=int(y[mask].sum()),l_median=np.median(l),
                     u_median=np.median(u),L=l[mask].mean(),U_seen=u[mask].mean(),
                     U_equal=col('U_equal_top5')[mask].mean(),
                     U_pool=col('U_top5')[mask].mean() if 'U_top5' in records[0] else u[mask].mean(),
                     targets=int(targets[mask].sum()))
        for arm in hit:
            stats['recovery_'+arm] = hit[arm][mask].sum()/targets[mask].sum()
        for name,v in p.items():
            yy = y[mask]
            auroc = aupr = None
            if len(set(yy))==2:
                auroc = roc_auc_score(yy,v[mask])
                precision,recall,_ = precision_recall_curve(yy,v[mask])
                aupr = auc(recall,precision)
            yield dict(**stats,model=name,roc_auc=auroc,pr_auc=aupr)


def main():
    result = {'recovery':[], 'pairs':[], 'coverage':[]}
    for dataset in DATASETS:
        out = ROOT/dataset
        with np.load(out/'validation.npz') as data:
            ids = data['ids']
            y,p = predictions(dataset,out,ids)
            for key, rows in [('recovery',recovery(out,data,data['x'][data['mask']])),
                              ('pairs',paired(out,ids,y,p,data)),('coverage',covered(out,data,ids,y,p))]:
                result[key].extend(dict(dataset=dataset,**r) for r in rows)
        print(dataset,len(ids),'verified')
    for name,records in result.items():
        write_csv(ROOT/f'{name}.csv',records[0].keys(),(r.values() for r in records))


if __name__=='__main__':
    main()

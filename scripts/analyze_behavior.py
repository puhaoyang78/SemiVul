"""Score frozen representation, invariance and reference augmentation controls."""
import argparse
from collections import defaultdict
from pathlib import Path
import pickle

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler

from scripts.diagnose_behavior import DATASETS, RATES, ROOT, SEED, cell, data, pair_events
from scripts.diagnose_transfer import unit
from scripts.run_baseline_benchmarks import load_model
from scripts.run_equivalence import encode
from scripts.run_icvul import CODEBERT, write_csv, write_json
from src.behavior_proxy import describe, jaccard, lex_grams, rename_local
from src.equivalence import input_prefix
from src.model import embed, tokenize


CONTEXT_WIDTH = 128
RENAME_CAP = 640
VIEWS = ('full','context','prefix')
ARMS = ('base','labeled','all','random')


def pr_auc(y,scores):
    precision,recall,_ = precision_recall_curve(y,scores)
    return auc(recall,precision)


def average_tie(a,b):
    return np.where(np.isclose(a,b,atol=1e-8,rtol=0),.5,a>b)


def pr_interval(y,left,right,rng):
    effects = []
    for _ in range(400):
        positions = rng.integers(len(y),size=len(y))
        if len(np.unique(y[positions]))==2:
            effects.append(pr_auc(y[positions],right[positions])-pr_auc(y[positions],left[positions]))
    return np.quantile(effects,[.025,.975]).tolist()


def vector(model,tokenizer,inputs,device):
    return unit(embed(model,tokenizer,inputs,list(range(len(inputs))),64,device,True))


def full_vectors(dataset,model,tokenizer,ids,inputs,device):
    path = Path('results/pnu_representation')/dataset/'seed42/label5/codebert_cls.npz'
    # The saved CodeBERT cache used the same original tokenizer, input length and BF16 evaluation.
    with np.load(path) as pre:
        old_ids = pre['positions'].tolist()
        old = pre['vectors']
    lookup = dict(zip(old_ids,range(len(old_ids))))
    new = [k for k,i in enumerate(ids) if i not in lookup]
    result = np.empty((len(ids),old.shape[1]),dtype=np.float32)
    for k,i in enumerate(ids):
        if i in lookup:
            result[k] = old[lookup[i]]
    if new:
        result[new] = vector(model,tokenizer,[inputs[k] for k in new],device)
    return unit(result),len(ids)-len(new)


def context_vectors(model,tokenizer,rows,ids,device):
    snippets = [describe(rows[i].code,contexts=True)[2] for i in ids]
    context = [input_prefix(x,CONTEXT_WIDTH) for x in encode(tokenizer,snippets)]
    source = [input_prefix(x,len(c)) for x,c in zip(encode(tokenizer,[rows[i].code[:4096] for i in ids]),context,strict=True)]
    return dict(context=vector(model,tokenizer,context,device),prefix=vector(model,tokenizer,source,device))


def rank_metrics(rows,rank,features,*,low_lexical=False):
    values = defaultdict(list)
    for q,pos,neg in rank:
        grams = lex_grams(rows[q].code)
        candidates = [pos,*neg]
        scores = {'lexical':[jaccard(grams,lex_grams(rows[i].code)) for i in candidates]}
        if low_lexical and scores['lexical'][0]>=.20:
            continue
        scores.update({key:[v[q]@v[i] for i in candidates] for key,v in features.items()})
        for key,score in scores.items():
            a = np.asarray(score)
            ties = int(np.isclose(a,a[0],atol=1e-8,rtol=0).sum())
            above = int((a>a[0]+1e-8).sum())
            values[key].append((float(above==0)/ties,float(np.mean(1/np.arange(above+1,above+ties+1)))))
        count = len(candidates)
        values['random'].append((1/count,float(np.mean(1/np.arange(1,count+1)))))
    return {k:dict(panels=len(v),top1=float(np.mean(v,axis=0)[0]),mrr=float(np.mean(v,axis=0)[1]))
            for k,v in values.items()}


def structural_metrics(same,triads,features):
    def correlation(a,b):
        return float(spearmanr(a,b).statistic) if np.ptp(a)>0 and np.ptp(b)>0 else None

    if same:
        q,_,shape,lex = map(np.asarray,zip(*same,strict=True))
        shape_centered = shape.copy()
        lex = 1-lex
        lexical_centered = lex.copy()
        repeated = np.zeros(len(q),dtype=bool)
        for i in np.unique(q):
            keep = q==i
            repeated[keep] = keep.sum()>1
            shape_centered[keep] -= shape[keep].mean()
            lexical_centered[keep] -= lex[keep].mean()
        first = [v for j,v in enumerate(same) if j==0 or v[0]!=same[j-1][0]]
        stats = dict(pairs=len(same),queries=len(first),spearman=correlation(shape,lex),
                     within_query_spearman=correlation(shape_centered[repeated],lexical_centered[repeated])
                     if repeated.any() else None,within_query_pairs=int(repeated.sum()),
                     random_strong_low_lexical=float(np.mean([x[3]<.20 for x in first])),
                     random_strong_mean_lexical=float(np.mean([x[3] for x in first])))
    else:
        stats = dict(pairs=0,queries=0)
    rank, distances = {}, {}
    for key,v in features.items():
        a = np.asarray([v[q]@v[i] for q,i,_,_,_ in triads])
        b = np.asarray([v[q]@v[j] for q,_,j,_,_ in triads])
        rank[key] = float(average_tie(a,b).mean()) if len(a) else None
        distances[key] = dict(near=float(np.median(1-a)),far=float(np.median(1-b))) if len(a) else {}
    return dict(natural=stats,matched_triads=len(triads),closer_structure_accuracy=rank,
                structure_displacements=distances)


def renaming(model,tokenizer,rows,valid,device,rng):
    trials = sorted(rng.choice(valid,min(RENAME_CAP,len(valid)),replace=False).tolist())
    candidates = [(q,rename_local(rows[q].code)) for q in trials]
    eligible = [(q,changed) for q,changed in candidates if changed is not None]
    if not eligible:
        return dict(sampled=len(trials),conservative=0,untruncated=0,effective_both=0,views={})
    texts = [code for q,changed in eligible for code in (rows[q].code,changed)]
    raw = encode(tokenizer,texts)
    retained = [j for j in range(len(eligible)) if max(len(raw[2*j]),len(raw[2*j+1]))<=512]
    if not retained:
        return dict(sampled=len(trials),conservative=len(eligible),untruncated=0,effective_both=0,views={})
    full = [raw[2*j+k] for j in retained for k in (0,1)]
    snippets = [describe(texts[2*j+k],contexts=True)[2] for j in retained for k in (0,1)]
    context = [input_prefix(x,CONTEXT_WIDTH) for x in encode(tokenizer,snippets)]
    prefix = [input_prefix(x,len(w)) for x,w in zip(full,context,strict=True)]
    masks = {k:np.array([a!=b for a,b in zip(v[::2],v[1::2],strict=True)])
             for k,v in [('full',full),('context',context),('prefix',prefix)]}
    common = masks['full']&masks['context']
    equal_lengths = common.copy()
    for view in (full,context):
        equal_lengths &= np.asarray([len(a)==len(b) for a,b in zip(view[::2],view[1::2],strict=True)])
    result = {}
    for key,inputs in [('full',full),('context',context),('prefix',prefix)]:
        if common.any():
            z = vector(model,tokenizer,inputs,device)
            displacement = np.clip(1-(z[::2]*z[1::2]).sum(1),0,2)
            result[key] = dict(median=float(np.median(displacement[common])),
                               mean=float(displacement[common].mean()),
                               single_view_effective=int(masks[key].sum()),
                               equal_length_median=float(np.median(displacement[equal_lengths]))
                               if equal_lengths.any() else None,
                               common_prefix_changed=int((common&masks['prefix']).sum()),
                               common_prefix_changed_median=float(np.median(displacement[common&masks['prefix']]))
                               if (common&masks['prefix']).any() else None)
    return dict(sampled=len(trials),conservative=len(eligible),untruncated=len(retained),same_byte_width=True,
                effective_both=int(common.sum()),equal_bpe_lengths=int(equal_lengths.sum()),views=result)


def anomaly(rows,valid,refs,features):
    y = np.asarray([rows[i].label for i in valid],dtype=int)
    groups = defaultdict(list)
    for j,i in enumerate(valid):
        groups[cell(rows[i])].append(j)
    score = {'proxy':np.asarray([1-refs[i][0][1] for i in valid]),
             'lexical':np.asarray([1-refs[i][0][2] for i in valid]),
             'cosine':np.asarray([1-features[i]@features[refs[i][0][0]] for i in valid])}
    result = {}
    for name,s in score.items():
        pairs,total = 0.,0
        for positions in groups.values():
            a = y[positions]
            weight = int(a.sum())*int((a==0).sum())
            if weight:
                pairs += weight*roc_auc_score(a,s[positions])
                total += weight
        result[name] = dict(roc_auc=roc_auc_score(y,s),pr_auc=pr_auc(y,s),
                            within_project_length_auc=pairs/total if total else None,within_pairs=total)
    return dict(n=len(y),positive=int(y.sum()),metrics=result)


def probe(rows,valid,queries,labels,refs,features,tokens,rng):
    def usable(i,rate):
        return ({0,-1,rate}<=refs.get(i,{}).keys()
                and all(tokens[i]!=tokens[refs[i][r][0]] for r in (0,-1,rate)))
    holdout = [i for i in valid if all(usable(i,r) for r in RATES)]
    val_y = np.asarray([rows[i].label for i in holdout],dtype=int)
    matched = np.asarray([abs(refs[i][0][2]-refs[i][-1][2])<=.10 for i in holdout])
    matched_has_classes = len(set(val_y[matched]))==2
    result,predictions = {},[]
    for rate,requested in queries.items():
        eligible = [i for i in requested if usable(i,rate)]
        y = np.asarray([labels[rate][i] for i in eligible],dtype=int)
        if len(set(y))<2 or len(set(val_y))<2:
            raise ValueError(f'No common labeled or validation classes at {rate}%')
        def matrix(ids,ref):
            x = np.stack([features[i] for i in ids])
            if ref is None:
                return x
            bank = [refs[i][ref] for i in ids]
            z = np.stack([features[i] for i,_,_ in bank])
            scalar = np.asarray([(1-s,1-l) for _,s,l in bank],dtype=np.float32)
            return np.column_stack((x,x-z,1-(x*z).sum(1),scalar))
        result[rate] = dict(train=len(y),positives=int(y.sum()),requested=len(requested),
                            validation=len(val_y),validation_positives=int(val_y.sum()),
                            validation_lexical_match=int(matched.sum()),methods={})
        metrics = result[rate]['methods']
        for method,ref in zip(ARMS,(None,rate,0,-1),strict=True):
            train = matrix(eligible,ref)
            scale = StandardScaler().fit(train)
            estimator = LogisticRegression(C=.1,class_weight='balanced',solver='liblinear',random_state=SEED,
                                           max_iter=600)
            estimator.fit(scale.transform(train),y)
            if max(estimator.n_iter_)>=estimator.max_iter:
                raise ValueError(f'Probe did not converge at {rate}% ({method})')
            p = estimator.decision_function(scale.transform(matrix(holdout,ref)))
            metrics[method] = dict(pr_auc=pr_auc(val_y,p),roc_auc=roc_auc_score(val_y,p))
            if matched_has_classes:
                metrics[method]['matched_pr_auc'] = pr_auc(val_y[matched],p[matched])
            if method=='base':
                baseline = p
            elif method=='all':
                metrics[method]['delta_vs_base_ci95']=pr_interval(val_y,baseline,p,rng)
            if method=='random':
                diff = [abs(refs[i][0][2]-refs[i][-1][2]) for i in holdout]
                metrics[method]['mean_lexical_gap'] = float(np.mean(diff))
                metrics[method]['within_0.1'] = float(np.mean(np.asarray(diff)<=.10))
            predictions.extend((rate,method,rows[i].source_row,k,s) for i,k,s in zip(holdout,val_y,p,strict=True))
            print('probe',rate,method,'train',len(y),'validation',len(val_y),flush=True)
    return result,predictions


def verify_references(rows,train,valid,queries,refs,rank,triads,same):
    validation = set(valid)
    pairs = [(q,r[0]) for q,bank in refs.items() for r in bank.values()]
    pairs.extend((q,i) for q,p,n in rank for i in (p,*n))
    pairs.extend((q,i) for q,a,b,_,_ in triads for i in (a,b))
    pairs.extend((q,i) for q,i,_,_ in same)
    allowed_queries = validation.union(*queries.values())
    if (any(q not in validation for group in (rank,triads,same) for q,*_ in group)
            or not all(q in allowed_queries and r in train and q!=r
                       and cell(rows[q])==cell(rows[r])
                       and set(pair_events(rows[q])).isdisjoint(pair_events(rows[r])) for q,r in pairs)):
        raise ValueError('Reference identities, project, length or event exclusion failed')


def score(dataset,out,device):
    rows,splits,labels = data(dataset)
    with (out/'prepared.pkl').open('rb') as stream:
        valid,queries,refs,rank,triads,same,panel_n = pickle.load(stream)
    verify_references(rows,set(splits['train']),valid,queries,refs,rank,triads,same)
    ids = sorted(set(refs) | {i for table in refs.values() for i,_,_ in table.values()} |
                 {i for q,p,n in rank for i in (q,p,*n)} | {i for t in triads for i in t[:3]})
    tokenizer,inputs = tokenize([rows[i] for i in ids],CODEBERT,512)
    model = load_model(CODEBERT,device).roberta
    full,reused = full_vectors(dataset,model,tokenizer,ids,inputs,device)
    features = dict(zip(ids,full,strict=True))
    tokens = dict(zip(ids,inputs,strict=True))
    print(dataset,'full CLS',len(ids),'cached',reused,flush=True)
    panel_ids = sorted({i for q,p,n in rank for i in (q,p,*n)} | {i for t in triads for i in t[:3]})
    views = dict(full=features,**{key:dict(zip(panel_ids,z,strict=True))
                                 for key,z in context_vectors(model,tokenizer,rows,panel_ids,device).items()})
    rng = np.random.default_rng(SEED)
    transformed = renaming(model,tokenizer,rows,valid,device,rng)
    del model
    ranking = rank_metrics(rows,rank,views)
    low_ranking = rank_metrics(rows,rank,{'full':features},low_lexical=True)
    natural = structural_metrics(same,triads,views)
    result,predictions = probe(rows,valid,queries,labels,refs,features,tokens,rng)
    anomaly_result = anomaly(rows,[i for i in valid if i in refs],refs,features)
    write_csv(out/'validation_scores.csv',('percent','method','source_row','label','score'),predictions,lineterminator='\n')
    write_json(out/'results.json',dict(dataset=dataset,seed=SEED,full_embeddings=len(ids),reused_embeddings=reused,
               sampled_panels=panel_n,ranking=ranking,ranking_low_lexical=low_ranking,
               structure=natural,renaming=transformed,
               anomaly=anomaly_result,classification=result))
    print(dataset,'diagnostics complete',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets',nargs='+',choices=DATASETS)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args()
    for dataset in args.datasets:
        out = ROOT/dataset
        if not (out/'results.json').is_file():
            score(dataset,out,torch.device(args.device))


if __name__=='__main__':
    main()

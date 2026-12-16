"""Measure behavior coverage and construct independent training reference panels."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import pickle

import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

from scripts.diagnose_context import code_key
from scripts.diagnose_pretraining import ROOT as PREVIOUS
from scripts.run_baseline_benchmarks import OUTPUT as ARCHIVE
from scripts.run_factorial import dataset_rows
from scripts.run_icvul import read_csv, write_json
from scripts.run_pnu import DATASETS, SEED
from src.behavior_proxy import describe, jaccard, lex_grams, shape_distance


ROOT = Path('results/behavior_diagnosis')
RATES = (5,10,30)
VALID_CAP = 4096
TRAIN_CAPS = {5:4096,10:8192,30:16384}
PANEL_CAP = 640
PANEL_NEGATIVES = 16
PROXY_MIN = .50


def data(dataset):
    rows,splits = dataset_rows(dataset)
    by_source = {rows[i].source_row:i for i in splits['train']}
    archived = ARCHIVE/dataset
    reference = [(rows[i].source_row,s) for s,group in splits.items() if s!='test' for i in group]
    recorded = [(int(r['source_row']),r['split']) for r in read_csv(archived/'splits.csv') if r['split']!='test']
    if reference!=recorded:
        raise ValueError('Archived train and validation split differs')
    labels = {}
    for rate in RATES:
        path = archived/'seed42'/f'label{rate}'/'labeled.csv'
        labels[rate] = {by_source[int(r['source_row'])]:int(r['label']) for r in read_csv(path)}
    if not labels[5].items()<labels[10].items()<labels[30].items():
        raise ValueError('Label budgets are not nested')
    return rows,splits,labels


def cell(row):
    return row.project,len(row.code).bit_length()


def events(row):
    primary = [('commit',row.commit)] if row.commit else []
    return tuple(primary+[('cve',c) for c in row.cves])


def pair_events(row):
    return events(row)+(('group',row.source_group),) if row.source_group else events(row)


def sampled(ids,cap,rng,key):
    order = sorted(rng.permutation(sorted(ids)).tolist(),key=key)
    if len(order)<=cap:
        return sorted(order)
    return sorted(order[int((j+.5)*len(order)/cap)] for j in range(cap))


def descriptors(dataset,rows,splits):
    train,valid = splits['train'],splits['valid']
    with np.load(PREVIOUS/dataset/'validation.npz') as cohort:
        prior = set(cohort['ids'].tolist())
    fingerprints = {i:code_key(rows[i].code) for i in train+valid}
    counts = Counter(fingerprints.values())
    heldout_events = {event for i in valid for event in events(rows[i])}
    features,shapes,audit = {},{},{}
    for name,ids in [('train',train),('valid',valid)]:
        stat = Counter(raw=len(ids))
        for i in ids:
            row = rows[i]
            if counts[fingerprints[i]]>1 or (name=='valid' and row.source_row not in prior):
                stat['repeated_or_previous_exclusion'] += 1
                continue
            if not row.project or (name=='train' and heldout_events.intersection(events(row))):
                stat['no_project_or_heldout_event'] += 1
                continue
            info = describe(row.code)
            if info is None:
                stat['parse_failure'] += 1
                continue
            keys,shape = info
            if not keys:
                stat['no_proxy'] += 1
                continue
            features[i] = tuple(sorted(keys))
            shapes[i] = shape
            stat['retained'] += 1
            stat['commit_present'] += bool(row.commit)
            stat['cve_present'] += bool(row.cves)
        audit[name] = dict(stat)
        print(dataset,name,dict(stat),flush=True)
    return features,shapes,audit


def coverage(rows,features,shapes,train,valid,labels,rng):
    grouped = defaultdict(list)
    for i in train:
        grouped[cell(rows[i])].append(i)
    targets = [(cell(rows[i]),key) for i in valid for key in features[i]]
    wanted = set(targets)
    names = ('all_keys','api_only')
    results = []
    def score(pool,rate,corpus):
        groups = defaultdict(Counter)
        for i in pool:
            c = cell(rows[i])
            for key in features[i]:
                if (c,key) in wanted:
                    groups[c,key][shapes[i]] += 1
        for scope in names:
            keys = [x for x in targets if scope=='all_keys' or x[1][0]=='call']
            found = [x for x in keys if x in groups]
            distinct = [x for x in set(keys) if x in groups]
            n = np.array([len(groups[x]) for x in distinct])
            eligible = [groups[x] for x in distinct if sum(groups[x].values())>=2]
            variety = [1-sum(z*(z-1) for z in c.values())/(sum(c.values())*(sum(c.values())-1)) for c in eligible]
            results.append(dict(rate=rate,corpus=corpus,scope=scope,functions=len(pool),query_keys=len(keys),
                                covered=len(found),coverage=len(found)/max(1,len(keys)),
                                distinct_covered=len(distinct),
                                multi_shape=sum(n>=2)/max(1,len(set(keys))),
                                mean_shapes=float(n.mean()) if len(n) else None,
                                shape_diversity_two_draws=float(np.mean(variety)) if variety else None,
                                keys_with_two_references=len(variety)))
    score(train,0,'All')
    for rate,values in labels.items():
        labeled = sorted(i for i in values if i in features)
        group_l = defaultdict(list)
        for i in labeled:
            group_l[cell(rows[i])].append(i)
        equal_l,equal_u = [],[]
        for c,group in sorted(group_l.items()):
            unlabeled = [i for i in grouped[c] if i not in values]
            n = min(len(group),len(unlabeled))
            equal_l.extend(rng.choice(group,n,replace=False).tolist())
            equal_u.extend(rng.choice(unlabeled,n,replace=False).tolist())
        score(labeled,rate,'L')
        score(equal_l,rate,'L_matched')
        score(equal_u,rate,'U_matched')
    return results


def references(rows,features,train,valid,probe_queries,labeled,rng):
    train_groups,query_groups = defaultdict(list),defaultdict(list)
    ordering = rng.permutation(sorted(train)).tolist()
    for i in ordering:
        train_groups[cell(rows[i])].append(i)
    for q in sorted(set(valid).union(*probe_queries.values())):
        query_groups[cell(rows[q])].append(q)
    ids = sorted(features)
    slots = {i:p for p,i in enumerate(ids)}
    signatures = MultiLabelBinarizer(sparse_output=True).fit_transform([features[i] for i in ids]).astype(np.float32)
    sizes = np.asarray(signatures.sum(axis=1)).ravel()
    panels = set(rng.choice(valid,min(PANEL_CAP,len(valid)),replace=False).tolist())
    @lru_cache(maxsize=8192)
    def lex(i):
        return lex_grams(rows[i].code)
    @lru_cache(maxsize=4096)
    def shape(i):
        return describe(rows[i].code,contexts=True)[1]
    refs,rank_panels,triads,same = {},[],[],[]
    for group,queries in query_groups.items():
        candidates = train_groups[group]
        if not candidates:
            continue
        bank = np.asarray([slots[i] for i in candidates])
        event_index = defaultdict(list)
        by_id = {i:k for k,i in enumerate(candidates)}
        for j,i in enumerate(candidates):
            for event in pair_events(rows[i]):
                event_index[event].append(j)
        masks = {r:np.asarray([i in labeled[r] for i in candidates]) for r in RATES}
        index = signatures[bank].T.tocsr()
        for start in range(0,len(queries),48):
            selected = queries[start:start+48]
            entries = np.asarray([slots[q] for q in selected])
            both = (signatures[entries] @ index).toarray()
            sim = both/np.maximum(1,sizes[entries,None]+sizes[bank]-both)
            for q,rel,common in zip(selected,sim,both,strict=True):
                if q in by_id:
                    rel[by_id[q]] = -1
                for event in pair_events(rows[q]):
                    rel[event_index[event]] = -1
                eligible = np.flatnonzero(rel>=0)
                if len(eligible)<2:
                    continue
                top = int(np.argmax(rel))
                strongest = candidates[top]
                lexical_top = jaccard(lex(q),lex(strongest))
                random_draw = rng.choice(eligible,min(33,len(eligible)),replace=False)
                alternatives = [j for j in random_draw if j!=top]
                random_ref = min(alternatives,key=lambda j:abs(jaccard(lex(q),lex(candidates[j]))-lexical_top))
                bank_refs = {0:(strongest,float(rel[top]),lexical_top),
                             -1:(candidates[random_ref],float(rel[random_ref]),jaccard(lex(q),lex(candidates[random_ref])))}
                for rate,mask in masks.items():
                    pool = np.flatnonzero((rel>=0)&mask)
                    if len(pool):
                        j = int(pool[np.argmax(rel[pool])])
                        i = candidates[j]
                        bank_refs[rate] = (i,float(rel[j]),jaccard(lex(q),lex(i)))
                refs[q] = bank_refs
                if q not in panels:
                    continue
                high = np.flatnonzero((rel>=PROXY_MIN)&(common>=2))
                low = np.flatnonzero((rel>=0)&(rel<.30))
                if len(high):
                    near = rng.choice(high,min(10,len(high)),replace=False)
                    pos = candidates[near[0]]
                    if len(low):
                        neg = rng.choice(low,min(PANEL_NEGATIVES,len(low)),replace=False)
                        rank_panels.append((q,pos,[candidates[j] for j in neg]))
                    options = []
                    for j in near:
                        i = candidates[j]
                        s = shape_distance(shape(q),shape(i))
                        l = jaccard(lex(q),lex(i))
                        options.append((i,s,l))
                    same.extend((q,i,s,l) for i,s,l in options)
                    matches = [(high_s-low_s,lo,hi,low_l,high_l) for lo,low_s,low_l in options
                               for hi,high_s,high_l in options if high_s-low_s>=.12 and abs(low_l-high_l)<=.10]
                    if matches:
                        _,a,b,la,lb = max(matches,key=lambda x:x[0])
                        triads.append((q,a,b,la,lb))
    return refs,rank_panels,triads,same,len(panels)


def prepare(dataset,out):
    rows,splits,labels = data(dataset)
    rng = np.random.default_rng(SEED)
    features,shapes,audit = descriptors(dataset,rows,splits)
    train = sorted(set(splits['train']) & features.keys())
    valid = sampled(set(splits['valid']) & features.keys(),VALID_CAP,rng,lambda i:cell(rows[i]))
    library_labels = {r:set(v) & features.keys() for r,v in labels.items()}
    queries = {r:sampled(v & features.keys(),TRAIN_CAPS[r],rng,lambda i:(labels[r][i],cell(rows[i])))
               for r,v in library_labels.items()}
    scores = coverage(rows,features,shapes,train,valid,labels,rng)
    # For the reference bank use all visible rows, even when the probe fit is capped.
    refs,rank,triads,same,panel_n = references(rows,features,train,valid,queries,library_labels,rng)
    write_json(out/'audit.json',dict(seed=SEED,dataset=dataset,split=audit,sampled_validation=len(valid),
              label_counts={r:len(x) for r,x in labels.items()},probe_queries={r:len(x) for r,x in queries.items()},
              coverage=scores))
    with (out/'prepared.pkl').open('wb') as f:
        pickle.dump((valid,queries,refs,rank,triads,same,panel_n),f)
    print(dataset,'reference queries',len(refs),'ranking panels',len(rank),'matched triads',len(triads),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets',nargs='+',choices=DATASETS)
    args = parser.parse_args()
    for dataset in args.datasets:
        out = ROOT/dataset
        out.mkdir(parents=True,exist_ok=True)
        if not (out/'prepared.pkl').is_file():
            prepare(dataset,out)


if __name__=='__main__':
    main()

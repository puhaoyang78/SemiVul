"""Simulate all balanced training streams before using the GPUs."""
from pathlib import Path

import numpy as np

from src.crossvul import configuration, folds, supervised_plan
from src.data import CODEBERT, DATASETS, RATES, SEEDS, labels_for, split_ids
from src.io_utils import table
from src.sampling import pnu_batches


def verify(stream, ids):
    ids = np.sort(list(ids))
    for start in range(0,len(stream),len(ids)):
        cycle = stream[start:start+len(ids)]
        if len(cycle)==len(ids):
            np.testing.assert_array_equal(np.sort(cycle),ids)
        elif len(np.unique(cycle))!=len(cycle) or not np.isin(cycle,ids).all():
            raise ValueError('Invalid partial cycle')


def simulate():
    for dataset in DATASETS:
        train = set(split_ids(dataset)['train'])
        for seed in SEEDS:
            previous = {}
            for rate in RATES:
                labels = labels_for(dataset,seed,rate)
                if not previous.items() < labels.items() or not labels.keys() < train:
                    raise ValueError('Non-nested training labels')
                previous = labels
                y = np.array([labels[i] for i in sorted(labels)])
                a = folds(y,seed)
                cfg = configuration(dataset,rate,y,seed,CODEBERT)
                for name,mask in [('EA',a),('EB',~a),('head',np.ones_like(a)),('PNU',np.ones_like(a))]:
                    ids = np.flatnonzero(mask)
                    if name=='PNU':
                        pool = train-labels.keys()
                        plan, records = pnu_batches(labels,pool,seed)
                        order = np.concatenate(plan)
                        verify(order[:,16:].ravel(),pool)
                        ids = np.array(sorted(labels))
                        width = 8
                    else:
                        order, records = supervised_plan(cfg,name,y,ids)
                        width = cfg[name]['per_class']
                    for j,label in enumerate((1,0)):
                        stream = order[:,j*width:(j+1)*width].ravel()
                        expected = ids[y[mask]==label]
                        verify(stream,expected)
                        for epoch in stream.reshape(len(records),-1):
                            np.testing.assert_array_equal(np.unique(epoch),np.sort(expected))
                    for record in records:
                        yield dict(dataset=dataset,seed=seed,percent=rate,stage=name,**record)


if __name__=='__main__':
    rows = list(simulate())
    if len(rows)!=351 or any(r['coverage']!=1 for r in rows):
        raise ValueError('Incomplete preflight')
    table(Path('results/sampling.csv'),rows)
    print('All 351 epochs cover every visible label. All complete and partial cycles verified.')

"""Validation-only MLM diagnostics and matched supervised ranking controls."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from transformers import AutoModelForMaskedLM

from scripts.analyze_factorial import read_json
from scripts.run_baseline_benchmarks import load_model, protocol
from scripts.run_density import clean_cohort
from scripts.run_icvul import CODEBERT, read_csv, write_csv, write_json
from scripts.run_pnu import DATASETS, SEED, original_data, risk_checkpoint
from scripts.run_pnu_representativeness import ROOT as ALL
from scripts.run_pnu_tapt import MLM, OUTPUT as TAPT
from src.density import jaccard_batches
from src.model import predict, tokenize
from src.pnu import sample_schedule

ROOT = Path('results/pretrain_diagnosis')


def matched_pn(dataset, out, rows, splits, labels):
    """The original 10% PN used 16P/16N. Match MLM-PN's 8P/8N/16U, ignoring U in the loss."""
    path = ALL/dataset/'seed42/label10'
    cfg = read_json(path/'config.json')
    expected = {int(r['source_row']):int(r['label']) for r in read_csv(path/'labeled.csv')}
    if (expected!={rows[i].source_row:y for i,y in labels.items()} or cfg['model']!=str(CODEBERT)
            or cfg['seed']!=SEED or cfg['batch_size']!=32 or not cfg['bf16']):
        raise ValueError('Unexpected matched protocol')
    device = torch.device('cuda:0')
    cfg.update(start=str(CODEBERT), device=str(device), objective='pn')
    protocol(out,cfg)
    arm = 'raw10'
    scores = out/f'{arm}_predictions.csv'
    if scores.exists():
        return
    pool = sorted(set(splits['train'])-labels.keys())
    positions = sorted(set(splits['valid']) | labels.keys() |
                       set(sample_schedule(pool,16,cfg['steps'],SEED+2).ravel()))
    tokenizer,tokens = tokenize([rows[i] for i in positions], CODEBERT,512)
    inputs = dict(zip(positions,tokens,strict=True))
    checkpoint = out/arm
    model = risk_checkpoint(checkpoint,CODEBERT,tokenizer,inputs,labels,pool,'pn',cfg,device,ranking='none')
    ref, run = read_json(path/'pn_usage.json'), read_json(out/f'{arm}_usage.json')
    if any(run[k]!=ref[k] for k in ('updates','prior','tokens','sample_draws','unique_samples')):
        raise ValueError('Unmatched PN training exposure')
    if model is None:
        model = load_model(checkpoint,device)
    valid = splits['valid']
    p = predict(model,tokenizer,inputs,valid,cfg['eval_batch_size'],device,cfg['bf16'])
    write_csv(scores,('split','source_row','label','probability'),
              (('valid',rows[i].source_row,rows[i].label,v) for i,v in zip(valid,p,strict=True)))


def checkpoints(dataset):
    suffix = Path(dataset)/'seed42/label5'
    return {'L':TAPT/suffix/'labeled', 'U':TAPT/suffix, 'All':ALL/suffix}


def grams(inputs, ids):
    # Lossless packing of three CodeBERT IDs. Sparse columns are shared across splits.
    def pack(ids):
        x = np.asarray(ids[1:-1],dtype=np.int64)
        return np.unique((x[:-2]<<32) | (x[1:-1]<<16) | x[2:])
    values = [pack(inputs[i]) for i in ids]
    indptr = np.cumsum([0]+list(map(len,values)))
    _, indices = np.unique(np.concatenate(values),return_inverse=True)
    return csr_matrix((np.ones(len(indices),np.int32),indices,indptr),shape=(len(ids),int(indices.max())+1))


def match_pairs(out, matrix, valid, rows, lengths):
    # Compare every positive to the same-project, length-matched negative distribution.
    positives,negatives = (np.array([j for j,i in enumerate(valid) if rows[i].label==y]) for y in (1,0))
    projects = np.array([rows[i].project for i in valid])
    event = np.array([rows[i].commit or rows[i].source_group for i in valid])
    similarity = np.vstack(list(jaccard_batches(matrix,positives,negatives)))
    # Exclude both endpoints of opposite-label near-duplicates, even across projects.
    suspect = similarity>=.95
    safe = ~suspect.any(0)
    chosen = []
    rng = np.random.default_rng(SEED)
    for i,s,bad in zip(positives,similarity,suspect.any(1),strict=True):
        if bad or not projects[i]:
            continue
        ok = safe & (projects[negatives]==projects[i]) & (lengths[negatives]*1.25>=lengths[i])
        ok &= lengths[negatives]<=lengths[i]*1.25
        if event[i]:
            ok &= event[negatives]!=event[i]
        if not ok.any():
            continue
        # Draw ties independently of source order. Use the same pair IDs for every model.
        rand = rng.choice(np.flatnonzero(ok))
        nearest = rng.choice(np.flatnonzero(ok & (s==s[ok].max())))
        chosen.append((rows[valid[i]].source_row,rows[valid[negatives[rand]]].source_row,
                       rows[valid[negatives[nearest]]].source_row,s[rand],s[nearest],int(ok.sum())))
    write_csv(out/'pairs.csv',('positive','random','nearest','j_random','j_nearest','eligible'),chosen)
    return dict(positives=len(positives),negatives=len(negatives),suspect_pos=int(suspect.any(1).sum()),
                suspect_neg=int(suspect.any(0).sum()),matched=len(chosen))


def coverage(out, matrix, valid, rows, groups):
    result = {}
    for name,ids in groups.items():
        blocks = []
        for scores in jaccard_batches(matrix,range(len(valid)),ids,batch=32):
            best = np.partition(scores,-5,axis=1)[:,-5:]
            blocks.append(np.column_stack([best.max(1),best.mean(1),(scores>=.30).sum(1)]))
        for key,values in zip(('max','top5','count30'),np.vstack(blocks).T,strict=True):
            result[name+'_'+key] = values
        print(out,name,'reference',len(ids),flush=True)
    write_csv(out/'coverage.csv',('source_row',*result),
              ((rows[i].source_row,*(v[j] for v in result.values())) for j,i in enumerate(valid)))


def prepare(dataset,out,rows,splits,labeled):
    ids = splits['train']+splits['valid']
    tokenizer,tokens = tokenize([rows[i] for i in ids],CODEBERT,512)
    inputs = dict(zip(ids,tokens,strict=True))
    clean,audit = clean_cohort(rows,inputs,{s:splits[s] for s in ('train','valid')})
    keep = {i for i in clean if len(inputs[i])>=5}
    valid = [i for i in splits['valid'] if i in keep]
    train = sorted(splits['train'])
    pools = dict(L=sorted(labeled), U=sorted(set(train)-labeled.keys()),All=train)
    shots = {}
    def frequency(indices):
        return np.bincount(np.concatenate([np.asarray(inputs[i][1:-1],np.int32) for i in indices]),
                           minlength=len(tokenizer))
    freq = {'train':frequency(train)}
    for arm,path in checkpoints(dataset).items():
        usage = read_json(path/'mlm_usage.json')
        cfg = read_json(path/'config.json')
        order = sample_schedule(pools[arm],MLM['batch_size'],MLM['steps'],SEED).ravel()
        shots[arm] = set(order)
        if (cfg['mlm']!=MLM or cfg['mlm_source']!={'L':'labeled_train','U':'unlabeled_train','All':'all_train'}[arm]
                or usage['unique_functions']!=len(shots[arm]) or usage['pool']!=len(pools[arm])
                or sum(len(inputs[i]) for i in order)!=usage['tokens']['unpadded']):
            raise ValueError(f'Wrong MLM exposure in {path}')
        freq[arm] = frequency(order)
    # One fixed all-mask diagnostic per validation function, shared by all three MLM heads.
    rng = np.random.default_rng(SEED)
    x = np.full((len(valid),512),tokenizer.pad_token_id,dtype=np.int32)
    mask = np.zeros_like(x,dtype=bool)
    lengths = np.array([len(inputs[i]) for i in valid])
    for j,i in enumerate(valid):
        x[j,:lengths[j]] = inputs[i]
        allowed = np.flatnonzero(~np.isin(x[j],tokenizer.all_special_ids))
        if len(allowed):
            mask[j,rng.choice(allowed,max(1,round(.15*len(allowed))),replace=False)] = True
    np.savez_compressed(out/'validation.npz', ids=[rows[i].source_row for i in valid], x=x, mask=mask,
                        lengths=lengths, mask_id=tokenizer.mask_token_id,**freq)
    print(dataset,'validation',len(valid),'targets',mask.sum(),flush=True)
    cleaned = sorted(keep.intersection(train))
    matrix = grams(inputs,valid+cleaned)
    pairs = match_pairs(out,matrix,valid,rows,lengths)
    index = {i:j for j,i in enumerate(cleaned,len(valid))}
    groups = {k:[index[i] for i in sorted(pool.intersection(keep))] for k,pool in
              [('L',shots['L']),('U_seen',shots['U']),('U',set(pools['U']))]}
    # Separate corpus size from differences in nearest-neighbor availability.
    groups['U_equal'] = rng.choice(groups['U_seen'],len(groups['L']),replace=False)
    if groups['U_seen']==groups['U']:
        groups.pop('U')
    coverage(out,matrix,valid,rows,groups)
    write_json(out/'cohort.json',dict(seed=SEED,split_audit=audit,pairs=pairs,valid=len(valid),targets=int(mask.sum()),
                                      distinct={k:len(v) for k,v in shots.items()},
                                      references={k:len(v) for k,v in groups.items()}))


@torch.inference_mode()
def recover(dataset,out):
    device = torch.device('cuda:0')
    with np.load(out/'validation.npz') as saved:
        ids, mask, lengths = saved['x'], saved['mask'], saved['lengths']
        masked = np.where(mask,saved['mask_id'],ids)
    order = np.argsort(lengths,kind='stable')
    for arm,path in checkpoints(dataset).items():
        target = out/f'recovery_{arm}.npz'
        if target.exists():
            continue
        model,info = AutoModelForMaskedLM.from_pretrained(path/'mlm',local_files_only=True,output_loading_info=True)
        if info['missing_keys'] or info['mismatched_keys']:
            raise ValueError(f'Incomplete MLM weights in {path}')
        model.eval().to(device)
        loss = np.zeros_like(ids,dtype=np.float32)
        hit = np.zeros_like(mask)
        for start in range(0,len(order),32):
            idx = order[start:start+32]
            width = int(lengths[idx].max())
            a,b = np.nonzero(mask[idx])
            x = torch.as_tensor(masked[idx,:width],device=device,dtype=torch.long)
            attention = torch.as_tensor(np.arange(width)<lengths[idx,None],device=device)
            y = torch.as_tensor(ids[idx[a],b],device=device,dtype=torch.long)
            states = model.roberta(x,attention_mask=attention).last_hidden_state
            scores = model.lm_head(states[a,b])
            loss[idx[a],b] = torch.nn.functional.cross_entropy(scores,y,reduction='none').cpu().numpy()
            hit[idx[a],b] = (scores.argmax(1)==y).cpu().numpy()
        if not np.isfinite(loss[mask]).all():
            raise ValueError(f'Non-finite reconstruction CE in {path}')
        np.savez_compressed(target,ce=loss[mask],correct=hit[mask])
        print(dataset,arm,mask.sum(),hit[mask].mean(),loss[mask].mean(),flush=True)
        del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['match','prepare','recover'])
    parser.add_argument('datasets',nargs='+',choices=DATASETS)
    args = parser.parse_args()
    if args.stage!='prepare':
        torch.cuda.set_per_process_memory_fraction(.46,0)
    for dataset in args.datasets:
        print(args.stage,dataset,flush=True)
        out = ROOT/dataset
        out.mkdir(exist_ok=True)
        if args.stage=='recover':
            recover(dataset,out)
            continue
        rows,splits,labels = original_data(dataset)
        if args.stage=='match':
            matched_pn(dataset,out,rows,splits,labels[10])
        else:
            prepare(dataset,out,rows,splits,labels[5])


if __name__=='__main__':
    main()

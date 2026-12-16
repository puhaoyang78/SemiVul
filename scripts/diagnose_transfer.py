"""Read out existing encoders on fixed training anchors and independent validation."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import log_loss

from scripts.analyze_pretraining import validation
from scripts.diagnose_context import ROOT, code_key
from scripts.diagnose_pretraining import ROOT as PREVIOUS, checkpoints
from scripts.run_baseline_benchmarks import OUTPUT as UNIFIED, load_model
from scripts.run_icvul import CODEBERT, write_csv, write_json
from scripts.run_pnu import DATASETS, SEED, original_data
from scripts.run_pnu_rank import OUTPUT as RAW
from scripts.run_pnu_representativeness import ROOT as ALL
from src.evaluation import evaluate, validation_threshold
from src.model import batches, tokenize

VALID_CAP = 4096
TRAIN_CAP = 2048


def arms(dataset):
    base = Path(dataset)/'seed42'
    five = base/'label5'
    ten = base/'label10'
    plans = {'raw':(Path(CODEBERT),None)}
    plans.update({name:(folder/'mlm',None) for name,folder in checkpoints(dataset).items()})
    for objective in ('pn','pnu'):
        plans[f'raw_{objective}5'] = (RAW/five/objective,5)
        for name,folder in checkpoints(dataset).items():
            path = folder/'random'/objective if name=='All' else folder/f'tapt_{objective}'
            plans[f'{name}_{objective}5'] = (path,5)
        plans[f'All_{objective}10'] = (ALL/ten/objective,10)
    staged = Path('results/mlm_pnu')/five/'staged'
    plans.update(All5=(staged/'mlm',None),All5_pn5=(Path('results/pnu_representation')/five/'mlm5_full_pn',5),
                 All5_pnu5=(staged/'pnu_original_steps/pnu',5), raw_pn10=(PREVIOUS/dataset/'raw10',10),
                 raw_full=(UNIFIED/base/'full',100),All_full=(ALL/base/'label100/full',100))
    return plans


def sampled(rows, ids, cap):
    rng = np.random.default_rng(SEED)
    permuted = rng.permutation(sorted(ids)).tolist()
    ordered = sorted(permuted,key=lambda i:(rows[i].label,rows[i].project,len(rows[i].code).bit_length()))
    if len(ordered)<=cap:
        return sorted(ordered)
    offset = rng.uniform()
    return sorted(ordered[int((k+offset)*len(ordered)/cap)] for k in range(cap))


def unit(values):
    return values/np.maximum(np.linalg.norm(values,axis=-1,keepdims=True),1e-12)


def centroid_scores(features, anchor, y):
    groups = [features[anchor[y==label]] for label in (0,1)]
    if any(len(group)<2 for group in groups):
        raise ValueError('Both training classes need two distinct anchors')
    totals = np.stack([g.sum(0) for g in groups])
    prototype = unit(totals)
    scores = features@(prototype[1]-prototype[0])
    # Remove each anchor from its own centroid in its training-side score.
    held_out = unit(totals[y]-features[anchor])
    own = (features[anchor]*held_out).sum(1)
    other = (features[anchor]*prototype[1-y]).sum(1)
    scores[anchor] = np.where(y==1,own-other,other-own)
    return scores


@torch.inference_mode()
def inference(model, tokenizer, inputs, device, native):
    model.eval()
    embeddings, predictions = {}, {}
    for ids,batch in batches(tokenizer,inputs,range(len(inputs)),96,device):
        hidden = model.roberta(**batch).last_hidden_state[:,0]
        embeddings.update(zip(ids,hidden.float().cpu().numpy(),strict=True))
        if native:
            p = model.classifier(hidden.unsqueeze(1)).float().softmax(-1)[:,1]
            predictions.update(zip(ids,p.cpu().tolist(),strict=True))
    features = unit(np.stack([embeddings[i] for i in range(len(inputs))]))
    p = np.asarray([predictions[i] for i in range(len(inputs))]) if native else None
    if not np.isfinite(features).all() or (native and not np.isfinite(p).all()):
        raise ValueError('Non-finite encoder output')
    return features,p


def measure(dataset, name, kind, split, y, scores, threshold, reference=None):
    m = evaluate(y,scores,threshold)
    common = dict(dataset=dataset,model=name,kind=kind,split=split,n=len(y),
                  positive=int(np.sum(y)),mcc=m['mcc'],f1=m['f1'],roc_auc=m['roc_auc'],pr_auc=m['pr_auc'])
    common['ce'] = log_loss(y,reference,labels=[0,1]) if reference is not None else ''
    return common


def transfer(dataset,out,rows,splits,labels,device):
    with np.load(PREVIOUS/dataset/'validation.npz') as saved:
        vkeys = saved['ids'].tolist()
        saved_ids = {k:x[:int(n)].tolist() for k,x,n in zip(vkeys,saved['x'],saved['lengths'],strict=True)}
    vrows = [i for i in splits['valid'] if rows[i].source_row in saved_ids]
    valid = sampled(rows,vrows,VALID_CAP)
    train = splits['train']
    ids = train+splits['valid']
    keys = {i:code_key(rows[i].code) for i in ids}
    freq = Counter(keys.values())
    clean = {i for i in train if freq[keys[i]]==1}
    selected = {rate:sampled(rows,set(pool)&clean,TRAIN_CAP)
                for rate,pool in [(5,labels[5]),(10,labels[10]),(100,train)]}
    train_union = sorted(set().union(*selected.values()))
    tokenizer,train_ids = tokenize([rows[i] for i in train_union],CODEBERT,512)
    token_counts = Counter(tuple(x) for x in saved_ids.values())
    token_counts.update(tuple(x) for x in train_ids)
    tok = {i:x for i,x in zip(train_union,train_ids,strict=True) if token_counts[tuple(x)]==1}
    tok.update({i:saved_ids[rows[i].source_row] for i in valid
                if token_counts[tuple(saved_ids[rows[i].source_row])]==1})
    valid = [i for i in valid if i in tok]
    selected = {r:[i for i in ids if i in tok] for r,ids in selected.items()}
    all_ids = sorted(tok)
    position = {i:j for j,i in enumerate(all_ids)}
    validation_ids = np.asarray([position[i] for i in valid])
    train_ids = {r:np.asarray([position[i] for i in v]) for r,v in selected.items()}
    truth = np.asarray([rows[i].label for i in all_ids])
    token_rows = [tok[i] for i in all_ids]
    plans = arms(dataset)
    reference = {rows[i].source_row:rows[i].label for i in splits['valid']}
    write_json(out/'transfer_config.json',dict(seed=SEED,validation_cap=VALID_CAP,train_cap=TRAIN_CAP,
               anchor='clean sampled 5% positives and negatives, equal class centroids with leave-one-out anchors',
               checkpoints={k:str(v[0]) for k,v in plans.items()}))
    results = []
    for name,(path,rate) in plans.items():
        if not any((path/f).is_file() for f in ('model.safetensors','pytorch_model.bin')):
            raise FileNotFoundError(path)
        model = load_model(path,device)
        features,native = inference(model,tokenizer,token_rows,device,rate is not None)
        del model
        anchor = train_ids[5]
        probe = centroid_scores(features,anchor,truth[anchor])
        threshold = validation_threshold(truth[validation_ids],probe[validation_ids])
        for label,ids in [('anchor_loo',anchor),('valid',validation_ids)]:
            results.append(measure(dataset,name,'CLS',label,truth[ids],probe[ids],threshold))
        fields = ('source_row','label','cls_margin','native_probability')
        write_csv(out/f'probe_{name}.csv',fields,
                  ((rows[all_ids[i]].source_row,truth[i],probe[i],native[i] if native is not None else '')
                   for i in validation_ids),lineterminator='\n')
        if native is not None:
            threshold = validation_threshold(truth[validation_ids],native[validation_ids])
            for label,ids in [(f'train{rate}',train_ids[rate]),('valid',validation_ids)]:
                results.append(measure(dataset,name,'head',label,truth[ids],native[ids],threshold,native[ids]))
            predictions = path.with_name(path.name+'_predictions.csv')
            saved = validation(predictions)
            by_id = {int(r['source_row']):(int(r['label']),float(r['probability'])) for r in saved}
            if len(saved)!=len(reference) or {i:y for i,(y,_) in by_id.items()}!=reference:
                raise ValueError(f'Mismatched validation predictions in {predictions}')
            y,p = map(np.asarray,zip(*(by_id[rows[i].source_row] for i in vrows),strict=True))
            t = validation_threshold(y,p)
            results.append(measure(dataset,name,'archived_head','valid_clean',y,p,t,p))
        print(dataset,name,'anchors',len(anchor),'validation',len(valid),flush=True)
    write_csv(out/'transfer.csv',tuple(results[0]),(r.values() for r in results),lineterminator='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets',nargs='+',choices=DATASETS)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args()
    device = torch.device(args.device)
    for dataset in args.datasets:
        out = ROOT/dataset
        out.mkdir(parents=True,exist_ok=True)
        if not (out/'transfer.csv').is_file():
            rows,splits,labels = original_data(dataset)
            transfer(dataset,out,rows,splits,labels,device)


if __name__=='__main__':
    main()

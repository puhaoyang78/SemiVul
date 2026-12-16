"""Matched label- and example-conditioned MLM, with a validation-only downstream gate."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForMaskedLM

from scripts.diagnose_context import code_key
from scripts.diagnose_pretraining import ROOT as PREVIOUS
from scripts.run_baseline_benchmarks import protocol, save, load_model
from scripts.run_icvul import write_csv, write_json
from scripts.run_mlm_pnu import EPOCHS, ROOT as MLM_CHECKPOINTS, masker
from scripts.run_pnu import DATASETS, SEED, risk_checkpoint
from scripts.run_pnu_rank import matched_data
from scripts.run_pnu_tapt import MLM
from src.behavior_proxy import jaccard
from src.evaluation import evaluate, validation_threshold
from src.model import batches, embed, optimize, pad_inputs, predict, tokenize
from src.pnu import conditional_risks, sample_schedule
from src.reference_mlm import aggregate, recovery_cost


ROOT = Path('results/class_reference_mlm')
ARMS = ('ordinary','random','vector','class_reference')
STEPS = 256
TARGETS = 32
VIEW_CAP = 2048
TEMPERATURE = 5.
FUSION = .5


def read(path):
    return json.loads(path.read_text())


def matching_ids(target, inputs, keys):
    return keys[target],tuple(inputs[target])


def ref_order(order, groups, inputs, keys):
    rng = np.random.default_rng(SEED+10)
    duplicate_keys = {i:matching_ids(i,inputs,keys) for i in np.unique(order).tolist()+groups[0]+groups[1]}
    result = []
    for targets in order:
        forbidden_text = {duplicate_keys[i][0] for i in targets}
        forbidden_input = {duplicate_keys[i][1] for i in targets}
        selected = []
        for pool in groups:
            start = len(selected)
            for i in rng.permutation(pool):
                text,tokens = duplicate_keys[i]
                if text not in forbidden_text and tokens not in forbidden_input:
                    selected.append(i)
                    forbidden_text.add(text)
                    forbidden_input.add(tokens)
                if len(selected)==start+2:
                    break
        if len(selected)!=4:
            raise ValueError('Cannot sample distinct positive and negative references')
        result.append(selected)
    return np.asarray(result)


def masked_targets(original, collator, special, mask_id):
    excluded = torch.isin(original,special)
    masked,labels = collator.torch_mask_tokens(original.clone(),excluded)
    empty = torch.where((labels!=-100).sum(1)==0)[0]
    if len(empty):
        if excluded[empty].all(1).any():
            raise ValueError('Training function lacks content tokens')
        position = (~excluded[empty]).int().argmax(1)
        labels[empty,position] = original[empty,position]
        masked[empty,position] = mask_id
    return masked,labels


def apply_context(query, refs, arm, class_y, vectors):
    if arm=='ordinary':
        return None
    if arm=='random':
        return FUSION*aggregate(query,refs[:,[0,2]],TEMPERATURE)
    if arm=='vector':
        return FUSION*vectors(class_y)
    negative = FUSION*aggregate(query,refs[:,:2],TEMPERATURE)
    positive = FUSION*aggregate(query,refs[:,2:],TEMPERATURE)
    if arm=='class_reference':
        return torch.where(class_y[:,None].bool(),positive,negative)
    return positive,negative


def initialize(path,device):
    torch.manual_seed(SEED)
    model,info = AutoModelForMaskedLM.from_pretrained(path,local_files_only=True,output_loading_info=True)
    if info['missing_keys'] or info['mismatched_keys']:
        raise ValueError(f'Incomplete common MLM checkpoint in {path}')
    vector = torch.nn.Embedding.from_pretrained(torch.zeros(2,model.config.hidden_size),freeze=False)
    return torch.nn.ModuleDict(dict(mlm=model,vectors=vector)).to(device)


def train(out,start,arm,tokenizer,inputs,labels,order,references,config,device):
    usage = out/'usage.json'
    if (out/'mlm/model.safetensors').is_file() and usage.is_file():
        return read(usage)
    out.mkdir(parents=True,exist_ok=True)
    bundle = initialize(start,device)
    collator = masker(tokenizer,SEED)
    special = torch.tensor(tokenizer.all_special_ids)
    mode = config.get('risk')
    model = bundle['mlm']
    counts,losses,corrections = [],[],[]
    def batches_to_train():
        for targets,refs in zip(order,references,strict=True):
            batch = pad_inputs(tokenizer,inputs,[*targets,*refs])
            # References have the same encoder exposure in all four arms. Only targets are masked.
            masked,target = masked_targets(batch.input_ids[:TARGETS],collator,special,tokenizer.mask_token_id)
            batch.input_ids[:TARGETS] = masked
            counts.append((int(batch.attention_mask[:TARGETS].sum()),int(batch.attention_mask[TARGETS:].sum()),
                           batch.input_ids.numel(),int((target!=-100).sum())))
            batch['target_ids'] = target
            batch['class_y'] = torch.tensor([labels.get(i,-1) for i in targets])
            yield batch.to(device)

    def objective(net,batch):
        y = batch.pop('class_y')
        targets = batch.pop('target_ids')
        state = model.roberta(**batch).last_hidden_state
        keep = targets!=-100
        anchors = torch.where(keep)[0]
        query,refs = state[:TARGETS,0],state[TARGETS:,0].expand(TARGETS,-1,-1)
        context = apply_context(query,refs,arm,y,net['vectors'])
        masked = state[:TARGETS][keep]
        target = targets[keep]
        n = keep.sum(1)
        if not isinstance(context,tuple):
            cost = recovery_cost(model.lm_head,masked,target,anchors,TARGETS,context)
            if config.get('match_two_heads'):
                second = recovery_cost(model.lm_head,masked,target,anchors,TARGETS,context)
                cost = .5*(cost+second)
            loss = (cost/n).mean()
        else:
            p,n_ctx = context
            positive = recovery_cost(model.lm_head,masked,target,anchors,TARGETS,p)/n
            negative = recovery_cost(model.lm_head,masked,target,anchors,TARGETS,n_ctx)/n
            risks = conditional_risks((positive[:8],negative[:8]),(positive[8:16],negative[8:16]),
                                      (positive[16:],negative[16:]),config['prior'])
            loss = risks['pn'] if mode=='pn' else .5*(risks['pn']+risks[mode])
            if mode!='pn':
                corrections.append(risks[mode.removeprefix('nn')+'_correction'].detach())
        losses.append(loss.detach())
        return loss

    torch.cuda.reset_peak_memory_stats(device)
    begin = perf_counter()
    optimize(bundle,batches_to_train(),objective,config,device,arm)
    trace = torch.stack(losses).float().cpu().numpy()
    if not np.isfinite(trace).all() or len(trace)!=len(order):
        raise ValueError(f'Nonfinite or incomplete recovery trace for {arm}')
    keys = ('target_tokens','reference_tokens','padded_encoder_tokens','masked_targets')
    stats = dict(updates=len(order),target_draws=int(order.size),reference_draws=int(references.size),
                 distinct_targets=int(np.unique(order).size),distinct_references=int(np.unique(references).size),
                 **dict(zip(keys,np.asarray(counts).sum(0).tolist(),strict=True)),
                 seconds=perf_counter()-begin,peak_bytes=torch.cuda.max_memory_allocated(device),
                 mean_loss=float(trace.mean()))
    if corrections:
        corr = torch.stack(corrections).cpu().numpy()
        stats['clip_fraction'] = float((corr<0).mean())
    write_csv(out/'loss.csv',('step','loss',*keys),
              ((j,float(x),*c) for j,(x,c) in enumerate(zip(trace,counts,strict=True),1)),lineterminator='\n')
    if arm=='vector':
        np.save(out/'vectors.npy',bundle['vectors'].weight.detach().cpu().numpy())
    save(model,out/'mlm')
    write_json(usage,stats)
    return stats


def visible_grams(tokens, masked=None):
    content = tokens[1:-1]
    if masked is None:
        return set(zip(content,content[1:],content[2:]))
    visible = ~masked[1:-1]
    return {(a,b,c) for a,b,c,valid in zip(content,content[1:],content[2:],
                                          visible[:-2]&visible[1:-1]&visible[2:]) if valid}


def control_panel(rows, inputs, valid, groups, keys, masks):
    lex = {i:visible_grams(inputs[i],masks.get(i)) for i in set(valid).union(*groups)}
    buckets = [defaultdict(list),defaultdict(list)]
    for y,group in enumerate(groups):
        for i in group:
            if rows[i].project:
                buckets[y][rows[i].project].append(i)
    panel = {}
    rng = np.random.default_rng(SEED+5)
    for i in valid:
        if not lex[i]:
            continue
        eligible = []
        for group in buckets:
            candidates = [r for r in group[rows[i].project] if 1/1.75<=len(inputs[r])/len(inputs[i])<=1.75]
            if len(candidates)>64:
                candidates = rng.choice(candidates,64,replace=False).tolist()
            eligible.append([(r,jaccard(lex[i],lex[r])) for r in candidates
                             if keys[r]!=keys[i] and inputs[r]!=inputs[i]])
        a,b = eligible
        if len(a)<2 or len(b)<2:
            continue
        # A fixed lexical/length caliper ensures the same validation target admits both categories.
        left = np.asarray([row[1] for row in a])
        right = np.asarray([row[1] for row in b])
        gap = np.abs(left[:,None]-right[None,:])
        len_ratio = np.asarray([len(inputs[r]) for r,_ in a])[:,None]/np.asarray([len(inputs[r]) for r,_ in b])
        quality = np.where((gap<=.05)&(len_ratio>=.8)&(len_ratio<=1.25),
                           (left[:,None]+right[None,:])/2-gap,-np.inf)
        picked = [[],[]]
        match_gaps = []
        for _ in range(2):
            x,z = np.unravel_index(quality.argmax(),quality.shape)
            if not np.isfinite(quality[x,z]):
                break
            picked[0].append(a[x][0])
            picked[1].append(b[z][0])
            match_gaps.append(float(gap[x,z]))
            quality[x,:] = -np.inf
            quality[:,z] = -np.inf
        if len(picked[0])==2:
            panel[i] = (picked[0]+picked[1],match_gaps)
    return panel


@torch.inference_mode()
def recover(out,arm,tokenizer,inputs,rows,validation_masks,panel,device):
    bundle = initialize(out/'mlm',device).eval()
    model = bundle['mlm']
    if arm=='vector':
        bundle['vectors'].weight.copy_(torch.from_numpy(np.load(out/'vectors.npy')).to(device))
    conditions = {
        'ordinary':('ordinary',),
        'random':('random_trained',),
        'vector':('vector_0','vector_1'),
        'class_reference':('reference_0','reference_1','reference_random'),
    }[arm]
    ids = sorted(panel)
    references = sorted({r for group,_ in panel.values() for r in group})
    if arm in ('random','class_reference'):
        values = embed(model.roberta,tokenizer,inputs,references,48,device,True)
        cached = dict(zip(references,torch.from_numpy(values),strict=True))
    masked_inputs = {
        i:np.where(validation_masks[i],tokenizer.mask_token_id,inputs[i]).tolist() for i in ids
    }
    records = []
    for members,batch in batches(tokenizer,masked_inputs,ids,32,device):
        keep = torch.zeros_like(batch.input_ids,dtype=torch.bool)
        for j,i in enumerate(members):
            keep[j,:len(inputs[i])] = torch.from_numpy(validation_masks[i]).to(device)
        anchors = torch.where(keep)[0]
        targets = torch.cat([torch.tensor(np.asarray(inputs[i])[validation_masks[i]],device=device) for i in members])
        with torch.autocast(device.type,dtype=torch.bfloat16):
            state = model.roberta(**batch).last_hidden_state
            if arm in ('random','class_reference'):
                refs = torch.stack([torch.stack([cached[r] for r in panel[i][0]]) for i in members]).to(device)
            for name in conditions:
                context = None
                if name in ('random_trained','reference_random'):
                    context = FUSION*aggregate(state[:,0],refs[:,[0,2]],TEMPERATURE)
                elif name.startswith('reference_'):
                    group = int(name[-1])
                    context = FUSION*aggregate(state[:,0],refs[:,2*group:2*group+2],TEMPERATURE)
                elif name.startswith('vector_'):
                    group = torch.full((len(members),),int(name[-1]),device=device)
                    context = FUSION*bundle['vectors'](group)
                ce,hits = recovery_cost(model.lm_head,state[keep],targets,anchors,len(members),context,accuracy=True)
                cu,hu = ce.cpu().tolist(),hits.cpu().tolist()
                records.extend((name,rows[i].source_row,len(inputs[i]),int(validation_masks[i].sum()),c,int(h))
                               for i,c,h in zip(members,cu,hu,strict=True))
    write_csv(out/'recovery.csv',('condition','source_row','input_tokens','masks','ce_sum','correct'),
              records,lineterminator='\n')


def probe(out,tokenizer,inputs,rows,valid,labels,cfg,device):
    metric = out/'probe.json'
    if metric.is_file():
        return read(metric)
    from src.pnu import train_risk

    labeled = sorted(labels)
    positions = sorted(set(labeled)|set(valid))
    begin = perf_counter()
    vectors = embed(load_model(out/'mlm',device).roberta,tokenizer,inputs,positions,64,device,cfg['bf16'])
    cls = dict(zip(positions,torch.from_numpy(vectors),strict=True))
    embedding_seconds = perf_counter()-begin
    probe_cfg = dict(cfg,batch_size=16,unlabeled_batch=0,unlabeled_pool=0)
    model,header,trace,usage = train_risk(cfg['model'],tokenizer,inputs,labels,[],'pn',
                                         probe_cfg,device,'frozen_probe',cls_features=cls)
    train_p = predict(model,tokenizer,inputs,labeled,128,device,cfg['bf16'],cls_features=cls)
    valid_p = predict(model,tokenizer,inputs,valid,128,device,cfg['bf16'],cls_features=cls)
    train_y = [labels[i] for i in labeled]
    valid_y = [rows[i].label for i in valid]
    threshold = validation_threshold(valid_y,valid_p)
    result = dict(threshold=threshold,train=evaluate(train_y,train_p,threshold),
                  valid=evaluate(valid_y,valid_p,threshold),train_count=len(train_y),valid_count=len(valid_y),
                  valid_positives=sum(valid_y),usage=usage,embedding_seconds=embedding_seconds)
    write_csv(out/'probe_predictions.csv',('split','source_row','label','probability'),
              ((split,rows[i].source_row,y,p) for split,idx,target,scores in
               [('train',labeled,train_y,train_p),('valid',valid,valid_y,valid_p)]
               for i,y,p in zip(idx,target,scores,strict=True)),lineterminator='\n')
    write_csv(out/'probe_loss.csv',('step',*header),((j,*row) for j,row in enumerate(trace,1)),
              lineterminator='\n')
    torch.save(model.classifier.state_dict(),out/'probe_classifier.pt')
    write_json(metric,result)
    return result


def same_exposure(usages,fields):
    anchor = usages[0]
    if any(any(x[k]!=anchor[k] for k in fields) for x in usages):
        raise ValueError('Arms did not receive matching sample/encoder/target exposure')


def compare_recovery(out,panel,rows):
    from scripts.run_icvul import read_csv

    y = {rows[i].source_row:rows[i].label for i in panel}
    modes = defaultdict(dict)
    for arm in ARMS:
        for r in read_csv(out/arm/'recovery.csv'):
            i = int(r['source_row'])
            condition = r['condition']
            if condition.startswith(('reference_','vector_')) and condition[-1] in '01':
                group = 'same' if int(condition[-1])==y[i] else 'opposite'
                condition = condition.rsplit('_',1)[0]+'_'+group
            if i in modes[condition]:
                raise ValueError('Repeated validation condition')
            modes[condition][i] = (float(r['ce_sum']),int(r['correct']),int(r['masks']))
    if any(set(result)!=set(y) for result in modes.values()):
        raise ValueError('Validation branches must share the same target functions')
    results = {}
    for name,values in modes.items():
        for group in ('all',0,1):
            a = np.asarray([v for i,v in values.items() if group=='all' or y[i]==group])
            if len(a):
                loss,correct,targets = a.sum(0)
                results.setdefault(name,{})[str(group)] = dict(functions=len(a),masks=int(targets),
                    ce=float(loss/targets),top1=float(correct/targets),
                    function_mean_ce=float(np.mean(a[:,0]/a[:,2])))
        if all(key in results[name] for key in ('0','1')):
            results[name]['class_mean_ce'] = .5*sum(results[name][str(k)]['function_mean_ce'] for k in (0,1))
    comparisons = {}
    rng = np.random.default_rng(SEED)
    for arm in ('reference_opposite','reference_random','ordinary','random_trained','vector_same'):
        a,b = modes['reference_same'],modes[arm]
        grouped = {}
        for cls in (0,1):
            ids = [i for i,label in y.items() if label==cls]
            if not ids:
                continue
            widths = np.asarray([a[i][2] for i in ids])
            if not np.array_equal(widths,[b[i][2] for i in ids]):
                raise ValueError('Compared masked token counts differ')
            improvement = np.asarray([b[i][0]-a[i][0] for i in ids])/widths
            hits = np.asarray([a[i][1]-b[i][1] for i in ids])/widths
            grouped[str(cls)] = dict(ce_gain=float(improvement.mean()),top1_gain=float(hits.mean()),
                ce_ci95=np.quantile(improvement[rng.integers(len(ids),size=(500,len(ids)))].mean(1),
                                   [.025,.975]).tolist())
        comparisons[arm] = grouped
    return dict(metrics=results,paired=comparisons)


def load_cohort(dataset,rows,splits):
    by_source = {rows[i].source_row:i for i in splits['valid']}
    with np.load(PREVIOUS/dataset/'validation.npz') as cache:
        heldout = [by_source[row] for row in cache['ids']]
        inputs = {i:array[:n].tolist() for i,array,n in zip(heldout,cache['x'],cache['lengths'],strict=True)}
        masks = {i:array[:n].copy() for i,array,n in zip(heldout,cache['mask'],cache['lengths'],strict=True)}
    return heldout,inputs,masks


def stage_one(dataset,device):
    suffix,rows,splits,labels,pool,cfg = matched_data(dataset,5,device)
    out = ROOT/suffix
    marker = out/'stage_one.json'
    artifacts = ('mlm/model.safetensors','probe_predictions.csv','recovery.csv')
    if marker.is_file() and all((out/arm/file).is_file() for arm in ARMS for file in artifacts):
        return read(marker)
    out.mkdir(parents=True,exist_ok=True)
    parent = MLM_CHECKPOINTS/suffix/'staged'
    start = parent/'mlm'
    history = read(parent/'mlm_epochs.json')
    if len(history)!=EPOCHS or any(e['mlm_distinct']!=len(splits['train']) for e in history):
        raise ValueError(f'Expected a common all-train MLM checkpoint in {parent}')
    pretrain = dict(MLM,steps=STEPS,warmup_steps=round(.1*STEPS))
    protocol(out,dict(seed=SEED,start=str(start),mlm=pretrain,classification=cfg,
                      target_batch=TARGETS,ref_batch=4,temperature=TEMPERATURE,fusion=FUSION,
                      validation_panel_cap=VIEW_CAP,reference_lexical_caliper=.05))
    heldout,inputs,masks = load_cohort(dataset,rows,splits)
    train_ids = sorted(labels)
    tokenizer,tokens = tokenize([rows[i] for i in train_ids],cfg['model'],512)
    inputs.update(zip(train_ids,tokens,strict=True))
    keys = {i:code_key(rows[i].code) for i in inputs}
    text_count = Counter(keys[i] for i in train_ids)
    token_count = Counter(tuple(inputs[i]) for i in train_ids)
    groups = [[i for i in train_ids if labels[i]==y and text_count[keys[i]]==token_count[tuple(inputs[i])]==1]
              for y in (0,1)]
    order = sample_schedule(train_ids,TARGETS,STEPS,SEED)
    references = ref_order(order,groups,inputs,keys)
    rng = np.random.default_rng(SEED)
    candidates = sorted(rng.choice(heldout,min(len(heldout),VIEW_CAP),replace=False).tolist())
    panel = control_panel(rows,inputs,candidates,groups,keys,masks)
    if not panel:
        raise ValueError(f'No matched validation reference panel in {dataset}')
    write_csv(out/'panels.csv',('source_row','negative1','negative2','positive1','positive2','visible_gap1','visible_gap2'),
              ((rows[i].source_row,*(rows[j].source_row for j in refs),*gaps)
               for i,(refs,gaps) in panel.items()),lineterminator='\n')
    print(dataset,'training labels',len(labels),'unique reference bank',[len(a) for a in groups],
          'validation targets',len(panel),'/',len(candidates),flush=True)
    usages,probes = [],{}
    for arm in ARMS:
        folder = out/arm
        usages.append(train(folder,start,arm,tokenizer,inputs,labels,order,references,pretrain,device))
        if not (folder/'recovery.csv').is_file():
            recover(folder,arm,tokenizer,inputs,rows,masks,panel,device)
        probes[arm] = probe(folder,tokenizer,inputs,rows,heldout,labels,cfg,device)
        print(dataset,arm,'probe PR-AUC',probes[arm]['valid']['pr_auc'],flush=True)
    same_exposure(usages,('updates','target_draws','reference_draws','distinct_targets','distinct_references',
                          'target_tokens','reference_tokens','padded_encoder_tokens','masked_targets'))
    same_exposure([x['usage'] for x in probes.values()],
                  ('updates','prior','sample_draws','unique_samples','tokens'))
    recovery = compare_recovery(out,panel,rows)
    case = dict(dataset=dataset,seed=SEED,reference_counts=list(map(len,groups)),
                validation_panel_count=len(panel),validation_target_count=len(candidates),
                panel_mean_jaccard_gap=float(np.mean([g for _,g in panel.values()])),
                recovery=recovery,probe=probes,mlm=dict(zip(ARMS,usages,strict=True)))
    write_json(marker,case)
    return case


def decide(cases):
    passed,impacts,checks = [],[],{}
    for case in cases:
        dataset = case['dataset']
        scores = case['recovery']['metrics']
        same = scores['reference_same'].get('class_mean_ce')
        opposite = scores['reference_opposite'].get('class_mean_ce')
        random = scores['reference_random'].get('class_mean_ce')
        probe = {k:r['valid']['pr_auc'] for k,r in case['probe'].items()}
        gain = probe['class_reference']-probe['ordinary']
        impacts.append(gain)
        recovery_pass = same is not None and same<min(opposite,random)
        probe_pass = gain>=.01 and probe['class_reference']>probe['random']
        checks[dataset] = dict(recovery_pass=recovery_pass,probe_pass=probe_pass,probe_delta=gain)
        if recovery_pass and probe_pass:
            passed.append(dataset)
    mean = float(np.mean(impacts))
    return dict(conditions=checks,passed=passed,mean_delta=mean,
                start=len(cases)==3 and len(passed)>=2 and mean>0)


def stage_two(dataset,device):
    from scripts.run_pnu import score_checkpoint
    from scripts.run_pnu_rank import matched_inputs
    from scripts.run_relative_pnu import WEIGHT

    if not read(ROOT/'gate.json')['start']:
        raise ValueError('Stage two requires a passing three-dataset validation gate')
    suffix,rows,splits,labels,pool,cfg = matched_data(dataset,5,device)
    out = ROOT/suffix/'stage_two'
    out.mkdir(exist_ok=True)
    start = MLM_CHECKPOINTS/suffix/'staged/mlm'
    pretrain = dict(MLM,steps=STEPS,warmup_steps=round(.1*STEPS),prior=cfg['prior'],match_two_heads=True)
    protocol(out,dict(mlm=pretrain,classification=cfg,start=str(start),
                      arms=['ordinary','random','reference_pn','reference_pnu','relative_pnu']))
    y_pools = [sorted(i for i,y in labels.items() if y==k) for k in (0,1)]
    order = np.concatenate((sample_schedule(y_pools[1],8,STEPS,SEED),
                            sample_schedule(y_pools[0],8,STEPS,SEED+1),
                            sample_schedule(pool,16,STEPS,SEED+2)),axis=1)
    ids = sorted(labels.keys() | set(order.ravel()))
    tokenizer,tokens = tokenize([rows[i] for i in ids],cfg['model'],512)
    inputs = dict(zip(ids,tokens,strict=True))
    keys = {i:code_key(rows[i].code) for i in ids}
    references = ref_order(order,y_pools,inputs,keys)
    usages,results = [],{}
    arms = [('ordinary','ordinary',None),('random','random',None),
            ('reference_pn','conditional','pn'),('reference_pnu','conditional',cfg['pnu_mode'])]
    for name,arm,mode in arms:
        usages.append(train(out/name,start,arm,tokenizer,inputs,labels,order,references,
                            dict(pretrain,risk=mode),device))
    same_exposure(usages,('updates','target_draws','reference_draws','target_tokens','reference_tokens',
                          'padded_encoder_tokens','masked_targets'))
    tokenizer,inputs = matched_inputs(rows,splits,labels,pool,cfg)
    downstream_usage = []
    for name in [n for n,_,_ in arms]+['relative_pnu']:
        folder = out/name
        folder.mkdir(exist_ok=True)
        source = out/('ordinary' if name=='relative_pnu' else name)/'mlm'
        options = dict(cfg,relative='pnu',relative_weight=WEIGHT) if name=='relative_pnu' else cfg
        checkpoint = folder/'pnu'
        model = risk_checkpoint(checkpoint,source,tokenizer,inputs,labels,pool,cfg['pnu_mode'],
                                options,device,ranking='none')
        results[name] = score_checkpoint(model,checkpoint,'pnu',tokenizer,inputs,rows,splits,cfg,device,folder)
        downstream_usage.append(read(folder/'pnu_usage.json'))
        del model
    same_exposure(downstream_usage,('updates','prior','sample_draws','unique_samples','tokens'))
    write_json(out/'summary.json',dict(metrics=results,classification=downstream_usage,
                                      pretraining=dict(zip([n for n,_,_ in arms],usages,strict=True))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets',nargs='+',choices=DATASETS)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args()
    device = torch.device(args.device)
    cases = [stage_one(d,device) for d in args.datasets]
    decision = decide(cases)
    if set(args.datasets)==set(DATASETS) and len(args.datasets)==3:
        write_json(ROOT/'gate.json',decision)
    print(decision,flush=True)
    if decision['start']:
        for dataset in DATASETS:
            stage_two(dataset,device)


if __name__=='__main__':
    main()

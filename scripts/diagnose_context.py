"""Diagnose natural local-context ambiguities with existing MLM checkpoints."""
import argparse
from collections import Counter, defaultdict
from hashlib import blake2b
from itertools import islice
import json
from pathlib import Path
import re
from sys import intern

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from scripts.diagnose_pretraining import ROOT as PREVIOUS, checkpoints
from scripts.run_icvul import CODEBERT, write_csv, write_json
from scripts.run_pnu import DATASETS, SEED, original_data
from scripts.run_pnu_tapt import MLM
from src.model import batches
from src.pnu import sample_schedule

ROOT = Path('results/context_transfer')
RADIUS = 4
MID_RADIUS = 32
LEX_LIMIT = 160
MAX_PAIRS = 1200
MAX_CENTERS = 64
IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z_0-9]+\Z')
LEXER = re.compile(r'''//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[A-Za-z_][A-Za-z_0-9]*|[0-9]+|[^\s]''')


def lexical(code):
    return tuple(intern(m.group()) for m in islice(LEXER.finditer(code), LEX_LIMIT)
                 if not m.group().startswith(('//', '/*')))


def lexical_keys(words, project):
    bucket = len(words).bit_length()
    for i in range(RADIUS, len(words)-RADIUS):
        if IDENTIFIER.fullmatch(words[i]):
            yield (project, bucket, words[i-RADIUS:i], words[i+1:i+1+RADIUS]), words[i]


def code_key(code):
    return blake2b(' '.join(code.split()).encode(), digest_size=16).digest()


def lexical_coverage(dataset, out, rows, splits, labels, valid_ids):
    train = sorted(splits['train'])
    ids = train + splits['valid']
    text_keys = {i:code_key(rows[i].code) for i in ids}
    count = Counter(text_keys.values())
    lex = {i:lexical(rows[i].code) for i in ids if count[text_keys[i]] == 1}
    prefixes = Counter(lex.values())
    eligible = {i for i,v in lex.items() if prefixes[v] == 1 and rows[i].project}
    keys = {key for i in valid_ids if i in eligible for key,_ in lexical_keys(lex[i],rows[i].project)}
    if not keys:
        raise ValueError('Missing validation lexical contexts')
    groups, labeled_groups = defaultdict(list), defaultdict(list)
    for i in train:
        if i in eligible:
            buckets = labeled_groups if i in labels else groups
            buckets[rows[i].project,len(lex[i]).bit_length()].append(i)
    rng = np.random.default_rng(SEED)
    equal_l, equal_u = set(), set()
    for g,labeled in sorted(labeled_groups.items()):
        n = min(len(labeled),len(groups[g]))
        equal_l.update(rng.choice(labeled,n,replace=False).tolist())
        equal_u.update(rng.choice(groups[g],n,replace=False).tolist())
    seen = set(sample_schedule(train,MLM['batch_size'],MLM['steps'],SEED).ravel().tolist())
    corpora = dict(L=set(labels) & eligible,L_matched=equal_l,U_matched=equal_u,
                   All_seen=seen & eligible,All=set(train) & eligible)
    by_template = {name:defaultdict(set) for name in corpora}
    for i in train:
        if i not in eligible:
            continue
        pools = [by_template[name] for name,group in corpora.items() if i in group]
        for key,token in lexical_keys(lex[i],rows[i].project):
            if key in keys:
                for pool in pools:
                    if len(pool[key]) < 2:
                        pool[key].add(token)
    result = []
    for name,group in corpora.items():
        found = by_template[name]
        ambiguous = sum(len(t)>1 for t in found.values())
        result.append(dict(dataset=dataset,corpus=name,functions=len(group),queries=len(keys),
                           covered=len(found),ambiguous=ambiguous,covered_rate=len(found)/len(keys),
                           ambiguity_rate=ambiguous/len(keys)))
    write_csv(out/'lexical.csv',tuple(result[0]),(r.values() for r in result),lineterminator='\n')
    print(dataset,'lexical contexts',len(keys),'eligible train',len(corpora['All']),flush=True)


def natural_pairs(tokens, rows, positions, allowed):
    rng = np.random.default_rng(SEED)
    index = defaultdict(list)
    all_tokens = [tuple(map(int,x)) for x in tokens]
    for i, (x, pos) in enumerate(zip(all_tokens,positions,strict=True)):
        if not rows[pos].project:
            continue
        targets = [j for j in range(RADIUS+1,len(x)-1-RADIUS) if x[j] in allowed]
        if len(targets)>MAX_CENTERS:
            targets = rng.choice(targets,MAX_CENTERS,replace=False)
        for j in targets:
            key = rows[pos].project,x[j-RADIUS:j],x[j+1:j+1+RADIUS]
            index[key].append((i,j))
    repeated = [g for g in index.values() if len(g)>1]
    grams, used, pairs = {}, set(), []
    for k in rng.permutation(len(repeated)):
        group = repeated[k]
        # Limit extremely common templates without choosing members using labels or outputs.
        draw = [group[j] for j in rng.permutation(len(group))[:48] if group[j][0] not in used]
        accepted = False
        for offset, (a,p) in enumerate(draw):
            left = all_tokens[a]
            first = rows[positions[a]]
            event = first.commit or first.source_group
            for b,q in draw[offset+1:]:
                right = all_tokens[b]
                second = rows[positions[b]]
                if (a==b or allowed[left[p]]==allowed[right[q]]
                        or max(len(left),len(right))>1.25*min(len(left),len(right))
                        or (event and event==(second.commit or second.source_group))):
                    continue
                for i,x in ((a,left),(b,right)):
                    if i not in grams:
                        grams[i] = set(zip(x[1:-3],x[2:-2],x[3:-1]))
                if len(grams[a]&grams[b]) >= .95*len(grams[a]|grams[b]):
                    continue
                pairs.append((a,p,b,q))
                used.update((a,b))
                accepted = True
                break
            if accepted:
                break
        if len(pairs)>=MAX_PAIRS:
            break
    if not pairs:
        raise ValueError('No natural pairs on the frozen validation cohort')
    return pairs


@torch.inference_mode()
def recover(model, tokenizer, tokens, trials, view, device):
    locations, original, choices, inputs = [], [], [], []
    for i,j,other in trials:
        s = list(tokens[i])
        original.append(s[j])
        choices.append(other)
        s[j] = tokenizer.mask_token_id
        if view=='crop':
            s = [s[0],*s[j-RADIUS:j+RADIUS+1],s[-1]]
            j = RADIUS+1
        inputs.append(s)
        locations.append(j)
    output = {}
    for ids,batch in batches(tokenizer,inputs,range(len(inputs)),32,device):
        j = torch.tensor([locations[i] for i in ids],device=device)
        a = torch.arange(len(ids),device=device)
        if view in ('local_position','local32'):
            positions = torch.arange(batch.input_ids.shape[1],device=device)[None,:]
            radius = MID_RADIUS if view=='local32' else RADIUS
            keep = (positions-j[:,None]).abs() <= radius
            keep |= positions==0
            keep |= positions==(batch.attention_mask.sum(1)-1)[:,None]
            original_attention = batch.attention_mask
            batch['position_ids'] = original_attention.cumsum(1)*original_attention+tokenizer.pad_token_id
            batch['attention_mask'] = original_attention*keep
        states = model.roberta(**batch).last_hidden_state
        target = torch.tensor([original[i] for i in ids],device=device)
        other = torch.tensor([choices[i] for i in ids],device=device)
        scores = model.lm_head(states[a,j]).float()
        gap = scores[a,target]-scores[a,other]
        ce = torch.nn.functional.cross_entropy(scores,target,reduction='none')
        cls_scores = model.lm_head(states[:,0]).float()
        cls_gap = cls_scores[a,target]-cls_scores[a,other]
        values = zip((scores.argmax(1)==target).cpu().tolist(),ce.cpu().tolist(),
                     gap.cpu().tolist(),cls_gap.cpu().tolist(),strict=True)
        output.update(zip(ids,values,strict=True))
    return [output[i] for i in range(len(trials))]


def context(dataset, out, rows, splits, labels, device):
    with np.load(PREVIOUS/dataset/'validation.npz') as cohort:
        keys = cohort['ids'].tolist()
        tokens = [x[:int(n)].tolist() for x,n in zip(cohort['x'],cohort['lengths'],strict=True)]
    positions = {rows[i].source_row:i for i in splits['valid']}
    valid = [positions[i] for i in keys]
    tokenizer = AutoTokenizer.from_pretrained(CODEBERT,local_files_only=True)
    allowed = {i:name.removeprefix('Ġ') for name,i in tokenizer.get_vocab().items()
               if IDENTIFIER.fullmatch(name.removeprefix('Ġ'))}
    lexical_coverage(dataset,out,rows,splits,labels,valid)
    pairs = natural_pairs(tokens,rows,valid,allowed)
    trials = [(i,j,tokens[k][l]) for a,p,b,q in pairs for i,j,k,l in ((a,p,b,q),(b,q,a,p))]
    rng = np.random.default_rng(SEED)
    random = []
    for z,(i,j,other) in enumerate(trials):
        candidates = [k for k in range(RADIUS+1,len(tokens[i])-1-RADIUS) if k!=j and tokens[i][k] in allowed]
        if candidates:
            random.append((z,(i,int(rng.choice(candidates)),other)))
    model_paths = {k:p/'mlm' for k,p in checkpoints(dataset).items()}
    model_paths['All5']=Path(f'results/mlm_pnu/{dataset}/seed42/label5/staged/mlm')
    header = ('dataset','model','view','kind','pair','source_row','target_pos','target','alternative',
              'target_outside','alternative_outside','hit','ce','gap','cls_gap')
    write_csv(out/'pairs.csv',('pair','left_row','left_pos','right_row','right_pos','project','left_length','right_length'),
              ((k,keys[a],p,keys[b],q,rows[valid[a]].project,len(tokens[a]),len(tokens[b]))
               for k,(a,p,b,q) in enumerate(pairs)),lineterminator='\n')
    for arm,path in model_paths.items():
        model,info = AutoModelForMaskedLM.from_pretrained(path,local_files_only=True,output_loading_info=True)
        if info['missing_keys'] or info['mismatched_keys']:
            raise ValueError(f'Incomplete MLM weights in {path}')
        model.eval().to(device)
        records = []
        views = [
            ('contrast',list(enumerate(trials)),('crop','local_position','local32','full')),
            ('ordinary',random,('crop','full'))]
        for kind,panel,selected_views in views:
            for view in selected_views:
                scores = recover(model,tokenizer,tokens,[t for _,t in panel],view,device)
                for (z,(i,p,other)),score in zip(panel,scores,strict=True):
                    outside = tokens[i][:p-RADIUS] + tokens[i][p+RADIUS+1:]
                    target = tokens[i][p]
                    records.append((dataset,arm,view,kind,z//2,keys[i],p,target,other,
                                    outside.count(target),outside.count(other),*score))
        write_csv(out/f'context_{arm}.csv',header,records,lineterminator='\n')
        print(dataset,arm,'natural pairs',len(pairs),flush=True)
        del model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets',nargs='+',choices=DATASETS)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args()
    device = torch.device(args.device)
    for dataset in args.datasets:
        out = ROOT/dataset
        out.mkdir(parents=True,exist_ok=True)
        config = dict(seed=SEED,radius=RADIUS,mid_radius=MID_RADIUS,pair_cap=MAX_PAIRS,
                      center_cap=MAX_CENTERS,lexical_prefix=LEX_LIMIT,distinct_target='ignore leading whitespace',
                      validation=str(PREVIOUS/dataset/'validation.npz'))
        marker = out/'context_config.json'
        previous = json.loads(marker.read_text()) if marker.is_file() else {}
        complete = all((out/f'context_{arm}.csv').is_file() for arm in ('L','U','All','All5'))
        if complete and previous==config:
            continue
        rows,splits,labels = original_data(dataset)
        context(dataset,out,rows,splits,labels[5],device)
        write_json(marker,config)


if __name__=='__main__':
    main()

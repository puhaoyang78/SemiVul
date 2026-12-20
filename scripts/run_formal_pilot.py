"""PILOT release stages on the shared split. Run with the original Transformers 4.30 AdamW."""
import argparse
import json
import logging
import sys
from importlib.metadata import version
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import TensorDataset

from scripts.formal_data import CODEBERT, DATASETS, RATES, ROOT, SEEDS, finish, run_budgets, timed
from src.io_utils import write_csv, write_json


PILOT = Path('baselines/PILOT')


def prepare_source(source_dir):
    files = {}
    for name in ('run.py', 'model.py'):
        files[name] = (PILOT / name).read_text()
    run = files['run.py']
    run = run.replace(
        'try:\n    from torch.utils.tensorboard import SummaryWriter\n'
        'except:\n    from tensorboardX import SummaryWriter\n', '')
    run = run.replace('os.environ["CUDA_VISIBLE_DEVICES"] = "0"',
                      'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")')
    # The positive percentile is never read by the candidate selector.
    run = run.replace('prob_la = probs_la[round(0.20*len(probs_la))]',
                      'prob_la = probs_la[round(0.20*len(probs_la))] if probs_la else None')
    # The formal runner supplies cached validation inputs and holds test out until selection.
    run = run.replace("eval_dataset = TextDataset(tokenizer, args,args.eval_data_file, epoch=-1)",
                      "eval_dataset = args.validation")
    run = run.replace("        evaluate(args,model,tokenizer,type='test')", "")
    run = run.replace("    for i in range(args.P_num+args.N_num):\n        if i not in indexes_la and i not in indexes_rn:",
                      "    assigned = set(indexes_la) | set(indexes_rn)\n"
                      "    for i in range(args.train_size):\n        if i not in assigned:")
    # Retain the candidates and weights after each author-defined iteration.
    run = run.replace('def iterative(args, model, tokenizer,eval_dataset=None,',
                      'def iterative(args, model, tokenizer, round_no, eval_dataset=None,')
    run = run.replace('= iterative(args, model, tokenizer,\n', '= iterative(args, model, tokenizer, i,\n')
    run = run.replace('    # RP and RN increase simultaneously according to the threshold', '''
    with open(os.path.join(args.labels_file, f'round_{round_no + 1:02d}_predictions.csv'),
              'w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['row_index', 'source_id', 'probability'])
        writer.writerows((i, args.sources[i], float(p[0]))
                         for i, p in zip(indexes_un, logits))

    # RP and RN increase simultaneously according to the threshold''')
    model = files['model.py'].replace('        cls = cls.squeeze()\n', '')
    (source_dir/'run.py').write_text(run)
    (source_dir/'model.py').write_text(model)


def initialize(official, seed, mixed=False):
    official.set_seed(seed)
    config = official.RobertaConfig.from_pretrained(CODEBERT, num_labels=1)
    encoder = official.RobertaForSequenceClassification.from_pretrained(CODEBERT, config=config)
    # Recompute activations on backward so 512-token FP32 batches fit on a shared 24 GiB GPU.
    encoder.gradient_checkpointing_enable()
    cls = official.Model_train_3 if mixed else official.Model
    return cls(encoder, config, None, None)


@torch.inference_mode()
def scores(model, tokens, ids):
    model.eval()
    return np.concatenate([model(tokens[ids[i:i+64]].cuda())[0][:,0].cpu().numpy()
                           for i in range(0, len(ids), 64)])


def run(official, dataset, rate, rows, parts, labels, tokens, seed):
    out = ROOT/dataset/f'seed{seed}'/f'label{rate}'/'pilot'
    out.mkdir(parents=True, exist_ok=True)
    if (out/'usage.json').exists():
        return
    train, valid = parts['train'], parts['valid']
    anchors = [j for j,i in enumerate(train) if labels.get(i)==1]
    sources = [rows[i].source_row for i in train]
    # Only the number of anchors, nominal sampling rate and training size are public.
    # The release uses ratio*P_num in both cutoffs, and P_num+N_num for the pool size.
    ratio = rate/100
    p_num = len(anchors)/ratio
    config = dict(dataset=dataset, percent=rate, seed=seed, positive_labels=len(anchors), negative_labels=0,
                  training_rows=len(train), model=str(CODEBERT), block_size=512, epoch=5, train_batch_size=32,
                  eval_batch_size=64, learning_rate=2e-5, adam_epsilon=1e-8, weight_decay=0., max_grad_norm=1.,
                  warmup_fraction=.1, label_ratio=ratio, P_num=p_num, N_num=len(train)-p_num,
                  versions={k:version(k) for k in ('torch','transformers','pytorch-metric-learning')})
    path = out/'config.json'
    if path.exists() and json.loads(path.read_text())!=config:
        raise ValueError('PILOT protocol mismatch')
    write_json(path, config)
    val = TensorDataset(tokens[valid], torch.tensor([rows[i].label for i in valid]), torch.full((len(valid),), -1))
    args = SimpleNamespace(**config, validation=val, do_test=False, n_gpu=1, train_size=len(train),
                           sources=sources, local_rank=-1, device=torch.device('cuda'),
                           per_gpu_train_batch_size=32, per_gpu_eval_batch_size=64,
                           gradient_accumulation_steps=1, fp16=False, start_step=0, start_epoch=0,
                           evaluate_during_training=True, labels_file=str(out))
    history = []
    def examples(assigned):
        return TensorDataset(tokens[[train[i] for i,y,e in assigned]], torch.tensor([y for i,y,e in assigned]),
                             torch.tensor([e for i,y,e in assigned]))

    def train_stage(name, assigned):
        folder = out/name
        checkpoint = folder/'checkpoint-best-acc/model.bin'
        if (folder/'stage.json').exists():
            history.append(json.loads((folder/'stage.json').read_text()))
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            return checkpoint
        folder.mkdir(exist_ok=True)
        args.output_dir = str(folder)
        begin = perf_counter()
        model = initialize(official, seed, name=='mixed')
        official.train(args, examples(assigned), model, None)
        if not checkpoint.is_file():
            raise RuntimeError(f'No validation checkpoint for {name}')
        timed(history, name, begin, examples=len(assigned), epochs=5, gradient_checkpointing=True, updates=5*ceil(len(assigned)/32))
        write_json(folder/'stage.json', history[-1])
        return checkpoint

    def load(checkpoint):
        model = initialize(official, seed, checkpoint.parent.parent.name=='mixed')
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        return model.cuda()

    def assignments(positive, negative, epoch):
        # TextDataset appends the same object twice for a tie in both sets.
        # Its second assignment changes both references to label 0.
        a, b = set(positive), set(negative)
        return [(i, int(i not in b), epoch) for i in sorted(a | b) for ids in (a, b) if i in ids]

    known = set(anchors)
    initial = [(i,int(i in known),-1) for i in range(len(train))]
    write_csv(out/'anchors.csv', ('source_row','label'), ((sources[i],1) for i in anchors))
    first = train_stage('initial', initial)
    start = perf_counter()
    selector = load(first)
    rn = official.Select(selector, examples(initial), args)
    del selector
    timed(history, 'distance', start, negatives=len(rn), updates=0)
    official.writeindex(out/'indexes_rn.txt', rn)
    second = train_stage('retrain', assignments(anchors,rn,-1))
    model = load(second)
    args.output_dir = str(out/'retrain')
    used = assignments(anchors,rn,0)
    un = sorted(set(range(len(train))) - known - set(rn))
    for r in range(5):
        start = perf_counter()
        prob_la, prob_rn = official.train_iterative(args, examples(used), model, epoch_now=r)
        rest = examples([(i,-1,-1) for i in un])
        anchors,rn,un,rp_add,rn_add = official.iterative(args, model, None, r, rest, anchors, rn, un, prob_la, prob_rn)
        timed(history, f'round{r+1}', start, examples=len(used), epochs=1, gradient_checkpointing=True, updates=ceil(len(used)/32),
              added_positive=len(rp_add), added_negative=len(rn_add), remaining=len(un))
        write_csv(out/f'round_{r+1:02d}_selected.csv', ('source_row','label'),
                  ((sources[i],y) for i,y,e in assignments(rp_add,rn_add,r+1)))
        write_json(out/'progress.json', history)
        if not un:
            break
        used.extend(assignments(rp_add,rn_add,r+1))
        official.evaluate(args, model, None)
    del model
    mixed = assignments(anchors,rn,0)
    write_csv(out/'mixed_labels.csv', ('source_row','label','anchor'),
              ((sources[i],y,int(i in known)) for i,y,e in mixed))
    checkpoint = train_stage('mixed', mixed)
    model = load(checkpoint)
    usage = dict(stages=history, updates=sum(h['updates'] for h in history), seconds=sum(h['seconds'] for h in history),
                 pseudo_positive=len(anchors)-len(known), pseudo_negative=len(rn), overlap=len(set(anchors)&set(rn)))
    finish(out, rows, parts, scores(model,tokens,valid), scores(model,tokens,parts['test']), checkpoint, usage)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--percent', type=int, nargs='+', choices=RATES, default=RATES)
    parser.add_argument('--seed', type=int, nargs='+', choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Select exactly one GPU with CUDA_VISIBLE_DEVICES')
    with TemporaryDirectory(prefix='pilot-') as folder:
        prepare_source(Path(folder))
        sys.path.insert(0, folder)
        import run as official
        run_budgets(args, 'pilot', run, official)

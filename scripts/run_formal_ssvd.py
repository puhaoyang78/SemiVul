"""LineVul-SSVD on SemiVul splits. The release supplies both train loops, sampler, losses and stoppers."""
import argparse
import fcntl
import os
import json
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from scripts.formal_data import CODEBERT, DATASETS, RATES, ROOT, finish, read_data, timed, tokenize_fixed
from scripts.run_icvul import write_csv, write_json

REPO = Path('baselines/SSVD').resolve()
LINE = REPO/'LineVul_SSVD'


def release(folder):
    # The release imports an optional dependency of BalancedLoss even in CE/NRCE runs.
    pkg = folder/'ssvd'
    pkg.mkdir()
    for module in ('train_teacher', 'train_student'):
        code = (LINE/f'{module}.py').read_text().replace('from balanced_loss import Loss\n', '')
        for indent in (16, 12):
            line = ' '*indent + 'focal_loss = Loss('
            code = code.replace('\n'+line, '\n'+' '*indent+'from balanced_loss import Loss\n'+line)
        (pkg/f'{module}.py').write_text(code)
    for name in ('sampler.py','dataset.py'):
        (pkg/name).symlink_to(LINE/name)
    sys.path[:0] = [str(folder), str(REPO), str(LINE)]
    from ssvd import train_teacher, train_student
    return train_teacher, train_student


class Functions(Dataset):
    def __init__(self, tokens, ids, labels=None):
        self.tokens, self.ids = tokens, list(ids)
        self.labels = [-1]*len(ids) if labels is None else [labels[i] for i in ids]
        self.pseudo = torch.full((len(ids),), -1)
        self.variance = torch.zeros(len(ids), dtype=torch.float64)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        x = self.tokens[self.ids[i]]
        return dict(input_ids=x, attention_mask=x.ne(1).long(), token_type_ids=torch.zeros_like(x),
                    label=self.labels[i], pseudo_label=self.pseudo[i], variance=self.variance[i], index=i)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    logits = torch.cat([model(*(batch[k].cuda() for k in ('input_ids','token_type_ids','attention_mask')))['logits'].cpu()
                        for batch in loader])
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Non-finite validation or test scores')
    y, pred = np.asarray(loader.dataset.labels), logits.argmax(1).numpy()
    return logits.softmax(1)[:,1].numpy(), float(f1_score(y, pred)), float((y==pred).mean())


def fit(module, cfg, loader, valid, path, history, *, pseudo=None, targets=None, counts=None):
    params = cfg['train']
    student = pseudo is not None
    if student:
        model, outer, round_id = targets
        label_iter = module.infinite_iter(loader)
    else:
        counts = sum(torch.bincount(b['label'], minlength=2) for b in loader)
        model = module.BaseModel(str(CODEBERT), num_classes=2, output_hidden_states=True,
                                 emb_dim=params['emb_dim']).cuda()
    begin = perf_counter()
    batches = len(pseudo if student else loader)
    steps = params['epoch_stop_patience'] * batches
    optimizer, scheduler = module.get_optimizer(model, params, steps*3, steps//5)
    stop = module.EarlyStopping(model, patience=params['epoch_stop_patience'], mode=params['stopper_mode'],
                                delta=params['patience_delta'] if student else 0)
    if student:
        stop.max_f1, stop.max_acc = outer.max_f1, outer.max_acc
    meter = module.MetricMeters()
    epoch = saves = 0
    while not stop.early_stop:
        epoch += 1
        meter.reset()
        if student:
            module.train(pseudo, label_iter, model, optimizer, scheduler, meter, cfg['loss'], None, counts)
        else:
            module.train(loader, model, optimizer, scheduler, meter, torch.device('cuda'),
                         dict(cfg['loss'], loss_type='CE'), None, counts)
        loss = float(meter.epoch_get_scores()['total_loss'])
        if not np.isfinite(loss):
            raise FloatingPointError(f'Non-finite training loss at epoch {epoch}')
        if not student and epoch < 5:
            continue
        _, f1, acc = evaluate(model, valid)
        # Only argmax F1 and accuracy are read by the official f1acc stopper.
        save = stop(None, None, f1, acc, None)
        print(dict(epoch=epoch, loss=loss, f1=f1, accuracy=acc, saved=save), flush=True)
        if save:
            torch.save(model.state_dict(), path)
            saves += 1
    timed(history, f'student{round_id}' if student else 'teacher', begin, epochs=epoch,
          updates=epoch if student else epoch*batches, batches=batches*epoch, saves=saves,
          max_f1=stop.max_f1, max_acc=stop.max_acc)
    if student:
        outer(stop.max_mcc, stop.min_loss, stop.max_f1, stop.max_acc, stop.max_recall)
    return saves


def run(teacher, student, dataset, rate, rows, parts, labels, tokens):
    out = ROOT/dataset/'seed42'/f'label{rate}'/'ssvd'
    out.mkdir(parents=True, exist_ok=True)
    if (out/'usage.json').exists():
        return
    cfg = yaml.safe_load((LINE/'config.yaml').read_text())
    params, sample = cfg['train'], cfg['sampling']
    params.update(random_seed=42, transformers_model_name=str(CODEBERT))
    cfg['data'].update(label_rate=rate/100, ckpt_path=str(out), slice=dataset)
    cfg.update(positive_labels=sum(labels.values()), negative_labels=len(labels)-sum(labels.values()),
               teacher_loss='CE', versions={k:version(k) for k in ('torch','transformers','scikit-learn')})
    assert params['stopper_mode']=='f1acc' and cfg['loss']['loss_type']=='NRCE'
    path = out/'config.json'
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError('SSVD protocol mismatch')
    write_json(path, cfg)
    train = Functions(tokens, labels, labels)
    pool = Functions(tokens, [i for i in parts['train'] if i not in labels])
    def evaluation(split):
        ids = parts[split]
        return DataLoader(Functions(tokens, ids, {i:rows[i].label for i in ids}), batch_size=params['eval_batch_size'])
    valid = evaluation('valid')
    history = []
    best = out/'teacher.pth'
    if (out/'teacher.json').exists():
        history.append(json.loads((out/'teacher.json').read_text()))
    else:
        teacher.set_random_seed(42)
        loader = DataLoader(train, batch_size=params['batch_size'], shuffle=True, pin_memory=True)
        if not fit(teacher, cfg, loader, valid, best, history):
            write_json(out/'usage.json', dict(status='no_teacher_checkpoint', stages=history, checkpoint=None,
                                             updates=history[0]['updates'], seconds=history[0]['seconds']))
            return
        write_json(out/'teacher.json', history[-1])
    student.set_random_seed(42)
    loader = DataLoader(train, batch_size=params['label_batch_size'], shuffle=True, pin_memory=True)
    model = student.BaseModel(str(CODEBERT), num_classes=2, output_hidden_states=True, emb_dim=params['emb_dim']).cuda()
    model.device = torch.device('cuda')
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.load_state_dict(torch.load(best, map_location='cpu', weights_only=True))
    sampler = student.AugmentedDataSelector(pool, sample['sampling_rate'], sample['eval_pool_size'],
                  params['eval_batch_size'], sampling_scheme=sample['sampling_scheme'],
                  mc_dropout_iters=sample['mc_dropout_iters'], majority_votes=True)
    outer = student.EarlyStopping(model, patience=params['self_train_patience'], delta=params['patience_delta'],
                                  mode=params['stopper_mode'])
    _, outer.max_f1, outer.max_acc = evaluate(model, valid)
    status = 'round_limit'
    for r in range(1, params['self_train_max_epoch']+1):
        model.load_state_dict(torch.load(best, map_location='cpu', weights_only=True))
        begin = perf_counter()
        ids, pred, info, variance = sampler.select_samples(model)[:4]
        counts = [int((pred==c).sum()) for c in (0,1)] if ids is not None else [0,0]
        timed(history, f'select{r}', begin, updates=0, negative=counts[0], positive=counts[1],
              distinct=len(sampler.finished_ids), missing_class=ids is None)
        write_json(out/'progress.json', history)
        if ids is not None:
            write_csv(out/f'round_{r:02d}_selected.csv', ('source_row','label','IG','variance'),
                      ((rows[pool.ids[i]].source_row,y,g,v[y]) for i,y,g,v in zip(ids,pred,info,variance,strict=True)))
        if len(sampler.finished_ids)/len(pool) > .9:
            status = 'pool_over_90_percent'
            break
        if ids is None:
            continue
        if len(ids)==0:
            status = 'empty_selection'
            break
        if min(counts)==0:
            status = 'failed_nrce_zero_class_count'
            break
        for i,y,v in zip(ids,pred,variance,strict=True):
            pool.pseudo[i], pool.variance[i] = int(y), float(v[y])
        pseudo = DataLoader(pool, batch_size=params['batch_size'], sampler=student.IndicesSampler(ids,shuffle=True))
        path = out/'best_student.pth'
        if fit(student, cfg, loader, valid, path, history, pseudo=pseudo, targets=(model,outer,r), counts=counts):
            best = path
        write_json(out/'progress.json', history)
        if outer.early_stop:
            status = 'self_training_early_stop'
            break
    promoted = best.name=='best_student.pth'
    usage = dict(status=status, promoted=promoted, stages=history, updates=sum(s['updates'] for s in history),
                 seconds=sum(s['seconds'] for s in history), pseudo_positive=sum(s.get('positive',0) for s in history),
                 pseudo_negative=sum(s.get('negative',0) for s in history))
    # No promoted student means only a teacher reference is available. Never report it as a student.
    model.load_state_dict(torch.load(best, map_location='cpu', weights_only=True))
    finish(out, rows, parts, evaluate(model,valid)[0], evaluate(model,evaluation('test'))[0], best, usage)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--percent', type=int, nargs='+', choices=RATES, default=RATES)
    args = parser.parse_args()
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Select exactly one GPU with CUDA_VISIBLE_DEVICES')
    with TemporaryDirectory(prefix='ssvd-') as folder:
        teacher, student = release(Path(folder))
        rows, parts, budgets = read_data(args.dataset)
        tokens = tokenize_fixed(rows, normalize=False)
        for rate in args.percent:
            # One GPU may start the last budget while another is finishing the smaller ones.
            # Serialize each output directory and recheck completion inside the lock.
            out = ROOT/args.dataset/'seed42'/f'label{rate}'/'ssvd'
            out.mkdir(parents=True, exist_ok=True)
            fd = os.open(out, os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                run(teacher, student, args.dataset, rate, rows, parts, budgets[rate], tokens)
            finally:
                os.close(fd)

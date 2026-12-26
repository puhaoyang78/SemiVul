"""Direct checks on synthetic functions. No benchmark data or previous checkpoints."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import AutoTokenizer, RobertaConfig, RobertaForSequenceClassification

from scripts.evaluate_crossvul import evaluate
from scripts.train_crossvul import METHODS, direct_targets, fit
from src.crossvul import configuration, distillation_step, folds, head_inputs, student_batches, student_from_head, targets
from src.data import CODEBERT, DATASETS, RATES, SEEDS, labels_for, split_ids
from src.io_utils import read_csv, read_json
from src.model import encode, initialize, schedule, update


def check_splits():
    for dataset in DATASETS:
        parts = split_ids(dataset)
        all_train = set(parts['train'])
        for seed in SEEDS:
            previous = {}
            for rate in RATES:
                labels = labels_for(dataset, seed, rate)
                assert previous.items() < labels.items() and labels.keys() <= all_train
                previous = labels
                y = np.array([labels[i] for i in sorted(labels)])
                a = folds(y, seed)
                for mask in (y == 0, y == 1, np.ones_like(a)):
                    assert abs(int(a[mask].sum())-int((~a[mask]).sum())) <= 1
                order = student_batches(len(y), seed)
                assert len(order) == 9*((len(y)+31)//32)
                for epoch in np.concatenate(order).reshape(9, -1):
                    np.testing.assert_array_equal(np.sort(epoch), np.arange(len(y)))
    print('27 fixed budgets, nested labels, stratified folds and nine complete passes verified')


def check_targets(model):
    cfg = configuration('reveal', 10, np.array([0,1]*4), 42, model)
    cfg['bf16'] = False
    device = torch.device('cpu')
    teacher = initialize(model, 42, device).eval().requires_grad_(False)
    head = teacher.classifier
    a = folds(np.array([0, 1]*4), 42)
    left, right = torch.randn(8, 16), torch.randn(8, 16)
    for within in (True, False):
        z = head_inputs(left, right, a, within=within)
        for i in range(len(a)):
            assert torch.equal(z[i], (left if a[i] == within else right)[i])
    p, h = targets(head, left, right, cfg, device)
    torch.testing.assert_close(p, sum(head(x[:, None]).softmax(1)[:, 1] for x in (left, right))/2)
    torch.testing.assert_close(h, sum(torch.tanh(head.dense(x)) for x in (left, right))/2)
    student = student_from_head(cfg, head, device)
    original = {k: v.clone() for k, v in student.state_dict().items()}
    optimizer, scheduler = schedule(student.roberta, dict(cfg['student'], warmup_steps=0))
    ids = torch.randint(3, 100, (8, 6))
    kl, mse = distillation_step(student, dict(input_ids=ids, attention_mask=torch.ones_like(ids)), p, h, False)
    update(student.roberta, kl+mse, optimizer, scheduler)
    assert all(not p.requires_grad and p.grad is None for p in student.classifier.parameters())
    assert all(torch.equal(v, original['classifier.'+k]) for k, v in student.classifier.state_dict().items())
    assert any(not torch.equal(v, original['roberta.'+k]) for k, v in student.roberta.state_dict().items())
    assert not student.classifier.training
    print('OOF and within-fold routing, probability and hidden targets, frozen head and encoder updates verified')
    for shared in [head, None]:
        net = student_from_head(cfg, shared, device, train_head=True)
        if shared is not None:
            for init, weight in zip(net.classifier.parameters(), head.parameters(), strict=True):
                torch.testing.assert_close(init, weight, rtol=0, atol=0)
        optimizer, scheduler = schedule(net, dict(cfg['student'], warmup_steps=0))
        before = [p.detach().clone() for p in net.classifier.parameters()]
        kl, mse = distillation_step(net, dict(input_ids=ids, attention_mask=torch.ones_like(ids)), p,
                                    h if shared is not None else None, False)
        assert (mse is None) == (shared is None)
        update(net, kl if mse is None else kl+mse, optimizer, scheduler)
        assert not net.classifier.training and net.roberta.training
        assert all(param.requires_grad and param.grad is not None for param in net.classifier.parameters())
        assert any(not torch.equal(old, param) for old, param in zip(before, net.classifier.parameters(), strict=True))
    # Deliberately distinct original heads make a swapped branch or a shared head observable.
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tokens = ids.tolist()
    expected = torch.empty(len(ids))
    for branch, mask, bias in [('EA',~a,1.), ('EB',a,-1.)]:
        with torch.no_grad():
            teacher.classifier.out_proj.bias[1] = bias
        teacher.save_pretrained(model/branch)
        expected[mask] = encode(teacher, tokenizer, tokens, np.flatnonzero(mask), 128, device, False)
    cls = encode(teacher, tokenizer, tokens, range(len(ids)), 128, device, False, cls=True)
    actual = direct_targets(model, cfg, (cls,cls), a, device)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual[a].max() < actual[~a].min()
    print('Original opposite heads, KL-only training and both trainable dropout-free heads verified')


def smoke(root, model):
    device = torch.device('cuda:0')
    train, valid = root/'train.jsonl', root/'valid.jsonl'
    def make(path, start, n):
        with path.open('w') as f:
            for i in range(start, start+n):
                print(json.dumps(dict(source_row=i, label=i%2, code=f'int value_{i}(void) {{ return {i}; }}')), file=f)
    make(train, 0, 16)
    make(valid, 16, 8)
    out = root/'run'
    for method in METHODS:
        fit(out, 'reveal', 10, 42, model, train, valid, method, device)
        result = read_json(out/method/'training.json')
        if method != 'ensemble':
            assert result['draws'] == 144 and result['steps'] == 9
            assert result['selected'] == max(result['validation'], key=lambda r: r['pr_auc'])
    test = root/'test.jsonl'
    make(test, 24, 8)
    for method in METHODS:
        evaluate(out, method, test, device)
        assert len(read_csv(out/method/'test.csv')) == 8
        assert read_json(out/method/'test.json')['threshold'] == read_json(out/method/'training.json')['selected']['threshold']
    print('All synthetic runs passed. Test file created only after all selections.')


if __name__ == '__main__':
    check_splits()
    with TemporaryDirectory() as temp:
        root = Path(temp)
        model = root/'tiny'
        tokenizer = AutoTokenizer.from_pretrained(CODEBERT, local_files_only=True)
        tokenizer.save_pretrained(model)
        RobertaForSequenceClassification(RobertaConfig(vocab_size=len(tokenizer), hidden_size=16,
                num_attention_heads=2, intermediate_size=32, num_hidden_layers=1)).save_pretrained(model)
        check_targets(model)
        if torch.cuda.is_available():
            smoke(root, model)

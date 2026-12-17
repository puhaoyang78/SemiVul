"""Run the released PILOT training stages on the author's ReVeal split."""

import argparse
import csv
import difflib
import json
import os
import subprocess
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


REPO = Path(__file__).resolve().parents[1]
PILOT = REPO / 'baselines/PILOT'
OUTPUT = REPO / 'results/strict_reproduction/pilot_reveal'
CODEBERT = Path('/home/PublicData/PHY-data/resource/codebert-base')
SEED = 123456
PAPER = {'accuracy': .8699, 'precision': .4083, 'recall': .4734, 'f1': .4382}


def prepare_source(source_dir, *, formal=False):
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
    if formal:
        # The formal runner supplies cached validation inputs and holds test out until selection.
        run = run.replace("eval_dataset = TextDataset(tokenizer, args,args.eval_data_file, epoch=-1)",
                          "eval_dataset = args.validation")
        run = run.replace("        evaluate(args,model,tokenizer,type='test')", "")
        run = run.replace("    for i in range(args.P_num+args.N_num):\n        if i not in indexes_la and i not in indexes_rn:",
                          "    assigned = set(indexes_la) | set(indexes_rn)\n"
                          "    for i in range(args.train_size):\n        if i not in assigned:")
    else:
        run = run.replace('prob_rn = probs_rn[round(0.80*len(probs_rn))]',
                          'prob_rn = probs_rn[min(round(0.80*len(probs_rn)), len(probs_rn)-1)]')
    run = run.replace('    acc = accuracy_score(labels_1d, preds)', '''
    if args.do_test and type == 'test':
        with open(os.path.join(args.labels_file, 'test_predictions.csv'), 'w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['row_index', 'source_id', 'label', 'probability', 'prediction'])
            writer.writerows((i, row.idx, row.label, float(p), int(y))
                             for i, (row, p, y) in enumerate(zip(eval_dataset.examples, logits_1d, preds)))

    acc = accuracy_score(labels_1d, preds)''')
    # Retain the candidates and weights after each author-defined iteration.
    run = run.replace('def iterative(args, model, tokenizer,eval_dataset=None,',
                      'def iterative(args, model, tokenizer, round_no, eval_dataset=None,')
    run = run.replace('= iterative(args, model, tokenizer,\n', '= iterative(args, model, tokenizer, i,\n')
    run = run.replace('    # RP and RN increase simultaneously according to the threshold', '''
    with open(os.path.join(args.labels_file, f'round_{round_no + 1:02d}_predictions.csv'),
              'w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['row_index', 'source_id', 'probability'])
        writer.writerows((i, row.idx, float(p[0]))
                         for i, row, p in zip(indexes_un, eval_dataset.examples, logits))

    # RP and RN increase simultaneously according to the threshold''')
    run = run.replace('            if len(indexes_un) == 0:\n                break',
                      '''            checkpoint = os.path.join(args.output_dir, f'round_{i + 1:02d}.bin')
            torch.save(model.state_dict(), checkpoint)
            if len(indexes_un) == 0:
                break''')
    if formal:
        run = run.replace('for i, row, p in zip(indexes_un, eval_dataset.examples, logits)',
                          'for i, p in zip(indexes_un, logits)').replace('i, row.idx, float(p[0])',
                                                                         'i, args.sources[i], float(p[0])')
    model = files['model.py'].replace('        cls = cls.squeeze()\n', '')
    updated = {'run.py': run, 'model.py': model}
    patch = []
    for name, contents in updated.items():
        (source_dir / name).write_text(contents)
        patch.extend(difflib.unified_diff(files[name].splitlines(keepends=True),
                                          contents.splitlines(keepends=True),
                                          fromfile=f'a/{name}', tofile=f'b/{name}'))
    return ''.join(patch)


def summarize():
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score

    with ZipFile(PILOT / 'dataset/Reveal.zip') as archive:
        test = [(source_id, int(y)) for y, source_id, _ in
                (line.split('<CODESPLIT>', 2) for line in
                 archive.read('test.txt').decode('ISO-8859-1').splitlines())]
    out = OUTPUT / f'seed{SEED}'
    if not (out / '06_test.log').read_bytes().endswith(b'\nStage finished successfully.\n'):
        raise ValueError(f'PILOT seed {SEED} has not completed')
    with (out / 'labels/test_predictions.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if [(r['source_id'], int(r['label'])) for r in rows] != test:
        raise ValueError('PILOT predictions differ from the author test split')
    targets = [label for _, label in test]
    predictions = [int(r['prediction']) for r in rows]
    if predictions != [int(float(r['probability']) >= .5) for r in rows]:
        raise ValueError('PILOT predictions differ from the author cutoff')
    fields = (*PAPER, 'mcc')
    metrics_functions = (accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef)
    with (OUTPUT / 'test_metrics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('run', *fields))
        writer.writerow((SEED, *(fn(targets, predictions) for fn in metrics_functions)))
        writer.writerow(('paper_table_i_mean', *(PAPER.get(k) for k in fields)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--seed', type=int, choices=(SEED,))
    actions.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if args.summarize:
        summarize()
        return
    out = OUTPUT / f'seed{args.seed}'
    labels = out / 'labels'
    labels.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='semivul-pilot-ase-') as work:
        work = Path(work)
        patch = prepare_source(work)
        (out / 'compatibility.patch').write_text(patch)
        splits = {}
        with ZipFile(PILOT / 'dataset/Reveal.zip') as archive:
            for part in ('train', 'valid', 'test'):
                filename = f'{part}.txt'
                archive.extract(filename, work)
                records = (work / filename).read_text(encoding='ISO-8859-1').splitlines()
                splits[part] = Counter(line.split('<CODESPLIT>', 1)[0] for line in records)
        positive, negative = splits['train']['1'], splits['train']['0']
        common = [
            f'--tokenizer_name={CODEBERT}', f'--model_name_or_path={CODEBERT}', '--model_type=roberta',
            f'--train_data_file={work / "train.txt"}', f'--eval_data_file={work / "valid.txt"}',
            f'--test_data_file={work / "test.txt"}', f'--labels_file={labels}', '--epoch=5',
            f'--P_num={positive}', f'--N_num={negative}', '--label_ratio=0.3', '--block_size=512',
            '--train_batch_size=32', '--eval_batch_size=64', '--learning_rate=2e-5', '--max_grad_norm=1.0',
            '--evaluate_during_training', f'--seed={args.seed}',
        ]
        versioned = ('torch', 'transformers', 'tokenizers', 'pytorch-metric-learning', 'numpy', 'scikit-learn')
        config = {'seed': args.seed, 'device': os.getenv('CUDA_VISIBLE_DEVICES'),
                  'reveal_counts': splits, 'known_positives': round(positive * .3),
                  'source_revision': subprocess.check_output(['git', '-C', PILOT, 'rev-parse', 'HEAD'], text=True).strip(),
                  'versions': {name: version(name) for name in versioned},
                  'flags': [flag.replace(str(work), '<extracted_reveal>') for flag in common]}
        (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        stages = (
            ('01_initial', 'do_train_1', 'initial'),
            ('02_distance', 'do_step1', 'initial'),
            ('03_retrain', 'do_train_2', 'progressive'),
            ('04_iterative', 'do_train_iterative', 'progressive'),
            ('05_mixed', 'do_train_3', 'final'),
            ('06_test', 'do_test', 'final/checkpoint-best-acc'),
        )
        env = {**os.environ, 'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_OFFLINE': '1'}
        for name, flag, destination in stages:
            log = out / f'{name}.log'
            if log.is_file() and log.read_bytes().endswith(b'\nStage finished successfully.\n'):
                continue
            with log.open('w') as stream:
                print(name, flush=True)
                subprocess.run([sys.executable, '-u', str(work / 'run.py'), *common,
                                f'--{flag}', f'--output_dir={out / destination}'],
                               cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
                stream.write('\nStage finished successfully.\n')


if __name__ == '__main__':
    main()

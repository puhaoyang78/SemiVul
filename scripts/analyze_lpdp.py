"""Recompute LPDP and matched baseline metrics from the saved predictions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.analyze_pnu import evaluate_saved
from scripts.prepare_lpdp import ROOT
from scripts.run_icvul import read_csv
from scripts.run_mlm_pnu import EPOCHS, ROOT as MLM
from scripts.run_pnu import DATASETS, ROOT as PNU, SEED
from src.evaluation import CLASSIFICATION_METRICS, budgeted_ranking


def read(path):
    return json.loads(path.read_text())


def summarize(dataset):
    suffix = Path(dataset)/f'seed{SEED}'/'label5'
    output = ROOT/suffix
    control = MLM/suffix/'staged/pnu_original_steps'
    refs = read_csv(PNU/suffix.parent/'reference_labels.csv')
    parts = {s: {int(r['source_row']) for r in refs if r['split'] == s} for s in ('train', 'valid', 'test')}
    labels = {int(r['source_row']): int(r['label']) for r in refs if r['split'] != 'train'}
    meta = read(output/'config.json')
    cfg = meta['classification']
    comparison = read(control/'config.json')
    if cfg != comparison['classification'] or comparison['mlm_epochs'] != EPOCHS:
        raise ValueError(f'Unmatched classification or epochs for {dataset}')
    joern = read(output/'joern_usage.json')
    mlm = read(output/'pretrain_usage.json')
    epochs = read(output/'pretrain_epochs.json')
    control_epochs = read(control.parent/'mlm_epochs.json')
    count = len(parts['train'])
    if (joern['train'] != count or not 0 < joern['aligned_with_edges'] <= joern['aligned'] <= joern['parsed'] <= count
            or len(epochs) != EPOCHS or mlm['steps'] != meta['mlm']['steps']
            or any(e['draws'] != count or e['lpdp_draws'] != joern['aligned']
                   or not np.isfinite([e['mlm'], e['direct'], e['reachable']]).all() for e in epochs)):
        raise ValueError(f'Incomplete training exposure or invalid losses in {dataset}')
    if any((e['masked_tokens'], e['eligible_tokens']) != (b['targets'], b['eligible'])
           for e, b in zip(epochs, control_epochs, strict=True)):
        raise ValueError(f'Unmatched MLM masking exposure in {dataset}')
    for name in ('mlm_lpdp', 'pnu'):
        if not (output/name/'model.safetensors').is_file():
            raise FileNotFoundError(output/name)
    usage = read(output/'pnu_usage.json')
    reference = read(control/'pnu_usage.json')
    if any(usage[k] != reference[k] for k in ('updates', 'prior', 'sample_draws', 'unique_samples', 'tokens')):
        raise ValueError(f'Unmatched PNU exposure in {dataset}')
    for arm, folder in [('MLM+PNU', control), ('MLM+LPDP+PNU', output)]:
        predictions = folder/'pnu_predictions.csv'
        metrics = evaluate_saved(folder/'pnu.json', predictions, labels, parts)
        records = read_csv(predictions)
        for split in ('valid', 'test'):
            subset = [r for r in records if r['split'] == split]
            truth = [labels[int(r['source_row'])] for r in subset]
            probabilities = np.array([float(r['probability']) for r in subset])
            ranking = budgeted_ranking(truth, probabilities)
            (_, fp), (_, tp) = metrics[split]['confusion_matrix']
            yield dict(dataset=dataset, arm=arm, split=split, steps=usage['updates'],
                       threshold=metrics['threshold'], tp=tp, fp=fp,
                       recall_fixed_fpr_1pct=ranking['roc_recall_100bp'],
                       hits100=ranking['top_100_recall']*sum(truth),
                       **{k: metrics[split][k] for k in CLASSIFICATION_METRICS})


def report(result, datasets):
    names = dict(reveal='ReVeal', devign='Devign', diversevul='DiverseVul')
    text = ['# LPDP 与短程 PNU', '', '## 测试集',
            '', '| 数据集 | 方法 | MCC | F1 | Precision | Recall | ROC-AUC | PR-AUC |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in result:
        if row['split'] == 'test':
            values = ' | '.join(f'{row[k]:.4f}' for k in CLASSIFICATION_METRICS)
            text.append(f"| {names[row['dataset']]} | {row['arm']} | {values} |")

    text.extend(['', '## 图监督覆盖与开销', '',
                 '| 数据集 | 训练函数 | 有唯一方法记录 | 输入中至少两行可监督 | 对齐后含边 | Joern 分钟 | 预训练分钟 / 峰值 GiB | PNU 秒 / 峰值 GiB |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for name in datasets:
        title = names[name]
        out = ROOT/name/f'seed{SEED}'/'label5'
        j = read(out/'joern_usage.json')
        m = read(out/'pretrain_usage.json')
        p = read(out/'pnu_usage.json')
        memory = read(out/'pnu_memory.json')
        text.append(f"| {title} | {j['train']:,} | {j['parsed']:,} | {j['aligned']:,} | {j['aligned_with_edges']:,} | "
                    f"{j['seconds']/60:.1f} | {m['seconds']/60:.1f} / {m['peak_bytes']/2**30:.2f} | "
                    f"{p['optimization_seconds']:.1f} / {memory['peak_bytes']/2**30:.2f} |")

    text.extend(['', '## 逐轮预训练损失', '',
                 '| 数据集 | Epoch | MLM | 直接依赖 | 可达性 | 掩码目标数 |',
                 '|---|---:|---:|---:|---:|---:|'])
    for name in datasets:
        title = names[name]
        for e in read(ROOT/name/f'seed{SEED}'/'label5'/'pretrain_epochs.json'):
            text.append(f"| {title} | {e['epoch']} | {e['mlm']:.4f} | {e['direct']:.4f} | "
                        f"{e['reachable']:.4f} | {e['masked_tokens']:,} |")
    text.extend(['', '损失为批次均值。显存为 PyTorch 峰值已分配量。验证与测试指标见 [metrics.csv](metrics.csv)。', ''])
    (ROOT/'README.md').write_text('\n'.join(text), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', choices=DATASETS)
    args = parser.parse_args()
    datasets = args.datasets
    result = [r for dataset in datasets for r in summarize(dataset)]
    with (ROOT/'metrics.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=result[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)
    report(result, datasets)

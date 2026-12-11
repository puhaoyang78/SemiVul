import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.diagnose_pnu import ranking_diagnostics
from scripts.run_icvul import read_csv, write_csv, write_json
from scripts.run_pnu import CONFIDENCE, DATASETS, ROOT, ROUNDS, SEED, original_data, score_pool
from scripts.run_pnu_joint import saved_panel
from src.model import tokenize


OUTPUT = Path('results/pnu_complementarity')
RATIOS = (5, 10)
BUDGETS = (128, 256, 512)
ACCURACIES = (.5, .7, .8, .9, .95, .98)
GROUPS = ('all', 'positive', 'negative')


def prediction_series(archive, out, panel, source, config, initial_scores, tokenizer, inputs, device):
    pnu = [initial_scores]
    for step in range(1, ROUNDS + 1):
        for arm in ('pnu_continue', 'pnu_ssl'):
            usage = json.loads((archive / f'{arm}_round{step:02d}_usage.json').read_text())
            if usage['updates'] != config['followup_steps']:
                raise ValueError(f'Unmatched training budget in {archive}, {arm} round {step}')
        path = out / f'pnu_after{step:02d}.csv'
        score_pool(archive / f'pnu_continue_round{step:02d}', path, tokenizer, inputs, panel, source, config, device)
        pnu.append(ordered_scores(path, panel, source))
    return np.stack(pnu)


def ordered_scores(path, panel, source):
    records = read_csv(path)
    if [int(r['source_row']) for r in records] != [source[i] for i in panel]:
        raise ValueError(f'Prediction identities differ from the fixed panel in {path}')
    p = np.asarray([float(r['probability']) for r in records])
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError(f'Invalid probabilities in {path}')
    return p


def fraction(count, total):
    return int(count) / int(total) if total else None


def partitions(truth):
    return dict(zip(GROUPS, (np.ones(len(truth), dtype=bool), truth, ~truth), strict=True))


def pair_agreement(truth, a, b):
    pnu, ssl = a >= .5, b >= .5
    a_correct, b_correct = pnu == truth, ssl == truth
    a_conf, b_conf = np.maximum(a, 1 - a), np.maximum(b, 1 - b)
    outcomes = {'both_correct': a_correct & b_correct, 'both_wrong': ~a_correct & ~b_correct,
                'pnu_only_correct': a_correct & ~b_correct, 'ssl_only_correct': ~a_correct & b_correct}
    report = {}
    for name, mask in partitions(truth).items():
        conflict = mask & (pnu != ssl)
        n = int(conflict.sum())
        confidence = {}
        for who, correct, scores in (('pnu', a_correct, a_conf), ('ssl', b_correct, b_conf)):
            confidence[who] = {key: float(scores[subset].mean()) if subset.any() else None for key, subset in
                               (('all', conflict), ('correct', conflict & correct), ('wrong', conflict & ~correct))}
        report[name] = {'total': int(mask.sum()), 'outcomes': {key: int((v & mask).sum()) for key, v in outcomes.items()},
                        'conflict': n, 'conflict_correct_rate_pnu': fraction((conflict & a_correct).sum(), n),
                        'conflict_correct_rate_ssl': fraction((conflict & b_correct).sum(), n),
                        'confidence': confidence, 'confidence_ties': int((conflict & (a_conf == b_conf)).sum())}
    return report


def correction(truth, pnu, ssl, step, selected):
    """At step s the published SSL round s+1 selects before either branch updates."""
    pred = ssl[step] >= .5
    a_correct, b_correct = (pnu >= .5) == truth, (ssl >= .5) == truth
    cases = {}
    for name, mask in partitions(truth).items():
        wrong = selected & mask & (pred != truth)
        right = selected & mask & (pred == truth)
        cases[name] = {'wrong': int(wrong.sum()), 'correct': int(right.sum()),
                       'pnu_recognizes_wrong': a_correct[:, wrong].sum(axis=1).tolist(),
                       'pnu_rejects_correct': (~a_correct[:, right]).sum(axis=1).tolist(),
                       'ssl_recognizes_wrong': b_correct[:, wrong].sum(axis=1).tolist(),
                       'pnu_ever_recognizes_wrong_later': int(a_correct[step + 1:, wrong].any(axis=0).sum()),
                       'pnu_ever_rejects_correct_later': int((~a_correct[step + 1:, right]).any(axis=0).sum())}
    return cases


def precision_coverage(scores, correct, accuracy):
    """Only complete score groups are attainable with a deterministic threshold."""
    if not len(scores):
        return {'count': 0, 'accuracy': None, 'threshold': None}
    order = np.argsort(-scores, kind='stable')
    ordered = scores[order]
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    acc = correct[order].cumsum()[ends] / (ends + 1)
    feasible = np.flatnonzero(acc >= accuracy - 1e-12)
    if not len(feasible):
        return {'count': 0, 'accuracy': None, 'threshold': None}
    j = feasible[-1]
    return {'count': int(ends[j] + 1), 'accuracy': float(acc[j]), 'threshold': float(ordered[ends[j]])}


def screening(truth, pnu, ssl):
    a, b = pnu >= .5, ssl >= .5
    ac, bc = np.maximum(pnu, 1 - pnu), np.maximum(ssl, 1 - ssl)
    eligible = {'ssl': bc >= CONFIDENCE, 'pnu': ac >= CONFIDENCE, 'agreement': (bc >= CONFIDENCE) & (a == b)}
    masks = {'all': np.ones(len(a), dtype=bool), 'positive': b, 'negative': ~b}
    results = {}
    for group, bm in masks.items():
        am = a if group == 'positive' else ~a if group == 'negative' else bm
        masks_by_rule = {'ssl': eligible['ssl'] & bm, 'agreement': eligible['agreement'] & bm,
                         'pnu': eligible['pnu'] & am}
        shared = min(512, int(masks_by_rule['agreement'].sum()))
        budgets = sorted({*BUDGETS, shared} - {0})
        rules = {}
        for rule, mask in masks_by_rule.items():
            p, conf = (a, ac) if rule == 'pnu' else (b, bc)
            scores, correct, positive = conf[mask], (p == truth)[mask], p[mask]
            possible = [k for k in budgets if k <= len(scores)]
            fixed = {}
            if possible:
                ties = ranking_diagnostics(correct, scores, possible)['rank_precision_ties']
                pos_ties = ranking_diagnostics(positive, scores, possible)['rank_precision_ties']
                fixed = {str(k): {**ties[str(k)], 'expected_positive_count': k * pos_ties[str(k)]['expected_precision']}
                         for k in possible}
            rules[rule] = {'eligible': len(scores), 'correct': int(correct.sum()),
                           'fixed_budget': fixed,
                           'at_accuracy': {str(x): precision_coverage(scores, correct, x) for x in ACCURACIES}}
        baseline = rules['ssl']['fixed_budget'].get('512')
        if baseline is not None:
            target = baseline['expected_precision']
            for rule, mask in masks_by_rule.items():
                p, conf = (a, ac) if rule == 'pnu' else (b, bc)
                rules[rule]['at_ssl_top512_accuracy'] = precision_coverage(conf[mask], (p == truth)[mask], target)
        results[group] = {'matched_budget': shared, 'rules': rules}
    return results


def positive_supply(truth, a, b, selected):
    pnu, ssl = a >= CONFIDENCE, b >= CONFIDENCE
    agreed = ssl & (a >= .5)

    def quality(mask):
        return {'count': int(mask.sum()), 'true_positive': int((mask & truth).sum())}

    return {'true_positives_in_panel': int(truth.sum()), 'pnu_eligible': quality(pnu),
            'ssl_eligible': quality(ssl), 'agreement_eligible': quality(agreed),
            'ssl_rejected_by_agreement': quality(ssl & ~agreed),
            'pnu_only_eligible': quality(pnu & ~ssl),
            'pnu_eligible_ssl_predicts_negative': quality(pnu & (b < .5)),
            'pnu_eligible_missed_by_ssl_selection': quality(pnu & ~(selected & ssl)) if selected is not None else None,
            'ssl_selected_positive': quality(selected & ssl) if selected is not None else None}


def read_archive(archive, panel, source):
    ssl, selected = [], []
    for r in range(1, ROUNDS + 1):
        p, chosen = saved_panel(archive / f'pnu_ssl_round{r:02d}.csv', panel, source)
        ssl.append(p)
        selected.append(np.asarray([i in chosen for i in panel]))
    ssl.append(ordered_scores(archive / 'pnu_ssl_post_final.csv', panel, source))
    return np.stack(ssl), np.stack(selected)


def finish(out, source, panel, truth, pnu, ssl, selected):
    if not np.array_equal(pnu[0], ssl[0]):
        raise ValueError('Step zero must use the shared PNU teacher')
    report = {'panel_size': len(panel), 'states': [], 'correction': []}
    rows = []
    for s in range(ROUNDS + 1):
        a, b = pnu[s], ssl[s]
        chosen = selected[s] if s < ROUNDS else None
        report['states'].append({'updates_completed': s, 'paired': pair_agreement(truth, a, b),
                                 'screening': screening(truth, a, b), 'positive': positive_supply(truth, a, b, chosen)})
        if chosen is not None:
            report['correction'].append({'selection_round': s + 1, 'before_updates': s,
                                         'by_class': correction(truth, pnu, ssl, s, chosen)})
        rows.extend((s, source[i], int(y), float(x), float(z), int(chosen[j]) if chosen is not None else None)
                    for j, (i, y, x, z) in enumerate(zip(panel, truth, a, b, strict=True)))
    write_csv(out / 'paired_predictions.csv', ('updates_completed', 'source_row', 'reference_label',
                                               'pnu_probability', 'ssl_probability', 'ssl_selected_next'), rows)
    write_json(out / 'analysis.json', report)


def run(dataset, device):
    out = OUTPUT / dataset / f'seed{SEED}'
    archives = ROOT / dataset / f'seed{SEED}'
    if all((out / f'label{r}' / 'analysis.json').is_file() for r in RATIOS):
        print(dataset, 'using completed complementarity diagnostics', flush=True)
        return
    # Use the original loaders and split provenance, but tokenize only the fixed candidates.
    rows, splits, labels = original_data(dataset)
    by_source = {row.source_row: i for i, row in enumerate(rows)}
    cfg, panels = {}, {}
    for ratio in RATIOS:
        archive = archives / f'label{ratio}'
        cfg[ratio] = json.loads((archive / 'config.json').read_text())
        ids = [int(r['source_row']) for r in read_csv(archive / 'pnu_ssl_round01.csv')]
        pool = set(splits['train']) - labels[ratio].keys()
        if (cfg[ratio]['seed'] != SEED or cfg[ratio]['rounds'] != ROUNDS or cfg[ratio]['ssl_confidence'] != CONFIDENCE
                or len(ids) != cfg[ratio]['panel_size'] or len(set(ids)) != len(ids)
                or not all(by_source[i] in pool for i in ids)):
            raise ValueError(f'Invalid archived panel in {archive}')
        panels[ratio] = ids
    needed = sorted(set().union(*panels.values()))
    positions = {i: j for j, i in enumerate(needed)}
    if cfg[5]['model'] != cfg[10]['model'] or cfg[5]['max_length'] != cfg[10]['max_length']:
        raise ValueError('The archived protocols require different input encodings')
    print(dataset, 'tokenizing', len(needed), 'candidate functions', flush=True)
    tokenizer, inputs = tokenize([rows[by_source[i]] for i in needed], cfg[5]['model'], cfg[5]['max_length'])
    for ratio in RATIOS:
        archive = archives / f'label{ratio}'
        stage = out / f'label{ratio}'
        stage.mkdir(parents=True, exist_ok=True)
        if (stage / 'analysis.json').is_file():
            continue
        panel = [positions[i] for i in panels[ratio]]
        ssl, selected = read_archive(archive, panel, needed)
        pnu = prediction_series(archive, stage, panel, needed, cfg[ratio], ssl[0], tokenizer, inputs, device)
        # Truth is attached only after collecting both methods' predictions and archived selections.
        truth = np.asarray([rows[by_source[needed[i]]].label == 1 for i in panel])
        finish(stage, needed, panel, truth, pnu, ssl, selected)
        print(dataset, ratio, 'verified aligned checkpoints and recorded diagnostics', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Read-only paired PNU versus SSL diagnostics')
    parser.add_argument('dataset', choices=DATASETS)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    run(args.dataset, torch.device(args.device))

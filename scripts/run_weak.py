import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

import torch
from transformers import AutoModelForSequenceClassification

from scripts.run_factorial import SEEDS
from scripts.run_icvul import CODEBERT, write_csv, write_json
from scripts.run_motivation import score
from src.cleanvul import CLEANVUL, grouped_split, load_pairs, matching_additions, pair_keys, to_functions
from src.model import predict, tokenize, train


def indices(pairs):
    return [2 * i + side for i in pairs for side in (0, 1)]


def run(args):
    pairs, tier_counts = load_pairs(args.data)
    split = grouped_split(pairs)
    keys = {part: {key for i in ids for key in pair_keys(pairs[i])} for part, ids in split.items()}
    overlaps = {f'{a}_{b}': dict(Counter(kind for kind, _ in keys[a] & keys[b])) for a, b in combinations(split, 2)}
    if any(overlaps.values()):
        raise ValueError(f'CleanVul group leakage: {overlaps}')
    write_json(args.output / 'splits_summary.json', {'tiers': tier_counts, 'split_pairs': {
        part: dict(Counter(pairs[i].score for i in ids)) for part, ids in split.items()}, 'overlap': overlaps,
        'score_files': args.release})
    write_csv(args.output / 'splits.csv', ('pair_id', 'score', 'split', 'project', 'commit', 'cves'),
              ((pairs[i].source_id, pairs[i].score, part, pairs[i].project, pairs[i].commit, '|'.join(pairs[i].cves))
               for part, ids in split.items() for i in ids))
    rows = to_functions(pairs)
    scoring_split = {k: indices(i for i in ids if pairs[i].score == 4) for k, ids in split.items()}
    print('CleanVul score 4', {k: len(ids) for k, ids in scoring_split.items()}, flush=True)
    tokenizer, inputs = tokenize(rows, args.model, 512)
    device = torch.device(args.device)
    for seed in args.seed:
        out = args.output / f'seed{seed}'
        out.mkdir(exist_ok=True)
        initial, additions = matching_additions(pairs, split['train'], seed)
        real = {i: rows[i].label for i in indices(initial)}
        extra = {name: indices(ids) for name, ids in additions.items()}
        config = {'seed': seed, 'steps': 150, 'batch_size': 16, 'warmup_steps': 15, 'learning_rate': 2e-5,
                  'weight_decay': .01, 'binary_bce': True,
                  'bf16': device.type == 'cuda' and torch.cuda.is_bf16_supported(),
                  'model': str(args.model), 'max_length': 512, 'initial': len(real),
                  'augmentation': len(extra['score3']), 'input_data': str(args.data)}
        write_json(out / 'config.json', config)
        write_csv(out / 'selected_pairs.csv', ('role', 'pair_id', 'tier', 'project', 'avg_chars'),
                  ((part, pairs[i].source_id, pairs[i].score, pairs[i].project, (len(pairs[i].before)+len(pairs[i].after))/2)
                   for part, ids in {'initial': initial, **additions}.items() for i in ids))
        anchors = additions['score3']
        write_json(out / 'matching.json', {name: {'pairs': len(ids),
                  'same_project_as_score3': sum(pairs[i].project == pairs[j].project for i, j in zip(anchors, ids, strict=True)),
                  'median_model_tokens': median(len(inputs[i]) for i in extra[name]),
                  'distinct_projects': len({pairs[i].project for i in ids})} for name, ids in additions.items()})
        checkpoint = out / 'teacher_checkpoint'
        if not checkpoint.exists():
            model = train(args.model, tokenizer, inputs, real, config, device, f'{seed}/teacher')
            temporary = out / '.teacher_saving'
            model.save_pretrained(temporary)
            temporary.replace(checkpoint)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
        teacher = score(model, tokenizer, inputs, rows, scoring_split, config, device, out, 'teacher')
        threshold = teacher['threshold']
        augmented = {'clean_only': {}, 'more_clean': {i: rows[i].label for i in extra['more_clean']}}
        for name in ('score3', 'score12'):
            ids = extra[name]
            probs = predict(model, tokenizer, inputs, ids, 64, device, config['bf16'])
            weak = {i: rows[i].label for i in ids}
            pseudo = dict(zip(ids, (int(p >= threshold) for p in probs), strict=True))
            augmented[f'{name}_weak'] = weak
            augmented[f'{name}_pseudo'] = pseudo
            write_json(out / f'{name}_relabel.json', {'samples': len(ids), 'pseudo_positive': sum(pseudo.values()),
                      'agrees_with_original_noisy_tag': sum(pseudo[i] == weak[i] for i in ids) / len(ids)})
            write_csv(out / f'{name}_relabel.csv', ('source_row', 'probability', 'weak_tag', 'pseudo_label'),
                      ((rows[i].source_row, p, weak[i], pseudo[i]) for i, p in zip(ids, probs, strict=True)))
        del model
        for name, added in augmented.items():
            if (out / f'{name}.json').exists():
                continue
            model = train(checkpoint, tokenizer, inputs, real | added, config, device, f'{seed}/{name}')
            score(model, tokenizer, inputs, rows, scoring_split, config, device, out, name)
            del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Matched CleanVul strong and weak score-tier controls')
    parser.add_argument('--data', type=Path, default=CLEANVUL)
    parser.add_argument('--model', type=Path, default=CODEBERT)
    parser.add_argument('--seed', nargs='+', type=int, choices=SEEDS, default=[42])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--release', default='local graded CSVs')
    parser.add_argument('--output', type=Path, default=Path('results/weak_runs'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)

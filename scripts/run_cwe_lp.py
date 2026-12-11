import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from math import ceil
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification

from scripts.run_cwe import data as existing_data
from scripts.run_event_training import event_splits
from scripts.run_icvul import CODEBERT, read_csv, write_csv, write_json
from src.cwe_hierarchy import COARSE, CWEHierarchy, HIERARCHY_VIEW
from src.data import ICVUL, load_icvul
from src.events import attached_cves, load_event_data
from src.model import embed, predict, tokenize, train


ROOT = Path('results/cwe_lp')
CATALOG = ROOT / 'catalog' / 'cwec_v5.0.xml.zip'
DATASETS = ('diversevul', 'bigvul', 'icvul')
SEED = 42


def catalog_report(hierarchy):
    out = CATALOG.parent
    write_csv(out / 'nodes.csv', ('cwe', 'name', 'abstraction', 'status'),
              ((cwe, name, hierarchy.level[cwe], hierarchy.status[cwe]) for cwe, name in hierarchy.names.items()))
    write_csv(out / 'parent_child.csv', ('child', 'parent', 'view', 'catalog_direction', 'ordinal'), hierarchy.edges)
    write_csv(out / 'grouping_memberships.csv', ('grouping', 'member', 'view'), hierarchy.memberships)
    write_json(out / 'catalog.json', {'version': hierarchy.version, 'date': hierarchy.date,
                                      'source': 'https://cwe.mitre.org/data/xml/cwec_latest.xml.zip',
                                      'experimental_view': HIERARCHY_VIEW, 'weaknesses_in_xml': len(hierarchy.weaknesses),
                                      'all_view_parent_child_records': len(hierarchy.edges),
                                      'experimental_view_edges': sum(map(len, hierarchy.parents.values())),
                                      'weaknesses_with_multiple_parents': sum(len(p) > 1 for p in hierarchy.parents.values())})


def distribution(rows, ids, hierarchy):
    ids = [i for i in ids if rows[i].label]
    counts = Counter(cwe for i in ids for cwe in rows[i].cwes)
    levels = Counter(level for i in ids for level in {hierarchy.level.get(cwe, 'Unlisted') for cwe in rows[i].cwes})
    return {'positives': len(ids), 'missing_cwe': sum(not rows[i].cwes for i in ids),
            'multi_cwe': sum(len(rows[i].cwes) > 1 for i in ids),
            'missing_project': sum(not rows[i].project for i in ids), 'missing_commit': sum(not rows[i].commit for i in ids),
            'missing_cve': sum(not rows[i].cves for i in ids),
            'single_fine': sum(len(rows[i].cwes) == 1 and hierarchy.is_fine(rows[i].cwes[0]) for i in ids),
            'single_coarse': sum(len(rows[i].cwes) == 1 and hierarchy.level.get(rows[i].cwes[0]) in COARSE for i in ids),
            'cwe_counts': dict(counts.most_common()), 'samples_by_abstraction': dict(levels),
            'type_frequency': {'1-9': sum(n < 10 for n in counts.values()),
                               '10-49': sum(10 <= n < 50 for n in counts.values()),
                               '50-199': sum(50 <= n < 200 for n in counts.values()),
                               '200+': sum(n >= 200 for n in counts.values())}}


def prepare(dataset, hierarchy, device):
    out = ROOT / dataset
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'embeddings.npy').is_file() and (out / 'rows.csv').is_file():
        print(dataset, 'using saved frozen embeddings', flush=True)
        return
    print(dataset, 'reading existing data', flush=True)
    if dataset == 'icvul':
        rows, source_info = load_icvul(ICVUL)
        rows = [replace(row, cves=attached_cves(row.cves)) for row in rows]
        splits, split_info = event_splits(rows, 'icvul_event_groups')
        source_info.update(split_info, source=str(ICVUL))
    else:
        rows, splits, source_info = existing_data(dataset)
    retained = {i: split for split, ids in splits.items() for i in ids if rows[i].label}
    info = {'source': source_info['source'], 'dedup_removed': source_info['removed_normalized_duplicate_rows'],
            'split_overlap': source_info['overlaps'], 'seed': SEED,
            'before_normalized_deduplication': distribution(rows, range(len(rows)), hierarchy),
            'retained': distribution(rows, retained, hierarchy),
            'splits': {part: distribution(rows, ids, hierarchy) for part, ids in splits.items()}}
    if dataset == 'icvul':
        info['ICVul_loader_exact_duplicates_removed'] = source_info['exact_duplicates_removed']
    write_json(out / 'data.json', info)
    observed = info['retained']['cwe_counts']
    by_parent = hierarchy.candidates(cwe for cwe in hierarchy.weaknesses if hierarchy.is_fine(cwe))
    memberships = defaultdict(set)
    for group, member, _ in hierarchy.memberships:
        if hierarchy.is_fine(member):
            memberships[group].add(member)
    write_csv(out / 'coarse_candidates.csv',
              ('recorded_cwe', 'samples', 'abstraction', 'status', 'relation', 'official_fine_count',
               'observed_fine_count', 'observed_fine_types', 'official_fine_types'),
              ((cwe, n, hierarchy.level[cwe], hierarchy.status[cwe], 'membership' if cwe in memberships else
                ('descendant' if hierarchy.level[cwe] in COARSE else 'membership'), len(candidates),
                len(candidates & observed.keys()), '|'.join(sorted(candidates & observed.keys())), '|'.join(sorted(candidates)))
               for cwe, n in observed.items() if hierarchy.level.get(cwe) in COARSE | {'Grouping'}
               for candidates in (by_parent.get(cwe, set()) | memberships.get(cwe, set()),)))

    indices = sorted(i for i in retained if len(rows[i].cwes) == 1 and rows[i].cwes[0] in hierarchy.weaknesses
                     and hierarchy.status[rows[i].cwes[0]] not in ('Deprecated', 'Obsolete'))
    cohort = [rows[i] for i in indices]
    print(dataset, len(retained), 'retained positives;', len(cohort), 'single weakness embeddings', flush=True)
    tokenizer, inputs = tokenize(cohort, CODEBERT, 512)
    encoder = AutoModel.from_pretrained(CODEBERT, local_files_only=True, add_pooling_layer=False).to(device)
    encoder.requires_grad_(False)
    vectors = embed(encoder, tokenizer, inputs, range(len(inputs)), 128, device, False)
    if not np.all(np.isfinite(vectors)) or np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError(f'Invalid frozen encoder representations for {dataset}')
    write_csv(out / 'rows.csv', ('source_row', 'split', 'cwe', 'project', 'commit', 'cves'),
              ((row.source_row, retained[i], row.cwes[0], row.project, row.commit, '|'.join(row.cves))
               for i, row in zip(indices, cohort, strict=True)))
    with (out / '.embeddings.tmp').open('wb') as stream:
        np.save(stream, vectors)
    (out / '.embeddings.tmp').replace(out / 'embeddings.npy')
    print(dataset, 'saved frozen embeddings', vectors.shape, flush=True)


def fine_tune(dataset, device):
    previous = ROOT / dataset
    out = previous / 'fine_tuned'
    out.mkdir(exist_ok=True)
    rows = read_csv(previous / 'rows.csv')
    positions = {int(row['source_row']): i for i, row in enumerate(rows)}
    reference = json.loads((previous / 'propagation.json').read_text())
    classes = reference['fine_classes']
    class_index = {cwe: i for i, cwe in enumerate(classes)}
    supervision = read_csv(previous / 'training_supervision.csv')
    labels = {positions[int(record['source_row'])]: class_index[record['exact_seed_cwe']]
              for record in supervision if record['exact_seed_cwe']}
    if (len(labels) != reference['seed_total'] or len(positions) != len(rows)
            or any(rows[i]['split'] != 'train' or rows[i]['cwe'] != classes[y] for i, y in labels.items())):
        raise ValueError('The stored exact seed annotations do not match the frozen benchmark')
    batch_size = 16
    steps = ceil(10 * len(labels) / batch_size)
    config = {'seed': SEED, 'dataset': dataset, 'classes': classes, 'seed_rows': len(labels), 'max_length': 512,
              'batch_size': batch_size, 'steps': steps, 'warmup_steps': round(.1 * steps), 'learning_rate': 2e-5,
              'weight_decay': .01, 'bf16': device.type == 'cuda' and torch.cuda.is_bf16_supported(),
              'pretrained_model': str(CODEBERT), 'exact_supervision': str(previous / 'training_supervision.csv'),
              'checkpoint_selection': 'fixed final step', 'torch': torch.__version__}
    if (out / 'config.json').is_file() and json.loads((out / 'config.json').read_text()) != config:
        raise ValueError('Fine-tuning configuration differs from the saved run')
    write_json(out / 'config.json', config)
    if (out / 'embeddings.npy').is_file() and (out / 'ce_test.csv').is_file():
        print(dataset, 'using saved fine-tuned embeddings', flush=True)
        return

    print(dataset, 'reading source functions for the fixed cohort', flush=True)
    raw, _ = load_icvul(ICVUL) if dataset == 'icvul' else load_event_data(dataset)
    by_source = {row.source_row: row for row in raw if row.source_row in positions}
    cohort = [by_source[int(row['source_row'])] for row in rows]
    if any(not row.label or row.cwes != (saved['cwe'],) or row.project != saved['project']
           or row.commit != saved['commit'] or '|'.join(attached_cves(row.cves)) != saved['cves']
           for row, saved in zip(cohort, rows, strict=True)):
        raise ValueError('The source data no longer match the frozen cohort')
    del raw, by_source
    tokenizer, inputs = tokenize(cohort, CODEBERT, config['max_length'])
    checkpoint = out / 'checkpoint'
    if checkpoint.is_dir():
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
    else:
        model = train(CODEBERT, tokenizer, inputs, labels, config, device, f'{dataset}/fine_tuned',
                      model_options={'num_labels': len(classes), 'id2label': dict(enumerate(classes)),
                                     'label2id': class_index})
        if not all(param.requires_grad for param in model.roberta.parameters()):
            raise ValueError('Fine-tuning requires all CodeBERT encoder parameters to be trainable')
        temporary = out / '.checkpoint_saving'
        model.save_pretrained(temporary)
        temporary.replace(checkpoint)
    vectors = embed(model.roberta, tokenizer, inputs, range(len(inputs)), 128, device, False)
    if not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) == 0).any():
        raise ValueError('Fine-tuned encoder produced invalid representations')
    test = [i for i, row in enumerate(rows) if row['split'] == 'test' and row['cwe'] in class_index]
    ce = predict(model, tokenizer, inputs, test, 128, device, False, multiclass=True)
    write_csv(out / 'ce_test.csv', ('source_row', *classes),
              ((rows[i]['source_row'], *p) for i, p in zip(test, ce, strict=True)))
    with (out / '.embeddings.tmp').open('wb') as stream:
        np.save(stream, vectors)
    (out / '.embeddings.tmp').replace(out / 'embeddings.npy')
    print(dataset, 'saved fine-tuned embeddings', vectors.shape, flush=True)


def compare(rows, frozen, hierarchy, previous, device):
    from src.cwe_lp import neighbor_analysis, propagation_experiments

    out = previous / 'fine_tuned'
    adapted = np.load(out / 'embeddings.npy')
    if adapted.shape != frozen.shape:
        raise ValueError('Fine-tuned vectors do not match the frozen cohort')
    adapted /= np.linalg.norm(adapted, axis=1, keepdims=True)
    old = json.loads((previous / 'propagation.json').read_text())
    classes = set(old['fine_classes'])
    fine = np.array([i for i, row in enumerate(rows) if row['cwe'] in classes])
    for suffix, ids in (('', np.arange(len(rows))), ('_fine', fine)):
        if all((out / f'{stem}{suffix}.{extension}').is_file()
               for stem, extension in (('neighbors', 'json'), ('frozen_neighbors', 'json'), ('pair_similarities', 'csv'))):
            continue
        saved = json.loads((previous / f'neighbors{suffix}.json').read_text())
        neighbor_analysis([rows[i] for i in ids], adapted[ids], hierarchy, out, device, suffix,
                          frozen_vectors=frozen[ids], frozen_results=saved)
    diagnostics = out / 'frozen_diagnostics'
    diagnostics.mkdir(exist_ok=True)
    for target, vectors, ce_test in ((out, adapted, out / 'ce_test.csv'), (diagnostics, frozen, None)):
        if not all((target / name).is_file() for name in ('propagation.json', 'predictions.csv', 'propagated_train.csv')):
            propagation_experiments(rows, vectors, hierarchy, target, device, reference=previous, ce_test=ce_test)


def main():
    parser = argparse.ArgumentParser(description='CodeBERT CWE neighborhood and label propagation experiments')
    parser.add_argument('dataset', choices=DATASETS + ('catalog',))
    parser.add_argument('--stage', choices=('prepare', 'neighbors', 'propagate', 'finetune', 'compare'), default='prepare')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    hierarchy = CWEHierarchy(CATALOG)
    if args.dataset == 'catalog':
        catalog_report(hierarchy)
        return
    device = torch.device(args.device)
    if args.stage == 'prepare':
        prepare(args.dataset, hierarchy, device)
        return
    if args.stage == 'finetune':
        fine_tune(args.dataset, device)
        return
    out = ROOT / args.dataset
    rows = read_csv(out / 'rows.csv')
    vectors = np.load(out / 'embeddings.npy')
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    if args.stage == 'compare':
        compare(rows, vectors, hierarchy, out, device)
    elif args.stage == 'neighbors':
        from src.cwe_lp import neighbor_analysis, supported_fine_types
        if not ((out / 'neighbors.json').is_file() and (out / 'pair_similarities.csv').is_file()):
            neighbor_analysis(rows, vectors, hierarchy, out, device)
        supported = set(supported_fine_types(rows, hierarchy))
        fine_ids = [i for i, row in enumerate(rows) if row['cwe'] in supported]
        neighbor_analysis([rows[i] for i in fine_ids], vectors[fine_ids], hierarchy, out, device, suffix='_fine')
    else:
        from src.cwe_lp import propagation_experiments
        propagation_experiments(rows, vectors, hierarchy, out, device)


if __name__ == '__main__':
    main()

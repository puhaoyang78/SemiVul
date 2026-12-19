"""Compare prespecified validation ablations for cross-fitted view completion."""

import argparse
from statistics import mean

from scripts.run_crossfit_completion import ARMS, BEFORE, CFKD, DATASETS, ROOT, SEEDS, read
from scripts.run_icvul import write_csv
from src.evaluation import CLASSIFICATION_METRICS


def collect(dataset,seed):
    base = CFKD/dataset/f'seed{seed}'
    out = ROOT/dataset/f'seed{seed}'
    config = read(base/BEFORE/'config.json')
    completed = read(out/'completion.json')
    methods = dict(no_u=base/BEFORE,within_no_u=base/'initial_students/without_cross_fitting',
                   **{a:out/a for a in ARMS})
    for name, folder in methods.items():
        setup = read(folder/'config.json')
        if name in ARMS and setup.pop('completion')!=name:
            raise ValueError(f'Incorrect completion arm in {folder}')
        if setup!=config:
            raise ValueError(f'Student protocol mismatch in {folder}')
        result = read(folder/'final.json')
        rec = result['selected']
        usage = result['usage']
        if (not result['reload_exact'] or max(result['validation'],key=lambda r:r['pr_auc'])!=rec
                or usage['steps']!=config['steps'] or usage['label_ignored_draws']!=32*config['steps']
                or usage['unlabeled_draws']!=0 or len(result['validation'])!=4):
            raise ValueError(f'Unmatched student in {folder}')
        extra = {}
        if name in ARMS:
            arm = 'shuffled' if name=='shuffled' else 'paired'
            meta = read(folder/'teacher.json')
            extra = dict(teacher_pr_auc=meta['validation']['pr_auc'],head_seconds=meta['head_seconds'],
                         peak_mib=meta['peak_mib'],shared_seconds=completed['seconds'],unlabeled=completed['unlabeled'],
                         a_to_b_r2=completed[arm+'_0']['validation_r2'],b_to_a_r2=completed[arm+'_1']['validation_r2'])
        yield dict(dataset=dataset,seed=seed,method=name,step=rec['step'],threshold=rec['threshold'],
                   **{k:rec[k] for k in CLASSIFICATION_METRICS},seconds=usage['seconds'],**extra)


def make_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('datasets',nargs='+',choices=DATASETS)
    parser.add_argument('--seed',type=int,nargs='+',choices=SEEDS,default=[42])
    return parser


def compare(root,rows,method_name):
    index = {(r['dataset'],r['seed'],r['method']):r for r in rows}
    contrasts = []
    for (d,seed,method),ref in index.items():
        if method==method_name:
            continue
        full = index[d,seed,method_name]
        contrasts.append(dict(dataset=d,seed=seed,reference=method,**{k:full[k]-ref[k] for k in CLASSIFICATION_METRICS}))
    for name,items in [('validation',rows),('paired_differences',contrasts)]:
        keys = list(dict.fromkeys(k for r in items for k in r))
        write_csv(root/f'{name}.csv',keys,([r.get(k,'') for k in keys] for r in items),lineterminator='\n')
    return contrasts


def main():
    args = make_parser(__doc__).parse_args()
    rows = [r for d in args.datasets for seed in args.seed for r in collect(d,seed)]
    contrasts = compare(ROOT,rows,'paired')
    report = ROOT/'README.md'
    marker = '<!-- completion results -->'
    intro = report.read_text().split(marker)[0].rstrip()
    lines = [intro,'',marker,'','## 验证结果','',
             '[六项指标及时间](validation.csv) · [完整方法减对照](paired_differences.csv)','',
             '| 数据集 | 种子 | 方法 | A→B R² | B→A R² | 教师 PR-AUC | 学生 PR-AUC | 学生 MCC |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:
        values = [f'{r[k]:.5f}' if k in r else '—' for k in ('a_to_b_r2','b_to_a_r2','teacher_pr_auc','pr_auc','mcc')]
        lines.append(f"| {r['dataset']} | {r['seed']} | {r['method']} | "+' | '.join(values)+' |')
    lines += ['','R² 以 U 均值预测的均方误差作为分母。within 和 paired 共用回归映射，改变共享头的标记输入。两组无 U 的学生复用原始归档。','']
    passed = True
    for method in ('no_u','shuffled','within'):
        diffs = [r['pr_auc'] for r in contrasts if r['reference']==method]
        passed &= mean(diffs)>0
        lines.append(f"- 相对 {method} 的平均验证 PR-AUC 差值为 {mean(diffs):+.5f}，严格提高 {sum(x>0 for x in diffs)}/{len(diffs)}。")
    lines += ['', '通过预定验证条件，仍需独立复核。' if passed else '未通过预定验证条件，不能据此主张该模块有效。']
    report.write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[-5:]))


if __name__=='__main__':
    main()

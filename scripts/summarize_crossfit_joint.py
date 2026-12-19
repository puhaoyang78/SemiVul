"""Audit joint distillation and its single-source validation controls."""

from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import rel_entr

from scripts.run_cfkd import BEFORE, PREVIOUS_KD, ROOT as CFKD
from scripts.run_crossfit_joint import ARMS, BATCH, CONDITIONAL, CONDITIONAL_ARMS, ROOT
from scripts.run_pnu_representation import read
from scripts.summarize_crossfit_completion import make_parser, compare
from src.evaluation import CLASSIFICATION_METRICS


def decomposition(teacher, student):
    q = np.stack([1-teacher, teacher], axis=1)
    p = np.stack([1-student, student], axis=1)
    m, n = q.mean(axis=0), p.mean(axis=0)
    conditional = rel_entr(q/q.sum(axis=0), p/p.sum(axis=0)).sum(axis=0)
    marginal = rel_entr(m, n).sum()
    pointwise = rel_entr(q,p).sum()/len(q)
    np.testing.assert_allclose(pointwise, marginal + m@conditional, atol=1e-12)
    return dict(kl_from_cross=pointwise, negative_kl=conditional[0], positive_kl=conditional[1],
                marginal_kl=marginal, teacher_prior=m[1], student_prior=n[1])


def collect(dataset, seed, conditional=False):
    base = CFKD / dataset / f'seed{seed}'
    shared = ROOT / dataset / f'seed{seed}'
    pointwise = PREVIOUS_KD/dataset/'distill/A5' if seed==42 else shared/'no_l'
    methods = dict(before_ssl=base/BEFORE, cfkd=base/'cfkd')
    if conditional:
        out = CONDITIONAL/dataset/f'seed{seed}'
        methods.update(pointwise=pointwise)
        arms = CONDITIONAL_ARMS
    else:
        out = shared
        methods.update(no_l=pointwise, no_u=base/'initial_students/without_feature_distillation')
        arms = ARMS
    methods.update({a:out/a for a in arms})
    setup = read(out/arms[0]/'config.json')
    prep = read(shared/'preparation.json')
    target_path = PREVIOUS_KD/dataset/'distill/pooled_teacher' if seed==42 else base/'teachers/cross_fitted'
    with np.load(target_path/'targets.npz') as cached:
        teacher = cached['v_p'].astype(float)
    for arm, directory in methods.items():
        cfg = read(directory/'config.json')
        result = read(directory/'final.json')
        usage, record = result['usage'], result['selected']
        fields = ('seed','max_length','steps','warmup_steps','learning_rate','weight_decay','bf16',
                  'eval_batch_size','temperature','micro_batch')
        draws = BATCH*setup['steps']
        uses_l = arm in ('before_ssl','cfkd','no_u') if conditional else arm!='no_l'
        l_count = draws*(2 if arm=='repeat_l' else 1) if uses_l else 0
        expected = dict(setup,arm=arm,repeat_labeled=arm=='repeat_l')
        if conditional:
            expected.update(conditional='prior' if arm=='prior' else 'balanced',
                            labeled_retention=uses_l,unlabeled_distillation=arm!='no_u')
        u_count = 0 if arm in ('repeat_l','no_u','before_ssl') else draws
        if (any(cfg[k]!=setup[k] for k in fields) or seed!=cfg['seed']
                or (arm!='cfkd' and cfg['model']!=setup['model'])
                or (arm in arms and cfg!=expected)
                or not result['reload_exact'] or len(result['validation'])!=4
                or max(result['validation'],key=lambda r:r['pr_auc'])!=record
                or usage['steps']!=setup['steps'] or usage['label_ignored_draws']!=l_count
                or usage['unlabeled_draws']!=u_count or usage['unlabeled_distinct']!=(prep['pool'] if u_count else 0)):
            raise ValueError(f'Protocol mismatch in {directory}')
        probabilities = np.load(Path(result['checkpoint'])/'validation.npy').astype(float)
        if probabilities.shape!=teacher.shape or not np.isclose(probabilities.mean(),record['mean_probability']):
            raise ValueError(f'Incompatible validation probabilities in {directory}')
        yield dict(dataset=dataset, seed=seed, method=arm, step=record['step'], threshold=record['threshold'],
                   **decomposition(teacher,probabilities),
                   **{k:record[k] for k in CLASSIFICATION_METRICS}, seconds=usage['seconds'],
                   peak_mib=usage.get('peak_mib',''), labeled_draws=l_count, unlabeled_draws=u_count,
                   unlabeled_distinct=usage['unlabeled_distinct'], unpadded_tokens=usage['unpadded_tokens'],
                   shared_seconds=prep['seconds'] if arm in arms else '', source=str(directory))


def main():
    parser = make_parser(__doc__)
    parser.add_argument('--conditional',action='store_true')
    args = parser.parse_args()
    root, full = (CONDITIONAL,'balanced') if args.conditional else (ROOT,'joint')
    rows = [r for d in args.datasets for seed in args.seed for r in collect(d,seed,args.conditional)]
    contrasts = compare(root,rows,full)
    report = root/'README.md'
    marker = '<!-- validation results -->'
    intro = report.read_text().split(marker)[0].rstrip()
    lines = [intro,'',marker,'','## 验证结果','',
             '[六项指标和训练用量](validation.csv) · [完整方法减对照](paired_differences.csv)','',
             '| 数据集 | 种子 | 方法 | PR-AUC | MCC | 教师至学生 KL | 标记代码曝光 | 未标记代码曝光 |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['seed']} | {r['method']} | {r['pr_auc']:.5f} | {r['mcc']:.5f} | "
                     f"{r['kl_from_cross']:.6f} | {r['labeled_draws']} | {r['unlabeled_draws']} |")
    lines += ['','CFKD 仅列第二阶段用量，另需 Before SSL。时间包含训练、验证、保存和重载校验。共用准备时间只计一次。','']
    passed = True
    for arm in dict.fromkeys(r['reference'] for r in contrasts):
        diffs = [r['pr_auc'] for r in contrasts if r['reference']==arm]
        if arm not in ('before_ssl','cfkd'):
            passed &= mean(diffs)>0
        lines.append(f"- 相对 {arm} 的平均验证 PR-AUC 差值为 {mean(diffs):+.5f}，严格提高 {sum(x>0 for x in diffs)}/{len(diffs)}。")
    lines += ['', '通过初步验证条件，仍需复核。' if passed else '未通过预定条件，尚不能支持完整方法的假设。']
    report.write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[-9:]))


if __name__=='__main__':
    main()

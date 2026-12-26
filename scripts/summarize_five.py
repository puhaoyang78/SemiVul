"""Publish the 5% matrix only when all 45 new-protocol test records are available."""
from statistics import mean, stdev

import numpy as np

from scripts.summarize import KEYS, ROOT, TITLES
from src.data import DATASETS, SEEDS
from src.evaluation import measures, validation_threshold
from src.io_utils import read_csv, read_json, table

OUT = ROOT/'five_percent'
ARMS = {'VulFold':'crossvul','Supervised':'supervised','Standard SSL':'standard','LP':'lp','PNU':'pnu'}
SCORES = ('pr_auc','mcc','f1','precision','recall','roc_auc','hits_100','recall_fpr_1pct')
COLORS = ('#114C99','#65636F','#00856B','#CA5810','#9941A8')


def summary(rows, dimensions, metrics):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in dimensions),[]).append(r)
    for key,group in groups.items():
        if sorted(r['seed'] for r in group)!=list(SEEDS):
            raise ValueError(f'Incomplete or duplicated seeds for {key}')
        row = dict(zip(dimensions,key),n=len(group))
        for k in metrics:
            x = [float(r[k]) for r in group]
            row[k],row[k+'_sd'] = mean(x),stdev(x)
        yield row


def historical(d,seed,new,row):
    old = ROOT/'crossvul'/d/f'seed{seed}/label5'
    cfg = read_json(old/'config.json')
    if ((cfg['dataset'],cfg['seed'],cfg['percent'])!=(d,seed,5)
            or read_csv(old/'folds.csv')!=read_csv(new/'folds.csv')):
        raise ValueError(f'Different historical membership in {old}')
    historical = read_json(old/'crossvul/training.json')
    selected = historical['selected']
    if selected!=max(historical['validation'],key=lambda v:v['pr_auc']):
        raise ValueError(f'Historical selection failed for {old}')
    for split in ('valid','test'):
        before,after = [read_csv(path/'crossvul'/f'{split}.csv') for path in (old,new)]
        if [(r['source_row'],r['label']) for r in before]!=[(r['source_row'],r['label']) for r in after]:
            raise ValueError(f'Inconsistent {split} membership for {old}')
        y = [int(r['label']) for r in before]
        p = np.asarray([float(r['probability']) for r in before])
        if split=='valid' and validation_threshold(y,p)!=selected['threshold']:
            raise ValueError(f'Wrong historical threshold for {old}')
        previous = measures(y,p,selected['threshold'])
        record = selected if split=='valid' else read_json(old/'crossvul/test.json')
        if any(abs(previous[k]-record[k])>1e-12 for k in KEYS):
            raise ValueError(f'Cannot reproduce {split} values for {old}')
    paired = dict(dataset=d,seed=seed,previous_steps=2*cfg['encoder']['steps']+cfg['head']['steps']+
                  cfg['student']['steps'],current_steps=row['updates'])
    for k in SCORES:
        paired['old_'+k] = previous[k]
        paired['new_'+k] = float(row[k])
        paired['delta_'+k] = float(row[k])-previous[k]
    return paired


def collect():
    records = [r for r in read_csv(ROOT/'per_seed.csv') if r['percent']=='5'
               and r['method'] in ('CrossVul','Supervised','Standard SSL','LP','PNU')]
    index = {(r['dataset'],int(r['seed']),r['method']):r for r in records}
    if len(index)!=45 or len(records)!=45:
        raise ValueError('Expected exactly 45 distinct 5% tests')
    tests,curves,changes = [],[],[]
    for d in DATASETS:
        for name,arm in ARMS.items():
            for seed in SEEDS:
                r = index[d,seed,'CrossVul' if arm=='crossvul' else name]
                cell = dict(dataset=d,seed=seed,method=name)
                part = f'{d}/seed{seed}/label5'
                if arm=='crossvul':
                    root = ROOT/'vulfold'/part
                    cfg = read_json(root/'config.json')
                    training = read_json(root/arm/'training.json')
                    history = training['validation']
                    seconds = training['total_seconds']
                    if any(cfg[stage]['epochs']!=3 for stage in ('EA','EB','head')):
                        raise ValueError(f'Unexpected epoch configuration for {cell}')
                    changes.append(historical(d,seed,root,r))
                else:
                    root = ROOT/'formal'/part/'epochs'/arm
                    training = read_json(root/'usage.json')
                    history = read_json(root/'validation.json')
                    seconds = training['seconds']
                    if arm in ('supervised','standard','lp') and history[0]!=read_json(root.parent/'teacher/round0.json'):
                        raise ValueError(f'Teacher mismatch in {cell}')
                best = max(history,key=lambda v:v['pr_auc'])
                if (len(history)!=4 or best!=training['selected'] or int(r['selected_step'])!=best['step']
                        or float(r['threshold'])!=best['threshold'] or float(r['training_seconds'])!=seconds
                        or r['status']!='complete' or seconds<=0):
                    raise ValueError(f'Inconsistent selection or time for {cell}')
                tests.append(dict(r,method=name,seed=seed,selected_candidate=history.index(best)+1))
                for i,v in enumerate(history,1):
                    curves.append(dict(**cell,candidate=i,step=v['step'],epoch=v.get('epoch'),
                                       round=v.get('round'),selected=v==best,threshold=v['threshold'],
                                       pseudo_positive=v.get('pseudo_positive'),pseudo_negative=v.get('pseudo_negative'),
                                       pool_size=v.get('pool_size'),nodes=v.get('nodes'),
                                       **{k:v[k] for k in SCORES}))
    return tests,curves,changes


def plot(rows):
    data = {(r['dataset'],r['method'],r['candidate']):r['pr_auc'] for r in rows}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 384" width="1140" height="384">',
           '<title>Validation PR-AUC on the four protocol checkpoints with 5% labels</title>',
           '<rect width="1140" height="384" fill="white"/>',
           '<g font-family="sans-serif" font-size="14" fill="#20324a">',
           '<text x="26" y="30" font-size="20" font-weight="bold">Validation PR-AUC · 5% labels · three-seed means</text>']
    for i,(name,color) in enumerate(zip(ARMS,COLORS,strict=True)):
        x = 48+i*212
        svg.extend([f'<path d="M{x} 58h32" stroke="{color}" stroke-width="3"/>',
                    f'<text x="{x+42}" y="63">{name}</text>'])
    for col,d in enumerate(DATASETS):
        left = 70+col*375
        values = [v for (dataset,_,_),v in data.items() if dataset==d]
        low,high = min(values),max(values)
        pad = max(.002,(high-low)*.12)
        low,high = low-pad,high+pad
        svg.append(f'<text x="{left+135}" y="100" text-anchor="middle" font-weight="bold">{TITLES[d]}</text>')
        for j in range(5):
            y = 120+j*48
            value = high-j*(high-low)/4
            svg.extend([f'<path d="M{left} {y}h270" stroke="#dbe3eb"/>',
                        f'<text x="{left-9}" y="{y+5}" text-anchor="end">{value:.3f}</text>'])
        for j in range(4):
            svg.append(f'<text x="{left+j*90}" y="335" text-anchor="middle">{j+1}</text>')
        for name,color in zip(ARMS,COLORS,strict=True):
            points = [(left+90*j,120+192*(high-data[d,name,j+1])/(high-low)) for j in range(4)]
            coords = ' '.join(f'{x},{y:.2f}' for x,y in points)
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            for x,y in points:
                svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="3.5" fill="{color}"/>')
    svg.extend(['<text x="570" y="368" text-anchor="middle">Checkpoint index within each method</text>','</g></svg>'])
    (OUT/'validation.svg').write_text('\n'.join(svg)+'\n')


def render(tests,comparison):
    def cell(row,k):
        return f"{row[k]:.5f} ± {row[k+'_sd']:.5f}"
    lines = ['# 5% 标注实验','',
             '三个数据集各五种方法，每种方法独立运行种子 42、1234、123456。表中为三种子均值 ± 样本标准差。所有测试指标均在验证选模与阈值确定后计算。','',
             '[45 组逐种子结果和成本](per_seed.csv) · [三种子汇总](aggregate.csv) · [VulFold 减同预算对照](paired.csv)','',
             '| 数据集 | 方法 | PR-AUC | MCC | F1 | Precision | Recall | ROC-AUC | Hit@100 | Recall@1% FPR | 训练秒数 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in tests:
        line = ' | '.join(cell(row,k) for k in SCORES)
        lines.append(f"| {TITLES[row['dataset']]} | {row['method']} | {line} | {row['training_seconds']:.1f} ± {row['training_seconds_sd']:.1f} |")
    lines.extend(['','实际训练时间包括各方法所需的初始教师、特征提取、伪标签、图传播、蒸馏和验证保存等适用阶段。共用教师只训练一次，在每个方法的独立成本内各计一次。推理另计。','',
                  '## 验证集学习曲线','',
                  '横轴是候选检查点编号。VulFold 对应学生训练的 25%、50%、75%、100%，PNU 对应四个 epoch 末。其余三种方法对应初始教师和三轮续训末。横轴各点的实际更新步数因方法而异，三个面板的纵轴范围也不同。','',
                  '![三种子验证 PR-AUC 曲线](validation.svg)','',
                  '[180 个验证点、选中位置及 SSL 和 LP 分轮正负例数](validation.csv) · [按候选点汇总](validation_mean.csv)','',
                  '## 同一标记集下的 VulFold 新旧协议','',
                  '逐一核对旧模型与新模型的折成员、验证和测试编号及标签，并从旧预测重算分数。差值按种子先做新减旧。旧结果只出现在本节及对应比较文件中。','',
                  '| 数据集 | 旧 PR-AUC | 新 PR-AUC | Δ PR-AUC | Δ MCC | Δ F1 |',
                  '|---|---:|---:|---:|---:|---:|'])
    for row in comparison:
        line = ' | '.join(cell(row,k) for k in ('old_pr_auc','new_pr_auc','delta_pr_auc','delta_mcc','delta_f1'))
        lines.append(f"| {TITLES[row['dataset']]} | {line} |")
    lines.extend(['','[九组新旧配对](protocol_pairs.csv) · [各项指标的配对均值与标准差](protocol_summary.csv)'])
    report = OUT/'README.md'
    marker = '## 结果解读'
    if report.exists() and marker in report.read_text():
        lines.extend(['',marker+report.read_text().split(marker,1)[1].rstrip()])
    report.write_text('\n'.join(lines)+'\n')


def main():
    tests,curves,changes = collect()
    aggregate = list(summary(tests,('dataset','method'),(*SCORES,'training_seconds','inference_seconds','updates')))
    means = list(summary(curves,('dataset','method','candidate'),('step',*SCORES)))
    comparison = list(summary(changes,('dataset',),[prefix+k for prefix in ('old_','new_','delta_') for k in SCORES]))
    pairs = [r for r in read_csv(ROOT/'paired.csv')
             if r['percent']=='5' and r['control'] in ARMS]
    if len(pairs)!=36 or len(curves)!=180 or len(changes)!=9:
        raise ValueError('Incomplete 5% comparisons')
    OUT.mkdir(parents=True,exist_ok=True)
    for name,rows in [('per_seed',tests),('aggregate',aggregate),('validation',curves),('validation_mean',means),
                      ('protocol_pairs',changes),('protocol_summary',comparison),('paired',pairs)]:
        table(OUT/f'{name}.csv',rows)
    plot(means)
    render(aggregate,comparison)
    print('Verified 45 tests, 180 validation points and 9 historical pairs')


if __name__=='__main__':
    main()

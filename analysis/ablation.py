"""
Tables and figures for the FedDiffKD ablations (run_ablation.py). CPU only.

    python analysis/ablation.py
    python analysis/ablation.py --dataset cifar10 --partition dir0.6

For every ablation with finished runs, writes to analysis_out/:
  ablation_<name>.csv / .tex   one row per variant: best and final accuracy, macro-F1, worst-10% client accuracy,
                               rounds to target, synthetic-data time, wall time (mean ± std over seeds) and a
                               paired t-test of final accuracy against the main configuration
  figures/ablation_<name>      test-accuracy curves (left) and final accuracy per variant with every seed (right)
Warns when runs in one ablation differ in a setting the ablation does not vary (like-for-like check).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from common import DATASETS, PARTITIONS, TARGETS  # noqa: E402
from plots import INK2, plt, save  # noqa: E402
from fedbase.ablations import ABLATIONS, slug  # noqa: E402

PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#4a3aa7', '#008300']
# Labels as printed in the paper. The keys are the labels in fedbase/ablations.py, which also name the result
# folders (slug), so they stay unchanged there and are only renamed for display.
DISPLAY = {
    'No FID (E2)': 'No FID weighting',
    'Class sampling (E3 code)': 'FID: class sampling',
    'KD loss (Eq. 15)': 'FID: loss weight',
    'Sampling + loss': 'FID: sampling + loss',
    'lo 25, span 50 (paper)': 'lo 25, span 50 (default)',
    'Relative (min FID / FID)': 'Relative (min FID / FID)',
    '100 steps (main)': '100 steps',
    'Bank, 50k images (main)': 'Bank, 50k images',
    'CIFAR-10 DDPM (main)': 'CIFAR-10 DDPM',
    'STL-10 DDPM, no CIFAR-10 data': 'STL-10 DDPM (no CIFAR-10 data)',
}
TITLES = {
    'fid_mode': 'Where the FID weights enter',
    'fid_weighting': 'Strength of the FID weighting',
    'ddim_steps': 'DDIM steps of the synthetic bank (with FID class sampling)',
    'syn_source': 'Synthetic bank vs. fresh samples every round',
    'ddpm_source': 'Generator trained on client-domain vs. disjoint data',
}


def disp(label):
    return DISPLAY.get(label, label)
CHECK = ['rounds', 'num_clients', 'clients_per_round', 'local_epochs', 'batch_size', 'lr', 'lr_decay',
         'kd_iterations', 'kd_inner_steps', 'kd_batch_size', 'kd_lr', 'kd_temperature', 'ddim_steps', 'syn_pool',
         'fid_mode', 'fid_weighting', 'fid_lo', 'fid_span', 'fid_floor', 'ddpm_ckpt']
FID_KEYS = {'fid_mode', 'fid_weighting', 'fid_lo', 'fid_span', 'fid_floor'}


def load(path):
    runs = []
    for f in sorted(Path(path).glob('s*/summary.json')):
        runs.append(dict(seed=int(f.parent.name[1:]), summary=json.loads(f.read_text()),
                         hist=pd.read_csv(f.parent / 'history.csv'),
                         cfg=json.loads((f.parent / 'config.json').read_text())))
    return runs


def norm(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return round(float(v), 9)
    if isinstance(v, str) and ('/' in v or '\\' in v):
        return Path(v).as_posix()
    return v


def varied(args):
    return {x[2:].replace('-', '_') for x in args if x.startswith('--')}


def like_for_like(name, variants, ref):
    issues = set()
    rv = ref['args']
    rc = ref['runs'][0]['cfg']
    for v in variants:
        skip = varied(v['args']) | varied(rv)
        if 'nofid' in v['method'] or 'nofid' in ref['method']:
            skip |= FID_KEYS
        for r in v['runs']:
            for k in CHECK:
                if k not in skip and norm(r['cfg'].get(k)) != norm(rc.get(k)):
                    issues.add(f'{v["label"]} s{r["seed"]}: {k}={r["cfg"].get(k)} vs {rc.get(k)} in "{ref["label"]}"')
    for i in sorted(issues):
        print(f'  [warning] {name}: {i}')


def rounds_to(h, t):
    hit = h.loc[h.accuracy >= t, 'round']
    return float(hit.iloc[0]) if len(hit) else np.nan


def ms(x, scale=100, k=2):
    x = np.asarray(x, float) * scale
    if np.all(np.isnan(x)):
        return '–'
    sd = np.nanstd(x, ddof=1) if np.sum(~np.isnan(x)) > 1 else 0.0  # sample std, as in aggregate.py
    return f'{np.nanmean(x):.{k}f} ± {sd:.{k}f}'


def table(name, variants, ref, target, out, caption):
    rows = []
    ref_acc = {r['seed']: r['summary']['final_acc'] for r in ref['runs']}
    for v in variants:
        S = [r['summary'] for r in v['runs']]
        acc = {r['seed']: r['summary']['final_acc'] for r in v['runs']}
        common = sorted(set(acc) & set(ref_acc))
        if v is ref:
            p = 'ref.'
        elif len(common) >= 2:
            p = f'{stats.ttest_rel([acc[s] for s in common], [ref_acc[s] for s in common]).pvalue:.3f}'
        else:
            p = '–'
        syn = [s.get('gen_time_h', np.nan) + s.get('syn_pool_build_h', 0.0) for s in S]
        rows.append({
            'Variant': disp(v['label']), 'Seeds': len(S),
            'Best acc. (%)': ms([s['best_acc'] for s in S]), 'Final acc. (%)': ms([s['final_acc'] for s in S]),
            'Macro-F1 (%)': ms([s['final_f1'] for s in S]),
            'Worst-10% client (%)': ms([s['final_client_acc_p10'] for s in S]),
            f'Rounds to {target:.0%}': ms([rounds_to(r['hist'], target) for r in v['runs']], 1, 0),
            'Synthetic data (h)': ms(syn, 1), 'Wall time (h)': ms([s['wall_time_h'] for s in S], 1),
            'p vs. main': p, '_final': np.mean([s['final_acc'] for s in S]),
        })
    t = pd.DataFrame(rows)
    best = t['_final'].idxmax()
    t = t.drop(columns='_final')
    t.to_csv(out / f'ablation_{name}.csv', index=False)
    lines = [r'\begin{table}[t]', r'\centering', r'\caption{' + caption + '}', r'\label{tab:ablation_' + name + '}',
             r'\resizebox{\columnwidth}{!}{%', r'\begin{tabular}{l' + 'c' * (len(t.columns) - 1) + '}', r'\toprule',
             ' & '.join(c.replace('%', r'\%') for c in t.columns) + r' \\ \midrule']
    for i, row in t.iterrows():
        cells = [str(c).replace('±', r'$\pm$').replace('%', r'\%') for c in row.values]
        if i == best:
            cells[3] = r'\textbf{' + cells[3] + '}'
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    (out / f'ablation_{name}.tex').write_text('\n'.join(lines), encoding='utf-8')


def figure(name, variants, ref, out, title):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 3.0), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.75))
    for i, v in enumerate(variants):
        col = PALETTE[i % len(PALETTE)]
        hs = [r['hist'] for r in v['runs']]
        n = min(len(h) for h in hs)
        rnd = hs[0]['round'].values[:n]
        acc = np.stack([h['accuracy'].values[:n] for h in hs]) * 100
        sd = acc.std(0, ddof=1) if len(acc) > 1 else np.zeros(n)
        a1.plot(rnd, acc.mean(0), color=col, lw=1.3, label=disp(v['label']) + (' *' if v is ref else ''))
        a1.fill_between(rnd, acc.mean(0) - sd, acc.mean(0) + sd, color=col, alpha=0.12, lw=0)
        fin = np.array([r['summary']['final_acc'] for r in v['runs']]) * 100
        y = len(variants) - 1 - i
        a2.errorbar(fin.mean(), y, xerr=fin.std(ddof=1) if len(fin) > 1 else 0, color=col, marker='o', ms=6,
                    capsize=3, lw=1.4)
        a2.scatter(fin, np.full(len(fin), y) + 0.18, s=10, color=col, alpha=0.6, edgecolor='none')
    a1.set_xlabel('Communication round')
    a1.set_ylabel('Test accuracy (%)')
    a1.legend(fontsize=7, loc='lower right')
    a2.set_yticks(range(len(variants)), [disp(v['label']) + (' *' if v is ref else '') for v in variants][::-1],
                  fontsize=7)
    a2.set_xlabel('Final accuracy (%), mean ± std; dots = seeds')
    a2.grid(axis='y', visible=False)
    fig.suptitle(title + '   (* = reference for the t-tests)', y=1.03, fontsize=10, color=INK2)
    save(fig, out, f'ablation_{name}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cifar10')
    ap.add_argument('--partition', default='dir0.6')
    ap.add_argument('--main-results', default='results')
    ap.add_argument('--ablation-root', default='results_ablation')
    ap.add_argument('--out', default='analysis_out')
    a = ap.parse_args()
    out, figs = Path(a.out), Path(a.out) / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    target = TARGETS[a.dataset][-1]
    setting = f'{DATASETS[a.dataset]}, {PARTITIONS.get(a.partition, a.partition)}'

    made = 0
    for name, abl in ABLATIONS.items():
        variants = []
        for label, method, vargs in abl['variants']:
            base = Path(a.main_results) if not vargs else Path(a.ablation_root) / name / slug(label)
            runs = load(base / a.dataset / a.partition / method)
            variants.append(dict(label=label, method=method, args=vargs, main=not vargs, runs=runs))
        own = {r['seed'] for v in variants if not v['main'] for r in v['runs']}
        if not own:
            print(f'{name}: no ablation runs yet (python run_ablation.py {name})')
            continue
        for v in variants:  # compare like with like: main runs only for the seeds the ablation used
            if v['main']:
                v['runs'] = [r for r in v['runs'] if r['seed'] in own]
        variants = [v for v in variants if v['runs']]
        ref = next((v for v in variants if v['main'] and v['method'] == 'feddiffkd'), None) or \
            next((v for v in variants if v['main']), variants[0])
        like_for_like(name, variants, ref)
        caption = (f'Ablation: {abl["title"].lower()} ({setting}; mean $\\pm$ std over seeds; '
                   f'p: paired t-test of final accuracy against the main configuration).')
        table(name, variants, ref, target, out, caption)
        figure(name, variants, ref, figs, f'{TITLES.get(name, abl["title"])}, {setting}')
        made += 1
        print(f'{name}: {len(variants)} variants -> {out}/ablation_{name}.tex, figures/ablation_{name}')
    if not made:
        print('Nothing to report yet.')


if __name__ == '__main__':
    main()

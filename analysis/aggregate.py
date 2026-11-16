"""
Turn results/ into paper tables (CSV + LaTeX) and statistical tests.

    python analysis/aggregate.py                       # all tables into analysis_out/
    python analysis/aggregate.py --reference feddiffkd # tests vs. FedDiffKD once its runs exist

Outputs
    runs.csv                 every finished run, one row each
    table_{best,final}_acc   method x (dataset, partition), mean ± std over seeds, best in bold
    table_f1, table_fairness worst-10% client accuracy (fairness), macro-F1
    table_rounds_to_target   communication rounds to reach the TARGETS accuracies
    table_cost               wall-clock hours, communication GB, peak GPU memory
    significance.csv         paired t-test + Wilcoxon of every method vs --reference
    ranks.csv / friedman.txt average rank per method + Friedman test + Nemenyi CD
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from common import DATASETS, METHODS, PARTITIONS, TARGETS, load_runs, ordered, rounds_to_target  # noqa: E402


def fmt(m, s, scale=100, digits=2):
    return f'{m * scale:.{digits}f} ± {s * scale:.{digits}f}'


def pivot_table(df, metric, scale=100, higher_better=True, digits=2):
    """Rows = methods, columns = (dataset, partition); cells 'mean ± std'; also returns means for bolding."""
    g = df.groupby(['method', 'dataset', 'partition'])[metric].agg(['mean', 'std', 'count']).reset_index()
    g['std'] = g['std'].fillna(0.0)
    methods = ordered(g.method, METHODS)
    cols = [(d, p) for d in ordered(g.dataset, DATASETS) for p in ordered(g.partition, PARTITIONS)]
    cells, means = {}, {}
    for _, r in g.iterrows():
        cells[(r.method, r.dataset, r.partition)] = fmt(r['mean'], r['std'], scale, digits)
        means[(r.method, r.dataset, r.partition)] = r['mean']
    best = {}
    for d, p in cols:
        vals = {m: means[(m, d, p)] for m in methods if (m, d, p) in means}
        if vals:
            best[(d, p)] = (max if higher_better else min)(vals, key=vals.get)
    table = pd.DataFrame(
        [[cells.get((m, d, p), '–') for d, p in cols] for m in methods],
        index=[METHODS[m][0] for m in methods],
        columns=pd.MultiIndex.from_tuples([(DATASETS[d], PARTITIONS[p]) for d, p in cols]))
    return table, methods, cols, best


def to_latex(table, methods, cols, best, caption, label):
    ds = list(dict.fromkeys(c[0] for c in table.columns))
    lines = [r'\begin{table*}[t]', r'\centering', r'\caption{' + caption + '}', r'\label{' + label + '}',
             r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{l' + 'c' * len(cols) + '}', r'\toprule']
    head = ['Method'] + [r'\multicolumn{' + str(sum(c[0] == d for c in table.columns)) + '}{c}{' + d + '}' for d in ds]
    lines.append(' & '.join(head) + r' \\')
    lines.append(' & ' + ' & '.join(c[1] for c in table.columns) + r' \\ \midrule')
    for m, (name, row) in zip(methods, table.iterrows()):
        cells = []
        for (d, p), v in zip(cols, row.values):
            v = v.replace('±', r'$\pm$')
            cells.append(r'\textbf{' + v + '}' if best.get((d, p)) == m else v)
        lines.append(name + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
    return '\n'.join(lines)


def save(table, methods, cols, best, out, name, caption):
    table.to_csv(out / f'{name}.csv')
    (out / f'{name}.tex').write_text(to_latex(table, methods, cols, best, caption, f'tab:{name}'), encoding='utf-8')


def significance(df, reference, metric='final_acc'):
    rows = []
    for (d, p), g in df.groupby(['dataset', 'partition']):
        ref = g[g.method == reference].set_index('seed')[metric]
        if ref.empty:
            continue
        for m in ordered(g.method, METHODS):
            if m == reference:
                continue
            other = g[g.method == m].set_index('seed')[metric]
            seeds = ref.index.intersection(other.index)
            if len(seeds) < 2:
                continue
            a, b = ref[seeds].values, other[seeds].values
            t_p = stats.ttest_rel(a, b).pvalue
            try:
                w_p = stats.wilcoxon(a, b).pvalue
            except ValueError:
                w_p = np.nan
            rows.append({'dataset': d, 'partition': p, 'reference': reference, 'method': m, 'n_seeds': len(seeds),
                         'diff_pp': 100 * (a - b).mean(), 't_test_p': t_p, 'wilcoxon_p': w_p})
    return pd.DataFrame(rows)


def friedman(df, metric='final_acc'):
    """Demšar (2006): rank methods within every (dataset, partition), Friedman test, Nemenyi CD."""
    # keep the methods that were run in every setting (a method run in one setting only, e.g. a single
    # exploratory run, would otherwise remove all other settings from the test)
    m = df.groupby(['dataset', 'partition', 'method'])[metric].mean().unstack('method').dropna(axis=1)
    m = m[ordered(m.columns, METHODS)]
    ranks = m.rank(axis=1, ascending=False)
    avg = ranks.mean().sort_values()
    k, n = m.shape[1], m.shape[0]
    report = [f'{n} settings x {k} methods (metric: {metric})']
    if k >= 3 and n >= 2:
        chi, p = stats.friedmanchisquare(*[m[c].values for c in m.columns])
        q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}[k]
        cd = q * np.sqrt(k * (k + 1) / (6 * n))
        report += [f'Friedman chi2 = {chi:.3f}, p = {p:.2e}', f'Nemenyi critical difference (alpha=0.05) = {cd:.3f}']
    return avg, '\n'.join(report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default='analysis_out')
    ap.add_argument('--reference', default='fedavg', help='method every other method is tested against')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    df, hist = load_runs(a.results)
    for (d, p, m, s), h in hist.items():
        for t in TARGETS.get(d, []):
            df.loc[(df.dataset == d) & (df.partition == p) & (df.method == m) & (df.seed == s),
                   f'rounds_to_{int(t * 100)}'] = rounds_to_target(h, t)
    df.drop(columns=['_dir']).to_csv(out / 'runs.csv', index=False)
    print(f'{len(df)} runs loaded')

    specs = [
        ('best_acc', 'table_best_acc', 'Peak test accuracy (\\%), mean $\\pm$ std over 3 seeds.', 100, True),
        ('final_acc', 'table_final_acc', 'Final test accuracy (\\%, mean of the last 50 rounds), mean $\\pm$ std over 3 seeds.', 100, True),
        ('final_f1', 'table_f1', 'Final macro-F1 (\\%), mean $\\pm$ std over 3 seeds.', 100, True),
        ('final_client_acc_p10', 'table_fairness', 'Worst-10\\% client accuracy (\\%), mean $\\pm$ std over 3 seeds.', 100, True),
    ]
    for metric, name, cap, scale, hb in specs:
        save(*pivot_table(df, metric, scale, hb), out, name, cap)

    # rounds to target: one table per target index (lower is better); NaN = never reached
    rt_rows = []
    for (d, p, m), g in df.groupby(['dataset', 'partition', 'method']):
        for t in TARGETS.get(d, []):
            v = g[f'rounds_to_{int(t * 100)}']
            reached = v.notna().sum()
            cell = '–' if reached == 0 else f'{v.mean():.0f} ± {v.std(ddof=0):.0f}' + ('' if reached == len(v) else f' ({reached}/{len(v)})')
            rt_rows.append({'dataset': DATASETS[d], 'partition': PARTITIONS[p], 'method': METHODS[m][0],
                            'target': f'{t:.0%}', 'rounds': cell})
    pd.DataFrame(rt_rows).pivot_table(index=['dataset', 'partition', 'target'], columns='method',
                                      values='rounds', aggfunc='first').to_csv(out / 'table_rounds_to_target.csv')

    cost_cols = ['wall_time_h', 'comm_total_gb', 'peak_gpu_mem_mb']
    cost_cols += [c for c in ('gen_time_h', 'syn_pool_build_h') if c in df.columns]  # FedDiffKD: synthetic data
    cost = df.groupby(['dataset', 'method'])[cost_cols].mean().round(2)
    cost.to_csv(out / 'table_cost.csv')

    sig = significance(df, a.reference)
    sig.to_csv(out / 'significance.csv', index=False)
    avg, rep = friedman(df)
    avg.rename(lambda m: METHODS[m][0]).to_csv(out / 'ranks.csv', header=['avg_rank'])
    (out / 'friedman.txt').write_text(rep + '\n\nAverage ranks (1 = best):\n' +
                                      avg.rename(lambda m: METHODS[m][0]).to_string(), encoding='utf-8')
    print(rep)
    print(f'Tables written to {out}/')


if __name__ == '__main__':
    main()

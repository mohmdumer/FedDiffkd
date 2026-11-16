"""
Figures and a table on the server DDPM's synthetic data, from fid/*.json (per_class_fid.py). CPU only.

    python analysis/plots_generative.py

Writes to analysis_out/:
  figures/gen_samples_<dataset>       real (left) vs. synthetic (right) images, one row per class
  figures/fid_per_class_<dataset>     per-class FID and the quality weights it produces (Eq. 14 and relative)
  figures/fid_vs_kid                  per-class FID vs. KID per dataset: does FID's small-sample bias change the ranking?
  figures/precision_recall            per-class precision (fidelity) vs. recall (diversity)
  figures/quality_vs_steps_<dataset>  FID and generation speed vs. DDIM steps, if fid/<dataset>_steps*.json exist
  table_generative.tex / .csv         per dataset: overall FID, per-class FID range, KID, P/R, one-time cost
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from common import DATASETS, ordered  # noqa: E402
from plots import INK2, MUTED, plt, save  # noqa: E402

BAR, LINEAR, RELATIVE = '#86b6ef', '#eb6834', '#4a3aa7'


def load(fid_dir):
    """Main file per dataset (fid/<ds>.json) and the DDIM-steps variants (fid/<ds>_steps<S>.json)."""
    main, steps = {}, {}
    for f in sorted(Path(fid_dir).glob('*.json')):
        m = re.fullmatch(r'(\w+?)(?:_steps(\d+))?', f.stem)
        if not m or m.group(1) not in DATASETS:
            continue  # e.g. cifar10_paper.json (constants only, no per-class detail)
        r = json.loads(f.read_text())
        if 'per_class' not in r:
            continue
        r['_file'] = f
        steps.setdefault(m.group(1), {})[int(r['ddim_steps'])] = r
        if m.group(2) is None:
            main[m.group(1)] = r
    return main, steps


def samples_figure(ds, r, out, n_real=3, n_gen=7, max_rows=10):
    f = r['_file'].with_name(f'{r["_file"].stem}_samples.npz')
    if not f.exists():
        return
    z = np.load(f)
    real, gen, names = z['real'], z['gen'], [str(n) for n in z['class_names']]
    K = len(names)
    rows = np.arange(K) if K <= max_rows else np.linspace(0, K - 1, max_rows).round().astype(int)
    h, w, ch = real.shape[2:]
    pad, gap = 2, 10
    n_real, n_gen = min(n_real, real.shape[1]), min(n_gen, gen.shape[1])
    W = (n_real + n_gen) * (w + pad) + gap
    canvas = np.full((len(rows) * (h + pad), W, 3), 255, np.uint8)
    for i, c in enumerate(rows):
        tiles = [real[c, j] for j in range(n_real)] + [None] + [gen[c, j] for j in range(n_gen)]
        x = 0
        for t in tiles:
            if t is None:
                x += gap
                continue
            canvas[i * (h + pad):i * (h + pad) + h, x:x + w] = t if ch == 3 else np.repeat(t, 3, axis=2)
            x += w + pad
    fig, ax = plt.subplots(figsize=(0.62 * (n_real + n_gen) + 1.2, 0.62 * len(rows) + 0.4))
    ax.imshow(canvas, interpolation='nearest')
    ax.set_yticks([i * (h + pad) + h / 2 for i in range(len(rows))], [names[c][:18] for c in rows], fontsize=7)
    ax.set_xticks([n_real * (w + pad) / 2, n_real * (w + pad) + gap + n_gen * (w + pad) / 2],
                  ['Real', f'Synthetic (DDIM, {r["ddim_steps"]} steps)'], fontsize=8)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(DATASETS[ds], fontsize=10)
    save(fig, out, f'gen_samples_{ds}')


def fid_per_class(ds, r, out):
    K = len(r['fid_scores'])
    fid = np.array([r['fid_scores'][str(c)] for c in range(K)])
    lin, rel = np.array(r['weights_preview']['linear_eq14']), np.array(r['weights_preview']['relative'])
    names = r['class_names']
    order = np.argsort(fid) if K > 20 else np.arange(K)  # CIFAR-100: sorted, no class labels
    fig, ax = plt.subplots(figsize=(max(5.5, 0.55 * K) if K <= 20 else 7.5, 3.0))
    x = np.arange(K)
    ax.bar(x, fid[order], 0.7, color=BAR, label='Per-class FID')
    for v, lbl in ((25, 'Eq. 14: w = 1 below'), (75, 'Eq. 14: w = floor above')):
        if v < fid.max() * 1.15:
            ax.axhline(v, color=MUTED, lw=0.8, ls='--')
            ax.text(K - 0.5, v, f' {lbl}', va='bottom', ha='right', fontsize=7, color=MUTED)
    ax.set_ylabel('FID (lower is better)')
    if K <= 20:
        ax.set_xticks(x, [names[c][:12] for c in order], rotation=35, ha='right')
    else:
        ax.set_xticks([])
        ax.set_xlabel('Classes, sorted by FID')
    ax.grid(axis='x', visible=False)
    ax2 = ax.twinx()
    ax2.plot(x, lin[order], color=LINEAR, marker='o', ms=4, lw=1.2, label='Weight, Eq. 14 (paper)')
    ax2.plot(x, rel[order], color=RELATIVE, marker='s', ms=3.5, lw=1.2, label='Weight, relative')
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel('Quality weight $w_c$')
    ax2.grid(False)
    ax2.spines['right'].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper center', bbox_to_anchor=(0.5, -0.32 if K <= 20 else -0.15), ncol=3)
    ax.set_title(f'{DATASETS[ds]}: per-class FID ({r["n_gen_per_class"]} synthetic images per class)')
    save(fig, out, f'fid_per_class_{ds}')


def scatter_panels(main, out, xkey, ykey, xlabel, ylabel, name, yscale=1.0, diag=False):
    ds = ordered(main, DATASETS)
    fig, axes = plt.subplots(1, len(ds), figsize=(3.0 * len(ds), 2.8), squeeze=False)
    for ax, d in zip(axes[0], ds):
        pc = main[d]['per_class']
        x = np.array([pc[k][xkey] for k in pc])
        y = np.array([pc[k][ykey] for k in pc]) * yscale
        ax.scatter(x, y, s=14, color='#2a78d6', alpha=0.8, edgecolor='none')
        if len(x) > 2:
            rho = stats.spearmanr(x, y).statistic
            ax.text(0.03, 0.95, f'Spearman ρ = {rho:.2f}', transform=ax.transAxes, va='top', fontsize=8, color=INK2)
        if diag:
            ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls='--')
            ax.set_xlim(0, 1.02)
            ax.set_ylim(0, 1.02)
        ax.set_title(DATASETS[d])
        ax.set_xlabel(xlabel)
    axes[0][0].set_ylabel(ylabel)
    save(fig, out, name)


def quality_vs_steps(ds, by_steps, out):
    if len(by_steps) < 2:
        return
    s = sorted(by_steps)
    fid = [by_steps[k]['overall_fid'] for k in s]
    ms = [1000 / by_steps[k]['gen_images_per_s'] for k in s]  # seconds per 1000 images
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    ax.plot(s, fid, color='#2a78d6', marker='o', label='Overall FID')
    ax.set_xscale('log')
    ax.set_xticks(s, [str(k) for k in s])
    ax.set_xlabel('DDIM steps')
    ax.set_ylabel('FID (lower is better)')
    ax2 = ax.twinx()
    ax2.plot(s, ms, color='#eb6834', marker='s', label='Generation time')
    ax2.set_ylabel('Seconds per 1,000 images')
    ax2.grid(False)
    ax2.spines['right'].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper center')
    ax.set_title(f'{DATASETS[ds]}: sample quality vs. sampling cost')
    save(fig, out, f'quality_vs_steps_{ds}')


def table(main, out):
    rows = []
    for d in ordered(main, DATASETS):
        r = main[d]
        f = [v['fid'] for v in r['per_class'].values()]
        rows.append({
            'Dataset': DATASETS[d], 'DDIM steps': r['ddim_steps'],
            'Overall FID': f'{r["overall_fid"]:.2f}',
            'Class FID, mean (min-max)': f'{np.mean(f):.1f} ({min(f):.1f}-{max(f):.1f})',
            'KID x1e3': f'{r["mean_kid"] * 1e3:.2f}',
            'Precision': f'{r["mean_precision"]:.3f}', 'Recall': f'{r["mean_recall"]:.3f}',
            'Images/s': f'{r["gen_images_per_s"]:.0f}',
            'One-time cost (min)': f'{r["cost_s"]["total"] / 60:.1f}',
        })
    t = pd.DataFrame(rows)
    t.to_csv(out / 'table_generative.csv', index=False)
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Quality of the server-side DDPM per dataset, and the one-time cost of computing it.}',
             r'\label{tab:generative}', r'\resizebox{\columnwidth}{!}{%',
             r'\begin{tabular}{l' + 'c' * (len(t.columns) - 1) + '}', r'\toprule',
             ' & '.join(t.columns) + r' \\ \midrule']
    lines += [' & '.join(map(str, row)) + r' \\' for row in t.values]
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    (out / 'table_generative.tex').write_text('\n'.join(lines), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fid-dir', default='fid')
    ap.add_argument('--out', default='analysis_out')
    a = ap.parse_args()
    out, figs = Path(a.out), Path(a.out) / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    main_, steps = load(a.fid_dir)
    if not main_:
        raise SystemExit(f'No per_class_fid.py results in {a.fid_dir}/')
    for d, r in main_.items():
        samples_figure(d, r, figs)
        fid_per_class(d, r, figs)
    for d, by in steps.items():
        quality_vs_steps(d, by, figs)
    scatter_panels(main_, figs, 'fid', 'kid', 'Per-class FID', 'Per-class KID (×10³)', 'fid_vs_kid', yscale=1e3)
    scatter_panels(main_, figs, 'recall', 'precision', 'Recall (diversity)', 'Precision (fidelity)',
                   'precision_recall', diag=True)
    table(main_, out)
    print(f'Generative-quality figures in {figs}/, table in {out}/table_generative.tex')


if __name__ == '__main__':
    main()

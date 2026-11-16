"""
Explainability analysis of the trained global models; run it after the experiments.

    python xai.py --dataset cifar10 --partition dir0.6
    python xai.py --dataset cifar10 --partition dir0.6 --methods fedavg feddf feddiffkd_nofid feddiffkd

For every method x seed that has results/<dataset>/<partition>/<method>/s<seed>/final_model.pt:
  * Grad-CAM on a fixed, class-stratified set of test images (the same images for every model), with the
    paper's metrics (Sec. 3.6.2): CAM intensity of the true class and focus consistency
  * deletion / insertion AUC: are the highlighted pixels the ones the prediction depends on?
  * calibration on the full test set: accuracy, mean confidence, ECE, NLL (is higher confidence earned?)

Writes to analysis_out/:
  xai/xai_<dataset>_<partition>.csv                one row per method x seed
  table_xai_<dataset>_<partition>.tex / .csv        mean ± std over seeds, best in bold
  figures/gradcam_<dataset>_<partition>             images x methods (each method's lowest seed)
  figures/deletion_insertion_<dataset>_<partition>  faithfulness curves, mean over images and seeds
  figures/reliability_<dataset>_<partition>         reliability diagram (confidence vs. accuracy)
Runs on CPU too (slower).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fedbase.data import class_names, load_dataset
from fedbase.models import create_resnet18
from fedbase.xai import auc, calibration, deletion_insertion, grad_cam, predict

sys.path.insert(0, str(Path(__file__).parent / 'analysis'))
from common import DATASETS, METHODS, PARTITIONS, ordered  # noqa: E402
from plots import MUTED, plt, save  # noqa: E402

# column, LaTeX header, scale, decimals, direction (+1 higher is better, -1 lower is better, 0 descriptive)
COLS = [
    ('accuracy', r'Acc. (\%)', 100, 2, +1),
    ('ece', r'ECE (\%) $\downarrow$', 100, 2, -1),
    ('nll', r'NLL $\downarrow$', 1, 3, -1),
    ('confidence', r'Conf. (\%)', 100, 2, 0),
    ('cam_intensity', 'CAM intensity', 1, 3, 0),
    ('focus_consistency', 'Focus consist.', 1, 2, 0),
    ('deletion_auc', r'Deletion AUC $\downarrow$', 1, 3, -1),
    ('insertion_auc', r'Insertion AUC $\uparrow$', 1, 3, +1),
]
GOOD, BAD = '#1baf7a', '#d03b3b'


def stratified(y, n, K, seed=0):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(np.flatnonzero(y == c))[:max(1, n // K)] for c in range(K)])


def write_table(df, methods, out, tag, caption):
    g = df.groupby('method')
    mean, std, n = g.mean(numeric_only=True), g.std(numeric_only=True).fillna(0), g.size()
    best = {c: (mean.loc[methods, c].idxmax() if d > 0 else mean.loc[methods, c].idxmin())
            for c, _, _, _, d in COLS if d and len(methods) > 1}
    csv, tex = [], []
    for m in methods:
        cells = [f'{mean.loc[m, c] * s:.{k}f} ± {std.loc[m, c] * s:.{k}f}' for c, _, s, k, _ in COLS]
        csv.append([METHODS[m][0], int(n[m]), *cells])
        tex.append(' & '.join([METHODS[m][0]] + [
            (r'\textbf{' + v + '}' if best.get(c) == m else v).replace('±', r'$\pm$')
            for (c, *_), v in zip(COLS, cells)]) + r' \\')
    pd.DataFrame(csv, columns=['Method', 'Seeds'] + [c for c, *_ in COLS]).to_csv(out / f'table_xai_{tag}.csv',
                                                                                  index=False)
    lines = [r'\begin{table*}[t]', r'\centering', r'\caption{' + caption + '}', r'\label{tab:xai_' + tag + '}',
             r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{l' + 'c' * len(COLS) + '}', r'\toprule',
             'Method & ' + ' & '.join(h for _, h, *_ in COLS) + r' \\ \midrule', *tex,
             r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
    (out / f'table_xai_{tag}.tex').write_text('\n'.join(lines), encoding='utf-8')


def gradcam_figure(imgs, labels, panels, methods, names, out, tag, title):
    gray = imgs.shape[-1] == 1
    R, C = len(imgs), len(methods) + 1
    fig, axes = plt.subplots(R, C, figsize=(1.25 * C + 0.6, 1.25 * R + 0.4), squeeze=False)
    for i in range(R):
        img = imgs[i][..., 0] if gray else imgs[i]
        for j in range(C):
            ax = axes[i][j]
            ax.imshow(img, cmap='gray' if gray else None, interpolation='nearest')
            if j == 0:
                ax.set_ylabel(names[labels[i]][:14], fontsize=7, rotation=0, ha='right', va='center')
                continue
            p = panels[methods[j - 1]]
            ax.imshow(p['cam'][i], cmap='jet', alpha=0.45, vmin=0, vmax=1, interpolation='bilinear')
            ok = p['pred'][i] == labels[i]
            ax.set_xlabel(f'{names[p["pred"][i]][:10]} {p["conf"][i] * 100:.0f}%', fontsize=6, labelpad=1.5,
                          color=GOOD if ok else BAD)
    axes[0][0].set_title('Input', fontsize=8)
    for j, m in enumerate(methods, 1):
        axes[0][j].set_title(METHODS[m][0], fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.4, w_pad=0.2)
    fig.suptitle(f'Grad-CAM of the predicted class, {title} (label: prediction, confidence)', fontsize=9)
    save(fig, out, f'gradcam_{tag}')


def faithfulness_figure(frac, curves, df, methods, out, tag, title):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for k, (ax, name, col) in enumerate(zip(axes, ('Deletion', 'Insertion'), ('deletion_auc', 'insertion_auc'))):
        for m in methods:
            y = np.mean([c[k] for c in curves[m]], 0)
            ax.plot(frac * 100, y, color=METHODS[m][1], marker=METHODS[m][2], markevery=4, markersize=4,
                    label=f'{METHODS[m][0]} (AUC {df[df.method == m][col].mean():.3f})')
        ax.set_xlabel(f'Pixels {"removed" if k == 0 else "inserted"}, most important first (%)')
        ax.set_title(f'{name} ({"lower" if k == 0 else "higher"} AUC is better)')
        ax.legend(fontsize=7)
    axes[0].set_ylabel('Probability of the predicted class')
    fig.suptitle(title, y=1.03, fontsize=10)
    save(fig, out, f'deletion_insertion_{tag}')


def reliability_figure(rel, df, methods, out, tag, title):
    fig, ax = plt.subplots(figsize=(3.6, 3.3))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls='--', label='Perfect calibration')
    for m in methods:
        b = np.nanmean(np.stack(rel[m]), 0)  # (bins, [confidence, accuracy, count]), mean over seeds
        ok = ~np.isnan(b[:, 0])
        ax.plot(b[ok, 0], b[ok, 1], color=METHODS[m][1], marker=METHODS[m][2], markersize=4,
                label=f'{METHODS[m][0]} (ECE {df[df.method == m].ece.mean() * 100:.1f}%)')
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Accuracy')
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=6.5, loc='upper left')
    save(fig, out, f'reliability_{tag}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cifar10', choices=list(DATASETS))
    ap.add_argument('--partition', default='dir0.6')
    ap.add_argument('--methods', nargs='+', default=None, help='default: every method with finished runs')
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default='analysis_out')
    ap.add_argument('--n-images', type=int, default=1000, help='class-stratified test images for Grad-CAM metrics')
    ap.add_argument('--n-show', type=int, default=8, help='rows (classes) in the qualitative figure')
    ap.add_argument('--steps', type=int, default=16, help='deletion/insertion resolution')
    ap.add_argument('--data-root', default='./data')
    a = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root = Path(a.results) / a.dataset / a.partition
    runs = {}
    for f in sorted(root.glob('*/s*/final_model.pt')):
        m = f.parent.parent.name
        if a.methods is None or m in a.methods:
            runs.setdefault(m, []).append((int(f.parent.name[1:]), f))
    methods = ordered(runs, METHODS)
    if not methods:
        raise SystemExit(f'No final_model.pt under {root}/<method>/s<seed>/')

    _, _, te_x, te_y, meta = load_dataset(a.dataset, a.data_root)
    K, names = meta['num_classes'], class_names(a.dataset, a.data_root)
    sub = stratified(te_y, a.n_images, K)
    xs, ys = te_x[torch.from_numpy(sub)].to(device), torch.from_numpy(te_y[sub]).to(device)
    show_cls = np.arange(K) if K <= a.n_show else np.linspace(0, K - 1, a.n_show).round().astype(int)
    show = np.array([np.flatnonzero(te_y[sub] == c)[0] for c in show_cls[:a.n_show]])

    model = create_resnet18(K, meta['channels']).to(device)
    rows, curves, rel, panels, frac = [], {}, {}, {}, None
    for m in methods:
        for seed, path in sorted(runs[m]):
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            cal, bins = calibration(predict(model, te_x), te_y)
            cam_true, _, _ = grad_cam(model, xs, ys)  # paper metrics: map of the true class
            intensity = cam_true.mean((1, 2)).cpu().numpy()
            cam_pred, logits, pred = grad_cam(model, xs)  # faithfulness: explain the model's own decision
            frac, dele, ins = deletion_insertion(model, xs, cam_pred, pred, a.steps)
            rows.append({'method': m, 'seed': seed, **cal, 'cam_intensity': float(intensity.mean()),
                         'focus_consistency': float(intensity.mean() / max(intensity.std(), 1e-12)),
                         'deletion_auc': float(auc(dele).mean()), 'insertion_auc': float(auc(ins).mean())})
            curves.setdefault(m, []).append((dele.mean(0), ins.mean(0)))
            rel.setdefault(m, []).append(bins)
            if m not in panels:  # qualitative figure: each method's lowest seed
                conf = torch.softmax(logits[show], 1).max(1).values
                panels[m] = dict(cam=cam_pred[show].cpu().numpy(), pred=pred[show].cpu().numpy(),
                                 conf=conf.cpu().numpy())
            print(f'{m:16s} s{seed}: acc={cal["accuracy"]:.4f} ece={cal["ece"]:.4f} '
                  f'deletion={rows[-1]["deletion_auc"]:.3f} insertion={rows[-1]["insertion_auc"]:.3f}', flush=True)

    out, figs = Path(a.out), Path(a.out) / 'figures'
    (out / 'xai').mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    tag = f'{a.dataset}_{a.partition}'
    title = f'{DATASETS[a.dataset]}, {PARTITIONS.get(a.partition, a.partition)}'
    df = pd.DataFrame(rows)
    df.to_csv(out / 'xai' / f'xai_{tag}.csv', index=False)
    write_table(df, methods, out, tag,
                f'Explainability and calibration, {title}: mean $\\pm$ std over seeds. Grad-CAM metrics on '
                f'{len(sub)} class-stratified test images; accuracy, confidence, ECE and NLL on the full test set.')
    mean = torch.tensor(meta['mean']).view(1, -1, 1, 1)
    std = torch.tensor(meta['std']).view(1, -1, 1, 1)
    imgs = (xs[torch.from_numpy(show)].cpu() * std + mean).clamp(0, 1).permute(0, 2, 3, 1).numpy()
    gradcam_figure(imgs, te_y[sub][show], panels, methods, names, figs, tag, title)
    faithfulness_figure(frac, curves, df, methods, figs, tag, title)
    reliability_figure(rel, df, methods, figs, tag, title)
    print(f'XAI table: {out}/table_xai_{tag}.tex | figures: {figs}/')


if __name__ == '__main__':
    main()

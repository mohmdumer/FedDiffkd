"""
Paper figures from results/ (PDF for LaTeX + 300-dpi PNG), written to analysis_out/figures/.

    python analysis/plots.py
    python analysis/plots.py --focus dir0.6      # partition used for per-class / confusion / cost plots

Figures
    curves_<metric>_<dataset>      learning curves (mean ± std band) per partition: accuracy, F1, loss, worst-10% client acc
    acc_vs_heterogeneity           final accuracy vs. Dir(0.3) .. IID, one panel per dataset, error bars
    heatmap_final_acc              method x partition, per dataset
    rounds_to_target_<dataset>     rounds needed to hit each target accuracy
    acc_vs_comm_<dataset>          accuracy vs. cumulative communication (GB)
    acc_vs_time_<dataset>          accuracy vs. wall-clock hours
    fairness_<dataset>             distribution of per-client accuracy (box plot)
    per_class_<dataset>            per-class accuracy at --focus partition
    confusion_<dataset>            row-normalized confusion matrices at --focus partition
    partition_<dataset>            client x class sample counts, one panel per partition
    avg_rank                       average rank across all settings (Friedman)
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import DATASETS, METHODS, PARTITIONS, TARGETS, load_runs, mean_curve, ordered  # noqa: E402

INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
BLUES = LinearSegmentedColormap.from_list('seq_blue', ['#cde2fb', '#86b6ef', '#3987e5', '#256abf', '#184f95', '#0d366b'])

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'axes.titlecolor': INK, 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'legend.fontsize': 8,
    'lines.linewidth': 1.5, 'figure.dpi': 110, 'savefig.bbox': 'tight', 'pdf.fonttype': 42,
})
METRIC_LABEL = {'global_train_acc': 'Train accuracy, global model (%)',
                'local_train_acc': 'Train accuracy, local clients (%)', 'accuracy': 'Test accuracy (%)', 'f1': 'Macro-F1 (%)', 'test_loss': 'Test loss',
                'client_acc_p10': 'Worst-10% client accuracy (%)'}


def save(fig, out, name):
    fig.savefig(out / f'{name}.pdf')
    fig.savefig(out / f'{name}.png', dpi=300)
    plt.close(fig)


def legend_below(fig, axes, methods):
    handles = [plt.Line2D([], [], color=METHODS[m][1], marker=METHODS[m][2], markersize=6, label=METHODS[m][0])
               for m in methods]
    ncol = len(handles) if len(axes[0]) > 2 else 4  # narrow figures: wrap the legend instead of overflowing
    fig.legend(handles=handles, loc='upper center', ncol=ncol, bbox_to_anchor=(0.5, -0.02))


def pct(metric):
    return 1 if metric == 'test_loss' else 100


def curves(df, hist, out):
    for d in ordered(df.dataset, DATASETS):
        parts = ordered(df[df.dataset == d].partition, PARTITIONS)
        methods = ordered(df[df.dataset == d].method, METHODS)
        for metric in METRIC_LABEL:
            fig, axes = plt.subplots(1, len(parts), figsize=(3.2 * len(parts), 2.7), sharey=True, squeeze=False)
            lo = np.inf  # zoom past the first rounds so that late differences of ~1 point stay visible
            for ax, p in zip(axes[0], parts):
                for m in methods:
                    c = mean_curve(hist, d, p, m, metric)
                    if c is None:
                        continue
                    r, mu, sd, _ = c
                    s = pct(metric)
                    late = mu[r >= 100]
                    if metric != 'test_loss' and len(late):
                        lo = min(lo, np.nanmin(late) * s)
                    ax.plot(r, mu * s, color=METHODS[m][1], marker=METHODS[m][2], markevery=max(len(r) // 8, 1),
                            markersize=5)
                    ax.fill_between(r, (mu - sd) * s, (mu + sd) * s, color=METHODS[m][1], alpha=0.15, linewidth=0)
                ax.set_title(PARTITIONS[p])
                ax.set_xlabel('Communication round')
            axes[0][0].set_ylabel(METRIC_LABEL[metric])
            if np.isfinite(lo):
                axes[0][0].set_ylim(bottom=np.floor(lo) - 1)
            fig.suptitle(DATASETS[d], y=1.02, fontsize=11)
            legend_below(fig, axes, methods)
            save(fig, out, f'curves_{metric}_{d}')


def acc_vs_heterogeneity(df, out):
    ds = ordered(df.dataset, DATASETS)
    fig, axes = plt.subplots(1, len(ds), figsize=(3.2 * len(ds), 2.8), squeeze=False)
    methods = ordered(df.method, METHODS)
    for ax, d in zip(axes[0], ds):
        parts = ordered(df[df.dataset == d].partition, PARTITIONS)
        x = np.arange(len(parts))
        for j, m in enumerate(methods):
            g = df[(df.dataset == d) & (df.method == m)].groupby('partition').final_acc.agg(['mean', 'std'])
            g = g.reindex(parts)
            off = (j - (len(methods) - 1) / 2) * 0.05  # small dodge so error bars don't overlap
            ax.errorbar(x + off, g['mean'] * 100, yerr=g['std'].fillna(0) * 100, color=METHODS[m][1],
                        marker=METHODS[m][2], markersize=6, capsize=2.5, linewidth=1.5)
        ax.set_xticks(x, [PARTITIONS[p] for p in parts])
        ax.set_title(DATASETS[d])
        ax.set_xlabel('More skewed  →  IID')
    axes[0][0].set_ylabel('Final test accuracy (%)')
    legend_below(fig, axes, methods)
    save(fig, out, 'acc_vs_heterogeneity')


def heatmaps(df, out):
    ds = ordered(df.dataset, DATASETS)
    fig, axes = plt.subplots(1, len(ds), figsize=(3.4 * len(ds), 2.9), squeeze=False)
    for ax, d in zip(axes[0], ds):
        sub = df[df.dataset == d]
        methods, parts = ordered(sub.method, METHODS), ordered(sub.partition, PARTITIONS)
        M = sub.groupby(['method', 'partition']).final_acc.mean().unstack().reindex(index=methods, columns=parts) * 100
        im = ax.imshow(M.values, cmap=BLUES, aspect='auto')
        lo, hi = np.nanmin(M.values), np.nanmax(M.values)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=8,
                            color='white' if (v - lo) / max(hi - lo, 1e-9) > 0.55 else INK)
        ax.set_xticks(range(len(parts)), [PARTITIONS[p] for p in parts])
        ax.set_yticks(range(len(methods)), [METHODS[m][0] for m in methods])
        ax.grid(False)
        ax.set_title(DATASETS[d])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label='Final accuracy (%)')
    save(fig, out, 'heatmap_final_acc')


def rounds_bars(df, hist, out):
    for d in ordered(df.dataset, DATASETS):
        sub = df[df.dataset == d]
        methods, parts = ordered(sub.method, METHODS), ordered(sub.partition, PARTITIONS)
        targets = TARGETS[d]
        fig, axes = plt.subplots(1, len(targets), figsize=(4.2 * len(targets), 2.8), squeeze=False, sharey=True)
        width = 0.8 / len(methods)
        for ax, t in zip(axes[0], targets):
            col = f'rounds_to_{int(t * 100)}'
            for j, m in enumerate(methods):
                g = sub[sub.method == m].groupby('partition')[col].agg(['mean', 'std']).reindex(parts)
                x = np.arange(len(parts)) + (j - (len(methods) - 1) / 2) * width
                ax.bar(x, g['mean'], width * 0.92, yerr=g['std'].fillna(0), color=METHODS[m][1],
                       error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
                for xi, v in zip(x, g['mean']):
                    if np.isnan(v):  # never reached the target: mark it instead of drawing nothing
                        ax.text(xi, 5, '×', ha='center', va='bottom', color=METHODS[m][1], fontsize=9)
            ax.set_xticks(range(len(parts)), [PARTITIONS[p] for p in parts])
            ax.set_title(f'{DATASETS[d]}: rounds to {t:.0%} accuracy')
            ax.grid(axis='x', visible=False)
        axes[0][0].set_ylabel('Communication rounds (lower is better)')
        legend_below(fig, axes, methods)
        save(fig, out, f'rounds_to_target_{d}')


def efficiency(df, hist, out, focus):
    for d in ordered(df.dataset, DATASETS):
        methods = ordered(df[df.dataset == d].method, METHODS)
        for xcol, xlabel, scale, name in [('comm_mb', 'Cumulative communication (GB)', 1 / 1024, 'acc_vs_comm'),
                                          ('wall_time_s', 'Wall-clock time (h)', 1 / 3600, 'acc_vs_time')]:
            fig, ax = plt.subplots(figsize=(4.2, 3.0))
            for m in methods:
                hs = [h for (dd, p, mm, _), h in hist.items() if (dd, p, mm) == (d, focus, m)]
                if not hs:
                    continue
                n = min(len(h) for h in hs)
                x = np.mean([h[xcol].values[:n] for h in hs], 0) * scale
                y = np.mean([h['accuracy'].values[:n] for h in hs], 0) * 100
                ax.plot(x, y, color=METHODS[m][1], marker=METHODS[m][2], markevery=max(n // 8, 1), markersize=5,
                        label=METHODS[m][0])
            ax.set_xlabel(xlabel)
            ax.set_ylabel('Test accuracy (%)')
            ax.set_title(f'{DATASETS[d]}, {PARTITIONS.get(focus, focus)}')
            ax.legend(loc='lower right')
            save(fig, out, f'{name}_{d}')


def fairness(df, out):
    for d in ordered(df.dataset, DATASETS):
        sub = df[df.dataset == d]
        methods, parts = ordered(sub.method, METHODS), ordered(sub.partition, PARTITIONS)
        fig, axes = plt.subplots(1, len(parts), figsize=(3.2 * len(parts), 2.9), sharey=True, squeeze=False)
        for ax, p in zip(axes[0], parts):
            data = []
            methods = ordered(sub[sub.partition == p].method, METHODS)  # a method may not cover every partition
            for m in methods:
                dirs = sub[(sub.method == m) & (sub.partition == p)]._dir
                data.append(np.concatenate([np.load(Path(x) / 'final_client_acc.npy') for x in dirs]) * 100)
            bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                            medianprops=dict(color=INK, lw=1.2), flierprops=dict(markersize=2.5, alpha=0.5))
            for patch, m in zip(bp['boxes'], methods):
                patch.set_facecolor(METHODS[m][1])
                patch.set_alpha(0.75)
                patch.set_edgecolor(METHODS[m][1])
            ax.set_xticks(range(1, len(methods) + 1), [METHODS[m][0] for m in methods], rotation=35, ha='right')
            ax.set_title(PARTITIONS[p])
            ax.grid(axis='x', visible=False)
        axes[0][0].set_ylabel('Per-client accuracy (%)')
        fig.suptitle(f'{DATASETS[d]}: client-level accuracy distribution', y=1.02, fontsize=11)
        save(fig, out, f'fairness_{d}')


def class_names(d, k):
    names = {
        'cifar10': ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'],
        'fmnist': ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Boot'],
        'pathmnist': ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM'],
    }
    return names.get(d, [str(i) for i in range(k)])


def per_class(df, out, focus):
    for d in ordered(df.dataset, DATASETS):
        sub = df[(df.dataset == d) & (df.partition == focus)]
        if sub.empty:
            continue
        methods = ordered(sub.method, METHODS)
        accs = {m: np.mean([np.load(Path(x) / 'per_class_history.npy')[-10:].mean(0)
                            for x in sub[sub.method == m]._dir], 0) * 100 for m in methods}
        k = len(next(iter(accs.values())))
        if k > 20:  # CIFAR-100: sorted per-class curves are readable, 100 bar groups are not
            fig, ax = plt.subplots(figsize=(6.5, 3.0))
            for m in methods:
                ax.plot(np.sort(accs[m])[::-1], color=METHODS[m][1], label=METHODS[m][0])
            ax.set_xlabel('Classes, sorted by accuracy')
        else:
            fig, ax = plt.subplots(figsize=(max(6.5, 0.75 * k), 3.0))
            w = 0.8 / len(methods)
            for j, m in enumerate(methods):
                ax.bar(np.arange(k) + (j - (len(methods) - 1) / 2) * w, accs[m], w * 0.92, color=METHODS[m][1],
                       label=METHODS[m][0])
            ax.set_xticks(range(k), class_names(d, k))
            ax.grid(axis='x', visible=False)
        ax.set_ylabel('Per-class accuracy (%)')
        ax.set_title(f'{DATASETS[d]}, {PARTITIONS[focus]}')
        ax.legend(ncol=len(methods), loc='lower center', bbox_to_anchor=(0.5, -0.38))
        save(fig, out, f'per_class_{d}')


def confusion(df, out, focus):
    for d in ordered(df.dataset, DATASETS):
        sub = df[(df.dataset == d) & (df.partition == focus)]
        if sub.empty:
            continue
        methods = ordered(sub.method, METHODS)
        fig, axes = plt.subplots(1, len(methods), figsize=(2.6 * len(methods), 2.7), squeeze=False)
        for ax, m in zip(axes[0], methods):
            C = sum(np.load(Path(x) / 'final_confusion.npy') for x in sub[sub.method == m]._dir).astype(float)
            C /= np.maximum(C.sum(1, keepdims=True), 1)
            ax.imshow(C, cmap=BLUES, vmin=0, vmax=1)
            k = len(C)
            if k <= 10:
                for i in range(k):
                    for j in range(k):
                        if C[i, j] >= 0.05:
                            ax.text(j, i, f'{C[i, j] * 100:.0f}', ha='center', va='center', fontsize=5.5,
                                    color='white' if C[i, j] > 0.55 else INK)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(METHODS[m][0])
        axes[0][0].set_ylabel('True class')
        fig.suptitle(f'{DATASETS[d]}, {PARTITIONS[focus]}: row-normalized confusion (predicted →)', y=1.03, fontsize=10)
        save(fig, out, f'confusion_{d}')


def partitions(df, out):
    for d in ordered(df.dataset, DATASETS):
        sub = df[df.dataset == d]
        parts = ordered(sub.partition, PARTITIONS)
        fig, axes = plt.subplots(1, len(parts), figsize=(3.4 * len(parts), 3.0), squeeze=False, sharey=True)
        for ax, p in zip(axes[0], parts):
            row = sub[(sub.partition == p)].sort_values('seed').iloc[0]
            M = np.load(Path(row._dir) / 'partition_matrix.npy')
            ax.imshow(M.T, cmap=BLUES, aspect='auto', interpolation='nearest')
            ax.set_title(PARTITIONS[p])
            ax.set_xlabel('Client')
            ax.grid(False)
        axes[0][0].set_ylabel('Class')
        fig.suptitle(f'{DATASETS[d]}: samples per client and class (seed {int(sub.seed.min())})', y=1.03, fontsize=10)
        save(fig, out, f'partition_{d}')


def avg_rank(df, out):
    M = df.groupby(['dataset', 'partition', 'method']).final_acc.mean().unstack('method').dropna()
    ranks = M.rank(axis=1, ascending=False).mean().sort_values()
    fig, ax = plt.subplots(figsize=(4.5, 0.45 * len(ranks) + 0.8))
    names = [METHODS[m][0] for m in ranks.index]
    ax.barh(names[::-1], ranks.values[::-1], color=[METHODS[m][1] for m in ranks.index][::-1], height=0.6)
    for y, v in enumerate(ranks.values[::-1]):
        ax.text(v + 0.05, y, f'{v:.2f}', va='center', fontsize=8, color=INK2)
    ax.set_xlabel(f'Average rank over {len(M)} settings (1 = best)')
    ax.grid(axis='y', visible=False)
    save(fig, out, 'avg_rank')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default='analysis_out/figures')
    ap.add_argument('--focus', default='dir0.6', help='partition for per-class, confusion and efficiency plots')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df, hist = load_runs(a.results)
    for (d, p, m, s), h in hist.items():
        for t in TARGETS.get(d, []):
            hit = h.loc[h.accuracy >= t, 'round']
            df.loc[(df.dataset == d) & (df.partition == p) & (df.method == m) & (df.seed == s),
                   f'rounds_to_{int(t * 100)}'] = hit.iloc[0] if len(hit) else np.nan

    for fn in (lambda: curves(df, hist, out), lambda: acc_vs_heterogeneity(df, out), lambda: heatmaps(df, out),
               lambda: rounds_bars(df, hist, out), lambda: efficiency(df, hist, out, a.focus),
               lambda: fairness(df, out), lambda: per_class(df, out, a.focus), lambda: confusion(df, out, a.focus),
               lambda: partitions(df, out), lambda: avg_rank(df, out)):
        fn()
    print(f'Figures written to {out}/')


if __name__ == '__main__':
    main()

"""Figures of the final paper with every finished seed, runs aligned on their COMMON evaluation rounds
(FedAvg seed 42 was evaluated every 10 rounds, all other runs every 5).  python analysis/revision_figures.py [out]"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import plots  # noqa: E402
from common import METHODS, PARTITIONS, load_runs  # noqa: E402
from plots import plt  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else 'analysis_out/figures'); H, fr = {}, []
out.mkdir(parents=True, exist_ok=True)
METHODS['uniform'] = ('Uniform teacher', '#0d366b', 'X')
METHODS['real'] = ('Real-image bank (oracle)', '#7f7f7f', 'd')
for d, tag in [('results', ''), ('results_revision/extra_seeds', ''), ('results_revision/uniform_teacher', 'uniform'),
               ('results_revision/real_bank', 'real')]:
    df, h = load_runs(d)
    if tag:
        df['method'] = tag; h = {(a, b, tag, s): x for (a, b, _, s), x in h.items()}
    fr.append(df); H.update(h)
D = pd.concat(fr, ignore_index=True)
MAIN = ['fedavg', 'fedprox', 'scaffold', 'fednova', 'feddf', 'feddiffkd_final']


def curve(d, p, m, col='accuracy'):
    hs = [h.set_index('round')[col] for (a, b, c, _), h in H.items() if (a, b, c) == (d, p, m)]
    x = pd.concat(hs, axis=1, join='inner').sort_index()
    return x.index.values, x.mean(axis=1).values, x.std(axis=1, ddof=1).values


def panel(ax, d, p, methods):
    for m in methods:
        r, mu, sd = curve(d, p, m)
        ax.plot(r, mu * 100, color=METHODS[m][1], marker=METHODS[m][2], markevery=max(len(r) // 8, 1), markersize=4, lw=1.2)
        ax.fill_between(r, (mu - sd) * 100, (mu + sd) * 100, color=METHODS[m][1], alpha=.15, lw=0)
    ax.set_title(PARTITIONS[p]); ax.set_xlabel('Communication round')


def grid(d, parts, methods, name, lo, hi, shape, size):
    fig, axes = plt.subplots(*shape, figsize=size, sharey=True, sharex=True, squeeze=False)
    for ax, p in zip(axes.flat, parts):
        panel(ax, d, p, methods); ax.set_ylim(lo, hi)
    for i, ax in enumerate(axes.flat):
        if i % shape[1] == 0: ax.set_ylabel('Test accuracy (%)')
        if i < shape[1] * (shape[0] - 1): ax.set_xlabel('')
    fig.tight_layout()
    hd = [plt.Line2D([], [], color=METHODS[m][1], marker=METHODS[m][2], markersize=5, label=METHODS[m][0]) for m in methods]
    fig.legend(handles=hd, loc='upper center', ncol=3 if len(hd) > 4 else 2, bbox_to_anchor=(.5, .01))
    fig.savefig(out / f'{name}.pdf'); plt.close(fig)


grid('cifar10', ['dir0.3', 'dir0.6', 'dir1.0', 'iid'], MAIN, 'curves_accuracy_cifar10', 60, 87, (2, 2), (6.2, 4.8))
grid('fmnist', ['dir0.3', 'dir0.6'], MAIN, 'curves_accuracy_fmnist', 84, 94.5, (1, 2), (6.2, 2.7))
grid('cifar10', ['dir0.3', 'dir0.6'], ['fedavg', 'uniform', 'feddiffkd_final', 'real'], 'ablation_components', 50, 88, (1, 2), (6.2, 2.7))
plots.save = lambda fig, o, name: (fig.savefig(o / f'{name}.pdf'), plt.close(fig))
plots.acc_vs_heterogeneity(D[D.method.isin(MAIN)], out)
fig, ax = plt.subplots(figsize=(4.2, 3.0))
for m in MAIN:
    r, mu, _ = curve('cifar10', 'dir0.3', m); x = curve('cifar10', 'dir0.3', m, 'comm_mb')[1] / 1024
    ax.plot(x, mu * 100, color=METHODS[m][1], marker=METHODS[m][2], markevery=max(len(r) // 8, 1), markersize=5, label=METHODS[m][0])
ax.set_xlabel('Cumulative communication (GiB)'); ax.set_ylabel('Test accuracy (%)'); ax.set_title('CIFAR-10, Dir(0.3)'); ax.legend(loc='lower right')
fig.savefig(out / 'acc_vs_comm_cifar10.pdf')

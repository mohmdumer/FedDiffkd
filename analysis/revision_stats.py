"""Final statistics of the paper, using results/ plus the finished runs in results_revision/.
    python analysis/revision_stats.py
Writes analysis_out/revision_stats.txt. The temperature-scaling part needs a GPU and the trained models
(final_model.pt of every run, not in the repository); without them it is skipped and the output goes to
analysis_out/revision_stats_partial.txt. FedDiffKD and SCAFFOLD have five seeds at Dir(0.3) and Dir(0.6)."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from aggregate import friedman  # noqa: E402
from common import load_runs, rounds_to_target  # noqa: E402

FULL = torch.cuda.is_available() and all(
    list(Path(d).glob(f'cifar10/dir0.3/{m}/s{s}/final_model.pt')) for s in (42, 43, 44)
    for d, m in [('results', m) for m in ('fedavg', 'fedprox', 'scaffold', 'fednova', 'feddf', 'feddiffkd_final')]
    + [('results_revision/uniform_teacher', 'feddiffkd_final')])
out = open(f'analysis_out/revision_stats{"" if FULL else "_partial"}.txt', 'w', encoding='utf-8')
def say(*a):
    print(*a); print(*a, file=out)
def ms(v, k=2):
    v = np.asarray(v, float); return f'{v.mean():.{k}f}±{v.std(ddof=1):.{k}f}' if len(v) > 1 else f'{v[0]:.{k}f}'
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty(len(p)); m = 0
    for i, j in enumerate(o):
        m = max(m, min(1, (len(p) - i) * p[j])); adj[j] = m
    return adj

frames, H = [], {}
for d, tag in [('results', ''), ('results_revision/extra_seeds', ''), ('results_revision/uniform_teacher', 'uniform'),
               ('results_revision/real_bank', 'real')]:
    df, h = load_runs(d)
    if tag:
        df['method'] = tag
        h = {(a, b, tag, s): x for (a, b, _, s), x in h.items()}
    frames.append(df); H.update(h)
D = pd.concat(frames, ignore_index=True)
D['r80'] = [rounds_to_target(H[(r.dataset, r.partition, r.method, r.seed)], .8) for r in D.itertuples()]
D['r70'] = [rounds_to_target(H[(r.dataset, r.partition, r.method, r.seed)], .7) for r in D.itertuples()]
D['med'] = [H[(r.dataset, r.partition, r.method, r.seed)].accuracy[-10:].median() for r in D.itertuples()]
C = D[D.dataset == 'cifar10']
P = ['dir0.3', 'dir0.6', 'dir1.0', 'iid']
MAIN = ['fedavg', 'fedprox', 'scaffold', 'fednova', 'feddf', 'feddiffkd_final', 'feddiffkd_nofid', 'feddiffkd']

say('== main'); per = {'scaffold': 1.6664}
for m in MAIN + ['uniform', 'real']:
    for p in P:
        g = C[(C.method == m) & (C.partition == p)]
        if g.empty: continue
        mb = [H[('cifar10', p, m, s)]['comm_mb'].iloc[-1] / (H[('cifar10', p, m, s)]['round'].iloc[-1] + 1) / 1024 for s in g.seed]
        r = g.r80.dropna()
        say(f'{m:16s}{p:7s} n={len(g)} final {ms(g.final_acc*100)} peak {ms(g.best_acc*100)} p10 {ms(g.final_client_acc_p10*100)}'
            f' r80 {ms(r,0) if len(r) else "-"}({len(r)}) GB/round {np.mean(mb):.4f} traffic80 {r.mean()*np.mean(mb):.0f} r70 {ms(g.r70.dropna(),0)} median10 {ms(g.med*100)}')

def paired(a, b, p, col='final_acc'):
    x = C[(C.method == a) & (C.partition == p)].set_index('seed')[col]; y = C[(C.method == b) & (C.partition == p)].set_index('seed')[col]
    s = x.index.intersection(y.index); q = 100 * (x[s] - y[s]).values
    t = stats.t.ppf(.975, len(q) - 1) * q.std(ddof=1) / len(q) ** .5
    return len(q), q.mean(), stats.ttest_rel(x[s], y[s]).pvalue, q.mean() - t, q.mean() + t
say('\n== 28 paired tests, Holm')
T = [(m, p, *paired('feddiffkd_final', m, p)) for m in MAIN if m != 'feddiffkd_final' for p in P]
for t, a in zip(T, holm([t[4] for t in T])):
    say(f'{t[0]:16s}{t[1]:7s} n={t[2]} diff {t[3]:+.2f} p={t[4]:.5f} holm={a:.4f}{" *" if a < .05 else ""} CI[{t[5]:.2f},{t[6]:.2f}]')
say('\n== component tests (family of 4) and further contrasts')
T = [('feddiffkd_final', b, p, *paired('feddiffkd_final', b, p)) for b in ('uniform', 'real') for p in P[:2]]
for t, a in zip(T, holm([t[5] for t in T])): say(*t[:4], f'{t[4]:+.2f} p={t[5]:.5f} holm={a:.4f}', 'CI', round(t[6], 2), round(t[7], 2))
for a, b in [('uniform', 'fedavg'), ('uniform', 'feddf'), ('real', 'fedavg')]:
    for p in P[:2]: r = paired(a, b, p); say(a, b, p, r[0], f'{r[1]:+.2f} p={r[2]:.4f}')
for p in P[:2]: r = paired('feddiffkd_final', 'real', p, 'med'); say('median of last 10: FedDiffKD - real', p, f'{r[1]:+.2f} p={r[2]:.4f}')
fresh = C[C.seed.isin([45, 46])]
for p in P[:2]: say('fresh seeds only', p, {m: ms(100 * fresh[(fresh.partition == p) & (fresh.method == m)].final_acc) for m in ('feddiffkd_final', 'scaffold')})

say('\n== Friedman')
R = D[~D.method.isin(['uniform', 'real'])]
for q in (R[R.dataset == 'cifar10'], R):
    q = q[q.method.isin(MAIN)]
    avg, rep = friedman(q); say(rep); say(avg.round(2).to_dict())

say('\n== sudden drops after round 300: evaluations > 5 points below the median of the 11 around them')
for m in ['fedavg', 'scaffold', 'feddf', 'feddiffkd_final', 'uniform', 'real']:
    for p in P[:2]:
        k = n = 0; w = 0
        for s in C[(C.method == m) & (C.partition == p)].seed:
            a = H[('cifar10', p, m, s)]; v = a.accuracy * 100; dev = (v.rolling(11, center=True, min_periods=6).median() - v)[a['round'] > 300]
            k += (dev > 5).sum(); n += len(dev); w = max(w, dev.max())
        say(m, p, f'{k}/{n} = {100*k/n:.1f}% worst {w:.1f}')

say('\n== partial Spearman FID-gain | FedAvg accuracy')
def fid(f):
    j = json.loads(Path(f).read_text()); v = next((j[k] for k in j if 'class' in k and isinstance(j[k], (dict, list))), None)
    return j if v is None else v
def pc(m, p):
    g = C[(C.method == m) & (C.partition == p) & C.seed.isin([42, 43, 44])]
    return np.mean([np.load(Path(x) / 'per_class_history.npy')[-10:].mean(0) for x in g._dir], 0) * 100
F100 = np.array([49.89, 34.21, 61.77, 60.03, 58.14, 64.21, 52.07, 48.24, 38.44, 37.30])
F250 = np.array([57.80, 36.82, 60.17, 60.60, 54.85, 64.05, 50.64, 49.26, 51.61, 43.47])
sp = lambda a, b: stats.spearmanr(a, b).statistic
for m, f in (('feddiffkd_nofid', F100), ('feddiffkd_final', F250)):
    for p in P:
        base = pc('fedavg', p); gain = pc(m, p) - base
        a, b, c = sp(f, gain), sp(f, base), sp(gain, base); r = (a - b * c) / ((1 - b * b) * (1 - c * c)) ** .5
        t = r * (7 / (1 - r * r)) ** .5
        say(m, p, f'rho {a:.2f}  rho(FID,FedAvg) {b:.2f}  rho(gain,FedAvg) {c:.2f}  partial {r:.2f} p={2*stats.t.sf(abs(t),7):.3f}')

c = [json.loads(f.read_text())['final_acc'] * 100 for f in Path('results_revision/centralised').glob('s*/summary.json')]
say('\ncentralised', ms(c))
if not FULL:
    say('\n== temperature scaling: skipped (needs a GPU and the final_model.pt files)')
    sys.exit()
say('\n== temperature scaling, two-fold on the test set (fit T on one half, evaluate on the other)')
from fedbase.data import load_dataset  # noqa: E402
from fedbase.models import create_resnet18  # noqa: E402
from fedbase.xai import calibration, predict  # noqa: E402
_, _, tx, ty, meta = load_dataset('cifar10'); y = torch.as_tensor(ty)
rng = np.random.default_rng(0); fold = np.zeros(len(ty), int)
for c in range(10):
    i = rng.permutation(np.flatnonzero(ty == c)); fold[i[:len(i) // 2]] = 1
net = create_resnet18(10, 3).cuda().eval(); grid = np.exp(np.linspace(np.log(.5), np.log(5), 400)); rows = []
for m in MAIN[:6] + ['uniform']:
    for r in C[(C.method == m) & (C.partition == 'dir0.3') & C.seed.isin([42, 43, 44])].itertuples():

        d = C.loc[r.Index, '_dir']; net.load_state_dict(torch.load(Path(d) / 'final_model.pt', map_location='cuda', weights_only=True))
        with torch.no_grad(): z = predict(net, tx)
        raw, _ = calibration(z, ty); e, n, T_ = [], [], []
        for k in (0, 1):
            fit, ev = fold == k, fold != k
            t = grid[np.argmin([F.cross_entropy(z[fit] / g, y[fit]).item() for g in grid])]
            c, _ = calibration(z[ev] / t, ty[ev]); e.append(c['ece']); n.append(c['nll']); T_.append(t)
        rows.append(dict(m=m, seed=r.seed, acc=raw['accuracy'] * 100, ece=raw['ece'] * 100, nll=raw['nll'], T=np.mean(T_), ece_ts=np.mean(e) * 100, nll_ts=np.mean(n)))
q = pd.DataFrame(rows)
for m, g in q.groupby('m', sort=False): say(m, *(f'{c} {ms(g[c], 3 if "nll" in c else 2)}' for c in ('acc', 'ece', 'nll', 'T', 'ece_ts', 'nll_ts')))

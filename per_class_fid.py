"""
Per-class quality of the server DDPM: FID (FedDiffKD's weights, paper Eq. 13-14), plus KID and
precision/recall, so the paper can show what FID does and does not capture (reviewer comment 3).

    python per_class_fid.py --dataset cifar10
    python per_class_fid.py --dataset cifar10 --ddim-steps 25 --out fid/cifar10_steps25.json   # steps ablation
    python per_class_fid.py --dataset cifar10 --ddpm-ckpt "../ddpm_final (1).pt" --legacy-sampler ddim_sampler.py

Writes fid/<dataset>.json (read by run.py and analysis/plots_generative.py) and
fid/<dataset>_samples.npz (a few real and generated images per class, for the sample figure).
Everything is computed once, offline, on the server: real statistics come from the server's
reference copy of the training data (the data the DDPM was trained on); no client data is used.

Metrics on 2048-d Inception-v3 pool features (the standard FID network), extracted once per class:
  FID   Heusel et al. 2017. Biased upward for small samples, so per-class values are only comparable at
        equal sample counts; with 500 real images per class (CIFAR-100) compare within that dataset only.
  KID   Binkowski et al. 2018: an unbiased kernel (MMD) estimate, the small-sample check on FID.
  P/R   Kynkaanniemi et al. 2019, k = 3: precision ~ fidelity, recall ~ diversity, the two things FID mixes.
The JSON also records the one-time cost (generation, feature extraction, metrics) for the paper.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fedbase.data import DATASETS, _raw, class_names
from fedbase.diffusion import Generator, fid_weights


@torch.no_grad()
def features(net, x01, device, batch=200):
    """Inception pool features of [0, 1] images of any size (grayscale is repeated to RGB)."""
    out = []
    for i in range(0, len(x01), batch):
        x = x01[i:i + batch].to(device)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        out.append(net((x * 255).round().to(torch.uint8)).double().cpu())
    return torch.cat(out)


def _sqrt_psd(m):
    w, v = torch.linalg.eigh(m)
    return (v * w.clamp_min(0).sqrt()) @ v.T


def fid(fr, fg):
    """Frechet distance between Gaussians fitted to two feature sets (float64)."""
    mr, mg = fr.mean(0), fg.mean(0)
    sr, sg = torch.cov(fr.T), torch.cov(fg.T)
    q = _sqrt_psd(sr)
    tr_covmean = torch.linalg.eigvalsh(q @ sg @ q).clamp_min(0).sqrt().sum()  # Tr((Sr Sg)^1/2)
    return float(((mr - mg) ** 2).sum() + sr.trace() + sg.trace() - 2 * tr_covmean)


def kid(fr, fg, rng, device, n_subsets=50, subset=1000):
    """Unbiased MMD^2 with the cubic polynomial kernel, averaged over random subsets."""
    d, m = fr.shape[1], min(subset, len(fr), len(fg))
    fr, fg = fr.to(device), fg.to(device)
    vals = []
    for _ in range(n_subsets):
        x = fr[torch.from_numpy(rng.choice(len(fr), m, replace=False)).to(device)]
        y = fg[torch.from_numpy(rng.choice(len(fg), m, replace=False)).to(device)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        off = m * (m - 1)
        vals.append(float((kxx.sum() - kxx.trace()) / off + (kyy.sum() - kyy.trace()) / off - 2 * kxy.mean()))
    return float(np.mean(vals)), float(np.std(vals))


def precision_recall(fr, fg, rng, device, k=3):
    """Improved precision/recall: k-NN balls around real (generated) features, equal sample sizes."""
    m = min(len(fr), len(fg))
    fr = fr[torch.from_numpy(rng.choice(len(fr), m, replace=False))].float().to(device)
    fg = fg[torch.from_numpy(rng.choice(len(fg), m, replace=False))].float().to(device)
    radius = lambda f: torch.cdist(f, f).kthvalue(k + 1, dim=1).values  # k + 1: each point is its own 0-NN
    rr, rg = radius(fr), radius(fg)
    dist = torch.cdist(fg, fr)  # (generated, real)
    return float((dist <= rr[None]).any(1).float().mean()), float((dist.T <= rg[None]).any(1).float().mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=list(DATASETS))
    p.add_argument('--ddpm-ckpt', default=None, help='default: ddpm/<dataset>.pt')
    p.add_argument('--legacy-sampler', default=None)
    p.add_argument('--ddim-steps', type=int, default=100, help='same steps as the FedDiffKD runs (E3: 100)')
    p.add_argument('--n-gen', type=int, default=None, help='generated images per class (default 1000; 500 if >10 classes)')
    p.add_argument('--max-real', type=int, default=5000, help='real images per class, at most')
    p.add_argument('--n-show', type=int, default=10, help='images per class kept for the sample figure')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--data-root', default='./data')
    p.add_argument('--out', default=None, help='default: fid/<dataset>.json (samples are saved next to it)')
    a = p.parse_args()

    from torchmetrics.image.fid import FrechetInceptionDistance

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng = np.random.default_rng(a.seed)
    meta = dict(DATASETS[a.dataset], name=a.dataset)
    meta.update(mean=[0.0] * meta['channels'], std=[1.0] * meta['channels'])  # keep images in [0, 1]
    K = meta['num_classes']
    n_gen = a.n_gen or (1000 if K <= 10 else 500)
    ckpt = a.ddpm_ckpt or f'ddpm/{a.dataset}.pt'
    gen = Generator(ckpt, meta, device, a.ddim_steps, a.legacy_sampler)
    net = FrechetInceptionDistance(feature=2048).to(device).inception.eval()
    features(net, torch.rand(2, 3, 32, 32), device)  # warm-up (weights download) outside the timers
    x, y = _raw(a.dataset, a.data_root, True)
    names = class_names(a.dataset, a.data_root)
    to_u8 = lambda t: (t[:a.n_show] * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()

    t_gen = t_feat = t_metric = 0.0
    rows, all_r, all_g, show_r, show_g = {}, [], [], [], []
    for c in range(K):
        idx = rng.permutation(np.flatnonzero(y == c))[:a.max_real]
        t0 = time.time()
        g = torch.cat([gen.sample(np.full(min(500, n_gen - i), c), rng, normalize=False).cpu()
                       for i in range(0, n_gen, 500)])
        t_gen += time.time() - t0
        t0 = time.time()
        fr, fg = features(net, x[torch.from_numpy(idx)], device), features(net, g, device)
        t_feat += time.time() - t0
        t0 = time.time()
        k_mean, k_std = kid(fr, fg, rng, device)
        prec, rec = precision_recall(fr, fg, rng, device)
        rows[c] = dict(fid=fid(fr, fg), kid=k_mean, kid_std=k_std, precision=prec, recall=rec,
                       n_real=int(len(idx)), n_gen=n_gen)
        t_metric += time.time() - t0
        all_r.append(fr.float())
        all_g.append(fg.float())
        show_r.append(to_u8(x[torch.from_numpy(idx[:a.n_show])]))
        show_g.append(to_u8(g))
        print(f'class {c:3d} {names[c][:22]:22s} FID={rows[c]["fid"]:7.2f}  KID={k_mean * 1e3:6.2f}e-3  '
              f'P={prec:.3f}  R={rec:.3f}', flush=True)

    t0 = time.time()
    overall = fid(torch.cat(all_r).double(), torch.cat(all_g).double())
    t_metric += time.time() - t0
    scores = {c: rows[c]['fid'] for c in range(K)}
    res = {
        'dataset': a.dataset, 'ddim_steps': a.ddim_steps, 'n_gen_per_class': n_gen, 'ddpm_ckpt': str(ckpt),
        'class_names': names,
        'fid_scores': scores,  # what run.py turns into weights
        'per_class': rows,
        'overall_fid': overall,
        'mean_class_fid': float(np.mean([r['fid'] for r in rows.values()])),
        'mean_kid': float(np.mean([r['kid'] for r in rows.values()])),
        'mean_precision': float(np.mean([r['precision'] for r in rows.values()])),
        'mean_recall': float(np.mean([r['recall'] for r in rows.values()])),
        'cost_s': {'generation': t_gen, 'features': t_feat, 'metrics': t_metric,
                   'total': t_gen + t_feat + t_metric},
        'gen_images_per_s': K * n_gen / t_gen,
        'weights_preview': {'linear_eq14': fid_weights(scores, K).tolist(),
                            'relative': fid_weights(scores, K, mode='relative').tolist()},
        'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu',
    }
    out = Path(a.out or f'fid/{a.dataset}.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    np.savez_compressed(out.with_name(f'{out.stem}_samples.npz'), real=np.stack(show_r), gen=np.stack(show_g),
                        class_names=np.array(names), ddim_steps=a.ddim_steps)

    lin = np.array(res['weights_preview']['linear_eq14'])
    print(f'\noverall FID {overall:.2f} | mean class FID {res["mean_class_fid"]:.2f} | '
          f'one-time cost {res["cost_s"]["total"] / 60:.1f} min ({res["gen_images_per_s"]:.0f} generated img/s) -> {out}')
    print('Eq. 14 weights (lo=25, span=50):', np.round(lin, 2).tolist())
    if np.ptp(lin) < 1e-6:
        print('[warning] every Eq. 14 weight is the same, so FID weighting would do nothing on this dataset with '
              'the paper thresholds. Use --fid-weighting relative (or other --fid-lo/--fid-span) in run.py, and '
              'report it.')


if __name__ == '__main__':
    main()

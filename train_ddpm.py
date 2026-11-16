"""
Train the server's class-conditional DDPM for one dataset (FedDiffKD, phase 2).

    python train_ddpm.py --dataset fmnist    --epochs 100
    python train_ddpm.py --dataset pathmnist --epochs 100
    python train_ddpm.py --dataset cifar100  --epochs 400
    python train_ddpm.py --dataset cifar10   --epochs 400   # optional: same pipeline for every dataset

Writes ddpm/<dataset>.pt (EMA weights, loaded by run.py and per_class_fid.py) and
ddpm/<dataset>_samples.png. Re-running the same command resumes from ddpm/<dataset>_latest.pt.

Like the paper's CIFAR-10 DDPM (linear betas 1e-4..0.02, T = 1000, epsilon prediction),
it is trained on the task's training set: the paper's "pretrained on the target
distribution" simulation assumption. Use --train-frac < 1 to train on a random subset only.
"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fedbase.data import DATASETS, DDPM_SOURCES, _raw, load_ddpm_source
from fedbase.diffusion import FORMAT, GEN_SIZE, Generator, build_unet, make_scheduler

FLIP = {'cifar10': True, 'cifar100': True, 'pathmnist': True, 'fmnist': False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=list(DATASETS))
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--base', type=int, default=128, help='U-Net base channels')
    p.add_argument('--ema', type=float, default=0.9999)
    p.add_argument('--timesteps', type=int, default=1000)
    p.add_argument('--train-frac', type=float, default=1.0)
    p.add_argument('--source', default=None, choices=['stl10'],
                   help='train on another dataset in the task label space (no client-domain images); '
                        'writes ddpm/<dataset>_from_<source>.pt')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--data-root', default='./data')
    p.add_argument('--out-dir', default='./ddpm')
    a = p.parse_args()

    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda')
    meta = DATASETS[a.dataset]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = a.dataset if a.source is None else f'{a.dataset}_from_{a.source}'
    if a.train_frac < 1:  # e.g. ddpm/cifar10_frac10.pt: never overwrite the full-data model
        name += f'_frac{round(a.train_frac * 100)}'
    final, latest = out / f'{name}.pt', out / f'{name}_latest.pt'

    if a.source is None:
        x, y = _raw(a.dataset, a.data_root, True)  # [0, 1], NCHW
        available = list(range(meta['num_classes']))
    else:
        target, _ = DDPM_SOURCES[a.source]
        if target != a.dataset:
            raise SystemExit(f'--source {a.source} provides {target} classes, not {a.dataset}')
        x, y, available = load_ddpm_source(a.source, a.data_root)
        print(f'Training on {a.source} (no {a.dataset} images); classes covered: {available}')
    if a.train_frac < 1:
        keep = np.random.default_rng(a.seed).choice(len(y), int(a.train_frac * len(y)), replace=False)
        x, y = x[torch.from_numpy(keep)], y[keep]
    if x.shape[-1] != GEN_SIZE:
        x = F.interpolate(x, size=GEN_SIZE, mode='bilinear', align_corners=False, antialias=True)
    x = (x * 2 - 1).to(device)
    y = torch.from_numpy(y).to(device)
    n = len(y)

    model = build_unet(meta['num_classes'], meta['channels'], a.base).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    sched = make_scheduler('ddpm', a.timesteps)
    start = 0
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt'])
        start = ck['epoch'] + 1
        print(f'[resume] epoch {start}')
    print(f'{name}: {n} images, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params')

    def ckpt(epoch):
        return {'format': FORMAT, 'dataset': a.dataset, 'source': a.source or a.dataset,
                'available_classes': available, 'num_classes': meta['num_classes'],
                'channels': meta['channels'], 'base': a.base, 'timesteps': a.timesteps,
                'beta_start': 1e-4, 'beta_end': 0.02, 'epoch': epoch, 'args': vars(a),
                'model': model.state_dict(), 'ema': ema.state_dict()}

    for epoch in range(start, a.epochs):
        t0, losses = time.time(), []
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n - a.batch_size + 1, a.batch_size):
            idx = perm[i:i + a.batch_size]
            x0, c = x[idx], y[idx]
            if FLIP[a.dataset]:
                flip = torch.rand(len(idx), device=device) < 0.5
                x0 = torch.where(flip.view(-1, 1, 1, 1), x0.flip(3), x0)
            noise = torch.randn_like(x0)
            t = torch.randint(0, a.timesteps, (len(idx),), device=device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(sched.add_noise(x0, noise, t), t, class_labels=c).sample
            loss = F.mse_loss(pred.float(), noise)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - a.ema)
            losses.append(loss.item())
        dt = time.time() - t0
        print(f'epoch {epoch + 1}/{a.epochs}  loss={np.mean(losses):.4f}  {dt:.0f}s/epoch  '
              f'ETA {dt * (a.epochs - epoch - 1) / 3600:.1f}h', flush=True)
        if (epoch + 1) % 10 == 0 or epoch == a.epochs - 1:
            torch.save({**ckpt(epoch), 'opt': opt.state_dict()}, latest)

    torch.save(ckpt(a.epochs - 1), final)
    latest.unlink(missing_ok=True)
    print(f'[done] {final}')

    # 10 samples per class (first 10 classes for CIFAR-100) as a sanity check
    from torchvision.utils import save_image
    meta_full = dict(meta, name=a.dataset, mean=[0.0] * meta['channels'], std=[1.0] * meta['channels'])
    gen = Generator(final, meta_full, device, steps=100)
    labels = np.repeat(np.array(available[:10]), 10)
    save_image(gen.sample(labels, np.random.default_rng(0), normalize=False), out / f'{name}_samples.png', nrow=10)


if __name__ == '__main__':
    main()

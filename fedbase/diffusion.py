"""
Class-conditional DDPM for FedDiffKD's server: model definition, DDIM sampling, the synthetic
image bank and checkpoint loading, shared by train_ddpm.py, per_class_fid.py and run.py.

Two checkpoint formats are accepted:
  * 'fedbase-ddpm'  written by train_ddpm.py (diffusers UNet2DModel), any dataset.
  * the original CIFAR-10 checkpoint used for E2/E3 (custom U-Net). Loading it needs the
    original ddim_sampler.py, passed as legacy_sampler=path.

Every dataset is generated at 32x32; 28x28 tasks (Fashion-MNIST, PathMNIST) are resized
after sampling. Images come out in [0, 1] and, if requested, normalized with the task's
mean/std so they can be fed straight to the classifier.

Randomness: sampling noise comes from a seed passed in by the caller (drawn from run.py's
checkpointed KD generator), so a resumed run generates the same images as an uninterrupted
one, and building a bank never disturbs the global torch RNG.
"""

import importlib.util
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fedbase.legacy_unet import is_legacy_checkpoint, load_legacy

GEN_SIZE = 32
FORMAT = 'fedbase-ddpm'


def build_unet(num_classes, channels, base=128):
    from diffusers import UNet2DModel
    return UNet2DModel(
        sample_size=GEN_SIZE, in_channels=channels, out_channels=channels, layers_per_block=2,
        block_out_channels=(base, base * 2, base * 2, base * 2),
        down_block_types=('DownBlock2D', 'AttnDownBlock2D', 'DownBlock2D', 'DownBlock2D'),
        up_block_types=('UpBlock2D', 'UpBlock2D', 'AttnUpBlock2D', 'UpBlock2D'),
        num_class_embeds=num_classes)


def make_scheduler(kind, timesteps=1000, beta_start=1e-4, beta_end=0.02):
    from diffusers import DDIMScheduler, DDPMScheduler
    cls = DDIMScheduler if kind == 'ddim' else DDPMScheduler
    return cls(num_train_timesteps=timesteps, beta_start=beta_start, beta_end=beta_end,
               beta_schedule='linear', clip_sample=True)


def _import_file(path):
    spec = importlib.util.spec_from_file_location('ddim_sampler', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Generator:
    """sample(labels, rng) -> (n, C, H, W) images for the task, on `device`."""

    def __init__(self, ckpt, meta, device, steps=100, legacy_sampler=None):
        self.meta, self.device, self.steps = meta, device, steps
        self.mean = torch.tensor(meta['mean'], device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(meta['std'], device=device).view(1, -1, 1, 1)
        self.pool, self.pool_seconds = None, 0.0
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        self.paper = None
        # classes the generator was trained on (a cross-domain DDPM, e.g. STL-10, may miss some); None = all
        self.available = ck.get('available_classes') if isinstance(ck, dict) else None
        if self.available is not None and len(self.available) == meta['num_classes']:
            self.available = None
        if is_legacy_checkpoint(ck):  # the paper's original CIFAR-10 DDPM (E2/E3)
            if (ck['config']['num_classes'], ck['config']['img_channels']) != (meta['num_classes'], meta['channels']):
                raise SystemExit(f'{ckpt} is the paper\'s CIFAR-10 DDPM, not a {meta["name"]} model')
            self.unet, cfg = load_legacy(ck, device)
            betas = torch.linspace(cfg['beta_start'], cfg['beta_end'], cfg['num_train_timesteps'], dtype=torch.float64)
            self.paper = torch.cumprod(1 - betas, 0).float().to(device)  # alphas_cumprod, as in its ddim_sampler
            self.legacy = None
        elif isinstance(ck, dict) and ck.get('format') == FORMAT:
            if (ck['num_classes'], ck['channels']) != (meta['num_classes'], meta['channels']):
                raise SystemExit(f'{ckpt} was trained for {ck["dataset"]}, not {meta["name"]}')
            self.unet = build_unet(ck['num_classes'], ck['channels'], ck['base']).to(device).eval()
            self.unet.load_state_dict(ck['ema'] if ck.get('ema') else ck['model'])
            self.sched = make_scheduler('ddim', ck['timesteps'], ck['beta_start'], ck['beta_end'])
            self.legacy = None
        else:
            if not legacy_sampler:
                raise SystemExit(f'{ckpt} is not a train_ddpm.py checkpoint. If it is the original CIFAR-10 '
                                 f'DDPM, pass --legacy-sampler path/to/ddim_sampler.py')
            del ck
            self.legacy = _import_file(legacy_sampler)
            self.unet, self.sched = self.legacy.load_ddpm_model(ckpt, device)

    @torch.no_grad()
    def _generate(self, labels, seed, batch=256):
        """Fresh DDIM samples in [0, 1] at the task's resolution, (n, C, H, W) on device."""
        labels = torch.as_tensor(labels, dtype=torch.long)
        C, size = self.meta['channels'], self.meta['size']
        out = torch.empty(len(labels), C, GEN_SIZE, GEN_SIZE, device=self.device)
        if self.paper is not None:  # exact copy of the paper's ddim_sampler: t = T-1, T-1-T/S, ..., eta = 0
            ac, T = self.paper, len(self.paper)
            seq = list(range(T - 1, -1, -(T // self.steps)))[:self.steps]
            g = torch.Generator(device=self.device).manual_seed(seed)
            for i in range(0, len(labels), batch):
                y = labels[i:i + batch].to(self.device)
                x = torch.randn(len(y), C, GEN_SIZE, GEN_SIZE, device=self.device, generator=g)
                for k, t in enumerate(seq):
                    a_t = ac[t]
                    a_prev = ac[seq[k + 1]] if k + 1 < len(seq) else torch.tensor(1.0, device=self.device)
                    eps = self.unet(x, torch.full((len(y),), t, device=self.device), y)
                    x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
                    x = a_prev.sqrt() * x0 + (1 - a_prev).clamp_min(0).sqrt() * eps
                out[i:i + len(y)] = (x.clamp(-1, 1) + 1) / 2
        elif self.legacy is not None:  # original sampler: one class at a time, as in fl_common
            with torch.random.fork_rng(devices=[self.device] if self.device.type == 'cuda' else []):
                torch.manual_seed(seed)
                for c in labels.unique().tolist():
                    mask = (labels == c).nonzero(as_tuple=True)[0]
                    imgs = self.legacy.ddim_generate(self.unet, self.sched, class_id=c, n_samples=len(mask),
                                                     num_steps=self.steps, eta=0.0, device=self.device,
                                                     batch_size=min(len(mask), 64))
                    out[mask.to(self.device)] = imgs.to(self.device)[:len(mask)]
        else:
            g = torch.Generator(device=self.device).manual_seed(seed)
            self.sched.set_timesteps(self.steps)
            for i in range(0, len(labels), batch):
                y = labels[i:i + batch].to(self.device)
                x = torch.randn(len(y), C, GEN_SIZE, GEN_SIZE, device=self.device, generator=g)
                for t in self.sched.timesteps:
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                        eps = self.unet(x, t, class_labels=y).sample
                    x = self.sched.step(eps.float(), t, x, eta=0.0).prev_sample
                out[i:i + len(y)] = (x.clamp(-1, 1) + 1) / 2
        if size != GEN_SIZE:
            out = F.interpolate(out, size=size, mode='bilinear', align_corners=False, antialias=True)
        return out.clamp(0, 1)

    def build_pool(self, total, cache_path, seed=0):
        """
        Generate a fixed bank of `total` images (total // K per class) once and cache it as uint8.
        One bank is built at a time per folder (a lock file), so parallel runs neither build the same
        bank twice nor run out of GPU memory building different ones at once; the others wait.
        Afterwards the U-Net is freed: KD batches are drawn from the bank. Returns build seconds.
        """
        K = self.meta['num_classes']
        per_class = max(1, total // K)
        cache = Path(cache_path)
        lock = cache.parent / '_pool_build.lock'
        cache.parent.mkdir(parents=True, exist_ok=True)
        while not cache.exists():
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                try:
                    if time.time() - lock.stat().st_mtime > 6 * 3600:  # the builder died: take over
                        lock.unlink()
                        continue
                except FileNotFoundError:
                    continue
                print(f'[pool] another run is building a synthetic bank; waiting for {cache.name}', flush=True)
                time.sleep(30)
                continue
            try:
                if cache.exists():  # finished by another run while we waited for the lock
                    break
                t0 = time.time()
                y = torch.arange(K).repeat_interleave(per_class)
                xs, chunk = [], 2560
                for i in range(0, len(y), chunk):
                    x = self._generate(y[i:i + chunk], seed=seed * 1_000_003 + i)
                    xs.append((x * 255).round().to(torch.uint8).cpu())
                    print(f'[pool] {min(i + chunk, len(y))}/{len(y)} images', flush=True)
                tmp = cache.with_suffix(f'.{os.getpid()}.tmp')
                torch.save({'x': torch.cat(xs), 'y': y, 'per_class': per_class, 'steps': self.steps,
                            'seconds': time.time() - t0}, tmp)
                os.replace(tmp, cache)
            finally:
                lock.unlink(missing_ok=True)
        d = torch.load(cache, weights_only=False)
        self.pool, self.pool_seconds = (d['x'], d['y'], d['per_class']), float(d['seconds'])
        print(f'[pool] {len(d["y"])} synthetic images ({d["per_class"]}/class, {d["steps"]} DDIM steps); '
              f'one-time build {self.pool_seconds / 60:.1f} min')
        self.unet = None
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        return self.pool_seconds

    def sample(self, labels, rng, normalize=True):
        """Images for the given labels: draws from the bank if one is built, else fresh DDIM samples."""
        labels = np.asarray(labels)
        if self.pool is None:
            x = self._generate(labels, seed=int(rng.integers(2 ** 62)))
        else:
            px, _, per_class = self.pool
            idx = labels * per_class + rng.integers(0, per_class, len(labels))
            x = px[torch.from_numpy(idx)].to(self.device).float() / 255
        return (x - self.mean) / self.std if normalize else x


def fid_weights(scores, num_classes, lo=25.0, span=50.0, floor=0.1, mode='linear'):
    """
    Per-class quality weights from per-class FID.
      linear    paper Eq. 14: w_c = clip(1 - (FID_c - lo) / span, floor, 1). The thresholds are absolute
                and were tuned on CIFAR-10, so on another dataset all weights can collapse to 1 or to floor.
      relative  w_c = max(floor, min_c FID_c / FID_c): the best class gets 1. Scale-free, no thresholds.
    """
    f = np.array([scores[c] for c in range(num_classes)], dtype=np.float64)
    if mode == 'relative':
        return np.maximum(floor, f.min() / f)
    return np.clip(1.0 - (f - lo) / span, floor, 1.0)

"""
Revision experiments. Wraps run.py WITHOUT changing it, so the runs behind the paper stay reproducible.

  --variant uniform_teacher  FedDiffKD, but every client counts equally in the teacher. Bank, class sampling,
                             budget and temperature are unchanged, so only the class weighting is removed.
  --variant real_bank        FedDiffKD, but the bank holds the 50,000 real CIFAR-10 training images
                             (5,000 per class) instead of synthetic ones. An oracle, not a usable method.
  --variant extra_seeds      run.py as it is (used for new seeds).
All other arguments go to run.py. Results: results_revision/<variant>/...
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import run
from fedbase.data import _raw

VARIANTS = ('uniform_teacher', 'real_bank', 'extra_seeds')


def uniform_counts(counts):
    """Same class totals (so identical class sampling), but equal shares: a_k,c = 1/n for every client."""
    counts = np.asarray(counts, dtype=np.float64)
    return np.tile(counts.sum(0) / len(counts), (len(counts), 1))


def real_pool(self, total, cache_path, seed=0):
    x, y = _raw('cifar10', './data', True)
    order = np.argsort(y, kind='stable')  # sample() expects images grouped by class
    per_class = int(np.bincount(y).min())
    assert per_class * 10 == len(y) == total, 'the real bank must match the synthetic bank in size'
    self.pool = ((x[torch.from_numpy(order)] * 255).round().to(torch.uint8), torch.from_numpy(y[order]), per_class)
    self.pool_seconds, self.unet = 0.0, None
    torch.cuda.empty_cache()
    print(f'[pool] REAL CIFAR-10 bank: {len(y)} images')
    return 0.0


def main():
    argv = sys.argv[1:]
    i = argv.index('--variant')
    variant = argv[i + 1]
    argv = argv[:i] + argv[i + 2:]
    assert variant in VARIANTS, VARIANTS
    if '--out-dir' not in argv:
        argv += ['--out-dir', f'./results_revision/{variant}']
    if variant == 'uniform_teacher':
        orig = run.feddiffkd_distill
        run.feddiffkd_distill = lambda s, t, counts, *a, **k: orig(s, t, uniform_counts(counts), *a, **k)
    elif variant == 'real_bank':
        run.Generator.build_pool = real_pool
    out = run.run_dir(run.parse_args(argv))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'variant.json').write_text(json.dumps({'variant': variant}))
    run.main(argv)


if __name__ == '__main__':
    main()

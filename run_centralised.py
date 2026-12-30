"""Centralised upper bound: the same ResNet-18 trained on the pooled CIFAR-10 training set. Same local SGD
settings as the clients (batch 50, lr 0.1, weight decay 1e-3, clipping, no momentum, no augmentation); the
learning rate decays by the same total factor (0.998^1000) over the epochs. Final = mean of last 10 epochs."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from fedbase.algorithms import local_update
from fedbase.data import load_dataset
from fedbase.metrics import evaluate
from fedbase.models import create_resnet18
from run import set_seed

p = argparse.ArgumentParser()
p.add_argument('--seed', type=int, default=42)
p.add_argument('--epochs', type=int, default=100)
p.add_argument('--out-dir', default='results_revision/centralised')
a = p.parse_args()
out = Path(a.out_dir) / f's{a.seed}'
if (out / 'summary.json').exists():
    raise SystemExit(0)
out.mkdir(parents=True, exist_ok=True)
set_seed(a.seed)
torch.backends.cudnn.benchmark = True
x, y, tx, ty, _ = load_dataset('cifar10')
x, y = x.cuda(), torch.from_numpy(y).cuda()
m = create_resnet18(10, 3).cuda()
cfg = SimpleNamespace(momentum=0.0, weight_decay=1e-3, local_epochs=1, batch_size=50, grad_clip_norm=10.0)
hist, t0 = [], time.time()
for e in range(a.epochs):
    lr = 0.1 * 0.998 ** (1000 * e / a.epochs)
    _, ls, c, n = local_update(m, x, y, lr, cfg, True)
    r = evaluate(m, tx, ty, 10, torch.device('cuda'))
    hist.append(dict(epoch=e, lr=lr, train_acc=c / n, accuracy=r['accuracy'], test_loss=r['test_loss']))
    pd.DataFrame(hist).to_csv(out / 'history.csv', index=False)
    print(hist[-1], f'{(time.time() - t0) / (e + 1):.0f}s/epoch', flush=True)
acc = np.array([h['accuracy'] for h in hist])
(out / 'summary.json').write_text(json.dumps(dict(seed=a.seed, epochs=a.epochs, final_acc=float(acc[-10:].mean()),
                                                  best_acc=float(acc.max()), wall_time_h=(time.time() - t0) / 3600)))

"""Shared loading + naming for aggregate.py and plots.py."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Fixed method -> name/color/marker so every figure in the paper uses the same identity.
# FedDiffKD rows are reserved: drop its runs into results/ with these method names and they
# appear in every table and plot automatically.
METHODS = {
    'fedavg':          ('FedAvg',            '#eb6834', 'o'),
    'fedprox':         ('FedProx',           '#1baf7a', 's'),
    'scaffold':        ('SCAFFOLD',          '#eda100', '^'),
    'fednova':         ('FedNova',           '#e87ba4', 'D'),
    'feddf':           ('FedDF',             '#008300', 'v'),
    # display names follow the paper: FedDiffKD = final configuration (no FID weighting, 250-step bank);
    # -S100 = same with a 100-step bank; -FID = 100-step bank + FID class-sampling weights (Eq. 14)
    'feddiffkd_nofid': ('FedDiffKD-S100',    '#4a3aa7', 'P'),
    'feddiffkd':       ('FedDiffKD-FID',     '#2a78d6', '*'),
    'feddiffkd_scaffold': ('FedDiffKD-FID + SCAFFOLD', '#0d366b', 'X'),
    'feddiffkd_final': ('FedDiffKD',         '#d03b3b', 'H'),
    'fedftg':          ('FedFTG',            '#7f7f7f', 'd'),
}
DATASETS = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100', 'fmnist': 'Fashion-MNIST', 'pathmnist': 'PathMNIST'}
PARTITIONS = {'dir0.3': 'Dir(0.3)', 'dir0.5': 'Dir(0.5)', 'dir0.6': 'Dir(0.6)', 'dir1.0': 'Dir(1.0)',
              'iid': 'IID'}  # most -> least skewed
TARGETS = {  # accuracy thresholds for the rounds-to-target analysis
    'cifar10': [0.70, 0.80], 'cifar100': [0.40, 0.50],
    'fmnist': [0.85, 0.90], 'pathmnist': [0.80, 0.85],
}


def ordered(values, order):
    return [v for v in order if v in set(values)]


def load_runs(results_dir='results'):
    """One row per finished run (summary.json) + its history DataFrame and run dir."""
    rows, hist = [], {}
    for f in Path(results_dir).glob('*/*/*/s*/summary.json'):
        s = json.loads(f.read_text())
        key = (s['dataset'], s['partition'], s['method'], s['seed'])
        rows.append(s)
        h = pd.read_csv(f.parent / 'history.csv')
        hist[key] = h
        s['_dir'] = str(f.parent)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f'No finished runs under {results_dir}/')
    return df, hist


def rounds_to_target(h, target):
    hit = h.loc[h.accuracy >= target, 'round']
    return float(hit.iloc[0]) if len(hit) else np.nan


def mean_curve(hist, dataset, partition, method, metric):
    """Average all seeds of one config over the rounds they were all evaluated at -> rounds, mean, std, n.
    (FedAvg seed 42 on CIFAR-10 was evaluated every 10 rounds, all other runs every 5.)"""
    hs = [h for (d, p, m, _), h in hist.items() if (d, p, m) == (dataset, partition, method)]
    hs = [h for h in hs if metric in h.columns]  # runs started before a metric existed lack its column
    if not hs:
        return None
    x = pd.concat([h.set_index('round')[metric].astype(float) for h in hs], axis=1, join='inner').sort_index()
    rounds, vals = x.index.values, x.values.T
    return rounds, np.nanmean(vals, 0), np.nanstd(vals, 0), len(hs)

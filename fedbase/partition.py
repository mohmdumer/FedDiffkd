"""
Client partitioning: IID and per-class Dirichlet(alpha).

dirichlet_split() is a byte-for-byte copy of methodology/fl_common.py so that,
for CIFAR-10, every baseline sees exactly the same client split as FedDiffKD
for a given (alpha, seed). Do not change its RNG usage.
"""

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


def dirichlet_split(labels, n_clients, alpha, seed):
    rng = np.random.default_rng(seed)
    n_classes = len(np.unique(labels))
    class_idx = defaultdict(list)
    for i, l in enumerate(labels):
        class_idx[l].append(i)

    client_idx = defaultdict(list)
    for c in range(n_classes):
        ci = list(class_idx[c])
        props = rng.dirichlet([alpha] * n_clients)
        spc = (props * len(ci)).astype(int)
        diff = len(ci) - spc.sum()
        for j in range(abs(diff)):
            spc[j % n_clients] += 1 if diff > 0 else -1
        rng.shuffle(ci)
        s = 0
        for cid, n in enumerate(spc):
            n = max(0, n)
            client_idx[cid].extend(ci[s:s + n])
            s += n
    return {cid: client_idx[cid] for cid in range(n_clients)}


def iid_split(labels, n_clients, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(labels))
    return {cid: part.tolist() for cid, part in enumerate(np.array_split(perm, n_clients))}


def partition_tag(partition, alpha):
    return 'iid' if partition == 'iid' else f'dir{alpha}'


def get_partition(labels, n_clients, partition, alpha, seed, dataset, cache_dir='partitions'):
    """Build (or load the cached) partition so every method uses identical splits."""
    path = Path(cache_dir) / f'{dataset}_{partition_tag(partition, alpha)}_n{n_clients}_s{seed}.json'
    if path.exists():
        with open(path) as f:
            return {int(k): v for k, v in json.load(f).items()}
    if partition == 'iid':
        idx = iid_split(labels, n_clients, seed)
    else:
        idx = dirichlet_split(labels, n_clients, alpha, seed)
    idx = {int(k): [int(i) for i in v] for k, v in idx.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')  # atomic write: parallel runs may build the same split
    with open(tmp, 'w') as f:
        json.dump(idx, f)
    os.replace(tmp, path)
    return idx


def class_matrix(client_idx, labels, n_clients, n_classes):
    """(n_clients, n_classes) count matrix: the full picture of the label skew."""
    labels = np.asarray(labels)
    m = np.zeros((n_clients, n_classes), dtype=np.int64)
    for cid in range(n_clients):
        idx = client_idx.get(cid, [])
        if idx:
            cls, cnt = np.unique(labels[idx], return_counts=True)
            m[cid, cls] = cnt
    return m

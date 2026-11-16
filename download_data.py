"""
Download every dataset once, before any long run (so parallel runs never race to download):
the four task datasets and FedDF's public proxies (MNIST, BloodMNIST).

    python download_data.py

CIFAR-100 comes from the Hugging Face mirror when the official server is unreachable or slow.
PathMNIST/BloodMNIST come from Zenodo, which can be slow (minutes); re-run after a failure to resume.
"""

import time

from fedbase.data import DATASETS, _raw, load_dataset

if __name__ == '__main__':
    for name in [*DATASETS, 'mnist', 'bloodmnist']:
        t0 = time.time()
        if name in DATASETS:
            tr_x, tr_y, te_x, te_y, _ = load_dataset(name, './data')
            info = f'train {tuple(tr_x.shape)}, test {tuple(te_x.shape)}, {len(set(tr_y.tolist()))} classes'
        else:
            x, y = _raw(name, './data', True)
            info = f'train {tuple(x.shape)} (FedDF proxy)'
        print(f'ok  {name:10s} {info}  ({time.time() - t0:.0f}s)', flush=True)

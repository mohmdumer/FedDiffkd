"""
Dataset loading for CIFAR-10, CIFAR-100, Fashion-MNIST and MedMNIST (PathMNIST by default).

Everything is returned as normalized float tensors (N, C, H, W) kept in CPU memory,
plus int64 numpy label arrays. No augmentation is applied, matching the original
E1/E2/E3 scripts so baseline numbers stay comparable with FedDiffKD.

CIFAR-10 uses the exact normalization constants from methodology/fl_common.py.
"""

import os
from pathlib import Path

import numpy as np
import torch

# name -> static metadata. 'proxy' is the unlabeled public dataset FedDF distills on;
# it is a *different* dataset from the clients' task, as in the original FedDF paper.
DATASETS = {
    'cifar10':   dict(num_classes=10,  channels=3, size=32, proxy='cifar100'),
    'cifar100':  dict(num_classes=100, channels=3, size=32, proxy='cifar10'),
    'fmnist':    dict(num_classes=10,  channels=1, size=28, proxy='mnist'),
    'pathmnist': dict(num_classes=9,   channels=3, size=28, proxy='bloodmnist'),
}

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

# Datasets reachable as a FedDF proxy but never used as a task.
_MEDMNIST = {'pathmnist', 'bloodmnist', 'dermamnist', 'octmnist', 'organamnist'}

# Same images, order and fine labels as the official CIFAR-100 release; used when the official server
# (www.cs.toronto.edu) is too slow, which it is from some networks.
HF_CIFAR100 = 'https://huggingface.co/datasets/uoft-cs/cifar100/resolve/main/cifar100/{split}-00000-of-00001.parquet'
CIFAR100_CLASSES = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle', 'bicycle', 'bottle', 'bowl', 'boy',
    'bridge', 'bus', 'butterfly', 'camel', 'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
    'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur', 'dolphin', 'elephant', 'flatfish',
    'forest', 'fox', 'girl', 'hamster', 'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
    'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse', 'mushroom', 'oak_tree', 'orange',
    'orchid', 'otter', 'palm_tree', 'pear', 'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
    'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose', 'sea', 'seal', 'shark', 'shrew', 'skunk',
    'skyscraper', 'snail', 'snake', 'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table', 'tank',
    'telephone', 'television', 'tiger', 'tractor', 'train', 'trout', 'tulip', 'turtle', 'wardrobe', 'whale',
    'willow_tree', 'wolf', 'woman', 'worm']


def _cifar100_hf(root, train):
    """CIFAR-100 (uint8 NHWC images, fine labels) from the Hugging Face mirror, cached in <root>/cifar100_hf/."""
    split = 'train' if train else 'test'
    cache = Path(root) / 'cifar100_hf' / f'{split}.npz'
    if not cache.exists():
        import io
        import urllib.request

        import pandas as pd
        from PIL import Image
        cache.parent.mkdir(parents=True, exist_ok=True)
        pq = cache.with_suffix('.parquet')
        if not pq.exists():
            print(f'Downloading CIFAR-100 {split} split from the Hugging Face mirror ...', flush=True)
            part = pq.with_name(f'{split}.{os.getpid()}.part')
            urllib.request.urlretrieve(HF_CIFAR100.format(split=split), part)
            os.replace(part, pq)
        df = pd.read_parquet(pq)
        x = np.stack([np.array(Image.open(io.BytesIO(im['bytes'])).convert('RGB')) for im in df['img']])
        y = df['fine_label'].to_numpy(np.int64)
        tmp = cache.with_name(f'{split}.{os.getpid()}.tmp.npz')
        np.savez(tmp, x=x, y=y)
        os.replace(tmp, cache)
    d = np.load(cache)
    return d['x'], d['y']


def _to_float(arr):
    """uint8 (N,H,W) or (N,H,W,C) -> float tensor (N,C,H,W) in [0, 1]."""
    arr = np.asarray(arr)
    if arr.ndim == 3:
        arr = arr[..., None]
    return torch.from_numpy(arr.astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()


def _raw(name, root, train):
    """Return (float images in [0,1] NCHW, int64 labels) for one split."""
    from torchvision import datasets as tvd

    if name == 'cifar10':
        ds = tvd.CIFAR10(root=root, train=train, download=True)
        return _to_float(ds.data), np.array(ds.targets, dtype=np.int64)
    if name == 'cifar100':
        try:  # official files, if already downloaded
            ds = tvd.CIFAR100(root=root, train=train, download=False)
            return _to_float(ds.data), np.array(ds.targets, dtype=np.int64)
        except RuntimeError:
            x, y = _cifar100_hf(root, train)
            return _to_float(x), y
    if name == 'fmnist':
        ds = tvd.FashionMNIST(root=root, train=train, download=True)
        return _to_float(ds.data.numpy()), ds.targets.numpy().astype(np.int64)
    if name == 'mnist':
        ds = tvd.MNIST(root=root, train=train, download=True)
        return _to_float(ds.data.numpy()), ds.targets.numpy().astype(np.int64)
    if name in _MEDMNIST:
        import os
        import medmnist
        from medmnist import INFO
        os.makedirs(root, exist_ok=True)
        cls = getattr(medmnist, INFO[name]['python_class'])
        ds = cls(split='train' if train else 'test', download=True, root=root)
        return _to_float(ds.imgs), ds.labels.reshape(-1).astype(np.int64)
    raise ValueError(f'Unknown dataset: {name}')


def _stats(name, x):
    if name == 'cifar10':
        return CIFAR10_MEAN, CIFAR10_STD
    mean = x.mean(dim=(0, 2, 3)).tolist()
    std = x.std(dim=(0, 2, 3)).tolist()
    return tuple(mean), tuple(std)


def _normalize(x, mean, std):
    m = torch.tensor(mean).view(1, -1, 1, 1)
    s = torch.tensor(std).view(1, -1, 1, 1)
    return (x - m) / s


def load_dataset(name, root='./data'):
    """Return train_x, train_y, test_x, test_y, meta (meta includes mean/std)."""
    if name not in DATASETS:
        raise ValueError(f'dataset must be one of {list(DATASETS)}')
    tr_x, tr_y = _raw(name, root, True)
    te_x, te_y = _raw(name, root, False)
    mean, std = _stats(name, tr_x)
    meta = dict(DATASETS[name], name=name, mean=mean, std=std)
    return _normalize(tr_x, mean, std), tr_y, _normalize(te_x, mean, std), te_y, meta


# ── Cross-domain DDPM source: STL-10 (ImageNet images, disjoint from CIFAR) in CIFAR-10's label space ──
HF_STL10 = 'https://huggingface.co/datasets/tanganke/stl10/resolve/main/data/{split}-00000-of-00001.parquet'
# STL-10 label -> CIFAR-10 label. STL-10 has no frog (CIFAR-10 class 6); its monkey class is dropped.
STL10_TO_CIFAR10 = {0: 0, 1: 2, 2: 1, 3: 3, 4: 4, 5: 5, 6: 7, 8: 8, 9: 9}
DDPM_SOURCES = {'stl10': ('cifar10', sorted(STL10_TO_CIFAR10.values()))}  # source -> (target task, classes covered)


def load_ddpm_source(source, root='./data'):
    """
    Images for training the server DDPM on a dataset other than the clients': (x [0,1] NCHW at 32x32,
    labels in the target task's label space, classes covered). Labelled STL-10 train + test, 13k images
    downsampled from 96x96; cached in <root>/stl10_hf/.
    """
    if source != 'stl10':
        raise ValueError(f'Unknown DDPM source: {source}')
    cache = Path(root) / 'stl10_hf' / 'stl10_as_cifar10_32px.npz'
    if not cache.exists():
        import io
        import urllib.request

        import pandas as pd
        from PIL import Image
        cache.parent.mkdir(parents=True, exist_ok=True)
        xs, ys = [], []
        for split in ('train', 'test'):
            pq = cache.with_name(f'{split}.parquet')
            if not pq.exists():
                print(f'Downloading STL-10 {split} split from the Hugging Face mirror ...', flush=True)
                part = pq.with_name(f'{split}.{os.getpid()}.part')
                urllib.request.urlretrieve(HF_STL10.format(split=split), part)
                os.replace(part, pq)
            df = pd.read_parquet(pq)
            for im, lab in zip(df['image'], df['label']):
                if int(lab) in STL10_TO_CIFAR10:
                    img = Image.open(io.BytesIO(im['bytes'])).convert('RGB').resize((32, 32), Image.LANCZOS)
                    xs.append(np.array(img))
                    ys.append(STL10_TO_CIFAR10[int(lab)])
        tmp = cache.with_name(f'stl10.{os.getpid()}.tmp.npz')
        np.savez(tmp, x=np.stack(xs), y=np.array(ys, dtype=np.int64))
        os.replace(tmp, cache)
    d = np.load(cache)
    return _to_float(d['x']), d['y'], DDPM_SOURCES[source][1]


def class_names(name, root='./data'):
    """Human-readable class names, for figures."""
    fixed = {
        'cifar10': ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'],
        'fmnist': ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag',
                   'Ankle boot'],
    }
    if name in fixed:
        return fixed[name]
    if name == 'cifar100':
        return CIFAR100_CLASSES
    if name in _MEDMNIST:
        from medmnist import INFO
        labels = INFO[name]['label']
        return [labels[str(i)] for i in range(len(labels))]
    raise ValueError(f'Unknown dataset: {name}')


def load_proxy(meta, root='./data', proxy=None, max_samples=None, seed=0):
    """
    Unlabeled public data for FedDF, reshaped to the task's channels/size and
    normalized with the *task's* statistics (the model expects that input scale).
    """
    proxy = proxy or meta['proxy']
    x, _ = _raw(proxy, root, True)
    if x.shape[1] != meta['channels']:
        x = x.mean(dim=1, keepdim=True) if meta['channels'] == 1 else x.repeat(1, meta['channels'], 1, 1)
    if x.shape[-1] != meta['size']:
        x = torch.nn.functional.interpolate(x, size=meta['size'], mode='bilinear', align_corners=False)
    if max_samples and len(x) > max_samples:
        idx = np.random.default_rng(seed).choice(len(x), max_samples, replace=False)
        x = x[torch.from_numpy(idx)]
    return _normalize(x, meta['mean'], meta['std'])

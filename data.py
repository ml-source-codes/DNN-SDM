"""
sdm/data.py
-----------
Image dataset loaders.

All datasets are downloaded on first use and cached under /tmp/<name>.
Returns CPU tensors (X_tr, y_tr, X_te, y_te); GPU transfer happens
inside the training loop via DataLoader with pin_memory.

"""
import os
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader


# ── Generic collector ─────────────────────────────────────────────────────────

def _collect(dataset) -> tuple:
    """Load a torchvision dataset into CPU tensors in a single pass."""
    loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=0)
    Xs, ys = [], []
    for xb, yb in loader:
        Xs.append(xb)
        ys.append(yb)
    return torch.cat(Xs), torch.cat(ys).long()


# ── Per-dataset loaders ───────────────────────────────────────────────────────

def load_image_dataset(name: str) -> tuple:
    """
    Load an image dataset as CPU tensors.

    Parameters
    ----------
    name : one of IMAGE_DATASETS (see config.py)

    Returns
    -------
    X_tr, y_tr, X_te, y_te : CPU float/long tensors
    """
    root = f'/tmp/{name}'

    if name == 'cifar10':
        tfm = T.Compose([
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465),
                        (0.2023, 0.1994, 0.2010))])
        tr = torchvision.datasets.CIFAR10(root, True,  download=True, transform=tfm)
        te = torchvision.datasets.CIFAR10(root, False, download=True, transform=tfm)

    elif name == 'fashion_mnist':
        tfm = T.Compose([
            T.Grayscale(num_output_channels=3), T.Pad(2), T.ToTensor(),
            T.Normalize((0.2860,)*3, (0.3530,)*3)])
        tr = torchvision.datasets.FashionMNIST(
            root=root, train=True,  download=True, transform=tfm)
        te = torchvision.datasets.FashionMNIST(
            root=root, train=False, download=True, transform=tfm)

    elif name == 'cifar100':
        tfm = T.Compose([
            T.ToTensor(),
            T.Normalize((0.5071, 0.4867, 0.4408),
                        (0.2675, 0.2565, 0.2761))])
        tr = torchvision.datasets.CIFAR100(root, True,  download=True, transform=tfm)
        te = torchvision.datasets.CIFAR100(root, False, download=True, transform=tfm)

    else:
        raise ValueError(f'Unknown dataset: {name!r}')

    X_tr, y_tr = _collect(tr)
    X_te, y_te = _collect(te)
    print(f'  {name}: train={tuple(X_tr.shape)}  test={tuple(X_te.shape)}')
    return X_tr, y_tr, X_te, y_te


def corrupt_labels(y: torch.Tensor, p: float, C: int, seed: int) -> torch.Tensor:
    """
    Symmetric uniform label noise: each label is independently replaced
    by a uniform draw over the other C-1 classes with probability p.

    Parameters
    ----------
    y    : (N,) long tensor — original labels in {0, ..., C-1}
    p    : noise rate in [0, 1)
    C    : number of classes
    seed : RNG seed for reproducibility

    Returns
    -------
    y_noisy : (N,) long tensor with noisy labels
    """
    import numpy as np
    rng   = np.random.RandomState(seed)
    y_np  = y.numpy().copy()
    N     = len(y_np)
    flip  = rng.rand(N) < p
    alts  = rng.randint(0, C - 1, size=N)
    # shift alternatives that equal the true label to avoid identity flip
    alts  = np.where(alts >= y_np, alts + 1, alts) % C
    y_np[flip] = alts[flip]
    return torch.tensor(y_np, dtype=torch.long)

"""
sdm/utils.py
------------
Reproducibility helpers and data-driven bandwidth estimation.
"""
import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_sigma_base(X: torch.Tensor, y: torch.Tensor) -> float:
    """
    Data-driven RBF bandwidth: median within-class pairwise L2 distance.

    Uses random pairs (up to 200 per class) so cost is O(N) regardless
    of dataset size.  For image data, pass L2-normalised flattened pixels
    (same feature space as build_W_batch); for tabular data, pass the
    z-scored feature vectors directly.

    Parameters
    ----------
    X : (N, d) CPU float tensor — feature vectors in the W-construction space
    y : (N,)   long tensor      — class labels in {0, ..., C-1}

    Returns
    -------
    sigma_base : float — median within-class L2 distance (used as RBF sigma)
    """
    X = X.float()
    dists = []
    for c in y.unique():
        Xc = X[y == c]
        if len(Xc) < 2:
            continue
        n    = min(len(Xc), 200)
        Xc   = Xc[torch.randperm(len(Xc))[:n]]
        half = n // 2
        sq   = ((Xc[:half] - Xc[half:2 * half]) ** 2).sum(-1)
        dists.append(sq)

    # fallback: too few within-class pairs
    if not dists or sum(len(d) for d in dists) < 10:
        Xs    = X[torch.randperm(len(X))[:200]]
        dists = [((Xs[:100] - Xs[100:]) ** 2).sum(-1)]

    return float(torch.cat(dists).median().item() ** 0.5)

"""
sdm/losses.py
-------------
Graph construction and SDM regularisation loss.

SDM loss (Mukhamediya & Zollanvari, 2025):

    L_SDM = sum_{i≠j} W_ij (1 - S_ij * cos(h_i, h_j))  /  |{i≠j}|

where
    W_ij = exp(-||x_i - x_j||^2 / (2 sigma^2))   RBF affinity
    S_ij = 1 if y_i == y_j,  -1/(C-1) otherwise   simplex sign matrix
    h_i  = L2-normalised embedding of x_i

The simplex target S_ij = -1/(C-1) for dissimilar pairs encodes the
ETF geometry: class centroids separated by the same angle arccos(-1/(C-1)).
"""
import torch
import torch.nn.functional as F


# ── Graph construction ────────────────────────────────────────────────────────

def build_W_batch(X: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Per-batch RBF affinity matrix.

    Parameters
    ----------
    X     : (B, d) L2-normalised feature vectors (already on target device)
    sigma : RBF bandwidth

    Returns
    -------
    W : (B, B) symmetric affinity matrix with zero diagonal
    """
    sq = ((X[:, None] - X[None, :]) ** 2).sum(-1)
    W  = torch.exp(-sq / (2 * sigma ** 2))
    W.fill_diagonal_(0.)
    return W


def build_S(y: torch.Tensor, C: int) -> torch.Tensor:
    """
    Simplex sign matrix.

    S_ij =  1          if y_i == y_j   (similarity)
          = -1/(C-1)   otherwise       (dissimilarity, ETF target)

    Parameters
    ----------
    y : (B,) long tensor of class labels
    C : number of classes

    Returns
    -------
    S : (B, B) float tensor
    """
    same = (y[:, None] == y[None, :]).float()
    return same + (1.0 - same) * (-1.0 / (C - 1))


# ── Losses ────────────────────────────────────────────────────────────────────

def l_sup(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Standard cross-entropy classification loss."""
    return F.cross_entropy(logits, y)


def l_sdm(h: torch.Tensor,
           W: torch.Tensor,
           S: torch.Tensor) -> torch.Tensor:
    """
    SDM regularisation loss on L2-normalised embeddings.

    L_SDM = mean_{i≠j} [ W_ij * (1 - S_ij * <h_i, h_j>) ]

    Parameters
    ----------
    h : (B, d) raw (un-normalised) embeddings from the encoder
    W : (B, B) affinity matrix (from build_W_batch)
    S : (B, B) sign matrix     (from build_S)

    Returns
    -------
    scalar loss value
    """
    h_n  = F.normalize(h, dim=-1)           # (B, d) unit vectors
    cos  = h_n @ h_n.T                      # (B, B) cosine similarities
    mask = 1.0 - torch.eye(len(h), device=h.device)
    return (W * (1.0 - S * cos) * mask).sum() / mask.sum()

"""
sdm/trainer.py
--------------
Training, evaluation, and hyperparameter tuning for image experiments.

train_image       : train one model (Baseline or +SDM) from scratch
evaluate_full     : batched accuracy on a held-out set
ncc_accuracy      : Nearest-Centroid Classifier on L2-normalised embeddings
tune_lambda_image : two-stage hyperparameter search (lr → lam_s x sigma_w)
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedShuffleSplit

from config  import DEVICE, IMAGE_CFGS, LR_GRID, LAMBDA_GRID, SIGMA_GRID, VAL_FRAC
from losses  import build_W_batch, build_S, l_sup, l_sdm
from models  import build_model
from utils   import set_seed, compute_sigma_base


# ── Training ──────────────────────────────────────────────────────────────────

def train_image(
    X_tr:     torch.Tensor,
    y_tr:     torch.Tensor,
    ds_name:  str,
    lam_s:    float,
    seed:     int,
    epochs:   int  = None,
    lr:       float = 1e-3,
    sigma_w:  float = 1.0,
    # robustness: optionally build W/S from clean data while training on noisy
    X_for_graph: torch.Tensor = None,
    y_for_graph: torch.Tensor = None,
) -> torch.nn.Module:
    """
    Train one image model and return it.

    For label-noise robustness, pass:
        X_tr, y_tr  = noisy training data  (model trains on these)
        y_for_graph = clean labels          (S is built from these)

    For input-noise robustness, pass:
        X_tr        = noisy inputs          (model trains on these)
        X_for_graph = clean inputs          (W is built from these)

    When X_for_graph / y_for_graph are None, W and S are built from X_tr / y_tr.

    DataLoader streams one batch at a time; the full dataset is never
    copied to GPU.  pin_memory + non_blocking enables async DMA on CUDA.
    """
    set_seed(seed)
    cfg = IMAGE_CFGS[ds_name]
    C   = cfg['N_CLASSES']
    ep  = epochs if epochs is not None else cfg['EPOCHS']
    pin = (DEVICE.type == 'cuda')

    X_graph = X_for_graph if X_for_graph is not None else X_tr
    y_graph = y_for_graph if y_for_graph is not None else y_tr

    loader = DataLoader(
        TensorDataset(X_tr, y_tr, X_graph, y_graph),
        batch_size=cfg['BATCH'], shuffle=True,
        num_workers=0, pin_memory=pin, drop_last=False)

    model = build_model(ds_name, cfg).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep)

    for epoch in range(ep):
        model.train()
        for xb, yb, xgb, ygb in loader:
            xb  = xb.to(DEVICE,  non_blocking=pin)
            yb  = yb.to(DEVICE,  non_blocking=pin)
            xgb = xgb.to(DEVICE, non_blocking=pin)
            ygb = ygb.to(DEVICE, non_blocking=pin)

            # W from clean pixels (L2-normed), S from clean labels
            xgb_flat = xgb.flatten(1)
            xgb_norm = xgb_flat / xgb_flat.norm(dim=1, keepdim=True).clamp(1e-8)
            Wb = build_W_batch(xgb_norm, sigma_w)
            Sb = build_S(ygb, C)

            hc, lg = model(xb)
            loss = l_sup(lg, yb) + lam_s * l_sdm(hc, Wb, Sb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        if (epoch + 1) % max(1, ep // 4) == 0:
            Xs  = X_tr[:2000].to(DEVICE)
            ys  = y_tr[:2000].to(DEVICE)
            acc, _ = evaluate_full(model, Xs, ys)
            print(f'    ep {epoch + 1}/{ep}  train_acc={acc:.3f}')

    return model


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_full(
    model:      torch.nn.Module,
    X:          torch.Tensor,
    y:          torch.Tensor,
    batch_size: int = 512,
) -> tuple:
    """
    Compute accuracy (and a placeholder AUC slot) on (X, y) batched.

    Returns
    -------
    acc : float — top-1 accuracy
    _   : None  — placeholder for compatibility with extended pipelines
    """
    model.eval()
    preds = []
    y_cat = []
    for s in range(0, len(X), batch_size):
        xb = X[s:s + batch_size]
        yb = y[s:s + batch_size]
        _, lg = model(xb)
        preds.append(lg.argmax(1).cpu())
        y_cat.append(yb.cpu())
    preds = torch.cat(preds).numpy()
    y_cat = torch.cat(y_cat).numpy()
    acc   = float((preds == y_cat).mean())
    model.train()
    return acc, None


def _extract_embeddings(
    model:      torch.nn.Module,
    X:          torch.Tensor,
    batch_size: int = 512,
) -> torch.Tensor:
    """Return L2-normalised embeddings (N, d) on CPU."""
    model.eval()
    parts = []
    with torch.no_grad():
        for s in range(0, len(X), batch_size):
            h = model.encode(X[s:s + batch_size])
            parts.append(F.normalize(h, dim=-1).cpu())
    model.train()
    return torch.cat(parts)


def ncc_accuracy(
    model:      torch.nn.Module,
    X_tr:       torch.Tensor,
    y_tr:       torch.Tensor,
    X_te:       torch.Tensor,
    y_te:       torch.Tensor,
    C:          int,
    batch_size: int = 512,
) -> float:
    """
    Nearest-Centroid Classifier on L2-normalised embeddings.

    Class centroids are computed from (X_tr, y_tr); test points are
    assigned to the nearest centroid by cosine similarity.

    Returns
    -------
    acc : float — NCC accuracy on X_te / y_te
    """
    Z_tr = _extract_embeddings(model, X_tr, batch_size)
    Z_te = _extract_embeddings(model, X_te, batch_size)

    y_tr_np = y_tr.cpu().numpy() if torch.is_tensor(y_tr) else np.asarray(y_tr)
    y_te_np = y_te.cpu().numpy() if torch.is_tensor(y_te) else np.asarray(y_te)

    centroids = torch.zeros(C, Z_tr.shape[1])
    for c in range(C):
        mask = (torch.as_tensor(y_tr_np) == c)
        if mask.sum() > 0:
            centroids[c] = F.normalize(
                Z_tr[mask].mean(0, keepdim=True), dim=-1)
    centroids = F.normalize(centroids, dim=-1)

    preds = (Z_te @ centroids.T).argmax(dim=1).numpy()
    return float((preds == y_te_np).mean())


# ── Hyperparameter tuning ─────────────────────────────────────────────────────

def tune_lambda_image(
    X_tr:    torch.Tensor,
    y_tr:    torch.Tensor,
    ds_name: str,
    seed:    int,
) -> tuple:
    """
    Two-stage hyperparameter search on a stratified 80/20 validation split.

    Stage 1 — Baseline
        Sweep LR_GRID; select best_lr_base by validation accuracy.

    Stage 2 — +SDM
        Fix lr = best_lr_base.
        Compute sigma_base = within-class median pairwise L2 distance
        of L2-normalised flattened pixels.
        Sweep LAMBDA_GRID x SIGMA_GRID (multipliers of sigma_base).

    Returns
    -------
    best_lr_base : float
    best_lr_sdm  : float  (== best_lr_base; returned for API compatibility)
    best_lam     : float
    best_sigma   : float  (absolute sigma = best_mult * sigma_base)
    """
    cfg = IMAGE_CFGS[ds_name]
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=VAL_FRAC, random_state=seed)
    tr_idx, val_idx = next(splitter.split(
        np.zeros(len(y_tr)), y_tr.numpy()))

    X_sub = X_tr[tr_idx];             y_sub = y_tr[tr_idx]
    X_val = X_tr[val_idx].to(DEVICE); y_val = y_tr[val_idx].to(DEVICE)
    tune_ep = max(10, cfg['EPOCHS'] // 3)

    # ── Stage 1: tune lr for Baseline ────────────────────────────────────────
    print('    Stage 1: tuning lr for Baseline')
    best_lr_base = LR_GRID[0]; best_acc_base = -1.
    for lr in LR_GRID:
        model = train_image(X_sub, y_sub, ds_name,
                            lam_s=0.0, seed=seed, epochs=tune_ep, lr=lr)
        acc, _ = evaluate_full(model, X_val, y_val)
        print(f'      lr={lr:.0e}  val_acc={acc:.4f}')
        if acc > best_acc_base:
            best_acc_base = acc; best_lr_base = lr
    print(f'    Best lr (Baseline)={best_lr_base}  val_acc={best_acc_base:.4f}')

    # ── Stage 2: tune (lam_s, sigma_w) for +SDM ──────────────────────────────
    print('    Stage 2: tuning (lam_s, sigma_w) for +SDM')

    # compute data-driven bandwidth from the tuning subset
    X_feat     = X_sub.flatten(1)
    X_feat     = X_feat / X_feat.norm(dim=1, keepdim=True).clamp(1e-8)
    sigma_base = compute_sigma_base(X_feat, y_sub)
    print(f'    sigma_base={sigma_base:.4f}')

    best_lam     = LAMBDA_GRID[0]
    best_sigma   = SIGMA_GRID[0] * sigma_base
    best_acc_sdm = -1.

    for lam in LAMBDA_GRID:
        for mult in SIGMA_GRID:
            sigma = mult * sigma_base
            model = train_image(X_sub, y_sub, ds_name,
                                lam_s=lam, seed=seed, epochs=tune_ep,
                                lr=best_lr_base, sigma_w=sigma)
            acc, _ = evaluate_full(model, X_val, y_val)
            print(f'      lam={lam}  mult={mult}  '
                  f'sigma={sigma:.4f}  val_acc={acc:.4f}')
            if acc > best_acc_sdm:
                best_acc_sdm = acc
                best_lam     = lam
                best_sigma   = sigma

    print(f'    Best +SDM: lam={best_lam}  sigma={best_sigma:.4f}  '
          f'val_acc={best_acc_sdm:.4f}')
    return best_lr_base, best_lr_base, best_lam, best_sigma

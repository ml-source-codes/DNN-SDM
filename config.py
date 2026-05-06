"""
sdm/config.py
-------------
Global constants, dataset configs, and hyperparameter grids.
"""
import torch

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Experiment settings ───────────────────────────────────────────────────────
SEED    = 42
N_SEEDS = 5       # independent runs for final evaluation
VAL_FRAC = 0.20   # fraction of train held out for hyperparameter tuning

# ── Noise grids (robustness evaluation) ──────────────────────────────────────
LABEL_NOISE_RATES = [0.0, 0.1, 0.2, 0.3]   # symmetric label-flip rates

# ── Hyperparameter search grids ───────────────────────────────────────────────
LR_GRID     = [1e-3, 3e-3, 5e-3]
LAMBDA_GRID = [0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
SIGMA_GRID  = [0.25, 0.5, 1.0, 2.0]   # multipliers of data-driven sigma_base

# ── Per-dataset model and training configs ────────────────────────────────────
IMAGE_CFGS = {
    'fashion_mnist': dict(D_EMB=128, LR=1e-3, EPOCHS=80,
                          BATCH=256, SIGMA_W=1.0, N_CLASSES=10),
    'cifar10':       dict(D_EMB=128, LR=1e-3, EPOCHS=80,
                          BATCH=256, N_CLASSES=10),
    'cifar100':      dict(D_EMB=256, LR=1e-3, EPOCHS=100,
                          BATCH=256, N_CLASSES=100),
}

IMAGE_DATASETS = list(IMAGE_CFGS.keys())

# Human-readable display names
DATASET_TITLES = {
    'fashion_mnist':  'Fashion MNIST',
    'cifar10':       'CIFAR-10',
    'cifar100':      'CIFAR-100',
}

"""
sdm/evaluate.py
---------------
High-level evaluation runners.

run_image_eval        : clean evaluation across all image datasets
run_robustness_image  : label-noise robustness for one dataset
"""
import time
import numpy as np

from config  import DEVICE, IMAGE_DATASETS, IMAGE_CFGS, SEED, N_SEEDS, LABEL_NOISE_RATES
from data    import load_image_dataset, corrupt_labels
from trainer import train_image, evaluate_full, ncc_accuracy, tune_lambda_image


# ── Clean evaluation ──────────────────────────────────────────────────────────

def run_image_eval(datasets: list = None, robustness: bool = False) -> dict:
    """
    Train and evaluate Baseline and +SDM on each image dataset.

    Parameters
    ----------
    datasets   : list of dataset names to run (default: all IMAGE_DATASETS)
    robustness : if True, also run label-noise robustness after clean eval

    Result structure
    ----------------
    results[ds]['Baseline'] = {
        mean_acc, std_acc,
        mean_ncc, std_ncc,
        best_lr, best_lambda, best_sigma }

    results[ds]['+SDM'] = { same keys }

    results[ds]['robustness'] = run_robustness_image(...)  # if robustness=True
    """
    datasets = datasets or IMAGE_DATASETS
    results  = {}

    for ds in datasets:
        print(f"\n{'='*60}\nDataset: {ds.upper()}\n{'='*60}")
        try:
            X_tr, y_tr, X_te, y_te = load_image_dataset(ds)
        except Exception as exc:
            print(f'  FAILED to load {ds}: {exc}')
            continue

        C = IMAGE_CFGS[ds]['N_CLASSES']
        results[ds] = {}

        # ── Hyperparameter tuning ─────────────────────────────────────────────
        print('\n  Tuning hyperparameters...')
        best_lr_base, _, best_lam, best_sigma = \
            tune_lambda_image(X_tr, y_tr, ds, seed=SEED)

        params = {
            'Baseline': dict(lam_s=0.0,     lr=best_lr_base, sigma_w=1.0),
            '+SDM':     dict(lam_s=best_lam, lr=best_lr_base, sigma_w=best_sigma),
        }

        X_te_dev = X_te.to(DEVICE)
        y_te_dev = y_te.to(DEVICE)

        # ── Train each condition ──────────────────────────────────────────────
        for label, p in params.items():
            print(f'\n  [{label}]  lr={p["lr"]:.0e}  '
                  f'lam_s={p["lam_s"]}  sigma_w={p["sigma_w"]:.4f}')

            accs = []; nccs = []
            for seed_i in range(N_SEEDS):
                t0    = time.time()
                rseed = SEED + seed_i
                model = train_image(
                    X_tr, y_tr, ds,
                    lam_s=p['lam_s'], seed=rseed,
                    lr=p['lr'], sigma_w=p['sigma_w'])

                acc, _ = evaluate_full(model, X_te_dev, y_te_dev)
                ncc    = ncc_accuracy(model,
                                      X_tr.to(DEVICE), y_tr,
                                      X_te_dev, y_te, C)
                accs.append(acc); nccs.append(ncc)
                print(f'    seed={seed_i}  acc={acc:.4f}  '
                      f'ncc={ncc:.4f}  ({time.time()-t0:.1f}s)')

            results[ds][label] = dict(
                best_lr     = p['lr'],
                best_lambda = p['lam_s'],
                best_sigma  = p['sigma_w'],
                mean_acc    = float(np.mean(accs)),
                std_acc     = float(np.std(accs)),
                mean_ncc    = float(np.mean(nccs)),
                std_ncc     = float(np.std(nccs)),
            )
            print(f'  [{label}]  '
                  f'acc={np.mean(accs):.4f}±{np.std(accs):.4f}  '
                  f'ncc={np.mean(nccs):.4f}±{np.std(nccs):.4f}')

        if robustness:
            results[ds]['robustness'] = run_robustness_image(
                ds, X_tr, y_tr, X_te, y_te, C, params)

    return results


# ── Label-noise robustness ────────────────────────────────────────────────────

def run_robustness_image(
    ds_name: str,
    X_tr:    object,   # torch.Tensor
    y_tr:    object,
    X_te:    object,
    y_te:    object,
    C:       int,
    params:  dict,
) -> dict:
    """
    Sweep label noise rates and evaluate Baseline vs +SDM on clean test set.

    Protocol
    --------
    For each noise rate p in LABEL_NOISE_RATES:
      - Corrupt y_tr with symmetric uniform noise at rate p.
      - Build S from *noisy* y_tr (realistic setting — no oracle labels).
      - Train for N_SEEDS seeds; evaluate on clean test set.

    Parameters
    ----------
    ds_name : dataset name (for printing)
    X_tr, y_tr : clean training tensors
    X_te, y_te : clean test tensors
    C       : number of classes
    params  : {'Baseline': {lam_s, lr, sigma_w}, '+SDM': {...}}

    Returns
    -------
    rob[noise_rate][condition] = {mean_acc, std_acc, mean_ncc, std_ncc}
    """
    print(f'\n  === {ds_name} — label-noise robustness ===')
    X_te_dev = X_te.to(DEVICE)
    y_te_dev = y_te.to(DEVICE)
    rob      = {}

    for p in LABEL_NOISE_RATES:
        rob[p] = {}
        print(f'\n  label_noise_p={p}')
        for cond, hp in params.items():
            accs = []; nccs = []
            for seed_i in range(N_SEEDS):
                rseed    = SEED + seed_i
                y_noisy  = corrupt_labels(y_tr, p, C, rseed)

                model = train_image(
                    X_tr, y_noisy, ds_name,
                    lam_s=hp['lam_s'], seed=rseed,
                    lr=hp['lr'], sigma_w=hp['sigma_w'],
                    # S built from noisy labels (no oracle); W from clean pixels
                    y_for_graph=y_noisy)

                acc, _ = evaluate_full(model, X_te_dev, y_te_dev)
                ncc    = ncc_accuracy(model,
                                      X_tr.to(DEVICE), y_noisy,
                                      X_te_dev, y_te, C)
                accs.append(acc); nccs.append(ncc)

            rob[p][cond] = dict(
                mean_acc = float(np.mean(accs)),
                std_acc  = float(np.std(accs)),
                mean_ncc = float(np.mean(nccs)),
                std_ncc  = float(np.std(nccs)),
            )
            print(f'    [{cond}]  '
                  f'acc={np.mean(accs):.4f}±{np.std(accs):.4f}  '
                  f'ncc={np.mean(nccs):.4f}±{np.std(nccs):.4f}')

    return rob

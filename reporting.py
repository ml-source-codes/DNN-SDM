"""
sdm/reporting.py
----------------
Console printing for clean evaluation
and label-noise robustness results.
"""
from config import N_SEEDS, DATASET_TITLES


# ── Clean evaluation ──────────────────────────────────────────────────────────

def print_results(results: dict, domain_title: str) -> None:
    """
    Print a summary table: Dataset | Cond | Acc | NCC | ΔACC.
    """
    print(f"\n{'='*85}")
    print(f'{domain_title} RESULTS  (mean ± std over {N_SEEDS} seeds)')
    print(f"{'='*85}")
    hdr = (f"  {'Dataset':<22}  {'Cond':<10}  "
           f"{'Acc':>14}  {'NCC':>14}  {'ΔAcc':>8}")
    print(hdr)
    print(f"  {'-'*83}")

    for ds, dr in results.items():
        b = dr.get('Baseline', {})
        s = dr.get('+SDM',     {})
        d_acc = (s.get('mean_acc', float('nan'))
                 - b.get('mean_acc', float('nan'))) * 100

        for label, entry in [('Baseline', b), ('+SDM', s)]:
            acc   = entry.get('mean_acc', float('nan'))
            acc_s = entry.get('std_acc',  0.)
            ncc   = entry.get('mean_ncc', float('nan'))
            ncc_s = entry.get('std_ncc',  0.)
            d_str = f'{d_acc:+.2f}pp' if label == '+SDM' else '---'
            title = DATASET_TITLES.get(ds, ds)
            print(f"  {title:<22}  {label:<10}  "
                  f"{acc:.4f}±{acc_s:.4f}  "
                  f"{ncc:.4f}±{ncc_s:.4f}  "
                  f"{d_str:>8}")
        print()


# ── Label-noise robustness ────────────────────────────────────────────────────

def print_robustness(rob: dict, ds_name: str) -> None:
    """
    Print label-noise robustness table:
        noise_p | Baseline Acc | +SDM Acc | ΔAcc | Baseline NCC | +SDM NCC
    """
    title = DATASET_TITLES.get(ds_name, ds_name)
    print(f"\n  Label-noise robustness — {title}")
    print(f"  {'p':>5}  {'Base Acc':>16}  {'+SDM Acc':>16}  "
          f"{'ΔAcc':>8}  {'Base NCC':>16}  {'+SDM NCC':>16}")
    print(f"  {'-'*85}")
    for p in sorted(rob.keys()):
        b = rob[p].get('Baseline', {})
        s = rob[p].get('+SDM',     {})
        d = (s.get('mean_acc', float('nan'))
             - b.get('mean_acc', float('nan'))) * 100
        print(f"  {p:>5.2f}  "
              f"{b.get('mean_acc', float('nan')):.4f}±{b.get('std_acc', 0.):.4f}  "
              f"{s.get('mean_acc', float('nan')):.4f}±{s.get('std_acc', 0.):.4f}  "
              f"{d:>+8.2f}pp  "
              f"{b.get('mean_ncc', float('nan')):.4f}±{b.get('std_ncc', 0.):.4f}  "
              f"{s.get('mean_ncc', float('nan')):.4f}±{s.get('std_ncc', 0.):.4f}")




#!/usr/bin/env python3
"""
run_image.py
--------------------
Entry point for image classification experiments.

Examples
--------
# All datasets, clean evaluation only:
python run_image.py

# Specific dataset:
python run_image.py --dataset cifar10

# With label-noise robustness sweep:
python run_image.py --dataset cifar100 --robustness

# All datasets with robustness:
python run_image.py --robustness
"""
import json
import argparse
from datetime import datetime

from config    import IMAGE_DATASETS, DEVICE
from evaluate  import run_image_eval
from reporting import print_results, print_robustness


def parse_args():
    parser = argparse.ArgumentParser(
        description='SDM image classification benchmark',
        formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument(
        '--dataset',
        choices=IMAGE_DATASETS + ['all'],
        default='all',
        help='Dataset to evaluate (default: all)')
    parser.add_argument(
        '--robustness',
        action='store_true',
        help=('After clean evaluation, run label-noise robustness sweep\n'
              f'over rates {[0.0, 0.1, 0.2, 0.3]}'))
    parser.add_argument(
        '--out',
        default=None,
        help='Path for JSON results file (default: results_<timestamp>.json)')
    return parser.parse_args()


def main():
    args = parse_args()
    print(f'Device: {DEVICE}')

    datasets = IMAGE_DATASETS if args.dataset == 'all' else [args.dataset]
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path  = args.out or f'results_image_{timestamp}.json'

    # ── Run evaluation ────────────────────────────────────────────────────────
    results = run_image_eval(datasets=datasets, robustness=args.robustness)

    # ── Print summary ─────────────────────────────────────────────────────────
    print_results(results, 'Image Datasets')

    # ── Robustness output ─────────────────────────────────────────────────────
    if args.robustness:
        for ds, dr in results.items():
            if 'robustness' not in dr:
                continue
            rob   = dr['robustness']
            print_robustness(rob, ds)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nResults saved -> {out_path}')
    print('Done.')


if __name__ == '__main__':
    main()

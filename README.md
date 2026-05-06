# SDM Image Classification

PyTorch implementation of **SDM (Similarity-Dissimilarity Manifold) regularization** applied to image classification, with label-noise robustness evaluation.

---

## This codebase

Trains a ResNet encoder on image datasets under two conditions:

| Condition    | Loss                               |
| ------------ | ---------------------------------- |
| **Baseline** | Cross-entropy only                 |
| **+SDM**     | Cross-entropy + SDM regularization |

Metrics reported: **MLP accuracy** (linear head) and **NCC accuracy** (nearest-centroid classifier on L2-normalised embeddings, no learned head).

Optionally sweeps **label-flip noise rates** p ∈ {0.0, 0.1, 0.2, 0.3} to evaluate robustness.

---

## Datasets

Fashion MNIST, CIFAR-10, CIFAR-100.

---

## Installation

```bash
pip install torch torchvision numpy scikit-learn
```

---

## Usage

```bash
# All datasets, clean evaluation:
python run_image.py

# Single dataset:
python run_image.py --dataset cifar10
python run_image.py --dataset cifar100
python run_image.py --dataset fashion_mnist

# With label-noise robustness:
python run_image.py --dataset cifar10 --robustness

# Save results to a specific file:
python run_image.py --out my_results.json
```

Outputs:

- `results_image_<timestamp>.json` — all numerical results

---

## Repository structure

```
sdm/
├── config.py      # constants, dataset configs, hyperparameter grids
├── data.py        # dataset loaders, corrupt_labels
├── losses.py      # build_W_batch, build_S, l_sup, l_sdm
├── models.py      # ResBlock2D, ImageModel, ImageModelDeep
├── trainer.py     # train_image, evaluate_full, ncc_accuracy, tune_lambda_image
│   ├── evaluate.py    # run_image_eval, run_robustness_image
└── reporting.py   # print_results, print_robustness
└── run_image.py   # entry point
```

---

## Citation

TBA

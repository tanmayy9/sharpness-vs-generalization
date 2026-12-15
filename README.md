# Sharpness vs. Generalization in Small CNNs

An empirical study of whether the sharpness of a trained minimum (the top eigenvalue of the loss Hessian) predicts the generalization gap of small convolutional networks on CIFAR-10, across optimizers, batch sizes and learning rates.

**Status: work in progress.** The sections below are marked as done or planned. The week-2 baseline is finished; sharpness results will be added once the experiments finish.

## Research question

Does the top Hessian eigenvalue at the end of training predict the generalization gap (test loss minus training loss) of small CNNs, and does the relationship hold across optimizers (SGD, Adam), batch sizes and learning rates?

This is a replication-plus-extension of existing work, not a new discovery. The goal is a careful small-scale study with a verified sharpness estimator and explicit checks for confounds.

## Background

- Keskar et al. (2017), *On Large-Batch Training for Deep Learning* ([arXiv:1609.04836](https://arxiv.org/abs/1609.04836)): large-batch training tends to find sharp minima that generalize worse.
- Dinh et al. (2017), *Sharp Minima Can Generalize for Deep Nets* ([arXiv:1703.04933](https://arxiv.org/abs/1703.04933)): raw sharpness can be changed by rescaling weights without changing the function.
- Foret et al. (2021), *Sharpness-Aware Minimization* ([arXiv:2010.01412](https://arxiv.org/abs/2010.01412)).
- Andriushchenko et al. (2023), *A Modern Look at the Relationship between Sharpness and Generalization* ([arXiv:2302.07011](https://arxiv.org/abs/2302.07011)): the relationship is more complicated than the original story.

## Method

**Sharpness** is defined as the top eigenvalue of the Hessian of the training loss with respect to the network weights, evaluated at the end of training.

The Hessian is never formed. Instead:

1. A Hessian-vector product is computed with double backpropagation: `Hv = grad(grad(loss) . v)`.
2. Power iteration repeats `v <- Hv / ||Hv||`, with the Rayleigh quotient `v^T H v` as the eigenvalue estimate.
3. Iteration stops when the relative change in the estimate falls below a tolerance (default `1e-3`), with a cap on the number of iterations.

Notes on the estimator:

- Power iteration returns the eigenvalue of **largest magnitude**. The sign of the result is checked, since near a minimum the top eigenvalue is expected to be positive.
- Curvature is measured on a **fixed subset of training examples** in **eval mode**, so the number depends only on the weights.
- The estimator is **verified against the exact Hessian** on a tiny problem (`toy_check.py`).

## Experimental design

| Factor | Values |
|---|---|
| Model | Small CNN, 4 conv layers, no BatchNorm (a deliberate design choice, since BatchNorm complicates sharpness) |
| Data | CIFAR-10: 45k train / 5k validation (fixed split, seed 0) / official 10k test set. Validation is used to pick checkpoints and hyperparameters; test is used only for final numbers |
| Optimizers | SGD, Adam (SAM is planned if time allows) |
| Batch size | to be filled in |
| Learning rate | to be filled in |
| Seeds | 2 per setting |

Each run records: optimizer, batch size, learning rate, seed, train loss, validation loss, test loss, generalization gap and top Hessian eigenvalue. Results are appended to a CSV.

Analysis (planned):

- Spearman correlation between sharpness and the generalization gap, pooled and within each optimizer.
- Comparison at a fixed epoch and at matched training loss.
- Checks for confounds from batch size, learning rate and weight scale.

## Repository structure

```
hessian.py          # top-eigenvalue estimator (HVP + power iteration)   [done]
toy_check.py        # verification against the exact Hessian             [done]
cnn.py              # data loading, CNN, training and evaluation         [done]
train_baseline.py   # week-2 baseline run (SGD and Adam)                 [done]
baseline_logs.json  # per-epoch train/val/test metrics of the baseline
*.pt                # best-validation checkpoints of the baseline runs
analysis.py         # correlations and plots                             [planned]
results/            # CSV files with one row per run                     [planned]
requirements.txt
```

Update the status tags as you finish each file.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Verify the estimator:

```bash
python toy_check.py
```

This should print two numbers that agree to about three decimal places: the power-iteration estimate and the exact top eigenvalue from `torch.autograd.functional.hessian`.

Heavy training runs are intended for a GPU (for example Google Colab).

## Reproducing the week-2 baseline

```bash
python train_baseline.py 2    # quick 2-epoch test
python train_baseline.py      # full 30-epoch run
```

This trains the CNN with SGD and Adam from the same data split and writes `baseline_logs.json` plus one best-validation checkpoint per optimizer (for example `sgd_lr0.01_bs128_s0.pt`). CIFAR-10 is downloaded to `data/` on the first run. On a CPU the full run takes hours; on a Colab T4 GPU it takes about 8 minutes.

## Results

### Week 2: baseline CNN

Small CNN (4 conv layers, no BatchNorm), 30 epochs, batch size 128, seed 0, no augmentation, no weight decay. SGD uses lr 0.01 with momentum 0.9 and Adam uses lr 1e-3. The checkpoint is the epoch with the best validation accuracy. Train metrics are computed in eval mode.

| Optimizer | Best epoch | Train acc | Val acc | Test acc | Train loss | Test loss | Loss gap (test - train) |
|---|---|---|---|---|---|---|---|
| SGD  | 8 | 0.923 | 0.770 | 0.764 | 0.230 | 0.809 | 0.579 |
| Adam | 7 | 0.953 | 0.774 | 0.771 | 0.145 | 0.821 | 0.676 |

Observations:

- Both optimizers reach about 77% validation accuracy, above the ~75% target. Validation and test accuracy agree within 1 point, so the split is clean.
- The 0.7-point test-accuracy difference between SGD and Adam is within noise (one seed, 5k validation and 10k test images), so no conclusion is drawn about which optimizer is better.
- Both models overfit heavily with no regularization. By epoch 30, train accuracy is about 99% for both, while validation accuracy stays flat at about 76%. Validation loss reaches its minimum early (SGD 0.740 at epoch 7, Adam 0.691 at epoch 4) and then rises to about 1.83 at epoch 30. So the loss gap keeps growing after the checkpoint epoch, and it depends strongly on when training stops.
- Because of that, the generalization gap and the sharpness analysis must be compared at a fixed epoch or at matched training loss, not at each run's own stopping point. This is why those comparisons are in the analysis plan.

The headline sharpness-vs-generalization result will be added after the experiments in the grid are finished.

## Limitations

- Small CNNs on CIFAR-10 only, so conclusions may not transfer to larger models or datasets.
- A small number of seeds per setting (the week-2 baseline uses a single seed).
- Raw (unnormalized) sharpness is scale-dependent, so results should be read with the weight-scale issue in mind.
- Power iteration finds the largest-magnitude eigenvalue; it assumes a dominant, well-separated top eigenvalue for fast convergence.

## Author

Tanmay Dhule, IIT Bombay.
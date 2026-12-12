# Sharpness vs. Generalization in Small CNNs

An empirical study of whether the sharpness of a trained minimum (the top eigenvalue of the loss Hessian) predicts the generalization gap of small convolutional networks on CIFAR-10, across optimizers, batch sizes and learning rates.

**Status: work in progress.** The sections below are marked as done or planned. Results will be added once the experiments finish.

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
| Model | Small CNN, no BatchNorm (a deliberate design choice, since BatchNorm complicates sharpness) |
| Data | CIFAR-10, training subset with a held-out validation split; test set used only for final numbers |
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
hessian.py       # top-eigenvalue estimator (HVP + power iteration)        [done]
toy_check.py     # verification against the exact Hessian                  [done]
train.py         # CNN training and per-run logging                        [planned]
analysis.py      # correlations and plots                                  [planned]
results/         # CSV files with one row per run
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

## Results

To be added.

<!-- Fill in after the experiments:
- The headline result in one sentence.
- Main figure: sharpness vs. generalization gap, colored by optimizer.
- Table of correlations (pooled and per optimizer).
-->

## Limitations

- Small CNNs on CIFAR-10 only, so conclusions may not transfer to larger models or datasets.
- A small number of seeds per setting.
- Raw (unnormalized) sharpness is scale-dependent, so results should be read with the weight-scale issue in mind.
- Power iteration finds the largest-magnitude eigenvalue; it assumes a dominant, well-separated top eigenvalue for fast convergence.

## Author

Tanmay Dhule, IIT Bombay.

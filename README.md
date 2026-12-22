# Sharpness vs. Generalization in Small CNNs

**Question.** Does the sharpness of a trained minimum (the top eigenvalue of the training-loss Hessian) predict the generalization gap of small CNNs on CIFAR-10, across optimizers (SGD, Adam, SAM), batch sizes and learning rates?

## Summary

I trained 36 small CNNs on CIFAR-10: 3 optimizers × 2 learning rates × 2 batch sizes × 3 seeds. Every run was trained to the same training loss (below 0.02) so that the runs are comparable. At the end of training I measured sharpness as the top Hessian eigenvalue, using Hessian-vector products and power iteration on a fixed subset of 2,000 training images. I then correlated sharpness with the generalization gap. This is a small-scale replication and extension of existing work (Keskar et al. 2017; Dinh et al. 2017; Foret et al. 2021; Andriushchenko et al. 2023). It is not a new discovery.

**Headline result.** Across hyperparameter settings, sharpness tracks the accuracy gap: pooled Spearman ρ = 0.78 (n = 36). The correlation also holds within each optimizer (ρ = 0.82 to 0.94) and stays at 0.70 after controlling for batch size, learning rate, weight norm and epochs trained. Between seeds of the same setting I found no clear correlation (within-configuration ρ = 0.22, p = 0.19). So in this study, sharpness mainly reflects the effect of the training setup rather than run-to-run variation. With the loss gap as the target, the sign is not even consistent across optimizers.

## Results

All 36 runs reached the training-loss threshold, and all 36 Hessian estimates converged. Full output: [analysis_output.txt](analysis_output.txt).

| Target | Pooled ρ (n=36) | SGD (n=12) | Adam (n=12) | SAM (n=12) | Partial ρ, controlling for bs, lr, weight norm, epochs |
|---|---|---|---|---|---|
| Accuracy gap (train acc − test acc) | **0.78** (p < 0.001) | 0.85 | 0.94 | 0.82 | 0.70 |
| Loss gap (test loss − train loss) | 0.38 (p = 0.02) | −0.40 (p = 0.20) | −0.80 | 0.67 | 0.73 |

| Accuracy gap | Spearman ρ |
|---|---|
| Configuration means (n = 12) | 0.83 (p < 0.001) |
| Within configuration, across seeds (n = 36) | 0.22 (p = 0.19) |

Mean over 3 seeds per setting:

| Optimizer | lr | Batch size | λ_max | Accuracy gap | Test acc |
|---|---|---|---|---|---|
| SGD  | 0.005  | 128 | 33.9  | 0.241 | 0.755 |
| SGD  | 0.005  | 512 | 131.8 | 0.274 | 0.725 |
| SGD  | 0.02   | 128 | 13.3  | 0.220 | 0.775 |
| SGD  | 0.02   | 512 | 34.2  | 0.241 | 0.754 |
| Adam | 0.0003 | 128 | 33.9  | 0.238 | 0.758 |
| Adam | 0.0003 | 512 | 151.8 | 0.260 | 0.739 |
| Adam | 0.001  | 128 | 20.6  | 0.217 | 0.777 |
| Adam | 0.001  | 512 | 28.4  | 0.229 | 0.767 |
| SAM  | 0.005  | 128 | 9.7   | 0.222 | 0.777 |
| SAM  | 0.005  | 512 | 23.9  | 0.252 | 0.747 |
| SAM  | 0.02   | 128 | 4.0   | 0.206 | 0.792 |
| SAM  | 0.02   | 512 | 9.8   | 0.235 | 0.764 |

Observations:

- Larger batches and smaller learning rates give sharper minima and larger gaps, consistent with Keskar et al.
- SAM finds the flattest minima (mean λ_max 11.8, compared with 53.3 for SGD and 58.7 for Adam). It beats SGD in test accuracy at every matched learning rate and batch size.
- The loss gap mostly reflects overconfidence on test data, so I use the accuracy gap as the main target.

![Sharpness vs. gap, per run](sharpness_vs_gap.png)
![Sharpness vs. gap, configuration means](config_level.png)

## Method

**Model and data.** A small CNN with 4 conv layers (32-64-128-128 channels, ReLU, max-pooling) and 2 fully connected layers. There is no BatchNorm, dropout, data augmentation or weight decay. Leaving out BatchNorm is a deliberate choice, because BatchNorm complicates sharpness. CIFAR-10 is split into 45k train / 5k validation (a fixed split, seed 0) and the official 10k test set.

**Stopping rule.** Each run trains until the training loss over the full 45k training set, measured in eval mode, falls below **0.02**. The check runs after every epoch from epoch 10 onward, with a cap of 100 epochs. The final weights are measured, with no best-validation checkpoint selection. This compares runs at matched training loss rather than at a fixed epoch count. In the final grid, runs stopped between epoch 15 and epoch 61.

**Sharpness estimator** ([hessian.py](hessian.py)). The Hessian is never formed. A Hessian-vector product is computed by double backpropagation, and power iteration is run on it, with the Rayleigh quotient as the eigenvalue estimate. The iteration stops when the relative change is below 1e-5 (cap: 500 iterations), and the iteration count is logged. Every run uses the same fixed subset of 2,000 training images (seed 123), with the model in eval mode. Power iteration returns the eigenvalue of largest magnitude. All 36 estimates were positive (the smallest was 3.38).

**Verification** ([verify_hvp.py](verify_hvp.py)). On a small MLP (5-8-3, 75 parameters) trained on 100 points, the power-iteration estimate matches the top eigenvalue of the exact Hessian (from `torch.autograd.functional.hessian`): 1.284867 vs. 1.284868, a relative error of about 1e-6, after 20 iterations.

**SAM** ([run_grid.py](run_grid.py)). This is a two-step update with ρ = 0.05: compute the gradient, move the weights by ρ along the normalized gradient, compute the gradient again at that point, move back, and take an SGD-with-momentum step with the second gradient.

**Analysis** ([analysis.py](analysis.py)). Spearman correlation between λ_max and each gap: pooled and per optimizer. It also computes a partial Spearman correlation that controls for batch size, learning rate (or lr/bs), weight norm and epochs used, plus a split into a within-configuration part (across seeds) and a configuration-level part (means).

## Experimental grid

Defined in [config.json](config.json):

| Factor | Values |
|---|---|
| Optimizers | SGD (momentum 0.9), Adam, SAM (SGD base, ρ = 0.05) |
| Learning rate | SGD and SAM: 0.005, 0.02. Adam: 0.0003, 0.001 |
| Batch size | 128, 512 |
| Seeds | 0, 1, 2 |
| Stopping | train loss < 0.02, min 10 / max 100 epochs |
| Hessian subset | 2,000 fixed training images |

Total: 3 × 2 × 2 × 3 = 36 runs.

## Hardware

All results were produced on a **Google Colab T4 GPU**. The 36 runs took 3.1 GPU-hours in total, including the Hessian estimates. GPU kernels are not fully deterministic, so exact numbers (epochs used, λ_max, accuracies) can differ a little on other hardware, even with the same seeds. The conclusions should not change.

## How to reproduce

```bash
pip install -r requirements.txt
python verify_hvp.py                # optional: check the estimator against the exact Hessian (CPU, seconds)
python run_grid.py --out out        # trains all 36 runs; writes out/results.csv and out/ckpt/
python analysis.py                  # analyses results.csv; writes the figures and prints the correlations
```

- CIFAR-10 is downloaded to `data/` on the first run.
- `run_grid.py` can be resumed. Run IDs already present in `out/results.csv` are skipped, so if Colab disconnects you can simply rerun the same command.
- `analysis.py` reads `results.csv` from the current directory. Run from the repo root, it reproduces the figures and numbers above from the committed results. To analyse your own fresh run instead, run it inside the output folder: `cd out && python ../analysis.py`.
- To reproduce the week-2 baseline: `python train_baseline.py` (30 epochs, SGD and Adam, writes `baseline_logs.json`).

## Files

| File | Contents |
|---|---|
| `hessian.py` | HVP and power-iteration top-eigenvalue estimator |
| `verify_hvp.py` | Verification of the estimator against the exact Hessian on a tiny MLP |
| `toy_check.py` | Stand-alone power-iteration function |
| `cnn.py` | Data loading, fixed split, CNN, evaluation |
| `train_baseline.py`, `baseline_logs.json` | Week-2 baseline (SGD and Adam, 30 epochs) |
| `run_grid.py`, `config.json` | Main experiment grid |
| `analysis.py`, `analysis_output.txt` | Correlation analysis and its printed output |
| **`results.csv`** | **Final results: 36 runs, one row per run** |
| `sharpness_vs_gap.png`, `config_level.png` | Final figures |
| `results_grid1.csv`, `sharpness_vs_gap_grid1.png`, `grid1_notes.md` | Pilot grid (see below) |
| `pilot/`, `pilot_config.json` | Small smoke-test runs used to check the pipeline |

### A note on `results_grid1.csv` (pilot)

`results_grid1.csv` comes from an earlier pilot grid: 24 runs (2 seeds instead of 3), each trained for a **fixed 30 epochs**. I keep it for transparency. Several large-batch, low-learning-rate runs were still under-trained after 30 epochs. They had high sharpness but a small loss gap, which produced a misleading negative pooled correlation (details in [grid1_notes.md](grid1_notes.md)). This is why the final grid uses the training-loss stopping rule. **The final results are in `results.csv`.**

## Checkpoints

The model checkpoints for the grid runs are stored on **Google Drive** (`sharpness/ckpt`), **not in git**, to keep the repository small. Running `run_grid.py` regenerates them in `out/ckpt/`. The only checkpoints in the repo are the two small week-2 baseline checkpoints and the smoke-test checkpoints in `pilot/ckpt/`.

## Limitations

- Small CNNs on CIFAR-10 only, so the conclusions may not transfer to larger models, BatchNorm networks or other datasets.
- Only 3 seeds per setting and 12 settings, so the per-optimizer correlations rest on 12 points each.
- Raw λ_max is not invariant to reparameterization (Dinh et al. 2017). Weight norm is controlled for in the partial correlation, but no scale-invariant sharpness measure is used.
- The correlation is driven by differences between hyperparameter settings, not by differences between seeds. Sharpness may be a good summary of what the training setup does, rather than a cause of generalization.
- Power iteration assumes a dominant top eigenvalue. Iteration counts are logged in `results.csv` (`hess_iters`).

## References

- Keskar et al. (2017). *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima.* [arXiv:1609.04836](https://arxiv.org/abs/1609.04836)
- Dinh et al. (2017). *Sharp Minima Can Generalize for Deep Nets.* [arXiv:1703.04933](https://arxiv.org/abs/1703.04933)
- Foret et al. (2021). *Sharpness-Aware Minimization for Efficiently Improving Generalization.* [arXiv:2010.01412](https://arxiv.org/abs/2010.01412)
- Andriushchenko et al. (2023). *A Modern Look at the Relationship between Sharpness and Generalization.* [arXiv:2302.07011](https://arxiv.org/abs/2302.07011)

## Author

Tanmay Dhule, IIT Bombay.

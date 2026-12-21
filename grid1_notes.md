# Grid 1 notes (20 Dec 2026)

Status: pilot-quality results. Keep as a record, remove or rewrite once grid 2 is done.

## Setup
- 24 runs: {SGD, Adam, SAM} x batch size {128, 512} x 2 learning rates x 2 seeds
- SGD/SAM lr {0.005, 0.02} (momentum 0.9, SAM rho 0.05); Adam lr {0.0003, 0.001}
- Fixed 30 epochs, final weights measured (no best-val selection)
- Sharpness = top Hessian eigenvalue by power iteration (tol 1e-5, max 500 iterations), fixed 2000-image training subset, eval mode
- All 24 Hessian estimates converged
- Gap = test loss - train loss (`gap_loss`) and train acc - test acc (`gap_acc`)

## Main finding: the pooled negative correlation is an artifact
- Pooled Spearman, all 24 runs: lambda_max vs gap_loss rho = -0.35 (p = 0.09); vs gap_acc rho = -0.28 (p = 0.19)
- Six runs are under-trained (SGD, Adam, SAM at bs 512 with the lower lr): train acc 0.80-0.90, train loss 0.3-0.6
- Those runs have very high lambda_max (about 50-250) and a small gap_loss, because train loss is still high
- They drive the negative correlation, so it is not evidence about sharpness

## Restricted to well-fit runs (train acc >= 0.98, n = 18)
- Pooled Spearman: lambda_max vs gap_acc rho = +0.54 (p = 0.02); vs gap_loss rho = +0.35 (p = 0.16); vs test acc rho = -0.81 (p < 0.001)
- Per optimizer (n = 6 each) is too small to conclude anything
- Sharper tends to go with a larger accuracy gap and lower test accuracy, but this is a post-hoc filter on a small sample

## Other observations
- SAM gives the lowest lambda_max among fit runs (mean about 5.5 vs about 21 for SGD and about 39 for Adam) and the highest test accuracy (about 0.78 vs about 0.76)
- Seed-to-seed variation in lambda_max can be large (e.g. SGD lr 0.02, bs 512: 40.6 vs 1.3)
- gap_loss also reflects overconfidence on test data, so gap_acc is the cleaner target

## Changes for grid 2
1. Training rule so every run is fit: train until train loss is below a threshold (or a larger epoch cap); state the rule in the report
2. Main target gap_acc, secondary gap_loss
3. 3-5 seeds per configuration; compare within configuration as well as pooled
4. Report the fit-run filter explicitly in the analysis
5. Confound checks: batch size, learning rate, weight norm (partial Spearman already in `analysis.py`)

## Files
- `results.csv` (24 rows), `analysis.py`, `sharpness_vs_gap.png`
- Checkpoints are on Google Drive (`sharpness/ckpt`), not in git
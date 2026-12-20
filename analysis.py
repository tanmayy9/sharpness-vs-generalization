import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import spearmanr

df = pd.read_csv("results.csv")
df = df[df.hess_converged & np.isfinite(df.lambda_max)]

def partial_spearman(d, x, y, controls):
    R = d[[x, y] + controls].rank().to_numpy()
    C = np.column_stack([np.ones(len(d)), R[:, 2:]])
    res = [R[:, i] - C @ np.linalg.lstsq(C, R[:, i], rcond=None)[0] for i in (0, 1)]
    return np.corrcoef(res[0], res[1])[0, 1]

for gap in ["gap_loss", "gap_acc"]:
    r, p = spearmanr(df.lambda_max, df[gap])
    print(f"\n{gap}: pooled rho={r:.2f} (p={p:.3f}, n={len(df)})")
    for o, d in df.groupby("opt"):
        r, p = spearmanr(d.lambda_max, d[gap])
        print(f"  {o}: rho={r:.2f} (p={p:.3f}, n={len(d)})")
    pr = partial_spearman(df, "lambda_max", gap, ["bs", "lr", "w_norm"])
    print(f"  pooled, controlling for bs, lr, weight norm: {pr:.2f}")

fig, ax = plt.subplots()
for o, d in df.groupby("opt"):
    ax.scatter(d.lambda_max, d.gap_loss, label=o)
ax.set_xlabel("top Hessian eigenvalue"); ax.set_ylabel("test loss - train loss"); ax.legend()
fig.savefig("sharpness_vs_gap.png", dpi=200)
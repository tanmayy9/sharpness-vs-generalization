import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import spearmanr

df = pd.read_csv("results.csv")
df = df[df.reached_thr & df.hess_converged & np.isfinite(df.lambda_max)]
print("runs used:", len(df))

def partial_spearman(d, x, y, controls):
    R = d[[x, y] + controls].rank().to_numpy()
    C = np.column_stack([np.ones(len(d)), R[:, 2:]])
    res = [R[:, i] - C @ np.linalg.lstsq(C, R[:, i], rcond=None)[0] for i in (0, 1)]
    return np.corrcoef(res[0], res[1])[0, 1]

for gap in ["gap_acc", "gap_loss"]:
    r, p = spearmanr(df.lambda_max, df[gap])
    print(f"\n{gap}: pooled rho={r:.2f} (p={p:.3f}, n={len(df)})")
    for o, d in df.groupby("opt"):
        r, p = spearmanr(d.lambda_max, d[gap])
        print(f"  {o}: rho={r:.2f} (p={p:.3f}, n={len(d)})")
    pr = partial_spearman(df, "lambda_max", gap, ["bs", "lr", "w_norm" , "epochs_used"])
    print(f"  pooled, controlling for bs, lr, weight norm , epochs_used: {pr:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, gap, label in zip(axes, ["gap_acc", "gap_loss"],
                          ["train acc - test acc", "test loss - train loss"]):
    for o, d in df.groupby("opt"):
        for bs, m in [(128, "o"), (512, "s")]:
            s = d[d.bs == bs]
            ax.scatter(s.lambda_max, s[gap], label=f"{o} bs{bs}", marker=m)
    ax.set_xlabel("top Hessian eigenvalue"); ax.set_ylabel(label)
axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig("sharpness_vs_gap.png", dpi=200)
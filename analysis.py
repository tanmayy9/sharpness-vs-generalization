import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import spearmanr

df = pd.read_csv("results.csv")
df = df[df.reached_thr & df.hess_converged & np.isfinite(df.lambda_max)]
print("runs used:", len(df))

df["lr_over_bs"] = df.lr / df.bs
df["cfg"] = df.opt + df.lr.astype(str) + df.bs.astype(str)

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
    pr = partial_spearman(df, "lambda_max", gap, ["bs", "lr", "w_norm", "epochs_used"])
    print(f"  pooled, controlling for bs, lr, weight norm, epochs_used: {pr:.2f}")
    pr2 = partial_spearman(df, "lambda_max", gap, ["lr_over_bs", "w_norm", "epochs_used"])
    print(f"  pooled, controlling for lr/bs, weight norm, epochs_used: {pr2:.2f}")

# within-config (across seeds) and config-level (means) correlations, for gap_acc
a = df.lambda_max - df.groupby("cfg").lambda_max.transform("mean")
b = df.gap_acc - df.groupby("cfg").gap_acc.transform("mean")
print("\nwithin-config (gap_acc):", spearmanr(a, b))
m = df.groupby("cfg")[["lambda_max", "gap_acc"]].mean()
print("config-level (gap_acc):", spearmanr(m.lambda_max, m.gap_acc), "n =", len(m))

# plot: colour = optimizer, marker = batch size
colors = {"sgd": "tab:green", "adam": "tab:blue", "sam": "tab:orange"}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, gap, label in zip(axes, ["gap_acc", "gap_loss"],
                          ["train acc - test acc", "test loss - train loss"]):
    for o, d in df.groupby("opt"):
        for bs, mk in [(128, "o"), (512, "s")]:
            s = d[d.bs == bs]
            ax.scatter(s.lambda_max, s[gap], c=colors[o], marker=mk, label=f"{o} bs{bs}")
    ax.set_xlabel("top Hessian eigenvalue")
    ax.set_ylabel(label)
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig("sharpness_vs_gap.png", dpi=200)

g = df.groupby("cfg").agg(lam=("lambda_max", "mean"), lam_sd=("lambda_max", "std"),
                          gap=("gap_acc", "mean"), gap_sd=("gap_acc", "std"),
                          opt=("opt", "first"), bs=("bs", "first")).reset_index()
fig, ax = plt.subplots(figsize=(5, 4))
for _, r in g.iterrows():
    ax.errorbar(r.lam, r.gap, xerr=r.lam_sd, yerr=r.gap_sd, c=colors[r.opt],
                marker="o" if r.bs == 128 else "s", capsize=2)
ax.set_xlabel("top Hessian eigenvalue (mean over 3 seeds)")
ax.set_ylabel("train acc - test acc (mean)")
fig.tight_layout(); fig.savefig("config_level.png", dpi=200)
import argparse, csv, itertools, json, math, os, time
import torch
from torch.utils.data import TensorDataset, DataLoader
from cnn import load_data, make_cnn, evaluate, loss_fn, dev
from hessian import top_eigenvalue

FIELDS = ["run_id", "opt", "lr", "bs", "seed", "epochs_used", "reached_thr", "tr_l", "tr_a",
          "va_l", "va_a", "te_l", "te_a", "gap_loss", "gap_acc", "w_norm", "lambda_max",
          "hess_iters", "hess_converged", "time_s"]

def sam_step(model, opt, xb, yb, rho):
    loss_fn(model(xb), yb).backward()
    params = [p for p in model.parameters() if p.grad is not None]
    gnorm = torch.sqrt(sum((p.grad ** 2).sum() for p in params))
    eps = [rho * p.grad / (gnorm + 1e-12) for p in params]
    with torch.no_grad():
        for p, e in zip(params, eps): p.add_(e)       # climb to w + eps
    opt.zero_grad()
    loss_fn(model(xb), yb).backward()                 # gradient at the perturbed point
    with torch.no_grad():
        for p, e in zip(params, eps): p.sub_(e)       # come back to w
    opt.step()                                        # step with that gradient

def run_one(name, lr, bs, seed, cfg, sub_dl, ckpt_dir):
    t0 = time.time()
    torch.manual_seed(seed)
    train_dl, val_dl, test_dl = load_data(bs, seed)
    model = make_cnn().to(dev)
    opt = (torch.optim.Adam(model.parameters(), lr=lr) if name == "adam"
           else torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg["momentum"]))
    reached = False
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        for xb, yb in train_dl:
            opt.zero_grad()
            if name == "sam":
                sam_step(model, opt, xb, yb, cfg["rho"])
            else:
                loss_fn(model(xb), yb).backward()
                opt.step()
        if ep >= cfg["min_epochs"]:
            now_l, _ = evaluate(model, train_dl)
            if not math.isfinite(now_l):          # diverged
                break
            if now_l < cfg["train_loss_threshold"]:
                reached = True
                break
    tr_l, tr_a = evaluate(model, train_dl)
    va_l, va_a = evaluate(model, val_dl)
    te_l, te_a = evaluate(model, test_dl)
    w_norm = torch.sqrt(sum((p ** 2).sum() for p in model.parameters())).item()
    lam, iters = float("nan"), 0
    if math.isfinite(te_l):                           # skip Hessian if training diverged
        model.eval()
        lam, iters = top_eigenvalue(model, sub_dl, dev, max_iter=500, tol=1e-5)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, f"{name}_lr{lr}_bs{bs}_s{seed}.pt"))
    return dict(opt=name, lr=lr, bs=bs, seed=seed, epochs_used=ep, reached_thr=reached, tr_l=tr_l, tr_a=tr_a,
                va_l=va_l, va_a=va_a, te_l=te_l, te_a=te_a, gap_loss=te_l - tr_l,
                gap_acc=tr_a - te_a, w_norm=w_norm, lambda_max=lam, hess_iters=iters,
                hess_converged=iters < 500 and math.isfinite(lam), time_s=time.time() - t0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="out")
    ap.add_argument("--epochs", type=int, default=None)   # for a quick pilot
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    if a.epochs: cfg["max_epochs"] = a.epochs
    os.makedirs(os.path.join(a.out, "ckpt"), exist_ok=True)
    csv_path = os.path.join(a.out, "results.csv")

    done = set()
    if os.path.exists(csv_path):
        done = {r["run_id"] for r in csv.DictReader(open(csv_path))}

    # fixed Hessian subset, identical for every run (the train/val split is fixed too)
    train_dl, _, _ = load_data(128, 0)
    X, y = train_dl.dataset.tensors
    idx = torch.randperm(len(y), generator=torch.Generator().manual_seed(123))[:cfg["hessian_subset"]].to(X.device)
    sub_dl = DataLoader(TensorDataset(X[idx], y[idx]), batch_size=500)

    jobs = [(o, lr, bs, s) for o, lrs in cfg["optimizers"].items()
            for lr, bs, s in itertools.product(lrs, cfg["batch_sizes"], cfg["seeds"])]
    for name, lr, bs, seed in jobs:
        rid = f"{name}_lr{lr}_bs{bs}_s{seed}"
        if rid in done:
            continue
        row = run_one(name, lr, bs, seed, cfg, sub_dl, os.path.join(a.out, "ckpt"))
        row["run_id"] = rid
        new = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new: w.writeheader()
            w.writerow(row); f.flush(); os.fsync(f.fileno())
        print(rid, f"lam={row['lambda_max']:.2f} gap={row['gap_loss']:.3f} {row['time_s']:.0f}s", flush=True)
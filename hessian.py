import json
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from cnn import load_data, make_cnn, evaluate, dev

def hvp(model, loader, v, device):
    params = [p for p in model.parameters() if p.requires_grad]
    total, n = [torch.zeros_like(p) for p in params], 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y, reduction="sum")
        grads = torch.autograd.grad(loss, params, create_graph=True)
        gv = sum((g * vi).sum() for g, vi in zip(grads, v))
        for t, h in zip(total, torch.autograd.grad(gv, params)):
            t += h
        n += len(y)
    return [t / n for t in total]

def normalize(v):
    norm = torch.sqrt(sum((x * x).sum() for x in v))
    return [x / norm for x in v]

def top_eigenvalue(model, loader, device, max_iter=500, tol=1e-5, verbose=False):
    torch.manual_seed(0)
    v = normalize([torch.randn_like(p) for p in model.parameters() if p.requires_grad])
    old = None
    for i in range(1, max_iter + 1):
        Hv = hvp(model, loader, v, device)
        lam = sum((a * b).sum() for a, b in zip(v, Hv)).item()
        if verbose:
            print(i, lam)
        if old is not None and abs(lam - old) / (abs(old) + 1e-12) < tol:
            break
        old, v = lam, normalize(Hv)
    return lam, i

if __name__ == "__main__":
    train_dl, val_dl, test_dl = load_data(batch_size=128, seed=0)
    X, y = train_dl.dataset.tensors
    idx = torch.randperm(len(y), generator=torch.Generator().manual_seed(123))[:2000].to(X.device)
    sub_dl = DataLoader(TensorDataset(X[idx], y[idx]), batch_size=500)

    results = {}
    for ckpt in ["sgd_lr0.01_bs128_s0.pt", "adam_lr0.001_bs128_s0.pt"]:
        model = make_cnn().to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        model.eval()
        print(ckpt, "test acc:", evaluate(model, test_dl)[1])
        lam, iters = top_eigenvalue(model, sub_dl, dev, verbose=True)
        results[ckpt] = {"lambda_max": lam, "iters": iters, "subset": 2000}

    json.dump(results, open("hessian_results.json", "w"), indent=2)
import torch, torch.nn as nn, torch.nn.functional as F
from torch.func import functional_call
from torch.utils.data import TensorDataset, DataLoader
from hessian import top_eigenvalue

torch.manual_seed(0)
X = torch.randn(100, 5)
y = torch.randint(0, 3, (100,))
model = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 3))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(300):
    opt.zero_grad()
    F.cross_entropy(model(X), y).backward()
    opt.step()

names = [n for n, _ in model.named_parameters()]
shapes = [p.shape for p in model.parameters()]
sizes = [p.numel() for p in model.parameters()]
flat = torch.cat([p.detach().flatten() for p in model.parameters()])

def loss_of(w):
    parts = torch.split(w, sizes)
    params = {n: part.view(s) for n, part, s in zip(names, parts, shapes)}
    return F.cross_entropy(functional_call(model, params, (X,)), y)

H = torch.autograd.functional.hessian(loss_of, flat)
eig = torch.linalg.eigvalsh(H)
exact_top = eig[eig.abs().argmax()].item()   # largest magnitude, as power iteration finds

loader = DataLoader(TensorDataset(X, y), batch_size=100)
est, iters = top_eigenvalue(model, loader, "cpu", max_iter=2000, tol=1e-6)
print(f"exact: {exact_top:.6f}   power iteration: {est:.6f}   ({iters} iterations)")
assert abs(est - exact_top) / abs(exact_top) < 1e-3, "mismatch"
print("OK")
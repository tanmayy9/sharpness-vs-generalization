import torch, torch.nn as nn, torchvision, copy, json
from torch.utils.data import TensorDataset, DataLoader, random_split

dev = "cuda" if torch.cuda.is_available() else "cpu"   # use Colab GPU for this

def load_data(batch_size, seed):
    tr = torchvision.datasets.CIFAR10("data", train=True, download=True)
    te = torchvision.datasets.CIFAR10("data", train=False, download=True)
    f = lambda d: (torch.tensor(d.data).permute(0,3,1,2).float()/255, torch.tensor(d.targets))
    (X, y), (Xte, yte) = f(tr), f(te)
    g = torch.Generator().manual_seed(0)              # FIXED split, same for every run
    tr_idx, va_idx = random_split(range(50000), [45000, 5000], generator=g)
    Xtr, ytr, Xva, yva = X[tr_idx.indices], y[tr_idx.indices], X[va_idx.indices], y[va_idx.indices]
    mean, std = Xtr.mean((0,2,3), keepdim=True), Xtr.std((0,2,3), keepdim=True)
    norm = lambda a: ((a-mean)/std).to(dev)
    mk = lambda a, b, shuf: DataLoader(TensorDataset(norm(a), b.to(dev)), batch_size=batch_size if shuf else 1000,
                                       shuffle=shuf, generator=torch.Generator().manual_seed(seed) if shuf else None)
    return mk(Xtr,ytr,True), mk(Xva,yva,False), mk(Xte,yte,False)

def make_cnn():
    return nn.Sequential(
        nn.Conv2d(3,32,3,padding=1), nn.ReLU(),
        nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 16x16
        nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 8x8
        nn.Conv2d(128,128,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 4x4
        nn.Flatten(), nn.Linear(128*16, 256), nn.ReLU(), nn.Linear(256,10))

loss_fn = nn.CrossEntropyLoss()

@torch.no_grad()
def evaluate(model, dl):
    model.eval(); L=C=N=0
    for xb,yb in dl:
        out = model(xb); L += loss_fn(out,yb).item()*len(yb); C += (out.argmax(1)==yb).sum().item(); N += len(yb)
    return L/N, C/N

def run(opt_name, lr, batch_size, seed, epochs=30):
    torch.manual_seed(seed)
    train_dl, val_dl, test_dl = load_data(batch_size, seed)
    model = make_cnn().to(dev)
    opt = (torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9) if opt_name=="sgd"
           else torch.optim.Adam(model.parameters(), lr=lr))
    log, best_va = [], -1
    for ep in range(epochs):
        model.train()
        for xb,yb in train_dl:
            opt.zero_grad(); loss_fn(model(xb),yb).backward(); opt.step()
        tr_l, tr_a = evaluate(model, train_dl)       # train metrics in eval mode, clean numbers
        va_l, va_a = evaluate(model, val_dl)
        te_l, te_a = evaluate(model, test_dl)
        log.append(dict(ep=ep, tr_l=tr_l, tr_a=tr_a, va_l=va_l, va_a=va_a, te_l=te_l, te_a=te_a))
        if va_a > best_va:                           # select checkpoint by VALIDATION only
            best_va = va_a; torch.save(model.state_dict(), f"{opt_name}_lr{lr}_bs{batch_size}_s{seed}.pt")
    return log
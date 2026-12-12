import torch

def top_eigenvalue(loss, params, iters=100, tol=1e-3):
    # gradient computed once, graph kept for repeated differentiation
    grads = torch.autograd.grad(loss, params, create_graph=True)

    def hvp(v):
        dot = sum((g * x).sum() for g, x in zip(grads, v))
        return torch.autograd.grad(dot, params, retain_graph=True)

    def norm(v):
        return torch.sqrt(sum((x ** 2).sum() for x in v))

    v = [torch.randn_like(p) for p in params]
    n = norm(v); v = [x / n for x in v]

    lam_old = None
    for _ in range(iters):
        Hv = hvp(v)
        lam = sum((h * x).sum() for h, x in zip(Hv, v)).item()  # Rayleigh quotient
        n = norm(Hv); v = [h.detach() / n for h in Hv]
        if lam_old is not None and abs(lam - lam_old) < tol * abs(lam_old):
            break
        lam_old = lam
    return lam, v
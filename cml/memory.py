import numpy as np
import torch


def read(matrix, query):
    return (matrix @ query.unsqueeze(-1)).squeeze(-1)


def correction(matrix, key, value, lam, beta):
    pre = matrix * lam
    return pre, beta * (value - read(pre, key))


def delta_step(M, k, v, a, lam, beta, *, valid=True):
    pre, residual = correction(M, k, v, lam, beta)
    strength = torch.as_tensor(a, dtype=M.dtype, device=M.device)
    updated = pre + (strength.unsqueeze(-1) * residual).unsqueeze(-1) * k.unsqueeze(-2)
    if isinstance(valid, bool):
        return updated if valid else M
    return torch.where(valid[..., None, None], updated, M)


def reference_step(M, k, v, a, lam, beta):
    pre = lam * M
    return pre + (a * beta) * np.outer(v - pre @ k, k)

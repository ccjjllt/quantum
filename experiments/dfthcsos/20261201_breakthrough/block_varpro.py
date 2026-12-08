"""FP64 PyTorch kernels for one DFTHC block with fixed other factors.

u has B unit orbital rows. In lower-triangle svec order, P has shape (M,B)
with sqrt(2) on off-diagonals, M=N(N+1)/2. Columns of X=P@w are factors.
Use a symmetric T_pair on u.device, with other=(M,K) holding every factor
outside this block. Pass other=None if target is already the block residual.
"""

import math

import torch


def _pair_atoms(u):
    u = u.to(torch.float64)
    if u.ndim != 2 or min(u.shape) < 1:
        raise ValueError("u must have shape (B,N) with positive dimensions")
    norms = torch.linalg.vector_norm(u, dim=1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=1e-10, rtol=1e-10):
        raise ValueError("normalize the orbital rows in FP64 before calling")
    n = u.shape[1]
    i, j = torch.tril_indices(n, n, device=u.device)
    scale = 1.0 + (math.sqrt(2.0) - 1.0) * (i != j).to(u.dtype)
    p = ((u[:, i] * u[:, j]) * scale).T.contiguous()
    return u, p, i, j, scale


def _fp64(a, like):
    return a.to(device=like.device, dtype=torch.float64)


@torch.no_grad()
def block_best_response(u, target, copies, *, other=None, rtol=None):
    """Return (w, X, numerical_atom_rank) minimizing squared two-body error.

    The solution has shape (B,copies) even when the available PSD rank is
    smaller. SVD of the thin QR triangle gives minimum-norm coefficients for
    redundant atoms. rtol truncates singular values relative to the largest.
    """
    if not isinstance(copies, int) or copies < 1:
        raise ValueError("copies must be a positive integer")
    if rtol is not None and not 0 <= rtol < 1:
        raise ValueError("rtol must be in [0,1)")
    _, p, _, _, _ = _pair_atoms(u)
    target = _fp64(target, p)
    q, r = torch.linalg.qr(p, mode="reduced")
    left, s, vh = torch.linalg.svd(r, full_matrices=False)
    if rtol is None:
        rtol = max(p.shape) * torch.finfo(p.dtype).eps
    rank = int((s > rtol * s[0]).sum().item())
    basis = q @ left[:, :rank]
    h = basis.T @ (target @ basis)
    if other is not None:
        cross = basis.T @ _fp64(other, p)
        h -= cross @ cross.T
    eig, vec = torch.linalg.eigh((h + h.T) * 0.5)
    k = min(copies, rank)
    y = vec[:, -k:] * eig[-k:].clamp_min(0).sqrt()
    w = p.new_zeros((p.shape[1], copies))
    w[:, :k] = vh[:rank].T @ (y / s[:rank, None])
    return w, p @ w, rank


@torch.no_grad()
def sphere_gradient(u, w, target, *, other=None):
    """Gradient of squared error in the tangent space at the orbital rows.

    With best-response w this is the envelope gradient at differentiable
    points of the reduced objective. Do not differentiate through the eigensolve.
    """
    u, p, i, j, scale = _pair_atoms(u)
    w = _fp64(w, p)
    x = p @ w
    ex = x @ (x.T @ x) - _fp64(target, p) @ x
    if other is not None:
        other = _fp64(other, p)
        ex += other @ (other.T @ x)
    packed = (4.0 * (ex @ w.T)).T / scale
    b, n = u.shape
    sym = u.new_empty((b, n, n))
    sym[:, i, j] = packed
    sym[:, j, i] = packed
    g = 2.0 * (sym @ u.unsqueeze(-1)).squeeze(-1)
    return g - (g * u).sum(dim=1, keepdim=True) * u


@torch.no_grad()
def direct_error2(x, target, *, rows_per_tile=256):
    """Frobenius error in Ha, with all factors in columns of x (M, RC)."""
    if rows_per_tile < 1:
        raise ValueError("rows_per_tile must be positive")
    x = x.to(torch.float64)
    target = _fp64(target, x)
    total = x.new_zeros(())
    for start in range(0, x.shape[0], rows_per_tile):
        rows = slice(start, start + rows_per_tile)
        delta = x[rows] @ x.T - target[rows]
        total += delta.square().sum()
    return total.sqrt()

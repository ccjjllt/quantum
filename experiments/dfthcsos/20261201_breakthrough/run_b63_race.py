#!/usr/bin/env python3
"""Colab T4 Track A: B=63, sel=10 Triple Log2 Cliff multi-shape continuous VarPro race.

Runs on Tesla T4 (PyTorch FP64) using exact 2926x2926 shifted TEI T_pair.
Races candidate shapes:
  1. (15, 63, 29)  RC=435, Xo=511, nvec=1021 (sel=10), T_heur=4792, Q=386
  2. (14, 63, 31)  RC=434, Xo=510, nvec= 958 (sel=10), T_heur=4787, Q=386
  3. (15, 63, 36)  RC=540, Xo=616, nvec=1021 (sel=10), T_heur=5300, Q=389
  4. (15, 63, 44)  RC=660, Xo=736, nvec=1021 (sel=10), T_heur=5831, Q=389
  5. (20, 47, 27)  RC=540, Xo=616, nvec=1016 (sel=10), T_heur=4696, Q=389
  6. (12, 79, 36)  RC=432, Xo=508, nvec=1024 (sel=10), T_heur=5266, Q=405

Stage 1: Compare spectral eigenmatrix clustering init vs V91 warm-split init.
Stage 2: Fast Block-VarPro + Riemannian BB/Adam on sphere (S^75)^B to drive error_2 < 16 mHa.
Stage 3: Jacobi orthogonal C x C gauge + exact W offset + joint (U, w, W) lambda_eff refinement.
Checkpoints every shape & every 50 sweeps to /content/b63_ckpts/.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/content/b63_ckpts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"[start] device={DEVICE}, torch={torch.__version__}", flush=True)

# ---------------------------------------------------------------------------
# Load exact FeMoCo data
# ---------------------------------------------------------------------------
t0 = time.time()
fe = np.load("/content/femoco_exact.npz", allow_pickle=False)
v91 = np.load("/content/v91_diag.npz", allow_pickle=False)

N = 76
M = N * (N + 1) // 2  # 2926
pair_rows = torch.tensor(fe["pair_rows"], dtype=torch.long, device=DEVICE)
pair_cols = torch.tensor(fe["pair_cols"], dtype=torch.long, device=DEVICE)
pair_scale = torch.tensor(fe["pair_scale"], dtype=torch.float64, device=DEVICE)

# Unpack exact symmetric T_pair (2926, 2926) fp64 on GPU
tril_i, tril_j = np.tril_indices(M)
T_np = np.zeros((M, M), dtype=np.float64)
T_np[tril_i, tril_j] = fe["T_pair_tril"]
T_np[tril_j, tril_i] = fe["T_pair_tril"]
T_pair = torch.tensor(T_np, dtype=torch.float64, device=DEVICE)
del T_np

eigvals_all = fe["eigvals_all"].astype(np.float64)
eigvecs_top650 = fe["eigvecs_top650"].astype(np.float64)  # (650, 2926)
X_v91_pair = v91["X_v91_pair"].astype(np.float64)         # (9, 46, 2926)

h1_thc = torch.tensor(fe["h1_thc"], dtype=torch.float64, device=DEVICE)
S_mat = torch.tensor(fe["S"], dtype=torch.float64, device=DEVICE)
beta_1 = float(fe["beta_1"])
ecore = float(fe["ecore"])
electrons = int(fe["electrons"])
energy_upper = float(fe["energy_upper"])
H1_I_fixed = fe["H1_I"]
Hsym_lower_fixed = fe["Hsym_lower"]

h1_base = h1_thc - 0.5 * electrons * S_mat + beta_1 * torch.eye(N, dtype=torch.float64, device=DEVICE)

# ---------------------------------------------------------------------------
# Exact FP64 Block-VarPro & Metric Primitives
# ---------------------------------------------------------------------------
def pair_atoms_block(u: torch.Tensor) -> torch.Tensor:
    """u: (B, N) unit rows -> P: (M, B) orthonormalized pair atoms."""
    return ((u[:, pair_rows] * u[:, pair_cols]) * pair_scale[None, :]).T.contiguous()


def build_all_X(U: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """U: (R, B, N), w: (R, B, C) -> X_all: (M, R*C)."""
    R, B, C = w.shape
    Xs = []
    for r in range(R):
        P = pair_atoms_block(U[r])  # (M, B)
        Xs.append(P @ w[r])         # (M, C)
    return torch.cat(Xs, dim=1)     # (M, R*C)


@torch.no_grad()
def direct_error2(X_all: torch.Tensor, rows_per_tile: int = 256) -> float:
    """Exact Frobenius error_2 in Ha without cancellation."""
    total = X_all.new_zeros(())
    for start in range(0, M, rows_per_tile):
        sl = slice(start, min(start + rows_per_tile, M))
        delta = X_all[sl] @ X_all.T - T_pair[sl]
        total += delta.square().sum()
    return float(total.sqrt().item())


@torch.no_grad()
def block_best_response(u: torch.Tensor, copies: int, other: torch.Tensor | None = None, rtol: float = 1e-12):
    """Exact global optimal w (B, C) minimizing ||P w w^T P^T + other other^T - T_pair||_F^2."""
    P = pair_atoms_block(u)  # (M, B)
    q, rmat = torch.linalg.qr(P, mode="reduced")
    left, s, vh = torch.linalg.svd(rmat, full_matrices=False)
    rank = int((s > rtol * s[0]).sum().item())
    rank = max(rank, 1)
    basis = q @ left[:, :rank]  # (M, rank)
    h = basis.T @ (T_pair @ basis)
    if other is not None and other.shape[1] > 0:
        cross = basis.T @ other
        h = h - cross @ cross.T
    h = 0.5 * (h + h.T)
    eig, vec = torch.linalg.eigh(h)
    k = min(copies, rank)
    y = vec[:, -k:] * eig[-k:].clamp_min(0.0).sqrt()
    w = P.new_zeros((P.shape[1], copies))
    w[:, :k] = vh[:rank].T @ (y / s[:rank, None])
    return w, P @ w, rank


@torch.no_grad()
def sphere_gradient_block(u: torch.Tensor, w: torch.Tensor, other: torch.Tensor | None = None):
    """Exact tangent gradient of ||X X^T + other other^T - T_pair||_F^2 wrt u (B, N) on (S^{N-1})^B."""
    P = pair_atoms_block(u)  # (M, B)
    X = P @ w                # (M, C)
    ex = X @ (X.T @ X) - T_pair @ X
    if other is not None and other.shape[1] > 0:
        ex = ex + other @ (other.T @ X)
    packed = (4.0 * (ex @ w.T)).T / pair_scale[None, :]  # (B, M)
    B = u.shape[0]
    sym = u.new_empty((B, N, N))
    sym[:, pair_rows, pair_cols] = packed
    sym[:, pair_cols, pair_rows] = packed
    g = 2.0 * torch.bmm(sym, u.unsqueeze(-1)).squeeze(-1)
    return g - (g * u).sum(dim=1, keepdim=True) * u


@torch.no_grad()
def evaluate_metrics(U: torch.Tensor, w: torch.Tensor, W_off: torch.Tensor) -> dict:
    """Compute exact error_2, Lambda, E_SOS, E_gap, lambda_eff."""
    R, B, C = w.shape
    Un = U / torch.linalg.vector_norm(U, dim=2, keepdim=True)
    X_all = build_all_X(Un, w)
    e2 = direct_error2(X_all)

    # Rebuild h1_prime = h1_base - sum_{rc} W_{rc} X_{rc}
    X_pair_rc = X_all.T.reshape(R, C, M)
    wx_pair = torch.einsum("rc,rcm->m", W_off, X_pair_rc) / pair_scale
    wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
    wx_mat[pair_rows, pair_cols] = wx_pair
    wx_mat[pair_cols, pair_rows] = wx_pair
    h1_prime = h1_base - wx_mat
    evals = torch.linalg.eigvalsh(0.5 * (h1_prime + h1_prime.T))

    lam_h1 = float(evals.abs().sum().item())
    tr_h1 = float(evals.sum().item())
    w_B = W_off + w.sum(dim=1)
    lam_h2 = float((0.25 * (w.abs().sum(dim=1) + w_B.abs()).square().sum()).item())
    Lambda = lam_h1 + lam_h2
    e_sos = float(ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_off.square().sum().item())
    e_gap = float(energy_upper - e_sos)
    if 0.0 < e_gap < 2.0 * Lambda:
        lam_eff = math.sqrt(e_gap * (2.0 * Lambda - e_gap))
    else:
        lam_eff = float("nan")
    return {
        "error_2_mha": 1e3 * e2,
        "Lambda": Lambda,
        "lam_h1": lam_h1,
        "lam_h2": lam_h2,
        "E_SOS": e_sos,
        "E_gap": e_gap,
        "lambda_eff": lam_eff,
    }


@torch.no_grad()
def jacobi_gauge_sweep(w: torch.Tensor, W_off: torch.Tensor, n_sweeps: int = 12):
    """Exact orthogonal C x C right-multiplication per rho minimizing Lambda_H2 at 0 error_2/E_gap cost."""
    w = w.clone()
    W_off = W_off.clone()
    R, B, C = w.shape
    # Work on CPU/GPU with vectorized angle grid per pair (fast enough: R=15, C=29..44)
    angles = torch.linspace(-0.25 * math.pi, 0.25 * math.pi, 33, device=DEVICE, dtype=torch.float64)
    cos_g = torch.cos(angles)
    sin_g = torch.sin(angles)
    for r in range(R):
        wr = w[r]          # (B, C)
        wBr = W_off[r] + wr.sum(dim=0)  # (C,)
        # Combine into (B+1, C) so cost of column c is (sum |M[:, c]|)^2!
        Mmat = torch.cat([wr, wBr.unsqueeze(0)], dim=0)  # (B+1, C)
        for sw in range(n_sweeps):
            improved = False
            for i in range(C):
                for j in range(i + 1, C):
                    a = Mmat[:, i]
                    b = Mmat[:, j]
                    # Evaluate 33 angles at once
                    # a' = c*a - s*b, b' = s*a + c*b
                    ap = a[:, None] * cos_g[None, :] - b[:, None] * sin_g[None, :]
                    bp = a[:, None] * sin_g[None, :] + b[:, None] * cos_g[None, :]
                    cost = ap.abs().sum(dim=0).square() + bp.abs().sum(dim=0).square()
                    best_idx = int(torch.argmin(cost).item())
                    c0 = float((a.abs().sum().square() + b.abs().sum().square()).item())
                    if float(cost[best_idx].item()) < c0 - 1e-10:
                        # Local fine grid around best_idx
                        th0 = float(angles[best_idx].item())
                        fine = torch.linspace(th0 - math.pi / 32, th0 + math.pi / 32, 33, device=DEVICE, dtype=torch.float64)
                        cf, sf = torch.cos(fine), torch.sin(fine)
                        apf = a[:, None] * cf[None, :] - b[:, None] * sf[None, :]
                        bpf = a[:, None] * sf[None, :] + b[:, None] * cf[None, :]
                        costf = apf.abs().sum(dim=0).square() + bpf.abs().sum(dim=0).square()
                        bi = int(torch.argmin(costf).item())
                        c_opt, s_opt = cf[bi], sf[bi]
                        Mmat[:, i] = c_opt * a - s_opt * b
                        Mmat[:, j] = s_opt * a + c_opt * b
                        W_i, W_j = W_off[r, i].clone(), W_off[r, j].clone()
                        W_off[r, i] = c_opt * W_i - s_opt * W_j
                        W_off[r, j] = s_opt * W_i + c_opt * W_j
                        improved = True
            if not improved:
                break
        w[r] = Mmat[:B]
    return w, W_off


def fit_W_offset(U: torch.Tensor, w: torch.Tensor, n_steps: int = 400, gap_target: float = 3.920):
    """Optimize W_off (R, C) holding (U, w) fixed to minimize lambda_eff subject to E_gap >= gap_target."""
    R, B, C = w.shape
    Un = U / torch.linalg.vector_norm(U, dim=2, keepdim=True)
    with torch.no_grad():
        X_all = build_all_X(Un, w).detach()
        X_pair_rc = X_all.T.reshape(R, C, M)
        # Initialize W_off = -sum(w, dim=1) (zero w_B) or small scale
        W_init = -w.sum(dim=1).clone()
        # Scale down if E_gap would be huge or negative
        w_l1 = w.abs().sum(dim=1).detach()  # (R, C)
        w_sum = w.sum(dim=1).detach()       # (R, C)

    W_param = W_init.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([W_param], lr=0.5, max_iter=n_steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        wx_pair = torch.einsum("rc,rcm->m", W_param, X_pair_rc) / pair_scale
        wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_prime = h1_base - wx_mat
        evals = torch.linalg.eigvalsh(0.5 * (h1_prime + h1_prime.T))
        lam_h1 = torch.sqrt(evals.square() + 1e-12).sum()
        tr_h1 = evals.sum()
        w_B = W_param + w_sum
        lam_h2 = 0.25 * (w_l1 + torch.sqrt(w_B.square() + 1e-12)).square().sum()
        Lambda = lam_h1 + lam_h2
        e_sos = ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_param.square().sum()
        e_gap = energy_upper - e_sos
        # Smooth objective: minimize E_gap*(2*Lambda - E_gap) + strong barrier for E_gap >= gap_target
        pen_gap = 5e4 * torch.relu(gap_target - e_gap).square() + 5e4 * torch.relu(e_gap - 1.9 * Lambda).square()
        rad = torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0)
        loss = torch.sqrt(rad) + pen_gap
        loss.backward()
        return loss

    opt.step(closure)
    return W_param.detach()


# Verify baseline at startup
v91_U = torch.tensor(v91["u_all_decoded"][N:].reshape(9, 127, N), dtype=torch.float64, device=DEVICE)
v91_w = torch.tensor(v91["W"], dtype=torch.float64, device=DEVICE)
v91_W_off = torch.tensor(v91["H2_I"], dtype=torch.float64, device=DEVICE) - v91_w.sum(dim=1)
bm = evaluate_metrics(v91_U, v91_w, v91_W_off)
print(f"[{time.time()-t0:.1f}s] Baseline V91 exact GPU check: {bm}", flush=True)
assert abs(bm["error_2_mha"] - 20.0) < 1e-3, f"Baseline check failed: {bm}"

# ---------------------------------------------------------------------------
# Spectral-Clustered & V91-Split Initializers
# ---------------------------------------------------------------------------
def unpack_sym_mats(vecs_pair: np.ndarray) -> np.ndarray:
    """(K, M) -> (K, N, N) symmetric matrices."""
    K = vecs_pair.shape[0]
    r_np, c_np, sc_np = fe["pair_rows"], fe["pair_cols"], fe["pair_scale"]
    scaled = vecs_pair / sc_np[None, :]
    mats = np.zeros((K, N, N), dtype=np.float64)
    mats[:, r_np, c_np] = scaled
    mats[:, c_np, r_np] = scaled
    return mats


def balanced_subspace_cluster(mats: np.ndarray, R: int, C: int, seed: int = 0) -> list[list[int]]:
    """Cluster K = R*C symmetric matrices into R balanced groups of size C by orbital subspace affinity."""
    rng = np.random.default_rng(seed)
    K = mats.shape[0]
    # Compute normalized M^2 (captures orbital support & eigenspace regardless of eigenvalue signs!)
    M2 = np.einsum("kij,kjl->kil", mats, mats)  # (K, N, N)
    norms = np.linalg.norm(M2.reshape(K, -1), axis=1, keepdims=True) + 1e-15
    F = M2.reshape(K, -1) / norms  # (K, N*N) unit vectors representing orbital eigenspaces

    # K-means++ initialization on F
    centers = [F[0].copy()]
    for _ in range(1, R):
        sims = F @ np.stack(centers, axis=1)  # (K, len)
        d2 = np.maximum(0.0, 1.0 - sims.max(axis=1))
        probs = d2 / (d2.sum() + 1e-15)
        centers.append(F[rng.choice(K, p=probs)].copy())
    centers = np.stack(centers, axis=0)  # (R, N*N)

    # Balanced assignment (greedy by descending affinity margin, 15 iterations)
    weights = np.linalg.norm(mats.reshape(K, -1), axis=1)
    order_w = np.argsort(-weights)
    for _ in range(15):
        sims = F @ centers.T  # (K, R)
        groups = [[] for _ in range(R)]
        for k in order_w:
            for r in np.argsort(-sims[k]):
                if len(groups[r]) < C:
                    groups[r].append(int(k))
                    break
        for r in range(R):
            w_sub = weights[groups[r]][:, None]
            c_new = (w_sub * F[groups[r]]).sum(axis=0)
            centers[r] = c_new / (np.linalg.norm(c_new) + 1e-15)
    return groups


def init_U_from_mats(mats: np.ndarray, groups: list[list[int]], B: int, seed: int = 0) -> torch.Tensor:
    """For each group rho, extract B unit orbital vectors capturing the principal eigenspace of the group's matrices."""
    rng = np.random.default_rng(seed)
    R = len(groups)
    U_init = np.zeros((R, B, N), dtype=np.float64)
    for r, idxs in enumerate(groups):
        # Weighted sum of M_k^2 -> top min(B, N) eigenvectors!
        Gmat = np.zeros((N, N), dtype=np.float64)
        for k in idxs:
            Gmat += mats[k] @ mats[k]
        ev, evec = np.linalg.eigh(0.5 * (Gmat + Gmat.T))
        evec = evec[:, ::-1]  # descending (N, N)
        if B <= N:
            U_init[r] = evec[:, :B].T
        else:
            # Fill N eigenvectors + random weighted combinations of top eigenmatrices' eigenvectors
            U_init[r, :N] = evec.T
            extra = B - N
            # Sample eigenvectors of the largest matrices in the group
            cand = []
            for k in idxs[:min(len(idxs), 8)]:
                _, ek = np.linalg.eigh(mats[k])
                cand.append(ek.T)
            cand = np.concatenate(cand, axis=0)
            pick = rng.choice(len(cand), size=extra, replace=len(cand) < extra)
            U_init[r, N:] = cand[pick] + 0.05 * rng.standard_normal((extra, N))
            U_init[r] /= np.linalg.norm(U_init[r], axis=1, keepdims=True)
    return torch.tensor(U_init, dtype=torch.float64, device=DEVICE)


def make_init_eig(R: int, B: int, C: int, seed: int = 0):
    K = min(R * C, 650)
    vecs = eigvecs_top650[:K] * np.sqrt(np.maximum(eigvals_all[:K], 0.0))[:, None]
    if R * C > K:
        # Pad with tiny random copies if needed
        pad = np.zeros((R * C - K, M), dtype=np.float64)
        vecs = np.concatenate([vecs, pad], axis=0)
    mats = unpack_sym_mats(vecs)
    groups = balanced_subspace_cluster(mats, R, C, seed=seed)
    return init_U_from_mats(mats, groups, B, seed=seed)


def make_init_v91(R: int, B: int, C: int, seed: int = 0):
    X_flat = X_v91_pair.reshape(-1, M)  # (414, M)
    K = R * C
    if K <= len(X_flat):
        norms = np.linalg.norm(X_flat, axis=1)
        idx = np.argsort(-norms)[:K]
        vecs = X_flat[idx]
    else:
        # Take all 414 V91 matrices + top (K - 414) residual eigenmatrices from eigvecs_top650
        extra = K - len(X_flat)
        vecs_extra = eigvecs_top650[380 : 380 + extra] * np.sqrt(np.maximum(eigvals_all[380 : 380 + extra], 0.0))[:, None]
        vecs = np.concatenate([X_flat, vecs_extra], axis=0)
    mats = unpack_sym_mats(vecs)
    groups = balanced_subspace_cluster(mats, R, C, seed=seed)
    return init_U_from_mats(mats, groups, B, seed=seed)


# ---------------------------------------------------------------------------
# Fast Block-VarPro + Sphere BB/Adam Solver
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_block_varpro(
    U: torch.Tensor,
    C: int,
    n_sweeps: int = 250,
    inner_steps: int = 6,
    lr0: float = 0.25,
    tag: str = "",
    target_e2_mha: float = 15.0,
    ckpt_prefix: str = "",
):
    R, B, _ = U.shape
    U = U / torch.linalg.vector_norm(U, dim=2, keepdim=True)
    w = torch.zeros((R, B, C), dtype=torch.float64, device=DEVICE)
    X_blocks = [torch.zeros((M, C), dtype=torch.float64, device=DEVICE) for _ in range(R)]

    # Initial 2 pure best-response sweeps
    for _ in range(2):
        for r in range(R):
            other = torch.cat([X_blocks[j] for j in range(R) if j != r], dim=1)
            w[r], X_blocks[r], _ = block_best_response(U[r], C, other=other)
    X_all = torch.cat(X_blocks, dim=1)
    best_e2 = direct_error2(X_all) * 1e3
    best_U, best_w = U.clone(), w.clone()
    print(f"  [{tag}] init after 2 BR sweeps: e2={best_e2:.4f} mHa", flush=True)

    # Maintain per-block Riemannian Adam moments!
    m_buf = torch.zeros_like(U)
    v_buf = torch.zeros_like(U)
    beta1, beta2, eps = 0.85, 0.99, 1e-12
    step_count = 0
    t_start = time.time()

    for sw in range(1, n_sweeps + 1):
        # Cosine LR decay with gentle warm restarts
        lr = lr0 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * sw / n_sweeps)))
        # Randomize block order for faster mixing
        perm = torch.randperm(R).tolist()
        for r in perm:
            other = torch.cat([X_blocks[j] for j in range(R) if j != r], dim=1)
            # Best response for w[r]
            w[r], X_blocks[r], _ = block_best_response(U[r], C, other=other)
            ur = U[r]
            mr = m_buf[r]
            vr = v_buf[r]
            for it in range(inner_steps):
                step_count += 1
                g = sphere_gradient_block(ur, w[r], other=other)
                # Parallel transport moment to tangent space
                mr = beta1 * (mr - (mr * ur).sum(dim=1, keepdim=True) * ur) + (1.0 - beta1) * g
                vr = beta2 * vr + (1.0 - beta2) * (g * g)
                # Bias correction (effective per-block steps)
                eff_t = (sw - 1) * inner_steps + it + 1
                m_hat = mr / (1.0 - beta1 ** eff_t)
                v_hat = vr / (1.0 - beta2 ** eff_t)
                d = m_hat / (v_hat.sqrt() + eps)
                # Project d to tangent space and clip max per-row step angle to 0.25 rad
                d = d - (d * ur).sum(dim=1, keepdim=True) * ur
                dnorm = torch.linalg.vector_norm(d, dim=1, keepdim=True).clamp_min(1e-12)
                step = lr * d
                snorm = torch.linalg.vector_norm(step, dim=1, keepdim=True)
                scale = torch.clamp(0.20 / snorm.clamp_min(1e-12), max=1.0)
                ur = ur - step * scale
                ur = ur / torch.linalg.vector_norm(ur, dim=1, keepdim=True)
                # Re-solve w[r] halfway through inner steps!
                if it == inner_steps // 2 - 1:
                    w[r], X_blocks[r], _ = block_best_response(ur, C, other=other)
            U[r] = ur
            m_buf[r] = mr
            v_buf[r] = vr
            w[r], X_blocks[r], _ = block_best_response(U[r], C, other=other)

        if sw % 10 == 0 or sw == n_sweeps:
            X_all = torch.cat(X_blocks, dim=1)
            e2_mha = direct_error2(X_all) * 1e3
            if e2_mha < best_e2:
                best_e2 = e2_mha
                best_U, best_w = U.clone(), w.clone()
            elapsed = time.time() - t_start
            print(f"  [{tag}] sw={sw:3d}/{n_sweeps} ({elapsed:5.1f}s) e2={e2_mha:8.4f} mHa (best={best_e2:8.4f} mHa) lr={lr:.4f}", flush=True)
            if ckpt_prefix and sw % 50 == 0:
                np.savez(OUT_DIR / f"{ckpt_prefix}_sw{sw}.npz", U=best_U.cpu().numpy(), W=best_w.cpu().numpy(), e2_mha=best_e2)
            if best_e2 <= target_e2_mha and sw >= 60:
                print(f"  [{tag}] HIT target {target_e2_mha} mHa at sw={sw}!", flush=True)
                break

    return best_U, best_w, best_e2


def joint_lambda_refine(U: torch.Tensor, w: torch.Tensor, W_off: torch.Tensor, e2_cap_mha: float = 16.0, n_steps: int = 300, tag: str = ""):
    """Joint L-BFGS on (U, w, W_off) minimizing lambda_eff + penalty(error_2 > e2_cap) + penalty(E_gap < 3.92)."""
    R, B, C = w.shape
    U_p = U.clone().requires_grad_(True)
    w_p = w.clone().requires_grad_(True)
    W_p = W_off.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([U_p, w_p, W_p], lr=0.4, max_iter=n_steps, history_size=20, line_search_fn="strong_wolfe")
    e2_cap = e2_cap_mha * 1e-3
    gap_target = 3.920
    t_norm2 = float((T_pair * T_pair).sum().item())

    it_cnt = [0]

    def closure():
        opt.zero_grad()
        Un = U_p / torch.linalg.vector_norm(U_p, dim=2, keepdim=True).clamp_min(1e-12)
        # Build X_all (M, RC)
        P_all = ((Un[:, :, pair_rows] * Un[:, :, pair_cols]) * pair_scale[None, None, :])  # (R, B, M)
        X_rc = torch.einsum("rbm,rbc->rcm", P_all, w_p)  # (R, C, M)
        X_flat = X_rc.reshape(R * C, M)                  # (RC, M)

        # Direct tiled Frobenius error^2 (differentiable, zero cancellation!)
        e2_sq = X_flat.new_zeros(())
        for start in range(0, M, 512):
            sl = slice(start, min(start + 512, M))
            delta = X_flat[:, sl].T @ X_flat - T_pair[sl]
            e2_sq = e2_sq + delta.square().sum()
        e2 = torch.sqrt(e2_sq + 1e-18)

        # h1_prime
        wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) / pair_scale
        wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_prime = h1_base - wx_mat
        evals = torch.linalg.eigvalsh(0.5 * (h1_prime + h1_prime.T))

        lam_h1 = torch.sqrt(evals.square() + 1e-10).sum()
        tr_h1 = evals.sum()
        w_l1 = torch.sqrt(w_p.square() + 1e-10).sum(dim=1)
        w_B = W_p + w_p.sum(dim=1)
        lam_h2 = 0.25 * (w_l1 + torch.sqrt(w_B.square() + 1e-10)).square().sum()
        Lambda = lam_h1 + lam_h2
        e_sos = ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_p.square().sum()
        e_gap = energy_upper - e_sos
        rad = torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0)
        lam_eff = torch.sqrt(rad)

        # Strong quadratic barriers for error_2 <= e2_cap and E_gap >= gap_target
        pen_e2 = 2e6 * torch.relu(e2 - e2_cap).square() + 2e4 * torch.relu(e2 - (e2_cap - 5e-4))
        pen_gap = 1e5 * torch.relu(gap_target - e_gap).square()
        loss = lam_eff + pen_e2 + pen_gap
        loss.backward()
        it_cnt[0] += 1
        if it_cnt[0] % 50 == 0:
            print(f"    [{tag} joint] eval={it_cnt[0]:3d} e2={1e3*float(e2):.4f} mHa lam_eff={float(lam_eff):.4f} "
                  f"Lam={float(Lambda):.2f} gap={float(e_gap):.4f}", flush=True)
        return loss

    opt.step(closure)
    Un = (U_p.detach() / torch.linalg.vector_norm(U_p.detach(), dim=2, keepdim=True))
    return Un, w_p.detach(), W_p.detach()


# ---------------------------------------------------------------------------
# Main Multi-Shape Race!
# ---------------------------------------------------------------------------
SHAPES = [
    (15, 63, 29, 250, 14.5),  # Triple Cliff King: T_heur=4792, Q=386, sel=10
    (14, 63, 31, 250, 14.5),  # Co-King: T_heur=4787, Q=386, sel=10
    (15, 63, 36, 220, 14.0),  # High-cap B=63: T_heur=5300, Q=389, sel=10
    (15, 63, 44, 200, 13.5),  # Ultra-cap B=63: T_heur=5831, Q=389, sel=10
    (20, 47, 27, 220, 14.5),  # Wildcard B=47: T_heur=4696, Q=389, sel=10
    (12, 79, 36, 200, 14.5),  # Full-rank fallback: T_heur=5266, Q=405, sel=10
]

summary = {}
for R, B, C, n_sweeps, target_e2 in SHAPES:
    name = f"R{R}_B{B}_C{C}"
    print(f"\n================ SHAPE {name} (RC={R*C}, nvec={N+R*B}) ================", flush=True)
    # Quick comparison of Eig-init vs V91-init (10 sweeps each)
    U_eig = make_init_eig(R, B, C, seed=42)
    U_v91 = make_init_v91(R, B, C, seed=42)
    U1, w1, e1 = run_block_varpro(U_eig, C, n_sweeps=15, inner_steps=5, lr0=0.25, tag=f"{name}:eig_probe", target_e2_mha=1.0)
    U2, w2, e2 = run_block_varpro(U_v91, C, n_sweeps=15, inner_steps=5, lr0=0.25, tag=f"{name}:v91_probe", target_e2_mha=1.0)
    if e1 <= e2:
        U_best, init_src = U1, "eig"
    else:
        U_best, init_src = U2, "v91"
    print(f"  [{name}] Winner initializer: {init_src} (eig={e1:.3f} vs v91={e2:.3f} mHa)", flush=True)

    # Main VarPro continuous race
    U_opt, w_opt, e2_cont = run_block_varpro(
        U_best, C, n_sweeps=n_sweeps, inner_steps=6, lr0=0.22,
        tag=f"{name}:main", target_e2_mha=target_e2, ckpt_prefix=f"{name}_cont"
    )

    # Fit W_off + Jacobi gauge + Joint lambda_eff refinement
    W_off = fit_W_offset(U_opt, w_opt, n_steps=250)
    w_opt, W_off = jacobi_gauge_sweep(w_opt, W_off, n_sweeps=10)
    W_off = fit_W_offset(U_opt, w_opt, n_steps=200)
    m_pre = evaluate_metrics(U_opt, w_opt, W_off)
    print(f"  [{name}] Pre-joint metrics (after gauge + W): {m_pre}", flush=True)

    # If continuous e2 < 25 mHa, run joint (U, w, W) lambda_eff refinement!
    if m_pre["error_2_mha"] < 25.0:
        cap = min(16.0, max(12.0, m_pre["error_2_mha"] + 1.0))
        U_j, w_j, W_j = joint_lambda_refine(U_opt, w_opt, W_off, e2_cap_mha=cap, n_steps=250, tag=name)
        w_j, W_j = jacobi_gauge_sweep(w_j, W_j, n_sweeps=10)
        W_j = fit_W_offset(U_j, w_j, n_steps=200)
        m_post = evaluate_metrics(U_j, w_j, W_j)
        print(f"  [{name}] Post-joint metrics: {m_post}", flush=True)
    else:
        U_j, w_j, W_j, m_post = U_opt, w_opt, W_off, m_pre

    H2_I_save = (W_j + w_j.sum(dim=1)).cpu().numpy()
    np.savez(
        OUT_DIR / f"{name}_final.npz",
        U=U_j.cpu().numpy(),
        W=w_j.cpu().numpy(),
        H2_I=H2_I_save,
        H1_I=H1_I_fixed,
        Hsym_lower=Hsym_lower_fixed,
    )
    summary[name] = {
        "shape": [R, B, C],
        "init_src": init_src,
        "e2_after_varpro_mha": float(e2_cont),
        "pre_joint": m_pre,
        "post_joint": m_post,
    }
    (OUT_DIR / "race_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  [{name}] Saved {OUT_DIR}/{name}_final.npz", flush=True)

print("\n================ RACE COMPLETE ================", flush=True)
print(json.dumps(summary, indent=2), flush=True)

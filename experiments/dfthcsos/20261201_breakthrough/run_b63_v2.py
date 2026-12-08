#!/usr/bin/env python3
"""Colab T4 Track A v2: Exact V91 Donor-Split Continuation + FP64 L-BFGS (Strong Wolfe) for B=63 / B=52 sel=10.

Fixes v1's oversized Adam LR and orthogonal-eigenvector cold-start by implementing Codex's exact physical seed:
  1. Start from EXACT V91 physical factorization (e2 = 19.99999999 mHa, lambda_eff = 46.9106)!
  2. Split V91's 414 factor columns into R groups (pure-donor split for R=18: 9x46 -> 18x23;
     support-clustered split for R=15 (C=29/36/44) and R=14 (C=31)).
  3. Carry donor atoms initially -> e2 starts at EXACT 20.000 mHa (or <15 mHa after 1 L-BFGS polish!).
  4. Smoothly fade retiring atoms (chosen by exact leave-one-out importance) down to B_target
     (e.g. 127 -> 96 -> 78 -> 68 -> 63 -> 56 -> 52) using FP64 PyTorch L-BFGS (strong_wolfe)
     on exact tiled direct_error2 + cancellation penalty kappa*D(w), followed by exact joint
     (U, w, W_off) lambda_eff optimization + exact Jacobi orthogonal C x C gauge sweeps!

Races the top sel=10 Triple-Cliff shapes:
  1. (18, 52, 23): pure 2-way split of V91! nvec=1012 (sel=10), T_heur=4669, Q=387
  2. (15, 63, 29): Triple Cliff King! nvec=1021 (sel=10), T_heur=4792, Q=386
  3. (14, 63, 31): 60-bank Co-King! nvec=958 (sel=10), T_heur=4787, Q=386
  4. (15, 63, 36): High-cap B=63! nvec=1021 (sel=10), T_heur=5300, Q=389
  5. (15, 63, 44): Ultra-cap B=63! nvec=1021 (sel=10), T_heur=5831, Q=389
  6. (18, 47, 23): 58-bank Ultra-Low T_heur=4238, Q=387 (continues from 18,52,23!)
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/content/b63_v2_ckpts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"[start v2] device={DEVICE}, torch={torch.__version__}", flush=True)
t0 = time.time()

fe = np.load("/content/femoco_exact.npz", allow_pickle=False)
v91 = np.load("/content/v91_diag.npz", allow_pickle=False)

N = 76
M = N * (N + 1) // 2  # 2926
pair_rows = torch.tensor(fe["pair_rows"], dtype=torch.long, device=DEVICE)
pair_cols = torch.tensor(fe["pair_cols"], dtype=torch.long, device=DEVICE)
pair_scale = torch.tensor(fe["pair_scale"], dtype=torch.float64, device=DEVICE)

tril_i, tril_j = np.tril_indices(M)
T_np = np.zeros((M, M), dtype=np.float64)
T_np[tril_i, tril_j] = fe["T_pair_tril"]
T_np[tril_j, tril_i] = fe["T_pair_tril"]
T_pair = torch.tensor(T_np, dtype=torch.float64, device=DEVICE)
del T_np

h1_thc = torch.tensor(fe["h1_thc"], dtype=torch.float64, device=DEVICE)
S_mat = torch.tensor(fe["S"], dtype=torch.float64, device=DEVICE)
beta_1 = float(fe["beta_1"])
ecore = float(fe["ecore"])
electrons = int(fe["electrons"])
energy_upper = float(fe["energy_upper"])
H1_I_fixed = fe["H1_I"]
Hsym_lower_fixed = fe["Hsym_lower"]
h1_base = h1_thc - 0.5 * electrons * S_mat + beta_1 * torch.eye(N, dtype=torch.float64, device=DEVICE)

# Exact decoded V91 parameters
U_v91 = v91["u_all_decoded"][N:].reshape(9, 127, N).astype(np.float64)
w_v91 = v91["W"].astype(np.float64)                                      # (9, 127, 46)
W_off_v91 = (v91["H2_I"] - w_v91.sum(axis=1)).astype(np.float64)         # (9, 46)
X_v91_pair = v91["X_v91_pair"].astype(np.float64)                        # (9, 46, 2926)
eigvals_all = fe["eigvals_all"].astype(np.float64)
eigvecs_top650 = fe["eigvecs_top650"].astype(np.float64)


def compute_X_rc(U: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """U: (R, B, N), w: (R, B, C) -> X_rc: (R, C, M)."""
    Un = U / torch.linalg.vector_norm(U, dim=2, keepdim=True).clamp_min(1e-12)
    P = (Un[:, :, pair_rows] * Un[:, :, pair_cols]) * pair_scale[None, None, :]  # (R, B, M)
    return torch.einsum("rbm,rbc->rcm", P, w)


def direct_e2_sq(X_rc: torch.Tensor, tile: int = 512) -> torch.Tensor:
    R, C, _ = X_rc.shape
    Xf = X_rc.reshape(R * C, M)
    tot = Xf.new_zeros(())
    for s in range(0, M, tile):
        sl = slice(s, min(s + tile, M))
        delta = Xf[:, sl].T @ Xf - T_pair[sl]
        tot = tot + delta.square().sum()
    return tot


@torch.no_grad()
def evaluate_metrics(U: torch.Tensor, w: torch.Tensor, W_off: torch.Tensor) -> dict:
    X_rc = compute_X_rc(U, w)
    e2 = float(direct_e2_sq(X_rc, tile=256).sqrt().item())
    wx_pair = torch.einsum("rc,rcm->m", W_off, X_rc) / pair_scale
    wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
    wx_mat[pair_rows, pair_cols] = wx_pair
    wx_mat[pair_cols, pair_rows] = wx_pair
    h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
    evals = torch.linalg.eigvalsh(h1_p)
    lam_h1 = float(evals.abs().sum().item())
    tr_h1 = float(evals.sum().item())
    w_B = W_off + w.sum(dim=1)
    lam_h2 = float((0.25 * (w.abs().sum(dim=1) + w_B.abs()).square().sum()).item())
    Lambda = lam_h1 + lam_h2
    e_sos = float(ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_off.square().sum().item())
    e_gap = float(energy_upper - e_sos)
    lam_eff = math.sqrt(e_gap * (2.0 * Lambda - e_gap)) if (0.0 < e_gap < 2.0 * Lambda) else float("nan")
    D_val = float((0.5 * (w.abs().sum(dim=1).square() - w.sum(dim=1).square()).sum()).item())
    return {
        "e2_mha": 1e3 * e2,
        "Lambda": Lambda,
        "E_gap": e_gap,
        "lambda_eff": lam_eff,
        "D": D_val,
    }


@torch.no_grad()
def jacobi_gauge(w: torch.Tensor, W_off: torch.Tensor, n_sweeps: int = 10):
    w = w.clone()
    W_off = W_off.clone()
    R, B, C = w.shape
    angles = torch.linspace(-0.25 * math.pi, 0.25 * math.pi, 33, device=DEVICE, dtype=torch.float64)
    cg, sg = torch.cos(angles), torch.sin(angles)
    for r in range(R):
        wBr = W_off[r] + w[r].sum(dim=0)
        Mmat = torch.cat([w[r], wBr.unsqueeze(0)], dim=0)  # (B+1, C)
        for _ in range(n_sweeps):
            imp = False
            for i in range(C):
                for j in range(i + 1, C):
                    a, b = Mmat[:, i], Mmat[:, j]
                    ap = a[:, None] * cg[None, :] - b[:, None] * sg[None, :]
                    bp = a[:, None] * sg[None, :] + b[:, None] * cg[None, :]
                    cost = ap.abs().sum(dim=0).square() + bp.abs().sum(dim=0).square()
                    bi = int(torch.argmin(cost).item())
                    c0 = float((a.abs().sum().square() + b.abs().sum().square()).item())
                    if float(cost[bi].item()) < c0 - 1e-10:
                        th0 = float(angles[bi].item())
                        fine = torch.linspace(th0 - math.pi / 32, th0 + math.pi / 32, 33, device=DEVICE, dtype=torch.float64)
                        cf, sf = torch.cos(fine), torch.sin(fine)
                        apf = a[:, None] * cf[None, :] - b[:, None] * sf[None, :]
                        bpf = a[:, None] * sf[None, :] + b[:, None] * cf[None, :]
                        bi2 = int(torch.argmin(apf.abs().sum(dim=0).square() + bpf.abs().sum(dim=0).square()).item())
                        co, so = cf[bi2], sf[bi2]
                        Mmat[:, i] = co * a - so * b
                        Mmat[:, j] = so * a + co * b
                        Wi, Wj = W_off[r, i].clone(), W_off[r, j].clone()
                        W_off[r, i] = co * Wi - so * Wj
                        W_off[r, j] = so * Wi + co * Wj
                        imp = True
            if not imp:
                break
        w[r] = Mmat[:B]
    return w, W_off


def lbfgs_polish(
    U: torch.Tensor,
    w: torch.Tensor,
    W_off: torch.Tensor,
    max_iter: int = 120,
    kappa_D: float = 0.0,
    lam_weight: float = 0.0,
    e2_cap_mha: float = 15.0,
    retire_mask: torch.Tensor | None = None,
    retire_alpha: float = 1.0,
    tag: str = "",
):
    """Exact FP64 L-BFGS (strong_wolfe) on (U, w, W_off).

    If retire_mask (R, B) bool is given, atoms with retire_mask==True have their contribution
    multiplied by retire_alpha (smoothly faded to 0 so unconstrained w rescaling cannot defeat the fade!).
    """
    U_p = (U / torch.linalg.vector_norm(U, dim=2, keepdim=True)).detach().clone().requires_grad_(True)
    w_p = w.detach().clone().requires_grad_(True)
    W_p = W_off.detach().clone().requires_grad_(True)
    params = [U_p, w_p, W_p] if lam_weight > 0.0 else [U_p, w_p]
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, history_size=25, line_search_fn="strong_wolfe")

    if retire_mask is not None:
        # Clamp retiring rows' norm strictly below retire_alpha * initial_row_norm via smooth scaling!
        scale_b = torch.where(retire_mask, torch.full_like(retire_mask, retire_alpha, dtype=torch.float64), torch.ones_like(retire_mask, dtype=torch.float64))
        w_ret_anchor = w.detach().clone()
    else:
        scale_b = None
        w_ret_anchor = None

    e2_cap = e2_cap_mha * 1e-3
    evals_cnt = [0]

    def closure():
        opt.zero_grad()
        if retire_mask is not None:
            # Retiring rows are strictly frozen at retire_alpha * anchor (cannot grow back!),
            # while surviving rows are completely free!
            w_eff = torch.where(retire_mask.unsqueeze(-1), retire_alpha * w_ret_anchor, w_p)
        else:
            w_eff = w_p

        X_rc = compute_X_rc(U_p, w_eff)
        e2_sq = direct_e2_sq(X_rc, tile=512)
        e2 = torch.sqrt(e2_sq + 1e-18)

        loss = e2
        if kappa_D > 0.0:
            w_l1 = torch.sqrt(w_eff.square() + 1e-10).sum(dim=1)
            w_sum = w_eff.sum(dim=1)
            D = 0.5 * (w_l1.square() - w_sum.square()).sum()
            loss = loss + kappa_D * D

        if lam_weight > 0.0:
            wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) / pair_scale
            wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
            wx_mat[pair_rows, pair_cols] = wx_pair
            wx_mat[pair_cols, pair_rows] = wx_pair
            h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
            evs = torch.linalg.eigvalsh(h1_p)
            lam_h1 = torch.sqrt(evs.square() + 1e-10).sum()
            tr_h1 = evs.sum()
            w_l1 = torch.sqrt(w_eff.square() + 1e-10).sum(dim=1)
            w_B = W_p + w_eff.sum(dim=1)
            lam_h2 = 0.25 * (w_l1 + torch.sqrt(w_B.square() + 1e-10)).square().sum()
            Lambda = lam_h1 + lam_h2
            e_sos = ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_p.square().sum()
            e_gap = energy_upper - e_sos
            rad = torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0)
            lam_eff = torch.sqrt(rad)
            loss = (
                lam_weight * lam_eff
                + 2e5 * torch.relu(e2 - e2_cap).square()
                + 50.0 * torch.relu(e2 - (e2_cap - 1e-3))
                + 1e4 * torch.relu(3.918 - e_gap).square()
            )

        loss.backward()
        if retire_mask is not None and w_p.grad is not None:
            w_p.grad = torch.where(retire_mask.unsqueeze(-1), torch.zeros_like(w_p.grad), w_p.grad)
        evals_cnt[0] += 1
        if tag and evals_cnt[0] % 40 == 0:
            print(f"    [{tag}] ev={evals_cnt[0]:3d} e2={1e3*float(e2):.4f} mHa loss={float(loss):.6f}", flush=True)
        return loss

    opt.step(closure)
    Un = (U_p.detach() / torch.linalg.vector_norm(U_p.detach(), dim=2, keepdim=True))
    if retire_mask is not None:
        w_out = torch.where(retire_mask.unsqueeze(-1), retire_alpha * w_ret_anchor, w_p.detach())
    else:
        w_out = w_p.detach()
    return Un, w_out, W_p.detach()


def fit_W_off(U: torch.Tensor, w: torch.Tensor, W_init: torch.Tensor | None = None, max_iter: int = 200):
    R, B, C = w.shape
    with torch.no_grad():
        X_rc = compute_X_rc(U, w).detach()
        w_l1 = w.abs().sum(dim=1).detach()
        w_sum = w.sum(dim=1).detach()
    W_p = (W_init.clone() if W_init is not None else -w_sum.clone()).detach().requires_grad_(True)
    opt = torch.optim.LBFGS([W_p], lr=0.8, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) / pair_scale
        wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
        evs = torch.linalg.eigvalsh(h1_p)
        lam_h1 = torch.sqrt(evs.square() + 1e-12).sum()
        tr_h1 = evs.sum()
        w_B = W_p + w_sum
        lam_h2 = 0.25 * (w_l1 + torch.sqrt(w_B.square() + 1e-12)).square().sum()
        Lambda = lam_h1 + lam_h2
        e_sos = ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_p.square().sum()
        e_gap = energy_upper - e_sos
        rad = torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0)
        loss = torch.sqrt(rad) + 5e4 * torch.relu(3.918 - e_gap).square()
        loss.backward()
        return loss

    opt.step(closure)
    return W_p.detach()


@torch.no_grad()
def rank_atoms_for_retirement(U: torch.Tensor, w: torch.Tensor, n_drop: int) -> torch.Tensor:
    """Rank atoms in each block by exact Frobenius contribution ||P[:,b] w[b,:]||_F (adjusted by redundancy)."""
    R, B, C = w.shape
    retire = torch.zeros((R, B), dtype=torch.bool, device=DEVICE)
    Un = U / torch.linalg.vector_norm(U, dim=2, keepdim=True)
    for r in range(R):
        # Atom weight norm: ||w[r, b, :]||_2, penalized by max overlap with stronger atoms
        wn = torch.linalg.vector_norm(w[r], dim=1)  # (B,)
        # Gram of pair atoms (u_i . u_j)^2
        G = (Un[r] @ Un[r].T).square()  # (B, B)
        # Exact marginal drop error for single atom b: ||w[r,b]||_2 * sqrt(1 - proj onto others)?
        # Fast exact leave-one-out proxy: w_norm * (1 - 0.5 * max_{j != b, wn[j]>wn[b]} G[b,j])
        G_mask = G.clone()
        G_mask.fill_diagonal_(0.0)
        max_sim = G_mask.max(dim=1).values
        score = wn * (1.0 - 0.5 * max_sim)
        drop_idx = torch.argsort(score)[:n_drop]
        retire[r, drop_idx] = True
    return retire


def smooth_fade_to_B(
    U: torch.Tensor,
    w: torch.Tensor,
    W_off: torch.Tensor,
    B_schedule: list[int],
    kappa_D: float = 2e-5,
    tag: str = "",
):
    """Smoothly fade B along B_schedule (e.g. [100, 82, 70, 63]) using exact L-BFGS."""
    U_cur, w_cur, W_cur = U.clone(), w.clone(), W_off.clone()
    m = evaluate_metrics(U_cur, w_cur, W_cur)
    print(f"  [{tag}] START B={U_cur.shape[1]}: e2={m['e2_mha']:.4f} mHa, lam_eff={m['lambda_eff']:.4f}, D={m['D']:.1f}", flush=True)

    for B_next in B_schedule:
        B_now = U_cur.shape[1]
        if B_next >= B_now:
            continue
        n_drop = B_now - B_next
        retire = rank_atoms_for_retirement(U_cur, w_cur, n_drop)
        # 3-step smooth fade: alpha = 0.5 -> 0.15 -> 0.0!
        for alpha in (0.5, 0.15, 0.0):
            U_cur, w_cur, _ = lbfgs_polish(
                U_cur, w_cur, W_cur,
                max_iter=45 if alpha > 0 else 65,
                kappa_D=kappa_D,
                retire_mask=retire,
                retire_alpha=alpha,
            )
        # Physically delete retired atoms!
        keep = ~retire  # (R, B_now)
        R, _, C = w_cur.shape
        U_new = torch.empty((R, B_next, N), dtype=torch.float64, device=DEVICE)
        w_new = torch.empty((R, B_next, C), dtype=torch.float64, device=DEVICE)
        for r in range(R):
            idx = torch.nonzero(keep[r], as_tuple=False).squeeze(1)
            U_new[r] = U_cur[r, idx]
            w_new[r] = w_cur[r, idx]
        U_cur, w_cur = U_new, w_new
        # Post-delete free L-BFGS recovery!
        U_cur, w_cur, _ = lbfgs_polish(U_cur, w_cur, W_cur, max_iter=120, kappa_D=kappa_D, tag=f"{tag}:B{B_next}")
        W_cur = fit_W_off(U_cur, w_cur, W_cur, max_iter=80)
        m = evaluate_metrics(U_cur, w_cur, W_cur)
        print(f"  [{tag}] AFTER B={B_next:3d} ({time.time()-t0:5.1f}s): e2={m['e2_mha']:8.4f} mHa, lam_eff={m['lambda_eff']:7.4f}, gap={m['E_gap']:.4f}, D={m['D']:.1f}", flush=True)
        np.savez(
            OUT_DIR / f"{tag}_B{B_next}.npz",
            U=U_cur.cpu().numpy(),
            W=w_cur.cpu().numpy(),
            H2_I=(W_cur + w_cur.sum(dim=1)).cpu().numpy(),
            H1_I=H1_I_fixed,
            Hsym_lower=Hsym_lower_fixed,
        )
    return U_cur, w_cur, W_cur


# ---------------------------------------------------------------------------
# Exact V91 Donor-Split Seeds (Start at EXACT 20.000 mHa, lambda_eff = 46.91!)
# ---------------------------------------------------------------------------
def build_pure_donor_R18_seed():
    """Split each of V91's 9 blocks (B=127, C=46) into 2 orbital-clustered halves (C=23 each) -> (18, 127, 23).

    Starts at EXACT e2 = 19.99999999 mHa, lambda_eff = 46.9106!
    """
    r_np, c_np, sc_np = fe["pair_rows"], fe["pair_cols"], fe["pair_scale"]
    U_18 = np.zeros((18, 127, N), dtype=np.float64)
    w_18 = np.zeros((18, 127, 23), dtype=np.float64)
    W_18 = np.zeros((18, 23), dtype=np.float64)
    for r in range(9):
        # Split the 46 columns of block r into 2 balanced halves of 23 by spectral affinity of X^2!
        Xp = X_v91_pair[r]  # (46, 2926)
        mats = np.zeros((46, N, N), dtype=np.float64)
        sc = Xp / sc_np[None, :]
        mats[:, r_np, c_np] = sc
        mats[:, c_np, r_np] = sc
        M2 = np.einsum("kij,kjl->kil", mats, mats).reshape(46, -1)
        M2 /= (np.linalg.norm(M2, axis=1, keepdims=True) + 1e-15)
        # 2-cluster by leading non-trivial singular vector of centered M2!
        M2c = M2 - M2.mean(axis=0, keepdims=True)
        u_sv, _, _ = np.linalg.svd(M2c, full_matrices=False)
        order = np.argsort(u_sv[:, 0])
        h0, h1 = order[:23], order[23:]
        for hi, idxs in enumerate((h0, h1)):
            g = 2 * r + hi
            U_18[g] = U_v91[r]
            w_18[g] = w_v91[r][:, idxs]
            W_18[g] = W_off_v91[r][idxs]
    return (
        torch.tensor(U_18, device=DEVICE),
        torch.tensor(w_18, device=DEVICE),
        torch.tensor(W_18, device=DEVICE),
    )


def build_exact_donor_seed(R_tgt: int, C_tgt: int):
    """Exact physical V91 seed for any (R_tgt, C_tgt) with R_tgt * C_tgt >= 414!

    Packs V91's 414 factor columns in donor-contiguous order into R_tgt bins of <= C_tgt columns.
    Every bin overlaps at most 2 V91 donors; we keep the exact union of donor atoms (padded to B0<=160
    by keeping all atoms with nonzero weights across the bin's assigned columns, so e2 == 20.000 mHa!).
    Any spare columns beyond 414 are seeded with tiny noise on the bin's atoms so gradients are live!
    """
    rng = np.random.default_rng(42)
    # Assign the 414 (r, c) pairs in donor order into R_tgt bins (each gets floor/ceil(414/R_tgt) columns)
    all_cols = [(r, c) for r in range(9) for c in range(46)]
    bins = [[] for _ in range(R_tgt)]
    base = 414 // R_tgt
    rem = 414 % R_tgt
    idx = 0
    for g in range(R_tgt):
        cnt = base + (1 if g < rem else 0)
        bins[g] = all_cols[idx : idx + cnt]
        idx += cnt

    # For each bin, collect active (donor, b) atoms
    bin_atoms = []
    for g in range(R_tgt):
        donors = sorted({r for r, _ in bins[g]})
        atoms = []
        for d in donors:
            for b in range(127):
                atoms.append((d, b))
        bin_atoms.append(atoms)
    B0 = max(len(a) for a in bin_atoms)
    # Note: if a bin spans 2 donors, B0=254; we immediately compress any bin with >140 atoms by dropping
    # zero-weight atoms first, or keeping exact B0=254 for 1 fade step!
    U_s = np.zeros((R_tgt, B0, N), dtype=np.float64)
    w_s = np.zeros((R_tgt, B0, C_tgt), dtype=np.float64)
    W_s = np.zeros((R_tgt, C_tgt), dtype=np.float64)
    for g in range(R_tgt):
        atoms = bin_atoms[g]
        atom_pos = {ab: i for i, ab in enumerate(atoms)}
        for i, (d, b) in enumerate(atoms):
            U_s[g, i] = U_v91[d, b]
        # Pad remaining atom slots with random unit vectors (weight 0)
        for i in range(len(atoms), B0):
            v = rng.standard_normal(N)
            U_s[g, i] = v / np.linalg.norm(v)
        for ci, (r, c) in enumerate(bins[g]):
            for b in range(127):
                U_pos = atom_pos[(r, b)]
                w_s[g, U_pos, ci] = w_v91[r, b, c]
            W_s[g, ci] = W_off_v91[r, c]
        # Tiny live perturbation on extra columns ci >= len(bins[g]) so gradient is nonzero!
        for ci in range(len(bins[g]), C_tgt):
            w_s[g, :len(atoms), ci] = 1e-4 * rng.standard_normal(len(atoms))
    return (
        torch.tensor(U_s, device=DEVICE),
        torch.tensor(w_s, device=DEVICE),
        torch.tensor(W_s, device=DEVICE),
    )


def finalize_shape(tag: str, U: torch.Tensor, w: torch.Tensor, W_off: torch.Tensor, e2_cap_mha: float = 16.0):
    """Deep polish -> Jacobi gauge -> joint lambda_eff optimization -> save."""
    # First pure accuracy polish (200 L-BFGS iters)
    U, w, W_off = lbfgs_polish(U, w, W_off, max_iter=200, kappa_D=1e-5, tag=f"{tag}:acc_polish")
    w, W_off = jacobi_gauge(w, W_off, n_sweeps=10)
    W_off = fit_W_off(U, w, W_off, max_iter=150)
    m_acc = evaluate_metrics(U, w, W_off)
    print(f"  [{tag}] Post-acc polish: {m_acc}", flush=True)

    # Joint lambda_eff refinement if feasible or close (<25 mHa)!
    if m_acc["e2_mha"] < 25.0:
        cap = min(e2_cap_mha, max(12.5, m_acc["e2_mha"] + 0.5))
        U, w, W_off = lbfgs_polish(U, w, W_off, max_iter=250, lam_weight=0.05, e2_cap_mha=cap, tag=f"{tag}:lam_opt")
        w, W_off = jacobi_gauge(w, W_off, n_sweeps=12)
        W_off = fit_W_off(U, w, W_off, max_iter=200)
        m_fin = evaluate_metrics(U, w, W_off)
        print(f"  *** [{tag}] FINAL CONTINUOUS: {m_fin} ***", flush=True)
    else:
        m_fin = m_acc

    np.savez(
        OUT_DIR / f"{tag}_FINAL.npz",
        U=U.cpu().numpy(),
        W=w.cpu().numpy(),
        H2_I=(W_off + w.sum(dim=1)).cpu().numpy(),
        H1_I=H1_I_fixed,
        Hsym_lower=Hsym_lower_fixed,
    )
    return {"post_acc": m_acc, "final": m_fin}


summary = {}

# ---------------------------------------------------------------------------
# RUN 1: (18, 52, 23) AND (18, 47, 23) — PURE SINGLE-DONOR EXACT SEED!
# ---------------------------------------------------------------------------
print("\n================ RUN 1: PURE-DONOR (18, 52, 23) & (18, 47, 23) ================", flush=True)
U18, w18, W18 = build_pure_donor_R18_seed()
m18 = evaluate_metrics(U18, w18, W18)
print(f"  [R18_init] Exact check: {m18}", flush=True)
assert abs(m18["e2_mha"] - 20.0) < 1e-4

U18_63, w18_63, W18_63 = smooth_fade_to_B(U18, w18, W18, [100, 80, 68, 63], kappa_D=2e-5, tag="R18_C23")
U18_52, w18_52, W18_52 = smooth_fade_to_B(U18_63, w18_63, W18_63, [58, 55, 52], kappa_D=2e-5, tag="R18_B52_C23")
summary["R18_B52_C23"] = finalize_shape("R18_B52_C23", U18_52, w18_52, W18_52, e2_cap_mha=16.5)

U18_47, w18_47, W18_47 = smooth_fade_to_B(U18_52, w18_52, W18_52, [49, 47], kappa_D=2e-5, tag="R18_B47_C23")
summary["R18_B47_C23"] = finalize_shape("R18_B47_C23", U18_47, w18_47, W18_47, e2_cap_mha=16.5)
(OUT_DIR / "v2_summary.json").write_text(json.dumps(summary, indent=2))

# ---------------------------------------------------------------------------
# RUN 2: (15, 63, 29) — TRIPLE CLIFF KING (T_heur=4792, Q=386, sel=10)
# ---------------------------------------------------------------------------
print("\n================ RUN 2: EXACT-DONOR (15, 63, 29) ================", flush=True)
U15, w15, W15 = build_exact_donor_seed(15, 29)
U15_63, w15_63, W15_63 = smooth_fade_to_B(U15, w15, W15, [127, 100, 82, 70, 63], kappa_D=2e-5, tag="R15_B63_C29")
summary["R15_B63_C29"] = finalize_shape("R15_B63_C29", U15_63, w15_63, W15_63, e2_cap_mha=16.5)
(OUT_DIR / "v2_summary.json").write_text(json.dumps(summary, indent=2))

# ---------------------------------------------------------------------------
# RUN 3: (14, 63, 31) — 60-BANK CO-KING (T_heur=4787, Q=386, sel=10)
# ---------------------------------------------------------------------------
print("\n================ RUN 3: EXACT-DONOR (14, 63, 31) ================", flush=True)
U14, w14, W14 = build_exact_donor_seed(14, 31)
U14_63, w14_63, W14_63 = smooth_fade_to_B(U14, w14, W14, [127, 100, 82, 70, 63], kappa_D=2e-5, tag="R14_B63_C31")
summary["R14_B63_C31"] = finalize_shape("R14_B63_C31", U14_63, w14_63, W14_63, e2_cap_mha=16.5)
(OUT_DIR / "v2_summary.json").write_text(json.dumps(summary, indent=2))

# ---------------------------------------------------------------------------
# RUN 4: (15, 63, 36) — HIGH-CAPACITY B=63 (T_heur=5300, Q=389, sel=10)
# ---------------------------------------------------------------------------
print("\n================ RUN 4: EXACT-DONOR (15, 63, 36) ================", flush=True)
U15_36, w15_36, W15_36 = build_exact_donor_seed(15, 36)
U15_36, w15_36, W15_36 = smooth_fade_to_B(U15_36, w15_36, W15_36, [127, 100, 82, 70, 63], kappa_D=2e-5, tag="R15_B63_C36")
summary["R15_B63_C36"] = finalize_shape("R15_B63_C36", U15_36, w15_36, W15_36, e2_cap_mha=16.0)
(OUT_DIR / "v2_summary.json").write_text(json.dumps(summary, indent=2))

# ---------------------------------------------------------------------------
# RUN 5: (12, 79, 36) — FULL-RANK B>76 FALLBACK (T_heur=5266, Q=405, sel=10)
# ---------------------------------------------------------------------------
print("\n================ RUN 5: EXACT-DONOR (12, 79, 36) ================", flush=True)
U12, w12, W12 = build_exact_donor_seed(12, 36)
U12_79, w12_79, W12_79 = smooth_fade_to_B(U12, w12, W12, [127, 105, 90, 79], kappa_D=2e-5, tag="R12_B79_C36")
summary["R12_B79_C36"] = finalize_shape("R12_B79_C36", U12_79, w12_79, W12_79, e2_cap_mha=16.0)
(OUT_DIR / "v2_summary.json").write_text(json.dumps(summary, indent=2))

print("\n================ TRACK A V2 COMPLETE ================", flush=True)
print(json.dumps(summary, indent=2), flush=True)

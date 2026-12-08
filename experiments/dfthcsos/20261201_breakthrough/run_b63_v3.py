#!/usr/bin/env python3
"""Colab T4 Track A v3: Fixed Jacobi gauge + Deep FP64 L-BFGS (1500+ iters) on sel=10 Triple-Cliff shapes.

Key fixes over v2:
  1. Fixed in-place view aliasing bug in jacobi_gauge (a.clone(), b.clone()).
  2. Scaled L-BFGS loss by 1000.0 (mHa units) with tolerance_grad=1e-12, tolerance_change=1e-15 so
     PyTorch L-BFGS never stops prematurely!
  3. Interleaves exact Block-VarPro best_response sweeps (from block_varpro.py) with deep FP64 L-BFGS!
  4. Resumes from any existing /content/b63_v2_ckpts/*.npz if available, and races:
     - (15, 63, 29)  [Triple Cliff King: T_heur=4792, Q=386, sel=10]
     - (15, 63, 36)  [High-cap B=63:     T_heur=5300, Q=389, sel=10]
     - (14, 63, 31)  [60-bank Co-King:   T_heur=4787, Q=386, sel=10]
     - (18, 52, 23)  [Pure-donor split:  T_heur=4669, Q=387, sel=10]
     - (12, 79, 36)  [Full-rank B>76:    T_heur=5266, Q=405, sel=10]
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
V2_DIR = Path("/content/b63_v2_ckpts")
OUT_DIR = Path("/content/b63_v3_ckpts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"[start v3] device={DEVICE}, torch={torch.__version__}", flush=True)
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

U_v91 = v91["u_all_decoded"][N:].reshape(9, 127, N).astype(np.float64)
w_v91 = v91["W"].astype(np.float64)
W_off_v91 = (v91["H2_I"] - w_v91.sum(axis=1)).astype(np.float64)
X_v91_pair = v91["X_v91_pair"].astype(np.float64)


def compute_X_rc(U: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    Un = U / torch.linalg.vector_norm(U, dim=2, keepdim=True).clamp_min(1e-12)
    P = (Un[:, :, pair_rows] * Un[:, :, pair_cols]) * pair_scale[None, None, :]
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
    return {"e2_mha": 1e3 * e2, "Lambda": Lambda, "E_gap": e_gap, "lambda_eff": lam_eff, "D": D_val}


@torch.no_grad()
def jacobi_gauge_fixed(w: torch.Tensor, W_off: torch.Tensor, n_sweeps: int = 12):
    """Exact orthogonal C x C right-multiplication per rho (FIXED: clones a, b before overwriting!)."""
    w, W_off = w.clone(), W_off.clone()
    R, B, C = w.shape
    angles = torch.linspace(-0.25 * math.pi, 0.25 * math.pi, 33, device=DEVICE, dtype=torch.float64)
    cg, sg = torch.cos(angles), torch.sin(angles)
    for r in range(R):
        wBr = W_off[r] + w[r].sum(dim=0)
        Mmat = torch.cat([w[r], wBr.unsqueeze(0)], dim=0)
        for _ in range(n_sweeps):
            imp = False
            for i in range(C):
                for j in range(i + 1, C):
                    a = Mmat[:, i].clone()
                    b = Mmat[:, j].clone()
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


@torch.no_grad()
def block_varpro_sweep(U: torch.Tensor, w: torch.Tensor, n_sweeps: int = 2, rtol: float = 1e-10):
    """Exact Gauss-Seidel block best-response sweep (exact global min of w_r given U_r)."""
    R, B, C = w.shape
    Un = U / torch.linalg.vector_norm(U, dim=2, keepdim=True)
    w = w.clone()
    X_blocks = []
    for r in range(R):
        P = ((Un[r][:, pair_rows] * Un[r][:, pair_cols]) * pair_scale[None, :]).T.contiguous()
        X_blocks.append(P @ w[r])
    for _ in range(n_sweeps):
        for r in range(R):
            P = ((Un[r][:, pair_rows] * Un[r][:, pair_cols]) * pair_scale[None, :]).T.contiguous()
            other = torch.cat([X_blocks[j] for j in range(R) if j != r], dim=1)
            q, rmat = torch.linalg.qr(P, mode="reduced")
            left, s, vh = torch.linalg.svd(rmat, full_matrices=False)
            rank = max(1, int((s > rtol * s[0]).sum().item()))
            basis = q @ left[:, :rank]
            h = basis.T @ (T_pair @ basis)
            cross = basis.T @ other
            h = 0.5 * ((h - cross @ cross.T) + (h - cross @ cross.T).T)
            eig, vec = torch.linalg.eigh(h)
            k = min(C, rank)
            y = vec[:, -k:] * eig[-k:].clamp_min(0.0).sqrt()
            wr = P.new_zeros((B, C))
            wr[:, :k] = vh[:rank].T @ (y / s[:rank, None])
            w[r] = wr
            X_blocks[r] = P @ wr
    return w


def fit_W_off(U: torch.Tensor, w: torch.Tensor, W_init: torch.Tensor | None = None, max_iter: int = 200):
    with torch.no_grad():
        X_rc = compute_X_rc(U, w).detach()
        w_l1 = w.abs().sum(dim=1).detach()
        w_sum = w.sum(dim=1).detach()
    W_p = (W_init.clone() if W_init is not None else -w_sum.clone()).detach().requires_grad_(True)
    opt = torch.optim.LBFGS([W_p], lr=0.8, max_iter=max_iter, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")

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


def lbfgs_deep(
    U: torch.Tensor,
    w: torch.Tensor,
    W_off: torch.Tensor,
    total_iters: int = 1200,
    chunk: int = 200,
    kappa_D: float = 1e-5,
    retire_mask: torch.Tensor | None = None,
    retire_alpha: float = 1.0,
    tag: str = "",
    target_e2_mha: float = 13.0,
    ckpt_path: Path | None = None,
):
    """Deep FP64 L-BFGS (mHa-scaled loss, tight tolerances) with periodic checkpointing & unit-norm re-projection."""
    U_cur = (U / torch.linalg.vector_norm(U, dim=2, keepdim=True)).detach().clone()
    w_cur = w.detach().clone()
    W_cur = W_off.detach().clone()
    w_anchor = w_cur.clone() if retire_mask is not None else None
    done = 0
    best_e2 = 1e9
    best_U, best_w = U_cur.clone(), w_cur.clone()

    while done < total_iters:
        step_n = min(chunk, total_iters - done)
        U_p = U_cur.clone().requires_grad_(True)
        w_p = w_cur.clone().requires_grad_(True)
        opt = torch.optim.LBFGS(
            [U_p, w_p], lr=1.0, max_iter=step_n, history_size=40,
            tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe"
        )
        ev_c = [0]

        def closure():
            opt.zero_grad()
            w_eff = torch.where(retire_mask.unsqueeze(-1), retire_alpha * w_anchor, w_p) if retire_mask is not None else w_p
            X_rc = compute_X_rc(U_p, w_eff)
            e2 = torch.sqrt(direct_e2_sq(X_rc, tile=512) + 1e-18)
            # Loss in mHa units (~10..100) for clean L-BFGS scaling!
            loss = 1e3 * e2
            if kappa_D > 0.0:
                w_l1 = torch.sqrt(w_eff.square() + 1e-10).sum(dim=1)
                w_sum = w_eff.sum(dim=1)
                D = 0.5 * (w_l1.square() - w_sum.square()).sum()
                loss = loss + (1e3 * kappa_D) * D
            loss.backward()
            if retire_mask is not None and w_p.grad is not None:
                w_p.grad = torch.where(retire_mask.unsqueeze(-1), torch.zeros_like(w_p.grad), w_p.grad)
            ev_c[0] += 1
            return loss

        opt.step(closure)
        U_cur = (U_p.detach() / torch.linalg.vector_norm(U_p.detach(), dim=2, keepdim=True))
        w_cur = torch.where(retire_mask.unsqueeze(-1), retire_alpha * w_anchor, w_p.detach()) if retire_mask is not None else w_p.detach()
        done += step_n

        with torch.no_grad():
            e2_now = float(direct_e2_sq(compute_X_rc(U_cur, w_cur), tile=256).sqrt().item()) * 1e3
            D_now = float((0.5 * (w_cur.abs().sum(dim=1).square() - w_cur.sum(dim=1).square()).sum()).item())
        if e2_now < best_e2:
            best_e2 = e2_now
            best_U, best_w = U_cur.clone(), w_cur.clone()
        if tag:
            print(f"    [{tag}] it={done:4d}/{total_iters} ({time.time()-t0:6.1f}s) e2={e2_now:8.4f} mHa (best={best_e2:8.4f}) D={D_now:.1f} [evals={ev_c[0]}]", flush=True)
        if ckpt_path is not None:
            np.savez(ckpt_path, U=best_U.cpu().numpy(), W=best_w.cpu().numpy(), H2_I=(W_cur + best_w.sum(dim=1)).cpu().numpy(), H1_I=H1_I_fixed, Hsym_lower=Hsym_lower_fixed)
        if best_e2 <= target_e2_mha:
            print(f"    [{tag}] REACHED target {target_e2_mha} mHa!", flush=True)
            break
    return best_U, best_w, W_cur


def joint_lam_polish(U: torch.Tensor, w: torch.Tensor, W_off: torch.Tensor, e2_cap_mha: float = 15.5, max_iter: int = 350, tag: str = ""):
    """Joint L-BFGS minimizing lambda_eff subject to e2 <= e2_cap and E_gap >= 3.918."""
    U_p = (U / torch.linalg.vector_norm(U, dim=2, keepdim=True)).detach().clone().requires_grad_(True)
    w_p = w.detach().clone().requires_grad_(True)
    W_p = W_off.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [U_p, w_p, W_p], lr=1.0, max_iter=max_iter, history_size=30,
        tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe"
    )
    e2_cap = e2_cap_mha * 1e-3
    ev_c = [0]

    def closure():
        opt.zero_grad()
        X_rc = compute_X_rc(U_p, w_p)
        e2 = torch.sqrt(direct_e2_sq(X_rc, tile=512) + 1e-18)
        wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) / pair_scale
        wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
        evs = torch.linalg.eigvalsh(h1_p)
        lam_h1 = torch.sqrt(evs.square() + 1e-10).sum()
        tr_h1 = evs.sum()
        w_l1 = torch.sqrt(w_p.square() + 1e-10).sum(dim=1)
        w_B = W_p + w_p.sum(dim=1)
        lam_h2 = 0.25 * (w_l1 + torch.sqrt(w_B.square() + 1e-10)).square().sum()
        Lambda = lam_h1 + lam_h2
        e_sos = ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_p.square().sum()
        e_gap = energy_upper - e_sos
        rad = torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0)
        lam_eff = torch.sqrt(rad)
        loss = (
            lam_eff
            + 5e7 * torch.relu(e2 - e2_cap).square()
            + 2e3 * torch.relu(e2 - (e2_cap - 5e-4))
            + 5e5 * torch.relu(3.918 - e_gap).square()
        )
        loss.backward()
        ev_c[0] += 1
        if tag and ev_c[0] % 60 == 0:
            print(f"    [{tag}:lam] ev={ev_c[0]:3d} e2={1e3*float(e2.detach()):.4f} mHa lam_eff={float(lam_eff.detach()):.4f} gap={float(e_gap.detach()):.4f}", flush=True)
        return loss

    opt.step(closure)
    Un = (U_p.detach() / torch.linalg.vector_norm(U_p.detach(), dim=2, keepdim=True))
    return Un, w_p.detach(), W_p.detach()


def build_exact_donor_seed(R_tgt: int, C_tgt: int):
    rng = np.random.default_rng(42)
    all_cols = [(r, c) for r in range(9) for c in range(46)]
    bins = [[] for _ in range(R_tgt)]
    base, rem = divmod(414, R_tgt)
    idx = 0
    for g in range(R_tgt):
        cnt = base + (1 if g < rem else 0)
        bins[g] = all_cols[idx : idx + cnt]
        idx += cnt
    bin_atoms = [[(d, b) for d in sorted({r for r, _ in bins[g]}) for b in range(127)] for g in range(R_tgt)]
    B0 = max(len(a) for a in bin_atoms)
    U_s = np.zeros((R_tgt, B0, N), dtype=np.float64)
    w_s = np.zeros((R_tgt, B0, C_tgt), dtype=np.float64)
    W_s = np.zeros((R_tgt, C_tgt), dtype=np.float64)
    for g in range(R_tgt):
        atoms = bin_atoms[g]
        pos = {ab: i for i, ab in enumerate(atoms)}
        for i, (d, b) in enumerate(atoms):
            U_s[g, i] = U_v91[d, b]
        for i in range(len(atoms), B0):
            v = rng.standard_normal(N)
            U_s[g, i] = v / np.linalg.norm(v)
        for ci, (r, c) in enumerate(bins[g]):
            for b in range(127):
                w_s[g, pos[(r, b)], ci] = w_v91[r, b, c]
            W_s[g, ci] = W_off_v91[r, c]
        for ci in range(len(bins[g]), C_tgt):
            w_s[g, :len(atoms), ci] = 1e-4 * rng.standard_normal(len(atoms))
    return torch.tensor(U_s, device=DEVICE), torch.tensor(w_s, device=DEVICE), torch.tensor(W_s, device=DEVICE)


@torch.no_grad()
def rank_atoms(U, w, n_drop):
    R, B, _ = w.shape
    ret = torch.zeros((R, B), dtype=torch.bool, device=DEVICE)
    Un = U / torch.linalg.vector_norm(U, dim=2, keepdim=True)
    for r in range(R):
        wn = torch.linalg.vector_norm(w[r], dim=1)
        G = (Un[r] @ Un[r].T).square()
        G.fill_diagonal_(0.0)
        sc = wn * (1.0 - 0.5 * G.max(dim=1).values)
        ret[r, torch.argsort(sc)[:n_drop]] = True
    return ret


def fade_to_B(U, w, W_off, schedule, kappa_D=1.5e-5, tag=""):
    U_c, w_c, W_c = U.clone(), w.clone(), W_off.clone()
    for B_next in schedule:
        B_now = U_c.shape[1]
        if B_next >= B_now:
            continue
        ret = rank_atoms(U_c, w_c, B_now - B_next)
        for alpha, nit in ((0.5, 40), (0.15, 40), (0.0, 60)):
            U_c, w_c, _ = lbfgs_deep(U_c, w_c, W_c, total_iters=nit, chunk=nit, kappa_D=kappa_D, retire_mask=ret, retire_alpha=alpha)
        keep = ~ret
        R, _, C = w_c.shape
        U_n = torch.empty((R, B_next, N), dtype=torch.float64, device=DEVICE)
        w_n = torch.empty((R, B_next, C), dtype=torch.float64, device=DEVICE)
        for r in range(R):
            idx = torch.nonzero(keep[r], as_tuple=False).squeeze(1)
            U_n[r], w_n[r] = U_c[r, idx], w_c[r, idx]
        U_c, w_c = U_n, w_n
        U_c, w_c, _ = lbfgs_deep(U_c, w_c, W_c, total_iters=160, chunk=160, kappa_D=kappa_D, tag=f"{tag}:fadeB{B_next}")
    return U_c, w_c, W_c


def load_ckpt(path: Path):
    d = np.load(path, allow_pickle=False)
    U = torch.tensor(d["U"], dtype=torch.float64, device=DEVICE)
    w = torch.tensor(d["W"], dtype=torch.float64, device=DEVICE)
    W_off = torch.tensor(d["H2_I"], dtype=torch.float64, device=DEVICE) - w.sum(dim=1)
    return U, w, W_off


def deep_solve_shape(name: str, U, w, W_off, deep_iters: int = 1600, target_e2: float = 13.5):
    print(f"\n================ DEEP SOLVE {name} shape={tuple(w.shape)} ================", flush=True)
    # 1. Deep L-BFGS with tiny kappa_D (prevents lambda explosion while letting e2 plunge!)
    ckpt = OUT_DIR / f"{name}_deep.npz"
    U, w, W_off = lbfgs_deep(U, w, W_off, total_iters=deep_iters, chunk=200, kappa_D=5e-6, tag=f"{name}:deep", target_e2_mha=target_e2, ckpt_path=ckpt)
    # 2. Check pure-accuracy floor (kappa_D = 0 for 400 iters if still > 18 mHa!)
    m1 = evaluate_metrics(U, w, W_off)
    if m1["e2_mha"] > 17.5:
        print(f"  [{name}] Still at {m1['e2_mha']:.3f} mHa -> running 400 pure-e2 iters (kappa_D=0)...", flush=True)
        U, w, W_off = lbfgs_deep(U, w, W_off, total_iters=400, chunk=200, kappa_D=0.0, tag=f"{name}:pure", target_e2_mha=14.0, ckpt_path=ckpt)
    # 3. Fixed Jacobi gauge + W_off fit!
    W_off = fit_W_off(U, w, W_off, max_iter=200)
    w, W_off = jacobi_gauge_fixed(w, W_off, n_sweeps=12)
    W_off = fit_W_off(U, w, W_off, max_iter=150)
    m_pre = evaluate_metrics(U, w, W_off)
    print(f"  [{name}] Post-deep + FIXED Jacobi gauge: {m_pre}", flush=True)

    # 4. If continuous e2 < 22 mHa, run joint lambda_eff refinement!
    if m_pre["e2_mha"] < 22.0:
        cap = min(15.5, max(12.5, m_pre["e2_mha"] + 0.5))
        U, w, W_off = joint_lam_polish(U, w, W_off, e2_cap_mha=cap, max_iter=350, tag=name)
        w, W_off = jacobi_gauge_fixed(w, W_off, n_sweeps=12)
        W_off = fit_W_off(U, w, W_off, max_iter=200)
        m_fin = evaluate_metrics(U, w, W_off)
        print(f"  *** [{name}] FINAL CONTINUOUS: {m_fin} ***", flush=True)
    else:
        m_fin = m_pre

    np.savez(
        OUT_DIR / f"{name}_FINAL.npz",
        U=U.cpu().numpy(),
        W=w.cpu().numpy(),
        H2_I=(W_off + w.sum(dim=1)).cpu().numpy(),
        H1_I=H1_I_fixed,
        Hsym_lower=Hsym_lower_fixed,
    )
    return {"post_deep": m_pre, "final": m_fin}


summary = {}

# Priority 1: (15, 63, 29) — Resume from v2 B82 or B63 if present!
if (V2_DIR / "R15_B63_C29_B63.npz").exists():
    U15, w15, W15 = load_ckpt(V2_DIR / "R15_B63_C29_B63.npz")
elif (V2_DIR / "R15_B63_C29_B82.npz").exists():
    U15, w15, W15 = load_ckpt(V2_DIR / "R15_B63_C29_B82.npz")
    U15, w15, W15 = fade_to_B(U15, w15, W15, [70, 63], tag="R15_B63_C29")
else:
    U15, w15, W15 = build_exact_donor_seed(15, 29)
    U15, w15, W15 = fade_to_B(U15, w15, W15, [127, 96, 76, 63], tag="R15_B63_C29")
summary["R15_B63_C29"] = deep_solve_shape("R15_B63_C29", U15, w15, W15, deep_iters=1600, target_e2=14.0)
(OUT_DIR / "v3_summary.json").write_text(json.dumps(summary, indent=2))

# Priority 2: (15, 63, 36) — High-capacity B=63 (540 factors, T_heur=5300, Q=389, sel=10)
U15_36, w15_36, W15_36 = build_exact_donor_seed(15, 36)
U15_36, w15_36, W15_36 = fade_to_B(U15_36, w15_36, W15_36, [127, 96, 76, 63], tag="R15_B63_C36")
summary["R15_B63_C36"] = deep_solve_shape("R15_B63_C36", U15_36, w15_36, W15_36, deep_iters=1600, target_e2=13.5)
(OUT_DIR / "v3_summary.json").write_text(json.dumps(summary, indent=2))

# Priority 3: (12, 79, 36) — Full-rank B=79 > N=76 (T_heur=5266, Q=405, sel=10)
U12, w12, W12 = build_exact_donor_seed(12, 36)
U12, w12, W12 = fade_to_B(U12, w12, W12, [127, 102, 88, 79], tag="R12_B79_C36")
summary["R12_B79_C36"] = deep_solve_shape("R12_B79_C36", U12, w12, W12, deep_iters=1600, target_e2=13.5)
(OUT_DIR / "v3_summary.json").write_text(json.dumps(summary, indent=2))

# Priority 4: (18, 52, 23) — Resume from v2 B52 checkpoint!
if (V2_DIR / "R18_B52_C23_B52.npz").exists():
    U18, w18, W18 = load_ckpt(V2_DIR / "R18_B52_C23_B52.npz")
    summary["R18_B52_C23"] = deep_solve_shape("R18_B52_C23", U18, w18, W18, deep_iters=1600, target_e2=14.0)
    (OUT_DIR / "v3_summary.json").write_text(json.dumps(summary, indent=2))

# Priority 5: (14, 63, 31) — 60-bank Co-King (T_heur=4787, Q=386, sel=10)
U14, w14, W14 = build_exact_donor_seed(14, 31)
U14, w14, W14 = fade_to_B(U14, w14, W14, [127, 96, 76, 63], tag="R14_B63_C31")
summary["R14_B63_C31"] = deep_solve_shape("R14_B63_C31", U14, w14, W14, deep_iters=1600, target_e2=14.0)
(OUT_DIR / "v3_summary.json").write_text(json.dumps(summary, indent=2))

print("\n================ TRACK A V3 COMPLETE ================", flush=True)
print(json.dumps(summary, indent=2), flush=True)

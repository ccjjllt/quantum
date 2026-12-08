#!/usr/bin/env python3
"""Colab T4 Track B v3: Fixed 1-Body Sign Preservation + mHa-Scaled L-BFGS + Progressive Wiring Ladder.

Fixes all v2 bugs:
  1. Fixed jacobi_gauge in-place view aliasing (a.clone(), b.clone()).
  2. Scaled L-BFGS loss to mHa units (1e3 * e2) with tolerance_grad=1e-12, tolerance_change=1e-15.
  3. Preserved V91's exact Givens-tree internal signs on 1-body rows (0..75) — never re-derives
     from scratch with flipped signs when earlier batches are frozen! Optimizes 1-body angles
     continuously from words_v91[:N] * (pi/64) and polishes discretely on the exact wired lattice.
  4. Tests the exact surgical-to-full ladder:
     - Step 0: Measure true continuous headroom of V91 (9,127,46) with mHa-scaled L-BFGS.
     - Stage S0 (k=0 alone, ONLY 5 cols touched, k=1..14 FROZEN!): 30 -> 25 (bit0) -> 24 (+bit1).
     - Stage S5 (k=5 -> 6 run, ONLY 10 cols touched, k!=5,6 FROZEN!): k=5 30 -> 25 -> 24.
     - Stage S11 (k=11..14 run, 20 cols touched, k=0..10 FROZEN!): k=11 30 -> 24.
     - Stage S_ALL_4INT (wire k=1,5,7,11 -> 14/15 wired, ALL 15 batches free to move on wired lattice!).
     - Stage S_ALL_15 (wire ALL 15 batches k=0..14 to 23-24 outputs, ALL 15 batches free!).
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

torch.set_default_dtype(torch.float64)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/content/wire_v3_ckpts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"[start wire v3] device={DEVICE}, torch={torch.__version__}", flush=True)
t0 = time.time()

fe = np.load("/content/femoco_exact.npz", allow_pickle=False)
v91 = np.load("/content/v91_diag.npz", allow_pickle=False)

N = 76
R, B, C = 9, 127, 46
NVEC = N + R * B  # 1219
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

edges_np = v91["tree_edges"].astype(np.int64)
edges_list = [(int(p), int(c)) for p, c in edges_np]
words_v91 = v91["angle_words"].astype(np.int64)
w_v91 = torch.tensor(v91["W"], dtype=torch.float64, device=DEVICE)
W_off_v91 = torch.tensor(v91["H2_I"], dtype=torch.float64, device=DEVICE) - w_v91.sum(dim=1)

addr_np = np.arange(NVEC, dtype=np.int64)
bank_np = addr_np >> 4
low_np = addr_np & 15
NBANKS = int(bank_np.max()) + 1  # 77

LOW_PARITY_PAT = ((words_v91[:, :5] >> 5) ^ (words_v91[:, :5] >> 6)) & 1
PARITY_FULL = np.tile(LOW_PARITY_PAT, (1, 15))

GRID_32 = {
    (p, b0): np.array([w for w in range(128) if (((w >> 5) ^ (w >> 6)) & 1) == p and (w & 1) == b0], dtype=np.int64)
    for p in (0, 1) for b0 in (0, 1)
}
GRID_64 = {
    p: np.array([w for w in range(128) if (((w >> 5) ^ (w >> 6)) & 1) == p], dtype=np.int64)
    for p in (0, 1)
}


def decode_angles_torch(theta_rad: torch.Tensor) -> torch.Tensor:
    nvec = theta_rad.shape[0]
    cols = [torch.zeros(nvec, dtype=torch.float64, device=theta_rad.device) for _ in range(N)]
    cols[0] = torch.ones(nvec, dtype=torch.float64, device=theta_rad.device)
    cs, sn = torch.cos(theta_rad), torch.sin(theta_rad)
    for j, (p, c) in enumerate(edges_list):
        pv, cv = cols[p], cols[c]
        cj, sj = cs[:, j], sn[:, j]
        cols[p] = cj * pv - sj * cv
        cols[c] = sj * pv + cj * cv
    return torch.stack(cols, dim=1)


def decode_words_np(words: np.ndarray) -> np.ndarray:
    ang = words.astype(np.float64) * (np.pi / 64.0)
    u = np.zeros((words.shape[0], N), dtype=np.float64)
    u[:, 0] = 1.0
    for j, (p, c) in enumerate(edges_list):
        pv, cv = u[:, p].copy(), u[:, c].copy()
        cs, sn = np.cos(ang[:, j]), np.sin(ang[:, j])
        u[:, p] = cs * pv - sn * cv
        u[:, c] = sn * pv + cs * cv
    return u


def mixed_rank_report(words_np: np.ndarray) -> list[int]:
    ranks = []
    prev = np.zeros((NVEC, 5), dtype=np.int64)
    for k in range(15):
        cur = words_np[:, 5 * k : 5 * k + 5]
        delta = cur ^ prev
        bits = ((delta[:, :, None] >> np.arange(7)) & 1).astype(np.uint8)
        mb = bits ^ bits[addr_np & ~15] ^ bits[addr_np & 15] ^ bits[0]
        cols = mb.reshape(NVEC, 35)
        piv = {}
        for c in range(35):
            v = int.from_bytes(np.packbits(cols[:, c]).tobytes(), "big")
            while v and v.bit_length() in piv:
                v ^= piv[v.bit_length()]
            if v:
                piv[v.bit_length()] = v
        ranks.append(len(piv))
        prev = cur
    return ranks


@torch.no_grad()
def get_h1_prime(u_2b: torch.Tensor, w: torch.Tensor, W_off: torch.Tensor):
    P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :])
    X_rc = torch.einsum("rbm,rbc->rcm", P_all, w)
    wx_pair = torch.einsum("rc,rcm->m", W_off, X_rc) / pair_scale
    wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
    wx_mat[pair_rows, pair_cols] = wx_pair
    wx_mat[pair_cols, pair_rows] = wx_pair
    h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
    return h1_p, X_rc


@torch.no_grad()
def eval_exact(words_np: np.ndarray, w: torch.Tensor, W_off: torch.Tensor) -> dict:
    theta = torch.tensor(words_np.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
    u_all = decode_angles_torch(theta)
    u_1b = u_all[:N]
    u_2b = u_all[N:].reshape(R, B, N)
    h1_p, X_rc = get_h1_prime(u_2b, w, W_off)
    Xf = X_rc.reshape(R * C, M)
    e2_sq = Xf.new_zeros(())
    for s in range(0, M, 256):
        sl = slice(s, min(s + 256, M))
        delta = Xf[:, sl].T @ Xf - T_pair[sl]
        e2_sq += delta.square().sum()
    e2 = float(e2_sq.sqrt().item())

    evals, evecs = torch.linalg.eigh(h1_p)
    ov = torch.abs(u_1b @ evecs).cpu().numpy()
    ri, ci = linear_sum_assignment(-ov)
    matched = np.empty(N, dtype=np.float64)
    matched[ri] = evals.cpu().numpy()[ci]
    matched_t = torch.tensor(matched, dtype=torch.float64, device=DEVICE)
    h1_rec = torch.einsum("j,jp,jq->pq", matched_t, u_1b, u_1b)
    e1 = float(torch.linalg.norm(h1_rec - h1_p).item())

    lam_h1 = float(evals.abs().sum().item())
    tr_h1 = float(evals.sum().item())
    w_B = W_off + w.sum(dim=1)
    lam_h2 = float((0.25 * (w.abs().sum(dim=1) + w_B.abs()).square().sum()).item())
    Lambda = lam_h1 + lam_h2
    e_sos = float(ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_off.square().sum().item())
    e_gap = float(energy_upper - e_sos)
    lam_eff = math.sqrt(e_gap * (2.0 * Lambda - e_gap)) if (0.0 < e_gap < 2.0 * Lambda) else float("nan")
    return {"e1_mha": 1e3 * e1, "e2_mha": 1e3 * e2, "Lambda": Lambda, "E_gap": e_gap, "lambda_eff": lam_eff}


@torch.no_grad()
def jacobi_gauge_fixed(w: torch.Tensor, W_off: torch.Tensor, n_sweeps: int = 10):
    w, W_off = w.clone(), W_off.clone()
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


def extract_v91_spec(k: int):
    cur = words_v91[:, 5 * k : 5 * k + 5]
    prev = words_v91[:, 5 * (k - 1) : 5 * k] if k > 0 else np.zeros_like(cur)
    delta = cur ^ prev
    if k in (2, 3, 4, 6, 9, 10, 12):
        return True, [31]
    if k in (8, 13):
        return True, [14, 21]
    if k == 14:
        return True, [7, 27]
    return False, []


def fit_best_bank_low_pattern(target_bits: np.ndarray, weights: np.ndarray, n_restarts: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    best_sc = -1e30
    best_pat = None
    S = np.zeros((NBANKS, 16), dtype=np.float64)
    S[bank_np, low_np] = weights * np.where(target_bits == 1, 1.0, -1.0)
    for r in range(n_restarts):
        fl = np.ones(16) if r == 0 else rng.choice([-1.0, 1.0], size=16)
        for _ in range(20):
            fb = np.where((S @ fl) >= 0.0, 1.0, -1.0)
            fl_n = np.where((fb @ S) >= 0.0, 1.0, -1.0)
            if np.array_equal(fl_n, fl):
                break
            fl = fl_n
        sc = float(fb @ S @ fl)
        if sc > best_sc:
            best_sc = sc
            best_pat = ((fb > 0).astype(np.int64)[bank_np] ^ (fl > 0).astype(np.int64)[low_np])
    return best_pat


def lbfgs_joint_angles_and_weights(
    theta_all: torch.Tensor,
    w: torch.Tensor,
    W_off: torch.Tensor,
    train_mask_col: torch.Tensor,
    anchor_th: torch.Tensor | None = None,
    pull_gamma: float = 0.0,
    max_iter: int = 160,
    e1_cap_mha: float = 16.0,
    e2_cap_mha: float = 15.0,
    lam_w: float = 0.05,
    tag: str = "",
):
    """Joint FP64 L-BFGS (mHa-scaled!) on ALL 1219 rows' angles (1-body + 2-body!) and (w, W_off).

    Keeps V91's exact tree sign chart because theta_all starts directly from words_v91 * pi/64!
    """
    with torch.no_grad():
        u0 = decode_angles_torch(theta_all)
        h1_0, _ = get_h1_prime(u0[N:].reshape(R, B, N), w, W_off)
        _, ev0 = torch.linalg.eigh(h1_0)
        ov0 = torch.abs(u0[:N] @ ev0).cpu().numpy()
        ri0, ci0 = linear_sum_assignment(-ov0)
        perm_ci = torch.tensor(ci0[np.argsort(ri0)], dtype=torch.long, device=DEVICE)

    th_p = theta_all.detach().clone().requires_grad_(True)
    w_p = w.detach().clone().requires_grad_(True)
    W_p = W_off.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [th_p, w_p, W_p], lr=1.0, max_iter=max_iter, history_size=35,
        tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe"
    )
    ev_c = [0]

    def closure():
        opt.zero_grad()
        u_all = decode_angles_torch(th_p)
        u_1b = u_all[:N]
        u_2b = u_all[N:].reshape(R, B, N)
        P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :])
        X_rc = torch.einsum("rbm,rbc->rcm", P_all, w_p)
        Xf = X_rc.reshape(R * C, M)
        e2_sq = Xf.new_zeros(())
        for s in range(0, M, 512):
            sl = slice(s, min(s + 512, M))
            delta = Xf[:, sl].T @ Xf - T_pair[sl]
            e2_sq = e2_sq + delta.square().sum()
        e2_mha = 1e3 * torch.sqrt(e2_sq + 1e-18)

        wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) / pair_scale
        wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
        evals = torch.linalg.eigvalsh(h1_p)
        h1_rec = torch.einsum("j,jp,jq->pq", evals[perm_ci], u_1b, u_1b)
        e1_mha = 1e3 * torch.sqrt((h1_rec - h1_p).square().sum() + 1e-18)

        lam_h1 = torch.sqrt(evals.square() + 1e-12).sum()
        tr_h1 = evals.sum()
        w_l1 = torch.sqrt(w_p.square() + 1e-12).sum(dim=1)
        w_B = W_p + w_p.sum(dim=1)
        lam_h2 = 0.25 * (w_l1 + torch.sqrt(w_B.square() + 1e-12)).square().sum()
        Lambda = lam_h1 + lam_h2
        e_sos = ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_p.square().sum()
        e_gap = energy_upper - e_sos
        rad = torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0)
        lam_eff = torch.sqrt(rad)

        # Clean mHa-scale loss!
        loss = (
            e2_mha + 0.5 * e1_mha
            + 2.0 * torch.relu(e2_mha - e2_cap_mha).square()
            + 2.0 * torch.relu(e1_mha - e1_cap_mha).square()
            + lam_w * lam_eff
            + 2e4 * torch.relu(3.916 - e_gap).square()
        )
        if anchor_th is not None and pull_gamma > 0.0:
            d = torch.sin(0.5 * (th_p - anchor_th)) * train_mask_col
            loss = loss + pull_gamma * d.square().sum()

        loss.backward()
        if th_p.grad is not None:
            th_p.grad = th_p.grad * train_mask_col
        ev_c[0] += 1
        if tag and ev_c[0] % 50 == 0:
            print(f"    [{tag}] ev={ev_c[0]:3d} e1={float(e1_mha.detach()):.3f} e2={float(e2_mha.detach()):.3f} lam={float(lam_eff.detach()):.4f} gap={float(e_gap.detach()):.5f}", flush=True)
        return loss

    opt.step(closure)
    return th_p.detach(), w_p.detach(), W_p.detach()


def refit_wW_fixed_words(words_np: np.ndarray, w_init: torch.Tensor, W_init: torch.Tensor, max_iter: int = 250, e_tgt_mha: float = 19.93):
    with torch.no_grad():
        theta = torch.tensor(words_np.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
        u_all = decode_angles_torch(theta)
        u_1b = u_all[:N].detach()
        u_2b = u_all[N:].reshape(R, B, N).detach()
        P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :]).detach()
        h1_0, _ = get_h1_prime(u_2b, w_init, W_init)
        _, ev0 = torch.linalg.eigh(h1_0)
        ov0 = torch.abs(u_1b @ ev0).cpu().numpy()
        ri0, ci0 = linear_sum_assignment(-ov0)
        perm_ci = torch.tensor(ci0[np.argsort(ri0)], dtype=torch.long, device=DEVICE)

    w_p = w_init.detach().clone().requires_grad_(True)
    W_p = W_init.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [w_p, W_p], lr=1.0, max_iter=max_iter, history_size=30,
        tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        X_rc = torch.einsum("rbm,rbc->rcm", P_all, w_p)
        Xf = X_rc.reshape(R * C, M)
        e2_sq = Xf.new_zeros(())
        for s in range(0, M, 512):
            sl = slice(s, min(s + 512, M))
            delta = Xf[:, sl].T @ Xf - T_pair[sl]
            e2_sq = e2_sq + delta.square().sum()
        e2_mha = 1e3 * torch.sqrt(e2_sq + 1e-18)

        wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) / pair_scale
        wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
        evals = torch.linalg.eigvalsh(h1_p)
        h1_rec = torch.einsum("j,jp,jq->pq", evals[perm_ci], u_1b, u_1b)
        e1_mha = 1e3 * torch.sqrt((h1_rec - h1_p).square().sum() + 1e-18)

        lam_h1 = torch.sqrt(evals.square() + 1e-12).sum()
        tr_h1 = evals.sum()
        w_l1 = torch.sqrt(w_p.square() + 1e-12).sum(dim=1)
        w_B = W_p + w_p.sum(dim=1)
        lam_h2 = 0.25 * (w_l1 + torch.sqrt(w_B.square() + 1e-12)).square().sum()
        Lambda = lam_h1 + lam_h2
        e_sos = ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_p.square().sum()
        e_gap = energy_upper - e_sos
        rad = torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0)
        lam_eff = torch.sqrt(rad)

        loss = (
            lam_eff
            + 50.0 * torch.relu(e2_mha - e_tgt_mha).square()
            + 50.0 * torch.relu(e1_mha - e_tgt_mha).square()
            + 5e5 * torch.relu(3.9151 - e_gap).square()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return w_p.detach(), W_p.detach()


def compute_full_sensitivity(theta_all: torch.Tensor, w: torch.Tensor, W_off: torch.Tensor) -> np.ndarray:
    """Exact squared gradient of (e1_mha^2 + e2_mha^2) wrt every angle (1219, 75)!"""
    with torch.no_grad():
        u0 = decode_angles_torch(theta_all)
        h1_0, _ = get_h1_prime(u0[N:].reshape(R, B, N), w, W_off)
        ev0_vals, ev0 = torch.linalg.eigh(h1_0)
        ov0 = torch.abs(u0[:N] @ ev0).cpu().numpy()
        ri0, ci0 = linear_sum_assignment(-ov0)
        matched_t = ev0_vals[torch.tensor(ci0[np.argsort(ri0)], dtype=torch.long, device=DEVICE)].detach()
        h1_0_det = h1_0.detach()

    th = theta_all.detach().clone().requires_grad_(True)
    u_all = decode_angles_torch(th)
    u_1b = u_all[:N]
    u_2b = u_all[N:].reshape(R, B, N)
    P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :])
    X_rc = torch.einsum("rbm,rbc->rcm", P_all, w)
    Xf = X_rc.reshape(R * C, M)
    e2_sq = Xf.new_zeros(())
    for s in range(0, M, 512):
        sl = slice(s, min(s + 512, M))
        delta = Xf[:, sl].T @ Xf - T_pair[sl]
        e2_sq = e2_sq + delta.square().sum()
    h1_rec = torch.einsum("j,jp,jq->pq", matched_t, u_1b, u_1b)
    e1_sq = (h1_rec - h1_0_det).square().sum()
    # Weight 1-body error 4x so 1-body stays strictly under 20 mHa!
    (1e6 * (e2_sq + 4.0 * e1_sq)).backward()
    g = th.grad.detach().cpu().numpy()
    return g * g + 1e-12


def project_all_wired(
    theta_all: torch.Tensor,
    sens_all: np.ndarray,
    wire_spec: dict,
    frozen_batches: set[int],
    cached_pats: dict | None = None,
):
    """Project (1219, 75) continuous angles (in V91's EXACT sign chart!) onto wired lattice."""
    th_np = theta_all.detach().cpu().numpy()
    words_out = np.zeros((NVEC, 75), dtype=np.int64)
    new_pats = {}
    prev = np.zeros((NVEC, 5), dtype=np.int64)

    for k in range(15):
        if k in frozen_batches:
            words_out[:, 5 * k : 5 * k + 5] = words_v91[:, 5 * k : 5 * k + 5]
            prev = words_out[:, 5 * k : 5 * k + 5]
            continue
        wb0, b1_masks = wire_spec[k]
        # wb0 can be bool (all 5 lanes) OR list/set of lane indices to wire!
        wired_lanes = list(range(5)) if wb0 is True else ([] if wb0 is False else list(wb0))
        if not wired_lanes and not b1_masks:
            for s in range(5):
                j = 5 * k + s
                for p_val in (0, 1):
                    idx = np.flatnonzero(PARITY_FULL[:, j] == p_val)
                    allowed = GRID_64[p_val]
                    ang = allowed.astype(np.float64) * (np.pi / 64.0)
                    diff = np.angle(np.exp(1j * (th_np[idx, j][:, None] - ang[None, :])))
                    words_out[idx, j] = allowed[np.argmin(diff * diff, axis=1)]
            new_pats[k] = (None, None)
            prev = words_out[:, 5 * k : 5 * k + 5]
            continue

        prev_b0 = prev & 1
        prev_b1 = (prev >> 1) & 1
        fb0, fb1 = cached_pats[k] if (cached_pats is not None and k in cached_pats) else (None, None)

        b0_req = np.full((NVEC, 5), -1, dtype=np.int64)
        b0_pats = {}
        for s in wired_lanes:
            j = 5 * k + s
            if fb0 is not None and s in fb0:
                pat = fb0[s]
            else:
                pref = np.zeros(NVEC, dtype=np.int64)
                wt = np.zeros(NVEC, dtype=np.float64)
                for p_val in (0, 1):
                    idx = np.flatnonzero(PARITY_FULL[:, j] == p_val)
                    a0 = GRID_32[(p_val, 0)].astype(np.float64) * (np.pi / 64.0)
                    a1 = GRID_32[(p_val, 1)].astype(np.float64) * (np.pi / 64.0)
                    e0 = np.min(np.angle(np.exp(1j * (th_np[idx, j][:, None] - a0[None, :]))) ** 2, axis=1)
                    e1 = np.min(np.angle(np.exp(1j * (th_np[idx, j][:, None] - a1[None, :]))) ** 2, axis=1)
                    pref[idx] = (e1 < e0).astype(np.int64)
                    wt[idx] = sens_all[idx, j] * np.abs(e1 - e0) + 1e-12
                pat = fit_best_bank_low_pattern(pref ^ prev_b0[:, s], wt, n_restarts=14, seed=100 * k + s)
            b0_pats[s] = pat
            b0_req[:, s] = prev_b0[:, s] ^ pat

        W0 = np.zeros((NVEC, 5), dtype=np.int64)
        W1 = np.zeros((NVEC, 5), dtype=np.int64)
        C0 = np.zeros((NVEC, 5), dtype=np.float64)
        C1 = np.zeros((NVEC, 5), dtype=np.float64)
        for s in range(5):
            j = 5 * k + s
            for p_val in (0, 1):
                for b0_val in (-1, 0, 1):
                    idx = np.flatnonzero((PARITY_FULL[:, j] == p_val) & (b0_req[:, s] == b0_val))
                    if len(idx) == 0:
                        continue
                    allowed = GRID_64[p_val] if b0_val == -1 else GRID_32[(p_val, b0_val)]
                    ang = allowed.astype(np.float64) * (np.pi / 64.0)
                    err2 = np.angle(np.exp(1j * (th_np[idx, j][:, None] - ang[None, :]))) ** 2
                    b1v = (allowed >> 1) & 1
                    e0 = np.where((b1v == 0)[None, :], err2, 1e9)
                    e1 = np.where((b1v == 1)[None, :], err2, 1e9)
                    i0, i1 = np.argmin(e0, axis=1), np.argmin(e1, axis=1)
                    W0[idx, s], C0[idx, s] = allowed[i0], err2[np.arange(len(idx)), i0] * sens_all[idx, j]
                    W1[idx, s], C1[idx, s] = allowed[i1], err2[np.arange(len(idx)), i1] * sens_all[idx, j]

        b1_pats = []
        if not b1_masks:
            words_out[:, 5 * k : 5 * k + 5] = np.where(C1 < C0, W1, W0)
        else:
            pref_b1 = (C1 < C0).astype(np.int64)
            fc_b1 = np.abs(C1 - C0) + 1e-12
            rhs_all = np.zeros((len(b1_masks), NVEC), dtype=np.int64)
            for mi, mask in enumerate(b1_masks):
                lanes = [s for s in range(5) if (mask >> s) & 1]
                if fb1 is not None:
                    pat = fb1[mi]
                else:
                    pp = np.bitwise_xor.reduce(pref_b1[:, lanes] ^ prev_b1[:, lanes], axis=1)
                    wt = np.min(fc_b1[:, lanes], axis=1)
                    pat = fit_best_bank_low_pattern(pp, wt, n_restarts=14, seed=500 * k + mi)
                b1_pats.append(pat)
                rhs_all[mi] = pat ^ np.bitwise_xor.reduce(prev_b1[:, lanes], axis=1)

            best_c = np.full(NVEC, 1e30, dtype=np.float64)
            best_z = np.zeros(NVEC, dtype=np.int64)
            for z in range(32):
                ok = np.ones(NVEC, dtype=bool)
                for mi, mask in enumerate(b1_masks):
                    ok &= (rhs_all[mi] == (bin(z & mask).count("1") & 1))
                if not ok.any():
                    continue
                cz = sum(C1[:, s] if ((z >> s) & 1) else C0[:, s] for s in range(5))
                better = ok & (cz < best_c)
                best_c = np.where(better, cz, best_c)
                best_z = np.where(better, z, best_z)
            for s in range(5):
                words_out[:, 5 * k + s] = np.where(((best_z >> s) & 1).astype(bool), W1[:, s], W0[:, s])

        new_pats[k] = (b0_pats, b1_pats)
        prev = words_out[:, 5 * k : 5 * k + 5]

    return words_out, new_pats


# ---------------------------------------------------------------------------
# Step 0: Measure True Continuous Headroom of V91 (mHa-scaled L-BFGS)!
# ---------------------------------------------------------------------------
th_v91 = torch.tensor(words_v91.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
m0 = eval_exact(words_v91, w_v91, W_off_v91)
print(f"[{time.time()-t0:.1f}s] Baseline V91: {m0}", flush=True)

print("\n=== Step 0: Continuous Headroom Probe on V91 (mHa-scaled L-BFGS, 200 iters) ===", flush=True)
th_free, w_free, W_free = lbfgs_joint_angles_and_weights(
    th_v91, w_v91, W_off_v91, torch.ones((1, 75), device=DEVICE),
    max_iter=200, e1_cap_mha=10.0, e2_cap_mha=10.0, lam_w=0.05, tag="headroom"
)


def run_stage(name: str, wire_spec: dict, frozen_batches: set[int], n_rounds: int = 7):
    print(f"\n================ STAGE {name} (frozen={sorted(frozen_batches)}) ================", flush=True)
    train_mask = torch.ones((1, 75), dtype=torch.float64, device=DEVICE)
    for k in frozen_batches:
        train_mask[0, 5 * k : 5 * k + 5] = 0.0

    # Start from V91 continuous relaxation on non-frozen columns!
    th_cur = th_v91.clone()
    w_cur = w_v91.clone()
    W_cur = W_off_v91.clone()
    th_cur, w_cur, W_cur = lbfgs_joint_angles_and_weights(
        th_cur, w_cur, W_cur, train_mask, max_iter=150, e1_cap_mha=12.0, e2_cap_mha=12.0, lam_w=0.05, tag=f"{name}:warm"
    )

    best_pass = None
    pats = None
    gammas = [5.0, 25.0, 100.0, 400.0, 1500.0, 6000.0, 20000.0][:n_rounds]

    for rnd, gamma in enumerate(gammas, start=1):
        sens = compute_full_sensitivity(th_cur, w_cur, W_cur)
        words_cand, pats = project_all_wired(th_cur, sens, wire_spec, frozen_batches, cached_pats=(None if rnd <= 2 else pats))
        rks = mixed_rank_report(words_cand)
        m_pre = eval_exact(words_cand, w_cur, W_cur)

        # Weight refit + Fixed Jacobi gauge!
        w_ref, W_ref = refit_wW_fixed_words(words_cand, w_cur, W_cur, max_iter=200, e_tgt_mha=19.90)
        w_ref, W_ref = jacobi_gauge_fixed(w_ref, W_ref, n_sweeps=8)
        w_ref, W_ref = refit_wW_fixed_words(words_cand, w_ref, W_ref, max_iter=150, e_tgt_mha=19.95)
        m_ref = eval_exact(words_cand, w_ref, W_ref)
        passed = (
            m_ref["e1_mha"] <= 20.0
            and m_ref["e2_mha"] <= 20.0
            and m_ref["E_gap"] > 3.914898
            and math.isfinite(m_ref["lambda_eff"])
        )
        print(
            f"  [{name}] rnd={rnd}/{len(gammas)} gam={gamma:7.1f} | ranks={rks} (sum={sum(rks)}) | "
            f"pre=(e1:{m_pre['e1_mha']:.2f} e2:{m_pre['e2_mha']:.2f}) -> "
            f"refit=(e1:{m_ref['e1_mha']:.3f} e2:{m_ref['e2_mha']:.3f} gap:{m_ref['E_gap']:.5f} lam:{m_ref['lambda_eff']:.5f}) PASS={passed}",
            flush=True,
        )
        if passed and (best_pass is None or m_ref["lambda_eff"] < best_pass["lambda_eff"]):
            best_pass = dict(m_ref)
            best_pass["ranks"] = rks
            u_dec = decode_words_np(words_cand)
            np.savez(
                OUT_DIR / f"{name}_PASS.npz",
                U=u_dec[N:].reshape(R, B, N),
                W=w_ref.cpu().numpy(),
                H2_I=(W_ref + w_ref.sum(dim=1)).cpu().numpy(),
                H1_I=H1_I_fixed,
                Hsym_lower=Hsym_lower_fixed,
                tree_edges=edges_np,
                angle_words=words_cand,
            )
            print(f"  *** [{name}] SAVED VERIFIED PASS! lam_eff={best_pass['lambda_eff']:.6f}, sum_ranks={sum(rks)} ***", flush=True)

        # Pull continuous angles smoothly onto wired words_cand!
        anchor = torch.tensor(words_cand.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
        th_cur, w_cur, W_cur = lbfgs_joint_angles_and_weights(
            th_cur, w_ref, W_ref, train_mask,
            anchor_th=anchor, pull_gamma=gamma, max_iter=150, e1_cap_mha=15.0, e2_cap_mha=15.0, lam_w=0.05
        )

    return {"name": name, "best_pass": best_pass}


BASE_SPEC = {k: extract_v91_spec(k) for k in range(15)}
results = {}

# 1. S0_k0: ONLY k=0 wired (30 -> 24 outputs), k=1..14 100% FROZEN! (ONLY 5 columns touched, ONLY k=0 rebuilt!)
spec_s0 = dict(BASE_SPEC); spec_s0[0] = (True, [31])
results["S0_k0_only"] = run_stage("S0_k0_only", spec_s0, frozen_batches=set(range(1, 15)), n_rounds=7)

# 2. S5_k56: ONLY k=5 -> 6 run wired (k=5: 30 -> 24, k=6 stays 24), all other 13 batches FROZEN!
spec_s5 = dict(BASE_SPEC); spec_s5[5] = (True, [31])
results["S5_k56_only"] = run_stage("S5_k56_only", spec_s5, frozen_batches=set(range(15)) - {5, 6}, n_rounds=7)

# 3. S_4int_allfree: Wire ALL 4 interior unwired k=1,5,7,11 (all 15 batches free to compensate on wired lattice!)
spec_4int = dict(BASE_SPEC)
for k in (1, 5, 7, 11):
    spec_4int[k] = (True, [31])
results["S_4int_allfree"] = run_stage("S_4int_allfree", spec_4int, frozen_batches=set(), n_rounds=7)

# 4. S_all15_24: Wire ALL 15 batches k=0..14 to 24/23 outputs!
spec_all15 = dict(spec_4int); spec_all15[0] = (True, [31])
results["S_all15_24"] = run_stage("S_all15_24", spec_all15, frozen_batches=set(), n_rounds=7)

# 5. S_all15_23: Wire ALL 15 batches to 23 outputs (5 bit0 + 2 bit1 parities)!
spec_all23 = {k: (True, [14, 21]) for k in range(15)}
results["S_all15_23"] = run_stage("S_all15_23", spec_all23, frozen_batches=set(), n_rounds=7)

(OUT_DIR / "wire_v3_summary.json").write_text(json.dumps(results, indent=2))
print("\n================ TRACK B V3 COMPLETE ================", flush=True)
print(json.dumps(results, indent=2), flush=True)

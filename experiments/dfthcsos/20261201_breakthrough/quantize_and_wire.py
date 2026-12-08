#!/usr/bin/env python3
"""FP32-Turbo Batch-by-Batch Compensated 7-Bit Givens Quantizer + Differential Bit-Wiring + Exact FP64 Refit.

Works for ANY DF-THC shape (R, B, C) (both sel=11 V91 (9,127,46) AND sel=10 winners like (12,79,36), (15,63,29), (10,94,43)!).

Algorithm:
  1. Load continuous factorization (U, w, H2_I) and Givens tree_edges (75, 2).
  2. Exact backward Givens inversion of U -> continuous angles theta_2b (R*B, 75) matching
     exact low-address quadratic parity bit5^bit6 = m_s(a & 15) on all addresses (zero error!).
  3. Batch-by-batch locking k = 0, 1, ..., 14 (root-to-leaf compensation!):
     - Fit optimal bank+low dither patterns for batch k's wired bit0 lanes & bit1 parities
       using exact gradient sensitivity of e2^2!
     - Snap batch k to exact integer 7-bit words on the wired lattice (preserving bit5^bit6 = m_s(l)).
     - Freeze batches 0..k and run fast FP32 L-BFGS (250 iters, ~5s!) on FREE batches k+1..14 + w
       so the remaining free edges COMPLETELY ABSORB batch k's rounding error!
  4. Once all 15 batches of 2-body rows are locked:
     - Exact FP64 weight refit (w, W_off) + fixed Jacobi orthogonal C x C gauge!
     - Compute exact eigenvectors of h1_prime, match to rows 0..75, and run the EXACT SAME
       batch-by-batch compensated Givens locking k = 0..14 on rows 0..75 (using the SAME
       bank+low dither patterns already fixed for batches 0..14 so rows 0..75 obey the EXACT
       same wired transitions!).
  5. Final tight FP64 (w, W_off) refit + Jacobi gauge + exact official verifier metric check!
     Saves complete verifier-ready submission .npz (U, W, H2_I, H1_I, Hsym_lower, tree_edges, angle_words).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N = 76
M = N * (N + 1) // 2  # 2926

# Low-address quadratic monomial masks (slot s=0..4 -> x0&x1, x0&x2, x1&x2, x0&x3, x1&x3)
LOW_QUAD_MASKS = (3, 5, 6, 9, 10)

GRID_32 = {
    (p, b0): np.array([w for w in range(128) if (((w >> 5) ^ (w >> 6)) & 1) == p and (w & 1) == b0], dtype=np.int64)
    for p in (0, 1) for b0 in (0, 1)
}
GRID_64 = {
    p: np.array([w for w in range(128) if (((w >> 5) ^ (w >> 6)) & 1) == p], dtype=np.int64)
    for p in (0, 1)
}


class ExactEnv:
    def __init__(self, femoco_npz: str):
        fe = np.load(femoco_npz, allow_pickle=False)
        self.pair_rows = torch.tensor(fe["pair_rows"], dtype=torch.long, device=DEVICE)
        self.pair_cols = torch.tensor(fe["pair_cols"], dtype=torch.long, device=DEVICE)
        self.pair_scale_64 = torch.tensor(fe["pair_scale"], dtype=torch.float64, device=DEVICE)
        self.pair_scale_32 = self.pair_scale_64.to(torch.float32)

        tril_i, tril_j = np.tril_indices(M)
        T_np = np.zeros((M, M), dtype=np.float64)
        T_np[tril_i, tril_j] = fe["T_pair_tril"]
        T_np[tril_j, tril_i] = fe["T_pair_tril"]
        self.T_64 = torch.tensor(T_np, dtype=torch.float64, device=DEVICE)
        self.T_32 = self.T_64.to(torch.float32)
        del T_np

        self.h1_thc = torch.tensor(fe["h1_thc"], dtype=torch.float64, device=DEVICE)
        self.S_mat = torch.tensor(fe["S"], dtype=torch.float64, device=DEVICE)
        self.beta_1 = float(fe["beta_1"])
        self.ecore = float(fe["ecore"])
        self.electrons = int(fe["electrons"])
        self.energy_upper = float(fe["energy_upper"])
        self.H1_I_fixed = fe["H1_I"]
        self.Hsym_lower_fixed = fe["Hsym_lower"]
        self.h1_base = self.h1_thc - 0.5 * self.electrons * self.S_mat + self.beta_1 * torch.eye(N, dtype=torch.float64, device=DEVICE)

    def decode_angles(self, theta: torch.Tensor, edges_list: list[tuple[int, int]]) -> torch.Tensor:
        nvec = theta.shape[0]
        dt = theta.dtype
        cols = [torch.zeros(nvec, dtype=dt, device=theta.device) for _ in range(N)]
        cols[0] = torch.ones(nvec, dtype=dt, device=theta.device)
        cs, sn = torch.cos(theta), torch.sin(theta)
        for j, (p, c) in enumerate(edges_list):
            pv, cv = cols[p], cols[c]
            cj, sj = cs[:, j], sn[:, j]
            cols[p] = cj * pv - sj * cv
            cols[c] = sj * pv + cj * cv
        return torch.stack(cols, dim=1)

    def e2_32(self, u_2b: torch.Tensor, w32: torch.Tensor) -> torch.Tensor:
        P = (u_2b[:, :, self.pair_rows] * u_2b[:, :, self.pair_cols]) * self.pair_scale_32[None, None, :]
        X_rc = torch.einsum("rbm,rbc->rcm", P, w32)
        R, _, C = w32.shape
        Xf = X_rc.reshape(R * C, M)
        delta = Xf.T @ Xf - self.T_32
        return torch.sqrt(delta.square().sum() + 1e-12)

    @torch.no_grad()
    def eval_exact(self, words_np: np.ndarray, edges_list: list[tuple[int, int]], w64: torch.Tensor, W64: torch.Tensor) -> dict:
        R, B, C = w64.shape
        th = torch.tensor(words_np.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
        u_all = self.decode_angles(th, edges_list)
        u_1b = u_all[:N]
        u_2b = u_all[N:].reshape(R, B, N)
        P = (u_2b[:, :, self.pair_rows] * u_2b[:, :, self.pair_cols]) * self.pair_scale_64[None, None, :]
        X_rc = torch.einsum("rbm,rbc->rcm", P, w64)
        Xf = X_rc.reshape(R * C, M)
        tot = Xf.new_zeros(())
        for s in range(0, M, 256):
            sl = slice(s, min(s + 256, M))
            tot += (Xf[:, sl].T @ Xf - self.T_64[sl]).square().sum()
        e2 = float(tot.sqrt().item())

        wx_pair = torch.einsum("rc,rcm->m", W64, X_rc) / self.pair_scale_64
        wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wx_mat[self.pair_rows, self.pair_cols] = wx_pair
        wx_mat[self.pair_cols, self.pair_rows] = wx_pair
        h1_p = 0.5 * ((self.h1_base - wx_mat) + (self.h1_base - wx_mat).T)
        evals, evecs = torch.linalg.eigh(h1_p)

        ov = torch.abs(u_1b @ evecs).cpu().numpy()
        ri, ci = linear_sum_assignment(-ov)
        matched = np.empty(N, dtype=np.float64)
        matched[ri] = evals.cpu().numpy()[ci]
        h1_rec = torch.einsum("j,jp,jq->pq", torch.tensor(matched, dtype=torch.float64, device=DEVICE), u_1b, u_1b)
        e1 = float(torch.linalg.norm(h1_rec - h1_p).item())

        lam_h1 = float(evals.abs().sum().item())
        tr_h1 = float(evals.sum().item())
        w_B = W64 + w64.sum(dim=1)
        lam_h2 = float((0.25 * (w64.abs().sum(dim=1) + w_B.abs()).square().sum()).item())
        Lambda = lam_h1 + lam_h2
        e_sos = float(self.ecore - self.electrons * self.beta_1 - (lam_h1 - tr_h1) - 0.5 * W64.square().sum().item())
        e_gap = float(self.energy_upper - e_sos)
        lam_eff = math.sqrt(e_gap * (2.0 * Lambda - e_gap)) if (0.0 < e_gap < 2.0 * Lambda) else float("nan")
        return {
            "e1_mha": 1e3 * e1,
            "e2_mha": 1e3 * e2,
            "Lambda": Lambda,
            "E_gap": e_gap,
            "lambda_eff": lam_eff,
            "pass": bool(1e3 * e1 <= 20.0 and 1e3 * e2 <= 20.0 and e_gap > 3.914898 and Lambda > 49.0 and math.isfinite(lam_eff)),
        }


def make_parity_full(nvec: int) -> np.ndarray:
    """(nvec, 75) target bit5^bit6 = low_quad_monomial pattern per slot 0..4."""
    low = np.arange(nvec, dtype=np.int64) & 15
    pat5 = np.stack([((low & m) == m).astype(np.int64) for m in LOW_QUAD_MASKS], axis=1)
    return np.tile(pat5, (1, 15))


def backward_givens_angles(u_np: np.ndarray, edges_list: list[tuple[int, int]], parity_target: np.ndarray) -> np.ndarray:
    """Exact continuous Givens angles matching target bit5^bit6 parity (zero projector error!)."""
    v = u_np.copy().astype(np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    theta = np.zeros((v.shape[0], N - 1), dtype=np.float64)
    for j in reversed(range(N - 1)):
        p, c = edges_list[j]
        pa, ca = v[:, p], v[:, c]
        r = np.hypot(pa, ca)
        th = np.mod(np.arctan2(ca, pa), 2.0 * np.pi)
        want_odd = parity_target[:, j].astype(bool)
        q = np.rint(th * (64.0 / np.pi)).astype(np.int64) % 128
        flip = ((((q >> 5) ^ (q >> 6)) & 1).astype(bool)) ^ want_odd
        th = np.where(flip, np.mod(th + np.pi, 2.0 * np.pi), th)
        r = np.where(flip, -r, r)
        theta[:, j] = th
        v[:, p] = r
        v[:, c] = 0.0
    return theta


def fit_bank_low_dither(target_bits: np.ndarray, weights: np.ndarray, rows_idx: np.ndarray, n_banks: int, n_restarts: int = 14, seed: int = 0):
    """Find fb (n_banks,) and fl (16,) minimizing weighted Hamming mismatch on rows_idx."""
    rng = np.random.default_rng(seed)
    banks = rows_idx >> 4
    lows = rows_idx & 15
    S = np.zeros((n_banks, 16), dtype=np.float64)
    S[banks, lows] = weights * np.where(target_bits == 1, 1.0, -1.0)
    best_sc = -1e30
    best_fb = best_fl = None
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
            best_fb = (fb > 0).astype(np.int64)
            best_fl = (fl > 0).astype(np.int64)
    return best_fb, best_fl


def mixed_ranks(words_np: np.ndarray) -> list[int]:
    nvec = words_np.shape[0]
    addr = np.arange(nvec, dtype=np.int64)
    ranks = []
    prev = np.zeros((nvec, 5), dtype=np.int64)
    for k in range(15):
        cur = words_np[:, 5 * k : 5 * k + 5]
        delta = cur ^ prev
        bits = ((delta[:, :, None] >> np.arange(7)) & 1).astype(np.uint8)
        mb = bits ^ bits[addr & ~15] ^ bits[addr & 15] ^ bits[0]
        cols = mb.reshape(nvec, 35)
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


def snap_batch_with_dither(
    th_batch: np.ndarray,
    sens_batch: np.ndarray,
    prev_words: np.ndarray,
    par_batch: np.ndarray,
    rows_idx: np.ndarray,
    n_banks: int,
    wire_b0: bool,
    b1_masks: list[int],
    fixed_b0_dither=None,
    fixed_b1_dither=None,
):
    """Snap (len(rows_idx), 5) continuous angles onto exact 7-bit lattice (free or wired with bank+low dither)."""
    nr = len(rows_idx)
    banks = rows_idx >> 4
    lows = rows_idx & 15
    if not wire_b0:
        out = np.zeros((nr, 5), dtype=np.int64)
        for s in range(5):
            for pv in (0, 1):
                idx = np.flatnonzero(par_batch[:, s] == pv)
                if len(idx) == 0:
                    continue
                al = GRID_64[pv]
                ang = al.astype(np.float64) * (np.pi / 64.0)
                diff = np.angle(np.exp(1j * (th_batch[idx, s][:, None] - ang[None, :])))
                out[idx, s] = al[np.argmin(diff * diff, axis=1)]
        return out, None, None

    prev_b0 = prev_words & 1
    prev_b1 = (prev_words >> 1) & 1
    b0_req = np.zeros((nr, 5), dtype=np.int64)
    b0_dither = []
    for s in range(5):
        if fixed_b0_dither is not None:
            fb, fl = fixed_b0_dither[s]
        else:
            pref = np.zeros(nr, dtype=np.int64)
            wt = np.zeros(nr, dtype=np.float64)
            for pv in (0, 1):
                idx = np.flatnonzero(par_batch[:, s] == pv)
                if len(idx) == 0:
                    continue
                a0 = GRID_32[(pv, 0)].astype(np.float64) * (np.pi / 64.0)
                a1 = GRID_32[(pv, 1)].astype(np.float64) * (np.pi / 64.0)
                e0 = np.min(np.angle(np.exp(1j * (th_batch[idx, s][:, None] - a0[None, :]))) ** 2, axis=1)
                e1 = np.min(np.angle(np.exp(1j * (th_batch[idx, s][:, None] - a1[None, :]))) ** 2, axis=1)
                pref[idx] = (e1 < e0).astype(np.int64)
                wt[idx] = sens_batch[idx, s] * np.abs(e1 - e0) + 1e-12
            fb, fl = fit_bank_low_dither(pref ^ prev_b0[:, s], wt, rows_idx, n_banks, seed=100 + s)
        b0_dither.append((fb, fl))
        b0_req[:, s] = prev_b0[:, s] ^ (fb[banks] ^ fl[lows])

    W0 = np.zeros((nr, 5), dtype=np.int64)
    W1 = np.zeros((nr, 5), dtype=np.int64)
    C0 = np.zeros((nr, 5), dtype=np.float64)
    C1 = np.zeros((nr, 5), dtype=np.float64)
    for s in range(5):
        for pv in (0, 1):
            for b0v in (0, 1):
                idx = np.flatnonzero((par_batch[:, s] == pv) & (b0_req[:, s] == b0v))
                if len(idx) == 0:
                    continue
                al = GRID_32[(pv, b0v)]
                ang = al.astype(np.float64) * (np.pi / 64.0)
                err2 = np.angle(np.exp(1j * (th_batch[idx, s][:, None] - ang[None, :]))) ** 2
                b1v = (al >> 1) & 1
                e0 = np.where((b1v == 0)[None, :], err2, 1e9)
                e1 = np.where((b1v == 1)[None, :], err2, 1e9)
                i0, i1 = np.argmin(e0, axis=1), np.argmin(e1, axis=1)
                W0[idx, s], C0[idx, s] = al[i0], err2[np.arange(len(idx)), i0] * sens_batch[idx, s]
                W1[idx, s], C1[idx, s] = al[i1], err2[np.arange(len(idx)), i1] * sens_batch[idx, s]

    if not b1_masks:
        return np.where(C1 < C0, W1, W0), b0_dither, []

    pref_b1 = (C1 < C0).astype(np.int64)
    fc_b1 = np.abs(C1 - C0) + 1e-12
    b1_dither = []
    rhs_all = np.zeros((len(b1_masks), nr), dtype=np.int64)
    for mi, mask in enumerate(b1_masks):
        lanes = [s for s in range(5) if (mask >> s) & 1]
        if fixed_b1_dither is not None:
            fb, fl = fixed_b1_dither[mi]
        else:
            pp = np.bitwise_xor.reduce(pref_b1[:, lanes] ^ prev_b1[:, lanes], axis=1)
            wt = np.min(fc_b1[:, lanes], axis=1)
            fb, fl = fit_bank_low_dither(pp, wt, rows_idx, n_banks, seed=500 + mi)
        b1_dither.append((fb, fl))
        rhs_all[mi] = (fb[banks] ^ fl[lows]) ^ np.bitwise_xor.reduce(prev_b1[:, lanes], axis=1)

    best_c = np.full(nr, 1e30, dtype=np.float64)
    best_z = np.zeros(nr, dtype=np.int64)
    for z in range(32):
        ok = np.ones(nr, dtype=bool)
        for mi, mask in enumerate(b1_masks):
            ok &= (rhs_all[mi] == (bin(z & mask).count("1") & 1))
        if not ok.any():
            continue
        cz = sum(C1[:, s] if ((z >> s) & 1) else C0[:, s] for s in range(5))
        better = ok & (cz < best_c)
        best_c = np.where(better, cz, best_c)
        best_z = np.where(better, z, best_z)

    out = np.zeros((nr, 5), dtype=np.int64)
    for s in range(5):
        out[:, s] = np.where(((best_z >> s) & 1).astype(bool), W1[:, s], W0[:, s])
    return out, b0_dither, b1_dither


@torch.no_grad()
def jacobi_gauge_64(w: torch.Tensor, W_off: torch.Tensor, n_sweeps: int = 12):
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
                    a, b = Mmat[:, i].clone(), Mmat[:, j].clone()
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


def refit_wW_exact_64(env: ExactEnv, words_np: np.ndarray, edges_list, w_init: torch.Tensor, W_init: torch.Tensor, max_iter: int = 250, e_tgt_mha: float = 19.93):
    R, B, C = w_init.shape
    with torch.no_grad():
        th = torch.tensor(words_np.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
        u_all = env.decode_angles(th, edges_list)
        u_1b = u_all[:N].detach()
        u_2b = u_all[N:].reshape(R, B, N).detach()
        P_all = ((u_2b[:, :, env.pair_rows] * u_2b[:, :, env.pair_cols]) * env.pair_scale_64[None, None, :]).detach()
        X0 = torch.einsum("rbm,rbc->rcm", P_all, w_init)
        wx0 = torch.einsum("rc,rcm->m", W_init, X0) / env.pair_scale_64
        wxm0 = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wxm0[env.pair_rows, env.pair_cols] = wx0
        wxm0[env.pair_cols, env.pair_rows] = wx0
        h1p0 = 0.5 * ((env.h1_base - wxm0) + (env.h1_base - wxm0).T)
        _, ev0 = torch.linalg.eigh(h1p0)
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
        tot = Xf.new_zeros(())
        for s in range(0, M, 512):
            sl = slice(s, min(s + 512, M))
            tot = tot + (Xf[:, sl].T @ Xf - env.T_64[sl]).square().sum()
        e2_mha = 1e3 * torch.sqrt(tot + 1e-18)

        wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) / env.pair_scale_64
        wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wx_mat[env.pair_rows, env.pair_cols] = wx_pair
        wx_mat[env.pair_cols, env.pair_rows] = wx_pair
        h1_p = 0.5 * ((env.h1_base - wx_mat) + (env.h1_base - wx_mat).T)
        evals = torch.linalg.eigvalsh(h1_p)
        h1_rec = torch.einsum("j,jp,jq->pq", evals[perm_ci], u_1b, u_1b)
        e1_mha = 1e3 * torch.sqrt((h1_rec - h1_p).square().sum() + 1e-18)

        lam_h1 = torch.sqrt(evals.square() + 1e-12).sum()
        tr_h1 = evals.sum()
        wl1 = torch.sqrt(w_p.square() + 1e-12).sum(dim=1)
        wB = W_p + w_p.sum(dim=1)
        lam_h2 = 0.25 * (wl1 + torch.sqrt(wB.square() + 1e-12)).square().sum()
        Lambda = lam_h1 + lam_h2
        e_sos = env.ecore - env.electrons * env.beta_1 - (lam_h1 - tr_h1) - 0.5 * W_p.square().sum()
        e_gap = env.energy_upper - e_sos
        rad = torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0)
        lam_eff = torch.sqrt(rad)

        loss = (
            lam_eff
            + 80.0 * torch.relu(e2_mha - e_tgt_mha).square()
            + 80.0 * torch.relu(e1_mha - e_tgt_mha).square()
            + 5e5 * torch.relu(3.9151 - e_gap).square()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return w_p.detach(), W_p.detach()


def quantize_factorization(
    env: ExactEnv,
    U_cont: np.ndarray,      # (R, B, 76)
    w_cont: np.ndarray,      # (R, B, C)
    W_off_cont: np.ndarray,  # (R, C)
    edges_np: np.ndarray,    # (75, 2)
    wire_spec: dict[int, tuple[bool, list[int]]],
    tag: str,
    out_npz: Path,
    lbfgs_per_batch: int = 220,
    kappa_D: float = 5e-6,
):
    """Batch-by-batch compensated 7-bit Givens quantization + wiring + exact FP64 refit!"""
    t0 = time.time()
    R, B, C = w_cont.shape
    NVEC = N + R * B
    NBANKS = (NVEC + 15) // 16
    edges_list = [(int(p), int(c)) for p, c in edges_np]
    par_full = make_parity_full(NVEC)

    print(f"\n================ QUANTIZE {tag} shape=({R},{B},{C}) nvec={NVEC} ================", flush=True)
    # 1. Exact continuous Givens angles for 2-body rows (N .. NVEC-1)
    u2_flat = U_cont.reshape(R * B, N)
    th2_np = backward_givens_angles(u2_flat, edges_list, par_full[N:])
    # Verify exact round-trip!
    th2_t32 = torch.tensor(th2_np, dtype=torch.float32, device=DEVICE)
    w32 = torch.tensor(w_cont, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        e2_start = float(env.e2_32(env.decode_angles(th2_t32, edges_list).reshape(R, B, N), w32)) * 1e3
    print(f"  [{tag}] Exact Givens round-trip start: e2={e2_start:.4f} mHa", flush=True)

    # 2. Batch-by-batch compensated locking k = 0..14 on 2-body rows!
    rows_2b = np.arange(N, NVEC, dtype=np.int64)
    words_2b = np.zeros((R * B, 75), dtype=np.int64)
    dither_cache = {}
    prev_2b = np.zeros((R * B, 5), dtype=np.int64)

    for k in range(15):
        # Compute exact gradient sensitivity of e2^2 wrt batch k angles!
        th_sens = th2_t32.detach().clone().requires_grad_(True)
        e2_s = env.e2_32(env.decode_angles(th_sens, edges_list).reshape(R, B, N), w32.detach())
        (1e6 * e2_s.square()).backward()
        g_np = th_sens.grad.detach().cpu().numpy()[:, 5 * k : 5 * k + 5]
        sens_k = g_np * g_np + 1e-12

        wb0, b1m = wire_spec[k]
        th_k_np = th2_t32.detach().cpu().numpy()[:, 5 * k : 5 * k + 5]
        wk, b0_d, b1_d = snap_batch_with_dither(
            th_k_np, sens_k, prev_2b, par_full[N:, 5 * k : 5 * k + 5],
            rows_2b, NBANKS, wb0, b1m,
        )
        words_2b[:, 5 * k : 5 * k + 5] = wk
        dither_cache[k] = (b0_d, b1_d)
        prev_2b = wk

        # Lock batches 0..k in th2_t32!
        with torch.no_grad():
            th2_t32[:, 5 * k : 5 * k + 5] = torch.tensor(wk.astype(np.float32) * (math.pi / 64.0), device=DEVICE)
            e2_snap = float(env.e2_32(env.decode_angles(th2_t32, edges_list).reshape(R, B, N), w32)) * 1e3

        # Compensate using FREE batches k+1..14 AND w32 via fast FP32 L-BFGS!
        free_mask = torch.zeros((1, 75), dtype=torch.float32, device=DEVICE)
        if k < 14:
            free_mask[0, 5 * (k + 1) :] = 1.0
        th_p = th2_t32.detach().clone().requires_grad_(True)
        w_p = w32.detach().clone().requires_grad_(True)
        params = [th_p, w_p] if k < 14 else [w_p]
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_per_batch, history_size=30, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            th_eff = th_p if k < 14 else th2_t32
            e2 = env.e2_32(env.decode_angles(th_eff, edges_list).reshape(R, B, N), w_p)
            loss = 1e3 * e2
            if kappa_D > 0.0:
                wl1 = torch.sqrt(w_p.square() + 1e-9).sum(dim=1)
                wsum = w_p.sum(dim=1)
                loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
            loss.backward()
            if k < 14 and th_p.grad is not None:
                th_p.grad = th_p.grad * free_mask
            return loss

        opt.step(closure)
        if k < 14:
            th2_t32 = th_p.detach()
        w32 = w_p.detach()
        with torch.no_grad():
            e2_after = float(env.e2_32(env.decode_angles(th2_t32, edges_list).reshape(R, B, N), w32)) * 1e3
        print(f"  [{tag}] lock k={k:2d}/14 ({'wire' if wb0 else 'free':4s}, b1={len(b1m)}) | snap={e2_snap:7.3f} -> comp={e2_after:7.3f} mHa ({time.time()-t0:5.1f}s)", flush=True)

    # 3. Compute h1_prime from locked 2-body words, fit W_off, and batch-by-batch lock 1-body rows (0..75)!
    w64 = w32.to(torch.float64)
    W64 = torch.tensor(W_off_cont, dtype=torch.float64, device=DEVICE)
    # Quick fit W_off first on locked 2-body words
    with torch.no_grad():
        th2_64 = torch.tensor(words_2b.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
        u_2b_lock = env.decode_angles(th2_64, edges_list).reshape(R, B, N)
        P_lock = (u_2b_lock[:, :, env.pair_rows] * u_2b_lock[:, :, env.pair_cols]) * env.pair_scale_64[None, None, :]
        X_lock = torch.einsum("rbm,rbc->rcm", P_lock, w64)
        wx_p = torch.einsum("rc,rcm->m", W64, X_lock) / env.pair_scale_64
        wxm = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wxm[env.pair_rows, env.pair_cols] = wx_p
        wxm[env.pair_cols, env.pair_rows] = wx_p
        h1_p = 0.5 * ((env.h1_base - wxm) + (env.h1_base - wxm).T)
        evals_1b, evecs_1b = torch.linalg.eigh(h1_p)
        target_1b = evecs_1b.T.cpu().numpy()  # (76, 76) exact eigenvectors
        ev_w_1b = np.abs(evals_1b.cpu().numpy())

    # Batch-by-batch compensated locking k=0..14 on 1-body rows (0..75), obeying the EXACT dither_cache[k]!
    # Note: banks 0..4 hold rows 0..75; rows 76..79 in bank 4 already set fb[4], while fb[0..3] are FREE for 1-body!
    # We re-optimize fb[0..3] (keeping fl[0..15] and fb[4..NBANKS-1] FIXED!) so 1-body banks 0..3 get optimal dither!
    th1_np = backward_givens_angles(target_1b, edges_list, par_full[:N])
    th1_t = torch.tensor(th1_np, dtype=torch.float64, device=DEVICE)
    t1b_t = torch.tensor(target_1b, dtype=torch.float64, device=DEVICE)
    evw_t = torch.tensor(ev_w_1b ** 2, dtype=torch.float64, device=DEVICE)
    rows_1b = np.arange(N, dtype=np.int64)
    words_1b = np.zeros((N, 75), dtype=np.int64)
    prev_1b = np.zeros((N, 5), dtype=np.int64)

    for k in range(15):
        wb0, b1m = wire_spec[k]
        b0_d, b1_d = dither_cache[k]
        # Sensitivity of 1-body weighted reconstruction error
        th_s = th1_t.detach().clone().requires_grad_(True)
        u1_s = env.decode_angles(th_s, edges_list)
        # Maximize (u1 . t1b)^2 weighted by eigenvalue^2!
        ov_loss = (evw_t * (1.0 - (u1_s * t1b_t).sum(dim=1).square())).sum()
        ov_loss.backward()
        g1 = th_s.grad.detach().cpu().numpy()[:, 5 * k : 5 * k + 5]
        sens_1k = g1 * g1 + 1e-12

        # Allow fb[0..3] (1-body-only banks!) to be re-picked optimally given fixed fl[0..15]
        if wb0 and b0_d is not None:
            th_k1 = th1_t.detach().cpu().numpy()[:, 5 * k : 5 * k + 5]
            prev_b0_1 = prev_1b & 1
            for s in range(5):
                fb, fl = b0_d[s]
                fb = fb.copy()
                # Re-pick fb[0..3] only (bank 4 also has 2-body rows 76..79 so keep fb[4] fixed!)
                for b_idx in range(4):
                    r_b = np.arange(16 * b_idx, 16 * (b_idx + 1))
                    # Evaluate cost for fb=0 vs fb=1
                    c_opt = [0.0, 0.0]
                    for val in (0, 1):
                        for ri in r_b:
                            pv = int(par_full[ri, 5 * k + s])
                            b0v = int(prev_b0_1[ri, s] ^ val ^ fl[ri & 15])
                            al = GRID_32[(pv, b0v)]
                            ang = al.astype(np.float64) * (np.pi / 64.0)
                            c_opt[val] += sens_1k[ri, s] * float(np.min(np.angle(np.exp(1j * (th_k1[ri, s] - ang))) ** 2))
                    fb[b_idx] = 1 if c_opt[1] < c_opt[0] else 0
                b0_d[s] = (fb, fl)

        wk1, _, _ = snap_batch_with_dither(
            th1_t.detach().cpu().numpy()[:, 5 * k : 5 * k + 5],
            sens_1k, prev_1b, par_full[:N, 5 * k : 5 * k + 5],
            rows_1b, NBANKS, wb0, b1m,
            fixed_b0_dither=b0_d, fixed_b1_dither=b1_d,
        )
        words_1b[:, 5 * k : 5 * k + 5] = wk1
        prev_1b = wk1
        with torch.no_grad():
            th1_t[:, 5 * k : 5 * k + 5] = torch.tensor(wk1.astype(np.float64) * (math.pi / 64.0), device=DEVICE)

        # Compensate 1-body rows using FREE batches k+1..14! (Super fast: 76 rows -> 0.15s!)
        if k < 14:
            fm1 = torch.zeros((1, 75), dtype=torch.float64, device=DEVICE)
            fm1[0, 5 * (k + 1) :] = 1.0
            th1_p = th1_t.detach().clone().requires_grad_(True)
            opt1 = torch.optim.LBFGS([th1_p], lr=1.0, max_iter=120, history_size=25, line_search_fn="strong_wolfe")

            def c1():
                opt1.zero_grad()
                u1 = env.decode_angles(th1_p, edges_list)
                l1 = 1e4 * (evw_t * (1.0 - (u1 * t1b_t).sum(dim=1).square())).sum()
                l1.backward()
                if th1_p.grad is not None:
                    th1_p.grad = th1_p.grad * fm1
                return l1

            opt1.step(c1)
            th1_t = th1_p.detach()

    words_all = np.concatenate([words_1b, words_2b], axis=0)
    rks = mixed_ranks(words_all)
    m_pre = env.eval_exact(words_all, edges_list, w64, W64)
    print(f"  [{tag}] Locked ALL 15 batches! ranks={rks} (sum={sum(rks)}) | pre-refit={m_pre}", flush=True)

    # 4. Exact FP64 weight refit + fixed Jacobi gauge (2 alternating rounds!)
    for rr in range(2):
        w64, W64 = refit_wW_exact_64(env, words_all, edges_list, w64, W64, max_iter=250, e_tgt_mha=19.93)
        w64, W64 = jacobi_gauge_64(w64, W64, n_sweeps=12)
    w64, W64 = refit_wW_exact_64(env, words_all, edges_list, w64, W64, max_iter=300, e_tgt_mha=19.97)
    m_fin = env.eval_exact(words_all, edges_list, w64, W64)
    print(f"  *** [{tag}] FINAL QUANTIZED ({time.time()-t0:.1f}s): ranks={rks} (sum={sum(rks)}) | {m_fin} ***", flush=True)

    with torch.no_grad():
        th_all_64 = torch.tensor(words_all.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
        u_dec = env.decode_angles(th_all_64, edges_list).cpu().numpy()

    np.savez(
        out_npz,
        U=u_dec[N:].reshape(R, B, N),
        W=w64.cpu().numpy(),
        H2_I=(W64 + w64.sum(dim=1)).cpu().numpy(),
        H1_I=env.H1_I_fixed,
        Hsym_lower=env.Hsym_lower_fixed,
        tree_edges=edges_np,
        angle_words=words_all,
    )
    return {"ranks": rks, "sum_ranks": int(sum(rks)), "pre_refit": m_pre, "final": m_fin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--femoco", default="/content/femoco_exact.npz")
    ap.add_argument("--v91", default="/content/v91_diag.npz")
    ap.add_argument("--cont-npz", required=True)
    ap.add_argument("--out-dir", default="/content/quant_ckpts")
    ap.add_argument("--mode", choices=["v91_wire", "sel10_both"], default="v91_wire")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = ExactEnv(args.femoco)
    edges_np = np.load(args.v91, allow_pickle=False)["tree_edges"].astype(np.int64)
    d = np.load(args.cont_npz, allow_pickle=False)
    U_c = d["U"].astype(np.float64)
    w_c = d["W"].astype(np.float64)
    W_off_c = d["H2_I"].astype(np.float64) - w_c.sum(axis=1)

    res = {}
    if args.mode == "v91_wire":
        # 1. 14/15 wired (k=1..14 all wired to 24/23, k=0 unwired 30) -> saves ~128 T/pass!
        spec_14 = {k: (True, [14, 21] if k in (8, 13, 14) else [31]) for k in range(1, 15)}
        spec_14[0] = (False, [])
        res["V91_14wired"] = quantize_factorization(env, U_c, w_c, W_off_c, edges_np, spec_14, "V91_14wired", out_dir / "V91_14wired.npz")

        # 2. ALL 15/15 wired to 24/23 -> saves ~165 T/pass!
        spec_15 = dict(spec_14)
        spec_15[0] = (True, [31])
        res["V91_15wired"] = quantize_factorization(env, U_c, w_c, W_off_c, edges_np, spec_15, "V91_15wired", out_dir / "V91_15wired.npz")

        # 3. ALL 15/15 wired to 23 outputs (5 bit0 + 2 bit1 parities) -> saves ~215 T/pass!
        spec_23 = {k: (True, [14, 21]) for k in range(15)}
        res["V91_15x23"] = quantize_factorization(env, U_c, w_c, W_off_c, edges_np, spec_23, "V91_15x23", out_dir / "V91_15x23.npz")

        # 4. Aggressive 21-22 outputs (3-4 bit1 parities on deeper batches) -> saves ~300+ T/pass!
        spec_21 = {k: (True, [1, 2, 4, 24] if k >= 10 else ([14, 21, 3] if k >= 4 else [14, 21])) for k in range(15)}
        res["V91_aggr21"] = quantize_factorization(env, U_c, w_c, W_off_c, edges_np, spec_21, "V91_aggr21", out_dir / "V91_aggr21.npz")
    else:
        # sel=10: test (A) full 7-bit unwired (ZERO bit-0 wiring!), (B) V91-style 10 wired, (C) 14 wired, (D) all 15x23!
        stem = Path(args.cont_npz).stem
        spec_free = {k: (False, []) for k in range(15)}
        res[f"{stem}_free30"] = quantize_factorization(env, U_c, w_c, W_off_c, edges_np, spec_free, f"{stem}_free30", out_dir / f"{stem}_free30.npz")

        spec_10w = {k: (False, []) if k in (0, 1, 5, 7, 11) else (True, [14, 21] if k in (8, 13, 14) else [31]) for k in range(15)}
        res[f"{stem}_10wired"] = quantize_factorization(env, U_c, w_c, W_off_c, edges_np, spec_10w, f"{stem}_10wired", out_dir / f"{stem}_10wired.npz")

        spec_14w = {k: (False, []) if k == 0 else (True, [14, 21] if k in (8, 13, 14) else [31]) for k in range(15)}
        res[f"{stem}_14wired"] = quantize_factorization(env, U_c, w_c, W_off_c, edges_np, spec_14w, f"{stem}_14wired", out_dir / f"{stem}_14wired.npz")

        spec_15x23 = {k: (True, [14, 21]) for k in range(15)}
        res[f"{stem}_15x23"] = quantize_factorization(env, U_c, w_c, W_off_c, edges_np, spec_15x23, f"{stem}_15x23", out_dir / f"{stem}_15x23.npz")

    (out_dir / "quant_summary.json").write_text(json.dumps(res, indent=2))
    print("\n================ QUANTIZATION SUITE COMPLETE ================", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

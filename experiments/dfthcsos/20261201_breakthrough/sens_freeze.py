#!/usr/bin/env python3
"""Sensitivity-Ranked Progressive Freezing + Prefix-XOR Decoupled Wiring (supports BOTH brot=7 AND brot=6!).

Two key breakthroughs combined:
  1. Prefix-XOR Decoupling Theorem:
     Fixing bank+low dithers d0[k] = fb0[k]^fl0[k] and d1[k,m] = fb1[k,m]^fl1[k,m] plus root
     parities (R[a,s], P1_root[a,m]) completely DECOUPLES all 15 batches k=0..14 into independent
     local 5-tuple lattices S(a,k) = {w in [lo,hi]^5 : (w&1)==b0_req, xor_{s in m} b1(w_s)==P1_req}!
  2. Sensitivity-Ranked Progressive Freezing (as used by marculera/v21 to hold 7-bit tax to ~+4 mHa!):
     Instead of freezing batch k=0 all at once (which freezes all root subtree norms) or pulling all
     85,725 angles simultaneously, we rank FREE (row a, batch k) 5-tuples by their exact rounding
     impact |g_k . (q_k - z_k)| and freeze ONLY [6%, 14%, 25%, 38%, 52%, 67%, 80%, 91%, 100%] per
     stage — letting all remaining FREE angles + w stay 100% unconstrained under FP32 L-BFGS!
  3. Zero-clipping backward_givens_z using half-circles [-Q/2 - 0.5, +Q/2 - 0.5) and [Q/2 - 0.5, 3Q/2 - 0.5)
     works seamlessly for BOTH brot=7 (Q=64) AND brot=6 (Q=32)!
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
M = N * (N + 1) // 2
LOW_QUAD_MASKS = (3, 5, 6, 9, 10)
Z32_BITS = torch.tensor([[(z >> s) & 1 for s in range(5)] for z in range(32)], dtype=torch.long, device=DEVICE)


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
    def eval_exact(self, words_np: np.ndarray, edges_list: list[tuple[int, int]], w64: torch.Tensor, W64: torch.Tensor, brot: int = 7) -> dict:
        R, B, C = w64.shape
        scale_rad = math.pi / (1 << (brot - 1))
        th = torch.tensor(words_np.astype(np.float64) * scale_rad, dtype=torch.float64, device=DEVICE)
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
            "brot": brot,
            "e1_mha": 1e3 * e1,
            "e2_mha": 1e3 * e2,
            "Lambda": Lambda,
            "E_gap": e_gap,
            "lambda_eff": lam_eff,
            "pass": bool(1e3 * e1 <= 20.0 and 1e3 * e2 <= 20.0 and e_gap > 3.914898 and Lambda > 49.0 and math.isfinite(lam_eff)),
        }


def make_parity_full(nvec: int) -> np.ndarray:
    low = np.arange(nvec, dtype=np.int64) & 15
    pat5 = np.stack([((low & m) == m).astype(np.int64) for m in LOW_QUAD_MASKS], axis=1)
    return np.tile(pat5, (1, 15))


def backward_givens_z(u_np: np.ndarray, edges_list: list[tuple[int, int]], par_np: np.ndarray, brot: int = 7) -> np.ndarray:
    """ZERO-CLIPPING exact continuous signed z in [-Q/2 - 0.5, Q/2 - 0.5) (par=0) or [Q/2 - 0.5, 3Q/2 - 0.5) (par=1)!"""
    Q = 1 << (brot - 1)   # 64 for brot=7, 32 for brot=6
    Mw = 2 * Q            # 128 for brot=7, 64 for brot=6
    half_q = Q // 2       # 32 for brot=7, 16 for brot=6
    v = u_np.copy().astype(np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    z = np.zeros((v.shape[0], N - 1), dtype=np.float64)
    for j in reversed(range(N - 1)):
        p, c = edges_list[j]
        pa, ca = v[:, p], v[:, c]
        r = np.hypot(pa, ca)
        th = np.mod(np.arctan2(ca, pa), 2.0 * np.pi)
        zj = th * (Q / np.pi)  # in [0, 2Q)
        want_odd = par_np[:, j].astype(bool)
        # Left half-circle centered on [half_q .. 3*half_q - 1] is [half_q - 0.5, 3*half_q - 0.5)
        in_left = (zj >= half_q - 0.5) & (zj < 3 * half_q - 0.5)
        flip = in_left ^ want_odd
        zj = np.where(flip, np.mod(zj + Q, Mw), zj)
        r = np.where(flip, -r, r)
        # Wrap par=0 values >= Q - 0.5 down by Mw so they lie in [-half_q - 0.5, half_q - 0.5)
        zj = np.where((~want_odd) & (zj >= half_q - 0.5), zj - Mw, zj)
        z[:, j] = zj
        v[:, p] = r
        v[:, c] = 0.0
    return z


def fit_bank_low_dither(target_bits: np.ndarray, weights: np.ndarray, rows_idx: np.ndarray, n_banks: int, n_restarts: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    banks = rows_idx >> 4
    lows = rows_idx & 15
    S = np.zeros((n_banks, 16), dtype=np.float64)
    S[banks, lows] = weights * np.where(target_bits == 1, 1.0, -1.0)
    best_sc = -1e30
    best_fb = best_fl = None
    for r in range(n_restarts):
        fl = np.ones(16) if r == 0 else rng.choice([-1.0, 1.0], size=16)
        for _ in range(25):
            fb = np.where((S @ fl) >= 0.0, 1.0, -1.0)
            fl_n = np.where((fb @ S) >= 0.0, 1.0, -1.0)
            if np.array_equal(fl_n, fl): break
            fl = fl_n
        sc = float(fb @ S @ fl)
        if sc > best_sc:
            best_sc = sc
            best_fb = (fb > 0).astype(np.int64)
            best_fl = (fl > 0).astype(np.int64)
    return best_fb, best_fl


def mixed_ranks(words_np: np.ndarray, brot: int = 7) -> list[int]:
    nvec = words_np.shape[0]
    addr = np.arange(nvec, dtype=np.int64)
    ranks = []
    prev = np.zeros((nvec, 5), dtype=np.int64)
    for k in range(15):
        cur = words_np[:, 5 * k : 5 * k + 5]
        delta = cur ^ prev
        bits = ((delta[:, :, None] >> np.arange(brot)) & 1).astype(np.uint8)
        mb = bits ^ bits[addr & ~15] ^ bits[addr & 15] ^ bits[0]
        cols = mb.reshape(nvec, 5 * brot)
        piv = {}
        for c in range(5 * brot):
            v = int.from_bytes(np.packbits(cols[:, c]).tobytes(), "big")
            while v and v.bit_length() in piv:
                v ^= piv[v.bit_length()]
            if v:
                piv[v.bit_length()] = v
        ranks.append(len(piv))
        prev = cur
    return ranks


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
            if not imp: break
        w[r] = Mmat[:B]
    return w, W_off


def refit_wW_exact_64(env: ExactEnv, words_np: np.ndarray, edges_list, w_init: torch.Tensor, W_init: torch.Tensor, brot: int = 7, max_iter: int = 250, e_tgt_mha: float = 19.93):
    R, B, C = w_init.shape
    scale_rad = math.pi / (1 << (brot - 1))
    with torch.no_grad():
        th = torch.tensor(words_np.astype(np.float64) * scale_rad, dtype=torch.float64, device=DEVICE)
        u_all = env.decode_angles(th, edges_list)
        u_1b = u_all[:N].detach()
        u_2b = u_all[N:].reshape(R, B, N).detach()
        P_all = ((u_2b[:, :, env.pair_rows] * u_2b[:, :, env.pair_cols]) * env.pair_scale_64[None, None, :]).detach()
        X0 = torch.einsum("rbm,rbc->rcm", P_all, w_init)
        wx0 = torch.einsum("rc,rcm->m", W_init, X0) / env.pair_scale_64
        wxm0 = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wxm0[env.pair_rows, env.pair_cols] = wx0; wxm0[env.pair_cols, env.pair_rows] = wx0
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
        wx_mat[env.pair_rows, env.pair_cols] = wx_pair; wx_mat[env.pair_cols, env.pair_rows] = wx_pair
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
            + 120.0 * torch.relu(e2_mha - e_tgt_mha).square()
            + 120.0 * torch.relu(e1_mha - e_tgt_mha).square()
            + 5e5 * torch.relu(3.9151 - e_gap).square()
        )
        loss.backward()
        return loss
    opt.step(closure)
    return w_p.detach(), W_p.detach()


class DecoupledWiredLattice:
    """Prefix-XOR decoupled per-(row, batch) 5-tuple snapper supporting BOTH brot=7 and brot=6!"""

    def __init__(self, rows_idx: np.ndarray, par_rows: np.ndarray, n_banks: int, brot: int, wire_mode: str):
        """
        wire_mode:
          - 'free':   all 15 batches unwired (rank 30 for brot=7, 25 for brot=6)
          - '14w':    k=0 free (b0_root & P1_root fixed to exact continuous nearest!), k=1..14 wired (b0 + b1[31]) -> rank [30, 24*14]
          - '15w':    k=0..14 ALL wired (b0 + b1[31]) -> rank [24*15]
          - '15x23':  k=0..14 ALL wired (b0 + b1[14, 21]) -> rank [23*15]
        """
        self.nr = len(rows_idx)
        self.rows_idx = rows_idx
        self.n_banks = n_banks
        self.brot = brot
        self.Q = 1 << (brot - 1)      # 64 (b=7) or 32 (b=6)
        self.Mw = 2 * self.Q          # 128 or 64
        self.half_q = self.Q // 2     # 32 or 16
        self.wire_mode = wire_mode
        self.banks_np = rows_idx >> 4
        self.lows_np = rows_idx & 15
        self.lo = torch.tensor(np.where(par_rows == 1, float(self.half_q), float(-self.half_q)), dtype=torch.float32, device=DEVICE)
        self.hi = self.lo + float(self.Q - 1)

        if wire_mode == "free":
            self.masks = []
            self.wired_k = set()
        elif wire_mode == "14w":
            self.masks = [31]
            self.wired_k = set(range(1, 15))
        elif wire_mode == "15w":
            self.masks = [31]
            self.wired_k = set(range(0, 15))
        elif wire_mode == "15x23":
            self.masks = [14, 21]
            self.wired_k = set(range(0, 15))
        else:
            raise ValueError(wire_mode)

        self.z32_par = torch.tensor([[bin(z & m).count("1") & 1 for m in self.masks] for z in range(32)], dtype=torch.long, device=DEVICE) if self.masks else None
        # Fixed decoupled requirements per (row, batch k):
        # b0_req: (nr, 15, 5) long (only used when wire_mode != 'free')
        # p1_req: (nr, 15, n_masks) long (only used when masks non-empty)
        self.b0_req = None
        self.p1_req = None
        self.dithers_b0 = {}  # k -> (fb0(nb,5), fl0(16,5))
        self.dithers_b1 = {}  # k -> (fb1(nb,nm), fl1(16,nm))

    def fit_prefix_xor(self, z_np: np.ndarray, sens_np: np.ndarray):
        """Fit optimal bank+low dithers sequentially k=0..14 and compute EXACT decoupled (b0_req, p1_req)!"""
        if self.wire_mode == "free":
            return
        lo_np = self.lo.cpu().numpy()
        b0_req = np.zeros((self.nr, 15, 5), dtype=np.int64)
        p1_req = np.zeros((self.nr, 15, len(self.masks)), dtype=np.int64)
        prev_b0 = np.zeros((self.nr, 5), dtype=np.int64)
        prev_p1 = np.zeros((self.nr, len(self.masks)), dtype=np.int64)

        for k in range(15):
            zk = z_np[:, 5 * k : 5 * k + 5]
            lok = lo_np[:, 5 * k : 5 * k + 5]
            sk = sens_np[:, 5 * k : 5 * k + 5]
            if k not in self.wired_k:
                # k=0 in '14w': keep EXACT nearest integer's b0 and P1 so k=0 pays ZERO wiring penalty!
                wk = np.clip(np.rint(zk), lok, lok + (self.Q - 1)).astype(np.int64)
                b0_k = wk & 1
                b1_k = (wk >> 1) & 1
                b0_req[:, k] = b0_k
                for mi, m in enumerate(self.masks):
                    lanes = [s for s in range(5) if (m >> s) & 1]
                    p1_req[:, k, mi] = np.bitwise_xor.reduce(b1_k[:, lanes], axis=1)
                prev_b0 = b0_k
                prev_p1 = p1_req[:, k].copy()
                continue

            # Fit bank+low dither for b0 transition on batch k!
            fb0 = np.zeros((self.n_banks, 5), dtype=np.int64)
            fl0 = np.zeros((16, 5), dtype=np.int64)
            for s in range(5):
                we = np.clip(2.0 * np.rint(zk[:, s] * 0.5), lok[:, s], lok[:, s] + (self.Q - 2))
                wo = np.clip(2.0 * np.rint((zk[:, s] - 1.0) * 0.5) + 1.0, lok[:, s] + 1.0, lok[:, s] + (self.Q - 1))
                e0, e1 = (zk[:, s] - we) ** 2, (zk[:, s] - wo) ** 2
                pref = (e1 < e0).astype(np.int64)
                wt = sk[:, s] * np.abs(e1 - e0) + 1e-12
                fb, fl = fit_bank_low_dither(pref ^ prev_b0[:, s], wt, self.rows_idx, self.n_banks, seed=100 * k + s)
                fb0[:, s], fl0[:, s] = fb, fl
            self.dithers_b0[k] = (fb0, fl0)
            b0_k = prev_b0 ^ fb0[self.banks_np] ^ fl0[self.lows_np]
            b0_req[:, k] = b0_k

            # Fit bank+low dither for b1 parity masks on batch k!
            fb1 = np.zeros((self.n_banks, len(self.masks)), dtype=np.int64)
            fl1 = np.zeros((16, len(self.masks)), dtype=np.int64)
            r0 = b0_k.astype(np.float64); r1 = r0 + 2.0
            w0 = np.clip(4.0 * np.rint((zk - r0) * 0.25) + r0, lok + r0, lok + (self.Q - 4) + r0)
            w1 = np.clip(4.0 * np.rint((zk - r1) * 0.25) + r1, lok + r1, lok + (self.Q - 4) + r1)
            c0, c1 = sk * (zk - w0) ** 2, sk * (zk - w1) ** 2
            pref_b1 = (c1 < c0).astype(np.int64)
            fc_b1 = np.abs(c1 - c0) + 1e-12
            for mi, m in enumerate(self.masks):
                lanes = [s for s in range(5) if (m >> s) & 1]
                pp = np.bitwise_xor.reduce(pref_b1[:, lanes], axis=1) ^ prev_p1[:, mi]
                wt = np.min(fc_b1[:, lanes], axis=1)
                fb, fl = fit_bank_low_dither(pp, wt, self.rows_idx, self.n_banks, seed=5000 + 100 * k + mi)
                fb1[:, mi], fl1[:, mi] = fb, fl
                p1_req[:, k, mi] = prev_p1[:, mi] ^ fb[self.banks_np] ^ fl[self.lows_np]
            self.dithers_b1[k] = (fb1, fl1)
            prev_b0 = b0_k
            prev_p1 = p1_req[:, k].copy()

        self.b0_req = torch.tensor(b0_req, dtype=torch.long, device=DEVICE)
        self.p1_req = torch.tensor(p1_req, dtype=torch.long, device=DEVICE)

    def set_from_2b_dithers_for_1b(self, lat2: "DecoupledWiredLattice", z1_np: np.ndarray, evw_sq: np.ndarray):
        """Copy locked fl[0..15] and fb[4..] from 2-body lattice, optimize fb[0..3] freely for 1-body banks 0..3!"""
        if self.wire_mode == "free":
            return
        lo_np = self.lo.cpu().numpy()
        b0_req = np.zeros((self.nr, 15, 5), dtype=np.int64)
        p1_req = np.zeros((self.nr, 15, len(self.masks)), dtype=np.int64)
        prev_b0 = np.zeros((self.nr, 5), dtype=np.int64)
        prev_p1 = np.zeros((self.nr, len(self.masks)), dtype=np.int64)

        for k in range(15):
            zk = z1_np[:, 5 * k : 5 * k + 5]
            lok = lo_np[:, 5 * k : 5 * k + 5]
            if k not in self.wired_k:
                wk = np.clip(np.rint(zk), lok, lok + (self.Q - 1)).astype(np.int64)
                b0_k = wk & 1
                b1_k = (wk >> 1) & 1
                b0_req[:, k] = b0_k
                for mi, m in enumerate(self.masks):
                    lanes = [s for s in range(5) if (m >> s) & 1]
                    p1_req[:, k, mi] = np.bitwise_xor.reduce(b1_k[:, lanes], axis=1)
                prev_b0 = b0_k; prev_p1 = p1_req[:, k].copy()
                continue
            fb0, fl0 = lat2.dithers_b0[k][0].copy(), lat2.dithers_b0[k][1].copy()
            fb1, fl1 = lat2.dithers_b1[k][0].copy(), lat2.dithers_b1[k][1].copy()
            for s in range(5):
                for bi in range(4):
                    rb = np.arange(16 * bi, 16 * (bi + 1))
                    cv = [0.0, 0.0]
                    for vb in (0, 1):
                        b0v = prev_b0[rb, s] ^ vb ^ fl0[rb & 15, s]
                        r0 = b0v.astype(np.float64)
                        ws = np.clip(2.0 * np.rint((zk[rb, s] - r0) * 0.5) + r0, lok[rb, s] + r0, lok[rb, s] + (self.Q - 2) + r0)
                        cv[vb] = float(np.sum(evw_sq[rb] * (zk[rb, s] - ws) ** 2))
                    fb0[bi, s] = 1 if cv[1] < cv[0] else 0
            b0_k = prev_b0 ^ fb0[self.banks_np] ^ fl0[self.lows_np]
            b0_req[:, k] = b0_k
            r0 = b0_k.astype(np.float64); r1 = r0 + 2.0
            w0 = np.clip(4.0 * np.rint((zk - r0) * 0.25) + r0, lok + r0, lok + (self.Q - 4) + r0)
            w1 = np.clip(4.0 * np.rint((zk - r1) * 0.25) + r1, lok + r1, lok + (self.Q - 4) + r1)
            pref1 = (((zk - w1) ** 2) < ((zk - w0) ** 2)).astype(np.int64)
            for mi, m in enumerate(self.masks):
                lanes = [s for s in range(5) if (m >> s) & 1]
                pp = np.bitwise_xor.reduce(pref1[:, lanes], axis=1) ^ prev_p1[:, mi]
                for bi in range(4):
                    rb = np.arange(16 * bi, 16 * (bi + 1))
                    m0 = int(np.sum((0 ^ fl1[rb & 15, mi]) != pp[rb]))
                    m1 = int(np.sum((1 ^ fl1[rb & 15, mi]) != pp[rb]))
                    fb1[bi, mi] = 1 if m1 < m0 else 0
                p1_req[:, k, mi] = prev_p1[:, mi] ^ fb1[self.banks_np, mi] ^ fl1[self.lows_np, mi]
            prev_b0 = b0_k; prev_p1 = p1_req[:, k].copy()

        self.b0_req = torch.tensor(b0_req, dtype=torch.long, device=DEVICE)
        self.p1_req = torch.tensor(p1_req, dtype=torch.long, device=DEVICE)

    @torch.no_grad()
    def snap_independent_all(self, z: torch.Tensor, sens: torch.Tensor | None = None) -> torch.Tensor:
        """Snap ALL (nr, 15, 5) 5-tuples INDEPENDENTLY onto their exact decoupled wired lattice!"""
        if self.wire_mode == "free":
            return torch.round(z).clamp(self.lo, self.hi)
        z3 = z.reshape(self.nr, 15, 5)
        lo3 = self.lo.reshape(self.nr, 15, 5)
        r0 = self.b0_req.to(torch.float32)
        r1 = r0 + 2.0
        w0 = (4.0 * torch.round((z3 - r0) * 0.25) + r0).clamp(lo3 + r0, lo3 + float(self.Q - 4) + r0)
        w1 = (4.0 * torch.round((z3 - r1) * 0.25) + r1).clamp(lo3 + r1, lo3 + float(self.Q - 4) + r1)
        if sens is not None:
            s3 = sens.reshape(self.nr, 15, 5)
            c0, c1 = s3 * (z3 - w0).square(), s3 * (z3 - w1).square()
        else:
            c0, c1 = (z3 - w0).square(), (z3 - w1).square()
        # (nr, 15, 32) exact parity match!
        valid = (self.p1_req.unsqueeze(2) == self.z32_par.unsqueeze(0).unsqueeze(0)).all(dim=3)
        b_f = Z32_BITS.to(torch.float32)  # (32, 5)
        costs = torch.einsum("rks,zs->rkz", c0, 1.0 - b_f) + torch.einsum("rks,zs->rkz", c1, b_f)
        costs = costs.masked_fill(~valid, 1e30)
        best_z = torch.argmin(costs, dim=2)  # (nr, 15)
        pick1 = Z32_BITS[best_z].to(torch.bool)  # (nr, 15, 5)
        return torch.where(pick1, w1, w0).reshape(self.nr, 75)


def sens_freeze_quantize(
    env: ExactEnv,
    U_cont: np.ndarray,
    w_cont: np.ndarray,
    W_off_cont: np.ndarray,
    edges_np: np.ndarray,
    brot: int,
    wire_mode: str,
    tag: str,
    out_npz: Path,
    kappa_D: float = 5e-6,
    fracs: tuple[float, ...] = (0.06, 0.14, 0.24, 0.36, 0.50, 0.64, 0.78, 0.90, 1.00),
    lbfgs_per_stage: int = 240,
):
    t0 = time.time()
    R, B, C = w_cont.shape
    NVEC = N + R * B
    NBANKS = (NVEC + 15) // 16
    Q = 1 << (brot - 1)
    Mw = 2 * Q
    scale_rad = math.pi / Q
    edges_list = [(int(p), int(c)) for p, c in edges_np]
    par_full = make_parity_full(NVEC)
    rows_2b = np.arange(N, NVEC, dtype=np.int64)
    rows_1b = np.arange(N, dtype=np.int64)

    print(f"\n================ SENS-FREEZE {tag} shape=({R},{B},{C}) brot={brot} mode={wire_mode} ================", flush=True)
    z2_0 = backward_givens_z(U_cont.reshape(R * B, N), edges_list, par_full[N:], brot=brot)
    lat2 = DecoupledWiredLattice(rows_2b, par_full[N:], NBANKS, brot, wire_mode)
    lo_rad, hi_rad = (lat2.lo - 0.49) * scale_rad, (lat2.hi + 0.49) * scale_rad

    th2 = torch.tensor(z2_0 * scale_rad, dtype=torch.float32, device=DEVICE).detach().clone()
    w32 = torch.tensor(w_cont, dtype=torch.float32, device=DEVICE).detach().clone()

    # Verify ZERO-CLIPPING exact round-trip!
    th_s = th2.clone().requires_grad_(True)
    e2_0 = env.e2_32(env.decode_angles(th_s, edges_list).reshape(R, B, N), w32)
    (1e6 * e2_0.square()).backward()
    g0_z = th_s.grad.detach().cpu().numpy() * scale_rad
    sens0 = g0_z * g0_z + 1e-12
    print(f"  [{tag}] EXACT round-trip start e2={1e3*float(e2_0.detach()):.4f} mHa", flush=True)

    # Fit Prefix-XOR decoupled dithers once on exact continuous start!
    lat2.fit_prefix_xor(z2_0, sens0)

    # Progressive sensitivity-ranked freezing of (row, batch) 5-tuples (or individual angles when mode=='free'!)
    # When wire_mode=='free', freezing individual angles gives EVEN finer control!
    if wire_mode == "free":
        frozen = torch.zeros((R * B, 75), dtype=torch.bool, device=DEVICE)
        total_units = R * B * 75
    else:
        frozen = torch.zeros((R * B, 15), dtype=torch.bool, device=DEVICE)
        total_units = R * B * 15

    for si, frac in enumerate(fracs):
        # Compute exact gradient wrt currently free angles
        th_g = th2.detach().clone().requires_grad_(True)
        e2_g = env.e2_32(env.decode_angles(th_g, edges_list).reshape(R, B, N), w32)
        (1e3 * e2_g).backward()
        g_lsb = th_g.grad.detach() * scale_rad  # mHa / LSB
        sens_t = g_lsb.square() + 1e-12

        with torch.no_grad():
            z_cur = th2 / scale_rad
            q_all = lat2.snap_independent_all(z_cur, sens_t)  # (R*B, 75) exact integers!
            # Exact first-order impact of snapping each free unit: |g| * |q - z|
            impact_elem = g_lsb.abs() * (q_all - z_cur).abs()
            if wire_mode == "free":
                imp = impact_elem.masked_fill(frozen, -1.0).reshape(-1)
            else:
                imp = impact_elem.reshape(R * B, 15, 5).sum(dim=2).masked_fill(frozen, -1.0).reshape(-1)

            n_target = int(round(frac * total_units))
            n_now = int(frozen.sum().item())
            n_add = max(0, n_target - n_now)
            if n_add > 0:
                _, top_idx = torch.topk(imp, n_add)
                frozen.reshape(-1)[top_idx] = True

            f_mask75 = frozen if wire_mode == "free" else frozen.unsqueeze(2).expand(-1, -1, 5).reshape(R * B, 75)
            # Lock newly frozen units to exact integers!
            th_locked = torch.where(f_mask75, q_all * scale_rad, th2)
            # Keep already-frozen units strictly at their previously locked integers!
            if si > 0:
                th_locked = torch.where(prev_f_mask75, th2, th_locked)
            th2 = th_locked
            prev_f_mask75 = f_mask75.clone()
            e2_snap = float(env.e2_32(env.decode_angles(th2, edges_list).reshape(R, B, N), w32)) * 1e3

        # Unconstrained FP32 L-BFGS on ALL remaining FREE angles + w32!
        free_f = (~f_mask75).to(torch.float32)
        th_p = th2.detach().clone().requires_grad_(True)
        w_p = w32.detach().clone().requires_grad_(True)
        params = [th_p, w_p] if frac < 1.0 else [w_p]
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_per_stage, history_size=35, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            if frac < 1.0:
                thc = torch.where(f_mask75, th2, torch.clamp(th_p, lo_rad, hi_rad))
                bound_pen = 2000.0 * ((th_p - thc) * free_f).square().sum()
            else:
                thc = th2
                bound_pen = 0.0
            e2 = env.e2_32(env.decode_angles(thc, edges_list).reshape(R, B, N), w_p)
            loss = 1e3 * e2 + bound_pen
            if kappa_D > 0.0:
                wl1 = torch.sqrt(w_p.square() + 1e-9).sum(dim=1)
                wsum = w_p.sum(dim=1)
                loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
            loss.backward()
            if frac < 1.0 and th_p.grad is not None:
                th_p.grad = th_p.grad * free_f
            return loss

        opt.step(closure)
        with torch.no_grad():
            if frac < 1.0:
                th2 = torch.where(f_mask75, th2, torch.clamp(th_p.detach(), lo_rad, hi_rad))
            w32 = w_p.detach()
            e2_aft = float(env.e2_32(env.decode_angles(th2, edges_list).reshape(R, B, N), w32)) * 1e3
        print(f"    [{tag}] stage {si+1}/{len(fracs)} frozen={100*frac:5.1f}% ({time.time()-t0:5.1f}s) | snap={e2_snap:7.3f} -> comp={e2_aft:7.3f} mHa", flush=True)

    words_2b = (torch.round(th2 / scale_rad).to(torch.long) & (Mw - 1)).cpu().numpy()

    # Exact Discrete +/-4 (or +/-1 free) Coordinate Polish!
    z_int = torch.round(th2 / scale_rad)
    step_sz = 1.0 if wire_mode == "free" else 4.0
    cur_e2 = e2_aft
    for _ in range(15):
        zg = z_int.detach().clone().requires_grad_(True)
        e2g = env.e2_32(env.decode_angles(zg * scale_rad, edges_list).reshape(R, B, N), w32)
        (1e3 * e2g).backward()
        g = zg.grad.detach()
        dd = -torch.sign(g) * step_sz
        cz = z_int + dd
        ok = (cz >= lat2.lo) & (cz <= lat2.hi)
        flat_sc = (-g * dd).masked_fill(~ok, -1.0).reshape(-1)
        imp_ok = False
        for k_try in (300, 100, 30, 10, 3, 1):
            vals, idxs = torch.topk(flat_sc, k_try)
            vk = vals > 1e-6
            if not vk.any(): continue
            idxs = idxs[vk]
            zt = z_int.clone()
            zt.reshape(-1)[idxs] = cz.reshape(-1)[idxs]
            with torch.no_grad():
                et = float(env.e2_32(env.decode_angles(zt * scale_rad, edges_list).reshape(R, B, N), w32)) * 1e3
            if et < cur_e2 - 1e-4:
                z_int = zt; cur_e2 = et; imp_ok = True; break
        if not imp_ok: break
    words_2b = (z_int.to(torch.long) & (Mw - 1)).cpu().numpy()
    print(f"  [{tag}] post discrete polish e2={cur_e2:.3f} mHa ({time.time()-t0:.1f}s)", flush=True)

    # 1-body sensitivity-ranked progressive freezing (rows 0..75, ~3 seconds!)
    w64 = w32.to(torch.float64)
    W64 = torch.tensor(W_off_cont, dtype=torch.float64, device=DEVICE)
    with torch.no_grad():
        u_2b_lock = env.decode_angles(torch.tensor(words_2b.astype(np.float64) * scale_rad, device=DEVICE), edges_list).reshape(R, B, N)
        P_lock = (u_2b_lock[:, :, env.pair_rows] * u_2b_lock[:, :, env.pair_cols]) * env.pair_scale_64[None, None, :]
        X_lock = torch.einsum("rbm,rbc->rcm", P_lock, w64)
        wx_p = torch.einsum("rc,rcm->m", W64, X_lock) / env.pair_scale_64
        wxm = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wxm[env.pair_rows, env.pair_cols] = wx_p; wxm[env.pair_cols, env.pair_rows] = wx_p
        h1_p = 0.5 * ((env.h1_base - wxm) + (env.h1_base - wxm).T)
        evals_1b, evecs_1b = torch.linalg.eigh(h1_p)
        target_1b = evecs_1b.T.cpu().numpy()
        ev_w_1b = evals_1b.cpu().numpy()

    z1_0 = backward_givens_z(target_1b, edges_list, par_full[:N], brot=brot)
    lat1 = DecoupledWiredLattice(rows_1b, par_full[:N], NBANKS, brot, wire_mode)
    lat1.set_from_2b_dithers_for_1b(lat2, z1_0, ev_w_1b ** 2)
    lo1_rad, hi1_rad = (lat1.lo - 0.49) * scale_rad, (lat1.hi + 0.49) * scale_rad
    evw_t = torch.tensor(ev_w_1b, dtype=torch.float32, device=DEVICE)
    h1_p32 = h1_p.to(torch.float32)

    th1 = torch.tensor(z1_0 * scale_rad, dtype=torch.float32, device=DEVICE).detach().clone()
    if wire_mode == "free":
        fr1 = torch.zeros((N, 75), dtype=torch.bool, device=DEVICE); tot1 = N * 75
    else:
        fr1 = torch.zeros((N, 15), dtype=torch.bool, device=DEVICE); tot1 = N * 15
    for si1, f1 in enumerate((0.10, 0.25, 0.45, 0.65, 0.82, 0.94, 1.00)):
        th1_g = th1.detach().clone().requires_grad_(True)
        u1_g = env.decode_angles(th1_g, edges_list)
        e1_g = 1e3 * torch.sqrt((torch.einsum("j,jp,jq->pq", evw_t, u1_g, u1_g) - h1_p32).square().sum() + 1e-12)
        e1_g.backward()
        g1 = th1_g.grad.detach() * scale_rad
        with torch.no_grad():
            z1c = th1 / scale_rad
            q1 = lat1.snap_independent_all(z1c, g1.square() + 1e-12)
            ie1 = g1.abs() * (q1 - z1c).abs()
            imp1 = (ie1.masked_fill(fr1, -1.0) if wire_mode == "free" else ie1.reshape(N, 15, 5).sum(dim=2).masked_fill(fr1, -1.0)).reshape(-1)
            na1 = max(0, int(round(f1 * tot1)) - int(fr1.sum().item()))
            if na1 > 0:
                _, ti1 = torch.topk(imp1, na1)
                fr1.reshape(-1)[ti1] = True
            fm1 = fr1 if wire_mode == "free" else fr1.unsqueeze(2).expand(-1, -1, 5).reshape(N, 75)
            th1_l = torch.where(fm1, q1 * scale_rad, th1)
            if si1 > 0:
                th1_l = torch.where(pfm1, th1, th1_l)
            th1 = th1_l; pfm1 = fm1.clone()
        if f1 < 1.0:
            ff1 = (~fm1).to(torch.float32)
            th1_p = th1.detach().clone().requires_grad_(True)
            opt1 = torch.optim.LBFGS([th1_p], lr=1.0, max_iter=80, history_size=25, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
            def c1():
                opt1.zero_grad()
                thc = torch.where(fm1, th1, torch.clamp(th1_p, lo1_rad, hi1_rad))
                u1 = env.decode_angles(thc, edges_list)
                l1 = 1e3 * torch.sqrt((torch.einsum("j,jp,jq->pq", evw_t, u1, u1) - h1_p32).square().sum() + 1e-12) + 2000.0 * ((th1_p - thc) * ff1).square().sum()
                l1.backward()
                if th1_p.grad is not None: th1_p.grad = th1_p.grad * ff1
                return l1
            opt1.step(c1)
            with torch.no_grad():
                th1 = torch.where(fm1, th1, torch.clamp(th1_p.detach(), lo1_rad, hi1_rad))

    words_1b = (torch.round(th1 / scale_rad).to(torch.long) & (Mw - 1)).cpu().numpy()
    words_all = np.concatenate([words_1b, words_2b], axis=0)
    rks = mixed_ranks(words_all, brot=brot)
    m_pre = env.eval_exact(words_all, edges_list, w64, W64, brot=brot)
    print(f"  [{tag}] ALL LOCKED ({time.time()-t0:.1f}s)! ranks={rks} (sum={sum(rks)}) | pre-refit={m_pre}", flush=True)

    # Exact FP64 refit ONLY if e2 <= 25 mHa (saves 90s on failed probes!)
    if m_pre["e2_mha"] <= 25.0:
        for _ in range(2):
            w64, W64 = refit_wW_exact_64(env, words_all, edges_list, w64, W64, brot=brot, max_iter=250, e_tgt_mha=19.93)
            w64, W64 = jacobi_gauge_64(w64, W64, n_sweeps=12)
        w64, W64 = refit_wW_exact_64(env, words_all, edges_list, w64, W64, brot=brot, max_iter=300, e_tgt_mha=19.97)
        m_fin = env.eval_exact(words_all, edges_list, w64, W64, brot=brot)
    else:
        m_fin = m_pre

    print(f"  *** [{tag}] FINAL ({time.time()-t0:.1f}s): ranks={rks} (sum={sum(rks)}) | {m_fin} ***", flush=True)
    with torch.no_grad():
        u_dec = env.decode_angles(torch.tensor(words_all.astype(np.float64) * scale_rad, device=DEVICE), edges_list).cpu().numpy()
    np.savez(
        out_npz,
        U=u_dec[N:].reshape(R, B, N), W=w64.cpu().numpy(),
        H2_I=(W64 + w64.sum(dim=1)).cpu().numpy(),
        H1_I=env.H1_I_fixed, Hsym_lower=env.Hsym_lower_fixed,
        tree_edges=edges_np, angle_words=words_all, brot=np.int64(brot),
    )
    return {"brot": brot, "wire_mode": wire_mode, "ranks": rks, "sum_ranks": int(sum(rks)), "pre_refit": m_pre, "final": m_fin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--femoco", default="/content/femoco_exact.npz")
    ap.add_argument("--v91", default="/content/v91_diag.npz")
    ap.add_argument("--cont-npz", default="/content/turbo_ckpts/V91_cont.npz")
    ap.add_argument("--out-dir", default="/content/sf_ckpts")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    env = ExactEnv(args.femoco)
    edges_np = np.load(args.v91, allow_pickle=False)["tree_edges"].astype(np.int64)
    d = np.load(args.cont_npz, allow_pickle=False)
    U_c, w_c = d["U"].astype(np.float64), d["W"].astype(np.float64)
    W_c = d["H2_I"].astype(np.float64) - w_c.sum(axis=1)

    summary = {}
    tests = [
        ("V91_b7_free30",  7, "free"),
        ("V91_b6_free25",  6, "free"),
        ("V91_b7_14w",     7, "14w"),
        ("V91_b7_15w",     7, "15w"),
        ("V91_b7_15x23",   7, "15x23"),
        ("V91_b6_14w",     6, "14w"),
    ]
    for name, brot, mode in tests:
        summary[name] = sens_freeze_quantize(
            env, U_c, w_c, W_c, edges_np, brot=brot, wire_mode=mode,
            tag=name, out_npz=out_dir / f"{name}.npz",
            kappa_D=5e-6,
        )
        (out_dir / "sf_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n================ SENS-FREEZE SUITE COMPLETE ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

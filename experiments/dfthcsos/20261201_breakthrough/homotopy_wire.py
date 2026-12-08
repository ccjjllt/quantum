#!/usr/bin/env python3
"""Exact ADMM / Proximal-LBFGS Homotopy 7-Bit Wired Quantizer + Exact Discrete Polish + FP64 Refit.

Why this crushes both naive sequential snapping AND noisy Adam STE:
  - Uses signed half-circle parameterization z in [lo, lo+63] (lo=-32 if par=0 else +32),
    theta = z * (pi/64), guaranteeing bit5^bit6 == low_quad_monomial identically!
  - Alternating exact proximal homotopy with SECOND-ORDER FP32 L-BFGS (zero Adam oscillation!):
      min_{z, w}  1e3 * e2(z, w) + (mu / 2) * sum_{a,j} (z_{a,j} - q_{a,j})^2 + (1e3 * kappa_D) * D(w)
      q <- snap_wired(z)   (exact GPU vectorized snapper enforcing wired bit0 + bit1 parities!)
    ramping mu logarithmically: 2e-4 -> 6e-4 -> 2e-3 -> 6e-3 -> 2e-2 -> 6e-2 -> 0.2 -> 0.6 -> 2.0 -> 8.0 -> 30.0 -> 120.0 -> 500.0!
  - Because L-BFGS automatically rescales root vs leaf curvature via its inverse Hessian,
    ALL 75 Givens edges + weights w co-adapt smoothly with ZERO oscillation until z == q!
  - Followed by exact monotonic discrete +/-4 LSB (and unwired +/-1 LSB) coordinate polish,
    exact 1-body homotopy (rows 0..75, ~3s!), and exact FP64 (w, W_off) refit + Jacobi gauge!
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
SCALE_RAD = math.pi / 64.0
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
    def eval_exact(self, words_np: np.ndarray, edges_list: list[tuple[int, int]], w64: torch.Tensor, W64: torch.Tensor) -> dict:
        R, B, C = w64.shape
        th = torch.tensor(words_np.astype(np.float64) * SCALE_RAD, dtype=torch.float64, device=DEVICE)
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
    low = np.arange(nvec, dtype=np.int64) & 15
    pat5 = np.stack([((low & m) == m).astype(np.int64) for m in LOW_QUAD_MASKS], axis=1)
    return np.tile(pat5, (1, 15))


def words_to_signed_z(words_np: np.ndarray, par_np: np.ndarray) -> np.ndarray:
    z = words_np.astype(np.float64).copy()
    z[(par_np == 0) & (words_np >= 96)] -= 128.0
    return z


def backward_givens_z(u_np: np.ndarray, edges_list: list[tuple[int, int]], par_np: np.ndarray) -> np.ndarray:
    v = u_np.copy().astype(np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    z = np.zeros((v.shape[0], N - 1), dtype=np.float64)
    for j in reversed(range(N - 1)):
        p, c = edges_list[j]
        pa, ca = v[:, p], v[:, c]
        r = np.hypot(pa, ca)
        th = np.mod(np.arctan2(ca, pa), 2.0 * np.pi)
        want_odd = par_np[:, j].astype(bool)
        in_left = (th >= 0.5 * np.pi) & (th < 1.5 * np.pi)
        flip = in_left ^ want_odd
        th = np.where(flip, np.mod(th + np.pi, 2.0 * np.pi), th)
        r = np.where(flip, -r, r)
        zj = th * (64.0 / np.pi)
        zj = np.where((~want_odd) & (zj >= 64.0), zj - 128.0, zj)
        z[:, j] = np.clip(zj, np.where(want_odd, 32.0, -32.0), np.where(want_odd, 95.0, 31.0))
        v[:, p] = r
        v[:, c] = 0.0
    return z


def extract_exact_bl(bits: np.ndarray, n_banks: int) -> tuple[int, np.ndarray, np.ndarray]:
    nvec = len(bits)
    banks = np.arange(nvec) >> 4
    lows = np.arange(nvec) & 15
    fl = bits[:16].astype(np.int64).copy()
    fb = np.zeros(n_banks, dtype=np.int64)
    for b in range(n_banks):
        fb[b] = int(bits[16 * b]) ^ int(fl[0])
    mism = int(np.sum((fb[banks] ^ fl[lows]) != bits))
    return mism, fb, fl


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


class WiredSnapperGPU:
    def __init__(self, rows_idx: np.ndarray, par_rows: np.ndarray, n_banks: int, wire_spec: dict[int, tuple[bool, list[int]]]):
        self.nr = len(rows_idx)
        self.rows_idx = rows_idx
        self.n_banks = n_banks
        self.wire_spec = wire_spec
        self.banks_np = rows_idx >> 4
        self.lows_np = rows_idx & 15
        self.lo = torch.tensor(np.where(par_rows == 1, 32.0, -32.0), dtype=torch.float32, device=DEVICE)
        self.hi = self.lo + 63.0
        self.b0_d, self.b1_d, self.b0_t, self.b1_t, self.z32_par = {}, {}, {}, {}, {}
        for k, (wb0, b1m) in wire_spec.items():
            if b1m:
                zp = [[bin(z & m).count("1") & 1 for m in b1m] for z in range(32)]
                self.z32_par[k] = torch.tensor(zp, dtype=torch.long, device=DEVICE)

    def set_dithers(self, k: int, b0_fb_fl, b1_fb_fl):
        self.b0_d[k] = b0_fb_fl
        self.b1_d[k] = b1_fb_fl
        if b0_fb_fl is not None:
            fb, fl = b0_fb_fl
            self.b0_t[k] = torch.tensor((fb[self.banks_np] ^ fl[self.lows_np]).astype(np.int64), dtype=torch.long, device=DEVICE)
        if b1_fb_fl is not None and b1_fb_fl[0].shape[1] > 0:
            fb1, fl1 = b1_fb_fl
            self.b1_t[k] = torch.tensor((fb1[self.banks_np] ^ fl1[self.lows_np]).astype(np.int64), dtype=torch.long, device=DEVICE)

    def fit_dithers_from_z(self, z_np: np.ndarray, sens_np: np.ndarray, existing_words_full: np.ndarray | None = None, preserve_batches: set[int] | None = None, seed_offset: int = 0):
        lo_np = self.lo.cpu().numpy()
        prev_int = np.zeros((self.nr, 5), dtype=np.int64)
        for k in range(15):
            wb0, b1m = self.wire_spec[k]
            zk = z_np[:, 5 * k : 5 * k + 5]
            lok = lo_np[:, 5 * k : 5 * k + 5]
            sk = sens_np[:, 5 * k : 5 * k + 5]
            if not wb0:
                wk = np.clip(np.rint(zk), lok, lok + 63.0).astype(np.int64)
                self.set_dithers(k, None, None)
                prev_int = wk & 127
                continue

            extracted = False
            if existing_words_full is not None and preserve_batches is not None and k in preserve_batches:
                cur_e = existing_words_full[:, 5 * k : 5 * k + 5]
                prv_e = existing_words_full[:, 5 * (k - 1) : 5 * k] if k > 0 else np.zeros_like(cur_e)
                de = cur_e ^ prv_e
                fb0_l, fl0_l, ok_all = [], [], True
                for s in range(5):
                    mm, fb, fl = extract_exact_bl(de[:, s] & 1, self.n_banks)
                    if mm != 0:
                        ok_all = False; break
                    fb0_l.append(fb); fl0_l.append(fl)
                fb1_l, fl1_l = [], []
                if ok_all and b1m:
                    for m in b1m:
                        lanes = [s for s in range(5) if (m >> s) & 1]
                        par = np.bitwise_xor.reduce((de[:, lanes] >> 1) & 1, axis=1)
                        mm, fb, fl = extract_exact_bl(par, self.n_banks)
                        if mm != 0:
                            ok_all = False; break
                        fb1_l.append(fb); fl1_l.append(fl)
                if ok_all:
                    b0_pair = (np.stack(fb0_l, axis=1), np.stack(fl0_l, axis=1))
                    b1_pair = (np.stack(fb1_l, axis=1), np.stack(fl1_l, axis=1)) if b1m else (np.zeros((self.n_banks, 0), np.int64), np.zeros((16, 0), np.int64))
                    self.set_dithers(k, b0_pair, b1_pair)
                    extracted = True

            if not extracted:
                prev_b0 = prev_int & 1
                fb0 = np.zeros((self.n_banks, 5), dtype=np.int64)
                fl0 = np.zeros((16, 5), dtype=np.int64)
                for s in range(5):
                    w_even = np.clip(2.0 * np.rint(zk[:, s] * 0.5), lok[:, s], lok[:, s] + 62.0)
                    w_odd = np.clip(2.0 * np.rint((zk[:, s] - 1.0) * 0.5) + 1.0, lok[:, s] + 1.0, lok[:, s] + 63.0)
                    e0, e1 = (zk[:, s] - w_even) ** 2, (zk[:, s] - w_odd) ** 2
                    pref = (e1 < e0).astype(np.int64)
                    wt = sk[:, s] * np.abs(e1 - e0) + 1e-12
                    fb, fl = fit_bank_low_dither(pref ^ prev_b0[:, s], wt, self.rows_idx, self.n_banks, seed=seed_offset + 100 * k + s)
                    fb0[:, s], fl0[:, s] = fb, fl
                b0_req = prev_b0 ^ fb0[self.banks_np] ^ fl0[self.lows_np]
                fb1 = np.zeros((self.n_banks, len(b1m)), dtype=np.int64)
                fl1 = np.zeros((16, len(b1m)), dtype=np.int64)
                if b1m:
                    r0 = b0_req.astype(np.float64); r1 = r0 + 2.0
                    w0 = np.clip(4.0 * np.rint((zk - r0) * 0.25) + r0, lok + r0, lok + 60.0 + r0)
                    w1 = np.clip(4.0 * np.rint((zk - r1) * 0.25) + r1, lok + r1, lok + 60.0 + r1)
                    c0, c1 = sk * (zk - w0) ** 2, sk * (zk - w1) ** 2
                    pref_b1 = (c1 < c0).astype(np.int64)
                    fc_b1 = np.abs(c1 - c0) + 1e-12
                    prev_b1 = (prev_int >> 1) & 1
                    for mi, m in enumerate(b1m):
                        lanes = [s for s in range(5) if (m >> s) & 1]
                        pp = np.bitwise_xor.reduce(pref_b1[:, lanes] ^ prev_b1[:, lanes], axis=1)
                        wt = np.min(fc_b1[:, lanes], axis=1)
                        fb, fl = fit_bank_low_dither(pp, wt, self.rows_idx, self.n_banks, seed=seed_offset + 5000 + 100 * k + mi)
                        fb1[:, mi], fl1[:, mi] = fb, fl
                self.set_dithers(k, (fb0, fl0), (fb1, fl1))

            with torch.no_grad():
                wk_s = self.snap_batch_gpu(k, torch.tensor(zk, dtype=torch.float32, device=DEVICE), torch.tensor(prev_int, dtype=torch.long, device=DEVICE))
                prev_int = (wk_s.to(torch.long) & 127).cpu().numpy()

    @torch.no_grad()
    def snap_batch_gpu(self, k: int, zk: torch.Tensor, prev_int: torch.Tensor, sens_k: torch.Tensor | None = None) -> torch.Tensor:
        wb0, b1m = self.wire_spec[k]
        lok = self.lo[:, 5 * k : 5 * k + 5]
        if not wb0:
            return torch.round(zk).clamp(lok, lok + 63.0)
        b0_req = (prev_int & 1) ^ self.b0_t[k]
        if not b1m:
            r0 = b0_req.to(torch.float32)
            return (2.0 * torch.round((zk - r0) * 0.5) + r0).clamp(lok + r0, lok + 62.0 + r0)
        r0 = b0_req.to(torch.float32)
        r1 = r0 + 2.0
        w0 = (4.0 * torch.round((zk - r0) * 0.25) + r0).clamp(lok + r0, lok + 60.0 + r0)
        w1 = (4.0 * torch.round((zk - r1) * 0.25) + r1).clamp(lok + r1, lok + 60.0 + r1)
        c0 = (sens_k * (zk - w0).square()) if sens_k is not None else (zk - w0).square()
        c1 = (sens_k * (zk - w1).square()) if sens_k is not None else (zk - w1).square()
        prev_b1 = (prev_int >> 1) & 1
        d1 = self.b1_t[k]
        rhs_list = []
        for mi, m in enumerate(b1m):
            p_acc = d1[:, mi].clone()
            for s in range(5):
                if (m >> s) & 1:
                    p_acc ^= prev_b1[:, s]
            rhs_list.append(p_acc)
        rhs = torch.stack(rhs_list, dim=1)
        valid = (rhs.unsqueeze(1) == self.z32_par[k].unsqueeze(0)).all(dim=2)
        b_f = Z32_BITS.to(torch.float32)
        costs = (c0 @ (1.0 - b_f).T + c1 @ b_f.T).masked_fill(~valid, 1e30)
        best_z = torch.argmin(costs, dim=1)
        return torch.where(Z32_BITS[best_z].to(torch.bool), w1, w0)

    @torch.no_grad()
    def snap_all_gpu(self, z: torch.Tensor, sens: torch.Tensor | None = None) -> torch.Tensor:
        out = []
        prev_int = torch.zeros((self.nr, 5), dtype=torch.long, device=DEVICE)
        for k in range(15):
            zk = z[:, 5 * k : 5 * k + 5]
            sk = sens[:, 5 * k : 5 * k + 5] if sens is not None else None
            wk = self.snap_batch_gpu(k, zk, prev_int, sk)
            out.append(wk)
            prev_int = wk.to(torch.long) & 127
        return torch.cat(out, dim=1)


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
        th = torch.tensor(words_np.astype(np.float64) * SCALE_RAD, dtype=torch.float64, device=DEVICE)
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
            + 120.0 * torch.relu(e2_mha - e_tgt_mha).square()
            + 120.0 * torch.relu(e1_mha - e_tgt_mha).square()
            + 5e5 * torch.relu(3.9151 - e_gap).square()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return w_p.detach(), W_p.detach()


def homotopy_quantize_stage(
    env: ExactEnv,
    z2_init: np.ndarray,
    z1_init: np.ndarray,
    w_init: np.ndarray,
    W_off_init: np.ndarray,
    edges_np: np.ndarray,
    wire_spec: dict[int, tuple[bool, list[int]]],
    tag: str,
    out_npz: Path,
    existing_words_full: np.ndarray | None = None,
    preserve_batches: set[int] | None = None,
    kappa_D: float = 1e-5,
    lbfgs_per_round: int = 120,
    mu_sched: tuple[float, ...] = (0.02, 0.06, 0.2, 0.6, 2.0, 6.0, 20.0, 60.0, 200.0, 800.0, 3000.0),
):
    t0 = time.time()
    R, B, C = w_init.shape
    NVEC = N + R * B
    NBANKS = (NVEC + 15) // 16
    edges_list = [(int(p), int(c)) for p, c in edges_np]
    par_full = make_parity_full(NVEC)
    rows_2b = np.arange(N, NVEC, dtype=np.int64)
    rows_1b = np.arange(N, dtype=np.int64)

    print(f"\n================ HOMOTOPY {tag} shape=({R},{B},{C}) nvec={NVEC} ================", flush=True)
    snap2 = WiredSnapperGPU(rows_2b, par_full[N:], NBANKS, wire_spec)
    # Parameterize in RADIANS (th2_p = z * SCALE_RAD) so th2_p and w_p have identical O(1) curvature scale for L-BFGS!
    lo_rad = snap2.lo * SCALE_RAD
    hi_rad = snap2.hi * SCALE_RAD
    th2_p = torch.tensor(z2_init * SCALE_RAD, dtype=torch.float32, device=DEVICE).clamp(lo_rad, hi_rad).detach().clone().requires_grad_(True)
    w_p = torch.tensor(w_init, dtype=torch.float32, device=DEVICE).detach().clone().requires_grad_(True)

    # Initial sensitivity wrt z2
    e2_0 = env.e2_32(env.decode_angles(th2_p, edges_list).reshape(R, B, N), w_p)
    (1e6 * e2_0.square()).backward()
    sens2 = ((th2_p.grad.detach().cpu().numpy() * SCALE_RAD) ** 2) + 1e-12
    th2_p.grad = None; w_p.grad = None
    snap2.fit_dithers_from_z((th2_p.detach() / SCALE_RAD).cpu().numpy(), sens2, existing_words_full=existing_words_full, preserve_batches=preserve_batches, seed_offset=0)
    sens2_t = torch.tensor(sens2, dtype=torch.float32, device=DEVICE)

    # Pre-relax continuous (th2, w) slightly (mu=0, 120 L-BFGS iters = 3s) if starting at ~20 mHa to build headroom!
    if float(e2_0.detach()) * 1e3 > 16.0:
        opt0 = torch.optim.LBFGS([th2_p, w_p], lr=1.0, max_iter=120, history_size=35, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
        def c0():
            opt0.zero_grad()
            thc = torch.clamp(th2_p, lo_rad, hi_rad)
            e2 = env.e2_32(env.decode_angles(thc, edges_list).reshape(R, B, N), w_p)
            loss = 1e3 * e2 + 2000.0 * (th2_p - thc).square().sum()
            if kappa_D > 0.0:
                wl1 = torch.sqrt(w_p.square() + 1e-9).sum(dim=1)
                wsum = w_p.sum(dim=1)
                loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
            loss.backward()
            return loss
        opt0.step(c0)
        with torch.no_grad():
            th2_p.clamp_(lo_rad, hi_rad)
            e2_pre = float(env.e2_32(env.decode_angles(th2_p, edges_list).reshape(R, B, N), w_p)) * 1e3
        print(f"  [{tag}] pre-relax cont e2: {1e3*float(e2_0.detach()):.3f} -> {e2_pre:.3f} mHa ({time.time()-t0:.1f}s)", flush=True)
        # Re-fit ONLY non-preserved batches' dithers!
        snap2.fit_dithers_from_z((th2_p.detach() / SCALE_RAD).cpu().numpy(), sens2, existing_words_full=existing_words_full, preserve_batches=preserve_batches, seed_offset=7)

    best_e2 = 1e30
    best_words_2b = None
    best_w32 = None
    best_dithers = None

    def check_snap(zq_t: torch.Tensor):
        nonlocal best_e2, best_words_2b, best_w32, best_dithers
        with torch.no_grad():
            e2q = float(env.e2_32(env.decode_angles(zq_t * SCALE_RAD, edges_list).reshape(R, B, N), w_p)) * 1e3
            if e2q < best_e2:
                best_e2 = e2q
                best_words_2b = (zq_t.to(torch.long) & 127).cpu().numpy()
                best_w32 = w_p.detach().clone()
                best_dithers = {k: (snap2.b0_d.get(k), snap2.b1_d.get(k)) for k in range(15)}
        return e2q

    # ADMM / Proximal-LBFGS Homotopy Ramp in well-conditioned RADIAN coordinates!
    for ri, mu in enumerate(mu_sched):
        with torch.no_grad():
            th2_p.clamp_(lo_rad, hi_rad)
            q_tgt = snap2.snap_all_gpu(th2_p / SCALE_RAD, sens2_t)
            q_rad = q_tgt * SCALE_RAD
        e2q_before = check_snap(q_tgt)

        # Short warm Adam (80 steps = 1.2s) + exact second-order L-BFGS (120 iters = 3s)!
        opt_a = torch.optim.Adam([{"params": [th2_p], "lr": 1.5e-3 / (1.0 + 0.05 * mu)}, {"params": [w_p], "lr": 8e-4}])
        for _ in range(80):
            opt_a.zero_grad()
            thc = torch.clamp(th2_p, lo_rad, hi_rad)
            e2 = env.e2_32(env.decode_angles(thc, edges_list).reshape(R, B, N), w_p)
            gap_lsb = (th2_p - q_rad) / SCALE_RAD
            loss = 1e3 * e2 + (0.5 * mu) * gap_lsb.square().sum() + 2000.0 * (th2_p - thc).square().sum()
            if kappa_D > 0.0:
                wl1 = torch.sqrt(w_p.square() + 1e-9).sum(dim=1)
                wsum = w_p.sum(dim=1)
                loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
            loss.backward()
            opt_a.step()

        opt = torch.optim.LBFGS([th2_p, w_p], lr=1.0, max_iter=lbfgs_per_round, history_size=35, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            thc = torch.clamp(th2_p, lo_rad, hi_rad)
            e2 = env.e2_32(env.decode_angles(thc, edges_list).reshape(R, B, N), w_p)
            gap_lsb = (th2_p - q_rad) / SCALE_RAD
            loss = 1e3 * e2 + (0.5 * mu) * gap_lsb.square().sum() + 2000.0 * (th2_p - thc).square().sum()
            if kappa_D > 0.0:
                wl1 = torch.sqrt(w_p.square() + 1e-9).sum(dim=1)
                wsum = w_p.sum(dim=1)
                loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
            loss.backward()
            return loss
        opt.step(closure)

        with torch.no_grad():
            th2_p.clamp_(lo_rad, hi_rad)
            e2c = float(env.e2_32(env.decode_angles(th2_p, edges_list).reshape(R, B, N), w_p)) * 1e3
            z_now = th2_p / SCALE_RAD
            q_new = snap2.snap_all_gpu(z_now, sens2_t)
            e2q = check_snap(q_new)
            max_gap = float((z_now - q_new).abs().max().item())
            rms_gap = float((z_now - q_new).square().mean().sqrt().item())
        print(f"    [{tag}] r={ri+1:2d}/{len(mu_sched)} mu={mu:7.4g} ({time.time()-t0:5.1f}s) | cont={e2c:7.3f} | snap={e2q:7.3f} (best={best_e2:7.3f}) mHa | rms_gap={rms_gap:.4f} max={max_gap:.3f}", flush=True)
        if rms_gap < 5e-3 and e2q <= 19.2:
            break

    # Final w-only FP32 L-BFGS on best_words_2b
    for k in range(15):
        snap2.set_dithers(k, best_dithers[k][0], best_dithers[k][1])
    w_opt = best_w32.detach().clone().requires_grad_(True)
    th2_best_32 = torch.tensor(best_words_2b.astype(np.float32) * SCALE_RAD, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        u2_best_32 = env.decode_angles(th2_best_32, edges_list).reshape(R, B, N)
    opt_w = torch.optim.LBFGS([w_opt], lr=1.0, max_iter=150, history_size=30, line_search_fn="strong_wolfe")
    def cw():
        opt_w.zero_grad()
        e2 = env.e2_32(u2_best_32, w_opt)
        loss = 1e3 * e2
        if kappa_D > 0.0:
            wl1 = torch.sqrt(w_opt.square() + 1e-9).sum(dim=1)
            wsum = w_opt.sum(dim=1)
            loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
        loss.backward()
        return loss
    opt_w.step(cw)
    best_w32 = w_opt.detach()
    with torch.no_grad():
        e2_wpol = float(env.e2_32(u2_best_32, best_w32)) * 1e3
    print(f"  [{tag}] post w-polish exact wired e2={e2_wpol:.3f} mHa ({time.time()-t0:.1f}s)", flush=True)

    # Exact Discrete +/-4 LSB Coordinate Polish (preserves bit0, bit1, AND bit5^bit6 on ALL batches; +/-1 on unwired batches!)
    z_cur_int = torch.tensor(words_to_signed_z(best_words_2b, par_full[N:]), dtype=torch.float32, device=DEVICE)
    step_sz = torch.tensor([1.0 if not wire_spec[j // 5][0] else (4.0 if wire_spec[j // 5][1] else 2.0) for j in range(75)], dtype=torch.float32, device=DEVICE)[None, :]
    cur_e2 = e2_wpol
    for it_d in range(12):
        zg = z_cur_int.detach().clone().requires_grad_(True)
        e2g = env.e2_32(env.decode_angles(zg * SCALE_RAD, edges_list).reshape(R, B, N), best_w32)
        (1e3 * e2g).backward()
        g = zg.grad.detach()
        delta_dir = -torch.sign(g) * step_sz
        cand_z = z_cur_int + delta_dir
        in_bounds = (cand_z >= snap2.lo) & (cand_z <= snap2.hi)
        score = (-g * delta_dir).masked_fill(~in_bounds, -1.0)
        flat_sc = score.reshape(-1)
        improved = False
        for k_try in (400, 150, 50, 15, 5, 1):
            vals, idxs = torch.topk(flat_sc, k_try)
            valid_k = vals > 1e-6
            if not valid_k.any():
                continue
            idxs = idxs[valid_k]
            z_try = z_cur_int.clone()
            z_try.reshape(-1)[idxs] = cand_z.reshape(-1)[idxs]
            with torch.no_grad():
                e2_try = float(env.e2_32(env.decode_angles(z_try * SCALE_RAD, edges_list).reshape(R, B, N), best_w32)) * 1e3
            if e2_try < cur_e2 - 1e-4:
                z_cur_int = z_try
                cur_e2 = e2_try
                improved = True
                break
        if not improved:
            break
    best_words_2b = (z_cur_int.to(torch.long) & 127).cpu().numpy()
    print(f"  [{tag}] post discrete +/-4 polish e2={cur_e2:.3f} mHa ({time.time()-t0:.1f}s)", flush=True)

    # 1-body exact Homotopy L-BFGS on rows 0..75 (takes ~3 seconds!)
    w64 = best_w32.to(torch.float64)
    W64 = torch.tensor(W_off_init, dtype=torch.float64, device=DEVICE)
    with torch.no_grad():
        th2_64 = torch.tensor(best_words_2b.astype(np.float64) * SCALE_RAD, dtype=torch.float64, device=DEVICE)
        u_2b_lock = env.decode_angles(th2_64, edges_list).reshape(R, B, N)
        P_lock = (u_2b_lock[:, :, env.pair_rows] * u_2b_lock[:, :, env.pair_cols]) * env.pair_scale_64[None, None, :]
        X_lock = torch.einsum("rbm,rbc->rcm", P_lock, w64)
        wx_p = torch.einsum("rc,rcm->m", W64, X_lock) / env.pair_scale_64
        wxm = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wxm[env.pair_rows, env.pair_cols] = wx_p; wxm[env.pair_cols, env.pair_rows] = wx_p
        h1_p = 0.5 * ((env.h1_base - wxm) + (env.h1_base - wxm).T)
        evals_1b, evecs_1b = torch.linalg.eigh(h1_p)
        target_1b = evecs_1b.T.cpu().numpy()
        ev_w_1b = evals_1b.cpu().numpy()

    snap1 = WiredSnapperGPU(rows_1b, par_full[:N], NBANKS, wire_spec)
    with torch.no_grad():
        u1_0 = env.decode_angles(torch.tensor(z1_init * SCALE_RAD, dtype=torch.float64, device=DEVICE), edges_list).cpu().numpy()
    ov1 = np.abs(u1_0 @ evecs_1b.cpu().numpy())
    ri1, ci1 = linear_sum_assignment(-ov1)
    perm1 = ci1[np.argsort(ri1)]
    evw_matched = torch.tensor(ev_w_1b[perm1], dtype=torch.float32, device=DEVICE)
    h1_p32 = h1_p.to(torch.float32)

    # Optimize fb[0..3] freely for 1-body-only banks, keeping fb[4..] and fl[0..15] LOCKED!
    prev1 = np.zeros((N, 5), dtype=np.int64)
    for k in range(15):
        wb0, b1m = wire_spec[k]
        b0p, b1p = best_dithers[k]
        zk = z1_init[:, 5 * k : 5 * k + 5]
        lok = snap1.lo[:, 5 * k : 5 * k + 5].cpu().numpy()
        if not wb0:
            snap1.set_dithers(k, None, None)
            prev1 = (np.clip(np.rint(zk), lok, lok + 63.0).astype(np.int64)) & 127
            continue
        fb0, fl0 = b0p[0].copy(), b0p[1].copy()
        fb1, fl1 = b1p[0].copy(), b1p[1].copy()
        for s in range(5):
            for bi in range(4):
                rb = np.arange(16 * bi, 16 * (bi + 1))
                c_val = [0.0, 0.0]
                for vbit in (0, 1):
                    b0v = (prev1[rb, s] & 1) ^ vbit ^ fl0[rb & 15, s]
                    r0 = b0v.astype(np.float64)
                    ws = np.clip(2.0 * np.rint((zk[rb, s] - r0) * 0.5) + r0, lok[rb, s] + r0, lok[rb, s] + 62.0 + r0)
                    c_val[vbit] = float(np.sum((ev_w_1b[perm1][rb] ** 2) * (zk[rb, s] - ws) ** 2))
                fb0[bi, s] = 1 if c_val[1] < c_val[0] else 0
        if b1m:
            b0_req = (prev1 & 1) ^ fb0[rows_1b >> 4] ^ fl0[rows_1b & 15]
            r0 = b0_req.astype(np.float64); r1 = r0 + 2.0
            w0 = np.clip(4.0 * np.rint((zk - r0) * 0.25) + r0, lok + r0, lok + 60.0 + r0)
            w1 = np.clip(4.0 * np.rint((zk - r1) * 0.25) + r1, lok + r1, lok + 60.0 + r1)
            pref1 = (((zk - w1) ** 2) < ((zk - w0) ** 2)).astype(np.int64)
            prev_b1 = (prev1 >> 1) & 1
            for mi, m in enumerate(b1m):
                lanes = [s for s in range(5) if (m >> s) & 1]
                pp = np.bitwise_xor.reduce(pref1[:, lanes] ^ prev_b1[:, lanes], axis=1)
                for bi in range(4):
                    rb = np.arange(16 * bi, 16 * (bi + 1))
                    m0 = int(np.sum((0 ^ fl1[rb & 15, mi]) != pp[rb]))
                    m1 = int(np.sum((1 ^ fl1[rb & 15, mi]) != pp[rb]))
                    fb1[bi, mi] = 1 if m1 < m0 else 0
        snap1.set_dithers(k, (fb0, fl0), (fb1, fl1))
        with torch.no_grad():
            wk1 = snap1.snap_batch_gpu(k, torch.tensor(zk, dtype=torch.float32, device=DEVICE), torch.tensor(prev1, dtype=torch.long, device=DEVICE))
            prev1 = (wk1.to(torch.long) & 127).cpu().numpy()

    lo1_rad, hi1_rad = snap1.lo * SCALE_RAD, snap1.hi * SCALE_RAD
    th1_p = torch.tensor(z1_init * SCALE_RAD, dtype=torch.float32, device=DEVICE).clamp(lo1_rad, hi1_rad).detach().clone().requires_grad_(True)
    best_e1 = 1e30
    best_words_1b = None
    for mu1 in (0.02, 0.1, 0.5, 2.0, 10.0, 50.0, 250.0, 1000.0):
        with torch.no_grad():
            th1_p.clamp_(lo1_rad, hi1_rad)
            q1 = snap1.snap_all_gpu(th1_p / SCALE_RAD)
            q1_rad = q1 * SCALE_RAD
            u1q = env.decode_angles(q1_rad, edges_list)
            e1q = float(1e3 * torch.sqrt((torch.einsum("j,jp,jq->pq", evw_matched, u1q, u1q) - h1_p32).square().sum() + 1e-12))
            if e1q < best_e1:
                best_e1 = e1q
                best_words_1b = (q1.to(torch.long) & 127).cpu().numpy()
        opt1 = torch.optim.LBFGS([th1_p], lr=1.0, max_iter=80, history_size=25, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
        def c1():
            opt1.zero_grad()
            thc = torch.clamp(th1_p, lo1_rad, hi1_rad)
            u1 = env.decode_angles(thc, edges_list)
            e1 = 1e3 * torch.sqrt((torch.einsum("j,jp,jq->pq", evw_matched, u1, u1) - h1_p32).square().sum() + 1e-12)
            loss = e1 + (0.5 * mu1) * ((th1_p - q1_rad) / SCALE_RAD).square().sum() + 2000.0 * (th1_p - thc).square().sum()
            loss.backward()
            return loss
        opt1.step(c1)
    with torch.no_grad():
        th1_p.clamp_(lo1_rad, hi1_rad)
        q1 = snap1.snap_all_gpu(th1_p / SCALE_RAD)
        u1q = env.decode_angles(q1 * SCALE_RAD, edges_list)
        e1q = float(1e3 * torch.sqrt((torch.einsum("j,jp,jq->pq", evw_matched, u1q, u1q) - h1_p32).square().sum() + 1e-12))
        if e1q < best_e1:
            best_e1 = e1q
            best_words_1b = (q1.to(torch.long) & 127).cpu().numpy()

    words_all = np.concatenate([best_words_1b, best_words_2b], axis=0)
    rks = mixed_ranks(words_all)
    m_pre = env.eval_exact(words_all, edges_list, w64, W64)
    print(f"  [{tag}] ALL LOCKED! ranks={rks} (sum={sum(rks)}) | e1_hom={best_e1:.3f} | pre-refit={m_pre}", flush=True)

    # Exact FP64 weight refit + Jacobi gauge (2 rounds!)
    for rr in range(2):
        w64, W64 = refit_wW_exact_64(env, words_all, edges_list, w64, W64, max_iter=250, e_tgt_mha=19.93)
        w64, W64 = jacobi_gauge_64(w64, W64, n_sweeps=12)
    w64, W64 = refit_wW_exact_64(env, words_all, edges_list, w64, W64, max_iter=300, e_tgt_mha=19.97)
    m_fin = env.eval_exact(words_all, edges_list, w64, W64)
    print(f"  *** [{tag}] FINAL ({time.time()-t0:.1f}s): ranks={rks} (sum={sum(rks)}) | {m_fin} ***", flush=True)

    with torch.no_grad():
        th_all_64 = torch.tensor(words_all.astype(np.float64) * SCALE_RAD, dtype=torch.float64, device=DEVICE)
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
    return {
        "ranks": rks,
        "sum_ranks": int(sum(rks)),
        "pre_refit": m_pre,
        "final": m_fin,
        "words_all": words_all,
        "w64": w64.cpu().numpy(),
        "W64": W64.cpu().numpy(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--femoco", default="/content/femoco_exact.npz")
    ap.add_argument("--v91", default="/content/v91_diag.npz")
    ap.add_argument("--cont-npz", default="")
    ap.add_argument("--out-dir", default="/content/hom_ckpts")
    ap.add_argument("--mode", choices=["v91_cascade", "from_cont"], default="v91_cascade")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = ExactEnv(args.femoco)
    v91 = np.load(args.v91, allow_pickle=False)
    edges_np = v91["tree_edges"].astype(np.int64)
    edges_list = [(int(p), int(c)) for p, c in edges_np]

    summary = {}
    if args.mode == "v91_cascade":
        words_cur = v91["angle_words"].astype(np.int64)
        w_cur = v91["W"].astype(np.float64)
        W_cur = v91["H2_I"].astype(np.float64) - w_cur.sum(axis=1)
        par_full = make_parity_full(words_cur.shape[0])

        m0 = env.eval_exact(words_cur, edges_list, torch.tensor(w_cur, device=DEVICE), torch.tensor(W_cur, device=DEVICE))
        print(f"[BASELINE V91] ranks={mixed_ranks(words_cur)} (sum={sum(mixed_ranks(words_cur))}) | {m0}", flush=True)

        base_spec = {
            0: (False, []), 1: (False, []), 2: (True, [31]), 3: (True, [31]), 4: (True, [31]),
            5: (False, []), 6: (True, [31]), 7: (False, []), 8: (True, [14, 21]), 9: (True, [31]),
            10: (True, [31]), 11: (False, []), 12: (True, [31]), 13: (True, [14, 21]), 14: (True, [7, 27]),
        }
        preserved = {2, 3, 4, 6, 8, 9, 10, 12, 13, 14}
        stages = [
            ("V91_11w_k11", {11: (True, [31])}),
            ("V91_12w_k7",  {7: (True, [31])}),
            ("V91_13w_k5",  {5: (True, [31])}),
            ("V91_14w_k1",  {1: (True, [31])}),
            ("V91_15w_k0",  {0: (True, [31])}),
            ("V91_15x23",   {k: (True, [14, 21]) for k in range(15) if k != 14}),
            ("V91_15x22",   {k: (True, [14, 21, 3]) for k in range(6, 15)}),
        ]
        cur_spec = dict(base_spec)
        for name, updates in stages:
            prev_spec = dict(cur_spec)
            prev_preserved = set(preserved)
            for k, val in updates.items():
                if cur_spec.get(k) != val:
                    cur_spec[k] = val
                    prev_preserved.discard(k)
            z_all = words_to_signed_z(words_cur, par_full)
            out = homotopy_quantize_stage(
                env, z_all[N:], z_all[:N], w_cur, W_cur, edges_np, cur_spec,
                tag=name, out_npz=out_dir / f"{name}.npz",
                existing_words_full=words_cur, preserve_batches=prev_preserved,
                kappa_D=1e-5, lbfgs_per_round=120,
            )
            summary[name] = {k: out[k] for k in ("ranks", "sum_ranks", "pre_refit", "final")}
            (out_dir / "hom_summary.json").write_text(json.dumps(summary, indent=2))
            if out["final"]["e2_mha"] <= 21.0:
                words_cur, w_cur, W_cur = out["words_all"], out["w64"], out["W64"]
                preserved = {k for k, (wb, _) in cur_spec.items() if wb}
            else:
                print(f"  [WARN] {name} had e2={out['final']['e2_mha']:.2f} > 21 mHa; reverting spec!", flush=True)
                cur_spec = prev_spec
    else:
        d = np.load(args.cont_npz, allow_pickle=False)
        U_c, w_c = d["U"].astype(np.float64), d["W"].astype(np.float64)
        W_c = d["H2_I"].astype(np.float64) - w_c.sum(axis=1)
        R, B, C = w_c.shape
        NVEC = N + R * B
        par_full = make_parity_full(NVEC)
        z2_init = backward_givens_z(U_c.reshape(R * B, N), edges_list, par_full[N:])
        with torch.no_grad():
            u2t, wt, Wt = torch.tensor(U_c, device=DEVICE), torch.tensor(w_c, device=DEVICE), torch.tensor(W_c, device=DEVICE)
            P = (u2t[:, :, env.pair_rows] * u2t[:, :, env.pair_cols]) * env.pair_scale_64[None, None, :]
            X = torch.einsum("rbm,rbc->rcm", P, wt)
            wx = torch.einsum("rc,rcm->m", Wt, X) / env.pair_scale_64
            wxm = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
            wxm[env.pair_rows, env.pair_cols] = wx; wxm[env.pair_cols, env.pair_rows] = wx
            _, ev1 = torch.linalg.eigh(0.5 * ((env.h1_base - wxm) + (env.h1_base - wxm).T))
            z1_init = backward_givens_z(ev1.T.cpu().numpy(), edges_list, par_full[:N])

        stem = Path(args.cont_npz).stem
        specs = [
            (f"{stem}_free30",  {k: (False, []) for k in range(15)}),
            (f"{stem}_10wired", {k: (False, []) if k in (0, 1, 5, 7, 11) else (True, [14, 21] if k in (8, 13, 14) else [31]) for k in range(15)}),
            (f"{stem}_14wired", {k: (False, []) if k == 0 else (True, [14, 21] if k in (8, 13, 14) else [31]) for k in range(15)}),
            (f"{stem}_15x23",   {k: (True, [14, 21]) for k in range(15)}),
        ]
        prev_words = None
        for name, spec in specs:
            z2_in = words_to_signed_z(prev_words[N:], par_full[N:]) if prev_words is not None else z2_init
            z1_in = words_to_signed_z(prev_words[:N], par_full[:N]) if prev_words is not None else z1_init
            out = homotopy_quantize_stage(
                env, z2_in, z1_in, w_c, W_c, edges_np, spec,
                tag=name, out_npz=out_dir / f"{name}.npz",
                existing_words_full=prev_words, preserve_batches=None,
                kappa_D=1e-5, lbfgs_per_round=140,
            )
            summary[name] = {k: out[k] for k in ("ranks", "sum_ranks", "pre_refit", "final")}
            (out_dir / "hom_summary.json").write_text(json.dumps(summary, indent=2))
            if out["final"]["e2_mha"] <= 21.0:
                prev_words, w_c, W_c = out["words_all"], out["w64"], out["W64"]

    print("\n================ HOMOTOPY SUITE COMPLETE ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

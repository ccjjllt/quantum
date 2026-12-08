#!/usr/bin/env python3
"""FP32-Turbo Joint Quantization-Aware Training (QAT-STE) + Exact Discrete Polish + FP64 Refit.

Works for BOTH:
  1. --mode v91_cascade: Progressive wiring ladder starting DIRECTLY from V91's exact 7-bit words
     (e1=20.000, e2=20.000, 10/15 already wired):
       V91_11w (+k11) -> V91_12w (+k7) -> V91_13w (+k5) -> V91_14w (+k1) -> V91_15w (+k0)
       -> V91_15x23 (all 15 batches at 23 outputs!) -> V91_15x22 (deep batches at 22 outputs!)
  2. --mode from_cont: Quantize + wire ANY continuous DF-THC factorization (e.g. sel=10 winners!)
     from continuous (U, w, H2_I) via Smooth Periodic Lattice Ramp -> Joint Wired STE ->
     Exact Discrete Polish -> 1-body Joint STE -> Exact FP64 Refit + Jacobi Gauge!

Key mathematical breakthroughs over naive sequential snapping:
  - Signed half-circle parameterization z in [lo, lo+63] where lo = -32 (par=0) or +32 (par=1),
    theta = z * (pi / 64). Guarantees bit5^bit6 == low_quad_monomial identically with ZERO 90-deg jumps!
  - Exact vectorized GPU wired snapper w_r = clamp(4*round((z-r)/4)+r, lo+r, lo+60+r) across all
    15 batches inside the forward pass (<0.5 ms), with Straight-Through Estimator (STE) gradients
    so ALL 75 Givens edges (root + interior + leaves) AND weights w co-adapt simultaneously!
  - Exact preservation of V91's existing (fb, fl) dithers on already-wired batches + periodic
    gradient-weighted dither refitting on newly-wired batches!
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
LOW_QUAD_MASKS = (3, 5, 6, 9, 10)
SCALE_RAD = math.pi / 64.0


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
    """Convert exact 7-bit words (0..127) with bit5^bit6==par to signed z in [-32,31] (par=0) or [32,95] (par=1)."""
    z = words_np.astype(np.float64).copy()
    wrap = (par_np == 0) & (words_np >= 96)
    z[wrap] -= 128.0
    return z


def backward_givens_z(u_np: np.ndarray, edges_list: list[tuple[int, int]], par_np: np.ndarray) -> np.ndarray:
    """Exact continuous signed z in [-32,31] (par=0) or [32,95] (par=1) matching u_np to 1e-15!"""
    v = u_np.copy().astype(np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    z = np.zeros((v.shape[0], N - 1), dtype=np.float64)
    for j in reversed(range(N - 1)):
        p, c = edges_list[j]
        pa, ca = v[:, p], v[:, c]
        r = np.hypot(pa, ca)
        th = np.mod(np.arctan2(ca, pa), 2.0 * np.pi)
        want_odd = par_np[:, j].astype(bool)
        # Put th in [-pi/2, pi/2) if par=0, or [pi/2, 3*pi/2) if par=1
        in_left = (th >= 0.5 * np.pi) & (th < 1.5 * np.pi)
        flip = in_left ^ want_odd
        th = np.where(flip, np.mod(th + np.pi, 2.0 * np.pi), th)
        r = np.where(flip, -r, r)
        zj = th * (64.0 / np.pi)
        # Wrap par=0 values in [96, 128) -> [-32, 0)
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


# Precompute 32-entry lookup tables for 5-lane bit1 parity enumeration on GPU!
Z32_BITS = torch.tensor([[(z >> s) & 1 for s in range(5)] for z in range(32)], dtype=torch.long, device=DEVICE)  # (32, 5)


class WiredSnapperGPU:
    """Exact vectorized GPU snapper enforcing bit5^bit6==par, wired bit0, and wired bit1 parities!"""

    def __init__(self, rows_idx: np.ndarray, par_rows: np.ndarray, n_banks: int, wire_spec: dict[int, tuple[bool, list[int]]]):
        self.nr = len(rows_idx)
        self.rows_idx = rows_idx
        self.n_banks = n_banks
        self.wire_spec = wire_spec
        self.banks_np = rows_idx >> 4
        self.lows_np = rows_idx & 15
        self.banks = torch.tensor(self.banks_np, dtype=torch.long, device=DEVICE)
        self.lows = torch.tensor(self.lows_np, dtype=torch.long, device=DEVICE)
        self.lo = torch.tensor(np.where(par_rows == 1, 32.0, -32.0), dtype=torch.float32, device=DEVICE)  # (nr, 75)
        self.hi = self.lo + 63.0

        # Dither tables: b0_d[k] = (fb(n_banks,5), fl(16,5)), b1_d[k] = (fb(n_banks,M), fl(16,M))
        self.b0_d = {}
        self.b1_d = {}
        self.b0_t = {}
        self.b1_t = {}
        self.z32_par = {}  # k -> (32, n_masks)
        for k, (wb0, b1m) in wire_spec.items():
            if b1m:
                zp = [[bin(z & m).count("1") & 1 for m in b1m] for z in range(32)]
                self.z32_par[k] = torch.tensor(zp, dtype=torch.long, device=DEVICE)

    def set_dithers(self, k: int, b0_fb_fl, b1_fb_fl):
        self.b0_d[k] = b0_fb_fl
        self.b1_d[k] = b1_fb_fl
        if b0_fb_fl is not None:
            fb, fl = b0_fb_fl
            # Precompute (nr, 5) XOR table on GPU!
            d0 = (fb[self.banks_np] ^ fl[self.lows_np]).astype(np.int64)
            self.b0_t[k] = torch.tensor(d0, dtype=torch.long, device=DEVICE)
        if b1_fb_fl is not None and len(b1_fb_fl[0]) > 0:
            fb1, fl1 = b1_fb_fl
            d1 = (fb1[self.banks_np] ^ fl1[self.lows_np]).astype(np.int64)
            self.b1_t[k] = torch.tensor(d1, dtype=torch.long, device=DEVICE)

    def fit_dithers_from_z(self, z_np: np.ndarray, sens_np: np.ndarray, existing_words_full: np.ndarray | None = None, preserve_batches: set[int] | None = None, seed_offset: int = 0):
        """Fit optimal (fb, fl) dithers sequentially k=0..14 (or extract exact existing ones on preserve_batches)."""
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

            # Check if we should extract EXACT existing dithers from existing_words_full (e.g. V91's 10 wired batches!)
            extracted = False
            if existing_words_full is not None and preserve_batches is not None and k in preserve_batches:
                cur_e = existing_words_full[:, 5 * k : 5 * k + 5]
                prv_e = existing_words_full[:, 5 * (k - 1) : 5 * k] if k > 0 else np.zeros_like(cur_e)
                de = cur_e ^ prv_e
                fb0_l, fl0_l = [], []
                ok_all = True
                for s in range(5):
                    mm, fb, fl = extract_exact_bl(de[:, s] & 1, self.n_banks)
                    if mm != 0:
                        ok_all = False
                        break
                    fb0_l.append(fb); fl0_l.append(fl)
                fb1_l, fl1_l = [], []
                if ok_all and b1m:
                    for m in b1m:
                        lanes = [s for s in range(5) if (m >> s) & 1]
                        par = np.bitwise_xor.reduce((de[:, lanes] >> 1) & 1, axis=1)
                        mm, fb, fl = extract_exact_bl(par, self.n_banks)
                        if mm != 0:
                            ok_all = False
                            break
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
                    e0 = (zk[:, s] - w_even) ** 2
                    e1 = (zk[:, s] - w_odd) ** 2
                    pref = (e1 < e0).astype(np.int64)
                    wt = sk[:, s] * np.abs(e1 - e0) + 1e-12
                    fb, fl = fit_bank_low_dither(pref ^ prev_b0[:, s], wt, self.rows_idx, self.n_banks, seed=seed_offset + 100 * k + s)
                    fb0[:, s], fl0[:, s] = fb, fl
                b0_req = prev_b0 ^ fb0[self.banks_np] ^ fl0[self.lows_np]
                # Fit bit1 parity dithers given b0_req
                fb1 = np.zeros((self.n_banks, len(b1m)), dtype=np.int64)
                fl1 = np.zeros((16, len(b1m)), dtype=np.int64)
                if b1m:
                    r0 = b0_req.astype(np.float64)
                    r1 = (b0_req + 2).astype(np.float64)
                    w0 = np.clip(4.0 * np.rint((zk - r0) * 0.25) + r0, lok + r0, lok + 60.0 + r0)
                    w1 = np.clip(4.0 * np.rint((zk - r1) * 0.25) + r1, lok + r1, lok + 60.0 + r1)
                    c0 = sk * (zk - w0) ** 2
                    c1 = sk * (zk - w1) ** 2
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

            # Advance prev_int using exact snap of batch k!
            with torch.no_grad():
                zt = torch.tensor(zk, dtype=torch.float32, device=DEVICE)
                pt = torch.tensor(prev_int, dtype=torch.long, device=DEVICE)
                wk_s = self.snap_batch_gpu(k, zt, pt)
                prev_int = (wk_s.to(torch.long) & 127).cpu().numpy()

    @torch.no_grad()
    def snap_batch_gpu(self, k: int, zk: torch.Tensor, prev_int: torch.Tensor, sens_k: torch.Tensor | None = None) -> torch.Tensor:
        """Exact GPU snap for batch k returning signed integer float32 tensor (nr, 5)."""
        wb0, b1m = self.wire_spec[k]
        lok = self.lo[:, 5 * k : 5 * k + 5]
        if not wb0:
            return torch.round(zk).clamp(lok, lok + 63.0)
        b0_req = (prev_int & 1) ^ self.b0_t[k]  # (nr, 5) long
        if not b1m:
            r0 = b0_req.to(torch.float32)
            return (2.0 * torch.round((zk - r0) * 0.5) + r0).clamp(lok + r0, lok + 62.0 + r0)

        r0 = b0_req.to(torch.float32)
        r1 = r0 + 2.0
        w0 = (4.0 * torch.round((zk - r0) * 0.25) + r0).clamp(lok + r0, lok + 60.0 + r0)
        w1 = (4.0 * torch.round((zk - r1) * 0.25) + r1).clamp(lok + r1, lok + 60.0 + r1)
        if sens_k is not None:
            c0 = sens_k * (zk - w0).square()
            c1 = sens_k * (zk - w1).square()
        else:
            c0 = (zk - w0).square()
            c1 = (zk - w1).square()

        prev_b1 = (prev_int >> 1) & 1
        d1 = self.b1_t[k]  # (nr, n_masks)
        # Compute required parity rhs (nr, n_masks)
        rhs_list = []
        for mi, m in enumerate(b1m):
            p_acc = d1[:, mi].clone()
            for s in range(5):
                if (m >> s) & 1:
                    p_acc ^= prev_b1[:, s]
            rhs_list.append(p_acc)
        rhs = torch.stack(rhs_list, dim=1)  # (nr, n_masks)
        # Valid z32 mask: (nr, 32)
        valid = (rhs.unsqueeze(1) == self.z32_par[k].unsqueeze(0)).all(dim=2)
        # Cost of each of the 32 combinations: (nr, 32)
        # c_all = sum_s (Z32_BITS[:, s] ? c1[:, s] : c0[:, s])
        b_f = Z32_BITS.to(torch.float32)  # (32, 5)
        costs = c0 @ (1.0 - b_f).T + c1 @ b_f.T  # (nr, 32)
        costs = costs.masked_fill(~valid, 1e30)
        best_z = torch.argmin(costs, dim=1)  # (nr,)
        pick1 = Z32_BITS[best_z].to(torch.bool)  # (nr, 5)
        return torch.where(pick1, w1, w0)

    @torch.no_grad()
    def snap_all_gpu(self, z: torch.Tensor, sens: torch.Tensor | None = None) -> torch.Tensor:
        """Exact GPU snap of all 15 batches returning signed integer float32 tensor (nr, 75)."""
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


def run_qat_stage(
    env: ExactEnv,
    z2_init: np.ndarray,       # (R*B, 75) float64 signed z
    z1_init: np.ndarray,       # (76, 75) float64 signed z
    w_init: np.ndarray,        # (R, B, C) float64
    W_off_init: np.ndarray,    # (R, C) float64
    edges_np: np.ndarray,      # (75, 2)
    wire_spec: dict[int, tuple[bool, list[int]]],
    tag: str,
    out_npz: Path,
    existing_words_full: np.ndarray | None = None,
    preserve_batches: set[int] | None = None,
    n_ramp: int = 800,
    n_ste: int = 2800,
    kappa_D: float = 1e-5,
    lr_z: float = 0.08,
    lr_w: float = 2e-3,
    target_e2_stop: float = 18.2,
):
    t0 = time.time()
    R, B, C = w_init.shape
    NVEC = N + R * B
    NBANKS = (NVEC + 15) // 16
    edges_list = [(int(p), int(c)) for p, c in edges_np]
    par_full = make_parity_full(NVEC)
    rows_2b = np.arange(N, NVEC, dtype=np.int64)
    rows_1b = np.arange(N, dtype=np.int64)

    print(f"\n================ QAT-STE {tag} shape=({R},{B},{C}) nvec={NVEC} ================", flush=True)
    snap2 = WiredSnapperGPU(rows_2b, par_full[N:], NBANKS, wire_spec)
    z2_p = torch.tensor(z2_init, dtype=torch.float32, device=DEVICE).clamp(snap2.lo, snap2.hi).detach().clone().requires_grad_(True)
    w_p = torch.tensor(w_init, dtype=torch.float32, device=DEVICE).detach().clone().requires_grad_(True)

    # Compute initial sensitivity wrt z2
    e2_0 = env.e2_32(env.decode_angles(z2_p * SCALE_RAD, edges_list).reshape(R, B, N), w_p)
    (1e6 * e2_0.square()).backward()
    sens2 = (z2_p.grad.detach().cpu().numpy() ** 2) + 1e-12
    z2_p.grad = None; w_p.grad = None
    snap2.fit_dithers_from_z(z2_p.detach().cpu().numpy(), sens2, existing_words_full=existing_words_full, preserve_batches=preserve_batches, seed_offset=0)
    sens2_t = torch.tensor(sens2, dtype=torch.float32, device=DEVICE)

    with torch.no_grad():
        zq0 = snap2.snap_all_gpu(z2_p, sens2_t)
        e2_snap0 = float(env.e2_32(env.decode_angles(zq0 * SCALE_RAD, edges_list).reshape(R, B, N), w_p)) * 1e3
    print(f"  [{tag}] start cont e2={1e3*float(e2_0.detach()):.3f} mHa | initial exact wired snap e2={e2_snap0:.3f} mHa", flush=True)

    # Phase A: Smooth attraction toward exact snapped wired targets (all 75 edges + w co-adapt!)
    if n_ramp > 0:
        opt_a = torch.optim.Adam([{"params": [z2_p], "lr": lr_z * 0.6}, {"params": [w_p], "lr": lr_w}])
        for st in range(1, n_ramp + 1):
            opt_a.zero_grad()
            with torch.no_grad():
                z2_p.clamp_(snap2.lo, snap2.hi)
                if st == 1 or st % 100 == 0:
                    z_tgt = snap2.snap_all_gpu(z2_p, sens2_t)
            u2 = env.decode_angles(z2_p * SCALE_RAD, edges_list).reshape(R, B, N)
            e2 = env.e2_32(u2, w_p)
            frac = st / float(n_ramp)
            mu = 12.0 * (frac * frac)
            # Soft pull toward exact wired lattice points
            lat_loss = (z2_p - z_tgt).square().mean()
            loss = 1e3 * e2 + mu * lat_loss
            if kappa_D > 0.0:
                wl1 = torch.sqrt(w_p.square() + 1e-9).sum(dim=1)
                wsum = w_p.sum(dim=1)
                loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
            loss.backward()
            opt_a.step()
            if st % 400 == 0 or st == n_ramp:
                with torch.no_grad():
                    z2_p.clamp_(snap2.lo, snap2.hi)
                    zq = snap2.snap_all_gpu(z2_p, sens2_t)
                    e2q = float(env.e2_32(env.decode_angles(zq * SCALE_RAD, edges_list).reshape(R, B, N), w_p)) * 1e3
                print(f"    [{tag}:ramp] st={st:4d}/{n_ramp} ({time.time()-t0:5.1f}s) cont={1e3*float(e2.detach()):7.3f} | exact_wired={e2q:7.3f} mHa", flush=True)

    # Phase B: Exact Joint Wired STE (forward = 100% exact wired integers, backward = straight-through!)
    best_e2 = 1e30
    best_words_2b = None
    best_w32 = None
    best_z2 = None
    best_dithers = None

    def save_if_best(zq_t: torch.Tensor, e2_val: float):
        nonlocal best_e2, best_words_2b, best_w32, best_z2, best_dithers
        if e2_val < best_e2:
            best_e2 = e2_val
            best_words_2b = (zq_t.to(torch.long) & 127).cpu().numpy()
            best_w32 = w_p.detach().clone()
            best_z2 = z2_p.detach().clone()
            best_dithers = {k: (snap2.b0_d.get(k), snap2.b1_d.get(k)) for k in range(15)}

    opt_b = torch.optim.Adam([{"params": [z2_p], "lr": lr_z}, {"params": [w_p], "lr": lr_w}])
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=n_ste, eta_min=lr_z * 0.04)
    for st in range(1, n_ste + 1):
        opt_b.zero_grad()
        with torch.no_grad():
            z2_p.clamp_(snap2.lo, snap2.hi)
            zq = snap2.snap_all_gpu(z2_p, None)
        # Straight-Through Estimator: forward uses EXACT wired integers zq, gradients flow to z2_p!
        z_eff = z2_p + (zq - z2_p).detach()
        u2 = env.decode_angles(z_eff * SCALE_RAD, edges_list).reshape(R, B, N)
        e2 = env.e2_32(u2, w_p)
        e2_val = 1e3 * float(e2.detach())
        save_if_best(zq, e2_val)

        # Tiny tether keeping continuous z2_p within ~0.8 LSB of discrete zq so flips stay responsive!
        loss = 1e3 * e2 + 0.02 * (z2_p - zq.detach()).square().mean()
        if kappa_D > 0.0:
            wl1 = torch.sqrt(w_p.square() + 1e-9).sum(dim=1)
            wsum = w_p.sum(dim=1)
            loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
        loss.backward()
        opt_b.step()
        sched_b.step()

        # Re-fit dithers on non-preserved batches once mid-way if still > 20.5 mHa
        if st in (600, 1400) and best_e2 > 20.5:
            z_cur_np = z2_p.detach().cpu().numpy()
            g_cur = z2_p.grad.detach().cpu().numpy() ** 2 + 1e-12 if z2_p.grad is not None else sens2
            snap2.fit_dithers_from_z(z_cur_np, g_cur, existing_words_full=None, preserve_batches=None, seed_offset=st)

        if st % 400 == 0 or st == n_ste:
            print(f"    [{tag}:STE ] st={st:4d}/{n_ste} ({time.time()-t0:5.1f}s) cur_wired={e2_val:7.3f} | best_wired={best_e2:7.3f} mHa", flush=True)
        if best_e2 <= target_e2_stop and st >= 600:
            print(f"    [{tag}:STE ] Hit target_e2_stop={target_e2_stop} at st={st}! best={best_e2:.3f} mHa", flush=True)
            break

    # Restore best dithers on snap2
    for k in range(15):
        b0p, b1p = best_dithers[k]
        snap2.set_dithers(k, b0p, b1p)

    # Phase C: Quick FP32 L-BFGS on w only (with best_words_2b fixed!) to get clean h1_prime!
    w64 = best_w32.to(torch.float64)
    W64 = torch.tensor(W_off_init, dtype=torch.float64, device=DEVICE)
    with torch.no_grad():
        th2_64 = torch.tensor(best_words_2b.astype(np.float64) * SCALE_RAD, dtype=torch.float64, device=DEVICE)
        u_2b_lock = env.decode_angles(th2_64, edges_list).reshape(R, B, N)
        P_lock = (u_2b_lock[:, :, env.pair_rows] * u_2b_lock[:, :, env.pair_cols]) * env.pair_scale_64[None, None, :]
        X_lock = torch.einsum("rbm,rbc->rcm", P_lock, w64)
        wx_p = torch.einsum("rc,rcm->m", W64, X_lock) / env.pair_scale_64
        wxm = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wxm[env.pair_rows, env.pair_cols] = wx_p
        wxm[env.pair_cols, env.pair_rows] = wx_p
        h1_p = 0.5 * ((env.h1_base - wxm) + (env.h1_base - wxm).T)
        evals_1b, evecs_1b = torch.linalg.eigh(h1_p)
        target_1b = evecs_1b.T.cpu().numpy()
        ev_w_1b = evals_1b.cpu().numpy()

    # Phase D: 1-body Joint Wired STE (rows 0..75, takes ~4 seconds!)
    # Optimize fb[0..3] (1-body-only banks) freely while keeping fb[4..] and fl[0..15] EXACTLY locked!
    snap1 = WiredSnapperGPU(rows_1b, par_full[:N], NBANKS, wire_spec)
    # Match z1_init rows to exact target_1b eigenvectors via Hungarian matching
    with torch.no_grad():
        u1_0 = env.decode_angles(torch.tensor(z1_init * SCALE_RAD, dtype=torch.float64, device=DEVICE), edges_list).cpu().numpy()
    ov1 = np.abs(u1_0 @ evecs_1b.cpu().numpy())
    ri1, ci1 = linear_sum_assignment(-ov1)
    perm1 = ci1[np.argsort(ri1)]
    t1b_matched = torch.tensor(target_1b[perm1], dtype=torch.float32, device=DEVICE)  # (76, 76)
    evw_matched = torch.tensor(ev_w_1b[perm1], dtype=torch.float32, device=DEVICE)    # (76,)
    h1_p32 = h1_p.to(torch.float32)

    # Copy locked dithers from best_dithers, and optimize fb[0..3] on 1-body rows!
    z1_cur = z1_init.copy()
    prev1 = np.zeros((N, 5), dtype=np.int64)
    for k in range(15):
        wb0, b1m = wire_spec[k]
        b0p, b1p = best_dithers[k]
        if not wb0:
            snap1.set_dithers(k, None, None)
            lok = snap1.lo[:, 5 * k : 5 * k + 5].cpu().numpy()
            prev1 = (np.clip(np.rint(z1_cur[:, 5 * k : 5 * k + 5]), lok, lok + 63.0).astype(np.int64)) & 127
            continue
        fb0 = b0p[0].copy(); fl0 = b0p[1].copy()
        fb1 = b1p[0].copy(); fl1 = b1p[1].copy()
        zk = z1_cur[:, 5 * k : 5 * k + 5]
        lok = snap1.lo[:, 5 * k : 5 * k + 5].cpu().numpy()
        # Re-optimize fb0[0..3] for 1-body-only banks!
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
        # Also re-optimize fb1[0..3] for 1-body-only banks!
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

    z1_p = torch.tensor(z1_init, dtype=torch.float32, device=DEVICE).clamp(snap1.lo, snap1.hi).detach().clone().requires_grad_(True)
    opt1 = torch.optim.Adam([z1_p], lr=0.10)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=800, eta_min=0.005)
    best_e1 = 1e30
    best_words_1b = None
    best_z1 = None
    for st in range(1, 801):
        opt1.zero_grad()
        with torch.no_grad():
            z1_p.clamp_(snap1.lo, snap1.hi)
            z1q = snap1.snap_all_gpu(z1_p)
        z1_eff = z1_p + (z1q - z1_p).detach()
        u1 = env.decode_angles(z1_eff * SCALE_RAD, edges_list)
        h1_rec = torch.einsum("j,jp,jq->pq", evw_matched, u1, u1)
        e1_mha = 1e3 * torch.sqrt((h1_rec - h1_p32).square().sum() + 1e-12)
        e1_v = float(e1_mha.detach())
        if e1_v < best_e1:
            best_e1 = e1_v
            best_words_1b = (z1q.to(torch.long) & 127).cpu().numpy()
            best_z1 = z1_p.detach().clone()
        loss1 = e1_mha + 0.02 * (z1_p - z1q.detach()).square().mean()
        loss1.backward()
        opt1.step()
        sched1.step()

    words_all = np.concatenate([best_words_1b, best_words_2b], axis=0)
    rks = mixed_ranks(words_all)
    m_pre = env.eval_exact(words_all, edges_list, w64, W64)
    print(f"  [{tag}] QAT locked! ranks={rks} (sum={sum(rks)}) | e1_ste={best_e1:.3f} | pre-refit={m_pre}", flush=True)

    # Phase E: Exact FP64 weight refit + Jacobi gauge (2 rounds!)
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
    ap.add_argument("--out-dir", default="/content/qat_ckpts")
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

        # Sanity check exact V91 baseline
        m0 = env.eval_exact(words_cur, edges_list, torch.tensor(w_cur, device=DEVICE), torch.tensor(W_cur, device=DEVICE))
        print(f"[BASELINE V91] ranks={mixed_ranks(words_cur)} (sum={sum(mixed_ranks(words_cur))}) | {m0}", flush=True)

        # Base V91 wiring spec (10 already wired!)
        base_spec = {
            0: (False, []),
            1: (False, []),
            2: (True, [31]),
            3: (True, [31]),
            4: (True, [31]),
            5: (False, []),
            6: (True, [31]),
            7: (False, []),
            8: (True, [14, 21]),
            9: (True, [31]),
            10: (True, [31]),
            11: (False, []),
            12: (True, [31]),
            13: (True, [14, 21]),
            14: (True, [7, 27]),
        }
        preserved = {2, 3, 4, 6, 8, 9, 10, 12, 13, 14}

        stages = [
            ("V91_11w_k11", {11: (True, [31])}, 500, 2200),
            ("V91_12w_k7",  {7: (True, [31])},  500, 2200),
            ("V91_13w_k5",  {5: (True, [31])},  500, 2200),
            ("V91_14w_k1",  {1: (True, [31])},  600, 2800),
            ("V91_15w_k0",  {0: (True, [31])},  700, 3200),
            ("V91_15x23",   {k: (True, [14, 21]) for k in range(15) if k != 14}, 600, 3200),
            ("V91_15x22",   {k: (True, [14, 21, 3]) for k in range(6, 15)}, 700, 3500),
        ]

        cur_spec = dict(base_spec)
        for name, updates, nr, ns in stages:
            prev_spec = dict(cur_spec)
            prev_preserved = set(preserved)
            for k, val in updates.items():
                if cur_spec.get(k) != val:
                    cur_spec[k] = val
                    prev_preserved.discard(k)  # Newly changed batch gets fresh dither fit!
            z_all = words_to_signed_z(words_cur, par_full)
            out = run_qat_stage(
                env, z_all[N:], z_all[:N], w_cur, W_cur, edges_np, cur_spec,
                tag=name, out_npz=out_dir / f"{name}.npz",
                existing_words_full=words_cur, preserve_batches=prev_preserved,
                n_ramp=nr, n_ste=ns, kappa_D=1e-5, lr_z=0.07, lr_w=1.5e-3,
                target_e2_stop=18.5,
            )
            summary[name] = {k: out[k] for k in ("ranks", "sum_ranks", "pre_refit", "final")}
            (out_dir / "qat_summary.json").write_text(json.dumps(summary, indent=2))
            # Advance warm-start ONLY if this stage stayed healthy (e2 <= 22 mHa)!
            if out["final"]["e2_mha"] <= 22.0:
                words_cur = out["words_all"]
                w_cur = out["w64"]
                W_cur = out["W64"]
                preserved = {k for k, (wb, _) in cur_spec.items() if wb}
            else:
                print(f"  [WARN] {name} had e2={out['final']['e2_mha']:.2f} > 22 mHa; reverting spec & keeping previous warm-start!", flush=True)
                cur_spec = prev_spec
    else:
        d = np.load(args.cont_npz, allow_pickle=False)
        U_c = d["U"].astype(np.float64)
        w_c = d["W"].astype(np.float64)
        W_c = d["H2_I"].astype(np.float64) - w_c.sum(axis=1)
        R, B, C = w_c.shape
        NVEC = N + R * B
        par_full = make_parity_full(NVEC)
        z2_init = backward_givens_z(U_c.reshape(R * B, N), edges_list, par_full[N:])
        # Initial 1-body from exact eigenvectors of h1_prime
        with torch.no_grad():
            u2t = torch.tensor(U_c, dtype=torch.float64, device=DEVICE)
            wt = torch.tensor(w_c, dtype=torch.float64, device=DEVICE)
            Wt = torch.tensor(W_c, dtype=torch.float64, device=DEVICE)
            P = (u2t[:, :, env.pair_rows] * u2t[:, :, env.pair_cols]) * env.pair_scale_64[None, None, :]
            X = torch.einsum("rbm,rbc->rcm", P, wt)
            wx = torch.einsum("rc,rcm->m", Wt, X) / env.pair_scale_64
            wxm = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
            wxm[env.pair_rows, env.pair_cols] = wx; wxm[env.pair_cols, env.pair_rows] = wx
            _, ev1 = torch.linalg.eigh(0.5 * ((env.h1_base - wxm) + (env.h1_base - wxm).T))
            z1_init = backward_givens_z(ev1.T.cpu().numpy(), edges_list, par_full[:N])

        stem = Path(args.cont_npz).stem
        specs = [
            (f"{stem}_free30",  {k: (False, []) for k in range(15)}, 1200, 3000),
            (f"{stem}_10wired", {k: (False, []) if k in (0, 1, 5, 7, 11) else (True, [14, 21] if k in (8, 13, 14) else [31]) for k in range(15)}, 1200, 3500),
            (f"{stem}_14wired", {k: (False, []) if k == 0 else (True, [14, 21] if k in (8, 13, 14) else [31]) for k in range(15)}, 1200, 3500),
            (f"{stem}_15x23",   {k: (True, [14, 21]) for k in range(15)}, 1200, 3800),
        ]
        prev_words = None
        for name, spec, nr, ns in specs:
            z2_in = words_to_signed_z(prev_words[N:], par_full[N:]) if prev_words is not None else z2_init
            z1_in = words_to_signed_z(prev_words[:N], par_full[:N]) if prev_words is not None else z1_init
            out = run_qat_stage(
                env, z2_in, z1_in, w_c, W_c, edges_np, spec,
                tag=name, out_npz=out_dir / f"{name}.npz",
                existing_words_full=prev_words, preserve_batches=None,
                n_ramp=nr, n_ste=ns, kappa_D=1e-5, lr_z=0.08, lr_w=2e-3,
                target_e2_stop=18.5,
            )
            summary[name] = {k: out[k] for k in ("ranks", "sum_ranks", "pre_refit", "final")}
            (out_dir / "qat_summary.json").write_text(json.dumps(summary, indent=2))
            if out["final"]["e2_mha"] <= 21.5:
                prev_words = out["words_all"]
                w_c = out["w64"]
                W_c = out["W64"]

    print("\n================ QAT-STE SUITE COMPLETE ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

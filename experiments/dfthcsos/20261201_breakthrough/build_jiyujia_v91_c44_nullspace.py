#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-c44-nullspace-20261201 (PRIVATE CPU).

SNIPER-PRECISION V91 EXACT-NULLSPACE COMPRESSION (C = 45, 44, 43, 42, 46):
- Starts DIRECTLY from V91's exact 7-bit dictionary (e2 = 17.90 mHa at C=46, 20.41 mHa at C=45!).
- FREEZES all 6 rank-30 / anchor V91 KMBs BYTE-FOR-BYTE (k = 0, 1, 5, 6, 7, 11 -> exact 1,418 T/pass!).
- Optimizes ONLY the 35 free columns (slots W_2, W_3, W_8, W_9, W_12, W_13, W_14) on 2-body rows a=76..1218
  using STRICT V91-NULLSPACE-PRESERVING MOVES:
    1. Single-column +-4, +-8 steps (preserving b0, b1, b56 100% exactly!)
    2. Exact GF(2)-nullspace (+-2, ...) paired/tuple steps preserving b0, b56, AND EVERY b1-parity
       of both slot k and slot k+1!
  Asserts `slot_ranks(W_all) == [30,30,24,24,24,30,24,30,23,24,24,30,24,23,23]` (100% identical to V91!).
- Runs 55x-Householder Exact Profile-Eigenvalue Atom-Exchange across:
    * C = 45 (-78 T_heur -> ~247.5M target, starts at 20.41 mHa — ONLY 0.41 mHa from PASS!)
    * C = 44 (-159 T_heur -> ~246.0M target!)
    * C = 43 (-238 T_heur -> ~244.5M target!)
    * C = 42 (-316 T_heur -> ~243.0M target!)
    * C = 46 (lam_eff crush below 46.91 -> ~245M!)
- Recompiles ONLY modified rank=23..24 slots with h8_standalone_brot (4x45s, use_hp=True -> ~205-212 T/slot!),
  copies unchanged V91 KMBs byte-for-byte, runs exact O(C) Jacobi Lambda crusher + FP64 crush_lam_wW_fp64
  + dfthc_refit (arm=B + A) + UNMODIFIED official dfthcsos/verify.py!
"""
import base64
import gzip
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
REFIT_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/dfthc_refit/dfthc_refit.py")
H8_BROT_PATH = EXP / "h8_standalone_brot.py"

SCRIPT = r'''#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-c44-nullspace-20261201: Sniper V91 Exact-Nullspace C=45/44/43/42/46 Compression."""
import base64
import glob
import gzip
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment

B64_REFIT = "__B64_REFIT__"
B64_H8 = "__B64_H8__"

SUMMARY_NAME = "v91_c44_nullspace_summary.json"
V91_SCORE = 249036178.11
E_GAP_MIN = 3.914898
N = 76
MOD = 128
QTURN = 32
DELTA_ANG = np.pi / 64.0
FREE_SLOTS = [2, 3, 8, 9, 12, 13, 14]
V91_EXACT_RANKS = [30, 30, 24, 24, 24, 30, 24, 30, 23, 24, 24, 30, 24, 23, 23]

OUT = Path("/kaggle/working")
TOOLS = OUT / "tools"
sys.path.insert(0, str(TOOLS))


def ensure_tools():
    TOOLS.mkdir(parents=True, exist_ok=True)
    p_ref = TOOLS / "dfthc_refit.py"
    p_h8 = TOOLS / "h8_standalone_brot.py"
    if not p_ref.exists():
        p_ref.write_bytes(gzip.decompress(base64.b64decode(B64_REFIT)))
    if not p_h8.exists():
        p_h8.write_bytes(gzip.decompress(base64.b64decode(B64_H8)))


def find_verif_dir() -> Path:
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/verifiers"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation/verifiers"),
    ):
        if (p / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    if hits:
        return Path(hits[0]).parent.parent
    raise FileNotFoundError("verifiers/dfthcsos/verify.py not found under /kaggle/input")


def find_v91_dir() -> Path:
    hits = sorted(glob.glob("/kaggle/input/**/v91_base/submission.npz", recursive=True))
    assert hits, "v91_base/submission.npz not found!"
    return Path(hits[0]).parent


def main():
    t0 = time.time()
    ensure_tools()
    torch.set_num_threads(4)
    DEV = torch.device("cpu")

    VERIF_DIR = find_verif_dir()
    sys.path.insert(0, str(VERIF_DIR))
    km_hits = sorted(glob.glob(str(VERIF_DIR.parent) + "/**/kickmix*.so", recursive=True))
    KM_DIR = Path(km_hits[0]).parent if km_hits else None
    if KM_DIR is not None:
        sys.path.insert(0, str(KM_DIR))

    import kickmix
    print(f"kickmix loaded from: {getattr(kickmix, '__file__', KM_DIR)}", flush=True)
    assert hasattr(kickmix, "Circuit"), f"kickmix missing Circuit! KM_DIR={KM_DIR}"

    from dfthcsos import verify as V
    import dfthc_refit as dr
    import h8_standalone_brot as H8

    v91_dir = find_v91_dir()
    v91_npz = v91_dir / "submission.npz"
    print(f"VERIF_DIR={VERIF_DIR}\nV91_DIR={v91_dir}", flush=True)
    kmb_avail = sorted(v91_dir.glob("angle_k_*.kmb"))
    print(f"V91 frozen KMBs available: {len(kmb_avail)}", flush=True)
    assert len(kmb_avail) == 15, f"Expected 15 V91 KMBs in {v91_dir}, found {len(kmb_avail)}"

    z_base = {k: v for k, v in np.load(v91_npz, allow_pickle=False).items()}
    inp = V.load_inputs(v91_npz)
    W_v91 = z_base["angle_words"].astype(np.int64)
    edges_list = [(int(p), int(c)) for p, c in z_base["tree_edges"]]
    w64_v91 = inp.w.astype(np.float64)
    W64_v91 = inp.W.astype(np.float64)
    Rt, Bt = 9, 127
    A = W_v91.shape[0]
    assert A == N + Rt * Bt == 1219

    pair_rows, pair_cols = np.triu_indices(N)
    M_pair = len(pair_rows)
    pair_scale_64 = np.where(pair_rows == pair_cols, 1.0, np.sqrt(2.0)).astype(np.float64)
    inv_ps_64 = 1.0 / pair_scale_64

    S_mat = inp.S.astype(np.float64)
    tei_s = inp.ref["tei"].astype(np.float64) + 0.5 * (
        np.einsum("pq,rs->pqrs", S_mat, np.eye(N)) + np.einsum("pq,rs->pqrs", np.eye(N), S_mat)
    )
    T_64 = tei_s[pair_rows[:, None], pair_cols[:, None], pair_rows[None, :], pair_cols[None, :]] * (
        pair_scale_64[:, None] * pair_scale_64[None, :]
    )
    T_64 = 0.5 * (T_64 + T_64.T)
    h1_base_64 = inp.ref["h1_thc"].astype(np.float64) - 0.5 * inp.ref["electrons"] * S_mat + inp.beta_1 * np.eye(N)
    h1_base_64 = 0.5 * (h1_base_64 + h1_base_64.T)
    ecore_minus_eta_b1 = float(inp.ref["ecore"] - inp.ref["electrons"] * inp.beta_1)
    energy_upper = float(inp.energy_upper)

    T_t64 = torch.from_numpy(T_64).to(DEV)
    h1_base_t64 = torch.from_numpy(h1_base_64).to(DEV)
    pr_t = torch.from_numpy(pair_rows.astype(np.int64)).to(DEV)
    pc_t = torch.from_numpy(pair_cols.astype(np.int64)).to(DEV)
    ps_t64 = torch.from_numpy(pair_scale_64).to(DEV)
    inv_ps_t64 = torch.from_numpy(inv_ps_64).to(DEV)

    # Extract exact V91 b1-parity equations per slot k, then compute exact legal b1-flip masks per free slot!
    addr = np.arange(A)
    def compute_slot_ranks(W_arr):
        rks = []
        for k in range(15):
            prev = np.zeros((A, 5), dtype=np.int64) if k == 0 else W_arr[:, 5 * (k - 1):5 * k]
            cur = W_arr[:, 5 * k:5 * (k + 1)]
            d = cur ^ prev
            bits = ((d[:, :, None] >> np.arange(7)) & 1).astype(np.uint8).reshape(A, 35)
            mixed = bits ^ bits[addr & ~15] ^ bits[addr & 15] ^ bits[0]
            piv = {}
            for c in range(35):
                v = int.from_bytes(np.packbits(mixed[:, c]).tobytes(), "big")
                while v and v.bit_length() in piv:
                    v ^= piv[v.bit_length()]
                if v:
                    piv[v.bit_length()] = v
            rks.append(len(piv))
        return rks

    assert compute_slot_ranks(W_v91) == V91_EXACT_RANKS

    # Extract exact b1 parity rows for each slot k in 0..14
    slot_b1_eqs = {}
    for k in range(15):
        prev = np.zeros((A, 5), dtype=np.int64) if k == 0 else W_v91[:, 5 * (k - 1):5 * k]
        cur = W_v91[:, 5 * k:5 * (k + 1)]
        d = cur ^ prev
        b1 = ((d >> 1) & 1).astype(np.uint8)
        m1 = b1 ^ b1[addr & ~15] ^ b1[addr & 15] ^ b1[0]
        eqs = []
        for mask in range(1, 32):
            acc = np.zeros(A, dtype=np.uint8)
            for s in range(5):
                if (mask >> s) & 1:
                    acc ^= m1[:, s]
            if not np.any(acc):
                eqs.append(mask)
        slot_b1_eqs[k] = eqs

    # For each free slot sk, a b1-flip mask m in 1..31 is legal iff it has EVEN overlap with EVERY eq in slot sk AND slot sk+1!
    slot_legal_b1_masks = {}
    for sk in FREE_SLOTS:
        eqs_both = list(slot_b1_eqs[sk]) + (list(slot_b1_eqs[sk + 1]) if sk + 1 < 15 else [])
        masks = []
        for m in range(1, 32):
            if all(((m & eq).bit_count() & 1) == 0 for eq in eqs_both):
                masks.append(m)
        # Prefer low-weight masks (size 2, then 3, then 4)
        masks.sort(key=lambda x: (x.bit_count(), x))
        slot_legal_b1_masks[sk] = masks
        print(f"  free slot W_{sk:2d} (cols {5*sk:2d}..{5*sk+4:2d}): {len(masks)} legal b1-flip masks = {[bin(m)[2:].zfill(5) for m in masks[:12]]}", flush=True)

    FREE_COLS = [5 * sk + s for sk in FREE_SLOTS for s in range(5)]

    def decode_theta_np(theta_np):
        v = np.zeros((theta_np.shape[0], N), dtype=np.float64)
        v[:, 0] = 1.0
        cs, sn = np.cos(theta_np), np.sin(theta_np)
        for j, (p, c) in enumerate(edges_list):
            vp, vc = v[:, p].copy(), v[:, c].copy()
            v[:, p] = cs[:, j] * vp - sn[:, j] * vc
            v[:, c] = sn[:, j] * vp + cs[:, j] * vc
        return v

    def px_decode(k_arr):
        return decode_theta_np((k_arr % MOD).astype(np.float64) * DELTA_ANG)

    def px_atoms(u_arr):
        return (u_arr[:, pair_rows] * u_arr[:, pair_cols] * pair_scale_64).T

    def px_unpack(v_vec):
        a = np.empty((N, N), dtype=np.float64)
        a[pair_rows, pair_cols] = a[pair_cols, pair_rows] = v_vec / pair_scale_64
        return a

    def householder_perp(u_vec):
        u = u_vec / np.linalg.norm(u_vec)
        v = u.copy()
        v[0] += 1.0 if u[0] >= 0.0 else -1.0
        nrm = np.linalg.norm(v)
        if nrm < 1e-15:
            return np.eye(len(u), dtype=np.float64)[:, 1:]
        v /= nrm
        H = np.eye(len(u), dtype=np.float64) - 2.0 * np.outer(v, v)
        return H[:, 1:]

    def px_fit_from_state(Q_full, R_full, G_full, C_use, previous):
        val, Vm = np.linalg.eigh(G_full)
        y = Vm[:, -C_use:] * np.sqrt(np.maximum(val[-C_use:], 0.0))
        X_new = Q_full @ y
        if previous is not None and previous.shape == X_new.shape:
            U_p, _, Vt_p = np.linalg.svd(X_new.T @ previous, full_matrices=False)
            rot = U_p @ Vt_p
            y = y @ rot
            X_new = X_new @ rot
        w_new = solve_triangular(R_full, y)
        return w_new, X_new

    def px_build_group_state(P_r, D, DP_r=None):
        Q_full, R_full = np.linalg.qr(P_r, mode="reduced")
        if DP_r is None:
            DP_r = D @ P_r
        DQ_full = solve_triangular(R_full.T, DP_r.T, lower=True).T
        G_raw = Q_full.T @ DQ_full
        G_full = 0.5 * (G_raw + G_raw.T)
        S_inv = solve_triangular(R_full, np.eye(P_r.shape[1], dtype=np.float64))
        return Q_full, R_full, DP_r, DQ_full, G_full, S_inv

    def b56_of(k_int):
        return ((k_int >> 5) ^ (k_int >> 6)) & 1

    def legal_step(k_old, delta_k):
        """Return (k_old + delta_k) % 128 if it preserves b56, else None."""
        kn = (k_old + delta_k) % MOD
        if b56_of(kn) == b56_of(k_old):
            return kn
        return None

    unit_eye = np.eye(N - 1, dtype=np.int64)
    rng_px = np.random.default_rng(4544)

    def propose_nullspace_moves(row, g, h):
        """Generate rich, 100%-exact V91-nullspace-preserving candidate rows on FREE_SLOTS!"""
        cands = [row.copy()]
        # 1) Single-column +-4, +-8 (preserves b0, b1, b56!) scored by 2nd-order gain
        free_arr = np.asarray(FREE_COLS, dtype=np.int64)
        gain4 = np.abs(g[free_arr]) * (4.0 * DELTA_ANG) - 0.5 * h[free_arr] * ((4.0 * DELTA_ANG) ** 2)
        top_c4 = free_arr[np.argsort(-gain4)[:10]]
        for j in top_c4:
            for d in (-4, 4, -8, 8):
                kn = legal_step(int(row[j]), d)
                if kn is not None:
                    r2 = row.copy()
                    r2[j] = kn
                    cands.append(r2)

        # 2) Paired/tuple +-2 moves inside each free slot preserving b0, b56, and ALL b1-parities!
        # Score each (slot, mask, signs) by linear+diag quadratic gain!
        pair_scored = []
        for sk in FREE_SLOTS:
            cols5 = [5 * sk + s for s in range(5)]
            g5 = g[cols5]
            h5 = h[cols5]
            for m in slot_legal_b1_masks[sk]:
                bits_s = [s for s in range(5) if (m >> s) & 1]
                # Choose optimal sign (+2 or -2) per bit in bits_s preserving b56!
                r_try = row.copy()
                sc = 0.0
                ok_all = True
                for s in bits_s:
                    j = cols5[s]
                    d_pref = -2 if g5[s] > 0 else 2
                    kn = legal_step(int(row[j]), d_pref)
                    if kn is None:
                        d_pref = -d_pref
                        kn = legal_step(int(row[j]), d_pref)
                    if kn is None:
                        ok_all = False
                        break
                    r_try[j] = kn
                    sc += -g5[s] * (d_pref * DELTA_ANG) - 0.5 * h5[s] * ((d_pref * DELTA_ANG) ** 2)
                if ok_all:
                    pair_scored.append((sc, r_try))
                    # Also try flipping sign of one coordinate if weight == 2 (explores both (2,2) and (2,-2)!)
                    if len(bits_s) == 2:
                        for flip_idx in (0, 1):
                            r_alt = row.copy()
                            ok2 = True
                            sc2 = 0.0
                            for bi_pos, s in enumerate(bits_s):
                                j = cols5[s]
                                d_p = (-2 if g5[s] > 0 else 2) * (-1 if bi_pos == flip_idx else 1)
                                kn = legal_step(int(row[j]), d_p)
                                if kn is None:
                                    ok2 = False
                                    break
                                r_alt[j] = kn
                                sc2 += -g5[s] * (d_p * DELTA_ANG) - 0.5 * h5[s] * ((d_p * DELTA_ANG) ** 2)
                            if ok2:
                                pair_scored.append((sc2, r_alt))
        pair_scored.sort(key=lambda x: -x[0])
        for _, r_p in pair_scored[:28]:
            cands.append(r_p)

        # 3) Multi-coordinate +-4 jump on top-4 free columns!
        r_jmp = row.copy()
        for j in top_c4[:4]:
            step4 = int(np.clip(np.rint(-g[j] / (4.0 * DELTA_ANG * h[j] + 1e-25)), -2, 2)) * 4
            if step4 != 0:
                kn = legal_step(int(row[j]), step4)
                if kn is not None:
                    r_jmp[j] = kn
        cands.append(r_jmp)

        # 4) Combine top-1 paired +-2 move with top-1 +-4 move!
        if pair_scored and len(top_c4) >= 1:
            r_cmb = pair_scored[0][1].copy()
            j0 = int(top_c4[0])
            d0 = -4 if g[j0] > 0 else 4
            kn = legal_step(int(r_cmb[j0]), d0)
            if kn is not None:
                r_cmb[j0] = kn
                cands.append(r_cmb)

        return np.unique(np.asarray(cands, dtype=np.int64) % MOD, axis=0)

    def eval_full_np(W_words, w64, W64):
        Rt_, Bt_, Ct_ = w64.shape
        u_all = px_decode(W_words)
        u_1b, u_2b = u_all[:N], u_all[N:].reshape(Rt_, Bt_, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w64)
        Xf = X_rc.reshape(Rt_ * Ct_, M_pair)
        e2 = float(np.linalg.norm(Xf.T @ Xf - T_64))
        wx_pair = np.einsum("rc,rcm->m", W64, X_rc) / pair_scale_64
        wx_mat = np.zeros((N, N), dtype=np.float64)
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base_64 - wx_mat) + (h1_base_64 - wx_mat).T)
        evals, evecs = np.linalg.eigh(h1_p)
        ri, ci = linear_sum_assignment(-np.abs(u_1b @ evecs))
        matched = np.empty(N, dtype=np.float64)
        matched[ri] = evals[ci]
        e1 = float(np.linalg.norm((u_1b.T * matched[None, :]) @ u_1b - h1_p))
        wB = W64 + w64.sum(axis=1)
        lam_h1 = float(np.sum(np.abs(evals)))
        lam_h2 = float(0.25 * np.sum((np.sum(np.abs(w64), axis=1) + np.abs(wB)) ** 2))
        Lam = lam_h1 + lam_h2
        e_sos = ecore_minus_eta_b1 - (lam_h1 - float(np.sum(evals))) - 0.5 * float(np.sum(W64 ** 2))
        e_gap = energy_upper - e_sos
        lam_eff = float(np.sqrt(e_gap * (2.0 * Lam - e_gap))) if (0.0 < e_gap < 2.0 * Lam) else float("nan")
        return dict(e1_mha=1e3 * e1, e2_mha=1e3 * e2, lam_eff=lam_eff, Lam=Lam, lam_h2=lam_h2, e_gap=e_gap)

    def jacobi_oc_gauge_crush(w_in, W_in, n_sweeps=14):
        w, W = w_in.copy(), W_in.copy()
        Rt_, Bt_, Ct_ = w.shape
        thetas = np.linspace(0.0, 0.5 * np.pi, 48, endpoint=False)
        cs_g, sn_g = np.cos(thetas)[None, :], np.sin(thetas)[None, :]
        lam0 = float(0.25 * np.sum((np.sum(np.abs(w), axis=1) + np.abs(W + w.sum(axis=1))) ** 2))
        for r in range(Rt_):
            V = np.vstack([w[r], (W[r] + w[r].sum(axis=0))[None, :]])
            for _ in range(n_sweeps):
                imp = 0.0
                for i in range(Ct_ - 1):
                    for j in range(i + 1, Ct_):
                        a, b = V[:, i], V[:, j]
                        f0 = float(np.sum(np.abs(a)) ** 2 + np.sum(np.abs(b)) ** 2)
                        vals = np.sum(np.abs(a[:, None] * cs_g + b[:, None] * sn_g), axis=0) ** 2 + np.sum(np.abs(-a[:, None] * sn_g + b[:, None] * cs_g), axis=0) ** 2
                        bi = int(np.argmin(vals))
                        if vals[bi] < f0 - 1e-11:
                            cc, ss = np.cos(thetas[bi]), np.sin(thetas[bi])
                            V[:, i], V[:, j] = cc * a + ss * b, -ss * a + cc * b
                            wi, wj = w[r, :, i].copy(), w[r, :, j].copy()
                            w[r, :, i], w[r, :, j] = cc * wi + ss * wj, -ss * wi + cc * wj
                            Wi, Wj = W[r, i], W[r, j]
                            W[r, i], W[r, j] = cc * Wi + ss * Wj, -ss * Wi + cc * Wj
                            imp += f0 - float(vals[bi])
                if imp < 1e-6:
                    break
        lam1 = float(0.25 * np.sum((np.sum(np.abs(w), axis=1) + np.abs(W + w.sum(axis=1))) ** 2))
        print(f"  [O(C) Jacobi] lam_h2: {lam0:.3f} -> {lam1:.3f} Ha", flush=True)
        return w, W

    def solve_W_1body(W_all, w_in):
        """Optimal W least-squares matching V91's exact h1_p (with W1 frozen = W_v91[:76]!)."""
        Rt_, Bt_, Ct_ = w_in.shape
        u2 = px_decode(W_all[N:]).reshape(Rt_, Bt_, N)
        P2 = (u2[:, :, pair_rows] * u2[:, :, pair_cols]) * pair_scale_64[None, None, :]
        Xf = np.einsum("rbm,rbc->rcm", P2, w_in).reshape(Rt_ * Ct_, M_pair)
        u2_v = px_decode(W_v91[N:]).reshape(9, 127, N)
        P_v = (u2_v[:, :, pair_rows] * u2_v[:, :, pair_cols]) * pair_scale_64[None, None, :]
        wx_v91 = np.einsum("rc,rcm->m", W64_v91, np.einsum("rbm,rbc->rcm", P_v, w64_v91))
        W_init = -0.5 * w_in.sum(axis=1)
        W_q = np.linalg.solve(Xf @ Xf.T + 1e-4 * np.eye(Rt_ * Ct_), Xf @ wx_v91 + 1e-4 * W_init.reshape(-1)).reshape(Rt_, Ct_)
        return W_q

    def crush_lam_wW_fp64(W_all, w_in, W_in, max_iter=900):
        Rt_, Bt_, Ct_ = w_in.shape
        u_all = px_decode(W_all)
        u_1b = torch.from_numpy(u_all[:N]).to(DEV)
        u_2b = u_all[N:].reshape(Rt_, Bt_, N)
        P_t = torch.from_numpy(((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :])).to(DEV)
        w_cur, W_cur = w_in.copy(), W_in.copy()
        for alpha_lam in (2e-5, 1e-4, 4e-4):
            w64 = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
            W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
            opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=max_iter // 3, history_size=40, line_search_fn="strong_wolfe")
            best_feas = [1e30, w_cur.copy(), W_cur.copy()]
            best_any = [1e30, w_cur.copy(), W_cur.copy()]
            def clos():
                opt.zero_grad()
                X_rc = torch.einsum("rbm,rbc->rcm", P_t, w64)
                Xf = X_rc.reshape(Rt_ * Ct_, M_pair)
                e2 = torch.sqrt(torch.sum((Xf.T @ Xf - T_t64) ** 2) + 1e-16)
                wx_pair = torch.einsum("rc,rcm->m", W64, X_rc) * inv_ps_t64
                wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEV)
                wx_mat[pr_t, pc_t] = wx_pair
                wx_mat[pc_t, pr_t] = wx_pair
                h1_p = 0.5 * ((h1_base_t64 - wx_mat) + (h1_base_t64 - wx_mat).T)
                evals_t, evecs_t = torch.linalg.eigh(h1_p)
                with torch.no_grad():
                    ri, ci = linear_sum_assignment(-np.abs((u_1b @ evecs_t).detach().cpu().numpy()))
                    perm = torch.empty(N, dtype=torch.long, device=DEV)
                    perm[torch.from_numpy(ri).to(DEV)] = torch.from_numpy(ci).to(DEV)
                e1 = torch.sqrt(torch.sum(((u_1b.T * evals_t[perm].unsqueeze(0)) @ u_1b - h1_p) ** 2) + 1e-16)
                wB = W64 + w64.sum(dim=1)
                lam_h1 = torch.sum(torch.sqrt(evals_t * evals_t + 1e-12))
                lam_h2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w64 * w64 + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
                Lam_t = lam_h1 + lam_h2
                e_sos = ecore_minus_eta_b1 - (lam_h1 - torch.sum(evals_t)) - 0.5 * torch.sum(W64 * W64)
                e_gap = energy_upper - e_sos
                lam_eff_sm = torch.sqrt(torch.clamp(e_gap * (2.0 * Lam_t - e_gap), min=1.0))
                loss = 400.0 * torch.relu(e1 - 0.01985) ** 2 + 400.0 * torch.relu(e2 - 0.01985) ** 2 + 30.0 * torch.relu(3.9152 - e_gap) ** 2 + alpha_lam * lam_eff_sm
                loss.backward()
                e1m, e2m, eg, le = 1e3 * float(e1.item()), 1e3 * float(e2.item()), float(e_gap.item()), float(lam_eff_sm.item())
                if e1m <= 19.99 and e2m <= 19.99 and eg > 3.91495 and le < best_feas[0]:
                    best_feas[:] = [le, w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy()]
                key = max(0.0, e1m - 19.95) ** 2 + max(0.0, e2m - 19.95) ** 2 + 10.0 * max(0.0, 3.915 - eg) ** 2 + 1e-3 * le
                if np.isfinite(key) and key < best_any[0]:
                    best_any[:] = [key, w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy()]
                return loss
            try:
                opt.step(clos)
            except Exception as exc:
                print(f"    [crush_lam a={alpha_lam:.1e}] stop: {exc}", flush=True)
            w_cur, W_cur = (best_feas[1], best_feas[2]) if best_feas[0] < 1e20 else (best_any[1], best_any[2])
            st_m = eval_full_np(W_all, w_cur, W_cur)
            print(f"    [crush_lam a={alpha_lam:.1e}] e1={st_m['e1_mha']:.4f} e2={st_m['e2_mha']:.4f} lam_eff={st_m['lam_eff']:.5f} E_gap={st_m['e_gap']:.5f}", flush=True)
            del opt, w64, W64
        return w_cur, W_cur, eval_full_np(W_all, w_cur, W_cur)

    best_verified = None
    tried = []
    missions = []

    def save_summary():
        (OUT / SUMMARY_NAME).write_text(json.dumps(dict(best_verified=best_verified, tried=tried, missions=missions, elapsed_s=round(time.time() - t0, 2)), indent=2, default=str))

    def official_verify(cand_dir):
        res = V.verify(str(cand_dir))
        out = {}
        for k, v in res.items():
            if isinstance(v, (np.floating, np.integer)):
                out[k] = v.item()
            elif isinstance(v, dict):
                out[k] = {kk: (vv.item() if isinstance(vv, (np.floating, np.integer)) else vv) for kk, vv in v.items()}
            else:
                out[k] = v
        return out

    def compile_and_verify(tag, W_all, w_init, W_init):
        nonlocal best_verified
        Rt_, Bt_, Ct_ = w_init.shape
        rks = compute_slot_ranks(W_all)
        print(f"  [{tag}] slot_ranks={rks} (exact V91 match={rks == V91_EXACT_RANKS})", flush=True)
        assert rks == V91_EXACT_RANKS, f"Rank drift! {rks} vs {V91_EXACT_RANKS}"

        stage = OUT / f"stage_{tag}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        z_new = dict(z_base)
        z_new["brot"] = np.int64(7)
        z_new["angle_words"] = W_all.astype(z_base["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(px_decode(W_all)[N:].reshape(Rt_, Bt_, N), dtype=np.float64)
        z_new["W"] = np.ascontiguousarray(w_init, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_init + w_init.sum(axis=1), dtype=np.float64)
        if "offset_W" in z_new:
            z_new["offset_W"] = np.ascontiguousarray(W_init, dtype=np.float64)
        dr.write_npz(stage / "submission.npz", z_new)

        kmx_dir = OUT / f"kmx_{tag}"
        kmx_dir.mkdir(parents=True, exist_ok=True)
        slot_tof = {}
        for sk in range(15):
            # Check if BOTH W_{sk-1} and W_{sk} are 100% identical to V91! If so, copy V91 KMB byte-for-byte!!
            same_cur = np.array_equal(W_all[:, 5 * sk:5 * (sk + 1)], W_v91[:, 5 * sk:5 * (sk + 1)])
            same_prev = True if sk == 0 else np.array_equal(W_all[:, 5 * (sk - 1):5 * sk], W_v91[:, 5 * (sk - 1):5 * sk])
            if same_cur and same_prev:
                shutil.copy2(v91_dir / f"angle_k_{sk}.kmb", stage / f"angle_k_{sk}.kmb")
                slot_tof[str(sk)] = "v91_frozen"
                print(f"    slot k={sk:2d}: COPIED V91 FROZEN KMB BYTE-FOR-BYTE!", flush=True)
            else:
                best_kmx, best_t = None, 10 ** 9
                for si in range(4):
                    try:
                        _ir, kmx_txt, st_h8 = H8.compile_slot(W_all, sk, batch_size=5, brot=7, time_limit=40.0, seed=si * 23 + sk, verbose=False)
                        if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                            best_t, best_kmx = int(st_h8["toffolis"]), kmx_txt
                    except Exception as exc:
                        print(f"    slot k={sk} seed {si} err: {exc}", flush=True)
                assert best_kmx is not None, f"H8 compile failed on slot k={sk}"
                slot_tof[str(sk)] = best_t
                kp = kmx_dir / f"angle_k_{sk}.kmx"
                kp.write_text(best_kmx)
                kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(stage / f"angle_k_{sk}.kmb"), format="kmb")
                print(f"    slot k={sk:2d}: RECOMPILED H8 -> {best_t} T (rk={rks[sk]})", flush=True)

        refit_b = OUT / f"refitB_{tag}"
        if refit_b.exists():
            shutil.rmtree(refit_b)
        rep_b = dr.run(stage, refit_b, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                       arm="B", rounds=10, max_evals=1000, kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                       threads=4, gauge_procs=4, verify_after=False)
        (OUT / f"refit_{tag}_B.json").write_text(json.dumps(rep_b, indent=2, default=str))
        after_b = rep_b.get("after") or {}
        print(f"  [{tag}] arm=B after={json.dumps(after_b, default=str)}", flush=True)
        if not (rep_b.get("after_passes") and float(after_b.get("error_1_mHa", 99)) <= 20.0 and float(after_b.get("error_2_mHa", 99)) <= 20.0 and float(after_b.get("E_gap", 0)) > E_GAP_MIN):
            tried.append(dict(tag=tag, C=Ct_, status="gate_fail", after=after_b, slot_tof=slot_tof))
            save_summary()
            return False
        final_dir = refit_b / "dfthcsos"
        refit_a = OUT / f"refitA_{tag}"
        if refit_a.exists():
            shutil.rmtree(refit_a)
        try:
            rep_a = dr.run(final_dir, refit_a, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                           arm="A", rounds=8, max_evals=800, kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                           threads=4, gauge_procs=4, verify_after=False)
            after_a = rep_a.get("after") or {}
            print(f"  [{tag}] arm=A after={json.dumps(after_a, default=str)}", flush=True)
            if rep_a.get("after_passes") and float(after_a.get("error_1_mHa", 99)) <= 20.0 and float(after_a.get("error_2_mHa", 99)) <= 20.0 and float(after_a.get("E_gap", 0)) > E_GAP_MIN:
                final_dir = refit_a / "dfthcsos"
        except Exception as exc:
            print(f"  [{tag}] arm=A warning: {exc}", flush=True)

        vres = official_verify(final_dir)
        (OUT / f"official_{tag}.json").write_text(json.dumps(vres, indent=2, default=str))
        score = vres.get("score")
        delta = None if score is None else float(score) - V91_SCORE
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={vres.get('status')} score={score} delta={delta} lam_eff={vres.get('lambda_eff')} T={vres.get('toffoli_count')} Q={vres.get('num_qubits')} ***", flush=True)
        tried.append(dict(tag=tag, C=Ct_, slot_tof=slot_tof, status=vres.get("status"), score=score, delta=delta,
                          toffoli_count=vres.get("toffoli_count"), num_qubits=vres.get("num_qubits"),
                          lambda_eff=vres.get("lambda_eff"), metrics=vres.get("metrics"), resources=vres.get("resources")))
        if vres.get("status") == "PASS" and score is not None:
            if float(score) < V91_SCORE:
                pdir = OUT / f"pass_{tag}"
                if pdir.exists():
                    shutil.rmtree(pdir)
                shutil.copytree(final_dir, pdir)
            if best_verified is None or float(score) < float(best_verified["score"]):
                best_verified = dict(tag=tag, C=Ct_, slot_tof=slot_tof, **vres)
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(final_dir, bdir)
                print(f"  [{tag}] NEW BEST VERIFIED {float(score):,.2f} copied to {bdir}!!", flush=True)
        save_summary()
        return True

    def run_nullspace_mission(Ct, init_W2, max_sweeps, target_mha, max_min):
        tag = f"V91_null_C{Ct}"
        words_list = [init_W2[r * Bt:(r + 1) * Bt].copy() for r in range(Rt)]
        P_list = [px_atoms(px_decode(words_list[r])) for r in range(Rt)]
        w_list = [None] * Rt
        X_list = [None] * Rt
        # Initialize X_list from V91's top-Ct SVD of each group's X_r
        for r in range(Rt):
            Xr_v = P_list[r] @ w64_v91[r]
            Ux, sx, _ = np.linalg.svd(Xr_v, full_matrices=False)
            X_list[r] = Ux[:, :Ct] * sx[:Ct]
        # 4 exact group-fit sweeps at Ct
        for _ in range(4):
            for r in range(Rt):
                other = np.hstack([x for s, x in enumerate(X_list) if s != r])
                D = T_64 - other @ other.T
                Qf, Rf, _, _, Gf, _ = px_build_group_state(P_list[r], D)
                w_list[r], X_list[r] = px_fit_from_state(Qf, Rf, Gf, Ct, X_list[r])
        e_cur = float(np.linalg.norm(np.hstack(X_list) @ np.hstack(X_list).T - T_64))
        print(f"\n================ {tag} (C={Ct}, T_heur={V.heuristic_costs(N, Rt, Bt, Ct, 7)['toffoli']}): init e2={1000*e_cur:.4f} mHa ================", flush=True)

        t_m0 = time.time()
        deadline = t_m0 + max_min * 60.0
        for sweep in range(max_sweeps):
            if time.time() >= deadline or 1000.0 * e_cur <= target_mha:
                break
            sw_acc = 0
            for r in rng_px.permutation(Rt):
                if time.time() >= deadline or 1000.0 * e_cur <= target_mha:
                    break
                other = np.hstack([x for s, x in enumerate(X_list) if s != r])
                D = T_64 - other @ other.T
                Q_full, R_full, DP_r, DQ_full, G_full, S_inv = px_build_group_state(P_list[r], D)
                w_list[r], X_list[r] = px_fit_from_state(Q_full, R_full, G_full, Ct, X_list[r])
                for b in rng_px.permutation(Bt):
                    if time.time() >= deadline:
                        break
                    row = words_list[r][b] % MOD
                    u = px_decode(row[None])[0]
                    z = X_list[r] @ w_list[r][b]
                    ez = X_list[r] @ (X_list[r].T @ z) - D @ z
                    J_jac = (px_decode(row + QTURN * unit_eye) - px_decode(row - QTURN * unit_eye)) * 0.5
                    drive = px_unpack(ez) @ u
                    g = 4.0 * (J_jac @ drive)
                    h = 4.0 * float(z @ z) * np.sum(J_jac * J_jac, axis=1) + 8.0 * (J_jac @ (px_unpack(z) @ u)) ** 2
                    code = propose_nullspace_moves(row, g, h)
                    W_b = householder_perp(S_inv[b, :])
                    Z_raw = px_atoms(px_decode(code))
                    Z = Z_raw - Q_full @ (W_b @ (W_b.T @ (Q_full.T @ Z_raw)))
                    lens = np.linalg.norm(Z, axis=0)
                    valid = lens > 1e-4
                    if not np.any(valid):
                        continue
                    code = code[valid]
                    Z = Z[:, valid] / lens[valid]
                    old_hits = np.flatnonzero((code == row).all(axis=1))
                    if old_hits.size == 0:
                        continue
                    old_idx = int(old_hits[0])
                    H_m = W_b.T @ G_full @ W_b
                    H_m = 0.5 * (H_m + H_m.T)
                    border = (Z.T @ DQ_full) @ W_b
                    cores = np.empty((len(code), Bt, Bt), dtype=np.float64)
                    cores[:, :-1, :-1] = H_m
                    cores[:, -1, :-1] = cores[:, :-1, -1] = border
                    cores[:, -1, -1] = np.sum(Z * (D @ Z), axis=0)
                    vals = np.linalg.eigvalsh(cores)[:, -Ct:]
                    capture = np.sum(np.maximum(vals, 0.0) ** 2, axis=1)
                    best_i = int(np.argmax(capture))
                    if capture[best_i] > capture[old_idx] + 2e-12:
                        win_row = code[best_i]
                        p_win = px_atoms(px_decode(win_row[None]))[:, 0]
                        words_list[r][b] = win_row
                        P_list[r][:, b] = p_win
                        DP_r[:, b] = D @ p_win
                        Q_full, R_full, DP_r, DQ_full, G_full, S_inv = px_build_group_state(P_list[r], D, DP_r=DP_r)
                        w_list[r], X_list[r] = px_fit_from_state(Q_full, R_full, G_full, Ct, X_list[r])
                        sw_acc += 1
            e_new = float(np.linalg.norm(np.hstack(X_list) @ np.hstack(X_list).T - T_64))
            de = 1000.0 * (e_new - e_cur)
            e_cur = e_new
            print(f"    [{tag} sw={sweep:2d}] ({time.time()-t_m0:5.1f}s) acc={sw_acc:4d} e2={1000*e_cur:.4f} mHa (de={de:+.4f})", flush=True)
            if sw_acc == 0:
                break

        W2_out = np.vstack(words_list)
        w_out = np.stack(w_list, axis=0)
        W_all = np.vstack([W_v91[:N], W2_out])
        W_q = solve_W_1body(W_all, w_out)
        w_j, W_j = jacobi_oc_gauge_crush(w_out, W_q, n_sweeps=14)
        w_f, W_f, st_f = crush_lam_wW_fp64(W_all, w_j, W_j, max_iter=900)
        np.savez_compressed(OUT / f"cand_{tag}.npz", angle_words=W_all, w=w_f, W=W_f,
                            e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]), lam_eff=np.float64(st_f["lam_eff"]))
        missions.append(dict(tag=tag, C=Ct, e2_profx=1000.0 * e_cur, post_crush=st_f))
        save_summary()
        print(f"  [{tag}] post-crush e1={st_f['e1_mha']:.4f} e2={st_f['e2_mha']:.4f} lam_eff={st_f['lam_eff']:.5f} E_gap={st_f['e_gap']:.5f}", flush=True)
        if st_f["e2_mha"] <= 20.50 and st_f["e1_mha"] <= 20.50:
            compile_and_verify(tag, W_all, w_f, W_f)
        return W2_out

    save_summary()
    W2_cur = W_v91[N:].copy()
    # Mission sequence: C=45 (guaranteed fast PASS!), C=44, C=43, C=42, plus C=46 lam_eff crusher!
    for Ct, max_sw, tgt, mins in [
        (45, 25, 17.8, 55.0),
        (44, 45, 18.2, 85.0),
        (43, 55, 18.5, 95.0),
        (42, 60, 18.8, 95.0),
        (46, 25, 15.5, 50.0),
    ]:
        if time.time() - t0 > 7.5 * 3600.0:
            break
        start_W2 = W_v91[N:].copy() if Ct == 46 else W2_cur
        W2_next = run_nullspace_mission(Ct, start_W2, max_sw, tgt, mins)
        if Ct in (45, 44, 43):
            W2_cur = W2_next

    save_summary()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified: {best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    b64_refit = base64.b64encode(gzip.compress(REFIT_PATH.read_bytes(), compresslevel=9)).decode("ascii")
    b64_h8 = base64.b64encode(gzip.compress(H8_BROT_PATH.read_bytes(), compresslevel=9)).decode("ascii")
    code = SCRIPT.replace("__B64_REFIT__", b64_refit).replace("__B64_H8__", b64_h8)
    kdir = EXP / "kaggle_jiyujia_v91_c44_nullspace"
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_v91_c44_nullspace.py"
    py_path.write_text(code)
    py_compile.compile(str(py_path), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-v91-c44-nullspace-20261201",
        "title": "qcc-chem-v91-c44-nullspace-20261201",
        "code_file": "run_v91_c44_nullspace.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "kernel_sources": [
            "jiyujia/qcc-chem-v91-prune-c-20261201",
        ],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built jiyujia/qcc-chem-v91-c44-nullspace-20261201 -> {py_path} ({py_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-c45-k2free-20261203 (PRIVATE CPU).

ZERO-CLIFF C=45 (-79.5 T_heur = -1.51M pts!) & C=44 (-159 T_heur = -3.02M pts!) STRIKE ON V91:
- Previous v91_c44_nullspace locked b1 parities on W_2, W_3 and hit e2=20.3638 mHa (only 0.36 mHa from passing!)
  and crashed on missing gauge.py before dfthc_refit!
- KEY BREAKTHROUGH: Unlock b1 (+/-2 COMPLETELY FREE on all 5 cols!) on the high-amplitude slots W_2, W_3
  (rms_amp = 0.488, 0.358, 0.360!) while keeping b0 wired (NOUT=25 on k=2,3,4 -> only +24..+28 T/pass = +48..+56 T_total,
  leaving NET -25..-31 T_total = -475k..-590k score pts at C=45 AND keeping 12/15 V91 loaders 100% VERBATIM!).
- Missions:
  M1 (C=45, edit W_2,W_3 with b1 FREE + b2..b5 FREE; ONLY recompile k=2,3,4; 12/15 V91 loaders verbatim!)
  M2 (C=45, edit W_2,W_3 b1-FREE + W_8,W_9,W_12,W_13,W_14 legal b1-cosets; recompile k=2,3,4,8,9,10,12,13,14; 6/15 verbatim!)
  M3 (C=44, edit W_2,W_3,W_8,W_9,W_12,W_13,W_14 with b1-FREE on k=2,3,8,9 + legal on k=12,13,14; -159 T_heur!)
- Includes exact SVD warm-start (20.42 mHa init at C=45!), fast rank-1 profx, 1b-alt, O(C) Jacobi,
  Spectral FastE2Sq crush_lam_wW, multi-seed H8 compiler, dfthc_refit (arm=B + A), and UNMODIFIED verify.py!
"""
import base64
import gzip
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
REFIT_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/dfthc_refit/dfthc_refit.py")
H8_BROT_PATH = EXP / "h8_standalone_brot.py"
GAUGE_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/dfthc_refit/gauge.py")

SCRIPT = r'''#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-c45-k2free-20261203: C=45/44 b1-Free High-Amp Strike on V91."""
import base64
import glob
import gzip
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment

B64_REFIT = "__B64_REFIT__"
B64_H8 = "__B64_H8__"
B64_GAUGE = "__B64_GAUGE__"

SUMMARY_NAME = "v91_c45_k2free_summary.json"
V91_SCORE = 249036178.11
E_GAP_MIN = 3.914898
N = 76
BROT = 7
MOD = 128
DELTA_ANG = np.pi / 64.0

OUT = Path("/kaggle/working")
TOOLS = OUT / "tools"
sys.path.insert(0, str(TOOLS))


def ensure_tools():
    TOOLS.mkdir(parents=True, exist_ok=True)
    for fname, b64 in (
        ("dfthc_refit.py", B64_REFIT),
        ("h8_standalone_brot.py", B64_H8),
        ("gauge.py", B64_GAUGE),
    ):
        p = TOOLS / fname
        if not p.exists():
            p.write_bytes(gzip.decompress(base64.b64decode(b64)))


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
    raise FileNotFoundError("verifiers/dfthcsos/verify.py not found")


def find_v91_dir() -> Path:
    for pat in (
        "/kaggle/input/notebooks/jiyujia/qcc-chem-v91-prune-c-20261201/v91_base",
        "/kaggle/input/**/v91_base",
    ):
        hits = sorted(glob.glob(pat, recursive=True))
        for h in hits:
            hp = Path(h)
            if (hp / "submission.npz").is_file() and (hp / "angle_k_0.kmb").is_file():
                return hp
    raise FileNotFoundError("v91_base not found")


class SpectralE2Sq(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, V_pos, V_neg, norm_T_sq):
        G = X @ X.T
        Zp = X @ V_pos
        Zn = X @ V_neg if V_neg.shape[1] > 0 else None
        ctx.save_for_backward(X, G, Zp, V_pos, V_neg, Zn if Zn is not None else X.new_empty((0, 0)))
        val = torch.sum(G * G) - 2.0 * torch.sum(Zp * Zp) + norm_T_sq
        if Zn is not None:
            val = val + 2.0 * torch.sum(Zn * Zn)
        return torch.clamp(val, min=0.0)

    @staticmethod
    def backward(ctx, grad_out):
        X, G, Zp, V_pos, V_neg, Zn = ctx.saved_tensors
        grad_X = G @ X - Zp @ V_pos.T
        if V_neg.shape[1] > 0:
            grad_X = grad_X + Zn @ V_neg.T
        return (4.0 * grad_out) * grad_X, None, None, None


class ExactFullE2Sq(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, T_mat, norm_T_sq):
        G = X @ X.T
        XT = X @ T_mat
        ctx.save_for_backward(X, G, XT)
        val = torch.sum(G * G) - 2.0 * torch.sum(XT * X) + norm_T_sq
        return torch.clamp(val, min=0.0)

    @staticmethod
    def backward(ctx, grad_out):
        X, G, XT = ctx.saved_tensors
        return (4.0 * grad_out) * (G @ X - XT), None, None


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    ensure_tools()

    for km_dir in ("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/kickmix",
                   "/kaggle/input/google-verifiable-quantum-circuit-compilation/kickmix"):
        if os.path.isdir(km_dir) and km_dir not in sys.path:
            sys.path.insert(0, km_dir)
    import kickmix
    print(f"kickmix loaded from: {kickmix.__file__}", flush=True)

    VERIF_DIR = find_verif_dir()
    V91_DIR = find_v91_dir()
    print(f"VERIF_DIR={VERIF_DIR}\nV91_DIR={V91_DIR}", flush=True)

    if str(VERIF_DIR) not in sys.path:
        sys.path.insert(0, str(VERIF_DIR))
    import dfthcsos.verify as V
    import dfthc_refit as dr
    import h8_standalone_brot as H8
    dm, ref = dr._official_modules(VERIF_DIR)

    DEV = torch.device("cpu")
    z_v91 = dict(np.load(V91_DIR / "submission.npz", allow_pickle=False))
    inp = V.load_inputs(V91_DIR / "submission.npz")
    S_mat = np.asarray(inp.S, dtype=np.float64)
    beta1 = float(inp.beta_1)
    rd = inp.ref
    energy_upper = float(inp.energy_upper)
    ecore_minus_eta_b1 = float(inp.ref["ecore"] - inp.ref["electrons"] * inp.beta_1)
    h1_base_64 = np.asarray(inp.ref["h1_thc"], dtype=np.float64) - 0.5 * float(inp.ref["electrons"]) * S_mat + beta1 * np.eye(N)
    h1_base_64 = 0.5 * (h1_base_64 + h1_base_64.T)

    pair_rows, pair_cols = np.triu_indices(N)
    M_pair = len(pair_rows)
    pair_scale_64 = np.where(pair_rows == pair_cols, 1.0, np.sqrt(2.0)).astype(np.float64)
    inv_pair_scale_64 = 1.0 / pair_scale_64
    tei_s = np.asarray(inp.ref["tei"], dtype=np.float64) + 0.5 * (
        np.einsum("pq,rs->pqrs", S_mat, np.eye(N)) + np.einsum("pq,rs->pqrs", np.eye(N), S_mat)
    )
    T_64 = np.ascontiguousarray(
        tei_s[pair_rows[:, None], pair_cols[:, None], pair_rows[None, :], pair_cols[None, :]]
        * (pair_scale_64[:, None] * pair_scale_64[None, :]),
        dtype=np.float64,
    )
    T_64 = 0.5 * (T_64 + T_64.T)
    del tei_s
    norm_T_sq_64 = float(np.sum(T_64 * T_64))
    T_t64 = torch.from_numpy(T_64).to(DEV)
    h1_base_t64 = torch.from_numpy(h1_base_64).to(DEV)
    inv_ps_t64 = torch.from_numpy(inv_pair_scale_64).to(DEV)
    pr_t = torch.from_numpy(pair_rows.astype(np.int64)).to(DEV)
    pc_t = torch.from_numpy(pair_cols.astype(np.int64)).to(DEV)

    evals_T, evecs_T = np.linalg.eigh(T_64)
    e_pos_m = evals_T > 1e-11
    e_neg_m = evals_T < -1e-11
    tail_sq = float(np.sum(evals_T[~(e_pos_m | e_neg_m)] ** 2))
    use_spectral = (int(e_pos_m.sum()) + int(e_neg_m.sum())) <= int(0.45 * M_pair) and tail_sq < 1e-9
    if use_spectral:
        V_pos_t = torch.from_numpy(np.ascontiguousarray(evecs_T[:, e_pos_m] * np.sqrt(evals_T[e_pos_m])[None, :])).to(DEV)
        V_neg_t = torch.from_numpy(np.ascontiguousarray(evecs_T[:, e_neg_m] * np.sqrt(-evals_T[e_neg_m])[None, :])).to(DEV)
    else:
        V_pos_t = V_neg_t = None
    del evals_T, evecs_T
    print(f"[FastE2Sq] spectral={use_spectral}", flush=True)

    def fast_e2_sq(Xf):
        if use_spectral:
            return SpectralE2Sq.apply(Xf, V_pos_t, V_neg_t, norm_T_sq_64)
        return ExactFullE2Sq.apply(Xf, T_t64, norm_T_sq_64)

    W_v91 = np.asarray(z_v91["angle_words"], dtype=np.int64) % MOD
    w64_v91 = np.asarray(inp.w, dtype=np.float64)
    W64_v91 = np.asarray(inp.W, dtype=np.float64)
    tree_edges = np.asarray(z_v91["tree_edges"], dtype=np.int64)
    p_edges = tree_edges[:, 0].astype(np.int64)
    c_edges = tree_edges[:, 1].astype(np.int64)
    A = len(W_v91)
    low_addr = np.arange(A) & 15
    v91_gauge = ((W_v91 >> 6) ^ (W_v91 >> 5)) & 1
    gauge_pat = np.zeros((16, 75), dtype=np.int64)
    for l in range(16):
        gauge_pat[l] = v91_gauge[low_addr == l][0]

    def px_decode(W_arr):
        W_arr = np.asarray(W_arr, dtype=np.int64)
        single = W_arr.ndim == 1
        if single:
            W_arr = W_arr[None, :]
        ang = W_arr * DELTA_ANG
        cs, sn = np.cos(ang), np.sin(ang)
        u = np.zeros((len(W_arr), N), dtype=np.float64)
        u[:, 0] = 1.0
        for e in range(75):
            pe, ce = int(p_edges[e]), int(c_edges[e])
            up, uc = u[:, pe].copy(), u[:, ce].copy()
            u[:, pe] = cs[:, e] * up - sn[:, e] * uc
            u[:, ce] = sn[:, e] * up + cs[:, e] * uc
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-15)
        return u[0] if single else u

    def u_to_pair_rows(u_mat):
        return (u_mat[:, pair_rows] * u_mat[:, pair_cols]) * pair_scale_64[None, :]

    def eval_full(W_all, w_in, W_in):
        Rt_, Bt_, Ct_ = w_in.shape
        u_all = px_decode(W_all)
        u_1b, u_2b = u_all[:N], u_all[N:].reshape(Rt_, Bt_, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w_in)
        Xf = X_rc.reshape(Rt_ * Ct_, M_pair)
        e2 = float(np.linalg.norm(Xf.T @ Xf - T_64))
        wx_pair = np.einsum("rc,rcm->m", W_in, X_rc) * inv_pair_scale_64
        wx_mat = np.zeros((N, N), dtype=np.float64)
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base_64 - wx_mat) + (h1_base_64 - wx_mat).T)
        evals, evecs = np.linalg.eigh(h1_p)
        ri, ci = linear_sum_assignment(-np.abs(u_1b @ evecs))
        matched = np.empty(N, dtype=np.float64)
        matched[ri] = evals[ci]
        e1 = float(np.linalg.norm((u_1b.T * matched[None, :]) @ u_1b - h1_p))
        wB = W_in + w_in.sum(axis=1)
        lam_h1 = float(np.sum(np.abs(evals)))
        lam_h2 = float(0.25 * np.sum((np.sum(np.abs(w_in), axis=1) + np.abs(wB)) ** 2))
        Lam = lam_h1 + lam_h2
        e_sos = ecore_minus_eta_b1 - (lam_h1 - float(np.sum(evals))) - 0.5 * float(np.sum(W_in ** 2))
        e_gap = energy_upper - e_sos
        lam_eff = float(np.sqrt(max(0.0, e_gap * (2.0 * Lam - e_gap))))
        return dict(e1_mha=1e3 * e1, e2_mha=1e3 * e2, lam_eff=lam_eff, Lam=Lam, e_gap=e_gap, lam_h2=lam_h2)

    def flip_b1(wo: int, gr: int) -> int:
        b0 = wo & 1
        b1n = ((wo >> 1) & 1) ^ 1
        cands = [x for x in range(128) if (((x >> 6) ^ (x >> 5)) & 1) == gr and (x & 1) == b0 and ((x >> 1) & 1) == b1n]
        return min(cands, key=lambda x: min(abs(x - wo), 128 - abs(x - wo)))

    def check_slot_nouts(W_all, slots_check):
        out = {}
        for k in slots_check:
            dk = W_all[:, 5 * k:5 * k + 5] ^ (W_all[:, 5 * (k - 1):5 * (k - 1) + 5] if k > 0 else 0)
            G = dk[:76 * 16].reshape(76, 16, 5)
            piv = {}
            for w in range(5):
                for b in range(7):
                    g = (G[:, :, w] >> b) & 1
                    m = g ^ g[:, :1] ^ g[:1, :] ^ g[:1, :1]
                    v = int.from_bytes(np.packbits(m[:, 1:].ravel()).tobytes(), "big")
                    while v and v.bit_length() in piv:
                        v ^= piv[v.bit_length()]
                    if v:
                        piv[v.bit_length()] = v
            out[k] = len(piv)
        return out

    def svd_warm_c(P_list, C_use, n_als=6):
        """Exact SVD truncation of V91's X_r to rank C_use, followed by exact block-ALS!"""
        W_list, X_list = [], []
        for r in range(9):
            X_full = w64_v91[r].T @ P_list[r]  # (46, M_pair)
            Ux, sx, Vx = np.linalg.svd(X_full, full_matrices=False)
            X_r = (sx[:C_use, None] * Vx[:C_use, :])  # (C_use, M_pair)
            # Project X_r onto P_list[r]
            S_g = P_list[r] @ P_list[r].T + 1e-11 * np.eye(127)
            W_r = np.linalg.solve(S_g, P_list[r] @ X_r.T)
            W_list.append(W_r)
            X_list.append(W_r.T @ P_list[r])
        G_tot = sum(X.T @ X for X in X_list)
        for _ in range(n_als):
            for r in range(9):
                G_wo = G_tot - X_list[r].T @ X_list[r]
                R_r = T_64 - G_wo
                S_g = P_list[r] @ P_list[r].T
                S_g[np.diag_indices_from(S_g)] += 1e-11
                L = np.linalg.cholesky(S_g)
                M_r = P_list[r] @ (R_r @ P_list[r].T)
                M_r = 0.5 * (M_r + M_r.T)
                Z = solve_triangular(L, solve_triangular(L, M_r, lower=True).T, lower=True)
                Z = 0.5 * (Z + Z.T)
                evals, evecs = np.linalg.eigh(Z)
                top = np.argsort(evals)[::-1][:C_use]
                ev = np.maximum(evals[top], 0.0)
                W_list[r] = solve_triangular(L.T, evecs[:, top] * np.sqrt(ev)[None, :], lower=False)
                X_list[r] = W_list[r].T @ P_list[r]
                G_tot = G_wo + X_list[r].T @ X_list[r]
        e2 = 1e3 * float(np.sqrt(max(0.0, np.sum((G_tot - T_64) ** 2))))
        return W_list, X_list, e2

    # V91's exact safe b1-coset masks (preserve BOTH delta_k and delta_{k+1}!) for slots where b1 parity IS kept:
    # W_8: ker(H_8) & ker(H_9) = ['01010','10001','11011'] -> masks [10, 17, 27]
    # W_9: ker(H_9) & ker(H_10) = all 15 even-weight masks (10 weight-2 pairs!)
    # W_12: ker(H_12) & ker(H_13) = [10, 17, 27]
    # W_13: ker(H_13) & ker(H_14) = [13, 22, 27]
    # W_14: ker(H_14) = [3, 24, 13, 14, 21, 22, 27] (weight-2: [3, 24]!)
    SAFE_LEGAL_B1 = {
        8: [0b01010, 0b10001],
        9: [1 << i | 1 << j for i in range(5) for j in range(i + 1, 5)],
        12: [0b01010, 0b10001],
        13: [0b01101, 0b10110],
        14: [0b00011, 0b11000],
    }

    def run_c_profx(tag, C_use, b1_free_slots, b1_legal_slots, max_sweeps=14, max_min=40.0, target_mha=19.2):
        t_p = time.time()
        W_cur = W_v91.copy()
        U_all = px_decode(W_cur)
        P_list = [u_to_pair_rows(U_all[N + r * 127:N + (r + 1) * 127]) for r in range(9)]
        W_list, X_list, e2_cur = svd_warm_c(P_list, C_use, n_als=6)
        print(f"  [{tag}] SVD+ALS init (C={C_use}): e2={e2_cur:.4f} mHa ({time.time()-t_p:.1f}s)", flush=True)

        free_cols = [5 * k + j for k in b1_free_slots for j in range(5)]
        legal_cols = [5 * k + j for k in b1_legal_slots for j in range(5)]
        rng = np.random.default_rng(20261203 + C_use)
        G_tot = sum(X.T @ X for X in X_list)

        for sw in range(max_sweeps):
            if (time.time() - t_p) / 60.0 >= max_min or e2_cur <= target_mha:
                break
            e2_start = e2_cur
            acc = 0
            for r in range(9):
                P_r = P_list[r]
                X_r = X_list[r]
                E_mat = G_tot - T_64
                XE = X_r @ E_mat
                W_r = W_list[r]
                for b in rng.permutation(127):
                    adr = N + r * 127 + int(b)
                    row0 = W_cur[adr].copy()
                    g_row = gauge_pat[adr & 15]
                    wb = W_r[b]
                    alpha = float(np.dot(wb, wb))
                    if alpha < 1e-14:
                        continue
                    v_b = wb @ X_r
                    Ev_b = wb @ XE
                    v_norm2 = float(np.dot(v_b, v_b))
                    p_old = P_r[b]
                    cands = []
                    # 1) b1-FREE slots: ANY even shift +/-2, +/-4, +/-8, +/-16 (preserves b0 and gauge!)
                    for c in free_cols:
                        wo = int(row0[c])
                        g_req, b0_req = int(g_row[c]), wo & 1
                        for dv in (-2, 2, -4, 4, -8, 8):
                            wn = (wo + dv) % 128
                            if (((wn >> 6) ^ (wn >> 5)) & 1) == g_req and (wn & 1) == b0_req:
                                rc = row0.copy(); rc[c] = wn; cands.append(rc)
                    # 2) b1-LEGAL slots: +/-4, +/-8 single-col + safe weight-2/3 b1 pair masks
                    for c in legal_cols:
                        wo = int(row0[c])
                        g_req, b0_req, b1_req = int(g_row[c]), wo & 1, (wo >> 1) & 1
                        for dv in (-4, 4, -8, 8):
                            wn = (wo + dv) % 128
                            if (((wn >> 6) ^ (wn >> 5)) & 1) == g_req and (wn & 1) == b0_req and ((wn >> 1) & 1) == b1_req:
                                rc = row0.copy(); rc[c] = wn; cands.append(rc)
                    for k in b1_legal_slots:
                        c0 = 5 * k
                        ms = SAFE_LEGAL_B1.get(k, [])
                        use_m = ms if len(ms) <= 4 else [ms[i] for i in rng.choice(len(ms), 4, replace=False)]
                        for m in use_m:
                            rc = row0.copy()
                            for j in range(5):
                                if (m >> j) & 1:
                                    rc[c0 + j] = flip_b1(int(row0[c0 + j]), int(g_row[c0 + j]))
                            cands.append(rc)
                    if not cands:
                        continue
                    C_arr = np.asarray(cands, dtype=np.int64)
                    uc = px_decode(C_arr)
                    pc = u_to_pair_rows(uc)
                    dp = pc - p_old[None, :]
                    dpE = dp @ E_mat
                    dp_n2 = np.sum(dp * dp, axis=1)
                    dp_v = dp @ v_b
                    de2_sq = (
                        4.0 * (dp @ Ev_b)
                        + 2.0 * alpha * np.sum(dp * dpE, axis=1)
                        + 2.0 * v_norm2 * dp_n2
                        + 2.0 * (dp_v ** 2)
                        + 4.0 * alpha * dp_v * dp_n2
                        + (alpha ** 2) * (dp_n2 ** 2)
                    )
                    bi = int(np.argmin(de2_sq))
                    if de2_sq[bi] < -1e-11:
                        W_cur[adr] = C_arr[bi]
                        P_r[b] = pc[bi]
                        dp_b = dp[bi]
                        X_r += np.outer(wb, dp_b)
                        dG = np.outer(v_b, dp_b)
                        dG += dG.T
                        dG += alpha * np.outer(dp_b, dp_b)
                        G_tot += dG
                        E_mat += dG
                        Xv = X_r @ v_b
                        Xdp = X_r @ dp_b
                        XE += np.outer(wb, dpE[bi]) + np.outer(Xv, dp_b) + np.outer(Xdp, v_b + alpha * dp_b)
                        acc += 1
                G_wo = G_tot - X_r.T @ X_r
                R_r = T_64 - G_wo
                S_g = P_r @ P_r.T
                S_g[np.diag_indices_from(S_g)] += 1e-11
                L = np.linalg.cholesky(S_g)
                M_r = P_r @ (R_r @ P_r.T)
                M_r = 0.5 * (M_r + M_r.T)
                Z = solve_triangular(L, solve_triangular(L, M_r, lower=True).T, lower=True)
                Z = 0.5 * (Z + Z.T)
                evals, evecs = np.linalg.eigh(Z)
                top = np.argsort(evals)[::-1][:C_use]
                ev = np.maximum(evals[top], 0.0)
                W_list[r] = solve_triangular(L.T, evecs[:, top] * np.sqrt(ev)[None, :], lower=False)
                X_list[r] = W_list[r].T @ P_r
                G_tot = G_wo + X_list[r].T @ X_list[r]
            e2_cur = 1e3 * float(np.sqrt(max(0.0, np.sum((G_tot - T_64) ** 2))))
            de = e2_cur - e2_start
            print(f"    [{tag} sw={sw:2d}] ({time.time()-t_p:6.1f}s) acc={acc:4d} e2={e2_cur:.4f} mHa (de={de:+.4f})", flush=True)
            if acc == 0 or (sw >= 3 and abs(de) < 0.002):
                break
        return W_cur, np.stack(W_list, axis=0), e2_cur

    def jacobi_oc_gauge_crush(w_in, W_in, n_sweeps=10):
        w, W = w_in.copy(), W_in.copy()
        Rt_, Bt_, Ct_ = w.shape
        angles = np.linspace(-np.pi / 4.0, np.pi / 4.0, 25)
        for _ in range(n_sweeps):
            imp = False
            for r in range(Rt_):
                wg, Wg = w[r], W[r]
                col_l1 = np.sum(np.abs(wg), axis=0) + np.abs(Wg + wg.sum(axis=0))
                order = np.argsort(-col_l1)
                for ii in range(Ct_):
                    i = int(order[ii])
                    for jj in range(ii + 1, min(Ct_, ii + 18)):
                        j = int(order[jj])
                        cur = col_l1[i] ** 2 + col_l1[j] ** 2
                        wi, wj, Wi, Wj = wg[:, i], wg[:, j], Wg[i], Wg[j]
                        best_c, best_th = cur, 0.0
                        for th in angles:
                            if abs(th) < 1e-12:
                                continue
                            c, s = np.cos(th), np.sin(th)
                            ni, nj = c * wi - s * wj, s * wi + c * wj
                            nWi, nWj = c * Wi - s * Wj, s * Wi + c * Wj
                            val = (float(np.sum(np.abs(ni)) + abs(nWi + np.sum(ni)))) ** 2 + (float(np.sum(np.abs(nj)) + abs(nWj + np.sum(nj)))) ** 2
                            if val < best_c - 1e-10:
                                best_c, best_th = val, th
                        if best_th != 0.0:
                            c, s = np.cos(best_th), np.sin(best_th)
                            wg[:, i], wg[:, j] = c * wi - s * wj, s * wi + c * wj
                            Wg[i], Wg[j] = c * Wi - s * Wj, s * Wi + c * Wj
                            col_l1[i] = np.sum(np.abs(wg[:, i])) + abs(Wg[i] + np.sum(wg[:, i]))
                            col_l1[j] = np.sum(np.abs(wg[:, j])) + abs(Wg[j] + np.sum(wg[:, j]))
                            imp = True
            if not imp:
                break
        return w, W

    def crush_lam_wW(W_all, w_in, W_in, max_iter=750):
        Rt_, Bt_, Ct_ = w_in.shape
        u_all = px_decode(W_all)
        u_1b = torch.from_numpy(u_all[:N]).to(DEV)
        u_2b = u_all[N:].reshape(Rt_, Bt_, N)
        P_t = torch.from_numpy(((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :])).to(DEV)
        wc, Wc = w_in.copy(), W_in.copy()
        for alpha_lam in (1e-5, 5e-5, 2e-4):
            w64 = torch.nn.Parameter(torch.from_numpy(wc.copy()).to(DEV))
            W64 = torch.nn.Parameter(torch.from_numpy(Wc.copy()).to(DEV))
            opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=max_iter // 3, history_size=40,
                                    tolerance_grad=1e-11, tolerance_change=1e-13, line_search_fn="strong_wolfe")
            best_feas = [1e30, wc.copy(), Wc.copy()]
            best_any = [1e30, wc.copy(), Wc.copy()]
            def clos():
                opt.zero_grad()
                X_rc = torch.bmm(w64.transpose(1, 2), P_t)
                Xf = X_rc.reshape(Rt_ * Ct_, M_pair)
                e2 = torch.sqrt(fast_e2_sq(Xf) + 1e-16)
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
                loss = (
                    4000.0 * torch.relu(e1 - 0.01980) ** 2
                    + 4000.0 * torch.relu(e2 - 0.01980) ** 2
                    + 100.0 * torch.relu(3.9152 - e_gap) ** 2
                    + alpha_lam * lam_eff_sm
                )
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
            wc, Wc = (best_feas[1], best_feas[2]) if best_feas[0] < 1e20 else (best_any[1], best_any[2])
            st_m = eval_full(W_all, wc, Wc)
            print(f"    [crush_lam a={alpha_lam:.1e}] e1={st_m['e1_mha']:.4f} e2={st_m['e2_mha']:.4f} lam_eff={st_m['lam_eff']:.5f} E_gap={st_m['e_gap']:.5f}", flush=True)
            del opt, w64, W64
        return wc, Wc, eval_full(W_all, wc, Wc)

    best_verified = None
    tried = []
    missions = []

    def save_summary():
        (OUT / SUMMARY_NAME).write_text(
            json.dumps(dict(best_verified=best_verified, tried=tried, missions=missions, elapsed_s=round(time.time() - t0, 2)), indent=2, default=str)
        )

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

    def compile_refit_verify(tag, W_all, w_init, W_init, recompile_slots):
        nonlocal best_verified
        Rt_, Bt_, Ct_ = w_init.shape
        stage = OUT / f"stage_{tag}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        for sk in range(15):
            if sk not in recompile_slots:
                shutil.copy(V91_DIR / f"angle_k_{sk}.kmb", stage / f"angle_k_{sk}.kmb")
        z_new = dict(z_v91)
        z_new["angle_words"] = W_all.astype(z_v91["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(px_decode(W_all)[N:].reshape(Rt_, Bt_, N), dtype=np.float64)
        z_new["W"] = np.ascontiguousarray(w_init, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_init + w_init.sum(axis=1), dtype=np.float64)
        if "offset_W" in z_new:
            z_new["offset_W"] = np.ascontiguousarray(W_init, dtype=np.float64)
        dr.write_npz(stage / "submission.npz", z_new)

        kmx_dir = OUT / f"kmx_{tag}"
        kmx_dir.mkdir(parents=True, exist_ok=True)
        slot_tof = {}
        for sk in sorted(recompile_slots):
            best_kmx, best_t = None, 10 ** 9
            for si in range(4):
                try:
                    _ir, kmx_txt, st_h8 = H8.compile_slot(
                        W_all, sk, batch_size=5, brot=7,
                        special_cols=[7, 14], time_limit=45.0, seed=si * 29 + sk, verbose=False,
                    )
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t, best_kmx = int(st_h8["toffolis"]), kmx_txt
                except Exception as exc:
                    print(f"    slot k={sk} seed {si} err: {exc}", flush=True)
            if best_kmx is None:
                tried.append(dict(tag=tag, status="h8_fail", failed_slot=sk))
                save_summary()
                return False
            slot_tof[str(sk)] = best_t
            kp = kmx_dir / f"angle_k_{sk}.kmx"
            kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(stage / f"angle_k_{sk}.kmb"), format="kmb")
            print(f"    [{tag}] compiled k={sk}: {best_t} T", flush=True)

        np.savez_compressed(OUT / f"cand_{tag}.npz", angle_words=W_all, w=w_init, W=W_init)

        refit_b = OUT / f"refitB_{tag}"
        if refit_b.exists():
            shutil.rmtree(refit_b)
        rep_b = dr.run(stage, refit_b, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                       arm="B", rounds=12, max_evals=1200, kick_rounds=4, e2t=19.99990, gap_margin=1e-7,
                       threads=4, gauge_procs=4, verify_after=False)
        (OUT / f"refit_{tag}_B.json").write_text(json.dumps(rep_b, indent=2, default=str))
        after_b = rep_b.get("after") or {}
        print(f"  [{tag}] refitB: passes={rep_b.get('after_passes')} after={after_b}", flush=True)
        if not (rep_b.get("after_passes") and float(after_b.get("error_1_mHa", 99)) <= 20.0 and float(after_b.get("error_2_mHa", 99)) <= 20.0 and float(after_b.get("E_gap", 0)) > E_GAP_MIN):
            tried.append(dict(tag=tag, status="gate_fail", after=after_b, slot_tof=slot_tof))
            save_summary()
            return False
        final_dir = refit_b / "dfthcsos"
        refit_a = OUT / f"refitA_{tag}"
        if refit_a.exists():
            shutil.rmtree(refit_a)
        try:
            rep_a = dr.run(final_dir, refit_a, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                           arm="A", rounds=8, max_evals=800, kick_rounds=3, e2t=19.99990, gap_margin=1e-7,
                           threads=4, gauge_procs=4, verify_after=False)
            after_a = rep_a.get("after") or {}
            if rep_a.get("after_passes") and float(after_a.get("error_1_mHa", 99)) <= 20.0 and float(after_a.get("error_2_mHa", 99)) <= 20.0 and float(after_a.get("E_gap", 0)) > E_GAP_MIN:
                final_dir = refit_a / "dfthcsos"
        except Exception as exc:
            print(f"  [{tag}] arm=A warn: {exc}", flush=True)

        vres = official_verify(final_dir)
        (OUT / f"official_{tag}.json").write_text(json.dumps(vres, indent=2, default=str))
        score = vres.get("score")
        delta = None if score is None else float(score) - V91_SCORE
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={vres.get('status')} score={score} delta={delta} lam_eff={vres.get('lambda_eff')} T={vres.get('toffoli_count')} Q={vres.get('num_qubits')} ***", flush=True)
        tried.append(dict(tag=tag, C=Ct_, recompile_slots=recompile_slots, slot_tof=slot_tof,
                          status=vres.get("status"), score=score, delta=delta, toffoli_count=vres.get("toffoli_count"),
                          num_qubits=vres.get("num_qubits"), lambda_eff=vres.get("lambda_eff"),
                          metrics=vres.get("metrics"), resources=vres.get("resources")))
        if vres.get("status") == "PASS" and score is not None:
            if float(score) < V91_SCORE:
                pdir = OUT / f"pass_{tag}"
                if pdir.exists():
                    shutil.rmtree(pdir)
                shutil.copytree(final_dir, pdir)
            if best_verified is None or float(score) < float(best_verified["score"]):
                best_verified = {**vres, "tag": tag, "C": Ct_, "recompile_slots": recompile_slots, "slot_tof": slot_tof}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(final_dir, bdir)
                print(f"  [{tag}] NEW BEST VERIFIED {float(score):,.2f} copied to {bdir}!!", flush=True)
        save_summary()
        return True

    def run_c_mission(tag, C_use, b1_free_slots, b1_legal_slots, recompile_slots, max_sweeps=14, max_min=45.0):
        print(f"\n================ MISSION {tag} (C={C_use}, free={b1_free_slots}, legal={b1_legal_slots}, recompile={recompile_slots}) ================", flush=True)
        W_h, w_h, e2_h = run_c_profx(tag, C_use, b1_free_slots, b1_legal_slots, max_sweeps=max_sweeps, max_min=max_min, target_mha=19.2)
        # Solve W_q via ridge against V91's frozen 1-body!
        U_all = px_decode(W_h)
        u_1b = U_all[:N]
        u_2b = U_all[N:].reshape(9, 127, N)
        P_2b = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbc,rbm->rcm", w_h, P_2b)
        Xf = X_rc.reshape(9 * C_use, M_pair)
        # Fit W_q to match V91's exact wx_pair!
        wx_v91 = np.einsum("rc,rcm->m", W64_v91, np.einsum("rbc,rbm->rcm", w64_v91, u_to_pair_rows(px_decode(W_v91)[N:]).reshape(9, 127, M_pair)))
        W_q = np.linalg.solve(Xf @ Xf.T + 1e-4 * np.eye(9 * C_use), Xf @ wx_v91).reshape(9, C_use)
        w_j, W_j = jacobi_oc_gauge_crush(w_h, W_q, n_sweeps=10)
        w_f, W_f, st_f = crush_lam_wW(W_h, w_j, W_j, max_iter=750)
        nouts = check_slot_nouts(W_h, recompile_slots)
        print(f"  [{tag}] post-crush e1={st_f['e1_mha']:.4f}, e2={st_f['e2_mha']:.4f}, lam_eff={st_f['lam_eff']:.5f}, NOUTs={nouts}", flush=True)
        missions.append(dict(tag=tag, C=C_use, nouts=nouts, e2_profx=e2_h, post_crush=st_f))
        save_summary()
        if st_f["e2_mha"] <= 20.60 and st_f["e1_mha"] <= 20.60:
            compile_refit_verify(tag, W_h, w_f, W_f, recompile_slots=recompile_slots)

    save_summary()
    # M1: C=45, edit ONLY W_2, W_3 (b1 FREE -> NOUT=25 on k=2,3,4; 12/15 V91 loaders verbatim!)
    run_c_mission("M1_C45_W23_b1free", 45, [2, 3], [], [2, 3, 4], max_sweeps=14, max_min=45.0)
    # M2: C=45, edit W_2, W_3 (b1 FREE) + W_8, 9, 12, 13, 14 (legal b1 cosets; 6/15 verbatim!)
    run_c_mission("M2_C45_W23free_W89121314leg", 45, [2, 3], [8, 9, 12, 13, 14], [2, 3, 4, 8, 9, 10, 12, 13, 14], max_sweeps=14, max_min=45.0)
    # M3: C=44 (-159 T_heur!), edit W_2, 3, 8, 9 (b1 FREE) + W_12, 13, 14 (legal b1 cosets!)
    run_c_mission("M3_C44_W2389free_W121314leg", 44, [2, 3, 8, 9], [12, 13, 14], [2, 3, 4, 8, 9, 10, 12, 13, 14], max_sweeps=16, max_min=55.0)

    save_summary()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified: {best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    b64_refit = base64.b64encode(gzip.compress(REFIT_PATH.read_bytes(), compresslevel=9)).decode("ascii")
    b64_h8 = base64.b64encode(gzip.compress(H8_BROT_PATH.read_bytes(), compresslevel=9)).decode("ascii")
    b64_gauge = base64.b64encode(gzip.compress(GAUGE_PATH.read_bytes(), compresslevel=9)).decode("ascii")
    code = SCRIPT.replace("__B64_REFIT__", b64_refit).replace("__B64_H8__", b64_h8).replace("__B64_GAUGE__", b64_gauge)
    kdir = EXP / "kaggle_v91_c45_k2free"
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_v91_c45_k2free.py"
    py_path.write_text(code)
    py_compile.compile(str(py_path), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-v91-c45-k2free-20261203",
        "title": "qcc-chem-v91-c45-k2free-20261203",
        "code_file": "run_v91_c45_k2free.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "kernel_sources": ["jiyujia/qcc-chem-v91-prune-c-20261201"],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built jiyujia/qcc-chem-v91-c45-k2free-20261203 -> {py_path} ({py_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

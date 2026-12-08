#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-wire-k11-profx-20261203 (PRIVATE CPU).

ZERO-CLIFF DIRECT 7-BIT WIRING ATTACK ON V91 (249,036,178.11):
- Keeps k=0..10 (11/15 V91 loaders) OR k=0..7 (8/15 V91 loaders) 100% VERBATIM!
- Telescopes b0 across Chain 4 (k=11,12,13,14 -> W_10[b0]) and enforces decoupled b1 parity
  H2 = [[1,1,1,0,0],[0,0,0,1,1]] (NOUT=23 on ALL 4 slots k=11..14!), dropping k=11 from 240 T -> ~210 T!
- Unlike tele_k11 (which froze w,W and never ran 55x-profx!), this kernel:
  1) Immediately re-solves exact C=46 least-squares weights w,
  2) Runs fast wiring-preserving 55x-profx (all +/-4,+/-8,+/-16 single-col moves + weight-2 +/-2
     legal b1-parity pair-moves, preserving b0, b1-parity, and b6^b5 monomial gauge!),
  3) Runs alternating 1-body + O(C) Jacobi + FP64 Spectral FastE2Sq crush_lam_wW,
  4) Compiles ONLY the modified slots with H8 (preserving all other V91 .kmb files verbatim!),
  5) Runs dfthc_refit (arm=B + arm=A) + UNMODIFIED official dfthcsos/verify.py!

Missions:
  M1: Wire k=11..14 to NOUT=[23,23,23,23], heal on W_11..14 (20 cols; k=0..10 verbatim V91!)
  M2: Wire k=11..14 to NOUT=[23,23,23,23] AND k=8..10 to NOUT=[23,23,23], heal on W_8..14 (35 cols; k=0..7 verbatim V91!)
  M3: Wire k=11..14 to NOUT=[24,24,23,23] (gentler), heal on W_11..14 (20 cols; k=0..10 verbatim V91!)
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
"""jiyujia/qcc-chem-v91-wire-k11-profx-20261203: Wiring-Preserving 55x-Profx on V91 k=11..14 & k=8..14."""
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

SUMMARY_NAME = "v91_wire_k11_profx_summary.json"
V91_SCORE = 249036178.11
E_GAP_MIN = 3.914898
N = 76
BROT = 7
MOD = 128
QTURN = 32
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
    raise FileNotFoundError("v91_base with submission.npz + angle_k_0..14.kmb not found")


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
    print(f"[FastE2Sq] spectral={use_spectral}, L_pos={V_pos_t.shape[1] if use_spectral else -1}", flush=True)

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
    R_v, B_v, C_v = w64_v91.shape
    assert (R_v, B_v, C_v) == (9, 127, 46)

    # Precompute low-address gauge target g(l, col) = (w>>6 ^ w>>5) & 1 for V91!
    low_addr = np.arange(len(W_v91)) & 15
    v91_gauge = ((W_v91 >> 6) ^ (W_v91 >> 5)) & 1
    # Verify gauge is low-only on V91
    gauge_pat = np.zeros((16, 75), dtype=np.int64)
    for l in range(16):
        gauge_pat[l] = v91_gauge[low_addr == l][0]
    assert np.all(v91_gauge == gauge_pat[low_addr]), "V91 gauge not low-only!"

    # Precompute valid 7-bit words (in 0..127) matching (gauge_bit, b0, b1) for fast legal move lookups!
    # For any (g, b0, b1), there are 16 valid words in 0..127!
    legal_words = {}
    for g in (0, 1):
        for b0 in (0, 1):
            for b1 in (0, 1):
                ws = [w for w in range(128) if (((w >> 6) ^ (w >> 5)) & 1) == g and (w & 1) == b0 and ((w >> 1) & 1) == b1]
                legal_words[(g, b0, b1)] = np.asarray(ws, dtype=np.int64)

    def nearest_word_with_bits(w_orig: int, g_req: int, b0_req: int, b1_req: int | None = None) -> int:
        if b1_req is not None:
            cands = legal_words[(g_req, b0_req, b1_req)]
        else:
            cands = np.concatenate([legal_words[(g_req, b0_req, 0)], legal_words[(g_req, b0_req, 1)]])
        # Circular distance mod 128
        d = np.abs(cands - w_orig)
        d = np.minimum(d, 128 - d)
        return int(cands[int(np.argmin(d))])

    def px_decode(W_arr):
        W_arr = np.asarray(W_arr, dtype=np.int64)
        single = W_arr.ndim == 1
        if single:
            W_arr = W_arr[None, :]
        M = W_arr.shape[0]
        ang = W_arr * DELTA_ANG
        cs = np.cos(ang)
        sn = np.sin(ang)
        u = np.zeros((M, N), dtype=np.float64)
        u[:, 0] = 1.0
        for e in range(75):
            pe = int(p_edges[e])
            ce = int(c_edges[e])
            up = u[:, pe].copy()
            uc = u[:, ce].copy()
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

    st_v91 = eval_full(W_v91, w64_v91, W64_v91)
    print(f"V91 baseline: e1={st_v91['e1_mha']:.6f}, e2={st_v91['e2_mha']:.6f}, lam_eff={st_v91['lam_eff']:.6f}", flush=True)

    def px_exact_x_for_group(P_r, C_use, w_warm=None):
        S_g = P_r @ P_r.T
        S_g[np.diag_indices_from(S_g)] += 1e-11
        L = np.linalg.cholesky(S_g)
        B_rhs = solve_triangular(L, P_r @ T_64, lower=True)
        Z = B_rhs @ B_rhs.T
        Z = 0.5 * (Z + Z.T)
        evals, evecs = np.linalg.eigh(Z)
        top = np.argsort(evals)[::-1][:C_use]
        ev = np.maximum(evals[top], 0.0)
        q_mat = evecs[:, top]
        W_r = solve_triangular(L.T, q_mat * (ev ** 0.25)[None, :], lower=False)
        X_r = W_r.T @ P_r
        return W_r, X_r

    def px_fit_all_groups(P_list, C_use, n_als=6):
        Rt = len(P_list)
        X_list = [None] * Rt
        W_list = [None] * Rt
        # Initialize from V91's X_r using exact least-squares projection onto P_list!
        for r in range(Rt):
            S_g = P_list[r] @ P_list[r].T + 1e-11 * np.eye(P_list[r].shape[0])
            W_r, X_r = px_exact_x_for_group(P_list[r], C_use)
            W_list[r], X_list[r] = W_r, X_r
        # Actually BETTER: warm-start directly from V91's exact W_v91!
        for r in range(Rt):
            W_list[r] = w64_v91[r].copy()
            X_list[r] = W_list[r].T @ P_list[r]
        # Run 6 sweeps of exact block-ALS (each group r solves min ||X_r^T X_r - R_r||_F^2 in subspace P_r!)
        G_tot = sum(X.T @ X for X in X_list)
        for sw in range(n_als):
            for r in range(Rt):
                G_wo = G_tot - X_list[r].T @ X_list[r]
                R_r = T_64 - G_wo
                S_g = P_list[r] @ P_list[r].T
                S_g[np.diag_indices_from(S_g)] += 1e-11
                L = np.linalg.cholesky(S_g)
                # Solve min_{W_r} || P_r^T W_r W_r^T P_r - R_r ||_F^2 -> top-C eig of L^{-1} P_r R_r P_r^T L^{-T}!
                M_r = P_list[r] @ (R_r @ P_list[r].T)
                M_r = 0.5 * (M_r + M_r.T)
                Z = solve_triangular(L, solve_triangular(L, M_r, lower=True).T, lower=True)
                Z = 0.5 * (Z + Z.T)
                evals, evecs = np.linalg.eigh(Z)
                top = np.argsort(evals)[::-1][:C_use]
                ev = np.maximum(evals[top], 0.0)
                W_r = solve_triangular(L.T, evecs[:, top] * np.sqrt(ev)[None, :], lower=False)
                X_r = W_r.T @ P_list[r]
                G_tot = G_wo + X_r.T @ X_r
                W_list[r], X_list[r] = W_r, X_r
        e2 = 1e3 * float(np.sqrt(max(0.0, np.sum((G_tot - T_64) ** 2))))
        return W_list, X_list, e2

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

    def build_wired_init(W_base, anchor_slot, target_slots, parity_mode="H2_all"):
        """Snap b0 and b1 of target_slots to anchor_slot's b0 and parity coset, choosing minimum-distance legal words!

        parity_mode:
          - 'H2_all': H2 = [[1,1,1,0,0], [0,0,0,1,1]] on ALL target_slots (NOUT=23 on every slot!)
          - 'H1_24_23': H1 = [[1,1,1,1,1]] on first two slots (k=11,12 -> NOUT=24), H2 on last two (k=13,14 -> NOUT=23)
        """
        W = W_base.copy()
        anc = W[:, 5 * anchor_slot:5 * anchor_slot + 5]
        anc_b0 = anc & 1
        anc_b1 = (anc >> 1) & 1
        for idx_s, k in enumerate(target_slots):
            c0 = 5 * k
            wk = W[:, c0:c0 + 5].copy()
            # First snap b0 to anc_b0 with minimal circular shift preserving gauge
            for adr in range(len(W)):
                l = adr & 15
                g5 = gauge_pat[l, c0:c0 + 5]
                # Decide target b1 parity constraints for this slot
                if parity_mode == "H2_all" or (parity_mode == "H1_24_23" and idx_s >= 2):
                    # Try all 8 legal 5-bit b1 vectors for delta_b1: (d0^d1^d2==0) and (d3^d4==0)
                    legal_d1 = [(d0, d1, d0 ^ d1, d3, d3) for d0 in (0, 1) for d1 in (0, 1) for d3 in (0, 1)]
                else:
                    # Try all 16 legal 5-bit b1 vectors for delta_b1: d0^d1^d2^d3^d4==0
                    legal_d1 = [(d0, d1, d2, d3, d0 ^ d1 ^ d2 ^ d3) for d0 in (0, 1) for d1 in (0, 1) for d2 in (0, 1) for d3 in (0, 1)]
                best_cost = 10 ** 9
                best_row = None
                for d1 in legal_d1:
                    cost = 0
                    row_cand = [0] * 5
                    for j in range(5):
                        b1_req = int(anc_b1[adr, j]) ^ d1[j]
                        wn = nearest_word_with_bits(int(wk[adr, j]), int(g5[j]), int(anc_b0[adr, j]), b1_req)
                        diff = abs(wn - int(wk[adr, j]))
                        diff = min(diff, 128 - diff)
                        cost += diff * diff
                        row_cand[j] = wn
                    if cost < best_cost:
                        best_cost = cost
                        best_row = row_cand
                W[adr, c0:c0 + 5] = best_row
        return W

    def run_wired_profx(tag, W_init, edit_slots, parity_per_slot, max_sweeps=14, max_min=40.0, target_mha=19.2):
        """Exact wiring-preserving 55x-profx on 2-body atoms (rows N..A-1), keeping b0, b1-parity, and gauge invariant!"""
        t_p = time.time()
        W_cur = W_init.copy()
        U_all = px_decode(W_cur)
        P_list = [u_to_pair_rows(U_all[N + r * 127:N + (r + 1) * 127]) for r in range(9)]
        W_list, X_list, e2_cur = px_fit_all_groups(P_list, 46, n_als=6)
        print(f"  [{tag}] post-ALS init (R=9,B=127,C=46): e2={e2_cur:.4f} mHa ({time.time()-t_p:.1f}s)", flush=True)

        # Precompute legal move masks per slot!
        # For each slot k in edit_slots:
        #   - single-col moves: change col j by +/-4, +/-8, +/-16 (preserving b0, b1, and gauge!)
        #   - pair b1 moves: for weight-2 masks in ker(H_k), shift both cols by +/-2 (preserving b0, b1-parity, gauge!)
        slot_pair_masks = {}
        for k in edit_slots:
            if parity_per_slot[k] == 2:
                # H2 = [[1,1,1,0,0], [0,0,0,1,1]] -> weight-2 pairs: (0,1),(0,2),(1,2),(3,4)
                slot_pair_masks[k] = [(0, 1), (0, 2), (1, 2), (3, 4)]
            else:
                # H1 = [[1,1,1,1,1]] -> all 10 weight-2 pairs!
                slot_pair_masks[k] = [(i, j) for i in range(5) for j in range(i + 1, 5)]

        edit_cols = [5 * k + j for k in edit_slots for j in range(5)]
        rng = np.random.default_rng(20261203)
        G_tot = sum(X.T @ X for X in X_list)

        for sw in range(max_sweeps):
            if (time.time() - t_p) / 60.0 >= max_min or e2_cur <= target_mha:
                break
            e2_start = e2_cur
            acc = 0
            for r in range(9):
                if (time.time() - t_p) / 60.0 >= max_min:
                    break
                P_r = P_list[r]
                X_r = X_list[r]
                G_wo = G_tot - X_r.T @ X_r
                R_r = T_64 - G_wo  # target symmetric matrix for group r (M_pair x M_pair)
                # Precompute Cholesky of S_r = P_r @ P_r.T and A_r = P_r @ R_r @ P_r.T
                S_r = P_r @ P_r.T
                S_r[np.diag_indices_from(S_r)] += 1e-10
                S_inv = np.linalg.inv(S_r)
                # Fast Sherman-Morrison exact rank-1 score using current projection Q_r = X_r (C x M)
                # Wait: even simpler and 100% EXACT for fixed X_r's span or fixed w_r:
                # Optimize exact ||G_wo + X_r^T X_r - T_64||_F^2 with optimal 1-atom weight update delta_w (size C)!
                # When row b of P_r changes from p_old to p_new = p_old + dp:
                # X_r' = X_r + w_b @ dp^T (for fixed w_b) OR re-optimizing w_b (exact 1D/C-dim quadratic in w_b!):
                # Actually let's use exact fixed-w_b + optimal 1-row weight w_b update:
                # Residual without atom b: E_wo_b = (T_64 - G_tot) + (X_r^T X_r - X_wo^T X_wo)...
                # Faster exact rank-1 Sherman-Morrison on subspace projection (exact same math as 55x-profx!):
                # Actually compute gradient d(e2^2)/d(p_b) = 4 * (w_b^T @ (X_r @ (G_tot - T_64)))!
                E_mat = G_tot - T_64  # (M, M) symmetric, residual = G - T
                XE = X_r @ E_mat      # (C, M)
                W_r = W_list[r]       # (B, C)
                # Atom order shuffled
                order = rng.permutation(127)
                for b in order:
                    adr = N + r * 127 + int(b)
                    row0 = W_cur[adr].copy()
                    l = adr & 15
                    g_row = gauge_pat[l]
                    wb = W_r[b]  # (C,)
                    # Exact gradient wrt p_b: g_p = 4 * (wb @ XE) -> shape (M,)
                    # Wait: check exact objective change when p_b -> p_new with SAME wb:
                    # dX = outer(wb, dp), dG = X_r^T dX + dX^T X_r + dX^T dX
                    # Let v = X_r^T @ wb (M,), alpha = ||wb||^2 (scalar)!
                    # dG = outer(v, dp) + outer(dp, v) + alpha * outer(dp, dp)
                    # ||E + dG||_F^2 - ||E||_F^2 = 2<E, dG> + ||dG||_F^2
                    # = 4 (E@v).dp + 2 alpha (dp^T E dp) + 2 ||v||^2 ||dp||^2 + 2 (v.dp)^2 + 4 alpha (v.dp)||dp||^2 + alpha^2 ||dp||^4!
                    # Even simpler: keep track of u_b and test a curated batch of ~35 legal candidate words using EXACT ||E + dG||^2!
                    # Even better: compute 1st-order score on all edit_cols using J_e (numerical derivative on p_b), pick top 12 cols!
                    v_b = wb @ X_r        # (M,)
                    Ev_b = wb @ XE        # (M,) == E_mat @ v_b!
                    alpha = float(np.dot(wb, wb))
                    if alpha < 1e-14:
                        continue
                    v_norm2 = float(np.dot(v_b, v_b))
                    p_old = P_r[b]

                    # Build ~40 high-value legal candidate rows around row0!
                    cands = []
                    # 1) Single-col legal shifts (+/-4, +/-8, +/-16) on edit_cols: pick top 16 cols by gradient!
                    # Quick exact 1-step finite-diff gradient on edit_cols via single decode?
                    # Faster: pick 6 random + all 4 slots' +/-4 shifts (20 cols -> 40 cands! Super fast vectorized decode!)
                    if len(edit_cols) <= 20:
                        sel_cols = edit_cols
                    else:
                        # Randomly sample 18 cols + 6 pair moves per atom (fast!)
                        sel_cols = edit_cols[int(rng.integers(0, len(edit_cols))):][:18]
                        if len(sel_cols) < 18:
                            sel_cols = list(sel_cols) + edit_cols[:18 - len(sel_cols)]
                    for c in sel_cols:
                        wo = int(row0[c])
                        g_req = int(g_row[c])
                        b0_req = wo & 1
                        b1_req = (wo >> 1) & 1
                        # nearest valid +/-4 and +/-8
                        for dv in (-4, 4, -8, 8):
                            wn = (wo + dv) % 128
                            if (((wn >> 6) ^ (wn >> 5)) & 1) == g_req and (wn & 1) == b0_req and ((wn >> 1) & 1) == b1_req:
                                rc = row0.copy()
                                rc[c] = wn
                                cands.append(rc)
                    # 2) Legal weight-2 b1-parity pair-moves (+/-2 on BOTH cols of a pair!)
                    for k in edit_slots:
                        c0 = 5 * k
                        pairs_k = slot_pair_masks[k]
                        # sample up to 4 pairs per slot
                        if len(pairs_k) > 4:
                            p_idx = rng.choice(len(pairs_k), size=4, replace=False)
                            pairs_use = [pairs_k[i] for i in p_idx]
                        else:
                            pairs_use = pairs_k
                        for (j1, j2) in pairs_use:
                            c1, c2 = c0 + j1, c0 + j2
                            w1, w2 = int(row0[c1]), int(row0[c2])
                            # Find valid +2 or -2 for each that preserves gauge!
                            v1s = [((w1 + d) % 128) for d in (-2, 2) if ((((w1 + d) % 128) >> 6 ^ ((w1 + d) % 128) >> 5) & 1) == int(g_row[c1])]
                            v2s = [((w2 + d) % 128) for d in (-2, 2) if ((((w2 + d) % 128) >> 6 ^ ((w2 + d) % 128) >> 5) & 1) == int(g_row[c2])]
                            for nw1 in v1s[:1]:
                                for nw2 in v2s[:1]:
                                    rc = row0.copy()
                                    rc[c1] = nw1
                                    rc[c2] = nw2
                                    cands.append(rc)
                    if not cands:
                        continue
                    C_arr = np.asarray(cands, dtype=np.int64)
                    uc = px_decode(C_arr)
                    pc = u_to_pair_rows(uc)
                    dp = pc - p_old[None, :]  # (K, M)
                    # Exact objective change d(e2^2) for fixed wb:
                    # 4 (dp @ Ev_b) + 2 alpha sum(dp * (dp @ E_mat)) + 2 v_norm2 ||dp||^2 + 2 (dp @ v_b)^2
                    # + 4 alpha (dp @ v_b) ||dp||^2 + alpha^2 ||dp||^4
                    # Note: dp @ E_mat is K x M (K ~ 60, M = 2926) -> super fast BLAS gemm!
                    dpE = dp @ E_mat
                    term_lin = 4.0 * (dp @ Ev_b)
                    term_quad_E = 2.0 * alpha * np.sum(dp * dpE, axis=1)
                    dp_n2 = np.sum(dp * dp, axis=1)
                    dp_v = dp @ v_b
                    de2_sq = term_lin + term_quad_E + 2.0 * v_norm2 * dp_n2 + 2.0 * (dp_v ** 2) + 4.0 * alpha * dp_v * dp_n2 + (alpha ** 2) * (dp_n2 ** 2)
                    bi = int(np.argmin(de2_sq))
                    if de2_sq[bi] < -1e-11:
                        W_cur[adr] = C_arr[bi]
                        P_r[b] = pc[bi]
                        dp_b = dp[bi]
                        # Exact rank-1 updates to X_r, G_tot, E_mat, XE!
                        X_r += np.outer(wb, dp_b)
                        # dG = outer(v_b, dp_b) + outer(dp_b, v_b) + alpha * outer(dp_b, dp_b)
                        # Update E_mat and G_tot in-place!
                        dG = np.outer(v_b, dp_b)
                        dG += dG.T
                        dG += alpha * np.outer(dp_b, dp_b)
                        G_tot += dG
                        E_mat += dG
                        # Update XE = X_r @ E_mat incrementally? Exact update:
                        # XE_new = (X_r_old + outer(wb, dp_b)) @ (E_old + dG)
                        #        = XE_old + X_r_old @ dG + outer(wb, dp_b @ E_new)
                        # Computing X_r @ dG is O(C * M) (fast!) since dG is rank-2!
                        # Let's do exact O(C * M) update:
                        # X_old @ dG = outer(X_old @ v_b, dp_b) + outer(X_old @ dp_b, v_b) + alpha * outer(X_old @ dp_b, dp_b)
                        # Wait: since we already updated X_r = X_old + outer(wb, dp_b),
                        # X_r @ E_new = XE + outer(wb, dpE[bi]) + X_r @ dG!
                        # Let Xv = X_r @ v_b (C,), Xdp = X_r @ dp_b (C,)
                        Xv = X_r @ v_b
                        Xdp = X_r @ dp_b
                        XE += np.outer(wb, dpE[bi])
                        XE += np.outer(Xv, dp_b) + np.outer(Xdp, v_b + alpha * dp_b)
                        acc += 1
                # After each group r, exact block-ALS weight refresh for group r!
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
                top = np.argsort(evals)[::-1][:46]
                ev = np.maximum(evals[top], 0.0)
                W_list[r] = solve_triangular(L.T, evecs[:, top] * np.sqrt(ev)[None, :], lower=False)
                X_list[r] = W_list[r].T @ P_r
                G_tot = G_wo + X_list[r].T @ X_list[r]
            e2_cur = 1e3 * float(np.sqrt(max(0.0, np.sum((G_tot - T_64) ** 2))))
            de = e2_cur - e2_start
            print(f"    [{tag} sw={sw:2d}] ({time.time()-t_p:6.1f}s) acc={acc:4d} e2={e2_cur:.4f} mHa (de={de:+.4f})", flush=True)
            if acc == 0 or (sw >= 2 and abs(de) < 0.004):
                break
        w_out = np.stack(W_list, axis=0)
        return W_cur, w_out, e2_cur

    def jacobi_oc_gauge_crush(w_in, W_in, n_sweeps=12):
        w = w_in.copy()
        W = W_in.copy()
        Rt_, Bt_, Ct_ = w.shape
        def group_lam(wg, Wg):
            wB = Wg + wg.sum(axis=0)
            return 0.25 * float(np.sum((np.sum(np.abs(wg), axis=0) + np.abs(wB)) ** 2))
        lam0 = sum(group_lam(w[r], W[r]) for r in range(Rt_))
        angles = np.linspace(-np.pi / 4.0, np.pi / 4.0, 25)
        for _ in range(n_sweeps):
            improved = False
            for r in range(Rt_):
                wg, Wg = w[r], W[r]
                wB = Wg + wg.sum(axis=0)
                col_l1 = np.sum(np.abs(wg), axis=0) + np.abs(wB)
                order = np.argsort(-col_l1)
                for ii in range(Ct_):
                    i = int(order[ii])
                    for jj in range(ii + 1, min(Ct_, ii + 18)):
                        j = int(order[jj])
                        cur = col_l1[i] ** 2 + col_l1[j] ** 2
                        wi, wj = wg[:, i], wg[:, j]
                        Wi, Wj = Wg[i], Wg[j]
                        best_c, best_th = cur, 0.0
                        for th in angles:
                            if abs(th) < 1e-12:
                                continue
                            c, s = np.cos(th), np.sin(th)
                            ni = c * wi - s * wj
                            nj = s * wi + c * wj
                            nWi = c * Wi - s * Wj
                            nWj = s * Wi + c * Wj
                            li = float(np.sum(np.abs(ni)) + abs(nWi + np.sum(ni)))
                            lj = float(np.sum(np.abs(nj)) + abs(nWj + np.sum(nj)))
                            val = li * li + lj * lj
                            if val < best_c - 1e-10:
                                best_c, best_th = val, th
                        if best_th != 0.0:
                            c, s = np.cos(best_th), np.sin(best_th)
                            wg[:, i], wg[:, j] = c * wi - s * wj, s * wi + c * wj
                            Wg[i], Wg[j] = c * Wi - s * Wj, s * Wi + c * Wj
                            col_l1[i] = np.sum(np.abs(wg[:, i])) + abs(Wg[i] + np.sum(wg[:, i]))
                            col_l1[j] = np.sum(np.abs(wg[:, j])) + abs(Wg[j] + np.sum(wg[:, j]))
                            improved = True
            if not improved:
                break
        lam1 = sum(group_lam(w[r], W[r]) for r in range(Rt_))
        print(f"    [O(C) Jacobi] lam_h2: {lam0:.2f} -> {lam1:.2f} Ha", flush=True)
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

    def compile_partial_refit_verify(tag, W_all, w_init, W_init, recompile_slots):
        nonlocal best_verified
        stage = OUT / f"stage_{tag}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        # Copy verbatim V91 .kmb for ALL untouched slots!
        for sk in range(15):
            if sk not in recompile_slots:
                shutil.copy(V91_DIR / f"angle_k_{sk}.kmb", stage / f"angle_k_{sk}.kmb")
        z_new = dict(z_v91)
        z_new["angle_words"] = W_all.astype(z_v91["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(px_decode(W_all)[N:].reshape(9, 127, N), dtype=np.float64)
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
                        special_cols=[7, 14], time_limit=45.0, seed=si * 23 + sk, verbose=False,
                    )
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t, best_kmx = int(st_h8["toffolis"]), kmx_txt
                except Exception as exc:
                    print(f"    slot k={sk} seed {si} err: {exc}", flush=True)
            if best_kmx is None:
                print(f"  [{tag}] H8 slot {sk} failed!", flush=True)
                tried.append(dict(tag=tag, status="h8_fail", failed_slot=sk))
                save_summary()
                return False
            slot_tof[str(sk)] = best_t
            kp = kmx_dir / f"angle_k_{sk}.kmx"
            kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(stage / f"angle_k_{sk}.kmb"), format="kmb")
            print(f"    [{tag}] compiled k={sk}: {best_t} T", flush=True)

        # Save pre-refit candidate npz for downstream 16-class Affine Stage-B upgrades!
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
        tried.append(dict(tag=tag, recompile_slots=recompile_slots, slot_tof=slot_tof,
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
                best_verified = {**vres, "tag": tag, "recompile_slots": recompile_slots, "slot_tof": slot_tof}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(final_dir, bdir)
                print(f"  [{tag}] NEW BEST VERIFIED {float(score):,.2f} copied to {bdir}!!", flush=True)
        save_summary()
        return True

    def run_mission(tag, anchor_slot, target_slots, parity_mode, max_sweeps=14, max_min=45.0):
        print(f"\n================ MISSION {tag} (anchor={anchor_slot}, targets={target_slots}, mode={parity_mode}) ================", flush=True)
        W_init = build_wired_init(W_v91, anchor_slot, target_slots, parity_mode=parity_mode)
        nouts = check_slot_nouts(W_init, target_slots)
        print(f"  [{tag}] verified target NOUTs: {nouts}", flush=True)
        parity_per_slot = {}
        for idx_s, k in enumerate(target_slots):
            parity_per_slot[k] = 2 if (parity_mode == "H2_all" or (parity_mode == "H1_24_23" and idx_s >= 2)) else 1
        W_h, w_h, e2_h = run_wired_profx(tag, W_init, target_slots, parity_per_slot, max_sweeps=max_sweeps, max_min=max_min, target_mha=19.2)
        nouts_after = check_slot_nouts(W_h, target_slots)
        print(f"  [{tag}] post-profx NOUTs={nouts_after}, e2={e2_h:.4f} mHa", flush=True)
        # Exact wiring-preserving 1-body heal on rows 0..75 (keeps b0, b1-parity, gauge 100% intact!)
        U_all = px_decode(W_h)
        u_1b = U_all[:N].copy()
        u_2b = U_all[N:].reshape(9, 127, N)
        P_2b = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbc,rbm->rcm", w_h, P_2b)
        Xf = X_rc.reshape(9 * 46, M_pair)
        W_q = W64_v91.copy()
        W1 = W_h[:N].copy()
        slot_pair_masks_1b = {
            k: ([(0, 1), (0, 2), (1, 2), (3, 4)] if parity_per_slot[k] == 2 else [(i, j) for i in range(5) for j in range(i + 1, 5)])
            for k in target_slots
        }
        edit_cols_1b = [5 * k + j for k in target_slots for j in range(5)]
        for alt in range(6):
            wx_pair = (W_q.reshape(-1) @ Xf) * inv_pair_scale_64
            wx_mat = np.zeros((N, N), dtype=np.float64)
            wx_mat[pair_rows, pair_cols] = wx_pair
            wx_mat[pair_cols, pair_rows] = wx_pair
            h1_p = 0.5 * ((h1_base_64 - wx_mat) + (h1_base_64 - wx_mat).T)
            evals_1, evecs_1 = np.linalg.eigh(h1_p)
            ri, ci = linear_sum_assignment(-np.abs(u_1b @ evecs_1))
            perm = np.empty(N, dtype=np.int64)
            perm[ri] = ci
            lam_ord = evals_1[perm]
            H_rec = (u_1b.T * lam_ord[None, :]) @ u_1b
            for _ in range(3):
                for i in range(N):
                    lam_i = float(lam_ord[i])
                    if abs(lam_i) < 1e-12:
                        continue
                    ui = u_1b[i]
                    H_wo = H_rec - lam_i * np.outer(ui, ui)
                    D_i = h1_p - H_wo
                    row0 = W1[i]
                    l = i & 15
                    g_row = gauge_pat[l]
                    cands = [row0]
                    for c in edit_cols_1b:
                        wo = int(row0[c])
                        g_req, b0_req, b1_req = int(g_row[c]), wo & 1, (wo >> 1) & 1
                        for dv in (-4, 4, -8, 8):
                            wn = (wo + dv) % 128
                            if (((wn >> 6) ^ (wn >> 5)) & 1) == g_req and (wn & 1) == b0_req and ((wn >> 1) & 1) == b1_req:
                                rc = row0.copy(); rc[c] = wn; cands.append(rc)
                    for k in target_slots:
                        c0 = 5 * k
                        for (j1, j2) in slot_pair_masks_1b[k]:
                            c1, c2 = c0 + j1, c0 + j2
                            w1, w2 = int(row0[c1]), int(row0[c2])
                            v1s = [((w1 + d) % 128) for d in (-2, 2) if ((((w1 + d) % 128) >> 6 ^ ((w1 + d) % 128) >> 5) & 1) == int(g_row[c1])]
                            v2s = [((w2 + d) % 128) for d in (-2, 2) if ((((w2 + d) % 128) >> 6 ^ ((w2 + d) % 128) >> 5) & 1) == int(g_row[c2])]
                            for nw1 in v1s[:1]:
                                for nw2 in v2s[:1]:
                                    rc = row0.copy(); rc[c1] = nw1; rc[c2] = nw2; cands.append(rc)
                    C_arr = np.asarray(cands, dtype=np.int64)
                    uc = px_decode(C_arr)
                    scores = lam_i * np.sum(uc * (uc @ D_i), axis=1)
                    bi = int(np.argmax(scores))
                    if scores[bi] > lam_i * float(ui @ (D_i @ ui)) + 1e-12:
                        W1[i] = C_arr[bi]
                        u_1b[i] = uc[bi]
                        H_rec = H_wo + lam_i * np.outer(u_1b[i], u_1b[i])
            target_wx_pair = (h1_base_64 - H_rec)[pair_rows, pair_cols] * pair_scale_64
            W_cand = np.linalg.solve(Xf @ Xf.T + 1e-3 * np.eye(9 * 46), Xf @ target_wx_pair + 1e-3 * W_q.reshape(-1)).reshape(9, 46)
            W_h[:N] = W1
            st_a = eval_full(W_h, w_h, W_cand)
            st_b = eval_full(W_h, w_h, W_q)
            if st_a["e1_mha"] < st_b["e1_mha"] and st_a["e_gap"] > 3.915:
                W_q, st_b = W_cand, st_a
            print(f"    [{tag} 1b-alt={alt}] e1={st_b['e1_mha']:.4f} e2={st_b['e2_mha']:.4f} lam_eff={st_b['lam_eff']:.4f} E_gap={st_b['e_gap']:.5f}", flush=True)
            if st_b["e1_mha"] < 12.0:
                break
        W_h[:N] = W1
        nouts_after = check_slot_nouts(W_h, target_slots)
        print(f"  [{tag}] post-1b NOUTs={nouts_after}", flush=True)
        w_j, W_j = jacobi_oc_gauge_crush(w_h, W_q, n_sweeps=10)
        w_f, W_f, st_f = crush_lam_wW(W_h, w_j, W_j, max_iter=750)
        np.savez_compressed(OUT / f"cand_{tag}_postcrush.npz", angle_words=W_h, w=w_f, W=W_f,
                            e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]), lam_eff=np.float64(st_f["lam_eff"]))
        missions.append(dict(tag=tag, nouts=nouts_after, e2_profx=e2_h, post_crush=st_f))
        save_summary()
        if st_f["e2_mha"] <= 20.80 and st_f["e1_mha"] <= 20.80:
            compile_partial_refit_verify(tag, W_h, w_f, W_f, recompile_slots=target_slots)
        else:
            print(f"  [{tag}] post-crush e1={st_f['e1_mha']:.4f}, e2={st_f['e2_mha']:.4f} > 20.80, skipping compile.", flush=True)

    save_summary()
    # Mission 1: k=11..14 ONLY (NOUT=[23,23,23,23], 11/15 V91 loaders verbatim!)
    run_mission("M1_k11to14_rk23", anchor_slot=10, target_slots=[11, 12, 13, 14], parity_mode="H2_all", max_sweeps=14, max_min=45.0)
    # Mission 2: k=11..14 ONLY (NOUT=[24,24,23,23], gentler!)
    run_mission("M2_k11to14_rk2423", anchor_slot=10, target_slots=[11, 12, 13, 14], parity_mode="H1_24_23", max_sweeps=14, max_min=45.0)
    # Mission 3: k=8..14 (35 cols, ALL 7 slots NOUT=23!, 8/15 V91 loaders verbatim!)
    run_mission("M3_k8to14_rk23", anchor_slot=7, target_slots=[8, 9, 10, 11, 12, 13, 14], parity_mode="H2_all", max_sweeps=16, max_min=65.0)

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
    kdir = EXP / "kaggle_v91_wire_k11_profx"
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_v91_wire_k11_profx.py"
    py_path.write_text(code)
    py_compile.compile(str(py_path), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-v91-wire-k11-profx-20261203",
        "title": "qcc-chem-v91-wire-k11-profx-20261203",
        "code_file": "run_v91_wire_k11_profx.py",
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
    print(f"Built jiyujia/qcc-chem-v91-wire-k11-profx-20261203 -> {py_path} ({py_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

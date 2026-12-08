#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-affine-rk23-k9k3k12-20261203 v2 (PRIVATE CPU).

4 CRITICAL FIXES OVER v1 (which got M1_k9_rk23 raw e2=22.92 mHa, heal=21.38 mHa on just 5 cols!):
  1) Exact 1-body eigenvalue^2 weighting (100 * eval_1b[i]^2 * amp^2) in opt_hl -> protects big-eigenvalue
     1-body rows (prevents raw e1=52 mHa blowup!), PLUS exact wiring-preserving 1b-alt healing on rows 0..75!
  2) Procrustes O(C) orthogonal alignment Q_r to w64_v91[r] after every block-ALS update + O(C) Jacobi crush ->
     keeps lam_h2 ~ 270-275 Ha (lam_eff ~ 47.0!) instead of v1's 530 Ha (lam_eff=92) bug!
  3) Start profx DIRECTLY from (W_cur, w64_v91) (22.92 mHa, NOT ruined 24.41 mHa!), INCLUDE legal weight-2/4
     +/-2 b1-coset pair moves inside profx (12 sweeps!), and escalate to auxiliary H8 slots (W_8, W_12, W_13, W_14)
     ONLY if primary slot alone stays > 19.96 mHa!
  4) Upgraded 16-class Affine-Code Stage-B + Zero-pfix (compile_affine_slot) + H8 fallback + dfthc_refit +
     UNMODIFIED official dfthcsos/verify.py!
"""
import base64
import io
import json
import lzma
import py_compile
import tarfile
import zipfile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
REFIT_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/dfthc_refit/dfthc_refit.py")
GAUGE_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/dfthc_refit/gauge.py")
ZIP_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261203_v91_affine_stage_b/v91_affine_cpu.zip")


def build_code_lzma_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(ZIP_PATH, "r") as zf, tarfile.open(fileobj=buf, mode="w") as tf:
        for info in zf.infolist():
            if info.is_dir() or info.filename.startswith("family/") or info.filename.startswith("ir/"):
                continue
            data = zf.read(info.filename)
            ti = tarfile.TarInfo(name=info.filename)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for p in (REFIT_PATH, GAUGE_PATH):
            data = p.read_bytes()
            ti = tarfile.TarInfo(name=p.name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    comp = lzma.compress(buf.getvalue(), preset=9)
    b64 = base64.b64encode(comp).decode("ascii")
    print(f"Code bundle: tar={len(buf.getvalue()):,} bytes -> lzma={len(comp):,} bytes -> b64={len(b64):,} chars")
    return b64


SCRIPT = r'''#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-affine-rk23-k9k3k12-20261203 v2: Fixed 1b-weight + Procrustes O(C) + Legal b1 profx + Affine Stage B."""
import base64
import glob
import io
import json
import lzma
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment

B64_TOOLS = "__B64_TOOLS__"
SUMMARY_NAME = "v91_affine_rk23_v2_summary.json"
V91_SCORE = 249036178.11
E_GAP_MIN = 3.914898
N = 76
BROT = 7
MOD = 128
DELTA_ANG = np.pi / 64.0

OUT = Path("/kaggle/working")
TOOLS = OUT / "tools"


def extract_tools():
    TOOLS.mkdir(parents=True, exist_ok=True)
    raw = lzma.decompress(base64.b64decode(B64_TOOLS))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r") as tf:
        tf.extractall(TOOLS)
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))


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
        for h in sorted(glob.glob(pat, recursive=True)):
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
    extract_tools()

    for km_dir in ("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/kickmix",
                   "/kaggle/input/google-verifiable-quantum-circuit-compilation/kickmix"):
        if os.path.isdir(km_dir) and km_dir not in sys.path:
            sys.path.insert(0, km_dir)
    import kickmix
    print(f"kickmix loaded from: {kickmix.__file__}", flush=True)

    VERIF_DIR = find_verif_dir()
    V91_DIR = find_v91_dir()
    if str(VERIF_DIR) not in sys.path:
        sys.path.insert(0, str(VERIF_DIR))
    print(f"VERIF_DIR={VERIF_DIR}\nV91_DIR={V91_DIR}", flush=True)

    import dfthcsos.verify as V
    import dfthc_refit as dr
    import h8_standalone_brot as H8
    import affine_stage_b as ASB

    DEV = torch.device("cpu")
    z_v91 = dict(np.load(V91_DIR / "submission.npz", allow_pickle=False))
    inp = V.load_inputs(V91_DIR / "submission.npz")
    S_mat = np.asarray(inp.S, dtype=np.float64)
    beta1 = float(inp.beta_1)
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
    dm_dead = np.load(TOOLS / "qv2_dead_mask.npy", allow_pickle=False)
    A = len(W_v91)
    low_addr = np.arange(A) & 15
    banks_arr = np.arange(A) >> 4
    v91_gauge = ((W_v91 >> 6) ^ (W_v91 >> 5)) & 1
    gauge_pat = np.zeros((16, 75), dtype=np.int64)
    for l in range(16):
        gauge_pat[l] = v91_gauge[low_addr == l][0]

    def px_decode_and_amp(W_arr):
        ang = W_arr * DELTA_ANG
        cs, sn = np.cos(ang), np.sin(ang)
        u = np.zeros((len(W_arr), N), dtype=np.float64)
        u[:, 0] = 1.0
        amp = np.zeros((len(W_arr), 75), dtype=np.float64)
        for e in range(75):
            pe, ce = int(p_edges[e]), int(c_edges[e])
            up, uc = u[:, pe].copy(), u[:, ce].copy()
            amp[:, e] = np.abs(up)
            u[:, pe] = cs[:, e] * up - sn[:, e] * uc
            u[:, ce] = sn[:, e] * up + cs[:, e] * uc
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-15)
        return u, amp

    def px_decode(W_arr):
        W_arr = np.asarray(W_arr, dtype=np.int64)
        single = W_arr.ndim == 1
        if single:
            W_arr = W_arr[None, :]
        u, _ = px_decode_and_amp(W_arr)
        return u[0] if single else u

    def u_to_pair_rows(u_mat):
        return (u_mat[:, pair_rows] * u_mat[:, pair_cols]) * pair_scale_64[None, :]

    u_v91, amp_v91 = px_decode_and_amp(W_v91)

    # Precompute exact V91 1-body matched eigenvalues eval_1b[0..75] AND 2-body atom sensitivity ||w_b||^2!
    P_v91 = u_to_pair_rows(u_v91[N:]).reshape(9, 127, M_pair)
    X_v91 = np.einsum("rbm,rbc->rcm", P_v91, w64_v91)
    wx_v91 = np.einsum("rc,rcm->m", W64_v91, X_v91) * inv_pair_scale_64
    wx_mat0 = np.zeros((N, N), dtype=np.float64)
    wx_mat0[pair_rows, pair_cols] = wx_v91
    wx_mat0[pair_cols, pair_rows] = wx_v91
    h1_p0 = 0.5 * ((h1_base_64 - wx_mat0) + (h1_base_64 - wx_mat0).T)
    ev0, evec0 = np.linalg.eigh(h1_p0)
    ri0, ci0 = linear_sum_assignment(-np.abs(u_v91[:N] @ evec0))
    eval_1b_v91 = np.empty(N, dtype=np.float64)
    eval_1b_v91[ri0] = ev0[ci0]
    row_sens = np.ones(A, dtype=np.float64)
    # 1-body rows weighted by 200 * eval_1b^2 (so large eigenvalues get ZERO flips!)
    row_sens[:N] = 200.0 * (eval_1b_v91 ** 2 + 0.05)
    # 2-body rows weighted by ||w_b||^2 (so heavy 2-body atoms get protected!)
    w2_norm2 = np.sum(w64_v91 ** 2, axis=2).reshape(-1)
    row_sens[N:] = w2_norm2 / max(1e-12, float(np.mean(w2_norm2)))
    print(f"V91 1b |eval| max={np.abs(eval_1b_v91).max():.3f}, median={np.median(np.abs(eval_1b_v91)):.3f}", flush=True)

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

    def opt_hl(bit_arr, weight_arr):
        h = np.zeros(77, dtype=np.int64)
        l = np.zeros(16, dtype=np.int64)
        for _ in range(18):
            for b in range(77):
                m = banks_arr == b
                t = bit_arr[m] ^ l[low_addr[m]]
                w = weight_arr[m]
                h[b] = 1 if w[t == 1].sum() > w[t == 0].sum() else 0
            for lo in range(16):
                m = low_addr == lo
                t = bit_arr[m] ^ h[banks_arr[m]]
                w = weight_arr[m]
                l[lo] = 1 if w[t == 1].sum() > w[t == 0].sum() else 0
        return h[banks_arr] ^ l[low_addr]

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

    def apply_slot_drop(W_in, k, p2_mask, pairs):
        W = W_in.copy()
        c0 = 5 * k
        dk = W[:, c0:c0 + 5] ^ W[:, c0 - 5:c0]
        b1 = (dk >> 1) & 1
        pval = np.zeros(A, dtype=np.int64)
        for j in range(5):
            if (p2_mask >> j) & 1:
                pval ^= b1[:, j]
        cs = [
            row_sens * (
                np.where(dm_dead[:, c0 + a], 0.0, amp_v91[:, c0 + a] ** 2)
                + np.where(dm_dead[:, c0 + b], 0.0, amp_v91[:, c0 + b] ** 2)
            )
            for a, b in pairs
        ]
        cs_arr = np.stack(cs, axis=0)
        bidx = np.argmin(cs_arr, axis=0)
        wt = cs_arr[bidx, np.arange(A)]
        tgt = opt_hl(pval, wt)
        for adr in range(A):
            if pval[adr] != tgt[adr]:
                a, b = pairs[int(bidx[adr])]
                W[adr, c0 + a] = flip_b1(int(W[adr, c0 + a]), int(gauge_pat[adr & 15, c0 + a]))
                W[adr, c0 + b] = flip_b1(int(W[adr, c0 + b]), int(gauge_pat[adr & 15, c0 + b]))
        return W

    def procrustes_align(W_new_r, W_ref_r):
        """Find Q in O(C) minimizing ||W_new_r @ Q - W_ref_r||_F (leaves X^T X 100% invariant!)."""
        U_p, _, Vt_p = np.linalg.svd(W_new_r.T @ W_ref_r, full_matrices=False)
        return W_new_r @ (U_p @ Vt_p)

    def heal_profx_procrustes(tag, W_in, edit_slots, b1_masks_per_slot, max_sweeps=10, max_min=15.0, target_mha=19.6):
        """Wiring-preserving profx with legal b1 pair moves + Procrustes O(C) alignment to w64_v91!"""
        t_p = time.time()
        W_cur = W_in.copy()
        U_all = px_decode(W_cur)
        P_list = [u_to_pair_rows(U_all[N + r * 127:N + (r + 1) * 127]) for r in range(9)]
        W_list = [w64_v91[r].copy() for r in range(9)]
        X_list = [W_list[r].T @ P_list[r] for r in range(9)]
        G_tot = sum(X.T @ X for X in X_list)
        # Do 1 warm Procrustes-aligned ALS pass first so w_list immediately adapts to W_cur!
        for r in range(9):
            G_wo = G_tot - X_list[r].T @ X_list[r]
            R_r = T_64 - G_wo
            P_r = P_list[r]
            S_g = P_r @ P_r.T; S_g[np.diag_indices_from(S_g)] += 1e-11
            L = np.linalg.cholesky(S_g)
            M_r = P_r @ (R_r @ P_r.T); M_r = 0.5 * (M_r + M_r.T)
            Z = solve_triangular(L, solve_triangular(L, M_r, lower=True).T, lower=True)
            Z = 0.5 * (Z + Z.T)
            evals, evecs = np.linalg.eigh(Z)
            top = np.argsort(evals)[::-1][:46]
            W_raw = solve_triangular(L.T, evecs[:, top] * np.sqrt(np.maximum(evals[top], 0.0))[None, :], lower=False)
            W_list[r] = procrustes_align(W_raw, w64_v91[r])
            X_list[r] = W_list[r].T @ P_r
            G_tot = G_wo + X_list[r].T @ X_list[r]
        e2_cur = 1e3 * float(np.sqrt(max(0.0, np.sum((G_tot - T_64) ** 2))))
        print(f"    [{tag} post-ALS0] e2={e2_cur:.4f} mHa ({time.time()-t_p:.1f}s)", flush=True)

        edit_cols = [5 * k + j for k in edit_slots for j in range(5)]
        rng = np.random.default_rng(20261203)
        for sw in range(max_sweeps):
            if (time.time() - t_p) / 60.0 >= max_min or e2_cur <= target_mha:
                break
            e2_prev = e2_cur
            acc = 0
            for r in range(9):
                P_r, X_r, W_r = P_list[r], X_list[r], W_list[r]
                E_mat = G_tot - T_64
                XE = X_r @ E_mat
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
                    # 1) Single-col +/-4, +/-8 (preserves b0, b1, gauge!)
                    for c in edit_cols:
                        wo = int(row0[c])
                        g_req, b0_req, b1_req = int(g_row[c]), wo & 1, (wo >> 1) & 1
                        for dv in (-4, 4, -8, 8):
                            wn = (wo + dv) % 128
                            if (((wn >> 6) ^ (wn >> 5)) & 1) == g_req and (wn & 1) == b0_req and ((wn >> 1) & 1) == b1_req:
                                rc = row0.copy(); rc[c] = wn; cands.append(rc)
                    # 2) Legal b1-coset +/-2 moves!
                    for k in edit_slots:
                        c0 = 5 * k
                        for m in b1_masks_per_slot.get(k, []):
                            rc = row0.copy()
                            for j in range(5):
                                if (m >> j) & 1:
                                    rc[c0 + j] = flip_b1(int(row0[c0 + j]), int(g_row[c0 + j]))
                            cands.append(rc)
                    if not cands:
                        continue
                    C_arr = np.asarray(cands, dtype=np.int64)
                    pc = u_to_pair_rows(px_decode(C_arr))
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
                        dG = np.outer(v_b, dp_b); dG += dG.T; dG += alpha * np.outer(dp_b, dp_b)
                        G_tot += dG; E_mat += dG
                        XE += np.outer(wb, dpE[bi]) + np.outer(X_r @ v_b, dp_b) + np.outer(X_r @ dp_b, v_b + alpha * dp_b)
                        acc += 1
                # Procrustes-aligned exact block-ALS update!
                G_wo = G_tot - X_r.T @ X_r
                R_r = T_64 - G_wo
                S_g = P_r @ P_r.T; S_g[np.diag_indices_from(S_g)] += 1e-11
                L = np.linalg.cholesky(S_g)
                M_r = P_r @ (R_r @ P_r.T); M_r = 0.5 * (M_r + M_r.T)
                Z = solve_triangular(L, solve_triangular(L, M_r, lower=True).T, lower=True)
                Z = 0.5 * (Z + Z.T)
                evals, evecs = np.linalg.eigh(Z)
                top = np.argsort(evals)[::-1][:46]
                W_raw = solve_triangular(L.T, evecs[:, top] * np.sqrt(np.maximum(evals[top], 0.0))[None, :], lower=False)
                W_list[r] = procrustes_align(W_raw, w64_v91[r])
                X_list[r] = W_list[r].T @ P_r
                G_tot = G_wo + X_list[r].T @ X_list[r]
            e2_cur = 1e3 * float(np.sqrt(max(0.0, np.sum((G_tot - T_64) ** 2))))
            print(f"    [{tag} heal sw={sw:2d}] ({time.time()-t_p:5.1f}s) acc={acc:4d} e2={e2_cur:.4f} mHa (de={e2_cur-e2_prev:+.4f})", flush=True)
            if acc == 0 or (sw >= 2 and abs(e2_cur - e2_prev) < 0.005):
                break
        return W_cur, np.stack(W_list, axis=0), e2_cur

    def heal_1body_wired(tag, W_in, w_in, edit_slots, b1_masks_per_slot):
        """Heal 1-body rows 0..75 using legal moves strictly inside edit_slots + ridge fit W_q!"""
        W_cur = W_in.copy()
        W1 = W_cur[:N].copy()
        U_all = px_decode(W_cur)
        u_1b = U_all[:N].copy()
        P_2b = u_to_pair_rows(U_all[N:]).reshape(9, 127, M_pair)
        X_rc = np.einsum("rbm,rbc->rcm", P_2b, w_in)
        Xf = X_rc.reshape(9 * 46, M_pair)
        # Initialize W_q by matching V91's wx_v91 in the Procrustes-aligned basis!
        W_q = W64_v91.copy()
        edit_cols = [5 * k + j for k in edit_slots for j in range(5)]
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
                    g_row = gauge_pat[i & 15]
                    cands = [row0]
                    for c in edit_cols:
                        wo = int(row0[c])
                        g_req, b0_req, b1_req = int(g_row[c]), wo & 1, (wo >> 1) & 1
                        for dv in (-4, 4, -8, 8):
                            wn = (wo + dv) % 128
                            if (((wn >> 6) ^ (wn >> 5)) & 1) == g_req and (wn & 1) == b0_req and ((wn >> 1) & 1) == b1_req:
                                rc = row0.copy(); rc[c] = wn; cands.append(rc)
                    for k in edit_slots:
                        c0 = 5 * k
                        for m in b1_masks_per_slot.get(k, []):
                            rc = row0.copy()
                            for j in range(5):
                                if (m >> j) & 1:
                                    rc[c0 + j] = flip_b1(int(row0[c0 + j]), int(g_row[c0 + j]))
                            cands.append(rc)
                    C_arr = np.asarray(cands, dtype=np.int64)
                    uc = px_decode(C_arr)
                    scores = lam_i * np.sum(uc * (uc @ D_i), axis=1)
                    bi = int(np.argmax(scores))
                    if scores[bi] > lam_i * float(ui @ (D_i @ ui)) + 1e-12:
                        W1[i] = C_arr[bi]
                        u_1b[i] = uc[bi]
                        H_rec = H_wo + lam_i * np.outer(u_1b[i], u_1b[i])
            target_wx_pair = (h1_base_64 - H_rec)[pair_rows, pair_cols] * pair_scale_64
            W_cand = np.linalg.solve(Xf @ Xf.T + 1e-2 * np.eye(9 * 46), Xf @ target_wx_pair + 1e-2 * W_q.reshape(-1)).reshape(9, 46)
            W_cur[:N] = W1
            st_a = eval_full(W_cur, w_in, W_cand)
            st_b = eval_full(W_cur, w_in, W_q)
            if st_a["e1_mha"] < st_b["e1_mha"] and st_a["e_gap"] > 3.915:
                W_q, st_b = W_cand, st_a
            print(f"    [{tag} 1b-alt={alt}] e1={st_b['e1_mha']:.4f} e2={st_b['e2_mha']:.4f} lam_eff={st_b['lam_eff']:.4f} E_gap={st_b['e_gap']:.5f}", flush=True)
            if st_b["e1_mha"] < 15.0:
                break
        W_cur[:N] = W1
        return W_cur, W_q

    def jacobi_oc_gauge_crush(w_in, W_in, n_sweeps=8):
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

    def crush_lam_wW(W_all, w_in, W_in, max_iter=600):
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

    def compile_slot_best(W_all, sk, v91_t):
        best_kmx, best_t, method = None, 10 ** 9, "none"
        spec_list = [[7, 14], [6, 9], [11, 3], [5, 13]]
        for si, sp in enumerate(spec_list):
            try:
                _ir, kmx_txt, st = ASB.compile_affine_slot(
                    W_all, sk, special_cols=sp, max_toffolis=v91_t + 3,
                    terminal_counts=(1, 2), seed=si * 37 + sk,
                    time_limit=120.0, mu_seconds=20, verbose=False,
                )
                if st["qubits"] <= 128 and st["toffolis"] < best_t:
                    best_t, best_kmx, method = int(st["toffolis"]), kmx_txt, f"affine({sp})"
                    print(f"      k={sk} affine({sp}) seed={si}: {best_t} T (pfix={st.get('pfix')})", flush=True)
                    if best_t <= v91_t - 4:
                        break
            except Exception as exc:
                print(f"      k={sk} affine({sp}) miss: {str(exc)[:100]}", flush=True)
        for si in range(5):
            try:
                _ir, kmx_txt, st = H8.compile_slot(
                    W_all, sk, batch_size=5, brot=7,
                    special_cols=[7, 14], time_limit=55.0, seed=si * 29 + sk, verbose=False,
                )
                if st["qubits"] <= 128 and st["toffolis"] < best_t:
                    best_t, best_kmx, method = int(st["toffolis"]), kmx_txt, f"h8(s={si})"
            except Exception as exc:
                print(f"      k={sk} h8 s={si} err: {str(exc)[:80]}", flush=True)
        return best_kmx, best_t, method

    V91_SLOT_T = {0: 245, 1: 240, 2: 213, 3: 212, 4: 212, 5: 240, 6: 213, 7: 240, 8: 205, 9: 212, 10: 212, 11: 240, 12: 209, 13: 206, 14: 205}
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

    def run_rk23_mission(tag, drop_specs, heal_slots, b1_masks_per_slot, recompile_slots):
        nonlocal best_verified
        print(f"\n================ MISSION {tag} (heal={heal_slots}, recompile={recompile_slots}) ================", flush=True)
        W_cur = W_v91.copy()
        for (k, p2_mask, pairs) in drop_specs:
            W_cur = apply_slot_drop(W_cur, k, p2_mask, pairs)
        nouts = check_slot_nouts(W_cur, recompile_slots)
        du = np.linalg.norm(px_decode(W_cur) - u_v91, axis=1)
        st0 = eval_full(W_cur, w64_v91, W64_v91)
        print(f"  [{tag}] NOUTs={nouts} rms(du)={np.sqrt(np.mean(du**2)):.5f} raw: e1={st0['e1_mha']:.4f} e2={st0['e2_mha']:.4f} lam_eff={st0['lam_eff']:.5f}", flush=True)

        # Heal 2-body via Procrustes-aligned wiring-preserving profx starting from w64_v91!
        W_cur, w_h, e2_h = heal_profx_procrustes(tag, W_cur, heal_slots, b1_masks_per_slot, max_sweeps=10, max_min=18.0, target_mha=19.55)
        # Heal 1-body on rows 0..75!
        W_cur, W_q = heal_1body_wired(tag, W_cur, w_h, heal_slots, b1_masks_per_slot)
        # O(C) Jacobi crush + Spectral FastE2Sq crush_lam_wW!
        w_j, W_j = jacobi_oc_gauge_crush(w_h, W_q, n_sweeps=8)
        w_f, W_f, st_f = crush_lam_wW(W_cur, w_j, W_j, max_iter=750)
        nouts = check_slot_nouts(W_cur, recompile_slots)
        print(f"  [{tag}] post-crush e1={st_f['e1_mha']:.4f} e2={st_f['e2_mha']:.4f} lam_eff={st_f['lam_eff']:.5f} NOUTs={nouts}", flush=True)
        missions.append(dict(tag=tag, nouts=nouts, raw=st0, e2_profx=e2_h, post_crush=st_f))
        save_summary()
        if st_f["e2_mha"] > 20.02 or st_f["e1_mha"] > 20.02:
            print(f"  [{tag}] post-crush > 20.02 mHa, skipping compile.", flush=True)
            return

        stage = OUT / f"stage_{tag}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        for sk in range(15):
            if sk not in recompile_slots:
                shutil.copy(V91_DIR / f"angle_k_{sk}.kmb", stage / f"angle_k_{sk}.kmb")
        z_new = dict(z_v91)
        z_new["angle_words"] = W_cur.astype(z_v91["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(px_decode(W_cur)[N:].reshape(9, 127, N), dtype=np.float64)
        z_new["W"] = np.ascontiguousarray(w_f, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_f + w_f.sum(axis=1), dtype=np.float64)
        if "offset_W" in z_new:
            z_new["offset_W"] = np.ascontiguousarray(W_f, dtype=np.float64)
        dr.write_npz(stage / "submission.npz", z_new)

        kmx_dir = OUT / f"kmx_{tag}"
        kmx_dir.mkdir(parents=True, exist_ok=True)
        slot_tof = {}
        delta_t_pass = 0
        for sk in sorted(recompile_slots):
            best_kmx, best_t, method = compile_slot_best(W_cur, sk, V91_SLOT_T[sk])
            if best_kmx is None:
                tried.append(dict(tag=tag, status="compile_fail", failed_slot=sk))
                save_summary()
                return
            slot_tof[str(sk)] = dict(T=best_t, v91_T=V91_SLOT_T[sk], method=method)
            delta_t_pass += (best_t - V91_SLOT_T[sk])
            kp = kmx_dir / f"angle_k_{sk}.kmx"
            kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(stage / f"angle_k_{sk}.kmb"), format="kmb")
            print(f"    [{tag}] k={sk}: {best_t} T (V91={V91_SLOT_T[sk]} T, delta={best_t - V91_SLOT_T[sk]:+d}) via {method}", flush=True)
        print(f"  [{tag}] TOTAL delta_T/pass = {delta_t_pass:+d} (new T_pass={3304 + delta_t_pass})", flush=True)

        final_dir = stage
        refit_b = OUT / f"refitB_{tag}"
        if refit_b.exists():
            shutil.rmtree(refit_b)
        try:
            rep_b = dr.run(stage, refit_b, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                           arm="B", rounds=12, max_evals=1200, kick_rounds=4, e2t=19.99992, gap_margin=1e-7,
                           threads=4, gauge_procs=4, verify_after=False)
            (OUT / f"refit_{tag}_B.json").write_text(json.dumps(rep_b, indent=2, default=str))
            after_b = rep_b.get("after") or {}
            print(f"  [{tag}] refitB: passes={rep_b.get('after_passes')} after={after_b}", flush=True)
            if rep_b.get("after_passes"):
                final_dir = refit_b / "dfthcsos"
                refit_a = OUT / f"refitA_{tag}"
                if refit_a.exists():
                    shutil.rmtree(refit_a)
                try:
                    rep_a = dr.run(final_dir, refit_a, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                                   arm="A", rounds=8, max_evals=800, kick_rounds=3, e2t=19.99992, gap_margin=1e-7,
                                   threads=4, gauge_procs=4, verify_after=False)
                    if rep_a.get("after_passes"):
                        final_dir = refit_a / "dfthcsos"
                except Exception as exc:
                    print(f"  [{tag}] arm=A warn: {exc}", flush=True)
        except Exception as exc:
            print(f"  [{tag}] refitB err: {exc}", flush=True)

        vres = official_verify(final_dir)
        (OUT / f"official_{tag}.json").write_text(json.dumps(vres, indent=2, default=str))
        score = vres.get("score")
        delta = None if score is None else float(score) - V91_SCORE
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={vres.get('status')} score={score} delta={delta} lam_eff={vres.get('lambda_eff')} T={vres.get('toffoli_count')} Q={vres.get('num_qubits')} ***", flush=True)
        tried.append(dict(tag=tag, recompile_slots=recompile_slots, slot_tof=slot_tof, delta_t_pass=delta_t_pass,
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
                print(f"  [{tag}] NEW BEST VERIFIED {float(score):,.2f} -> {bdir}!!", flush=True)
        save_summary()

    save_summary()
    P_6 = [(i, j) for i in (0, 1, 2) for j in (3, 4)]
    # Legal b1 masks in ker(H_new) & ker(H_{k+1}):
    # k=9 with H_9_new=[11111, 00111], H_10=[11111] -> weight-2 pairs: (0,1),(0,2),(1,2),(3,4) = [3,5,6,24]!
    # k=3 with H_3_new=[11111, 00111], H_4=[11111]  -> [3,5,6,24]!
    # k=12 with H_12_new=[11111, 00011], H_13=[01110, 10101] -> [0b11011] = [27]!
    # k=14 with H_14_new=[00111, 11011, 01001] -> [0b11011, 0b01110, 0b10101] = [27, 14, 21]!
    # Aux safe legal masks on untouched H8 slots: W_8=[10,17], W_13=[13,22], W_14_orig=[3,24]
    K_9_NEW = [0b00011, 0b00101, 0b00110, 0b11000]
    K_3_NEW = [0b00011, 0b00101, 0b00110, 0b11000]
    K_12_NEW = [0b11011]
    K_14_NEW = [0b11011, 0b01110, 0b10101]
    AUX_MASKS = {2: [3, 5, 6, 9, 10, 12, 17, 18, 20, 24], 3: [3, 5, 6, 9, 10, 12, 17, 18, 20, 24], 8: [10, 17], 12: [10, 17], 13: [13, 22], 14: [3, 24]}

    # M1: k=9 ONLY (13/15 V91 loaders verbatim!)
    run_rk23_mission("M1_k9_rk23_only", [(9, 0b00111, P_6)], [9], {9: K_9_NEW}, [9, 10])
    # M2: k=9 dropped + heal on W_8, W_9, W_12, W_13, W_14 (25 cols! W_8 safe mask w/ H_9_new is [27]!)
    run_rk23_mission("M2_k9_rk23_heal25", [(9, 0b00111, P_6)], [8, 9, 12, 13, 14], {8: [27], 9: K_9_NEW, 12: [10, 17], 13: [13, 22], 14: [3, 24]}, [8, 9, 10, 12, 13, 14])
    # M3: k=3 ONLY (13/15 verbatim!)
    run_rk23_mission("M3_k3_rk23_only", [(3, 0b00111, P_6)], [3], {3: K_3_NEW}, [3, 4])
    # M4: k=14 ONLY (NOUT 23->22, 14/15 verbatim!)
    run_rk23_mission("M4_k14_rk22_only", [(14, 0b01001, [(0, 1), (3, 4)])], [14], {14: K_14_NEW}, [14])
    # M5: k=14 dropped + heal on W_2, W_3, W_8, W_9, W_12, W_13, W_14 (35 cols! k=2,3,8,9,12,13 keep NOUT; k=14->22!)
    run_rk23_mission("M5_k14_rk22_heal35", [(14, 0b01001, [(0, 1), (3, 4)])], [2, 3, 8, 9, 12, 13, 14],
                     {2: AUX_MASKS[2], 3: AUX_MASKS[3], 8: [10, 17], 9: AUX_MASKS[2], 12: [10, 17], 13: [13, 22], 14: K_14_NEW},
                     [2, 3, 4, 8, 9, 10, 12, 13, 14])
    # M6: STACKED k=9 + k=3 + k=12 + k=14 (35 cols heal! W_2 uses K_3_NEW, W_8 uses [27]!)
    run_rk23_mission("M6_stack_k3_k9_k12_k14",
                     [(3, 0b00111, P_6), (9, 0b00111, P_6), (12, 0b00011, [(1, 3), (0, 4)]), (14, 0b01001, [(0, 1), (3, 4)])],
                     [2, 3, 8, 9, 12, 13, 14],
                     {2: K_3_NEW, 3: K_3_NEW, 8: [27], 9: K_9_NEW, 12: K_12_NEW, 13: [13, 22], 14: K_14_NEW},
                     [2, 3, 4, 8, 9, 10, 12, 13, 14])

    save_summary()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified: {best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    b64 = build_code_lzma_b64()
    code = SCRIPT.replace("__B64_TOOLS__", b64)
    kdir = EXP / "kaggle_jiyujia_v91_affine_rk23"
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_v91_affine_rk23.py"
    py_path.write_text(code)
    py_compile.compile(str(py_path), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-v91-affine-rk23-k9k3k12-20261203",
        "title": "qcc-chem-v91-affine-rk23-k9k3k12-20261203",
        "code_file": "run_v91_affine_rk23.py",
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
    print(f"Built jiyujia/qcc-chem-v91-affine-rk23-k9k3k12-20261203 v2 -> {py_path} ({py_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

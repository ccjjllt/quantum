#!/usr/bin/env python3
"""Parameterized builder for TURBO v2 GN-Preconditioned FP64 L-BFGS Homotopy Kaggle CPU kernels.

Key breakthroughs over v1/v2:
1. 100% FP64 FastE2Sq custom torch.autograd.Function + torch.bmm:
   - Diagonalizes T_64 once on Kaggle CPU at startup.
   - If spectral truncation to delta_tail <= 1e-5 Ha (0.01 mHa) has L_pos <= 1400, computes
     e2_sq = ||X X^T||_F^2 - 2||X V_+||_F^2 + 2||X V_-||_F^2 + ||T_approx||_F^2
     with exact custom backward 4*(G@X - Z_+@V_+^T + Z_-@V_-^T) -> 5x-10x faster than X^T X - T!
   - Otherwise uses exact full-T custom autograd (G=X@X^T, XT=X@T, grad=4*(G@X - XT)) -> 3x faster, 0 M*M allocs!
2. Zero FP32 precision stalls (pure FP64 Stage 0 + periodic exact 0-error O(C) Jacobi).
3. Embeds ALL THREE tools (dfthc_refit.py, h8_standalone_brot.py, gauge.py).
4. Relaxed Stage 0 / Homotopy lam_cap so high-resource-savings shapes (dTQ = -10%..-24%) achieve deep
   e2_cont <= 11 mHa and clean 7-bit & 6-bit lattice convergence, followed by O(C) Jacobi + tightened
   crush_lam_wW_b + dfthc_refit (arm=B + A) + UNMODIFIED official dfthcsos/verify.py!
"""
import argparse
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
"""__SLUG__: TURBO FP64 FastE2Sq L-BFGS + O(C) Jacobi -> GN-Preconditioned FP64 L-BFGS Homotopy (brot=7 & 6)."""
import base64
import glob
import gzip
import json
import os
import shutil
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment

B64_REFIT = "__B64_REFIT__"
B64_H8 = "__B64_H8__"
B64_GAUGE = "__B64_GAUGE__"

CFG = __CFG_JSON__
SUMMARY_NAME = CFG["summary_name"]
V91_SCORE = 249036178.11
E_GAP_MIN = 3.914898
N = 76
Rt = int(CFG["R"])
Bt = int(CFG["B"])
Ct = int(CFG["C"])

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
    raise FileNotFoundError("verifiers/dfthcsos/verify.py not found under /kaggle/input")


def locate_file(fname: str) -> Path | None:
    if not fname:
        return None
    hits = [h for h in glob.glob(f"/kaggle/input/**/{fname}", recursive=True) if os.path.isfile(h)]
    if not hits:
        return None
    hits.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return Path(hits[0])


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

    v91_hits = [
        Path(h) for h in sorted(glob.glob("/kaggle/input/**/submission.npz", recursive=True))
        if os.path.isfile(h) and ("v91_base" in h or "v91-prune" in h or "gpu-turbo-v2" in h)
    ]
    v91_npz = None
    for cand_p in v91_hits + [Path(h) for h in sorted(glob.glob("/kaggle/input/**/submission.npz", recursive=True)) if os.path.isfile(h)]:
        try:
            with np.load(cand_p, allow_pickle=False) as zc:
                if "angle_words" in zc and zc["angle_words"].shape[0] == N + 9 * 127:
                    v91_npz = cand_p
                    break
        except Exception:
            continue
    assert v91_npz is not None, "v91 submission.npz (1219 rows) not found!"
    print(f"CFG={json.dumps(CFG)}\nVERIF_DIR={VERIF_DIR}\nV91_NPZ={v91_npz}", flush=True)
    z_base = {k: v for k, v in np.load(v91_npz, allow_pickle=False).items()}
    inp = V.load_inputs(v91_npz)

    W_v91 = z_base["angle_words"].astype(np.int64)
    edges_list = [(int(p), int(c)) for p, c in z_base["tree_edges"]]
    w64_v91 = inp.w.astype(np.float64)
    W64_v91 = inp.W.astype(np.float64)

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

    # Build fast FP64 E2Sq operator (spectral if L_pos <= 1400 for delta_tail <= 1e-5 Ha, else exact full-T)
    t_eig0 = time.time()
    eig_T, vec_T = np.linalg.eigh(T_64)
    norm_T_sq_exact = float(np.sum(eig_T * eig_T))
    pos_idx = np.flatnonzero(eig_T > 0.0)[::-1]  # descending
    neg_idx = np.flatnonzero(eig_T < -1e-8)
    pos_sq = eig_T[pos_idx] ** 2
    tail_sq = np.cumsum(pos_sq[::-1])[::-1]  # tail_sq[k] = sum_{j>=k} pos_sq[j]
    # Find smallest L_pos such that sum_{j>=L_pos} pos_sq[j] <= (1e-5)^2 = 1e-10
    keep_mask = tail_sq > 1e-10
    L_pos = int(np.sum(keep_mask))
    if L_pos < len(pos_idx):
        delta_tail = float(np.sqrt(tail_sq[L_pos]))
    else:
        delta_tail = 0.0
    use_spectral = L_pos <= 1400
    if use_spectral:
        V_pos_np = np.ascontiguousarray(vec_T[:, pos_idx[:L_pos]] * np.sqrt(eig_T[pos_idx[:L_pos]])[None, :], dtype=np.float64)
        V_neg_np = np.ascontiguousarray(vec_T[:, neg_idx] * np.sqrt(-eig_T[neg_idx])[None, :], dtype=np.float64) if len(neg_idx) else np.zeros((M_pair, 0), dtype=np.float64)
        norm_T_app_sq = float(np.sum(eig_T[pos_idx[:L_pos]] ** 2) + np.sum(eig_T[neg_idx] ** 2))
        V_pos_t64 = torch.from_numpy(V_pos_np).to(DEV)
        V_neg_t64 = torch.from_numpy(V_neg_np).to(DEV)
        norm_T_sq_t64 = torch.tensor(norm_T_app_sq, dtype=torch.float64, device=DEV)
        print(f"[FastE2Sq] SPECTRAL mode ({time.time()-t_eig0:.2f}s): L_pos={L_pos}, L_neg={len(neg_idx)}, delta_tail={delta_tail*1e3:.5f} mHa", flush=True)
    else:
        norm_T_sq_t64 = torch.tensor(norm_T_sq_exact, dtype=torch.float64, device=DEV)
        print(f"[FastE2Sq] EXACT FULL-T mode ({time.time()-t_eig0:.2f}s): L_pos={L_pos} > 1400 (delta_tail={delta_tail*1e3:.5f} mHa)", flush=True)

    def fast_e2_sq(Xf_t):
        if use_spectral:
            return SpectralE2Sq.apply(Xf_t, V_pos_t64, V_neg_t64, norm_T_sq_t64)
        return ExactFullE2Sq.apply(Xf_t, T_t64, norm_T_sq_t64)

    # Tiny <0.05s self-verification of FastE2Sq value & gradient
    with torch.enable_grad():
        x_chk = torch.randn((8, M_pair), dtype=torch.float64, device=DEV, requires_grad=True)
        v_fast = fast_e2_sq(x_chk)
        g_fast = torch.autograd.grad(v_fast, x_chk)[0]
        x_ref = x_chk.detach().clone().requires_grad_(True)
        v_ref = torch.sum((x_ref.T @ x_ref - T_t64) ** 2)
        g_ref = torch.autograd.grad(v_ref, x_ref)[0]
        dv = abs(float(v_fast.item() - v_ref.item()))
        dg = float(torch.linalg.norm(g_fast - g_ref).item())
        print(f"[FastE2Sq self-check] |dv|={dv:.3e}, ||dg||={dg:.3e}", flush=True)
        assert dg < 1e-2, f"FastE2Sq gradient mismatch: dg={dg}"
        del x_chk, x_ref, v_fast, g_fast, v_ref, g_ref

    def decode_theta_np(theta_np):
        v = np.zeros((theta_np.shape[0], N), dtype=np.float64)
        v[:, 0] = 1.0
        cs, sn = np.cos(theta_np), np.sin(theta_np)
        for j, (p, c) in enumerate(edges_list):
            vp, vc = v[:, p].copy(), v[:, c].copy()
            v[:, p] = cs[:, j] * vp - sn[:, j] * vc
            v[:, c] = sn[:, j] * vp + cs[:, j] * vc
        return v

    def decode_theta_torch64(th_t):
        n = th_t.shape[0]
        cols = [torch.ones(n, dtype=torch.float64, device=DEV)] + [
            torch.zeros(n, dtype=torch.float64, device=DEV) for _ in range(N - 1)
        ]
        cs, sn = torch.cos(th_t), torch.sin(th_t)
        for j, (p, c) in enumerate(edges_list):
            vp, vc = cols[p], cols[c]
            cols[p] = cs[:, j] * vp - sn[:, j] * vc
            cols[c] = sn[:, j] * vp + cs[:, j] * vc
        return torch.stack(cols, dim=1)

    def encode_u_cont(u_np):
        v = u_np.astype(np.float64).copy()
        v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
        th = np.zeros((len(v), N - 1), dtype=np.float64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]
            vp, vc = v[:, p].copy(), v[:, c].copy()
            ang = np.arctan2(vc, vp) % (2.0 * np.pi)
            th[:, j] = ang
            cs, sn = np.cos(ang), np.sin(ang)
            v[:, p] = cs * vp + sn * vc
            v[:, c] = -sn * vp + cs * vc
        return th

    def px_atoms(u_arr):
        return (u_arr[:, pair_rows] * u_arr[:, pair_cols] * pair_scale_64).T

    def px_unpack(v_vec):
        a = np.empty((N, N), dtype=np.float64)
        a[pair_rows, pair_cols] = a[pair_cols, pair_rows] = v_vec / pair_scale_64
        return a

    def px_decode_b(k_arr, brot):
        mod = 1 << brot
        return decode_theta_np((k_arr % mod).astype(np.float64) * (2.0 * np.pi / mod))

    def px_snap_b(u_arr, brot):
        mod = 1 << brot
        delta = 2.0 * np.pi / mod
        v = u_arr.astype(np.float64).copy()
        v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
        k = np.empty((len(v), N - 1), dtype=np.int64)
        for j in range(N - 2, -1, -1):
            a, b = edges_list[j]
            t = np.rint(np.arctan2(v[:, b], v[:, a]) / delta).astype(np.int64)
            k[:, j] = t % mod
            cs, sn = np.cos(t * delta), np.sin(t * delta)
            va, vb = v[:, a].copy(), v[:, b].copy()
            v[:, a] = va * cs + vb * sn
            v[:, b] = -va * sn + vb * cs
        return k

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

    def jacobi_oc_gauge_crush(w_in, W_in, n_sweeps=10):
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
        print(f"    [O(C) Jacobi] lam_h2: {lam0:.2f} -> {lam1:.2f} Ha", flush=True)
        return w, W

    def eval_2b_u(u_np, w_np, W_np):
        Rt_, Bt_, Ct_ = w_np.shape
        u = u_np / np.maximum(np.linalg.norm(u_np, axis=-1, keepdims=True), 1e-12)
        P = (u[:, :, pair_rows] * u[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X = np.einsum("rbm,rbc->rcm", P, w_np).reshape(Rt_ * Ct_, M_pair)
        e2 = 1000.0 * float(np.linalg.norm(X.T @ X - T_64))
        wB = W_np + w_np.sum(axis=1)
        lh2 = float(0.25 * np.sum((np.sum(np.abs(w_np), axis=1) + np.abs(wB)) ** 2))
        return e2, lh2

    def compute_gn_diag_h(th_np, w_np):
        Rt_, Bt_, Ct_ = w_np.shape
        N2 = Rt_ * Bt_
        u_all = decode_theta_np(th_np)
        P_all = (u_all[:, pair_rows] * u_all[:, pair_cols]) * pair_scale_64[None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P_all.reshape(Rt_, Bt_, M_pair), w_np)
        h_out = np.empty((N2, N - 1), dtype=np.float64)
        half_pi_eye = (0.5 * np.pi) * np.eye(N - 1, dtype=np.float64)
        for idx in range(N2):
            r, b = idx // Bt_, idx % Bt_
            u = u_all[idx]
            z = w_np[r, b] @ X_rc[r]
            zz = float(z @ z)
            Zu = px_unpack(z) @ u
            J = 0.5 * (decode_theta_np(th_np[idx][None, :] + half_pi_eye) - decode_theta_np(th_np[idx][None, :] - half_pi_eye))
            h_out[idx] = 4.0 * zz * np.sum(J * J, axis=1) + 8.0 * (J @ Zu) ** 2
        return h_out

    def eval_hard_shadow(W2_int, w_init, C_use, brot, sweeps=4):
        Rt_, Bt_, _ = w_init.shape
        words_l = [W2_int[r * Bt_:(r + 1) * Bt_].copy() for r in range(Rt_)]
        P_l = [px_atoms(px_decode_b(words_l[r], brot)) for r in range(Rt_)]
        X_raw = [P_l[r] @ w_init[r] for r in range(Rt_)]
        e_raw = 1000.0 * float(np.linalg.norm(np.hstack(X_raw) @ np.hstack(X_raw).T - T_64))
        w_l = [w_init[r].copy() for r in range(Rt_)]
        X_l = [x.copy() for x in X_raw]
        for _ in range(sweeps):
            for r in range(Rt_):
                other = np.hstack([x for s, x in enumerate(X_l) if s != r])
                D = T_64 - other @ other.T
                Qf, Rf, _, _, Gf, _ = px_build_group_state(P_l[r], D)
                w_l[r], X_l[r] = px_fit_from_state(Qf, Rf, Gf, C_use, X_l[r])
        e_fit = 1000.0 * float(np.linalg.norm(np.hstack(X_l) @ np.hstack(X_l).T - T_64))
        return e_raw, e_fit, words_l, P_l, w_l, X_l

    best_verified = None
    tried = []
    missions = []

    def save_summary():
        (OUT / SUMMARY_NAME).write_text(
            json.dumps(dict(cfg=CFG, best_verified=best_verified, tried=tried, missions=missions, elapsed_s=round(time.time() - t0, 2)), indent=2, default=str)
        )

    save_summary()

    # =========================================================================
    # STEP 0: Warm-resume or Orthogonal Pivoted-Cholesky Init for (Rt, Bt, Ct)
    # =========================================================================
    p_warm = locate_file(CFG.get("warm_file", ""))
    if p_warm is not None:
        dw = np.load(p_warm)
        u_cur = dw["u_2b"].astype(np.float64).copy()
        w_cur = dw["w"].astype(np.float64).copy()
        W_cur = dw["W"].astype(np.float64).copy()
        assert w_cur.shape == (Rt, Bt, Ct), f"Warm shape {w_cur.shape} != {(Rt, Bt, Ct)}"
        w_cur, W_cur = jacobi_oc_gauge_crush(w_cur, W_cur, n_sweeps=10)
        e2_0, lh2_0 = eval_2b_u(u_cur, w_cur, W_cur)
        print(f"=== WARM-RESUMED {p_warm}: e2={e2_0:.4f} mHa, lam_h2={lh2_0:.2f} Ha ===", flush=True)
    else:
        u_v91_2b = decode_theta_np(W_v91[N:].astype(np.float64) * (np.pi / 64.0))
        P_v91_all = px_atoms(u_v91_2b)
        avail = np.ones(len(u_v91_2b), dtype=bool)
        u_list, P_list, w_list, X_list = [], [], [], []
        D_rem = T_64.copy()
        rng_init = np.random.default_rng(int(CFG["seed"]))
        for r in range(Rt):
            cand_idx = np.flatnonzero(avail)
            P_orth = P_v91_all[:, cand_idx].copy() if len(cand_idx) else np.zeros((M_pair, 0))
            DP_orth = D_rem @ P_orth if len(cand_idx) else np.zeros((M_pair, 0))
            chosen_local, chosen_u, chosen_P = [], [], []
            for _ in range(Bt):
                nrms2 = np.sum(P_orth * P_orth, axis=0) if P_orth.shape[1] else np.zeros(0)
                ok = nrms2 > 0.0225
                if chosen_local:
                    ok[chosen_local] = False
                if np.any(ok):
                    ok_idx = np.flatnonzero(ok)
                    ray = np.sum(P_orth[:, ok_idx] * DP_orth[:, ok_idx], axis=0) / nrms2[ok_idx]
                    best_loc = int(ok_idx[int(np.argmax(ray))])
                    chosen_local.append(best_loc)
                    g_idx = int(cand_idx[best_loc])
                    chosen_u.append(u_v91_2b[g_idx].copy())
                    chosen_P.append(P_v91_all[:, g_idx].copy())
                    q_vec = P_orth[:, best_loc] / np.sqrt(nrms2[best_loc])
                    Dq_vec = D_rem @ q_vec
                    proj = q_vec @ P_orth
                    P_orth -= np.outer(q_vec, proj)
                    DP_orth -= np.outer(Dq_vec, proj)
                else:
                    v_r = rng_init.normal(size=N)
                    v_r /= np.linalg.norm(v_r)
                    chosen_u.append(v_r)
                    chosen_P.append(px_atoms(v_r[None])[:, 0])
            if chosen_local:
                avail[cand_idx[chosen_local]] = False
            P_r = np.column_stack(chosen_P)
            Qf, Rf, _, _, Gf, _ = px_build_group_state(P_r, D_rem)
            wr_w, X_r = px_fit_from_state(Qf, Rf, Gf, Ct, None)
            u_list.append(np.asarray(chosen_u, dtype=np.float64))
            P_list.append(P_r)
            w_list.append(wr_w)
            X_list.append(X_r)
            D_rem = D_rem - X_r @ X_r.T
        for _ in range(5):
            for r in range(Rt):
                other = np.hstack([x for s, x in enumerate(X_list) if s != r])
                D = T_64 - other @ other.T
                Qf, Rf, _, _, Gf, _ = px_build_group_state(P_list[r], D)
                w_list[r], X_list[r] = px_fit_from_state(Qf, Rf, Gf, Ct, X_list[r])
        u_cur = np.stack(u_list, axis=0)
        w_cur = np.stack(w_list, axis=0)
        W_cur = -0.5 * w_cur.sum(axis=1)
        w_cur, W_cur = jacobi_oc_gauge_crush(w_cur, W_cur, n_sweeps=10)
        e2_0, lh2_0 = eval_2b_u(u_cur, w_cur, W_cur)
        print(f"=== ({Rt},{Bt},{Ct}) INIT: e2={e2_0:.4f} mHa, lam_h2={lh2_0:.2f} Ha ===", flush=True)

    # =========================================================================
    # STAGE 0: TURBO FP64 FastE2Sq L-BFGS interleaved with exact O(C) Jacobi!
    # =========================================================================
    t_c0 = time.time()
    lam_cap_s0 = float(CFG["lam_cap_s0"])
    stage0_min = float(CFG["stage0_min"])
    e2_c, lh2_c = eval_2b_u(u_cur, w_cur, W_cur)
    stall_cnt = 0
    tag_base = CFG["tag_base"]
    for blk in range(1200):
        if time.time() - t_c0 > stage0_min * 60.0 or (e2_c <= 11.0 and lh2_c <= lam_cap_s0 + 4.0):
            break
        e2_prev = e2_c
        u_p = torch.nn.Parameter(torch.from_numpy(u_cur.copy()).to(DEV))
        w_p = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
        W_p = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
        opt = torch.optim.LBFGS([u_p, w_p, W_p], lr=1.0, max_iter=200, history_size=35, line_search_fn="strong_wolfe")
        def clos_c():
            opt.zero_grad()
            un = u_p / torch.clamp(torch.linalg.norm(u_p, dim=-1, keepdim=True), min=1e-12)
            P = (un[:, :, pr_t] * un[:, :, pc_t]) * ps_t64[None, None, :]
            Xf = torch.bmm(w_p.transpose(1, 2), P).reshape(Rt * Ct, M_pair)
            e2_sq = fast_e2_sq(Xf)
            wB = W_p + w_p.sum(dim=1)
            lh2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
            loss = e2_sq + 5e-7 * torch.relu(lh2 - lam_cap_s0) ** 2
            loss.backward()
            return loss
        try:
            opt.step(clos_c)
        except Exception as exc:
            print(f"  [cont blk={blk}] stop: {exc}", flush=True)
        u_cur = u_p.detach().cpu().numpy().astype(np.float64)
        u_cur /= np.maximum(np.linalg.norm(u_cur, axis=-1, keepdims=True), 1e-12)
        w_cur = w_p.detach().cpu().numpy().astype(np.float64)
        W_cur = W_p.detach().cpu().numpy().astype(np.float64)
        del opt, u_p, w_p, W_p
        if blk % 3 == 2 or e2_c <= 22.0:
            w_cur, W_cur = jacobi_oc_gauge_crush(w_cur, W_cur, n_sweeps=8)
        e2_c, lh2_c = eval_2b_u(u_cur, w_cur, W_cur)
        print(f"  [cont blk={blk} FP64-TURBO] ({time.time()-t_c0:6.1f}s) e2_cont={e2_c:.4f} mHa, lam_h2={lh2_c:.2f} Ha", flush=True)
        np.savez_compressed(OUT / f"{tag_base}_cont.npz", u_2b=u_cur, w=w_cur, W=W_cur, e2_mha=np.float64(e2_c), lam_h2=np.float64(lh2_c))
        if e2_prev - e2_c < 0.05 and e2_c <= 14.5:
            stall_cnt += 1
            if stall_cnt >= 3:
                print(f"  [cont] converged cleanly (stall={stall_cnt} @ {e2_c:.4f} mHa), advancing to Stage 1!", flush=True)
                break
        else:
            stall_cnt = 0
    missions.append(dict(stage="cont", e2_mha=e2_c, lam_h2=lh2_c, elapsed_s=round(time.time() - t_c0, 1)))
    save_summary()

    # =========================================================================
    # Post-processing & Official Verification helpers
    # =========================================================================
    def make_g_bhi(J):
        lows16 = np.arange(16, dtype=np.int64)
        monos = {5: [3, 5, 6, 9, 10], 6: [3, 5, 6, 9, 10, 12], 7: [3, 5, 6, 9, 10, 12, 7]}[J]
        return np.stack([((lows16 & m) == m).astype(np.int64) for m in monos], axis=1)

    def gauge_transform_b(W_rows, addr_offset, J, brot):
        mod = 1 << brot
        delta = 2.0 * np.pi / mod
        int_th = np.arange(mod, dtype=np.float64) * delta
        int_bhi = ((np.arange(mod) >> (brot - 2)) ^ (np.arange(mod) >> (brot - 1))) & 1
        valid_bhi = {b: np.where(int_bhi == b)[0] for b in (0, 1)}
        g_bhi = make_g_bhi(J)
        u_rows = px_decode_b(W_rows, brot)
        n = len(u_rows)
        v = u_rows.copy()
        lows = (np.arange(n, dtype=np.int64) + int(addr_offset)) & 15
        th = np.zeros((n, N - 1), dtype=np.float64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]
            vp, vc = v[:, p].copy(), v[:, c].copy()
            small_vp = np.abs(vp) <= 1e-12
            ang = np.where(small_vp, np.pi / 2.0, np.arctan(vc / np.where(small_vp, 1.0, vp)))
            want = g_bhi[lows, j % J]
            ang = np.where(small_vp, np.where(want == 1, np.pi / 2.0, 1.5 * np.pi), np.where(want == 1, ang + np.pi, ang)) % (2.0 * np.pi)
            th[:, j] = ang
            cs, sn = np.cos(ang), np.sin(ang)
            v[:, p] = cs * vp + sn * vc
            v[:, c] = -sn * vp + cs * vc
        W_out = np.empty_like(W_rows, dtype=np.int64)
        for j in range(N - 1):
            want = g_bhi[lows, j % J]
            for bh in (0, 1):
                idx = np.flatnonzero(want == bh)
                if idx.size:
                    ci = valid_bhi[bh]
                    W_out[idx, j] = ci[np.argmin(1.0 - np.cos(th[idx, j:j + 1] - int_th[ci][None, :]), axis=1)]
        assert float(np.min(np.abs(np.sum(u_rows * px_decode_b(W_out, brot), axis=1)))) > 1.0 - 1e-10
        return W_out

    def eval_full_b(W_words, w64, W64, brot):
        Rt_, Bt_, Ct_ = w64.shape
        u_all = px_decode_b(W_words, brot)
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

    def solve_1body_alt_b(W2_raw, w_in, W_in, brot, tag):
        mod = 1 << brot
        qturn = 1 << (brot - 2)
        unit_e = np.eye(N - 1, dtype=np.int64)
        Rt_, Bt_, Ct_ = w_in.shape
        u2 = px_decode_b(W2_raw, brot).reshape(Rt_, Bt_, N)
        P2 = (u2[:, :, pair_rows] * u2[:, :, pair_cols]) * pair_scale_64[None, None, :]
        Xf = np.einsum("rbm,rbc->rcm", P2, w_in).reshape(Rt_ * Ct_, M_pair)
        u2_v = decode_theta_np(W_v91[N:].astype(np.float64) * (np.pi / 64.0)).reshape(9, 127, N)
        P_v = (u2_v[:, :, pair_rows] * u2_v[:, :, pair_cols]) * pair_scale_64[None, None, :]
        wx_v91 = np.einsum("rc,rcm->m", W64_v91, np.einsum("rbm,rbc->rcm", P_v, w64_v91))
        W_cur_1 = np.linalg.solve(Xf @ Xf.T + 1e-4 * np.eye(Rt_ * Ct_), Xf @ wx_v91 + 1e-4 * W_in.reshape(-1)).reshape(Rt_, Ct_)
        W1 = W_v91[:N].copy() if brot == 7 else px_snap_b(decode_theta_np(W_v91[:N].astype(np.float64) * (np.pi / 64.0)), brot)
        for alt in range(6):
            wx = (W_cur_1.reshape(-1) @ Xf) / pair_scale_64
            mat = np.zeros((N, N), dtype=np.float64)
            mat[pair_rows, pair_cols] = wx
            mat[pair_cols, pair_rows] = wx
            h1_p = 0.5 * ((h1_base_64 - mat) + (h1_base_64 - mat).T)
            evals, evecs = np.linalg.eigh(h1_p)
            u1 = px_decode_b(W1, brot)
            ri, ci = linear_sum_assignment(-np.abs(u1 @ evecs))
            matched = np.empty(N, dtype=np.float64)
            matched[ri] = evals[ci]
            H_rec = (u1.T * matched[None, :]) @ u1
            for _p in range(3):
                for i in np.argsort(-np.abs(matched)):
                    lam_i = float(matched[i])
                    if abs(lam_i) < 1e-6:
                        continue
                    ui = u1[i]
                    H_wo = H_rec - lam_i * np.outer(ui, ui)
                    D_i = h1_p - H_wo
                    row = W1[i].copy()
                    J_i = (px_decode_b(row + qturn * unit_e, brot) - px_decode_b(row - qturn * unit_e, brot)) * 0.5
                    grad_i = 2.0 * lam_i * (J_i @ (D_i @ ui))
                    top_j = np.argsort(-np.abs(grad_i))[:12]
                    cands = [row] + [(row + s * unit_e[j]) % mod for j in top_j for s in (-1, 1)]
                    for j, k in combinations(top_j[:4], 2):
                        for s1 in (-1, 1):
                            for s2 in (-1, 1):
                                cands.append((row + s1 * unit_e[j] + s2 * unit_e[k]) % mod)
                    cands = np.unique(np.asarray(cands, dtype=np.int64) % mod, axis=0)
                    uc = px_decode_b(cands, brot)
                    scores = lam_i * np.sum(uc * (uc @ D_i), axis=1)
                    bi = int(np.argmax(scores))
                    if scores[bi] > lam_i * float(ui @ (D_i @ ui)) + 1e-12:
                        W1[i] = cands[bi]
                        u1[i] = uc[bi]
                        H_rec = H_wo + lam_i * np.outer(u1[i], u1[i])
            target_wx_pair = (h1_base_64 - H_rec)[pair_rows, pair_cols] * pair_scale_64
            W_cand = np.linalg.solve(Xf @ Xf.T + 1e-3 * np.eye(Rt_ * Ct_), Xf @ target_wx_pair + 1e-3 * W_cur_1.reshape(-1)).reshape(Rt_, Ct_)
            st_a = eval_full_b(np.vstack([W1, W2_raw]), w_in, W_cand, brot)
            st_b = eval_full_b(np.vstack([W1, W2_raw]), w_in, W_cur_1, brot)
            if st_a["e1_mha"] < st_b["e1_mha"] and st_a["e_gap"] > 3.915:
                W_cur_1, st_b = W_cand, st_a
            print(f"    [{tag} 1b-alt={alt}] e1={st_b['e1_mha']:.4f} e2={st_b['e2_mha']:.4f} lam_eff={st_b['lam_eff']:.4f} E_gap={st_b['e_gap']:.5f}", flush=True)
            if st_b["e1_mha"] < 7.0:
                break
        return W1, W_cur_1

    def crush_lam_wW_b(W_all, w_in, W_in, brot, max_iter=900):
        Rt_, Bt_, Ct_ = w_in.shape
        u_all = px_decode_b(W_all, brot)
        u_1b = torch.from_numpy(u_all[:N]).to(DEV)
        u_2b = u_all[N:].reshape(Rt_, Bt_, N)
        P_t = torch.from_numpy(((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :])).to(DEV)
        wc, Wc = w_in.copy(), W_in.copy()
        for alpha_lam in (1e-5, 5e-5, 2e-4):
            w64 = torch.nn.Parameter(torch.from_numpy(wc.copy()).to(DEV))
            W64 = torch.nn.Parameter(torch.from_numpy(Wc.copy()).to(DEV))
            opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=max_iter // 3, history_size=40, line_search_fn="strong_wolfe")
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
            st_m = eval_full_b(W_all, wc, Wc, brot)
            print(f"    [crush_lam a={alpha_lam:.1e}] e1={st_m['e1_mha']:.4f} e2={st_m['e2_mha']:.4f} lam_eff={st_m['lam_eff']:.5f} E_gap={st_m['e_gap']:.5f}", flush=True)
            del opt, w64, W64
        return wc, Wc, eval_full_b(W_all, wc, Wc, brot)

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

    def refit_compile_verify(tag, W_all_raw, w_init, W_init, brot, batch_size):
        nonlocal best_verified
        Rt_, Bt_, Ct_ = w_init.shape
        W_all = np.vstack([
            gauge_transform_b(W_all_raw[:N], 0, batch_size, brot),
            gauge_transform_b(W_all_raw[N:], N, batch_size, brot),
        ])
        stage = OUT / f"stage_{tag}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        z_new = dict(z_base)
        z_new["brot"] = np.int64(brot)
        z_new["angle_words"] = W_all.astype(z_base["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(px_decode_b(W_all, brot)[N:].reshape(Rt_, Bt_, N), dtype=np.float64)
        z_new["W"] = np.ascontiguousarray(w_init, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_init + w_init.sum(axis=1), dtype=np.float64)
        if "offset_W" in z_new:
            z_new["offset_W"] = np.ascontiguousarray(W_init, dtype=np.float64)
        dr.write_npz(stage / "submission.npz", z_new)

        kmx_dir = OUT / f"kmx_{tag}_J{batch_size}_b{brot}"
        kmx_dir.mkdir(parents=True, exist_ok=True)
        n_slots = (W_all.shape[1] + batch_size - 1) // batch_size
        slot_tof = {}
        for sk in range(n_slots):
            best_kmx, best_t = None, 10 ** 9
            for si in range(3):
                try:
                    _ir, kmx_txt, st_h8 = H8.compile_slot(W_all, sk, batch_size=batch_size, brot=brot, time_limit=35.0, seed=si * 19 + sk, verbose=False)
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t, best_kmx = int(st_h8["toffolis"]), kmx_txt
                except Exception as exc:
                    print(f"    slot k={sk} seed {si} err: {exc}", flush=True)
            if best_kmx is None:
                print(f"  [{tag}] H8 b={brot} J={batch_size} slot {sk} exceeded 128q, skipping this J!", flush=True)
                tried.append(dict(tag=tag, brot=brot, batch_size=batch_size, status="h8_qubit_fail", failed_slot=sk))
                save_summary()
                return False
            slot_tof[str(sk)] = best_t
            kp = kmx_dir / f"angle_k_{sk}.kmx"
            kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(stage / f"angle_k_{sk}.kmb"), format="kmb")
        print(f"  [{tag}] H8 b={brot} J={batch_size} total 1-pass={sum(slot_tof.values())} T", flush=True)

        refit_b = OUT / f"refitB_{tag}"
        if refit_b.exists():
            shutil.rmtree(refit_b)
        rep_b = dr.run(stage, refit_b, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                       arm="B", rounds=10, max_evals=1000, kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                       threads=4, gauge_procs=4, verify_after=False)
        (OUT / f"refit_{tag}_B.json").write_text(json.dumps(rep_b, indent=2, default=str))
        after_b = rep_b.get("after") or {}
        if not (rep_b.get("after_passes") and float(after_b.get("error_1_mHa", 99)) <= 20.0 and float(after_b.get("error_2_mHa", 99)) <= 20.0 and float(after_b.get("E_gap", 0)) > E_GAP_MIN):
            tried.append(dict(tag=tag, brot=brot, batch_size=batch_size, status="gate_fail", after=after_b, slot_tof=slot_tof))
            save_summary()
            return False
        final_dir = refit_b / "dfthcsos"
        refit_a = OUT / f"refitA_{tag}"
        if refit_a.exists():
            shutil.rmtree(refit_a)
        try:
            rep_a = dr.run(final_dir, refit_a, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                           arm="A", rounds=6, max_evals=600, kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                           threads=4, gauge_procs=4, verify_after=False)
            after_a = rep_a.get("after") or {}
            if rep_a.get("after_passes") and float(after_a.get("error_1_mHa", 99)) <= 20.0 and float(after_a.get("error_2_mHa", 99)) <= 20.0 and float(after_a.get("E_gap", 0)) > E_GAP_MIN:
                final_dir = refit_a / "dfthcsos"
        except Exception as exc:
            print(f"  [{tag}] arm=A warning: {exc}", flush=True)

        vres = official_verify(final_dir)
        (OUT / f"official_{tag}.json").write_text(json.dumps(vres, indent=2, default=str))
        score = vres.get("score")
        delta = None if score is None else float(score) - V91_SCORE
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={vres.get('status')} score={score} delta={delta} lam_eff={vres.get('lambda_eff')} T={vres.get('toffoli_count')} Q={vres.get('num_qubits')} ***", flush=True)
        tried.append(dict(tag=tag, shape=[Rt_, Bt_, Ct_], brot=brot, batch_size=batch_size, slot_tof=slot_tof,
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
                best_verified = {**vres, "tag": tag, "shape": [Rt_, Bt_, Ct_], "J_batch": batch_size, "brot": brot, "slot_tof": slot_tof}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(final_dir, bdir)
                print(f"  [{tag}] NEW BEST VERIFIED {float(score):,.2f} copied to {bdir}!!", flush=True)
        save_summary()
        return True

    def run_homotopy_for_brot(brot, c_list, Js_try, hom_min):
        tag = f"{tag_base}_b{brot}_gnlbfgs"
        mod = 1 << brot
        half_m = float(mod // 2)
        delta = 2.0 * np.pi / mod
        scale_div = half_m * half_m
        lam_cap_hom = float(CFG["lam_cap_hom"])
        N2 = Rt * Bt
        th_c = encode_u_cont(u_cur.reshape(N2, N))
        wc = w_cur.copy()
        Wc = W_cur.copy()
        W2_0 = np.rint(th_c / delta).astype(np.int64) % mod
        er0, ef0, wl0, Pl0, wwl0, Xl0 = eval_hard_shadow(W2_0, wc, Ct, brot, sweeps=4)
        print(f"\n================ {tag} (brot={brot}): init e2_hard_raw={er0:.2f}, e2_hard_fit={ef0:.4f} mHa ================", flush=True)
        best_h = [ef0, wl0, Pl0, wwl0, Xl0, 0.0, Wc.copy()]
        RHO_SCHED = [0.001, 0.003, 0.007, 0.015, 0.035, 0.075, 0.15, 0.30, 0.60, 1.2, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0]
        t_h0 = time.time()
        for rho in RHO_SCHED:
            if time.time() - t_h0 > hom_min * 60.0:
                break
            h_diag = compute_gn_diag_h(th_c, wc)
            med_h = max(1e-7, float(np.median(h_diag)))
            h_well = np.maximum(h_diag, 1e-5 * med_h)
            h_tot = np.clip(h_diag + rho * h_well, 1e-5 * med_h, 1e4)
            s_th = torch.from_numpy((1.0 / np.sqrt(h_tot))).to(DEV)
            w_well = torch.from_numpy((rho * h_well / scale_div)).to(DEV)
            if rho >= 3.0:
                frac = th_c / delta - np.rint(th_c / delta)
                ridge = np.abs(frac) > 0.46
                if np.any(ridge):
                    th_c[ridge] += np.where(frac[ridge] >= 0, -0.05 * delta, 0.05 * delta)
            th_base = torch.from_numpy(th_c.copy()).to(DEV)
            xi_p = torch.nn.Parameter(torch.zeros((N2, N - 1), dtype=torch.float64, device=DEV))
            w_p = torch.nn.Parameter(torch.from_numpy(wc.copy()).to(DEV))
            W_p = torch.nn.Parameter(torch.from_numpy(Wc.copy()).to(DEV))
            opt = torch.optim.LBFGS([xi_p, w_p, W_p], lr=1.0, max_iter=100 if rho < 10.0 else 75, history_size=30, line_search_fn="strong_wolfe")
            def clos_h():
                opt.zero_grad()
                th_t = th_base + s_th * xi_p
                u_n = decode_theta_torch64(th_t).view(Rt, Bt, N)
                P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_t64[None, None, :]
                Xf = torch.bmm(w_p.transpose(1, 2), P).reshape(Rt * Ct, M_pair)
                e2_sq = fast_e2_sq(Xf)
                pen = torch.sum(w_well * (torch.sin(half_m * th_t) ** 2))
                wB = W_p + w_p.sum(dim=1)
                lh2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
                loss = e2_sq + pen + 5e-7 * torch.relu(lh2 - lam_cap_hom) ** 2
                loss.backward()
                return loss
            try:
                opt.step(clos_h)
            except Exception as exc:
                print(f"    [{tag} rho={rho:6.3f}] stop: {exc}", flush=True)
            th_c = (th_base + s_th * xi_p).detach().cpu().numpy().copy()
            wc = w_p.detach().cpu().numpy().copy()
            Wc = W_p.detach().cpu().numpy().copy()
            del opt, xi_p, w_p, W_p
            e2_cont_m, lh2_m = eval_2b_u(decode_theta_np(th_c).reshape(Rt, Bt, N), wc, Wc)
            sin2_m = float(np.mean(np.sin(half_m * th_c) ** 2))
            W2_h = np.rint(th_c / delta).astype(np.int64) % mod
            er, ef, wlh, Plh, wwlh, Xlh = eval_hard_shadow(W2_h, wc, Ct, brot, sweeps=4)
            print(f"    [{tag} rho={rho:7.3f}] ({time.time()-t_h0:6.1f}s) e2_cont={e2_cont_m:7.4f} e2_hard_raw={er:7.4f} "
                  f"e2_hard_fit={ef:7.4f} (best={best_h[0]:.4f}) lam_h2={lh2_m:.1f} sin2={sin2_m:.5f}", flush=True)
            if ef < best_h[0]:
                best_h[:] = [ef, wlh, Plh, wwlh, Xlh, rho, Wc.copy()]
                np.savez_compressed(OUT / f"hom_best_{tag}.npz", W2=np.vstack(wlh), w=np.stack(wwlh, axis=0),
                                    W=Wc.copy(), brot=np.int64(brot), e2_hard_fit=np.float64(ef), rho=np.float64(rho))
            if sin2_m < 1e-4 and ef <= 19.30:
                break
        ef_b, wlb, Plb, wwlb, Xlb, rho_b, Wb = best_h
        missions.append(dict(tag=tag, brot=brot, e2_hard_fit=ef_b, rho_best=rho_b, elapsed_s=round(time.time() - t_h0, 1)))
        save_summary()
        if ef_b <= 21.80:
            W2_raw = np.vstack(wlb)
            for Ce in c_list:
                if Ce <= Ct:
                    Xl_c = [x[:, :Ce].copy() for x in Xlb]
                else:
                    Xl_c = [None] * Rt
                wl_c = [None] * Rt
                for _ in range(8):
                    for r in range(Rt):
                        others = [x for s, x in enumerate(Xl_c) if s != r and x is not None]
                        if others:
                            other = np.hstack(others)
                            D = T_64 - other @ other.T
                        else:
                            D = T_64.copy()
                        Qf, Rf, _, _, Gf, _ = px_build_group_state(Plb[r], D)
                        wl_c[r], Xl_c[r] = px_fit_from_state(Qf, Rf, Gf, Ce, Xl_c[r])
                w_ce = np.stack(wl_c, axis=0)
                e_ce = 1000.0 * float(np.linalg.norm(np.hstack(Xl_c) @ np.hstack(Xl_c).T - T_64))
                print(f"  [{tag} C={Ce}] pre-1b e2={e_ce:.4f} mHa", flush=True)
                if e_ce > 21.50:
                    continue
                W_ce = -0.5 * w_ce.sum(axis=1)
                W1_ce, W_q = solve_1body_alt_b(W2_raw, w_ce, W_ce, brot, f"{tag}_C{Ce}")
                W_all_raw = np.vstack([W1_ce, W2_raw])
                w_j, W_j = jacobi_oc_gauge_crush(w_ce, W_q, n_sweeps=14)
                w_f, W_f, st_f = crush_lam_wW_b(W_all_raw, w_j, W_j, brot, max_iter=900)
                np.savez_compressed(OUT / f"cand_{tag}_C{Ce}.npz", angle_words=W_all_raw, w=w_f, W=W_f, brot=np.int64(brot),
                                    e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]), lam_eff=np.float64(st_f["lam_eff"]))
                if st_f["e2_mha"] <= 21.50 and st_f["e1_mha"] <= 21.50:
                    for J_use in Js_try:
                        refit_compile_verify(f"{tag}_C{Ce}_J{J_use}", W_all_raw, w_f, W_f, brot, J_use)

    run_homotopy_for_brot(brot=7, c_list=CFG["c_list_b7"], Js_try=CFG["j_b7"], hom_min=float(CFG["hom7_min"]))
    if time.time() - t0 < 6.8 * 3600.0 and CFG["c_list_b6"]:
        run_homotopy_for_brot(brot=6, c_list=CFG["c_list_b6"], Js_try=CFG["j_b6"], hom_min=float(CFG["hom6_min"]))

    save_summary()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified: {best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", required=True, choices=["jiyujia", "ccjjllt"])
    ap.add_argument("--slug", required=True)
    ap.add_argument("--dir-name", required=True)
    ap.add_argument("--R", type=int, required=True)
    ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--C", type=int, required=True)
    ap.add_argument("--warm-kernel", default="")
    ap.add_argument("--warm-file", default="")
    ap.add_argument("--lam-cap-s0", type=float, default=274.0)
    ap.add_argument("--lam-cap-hom", type=float, default=284.0)
    ap.add_argument("--c-list-b7", default="")
    ap.add_argument("--c-list-b6", default="")
    ap.add_argument("--j-b7", default="5,6")
    ap.add_argument("--j-b6", default="7,6")
    ap.add_argument("--stage0-min", type=float, default=150.0)
    ap.add_argument("--hom7-min", type=float, default=110.0)
    ap.add_argument("--hom6-min", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=12630)
    args = ap.parse_args()

    c_b7 = [int(x) for x in args.c_list_b7.split(",") if x.strip()] if args.c_list_b7 else [args.C]
    c_b6 = [int(x) for x in args.c_list_b6.split(",") if x.strip()] if args.c_list_b6 else [args.C]
    j_b7 = [int(x) for x in args.j_b7.split(",") if x.strip()]
    j_b6 = [int(x) for x in args.j_b6.split(",") if x.strip()]
    tag_base = f"R{args.R}_B{args.B}_C{args.C}_v2t"

    cfg = dict(
        slug=f"{args.account}/{args.slug}",
        summary_name=f"{tag_base}_summary.json",
        tag_base=tag_base,
        R=args.R,
        B=args.B,
        C=args.C,
        warm_file=args.warm_file,
        lam_cap_s0=args.lam_cap_s0,
        lam_cap_hom=args.lam_cap_hom,
        c_list_b7=c_b7,
        c_list_b6=c_b6,
        j_b7=j_b7,
        j_b6=j_b6,
        stage0_min=args.stage0_min,
        hom7_min=args.hom7_min,
        hom6_min=args.hom6_min,
        seed=args.seed,
    )

    b64_refit = base64.b64encode(gzip.compress(REFIT_PATH.read_bytes(), compresslevel=9)).decode("ascii")
    b64_h8 = base64.b64encode(gzip.compress(H8_BROT_PATH.read_bytes(), compresslevel=9)).decode("ascii")
    b64_gauge = base64.b64encode(gzip.compress(GAUGE_PATH.read_bytes(), compresslevel=9)).decode("ascii")

    code = (
        SCRIPT.replace("__SLUG__", cfg["slug"])
        .replace("__B64_REFIT__", b64_refit)
        .replace("__B64_H8__", b64_h8)
        .replace("__B64_GAUGE__", b64_gauge)
        .replace("__CFG_JSON__", json.dumps(cfg))
    )

    kdir = EXP / args.dir_name
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / f"run_{tag_base}.py"
    py_path.write_text(code)
    py_compile.compile(str(py_path), doraise=True)

    base_v91 = "jiyujia/qcc-chem-v91-prune-c-20261201" if args.account == "jiyujia" else "ccjjllt/qcc-chem-gpu-turbo-v2-20261201"
    ksources = [base_v91]
    if args.warm_kernel and args.warm_kernel not in ksources:
        ksources.append(args.warm_kernel)

    meta = {
        "id": f"{args.account}/{args.slug}",
        "title": args.slug,
        "code_file": py_path.name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "kernel_sources": ksources,
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {args.account}/{args.slug} -> {py_path} ({py_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

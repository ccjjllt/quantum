#!/usr/bin/env python3
"""Clean, self-contained parameterized builder for 55x-Householder Profile-Eigenvalue
Atom-Exchange + Residual Teleportation + O(C) Jacobi Lambda Crusher + H8 (arbitrary brot & J)
+ dfthc_refit + UNMODIFIED official dfthcsos/verify.py kernels on Kaggle PRIVATE CPU.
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

TEMPLATE = r'''#!/usr/bin/env python3
"""__DOC__"""
import base64
import glob
import gzip
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment

B64_REFIT = "__B64_REFIT__"
B64_H8 = "__B64_H8__"

SNAME = "__SNAME__"
R_TARGET = __R_TARGET__
B_TARGET = __B_TARGET__
C_TARGET = __C_TARGET__
C_TRY = __C_TRY__
BROT = __BROT__
JS_TRY = __JS_TRY__
SEED = __SEED__
SEARCH_HOURS = __SEARCH_HOURS__
SUMMARY_NAME = f"{SNAME}_summary.json"
V91_SCORE = 249036178.11
E_GAP_MIN = 3.914898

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


def find_v91_npz() -> Path:
    hits = sorted(glob.glob("/kaggle/input/**/v91_base/submission.npz", recursive=True))
    if not hits:
        hits = sorted(glob.glob("/kaggle/input/**/submission.npz", recursive=True))
    if not hits:
        raise FileNotFoundError("v91_base/submission.npz not found under /kaggle/input")
    return Path(hits[0])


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

    v91_npz = find_v91_npz()
    print(f"VERIF_DIR={VERIF_DIR}\nV91_NPZ={v91_npz}", flush=True)
    z_base = {k: v for k, v in np.load(v91_npz, allow_pickle=False).items()}
    inp = V.load_inputs(v91_npz)

    W_v91 = z_base["angle_words"].astype(np.int64)
    edges_list = [(int(p), int(c)) for p, c in z_base["tree_edges"]]
    w64_v91 = inp.w.astype(np.float64)
    W64_v91 = inp.W.astype(np.float64)
    N = 76

    MOD = 1 << BROT
    QTURN = 1 << (BROT - 2)
    SCALE_RAD = 2.0 * np.pi / float(MOD)
    delta_ang = SCALE_RAD
    INT_TH = np.arange(MOD, dtype=np.float64) * SCALE_RAD
    INT_BHI = ((np.arange(MOD) >> (BROT - 2)) ^ (np.arange(MOD) >> (BROT - 1))) & 1
    VALID_BHI = {b: np.where(INT_BHI == b)[0] for b in (0, 1)}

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

    def decode_theta_np(theta_np):
        v = np.zeros((theta_np.shape[0], N), dtype=np.float64)
        v[:, 0] = 1.0
        cs = np.cos(theta_np)
        sn = np.sin(theta_np)
        for j, (p, c) in enumerate(edges_list):
            vp = v[:, p].copy()
            vc = v[:, c].copy()
            v[:, p] = cs[:, j] * vp - sn[:, j] * vc
            v[:, c] = sn[:, j] * vp + cs[:, j] * vc
        return v

    def px_decode(k_arr):
        return decode_theta_np((k_arr % MOD).astype(np.float64) * delta_ang)

    def px_atoms(u_arr):
        return (u_arr[:, pair_rows] * u_arr[:, pair_cols] * pair_scale_64).T

    def px_unpack(v_vec):
        a = np.empty((N, N), dtype=np.float64)
        a[pair_rows, pair_cols] = a[pair_cols, pair_rows] = v_vec / pair_scale_64
        return a

    def px_snap(u_arr, mode="rint"):
        v = u_arr.astype(np.float64).copy()
        v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
        k = np.empty((len(v), N - 1), dtype=np.int64)
        for j in range(N - 2, -1, -1):
            a, b = edges_list[j]
            raw = np.arctan2(v[:, b], v[:, a]) / delta_ang
            if mode == "floor":
                t = np.floor(raw).astype(np.int64)
            elif mode == "ceil":
                t = np.ceil(raw).astype(np.int64)
            else:
                t = np.rint(raw).astype(np.int64)
            k[:, j] = t % MOD
            cs = np.cos(t * delta_ang)
            sn = np.sin(t * delta_ang)
            va = v[:, a].copy()
            vb = v[:, b].copy()
            v[:, a] = va * cs + vb * sn
            v[:, b] = -va * sn + vb * cs
        return k

    def make_g_bhi(J):
        lows16 = np.arange(16, dtype=np.int64)
        monos_map = {
            5: [3, 5, 6, 9, 10],
            6: [3, 5, 6, 9, 10, 12],
            7: [3, 5, 6, 9, 10, 12, 7],
            8: [3, 5, 6, 9, 10, 12, 7, 11],
        }
        monos = monos_map[J]
        return np.stack([((lows16 & m) == m).astype(np.int64) for m in monos], axis=1)

    def gauge_transform_to_addrs(W_rows, addr_offset, J):
        """Exact zero-error sign-gauge transform forcing b_{brot-2}^b_{brot-1} = g_bhi[low, j % J] on all rows."""
        g_bhi = make_g_bhi(J)
        u_rows = px_decode(W_rows)
        n = len(u_rows)
        v = u_rows.copy()
        lows = (np.arange(n, dtype=np.int64) + int(addr_offset)) & 15
        th = np.zeros((n, N - 1), dtype=np.float64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]
            s = j % J
            vp = v[:, p].copy()
            vc = v[:, c].copy()
            small_vp = np.abs(vp) <= 1e-12
            ang = np.where(small_vp, np.pi / 2.0, np.arctan(vc / np.where(small_vp, 1.0, vp)))
            want = g_bhi[lows, s]
            ang = np.where(
                small_vp,
                np.where(want == 1, np.pi / 2.0, 1.5 * np.pi),
                np.where(want == 1, ang + np.pi, ang),
            ) % (2.0 * np.pi)
            th[:, j] = ang
            cs = np.cos(ang)
            sn = np.sin(ang)
            v[:, p] = cs * vp + sn * vc
            v[:, c] = -sn * vp + cs * vc
        W_out = np.empty_like(W_rows, dtype=np.int64)
        for j in range(N - 1):
            want = g_bhi[lows, j % J]
            for bh in (0, 1):
                idx = np.flatnonzero(want == bh)
                if idx.size:
                    ci = VALID_BHI[bh]
                    W_out[idx, j] = ci[np.argmin(1.0 - np.cos(th[idx, j:j + 1] - INT_TH[ci][None, :]), axis=1)]
        u_chk = px_decode(W_out)
        ov = float(np.min(np.abs(np.sum(u_rows * u_chk, axis=1))))
        assert ov > 1.0 - 1e-10, f"Gauge transform overlap drift! min|dot|={ov}"
        return W_out

    def eval_full_np(W_words, w64, W64):
        Rt, Bt, Ct = w64.shape
        u_all = px_decode(W_words)
        u_1b, u_2b = u_all[:N], u_all[N:].reshape(Rt, Bt, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w64)
        Xf = X_rc.reshape(Rt * Ct, M_pair)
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
        """Exact 0-error O(C) Jacobi Givens minimizer of lam_h2 = 0.25 * sum_{r,c} ||V_{r,:,c}||_1^2."""
        w = w_in.copy()
        W = W_in.copy()
        Rt, Bt, Ct = w.shape
        thetas = np.linspace(0.0, 0.5 * np.pi, 48, endpoint=False)
        cs_g = np.cos(thetas)[None, :]
        sn_g = np.sin(thetas)[None, :]
        inv_phi = (np.sqrt(5.0) - 1.0) * 0.5
        t_j0 = time.time()
        lam_before = float(0.25 * np.sum((np.sum(np.abs(w), axis=1) + np.abs(W + w.sum(axis=1))) ** 2))
        lb_total = 0.0
        for r in range(Rt):
            V = np.vstack([w[r], (W[r] + w[r].sum(axis=0))[None, :]])  # (Bt+1, Ct)
            lb_total += 0.25 * float(np.sum(np.abs(V @ V.T)))
            for sw in range(n_sweeps):
                imp_sw = 0.0
                for i in range(Ct - 1):
                    for j in range(i + 1, Ct):
                        a = V[:, i]
                        b = V[:, j]
                        f0 = float(np.sum(np.abs(a)) ** 2 + np.sum(np.abs(b)) ** 2)
                        c1 = a[:, None] * cs_g + b[:, None] * sn_g
                        c2 = -a[:, None] * sn_g + b[:, None] * cs_g
                        vals = np.sum(np.abs(c1), axis=0) ** 2 + np.sum(np.abs(c2), axis=0) ** 2
                        bi = int(np.argmin(vals))
                        if vals[bi] >= f0 - 1e-11:
                            continue
                        # Golden-section polish around best grid angle
                        dt = 0.5 * np.pi / 48.0
                        lo = thetas[bi] - dt
                        hi = thetas[bi] + dt
                        c_pt = hi - inv_phi * (hi - lo)
                        d_pt = lo + inv_phi * (hi - lo)
                        def eval_t(t_val):
                            cc, ss = np.cos(t_val), np.sin(t_val)
                            return float(np.sum(np.abs(cc * a + ss * b)) ** 2 + np.sum(np.abs(-ss * a + cc * b)) ** 2)
                        fc, fd = eval_t(c_pt), eval_t(d_pt)
                        for _ in range(10):
                            if fc < fd:
                                hi, d_pt, fd = d_pt, c_pt, fc
                                c_pt = hi - inv_phi * (hi - lo)
                                fc = eval_t(c_pt)
                            else:
                                lo, c_pt, fc = c_pt, d_pt, fd
                                d_pt = lo + inv_phi * (hi - lo)
                                fd = eval_t(d_pt)
                        t_opt = 0.5 * (lo + hi)
                        f_opt = eval_t(t_opt)
                        if f_opt < f0 - 1e-11:
                            cc, ss = np.cos(t_opt), np.sin(t_opt)
                            V[:, i] = cc * a + ss * b
                            V[:, j] = -ss * a + cc * b
                            wi, wj = w[r, :, i].copy(), w[r, :, j].copy()
                            w[r, :, i] = cc * wi + ss * wj
                            w[r, :, j] = -ss * wi + cc * wj
                            Wi, Wj = W[r, i], W[r, j]
                            W[r, i] = cc * Wi + ss * Wj
                            W[r, j] = -ss * Wi + cc * Wj
                            imp_sw += (f0 - f_opt)
                if imp_sw < 1e-6:
                    break
        lam_after = float(0.25 * np.sum((np.sum(np.abs(w), axis=1) + np.abs(W + w.sum(axis=1))) ** 2))
        print(f"  [O(C) Jacobi] lam_h2: {lam_before:.3f} -> {lam_after:.3f} Ha (O(C)-inv LB={lb_total:.3f} Ha) in {time.time()-t_j0:.1f}s", flush=True)
        return w, W

    def solve_1body_alt(W2_raw, w_in, W_in, tag):
        """Alternating 1-body solver: W LS toward V91 h1_p + discrete BROT-bit coordinate descent on W1 (76 rows)."""
        Rt, Bt, Ct = w_in.shape
        u2 = px_decode(W2_raw).reshape(Rt, Bt, N)
        P2 = (u2[:, :, pair_rows] * u2[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P2, w_in)  # (Rt, Ct, M_pair)
        Xf = X_rc.reshape(Rt * Ct, M_pair)

        # Target V91's exact h1_p via ridge LS on W (RC free scalars!)
        u_v91_all = decode_theta_np(W_v91.astype(np.float64) * (np.pi / 64.0))
        u_2b_v91 = u_v91_all[N:].reshape(9, 127, N)
        P_v91 = (u_2b_v91[:, :, pair_rows] * u_2b_v91[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_v91 = np.einsum("rbm,rbc->rcm", P_v91, w64_v91)
        wx_v91_pair = np.einsum("rc,rcm->m", W64_v91, X_v91)
        # Solve min_W ||Xf^T W - wx_v91_pair||^2 + reg ||W - W_in||^2
        A_ls = Xf @ Xf.T + 1e-4 * np.eye(Rt * Ct)
        b_ls = Xf @ wx_v91_pair + 1e-4 * W_in.reshape(-1)
        W_cur = np.linalg.solve(A_ls, b_ls).reshape(Rt, Ct)

        def get_h1p(W_cur_):
            wx = (W_cur_.reshape(-1) @ Xf) / pair_scale_64
            mat = np.zeros((N, N), dtype=np.float64)
            mat[pair_rows, pair_cols] = wx
            mat[pair_cols, pair_rows] = wx
            h = h1_base_64 - mat
            return 0.5 * (h + h.T)

        h1_p = get_h1p(W_cur)
        evals, evecs = np.linalg.eigh(h1_p)
        W1 = px_snap(evecs.T, mode="rint")
        unit_e = np.eye(N - 1, dtype=np.int64)

        for alt in range(6):
            # 1) Discrete BROT-bit coordinate descent on W1 (exact e1 wrt fixed h1_p, matched evals)
            h1_p = get_h1p(W_cur)
            evals, evecs = np.linalg.eigh(h1_p)
            u1 = px_decode(W1)
            ri, ci = linear_sum_assignment(-np.abs(u1 @ evecs))
            matched = np.empty(N, dtype=np.float64)
            matched[ri] = evals[ci]
            H_rec = (u1.T * matched[None, :]) @ u1
            e1_cur = float(np.linalg.norm(H_rec - h1_p))

            # Run 3 passes of 1-coord discrete CD over the 76 rows weighted by |matched[i]|
            order_i = np.argsort(-np.abs(matched))
            for _pass in range(3):
                changed = 0
                for i in order_i:
                    lam_i = float(matched[i])
                    if abs(lam_i) < 1e-6:
                        continue
                    ui = u1[i]
                    H_wo = H_rec - lam_i * np.outer(ui, ui)
                    # Target residual matrix D_i = h1_p - H_wo; minimize ||lam_i u u^T - D_i||_F^2 = const + lam_i^2 - 2*lam_i*(u^T D_i u)
                    D_i = h1_p - H_wo
                    row = W1[i].copy()
                    # Exact parameter-shift gradient for g(u) = lam_i * (u^T D_i u)
                    J_i = (px_decode(row + QTURN * unit_e) - px_decode(row - QTURN * unit_e)) * 0.5
                    grad_i = 2.0 * lam_i * (J_i @ (D_i @ ui))
                    top_j = np.argsort(-np.abs(grad_i))[:12]
                    cands = [row]
                    for j in top_j:
                        cands.append((row + unit_e[j]) % MOD)
                        cands.append((row - unit_e[j]) % MOD)
                    for j, k in combinations(top_j[:4], 2):
                        cands.append((row + unit_e[j] + unit_e[k]) % MOD)
                        cands.append((row + unit_e[j] - unit_e[k]) % MOD)
                        cands.append((row - unit_e[j] + unit_e[k]) % MOD)
                        cands.append((row - unit_e[j] - unit_e[k]) % MOD)
                    cands = np.unique(np.asarray(cands, dtype=np.int64) % MOD, axis=0)
                    uc = px_decode(cands)
                    scores = lam_i * np.sum(uc * (uc @ D_i), axis=1)
                    bi = int(np.argmax(scores))
                    old_s = lam_i * float(ui @ (D_i @ ui))
                    if scores[bi] > old_s + 1e-12:
                        W1[i] = cands[bi]
                        u1[i] = uc[bi]
                        H_rec = H_wo + lam_i * np.outer(u1[i], u1[i])
                        changed += 1
                if changed == 0:
                    break

            # 2) Pull W_cur so h1_p = h1_base - W X matches H_rec = u1^T diag(matched) u1 (only if lam_h2 stays reasonable!)
            target_wx_mat = h1_base_64 - H_rec
            target_wx_pair = target_wx_mat[pair_rows, pair_cols] * pair_scale_64
            # Soft blend toward H_rec while keeping ||W||^2 close to V91's E_gap!
            A_ls2 = Xf @ Xf.T + 1e-3 * np.eye(Rt * Ct)
            b_ls2 = Xf @ target_wx_pair + 1e-3 * W_cur.reshape(-1)
            W_cand = np.linalg.solve(A_ls2, b_ls2).reshape(Rt, Ct)
            # Check official e1 & E_gap
            st_a = eval_full_np(np.vstack([W1, W2_raw]), w_in, W_cand)
            st_b = eval_full_np(np.vstack([W1, W2_raw]), w_in, W_cur)
            if st_a["e1_mha"] < st_b["e1_mha"] and st_a["e_gap"] > 3.915:
                W_cur = W_cand
                st_b = st_a
            print(f"    [{tag} 1b-alt={alt}] e1={st_b['e1_mha']:.4f} e2={st_b['e2_mha']:.4f} "
                  f"lam_eff={st_b['lam_eff']:.4f} E_gap={st_b['e_gap']:.5f}", flush=True)
            if st_b["e1_mha"] < 6.0:
                break
        return W1, W_cur

    def crush_lam_wW_fp64(W_all, w_in, W_in, max_iter=900):
        Rt, Bt, Ct = w_in.shape
        u_all = px_decode(W_all)
        u_1b = torch.from_numpy(u_all[:N]).to(DEV)
        u_2b = u_all[N:].reshape(Rt, Bt, N)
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
                Xf = X_rc.reshape(Rt * Ct, M_pair)
                e2_sq = torch.sum((Xf.T @ Xf - T_t64) ** 2)
                e2 = torch.sqrt(e2_sq + 1e-16)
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
                matched_t = evals_t[perm]
                e1 = torch.sqrt(torch.sum(((u_1b.T * matched_t.unsqueeze(0)) @ u_1b - h1_p) ** 2) + 1e-16)
                wB = W64 + w64.sum(dim=1)
                lam_h1 = torch.sum(torch.sqrt(evals_t * evals_t + 1e-12))
                lam_h2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w64 * w64 + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
                Lam_t = lam_h1 + lam_h2
                e_sos = ecore_minus_eta_b1 - (lam_h1 - torch.sum(evals_t)) - 0.5 * torch.sum(W64 * W64)
                e_gap = energy_upper - e_sos
                lam_eff_sm = torch.sqrt(torch.clamp(e_gap * (2.0 * Lam_t - e_gap), min=1.0))
                loss = (
                    400.0 * torch.relu(e1 - 0.01985) ** 2
                    + 400.0 * torch.relu(e2 - 0.01985) ** 2
                    + 30.0 * torch.relu(3.9152 - e_gap) ** 2
                    + alpha_lam * lam_eff_sm
                )
                loss.backward()
                e1m, e2m = 1e3 * float(e1.item()), 1e3 * float(e2.item())
                eg = float(e_gap.item())
                le = float(lam_eff_sm.item())
                if e1m <= 19.99 and e2m <= 19.99 and eg > 3.91495 and le < best_feas[0]:
                    best_feas[:] = [le, w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy()]
                key = max(0.0, e1m - 19.95) ** 2 + max(0.0, e2m - 19.95) ** 2 + 10.0 * max(0.0, 3.915 - eg) ** 2 + 1e-3 * le
                if np.isfinite(key) and key < best_any[0]:
                    best_any[:] = [key, w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy()]
                return loss
            try:
                opt.step(clos)
            except Exception as exc:
                print(f"    [crush_lam a={alpha_lam:.1e}] early stop: {exc}", flush=True)
            w_cur, W_cur = (best_feas[1], best_feas[2]) if best_feas[0] < 1e20 else (best_any[1], best_any[2])
            st_m = eval_full_np(W_all, w_cur, W_cur)
            print(f"    [crush_lam a={alpha_lam:.1e}] e1={st_m['e1_mha']:.4f} e2={st_m['e2_mha']:.4f} "
                  f"lam_eff={st_m['lam_eff']:.5f} E_gap={st_m['e_gap']:.5f} (feas={best_feas[0]<1e20})", flush=True)
            del opt, w64, W64
        del u_1b, P_t
        return w_cur, W_cur, eval_full_np(W_all, w_cur, W_cur)

    def write_submission_npz(path, W_all, w_init, W_init):
        Rt, Bt, Ct = w_init.shape
        u_all = px_decode(W_all)
        z_new = dict(z_base)
        z_new["brot"] = np.int64(BROT)
        z_new["angle_words"] = W_all.astype(z_base["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(u_all[N:].reshape(Rt, Bt, N), dtype=np.float64)
        z_new["W"] = np.ascontiguousarray(w_init, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_init + w_init.sum(axis=1), dtype=np.float64)
        if "offset_W" in z_new:
            z_new["offset_W"] = np.ascontiguousarray(W_init, dtype=np.float64)
        dr.write_npz(path, z_new)
        return z_new

    def compile_loaders(W_all, dest, tag, batch_size):
        kmx_dir = OUT / f"kmx_{tag}_J{batch_size}_b{BROT}"
        if kmx_dir.exists():
            shutil.rmtree(kmx_dir)
        kmx_dir.mkdir(parents=True, exist_ok=True)
        n_slots = (W_all.shape[1] + batch_size - 1) // batch_size
        slot_tof = {}
        for sk in range(n_slots):
            best_kmx, best_t = None, 10 ** 9
            last_err = None
            for si in range(3):
                try:
                    _ir, kmx_txt, st_h8 = H8.compile_slot(
                        W_all, sk, batch_size=batch_size, brot=BROT, time_limit=35.0, seed=si * 19 + sk, verbose=False,
                    )
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t = int(st_h8["toffolis"])
                        best_kmx = kmx_txt
                except Exception as exc:
                    last_err = exc
                    print(f"    slot k={sk} J={batch_size} b={BROT} seed {si} err: {exc}", flush=True)
            if best_kmx is None:
                raise RuntimeError(f"H8 compile failed on slot k={sk} J={batch_size} b={BROT}: {last_err}")
            slot_tof[str(sk)] = best_t
            kp = kmx_dir / f"angle_k_{sk}.kmx"
            kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(dest / f"angle_k_{sk}.kmb"), format="kmb")
            print(f"    compiled k={sk:2d} J={batch_size} b={BROT}: {best_t:4d} T", flush=True)
        print(f"    total loader Toffolis (1 pass, J={batch_size}, b={BROT}): {sum(slot_tof.values())} T", flush=True)
        return slot_tof

    def refit_passes(rep):
        after = rep.get("after") or {}
        e1 = after.get("error_1_mHa")
        e2 = after.get("error_2_mHa")
        gap = after.get("E_gap")
        return bool(rep.get("after_passes")) and e1 is not None and e2 is not None and gap is not None and (
            float(e1) <= 20.0 and float(e2) <= 20.0 and float(gap) > E_GAP_MIN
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

    best_verified = None
    tried = []
    mission_log = []

    def save_summary():
        payload = dict(best_verified=best_verified, tried=tried, missions=mission_log, elapsed_s=round(time.time() - t0, 2))
        (OUT / SUMMARY_NAME).write_text(json.dumps(payload, indent=2, default=str))

    def refit_compile_verify(tag, W_all_raw, w_init, W_init, batch_size):
        nonlocal best_verified
        Rt, Bt, Ct = w_init.shape
        # Apply EXACT zero-error free g_bhi monomial gauge for this batch_size!
        W_all = np.vstack([
            gauge_transform_to_addrs(W_all_raw[:N], 0, batch_size),
            gauge_transform_to_addrs(W_all_raw[N:], N, batch_size),
        ])
        stage = OUT / f"stage_{tag}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        npz_path = stage / "submission.npz"
        write_submission_npz(npz_path, W_all, w_init, W_init)
        P = dr.femoco_problem(npz_path, W_all.astype(np.int64), BROT, VERIF_DIR)
        st_pre = P.official(P.y0())
        print(f"  [{tag}] pre-refit official: e1={st_pre['error_1']*1e3:.4f}, e2={st_pre['error_2']*1e3:.4f}, "
              f"lam_eff={st_pre['lambda_eff']:.5f}, E_gap={st_pre['E_gap']:.5f}, passes={P.passes(st_pre)}", flush=True)
        slot_tof = compile_loaders(W_all, stage, tag, batch_size=batch_size)
        refit_b = OUT / f"refitB_{tag}"
        if refit_b.exists():
            shutil.rmtree(refit_b)
        print(f"  [{tag}] dfthc_refit.run arm=B rounds=10 max_evals=1000 kick_rounds=3 e2t=19.99985", flush=True)
        try:
            rep_b = dr.run(
                stage, refit_b,
                verifier_dir=str(VERIF_DIR),
                kickmix_dir=str(Path(kickmix.__file__).parent),
                arm="B", rounds=10, max_evals=1000,
                kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                threads=4, gauge_procs=4, verify_after=False,
            )
        except Exception as exc:
            print(f"  [{tag}] dfthc_refit arm=B failed: {exc}", flush=True)
            traceback.print_exc()
            tried.append(dict(tag=tag, shape=[Rt, Bt, Ct], brot=BROT, batch_size=batch_size, status="refit_fail", error=str(exc), pre=st_pre, slot_tof=slot_tof))
            save_summary()
            return False
        (OUT / f"refit_{tag}_B.json").write_text(json.dumps(rep_b, indent=2, default=str))
        print(f"  [{tag}] arm=B after: {json.dumps(rep_b.get('after'), default=str)} passes={refit_passes(rep_b)}", flush=True)
        if not refit_passes(rep_b):
            tried.append(dict(tag=tag, shape=[Rt, Bt, Ct], brot=BROT, batch_size=batch_size, status="gate_fail", arm="B", after=rep_b.get("after"), pre=st_pre, slot_tof=slot_tof))
            save_summary()
            return False
        final_dir = refit_b / "dfthcsos"
        rep_final = rep_b
        refit_a = OUT / f"refitA_{tag}"
        if refit_a.exists():
            shutil.rmtree(refit_a)
        try:
            rep_a = dr.run(
                final_dir, refit_a,
                verifier_dir=str(VERIF_DIR),
                kickmix_dir=str(Path(kickmix.__file__).parent),
                arm="A", rounds=6, max_evals=600,
                kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                threads=4, gauge_procs=4, verify_after=False,
            )
            (OUT / f"refit_{tag}_A.json").write_text(json.dumps(rep_a, indent=2, default=str))
            print(f"  [{tag}] arm=A after: {json.dumps(rep_a.get('after'), default=str)} passes={refit_passes(rep_a)}", flush=True)
            if refit_passes(rep_a):
                final_dir = refit_a / "dfthcsos"
                rep_final = rep_a
        except Exception as exc:
            print(f"  [{tag}] arm=A failed, keeping arm=B output: {exc}", flush=True)

        print(f"  [{tag}] Running UNMODIFIED official dfthcsos.verify.verify on {final_dir}", flush=True)
        try:
            vres = official_verify(final_dir)
        except Exception as exc:
            print(f"  *** OFFICIAL VERIFY [{tag}] FAILED: {exc} ***", flush=True)
            traceback.print_exc()
            tried.append(dict(tag=tag, shape=[Rt, Bt, Ct], brot=BROT, batch_size=batch_size, status="verify_fail", error=str(exc), slot_tof=slot_tof))
            save_summary()
            return False
        (OUT / f"official_{tag}.json").write_text(json.dumps(vres, indent=2, default=str))
        score = vres.get("score")
        delta = None if score is None else float(score) - V91_SCORE
        print("  OFFICIAL JSON:", json.dumps(vres, default=str), flush=True)
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={vres.get('status')} score={score} "
              f"delta={delta} lambda_eff={vres.get('lambda_eff')} "
              f"toffoli_count={vres.get('toffoli_count')} num_qubits={vres.get('num_qubits')} ***", flush=True)
        tried.append(dict(
            tag=tag, shape=[Rt, Bt, Ct], brot=BROT, batch_size=batch_size, slot_tof=slot_tof,
            status=vres.get("status"), score=score, delta_vs_249036178_11=delta,
            toffoli_count=vres.get("toffoli_count"), num_qubits=vres.get("num_qubits"),
            lambda_eff=vres.get("lambda_eff"), metrics=vres.get("metrics"), resources=vres.get("resources"),
        ))
        passed = (vres.get("status") == "PASS" and score is not None)
        if passed:
            if float(score) < V91_SCORE:
                vdir = OUT / f"pass_{tag}"
                if vdir.exists():
                    shutil.rmtree(vdir)
                shutil.copytree(final_dir, vdir)
            if best_verified is None or float(score) < float(best_verified["score"]):
                best_verified = dict(tag=tag, shape=[Rt, Bt, Ct], brot=BROT, batch_size=batch_size, slot_tof=slot_tof, **vres)
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(final_dir, bdir)
                print(f"  [{tag}] NEW BEST VERIFIED SCORE {float(score):,.2f} copied to {bdir}", flush=True)
        save_summary()
        return passed

    # =========================================================================
    # 55x HOUSEHOLDER PROFILE-EIGENVALUE ATOM-EXCHANGE + RESIDUAL TELEPORTATION
    # =========================================================================
    unit_eye = np.eye(N - 1, dtype=np.int64)
    rng_px = np.random.default_rng(SEED)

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
        val, V = np.linalg.eigh(G_full)
        y = V[:, -C_use:] * np.sqrt(np.maximum(val[-C_use:], 0.0))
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

    def residual_teleport_words(D, X_r, n_modes=3, top_orb=3):
        R_res = D - X_r @ X_r.T
        V_sub = rng_px.normal(size=(M_pair, n_modes + 2))
        V_sub, _ = np.linalg.qr(V_sub, mode="reduced")
        for _ in range(5):
            V_sub, _ = np.linalg.qr(R_res @ V_sub, mode="reduced")
        B_sub = V_sub.T @ (R_res @ V_sub)
        evals_s, evecs_s = np.linalg.eigh(0.5 * (B_sub + B_sub.T))
        order_s = np.argsort(-evals_s)[:n_modes]
        orb_vecs = []
        for idx_s in order_s:
            v_mode = V_sub @ evecs_s[:, idx_s]
            M_orb = px_unpack(v_mode)
            ev_o, U_o = np.linalg.eigh(0.5 * (M_orb + M_orb.T))
            for po in np.argsort(-np.abs(ev_o))[:top_orb]:
                orb_vecs.append(U_o[:, po])
        U_mat = np.asarray(orb_vecs, dtype=np.float64)
        out = [px_snap(U_mat, mode="rint")]
        if BROT <= 6:
            out.append(px_snap(U_mat, mode="floor"))
            out.append(px_snap(U_mat, mode="ceil"))
        return np.vstack(out)

    save_summary()

    Rt, Bt, Ct = R_TARGET, B_TARGET, C_TARGET
    A = N + Rt * Bt
    H = (A + 15) // 16
    nsel = (A - 1).bit_length()
    hc0 = V.heuristic_costs(N, Rt, Bt, Ct, BROT)
    print(f"\n================ {SNAME} (R={Rt}, B={Bt}, C={Ct}, brot={BROT}, A={A}, H={H}, sel={nsel}, RC={Rt*Ct}, T_heur={hc0['toffoli']}, hq={hc0['qubits']}) ================", flush=True)

    # Donor pool: V91's 1,143 exact physical orbitals snapped onto BROT-bit grid (with rint + floor/ceil for brot=6)
    u_v91_2b = decode_theta_np(W_v91[N:].astype(np.float64) * (np.pi / 64.0))
    if BROT == 7:
        donor_w = W_v91[N:].astype(np.int64) % 128
    else:
        dw_r = px_snap(u_v91_2b, mode="rint")
        dw_f = px_snap(u_v91_2b, mode="floor")
        dw_c = px_snap(u_v91_2b, mode="ceil")
        # Pick closest snap per V91 orbital
        ur, uf, uc = px_decode(dw_r), px_decode(dw_f), px_decode(dw_c)
        ovr = np.abs(np.sum(u_v91_2b * ur, axis=1))
        ovf = np.abs(np.sum(u_v91_2b * uf, axis=1))
        ovc = np.abs(np.sum(u_v91_2b * uc, axis=1))
        donor_w = np.where((ovf > ovr)[:, None] & (ovf >= ovc)[:, None], dw_f, np.where((ovc > ovr)[:, None], dw_c, dw_r))
    donor_u = px_decode(donor_w)
    P_don_all = px_atoms(donor_u)

    # Orthogonal Pivoted-Cholesky spectral partitioning into Rt groups of Bt well-conditioned atoms!
    avail = np.ones(len(donor_w), dtype=bool)
    words_list, P_list, w_list, X_list = [], [], [], []
    D_rem = T_64.copy()
    for r in range(Rt):
        cand_idx = np.flatnonzero(avail)
        P_orth = P_don_all[:, cand_idx].copy() if len(cand_idx) else np.zeros((M_pair, 0))
        DP_orth = D_rem @ P_orth if len(cand_idx) else np.zeros((M_pair, 0))
        chosen_local = []
        chosen_words = []
        chosen_P = []
        Q_basis = []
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
                chosen_words.append(donor_w[g_idx].copy())
                chosen_P.append(P_don_all[:, g_idx].copy())
                q_vec = P_orth[:, best_loc] / np.sqrt(nrms2[best_loc])
                Q_basis.append(q_vec)
                Dq_vec = D_rem @ q_vec
                proj = q_vec @ P_orth
                P_orth -= np.outer(q_vec, proj)
                DP_orth -= np.outer(Dq_vec, proj)
            else:
                tp_fb = residual_teleport_words(D_rem, np.zeros((M_pair, 1), dtype=np.float64), n_modes=4, top_orb=4)
                P_fb = px_atoms(px_decode(tp_fb))
                P_fb_o = P_fb - (np.column_stack(Q_basis) @ (np.column_stack(Q_basis).T @ P_fb)) if Q_basis else P_fb
                nfb = np.linalg.norm(P_fb_o, axis=0)
                bi = int(np.argmax(nfb))
                chosen_words.append(tp_fb[bi].copy())
                chosen_P.append(P_fb[:, bi].copy())
                Q_basis.append(P_fb_o[:, bi] / max(float(nfb[bi]), 1e-12))
        if chosen_local:
            avail[cand_idx[chosen_local]] = False
        wr_words = np.asarray(chosen_words, dtype=np.int64)
        P_r = np.column_stack(chosen_P)
        Qf, Rf, _, _, Gf, _ = px_build_group_state(P_r, D_rem)
        min_sv = float(np.min(np.linalg.svd(Rf, compute_uv=False)))
        wr_w, X_r = px_fit_from_state(Qf, Rf, Gf, Ct, None)
        words_list.append(wr_words)
        P_list.append(P_r)
        w_list.append(wr_w)
        X_list.append(X_r)
        D_rem = D_rem - X_r @ X_r.T
        if r in (0, Rt // 2, Rt - 1):
            print(f"  [{SNAME} init g={r:2d}] min_sv={min_sv:.4f} rem={1000*float(np.linalg.norm(D_rem)):.2f} mHa", flush=True)

    for isw in range(5):
        for r in range(Rt):
            other = np.hstack([x for s, x in enumerate(X_list) if s != r])
            D = T_64 - other @ other.T
            Qf, Rf, _, _, Gf, _ = px_build_group_state(P_list[r], D)
            w_list[r], X_list[r] = px_fit_from_state(Qf, Rf, Gf, Ct, X_list[r])
        e_isw = float(np.linalg.norm(np.hstack(X_list) @ np.hstack(X_list).T - T_64))
        print(f"  [{SNAME} init-fit sw={isw}] e2={1000*e_isw:.4f} mHa", flush=True)

    def eval_dict_for_C(C_eval, n_fit_sw=6):
        Xl = [x.copy() for x in X_list]
        wl = [None] * Rt
        # Initialize Xl at C_eval
        for r in range(Rt):
            other = np.hstack([x for s, x in enumerate(Xl) if s != r])
            D = T_64 - other @ other.T
            Qf, Rf, _, _, Gf, _ = px_build_group_state(P_list[r], D)
            wl[r], Xl[r] = px_fit_from_state(Qf, Rf, Gf, C_eval, None)
        for _ in range(n_fit_sw):
            for r in range(Rt):
                other = np.hstack([x for s, x in enumerate(Xl) if s != r])
                D = T_64 - other @ other.T
                Qf, Rf, _, _, Gf, _ = px_build_group_state(P_list[r], D)
                wl[r], Xl[r] = px_fit_from_state(Qf, Rf, Gf, C_eval, Xl[r])
        e2_c = float(np.linalg.norm(np.hstack(Xl) @ np.hstack(Xl).T - T_64))
        return 1000.0 * e2_c, np.stack(wl, axis=0)

    e_cur = float(np.linalg.norm(np.hstack(X_list) @ np.hstack(X_list).T - T_64))
    search_deadline = t0 + SEARCH_HOURS * 3600.0
    t_sw0 = time.time()
    sw_log = []

    for sweep in range(2500):
        if time.time() >= search_deadline or e_cur <= 0.01650:
            break
        sw_acc = 0
        tp_acc = 0
        for r in rng_px.permutation(Rt):
            if time.time() >= search_deadline or e_cur <= 0.01650:
                break
            other = np.hstack([x for s, x in enumerate(X_list) if s != r])
            D = T_64 - other @ other.T
            Q_full, R_full, DP_r, DQ_full, G_full, S_inv = px_build_group_state(P_list[r], D)
            w_list[r], X_list[r] = px_fit_from_state(Q_full, R_full, G_full, Ct, X_list[r])
            tp_words = residual_teleport_words(D, X_list[r], n_modes=3, top_orb=3)

            for b_pos, b in enumerate(rng_px.permutation(Bt)):
                if time.time() >= search_deadline:
                    break
                if b_pos == Bt // 2:
                    tp_words = residual_teleport_words(D, X_list[r], n_modes=3, top_orb=3)
                row = words_list[r][b] % MOD
                u = px_decode(row[None])[0]
                z = X_list[r] @ w_list[r][b]
                ez = X_list[r] @ (X_list[r].T @ z) - D @ z

                J_jac = (px_decode(row + QTURN * unit_eye) - px_decode(row - QTURN * unit_eye)) * 0.5
                drive = px_unpack(ez) @ u
                g = 4.0 * (J_jac @ drive)
                h = 4.0 * float(z @ z) * np.sum(J_jac * J_jac, axis=1) + 8.0 * (J_jac @ (px_unpack(z) @ u)) ** 2
                top = np.argsort(np.abs(g) * delta_ang - 0.5 * h * (delta_ang ** 2))[::-1][:8]

                cand = [row.copy()]
                for j in top:
                    cand.extend((row + unit_eye[j], row - unit_eye[j]))
                for j, k in combinations(top[:4], 2):
                    for a in (-1, 1):
                        for c in (-1, 1):
                            cand.append(row + a * unit_eye[j] + c * unit_eye[k])
                for count in (4, 8):
                    ids = top[:count]
                    jump = np.zeros_like(row)
                    jump[ids] = np.clip(np.rint(-g[ids] / (delta_ang * h[ids] + 1e-25)), -3, 3)
                    cand.append(row + jump)

                drive -= u * float(u @ drive)
                dn = float(np.linalg.norm(drive))
                if dn > 1e-30:
                    drive /= dn
                    u_steps = u[None, :] - np.array([0.03, 0.08, 0.18])[:, None] * drive[None, :]
                    cand.extend(px_snap(u_steps, mode="rint"))
                    if BROT <= 6:
                        cand.extend(px_snap(u_steps[:2], mode="floor"))
                        cand.extend(px_snap(u_steps[:2], mode="ceil"))
                cand.extend(donor_w[np.argsort(np.abs(donor_u @ u))[-4:]])
                cand.extend(tp_words)
                code = np.unique(np.asarray(cand, dtype=np.int64) % MOD, axis=0)

                W_b = householder_perp(S_inv[b, :])
                Z_raw = px_atoms(px_decode(code))
                C_m = W_b.T @ (Q_full.T @ Z_raw)
                Z = Z_raw - Q_full @ (W_b @ C_m)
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
                    if any((win_row == tw).all() for tw in tp_words):
                        tp_acc += 1
                    p_win = px_atoms(px_decode(win_row[None]))[:, 0]
                    words_list[r][b] = win_row
                    P_list[r][:, b] = p_win
                    DP_r[:, b] = D @ p_win
                    Q_full, R_full, DP_r, DQ_full, G_full, S_inv = px_build_group_state(P_list[r], D, DP_r=DP_r)
                    w_list[r], X_list[r] = px_fit_from_state(Q_full, R_full, G_full, Ct, X_list[r])
                    sw_acc += 1

        F = np.hstack(X_list)
        e_new = float(np.linalg.norm(F @ F.T - T_64))
        de_mha = 1000.0 * (e_new - e_cur)
        e_cur = e_new
        extra = ""
        if sweep % 25 == 0:
            e2_full, _ = eval_dict_for_C(Bt, n_fit_sw=3)
            extra = f" | full-rank C={Bt}: {e2_full:.4f} mHa"
        print(f"    [{SNAME} sw={sweep:3d}] ({time.time()-t_sw0:6.1f}s) acc={sw_acc:4d} (tp={tp_acc:3d}) "
              f"e2={1000.0*e_cur:.4f} mHa (de={de_mha:+.4f}){extra}", flush=True)
        sw_log.append(dict(sw=sweep, acc=sw_acc, tp=tp_acc, e2_mha=1000.0 * e_cur, t=round(time.time() - t_sw0, 1)))
        if sweep % 10 == 0 or e_cur <= 0.01995:
            W2_s = np.vstack(words_list)
            w_s = np.stack(w_list, axis=0)
            np.savez_compressed(OUT / f"ckpt_{SNAME}.npz", W2=W2_s, w=w_s, brot=np.int64(BROT), e2_mha=np.float64(1000.0 * e_cur))
            mission_log[:] = [dict(name=SNAME, last_sw=sweep, e2_mha=1000.0 * e_cur, log_tail=sw_log[-10:])]
            save_summary()
        if sw_acc == 0:
            break

    # Evaluate converged dictionary across C_TRY (including full-rank C=Bt diagnostic!)
    W2_raw = np.vstack(words_list)
    c_diag = {}
    cand_Cs = []
    for Ce in C_TRY:
        e2_ce, w_ce = eval_dict_for_C(Ce, n_fit_sw=8)
        c_diag[str(Ce)] = round(e2_ce, 4)
        print(f"  [{SNAME} post-C-sweep] C={Ce:2d} -> e2={e2_ce:.4f} mHa", flush=True)
        if e2_ce <= 21.50:
            cand_Cs.append((Ce, e2_ce, w_ce))
    mission_log.append(dict(name=SNAME + "_c_diag", c_diag=c_diag))
    save_summary()

    if not cand_Cs:
        # Save best-effort C=Bt checkpoint anyway for chaining!
        e2_fb, w_fb = eval_dict_for_C(Ct, n_fit_sw=8)
        W_fb = -0.5 * w_fb.sum(axis=1)
        np.savez_compressed(OUT / f"cand_{SNAME}_unfinished.npz", W2=W2_raw, w=w_fb, W=W_fb, brot=np.int64(BROT), e2_mha=np.float64(e2_fb))
        print(f"  [{SNAME}] No C in {C_TRY} reached <= 21.50 mHa (c_diag={c_diag}); saved checkpoint for chaining.", flush=True)
    else:
        # Pick up to 2 lowest-C feasible candidates (lowest T_heur first!)
        cand_Cs.sort(key=lambda x: x[0])
        for Ce, e2_ce, w_ce in cand_Cs[:2]:
            ctag = f"{SNAME}_C{Ce}"
            W_ce = -0.5 * w_ce.sum(axis=1)
            # 1) Alternating 1-body solver (crucial for brot=6!)
            W1_ce, W_q = solve_1body_alt(W2_raw, w_ce, W_ce, ctag)
            W_all_raw = np.vstack([W1_ce, W2_raw])
            # 2) Exact 0-error O(C) Jacobi Lambda_H2 minimizer!
            w_j, W_j = jacobi_oc_gauge_crush(w_ce, W_q, n_sweeps=14)
            # 3) FP64 (w, W) lam_eff crusher
            w_f, W_f, st_f = crush_lam_wW_fp64(W_all_raw, w_j, W_j, max_iter=900)
            np.savez_compressed(
                OUT / f"cand_{ctag}.npz", angle_words=W_all_raw, w=w_f, W=W_f, brot=np.int64(BROT),
                e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]), lam_eff=np.float64(st_f["lam_eff"]),
            )
            print(f"  [{ctag}] post-crush e1={st_f['e1_mha']:.4f} e2={st_f['e2_mha']:.4f} mHa "
                  f"lam_eff={st_f['lam_eff']:.5f} E_gap={st_f['e_gap']:.5f}", flush=True)
            if st_f["e2_mha"] <= 21.50 and st_f["e1_mha"] <= 21.50:
                for J_use in JS_TRY:
                    refit_compile_verify(f"{ctag}_J{J_use}", W_all_raw, w_f, W_f, J_use)

    save_summary()
    score = best_verified["score"] if best_verified else None
    print(f"\nALL DONE in {time.time() - t0:.1f}s! Best verified score: {score}", flush=True)


if __name__ == "__main__":
    main()
'''


def build_one(account, slug, sname, R, B, C, C_try, brot, Js, seed, hours, out_folder):
    b64_refit = base64.b64encode(gzip.compress(REFIT_PATH.read_bytes(), compresslevel=9)).decode("ascii")
    b64_h8 = base64.b64encode(gzip.compress(H8_BROT_PATH.read_bytes(), compresslevel=9)).decode("ascii")
    code = (
        TEMPLATE
        .replace("__DOC__", f"{account}/{slug}: ({R},{B},{C}) brot={brot} Js={Js} 55x-Householder profx + O(C) Jacobi + H8 + verify.py")
        .replace("__B64_REFIT__", b64_refit)
        .replace("__B64_H8__", b64_h8)
        .replace("__SNAME__", sname)
        .replace("__R_TARGET__", str(R))
        .replace("__B_TARGET__", str(B))
        .replace("__C_TARGET__", str(C))
        .replace("__C_TRY__", repr(C_try))
        .replace("__BROT__", str(brot))
        .replace("__JS_TRY__", repr(Js))
        .replace("__SEED__", str(seed))
        .replace("__SEARCH_HOURS__", str(hours))
    )
    kdir = EXP / out_folder
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"run_{sname.lower()}.py"
    py_path = kdir / py_name
    py_path.write_text(code)
    py_compile.compile(str(py_path), doraise=True)

    # Mount V91 source matching account!
    v91_src = "jiyujia/qcc-chem-v91-prune-c-20261201" if account == "jiyujia" else "ccjjllt/qcc-chem-gpu-turbo-v2-20261201"
    meta = {
        "id": f"{account}/{slug}",
        "title": slug,
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "kernel_sources": [v91_src],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {account}/{slug} -> {py_path} ({py_path.stat().st_size:,} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["r15_b63_b6", "r20_b47_b7", "r20_b47_b6", "all"], default="all")
    ap.add_argument("--account", default="jiyujia")
    args = ap.parse_args()
    presets = {
        "r15_b63_b6": (
            "qcc-chem-r15-b63-c48-b6-profx-20261201", "R15_B63_C48_b6_profx",
            15, 63, 48, [44, 48, 54, 60, 63], 6, [7, 6], 15636, 7.0,
            f"kaggle_{args.account}_r15_b63_c48_b6_profx",
        ),
        "r20_b47_b7": (
            "qcc-chem-r20-b47-c38-b7-profx-20261201", "R20_B47_C38_b7_profx",
            20, 47, 38, [36, 38, 40, 44, 47], 7, [5], 20477, 7.0,
            f"kaggle_{args.account}_r20_b47_c38_b7_profx",
        ),
        "r20_b47_b6": (
            "qcc-chem-r20-b47-c40-b6-profx-20261201", "R20_B47_C40_b6_profx",
            20, 47, 40, [36, 40, 44, 47], 6, [7, 6], 20476, 7.0,
            f"kaggle_{args.account}_r20_b47_c40_b6_profx",
        ),
    }
    keys = list(presets.keys()) if args.preset == "all" else [args.preset]
    for k in keys:
        build_one(args.account, *presets[k])


if __name__ == "__main__":
    main()

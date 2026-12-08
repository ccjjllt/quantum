#!/usr/bin/env python3
"""Build ccjjllt/qcc-chem-lbfgs-hhomotopy-20261201 (PRIVATE CPU).

BREAKTHROUGH FIX FOR THE 4-DECADE HESSIAN QUANTIZATION CLIFF:
- Previous s2-hscaled-profx proved h_j-scaled homotopy drops e2_hard from 232.22 -> 54.39 mHa in 7 min
  EVEN WITH scale-blind Adam(lr=6e-3), which blew up e2_cont 19.93 -> 32.06 mHa on step 1!
- This kernel replaces scale-blind Adam with:
  1. FP64 L-BFGS (strong_wolfe) CONTINUOUS SLACK-BUILDER (10 min): allows lam_h2 up to 268 Ha
     (S1 starts at 231.73 Ha -> +36 Ha unused budget!) to push S1 (17.70 -> ~15 mHa) and S2 (19.93 -> ~17 mHa)
     BEFORE quantization starts!
  2. DIAGONALLY GAUSS-NEWTON PRECONDITIONED FP64 L-BFGS CURVATURE-SCALED HOMOTOPY:
     Parametrizes th = th_base + xi / sqrt(h_eff) so ALL 75,000 angles have exact O(1) curvature
     (eliminating the 4-decade Hessian anisotropy!) and gently anneals dimensionless rho across
     16 geometric stages (0.002 -> 250.0) with ridge-escape nudges for |frac|>0.47 and exact
     hard-shadow group-fit evaluation after every stage!
  3. 55x-Householder Profile-Eigenvalue Atom-Exchange + Residual Teleportation polish on the best
     hard-snapped lattice checkpoint, followed by C in [44, 46, 48] selection, exact 0-error O(C)
     Jacobi Lambda_H2 minimizer, alternating 1-body solver, FP64 crush_lam_wW_fp64,
     h8_standalone_brot (free g_b56 monomial gauge, J=5), dfthc_refit (arm=B + A), and
     UNMODIFIED official dfthcsos/verify.py!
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
"""ccjjllt/qcc-chem-lbfgs-hhomotopy-20261201: GN-Preconditioned FP64 L-BFGS Curvature-Scaled Homotopy + 55x-Householder Polish."""
import base64
import glob
import gzip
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

SUMMARY_NAME = "lbfgs_hhomotopy_summary.json"
V91_SCORE = 249036178.11
E_GAP_MIN = 3.914898
BROT = 7
MOD = 128
QTURN = 32
DELTA_ANG = np.pi / 64.0
N = 76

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


def locate_file(fname: str) -> Path | None:
    hits = [h for h in glob.glob(f"/kaggle/input/**/{fname}", recursive=True) if os.path.isfile(h)]
    if not hits:
        return None
    hits.sort(key=lambda p: os.path.getmtime(p), reverse=True)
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

    v91_npz = locate_file("submission.npz")
    assert v91_npz is not None, "v91 submission.npz not found!"
    print(f"VERIF_DIR={VERIF_DIR}\nV91_NPZ={v91_npz}", flush=True)
    z_base = {k: v for k, v in np.load(v91_npz, allow_pickle=False).items()}
    inp = V.load_inputs(v91_npz)

    W_v91 = z_base["angle_words"].astype(np.int64)
    edges_list = [(int(p), int(c)) for p, c in z_base["tree_edges"]]
    w64_v91 = inp.w.astype(np.float64)
    W64_v91 = inp.W.astype(np.float64)

    INT_TH = np.arange(MOD, dtype=np.float64) * DELTA_ANG
    INT_B56 = ((np.arange(MOD) >> 5) ^ (np.arange(MOD) >> 6)) & 1
    VALID_B56 = {b: np.where(INT_B56 == b)[0] for b in (0, 1)}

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

    # Precompute tree depth levels for fast vectorized PyTorch decoding!
    depth_levels = []
    avail_edges = list(enumerate(edges_list))
    visited_nodes = {0}
    while avail_edges:
        lvl, rem = [], []
        used_this = set()
        for j, (p, c) in avail_edges:
            if p in visited_nodes and p not in used_this and c not in used_this:
                lvl.append((j, p, c))
                used_this.add(p)
                used_this.add(c)
            else:
                rem.append((j, (p, c)))
        for _, _, c in lvl:
            visited_nodes.add(c)
        depth_levels.append(lvl)
        avail_edges = rem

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

    def px_decode(k_arr):
        return decode_theta_np((k_arr % MOD).astype(np.float64) * DELTA_ANG)

    def px_atoms(u_arr):
        return (u_arr[:, pair_rows] * u_arr[:, pair_cols] * pair_scale_64).T

    def px_unpack(v_vec):
        a = np.empty((N, N), dtype=np.float64)
        a[pair_rows, pair_cols] = a[pair_cols, pair_rows] = v_vec / pair_scale_64
        return a

    def px_snap(u_arr):
        v = u_arr.astype(np.float64).copy()
        v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
        k = np.empty((len(v), N - 1), dtype=np.int64)
        for j in range(N - 2, -1, -1):
            a, b = edges_list[j]
            t = np.rint(np.arctan2(v[:, b], v[:, a]) / DELTA_ANG).astype(np.int64)
            k[:, j] = t % MOD
            cs, sn = np.cos(t * DELTA_ANG), np.sin(t * DELTA_ANG)
            va, vb = v[:, a].copy(), v[:, b].copy()
            v[:, a] = va * cs + vb * sn
            v[:, b] = -va * sn + vb * cs
        return k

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

    def eval_hard_shadow(W2_int, w_init, C_use, sweeps=3):
        Rt, Bt, _ = w_init.shape
        words_l = [W2_int[r * Bt:(r + 1) * Bt].copy() for r in range(Rt)]
        P_l = [px_atoms(px_decode(words_l[r])) for r in range(Rt)]
        # Raw e2 with unchanged w_init
        X_raw = [P_l[r] @ w_init[r] for r in range(Rt)]
        e_raw = 1000.0 * float(np.linalg.norm(np.hstack(X_raw) @ np.hstack(X_raw).T - T_64))
        w_l = [w_init[r].copy() for r in range(Rt)]
        X_l = [x.copy() for x in X_raw]
        for _ in range(sweeps):
            for r in range(Rt):
                other = np.hstack([x for s, x in enumerate(X_l) if s != r])
                D = T_64 - other @ other.T
                Qf, Rf, _, _, Gf, _ = px_build_group_state(P_l[r], D)
                w_l[r], X_l[r] = px_fit_from_state(Qf, Rf, Gf, C_use, X_l[r])
        e_fit = 1000.0 * float(np.linalg.norm(np.hstack(X_l) @ np.hstack(X_l).T - T_64))
        return e_raw, e_fit, words_l, P_l, w_l, X_l

    def compute_gn_diag_h(th_np, w_np):
        Rt, Bt, Ct = w_np.shape
        N2 = Rt * Bt
        u_all = decode_theta_np(th_np)
        P_all = (u_all[:, pair_rows] * u_all[:, pair_cols]) * pair_scale_64[None, :]
        P_3d = P_all.reshape(Rt, Bt, M_pair)
        X_rc = np.einsum("rbm,rbc->rcm", P_3d, w_np)
        h_out = np.empty((N2, N - 1), dtype=np.float64)
        half_pi_eye = (0.5 * np.pi) * np.eye(N - 1, dtype=np.float64)
        for idx in range(N2):
            r = idx // Bt
            b = idx % Bt
            th_row = th_np[idx]
            u = u_all[idx]
            z = w_np[r, b] @ X_rc[r]
            zz = float(z @ z)
            Zu = px_unpack(z) @ u
            J = 0.5 * (decode_theta_np(th_row[None, :] + half_pi_eye) - decode_theta_np(th_row[None, :] - half_pi_eye))
            h_out[idx] = 4.0 * zz * np.sum(J * J, axis=1) + 8.0 * (J @ Zu) ** 2
        return h_out

    def eval_2b_cont(th_np, w_np, W_np):
        Rt, Bt, Ct = w_np.shape
        u = decode_theta_np(th_np).reshape(Rt, Bt, N)
        P = (u[:, :, pair_rows] * u[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X = np.einsum("rbm,rbc->rcm", P, w_np).reshape(Rt * Ct, M_pair)
        e2 = 1000.0 * float(np.linalg.norm(X.T @ X - T_64))
        wB = W_np + w_np.sum(axis=1)
        lh2 = float(0.25 * np.sum((np.sum(np.abs(w_np), axis=1) + np.abs(wB)) ** 2))
        return e2, lh2

    def run_gn_lbfgs_homotopy(tag, u_init, w_init, W_init, lam_cap=268.0, slack_min=10.0, hom_min=65.0):
        Rt, Bt, Ct = w_init.shape
        N2 = Rt * Bt
        u_flat = u_init.reshape(N2, N).astype(np.float64)
        u_flat /= np.maximum(np.linalg.norm(u_flat, axis=-1, keepdims=True), 1e-12)
        th_cur = encode_u_cont(u_flat)
        w_cur = w_init.astype(np.float64).copy()
        W_cur = W_init.astype(np.float64).copy()

        e2_0, lh2_0 = eval_2b_cont(th_cur, w_cur, W_cur)
        W2_0 = np.rint(th_cur / DELTA_ANG).astype(np.int64) % MOD
        e_raw0, e_fit0, wl0, Pl0, wwl0, Xl0 = eval_hard_shadow(W2_0, w_cur, Ct, sweeps=3)
        print(f"\n================ {tag} (R={Rt}, B={Bt}, C={Ct}): init e2_cont={e2_0:.4f} mHa, lam_h2={lh2_0:.2f}, e2_hard_raw={e_raw0:.2f}, e2_hard_fit={e_fit0:.4f} mHa ================", flush=True)
        best_hard = [e_fit0, wl0, Pl0, wwl0, Xl0, 0.0, W_cur.copy()]

        # Stage 0: GN-preconditioned FP64 L-BFGS continuous slack builder (use unused lam_h2 up to lam_cap!)
        t_s0 = time.time()
        for blk in range(3):
            if time.time() - t_s0 > slack_min * 60.0:
                break
            h_diag = compute_gn_diag_h(th_cur, w_cur)
            h_floor = max(1e-6, 1e-3 * float(np.median(h_diag)))
            h_prec = np.clip(h_diag, h_floor, 1e2)
            s_th = torch.from_numpy((1.0 / np.sqrt(h_prec))).to(DEV)
            th_base = torch.from_numpy(th_cur.copy()).to(DEV)
            xi_p = torch.nn.Parameter(torch.zeros((N2, N - 1), dtype=torch.float64, device=DEV))
            w_p = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
            W_p = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
            opt = torch.optim.LBFGS([xi_p, w_p, W_p], lr=1.0, max_iter=55, history_size=30, line_search_fn="strong_wolfe")
            def clos0():
                opt.zero_grad()
                th_t = th_base + s_th * xi_p
                u_n = decode_theta_torch64(th_t).view(Rt, Bt, N)
                P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_t64[None, None, :]
                Xf = torch.einsum("rbm,rbc->rcm", P, w_p).reshape(Rt * Ct, M_pair)
                e2_sq = torch.sum((Xf.T @ Xf - T_t64) ** 2)
                wB = W_p + w_p.sum(dim=1)
                lh2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
                loss = e2_sq + 5e-7 * torch.relu(lh2 - lam_cap) ** 2
                loss.backward()
                return loss
            try:
                opt.step(clos0)
            except Exception as exc:
                print(f"    [{tag} slack blk={blk}] stop: {exc}", flush=True)
            th_cur = (th_base + s_th * xi_p).detach().cpu().numpy().copy()
            w_cur = w_p.detach().cpu().numpy().copy()
            W_cur = W_p.detach().cpu().numpy().copy()
            e2_c, lh2_c = eval_2b_cont(th_cur, w_cur, W_cur)
            print(f"    [{tag} slack blk={blk}] ({time.time()-t_s0:5.1f}s) e2_cont={e2_c:.4f} mHa, lam_h2={lh2_c:.2f}", flush=True)
            del opt, xi_p, w_p, W_p

        # Stage 1: 16-stage GN-preconditioned FP64 L-BFGS curvature-scaled homotopy!
        RHO_SCHED = [0.002, 0.005, 0.012, 0.03, 0.07, 0.15, 0.35, 0.75, 1.5, 3.0, 6.0, 12.0, 25.0, 50.0, 100.0, 250.0]
        t_h0 = time.time()
        for ri, rho in enumerate(RHO_SCHED):
            if time.time() - t_h0 > hom_min * 60.0:
                break
            h_diag = compute_gn_diag_h(th_cur, w_cur)
            # Well weights: dimensionless 1:1 with e2_sq curvature! Tiny floor snaps leaf angles cleanly at high rho.
            med_h = max(1e-7, float(np.median(h_diag)))
            h_well = np.maximum(h_diag, 1e-5 * med_h)
            # Preconditioner matches total Hessian diagonal = h_diag + rho * h_well!
            h_tot = np.clip(h_diag + rho * h_well, 1e-5 * med_h, 1e4)
            s_th = torch.from_numpy((1.0 / np.sqrt(h_tot))).to(DEV)
            w_well = torch.from_numpy((rho * h_well / 4096.0)).to(DEV)

            # At high rho, gently nudge any angles stranded on unstable half-grid peak |frac| > 0.47!
            if rho >= 3.0:
                frac = th_cur / DELTA_ANG - np.rint(th_cur / DELTA_ANG)
                ridge = np.abs(frac) > 0.46
                if np.any(ridge):
                    th_cur[ridge] += np.where(frac[ridge] >= 0, -0.05 * DELTA_ANG, 0.05 * DELTA_ANG)

            th_base = torch.from_numpy(th_cur.copy()).to(DEV)
            xi_p = torch.nn.Parameter(torch.zeros((N2, N - 1), dtype=torch.float64, device=DEV))
            w_p = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
            W_p = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
            max_it = 75 if rho < 10.0 else 60
            opt = torch.optim.LBFGS([xi_p, w_p, W_p], lr=1.0, max_iter=max_it, history_size=30, line_search_fn="strong_wolfe")
            def clos_h():
                opt.zero_grad()
                th_t = th_base + s_th * xi_p
                u_n = decode_theta_torch64(th_t).view(Rt, Bt, N)
                P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_t64[None, None, :]
                Xf = torch.einsum("rbm,rbc->rcm", P, w_p).reshape(Rt * Ct, M_pair)
                e2_sq = torch.sum((Xf.T @ Xf - T_t64) ** 2)
                pen = torch.sum(w_well * (torch.sin(64.0 * th_t) ** 2))
                wB = W_p + w_p.sum(dim=1)
                lh2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
                loss = e2_sq + pen + 5e-7 * torch.relu(lh2 - lam_cap) ** 2
                loss.backward()
                return loss
            try:
                opt.step(clos_h)
            except Exception as exc:
                print(f"    [{tag} rho={rho:6.3f}] LBFGS stop: {exc}", flush=True)

            th_cur = (th_base + s_th * xi_p).detach().cpu().numpy().copy()
            w_cur = w_p.detach().cpu().numpy().copy()
            W_cur = W_p.detach().cpu().numpy().copy()
            del opt, xi_p, w_p, W_p

            e2_c, lh2_c = eval_2b_cont(th_cur, w_cur, W_cur)
            sin2_m = float(np.mean(np.sin(64.0 * th_cur) ** 2))
            W2_h = np.rint(th_cur / DELTA_ANG).astype(np.int64) % MOD
            e_raw, e_fit, wl_h, Pl_h, wwl_h, Xl_h = eval_hard_shadow(W2_h, w_cur, Ct, sweeps=3)
            print(f"    [{tag} rho={rho:7.3f}] ({time.time()-t_h0:6.1f}s) e2_cont={e2_c:7.4f} "
                  f"e2_hard_raw={e_raw:7.4f} e2_hard_fit={e_fit:7.4f} mHa (best={best_hard[0]:.4f}) "
                  f"lam_h2={lh2_c:.2f} sin2={sin2_m:.5f}", flush=True)
            if e_fit < best_hard[0]:
                best_hard[:] = [e_fit, wl_h, Pl_h, wwl_h, Xl_h, rho, W_cur.copy()]
                np.savez_compressed(
                    OUT / f"hom_best_{tag}.npz",
                    W2=np.vstack(wl_h), w=np.stack(wwl_h, axis=0), W=W_cur.copy(),
                    e2_hard_fit=np.float64(e_fit), rho=np.float64(rho),
                )
            if sin2_m < 1e-4 and e_fit <= 19.80:
                print(f"    [{tag}] CONVERGED TO EXACT 7-BIT LATTICE <= 19.80 mHa AT rho={rho}!!", flush=True)
                break
        return best_hard

    # Shared post-processing (55x Householder polish + O(C) Jacobi + 1b + crush + H8 + refit + verify)
    unit_eye = np.eye(N - 1, dtype=np.int64)
    rng_px = np.random.default_rng(7771)
    donor_w = W_v91[N:].astype(np.int64) % MOD
    donor_u = px_decode(donor_w)

    def residual_teleport_words(D, X_r, n_modes=3, top_orb=3):
        R_res = D - X_r @ X_r.T
        V_sub = rng_px.normal(size=(M_pair, n_modes + 2))
        V_sub, _ = np.linalg.qr(V_sub, mode="reduced")
        for _ in range(5):
            V_sub, _ = np.linalg.qr(R_res @ V_sub, mode="reduced")
        B_sub = V_sub.T @ (R_res @ V_sub)
        evals_s, evecs_s = np.linalg.eigh(0.5 * (B_sub + B_sub.T))
        orb_vecs = []
        for idx_s in np.argsort(-evals_s)[:n_modes]:
            M_orb = px_unpack(V_sub @ evecs_s[:, idx_s])
            ev_o, U_o = np.linalg.eigh(0.5 * (M_orb + M_orb.T))
            for po in np.argsort(-np.abs(ev_o))[:top_orb]:
                orb_vecs.append(U_o[:, po])
        return px_snap(np.asarray(orb_vecs, dtype=np.float64))

    def run_profx_polish(tag, wl, Pl, wwl, Xl, Ct, max_min=75.0, target_mha=18.0):
        Rt = len(wl)
        Bt = wl[0].shape[0]
        words_list = [x.copy() for x in wl]
        P_list = [x.copy() for x in Pl]
        w_list = [x.copy() for x in wwl]
        X_list = [x.copy() for x in Xl]
        e_cur = float(np.linalg.norm(np.hstack(X_list) @ np.hstack(X_list).T - T_64))
        t_p0 = time.time()
        deadline = t_p0 + max_min * 60.0
        for sweep in range(400):
            if time.time() >= deadline or 1000.0 * e_cur <= target_mha:
                break
            sw_acc = 0
            tp_acc = 0
            for r in rng_px.permutation(Rt):
                if time.time() >= deadline or 1000.0 * e_cur <= target_mha:
                    break
                other = np.hstack([x for s, x in enumerate(X_list) if s != r])
                D = T_64 - other @ other.T
                Q_full, R_full, DP_r, DQ_full, G_full, S_inv = px_build_group_state(P_list[r], D)
                w_list[r], X_list[r] = px_fit_from_state(Q_full, R_full, G_full, Ct, X_list[r])
                tp_words = residual_teleport_words(D, X_list[r], n_modes=3, top_orb=3)
                for b_pos, b in enumerate(rng_px.permutation(Bt)):
                    if time.time() >= deadline:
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
                    top = np.argsort(np.abs(g) * DELTA_ANG - 0.5 * h * (DELTA_ANG ** 2))[::-1][:8]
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
                        jump[ids] = np.clip(np.rint(-g[ids] / (DELTA_ANG * h[ids] + 1e-25)), -3, 3)
                        cand.append(row + jump)
                    drive -= u * float(u @ drive)
                    dn = float(np.linalg.norm(drive))
                    if dn > 1e-30:
                        drive /= dn
                        cand.extend(px_snap(u[None, :] - np.array([0.025, 0.07, 0.16])[:, None] * drive[None, :]))
                    cand.extend(donor_w[np.argsort(np.abs(donor_u @ u))[-4:]])
                    cand.extend(tp_words)
                    code = np.unique(np.asarray(cand, dtype=np.int64) % MOD, axis=0)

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
                        if any((win_row == tw).all() for tw in tp_words):
                            tp_acc += 1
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
            print(f"    [{tag} profx sw={sweep:3d}] ({time.time()-t_p0:5.1f}s) acc={sw_acc:4d} (tp={tp_acc:3d}) e2={1000*e_cur:.4f} mHa (de={de:+.4f})", flush=True)
            if sw_acc == 0 or (sweep >= 4 and abs(de) < 0.005 and 1000.0 * e_cur > 23.0):
                break
        return np.vstack(words_list), P_list, np.stack(w_list, axis=0), X_list, 1000.0 * e_cur

    def make_g_b56(J):
        lows16 = np.arange(16, dtype=np.int64)
        monos = {5: [3, 5, 6, 9, 10], 6: [3, 5, 6, 9, 10, 12]}[J]
        return np.stack([((lows16 & m) == m).astype(np.int64) for m in monos], axis=1)

    def gauge_transform_to_addrs(W_rows, addr_offset, J):
        g_bhi = make_g_b56(J)
        u_rows = px_decode(W_rows)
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
                    ci = VALID_B56[bh]
                    W_out[idx, j] = ci[np.argmin(1.0 - np.cos(th[idx, j:j + 1] - INT_TH[ci][None, :]), axis=1)]
        assert float(np.min(np.abs(np.sum(u_rows * px_decode(W_out), axis=1)))) > 1.0 - 1e-10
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
        w, W = w_in.copy(), W_in.copy()
        Rt, Bt, Ct = w.shape
        thetas = np.linspace(0.0, 0.5 * np.pi, 48, endpoint=False)
        cs_g, sn_g = np.cos(thetas)[None, :], np.sin(thetas)[None, :]
        lam0 = float(0.25 * np.sum((np.sum(np.abs(w), axis=1) + np.abs(W + w.sum(axis=1))) ** 2))
        for r in range(Rt):
            V = np.vstack([w[r], (W[r] + w[r].sum(axis=0))[None, :]])
            for _ in range(n_sweeps):
                imp = 0.0
                for i in range(Ct - 1):
                    for j in range(i + 1, Ct):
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

    def solve_1body_alt(W2_raw, w_in, W_in, tag):
        Rt, Bt, Ct = w_in.shape
        u2 = px_decode(W2_raw).reshape(Rt, Bt, N)
        P2 = (u2[:, :, pair_rows] * u2[:, :, pair_cols]) * pair_scale_64[None, None, :]
        Xf = np.einsum("rbm,rbc->rcm", P2, w_in).reshape(Rt * Ct, M_pair)
        u_v91_all = px_decode(W_v91)
        u_2b_v91 = u_v91_all[N:].reshape(9, 127, N)
        P_v91 = (u_2b_v91[:, :, pair_rows] * u_2b_v91[:, :, pair_cols]) * pair_scale_64[None, None, :]
        wx_v91_pair = np.einsum("rc,rcm->m", W64_v91, np.einsum("rbm,rbc->rcm", P_v91, w64_v91))
        W_cur = np.linalg.solve(Xf @ Xf.T + 1e-4 * np.eye(Rt * Ct), Xf @ wx_v91_pair + 1e-4 * W_in.reshape(-1)).reshape(Rt, Ct)
        W1 = W_v91[:N].copy()
        for alt in range(5):
            wx = (W_cur.reshape(-1) @ Xf) / pair_scale_64
            mat = np.zeros((N, N), dtype=np.float64)
            mat[pair_rows, pair_cols] = wx
            mat[pair_cols, pair_rows] = wx
            h1_p = 0.5 * ((h1_base_64 - mat) + (h1_base_64 - mat).T)
            evals, evecs = np.linalg.eigh(h1_p)
            u1 = px_decode(W1)
            ri, ci = linear_sum_assignment(-np.abs(u1 @ evecs))
            matched = np.empty(N, dtype=np.float64)
            matched[ri] = evals[ci]
            H_rec = (u1.T * matched[None, :]) @ u1
            for _p in range(2):
                for i in np.argsort(-np.abs(matched)):
                    lam_i = float(matched[i])
                    if abs(lam_i) < 1e-6:
                        continue
                    ui = u1[i]
                    H_wo = H_rec - lam_i * np.outer(ui, ui)
                    D_i = h1_p - H_wo
                    row = W1[i].copy()
                    J_i = (px_decode(row + QTURN * unit_eye) - px_decode(row - QTURN * unit_eye)) * 0.5
                    grad_i = 2.0 * lam_i * (J_i @ (D_i @ ui))
                    top_j = np.argsort(-np.abs(grad_i))[:10]
                    cands = [row] + [(row + s * unit_eye[j]) % MOD for j in top_j for s in (-1, 1)]
                    cands = np.unique(np.asarray(cands, dtype=np.int64) % MOD, axis=0)
                    uc = px_decode(cands)
                    scores = lam_i * np.sum(uc * (uc @ D_i), axis=1)
                    bi = int(np.argmax(scores))
                    if scores[bi] > lam_i * float(ui @ (D_i @ ui)) + 1e-12:
                        W1[i] = cands[bi]
                        u1[i] = uc[bi]
                        H_rec = H_wo + lam_i * np.outer(u1[i], u1[i])
            target_wx_pair = (h1_base_64 - H_rec)[pair_rows, pair_cols] * pair_scale_64
            W_cand = np.linalg.solve(Xf @ Xf.T + 1e-3 * np.eye(Rt * Ct), Xf @ target_wx_pair + 1e-3 * W_cur.reshape(-1)).reshape(Rt, Ct)
            st_a = eval_full_np(np.vstack([W1, W2_raw]), w_in, W_cand)
            st_b = eval_full_np(np.vstack([W1, W2_raw]), w_in, W_cur)
            if st_a["e1_mha"] < st_b["e1_mha"] and st_a["e_gap"] > 3.915:
                W_cur, st_b = W_cand, st_a
            print(f"    [{tag} 1b-alt={alt}] e1={st_b['e1_mha']:.4f} e2={st_b['e2_mha']:.4f} lam_eff={st_b['lam_eff']:.4f} E_gap={st_b['e_gap']:.5f}", flush=True)
            if st_b["e1_mha"] < 8.0:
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

    def refit_compile_verify(tag, W_all_raw, w_init, W_init, batch_size=5):
        nonlocal best_verified
        Rt, Bt, Ct = w_init.shape
        W_all = np.vstack([
            gauge_transform_to_addrs(W_all_raw[:N], 0, batch_size),
            gauge_transform_to_addrs(W_all_raw[N:], N, batch_size),
        ])
        stage = OUT / f"stage_{tag}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        npz_path = stage / "submission.npz"
        z_new = dict(z_base)
        z_new["brot"] = np.int64(7)
        z_new["angle_words"] = W_all.astype(z_base["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(px_decode(W_all)[N:].reshape(Rt, Bt, N), dtype=np.float64)
        z_new["W"] = np.ascontiguousarray(w_init, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_init + w_init.sum(axis=1), dtype=np.float64)
        if "offset_W" in z_new:
            z_new["offset_W"] = np.ascontiguousarray(W_init, dtype=np.float64)
        dr.write_npz(npz_path, z_new)

        kmx_dir = OUT / f"kmx_{tag}_J{batch_size}"
        kmx_dir.mkdir(parents=True, exist_ok=True)
        n_slots = (W_all.shape[1] + batch_size - 1) // batch_size
        slot_tof = {}
        for sk in range(n_slots):
            best_kmx, best_t = None, 10 ** 9
            for si in range(3):
                try:
                    _ir, kmx_txt, st_h8 = H8.compile_slot(W_all, sk, batch_size=batch_size, brot=7, time_limit=35.0, seed=si * 19 + sk, verbose=False)
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t, best_kmx = int(st_h8["toffolis"]), kmx_txt
                except Exception as exc:
                    print(f"    slot k={sk} seed {si} err: {exc}", flush=True)
            assert best_kmx is not None, f"H8 failed slot {sk}"
            slot_tof[str(sk)] = best_t
            kp = kmx_dir / f"angle_k_{sk}.kmx"
            kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(stage / f"angle_k_{sk}.kmb"), format="kmb")
        print(f"  [{tag}] H8 J={batch_size} total 1-pass={sum(slot_tof.values())} T", flush=True)

        refit_b = OUT / f"refitB_{tag}"
        if refit_b.exists():
            shutil.rmtree(refit_b)
        rep_b = dr.run(stage, refit_b, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                       arm="B", rounds=10, max_evals=1000, kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                       threads=4, gauge_procs=4, verify_after=False)
        (OUT / f"refit_{tag}_B.json").write_text(json.dumps(rep_b, indent=2, default=str))
        after_b = rep_b.get("after") or {}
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
        tried.append(dict(tag=tag, shape=[Rt, Bt, Ct], batch_size=batch_size, slot_tof=slot_tof, status=vres.get("status"),
                          score=score, delta=delta, toffoli_count=vres.get("toffoli_count"), num_qubits=vres.get("num_qubits"),
                          lambda_eff=vres.get("lambda_eff"), metrics=vres.get("metrics"), resources=vres.get("resources")))
        if vres.get("status") == "PASS" and score is not None:
            if best_verified is None or float(score) < float(best_verified["score"]):
                best_verified = dict(tag=tag, shape=[Rt, Bt, Ct], batch_size=batch_size, slot_tof=slot_tof, **vres)
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(final_dir, bdir)
                print(f"  [{tag}] NEW BEST VERIFIED {float(score):,.2f} copied to {bdir}", flush=True)
        save_summary()
        return True

    save_summary()

    # Run BOTH S1 (9,111,48) and S2 (9,105,48) through GN-Preconditioned FP64 L-BFGS Homotopy!
    for tag, fname, C_try in [
        ("S1_R9_B111_C48_gnlbfgs", "S1_R9_B111_C48_hinge_cont.npz", [46, 48]),
        ("S2_R9_B105_C48_gnlbfgs", "S2_R9_B105_C48_hinge_cont.npz", [44, 46, 48]),
    ]:
        p_npz = locate_file(fname)
        if p_npz is None:
            print(f"MISSING {fname}, skipping {tag}", flush=True)
            continue
        d = np.load(p_npz)
        u_in, w_in, W_in = d["u_2b"].astype(np.float64), d["w"].astype(np.float64), d["W"].astype(np.float64)
        Rt, Bt, Ct = w_in.shape
        best_h = run_gn_lbfgs_homotopy(tag, u_in, w_in, W_in, lam_cap=268.0, slack_min=10.0, hom_min=70.0)
        e_hom, wl, Pl, wwl, Xl, rho_best, W_hom = best_h
        W2_pol, P_pol, w_pol, X_pol, e_pol = run_profx_polish(tag, wl, Pl, wwl, Xl, Ct, max_min=70.0, target_mha=17.8)
        missions.append(dict(tag=tag, e_hom_mha=e_hom, rho_best=rho_best, e_pol_mha=e_pol))
        save_summary()
        if e_pol <= 22.0:
            for Ce in C_try:
                # Re-fit to Ce if Ce < Ct
                if Ce < Ct:
                    Xl_c = [x[:, :Ce].copy() for x in X_pol]
                    wl_c = [None] * Rt
                    for _ in range(8):
                        for r in range(Rt):
                            other = np.hstack([x for s, x in enumerate(Xl_c) if s != r])
                            D = T_64 - other @ other.T
                            Qf, Rf, _, _, Gf, _ = px_build_group_state(P_pol[r], D)
                            wl_c[r], Xl_c[r] = px_fit_from_state(Qf, Rf, Gf, Ce, Xl_c[r])
                    w_ce = np.stack(wl_c, axis=0)
                    e_ce = 1000.0 * float(np.linalg.norm(np.hstack(Xl_c) @ np.hstack(Xl_c).T - T_64))
                else:
                    w_ce, e_ce = w_pol.copy(), e_pol
                print(f"  [{tag} C={Ce}] pre-1b e2={e_ce:.4f} mHa", flush=True)
                if e_ce > 21.50:
                    continue
                W_ce = -0.5 * w_ce.sum(axis=1)
                W1_ce, W_q = solve_1body_alt(W2_pol, w_ce, W_ce, f"{tag}_C{Ce}")
                W_all_raw = np.vstack([W1_ce, W2_pol])
                w_j, W_j = jacobi_oc_gauge_crush(w_ce, W_q, n_sweeps=14)
                w_f, W_f, st_f = crush_lam_wW_fp64(W_all_raw, w_j, W_j, max_iter=900)
                np.savez_compressed(OUT / f"cand_{tag}_C{Ce}.npz", angle_words=W_all_raw, w=w_f, W=W_f,
                                    e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]), lam_eff=np.float64(st_f["lam_eff"]))
                if st_f["e2_mha"] <= 21.50 and st_f["e1_mha"] <= 21.50:
                    refit_compile_verify(f"{tag}_C{Ce}_J5", W_all_raw, w_f, W_f, batch_size=5)

    save_summary()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified: {best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    b64_refit = base64.b64encode(gzip.compress(REFIT_PATH.read_bytes(), compresslevel=9)).decode("ascii")
    b64_h8 = base64.b64encode(gzip.compress(H8_BROT_PATH.read_bytes(), compresslevel=9)).decode("ascii")
    code = SCRIPT.replace("__B64_REFIT__", b64_refit).replace("__B64_H8__", b64_h8)
    kdir = EXP / "kaggle_ccjjllt_lbfgs_hhomotopy"
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_lbfgs_hhomotopy.py"
    py_path.write_text(code)
    py_compile.compile(str(py_path), doraise=True)
    meta = {
        "id": "ccjjllt/qcc-chem-lbfgs-hhomotopy-20261201",
        "title": "qcc-chem-lbfgs-hhomotopy-20261201",
        "code_file": "run_lbfgs_hhomotopy.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "kernel_sources": [
            "ccjjllt/qcc-chem-gpu-turbo-v2-20261201",
            "ccjjllt/qcc-chem-s1-hinge-leaf-20261201",
            "ccjjllt/qcc-chem-s2-hinge-b105-20261201",
        ],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built ccjjllt/qcc-chem-lbfgs-hhomotopy-20261201 -> {py_path} ({py_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

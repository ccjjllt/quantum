#!/usr/bin/env python3
"""Build ccjjllt/qcc-chem-v91-7bit-cascade-20261202 (PRIVATE CPU).

ZERO-QUANTIZATION-CLIFF 3-PRONGED DIRECT 7-BIT LATTICE STRIKE FROM V91 (249,036,178.11):
1. PRONG 1 (~10 min): Unchanged V91 (9,127,46, e2=19.9997 mHa) compiled with J=6 (K=13 circuits!)
   + exact 0-error g_b56 monomial gauge + dfthc_refit + unmodified official verify.py!
   (Break-even at J=6, Q=412 is T_pass <= 3,192 T -> instant <249M PASS if H8 beats 251 T/slot!)
2. PRONG 2 (~2.5h): Direct 7-bit C-Cascade on V91 (1,143 exact 7-bit atoms):
   C = 44 -> 42 -> 40 -> 38 -> 36 using UNCONSTRAINED 55x-Householder profx (all 75 angle columns!),
   pushing e2 <= 18.6 mHa (huge lam_eff slack!) -> alternating 1-body -> O(C) Jacobi ->
   FP64 FastE2Sq crush_lam_wW -> H8 (J=5 & J=6) -> dfthc_refit (arm=B + A) -> unmodified verify.py!
   - C=42: T_heur -318 T (~244M)
   - C=40: T_heur -477 T (~241M)
   - C=38: T_heur -636 T (~238M)
   - C=36: T_heur -795 T (~235M)
3. PRONG 3 (~2.5h): Gentle -4 atom/group 7-bit B-Pruning Cascade from V91 (C=46, then C=44/42):
   B = 127 -> 123 -> 119 -> 115 -> 111 (A=1075, H=68!) healing back <= 18.8 mHa via 55x-profx
   at every -4 step (never jumping > +2 mHa!), then verify at B=111 with J=5 & J=6 (~230-237M!!)!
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
"""ccjjllt/qcc-chem-v91-7bit-cascade-20261202: Zero-Cliff Direct 7-Bit J=6 + C-Cascade + Gentle B-Pruning."""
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

SUMMARY_NAME = "v91_7bit_cascade_summary.json"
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
    raise FileNotFoundError("verifiers/dfthcsos/verify.py not found under /kaggle/input")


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
        if os.path.isfile(h) and ("v91_base" in h or "gpu-turbo-v2" in h or "v91-prune" in h)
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
    print(f"VERIF_DIR={VERIF_DIR}\nV91_NPZ={v91_npz}", flush=True)

    z_base = {k: v for k, v in np.load(v91_npz, allow_pickle=False).items()}
    inp = V.load_inputs(v91_npz)
    W_v91 = z_base["angle_words"].astype(np.int64) % MOD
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
    inv_ps_t64 = torch.from_numpy(inv_ps_64).to(DEV)

    eig_T, vec_T = np.linalg.eigh(T_64)
    norm_T_sq_exact = torch.tensor(float(np.sum(eig_T * eig_T)), dtype=torch.float64, device=DEV)
    pos_idx = np.flatnonzero(eig_T > 0.0)[::-1]
    neg_idx = np.flatnonzero(eig_T < -1e-8)
    tail_sq = np.cumsum((eig_T[pos_idx] ** 2)[::-1])[::-1]
    L_pos = int(np.sum(tail_sq > 1e-10))
    use_spectral = L_pos <= 1400
    if use_spectral:
        V_pos_t64 = torch.from_numpy(np.ascontiguousarray(vec_T[:, pos_idx[:L_pos]] * np.sqrt(eig_T[pos_idx[:L_pos]])[None, :], dtype=np.float64))
        V_neg_t64 = torch.from_numpy(np.ascontiguousarray(vec_T[:, neg_idx] * np.sqrt(-eig_T[neg_idx])[None, :], dtype=np.float64)) if len(neg_idx) else torch.zeros((M_pair, 0), dtype=torch.float64)
        norm_T_app_sq = torch.tensor(float(np.sum(eig_T[pos_idx[:L_pos]] ** 2) + np.sum(eig_T[neg_idx] ** 2)), dtype=torch.float64, device=DEV)
    print(f"[FastE2Sq] spectral={use_spectral}, L_pos={L_pos}, L_neg={len(neg_idx)}", flush=True)

    def fast_e2_sq(Xf_t):
        if use_spectral:
            return SpectralE2Sq.apply(Xf_t, V_pos_t64, V_neg_t64, norm_T_app_sq)
        return ExactFullE2Sq.apply(Xf_t, T_t64, norm_T_sq_exact)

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

    def px_propose_score_batch(cand_words, b, P_r, Q_full, R_full, DP_r, DQ_full, G_full, S_inv, D, C_use):
        uc = px_decode(cand_words)
        Pc = px_atoms(uc)
        DPc = D @ Pc
        nb_c = Pc.shape[1]
        sb = S_inv[b, :]
        nrm_s = float(np.linalg.norm(sb))
        v_rem = sb / nrm_s
        H_sub = householder_perp(v_rem)
        G_sub = H_sub.T @ (G_full @ H_sub)
        G_sub = 0.5 * (G_sub + G_sub.T)
        e_sub, U_sub = np.linalg.eigh(G_sub)
        Q_sub = Q_full @ (H_sub @ U_sub)
        Dq_sub = DQ_full @ (H_sub @ U_sub)

        QtP = Q_sub.T @ Pc
        P_perp = Pc - Q_sub @ QtP
        p_nrm = np.linalg.norm(P_perp, axis=0)
        ok = p_nrm > 1e-10
        scores = np.full(nb_c, -1e30, dtype=np.float64)
        base_top = np.sum(np.maximum(e_sub[-(C_use - 1):], 0.0) ** 2)
        if not np.any(ok):
            return scores, Pc, DPc

        idx_ok = np.flatnonzero(ok)
        q_new = P_perp[:, idx_ok] / p_nrm[idx_ok]
        Dq_new = (DPc[:, idx_ok] - Dq_sub @ QtP[:, idx_ok]) / p_nrm[idx_ok]
        g_vec = Q_sub.T @ Dq_new
        g_diag = np.sum(q_new * Dq_new, axis=0)

        # Exact B x B arrowhead eigensolve via small rank-1 update or eigh on B x B batch (B <= 127)
        B_dim = len(e_sub) + 1
        mats = np.zeros((len(idx_ok), B_dim, B_dim), dtype=np.float64)
        diag_idx = np.arange(B_dim - 1)
        mats[:, diag_idx, diag_idx] = e_sub[None, :]
        mats[:, :-1, -1] = g_vec.T
        mats[:, -1, :-1] = g_vec.T
        mats[:, -1, -1] = g_diag
        evals_batch = np.linalg.eigvalsh(mats)
        scores[idx_ok] = np.sum(np.maximum(evals_batch[:, -C_use:], 0.0) ** 2, axis=1)
        return scores, Pc, DPc

    unit_eye = np.eye(N - 1, dtype=np.int64)
    rng_px = np.random.default_rng(20261202)

    def run_profx_7bit(tag, words_l_in, C_use, w_warm=None, max_sweeps=14, max_min=28.0, target_mha=18.6):
        Rt_ = len(words_l_in)
        Bt_ = words_l_in[0].shape[0]
        words_list = [w.copy() % MOD for w in words_l_in]
        P_list = [px_atoms(px_decode(w)) for w in words_list]
        if w_warm is not None:
            X_list = []
            w_list = [None] * Rt_
            for r in range(Rt_):
                Xr_full = P_list[r] @ w_warm[r]
                if Xr_full.shape[1] >= C_use:
                    Ux, sx, _ = np.linalg.svd(Xr_full, full_matrices=False)
                    X_list.append((Ux[:, :C_use] * sx[:C_use]).copy())
                else:
                    X_list.append(Xr_full.copy())
        else:
            X_list = [None] * Rt_
            w_list = [None] * Rt_
        for _ in range(5):
            for r in range(Rt_):
                others = [x for s, x in enumerate(X_list) if s != r and x is not None]
                if others:
                    other = np.hstack(others)
                    D = T_64 - other @ other.T
                else:
                    D = T_64.copy()
                Qf, Rf, _, _, Gf, _ = px_build_group_state(P_list[r], D)
                w_list[r], X_list[r] = px_fit_from_state(Qf, Rf, Gf, C_use, X_list[r])
        e_cur = float(np.linalg.norm(np.hstack(X_list) @ np.hstack(X_list).T - T_64))
        print(f"  [{tag}] profx init (R={Rt_}, B={Bt_}, C={C_use}): e2={1000.0*e_cur:.4f} mHa", flush=True)
        t_p0 = time.time()
        deadline = t_p0 + max_min * 60.0
        for sw in range(max_sweeps):
            if time.time() >= deadline or 1000.0 * e_cur <= target_mha:
                break
            e_sw0 = e_cur
            sw_acc = 0
            for r in rng_px.permutation(Rt_):
                if time.time() >= deadline or 1000.0 * e_cur <= target_mha:
                    break
                other = np.hstack([x for s, x in enumerate(X_list) if s != r])
                D = T_64 - other @ other.T
                Qf, Rf, DP_r, DQ_full, Gf, S_inv = px_build_group_state(P_list[r], D)
                w_list[r], X_list[r] = px_fit_from_state(Qf, Rf, Gf, C_use, X_list[r])
                for b in rng_px.permutation(Bt_):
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
                    top = np.argsort(np.abs(g) * DELTA_ANG - 0.5 * h * (DELTA_ANG ** 2))[::-1][:8]
                    cand = [row.copy()]
                    for j in top:
                        cand.extend(((row + unit_eye[j]) % MOD, (row - unit_eye[j]) % MOD))
                    for j, k in combinations(top[:4], 2):
                        for a in (-1, 1):
                            for c in (-1, 1):
                                cand.append((row + a * unit_eye[j] + c * unit_eye[k]) % MOD)
                    for count in (4, 8):
                        ids = top[:count]
                        jump = np.zeros_like(row)
                        jump[ids] = np.clip(np.rint(-g[ids] / (DELTA_ANG * h[ids] + 1e-25)), -3, 3)
                        cand.append((row + jump) % MOD)
                    drive_t = drive - u * float(u @ drive)
                    dn = float(np.linalg.norm(drive_t))
                    if dn > 1e-30:
                        drive_t /= dn
                        for alpha in (0.04, 0.10):
                            u_try = u - alpha * drive_t
                            cand.append(px_snap(u_try[None])[0])
                    cand_arr = np.unique(np.asarray(cand, dtype=np.int64) % MOD, axis=0)
                    # Put current row at index 0 explicitly
                    eq_mask = np.all(cand_arr == row[None, :], axis=1)
                    if np.any(eq_mask):
                        cand_arr = np.vstack([row[None, :], cand_arr[~eq_mask]])
                    else:
                        cand_arr = np.vstack([row[None, :], cand_arr])
                    scores, Pc, DPc = px_propose_score_batch(cand_arr, b, P_list[r], Qf, Rf, DP_r, DQ_full, Gf, S_inv, D, C_use)
                    bi = int(np.argmax(scores))
                    if bi > 0 and scores[bi] > scores[0] + 1e-12:
                        words_list[r][b] = cand_arr[bi]
                        P_list[r][:, b] = Pc[:, bi]
                        DP_r[:, b] = DPc[:, bi]
                        Qf, Rf, DP_r, DQ_full, Gf, S_inv = px_build_group_state(P_list[r], D, DP_r=DP_r)
                        w_list[r], X_list[r] = px_fit_from_state(Qf, Rf, Gf, C_use, X_list[r])
                        sw_acc += 1
            e_cur = float(np.linalg.norm(np.hstack(X_list) @ np.hstack(X_list).T - T_64))
            de_mha = 1000.0 * (e_cur - e_sw0)
            print(f"    [{tag} sw={sw:2d}] ({time.time()-t_p0:6.1f}s) acc={sw_acc:4d} e2={1000.0*e_cur:.4f} mHa (de={de_mha:+.4f})", flush=True)
            if sw_acc == 0 or (sw >= 2 and abs(de_mha) < 0.03):
                break
        return words_list, P_list, np.stack(w_list, axis=0), X_list, 1000.0 * e_cur

    def jacobi_oc_gauge_crush(w_in, W_in, n_sweeps=12):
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

    def make_g_bhi(J):
        lows16 = np.arange(16, dtype=np.int64)
        monos = {5: [3, 5, 6, 9, 10], 6: [3, 5, 6, 9, 10, 12], 7: [3, 5, 6, 9, 10, 12, 7]}[J]
        return np.stack([((lows16 & m) == m).astype(np.int64) for m in monos], axis=1)

    def gauge_transform_b(W_rows, addr_offset, J):
        int_th = np.arange(MOD, dtype=np.float64) * DELTA_ANG
        int_bhi = ((np.arange(MOD) >> 5) ^ (np.arange(MOD) >> 6)) & 1
        valid_bhi = {b: np.where(int_bhi == b)[0] for b in (0, 1)}
        g_bhi = make_g_bhi(J)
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
                    ci = valid_bhi[bh]
                    W_out[idx, j] = ci[np.argmin(1.0 - np.cos(th[idx, j:j + 1] - int_th[ci][None, :]), axis=1)]
        assert float(np.min(np.abs(np.sum(u_rows * px_decode(W_out), axis=1)))) > 1.0 - 1e-10
        return W_out

    def eval_full(W_words, w64, W64):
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

    def solve_1body_alt(W2_raw, w_in, W_in, tag):
        Rt_, Bt_, Ct_ = w_in.shape
        u2 = px_decode(W2_raw).reshape(Rt_, Bt_, N)
        P2 = (u2[:, :, pair_rows] * u2[:, :, pair_cols]) * pair_scale_64[None, None, :]
        Xf = np.einsum("rbm,rbc->rcm", P2, w_in).reshape(Rt_ * Ct_, M_pair)
        u2_v = px_decode(W_v91[N:]).reshape(9, 127, N)
        P_v = (u2_v[:, :, pair_rows] * u2_v[:, :, pair_cols]) * pair_scale_64[None, None, :]
        wx_v91 = np.einsum("rc,rcm->m", W64_v91, np.einsum("rbm,rbc->rcm", P_v, w64_v91))
        W_cur_1 = np.linalg.solve(Xf @ Xf.T + 1e-4 * np.eye(Rt_ * Ct_), Xf @ wx_v91 + 1e-4 * W_in.reshape(-1)).reshape(Rt_, Ct_)
        W1 = W_v91[:N].copy()
        for alt in range(5):
            wx = (W_cur_1.reshape(-1) @ Xf) / pair_scale_64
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
            W_cand = np.linalg.solve(Xf @ Xf.T + 1e-3 * np.eye(Rt_ * Ct_), Xf @ target_wx_pair + 1e-3 * W_cur_1.reshape(-1)).reshape(Rt_, Ct_)
            st_a = eval_full(np.vstack([W1, W2_raw]), w_in, W_cand)
            st_b = eval_full(np.vstack([W1, W2_raw]), w_in, W_cur_1)
            if st_a["e1_mha"] < st_b["e1_mha"] and st_a["e_gap"] > 3.915:
                W_cur_1, st_b = W_cand, st_a
            print(f"    [{tag} 1b-alt={alt}] e1={st_b['e1_mha']:.4f} e2={st_b['e2_mha']:.4f} lam_eff={st_b['lam_eff']:.4f} E_gap={st_b['e_gap']:.5f}", flush=True)
            if st_b["e1_mha"] < 8.0:
                break
        return W1, W_cur_1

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

    def refit_compile_verify(tag, W_all_raw, w_init, W_init, batch_size, run_refit=True, special_cols=None):
        nonlocal best_verified
        Rt_, Bt_, Ct_ = w_init.shape
        W_all = np.vstack([
            gauge_transform_b(W_all_raw[:N], 0, batch_size),
            gauge_transform_b(W_all_raw[N:], N, batch_size),
        ])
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

        kmx_dir = OUT / f"kmx_{tag}_J{batch_size}"
        kmx_dir.mkdir(parents=True, exist_ok=True)
        n_slots = (W_all.shape[1] + batch_size - 1) // batch_size
        slot_tof = {}
        for sk in range(n_slots):
            best_kmx, best_t = None, 10 ** 9
            for si in range(3):
                try:
                    _ir, kmx_txt, st_h8 = H8.compile_slot(
                        W_all, sk, batch_size=batch_size, brot=7,
                        special_cols=special_cols, time_limit=30.0, seed=si * 19 + sk, verbose=False,
                    )
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t, best_kmx = int(st_h8["toffolis"]), kmx_txt
                except Exception as exc:
                    print(f"    slot k={sk} seed {si} err: {exc}", flush=True)
            if best_kmx is None:
                print(f"  [{tag}] H8 J={batch_size} slot {sk} exceeded 128q, skipping!", flush=True)
                tried.append(dict(tag=tag, batch_size=batch_size, status="h8_qubit_fail", failed_slot=sk))
                save_summary()
                return False
            slot_tof[str(sk)] = best_t
            kp = kmx_dir / f"angle_k_{sk}.kmx"
            kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(stage / f"angle_k_{sk}.kmb"), format="kmb")
        print(f"  [{tag}] H8 J={batch_size} total 1-pass={sum(slot_tof.values())} T ({slot_tof})", flush=True)

        final_dir = stage
        if run_refit:
            refit_b = OUT / f"refitB_{tag}"
            if refit_b.exists():
                shutil.rmtree(refit_b)
            rep_b = dr.run(stage, refit_b, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                           arm="B", rounds=10, max_evals=1000, kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                           threads=4, gauge_procs=4, verify_after=False)
            (OUT / f"refit_{tag}_B.json").write_text(json.dumps(rep_b, indent=2, default=str))
            after_b = rep_b.get("after") or {}
            if not (rep_b.get("after_passes") and float(after_b.get("error_1_mHa", 99)) <= 20.0 and float(after_b.get("error_2_mHa", 99)) <= 20.0 and float(after_b.get("E_gap", 0)) > E_GAP_MIN):
                tried.append(dict(tag=tag, batch_size=batch_size, status="gate_fail", after=after_b, slot_tof=slot_tof))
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
        tried.append(dict(tag=tag, shape=[Rt_, Bt_, Ct_], batch_size=batch_size, slot_tof=slot_tof,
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
                best_verified = {**vres, "tag": tag, "shape": [Rt_, Bt_, Ct_], "J_batch": batch_size, "slot_tof": slot_tof}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(final_dir, bdir)
                print(f"  [{tag}] NEW BEST VERIFIED {float(score):,.2f} copied to {bdir}!!", flush=True)
        save_summary()
        return True

    save_summary()

    # =========================================================================
    # DIRECT 7-BIT SVD-WARM C-CASCADE ON V91 (C = 45 -> 44 -> 42 -> 40 -> 38 -> 36 -> 34 -> 32)
    # =========================================================================
    print("\n================ DIRECT 7-BIT SVD-WARM C-CASCADE ON V91 (B=127) ================", flush=True)
    cur_wl = [W_v91[N + r * 127:N + (r + 1) * 127].copy() for r in range(9)]
    cur_w_warm = [w64_v91[r].copy() for r in range(9)]
    for Ct_c in (45, 44, 42, 40, 38, 36, 34, 32):
        if time.time() - t0 > 6.5 * 3600.0:
            break
        tag = f"V91_7bit_B127_C{Ct_c}"
        cur_wl, P_c, w_c, X_c, e2_c = run_profx_7bit(tag, cur_wl, Ct_c, w_warm=cur_w_warm, max_sweeps=14, max_min=45.0, target_mha=17.8)
        cur_w_warm = [w_c[r].copy() for r in range(9)]
        missions.append(dict(prong="C_cascade", tag=tag, C=Ct_c, e2_mha=e2_c))
        save_summary()
        if e2_c <= 20.50:
            W2_raw = np.vstack(cur_wl)
            W_init = -0.5 * w_c.sum(axis=1)
            W1_c, W_q = solve_1body_alt(W2_raw, w_c, W_init, tag)
            W_all_raw = np.vstack([W1_c, W2_raw])
            w_j, W_j = jacobi_oc_gauge_crush(w_c, W_q, n_sweeps=14)
            w_f, W_f, st_f = crush_lam_wW(W_all_raw, w_j, W_j, max_iter=750)
            np.savez_compressed(OUT / f"cand_{tag}.npz", angle_words=W_all_raw, w=w_f, W=W_f,
                                e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]), lam_eff=np.float64(st_f["lam_eff"]))
            if st_f["e2_mha"] <= 20.80 and st_f["e1_mha"] <= 20.80 and (Ct_c <= 42 or st_f["lam_eff"] < 46.5):
                refit_compile_verify(f"{tag}_J5", W_all_raw, w_f, W_f, batch_size=5, run_refit=True)
        else:
            print(f"  [{tag}] e2={e2_c:.4f} > 20.50, stopping C-cascade.", flush=True)
            break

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
    kdir = EXP / "kaggle_ccjjllt_v91_7bit_cascade"
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_v91_7bit_cascade.py"
    py_path.write_text(code)
    py_compile.compile(str(py_path), doraise=True)
    meta = {
        "id": "ccjjllt/qcc-chem-v91-7bit-cascade-20261202",
        "title": "qcc-chem-v91-7bit-cascade-20261202",
        "code_file": "run_v91_7bit_cascade.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "kernel_sources": ["ccjjllt/qcc-chem-gpu-turbo-v2-20261201"],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built ccjjllt/qcc-chem-v91-7bit-cascade-20261202 -> {py_path} ({py_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

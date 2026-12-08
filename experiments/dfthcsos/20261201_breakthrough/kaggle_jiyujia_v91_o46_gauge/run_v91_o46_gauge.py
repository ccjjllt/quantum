#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-o46-gauge-20261203:
GLOBAL O(46) Orthogonal Gauge Sparsification (MSP L4-Polar + Riemannian Barzilai-Borwein
+ Global-Angle 2x2 Givens Sweeps over [0, pi/2)) on ALL 9 decoupled 128x46 matrices M_r = [W[r]; H2_I[r]],
FOLLOWED by Split-Variable L-BFGS-B PHR-AL + Fixed-Mask Projected Newton-CG from EVERY best new O(46) valley!

Mathematical invariance (100% exact):
  For ANY Q_r in O(46), replacing (W[r], H2_I[r]) -> (W[r]@Q_r, H2_I[r]@Q_r) preserves:
    * W[r] W[r]^T          => delta(error_2) = 0 identically!
    * W_off[r] @ W[r]^T    => delta(h1_prime) = 0 => delta(error_1) = 0, delta(lam_h1) = 0!
    * ||W_off[r]||_2^2     => delta(E_gap) = 0 identically!
  ONLY lam_h2 = 0.25 * sum_{r,c} ||(M_r Q_r)_{:, c}||_1^2 changes!
  So:
    (1) Any strictly lower g_r(Q_r) is an INSTANT zero-error lam_eff drop!
    (2) Distinct local minima Q_r != I jump instantaneously (with ZERO constraint violation!)
        into brand-new L1 valleys (40,000+ entries changed!) for Split-Variable L-BFGS-B + PNCG!
"""
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

V91_SCORE = 249036178.11
TARGET_BEAT = 249036084.01
TARGET_V44 = 249036082.33
OUT = Path("/kaggle/working")
SUMMARY_PATH = OUT / "v91_o46_gauge_summary.json"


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
    raise FileNotFoundError("verifiers not found")


def find_km_dir(verif_dir: Path) -> Path:
    for d in (
        verif_dir.parent / "kickmix",
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/kickmix"),
    ):
        if d.is_dir():
            return d
    hits = sorted(glob.glob(str(verif_dir.parent) + "/**/kickmix*.so", recursive=True))
    if hits:
        return Path(hits[0]).parent
    raise FileNotFoundError("kickmix not found")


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


def g_val(A: np.ndarray) -> float:
    s = np.sum(np.abs(A), axis=0)
    return float(np.dot(s, s))


def polar_proj(G: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(G, full_matrices=False)
    return U @ Vt


def msp_l4_polar(M: np.ndarray, Q0: np.ndarray, n_iter: int = 80) -> np.ndarray:
    """Matching-Stretching-Projection (Zhai et al. ICML 2020) for global orthogonal sparsification!"""
    Q = Q0.copy()
    for _ in range(n_iter):
        A = M @ Q
        G = M.T @ (A * A * A)
        Q_new = polar_proj(G)
        if float(np.max(np.abs(Q_new - Q))) < 1e-10:
            Q = Q_new
            break
        Q = Q_new
    return Q


def riemannian_l1sq_opt(M: np.ndarray, Q0: np.ndarray, n_steps: int = 200) -> np.ndarray:
    """Riemannian projected gradient + Cayley retraction on O(46) for exact g(Q) = sum_c ||(M Q)_c||_1^2!"""
    Q = Q0.copy()
    C = Q.shape[0]
    eye = np.eye(C, dtype=np.float64)
    A = M @ Q
    cur = g_val(A)
    best_Q = Q.copy()
    best_v = cur
    lr = 0.05
    for it in range(n_steps):
        s = np.sum(np.abs(A), axis=0)
        # Smoothly decrease eps from 1e-4 to 1e-9 for clean descent across kinks
        eps = 1e-4 * (1e-5 ** (it / max(n_steps - 1, 1)))
        sgn = A / np.sqrt(A * A + eps * eps)
        G = M.T @ (2.0 * s[None, :] * sgn)
        # Skew-symmetric Riemannian gradient on O(C): W = G Q^T - Q G^T
        W = G @ Q.T - Q @ G.T
        wn = float(np.linalg.norm(W))
        if wn < 1e-12:
            break
        W /= wn
        accepted = False
        step = lr
        for _ in range(10):
            # Cayley transform Q_new = (I - (step/2) W)^{-1} (I + (step/2) W) Q
            hs = 0.5 * step
            Q_try = np.linalg.solve(eye + hs * W, (eye - hs * W) @ Q)
            A_try = M @ Q_try
            v_try = g_val(A_try)
            if v_try < cur - 1e-13:
                Q, A, cur = Q_try, A_try, v_try
                if cur < best_v:
                    best_v = cur
                    best_Q = Q.copy()
                lr = min(step * 1.4, 0.5)
                accepted = True
                break
            step *= 0.4
        if not accepted:
            lr *= 0.25
            if lr < 1e-9:
                break
    return best_Q


def givens_global_sweep(M: np.ndarray, Q0: np.ndarray, max_sweeps: int = 12, n_grid: int = 32) -> np.ndarray:
    """Global-angle 2x2 Givens sweep over [0, pi/2) + golden-section exact kink polish!"""
    Q = Q0.copy()
    A = M @ Q
    C = Q.shape[1]
    thetas = np.linspace(0.0, 0.5 * np.pi, n_grid, endpoint=False)
    cs_g = np.cos(thetas)
    sn_g = np.sin(thetas)
    dth = 0.5 * np.pi / n_grid
    phi = 0.5 * (np.sqrt(5.0) - 1.0)

    for sw in range(max_sweeps):
        improved_tot = 0.0
        for i in range(C - 1):
            u = A[:, i]
            for j in range(i + 1, C):
                v = A[:, j]
                base = float(np.sum(np.abs(u)) ** 2 + np.sum(np.abs(v)) ** 2)
                # Vectorized 32-angle global scan over [0, pi/2)!
                # shape: (128, n_grid)
                U_rot = u[:, None] * cs_g[None, :] + v[:, None] * sn_g[None, :]
                V_rot = -u[:, None] * sn_g[None, :] + v[:, None] * cs_g[None, :]
                vals = np.sum(np.abs(U_rot), axis=0) ** 2 + np.sum(np.abs(V_rot), axis=0) ** 2
                k_best = int(np.argmin(vals))
                a_lo = thetas[k_best] - dth
                b_hi = thetas[k_best] + dth

                def eval_th(th):
                    c, s = np.cos(th), np.sin(th)
                    s1 = float(np.sum(np.abs(u * c + v * s)))
                    s2 = float(np.sum(np.abs(-u * s + v * c)))
                    return s1 * s1 + s2 * s2

                # 18-step golden section -> precision ~1e-5 rad
                c1 = b_hi - phi * (b_hi - a_lo)
                c2 = a_lo + phi * (b_hi - a_lo)
                f1, f2 = eval_th(c1), eval_th(c2)
                for _ in range(18):
                    if f1 < f2:
                        b_hi = c2; c2 = c1; f2 = f1
                        c1 = b_hi - phi * (b_hi - a_lo); f1 = eval_th(c1)
                    else:
                        a_lo = c1; c1 = c2; f1 = f2
                        c2 = a_lo + phi * (b_hi - a_lo); f2 = eval_th(c2)
                th_best = 0.5 * (a_lo + b_hi)
                f_best = eval_th(th_best)
                if f_best < base - 1e-12:
                    c, s = np.cos(th_best), np.sin(th_best)
                    u_new = u * c + v * s
                    v_new = -u * s + v * c
                    A[:, i] = u_new
                    A[:, j] = v_new
                    qi, qj = Q[:, i].copy(), Q[:, j].copy()
                    Q[:, i] = qi * c + qj * s
                    Q[:, j] = -qi * s + qj * c
                    u = u_new
                    improved_tot += base - f_best
        if improved_tot < 1e-11:
            break
    # Re-orthogonalize cleanly
    Q = polar_proj(Q)
    return Q


class ExactDFTHCEngine:
    def __init__(self, inputs, orig_arrays):
        self.inputs = inputs
        self.orig_arrays = orig_arrays
        words = orig_arrays["angle_words"]
        edges = orig_arrays["tree_edges"]
        brot = 7
        from dfthcsos.scoreinfra.dfthc_math import (
            evaluate_dfthc_vectors,
            reconstruct_u_vectors,
            split_u_vectors,
        )
        self._eval_official_vec = evaluate_dfthc_vectors

        theta_over_pi = words.astype(np.float64) / float(1 << (brot - 1))
        u_all = reconstruct_u_vectors(theta_over_pi, edges)
        u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
        self.u_all = u_all
        one_body, u_b_rho = split_u_vectors(u_all, inputs.w)
        u_b_rho = u_b_rho / np.linalg.norm(u_b_rho, ord=2, axis=2, keepdims=True)
        self.one_body = one_body
        self.u_b_rho = u_b_rho

        self.R, self.B, self.C = inputs.w.shape
        self.N = inputs.num_orbitals
        self.M = self.N * (self.N + 1) // 2
        self.n_w = self.R * self.B * self.C
        self.n_b = self.R * self.C
        self.dim = self.n_w + self.n_b

        self.oei = np.asarray(inputs.ref["oei"], dtype=np.float64)
        self.tei = np.asarray(inputs.ref["tei"], dtype=np.float64)
        self.S = np.asarray(inputs.S, dtype=np.float64)
        self.beta_1 = float(inputs.beta_1)
        self.ecore = float(inputs.ref["ecore"])
        self.electrons = int(inputs.ref["electrons"])
        self.energy_upper = float(inputs.energy_upper)
        self.h1_thc = self.oei - 0.5 * np.einsum("prrq->pq", self.tei)
        self.h1_base = self.h1_thc - 0.5 * self.electrons * self.S + self.beta_1 * np.eye(self.N)

        tril_i, tril_j = np.tril_indices(self.N)
        pack_scale = np.where(tril_i == tril_j, 1.0, np.sqrt(2.0))
        T_eff = self.tei.copy()
        diag = np.arange(self.N)
        T_eff[:, :, diag, diag] += 0.5 * self.S[:, :, None]
        T_eff[diag, diag, :, :] += 0.5 * self.S[None, :, :]
        T_pack = T_eff[tril_i, tril_j][:, tril_i, tril_j] * (pack_scale[:, None] * pack_scale[None, :])
        del T_eff

        A_pack = (u_b_rho[:, :, tril_i] * u_b_rho[:, :, tril_j]) * pack_scale[None, None, :]
        A_2d = A_pack.reshape(self.R * self.B, self.M)
        Q, R_qr = np.linalg.qr(A_2d.T, mode="reduced")
        self.K = Q.shape[1]
        self.C_A = np.ascontiguousarray(R_qr.T.reshape(self.R, self.B, self.K))
        QT = Q.T @ T_pack
        T_sub = QT @ Q
        self.T_sub = np.ascontiguousarray(0.5 * (T_sub + T_sub.T))
        T_rem = T_pack - Q @ QT
        T_cross = T_rem @ Q
        T_pp = T_rem - T_cross @ Q.T
        self.T_perp_norm2 = float(np.sum(T_pp * T_pp) + 2.0 * np.sum(T_cross * T_cross))
        del T_pack, T_rem, T_cross, T_pp, QT, A_pack, Q, R_qr

        self.A_full = np.ascontiguousarray(
            (u_b_rho[:, :, :, None] * u_b_rho[:, :, None, :]).reshape(self.R * self.B, self.N * self.N)
        )
        self.Q_outer = np.ascontiguousarray(one_body[:, :, None] * one_body[:, None, :])
        self.Q_matched = None
        self.refresh_matching(inputs.w, orig_arrays["H2_I"].astype(np.float64))

    def pack(self, w, wB):
        return np.concatenate([w.ravel(), wB.ravel()])

    def unpack(self, x):
        return x[: self.n_w].reshape(self.R, self.B, self.C), x[self.n_w :].reshape(self.R, self.C)

    def refresh_matching(self, w, wB):
        W_off = wB - np.sum(w, axis=1)
        c_rb = np.einsum("rc,rbc->rb", W_off, w).ravel()
        h1p = self.h1_base - (c_rb @ self.A_full).reshape(self.N, self.N)
        h1p = 0.5 * (h1p + h1p.T)
        _, evecs = np.linalg.eigh(h1p)
        qi, ii = linear_sum_assignment(-np.abs(self.one_body @ evecs))
        p = np.empty(self.N, dtype=np.int64)
        p[ii] = qi
        self.Q_matched = np.ascontiguousarray(self.Q_outer[p])

    def eval_official(self, x):
        w, wB = self.unpack(x)
        W_off = wB - np.sum(w, axis=1)
        return self._eval_official_vec(
            self.u_all, w, W_off, self.S, self.beta_1, self.inputs.ref, energy_upper=self.energy_upper
        )

    def eval_all(self, x, need_grad=True, abs_override=None):
        w, wB = self.unpack(x)
        R, B, C, K, N = self.R, self.B, self.C, self.K, self.N
        W_off = wB - np.sum(w, axis=1)

        Y = np.empty((R, C, K), dtype=np.float64)
        for r in range(R):
            Y[r] = w[r].T @ self.C_A[r]
        Y2 = Y.reshape(R * C, K)
        D_sub = Y2.T @ Y2 - self.T_sub
        e2_sq = float(np.sum(D_sub * D_sub)) + self.T_perp_norm2
        e2 = float(np.sqrt(max(e2_sq, 1e-30)))

        c_rb = np.einsum("rc,rbc->rb", W_off, w)
        h1p = self.h1_base - (c_rb.ravel() @ self.A_full).reshape(N, N)
        h1p = 0.5 * (h1p + h1p.T)
        evals, V = np.linalg.eigh(h1p)
        h1_qrom = np.tensordot(evals, self.Q_matched, axes=([0], [0]))
        diff1 = h1_qrom - h1p
        e1_sq = float(np.sum(diff1 * diff1))
        e1 = float(np.sqrt(max(e1_sq, 1e-30)))

        abs_ev = np.abs(evals)
        lam_h1 = float(np.sum(abs_ev))
        tr_h1 = float(np.sum(evals))
        if abs_override is None:
            s_rc = np.sum(np.abs(w), axis=1) + np.abs(wB)
        else:
            aw, ab = self.unpack(abs_override)
            s_rc = np.sum(aw, axis=1) + ab
        lam_h2 = 0.25 * float(np.sum(s_rc * s_rc))
        Lam = lam_h1 + lam_h2
        e_sos = self.ecore - self.electrons * self.beta_1 - (lam_h1 - tr_h1) - 0.5 * float(np.sum(W_off * W_off))
        E_gap = self.energy_upper - e_sos
        lam_eff = float(np.sqrt(max(E_gap * (2.0 * Lam - E_gap), 1e-30)))

        out = dict(lam_eff=lam_eff, Lambda=Lam, E_gap=E_gap, e1=e1, e2=e2)
        if not need_grad:
            return out

        def backprop_h1(G_h1):
            dc = -(self.A_full @ G_h1.ravel()).reshape(R, B)
            g_Woff = np.einsum("rb,rbc->rc", dc, w)
            gw = W_off[:, None, :] * dc[:, :, None] - g_Woff[:, None, :]
            return gw, g_Woff

        dY2 = (2.0 / e2) * (Y2 @ D_sub)
        dY = dY2.reshape(R, C, K)
        g_e2_w = np.empty((R, B, C), dtype=np.float64)
        for r in range(R):
            g_e2_w[r] = self.C_A[r] @ dY[r].T
        g_e2 = np.concatenate([g_e2_w.ravel(), np.zeros(self.n_b, dtype=np.float64)])

        d_ev_e1 = 2.0 * np.einsum("pq,ipq->i", diff1, self.Q_matched)
        G_h1_e1 = (1.0 / (2.0 * e1)) * (-2.0 * diff1 + (V * d_ev_e1[None, :]) @ V.T)
        g_e1_w, g_e1_b = backprop_h1(G_h1_e1)
        g_e1 = self.pack(g_e1_w, g_e1_b)

        G_lam_h1 = (V * np.sign(evals)[None, :]) @ V.T
        G_eg_h1 = G_lam_h1 - np.eye(N)
        g_eg_w, g_eg_b = backprop_h1(G_eg_h1)
        g_eg_b = g_eg_b + W_off
        g_eg_w = g_eg_w - W_off[:, None, :]
        g_c3 = -self.pack(g_eg_w, g_eg_b)

        d_lam_dLam = E_gap / lam_eff
        d_lam_dEg = (Lam - E_gap) / lam_eff
        G_obj_h1 = d_lam_dLam * G_lam_h1 + d_lam_dEg * G_eg_h1
        g_obj_w, g_obj_b = backprop_h1(G_obj_h1)
        g_obj_b = g_obj_b + d_lam_dEg * W_off
        g_obj_w = g_obj_w - d_lam_dEg * W_off[:, None, :]
        g_smooth = self.pack(g_obj_w, g_obj_b)

        coef_l1 = 0.5 * d_lam_dLam * s_rc
        l1_slope = np.concatenate([
            np.broadcast_to(coef_l1[:, None, :], (R, B, C)).ravel(),
            coef_l1.ravel(),
        ])
        out.update(g_smooth=g_smooth, l1_slope=l1_slope, g_c1=g_e1, g_c2=g_e2, g_c3=g_c3)
        return out


def main():
    t0 = time.time()
    verif_dir = find_verif_dir()
    km_dir = find_km_dir(verif_dir)
    v91_dir = find_v91_dir()
    for p in (str(km_dir), str(verif_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import dfthcsos.verify as V

    inputs = V.load_inputs(v91_dir / "submission.npz")
    with np.load(v91_dir / "submission.npz", allow_pickle=False) as z:
        orig_arrays = {k: z[k].copy() for k in z.files}

    eng = ExactDFTHCEngine(inputs, orig_arrays)
    w0 = inputs.w.copy()
    wB0 = orig_arrays["H2_I"].astype(np.float64).copy()
    x0 = eng.pack(w0, wB0)
    base_off = eng.eval_official(x0)
    ev0 = eng.eval_all(x0, need_grad=True)
    c_scales = np.array([
        float(np.linalg.norm(ev0["g_c1"])),
        float(np.linalg.norm(ev0["g_c2"])),
        float(np.linalg.norm(ev0["g_c3"])),
    ], dtype=np.float64)

    E1_LIM = 0.020 - 4e-11
    E2_LIM = 0.020 - 4e-11
    EG_LIM = 3.914898 + 4e-11

    best_x = x0.copy()
    best_lam = float(base_off["lambda_eff"])
    best_verified = None
    gauge_report = {}
    history = []

    def save_summary():
        SUMMARY_PATH.write_text(json.dumps(dict(
            baseline_lam_eff=float(base_off["lambda_eff"]),
            best_lam_eff=best_lam,
            best_est_score=best_lam * 13108 * 405,
            best_verified=best_verified,
            gauge_report=gauge_report,
            history=history[-60:],
            elapsed_s=round(time.time() - t0, 2),
        ), indent=2, default=str))

    def run_official(tag, x_vec):
        nonlocal best_verified
        w_np, wB_np = eng.unpack(x_vec)
        cand_dir = Path("/tmp") / f"cand_{tag}"
        if cand_dir.exists():
            shutil.rmtree(cand_dir)
        shutil.copytree(v91_dir, cand_dir)
        arr = dict(orig_arrays)
        arr["W"] = np.asarray(w_np, dtype=np.float64)
        arr["H2_I"] = np.asarray(wB_np, dtype=np.float64)
        np.savez(cand_dir / "submission.npz", **arr)
        res = V.verify(str(cand_dir))
        out = {
            kk: (vv.item() if isinstance(vv, (np.floating, np.integer)) else
                 ({k2: (v2.item() if isinstance(v2, (np.floating, np.integer)) else v2) for k2, v2 in vv.items()} if isinstance(vv, dict) else vv))
            for kk, vv in res.items()
        }
        (OUT / f"official_{tag}.json").write_text(json.dumps(out, indent=2, default=str))
        sc = out.get("score")
        print(
            f"  *** OFFICIAL VERIFY [{tag}]: status={out.get('status')} score={sc} "
            f"lam_eff={out.get('lambda_eff')} (vs 084: {float(sc)-TARGET_BEAT:+.2f} | vs v44: {float(sc)-TARGET_V44:+.2f}) ***",
            flush=True,
        )
        if out.get("status") == "PASS" and sc is not None:
            if best_verified is None or float(sc) < float(best_verified["score"]):
                best_verified = {**out, "tag": tag}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(cand_dir, bdir)
        save_summary()
        return out

    def update_best(x_cand, tag):
        nonlocal best_x, best_lam
        ev_c = eng.eval_all(x_cand, need_grad=False)
        if (ev_c["e1"] <= 0.020 - 1e-12 and ev_c["e2"] <= 0.020 - 1e-12
                and ev_c["E_gap"] >= 3.914898 + 1e-12 and ev_c["lam_eff"] < best_lam + 1e-9):
            off = eng.eval_official(x_cand)
            if (off["error_1"] <= 0.020 and off["error_2"] <= 0.020
                    and off["E_gap"] > 3.914898 and off["Lambda"] > 49.0 and off["lambda_eff"] < best_lam - 1e-12):
                best_lam = float(off["lambda_eff"])
                best_x = x_cand.copy()
                est = best_lam * 13108 * 405
                print(
                    f"  >> NEW BEST [{tag}]: lam_eff={best_lam:.12f} est={est:,.2f} "
                    f"(vs V91: {est-V91_SCORE:+.2f} | vs 084: {est-TARGET_BEAT:+.2f} | vs v44: {est-TARGET_V44:+.2f})",
                    flush=True,
                )
                if est < TARGET_BEAT and (best_verified is None or est < float(best_verified["score"]) - 0.1):
                    run_official(tag, best_x)
                elif est < V91_SCORE - 5.0 and (best_verified is None or est < float(best_verified["score"]) - 10.0):
                    run_official(tag, best_x)
                return True
        return False

    def restore(x_in, mask=None, max_it=15, tol=2e-11):
        x = x_in.copy()
        if mask is None:
            mask = (x != 0.0).astype(np.float64)
        for _ in range(max_it):
            ev = eng.eval_all(x, need_grad=True)
            c = np.array([ev["e1"] - E1_LIM, ev["e2"] - E2_LIM, EG_LIM - ev["E_gap"]], dtype=np.float64)
            act = [i for i in range(3) if c[i] > tol]
            if not act:
                return x, ev, True
            J = np.stack([[ev["g_c1"], ev["g_c2"], ev["g_c3"]][i] for i in act], axis=0) * mask[None, :]
            G = J @ J.T + 1e-22 * np.eye(len(act))
            try:
                mult = np.linalg.solve(G, c[act])
            except np.linalg.LinAlgError:
                return x, ev, False
            dx = -(J.T @ mult)
            sn = float(np.linalg.norm(dx))
            if sn > 0.5:
                dx *= 0.5 / sn
            x = x + dx
        ev = eng.eval_all(x, need_grad=False)
        ok = (ev["e1"] <= 0.020 - 1e-12) and (ev["e2"] <= 0.020 - 1e-12) and (ev["E_gap"] >= 3.914898 + 1e-12)
        return x, ev, ok

    # =========================================================================
    # PART 1: GLOBAL O(46) SPARSIFICATION ON ALL 9 MATRICES M_r (128 x 46)
    # =========================================================================
    print(f"=== PART 1: GLOBAL O(46) GAUGE SEARCH (R={eng.R}, B={eng.B}, C={eng.C}) ===", flush=True)
    rng = np.random.default_rng(20261203)
    best_Qs = [np.eye(eng.C, dtype=np.float64) for _ in range(eng.R)]
    alt_Qs = [[] for _ in range(eng.R)]  # distinct deep O(46) valleys per r!

    for r in range(eng.R):
        tr0 = time.time()
        M_r = np.vstack([w0[r], wB0[r][None, :]])  # (128, 46)
        base_g = g_val(M_r)
        best_g = base_g
        best_Q = np.eye(eng.C, dtype=np.float64)
        cands = []

        # 1. Global-angle 2x2 Givens sweep straight from identity (checks non-local angles!)
        Q_id = givens_global_sweep(M_r, np.eye(eng.C), max_sweeps=6, n_grid=32)
        v_id = g_val(M_r @ Q_id)
        if v_id < best_g - 1e-10:
            best_g, best_Q = v_id, Q_id.copy()
        cands.append((v_id, Q_id))

        # 2. 250 random Haar O(46) restarts + 150 perturbed-identity starts -> MSP L4-Polar!
        for si in range(400):
            Z = rng.standard_normal((eng.C, eng.C))
            if si < 250:
                Q0, _ = np.linalg.qr(Z)
            else:
                amp = 0.05 if si < 325 else 0.3
                Q0 = polar_proj(np.eye(eng.C) + amp * Z)
            Q_msp = msp_l4_polar(M_r, Q0, n_iter=60)
            v_msp = g_val(M_r @ Q_msp)
            cands.append((v_msp, Q_msp))

        cands.sort(key=lambda t: t[0])
        # Polish top 12 distinct MSP basins with Riemannian L1sq + Global-Angle Givens!
        polished = []
        for vc, Qc in cands[:40]:
            # Check distinctness from already polished (up to signed column permutation!)
            is_dup = False
            for vp, Qp in polished:
                if abs(vc - vp) < 1e-5:
                    # Check max column correlation
                    corr = np.abs(Qc.T @ Qp)
                    if np.min(np.max(corr, axis=1)) > 0.999:
                        is_dup = True
                        break
            if is_dup:
                continue
            Qr = riemannian_l1sq_opt(M_r, Qc, n_steps=160)
            Qg = givens_global_sweep(M_r, Qr, max_sweeps=8, n_grid=24)
            vg = g_val(M_r @ Qg)
            polished.append((vg, Qg))
            if vg < best_g - 1e-10:
                best_g, best_Q = vg, Qg.copy()
            if len(polished) >= 8:
                break

        polished.sort(key=lambda t: t[0])
        best_Qs[r] = best_Q
        alt_Qs[r] = polished
        # Check how different best_Q is from signed permutation of identity
        corr_id = np.max(np.abs(best_Q), axis=0)
        is_nontriv = float(np.min(corr_id)) < 0.999
        gauge_report[str(r)] = dict(
            base_g=base_g, best_g=best_g, delta_g=best_g - base_g,
            top5_g=[float(v) for v, _ in polished[:5]],
            nontriv=is_nontriv, dt=round(time.time() - tr0, 1),
        )
        print(
            f"  [O(46) r={r} {time.time()-tr0:4.1f}s] base={base_g:.8f} best={best_g:.8f} "
            f"(delta={best_g-base_g:+.8f}, nontriv={is_nontriv}) | top5={[round(v, 5) for v, _ in polished[:5]]}",
            flush=True,
        )

    # Apply best_Qs across all r=0..8 simultaneously (0 constraint violation!)
    w_rot = np.empty_like(w0)
    wB_rot = np.empty_like(wB0)
    for r in range(eng.R):
        w_rot[r] = w0[r] @ best_Qs[r]
        wB_rot[r] = wB0[r] @ best_Qs[r]
    x_rot = eng.pack(w_rot, wB_rot)
    off_rot = eng.eval_official(x_rot)
    print(
        f"\n*** PURE O(46) GAUGE RESULT: lam_eff={off_rot['lambda_eff']:.12f} "
        f"(delta={off_rot['lambda_eff']-base_off['lambda_eff']:+.12f}) "
        f"e1={off_rot['error_1']*1e3:.9f} e2={off_rot['error_2']*1e3:.9f} eg={off_rot['E_gap']:.10f} ***",
        flush=True,
    )
    if update_best(x_rot, "o46_pure_gauge"):
        run_official("o46_pure_gauge", best_x)
    save_summary()

    # =========================================================================
    # PART 2: EXACT-FEASIBLE O(46) VALLEY JUMPS + SPLIT-VARIABLE L-BFGS-B PHR-AL!
    # =========================================================================
    def run_split_phr_al(x_start, rho_sched, maxit, tag, maxcor=50, deadline=None):
        D = eng.dim
        x_init = x_start.copy()
        eng.refresh_matching(*eng.unpack(x_init))
        z = np.concatenate([np.maximum(x_init, 0.0), np.maximum(-x_init, 0.0)])
        bounds = [(0.0, None)] * (2 * D)

        ev_s = eng.eval_all(x_init, need_grad=True)
        nz_s = (x_init != 0.0).astype(np.float64)
        Js = np.stack([ev_s["g_c1"], ev_s["g_c2"], ev_s["g_c3"]], axis=0) * nz_s[None, :]
        gs = (ev_s["g_smooth"] + ev_s["l1_slope"] * np.sign(x_init)) * nz_s
        try:
            mu_s = np.maximum(0.0, -np.linalg.solve(Js @ Js.T + 1e-22 * np.eye(3), Js @ gs))
        except np.linalg.LinAlgError:
            mu_s = np.array([1.975, 357.16, 5.689])
        lam_norm = mu_s * c_scales
        rho_vec = np.full(3, float(rho_sched[0]), dtype=np.float64)

        for si, rho_t in enumerate(rho_sched):
            if deadline and time.time() > deadline:
                break
            rho_vec = np.maximum(rho_vec, float(rho_t))
            def fg(zc):
                zp, zm = zc[:D], zc[D:]
                ev = eng.eval_all(zp - zm, need_grad=True, abs_override=zp + zm)
                c = np.array([ev["e1"] - E1_LIM, ev["e2"] - E2_LIM, EG_LIM - ev["E_gap"]], dtype=np.float64)
                u = c / c_scales
                p = np.maximum(0.0, lam_norm + rho_vec * u)
                val = ev["lam_eff"] + float(np.sum((p * p - lam_norm * lam_norm) / (2.0 * rho_vec)))
                mult = p / c_scales
                gx = ev["g_smooth"] + mult[0] * ev["g_c1"] + mult[1] * ev["g_c2"] + mult[2] * ev["g_c3"]
                gz = np.empty(2 * D, dtype=np.float64)
                gz[:D] = gx + ev["l1_slope"]
                gz[D:] = -gx + ev["l1_slope"]
                return val, gz

            ts = time.time()
            res = minimize(
                fg, z, method="L-BFGS-B", jac=True, bounds=bounds,
                options=dict(maxiter=maxit, maxfun=maxit * 3, maxcor=maxcor, ftol=1e-16, gtol=1e-12),
            )
            z = np.maximum(res.x, 0.0)
            ov = np.minimum(z[:D], z[D:])
            z[:D] -= ov; z[D:] -= ov
            xr = z[:D] - z[D:]
            xr[np.abs(xr) < 1e-14] = 0.0
            z[:D] = np.maximum(xr, 0.0); z[D:] = np.maximum(-xr, 0.0)
            eng.refresh_matching(*eng.unpack(xr))
            evr = eng.eval_all(xr, need_grad=False)
            cr = np.array([evr["e1"] - E1_LIM, evr["e2"] - E2_LIM, EG_LIM - evr["E_gap"]], dtype=np.float64)
            lam_norm = np.maximum(0.0, lam_norm + rho_vec * (cr / c_scales))
            xf, evf, okf = restore(xr, mask=(xr != 0.0).astype(np.float64), max_it=18)
            if okf:
                update_best(xf, f"{tag}_s{si}")
            est_f = evf["lam_eff"] * 13108 * 405 if okf else float("nan")
            print(
                f"  [{tag:14s} s={si:2d} rho={rho_vec[0]:.1e} {time.time()-ts:5.1f}s it={res.nit:4d}] "
                f"raw={evr['lam_eff']:.11f} maxc={np.max(np.abs(cr)):.2e} feas={'OK' if okf else 'NO'} "
                f"est={est_f:,.2f} (vs 084: {est_f-TARGET_BEAT:+.2f}) z0={int(np.sum(xr[:eng.n_w]==0.0))}",
                flush=True,
            )
            for i in range(3):
                if abs(cr[i]) > 1e-6 and si >= 3:
                    rho_vec[i] *= 2.5
        save_summary()

    # Construct 6 exact-feasible O(46)-rotated valley starts (0 constraint violation at t=0!)
    print("\n=== PART 2: SPLIT-LBFGSB FROM EXACT-FEASIBLE O(46) VALLEYS ===", flush=True)
    valley_starts = [("v0_best_o46", best_x.copy())]
    # Exact-feasible small-to-medium O(46) kicks on ALL 9 blocks simultaneously (exp(eps * Skew))!
    for ki, eps_rot in enumerate([1e-3, 5e-3, 2e-2, 8e-2, 0.25]):
        w_k = np.empty_like(w0)
        wB_k = np.empty_like(wB0)
        w_b, wB_b = eng.unpack(best_x)
        for r in range(eng.R):
            Z = rng.standard_normal((eng.C, eng.C))
            S_skew = 0.5 * (Z - Z.T)
            S_skew *= eps_rot / max(float(np.linalg.norm(S_skew)), 1e-12)
            # Cayley orthogonal kick -> exact O(46) with ZERO constraint violation!
            eye = np.eye(eng.C)
            Qk = np.linalg.solve(eye + 0.5 * S_skew, eye - 0.5 * S_skew)
            w_k[r] = w_b[r] @ Qk
            wB_k[r] = wB_b[r] @ Qk
        valley_starts.append((f"o46_kick_{eps_rot:.0e}", eng.pack(w_k, wB_k)))

    # Also add the best distinct non-trivial MSP/Givens O(46) valley across all 9 blocks!
    w_m = np.empty_like(w0)
    wB_m = np.empty_like(wB0)
    for r in range(eng.R):
        # Pick the lowest non-identity valley if available
        Q_pick = alt_Qs[r][0][1]
        for _, Qp in alt_Qs[r]:
            if float(np.min(np.max(np.abs(Qp), axis=0))) < 0.99:
                Q_pick = Qp
                break
        w_m[r] = w0[r] @ Q_pick
        wB_m[r] = wB0[r] @ Q_pick
    valley_starts.append(("o46_msp_valley", eng.pack(w_m, wB_m)))

    for vtag, xv in valley_starts:
        if time.time() - t0 > 9600:
            break
        evv = eng.eval_all(xv, need_grad=False)
        print(
            f"\n--- Valley [{vtag}]: init lam={evv['lam_eff']:.11f} "
            f"e1={evv['e1']*1e3:.9f} e2={evv['e2']*1e3:.9f} eg={evv['E_gap']:.10f} ---",
            flush=True,
        )
        run_split_phr_al(
            xv,
            rho_sched=[80.0, 3e2, 1.5e3, 8e3, 4e4, 2e5, 1e6, 5e6],
            maxit=600,
            tag=vtag,
            maxcor=50,
            deadline=min(t0 + 9600, time.time() + 1400),
        )

    if best_verified is None or abs(best_lam - float(best_verified.get("lambda_eff", 999))) > 1e-12:
        run_official("final_best", best_x)
    save_summary()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! best_lam={best_lam:.12f} best_verified={best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()

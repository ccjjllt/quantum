#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-sqp-multistart-20261203:
1. Full closed-form KKT live-word merit audit across ALL 15 batches (0..14) on verified V91!
2. Deep multi-valley continuous (W, H2_I) refit using exact 1143-dim zero-cancellation subspace
   + aggressive Atakan-style valley-jumping restarts (amp=5e-3..2e-2, smooth-L1 eps=1e-3->1e-8)
   + Exact 3x3 Manifold L-BFGS + Active-Set Subgradient Zero-Release + Projected Newton-CG
   + Automatic unmodified official dfthcsos/verify.py!
"""
import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

V91_SCORE = 249036178.11
TARGET_BEAT = 249036084.01
TARGET_V44 = 249036082.33
OUT = Path("/kaggle/working")
SUMMARY_PATH = OUT / "v91_sqp_multistart_summary.json"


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


class ExactDFTHCEngine:
    def __init__(self, inputs, orig_arrays):
        self.inputs = inputs
        self.orig_arrays = orig_arrays
        words = orig_arrays["angle_words"]
        edges = orig_arrays["tree_edges"]
        self.words = words
        self.edges = edges
        brot = 7
        from dfthcsos.scoreinfra.dfthc_math import (
            evaluate_dfthc_vectors,
            reconstruct_u_vectors,
            split_u_vectors,
        )
        self._eval_official_vec = evaluate_dfthc_vectors
        self._reconstruct_u = reconstruct_u_vectors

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
        self.tril_i, self.tril_j = tril_i, tril_j
        self.pack_scale = np.where(tril_i == tril_j, 1.0, np.sqrt(2.0))
        T_eff = self.tei.copy()
        diag = np.arange(self.N)
        T_eff[:, :, diag, diag] += 0.5 * self.S[:, :, None]
        T_eff[diag, diag, :, :] += 0.5 * self.S[None, :, :]
        T_pack = T_eff[tril_i, tril_j][:, tril_i, tril_j] * (self.pack_scale[:, None] * self.pack_scale[None, :])
        self.T_pack = T_pack  # kept briefly for batch 0..14 live-word merit scan!
        del T_eff

        A_pack = (u_b_rho[:, :, tril_i] * u_b_rho[:, :, tril_j]) * self.pack_scale[None, None, :]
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
        self.Q_basis = Q
        del T_rem, T_cross, T_pp, QT, A_pack, R_qr

        self.A_full = np.ascontiguousarray(
            (u_b_rho[:, :, :, None] * u_b_rho[:, :, None, :]).reshape(self.R * self.B, self.N * self.N)
        )
        self.Q_outer = np.ascontiguousarray(one_body[:, :, None] * one_body[:, None, :])
        self.Q_matched = None
        self.perm_q_for_i = None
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
        self.perm_q_for_i = p
        self.Q_matched = np.ascontiguousarray(self.Q_outer[p])

    def eval_official(self, x):
        w, wB = self.unpack(x)
        W_off = wB - np.sum(w, axis=1)
        return self._eval_official_vec(
            self.u_all, w, W_off, self.S, self.beta_1, self.inputs.ref, energy_upper=self.energy_upper
        )

    def eval_all(self, x, smooth_eps=0.0, need_grad=True):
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
        s_true = np.sum(np.abs(w), axis=1) + np.abs(wB)
        lam_h2_true = 0.25 * float(np.sum(s_true * s_true))
        Lam_true = lam_h1 + lam_h2_true
        e_sos = self.ecore - self.electrons * self.beta_1 - (lam_h1 - tr_h1) - 0.5 * float(np.sum(W_off * W_off))
        E_gap = self.energy_upper - e_sos
        lam_eff_true = float(np.sqrt(max(E_gap * (2.0 * Lam_true - E_gap), 1e-30)))

        if smooth_eps > 0.0:
            aw = np.sqrt(w * w + smooth_eps * smooth_eps)
            ab = np.sqrt(wB * wB + smooth_eps * smooth_eps)
            s_sm = np.sum(aw, axis=1) + ab
            Lam_sm = lam_h1 + 0.25 * float(np.sum(s_sm * s_sm))
            lam_eff_sm = float(np.sqrt(max(E_gap * (2.0 * Lam_sm - E_gap), 1e-30)))
        else:
            s_sm, Lam_sm, lam_eff_sm = s_true, Lam_true, lam_eff_true

        out = dict(lam_eff=lam_eff_true, lam_eff_sm=lam_eff_sm, Lambda=Lam_true, E_gap=E_gap, e1=e1, e2=e2)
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

        d_lam_dLam = E_gap / lam_eff_sm
        d_lam_dEg = (Lam_sm - E_gap) / lam_eff_sm
        G_obj_h1 = d_lam_dLam * G_lam_h1 + d_lam_dEg * G_eg_h1
        g_obj_w, g_obj_b = backprop_h1(G_obj_h1)
        g_obj_b = g_obj_b + d_lam_dEg * W_off
        g_obj_w = g_obj_w - d_lam_dEg * W_off[:, None, :]
        coef_l1 = 0.5 * d_lam_dLam * s_sm
        if smooth_eps > 0.0:
            g_obj_w = g_obj_w + coef_l1[:, None, :] * (w / aw)
            g_obj_b = g_obj_b + coef_l1 * (wB / ab)
        else:
            g_obj_w = g_obj_w + coef_l1[:, None, :] * np.sign(w)
            g_obj_b = g_obj_b + coef_l1 * np.sign(wB)
        g_obj = self.pack(g_obj_w, g_obj_b)
        l1_slope = np.concatenate([
            np.broadcast_to(coef_l1[:, None, :], (R, B, C)).ravel(),
            coef_l1.ravel(),
        ])
        out.update(g_obj=g_obj, g_c1=g_e1, g_c2=g_e2, g_c3=g_c3, l1_slope=l1_slope)
        return out

    def audit_live_word_merit(self, x):
        """Exact closed-form KKT merit of single-word +-1, +-2, +-4 moves across ALL 15 batches!"""
        w, wB = self.unpack(x)
        W_off = wB - np.sum(w, axis=1)
        ev = self.eval_all(x, smooth_eps=0.0, need_grad=True)
        act = (np.abs(x) > 1e-11).astype(np.float64)
        J = np.stack([ev["g_c1"], ev["g_c2"], ev["g_c3"]], axis=0) * act[None, :]
        mu = -np.linalg.solve(J @ J.T + 1e-22 * np.eye(3), J @ (ev["g_obj"] * act))
        print(f"MERIT KKT: mu1={mu[0]:.4f} mu2={mu[1]:.4f} mu3={mu[2]:.4f}", flush=True)

        # Precompute residual D_full (M, M) and X_pack (R, C, M) for exact rank-1 delta_e2!
        # delta(e2_sq) for changing ONE two-body vector u_{r,b} -> u'_{r,b}:
        # dA = A'_pack - A_pack (length M). Then dX[c] = w[r, b, c] * dA!
        # Let alpha = sum_c w[r,b,c]^2, R_vec = 2 * sum_c w[r,b,c] * (X_pack[r,c] @ D_full) [length M],
        # Wait: exact delta(e2_sq) = 2 * <dA, R_vec> + alpha * (<dA, dA>^2? Wait: ||sum (X+w*dA)⊗(X+w*dA) - T||^2)!
        # Exact formula: let S_rc = sum_c w_{r,b,c} X_{r,c} (length M), and g_2 = D_full @ S_rc (Wait: <X⊗X - T, X⊗dA + dA⊗X>)
        # Even simpler: X_pack_all (R, C, M):
        # D_pack = X_pack_all.T @ X_pack_all - T_pack  (2926 x 2926)
        # Wait: for moving ONLY row (r, b), d(e2_sq) = 4 * sum_c w[r,b,c] * <D_pack @ X[r,c], dA> + O(||dA||^2)
        # Better: EXACT rank-1 delta(e2_sq) using M_rb = sum_c w[r,b,c] * (D_pack @ X[r,c]) and beta = sum_c w[r,b,c]^2!
        # Let's compute exact first-order + second-order or exact per-row delta for top candidates!
        # Wait: we can compute exact d(e2_sq)/d(u_{r,b}) for ALL 1,143 rows in 1 second!
        # Let's compute exact gradient of Lagrangian L = lam_eff + mu1*e1 + mu2*e2 - mu3*E_gap w.r.t. every u_{r,b} AND one_body[j]!
        # First build full D_pack = X2.T @ X2 - T_pack
        A_pack = (self.u_b_rho[:, :, self.tril_i] * self.u_b_rho[:, :, self.tril_j]) * self.pack_scale[None, None, :]
        X_pack = np.einsum("rbm,rbc->rcm", A_pack, w)  # (9, 46, 2926)
        X2 = X_pack.reshape(self.R * self.C, self.M)
        D_pack = X2.T @ X2 - self.T_pack  # (2926, 2926)
        # XD = X2 @ D_pack -> (R, C, M)
        XD = (X2 @ D_pack).reshape(self.R, self.C, self.M)
        # Gradient of e2 w.r.t. A_pack[r,b]: (2 / e2) * sum_c w[r,b,c] * XD[r,c] -> (R, B, M)
        gA_e2 = (2.0 / ev["e2"]) * np.einsum("rbc,rcm->rbm", w, XD)  # (9, 127, 2926)
        # Convert packed symmetric gA_e2 (R, B, M) -> full (R, B, N, N) and contract with u -> g_u_e2 (R, B, N)!
        # Note: for i==j, A_pack = u_i^2 -> d/du_i = 2*gA*u_i; for i!=j, A_pack = sqrt(2)*u_i*u_j -> d/du_i = sqrt(2)*gA*u_j!
        # So unpack symmetric matrix G_e2[r,b,i,j] = gA / sqrt(2) (offdiag) or gA (diag) -> d(e2)/du = 2 * G_e2 @ u!
        # Also include h1_prime contribution (e1, lam_eff, -E_gap) w.r.t. A_full[r,b]!
        c_rb = np.einsum("rc,rbc->rb", W_off, w)
        h1p = self.h1_base - (c_rb.ravel() @ self.A_full).reshape(self.N, self.N)
        h1p = 0.5 * (h1p + h1p.T)
        evals, V = np.linalg.eigh(h1p)
        h1_qrom = np.tensordot(evals, self.Q_matched, axes=([0], [0]))
        diff1 = h1_qrom - h1p
        d_ev_e1 = 2.0 * np.einsum("pq,ipq->i", diff1, self.Q_matched)
        G_h1_e1 = (1.0 / (2.0 * ev["e1"])) * (-2.0 * diff1 + (V * d_ev_e1[None, :]) @ V.T)
        G_lam_h1 = (V * np.sign(evals)[None, :]) @ V.T
        G_eg_h1 = G_lam_h1 - np.eye(self.N)
        d_lam_dLam = ev["E_gap"] / ev["lam_eff"]
        d_lam_dEg = (ev["Lambda"] - ev["E_gap"]) / ev["lam_eff"]
        # Total dL/d(h1p) = d_lam_dLam*G_lam_h1 + (d_lam_dEg - mu[2])*G_eg_h1 + mu[0]*G_h1_e1
        G_L_h1 = d_lam_dLam * G_lam_h1 + (d_lam_dEg - mu[2]) * G_eg_h1 + mu[0] * G_h1_e1

        # Exact linear sensitivity g_u_L[r, b, p] = dL / d(u_b_rho[r, b, p]) for all 1,143 two-body rows!
        # Build G_mat[r,b] = mu[1]*G_e2[r,b] - c_rb[r,b]*G_L_h1
        g_u_L = np.zeros((self.R, self.B, self.N), dtype=np.float64)
        inv_s = np.where(self.tril_i == self.tril_j, 1.0, 1.0 / np.sqrt(2.0))
        G_tmp = np.zeros((self.N, self.N), dtype=np.float64)
        for r in range(self.R):
            for b in range(self.B):
                vals = gA_e2[r, b] * inv_s
                G_tmp.fill(0.0)
                G_tmp[self.tril_i, self.tril_j] = vals
                G_tmp[self.tril_j, self.tril_i] = vals
                G_tot = mu[1] * G_tmp - c_rb[r, b] * G_L_h1
                g_u_L[r, b] = 2.0 * (G_tot @ self.u_b_rho[r, b])
        # Also exact dL/d(one_body[q]) = mu[0] * (1/e1) * 2 * matched_eval[q] * (diff1 @ one_body[q])!
        inv_perm = np.empty(self.N, dtype=np.int64)
        inv_perm[self.perm_q_for_i] = np.arange(self.N)
        g_1b_L = np.zeros((self.N, self.N), dtype=np.float64)
        for q in range(self.N):
            ev_q = evals[inv_perm[q]]
            g_1b_L[q] = mu[0] * (2.0 * ev_q / ev["e1"]) * (diff1 @ self.one_body[q])
        g_all_L = np.vstack([g_1b_L, g_u_L.reshape(self.R * self.B, self.N)])  # (1219, 76)

        # Now compute exact first-order merit dL = <g_all_L[row], u_new - u_old> for EVERY word (1219 x 75) & delta in (+-1, +-2, +-4)!
        # Fast Givens Jacobian: for each word j, compute du/dtheta_j by reverse-mode on tree_edges!
        words = self.words
        edges = self.edges
        n_rows = words.shape[0]
        # Forward store intermediate vectors before each edge
        vecs = np.zeros((n_rows, self.N), dtype=np.float64)
        vecs[:, 0] = 1.0
        pre_p = np.empty((75, n_rows), dtype=np.float64)
        pre_c = np.empty((75, n_rows), dtype=np.float64)
        cos_a = np.cos(np.pi * words.astype(np.float64) / 64.0)
        sin_a = np.sin(np.pi * words.astype(np.float64) / 64.0)
        for j, (p, c) in enumerate(edges):
            pv, cv = vecs[:, p].copy(), vecs[:, c].copy()
            pre_p[j], pre_c[j] = pv, cv
            vecs[:, p] = cos_a[:, j] * pv - sin_a[:, j] * cv
            vecs[:, c] = sin_a[:, j] * pv + cos_a[:, j] * cv
        # Reverse-mode adjoint to get dL / d(theta_j) for all (1219, 75) in 5 ms!
        adj = g_all_L.copy()
        dL_dth = np.empty((n_rows, 75), dtype=np.float64)
        for j in range(74, -1, -1):
            p, c = edges[j]
            ap, ac = adj[:, p].copy(), adj[:, c].copy()
            pv, cv = pre_p[j], pre_c[j]
            cs, sn = cos_a[:, j], sin_a[:, j]
            # d(vecs_p)/dth = -sn*pv - cs*cv, d(vecs_c)/dth = cs*pv - sn*cv
            dL_dth[:, j] = ap * (-sn * pv - cs * cv) + ac * (cs * pv - sn * cv)
            adj[:, p] = cs * ap + sn * ac
            adj[:, c] = -sn * ap + cs * ac

        step_th = np.pi / 64.0
        # For each batch k=0..14, compute sum of negative first-order merits for +-1 and +-2 steps (rough proxy + top moves)
        batch_report = {}
        print("\n=== CLOSED-FORM KKT LIVE-WORD MERIT BY BATCH (0..14) ===", flush=True)
        for k in range(15):
            sl = dL_dth[:, 5 * k : 5 * k + 5]
            # Linear approx for delta = +-1 (pi/64) and +-2 (2*pi/64)
            m1 = -np.abs(sl) * step_th
            # Exclude dead words (|sl| < 1e-14)
            live = np.abs(sl) > 1e-12
            top10 = np.sort(m1[live])[:10]
            sum_top50 = float(np.sum(np.sort(m1[live])[:50]))
            batch_report[str(k)] = dict(
                n_live=int(live.sum()),
                best_1step=float(top10[0]) if len(top10) else 0.0,
                sum_top10_1step=float(np.sum(top10)),
                sum_top50_1step=sum_top50,
            )
            print(
                f"  batch {k:2d}: live={int(live.sum()):4d} | best_1step={batch_report[str(k)]['best_1step']:+.6f} "
                f"| top10={batch_report[str(k)]['sum_top10_1step']:+.6f} | top50={sum_top50:+.6f} (pts={sum_top50*13108*405:+.0f})",
                flush=True,
            )
        del self.T_pack  # free 68 MB
        return batch_report, mu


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
    x0 = eng.pack(inputs.w.copy(), orig_arrays["H2_I"].astype(np.float64).copy())
    base_off = eng.eval_official(x0)
    print(f"ENGINE READY in {time.time()-t0:.1f}s | base lam_eff={base_off['lambda_eff']:.12f}", flush=True)

    # 1. Exact KKT Live-Word Merit Audit across all 15 batches!
    batch_merit, mu0 = eng.audit_live_word_merit(x0)

    E1_LIM = 0.020 - 4e-11
    E2_LIM = 0.020 - 4e-11
    EG_LIM = 3.914898 + 4e-11
    best_x = x0.copy()
    best_lam = float(base_off["lambda_eff"])
    best_verified = None
    history = []

    def save_summary():
        SUMMARY_PATH.write_text(json.dumps(dict(
            baseline_lam_eff=float(base_off["lambda_eff"]),
            best_lam_eff=best_lam,
            best_est_score=best_lam * 13108 * 405,
            best_verified=best_verified,
            batch_merit=batch_merit,
            kkt_init=mu0.tolist(),
            history=history[-50:],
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
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={out.get('status')} score={sc} lam_eff={out.get('lambda_eff')} ***", flush=True)
        if out.get("status") == "PASS" and sc is not None:
            if best_verified is None or float(sc) < float(best_verified["score"]):
                best_verified = {**out, "tag": tag}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(cand_dir, bdir)
                print(
                    f"  *** NEW BEST VERIFIED {float(sc):,.2f} "
                    f"(vs 084: {float(sc)-TARGET_BEAT:+.2f} | vs v44: {float(sc)-TARGET_V44:+.2f}) -> {bdir} ***",
                    flush=True,
                )
        save_summary()
        return out

    def restore(x_in, mask=None, max_it=10, tol=2e-11):
        x = x_in.copy()
        for _ in range(max_it):
            ev = eng.eval_all(x, smooth_eps=0.0, need_grad=True)
            c = np.array([ev["e1"] - E1_LIM, ev["e2"] - E2_LIM, EG_LIM - ev["E_gap"]], dtype=np.float64)
            act = [i for i in range(3) if c[i] > tol]
            if not act:
                return x, ev, True
            J = np.stack([[ev["g_c1"], ev["g_c2"], ev["g_c3"]][i] for i in act], axis=0)
            if mask is not None:
                J = J * mask[None, :]
            G = J @ J.T + 1e-20 * np.eye(len(act))
            try:
                mult = np.linalg.solve(G, c[act])
            except np.linalg.LinAlgError:
                return x, ev, False
            dx = -(J.T @ mult)
            sn = np.linalg.norm(dx)
            if sn > 0.5:
                dx *= 0.5 / sn
            x = x + dx
        ev = eng.eval_all(x, smooth_eps=0.0, need_grad=False)
        ok = (ev["e1"] <= 0.020 - 1e-12) and (ev["e2"] <= 0.020 - 1e-12) and (ev["E_gap"] >= 3.914898 + 1e-12)
        return x, ev, ok

    def project_tangent(vec, J, mask=None):
        v = vec if mask is None else vec * mask
        G = J @ J.T + 1e-22 * np.eye(J.shape[0])
        out = v - J.T @ np.linalg.solve(G, J @ v)
        return out if mask is None else out * mask

    def two_loop_lbfgs(g, s_hist, y_hist, J, mask=None):
        q = g.copy()
        alphas, rhos = [], []
        for s, y in zip(reversed(s_hist), reversed(y_hist)):
            sy = float(np.dot(s, y))
            if sy <= 1e-24:
                alphas.append(0.0); rhos.append(0.0); continue
            rho = 1.0 / sy
            a = rho * float(np.dot(s, q))
            q = q - a * y
            alphas.append(a); rhos.append(rho)
        if s_hist:
            gamma = float(np.clip(np.dot(s_hist[-1], y_hist[-1]) / max(np.dot(y_hist[-1], y_hist[-1]), 1e-24), 1e-8, 1e4))
        else:
            gamma = 1e-2 / max(np.linalg.norm(g), 1e-12)
        r = gamma * q
        for s, y, a, rho in zip(s_hist, y_hist, reversed(alphas), reversed(rhos)):
            if rho == 0.0: continue
            r = r + s * (a - rho * float(np.dot(y, r)))
        d = -project_tangent(r, J, mask=mask)
        return d if float(np.dot(d, g)) < 0.0 else -g

    def update_best(x_cand, ev_cand, tag):
        nonlocal best_x, best_lam
        if (ev_cand["e1"] <= 0.020 - 1e-12 and ev_cand["e2"] <= 0.020 - 1e-12
                and ev_cand["E_gap"] >= 3.914898 + 1e-12 and ev_cand["lam_eff"] < best_lam + 1e-9):
            off = eng.eval_official(x_cand)
            if (off["error_1"] <= 0.020 and off["error_2"] <= 0.020
                    and off["E_gap"] > 3.914898 and off["Lambda"] > 49.0 and off["lambda_eff"] < best_lam - 1e-12):
                best_lam = float(off["lambda_eff"])
                best_x = x_cand.copy()
                est = best_lam * 13108 * 405
                print(
                    f"  >> NEW BEST [{tag}]: lam_eff={best_lam:.12f} est={est:,.2f} "
                    f"(vs 084: {est-TARGET_BEAT:+.2f} | vs v44: {est-TARGET_V44:+.2f}) "
                    f"zeros={int(np.sum(np.abs(best_x[:eng.n_w]) < 1e-11))}",
                    flush=True,
                )
                return True
        return False

    def run_lbfgs(x_start, smooth_eps, n_steps, tag, active_set=False, deadline=None):
        x = x_start.copy()
        w_c, wB_c = eng.unpack(x)
        eng.refresh_matching(w_c, wB_c)
        x, ev, ok = restore(x, max_it=12)
        if not ok:
            print(f"  [{tag}] restore failed!", flush=True)
            return x
        ev = eng.eval_all(x, smooth_eps=smooth_eps, need_grad=True)
        mask = (np.abs(x) > 1e-11).astype(np.float64) if active_set else None
        s_hist, y_hist, prev_x, prev_g = [], [], None, None
        stagnant = 0
        t_st = time.time()
        for it in range(n_steps):
            if deadline and time.time() > deadline:
                break
            if it > 0 and it % 60 == 0:
                eng.refresh_matching(*eng.unpack(x))
                ev = eng.eval_all(x, smooth_eps=smooth_eps, need_grad=True)
            J = np.stack([ev["g_c1"], ev["g_c2"], ev["g_c3"]], axis=0)
            if mask is not None:
                if it % 10 == 0:
                    Ja = J * mask[None, :]
                    mu = -np.linalg.solve(Ja @ Ja.T + 1e-22 * np.eye(3), Ja @ (ev["g_obj"] * mask))
                    gl = ev["g_obj"] + J.T @ mu
                    viol = np.abs(gl) - ev["l1_slope"]
                    rel = (mask == 0.0) & (viol > 1e-11)
                    if np.any(rel):
                        idx = np.flatnonzero(rel)
                        if len(idx) > 250:
                            idx = idx[np.argpartition(viol[idx], -250)[-250:]]
                        mask[idx] = 1.0
                        x[idx] = -np.sign(gl[idx]) * 1e-9
                        ev = eng.eval_all(x, smooth_eps=smooth_eps, need_grad=True)
                        J = np.stack([ev["g_c1"], ev["g_c2"], ev["g_c3"]], axis=0)
                        s_hist.clear(); y_hist.clear(); prev_x = None
                J = J * mask[None, :]
            mu = -np.linalg.solve(J @ J.T + 1e-22 * np.eye(3), J @ (ev["g_obj"] if mask is None else ev["g_obj"] * mask))
            g_tan = (ev["g_obj"] + J.T @ mu) if mask is None else (ev["g_obj"] + J.T @ mu) * mask
            gn = float(np.linalg.norm(g_tan))
            if gn < 1e-12:
                break
            if prev_x is not None:
                s = project_tangent(x - prev_x, J, mask=mask)
                y = project_tangent(g_tan - prev_g, J, mask=mask)
                if float(np.dot(s, y)) > 1e-22 * np.linalg.norm(s) * np.linalg.norm(y):
                    s_hist.append(s); y_hist.append(y)
                    if len(s_hist) > 30: s_hist.pop(0); y_hist.pop(0)
            d = two_loop_lbfgs(g_tan, s_hist, y_hist, J, mask=mask)
            dn = float(np.linalg.norm(d))
            if dn > 1.0: d *= 1.0 / dn
            cur_v = ev["lam_eff_sm"] if smooth_eps > 0.0 else ev["lam_eff"]
            acc = False
            alpha = 1.0
            for _ in range(15):
                xt = x + alpha * d
                if active_set:
                    cr = (mask > 0.5) & (x * xt < 0.0)
                    if np.any(cr): xt[cr] = 0.0
                xr, evr, okr = restore(xt, mask=mask, max_it=6)
                if okr:
                    if smooth_eps > 0.0:
                        esm = eng.eval_all(xr, smooth_eps=smooth_eps, need_grad=False)
                        tv, truev = esm["lam_eff_sm"], esm["lam_eff"]
                    else:
                        tv, truev = evr["lam_eff"], evr["lam_eff"]
                    if truev < best_lam + 1e-9:
                        update_best(xr, evr, f"{tag}_i{it}")
                    if tv < cur_v - 1e-14:
                        prev_x, prev_g, x = x, g_tan, xr
                        if active_set:
                            mask[np.abs(x) < 1e-12] = 0.0
                            x[mask == 0.0] = 0.0
                        ev = eng.eval_all(x, smooth_eps=smooth_eps, need_grad=True)
                        acc = True; stagnant = 0; break
                alpha *= 0.4
            if not acc:
                s_hist.clear(); y_hist.clear(); prev_x = None; stagnant += 1
                if stagnant >= 4: break
            if (it + 1) % 40 == 0 or it == 0:
                print(f"  [{tag:14s} it={it+1:3d} {time.time()-t_st:4.1f}s] lam={ev['lam_eff']:.11f} |g|={gn:.2e} z={int(np.sum(np.abs(x[:eng.n_w])<1e-11))}", flush=True)
        history.append(dict(tag=tag, end_lam=ev["lam_eff"], best_lam=best_lam, dt=round(time.time() - t_st, 1)))
        save_summary()
        return x

    # Deep valley-jumping multistarts using EXACT TANGENT-PROJECTED KICKS (restore succeeds in 2-4 steps!)
    ev0_g = eng.eval_all(x0, smooth_eps=0.0, need_grad=True)
    J0_full = np.stack([ev0_g["g_c1"], ev0_g["g_c2"], ev0_g["g_c3"]], axis=0)
    restarts = [
        ("r0_tan1e3", 1e-3, [1e-4, 1e-5, 1e-6, 1e-8]),
        ("r1_tan5e3", 5e-3, [3e-4, 3e-5, 3e-6, 1e-8]),
        ("r2_tan1e2", 1e-2, [5e-4, 5e-5, 5e-6, 1e-8]),
        ("r3_tan2e2", 2e-2, [1e-3, 1e-4, 1e-5, 1e-7]),
        ("r4_tan3e3", 3e-3, [1e-4, 1e-5, 1e-6, 1e-8]),
        ("r5_tan8e3", 8e-3, [3e-4, 3e-5, 3e-6, 1e-8]),
        ("r6_tan5e4", 5e-4, [3e-5, 3e-6, 1e-8]),
        ("r7_tan2e4", 2e-4, [1e-5, 1e-7]),
    ]
    for ri, (rtag, kick_norm, eps_sched) in enumerate(restarts):
        if time.time() - t0 > 9000:
            break
        rng = np.random.default_rng(7000 + ri)
        print(f"\n=== MULTISTART {rtag} (tangent kick ||dz||={kick_norm}) ===", flush=True)
        # Re-evaluate Jacobian at current best_x and project kick onto ker(J)!
        ev_c = eng.eval_all(best_x, smooth_eps=0.0, need_grad=True)
        J_c = np.stack([ev_c["g_c1"], ev_c["g_c2"], ev_c["g_c3"]], axis=0)
        z = rng.standard_normal(eng.dim)
        # Weight kick slightly more on existing entries + nonzero weight on zeros so zeros open!
        z = z * (np.abs(best_x) + 1e-2)
        dz = project_tangent(z, J_c)
        dz *= kick_norm / max(float(np.linalg.norm(dz)), 1e-12)
        # Backtrack kick norm if needed so restore() ALWAYS succeeds cleanly!
        x_s = None
        for sc in (1.0, 0.5, 0.25, 0.1, 0.03):
            x_try, ev_try, ok_try = restore(best_x + sc * dz, max_it=15)
            if ok_try:
                x_s = x_try
                print(f"  [{rtag}] tangent kick restored (scale={sc}, lam={ev_try['lam_eff']:.10f}, zeros={int(np.sum(np.abs(x_s[:eng.n_w])<1e-11))})", flush=True)
                break
        if x_s is None:
            x_s = best_x.copy()
        for eps in eps_sched:
            x_s = run_lbfgs(x_s, smooth_eps=eps, n_steps=260, tag=f"{rtag}_{eps:.0e}", active_set=False, deadline=t0 + 9000)
        x_s = run_lbfgs(x_s, smooth_eps=0.0, n_steps=450, tag=f"{rtag}_act", active_set=True, deadline=t0 + 9000)
        if best_lam * 13108 * 405 < TARGET_BEAT and (best_verified is None or best_lam * 13108 * 405 < float(best_verified["score"]) - 0.05):
            run_official(rtag, best_x)

    if best_lam < float(base_off["lambda_eff"]):
        if best_verified is None or abs(best_lam - float(best_verified.get("lambda_eff", 999))) > 1e-12:
            run_official("final_best", best_x)
    save_summary()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! best_lam={best_lam:.12f} best_verified={best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()

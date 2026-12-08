#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-b14-liveword-20261203:
EXACT Bit-Relation-Preserving (codec.reduce == 0, +-4 / +-8) Batch-14 Live-Word Descent!
Remember: goodpjw v30-v44 ONLY moved live words in batches 1..10 (-0.003666 = -19,460 pts!)
and NEVER touched batch 14 (k=14), even though batch 14 affects ZERO earlier loaders L0..L13!
Tests 3 surgical tracks with exact rank-2 KKT scoring + Split-Variable L-BFGS-B refit:
  1. col6_only: ONLY col=6 of batch 14 (L0..L13 untouched, k=14 Stage-A untouched, k=14 col=9 untouched -> ONLY 1 col T4 re-solve!)
  2. sp69_only: ONLY cols 6 & 9 of batch 14 (L0..L13 & k=14 Stage-A untouched -> ONLY 2-col Stage-B T4 re-solve!)
  3. all_cols : ALL 16 cols of batch 14 (L0..L13 untouched -> full batch-14 ceiling!)
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

V91_SCORE = 249036178.11
OUT = Path("/kaggle/working")
SUMMARY_PATH = OUT / "v91_b14_liveword_summary.json"


def find_path(pat):
    hits = sorted(glob.glob(pat, recursive=True))
    if not hits:
        raise FileNotFoundError(pat)
    return Path(hits[0])


class ExactDFTHCEngine:
    def __init__(self, inputs, words, edges, orig_arrays):
        self.inputs = inputs
        self.orig_arrays = orig_arrays
        self.words = words.copy()
        self.edges = edges.copy()
        self.brot = 7
        from dfthcsos.scoreinfra.dfthc_math import (
            evaluate_dfthc_vectors,
            reconstruct_u_vectors,
            split_u_vectors,
        )
        self._eval_official_vec = evaluate_dfthc_vectors
        self._reconstruct_u = reconstruct_u_vectors
        self._split_u = split_u_vectors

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

        self.tril_i, self.tril_j = np.tril_indices(self.N)
        self.pack_scale = np.where(self.tril_i == self.tril_j, 1.0, np.sqrt(2.0))
        T_eff = self.tei.copy()
        diag = np.arange(self.N)
        T_eff[:, :, diag, diag] += 0.5 * self.S[:, :, None]
        T_eff[diag, diag, :, :] += 0.5 * self.S[None, :, :]
        self.T_pack = np.ascontiguousarray(
            T_eff[self.tril_i, self.tril_j][:, self.tril_i, self.tril_j]
            * (self.pack_scale[:, None] * self.pack_scale[None, :])
        )
        del T_eff
        self.rebuild_u(self.words, inputs.w, orig_arrays["H2_I"].astype(np.float64))

    def rebuild_u(self, words, w, wB):
        self.words = words.copy()
        theta_over_pi = words.astype(np.float64) / float(1 << (self.brot - 1))
        u_all = self._reconstruct_u(theta_over_pi, self.edges)
        u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
        self.u_all = u_all
        one_body, u_b_rho = self._split_u(u_all, self.inputs.w)
        u_b_rho = u_b_rho / np.linalg.norm(u_b_rho, ord=2, axis=2, keepdims=True)
        self.one_body = one_body
        self.u_b_rho = u_b_rho

        A_pack = (u_b_rho[:, :, self.tril_i] * u_b_rho[:, :, self.tril_j]) * self.pack_scale[None, None, :]
        self.A_pack = np.ascontiguousarray(A_pack)
        A_2d = A_pack.reshape(self.R * self.B, self.M)
        Q, R_qr = np.linalg.qr(A_2d.T, mode="reduced")
        self.K = Q.shape[1]
        self.C_A = np.ascontiguousarray(R_qr.T.reshape(self.R, self.B, self.K))
        QT = Q.T @ self.T_pack
        T_sub = QT @ Q
        self.T_sub = np.ascontiguousarray(0.5 * (T_sub + T_sub.T))
        T_rem = self.T_pack - Q @ QT
        T_cross = T_rem @ Q
        T_pp = T_rem - T_cross @ Q.T
        self.T_perp_norm2 = float(np.sum(T_pp * T_pp) + 2.0 * np.sum(T_cross * T_cross))
        del T_rem, T_cross, T_pp, QT, Q, R_qr

        self.A_full = np.ascontiguousarray(
            (u_b_rho[:, :, :, None] * u_b_rho[:, :, None, :]).reshape(self.R * self.B, self.N * self.N)
        )
        self.Q_outer = np.ascontiguousarray(one_body[:, :, None] * one_body[:, None, :])
        self.refresh_matching(w, wB)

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

        out = dict(lam_eff=lam_eff, Lambda=Lam, E_gap=E_gap, e1=e1, e2=e2, lam_h2=lam_h2)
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

    def score_b14_moves_exact(self, x, allowed_cols, dead_mask, codec, steps=(-8, -4, 4, 8)):
        """Exact rank-2 KKT Lagrangian merit scoring for EVERY valid batch-14 live-word move!"""
        w, wB = self.unpack(x)
        W_off = wB - np.sum(w, axis=1)
        c_rb = np.einsum("rc,rbc->rb", W_off, w)
        h1p_base = self.h1_base - (c_rb.ravel() @ self.A_full).reshape(self.N, self.N)
        h1p_base = 0.5 * (h1p_base + h1p_base.T)

        ev0 = self.eval_all(x, need_grad=True)
        nz = (x != 0.0).astype(np.float64)
        J = np.stack([ev0["g_c1"], ev0["g_c2"], ev0["g_c3"]], axis=0) * nz[None, :]
        ga = (ev0["g_smooth"] + ev0["l1_slope"] * np.sign(x)) * nz
        mu = np.maximum(0.0, -np.linalg.solve(J @ J.T + 1e-22 * np.eye(3), J @ ga))

        # Full residual R_mat = T_model - T_pack (666 x 666) and V_r (R, M, C)
        V_rc = np.einsum("rbm,rbc->rcm", self.A_pack, w)  # (R, C, M)
        V2 = V_rc.reshape(self.R * self.C, self.M)
        R_mat = np.ascontiguousarray(V2.T @ V2 - self.T_pack)
        e2_sq0 = float(np.sum(R_mat * R_mat))
        lam_h2_0 = ev0["lam_h2"]
        woff_sq0 = 0.5 * float(np.sum(W_off * W_off))

        L0 = ev0["lam_eff"] + mu[0] * ev0["e1"] + mu[1] * ev0["e2"] - mu[2] * ev0["E_gap"]
        allowed_set = set(allowed_cols)
        moves = []

        # Map address a -> one-body (0..75) or two-body (76..1218)
        # Verify exact split_u_vectors layout!
        # split_u_vectors puts u_all[:N] -> one_body (actually N=76? Check shape!)
        n_ob = self.one_body.shape[0]
        n_tb = self.R * self.B
        # Note: u_all has 1219 = 76 + 9*127! (N = 76? Let's use actual shapes!)
        for a in range(len(self.words)):
            b_addr, col_addr = a // 16, a % 16
            if b_addr == 0 or col_addr not in allowed_set:
                continue
            if a < n_ob:
                # One-body vector (rows 0..n_ob-1) — skip for safety on first pass
                continue
            idx = a - n_ob
            if idx >= n_tb:
                continue
            r_idx = idx // self.B
            b_idx = idx % self.B
            w_rb = w[r_idx, b_idx, :]  # (C,)
            alpha = float(np.dot(w_rb, w_rb))
            if alpha == 0.0:
                continue
            z_rb = w_rb @ V_rc[r_idx]  # (M,)
            s_zz = float(np.dot(z_rb, z_rb))
            u_old = self.u_b_rho[r_idx, b_idx]
            A_old_full = np.outer(u_old, u_old)
            P_old = self.A_pack[r_idx, b_idx]
            crb_val = float(c_rb[r_idx, b_idx])

            row_orig = self.words[a].copy()
            for j in range(5):
                if dead_mask[a, 70 + j]:
                    continue  # skip dead words (keep dead pattern untouched!)
                w_cur = int(row_orig[70 + j])
                for step in steps:
                    w_new = w_cur + step
                    if not (0 <= w_new <= 127):
                        continue
                    delta35 = (w_new ^ w_cur) << (7 * j)
                    if codec.reduce(delta35)[0] != 0:
                        continue
                    row_try = row_orig.copy()
                    row_try[70 + j] = w_new
                    th = row_try[None, :].astype(np.float64) / float(1 << (self.brot - 1))
                    u_n = self._reconstruct_u(th, self.edges)[0]
                    unrm = float(np.linalg.norm(u_n))
                    if unrm < 1e-12:
                        continue
                    u_n /= unrm
                    # Exact rank-2 update for e2!
                    P_new = (u_n[self.tril_i] * u_n[self.tril_j]) * self.pack_scale
                    dP = P_new - P_old
                    r_dp = R_mat @ dP
                    s_z = float(np.dot(z_rb, dP))
                    s_d = float(np.dot(dP, dP))
                    de2_sq = (
                        4.0 * float(np.dot(z_rb, r_dp))
                        + 2.0 * alpha * float(np.dot(dP, r_dp))
                        + 2.0 * s_zz * s_d
                        + 2.0 * s_z * s_z
                        + 4.0 * alpha * s_z * s_d
                        + alpha * alpha * s_d * s_d
                    )
                    e2_new = float(np.sqrt(max(e2_sq0 + de2_sq, 1e-30)))

                    # Exact h1p update for e1, lam_h1, E_gap, lam_eff!
                    dA = np.outer(u_n, u_n) - A_old_full
                    h1p_n = h1p_base - crb_val * dA
                    h1p_n = 0.5 * (h1p_n + h1p_n.T)
                    evs, _ = np.linalg.eigh(h1p_n)
                    h1q = np.tensordot(evs, self.Q_matched, axes=([0], [0]))
                    d1 = h1q - h1p_n
                    e1_new = float(np.sqrt(max(float(np.sum(d1 * d1)), 1e-30)))
                    lh1_n = float(np.sum(np.abs(evs)))
                    tr1_n = float(np.sum(evs))
                    Lam_n = lh1_n + lam_h2_0
                    esos_n = self.ecore - self.electrons * self.beta_1 - (lh1_n - tr1_n) - woff_sq0
                    eg_n = self.energy_upper - esos_n
                    leff_n = float(np.sqrt(max(eg_n * (2.0 * Lam_n - eg_n), 1e-30)))

                    L_n = leff_n + mu[0] * e1_new + mu[1] * e2_new - mu[2] * eg_n
                    merit = L_n - L0
                    if merit < -1e-7:
                        moves.append((merit, a, j, step, w_cur, w_new))
        moves.sort(key=lambda t: t[0])
        return moves, mu


class SimpleCodec:
    """Minimal exact GF(2) span for k=14 mixed outputs."""
    def __init__(self):
        self.piv = {}
        self.n = 0

    def add(self, v):
        while v:
            h = v.bit_length() - 1
            if h not in self.piv:
                self.piv[h] = v
                self.n += 1
                return True
            v ^= self.piv[h]
        return False

    def reduce(self, v):
        while v:
            h = v.bit_length() - 1
            p = self.piv.get(h)
            if p is None:
                return v, 0
            v ^= p
        return 0, 0


def compute_geometry(words, edges):
    support = np.zeros((len(words), 76), dtype=bool)
    support[:, 0] = True
    dead = np.zeros(words.shape, dtype=bool)
    for i, (parent, child) in enumerate(edges):
        entering = support[:, parent].copy()
        w = words[:, i]
        dead[:, i] = ~entering
        support[:, parent] = entering & (w % 64 != 32)
        support[:, child] = entering & (w % 64 != 0)
    return dead


def main():
    t0 = time.time()
    verif_dir = find_path("/kaggle/input/**/verifiers/dfthcsos/verify.py").parent.parent
    km_dir = find_path("/kaggle/input/**/kickmix*.so").parent
    v91_dir = find_path("/kaggle/input/**/v91_base/submission.npz").parent
    for p in (str(km_dir), str(verif_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import dfthcsos.verify as V

    inputs = V.load_inputs(v91_dir / "submission.npz")
    with np.load(v91_dir / "submission.npz", allow_pickle=False) as z:
        orig_arrays = {k: z[k].copy() for k in z.files}
    words0 = orig_arrays["angle_words"].copy()
    edges0 = orig_arrays["tree_edges"].copy()
    dead0 = compute_geometry(words0, edges0)

    def word_at(ws, a, st):
        return sum(int(x) << (7 * i) for i, x in enumerate(ws[a, st : st + 5]))
    raw = [word_at(words0, a, 70) ^ word_at(words0, a, 65) for a in range(len(words0))]
    mixed = [x ^ raw[a & ~15] ^ raw[a & 15] ^ raw[0] for a, x in enumerate(raw)]
    codec = SimpleCodec()
    for v in mixed:
        codec.add(v)
    print(f"k=14 codec ready: d={codec.n}", flush=True)

    eng = ExactDFTHCEngine(inputs, words0, edges0, orig_arrays)
    x0 = eng.pack(inputs.w.copy(), orig_arrays["H2_I"].astype(np.float64).copy())
    base_off = eng.eval_official(x0)
    print(
        f"ENGINE READY in {time.time()-t0:.1f}s | base lam_eff={base_off['lambda_eff']:.12f} "
        f"| one_body={eng.one_body.shape} u_b_rho={eng.u_b_rho.shape}",
        flush=True,
    )

    E1_LIM = 0.020 - 4e-11
    E2_LIM = 0.020 - 4e-11
    EG_LIM = 3.914898 + 4e-11

    def restore(x_in, mask=None, max_it=18, tol=2e-11):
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

    def refit_split(x_start, tag, maxit=450):
        D = eng.dim
        x_init = x_start.copy()
        ev_s = eng.eval_all(x_init, need_grad=True)
        c_scales = np.array([
            float(np.linalg.norm(ev_s["g_c1"])),
            float(np.linalg.norm(ev_s["g_c2"])),
            float(np.linalg.norm(ev_s["g_c3"])),
        ], dtype=np.float64)
        nz_s = (x_init != 0.0).astype(np.float64)
        Js = np.stack([ev_s["g_c1"], ev_s["g_c2"], ev_s["g_c3"]], axis=0) * nz_s[None, :]
        gs = (ev_s["g_smooth"] + ev_s["l1_slope"] * np.sign(x_init)) * nz_s
        try:
            mu_s = np.maximum(0.0, -np.linalg.solve(Js @ Js.T + 1e-22 * np.eye(3), Js @ gs))
        except np.linalg.LinAlgError:
            mu_s = np.array([1.975, 357.16, 5.689])
        lam_norm = mu_s * c_scales
        z = np.concatenate([np.maximum(x_init, 0.0), np.maximum(-x_init, 0.0)])
        bounds = [(0.0, None)] * (2 * D)
        best_xf = x_init.copy()
        best_lf = float("inf")
        rho_vec = np.full(3, 300.0, dtype=np.float64)

        for si, rho_t in enumerate([3e2, 1.5e3, 8e3, 4e4, 2e5, 1e6, 5e6]):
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

            res = minimize(
                fg, z, method="L-BFGS-B", jac=True, bounds=bounds,
                options=dict(maxiter=maxit, maxfun=maxit * 3, maxcor=40, ftol=1e-16, gtol=1e-12),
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
            if okf and evf["lam_eff"] < best_lf:
                off = eng.eval_official(xf)
                if off["error_1"] <= 0.020 and off["error_2"] <= 0.020 and off["E_gap"] > 3.914898:
                    best_lf = float(off["lambda_eff"])
                    best_xf = xf.copy()
            print(
                f"    [{tag} s={si} it={res.nit:3d}] maxc={np.max(np.abs(cr)):.2e} "
                f"best_lam={best_lf:.11f} (vs V91: {(best_lf-base_off['lambda_eff'])*13108*405:+.1f} pts)",
                flush=True,
            )
        return best_xf, best_lf

    tracks = [
        ("b14_col6_only", [6], 3),
        ("b14_sp69_only", [6, 9], 3),
        ("b14_all_cols", list(range(1, 16)), 4),
    ]
    results = {}

    for tname, cols, n_rounds in tracks:
        print(f"\n================ TRACK {tname} (cols={cols}) ================", flush=True)
        ws = words0.copy()
        x_cur = x0.copy()
        eng.rebuild_u(ws, *eng.unpack(x_cur))
        total_applied = 0
        for rd in range(n_rounds):
            ts = time.time()
            moves, mu = eng.score_b14_moves_exact(x_cur, cols, dead0, codec)
            print(
                f"  [{tname} r{rd} {time.time()-ts:.1f}s] {len(moves)} negative-merit +-4/+-8 moves! "
                f"top1={moves[0][0] if moves else 0:.6e} sum_top20={sum(m[0] for m in moves[:20]):.6e}",
                flush=True,
            )
            if not moves:
                break
            # Pick top disjoint-address moves (up to 25 per round!) keeping zero pattern exact!
            picked = []
            used_a = set()
            for m in moves:
                merit, a, j, step, w_old, w_new = m
                if a in used_a:
                    continue
                used_a.add(a)
                picked.append(m)
                if len(picked) >= 25:
                    break
            # Apply batch of moves and check dead_mask invariance!
            ws_try = ws.copy()
            for _, a, j, _, _, w_new in picked:
                ws_try[a, 70 + j] = w_new
            dead_try = compute_geometry(ws_try, edges0)
            if not np.array_equal(dead_try, dead0):
                # Filter individually to preserve exact dead pattern!
                ws_try = ws.copy()
                good = []
                for m in picked:
                    _, a, j, _, _, w_new = m
                    old_v = ws_try[a, 70 + j]
                    ws_try[a, 70 + j] = w_new
                    dt = compute_geometry(ws_try, edges0)
                    if np.array_equal(dt, dead0):
                        good.append(m)
                    else:
                        ws_try[a, 70 + j] = old_v
                picked = good
            if not picked:
                break
            ws = ws_try
            total_applied += len(picked)
            eng.rebuild_u(ws, *eng.unpack(x_cur))
            # Restore + refit!
            x_res, _, ok_r = restore(x_cur, mask=np.ones(eng.dim, dtype=np.float64), max_it=20)
            x_cur, best_lf = refit_split(x_res if ok_r else x_cur, f"{tname}_r{rd}", maxit=400)
            print(
                f"  >>> [{tname} r{rd}] applied={len(picked)} (tot={total_applied}) "
                f"lam_eff={best_lf:.12f} (delta={best_lf-base_off['lambda_eff']:+.9f} = {(best_lf-base_off['lambda_eff'])*13108*405:+.1f} pts!!)",
                flush=True,
            )
            # Save best npz for this track!
            w_s, wB_s = eng.unpack(x_cur)
            arr = dict(orig_arrays)
            arr["angle_words"] = ws
            arr["W"] = w_s
            arr["H2_I"] = wB_s
            np.savez(OUT / f"{tname}_best.npz", **arr)
            results[tname] = dict(
                total_applied=total_applied,
                lam_eff=best_lf,
                delta_lam=best_lf - base_off["lambda_eff"],
                delta_pts=(best_lf - base_off["lambda_eff"]) * 13108 * 405,
                est_score=best_lf * 13108 * 405,
            )
            SUMMARY_PATH.write_text(json.dumps(dict(baseline=base_off["lambda_eff"], results=results, elapsed_s=round(time.time()-t0, 1)), indent=2))

    print(f"\nALL DONE in {time.time()-t0:.1f}s! results={json.dumps(results, indent=2)}", flush=True)


if __name__ == "__main__":
    main()

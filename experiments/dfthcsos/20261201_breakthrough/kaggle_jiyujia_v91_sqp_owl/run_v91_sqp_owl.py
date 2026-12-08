#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-sqp-owl-20261203:
EXACT Active-Set Orthant-Wise Manifold L-BFGS (OWL-SQP) + EXACT Projected Newton-CG
+ Tangent-Projected Valley-Escape Kicks on verified V91 (0 circuit changes!).
Fixes ALL 3 bugs from v4:
  1. Exact non-L1 subgradient pseudo-gradient (g_sm = g_obj - l1_slope*sign(x) + J^T mu) -> zero false releases!
  2. Snap sign-crossings to 0.0 BEFORE restore() (NEVER chop x after restore()!) -> 100% strictly feasible every step!
  3. Zero large-eps smoothing distortion (starts directly at exact L1 on V91 -> monotonic descent from step 1!)
     + tangent-projected valley-jumping kicks (||dz|| in 1e-5..2e-2) + exact Projected Newton-CG!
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
SUMMARY_PATH = OUT / "v91_sqp_owl_summary.json"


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

    def eval_all(self, x, need_grad=True):
        """Returns exact values + SEPARATE smooth part g_obj_smooth AND exact L1 slope l1_slope!"""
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
        lam_eff = float(np.sqrt(max(E_gap * (2.0 * Lam_true - E_gap), 1e-30)))

        out = dict(lam_eff=lam_eff, Lambda=Lam_true, E_gap=E_gap, e1=e1, e2=e2)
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
        d_lam_dEg = (Lam_true - E_gap) / lam_eff
        G_obj_h1 = d_lam_dLam * G_lam_h1 + d_lam_dEg * G_eg_h1
        g_obj_w, g_obj_b = backprop_h1(G_obj_h1)
        g_obj_b = g_obj_b + d_lam_dEg * W_off
        g_obj_w = g_obj_w - d_lam_dEg * W_off[:, None, :]
        # Smooth (non-L1) part of grad(lam_eff):
        g_smooth = self.pack(g_obj_w, g_obj_b)
        coef_l1 = 0.5 * d_lam_dLam * s_true  # (R, C) >= 0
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
    x0 = eng.pack(inputs.w.copy(), orig_arrays["H2_I"].astype(np.float64).copy())
    base_off = eng.eval_official(x0)
    ev0 = eng.eval_all(x0, need_grad=True)
    n_exact_zero = int(np.sum(x0[: eng.n_w] == 0.0))
    n_lt12 = int(np.sum(np.abs(x0[: eng.n_w]) < 1e-12))
    n_lt8 = int(np.sum(np.abs(x0[: eng.n_w]) < 1e-8))
    print(
        f"ENGINE READY in {time.time()-t0:.1f}s | base lam_eff={base_off['lambda_eff']:.12f}\n"
        f"  diff: lam={abs(ev0['lam_eff']-base_off['lambda_eff']):.2e} e1={abs(ev0['e1']-base_off['error_1']):.2e} e2={abs(ev0['e2']-base_off['error_2']):.2e}\n"
        f"  W zeros: exact_0={n_exact_zero}, <1e-12={n_lt12}, <1e-8={n_lt8}",
        flush=True,
    )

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
                print(f"  *** NEW BEST VERIFIED {float(sc):,.2f} -> {bdir} ***", flush=True)
        save_summary()
        return out

    def restore(x_in, mask=None, max_it=12, tol=2e-11):
        """Exact 3x3 Gauss-Newton feasibility restoration strictly preserving masked-out zeros!"""
        x = x_in.copy()
        for _ in range(max_it):
            ev = eng.eval_all(x, need_grad=True)
            c = np.array([ev["e1"] - E1_LIM, ev["e2"] - E2_LIM, EG_LIM - ev["E_gap"]], dtype=np.float64)
            act = [i for i in range(3) if c[i] > tol]
            if not act:
                return x, ev, True
            J = np.stack([[ev["g_c1"], ev["g_c2"], ev["g_c3"]][i] for i in act], axis=0)
            if mask is not None:
                J = J * mask[None, :]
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

    def project_tangent(vec, J, mask=None):
        v = vec if mask is None else vec * mask
        G = J @ J.T + 1e-22 * np.eye(J.shape[0])
        out = v - J.T @ np.linalg.solve(G, J @ v)
        return out if mask is None else out * mask

    def exact_pseudo_grad(x, ev, release_zeros=True):
        """Exact KKT pseudo-gradient (OWL-QN subgradient) on the 3-constraint manifold!
        Returns (pg_tan, mu, free_mask, n_rel_zeros).
        """
        J_full = np.stack([ev["g_c1"], ev["g_c2"], ev["g_c3"]], axis=0)
        nz = (x != 0.0)
        nz_f = nz.astype(np.float64)
        g_act = ev["g_smooth"] + ev["l1_slope"] * np.sign(x)
        # Solve 3x3 KKT multipliers on nonzero support first
        Ja = J_full * nz_f[None, :]
        mu = -np.linalg.solve(Ja @ Ja.T + 1e-22 * np.eye(3), Ja @ (g_act * nz_f))
        g_lag_sm = ev["g_smooth"] + J_full.T @ mu

        # Exact subgradient on ALL coords (nonzero + exact zeros!)
        pg = np.zeros_like(x)
        pos = x > 0.0
        neg = x < 0.0
        pg[pos] = g_lag_sm[pos] + ev["l1_slope"][pos]
        pg[neg] = g_lag_sm[neg] - ev["l1_slope"][neg]

        n_rel = 0
        free_mask = nz.copy()
        if release_zeros:
            z = ~nz
            # At x_i == 0: wants to go + if g_lag_sm + l1_slope < 0; wants to go - if g_lag_sm - l1_slope > 0!
            go_pos = z & (g_lag_sm + ev["l1_slope"] < -1e-13)
            go_neg = z & (g_lag_sm - ev["l1_slope"] > 1e-13)
            pg[go_pos] = g_lag_sm[go_pos] + ev["l1_slope"][go_pos]
            pg[go_neg] = g_lag_sm[go_neg] - ev["l1_slope"][go_neg]
            rel = go_pos | go_neg
            n_rel = int(np.sum(rel))
            if n_rel > 0:
                free_mask = nz | rel
                # Re-solve KKT multipliers on expanded free_mask using exact subgradient signs!
                fm_f = free_mask.astype(np.float64)
                sgn_eff = np.sign(x)
                sgn_eff[go_pos] = 1.0
                sgn_eff[go_neg] = -1.0
                g_eff = ev["g_smooth"] + ev["l1_slope"] * sgn_eff
                Jf = J_full * fm_f[None, :]
                mu = -np.linalg.solve(Jf @ Jf.T + 1e-22 * np.eye(3), Jf @ (g_eff * fm_f))
                pg = (g_eff + J_full.T @ mu) * fm_f
        return pg, mu, free_mask.astype(np.float64), n_rel, J_full

    def two_loop_lbfgs(g, s_hist, y_hist, J, mask):
        q = g.copy()
        alphas, rhos = [], []
        for s, y in zip(reversed(s_hist), reversed(y_hist)):
            sy = float(np.dot(s, y))
            if sy <= 1e-26:
                alphas.append(0.0); rhos.append(0.0); continue
            rho = 1.0 / sy
            a = rho * float(np.dot(s, q))
            q = q - a * y
            alphas.append(a); rhos.append(rho)
        if s_hist:
            gamma = float(np.clip(np.dot(s_hist[-1], y_hist[-1]) / max(np.dot(y_hist[-1], y_hist[-1]), 1e-26), 1e-10, 1e4))
        else:
            gamma = 1e-3 / max(float(np.linalg.norm(g)), 1e-12)
        r = gamma * q
        for s, y, a, rho in zip(s_hist, y_hist, reversed(alphas), reversed(rhos)):
            if rho == 0.0: continue
            r = r + s * (a - rho * float(np.dot(y, r)))
        d = -project_tangent(r, J, mask=mask)
        if float(np.dot(d, g)) >= 0.0:
            d = -project_tangent(g, J, mask=mask)
        return d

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
                    f"e1={off['error_1']*1e3:.9f} e2={off['error_2']*1e3:.9f} eg={off['E_gap']:.10f} "
                    f"z0={int(np.sum(best_x[:eng.n_w]==0.0))}",
                    flush=True,
                )
                return True
        return False

    def run_owl_sqp(x_start, n_steps, tag, deadline=None):
        """Exact Orthant-Wise Active-Set Manifold L-BFGS (100% strictly feasible every step!)."""
        x = x_start.copy()
        eng.refresh_matching(*eng.unpack(x))
        x, ev, ok = restore(x, max_it=15)
        if not ok:
            print(f"  [{tag}] initial restore failed!", flush=True)
            return x
        update_best(x, ev, f"{tag}_init")
        ev = eng.eval_all(x, need_grad=True)
        s_hist, y_hist, prev_x, prev_pg = [], [], None, None
        stagnant = 0
        t_st = time.time()

        for it in range(n_steps):
            if deadline and time.time() > deadline:
                break
            if it > 0 and it % 50 == 0:
                eng.refresh_matching(*eng.unpack(x))
                ev = eng.eval_all(x, need_grad=True)

            pg, mu, fm, n_rel, J_full = exact_pseudo_grad(x, ev, release_zeros=(it % 5 == 0))
            gnorm = float(np.linalg.norm(pg))
            if gnorm < 1e-13:
                print(f"  [{tag}] converged! |pg|={gnorm:.2e} at it={it}", flush=True)
                break

            if prev_x is not None and n_rel == 0:
                s = project_tangent(x - prev_x, J_full, mask=fm)
                y = project_tangent(pg - prev_pg, J_full, mask=fm)
                if float(np.dot(s, y)) > 1e-24 * np.linalg.norm(s) * np.linalg.norm(y):
                    s_hist.append(s); y_hist.append(y)
                    if len(s_hist) > 35: s_hist.pop(0); y_hist.pop(0)
            elif n_rel > 0:
                s_hist.clear(); y_hist.clear(); prev_x = None

            d = two_loop_lbfgs(pg, s_hist, y_hist, J_full, fm)
            # Zero out any coordinate where d would oppose the exact orthant sign!
            # For x==0 & free: d must have same sign as -pg!
            bad_orth = (x == 0.0) & (d * pg > 0.0)
            if np.any(bad_orth):
                d[bad_orth] = 0.0
                d = project_tangent(d, J_full, mask=fm)
            dn = float(np.linalg.norm(d))
            if dn > 0.5:
                d *= 0.5 / dn

            cur_lam = ev["lam_eff"]
            accepted = False
            alpha = 1.0
            for ls in range(22):  # goes down to 0.4^21 = 4e-9!
                x_try = x + alpha * d
                # Snap sign crossings to EXACT 0.0 BEFORE restore()!
                crossed = (x != 0.0) & (x * x_try <= 0.0)
                if np.any(crossed):
                    x_try[crossed] = 0.0
                # Restore ONLY on surviving nonzero coordinates so snapped zeros STAY 0.0!
                stay_mask = (x_try != 0.0).astype(np.float64)
                x_res, ev_res, ok_res = restore(x_try, mask=stay_mask, max_it=8)
                if ok_res and ev_res["lam_eff"] < cur_lam - 1e-15:
                    update_best(x_res, ev_res, f"{tag}_i{it}")
                    prev_x = x
                    prev_pg = pg
                    x = x_res
                    ev = eng.eval_all(x, need_grad=True)
                    accepted = True
                    stagnant = 0
                    break
                alpha *= 0.4

            if not accepted:
                s_hist.clear(); y_hist.clear(); prev_x = None
                stagnant += 1
                if stagnant >= 3:
                    break

            if (it + 1) % 25 == 0 or it == 0 or n_rel > 0:
                est = ev["lam_eff"] * 13108 * 405
                print(
                    f"  [{tag:14s} it={it+1:4d} {time.time()-t_st:5.1f}s] lam={ev['lam_eff']:.12f} "
                    f"est={est:,.2f} (vs 084: {est-TARGET_BEAT:+.2f}) |pg|={gnorm:.2e} a={alpha:.1e} rel={n_rel} z0={int(np.sum(x[:eng.n_w]==0.0))}",
                    flush=True,
                )
        history.append(dict(tag=tag, end_lam=ev["lam_eff"], best_lam=best_lam, dt=round(time.time() - t_st, 1)))
        save_summary()
        return x

    def run_pncg(x_start, n_outer=30, cg_iters=30, tag="pncg", deadline=None):
        """Exact Active-Set Projected Newton-CG on the 3-constraint manifold!"""
        x = x_start.copy()
        eng.refresh_matching(*eng.unpack(x))
        x, ev, ok = restore(x, max_it=12)
        if not ok:
            return x
        t_st = time.time()
        for outer in range(n_outer):
            if deadline and time.time() > deadline:
                break
            ev = eng.eval_all(x, need_grad=True)
            pg, mu, fm, n_rel, J_full = exact_pseudo_grad(x, ev, release_zeros=True)
            gn = float(np.linalg.norm(pg))
            if gn < 1e-13:
                break
            sgn_eff = np.sign(x)
            sgn_eff[(x == 0.0) & (pg < 0.0)] = 1.0
            sgn_eff[(x == 0.0) & (pg > 0.0)] = -1.0

            def hvp_tan(v):
                vn = float(np.linalg.norm(v))
                if vn < 1e-22:
                    return np.zeros_like(v)
                h = 1e-6 / vn
                ep = eng.eval_all(x + h * v, need_grad=True)
                em = eng.eval_all(x - h * v, need_grad=True)
                # Use fixed sgn_eff (second derivative of smooth Lagrangian on current orthant!)
                gp = ep["g_smooth"] + ep["l1_slope"] * sgn_eff + mu[0] * ep["g_c1"] + mu[1] * ep["g_c2"] + mu[2] * ep["g_c3"]
                gm = em["g_smooth"] + em["l1_slope"] * sgn_eff + mu[0] * em["g_c1"] + mu[1] * em["g_c2"] + mu[2] * em["g_c3"]
                return project_tangent((gp - gm) / (2.0 * h), J_full, mask=fm)

            d = np.zeros_like(x)
            r = pg.copy()
            p = -r.copy()
            rr = float(np.dot(r, r))
            tol_cg = min(0.1, np.sqrt(gn)) * gn
            for ci in range(cg_iters):
                Hp = hvp_tan(p)
                pHp = float(np.dot(p, Hp))
                if pHp <= 1e-18 * float(np.dot(p, p)):
                    if ci == 0:
                        d = -pg
                    break
                a_cg = rr / pHp
                d = d + a_cg * p
                r = r + a_cg * Hp
                rr_new = float(np.dot(r, r))
                if np.sqrt(rr_new) <= tol_cg:
                    break
                p = -r + (rr_new / rr) * p
                rr = rr_new

            if float(np.dot(d, pg)) >= 0.0:
                d = -pg
            dn = float(np.linalg.norm(d))
            if dn > 0.5:
                d *= 0.5 / dn

            acc = False
            alpha = 1.0
            for _ in range(20):
                xt = x + alpha * d
                cr = (x != 0.0) & (x * xt <= 0.0)
                if np.any(cr):
                    xt[cr] = 0.0
                stay = (xt != 0.0).astype(np.float64)
                xr, evr, okr = restore(xt, mask=stay, max_it=8)
                if okr and evr["lam_eff"] < ev["lam_eff"] - 1e-15:
                    update_best(xr, evr, f"{tag}_o{outer}")
                    x = xr
                    acc = True
                    break
                alpha *= 0.5
            est = (evr["lam_eff"] if acc else ev["lam_eff"]) * 13108 * 405
            print(
                f"  [{tag:10s} o={outer:2d} {time.time()-t_st:5.1f}s] lam={(evr['lam_eff'] if acc else ev['lam_eff']):.12f} "
                f"est={est:,.2f} (vs 084: {est-TARGET_BEAT:+.2f}) |pg|={gn:.2e} rel={n_rel} acc={acc} a={alpha:.1e} z0={int(np.sum(x[:eng.n_w]==0.0))}",
                flush=True,
            )
            if not acc:
                break
        return x

    # =========================================================================
    # STAGE 1: Direct Exact OWL-SQP + Projected Newton-CG straight from V91!
    # =========================================================================
    print("\n=== STAGE 1: EXACT OWL-SQP + PROJECTED NEWTON-CG FROM V91 ===", flush=True)
    x_cur = run_owl_sqp(x0, n_steps=1200, tag="owl_base", deadline=t0 + 2400)
    if best_lam * 13108 * 405 < TARGET_BEAT or best_lam < float(base_off["lambda_eff"]) - 1e-7:
        run_official("owl_base", best_x)

    x_cur = run_pncg(best_x, n_outer=40, cg_iters=30, tag="pncg_base", deadline=t0 + 4200)
    if best_verified is None or best_lam * 13108 * 405 < float(best_verified["score"]) - 0.05:
        run_official("pncg_base", best_x)

    # =========================================================================
    # STAGE 2: Tangent-Projected Valley-Escape Kicks (micro + medium + macro!)
    # =========================================================================
    print("\n=== STAGE 2: TANGENT-PROJECTED VALLEY-ESCAPE KICKS ===", flush=True)
    kicks = [
        ("k_5e5", 5e-5, False),
        ("k_2e4", 2e-4, False),
        ("k_1e3", 1e-3, True),
        ("k_5e3", 5e-3, True),
        ("k_1e2", 1e-2, True),
        ("k_2e2", 2e-2, True),
        ("k_3e3", 3e-3, True),
        ("k_2e5", 2e-5, False),
        ("k_8e3", 8e-3, True),
        ("k_1e4", 1e-4, False),
    ]
    for ki, (ktag, knorm, open_zeros) in enumerate(kicks):
        if time.time() - t0 > 9600:
            break
        rng = np.random.default_rng(9000 + ki)
        ev_c = eng.eval_all(best_x, need_grad=True)
        J_c = np.stack([ev_c["g_c1"], ev_c["g_c2"], ev_c["g_c3"]], axis=0)
        z = rng.standard_normal(eng.dim)
        if open_zeros:
            z = z * (np.abs(best_x) + 5e-3)
            dz = project_tangent(z, J_c)
        else:
            nz_m = (best_x != 0.0).astype(np.float64)
            z = z * np.abs(best_x)
            dz = project_tangent(z, J_c, mask=nz_m)
        dz *= knorm / max(float(np.linalg.norm(dz)), 1e-12)
        xk = None
        for sc in (1.0, 0.5, 0.25, 0.1):
            xt, evt, okt = restore(best_x + sc * dz, max_it=15)
            if okt:
                xk = xt
                print(f"\n--- Kick {ktag} restored (sc={sc}, lam={evt['lam_eff']:.11f}, z0={int(np.sum(xk[:eng.n_w]==0.0))}) ---", flush=True)
                break
        if xk is None:
            continue
        xk = run_owl_sqp(xk, n_steps=500, tag=f"{ktag}_owl", deadline=t0 + 9600)
        xk = run_pncg(xk, n_outer=15, cg_iters=25, tag=f"{ktag}_nc", deadline=t0 + 9600)
        if best_lam * 13108 * 405 < TARGET_BEAT and (best_verified is None or best_lam * 13108 * 405 < float(best_verified["score"]) - 0.05):
            run_official(ktag, best_x)

    if best_lam < float(base_off["lambda_eff"]):
        if best_verified is None or abs(best_lam - float(best_verified.get("lambda_eff", 999))) > 1e-12:
            run_official("final_best", best_x)
    save_summary()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! best_lam={best_lam:.12f} best_verified={best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()

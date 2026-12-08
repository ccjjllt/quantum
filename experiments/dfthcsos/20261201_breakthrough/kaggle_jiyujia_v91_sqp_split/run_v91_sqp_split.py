#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-sqp-split-20261203:
EXACT Zero-Bias Split-Variable (w = w+ - w-, w+,w- >= 0) Diagonally-Normalized PHR Augmented Lagrangian
with L-BFGS-B + Fixed-Mask Exact-L1 OWL-SQP + Fixed-Mask Projected Newton-CG on verified V91!

Key breakthroughs over prior runs:
  1. ZERO smooth_eps bias: |w| = w+ + w- is 100% exact and C^inf smooth on (w+, w-) >= 0,
     and L-BFGS-B natively flips/activates/deactivates THOUSANDS of zeros in a SINGLE quasi-Newton step!
  2. Diagonally-normalized PHR AL: u_i = c_i / ||g_ci(x0)|| so all 3 constraints have unit gradient norm
     and balanced curvature across rho = 30 .. 6e6 (NO rho=1e10 ill-conditioning!).
  3. FIXED restore() mask bug: ALWAYS passes mask=(x != 0.0) so exact zeros are NEVER destroyed!
  4. Automatic unmodified official dfthcsos/verify.py at milestones (< 249,036,170 / < 084.01 / < 082.33).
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
SUMMARY_PATH = OUT / "v91_sqp_split_summary.json"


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

    def eval_all(self, x, need_grad=True, abs_override=None):
        """Exact values + SEPARATE smooth part g_smooth AND exact L1 slope l1_slope.
        If abs_override is passed (for split variables abs_override = zp + zm >= |zp - zm|),
        uses abs_override in the L1 term s_rc so the split objective is 100% C^inf smooth!
        """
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
    x0 = eng.pack(inputs.w.copy(), orig_arrays["H2_I"].astype(np.float64).copy())
    base_off = eng.eval_official(x0)
    ev0 = eng.eval_all(x0, need_grad=True)

    # Exact constraint gradient norms for diagonal balancing!
    c_scales = np.array([
        float(np.linalg.norm(ev0["g_c1"])),
        float(np.linalg.norm(ev0["g_c2"])),
        float(np.linalg.norm(ev0["g_c3"])),
    ], dtype=np.float64)

    # Solve initial KKT multipliers on V91's exact nonzero support
    nz0 = (x0 != 0.0).astype(np.float64)
    J0 = np.stack([ev0["g_c1"], ev0["g_c2"], ev0["g_c3"]], axis=0) * nz0[None, :]
    g0_act = (ev0["g_smooth"] + ev0["l1_slope"] * np.sign(x0)) * nz0
    mu0 = np.maximum(0.0, -np.linalg.solve(J0 @ J0.T + 1e-22 * np.eye(3), J0 @ g0_act))
    pg0_nz = (ev0["g_smooth"] + ev0["l1_slope"] * np.sign(x0) + J0.T @ mu0) * nz0
    print(
        f"ENGINE READY in {time.time()-t0:.1f}s | base lam_eff={base_off['lambda_eff']:.12f}\n"
        f"  c_scales={c_scales.tolist()} | mu0={mu0.tolist()} | |pg0_nz|={np.linalg.norm(pg0_nz):.3e}\n"
        f"  W zeros: exact_0={int(np.sum(x0[:eng.n_w]==0.0))}",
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
            history=history[-80:],
            elapsed_s=round(time.time() - t0, 2),
        ), indent=2, default=str))

    def save_best_npz(tag, x_vec):
        w_np, wB_np = eng.unpack(x_vec)
        arr = dict(orig_arrays)
        arr["W"] = np.asarray(w_np, dtype=np.float64)
        arr["H2_I"] = np.asarray(wB_np, dtype=np.float64)
        np.savez(OUT / f"best_{tag}.npz", **arr)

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

    def restore(x_in, mask=None, max_it=15, tol=2e-11):
        """Exact 3x3 Gauss-Newton feasibility restoration STRICTLY preserving zeros in mask!"""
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

    def project_tangent(vec, J, mask=None):
        v = vec if mask is None else vec * mask
        G = J @ J.T + 1e-22 * np.eye(J.shape[0])
        out = v - J.T @ np.linalg.solve(G, J @ v)
        return out if mask is None else out * mask

    def exact_pseudo_grad(x, ev, release_zeros=True):
        J_full = np.stack([ev["g_c1"], ev["g_c2"], ev["g_c3"]], axis=0)
        nz = (x != 0.0)
        nz_f = nz.astype(np.float64)
        g_act = ev["g_smooth"] + ev["l1_slope"] * np.sign(x)
        Ja = J_full * nz_f[None, :]
        mu = -np.linalg.solve(Ja @ Ja.T + 1e-22 * np.eye(3), Ja @ (g_act * nz_f))
        g_lag_sm = ev["g_smooth"] + J_full.T @ mu

        pg = np.zeros_like(x)
        pos = x > 0.0
        neg = x < 0.0
        pg[pos] = g_lag_sm[pos] + ev["l1_slope"][pos]
        pg[neg] = g_lag_sm[neg] - ev["l1_slope"][neg]

        n_rel = 0
        free_mask = nz.copy()
        if release_zeros:
            z = ~nz
            go_pos = z & (g_lag_sm + ev["l1_slope"] < -1e-13)
            go_neg = z & (g_lag_sm - ev["l1_slope"] > 1e-13)
            pg[go_pos] = g_lag_sm[go_pos] + ev["l1_slope"][go_pos]
            pg[go_neg] = g_lag_sm[go_neg] - ev["l1_slope"][go_neg]
            rel = go_pos | go_neg
            n_rel = int(np.sum(rel))
            if n_rel > 0:
                free_mask = nz | rel
                fm_f = free_mask.astype(np.float64)
                sgn_eff = np.sign(x)
                sgn_eff[go_pos] = 1.0
                sgn_eff[go_neg] = -1.0
                g_eff = ev["g_smooth"] + ev["l1_slope"] * sgn_eff
                Jf = J_full * fm_f[None, :]
                mu = -np.linalg.solve(Jf @ Jf.T + 1e-22 * np.eye(3), Jf @ (g_eff * fm_f))
                pg = (g_eff + J_full.T @ mu) * fm_f
        return pg, mu, free_mask.astype(np.float64), n_rel, J_full

    def update_best(x_cand, tag, auto_verify=True):
        nonlocal best_x, best_lam
        ev_c = eng.eval_all(x_cand, need_grad=False)
        if (ev_c["e1"] <= 0.020 - 1e-12 and ev_c["e2"] <= 0.020 - 1e-12
                and ev_c["E_gap"] >= 3.914898 + 1e-12 and ev_c["lam_eff"] < best_lam + 1e-9):
            off = eng.eval_official(x_cand)
            if (off["error_1"] <= 0.020 and off["error_2"] <= 0.020
                    and off["E_gap"] > 3.914898 and off["Lambda"] > 49.0 and off["lambda_eff"] < best_lam - 1e-12):
                prev_est = best_lam * 13108 * 405
                best_lam = float(off["lambda_eff"])
                best_x = x_cand.copy()
                est = best_lam * 13108 * 405
                z0 = int(np.sum(best_x[: eng.n_w] == 0.0))
                print(
                    f"  >> NEW BEST [{tag}]: lam_eff={best_lam:.12f} est={est:,.2f} "
                    f"(vs V91: {est-V91_SCORE:+.2f} | vs 084: {est-TARGET_BEAT:+.2f} | vs v44: {est-TARGET_V44:+.2f}) "
                    f"e1={off['error_1']*1e3:.9f} e2={off['error_2']*1e3:.9f} eg={off['E_gap']:.10f} z0={z0}",
                    flush=True,
                )
                save_best_npz("latest", best_x)
                # Verify whenever we beat 249,036,084.01 (or make big progress < 249,036,160!)
                if auto_verify:
                    should_ver = False
                    if est < TARGET_BEAT and (best_verified is None or est < float(best_verified["score"]) - 0.15):
                        should_ver = True
                    elif est < TARGET_V44 and (best_verified is None or est < float(best_verified["score"]) - 0.02):
                        should_ver = True
                    elif est < V91_SCORE - 10.0 and (best_verified is None or est < float(best_verified["score"]) - 15.0):
                        should_ver = True
                    if should_ver:
                        run_official(tag, best_x)
                return True
        return False

    def run_pncg(x_start, n_outer=25, cg_iters=30, tag="pncg", release_zeros=True, deadline=None):
        """Exact Active-Set Projected Newton-CG strictly preserving zeros in restore()!"""
        x = x_start.copy()
        eng.refresh_matching(*eng.unpack(x))
        x, ev, ok = restore(x, mask=(x != 0.0).astype(np.float64), max_it=15)
        if not ok:
            return x
        update_best(x, f"{tag}_init")
        t_st = time.time()
        for outer in range(n_outer):
            if deadline and time.time() > deadline:
                break
            ev = eng.eval_all(x, need_grad=True)
            pg, mu, fm, n_rel, J_full = exact_pseudo_grad(x, ev, release_zeros=release_zeros)
            gn = float(np.linalg.norm(pg))
            if gn < 1e-13:
                print(f"  [{tag:12s}] converged! |pg|={gn:.2e} at o={outer}", flush=True)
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
            for _ in range(22):
                xt = x + alpha * d
                cr = (x != 0.0) & (x * xt <= 0.0)
                if np.any(cr):
                    xt[cr] = 0.0
                stay = (xt != 0.0).astype(np.float64)
                xr, evr, okr = restore(xt, mask=stay, max_it=10)
                if okr and evr["lam_eff"] < ev["lam_eff"] - 1e-15:
                    update_best(xr, f"{tag}_o{outer}")
                    x = xr
                    acc = True
                    break
                alpha *= 0.5
            est = (evr["lam_eff"] if acc else ev["lam_eff"]) * 13108 * 405
            print(
                f"  [{tag:12s} o={outer:2d} {time.time()-t_st:5.1f}s] lam={(evr['lam_eff'] if acc else ev['lam_eff']):.12f} "
                f"est={est:,.2f} (vs 084: {est-TARGET_BEAT:+.2f}) |pg|={gn:.2e} rel={n_rel} acc={acc} a={alpha:.1e} z0={int(np.sum(x[:eng.n_w]==0.0))}",
                flush=True,
            )
            if not acc:
                if release_zeros and n_rel > 0:
                    # Retry without releasing zeros so we polish the current support cleanly!
                    release_zeros = False
                    continue
                break
        history.append(dict(tag=tag, best_lam=best_lam, dt=round(time.time() - t_st, 1)))
        save_summary()
        return x

    def run_split_phr_al(
        x_start,
        rho_schedule,
        maxiter_per_stage,
        tag,
        maxcor=50,
        seed_open=0.0,
        deadline=None,
    ):
        """EXACT Zero-Bias Split-Variable L-BFGS-B with Diagonally-Normalized PHR AL!"""
        D = eng.dim
        x_init = x_start.copy()
        eng.refresh_matching(*eng.unpack(x_init))
        zp = np.maximum(x_init, 0.0) + seed_open
        zm = np.maximum(-x_init, 0.0) + seed_open
        z = np.concatenate([zp, zm])
        bounds = [(0.0, None)] * (2 * D)

        # Initialize normalized PHR multipliers from exact KKT at x_start
        ev_s = eng.eval_all(x_init, need_grad=True)
        nz_s = (x_init != 0.0).astype(np.float64)
        Js = np.stack([ev_s["g_c1"], ev_s["g_c2"], ev_s["g_c3"]], axis=0) * nz_s[None, :]
        gs = (ev_s["g_smooth"] + ev_s["l1_slope"] * np.sign(x_init)) * nz_s
        try:
            mu_s = np.maximum(0.0, -np.linalg.solve(Js @ Js.T + 1e-22 * np.eye(3), Js @ gs))
        except np.linalg.LinAlgError:
            mu_s = mu0.copy()
        lam_norm = mu_s * c_scales  # normalized multipliers for u_i = c_i / c_scales[i]
        rho_vec = np.full(3, float(rho_schedule[0]), dtype=np.float64)
        t_st = time.time()
        last_x_feas = x_init.copy()

        print(
            f"\n=== SPLIT-LBFGSB-PHR [{tag}] rho_sched={rho_schedule} maxcor={maxcor} seed_open={seed_open:.1e} ===",
            flush=True,
        )

        for si, rho_target in enumerate(rho_schedule):
            if deadline and time.time() > deadline:
                break
            rho_vec = np.maximum(rho_vec, float(rho_target))
            n_evals = [0]
            max_it = maxiter_per_stage[si] if isinstance(maxiter_per_stage, (list, tuple)) else int(maxiter_per_stage)

            def fun_and_grad(z_cur):
                n_evals[0] += 1
                zp_c = z_cur[:D]
                zm_c = z_cur[D:]
                x_c = zp_c - zm_c
                a_c = zp_c + zm_c
                ev = eng.eval_all(x_c, need_grad=True, abs_override=a_c)
                c = np.array([ev["e1"] - E1_LIM, ev["e2"] - E2_LIM, EG_LIM - ev["E_gap"]], dtype=np.float64)
                u = c / c_scales
                p = np.maximum(0.0, lam_norm + rho_vec * u)
                val = ev["lam_eff"] + float(np.sum((p * p - lam_norm * lam_norm) / (2.0 * rho_vec)))
                mult = p / c_scales
                g_x = ev["g_smooth"] + mult[0] * ev["g_c1"] + mult[1] * ev["g_c2"] + mult[2] * ev["g_c3"]
                g_z = np.empty(2 * D, dtype=np.float64)
                g_z[:D] = g_x + ev["l1_slope"]
                g_z[D:] = -g_x + ev["l1_slope"]
                return val, g_z

            t_s = time.time()
            res = minimize(
                fun_and_grad,
                z,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options=dict(maxiter=max_it, maxfun=max_it * 3, maxcor=maxcor, ftol=1e-16, gtol=1e-12),
            )
            z = np.maximum(res.x, 0.0)
            # Clean complementarity: reduce common overlap min(zp, zm) -> 0 without changing x = zp - zm!
            ov = np.minimum(z[:D], z[D:])
            z[:D] -= ov
            z[D:] -= ov
            x_raw = z[:D] - z[D:]
            x_raw[np.abs(x_raw) < 1e-14] = 0.0
            # Re-pack cleanly
            z[:D] = np.maximum(x_raw, 0.0)
            z[D:] = np.maximum(-x_raw, 0.0)

            eng.refresh_matching(*eng.unpack(x_raw))
            ev_raw = eng.eval_all(x_raw, need_grad=False)
            c_raw = np.array([ev_raw["e1"] - E1_LIM, ev_raw["e2"] - E2_LIM, EG_LIM - ev_raw["E_gap"]], dtype=np.float64)
            u_raw = c_raw / c_scales

            # PHR multiplier update!
            lam_norm = np.maximum(0.0, lam_norm + rho_vec * u_raw)

            # Project onto exact feasible manifold (strictly preserving zeros!) to measure exact score!
            x_feas, ev_feas, ok_feas = restore(x_raw, mask=(x_raw != 0.0).astype(np.float64), max_it=18)
            improved = False
            if ok_feas:
                last_x_feas = x_feas
                improved = update_best(x_feas, f"{tag}_s{si}")
                est_f = ev_feas["lam_eff"] * 13108 * 405
            else:
                est_f = float("nan")

            z0_cnt = int(np.sum(x_raw[: eng.n_w] == 0.0))
            print(
                f"  [{tag:14s} s={si:2d} rho={rho_vec[0]:.1e} {time.time()-t_s:5.1f}s it={res.nit:4d} fev={n_evals[0]:4d}] "
                f"raw_lam={ev_raw['lam_eff']:.11f} maxc={np.max(np.abs(c_raw)):.2e} | "
                f"feas={'OK' if ok_feas else 'NO'} est={est_f:,.2f} (vs 084: {est_f-TARGET_BEAT:+.2f}) "
                f"z0={z0_cnt} mu={(lam_norm/c_scales).round(3).tolist()} ov={float(np.max(ov)):.1e}",
                flush=True,
            )
            history.append(dict(
                tag=f"{tag}_s{si}", rho=float(rho_vec[0]), nit=int(res.nit),
                raw_lam=ev_raw["lam_eff"], maxc=float(np.max(np.abs(c_raw))),
                feas_lam=(ev_feas["lam_eff"] if ok_feas else None), z0=z0_cnt, best_lam=best_lam,
            ))
            save_summary()

            # Adaptive boost for any stubborn constraint
            for i in range(3):
                if abs(c_raw[i]) > 1e-6 and si >= 3:
                    rho_vec[i] *= 2.5

        return last_x_feas

    # =========================================================================
    # STAGE 0: Fixed-Mask Exact Projected Newton-CG straight from V91 (2 min!)
    # =========================================================================
    print("\n=== STAGE 0: FIXED-MASK PROJECTED NEWTON-CG FROM V91 (z0=11180 preserved!) ===", flush=True)
    run_pncg(x0, n_outer=12, cg_iters=30, tag="pncg_v91_fix", release_zeros=True, deadline=t0 + 240)

    # =========================================================================
    # STAGE 1: Direct Split-Variable L-BFGS-B PHR-AL from best_x (moderate rho!)
    # =========================================================================
    x1 = run_split_phr_al(
        best_x,
        rho_schedule=[2e2, 6e2, 2e3, 6e3, 2e4, 6e4, 2e5, 8e5, 3e6, 1e7],
        maxiter_per_stage=[600, 600, 600, 700, 800, 800, 800, 900, 900, 1000],
        tag="split_direct",
        maxcor=50,
        seed_open=0.0,
        deadline=t0 + 2400,
    )
    run_pncg(best_x, n_outer=25, cg_iters=30, tag="pncg_s1", release_zeros=True, deadline=t0 + 3000)

    # =========================================================================
    # STAGE 2: Loose-rho Tunneling Split-Variable L-BFGS-B PHR-AL (lets e2 breathe -> valley jump!)
    # =========================================================================
    x2 = run_split_phr_al(
        best_x,
        rho_schedule=[30.0, 1e2, 3e2, 1e3, 3e3, 1e4, 4e4, 1.5e5, 6e5, 2.5e6, 1e7],
        maxiter_per_stage=[700, 700, 700, 700, 700, 800, 800, 900, 900, 1000, 1000],
        tag="split_tunnel",
        maxcor=60,
        seed_open=1e-6,
        deadline=t0 + 5400,
    )
    run_pncg(best_x, n_outer=30, cg_iters=35, tag="pncg_s2", release_zeros=True, deadline=t0 + 6000)

    # =========================================================================
    # STAGE 3: Basin-Hopping Tangent Kicks + Split-Variable L-BFGS-B PHR-AL!
    # =========================================================================
    kicks = [
        ("hop_3e4", 3e-4, 2e-5),
        ("hop_1e3", 1e-3, 5e-5),
        ("hop_3e3", 3e-3, 1e-4),
        ("hop_1e4", 1e-4, 0.0),
    ]
    for ki, (ktag, knorm, s_open) in enumerate(kicks):
        if time.time() - t0 > 9600:
            break
        rng = np.random.default_rng(20261203 + ki * 97)
        ev_c = eng.eval_all(best_x, need_grad=True)
        J_c = np.stack([ev_c["g_c1"], ev_c["g_c2"], ev_c["g_c3"]], axis=0)
        z_rnd = rng.standard_normal(eng.dim) * (np.abs(best_x) + 3e-3)
        dz = project_tangent(z_rnd, J_c)
        dz *= knorm / max(float(np.linalg.norm(dz)), 1e-12)
        xk = best_x + dz
        run_split_phr_al(
            xk,
            rho_schedule=[50.0, 2e2, 1e3, 5e3, 2.5e4, 1.2e5, 6e5, 3e6, 1.2e7],
            maxiter_per_stage=[500, 500, 600, 600, 700, 700, 800, 900, 1000],
            tag=ktag,
            maxcor=50,
            seed_open=s_open,
            deadline=min(t0 + 9600, time.time() + 1200),
        )
        run_pncg(best_x, n_outer=20, cg_iters=30, tag=f"{ktag}_nc", release_zeros=True, deadline=t0 + 10000)

    # Final official verify on overall best_x!
    if best_verified is None or abs(best_lam - float(best_verified.get("lambda_eff", 999))) > 1e-12:
        run_official("final_best", best_x)
    save_summary()
    print(
        f"\nALL DONE in {time.time()-t0:.1f}s! best_lam={best_lam:.12f} "
        f"best_est={best_lam*13108*405:,.2f} best_verified={best_verified['score'] if best_verified else None}",
        flush=True,
    )


if __name__ == "__main__":
    main()

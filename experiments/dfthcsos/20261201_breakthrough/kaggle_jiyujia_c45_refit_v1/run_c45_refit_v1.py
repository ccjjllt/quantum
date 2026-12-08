#!/usr/bin/env python3
"""Attack 2 on c2b92683 (C=45, T=12,872, lam_eff=46.861869656186535, score=244,298,424.42):
16-digit exact D_sub (Y2.T @ Y2 - T_sub, zero G2 cancellation!) + live Hungarian matching +
  Phase 1: Smoothed-L1 Reduced-Gradient L-BFGS + Gauss-Newton restoration (eps 3e-7 -> 3e-10 -> 0)
  Phase 2: Zero-snap threshold sweep + exact-face polish
  Phase 3: Zero-bias Split-Variable L-BFGS-B PHR-AL (w = w+ - w-) to clean up tiny entries!
Verifies strictly via unmodified data/competition/verifiers/dfthcsos/verify.py.
"""
import glob
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

BASE_LAM = 46.861869656186535
BASE_SCORE = 244298424.4168454
OUT = Path("/kaggle/working")
SUMMARY_PATH = OUT / "c45_refit_v1_summary.json"


def find_comp_dir() -> Path:
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation"),
    ):
        if (p / "verifiers" / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    if hits:
        return Path(hits[0]).parent.parent.parent
    raise FileNotFoundError("competition dir not found")


def find_goodpjw_zip() -> Path:
    hits = sorted(glob.glob("/kaggle/input/**/submission.zip", recursive=True))
    if not hits:
        raise FileNotFoundError("goodpjw submission.zip not found")
    return Path(hits[0])


class ExactC45Engine:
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

    def pack(self, w, wB):
        return np.concatenate([w.ravel(), wB.ravel()])

    def unpack(self, x):
        return x[: self.n_w].reshape(self.R, self.B, self.C), x[self.n_w :].reshape(self.R, self.C)

    def eval_official(self, x):
        w, wB = self.unpack(x)
        W_off = wB - np.sum(w, axis=1)
        return self._eval_official_vec(
            self.u_all, w, W_off, self.S, self.beta_1, self.inputs.ref, energy_upper=self.energy_upper
        )

    def eval_all(self, x, eps=0.0, need_grad=True, abs_override=None):
        """16-digit exact D_sub + live Hungarian matching + optional smooth |w| = sqrt(w^2+eps^2)-eps."""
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

        qi, ii = linear_sum_assignment(-np.abs(self.one_body @ V))
        p = np.empty(N, dtype=np.int64)
        p[ii] = qi
        Q_matched = self.Q_outer[p]

        h1_qrom = np.tensordot(evals, Q_matched, axes=([0], [0]))
        diff1 = h1_qrom - h1p
        e1 = float(np.sqrt(max(float(np.sum(diff1 * diff1)), 1e-30)))

        abs_ev = np.abs(evals)
        lam_h1 = float(np.sum(abs_ev))
        tr_h1 = float(np.sum(evals))

        if abs_override is not None:
            aw, ab = self.unpack(abs_override)
            s_rc = np.sum(aw, axis=1) + ab
        elif eps > 0.0:
            rw = np.sqrt(w * w + eps * eps)
            aw = rw - eps
            s_rc = np.sum(aw, axis=1) + np.abs(wB)
        else:
            s_rc = np.sum(np.abs(w), axis=1) + np.abs(wB)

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

        dY = ((2.0 / e2) * (Y2 @ D_sub)).reshape(R, C, K)
        g_e2_w = np.empty((R, B, C), dtype=np.float64)
        for r in range(R):
            g_e2_w[r] = self.C_A[r] @ dY[r].T
        g_e2 = np.concatenate([g_e2_w.ravel(), np.zeros(self.n_b, dtype=np.float64)])

        d_ev_e1 = 2.0 * np.einsum("pq,ipq->i", diff1, Q_matched)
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
        if abs_override is not None:
            l1_slope = np.concatenate([
                np.broadcast_to(coef_l1[:, None, :], (R, B, C)).ravel(),
                coef_l1.ravel(),
            ])
            out.update(g_smooth=g_smooth, l1_slope=l1_slope, g_c1=g_e1, g_c2=g_e2, g_c3=g_c3)
        else:
            if eps > 0.0:
                g_l1_w = coef_l1[:, None, :] * (w / rw)
            else:
                g_l1_w = coef_l1[:, None, :] * np.sign(w)
            g_l1_b = coef_l1 * np.sign(wB)
            out.update(gf=g_smooth + self.pack(g_l1_w, g_l1_b), g_c1=g_e1, g_c2=g_e2, g_c3=g_c3)
        return out


def main():
    t0 = time.time()
    comp = find_comp_dir()
    ver = comp / "verifiers"
    kick = comp / "kickmix"
    sys.path[:0] = [str(kick), str(ver)]

    import dfthcsos.verify as V

    base_dir = OUT / "c2b92683_base"
    base_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(find_goodpjw_zip(), "r") as zz:
        for n in zz.namelist():
            if n.startswith("dfthcsos/"):
                (base_dir / n.split("/", 1)[1]).write_bytes(zz.read(n))

    inputs = V.load_inputs(base_dir / "submission.npz")
    with np.load(base_dir / "submission.npz", allow_pickle=False) as z:
        orig_arrays = {k: z[k].copy() for k in z.files}

    eng = ExactC45Engine(inputs, orig_arrays)
    x0 = eng.pack(inputs.w.copy(), orig_arrays["H2_I"].astype(np.float64).copy())
    ev0 = eng.eval_all(x0, eps=0.0, need_grad=True)
    off0 = eng.eval_official(x0)
    print(
        f"ENGINE READY ({time.time()-t0:.1f}s) | model lam_eff={ev0['lam_eff']:.12f} vs off={off0['lambda_eff']:.12f} "
        f"(diff={abs(ev0['lam_eff']-off0['lambda_eff']):.2e}) | "
        f"e1={ev0['e1']:.15f} e2={ev0['e2']:.15f} Eg={ev0['E_gap']:.12f} z0={int(np.sum(x0[:eng.n_w]==0.0))}",
        flush=True,
    )

    E_LIM = 0.020 - 4e-11
    G_LIM = float(V.E_GAP_FLOOR) + 2e-11
    TOLC = 6e-12

    best_x = x0.copy()
    best_lam = float(off0["lambda_eff"])
    best_verified = None
    history = []

    def save_summary():
        SUMMARY_PATH.write_text(json.dumps(dict(
            base_lam=BASE_LAM,
            base_score=BASE_SCORE,
            best_lam=best_lam,
            best_est_score=best_lam * 12872.0 * 405.0,
            best_verified=best_verified,
            history=history[-80:],
            elapsed_s=round(time.time() - t0, 2),
        ), indent=2, default=str))

    def run_official(tag, x_vec):
        nonlocal best_verified
        w_np, wB_np = eng.unpack(x_vec)
        cand_dir = Path("/tmp") / f"cand_{tag}"
        if cand_dir.exists():
            shutil.rmtree(cand_dir)
        shutil.copytree(base_dir, cand_dir)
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
            f"  *** OFFICIAL VERIFY [{tag}]: status={out.get('status')} score={sc:,.2f} "
            f"lam_eff={out.get('lambda_eff'):.12f} (vs c2b: {float(sc)-BASE_SCORE:+.2f}) ***",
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

    last_ver_lam = best_lam

    def check_update(tag, x_cand):
        nonlocal best_x, best_lam, last_ver_lam
        off = eng.eval_official(x_cand)
        if off["error_1"] <= 0.020 and off["error_2"] <= 0.020 and off["E_gap"] >= float(V.E_GAP_FLOOR):
            lam = float(off["lambda_eff"])
            if lam < best_lam - 1e-12:
                best_lam = lam
                best_x = x_cand.copy()
                w_np, wB_np = eng.unpack(best_x)
                arr = dict(orig_arrays)
                arr["W"] = np.asarray(w_np, dtype=np.float64)
                arr["H2_I"] = np.asarray(wB_np, dtype=np.float64)
                np.savez(OUT / "best_submission.npz", **arr)
                if lam < last_ver_lam - 1e-5:
                    last_ver_lam = lam
                    run_official(tag, best_x)
                return True
        return False

    def evalg(x, eps, grad=True):
        ev = eng.eval_all(x, eps=eps, need_grad=grad)
        c = np.array([ev["e1"] - E_LIM, ev["e2"] - E_LIM, G_LIM - ev["E_gap"]], dtype=np.float64)
        if not grad:
            return ev["lam_eff"], c, None, None, ev
        J = np.stack([ev["g_c1"], ev["g_c2"], ev["g_c3"]], axis=0)
        return ev["lam_eff"], c, ev["gf"], J, ev

    def restore_onto_gates(x_in, mask=None, max_it=12, tol=TOLC):
        x = x_in.copy()
        for _ in range(max_it):
            f, c, gf, J, ev = evalg(x, 0.0, grad=True)
            if float(np.max(np.abs(c))) < tol:
                return x, ev, True
            Jm = J if mask is None else J * mask[None, :]
            try:
                mu = np.linalg.solve(Jm @ Jm.T + 1e-24 * np.eye(3), c)
            except np.linalg.LinAlgError:
                return x, ev, False
            dx = -(Jm.T @ mu)
            sn = float(np.linalg.norm(dx))
            if sn > 0.2:
                dx *= 0.2 / sn
            x = x + dx
        _, c, _, _, ev = evalg(x, 0.0, grad=False)
        return x, ev, float(np.max(np.abs(c))) <= 2e-11

    # =========================================================================
    # PHASE 1: Exact-D_sub Reduced-Gradient Smoothed-L1 Continuation (goodpjw style, 16-digit exact!)
    # =========================================================================
    def run_smooth_continuation(x_start, schedule, tag="sm_exact", maxcor=60, deadline=None):
        x, _, ok = restore_onto_gates(x_start, tol=TOLC)
        print(f"\n=== PHASE 1 [{tag}]: Exact-D_sub Smoothed Continuation (init ok={ok}, lam={best_lam:.12f}) ===", flush=True)
        for eps, iters in schedule:
            if deadline and time.time() > deadline:
                break
            f, c, gf, J, ev = evalg(x, eps, grad=True)
            S_mem, Y_mem = [], []
            gprev = xprev = None
            fails = 0
            JJt = J @ J.T + 1e-24 * np.eye(3)
            for it in range(iters):
                if deadline and time.time() > deadline:
                    break
                mu = -np.linalg.solve(JJt, J @ gf)
                red = gf + J.T @ mu
                if gprev is not None:
                    sy = float((x - xprev) @ (red - gprev))
                    if sy > 1e-24:
                        S_mem.append(x - xprev)
                        Y_mem.append(red - gprev)
                        if len(S_mem) > maxcor:
                            S_mem.pop(0)
                            Y_mem.pop(0)
                q = red.copy()
                al = []
                for s_, y_ in zip(reversed(S_mem), reversed(Y_mem)):
                    a = float(s_ @ q) / float(y_ @ s_)
                    al.append(a)
                    q = q - a * y_
                if S_mem:
                    gamma = float(S_mem[-1] @ Y_mem[-1]) / float(Y_mem[-1] @ Y_mem[-1])
                    q = q * gamma
                else:
                    q = q / max(float(np.max(np.abs(red))), 1e-30) * 1e-4
                for (s_, y_), a in zip(zip(S_mem, Y_mem), reversed(al)):
                    q = q + s_ * (a - float(y_ @ q) / float(y_ @ s_))
                d = -q
                d = d - J.T @ np.linalg.solve(JJt, J @ d)
                gtd = float(d @ red)
                if gtd >= 0.0:
                    S_mem, Y_mem = [], []
                    d = -red / max(float(np.max(np.abs(red))), 1e-30) * 1e-4
                    d = d - J.T @ np.linalg.solve(JJt, J @ d)
                    gtd = float(d @ red)

                alpha = 1.0
                accepted = False
                for _ in range(28):
                    xt = x + alpha * d
                    ft, ct, _, _, _ = evalg(xt, eps, grad=False)
                    for _ in range(14):
                        mc = float(np.max(np.abs(ct)))
                        if (not np.all(np.isfinite(ct))) or mc < TOLC or mc > 1e-3:
                            break
                        xt = xt - J.T @ np.linalg.solve(JJt, ct)
                        ft, ct, _, _, _ = evalg(xt, eps, grad=False)
                        if float(np.max(np.abs(ct))) > 0.55 * mc + 1e-13:
                            break
                    if np.all(np.isfinite(ct)) and float(np.max(np.abs(ct))) <= TOLC and ft < f + 1e-4 * alpha * gtd:
                        accepted = True
                        break
                    alpha *= 0.5

                if not accepted:
                    fails += 1
                    S_mem, Y_mem = [], []
                    gprev = None
                    if fails >= 6:
                        print(f"  [{tag} eps={eps:.1e} it={it:4d}] stopped after {fails} line-search fails", flush=True)
                        break
                    continue

                fails = 0
                xprev, gprev = x.copy(), red.copy()
                x = xt
                f, c, gf, J, _ = evalg(x, eps, grad=True)
                JJt = J @ J.T + 1e-24 * np.eye(3)
                fx, cx, _, _, _ = evalg(x, 0.0, grad=False)
                if float(np.max(np.abs(cx))) <= TOLC and fx < best_lam - 1e-12:
                    check_update(f"{tag}_e{eps:.0e}_{it}", x)
                if it % 50 == 0 or it == iters - 1:
                    est = best_lam * 12872.0 * 405.0
                    print(
                        f"  [{tag} eps={eps:.1e} it={it:4d} {time.time()-t0:6.1f}s] "
                        f"sm={f:.10f} ex={fx:.10f} best={best_lam:.11f} "
                        f"(est={est:,.2f}, vs c2b: {est-BASE_SCORE:+.2f}) z0={int(np.sum(x[:eng.n_w]==0.0))}",
                        flush=True,
                    )
                    history.append(dict(tag=f"{tag}_{eps:.0e}_{it}", eps=eps, it=it, ex=fx, best=best_lam))
                    save_summary()
        return best_x

    run_smooth_continuation(
        best_x,
        schedule=[
            (3e-7, 250),
            (1e-7, 350),
            (3e-8, 500),
            (1e-8, 500),
            (3e-9, 500),
            (1e-9, 400),
            (3e-10, 300),
            (0.0, 200),
        ],
        tag="sm_exact",
        maxcor=60,
        deadline=t0 + 6200,
    )

    # =========================================================================
    # PHASE 2: Zero-snap threshold sweep + fixed-mask exact restoration
    # =========================================================================
    print("\n=== PHASE 2: Zero-snap threshold sweep ===", flush=True)
    for thr in (1e-9, 3e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6):
        xt = best_x.copy()
        w_part = xt[: eng.n_w]
        snap = (w_part != 0.0) & (np.abs(w_part) < thr)
        n_snapped = int(np.sum(snap))
        w_part[snap] = 0.0
        mask = (xt != 0.0).astype(np.float64)
        xr, evr, ok = restore_onto_gates(xt, mask=mask, max_it=18, tol=TOLC)
        if ok:
            imp = check_update(f"snap_{thr:.0e}", xr)
            print(f"  thr={thr:.0e} snapped={n_snapped:4d} z0={int(np.sum(xr[:eng.n_w]==0.0))} lam={evr['lam_eff']:.11f} imp={imp}", flush=True)

    # =========================================================================
    # PHASE 3: Zero-Bias Split-Variable L-BFGS-B PHR-AL on best_x!
    # =========================================================================
    print("\n=== PHASE 3: Zero-Bias Split-Variable L-BFGS-B PHR-AL ===", flush=True)
    D = eng.dim
    ev_s = eng.eval_all(best_x, eps=0.0, need_grad=True)
    c_scales = np.array([
        float(np.linalg.norm(ev_s["g_c1"])),
        float(np.linalg.norm(ev_s["g_c2"])),
        float(np.linalg.norm(ev_s["g_c3"])),
    ], dtype=np.float64)

    for tag_sp, seed_open, rho_sched, maxit_sched, dl in [
        ("sp_exact", 0.0, [2e4, 1e5, 5e5, 2.5e6, 1.2e7, 5e7], [1000, 1200, 1400, 1600, 1800, 2000], t0 + 9600),
        ("sp_open", 5e-8, [500.0, 3e3, 2e4, 1.5e5, 1e6, 6e6, 3e7], [900, 1000, 1200, 1400, 1600, 1800, 2000], t0 + 13200),
    ]:
        x_cur = best_x.copy()
        zp = np.maximum(x_cur, 0.0) + seed_open
        zm = np.maximum(-x_cur, 0.0) + seed_open
        z = np.concatenate([zp, zm])
        bounds = [(0.0, None)] * (2 * D)
        ev_k = eng.eval_all(x_cur, eps=0.0, need_grad=True, abs_override=np.abs(x_cur))
        nz_k = (x_cur != 0.0).astype(np.float64)
        Jk = np.stack([ev_k["g_c1"], ev_k["g_c2"], ev_k["g_c3"]], axis=0) * nz_k[None, :]
        gk = (ev_k["g_smooth"] + ev_k["l1_slope"] * np.sign(x_cur)) * nz_k
        mu_k = np.maximum(0.0, -np.linalg.solve(Jk @ Jk.T + 1e-24 * np.eye(3), Jk @ gk))
        lam_norm = mu_k * c_scales
        rho_vec = np.full(3, float(rho_sched[0]), dtype=np.float64)

        for si, (rho_t, max_it) in enumerate(zip(rho_sched, maxit_sched)):
            if time.time() > dl:
                break
            rho_vec = np.maximum(rho_vec, float(rho_t))

            def fg(z_cur):
                zp_c, zm_c = z_cur[:D], z_cur[D:]
                ev = eng.eval_all(zp_c - zm_c, eps=0.0, need_grad=True, abs_override=zp_c + zm_c)
                c = np.array([ev["e1"] - E_LIM, ev["e2"] - E_LIM, G_LIM - ev["E_gap"]], dtype=np.float64)
                u = c / c_scales
                p = np.maximum(0.0, lam_norm + rho_vec * u)
                val = ev["lam_eff"] + float(np.sum((p * p - lam_norm * lam_norm) / (2.0 * rho_vec)))
                mult = p / c_scales
                g_x = ev["g_smooth"] + mult[0] * ev["g_c1"] + mult[1] * ev["g_c2"] + mult[2] * ev["g_c3"]
                g_z = np.empty(2 * D, dtype=np.float64)
                g_z[:D] = g_x + ev["l1_slope"]
                g_z[D:] = -g_x + ev["l1_slope"]
                return val, g_z

            ts = time.time()
            res = minimize(fg, z, method="L-BFGS-B", jac=True, bounds=bounds, options=dict(maxiter=max_it, maxfun=max_it * 3, maxcor=100, ftol=0.0, gtol=1e-13))
            z = np.maximum(res.x, 0.0)
            ov = np.minimum(z[:D], z[D:])
            z[:D] -= ov
            z[D:] -= ov
            x_raw = z[:D] - z[D:]
            x_raw[np.abs(x_raw) < 1e-14] = 0.0
            z[:D] = np.maximum(x_raw, 0.0)
            z[D:] = np.maximum(-x_raw, 0.0)

            ev_r = eng.eval_all(x_raw, eps=0.0, need_grad=False)
            c_raw = np.array([ev_r["e1"] - E_LIM, ev_r["e2"] - E_LIM, G_LIM - ev_r["E_gap"]], dtype=np.float64)
            lam_norm = np.maximum(0.0, lam_norm + rho_vec * (c_raw / c_scales))
            xr, evr, okr = restore_onto_gates(x_raw, mask=(x_raw != 0.0).astype(np.float64), max_it=18, tol=TOLC)
            imp = check_update(f"{tag_sp}_s{si}", xr) if okr else False
            est = (evr["lam_eff"] * 12872.0 * 405.0) if okr else float("nan")
            print(
                f"  [{tag_sp:8s} s={si} rho={rho_vec[0]:.1e} {time.time()-ts:5.1f}s it={res.nit:4d}] "
                f"raw={ev_r['lam_eff']:.11f} ok={okr} est={est:,.2f} (vs c2b: {est-BASE_SCORE:+.2f}) imp={imp} z0={int(np.sum(x_raw[:eng.n_w]==0.0))}",
                flush=True,
            )
            history.append(dict(tag=f"{tag_sp}_s{si}", rho=float(rho_vec[0]), nit=int(res.nit), raw=ev_r["lam_eff"], feas=(evr["lam_eff"] if okr else None), best=best_lam))
            save_summary()
            for i in range(3):
                if abs(c_raw[i]) > 1e-6 and si >= 2:
                    rho_vec[i] *= 2.5

    # Final official verification
    if best_verified is None or abs(best_lam - float(best_verified.get("lambda_eff", 999.0))) > 1e-12:
        run_official("final_best", best_x)
    save_summary()
    print(f"\nDONE in {time.time()-t0:.1f}s! best_lam={best_lam:.12f} est={best_lam*12872*405:,.2f} (vs c2b: {best_lam*12872*405 - BASE_SCORE:+.2f})", flush=True)


if __name__ == "__main__":
    main()

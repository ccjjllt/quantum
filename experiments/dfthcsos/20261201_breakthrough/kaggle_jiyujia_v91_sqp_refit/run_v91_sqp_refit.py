#!/usr/bin/env python3
"""ccjjllt/qcc-chem-v91-sqp-refit-20261203:
Exact float64 GPU-accelerated Augmented-Lagrangian L-BFGS-B + Projected-Newton SQP refit of (W, H2_I)
on verified V91 (v91_base/submission.npz + all 15 angle_k_0..14.kmb 100% verbatim).
Splits w = w+ - w- and w_B = w_B+ - w_B- (>= 0) so the L1 norm inside lambda_h2 is C^infinity smooth
and EVERY zero entry in W is free to open in the optimal sign!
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
import torch

V91_SCORE = 249036178.11
TARGET_BEAT = 249036084.01
OUT = Path("/kaggle/working")
SUMMARY_PATH = OUT / "v91_sqp_refit_summary.json"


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
    raise FileNotFoundError("verifiers/dfthcsos/verify.py not found")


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
        "/kaggle/input/notebooks/ccjjllt/qcc-chem-gpu-turbo-v2-20261201/v91_base",
        "/kaggle/input/notebooks/jiyujia/qcc-chem-v91-prune-c-20261201/v91_base",
        "/kaggle/input/**/v91_base",
    ):
        for h in sorted(glob.glob(pat, recursive=True)):
            hp = Path(h)
            if (hp / "submission.npz").is_file() and (hp / "angle_k_0.kmb").is_file():
                return hp
    raise FileNotFoundError("v91_base not found")


def main():
    t0 = time.time()
    verif_dir = find_verif_dir()
    km_dir = find_km_dir(verif_dir)
    v91_dir = find_v91_dir()
    for p in (str(km_dir), str(verif_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DEVICE={device} VERIF={verif_dir} V91={v91_dir}", flush=True)

    import dfthcsos.verify as V
    from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_vectors, reconstruct_u_vectors, split_u_vectors

    inputs = V.load_inputs(v91_dir / "submission.npz")
    with np.load(v91_dir / "submission.npz", allow_pickle=False) as z:
        orig_arrays = {k: z[k].copy() for k in z.files}
    words = orig_arrays["angle_words"]
    edges = orig_arrays["tree_edges"]
    brot = 7
    theta_over_pi = words.astype(np.float64) / float(1 << (brot - 1))
    u_all = reconstruct_u_vectors(theta_over_pi, edges)
    u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
    one_body_np, u_b_rho_np = split_u_vectors(u_all, inputs.w)
    u_b_rho_np = u_b_rho_np / np.linalg.norm(u_b_rho_np, ord=2, axis=2, keepdims=True)

    R, B, C = inputs.w.shape  # 9, 127, 46
    N = inputs.num_orbitals   # 76
    M = N * (N + 1) // 2      # 2926
    oei = np.asarray(inputs.ref["oei"], dtype=np.float64)
    tei = np.asarray(inputs.ref["tei"], dtype=np.float64)
    S_np = np.asarray(inputs.S, dtype=np.float64)
    beta_1 = float(inputs.beta_1)
    ecore = float(inputs.ref["ecore"])
    electrons = int(inputs.ref["electrons"])
    energy_upper = float(inputs.energy_upper)
    h1_thc_np = oei - 0.5 * np.einsum("prrq->pq", tei)
    h1_base_np = h1_thc_np - 0.5 * electrons * S_np + beta_1 * np.eye(N)

    # Verify exact baseline metrics
    base_eval = evaluate_dfthc_vectors(
        u_all, inputs.w, inputs.W, S_np, beta_1, inputs.ref, energy_upper=energy_upper
    )
    print(
        f"BASELINE: lam_eff={base_eval['lambda_eff']:.12f} Lam={base_eval['Lambda']:.9f} "
        f"E_gap={base_eval['E_gap']:.12f} e1={base_eval['error_1']*1e3:.9f}mHa e2={base_eval['error_2']*1e3:.9f}mHa",
        flush=True,
    )

    # Precompute packed symmetric basis for ultra-fast exact float64 error_2!
    tril_i, tril_j = np.tril_indices(N)
    diag_mask = (tril_i == tril_j)
    pack_scale = np.where(diag_mask, 1.0, np.sqrt(2.0))

    # Build T_eff[p,q,r,s] = tei[p,q,r,s] + 0.5*S[p,q]*delta_rs + 0.5*delta_pq*S[r,s] in packed (M, M) form!
    T_eff = tei.copy()
    diag = np.arange(N)
    T_eff[:, :, diag, diag] += 0.5 * S_np[:, :, None]
    T_eff[diag, diag, :, :] += 0.5 * S_np[None, :, :]
    T_pack_np = T_eff[tril_i, tril_j][:, tril_i, tril_j] * (pack_scale[:, None] * pack_scale[None, :])
    T_norm2 = float(np.sum(T_pack_np * T_pack_np))
    del T_eff

    # Precompute packed rank-1 outer products A_pack[r, b, m] = pack_scale[m] * u[r,b,i] * u[r,b,j], shape (R, B, M)
    A_pack_np = (u_b_rho_np[:, :, tril_i] * u_b_rho_np[:, :, tril_j]) * pack_scale[None, None, :]
    # Also full (R, B, N, N) or reconstruct h1_prime directly from packed X!
    # Map packed M -> full (N, N) for h1_prime sum_{r,c} W_{r,c} X_{r,c} (only 1 single (N, N) matrix!)
    A_full_np = u_b_rho_np[:, :, :, None] * u_b_rho_np[:, :, None, :]  # (9, 127, 76, 76) = 52 MB

    # Move fixed tensors to GPU float64
    T_pack = torch.tensor(T_pack_np, dtype=torch.float64, device=device)
    A_pack = torch.tensor(A_pack_np, dtype=torch.float64, device=device)  # (R, B, M)
    A_full = torch.tensor(A_full_np, dtype=torch.float64, device=device)  # (R, B, N, N)
    h1_base = torch.tensor(h1_base_np, dtype=torch.float64, device=device)
    one_body_t = torch.tensor(one_body_np, dtype=torch.float64, device=device)  # (N, N)
    # Precompute one-body outer products Q_mat[j, p, q] = one_body[j, p] * one_body[j, q] -> (N, N, N)
    Q_outer = one_body_t[:, :, None] * one_body_t[:, None, :]

    # Compute initial Hungarian matching (remains constant locally around V91; refreshed periodically!)
    X0 = np.einsum("rbpq,rbc->rcpq", A_full_np, inputs.w, optimize=True)
    h1p0 = h1_base_np - np.einsum("rc,rcpq->pq", inputs.W, X0, optimize=True)
    _, evecs0 = np.linalg.eigh(h1p0)
    ov0 = np.abs(one_body_np @ evecs0)
    qi0, ii0 = linear_sum_assignment(-ov0)
    # inv_perm[ideal_idx] = qrom_idx -> matched_qrom_outer[ideal_idx] = Q_outer[qrom_idx]
    perm_q_for_i = np.empty(N, dtype=np.int64)
    perm_q_for_i[ii0] = qi0
    Q_matched = Q_outer[torch.tensor(perm_q_for_i, dtype=torch.long, device=device)]  # (N, N, N)

    def refresh_matching(w_np, wB_np):
        nonlocal Q_matched
        W_off = wB_np - np.sum(w_np, axis=1)
        X_cur = np.einsum("rbpq,rbc->rcpq", A_full_np, w_np, optimize=True)
        h1p = h1_base_np - np.einsum("rc,rcpq->pq", W_off, X_cur, optimize=True)
        _, evecs = np.linalg.eigh(h1p)
        qi, ii = linear_sum_assignment(-np.abs(one_body_np @ evecs))
        p = np.empty(N, dtype=np.int64)
        p[ii] = qi
        Q_matched = Q_outer[torch.tensor(p, dtype=torch.long, device=device)]

    def eval_tensors(wp, wm, bp, bm):
        """Exact float64 forward pass on GPU returning (lam_eff, e1_sq, e2_sq, E_gap, Lambda)."""
        w = wp - wm            # (R, B, C)
        wB = bp - bm           # (R, C)
        W_off = wB - w.sum(dim=1)  # (R, C)

        # Packed X: (R, C, M) -> (R*C, M)
        X_pack = torch.einsum("rbm,rbc->rcm", A_pack, w).reshape(R * C, M)
        G_xx = X_pack @ X_pack.T  # (414, 414)
        XT = X_pack @ T_pack      # (414, 2926)
        e2_sq = torch.sum(G_xx * G_xx) - 2.0 * torch.sum(XT * X_pack) + T_norm2

        # h1_prime = h1_base - sum_{r,b} (sum_c W_off[r,c] * w[r,b,c]) * A_full[r,b]
        # Notice contraction order: c_rb = sum_c W_off[r,c] * w[r,b,c] -> (R, B)!! O(R*B*N^2) = 0.1 ms!!
        c_rb = torch.einsum("rc,rbc->rb", W_off, w)
        h1_prime = h1_base - torch.einsum("rb,rbpq->pq", c_rb, A_full)
        h1_prime = 0.5 * (h1_prime + h1_prime.T)
        evals, _ = torch.linalg.eigh(h1_prime)

        # h1_prime_qrom = sum_i evals[i] * Q_matched[i]
        # error_1 = ||h1_prime_qrom - h1_prime||_F! (Exact algebraic identity from reconstruct_h1_thc!)
        h1_qrom = torch.einsum("i,ipq->pq", evals, Q_matched)
        diff1 = h1_qrom - h1_prime
        e1_sq = torch.sum(diff1 * diff1)

        # Smooth L1 via split variables: |w| = wp + wm, |wB| = bp + bm!
        lam_h1 = torch.sum(torch.abs(evals))
        tr_h1 = torch.sum(evals)
        s_rc = (wp + wm).sum(dim=1) + (bp + bm)  # (R, C)
        lam_h2 = 0.25 * torch.sum(s_rc * s_rc)
        Lam = lam_h1 + lam_h2
        e_sos = ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * torch.sum(W_off * W_off)
        E_gap = energy_upper - e_sos
        lam_eff = torch.sqrt(torch.clamp(E_gap * (2.0 * Lam - E_gap), min=1e-12))
        return lam_eff, e1_sq, e2_sq, E_gap, Lam

    # Sanity check exact match (< 1e-11) between GPU formula and official evaluator!
    w0 = inputs.w.copy()
    wB0 = orig_arrays["H2_I"].astype(np.float64).copy()
    wp0 = np.maximum(w0, 0.0)
    wm0 = np.maximum(-w0, 0.0)
    bp0 = np.maximum(wB0, 0.0)
    bm0 = np.maximum(-wB0, 0.0)
    with torch.no_grad():
        le_t, e1s_t, e2s_t, eg_t, lm_t = eval_tensors(
            torch.tensor(wp0, device=device), torch.tensor(wm0, device=device),
            torch.tensor(bp0, device=device), torch.tensor(bm0, device=device),
        )
    print(
        f"GPU CHECK: lam_eff={le_t.item():.12f} (diff={abs(le_t.item()-base_eval['lambda_eff']):.2e}) "
        f"e1={np.sqrt(max(0,e1s_t.item()))*1e3:.9f} (diff={abs(np.sqrt(max(0,e1s_t.item()))-base_eval['error_1']):.2e}) "
        f"e2={np.sqrt(max(0,e2s_t.item()))*1e3:.9f} (diff={abs(np.sqrt(max(0,e2s_t.item()))-base_eval['error_2']):.2e}) "
        f"E_gap={eg_t.item():.12f} (diff={abs(eg_t.item()-base_eval['E_gap']):.2e})",
        flush=True,
    )
    assert abs(le_t.item() - base_eval["lambda_eff"]) < 1e-10
    assert abs(np.sqrt(max(0.0, e1s_t.item())) - base_eval["error_1"]) < 1e-10
    assert abs(np.sqrt(max(0.0, e2s_t.item())) - base_eval["error_2"]) < 1e-10
    assert abs(eg_t.item() - base_eval["E_gap"]) < 1e-10

    n_w = R * B * C
    n_b = R * C
    total_dim = 2 * n_w + 2 * n_b

    def pack_x(wp, wm, bp, bm):
        return np.concatenate([wp.ravel(), wm.ravel(), bp.ravel(), bm.ravel()])

    def unpack_x(x):
        wp = x[:n_w].reshape(R, B, C)
        wm = x[n_w:2*n_w].reshape(R, B, C)
        bp = x[2*n_w:2*n_w+n_b].reshape(R, C)
        bm = x[2*n_w+n_b:].reshape(R, C)
        return wp, wm, bp, bm

    def split_clean(w_np, wB_np):
        return pack_x(np.maximum(w_np, 0.0), np.maximum(-w_np, 0.0), np.maximum(wB_np, 0.0), np.maximum(-wB_np, 0.0))

    def exact_verify_np(w_np, wB_np):
        W_off = wB_np - np.sum(w_np, axis=1)
        return evaluate_dfthc_vectors(u_all, w_np, W_off, S_np, beta_1, inputs.ref, energy_upper=energy_upper)

    def feasibility_restore(x_vec, e1_tgt=0.020 - 1e-11, e2_tgt=0.020 - 1e-11, eg_tgt=3.914898 + 1e-11, max_it=12):
        """Exact 3x3 Gauss-Newton projection onto {e1<=e1_tgt, e2<=e2_tgt, E_gap>=eg_tgt} on active (positive) coords."""
        x = x_vec.copy()
        for it in range(max_it):
            wp_n, wm_n, bp_n, bm_n = unpack_x(x)
            # Only move active coordinates (or all coordinates >= 0 via projected step)
            xt = torch.tensor(x, dtype=torch.float64, device=device, requires_grad=True)
            wp = xt[:n_w].reshape(R, B, C)
            wm = xt[n_w:2*n_w].reshape(R, B, C)
            bp = xt[2*n_w:2*n_w+n_b].reshape(R, C)
            bm = xt[2*n_w+n_b:].reshape(R, C)
            le, e1s, e2s, eg, _ = eval_tensors(wp, wm, bp, bm)
            c1 = torch.sqrt(torch.clamp(e1s, min=1e-24)) - e1_tgt
            c2 = torch.sqrt(torch.clamp(e2s, min=1e-24)) - e2_tgt
            c3 = eg_tgt - eg
            vals = [c1.item(), c2.item(), c3.item()]
            active = [i for i, v in enumerate(vals) if v > 0.0]
            if not active:
                return x, True
            cs = [c1, c2, c3]
            grads = []
            for idx in active:
                g = torch.autograd.grad(cs[idx], xt, retain_graph=True)[0].detach().cpu().numpy()
                # Zero out negative-moving gradients on zero-bound coords
                g = np.where((x <= 1e-15) & (g > 0.0), 0.0, g)
                grads.append(g)
            J = np.stack(grads, axis=0)  # (k, D)
            rhs = np.array([vals[i] for i in active], dtype=np.float64)
            G_mat = J @ J.T + 1e-18 * np.eye(len(active))
            mult = np.linalg.solve(G_mat, rhs)
            dx = -(J.T @ mult)
            x = np.maximum(0.0, x + dx)
        wp_n, wm_n, bp_n, bm_n = unpack_x(x)
        ev = exact_verify_np(wp_n - wm_n, bp_n - bm_n)
        ok = (ev["error_1"] <= 0.020) and (ev["error_2"] <= 0.020) and (ev["E_gap"] > 3.914898) and (ev["Lambda"] > 49.0)
        return x, ok

    best_verified = None
    best_lam = float(base_eval["lambda_eff"])
    history = []

    def save_summary():
        SUMMARY_PATH.write_text(json.dumps(dict(
            baseline_lam_eff=float(base_eval["lambda_eff"]),
            best_lam_eff=best_lam,
            best_verified=best_verified,
            history=history[-40:],
            elapsed_s=round(time.time() - t0, 2),
        ), indent=2, default=str))

    def run_official(tag, w_np, wB_np):
        nonlocal best_verified
        cand_dir = Path("/tmp") / f"cand_{tag}"
        if cand_dir.exists():
            shutil.rmtree(cand_dir)
        shutil.copytree(v91_dir, cand_dir)
        arr = dict(orig_arrays)
        arr["W"] = np.asarray(w_np, dtype=np.float64)
        arr["H2_I"] = np.asarray(wB_np, dtype=np.float64)
        np.savez(cand_dir / "submission.npz", **arr)
        res = V.verify(str(cand_dir))
        out = {}
        for kk, vv in res.items():
            if isinstance(vv, (np.floating, np.integer)):
                out[kk] = vv.item()
            elif isinstance(vv, dict):
                out[kk] = {k2: (v2.item() if isinstance(v2, (np.floating, np.integer)) else v2) for k2, v2 in vv.items()}
            else:
                out[kk] = vv
        (OUT / f"official_{tag}.json").write_text(json.dumps(out, indent=2, default=str))
        sc = out.get("score")
        delta = None if sc is None else float(sc) - V91_SCORE
        print(
            f"  *** OFFICIAL VERIFY [{tag}]: status={out.get('status')} score={sc} delta={delta} "
            f"lam_eff={out.get('lambda_eff')} T={out.get('toffoli_count')} Q={out.get('num_qubits')} ***",
            flush=True,
        )
        if out.get("status") == "PASS" and sc is not None:
            if best_verified is None or float(sc) < float(best_verified["score"]):
                best_verified = {**out, "tag": tag}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(cand_dir, bdir)
                print(f"  *** NEW BEST VERIFIED {float(sc):,.2f} (vs 249,036,084.01: {float(sc)-TARGET_BEAT:+.2f}) -> {bdir} ***", flush=True)
        save_summary()
        return out

    # Augmented Lagrangian + L-BFGS-B schedule (exact C^infinity smooth box-constrained problem!)
    x = split_clean(w0, wB0)
    bounds = [(0.0, None)] * total_dim
    e1_lim = 0.020 - 5e-12
    e2_lim = 0.020 - 5e-12
    eg_lim = 3.914898 + 5e-12

    # Estimate initial Lagrange multipliers via least-squares on gradient of lam_eff against [grad e1, grad e2, grad(-E_gap)]!
    xt = torch.tensor(x, dtype=torch.float64, device=device, requires_grad=True)
    le, e1s, e2s, eg, _ = eval_tensors(
        xt[:n_w].reshape(R, B, C), xt[n_w:2*n_w].reshape(R, B, C),
        xt[2*n_w:2*n_w+n_b].reshape(R, C), xt[2*n_w+n_b:].reshape(R, C),
    )
    g_obj = torch.autograd.grad(le, xt, retain_graph=True)[0].detach().cpu().numpy()
    g_c1 = torch.autograd.grad(torch.sqrt(e1s), xt, retain_graph=True)[0].detach().cpu().numpy()
    g_c2 = torch.autograd.grad(torch.sqrt(e2s), xt, retain_graph=True)[0].detach().cpu().numpy()
    g_c3 = torch.autograd.grad(-eg, xt)[0].detach().cpu().numpy()
    # Active coords (x > 1e-12)
    act = x > 1e-12
    J0 = np.stack([g_c1[act], g_c2[act], g_c3[act]], axis=0)
    lam_al = np.maximum(0.0, -np.linalg.lstsq(J0.T, g_obj[act], rcond=None)[0])
    print(f"INIT AL MULTIPLIERS: lam_1={lam_al[0]:.4f}, lam_2={lam_al[1]:.4f}, lam_3={lam_al[2]:.4f}", flush=True)

    best_w, best_wB = w0.copy(), wB0.copy()
    schedules = [
        (1e4,  300, 1e-13),
        (5e4,  400, 1e-13),
        (2e5,  500, 1e-14),
        (1e6,  600, 1e-14),
        (5e6,  600, 1e-14),
        (2e7,  600, 1e-14),
        (1e8,  600, 1e-14),
        (5e8,  600, 1e-14),
        (2e9,  600, 1e-14),
        (1e10, 600, 1e-15),
    ]
    # Run 3 full AL polish cycles (~20-35 min on T4 GPU)
    for outer_idx, (rho, maxiter, ftol) in enumerate(schedules * 2):
        if time.time() - t0 > 3600:
            break
        # Clean split (remove any shared wp/wm cancellation!)
        wp_c, wm_c, bp_c, bm_c = unpack_x(x)
        w_cur, wB_cur = wp_c - wm_c, bp_c - bm_c
        refresh_matching(w_cur, wB_cur)
        x = split_clean(w_cur, wB_cur)

        l1, l2, l3 = float(lam_al[0]), float(lam_al[1]), float(lam_al[2])
        rho_f = float(rho)

        def fun_and_grad(x_np):
            xt_l = torch.tensor(x_np, dtype=torch.float64, device=device, requires_grad=True)
            wp = xt_l[:n_w].reshape(R, B, C)
            wm = xt_l[n_w:2*n_w].reshape(R, B, C)
            bp = xt_l[2*n_w:2*n_w+n_b].reshape(R, C)
            bm = xt_l[2*n_w+n_b:].reshape(R, C)
            le_l, e1s_l, e2s_l, eg_l, _ = eval_tensors(wp, wm, bp, bm)
            c1 = torch.sqrt(torch.clamp(e1s_l, min=1e-24)) - e1_lim
            c2 = torch.sqrt(torch.clamp(e2s_l, min=1e-24)) - e2_lim
            c3 = eg_lim - eg_l
            # Powell-Hestenes-Rockafellar exact C^1 augmented Lagrangian for inequalities!
            p1 = (torch.clamp(l1 + rho_f * c1, min=0.0) ** 2 - l1 * l1) / (2.0 * rho_f)
            p2 = (torch.clamp(l2 + rho_f * c2, min=0.0) ** 2 - l2 * l2) / (2.0 * rho_f)
            p3 = (torch.clamp(l3 + rho_f * c3, min=0.0) ** 2 - l3 * l3) / (2.0 * rho_f)
            loss = le_l + p1 + p2 + p3
            grad = torch.autograd.grad(loss, xt_l)[0].detach().cpu().numpy()
            return float(loss.item()), np.ascontiguousarray(grad, dtype=np.float64)

        st0 = time.time()
        res = minimize(
            fun_and_grad, x, method="L-BFGS-B", jac=True, bounds=bounds,
            options={"maxiter": maxiter, "ftol": ftol, "gtol": 1e-11, "maxcor": 25},
        )
        x = res.x
        wp_n, wm_n, bp_n, bm_n = unpack_x(x)
        w_n, wB_n = wp_n - wm_n, bp_n - bm_n
        ev_raw = exact_verify_np(w_n, wB_n)

        # Update PHR Lagrange multipliers
        c_raw = np.array([ev_raw["error_1"] - e1_lim, ev_raw["error_2"] - e2_lim, eg_lim - ev_raw["E_gap"]])
        lam_al = np.maximum(0.0, lam_al + rho_f * c_raw)

        # Exact 3x3 Gauss-Newton projection to strictly feasible point
        x_proj, ok_proj = feasibility_restore(x, e1_tgt=0.020 - 2e-11, e2_tgt=0.020 - 2e-11, eg_tgt=3.914898 + 2e-11)
        wp_p, wm_p, bp_p, bm_p = unpack_x(x_proj)
        w_p, wB_p = wp_p - wm_p, bp_p - bm_p
        ev_p = exact_verify_np(w_p, wB_p)
        feas = (ev_p["error_1"] <= 0.020) and (ev_p["error_2"] <= 0.020) and (ev_p["E_gap"] > 3.914898) and (ev_p["Lambda"] > 49.0)
        est_score = ev_p["lambda_eff"] * 13108 * 405
        rec = dict(
            outer=outer_idx, rho=rho, nit=int(res.nit), dt=round(time.time() - st0, 1),
            raw_lam=ev_raw["lambda_eff"], raw_e1=ev_raw["error_1"]*1e3, raw_e2=ev_raw["error_2"]*1e3, raw_eg=ev_raw["E_gap"],
            proj_feas=feas, proj_lam=ev_p["lambda_eff"], proj_score=est_score,
            proj_e1=ev_p["error_1"]*1e3, proj_e2=ev_p["error_2"]*1e3, proj_eg=ev_p["E_gap"],
            lam_al=lam_al.tolist(),
        )
        history.append(rec)
        print(
            f"[AL {outer_idx:2d} rho={rho:.0e} nit={res.nit:3d} {rec['dt']:4.1f}s] "
            f"raw_lam={ev_raw['lambda_eff']:.10f} (e1={ev_raw['error_1']*1e3:.7f} e2={ev_raw['error_2']*1e3:.7f} eg={ev_raw['E_gap']:.9f}) | "
            f"PROJ feas={feas} lam={ev_p['lambda_eff']:.10f} est={est_score:,.2f} (vs 249,036,084: {est_score-TARGET_BEAT:+.2f})",
            flush=True,
        )
        if feas and ev_p["lambda_eff"] < best_lam - 1e-10:
            best_lam = float(ev_p["lambda_eff"])
            best_w, best_wB = w_p.copy(), wB_p.copy()
            x = split_clean(best_w, best_wB)
            # Run official verify whenever we beat TARGET_BEAT or drop by > 1e-6!
            if est_score < TARGET_BEAT or (best_verified is None and best_lam < base_eval["lambda_eff"] - 1e-6):
                run_official(f"al{outer_idx:02d}", best_w, best_wB)
        save_summary()

    # Final official verify on best feasible point found!
    if best_lam < base_eval["lambda_eff"]:
        run_official("final_best", best_w, best_wB)
    save_summary()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best lam_eff={best_lam:.12f}, Best verified={best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()

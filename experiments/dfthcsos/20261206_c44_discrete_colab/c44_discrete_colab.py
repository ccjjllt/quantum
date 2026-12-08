#!/usr/bin/env python3
"""C=44 Exact Discrete-Grid +-1 Coordinate Descent + Float64 GPU L-BFGS (FeMoCo76o113e).

Runs on Kaggle GPU (P100/T4) or Colab T4.
Key math:
  Given symmetric packed two-body basis v_{r,b} in R^M (M = N(N+1)/2 = 2926),
  let Y_{r,c} = sum_b W_{r,b,c} v_{r,b}, H2 = sum_{r,c} Y_{r,c} otimes Y_{r,c}, D = H2 - T_eff.
  When ONE word angle_words[N + r*B + l, j] shifts by +/-1:
    - Only v_{r,l} changes -> delta_v = v'_{r,l} - v_{r,l}.
    - Let z = Y_r^T @ W_{r,l,:}, alpha = ||W_{r,l,:}||^2, g = D @ z, q = D @ delta_v.
    - Exact Delta(e2^2) = 4*<g,delta_v> + 2*alpha*<q,delta_v>
                          + 2*||z||^2*||delta_v||^2 + 2*<z,delta_v>^2
                          + 4*alpha*<z,delta_v>*||delta_v||^2 + alpha^2*||delta_v||^4.
  Zero Taylor approximation: evaluates all 171,450 exact discrete +-1 moves on GPU in ~0.2s!
"""
from __future__ import annotations

import glob
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

OUT = Path("/content/c44_out")
WORK = Path("/content/c44_work")


def reconstruct_all_u_torch(words_t: torch.Tensor, edges_np: np.ndarray) -> torch.Tensor:
    N = edges_np.shape[0] + 1
    ang = math.pi * words_t / 64.0
    cos_a = torch.cos(ang)
    sin_a = torch.sin(ang)
    vec = torch.zeros((words_t.shape[0], N), dtype=torch.float64, device=words_t.device)
    vec[:, 0] = 1.0
    for idx, (p, c) in enumerate(edges_np):
        pv = vec[:, p].clone()
        cv = vec[:, c].clone()
        co = cos_a[:, idx]
        si = sin_a[:, idx]
        vec[:, p] = co * pv - si * cv
        vec[:, c] = si * pv + co * cv
    vec = vec / torch.linalg.norm(vec, dim=1, keepdim=True)
    return vec


def candidate_u_for_col_torch(
    states_before_j: torch.Tensor,  # (RB, N)
    words_two_t: torch.Tensor,      # (RB, 75) float64
    edges_np: np.ndarray,
    j: int,
    deltas: tuple[int, ...] = (-1, 1),
) -> torch.Tensor:
    """Compute exact unit u' for all RB rows after perturbing column j by deltas -> (len(deltas), RB, N)."""
    nd = len(deltas)
    RB, N = states_before_j.shape
    dev = states_before_j.device
    vec = states_before_j.unsqueeze(0).expand(nd, RB, N).reshape(nd * RB, N).clone()

    d_t = torch.tensor(deltas, dtype=torch.float64, device=dev)[:, None]  # (nd, 1)
    wj = (words_two_t[:, j].unsqueeze(0) + d_t).reshape(nd * RB)
    ang_j = (math.pi / 64.0) * wj
    co_j, si_j = torch.cos(ang_j), torch.sin(ang_j)
    p0, c0 = int(edges_np[j, 0]), int(edges_np[j, 1])
    pv, cv = vec[:, p0].clone(), vec[:, c0].clone()
    vec[:, p0] = co_j * pv - si_j * cv
    vec[:, c0] = si_j * pv + co_j * cv

    # Propagate remaining columns j+1 .. 74
    if j + 1 < len(edges_np):
        rem_ang = (math.pi / 64.0) * words_two_t[:, j + 1 :]  # (RB, 74-j)
        rem_co = torch.cos(rem_ang).unsqueeze(0).expand(nd, -1, -1).reshape(nd * RB, -1)
        rem_si = torch.sin(rem_ang).unsqueeze(0).expand(nd, -1, -1).reshape(nd * RB, -1)
        for off, (p, c) in enumerate(edges_np[j + 1 :]):
            pv = vec[:, p].clone()
            cv = vec[:, c].clone()
            co = rem_co[:, off]
            si = rem_si[:, off]
            vec[:, p] = co * pv - si * cv
            vec[:, c] = si * pv + co * cv

    vec = vec / torch.linalg.norm(vec, dim=1, keepdim=True)
    return vec.reshape(nd, RB, N)


def pack_u_torch(u: torch.Tensor, tr_i: torch.Tensor, tr_j: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (u[..., tr_i] * u[..., tr_j]) * scale


def prefix_states_torch(words_two_t: torch.Tensor, edges_np: np.ndarray) -> torch.Tensor:
    """Return states_before[j] of shape (75, RB, N)."""
    RB = words_two_t.shape[0]
    N = edges_np.shape[0] + 1
    dev = words_two_t.device
    states = torch.empty((len(edges_np), RB, N), dtype=torch.float64, device=dev)
    vec = torch.zeros((RB, N), dtype=torch.float64, device=dev)
    vec[:, 0] = 1.0
    ang = (math.pi / 64.0) * words_two_t
    cos_a, sin_a = torch.cos(ang), torch.sin(ang)
    for idx, (p, c) in enumerate(edges_np):
        states[idx] = vec
        pv, cv = vec[:, p].clone(), vec[:, c].clone()
        co, si = cos_a[:, idx], sin_a[:, idx]
        vec[:, p] = co * pv - si * cv
        vec[:, c] = si * pv + co * cv
    return states


def optimize_w_gpu(
    W_init: np.ndarray,
    V_t: torch.Tensor,       # (R, B, M) on GPU
    T_pack_t: torch.Tensor,  # (M, M) on GPU
    maxiter: int = 400,
) -> tuple[float, np.ndarray, torch.Tensor, torch.Tensor]:
    """Fast GPU float64 L-BFGS (via scipy interface + GPU matmuls) minimizing exact e2."""
    R, B, C = W_init.shape
    M = T_pack_t.shape[0]

    # Reduced subspace QR on GPU! (R*B = 1143 < M = 2926)
    V2 = V_t.reshape(R * B, M)
    Q, R_qr = torch.linalg.qr(V2.T, mode="reduced")  # Q: (M, K), R_qr: (K, RB)
    K = Q.shape[1]
    C_A = R_qr.T.reshape(R, B, K).contiguous()        # (R, B, K)
    QT = Q.T @ T_pack_t
    T_sub = 0.5 * (QT @ Q + (QT @ Q).T)
    T_rem = T_pack_t - Q @ QT
    T_cross = T_rem @ Q
    T_pp = T_rem - T_cross @ Q.T
    T_perp_norm2 = float((T_pp.square().sum() + 2.0 * T_cross.square().sum()).item())

    def fg(x_np: np.ndarray):
        w_t = torch.as_tensor(x_np.reshape(R, B, C), dtype=torch.float64, device=V_t.device)
        Y = torch.bmm(w_t.transpose(1, 2), C_A)  # (R, C, K)
        Y2 = Y.reshape(R * C, K)
        D_sub = Y2.T @ Y2 - T_sub
        e2_sq = float(D_sub.square().sum().item()) + T_perp_norm2
        e2 = math.sqrt(max(e2_sq, 1e-30))
        dY = ((2.0 / e2) * (Y2 @ D_sub)).reshape(R, C, K)
        gw = torch.bmm(C_A, dY.transpose(1, 2))
        return e2, gw.detach().cpu().numpy().ravel()

    res = minimize(
        fg,
        W_init.astype(np.float64).ravel(),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=maxiter, maxcor=50, ftol=1e-16, gtol=1e-11),
    )
    W_opt = res.x.reshape(R, B, C).copy()
    W_t = torch.as_tensor(W_opt, dtype=torch.float64, device=V_t.device)
    # Full D = H2 - T_pack
    Y_full = torch.bmm(W_t.transpose(1, 2), V_t)  # (R, C, M)
    Y_flat = Y_full.reshape(R * C, M)
    D_t = Y_flat.T @ Y_flat - T_pack_t
    e2_exact = math.sqrt(float(D_t.square().sum().item()))
    return e2_exact, W_opt, Y_full, D_t


def exact_discrete_sweep_gpu(
    words_np: np.ndarray,
    W_opt: np.ndarray,
    V_t: torch.Tensor,       # (R, B, M)
    Y_full: torch.Tensor,    # (R, C, M)
    D_t: torch.Tensor,       # (M, M)
    edges_np: np.ndarray,
    tr_i: torch.Tensor,
    tr_j: torch.Tensor,
    scale: torch.Tensor,
    allowed_batches: list[int],
    deltas: tuple[int, ...] = (-1, 1),
) -> list[tuple[float, int, int, int]]:
    """Return sorted list of (delta_e2_sq, row_two_idx, col_j, delta_step) for ALL exact improving moves."""
    R, B, C = W_opt.shape
    N = edges_np.shape[0] + 1
    M = D_t.shape[0]
    dev = V_t.device

    W_t = torch.as_tensor(W_opt, dtype=torch.float64, device=dev)  # (R, B, C)
    words_two = words_np[N:].copy()
    words_two_t = torch.as_tensor(words_two, dtype=torch.float64, device=dev)

    # Precompute Z_{r,l} = sum_c W_{r,l,c} Y_{r,c} -> (R, B, M)
    Z_t = torch.bmm(W_t, Y_full)              # (R, B, M)
    alpha_t = W_t.square().sum(dim=2).reshape(R * B)          # (RB,)
    z2_t = Z_t.square().sum(dim=2).reshape(R * B)             # (RB,)
    Z_flat = Z_t.reshape(R * B, M)                            # (RB, M)
    G_flat = Z_flat @ D_t                                     # (RB, M), exact Z @ D since D sym!
    V_flat = V_t.reshape(R * B, M)

    states = prefix_states_torch(words_two_t, edges_np)       # (75, RB, N)
    allowed_cols = sorted({5 * k + s for k in allowed_batches for s in range(5)})

    hits = []
    for j in allowed_cols:
        u_cands = candidate_u_for_col_torch(states[j], words_two_t, edges_np, j, deltas=deltas)  # (nd, RB, N)
        v_cands = pack_u_torch(u_cands, tr_i, tr_j, scale)                                       # (nd, RB, M)
        dv = v_cands - V_flat.unsqueeze(0)                                                       # (nd, RB, M)
        # Skip zero changes (dead words where state_before[p] == 0 and state_before[c] == 0? wait or linear)
        nd = len(deltas)
        dv_2d = dv.reshape(nd * R * B, M)
        qd = dv_2d @ D_t                                          # (nd*RB, M)
        s2 = (qd * dv_2d).sum(dim=1).reshape(nd, R * B)
        s1 = (dv * G_flat.unsqueeze(0)).sum(dim=2)
        c1 = (dv * Z_flat.unsqueeze(0)).sum(dim=2)
        d2 = dv.square().sum(dim=2)

        delta_e2_sq = (
            4.0 * s1
            + 2.0 * alpha_t[None, :] * s2
            + 2.0 * z2_t[None, :] * d2
            + 2.0 * c1.square()
            + 4.0 * alpha_t[None, :] * c1 * d2
            + (alpha_t.square())[None, :] * d2.square()
        )
        # Filter strictly negative!
        neg_mask = delta_e2_sq < -1e-12
        if torch.any(neg_mask):
            d_idx, rb_idx = torch.nonzero(neg_mask, as_tuple=True)
            vals = delta_e2_sq[d_idx, rb_idx].detach().cpu().numpy()
            d_arr = d_idx.detach().cpu().numpy()
            rb_arr = rb_idx.detach().cpu().numpy()
            for k_i in range(len(vals)):
                hits.append((float(vals[k_i]), int(rb_arr[k_i]), int(j), int(deltas[int(d_arr[k_i])])))

    hits.sort(key=lambda x: x[0])
    return hits


def refit_full_metrics(inputs, words_np, edges_np, W44, official_eval_fn):
    """Evaluate & quickly tighten H2_I (wB) + one_body if needed to check e1, E_gap, lambda_eff."""
    res0 = official_eval_fn(
        words_np, W44, np.zeros((W44.shape[0], W44.shape[2])), inputs.S, inputs.beta_1,
        inputs.ref, brot=7, tree_edges=edges_np, energy_upper=inputs.energy_upper,
    )
    # Try analytic/simple W_off optimization at fixed W44 using L-BFGS on (e1, E_gap, lam_eff)
    from scipy.optimize import least_squares
    from scoreinfra.dfthc_math import reconstruct_u_vectors, split_u_vectors, reconstruct_x, build_h1_prime
    from scipy.optimize import linear_sum_assignment

    u_all = reconstruct_u_vectors(words_np.astype(np.float64) / 64.0, edges_np)
    u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
    one_body, u_b_rho = split_u_vectors(u_all, W44)
    X_rho_c = reconstruct_x(u_b_rho, W44)
    X_rho_c = np.tril(X_rho_c) + np.swapaxes(np.tril(X_rho_c, k=-1), -1, -2)
    h1_thc = np.asarray(inputs.ref["oei"], dtype=np.float64) - 0.5 * np.einsum("prrq->pq", inputs.ref["tei"])
    N = inputs.num_orbitals
    S = np.asarray(inputs.S, dtype=np.float64)
    beta_1 = float(inputs.beta_1)
    electrons = int(inputs.ref["electrons"])
    ecore = float(inputs.ref["ecore"])
    h1_base = h1_thc - 0.5 * electrons * S + beta_1 * np.eye(N)
    # Copy-level H2_I check using aaronflouro W45_off padded/projected as init:
    W_off_0 = np.asarray(inputs.W, dtype=np.float64)[:, : W44.shape[2]].copy()
    Q_outer = np.einsum("jp,jq->jpq", one_body, one_body)

    def eval_Woff(W_off_flat):
        W_off = W_off_flat.reshape(W44.shape[0], W44.shape[2])
        h1p = h1_base - np.einsum("rc,rcpq->pq", W_off, X_rho_c, optimize=True)
        h1p = 0.5 * (h1p + h1p.T)
        evals, V = np.linalg.eigh(h1p)
        qi, ii = linear_sum_assignment(-np.abs(one_body @ V))
        p = np.empty(N, dtype=np.int64)
        p[ii] = qi
        Qm = Q_outer[p]
        h1_q = np.tensordot(evals, Qm, axes=([0], [0]))
        diff1 = h1_q - h1p
        e1 = math.sqrt(float(np.sum(diff1 * diff1)))
        abs_ev = np.abs(evals)
        lam_h1 = float(np.sum(abs_ev))
        e_sos = ecore - electrons * beta_1 - (lam_h1 - float(np.sum(evals))) - 0.5 * float(np.sum(W_off * W_off))
        E_gap = float(inputs.energy_upper - e_sos)
        # Grad w.r.t. W_off:
        d_ev_e1 = 2.0 * np.einsum("pq,ipq->i", diff1, Qm)
        G_e1 = (1.0 / max(2.0 * e1, 1e-18)) * (-2.0 * diff1 + (V * d_ev_e1[None, :]) @ V.T)
        g_e1 = -np.einsum("rcpq,pq->rc", X_rho_c, G_e1)
        G_lam1 = (V * np.sign(evals)[None, :]) @ V.T
        G_eg = G_lam1 - np.eye(N)
        g_eg = np.einsum("rcpq,pq->rc", X_rho_c, G_eg) + W_off
        wB = W_off + np.sum(W44, axis=1)
        s_rc = np.sum(np.abs(W44), axis=1) + np.abs(wB)
        # Penalty for e1 > 0.019995, E_gap < 3.914900, and smooth lambda objective!
        loss = 0.25 * float(np.sum(s_rc * s_rc)) + 1e5 * max(e1 - 0.019995, 0.0) ** 2 + 1e3 * max(3.914900 - E_gap, 0.0) ** 2
        g_lam2 = 0.5 * s_rc * np.sign(wB)
        grad = g_lam2 + (2e5 * max(e1 - 0.019995, 0.0)) * g_e1 + (2e3 * max(3.914900 - E_gap, 0.0)) * (-g_eg)
        return loss, grad.ravel()

    r_off = minimize(eval_Woff, W_off_0.ravel(), method="L-BFGS-B", jac=True, options=dict(maxiter=200))
    W_off_opt = r_off.x.reshape(W44.shape[0], W44.shape[2])
    H2_I_opt = W_off_opt + np.sum(W44, axis=1)
    res_fin = official_eval_fn(
        words_np, W44, H2_I_opt, inputs.S, inputs.beta_1,
        inputs.ref, brot=7, tree_edges=edges_np, energy_upper=inputs.energy_upper,
    )
    return res_fin, W_off_opt, H2_I_opt


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(WORK))
    from scoreinfra.reference import (
        UPPER_ENERGY, ORBITALS, check_fcidump, load_factorization, load_fixed_shifts, load_reference
    )
    from scoreinfra.dfthc_math import evaluate_dfthc_angle_words, symmetric_from_lower
    from types import SimpleNamespace

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""), flush=True)

    npz_path = WORK / "submission.npz"
    params = load_factorization(npz_path)
    params.update(load_fixed_shifts(WORK / "FeMoCo76o113e.fixed_shifts.npz"))
    ref = load_reference(check_fcidump(WORK / "FeMoCo76o113e.fcidump"))
    w0 = np.asarray(params["W"], dtype=np.float64)
    W0_off = np.asarray(params["H2_I"], dtype=np.float64) - np.sum(w0, axis=1)
    S0 = np.asarray(symmetric_from_lower(params["Hsym_lower"], ORBITALS), dtype=np.float64)
    beta_1 = float(params["H1_I"]) - 0.5 * float(np.trace(S0))
    inputs = SimpleNamespace(
        ref=ref, w=w0, W=W0_off, S=S0, beta_1=beta_1,
        energy_upper=UPPER_ENERGY, num_orbitals=ORBITALS,
    )
    with np.load(npz_path, allow_pickle=False) as z:
        arr = {k: z[k].copy() for k in z.files}

    W45 = arr["W"].astype(np.float64)
    H2_I_45 = arr["H2_I"].astype(np.float64)
    words0 = arr["angle_words"].copy()
    edges = arr["tree_edges"].copy()
    R, B, C45 = W45.shape
    N = inputs.num_orbitals
    M = N * (N + 1) // 2

    # Pack T_eff on GPU
    tr_i_np, tr_j_np = np.tril_indices(N)
    scale_np = np.where(tr_i_np == tr_j_np, 1.0, math.sqrt(2.0))
    S = np.asarray(inputs.S, dtype=np.float64)
    tei = np.asarray(inputs.ref["tei"], dtype=np.float64)
    T_eff = tei.copy()
    diag = np.arange(N)
    T_eff[:, :, diag, diag] += 0.5 * S[:, :, None]
    T_eff[diag, diag, :, :] += 0.5 * S[None, :, :]
    T_pack_np = T_eff[tr_i_np, tr_j_np][:, tr_i_np, tr_j_np] * (scale_np[:, None] * scale_np[None, :])
    T_pack_np = 0.5 * (T_pack_np + T_pack_np.T)
    del tei, T_eff

    T_pack_t = torch.as_tensor(T_pack_np, dtype=torch.float64, device=dev)
    tr_i_t = torch.as_tensor(tr_i_np, dtype=torch.long, device=dev)
    tr_j_t = torch.as_tensor(tr_j_np, dtype=torch.long, device=dev)
    scale_t = torch.as_tensor(scale_np, dtype=torch.float64, device=dev)

    # Verification #1: GPU C=45 e2 exact match vs official verifier (< 1e-13)
    off45 = evaluate_dfthc_angle_words(
        words0, W45, H2_I_45, inputs.S, inputs.beta_1,
        inputs.ref, brot=7, tree_edges=edges, energy_upper=inputs.energy_upper,
    )
    words_t0 = torch.as_tensor(words0.astype(np.float64), dtype=torch.float64, device=dev)
    u_all_t = reconstruct_all_u_torch(words_t0, edges)
    V_t0 = pack_u_torch(u_all_t[N:].reshape(R, B, N), tr_i_t, tr_j_t, scale_t)
    W45_t = torch.as_tensor(W45, dtype=torch.float64, device=dev)
    Y45 = torch.bmm(W45_t.transpose(1, 2), V_t0).reshape(R * C45, M)
    e2_gpu45 = math.sqrt(float((Y45.T @ Y45 - T_pack_t).square().sum().item()))
    err_diff = abs(e2_gpu45 - float(off45["error_2"]))
    print(f"[CHECK C=45] official e2={off45['error_2']:.15f}, gpu e2={e2_gpu45:.15f}, diff={err_diff:.3e}", flush=True)
    assert err_diff < 1e-12, f"GPU C=45 e2 mismatch: {err_diff}"

    # Initialize C=44 via per-block SVD
    W44_svd = np.empty((R, B, C45 - 1), dtype=np.float64)
    for r in range(R):
        U_s, S_s, _ = np.linalg.svd(W45[r], full_matrices=False)
        W44_svd[r] = U_s[:, : C45 - 1] * S_s[: C45 - 1][None, :]

    e2_cur, W_cur, Y_cur, D_cur = optimize_w_gpu(W44_svd, V_t0, T_pack_t, maxiter=1200)
    print(f"[INIT C=44] fixed-words min e2 = {e2_cur:.10f} ({time.time()-t0:.1f}s)", flush=True)

    # Check exactness of rank-2 formula on 5 test moves
    test_hits = exact_discrete_sweep_gpu(words0, W_cur, V_t0, Y_cur, D_cur, edges, tr_i_t, tr_j_t, scale_t, [0])
    if test_hits:
        for de2sq, rb, j, stp in test_hits[:5]:
            wt = words0.copy()
            wt[N + rb, j] = (int(wt[N + rb, j]) + stp) % 128
            ut = reconstruct_all_u_torch(torch.as_tensor(wt.astype(np.float64), dtype=torch.float64, device=dev), edges)
            Vt = pack_u_torch(ut[N:].reshape(R, B, N), tr_i_t, tr_j_t, scale_t)
            Wt = torch.as_tensor(W_cur, dtype=torch.float64, device=dev)
            Yt = torch.bmm(Wt.transpose(1, 2), Vt).reshape(R * (C45 - 1), M)
            e2_new = math.sqrt(float((Yt.T @ Yt - T_pack_t).square().sum().item()))
            pred_new = math.sqrt(max(e2_cur ** 2 + de2sq, 0.0))
            assert abs(e2_new - pred_new) < 1e-12, f"Rank-2 formula mismatch: {e2_new} vs {pred_new}"
        print(f"[CHECK RANK-2 FORMULA] 5 exact matches verified (< 1e-12)! Best single k=0 delta_e2_sq={test_hits[0][0]:.3e}", flush=True)

    best_global = dict(e2=e2_cur, words=words0.copy(), W=W_cur.copy(), stage="init")
    stages_log = []

    def run_stage(stage_name: str, allowed_batches: list[int], budget_s: float, stop_e2: float, init_state):
        nonlocal best_global
        st0 = time.time()
        words_s = init_state["words"].copy()
        W_s = init_state["W"].copy()
        u_s = reconstruct_all_u_torch(torch.as_tensor(words_s.astype(np.float64), dtype=torch.float64, device=dev), edges)
        V_s = pack_u_torch(u_s[N:].reshape(R, B, N), tr_i_t, tr_j_t, scale_t)
        e2_s, W_s, Y_s, D_s = optimize_w_gpu(W_s, V_s, T_pack_t, maxiter=500)
        best_s = dict(e2=e2_s, words=words_s.copy(), W=W_s.copy(), stage=stage_name)
        print(f"\n=== {stage_name} (batches={allowed_batches}, budget={budget_s:.0f}s) start e2={e2_s:.8f} ===", flush=True)

        rnd = 0
        while time.time() - st0 < budget_s and e2_s > stop_e2:
            rnd += 1
            hits = exact_discrete_sweep_gpu(words_s, W_s, V_s, Y_s, D_s, edges, tr_i_t, tr_j_t, scale_t, allowed_batches, deltas=(-1, 1))
            if not hits:
                # Also try +-2 moves when +-1 stalls!
                hits = exact_discrete_sweep_gpu(words_s, W_s, V_s, Y_s, D_s, edges, tr_i_t, tr_j_t, scale_t, allowed_batches, deltas=(-2, 2))
            if not hits:
                print(f"  [{stage_name} rnd={rnd}] NO improving discrete moves! Breaking.", flush=True)
                break

            # Select non-overlapping moves across rows rb (at most 1 col per row rb so moves mostly add cleanly!)
            disjoint = []
            used_rb = set()
            for de2sq, rb, j, stp in hits:
                if rb not in used_rb:
                    disjoint.append((de2sq, rb, j, stp))
                    used_rb.add(rb)
            # Also allow top all moves (not just 1 per rb) as a fallback candidate
            batch_tried = []
            for k_sz in (256, 128, 64, 32, 16, 8, 1):
                for src_list, tag in ((disjoint, "disj"), (hits, "any")):
                    if len(src_list) < k_sz and k_sz > 1:
                        cand_list = src_list
                    else:
                        cand_list = src_list[:k_sz]
                    if not cand_list:
                        continue
                    w_cand = words_s.copy()
                    for _, rb, j, stp in cand_list:
                        w_cand[N + rb, j] = (int(w_cand[N + rb, j]) + stp) % 128
                    uc = reconstruct_all_u_torch(torch.as_tensor(w_cand.astype(np.float64), dtype=torch.float64, device=dev), edges)
                    Vc = pack_u_torch(uc[N:].reshape(R, B, N), tr_i_t, tr_j_t, scale_t)
                    W_t = torch.as_tensor(W_s, dtype=torch.float64, device=dev)
                    Yc = torch.bmm(W_t.transpose(1, 2), Vc).reshape(R * (C45 - 1), M)
                    e2_try = math.sqrt(float((Yc.T @ Yc - T_pack_t).square().sum().item()))
                    if e2_try < e2_s - 1e-12:
                        batch_tried.append((e2_try, len(cand_list), tag, w_cand, Vc))
                if batch_tried:
                    break

            if not batch_tried:
                # Try single best move guaranteed!
                _, rb, j, stp = hits[0]
                w_cand = words_s.copy()
                w_cand[N + rb, j] = (int(w_cand[N + rb, j]) + stp) % 128
                uc = reconstruct_all_u_torch(torch.as_tensor(w_cand.astype(np.float64), dtype=torch.float64, device=dev), edges)
                Vc = pack_u_torch(uc[N:].reshape(R, B, N), tr_i_t, tr_j_t, scale_t)
                e2_try = math.sqrt(float((torch.bmm(torch.as_tensor(W_s, dtype=torch.float64, device=dev).transpose(1, 2), Vc).reshape(R * (C45 - 1), M).T @ torch.bmm(torch.as_tensor(W_s, dtype=torch.float64, device=dev).transpose(1, 2), Vc).reshape(R * (C45 - 1), M) - T_pack_t).square().sum().item()))
                if e2_try < e2_s:
                    batch_tried.append((e2_try, 1, "top1", w_cand, Vc))

            if not batch_tried:
                print(f"  [{stage_name} rnd={rnd}] Exact re-eval did not improve. Stopping.", flush=True)
                break

            batch_tried.sort(key=lambda x: x[0])
            e2_after_w, cnt_applied, tag, words_s, V_s = batch_tried[0]
            # Re-fit W44 on GPU!
            e2_s, W_s, Y_s, D_s = optimize_w_gpu(W_s, V_s, T_pack_t, maxiter=250)
            n_chg = int((words_s != words0).sum())
            if e2_s < best_s["e2"]:
                best_s = dict(e2=e2_s, words=words_s.copy(), W=W_s.copy(), stage=stage_name)
            if e2_s < best_global["e2"]:
                best_global = dict(e2=e2_s, words=words_s.copy(), W=W_s.copy(), stage=stage_name)
            if rnd <= 5 or rnd % 3 == 0 or e2_s <= 0.020000:
                print(
                    f"  [{stage_name} rnd={rnd:3d} t={time.time()-st0:5.1f}s] hits={len(hits):5d} "
                    f"applied={cnt_applied:3d}({tag}) -> e2={e2_s:.8f} (changed={n_chg})",
                    flush=True,
                )

        # Final thorough L-BFGS polish on best_s
        u_b = reconstruct_all_u_torch(torch.as_tensor(best_s["words"].astype(np.float64), dtype=torch.float64, device=dev), edges)
        V_b = pack_u_torch(u_b[N:].reshape(R, B, N), tr_i_t, tr_j_t, scale_t)
        e2_pol, W_pol, _, _ = optimize_w_gpu(best_s["W"], V_b, T_pack_t, maxiter=1500)
        best_s["e2"] = e2_pol
        best_s["W"] = W_pol
        if e2_pol < best_global["e2"]:
            best_global = dict(e2=e2_pol, words=best_s["words"].copy(), W=W_pol.copy(), stage=stage_name)
        n_chg = int((best_s["words"] != words0).sum())
        per_k = [int((best_s["words"][:, 5*k:5*k+5] != words0[:, 5*k:5*k+5]).sum()) for k in range(15)]
        print(f"=== {stage_name} FINISHED: polished e2={e2_pol:.8f}, total_changed={n_chg}, per_k={per_k} ===", flush=True)
        stages_log.append(dict(stage=stage_name, e2=e2_pol, n_changed=n_chg, per_k=per_k, elapsed_s=round(time.time()-st0, 1)))
        return best_s

    # Stage 1a: k=0 only (1 loader!)
    s1a = run_stage("stage1a_k0", [0], budget_s=360.0, stop_e2=0.019970, init_state=best_global)
    # Stage 1b: k in {0, 1} (2 loaders!)
    s1b = run_stage("stage1b_k0_1", [0, 1], budget_s=420.0, stop_e2=0.019970, init_state=s1a)
    # Stage 2: All 15 batches (starting from s1b AND if still > 0.019995, try fresh from init)
    s2 = run_stage("stage2_all15_from_s1b", list(range(15)), budget_s=1300.0, stop_e2=0.019940, init_state=s1b)

    # Check if best_global passed e2 <= 0.020000 and evaluate full official metrics + H2_I refit!
    final_W = best_global["W"]
    final_words = best_global["words"]
    summary = dict(
        init_e2=e2_cur,
        best_e2=best_global["e2"],
        best_stage=best_global["stage"],
        best_n_changed=int((final_words != words0).sum()),
        best_per_k=[int((final_words[:, 5*k:5*k+5] != words0[:, 5*k:5*k+5]).sum()) for k in range(15)],
        stages=stages_log,
        elapsed_s=round(time.time() - t0, 1),
    )

    if best_global["e2"] <= 0.02010:
        res_fin, W_off_opt, H2_I_opt = refit_full_metrics(inputs, final_words, edges, final_W, evaluate_dfthc_angle_words)
        summary["full_metrics"] = res_fin
        print(f"[FULL METRICS] {json.dumps(res_fin, indent=2)}", flush=True)
        if best_global["e2"] <= 0.020000:
            out_arr = dict(arr)
            out_arr["W"] = final_W
            out_arr["H2_I"] = H2_I_opt
            out_arr["angle_words"] = final_words
            np.savez(OUT / "c44_best_submission.npz", **out_arr)
            np.save(OUT / "c44_best_words.npy", final_words)
            print("SAVED c44_best_submission.npz (e2 <= 0.020000)!", flush=True)

    (OUT / "c44_discrete_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"ALL DONE in {time.time()-t0:.1f}s | best_e2={best_global['e2']:.8f}", flush=True)


if __name__ == "__main__":
    main()

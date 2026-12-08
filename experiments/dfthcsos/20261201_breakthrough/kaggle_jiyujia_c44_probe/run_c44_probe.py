#!/usr/bin/env python3
"""Attack 3 on c2b92683 (C=45 -> C=44, -81 T = +0.07072 GM):
1. Start from exact SVD-truncated (9, 127, 44) of c2b92683 W (not naive column drop!) and find true min e2 at fixed words.
2. Also check min (e2^2 + alpha * e1^2) at C=44 to see exact joint error floor at fixed words.
3. Compute exact gradient d(e2)/d(angle_words[1219, 75]) via autograd/backprop through Givens tree,
   and test discrete +-1..+-8 word moves (globally, per-batch k=0..14, and best 1-2 batches) to see
   if moving small sets of live words drops min_e2(C=44) strictly below 0.02000!
"""
import glob
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

OUT = Path("/kaggle/working")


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


def build_subspace(inputs, words, edges):
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors, split_u_vectors
    theta_over_pi = words.astype(np.float64) / 64.0
    u_all = reconstruct_u_vectors(theta_over_pi, edges)
    u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
    one_body, u_b_rho = split_u_vectors(u_all, inputs.w)
    u_b_rho = u_b_rho / np.linalg.norm(u_b_rho, ord=2, axis=2, keepdims=True)

    R, B, _ = inputs.w.shape
    N = inputs.num_orbitals
    M = N * (N + 1) // 2
    tril_i, tril_j = np.tril_indices(N)
    pack_scale = np.where(tril_i == tril_j, 1.0, np.sqrt(2.0))
    S = np.asarray(inputs.S, dtype=np.float64)
    tei = np.asarray(inputs.ref["tei"], dtype=np.float64)
    T_eff = tei.copy()
    diag = np.arange(N)
    T_eff[:, :, diag, diag] += 0.5 * S[:, :, None]
    T_eff[diag, diag, :, :] += 0.5 * S[None, :, :]
    T_pack = T_eff[tril_i, tril_j][:, tril_i, tril_j] * (pack_scale[:, None] * pack_scale[None, :])
    del T_eff, tei

    A_pack = (u_b_rho[:, :, tril_i] * u_b_rho[:, :, tril_j]) * pack_scale[None, None, :]
    A_2d = A_pack.reshape(R * B, M)
    Q, R_qr = np.linalg.qr(A_2d.T, mode="reduced")
    K = Q.shape[1]
    C_A = np.ascontiguousarray(R_qr.T.reshape(R, B, K))
    QT = Q.T @ T_pack
    T_sub = 0.5 * (QT @ Q + (QT @ Q).T)
    T_rem = T_pack - Q @ QT
    T_cross = T_rem @ Q
    T_pp = T_rem - T_cross @ Q.T
    T_perp_norm2 = float(np.sum(T_pp * T_pp) + 2.0 * np.sum(T_cross * T_cross))
    return K, C_A, T_sub, T_perp_norm2


def optimize_w44_e2(w_init, C_A, T_sub, T_perp_norm2, maxiter=1200):
    R, B, C = w_init.shape
    K = C_A.shape[2]

    def fg(x):
        w = x.reshape(R, B, C)
        Y = np.empty((R, C, K), dtype=np.float64)
        for r in range(R):
            Y[r] = w[r].T @ C_A[r]
        Y2 = Y.reshape(R * C, K)
        D_sub = Y2.T @ Y2 - T_sub
        e2 = float(np.sqrt(max(float(np.sum(D_sub * D_sub)) + T_perp_norm2, 1e-30)))
        dY = ((2.0 / e2) * (Y2 @ D_sub)).reshape(R, C, K)
        gw = np.empty_like(w)
        for r in range(R):
            gw[r] = C_A[r] @ dY[r].T
        return e2, gw.ravel()

    res = minimize(fg, w_init.ravel(), method="L-BFGS-B", jac=True, options=dict(maxiter=maxiter, maxcor=60, ftol=1e-16, gtol=1e-12))
    return float(res.fun), res.x.reshape(R, B, C), int(res.nit)


def main():
    t0 = time.time()
    comp = find_comp_dir()
    sys.path[:0] = [str(comp / "kickmix"), str(comp / "verifiers")]
    import dfthcsos.verify as V

    base_dir = OUT / "c2b92683_base"
    base_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(find_goodpjw_zip(), "r") as zz:
        for n in zz.namelist():
            if n.startswith("dfthcsos/"):
                (base_dir / n.split("/", 1)[1]).write_bytes(zz.read(n))

    inputs = V.load_inputs(base_dir / "submission.npz")
    with np.load(base_dir / "submission.npz", allow_pickle=False) as z:
        arr = {k: z[k].copy() for k in z.files}

    W45 = arr["W"].astype(np.float64)  # (9, 127, 45)
    R, B, C = W45.shape
    words = arr["angle_words"].copy()
    edges = arr["tree_edges"].copy()

    # Step 1: SVD truncation of W45 per block r -> top 44 singular directions!
    W44_svd = np.empty((R, B, C - 1), dtype=np.float64)
    svals_min = []
    for r in range(R):
        U_s, S_s, _ = np.linalg.svd(W45[r], full_matrices=False)
        W44_svd[r] = U_s[:, : C - 1] * S_s[: C - 1][None, :]
        svals_min.append(float(S_s[-1]))
    print(f"W45 per-block smallest singular value s45: {[round(s, 5) for s in svals_min]}", flush=True)

    K, C_A, T_sub, T_perp_norm2 = build_subspace(inputs, words, edges)
    # Initial e2 of W44_svd
    Y0 = np.array([W44_svd[r].T @ C_A[r] for r in range(R)]).reshape(R * (C - 1), K)
    D0 = Y0.T @ Y0 - T_sub
    e2_svd0 = float(np.sqrt(np.sum(D0 * D0) + T_perp_norm2))
    print(f"W44_svd init e2 = {e2_svd0:.8f} (T_perp = {np.sqrt(T_perp_norm2):.8f})", flush=True)

    e2_44, W44_opt, nit = optimize_w44_e2(W44_svd, C_A, T_sub, T_perp_norm2, maxiter=1500)
    print(f"FIXED-WORDS TRUE min_e2(C=44) after {nit} L-BFGS-B iters ({time.time()-t0:.1f}s): {e2_44:.8f} (need <= 0.02000000)", flush=True)

    # Step 2: Check exact sensitivity d(e2)/d(angle_words) via PyTorch autograd through Givens tree!
    torch.set_num_threads(4)
    N = inputs.num_orbitals
    S_t = torch.as_tensor(inputs.S, dtype=torch.float64)
    tei = np.asarray(inputs.ref["tei"], dtype=np.float64)
    T_eff = tei.copy()
    diag = np.arange(N)
    T_eff[:, :, diag, diag] += 0.5 * np.asarray(inputs.S, dtype=np.float64)[:, :, None]
    T_eff[diag, diag, :, :] += 0.5 * np.asarray(inputs.S, dtype=np.float64)[None, :, :]
    T_eff_t = torch.as_tensor(T_eff, dtype=torch.float64)
    del tei, T_eff

    W44_t = torch.as_tensor(W44_opt, dtype=torch.float64)
    # Recompute exact M = sum_{r,c} W_rc u_rc u_rc^T? Even cleaner: compute exact e2(theta, W44_opt) directly via packed tril!
    tr_i, tr_j = np.tril_indices(N)
    mult = torch.as_tensor(np.where(tr_i == tr_j, 1.0, 2.0), dtype=torch.float64)
    sqm = torch.sqrt(mult)
    T_pack_t = torch.as_tensor(T_eff_t.numpy()[tr_i, tr_j][:, tr_i, tr_j], dtype=torch.float64) * (sqm[:, None] * sqm[None, :])
    T_pack_t = 0.5 * (T_pack_t + T_pack_t.T)

    words_t = torch.tensor(words.astype(np.float64), dtype=torch.float64, requires_grad=True)
    ang = np.pi * words_t / 64.0
    vec = torch.zeros((words.shape[0], N), dtype=torch.float64)
    vec[:, 0] = 1.0
    for t_idx, (p, c) in enumerate(edges):
        pv, cv = vec[:, p].clone(), vec[:, c].clone()
        co, si = torch.cos(ang[:, t_idx]), torch.sin(ang[:, t_idx])
        vec_new = vec.clone()
        vec_new[:, p] = co * pv - si * cv
        vec_new[:, c] = si * pv + co * cv
        vec = vec_new
    u_brho = vec[N:].reshape(R, B, N)
    u_brho = u_brho / torch.linalg.norm(u_brho, dim=2, keepdim=True)
    # V: (R*B, M)
    V_t = (u_brho[:, :, tr_i] * u_brho[:, :, tr_j] * sqm).reshape(R, B, -1)
    # P_r = W_r @ W_r^T (127 x 127) -> H2_pack = sum_r V_r^T @ P_r @ V_r
    H2_pack = torch.zeros_like(T_pack_t)
    for r in range(R):
        Wr = W44_t[r]
        Pr = Wr @ Wr.T
        H2_pack = H2_pack + V_t[r].T @ (Pr @ V_t[r])
    e2_chk = torch.linalg.norm(H2_pack - T_pack_t)
    g_words = torch.autograd.grad(e2_chk, words_t)[0].detach().numpy()
    print(f"Autograd check e2={float(e2_chk):.8f} (diff={abs(float(e2_chk)-e2_44):.2e}), max |d_e2/d_word|={np.max(np.abs(g_words)):.6e}", flush=True)

    # Also compute per-batch sensitivity (if we allow changing words ONLY in batch k, how much linear d_e2 can +-1..+-4 step produce?)
    AMP = np.zeros((words.shape[0], 75), dtype=np.float64)
    v_np = np.zeros((words.shape[0], N), dtype=np.float64)
    v_np[:, 0] = 1.0
    for r, (p, c) in enumerate(edges):
        AMP[:, r] = np.abs(v_np[:, p])
        th = np.pi * words[:, r] / 64.0
        pv, cv = v_np[:, p].copy(), v_np[:, c].copy()
        v_np[:, p] = np.cos(th) * pv - np.sin(th) * cv
        v_np[:, c] = np.sin(th) * pv + np.cos(th) * cv

    # Mask: only rows >= N (since one-body rows 0..N-1 don't affect u_brho? Wait: verify if g_words[:N] is zero!)
    print(f"  max |g_words[:N]|={np.max(np.abs(g_words[:N])):.3e}, max |g_words[AMP<1e-9]|={np.max(np.abs(g_words[AMP<1e-9])):.3e}", flush=True)

    batch_scores = []
    for k in range(15):
        gk = g_words[:, 5 * k : 5 * k + 5]
        # Sum of |gk| gives max linear decrease per +-1 step on every live word in batch k
        l1_k = float(np.sum(np.abs(gk)))
        top20 = float(np.sum(np.sort(np.abs(gk).ravel())[-20:]))
        batch_scores.append((k, l1_k, top20))
    batch_scores.sort(key=lambda x: -x[1])
    print("\n=== Per-Batch Linear Sensitivity |d(e2)/d(word)| (1-unit step potential) ===", flush=True)
    for k, l1_k, top20 in batch_scores:
        print(f"  batch k={k:2d}: sum|g|={l1_k:.6f}  top20_sum|g|={top20:.6f}", flush=True)

    # Test top discrete word updates on ALL batches vs top-2 batches + re-optimize W44!
    top2_k = [batch_scores[0][0], batch_scores[1][0]]
    tests = []
    for name, mask_k in [
        (f"top1_k{batch_scores[0][0]}", [batch_scores[0][0]]),
        (f"top2_k{top2_k[0]}_{top2_k[1]}", top2_k),
        ("all_15_batches", list(range(15))),
    ]:
        for top_n in (20, 60, 200):
            if name != "all_15_batches" and top_n > 100:
                continue
            w_cand = words.copy()
            g_sub = np.zeros_like(g_words)
            for kk in mask_k:
                g_sub[:, 5 * kk : 5 * kk + 5] = g_words[:, 5 * kk : 5 * kk + 5]
            flat_idx = np.argsort(np.abs(g_sub).ravel())[::-1][:top_n]
            for idx_f in flat_idx:
                r_i, c_i = divmod(int(idx_f), 75)
                step = -1 if g_sub[r_i, c_i] > 0 else 1
                w_cand[r_i, c_i] = (int(w_cand[r_i, c_i]) + step) % 128
            _, C_A_n, T_sub_n, T_perp_n = build_subspace(inputs, w_cand, edges)
            e2_n, _, _ = optimize_w44_e2(W44_opt, C_A_n, T_sub_n, T_perp_n, maxiter=500)
            print(f"  Test [{name:16s} top_n={top_n:3d}]: min_e2(C=44)={e2_n:.8f} (delta={e2_n-e2_44:+.6e}, T_perp={np.sqrt(T_perp_n):.6f})", flush=True)
            tests.append(dict(name=name, top_n=top_n, e2=e2_n, T_perp=float(np.sqrt(T_perp_n))))

    # Also test continuous relaxation of U (angles) + W44 simultaneously (just to find TRUE theoretical floor of C=44 with 7-bit quant!)
    words_cont = torch.tensor(words.astype(np.float64), dtype=torch.float64, requires_grad=True)
    W44_cont = torch.tensor(W44_opt, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([dict(params=[W44_cont], lr=1e-3), dict(params=[words_cont], lr=0.05)])
    for step_i in range(150):
        opt.zero_grad()
        ang_c = np.pi * words_cont / 64.0
        vc = torch.zeros((words.shape[0], N), dtype=torch.float64)
        vc[:, 0] = 1.0
        for t_idx, (p, c) in enumerate(edges):
            pv, cv = vc[:, p].clone(), vc[:, c].clone()
            co, si = torch.cos(ang_c[:, t_idx]), torch.sin(ang_c[:, t_idx])
            vn = vc.clone()
            vn[:, p] = co * pv - si * cv
            vn[:, c] = si * pv + co * cv
            vc = vn
        ub = vc[N:].reshape(R, B, N)
        ub = ub / torch.linalg.norm(ub, dim=2, keepdim=True)
        Vt = (ub[:, :, tr_i] * ub[:, :, tr_j] * sqm).reshape(R, B, -1)
        H2p = torch.zeros_like(T_pack_t)
        for r in range(R):
            Pr = W44_cont[r] @ W44_cont[r].T
            H2p = H2p + Vt[r].T @ (Pr @ Vt[r])
        loss = torch.linalg.norm(H2p - T_pack_t)
        loss.backward()
        opt.step()
        if step_i in (0, 29, 59, 99, 149):
            print(f"  Joint Adam step={step_i:3d}: cont_e2={float(loss):.8f} max|d_word|={float((words_cont.detach()-torch.as_tensor(words)).abs().max()):.3f}", flush=True)

    # Quantize words_cont to nearest integer and optimize W44!
    w_quant = np.rint(words_cont.detach().numpy()).astype(np.int64) % 128
    n_changed = int(np.sum(w_quant != words))
    _, C_Aq, T_subq, T_perpq = build_subspace(inputs, w_quant, edges)
    e2_q, _, _ = optimize_w44_e2(W44_cont.detach().numpy(), C_Aq, T_subq, T_perpq, maxiter=800)
    print(f"  QUANTIZED Joint-U C=44 (changed {n_changed} words): min_e2={e2_q:.8f} (T_perp={np.sqrt(T_perpq):.6f})", flush=True)

    (OUT / "c44_probe_summary.json").write_text(json.dumps(dict(
        fixed_min_e2_c44=e2_44,
        batch_scores=batch_scores,
        tests=tests,
        quant_changed_words=n_changed,
        quant_e2=e2_q,
        quant_T_perp=float(np.sqrt(T_perpq)),
    ), indent=2))


if __name__ == "__main__":
    main()

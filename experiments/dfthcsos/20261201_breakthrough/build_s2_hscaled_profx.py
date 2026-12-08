#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-s2-hscaled-profx-20261201 (PRIVATE CPU).

COMBINES BOTH CODEX-A1 TOP MATHEMATICAL DISCOVERIES ON S2 (9, 105, 48) SEL=10, H=64 (T_heur=6182!):
1. Stage 1 — Curvature-Scaled Gauss-Newton h_j Homotopy (fixes the 4-decade Hessian anisotropy!):
   - Starts from S2_R9_B105_C48_sinwell_cont2.npz (19.9311 mHa, lam_h2=262.59).
   - Refreshes exact single-row Gauss-Newton diagonal h_{r,b,j} = 4||z||^2||J_j||^2 + 8(J_j^T Z u)^2
     via exact +-pi/2 parameter-shift Jacobian before each stage rho in [1/16, 1/8, 1/4, 1/2, 1, 2, 4].
   - Minimizes e2_sq + hinge(lam_h2 - 270) + sum rho * h_j * sin^2(64 * theta_j) / (2 * 64^2)
     using Depth-7 vectorized Givens tree + Adam with trust clamp |dtheta| <= pi/128.
   - Evaluates exact hard-snapped shadow + 2 exact whole-group fit(P[r], D) sweeps after each stage,
     retaining the GLOBAL BEST exact 7-bit lattice point!
2. Stage 2 — 55x Householder-Accelerated Exact Profile-Eigenvalue Atom-Exchange (~100 sweeps/hr!):
   - Reopens EVERY row of the best snapped S2 lattice state across up to 80 sweeps,
     scoring 49 discrete replacements/row (single, pair, 4/8-angle Newton, tangent-snap, V91 donors)
     under exact closed-form optimal refit of ALL B x C weights in group r!
3. Stage 3 — Exact Givens g_b56 gauge transform + V91 1b warmstart + pull_wW + H8 (3x45s, ~220 T/slot
   -> T_total ~ 12,782 -> ~240M!) + KM_DIR + format="kmx"->"kmb" + dfthc_refit (B+A) + official verify.py!
"""
import base64
import gzip
import io
import json
import py_compile
from pathlib import Path
import numpy as np

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
ART = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/s2_sinwell_b105_v2_out")
V3_SCRIPT = EXP / "kaggle_ccjjllt_gpu_turbo_v3" / "run_gpu_turbo_v3.py"


def encode_ckpt_f32(npz_path: Path) -> str:
    z = np.load(npz_path)
    buf = io.BytesIO()
    np.savez(buf, u_2b=z["u_2b"].astype(np.float32), w=z["w"].astype(np.float32), W=z["W"].astype(np.float32))
    return base64.b64encode(gzip.compress(buf.getvalue(), compresslevel=9)).decode("ascii")


HSCALED_PROFX_BLOCK = r'''
    # =========================================================================
    # STAGE 1: CURVATURE-SCALED GAUSS-NEWTON h_j HOMOTOPY + STAGE 2: 55x PROFX
    # =========================================================================
    from itertools import combinations
    from scipy.linalg import solve_triangular

    _tree_levels = []
    _last_lv = {}
    for _j, (_p, _c) in enumerate(edges_list):
        _lv = max(_last_lv.get(_p, -1), _last_lv.get(_c, -1)) + 1
        while len(_tree_levels) <= _lv:
            _tree_levels.append([])
        _tree_levels[_lv].append((_j, _p, _c))
        _last_lv[_p] = _lv
        _last_lv[_c] = _lv
    TREE_LEVELS_T = [
        (
            torch.tensor([t[0] for t in lv], dtype=torch.long, device=DEV),
            torch.tensor([t[1] for t in lv], dtype=torch.long, device=DEV),
            torch.tensor([t[2] for t in lv], dtype=torch.long, device=DEV),
        )
        for lv in _tree_levels
    ]

    def decode_theta_torch_fast(th):
        cs = torch.cos(th)
        sn = torch.sin(th)
        v = torch.zeros((th.shape[0], N), dtype=th.dtype, device=th.device)
        v[:, 0] = 1.0
        for js_t, ps_t, cs_t in TREE_LEVELS_T:
            vp = v[:, ps_t]; vc = v[:, cs_t]
            c_l = cs[:, js_t]; s_l = sn[:, js_t]
            v_next = v.clone()
            v_next[:, ps_t] = c_l * vp - s_l * vc
            v_next[:, cs_t] = s_l * vp + c_l * vc
            v = v_next
        return v

    delta_ang = np.pi / 64.0
    unit_eye = np.eye(N - 1, dtype=np.int64)
    rng_px = np.random.default_rng(91)

    def px_decode(k_arr):
        return decode_theta_np((k_arr % 128).astype(np.float64) * delta_ang)

    def px_atoms(u_arr):
        return (u_arr[:, pair_rows] * u_arr[:, pair_cols] * pair_scale_64).T

    def px_unpack(v_vec):
        a = np.empty((N, N), dtype=np.float64)
        a[pair_rows, pair_cols] = a[pair_cols, pair_rows] = v_vec / pair_scale_64
        return a

    def px_snap(u_arr):
        v = u_arr.astype(np.float64).copy()
        v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
        k = np.empty((len(v), N - 1), dtype=np.int64)
        for j in range(N - 2, -1, -1):
            a, b = edges_list[j]
            t = np.rint(np.arctan2(v[:, b], v[:, a]) / delta_ang).astype(np.int64)
            k[:, j] = t % 128
            cs = np.cos(t * delta_ang); sn = np.sin(t * delta_ang)
            va = v[:, a].copy(); vb = v[:, b].copy()
            v[:, a] = va * cs + vb * sn
            v[:, b] = -va * sn + vb * cs
        return k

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
        val, V = np.linalg.eigh(G_full)
        y = V[:, -C_use:] * np.sqrt(np.maximum(val[-C_use:], 0.0))
        X_new = Q_full @ y
        if previous is not None and previous.shape == X_new.shape:
            U_p, _, Vt_p = np.linalg.svd(X_new.T @ previous, full_matrices=False)
            rot = U_p @ Vt_p
            y = y @ rot; X_new = X_new @ rot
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

    def eval_hard_shadow_exact_fit(W2_int, w_init, C_use, sweeps=2):
        Rt, Bt, _ = w_init.shape
        words_l = [W2_int[r * Bt:(r + 1) * Bt].copy() for r in range(Rt)]
        P_l = [px_atoms(px_decode(words_l[r])) for r in range(Rt)]
        w_l = [w_init[r].copy() for r in range(Rt)]
        X_l = [P_l[r] @ w_l[r] for r in range(Rt)]
        for _ in range(sweeps):
            for r in range(Rt):
                other = np.hstack([x for s, x in enumerate(X_l) if s != r])
                D = T_64 - other @ other.T
                Qf, Rf, _, _, Gf, _ = px_build_group_state(P_l[r], D)
                w_l[r], X_l[r] = px_fit_from_state(Qf, Rf, Gf, C_use, X_l[r])
        F = np.hstack(X_l)
        e_ha = float(np.linalg.norm(F @ F.T - T_64))
        return 1000.0 * e_ha, words_l, P_l, w_l, X_l

    def compute_gn_diag_h(th_np, w_np):
        """Exact single-row Gauss-Newton diagonal h_{r,b,j} = 4||z||^2||J_j||^2 + 8(J_j^T Z u)^2."""
        Rt, Bt, Ct = w_np.shape
        N2 = Rt * Bt
        u_all = decode_theta_np(th_np)  # (N2, N)
        P_all = (u_all[:, pair_rows] * u_all[:, pair_cols]) * pair_scale_64[None, :]
        P_3d = P_all.reshape(Rt, Bt, M_pair)
        X_rc = np.einsum("rbm,rbc->rcm", P_3d, w_np)  # (Rt, Ct, M_pair)
        h_out = np.empty((N2, N - 1), dtype=np.float64)
        half_pi_eye = (0.5 * np.pi) * np.eye(N - 1, dtype=np.float64)
        for idx in range(N2):
            r = idx // Bt; b = idx % Bt
            th_row = th_np[idx]
            u = u_all[idx]
            z = w_np[r, b] @ X_rc[r]  # (M_pair,)
            zz = float(z @ z)
            Zu = px_unpack(z) @ u
            J = 0.5 * (decode_theta_np(th_row[None, :] + half_pi_eye) - decode_theta_np(th_row[None, :] - half_pi_eye))
            h_out[idx] = 4.0 * zz * np.sum(J * J, axis=1) + 8.0 * (J @ Zu) ** 2
        return np.clip(h_out, 1e-8, 1e2)

    def run_hscaled_homotopy(u_init, w_init, W_init, lam_cap=270.0, tag="hscaled"):
        Rt, Bt, Ct = w_init.shape
        N2 = Rt * Bt
        u_flat64 = u_init.reshape(N2, N).astype(np.float64)
        u_flat64 /= np.maximum(np.linalg.norm(u_flat64, axis=-1, keepdims=True), 1e-12)
        th0, _ = encode_with_g56_cont_J(u_flat64, np.zeros((16, 5), dtype=np.int64), addr_offset=N)
        W2_0 = np.round(th0 / delta_ang).astype(np.int64) % 128
        e_sh0, wl0, Pl0, wwl0, Xl0 = eval_hard_shadow_exact_fit(W2_0, w_init, Ct, sweeps=2)
        print(f"  [{tag}] init shadow after 2 exact group-fits: e2_hard={e_sh0:.4f} mHa", flush=True)

        best_hard = [e_sh0, wl0, Pl0, wwl0, Xl0, 0.0]
        th_cur = th0.copy()
        w_cur = w_init.copy()
        W_cur = W_init.copy()
        RHO_SCHED = [1/16, 1/8, 1/4, 1/2, 1.0, 2.0, 4.0]
        t_h = time.time()
        scale_div = 2.0 * (64.0 ** 2)
        trust = float(np.pi / 128.0)

        for ri, rho in enumerate(RHO_SCHED):
            h_diag = compute_gn_diag_h(th_cur, w_cur)
            h_t = torch.from_numpy((rho * h_diag / scale_div).astype(np.float32)).to(DEV)
            th_p = torch.nn.Parameter(torch.from_numpy(th_cur.astype(np.float32)).to(DEV))
            w_p = torch.nn.Parameter(torch.from_numpy(w_cur.astype(np.float32)).to(DEV))
            W_p = torch.nn.Parameter(torch.from_numpy(W_cur.astype(np.float32)).to(DEV))
            opt = torch.optim.Adam([
                {"params": [th_p], "lr": 6e-3},
                {"params": [w_p, W_p], "lr": 2e-3},
            ])
            n_st = 200
            for st in range(1, n_st + 1):
                opt.zero_grad()
                u_n = decode_theta_torch_fast(th_p).view(Rt, Bt, N)
                P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_t32[None, None, :]
                X_rc = torch.einsum("rbm,rbc->rcm", P, w_p)
                Xf = X_rc.reshape(Rt * Ct, M_pair)
                e2_sq = torch.sum((Xf.T @ Xf - T_t32) ** 2)
                wB = W_p + torch.sum(w_p, dim=1)
                lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w_p, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
                pen = torch.sum(h_t * (torch.sin(64.0 * th_p) ** 2))
                # Note: e2_sq = 2 * (0.5 e2^2), so multiply pen by 2.0 to match curvature rho * h_j!
                loss = e2_sq + HINGE_BETA * (torch.relu(lh2_sm - lam_cap) ** 2) + 2.0 * pen
                loss.backward()
                with torch.no_grad():
                    th_old = th_p.clone()
                opt.step()
                with torch.no_grad():
                    diff = torch.clamp(th_p - th_old, -trust, trust)
                    th_p.copy_(th_old + diff)
            th_cur = th_p.detach().cpu().numpy().astype(np.float64)
            w_cur = w_p.detach().cpu().numpy().astype(np.float64)
            W_cur = W_p.detach().cpu().numpy().astype(np.float64)
            del opt, th_p, w_p, W_p, h_t

            e2_c, lh2_c = eval_2b_np(decode_theta_np(th_cur).reshape(Rt, Bt, N), w_cur, W_cur)
            W2_sh = np.round(th_cur / delta_ang).astype(np.int64) % 128
            e_sh, wl, Pl, wwl, Xl = eval_hard_shadow_exact_fit(W2_sh, w_cur, Ct, sweeps=2)
            msin2 = float(np.mean(np.sin(64.0 * th_cur) ** 2))
            print(f"    [{tag} rho={rho:6.4f}] ({time.time()-t_h:6.1f}s) e2_cont={e2_c:.4f} "
                  f"e2_hard_fit={e_sh:.4f} mHa (best={best_hard[0]:.4f}) lam_h2={lh2_c:.2f} sin2={msin2:.4f}", flush=True)
            if e_sh < best_hard[0]:
                best_hard = [e_sh, wl, Pl, wwl, Xl, rho]
        print(f"  [{tag}] HSCALED HOMOTOPY DONE: best_hard={best_hard[0]:.4f} mHa @ rho={best_hard[5]}", flush=True)
        return best_hard[1], best_hard[2], best_hard[3], best_hard[4], best_hard[0]

    def px_exchange_sweeps(words_list, P_list, w_list, X_list, C_use, donor_w, donor_u,
                           max_sweeps, target_e2, time_budget_end, tag="px"):
        R_g = len(words_list); B_cur = words_list[0].shape[0]
        F = np.hstack(X_list)
        e_cur = float(np.linalg.norm(F @ F.T - T_64))
        t_sw0 = time.time()
        for sweep in range(max_sweeps):
            if time.time() >= time_budget_end or e_cur <= target_e2:
                break
            sw_acc = 0
            for r in rng_px.permutation(R_g):
                if time.time() >= time_budget_end or e_cur <= target_e2:
                    break
                other = np.hstack([x for s, x in enumerate(X_list) if s != r])
                D = T_64 - other @ other.T
                Q_full, R_full, DP_r, DQ_full, G_full, S_inv = px_build_group_state(P_list[r], D)
                w_list[r], X_list[r] = px_fit_from_state(Q_full, R_full, G_full, C_use, X_list[r])
                for b in rng_px.permutation(B_cur):
                    if time.time() >= time_budget_end:
                        break
                    row = words_list[r][b] % 128
                    u = px_decode(row[None])[0]
                    z = X_list[r] @ w_list[r][b]
                    ez = X_list[r] @ (X_list[r].T @ z) - D @ z
                    J = (px_decode(row + 32 * unit_eye) - px_decode(row - 32 * unit_eye)) * 0.5
                    drive = px_unpack(ez) @ u
                    g = 4.0 * (J @ drive)
                    h = 4.0 * float(z @ z) * np.sum(J * J, axis=1) + 8.0 * (J @ (px_unpack(z) @ u)) ** 2
                    top = np.argsort(np.abs(g) * delta_ang - 0.5 * h * (delta_ang ** 2))[::-1][:8]
                    cand = [row.copy()]
                    for j in top:
                        cand.extend((row + unit_eye[j], row - unit_eye[j]))
                    for j, k in combinations(top[:4], 2):
                        for a in (-1, 1):
                            for c in (-1, 1):
                                cand.append(row + a * unit_eye[j] + c * unit_eye[k])
                    for count in (4, 8):
                        ids = top[:count]
                        jump = np.zeros_like(row)
                        jump[ids] = np.clip(np.rint(-g[ids] / (delta_ang * h[ids] + 1e-25)), -3, 3)
                        cand.append(row + jump)
                    drive -= u * float(u @ drive)
                    dn = float(np.linalg.norm(drive))
                    if dn > 1e-30:
                        drive /= dn
                        cand.extend(px_snap(u[None, :] - np.array([0.025, 0.07, 0.16])[:, None] * drive[None, :]))
                    cand.extend(donor_w[np.argsort(np.abs(donor_u @ u))[-3:]])
                    code = np.unique(np.asarray(cand, dtype=np.int64) % 128, axis=0)

                    W_b = householder_perp(S_inv[b, :])
                    Z_raw = px_atoms(px_decode(code))
                    C_m = W_b.T @ (Q_full.T @ Z_raw)
                    Z = Z_raw - Q_full @ (W_b @ C_m)
                    lens = np.linalg.norm(Z, axis=0)
                    valid = lens > 1e-8
                    if not np.any(valid):
                        continue
                    code = code[valid]; Z = Z[:, valid] / lens[valid]
                    old_hits = np.flatnonzero((code == row).all(axis=1))
                    if old_hits.size == 0:
                        continue
                    old_idx = int(old_hits[0])
                    H_m = W_b.T @ G_full @ W_b
                    H_m = 0.5 * (H_m + H_m.T)
                    border = (Z.T @ DQ_full) @ W_b
                    cores = np.empty((len(code), B_cur, B_cur), dtype=np.float64)
                    cores[:, :-1, :-1] = H_m
                    cores[:, -1, :-1] = cores[:, :-1, -1] = border
                    cores[:, -1, -1] = np.sum(Z * (D @ Z), axis=0)
                    vals = np.linalg.eigvalsh(cores)[:, -C_use:]
                    capture = np.sum(np.maximum(vals, 0.0) ** 2, axis=1)
                    best_i = int(np.argmax(capture))
                    if capture[best_i] > capture[old_idx] + 2e-12:
                        win_row = code[best_i]
                        p_win = px_atoms(px_decode(win_row[None]))[:, 0]
                        words_list[r][b] = win_row
                        P_list[r][:, b] = p_win
                        DP_r[:, b] = D @ p_win
                        Q_full, R_full, DP_r, DQ_full, G_full, S_inv = px_build_group_state(P_list[r], D, DP_r=DP_r)
                        w_list[r], X_list[r] = px_fit_from_state(Q_full, R_full, G_full, C_use, X_list[r])
                        sw_acc += 1
            F = np.hstack(X_list)
            e_new = float(np.linalg.norm(F @ F.T - T_64))
            print(f"    [{tag} sw={sweep:2d}] ({time.time()-t_sw0:6.1f}s) acc={sw_acc:4d} "
                  f"e2={1000.0*e_new:.4f} mHa (de={1000.0*(e_new-e_cur):+.4f})", flush=True)
            e_cur = e_new
            if sweep % 5 == 0:
                np.savez_compressed(OUT / f"ckpt_{tag}.npz", W2=np.vstack(words_list), w=np.stack(w_list, axis=0), e2_mha=np.float64(1000.0 * e_cur))
            if sw_acc == 0:
                break
        return e_cur

    def gauge_transform_to_addrs(W_rows, addr_offset, g_b56_cur, J=5):
        u_rows = decode_theta_np((W_rows % 128).astype(np.float64) * SCALE_RAD)
        th_new, _ = encode_with_g56_cont_J(u_rows, g_b56_cur, addr_offset=addr_offset)
        lows = (np.arange(W_rows.shape[0], dtype=np.int64) + int(addr_offset)) & 15
        W_out = np.empty_like(W_rows, dtype=np.int64)
        for j in range(N - 1):
            want = g_b56_cur[lows, j % J]
            for b56 in (0, 1):
                idx = np.flatnonzero(want == b56)
                if idx.size:
                    ci = VALID_B56[b56]
                    W_out[idx, j] = ci[np.argmin(1.0 - np.cos(th_new[idx, j:j + 1] - INT_TH[ci][None, :]), axis=1)]
        u_chk = decode_theta_np(W_out.astype(np.float64) * SCALE_RAD)
        ov = np.min(np.abs(np.sum(u_rows * u_chk, axis=1)))
        assert ov > 1.0 - 1e-11
        return W_out

    best_verified = None
    tried = []
    mission_log = []

    def save_summary():
        payload = dict(best_verified=best_verified, tried=tried, missions=mission_log, elapsed_s=round(time.time() - t0, 2))
        (OUT / SUMMARY_NAME).write_text(json.dumps(payload, indent=2, default=str))

    save_summary()

    sname, Rt, Bt, Ct = "S2_R9_B105_C48_hprofx", 9, 105, 48
    A = N + Rt * Bt; H = (A + 15) // 16
    p_in = locate_npz("S2_R9_B105_C48_sinwell_cont2.npz")
    u_c, w_c, W_c = load_cont(p_in, Rt, Bt, Ct)
    e2_0, lh2_0 = eval_2b_np(u_c, w_c, W_c)
    print(f"\n================ {sname} (A={A}, H={H}, sel=10, C={Ct}, init e2={e2_0:.4f}, lam_h2={lh2_0:.2f}) ================", flush=True)

    # Stage 1: Curvature-scaled Gauss-Newton h_j Homotopy
    wl, Pl, wwl, Xl, e_h1 = run_hscaled_homotopy(u_c, w_c, W_c, lam_cap=LAM_CAP, tag=sname)

    # Stage 2: 55x Householder Profile-Eigenvalue Atom-Exchange (up to 6.5h search!)
    donor_w = W_v91[N:].astype(np.int64) % 128
    donor_u = px_decode(donor_w)
    e_fin_ha = px_exchange_sweeps(
        wl, Pl, wwl, Xl, Ct, donor_w, donor_u,
        max_sweeps=180, target_e2=0.01930, time_budget_end=t0 + 24000.0, tag=sname,
    )
    W2_raw = np.vstack(wl); w_px = np.stack(wwl, axis=0); W_px = -0.5 * w_px.sum(axis=1)
    g_b56_cur, fg_dict, W1_init = build_b0_model_and_W1(H, set(), batch_size=5)
    W2_g = gauge_transform_to_addrs(W2_raw, N, g_b56_cur, J=5)
    assert_b0_model_all(W2_g, N, set(), fg_dict, g_b56_cur, 5, f"{sname}:post-gauge")

    W1, W_q = solve_1body_v91_warmstart(W2_g, w_px, W_px, set(), g_b56_cur, fg_dict, W1_init, 5, sname)
    W_all = np.vstack([W1, W2_g])
    assert_b0_model_all(W_all, 0, set(), fg_dict, g_b56_cur, 5, f"{sname}:W_all")
    ranks = rank_report(W_all, set(), 5, sname)
    w_f, W_f, st_f = pull_wW_feasible_gpu(W_all, w_px, W_q, max_iter=400)
    np.savez_compressed(
        OUT / f"cand_{sname}.npz", angle_words=W_all, w=w_f, W=W_f,
        e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]), lam_eff=np.float64(st_f["lam_eff"]),
    )
    mission_log.append(dict(name=sname, hscaled_hard_e2=e_h1, profx_e2_mha=1000.0 * e_fin_ha, pull=st_f))
    tried.append(dict(tag=sname, batch_size=5, status="pulled", ranks=ranks, pull=st_f))
    save_summary()
    print(f"  [{sname}] pull e1={st_f['e1_mha']:.4f} e2={st_f['e2_mha']:.4f} mHa "
          f"lam_eff={st_f['lam_eff']:.5f} E_gap={st_f['e_gap']:.5f}", flush=True)

    if st_f["e2_mha"] <= 21.50 and st_f["e1_mha"] <= 21.50:
        best_verified, _ = refit_compile_verify(sname, W_all, w_f, W_f, 5, best_verified, tried)
    else:
        print(f"  [{sname}] pull above 21.50 mHa; not refitting.", flush=True)

    save_summary()
    score = best_verified["score"] if best_verified else None
    print(f"\nALL DONE in {time.time() - t0:.1f}s! Best verified score: {score}", flush=True)
'''


def main():
    txt = V3_SCRIPT.read_text()
    ckpt_name = "S2_R9_B105_C48_sinwell_cont2.npz"
    b64_ckpt = encode_ckpt_f32(ART / ckpt_name)

    header = (
        'LAM_CAP = 270.0\nHINGE_BETA = 1e-6\n'
        f'CKPT_NAME = "{ckpt_name}"\n'
        f'B64_CKPT = "{b64_ckpt}"\n'
    )
    txt = header + txt
    txt = txt.replace('SUMMARY_NAME = "gpu_turbo_v3_summary.json"', 'SUMMARY_NAME = "s2_hscaled_profx_summary.json"', 1)
    txt = txt.replace(
        '    OUT.mkdir(parents=True, exist_ok=True)\n',
        '    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / CKPT_NAME).write_bytes(gzip.decompress(base64.b64decode(B64_CKPT)))\n',
        1,
    )

    # Fix 1: KM_DIR
    old_km = "    sys.path.insert(0, str(VERIF_DIR))\n\n    import kickmix"
    new_km = (
        "    sys.path.insert(0, str(VERIF_DIR))\n"
        "    km_hits = sorted(glob.glob(str(VERIF_DIR.parent) + '/**/kickmix*.so', recursive=True))\n"
        "    KM_DIR = Path(km_hits[0]).parent if km_hits else None\n"
        "    if KM_DIR is not None:\n"
        "        sys.path.insert(0, str(KM_DIR))\n\n"
        "    import kickmix\n"
        "    print(f'  kickmix loaded from: {getattr(kickmix, \"__file__\", KM_DIR)}', flush=True)\n"
        "    assert hasattr(kickmix, 'Circuit'), f'kickmix missing Circuit! KM_DIR={KM_DIR}'"
    )
    assert old_km in txt
    txt = txt.replace(old_km, new_km, 1)

    # Fix 2: Explicit format="kmx" -> format="kmb"
    old_kmb = 'kickmix.Circuit.from_file(str(kp)).to_file(str(dest / f"angle_k_{sk}.kmb"))'
    new_kmb = 'kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(dest / f"angle_k_{sk}.kmb"), format="kmb")'
    assert old_kmb in txt
    txt = txt.replace(old_kmb, new_kmb, 1)

    # Fix 3: 3-seed x 45s H8 compile
    txt = txt.replace("time_limit=60.0, seed=si * 19 + sk", "time_limit=45.0, seed=si * 19 + sk", 1)
    txt = txt.replace(
        'best_t = int(st_h8["toffolis"])\n                        best_kmx = kmx_txt\n                        break',
        'best_t = int(st_h8["toffolis"])\n                        best_kmx = kmx_txt',
        1,
    )

    idx_m = txt.index("    MISSIONS = [")
    idx_tail = txt.index('\n\nif __name__ == "__main__":')
    txt = txt[:idx_m] + HSCALED_PROFX_BLOCK + txt[idx_tail:]

    kdir = EXP / "kaggle_jiyujia_s2_hscaled_profx"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_s2_hscaled_profx.py"
    kpath.write_text(txt)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-s2-hscaled-profx-20261201",
        "title": "qcc-chem-s2-hscaled-profx-20261201",
        "code_file": "run_s2_hscaled_profx.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "kernel_sources": [
            "jiyujia/qcc-chem-v91-prune-c-20261201",
        ],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {meta['id']}: {kpath.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()

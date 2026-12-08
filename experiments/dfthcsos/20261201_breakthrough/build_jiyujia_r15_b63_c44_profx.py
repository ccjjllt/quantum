#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-r15-b63-c44-profx-20261201 (PRIVATE CPU).

GRAND-SLAM ARCHITECTURAL BREAKTHROUGH: (R=15, B=63, C=44) SEL=10, H=64!
- Official verify.py costs:
  * A = 76 + 15*63 = 1,021 <= 1,024 -> SEL=10, H=64 (H8 unwired ~220 T/slot -> ~6,600 T 2-pass!)
  * B = 63 < 64 -> inner-state-prep drops a FULL power of two -> Q5 = 389 (-16 QUBITS below V91's 405!!)
  * T_heur = 5,831 (-669 T below V91's 6,500!!)
  * Unwired T_total ~ 12,431, T*Q ~ 4,835,659 (-8.91% BELOW V91 EVEN COMPLETELY UNWIRED!!).
  * Break-even lam_eff < 51.50 (huge margin above V91's 46.91! At lam_eff=46.9 -> ~226.8M, -22.2M below V91!).
  * RC = 15*44 = 660 rank-1 terms (+59% MORE continuous rank-1 capacity than V91's 414, 70% of full group rank!).
- Algorithm:
  1. Initializes ALL 15x63 = 945 exact 7-bit atoms directly from V91's exact 7-bit lattice via
     greedy spectral partitioning (63 atoms per group aligned with leading residual modes of T_64)
     + 4 exact group-fit sweeps!
  2. Runs 55x Householder-Accelerated Exact Profile-Eigenvalue Atom-Exchange + Global Residual-Eigenvector
     Teleportation: at B=63, eigvalsh is 5.5x faster than B=111 (~250 sweeps/hr = ~1,200+ sweeps in 6h!).
     Targets e2 <= 16.5 mHa on the exact 7-bit lattice to build +3.5 mHa of slack for lam_eff crushing!
  3. Exact Givens g_b56 gauge transform (err ~ 6.66e-16) + V91 1b warmstart (660 free W_rho_c scalars!)
     + strong 1,000-eval FP64 (w, W) lam_eff crusher + H8 (3x45s) + KM_DIR + format="kmx"->"kmb"
     + dfthc_refit (arm=B + A, O(44) gauge rotations!) + UNMODIFIED official dfthcsos/verify.py!
"""
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
V3_SCRIPT = EXP / "kaggle_ccjjllt_gpu_turbo_v3" / "run_gpu_turbo_v3.py"


R15_B63_BLOCK = r'''
    # =========================================================================
    # (R=15, B=63, C=44) SEL=10, H=64, Q5=389 (-16 Q!), T_heur=5831 (-669 T!)
    # 55x HOUSEHOLDER PROFILE-EIGENVALUE ATOM-EXCHANGE + RESIDUAL TELEPORTATION
    # =========================================================================
    from itertools import combinations
    from scipy.linalg import solve_triangular

    delta_ang = np.pi / 64.0
    unit_eye = np.eye(N - 1, dtype=np.int64)
    rng_px = np.random.default_rng(1563)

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

    def residual_teleport_words(D, X_r, n_modes=3, top_orb=3):
        R_res = D - X_r @ X_r.T
        V_sub = rng_px.normal(size=(M_pair, n_modes + 2))
        V_sub, _ = np.linalg.qr(V_sub, mode="reduced")
        for _ in range(5):
            V_sub, _ = np.linalg.qr(R_res @ V_sub, mode="reduced")
        B_sub = V_sub.T @ (R_res @ V_sub)
        evals_s, evecs_s = np.linalg.eigh(0.5 * (B_sub + B_sub.T))
        order_s = np.argsort(-evals_s)[:n_modes]
        orb_vecs = []
        for idx_s in order_s:
            v_mode = V_sub @ evecs_s[:, idx_s]
            M_orb = px_unpack(v_mode)
            ev_o, U_o = np.linalg.eigh(0.5 * (M_orb + M_orb.T))
            for po in np.argsort(-np.abs(ev_o))[:top_orb]:
                orb_vecs.append(U_o[:, po])
        return px_snap(np.asarray(orb_vecs, dtype=np.float64))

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

    def crush_lam_wW_fp64(W_all, w_in, W_in, max_iter=900):
        """Strong FP64 (w, W) L-BFGS trading e2 slack (<20 mHa) for minimum lam_eff!"""
        Rt, Bt, Ct = w_in.shape
        u_all = decode_theta_np(W_all.astype(np.float64) * SCALE_RAD)
        u_1b = torch.from_numpy(u_all[:N]).to(DEV)
        u_2b = u_all[N:].reshape(Rt, Bt, N)
        P_np = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        P_t = torch.from_numpy(P_np).to(DEV)

        w_cur, W_cur = w_in.copy(), W_in.copy()
        best_feas = [1e30, w_cur.copy(), W_cur.copy()]
        best_any = [1e30, w_cur.copy(), W_cur.copy()]

        # Stage A: pull e1, e2 <= 19.90 & E_gap >= 3.916 while pushing lam_eff hard
        for alpha_lam, n_it in [(2e-5, 450), (1e-4, 450)]:
            w64 = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
            W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
            opt = torch.optim.LBFGS(
                [w64, W64], lr=1.0, max_iter=n_it, max_eval=int(n_it * 1.25),
                history_size=40, line_search_fn="strong_wolfe",
            )
            def clos():
                opt.zero_grad()
                X_rc = torch.einsum("rbm,rbc->rcm", P_t, w64)
                Xf = X_rc.reshape(Rt * Ct, M_pair)
                e2_sq = torch.sum((Xf.T @ Xf - T_t64) ** 2)
                e2 = torch.sqrt(e2_sq + 1e-18)
                wx_pair = torch.einsum("rc,rcm->m", W64, X_rc) * inv_ps_t64
                wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEV)
                wx_mat[pr_t, pc_t] = wx_pair
                wx_mat = wx_mat + wx_mat.T - torch.diag(torch.diag(wx_mat))
                h1_p = 0.5 * ((h1_base_t64 - wx_mat) + (h1_base_t64 - wx_mat).T)
                evals_t, evecs_t = torch.linalg.eigh(h1_p)
                with torch.no_grad():
                    ov = torch.abs(u_1b @ evecs_t.detach()).cpu().numpy()
                    ri, ci = linear_sum_assignment(-ov)
                    perm = np.empty(N, dtype=np.int64); perm[ri] = ci
                matched_t = evals_t[torch.from_numpy(perm).to(DEV)]
                h1_res = (u_1b.T * matched_t[None, :]) @ u_1b - h1_p
                e1_sq = torch.sum(h1_res * h1_res)
                e1 = torch.sqrt(e1_sq + 1e-18)
                lam_h1 = torch.sum(torch.abs(evals_t))
                wB = W64 + torch.sum(w64, dim=1)
                lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w64, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
                Lam_t = lam_h1 + lh2_sm
                e_sos = ecore_minus_eta_b1 - (lam_h1 - torch.sum(evals_t)) - 0.5 * torch.sum(W64 * W64)
                e_gap = energy_upper - e_sos
                lam_eff_sm = torch.sqrt(torch.clamp(e_gap * (2.0 * Lam_t - e_gap), min=1.0))
                loss = (
                    400.0 * torch.relu(e1 - 0.01985) ** 2
                    + 400.0 * torch.relu(e2 - 0.01985) ** 2
                    + 30.0 * torch.relu(3.9152 - e_gap) ** 2
                    + alpha_lam * lam_eff_sm
                )
                loss.backward()
                e1m, e2m = 1e3 * float(e1.item()), 1e3 * float(e2.item())
                eg = float(e_gap.item()); le = float(lam_eff_sm.item())
                if e1m <= 19.99 and e2m <= 19.99 and eg > 3.91495 and le < best_feas[0]:
                    best_feas[:] = [le, w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy()]
                key = max(0.0, e1m - 19.95) ** 2 + max(0.0, e2m - 19.95) ** 2 + 10.0 * max(0.0, 3.915 - eg) ** 2 + 1e-3 * le
                if np.isfinite(key) and key < best_any[0]:
                    best_any[:] = [key, w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy()]
                return loss
            try:
                opt.step(clos)
            except Exception as exc:
                print(f"    [crush_lam a={alpha_lam:.1e}] early stop: {exc}", flush=True)
            w_cur, W_cur = (best_feas[1], best_feas[2]) if best_feas[0] < 1e20 else (best_any[1], best_any[2])
            st_m = eval_full_np(W_all, w_cur, W_cur)
            print(f"    [crush_lam a={alpha_lam:.1e}] e1={st_m['e1_mha']:.4f} e2={st_m['e2_mha']:.4f} "
                  f"lam_eff={st_m['lam_eff']:.5f} E_gap={st_m['e_gap']:.5f} (feas={best_feas[0]<1e20})", flush=True)
            del opt, w64, W64
        del u_1b, P_t
        return w_cur, W_cur, eval_full_np(W_all, w_cur, W_cur)

    best_verified = None
    tried = []
    mission_log = []

    def save_summary():
        payload = dict(best_verified=best_verified, tried=tried, missions=mission_log, elapsed_s=round(time.time() - t0, 2))
        (OUT / SUMMARY_NAME).write_text(json.dumps(payload, indent=2, default=str))

    save_summary()

    sname, Rt, Bt, Ct = "R15_B63_C44_profx", 15, 63, 44
    A = N + Rt * Bt; H = (A + 15) // 16
    assert A == 1021 and H == 64

    # Orthogonal Pivoted-Cholesky spectral partitioning of V91's 1,143 exact 7-bit atoms into R=15 groups of B=63!
    donor_w = W_v91[N:].astype(np.int64) % 128
    donor_u = px_decode(donor_w)
    P_v91_all = px_atoms(donor_u)  # (M_pair, 1143)
    avail = np.ones(len(donor_w), dtype=bool)
    words_list, P_list, w_list, X_list = [], [], [], []
    D_rem = T_64.copy()
    for r in range(Rt):
        cand_idx = np.flatnonzero(avail)
        P_orth = P_v91_all[:, cand_idx].copy()
        DP_orth = D_rem @ P_orth
        chosen_local = []
        chosen_words = []
        chosen_P = []
        Q_basis = []
        for k_pick in range(Bt):
            nrms2 = np.sum(P_orth * P_orth, axis=0)
            ok = nrms2 > 0.0225  # min perp norm > 0.15 -> guarantees rock-solid cond(P_r)!
            if chosen_local:
                ok[chosen_local] = False
            if np.any(ok):
                ok_idx = np.flatnonzero(ok)
                ray = np.sum(P_orth[:, ok_idx] * DP_orth[:, ok_idx], axis=0) / nrms2[ok_idx]
                best_loc = int(ok_idx[int(np.argmax(ray))])
                chosen_local.append(best_loc)
                g_idx = int(cand_idx[best_loc])
                chosen_words.append(donor_w[g_idx].copy())
                chosen_P.append(P_v91_all[:, g_idx].copy())
                q_vec = P_orth[:, best_loc] / np.sqrt(nrms2[best_loc])
                Q_basis.append(q_vec)
                Dq_vec = D_rem @ q_vec
                proj = q_vec @ P_orth
                P_orth -= np.outer(q_vec, proj)
                DP_orth -= np.outer(Dq_vec, proj)
            else:
                # Backfill from residual eigenvectors orthogonal to current Q_basis
                tp_fb = residual_teleport_words(D_rem, np.zeros((M_pair, 1), dtype=np.float64), n_modes=4, top_orb=4)
                P_fb = px_atoms(px_decode(tp_fb))
                if Q_basis:
                    Qb = np.column_stack(Q_basis)
                    P_fb_o = P_fb - Qb @ (Qb.T @ P_fb)
                else:
                    P_fb_o = P_fb
                nfb = np.linalg.norm(P_fb_o, axis=0)
                bi = int(np.argmax(nfb))
                chosen_words.append(tp_fb[bi].copy())
                chosen_P.append(P_fb[:, bi].copy())
                q_vec = P_fb_o[:, bi] / max(float(nfb[bi]), 1e-12)
                Q_basis.append(q_vec)
        if chosen_local:
            avail[cand_idx[chosen_local]] = False
        wr_words = np.asarray(chosen_words, dtype=np.int64)
        P_r = np.column_stack(chosen_P)
        Qf, Rf, _, _, Gf, _ = px_build_group_state(P_r, D_rem)
        min_sv = float(np.min(np.linalg.svd(Rf, compute_uv=False)))
        wr_w, X_r = px_fit_from_state(Qf, Rf, Gf, Ct, None)
        words_list.append(wr_words)
        P_list.append(P_r)
        w_list.append(wr_w)
        X_list.append(X_r)
        D_rem = D_rem - X_r @ X_r.T
        if r in (0, 7, Rt - 1):
            print(f"  [{sname} init g={r:2d}] min_sv={min_sv:.4f} rem={1000*float(np.linalg.norm(D_rem)):.2f} mHa", flush=True)

    # 4 initial alternating exact group-fit sweeps before any atom exchange!
    for isw in range(4):
        for r in range(Rt):
            other = np.hstack([x for s, x in enumerate(X_list) if s != r])
            D = T_64 - other @ other.T
            Qf, Rf, _, _, Gf, _ = px_build_group_state(P_list[r], D)
            w_list[r], X_list[r] = px_fit_from_state(Qf, Rf, Gf, Ct, X_list[r])
        e_isw = float(np.linalg.norm(np.hstack(X_list) @ np.hstack(X_list).T - T_64))
        print(f"  [{sname} init-fit sw={isw}] e2={1000*e_isw:.4f} mHa", flush=True)

    e_cur = float(np.linalg.norm(np.hstack(X_list) @ np.hstack(X_list).T - T_64))
    print(f"\n================ {sname} (A={A}, H={H}, sel=10, Q5=389, T_heur=5831, RC={Rt*Ct}, init e2={1000*e_cur:.4f} mHa) ================", flush=True)

    # Search up to 6.5h (~1,000+ sweeps at B=63!) targeting e2 <= 16.5 mHa for huge lam_eff slack!
    search_deadline = t0 + 23400.0
    t_sw0 = time.time()
    sw_log = []
    for sweep in range(1500):
        if time.time() >= search_deadline or e_cur <= 0.01650:
            break
        sw_acc = 0
        tp_acc = 0
        for r in rng_px.permutation(Rt):
            if time.time() >= search_deadline or e_cur <= 0.01650:
                break
            other = np.hstack([x for s, x in enumerate(X_list) if s != r])
            D = T_64 - other @ other.T
            Q_full, R_full, DP_r, DQ_full, G_full, S_inv = px_build_group_state(P_list[r], D)
            w_list[r], X_list[r] = px_fit_from_state(Q_full, R_full, G_full, Ct, X_list[r])
            tp_words = residual_teleport_words(D, X_list[r], n_modes=3, top_orb=3)

            for b_pos, b in enumerate(rng_px.permutation(Bt)):
                if time.time() >= search_deadline:
                    break
                if b_pos == Bt // 2:
                    tp_words = residual_teleport_words(D, X_list[r], n_modes=3, top_orb=3)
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
                cand.extend(donor_w[np.argsort(np.abs(donor_u @ u))[-4:]])
                cand.extend(tp_words)
                code = np.unique(np.asarray(cand, dtype=np.int64) % 128, axis=0)

                W_b = householder_perp(S_inv[b, :])
                Z_raw = px_atoms(px_decode(code))
                C_m = W_b.T @ (Q_full.T @ Z_raw)
                Z = Z_raw - Q_full @ (W_b @ C_m)
                lens = np.linalg.norm(Z, axis=0)
                valid = lens > 1e-4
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
                cores = np.empty((len(code), Bt, Bt), dtype=np.float64)
                cores[:, :-1, :-1] = H_m
                cores[:, -1, :-1] = cores[:, :-1, -1] = border
                cores[:, -1, -1] = np.sum(Z * (D @ Z), axis=0)
                vals = np.linalg.eigvalsh(cores)[:, -Ct:]
                capture = np.sum(np.maximum(vals, 0.0) ** 2, axis=1)
                best_i = int(np.argmax(capture))
                if capture[best_i] > capture[old_idx] + 2e-12:
                    win_row = code[best_i]
                    if any((win_row == tw).all() for tw in tp_words):
                        tp_acc += 1
                    p_win = px_atoms(px_decode(win_row[None]))[:, 0]
                    words_list[r][b] = win_row
                    P_list[r][:, b] = p_win
                    DP_r[:, b] = D @ p_win
                    Q_full, R_full, DP_r, DQ_full, G_full, S_inv = px_build_group_state(P_list[r], D, DP_r=DP_r)
                    w_list[r], X_list[r] = px_fit_from_state(Q_full, R_full, G_full, Ct, X_list[r])
                    sw_acc += 1

        F = np.hstack(X_list)
        e_new = float(np.linalg.norm(F @ F.T - T_64))
        de_mha = 1000.0 * (e_new - e_cur)
        e_cur = e_new
        print(f"    [{sname} sw={sweep:3d}] ({time.time()-t_sw0:6.1f}s) acc={sw_acc:4d} (tp={tp_acc:3d}) "
              f"e2={1000.0*e_cur:.4f} mHa (de={de_mha:+.4f})", flush=True)
        sw_log.append(dict(sw=sweep, acc=sw_acc, tp=tp_acc, e2_mha=1000.0 * e_cur, t=round(time.time() - t_sw0, 1)))
        if sweep % 10 == 0 or e_cur <= 0.01995:
            W2_s = np.vstack(words_list); w_s = np.stack(w_list, axis=0)
            np.savez_compressed(OUT / f"ckpt_{sname}.npz", W2=W2_s, w=w_s, e2_mha=np.float64(1000.0 * e_cur))
            mission_log[:] = [dict(name=sname, last_sw=sweep, e2_mha=1000.0 * e_cur, log_tail=sw_log[-10:])]
            save_summary()
        if sw_acc == 0:
            break

    W2_raw = np.vstack(words_list); w_px = np.stack(w_list, axis=0); W_px = -0.5 * w_px.sum(axis=1)
    g_b56_cur, fg_dict, W1_init = build_b0_model_and_W1(H, set(), batch_size=5)
    W2_g = gauge_transform_to_addrs(W2_raw, N, g_b56_cur, J=5)
    assert_b0_model_all(W2_g, N, set(), fg_dict, g_b56_cur, 5, f"{sname}:post-gauge")

    W1, W_q = solve_1body_v91_warmstart(W2_g, w_px, W_px, set(), g_b56_cur, fg_dict, W1_init, 5, sname)
    W_all = np.vstack([W1, W2_g])
    assert_b0_model_all(W_all, 0, set(), fg_dict, g_b56_cur, 5, f"{sname}:W_all")
    ranks = rank_report(W_all, set(), 5, sname)

    # Strong FP64 (w, W) lam_eff crusher trading e2 slack for minimal lam_eff BEFORE dfthc_refit!
    w_f, W_f, st_f = crush_lam_wW_fp64(W_all, w_px, W_q, max_iter=900)
    np.savez_compressed(
        OUT / f"cand_{sname}.npz", angle_words=W_all, w=w_f, W=W_f,
        e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]), lam_eff=np.float64(st_f["lam_eff"]),
    )
    tried.append(dict(tag=sname, batch_size=5, status="pulled", ranks=ranks, pull=st_f))
    save_summary()
    print(f"  [{sname}] post-crush e1={st_f['e1_mha']:.4f} e2={st_f['e2_mha']:.4f} mHa "
          f"lam_eff={st_f['lam_eff']:.5f} E_gap={st_f['e_gap']:.5f}", flush=True)

    if st_f["e2_mha"] <= 21.50 and st_f["e1_mha"] <= 21.50:
        best_verified, _ = refit_compile_verify(sname + "_J5", W_all, w_f, W_f, 5, best_verified, tried)
        best_verified, _ = refit_compile_verify(sname + "_J6", W_all, w_f, W_f, 6, best_verified, tried)
    else:
        print(f"  [{sname}] above 21.50 mHa; not refitting.", flush=True)

    save_summary()
    score = best_verified["score"] if best_verified else None
    print(f"\nALL DONE in {time.time() - t0:.1f}s! Best verified score: {score}", flush=True)
'''


def main():
    txt = V3_SCRIPT.read_text()
    txt = txt.replace('SUMMARY_NAME = "gpu_turbo_v3_summary.json"', 'SUMMARY_NAME = "r15_b63_c44_profx_summary.json"', 1)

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
    txt = txt[:idx_m] + R15_B63_BLOCK + txt[idx_tail:]

    kdir = EXP / "kaggle_jiyujia_r15_b63_c44_profx"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_r15_b63_c44_profx.py"
    kpath.write_text(txt)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-r15-b63-c44-profx-20261201",
        "title": "qcc-chem-r15-b63-c44-profx-20261201",
        "code_file": "run_r15_b63_c44_profx.py",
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

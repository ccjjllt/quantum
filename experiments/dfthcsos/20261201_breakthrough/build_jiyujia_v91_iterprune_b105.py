#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-iterprune-b105-20261201 (PRIVATE CPU).

PURE-LATTICE ITERATIVE EXACT-LOO PRUNING FROM V91 (ZERO QUANTIZATION CLIFF EVER!):
- Starts directly from V91's exact 7-bit Givens lattice (19.9999 mHa, lam_eff=46.9106)
  expanded C=46 -> C=48 (+18 continuous rank-1 terms, Q5=405 unchanged!).
- NEVER leaves the exact 7-bit Givens lattice!
- At each pruning step (B: 127 -> 119 -> 115 -> 111 -> 108 -> 105):
  1. Greedy sequential EXACT Leave-One-Out e2^2 pruning (drops minimum-damage vectors per r).
  2. Exact Givens b56 gauge-transform to new addresses (err ~ 6.66e-16, ZERO quantization error!).
  3. FP64 (w, W) L-BFGS + Exact 7-Bit Rank-2 Single-Angle CD (uniform top-2/slot across all 15 slots,
     step=1 unwired, fast FP32 GEMM screening + exact FP64 updates, testing +-1 and +-2 on sweep 0).
- Target #1: (9, 105, 48) SEL=10, H=64, Q5=405, T_heur=6182 (-318 T!) -> H8 unwired ~220 T/slot
  -> T_total ~ 12,782 (-326 T BELOW V91 EVEN COMPLETELY UNWIRED! Score ~238M..243M!).
- Target #2 (bonus if B=105 C=48 passes): prune C=48 -> C=46 (T_heur=6042, -458 T!) -> ~235M..240M!
- Target #3 (fallback): B=111 C=48 (H=68, T_heur=6194) if B=105 stays > 21.5 mHa.
- Includes BOTH KM_DIR fix AND explicit format="kmx" -> format="kmb" fix + dfthc_refit (B+A) + official verify.py!
"""
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
V3_SCRIPT = EXP / "kaggle_ccjjllt_gpu_turbo_v3" / "run_gpu_turbo_v3.py"


ITERPRUNE_BLOCK = r'''
    # =========================================================================
    # PURE-LATTICE ITERATIVE EXACT-LOO PRUNING FROM V91 (B: 127 -> 105, C=48)
    # =========================================================================
    def gauge_transform_to_addrs(W_rows, addr_offset, g_b56_cur, J=5):
        """Exact 7-bit Givens gauge transform preserving u*u^T to ~1e-15."""
        u_rows = decode_theta_np(W_rows.astype(np.float64) * SCALE_RAD)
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
        # Verify u*u^T invariant (up to vector sign)
        ov = np.min(np.abs(np.sum(u_rows * u_chk, axis=1)))
        assert ov > 1.0 - 1e-11, f"gauge_transform_to_addrs overlap loss: min|dot|={ov}"
        return W_out

    def greedy_exact_loo_prune(W2_cur, w_cur, W_cur, B_next):
        """Drop (Bt - B_next) vectors per r using sequential exact Leave-One-Out e2^2."""
        Rt, Bt, Ct = w_cur.shape
        n_drop = Bt - B_next
        assert n_drop >= 0
        if n_drop == 0:
            return W2_cur.copy(), w_cur.copy(), W_cur.copy()
        u_2b = decode_theta_np(W2_cur.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]  # (Rt, Bt, M)
        X_rc = np.einsum("rbm,rbc->rcm", P, w_cur)  # (Rt, Ct, M)
        Xf = X_rc.reshape(Rt * Ct, M_pair)
        S_res = Xf.T @ Xf - T_64  # (M, M)
        alive = np.ones((Rt, Bt), dtype=bool)

        for step_d in range(n_drop):
            # Drop 1 vector from each r in round-robin order using exact rank-2 LOO delta
            for r in range(Rt):
                cand_b = np.flatnonzero(alive[r])
                Pr = P[r, cand_b]            # (K, M)
                wr = w_cur[r, cand_b]        # (K, Ct)
                alpha = np.sum(wr * wr, axis=1)  # (K,)
                # z_k = X_rc[r].T @ wr_k -> (K, M)
                Z = wr @ X_rc[r]             # (K, M)
                # dP = -Pr
                dP = -Pr
                s_d = (dP.astype(np.float32) @ S_res.astype(np.float32)).astype(np.float64)
                z_sd = np.sum(Z * s_d, axis=1)
                d_sd = np.sum(dP * s_d, axis=1)
                z_z = np.sum(Z * Z, axis=1)
                z_d = np.sum(Z * dP, axis=1)
                d_d = np.sum(dP * dP, axis=1)
                delta = (
                    4.0 * z_sd
                    + 2.0 * alpha * d_sd
                    + 2.0 * (z_z * d_d + z_d * z_d)
                    + 4.0 * alpha * z_d * d_d
                    + (alpha * alpha) * (d_d * d_d)
                )
                pick_i = int(np.argmin(delta))
                b_drop = int(cand_b[pick_i])
                alive[r, b_drop] = False
                # Exact FP64 state update for dropped vector
                dP_w = -P[r, b_drop]
                w_rb = w_cur[r, b_drop]
                z_w = X_rc[r].T @ w_rb
                a_w = float(np.dot(w_rb, w_rb))
                X_rc[r] = X_rc[r] + np.outer(w_rb, dP_w)
                S_res = S_res + np.outer(z_w, dP_w) + np.outer(dP_w, z_w) + a_w * np.outer(dP_w, dP_w)

        W2_new = np.empty((Rt * B_next, N - 1), dtype=np.int64)
        w_new = np.empty((Rt, B_next, Ct), dtype=np.float64)
        W2_3d = W2_cur.reshape(Rt, Bt, N - 1)
        for r in range(Rt):
            keep = np.flatnonzero(alive[r])
            assert keep.size == B_next
            W2_new[r * B_next:(r + 1) * B_next] = W2_3d[r, keep]
            w_new[r] = w_cur[r, keep]
        # Shift W_cur to keep wB = W + sum_b w unchanged before L-BFGS
        W_new = W_cur + (w_cur.sum(axis=1) - w_new.sum(axis=1))
        return W2_new, w_new, W_new

    def fit_wW_fp64(W2, w_cur, W_cur, alpha_w, max_iter=260):
        Rt, Bt, Ct = w_cur.shape
        u_2b = decode_theta_np(W2.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
        P_np = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        P_t = torch.from_numpy(P_np).to(DEV)
        w64 = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
        W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
        opt = torch.optim.LBFGS(
            [w64, W64], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.25),
            history_size=35, line_search_fn="strong_wolfe",
        )
        best_s = [(w_cur.copy(), W_cur.copy())]
        best_l = [1e30]

        def clos():
            opt.zero_grad()
            X_rc = torch.einsum("rbm,rbc->rcm", P_t, w64)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            e2_sq = torch.sum((Xf.T @ Xf - T_t64) ** 2)
            wB = W64 + torch.sum(w64, dim=1)
            lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w64, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
            loss = e2_sq + alpha_w * lh2_sm
            loss.backward()
            lv = float(loss.item())
            if np.isfinite(lv) and lv < best_l[0]:
                best_l[0] = lv
                best_s[0] = (w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy())
            return loss

        try:
            opt.step(clos)
        except Exception as exc:
            print(f"    [fit_wW] LBFGS early stop: {exc}", flush=True)
        del opt, w64, W64, P_t
        return best_s[0][0], best_s[0][1]

    def fast_rank2_cd(W2_init, w_init, W_init, g_b56_cur, rounds=4, sweeps_per_rd=1,
                      try_step2_first=True, stop_e2=None, alpha_low=2e-8, tag="cd"):
        """Fast Exact 7-Bit Rank-2 Single-Angle CD (unwired step=1, uniform top-2/slot,
        FP32 GEMM candidate scoring + exact FP64 state updates)."""
        Rt, Bt, Ct = w_init.shape
        N2 = Rt * Bt
        W2 = W2_init.copy()
        w_cur, W_cur = w_init.copy(), W_init.copy()
        lows2 = (np.arange(N2, dtype=np.int64) + N) & 15
        t_cd = time.time()
        prev_e2 = 1e9
        stall_cnt = 0

        for rd in range(rounds):
            u_2b = decode_theta_np(W2.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
            e2_bef, lh2_bef = eval_2b_np(u_2b, w_cur, W_cur)
            if e2_bef > 20.0:
                alpha_w = 5e-9
            elif lh2_bef > 280.0:
                alpha_w = 4e-8
            else:
                alpha_w = alpha_low
            w_cur, W_cur = fit_wW_fp64(W2, w_cur, W_cur, alpha_w, max_iter=240)
            e2_a, lh2_a = eval_2b_np(u_2b, w_cur, W_cur)
            print(f"    [{tag} rd={rd:2d}] ({time.time()-t_cd:6.1f}s) after (w,W) a={alpha_w:.1e}: "
                  f"e2={e2_a:.4f} mHa, lam_h2={lh2_a:.2f}", flush=True)

            if stop_e2 is not None and e2_a <= stop_e2 and lh2_a <= 275.0:
                print(f"    [{tag}] reached stop target e2={e2_a:.4f} <= {stop_e2}!", flush=True)
                break

            P_np = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
            P_t = torch.from_numpy(P_np).to(DEV)
            w_t = torch.from_numpy(w_cur).to(DEV)
            with torch.no_grad():
                X_rc_t = torch.einsum("rbm,rbc->rcm", P_t, w_t)
                Xf_t = X_rc_t.reshape(Rt * Ct, M_pair)
                S_res_t = Xf_t.T @ Xf_t - T_t64
            wnorm = np.linalg.norm(w_cur.reshape(N2, Ct), axis=1)
            order = np.argsort(-wnorm)

            for sw in range(sweeps_per_rd):
                # Gradient screening across all 75 angles
                th_g = torch.nn.Parameter(torch.from_numpy(W2.astype(np.float64) * SCALE_RAD).to(DEV))
                u_g = decode_theta_torch(th_g).reshape(Rt, Bt, N)
                P_g = (u_g[:, :, pr_t] * u_g[:, :, pc_t]) * ps_t64[None, None, :]
                X_g = torch.einsum("rbm,rbc->rcm", P_g, w_t).reshape(Rt * Ct, M_pair)
                torch.sum((X_g.T @ X_g - T_t64) ** 2).backward()
                g_abs = np.abs(th_g.grad.detach().cpu().numpy())
                del th_g, u_g, P_g, X_g

                S_res_f32 = S_res_t.to(torch.float32)
                use_s2 = (try_step2_first and rd == 0 and sw == 0)
                sgn_list = (-2, -1, 1, 2) if use_s2 else (-1, 1)
                per_slot_k = 1 if use_s2 else 2  # 15x4=60 or 30x2=60 candidates max!

                sw_acc = 0
                with torch.no_grad():
                    for step_idx, idx in enumerate(order):
                        r = int(idx) // Bt
                        b = int(idx) % Bt
                        w_rb = w_t[r, b]
                        alpha_rb = float(torch.dot(w_rb, w_rb).item())
                        if alpha_rb < 1e-14:
                            continue
                        low = int(lows2[idx])
                        j_list = [5 * _k + int(_s) for _k in range(15)
                                  for _s in np.argsort(-g_abs[idx, 5 * _k:5 * _k + 5])[:per_slot_k]]
                        for _step_try in range(2):
                            w_row = W2[idx]
                            cand_list = []
                            cand_meta = []
                            for j in j_list:
                                w0 = int(w_row[j])
                                wb56 = int(g_b56_cur[low, j % 5])
                                for sgn in sgn_list:
                                    wn = (w0 + sgn) % 128
                                    if (((wn >> 5) ^ (wn >> 6)) & 1) != wb56:
                                        continue
                                    row_c = w_row.copy()
                                    row_c[j] = wn
                                    cand_list.append(row_c)
                                    cand_meta.append((j, wn))
                            if not cand_list:
                                break
                            W_cand = np.asarray(cand_list, dtype=np.int64)
                            th_c = torch.from_numpy(W_cand.astype(np.float64) * SCALE_RAD).to(DEV)
                            u_c = decode_theta_torch(th_c)
                            P_c = (u_c[:, pr_t] * u_c[:, pc_t]) * ps_t64[None, :]
                            dP = P_c - P_t[r, b][None, :]
                            z = X_rc_t[r].T @ w_rb
                            z_z = torch.dot(z, z)
                            # Fast FP32 GEMM for candidate scoring
                            s_d = (dP.to(torch.float32) @ S_res_f32).to(torch.float64)
                            z_sd = s_d @ z
                            d_sd = torch.sum(dP * s_d, dim=1)
                            z_d = dP @ z
                            d_d = torch.sum(dP * dP, dim=1)
                            delta = (
                                4.0 * z_sd
                                + 2.0 * alpha_rb * d_sd
                                + 2.0 * (z_z * d_d + z_d * z_d)
                                + 4.0 * alpha_rb * z_d * d_d
                                + (alpha_rb * alpha_rb) * (d_d * d_d)
                            )
                            best_k = int(torch.argmin(delta).item())
                            best_d = float(delta[best_k].item())
                            if best_d < -1e-10:
                                # Exact FP64 verify on winner to guard against FP32 rounding
                                dP_win = dP[best_k]
                                s_d_ex = S_res_t @ dP_win
                                z_sd_ex = float(torch.dot(z, s_d_ex).item())
                                d_sd_ex = float(torch.dot(dP_win, s_d_ex).item())
                                z_d_ex = float(torch.dot(z, dP_win).item())
                                d_d_ex = float(torch.dot(dP_win, dP_win).item())
                                z_z_ex = float(z_z.item())
                                exact_d = (
                                    4.0 * z_sd_ex
                                    + 2.0 * alpha_rb * d_sd_ex
                                    + 2.0 * (z_z_ex * d_d_ex + z_d_ex * z_d_ex)
                                    + 4.0 * alpha_rb * z_d_ex * d_d_ex
                                    + (alpha_rb * alpha_rb) * (d_d_ex * d_d_ex)
                                )
                                if exact_d < -1e-11:
                                    j_win, wn_win = cand_meta[best_k]
                                    W2[idx, j_win] = wn_win
                                    P_t[r, b] = P_c[best_k]
                                    X_rc_t[r] = X_rc_t[r] + torch.outer(w_rb, dP_win)
                                    S_res_t = S_res_t + torch.outer(z, dP_win) + torch.outer(dP_win, z) + alpha_rb * torch.outer(dP_win, dP_win)
                                    sw_acc += 1
                                    # Refresh S_res_f32 periodically to keep screening tight
                                    if (sw_acc & 15) == 0:
                                        S_res_f32 = S_res_t.to(torch.float32)
                                else:
                                    break
                            else:
                                break
                e2_sw = 1e3 * float(torch.sqrt(torch.sum(S_res_t * S_res_t)).item())
                print(f"    [{tag} rd={rd:2d} sw={sw}] ({time.time()-t_cd:6.1f}s) acc={sw_acc:4d} e2={e2_sw:.4f} mHa", flush=True)
                if sw_acc == 0:
                    break
            del P_t, w_t, X_rc_t, Xf_t, S_res_t

            u_chk = decode_theta_np(W2.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
            e2_now, lh2_now = eval_2b_np(u_chk, w_cur, W_cur)
            if prev_e2 - e2_now < 0.04 and rd >= 2:
                stall_cnt += 1
                if stall_cnt >= 2:
                    print(f"    [{tag}] progress stalled ({prev_e2:.4f}->{e2_now:.4f}); stopping CD.", flush=True)
                    break
            else:
                stall_cnt = 0
            prev_e2 = e2_now

        # Final (w, W) polish
        u_fin = decode_theta_np(W2.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
        e2_f, lh2_f = eval_2b_np(u_fin, w_cur, W_cur)
        alpha_f = 5e-9 if e2_f > 20.0 else alpha_low
        w_cur, W_cur = fit_wW_fp64(W2, w_cur, W_cur, alpha_f, max_iter=300)
        e2_f, lh2_f = eval_2b_np(u_fin, w_cur, W_cur)
        print(f"  [{tag}] DONE ({time.time()-t_cd:.1f}s): e2={e2_f:.4f} mHa, lam_h2={lh2_f:.2f}", flush=True)
        return W2, w_cur, W_cur, e2_f, lh2_f

    best_verified = None
    tried = []
    mission_log = []

    def save_summary():
        payload = dict(
            best_verified=best_verified, tried=tried, missions=mission_log,
            elapsed_s=round(time.time() - t0, 2),
        )
        (OUT / SUMMARY_NAME).write_text(json.dumps(payload, indent=2, default=str))

    save_summary()

    # Initialize from exact V91 7-bit lattice, expanded C=46 -> C=48 (Q5=405 unchanged!)
    Rt = 9
    Ct = 48
    W2_cur = W_v91[N:].astype(np.int64).copy()  # (1143, 75)
    w_cur = np.zeros((Rt, 127, Ct), dtype=np.float64)
    W_cur = np.zeros((Rt, Ct), dtype=np.float64)
    w_cur[:, :, :46] = w64_v91
    W_cur[:, :46] = W64_v91
    rng_init = np.random.default_rng(7)
    w_cur[:, :, 46:] = rng_init.normal(0.0, 2e-3, size=(Rt, 127, 2))
    W_cur[:, 46:] = -0.5 * w_cur[:, :, 46:].sum(axis=1)

    u_init = decode_theta_np(W2_cur.astype(np.float64) * SCALE_RAD).reshape(Rt, 127, N)
    e2_0, lh2_0 = eval_2b_np(u_init, w_cur, W_cur)
    print(f"\n=== V91 PURE-LATTICE ITERATIVE EXACT-LOO PRUNING (C=48, init e2={e2_0:.4f} mHa, lam_h2={lh2_0:.2f}) ===", flush=True)

    # Warmup C=48 weights at B=127 before first prune
    w_cur, W_cur = fit_wW_fp64(W2_cur, w_cur, W_cur, alpha_w=2e-8, max_iter=260)
    e2_w, lh2_w = eval_2b_np(u_init, w_cur, W_cur)
    print(f"  [B=127 C=48 warmup] e2={e2_w:.4f} mHa, lam_h2={lh2_w:.2f}", flush=True)

    # Schedule: (B_next, cd_rounds, sweeps_per_rd, stop_e2, save_tag)
    STAGES = [
        (119, 3, 1, 19.6, None),
        (115, 3, 1, 19.6, None),
        (111, 5, 1, 19.5, "IP_R9_B111_C48"),
        (108, 4, 1, 19.6, None),
        (105, 18, 1, 19.5, "IP_R9_B105_C48"),
    ]

    saved_milestones = {}
    for B_next, cd_rds, sw_rd, stop_e2, mtag in STAGES:
        A_n = N + Rt * B_next
        H_n = (A_n + 15) // 16
        sel_n = (A_n - 1).bit_length()
        print(f"\n================ PRUNE -> B={B_next} (A={A_n}, H={H_n}, sel={sel_n}, C={Ct}) ================", flush=True)
        W2_cur, w_cur, W_cur = greedy_exact_loo_prune(W2_cur, w_cur, W_cur, B_next)
        g_b56_n, fg_n, W1_init_n = build_b0_model_and_W1(H_n, set(), batch_size=5)
        W2_cur = gauge_transform_to_addrs(W2_cur, N, g_b56_n, J=5)
        assert_b0_model_all(W2_cur, N, set(), fg_n, g_b56_n, 5, f"B{B_next}:post-gauge")

        u_pre = decode_theta_np(W2_cur.astype(np.float64) * SCALE_RAD).reshape(Rt, B_next, N)
        e2_pre, lh2_pre = eval_2b_np(u_pre, w_cur, W_cur)
        print(f"  [B={B_next}] post-LOO-prune (before w-refit): e2={e2_pre:.4f} mHa, lam_h2={lh2_pre:.2f}", flush=True)

        W2_cur, w_cur, W_cur, e2_post, lh2_post = fast_rank2_cd(
            W2_cur, w_cur, W_cur, g_b56_n,
            rounds=cd_rds, sweeps_per_rd=sw_rd,
            try_step2_first=True, stop_e2=stop_e2, tag=f"B{B_next}_C{Ct}",
        )
        mission_log.append(dict(
            stage=f"B{B_next}_C{Ct}", B=B_next, C=Ct, A=A_n, H=H_n, sel=sel_n,
            pre_e2=e2_pre, post_e2=e2_post, lam_h2=lh2_post, elapsed_s=round(time.time() - t0, 1),
        ))
        save_summary()

        if mtag is not None:
            saved_milestones[mtag] = (W2_cur.copy(), w_cur.copy(), W_cur.copy(), H_n, g_b56_n, fg_n, W1_init_n)
            np.savez_compressed(
                OUT / f"raw_{mtag}.npz",
                W2=W2_cur, w=w_cur, W=W_cur, e2_mha=np.float64(e2_post), lam_h2=np.float64(lh2_post),
            )

    def finish_and_verify(tag, W2_in, w_in, W_in, H_in, g_b56_in, fg_in, W1_init_in, best_verified):
        print(f"\n---------- FINALIZE & VERIFY {tag} (H={H_in}) ----------", flush=True)
        W1, W_q = solve_1body_v91_warmstart(
            W2_in, w_in, W_in, set(), g_b56_in, fg_in, W1_init_in, 5, tag,
        )
        W_all = np.vstack([W1, W2_in])
        assert_b0_model_all(W_all, 0, set(), fg_in, g_b56_in, 5, f"{tag}:W_all")
        ranks = rank_report(W_all, set(), 5, tag)
        w_f, W_f, st_f = pull_wW_feasible_gpu(W_all, w_in, W_q, max_iter=350)
        np.savez_compressed(
            OUT / f"cand_{tag}.npz",
            angle_words=W_all, w=w_f, W=W_f,
            e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]),
            lam_eff=np.float64(st_f["lam_eff"]),
        )
        tried.append(dict(tag=tag, batch_size=5, status="pulled", ranks=ranks, pull=st_f))
        save_summary()
        print(f"  [{tag}] pull e1={st_f['e1_mha']:.4f} e2={st_f['e2_mha']:.4f} mHa "
              f"lam_eff={st_f['lam_eff']:.5f} E_gap={st_f['e_gap']:.5f}", flush=True)
        passed = False
        if st_f["e2_mha"] <= 21.50 and st_f["e1_mha"] <= 21.50:
            best_verified, passed = refit_compile_verify(
                tag, W_all, w_f, W_f, 5, best_verified, tried,
            )
        else:
            print(f"  [{tag}] pull above 21.50 mHa; not refitting.", flush=True)
        return best_verified, passed, W_all, w_f, W_f, st_f

    # 1. Verify B=105 C=48 (SEL=10, H=64, T_heur=6182!) FIRST!
    W2_105, w_105, W_105, H_105, g_105, fg_105, W1_105 = saved_milestones["IP_R9_B105_C48"]
    best_verified, p105, _, w_105f, W_105f, st_105 = finish_and_verify(
        "IP_R9_B105_C48_unwired", W2_105, w_105, W_105, H_105, g_105, fg_105, W1_105, best_verified,
    )

    # 2. Bonus: if B=105 C=48 passed, try tightening C=48 -> C=46 (T_heur=6042, -458 T!)
    if p105 and (time.time() - t0) < 32000:
        print("\n================ BONUS: PRUNE B=105 C=48 -> C=46 (T_heur=6042!) ================", flush=True)
        cnorm = np.linalg.norm(w_105f, axis=1)  # (9, 48)
        w_46 = np.empty((Rt, 105, 46), dtype=np.float64)
        W_46 = np.empty((Rt, 46), dtype=np.float64)
        for r in range(Rt):
            keep_c = np.argsort(-cnorm[r])[:46]
            w_46[r] = w_105f[r][:, keep_c]
            W_46[r] = W_105f[r, keep_c]
        W2_46, w_46, W_46, e2_46, lh2_46 = fast_rank2_cd(
            W2_105, w_46, W_46, g_105, rounds=6, sweeps_per_rd=1,
            try_step2_first=False, stop_e2=19.6, tag="B105_C46",
        )
        best_verified, _, _, _, _, _ = finish_and_verify(
            "IP_R9_B105_C46_unwired", W2_46, w_46, W_46, H_105, g_105, fg_105, W1_105, best_verified,
        )

    # 3. Also evaluate B=111 C=48 milestone if time permits (e.g., if B=105 didn't pass or B=111 has lower lam_eff)
    if (not p105) or (time.time() - t0) < 28000:
        W2_111, w_111, W_111, H_111, g_111, fg_111, W1_111 = saved_milestones["IP_R9_B111_C48"]
        best_verified, _, _, _, _, _ = finish_and_verify(
            "IP_R9_B111_C48_unwired", W2_111, w_111, W_111, H_111, g_111, fg_111, W1_111, best_verified,
        )

    save_summary()
    score = best_verified["score"] if best_verified else None
    print(f"\nALL DONE in {time.time() - t0:.1f}s! Best verified score: {score}", flush=True)
'''


def main():
    txt = V3_SCRIPT.read_text()
    txt = txt.replace('SUMMARY_NAME = "gpu_turbo_v3_summary.json"', 'SUMMARY_NAME = "v91_iterprune_b105_summary.json"', 1)

    # Fix 1: KM_DIR for kickmix.Circuit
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
    assert old_km in txt, "old_km not found"
    txt = txt.replace(old_km, new_km, 1)

    # Fix 2: Explicit format="kmx" -> format="kmb" in kickmix to_file!
    old_kmb = 'kickmix.Circuit.from_file(str(kp)).to_file(str(dest / f"angle_k_{sk}.kmb"))'
    new_kmb = 'kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(dest / f"angle_k_{sk}.kmb"), format="kmb")'
    assert old_kmb in txt, "old_kmb not found"
    txt = txt.replace(old_kmb, new_kmb, 1)

    # Fix 3: Use all 3 seeds x 45s in compile_loaders for lowest H8 T
    txt = txt.replace("time_limit=60.0, seed=si * 19 + sk", "time_limit=45.0, seed=si * 19 + sk", 1)
    txt = txt.replace(
        'best_t = int(st_h8["toffolis"])\n                        best_kmx = kmx_txt\n                        break',
        'best_t = int(st_h8["toffolis"])\n                        best_kmx = kmx_txt',
        1,
    )

    # Replace MISSIONS + main loop with ITERPRUNE_BLOCK
    idx_m = txt.index("    MISSIONS = [")
    idx_tail = txt.index("\n\nif __name__ == \"__main__\":")
    txt = txt[:idx_m] + ITERPRUNE_BLOCK + txt[idx_tail:]

    kdir = EXP / "kaggle_jiyujia_v91_iterprune_b105"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_v91_iterprune_b105.py"
    kpath.write_text(txt)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-v91-iterprune-b105-20261201",
        "title": "qcc-chem-v91-iterprune-b105-20261201",
        "code_file": "run_v91_iterprune_b105.py",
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

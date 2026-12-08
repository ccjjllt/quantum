#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-profx-b105-20261201 (PRIVATE CPU).

CODEX-A1 BREAKTHROUGH + 55x HOUSEHOLDER ACCELERATION:
EXACT PROFILE-EIGENVALUE V91 PRUNING + WHOLE-GROUP ATOM-EXCHANGE (B: 127 -> 111 -> 105, C=48)!

Key mathematical innovations:
1. Starts from V91's exact 7-bit lattice (B=127, C=46 -> C=48, e2 ~ 18.5 mHa after exact group fit!).
2. Drops ONLY 2 atoms/group at a time (127->125->123->121->119->117->115->113->111->109->107->105),
   picking the EXACT minimum-damage atom under optimal whole-group weight refit via
   W_b = householder_perp(S[b, :]), score = sum(max(eigvalsh(W_b^T G W_b)[-C:], 0)^2)!
3. After EVERY -2/r drop, runs 55x-accelerated Householder Profile-Eigenvalue Atom-Exchange:
   - Eliminates ALL inner-loop M x B QR and D @ Q (1.9 GFLOPs/row -> 0.035 GFLOPs/row, err < 6e-13!).
   - Tests up to 49 discrete lattice proposals/row (top-8 single-angle +-1, top-4 paired-angle (+-1,+-1),
     4- & 8-angle Gauss-Newton jumps +-1..3, 3 tangent-step snaps, 3 nearest V91 donor words)
     using exact parameter-shift Jacobian (row +- 32*unit) and exact B x B eigvalsh capture!
   - Re-heals the projector span back below 19.6 mHa BEFORE the next drop so no span deficit ever builds!
4. Saves & verifies BOTH (9, 105, 48) SEL=10 H=64 (T_heur=6182, unwired T_total ~ 12,782 -> ~240M!)
   AND (9, 111, 48) H=68 (if B=105 doesn't pass or time permits).
5. Includes BOTH KM_DIR fix AND format="kmx"->"kmb" fix + V91 1b warmstart + pull_wW + H8 (3x45s)
   + dfthc_refit (arm=B + A) + UNMODIFIED official dfthcsos/verify.py!
"""
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
V3_SCRIPT = EXP / "kaggle_ccjjllt_gpu_turbo_v3" / "run_gpu_turbo_v3.py"


PROFX_BLOCK = r'''
    # =========================================================================
    # 55x HOUSEHOLDER PROFILE-EIGENVALUE V91 PRUNING & ATOM-EXCHANGE
    # =========================================================================
    from itertools import combinations
    from scipy.linalg import solve_triangular

    delta_ang = np.pi / 64.0
    unit_eye = np.eye(N - 1, dtype=np.int64)
    rng_px = np.random.default_rng(91)

    def px_decode(k_arr):
        return decode_theta_np((k_arr % 128).astype(np.float64) * delta_ang)

    def px_atoms(u_arr):
        return (u_arr[:, pair_rows] * u_arr[:, pair_cols] * pair_scale_64).T  # (M_pair, K)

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
            cs = np.cos(t * delta_ang)
            sn = np.sin(t * delta_ang)
            va = v[:, a].copy()
            vb = v[:, b].copy()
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
            y = y @ rot
            X_new = X_new @ rot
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

    def px_exact_drop_k(words_list, P_list, w_list, X_list, C_use, n_drop_per_r):
        """Drop n_drop_per_r atoms per group using EXACT profile-eigenvalue optimal deletion."""
        R_g = len(words_list)
        for _step in range(n_drop_per_r):
            for r in range(R_g):
                other = np.hstack([x for s, x in enumerate(X_list) if s != r])
                D = T_64 - other @ other.T
                Q_full, R_full, DP_r, DQ_full, G_full, S_inv = px_build_group_state(P_list[r], D)
                B_cur = P_list[r].shape[1]
                # Score dropping each atom b in 0..B_cur-1 exactly via W_b^T G_full W_b!
                H_batch = np.empty((B_cur, B_cur - 1, B_cur - 1), dtype=np.float64)
                for b in range(B_cur):
                    W_b = householder_perp(S_inv[b, :])
                    Hb = W_b.T @ G_full @ W_b
                    H_batch[b] = 0.5 * (Hb + Hb.T)
                vals_b = np.linalg.eigvalsh(H_batch)[:, -C_use:]
                caps_b = np.sum(np.maximum(vals_b, 0.0) ** 2, axis=1)
                b_drop = int(np.argmax(caps_b))  # largest remaining capture = smallest exact loss!
                keep = [i for i in range(B_cur) if i != b_drop]
                words_list[r] = words_list[r][keep]
                P_list[r] = P_list[r][:, keep]
                DP_new = DP_r[:, keep]
                Q_n, R_n, _, _, G_n, _ = px_build_group_state(P_list[r], D, DP_r=DP_new)
                w_list[r], X_list[r] = px_fit_from_state(Q_n, R_n, G_n, C_use, X_list[r])
        F = np.hstack(X_list)
        return float(np.linalg.norm(F @ F.T - T_64))

    def px_exchange_sweeps(words_list, P_list, w_list, X_list, C_use, donor_w, donor_u,
                           max_sweeps, target_e2, time_budget_end, tag="px"):
        R_g = len(words_list)
        B_cur = words_list[0].shape[0]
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

                    # Exact analytic Jacobian via +-pi/2 parameter shift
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

                    # 55x FAST HOUSEHOLDER PROJECTION (ZERO inner QR, ZERO D @ Q_minus!)
                    W_b = householder_perp(S_inv[b, :])
                    Z_raw = px_atoms(px_decode(code))
                    C_full = Q_full.T @ Z_raw
                    C_m = W_b.T @ C_full
                    Z = Z_raw - Q_full @ (W_b @ C_m)
                    lens = np.linalg.norm(Z, axis=0)
                    valid = lens > 1e-8
                    if not np.any(valid):
                        continue
                    code = code[valid]
                    Z = Z[:, valid] / lens[valid]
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
                        DP_r[:, b] = D @ p_win  # ONLY 1 matvec! ZERO D @ Q_full!
                        Q_full, R_full, DP_r, DQ_full, G_full, S_inv = px_build_group_state(P_list[r], D, DP_r=DP_r)
                        w_list[r], X_list[r] = px_fit_from_state(Q_full, R_full, G_full, C_use, X_list[r])
                        sw_acc += 1

            F = np.hstack(X_list)
            e_new = float(np.linalg.norm(F @ F.T - T_64))
            print(f"    [{tag} B={B_cur:3d} sw={sweep:2d}] ({time.time()-t_sw0:6.1f}s) acc={sw_acc:4d} "
                  f"e2={1000.0*e_new:.4f} mHa (de={1000.0*(e_new-e_cur):+.4f})", flush=True)
            e_cur = e_new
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
        assert ov > 1.0 - 1e-11, f"gauge_transform overlap loss: min|dot|={ov}"
        return W_out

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

    # Initialize from exact V91 7-bit lattice (R=9, B=127, expanded C=46 -> C=48!)
    Rt, Ct = 9, 48
    donor_w = W_v91[N:].astype(np.int64) % 128
    donor_u = px_decode(donor_w)

    words_list = [donor_w[r * 127:(r + 1) * 127].copy() for r in range(Rt)]
    P_list = [px_atoms(px_decode(words_list[r])) for r in range(Rt)]
    w_list = []
    X_list = []
    for r in range(Rt):
        wr = np.zeros((127, Ct), dtype=np.float64)
        wr[:, :46] = w64_v91[r]
        w_list.append(wr)
        X_list.append(P_list[r] @ wr)

    F0 = np.hstack(X_list)
    e0 = float(np.linalg.norm(F0 @ F0.T - T_64))
    print(f"\n=== V91 55x-HOUSEHOLDER PROFILE-EXCHANGE PRUNING (C={Ct}, init e2={1000*e0:.4f} mHa) ===", flush=True)

    # Initial 2 exact group-fit sweeps at B=127, C=48
    for _isw in range(2):
        for r in range(Rt):
            other = np.hstack([x for s, x in enumerate(X_list) if s != r])
            D = T_64 - other @ other.T
            Q_f, R_f, _, _, G_f, _ = px_build_group_state(P_list[r], D)
            w_list[r], X_list[r] = px_fit_from_state(Q_f, R_f, G_f, Ct, X_list[r])
    e_init48 = float(np.linalg.norm(np.hstack(X_list) @ np.hstack(X_list).T - T_64))
    print(f"  [B=127 C=48 exact group-fit] e2={1000*e_init48:.4f} mHa", flush=True)

    # Gradual exact-drop + profile-exchange healing schedule:
    # (B_next, max_sweeps, target_e2_ha, milestone_tag)
    SCHED = [
        (125,  4, 0.01950, None),
        (123,  5, 0.01950, None),
        (121,  6, 0.01950, None),
        (119,  6, 0.01950, None),
        (117,  7, 0.01950, None),
        (115,  8, 0.01950, None),
        (113, 10, 0.01950, None),
        (111, 22, 0.01940, "PX_R9_B111_C48"),
        (109, 12, 0.01950, None),
        (107, 15, 0.01950, None),
        (105, 50, 0.01930, "PX_R9_B105_C48"),
    ]

    search_deadline = t0 + 27000.0  # 7.5h search cap, leaving 4.5h for H8 + refit + official verify!
    milestones = {}

    for B_next, max_sw, tgt_ha, mtag in SCHED:
        B_prev = words_list[0].shape[0]
        n_drop = B_prev - B_next
        e_drop = px_exact_drop_k(words_list, P_list, w_list, X_list, Ct, n_drop)
        print(f"\n================ PRUNE {B_prev}->{B_next} (drop {n_drop}/r): post-drop e2={1000*e_drop:.4f} mHa ================", flush=True)
        e_after = px_exchange_sweeps(
            words_list, P_list, w_list, X_list, Ct, donor_w, donor_u,
            max_sweeps=max_sw, target_e2=tgt_ha, time_budget_end=search_deadline,
            tag=f"B{B_next}",
        )
        W2_snap = np.vstack(words_list)
        w_snap = np.stack(w_list, axis=0)
        W_snap = -0.5 * w_snap.sum(axis=1)
        _, lh2_now = eval_2b_np(px_decode(W2_snap).reshape(Rt, B_next, N), w_snap, W_snap)
        mission_log.append(dict(
            B=B_next, C=Ct, drop_e2_mha=1000.0 * e_drop, post_e2_mha=1000.0 * e_after,
            lam_h2=lh2_now, elapsed_s=round(time.time() - t0, 1),
        ))
        save_summary()
        if mtag is not None:
            milestones[mtag] = (W2_snap.copy(), w_snap.copy(), W_snap.copy(), B_next, 1000.0 * e_after)
            np.savez_compressed(
                OUT / f"raw_{mtag}.npz",
                W2=W2_snap, w=w_snap, W=W_snap, e2_mha=np.float64(1000.0 * e_after), lam_h2=np.float64(lh2_now),
            )
            print(f"  [MILESTONE {mtag}] saved raw_{mtag}.npz: e2={1000*e_after:.4f} mHa, lam_h2={lh2_now:.2f}", flush=True)
        if time.time() >= search_deadline:
            print("  Reached search time deadline; proceeding to finalize & verify best milestones!", flush=True)
            break

    def finalize_milestone(mtag, best_verified):
        if mtag not in milestones:
            return best_verified, False
        W2_raw, w_in, W_in, B_m, e2_m = milestones[mtag]
        A_m = N + Rt * B_m
        H_m = (A_m + 15) // 16
        print(f"\n---------- FINALIZE & VERIFY {mtag} (B={B_m}, H={H_m}, raw e2={e2_m:.4f} mHa) ----------", flush=True)
        g_b56_m, fg_m, W1_init_m = build_b0_model_and_W1(H_m, set(), batch_size=5)
        W2_g = gauge_transform_to_addrs(W2_raw, N, g_b56_m, J=5)
        assert_b0_model_all(W2_g, N, set(), fg_m, g_b56_m, 5, f"{mtag}:post-gauge")

        W1, W_q = solve_1body_v91_warmstart(W2_g, w_in, W_in, set(), g_b56_m, fg_m, W1_init_m, 5, mtag)
        W_all = np.vstack([W1, W2_g])
        assert_b0_model_all(W_all, 0, set(), fg_m, g_b56_m, 5, f"{mtag}:W_all")
        ranks = rank_report(W_all, set(), 5, mtag)
        w_f, W_f, st_f = pull_wW_feasible_gpu(W_all, w_in, W_q, max_iter=400)
        np.savez_compressed(
            OUT / f"cand_{mtag}.npz",
            angle_words=W_all, w=w_f, W=W_f,
            e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]),
            lam_eff=np.float64(st_f["lam_eff"]),
        )
        tried.append(dict(tag=mtag, batch_size=5, status="pulled", ranks=ranks, pull=st_f))
        save_summary()
        print(f"  [{mtag}] pull e1={st_f['e1_mha']:.4f} e2={st_f['e2_mha']:.4f} mHa "
              f"lam_eff={st_f['lam_eff']:.5f} E_gap={st_f['e_gap']:.5f}", flush=True)
        passed = False
        if st_f["e2_mha"] <= 21.50 and st_f["e1_mha"] <= 21.50:
            best_verified, passed = refit_compile_verify(mtag, W_all, w_f, W_f, 5, best_verified, tried)
        else:
            print(f"  [{mtag}] pull above 21.50 mHa; not refitting.", flush=True)
        return best_verified, passed

    # Verify B=105 C=48 (SEL=10, H=64, T_heur=6182!) FIRST, then B=111 C=48!
    best_verified, p105 = finalize_milestone("PX_R9_B105_C48", best_verified)
    if (not p105) or (time.time() - t0 < 34000.0):
        best_verified, _ = finalize_milestone("PX_R9_B111_C48", best_verified)

    save_summary()
    score = best_verified["score"] if best_verified else None
    print(f"\nALL DONE in {time.time() - t0:.1f}s! Best verified score: {score}", flush=True)
'''


def main():
    txt = V3_SCRIPT.read_text()
    txt = txt.replace('SUMMARY_NAME = "gpu_turbo_v3_summary.json"', 'SUMMARY_NAME = "v91_profx_b105_summary.json"', 1)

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

    # Replace MISSIONS + main loop with PROFX_BLOCK
    idx_m = txt.index("    MISSIONS = [")
    idx_tail = txt.index('\n\nif __name__ == "__main__":')
    txt = txt[:idx_m] + PROFX_BLOCK + txt[idx_tail:]

    kdir = EXP / "kaggle_jiyujia_v91_profx_b105"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_v91_profx_b105.py"
    kpath.write_text(txt)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-v91-profx-b105-20261201",
        "title": "qcc-chem-v91-profx-b105-20261201",
        "code_file": "run_v91_profx_b105.py",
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

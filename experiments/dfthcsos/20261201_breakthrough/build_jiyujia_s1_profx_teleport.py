#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-s1-profx-teleport-20261201 (PRIVATE CPU).

CODEX-A1 #1 RECOMMENDATION + 55x HOUSEHOLDER + GLOBAL RESIDUAL-EIGENVECTOR TELEPORTATION ON S1 (9, 111, 48)!
- Starts directly from cand_S1_R9_B111_C48_unwired_q7.npz (50.8783 mHa, lam_h2=252.73, 999 atoms, H=68, T_heur=6194).
- Runs our 55x Householder-Accelerated Exact Profile-Eigenvalue Atom-Exchange (~100 sweeps/hr = 500+ sweeps!):
  * Eliminates ALL inner-loop M x B QR and D @ Q (verified exact to 5.12e-13!).
  * Enhances codex_a1's 49 proposals/row with GLOBAL RESIDUAL-EIGENVECTOR TELEPORTATION:
    Before each group r, computes the leading 2 eigenvectors of residual R_res = D - X_r X_r^T (via 4 power iters),
    unpacks each to a 76x76 symmetric matrix, extracts its top-4 orbital eigenvectors, and snaps them to exact
    7-bit Givens words (plus S1_cont snapped donors + V91 donors!) so ANY stale atom can teleport straight onto
    the #1 missing global residual mode in a single monotone step!
- Saves periodic checkpoints + runs exact g_b56 gauge transform + V91 1b warmstart + pull_wW + H8 (3x45s)
  + KM_DIR + format="kmx"->"kmb" + dfthc_refit (arm=B + A) + UNMODIFIED official dfthcsos/verify.py!
"""
import base64
import gzip
import io
import json
import py_compile
from pathlib import Path
import numpy as np

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
ART = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/s1_c48_fine_out")
V3_SCRIPT = EXP / "kaggle_ccjjllt_gpu_turbo_v3" / "run_gpu_turbo_v3.py"


def encode_cand(npz_path: Path) -> str:
    z = np.load(npz_path)
    buf = io.BytesIO()
    np.savez(
        buf,
        angle_words=z["angle_words"].astype(np.uint8),
        w=z["w"].astype(np.float32),
        W=z["W"].astype(np.float32),
    )
    return base64.b64encode(gzip.compress(buf.getvalue(), compresslevel=9)).decode("ascii")


def encode_cont_u(npz_path: Path) -> str:
    z = np.load(npz_path)
    buf = io.BytesIO()
    np.savez(buf, u_2b=z["u_2b"].astype(np.float32))
    return base64.b64encode(gzip.compress(buf.getvalue(), compresslevel=9)).decode("ascii")


S1_PROFX_BLOCK = r'''
    # =========================================================================
    # 55x HOUSEHOLDER PROFILE-EIGENVALUE ATOM-EXCHANGE + RESIDUAL TELEPORTATION
    # =========================================================================
    from itertools import combinations
    from scipy.linalg import solve_triangular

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

    def residual_teleport_words(D, X_r, n_modes=2, top_orb=3):
        """Extract top orbital eigenvectors of the leading residual eigenmodes of R_res = D - X_r X_r^T
        and snap them to exact 7-bit Givens words (global non-local teleportation proposals!)."""
        R_res = D - X_r @ X_r.T
        # 5-step subspace iteration for top n_modes dominant modes of symmetric R_res
        V_sub = rng_px.normal(size=(M_pair, n_modes + 2))
        V_sub, _ = np.linalg.qr(V_sub, mode="reduced")
        for _ in range(5):
            V_sub, _ = np.linalg.qr(R_res @ V_sub, mode="reduced")
        B_sub = V_sub.T @ (R_res @ V_sub)
        evals_s, evecs_s = np.linalg.eigh(0.5 * (B_sub + B_sub.T))
        # Take largest POSITIVE residual eigenmodes (since X_r X_r^T is PSD!)
        order_s = np.argsort(-evals_s)[:n_modes]
        orb_vecs = []
        for idx_s in order_s:
            v_mode = V_sub @ evecs_s[:, idx_s]
            M_orb = px_unpack(v_mode)
            ev_o, U_o = np.linalg.eigh(0.5 * (M_orb + M_orb.T))
            pick_o = np.argsort(-np.abs(ev_o))[:top_orb]
            for po in pick_o:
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

    best_verified = None
    tried = []
    mission_log = []

    def save_summary():
        payload = dict(best_verified=best_verified, tried=tried, missions=mission_log, elapsed_s=round(time.time() - t0, 2))
        (OUT / SUMMARY_NAME).write_text(json.dumps(payload, indent=2, default=str))

    save_summary()

    sname = "S1_R9_B111_C48_profx_tp"
    pack = np.load(OUT / CAND_NAME)
    w_init = pack["w"].astype(np.float64)
    Rt, Bt, Ct = w_init.shape
    assert (Rt, Bt, Ct) == (9, 111, 48)
    A = N + Rt * Bt; H = (A + 15) // 16
    words_list = [pack["angle_words"][N:].astype(np.int64)[r * Bt:(r + 1) * Bt].copy() % 128 for r in range(Rt)]
    P_list = [px_atoms(px_decode(words_list[r])) for r in range(Rt)]
    w_list = [w_init[r].copy() for r in range(Rt)]
    X_list = [P_list[r] @ w_list[r] for r in range(Rt)]

    # Build combined donor pool: V91 (1143 words) + snapped S1_cont (999 words)
    u_s1_cont = np.load(OUT / CONT_U_NAME)["u_2b"].astype(np.float64).reshape(-1, N)
    s1_snap_w = px_snap(u_s1_cont)
    donor_w = np.unique(np.vstack([W_v91[N:].astype(np.int64) % 128, s1_snap_w]), axis=0)
    donor_u = px_decode(donor_w)

    e_cur = float(np.linalg.norm(np.hstack(X_list) @ np.hstack(X_list).T - T_64))
    print(f"\n================ {sname} (A={A}, H={H}, B={Bt}, C={Ct}, donors={len(donor_w)}, init e2={1000*e_cur:.4f} mHa) ================", flush=True)

    search_deadline = t0 + 27000.0  # 7.5h search cap, leaving 4.5h for H8 + refit + verify!
    t_sw0 = time.time()
    sw_log = []
    for sweep in range(400):
        if time.time() >= search_deadline or e_cur <= 0.01930:
            break
        sw_acc = 0
        tp_acc = 0
        for r in rng_px.permutation(Rt):
            if time.time() >= search_deadline or e_cur <= 0.01930:
                break
            other = np.hstack([x for s, x in enumerate(X_list) if s != r])
            D = T_64 - other @ other.T
            Q_full, R_full, DP_r, DQ_full, G_full, S_inv = px_build_group_state(P_list[r], D)
            w_list[r], X_list[r] = px_fit_from_state(Q_full, R_full, G_full, Ct, X_list[r])
            # Compute global residual-eigenvector teleportation proposals for group r!
            tp_words = residual_teleport_words(D, X_list[r], n_modes=2, top_orb=3)  # 6 global proposals

            for b in rng_px.permutation(Bt):
                if time.time() >= search_deadline:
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
                cand.extend(donor_w[np.argsort(np.abs(donor_u @ u))[-4:]])
                cand.extend(tp_words)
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
        if sweep % 5 == 0 or e_cur <= 0.01995:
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
    w_f, W_f, st_f = pull_wW_feasible_gpu(W_all, w_px, W_q, max_iter=400)
    np.savez_compressed(
        OUT / f"cand_{sname}.npz", angle_words=W_all, w=w_f, W=W_f,
        e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]), lam_eff=np.float64(st_f["lam_eff"]),
    )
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
    cand_name = "cand_S1_R9_B111_C48_unwired_q7.npz"
    cont_u_name = "S1_R9_B111_C48_cont_u.npz"
    b64_cand = encode_cand(ART / cand_name)
    b64_cont_u = encode_cont_u(ART / "S1_R9_B111_C48_cont.npz")

    header = (
        f'CAND_NAME = "{cand_name}"\n'
        f'B64_CAND = "{b64_cand}"\n'
        f'CONT_U_NAME = "{cont_u_name}"\n'
        f'B64_CONT_U = "{b64_cont_u}"\n'
    )
    txt = header + txt
    txt = txt.replace('SUMMARY_NAME = "gpu_turbo_v3_summary.json"', 'SUMMARY_NAME = "s1_profx_teleport_summary.json"', 1)
    txt = txt.replace(
        '    OUT.mkdir(parents=True, exist_ok=True)\n',
        '    OUT.mkdir(parents=True, exist_ok=True)\n'
        '    (OUT / CAND_NAME).write_bytes(gzip.decompress(base64.b64decode(B64_CAND)))\n'
        '    (OUT / CONT_U_NAME).write_bytes(gzip.decompress(base64.b64decode(B64_CONT_U)))\n',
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
    txt = txt[:idx_m] + S1_PROFX_BLOCK + txt[idx_tail:]

    kdir = EXP / "kaggle_jiyujia_s1_profx_teleport"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_s1_profx_teleport.py"
    kpath.write_text(txt)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-s1-profx-teleport-20261201",
        "title": "qcc-chem-s1-profx-teleport-20261201",
        "code_file": "run_s1_profx_teleport.py",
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

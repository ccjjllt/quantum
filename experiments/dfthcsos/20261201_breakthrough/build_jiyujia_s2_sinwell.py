#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-s2-sinwell-b105-20261201 (PRIVATE CPU).

ORTHOGONAL BREAKTHROUGH: JOINT 70,875-ANGLE SMOOTH SINE-WELL LATTICE HOMOTOPY!
- Targets S2 (9, 105, 48) SEL=10, H=64, Q5=405, T_heur=6182 (-318 T!) -> H8 unwired ~220 T/slot
  -> T_total ~ 12,782 (-326 T BELOW V91 EVEN COMPLETELY UNWIRED! Score ~240M-243M!).
- Mathematical insight:
  1. Uses depth-7 vectorized binary-tree Givens decoder (7 vectorized ops instead of 75 loop steps!).
  2. Smooth upper-bound hinge barrier 1e-6 * relu(lam_h2 - 270.0)^2 (ZERO drag below 270!).
  3. Smooth periodic 7-bit lattice potential mu * sum(sin^2(64 * theta)) annealed over 9 stages
     (mu = 3e-8 .. 3e-4): ALL 70,875 Givens angles + (w, W) co-adapt JOINTLY into exact 7-bit wells
     with automatic gradient-sensitivity ordering (NO Batch-1 quantization cliff!).
  4. Tracks exact snapped e2 after EVERY mu stage and keeps the global best snapped lattice point.
  5. Exact Givens g_b56 gauge transform (err ~ 6.66e-16, ZERO quantization loss!) enforces exact
     (w>>5)^(w>>6) == g_b56[low, j%5] on the best snapped 7-bit lattice point!
  6. Fast FP32-screened uniform-per-slot Rank-2 CD (8 rounds) + V91 1b warmstart + H8 (3 seeds x 45s)
     + KM_DIR + format="kmx"->"kmb" + dfthc_refit (B+A) + UNMODIFIED official dfthcsos/verify.py!
"""
import base64
import gzip
import io
import json
import py_compile
from pathlib import Path
import numpy as np

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
ART = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/s2_sinwell_b105_out")
V3_SCRIPT = EXP / "kaggle_ccjjllt_gpu_turbo_v3" / "run_gpu_turbo_v3.py"


def encode_ckpt_f32(npz_path: Path) -> str:
    z = np.load(npz_path)
    buf = io.BytesIO()
    np.savez(buf, u_2b=z["u_2b"].astype(np.float32), w=z["w"].astype(np.float32), W=z["W"].astype(np.float32))
    return base64.b64encode(gzip.compress(buf.getvalue(), compresslevel=9)).decode("ascii")


SINWELL_BLOCK = r'''
    # =========================================================================
    # DEPTH-7 VECTORIZED GIVENS DECODER + SMOOTH SINE-WELL LATTICE HOMOTOPY
    # =========================================================================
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
    print(f"  Depth-{len(TREE_LEVELS_T)} vectorized Givens tree ready: sizes={[len(lv) for lv in _tree_levels]}", flush=True)

    def decode_theta_torch_fast(th):
        cs = torch.cos(th)
        sn = torch.sin(th)
        v = torch.zeros((th.shape[0], N), dtype=th.dtype, device=th.device)
        v[:, 0] = 1.0
        for js_t, ps_t, cs_t in TREE_LEVELS_T:
            vp = v[:, ps_t]
            vc = v[:, cs_t]
            c_l = cs[:, js_t]
            s_l = sn[:, js_t]
            v_next = v.clone()
            v_next[:, ps_t] = c_l * vp - s_l * vc
            v_next[:, cs_t] = s_l * vp + c_l * vc
            v = v_next
        return v

    def gauge_transform_to_addrs(W_rows, addr_offset, g_b56_cur, J=5):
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
        ov = np.min(np.abs(np.sum(u_rows * u_chk, axis=1)))
        assert ov > 1.0 - 1e-11, f"gauge_transform overlap loss: min|dot|={ov}"
        return W_out

    def run_sinwell_homotopy(u_init, w_init, W_init, lam_cap=270.0, tag="sinwell"):
        Rt, Bt, Ct = w_init.shape
        N2 = Rt * Bt
        # Encode continuous unit vectors (FP64-renormalized) to exact continuous Givens angles (free b56=0 gauge)
        u_flat64 = u_init.reshape(N2, N).astype(np.float64)
        u_flat64 = u_flat64 / np.maximum(np.linalg.norm(u_flat64, axis=-1, keepdims=True), 1e-12)
        g_zero = np.zeros((16, 5), dtype=np.int64)
        th0, _ = encode_with_g56_cont_J(u_flat64, g_zero, addr_offset=N)
        u_chk = decode_theta_torch_fast(torch.from_numpy(th0).to(DEV)).detach().cpu().numpy()
        ov0 = float(np.min(np.abs(np.sum(u_flat64 * u_chk, axis=1))))
        e2_0, lh2_0 = eval_2b_np(u_chk.reshape(Rt, Bt, N), w_init, W_init)
        print(f"  [{tag}] Givens angle encode check: min|dot|={ov0:.15f}, e2={e2_0:.4f} mHa, lam_h2={lh2_0:.2f}", flush=True)
        assert ov0 > 1.0 - 1e-5, f"Givens angle encode failed: min|dot|={ov0}"

        th_cur = th0.astype(np.float32).copy()
        w_cur = w_init.astype(np.float32).copy()
        W_cur = W_init.astype(np.float32).copy()

        best_snap = [1e9, None, None, None, 0.0, 0.0]  # (e2_snap, W2_raw, w64, W64, lh2, mu)
        # Anneal mu over 9 geometric levels: per-angle force = 64 * mu * sin(128 * theta)
        MU_SCHED = [
            (3e-8, 700),
            (1e-7, 700),
            (3e-7, 800),
            (1e-6, 900),
            (3e-6, 900),
            (1e-5, 900),
            (3e-5, 900),
            (1e-4, 800),
            (3e-4, 700),
        ]
        t_h = time.time()
        stage_log = []

        for si, (mu_val, n_ev) in enumerate(MU_SCHED):
            th_p = torch.nn.Parameter(torch.from_numpy(th_cur.copy()).to(DEV))
            w_p = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
            W_p = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
            opt = torch.optim.LBFGS(
                [th_p, w_p, W_p], lr=1.0,
                max_iter=n_ev, max_eval=int(n_ev * 1.05),
                tolerance_grad=1e-10, tolerance_change=1e-12,
                history_size=40, line_search_fn="strong_wolfe",
            )
            bl = [1e30]
            bst = [(th_cur.copy(), w_cur.copy(), W_cur.copy())]
            cnt = [0]

            def clos():
                opt.zero_grad()
                u_n = decode_theta_torch_fast(th_p).view(Rt, Bt, N)
                P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_t32[None, None, :]
                X_rc = torch.einsum("rbm,rbc->rcm", P, w_p)
                Xf = X_rc.reshape(Rt * Ct, M_pair)
                S_res = Xf.T @ Xf - T_t32
                e2_sq = torch.sum(S_res * S_res)
                wB = W_p + torch.sum(w_p, dim=1)
                lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w_p, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
                sin_pen = torch.sum(torch.sin(64.0 * th_p) ** 2)
                loss = e2_sq + 1e-6 * (torch.relu(lh2_sm - lam_cap) ** 2) + mu_val * sin_pen
                loss.backward()
                cnt[0] += 1
                lv = float(loss.detach().item())
                if np.isfinite(lv) and lv < bl[0]:
                    bl[0] = lv
                    bst[0] = (
                        th_p.detach().cpu().numpy().copy(),
                        w_p.detach().cpu().numpy().copy(),
                        W_p.detach().cpu().numpy().copy(),
                    )
                return loss

            try:
                opt.step(clos)
            except Exception as exc:
                print(f"    [{tag} mu={mu_val:.1e}] LBFGS early stop: {exc}", flush=True)
            th_cur, w_cur, W_cur = bst[0]
            del opt, th_p, w_p, W_p

            # Evaluate BOTH continuous and exact hard-snapped 7-bit lattice e2
            th64 = th_cur.astype(np.float64)
            u_cont = decode_theta_np(th64).reshape(Rt, Bt, N)
            e2_c, lh2_c = eval_2b_np(u_cont, w_cur.astype(np.float64), W_cur.astype(np.float64))
            W2_snap = np.round(th64 / SCALE_RAD).astype(np.int64) % 128
            u_snap = decode_theta_np(W2_snap.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
            e2_s, lh2_s = eval_2b_np(u_snap, w_cur.astype(np.float64), W_cur.astype(np.float64))
            mean_sin2 = float(np.mean(np.sin(64.0 * th64) ** 2))
            max_rad_err = float(np.max(np.abs(((th64 / SCALE_RAD) - np.round(th64 / SCALE_RAD)) * SCALE_RAD)))
            print(f"    [{tag} s={si} mu={mu_val:.1e} ev={cnt[0]:4d}] ({time.time()-t_h:6.1f}s) "
                  f"e2_cont={e2_c:.4f} e2_snap={e2_s:.4f} mHa lam_h2={lh2_s:.2f} "
                  f"mean_sin2={mean_sin2:.4f} max_dth={max_rad_err:.4f}", flush=True)
            stage_log.append(dict(stage=si, mu=mu_val, evals=cnt[0], e2_cont=e2_c, e2_snap=e2_s,
                                  lam_h2=lh2_s, mean_sin2=mean_sin2, max_dth=max_rad_err))
            if e2_s < best_snap[0]:
                best_snap = [e2_s, W2_snap.copy(), w_cur.astype(np.float64).copy(), W_cur.astype(np.float64).copy(), lh2_s, mu_val]
            # Early stop if already completely snapped to lattice
            if mean_sin2 < 1e-4 and abs(e2_s - e2_c) < 0.05:
                print(f"    [{tag}] fully locked onto 7-bit lattice (mean_sin2={mean_sin2:.2e})!", flush=True)
                break

        print(f"  [{tag}] BEST SNAPPED: e2_snap={best_snap[0]:.4f} mHa (at mu={best_snap[5]:.1e}, lam_h2={best_snap[4]:.2f})", flush=True)
        return best_snap[1], best_snap[2], best_snap[3], stage_log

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

    sname, Rt, Bt, Ct = "S2_R9_B105_C48_sinwell", 9, 105, 48
    A = N + Rt * Bt
    H = (A + 15) // 16
    sel = (A - 1).bit_length()
    print(f"\n================ {sname} (A={A}, H={H}, sel={sel}, C={Ct}, T_heur=6182!) ================", flush=True)

    p_in = locate_npz("S2_R9_B105_C48_sinwell_cont.npz")
    u_c, w_c, W_c = load_cont(p_in, Rt, Bt, Ct)
    e2_0, lh2_0 = eval_2b_np(u_c, w_c, W_c)
    print(f"  [{sname}] loaded {p_in}: e2={e2_0:.4f} mHa, lam_h2={lh2_0:.2f}", flush=True)

    # Stage 1: Quick extra continuous polish from 19.96 mHa with smooth hinge barrier relu(lam_h2 - 270)^2
    u_c, w_c, W_c, e2_c, lh2_c, ev_c = run_lbfgs_phase(u_c, w_c, W_c, 0.0, 1200, False, f"{sname} CONT-HINGE")
    np.savez_compressed(OUT / f"{sname}_cont2.npz", u_2b=u_c, w=w_c, W=W_c, e2_mha=np.float64(e2_c), lam_h2=np.float64(lh2_c))
    print(f"  [{sname}] after CONT-HINGE ({ev_c} ev): e2={e2_c:.4f} mHa, lam_h2={lh2_c:.2f}", flush=True)

    # Stage 2: Joint 70,875-angle sine-well lattice homotopy!
    W2_raw, w_s, W_s, stage_log = run_sinwell_homotopy(u_c, w_c, W_c, lam_cap=LAM_CAP, tag=sname)

    # Stage 3: Exact Givens g_b56 gauge transform (err ~ 6.66e-16) + 8 rounds fast Rank-2 CD!
    g_b56_cur, fg_dict, W1_init = build_b0_model_and_W1(H, set(), batch_size=5)
    W2_q = gauge_transform_to_addrs(W2_raw, N, g_b56_cur, J=5)
    assert_b0_model_all(W2_q, N, set(), fg_dict, g_b56_cur, 5, f"{sname}:post-gauge")

    W2_p, w_p, W_p = polish_2b_1by1_gpu(W2_q, w_s, W_s, set(), g_b56_cur, batch_size=5, rounds=8)
    assert_b0_model_all(W2_p, N, set(), fg_dict, g_b56_cur, 5, f"{sname}:post-cd")

    W1, W_q = solve_1body_v91_warmstart(W2_p, w_p, W_p, set(), g_b56_cur, fg_dict, W1_init, 5, sname)
    W_all = np.vstack([W1, W2_p])
    assert_b0_model_all(W_all, 0, set(), fg_dict, g_b56_cur, 5, f"{sname}:W_all")
    ranks = rank_report(W_all, set(), 5, sname)
    w_f, W_f, st_f = pull_wW_feasible_gpu(W_all, w_p, W_q, max_iter=350)
    np.savez_compressed(
        OUT / f"cand_{sname}.npz",
        angle_words=W_all, w=w_f, W=W_f,
        e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]),
        lam_eff=np.float64(st_f["lam_eff"]),
    )
    mission_log.append(dict(name=sname, cont_e2=e2_c, cont_lam_h2=lh2_c, stages=stage_log, pull=st_f))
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
    ckpt_name = "S2_R9_B105_C48_sinwell_cont.npz"
    b64_ckpt = encode_ckpt_f32(ART / ckpt_name)

    header = (
        'LAM_CAP = 270.0\nHINGE_BETA = 1e-6\n'
        f'CKPT_NAME = "{ckpt_name}"\n'
        f'B64_CKPT = "{b64_ckpt}"\n'
    )
    txt = header + txt
    txt = txt.replace('SUMMARY_NAME = "gpu_turbo_v3_summary.json"', 'SUMMARY_NAME = "s2_sinwell_b105_summary.json"', 1)
    txt = txt.replace(
        '    OUT.mkdir(parents=True, exist_ok=True)\n',
        '    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / CKPT_NAME).write_bytes(gzip.decompress(base64.b64decode(B64_CKPT)))\n',
        1,
    )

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

    # Fix 2: Explicit format="kmx" -> format="kmb"
    old_kmb = 'kickmix.Circuit.from_file(str(kp)).to_file(str(dest / f"angle_k_{sk}.kmb"))'
    new_kmb = 'kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(dest / f"angle_k_{sk}.kmb"), format="kmb")'
    assert old_kmb in txt, "old_kmb not found"
    txt = txt.replace(old_kmb, new_kmb, 1)

    # Fix 3: Smooth upper-bound hinge barrier in run_lbfgs_phase & polish_2b_1by1_gpu
    old_lbfgs_loss = """            if alpha_lam > 0.0:
                wB = Wp + torch.sum(wp, dim=1)
                lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(wp, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
                loss = e2_sq + alpha_lam * lh2_sm
            else:
                loss = e2_sq"""
    new_lbfgs_loss = """            wB = Wp + torch.sum(wp, dim=1)
            lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(wp, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
            loss = e2_sq + HINGE_BETA * (torch.relu(lh2_sm - LAM_CAP) ** 2)"""
    assert old_lbfgs_loss in txt
    txt = txt.replace(old_lbfgs_loss, new_lbfgs_loss, 1)
    txt = txt.replace("if cnt[0] % (1000 if not use_fp64 else 300) == 0:", "if cnt[0] % (500 if not use_fp64 else 200) == 0:", 1)
    txt = txt.replace("                loss = e2_sq + alpha_w * lh2_sm", "                loss = e2_sq + HINGE_BETA * (torch.relu(lh2_sm - LAM_CAP) ** 2)", 1)

    # Fix 4: Fast FP32-screened uniform-per-slot Rank-2 CD (1 sweep/rd, _step_try=2, exact FP64 verify)
    old_cd_loop = """            for sw in range(2):
                # Optional gradient screening on CPU so each sweep takes ~15s instead of 80s
                if top_ang_k < (N - 1):
                    th_g = torch.nn.Parameter(torch.from_numpy(W2.astype(np.float64) * SCALE_RAD).to(DEV))
                    u_g = decode_theta_torch(th_g).reshape(Rt, Bt, N)
                    P_g = (u_g[:, :, pr_t] * u_g[:, :, pc_t]) * ps_t64[None, None, :]
                    X_g = torch.einsum("rbm,rbc->rcm", P_g, w_t).reshape(Rt * Ct, M_pair)
                    torch.sum((X_g.T @ X_g - T_t64) ** 2).backward()
                    g_abs = np.abs(th_g.grad.detach().cpu().numpy())
                    del th_g, u_g, P_g, X_g
                else:
                    g_abs = None
                sw_acc = 0
                with torch.no_grad():
                    for idx in order:
                        r = int(idx) // Bt; b = int(idx) % Bt
                        w_rb = w_t[r, b]
                        alpha_rb = float(torch.dot(w_rb, w_rb).item())
                        if alpha_rb < 1e-14:
                            continue
                        low = int(lows2[idx])
                        j_list = range(N - 1) if g_abs is None else np.argsort(-g_abs[idx])[:top_ang_k]
                        for _step_try in range(3):
                            w_row = W2[idx]
                            cand_list = []
                            cand_meta = []
                            for j in j_list:
                                j = int(j)
                                w0 = int(w_row[j]); st = int(step_col[j]); wb56 = int(g_b56_cur[low, j % J])
                                for sgn in (-1, 1):
                                    wn = (w0 + sgn * st) % 128
                                    if (((wn >> 5) ^ (wn >> 6)) & 1) != wb56:
                                        continue
                                    if st == 2 and (wn & 1) != (w0 & 1):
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
                            dP = P_c - P_t[r, b][None, :]  # (K, M_pair)
                            z = X_rc_t[r].T @ w_rb          # (M_pair,)
                            z_z = torch.dot(z, z)
                            s_d = dP @ S_res_t              # (K, M_pair) batched FP64 GEMM!
                            z_sd = s_d @ z                  # (K,)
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
                            if best_d < -1e-11:
                                j_win, wn_win = cand_meta[best_k]
                                W2[idx, j_win] = wn_win
                                dP_win = dP[best_k]
                                P_t[r, b] = P_c[best_k]
                                X_rc_t[r] = X_rc_t[r] + torch.outer(w_rb, dP_win)
                                S_res_t = S_res_t + torch.outer(z, dP_win) + torch.outer(dP_win, z) + alpha_rb * torch.outer(dP_win, dP_win)
                                sw_acc += 1
                            else:
                                break"""
    new_cd_loop = """            for sw in range(1):
                th_g = torch.nn.Parameter(torch.from_numpy(W2.astype(np.float64) * SCALE_RAD).to(DEV))
                u_g = decode_theta_torch(th_g).reshape(Rt, Bt, N)
                P_g = (u_g[:, :, pr_t] * u_g[:, :, pc_t]) * ps_t64[None, None, :]
                X_g = torch.einsum("rbm,rbc->rcm", P_g, w_t).reshape(Rt * Ct, M_pair)
                torch.sum((X_g.T @ X_g - T_t64) ** 2).backward()
                g_abs = np.abs(th_g.grad.detach().cpu().numpy())
                del th_g, u_g, P_g, X_g
                S_res_f32 = S_res_t.to(torch.float32)
                sw_acc = 0
                with torch.no_grad():
                    for idx in order:
                        r = int(idx) // Bt; b = int(idx) % Bt
                        w_rb = w_t[r, b]
                        alpha_rb = float(torch.dot(w_rb, w_rb).item())
                        if alpha_rb < 1e-14:
                            continue
                        low = int(lows2[idx])
                        j_list = [5 * _k + int(_s) for _k in range(15)
                                  for _s in np.argsort(-g_abs[idx, 5 * _k:5 * _k + 5])[:2]]
                        for _step_try in range(2):
                            w_row = W2[idx]
                            cand_list = []
                            cand_meta = []
                            for j in j_list:
                                j = int(j)
                                w0 = int(w_row[j]); st = int(step_col[j]); wb56 = int(g_b56_cur[low, j % J])
                                for sgn in (-1, 1):
                                    wn = (w0 + sgn * st) % 128
                                    if (((wn >> 5) ^ (wn >> 6)) & 1) != wb56:
                                        continue
                                    if st == 2 and (wn & 1) != (w0 & 1):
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
                                dP_win = dP[best_k]
                                s_d_ex = S_res_t @ dP_win
                                exact_d = (
                                    4.0 * float(torch.dot(z, s_d_ex).item())
                                    + 2.0 * alpha_rb * float(torch.dot(dP_win, s_d_ex).item())
                                    + 2.0 * (float(z_z.item()) * float(torch.dot(dP_win, dP_win).item()) + float(torch.dot(z, dP_win).item()) ** 2)
                                    + 4.0 * alpha_rb * float(torch.dot(z, dP_win).item()) * float(torch.dot(dP_win, dP_win).item())
                                    + (alpha_rb * alpha_rb) * (float(torch.dot(dP_win, dP_win).item()) ** 2)
                                )
                                if exact_d < -1e-11:
                                    j_win, wn_win = cand_meta[best_k]
                                    W2[idx, j_win] = wn_win
                                    P_t[r, b] = P_c[best_k]
                                    X_rc_t[r] = X_rc_t[r] + torch.outer(w_rb, dP_win)
                                    S_res_t = S_res_t + torch.outer(z, dP_win) + torch.outer(dP_win, z) + alpha_rb * torch.outer(dP_win, dP_win)
                                    sw_acc += 1
                                    if (sw_acc & 15) == 0:
                                        S_res_f32 = S_res_t.to(torch.float32)
                                else:
                                    break
                            else:
                                break"""
    assert old_cd_loop in txt
    txt = txt.replace(old_cd_loop, new_cd_loop, 1)

    # Fix 5: Expand C=46 -> C=48
    old_load = """    def load_cont(path, Rt, Bt, Ct):
        z = np.load(path)
        u = np.ascontiguousarray(z["u_2b"], dtype=np.float64)
        w = np.ascontiguousarray(z["w"], dtype=np.float64)
        W = np.ascontiguousarray(z["W"], dtype=np.float64)
        if u.shape != (Rt, Bt, N) or w.shape != (Rt, Bt, Ct) or W.shape != (Rt, Ct):
            raise ValueError(f"shape mismatch in {path}: u{u.shape} w{w.shape} W{W.shape}")
        u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        return u, w, W"""
    new_load = """    def load_cont(path, Rt, Bt, Ct):
        z = np.load(path)
        u = np.ascontiguousarray(z["u_2b"], dtype=np.float64)
        w_in = np.ascontiguousarray(z["w"], dtype=np.float64)
        W_in = np.ascontiguousarray(z["W"], dtype=np.float64)
        if u.shape != (Rt, Bt, N):
            raise ValueError(f"u shape mismatch in {path}: {u.shape}")
        if w_in.shape[2] < Ct:
            C0 = w_in.shape[2]
            w = np.zeros((Rt, Bt, Ct), dtype=np.float64)
            W = np.zeros((Rt, Ct), dtype=np.float64)
            w[:, :, :C0] = w_in; W[:, :C0] = W_in
            rng_p = np.random.default_rng(42)
            w[:, :, C0:] = rng_p.normal(0.0, 2e-2, size=(Rt, Bt, Ct - C0))
            W[:, C0:] = -0.5 * w[:, :, C0:].sum(axis=1)
        else:
            w, W = w_in, W_in
        u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        return u, w, W"""
    assert old_load in txt
    txt = txt.replace(old_load, new_load, 1)

    # Fix 6: 3-seed x 45s H8 compile
    txt = txt.replace("time_limit=60.0, seed=si * 19 + sk", "time_limit=45.0, seed=si * 19 + sk", 1)
    txt = txt.replace(
        'best_t = int(st_h8["toffolis"])\n                        best_kmx = kmx_txt\n                        break',
        'best_t = int(st_h8["toffolis"])\n                        best_kmx = kmx_txt',
        1,
    )

    # Replace MISSIONS + main loop with SINWELL_BLOCK
    idx_m = txt.index("    MISSIONS = [")
    idx_tail = txt.index('\n\nif __name__ == "__main__":')
    txt = txt[:idx_m] + SINWELL_BLOCK + txt[idx_tail:]

    kdir = EXP / "kaggle_jiyujia_s2_sinwell_b105"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_s2_sinwell_b105.py"
    kpath.write_text(txt)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-s2-sinwell-b105-20261201",
        "title": "qcc-chem-s2-sinwell-b105-20261201",
        "code_file": "run_s2_sinwell_b105.py",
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

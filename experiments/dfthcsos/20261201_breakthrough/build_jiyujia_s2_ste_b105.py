#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-s2-ste-b105-20261201 (PRIVATE CPU).

BREAKTHROUGH #4: JOINT 70,875-ANGLE GIVENS-STE (QUANTIZATION-AWARE TRAINING ON EXACT 7-BIT LATTICE!)
- Solves the exact failure mode discovered in s1_c48_fine (greedy one-way vector locking hits 50.87 mHa
  because each snapped 76-d vector has 4.7% ||uuT - uquqT||_F error that late batches cannot absorb).
- Instead, ALL 945 vectors x 75 angles = 70,875 Givens angles + (w, W) co-adapt SIMULTANEOUSLY via
  Depth-7 Vectorized Givens-STE (Straight-Through Estimator):
    * Phase A (2,500 Adam steps): Smooth soft-to-hard quant ramp beta: 0.1 -> 1.0 with STE gradient 1,
      starting from S2_R9_B105_C48_sinwell_cont.npz (19.9624 mHa, lam_h2=262.61!).
    * Phase B (6,000 Adam steps): Pure 100% EXACT 7-bit lattice forward pass (beta=1.0, cosine lr decay
      0.014 -> 0.0008 rad) with periodic exact FP64 (w, W) L-BFGS refresh every 1,500 steps!
      Tracks the global best EXACT integer 7-bit lattice point W2_best across all 8,500 steps!
    * Phase C: Exact Givens g_b56 gauge transform (err ~ 6.66e-16) + 8-round fast FP32-screened
      uniform-per-slot Rank-2 CD + V91 1b warmstart + H8 (3 seeds x 45s) + KM_DIR + format="kmb"
      + dfthc_refit (B+A) + UNMODIFIED official dfthcsos/verify.py!
- Target: S2 (9, 105, 48) SEL=10, H=64, Q5=405, T_heur=6182 (-318 T!) -> unwired T_total ~ 12,782 (-326 T)
  -> ~239M-243M official PASS!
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


STE_BLOCK = r'''
    # =========================================================================
    # DEPTH-7 VECTORIZED GIVENS-STE (JOINT 70,875-ANGLE EXACT-LATTICE QAT)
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

    def fit_wW_fp64_hinge(W2, w_cur, W_cur, lam_cap=270.0, max_iter=200):
        Rt, Bt, Ct = w_cur.shape
        u_2b = decode_theta_np(W2.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
        P_np = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        P_t = torch.from_numpy(P_np).to(DEV)
        w64 = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
        W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
        opt = torch.optim.LBFGS(
            [w64, W64], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.2),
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
            loss = e2_sq + HINGE_BETA * (torch.relu(lh2_sm - lam_cap) ** 2)
            loss.backward()
            lv = float(loss.item())
            if np.isfinite(lv) and lv < best_l[0]:
                best_l[0] = lv
                best_s[0] = (w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy())
            return loss

        try:
            opt.step(clos)
        except Exception as exc:
            print(f"    [fit_wW_hinge] early stop: {exc}", flush=True)
        del opt, w64, W64, P_t
        return best_s[0][0], best_s[0][1]

    def run_givens_ste(u_init, w_init, W_init, lam_cap=270.0, tag="ste"):
        Rt, Bt, Ct = w_init.shape
        N2 = Rt * Bt
        u_flat64 = u_init.reshape(N2, N).astype(np.float64)
        u_flat64 = u_flat64 / np.maximum(np.linalg.norm(u_flat64, axis=-1, keepdims=True), 1e-12)
        g_zero = np.zeros((16, 5), dtype=np.int64)
        th0, _ = encode_with_g56_cont_J(u_flat64, g_zero, addr_offset=N)
        u_chk = decode_theta_torch_fast(torch.from_numpy(th0).to(DEV)).detach().cpu().numpy()
        ov0 = float(np.min(np.abs(np.sum(u_flat64 * u_chk, axis=1))))
        e2_0, lh2_0 = eval_2b_np(u_chk.reshape(Rt, Bt, N), w_init, W_init)
        W2_init_snap = np.round(th0 / SCALE_RAD).astype(np.int64) % 128
        e2_snap0, _ = eval_2b_np(decode_theta_np(W2_init_snap.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N), w_init, W_init)
        print(f"  [{tag}] Givens encode check: min|dot|={ov0:.12f}, e2_cont={e2_0:.4f}, e2_naive_snap={e2_snap0:.4f} mHa, lam_h2={lh2_0:.2f}", flush=True)
        assert ov0 > 1.0 - 1e-5

        th_p = torch.nn.Parameter(torch.from_numpy(th0.astype(np.float32).copy()).to(DEV))
        w_p = torch.nn.Parameter(torch.from_numpy(w_init.astype(np.float32).copy()).to(DEV))
        W_p = torch.nn.Parameter(torch.from_numpy(W_init.astype(np.float32).copy()).to(DEV))

        best = [e2_snap0, W2_init_snap.copy(), w_init.copy(), W_init.copy(), lh2_0, 0]
        t_s = time.time()
        scale_f32 = float(SCALE_RAD)
        inv_scale_f32 = 1.0 / scale_f32

        # Phase A (2,500 steps): Smooth soft-to-hard quant ramp beta: 0.10 -> 1.00 with STE gradient=1
        n_phase_a = 2500
        opt_a = torch.optim.Adam([
            {"params": [th_p], "lr": 1.6e-2},
            {"params": [w_p, W_p], "lr": 3.0e-3},
        ])
        print(f"  [{tag}] Phase A: soft-to-hard Givens-STE ramp ({n_phase_a} steps, beta 0.10->1.00)", flush=True)
        for step in range(1, n_phase_a + 1):
            beta = 0.10 + 0.90 * (step / n_phase_a)
            opt_a.zero_grad()
            th_q = torch.round(th_p * inv_scale_f32) * scale_f32
            th_eff = th_p + (beta * (th_q - th_p)).detach()
            u_n = decode_theta_torch_fast(th_eff).view(Rt, Bt, N)
            P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_t32[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P, w_p)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            S_res = Xf.T @ Xf - T_t32
            e2_sq = torch.sum(S_res * S_res)
            wB = W_p + torch.sum(w_p, dim=1)
            lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w_p, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
            loss = e2_sq + HINGE_BETA * (torch.relu(lh2_sm - lam_cap) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([th_p, w_p, W_p], 5.0)
            opt_a.step()

            if step % 250 == 0 or step == n_phase_a:
                with torch.no_grad():
                    W2_now = (torch.round(th_p * inv_scale_f32).to(torch.int64) % 128).cpu().numpy()
                    u_q_now = decode_theta_np(W2_now.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
                    w_now = w_p.detach().cpu().numpy().astype(np.float64)
                    W_now = W_p.detach().cpu().numpy().astype(np.float64)
                    e2_q, lh2_q = eval_2b_np(u_q_now, w_now, W_now)
                    e2_eff = 1e3 * float(torch.sqrt(e2_sq.detach()).item())
                    if e2_q < best[0]:
                        best = [e2_q, W2_now.copy(), w_now.copy(), W_now.copy(), lh2_q, step]
                print(f"    [{tag} A step={step:4d}/{n_phase_a} beta={beta:.2f}] ({time.time()-t_s:6.1f}s) "
                      f"e2_eff={e2_eff:.4f} e2_exact7={e2_q:.4f} mHa (best={best[0]:.4f}) lam_h2={lh2_q:.2f}", flush=True)
        del opt_a

        # Phase B (6,000 steps): Pure 100% EXACT 7-bit lattice STE (beta=1.0) + cosine lr + periodic FP64 (w,W) refresh!
        n_phase_b = 6000
        lr_th_max, lr_th_min = 1.2e-2, 6.0e-4
        lr_w_max, lr_w_min = 2.0e-3, 1.0e-4
        opt_b = torch.optim.Adam([
            {"params": [th_p], "lr": lr_th_max},
            {"params": [w_p, W_p], "lr": lr_w_max},
        ])
        print(f"  [{tag}] Phase B: PURE EXACT-LATTICE Givens-STE ({n_phase_b} steps, lr_th {lr_th_max:.1e}->{lr_th_min:.1e})", flush=True)
        for step in range(1, n_phase_b + 1):
            frac = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(n_phase_b - 1, 1)))
            opt_b.param_groups[0]["lr"] = lr_th_min + (lr_th_max - lr_th_min) * frac
            opt_b.param_groups[1]["lr"] = lr_w_min + (lr_w_max - lr_w_min) * frac

            opt_b.zero_grad()
            th_q = torch.round(th_p * inv_scale_f32) * scale_f32
            th_ste = th_p + (th_q - th_p).detach()
            u_n = decode_theta_torch_fast(th_ste).view(Rt, Bt, N)
            P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_t32[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P, w_p)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            S_res = Xf.T @ Xf - T_t32
            e2_sq = torch.sum(S_res * S_res)
            wB = W_p + torch.sum(w_p, dim=1)
            lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w_p, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
            loss = e2_sq + HINGE_BETA * (torch.relu(lh2_sm - lam_cap) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([th_p, w_p, W_p], 5.0)
            opt_b.step()

            e2_cur = 1e3 * float(torch.sqrt(e2_sq.detach()).item())
            if e2_cur < best[0] - 1e-4:
                with torch.no_grad():
                    W2_now = (torch.round(th_p * inv_scale_f32).to(torch.int64) % 128).cpu().numpy()
                    w_now = w_p.detach().cpu().numpy().astype(np.float64)
                    W_now = W_p.detach().cpu().numpy().astype(np.float64)
                    e2_ex, lh2_ex = eval_2b_np(decode_theta_np(W2_now.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N), w_now, W_now)
                    if e2_ex < best[0]:
                        best = [e2_ex, W2_now.copy(), w_now.copy(), W_now.copy(), lh2_ex, n_phase_a + step]

            if step % 300 == 0 or step == n_phase_b:
                with torch.no_grad():
                    lh2_now = float(lh2_sm.detach().item())
                    flips = int(torch.sum(torch.round(th_p * inv_scale_f32).to(torch.int64) % 128 != torch.from_numpy(best[1]).to(DEV)).item())
                print(f"    [{tag} B step={step:4d}/{n_phase_b} lr={opt_b.param_groups[0]['lr']:.2e}] ({time.time()-t_s:6.1f}s) "
                      f"e2_exact7={e2_cur:.4f} (best={best[0]:.4f} @st={best[5]}) lam_h2={lh2_now:.2f} diff_best={flips}", flush=True)

            # Periodic FP64 (w, W) L-BFGS refresh on current best integer lattice!
            if step in (1500, 3000, 4500, n_phase_b):
                w_ref, W_ref = fit_wW_fp64_hinge(best[1], best[2], best[3], lam_cap=lam_cap, max_iter=180)
                e2_ref, lh2_ref = eval_2b_np(decode_theta_np(best[1].astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N), w_ref, W_ref)
                print(f"    [{tag} B step={step:4d} (w,W)-refresh] e2_exact7: {best[0]:.4f} -> {e2_ref:.4f} mHa, lam_h2={lh2_ref:.2f}", flush=True)
                if e2_ref < best[0]:
                    best[0], best[2], best[3], best[4] = e2_ref, w_ref.copy(), W_ref.copy(), lh2_ref
                # Inject refreshed (w, W) back into Adam parameters if better
                with torch.no_grad():
                    w_p.copy_(torch.from_numpy(best[2].astype(np.float32)).to(DEV))
                    W_p.copy_(torch.from_numpy(best[3].astype(np.float32)).to(DEV))
                if best[0] <= 19.3 and best[4] <= lam_cap + 2.0:
                    print(f"    [{tag}] EARLY STOP: hit e2_exact7={best[0]:.4f} <= 19.3 mHa!", flush=True)
                    break

        del opt_b, th_p, w_p, W_p
        print(f"  [{tag}] GIVENS-STE DONE ({time.time()-t_s:.1f}s): BEST exact7 e2={best[0]:.4f} mHa, lam_h2={best[4]:.2f}", flush=True)
        return best[1], best[2], best[3], dict(best_e2=best[0], best_lam_h2=best[4], best_step=best[5])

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

    sname, Rt, Bt, Ct = "S2_R9_B105_C48_ste", 9, 105, 48
    A = N + Rt * Bt
    H = (A + 15) // 16
    sel = (A - 1).bit_length()
    print(f"\n================ {sname} (A={A}, H={H}, sel={sel}, C={Ct}, T_heur=6182!) ================", flush=True)

    p_in = locate_npz("S2_R9_B105_C48_sinwell_cont.npz")
    u_c, w_c, W_c = load_cont(p_in, Rt, Bt, Ct)
    e2_0, lh2_0 = eval_2b_np(u_c, w_c, W_c)
    print(f"  [{sname}] loaded {p_in}: e2={e2_0:.4f} mHa, lam_h2={lh2_0:.2f}", flush=True)

    # Joint 70,875-angle Givens-STE (Phase A ramp + Phase B exact-lattice STE)
    W2_raw, w_s, W_s, ste_rec = run_givens_ste(u_c, w_c, W_c, lam_cap=LAM_CAP, tag=sname)

    # Exact Givens g_b56 gauge transform (err ~ 6.66e-16) + 8 rounds fast Rank-2 CD!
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
    mission_log.append(dict(name=sname, ste=ste_rec, pull=st_f))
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
        'import math\n'
        'LAM_CAP = 270.0\nHINGE_BETA = 1e-6\n'
        f'CKPT_NAME = "{ckpt_name}"\n'
        f'B64_CKPT = "{b64_ckpt}"\n'
    )
    txt = header + txt
    txt = txt.replace('SUMMARY_NAME = "gpu_turbo_v3_summary.json"', 'SUMMARY_NAME = "s2_ste_b105_summary.json"', 1)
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
    assert old_km in txt
    txt = txt.replace(old_km, new_km, 1)

    # Fix 2: Explicit format="kmx" -> format="kmb"
    old_kmb = 'kickmix.Circuit.from_file(str(kp)).to_file(str(dest / f"angle_k_{sk}.kmb"))'
    new_kmb = 'kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(dest / f"angle_k_{sk}.kmb"), format="kmb")'
    assert old_kmb in txt
    txt = txt.replace(old_kmb, new_kmb, 1)

    # Fix 3: Smooth upper-bound hinge in polish_2b_1by1_gpu + fast FP32-screened uniform-per-slot Rank-2 CD
    txt = txt.replace("                loss = e2_sq + alpha_w * lh2_sm", "                loss = e2_sq + HINGE_BETA * (torch.relu(lh2_sm - LAM_CAP) ** 2)", 1)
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

    # Fix 4: 3-seed x 45s H8 compile
    txt = txt.replace("time_limit=60.0, seed=si * 19 + sk", "time_limit=45.0, seed=si * 19 + sk", 1)
    txt = txt.replace(
        'best_t = int(st_h8["toffolis"])\n                        best_kmx = kmx_txt\n                        break',
        'best_t = int(st_h8["toffolis"])\n                        best_kmx = kmx_txt',
        1,
    )

    # Replace MISSIONS + main loop with STE_BLOCK
    idx_m = txt.index("    MISSIONS = [")
    idx_tail = txt.index('\n\nif __name__ == "__main__":')
    txt = txt[:idx_m] + STE_BLOCK + txt[idx_tail:]

    kdir = EXP / "kaggle_jiyujia_s2_ste_b105"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_s2_ste_b105.py"
    kpath.write_text(txt)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-s2-ste-b105-20261201",
        "title": "qcc-chem-s2-ste-b105-20261201",
        "code_file": "run_s2_ste_b105.py",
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

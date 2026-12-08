#!/usr/bin/env python3
"""Build 2 PRIVATE CPU breakthrough kernels on ccjjllt (mounting ccjjllt/qcc-chem-gpu-turbo-v2-20261201):

1. ccjjllt/qcc-chem-s2-hinge-b105-20261201:
   - S2 (9, 105, 48) SEL=10, H=64, Q5=405, T_heur=6182 (-318 T!)
   - Smooth upper-bound hinge barrier 1e-6 * relu(lam_h2 - 270.0)^2 (ZERO drag below 270!)
   - Ultra-fine inverted top-4/top-8 progressive vector quantization (unwired_q7, step=1 on ALL 75 angles!)
   - Fast FP32-screened uniform-per-slot Rank-2 CD (8 rounds) + V91 1b warmstart + H8 + dfthc_refit + official verify.py
   - Expected unwired T_total ~ 12,782 (-326 T below V91!) -> ~240M-243M PASS!

2. ccjjllt/qcc-chem-s1-hinge-leaf-20261201:
   - S1 (9, 111, 48) H=68, Q5=405, T_heur=6194 (-306 T!) starting from lam_h2=223.18 (45 Ha unused headroom!)
   - Smooth upper-bound hinge barrier 1e-6 * relu(lam_h2 - 268.0)^2 -> trades 223->268 into ~11-13 mHa continuous floor!
   - Mode 1: v91_leaf7_b0 ({6,8,9,10,12,13,14} — ALL 5 sensitive root slots k=0..4 at step=1, ZERO 1b edits, T_total ~ 12,894 -> ~244M!)
   - Mode 2: leaf10_b0 ({5,6,7,8,9,10,11,12,13,14} — ALL 4 root slots k=0..3 at step=1, T_total ~ 12,654 -> ~239M!)

Both include KM_DIR fix AND explicit format="kmx" -> format="kmb" fix!
"""
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
V3_SCRIPT = EXP / "kaggle_ccjjllt_gpu_turbo_v3" / "run_gpu_turbo_v3.py"


def build_variant(slug_suffix: str, code_name: str, summary_name: str, lam_cap: float, missions_src: str, cd_rounds: int):
    txt = V3_SCRIPT.read_text()
    txt = f"LAM_CAP = {lam_cap:.1f}\nHINGE_BETA = 1e-6\n" + txt
    txt = txt.replace('SUMMARY_NAME = "gpu_turbo_v3_summary.json"', f'SUMMARY_NAME = "{summary_name}"', 1)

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

    # Fix 3: Smooth upper-bound hinge barrier in run_lbfgs_phase (ZERO drag when lam_h2 <= LAM_CAP!)
    old_lbfgs_loss = """            if alpha_lam > 0.0:
                wB = Wp + torch.sum(wp, dim=1)
                lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(wp, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
                loss = e2_sq + alpha_lam * lh2_sm
            else:
                loss = e2_sq"""
    new_lbfgs_loss = """            wB = Wp + torch.sum(wp, dim=1)
            lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(wp, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
            loss = e2_sq + HINGE_BETA * (torch.relu(lh2_sm - LAM_CAP) ** 2)"""
    assert old_lbfgs_loss in txt, "old_lbfgs_loss not found"
    txt = txt.replace(old_lbfgs_loss, new_lbfgs_loss, 1)
    txt = txt.replace("if cnt[0] % (1000 if not use_fp64 else 300) == 0:", "if cnt[0] % (500 if not use_fp64 else 200) == 0:", 1)

    # Fix 4: Smooth upper-bound hinge barrier in heal_free_vecs_gpu!
    old_heal_loss = "            loss = e2_sq + alpha_q * lh2_sm"
    new_heal_loss = "            loss = e2_sq + HINGE_BETA * (torch.relu(lh2_sm - LAM_CAP) ** 2)"
    assert old_heal_loss in txt, "old_heal_loss not found"
    txt = txt.replace(old_heal_loss, new_heal_loss, 1)

    # Fix 5: Smooth upper-bound hinge barrier in polish_2b_1by1_gpu (w,W) L-BFGS + fast FP32 GEMM screening!
    old_pol_loss = "                loss = e2_sq + alpha_w * lh2_sm"
    new_pol_loss = "                loss = e2_sq + HINGE_BETA * (torch.relu(lh2_sm - LAM_CAP) ** 2)"
    assert old_pol_loss in txt, "old_pol_loss not found"
    txt = txt.replace(old_pol_loss, new_pol_loss, 1)

    # Fast uniform-per-slot FP32-screened Rank-2 CD (1 sweep/rd, _step_try=2, exact FP64 verify & update)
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
    assert old_cd_loop in txt, "old_cd_loop not found"
    txt = txt.replace(old_cd_loop, new_cd_loop, 1)

    old_cd_call = "polish_2b_1by1_gpu(W2_q, w_cur, W_cur, wired_slots, g_b56_cur, batch_size=J, rounds=4)"
    new_cd_call = f"polish_2b_1by1_gpu(W2_q, w_cur, W_cur, wired_slots, g_b56_cur, batch_size=J, rounds={cd_rounds})"
    assert old_cd_call in txt, "old_cd_call not found"
    txt = txt.replace(old_cd_call, new_cd_call, 1)

    # Fix 6: Ultra-fine inverted top-4 / top-8 progressive vector quantization schedule!
    old_sched = """            is_gpu = (DEV.type == "cuda")
            if n_rem > 400:
                k_batch, heal_ev = 60, (450 if is_gpu else 260)
            elif n_rem > 200:
                k_batch, heal_ev = 40, (550 if is_gpu else 320)
            elif n_rem > 80:
                k_batch, heal_ev = 25, (600 if is_gpu else 380)
            elif n_rem > 20:
                k_batch, heal_ev = 15, (650 if is_gpu else 420)
            else:
                k_batch, heal_ev = n_rem, 0"""
    new_sched = """            n_locked = N2 - n_rem
            if n_locked < 40:
                k_batch, heal_ev = min(4, n_rem), 500
            elif n_locked < 80:
                k_batch, heal_ev = min(8, n_rem), 450
            elif n_locked < 200:
                k_batch, heal_ev = min(15, n_rem), 380
            elif n_locked < 500:
                k_batch, heal_ev = min(30, n_rem), 280
            elif n_rem > 45:
                k_batch, heal_ev = min(60, n_rem), 220
            else:
                k_batch, heal_ev = n_rem, 0"""
    assert old_sched in txt, "old_sched not found"
    txt = txt.replace(old_sched, new_sched, 1)

    # Fix 7: Expand C=46 -> C=48 (+18 continuous rank-1 terms, Q5=405 unchanged!)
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
    assert old_load in txt, "old_load not found"
    txt = txt.replace(old_load, new_load, 1)

    # Fix 8: 3-seed x 45s H8 compile + widened 21.50 mHa refit gate
    txt = txt.replace("time_limit=60.0, seed=si * 19 + sk", "time_limit=45.0, seed=si * 19 + sk", 1)
    txt = txt.replace(
        'best_t = int(st_h8["toffolis"])\n                        best_kmx = kmx_txt\n                        break',
        'best_t = int(st_h8["toffolis"])\n                        best_kmx = kmx_txt',
        1,
    )
    txt = txt.replace(
        'if st_f["e2_mha"] <= 20.50 and st_f["e1_mha"] <= 20.50:',
        'if st_f["e2_mha"] <= 21.50 and st_f["e1_mha"] <= 21.50:',
        1,
    )

    # Replace MISSIONS
    idx_m = txt.index("    MISSIONS = [")
    idx_m_end = txt.index("    best_verified = None", idx_m)
    txt = txt[:idx_m] + missions_src + txt[idx_m_end:]

    kdir = EXP / f"kaggle_ccjjllt_{slug_suffix.replace('-', '_')}"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / code_name
    kpath.write_text(txt)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": f"ccjjllt/qcc-chem-{slug_suffix}-20261201",
        "title": f"qcc-chem-{slug_suffix}-20261201",
        "code_file": code_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "kernel_sources": [
            "ccjjllt/qcc-chem-gpu-turbo-v2-20261201",
        ],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {meta['id']}: {kpath.stat().st_size:,} bytes")


def main():
    m_s2 = """    MISSIONS = [
        dict(
            name="S2_R9_B105_C48_hinge", Rt=9, Bt=105, Ct=48,
            ckpt="S2_R9_B105_C46_v2_cont.npz", out="S2_R9_B105_C48_hinge_cont.npz",
            cont_blocks=[
                (("c", 0.0), 4000),
            ],
            fp64_evals=0,
            modes=[
                ("unwired_q7", set(), 5, False),
            ],
            note="S2 SEL=10 H=64 C=48 + relu(lam_h2-270)^2 hinge + top-4/top-8 inverted quant + 8-rd fast Rank2-CD",
        ),
    ]

"""
    m_s1 = """    MISSIONS = [
        dict(
            name="S1_R9_B111_C48_hinge", Rt=9, Bt=111, Ct=48,
            ckpt="S1_R9_B111_C46_v2_cont.npz", out="S1_R9_B111_C48_hinge_cont.npz",
            cont_blocks=[
                (("c", 0.0), 4000),
            ],
            fp64_evals=0,
            modes=[
                ("v91_leaf7_b0", {6, 8, 9, 10, 12, 13, 14}, 5, False),
                ("leaf10_b0", {5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, 5, False),
            ],
            note="S1 H=68 C=48 + relu(lam_h2-268)^2 hinge (223->268 -> ~11-13 mHa!) + root-protected leaf7/leaf10 b0 wiring",
        ),
    ]

"""
    build_variant("s2-hinge-b105", "run_s2_hinge_b105.py", "s2_hinge_b105_summary.json", 270.0, m_s2, cd_rounds=8)
    build_variant("s1-hinge-leaf", "run_s1_hinge_leaf.py", "s1_hinge_leaf_summary.json", 268.0, m_s1, cd_rounds=6)


if __name__ == "__main__":
    main()

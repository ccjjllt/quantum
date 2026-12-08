#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-feascrunch-20261201 (PRIVATE CPU).

Feasible-Region In-Lattice Lambda_eff Crunch directly on V91 (9, 127, 46):
- Starts ALREADY feasible at e1=20.000 mHa, e2=20.000 mHa, lam_eff=46.9106 (ZERO quantization bomb!).
- Leaves W_v91[:76] (1-body) AND V91's five 240-245T loaders (k=0, 1, 5, 7, 11) + k=6
  100% BYTE-FOR-BYTE UNTOUCHED!
- Alternates:
    (1) Exact Rank-2 1-by-1 CD (step=2 on active safe wired slots, preserving b56 & all 10 b0
        wired constraints -> rank <= 25!) driving e2 strictly DOWN below 20 mHa (~17-18 mHa),
    (2) Exact FP64 (w, W) L-BFGS spending that accuracy slack to CRUSH lam_h2 / lam_eff DOWN
        (270 -> 255 -> 240 -> 225 -> ... -> lam_eff 46.91 -> ~42-44!) while keeping e1, e2 <= 19.95 mHa!
- Verifies THREE progressive checkpoints with H8 (90s, 3 seeds on modified slots ONLY) +
  dfthc_refit (arm=B + arm=A) + UNMODIFIED official dfthcsos/verify.py:
    Stage A: active = {12, 13, 14} (ONLY 3 slots recompiled! 12 V91 .kmb BYTE-IDENTICAL!)
    Stage B: active = {2, 3, 8, 9, 12, 13, 14} (9 wired slots recompiled, ALL five 240-245T BYTE-IDENTICAL!)
    Stage C: Stage B + C=46 -> C=45 (-78 T_heur!)
"""
import base64
import gzip
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
SRC = EXP / "kaggle_ccjjllt_gpu_turbo" / "run_gpu_turbo.py"

KERNEL_BODY = r'''# qcc-chem-v91-feascrunch-20261201
import base64, glob, gzip, json, os, shutil, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

torch.set_num_threads(4)
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
V91_SCORE = 249036178.11
SUMMARY_NAME = "v91_feascrunch_summary.json"
E_GAP_MIN = 3.914898
V91_SHIPPED_T = {0: 245, 1: 240, 2: 211, 3: 211, 4: 212, 5: 240, 6: 211, 7: 240,
                 8: 206, 9: 212, 10: 212, 11: 240, 12: 209, 13: 206, 14: 205}
V91_WIRED_10 = {2, 3, 4, 6, 8, 9, 10, 12, 13, 14}


def main():
    t0 = time.time()
    print(f"=== V91 FEASIBLE-REGION IN-LATTICE LAMBDA_EFF CRUNCH (device={DEV}) ===", flush=True)
    OUT = Path("/kaggle/working")
    OUT.mkdir(parents=True, exist_ok=True)
    TOOLS_DIR = OUT / "tools"
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    (TOOLS_DIR / "dfthc_refit.py").write_bytes(gzip.decompress(base64.b64decode(B64_REFIT)))
    (TOOLS_DIR / "gauge.py").write_bytes(gzip.decompress(base64.b64decode(B64_GAUGE)))
    (TOOLS_DIR / "h8_standalone.py").write_bytes(gzip.decompress(base64.b64decode(B64_H8)))
    sys.path.insert(0, str(TOOLS_DIR))

    VERIF_DIR = Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/verifiers")
    if not VERIF_DIR.exists():
        VERIF_DIR = Path("/kaggle/input/google-verifiable-quantum-circuit-compilation/verifiers")
    if not (VERIF_DIR / "dfthcsos" / "verify.py").is_file():
        hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
        if not hits:
            raise FileNotFoundError("official dfthcsos/verify.py not found")
        VERIF_DIR = Path(hits[0]).parent.parent
    sys.path.insert(0, str(VERIF_DIR))
    km_hits = sorted(glob.glob(str(VERIF_DIR.parent) + "/**/kickmix*.so", recursive=True))
    KM_DIR = Path(km_hits[0]).parent if km_hits else None
    if KM_DIR is not None:
        sys.path.insert(0, str(KM_DIR))

    import kickmix
    print(f"  kickmix loaded from: {getattr(kickmix, '__file__', KM_DIR)}", flush=True)
    assert hasattr(kickmix, "Circuit"), f"kickmix missing Circuit! KM_DIR={KM_DIR}"
    import dfthc_refit as dr
    import h8_standalone as H8
    from dfthcsos.verify import load_inputs, verify as official_verify

    npz_hits = [Path(p) for p in glob.glob("/kaggle/input/**/v91_base/submission.npz", recursive=True) if os.path.isfile(p)]
    if not npz_hits:
        raise FileNotFoundError("v91_base/submission.npz not found")
    BASE_DIR = OUT / "v91_base"
    if BASE_DIR.exists():
        shutil.rmtree(BASE_DIR)
    shutil.copytree(npz_hits[0].parent, BASE_DIR)
    print(f"  v91_base copied ({len(list(BASE_DIR.glob('angle_k_*.kmb')))} kmb files)", flush=True)

    inp = load_inputs(BASE_DIR / "submission.npz")
    z_base = dict(np.load(BASE_DIR / "submission.npz", allow_pickle=False))
    W_v91 = z_base["angle_words"].astype(np.int64)
    edges_list = [(int(p), int(c)) for p, c in z_base["tree_edges"]]
    w64_v91 = inp.w.astype(np.float64)
    W64_v91 = inp.W.astype(np.float64)
    Rt, Bt, Ct0 = w64_v91.shape
    N = 76; N2 = Rt * Bt; A = len(W_v91)
    SCALE_RAD = np.pi / 64.0
    g_b56 = (((W_v91[:16, :5] >> 5) ^ (W_v91[:16, :5] >> 6)) & 1).copy()
    lows2 = (np.arange(N2, dtype=np.int64) + N) & 15

    pair_rows, pair_cols = np.triu_indices(N)
    M_pair = len(pair_rows)
    pair_scale_64 = np.where(pair_rows == pair_cols, 1.0, np.sqrt(2.0)).astype(np.float64)
    inv_ps_64 = 1.0 / pair_scale_64

    S_mat = inp.S.astype(np.float64)
    tei_s = inp.ref["tei"].astype(np.float64) + 0.5 * (
        np.einsum("pq,rs->pqrs", S_mat, np.eye(N)) + np.einsum("pq,rs->pqrs", np.eye(N), S_mat)
    )
    T_64 = tei_s[pair_rows[:, None], pair_cols[:, None], pair_rows[None, :], pair_cols[None, :]] * (
        pair_scale_64[:, None] * pair_scale_64[None, :]
    )
    h1_base_64 = inp.ref["h1_thc"].astype(np.float64) - 0.5 * inp.ref["electrons"] * S_mat + inp.beta_1 * np.eye(N)
    ecore_minus_eta_b1 = float(inp.ref["ecore"] - inp.ref["electrons"] * inp.beta_1)
    energy_upper = float(inp.energy_upper)

    T_t64 = torch.from_numpy(T_64).to(DEV)
    h1_base_t64 = torch.from_numpy(h1_base_64).to(DEV)
    pr_t = torch.from_numpy(pair_rows.astype(np.int64)).to(DEV)
    pc_t = torch.from_numpy(pair_cols.astype(np.int64)).to(DEV)
    ps_t64 = torch.from_numpy(pair_scale_64).to(DEV)
    inv_ps_t64 = torch.from_numpy(inv_ps_64).to(DEV)

    def smooth_abs(x, eps=1e-8):
        return torch.sqrt(x * x + eps)

    def decode_np(Wm):
        th = Wm.astype(np.float64) * SCALE_RAD; cs, sn = np.cos(th), np.sin(th)
        v = np.zeros((len(Wm), N), dtype=np.float64); v[:, 0] = 1.0
        for j, (p, c) in enumerate(edges_list):
            vp = v[:, p].copy(); vc = v[:, c].copy()
            v[:, p] = cs[:, j] * vp - sn[:, j] * vc
            v[:, c] = sn[:, j] * vp + cs[:, j] * vc
        return v

    def decode_torch(th_t):
        n = th_t.shape[0]; dev = th_t.device; dt = th_t.dtype
        cols = [torch.ones(n, dtype=dt, device=dev)] + [torch.zeros(n, dtype=dt, device=dev) for _ in range(N - 1)]
        cs, sn = torch.cos(th_t), torch.sin(th_t)
        for j, (p, c) in enumerate(edges_list):
            vp, vc = cols[p], cols[c]
            cols[p] = cs[:, j] * vp - sn[:, j] * vc
            cols[c] = sn[:, j] * vp + cs[:, j] * vc
        return torch.stack(cols, dim=1)

    def slot_rank(words_np, k):
        addr = np.arange(words_np.shape[0], dtype=np.int64)
        prev = words_np[:, 5 * (k - 1):5 * k] if k > 0 else np.zeros((words_np.shape[0], 5), dtype=np.int64)
        delta = words_np[:, 5 * k:5 * k + 5] ^ prev
        bits = ((delta[:, :, None] >> np.arange(7)) & 1).astype(np.uint8)
        mb = (bits ^ bits[addr & ~15] ^ bits[addr & 15] ^ bits[0]).reshape(words_np.shape[0], 35)
        piv = {}
        for c in range(35):
            v = int.from_bytes(np.packbits(mb[:, c]).tobytes(), "big")
            while v and v.bit_length() in piv:
                v ^= piv[v.bit_length()]
            if v:
                piv[v.bit_length()] = v
        return len(piv)

    def eval_full_np(W_words, w64, W64):
        Ct = w64.shape[2]
        u_all = decode_np(W_words)
        u_1b, u_2b = u_all[:N], u_all[N:].reshape(Rt, Bt, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w64)
        Xf = X_rc.reshape(Rt * Ct, M_pair)
        e2 = float(np.linalg.norm(Xf.T @ Xf - T_64))
        wx_pair = np.einsum("rc,rcm->m", W64, X_rc) / pair_scale_64
        wx_mat = np.zeros((N, N), dtype=np.float64)
        wx_mat[pair_rows, pair_cols] = wx_pair; wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base_64 - wx_mat) + (h1_base_64 - wx_mat).T)
        evals, evecs = np.linalg.eigh(h1_p)
        ri, ci = linear_sum_assignment(-np.abs(u_1b @ evecs))
        matched = np.empty(N, dtype=np.float64); matched[ri] = evals[ci]
        e1 = float(np.linalg.norm((u_1b.T * matched[None, :]) @ u_1b - h1_p))
        wB = W64 + w64.sum(axis=1)
        lam_h1 = float(np.sum(np.abs(evals)))
        lam_h2 = float(0.25 * np.sum((np.sum(np.abs(w64), axis=1) + np.abs(wB)) ** 2))
        Lam = lam_h1 + lam_h2
        e_sos = ecore_minus_eta_b1 - (lam_h1 - float(np.sum(evals))) - 0.5 * float(np.sum(W64 ** 2))
        e_gap = energy_upper - e_sos
        lam_eff = float(np.sqrt(e_gap * (2.0 * Lam - e_gap))) if (0.0 < e_gap < 2.0 * Lam) else float("nan")
        return dict(e1_mha=1e3 * e1, e2_mha=1e3 * e2, lam_eff=lam_eff, Lam=Lam, lam_h2=lam_h2, e_gap=e_gap)

    def rank2_cd_active(W_all, w_cur, active_slots, sweeps=2):
        """Exact Rank-2 1-by-1 CD restricted ONLY to active_slots (step=2, preserving b56 and b0 identically!)."""
        Ct = w_cur.shape[2]
        W2 = W_all[N:].copy()
        active_js = [5 * k + s for k in sorted(active_slots) for s in range(5)]
        u_2b = decode_np(W2).reshape(Rt, Bt, N)
        P_t = torch.from_numpy((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]).to(DEV)
        w_t = torch.from_numpy(w_cur).to(DEV)
        with torch.no_grad():
            X_rc_t = torch.einsum("rbm,rbc->rcm", P_t, w_t)
            S_res_t = X_rc_t.reshape(Rt * Ct, M_pair).T @ X_rc_t.reshape(Rt * Ct, M_pair) - T_t64
        order = np.argsort(-np.linalg.norm(w_cur.reshape(N2, Ct), axis=1))
        total_acc = 0
        for sw in range(sweeps):
            # Gradient screen over active_js only
            th_g = torch.nn.Parameter(torch.from_numpy(W2.astype(np.float64) * SCALE_RAD).to(DEV))
            u_g = decode_torch(th_g).reshape(Rt, Bt, N)
            P_g = (u_g[:, :, pr_t] * u_g[:, :, pc_t]) * ps_t64[None, None, :]
            X_g = torch.einsum("rbm,rbc->rcm", P_g, w_t).reshape(Rt * Ct, M_pair)
            torch.sum((X_g.T @ X_g - T_t64) ** 2).backward()
            g_abs = np.abs(th_g.grad.detach().cpu().numpy())
            del th_g, u_g, P_g, X_g
            top_k = min(len(active_js), 18)
            sw_acc = 0
            with torch.no_grad():
                for idx in order:
                    r = int(idx) // Bt; b = int(idx) % Bt
                    w_rb = w_t[r, b]; alpha_rb = float(torch.dot(w_rb, w_rb).item())
                    if alpha_rb < 1e-14:
                        continue
                    low = int(lows2[idx])
                    j_list = [active_js[ii] for ii in np.argsort(-g_abs[idx, active_js])[:top_k]]
                    for _st in range(3):
                        w_row = W2[idx]; cand_list, cand_meta = [], []
                        for j in j_list:
                            w0 = int(w_row[j]); wb56 = int(g_b56[low, j % 5])
                            for sgn in (-2, 2):
                                wn = (w0 + sgn) % 128
                                if (((wn >> 5) ^ (wn >> 6)) & 1) != wb56:
                                    continue
                                if (wn & 1) != (w0 & 1):
                                    continue
                                rc = w_row.copy(); rc[j] = wn
                                cand_list.append(rc); cand_meta.append((j, wn))
                        if not cand_list:
                            break
                        th_c = torch.from_numpy(np.asarray(cand_list, dtype=np.float64) * SCALE_RAD).to(DEV)
                        u_c = decode_torch(th_c)
                        P_c = (u_c[:, pr_t] * u_c[:, pc_t]) * ps_t64[None, :]
                        dP = P_c - P_t[r, b][None, :]
                        z = X_rc_t[r].T @ w_rb; z_z = torch.dot(z, z)
                        s_d = dP @ S_res_t
                        z_sd = s_d @ z; d_sd = torch.sum(dP * s_d, dim=1)
                        z_d = dP @ z; d_d = torch.sum(dP * dP, dim=1)
                        delta = 4.0*z_sd + 2.0*alpha_rb*d_sd + 2.0*(z_z*d_d + z_d*z_d) + 4.0*alpha_rb*z_d*d_d + (alpha_rb*alpha_rb)*(d_d*d_d)
                        bk = int(torch.argmin(delta).item())
                        if float(delta[bk].item()) < -1e-11:
                            jw, wnw = cand_meta[bk]; W2[idx, jw] = wnw
                            dPw = dP[bk]; P_t[r, b] = P_c[bk]
                            X_rc_t[r] = X_rc_t[r] + torch.outer(w_rb, dPw)
                            S_res_t = S_res_t + torch.outer(z, dPw) + torch.outer(dPw, z) + alpha_rb * torch.outer(dPw, dPw)
                            sw_acc += 1
                        else:
                            break
                Xf_t = X_rc_t.reshape(Rt * Ct, M_pair); S_res_t = Xf_t.T @ Xf_t - T_t64
                e2_sw = 1e3 * float(torch.sqrt(torch.sum(S_res_t * S_res_t)).item())
            total_acc += sw_acc
            print(f"    [rank2-CD sw={sw}] acc={sw_acc:4d} e2={e2_sw:.4f} mHa", flush=True)
            if sw_acc == 0:
                break
        W_out = W_all.copy(); W_out[N:] = W2
        return W_out, total_acc

    def crunch_wW(W_all, w_np, W_np, alpha_lam=1e-3, e_tgt=0.01992, max_iter=250):
        """Exact FP64 (w,W) L-BFGS minimizing lam_eff subject to e1, e2 <= 19.98 mHa & E_gap >= 3.91495."""
        Ct = w_np.shape[2]
        u_all = decode_np(W_all)
        u_1b = torch.from_numpy(u_all[:N].copy()).to(DEV)
        u_2b = u_all[N:].reshape(Rt, Bt, N)
        P_t = torch.from_numpy((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]).to(DEV)
        w64 = torch.nn.Parameter(torch.from_numpy(w_np.copy()).to(DEV))
        W64 = torch.nn.Parameter(torch.from_numpy(W_np.copy()).to(DEV))
        opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.5),
                                history_size=35, line_search_fn="strong_wolfe")
        st_init = eval_full_np(W_all, w_np, W_np)
        def score_key(e1m, e2m, eg, le):
            pen = max(0.0, e1m - 19.98) ** 2 + max(0.0, e2m - 19.98) ** 2 + 1e3 * max(0.0, 3.91495 - eg) ** 2
            return 1e5 * pen + (le if np.isfinite(le) else 1e6)
        best_st = [(w_np.copy(), W_np.copy())]
        best_val = [score_key(st_init["e1_mha"], st_init["e2_mha"], st_init["e_gap"], st_init["lam_eff"])]

        def closure():
            opt.zero_grad()
            X_rc = torch.einsum("rbm,rbc->rcm", P_t, w64)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            e2_sq = torch.sum((Xf.T @ Xf - T_t64) ** 2); e2 = torch.sqrt(e2_sq + 1e-18)
            wx_pair = torch.einsum("rc,rcm->m", W64, X_rc) * inv_ps_t64
            wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEV)
            wx_mat[pr_t, pc_t] = wx_pair; wx_mat = wx_mat + wx_mat.T - torch.diag(torch.diag(wx_mat))
            h1_p = 0.5 * ((h1_base_t64 - wx_mat) + (h1_base_t64 - wx_mat).T)
            evals_t, evecs_t = torch.linalg.eigh(h1_p)
            with torch.no_grad():
                ov = torch.abs(u_1b @ evecs_t.detach()).cpu().numpy()
                ri, ci = linear_sum_assignment(-ov); perm = np.empty(N, dtype=np.int64); perm[ri] = ci
            matched_t = evals_t[torch.from_numpy(perm).to(DEV)]
            h1_res = (u_1b.T * matched_t[None, :]) @ u_1b - h1_p
            e1_sq = torch.sum(h1_res * h1_res); e1 = torch.sqrt(e1_sq + 1e-18)
            lam_h1 = torch.sum(torch.abs(evals_t))
            wB = W64 + torch.sum(w64, dim=1)
            lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w64, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
            Lam_t = lam_h1 + lh2_sm
            e_sos = ecore_minus_eta_b1 - (lam_h1 - torch.sum(evals_t)) - 0.5 * torch.sum(W64 * W64)
            e_gap = energy_upper - e_sos
            lam_eff_sq = torch.clamp(e_gap * (2.0 * Lam_t - e_gap), min=1.0)
            lam_eff_t = torch.sqrt(lam_eff_sq)
            loss = (
                5000.0 * torch.relu(e1 - e_tgt) ** 2
                + 5000.0 * torch.relu(e2 - e_tgt) ** 2
                + 200.0 * torch.relu(3.9151 - e_gap) ** 2
                + alpha_lam * lam_eff_t
            )
            loss.backward()
            k_now = score_key(1e3 * float(e1.item()), 1e3 * float(e2.item()), float(e_gap.item()), float(lam_eff_t.item()))
            if np.isfinite(k_now) and k_now < best_val[0]:
                best_val[0] = k_now
                best_st[0] = (w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy())
            return loss

        try:
            opt.step(closure)
        except Exception:
            pass
        w_o, W_o = best_st[0]
        st = eval_full_np(W_all, w_o, W_o)
        print(f"    [crunch_wW a={alpha_lam:.1e}] e1={st['e1_mha']:.4f}, e2={st['e2_mha']:.4f}, "
              f"lam_eff={st['lam_eff']:.5f}, lam_h2={st['lam_h2']:.2f}, E_gap={st['e_gap']:.5f}", flush=True)
        return w_o, W_o, st

    def refit_passes(rep):
        after = rep.get("after") or {}
        e1, e2, gap = after.get("error_1_mHa"), after.get("error_2_mHa"), after.get("E_gap")
        return bool(rep.get("after_passes")) and e1 is not None and e2 is not None and gap is not None and (
            float(e1) <= 20.0 and float(e2) <= 20.0 and float(gap) > E_GAP_MIN
        )

    best_verified = None
    tried = []

    def save_summary():
        (OUT / SUMMARY_NAME).write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))

    def compile_refit_verify(tag, W_cand, w_c, W_c, recompile_slots):
        nonlocal best_verified
        Ct = w_c.shape[2]
        ranks = [slot_rank(W_cand, k) for k in range(15)]
        print(f"\n  >>> VERIFY STAGE [{tag}] C={Ct} recompile={sorted(recompile_slots)} ranks={ranks}", flush=True)
        for k in V91_WIRED_10:
            assert ranks[k] <= 25, f"wired slot {k} rank {ranks[k]} > 25"
        stage = OUT / f"stage_{tag}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        z_new = dict(z_base)
        z_new["angle_words"] = W_cand.astype(z_base["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(decode_np(W_cand)[N:].reshape(Rt, Bt, N), dtype=np.float64)
        z_new["W"] = np.ascontiguousarray(w_c, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_c + w_c.sum(axis=1), dtype=np.float64)
        dr.write_npz(stage / "submission.npz", z_new)

        slot_tof = {}
        kmx_dir = OUT / f"kmx_{tag}"; kmx_dir.mkdir(parents=True, exist_ok=True)
        for sk in range(15):
            if sk not in recompile_slots:
                shutil.copy2(BASE_DIR / f"angle_k_{sk}.kmb", stage / f"angle_k_{sk}.kmb")
                slot_tof[str(sk)] = V91_SHIPPED_T[sk]
            else:
                best_kmx, best_t = None, 10 ** 9
                for si in range(3):
                    try:
                        _ir, kmx_txt, st_h8 = H8.compile_slot(W_cand, sk, batch_size=5, time_limit=90.0, seed=si * 29 + sk, verbose=False)
                        if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                            best_t = int(st_h8["toffolis"]); best_kmx = kmx_txt
                    except Exception as exc:
                        print(f"    k={sk} seed={si} err: {exc}", flush=True)
                slot_tof[str(sk)] = best_t
                kp = kmx_dir / f"angle_k_{sk}.kmx"; kp.write_text(best_kmx)
                kickmix.Circuit.from_file(str(kp)).to_file(str(stage / f"angle_k_{sk}.kmb"))
                print(f"    compiled k={sk:2d} (rk={ranks[sk]:2d}): {best_t:4d} T (V91={V91_SHIPPED_T[sk]} T)", flush=True)
        t_pass = sum(slot_tof.values())
        print(f"  [{tag}] 1-pass loader T = {t_pass} (V91=3304, diff={t_pass-3304:+d})", flush=True)

        refit_b = OUT / f"refitB_{tag}"
        if refit_b.exists():
            shutil.rmtree(refit_b)
        rep_b = dr.run(stage, refit_b, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                       arm="B", rounds=12, max_evals=1000, kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                       threads=4, gauge_procs=4, verify_after=False)
        print(f"  [{tag}] arm=B after: {json.dumps(rep_b.get('after'), default=str)} passes={refit_passes(rep_b)}", flush=True)
        if not refit_passes(rep_b):
            tried.append(dict(tag=tag, status="gate_fail", ranks=ranks, slot_tof=slot_tof, after=rep_b.get("after")))
            save_summary(); return
        final_dir = refit_b / "dfthcsos"
        refit_a = OUT / f"refitA_{tag}"
        if refit_a.exists():
            shutil.rmtree(refit_a)
        try:
            rep_a = dr.run(final_dir, refit_a, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                           arm="A", rounds=8, max_evals=800, kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                           threads=4, gauge_procs=4, verify_after=False)
            print(f"  [{tag}] arm=A after: {json.dumps(rep_a.get('after'), default=str)} passes={refit_passes(rep_a)}", flush=True)
            if refit_passes(rep_a):
                final_dir = refit_a / "dfthcsos"
        except Exception as exc:
            print(f"  [{tag}] arm=A err: {exc}", flush=True)

        vres = official_verify(final_dir)
        sc = vres.get("score"); delta = None if sc is None else float(sc) - V91_SCORE
        print("  OFFICIAL JSON:", json.dumps(vres, default=str), flush=True)
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={vres.get('status')} score={sc} delta={delta} "
              f"lam_eff={vres.get('lambda_eff')} T={vres.get('toffoli_count')} Q={vres.get('num_qubits')} ***", flush=True)
        tried.append(dict(tag=tag, C=Ct, ranks=ranks, slot_tof=slot_tof, t_pass=t_pass, **vres, delta_vs_249036178_11=delta))
        if vres.get("status") == "PASS" and sc is not None and (best_verified is None or float(sc) < float(best_verified["score"])):
            best_verified = dict(tag=tag, C=Ct, ranks=ranks, slot_tof=slot_tof, t_pass=t_pass, **vres)
            bdir = OUT / "best_verified_dfthcsos"
            if bdir.exists():
                shutil.rmtree(bdir)
            shutil.copytree(final_dir, bdir)
            print(f"  NEW BEST VERIFIED SCORE: {float(sc):,.2f} (delta={delta:+,.2f}) -> {bdir}", flush=True)
        save_summary()

    save_summary()
    W_cur_words = W_v91.copy()
    w_cur, W_cur = w64_v91.copy(), W64_v91.copy()
    st0 = eval_full_np(W_cur_words, w_cur, W_cur)
    print(f"  START V91: e1={st0['e1_mha']:.4f}, e2={st0['e2_mha']:.4f}, lam_eff={st0['lam_eff']:.5f}, lam_h2={st0['lam_h2']:.2f}", flush=True)

    # STAGE A: Active = {12, 13, 14} (ONLY 3 slots recompiled, 12 V91 .kmb BYTE-IDENTICAL!)
    print("\n================ STAGE A: active={12,13,14} (5 rounds) ================", flush=True)
    for rd in range(5):
        print(f"  -- Stage A rd={rd} ({time.time()-t0:.1f}s) --", flush=True)
        W_cur_words, n_acc = rank2_cd_active(W_cur_words, w_cur, {12, 13, 14}, sweeps=2)
        w_cur, W_cur, st_rd = crunch_wW(W_cur_words, w_cur, W_cur, alpha_lam=1e-3, e_tgt=0.01992, max_iter=250)
        if n_acc < 30 and rd >= 2:
            break
    if st_rd["e1_mha"] <= 20.5 and st_rd["e2_mha"] <= 20.5:
        compile_refit_verify("StageA_k121314", W_cur_words, w_cur, W_cur, {12, 13, 14})

    # STAGE B: Active = {2, 3, 8, 9, 12, 13, 14} (35 angles/vec, ALL five 240-245T loaders + k=6 BYTE-IDENTICAL!)
    print("\n================ STAGE B: active={2,3,8,9,12,13,14} (6 rounds) ================", flush=True)
    for rd in range(6):
        print(f"  -- Stage B rd={rd} ({time.time()-t0:.1f}s) --", flush=True)
        W_cur_words, n_acc = rank2_cd_active(W_cur_words, w_cur, {2, 3, 8, 9, 12, 13, 14}, sweeps=2)
        w_cur, W_cur, st_rd = crunch_wW(W_cur_words, w_cur, W_cur, alpha_lam=1e-3, e_tgt=0.01992, max_iter=250)
        if n_acc < 50 and rd >= 3:
            break
    if st_rd["e1_mha"] <= 20.5 and st_rd["e2_mha"] <= 20.5:
        compile_refit_verify("StageB_7slots", W_cur_words, w_cur, W_cur, {2, 3, 4, 8, 9, 10, 12, 13, 14})

    # STAGE C: Prune smallest C column in each rho (C=46 -> C=45, -78 T_heur!) and heal with Rank-2 CD + crunch_wW!
    print("\n================ STAGE C: Prune C=46 -> C=45 (-78 T_heur!) ================", flush=True)
    w_c45 = np.zeros((Rt, Bt, 45), dtype=np.float64)
    W_c45 = np.zeros((Rt, 45), dtype=np.float64)
    for r in range(Rt):
        c_imp = np.sum(w_cur[r] ** 2, axis=0)
        keep_c = np.sort(np.argsort(-c_imp)[:45])
        w_c45[r] = w_cur[r, :, keep_c].T
        W_c45[r] = W_cur[r, keep_c]
    W_words_c45 = W_cur_words.copy()
    w_c45, W_c45, st_c = crunch_wW(W_words_c45, w_c45, W_c45, alpha_lam=5e-4, e_tgt=0.01992, max_iter=300)
    for rd in range(4):
        print(f"  -- Stage C rd={rd} ({time.time()-t0:.1f}s) --", flush=True)
        W_words_c45, n_acc = rank2_cd_active(W_words_c45, w_c45, {2, 3, 8, 9, 12, 13, 14}, sweeps=2)
        w_c45, W_c45, st_c = crunch_wW(W_words_c45, w_c45, W_c45, alpha_lam=8e-4, e_tgt=0.01992, max_iter=250)
    if st_c["e1_mha"] <= 20.5 and st_c["e2_mha"] <= 20.5:
        compile_refit_verify("StageC_C45_7slots", W_words_c45, w_c45, W_c45, {2, 3, 4, 8, 9, 10, 12, 13, 14})

    save_summary()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified: {best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()
'''


def extract_b64(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if line.startswith("B64_"):
            lines.append(line)
        elif lines:
            break
    return "\n".join(lines) + "\n"


def main():
    b64 = extract_b64(SRC.read_text())
    kdir = EXP / "kaggle_jiyujia_v91_feascrunch"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_v91_feascrunch.py"
    kpath.write_text(b64 + "\n" + KERNEL_BODY)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-v91-feascrunch-20261201",
        "title": "qcc-chem-v91-feascrunch-20261201",
        "code_file": "run_v91_feascrunch.py",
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

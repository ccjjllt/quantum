#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-warmgrid-j6-20261201 (PRIVATE CPU).

Breakthrough B — Warm-Grid Pruning on B=111 (H=68) & B=105 (SEL=10, H=64):
- Keeps the top K_keep ALREADY-QUANTIZED V91 vectors per rho (88-91% of total weight!)
  100% LOCKED on V91's exact 7-bit Givens lattice (gauge-shifted to g_b56_J6 with
  2.49e-14 zero quantization loss!).
- Optimizes ONLY the remaining tiny-weight vectors (8-11% of total weight) + all (w, W).
- Progressively quantizes ONLY those tiny-weight free vectors (20/batch = ~0.4% wt/batch ->
  ZERO 345 mHa quantization bomb!), followed by exact Rank-2 1-by-1 CD across all vectors,
  V91 1-body warmstart, dfthc_refit (arm=B + arm=A), and unmodified official verify.py
  on BOTH native J=6 (13 slots) AND gauge-transformed J=5 (15 slots)!
"""
import base64
import gzip
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
SRC = EXP / "kaggle_ccjjllt_gpu_turbo" / "run_gpu_turbo.py"

KERNEL_BODY = r'''# qcc-chem-warmgrid-j6-20261201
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
SUMMARY_NAME = "warmgrid_j6_summary.json"
E_GAP_MIN = 3.914898


def main():
    t0 = time.time()
    print(f"=== WARM-GRID PRUNING J=6/J=5 (device={DEV}) ===", flush=True)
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

    import kickmix
    import dfthc_refit as dr
    import h8_standalone as H8
    from dfthcsos.verify import load_inputs, verify as official_verify

    BASE_DIR = OUT / "v91_base"
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    npz_hits = [Path(p) for p in glob.glob("/kaggle/input/**/v91_base/submission.npz", recursive=True) if os.path.isfile(p)]
    if not npz_hits:
        raise FileNotFoundError("v91_base/submission.npz not found under /kaggle/input")
    shutil.copy2(npz_hits[0], BASE_DIR / "submission.npz")
    print(f"  V91 base npz: {npz_hits[0]}", flush=True)

    inp = load_inputs(BASE_DIR / "submission.npz")
    z_base = dict(np.load(BASE_DIR / "submission.npz", allow_pickle=False))
    W_v91 = z_base["angle_words"].astype(np.int64)
    edges_list = [(int(p), int(c)) for p, c in z_base["tree_edges"]]
    w64_v91 = inp.w.astype(np.float64)
    W64_v91 = inp.W.astype(np.float64)
    N = 76
    SCALE_RAD = np.pi / 64.0
    g_b56_J5 = (((W_v91[:16, :5] >> 5) ^ (W_v91[:16, :5] >> 6)) & 1).copy()
    lows16 = np.arange(16, dtype=np.int64)
    g_b56_J6 = np.stack([((lows16 & m) == m).astype(np.int64) for m in [3, 5, 6, 9, 10, 12]], axis=1)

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

    T_t32 = torch.from_numpy(T_64.astype(np.float32)).to(DEV)
    T_t64 = torch.from_numpy(T_64).to(DEV)
    h1_base_t64 = torch.from_numpy(h1_base_64).to(DEV)
    pr_t = torch.from_numpy(pair_rows.astype(np.int64)).to(DEV)
    pc_t = torch.from_numpy(pair_cols.astype(np.int64)).to(DEV)
    ps_t32 = torch.from_numpy(pair_scale_64.astype(np.float32)).to(DEV)
    ps_t64 = torch.from_numpy(pair_scale_64).to(DEV)
    inv_ps_t64 = torch.from_numpy(inv_ps_64).to(DEV)

    INT_TH = np.arange(128, dtype=np.float64) * SCALE_RAD
    INT_B56 = ((np.arange(128) >> 5) ^ (np.arange(128) >> 6)) & 1
    VALID_B56 = {b56: np.where(INT_B56 == b56)[0] for b56 in (0, 1)}

    def smooth_abs(x, eps=1e-8):
        return torch.sqrt(x * x + eps)

    def decode_theta_np(theta_np):
        v = np.zeros((theta_np.shape[0], N), dtype=np.float64)
        v[:, 0] = 1.0
        cs = np.cos(theta_np); sn = np.sin(theta_np)
        for j, (p, c) in enumerate(edges_list):
            vp = v[:, p].copy(); vc = v[:, c].copy()
            v[:, p] = cs[:, j] * vp - sn[:, j] * vc
            v[:, c] = sn[:, j] * vp + cs[:, j] * vc
        return v

    def decode_theta_torch(th_t):
        n = th_t.shape[0]; dev = th_t.device; dt = th_t.dtype
        cols = [torch.ones(n, dtype=dt, device=dev)] + [torch.zeros(n, dtype=dt, device=dev) for _ in range(N - 1)]
        cs, sn = torch.cos(th_t), torch.sin(th_t)
        for j, (p, c) in enumerate(edges_list):
            vp, vc = cols[p], cols[c]
            cols[p] = cs[:, j] * vp - sn[:, j] * vc
            cols[c] = sn[:, j] * vp + cs[:, j] * vc
        return torch.stack(cols, dim=1)

    def encode_exact_b56_J(U_np, g_b56_cur, addrs_np):
        """Encode unit vectors to nearest 7-bit words in desired g_b56_cur half-planes (EXACT 2.5e-14 if U is already 7-bit!)."""
        J = g_b56_cur.shape[1]
        v = U_np.copy(); n = len(U_np)
        lows = np.asarray(addrs_np, dtype=np.int64) & 15
        ang = np.zeros((n, N - 1), dtype=np.float64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]; s = j % J
            vp = v[:, p].copy(); vc = v[:, c].copy()
            small_vp = np.abs(vp) <= 1e-12
            a = np.where(small_vp, np.pi / 2.0, np.arctan(vc / np.where(small_vp, 1.0, vp)))
            want = g_b56_cur[lows, s]
            a = np.where(small_vp, np.where(want == 1, np.pi / 2.0, 1.5 * np.pi), np.where(want == 1, a + np.pi, a)) % (2.0 * np.pi)
            ang[:, j] = a
            cs = np.cos(a); sn = np.sin(a)
            v[:, p] = cs * vp + sn * vc; v[:, c] = -sn * vp + cs * vc
        W_out = np.zeros((n, N - 1), dtype=np.int64)
        for j in range(N - 1):
            want = g_b56_cur[lows, j % J]
            for b56 in (0, 1):
                idx = np.flatnonzero(want == b56)
                if idx.size:
                    ci = VALID_B56[b56]
                    W_out[idx, j] = ci[np.argmin(1.0 - np.cos(ang[idx, j:j + 1] - INT_TH[ci][None, :]), axis=1)]
        return W_out

    def eval_2b_np(u_2b, w64, W64):
        Rt, Bt, Ct = w64.shape
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w64)
        Xf = X_rc.reshape(Rt * Ct, M_pair)
        S_res = Xf.T @ Xf - T_64
        e2 = float(np.sqrt(np.sum(S_res * S_res)))
        wB = W64 + w64.sum(axis=1)
        lam_h2 = float(0.25 * np.sum((np.sum(np.abs(w64), axis=1) + np.abs(wB)) ** 2))
        return 1e3 * e2, lam_h2

    def eval_full_np(W_words, w64, W64):
        Rt, Bt, Ct = w64.shape
        u_all = decode_theta_np(W_words.astype(np.float64) * SCALE_RAD)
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

    u_v91_all = decode_theta_np(W_v91.astype(np.float64) * SCALE_RAD)
    u_1b_v91 = u_v91_all[:N]
    u_2b_v91 = u_v91_all[N:].reshape(9, 127, N)
    P_v91 = (u_2b_v91[:, :, pair_rows] * u_2b_v91[:, :, pair_cols]) * pair_scale_64[None, None, :]
    X_v91 = np.einsum("rbm,rbc->rcm", P_v91, w64_v91)
    wx_v91_pair_scaled = np.einsum("rc,rcm->m", W64_v91, X_v91)
    W1_v91_J6 = encode_exact_b56_J(u_1b_v91, g_b56_J6, np.arange(N))
    print(f"  V91 exact J=6 1-body max |uuT diff|={np.max(np.abs(decode_theta_np(W1_v91_J6*SCALE_RAD)@u_1b_v91.T) - np.eye(N)):.2e}", flush=True)

    def heal_free_vecs(u_flat, locked_mask, w_cur, W_cur, alpha_q, max_evals, tag_lbl):
        Rt, Bt, Ct = w_cur.shape
        N2 = Rt * Bt
        lock_idx = np.flatnonzero(locked_mask)
        free_idx = np.flatnonzero(~locked_mask)
        u_lock_np = u_flat[lock_idx]
        P_lock_t = torch.from_numpy(((u_lock_np[:, pair_rows] * u_lock_np[:, pair_cols]) * pair_scale_64[None, :]).astype(np.float32)).to(DEV)
        lock_idx_t = torch.from_numpy(lock_idx.astype(np.int64)).to(DEV)
        free_idx_t = torch.from_numpy(free_idx.astype(np.int64)).to(DEV)

        u_free_p = torch.nn.Parameter(torch.from_numpy(u_flat[free_idx].astype(np.float32).copy()).to(DEV))
        w_p = torch.nn.Parameter(torch.from_numpy(w_cur.astype(np.float32).copy()).to(DEV))
        W_p = torch.nn.Parameter(torch.from_numpy(W_cur.astype(np.float32).copy()).to(DEV))
        opt = torch.optim.LBFGS(
            [u_free_p, w_p, W_p], lr=1.0,
            max_iter=max_evals, max_eval=int(max_evals * 1.05),
            tolerance_grad=1e-10, tolerance_change=1e-12,
            history_size=40, line_search_fn="strong_wolfe",
        )
        best = [1e30, u_flat[free_idx].copy(), w_cur.copy(), W_cur.copy()]
        cnt = [0]; t_h = time.time()

        def clos():
            opt.zero_grad()
            u_fn = u_free_p / torch.linalg.norm(u_free_p, dim=-1, keepdim=True).clamp(min=1e-12)
            P_free = (u_fn[:, pr_t] * u_fn[:, pc_t]) * ps_t32[None, :]
            P_all = torch.empty((N2, M_pair), dtype=torch.float32, device=DEV)
            P_all[lock_idx_t] = P_lock_t
            P_all[free_idx_t] = P_free
            X_rc = torch.einsum("rbm,rbc->rcm", P_all.view(Rt, Bt, M_pair), w_p)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            S_res = Xf.T @ Xf - T_t32
            e2_sq = torch.sum(S_res * S_res)
            if alpha_q > 0.0:
                wB = W_p + torch.sum(w_p, dim=1)
                lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w_p, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
                loss = e2_sq + alpha_q * lh2_sm
            else:
                loss = e2_sq
            loss.backward()
            cnt[0] += 1
            lv = float(loss.detach().item())
            if np.isfinite(lv) and lv < best[0]:
                best[0] = lv
                with torch.no_grad():
                    uf_np = (u_free_p / torch.linalg.norm(u_free_p, dim=-1, keepdim=True).clamp(min=1e-12)).detach().cpu().numpy().astype(np.float64).copy()
                best[1] = uf_np
                best[2] = w_p.detach().cpu().numpy().astype(np.float64).copy()
                best[3] = W_p.detach().cpu().numpy().astype(np.float64).copy()
            if max_evals >= 1000 and cnt[0] % 500 == 0:
                print(f"    [{tag_lbl} ev={cnt[0]:4d}/{max_evals}] ({time.time()-t_h:5.1f}s) e2={1e3*float(torch.sqrt(e2_sq).item()):.3f} mHa", flush=True)
            return loss

        try:
            opt.step(clos)
        except Exception as exc:
            print(f"    [{tag_lbl}] early stop: {exc}", flush=True)
        u_out = u_flat.copy()
        u_out[free_idx] = best[1]
        del opt, u_free_p, w_p, W_p, P_lock_t, lock_idx_t, free_idx_t
        return u_out, best[2], best[3]

    def polish_2b_1by1(W2_init, w_init, W_init, g_b56_cur, batch_size=6, rounds=3):
        Rt, Bt, Ct = w_init.shape
        N2 = Rt * Bt
        J = int(batch_size)
        W2 = W2_init.copy(); w_cur, W_cur = w_init.copy(), W_init.copy()
        lows2 = (np.arange(N2, dtype=np.int64) + N) & 15
        top_ang_k = (N - 1) if DEV.type == "cuda" else 18
        t_pol = time.time()

        for rd in range(rounds):
            u_2b = decode_theta_np(W2.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
            P_t = torch.from_numpy((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]).to(DEV)
            e2_b, _ = eval_2b_np(u_2b, w_cur, W_cur)
            alpha_w = 1e-8 if e2_b > 19.5 else 3e-8
            w64 = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
            W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
            opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=250, max_eval=320, history_size=35, line_search_fn="strong_wolfe")
            best_s = [(w_cur.copy(), W_cur.copy())]; best_l = [1e30]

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
            except Exception:
                pass
            w_cur, W_cur = best_s[0]
            del opt, w64, W64
            e2_a, lh2_a = eval_2b_np(u_2b, w_cur, W_cur)
            print(f"    [rank2 rd={rd}] ({time.time()-t_pol:.1f}s) after (w,W): e2={e2_a:.4f} mHa, lam_h2={lh2_a:.2f}", flush=True)

            w_t = torch.from_numpy(w_cur).to(DEV)
            with torch.no_grad():
                X_rc_t = torch.einsum("rbm,rbc->rcm", P_t, w_t)
                S_res_t = X_rc_t.reshape(Rt * Ct, M_pair).T @ X_rc_t.reshape(Rt * Ct, M_pair) - T_t64
            order = np.argsort(-np.linalg.norm(w_cur.reshape(N2, Ct), axis=1))
            total_acc = 0
            for sw in range(2):
                th_g = torch.nn.Parameter(torch.from_numpy(W2.astype(np.float64) * SCALE_RAD).to(DEV))
                u_g = decode_theta_torch(th_g).reshape(Rt, Bt, N)
                P_g = (u_g[:, :, pr_t] * u_g[:, :, pc_t]) * ps_t64[None, None, :]
                X_g = torch.einsum("rbm,rbc->rcm", P_g, w_t).reshape(Rt * Ct, M_pair)
                torch.sum((X_g.T @ X_g - T_t64) ** 2).backward()
                g_abs = np.abs(th_g.grad.detach().cpu().numpy())
                del th_g, u_g, P_g, X_g
                sw_acc = 0
                with torch.no_grad():
                    for idx in order:
                        r = int(idx) // Bt; b = int(idx) % Bt
                        w_rb = w_t[r, b]
                        alpha_rb = float(torch.dot(w_rb, w_rb).item())
                        if alpha_rb < 1e-14:
                            continue
                        low = int(lows2[idx])
                        j_list = np.argsort(-g_abs[idx])[:top_ang_k]
                        for _st in range(3):
                            w_row = W2[idx]
                            cand_list, cand_meta = [], []
                            for j in j_list:
                                j = int(j); w0 = int(w_row[j]); wb56 = int(g_b56_cur[low, j % J])
                                for sgn in (-1, 1):
                                    wn = (w0 + sgn) % 128
                                    if (((wn >> 5) ^ (wn >> 6)) & 1) != wb56:
                                        continue
                                    rc = w_row.copy(); rc[j] = wn
                                    cand_list.append(rc); cand_meta.append((j, wn))
                            if not cand_list:
                                break
                            th_c = torch.from_numpy(np.asarray(cand_list, dtype=np.float64) * SCALE_RAD).to(DEV)
                            u_c = decode_theta_torch(th_c)
                            P_c = (u_c[:, pr_t] * u_c[:, pc_t]) * ps_t64[None, :]
                            dP = P_c - P_t[r, b][None, :]
                            z = X_rc_t[r].T @ w_rb
                            z_z = torch.dot(z, z)
                            s_d = dP @ S_res_t
                            z_sd = s_d @ z; d_sd = torch.sum(dP * s_d, dim=1)
                            z_d = dP @ z; d_d = torch.sum(dP * dP, dim=1)
                            delta = 4.0*z_sd + 2.0*alpha_rb*d_sd + 2.0*(z_z*d_d + z_d*z_d) + 4.0*alpha_rb*z_d*d_d + (alpha_rb*alpha_rb)*(d_d*d_d)
                            bk = int(torch.argmin(delta).item())
                            if float(delta[bk].item()) < -1e-11:
                                jw, wnw = cand_meta[bk]
                                W2[idx, jw] = wnw
                                dPw = dP[bk]
                                P_t[r, b] = P_c[bk]
                                X_rc_t[r] = X_rc_t[r] + torch.outer(w_rb, dPw)
                                S_res_t = S_res_t + torch.outer(z, dPw) + torch.outer(dPw, z) + alpha_rb * torch.outer(dPw, dPw)
                                sw_acc += 1
                            else:
                                break
                    Xf_t = X_rc_t.reshape(Rt * Ct, M_pair)
                    S_res_t = Xf_t.T @ Xf_t - T_t64
                    e2_sw = 1e3 * float(torch.sqrt(torch.sum(S_res_t * S_res_t)).item())
                total_acc += sw_acc
                print(f"    [rank2 rd={rd} sw={sw}] ({time.time()-t_pol:.1f}s) acc={sw_acc:4d} e2={e2_sw:.4f} mHa", flush=True)
                if sw_acc == 0:
                    break
            del w_t, X_rc_t, S_res_t, P_t
            if total_acc == 0:
                break
        return W2, w_cur, W_cur

    def cd_1body(W1, evals, h1_p, evecs, g_b56_cur, batch_size=6, sweeps=30):
        J = int(batch_size)
        U1 = decode_theta_np(W1.astype(np.float64) * SCALE_RAD)
        ri, ci = linear_sum_assignment(-np.abs(U1 @ evecs))
        evals_m = np.empty(N, dtype=np.float64); evals_m[ri] = evals[ci]
        R_mat = (U1.T * evals_m[None, :]) @ U1 - h1_p
        for _sw in range(sweeps):
            moved = 0
            for i in np.argsort(-np.abs(evals_m)):
                lam_i = float(evals_m[i])
                if abs(lam_i) < 1e-6:
                    continue
                ui = U1[i]; R0 = R_mat - lam_i * np.outer(ui, ui)
                th_i = W1[i].astype(np.float64) * SCALE_RAD
                cs_i, sn_i = np.cos(th_i), np.sin(th_i)
                vh = np.zeros((N, N), dtype=np.float64); vh[0, 0] = 1.0
                for j, (p, c) in enumerate(edges_list):
                    vh[j + 1] = vh[j]; vp, vc = vh[j, p], vh[j, c]
                    vh[j + 1, p] = cs_i[j] * vp - sn_i[j] * vc; vh[j + 1, c] = sn_i[j] * vp + cs_i[j] * vc
                v_cur = vh[N - 1]
                obj_cur = 2.0 * lam_i * float(v_cur @ (R0 @ v_cur))
                gv = 4.0 * lam_i * (R0 @ v_cur)
                g_th = np.zeros(N - 1, dtype=np.float64)
                for j in range(N - 2, -1, -1):
                    p, c = edges_list[j]; gp, gc = gv[p], gv[c]
                    g_th[j] = -gp * vh[j + 1, c] + gc * vh[j + 1, p]
                    gv[p] = cs_i[j] * gp + sn_i[j] * gc; gv[c] = -sn_i[j] * gp + cs_i[j] * gc
                for j in np.argsort(-np.abs(g_th))[:25]:
                    w0 = int(W1[i, j]); wb56 = int(g_b56_cur[i & 15, j % J])
                    wn = (w0 + (-1 if g_th[j] > 0 else 1)) % 128
                    if (((wn >> 5) ^ (wn >> 6)) & 1) != wb56:
                        continue
                    W1[i, j] = wn
                    th_t = W1[i].astype(np.float64) * SCALE_RAD
                    ct, stn = np.cos(th_t), np.sin(th_t)
                    vt = np.zeros(N, dtype=np.float64); vt[0] = 1.0
                    for jj, (pp, cc) in enumerate(edges_list):
                        vp, vc = vt[pp], vt[cc]
                        vt[pp] = ct[jj] * vp - stn[jj] * vc; vt[cc] = stn[jj] * vp + ct[jj] * vc
                    obj_new = 2.0 * lam_i * float(vt @ (R0 @ vt))
                    if obj_new < obj_cur - 1e-12:
                        obj_cur = obj_new; v_cur = vt; moved += 1
                    else:
                        W1[i, j] = w0
                U1[i] = v_cur; R_mat = R0 + lam_i * np.outer(v_cur, v_cur)
            if moved == 0:
                break
        return W1

    def solve_1body_warm(W2_q, w_q, g_b56_cur, W1_init, batch_size, tag):
        Rt, Bt, Ct = w_q.shape
        u_2b = decode_theta_np(W2_q.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
        P_np = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc_np = np.einsum("rbm,rbc->rcm", P_np, w_q)
        X_flat = X_rc_np.reshape(Rt * Ct, M_pair)
        w_half = (-0.5 * w_q.sum(axis=1)).ravel()
        W_cur = np.linalg.solve(X_flat @ X_flat.T + 1e-4 * np.eye(Rt * Ct), X_flat @ wx_v91_pair_scaled + 1e-4 * w_half).reshape(Rt, Ct)
        W1 = W1_init.copy()
        st0 = eval_full_np(np.vstack([W1, W2_q]), w_q, W_cur)
        print(f"  [{tag} 1b-warm] init e1={st0['e1_mha']:.4f}, e2={st0['e2_mha']:.4f}, E_gap={st0['e_gap']:.4f}, lam_eff={st0['lam_eff']:.4f}", flush=True)

        X_rc_t = torch.from_numpy(X_rc_np).to(DEV)
        w_sum1_t = torch.from_numpy(w_q.sum(axis=1)).to(DEV)
        w_l1_t = torch.from_numpy(np.sum(np.abs(w_q), axis=1)).to(DEV)
        for rd in range(5):
            u_1b_t = torch.from_numpy(decode_theta_np(W1.astype(np.float64) * SCALE_RAD)).to(DEV)
            W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
            opt = torch.optim.LBFGS([W64], lr=1.0, max_iter=200, max_eval=260, history_size=30, line_search_fn="strong_wolfe")
            best_W = [W_cur.copy()]; best_l = [1e30]

            def clos_W():
                opt.zero_grad()
                wx_pair = torch.einsum("rc,rcm->m", W64, X_rc_t) * inv_ps_t64
                wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEV)
                wx_mat[pr_t, pc_t] = wx_pair
                wx_mat = wx_mat + wx_mat.T - torch.diag(torch.diag(wx_mat))
                h1_p = 0.5 * ((h1_base_t64 - wx_mat) + (h1_base_t64 - wx_mat).T)
                evals_t, evecs_t = torch.linalg.eigh(h1_p)
                with torch.no_grad():
                    ov = torch.abs(u_1b_t @ evecs_t.detach()).cpu().numpy()
                    ri, ci = linear_sum_assignment(-ov)
                    perm = np.empty(N, dtype=np.int64); perm[ri] = ci
                matched_t = evals_t[torch.from_numpy(perm).to(DEV)]
                h1_res = (u_1b_t.T * matched_t[None, :]) @ u_1b_t - h1_p
                e1_sq = torch.sum(h1_res * h1_res); e1 = torch.sqrt(e1_sq + 1e-18)
                lam_h1 = torch.sum(torch.abs(evals_t))
                wB = W64 + w_sum1_t
                lh2_sm = 0.25 * torch.sum((w_l1_t + smooth_abs(wB, 1e-6)) ** 2)
                e_sos = ecore_minus_eta_b1 - (lam_h1 - torch.sum(evals_t)) - 0.5 * torch.sum(W64 * W64)
                e_gap = energy_upper - e_sos
                loss = 250.0 * torch.relu(e1 - 0.0185) ** 2 + 1.0 * e1_sq + 15.0 * torch.relu(3.922 - e_gap) ** 2 + 4e-8 * lh2_sm
                loss.backward()
                lv = float(loss.item())
                if np.isfinite(lv) and lv < best_l[0]:
                    best_l[0] = lv; best_W[0] = W64.detach().cpu().numpy().copy()
                return loss

            try:
                opt.step(clos_W)
            except Exception:
                pass
            W_cur = best_W[0]; del opt, W64, u_1b_t
            wx_pair = np.einsum("rc,rcm->m", W_cur, X_rc_np) / pair_scale_64
            wx_mat = np.zeros((N, N), dtype=np.float64)
            wx_mat[pair_rows, pair_cols] = wx_pair; wx_mat[pair_cols, pair_rows] = wx_pair
            h1_p = 0.5 * ((h1_base_64 - wx_mat) + (h1_base_64 - wx_mat).T)
            evals, evecs = np.linalg.eigh(h1_p)
            W1 = cd_1body(W1, evals, h1_p, evecs, g_b56_cur, batch_size=batch_size, sweeps=30)
            st_rd = eval_full_np(np.vstack([W1, W2_q]), w_q, W_cur)
            print(f"    [{tag} 1b-alt rd={rd}] e1={st_rd['e1_mha']:.4f}, e2={st_rd['e2_mha']:.4f}, E_gap={st_rd['e_gap']:.5f}, lam_eff={st_rd['lam_eff']:.5f}", flush=True)
            if st_rd["e1_mha"] <= 18.8 and st_rd["e_gap"] >= 3.920:
                break
        return W1, W_cur

    def pull_wW(W_all, w_np, W_np, max_iter=350):
        Rt, Bt, Ct = w_np.shape
        u_all = decode_theta_np(W_all.astype(np.float64) * SCALE_RAD)
        u_1b = torch.from_numpy(u_all[:N].copy()).to(DEV)
        u_2b = u_all[N:].reshape(Rt, Bt, N)
        P_t = torch.from_numpy((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]).to(DEV)
        w64 = torch.nn.Parameter(torch.from_numpy(w_np.copy()).to(DEV))
        W64 = torch.nn.Parameter(torch.from_numpy(W_np.copy()).to(DEV))
        opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.5), history_size=30, line_search_fn="strong_wolfe")
        best_st = [(w_np.copy(), W_np.copy())]; best_key = [1e30]

        def closure():
            opt.zero_grad()
            X_rc = torch.einsum("rbm,rbc->rcm", P_t, w64)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            e2_sq = torch.sum((Xf.T @ Xf - T_t64) ** 2); e2 = torch.sqrt(e2_sq + 1e-18)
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
            e1_sq = torch.sum(h1_res * h1_res); e1 = torch.sqrt(e1_sq + 1e-18)
            lam_h1 = torch.sum(torch.abs(evals_t))
            wB = W64 + torch.sum(w64, dim=1)
            lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w64, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
            e_sos = ecore_minus_eta_b1 - (lam_h1 - torch.sum(evals_t)) - 0.5 * torch.sum(W64 * W64)
            e_gap = energy_upper - e_sos
            loss = 300.0*torch.relu(e1-0.0195)**2 + 300.0*torch.relu(e2-0.0195)**2 + 0.05*(e1_sq+e2_sq) + 15.0*torch.relu(3.920-e_gap)**2 + 2e-8*lh2_sm
            loss.backward()
            e1m, e2m, eg = 1e3*float(e1.item()), 1e3*float(e2.item()), float(e_gap.item())
            key = max(0.0, e1m-19.8)**2 + max(0.0, e2m-19.8)**2 + 10.0*max(0.0, 3.916-eg)**2 + 1e-4*float(lh2_sm.item())
            if np.isfinite(key) and key < best_key[0]:
                best_key[0] = key; best_st[0] = (w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy())
            return loss

        try:
            opt.step(closure)
        except Exception:
            pass
        w_o, W_o = best_st[0]
        st = eval_full_np(W_all, w_o, W_o)
        print(f"    (w,W) pull: e1={st['e1_mha']:.4f}, e2={st['e2_mha']:.4f}, lam_eff={st['lam_eff']:.5f}, E_gap={st['e_gap']:.5f}", flush=True)
        return w_o, W_o, st

    def write_npz(path, W_all, w_init, W_init):
        Rt, Bt, Ct = w_init.shape
        u_all = decode_theta_np(W_all.astype(np.float64) * SCALE_RAD)
        z_new = dict(z_base)
        z_new["angle_words"] = W_all.astype(z_base["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(u_all[N:].reshape(Rt, Bt, N), dtype=np.float64)
        z_new["W"] = np.ascontiguousarray(w_init, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_init + w_init.sum(axis=1), dtype=np.float64)
        if "offset_W" in z_new:
            z_new["offset_W"] = np.ascontiguousarray(W_init, dtype=np.float64)
        dr.write_npz(path, z_new)

    def compile_loaders(W_all, dest, tag, batch_size):
        kmx_dir = OUT / f"kmx_{tag}_J{batch_size}"
        if kmx_dir.exists():
            shutil.rmtree(kmx_dir)
        kmx_dir.mkdir(parents=True, exist_ok=True)
        n_slots = (W_all.shape[1] + batch_size - 1) // batch_size
        slot_tof = {}
        for sk in range(n_slots):
            best_kmx, best_t = None, 10 ** 9
            for si in range(3):
                try:
                    _ir, kmx_txt, st_h8 = H8.compile_slot(
                        W_all, sk, batch_size=batch_size, time_limit=60.0, seed=si * 19 + sk, verbose=False,
                    )
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t = int(st_h8["toffolis"]); best_kmx = kmx_txt; break
                except Exception as exc:
                    print(f"    slot k={sk} J={batch_size} err: {exc}", flush=True)
            if best_kmx is None:
                raise RuntimeError(f"H8 compile failed k={sk} J={batch_size}")
            slot_tof[str(sk)] = best_t
            kp = kmx_dir / f"angle_k_{sk}.kmx"
            kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp)).to_file(str(dest / f"angle_k_{sk}.kmb"))
            print(f"    compiled k={sk:2d} J={batch_size}: {best_t:4d} T", flush=True)
        print(f"    total loader T (1 pass, J={batch_size}): {sum(slot_tof.values())} T", flush=True)
        return slot_tof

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

    def refit_and_verify_both_J(tag, W_all_J6, w_f, W_f):
        nonlocal best_verified
        Rt, Bt, Ct = w_f.shape
        stage = OUT / f"stage_{tag}_J6"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        write_npz(stage / "submission.npz", W_all_J6, w_f, W_f)
        slot_tof_6 = compile_loaders(W_all_J6, stage, f"{tag}_J6", batch_size=6)
        refit_b = OUT / f"refitB_{tag}"
        if refit_b.exists():
            shutil.rmtree(refit_b)
        rep_b = dr.run(
            stage, refit_b, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
            arm="B", rounds=10, max_evals=1000, kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
            threads=4, gauge_procs=4, verify_after=False,
        )
        print(f"  [{tag}] arm=B after: {json.dumps(rep_b.get('after'), default=str)} passes={refit_passes(rep_b)}", flush=True)
        if not refit_passes(rep_b):
            tried.append(dict(tag=tag, status="gate_fail", after=rep_b.get("after")))
            save_summary(); return
        final_dir = refit_b / "dfthcsos"
        refit_a = OUT / f"refitA_{tag}"
        if refit_a.exists():
            shutil.rmtree(refit_a)
        try:
            rep_a = dr.run(
                final_dir, refit_a, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                arm="A", rounds=6, max_evals=600, kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                threads=4, gauge_procs=4, verify_after=False,
            )
            print(f"  [{tag}] arm=A after: {json.dumps(rep_a.get('after'), default=str)} passes={refit_passes(rep_a)}", flush=True)
            if refit_passes(rep_a):
                final_dir = refit_a / "dfthcsos"
        except Exception as exc:
            print(f"  [{tag}] arm=A err: {exc}", flush=True)

        # Verify J=6
        vres6 = official_verify(final_dir)
        sc6 = vres6.get("score"); d6 = None if sc6 is None else float(sc6) - V91_SCORE
        print(f"  *** OFFICIAL VERIFY [{tag}_J6]: status={vres6.get('status')} score={sc6} delta={d6} "
              f"lam_eff={vres6.get('lambda_eff')} T={vres6.get('toffoli_count')} Q={vres6.get('num_qubits')} ***", flush=True)
        tried.append(dict(tag=f"{tag}_J6", batch_size=6, slot_tof=slot_tof_6, **vres6, delta_vs_249036178_11=d6))
        if vres6.get("status") == "PASS" and sc6 is not None and (best_verified is None or float(sc6) < float(best_verified["score"])):
            best_verified = dict(tag=f"{tag}_J6", batch_size=6, slot_tof=slot_tof_6, **vres6)
            bdir = OUT / "best_verified_dfthcsos"
            if bdir.exists():
                shutil.rmtree(bdir)
            shutil.copytree(final_dir, bdir)
            print(f"  NEW BEST VERIFIED: {float(sc6):,.2f} -> {bdir}", flush=True)
        save_summary()

        # Also gauge-transform the EXACT SAME refitted candidate to J=5 (2.5e-14 zero loss!) & verify!
        u_exact = decode_theta_np(W_all_J6.astype(np.float64) * SCALE_RAD)
        W_all_J5 = encode_exact_b56_J(u_exact, g_b56_J5, np.arange(len(W_all_J6)))
        dir5 = OUT / f"cand_{tag}_J5"
        if dir5.exists():
            shutil.rmtree(dir5)
        dir5.mkdir(parents=True, exist_ok=True)
        z_ref = dict(np.load(final_dir / "submission.npz", allow_pickle=False))
        z_ref["angle_words"] = W_all_J5.astype(z_base["angle_words"].dtype)
        dr.write_npz(dir5 / "submission.npz", z_ref)
        slot_tof_5 = compile_loaders(W_all_J5, dir5, f"{tag}_J5", batch_size=5)
        vres5 = official_verify(dir5)
        sc5 = vres5.get("score"); d5 = None if sc5 is None else float(sc5) - V91_SCORE
        print(f"  *** OFFICIAL VERIFY [{tag}_J5]: status={vres5.get('status')} score={sc5} delta={d5} "
              f"lam_eff={vres5.get('lambda_eff')} T={vres5.get('toffoli_count')} Q={vres5.get('num_qubits')} ***", flush=True)
        tried.append(dict(tag=f"{tag}_J5", batch_size=5, slot_tof=slot_tof_5, **vres5, delta_vs_249036178_11=d5))
        if vres5.get("status") == "PASS" and sc5 is not None and (best_verified is None or float(sc5) < float(best_verified["score"])):
            best_verified = dict(tag=f"{tag}_J5", batch_size=5, slot_tof=slot_tof_5, **vres5)
            bdir = OUT / "best_verified_dfthcsos"
            if bdir.exists():
                shutil.rmtree(bdir)
            shutil.copytree(dir5, bdir)
            print(f"  NEW BEST VERIFIED: {float(sc5):,.2f} -> {bdir}", flush=True)
        save_summary()

    # Missions: B=111 (Kkeep=71, 40 free/r) FIRST, then B=105 SEL=10 (Kkeep=61, 44 free/r)!
    SPECS = [
        dict(name="WG_R9_B111_C46", Rt=9, Bt=111, Ct=46, Kkeep=71, s1_evals=2400),
        dict(name="WG_R9_B105_C46", Rt=9, Bt=105, Ct=46, Kkeep=61, s1_evals=3000),
    ]
    save_summary()

    for sp in SPECS:
        name, Rt, Bt, Ct, Kkeep = sp["name"], sp["Rt"], sp["Bt"], sp["Ct"], sp["Kkeep"]
        N2 = Rt * Bt
        A = N + N2; H = (A + 15) // 16; sel = (A - 1).bit_length()
        print(f"\n================ {name} (A={A}, H={H}, sel={sel}, Kkeep={Kkeep}, free={Bt-Kkeep}/r) ================", flush=True)
        try:
            # Build warm-grid initialization: top Kkeep LOCKED on V91 exact 7-bit grid, next (Bt-Kkeep) FREE!
            u_flat = np.zeros((N2, N), dtype=np.float64)
            w_cur = np.zeros((Rt, Bt, Ct), dtype=np.float64)
            locked = np.zeros(N2, dtype=bool)
            W2_q = np.zeros((N2, N - 1), dtype=np.int64)
            for r in range(Rt):
                imp = np.sum(w64_v91[r] ** 2, axis=1)
                ord_b = np.argsort(-imp)[:Bt]  # top Kkeep locked, next Bt-Kkeep free!
                for bi, orig_b in enumerate(ord_b):
                    idx = r * Bt + bi
                    u_flat[idx] = u_2b_v91[r, orig_b]
                    if bi < Kkeep:
                        locked[idx] = True
                # Exact lstsq w for initial kept subset
                Pr = P_v91[r, ord_b]
                G = Pr @ Pr.T + 1e-8 * np.eye(Bt)
                w_cur[r] = np.linalg.solve(G, Pr @ X_v91[r].T)
            # Gauge-transform all locked top vectors to g_b56_J6 (2.5e-14 ZERO loss!)
            lock_idx = np.flatnonzero(locked)
            W2_q[lock_idx] = encode_exact_b56_J(u_flat[lock_idx], g_b56_J6, lock_idx + N)
            u_lock_chk = decode_theta_np(W2_q[lock_idx].astype(np.float64) * SCALE_RAD)
            max_gerr = float(np.max(np.abs(np.abs(np.sum(u_lock_chk * u_flat[lock_idx], axis=1)) - 1.0)))
            u_flat[lock_idx] = u_lock_chk
            W_cur = W64_v91.copy()
            e2_0, lh2_0 = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_cur, W_cur)
            print(f"  [{name}] warm-grid init: locked={lock_idx.size}/{N2}, gauge_err={max_gerr:.2e}, init e2={e2_0:.3f} mHa, lam_h2={lh2_0:.2f}", flush=True)

            # Stage 1: Optimize ONLY the tiny free vectors + all (w, W)
            u_flat, w_cur, W_cur = heal_free_vecs(u_flat, locked, w_cur, W_cur, 2e-8, sp["s1_evals"], f"{name} S1a")
            e2_1, lh2_1 = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_cur, W_cur)
            print(f"  [{name}] after S1a: e2={e2_1:.4f} mHa, lam_h2={lh2_1:.2f}", flush=True)
            if e2_1 > 18.8:
                u_flat, w_cur, W_cur = heal_free_vecs(u_flat, locked, w_cur, W_cur, 0.0, 2000, f"{name} S1b")
                e2_1, lh2_1 = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_cur, W_cur)
                print(f"  [{name}] after S1b: e2={e2_1:.4f} mHa, lam_h2={lh2_1:.2f}", flush=True)

            # Stage 2: Progressively quantize ONLY the tiny remaining free vectors (20/batch = ~0.4% wt/batch!)
            b_idx = 0
            while not np.all(locked):
                b_idx += 1
                rem = np.flatnonzero(~locked)
                n_rem = int(rem.size)
                k_b = min(20, n_rem) if n_rem > 25 else n_rem
                wnorm = np.linalg.norm(w_cur.reshape(N2, Ct), axis=1)
                pick = rem[np.argsort(-wnorm[rem])[:k_b]]
                w_frac = float(np.sum(wnorm[pick] ** 2) / max(float(np.sum(wnorm ** 2)), 1e-18))
                W2_q[pick] = encode_exact_b56_J(u_flat[pick], g_b56_J6, pick + N)
                u_flat[pick] = decode_theta_np(W2_q[pick].astype(np.float64) * SCALE_RAD)
                locked[pick] = True
                n_after = int((~locked).sum())
                e2_pre, lh2_pre = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_cur, W_cur)
                if n_after > 0:
                    alpha_q = 0.0 if e2_pre > 19.2 else 2e-8
                    u_flat, w_cur, W_cur = heal_free_vecs(u_flat, locked, w_cur, W_cur, alpha_q, 280, f"{name} b={b_idx}")
                    e2_post, lh2_post = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_cur, W_cur)
                else:
                    e2_post, lh2_post = e2_pre, lh2_pre
                print(f"    [{name} b={b_idx:2d} lock+{len(pick):2d} rem={n_after:3d} wt={100*w_frac:4.2f}%] "
                      f"pre={e2_pre:.4f} post={e2_post:.4f} mHa lam_h2={lh2_post:.2f}", flush=True)

            # Stage 3: Exact Rank-2 1-by-1 CD across ALL N2 vectors (step=1!)
            W2_q, w_cur, W_cur = polish_2b_1by1(W2_q, w_cur, W_cur, g_b56_J6, batch_size=6, rounds=3)
            # Stage 4: V91 1-body warmstart + alternating W_rho_c L-BFGS / 1-body CD
            W1, W_cur = solve_1body_warm(W2_q, w_cur, g_b56_J6, W1_v91_J6, batch_size=6, tag=name)
            W_all_J6 = np.vstack([W1, W2_q])
            w_f, W_f, st_f = pull_wW(W_all_J6, w_cur, W_cur, max_iter=350)
            np.savez_compressed(OUT / f"cand_{name}.npz", angle_words=W_all_J6, w=w_f, W=W_f,
                                e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]))
            tried.append(dict(tag=name, status="pulled", pull=st_f))
            save_summary()
            if st_f["e1_mha"] <= 20.50 and st_f["e2_mha"] <= 20.50:
                refit_and_verify_both_J(name, W_all_J6, w_f, W_f)
            else:
                print(f"  [{name}] pull above 20.50 mHa ({st_f['e1_mha']:.3f}, {st_f['e2_mha']:.3f}); skipping refit.", flush=True)
        except Exception as exc:
            print(f"  [{name}] ERROR: {exc}", flush=True)
            traceback.print_exc()
            tried.append(dict(tag=name, status="error", error=str(exc)))
            save_summary()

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
    kdir = EXP / "kaggle_jiyujia_warmgrid_j6"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_warmgrid_j6.py"
    kpath.write_text(b64 + "\n" + KERNEL_BODY)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-warmgrid-j6-20261201",
        "title": "qcc-chem-warmgrid-j6-20261201",
        "code_file": "run_warmgrid_j6.py",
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

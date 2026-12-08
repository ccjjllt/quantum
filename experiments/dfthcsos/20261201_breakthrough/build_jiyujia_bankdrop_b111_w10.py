#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-bankdrop-b111-w10-20261201 (PRIVATE CPU).

Exact 1-Bank-Drop Warm-Grid Pruning on B=111 (A=1075, H=68, T_heur=6054 (-446 T!))
preserving V91's EXACT 10 wired b0 slots {2,3,4,6,8,9,10,12,13,14} (rank <= 25):
- Drops the 1 lowest-weight interior 16-row bank per rho (127-16=111 -> exact mod-16 shift!).
- Keeps ALL remaining 567 vectors (59% of vectors, ~69% of weight!) AND W_v91[:76]
  100% LOCKED on V91's exact 7-bit + b56 + v91_10_b0 lattice with ZERO bit edits!
- Unfreezes 27 pure interior 16-row banks (3 per rho = 432 free vectors), solves continuous
  Stage 1, then locks ONE BANK AT A TIME (27 batches, ~1% weight/batch!) with EXHAUSTIVE
  2^3=8 optimal f_k[bank] selection per wired chain!
- Followed by Rank-2 1-by-1 CD, V91 1-body warmstart (0 edits to W_v91[:76]!),
  H8 J=5 compilation (10 wired slots ~190T!), dfthc_refit (arm=B + A), and official verify.py!
"""
import base64
import gzip
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
SRC = EXP / "kaggle_ccjjllt_gpu_turbo" / "run_gpu_turbo.py"

KERNEL_BODY = r'''# qcc-chem-bankdrop-b111-w10-20261201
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
SUMMARY_NAME = "bankdrop_b111_w10_summary.json"
E_GAP_MIN = 3.914898
V91_WIRED_10 = {2, 3, 4, 6, 8, 9, 10, 12, 13, 14}
WIRED_CHAINS = [[0], [1, 2, 3, 4], [5, 6], [7, 8, 9, 10], [11, 12, 13, 14]]


def main():
    t0 = time.time()
    print(f"=== BANK-DROP WARM-GRID B=111 V91-10-WIRED (device={DEV}) ===", flush=True)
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
        raise FileNotFoundError("v91_base/submission.npz not found")
    shutil.copy2(npz_hits[0], BASE_DIR / "submission.npz")

    inp = load_inputs(BASE_DIR / "submission.npz")
    z_base = dict(np.load(BASE_DIR / "submission.npz", allow_pickle=False))
    W_v91 = z_base["angle_words"].astype(np.int64)
    edges_list = [(int(p), int(c)) for p, c in z_base["tree_edges"]]
    w64_v91 = inp.w.astype(np.float64)
    W64_v91 = inp.W.astype(np.float64)
    N = 76; Rt, Bt, Ct = 9, 111, 46; N2 = Rt * Bt; A = N + N2; H = (A + 15) // 16
    SCALE_RAD = np.pi / 64.0
    g_b56 = (((W_v91[:16, :5] >> 5) ^ (W_v91[:16, :5] >> 6)) & 1).copy()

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
    INT_B0 = np.arange(128) & 1
    INT_B56 = ((np.arange(128) >> 5) ^ (np.arange(128) >> 6)) & 1
    VALID_B56 = {b56: np.where(INT_B56 == b56)[0] for b56 in (0, 1)}
    VALID_B56_B0 = {(b56, b0): np.where((INT_B56 == b56) & (INT_B0 == b0))[0] for b56 in (0, 1) for b0 in (0, 1)}

    def smooth_abs(x, eps=1e-8):
        return torch.sqrt(x * x + eps)

    def decode_theta_np(theta_np):
        v = np.zeros((theta_np.shape[0], N), dtype=np.float64); v[:, 0] = 1.0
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

    def eval_2b_np(u_2b, w64, W64):
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w64)
        Xf = X_rc.reshape(Rt * Ct, M_pair)
        e2 = float(np.linalg.norm(Xf.T @ Xf - T_64))
        wB = W64 + w64.sum(axis=1)
        lam_h2 = float(0.25 * np.sum((np.sum(np.abs(w64), axis=1) + np.abs(wB)) ** 2))
        return 1e3 * e2, lam_h2

    def eval_full_np(W_words, w64, W64):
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

    def snap_b56_1d(ang, want_b56):
        w = np.zeros(len(ang), dtype=np.int64)
        for b56 in (0, 1):
            idx = np.flatnonzero(want_b56 == b56)
            if idx.size:
                ci = VALID_B56[b56]
                w[idx] = ci[np.argmin(1.0 - np.cos(ang[idx, None] - INT_TH[ci][None, :]), axis=1)]
        return w

    def snap_b56_b0_1d(ang, want_b56, b0_tgt):
        w = np.zeros(len(ang), dtype=np.int64)
        for b56 in (0, 1):
            for b0 in (0, 1):
                idx = np.flatnonzero((want_b56 == b56) & (b0_tgt == b0))
                if idx.size:
                    ci = VALID_B56_B0[(b56, b0)]
                    w[idx] = ci[np.argmin(1.0 - np.cos(ang[idx, None] - INT_TH[ci][None, :]), axis=1)]
        return w

    # Extract V91 exact g_lo for the 10 wired slots
    g_lo_v91 = {}
    for k in sorted(V91_WIRED_10):
        for s in range(5):
            d_v91 = (W_v91[:, 5 * k + s] ^ W_v91[:, 5 * (k - 1) + s]) & 1
            g_lo_v91[(k, s)] = d_v91[:16].copy()

    # Precompute V91 matrices & exact 1-bank-drop subset (B=127 -> 111, H=68)
    u_v91_all = decode_theta_np(W_v91.astype(np.float64) * SCALE_RAD)
    u_2b_v91 = u_v91_all[N:].reshape(9, 127, N)
    P_v91 = (u_2b_v91[:, :, pair_rows] * u_2b_v91[:, :, pair_cols]) * pair_scale_64[None, None, :]
    X_v91 = np.einsum("rbm,rbc->rcm", P_v91, w64_v91)
    wx_v91_pair_scaled = np.einsum("rc,rcm->m", W64_v91, X_v91)

    keep_rows = list(range(N))
    free_banks_new = []
    cur_off = N
    w_init = np.zeros((Rt, Bt, Ct), dtype=np.float64)
    for r in range(Rt):
        imp = np.sum(w64_v91[r] ** 2, axis=1)
        a0 = N + r * 127; a1 = a0 + 127
        b_start = (a0 + 15) // 16; b_end = a1 // 16
        b_wts = sorted([(b, float(imp[16 * b - a0:16 * b - a0 + 16].sum())) for b in range(b_start, b_end)], key=lambda x: x[1])
        drop_b = b_wts[0][0]
        unfreeze_bs = {b_wts[1][0], b_wts[2][0], b_wts[3][0]}  # 3 lowest remaining full banks per r = 48 vecs/r (432 free!)
        kept_b_idx = []
        for a in range(a0, a1):
            b_old = a >> 4
            if b_old == drop_b:
                continue
            if b_old in unfreeze_bs and (a & 15) == 0:
                free_banks_new.append(cur_off >> 4)
            keep_rows.append(a)
            kept_b_idx.append(a - a0)
            cur_off += 1
        Pr = P_v91[r, kept_b_idx]
        w_init[r] = np.linalg.solve(Pr @ Pr.T + 1e-8 * np.eye(Bt), Pr @ X_v91[r].T)

    W_sub = W_v91[keep_rows].copy()
    assert W_sub.shape == (A, 75)
    W2_q = W_sub[N:].copy()
    u_flat = decode_theta_np(W2_q.astype(np.float64) * SCALE_RAD)
    locked = np.ones(N2, dtype=bool)
    for fb in free_banks_new:
        i0 = 16 * fb - N; i1 = i0 + 16
        assert 0 <= i0 and i1 <= N2
        locked[i0:i1] = False

    ranks0 = [slot_rank(W_sub, k) for k in range(15)]
    e2_0, lh2_0 = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_init, W64_v91)
    print(f"  1-bank-drop B=111 init: locked={int(locked.sum())}/{N2} ({len(free_banks_new)} free banks), "
          f"init e2={e2_0:.3f} mHa, lam_h2={lh2_0:.2f}", flush=True)
    print(f"  initial exact slot_ranks: {ranks0}", flush=True)

    def encode_bank_optimal_fk(U_16, row_weights_16):
        """Encode 1 full 16-row bank (low=0..15) with EXHAUSTIVE optimal f_k[bank] per wired chain!"""
        lows = np.arange(16, dtype=np.int64)
        v = U_16.copy()
        ang = np.zeros((16, N - 1), dtype=np.float64)
        r2 = np.zeros((16, N - 1), dtype=np.float64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]; s = j % 5
            vp, vc = v[:, p].copy(), v[:, c].copy()
            r2[:, j] = vp * vp + vc * vc + 1e-12
            sm = np.abs(vp) <= 1e-12
            a = np.where(sm, np.pi / 2.0, np.arctan(vc / np.where(sm, 1.0, vp)))
            want = g_b56[lows, s]
            a = np.where(sm, np.where(want == 1, np.pi / 2.0, 1.5 * np.pi), np.where(want == 1, a + np.pi, a)) % (2.0 * np.pi)
            ang[:, j] = a
            cs = np.cos(a); sn = np.sin(a)
            v[:, p] = cs * vp + sn * vc; v[:, c] = -sn * vp + cs * vc

        W_bank = np.zeros((16, N - 1), dtype=np.int64)
        wt_row = np.asarray(row_weights_16, dtype=np.float64) + 1e-12
        for s in range(5):
            want_b56 = g_b56[lows, s]
            for ch in WIRED_CHAINS:
                if len(ch) == 1:
                    j0 = 5 * ch[0] + s
                    W_bank[:, j0] = snap_b56_1d(ang[:, j0], want_b56)
                else:
                    n_f = len(ch) - 1  # 1 or 3 bank bits -> 2 or 8 combinations!
                    best_tot = 1e300
                    best_W_ch = None
                    for mask in range(1 << n_f):
                        cand_W = np.zeros((2, 16, len(ch)), dtype=np.int64)
                        cand_err = np.zeros((2, 16), dtype=np.float64)
                        for c_start in (0, 1):
                            b0_cur = np.full(16, c_start, dtype=np.int64)
                            for ci_idx, k in enumerate(ch):
                                j_cur = 5 * k + s
                                if ci_idx > 0:
                                    f_bit = (mask >> (ci_idx - 1)) & 1
                                    b0_cur = b0_cur ^ f_bit ^ g_lo_v91[(k, s)]
                                w_c = snap_b56_b0_1d(ang[:, j_cur], want_b56, b0_cur)
                                cand_W[c_start, :, ci_idx] = w_c
                                cand_err[c_start] += r2[:, j_cur] * (1.0 - np.cos(ang[:, j_cur] - w_c * SCALE_RAD))
                        pick = (cand_err[1] < cand_err[0]).astype(np.int64)
                        tot_err = float(np.sum(wt_row * np.minimum(cand_err[0], cand_err[1])))
                        if tot_err < best_tot:
                            best_tot = tot_err
                            rows_ar = np.arange(16)
                            best_W_ch = np.stack([cand_W[pick, rows_ar, ci_idx] for ci_idx in range(len(ch))], axis=1)
                    for ci_idx, k in enumerate(ch):
                        W_bank[:, 5 * k + s] = best_W_ch[:, ci_idx]
        return W_bank

    def heal_free_vecs(u_fl, lock_m, w_cur, W_cur, alpha_q, max_evals, lbl):
        lock_idx = np.flatnonzero(lock_m); free_idx = np.flatnonzero(~lock_m)
        u_lk = u_fl[lock_idx]
        P_lk_t = torch.from_numpy(((u_lk[:, pair_rows] * u_lk[:, pair_cols]) * pair_scale_64[None, :]).astype(np.float32)).to(DEV)
        lk_t = torch.from_numpy(lock_idx.astype(np.int64)).to(DEV)
        fr_t = torch.from_numpy(free_idx.astype(np.int64)).to(DEV)
        u_fp = torch.nn.Parameter(torch.from_numpy(u_fl[free_idx].astype(np.float32).copy()).to(DEV))
        w_p = torch.nn.Parameter(torch.from_numpy(w_cur.astype(np.float32).copy()).to(DEV))
        W_p = torch.nn.Parameter(torch.from_numpy(W_cur.astype(np.float32).copy()).to(DEV))
        opt = torch.optim.LBFGS([u_fp, w_p, W_p], lr=1.0, max_iter=max_evals, max_eval=int(max_evals * 1.05),
                                tolerance_grad=1e-10, tolerance_change=1e-12, history_size=40, line_search_fn="strong_wolfe")
        best = [1e30, u_fl[free_idx].copy(), w_cur.copy(), W_cur.copy()]; cnt = [0]; t_h = time.time()

        def clos():
            opt.zero_grad()
            u_fn = u_fp / torch.linalg.norm(u_fp, dim=-1, keepdim=True).clamp(min=1e-12)
            P_fr = (u_fn[:, pr_t] * u_fn[:, pc_t]) * ps_t32[None, :]
            P_all = torch.empty((N2, M_pair), dtype=torch.float32, device=DEV)
            P_all[lk_t] = P_lk_t; P_all[fr_t] = P_fr
            X_rc = torch.einsum("rbm,rbc->rcm", P_all.view(Rt, Bt, M_pair), w_p)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            e2_sq = torch.sum((Xf.T @ Xf - T_t32) ** 2)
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
                    uf = (u_fp / torch.linalg.norm(u_fp, dim=-1, keepdim=True).clamp(min=1e-12)).detach().cpu().numpy().astype(np.float64).copy()
                best[1] = uf; best[2] = w_p.detach().cpu().numpy().astype(np.float64).copy(); best[3] = W_p.detach().cpu().numpy().astype(np.float64).copy()
            if max_evals >= 1000 and cnt[0] % 500 == 0:
                print(f"    [{lbl} ev={cnt[0]:4d}/{max_evals}] ({time.time()-t_h:5.1f}s) e2={1e3*float(torch.sqrt(e2_sq).item()):.3f} mHa", flush=True)
            return loss

        try:
            opt.step(clos)
        except Exception as exc:
            print(f"    [{lbl}] early stop: {exc}", flush=True)
        u_out = u_fl.copy(); u_out[free_idx] = best[1]
        del opt, u_fp, w_p, W_p, P_lk_t, lk_t, fr_t
        return u_out, best[2], best[3]

    # Stage 1: Continuous optimization of ONLY the 27 free interior banks (432 vecs) + all (w, W)
    w_cur, W_cur = w_init.copy(), W64_v91.copy()
    u_flat, w_cur, W_cur = heal_free_vecs(u_flat, locked, w_cur, W_cur, 2e-8, 2500, "S1a")
    e2_1, lh2_1 = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_cur, W_cur)
    print(f"  After Stage 1a: e2={e2_1:.4f} mHa, lam_h2={lh2_1:.2f}", flush=True)
    if e2_1 > 18.8:
        u_flat, w_cur, W_cur = heal_free_vecs(u_flat, locked, w_cur, W_cur, 0.0, 2000, "S1b")
        e2_1, lh2_1 = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_cur, W_cur)
        print(f"  After Stage 1b: e2={e2_1:.4f} mHa, lam_h2={lh2_1:.2f}", flush=True)

    # Stage 2: Lock 1 bank at a time (27 banks, dynamically picking largest-weight remaining bank!)
    rem_banks = list(free_banks_new)
    b_step = 0
    while rem_banks:
        b_step += 1
        wnorm2 = np.sum(w_cur.reshape(N2, Ct) ** 2, axis=1)
        tot_w = max(float(wnorm2.sum()), 1e-18)
        b_scores = [(fb, float(wnorm2[16 * fb - N:16 * fb - N + 16].sum())) for fb in rem_banks]
        fb_pick, b_wt = max(b_scores, key=lambda x: x[1])
        rem_banks.remove(fb_pick)
        i0 = 16 * fb_pick - N; i1 = i0 + 16
        W_b = encode_bank_optimal_fk(u_flat[i0:i1], wnorm2[i0:i1])
        W2_q[i0:i1] = W_b
        u_flat[i0:i1] = decode_theta_np(W_b.astype(np.float64) * SCALE_RAD)
        locked[i0:i1] = True
        e2_pre, lh2_pre = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_cur, W_cur)
        if rem_banks:
            alpha_q = 0.0 if e2_pre > 19.2 else 2e-8
            u_flat, w_cur, W_cur = heal_free_vecs(u_flat, locked, w_cur, W_cur, alpha_q, 320, f"bank {b_step}")
            e2_post, lh2_post = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_cur, W_cur)
        else:
            e2_post, lh2_post = e2_pre, lh2_pre
        print(f"    [bank {b_step:2d}/27 fb={fb_pick:2d} rem={len(rem_banks):2d} wt={100*b_wt/tot_w:4.2f}%] "
              f"({time.time()-t0:6.1f}s) pre={e2_pre:.4f} post={e2_post:.4f} mHa lam_h2={lh2_post:.2f}", flush=True)

    # Verify exact ranks!
    W_all_pre = np.vstack([W_v91[:N], W2_q])
    ranks_q = [slot_rank(W_all_pre, k) for k in range(15)]
    print(f"  Post-bank-lock exact slot_ranks: {ranks_q}", flush=True)
    for k in V91_WIRED_10:
        assert ranks_q[k] <= 25, f"wired slot {k} rank {ranks_q[k]} > 25"

    # Stage 3: Rank-2 1-by-1 CD respecting step_col on V91_WIRED_10 (step=2 on wired + pred!)
    protect = set(V91_WIRED_10) | {k - 1 for k in V91_WIRED_10}
    step_col = np.ones(75, dtype=np.int64)
    for k in protect:
        step_col[5 * k:5 * k + 5] = 2
    lows2 = (np.arange(N2, dtype=np.int64) + N) & 15

    for rd in range(3):
        u_2b = decode_theta_np(W2_q.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
        P_t = torch.from_numpy((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]).to(DEV)
        w64 = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
        W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
        opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=250, max_eval=320, history_size=35, line_search_fn="strong_wolfe")
        best_s = [(w_cur.copy(), W_cur.copy())]; best_l = [1e30]
        e2_b, _ = eval_2b_np(u_2b, w_cur, W_cur)
        aw = 1e-8 if e2_b > 19.5 else 3e-8
        def clos():
            opt.zero_grad()
            X_rc = torch.einsum("rbm,rbc->rcm", P_t, w64)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            e2_sq = torch.sum((Xf.T @ Xf - T_t64) ** 2)
            wB = W64 + torch.sum(w64, dim=1)
            lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w64, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
            loss = e2_sq + aw * lh2_sm
            loss.backward()
            lv = float(loss.item())
            if np.isfinite(lv) and lv < best_l[0]:
                best_l[0] = lv; best_s[0] = (w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy())
            return loss
        try:
            opt.step(clos)
        except Exception:
            pass
        w_cur, W_cur = best_s[0]; del opt, w64, W64
        e2_a, lh2_a = eval_2b_np(u_2b, w_cur, W_cur)
        print(f"    [rank2 rd={rd}] after (w,W): e2={e2_a:.4f} mHa, lam_h2={lh2_a:.2f}", flush=True)

        w_t = torch.from_numpy(w_cur).to(DEV)
        with torch.no_grad():
            X_rc_t = torch.einsum("rbm,rbc->rcm", P_t, w_t)
            S_res_t = X_rc_t.reshape(Rt * Ct, M_pair).T @ X_rc_t.reshape(Rt * Ct, M_pair) - T_t64
        order = np.argsort(-np.linalg.norm(w_cur.reshape(N2, Ct), axis=1))
        tot_acc = 0
        for sw in range(2):
            th_g = torch.nn.Parameter(torch.from_numpy(W2_q.astype(np.float64) * SCALE_RAD).to(DEV))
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
                    w_rb = w_t[r, b]; alpha_rb = float(torch.dot(w_rb, w_rb).item())
                    if alpha_rb < 1e-14:
                        continue
                    low = int(lows2[idx])
                    j_list = np.argsort(-g_abs[idx])[:18]
                    for _st in range(3):
                        w_row = W2_q[idx]; cand_list, cand_meta = [], []
                        for j in j_list:
                            j = int(j); w0 = int(w_row[j]); st = int(step_col[j]); wb56 = int(g_b56[low, j % 5])
                            for sgn in (-1, 1):
                                wn = (w0 + sgn * st) % 128
                                if (((wn >> 5) ^ (wn >> 6)) & 1) != wb56:
                                    continue
                                if st == 2 and (wn & 1) != (w0 & 1):
                                    continue
                                rc = w_row.copy(); rc[j] = wn
                                cand_list.append(rc); cand_meta.append((j, wn))
                        if not cand_list:
                            break
                        th_c = torch.from_numpy(np.asarray(cand_list, dtype=np.float64) * SCALE_RAD).to(DEV)
                        u_c = decode_theta_torch(th_c)
                        P_c = (u_c[:, pr_t] * u_c[:, pc_t]) * ps_t64[None, :]
                        dP = P_c - P_t[r, b][None, :]
                        z = X_rc_t[r].T @ w_rb; z_z = torch.dot(z, z)
                        s_d = dP @ S_res_t
                        z_sd = s_d @ z; d_sd = torch.sum(dP * s_d, dim=1)
                        z_d = dP @ z; d_d = torch.sum(dP * dP, dim=1)
                        delta = 4.0*z_sd + 2.0*alpha_rb*d_sd + 2.0*(z_z*d_d + z_d*z_d) + 4.0*alpha_rb*z_d*d_d + (alpha_rb*alpha_rb)*(d_d*d_d)
                        bk = int(torch.argmin(delta).item())
                        if float(delta[bk].item()) < -1e-11:
                            jw, wnw = cand_meta[bk]; W2_q[idx, jw] = wnw
                            dPw = dP[bk]; P_t[r, b] = P_c[bk]
                            X_rc_t[r] = X_rc_t[r] + torch.outer(w_rb, dPw)
                            S_res_t = S_res_t + torch.outer(z, dPw) + torch.outer(dPw, z) + alpha_rb * torch.outer(dPw, dPw)
                            sw_acc += 1
                        else:
                            break
                Xf_t = X_rc_t.reshape(Rt * Ct, M_pair); S_res_t = Xf_t.T @ Xf_t - T_t64
                e2_sw = 1e3 * float(torch.sqrt(torch.sum(S_res_t * S_res_t)).item())
            tot_acc += sw_acc
            print(f"    [rank2 rd={rd} sw={sw}] acc={sw_acc:4d} e2={e2_sw:.4f} mHa", flush=True)
            if sw_acc == 0:
                break
        del w_t, X_rc_t, S_res_t, P_t
        if tot_acc == 0:
            break

    # Stage 4: V91 1-body warmstart (W1 starts at exact W_v91[:76], 0 edits!) + alternating W_rho_c L-BFGS & CD
    u_2b = decode_theta_np(W2_q.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
    P_np = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
    X_rc_np = np.einsum("rbm,rbc->rcm", P_np, w_cur)
    X_flat = X_rc_np.reshape(Rt * Ct, M_pair)
    w_half = (-0.5 * w_cur.sum(axis=1)).ravel()
    W_cur = np.linalg.solve(X_flat @ X_flat.T + 1e-4 * np.eye(Rt * Ct), X_flat @ wx_v91_pair_scaled + 1e-4 * w_half).reshape(Rt, Ct)
    W1 = W_v91[:N].copy()
    st0 = eval_full_np(np.vstack([W1, W2_q]), w_cur, W_cur)
    print(f"  [1b-warm] init e1={st0['e1_mha']:.4f}, e2={st0['e2_mha']:.4f}, E_gap={st0['e_gap']:.4f}, lam_eff={st0['lam_eff']:.4f}", flush=True)

    X_rc_t = torch.from_numpy(X_rc_np).to(DEV)
    w_sum1_t = torch.from_numpy(w_cur.sum(axis=1)).to(DEV)
    w_l1_t = torch.from_numpy(np.sum(np.abs(w_cur), axis=1)).to(DEV)
    for rd in range(5):
        u_1b_t = torch.from_numpy(decode_theta_np(W1.astype(np.float64) * SCALE_RAD)).to(DEV)
        W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
        opt = torch.optim.LBFGS([W64], lr=1.0, max_iter=200, max_eval=260, history_size=30, line_search_fn="strong_wolfe")
        best_W = [W_cur.copy()]; best_l = [1e30]
        def clos_W():
            opt.zero_grad()
            wx_pair = torch.einsum("rc,rcm->m", W64, X_rc_t) * inv_ps_t64
            wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEV)
            wx_mat[pr_t, pc_t] = wx_pair; wx_mat = wx_mat + wx_mat.T - torch.diag(torch.diag(wx_mat))
            h1_p = 0.5 * ((h1_base_t64 - wx_mat) + (h1_base_t64 - wx_mat).T)
            evals_t, evecs_t = torch.linalg.eigh(h1_p)
            with torch.no_grad():
                ov = torch.abs(u_1b_t @ evecs_t.detach()).cpu().numpy()
                ri, ci = linear_sum_assignment(-ov); perm = np.empty(N, dtype=np.int64); perm[ri] = ci
            matched_t = evals_t[torch.from_numpy(perm).to(DEV)]
            h1_res = (u_1b_t.T * matched_t[None, :]) @ u_1b_t - h1_p
            e1_sq = torch.sum(h1_res * h1_res); e1 = torch.sqrt(e1_sq + 1e-18)
            lam_h1 = torch.sum(torch.abs(evals_t))
            wB = W64 + w_sum1_t
            lh2_sm = 0.25 * torch.sum((w_l1_t + smooth_abs(wB, 1e-6)) ** 2)
            e_sos = ecore_minus_eta_b1 - (lam_h1 - torch.sum(evals_t)) - 0.5 * torch.sum(W64 * W64)
            e_gap = energy_upper - e_sos
            loss = 250.0*torch.relu(e1-0.0185)**2 + 1.0*e1_sq + 15.0*torch.relu(3.922-e_gap)**2 + 4e-8*lh2_sm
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
        # 1-body CD respecting step_col!
        wx_pair = np.einsum("rc,rcm->m", W_cur, X_rc_np) / pair_scale_64
        wx_mat = np.zeros((N, N), dtype=np.float64); wx_mat[pair_rows, pair_cols] = wx_pair; wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base_64 - wx_mat) + (h1_base_64 - wx_mat).T)
        evals, evecs = np.linalg.eigh(h1_p)
        U1 = decode_theta_np(W1.astype(np.float64) * SCALE_RAD)
        ri, ci = linear_sum_assignment(-np.abs(U1 @ evecs))
        evals_m = np.empty(N, dtype=np.float64); evals_m[ri] = evals[ci]
        R_mat = (U1.T * evals_m[None, :]) @ U1 - h1_p
        for _sw in range(30):
            moved = 0
            for i in np.argsort(-np.abs(evals_m)):
                lam_i = float(evals_m[i])
                if abs(lam_i) < 1e-6:
                    continue
                ui = U1[i]; R0 = R_mat - lam_i * np.outer(ui, ui)
                th_i = W1[i].astype(np.float64) * SCALE_RAD; cs_i, sn_i = np.cos(th_i), np.sin(th_i)
                vh = np.zeros((N, N), dtype=np.float64); vh[0, 0] = 1.0
                for j, (p, c) in enumerate(edges_list):
                    vh[j + 1] = vh[j]; vp, vc = vh[j, p], vh[j, c]
                    vh[j + 1, p] = cs_i[j]*vp - sn_i[j]*vc; vh[j + 1, c] = sn_i[j]*vp + cs_i[j]*vc
                v_cur = vh[N - 1]; obj_cur = 2.0 * lam_i * float(v_cur @ (R0 @ v_cur))
                gv = 4.0 * lam_i * (R0 @ v_cur); g_th = np.zeros(75, dtype=np.float64)
                for j in range(74, -1, -1):
                    p, c = edges_list[j]; gp, gc = gv[p], gv[c]
                    g_th[j] = -gp * vh[j + 1, c] + gc * vh[j + 1, p]
                    gv[p] = cs_i[j]*gp + sn_i[j]*gc; gv[c] = -sn_i[j]*gp + cs_i[j]*gc
                for j in np.argsort(-np.abs(g_th))[:25]:
                    w0 = int(W1[i, j]); st = int(step_col[j]); wb56 = int(g_b56[i & 15, j % 5])
                    wn = (w0 + (-st if g_th[j] > 0 else st)) % 128
                    if (((wn >> 5) ^ (wn >> 6)) & 1) != wb56:
                        continue
                    if st == 2 and (wn & 1) != (w0 & 1):
                        continue
                    W1[i, j] = wn
                    th_t = W1[i].astype(np.float64) * SCALE_RAD; ct, stn = np.cos(th_t), np.sin(th_t)
                    vt = np.zeros(N, dtype=np.float64); vt[0] = 1.0
                    for jj, (pp, cc) in enumerate(edges_list):
                        vp, vc = vt[pp], vt[cc]; vt[pp] = ct[jj]*vp - stn[jj]*vc; vt[cc] = stn[jj]*vp + ct[jj]*vc
                    obj_new = 2.0 * lam_i * float(vt @ (R0 @ vt))
                    if obj_new < obj_cur - 1e-12:
                        obj_cur = obj_new; v_cur = vt; moved += 1
                    else:
                        W1[i, j] = w0
                U1[i] = v_cur; R_mat = R0 + lam_i * np.outer(v_cur, v_cur)
            if moved == 0:
                break
        st_rd = eval_full_np(np.vstack([W1, W2_q]), w_cur, W_cur)
        print(f"    [1b-alt rd={rd}] e1={st_rd['e1_mha']:.4f}, e2={st_rd['e2_mha']:.4f}, E_gap={st_rd['e_gap']:.5f}, lam_eff={st_rd['lam_eff']:.5f}", flush=True)
        if st_rd["e1_mha"] <= 18.8 and st_rd["e_gap"] >= 3.920:
            break

    W_all = np.vstack([W1, W2_q])
    ranks_fin = [slot_rank(W_all, k) for k in range(15)]
    print(f"  Final exact slot_ranks: {ranks_fin}", flush=True)
    for k in V91_WIRED_10:
        assert ranks_fin[k] <= 25, f"post-1b wired slot {k} rank {ranks_fin[k]} > 25"

    # Joint (w, W) feasibility pull
    u_all = decode_theta_np(W_all.astype(np.float64) * SCALE_RAD)
    u_1b = torch.from_numpy(u_all[:N].copy()).to(DEV)
    u_2b = u_all[N:].reshape(Rt, Bt, N)
    P_t = torch.from_numpy((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]).to(DEV)
    w64 = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
    W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
    opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=350, max_eval=500, history_size=30, line_search_fn="strong_wolfe")
    best_st = [(w_cur.copy(), W_cur.copy())]; best_key = [1e30]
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
    w_f, W_f = best_st[0]
    st_f = eval_full_np(W_all, w_f, W_f)
    print(f"  [pull] e1={st_f['e1_mha']:.4f}, e2={st_f['e2_mha']:.4f}, lam_eff={st_f['lam_eff']:.5f}, E_gap={st_f['e_gap']:.5f}", flush=True)
    np.savez_compressed(OUT / "cand_bankdrop_b111_w10.npz", angle_words=W_all, w=w_f, W=W_f,
                        e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]))

    summary = dict(best_verified=None, ranks=ranks_fin, pull=st_f, elapsed_s=round(time.time()-t0, 2))
    if st_f["e1_mha"] <= 20.50 and st_f["e2_mha"] <= 20.50:
        stage = OUT / "stage_b111_w10"; stage.mkdir(parents=True, exist_ok=True)
        z_new = dict(z_base)
        z_new["angle_words"] = W_all.astype(z_base["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(decode_theta_np(W_all.astype(np.float64) * SCALE_RAD)[N:].reshape(Rt, Bt, N), dtype=np.float64)
        z_new["W"] = np.ascontiguousarray(w_f, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_f + w_f.sum(axis=1), dtype=np.float64)
        dr.write_npz(stage / "submission.npz", z_new)
        slot_tof = {}
        kmx_dir = OUT / "kmx_b111_w10"; kmx_dir.mkdir(parents=True, exist_ok=True)
        for sk in range(15):
            best_kmx, best_t = None, 10 ** 9
            for si in range(3):
                _ir, kmx_txt, st_h8 = H8.compile_slot(W_all, sk, batch_size=5, time_limit=60.0, seed=si * 19 + sk, verbose=False)
                if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                    best_t = int(st_h8["toffolis"]); best_kmx = kmx_txt; break
            slot_tof[str(sk)] = best_t
            kp = kmx_dir / f"angle_k_{sk}.kmx"; kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp)).to_file(str(stage / f"angle_k_{sk}.kmb"))
            print(f"    compiled k={sk:2d} (rk={ranks_fin[sk]:2d}): {best_t:4d} T", flush=True)
        print(f"    total loader T (1 pass): {sum(slot_tof.values())} T", flush=True)
        refit_b = OUT / "refitB_b111_w10"
        rep_b = dr.run(stage, refit_b, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                       arm="B", rounds=10, max_evals=1000, kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                       threads=4, gauge_procs=4, verify_after=False)
        print(f"  arm=B after: {json.dumps(rep_b.get('after'), default=str)}", flush=True)
        final_dir = refit_b / "dfthcsos"
        if rep_b.get("after_passes"):
            try:
                refit_a = OUT / "refitA_b111_w10"
                rep_a = dr.run(final_dir, refit_a, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                               arm="A", rounds=6, max_evals=600, kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                               threads=4, gauge_procs=4, verify_after=False)
                print(f"  arm=A after: {json.dumps(rep_a.get('after'), default=str)}", flush=True)
                if rep_a.get("after_passes"):
                    final_dir = refit_a / "dfthcsos"
            except Exception as exc:
                print(f"  arm=A err: {exc}", flush=True)
            vres = official_verify(final_dir)
            sc = vres.get("score"); delta = None if sc is None else float(sc) - V91_SCORE
            print(f"  *** OFFICIAL VERIFY [bankdrop_b111_w10]: status={vres.get('status')} score={sc} delta={delta} "
                  f"lam_eff={vres.get('lambda_eff')} T={vres.get('toffoli_count')} Q={vres.get('num_qubits')} ***", flush=True)
            summary["slot_tof"] = slot_tof
            summary["official"] = vres
            if vres.get("status") == "PASS" and sc is not None:
                summary["best_verified"] = dict(tag="bankdrop_b111_w10", slot_tof=slot_tof, **vres)
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(final_dir, bdir)
    else:
        print(f"  pull above 20.50 mHa; skipping refit.", flush=True)
    summary["elapsed_s"] = round(time.time() - t0, 2)
    (OUT / SUMMARY_NAME).write_text(json.dumps(summary, indent=2, default=str))
    print(f"ALL DONE in {summary['elapsed_s']}s!", flush=True)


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
    kdir = EXP / "kaggle_jiyujia_bankdrop_b111_w10"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_bankdrop_b111_w10.py"
    kpath.write_text(b64 + "\n" + KERNEL_BODY)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-bankdrop-b111-w10-20261201",
        "title": "qcc-chem-bankdrop-b111-w10-20261201",
        "code_file": "run_bankdrop_b111_w10.py",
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

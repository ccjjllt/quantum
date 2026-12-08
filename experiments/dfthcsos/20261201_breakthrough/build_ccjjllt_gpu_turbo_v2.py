#!/usr/bin/env python3
"""Build the ccjjllt PRIVATE GPU kernel qcc-chem-gpu-turbo-v2.

Reuses the proven gzip/base64 embeddings of dfthc_refit.py, gauge.py and
h8_standalone.py from kaggle_ccjjllt_gpu_turbo/run_gpu_turbo.py. The generated
script resumes v1 continuous checkpoints and replaces the simultaneous
cos(64*theta) b0 homotopy (the snap that hit ~925 mHa) with progressive
root-to-leaf quantization.
"""
import base64
import gzip
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
SRC = EXP / "kaggle_ccjjllt_gpu_turbo" / "run_gpu_turbo.py"

KERNEL_BODY = r'''# qcc-chem-gpu-turbo-v2
# Resume gpu-turbo-v1 continuous checkpoints, then progressive separable-b0
# quantization. The v1 simultaneous 64x-angle b0 penalty is gone: it snapped
# to about 925 mHa because every slot was forced at once.
import base64, glob, gzip, json, os, shutil, sys, time, traceback, zipfile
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
SUMMARY_NAME = "gpu_turbo_v2_summary.json"
E_GAP_MIN = 3.914898


def main():
    t0 = time.time()
    print("=== GPU FP32-TURBO v2 progressive-b0: device=" + str(DEV) +
          ((" (" + torch.cuda.get_device_name(0) + ")") if DEV.type == "cuda" else "") +
          " ===", flush=True)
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
            raise FileNotFoundError("official dfthcsos/verify.py not found under /kaggle/input")
        VERIF_DIR = Path(hits[0]).parent.parent
    sys.path.insert(0, str(VERIF_DIR))

    import kickmix
    import dfthc_refit as dr
    import h8_standalone as H8
    from dfthcsos.verify import load_inputs, verify as official_verify

    zip_cands = [
        Path("/kaggle/input/vqcc-33-40-sota-deferred-phase-repair/submission.zip"),
        Path("/kaggle/input/notebooks/b05204047elias/vqcc-33-40-sota-deferred-phase-repair/submission.zip"),
    ]
    zip_cands += [Path(p) for p in glob.glob("/kaggle/input/**/submission.zip", recursive=True)]
    SUB_ZIP = next((p for p in zip_cands if p.is_file()), None)
    if SUB_ZIP is None:
        raise FileNotFoundError("V91 submission.zip not found under /kaggle/input")
    print(f"  V91 zip: {SUB_ZIP}", flush=True)
    BASE_DIR = OUT / "v91_base"
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SUB_ZIP) as zf:
        for m in zf.namelist():
            if m.startswith("dfthcsos/") and not m.endswith("/"):
                (BASE_DIR / Path(m).name).write_bytes(zf.read(m))

    inp = load_inputs(BASE_DIR / "submission.npz")
    z_base = dict(np.load(BASE_DIR / "submission.npz", allow_pickle=False))
    W_v91 = z_base["angle_words"].astype(np.int64)
    edges_list = [(int(p), int(c)) for p, c in z_base["tree_edges"]]
    w64_v91 = inp.w.astype(np.float64)
    W64_v91 = inp.W.astype(np.float64)
    N = 76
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
    VALID_B56_B0 = {
        (b56, b0): np.where((INT_B56 == b56) & (INT_B0 == b0))[0]
        for b56 in (0, 1) for b0 in (0, 1)
    }

    def smooth_abs(x, eps=1e-8):
        return torch.sqrt(x * x + eps)

    def b56_barrier(th, centers):
        """Smooth penalty for leaving the b56 half-plane. Zero (to numerical noise) inside it."""
        d = th - centers
        two_pi = th.new_tensor(2.0 * np.pi)
        d = d - two_pi * torch.round(d / two_pi)
        half = th.new_tensor(32.0 * float(SCALE_RAD))
        excess = smooth_abs(d, 1e-8) - half
        pen = torch.nn.functional.softplus(excess * 64.0) / 64.0
        return torch.sum(pen * pen)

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

    def encode_with_g56_cont(U_np, addr_offset=0):
        v = U_np.copy(); n = len(U_np)
        lows = (np.arange(n) + addr_offset) & 15
        th = np.zeros((n, N - 1), dtype=np.float64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]; s = j % 5
            vp = v[:, p].copy(); vc = v[:, c].copy()
            ang = np.where(np.abs(vp) > 1e-15, np.arctan(vc / np.where(np.abs(vp) > 1e-15, vp, 1.0)), np.sign(vc) * (np.pi / 2.0))
            want = g_b56[lows, s]
            ang = np.where(want == 1, ang + np.pi, ang) % (2.0 * np.pi)
            th[:, j] = ang
            cs = np.cos(ang); sn = np.sin(ang)
            v[:, p] = cs * vp + sn * vc; v[:, c] = -sn * vp + cs * vc
        return th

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

    def snap_b56(ang, want_b56):
        words = np.full(len(ang), -1, dtype=np.int64)
        for b56 in (0, 1):
            idx = np.flatnonzero(want_b56 == b56)
            if idx.size == 0:
                continue
            ci = VALID_B56[b56]
            err = 1.0 - np.cos(ang[idx, None] - INT_TH[ci][None, :])
            words[idx] = ci[np.argmin(err, axis=1)]
        if np.any(words < 0):
            raise RuntimeError("b56 snap missed a row")
        return words

    def snap_b56_b0(ang, want_b56, b0_target):
        words = np.full(len(ang), -1, dtype=np.int64)
        for b56 in (0, 1):
            for b0 in (0, 1):
                idx = np.flatnonzero((want_b56 == b56) & (b0_target == b0))
                if idx.size == 0:
                    continue
                ci = VALID_B56_B0[(b56, b0)]
                err = 1.0 - np.cos(ang[idx, None] - INT_TH[ci][None, :])
                words[idx] = ci[np.argmin(err, axis=1)]
        if np.any(words < 0):
            raise RuntimeError("b56/b0 snap missed a row")
        return words

    def b56_centers(n_rows, j0, j1, addr_offset):
        lows = (np.arange(n_rows) + addr_offset) & 15
        js = np.arange(j0, j1)
        want = g_b56[lows[:, None], (js % 5)[None, :]]
        return np.where(want == 1, np.pi, 0.0).astype(np.float64)

    def column_steps(wired_slots):
        """step=2 preserves b0. Also freeze the predecessor of a wired slot, otherwise a +/-1
        there breaks b0_k = b0_(k-1) XOR f[bank] XOR g[low]."""
        wired = set(int(k) for k in wired_slots)
        protect = set(wired)
        for k in list(wired):
            if k - 1 >= 0:
                protect.add(k - 1)
        step = np.ones(N - 1, dtype=np.int64)
        for k in protect:
            step[5 * k:5 * k + 5] = 2
        return step

    def fit_separable_xor(banks, lows, tgt, wt, n_banks, n_restarts=10, seed=0):
        """10-restart alternating weighted-majority CD for f[bank] XOR g[low] ~= tgt."""
        banks = np.asarray(banks, dtype=np.int64)
        lows = np.asarray(lows, dtype=np.int64)
        tgt = np.asarray(tgt, dtype=np.int64) & 1
        wt = np.asarray(wt, dtype=np.float64)
        by_bank = [np.flatnonzero(banks == b) for b in range(n_banks)]
        by_low = [np.flatnonzero(lows == ell) for ell in range(16)]
        rng = np.random.default_rng(seed)

        def majority(desired, weights, current):
            if desired.size == 0:
                return int(current)
            s1 = float(np.sum(weights[desired == 1]))
            s0 = float(np.sum(weights) - s1)
            if s1 > s0 + 1e-15:
                return 1
            if s0 > s1 + 1e-15:
                return 0
            return int(current)

        def loss_of(f, g):
            pred = f[banks] ^ g[lows]
            return float(np.sum(wt * (pred != tgt)))

        g_maj = np.zeros(16, dtype=np.int64)
        for ell in range(16):
            g_maj[ell] = majority(tgt[by_low[ell]], wt[by_low[ell]], 0)
        f_maj = np.zeros(n_banks, dtype=np.int64)
        for b in range(n_banks):
            f_maj[b] = majority(tgt[by_bank[b]], wt[by_bank[b]], 0)
        inits = [
            (np.zeros(n_banks, dtype=np.int64), np.zeros(16, dtype=np.int64)),
            (np.zeros(n_banks, dtype=np.int64), g_maj),
            (f_maj, np.zeros(16, dtype=np.int64)),
        ]
        while len(inits) < n_restarts:
            inits.append((rng.integers(0, 2, n_banks, dtype=np.int64), rng.integers(0, 2, 16, dtype=np.int64)))

        best = None
        best_key = (1e300, 10 ** 9)
        for f0, g0 in inits[:n_restarts]:
            f = f0.copy(); g = g0.copy()
            for _ in range(40):
                changed = False
                for b in range(n_banks):
                    idx = by_bank[b]
                    if idx.size == 0:
                        continue
                    nb = majority(tgt[idx] ^ g[lows[idx]], wt[idx], f[b])
                    if nb != int(f[b]):
                        f[b] = nb
                        changed = True
                for ell in range(16):
                    idx = by_low[ell]
                    if idx.size == 0:
                        continue
                    nl = majority(tgt[idx] ^ f[banks[idx]], wt[idx], g[ell])
                    if nl != int(g[ell]):
                        g[ell] = nl
                        changed = True
                if not changed:
                    break
            for b in range(n_banks):
                if by_bank[b].size == 0:
                    f[b] = 0
            lv = loss_of(f, g)
            key = (lv, int(f.sum() + g.sum()))
            if key < best_key:
                best_key = key
                best = (f.copy(), g.copy(), lv)
        return best

    u_v91_all = decode_theta_np(W_v91.astype(np.float64) * SCALE_RAD)
    u_2b_v91 = u_v91_all[N:].reshape(9, 127, N)
    P_v91 = (u_2b_v91[:, :, pair_rows] * u_2b_v91[:, :, pair_cols]) * pair_scale_64[None, None, :]
    X_v91 = np.einsum("rbm,rbc->rcm", P_v91, w64_v91)

    def init_v91_pruned(Bt):
        """Prune V91 (9, 127, 46) -> (9, Bt, 46) keeping top-Bt norm vectors per rho + exact lstsq projection."""
        U_p = np.zeros((9, Bt, N), dtype=np.float64)
        w_p = np.zeros((9, Bt, 46), dtype=np.float64)
        for r in range(9):
            imp = np.sum(w64_v91[r] ** 2, axis=1)
            idx = np.sort(np.argsort(-imp)[:Bt])
            U_p[r] = u_2b_v91[r, idx]
            Pr = P_v91[r, idx]
            G = Pr @ Pr.T + 1e-6 * np.eye(Bt)
            w_p[r] = np.linalg.solve(G, Pr @ X_v91[r].T)
        return U_p, w_p, W64_v91.copy()

    chol_cache = {"L": None}

    def pivoted_chol(A_mat, K_max):
        n = A_mat.shape[0]
        diag = np.diag(A_mat).copy()
        L = np.zeros((K_max, n), dtype=np.float64)
        for k in range(K_max):
            p = int(np.argmax(diag))
            if diag[p] <= 1e-14:
                break
            v = A_mat[p].copy()
            if k > 0:
                v -= L[:k, p] @ L[:k]
            L[k] = v / np.sqrt(diag[p])
            diag -= L[k] ** 2
            diag[p] = 0.0
        return L

    def init_chol_clustered(Rt, Bt, Ct, seed=42):
        if chol_cache["L"] is None:
            print("  building pivoted Cholesky factor of T (fallback init only)...", flush=True)
            chol_cache["L"] = pivoted_chol(T_64, 486)
        L_CHOL = chol_cache["L"]
        rng = np.random.default_rng(seed)
        K = Rt * Ct
        X_tgt = L_CHOL[:K].copy()
        sig = np.zeros((K, N), dtype=np.float64)
        eig_pool = []
        for k in range(K):
            M = np.zeros((N, N), dtype=np.float64)
            M[pair_rows, pair_cols] = X_tgt[k] * inv_ps_64
            M[pair_cols, pair_rows] = M[pair_rows, pair_cols]
            s_v = np.sum(M * M, axis=1)
            sig[k] = s_v / (np.linalg.norm(s_v) + 1e-12)
            ev, ec = np.linalg.eigh(M)
            eig_pool.append((ev, ec))
        cent = sig[rng.choice(K, size=Rt, replace=False)].copy()
        for _ in range(30):
            sim = sig @ cent.T
            ss = np.sort(sim, axis=1)
            order = np.argsort(-(ss[:, -1] - ss[:, -2]))
            assign = np.full(K, -1, dtype=np.int64)
            cnts = np.zeros(Rt, dtype=np.int64)
            for ki in order:
                for r in np.argsort(-sim[ki]):
                    if cnts[r] < Ct:
                        assign[ki] = r
                        cnts[r] += 1
                        break
            for r in range(Rt):
                c = sig[assign == r].mean(axis=0)
                cent[r] = c / (np.linalg.norm(c) + 1e-12)
        u_init = np.zeros((Rt, Bt, N), dtype=np.float64)
        w_init = np.zeros((Rt, Bt, Ct), dtype=np.float64)
        for r in range(Rt):
            ks = np.where(assign == r)[0]
            cands_v, cands_wt = [], []
            for ki in ks:
                ev, ec = eig_pool[ki]
                for j in range(N):
                    if abs(ev[j]) > 1e-4:
                        cands_v.append(ec[:, j])
                        cands_wt.append(abs(ev[j]))
            cands_v = np.array(cands_v); cands_wt = np.array(cands_wt)
            ord_c = np.argsort(-cands_wt)
            chosen = []
            for thresh in (0.90, 0.96, 0.995):
                for ci in ord_c:
                    if len(chosen) >= Bt:
                        break
                    v = cands_v[ci]
                    if not chosen or np.max(np.abs(np.array(chosen) @ v)) < thresh:
                        chosen.append(v)
                if len(chosen) >= Bt:
                    break
            while len(chosen) < Bt:
                v = rng.standard_normal(N)
                v /= np.linalg.norm(v)
                chosen.append(v)
            U_r = np.array(chosen[:Bt], dtype=np.float64)
            U_r /= np.linalg.norm(U_r, axis=1, keepdims=True)
            u_init[r] = U_r
            P_r = (U_r[:, pair_rows] * U_r[:, pair_cols]) * pair_scale_64[None, :]
            G = P_r @ P_r.T + 1e-4 * np.eye(Bt)
            w_init[r] = np.linalg.solve(G, P_r @ X_tgt[ks].T)
        W_init = -0.5 * np.sum(w_init, axis=1)
        return u_init, w_init, W_init

    def adam_warmup(u_init, w_init, W_init, n_steps, tag):
        """Only used when the v1 checkpoint is missing. v1 always Adam-warmed these inits before L-BFGS."""
        Rt, Bt, Ct = w_init.shape
        U_p = torch.nn.Parameter(torch.from_numpy(u_init.astype(np.float32).copy()).to(DEV))
        w_p = torch.nn.Parameter(torch.from_numpy(w_init.astype(np.float32).copy()).to(DEV))
        W_p = torch.nn.Parameter(torch.from_numpy(W_init.astype(np.float32).copy()).to(DEV))
        opt_a = torch.optim.Adam([{"params": [U_p], "lr": 6e-3}, {"params": [w_p, W_p], "lr": 3e-3}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(n_steps, 1), eta_min=2e-4)
        t_s = time.time()
        for st in range(1, n_steps + 1):
            opt_a.zero_grad()
            u_n = U_p / torch.linalg.norm(U_p, dim=-1, keepdim=True).clamp(min=1e-12)
            P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_t32[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P, w_p)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            loss = torch.sum((Xf.T @ Xf - T_t32) ** 2)
            loss.backward()
            opt_a.step(); sched.step()
            if st % 500 == 0 or st == n_steps:
                print(f"    [{tag} fallback-Adam {st}/{n_steps}] ({time.time() - t_s:.1f}s) "
                      f"e2={1e3 * float(torch.sqrt(loss).item()):.3f} mHa", flush=True)
        with torch.no_grad():
            u_out = (U_p / torch.linalg.norm(U_p, dim=-1, keepdim=True)).detach().cpu().numpy().astype(np.float64)
        w_out = w_p.detach().cpu().numpy().astype(np.float64)
        W_out = W_p.detach().cpu().numpy().astype(np.float64)
        del opt_a, U_p, w_p, W_p
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        return u_out, w_out, W_out

    def run_lbfgs_phase(u0, w0, W0, alpha_lam, max_evals, use_fp64, label):
        """One L-BFGS block. max_iter=max_evals and max_eval=int(max_evals*1.05), history_size=40, strong_wolfe."""
        Rt, Bt, Ct = w0.shape
        t_p = time.time()
        dt = torch.float64 if use_fp64 else torch.float32
        T_ref = T_t64 if use_fp64 else T_t32
        ps_ref = ps_t64 if use_fp64 else ps_t32
        Up = torch.nn.Parameter(torch.from_numpy(u0.copy()).to(device=DEV, dtype=dt))
        wp = torch.nn.Parameter(torch.from_numpy(w0.copy()).to(device=DEV, dtype=dt))
        Wp = torch.nn.Parameter(torch.from_numpy(W0.copy()).to(device=DEV, dtype=dt))
        opt = torch.optim.LBFGS(
            [Up, wp, Wp], lr=1.0,
            max_iter=max_evals,
            max_eval=int(max_evals * 1.05),
            tolerance_grad=1e-10, tolerance_change=1e-12,
            history_size=40, line_search_fn="strong_wolfe",
        )
        bl = [1e30]
        bst = [(u0.copy(), w0.copy(), W0.copy())]
        cnt = [0]

        def clos():
            opt.zero_grad()
            u_n = Up / torch.linalg.norm(Up, dim=-1, keepdim=True).clamp(min=1e-12)
            P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_ref[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P, wp)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            S_res = Xf.T @ Xf - T_ref
            e2_sq = torch.sum(S_res * S_res)
            if alpha_lam > 0.0:
                wB = Wp + torch.sum(wp, dim=1)
                lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(wp, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
                loss = e2_sq + alpha_lam * lh2_sm
            else:
                loss = e2_sq
            loss.backward()
            cnt[0] += 1
            lv = float(loss.item())
            if np.isfinite(lv) and lv < bl[0]:
                bl[0] = lv
                with torch.no_grad():
                    unp = (Up / torch.linalg.norm(Up, dim=-1, keepdim=True)).detach().cpu().numpy().astype(np.float64).copy()
                bst[0] = (
                    unp,
                    wp.detach().cpu().numpy().astype(np.float64).copy(),
                    Wp.detach().cpu().numpy().astype(np.float64).copy(),
                )
            if cnt[0] % (800 if not use_fp64 else 300) == 0:
                with torch.no_grad():
                    wB_t = Wp + torch.sum(wp, dim=1)
                    lh2_t = float((0.25 * torch.sum((torch.sum(torch.abs(wp), dim=1) + torch.abs(wB_t)) ** 2)).item())
                print(f"    [{label} ev={cnt[0]:5d}/{max_evals}] ({time.time() - t_p:6.1f}s) "
                      f"e2={1e3 * float(torch.sqrt(e2_sq).item()):.3f} mHa, lam_h2={lh2_t:.1f}", flush=True)
            return loss

        try:
            opt.step(clos)
        except Exception as exc:
            print(f"    [{label}] LBFGS stopped early after {cnt[0]} evals: {exc}", flush=True)
        uo, wo, Wo = bst[0]
        e2o, lh2o = eval_2b_np(uo, wo, Wo)
        print(f"    [{label} END] ({time.time() - t_p:.1f}s, {cnt[0]} ev, alpha={alpha_lam:.3e}): "
              f"e2={e2o:.4f} mHa, lam_h2={lh2o:.2f}", flush=True)
        del opt, Up, wp, Wp
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        return uo, wo, Wo, e2o, lh2o, cnt[0]

    def grad_e2sq_slot(th_np, w_np, k):
        Rt, Bt, Ct = w_np.shape
        th = torch.nn.Parameter(torch.from_numpy(np.ascontiguousarray(th_np, dtype=np.float32)).to(DEV))
        w_t = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32)).to(DEV)
        u = decode_theta_torch(th).reshape(Rt, Bt, N)
        P = (u[:, :, pr_t] * u[:, :, pc_t]) * ps_t32[None, None, :]
        X_rc = torch.einsum("rbm,rbc->rcm", P, w_t)
        Xf = X_rc.reshape(Rt * Ct, M_pair)
        e2_sq = torch.sum((Xf.T @ Xf - T_t32) ** 2)
        e2_sq.backward()
        g = th.grad[:, 5 * k:5 * k + 5].detach().cpu().numpy().astype(np.float64).copy()
        return g

    def heal_2b_suffix(th_cur, w_cur, W_cur, k_locked):
        j0 = 5 * (k_locked + 1)
        Rt, Bt, Ct = w_cur.shape
        N2 = th_cur.shape[0]
        th_lock = torch.from_numpy(np.ascontiguousarray(th_cur[:, :j0], dtype=np.float32)).to(DEV)
        th_free = torch.nn.Parameter(torch.from_numpy(np.ascontiguousarray(th_cur[:, j0:], dtype=np.float32)).to(DEV))
        w_p = torch.nn.Parameter(torch.from_numpy(w_cur.astype(np.float32).copy()).to(DEV))
        W_p = torch.nn.Parameter(torch.from_numpy(W_cur.astype(np.float32).copy()).to(DEV))
        centers = torch.from_numpy(b56_centers(N2, j0, N - 1, N).astype(np.float32)).to(DEV)
        n_eval = 350
        opt = torch.optim.LBFGS(
            [th_free, w_p, W_p], lr=1.0,
            max_iter=n_eval, max_eval=int(n_eval * 1.05),
            tolerance_grad=1e-10, tolerance_change=1e-12,
            history_size=40, line_search_fn="strong_wolfe",
        )
        best = [1e30, th_cur[:, j0:].copy(), w_cur.copy(), W_cur.copy()]

        def clos():
            opt.zero_grad()
            th_full = torch.cat([th_lock, th_free], dim=1)
            u = decode_theta_torch(th_full).reshape(Rt, Bt, N)
            P = (u[:, :, pr_t] * u[:, :, pc_t]) * ps_t32[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P, w_p)
            e2_sq = torch.sum((X_rc.reshape(Rt * Ct, M_pair).T @ X_rc.reshape(Rt * Ct, M_pair) - T_t32) ** 2)
            wB = W_p + torch.sum(w_p, dim=1)
            lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w_p, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
            loss = e2_sq + 5e-8 * lh2_sm + 1e-3 * b56_barrier(th_free, centers)
            loss.backward()
            lv = float(loss.detach().item())
            if np.isfinite(lv) and lv < best[0]:
                best[0] = lv
                best[1] = th_free.detach().cpu().numpy().astype(np.float64).copy()
                best[2] = w_p.detach().cpu().numpy().astype(np.float64).copy()
                best[3] = W_p.detach().cpu().numpy().astype(np.float64).copy()
            return loss

        try:
            opt.step(clos)
        except Exception as exc:
            print(f"    [heal k={k_locked}] LBFGS stopped early: {exc}", flush=True)
        th_out = th_cur.copy()
        th_out[:, j0:] = np.mod(best[1], 2.0 * np.pi)
        del opt, th_free, w_p, W_p, th_lock
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        return th_out, best[2], best[3]

    def polish_2b_quantized_gpu(W2_init, w_init, W_init, wired_slots, rounds=4):
        Rt, Bt, Ct = w_init.shape
        N2 = Rt * Bt
        W2 = W2_init.copy()
        w_cur, W_cur = w_init.copy(), W_init.copy()
        lows2 = (np.arange(N2) + N) & 15
        step_col = column_steps(wired_slots)
        for rd in range(rounds):
            u_2b = decode_theta_np(W2.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
            P_t = torch.from_numpy(
                (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
            ).to(DEV)
            w64 = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
            W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
            opt = torch.optim.LBFGS(
                [w64, W64], lr=1.0, max_iter=250, max_eval=350,
                history_size=30, line_search_fn="strong_wolfe",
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
                loss = e2_sq + 2e-8 * lh2_sm
                loss.backward()
                lv = float(loss.item())
                if np.isfinite(lv) and lv < best_l[0]:
                    best_l[0] = lv
                    best_s[0] = (w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy())
                return loss

            try:
                opt.step(clos)
            except Exception as exc:
                print(f"    [polish rd={rd}] weight LBFGS stopped early: {exc}", flush=True)
            w_cur, W_cur = best_s[0]
            del opt, w64, W64
            e2_a, lh2_a = eval_2b_np(u_2b, w_cur, W_cur)
            print(f"    [polish step-mask rd={rd}] after (w,W) refit: e2={e2_a:.4f} mHa, lam_h2={lh2_a:.2f}", flush=True)

            th_t = torch.nn.Parameter(torch.from_numpy(W2.astype(np.float64) * SCALE_RAD).to(DEV))
            u_t = decode_theta_torch(th_t).reshape(Rt, Bt, N)
            P_u = (u_t[:, :, pr_t] * u_t[:, :, pc_t]) * ps_t64[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P_u, torch.from_numpy(w_cur).to(DEV))
            torch.sum((X_rc.reshape(Rt * Ct, M_pair).T @ X_rc.reshape(Rt * Ct, M_pair) - T_t64) ** 2).backward()
            g_th = th_t.grad.detach().cpu().numpy()
            flat_idx = np.argsort(-np.abs(g_th).ravel())
            best_e2_b = e2_a
            best_W2 = W2.copy()
            for topK in (200, 500, 1200, 3000, 6000):
                W_try = W2.copy()
                for fi in flat_idx[:topK]:
                    r_i, j_i = divmod(int(fi), N - 1)
                    w0 = int(W_try[r_i, j_i])
                    step = int(step_col[j_i])
                    wn = (w0 + (-step if g_th[r_i, j_i] > 0 else step)) % 128
                    if (((wn >> 5) ^ (wn >> 6)) & 1) != int(g_b56[lows2[r_i], j_i % 5]):
                        continue
                    if step == 2 and (wn & 1) != (w0 & 1):
                        continue
                    W_try[r_i, j_i] = wn
                u_try = decode_theta_np(W_try.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
                e2_try, _ = eval_2b_np(u_try, w_cur, W_cur)
                if e2_try < best_e2_b:
                    best_e2_b = e2_try
                    best_W2 = W_try.copy()
            W2 = best_W2
            print(f"    [polish step-mask rd={rd}] after per-slot +/-step: e2={best_e2_b:.4f} mHa", flush=True)
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
        return W2, w_cur, W_cur

    def assert_b0_model(W2, wired_slots, fg_dict, banks2, lows2, where):
        for k in sorted(int(x) for x in wired_slots):
            if k < 1:
                continue
            for s in range(5):
                f_k, g_lo = fg_dict[(k, s)]
                prev = W2[:, 5 * (k - 1) + s] & 1
                got = W2[:, 5 * k + s] & 1
                pred = prev ^ f_k[banks2] ^ g_lo[lows2]
                nbad = int(np.sum(got != pred))
                if nbad:
                    raise AssertionError(f"b0 model broken {where} k={k} s={s}: {nbad}/{len(got)} rows")

    def progressive_quantize_2b_gpu(u_c, w_c, W_c, wired_slots, tag):
        """Root-to-leaf 7-bit snap. Wired slots (k>=1) get a separable bank XOR low LSB, then the free suffix is healed."""
        wired_slots = set(int(k) for k in wired_slots)
        Rt, Bt, Ct = w_c.shape
        N2 = Rt * Bt
        u_flat = np.ascontiguousarray(u_c).reshape(N2, N)
        th_cur = encode_with_g56_cont(u_flat, addr_offset=N)
        e2_cont, _ = eval_2b_np(u_c, w_c, W_c)
        e2_enc, _ = eval_2b_np(decode_theta_np(th_cur).reshape(Rt, Bt, N), w_c, W_c)
        print(f"  [{tag}] encode check: cont e2={e2_cont:.6f} encoded e2={e2_enc:.6f} "
              f"d={abs(e2_enc - e2_cont):.3e} mHa", flush=True)
        if abs(e2_enc - e2_cont) > 1e-3:
            raise RuntimeError(f"[{tag}] encode_with_g56_cont moved e2 by {abs(e2_enc - e2_cont):.4e} mHa")
        W2_q = np.zeros((N2, N - 1), dtype=np.int64)
        fg_dict = {}
        H = (N + N2 + 15) // 16
        banks2 = (np.arange(N2) + N) >> 4
        lows2 = (np.arange(N2) + N) & 15
        if int(banks2.max()) >= H:
            raise RuntimeError(f"bank id {int(banks2.max())} >= H={H}")
        w_cur, W_cur = w_c.copy(), W_c.copy()
        slot_log = []
        for k in range(15):
            g_k = grad_e2sq_slot(th_cur, w_cur, k)
            ang_k = th_cur[:, 5 * k:5 * k + 5]
            w_near = np.zeros((N2, 5), dtype=np.int64)
            for s in range(5):
                w_near[:, s] = snap_b56(ang_k[:, s], g_b56[lows2, s])
            if k in wired_slots and k >= 1:
                for s in range(5):
                    prev_b0 = W2_q[:, 5 * (k - 1) + s] & 1
                    tgt_delta = prev_b0 ^ (w_near[:, s] & 1)
                    wt = g_k[:, s] ** 2 + 1e-12
                    f_k, g_lo, loss_s = fit_separable_xor(
                        banks2, lows2, tgt_delta, wt, H, n_restarts=10, seed=1000 * k + s,
                    )
                    b0_target = prev_b0 ^ f_k[banks2] ^ g_lo[lows2]
                    W2_q[:, 5 * k + s] = snap_b56_b0(ang_k[:, s], g_b56[lows2, s], b0_target)
                    fg_dict[(k, s)] = (f_k.copy(), g_lo.copy())
                    frac = loss_s / float(np.sum(wt))
                    print(f"    [{tag} k={k:2d} s={s}] separable weighted-mismatch={frac:.4e} "
                          f"||g||={float(np.linalg.norm(g_k[:, s])):.3e}", flush=True)
            else:
                W2_q[:, 5 * k:5 * k + 5] = w_near
            got_b56 = ((W2_q[:, 5 * k:5 * k + 5] >> 5) ^ (W2_q[:, 5 * k:5 * k + 5] >> 6)) & 1
            if not np.array_equal(got_b56, g_b56[lows2]):
                raise RuntimeError(f"[{tag}] slot {k} left the b56 gauge")
            th_cur[:, :5 * (k + 1)] = W2_q[:, :5 * (k + 1)].astype(np.float64) * SCALE_RAD
            e2_pre, lh2_pre = eval_2b_np(decode_theta_np(th_cur).reshape(Rt, Bt, N), w_cur, W_cur)
            if k < 14:
                th_pre, w_pre, W_pre = th_cur.copy(), w_cur.copy(), W_cur.copy()
                th_cur, w_cur, W_cur = heal_2b_suffix(th_cur, w_cur, W_cur, k)
                th_cur[:, :5 * (k + 1)] = W2_q[:, :5 * (k + 1)].astype(np.float64) * SCALE_RAD
                e2_post, lh2_post = eval_2b_np(decode_theta_np(th_cur).reshape(Rt, Bt, N), w_cur, W_cur)
                if (not np.isfinite(e2_post)) or e2_post > e2_pre + 2.0:
                    print(f"    [{tag} k={k:2d}] heal e2 {e2_pre:.3f}->{e2_post}; reverting to pre-heal state", flush=True)
                    th_cur, w_cur, W_cur = th_pre, w_pre, W_pre
                    e2_post, lh2_post = e2_pre, lh2_pre
            else:
                e2_post, lh2_post = e2_pre, lh2_pre
            print(f"    [{tag} k={k:2d} wired={k in wired_slots and k >= 1}] "
                  f"pre-heal e2={e2_pre:.4f} post-heal e2={e2_post:.4f} mHa lam_h2={lh2_post:.2f}", flush=True)
            slot_log.append(dict(k=k, wired=bool(k in wired_slots and k >= 1),
                                 pre_e2=e2_pre, post_e2=e2_post, lam_h2=lh2_post))
        if wired_slots:
            assert_b0_model(W2_q, wired_slots, fg_dict, banks2, lows2, "pre-polish")
        W2_p, w_p, W_p = polish_2b_quantized_gpu(W2_q, w_cur, W_cur, wired_slots, rounds=4)
        if wired_slots:
            assert_b0_model(W2_p, wired_slots, fg_dict, banks2, lows2, "post-polish")
        e2_fin, lh2_fin = eval_2b_np(decode_theta_np(W2_p.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N), w_p, W_p)
        print(f"  [{tag}] progressive 2-body done: e2={e2_fin:.4f} mHa, lam_h2={lh2_fin:.2f}", flush=True)
        return W2_p, w_p, W_p, fg_dict, slot_log

    def h1_from_weights(W2_q, w_q, W_q):
        Rt, Bt, Ct = w_q.shape
        u_2b = decode_theta_np(W2_q.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w_q)
        wx_pair = np.einsum("rc,rcm->m", W_q, X_rc) / pair_scale_64
        wx_mat = np.zeros((N, N), dtype=np.float64)
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base_64 - wx_mat) + (h1_base_64 - wx_mat).T)
        evals, evecs = np.linalg.eigh(h1_p)
        return h1_p, evals, evecs

    def heal_1b_suffix(th1, evals, h1_p, k_locked):
        j0 = 5 * (k_locked + 1)
        th_lock = torch.from_numpy(np.ascontiguousarray(th1[:, :j0], dtype=np.float64)).to(DEV)
        th_free = torch.nn.Parameter(torch.from_numpy(np.ascontiguousarray(th1[:, j0:], dtype=np.float64)).to(DEV))
        evals_t = torch.from_numpy(np.ascontiguousarray(evals, dtype=np.float64)).to(DEV)
        h1_t = torch.from_numpy(np.ascontiguousarray(h1_p, dtype=np.float64)).to(DEV)
        centers = torch.from_numpy(b56_centers(N, j0, N - 1, 0).astype(np.float64)).to(DEV)
        n_eval = 120
        opt = torch.optim.LBFGS(
            [th_free], lr=1.0,
            max_iter=n_eval, max_eval=int(n_eval * 1.05),
            tolerance_grad=1e-12, tolerance_change=1e-14,
            history_size=40, line_search_fn="strong_wolfe",
        )
        best = [1e30, th1[:, j0:].copy()]

        def clos():
            opt.zero_grad()
            U = decode_theta_torch(torch.cat([th_lock, th_free], dim=1))
            res = (U.T * evals_t[None, :]) @ U - h1_t
            loss = torch.sum(res * res) + 1e-3 * b56_barrier(th_free, centers)
            loss.backward()
            lv = float(loss.detach().item())
            if np.isfinite(lv) and lv < best[0]:
                best[0] = lv
                best[1] = th_free.detach().cpu().numpy().astype(np.float64).copy()
            return loss

        try:
            opt.step(clos)
        except Exception as exc:
            print(f"    [1b heal k={k_locked}] LBFGS stopped early: {exc}", flush=True)
        out = th1.copy()
        out[:, j0:] = np.mod(best[1], 2.0 * np.pi)
        del opt, th_free, th_lock
        return out

    def cd_1body(W1, evals, h1_p, evecs, wired_slots, sweeps=50):
        step_col = column_steps(wired_slots)
        U1 = decode_theta_np(W1.astype(np.float64) * SCALE_RAD)
        R_mat = (U1.T * evals[None, :]) @ U1 - h1_p
        for sw in range(sweeps):
            moved = 0
            for i in np.argsort(-np.abs(evals)):
                lam_i = float(evals[i])
                if abs(lam_i) < 1e-6:
                    continue
                ui = U1[i]
                R0 = R_mat - lam_i * np.outer(ui, ui)
                th_i = W1[i].astype(np.float64) * SCALE_RAD
                cs_i, sn_i = np.cos(th_i), np.sin(th_i)
                vh = np.zeros((N, N), dtype=np.float64)
                vh[0, 0] = 1.0
                for j, (p, c) in enumerate(edges_list):
                    vh[j + 1] = vh[j]
                    vp, vc = vh[j, p], vh[j, c]
                    vh[j + 1, p] = cs_i[j] * vp - sn_i[j] * vc
                    vh[j + 1, c] = sn_i[j] * vp + cs_i[j] * vc
                v_cur = vh[N - 1]
                obj_cur = 2.0 * lam_i * float(v_cur @ (R0 @ v_cur))
                gv = 4.0 * lam_i * (R0 @ v_cur)
                g_th = np.zeros(N - 1, dtype=np.float64)
                for j in range(N - 2, -1, -1):
                    p, c = edges_list[j]
                    gp, gc = gv[p], gv[c]
                    g_th[j] = -gp * vh[j + 1, c] + gc * vh[j + 1, p]
                    gv[p] = cs_i[j] * gp + sn_i[j] * gc
                    gv[c] = -sn_i[j] * gp + cs_i[j] * gc
                for j in np.argsort(-np.abs(g_th))[:20]:
                    w0 = int(W1[i, j])
                    wb56 = int(g_b56[i & 15, j % 5])
                    step = int(step_col[j])
                    wn = (w0 + (-step if g_th[j] > 0 else step)) % 128
                    if (((wn >> 5) ^ (wn >> 6)) & 1) != wb56:
                        continue
                    if step == 2 and (wn & 1) != (w0 & 1):
                        continue
                    W1[i, j] = wn
                    th_t = W1[i].astype(np.float64) * SCALE_RAD
                    ct, stn = np.cos(th_t), np.sin(th_t)
                    vt = np.zeros(N, dtype=np.float64)
                    vt[0] = 1.0
                    for jj, (pp, cc) in enumerate(edges_list):
                        vp, vc = vt[pp], vt[cc]
                        vt[pp] = ct[jj] * vp - stn[jj] * vc
                        vt[cc] = stn[jj] * vp + ct[jj] * vc
                    obj_new = 2.0 * lam_i * float(vt @ (R0 @ vt))
                    if obj_new < obj_cur - 1e-12:
                        obj_cur = obj_new
                        v_cur = vt
                        moved += 1
                    else:
                        W1[i, j] = w0
                U1[i] = v_cur
                R_mat = R0 + lam_i * np.outer(v_cur, v_cur)
            print(f"    1-body CD sweep {sw}: moved={moved}", flush=True)
            if moved == 0:
                break
        ri, ci = linear_sum_assignment(-np.abs(U1 @ evecs))
        mc = np.empty(N, dtype=np.float64)
        mc[ri] = evals[ci]
        e1 = float(np.linalg.norm((U1.T * mc[None, :]) @ U1 - h1_p)) * 1e3
        print(f"    1-body CD done: e1={e1:.3f} mHa", flush=True)
        return W1

    def solve_1body_progressive(W2_q, w_q, W_q, wired_slots, fg_dict):
        wired_slots = set(int(k) for k in wired_slots)
        h1_p, evals, evecs = h1_from_weights(W2_q, w_q, W_q)
        th1 = encode_with_g56_cont(evecs.T, addr_offset=0)
        W1_q = np.zeros((N, N - 1), dtype=np.int64)
        banks1 = np.arange(N) >> 4
        lows1 = np.arange(N) & 15
        wt = np.abs(evals) ** 2
        f1_dict = {}
        for k in range(15):
            if k in wired_slots and k >= 1:
                for s in range(5):
                    f_2b, g_lo = fg_dict[(k, s)]
                    if f_2b.shape[0] <= 4:
                        raise RuntimeError("f_k has no bank-4 entry to reuse")
                    ang = th1[:, 5 * k + s]
                    want = g_b56[lows1, s]
                    w_near = snap_b56(ang, want)
                    prev_b0 = W1_q[:, 5 * (k - 1) + s] & 1
                    tgt_delta = prev_b0 ^ (w_near & 1)
                    f_1b = f_2b.copy()
                    for b in range(4):
                        idx = np.flatnonzero(banks1 == b)
                        desired = tgt_delta[idx] ^ g_lo[lows1[idx]]
                        s1 = float(np.sum(wt[idx][desired == 1]))
                        s0 = float(np.sum(wt[idx]) - s1)
                        f_1b[b] = 1 if s1 > s0 else 0
                    b0_target = prev_b0 ^ f_1b[banks1] ^ g_lo[lows1]
                    W1_q[:, 5 * k + s] = snap_b56_b0(ang, want, b0_target)
                    f1_dict[(k, s)] = f_1b.copy()
            else:
                for s in range(5):
                    W1_q[:, 5 * k + s] = snap_b56(th1[:, 5 * k + s], g_b56[lows1, s])
            th1[:, :5 * (k + 1)] = W1_q[:, :5 * (k + 1)].astype(np.float64) * SCALE_RAD
            if k < 14:
                th1 = heal_1b_suffix(th1, evals, h1_p, k)
                th1[:, :5 * (k + 1)] = W1_q[:, :5 * (k + 1)].astype(np.float64) * SCALE_RAD
            U_now = decode_theta_np(th1)
            e1_k = float(np.linalg.norm((U_now.T * evals[None, :]) @ U_now - h1_p)) * 1e3
            print(f"    [1b k={k:2d} wired={k in wired_slots and k >= 1}] paired e1={e1_k:.4f} mHa", flush=True)
        W1_q = cd_1body(W1_q, evals, h1_p, evecs, wired_slots, sweeps=50)
        for k in sorted(wired_slots):
            if k < 1:
                continue
            for s in range(5):
                f_1b = f1_dict[(k, s)]
                g_lo = fg_dict[(k, s)][1]
                prev = W1_q[:, 5 * (k - 1) + s] & 1
                got = W1_q[:, 5 * k + s] & 1
                pred = prev ^ f_1b[banks1] ^ g_lo[lows1]
                nbad = int(np.sum(got != pred))
                if nbad:
                    raise AssertionError(f"1-body b0 model broken after CD k={k} s={s}: {nbad} rows")
        return W1_q

    def rank_report(W_all, wired_slots, tag):
        wired = set(int(k) for k in wired_slots)
        ranks = []
        bad = []
        for k in range(15):
            rk = slot_rank(W_all, k)
            lim = 25 if k in wired else 30
            ranks.append(int(rk))
            if rk > lim:
                bad.append((k, int(rk), lim))
        print(f"    [{tag}] slot_rank={ranks} limits wired<=25 unwired<=30", flush=True)
        if bad:
            raise AssertionError(f"[{tag}] slot_rank exceeded: {bad}")
        return ranks

    def pull_wW_feasible_gpu(W_all, w_np, W_np, max_iter=350):
        Rt, Bt, Ct = w_np.shape
        u_all = decode_theta_np(W_all.astype(np.float64) * SCALE_RAD)
        u_1b = torch.from_numpy(u_all[:N].copy()).to(DEV)
        u_2b = u_all[N:].reshape(Rt, Bt, N)
        P_t = torch.from_numpy(
            (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        ).to(DEV)
        w64 = torch.nn.Parameter(torch.from_numpy(w_np.copy()).to(DEV))
        W64 = torch.nn.Parameter(torch.from_numpy(W_np.copy()).to(DEV))
        opt = torch.optim.LBFGS(
            [w64, W64], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.5),
            history_size=30, line_search_fn="strong_wolfe",
        )
        best_st = [(w_np.copy(), W_np.copy())]
        best_key = [1e30]
        cnt = [0]

        def closure():
            opt.zero_grad()
            X_rc = torch.einsum("rbm,rbc->rcm", P_t, w64)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            S_res = Xf.T @ Xf - T_t64
            e2_sq = torch.sum(S_res * S_res)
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
                perm = np.empty(N, dtype=np.int64)
                perm[ri] = ci
            matched_t = evals_t[torch.from_numpy(perm).to(DEV)]
            h1_res = (u_1b.T * matched_t[None, :]) @ u_1b - h1_p
            e1_sq = torch.sum(h1_res * h1_res)
            e1 = torch.sqrt(e1_sq + 1e-18)
            lam_h1 = torch.sum(torch.abs(evals_t))
            wB = W64 + torch.sum(w64, dim=1)
            lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w64, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
            e_sos = ecore_minus_eta_b1 - (lam_h1 - torch.sum(evals_t)) - 0.5 * torch.sum(W64 * W64)
            e_gap = energy_upper - e_sos
            loss = (
                200.0 * torch.relu(e1 - 0.0195) ** 2
                + 200.0 * torch.relu(e2 - 0.0195) ** 2
                + 0.05 * (e1_sq + e2_sq)
                + 5.0 * torch.relu(3.920 - e_gap) ** 2
                + 2e-8 * lh2_sm
            )
            loss.backward()
            cnt[0] += 1
            e1m, e2m = 1e3 * float(e1.item()), 1e3 * float(e2.item())
            key = max(0.0, e1m - 19.8) ** 2 + max(0.0, e2m - 19.8) ** 2 + 1e-4 * float(lh2_sm.item())
            if key < best_key[0]:
                best_key[0] = key
                best_st[0] = (w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy())
            return loss

        opt.step(closure)
        w_o, W_o = best_st[0]
        st_f = eval_full_np(W_all, w_o, W_o)
        print(f"    (w,W) GPU feasibility pull ({cnt[0]} ev): e1={st_f['e1_mha']:.4f}, e2={st_f['e2_mha']:.4f}, "
              f"lam_eff={st_f['lam_eff']:.5f}, E_gap={st_f['e_gap']:.5f}", flush=True)
        del opt, w64, W64
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        return w_o, W_o, st_f

    def write_submission_npz(path, W_all, w_init, W_init):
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
        return z_new

    def compile_loaders(W_all, dest, tag, batch_size=5):
        """Compile J=5 (15 slots) or J=6 (13 slots) loaders via h8_standalone."""
        kmx_dir = OUT / f"kmx_{tag}_J{batch_size}"
        if kmx_dir.exists():
            shutil.rmtree(kmx_dir)
        kmx_dir.mkdir(parents=True, exist_ok=True)
        n_slots = (W_all.shape[1] + batch_size - 1) // batch_size
        slot_tof = {}
        for sk in range(n_slots):
            rk_k = slot_rank(W_all, sk) if batch_size == 5 else -1
            best_kmx, best_t = None, 10 ** 9
            last_err = None
            for si in range(3):
                try:
                    _ir, kmx_txt, st_h8 = H8.compile_slot(
                        W_all, sk, batch_size=batch_size, time_limit=60.0, seed=si * 19 + sk, verbose=False,
                    )
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t = int(st_h8["toffolis"])
                        best_kmx = kmx_txt
                        break
                except Exception as exc:
                    last_err = exc
                    print(f"    slot k={sk} J={batch_size} seed {si} err: {exc}", flush=True)
            if best_kmx is None:
                raise RuntimeError(f"H8 compile failed on slot k={sk} J={batch_size}: {last_err}")
            slot_tof[str(sk)] = best_t
            kp = kmx_dir / f"angle_k_{sk}.kmx"
            kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp)).to_file(str(dest / f"angle_k_{sk}.kmb"))
            print(f"    compiled k={sk:2d} J={batch_size} (rk={rk_k:2d}): {best_t:4d} T", flush=True)
        return slot_tof

    def refit_passes(rep):
        after = rep.get("after") or {}
        e1 = after.get("error_1_mHa")
        e2 = after.get("error_2_mHa")
        gap = after.get("E_gap")
        return bool(rep.get("after_passes")) and e1 is not None and e2 is not None and gap is not None and (
            float(e1) <= 20.0 and float(e2) <= 20.0 and float(gap) > E_GAP_MIN
        )

    def refit_compile_verify(tag, W_all, w_init, W_init, best_verified, tried):
        """Write submission.npz, compile J=5 loaders, call dfthc_refit.run, then unmodified official verify.

        run() recovers angle words from angle_k_*.kmb when kickmix is importable, so the loaders have to
        exist before dfthc_refit.run. Official verify still runs only after the refit gates pass.
        """
        Rt, Bt, Ct = w_init.shape
        stage = OUT / f"stage_{tag}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        npz_path = stage / "submission.npz"
        write_submission_npz(npz_path, W_all, w_init, W_init)
        P = dr.femoco_problem(npz_path, W_all.astype(np.int64), 7, VERIF_DIR)
        st_pre = P.official(P.y0())
        print(f"  [{tag}] pre-refit official: e1={st_pre['error_1'] * 1e3:.4f}, e2={st_pre['error_2'] * 1e3:.4f}, "
              f"lam_eff={st_pre['lambda_eff']:.5f}, E_gap={st_pre['E_gap']:.5f}, passes={P.passes(st_pre)}", flush=True)
        slot_tof = compile_loaders(W_all, stage, tag)
        refit_b = OUT / f"refitB_{tag}"
        if refit_b.exists():
            shutil.rmtree(refit_b)
        print(f"  [{tag}] dfthc_refit.run arm=B rounds=10 max_evals=1000 kick_rounds=3 e2t=19.99985", flush=True)
        try:
            rep_b = dr.run(
                stage, refit_b,
                verifier_dir=str(VERIF_DIR),
                kickmix_dir=str(Path(kickmix.__file__).parent),
                arm="B", rounds=10, max_evals=1000,
                kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                threads=4, gauge_procs=4, verify_after=False,
            )
        except Exception as exc:
            print(f"  [{tag}] dfthc_refit.run arm=B failed: {exc}", flush=True)
            traceback.print_exc()
            tried.append(dict(tag=tag, status="refit_fail", error=str(exc), pre=st_pre, slot_tof=slot_tof))
            save_summary()
            return best_verified
        (OUT / f"refit_{tag}_B.json").write_text(json.dumps(rep_b, indent=2, default=str))
        print(f"  [{tag}] arm=B after: {json.dumps(rep_b.get('after'), default=str)} passes={refit_passes(rep_b)}", flush=True)
        if not refit_passes(rep_b):
            tried.append(dict(tag=tag, status="gate_fail", arm="B", after=rep_b.get("after"), pre=st_pre, slot_tof=slot_tof))
            save_summary()
            return best_verified
        final_dir = refit_b / "dfthcsos"
        rep_final = rep_b
        refit_a = OUT / f"refitA_{tag}"
        if refit_a.exists():
            shutil.rmtree(refit_a)
        print(f"  [{tag}] chaining dfthc_refit.run arm=A rounds=6 max_evals=600", flush=True)
        try:
            rep_a = dr.run(
                final_dir, refit_a,
                verifier_dir=str(VERIF_DIR),
                kickmix_dir=str(Path(kickmix.__file__).parent),
                arm="A", rounds=6, max_evals=600,
                kick_rounds=3, e2t=19.99985, gap_margin=1e-7,
                threads=4, gauge_procs=4, verify_after=False,
            )
            (OUT / f"refit_{tag}_A.json").write_text(json.dumps(rep_a, indent=2, default=str))
            print(f"  [{tag}] arm=A after: {json.dumps(rep_a.get('after'), default=str)} passes={refit_passes(rep_a)}", flush=True)
            if refit_passes(rep_a):
                final_dir = refit_a / "dfthcsos"
                rep_final = rep_a
        except Exception as exc:
            print(f"  [{tag}] arm=A failed, keeping arm=B output: {exc}", flush=True)
            traceback.print_exc()
        cand_dir = final_dir
        print(f"  [{tag}] Running UNMODIFIED official dfthcsos.verify.verify on {cand_dir}", flush=True)
        try:
            vres = official_verify(cand_dir)
        except Exception as exc:
            print(f"  *** OFFICIAL VERIFY [{tag}] FAILED: {exc} ***", flush=True)
            traceback.print_exc()
            tried.append(dict(tag=tag, status="verify_fail", error=str(exc), slot_tof=slot_tof,
                              refit_after=rep_final.get("after")))
            save_summary()
            return best_verified
        (OUT / f"official_{tag}.json").write_text(json.dumps(vres, indent=2, default=str))
        score = vres.get("score")
        delta = None if score is None else float(score) - V91_SCORE
        official_view = dict(
            status=vres.get("status"),
            score=score,
            delta_vs_249036178_11=delta,
            lambda_eff=vres.get("lambda_eff"),
            toffoli_count=vres.get("toffoli_count"),
            num_qubits=vres.get("num_qubits"),
            metrics=vres.get("metrics"),
        )
        print("  OFFICIAL JSON:", json.dumps(vres, default=str), flush=True)
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={official_view['status']} score={score} "
              f"delta={delta} lambda_eff={official_view['lambda_eff']} "
              f"toffoli_count={official_view['toffoli_count']} num_qubits={official_view['num_qubits']} "
              f"metrics={json.dumps(official_view['metrics'], default=str)} ***", flush=True)
        tried.append(dict(
            tag=tag, shape=[Rt, Bt, Ct], slot_tof=slot_tof, status=vres.get("status"),
            score=score, delta_vs_249036178_11=delta,
            toffoli_count=vres.get("toffoli_count"), num_qubits=vres.get("num_qubits"),
            lambda_eff=vres.get("lambda_eff"), metrics=vres.get("metrics"),
            resources=vres.get("resources"), official=official_view,
        ))
        if vres.get("status") == "PASS" and score is not None and (
            best_verified is None or float(score) < float(best_verified["score"])
        ):
            best_verified = dict(tag=tag, shape=[Rt, Bt, Ct], slot_tof=slot_tof, **vres)
            bdir = OUT / "best_verified_dfthcsos"
            if bdir.exists():
                shutil.rmtree(bdir)
            shutil.copytree(cand_dir, bdir)
            print(f"  [{tag}] new best verified score {float(score):,.2f} copied to {bdir}", flush=True)
        # Also test J=6 (batch_size=6, 13 circuits) when H <= 70 (e.g. S1 H=68, S2 H=64)!
        H_cur = (W_all.shape[0] + 15) // 16
        if H_cur <= 70 and vres.get("status") == "PASS":
            tag_j6 = f"{tag}_J6"
            cand_j6 = OUT / f"j6_{tag}"
            if cand_j6.exists():
                shutil.rmtree(cand_j6)
            cand_j6.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cand_dir / "submission.npz", cand_j6 / "submission.npz")
            print(f"  [{tag_j6}] Testing J=6 (H={H_cur} <= 70) on refit submission.npz...", flush=True)
            try:
                slot_tof_j6 = compile_loaders(W_all, cand_j6, tag_j6, batch_size=6)
                vres_j6 = official_verify(cand_j6)
                (OUT / f"official_{tag_j6}.json").write_text(json.dumps(vres_j6, indent=2, default=str))
                sc6 = vres_j6.get("score")
                d6 = None if sc6 is None else float(sc6) - V91_SCORE
                print(f"  *** OFFICIAL VERIFY [{tag_j6}]: status={vres_j6.get('status')} score={sc6} "
                      f"delta={d6} lambda_eff={vres_j6.get('lambda_eff')} "
                      f"toffoli_count={vres_j6.get('toffoli_count')} num_qubits={vres_j6.get('num_qubits')} ***", flush=True)
                tried.append(dict(
                    tag=tag_j6, shape=[Rt, Bt, Ct], batch_size=6, slot_tof=slot_tof_j6,
                    status=vres_j6.get("status"), score=sc6, delta_vs_249036178_11=d6,
                    toffoli_count=vres_j6.get("toffoli_count"), num_qubits=vres_j6.get("num_qubits"),
                    lambda_eff=vres_j6.get("lambda_eff"), metrics=vres_j6.get("metrics"),
                    resources=vres_j6.get("resources"),
                ))
                if vres_j6.get("status") == "PASS" and sc6 is not None and (
                    best_verified is None or float(sc6) < float(best_verified["score"])
                ):
                    best_verified = dict(tag=tag_j6, shape=[Rt, Bt, Ct], batch_size=6, slot_tof=slot_tof_j6, **vres_j6)
                    bdir = OUT / "best_verified_dfthcsos"
                    if bdir.exists():
                        shutil.rmtree(bdir)
                    shutil.copytree(cand_j6, bdir)
                    print(f"  [{tag_j6}] new best verified score {float(sc6):,.2f} copied to {bdir}", flush=True)
            except Exception as exc:
                print(f"  [{tag_j6}] J=6 check skipped/failed: {exc}", flush=True)
                tried.append(dict(tag=tag_j6, status="j6_error", error=str(exc)))
        save_summary()
        return best_verified

    def locate_npz(fname, search_input_first):
        hits = [h for h in glob.glob("/kaggle/input/**/" + fname, recursive=True) if os.path.isfile(h)]
        local = OUT / fname
        if local.is_file():
            hits.append(str(local))
        if not hits:
            return None
        hits.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        if search_input_first:
            input_hits = [h for h in hits if h.startswith("/kaggle/input/")]
            if input_hits:
                return Path(input_hits[0])
        return Path(hits[0])

    def load_cont(path, Rt, Bt, Ct):
        z = np.load(path)
        u = np.ascontiguousarray(z["u_2b"], dtype=np.float64)
        w = np.ascontiguousarray(z["w"], dtype=np.float64)
        W = np.ascontiguousarray(z["W"], dtype=np.float64)
        if u.shape != (Rt, Bt, N) or w.shape != (Rt, Bt, Ct) or W.shape != (Rt, Ct):
            raise ValueError(f"shape mismatch in {path}: u{u.shape} w{w.shape} W{W.shape} expected {(Rt, Bt, N)}")
        u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        return u, w, W

    def resolve_alpha(spec, e2):
        if spec[0] == "c":
            return float(spec[1])
        return float(spec[2] if e2 > spec[1] else spec[3])

    def modes_for(Rt, Bt):
        return [
            ("unwired_q7", set()),
            ("top11_b0", {3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14}),
            ("all14_b0", set(range(1, 15))),
        ]

    MISSIONS = [
        dict(name="S1_R9_B111_C46", Rt=9, Bt=111, Ct=46, mode="v91_prune",
             ckpt="S1_R9_B111_C46_cont.npz", out="S1_R9_B111_C46_v2_cont.npz",
             fp32_evals=8000, fp64_evals=600,
             alphas=[("c", 1.0e-7), ("c", 2.0e-7), ("gt", 17.5, 5.0e-8, 2.0e-7)],
             note="v1 19.987 mHa lam=305.3"),
        dict(name="S2_R9_B105_C46", Rt=9, Bt=105, Ct=46, mode="v91_prune",
             ckpt="S2_R9_B105_C46_cont.npz", out="S2_R9_B105_C46_v2_cont.npz",
             fp32_evals=9000, fp64_evals=600,
             alphas=[("c", 0.0), ("c", 5.0e-8), ("c", 1.5e-7), ("gt", 19.0, 0.0, 1.5e-7)],
             note="v1 23.40 mHa lam=316.5 sel=10 H=64"),
        dict(name="S6_R12_B95_C36", Rt=12, Bt=95, Ct=36, mode="chol",
             ckpt="S6_R12_B95_C36_cont.npz", out="S6_R12_B95_C36_v2_cont.npz",
             fp32_evals=10000, fp64_evals=600,
             alphas=[("c", 2.0e-7), ("c", 1.0e-7), ("gt", 20.5, 0.0, 1.5e-7), ("gt", 19.5, 0.0, 1.5e-7)],
             note="v1 27.26 mHa lam=775"),
        dict(name="S3_R14_B79_C31", Rt=14, Bt=79, Ct=31, mode="chol",
             ckpt="S3_R14_B79_C31_cont.npz", out="S3_R14_B79_C31_v2_cont.npz",
             fp32_evals=10000, fp64_evals=500,
             alphas=[("c", 2.0e-7), ("c", 1.0e-7), ("c", 1.0e-7)],
             note="v1 32.54 mHa lam=846"),
        dict(name="S5_R18_B63_C26", Rt=18, Bt=63, Ct=26, mode="chol",
             ckpt="S5_R18_B63_C26_cont.npz", out="S5_R18_B63_C26_v2_cont.npz",
             fp32_evals=10000, fp64_evals=500,
             alphas=[("c", 2.0e-7), ("c", 1.0e-7), ("c", 1.0e-7)],
             note="v1 35.95 mHa lam=847"),
    ]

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

    for spec in MISSIONS:
        sname, Rt, Bt, Ct = spec["name"], spec["Rt"], spec["Bt"], spec["Ct"]
        A = N + Rt * Bt
        H = (A + 15) // 16
        sel = (A - 1).bit_length()
        print(f"\n================ {sname} (A={A}, H={H}, sel={sel}, RB={Rt * Bt}, RC={Rt * Ct}, {spec['note']}) ================", flush=True)
        rec = dict(name=sname, shape=[Rt, Bt, Ct], A=A, H=H, sel=sel, note=spec["note"])
        try:
            v2_path = locate_npz(spec["out"], search_input_first=False)
            if v2_path is not None:
                u_c, w_c, W_c = load_cont(v2_path, Rt, Bt, Ct)
                e2_c, lh2_c = eval_2b_np(u_c, w_c, W_c)
                print(f"  [{sname}] resume existing v2 checkpoint {v2_path}: e2={e2_c:.4f} mHa lam_h2={lh2_c:.2f}", flush=True)
                rec.update(source="v2", path=str(v2_path), cont_e2=e2_c, cont_lam_h2=lh2_c, blocks=[])
            else:
                v1_path = locate_npz(spec["ckpt"], search_input_first=True)
                if v1_path is not None:
                    u_c, w_c, W_c = load_cont(v1_path, Rt, Bt, Ct)
                    src = f"v1:{v1_path}"
                    print(f"  [{sname}] loaded v1 checkpoint {v1_path}", flush=True)
                else:
                    print(f"  [{sname}] v1 checkpoint {spec['ckpt']} missing; falling back to {spec['mode']}", flush=True)
                    if spec["mode"] == "v91_prune":
                        u_c, w_c, W_c = init_v91_pruned(Bt)
                        adam_n = 1500
                    else:
                        u_c, w_c, W_c = init_chol_clustered(Rt, Bt, Ct, seed=42)
                        adam_n = 3000
                    e2_0, lh2_0 = eval_2b_np(u_c, w_c, W_c)
                    print(f"  [{sname}] raw init e2={e2_0:.2f} mHa lam_h2={lh2_0:.2f}; Adam warmup {adam_n}", flush=True)
                    u_c, w_c, W_c = adam_warmup(u_c, w_c, W_c, adam_n, sname)
                    src = f"init:{spec['mode']}+adam{adam_n}"
                e2_c, lh2_c = eval_2b_np(u_c, w_c, W_c)
                print(f"  [{sname}] continuation start ({src}): e2={e2_c:.4f} mHa lam_h2={lh2_c:.2f}", flush=True)
                blocks = []
                alpha_used = 0.0
                for bi, asp in enumerate(spec["alphas"]):
                    alpha_used = resolve_alpha(asp, e2_c)
                    label = f"{sname} FP32[{bi}] a={alpha_used:.3e}"
                    u_c, w_c, W_c, e2_c, lh2_c, n_ev = run_lbfgs_phase(
                        u_c, w_c, W_c, alpha_used, spec["fp32_evals"], False, label,
                    )
                    blocks.append(dict(kind="fp32", alpha=alpha_used, evals=n_ev, e2=e2_c, lam_h2=lh2_c))
                label = f"{sname} FP64 a={alpha_used:.3e}"
                u_c, w_c, W_c, e2_c, lh2_c, n_ev = run_lbfgs_phase(
                    u_c, w_c, W_c, alpha_used, spec["fp64_evals"], True, label,
                )
                blocks.append(dict(kind="fp64", alpha=alpha_used, evals=n_ev, e2=e2_c, lam_h2=lh2_c))
                np.savez_compressed(
                    OUT / spec["out"], u_2b=u_c, w=w_c, W=W_c,
                    e2_mha=np.float64(e2_c), lam_h2=np.float64(lh2_c),
                )
                print(f"  [{sname}] saved {spec['out']}: e2={e2_c:.4f} mHa lam_h2={lh2_c:.2f}", flush=True)
                rec.update(source=src, cont_e2=e2_c, cont_lam_h2=lh2_c, blocks=blocks, saved=spec["out"])
            mission_log.append(rec)
            save_summary()
            if not np.isfinite(e2_c) or e2_c > 21.5:
                print(f"  [{sname}] cont e2={e2_c:.3f} mHa > 21.5; skipping quantization.", flush=True)
                tried.append(dict(tag=sname, status="cont_high", cont_e2=e2_c, cont_lam_h2=lh2_c))
                save_summary()
                continue
            for mode_name, wired in modes_for(Rt, Bt):
                tag = f"{sname}_{mode_name}"
                print(f"\n---------- {tag} wired={sorted(wired)} ----------", flush=True)
                try:
                    W2, w_q, W_q, fg_dict, slot_log = progressive_quantize_2b_gpu(u_c, w_c, W_c, wired, tag)
                    W1 = solve_1body_progressive(W2, w_q, W_q, wired, fg_dict)
                    W_all = np.vstack([W1, W2])
                    ranks = rank_report(W_all, wired, tag)
                    w_f, W_f, st_f = pull_wW_feasible_gpu(W_all, w_q, W_q, max_iter=350)
                    tried.append(dict(tag=tag, status="pulled", ranks=ranks, pull=st_f, slots=slot_log))
                    save_summary()
                    print(f"  [{tag}] pull e1={st_f['e1_mha']:.4f} e2={st_f['e2_mha']:.4f} mHa", flush=True)
                    if st_f["e2_mha"] <= 20.05 and st_f["e1_mha"] <= 20.05:
                        best_verified = refit_compile_verify(tag, W_all, w_f, W_f, best_verified, tried)
                    else:
                        print(f"  [{tag}] pull above 20.05 mHa; not refitting.", flush=True)
                        save_summary()
                except Exception as exc:
                    print(f"  [{tag}] candidate failed: {exc}", flush=True)
                    traceback.print_exc()
                    tried.append(dict(tag=tag, status="candidate_error", error=str(exc)))
                    save_summary()
        except Exception as exc:
            print(f"  [{sname}] mission failed: {exc}", flush=True)
            traceback.print_exc()
            rec["error"] = str(exc)
            mission_log.append(rec)
            tried.append(dict(tag=sname, status="mission_error", error=str(exc)))
            save_summary()
        if DEV.type == "cuda":
            torch.cuda.empty_cache()

    save_summary()
    score = best_verified["score"] if best_verified else None
    print(f"\nALL DONE in {time.time() - t0:.1f}s! Best verified score: {score}", flush=True)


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
    names = [ln.split("=", 1)[0].strip() for ln in lines]
    if names != ["B64_REFIT", "B64_GAUGE", "B64_H8"]:
        raise SystemExit(f"unexpected B64 header: {names}")
    return "\n".join(lines) + "\n"


def main():
    b64 = extract_b64(SRC.read_text())
    ns = {}
    exec(b64, ns)
    for name, expect in (("B64_REFIT", b"def run("), ("B64_GAUGE", b"def "), ("B64_H8", b"def compile_slot")):
        raw = gzip.decompress(base64.b64decode(ns[name]))
        if expect not in raw:
            raise SystemExit(f"{name} decompressed payload missing {expect!r}")
        print(f"  embedded {name}: {len(raw):,} bytes")
    for needle in (
        "def progressive_quantize_2b_gpu",
        "def solve_1body_progressive",
        "def run_lbfgs_phase",
        "max_iter=max_evals",
        "max_eval=int(max_evals * 1.05)",
        "history_size=40",
        "line_search_fn=\"strong_wolfe\"",
        "gpu_turbo_v2_summary.json",
        "dr.run(",
        "official_verify",
        "batch_size=5",
        "time_limit=60.0",
        "S1_R9_B111_C46_v2_cont.npz",
        "S2_R9_B105_C46_v2_cont.npz",
        "S6_R12_B95_C36_v2_cont.npz",
        "S3_R14_B79_C31_v2_cont.npz",
        "S5_R18_B63_C26_v2_cont.npz",
        "all14_b0",
        "top11_b0",
        "unwired_q7",
        "19.99985",
        "3.914898",
        "249036178.11",
        "glob.glob(\"/kaggle/input/**/\" + fname, recursive=True)",
    ):
        if needle not in KERNEL_BODY:
            raise SystemExit(f"kernel body missing {needle}")
    for banned in ("def wire_b0_only_gpu", "cos(64", "torch.cos(64"):
        if banned in KERNEL_BODY:
            raise SystemExit(f"banned fragment in kernel body: {banned}")

    kdir = EXP / "kaggle_ccjjllt_gpu_turbo_v2"
    kdir.mkdir(parents=True, exist_ok=True)
    kernel_path = kdir / "run_gpu_turbo_v2.py"
    kernel_path.write_text(b64 + "\n" + KERNEL_BODY)
    meta = {
        "id": "ccjjllt/qcc-chem-gpu-turbo-v2-20261201",
        "title": "qcc-chem-gpu-turbo-v2-20261201",
        "code_file": "run_gpu_turbo_v2.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "kernel_sources": [
            "b05204047elias/vqcc-33-40-sota-deferred-phase-repair",
            "ccjjllt/qcc-chem-gpu-turbo-v1-20261201",
        ],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    py_compile.compile(str(kernel_path), doraise=True)
    print(f"Wrote {kernel_path} ({kernel_path.stat().st_size:,} bytes)")
    print(f"Wrote {kdir / 'kernel-metadata.json'}")


if __name__ == "__main__":
    main()

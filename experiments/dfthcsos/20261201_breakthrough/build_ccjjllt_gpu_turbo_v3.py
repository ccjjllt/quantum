#!/usr/bin/env python3
"""Build the ccjjllt PRIVATE GPU kernel qcc-chem-gpu-turbo-v3-20261201.

Key breakthroughs over v2:
1. Mounts ONLY ccjjllt/qcc-chem-gpu-turbo-v2-20261201 (no removed external kernel;
   loads v91_base/submission.npz and S1/S2/S6_v2_cont.npz directly).
2. Vector-by-Vector Progressive 2-Body Quantization (largest ||w[r,b]||_2 first,
   per-rho tail slack protection, Givens subtree energy r_j^2 weighted chain parity,
   direct sphere FP32 L-BFGS healing of remaining continuous vectors + all w, W).
3. Exact Rank-2 Single-Angle 1-by-1 GPU Coordinate Descent (batched FP64 GEMM per
   vector, machine-precision delta_e2sq, zero overshoots).
4. V91 1-Body Warm-Start + Closed-Form W_rho_c Match + Alternating W_rho_c L-BFGS
   (zero e2 change!) & 1-Body CD -> guarantees e1 <= 19 mHa and E_gap >= 3.92 Ha.
5. Supports BOTH J=5 (unwired_q7, v91_10_b0 with 0 edits to W_v91[:76], all14_b0)
   AND native period-6 J=6 (all11_b0_J6 + unwired_J6 fallback) on H<=70 shapes!
"""
import base64
import gzip
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
SRC = EXP / "kaggle_ccjjllt_gpu_turbo" / "run_gpu_turbo.py"

KERNEL_BODY = r'''# qcc-chem-gpu-turbo-v3
# Vector-by-vector progressive 2-body quantization + exact rank-2 1-by-1 GPU CD
# + V91 1-body warm-start with W_rho_c matching + J=5 & native J=6 compilation.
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
SUMMARY_NAME = "gpu_turbo_v3_summary.json"
E_GAP_MIN = 3.914898


def main():
    t0 = time.time()
    print("=== GPU FP32-TURBO v3 vec-prog-quant + rank2-CD + V91-1b-warmstart: device=" + str(DEV) +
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

    # Locate v91_base/submission.npz directly from our private mounted kernel (no external zip dependency!)
    BASE_DIR = OUT / "v91_base"
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    npz_hits = [Path(p) for p in glob.glob("/kaggle/input/**/v91_base/submission.npz", recursive=True) if os.path.isfile(p)]
    if npz_hits:
        src_npz = npz_hits[0]
        print(f"  V91 base npz: {src_npz}", flush=True)
        shutil.copy2(src_npz, BASE_DIR / "submission.npz")
    else:
        zip_hits = [Path(p) for p in glob.glob("/kaggle/input/**/submission.zip", recursive=True) if os.path.isfile(p)]
        if not zip_hits:
            raise FileNotFoundError("Neither v91_base/submission.npz nor submission.zip found under /kaggle/input")
        print(f"  V91 zip fallback: {zip_hits[0]}", flush=True)
        with zipfile.ZipFile(zip_hits[0]) as zf:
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
    g_b56_J5 = (((W_v91[:16, :5] >> 5) ^ (W_v91[:16, :5] >> 6)) & 1).copy()
    # Native period-6 b56 gauge: 6 independent degree-2 low monomials (m = 3, 5, 6, 9, 10, 12)
    lows16 = np.arange(16, dtype=np.int64)
    J6_MONOS = [3, 5, 6, 9, 10, 12]
    g_b56_J6 = np.stack([((lows16 & m) == m).astype(np.int64) for m in J6_MONOS], axis=1)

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

    def encode_with_g56_cont_J(U_np, g_b56_cur, addr_offset=0):
        """Exact continuous Givens encoding into desired b56 half-planes, returning (theta, r2_weights)."""
        J = g_b56_cur.shape[1]
        v = U_np.copy(); n = len(U_np)
        lows = (np.arange(n) + addr_offset) & 15
        th = np.zeros((n, N - 1), dtype=np.float64)
        r2 = np.zeros((n, N - 1), dtype=np.float64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]; s = j % J
            vp = v[:, p].copy(); vc = v[:, c].copy()
            r2[:, j] = vp * vp + vc * vc
            small_vp = np.abs(vp) <= 1e-12
            ang = np.where(small_vp, np.pi / 2.0, np.arctan(vc / np.where(small_vp, 1.0, vp)))
            want = g_b56_cur[lows, s]
            ang = np.where(small_vp, np.where(want == 1, np.pi / 2.0, 1.5 * np.pi), np.where(want == 1, ang + np.pi, ang)) % (2.0 * np.pi)
            th[:, j] = ang
            cs = np.cos(ang); sn = np.sin(ang)
            v[:, p] = cs * vp + sn * vc; v[:, c] = -sn * vp + cs * vc
        return th, r2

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

    # Precompute V91 1-body target wx_v91_pair & evals_v91
    u_v91_all = decode_theta_np(W_v91.astype(np.float64) * SCALE_RAD)
    u_1b_v91 = u_v91_all[:N]
    u_2b_v91 = u_v91_all[N:].reshape(9, 127, N)
    P_v91 = (u_2b_v91[:, :, pair_rows] * u_2b_v91[:, :, pair_cols]) * pair_scale_64[None, None, :]
    X_v91 = np.einsum("rbm,rbc->rcm", P_v91, w64_v91)
    wx_v91_pair_scaled = np.einsum("rc,rcm->m", W64_v91, X_v91)
    wx_v91_mat = np.zeros((N, N), dtype=np.float64)
    wx_v91_mat[pair_rows, pair_cols] = wx_v91_pair_scaled / pair_scale_64
    wx_v91_mat[pair_cols, pair_rows] = wx_v91_mat[pair_rows, pair_cols]
    h1_p_v91 = 0.5 * ((h1_base_64 - wx_v91_mat) + (h1_base_64 - wx_v91_mat).T)
    evals_v91, evecs_v91 = np.linalg.eigh(h1_p_v91)
    ri_v, ci_v = linear_sum_assignment(-np.abs(u_1b_v91 @ evecs_v91))
    evals_v91_matched = np.empty(N, dtype=np.float64)
    evals_v91_matched[ri_v] = evals_v91[ci_v]
    e1_v91_chk = float(np.linalg.norm((u_1b_v91.T * evals_v91_matched[None, :]) @ u_1b_v91 - h1_p_v91)) * 1e3
    print(f"  V91 baseline sanity check: e1={e1_v91_chk:.4f} mHa, ||evals||_1={np.sum(np.abs(evals_v91)):.4f}", flush=True)

    # Exact J=6 gauge-transformed copy of W_v91[:76] (0 quantization loss!)
    th1_j6, _ = encode_with_g56_cont_J(u_1b_v91, g_b56_J6, addr_offset=0)
    W1_v91_J6 = np.round(th1_j6 / SCALE_RAD).astype(np.int64) % 128
    # Snap strictly into VALID_B56 just in case of exact 0.5 boundary
    lows_1b = np.arange(N, dtype=np.int64) & 15
    for j in range(N - 1):
        want = g_b56_J6[lows_1b, j % 6]
        for b56 in (0, 1):
            idx = np.flatnonzero(want == b56)
            if idx.size:
                ci = VALID_B56[b56]
                W1_v91_J6[idx, j] = ci[np.argmin(1.0 - np.cos(th1_j6[idx, j:j + 1] - INT_TH[ci][None, :]), axis=1)]
    u1_j6_chk = decode_theta_np(W1_v91_J6.astype(np.float64) * SCALE_RAD)
    e1_j6_chk = float(np.linalg.norm((u1_j6_chk.T * evals_v91_matched[None, :]) @ u1_j6_chk - h1_p_v91)) * 1e3
    print(f"  W1_v91_J6 exact gauge-transform check: e1={e1_j6_chk:.6f} mHa (delta={abs(e1_j6_chk - e1_v91_chk):.2e})", flush=True)

    def slot_rank(words_np, k, batch_size=5):
        A_w, n_ang = words_np.shape
        J = int(batch_size)
        addr = np.arange(A_w, dtype=np.int64)
        def get_b(ki):
            out = np.zeros((A_w, J), dtype=np.int64)
            if ki < 0:
                return out
            s0 = J * ki
            s1 = min(n_ang, s0 + J)
            if s1 > s0:
                out[:, :s1 - s0] = words_np[:, s0:s1]
            return out
        delta = get_b(k) ^ get_b(k - 1)
        bits = ((delta[:, :, None] >> np.arange(7)) & 1).astype(np.uint8)
        mb = (bits ^ bits[addr & ~15] ^ bits[addr & 15] ^ bits[0]).reshape(A_w, 7 * J)
        piv = {}
        for c in range(7 * J):
            v = int.from_bytes(np.packbits(mb[:, c]).tobytes(), "big")
            while v and v.bit_length() in piv:
                v ^= piv[v.bit_length()]
            if v:
                piv[v.bit_length()] = v
        return len(piv)

    def snap_b56_1d(ang, want_b56):
        words = np.full(len(ang), -1, dtype=np.int64)
        for b56 in (0, 1):
            idx = np.flatnonzero(want_b56 == b56)
            if idx.size == 0:
                continue
            ci = VALID_B56[b56]
            err = 1.0 - np.cos(ang[idx, None] - INT_TH[ci][None, :])
            words[idx] = ci[np.argmin(err, axis=1)]
        return words

    def snap_b56_b0_1d(ang, want_b56, b0_target):
        words = np.full(len(ang), -1, dtype=np.int64)
        for b56 in (0, 1):
            for b0 in (0, 1):
                idx = np.flatnonzero((want_b56 == b56) & (b0_target == b0))
                if idx.size == 0:
                    continue
                ci = VALID_B56_B0[(b56, b0)]
                err = 1.0 - np.cos(ang[idx, None] - INT_TH[ci][None, :])
                words[idx] = ci[np.argmin(err, axis=1)]
        return words

    def column_steps(wired_slots, batch_size=5):
        J = int(batch_size)
        wired = set(int(k) for k in wired_slots)
        protect = set(wired)
        for k in list(wired):
            if k - 1 >= 0:
                protect.add(k - 1)
        step = np.ones(N - 1, dtype=np.int64)
        for k in protect:
            s0 = J * k
            s1 = min(N - 1, s0 + J)
            if s1 > s0:
                step[s0:s1] = 2
        return step

    def fit_separable_xor(banks, lows, tgt, wt, n_banks, n_restarts=12, seed=0):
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

        g_maj = np.array([majority(tgt[by_low[ell]], wt[by_low[ell]], 0) for ell in range(16)], dtype=np.int64)
        f_maj = np.array([majority(tgt[by_bank[b]], wt[by_bank[b]], 0) for b in range(n_banks)], dtype=np.int64)
        inits = [
            (np.zeros(n_banks, dtype=np.int64), np.zeros(16, dtype=np.int64)),
            (np.zeros(n_banks, dtype=np.int64), g_maj),
            (f_maj, np.zeros(16, dtype=np.int64)),
        ]
        while len(inits) < n_restarts:
            inits.append((rng.integers(0, 2, n_banks, dtype=np.int64), rng.integers(0, 2, 16, dtype=np.int64)))

        best = None; best_key = (1e300, 10 ** 9)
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
                        f[b] = nb; changed = True
                for ell in range(16):
                    idx = by_low[ell]
                    if idx.size == 0:
                        continue
                    nl = majority(tgt[idx] ^ f[banks[idx]], wt[idx], g[ell])
                    if nl != int(g[ell]):
                        g[ell] = nl; changed = True
                if not changed:
                    break
            for b in range(n_banks):
                if by_bank[b].size == 0:
                    f[b] = 0
            pred = f[banks] ^ g[lows]
            lv = float(np.sum(wt * (pred != tgt)))
            key = (lv, int(f.sum() + g.sum()))
            if key < best_key:
                best_key = key
                best = (f.copy(), g.copy(), lv)
        return best

    V91_WIRED_10 = {2, 3, 4, 6, 8, 9, 10, 12, 13, 14}

    def build_b0_model_and_W1(H, wired_slots, batch_size=5):
        """Construct deterministic vector-independent (f_k, g_lo) for wired_slots AND W1_init matching it.

        For J=5 on V91's 10 wired slots {2,3,4,6,8,9,10,12,13,14}, reuses V91's EXACT (f_v91[0..4], g_v91)
        so W_v91[:76] needs ZERO edits on those slots! For banks >= 5, f_k[b] = 0 so every 2-body vector
        is 100% decoupled during Vector-by-Vector Progressive Quantization.
        """
        J = int(batch_size)
        wired = set(int(k) for k in wired_slots)
        g_b56_cur = g_b56_J5 if J == 5 else g_b56_J6
        W1_base = W_v91[:N].copy() if J == 5 else W1_v91_J6.copy()
        fg_dict = {}
        if not wired:
            return g_b56_cur, fg_dict, W1_base

        banks1 = np.arange(N, dtype=np.int64) >> 4
        lows1 = np.arange(N, dtype=np.int64) & 15
        wt1 = np.abs(evals_v91_matched) ** 2 + 1e-12
        W1_init = W1_base.copy()
        n_slots = (N - 1 + J - 1) // J

        # Step 1: define (f_k, g_lo) for every wired slot k
        for k in sorted(wired):
            if k < 1:
                continue
            for s in range(J):
                j_cur = J * k + s
                if j_cur >= N - 1:
                    continue
                f_k = np.zeros(H, dtype=np.int64)
                if J == 5 and k in V91_WIRED_10:
                    d_v91 = (W_v91[:, j_cur] ^ W_v91[:, j_cur - J]) & 1
                    g_lo = d_v91[:16].copy()
                    for b in range(min(5, H)):
                        f_k[b] = int(d_v91[16 * b] ^ d_v91[0])
                else:
                    tgt_1b = (W1_base[:, j_cur] ^ W1_base[:, j_cur - J]) & 1
                    f5, g_lo, _ = fit_separable_xor(banks1, lows1, tgt_1b, wt1, 5, n_restarts=12, seed=700 * k + s)
                    f_k[:5] = f5[:min(5, H)]
                fg_dict[(k, s)] = (f_k, g_lo)

        # Step 2: project W1_init left-to-right onto exact (f_k, g_lo) (0 edits if J=5 and wired <= V91_WIRED_10!)
        if J == 5 and wired.issubset(V91_WIRED_10):
            pass  # W1_init == W_v91[:76] ALREADY satisfies all constraints identically!
        else:
            th1_base = W1_base.astype(np.float64) * SCALE_RAD
            for k in range(1, n_slots):
                if k not in wired:
                    continue
                for s in range(J):
                    j_cur = J * k + s
                    if j_cur >= N - 1:
                        continue
                    f_k, g_lo = fg_dict[(k, s)]
                    prev_b0 = W1_init[:, j_cur - J] & 1
                    b0_tgt = prev_b0 ^ f_k[banks1] ^ g_lo[lows1]
                    W1_init[:, j_cur] = snap_b56_b0_1d(th1_base[:, j_cur], g_b56_cur[lows1, s], b0_tgt)

        # Sanity assert W1_init
        for k in sorted(wired):
            if k < 1:
                continue
            for s in range(J):
                j_cur = J * k + s
                if j_cur >= N - 1:
                    continue
                f_k, g_lo = fg_dict[(k, s)]
                pred = (W1_init[:, j_cur - J] & 1) ^ f_k[banks1] ^ g_lo[lows1]
                nbad = int(np.sum((W1_init[:, j_cur] & 1) != pred))
                if nbad:
                    raise AssertionError(f"W1_init b0 violation k={k} s={s}: {nbad}")
        return g_b56_cur, fg_dict, W1_init

    def assert_b0_model_all(W_mat, addr_offset, wired_slots, fg_dict, g_b56_cur, batch_size, where):
        J = int(batch_size)
        n_rows = W_mat.shape[0]
        addrs = np.arange(n_rows, dtype=np.int64) + int(addr_offset)
        banks = addrs >> 4
        lows = addrs & 15
        for j in range(N - 1):
            got56 = ((W_mat[:, j] >> 5) ^ (W_mat[:, j] >> 6)) & 1
            if not np.array_equal(got56, g_b56_cur[lows, j % J]):
                raise AssertionError(f"b56 broken {where} j={j}")
        for k in sorted(int(x) for x in wired_slots):
            if k < 1:
                continue
            for s in range(J):
                j_cur = J * k + s
                if j_cur >= N - 1:
                    continue
                f_k, g_lo = fg_dict[(k, s)]
                pred = (W_mat[:, j_cur - J] & 1) ^ f_k[banks] ^ g_lo[lows]
                nbad = int(np.sum((W_mat[:, j_cur] & 1) != pred))
                if nbad:
                    raise AssertionError(f"b0 broken {where} k={k} s={s}: {nbad}/{n_rows}")

    def build_wire_chains(wired_slots, batch_size=5):
        """For each wire s=0..J-1, split slots into maximal wired-connected chains [k0..k1]."""
        J = int(batch_size)
        wired = set(int(k) for k in wired_slots)
        n_slots = (N - 1 + J - 1) // J
        chains_by_s = []
        for s in range(J):
            ks = [k for k in range(n_slots) if J * k + s < N - 1]
            chains = []
            cur = [ks[0]]
            for k in ks[1:]:
                if k in wired:
                    cur.append(k)
                else:
                    chains.append(cur)
                    cur = [k]
            chains.append(cur)
            chains_by_s.append(chains)
        return chains_by_s

    def encode_batch_vecs_b0(U_batch, addrs_batch, wired_slots, fg_dict, g_b56_cur, batch_size=5):
        """Encode a batch of vectors independently to exact 7-bit (b56 + wired b0) using r_j^2 weighted chain selection."""
        J = int(batch_size)
        n_b = len(U_batch)
        banks = addrs_batch >> 4
        lows = addrs_batch & 15
        # Continuous Givens encoding + exact Givens subtree energy weights r2
        v = U_batch.copy()
        ang = np.zeros((n_b, N - 1), dtype=np.float64)
        r2 = np.zeros((n_b, N - 1), dtype=np.float64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]; s = j % J
            vp = v[:, p].copy(); vc = v[:, c].copy()
            r2[:, j] = vp * vp + vc * vc + 1e-12
            small_vp = np.abs(vp) <= 1e-12
            a = np.where(small_vp, np.pi / 2.0, np.arctan(vc / np.where(small_vp, 1.0, vp)))
            want = g_b56_cur[lows, s]
            a = np.where(small_vp, np.where(want == 1, np.pi / 2.0, 1.5 * np.pi), np.where(want == 1, a + np.pi, a)) % (2.0 * np.pi)
            ang[:, j] = a
            cs = np.cos(a); sn = np.sin(a)
            v[:, p] = cs * vp + sn * vc; v[:, c] = -sn * vp + cs * vc

        W_out = np.zeros((n_b, N - 1), dtype=np.int64)
        chains_by_s = build_wire_chains(wired_slots, J)
        for s in range(J):
            want_b56 = g_b56_cur[lows, s]
            for ch in chains_by_s[s]:
                if len(ch) == 1:
                    j0 = J * ch[0] + s
                    W_out[:, j0] = snap_b56_1d(ang[:, j0], want_b56)
                else:
                    # Evaluate BOTH starting parities c in {0, 1} for every vector in batch
                    cand_W = np.zeros((2, n_b, len(ch)), dtype=np.int64)
                    cand_err = np.zeros((2, n_b), dtype=np.float64)
                    for c_start in (0, 1):
                        b0_cur = np.full(n_b, c_start, dtype=np.int64)
                        for ci_idx, k in enumerate(ch):
                            j_cur = J * k + s
                            if ci_idx > 0:
                                f_k, g_lo = fg_dict[(k, s)]
                                b0_cur = b0_cur ^ f_k[banks] ^ g_lo[lows]
                            w_c = snap_b56_b0_1d(ang[:, j_cur], want_b56, b0_cur)
                            cand_W[c_start, :, ci_idx] = w_c
                            cand_err[c_start] += r2[:, j_cur] * (1.0 - np.cos(ang[:, j_cur] - w_c * SCALE_RAD))
                    pick = (cand_err[1] < cand_err[0]).astype(np.int64)
                    rows_ar = np.arange(n_b)
                    for ci_idx, k in enumerate(ch):
                        j_cur = J * k + s
                        W_out[:, j_cur] = cand_W[pick, rows_ar, ci_idx]
        return W_out

    def run_lbfgs_phase(u0, w0, W0, alpha_lam, max_evals, use_fp64, label):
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
            max_iter=max_evals, max_eval=int(max_evals * 1.05),
            tolerance_grad=1e-10, tolerance_change=1e-12,
            history_size=40, line_search_fn="strong_wolfe",
        )
        bl = [1e30]; bst = [(u0.copy(), w0.copy(), W0.copy())]; cnt = [0]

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
                bst[0] = (unp, wp.detach().cpu().numpy().astype(np.float64).copy(), Wp.detach().cpu().numpy().astype(np.float64).copy())
            if cnt[0] % (1000 if not use_fp64 else 300) == 0:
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

    def heal_free_vecs_gpu(u_flat, locked_mask, w_cur, W_cur, alpha_q, max_evals):
        """Fast GPU FP32 L-BFGS optimizing ONLY remaining unquantized vectors on sphere + all (w, W)."""
        Rt, Bt, Ct = w_cur.shape
        N2 = Rt * Bt
        lock_idx = np.flatnonzero(locked_mask)
        free_idx = np.flatnonzero(~locked_mask)
        u_lock_np = u_flat[lock_idx]
        P_lock_np = (u_lock_np[:, pair_rows] * u_lock_np[:, pair_cols]) * pair_scale_64[None, :]
        P_lock_t = torch.from_numpy(P_lock_np.astype(np.float32)).to(DEV)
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
            wB = W_p + torch.sum(w_p, dim=1)
            lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w_p, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
            loss = e2_sq + alpha_q * lh2_sm
            loss.backward()
            lv = float(loss.detach().item())
            if np.isfinite(lv) and lv < best[0]:
                best[0] = lv
                with torch.no_grad():
                    uf_np = (u_free_p / torch.linalg.norm(u_free_p, dim=-1, keepdim=True).clamp(min=1e-12)).detach().cpu().numpy().astype(np.float64).copy()
                best[1] = uf_np
                best[2] = w_p.detach().cpu().numpy().astype(np.float64).copy()
                best[3] = W_p.detach().cpu().numpy().astype(np.float64).copy()
            return loss

        try:
            opt.step(clos)
        except Exception as exc:
            print(f"    [heal_free rem={len(free_idx)}] LBFGS early stop: {exc}", flush=True)
        u_out = u_flat.copy()
        u_out[free_idx] = best[1]
        del opt, u_free_p, w_p, W_p, P_lock_t, lock_idx_t, free_idx_t
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        return u_out, best[2], best[3]

    def polish_2b_1by1_gpu(W2_init, w_init, W_init, wired_slots, g_b56_cur, batch_size=5, rounds=4):
        """Exact FP64 (w,W) L-BFGS alternating with EXACT Rank-2 Batched Single-Angle 1-by-1 GPU CD."""
        Rt, Bt, Ct = w_init.shape
        N2 = Rt * Bt
        J = int(batch_size)
        W2 = W2_init.copy()
        w_cur, W_cur = w_init.copy(), W_init.copy()
        lows2 = (np.arange(N2, dtype=np.int64) + N) & 15
        step_col = column_steps(wired_slots, J)
        t_pol = time.time()

        for rd in range(rounds):
            # Step A: Exact FP64 (w, W) L-BFGS
            u_2b = decode_theta_np(W2.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
            P_np = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
            P_t = torch.from_numpy(P_np).to(DEV)
            e2_bef, lh2_bef = eval_2b_np(u_2b, w_cur, W_cur)
            alpha_w = 1e-8 if e2_bef > 19.5 else 3e-8

            w64 = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
            W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
            opt = torch.optim.LBFGS(
                [w64, W64], lr=1.0, max_iter=300, max_eval=380,
                history_size=35, line_search_fn="strong_wolfe",
            )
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
            except Exception as exc:
                print(f"    [rank2-polish rd={rd}] (w,W) LBFGS early stop: {exc}", flush=True)
            w_cur, W_cur = best_s[0]
            del opt, w64, W64
            e2_a, lh2_a = eval_2b_np(u_2b, w_cur, W_cur)
            print(f"    [rank2-polish rd={rd}] ({time.time()-t_pol:.1f}s) after (w,W): e2={e2_a:.4f} mHa, lam_h2={lh2_a:.2f}", flush=True)

            # Step B: Exact Rank-2 Single-Angle 1-by-1 CD (2 sweeps; full 75 angles on GPU, top-20 |grad| on CPU)
            top_ang_k = (N - 1) if DEV.type == "cuda" else 20
            w_t = torch.from_numpy(w_cur).to(DEV)
            with torch.no_grad():
                X_rc_t = torch.einsum("rbm,rbc->rcm", P_t, w_t)
                Xf_t = X_rc_t.reshape(Rt * Ct, M_pair)
                S_res_t = Xf_t.T @ Xf_t - T_t64
            wnorm = np.linalg.norm(w_cur.reshape(N2, Ct), axis=1)
            order = np.argsort(-wnorm)
            total_acc = 0

            for sw in range(2):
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
                                break
                    # Recompute S_res_t cleanly to prevent numerical drift
                    Xf_t = X_rc_t.reshape(Rt * Ct, M_pair)
                    S_res_t = Xf_t.T @ Xf_t - T_t64
                    e2_sw = 1e3 * float(torch.sqrt(torch.sum(S_res_t * S_res_t)).item())
                total_acc += sw_acc
                print(f"    [rank2-polish rd={rd} sw={sw}] ({time.time()-t_pol:.1f}s) accepted={sw_acc:4d} e2={e2_sw:.4f} mHa", flush=True)
                if sw_acc == 0:
                    break
            del w_t, X_rc_t, Xf_t, S_res_t, P_t
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
            if total_acc == 0:
                break
        return W2, w_cur, W_cur

    def progressive_vec_quantize_2b_gpu(u_c, w_c, W_c, wired_slots, g_b56_cur, fg_dict, batch_size, tag):
        """Vector-by-Vector Progressive 2-Body Quantization (largest ||w||_2 first) + Rank-2 1-by-1 GPU CD."""
        Rt, Bt, Ct = w_c.shape
        N2 = Rt * Bt
        J = int(batch_size)
        u_flat = np.ascontiguousarray(u_c, dtype=np.float64).reshape(N2, N).copy()
        w_cur, W_cur = w_c.copy(), W_c.copy()
        locked = np.zeros(N2, dtype=bool)
        W2_q = np.zeros((N2, N - 1), dtype=np.int64)
        t_q = time.time()
        e2_start, lh2_start = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_cur, W_cur)
        print(f"  [{tag}] Vec-Prog-Quant START (N2={N2}, J={J}, wired={len(wired_slots)}): e2={e2_start:.4f} mHa, lam_h2={lh2_start:.2f}", flush=True)

        batch_log = []
        b_idx = 0
        while not np.all(locked):
            b_idx += 1
            rem_idx = np.flatnonzero(~locked)
            n_rem = int(rem_idx.size)
            is_gpu = (DEV.type == "cuda")
            if n_rem > 400:
                k_batch, heal_ev = 60, (450 if is_gpu else 260)
            elif n_rem > 200:
                k_batch, heal_ev = 40, (550 if is_gpu else 320)
            elif n_rem > 80:
                k_batch, heal_ev = 25, (600 if is_gpu else 380)
            elif n_rem > 20:
                k_batch, heal_ev = 15, (650 if is_gpu else 420)
            else:
                k_batch, heal_ev = n_rem, 0

            wnorm = np.linalg.norm(w_cur.reshape(N2, Ct), axis=1)
            # Protect 2 smallest remaining vectors per rho while n_rem > 2 * Rt
            eligible = rem_idx
            if n_rem > 2 * Rt and k_batch < n_rem:
                protected = set()
                for r in range(Rt):
                    r_rem = rem_idx[(rem_idx >= r * Bt) & (rem_idx < (r + 1) * Bt)]
                    if r_rem.size > 0:
                        k_prot = min(2, r_rem.size)
                        for pi in r_rem[np.argsort(wnorm[r_rem])[:k_prot]]:
                            protected.add(int(pi))
                elig_list = [int(i) for i in rem_idx if int(i) not in protected]
                if len(elig_list) >= k_batch:
                    eligible = np.array(elig_list, dtype=np.int64)

            pick = eligible[np.argsort(-wnorm[eligible])[:k_batch]]
            w_frac = float(np.sum(wnorm[pick] ** 2) / max(float(np.sum(wnorm ** 2)), 1e-18))
            addrs_pick = pick + N
            W_batch = encode_batch_vecs_b0(u_flat[pick], addrs_pick, wired_slots, fg_dict, g_b56_cur, batch_size=J)
            W2_q[pick] = W_batch
            u_flat[pick] = decode_theta_np(W_batch.astype(np.float64) * SCALE_RAD)
            locked[pick] = True
            n_rem_after = int((~locked).sum())

            e2_pre, lh2_pre = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_cur, W_cur)
            if n_rem_after > 0 and heal_ev > 0:
                if e2_pre > 19.2 or n_rem_after <= 100:
                    alpha_q = 1e-8
                elif lh2_pre > 320.0:
                    alpha_q = 6e-8
                else:
                    alpha_q = 3e-8
                u_pre, w_pre, W_pre = u_flat.copy(), w_cur.copy(), W_cur.copy()
                u_flat, w_cur, W_cur = heal_free_vecs_gpu(u_flat, locked, w_cur, W_cur, alpha_q, heal_ev)
                e2_post, lh2_post = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_cur, W_cur)
                if (not np.isfinite(e2_post)) or e2_post > e2_pre + 2.0:
                    print(f"    [{tag} b={b_idx:2d}] heal regressed {e2_pre:.3f}->{e2_post:.3f}; reverting", flush=True)
                    u_flat, w_cur, W_cur = u_pre, w_pre, W_pre
                    e2_post, lh2_post = e2_pre, lh2_pre
            else:
                e2_post, lh2_post = e2_pre, lh2_pre

            print(f"    [{tag} b={b_idx:2d} lock+{len(pick):2d} rem={n_rem_after:3d} wt={100*w_frac:5.2f}%] "
                  f"({time.time()-t_q:5.1f}s) pre={e2_pre:.4f} post={e2_post:.4f} mHa lam_h2={lh2_post:.2f}", flush=True)
            batch_log.append(dict(b=b_idx, locked_n=int(locked.sum()), rem=n_rem_after,
                                  pre_e2=e2_pre, post_e2=e2_post, lam_h2=lh2_post))

        assert_b0_model_all(W2_q, N, wired_slots, fg_dict, g_b56_cur, J, f"{tag}:pre-polish")
        W2_p, w_p, W_p = polish_2b_1by1_gpu(W2_q, w_cur, W_cur, wired_slots, g_b56_cur, batch_size=J, rounds=4)
        assert_b0_model_all(W2_p, N, wired_slots, fg_dict, g_b56_cur, J, f"{tag}:post-polish")
        e2_fin, lh2_fin = eval_2b_np(decode_theta_np(W2_p.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N), w_p, W_p)
        print(f"  [{tag}] Vec-Prog-Quant + Rank2-CD DONE ({time.time()-t_q:.1f}s): e2={e2_fin:.4f} mHa, lam_h2={lh2_fin:.2f}", flush=True)
        return W2_p, w_p, W_p, batch_log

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

    def cd_1body(W1, evals, h1_p, evecs, wired_slots, g_b56_cur, batch_size=5, sweeps=35):
        J = int(batch_size)
        step_col = column_steps(wired_slots, J)
        U1 = decode_theta_np(W1.astype(np.float64) * SCALE_RAD)
        # Match U1 rows to current evecs so lam_i aligns with U1[i]
        ri, ci = linear_sum_assignment(-np.abs(U1 @ evecs))
        evals_m = np.empty(N, dtype=np.float64)
        evals_m[ri] = evals[ci]
        R_mat = (U1.T * evals_m[None, :]) @ U1 - h1_p
        for sw in range(sweeps):
            moved = 0
            for i in np.argsort(-np.abs(evals_m)):
                lam_i = float(evals_m[i])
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
                for j in np.argsort(-np.abs(g_th))[:25]:
                    w0 = int(W1[i, j])
                    wb56 = int(g_b56_cur[i & 15, j % J])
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
            if moved == 0:
                break
        ri, ci = linear_sum_assignment(-np.abs(U1 @ evecs))
        mc = np.empty(N, dtype=np.float64); mc[ri] = evals[ci]
        e1 = float(np.linalg.norm((U1.T * mc[None, :]) @ U1 - h1_p)) * 1e3
        return W1, e1

    def solve_1body_v91_warmstart(W2_q, w_q, W_q, wired_slots, g_b56_cur, fg_dict, W1_init, batch_size, tag):
        """Closed-form W_rho_c match to h1_p(V91) + alternating W_rho_c L-BFGS (0 e2 change!) & 1-body CD."""
        Rt, Bt, Ct = w_q.shape
        J = int(batch_size)
        u_2b = decode_theta_np(W2_q.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
        P_np = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc_np = np.einsum("rbm,rbc->rcm", P_np, w_q)
        X_flat = X_rc_np.reshape(Rt * Ct, M_pair)
        # Closed-form linear least squares for W_rho_c matching wx_v91_pair_scaled (zero effect on e2!)
        reg = 1e-4
        w_half = (-0.5 * w_q.sum(axis=1)).ravel()
        A_m = X_flat @ X_flat.T + reg * np.eye(Rt * Ct)
        b_v = X_flat @ wx_v91_pair_scaled + reg * w_half
        W_cur = np.linalg.solve(A_m, b_v).reshape(Rt, Ct)
        h1_match_mha = float(np.linalg.norm(X_flat.T @ W_cur.ravel() - wx_v91_pair_scaled)) * 1e3

        W1 = W1_init.copy()
        st0 = eval_full_np(np.vstack([W1, W2_q]), w_q, W_cur)
        print(f"  [{tag} 1b-warmstart] lstsq ||dh1_p||={h1_match_mha:.3f} mHa -> "
              f"e1={st0['e1_mha']:.4f}, e2={st0['e2_mha']:.4f}, E_gap={st0['e_gap']:.4f}, lam_eff={st0['lam_eff']:.4f}", flush=True)

        X_rc_t = torch.from_numpy(X_rc_np).to(DEV)
        w_sum1_t = torch.from_numpy(w_q.sum(axis=1)).to(DEV)
        w_l1_t = torch.from_numpy(np.sum(np.abs(w_q), axis=1)).to(DEV)

        for rd in range(5):
            # Step A: W_rho_c-only GPU FP64 L-BFGS (100% invariant e2!)
            u_1b_t = torch.from_numpy(decode_theta_np(W1.astype(np.float64) * SCALE_RAD)).to(DEV)
            W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
            opt = torch.optim.LBFGS(
                [W64], lr=1.0, max_iter=200, max_eval=260,
                history_size=30, line_search_fn="strong_wolfe",
            )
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
                e1_sq = torch.sum(h1_res * h1_res)
                e1 = torch.sqrt(e1_sq + 1e-18)
                lam_h1 = torch.sum(torch.abs(evals_t))
                wB = W64 + w_sum1_t
                lh2_sm = 0.25 * torch.sum((w_l1_t + smooth_abs(wB, 1e-6)) ** 2)
                e_sos = ecore_minus_eta_b1 - (lam_h1 - torch.sum(evals_t)) - 0.5 * torch.sum(W64 * W64)
                e_gap = energy_upper - e_sos
                loss = (
                    250.0 * torch.relu(e1 - 0.0185) ** 2
                    + 1.0 * e1_sq
                    + 15.0 * torch.relu(3.922 - e_gap) ** 2
                    + 4e-8 * lh2_sm
                )
                loss.backward()
                lv = float(loss.item())
                if np.isfinite(lv) and lv < best_l[0]:
                    best_l[0] = lv
                    best_W[0] = W64.detach().cpu().numpy().copy()
                return loss

            try:
                opt.step(clos_W)
            except Exception as exc:
                print(f"    [1b W-opt rd={rd}] early stop: {exc}", flush=True)
            W_cur = best_W[0]
            del opt, W64, u_1b_t

            # Step B: 1-body CD on W1
            h1_p, evals, evecs = h1_from_weights(W2_q, w_q, W_cur)
            W1, e1_cd = cd_1body(W1, evals, h1_p, evecs, wired_slots, g_b56_cur, batch_size=J, sweeps=30)
            st_rd = eval_full_np(np.vstack([W1, W2_q]), w_q, W_cur)
            print(f"    [{tag} 1b-alt rd={rd}] e1={st_rd['e1_mha']:.4f}, e2={st_rd['e2_mha']:.4f}, "
                  f"E_gap={st_rd['e_gap']:.5f}, lam_eff={st_rd['lam_eff']:.5f}, lam_h2={st_rd['lam_h2']:.2f}", flush=True)
            if st_rd["e1_mha"] <= 18.8 and st_rd["e_gap"] >= 3.920:
                break

        del X_rc_t, w_sum1_t, w_l1_t
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        assert_b0_model_all(W1, 0, wired_slots, fg_dict, g_b56_cur, J, f"{tag}:W1-post-1b")
        return W1, W_cur

    def rank_report(W_all, wired_slots, batch_size, tag):
        J = int(batch_size)
        n_slots = (N - 1 + J - 1) // J
        wired = set(int(k) for k in wired_slots)
        ranks = []; bad = []
        for k in range(n_slots):
            rk = slot_rank(W_all, k, batch_size=J)
            lim = 5 * J if k in wired else 6 * J
            ranks.append(int(rk))
            if rk > lim:
                bad.append((k, int(rk), lim))
        print(f"    [{tag} J={J}] slot_rank={ranks}", flush=True)
        if bad:
            raise AssertionError(f"[{tag} J={J}] slot_rank exceeded: {bad}")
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
        best_st = [(w_np.copy(), W_np.copy())]; best_key = [1e30]; cnt = [0]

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
                perm = np.empty(N, dtype=np.int64); perm[ri] = ci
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
                300.0 * torch.relu(e1 - 0.0195) ** 2
                + 300.0 * torch.relu(e2 - 0.0195) ** 2
                + 0.05 * (e1_sq + e2_sq)
                + 15.0 * torch.relu(3.920 - e_gap) ** 2
                + 2e-8 * lh2_sm
            )
            loss.backward()
            cnt[0] += 1
            e1m, e2m = 1e3 * float(e1.item()), 1e3 * float(e2.item())
            eg = float(e_gap.item())
            key = max(0.0, e1m - 19.8) ** 2 + max(0.0, e2m - 19.8) ** 2 + 10.0 * max(0.0, 3.916 - eg) ** 2 + 1e-4 * float(lh2_sm.item())
            if np.isfinite(key) and key < best_key[0]:
                best_key[0] = key
                best_st[0] = (w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy())
            return loss

        try:
            opt.step(closure)
        except Exception as exc:
            print(f"    (w,W) GPU pull early stop: {exc}", flush=True)
        w_o, W_o = best_st[0]
        st_f = eval_full_np(W_all, w_o, W_o)
        print(f"    (w,W) GPU feasibility pull ({cnt[0]} ev): e1={st_f['e1_mha']:.4f}, e2={st_f['e2_mha']:.4f}, "
              f"lam_eff={st_f['lam_eff']:.5f}, E_gap={st_f['e_gap']:.5f}", flush=True)
        del opt, w64, W64, u_1b, P_t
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
        kmx_dir = OUT / f"kmx_{tag}_J{batch_size}"
        if kmx_dir.exists():
            shutil.rmtree(kmx_dir)
        kmx_dir.mkdir(parents=True, exist_ok=True)
        n_slots = (W_all.shape[1] + batch_size - 1) // batch_size
        slot_tof = {}
        for sk in range(n_slots):
            rk_k = slot_rank(W_all, sk, batch_size=batch_size)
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
        print(f"    total loader Toffolis (1 pass, J={batch_size}): {sum(slot_tof.values())} T", flush=True)
        return slot_tof

    def refit_passes(rep):
        after = rep.get("after") or {}
        e1 = after.get("error_1_mHa")
        e2 = after.get("error_2_mHa")
        gap = after.get("E_gap")
        return bool(rep.get("after_passes")) and e1 is not None and e2 is not None and gap is not None and (
            float(e1) <= 20.0 and float(e2) <= 20.0 and float(gap) > E_GAP_MIN
        )

    def refit_compile_verify(tag, W_all, w_init, W_init, batch_size, best_verified, tried):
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
        slot_tof = compile_loaders(W_all, stage, tag, batch_size=batch_size)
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
            tried.append(dict(tag=tag, batch_size=batch_size, status="refit_fail", error=str(exc), pre=st_pre, slot_tof=slot_tof))
            save_summary()
            return best_verified, False
        (OUT / f"refit_{tag}_B.json").write_text(json.dumps(rep_b, indent=2, default=str))
        print(f"  [{tag}] arm=B after: {json.dumps(rep_b.get('after'), default=str)} passes={refit_passes(rep_b)}", flush=True)
        if not refit_passes(rep_b):
            tried.append(dict(tag=tag, batch_size=batch_size, status="gate_fail", arm="B", after=rep_b.get("after"), pre=st_pre, slot_tof=slot_tof))
            save_summary()
            return best_verified, False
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
        cand_dir = final_dir
        print(f"  [{tag}] Running UNMODIFIED official dfthcsos.verify.verify on {cand_dir}", flush=True)
        try:
            vres = official_verify(cand_dir)
        except Exception as exc:
            print(f"  *** OFFICIAL VERIFY [{tag}] FAILED: {exc} ***", flush=True)
            traceback.print_exc()
            tried.append(dict(tag=tag, batch_size=batch_size, status="verify_fail", error=str(exc), slot_tof=slot_tof,
                              refit_after=rep_final.get("after")))
            save_summary()
            return best_verified, False
        (OUT / f"official_{tag}.json").write_text(json.dumps(vres, indent=2, default=str))
        score = vres.get("score")
        delta = None if score is None else float(score) - V91_SCORE
        print("  OFFICIAL JSON:", json.dumps(vres, default=str), flush=True)
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={vres.get('status')} score={score} "
              f"delta={delta} lambda_eff={vres.get('lambda_eff')} "
              f"toffoli_count={vres.get('toffoli_count')} num_qubits={vres.get('num_qubits')} "
              f"metrics={json.dumps(vres.get('metrics'), default=str)} ***", flush=True)
        tried.append(dict(
            tag=tag, shape=[Rt, Bt, Ct], batch_size=batch_size, slot_tof=slot_tof, status=vres.get("status"),
            score=score, delta_vs_249036178_11=delta,
            toffoli_count=vres.get("toffoli_count"), num_qubits=vres.get("num_qubits"),
            lambda_eff=vres.get("lambda_eff"), metrics=vres.get("metrics"),
            resources=vres.get("resources"),
        ))
        passed = (vres.get("status") == "PASS" and score is not None)
        if passed:
            # Also archive each verified PASS dir if it beats V91
            if float(score) < V91_SCORE:
                vdir = OUT / f"pass_{tag}"
                if vdir.exists():
                    shutil.rmtree(vdir)
                shutil.copytree(cand_dir, vdir)
            if best_verified is None or float(score) < float(best_verified["score"]):
                best_verified = dict(tag=tag, shape=[Rt, Bt, Ct], batch_size=batch_size, slot_tof=slot_tof, **vres)
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(cand_dir, bdir)
                print(f"  [{tag}] NEW BEST VERIFIED SCORE {float(score):,.2f} copied to {bdir}", flush=True)
        save_summary()
        return best_verified, passed

    def locate_npz(fname):
        hits = [h for h in glob.glob("/kaggle/input/**/" + fname, recursive=True) if os.path.isfile(h)]
        local = OUT / fname
        if local.is_file():
            hits.append(str(local))
        if not hits:
            return None
        hits.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return Path(hits[0])

    def load_cont(path, Rt, Bt, Ct):
        z = np.load(path)
        u = np.ascontiguousarray(z["u_2b"], dtype=np.float64)
        w = np.ascontiguousarray(z["w"], dtype=np.float64)
        W = np.ascontiguousarray(z["W"], dtype=np.float64)
        if u.shape != (Rt, Bt, N) or w.shape != (Rt, Bt, Ct) or W.shape != (Rt, Ct):
            raise ValueError(f"shape mismatch in {path}: u{u.shape} w{w.shape} W{W.shape}")
        u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        return u, w, W

    def resolve_alpha(spec, e2):
        if spec[0] == "c":
            return float(spec[1])
        return float(spec[2] if e2 > spec[1] else spec[3])

    MISSIONS = [
        dict(
            name="S1_R9_B111_C46", Rt=9, Bt=111, Ct=46,
            ckpt="S1_R9_B111_C46_v2_cont.npz", out="S1_R9_B111_C46_v3_cont.npz",
            cont_blocks=[], fp64_evals=0,
            modes=[
                ("unwired_q7", set(), 5, False),
                ("v91_10_b0", V91_WIRED_10, 5, False),
                ("all14_b0", set(range(1, 15)), 5, False),
                ("all11_b0_J6", set(range(1, 12)), 6, False),
                ("unwired_J6", set(), 6, True),  # fallback only if all11_b0_J6 didn't pass
            ],
            note="v2 ALREADY 18.2531 mHa lam_h2=223.18 H=68",
        ),
        dict(
            name="S2_R9_B105_C46", Rt=9, Bt=105, Ct=46,
            ckpt="S2_R9_B105_C46_v2_cont.npz", out="S2_R9_B105_C46_v3_cont.npz",
            cont_blocks=[
                (("c", 0.0), 10000),
                (("gt", 19.2, 0.0, 6e-8), 10000),
            ],
            fp64_evals=700,
            modes=[
                ("unwired_q7", set(), 5, False),
                ("v91_10_b0", V91_WIRED_10, 5, False),
                ("all14_b0", set(range(1, 15)), 5, False),
                ("all11_b0_J6", set(range(1, 12)), 6, False),
                ("unwired_J6", set(), 6, True),
            ],
            note="v2 20.479 mHa SEL=10 H=64",
        ),
        dict(
            name="S6_R12_B95_C36", Rt=12, Bt=95, Ct=36,
            ckpt="S6_R12_B95_C36_v2_cont.npz", out="S6_R12_B95_C36_v3_cont.npz",
            cont_blocks=[
                (("c", 3.0e-7), 10000),
                (("c", 1.5e-7), 10000),
                (("gt", 19.2, 5.0e-8, 1.5e-7), 6000),
            ],
            fp64_evals=700,
            modes=[
                ("unwired_q7", set(), 5, False),
                ("v91_10_b0", V91_WIRED_10, 5, False),
                ("all14_b0", set(range(1, 15)), 5, False),
            ],
            note="v2 19.162 mHa lam_h2=624 -> crush lam_h2",
        ),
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
        print(f"\n================ {sname} (A={A}, H={H}, sel={sel}, RB={Rt*Bt}, RC={Rt*Ct}, {spec['note']}) ================", flush=True)
        rec = dict(name=sname, shape=[Rt, Bt, Ct], A=A, H=H, sel=sel, note=spec["note"])
        try:
            p_in = locate_npz(spec["ckpt"])
            if p_in is None:
                raise FileNotFoundError(f"checkpoint {spec['ckpt']} not found")
            u_c, w_c, W_c = load_cont(p_in, Rt, Bt, Ct)
            e2_c, lh2_c = eval_2b_np(u_c, w_c, W_c)
            print(f"  [{sname}] loaded {p_in}: e2={e2_c:.4f} mHa, lam_h2={lh2_c:.2f}", flush=True)
            blocks = []
            alpha_last = 0.0
            for bi, (asp, n_ev) in enumerate(spec["cont_blocks"]):
                alpha_last = resolve_alpha(asp, e2_c)
                u_c, w_c, W_c, e2_c, lh2_c, ev_done = run_lbfgs_phase(
                    u_c, w_c, W_c, alpha_last, n_ev, False, f"{sname} FP32[{bi}] a={alpha_last:.2e}",
                )
                blocks.append(dict(kind="fp32", alpha=alpha_last, evals=ev_done, e2=e2_c, lam_h2=lh2_c))
            if spec["fp64_evals"] > 0:
                u_c, w_c, W_c, e2_c, lh2_c, ev_done = run_lbfgs_phase(
                    u_c, w_c, W_c, alpha_last, spec["fp64_evals"], True, f"{sname} FP64 a={alpha_last:.2e}",
                )
                blocks.append(dict(kind="fp64", alpha=alpha_last, evals=ev_done, e2=e2_c, lam_h2=lh2_c))
            if blocks:
                np.savez_compressed(
                    OUT / spec["out"], u_2b=u_c, w=w_c, W=W_c,
                    e2_mha=np.float64(e2_c), lam_h2=np.float64(lh2_c),
                )
                print(f"  [{sname}] saved {spec['out']}: e2={e2_c:.4f} mHa, lam_h2={lh2_c:.2f}", flush=True)
            rec.update(cont_e2=e2_c, cont_lam_h2=lh2_c, blocks=blocks)
            mission_log.append(rec)
            save_summary()

            if not np.isfinite(e2_c) or e2_c > 20.8:
                print(f"  [{sname}] cont e2={e2_c:.3f} mHa > 20.8; skipping quantization.", flush=True)
                tried.append(dict(tag=sname, status="cont_high", cont_e2=e2_c, cont_lam_h2=lh2_c))
                save_summary()
                continue

            j6_passed = False
            for mode_name, wired, J_mode, is_j6_fallback in spec["modes"]:
                if is_j6_fallback and j6_passed:
                    print(f"  [{sname}_{mode_name}] skipping J=6 fallback (all11_b0_J6 already passed!)", flush=True)
                    continue
                tag = f"{sname}_{mode_name}"
                print(f"\n---------- {tag} (J={J_mode}, wired={sorted(wired)}) ----------", flush=True)
                try:
                    g_b56_cur, fg_dict, W1_init = build_b0_model_and_W1(H, wired, batch_size=J_mode)
                    W2, w_q, W_q, batch_log = progressive_vec_quantize_2b_gpu(
                        u_c, w_c, W_c, wired, g_b56_cur, fg_dict, J_mode, tag,
                    )
                    W1, W_q = solve_1body_v91_warmstart(
                        W2, w_q, W_q, wired, g_b56_cur, fg_dict, W1_init, J_mode, tag,
                    )
                    W_all = np.vstack([W1, W2])
                    assert_b0_model_all(W_all, 0, wired, fg_dict, g_b56_cur, J_mode, f"{tag}:W_all")
                    ranks = rank_report(W_all, wired, J_mode, tag)
                    w_f, W_f, st_f = pull_wW_feasible_gpu(W_all, w_q, W_q, max_iter=350)
                    np.savez_compressed(
                        OUT / f"cand_{tag}.npz",
                        angle_words=W_all, w=w_f, W=W_f,
                        e1_mha=np.float64(st_f["e1_mha"]), e2_mha=np.float64(st_f["e2_mha"]),
                        lam_eff=np.float64(st_f["lam_eff"]),
                    )
                    tried.append(dict(tag=tag, batch_size=J_mode, status="pulled", ranks=ranks, pull=st_f))
                    save_summary()
                    print(f"  [{tag}] pull e1={st_f['e1_mha']:.4f} e2={st_f['e2_mha']:.4f} mHa E_gap={st_f['e_gap']:.5f}", flush=True)
                    if st_f["e2_mha"] <= 20.50 and st_f["e1_mha"] <= 20.50:
                        best_verified, passed_now = refit_compile_verify(
                            tag, W_all, w_f, W_f, J_mode, best_verified, tried,
                        )
                        if J_mode == 6 and passed_now:
                            j6_passed = True
                    else:
                        print(f"  [{tag}] pull above 20.50 mHa; not refitting.", flush=True)
                        save_summary()
                except Exception as exc:
                    print(f"  [{tag}] candidate failed: {exc}", flush=True)
                    traceback.print_exc()
                    tried.append(dict(tag=tag, batch_size=J_mode, status="candidate_error", error=str(exc)))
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

    kdir = EXP / "kaggle_ccjjllt_gpu_turbo_v3"
    kdir.mkdir(parents=True, exist_ok=True)
    kernel_path = kdir / "run_gpu_turbo_v3.py"
    kernel_path.write_text(b64 + "\n" + KERNEL_BODY)
    meta = {
        "id": "ccjjllt/qcc-chem-gpu-turbo-v3-20261201",
        "title": "qcc-chem-gpu-turbo-v3-20261201",
        "code_file": "run_gpu_turbo_v3.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "kernel_sources": [
            "ccjjllt/qcc-chem-gpu-turbo-v2-20261201",
        ],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    py_compile.compile(str(kernel_path), doraise=True)
    print(f"Wrote {kernel_path} ({kernel_path.stat().st_size:,} bytes)")
    print(f"Wrote {kdir / 'kernel-metadata.json'}")


if __name__ == "__main__":
    main()

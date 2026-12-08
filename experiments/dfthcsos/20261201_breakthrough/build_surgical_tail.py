#!/usr/bin/env python3
"""Build Kaggle CPU kernel for ULTRA-FAST, ZERO-b0-CHANGE Surgical Tail Wiring on V91!

Zero b0 changes on ANY slot! Reuses 12-14 of V91's exact angle_k_*.kmb loaders byte-for-byte!
Targets (all using exact C^infty cosine homotopy for b1/b2 + verified mu^perp 68-cache [5,5] h8_standalone.py):
  1. T1a_k14_rk20  (k=0..13 frozen! k=14: 23 -> 20, ~201 T vs 205 T = -4 T/pass = -8 T)
  2. T1b_k14_rk19  (k=0..13 frozen! k=14: 23 -> 19, ~195 T vs 205 T = -10 T/pass = -20 T)
  3. T1c_k14_rk18  (k=0..13 frozen! k=14: 23 -> 18, ~189 T vs 205 T = -16 T/pass = -32 T)
  4. T1d_k14_rk16  (k=0..13 frozen! k=14: 23 -> 16 [2 Stage-A groups!], ~175 T vs 205 T = -30 T/pass = -60 T!)
  5. T2a_k12_14_rk20_20_19 (k=0..11 frozen! ZERO b0 change! k=12,13,14: 24,23,23 (620 T) -> 20,20,19 (~597 T, -23 T/pass = -46 T!))
  6. T2b_k12_14_rk20_19_18 (k=0..11 frozen! ZERO b0 change! k=12,13,14: 24,23,23 (620 T) -> 20,19,18 (~585 T, -35 T/pass = -70 T!))
"""
import base64, gzip, json
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
TOOLS = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools")
KDIR = EXP / "kaggle_surgical_tail"
KDIR.mkdir(parents=True, exist_ok=True)

def pack(p: Path) -> str:
    return base64.b64encode(gzip.compress(p.read_bytes(), compresslevel=9)).decode("ascii")

b64_refit = pack(TOOLS / "dfthc_refit" / "dfthc_refit.py")
b64_gauge = pack(TOOLS / "dfthc_refit" / "gauge.py")
b64_h8 = pack(EXP / "h8_standalone.py")

BODY = r'''
import base64, gzip, json, os, shutil, sys, time, zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

torch.set_num_threads(4)

def main():
    t0 = time.time()
    OUT = Path("/kaggle/working")
    TOOLS_DIR = OUT / "tools"
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    (TOOLS_DIR / "dfthc_refit.py").write_bytes(gzip.decompress(base64.b64decode(B64_REFIT)))
    (TOOLS_DIR / "gauge.py").write_bytes(gzip.decompress(base64.b64decode(B64_GAUGE)))
    (TOOLS_DIR / "h8_standalone.py").write_bytes(gzip.decompress(base64.b64decode(B64_H8)))
    sys.path.insert(0, str(TOOLS_DIR))

    VERIF_DIR = Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/verifiers")
    if not VERIF_DIR.exists():
        VERIF_DIR = Path("/kaggle/input/google-verifiable-quantum-circuit-compilation/verifiers")
    sys.path.insert(0, str(VERIF_DIR))

    import kickmix
    import dfthc_refit as dr
    import h8_standalone as H8
    from dfthcsos.verify import load_inputs, verify as official_verify

    SUB_ZIP = Path("/kaggle/input/vqcc-33-40-sota-deferred-phase-repair/submission.zip")
    if not SUB_ZIP.exists():
        SUB_ZIP = Path("/kaggle/input/notebooks/b05204047elias/vqcc-33-40-sota-deferred-phase-repair/submission.zip")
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
    R, B, C = w64_v91.shape
    N = 76; NVEC = N + R * B; N2 = R * B; H = (NVEC + 15) // 16
    SCALE_RAD = np.pi / 64.0
    g_b56 = (((W_v91[:16, :5] >> 5) ^ (W_v91[:16, :5] >> 6)) & 1).copy()
    V91_SLOT_T = [245, 240, 213, 212, 212, 240, 213, 240, 205, 212, 212, 240, 209, 206, 205]

    pair_rows, pair_cols = np.triu_indices(N)
    M_pair = len(pair_rows)
    pair_scale_64 = np.where(pair_rows == pair_cols, 1.0, np.sqrt(2.0)).astype(np.float64)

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

    T_t64 = torch.from_numpy(T_64)
    h1_base_t64 = torch.from_numpy(h1_base_64)
    pr_t = torch.from_numpy(pair_rows.astype(np.int64))
    pc_t = torch.from_numpy(pair_cols.astype(np.int64))
    ps_t64 = torch.from_numpy(pair_scale_64)
    inv_ps_t64 = 1.0 / ps_t64

    INT_TH = np.arange(128, dtype=np.float64) * SCALE_RAD
    INT_B0 = np.arange(128) & 1
    INT_B1 = (np.arange(128) >> 1) & 1
    INT_B2 = (np.arange(128) >> 2) & 1
    INT_B56 = ((np.arange(128) >> 5) ^ (np.arange(128) >> 6)) & 1
    VALID_B012 = {(b56, b0, b1, b2): np.where((INT_B56 == b56) & (INT_B0 == b0) & (INT_B1 == b1) & (INT_B2 == b2))[0]
                  for b56 in (0, 1) for b0 in (0, 1) for b1 in (0, 1) for b2 in (0, 1)}
    PAR_MASKS = [0b00011, 0b00110, 0b01100, 0b11000]  # 4 independent weight-2 parities

    def decode_theta_np(theta_np):
        v = np.zeros((theta_np.shape[0], N), dtype=np.float64); v[:, 0] = 1.0
        cs = np.cos(theta_np); sn = np.sin(theta_np)
        for j, (p, c) in enumerate(edges_list):
            vp = v[:, p].copy(); vc = v[:, c].copy()
            v[:, p] = cs[:, j] * vp - sn[:, j] * vc
            v[:, c] = sn[:, j] * vp + cs[:, j] * vc
        return v

    def decode_theta_from_prefix(th_free, start_edge, v_pre_cols):
        cols = list(v_pre_cols)
        cs = torch.cos(th_free); sn = torch.sin(th_free)
        for idx_j, j in enumerate(range(start_edge, 75)):
            p, c = edges_list[j]
            vp = cols[p]; vc = cols[c]
            cj = cs[:, idx_j]; sj = sn[:, idx_j]
            cols[p] = cj * vp - sj * vc
            cols[c] = sj * vp + cj * vc
        return torch.stack(cols, dim=1)

    def eval_2b_np(u_2b, w64, W64):
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w64)
        Xf = X_rc.reshape(R * C, M_pair)
        e2 = float(np.linalg.norm(Xf.T @ Xf - T_64))
        wB = W64 + w64.sum(axis=1)
        lam_h2 = float(0.25 * np.sum((np.sum(np.abs(w64), axis=1) + np.abs(wB)) ** 2))
        return 1e3 * e2, lam_h2

    def eval_full_np(W_words, w64, W64):
        u_all = decode_theta_np(W_words.astype(np.float64) * SCALE_RAD)
        u_1b, u_2b = u_all[:N], u_all[N:].reshape(R, B, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w64)
        Xf = X_rc.reshape(R * C, M_pair)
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
        return dict(e1_mha=1e3*e1, e2_mha=1e3*e2, lam_eff=lam_eff, Lam=Lam, lam_h2=lam_h2, e_gap=e_gap)

    def slot_rank(words_np, k):
        addr = np.arange(words_np.shape[0], dtype=np.int64)
        prev = words_np[:, 5*(k-1):5*k] if k > 0 else np.zeros((words_np.shape[0], 5), dtype=np.int64)
        delta = words_np[:, 5*k:5*k+5] ^ prev
        bits = ((delta[:, :, None] >> np.arange(7)) & 1).astype(np.uint8)
        mb = (bits ^ bits[addr & ~15] ^ bits[addr & 15] ^ bits[0]).reshape(words_np.shape[0], 35)
        piv = {}
        for c in range(35):
            v = int.from_bytes(np.packbits(mb[:, c]).tobytes(), "big")
            while v and v.bit_length() in piv: v ^= piv[v.bit_length()]
            if v: piv[v.bit_length()] = v
        return len(piv)

    def fit_bank_low(arr_01):
        """Given binary (NVEC,) vector, find optimal g0[16] ^ f0[H] minimizing Hamming mismatches (weighted on 2-body)."""
        addrs = np.arange(NVEC, dtype=np.int64); lows = addrs & 15; banks = addrs >> 4
        g0 = arr_01[:16].copy(); f0 = np.zeros(H, dtype=np.int64)
        for _ in range(4):
            for b in range(H):
                idx = np.where(banks == b)[0]
                f0[b] = 1 if (arr_01[idx] != (g0[lows[idx]] ^ 1)).sum() < (arr_01[idx] != g0[lows[idx]]).sum() else 0
            for l in range(16):
                idx = np.where(lows == l)[0]
                g0[l] = 1 if (arr_01[idx] != (f0[banks[idx]] ^ 1)).sum() < (arr_01[idx] != f0[banks[idx]]).sum() else 0
        return g0[lows] ^ f0[banks]

    def run_tail_surgery(tag, freeze_lt, target_rks, freeze_1b=False):
        """
        Zero-b0-change surgical bit-plane reduction for slots k in freeze_lt..14!
        target_rks: dict {k: rk_target} with rk_target in 16..22!
          - Every slot k >= freeze_lt keeps V91's EXACT b0 (zero b0 change!).
          - For rk_target <= 20: ALL 5 b1 bits of delta_k are pinned to bank+low (drops 5 b1 bits -> 20!),
            AND (20 - rk_target) in 0..4 b2 parities are enforced on delta_k!
          - For rk_target in 21..24: (25 - rk_target) b1 parities are enforced on delta_k!
        """
        print(f"\n================ {tag}: freeze_lt={freeze_lt}, target_rks={target_rks}, freeze_1b={freeze_1b} ================", flush=True)
        # V91's exact b0 is preserved IDENTICALLY on all slots!
        b0_v91 = W_v91 & 1
        # Build static b1 & b2 targets!
        # Notice: if k >= freeze_lt has rk <= 20, we pin b1(w[k]) = b1(w[k-1]) ^ f1 ^ g1.
        # Since k=freeze_lt-1 is FROZEN, chaining from k=freeze_lt-1 forward gives exact static b1_target[a, 5*k+s]!
        b1_pinned = np.zeros(15, dtype=bool)
        b1_target = (W_v91 >> 1) & 1  # start with V91's b1 (exact on k < freeze_lt!)
        par_b1 = {}  # (k, pm) -> (NVEC,)
        par_b2 = {}  # (k, pm) -> (NVEC,)
        for k in range(freeze_lt, 15):
            rk_t = target_rks[k]
            if rk_t <= 20:
                b1_pinned[k] = True
                # Pin b1(w[k]) = b1_target[k-1] ^ fit_bank_low(b1_v91[k] ^ b1_target[k-1])!
                prev_b1 = b1_target[:, 5*(k-1):5*k]
                cur_b1 = (W_v91[:, 5*k:5*k+5] >> 1) & 1
                diff_b1 = cur_b1 ^ prev_b1
                for s in range(5):
                    t_d1 = fit_bank_low(diff_b1[:, s])
                    b1_target[:, 5*k+s] = prev_b1[:, s] ^ t_d1
                n_b2 = 20 - rk_t  # 0..4 b2 parities!
                d2 = ((W_v91[:, 5*k:5*k+5] ^ W_v91[:, 5*(k-1):5*k]) >> 2) & 1
                for mi in range(n_b2):
                    pm = PAR_MASKS[mi]
                    pv = np.zeros(NVEC, dtype=np.int64)
                    for s in range(5):
                        if (pm >> s) & 1: pv ^= d2[:, s]
                    par_b2[(k, pm)] = fit_bank_low(pv)
            else:
                n_b1 = 25 - rk_t  # 1..4 b1 parities!
                d1 = ((W_v91[:, 5*k:5*k+5] ^ W_v91[:, 5*(k-1):5*k]) >> 1) & 1
                for mi in range(n_b1):
                    pm = PAR_MASKS[mi]
                    pv = np.zeros(NVEC, dtype=np.int64)
                    for s in range(5):
                        if (pm >> s) & 1: pv ^= d1[:, s]
                    par_b1[(k, pm)] = fit_bank_low(pv)

        # Build exact C^infty cosine homotopy on 2-body rows for k >= freeze_lt!
        start_edge = 5 * freeze_lt
        lows2 = np.arange(N, NVEC) & 15
        want_b56_2 = np.tile(g_b56[lows2], (1, 15))
        th_init_2 = W_v91[N:].astype(np.float64) * SCALE_RAD
        center_2 = np.where(want_b56_2 == 0, 0.0, np.pi)
        th_init_2 = center_2 + ((th_init_2 - center_2 + np.pi) % (2.0 * np.pi) - np.pi)
        half_lim = 32.05 * SCALE_RAD

        v_pre = np.zeros((N2, N), dtype=np.float64); v_pre[:, 0] = 1.0
        for j in range(start_edge):
            p, c = edges_list[j]
            cs = np.cos(th_init_2[:, j]); sn = np.sin(th_init_2[:, j])
            vp = v_pre[:, p].copy(); vc = v_pre[:, c].copy()
            v_pre[:, p] = cs * vp - sn * vc; v_pre[:, c] = sn * vp + cs * vc
        v_pre_cols = [torch.from_numpy(v_pre[:, i].copy()) for i in range(N)]

        center_free_t = torch.from_numpy(center_2[:, start_edge:].copy())
        th_pref_t = torch.from_numpy(th_init_2[:, :start_edge].copy())

        # Base lattice frequency & offset per angle j in start_edge..74:
        #   - If b1_pinned[k]: freq = 32 (step=4!), offset = (b0 + 2*b1_target) * pi/64!
        #   - Else:            freq = 64 (step=2!), offset = b0 * pi/64!
        freq_lat = np.array([32.0 if b1_pinned[j // 5] else 64.0 for j in range(75)], dtype=np.float64)
        off_lat = np.zeros((N2, 75), dtype=np.float64)
        for j in range(75):
            if b1_pinned[j // 5]:
                off_lat[:, j] = (b0_v91[N:, j] + 2 * b1_target[N:, j]).astype(np.float64) * SCALE_RAD
            else:
                off_lat[:, j] = b0_v91[N:, j].astype(np.float64) * SCALE_RAD
        freq_free_t = torch.from_numpy(freq_lat[None, start_edge:].copy())
        off_free_t = torch.from_numpy(off_lat[:, start_edge:].copy())
        b0_off_all_t = torch.from_numpy(b0_v91[N:].astype(np.float64) * SCALE_RAD)
        b01_off_all_t = torch.from_numpy((b0_v91[N:] + 2 * b1_target[N:]).astype(np.float64) * SCALE_RAD)

        b1_specs_t = [(k, [s for s in range(5) if (pm >> s) & 1], torch.from_numpy(np.where(pv[N:] == 0, 1.0, -1.0)))
                      for (k, pm), pv in par_b1.items()]
        b2_specs_t = [(k, [s for s in range(5) if (pm >> s) & 1], torch.from_numpy(np.where(pv[N:] == 0, 1.0, -1.0)))
                      for (k, pm), pv in par_b2.items()]

        def snap_tail(th_full_all):
            addrs = np.arange(NVEC, dtype=np.int64); lows = addrs & 15
            W_out = W_v91.copy()
            r_start = N if freeze_1b else 0
            for k in range(freeze_lt, 15):
                th_k = th_full_all[r_start:, 5*k:5*k+5]
                want_b56 = g_b56[lows[r_start:]]
                want_b0 = b0_v91[r_start:, 5*k:5*k+5]
                nr = NVEC - r_start
                if b1_pinned[k]:
                    want_b1 = b1_target[r_start:, 5*k:5*k+5]
                    pms2 = [pm for (kk, pm) in par_b2 if kk == k]
                    cost_b2 = np.zeros((nr, 5, 2), dtype=np.float64)
                    wopt_b2 = np.zeros((nr, 5, 2), dtype=np.int64)
                    for s in range(5):
                        for b2v in (0, 1):
                            for k56 in (0, 1):
                                for k0 in (0, 1):
                                    for k1 in (0, 1):
                                        idx = np.where((want_b56[:, s] == k56) & (want_b0[:, s] == k0) & (want_b1[:, s] == k1))[0]
                                        if not len(idx): continue
                                        ci = VALID_B012[(k56, k0, k1, b2v)]
                                        err = 1.0 - np.cos(th_k[idx, s][:, None] - INT_TH[ci][None, :])
                                        bi = np.argmin(err, axis=1)
                                        cost_b2[idx, s, b2v] = err[np.arange(len(idx)), bi]
                                        wopt_b2[idx, s, b2v] = ci[bi]
                    if not pms2:
                        bm = np.argmin(cost_b2, axis=2)
                        for s in range(5): W_out[r_start:, 5*k+s] = wopt_b2[np.arange(nr), s, bm[:, s]]
                    else:
                        prev_b2 = (W_out[r_start:, 5*(k-1):5*k] >> 2) & 1
                        want_sy = np.zeros(nr, dtype=np.int64)
                        for pi, pm in enumerate(pms2):
                            pv = par_b2[(k, pm)][r_start:].copy()
                            for s in range(5):
                                if (pm >> s) & 1: pv ^= prev_b2[:, s]
                            want_sy |= pv << pi
                        syn_of_m = np.array([sum(((bin(m & pm).count("1") & 1) << pi) for pi, pm in enumerate(pms2)) for m in range(32)], dtype=np.int64)
                        c_m = np.zeros((nr, 32), dtype=np.float64)
                        for m in range(32):
                            vc = np.zeros(nr)
                            for s in range(5): vc += cost_b2[:, s, (m >> s) & 1]
                            c_m[:, m] = vc
                        best_m = np.zeros(nr, dtype=np.int64)
                        for sy in range(1 << len(pms2)):
                            rs = np.where(want_sy == sy)[0]
                            if not len(rs): continue
                            ms = np.where(syn_of_m == sy)[0]
                            best_m[rs] = ms[np.argmin(c_m[rs][:, ms], axis=1)]
                        for s in range(5): W_out[r_start:, 5*k+s] = wopt_b2[np.arange(nr), s, (best_m >> s) & 1]
                else:
                    pms1 = [pm for (kk, pm) in par_b1 if kk == k]
                    cost_b1 = np.zeros((nr, 5, 2), dtype=np.float64)
                    wopt_b1 = np.zeros((nr, 5, 2), dtype=np.int64)
                    for s in range(5):
                        for b1v in (0, 1):
                            for k56 in (0, 1):
                                for k0 in (0, 1):
                                    idx = np.where((want_b56[:, s] == k56) & (want_b0[:, s] == k0))[0]
                                    if not len(idx): continue
                                    ci = np.concatenate([VALID_B012[(k56, k0, b1v, 0)], VALID_B012[(k56, k0, b1v, 1)]])
                                    err = 1.0 - np.cos(th_k[idx, s][:, None] - INT_TH[ci][None, :])
                                    bi = np.argmin(err, axis=1)
                                    cost_b1[idx, s, b1v] = err[np.arange(len(idx)), bi]
                                    wopt_b1[idx, s, b1v] = ci[bi]
                    prev_b1 = (W_out[r_start:, 5*(k-1):5*k] >> 1) & 1
                    want_sy = np.zeros(nr, dtype=np.int64)
                    for pi, pm in enumerate(pms1):
                        pv = par_b1[(k, pm)][r_start:].copy()
                        for s in range(5):
                            if (pm >> s) & 1: pv ^= prev_b1[:, s]
                        want_sy |= pv << pi
                    syn_of_m = np.array([sum(((bin(m & pm).count("1") & 1) << pi) for pi, pm in enumerate(pms1)) for m in range(32)], dtype=np.int64)
                    c_m = np.zeros((nr, 32), dtype=np.float64)
                    for m in range(32):
                        vc = np.zeros(nr)
                        for s in range(5): vc += cost_b1[:, s, (m >> s) & 1]
                        c_m[:, m] = vc
                    best_m = np.zeros(nr, dtype=np.int64)
                    for sy in range(1 << len(pms1)):
                        rs = np.where(want_sy == sy)[0]
                        if not len(rs): continue
                        ms = np.where(syn_of_m == sy)[0]
                        best_m[rs] = ms[np.argmin(c_m[rs][:, ms], axis=1)]
                    for s in range(5): W_out[r_start:, 5*k+s] = wopt_b1[np.arange(nr), s, (best_m >> s) & 1]
            return W_out

        # Homotopy ramp! (Fast because only 5..15 Givens edges!)
        GAMS = [1e-8, 5e-8, 2e-7, 1e-6, 5e-6, 2e-5, 1e-4, 5e-4, 2e-3]
        th_cur = th_init_2[:, start_edge:].copy()
        w_cur = w64_v91.copy()
        W_cur = W64_v91.copy()
        best_snap = (1e30, None, None, None)

        for gam in GAMS:
            t_g = time.time()
            th_p = torch.nn.Parameter(torch.from_numpy(th_cur.copy()))
            w_p = torch.nn.Parameter(torch.from_numpy(w_cur.copy()))
            W_p = torch.nn.Parameter(torch.from_numpy(W_cur.copy()))
            opt = torch.optim.LBFGS([th_p, w_p, W_p], lr=1.0, max_iter=100, max_eval=150,
                                    history_size=25, line_search_fn="strong_wolfe")
            b_loss = [1e30]; b_st = [(th_cur.copy(), w_cur.copy(), W_cur.copy())]; cnt = [0]
            def closure():
                opt.zero_grad()
                u_2b = decode_theta_from_prefix(th_p, start_edge, v_pre_cols).reshape(R, B, N)
                P = (u_2b[:, :, pr_t] * u_2b[:, :, pc_t]) * ps_t64[None, None, :]
                X_rc = torch.einsum("rbm,rbc->rcm", P, w_p)
                Xf = X_rc.reshape(R * C, M_pair)
                S_res = Xf.T @ Xf - T_t64
                e2_sq = torch.sum(S_res * S_res)

                wB = W_p + torch.sum(w_p, dim=1)
                lam_h2 = 0.25 * torch.sum((torch.sum(torch.abs(w_p), dim=1) + torch.abs(wB)) ** 2)
                b56_pen = 1e-3 * torch.sum(torch.relu(torch.abs(th_p - center_free_t) - half_lim) ** 2)

                p_lat = torch.sum(1.0 - torch.cos(freq_free_t * (th_p - off_free_t)))
                p_par = torch.tensor(0.0, dtype=torch.float64)
                if b1_specs_t or b2_specs_t:
                    th_all_2 = torch.cat([th_pref_t, th_p], dim=1)
                    if b1_specs_t:
                        c32 = torch.cos(32.0 * (th_all_2 - b0_off_all_t))
                        for k_i, s_list, sgn_t in b1_specs_t:
                            pc = torch.ones(N2, dtype=torch.float64)
                            for s in s_list: pc = pc * c32[:, 5*k_i + s] * c32[:, 5*(k_i - 1) + s]
                            p_par = p_par + torch.sum(1.0 - sgn_t * pc)
                    if b2_specs_t:
                        c16 = torch.cos(16.0 * (th_all_2 - b01_off_all_t))
                        for k_i, s_list, sgn_t in b2_specs_t:
                            pc = torch.ones(N2, dtype=torch.float64)
                            for s in s_list: pc = pc * c16[:, 5*k_i + s] * c16[:, 5*(k_i - 1) + s]
                            p_par = p_par + torch.sum(1.0 - sgn_t * pc)

                loss = e2_sq + gam * (p_lat + 0.7 * p_par) + b56_pen + 2e-7 * torch.relu(lam_h2 - 270.0) ** 2
                loss.backward()
                cnt[0] += 1
                lv = float(loss.item())
                if lv < b_loss[0]:
                    b_loss[0] = lv
                    b_st[0] = (th_p.detach().numpy().copy(), w_p.detach().numpy().copy(), W_p.detach().numpy().copy())
                return loss
            opt.step(closure)
            th_cur, w_cur, W_cur = b_st[0]
            th_full2 = np.hstack([th_init_2[:, :start_edge], th_cur])
            e2_c, lh2_c = eval_2b_np(decode_theta_np(th_full2).reshape(R, B, N), w_cur, W_cur)
            W_sn = snap_tail(np.vstack([W_v91[:N].astype(np.float64) * SCALE_RAD, th_full2]))
            e2_sn, _ = eval_2b_np(decode_theta_np(W_sn[N:].astype(np.float64) * SCALE_RAD).reshape(R, B, N), w_cur, W_cur)
            lat_err = float(np.mean(1.0 - np.cos(freq_lat[None, start_edge:] * (th_cur - off_lat[:, start_edge:]))))
            print(f"    [{tag}] gam={gam:7.1e} ({cnt[0]:3d} ev, {time.time()-t_g:4.1f}s): cont_e2={e2_c:.3f}, "
                  f"SNAP_e2={e2_sn:.3f} mHa, lat_err={lat_err:.4f}, lam_h2={lh2_c:.2f}", flush=True)
            if e2_sn < best_snap[0]:
                best_snap = (e2_sn, W_sn.copy(), w_cur.copy(), W_cur.copy())
            if e2_sn < 19.3:
                break

        e2_bs, W_all, w_b, W_b = best_snap
        rks = [slot_rank(W_all, k) for k in range(15)]
        print(f"  [{tag}] BEST SNAPPED 2-body e2={e2_bs:.4f} mHa, slot ranks={rks}", flush=True)
        return W_all, w_b, W_b, rks, e2_bs

    def pull_wW_feasible_fp64(W_all, w_np, W_np, max_iter=300):
        u_all = decode_theta_np(W_all.astype(np.float64) * SCALE_RAD)
        u_1b = torch.from_numpy(u_all[:N].copy())
        u_2b = u_all[N:].reshape(R, B, N)
        P_t = torch.from_numpy((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :])
        w64 = torch.nn.Parameter(torch.from_numpy(w_np.copy()))
        W64 = torch.nn.Parameter(torch.from_numpy(W_np.copy()))
        opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.6),
                                history_size=30, line_search_fn="strong_wolfe")
        best_st = [(w_np.copy(), W_np.copy())]; best_key = [1e30]; cnt = [0]
        def closure():
            opt.zero_grad()
            X_rc = torch.einsum("rbm,rbc->rcm", P_t, w64)
            Xf = X_rc.reshape(R * C, M_pair)
            S_res = Xf.T @ Xf - T_t64
            e2_sq = torch.sum(S_res * S_res); e2 = torch.sqrt(e2_sq + 1e-18)
            wx_pair = torch.einsum("rc,rcm->m", W64, X_rc) * inv_ps_t64
            wx_mat = torch.zeros((N, N), dtype=torch.float64)
            wx_mat[pr_t, pc_t] = wx_pair
            wx_mat = wx_mat + wx_mat.T - torch.diag(torch.diag(wx_mat))
            h1_p = 0.5 * ((h1_base_t64 - wx_mat) + (h1_base_t64 - wx_mat).T)
            evals_t, evecs_t = torch.linalg.eigh(h1_p)
            with torch.no_grad():
                ov = torch.abs(u_1b @ evecs_t.detach()).numpy()
                ri, ci = linear_sum_assignment(-ov)
                perm = np.empty(N, dtype=np.int64); perm[ri] = ci
            matched_t = evals_t[torch.from_numpy(perm)]
            h1_res = (u_1b.T * matched_t[None, :]) @ u_1b - h1_p
            e1_sq = torch.sum(h1_res * h1_res); e1 = torch.sqrt(e1_sq + 1e-18)
            lam_h1 = torch.sum(torch.abs(evals_t))
            wB = W64 + torch.sum(w64, dim=1)
            lam_h2 = 0.25 * torch.sum((torch.sum(torch.abs(w64), dim=1) + torch.abs(wB)) ** 2)
            e_sos = ecore_minus_eta_b1 - (lam_h1 - torch.sum(evals_t)) - 0.5 * torch.sum(W64 * W64)
            e_gap = energy_upper - e_sos
            loss = (
                250.0 * torch.relu(e1 - 0.0195) ** 2
                + 250.0 * torch.relu(e2 - 0.0195) ** 2
                + 0.05 * (e1_sq + e2_sq)
                + 5.0 * torch.relu(3.920 - e_gap) ** 2
                + 1e-6 * torch.relu(lam_h2 - 270.0) ** 2
            )
            loss.backward()
            cnt[0] += 1
            e1m, e2m = 1e3 * float(e1.item()), 1e3 * float(e2.item())
            key = max(0.0, e1m - 19.8)**2 + max(0.0, e2m - 19.8)**2 + 1e-4 * float(lam_h2.item())
            if key < best_key[0]:
                best_key[0] = key
                best_st[0] = (w64.detach().numpy().copy(), W64.detach().numpy().copy())
            return loss
        opt.step(closure)
        w_o, W_o = best_st[0]
        st_f = eval_full_np(W_all, w_o, W_o)
        print(f"    (w,W) feasibility pull ({cnt[0]} ev): e1={st_f['e1_mha']:.4f}, e2={st_f['e2_mha']:.4f}, "
              f"lam_eff={st_f['lam_eff']:.5f}, E_gap={st_f['e_gap']:.5f}", flush=True)
        return w_o, W_o, st_f

    def refit_compile_verify(tag, W_all, w_init, W_init, rebuilt_slots, best_verified, tried):
        cand_dir = OUT / f"work_{tag}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        u_all_dec = decode_theta_np(W_all.astype(np.float64) * SCALE_RAD)
        z_new = dict(z_base)
        z_new["angle_words"] = W_all.astype(z_base["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(u_all_dec[N:].reshape(R, B, N), dtype=np.float64)
        z_new["W"] = np.ascontiguousarray(w_init, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_init + w_init.sum(axis=1), dtype=np.float64)
        if "offset_W" in z_new:
            z_new["offset_W"] = np.ascontiguousarray(W_init, dtype=np.float64)
        tmp_npz = cand_dir / "submission_pre.npz"
        dr.write_npz(tmp_npz, z_new)

        P = dr.femoco_problem(tmp_npz, W_all.astype(np.int64), 7, VERIF_DIR)
        st_pre = P.official(P.y0())
        print(f"  [{tag}] pre-refit official: e1={st_pre['error_1']*1e3:.4f}, e2={st_pre['error_2']*1e3:.4f}, "
              f"lam_eff={st_pre['lambda_eff']:.5f}, passes={P.passes(st_pre)}", flush=True)

        y_best = P.y0() if P.passes(st_pre) else None
        after_best = st_pre if P.passes(st_pre) else None
        res = dr.alternate(
            P, P.y0(), arm="B", rounds=8, max_evals=800,
            e1t=19.9990, e2t=19.9990, gap_margin=1e-6, seed=0,
            log=lambda **kw: print("   refit:", json.dumps({k: v for k, v in kw.items() if k in ("event","round","lambda_eff","error_1","error_2","E_gap")}, default=str), flush=True) if kw.get("event") in ("round","done") else None,
            min_gain=1e-6, patience=2, kick_rounds=1, procs=1
        )
        if res["result"] is not None:
            y_r = res["result"]["y"]
            aft = P.official(y_r)
            if P.passes(aft) and (after_best is None or aft["lambda_eff"] < after_best["lambda_eff"]):
                y_best, after_best = y_r, aft

        if y_best is None:
            print(f"  [{tag}] DID NOT PASS official accuracy gates.", flush=True)
            tried.append(dict(tag=tag, status="gate_fail", pre=st_pre))
            return best_verified

        lam_eff = float(after_best["lambda_eff"])
        print(f"  *** [{tag}] OFFICIAL ACCURACY PASS! lam_eff={lam_eff:.8f} (d_lam={lam_eff-46.9105999:+.6f}) e1={after_best['error_1']*1e3:.5f} e2={after_best['error_2']*1e3:.5f} ***", flush=True)

        sub_dir = OUT / f"dfthcsos_{tag}"
        if sub_dir.exists(): shutil.rmtree(sub_dir)
        shutil.copytree(BASE_DIR, sub_dir)
        w_opt, wB_opt = P.split(y_best)
        z_out = dict(z_new)
        z_out["W"] = np.ascontiguousarray(w_opt, dtype=np.float64)
        z_out["H2_I"] = np.ascontiguousarray(wB_opt, dtype=np.float64)
        if "offset_W" in z_out:
            z_out["offset_W"] = np.ascontiguousarray(wB_opt - w_opt.sum(1), dtype=np.float64)
        dr.write_npz(sub_dir / "submission.npz", z_out)

        slot_tof = {}
        for sk in rebuilt_slots:
            rk_k = slot_rank(W_all, sk)
            best_kmx = None; best_t = 999
            for si, (sc, mc_cfg, tl) in enumerate([([7, 14], [5, 5], 50.0), ([6, 9], [5, 5], 50.0), ([7, 14], [4, 5], 35.0)]):
                try:
                    ir, kmx_txt, st_h8 = H8.compile_slot(W_all, sk, special_cols=sc, max_classes=mc_cfg, time_limit=tl, seed=si*17+sk, verbose=False)
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t = st_h8["toffolis"]; best_kmx = kmx_txt
                except Exception as e:
                    print(f"    k={sk} cfg {si}: {e}", flush=True)
            if best_kmx is None:
                print(f"  [{tag}] H8 failed on slot k={sk}!", flush=True)
                tried.append(dict(tag=tag, lam_eff=lam_eff, status=f"h8_fail_k{sk}"))
                return best_verified
            slot_tof[sk] = best_t
            kp = cand_dir / f"angle_k_{sk}.kmx"
            kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp)).to_file(str(sub_dir / f"angle_k_{sk}.kmb"))
            print(f"    compiled k={sk:2d} (rk={rk_k:2d}): {best_t:3d} T (vs V91 {V91_SLOT_T[sk]:3d} T = {best_t - V91_SLOT_T[sk]:+d} T)", flush=True)

        dt_pass = sum(slot_tof[sk] - V91_SLOT_T[sk] for sk in rebuilt_slots)
        print(f"  [{tag}] net dT/pass={dt_pass:+d} (dT={2*dt_pass:+d}). Running UNMODIFIED OFFICIAL dfthcsos/verify.py ...", flush=True)
        try:
            vres = official_verify(sub_dir)
        except Exception as e:
            print(f"  *** OFFICIAL VERIFY [{tag}] FAILED: {e} ***", flush=True)
            tried.append(dict(tag=tag, slot_tof=slot_tof, lam_eff=lam_eff, status="verify_fail", error=str(e)))
            return best_verified

        print(f"  *** OFFICIAL VERIFY [{tag}]: status={vres['status']} score={vres['score']:,.2f} "
              f"(delta={vres['score'] - 249036178.11:+,.2f}) T={vres['toffoli_count']} Q={vres['num_qubits']} lam_eff={vres['lambda_eff']:.8f} ***", flush=True)
        print("  METRICS:", json.dumps(vres["metrics"]), flush=True)
        tried.append(dict(tag=tag, slot_tof=slot_tof, status=vres["status"], score=vres["score"],
                          toffoli_count=vres["toffoli_count"], num_qubits=vres["num_qubits"], lambda_eff=vres["lambda_eff"],
                          metrics=vres["metrics"], resources=vres["resources"]))
        if vres["status"] == "PASS" and (best_verified is None or vres["score"] < best_verified["score"]):
            best_verified = dict(tag=tag, slot_tof=slot_tof, **vres)
            bdir = OUT / "best_verified_dfthcsos"
            if bdir.exists(): shutil.rmtree(bdir)
            shutil.copytree(sub_dir, bdir)
        (OUT / "surgical_tail_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
        return best_verified

    best_verified = None
    tried = []

    TESTS = [
        # Start with the EASIEST guaranteed wins on k=14 alone (14/15 loaders reused verbatim!), then scale up!
        ("T1a_k14_rk20_1bfrozen", 14, {14: 20}, True),
        ("T1b_k14_rk18_1bfrozen", 14, {14: 18}, True),
        ("T1c_k14_rk16_1bfrozen", 14, {14: 16}, True),
        ("T1d_k14_rk20_allrows",  14, {14: 20}, False),
        ("T1e_k14_rk19_allrows",  14, {14: 19}, False),
        ("T2a_k12_14_rk20_19_18_1bfrozen", 12, {12: 20, 13: 19, 14: 18}, True),
        ("T2b_k12_14_rk20_20_19_allrows",  12, {12: 20, 13: 20, 14: 19}, False),
    ]

    for tag, flt, trks, f1b in TESTS:
        W_all, w_c, W_c, rks, e2_sn = run_tail_surgery(tag, flt, trks, freeze_1b=f1b)
        if e2_sn < 24.5:
            w_p, W_p, st_p = pull_wW_feasible_fp64(W_all, w_c, W_c, max_iter=300)
            if st_p["e1_mha"] < 21.5 and st_p["e2_mha"] < 21.5:
                best_verified = refit_compile_verify(tag, W_all, w_p, W_p, list(range(flt, 15)), best_verified, tried)
            else:
                tried.append(dict(tag=tag, status="pull_above_21.5", st_p=st_p, rks=rks))
        else:
            tried.append(dict(tag=tag, status="snap_e2_high", e2_sn=e2_sn, rks=rks))
        (OUT / "surgical_tail_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))

    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified score: {best_verified['score'] if best_verified else None}", flush=True)

if __name__ == "__main__":
    main()
'''

script = f'B64_REFIT = "{b64_refit}"\nB64_GAUGE = "{b64_gauge}"\nB64_H8 = "{b64_h8}"\n' + BODY
(KDIR / "run_surgical_tail.py").write_text(script)
meta = {
    "id": "jiyujia/qcc-chem-surgical-tail-20261201",
    "title": "QCC Chem Surgical Tail 20261201",
    "code_file": "run_surgical_tail.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": ["b05204047elias/vqcc-33-40-sota-deferred-phase-repair"],
    "model_sources": [],
}
(KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(f"Wrote {KDIR / 'run_surgical_tail.py'} ({len(script)} bytes)")

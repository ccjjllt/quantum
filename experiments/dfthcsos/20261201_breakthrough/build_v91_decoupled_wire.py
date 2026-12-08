#!/usr/bin/env python3
"""Build Kaggle CPU kernel for Decoupled Pure-e2 V91 (9, 127, 46) Wiring Breakthrough!

Missions:
  1. Mission B (SURGICAL TAIL-4, ZERO REGRESSION ON k=0..10!):
     Keep k=0..10 100% frozen V91 (reusing V91's exact angle_k_0..10.kmb!).
     Relax k=11..14 + (w, W) using PURE-e2 fp64 L-BFGS (ZERO e1 interference!),
     wire k=11 (30->24/23, 240T -> ~215T!) and k=12,13,14 (rk=20..22, ~200-209T!),
     solve 1-body k=11..14 + fp64 (w, W) feasibility pull + official dfthc_refit(procs=1)
     + upgraded h8_standalone.py + UNMODIFIED official dfthcsos/verify.py!
  2. Mission A (FULL-14 DECOUPLED DIRECT-U WIRING):
     Relax ALL (U_2b, w) via Direct-U fp64 L-BFGS (20.0 -> ~13.3 mHa, 6.7 mHa slack!),
     progressively wire ALL 14 slots k=1..14 (including k=1,5,7,11 -> rk=22..24,
     and k=2..14 -> rk=20..22!) with PURE-e2 fp64 L-BFGS healing between slots,
     1-body W1 CD + fp64 (w, W) feasibility pull + official dfthc_refit(procs=1)
     + upgraded h8_standalone.py + UNMODIFIED official dfthcsos/verify.py!
"""
import base64, gzip, json
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
TOOLS = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools")
KDIR = EXP / "kaggle_v91_decoupled_wire"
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
    w64_v91 = inp.w.astype(np.float64)   # (9, 127, 46)
    W64_v91 = inp.W.astype(np.float64)   # (9, 46)
    R, B, C = w64_v91.shape
    N = 76
    NVEC = N + R * B  # 1219
    H = (NVEC + 15) // 16  # 77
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
    VALID_B56 = {b: np.where(INT_B56 == b)[0] for b in (0, 1)}
    VALID_B012 = {(b56, b0, b1, b2): np.where((INT_B56 == b56) & (INT_B0 == b0) & (INT_B1 == b1) & (INT_B2 == b2))[0]
                  for b56 in (0, 1) for b0 in (0, 1) for b1 in (0, 1) for b2 in (0, 1)}
    PAR_MATS = {
        0: [],
        1: [0b11111],
        2: [0b00111, 0b11100],
        3: [0b00111, 0b11100, 0b01011],
    }

    def decode_theta_np(theta_np):
        v = np.zeros((theta_np.shape[0], N), dtype=np.float64); v[:, 0] = 1.0
        cs = np.cos(theta_np); sn = np.sin(theta_np)
        for j, (p, c) in enumerate(edges_list):
            vp = v[:, p].copy(); vc = v[:, c].copy()
            v[:, p] = cs[:, j] * vp - sn[:, j] * vc
            v[:, c] = sn[:, j] * vp + cs[:, j] * vc
        return v

    def encode_with_g56_cont(U_np, addr_offset=0):
        v = U_np.copy(); n = len(U_np)
        lows = (np.arange(n) + addr_offset) & 15
        th = np.zeros((n, N - 1), dtype=np.float64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]; s = j % 5
            vp = v[:, p].copy(); vc = v[:, c].copy()
            ang = np.where(np.abs(vp) > 1e-15, np.arctan(vc / np.where(np.abs(vp) > 1e-15, vp, 1.0)), np.sign(vc) * (np.pi / 2.0))
            ang = np.where(g_b56[lows, s] == 1, ang + np.pi, ang) % (2.0 * np.pi)
            th[:, j] = ang
            cs = np.cos(ang); sn = np.sin(ang)
            v[:, p] = cs * vp + sn * vc; v[:, c] = -sn * vp + cs * vc
        return th

    def encode_with_g56_q7(U_np, addr_offset=0):
        v = U_np.copy(); n = len(U_np)
        lows = (np.arange(n) + addr_offset) & 15
        words = np.zeros((n, N - 1), dtype=np.int64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]; s = j % 5
            vp = v[:, p].copy(); vc = v[:, c].copy()
            ang = np.where(np.abs(vp) > 1e-15, np.arctan(vc / np.where(np.abs(vp) > 1e-15, vp, 1.0)), np.sign(vc) * (np.pi / 2.0))
            want = g_b56[lows, s]
            ang = np.where(want == 1, ang + np.pi, ang) % (2.0 * np.pi)
            wi = np.round(ang / SCALE_RAD).astype(np.int64) % 128
            bad = (((wi >> 5) ^ (wi >> 6)) & 1) != want
            if np.any(bad):
                wp = (wi + 1) % 128; wm = (wi - 1) % 128
                wi = np.where(bad, np.where((((wp >> 5) ^ (wp >> 6)) & 1) == want, wp, wm), wi)
            words[:, j] = wi
            aq = wi.astype(np.float64) * SCALE_RAD
            cs = np.cos(aq); sn = np.sin(aq)
            v[:, p] = cs * vp + sn * vc; v[:, c] = -sn * vp + cs * vc
        return words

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

    def heal_2b_givens_fp64(th_2b, w_np, W_np, freeze_slots_lt, max_iter=65, lam_pen=2e-7, log_tag=""):
        n2 = R * B
        start_edge = 5 * freeze_slots_lt
        v_pre = np.zeros((n2, N), dtype=np.float64); v_pre[:, 0] = 1.0
        for j in range(start_edge):
            p, c = edges_list[j]
            cs = np.cos(th_2b[:, j]); sn = np.sin(th_2b[:, j])
            vp = v_pre[:, p].copy(); vc = v_pre[:, c].copy()
            v_pre[:, p] = cs * vp - sn * vc; v_pre[:, c] = sn * vp + cs * vc
        v_pre_cols = [torch.from_numpy(v_pre[:, i].copy()) for i in range(N)]

        params = []
        th_free = None
        if start_edge < 75:
            th_free = torch.nn.Parameter(torch.from_numpy(th_2b[:, start_edge:].copy()))
            params.append(th_free)
        w64 = torch.nn.Parameter(torch.from_numpy(w_np.copy()))
        W64 = torch.nn.Parameter(torch.from_numpy(W_np.copy()))
        params += [w64, W64]

        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.5),
                                history_size=25, line_search_fn="strong_wolfe")
        b_loss = [1e30]; b_st = [(th_2b.copy(), w_np.copy(), W_np.copy())]; cnt = [0]
        def closure():
            opt.zero_grad()
            if th_free is not None:
                cols = list(v_pre_cols)
                cs = torch.cos(th_free); sn = torch.sin(th_free)
                for idx_j, j in enumerate(range(start_edge, 75)):
                    p, c = edges_list[j]
                    vp = cols[p]; vc = cols[c]
                    cj = cs[:, idx_j]; sj = sn[:, idx_j]
                    cols[p] = cj * vp - sj * vc; cols[c] = sj * vp + cj * vc
                u_2b = torch.stack(cols, dim=1).reshape(R, B, N)
            else:
                u_2b = torch.stack(v_pre_cols, dim=1).reshape(R, B, N)
            P = (u_2b[:, :, pr_t] * u_2b[:, :, pc_t]) * ps_t64[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P, w64)
            Xf = X_rc.reshape(R * C, M_pair)
            S_res = Xf.T @ Xf - T_t64
            e2_sq = torch.sum(S_res * S_res)
            wB = W64 + torch.sum(w64, dim=1)
            lam_h2 = 0.25 * torch.sum((torch.sum(torch.abs(w64), dim=1) + torch.abs(wB)) ** 2)
            loss = e2_sq + lam_pen * torch.relu(lam_h2 - 270.0) ** 2
            loss.backward()
            cnt[0] += 1
            lv = float(loss.item())
            if lv < b_loss[0]:
                b_loss[0] = lv
                th_out = th_2b.copy()
                if th_free is not None:
                    th_out[:, start_edge:] = th_free.detach().numpy().copy()
                b_st[0] = (th_out, w64.detach().numpy().copy(), W64.detach().numpy().copy())
            return loss
        opt.step(closure)
        if log_tag:
            th_o, w_o, W_o = b_st[0]
            e2o, lh2o = eval_2b_np(decode_theta_np(th_o).reshape(R, B, N), w_o, W_o)
            print(f"      [{log_tag}] healed ({cnt[0]} ev): e2={e2o:.3f} mHa, lam_h2={lh2o:.2f}", flush=True)
        return b_st[0]

    def snap_slot_2b(th_2b, W_2b_prev, w_np, W_np, slot_k, n_b0=5, n_b1=1, n_b2=0):
        """Snap 2-body slot k (a=76..1218) to exact g_b56 + b0(all 5 if n_b0=5) + n_b1 b1 parities + n_b2 b2 parities!"""
        n2 = R * B
        addrs = np.arange(N, NVEC, dtype=np.int64)
        lows = addrs & 15
        banks = addrs >> 4

        v = np.zeros((n2, N), dtype=np.float64); v[:, 0] = 1.0
        amp2 = np.zeros((n2, 5), dtype=np.float64)
        for j in range(5 * slot_k + 5):
            p, c = edges_list[j]
            vp = v[:, p].copy(); vc = v[:, c].copy()
            if j >= 5 * slot_k: amp2[:, j - 5 * slot_k] = vp * vp + vc * vc
            cs = np.cos(th_2b[:, j]); sn = np.sin(th_2b[:, j])
            v[:, p] = cs * vp - sn * vc; v[:, c] = sn * vp + cs * vc
        row_wt = np.sum(w_np * w_np, axis=2).reshape(-1) + 0.15 * (np.einsum("rc,rbc->rb", W_np, w_np).reshape(-1) ** 2)
        wt = amp2 * row_wt[:, None] + 1e-12
        th_k = th_2b[:, 5*slot_k:5*slot_k+5]
        want_b56 = g_b56[lows]

        if n_b0 == 0 or slot_k == 0:
            W_sl = np.zeros((n2, 5), dtype=np.int64)
            for s in range(5):
                for b56 in (0, 1):
                    idx = np.where(want_b56[:, s] == b56)[0]
                    if not len(idx): continue
                    ci = VALID_B56[b56]
                    err = 1.0 - np.cos(th_k[idx, s][:, None] - INT_TH[ci][None, :])
                    W_sl[idx, s] = ci[np.argmin(err, axis=1)]
            return W_sl, dict(n_b0=0, n_b1=0, n_b2=0)

        prev_w = W_2b_prev[:, 5*(slot_k-1):5*slot_k]
        p_b0 = prev_w & 1; p_b1 = (prev_w >> 1) & 1; p_b2 = (prev_w >> 2) & 1
        cost_012 = np.zeros((n2, 5, 2, 2, 2), dtype=np.float64)
        wopt_012 = np.zeros((n2, 5, 2, 2, 2), dtype=np.int64)
        for db0 in (0, 1):
            for db1 in (0, 1):
                for db2 in (0, 1):
                    for s in range(5):
                        wb0 = p_b0[:, s] ^ db0; wb1 = p_b1[:, s] ^ db1; wb2 = p_b2[:, s] ^ db2; wb56 = want_b56[:, s]
                        for k56 in (0, 1):
                            for k0 in (0, 1):
                                for k1 in (0, 1):
                                    for k2 in (0, 1):
                                        idx = np.where((wb56 == k56) & (wb0 == k0) & (wb1 == k1) & (wb2 == k2))[0]
                                        if not len(idx): continue
                                        ci = VALID_B012[(k56, k0, k1, k2)]
                                        err = 1.0 - np.cos(th_k[idx, s][:, None] - INT_TH[ci][None, :])
                                        bi = np.argmin(err, axis=1)
                                        cost_012[idx, s, db0, db1, db2] = wt[idx, s] * err[np.arange(len(idx)), bi]
                                        wopt_012[idx, s, db0, db1, db2] = ci[bi]

        c_b0 = cost_012.min(axis=(3, 4))
        g0_b0 = np.zeros((16, 5), dtype=np.int64); f_b0 = np.zeros((H, 5), dtype=np.int64)
        for s in range(5):
            for _it in range(3):
                for b in range(4, H):
                    idx = np.where(banks == b)[0]
                    if not len(idx): continue
                    c0 = c_b0[idx, s, g0_b0[lows[idx], s]].sum()
                    c1 = c_b0[idx, s, g0_b0[lows[idx], s] ^ 1].sum()
                    f_b0[b, s] = 1 if c1 < c0 else 0
                for l in range(16):
                    idx = np.where(lows == l)[0]
                    if not len(idx): continue
                    c0 = c_b0[idx, s, f_b0[banks[idx], s]].sum()
                    c1 = c_b0[idx, s, f_b0[banks[idx], s] ^ 1].sum()
                    g0_b0[l, s] = 1 if c1 < c0 else 0
        db0_mat = g0_b0[lows] ^ f_b0[banks]

        def solve_par_plane(c_plane, n_par):
            if n_par == 0:
                return np.argmin(c_plane, axis=2), None, None
            pms = PAR_MATS[n_par]; n_syn = 1 << n_par
            syn_of_m = np.array([sum(((bin(m & pm).count("1") & 1) << j) for j, pm in enumerate(pms)) for m in range(32)], dtype=np.int64)
            c_m = np.zeros((n2, 32), dtype=np.float64)
            for m in range(32):
                v_c = np.zeros(n2, dtype=np.float64)
                for s in range(5): v_c += c_plane[:, s, (m >> s) & 1]
                c_m[:, m] = v_c
            c_syn = np.full((n2, n_syn), 1e30); m_syn = np.zeros((n2, n_syn), dtype=np.int64)
            for sy in range(n_syn):
                ms = np.where(syn_of_m == sy)[0]
                sub = c_m[:, ms]; bi = np.argmin(sub, axis=1)
                c_syn[:, sy] = sub[np.arange(n2), bi]; m_syn[:, sy] = ms[bi]
            g0_s = np.zeros(16, dtype=np.int64); f_s = np.zeros(H, dtype=np.int64)
            for _it in range(3):
                for b in range(4, H):
                    idx = np.where(banks == b)[0]
                    if not len(idx): continue
                    sy_g = g0_s[lows[idx], None] ^ np.arange(n_syn)[None, :]
                    f_s[b] = int(np.argmin(c_syn[idx[:, None], sy_g].sum(axis=0)))
                for l in range(16):
                    idx = np.where(lows == l)[0]
                    if not len(idx): continue
                    sy_g = f_s[banks[idx], None] ^ np.arange(n_syn)[None, :]
                    g0_s[l] = int(np.argmin(c_syn[idx[:, None], sy_g].sum(axis=0)))
            m_opt = m_syn[np.arange(n2), g0_s[lows] ^ f_s[banks]]
            db_out = np.stack([(m_opt >> s) & 1 for s in range(5)], axis=1)
            return db_out, g0_s, f_s

        idx_a = np.arange(n2)[:, None]; idx_s = np.arange(5)[None, :]
        c_b1 = cost_012[idx_a, idx_s, db0_mat, :, :].min(axis=3)
        db1_mat, g0_b1, f_b1 = solve_par_plane(c_b1, n_b1)
        c_b2 = cost_012[idx_a, idx_s, db0_mat, db1_mat, :]
        db2_mat, g0_b2, f_b2 = solve_par_plane(c_b2, n_b2)
        W_sl = wopt_012[idx_a, idx_s, db0_mat, db1_mat, db2_mat]
        return W_sl, dict(n_b0=5, n_b1=n_b1, n_b2=n_b2, g0_b0=g0_b0, f_b0=f_b0,
                          g0_b1=g0_b1, f_b1=f_b1, g0_b2=g0_b2, f_b2=f_b2)

    def project_W1_to_specs(W1_init, slot_specs, start_slot=0):
        """Enforce exact wired b0, b1, b2 parity specs on 1-body rows 0..75 for k >= start_slot!"""
        W1 = W1_init.copy()
        lows1 = np.arange(N) & 15
        banks1 = np.arange(N) >> 4
        for k in range(max(1, start_slot), 15):
            sp = slot_specs[k]
            if sp["n_b0"] == 0: continue
            prev = W1[:, 5*(k-1):5*k]
            cur = W1[:, 5*k:5*k+5].copy()
            g0_b0, f_b0 = sp["g0_b0"], sp["f_b0"]
            for s in range(5):
                for b in range(5):
                    idx = np.where(banks1 == b)[0]
                    if not len(idx): continue
                    fb = f_b0[4, s] if b == 4 else (1 if (((cur[idx, s] ^ prev[idx, s]) & 1) != (g0_b0[lows1[idx], s] ^ 1)).sum() < (((cur[idx, s] ^ prev[idx, s]) & 1) != g0_b0[lows1[idx], s]).sum() else 0)
                    want_b0 = (prev[idx, s] & 1) ^ g0_b0[lows1[idx], s] ^ fb
                    for a in idx[(cur[idx, s] & 1) != want_b0]:
                        w0 = cur[a, s]; wb56 = g_b56[a & 15, s]
                        wp = (w0 + 1) % 128; wm = (w0 - 1) % 128
                        cur[a, s] = wp if (((wp >> 5) ^ (wp >> 6)) & 1) == wb56 else wm
            for bit_idx, n_par, g0_s, f_s in [(1, sp["n_b1"], sp.get("g0_b1"), sp.get("f_b1")),
                                               (2, sp["n_b2"], sp.get("g0_b2"), sp.get("f_b2"))]:
                if n_par == 0: continue
                pms = PAR_MATS[n_par]; n_syn = 1 << n_par; step = 1 << bit_idx
                syn_of_m = np.array([sum(((bin(m & pm).count("1") & 1) << j) for j, pm in enumerate(pms)) for m in range(32)], dtype=np.int64)
                for b in range(5):
                    idx = np.where(banks1 == b)[0]
                    if not len(idx): continue
                    cur_bits = (((cur[idx] ^ prev[idx]) >> bit_idx) & 1)
                    cur_m = sum(cur_bits[:, s] << s for s in range(5))
                    cur_sy = syn_of_m[cur_m]
                    if b == 4:
                        fb_s = int(f_s[4])
                    else:
                        fb_s = int(np.argmin([(cur_sy != (g0_s[lows1[idx]] ^ fo)).sum() for fo in range(n_syn)]))
                    want_sy = g0_s[lows1[idx]] ^ fb_s
                    for ii, a in enumerate(idx):
                        if cur_sy[ii] == want_sy[ii]: continue
                        # Find minimal Hamming distance mask m in 0..31 achieving want_sy[ii]!
                        cands = np.where(syn_of_m == want_sy[ii])[0]
                        best_m = min(cands, key=lambda mm: bin(int(mm) ^ int(cur_m[ii])).count("1"))
                        flip_mask = int(best_m) ^ int(cur_m[ii])
                        for s in range(5):
                            if (flip_mask >> s) & 1:
                                w0 = cur[a, s]; wb56 = g_b56[a & 15, s]
                                wp = (w0 + step) % 128; wm = (w0 - step) % 128
                                cur[a, s] = wp if (((wp >> 5) ^ (wp >> 6)) & 1) == wb56 else wm
            W1[:, 5*k:5*k+5] = cur
        return W1

    def solve_1body_W1(W1_init, W_2b, w_np, W_np, slot_specs, start_slot=0, sweeps=65):
        u_2b = decode_theta_np(W_2b.astype(np.float64) * SCALE_RAD).reshape(R, B, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w_np)
        wx_pair = np.einsum("rc,rcm->m", W_np, X_rc) / pair_scale_64
        wx_mat = np.zeros((N, N), dtype=np.float64)
        wx_mat[pair_rows, pair_cols] = wx_pair; wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base_64 - wx_mat) + (h1_base_64 - wx_mat).T)
        evals, evecs = np.linalg.eigh(h1_p)

        W1 = project_W1_to_specs(W1_init, slot_specs, start_slot=start_slot)
        # Legal step per angle j >= 5*start_slot that preserves ALL bit constraints of slot k and slot k+1!
        step_of_j = np.zeros(75, dtype=np.int64)
        for j in range(5 * start_slot, 75):
            k = j // 5
            sp_k = slot_specs[k]
            sp_nxt = slot_specs[k + 1] if k < 14 else dict(n_b0=0, n_b1=0, n_b2=0)
            if sp_k.get("n_b2", 0) > 0 or sp_nxt.get("n_b2", 0) > 0:
                step_of_j[j] = 8
            elif sp_k.get("n_b1", 0) > 0 or sp_nxt.get("n_b1", 0) > 0:
                step_of_j[j] = 4
            elif sp_k.get("n_b0", 0) > 0 or sp_nxt.get("n_b0", 0) > 0:
                step_of_j[j] = 2
            else:
                step_of_j[j] = 1

        U1 = decode_theta_np(W1.astype(np.float64) * SCALE_RAD)
        ri, ci = linear_sum_assignment(-np.abs(U1 @ evecs))
        matched = np.empty(N); matched[ri] = evals[ci]
        R_mat = (U1.T * matched[None, :]) @ U1 - h1_p
        row_order = np.argsort(-np.abs(matched))
        movable_js = np.where(step_of_j > 0)[0]
        if len(movable_js) > 0:
            for sw in range(sweeps):
                moved = 0
                for i in row_order:
                    lam_i = matched[i]
                    if abs(lam_i) < 1e-6: continue
                    ui = U1[i]; R0 = R_mat - lam_i * np.outer(ui, ui)
                    th_i = W1[i].astype(np.float64) * SCALE_RAD; cs_i, sn_i = np.cos(th_i), np.sin(th_i)
                    vh = np.zeros((N, N)); vh[0, 0] = 1.0
                    for j, (p, c) in enumerate(edges_list):
                        vh[j+1] = vh[j]; vp, vc = vh[j, p], vh[j, c]
                        vh[j+1, p] = cs_i[j]*vp - sn_i[j]*vc; vh[j+1, c] = sn_i[j]*vp + cs_i[j]*vc
                    v_cur = vh[N-1]; obj_cur = 2.0 * lam_i * float(v_cur @ (R0 @ v_cur))
                    gv = 4.0 * lam_i * (R0 @ v_cur); g_th = np.zeros(N - 1)
                    for j in range(N - 2, -1, -1):
                        p, c = edges_list[j]; gp, gc = gv[p], gv[c]
                        g_th[j] = -gp * vh[j+1, c] + gc * vh[j+1, p]
                        gv[p] = cs_i[j]*gp + sn_i[j]*gc; gv[c] = -sn_i[j]*gp + cs_i[j]*gc
                    cand_js = movable_js[np.argsort(-np.abs(g_th[movable_js]))[:min(20, len(movable_js))]]
                    for j in cand_js:
                        w0 = int(W1[i, j]); stp = int(step_of_j[j])
                        wb56 = int(g_b56[i & 15, j % 5])
                        sgn = -stp if g_th[j] > 0 else stp
                        wn = (w0 + sgn) % 128
                        if (((wn >> 5) ^ (wn >> 6)) & 1) != wb56: continue
                        W1[i, j] = wn
                        th_t = W1[i].astype(np.float64) * SCALE_RAD; ct, st = np.cos(th_t), np.sin(th_t)
                        vt = np.zeros(N); vt[0] = 1.0
                        for jj, (pp, cc) in enumerate(edges_list):
                            vp, vc = vt[pp], vt[cc]; vt[pp] = ct[jj]*vp - st[jj]*vc; vt[cc] = st[jj]*vp + ct[jj]*vc
                        obj_new = 2.0 * lam_i * float(vt @ (R0 @ vt))
                        if obj_new < obj_cur - 1e-12:
                            obj_cur = obj_new; v_cur = vt; moved += 1
                        else:
                            W1[i, j] = w0
                    U1[i] = v_cur; R_mat = R0 + lam_i * np.outer(v_cur, v_cur)
                if moved == 0: break
        ri, ci = linear_sum_assignment(-np.abs(U1 @ evecs))
        mc = np.empty(N); mc[ri] = evals[ci]
        e1_fin = float(np.linalg.norm((U1.T * mc[None, :]) @ U1 - h1_p)) * 1e3
        print(f"    1-body CD (start_slot={start_slot}) done: e1={e1_fin:.3f} mHa", flush=True)
        return W1

    def pull_wW_feasible_fp64(W_all, w_np, W_np, max_iter=250):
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
                200.0 * torch.relu(e1 - 0.0195) ** 2
                + 200.0 * torch.relu(e2 - 0.0195) ** 2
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

        # Compile ONLY rebuilt_slots with upgraded h8_standalone.py!
        slot_kmx = {}; slot_tof = {}
        for sk in rebuilt_slots:
            rk_k = slot_rank(W_all, sk)
            best_kmx = None; best_t = 999
            cfgs = [([14], [3], 45.0)] if sk == 0 else [([7, 14], [4, 5], 50.0), ([6, 9], [4, 5], 50.0)]
            for si, (sc, mc_cfg, tl) in enumerate(cfgs):
                try:
                    ir, kmx_txt, st_h8 = H8.compile_slot(W_all, sk, special_cols=sc, max_classes=mc_cfg, time_limit=tl, seed=si*17+sk, verbose=False)
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t = st_h8["toffolis"]; best_kmx = kmx_txt
                except Exception as e:
                    print(f"    k={sk} H8 seed {si}: {e}", flush=True)
            if best_kmx is None:
                print(f"  [{tag}] H8 failed on slot k={sk}!", flush=True)
                tried.append(dict(tag=tag, lam_eff=lam_eff, status=f"h8_fail_k{sk}"))
                return best_verified
            slot_kmx[sk] = best_kmx; slot_tof[sk] = best_t
            print(f"    compiled k={sk:2d} (rk={rk_k:2d}): {best_t:3d} T (vs V91 {V91_SLOT_T[sk]:3d} T = {best_t - V91_SLOT_T[sk]:+d} T)", flush=True)

        dt_pass = sum(slot_tof[sk] - V91_SLOT_T[sk] for sk in rebuilt_slots)
        print(f"  [{tag}] net dT/pass={dt_pass:+d} (dT={2*dt_pass:+d}). Running UNMODIFIED OFFICIAL dfthcsos/verify.py ...", flush=True)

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
        for sk in rebuilt_slots:
            kp = cand_dir / f"angle_k_{sk}.kmx"
            kp.write_text(slot_kmx[sk])
            kickmix.Circuit.from_file(str(kp)).to_file(str(sub_dir / f"angle_k_{sk}.kmb"))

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
        (OUT / "v91_decoupled_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
        return best_verified

    best_verified = None
    tried = []

    # =========================================================================
    # MISSION B: SURGICAL TAIL-4 (k=0..10 100% FROZEN V91 -> ZERO REGRESSION!)
    # =========================================================================
    print("\n================ MISSION B: SURGICAL TAIL-4 (k=11..14 PURE-e2 RELAX & WIRE!) ================", flush=True)
    th_2b_v91 = W_v91[N:].astype(np.float64) * SCALE_RAD
    th_mb, w_mb, W_mb = heal_2b_givens_fp64(th_2b_v91, w64_v91, W64_v91, freeze_slots_lt=11, max_iter=150, log_tag="MB_warm")
    W_2b_mb = W_v91[N:].copy()
    specs_mb = [dict(n_b0=0, n_b1=0, n_b2=0) for _ in range(15)]
    MB_PLAN = [
        (11, [(5, 2, 0), (5, 1, 0), (5, 0, 0)]),   # rk=23, 24, 25 (vs V91 30 -> 240T -> ~215T!)
        (12, [(5, 3, 1), (5, 3, 0), (5, 2, 0), (5, 1, 0)]),  # rk=21..24
        (13, [(5, 3, 1), (5, 3, 0), (5, 2, 0), (5, 1, 0)]),  # rk=21..24
        (14, [(5, 3, 2), (5, 3, 1), (5, 3, 0), (5, 2, 0)]),  # rk=20..23
    ]
    for sk, tries_p in MB_PLAN:
        chosen = None
        for nb0, nb1, nb2 in tries_p:
            W_sl, sp = snap_slot_2b(th_mb, W_2b_mb, w_mb, W_mb, sk, n_b0=nb0, n_b1=nb1, n_b2=nb2)
            th_tmp = th_mb.copy(); th_tmp[:, 5*sk:5*sk+5] = W_sl.astype(np.float64) * SCALE_RAD
            e2_t, _ = eval_2b_np(decode_theta_np(th_tmp).reshape(R, B, N), w_mb, W_mb)
            print(f"    MB k={sk} try (b0={nb0},b1={nb1},b2={nb2}) -> pre-heal e2={e2_t:.3f} mHa", flush=True)
            chosen = (W_sl, th_tmp, sp, e2_t)
            if e2_t < 24.5:
                break
        W_2b_mb[:, 5*sk:5*sk+5] = chosen[0]; th_mb = chosen[1]; specs_mb[sk] = chosen[2]
        th_mb, w_mb, W_mb = heal_2b_givens_fp64(th_mb, w_mb, W_mb, freeze_slots_lt=sk+1, max_iter=85, log_tag=f"MB_h{sk}")

    e2_mb, _ = eval_2b_np(decode_theta_np(W_2b_mb.astype(np.float64) * SCALE_RAD).reshape(R, B, N), w_mb, W_mb)
    print(f"  MB FINAL 2-body e2 = {e2_mb:.4f} mHa", flush=True)
    if e2_mb < 23.0:
        W1_mb = solve_1body_W1(W_v91[:N], W_2b_mb, w_mb, W_mb, specs_mb, start_slot=11, sweeps=65)
        W_all_mb = np.vstack([W1_mb, W_2b_mb])
        rks_mb = [slot_rank(W_all_mb, k) for k in range(15)]
        print(f"  MB exact slot ranks: {rks_mb}", flush=True)
        w_pb, W_pb, st_pb = pull_wW_feasible_fp64(W_all_mb, w_mb, W_mb, max_iter=280)
        if st_pb["e1_mha"] < 21.5 and st_pb["e2_mha"] < 21.5:
            best_verified = refit_compile_verify("MB_tail4_k11_14", W_all_mb, w_pb, W_pb, [11, 12, 13, 14], best_verified, tried)

    # =========================================================================
    # MISSION A: DIRECT-U PURE-e2 RELAX (20.0 -> ~13.3 mHa!) + ALL-14 WIRING!
    # =========================================================================
    print("\n================ MISSION A: DIRECT-U PURE-e2 RELAX + ALL-14 WIRING ================", flush=True)
    u_2b_v91 = decode_theta_np(th_2b_v91).reshape(R, B, N)
    U64 = torch.nn.Parameter(torch.from_numpy(u_2b_v91.copy()))
    w64_a = torch.nn.Parameter(torch.from_numpy(w64_v91.copy()))
    W64_a = torch.nn.Parameter(torch.from_numpy(W64_v91.copy()))
    opt_u = torch.optim.LBFGS([U64, w64_a, W64_a], lr=1.0, max_iter=350, max_eval=550, history_size=30, line_search_fn="strong_wolfe")
    b_l = [1e30]; b_u = [(u_2b_v91.copy(), w64_v91.copy(), W64_v91.copy())]; cnt_u = [0]; t_u = time.time()
    def clos_u():
        opt_u.zero_grad()
        u_n = U64 / torch.linalg.norm(U64, dim=-1, keepdim=True).clamp(min=1e-12)
        P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_t64[None, None, :]
        X_rc = torch.einsum("rbm,rbc->rcm", P, w64_a)
        Xf = X_rc.reshape(R * C, M_pair)
        S_res = Xf.T @ Xf - T_t64
        e2_sq = torch.sum(S_res * S_res)
        wB = W64_a + torch.sum(w64_a, dim=1)
        lam_h2 = 0.25 * torch.sum((torch.sum(torch.abs(w64_a), dim=1) + torch.abs(wB)) ** 2)
        loss = e2_sq + 2e-7 * torch.relu(lam_h2 - 269.0) ** 2
        loss.backward()
        cnt_u[0] += 1
        lv = float(loss.item())
        if lv < b_l[0]:
            b_l[0] = lv
            b_u[0] = (u_n.detach().numpy().copy(), w64_a.detach().numpy().copy(), W64_a.detach().numpy().copy())
        if cnt_u[0] in (1, 30, 80, 150, 250, 350, 450):
            print(f"    [MA_directU] eval {cnt_u[0]:3d}: e2={1e3*np.sqrt(max(0.0, e2_sq.item())):.3f} mHa, "
                  f"lam_h2={lam_h2.item():.2f} ({cnt_u[0]/(time.time()-t_u+1e-6):.1f} ev/s)", flush=True)
        return loss
    opt_u.step(clos_u)
    u_ca, w_ca, W_ca = b_u[0]
    e2_ca, lh2_ca = eval_2b_np(u_ca, w_ca, W_ca)
    print(f"  MA Direct-U continuous done: e2={e2_ca:.4f} mHa, lam_h2={lh2_ca:.2f} (elapsed={time.time()-t0:.1f}s)", flush=True)

    # Progressive slot-by-slot wiring k=0..14 targeting rk=20..22 on EVERY slot k=1..14!
    th_ma = encode_with_g56_cont(u_ca.reshape(R * B, N), addr_offset=N)
    W_2b_ma = np.zeros((R * B, 75), dtype=np.int64)
    specs_ma = [dict(n_b0=0, n_b1=0, n_b2=0) for _ in range(15)]
    w_cur, W_cur = w_ca.copy(), W_ca.copy()
    for sk in range(15):
        if sk == 0:
            tries_p = [(0, 0, 0)]
        elif sk in (1, 2, 5):
            tries_p = [(5, 2, 0), (5, 1, 0), (5, 0, 0), (0, 0, 0)]
        elif sk <= 7:
            tries_p = [(5, 3, 0), (5, 2, 0), (5, 1, 0), (5, 0, 0)]
        else:
            tries_p = [(5, 3, 2), (5, 3, 1), (5, 3, 0), (5, 2, 0), (5, 1, 0)]
        chosen = None
        for nb0, nb1, nb2 in tries_p:
            W_sl, sp = snap_slot_2b(th_ma, W_2b_ma, w_cur, W_cur, sk, n_b0=nb0, n_b1=nb1, n_b2=nb2)
            th_tmp = th_ma.copy(); th_tmp[:, 5*sk:5*sk+5] = W_sl.astype(np.float64) * SCALE_RAD
            e2_t, _ = eval_2b_np(decode_theta_np(th_tmp).reshape(R, B, N), w_cur, W_cur)
            print(f"    MA k={sk:2d} try (b0={nb0},b1={nb1},b2={nb2}) -> pre-heal e2={e2_t:.3f} mHa", flush=True)
            chosen = (W_sl, th_tmp, sp, e2_t)
            if e2_t < (23.0 if sk < 11 else 21.5):
                break
        W_2b_ma[:, 5*sk:5*sk+5] = chosen[0]; th_ma = chosen[1]; specs_ma[sk] = chosen[2]
        if sk >= 1:
            th_ma, w_cur, W_cur = heal_2b_givens_fp64(th_ma, w_cur, W_cur, freeze_slots_lt=sk+1, max_iter=65, log_tag=f"MA_h{sk}")

    _, w_cur, W_cur = heal_2b_givens_fp64(th_ma, w_cur, W_cur, freeze_slots_lt=15, max_iter=150, log_tag="MA_wfin")
    e2_ma, _ = eval_2b_np(decode_theta_np(W_2b_ma.astype(np.float64) * SCALE_RAD).reshape(R, B, N), w_cur, W_cur)
    print(f"  MA FINAL 2-body e2 = {e2_ma:.4f} mHa", flush=True)
    if e2_ma < 22.0:
        # Init 1-body from exact eigenvectors of h1_p
        u_2b_f = decode_theta_np(W_2b_ma.astype(np.float64) * SCALE_RAD).reshape(R, B, N)
        P_f = (u_2b_f[:, :, pair_rows] * u_2b_f[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_f = np.einsum("rbm,rbc->rcm", P_f, w_cur)
        wx_p = np.einsum("rc,rcm->m", W_cur, X_f) / pair_scale_64
        wx_m = np.zeros((N, N)); wx_m[pair_rows, pair_cols] = wx_p; wx_m[pair_cols, pair_rows] = wx_p
        h1_p = 0.5 * ((h1_base_64 - wx_m) + (h1_base_64 - wx_m).T)
        _, ev_f = np.linalg.eigh(h1_p)
        W1_init = encode_with_g56_q7(ev_f.T, addr_offset=0)
        W1_ma = solve_1body_W1(W1_init, W_2b_ma, w_cur, W_cur, specs_ma, start_slot=0, sweeps=70)
        W_all_ma = np.vstack([W1_ma, W_2b_ma])
        rks_ma = [slot_rank(W_all_ma, k) for k in range(15)]
        print(f"  MA exact slot ranks: {rks_ma}", flush=True)
        w_pa, W_pa, st_pa = pull_wW_feasible_fp64(W_all_ma, w_cur, W_cur, max_iter=300)
        if st_pa["e1_mha"] < 21.5 and st_pa["e2_mha"] < 21.5:
            best_verified = refit_compile_verify("MA_all14_wired", W_all_ma, w_pa, W_pa, list(range(15)), best_verified, tried)

    (OUT / "v91_decoupled_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified score: {best_verified['score'] if best_verified else None}", flush=True)

if __name__ == "__main__":
    main()
'''

script = f'B64_REFIT = "{b64_refit}"\nB64_GAUGE = "{b64_gauge}"\nB64_H8 = "{b64_h8}"\n' + BODY
(KDIR / "run_v91_decoupled_wire.py").write_text(script)
meta = {
    "id": "jiyujia/qcc-chem-v91-decoupled-wire-20261201",
    "title": "QCC Chem V91 Decoupled Wire 20261201",
    "code_file": "run_v91_decoupled_wire.py",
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
print(f"Wrote {KDIR / 'run_v91_decoupled_wire.py'} ({len(script)} bytes)")

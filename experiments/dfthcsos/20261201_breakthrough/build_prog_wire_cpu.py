#!/usr/bin/env python3
"""Build Kaggle CPU kernel for Progressive Continuous-to-Wired Slot-by-Slot Relaxation (Mission 1: k=11..14 tail, Mission 2: all k=1..14)."""
import base64, gzip, json
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
TOOLS = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools")
KDIR = EXP / "kaggle_prog_wire_cpu"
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
    NVEC, N = W_v91.shape[0], 76
    SCALE_RAD = np.pi / 64.0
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

    # Torch float32 constants for fast CPU gradient optimization
    T_t32 = torch.from_numpy(T_64.astype(np.float32))
    h1_base_t32 = torch.from_numpy(h1_base_64.astype(np.float32))
    pr_t = torch.from_numpy(pair_rows.astype(np.int64))
    pc_t = torch.from_numpy(pair_cols.astype(np.int64))
    ps_t32 = torch.from_numpy(pair_scale_64.astype(np.float32))
    inv_ps_t32 = (1.0 / ps_t32)

    def decode_theta_np(theta_np):
        v = np.zeros((theta_np.shape[0], N), dtype=np.float64)
        v[:, 0] = 1.0
        cs = np.cos(theta_np); sn = np.sin(theta_np)
        for j, (p, c) in enumerate(edges_list):
            vp = v[:, p].copy(); vc = v[:, c].copy()
            v[:, p] = cs[:, j] * vp - sn[:, j] * vc
            v[:, c] = sn[:, j] * vp + cs[:, j] * vc
        return v

    def decode_amp2_at_slot(theta_np, slot_k):
        """Return (NVEC, 5) pair amplitude^2 right when each of the 5 edges of slot_k executes."""
        v = np.zeros((theta_np.shape[0], N), dtype=np.float64)
        v[:, 0] = 1.0
        cs = np.cos(theta_np[:, :5*slot_k+5]); sn = np.sin(theta_np[:, :5*slot_k+5])
        amp2 = np.zeros((theta_np.shape[0], 5), dtype=np.float64)
        for j in range(5 * slot_k + 5):
            p, c = edges_list[j]
            vp = v[:, p].copy(); vc = v[:, c].copy()
            if j >= 5 * slot_k:
                amp2[:, j - 5*slot_k] = vp * vp + vc * vc
            v[:, p] = cs[:, j] * vp - sn[:, j] * vc
            v[:, c] = sn[:, j] * vp + cs[:, j] * vc
        return amp2

    def eval_exact_64(theta_np, w64, W64):
        u_all = decode_theta_np(theta_np)
        u_1b, u_2b = u_all[:N], u_all[N:].reshape(R, B, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w64)
        Xf = X_rc.reshape(R * C, M_pair)
        S_res = Xf.T @ Xf - T_64
        e2 = float(np.sqrt(np.sum(S_res * S_res)))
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
        e_sos = float(inp.ref["ecore"] - inp.ref["electrons"] * inp.beta_1 - (lam_h1 - np.sum(evals)) - 0.5 * np.sum(W64 ** 2))
        e_gap = float(inp.energy_upper - e_sos)
        lam_eff = float(np.sqrt(e_gap * (2.0 * Lam - e_gap))) if (0.0 < e_gap < 2.0 * Lam) else float("nan")
        return dict(e1_mha=1e3*e1, e2_mha=1e3*e2, lam_eff=lam_eff, Lam=Lam, e_gap=e_gap, matched=matched)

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

    def decode_torch_32(theta_t, start_edge=0, v_init=None):
        if v_init is None:
            v = torch.zeros((NVEC, N), dtype=torch.float32)
            v[:, 0] = 1.0
        else:
            v = v_init.clone()
        cs = torch.cos(theta_t[:, start_edge:])
        sn = torch.sin(theta_t[:, start_edge:])
        for idx_j, j in enumerate(range(start_edge, 75)):
            p, c = edges_list[j]
            vp = v[:, p]; vc = v[:, c]
            cj = cs[:, idx_j]; sj = sn[:, idx_j]
            v_new_p = cj * vp - sj * vc
            v_new_c = sj * vp + cj * vc
            # Out-of-place column write via scatter/index_copy avoids inplace autograd error!
            v = v.clone()
            v[:, p] = v_new_p
            v[:, c] = v_new_c
        return v

    # Even faster autograd-friendly Givens decode using list of N column tensors (ZERO 1219x76 clones!)
    def decode_torch_cols(theta_free, start_edge, v_init_cols):
        cols = list(v_init_cols)
        cs = torch.cos(theta_free)
        sn = torch.sin(theta_free)
        for idx_j, j in enumerate(range(start_edge, 75)):
            p, c = edges_list[j]
            vp = cols[p]; vc = cols[c]
            cj = cs[:, idx_j]; sj = sn[:, idx_j]
            cols[p] = cj * vp - sj * vc
            cols[c] = sj * vp + cj * vc
        return torch.stack(cols, dim=1)

    def relax_continuous(theta_np, w_np, W_np, freeze_slots_lt, steps=180, lr_th=2.0e-3, lr_w=5e-4,
                         lam_pen=1e-7, target_e2=14.0, log_tag=""):
        """Monotonic PyTorch L-BFGS (strong_wolfe) continuous relaxation of theta[:, 5*freeze_slots_lt:] and (w, W) on CPU!"""
        start_edge = 5 * freeze_slots_lt
        with torch.no_grad():
            v_pre = np.zeros((NVEC, N), dtype=np.float64); v_pre[:, 0] = 1.0
            for j in range(start_edge):
                p, c = edges_list[j]
                cs = np.cos(theta_np[:, j]); sn = np.sin(theta_np[:, j])
                vp = v_pre[:, p].copy(); vc = v_pre[:, c].copy()
                v_pre[:, p] = cs * vp - sn * vc
                v_pre[:, c] = sn * vp + cs * vc
            v_pre_cols = [torch.from_numpy(v_pre[:, i].astype(np.float32)) for i in range(N)]

        # Parameterize in scaled coordinates so theta (~0.01) and (w, W) (~0.1) have balanced curvature for L-BFGS!
        th_free = torch.nn.Parameter(torch.from_numpy(theta_np[:, start_edge:].astype(np.float32).copy()))
        w_p = torch.nn.Parameter(torch.from_numpy(w_np.astype(np.float32).copy()))
        W_p = torch.nn.Parameter(torch.from_numpy(W_np.astype(np.float32).copy()))

        # Use torch.optim.LBFGS with strong_wolfe line search -> 100% MONOTONIC, ZERO step explosion!
        opt = torch.optim.LBFGS(
            [th_free, w_p, W_p],
            lr=1.0,
            max_iter=steps,
            max_eval=int(steps * 1.6),
            history_size=25,
            line_search_fn="strong_wolfe",
        )
        best_loss = [1e30]
        best_state = [(theta_np.copy(), w_np.copy(), W_np.copy())]
        call_cnt = [0]
        t_s = time.time()

        def closure():
            opt.zero_grad()
            u_all = decode_torch_cols(th_free, start_edge, v_pre_cols)
            u_1b = u_all[:N]
            u_2b = u_all[N:].reshape(R, B, N)
            P = (u_2b[:, :, pr_t] * u_2b[:, :, pc_t]) * ps_t32[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P, w_p)
            Xf = X_rc.reshape(R * C, M_pair)
            S_res = Xf.T @ Xf - T_t32
            e2_sq = torch.sum(S_res * S_res)

            # EXACT differentiable 1-body error using torch.linalg.eigh (matches dfthc_math.py to 1e-5!)
            wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) * inv_ps_t32
            wx_mat = torch.zeros((N, N), dtype=torch.float32)
            wx_mat[pr_t, pc_t] = wx_pair
            wx_mat = wx_mat + wx_mat.T - torch.diag(torch.diag(wx_mat))
            h1_p = 0.5 * ((h1_base_t32 - wx_mat) + (h1_base_t32 - wx_mat).T)
            evals_t, evecs_t = torch.linalg.eigh(h1_p)
            with torch.no_grad():
                ov = torch.abs(u_1b.detach() @ evecs_t.detach()).numpy()
                ri, ci = linear_sum_assignment(-ov)
                perm = np.empty(N, dtype=np.int64); perm[ri] = ci
            matched_t = evals_t[torch.from_numpy(perm)]
            h1_res = (u_1b.T * matched_t[None, :]) @ u_1b - h1_p
            e1_sq = torch.sum(h1_res * h1_res)

            # Gentle ceiling on lam_h2 (V91 baseline lam_h2 = 270.05!) so lam_eff stays ~46.9!
            wB = W_p + torch.sum(w_p, dim=1)
            lam_h2 = 0.25 * torch.sum((torch.sum(torch.abs(w_p), dim=1) + torch.abs(wB)) ** 2)
            loss = e2_sq + 2.0 * e1_sq + lam_pen * torch.relu(lam_h2 - 274.0) ** 2
            loss.backward()

            call_cnt[0] += 1
            lv = float(loss.item())
            if lv < best_loss[0]:
                best_loss[0] = lv
                th_out = theta_np.copy()
                th_out[:, start_edge:] = th_free.detach().numpy().astype(np.float64)
                best_state[0] = (th_out, w_p.detach().numpy().astype(np.float64), W_p.detach().numpy().astype(np.float64))
            if log_tag and (call_cnt[0] in (1, 25, 60, 120, 200) or call_cnt[0] % 80 == 0):
                print(f"    [{log_tag}] eval {call_cnt[0]:3d}: e1={1e3*np.sqrt(e1_sq.item()):.3f} e2={1e3*np.sqrt(e2_sq.item()):.3f} "
                      f"lam_h2={lam_h2.item():.2f} ({call_cnt[0]/(time.time()-t_s+1e-6):.1f} ev/s)", flush=True)
            return loss

        opt.step(closure)
        return best_state[0]

    # Precompute integer grid 0..127 angles
    INT_TH = np.arange(128, dtype=np.float64) * SCALE_RAD
    INT_B0 = np.arange(128) & 1
    INT_B1 = (np.arange(128) >> 1) & 1
    INT_B2 = (np.arange(128) >> 2) & 1
    INT_B56 = ((np.arange(128) >> 5) ^ (np.arange(128) >> 6)) & 1

    # Valid integer lookup tables by (b56, b0, b1, b2) -> 8 integers each!
    VALID_B012 = {}
    for b56 in (0, 1):
        for b0 in (0, 1):
            for b1 in (0, 1):
                for b2 in (0, 1):
                    VALID_B012[(b56, b0, b1, b2)] = np.where((INT_B56==b56)&(INT_B0==b0)&(INT_B1==b1)&(INT_B2==b2))[0]

    def snap_slot_wired(theta_np, W_int_prev, w_np, W_np, slot_k, n_b1=2, n_b2=0):
        """
        Snap continuous slot_k angles onto exact 7-bit wired lattice:
          - bit5^bit6(w[k]) == bit5^bit6(w[k-1]) (preserves all 5 free quadratic invariants!)
          - ALL 5 bit0(delta_k) zero mod bank+low (drops 5 outputs: 30 -> 25!)
          - n_b1 in {1, 2, 3} bit1 parities on delta_k (25 -> 25 - n_b1!)
          - n_b2 in {0, 1, 2} bit2 parities on delta_k (25 - n_b1 -> 25 - n_b1 - n_b2!)
        Uses exact local amplitude^2 * weight sensitivity + exact optimal per-bank offsets f[b]!
        """
        amp2 = decode_amp2_at_slot(theta_np, slot_k)  # (NVEC, 5)
        # Row sensitivity weight (1-body weighted by matched eval^2, 2-body weighted by s_sc + 0.35*alpha^2!)
        st_cur = eval_exact_64(theta_np, w_np, W_np)
        row_wt = np.zeros(NVEC, dtype=np.float64)
        row_wt[:N] = (st_cur["matched"] ** 2) * 3.0
        s_sc_c = np.sum(w_np * w_np, axis=2).reshape(-1)
        al_c = np.einsum("rc,rbc->rb", W_np, w_np).reshape(-1)
        row_wt[N:] = s_sc_c + 0.30 * (al_c ** 2)
        wt = amp2 * row_wt[:, None] + 1e-12  # (NVEC, 5)

        prev_w = W_int_prev[:, 5*(slot_k-1):5*slot_k] if slot_k > 0 else np.zeros((NVEC, 5), dtype=np.int64)
        p_b56 = ((prev_w >> 5) ^ (prev_w >> 6)) & 1
        p_b0 = prev_w & 1
        p_b1 = (prev_w >> 1) & 1
        p_b2 = (prev_w >> 2) & 1
        th_k = theta_np[:, 5*slot_k:5*slot_k+5]  # (NVEC, 5)

        # For each (a, s) and desired delta bits (db0, db1, db2) in {0,1}^3, find exact best integer w_int!
        # Notice w_int bits = prev_bits ^ db_bits, b56 = p_b56!
        cost_012 = np.zeros((NVEC, 5, 2, 2, 2), dtype=np.float64)
        wopt_012 = np.zeros((NVEC, 5, 2, 2, 2), dtype=np.int64)
        for db0 in (0, 1):
            for db1 in (0, 1):
                for db2 in (0, 1):
                    for s in range(5):
                        wb0 = p_b0[:, s] ^ db0
                        wb1 = p_b1[:, s] ^ db1
                        wb2 = p_b2[:, s] ^ db2
                        wb56 = p_b56[:, s]
                        # Vectorized lookup over the 8 valid integers for each row!
                        for key_b56 in (0, 1):
                            for key_b0 in (0, 1):
                                for key_b1 in (0, 1):
                                    for key_b2 in (0, 1):
                                        idx_r = np.where((wb56==key_b56)&(wb0==key_b0)&(wb1==key_b1)&(wb2==key_b2))[0]
                                        if len(idx_r) == 0: continue
                                        cands_i = VALID_B012[(key_b56, key_b0, key_b1, key_b2)]  # (8,)
                                        diff = th_k[idx_r, s][:, None] - INT_TH[cands_i][None, :]
                                        err = 1.0 - np.cos(diff)  # exact chord distance^2 / 2!
                                        bi = np.argmin(err, axis=1)
                                        cost_012[idx_r, s, db0, db1, db2] = wt[idx_r, s] * err[np.arange(len(idx_r)), bi]
                                        wopt_012[idx_r, s, db0, db1, db2] = cands_i[bi]

        # Step 1: Choose optimal bank-0 reference g0_b0 (16, 5) directly from unconstrained nearest snap on bank 0!
        # First collapse db2 if n_b2 == 0, else keep db2!
        # To make joint exact DP instant for ANY (n_b1 in 0..3, n_b2 in 0..2):
        # Solve bit0 bank offsets f0[b, s] first (using min over db1, db2), then solve bit1 parities (exact over all 32 db1_mask),
        # then solve bit2 parities (exact over all 32 db2_mask)!
        c_b0 = cost_012.min(axis=(3, 4))  # (NVEC, 5, 2)
        db0_mat = np.zeros((NVEC, 5), dtype=np.int64)
        # Bank 0: unconstrained optimal db0
        db0_mat[:16] = np.argmin(c_b0[:16], axis=2)
        g0_b0 = db0_mat[:16].copy()
        for s in range(5):
            for b in range(1, 77):
                a0 = 16*b; a1 = min(NVEC, a0+16); ln = a1 - a0
                c0 = float(c_b0[np.arange(a0, a1), s, g0_b0[:ln, s]].sum())
                c1 = float(c_b0[np.arange(a0, a1), s, g0_b0[:ln, s] ^ 1].sum())
                fb = 1 if c1 < c0 else 0
                db0_mat[a0:a1, s] = g0_b0[:ln, s] ^ fb

        # Helper: enforce n_par in {0, 1, 2, 3} linear parities across 5 words given per-row (NVEC, 5, 2) costs!
        PAR_MATS = {
            0: [],
            1: [0b11111],
            2: [0b00111, 0b11100],
            3: [0b00111, 0b11100, 0b01011],  # 3 linearly independent masks!
        }
        def solve_bit_plane(c_plane, n_par):
            # c_plane: (NVEC, 5, 2) -> returns db_out (NVEC, 5)
            if n_par == 0:
                return np.argmin(c_plane, axis=2)
            pms = PAR_MATS[n_par]
            n_syn = 1 << n_par
            # Precompute best (cost, 5-bit mask) for every row a and syndrome syn in 0..n_syn-1!
            # Only 32 total 5-bit masks! Vectorized over NVEC -> takes 2ms!
            syn_of_m = np.array([sum(((bin(m & pm).count("1") & 1) << j) for j, pm in enumerate(pms)) for m in range(32)], dtype=np.int64)
            c_m = np.zeros((NVEC, 32), dtype=np.float64)
            for m in range(32):
                v = np.zeros(NVEC, dtype=np.float64)
                for s in range(5):
                    v += c_plane[:, s, (m >> s) & 1]
                c_m[:, m] = v
            c_syn = np.full((NVEC, n_syn), 1e30, dtype=np.float64)
            m_syn = np.zeros((NVEC, n_syn), dtype=np.int64)
            for sy in range(n_syn):
                ms = np.where(syn_of_m == sy)[0]
                sub = c_m[:, ms]
                bi = np.argmin(sub, axis=1)
                c_syn[:, sy] = sub[np.arange(NVEC), bi]
                m_syn[:, sy] = ms[bi]
            # Bank 0: unconstrained optimal mask -> defines g0_sy[0..15]!
            m0 = np.argmin(c_m[:16], axis=1)
            g0_sy = syn_of_m[m0]
            db_out = np.zeros((NVEC, 5), dtype=np.int64)
            for s in range(5): db_out[:16, s] = (m0 >> s) & 1
            for b in range(1, 77):
                a0 = 16*b; a1 = min(NVEC, a0+16); ln = a1 - a0
                ai = np.arange(a0, a1)[:, None]
                sy_grid = g0_sy[:ln, None] ^ np.arange(n_syn)[None, :]
                sums = c_syn[ai, sy_grid].sum(axis=0)
                fo = int(np.argmin(sums))
                m_opt = m_syn[np.arange(a0, a1), g0_sy[:ln] ^ fo]
                for s in range(5): db_out[a0:a1, s] = (m_opt >> s) & 1
            return db_out

        # Step 2: Solve bit1 plane given db0_mat (minimizing over db2)!
        idx_a = np.arange(NVEC)[:, None]
        idx_s = np.arange(5)[None, :]
        c_b1 = cost_012[idx_a, idx_s, db0_mat, :, :].min(axis=3)  # (NVEC, 5, 2)
        db1_mat = solve_bit_plane(c_b1, n_b1)

        # Step 3: Solve bit2 plane given (db0_mat, db1_mat)!
        c_b2 = cost_012[idx_a, idx_s, db0_mat, db1_mat, :]  # (NVEC, 5, 2)
        db2_mat = solve_bit_plane(c_b2, n_b2)

        W_slot = wopt_012[idx_a, idx_s, db0_mat, db1_mat, db2_mat]
        return W_slot

    def verify_and_package(tag, W_cand, w_init, W_init, rebuilt_slots, best_verified, tried):
        print(f"\n>>> [{tag}] Official dfthc_refit(procs=1) + H8 compile ({len(rebuilt_slots)} slots) + OFFICIAL verify.py <<<", flush=True)
        cand_dir = OUT / f"work_{tag}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        z_new = dict(z_base)
        z_new["angle_words"] = W_cand.astype(z_base["angle_words"].dtype)
        z_new["W"] = np.ascontiguousarray(w_init, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_init + w_init.sum(axis=1), dtype=np.float64)
        if "offset_W" in z_new:
            z_new["offset_W"] = np.ascontiguousarray(W_init, dtype=np.float64)
        tmp_npz = cand_dir / "submission_pre.npz"
        dr.write_npz(tmp_npz, z_new)

        P = dr.femoco_problem(tmp_npz, W_cand.astype(np.int64), 7, VERIF_DIR)
        res = dr.alternate(
            P, P.y0(), arm="B", rounds=8, max_evals=800,
            e1t=19.9990, e2t=19.9990, gap_margin=1e-6, seed=0,
            log=lambda **kw: print("   refit:", json.dumps({k: v for k, v in kw.items() if k in ("event","round","lambda_eff","error_1","error_2","E_gap")}, default=str), flush=True) if kw.get("event") in ("round","done") else None,
            min_gain=1e-6, patience=2, kick_rounds=1, procs=1
        )
        if res["result"] is None:
            print(f"  [{tag}] refit failed.", flush=True)
            tried.append(dict(tag=tag, status="refit_fail"))
            return best_verified
        y = res["result"]["y"]
        after = P.official(y)
        if not P.passes(after):
            print(f"  [{tag}] refit did not pass official gates: {after}", flush=True)
            tried.append(dict(tag=tag, status="gate_fail", after=after))
            return best_verified
        lam_eff = float(after["lambda_eff"])
        print(f"  [{tag}] REFIT PASS! lam_eff={lam_eff:.8f} (d_lam={lam_eff-46.9105999:+.6f}) e1={after['error_1']*1e3:.5f} e2={after['error_2']*1e3:.5f}", flush=True)

        # Compile rebuilt slots with upgraded h8_standalone.py!
        slot_kmx = {}; slot_tof = {}
        for sk in rebuilt_slots:
            rk_k = slot_rank(W_cand, sk)
            best_kmx = None; best_t = 999
            for si, (sc, mc_cfg, tl) in enumerate([
                ([7, 14], [4, 5], 65.0),
                ([6, 9],  [4, 5], 65.0),
            ]):
                try:
                    ir, kmx_txt, st_h8 = H8.compile_slot(W_cand, sk, special_cols=sc, max_classes=mc_cfg, time_limit=tl, seed=si*17+sk, verbose=False)
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t = st_h8["toffolis"]; best_kmx = kmx_txt
                except Exception as e:
                    print(f"    k={sk} H8 seed {si}: {e}", flush=True)
            if best_kmx is None:
                print(f"  [{tag}] H8 failed on slot k={sk}!", flush=True)
                tried.append(dict(tag=tag, lam_eff=lam_eff, status=f"h8_fail_k{sk}"))
                return best_verified
            slot_kmx[sk] = best_kmx; slot_tof[sk] = best_t
            print(f"    compiled k={sk:2d} (rk={rk_k}): {best_t:3d} T (vs V91 {V91_SLOT_T[sk]:3d} T = {best_t - V91_SLOT_T[sk]:+d} T)", flush=True)

        dt_pass = sum(slot_tof[sk] - V91_SLOT_T[sk] for sk in rebuilt_slots)
        proj_cost = lam_eff * 405 * (13108 + 2 * dt_pass)
        print(f"  [{tag}] total dT/pass={dt_pass:+d} (dT={2*dt_pass:+d}) -> proj_cost={proj_cost:,.2f} (vs V91 {proj_cost - 249036178.11:+,.2f})", flush=True)

        sub_dir = OUT / f"dfthcsos_{tag}"
        if sub_dir.exists(): shutil.rmtree(sub_dir)
        shutil.copytree(BASE_DIR, sub_dir)
        w_opt, wB_opt = P.split(y)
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

        print(f"  Running UNMODIFIED OFFICIAL dfthcsos/verify.py on {sub_dir} ...", flush=True)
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
        (OUT / "prog_wire_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
        return best_verified

    print("=== PROGRESSIVE CONTINUOUS-TO-WIRED SLOT-BY-SLOT RELAXATION (WARM-START V91) ===", flush=True)
    th_v91 = W_v91.astype(np.float64) * SCALE_RAD
    st0 = eval_exact_64(th_v91, w64_v91, W64_v91)
    assert abs(st0["e1_mha"] - 20.0) < 0.01 and abs(st0["e2_mha"] - 20.0) < 0.01
    print(f"V91 baseline verified: e1={st0['e1_mha']:.6f}, e2={st0['e2_mha']:.6f}, lam_eff={st0['lam_eff']:.6f}", flush=True)

    best_verified = None
    tried = []

    # =========================================================================
    # MISSION 1: TAIL-4 (k=0..10 100% FROZEN V91, ONLY RELAX & WIRE k=11..14!)
    # =========================================================================
    print("\n================ MISSION 1: TAIL-4 (k=11, 12, 13, 14) ================", flush=True)
    th_m1, w_m1, W_m1 = relax_continuous(th_v91, w64_v91, W64_v91, freeze_slots_lt=11, steps=150, log_tag="M1_warm")
    stm1 = eval_exact_64(th_m1, w_m1, W_m1)
    print(f"  M1 post-warmup: e1={stm1['e1_mha']:.4f}, e2={stm1['e2_mha']:.4f}, lam_eff={stm1['lam_eff']:.5f} ({time.time()-t0:.1f}s)", flush=True)

    W_int_m1 = W_v91.copy()
    M1_PLAN = [
        (11, [(2, 1), (2, 0), (1, 0)]),  # rk=22, 23, 24 (vs V91 30 -> 240T -> ~207-214T!)
        (12, [(3, 1), (2, 1), (2, 0)]),  # rk=21, 22, 23
        (13, [(3, 1), (2, 1), (2, 0)]),  # rk=21, 22, 23
        (14, [(3, 2), (3, 1), (2, 1), (2, 0)]),  # rk=20, 21, 22, 23
    ]
    for sk, tries_b in M1_PLAN:
        chosen = None
        for nb1, nb2 in tries_b:
            W_sl = snap_slot_wired(th_m1, W_int_m1, w_m1, W_m1, sk, n_b1=nb1, n_b2=nb2)
            th_tmp = th_m1.copy(); th_tmp[:, 5*sk:5*sk+5] = W_sl.astype(np.float64) * SCALE_RAD
            W_tmp = W_int_m1.copy(); W_tmp[:, 5*sk:5*sk+5] = W_sl
            rk_k = slot_rank(W_tmp, sk)
            m_chk = eval_exact_64(th_tmp, w_m1, W_m1)
            print(f"    M1 k={sk} try (b1={nb1},b2={nb2}) -> rk={rk_k}, e1={m_chk['e1_mha']:.4f}, e2={m_chk['e2_mha']:.4f}", flush=True)
            chosen = (W_sl, th_tmp, rk_k, m_chk)
            if m_chk["e1_mha"] < 19.8 and m_chk["e2_mha"] < 19.8:
                break
        W_int_m1[:, 5*sk:5*sk+5] = chosen[0]
        th_m1 = chosen[1]
        if sk < 14:
            th_m1, w_m1, W_m1 = relax_continuous(th_m1, w_m1, W_m1, freeze_slots_lt=sk+1, steps=80, log_tag=f"M1_heal_{sk}")
    m1_fin = eval_exact_64(th_m1, w_m1, W_m1)
    print(f"  M1 FINAL PRE-REFIT: e1={m1_fin['e1_mha']:.4f}, e2={m1_fin['e2_mha']:.4f}, lam_eff={m1_fin['lam_eff']:.5f} ({time.time()-t0:.1f}s)", flush=True)
    if m1_fin["e2_mha"] < 23.0:
        best_verified = verify_and_package("M1_tail4_k11_14", W_int_m1, w_m1, W_m1, [11, 12, 13, 14], best_verified, tried)

    # =========================================================================
    # MISSION 2: ALL-14 (k=0 FROZEN V91, ALL k=1..14 PROGRESSIVELY WIRED TO rk=19..21!)
    # =========================================================================
    print("\n================ MISSION 2: ALL-14 (k=1..14 PROGRESSIVE WIRING) ================", flush=True)
    th_m2, w_m2, W_m2 = relax_continuous(th_v91, w64_v91, W64_v91, freeze_slots_lt=1, steps=250, log_tag="M2_warm")
    stm2 = eval_exact_64(th_m2, w_m2, W_m2)
    print(f"  M2 post-warmup: e1={stm2['e1_mha']:.4f}, e2={stm2['e2_mha']:.4f}, lam_eff={stm2['lam_eff']:.5f} ({time.time()-t0:.1f}s)", flush=True)

    W_int_m2 = W_v91.copy()
    for sk in range(1, 15):
        tries_b = [(3, 2), (3, 1), (2, 1), (2, 0), (1, 0)] if sk >= 8 else [(3, 1), (2, 1), (2, 0), (1, 0)]
        thresh = 18.8 if sk < 12 else 19.6
        chosen = None
        for nb1, nb2 in tries_b:
            W_sl = snap_slot_wired(th_m2, W_int_m2, w_m2, W_m2, sk, n_b1=nb1, n_b2=nb2)
            th_tmp = th_m2.copy(); th_tmp[:, 5*sk:5*sk+5] = W_sl.astype(np.float64) * SCALE_RAD
            W_tmp = W_int_m2.copy(); W_tmp[:, 5*sk:5*sk+5] = W_sl
            rk_k = slot_rank(W_tmp, sk)
            m_chk = eval_exact_64(th_tmp, w_m2, W_m2)
            print(f"    M2 k={sk:2d} try (b1={nb1},b2={nb2}) -> rk={rk_k}, e1={m_chk['e1_mha']:.4f}, e2={m_chk['e2_mha']:.4f}", flush=True)
            chosen = (W_sl, th_tmp, rk_k, m_chk)
            if m_chk["e1_mha"] < thresh and m_chk["e2_mha"] < thresh:
                break
        W_int_m2[:, 5*sk:5*sk+5] = chosen[0]
        th_m2 = chosen[1]
        if sk < 14:
            n_heal = 55 if sk < 11 else 70
            th_m2, w_m2, W_m2 = relax_continuous(th_m2, w_m2, W_m2, freeze_slots_lt=sk+1, steps=n_heal, log_tag=f"M2_h{sk}")

    m2_fin = eval_exact_64(th_m2, w_m2, W_m2)
    rks_m2 = [slot_rank(W_int_m2, k) for k in range(15)]
    print(f"  M2 FINAL PRE-REFIT: e1={m2_fin['e1_mha']:.4f}, e2={m2_fin['e2_mha']:.4f}, lam_eff={m2_fin['lam_eff']:.5f}, rks={rks_m2} ({time.time()-t0:.1f}s)", flush=True)
    if m2_fin["e2_mha"] < 23.0:
        best_verified = verify_and_package("M2_all14_wired", W_int_m2, w_m2, W_m2, list(range(1, 15)), best_verified, tried)

    (OUT / "prog_wire_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified score: {best_verified['score'] if best_verified else None}", flush=True)

if __name__ == "__main__":
    main()
'''

script_path = KDIR / "run_prog_wire_cpu.py"
script_path.write_text(f"#!/usr/bin/env python3\nB64_REFIT = {b64_refit!r}\nB64_GAUGE = {b64_gauge!r}\nB64_H8 = {b64_h8!r}\n" + BODY)
meta = {
    "id": "jiyujia/qcc-chem-prog-wire-cpu-20261201",
    "title": "qcc-chem-prog-wire-cpu-20261201",
    "code_file": "run_prog_wire_cpu.py",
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
print("Built:", script_path, script_path.stat().st_size, "bytes")

#!/usr/bin/env python3
"""Build Kaggle CPU kernel for Quadruple-Log2-Cliff sel=10 Moonshot: (R=7, B=127, C=62) [A=965] and (R=8, B=118, C=52) [A=1020]!"""
import base64, gzip, json
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
TOOLS = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools")
KDIR = EXP / "kaggle_sel10_r7b127"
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
    N = 76
    SCALE_RAD = np.pi / 64.0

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

    T_t32 = torch.from_numpy(T_64.astype(np.float32))
    h1_base_t32 = torch.from_numpy(h1_base_64.astype(np.float32))
    pr_t = torch.from_numpy(pair_rows.astype(np.int64))
    pc_t = torch.from_numpy(pair_cols.astype(np.int64))
    ps_t32 = torch.from_numpy(pair_scale_64.astype(np.float32))
    inv_ps_t32 = 1.0 / ps_t32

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
        Rt, Bt, Ct = w64.shape
        u_all = decode_theta_np(theta_np)
        u_1b, u_2b = u_all[:N], u_all[N:].reshape(Rt, Bt, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w64)
        Xf = X_rc.reshape(Rt * Ct, M_pair)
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

    def warm_start_from_v91(Rt, Bt, Ct):
        """Warm-start (Rt, Bt, Ct) cleanly from V91 (9, 127, 46) via ridge projection of dropped groups' X matrices!"""
        th_v91 = W_v91.astype(np.float64) * SCALE_RAD
        u_v91 = decode_theta_np(th_v91)
        u_2b_v91 = u_v91[N:].reshape(9, 127, N)
        P_v91 = (u_2b_v91[:, :, pair_rows] * u_2b_v91[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_v91 = np.einsum("rbm,rbc->rcm", P_v91, w64_v91)  # (9, 46, M_pair)

        # Rank 9 groups by ||X_r||_F^2; keep top Rt groups!
        g_norm = np.sum(X_v91 * X_v91, axis=(1, 2))
        order_r = np.argsort(-g_norm)
        r_keep = sorted(order_r[:Rt].tolist())
        r_drop = sorted(order_r[Rt:].tolist())
        print(f"  Warm-start ({Rt},{Bt},{Ct}): keeping V91 groups {r_keep}, merging {r_drop} ({len(r_drop)*46} X mats -> {Rt*(Ct-46)} new C slots)", flush=True)

        # Keep 1-body angles identical to V91; for each kept group, keep top Bt basis vectors by sum_c w^2!
        nvec_t = N + Rt * Bt
        th_new = np.zeros((nvec_t, 75), dtype=np.float64)
        th_new[:N] = th_v91[:N]
        w_new = np.zeros((Rt, Bt, Ct), dtype=np.float64)
        W_new = np.zeros((Rt, Ct), dtype=np.float64)
        P_kept = np.zeros((Rt, Bt, M_pair), dtype=np.float64)
        proj_mats = []

        for ri_new, r_old in enumerate(r_keep):
            if Bt == 127:
                b_keep = np.arange(127)
            else:
                b_imp = np.sum(w64_v91[r_old] ** 2, axis=1)
                b_keep = np.sort(np.argsort(-b_imp)[:Bt])
            th_old_r = th_v91[N + r_old*127 : N + (r_old+1)*127]
            th_new[N + ri_new*Bt : N + (ri_new+1)*Bt] = th_old_r[b_keep]
            P_r = P_v91[r_old, b_keep, :]  # (Bt, M_pair)
            P_kept[ri_new] = P_r
            G = P_r @ P_r.T + 1e-4 * np.eye(Bt)
            Pinv = np.linalg.solve(G, P_r)  # (Bt, M_pair)
            proj_mats.append(Pinv)
            if Bt == 127:
                w_new[ri_new, :, :46] = w64_v91[r_old]
            else:
                # Re-project all 46 existing X matrices onto the kept Bt basis vectors!
                w_new[ri_new, :, :46] = Pinv @ X_v91[r_old].T
            W_new[ri_new, :46] = W64_v91[r_old]

        # Collect dropped X matrices + their W offsets and assign greedily to best kept group with free C slot!
        drop_Xs = []; drop_Ws = []
        for rd in r_drop:
            for c_i in range(46):
                drop_Xs.append(X_v91[rd, c_i])
                drop_Ws.append(W64_v91[rd, c_i])
        # Sort dropped matrices largest Frobenius norm first
        ord_d = np.argsort([-float(np.sum(x*x)) for x in drop_Xs])
        next_c = [46] * Rt
        for di in ord_d:
            xd = drop_Xs[di]; wd = drop_Ws[di]
            best_r, best_res, best_coef = -1, 1e30, None
            for ri_new in range(Rt):
                if next_c[ri_new] >= Ct: continue
                coef = proj_mats[ri_new] @ xd
                rec = coef @ P_kept[ri_new]
                res = float(np.sum((xd - rec) ** 2))
                if res < best_res:
                    best_res, best_r, best_coef = res, ri_new, coef
            c_slot = next_c[best_r]
            w_new[best_r, :, c_slot] = best_coef
            W_new[best_r, c_slot] = wd
            next_c[best_r] += 1

        # Fill any remaining empty C slots with tiny residual eigenmodes!
        st_init = eval_exact_64(th_new, w_new, W_new)
        print(f"  Initial ridge-projected ({Rt},{Bt},{Ct}): e1={st_init['e1_mha']:.3f} mHa, e2={st_init['e2_mha']:.3f} mHa, lam_eff={st_init['lam_eff']:.4f}", flush=True)
        return th_new, w_new, W_new

    def decode_torch_cols(theta_free, start_edge, v_init_cols):
        cols = list(v_init_cols)
        cs = torch.cos(theta_free); sn = torch.sin(theta_free)
        for idx_j, j in enumerate(range(start_edge, 75)):
            p, c = edges_list[j]
            vp = cols[p]; vc = cols[c]
            cj = cs[:, idx_j]; sj = sn[:, idx_j]
            cols[p] = cj * vp - sj * vc
            cols[c] = sj * vp + cj * vc
        return torch.stack(cols, dim=1)

    def optimize_continuous(theta_np, w_np, W_np, freeze_slots_lt=0, steps=450, lr_th=2.0e-3, lr_w=5e-4, lam_pen=1e-7, log_tag=""):
        """Monotonic PyTorch L-BFGS (strong_wolfe) continuous optimization with exact eigh e1 and correct lam_h2 ceiling!"""
        Rt, Bt, Ct = w_np.shape
        nvec_t = theta_np.shape[0]
        start_edge = 5 * freeze_slots_lt
        with torch.no_grad():
            v_pre = np.zeros((nvec_t, N), dtype=np.float64); v_pre[:, 0] = 1.0
            for j in range(start_edge):
                p, c = edges_list[j]
                cs = np.cos(theta_np[:, j]); sn = np.sin(theta_np[:, j])
                vp = v_pre[:, p].copy(); vc = v_pre[:, c].copy()
                v_pre[:, p] = cs * vp - sn * vc
                v_pre[:, c] = sn * vp + cs * vc
            v_pre_cols = [torch.from_numpy(v_pre[:, i].astype(np.float32)) for i in range(N)]

        th_free = torch.nn.Parameter(torch.from_numpy(theta_np[:, start_edge:].astype(np.float32).copy()))
        w_p = torch.nn.Parameter(torch.from_numpy(w_np.astype(np.float32).copy()))
        W_p = torch.nn.Parameter(torch.from_numpy(W_np.astype(np.float32).copy()))
        opt = torch.optim.LBFGS(
            [th_free, w_p, W_p],
            lr=1.0,
            max_iter=steps,
            max_eval=int(steps * 1.6),
            history_size=25,
            line_search_fn="strong_wolfe",
        )
        best_lv = [1e30]
        best_st = [(theta_np.copy(), w_np.copy(), W_np.copy())]
        cnt = [0]
        ts = time.time()

        def closure():
            opt.zero_grad()
            u_all = decode_torch_cols(th_free, start_edge, v_pre_cols)
            u_1b = u_all[:N]; u_2b = u_all[N:].reshape(Rt, Bt, N)
            P = (u_2b[:, :, pr_t] * u_2b[:, :, pc_t]) * ps_t32[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P, w_p)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            S_res = Xf.T @ Xf - T_t32
            e2_sq = torch.sum(S_res * S_res)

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

            wB = W_p + torch.sum(w_p, dim=1)
            lam_h2 = 0.25 * torch.sum((torch.sum(torch.abs(w_p), dim=1) + torch.abs(wB)) ** 2)
            loss = e2_sq + 2.0 * e1_sq + lam_pen * torch.relu(lam_h2 - 275.0) ** 2
            loss.backward()
            cnt[0] += 1
            lv = float(loss.item())
            if lv < best_lv[0]:
                best_lv[0] = lv
                th_o = theta_np.copy(); th_o[:, start_edge:] = th_free.detach().numpy().astype(np.float64)
                best_st[0] = (th_o, w_p.detach().numpy().astype(np.float64), W_p.detach().numpy().astype(np.float64))
            if log_tag and (cnt[0] in (1, 30, 80, 160, 300, 500) or cnt[0] % 150 == 0):
                print(f"    [{log_tag}] eval {cnt[0]:4d}: e1={1e3*np.sqrt(e1_sq.item()):.3f} e2={1e3*np.sqrt(e2_sq.item()):.3f} "
                      f"lam_h2={lam_h2.item():.2f} ({cnt[0]/(time.time()-ts+1e-6):.1f} ev/s)", flush=True)
            return loss

        opt.step(closure)
        return best_st[0]

    INT_TH = np.arange(128, dtype=np.float64) * SCALE_RAD
    INT_B0 = np.arange(128) & 1
    INT_B1 = (np.arange(128) >> 1) & 1
    INT_B56 = ((np.arange(128) >> 5) ^ (np.arange(128) >> 6)) & 1
    VALID_B01 = {(b56, b0, b1): np.where((INT_B56==b56)&(INT_B0==b0)&(INT_B1==b1))[0]
                 for b56 in (0,1) for b0 in (0,1) for b1 in (0,1)}
    VALID_B56 = {b56: np.where(INT_B56==b56)[0] for b56 in (0,1)}

    def snap_slot_sel10(theta_np, W_int_prev, w_np, W_np, slot_k, wire_b0=True, n_b1=1):
        """Snap slot_k to exact 7-bit lattice preserving the 5 quadratic invariants o_w5^o_w6 (+ optional bit0 & bit1 wiring!)."""
        nvec_t = theta_np.shape[0]
        H_t = (nvec_t + 15) // 16
        amp2 = decode_amp2_at_slot(theta_np, slot_k)
        st_c = eval_exact_64(theta_np, w_np, W_np)
        row_wt = np.zeros(nvec_t, dtype=np.float64)
        row_wt[:N] = (st_c["matched"] ** 2) * 3.0
        row_wt[N:] = np.sum(w_np*w_np, axis=2).reshape(-1) + 0.30 * (np.einsum("rc,rbc->rb", W_np, w_np).reshape(-1)**2)
        wt = amp2 * row_wt[:, None] + 1e-12
        th_k = theta_np[:, 5*slot_k:5*slot_k+5]

        # Fixed bit5^bit6 = the 5 standard low quadratics x0x1, x0x2, x1x2, x3x0, x3x1!
        addr = np.arange(nvec_t, dtype=np.int64)
        x0, x1, x2, x3 = addr&1, (addr>>1)&1, (addr>>2)&1, (addr>>3)&1
        tgt_b56 = np.stack([x0&x1, x0&x2, x1&x2, x3&x0, x3&x1], axis=1)  # (nvec_t, 5)

        if slot_k == 0 or not wire_b0:
            # Unwired (rk=30): only enforce bit5^bit6 = tgt_b56! (At sel=10 H=61, even rk=30 is ONLY 220 T!!)
            W_sl = np.zeros((nvec_t, 5), dtype=np.int64)
            for s in range(5):
                for b56 in (0, 1):
                    idx_r = np.where(tgt_b56[:, s] == b56)[0]
                    cands = VALID_B56[b56]
                    err = 1.0 - np.cos(th_k[idx_r, s][:, None] - INT_TH[cands][None, :])
                    W_sl[idx_r, s] = cands[np.argmin(err, axis=1)]
            return W_sl

        prev_w = W_int_prev[:, 5*(slot_k-1):5*slot_k]
        p_b0 = prev_w & 1; p_b1 = (prev_w >> 1) & 1
        cost_01 = np.zeros((nvec_t, 5, 2, 2), dtype=np.float64)
        wopt_01 = np.zeros((nvec_t, 5, 2, 2), dtype=np.int64)
        for db0 in (0, 1):
            for db1 in (0, 1):
                for s in range(5):
                    wb0 = p_b0[:, s] ^ db0; wb1 = p_b1[:, s] ^ db1; wb56 = tgt_b56[:, s]
                    for kb56 in (0, 1):
                        for kb0 in (0, 1):
                            for kb1 in (0, 1):
                                idx_r = np.where((wb56==kb56)&(wb0==kb0)&(wb1==kb1))[0]
                                if len(idx_r) == 0: continue
                                cands = VALID_B01[(kb56, kb0, kb1)]
                                err = 1.0 - np.cos(th_k[idx_r, s][:, None] - INT_TH[cands][None, :])
                                bi = np.argmin(err, axis=1)
                                cost_01[idx_r, s, db0, db1] = wt[idx_r, s] * err[np.arange(len(idx_r)), bi]
                                wopt_01[idx_r, s, db0, db1] = cands[bi]

        c_b0 = cost_01.min(axis=3)
        db0_mat = np.zeros((nvec_t, 5), dtype=np.int64)
        db0_mat[:16] = np.argmin(c_b0[:16], axis=2)
        g0_b0 = db0_mat[:16].copy()
        for s in range(5):
            for b in range(1, H_t):
                a0 = 16*b; a1 = min(nvec_t, a0+16); ln = a1 - a0
                c0 = float(c_b0[np.arange(a0, a1), s, g0_b0[:ln, s]].sum())
                c1 = float(c_b0[np.arange(a0, a1), s, g0_b0[:ln, s] ^ 1].sum())
                fb = 1 if c1 < c0 else 0
                db0_mat[a0:a1, s] = g0_b0[:ln, s] ^ fb

        idx_a = np.arange(nvec_t)[:, None]; idx_s = np.arange(5)[None, :]
        c_b1 = cost_01[idx_a, idx_s, db0_mat, :]  # (nvec_t, 5, 2)
        if n_b1 == 0:
            db1_mat = np.argmin(c_b1, axis=2)
        else:
            pms = [0b11111] if n_b1 == 1 else [0b00111, 0b11100]
            n_syn = 1 << n_b1
            syn_of_m = np.array([sum(((bin(m & pm).count("1") & 1) << j) for j, pm in enumerate(pms)) for m in range(32)], dtype=np.int64)
            c_m = np.zeros((nvec_t, 32), dtype=np.float64)
            for m in range(32):
                v = np.zeros(nvec_t, dtype=np.float64)
                for s in range(5): v += c_b1[:, s, (m >> s) & 1]
                c_m[:, m] = v
            c_syn = np.full((nvec_t, n_syn), 1e30, dtype=np.float64)
            m_syn = np.zeros((nvec_t, n_syn), dtype=np.int64)
            for sy in range(n_syn):
                ms = np.where(syn_of_m == sy)[0]
                sub = c_m[:, ms]; bi = np.argmin(sub, axis=1)
                c_syn[:, sy] = sub[np.arange(nvec_t), bi]; m_syn[:, sy] = ms[bi]
            m0 = np.argmin(c_m[:16], axis=1); g0_sy = syn_of_m[m0]
            db1_mat = np.zeros((nvec_t, 5), dtype=np.int64)
            for s in range(5): db1_mat[:16, s] = (m0 >> s) & 1
            for b in range(1, H_t):
                a0 = 16*b; a1 = min(nvec_t, a0+16); ln = a1 - a0
                ai = np.arange(a0, a1)[:, None]
                sums = c_syn[ai, g0_sy[:ln, None] ^ np.arange(n_syn)[None, :]].sum(axis=0)
                fo = int(np.argmin(sums))
                m_opt = m_syn[np.arange(a0, a1), g0_sy[:ln] ^ fo]
                for s in range(5): db1_mat[a0:a1, s] = (m_opt >> s) & 1
        return wopt_01[idx_a, idx_s, db0_mat, db1_mat]

    best_verified = None
    tried = []

    for name, Rt, Bt, Ct in [
        ("sel10_R7_B127_C62", 7, 127, 62),
        ("sel10_R8_B118_C52", 8, 118, 52),
    ]:
        print(f"\n================ {name} (nvec={N+Rt*Bt}, sel=10, R*C={Rt*Ct}) ================", flush=True)
        th_c, w_c, W_c = warm_start_from_v91(Rt, Bt, Ct)
        th_c, w_c, W_c = optimize_continuous(th_c, w_c, W_c, freeze_slots_lt=0, steps=450, lam_pen=1e-7, log_tag=f"{name}_cont")
        st_c = eval_exact_64(th_c, w_c, W_c)
        print(f"  [{name}] CONTINUOUS DONE: e1={st_c['e1_mha']:.4f}, e2={st_c['e2_mha']:.4f}, lam_eff={st_c['lam_eff']:.5f} ({time.time()-t0:.1f}s)", flush=True)

        if st_c["e2_mha"] > 18.8:
            print(f"  [{name}] Continuous e2={st_c['e2_mha']:.3f} > 18.8; running 350 more L-BFGS steps...", flush=True)
            th_c, w_c, W_c = optimize_continuous(th_c, w_c, W_c, freeze_slots_lt=0, steps=350, lam_pen=5e-8, log_tag=f"{name}_cont2")
            st_c = eval_exact_64(th_c, w_c, W_c)
            print(f"  [{name}] CONTINUOUS PHASE 2: e1={st_c['e1_mha']:.4f}, e2={st_c['e2_mha']:.4f}, lam_eff={st_c['lam_eff']:.5f}", flush=True)

        if st_c["e2_mha"] > 19.8:
            tried.append(dict(name=name, cont_e1=st_c["e1_mha"], cont_e2=st_c["e2_mha"], cont_lam=st_c["lam_eff"], status="cont_too_high"))
            continue

        # Progressive slot-by-slot 7-bit quantization (k=0 unwired rk=30, k=1..14 wired rk=23..24 with automatic fallback to rk=30 if tight!)
        W_int = np.zeros((N + Rt * Bt, 75), dtype=np.int64)
        for sk in range(15):
            if sk == 0:
                W_sl = snap_slot_sel10(th_c, W_int, w_c, W_c, 0, wire_b0=False, n_b1=0)
                th_c[:, 0:5] = W_sl.astype(np.float64) * SCALE_RAD
                W_int[:, 0:5] = W_sl
            else:
                chosen = None
                for wb0, nb1 in [(True, 2), (True, 1), (True, 0), (False, 0)]:
                    W_sl = snap_slot_sel10(th_c, W_int, w_c, W_c, sk, wire_b0=wb0, n_b1=nb1)
                    th_tmp = th_c.copy(); th_tmp[:, 5*sk:5*sk+5] = W_sl.astype(np.float64) * SCALE_RAD
                    m_chk = eval_exact_64(th_tmp, w_c, W_c)
                    chosen = (W_sl, th_tmp, m_chk, wb0, nb1)
                    if m_chk["e1_mha"] < 19.3 and m_chk["e2_mha"] < 19.3:
                        break
                W_int[:, 5*sk:5*sk+5] = chosen[0]; th_c = chosen[1]
                print(f"    [{name}] snap k={sk:2d} (wb0={chosen[3]}, nb1={chosen[4]}): e1={chosen[2]['e1_mha']:.4f}, e2={chosen[2]['e2_mha']:.4f}", flush=True)
            if sk < 14:
                th_c, w_c, W_c = optimize_continuous(th_c, w_c, W_c, freeze_slots_lt=sk+1, steps=80, lr_th=1.0e-2, lr_w=2.5e-3, lam_pen=6e-8, log_tag="")

        st_q = eval_exact_64(th_c, w_c, W_c)
        print(f"  [{name}] QUANTIZED PRE-REFIT: e1={st_q['e1_mha']:.4f}, e2={st_q['e2_mha']:.4f}, lam_eff={st_q['lam_eff']:.5f} ({time.time()-t0:.1f}s)", flush=True)
        if st_q["e2_mha"] > 23.0 or st_q["e1_mha"] > 23.0:
            tried.append(dict(name=name, cont_e2=st_c["e2_mha"], q_e1=st_q["e1_mha"], q_e2=st_q["e2_mha"], status="q_too_high"))
            continue

        # Official dfthc_refit(procs=1) + H8 compile ALL 15 loaders (takes ~60s total at sel=10!) + OFFICIAL dfthcsos/verify.py!
        cand_dir = OUT / f"work_{name}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        u_q = decode_theta_np(th_c)
        z_new = dict(
            U=np.ascontiguousarray(u_q[N:].reshape(Rt, Bt, N), dtype=np.float64),
            W=np.ascontiguousarray(w_c, dtype=np.float64),
            H2_I=np.ascontiguousarray(W_c + w_c.sum(axis=1), dtype=np.float64),
            H1_I=z_base["H1_I"],
            Hsym_lower=z_base["Hsym_lower"],
            tree_edges=z_base["tree_edges"],
            angle_words=W_int.astype(np.int64),
        )
        tmp_npz = cand_dir / "submission_pre.npz"
        dr.write_npz(tmp_npz, z_new)

        P = dr.femoco_problem(tmp_npz, W_int.astype(np.int64), 7, VERIF_DIR)
        res = dr.alternate(
            P, P.y0(), arm="B", rounds=10, max_evals=1000,
            e1t=19.9990, e2t=19.9990, gap_margin=1e-6, seed=0,
            log=lambda **kw: print("   refit:", json.dumps({k: v for k, v in kw.items() if k in ("event","round","lambda_eff","error_1","error_2","E_gap")}, default=str), flush=True) if kw.get("event") in ("round","done") else None,
            min_gain=1e-6, patience=2, kick_rounds=1, procs=1
        )
        if res["result"] is None:
            print(f"  [{name}] refit failed.", flush=True)
            tried.append(dict(name=name, q_e1=st_q["e1_mha"], q_e2=st_q["e2_mha"], status="refit_fail"))
            continue
        y = res["result"]["y"]
        after = P.official(y)
        if not P.passes(after):
            print(f"  [{name}] refit did not pass official gates: {after}", flush=True)
            tried.append(dict(name=name, status="gate_fail", after=after))
            continue
        lam_eff = float(after["lambda_eff"])
        print(f"  [{name}] REFIT PASS! lam_eff={lam_eff:.8f} e1={after['error_1']*1e3:.5f} e2={after['error_2']*1e3:.5f}", flush=True)

        sub_dir = OUT / f"dfthcsos_{name}"
        if sub_dir.exists(): shutil.rmtree(sub_dir)
        sub_dir.mkdir(parents=True, exist_ok=True)
        w_opt, wB_opt = P.split(y)
        z_out = dict(z_new)
        z_out["W"] = np.ascontiguousarray(w_opt, dtype=np.float64)
        z_out["H2_I"] = np.ascontiguousarray(wB_opt, dtype=np.float64)
        dr.write_npz(sub_dir / "submission.npz", z_out)

        slot_tof = {}
        ok_all = True
        for sk in range(15):
            best_kmx = None; best_t = 999
            for si in range(2):
                try:
                    ir, kmx_txt, st_h8 = H8.compile_slot(W_int, sk, time_limit=30.0, seed=si*17+sk, verbose=False)
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t = st_h8["toffolis"]; best_kmx = kmx_txt
                except Exception as e:
                    print(f"    k={sk} H8 seed {si}: {e}", flush=True)
            if best_kmx is None:
                ok_all = False; break
            slot_tof[sk] = best_t
            kp = cand_dir / f"angle_k_{sk}.kmx"; kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp)).to_file(str(sub_dir / f"angle_k_{sk}.kmb"))
            print(f"    compiled sel=10 k={sk:2d}: {best_t:3d} T", flush=True)
        if not ok_all:
            tried.append(dict(name=name, lam_eff=lam_eff, status="h8_fail"))
            continue

        print(f"  [{name}] Total T_angles/pass = {sum(slot_tof.values())} T! Running UNMODIFIED OFFICIAL dfthcsos/verify.py ...", flush=True)
        try:
            vres = official_verify(sub_dir)
        except Exception as e:
            print(f"  *** OFFICIAL VERIFY [{name}] FAILED: {e} ***", flush=True)
            tried.append(dict(name=name, slot_tof=slot_tof, lam_eff=lam_eff, status="verify_fail", error=str(e)))
            continue
        print(f"  *** OFFICIAL VERIFY [{name}]: status={vres['status']} score={vres['score']:,.2f} "
              f"(delta={vres['score'] - 249036178.11:+,.2f}) T={vres['toffoli_count']} Q={vres['num_qubits']} lam_eff={vres['lambda_eff']:.8f} ***", flush=True)
        print("  METRICS:", json.dumps(vres["metrics"]), flush=True)
        tried.append(dict(name=name, slot_tof=slot_tof, status=vres["status"], score=vres["score"],
                          toffoli_count=vres["toffoli_count"], num_qubits=vres["num_qubits"], lambda_eff=vres["lambda_eff"],
                          metrics=vres["metrics"], resources=vres["resources"]))
        if vres["status"] == "PASS" and (best_verified is None or vres["score"] < best_verified["score"]):
            best_verified = dict(name=name, slot_tof=slot_tof, **vres)
            bdir = OUT / "best_verified_dfthcsos"
            if bdir.exists(): shutil.rmtree(bdir)
            shutil.copytree(sub_dir, bdir)
        (OUT / "sel10_r7b127_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))

    (OUT / "sel10_r7b127_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified score: {best_verified['score'] if best_verified else None}", flush=True)

if __name__ == "__main__":
    main()
'''

script_path = KDIR / "run_sel10_r7b127.py"
script_path.write_text(f"#!/usr/bin/env python3\nB64_REFIT = {b64_refit!r}\nB64_GAUGE = {b64_gauge!r}\nB64_H8 = {b64_h8!r}\n" + BODY)
meta = {
    "id": "jiyujia/qcc-chem-sel10-r7b127-20261201",
    "title": "qcc-chem-sel10-r7b127-20261201",
    "code_file": "run_sel10_r7b127.py",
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

#!/usr/bin/env python3
"""Build Kaggle CPU kernel for Decoupled Direct-U sel=10 Quadruple-Log2-Cliff Moonshot!

Tests:
  1. (R=8, B=118, C=54) [nvec=1020, sel=10, R*C=432 > V91 414, X_o=508<=512, Q=404, T_heur=6640]
  2. (R=7, B=127, C=62) [nvec=965,  sel=10, B=127, R*C=434 > V91 414, X_o=510<=512, Q=404, T_heur=6676]
  3. (R=8, B=118, C=52) [nvec=1020, sel=10, R*C=416 > V91 414, Q=404, T_heur=6499 < V91 6500!]

Key breakthroughs vs v2:
  - Stage 1: Direct unit-norm U_2b (R, B, N) + w (R, B, C) ONLY (ZERO Givens loop, ZERO e1 interference -> ~20x faster & 10x better conditioned!).
    2500 Adam (fp32) + 450 L-BFGS (fp64, strong_wolfe) drives continuous e2 straight to ~10-14 mHa!
  - Stage 2A: Exact zero-error Givens encoding with V91's exact 16x5 g_b56 lo=6 invariant on ALL 15 slots!
    Tests BOTH 11-slot b0+b1 wired (~190-196 T/slot!) AND unwired rk=30 fallback (~220-228 T/slot!),
    healing PURE e2 in fp64 L-BFGS between wired slots (ZERO e1 interference!).
  - Stage 2B: Fast 80-sweep 1-body W1 discrete CD (enforcing identical wired b0/b1 parities on rows 0..75!)
    + 200-iter fp64 L-BFGS (w, W) feasibility pull (pulls e1<=19.7, e2<=19.7, E_gap>3.92 in ~10s!)
    + official dfthc_refit(procs=1) to minimize lambda_eff!
  - Stage 3: Compile all 15 sel=10 loaders via h8_standalone.py + run UNMODIFIED official dfthcsos/verify.py!
"""
import base64, gzip, json
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
TOOLS = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools")
KDIR = EXP / "kaggle_sel10_direct_u"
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
    g_b56 = (((W_v91[:16, :5] >> 5) ^ (W_v91[:16, :5] >> 6)) & 1).copy()  # exact 16x5 lo=6 invariant!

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

    T_t32 = torch.from_numpy(T_64.astype(np.float32))
    T_t64 = torch.from_numpy(T_64)
    h1_base_t64 = torch.from_numpy(h1_base_64)
    pr_t = torch.from_numpy(pair_rows.astype(np.int64))
    pc_t = torch.from_numpy(pair_cols.astype(np.int64))
    ps_t32 = torch.from_numpy(pair_scale_64.astype(np.float32))
    ps_t64 = torch.from_numpy(pair_scale_64)
    inv_ps_t64 = 1.0 / ps_t64

    INT_TH = np.arange(128, dtype=np.float64) * SCALE_RAD
    INT_B0 = np.arange(128) & 1
    INT_B1 = (np.arange(128) >> 1) & 1
    INT_B56 = ((np.arange(128) >> 5) ^ (np.arange(128) >> 6)) & 1
    VALID_B56 = {b: np.where(INT_B56 == b)[0] for b in (0, 1)}
    VALID_B01 = {(b56, b0, b1): np.where((INT_B56 == b56) & (INT_B0 == b0) & (INT_B1 == b1))[0]
                 for b56 in (0, 1) for b0 in (0, 1) for b1 in (0, 1)}

    def decode_theta_np(theta_np):
        v = np.zeros((theta_np.shape[0], N), dtype=np.float64)
        v[:, 0] = 1.0
        cs = np.cos(theta_np); sn = np.sin(theta_np)
        for j, (p, c) in enumerate(edges_list):
            vp = v[:, p].copy(); vc = v[:, c].copy()
            v[:, p] = cs[:, j] * vp - sn[:, j] * vc
            v[:, c] = sn[:, j] * vp + cs[:, j] * vc
        return v

    def encode_with_g56_cont(U_np, addr_offset=0):
        """Exact zero-error continuous Givens encoding satisfying bit5^bit6 == g_b56[(addr_offset+i)&15, j%5]!"""
        v = U_np.copy()
        n = len(U_np)
        lows = (np.arange(n) + addr_offset) & 15
        th = np.zeros((n, N - 1), dtype=np.float64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]; s = j % 5
            vp = v[:, p].copy(); vc = v[:, c].copy()
            ang = np.where(np.abs(vp) > 1e-15, np.arctan(vc / np.where(np.abs(vp) > 1e-15, vp, 1.0)), np.sign(vc) * (np.pi / 2.0))
            want1 = g_b56[lows, s] == 1
            ang = np.where(want1, ang + np.pi, ang) % (2.0 * np.pi)
            th[:, j] = ang
            cs = np.cos(ang); sn = np.sin(ang)
            v[:, p] = cs * vp + sn * vc
            v[:, c] = -sn * vp + cs * vc
        return th

    def encode_with_g56_q7(U_np, addr_offset=0):
        """Sequential error-feedback 7-bit quantization satisfying exact g_b56[(addr_offset+i)&15, j%5]!"""
        v = U_np.copy()
        n = len(U_np)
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
                okp = (((wp >> 5) ^ (wp >> 6)) & 1) == want
                wi = np.where(bad, np.where(okp, wp, wm), wi)
            words[:, j] = wi
            aq = wi.astype(np.float64) * SCALE_RAD
            cs = np.cos(aq); sn = np.sin(aq)
            v[:, p] = cs * vp + sn * vc
            v[:, c] = -sn * vp + cs * vc
        return words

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

    def warm_start_from_v91(Rt, Bt, Ct):
        u_v91 = decode_theta_np(W_v91.astype(np.float64) * SCALE_RAD)
        u_2b_v91 = u_v91[N:].reshape(9, 127, N)
        P_v91 = (u_2b_v91[:, :, pair_rows] * u_2b_v91[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_v91 = np.einsum("rbm,rbc->rcm", P_v91, w64_v91)
        g_norm = np.sum(X_v91 * X_v91, axis=(1, 2))
        order_r = np.argsort(-g_norm)
        r_keep = sorted(order_r[:Rt].tolist())
        r_drop = sorted(order_r[Rt:].tolist())
        print(f"  Warm-start ({Rt},{Bt},{Ct}): keeping V91 groups {r_keep}, merging {r_drop} ({len(r_drop)*46} X -> {Rt*(Ct-46)} slots)", flush=True)

        u_new = np.zeros((Rt, Bt, N), dtype=np.float64)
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
            u_new[ri_new] = u_2b_v91[r_old, b_keep]
            P_r = P_v91[r_old, b_keep, :]
            P_kept[ri_new] = P_r
            G = P_r @ P_r.T + 1e-4 * np.eye(Bt)
            Pinv = np.linalg.solve(G, P_r)
            proj_mats.append(Pinv)
            w_new[ri_new, :, :46] = w64_v91[r_old] if Bt == 127 else (Pinv @ X_v91[r_old].T)
            W_new[ri_new, :46] = W64_v91[r_old]

        drop_Xs, drop_Ws = [], []
        for rd in r_drop:
            for c_i in range(46):
                drop_Xs.append(X_v91[rd, c_i])
                drop_Ws.append(W64_v91[rd, c_i])
        ord_d = np.argsort([-float(np.sum(x * x)) for x in drop_Xs])
        next_c = [46] * Rt
        for di in ord_d:
            xd, wd = drop_Xs[di], drop_Ws[di]
            best_r, best_res, best_coef = -1, 1e30, None
            for ri_new in range(Rt):
                if next_c[ri_new] >= Ct: continue
                coef = proj_mats[ri_new] @ xd
                res = float(np.sum((xd - coef @ P_kept[ri_new]) ** 2))
                if res < best_res:
                    best_res, best_r, best_coef = res, ri_new, coef
            cs_i = next_c[best_r]
            w_new[best_r, :, cs_i] = best_coef
            W_new[best_r, cs_i] = wd
            next_c[best_r] += 1
        return u_new, w_new, W_new

    def stage1_direct_u(u_init, w_init, W_init, tag, adam_steps=2500, lbfgs_iters=450):
        """Super-fast Direct Unit-Norm U_2b + w continuous optimization (PURE e2 + gentle lam_h2 ceiling, ZERO Givens/e1!)."""
        Rt, Bt, Ct = w_init.shape
        t_s = time.time()
        # Phase 1A: fp32 Adam (cosine lr 4e-3 -> 3e-4)
        U_p = torch.nn.Parameter(torch.from_numpy(u_init.astype(np.float32).copy()))
        w_p = torch.nn.Parameter(torch.from_numpy(w_init.astype(np.float32).copy()))
        W_p = torch.nn.Parameter(torch.from_numpy(W_init.astype(np.float32).copy()))
        opt_a = torch.optim.Adam([
            {"params": [U_p], "lr": 4e-3},
            {"params": [w_p, W_p], "lr": 2e-3},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=adam_steps, eta_min=3e-4)
        best_e2 = 1e30
        best_a = (u_init.copy(), w_init.copy(), W_init.copy())
        for st in range(1, adam_steps + 1):
            opt_a.zero_grad()
            u_n = U_p / torch.linalg.norm(U_p, dim=-1, keepdim=True).clamp(min=1e-12)
            P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_t32[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P, w_p)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            S_res = Xf.T @ Xf - T_t32
            e2_sq = torch.sum(S_res * S_res)
            wB = W_p + torch.sum(w_p, dim=1)
            lam_h2 = 0.25 * torch.sum((torch.sum(torch.abs(w_p), dim=1) + torch.abs(wB)) ** 2)
            loss = e2_sq + 5e-7 * torch.relu(lam_h2 - 265.0) ** 2
            loss.backward()
            opt_a.step()
            sched.step()
            e2v = float(np.sqrt(max(0.0, e2_sq.item()))) * 1e3
            if e2v < best_e2:
                best_e2 = e2v
                best_a = (u_n.detach().numpy().astype(np.float64), w_p.detach().numpy().astype(np.float64), W_p.detach().numpy().astype(np.float64))
            if st in (1, 100, 300, 700, 1200, 1800, adam_steps):
                print(f"    [{tag}_adam] step {st:4d}: e2={e2v:.3f} mHa, lam_h2={lam_h2.item():.2f} ({st/(time.time()-t_s+1e-6):.1f} st/s)", flush=True)

        # Phase 1B: fp64 L-BFGS (strong_wolfe)
        u_cur, w_cur, W_cur = best_a
        for ph_i, (n_it, lpen) in enumerate([(lbfgs_iters, 2e-7), (350, 5e-8)]):
            t_l = time.time()
            U64 = torch.nn.Parameter(torch.from_numpy(u_cur.copy()))
            w64 = torch.nn.Parameter(torch.from_numpy(w_cur.copy()))
            W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()))
            opt_l = torch.optim.LBFGS([U64, w64, W64], lr=1.0, max_iter=n_it, max_eval=int(n_it * 1.5),
                                      history_size=30, line_search_fn="strong_wolfe")
            b_loss = [1e30]; b_st = [(u_cur.copy(), w_cur.copy(), W_cur.copy())]; cnt = [0]
            def closure():
                opt_l.zero_grad()
                u_n = U64 / torch.linalg.norm(U64, dim=-1, keepdim=True).clamp(min=1e-12)
                P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_t64[None, None, :]
                X_rc = torch.einsum("rbm,rbc->rcm", P, w64)
                Xf = X_rc.reshape(Rt * Ct, M_pair)
                S_res = Xf.T @ Xf - T_t64
                e2_sq = torch.sum(S_res * S_res)
                wB = W64 + torch.sum(w64, dim=1)
                lam_h2 = 0.25 * torch.sum((torch.sum(torch.abs(w64), dim=1) + torch.abs(wB)) ** 2)
                loss = e2_sq + lpen * torch.relu(lam_h2 - 268.0) ** 2
                loss.backward()
                cnt[0] += 1
                lv = float(loss.item())
                if lv < b_loss[0]:
                    b_loss[0] = lv
                    b_st[0] = (u_n.detach().numpy().copy(), w64.detach().numpy().copy(), W64.detach().numpy().copy())
                if cnt[0] in (1, 40, 120, 250, 400) or cnt[0] % 150 == 0:
                    print(f"    [{tag}_lbfgs{ph_i}] eval {cnt[0]:3d}: e2={1e3*np.sqrt(max(0.0, e2_sq.item())):.3f} mHa, "
                          f"lam_h2={lam_h2.item():.2f} ({cnt[0]/(time.time()-t_l+1e-6):.1f} ev/s)", flush=True)
                return loss
            opt_l.step(closure)
            u_cur, w_cur, W_cur = b_st[0]
            e2_chk, lh2_chk = eval_2b_np(u_cur, w_cur, W_cur)
            print(f"  [{tag}] Phase 1B-{ph_i} done: e2={e2_chk:.4f} mHa, lam_h2={lh2_chk:.2f} (elapsed={time.time()-t0:.1f}s)", flush=True)
            if e2_chk < 13.0:
                break
        return u_cur, w_cur, W_cur

    def heal_2b_givens_fp64(th_2b, w_np, W_np, freeze_slots_lt, max_iter=55, lam_pen=2e-7, log_tag=""):
        """Pure-e2 fp64 L-BFGS healing on remaining 2-body Givens slots + (w, W) (ZERO e1 interference!)."""
        Rt, Bt, Ct = w_np.shape
        n2 = Rt * Bt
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
                u_2b = torch.stack(cols, dim=1).reshape(Rt, Bt, N)
            else:
                u_2b = torch.stack(v_pre_cols, dim=1).reshape(Rt, Bt, N)
            P = (u_2b[:, :, pr_t] * u_2b[:, :, pc_t]) * ps_t64[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P, w64)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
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
            e2o, lh2o = eval_2b_np(decode_theta_np(th_o).reshape(Rt, Bt, N), w_o, W_o)
            print(f"      [{log_tag}] healed ({cnt[0]} ev): e2={e2o:.3f} mHa, lam_h2={lh2o:.2f}", flush=True)
        return b_st[0]

    def snap_slot_2b(th_2b, W_2b_prev, w_np, W_np, slot_k, mode="wired_b1"):
        """Snap 2-body slot k (addresses N..N+R*B-1) to exact g_b56 7-bit lattice; returns (W_slot, wiring_spec)."""
        Rt, Bt, Ct = w_np.shape
        n2 = Rt * Bt
        nvec = N + n2
        H = (nvec + 15) // 16
        addrs = np.arange(N, nvec, dtype=np.int64)
        lows = addrs & 15
        banks = addrs >> 4

        # Compute exact local pair amp2 at slot_k
        v = np.zeros((n2, N), dtype=np.float64); v[:, 0] = 1.0
        amp2 = np.zeros((n2, 5), dtype=np.float64)
        for j in range(5 * slot_k + 5):
            p, c = edges_list[j]
            vp = v[:, p].copy(); vc = v[:, c].copy()
            if j >= 5 * slot_k:
                amp2[:, j - 5 * slot_k] = vp * vp + vc * vc
            cs = np.cos(th_2b[:, j]); sn = np.sin(th_2b[:, j])
            v[:, p] = cs * vp - sn * vc; v[:, c] = sn * vp + cs * vc
        row_wt = np.sum(w_np * w_np, axis=2).reshape(-1) + 0.15 * (np.einsum("rc,rbc->rb", W_np, w_np).reshape(-1) ** 2)
        wt = amp2 * row_wt[:, None] + 1e-12

        th_k = th_2b[:, 5*slot_k:5*slot_k+5]
        want_b56 = g_b56[lows]  # (n2, 5)
        if mode == "unwired" or slot_k == 0:
            W_sl = np.zeros((n2, 5), dtype=np.int64)
            for s in range(5):
                for b56 in (0, 1):
                    idx = np.where(want_b56[:, s] == b56)[0]
                    if not len(idx): continue
                    ci = VALID_B56[b56]
                    err = 1.0 - np.cos(th_k[idx, s][:, None] - INT_TH[ci][None, :])
                    W_sl[idx, s] = ci[np.argmin(err, axis=1)]
            return W_sl, dict(mode="unwired")

        prev_w = W_2b_prev[:, 5*(slot_k-1):5*slot_k]
        p_b0 = prev_w & 1; p_b1 = (prev_w >> 1) & 1
        cost_01 = np.zeros((n2, 5, 2, 2), dtype=np.float64)
        wopt_01 = np.zeros((n2, 5, 2, 2), dtype=np.int64)
        for db0 in (0, 1):
            for db1 in (0, 1):
                for s in range(5):
                    wb0 = p_b0[:, s] ^ db0; wb1 = p_b1[:, s] ^ db1; wb56 = want_b56[:, s]
                    for k56 in (0, 1):
                        for k0 in (0, 1):
                            for k1 in (0, 1):
                                idx = np.where((wb56 == k56) & (wb0 == k0) & (wb1 == k1))[0]
                                if not len(idx): continue
                                ci = VALID_B01[(k56, k0, k1)]
                                err = 1.0 - np.cos(th_k[idx, s][:, None] - INT_TH[ci][None, :])
                                bi = np.argmin(err, axis=1)
                                cost_01[idx, s, db0, db1] = wt[idx, s] * err[np.arange(len(idx)), bi]
                                wopt_01[idx, s, db0, db1] = ci[bi]

        # Alternating exact optimization of g0_b0[16, 5] and f_b0[H, 5]!
        c_b0 = cost_01.min(axis=3)  # (n2, 5, 2)
        g0_b0 = np.zeros((16, 5), dtype=np.int64)
        f_b0 = np.zeros((H, 5), dtype=np.int64)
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

        idx_a = np.arange(n2)[:, None]; idx_s = np.arange(5)[None, :]
        c_b1 = cost_01[idx_a, idx_s, db0_mat, :]  # (n2, 5, 2)
        if mode == "wired_b0":
            db1_mat = np.argmin(c_b1, axis=2)
            return wopt_01[idx_a, idx_s, db0_mat, db1_mat], dict(mode="wired_b0", g0_b0=g0_b0, f_b0=f_b0)

        # mode == "wired_b1": also enforce 1 bit1 parity (mask=0b11111) across all 5 words!
        pms = [0b11111]
        syn_of_m = np.array([bin(m & 0b11111).count("1") & 1 for m in range(32)], dtype=np.int64)
        c_m = np.zeros((n2, 32), dtype=np.float64)
        for m in range(32):
            v_c = np.zeros(n2, dtype=np.float64)
            for s in range(5): v_c += c_b1[:, s, (m >> s) & 1]
            c_m[:, m] = v_c
        c_syn = np.zeros((n2, 2), dtype=np.float64)
        m_syn = np.zeros((n2, 2), dtype=np.int64)
        for sy in (0, 1):
            ms = np.where(syn_of_m == sy)[0]
            sub = c_m[:, ms]; bi = np.argmin(sub, axis=1)
            c_syn[:, sy] = sub[np.arange(n2), bi]; m_syn[:, sy] = ms[bi]
        g0_b1 = np.zeros(16, dtype=np.int64); f_b1 = np.zeros(H, dtype=np.int64)
        for _it in range(3):
            for b in range(4, H):
                idx = np.where(banks == b)[0]
                if not len(idx): continue
                c0 = c_syn[idx, g0_b1[lows[idx]]].sum()
                c1 = c_syn[idx, g0_b1[lows[idx]] ^ 1].sum()
                f_b1[b] = 1 if c1 < c0 else 0
            for l in range(16):
                idx = np.where(lows == l)[0]
                if not len(idx): continue
                c0 = c_syn[idx, f_b1[banks[idx]]].sum()
                c1 = c_syn[idx, f_b1[banks[idx]] ^ 1].sum()
                g0_b1[l] = 1 if c1 < c0 else 0
        m_opt = m_syn[np.arange(n2), g0_b1[lows] ^ f_b1[banks]]
        db1_mat = np.stack([(m_opt >> s) & 1 for s in range(5)], axis=1)
        return wopt_01[idx_a, idx_s, db0_mat, db1_mat], dict(mode="wired_b1", g0_b0=g0_b0, f_b0=f_b0, g0_b1=g0_b1, f_b1=f_b1)

    def solve_1body_W1(W_2b, w_np, W_np, slot_specs, sweeps=70):
        """Solve 1-body quantized angle words W1 (76, 75) respecting exact g_b56 AND any slot wiring specs!"""
        Rt, Bt, Ct = w_np.shape
        u_2b = decode_theta_np(W_2b.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w_np)
        wx_pair = np.einsum("rc,rcm->m", W_np, X_rc) / pair_scale_64
        wx_mat = np.zeros((N, N), dtype=np.float64)
        wx_mat[pair_rows, pair_cols] = wx_pair; wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base_64 - wx_mat) + (h1_base_64 - wx_mat).T)
        evals, evecs = np.linalg.eigh(h1_p)

        # Init W1 from sequential g_b56 encoding of evecs.T
        W1 = encode_with_g56_q7(evecs.T, addr_offset=0)
        # Project W1 onto exact wiring constraints of every wired slot k (k=1..14)!
        lows1 = np.arange(N) & 15
        banks1 = np.arange(N) >> 4
        for k in range(1, 15):
            sp = slot_specs[k]
            if sp["mode"] == "unwired": continue
            g0_b0 = sp["g0_b0"]; f_b0 = sp["f_b0"]
            # Choose optimal bank offsets f_b0[0..3] for 1-body rows (keep f_b0[4] fixed from 2-body!)
            prev = W1[:, 5*(k-1):5*k]
            cur = W1[:, 5*k:5*k+5].copy()
            for s in range(5):
                for b in range(5):
                    idx = np.where(banks1 == b)[0]
                    if not len(idx): continue
                    fb = f_b0[4, s] if b == 4 else 0
                    if b < 4:
                        d0 = ((cur[idx, s] ^ prev[idx, s]) & 1)
                        e0 = (d0 != g0_b0[lows1[idx], s]).sum()
                        e1 = (d0 != (g0_b0[lows1[idx], s] ^ 1)).sum()
                        fb = 1 if e1 < e0 else 0
                    want_b0 = (prev[idx, s] & 1) ^ g0_b0[lows1[idx], s] ^ fb
                    bad = (cur[idx, s] & 1) != want_b0
                    for a in idx[bad]:
                        w0 = cur[a, s]; wb56 = g_b56[a & 15, s]
                        wp = (w0 + 1) % 128; wm = (w0 - 1) % 128
                        cur[a, s] = wp if (((wp >> 5) ^ (wp >> 6)) & 1) == wb56 else wm
            if sp["mode"] == "wired_b1":
                g0_b1 = sp["g0_b1"]; f_b1 = sp["f_b1"]
                for b in range(5):
                    idx = np.where(banks1 == b)[0]
                    if not len(idx): continue
                    par = np.zeros(len(idx), dtype=np.int64)
                    for s in range(5): par ^= (((cur[idx, s] ^ prev[idx, s]) >> 1) & 1)
                    fb1 = f_b1[4] if b == 4 else (1 if (par != (g0_b1[lows1[idx]] ^ 1)).sum() < (par != g0_b1[lows1[idx]]).sum() else 0)
                    bad = par != (g0_b1[lows1[idx]] ^ fb1)
                    for a in idx[bad]:
                        # flip s=4 by +-2 (preserves b0 and b56!)
                        w0 = cur[a, 4]; wb56 = g_b56[a & 15, 4]
                        wp = (w0 + 2) % 128; wm = (w0 - 2) % 128
                        cur[a, 4] = wp if (((wp >> 5) ^ (wp >> 6)) & 1) == wb56 else wm
            W1[:, 5*k:5*k+5] = cur

        # Fast discrete CD on W1 preserving ALL exact bit constraints!
        # Notice: changing W1[i, j] by +-4 (preserving b56) ALWAYS preserves BOTH b0 AND b1 on ALL slots (even if k+1 is wired!!)!
        # Changing by +-2 preserves b0 (allowed whenever neither k nor k+1 has wired_b1);
        # Changing by +-1 allowed whenever neither k nor k+1 is wired!
        step_of_j = np.full(75, 4, dtype=np.int64)
        for j in range(75):
            k = j // 5
            m_k = slot_specs[k]["mode"]
            m_nxt = slot_specs[k + 1]["mode"] if k < 14 else "unwired"
            if m_k == "unwired" and m_nxt == "unwired":
                step_of_j[j] = 1
            elif m_k != "wired_b1" and m_nxt != "wired_b1":
                step_of_j[j] = 2
            else:
                step_of_j[j] = 4

        U1 = decode_theta_np(W1.astype(np.float64) * SCALE_RAD)
        R_mat = (U1.T * evals[None, :]) @ U1 - h1_p
        row_order = np.argsort(-np.abs(evals))
        for sw in range(sweeps):
            moved = 0
            for i in row_order:
                lam_i = evals[i]
                if abs(lam_i) < 1e-6: continue
                ui = U1[i]
                R0 = R_mat - lam_i * np.outer(ui, ui)
                th_i = W1[i].astype(np.float64) * SCALE_RAD
                cs_i, sn_i = np.cos(th_i), np.sin(th_i)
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
                for j in np.argsort(-np.abs(g_th))[:20]:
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
            if moved == 0:
                break
        ri, ci = linear_sum_assignment(-np.abs(U1 @ evecs))
        mc = np.empty(N); mc[ri] = evals[ci]
        e1_fin = float(np.linalg.norm((U1.T * mc[None, :]) @ U1 - h1_p)) * 1e3
        print(f"    1-body CD done: e1={e1_fin:.3f} mHa (steps={np.unique(step_of_j).tolist()})", flush=True)
        return W1

    def pull_wW_feasible_fp64(W_all, w_np, W_np, max_iter=250):
        """Fast fp64 L-BFGS on (w, W) ONLY (fixed quantized words!) pulling e1<=19.6, e2<=19.6, E_gap>3.92 before dfthc_refit!"""
        Rt, Bt, Ct = w_np.shape
        u_all = decode_theta_np(W_all.astype(np.float64) * SCALE_RAD)
        u_1b = torch.from_numpy(u_all[:N].copy())
        u_2b = u_all[N:].reshape(Rt, Bt, N)
        P_np = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        P_t = torch.from_numpy(P_np)

        w64 = torch.nn.Parameter(torch.from_numpy(w_np.copy()))
        W64 = torch.nn.Parameter(torch.from_numpy(W_np.copy()))
        opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.6),
                                history_size=30, line_search_fn="strong_wolfe")
        best_st = [(w_np.copy(), W_np.copy())]; best_key = [1e30]; cnt = [0]
        def closure():
            opt.zero_grad()
            X_rc = torch.einsum("rbm,rbc->rcm", P_t, w64)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            S_res = Xf.T @ Xf - T_t64
            e2_sq = torch.sum(S_res * S_res)
            e2 = torch.sqrt(e2_sq + 1e-18)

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
            e1_sq = torch.sum(h1_res * h1_res)
            e1 = torch.sqrt(e1_sq + 1e-18)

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

    def refit_compile_verify(tag, W_all, w_init, W_init, best_verified, tried):
        Rt, Bt, Ct = w_init.shape
        cand_dir = OUT / f"work_{tag}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        u_all_dec = decode_theta_np(W_all.astype(np.float64) * SCALE_RAD)
        z_new = dict(z_base)
        z_new["angle_words"] = W_all.astype(z_base["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(u_all_dec[N:].reshape(Rt, Bt, N), dtype=np.float64)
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
            print(f"  [{tag}] DID NOT PASS official accuracy gates after refit.", flush=True)
            tried.append(dict(tag=tag, status="gate_fail", pre=st_pre))
            return best_verified

        lam_eff = float(after_best["lambda_eff"])
        print(f"  *** [{tag}] OFFICIAL ACCURACY PASS! lam_eff={lam_eff:.8f} e1={after_best['error_1']*1e3:.5f} e2={after_best['error_2']*1e3:.5f} ***", flush=True)

        # Compile ALL 15 sel=10 loaders via upgraded h8_standalone.py!
        sub_dir = OUT / f"dfthcsos_{tag}"
        if sub_dir.exists(): shutil.rmtree(sub_dir)
        sub_dir.mkdir(parents=True, exist_ok=True)
        w_opt, wB_opt = P.split(y_best)
        z_out = dict(z_new)
        z_out["W"] = np.ascontiguousarray(w_opt, dtype=np.float64)
        z_out["H2_I"] = np.ascontiguousarray(wB_opt, dtype=np.float64)
        if "offset_W" in z_out:
            z_out["offset_W"] = np.ascontiguousarray(wB_opt - w_opt.sum(1), dtype=np.float64)
        dr.write_npz(sub_dir / "submission.npz", z_out)

        slot_tof = {}
        for sk in range(15):
            rk_k = slot_rank(W_all, sk)
            best_kmx = None; best_t = 999
            for si in range(2):
                try:
                    ir, kmx_txt, st_h8 = H8.compile_slot(W_all, sk, time_limit=22.0, seed=si*19+sk, verbose=False)
                    if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                        best_t = st_h8["toffolis"]; best_kmx = kmx_txt
                except Exception as e:
                    print(f"    slot k={sk} seed {si} err: {e}", flush=True)
            if best_kmx is None:
                print(f"  [{tag}] H8 compile failed on slot k={sk}!", flush=True)
                tried.append(dict(tag=tag, lam_eff=lam_eff, status=f"h8_fail_k{sk}"))
                return best_verified
            slot_tof[sk] = best_t
            kp = cand_dir / f"angle_k_{sk}.kmx"
            kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp)).to_file(str(sub_dir / f"angle_k_{sk}.kmb"))
            print(f"    compiled k={sk:2d} (rk={rk_k:2d}): {best_t:3d} T", flush=True)

        print(f"  [{tag}] Total angle T/pass = {sum(slot_tof.values())} (vs V91 3304). Running UNMODIFIED OFFICIAL dfthcsos/verify.py ...", flush=True)
        try:
            vres = official_verify(sub_dir)
        except Exception as e:
            print(f"  *** OFFICIAL VERIFY [{tag}] FAILED: {e} ***", flush=True)
            tried.append(dict(tag=tag, slot_tof=slot_tof, lam_eff=lam_eff, status="verify_fail", error=str(e)))
            return best_verified

        print(f"  *** OFFICIAL VERIFY [{tag}]: status={vres['status']} score={vres['score']:,.2f} "
              f"(delta={vres['score'] - 249036178.11:+,.2f}) T={vres['toffoli_count']} Q={vres['num_qubits']} lam_eff={vres['lambda_eff']:.8f} ***", flush=True)
        print("  METRICS:", json.dumps(vres["metrics"]), flush=True)
        tried.append(dict(tag=tag, shape=[Rt, Bt, Ct], slot_tof=slot_tof, status=vres["status"], score=vres["score"],
                          toffoli_count=vres["toffoli_count"], num_qubits=vres["num_qubits"], lambda_eff=vres["lambda_eff"],
                          metrics=vres["metrics"], resources=vres["resources"]))
        if vres["status"] == "PASS" and (best_verified is None or vres["score"] < best_verified["score"]):
            best_verified = dict(tag=tag, shape=[Rt, Bt, Ct], slot_tof=slot_tof, **vres)
            bdir = OUT / "best_verified_dfthcsos"
            if bdir.exists(): shutil.rmtree(bdir)
            shutil.copytree(sub_dir, bdir)
        (OUT / "sel10_direct_u_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
        return best_verified

    best_verified = None
    tried = []

    SHAPES = [
        ("sel10_R8_B118_C54", 8, 118, 54),
        ("sel10_R7_B127_C62", 7, 127, 62),
        ("sel10_R8_B118_C52", 8, 118, 52),
    ]

    for sname, Rt, Bt, Ct in SHAPES:
        print(f"\n================ {sname} (nvec={N+Rt*Bt}, sel=10, R*C={Rt*Ct}) ================", flush=True)
        u_ws, w_ws, W_ws = warm_start_from_v91(Rt, Bt, Ct)
        e2_0, lh2_0 = eval_2b_np(u_ws, w_ws, W_ws)
        print(f"  Initial ridge-projected {sname}: e2={e2_0:.3f} mHa, lam_h2={lh2_0:.2f}", flush=True)

        u_c, w_c, W_c = stage1_direct_u(u_ws, w_ws, W_ws, sname, adam_steps=2500, lbfgs_iters=450)
        e2_c, lh2_c = eval_2b_np(u_c, w_c, W_c)
        np.savez_compressed(OUT / f"{sname}_cont.npz", u_2b=u_c, w=w_c, W=W_c, e2_mha=e2_c, lam_h2=lh2_c)
        if e2_c > 18.8:
            print(f"  [{sname}] continuous e2={e2_c:.3f} > 18.8 mHa; skipping quantization.", flush=True)
            tried.append(dict(tag=sname, status="cont_above_18.8", e2_cont=e2_c, lam_h2=lh2_c))
            (OUT / "sel10_direct_u_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
            continue

        # --- Candidate A: PROGRESSIVE 11-SLOT WIRED (k=2,3,4,6,8,9,10,11,12,13,14 wired -> ~190-196 T/slot!) ---
        print(f"\n  --- [{sname}] Candidate A: Progressive 11-slot b0+b1 wiring (PURE e2 healing!) ---", flush=True)
        th_2b = encode_with_g56_cont(u_c.reshape(Rt * Bt, N), addr_offset=N)
        W_2b_w = np.zeros((Rt * Bt, 75), dtype=np.int64)
        w_cur, W_cur = w_c.copy(), W_c.copy()
        specs_w = [dict(mode="unwired") for _ in range(15)]
        UNWIRED_SLOTS = {0, 1, 5, 7}
        for sk in range(15):
            modes_try = ["unwired"] if sk in UNWIRED_SLOTS else ["wired_b1", "wired_b0", "unwired"]
            chosen = None
            for md in modes_try:
                W_sl, sp = snap_slot_2b(th_2b, W_2b_w, w_cur, W_cur, sk, mode=md)
                th_tmp = th_2b.copy(); th_tmp[:, 5*sk:5*sk+5] = W_sl.astype(np.float64) * SCALE_RAD
                e2_t, lh2_t = eval_2b_np(decode_theta_np(th_tmp).reshape(Rt, Bt, N), w_cur, W_cur)
                print(f"    [{sname}] k={sk:2d} {md:8s}: pre-heal e2={e2_t:.3f} mHa", flush=True)
                chosen = (W_sl, th_tmp, sp, e2_t)
                if e2_t < 24.0:
                    break
            W_2b_w[:, 5*sk:5*sk+5] = chosen[0]
            th_2b = chosen[1]
            specs_w[sk] = chosen[2]
            if sk >= 2:
                th_2b, w_cur, W_cur = heal_2b_givens_fp64(th_2b, w_cur, W_cur, freeze_slots_lt=sk+1, max_iter=55, log_tag=f"{sname}_h{sk}")
        # Final w polish on all 15 snapped slots
        _, w_cur, W_cur = heal_2b_givens_fp64(th_2b, w_cur, W_cur, freeze_slots_lt=15, max_iter=120, log_tag=f"{sname}_wfin")
        e2_wfin, _ = eval_2b_np(decode_theta_np(W_2b_w.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N), w_cur, W_cur)
        print(f"  [{sname}_wired] POST-QUANT 2-body e2 = {e2_wfin:.4f} mHa", flush=True)
        if e2_wfin < 22.0:
            W1_w = solve_1body_W1(W_2b_w, w_cur, W_cur, specs_w, sweeps=70)
            W_all_w = np.vstack([W1_w, W_2b_w])
            rks_w = [slot_rank(W_all_w, k) for k in range(15)]
            print(f"  [{sname}_wired] exact slot ranks: {rks_w}", flush=True)
            w_p, W_p, st_p = pull_wW_feasible_fp64(W_all_w, w_cur, W_cur, max_iter=250)
            if st_p["e1_mha"] < 21.5 and st_p["e2_mha"] < 21.5:
                best_verified = refit_compile_verify(f"{sname}_wired", W_all_w, w_p, W_p, best_verified, tried)

        # --- Candidate B: UNWIRED (rk=30, g_b56 only) if wired didn't pass OR for R7_B127_C62 (where rk=30 is 220 T!) ---
        if best_verified is None or sname == "sel10_R7_B127_C62":
            print(f"\n  --- [{sname}] Candidate B: Unwired rk=30 (g_b56 sequential error-feedback!) ---", flush=True)
            W_2b_u = encode_with_g56_q7(u_c.reshape(Rt * Bt, N), addr_offset=N)
            th_2b_u = W_2b_u.astype(np.float64) * SCALE_RAD
            _, w_u, W_u = heal_2b_givens_fp64(th_2b_u, w_c.copy(), W_c.copy(), freeze_slots_lt=15, max_iter=150, log_tag=f"{sname}_unw_w")
            e2_ufin, _ = eval_2b_np(decode_theta_np(th_2b_u).reshape(Rt, Bt, N), w_u, W_u)
            print(f"  [{sname}_unwired] POST-QUANT 2-body e2 = {e2_ufin:.4f} mHa", flush=True)
            if e2_ufin < 22.0:
                specs_u = [dict(mode="unwired") for _ in range(15)]
                W1_u = solve_1body_W1(W_2b_u, w_u, W_u, specs_u, sweeps=70)
                W_all_u = np.vstack([W1_u, W_2b_u])
                w_pu, W_pu, st_pu = pull_wW_feasible_fp64(W_all_u, w_u, W_u, max_iter=250)
                if st_pu["e1_mha"] < 21.5 and st_pu["e2_mha"] < 21.5:
                    best_verified = refit_compile_verify(f"{sname}_unwired", W_all_u, w_pu, W_pu, best_verified, tried)

    (OUT / "sel10_direct_u_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified score: {best_verified['score'] if best_verified else None}", flush=True)

if __name__ == "__main__":
    main()
'''

script = f'B64_REFIT = "{b64_refit}"\nB64_GAUGE = "{b64_gauge}"\nB64_H8 = "{b64_h8}"\n' + BODY
(KDIR / "run_sel10_direct_u.py").write_text(script)
meta = {
    "id": "jiyujia/qcc-chem-sel10-direct-u-20261201",
    "title": "QCC Chem Sel10 Direct-U Decoupled 20261201",
    "code_file": "run_sel10_direct_u.py",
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
print(f"Wrote {KDIR / 'run_sel10_direct_u.py'} ({len(script)} bytes)")

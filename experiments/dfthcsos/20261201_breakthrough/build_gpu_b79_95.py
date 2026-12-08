#!/usr/bin/env python3
"""Build Upgraded PRIVATE Kaggle GPU Kernel (v2): C^infty-Smooth FP32-Turbo L-BFGS + Pruned-V91 & Monster Shapes!

Key fixes from gpu-monster v1 diagnosis:
  1. NO non-smooth torch.abs(w) or torch.relu(lam_h2 - 270)^2 inside L-BFGS strong_wolfe!
     Uses C^infty smooth_abs(x) = sqrt(x^2 + 1e-8) + smooth linear alpha * lam_h2 (two-stage: alpha=0 first
     to find deep e2 basin, then smooth alpha ramp to target lam_h2 ~ 265-285!).
  2. Tesla T4 FP32 is 32x faster than FP64 (8.1 vs 0.25 TFLOPS)!
     Runs 3,000 FP32 Adam -> 4,000 FP32 L-BFGS (alpha=0, ~60s) -> 4,000 FP32 L-BFGS (smooth alpha, ~60s)
     -> 800 FP64 L-BFGS exact polish (~90s) = ~4 min/shape with 5x more optimization!
  3. Adds V91-pruned cliff shapes starting ALREADY at lam_h2 ~ 277-288 & e2 = 611-857 mHa:
     - S1_R9_B111_C46 (A=1075, H=68, T_heur=6054 (-446 T!), sp5=+16 -> -4.8% b0W / -6.9% wired!)
     - S2_R9_B105_C46 (A=1021, SEL=10!, H=64, T_heur=6042 (-458 T!), sp5=+20 -> -2.1% UNW / -8.0% b0W!)
     - S3_R14_B79_C31 (A=1182, B=79>76, H=74, T_heur=5278 -> -2.3% UNW / -8.7% b0W!)
     - S4_R12_B95_C36 (A=1216, B=95>>76, H=76, T_heur=5730 -> -4.1% b0W!)
     - S5_R18_B63_C24 (A=1210, H=76, T_heur=4777, Q=387 -> -9.2% UNW / -15.3% b0W!)
     - S6_R18_B63_C26 (A=1210, RC=468, H=76, T_heur=4962, Q=389 -> -7.4% UNW / -13.5% b0W!)
"""
import base64, gzip, json
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
TOOLS = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools")
KDIR = EXP / "kaggle_gpu_b79_95"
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
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    t0 = time.time()
    print(f"=== GPU FP32-TURBO SMOOTH v2: device={DEV}" +
          (f" ({torch.cuda.get_device_name(0)})" if DEV.type == "cuda" else "") + " ===", flush=True)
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
    VALID_B56_B0 = {(b56, b0): np.where((INT_B56 == b56) & (INT_B0 == b0))[0] for b56 in (0, 1) for b0 in (0, 1)}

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

    def encode_with_g56_q7(U_np, addr_offset=0, b0_fixed=None):
        v = U_np.copy(); n = len(U_np)
        lows = (np.arange(n) + addr_offset) & 15
        words = np.zeros((n, N - 1), dtype=np.int64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]; s = j % 5
            vp = v[:, p].copy(); vc = v[:, c].copy()
            ang = np.where(np.abs(vp) > 1e-15, np.arctan(vc / np.where(np.abs(vp) > 1e-15, vp, 1.0)), np.sign(vc) * (np.pi / 2.0))
            want = g_b56[lows, s]
            ang = np.where(want == 1, ang + np.pi, ang) % (2.0 * np.pi)
            if b0_fixed is None:
                wi = np.round(ang / SCALE_RAD).astype(np.int64) % 128
                bad = (((wi >> 5) ^ (wi >> 6)) & 1) != want
                if np.any(bad):
                    wp = (wi + 1) % 128; wm = (wi - 1) % 128
                    okp = (((wp >> 5) ^ (wp >> 6)) & 1) == want
                    wi = np.where(bad, np.where(okp, wp, wm), wi)
            else:
                wi = np.zeros(n, dtype=np.int64); b0j = b0_fixed[:, j]
                for k56 in (0, 1):
                    for k0 in (0, 1):
                        idx = np.where((want == k56) & (b0j == k0))[0]
                        if not len(idx): continue
                        ci = VALID_B56_B0[(k56, k0)]
                        err = 1.0 - np.cos(ang[idx, None] - INT_TH[ci][None, :])
                        wi[idx] = ci[np.argmin(err, axis=1)]
            words[:, j] = wi
            aq = wi.astype(np.float64) * SCALE_RAD
            cs = np.cos(aq); sn = np.sin(aq)
            v[:, p] = cs * vp + sn * vc; v[:, c] = -sn * vp + cs * vc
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

    u_v91_all = decode_theta_np(W_v91.astype(np.float64) * SCALE_RAD)
    u_2b_v91 = u_v91_all[N:].reshape(9, 127, N)
    P_v91 = (u_2b_v91[:, :, pair_rows] * u_2b_v91[:, :, pair_cols]) * pair_scale_64[None, None, :]
    X_v91 = np.einsum("rbm,rbc->rcm", P_v91, w64_v91)

    def init_v91_pruned(Bt):
        """Prune V91 (9, 127, 46) -> (9, Bt, 46) keeping top-Bt norm vectors per rho + exact lstsq projection!"""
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

    def pivoted_chol(A_mat, K_max):
        n = A_mat.shape[0]
        diag = np.diag(A_mat).copy()
        L = np.zeros((K_max, n), dtype=np.float64)
        for k in range(K_max):
            p = int(np.argmax(diag))
            if diag[p] <= 1e-14: break
            v = A_mat[p].copy()
            if k > 0: v -= L[:k, p] @ L[:k]
            L[k] = v / np.sqrt(diag[p])
            diag -= L[k] ** 2
            diag[p] = 0.0
        return L

    L_CHOL_486 = pivoted_chol(T_64, 486)

    def init_chol_clustered(Rt, Bt, Ct, seed=42):
        rng = np.random.default_rng(seed)
        K = Rt * Ct
        X_tgt = L_CHOL_486[:K].copy()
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
                        assign[ki] = r; cnts[r] += 1; break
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
                        cands_v.append(ec[:, j]); cands_wt.append(abs(ev[j]))
            cands_v = np.array(cands_v); cands_wt = np.array(cands_wt)
            ord_c = np.argsort(-cands_wt)
            chosen = []
            for thresh in (0.90, 0.96, 0.995):
                for ci in ord_c:
                    if len(chosen) >= Bt: break
                    v = cands_v[ci]
                    if not chosen or np.max(np.abs(np.array(chosen) @ v)) < thresh:
                        chosen.append(v)
                if len(chosen) >= Bt: break
            while len(chosen) < Bt:
                v = rng.standard_normal(N); v /= np.linalg.norm(v)
                chosen.append(v)
            U_r = np.array(chosen[:Bt], dtype=np.float64)
            U_r /= np.linalg.norm(U_r, axis=1, keepdims=True)
            u_init[r] = U_r
            P_r = (U_r[:, pair_rows] * U_r[:, pair_cols]) * pair_scale_64[None, :]
            G = P_r @ P_r.T + 1e-4 * np.eye(Bt)
            w_init[r] = np.linalg.solve(G, P_r @ X_tgt[ks].T)
        W_init = -0.5 * np.sum(w_init, axis=1)
        return u_init, w_init, W_init

    def stage1_fp32_turbo_smooth(u_init, w_init, W_init, tag, start_pure_adam=3000):
        """
        C^infty-Smooth FP32-Turbo L-BFGS on Tesla T4 (15x faster than FP64 L-BFGS, ZERO relu/abs kinks!):
          1A. FP32 Adam (start_pure_adam steps, pure e2_sq) -> fast collapse into global basin (~40s)
          1B. FP32 L-BFGS (4000 iters, alpha=0.0 pure e2_sq!) -> finds TRUE continuous e2 floor (~70s!)
          1C. FP32 L-BFGS (4000 iters, smooth alpha*lam_h2, C^infty smooth_abs!) -> Pareto slide (~70s!)
          1D. FP64 L-BFGS (600 iters, exact fp64 polish, smooth alpha*lam_h2!) -> exact 16-digit polish (~80s!)
        """
        Rt, Bt, Ct = w_init.shape
        t_s = time.time()

        # 1A: Pure FP32 Adam (zero lam_h2 interference -> rapid global collapse!)
        U_p = torch.nn.Parameter(torch.from_numpy(u_init.astype(np.float32).copy()).to(DEV))
        w_p = torch.nn.Parameter(torch.from_numpy(w_init.astype(np.float32).copy()).to(DEV))
        W_p = torch.nn.Parameter(torch.from_numpy(W_init.astype(np.float32).copy()).to(DEV))
        opt_a = torch.optim.Adam([{"params": [U_p], "lr": 6e-3}, {"params": [w_p, W_p], "lr": 3e-3}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=start_pure_adam, eta_min=2e-4)
        for st in range(1, start_pure_adam + 1):
            opt_a.zero_grad()
            u_n = U_p / torch.linalg.norm(U_p, dim=-1, keepdim=True).clamp(min=1e-12)
            P = (u_n[:, :, pr_t] * u_n[:, :, pc_t]) * ps_t32[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P, w_p)
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            S_res = Xf.T @ Xf - T_t32
            loss = torch.sum(S_res * S_res)
            loss.backward()
            opt_a.step()
            sched.step()
            if st % 1000 == 0 or st == start_pure_adam:
                with torch.no_grad():
                    wB = W_p + torch.sum(w_p, dim=1)
                    lh2 = float((0.25 * torch.sum((torch.sum(torch.abs(w_p), dim=1) + torch.abs(wB)) ** 2)).item())
                    print(f"    [{tag} 1A-Adam {st:4d}/{start_pure_adam}] ({time.time()-t_s:5.1f}s) e2={1e3*float(torch.sqrt(loss).item()):.3f} mHa, lam_h2={lh2:.1f}", flush=True)

        u_cur = (U_p / torch.linalg.norm(U_p, dim=-1, keepdim=True)).detach().cpu().numpy().astype(np.float64)
        w_cur = w_p.detach().cpu().numpy().astype(np.float64)
        W_cur = W_p.detach().cpu().numpy().astype(np.float64)

        def run_lbfgs_phase(u0, w0, W0, alpha_lam, max_iter, use_fp64, label):
            t_p = time.time()
            dt = torch.float64 if use_fp64 else torch.float32
            T_ref = T_t64 if use_fp64 else T_t32
            ps_ref = ps_t64 if use_fp64 else ps_t32
            Up = torch.nn.Parameter(torch.from_numpy(u0.copy()).to(device=DEV, dtype=dt))
            wp = torch.nn.Parameter(torch.from_numpy(w0.copy()).to(device=DEV, dtype=dt))
            Wp = torch.nn.Parameter(torch.from_numpy(W0.copy()).to(device=DEV, dtype=dt))
            opt = torch.optim.LBFGS([Up, wp, Wp], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.35),
                                    history_size=50, line_search_fn="strong_wolfe")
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
                        unp = (Up / torch.linalg.norm(Up, dim=-1, keepdim=True)).detach().cpu().numpy().astype(np.float64)
                    bst[0] = (unp, wp.detach().cpu().numpy().astype(np.float64), Wp.detach().cpu().numpy().astype(np.float64))
                if cnt[0] % (800 if not use_fp64 else 300) == 0:
                    with torch.no_grad():
                        wB_t = Wp + torch.sum(wp, dim=1)
                        lh2_t = float((0.25 * torch.sum((torch.sum(torch.abs(wp), dim=1) + torch.abs(wB_t)) ** 2)).item())
                        print(f"    [{tag} {label} ev={cnt[0]:4d}] ({time.time()-t_p:5.1f}s) e2={1e3*float(torch.sqrt(e2_sq).item()):.3f} mHa, lam_h2={lh2_t:.1f}", flush=True)
                return loss
            opt.step(clos)
            uo, wo, Wo = bst[0]
            e2o, lh2o = eval_2b_np(uo, wo, Wo)
            print(f"    [{tag} {label} END] ({time.time()-t_p:5.1f}s, {cnt[0]} ev): e2={e2o:.4f} mHa, lam_h2={lh2o:.2f}", flush=True)
            return uo, wo, Wo, e2o, lh2o

        # 1B: Pure e2_sq FP32 L-BFGS (ZERO lam_h2 penalty -> see TRUE continuous floor in ~70s!)
        u_cur, w_cur, W_cur, e2_1b, lh2_1b = run_lbfgs_phase(u_cur, w_cur, W_cur, 0.0, 4000, False, "1B-FP32-pure")
        if e2_1b > 28.0:
            # Give it one more pure push if still descending!
            u_cur, w_cur, W_cur, e2_1b, lh2_1b = run_lbfgs_phase(u_cur, w_cur, W_cur, 0.0, 4000, False, "1B2-FP32-pure")

        # 1C: Smooth linear alpha * lam_h2 FP32 L-BFGS (adapt alpha so e2 stays < 17 mHa while lam_h2 drops!)
        alpha_use = 1.5e-7 if lh2_1b > 350.0 else (6e-8 if lh2_1b > 290.0 else 2e-8)
        u_cur, w_cur, W_cur, e2_1c, lh2_1c = run_lbfgs_phase(u_cur, w_cur, W_cur, alpha_use, 4000, False, f"1C-FP32-a{alpha_use:.0e}")

        # If e2_1c crept above 17.5 mHa, ease alpha back down for exact FP64 polish!
        alpha_fp64 = 0.0 if e2_1c > 18.5 else (alpha_use * 0.5)
        u_cur, w_cur, W_cur, e2_f, lh2_f = run_lbfgs_phase(u_cur, w_cur, W_cur, alpha_fp64, 650, True, f"1D-FP64-a{alpha_fp64:.0e}")
        print(f"  [{tag} Stage 1 DONE] ({time.time()-t_s:5.1f}s): cont e2={e2_f:.4f} mHa, lam_h2={lh2_f:.2f}", flush=True)
        return u_cur, w_cur, W_cur

    def polish_2b_quantized_gpu(W2_init, w_init, W_init, step_lsb=1, rounds=5):
        Rt, Bt, Ct = w_init.shape
        N2 = Rt * Bt
        W2 = W2_init.copy()
        w_cur, W_cur = w_init.copy(), W_init.copy()
        lows2 = (np.arange(N2) + N) & 15
        for rd in range(rounds):
            u_2b = decode_theta_np(W2.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
            P_t = torch.from_numpy((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]).to(DEV)
            w64 = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV))
            W64 = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(DEV))
            opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=250, max_eval=350, history_size=30, line_search_fn="strong_wolfe")
            best_s = [(w_cur.copy(), W_cur.copy())]; best_l = [1e30]
            def clos():
                opt.zero_grad()
                X_rc = torch.einsum("rbm,rbc->rcm", P_t, w64)
                Xf = X_rc.reshape(Rt * Ct, M_pair)
                S_res = Xf.T @ Xf - T_t64
                e2_sq = torch.sum(S_res * S_res)
                wB = W64 + torch.sum(w64, dim=1)
                lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w64, 1e-6), dim=1) + smooth_abs(wB, 1e-6)) ** 2)
                loss = e2_sq + 2e-8 * lh2_sm
                loss.backward()
                lv = float(loss.item())
                if lv < best_l[0]:
                    best_l[0] = lv; best_s[0] = (w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy())
                return loss
            opt.step(clos)
            w_cur, W_cur = best_s[0]
            e2_a, lh2_a = eval_2b_np(u_2b, w_cur, W_cur)
            print(f"    [q7-GPU step={step_lsb} rd={rd}] after (w,W) refit: e2={e2_a:.4f} mHa, lam_h2={lh2_a:.2f}", flush=True)
            if e2_a <= 17.5: break

            th_t = torch.nn.Parameter(torch.from_numpy(W2.astype(np.float64) * SCALE_RAD).to(DEV))
            u_t = decode_theta_torch(th_t).reshape(Rt, Bt, N)
            P_u = (u_t[:, :, pr_t] * u_t[:, :, pc_t]) * ps_t64[None, None, :]
            X_rc = torch.einsum("rbm,rbc->rcm", P_u, torch.from_numpy(w_cur).to(DEV))
            Xf = X_rc.reshape(Rt * Ct, M_pair)
            S_res = Xf.T @ Xf - T_t64
            torch.sum(S_res * S_res).backward()
            g_th = th_t.grad.detach().cpu().numpy()
            flat_idx = np.argsort(-np.abs(g_th).ravel())
            best_e2_b = e2_a; best_W2 = W2.copy()
            for topK in (200, 500, 1200, 3000, 6000):
                W_try = W2.copy()
                for fi in flat_idx[:topK]:
                    r_i, j_i = divmod(int(fi), 75)
                    w0 = int(W_try[r_i, j_i])
                    wn = (w0 + (-step_lsb if g_th[r_i, j_i] > 0 else step_lsb)) % 128
                    if (((wn >> 5) ^ (wn >> 6)) & 1) == int(g_b56[lows2[r_i], j_i % 5]):
                        W_try[r_i, j_i] = wn
                u_try = decode_theta_np(W_try.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
                e2_try, _ = eval_2b_np(u_try, w_cur, W_cur)
                if e2_try < best_e2_b:
                    best_e2_b = e2_try; best_W2 = W_try
            W2 = best_W2
            print(f"    [q7-GPU step={step_lsb} rd={rd}] after grad-guided +-{step_lsb} LSB: e2={best_e2_b:.4f} mHa", flush=True)
        return W2, w_cur, W_cur

    def wire_b0_only_gpu(u_c, w_c, W_c, tag):
        """Fast GPU FP32->FP64 C^infty b0-ONLY cosine homotopy on k=0..14 (ZERO b1 parities -> nout=25 -> [8,8,9]!)"""
        Rt, Bt, Ct = w_c.shape
        N2 = Rt * Bt
        th_0 = encode_with_g56_cont(u_c.reshape(N2, N), addr_offset=N)
        lows2 = (np.arange(N2) + N) & 15
        want_b56_2 = np.tile(g_b56[lows2], (1, 15))
        center_2 = np.where(want_b56_2 == 0, 0.0, np.pi)
        th_0 = center_2 + ((th_0 - center_2 + np.pi) % (2.0 * np.pi) - np.pi)
        w_round = np.round(th_0 / SCALE_RAD).astype(np.int64) % 128
        b0_root = (sum(((w_round[:, 5*k:5*k+5] & 1) for k in range(15))) >= 8).astype(np.int64)
        b0_all = np.tile(b0_root, (1, 15))
        off_t32 = torch.from_numpy((b0_all.astype(np.float64) * SCALE_RAD).astype(np.float32)).to(DEV)
        center_t32 = torch.from_numpy(center_2.astype(np.float32)).to(DEV)
        half_lim = float(32.05 * SCALE_RAD)
        th_cur = th_0.copy(); w_cur = w_c.copy(); W_cur = W_c.copy()
        best_sn = (1e30, None, None, None)
        for gam, n_it in [(3e-8, 250), (2e-7, 250), (1e-6, 250), (6e-6, 250), (3e-5, 250), (1.5e-4, 250)]:
            t_g = time.time()
            th_p = torch.nn.Parameter(torch.from_numpy(th_cur.astype(np.float32).copy()).to(DEV))
            w_p = torch.nn.Parameter(torch.from_numpy(w_cur.astype(np.float32).copy()).to(DEV))
            W_p = torch.nn.Parameter(torch.from_numpy(W_cur.astype(np.float32).copy()).to(DEV))
            opt = torch.optim.LBFGS([th_p, w_p, W_p], lr=1.0, max_iter=n_it, max_eval=int(n_it * 1.4),
                                    history_size=30, line_search_fn="strong_wolfe")
            bl = [1e30]; bs = [(th_cur.copy(), w_cur.copy(), W_cur.copy())]
            def clos():
                opt.zero_grad()
                u_t = decode_theta_torch(th_p).reshape(Rt, Bt, N)
                P_u = (u_t[:, :, pr_t] * u_t[:, :, pc_t]) * ps_t32[None, None, :]
                X_rc = torch.einsum("rbm,rbc->rcm", P_u, w_p)
                Xf = X_rc.reshape(Rt * Ct, M_pair)
                S_res = Xf.T @ Xf - T_t32
                e2_sq = torch.sum(S_res * S_res)
                wB = W_p + torch.sum(w_p, dim=1)
                lh2_sm = 0.25 * torch.sum((torch.sum(smooth_abs(w_p, 1e-5), dim=1) + smooth_abs(wB, 1e-5)) ** 2)
                b56_pen = 5e-3 * torch.sum(torch.relu(torch.abs(th_p - center_t32) - half_lim) ** 2)
                p_b0 = torch.sum(1.0 - torch.cos(64.0 * (th_p - off_t32)))
                loss = e2_sq + gam * p_b0 + b56_pen + 2e-8 * lh2_sm
                loss.backward()
                lv = float(loss.item())
                if np.isfinite(lv) and lv < bl[0]:
                    bl[0] = lv
                    bs[0] = (th_p.detach().cpu().numpy().astype(np.float64), w_p.detach().cpu().numpy().astype(np.float64), W_p.detach().cpu().numpy().astype(np.float64))
                return loss
            opt.step(clos)
            th_cur, w_cur, W_cur = bs[0]
            W2_sn = np.zeros((N2, 75), dtype=np.int64)
            for j in range(75):
                want = g_b56[lows2, j % 5]; b0j = b0_all[:, j]
                for k56 in (0, 1):
                    for k0 in (0, 1):
                        idx = np.where((want == k56) & (b0j == k0))[0]
                        if not len(idx): continue
                        ci = VALID_B56_B0[(k56, k0)]
                        err = 1.0 - np.cos(th_cur[idx, j][:, None] - INT_TH[ci][None, :])
                        W2_sn[idx, j] = ci[np.argmin(err, axis=1)]
            e2_sn, lh2_sn = eval_2b_np(decode_theta_np(W2_sn.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N), w_cur, W_cur)
            e2_ct, _ = eval_2b_np(decode_theta_np(th_cur).reshape(Rt, Bt, N), w_cur, W_cur)
            print(f"    [{tag} GPU-FP32-b0wire gam={gam:.0e} {time.time()-t_g:4.1f}s] cont={e2_ct:.3f}, SNAP={e2_sn:.3f} mHa, lam_h2={lh2_sn:.2f}", flush=True)
            if e2_sn < best_sn[0]:
                best_sn = (e2_sn, W2_sn.copy(), w_cur.copy(), W_cur.copy())
            if e2_sn < 17.5: break
        _, W2_b, w_b, W_b = best_sn
        return polish_2b_quantized_gpu(W2_b, w_b, W_b, step_lsb=2, rounds=4)

    def solve_1body(W2_np, w_np, W_np, wire_b0=False, sweeps=80):
        Rt, Bt, Ct = w_np.shape
        u_2b = decode_theta_np(W2_np.astype(np.float64) * SCALE_RAD).reshape(Rt, Bt, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w_np)
        wx_pair = np.einsum("rc,rcm->m", W_np, X_rc) / pair_scale_64
        wx_mat = np.zeros((N, N), dtype=np.float64)
        wx_mat[pair_rows, pair_cols] = wx_pair; wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base_64 - wx_mat) + (h1_base_64 - wx_mat).T)
        evals, evecs = np.linalg.eigh(h1_p)
        if wire_b0:
            w_tmp = encode_with_g56_q7(evecs.T, addr_offset=0)
            b0_r = (sum(((w_tmp[:, 5*k:5*k+5] & 1) for k in range(15))) >= 8).astype(np.int64)
            W1 = encode_with_g56_q7(evecs.T, addr_offset=0, b0_fixed=np.tile(b0_r, (1, 15)))
            step = 2
        else:
            W1 = encode_with_g56_q7(evecs.T, addr_offset=0)
            step = 1
        U1 = decode_theta_np(W1.astype(np.float64) * SCALE_RAD)
        R_mat = (U1.T * evals[None, :]) @ U1 - h1_p
        for sw in range(sweeps):
            moved = 0
            for i in np.argsort(-np.abs(evals)):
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
                    w0 = int(W1[i, j]); wb56 = int(g_b56[i & 15, j % 5])
                    wn = (w0 + (-step if g_th[j] > 0 else step)) % 128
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
        print(f"    1-body CD (wire_b0={wire_b0}) done: e1={e1_fin:.3f} mHa", flush=True)
        return W1

    def pull_wW_feasible_gpu(W_all, w_np, W_np, max_iter=350):
        Rt, Bt, Ct = w_np.shape
        u_all = decode_theta_np(W_all.astype(np.float64) * SCALE_RAD)
        u_1b = torch.from_numpy(u_all[:N].copy()).to(DEV)
        u_2b = u_all[N:].reshape(Rt, Bt, N)
        P_t = torch.from_numpy((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]).to(DEV)
        w64 = torch.nn.Parameter(torch.from_numpy(w_np.copy()).to(DEV))
        W64 = torch.nn.Parameter(torch.from_numpy(W_np.copy()).to(DEV))
        opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.5),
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
                200.0 * torch.relu(e1 - 0.0195) ** 2
                + 200.0 * torch.relu(e2 - 0.0195) ** 2
                + 0.05 * (e1_sq + e2_sq)
                + 5.0 * torch.relu(3.920 - e_gap) ** 2
                + 2e-8 * lh2_sm
            )
            loss.backward()
            cnt[0] += 1
            e1m, e2m = 1e3 * float(e1.item()), 1e3 * float(e2.item())
            key = max(0.0, e1m - 19.8)**2 + max(0.0, e2m - 19.8)**2 + 1e-4 * float(lh2_sm.item())
            if key < best_key[0]:
                best_key[0] = key; best_st[0] = (w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy())
            return loss
        opt.step(closure)
        w_o, W_o = best_st[0]
        st_f = eval_full_np(W_all, w_o, W_o)
        print(f"    (w,W) GPU feasibility pull ({cnt[0]} ev): e1={st_f['e1_mha']:.4f}, e2={st_f['e2_mha']:.4f}, "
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
            P, P.y0(), arm="B", rounds=10, max_evals=1000,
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
            (OUT / "gpu_b79_95_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
            return best_verified

        lam_eff = float(after_best["lambda_eff"])
        print(f"  *** [{tag}] OFFICIAL ACCURACY PASS! lam_eff={lam_eff:.8f} e1={after_best['error_1']*1e3:.5f} e2={after_best['error_2']*1e3:.5f} ***", flush=True)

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

        print(f"  [{tag}] Total angle T/pass = {sum(slot_tof.values())}. Running UNMODIFIED OFFICIAL dfthcsos/verify.py ...", flush=True)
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
        (OUT / "gpu_b79_95_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
        return best_verified

    best_verified = None
    tried = []

    MISSIONS = [
        ("S1_R9_B111_C46", 9, 111, 46, "v91_prune"),
        ("S2_R9_B105_C46", 9, 105, 46, "v91_prune"),
        ("S3_R14_B79_C31", 14, 79, 31, "chol"),
        ("S4_R12_B95_C36", 12, 95, 36, "chol"),
        ("S5_R18_B63_C24", 18, 63, 24, "chol"),
        ("S6_R18_B63_C26", 18, 63, 26, "chol"),
    ]

    for sname, Rt, Bt, Ct, mode in MISSIONS:
        print(f"\n================ {sname} (A={N+Rt*Bt}, RB={Rt*Bt}, RC={Rt*Ct}, init={mode}) ================", flush=True)
        if mode == "v91_prune":
            u_ws, w_ws, W_ws = init_v91_pruned(Bt)
            adam_n = 2000
        else:
            u_ws, w_ws, W_ws = init_chol_clustered(Rt, Bt, Ct, seed=42)
            adam_n = 3000
        e2_0, lh2_0 = eval_2b_np(u_ws, w_ws, W_ws)
        print(f"  Step-0 init {sname}: e2={e2_0:.2f} mHa, lam_h2={lh2_0:.2f}", flush=True)

        u_c, w_c, W_c = stage1_fp32_turbo_smooth(u_ws, w_ws, W_ws, sname, start_pure_adam=adam_n)
        e2_c, lh2_c = eval_2b_np(u_c, w_c, W_c)
        np.savez_compressed(OUT / f"{sname}_cont.npz", u_2b=u_c, w=w_c, W=W_c, e2_mha=e2_c, lam_h2=lh2_c)

        if e2_c > 23.0:
            print(f"  [{sname}] cont e2={e2_c:.3f} > 23.0 mHa; skipping quantization.", flush=True)
            tried.append(dict(tag=sname, shape=[Rt, Bt, Ct], status="cont_high", cont_e2=e2_c, cont_lam_h2=lh2_c))
            (OUT / "gpu_b79_95_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
            continue

        # Stage 2: UNWIRED (b56-only) 7-bit PASS!
        W2_q = encode_with_g56_q7(u_c.reshape(Rt * Bt, N), addr_offset=N)
        W2_p, w_p, W_p = polish_2b_quantized_gpu(W2_q, w_c, W_c, step_lsb=1, rounds=5)
        W1_p = solve_1body(W2_p, w_p, W_p, wire_b0=False, sweeps=80)
        W_all = np.vstack([W1_p, W2_p])
        w_f, W_f, st_f = pull_wW_feasible_gpu(W_all, w_p, W_p, max_iter=350)
        if st_f["e2_mha"] < 21.5:
            best_verified = refit_compile_verify(f"{sname}_unw", W_all, w_f, W_f, best_verified, tried)

        # Stage 3: GPU FP32-Turbo b0-ONLY WIRED PASS (nout=25 via [8,8,9] -> another -6%!)
        if e2_c < 18.8:
            print(f"  [{sname}] Launching Stage 3 GPU-FP32 b0-ONLY wiring (cont e2={e2_c:.3f} mHa)...", flush=True)
            W2_w, w_w, W_w = wire_b0_only_gpu(u_c, w_c, W_c, sname)
            W1_w = solve_1body(W2_w, w_w, W_w, wire_b0=True, sweeps=80)
            W_all_w = np.vstack([W1_w, W2_w])
            w_fw, W_fw, st_fw = pull_wW_feasible_gpu(W_all_w, w_w, W_w, max_iter=350)
            if st_fw["e2_mha"] < 21.5:
                best_verified = refit_compile_verify(f"{sname}_b0w", W_all_w, w_fw, W_fw, best_verified, tried)

    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified score: {best_verified['score'] if best_verified else None}", flush=True)
    (OUT / "gpu_b79_95_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))

if __name__ == "__main__":
    main()
'''

script = (
    f'B64_REFIT = "{b64_refit}"\n'
    f'B64_GAUGE = "{b64_gauge}"\n'
    f'B64_H8 = "{b64_h8}"\n'
    + BODY
)
(KDIR / "run_gpu_b79_95.py").write_text(script)
meta = {
    "id": "jiyujia/qcc-chem-gpu-b79-95-20261201",
    "title": "qcc-chem-gpu-b79-95-20261201",
    "code_file": "run_gpu_b79_95.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": ["b05204047elias/vqcc-33-40-sota-deferred-phase-repair"],
}
(KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(f"Wrote {KDIR / 'run_gpu_b79_95.py'} ({len(script):,} bytes)")

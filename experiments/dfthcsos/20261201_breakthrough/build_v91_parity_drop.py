#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-parity-drop-20261201 (PRIVATE CPU).

Surgical higher-bit weight-5 parity rank drops (b2, b3, b4) on V91's safe H8 chains
(NEVER touching V91's five 240-245T 3-bit-low loaders k=0, 1, 5, 7, 11!):
- Rung 1 (k14_b234):   ONLY k=14 rank 23->20 (14 V91 .kmb files BYTE-IDENTICAL!)
- Rung 2 (k14_b234_r19): ONLY k=14 rank 23->19 (+b2 2nd weight-3 parity!)
- Rung 3 (chain121314): k=12 (24->22), k=13 (23->21), k=14 (23->20) (12 V91 .kmb BYTE-IDENTICAL!)
- Rung 4 (chains_safe): {12,13,14} + {8,9->10} + {3->4} (ALL five 240-245T loaders BYTE-IDENTICAL!)
Every rung runs exact FP64 (w,W) feasibility pull + H8 multi-seed 90s compilation on modified
slots only + dfthc_refit (arm=B + arm=A) + UNMODIFIED official dfthcsos/verify.py!
"""
import base64
import gzip
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
SRC = EXP / "kaggle_ccjjllt_gpu_turbo" / "run_gpu_turbo.py"

KERNEL_BODY = r'''# qcc-chem-v91-parity-drop-20261201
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
SUMMARY_NAME = "v91_parity_drop_summary.json"
E_GAP_MIN = 3.914898


def main():
    t0 = time.time()
    print(f"=== V91 HIGHER-BIT WEIGHT-5 PARITY DROP (device={DEV}) ===", flush=True)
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

    # Locate v91_base directory containing BOTH submission.npz AND all 15 shipped angle_k_*.kmb!
    npz_hits = [Path(p) for p in glob.glob("/kaggle/input/**/v91_base/submission.npz", recursive=True) if os.path.isfile(p)]
    if not npz_hits:
        raise FileNotFoundError("v91_base/submission.npz not found")
    SRC_BASE = npz_hits[0].parent
    BASE_DIR = OUT / "v91_base"
    if BASE_DIR.exists():
        shutil.rmtree(BASE_DIR)
    shutil.copytree(SRC_BASE, BASE_DIR)
    print(f"  Copied v91_base from {SRC_BASE} ({len(list(BASE_DIR.glob('angle_k_*.kmb')))} kmb files)", flush=True)

    inp = load_inputs(BASE_DIR / "submission.npz")
    z_base = dict(np.load(BASE_DIR / "submission.npz", allow_pickle=False))
    W_v91 = z_base["angle_words"].astype(np.int64)
    edges_list = [(int(p), int(c)) for p, c in z_base["tree_edges"]]
    w64_v91 = inp.w.astype(np.float64)
    W64_v91 = inp.W.astype(np.float64)
    Rt, Bt, Ct = w64_v91.shape
    N = 76; A = len(W_v91); H = (A + 15) // 16
    SCALE_RAD = np.pi / 64.0
    banks = np.arange(A, dtype=np.int64) >> 4
    lows = np.arange(A, dtype=np.int64) & 15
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

    T_t64 = torch.from_numpy(T_64).to(DEV)
    h1_base_t64 = torch.from_numpy(h1_base_64).to(DEV)
    pr_t = torch.from_numpy(pair_rows.astype(np.int64)).to(DEV)
    pc_t = torch.from_numpy(pair_cols.astype(np.int64)).to(DEV)
    ps_t64 = torch.from_numpy(pair_scale_64).to(DEV)
    inv_ps_t64 = torch.from_numpy(inv_ps_64).to(DEV)

    INT_TH = np.arange(128, dtype=np.float64) * SCALE_RAD
    INT_B56 = ((np.arange(128) >> 5) ^ (np.arange(128) >> 6)) & 1
    ALL128 = np.arange(128, dtype=np.int64)

    V91_SHIPPED_T = {0: 245, 1: 240, 2: 211, 3: 211, 4: 212, 5: 240, 6: 211, 7: 240,
                     8: 206, 9: 212, 10: 212, 11: 240, 12: 209, 13: 206, 14: 205}

    def smooth_abs(x, eps=1e-8):
        return torch.sqrt(x * x + eps)

    def decode_np(Wm):
        th = Wm.astype(np.float64) * SCALE_RAD; cs, sn = np.cos(th), np.sin(th)
        v = np.zeros((len(Wm), N), dtype=np.float64); v[:, 0] = 1.0
        for j, (p, c) in enumerate(edges_list):
            vp = v[:, p].copy(); vc = v[:, c].copy()
            v[:, p] = cs[:, j] * vp - sn[:, j] * vc
            v[:, c] = sn[:, j] * vp + cs[:, j] * vc
        return v

    def decode_one(w_row):
        th = w_row.astype(np.float64) * SCALE_RAD; cs, sn = np.cos(th), np.sin(th)
        v = np.zeros(N, dtype=np.float64); v[0] = 1.0
        for j, (p, c) in enumerate(edges_list):
            vp, vc = v[p], v[c]
            v[p] = cs[j] * vp - sn[j] * vc
            v[c] = sn[j] * vp + cs[j] * vc
        return v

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

    def eval_full_np(W_words, w64, W64):
        u_all = decode_np(W_words)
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

    # Row importance weights (protecting large-eigenvalue 1-body rows strongly!)
    u0 = decode_np(W_v91)
    u2_0 = u0[N:].reshape(Rt, Bt, N)
    P0 = (u2_0[:, :, pair_rows] * u2_0[:, :, pair_cols]) * pair_scale_64[None, None, :]
    X0 = np.einsum("rbm,rbc->rcm", P0, w64_v91)
    wx0 = np.einsum("rc,rcm->m", W64_v91, X0) / pair_scale_64
    wxm = np.zeros((N, N)); wxm[pair_rows, pair_cols] = wx0; wxm[pair_cols, pair_rows] = wx0
    h1_0 = 0.5 * ((h1_base_64 - wxm) + (h1_base_64 - wxm).T)
    ev0, ec0 = np.linalg.eigh(h1_0)
    ri0, ci0 = linear_sum_assignment(-np.abs(u0[:N] @ ec0))
    ev0_m = np.empty(N); ev0_m[ri0] = ev0[ci0]
    rw = np.ones(A, dtype=np.float64)
    rw[N:] = np.sum(w64_v91.reshape(-1, Ct) ** 2, axis=1)
    rw[:N] = 8.0 * np.median(rw[N:]) * (ev0_m ** 2 / max(float(np.mean(ev0_m ** 2)), 1e-12))

    def fit_sep(tgt, wt, n_restarts=10, seed=0):
        rng = np.random.default_rng(seed)
        by_b = [np.flatnonzero(banks == b) for b in range(H)]
        by_l = [np.flatnonzero(lows == lo) for lo in range(16)]
        best = None; best_lv = 1e300
        for ri in range(n_restarts):
            if ri == 0:
                f = np.zeros(H, dtype=np.int64); g = np.zeros(16, dtype=np.int64)
            else:
                f = rng.integers(0, 2, H, dtype=np.int64); g = rng.integers(0, 2, 16, dtype=np.int64)
            for _ in range(30):
                ch = False
                for b in range(H):
                    idx = by_b[b]; d = tgt[idx] ^ g[lows[idx]]
                    nb = 1 if wt[idx][d == 1].sum() > wt[idx][d == 0].sum() else 0
                    if nb != f[b]: f[b] = nb; ch = True
                for lo in range(16):
                    idx = by_l[lo]; d = tgt[idx] ^ f[banks[idx]]
                    nl = 1 if wt[idx][d == 1].sum() > wt[idx][d == 0].sum() else 0
                    if nl != g[lo]: g[lo] = nl; ch = True
                if not ch:
                    break
            lv = float(np.sum(wt * ((f[banks] ^ g[lows]) != tgt)))
            if lv < best_lv:
                best_lv = lv; best = (f.copy(), g.copy())
        return best

    def apply_parity_drop(Wk, k, bit_pos, mask_wires=(0, 1, 2, 3, 4), preserve_bits=(0, 1), preserve_weight5=False, seed=0):
        """Force XOR_{s in mask_wires} delta_bit(k, s, bit_pos) separable with min-cost angle flips."""
        prev = Wk[:, 5 * (k - 1):5 * k] if k > 0 else np.zeros((A, 5), dtype=np.int64)
        delta = Wk[:, 5 * k:5 * k + 5] ^ prev
        par = np.zeros(A, dtype=np.int64)
        for s in mask_wires:
            par ^= (delta[:, s] >> bit_pos) & 1
        if preserve_weight5:
            in_m = list(mask_wires)
            out_m = [s for s in range(5) if s not in mask_wires]
            moves_specs = [(s1, s2) for s1 in in_m for s2 in out_m]
        else:
            moves_specs = [(s,) for s in mask_wires]

        u_cur = decode_np(Wk)
        best_cost = np.full(A, 1e9)
        best_mv = [None] * A
        for a in range(A):
            ua = u_cur[a]; bc = 1e9; bv = None
            for mspec in moves_specs:
                rt = Wk[a].copy(); ok = True
                for s in mspec:
                    j = 5 * k + s; w0 = int(rt[j]); b56 = int(g_b56[a & 15, s])
                    cond = (INT_B56 == b56) & (((ALL128 >> bit_pos) & 1) == (((w0 >> bit_pos) & 1) ^ 1))
                    for pb in preserve_bits:
                        cond &= (((ALL128 >> pb) & 1) == ((w0 >> pb) & 1))
                    ci = np.where(cond)[0]
                    if ci.size == 0:
                        ok = False; break
                    rt[j] = int(ci[np.argmin(1.0 - np.cos(w0 * SCALE_RAD - INT_TH[ci]))])
                if not ok:
                    continue
                ut = decode_one(rt)
                c_v = 2.0 * (1.0 - float(ut @ ua) ** 2)
                if c_v < bc:
                    bc = c_v; bv = (mspec, [int(rt[5 * k + s]) for s in mspec])
            best_cost[a] = bc * rw[a]; best_mv[a] = bv

        f, g = fit_sep(par, best_cost, n_restarts=10, seed=seed + 100 * k + bit_pos)
        diff = (par ^ f[banks] ^ g[lows]).astype(bool)
        Wout = Wk.copy()
        for a in np.flatnonzero(diff):
            mspec, vals = best_mv[a]
            for s, val in zip(mspec, vals):
                Wout[a, 5 * k + s] = val
        return Wout, int(diff.sum())

    def pull_wW(W_all, w_np, W_np, max_iter=350):
        u_all = decode_np(W_all)
        u_1b = torch.from_numpy(u_all[:N].copy()).to(DEV)
        u_2b = u_all[N:].reshape(Rt, Bt, N)
        P_t = torch.from_numpy((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]).to(DEV)
        w64 = torch.nn.Parameter(torch.from_numpy(w_np.copy()).to(DEV))
        W64 = torch.nn.Parameter(torch.from_numpy(W_np.copy()).to(DEV))
        opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.5),
                                history_size=35, line_search_fn="strong_wolfe")
        best_st = [(w_np.copy(), W_np.copy())]; best_key = [1e30]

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
            loss = (
                400.0 * torch.relu(e1 - 0.0196) ** 2
                + 400.0 * torch.relu(e2 - 0.0196) ** 2
                + 0.1 * (e1_sq + e2_sq)
                + 15.0 * torch.relu(3.920 - e_gap) ** 2
                + 1e-8 * lh2_sm
            )
            loss.backward()
            e1m, e2m, eg = 1e3 * float(e1.item()), 1e3 * float(e2.item()), float(e_gap.item())
            key = max(0.0, e1m - 19.9) ** 2 + max(0.0, e2m - 19.9) ** 2 + 10.0 * max(0.0, 3.916 - eg) ** 2 + 1e-5 * float(lh2_sm.item())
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

    def eval_rung(tag, W_cand, recompile_slots):
        nonlocal best_verified
        ranks = [slot_rank(W_cand, k) for k in range(15)]
        print(f"\n================ RUNG {tag} (recompile={sorted(recompile_slots)}) ================", flush=True)
        print(f"  slot_ranks = {ranks}", flush=True)
        w_f, W_f, st_f = pull_wW(W_cand, w64_v91, W64_v91, max_iter=350)
        if st_f["e1_mha"] > 20.50 or st_f["e2_mha"] > 20.50:
            print(f"  [{tag}] pull above 20.50 mHa ({st_f['e1_mha']:.3f}, {st_f['e2_mha']:.3f}); skipping compile/refit.", flush=True)
            tried.append(dict(tag=tag, status="pull_high", ranks=ranks, pull=st_f))
            save_summary()
            return

        # Compile ONLY recompile_slots with H8 (multi-seed 90s); copy ALL OTHER slots byte-identically from v91_base!
        stage = OUT / f"stage_{tag}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        z_new = dict(z_base)
        z_new["angle_words"] = W_cand.astype(z_base["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(decode_np(W_cand)[N:].reshape(Rt, Bt, N), dtype=np.float64)
        z_new["W"] = np.ascontiguousarray(w_f, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_f + w_f.sum(axis=1), dtype=np.float64)
        dr.write_npz(stage / "submission.npz", z_new)

        slot_tof = {}
        kmx_dir = OUT / f"kmx_{tag}"; kmx_dir.mkdir(parents=True, exist_ok=True)
        for sk in range(15):
            if sk not in recompile_slots:
                shutil.copy2(BASE_DIR / f"angle_k_{sk}.kmb", stage / f"angle_k_{sk}.kmb")
                slot_tof[str(sk)] = V91_SHIPPED_T[sk]
            else:
                best_kmx, best_t = None, 10 ** 9
                for si in range(3):
                    try:
                        _ir, kmx_txt, st_h8 = H8.compile_slot(
                            W_cand, sk, batch_size=5, time_limit=90.0, seed=si * 29 + sk, verbose=False,
                        )
                        if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                            best_t = int(st_h8["toffolis"]); best_kmx = kmx_txt
                    except Exception as exc:
                        print(f"    k={sk} seed={si} err: {exc}", flush=True)
                if best_kmx is None:
                    raise RuntimeError(f"H8 compile failed on k={sk}")
                slot_tof[str(sk)] = best_t
                kp = kmx_dir / f"angle_k_{sk}.kmx"; kp.write_text(best_kmx)
                kickmix.Circuit.from_file(str(kp)).to_file(str(stage / f"angle_k_{sk}.kmb"))
                print(f"    compiled k={sk:2d} (rk={ranks[sk]:2d}): {best_t:4d} T (V91={V91_SHIPPED_T[sk]} T, diff={best_t-V91_SHIPPED_T[sk]:+d} T)", flush=True)

        t_pass = sum(slot_tof.values())
        print(f"  [{tag}] total 1-pass loader T = {t_pass} (V91 = 3304, diff = {t_pass - 3304:+d} T/pass = {2*(t_pass - 3304):+d} T_total)", flush=True)
        if t_pass >= 3304:
            print(f"  [{tag}] loader T >= 3304; skipping refit/verify.", flush=True)
            tried.append(dict(tag=tag, status="no_T_gain", ranks=ranks, slot_tof=slot_tof, t_pass=t_pass, pull=st_f))
            save_summary()
            return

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
            tried.append(dict(tag=tag, status="gate_fail", ranks=ranks, slot_tof=slot_tof, after=rep_b.get("after")))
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

        vres = official_verify(final_dir)
        sc = vres.get("score"); delta = None if sc is None else float(sc) - V91_SCORE
        print("  OFFICIAL JSON:", json.dumps(vres, default=str), flush=True)
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={vres.get('status')} score={sc} delta={delta} "
              f"lam_eff={vres.get('lambda_eff')} T={vres.get('toffoli_count')} Q={vres.get('num_qubits')} ***", flush=True)
        tried.append(dict(tag=tag, ranks=ranks, slot_tof=slot_tof, t_pass=t_pass, **vres, delta_vs_249036178_11=delta))
        if vres.get("status") == "PASS" and sc is not None and (best_verified is None or float(sc) < float(best_verified["score"])):
            best_verified = dict(tag=tag, ranks=ranks, slot_tof=slot_tof, t_pass=t_pass, **vres)
            bdir = OUT / "best_verified_dfthcsos"
            if bdir.exists():
                shutil.rmtree(bdir)
            shutil.copytree(final_dir, bdir)
            print(f"  NEW BEST VERIFIED SCORE: {float(sc):,.2f} (delta={delta:+,.2f}) -> {bdir}", flush=True)
        save_summary()

    save_summary()

    # RUNG 1: ONLY k=14 (+b2 +b3 +b4 -> rank 20, 14 V91 .kmb BYTE-IDENTICAL!)
    try:
        W1 = W_v91.copy()
        for bp, pres in [(2, (0, 1)), (3, (0, 1, 2)), (4, (0, 1, 2, 3))]:
            W1, nf = apply_parity_drop(W1, 14, bp, (0, 1, 2, 3, 4), pres)
            print(f"  [R1] k=14 +b{bp}: flips={nf}", flush=True)
        eval_rung("R1_k14_b234_rk20", W1, {14})
    except Exception as exc:
        print(f"  [R1] ERR: {exc}", flush=True); traceback.print_exc()

    # RUNG 2: ONLY k=14 (+b2(11111) +b2(01110) +b3(11111) +b4(11111) -> rank 19!)
    try:
        W2 = W1.copy()
        W2, nf = apply_parity_drop(W2, 14, 2, (1, 2, 3), (0, 1, 3, 4), preserve_weight5=True, seed=7)
        print(f"  [R2] k=14 +b2(01110): flips={nf}", flush=True)
        eval_rung("R2_k14_rk19", W2, {14})
    except Exception as exc:
        print(f"  [R2] ERR: {exc}", flush=True); traceback.print_exc()

    # RUNG 3: Chain {12, 13, 14} (12 V91 .kmb BYTE-IDENTICAL!)
    try:
        W3 = W_v91.copy()
        # Apply left-to-right: k=12 -> k=13 -> k=14!
        for k, bps in [(12, [2, 3]), (13, [2, 3, 4]), (14, [2, 3, 4])]:
            for bp in bps:
                pres = tuple(range(bp))
                W3, nf = apply_parity_drop(W3, k, bp, (0, 1, 2, 3, 4), pres)
                print(f"  [R3] k={k} +b{bp}: flips={nf}", flush=True)
        eval_rung("R3_chain121314", W3, {12, 13, 14})
    except Exception as exc:
        print(f"  [R3] ERR: {exc}", flush=True); traceback.print_exc()

    # RUNG 4: All safe H8 chains {12,13,14} + {8,9->10} + {3->4} (ALL five 240-245T V91 loaders BYTE-IDENTICAL!)
    try:
        W4 = W3.copy()
        for k, bps in [(3, [2, 3]), (8, [2, 3]), (9, [2, 3])]:
            for bp in bps:
                pres = tuple(range(bp))
                W4, nf = apply_parity_drop(W4, k, bp, (0, 1, 2, 3, 4), pres)
                print(f"  [R4] k={k} +b{bp}: flips={nf}", flush=True)
        eval_rung("R4_all_safe_chains", W4, {3, 4, 8, 9, 10, 12, 13, 14})
    except Exception as exc:
        print(f"  [R4] ERR: {exc}", flush=True); traceback.print_exc()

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
    kdir = EXP / "kaggle_jiyujia_v91_parity_drop"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_v91_parity_drop.py"
    kpath.write_text(b64 + "\n" + KERNEL_BODY)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-v91-parity-drop-20261201",
        "title": "qcc-chem-v91-parity-drop-20261201",
        "code_file": "run_v91_parity_drop.py",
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

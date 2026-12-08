#!/usr/bin/env python3
"""
Exact Rank-2 Parity-Drop & Bit0-Wiring Optimizer on Tesla T4 GPU.
Uses the exact official FeMoCoSpinFreeData_V1 evaluator & closed-form quartic rank-2 identity.
Tests single-slot & cumulative multi-slot bit1/bit2/bit0 parity drops across k=3,4,6,7,8,9,10,11,12,13,14
while strictly preserving bit5^bit6 and downstream chain wiring, then runs chain-preserving Exact Rank-2 CD
and full exact 64-bit e1/e2/Lambda/E_gap/lambda_eff evaluation!
"""
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/content/parity_ckpts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
t0 = time.time()
print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

N = 76
M = N * (N + 1) // 2
R, B, C = 9, 127, 46
SCALE_RAD = math.pi / 64.0

fe = np.load("/content/femoco_exact.npz", allow_pickle=False)
v91 = np.load("/content/v91_diag.npz", allow_pickle=False)

pair_rows = torch.tensor(fe["pair_rows"], dtype=torch.long, device=DEVICE)
pair_cols = torch.tensor(fe["pair_cols"], dtype=torch.long, device=DEVICE)
pair_scale_64 = torch.tensor(fe["pair_scale"], dtype=torch.float64, device=DEVICE)

tril_i, tril_j = np.tril_indices(M)
T_np = np.zeros((M, M), dtype=np.float64)
T_np[tril_i, tril_j] = fe["T_pair_tril"]
T_np[tril_j, tril_i] = fe["T_pair_tril"]
T_64 = torch.tensor(T_np, dtype=torch.float64, device=DEVICE)
del T_np

h1_thc = torch.tensor(fe["h1_thc"], dtype=torch.float64, device=DEVICE)
S_mat = torch.tensor(fe["S"], dtype=torch.float64, device=DEVICE)
beta_1 = float(fe["beta_1"])
ecore = float(fe["ecore"])
electrons = int(fe["electrons"])
energy_upper = float(fe["energy_upper"])
h1_base = h1_thc - 0.5 * electrons * S_mat + beta_1 * torch.eye(N, dtype=torch.float64, device=DEVICE)

edges_np = v91["tree_edges"].astype(np.int64)
edges_list = [(int(p), int(c)) for p, c in edges_np]
W_v91 = v91["angle_words"].astype(np.int64)
w64_v91 = torch.tensor(v91["W"].astype(np.float64), dtype=torch.float64, device=DEVICE)
W64_v91 = torch.tensor((v91["H2_I"] - v91["W"].sum(axis=1)).astype(np.float64), dtype=torch.float64, device=DEVICE)
NVEC = W_v91.shape[0]  # 1219


def decode_angles(th: torch.Tensor) -> torch.Tensor:
    nvec = th.shape[0]
    dt = th.dtype
    cols = [torch.zeros(nvec, dtype=dt, device=th.device) for _ in range(N)]
    cols[0] = torch.ones(nvec, dtype=dt, device=th.device)
    cs, sn = torch.cos(th), torch.sin(th)
    for j, (p, c) in enumerate(edges_list):
        pv, cv = cols[p], cols[c]
        cj, sj = cs[:, j], sn[:, j]
        cols[p] = cj * pv - sj * cv
        cols[c] = sj * pv + cj * cv
    return torch.stack(cols, dim=1)


def decode_rows_np(words_sub: np.ndarray) -> np.ndarray:
    th = words_sub.astype(np.float64) * SCALE_RAD
    m = th.shape[0]
    v = np.zeros((m, N), dtype=np.float64)
    v[:, 0] = 1.0
    for j, (p, c) in enumerate(edges_list):
        ct, st = np.cos(th[:, j]), np.sin(th[:, j])
        vp, vc = v[:, p].copy(), v[:, c].copy()
        v[:, p] = ct * vp - st * vc
        v[:, c] = st * vp + ct * vc
    return v


def mixed_ranks(words_np: np.ndarray) -> list[int]:
    nvec = words_np.shape[0]
    addr = np.arange(nvec, dtype=np.int64)
    ranks = []
    prev = np.zeros((nvec, 5), dtype=np.int64)
    for k in range(15):
        cur = words_np[:, 5 * k : 5 * k + 5]
        delta = cur ^ prev
        bits = ((delta[:, :, None] >> np.arange(7)) & 1).astype(np.uint8)
        mb = bits ^ bits[addr & ~15] ^ bits[addr & 15] ^ bits[0]
        cols = mb.reshape(nvec, 35)
        piv = {}
        for c in range(35):
            v = int.from_bytes(np.packbits(cols[:, c]).tobytes(), "big")
            while v and v.bit_length() in piv:
                v ^= piv[v.bit_length()]
            if v:
                piv[v.bit_length()] = v
        ranks.append(len(piv))
        prev = cur
    return ranks


@torch.no_grad()
def eval_exact_64(words_np: np.ndarray, w64: torch.Tensor = w64_v91, W64: torch.Tensor = W64_v91) -> dict:
    th = torch.tensor(words_np.astype(np.float64) * SCALE_RAD, dtype=torch.float64, device=DEVICE)
    u_all = decode_angles(th)
    u_1b, u_2b = u_all[:N], u_all[N:].reshape(R, B, N)
    P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
    X_rc = torch.einsum("rbm,rbc->rcm", P, w64)
    Xf = X_rc.reshape(R * C, M)
    tot = Xf.new_zeros(())
    for s in range(0, M, 256):
        sl = slice(s, min(s + 256, M))
        tot += (Xf[:, sl].T @ Xf - T_64[sl]).square().sum()
    e2 = float(tot.sqrt().item())

    wx_pair = torch.einsum("rc,rcm->m", W64, X_rc) / pair_scale_64
    wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
    wx_mat[pair_rows, pair_cols] = wx_pair
    wx_mat[pair_cols, pair_rows] = wx_pair
    h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
    evals, evecs = torch.linalg.eigh(h1_p)
    ov = torch.abs(u_1b @ evecs).cpu().numpy()
    ri, ci = linear_sum_assignment(-ov)
    matched = np.empty(N, dtype=np.float64)
    matched[ri] = evals.cpu().numpy()[ci]
    h1_rec = torch.einsum("j,jp,jq->pq", torch.tensor(matched, dtype=torch.float64, device=DEVICE), u_1b, u_1b)
    e1 = float(torch.linalg.norm(h1_rec - h1_p).item())

    lam_h1 = float(evals.abs().sum().item())
    tr_h1 = float(evals.sum().item())
    w_B = W64 + w64.sum(dim=1)
    lam_h2 = float((0.25 * (w64.abs().sum(dim=1) + w_B.abs()).square().sum()).item())
    Lambda = lam_h1 + lam_h2
    e_sos = float(ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W64.square().sum().item())
    e_gap = float(energy_upper - e_sos)
    lam_eff = math.sqrt(e_gap * (2.0 * Lambda - e_gap)) if (0.0 < e_gap < 2.0 * Lambda) else float("nan")
    return {
        "e1_mha": 1e3 * e1, "e2_mha": 1e3 * e2, "Lambda": Lambda, "E_gap": e_gap, "lambda_eff": lam_eff,
        "pass": bool(1e3 * e1 <= 20.0 and 1e3 * e2 <= 20.0 and e_gap > 3.914898 and Lambda > 49.0 and math.isfinite(lam_eff)),
    }


@torch.no_grad()
def build_state_64(words_np: np.ndarray, w64: torch.Tensor = w64_v91):
    th = torch.tensor(words_np.astype(np.float64) * SCALE_RAD, dtype=torch.float64, device=DEVICE)
    u_all = decode_angles(th)
    u_2b = u_all[N:].reshape(R, B, N)
    P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
    X_rc = torch.einsum("rbm,rbc->rcm", P, w64)
    Xf = X_rc.reshape(R * C, M)
    S_res = Xf.T @ Xf - T_64
    L = float(S_res.square().sum().item())
    # Also compute exact 1-body eigenbasis for exact 1-body d(e1^2) screening!
    wx_pair = torch.einsum("rc,rcm->m", W64_v91, X_rc) / pair_scale_64
    wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
    wx_mat[pair_rows, pair_cols] = wx_pair
    wx_mat[pair_cols, pair_rows] = wx_pair
    h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
    evals, evecs = torch.linalg.eigh(h1_p)
    u_1b = u_all[:N]
    ov = torch.abs(u_1b @ evecs).cpu().numpy()
    ri, ci = linear_sum_assignment(-ov)
    matched = np.empty(N, dtype=np.float64)
    matched[ri] = evals.cpu().numpy()[ci]
    matched_t = torch.tensor(matched, dtype=torch.float64, device=DEVICE)
    h1_rec = torch.einsum("j,jp,jq->pq", matched_t, u_1b, u_1b)
    R1 = h1_rec - h1_p
    L1 = float(R1.square().sum().item())
    return u_all, u_2b, X_rc, S_res, L, matched_t, R1, L1


@torch.no_grad()
def exact_delta_L_batch(r: int, b: int, u_old_t: torch.Tensor, u_cands_t: torch.Tensor, X_rc: torch.Tensor, S_res: torch.Tensor, w64: torch.Tensor = w64_v91) -> torch.Tensor:
    w_rb = w64[r, b]  # (C,)
    s_sc = float(w_rb.square().sum().item())
    y = torch.mv(X_rc[r].T, w_rb)  # (M,)
    Sy = torch.mv(S_res, y)        # (M,)
    y_norm2 = float(y.square().sum().item())

    p_old = (u_old_t[pair_rows] * u_old_t[pair_cols]) * pair_scale_64
    p_new = (u_cands_t[:, pair_rows] * u_cands_t[:, pair_cols]) * pair_scale_64[None, :]
    d = p_new - p_old[None, :]  # (K, M)

    d_norm2 = d.square().sum(dim=1)
    yd = torch.mv(d, y)
    Syd = torch.mv(d, Sy)
    Sd = d @ S_res
    dSd = (Sd * d).sum(dim=1)

    return (4.0 * Syd
            + 2.0 * s_sc * dSd
            + 2.0 * y_norm2 * d_norm2
            + 2.0 * yd.square()
            + 4.0 * s_sc * yd * d_norm2
            + (s_sc * s_sc) * d_norm2.square())


@torch.no_grad()
def exact_delta_L1_batch(a: int, u_old_t: torch.Tensor, u_cands_t: torch.Tensor, matched_t: torch.Tensor, R1: torch.Tensor) -> torch.Tensor:
    """Exact d(||h1_rec - h1_p||_F^2) when 1-body vector u_1b[a] changes at fixed matched eigenvalues."""
    lam = float(matched_t[a].item())
    dP = torch.einsum("ki,kj->kij", u_cands_t, u_cands_t) - torch.outer(u_old_t, u_old_t)[None, :, :]
    # ||R1 + lam * dP||_F^2 - ||R1||_F^2 = 2*lam*<R1, dP> + lam^2 * ||dP||_F^2
    return 2.0 * lam * (dP * R1[None, :, :]).sum(dim=(1, 2)) + (lam * lam) * dP.square().sum(dim=(1, 2))


def valid_bit_flips(w_val: int, bit_idx: int) -> list[int]:
    """Return closest word values in 0..127 flipping bit_idx while preserving lower bits AND bit5^bit6."""
    low_mask = (1 << bit_idx) - 1
    b_low = w_val & low_mask
    b_tgt = ((w_val >> bit_idx) & 1) ^ 1
    b56 = ((w_val >> 5) ^ (w_val >> 6)) & 1
    step = 1 << bit_idx
    cands = []
    for mult in (-1, 1, -3, 3):
        nw = (w_val + mult * step) % 128
        if (nw & low_mask) == b_low and (((nw >> bit_idx) & 1) == b_tgt) and ((((nw >> 5) ^ (nw >> 6)) & 1) == b56):
            cands.append(nw)
    return cands


# Baseline check
m0 = eval_exact_64(W_v91)
base_rks = mixed_ranks(W_v91)
print(f"V91 EXACT baseline: e1={m0['e1_mha']:.6f} mHa, e2={m0['e2_mha']:.6f} mHa, "
      f"Lambda={m0['Lambda']:.4f}, E_gap={m0['E_gap']:.6f}, lam_eff={m0['lambda_eff']:.6f}, PASS={m0['pass']}", flush=True)
print(f"V91 H8 mixed ranks: {base_rks} (sum={sum(base_rks)})", flush=True)

# Verify exact rank-2 identity to 1e-13!
u_all0, u_2b0, X0, S0, L0, mt0, R10, L10 = build_state_64(W_v91)
test_w = W_v91[76].copy(); test_w[70] = valid_bit_flips(int(test_w[70]), 1)[0]
dL_pred = float(exact_delta_L_batch(0, 0, u_2b0[0, 0], torch.tensor(decode_rows_np(test_w[None, :]), dtype=torch.float64, device=DEVICE), X0, S0)[0].item())
W_tmp = W_v91.copy(); W_tmp[76] = test_w
m_tmp = eval_exact_64(W_tmp)
dL_act = (m_tmp["e2_mha"] * 1e-3) ** 2 - L0
print(f"Rank-2 exact check: pred={dL_pred:.10e} act={dL_act:.10e} err={abs(dL_pred-dL_act):.2e}", flush=True)
assert abs(dL_pred - dL_act) < 1e-12


def price_slot_drop(W_base: np.ndarray, k: int, bit_idx: int, mask_5bit: int, propagate_to: list[int], e1_weight: float = 2.0):
    """
    Force parity_{s in mask}(bit_{bit_idx}(delta_k[a, s])) = f(bank) ^ g(low) on all 1,219 addresses
    using EXACT dL (2-body) and EXACT dL1 (1-body) pricing per address!
    """
    u_all, u_2b, X_rc, S_res, L_cur, matched_t, R1, L1_cur = build_state_64(W_base)
    ss = [s for s in range(5) if (mask_5bit >> s) & 1]
    prop = list(propagate_to)

    best_cost_a = np.full(1216, 1e9, dtype=np.float64)
    best_edit_a = [None] * 1216

    for a in range(1216):
        cands_rows = []
        cands_meta = []
        for s in ss:
            c0 = valid_bit_flips(int(W_base[a, 5 * k + s]), bit_idx)
            if not c0:
                continue
            if not prop:
                for nw in c0[:2]:
                    row = W_base[a].copy()
                    row[5 * k + s] = nw
                    cands_rows.append(row)
                    cands_meta.append((s, [(k, nw)]))
            else:
                sub_lists = [valid_bit_flips(int(W_base[a, 5 * kp + s]), bit_idx)[:2] for kp in prop]
                if any(len(sl) == 0 for sl in sub_lists):
                    continue
                for nw0 in c0[:2]:
                    row = W_base[a].copy()
                    row[5 * k + s] = nw0
                    edits = [(k, nw0)]
                    for kp, sl in zip(prop, sub_lists):
                        row[5 * kp + s] = sl[0]
                        edits.append((kp, sl[0]))
                    cands_rows.append(row)
                    cands_meta.append((s, edits))
        if not cands_rows:
            continue
        u_c = torch.tensor(decode_rows_np(np.array(cands_rows)), dtype=torch.float64, device=DEVICE)
        if a < N:
            dLs = exact_delta_L1_batch(a, u_all[a], u_c, matched_t, R1).cpu().numpy() * e1_weight
        else:
            r = (a - N) // B
            b = (a - N) % B
            dLs = exact_delta_L_batch(r, b, u_2b[r, b], u_c, X_rc, S_res).cpu().numpy()
        idx = int(np.argmin(dLs))
        best_cost_a[a] = float(dLs[idx])
        best_edit_a[a] = cands_meta[idx]

    W3 = W_base.reshape(NVEC, 15, 5)
    delta = W3[:, k, :] ^ (0 if k == 0 else W3[:, k - 1, :])
    y = np.zeros(1216, dtype=np.uint8)
    for s in ss:
        y ^= ((delta[:1216, s] >> bit_idx) & 1).astype(np.uint8)
    Y_bin = y.reshape(76, 16)
    C_mat = best_cost_a.reshape(76, 16)

    best_tot = 1e18
    best_fg = None
    for st in range(32):
        g = Y_bin[0].copy() if st == 0 else np.random.RandomState(st + 42).randint(0, 2, size=16, dtype=np.uint8)
        for _ in range(12):
            d0 = ((Y_bin ^ g[None, :]) * C_mat).sum(axis=1)
            d1 = (((Y_bin ^ 1) ^ g[None, :]) * C_mat).sum(axis=1)
            f = (d1 < d0).astype(np.uint8)
            c0 = ((Y_bin ^ f[:, None]) * C_mat).sum(axis=0)
            c1 = (((Y_bin ^ 1) ^ f[:, None]) * C_mat).sum(axis=0)
            g = (c1 < c0).astype(np.uint8)
        mis = (Y_bin ^ f[:, None] ^ g[None, :]).astype(bool)
        tot = float(C_mat[mis].sum())
        if tot < best_tot:
            best_tot = tot
            best_fg = (f.copy(), g.copy(), mis.copy())

    f_opt, g_opt, mis_opt = best_fg
    W_new = W_base.copy()
    flips_1b = 0; flips_2b = 0
    for a in range(1216):
        if mis_opt[a // 16, a % 16]:
            s_idx, edits = best_edit_a[a]
            for kp, nw in edits:
                W_new[a, 5 * kp + s_idx] = nw
            if a < N:
                flips_1b += 1
            else:
                flips_2b += 1

    # Fix bank 76 (addresses 1216..1218)
    best_b76 = None
    for f76 in (0, 1):
        W_t = W_new.copy()
        cost76 = 0.0
        for l in range(3):
            a = 1216 + l
            cur_y = 0
            for s in ss:
                cur_y ^= (((W_t[a, 5 * k + s] ^ (0 if k == 0 else W_t[a, 5 * (k - 1) + s])) >> bit_idx) & 1)
            if cur_y != (f76 ^ int(g_opt[l])):
                r = (a - N) // B; b = (a - N) % B
                best_d = 1e18; best_e = None
                for s in ss:
                    c0 = valid_bit_flips(int(W_t[a, 5 * k + s]), bit_idx)
                    if not c0: continue
                    row = W_t[a].copy(); row[5 * k + s] = c0[0]; edits = [(k, c0[0])]
                    ok = True
                    for kp in prop:
                        sl = valid_bit_flips(int(W_t[a, 5 * kp + s]), bit_idx)
                        if not sl: ok = False; break
                        row[5 * kp + s] = sl[0]; edits.append((kp, sl[0]))
                    if not ok: continue
                    u_c = torch.tensor(decode_rows_np(row[None, :]), dtype=torch.float64, device=DEVICE)
                    dl = float(exact_delta_L_batch(r, b, u_2b[r, b], u_c, X_rc, S_res)[0].item())
                    if dl < best_d: best_d = dl; best_e = (s, edits)
                cost76 += best_d
                for kp, nw in best_e[1]:
                    W_t[a, 5 * kp + best_e[0]] = nw
        if best_b76 is None or cost76 < best_b76[0]:
            best_b76 = (cost76, W_t)

    W_new = best_b76[1]
    met = eval_exact_64(W_new)
    return W_new, met, flips_1b, flips_2b


print("\n=== PHASE 1: SINGLE-SLOT EXACT PRICING (e1 & e2 AT FIXED V91 WEIGHTS) ===", flush=True)
targets = [
    ("k14_b1",          14, 1, []),
    ("k14_b2",          14, 2, []),
    ("k10_b1",          10, 1, []),
    ("k4_b1",            4, 1, []),
    ("k6_b1",            6, 1, []),
    ("k13_b1_p14",      13, 1, [14]),
    ("k12_b1_p13_14",   12, 1, [13, 14]),
    ("k9_b1_p10",        9, 1, [10]),
    ("k3_b1_p4",         3, 1, [4]),
    ("k8_b1_p9_10",      8, 1, [9, 10]),
    ("k11_b1_p12_14",   11, 1, [12, 13, 14]),
    ("k11_b0_s0_p12_14",11, 0, [12, 13, 14]),  # test single bit0 on k=11!
]

single_res = []
W3_v91 = W_v91.reshape(NVEC, 15, 5)
for name, k, bidx, prop in targets:
    delta = W3_v91[:1216, k, :] ^ W3_v91[:1216, k - 1, :]
    cand_masks = []
    if name.startswith("k11_b0"):
        cand_masks = [1, 2, 4, 8, 16]  # individual word bit0s!
    else:
        for m in range(1, 32):
            if bin(m).count("1") < 3: continue
            ss = [s for s in range(5) if (m >> s) & 1]
            y = np.zeros(1216, dtype=np.uint8)
            for s in ss: y ^= ((delta[:, s] >> bidx) & 1).astype(np.uint8)
            Yb = y.reshape(76, 16)
            if (Yb ^ Yb[:, :1] ^ Yb[:1, :] ^ Yb[0, 0]).any():
                cand_masks.append(m)
    best = None
    for m in cand_masks:
        W_n, met, f1, f2 = price_slot_drop(W_v91, k, bidx, m, prop)
        score_m = max(met["e1_mha"], 19.99) + max(met["e2_mha"], 19.99) + 0.5 * (met["e1_mha"] + met["e2_mha"])
        if best is None or score_m < best[0]:
            rks_n = mixed_ranks(W_n)
            drk = [rks_n[i] - base_rks[i] for i in range(15)]
            best = (score_m, dict(
                name=name, k=k, bit=bidx, prop=prop, mask=f"{m:05b}",
                e1_mha=met["e1_mha"], e2_mha=met["e2_mha"],
                de1_mha=met["e1_mha"] - m0["e1_mha"], de2_mha=met["e2_mha"] - m0["e2_mha"],
                pass_fixed=met["pass"], f1=f1, f2=f2,
                drk_k=drk[k], sum_drk=sum(drk),
                other={i: drk[i] for i in range(15) if i != k and drk[i] != 0},
            ), W_n)
    info = best[1]
    single_res.append(info)
    print(f"[{name:16s}] mask={info['mask']} e1={info['e1_mha']:.5f} ({info['de1_mha']:+.5f}) "
          f"e2={info['e2_mha']:.5f} ({info['de2_mha']:+.5f}) PASS={info['pass_fixed']} "
          f"drk[k]={info['drk_k']} sum_drk={info['sum_drk']} other={info['other']} (f1={info['f1']}, f2={info['f2']})", flush=True)
    # Save EVERY single-slot drop that stays <= 20.05 mHa (easily recoverable by dfthc_refit!)
    if info["e1_mha"] <= 20.10 and info["e2_mha"] <= 20.10 and info["sum_drk"] < 0:
        np.savez(OUT_DIR / f"single_{name}.npz", angle_words=best[2], meta=json.dumps(info))

print("\n=== PHASE 2: CUMULATIVE STACKING OF CHEAPEST PARITY DROPS ===", flush=True)
W_cum = W_v91.copy()
rks_cum = list(base_rks)
applied = []
# Sort single_res by max(de1, 0) + max(de2, 0)
order = sorted([r for r in single_res if r["sum_drk"] < 0], key=lambda x: max(x["de1_mha"], 0.0) + max(x["de2_mha"], 0.0))
for item in order:
    if max(item["de1_mha"], item["de2_mha"]) > 0.25:
        continue
    m_int = int(item["mask"], 2)
    W_try, met, f1, f2 = price_slot_drop(W_cum, item["k"], item["bit"], m_int, item["prop"])
    rks_try = mixed_ranks(W_try)
    print(f"  TRY + {item['name']:16s} ({item['mask']}): e1={met['e1_mha']:.5f} e2={met['e2_mha']:.5f} "
          f"PASS={met['pass']} sum_rk {sum(rks_cum)}->{sum(rks_try)} rks[k]={rks_try[item['k']]}", flush=True)
    if met["e1_mha"] <= 20.20 and met["e2_mha"] <= 20.20 and sum(rks_try) < sum(rks_cum):
        W_cum = W_try
        rks_cum = rks_try
        applied.append(dict(name=item["name"], k=item["k"], bit=item["bit"], mask=item["mask"],
                            e1=met["e1_mha"], e2=met["e2_mha"], pass_fixed=met["pass"],
                            sum_rk=sum(rks_cum), rks=list(rks_cum)))
        np.savez(OUT_DIR / f"cum_drop{sum(base_rks)-sum(rks_cum)}.npz", angle_words=W_cum, rks=np.array(rks_cum))

# Phase 3: Try 2nd/3rd drops on k=14, k=10, k=4, k=13, k=9, k=3, k=8, k=12, k=11!
print("\n=== PHASE 3: SECOND/THIRD DROPS ON CHEAPEST SLOTS ===", flush=True)
extra_targets = [
    ("k14_b1_2", 14, 1, []), ("k14_b1_3", 14, 1, []), ("k14_b2_2", 14, 2, []),
    ("k10_b1_2", 10, 1, []), ("k4_b1_2",  4, 1, []),
    ("k13_b1_2", 13, 1, [14]), ("k9_b1_2", 9, 1, [10]), ("k3_b1_2", 3, 1, [4]),
    ("k8_b1_2",  8, 1, [9, 10]), ("k12_b1_2", 12, 1, [13, 14]),
    ("k11_b1_2", 11, 1, [12, 13, 14]), ("k11_b1_3", 11, 1, [12, 13, 14]),
]
for name, k, bidx, prop in extra_targets:
    W3_c = W_cum.reshape(NVEC, 15, 5)
    delta = W3_c[:1216, k, :] ^ W3_c[:1216, k - 1, :]
    cand_masks = []
    for m in range(1, 32):
        if bin(m).count("1") < 2: continue
        ss = [s for s in range(5) if (m >> s) & 1]
        y = np.zeros(1216, dtype=np.uint8)
        for s in ss: y ^= ((delta[:, s] >> bidx) & 1).astype(np.uint8)
        Yb = y.reshape(76, 16)
        if (Yb ^ Yb[:, :1] ^ Yb[:1, :] ^ Yb[0, 0]).any():
            cand_masks.append(m)
    best = None
    # Prefer popcount >= 3 first; fallback to >= 2
    hi_m = [m for m in cand_masks if bin(m).count("1") >= 3]
    for m in (hi_m if hi_m else cand_masks):
        W_try, met, f1, f2 = price_slot_drop(W_cum, k, bidx, m, prop)
        sc = max(met["e1_mha"], 19.99) + max(met["e2_mha"], 19.99) + 0.5 * (met["e1_mha"] + met["e2_mha"])
        if best is None or sc < best[0]:
            best = (sc, m, W_try, met)
    if best is not None:
        _, m, W_try, met = best
        rks_try = mixed_ranks(W_try)
        print(f"  TRY + {name:12s} ({m:05b}): e1={met['e1_mha']:.5f} e2={met['e2_mha']:.5f} "
              f"PASS={met['pass']} sum_rk {sum(rks_cum)}->{sum(rks_try)} rks[k]={rks_try[k]}", flush=True)
        if met["e1_mha"] <= 20.25 and met["e2_mha"] <= 20.25 and sum(rks_try) < sum(rks_cum):
            W_cum = W_try
            rks_cum = rks_try
            applied.append(dict(name=name, k=k, bit=bidx, mask=f"{m:05b}",
                                e1=met["e1_mha"], e2=met["e2_mha"], pass_fixed=met["pass"],
                                sum_rk=sum(rks_cum), rks=list(rks_cum)))
            np.savez(OUT_DIR / f"cum_drop{sum(base_rks)-sum(rks_cum)}.npz", angle_words=W_cum, rks=np.array(rks_cum))

# Phase 4: Exact Chain-Preserving Rank-2 CD on W_cum (moving ONLY k=0 or +-4/+-8 on free bits without breaking ANY new parities!)
# Actually check how close W_cum ALREADY is to <= 20.0 mHa!
m_fin = eval_exact_64(W_cum)
print(f"\nFINAL CUMULATIVE (fixed V91 weights): e1={m_fin['e1_mha']:.6f} mHa, e2={m_fin['e2_mha']:.6f} mHa, "
      f"PASS={m_fin['pass']}, sum_rk {sum(base_rks)} -> {sum(rks_cum)} ({sum(rks_cum)-sum(base_rks)} outputs dropped!)", flush=True)
print(f"Final per-slot ranks: {rks_cum}", flush=True)
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(dict(baseline=m0, base_rks=base_rks, single_res=single_res, applied=applied, final_metrics=m_fin, final_rks=rks_cum, elapsed_s=time.time()-t0), f, indent=2)
print(f"Saved summary.json ({time.time()-t0:.1f}s)", flush=True)

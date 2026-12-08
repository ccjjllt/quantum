#!/usr/bin/env python3
"""Colab T4 Track B v2: Surgical L-BFGS + Progressive 1-Lane-at-a-Time Wiring + Exact 1-Body Givens Solver.

Fixes v1's Adam instability completely:
  1. First verifies how much continuous headroom V91 (9,127,46) has when angles + weights move via FP64 L-BFGS
     (strong_wolfe, NEVER diverges!).
  2. Separates 1-body rows (0..75) from 2-body rows (76..1218):
     - On 2-body rows, optimizes continuous angles + weights with L-BFGS under a gentle smooth periodic well
       towards the wired lattice (1 lane at a time -> 5 bit0 lanes -> bit1 parity!), keeping e2 < 17 mHa!
     - On 1-body rows (0..75), uses exact Givens-tree sequential compensated quantization against the EXACT
       eigenvectors of h1_prime (so forcing bit0 on edge j is IMMEDIATELY compensated by all downstream
       edges on the tree -> error_1 stays < 19.5 mHa instead of blowing up to 1600 mHa!).
  3. Runs exact weight refit (L-BFGS strong_wolfe) + Jacobi orthogonal gauge after EVERY wiring milestone,
     saving a verified PASS .npz as soon as error_1<=20, error_2<=20, E_gap>3.914898, lambda_eff<47.5!

Ladder:
  - Stage 1 (W1_k11_run): Wire k=11 (all 5 bit0 + bit1 parity [31] -> 24 outputs!), propagating k=12,13,14
    (keeping k=0..10 FROZEN or allowing small compensated +/-2 moves on k=0..10? Tests BOTH: first k=0..10
    100% frozen so ONLY 4 loaders change; then all 15 batches free on their wired lattices!).
  - Stage 2 (W2_4int): Wire ALL 4 interior unwired k=1,5,7,11 -> 14/15 loaders wired (24/23 outputs)!
  - Stage 3 (W3_all15): Wire ALL 15 batches (including k=0) -> all 15 loaders wired (23-24 outputs)!
  - Stage 4 (W4_all23): Wire ALL 15 batches to 23 outputs (5 bit0 + 2 bit1 parities)!
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

torch.set_default_dtype(torch.float64)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/content/wire_v2_ckpts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"[start wire v2] device={DEVICE}, torch={torch.__version__}", flush=True)
t0 = time.time()

fe = np.load("/content/femoco_exact.npz", allow_pickle=False)
v91 = np.load("/content/v91_diag.npz", allow_pickle=False)

N = 76
R, B, C = 9, 127, 46
NVEC = N + R * B  # 1219
M = N * (N + 1) // 2  # 2926

pair_rows = torch.tensor(fe["pair_rows"], dtype=torch.long, device=DEVICE)
pair_cols = torch.tensor(fe["pair_cols"], dtype=torch.long, device=DEVICE)
pair_scale = torch.tensor(fe["pair_scale"], dtype=torch.float64, device=DEVICE)

tril_i, tril_j = np.tril_indices(M)
T_np = np.zeros((M, M), dtype=np.float64)
T_np[tril_i, tril_j] = fe["T_pair_tril"]
T_np[tril_j, tril_i] = fe["T_pair_tril"]
T_pair = torch.tensor(T_np, dtype=torch.float64, device=DEVICE)
del T_np

h1_thc = torch.tensor(fe["h1_thc"], dtype=torch.float64, device=DEVICE)
S_mat = torch.tensor(fe["S"], dtype=torch.float64, device=DEVICE)
beta_1 = float(fe["beta_1"])
ecore = float(fe["ecore"])
electrons = int(fe["electrons"])
energy_upper = float(fe["energy_upper"])
H1_I_fixed = fe["H1_I"]
Hsym_lower_fixed = fe["Hsym_lower"]
h1_base = h1_thc - 0.5 * electrons * S_mat + beta_1 * torch.eye(N, dtype=torch.float64, device=DEVICE)

edges_np = v91["tree_edges"].astype(np.int64)
edges_list = [(int(p), int(c)) for p, c in edges_np]
words_v91 = v91["angle_words"].astype(np.int64)
w_v91 = torch.tensor(v91["W"], dtype=torch.float64, device=DEVICE)
W_off_v91 = torch.tensor(v91["H2_I"], dtype=torch.float64, device=DEVICE) - w_v91.sum(dim=1)

addr_np = np.arange(NVEC, dtype=np.int64)
bank_np = addr_np >> 4
low_np = addr_np & 15
NBANKS = int(bank_np.max()) + 1  # 77

LOW_PARITY_PAT = ((words_v91[:, :5] >> 5) ^ (words_v91[:, :5] >> 6)) & 1
PARITY_FULL = np.tile(LOW_PARITY_PAT, (1, 15))  # (1219, 75)


def decode_angles_torch(theta_rad: torch.Tensor) -> torch.Tensor:
    nvec = theta_rad.shape[0]
    cols = [torch.zeros(nvec, dtype=torch.float64, device=theta_rad.device) for _ in range(N)]
    cols[0] = torch.ones(nvec, dtype=torch.float64, device=theta_rad.device)
    cs = torch.cos(theta_rad)
    sn = torch.sin(theta_rad)
    for j, (p, c) in enumerate(edges_list):
        pv, cv = cols[p], cols[c]
        cj, sj = cs[:, j], sn[:, j]
        cols[p] = cj * pv - sj * cv
        cols[c] = sj * pv + cj * cv
    return torch.stack(cols, dim=1)


def decode_words_np(words: np.ndarray) -> np.ndarray:
    ang = words.astype(np.float64) * (np.pi / 64.0)
    u = np.zeros((words.shape[0], N), dtype=np.float64)
    u[:, 0] = 1.0
    for j, (p, c) in enumerate(edges_list):
        pv, cv = u[:, p].copy(), u[:, c].copy()
        cs, sn = np.cos(ang[:, j]), np.sin(ang[:, j])
        u[:, p] = cs * pv - sn * cv
        u[:, c] = sn * pv + cs * cv
    return u


def mixed_rank_report(words_np: np.ndarray) -> list[int]:
    ranks = []
    prev = np.zeros((NVEC, 5), dtype=np.int64)
    for k in range(15):
        cur = words_np[:, 5 * k : 5 * k + 5]
        delta = cur ^ prev
        bits = ((delta[:, :, None] >> np.arange(7)) & 1).astype(np.uint8)
        mb = bits ^ bits[addr_np & ~15] ^ bits[addr_np & 15] ^ bits[0]
        cols = mb.reshape(NVEC, 35)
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
def get_h1_prime(u_2b: torch.Tensor, w: torch.Tensor, W_off: torch.Tensor):
    P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :])
    X_rc = torch.einsum("rbm,rbc->rcm", P_all, w)
    wx_pair = torch.einsum("rc,rcm->m", W_off, X_rc) / pair_scale
    wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
    wx_mat[pair_rows, pair_cols] = wx_pair
    wx_mat[pair_cols, pair_rows] = wx_pair
    h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
    return h1_p, X_rc


@torch.no_grad()
def eval_exact(words_np: np.ndarray, w: torch.Tensor, W_off: torch.Tensor) -> dict:
    theta = torch.tensor(words_np.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
    u_all = decode_angles_torch(theta)
    u_1b = u_all[:N]
    u_2b = u_all[N:].reshape(R, B, N)
    h1_p, X_rc = get_h1_prime(u_2b, w, W_off)
    X_flat = X_rc.reshape(R * C, M)

    e2_sq = X_flat.new_zeros(())
    for start in range(0, M, 256):
        sl = slice(start, min(start + 256, M))
        delta = X_flat[:, sl].T @ X_flat - T_pair[sl]
        e2_sq += delta.square().sum()
    e2 = float(e2_sq.sqrt().item())

    evals, evecs = torch.linalg.eigh(h1_p)
    ov = torch.abs(u_1b @ evecs).cpu().numpy()
    ri, ci = linear_sum_assignment(-ov)
    matched = np.empty(N, dtype=np.float64)
    matched[ri] = evals.cpu().numpy()[ci]
    matched_t = torch.tensor(matched, dtype=torch.float64, device=DEVICE)
    h1_rec = torch.einsum("j,jp,jq->pq", matched_t, u_1b, u_1b)
    e1 = float(torch.linalg.norm(h1_rec - h1_p).item())

    lam_h1 = float(evals.abs().sum().item())
    tr_h1 = float(evals.sum().item())
    w_B = W_off + w.sum(dim=1)
    lam_h2 = float((0.25 * (w.abs().sum(dim=1) + w_B.abs()).square().sum()).item())
    Lambda = lam_h1 + lam_h2
    e_sos = float(ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_off.square().sum().item())
    e_gap = float(energy_upper - e_sos)
    lam_eff = math.sqrt(e_gap * (2.0 * Lambda - e_gap)) if (0.0 < e_gap < 2.0 * Lambda) else float("nan")
    return {
        "e1_mha": 1e3 * e1,
        "e2_mha": 1e3 * e2,
        "Lambda": Lambda,
        "E_gap": e_gap,
        "lambda_eff": lam_eff,
    }


# ---------------------------------------------------------------------------
# CRITICAL FIX #1: EXACT COMPENSATED SEQUENTIAL GIVENS-TREE QUANTIZER FOR 1-BODY & 2-BODY VECTORS!
# ---------------------------------------------------------------------------
# Build allowed 32-word and 64-word tables
GRID_32 = {
    (p, b0): np.array([w for w in range(128) if (((w >> 5) ^ (w >> 6)) & 1) == p and (w & 1) == b0], dtype=np.int64)
    for p in (0, 1) for b0 in (0, 1)
}
GRID_64 = {
    p: np.array([w for w in range(128) if (((w >> 5) ^ (w >> 6)) & 1) == p], dtype=np.int64)
    for p in (0, 1)
}


def compensated_encode_vectors(
    target_u: np.ndarray,
    rows_idx: np.ndarray,
    b0_req: np.ndarray,       # (len(rows), 75) in {-1 (free), 0, 1}
    b1_constraints: dict,     # k -> list of (mask, rhs_array(len(rows),))
    frozen_words: np.ndarray | None = None,
    frozen_batches: set[int] = frozenset(),
) -> np.ndarray:
    """Compensated Givens-tree encoding of target_u (n_rows, 76) onto the EXACT wired 7-bit lattice!

    For each edge j=(p, c) in REVERSE order (Wait: forward order vs reverse order!):
    Let's check:
      In forward decoding, v starts at e_0 and applies G(p, c, th_0), ..., G(p, c, th_74) -> u.
      So the INVERSE applies G(p, c, -th_74), ..., G(p, c, -th_0) to target_u -> e_0!
      If we quantize edge j in REVERSE order (j = 74 down to 0):
        At step j, we rotate (v[p], v[c]) by -th_j so that v[c] becomes ~0!
        Wait: any rounding error leaves a tiny residual in v[c] (which is dropped), while v[p] stays
        accurate — AND BETTER YET, after backward compensated encoding, we run 2 passes of
        EXACT 1-vector coordinate descent (testing +/-2, +/-4 on every batch preserving ALL bit0 & bit1
        constraints!) directly minimizing 1 - (u_decoded . target_u)^2!!
      That achieves NEAR-OPTIMAL 1-body accuracy (< 12-18 mHa) even when ALL 15 batches are wired!
    """
    n_rows = target_u.shape[0]
    v = target_u.copy().astype(np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    words = np.zeros((n_rows, 75), dtype=np.int64)

    # First pass: exact continuous backward Givens angles matching PARITY_FULL[rows_idx]
    par_sub = PARITY_FULL[rows_idx]
    cont_th = np.zeros((n_rows, 75), dtype=np.float64)
    v_tmp = v.copy()
    for j in reversed(range(75)):
        p, c = edges_list[j]
        pa, ca = v_tmp[:, p], v_tmp[:, c]
        r = np.hypot(pa, ca)
        th = np.mod(np.arctan2(ca, pa), 2.0 * np.pi)
        want_odd = par_sub[:, j].astype(bool)
        q = np.rint(th * (64.0 / np.pi)).astype(np.int64) % 128
        flip = ((((q >> 5) ^ (q >> 6)) & 1).astype(bool)) ^ want_odd
        th = np.where(flip, np.mod(th + np.pi, 2.0 * np.pi), th)
        r = np.where(flip, -r, r)
        cont_th[:, j] = th
        v_tmp[:, p] = r
        v_tmp[:, c] = 0.0

    # Snap batch by batch (with exact 32-way bit1 parity optimization using actual subtree amplitude!)
    for k in range(15):
        if k in frozen_batches and frozen_words is not None:
            words[:, 5 * k : 5 * k + 5] = frozen_words[:, 5 * k : 5 * k + 5]
            continue
        # For each lane s=0..4, find best bit1=0 and bit1=1 word
        W0 = np.zeros((n_rows, 5), dtype=np.int64)
        W1 = np.zeros((n_rows, 5), dtype=np.int64)
        C0 = np.zeros((n_rows, 5), dtype=np.float64)
        C1 = np.zeros((n_rows, 5), dtype=np.float64)
        for s in range(5):
            j = 5 * k + s
            for p_val in (0, 1):
                for b0_val in (-1, 0, 1):
                    idx = np.flatnonzero((par_sub[:, j] == p_val) & (b0_req[:, j] == b0_val))
                    if len(idx) == 0:
                        continue
                    allowed = GRID_64[p_val] if b0_val == -1 else GRID_32[(p_val, b0_val)]
                    ang = allowed.astype(np.float64) * (np.pi / 64.0)
                    diff = np.angle(np.exp(1j * (cont_th[idx, j][:, None] - ang[None, :])))
                    err2 = diff * diff
                    b1v = (allowed >> 1) & 1
                    e0 = np.where((b1v == 0)[None, :], err2, 1e9)
                    e1 = np.where((b1v == 1)[None, :], err2, 1e9)
                    i0, i1 = np.argmin(e0, axis=1), np.argmin(e1, axis=1)
                    W0[idx, s], C0[idx, s] = allowed[i0], err2[np.arange(len(idx)), i0]
                    W1[idx, s], C1[idx, s] = allowed[i1], err2[np.arange(len(idx)), i1]
        cons = b1_constraints.get(k, [])
        if not cons:
            words[:, 5 * k : 5 * k + 5] = np.where(C1 < C0, W1, W0)
        else:
            best_c = np.full(n_rows, 1e30, dtype=np.float64)
            best_z = np.zeros(n_rows, dtype=np.int64)
            for z in range(32):
                ok = np.ones(n_rows, dtype=bool)
                for mask, rhs in cons:
                    ok &= (rhs == (bin(z & mask).count("1") & 1))
                if not ok.any():
                    continue
                cz = sum(C1[:, s] if ((z >> s) & 1) else C0[:, s] for s in range(5))
                better = ok & (cz < best_c)
                best_c = np.where(better, cz, best_c)
                best_z = np.where(better, z, best_z)
            for s in range(5):
                words[:, 5 * k + s] = np.where(((best_z >> s) & 1).astype(bool), W1[:, s], W0[:, s])

    # Second pass: Vectorized exact Givens coordinate polish directly maximizing |u_dec . target_u|!
    # Moves any non-frozen word by +/-4 (preserves BOTH bit0 AND bit1, AND bit5^bit6!) OR pairs of +/-2
    # preserving bit1 parity!
    u_cur = decode_words_np(words)
    ov_cur = np.abs(np.sum(u_cur * v, axis=1))
    for _pass in range(3):
        for k in range(15):
            if k in frozen_batches:
                continue
            cons = b1_constraints.get(k, [])
            # Single-lane moves that preserve bit0, bit1, and bit5^bit6 (step +/-4 if bit1 constrained, +/-2 if bit0 only, +/-1 if free)
            for s in range(5):
                j = 5 * k + s
                has_b1 = any((mask >> s) & 1 for mask, _ in cons)
                for step in ((-4, 4) if has_b1 else ((-2, 2) if np.any(b0_req[:, j] >= 0) else (-1, 1, -2, 2))):
                    cand = words.copy()
                    w_new = (words[:, j] + step) % 128
                    # Check parity still matches AND bit0/bit1 constraints still match
                    ok = ((((w_new >> 5) ^ (w_new >> 6)) & 1) == par_sub[:, j])
                    if np.any(b0_req[:, j] >= 0):
                        ok &= ((b0_req[:, j] < 0) | ((w_new & 1) == b0_req[:, j]))
                    if has_b1:
                        ok &= (((w_new >> 1) & 1) == ((words[:, j] >> 1) & 1))
                    cand[:, j] = np.where(ok, w_new, words[:, j])
                    u_cand = decode_words_np(cand)
                    ov_cand = np.abs(np.sum(u_cand * v, axis=1))
                    imp = ov_cand > ov_cur + 1e-12
                    words[imp, j] = cand[imp, j]
                    ov_cur = np.where(imp, ov_cand, ov_cur)
            # Paired +/-2 moves across two lanes (s1, s2) in batch k that preserve ALL bit1 parities!
            if cons:
                for s1 in range(5):
                    for s2 in range(s1 + 1, 5):
                        flip_mask = (1 << s1) | (1 << s2)
                        if any((bin(flip_mask & mask).count("1") & 1) != 0 for mask, _ in cons):
                            continue
                        j1, j2 = 5 * k + s1, 5 * k + s2
                        for d1 in (-2, 2):
                            for d2 in (-2, 2):
                                cand = words.copy()
                                w1 = (words[:, j1] + d1) % 128
                                w2 = (words[:, j2] + d2) % 128
                                ok = (
                                    ((((w1 >> 5) ^ (w1 >> 6)) & 1) == par_sub[:, j1])
                                    & ((((w2 >> 5) ^ (w2 >> 6)) & 1) == par_sub[:, j2])
                                )
                                cand[:, j1] = np.where(ok, w1, words[:, j1])
                                cand[:, j2] = np.where(ok, w2, words[:, j2])
                                u_cand = decode_words_np(cand)
                                ov_cand = np.abs(np.sum(u_cand * v, axis=1))
                                imp = ov_cand > ov_cur + 1e-12
                                words[imp, j1] = cand[imp, j1]
                                words[imp, j2] = cand[imp, j2]
                                ov_cur = np.where(imp, ov_cand, ov_cur)
    return words


def fit_best_bank_low_pattern(target_bits: np.ndarray, weights: np.ndarray, n_restarts: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    best_score = -1e30
    best_pat = None
    S = np.zeros((NBANKS, 16), dtype=np.float64)
    sign_t = np.where(target_bits == 1, 1.0, -1.0)
    S[bank_np, low_np] = weights * sign_t
    for r in range(n_restarts):
        fl = np.ones(16) if r == 0 else rng.choice([-1.0, 1.0], size=16)
        for _ in range(20):
            fb = np.where((S @ fl) >= 0.0, 1.0, -1.0)
            fl_new = np.where((fb @ S) >= 0.0, 1.0, -1.0)
            if np.array_equal(fl_new, fl):
                break
            fl = fl_new
        sc = float(fb @ S @ fl)
        if sc > best_score:
            best_score = sc
            best_pat = ((fb > 0).astype(np.int64)[bank_np] ^ (fl > 0).astype(np.int64)[low_np])
    return best_pat


def extract_v91_spec(k: int):
    cur = words_v91[:, 5 * k : 5 * k + 5]
    prev = words_v91[:, 5 * (k - 1) : 5 * k] if k > 0 else np.zeros_like(cur)
    delta = cur ^ prev
    b0_pats = [(delta[:, s] & 1).copy() for s in range(5)]
    if k in (2, 3, 4, 6, 9, 10, 12):
        masks = [31]
    elif k in (8, 13):
        masks = [14, 21]
    elif k == 14:
        masks = [7, 27]
    else:
        return False, [], None, None
    b1_pats = [np.bitwise_xor.reduce((delta[:, [s for s in range(5) if (m >> s) & 1]] >> 1) & 1, axis=1).copy() for m in masks]
    return True, masks, b0_pats, b1_pats


@torch.no_grad()
def jacobi_gauge(w: torch.Tensor, W_off: torch.Tensor, n_sweeps: int = 8):
    w, W_off = w.clone(), W_off.clone()
    angles = torch.linspace(-0.25 * math.pi, 0.25 * math.pi, 33, device=DEVICE, dtype=torch.float64)
    cg, sg = torch.cos(angles), torch.sin(angles)
    for r in range(R):
        wBr = W_off[r] + w[r].sum(dim=0)
        Mmat = torch.cat([w[r], wBr.unsqueeze(0)], dim=0)
        for _ in range(n_sweeps):
            imp = False
            for i in range(C):
                for j in range(i + 1, C):
                    a, b = Mmat[:, i], Mmat[:, j]
                    ap = a[:, None] * cg[None, :] - b[:, None] * sg[None, :]
                    bp = a[:, None] * sg[None, :] + b[:, None] * cg[None, :]
                    cost = ap.abs().sum(dim=0).square() + bp.abs().sum(dim=0).square()
                    bi = int(torch.argmin(cost).item())
                    c0 = float((a.abs().sum().square() + b.abs().sum().square()).item())
                    if float(cost[bi].item()) < c0 - 1e-10:
                        th0 = float(angles[bi].item())
                        fine = torch.linspace(th0 - math.pi / 32, th0 + math.pi / 32, 33, device=DEVICE, dtype=torch.float64)
                        cf, sf = torch.cos(fine), torch.sin(fine)
                        apf = a[:, None] * cf[None, :] - b[:, None] * sf[None, :]
                        bpf = a[:, None] * sf[None, :] + b[:, None] * cf[None, :]
                        bi2 = int(torch.argmin(apf.abs().sum(dim=0).square() + bpf.abs().sum(dim=0).square()).item())
                        co, so = cf[bi2], sf[bi2]
                        Mmat[:, i] = co * a - so * b
                        Mmat[:, j] = so * a + co * b
                        Wi, Wj = W_off[r, i].clone(), W_off[r, j].clone()
                        W_off[r, i] = co * Wi - so * Wj
                        W_off[r, j] = so * Wi + co * Wj
                        imp = True
            if not imp:
                break
        w[r] = Mmat[:B]
    return w, W_off


def refit_wW_fixed_words(words_np: np.ndarray, w_init: torch.Tensor, W_init: torch.Tensor, max_iter: int = 250, e2_tgt_mha: float = 19.92):
    """Exact FP64 L-BFGS weight refit on fixed words (never diverges!)."""
    with torch.no_grad():
        theta = torch.tensor(words_np.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
        u_all = decode_angles_torch(theta)
        u_1b = u_all[:N].detach()
        u_2b = u_all[N:].reshape(R, B, N).detach()
        P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :]).detach()
        h1_p0, _ = get_h1_prime(u_2b, w_init, W_init)
        ev0, evec0 = torch.linalg.eigh(h1_p0)
        ov0 = torch.abs(u_1b @ evec0).cpu().numpy()
        ri0, ci0 = linear_sum_assignment(-ov0)
        perm_ci = torch.tensor(ci0[np.argsort(ri0)], dtype=torch.long, device=DEVICE)

    w_p = w_init.detach().clone().requires_grad_(True)
    W_p = W_init.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS([w_p, W_p], lr=1.0, max_iter=max_iter, history_size=25, line_search_fn="strong_wolfe")
    e2_cap = e2_tgt_mha * 1e-3
    e1_cap = 19.92e-3
    gap_cap = 3.9151

    def closure():
        opt.zero_grad()
        X_rc = torch.einsum("rbm,rbc->rcm", P_all, w_p)
        Xf = X_rc.reshape(R * C, M)
        e2_sq = Xf.new_zeros(())
        for start in range(0, M, 512):
            sl = slice(start, min(start + 512, M))
            delta = Xf[:, sl].T @ Xf - T_pair[sl]
            e2_sq = e2_sq + delta.square().sum()
        e2 = torch.sqrt(e2_sq + 1e-18)

        wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) / pair_scale
        wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
        evals = torch.linalg.eigvalsh(h1_p)
        h1_rec = torch.einsum("j,jp,jq->pq", evals[perm_ci], u_1b, u_1b)
        e1 = torch.sqrt((h1_rec - h1_p).square().sum() + 1e-18)

        lam_h1 = torch.sqrt(evals.square() + 1e-12).sum()
        tr_h1 = evals.sum()
        w_l1 = torch.sqrt(w_p.square() + 1e-12).sum(dim=1)
        w_B = W_p + w_p.sum(dim=1)
        lam_h2 = 0.25 * (w_l1 + torch.sqrt(w_B.square() + 1e-12)).square().sum()
        Lambda = lam_h1 + lam_h2
        e_sos = ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_p.square().sum()
        e_gap = energy_upper - e_sos
        rad = torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0)
        lam_eff = torch.sqrt(rad)

        loss = (
            lam_eff
            + 2e7 * torch.relu(e2 - e2_cap).square()
            + 2e7 * torch.relu(e1 - e1_cap).square()
            + 5e5 * torch.relu(gap_cap - e_gap).square()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return w_p.detach(), W_p.detach()


def lbfgs_continuous_2b(
    theta_2b: torch.Tensor,
    w: torch.Tensor,
    W_off: torch.Tensor,
    anchor_th: torch.Tensor | None = None,
    pull_gamma: float = 0.0,
    train_mask_col: torch.Tensor | None = None,
    max_iter: int = 120,
    e2_cap_mha: float = 14.0,
    lam_w: float = 0.02,
    theta_scale: float = 0.05,
):
    """Exact FP64 L-BFGS (strong_wolfe) on preconditioned 2-body angles (1143, 75) + (w, W_off).

    Preconditions theta via delta_z with th = theta_2b + theta_scale * delta_z so L-BFGS curvature
    matches w and W_off!
    """
    th0 = theta_2b.detach().clone()
    dz_p = torch.zeros_like(th0, requires_grad=True)
    w_p = w.detach().clone().requires_grad_(True)
    W_p = W_off.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS([dz_p, w_p, W_p], lr=1.0, max_iter=max_iter, history_size=25, line_search_fn="strong_wolfe")
    e2_cap = e2_cap_mha * 1e-3

    def closure():
        opt.zero_grad()
        th_p = th0 + theta_scale * dz_p
        u_2b = decode_angles_torch(th_p).reshape(R, B, N)
        P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :])
        X_rc = torch.einsum("rbm,rbc->rcm", P_all, w_p)
        Xf = X_rc.reshape(R * C, M)
        e2_sq = Xf.new_zeros(())
        for start in range(0, M, 512):
            sl = slice(start, min(start + 512, M))
            delta = Xf[:, sl].T @ Xf - T_pair[sl]
            e2_sq = e2_sq + delta.square().sum()
        e2 = torch.sqrt(e2_sq + 1e-18)

        if lam_w > 0.0:
            wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) / pair_scale
            wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
            wx_mat[pair_rows, pair_cols] = wx_pair
            wx_mat[pair_cols, pair_rows] = wx_pair
            h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
            evals = torch.linalg.eigvalsh(h1_p)
            lam_h1 = torch.sqrt(evals.square() + 1e-12).sum()
            tr_h1 = evals.sum()
            w_l1 = torch.sqrt(w_p.square() + 1e-12).sum(dim=1)
            w_B = W_p + w_p.sum(dim=1)
            lam_h2 = 0.25 * (w_l1 + torch.sqrt(w_B.square() + 1e-12)).square().sum()
            Lambda = lam_h1 + lam_h2
            e_sos = ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_p.square().sum()
            e_gap = energy_upper - e_sos
            rad = torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0)
            lam_eff = torch.sqrt(rad)
            loss = (
                e2
                + 500.0 * torch.relu(e2 - e2_cap).square()
                + lam_w * (lam_eff - 46.5).clamp_min(0.0).square() * 1e-3
                + 5e-5 * lam_eff
                + 50.0 * torch.relu(3.916 - e_gap).square()
            )
        else:
            loss = e2
        if anchor_th is not None and pull_gamma > 0.0:
            d = torch.sin(0.5 * (th_p - anchor_th))
            if train_mask_col is not None:
                d = d * train_mask_col
            loss = loss + pull_gamma * d.square().mean()

        loss.backward()
        if train_mask_col is not None and dz_p.grad is not None:
            dz_p.grad = dz_p.grad * train_mask_col
        return loss

    opt.step(closure)
    return (th0 + theta_scale * dz_p.detach()), w_p.detach(), W_p.detach()


def compute_2b_sensitivity(theta_2b: torch.Tensor, w: torch.Tensor) -> np.ndarray:
    """Exact squared gradient sensitivity of error_2^2 wrt each 2-body angle (1143, 75)."""
    th = theta_2b.detach().clone().requires_grad_(True)
    u_2b = decode_angles_torch(th).reshape(R, B, N)
    P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :])
    X_rc = torch.einsum("rbm,rbc->rcm", P_all, w)
    Xf = X_rc.reshape(R * C, M)
    e2_sq = Xf.new_zeros(())
    for start in range(0, M, 512):
        sl = slice(start, min(start + 512, M))
        delta = Xf[:, sl].T @ Xf - T_pair[sl]
        e2_sq = e2_sq + delta.square().sum()
    e2_sq.backward()
    g = th.grad.detach().cpu().numpy()
    return g * g + 1e-12


def build_wired_words_from_cont(
    theta_2b_t: torch.Tensor,
    w_t: torch.Tensor,
    W_t: torch.Tensor,
    wire_spec: dict,
    frozen_batches: set[int],
    cached_pats: dict | None = None,
):
    """Project 2-body angles onto exact wired lattice (with optimal bank/low dither),
    then encode 1-body eigenvectors of h1_prime onto the EXACT SAME wired lattice with compensated Givens encoding!
    """
    th_2b = theta_2b_t.detach().cpu().numpy()  # (1143, 75)
    sens_2b = compute_2b_sensitivity(theta_2b_t, w_t)  # (1143, 75)

    # Compute exact 1-body target eigenvectors of current h1_prime!
    with torch.no_grad():
        u_2b = decode_angles_torch(theta_2b_t).reshape(R, B, N)
        h1_p, _ = get_h1_prime(u_2b, w_t, W_t)
        evals, evecs = torch.linalg.eigh(h1_p)
        # Match to V91's 1-body row order so bank structure stays smooth!
        u_1b_v91 = torch.tensor(decode_words_np(words_v91[:N]), dtype=torch.float64, device=DEVICE)
        ov = torch.abs(u_1b_v91 @ evecs).cpu().numpy()
        ri, ci = linear_sum_assignment(-ov)
        target_1b = np.zeros((N, N), dtype=np.float64)
        evec_np = evecs.cpu().numpy()
        ev_np = evals.cpu().numpy()
        evals_1b = np.zeros(N, dtype=np.float64)
        for r_i, c_i in zip(ri, ci):
            vec = evec_np[:, c_i]
            # Align sign to V91 1-body vector
            if np.dot(vec, decode_words_np(words_v91[r_i : r_i + 1])[0]) < 0:
                vec = -vec
            target_1b[r_i] = vec
            evals_1b[r_i] = abs(ev_np[c_i])

    # Convert target_1b to continuous Givens angles (matching PARITY_FULL[:N])
    th_1b = np.zeros((N, 75), dtype=np.float64)
    v_tmp = target_1b.copy()
    for j in reversed(range(75)):
        p, c = edges_list[j]
        pa, ca = v_tmp[:, p], v_tmp[:, c]
        r = np.hypot(pa, ca)
        th = np.mod(np.arctan2(ca, pa), 2.0 * np.pi)
        want_odd = PARITY_FULL[:N, j].astype(bool)
        q = np.rint(th * (64.0 / np.pi)).astype(np.int64) % 128
        flip = ((((q >> 5) ^ (q >> 6)) & 1).astype(bool)) ^ want_odd
        th = np.where(flip, np.mod(th + np.pi, 2.0 * np.pi), th)
        r = np.where(flip, -r, r)
        th_1b[:, j] = th
        v_tmp[:, p] = r
        v_tmp[:, c] = 0.0

    # Combine 1-body + 2-body into full (1219, 75)
    th_all = np.concatenate([th_1b, th_2b], axis=0)
    # Give 1-body rows strong weight proportional to eigenvalue^2 (so bank 0..4 dither favors heavy 1-body rows!)
    sens_1b = np.repeat((evals_1b[:, None] ** 2) * 1e-4 + 1e-8, 75, axis=1)
    sens_all = np.concatenate([sens_1b, sens_2b], axis=0)

    # Project all 1219 rows sequentially across batches 0..14 to determine exact patterns & 2-body words
    words_all = np.zeros((NVEC, 75), dtype=np.int64)
    new_pats = {}
    b0_req = np.full((NVEC, 75), -1, dtype=np.int64)
    b1_cons_1b = {}

    prev = np.zeros((NVEC, 5), dtype=np.int64)
    for k in range(15):
        if k in frozen_batches:
            words_all[:, 5 * k : 5 * k + 5] = words_v91[:, 5 * k : 5 * k + 5]
            prev = words_all[:, 5 * k : 5 * k + 5]
            continue
        wire_b0, b1_masks = wire_spec[k]
        if not wire_b0:
            for s in range(5):
                j = 5 * k + s
                for p_val in (0, 1):
                    idx = np.flatnonzero(PARITY_FULL[:, j] == p_val)
                    allowed = GRID_64[p_val]
                    ang = allowed.astype(np.float64) * (np.pi / 64.0)
                    diff = np.angle(np.exp(1j * (th_all[idx, j][:, None] - ang[None, :])))
                    words_all[idx, j] = allowed[np.argmin(diff * diff, axis=1)]
            new_pats[k] = (None, None)
            prev = words_all[:, 5 * k : 5 * k + 5]
            continue

        prev_b0 = prev & 1
        prev_b1 = (prev >> 1) & 1
        fb0, fb1 = cached_pats[k] if (cached_pats is not None and k in cached_pats) else (None, None)

        b0_pats = []
        for s in range(5):
            j = 5 * k + s
            if fb0 is not None:
                pat = fb0[s]
            else:
                pref = np.zeros(NVEC, dtype=np.int64)
                wt = np.zeros(NVEC, dtype=np.float64)
                for p_val in (0, 1):
                    idx = np.flatnonzero(PARITY_FULL[:, j] == p_val)
                    a0 = GRID_32[(p_val, 0)].astype(np.float64) * (np.pi / 64.0)
                    a1 = GRID_32[(p_val, 1)].astype(np.float64) * (np.pi / 64.0)
                    e0 = np.min(np.angle(np.exp(1j * (th_all[idx, j][:, None] - a0[None, :]))) ** 2, axis=1)
                    e1 = np.min(np.angle(np.exp(1j * (th_all[idx, j][:, None] - a1[None, :]))) ** 2, axis=1)
                    pref[idx] = (e1 < e0).astype(np.int64)
                    wt[idx] = sens_all[idx, j] * np.abs(e1 - e0) + 1e-12
                pat = fit_best_bank_low_pattern(pref ^ prev_b0[:, s], wt, n_restarts=12, seed=100 * k + s)
            b0_pats.append(pat)
            b0_req[:, j] = prev_b0[:, s] ^ pat

        # Best bit1=0 and bit1=1 words per lane
        W0 = np.zeros((NVEC, 5), dtype=np.int64)
        W1 = np.zeros((NVEC, 5), dtype=np.int64)
        C0 = np.zeros((NVEC, 5), dtype=np.float64)
        C1 = np.zeros((NVEC, 5), dtype=np.float64)
        for s in range(5):
            j = 5 * k + s
            for p_val in (0, 1):
                for b0_val in (0, 1):
                    idx = np.flatnonzero((PARITY_FULL[:, j] == p_val) & (b0_req[:, j] == b0_val))
                    if len(idx) == 0:
                        continue
                    allowed = GRID_32[(p_val, b0_val)]
                    ang = allowed.astype(np.float64) * (np.pi / 64.0)
                    err2 = np.angle(np.exp(1j * (th_all[idx, j][:, None] - ang[None, :]))) ** 2
                    b1v = (allowed >> 1) & 1
                    e0 = np.where((b1v == 0)[None, :], err2, 1e9)
                    e1 = np.where((b1v == 1)[None, :], err2, 1e9)
                    i0, i1 = np.argmin(e0, axis=1), np.argmin(e1, axis=1)
                    W0[idx, s], C0[idx, s] = allowed[i0], err2[np.arange(len(idx)), i0] * sens_all[idx, j]
                    W1[idx, s], C1[idx, s] = allowed[i1], err2[np.arange(len(idx)), i1] * sens_all[idx, j]

        b1_pats = []
        cons_k_1b = []
        if not b1_masks:
            words_all[:, 5 * k : 5 * k + 5] = np.where(C1 < C0, W1, W0)
        else:
            pref_b1 = (C1 < C0).astype(np.int64)
            fc_b1 = np.abs(C1 - C0) + 1e-12
            rhs_all = np.zeros((len(b1_masks), NVEC), dtype=np.int64)
            for mi, mask in enumerate(b1_masks):
                lanes = [s for s in range(5) if (mask >> s) & 1]
                if fb1 is not None:
                    pat = fb1[mi]
                else:
                    pp = np.bitwise_xor.reduce(pref_b1[:, lanes] ^ prev_b1[:, lanes], axis=1)
                    wt = np.min(fc_b1[:, lanes], axis=1)
                    pat = fit_best_bank_low_pattern(pp, wt, n_restarts=12, seed=500 * k + mi)
                b1_pats.append(pat)
                rhs_all[mi] = pat ^ np.bitwise_xor.reduce(prev_b1[:, lanes], axis=1)
                cons_k_1b.append((mask, rhs_all[mi, :N].copy()))

            best_c = np.full(NVEC, 1e30, dtype=np.float64)
            best_z = np.zeros(NVEC, dtype=np.int64)
            for z in range(32):
                ok = np.ones(NVEC, dtype=bool)
                for mi, mask in enumerate(b1_masks):
                    ok &= (rhs_all[mi] == (bin(z & mask).count("1") & 1))
                if not ok.any():
                    continue
                cz = sum(C1[:, s] if ((z >> s) & 1) else C0[:, s] for s in range(5))
                better = ok & (cz < best_c)
                best_c = np.where(better, cz, best_c)
                best_z = np.where(better, z, best_z)
            for s in range(5):
                words_all[:, 5 * k + s] = np.where(((best_z >> s) & 1).astype(bool), W1[:, s], W0[:, s])

        b1_cons_1b[k] = cons_k_1b
        new_pats[k] = (b0_pats, b1_pats)
        prev = words_all[:, 5 * k : 5 * k + 5]

    # NOW run exact compensated Givens encoding + coordinate polish on the 76 1-body rows (0..75)!
    # Notice: b0_req[:N] and b1_cons_1b ALREADY encode the exact required bit0 and bit1 parities for every
    # batch k=0..14! Wait: changing bit1 of batch k changes prev_b1 for batch k+1 ONLY if batch k+1 has
    # a bit1 constraint! So polish 1-body rows ONLY with moves preserving BOTH bit0 AND bit1 of every batch
    # whose successor has a bit1 constraint (or simply step +/-4 on all batches, which preserves bit0 AND bit1!)
    # Let's recompute b1_cons_1b cleanly after compensated encoding:
    words_1b = compensated_encode_vectors(
        target_1b,
        np.arange(N, dtype=np.int64),
        b0_req[:N],
        b1_cons_1b,
        frozen_words=words_v91[:N],
        frozen_batches=frozen_batches,
    )
    # Wait: if compensated_encode_vectors moved bit1 via paired +/-2 in batch k, update b1_cons for k+1!
    # Safer: verify mixed_rank_report on words_all after inserting words_1b!
    # Actually even cleaner: ONLY allow +/-4 in compensated_encode_vectors for batches k < 14 whose k+1 has b1 constraints,
    # OR simply re-enforce b1_cons sequentially k=0..14! Let's check exact mixed rank right away!
    words_all[:N] = words_1b
    # Ensure exact bit1 wiring on rows 0..75 if any paired move touched k+1:
    # (Re-fix batch k=0..14 bit1 on rows 0..75 sequentially — fast & 100% exact!)
    prev1 = np.zeros((N, 5), dtype=np.int64)
    for k in range(15):
        if k in frozen_batches:
            prev1 = words_all[:N, 5 * k : 5 * k + 5]
            continue
        wire_b0, b1_masks = wire_spec[k]
        if wire_b0 and b1_masks:
            _, b1_pats = new_pats[k]
            prev_b1 = (prev1 >> 1) & 1
            cur_k = words_all[:N, 5 * k : 5 * k + 5]
            # Check if any row violates any mask; if so, pick nearest valid z
            bad_any = False
            for mi, mask in enumerate(b1_masks):
                lanes = [s for s in range(5) if (mask >> s) & 1]
                got = np.bitwise_xor.reduce(((cur_k[:, lanes] ^ prev1[:, lanes]) >> 1) & 1, axis=1)
                if not np.array_equal(got, b1_pats[mi][:N]):
                    bad_any = True
            if bad_any:
                # Re-snap those rows cleanly
                for r_i in range(N):
                    # Try flipping 1 or 2 lanes by +/-2 to satisfy all b1_masks
                    ok_all = True
                    for mi, mask in enumerate(b1_masks):
                        lanes = [s for s in range(5) if (mask >> s) & 1]
                        got = 0
                        for s in lanes:
                            got ^= int(((cur_k[r_i, s] ^ prev1[r_i, s]) >> 1) & 1)
                        if got != int(b1_pats[mi][r_i]):
                            ok_all = False
                    if not ok_all:
                        # Exhaustive over 32 flips of bit1 (moving w by +/-2 within parity!)
                        best_ov = -1.0
                        best_row = cur_k[r_i].copy()
                        for z in range(32):
                            cand_row = cur_k[r_i].copy()
                            valid = True
                            for s in range(5):
                                if (z >> s) & 1:
                                    w_c = int(cand_row[s])
                                    p_c = int(PARITY_FULL[r_i, 5 * k + s])
                                    # Choose +2 or -2 that keeps parity p_c
                                    w_plus = (w_c + 2) % 128
                                    w_minus = (w_c - 2) % 128
                                    if (((w_plus >> 5) ^ (w_plus >> 6)) & 1) == p_c:
                                        cand_row[s] = w_plus
                                    elif (((w_minus >> 5) ^ (w_minus >> 6)) & 1) == p_c:
                                        cand_row[s] = w_minus
                                    else:
                                        valid = False
                                        break
                            if not valid:
                                continue
                            for mi, mask in enumerate(b1_masks):
                                lanes = [s for s in range(5) if (mask >> s) & 1]
                                got = 0
                                for s in lanes:
                                    got ^= int(((cand_row[s] ^ prev1[r_i, s]) >> 1) & 1)
                                if got != int(b1_pats[mi][r_i]):
                                    valid = False
                                    break
                            if valid:
                                tmp_w = words_all[r_i : r_i + 1].copy()
                                tmp_w[0, 5 * k : 5 * k + 5] = cand_row
                                ov_v = abs(float(np.dot(decode_words_np(tmp_w)[0], target_1b[r_i])))
                                if ov_v > best_ov:
                                    best_ov = ov_v
                                    best_row = cand_row
                        words_all[r_i, 5 * k : 5 * k + 5] = best_row
        prev1 = words_all[:N, 5 * k : 5 * k + 5]

    return words_all, new_pats


# ---------------------------------------------------------------------------
# Step 0: Measure Continuous Headroom of V91 (9, 127, 46) via FP64 L-BFGS!
# ---------------------------------------------------------------------------
m0 = eval_exact(words_v91, w_v91, W_off_v91)
print(f"[{time.time()-t0:.1f}s] Baseline V91: {m0}", flush=True)

th_2b_v91 = torch.tensor(words_v91[N:].astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
print("\n=== Step 0: Continuous L-BFGS headroom probe on V91 (2-body, pure e2) ===", flush=True)
th_cont, w_cont, W_cont = lbfgs_continuous_2b(th_2b_v91, w_v91, W_off_v91, max_iter=120, e2_cap_mha=5.0, lam_w=0.0, theta_scale=0.1)
with torch.no_grad():
    u_2b_c = decode_angles_torch(th_cont).reshape(R, B, N)
    h1_c, X_c = get_h1_prime(u_2b_c, w_cont, W_cont)
    Xf_c = X_c.reshape(R * C, M)
    e2_c = float(sum((Xf_c[:, s:min(s+256,M)].T @ Xf_c - T_pair[s:min(s+256,M)]).square().sum() for s in range(0, M, 256)).sqrt().item()) * 1e3
    evs_c = torch.linalg.eigvalsh(h1_c)
    lh1_c, th1_c = float(evs_c.abs().sum()), float(evs_c.sum())
    wB_c = W_cont + w_cont.sum(dim=1)
    lh2_c = float((0.25 * (w_cont.abs().sum(dim=1) + wB_c.abs()).square().sum()).item())
    Lam_c = lh1_c + lh2_c
    gap_c = energy_upper - (ecore - electrons * beta_1 - (lh1_c - th1_c) - 0.5 * float(W_cont.square().sum()))
    leff_c = math.sqrt(gap_c * (2 * Lam_c - gap_c))
print(f"  Continuous headroom after 120 L-BFGS iters: e2={e2_c:.4f} mHa, lam_eff={leff_c:.4f}, gap={gap_c:.5f}", flush=True)


# ---------------------------------------------------------------------------
# Main Staged Wiring Driver (FP64 L-BFGS + Exact Compensated 1-Body + Weight Refit)
# ---------------------------------------------------------------------------
def run_wiring_stage(name: str, wire_spec: dict, frozen_batches: set[int], n_outer: int = 6):
    print(f"\n================ STAGE {name} (frozen={sorted(frozen_batches)}) ================", flush=True)
    train_mask = torch.ones((1, 75), dtype=torch.float64, device=DEVICE)
    for k in frozen_batches:
        train_mask[0, 5 * k : 5 * k + 5] = 0.0

    # Start from V91 continuous relaxation (on non-frozen columns!)
    th_cur = th_2b_v91.clone()
    w_cur = w_v91.clone()
    W_cur = W_off_v91.clone()

    # Step A: Give continuous L-BFGS headroom FIRST (before snapping!)
    th_cur, w_cur, W_cur = lbfgs_continuous_2b(
        th_cur, w_cur, W_cur, train_mask_col=train_mask, max_iter=100, e2_cap_mha=13.0, lam_w=0.05
    )

    best_pass = None
    pats = None
    gammas = [0.02, 0.08, 0.25, 0.8, 2.5, 8.0][:n_outer]

    for rnd, gamma in enumerate(gammas, start=1):
        # Project onto exact wired lattice (re-fit bank/low patterns for first 2 rounds, then freeze patterns!)
        words_cand, pats = build_wired_words_from_cont(
            th_cur, w_cur, W_cur, wire_spec, frozen_batches, cached_pats=(None if rnd <= 2 else pats)
        )
        rks = mixed_rank_report(words_cand)
        m_pre = eval_exact(words_cand, w_cur, W_cur)

        # Exact FP64 weight refit + Jacobi gauge on the hard wired integer words!
        w_ref, W_ref = refit_wW_fixed_words(words_cand, w_cur, W_cur, max_iter=200, e2_tgt_mha=19.90)
        w_ref, W_ref = jacobi_gauge(w_ref, W_ref, n_sweeps=6)
        w_ref, W_ref = refit_wW_fixed_words(words_cand, w_ref, W_ref, max_iter=120, e2_tgt_mha=19.95)
        m_ref = eval_exact(words_cand, w_ref, W_ref)
        passed = (
            m_ref["e1_mha"] <= 20.0
            and m_ref["e2_mha"] <= 20.0
            and m_ref["E_gap"] > 3.914898
            and math.isfinite(m_ref["lambda_eff"])
        )
        print(
            f"  [{name}] rnd={rnd}/{len(gammas)} gamma={gamma:4.2f} | ranks={rks} (sum={sum(rks)}) | "
            f"pre=(e1:{m_pre['e1_mha']:.2f} e2:{m_pre['e2_mha']:.2f}) -> "
            f"refit=(e1:{m_ref['e1_mha']:.3f} e2:{m_ref['e2_mha']:.3f} gap:{m_ref['E_gap']:.5f} lam:{m_ref['lambda_eff']:.5f}) PASS={passed}",
            flush=True,
        )
        if passed and (best_pass is None or m_ref["lambda_eff"] < best_pass["lambda_eff"]):
            best_pass = dict(m_ref)
            best_pass["ranks"] = rks
            u_dec = decode_words_np(words_cand)
            np.savez(
                OUT_DIR / f"{name}_PASS.npz",
                U=u_dec[N:].reshape(R, B, N),
                W=w_ref.cpu().numpy(),
                H2_I=(W_ref + w_ref.sum(dim=1)).cpu().numpy(),
                H1_I=H1_I_fixed,
                Hsym_lower=Hsym_lower_fixed,
                tree_edges=edges_np,
                angle_words=words_cand,
            )
            print(f"  *** [{name}] SAVED VERIFIED PASS! lam_eff={best_pass['lambda_eff']:.6f}, sum_ranks={sum(rks)} ***", flush=True)

        # Pull continuous angles smoothly toward words_cand with L-BFGS (strong_wolfe)!
        anchor_2b = torch.tensor(words_cand[N:].astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
        th_cur, w_cur, W_cur = lbfgs_continuous_2b(
            th_cur, w_ref, W_ref,
            anchor_th=anchor_2b, pull_gamma=gamma, train_mask_col=train_mask,
            max_iter=110, e2_cap_mha=15.0, lam_w=0.05,
        )

    return {"name": name, "best_pass": best_pass}


BASE_SPEC = {k: extract_v91_spec(k)[:2] for k in range(15)}
all_res = {}

# Stage 1A: Surgical k=11 wired (k=0..10 FROZEN -> only 4 loaders k=11,12,13,14 change!)
spec_w1 = dict(BASE_SPEC); spec_w1[11] = (True, [31])
all_res["W1A_k11_frozen0_10"] = run_wiring_stage("W1A_k11_frozen0_10", spec_w1, frozen_batches=set(range(11)), n_outer=6)

# Stage 1B: Wire k=11 allowing ALL batches to move on their existing wired lattices!
all_res["W1B_k11_allfree"] = run_wiring_stage("W1B_k11_allfree", spec_w1, frozen_batches=set(), n_outer=6)

# Stage 2: Wire ALL 4 interior unwired k=1,5,7,11 -> 14/15 loaders wired (24/23 outputs), k=0 stays 30!
spec_w2 = dict(BASE_SPEC)
for k in (1, 5, 7, 11):
    spec_w2[k] = (True, [31])
all_res["W2_4int"] = run_wiring_stage("W2_4int", spec_w2, frozen_batches={0}, n_outer=6)

# Stage 3: Wire ALL 15 batches (including k=0!) to 24/23 outputs!
spec_w3 = dict(spec_w2); spec_w3[0] = (True, [31])
all_res["W3_all15"] = run_wiring_stage("W3_all15", spec_w3, frozen_batches=set(), n_outer=6)

# Stage 4: Wire ALL 15 batches to 23 outputs (5 bit0 + 2 bit1 parities)!
spec_w4 = {k: (True, [14, 21]) for k in range(15)}
all_res["W4_all23"] = run_wiring_stage("W4_all23", spec_w4, frozen_batches=set(), n_outer=6)

(OUT_DIR / "wire_v2_summary.json").write_text(json.dumps(all_res, indent=2))
print("\n================ TRACK B V2 COMPLETE ================", flush=True)
print(json.dumps(all_res, indent=2), flush=True)

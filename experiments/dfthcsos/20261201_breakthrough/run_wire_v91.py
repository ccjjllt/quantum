#!/usr/bin/env python3
"""Colab T4 Track B: Differential Bit-Wiring of V91's 5 Unwired Loaders (k=0,1,5,7,11) + Extra bit1 Wiring.

Runs on Tesla T4 (PyTorch FP64) using exact femoco_exact.npz and v91_diag.npz.
Goal:
  Start from verified V91 (9, 127, 46, brot=7, e1=e2=20.0 mHa, lambda_eff=46.9106, T_angles/pass=3304).
  In V91, 10 loaders (2,3,4,6,8,9,10,12,13,14) are wired (23-24 outputs, 205-213 T), while 5 loaders
  (0,1,5,7,11) are unwired (30 outputs, 240-245 T).
  We jointly optimize Givens angles (U), weights (w), and offsets (W_off) + exact bank/low dither tables
  so that unwired batches become 23-24 output wired (or even 21-22 output wired!) while keeping:
    error_1 <= 19.99 mHa, error_2 <= 19.99 mHa, E_gap > 3.9149 Ha, lambda_eff <= 46.91!

Targets (staged, checkpointing every PASS):
  - W1_k11:    Wire ONLY k=11 (keeping k=0..10 FROZEN, propagating k=11..14) -> 11/15 wired (-32 T/pass, 4 loaders)
  - W2_4int:   Wire ALL 4 interior unwired k=1,5,7,11 (keeping k=0 at 30) -> 14/15 wired (-128 T/pass)
  - W3_all15:  Wire ALL 15 batches to 24 outputs (and k=8,13,14 at 23; k=0..14 all wired) -> -165 T/pass
  - W4_all23:  Wire ALL 15 batches to 23 outputs (5 bit0 + 2 bit1 parities) -> -215 T/pass
  - W5_aggr21: Wire low-sensitivity batches to 21-22 outputs (3-4 bit1 parities) -> -300+ T/pass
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
OUT_DIR = Path("/content/wire_ckpts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"[start] device={DEVICE}, torch={torch.__version__}", flush=True)
t0 = time.time()

# ---------------------------------------------------------------------------
# Load exact FeMoCo & V91 data
# ---------------------------------------------------------------------------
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
words_v91 = v91["angle_words"].astype(np.int64)  # (1219, 75)
w_v91 = torch.tensor(v91["W"], dtype=torch.float64, device=DEVICE)
W_off_v91 = torch.tensor(v91["H2_I"], dtype=torch.float64, device=DEVICE) - w_v91.sum(dim=1)

# Precompute low-address parity pattern bit5^bit6 = m_s(a & 15)
addr_np = np.arange(NVEC, dtype=np.int64)
bank_np = addr_np >> 4  # 0..76 (77 banks)
low_np = addr_np & 15   # 0..15
NBANKS = int(bank_np.max()) + 1  # 77

# Exact V91 low-quad pattern per slot s=0..4
LOW_PARITY_PAT = ((words_v91[:, :5] >> 5) ^ (words_v91[:, :5] >> 6)) & 1  # (1219, 5)
# Verify it repeats across all 15 batches
for k in range(15):
    p_k = ((words_v91[:, 5 * k : 5 * k + 5] >> 5) ^ (words_v91[:, 5 * k : 5 * k + 5] >> 6)) & 1
    assert np.array_equal(p_k, LOW_PARITY_PAT), f"Mismatch at k={k}"
PARITY_FULL = np.tile(LOW_PARITY_PAT, (1, 15))  # (1219, 75)

# ---------------------------------------------------------------------------
# Differentiable Givens-Tree Decoder & Exact Verifier Metrics on GPU
# ---------------------------------------------------------------------------
edges_list = [(int(p), int(c)) for p, c in edges_np]


def decode_angles_torch(theta_rad: torch.Tensor) -> torch.Tensor:
    """theta_rad: (NVEC, 75) -> u_all: (NVEC, 76), fully differentiable."""
    nvec = theta_rad.shape[0]
    cols = [torch.zeros(nvec, dtype=torch.float64, device=theta_rad.device) for _ in range(N)]
    cols[0] = torch.ones(nvec, dtype=torch.float64, device=theta_rad.device)
    cs = torch.cos(theta_rad)
    sn = torch.sin(theta_rad)
    for j, (p, c) in enumerate(edges_list):
        pv = cols[p]
        cv = cols[c]
        cj = cs[:, j]
        sj = sn[:, j]
        cols[p] = cj * pv - sj * cv
        cols[c] = sj * pv + cj * cv
    return torch.stack(cols, dim=1)


def decode_words_np(words: np.ndarray) -> np.ndarray:
    angles = words.astype(np.float64) * (np.pi / 64.0)
    u = np.zeros((words.shape[0], N), dtype=np.float64)
    u[:, 0] = 1.0
    for j, (p, c) in enumerate(edges_list):
        pv = u[:, p].copy()
        cv = u[:, c].copy()
        cs = np.cos(angles[:, j])
        sn = np.sin(angles[:, j])
        u[:, p] = cs * pv - sn * cv
        u[:, c] = sn * pv + cs * cv
    return u


def encode_u_to_angles_np(u: np.ndarray, target_parity: np.ndarray | None = None) -> np.ndarray:
    """Exact inverse Givens-tree encoding: u (NVEC, 76) -> theta in [0, 2*pi) matching target_parity bit5^bit6!

    Works backward from leaves to root so every single angle lands in the exact half-range
    where ((round(theta * 64 / pi) % 128) has bit5^bit6 == target_parity), preserving u u^T identically!
    """
    v = u.copy().astype(np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    nvec = v.shape[0]
    theta = np.zeros((nvec, N - 1), dtype=np.float64)
    for j in reversed(range(N - 1)):
        p, c = edges_list[j]
        # Forward: [p_after, c_after] = [cos*p_bef - sin*c_bef, sin*p_bef + cos*c_bef] with c_bef = 0!
        # Wait: since tree has fresh child c, c_bef = 0 BEFORE edge j!
        # So p_after = r * cos(th), c_after = r * sin(th), where r = p_bef (can be positive or negative!).
        # Choosing r >= 0 gives th = atan2(c_after, p_after) in [-pi, pi].
        # Choosing r < 0 flips sign of p_bef AND shifts th -> th + pi (mod 2pi)!
        pa = v[:, p]
        ca = v[:, c]
        r = np.hypot(pa, ca)
        th = np.arctan2(ca, pa)  # [-pi, pi]
        # Convert to [0, 2*pi)
        th = np.mod(th, 2.0 * np.pi)
        if target_parity is not None:
            # In 7-bit unsigned [0, 128):
            # parity=0 => [0, 32) U [96, 128) => theta in [0, pi/2) U [3pi/2, 2pi) (i.e. cos(th) >= 0)
            # parity=1 => [32, 96)            => theta in [pi/2, 3pi/2)            (i.e. cos(th) <= 0)
            # Notice: adding pi flips cos(th) sign and toggles bit5^bit6 cleanly!
            want_odd = target_parity[:, j].astype(bool)
            # Check quantized parity of th
            q = np.rint(th * (64.0 / np.pi)).astype(np.int64) % 128
            cur_odd = (((q >> 5) ^ (q >> 6)) & 1).astype(bool)
            flip = cur_odd ^ want_odd
            th = np.where(flip, np.mod(th + np.pi, 2.0 * np.pi), th)
            r = np.where(flip, -r, r)
        theta[:, j] = th
        v[:, p] = r
        v[:, c] = 0.0
    return theta


@torch.no_grad()
def eval_exact_words(words_np: np.ndarray, w: torch.Tensor, W_off: torch.Tensor) -> dict:
    """Exact official metrics (error_1, error_2, Lambda, E_gap, lambda_eff) on GPU."""
    theta = torch.tensor(words_np.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
    u_all = decode_angles_torch(theta)
    u_1b = u_all[:N]
    u_2b = u_all[N:].reshape(R, B, N)

    P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :])
    X_rc = torch.einsum("rbm,rbc->rcm", P_all, w)  # (R, C, M)
    X_flat = X_rc.reshape(R * C, M)                # (RC, M)

    # Exact error_2
    e2_sq = X_flat.new_zeros(())
    for start in range(0, M, 256):
        sl = slice(start, min(start + 256, M))
        delta = X_flat[:, sl].T @ X_flat - T_pair[sl]
        e2_sq += delta.square().sum()
    e2 = float(e2_sq.sqrt().item())

    # h1_prime & error_1
    wx_pair = torch.einsum("rc,rcm->m", W_off, X_rc) / pair_scale
    wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
    wx_mat[pair_rows, pair_cols] = wx_pair
    wx_mat[pair_cols, pair_rows] = wx_pair
    h1_prime = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
    evals, evecs = torch.linalg.eigh(h1_prime)

    # Hungarian matching for error_1
    ov = torch.abs(u_1b @ evecs).cpu().numpy()
    ri, ci = linear_sum_assignment(-ov)
    matched = np.empty(N, dtype=np.float64)
    matched[ri] = evals.cpu().numpy()[ci]
    matched_t = torch.tensor(matched, dtype=torch.float64, device=DEVICE)
    h1_rec = torch.einsum("j,jp,jq->pq", matched_t, u_1b, u_1b)
    e1 = float(torch.linalg.norm(h1_rec - h1_prime).item())

    lam_h1 = float(evals.abs().sum().item())
    tr_h1 = float(evals.sum().item())
    w_B = W_off + w.sum(dim=1)
    lam_h2 = float((0.25 * (w.abs().sum(dim=1) + w_B.abs()).square().sum()).item())
    Lambda = lam_h1 + lam_h2
    e_sos = float(ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_off.square().sum().item())
    e_gap = float(energy_upper - e_sos)
    lam_eff = math.sqrt(e_gap * (2.0 * Lambda - e_gap)) if (0.0 < e_gap < 2.0 * Lambda) else float("nan")
    return {
        "error_1_mha": 1e3 * e1,
        "error_2_mha": 1e3 * e2,
        "Lambda": Lambda,
        "E_gap": e_gap,
        "lambda_eff": lam_eff,
    }


def mixed_rank_report(words_np: np.ndarray) -> list[int]:
    """Return active output count (mixed rank mod B+L) for each of the 15 batches."""
    ranks = []
    prev = np.zeros((NVEC, 5), dtype=np.int64)
    for k in range(15):
        cur = words_np[:, 5 * k : 5 * k + 5]
        delta = cur ^ prev
        bits = ((delta[:, :, None] >> np.arange(7)) & 1).astype(np.uint8)
        # Eliminate pure bank and pure low functions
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


# Verify V91 baseline
m0 = eval_exact_words(words_v91, w_v91, W_off_v91)
rk0 = mixed_rank_report(words_v91)
print(f"[{time.time()-t0:.1f}s] V91 GPU check: {m0}", flush=True)
print(f"V91 mixed ranks: {rk0} (sum={sum(rk0)})", flush=True)
assert abs(m0["error_1_mha"] - 20.0) < 1e-3 and abs(m0["error_2_mha"] - 20.0) < 1e-3

# ---------------------------------------------------------------------------
# Exact Optimal Bank+Low Dither & Wired Lattice Projection
# ---------------------------------------------------------------------------
def build_allowed_grid():
    """For parity p in {0,1} and bit0 b0 in {0,1}, list the 32 allowed 7-bit words in [0,128)."""
    grid = {}
    for p in (0, 1):
        for b0 in (0, 1):
            ws = [w for w in range(128) if (((w >> 5) ^ (w >> 6)) & 1) == p and (w & 1) == b0]
            grid[(p, b0)] = np.array(ws, dtype=np.int64)
    return grid


GRID_32 = build_allowed_grid()


def nearest_in_set(theta_rad: np.ndarray, allowed_words: np.ndarray):
    """For 1D array theta_rad and allowed_words (32,), return (best_word, best_ang_err2, alt_b1_word, alt_b1_err2)."""
    # Circular distance on [0, 2*pi)
    ang = allowed_words.astype(np.float64) * (np.pi / 64.0)  # (32,)
    diff = np.angle(np.exp(1j * (theta_rad[:, None] - ang[None, :])))  # (-pi, pi]
    err2 = diff * diff  # (n, 32)
    b1_vals = (allowed_words >> 1) & 1  # (32,)
    # Best with bit1=0 and best with bit1=1!
    mask0 = b1_vals == 0
    mask1 = b1_vals == 1
    e0 = np.where(mask0[None, :], err2, 1e9)
    e1 = np.where(mask1[None, :], err2, 1e9)
    i0 = np.argmin(e0, axis=1)
    i1 = np.argmin(e1, axis=1)
    w0 = allowed_words[i0]
    w1 = allowed_words[i1]
    c0 = err2[np.arange(len(theta_rad)), i0]
    c1 = err2[np.arange(len(theta_rad)), i1]
    return w0, c0, w1, c1


def fit_best_bank_low_pattern(target_bits: np.ndarray, weights: np.ndarray, n_restarts: int = 12, seed: int = 0):
    """Find f_bank (77,) and f_low (16,) in {0,1} minimizing sum_a weights[a] * (target_bits[a] != f_bank[b]^f_low[l])."""
    rng = np.random.default_rng(seed)
    best_cost = 1e30
    best_pat = None
    # Build (77, 16) signed weight matrix: +w if target==1 else -w (0 for padded cells >= NVEC)
    S = np.zeros((NBANKS, 16), dtype=np.float64)
    sign_t = np.where(target_bits == 1, 1.0, -1.0)
    S[bank_np, low_np] = weights * sign_t

    for r in range(n_restarts):
        if r == 0:
            fl = np.ones(16, dtype=np.float64)
        else:
            fl = rng.choice([-1.0, 1.0], size=16)
        for _ in range(15):
            fb = np.where((S @ fl) >= 0.0, 1.0, -1.0)
            fl_new = np.where((fb @ S) >= 0.0, 1.0, -1.0)
            if np.array_equal(fl_new, fl):
                break
            fl = fl_new
        score = float(fb @ S @ fl)
        cost = float(weights.sum()) - score  # up to factor 2
        if cost < best_cost:
            best_cost = cost
            fb_b = (fb > 0).astype(np.int64)
            fl_b = (fl > 0).astype(np.int64)
            best_pat = (fb_b[bank_np] ^ fl_b[low_np])
    return best_pat


def project_batch_wired(
    theta_batch: np.ndarray,
    sens_batch: np.ndarray,
    prev_words: np.ndarray,
    parity_batch: np.ndarray,
    wire_b0: bool,
    b1_masks: list[int],
    fixed_b0_pats: list[np.ndarray] | None = None,
    fixed_b1_pats: list[np.ndarray] | None = None,
):
    """Project (NVEC, 5) continuous angles onto the exact wired 7-bit lattice for one batch.

    Returns (words_batch (NVEC, 5), b0_pats, b1_pats).
    """
    nvec = theta_batch.shape[0]
    # 1. Determine bit0 for each of the 5 lanes
    b0_target = np.zeros((nvec, 5), dtype=np.int64)
    b0_pats = []
    if not wire_b0:
        # Unwired: pick optimal 64-level word matching parity_batch
        out = np.zeros((nvec, 5), dtype=np.int64)
        for s in range(5):
            for p in (0, 1):
                idx = np.flatnonzero(parity_batch[:, s] == p)
                allowed = np.concatenate([GRID_32[(p, 0)], GRID_32[(p, 1)]])
                ang = allowed.astype(np.float64) * (np.pi / 64.0)
                diff = np.angle(np.exp(1j * (theta_batch[idx, s][:, None] - ang[None, :])))
                out[idx, s] = allowed[np.argmin(diff * diff, axis=1)]
        return out, None, None

    prev_b0 = prev_words & 1
    for s in range(5):
        # Compute best bit0 preference & flip penalty per row
        pref = np.zeros(nvec, dtype=np.int64)
        wt = np.zeros(nvec, dtype=np.float64)
        for p in (0, 1):
            idx = np.flatnonzero(parity_batch[:, s] == p)
            w00, c00, w01, c01 = nearest_in_set(theta_batch[idx, s], GRID_32[(p, 0)])
            best0 = np.minimum(c00, c01)
            w10, c10, w11, c11 = nearest_in_set(theta_batch[idx, s], GRID_32[(p, 1)])
            best1 = np.minimum(c10, c11)
            pref[idx] = (best1 < best0).astype(np.int64)
            wt[idx] = sens_batch[idx, s] * np.abs(best1 - best0) + 1e-12
        # Desired delta_b0 = pref ^ prev_b0
        if fixed_b0_pats is not None:
            pat = fixed_b0_pats[s]
        else:
            pat = fit_best_bank_low_pattern(pref ^ prev_b0[:, s], wt, n_restarts=10, seed=100 + s)
        b0_pats.append(pat)
        b0_target[:, s] = prev_b0[:, s] ^ pat

    # 2. For each lane s and each address a, compute best bit1=0 word/cost and best bit1=1 word/cost
    W0 = np.zeros((nvec, 5), dtype=np.int64)
    W1 = np.zeros((nvec, 5), dtype=np.int64)
    C0 = np.zeros((nvec, 5), dtype=np.float64)
    C1 = np.zeros((nvec, 5), dtype=np.float64)
    for s in range(5):
        for p in (0, 1):
            for b0 in (0, 1):
                idx = np.flatnonzero((parity_batch[:, s] == p) & (b0_target[:, s] == b0))
                if len(idx) == 0:
                    continue
                w0, c0, w1, c1 = nearest_in_set(theta_batch[idx, s], GRID_32[(p, b0)])
                W0[idx, s], C0[idx, s] = w0, c0 * sens_batch[idx, s]
                W1[idx, s], C1[idx, s] = w1, c1 * sens_batch[idx, s]

    if not b1_masks:
        pick1 = C1 < C0
        return np.where(pick1, W1, W0), b0_pats, []

    # 3. Determine optimal bank+low patterns for b1_masks (linear parities of delta_b1)
    prev_b1 = (prev_words >> 1) & 1
    pref_b1 = (C1 < C0).astype(np.int64)
    flip_cost_b1 = np.abs(C1 - C0) + 1e-12

    b1_pats = []
    for mi, mask in enumerate(b1_masks):
        lanes = [s for s in range(5) if (mask >> s) & 1]
        if fixed_b1_pats is not None:
            pat = fixed_b1_pats[mi]
        else:
            pref_par = np.bitwise_xor.reduce(pref_b1[:, lanes] ^ prev_b1[:, lanes], axis=1)
            # Cost of flipping this parity is approximately min flip cost among lanes in mask
            wt = np.min(flip_cost_b1[:, lanes], axis=1)
            pat = fit_best_bank_low_pattern(pref_par, wt, n_restarts=10, seed=200 + mi)
        b1_pats.append(pat)

    # 4. Exact vectorized best of all 32 bit1 combinations satisfying ALL b1_masks!
    # For each combo z in 0..31, cost(a, z) = sum_s (C1[a,s] if z_s else C0[a,s])
    # Constraint: for each mi, XOR_{s in mask_mi} (z_s ^ prev_b1[a, s]) == b1_pats[mi][a]
    # i.e. XOR_{s in mask_mi} z_s == target_rhs[mi][a]
    rhs = np.zeros((len(b1_masks), nvec), dtype=np.int64)
    for mi, mask in enumerate(b1_masks):
        lanes = [s for s in range(5) if (mask >> s) & 1]
        rhs[mi] = b1_pats[mi] ^ np.bitwise_xor.reduce(prev_b1[:, lanes], axis=1)

    best_total = np.full(nvec, 1e30, dtype=np.float64)
    best_z = np.zeros(nvec, dtype=np.int64)
    for z in range(32):
        # Check which addresses satisfy all parity constraints for this z
        ok = np.ones(nvec, dtype=bool)
        for mi, mask in enumerate(b1_masks):
            par_z = bin(z & mask).count("1") & 1
            ok &= (rhs[mi] == par_z)
        if not ok.any():
            continue
        cost_z = np.zeros(nvec, dtype=np.float64)
        for s in range(5):
            cost_z += C1[:, s] if ((z >> s) & 1) else C0[:, s]
        better = ok & (cost_z < best_total)
        best_total = np.where(better, cost_z, best_total)
        best_z = np.where(better, z, best_z)

    out = np.zeros((nvec, 5), dtype=np.int64)
    for s in range(5):
        use1 = ((best_z >> s) & 1).astype(bool)
        out[:, s] = np.where(use1, W1[:, s], W0[:, s])
    return out, b0_pats, b1_pats


def extract_v91_wiring_spec(k: int):
    """Extract existing V91 wiring patterns for batch k."""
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
    b1_pats = []
    for mask in masks:
        lanes = [s for s in range(5) if (mask >> s) & 1]
        b1_pats.append(np.bitwise_xor.reduce((delta[:, lanes] >> 1) & 1, axis=1).copy())
    return True, masks, b0_pats, b1_pats


# ---------------------------------------------------------------------------
# Joint GPU Continuous + STE Wired Quantization + Exact Weight Refit
# ---------------------------------------------------------------------------
def compute_angle_sensitivity(theta: torch.Tensor, w: torch.Tensor, W_off: torch.Tensor) -> np.ndarray:
    """Compute per-(address, angle) gradient magnitude sensitivity of error_1 + error_2."""
    th = theta.detach().clone().requires_grad_(True)
    u_all = decode_angles_torch(th)
    u_1b = u_all[:N]
    u_2b = u_all[N:].reshape(R, B, N)
    P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :])
    X_rc = torch.einsum("rbm,rbc->rcm", P_all, w)
    X_flat = X_rc.reshape(R * C, M)
    e2_sq = X_flat.new_zeros(())
    for start in range(0, M, 512):
        sl = slice(start, min(start + 512, M))
        delta = X_flat[:, sl].T @ X_flat - T_pair[sl]
        e2_sq = e2_sq + delta.square().sum()

    # For 1-body sensitivity, use squared Frobenius against current h1_prime
    with torch.no_grad():
        wx_pair = torch.einsum("rc,rcm->m", W_off, X_rc) / pair_scale
        wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_prime = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
        evals, evecs = torch.linalg.eigh(h1_prime)
        ov = torch.abs(u_1b.detach() @ evecs).cpu().numpy()
        ri, ci = linear_sum_assignment(-ov)
        matched = np.empty(N, dtype=np.float64)
        matched[ri] = evals.cpu().numpy()[ci]
        matched_t = torch.tensor(matched, dtype=torch.float64, device=DEVICE)

    h1_rec = torch.einsum("j,jp,jq->pq", matched_t, u_1b, u_1b)
    e1_sq = (h1_rec - h1_prime).square().sum()

    loss = e2_sq + e1_sq
    loss.backward()
    g = th.grad.detach().abs().cpu().numpy()
    # Second-order proxy: g^2 + small floor (also ensure nonzero sensitivity for 1-body rows)
    return g * g + 1e-10


def refit_weights_on_fixed_words(
    words_np: np.ndarray,
    w_init: torch.Tensor,
    W_off_init: torch.Tensor,
    n_iters: int = 300,
    e2_target_mha: float = 19.95,
    tag: str = "",
):
    """Optimize (w, W_off) on FIXED integer words_np to satisfy e1<=19.99, e2<=19.99, E_gap>3.915, min lambda_eff."""
    with torch.no_grad():
        theta = torch.tensor(words_np.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
        u_all = decode_angles_torch(theta)
        u_1b = u_all[:N].detach()
        u_2b = u_all[N:].reshape(R, B, N).detach()
        P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :]).detach()

    w_p = w_init.clone().detach().requires_grad_(True)
    W_p = W_off_init.clone().detach().requires_grad_(True)
    opt = torch.optim.LBFGS([w_p, W_p], lr=0.5, max_iter=n_iters, history_size=20, line_search_fn="strong_wolfe")
    e2_cap = e2_target_mha * 1e-3
    e1_cap = 19.95e-3
    gap_cap = 3.9152

    # Pre-match 1-body assignment (update occasionally)
    def get_match(W_cur, X_rc_cur):
        with torch.no_grad():
            wx_pair = torch.einsum("rc,rcm->m", W_cur, X_rc_cur) / pair_scale
            wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
            wx_mat[pair_rows, pair_cols] = wx_pair
            wx_mat[pair_cols, pair_rows] = wx_pair
            h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
            evals, evecs = torch.linalg.eigh(h1_p)
            ov = torch.abs(u_1b @ evecs).cpu().numpy()
            ri, ci = linear_sum_assignment(-ov)
            perm_ci = torch.tensor(ci[np.argsort(ri)], dtype=torch.long, device=DEVICE)
        return perm_ci

    X_rc0 = torch.einsum("rbm,rbc->rcm", P_all, w_p.detach())
    perm_ci = get_match(W_p.detach(), X_rc0)

    def closure():
        opt.zero_grad()
        X_rc = torch.einsum("rbm,rbc->rcm", P_all, w_p)
        X_flat = X_rc.reshape(R * C, M)
        e2_sq = X_flat.new_zeros(())
        for start in range(0, M, 512):
            sl = slice(start, min(start + 512, M))
            delta = X_flat[:, sl].T @ X_flat - T_pair[sl]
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

        pen = (
            1e7 * torch.relu(e2 - e2_cap).square()
            + 1e7 * torch.relu(e1 - e1_cap).square()
            + 5e5 * torch.relu(gap_cap - e_gap).square()
        )
        loss = lam_eff + pen
        loss.backward()
        return loss

    opt.step(closure)
    return w_p.detach(), W_p.detach()


def solve_wired_target(
    name: str,
    wire_spec: dict[int, tuple[bool, list[int]]],
    frozen_batches: set[int],
    n_rounds: int = 8,
    adam_steps_per_round: int = 120,
    lr_theta: float = 0.012,
    lr_w: float = 0.002,
):
    """Jointly optimize angles (theta) + weights (w, W_off) onto the exact wired specification!

    wire_spec[k] = (wire_b0, b1_masks) for k=0..14.
    frozen_batches: set of k whose integer words stay strictly identical to V91!
    """
    print(f"\n================ TARGET {name} ================", flush=True)
    theta_cur = torch.tensor(words_v91.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)
    w_cur = w_v91.clone()
    W_cur = W_off_v91.clone()

    # Build mask of trainable angle columns
    train_col_mask = torch.ones((1, 75), dtype=torch.float64, device=DEVICE)
    for k in frozen_batches:
        train_col_mask[0, 5 * k : 5 * k + 5] = 0.0

    # Project function across all 15 batches sequentially
    def project_full(theta_t: torch.Tensor, sens_np: np.ndarray, cached_pats=None):
        th_np = theta_t.detach().cpu().numpy()
        out_words = np.zeros_like(words_v91)
        new_pats = {}
        prev = np.zeros((NVEC, 5), dtype=np.int64)
        for k in range(15):
            if k in frozen_batches:
                out_words[:, 5 * k : 5 * k + 5] = words_v91[:, 5 * k : 5 * k + 5]
                prev = out_words[:, 5 * k : 5 * k + 5]
                continue
            wb0, b1m = wire_spec[k]
            fb0, fb1 = cached_pats[k] if (cached_pats is not None and k in cached_pats) else (None, None)
            wk, p0, p1 = project_batch_wired(
                th_np[:, 5 * k : 5 * k + 5],
                sens_np[:, 5 * k : 5 * k + 5],
                prev,
                PARITY_FULL[:, 5 * k : 5 * k + 5],
                wb0,
                b1m,
                fixed_b0_pats=fb0,
                fixed_b1_pats=fb1,
            )
            out_words[:, 5 * k : 5 * k + 5] = wk
            new_pats[k] = (p0, p1)
            prev = wk
        return out_words, new_pats

    # Initial sensitivity & direct snap check
    sens = compute_angle_sensitivity(theta_cur, w_cur, W_cur)
    w_snap, pats = project_full(theta_cur, sens)
    m_snap = eval_exact_words(w_snap, w_cur, W_cur)
    rks = mixed_rank_report(w_snap)
    print(f"  [{name}] Direct snap before opt: e1={m_snap['error_1_mha']:.3f} e2={m_snap['error_2_mha']:.3f} "
          f"lam={m_snap['lambda_eff']:.4f} | ranks={rks} (sum={sum(rks)})", flush=True)

    # Best tracked PASS
    best_pass = None
    best_e2_hard = m_snap["error_2_mha"]
    best_words = w_snap.copy()
    best_w, best_W = w_cur.clone(), W_cur.clone()

    # Progressive STE + annealing rounds!
    theta_p = theta_cur.clone().requires_grad_(True)
    w_p = w_cur.clone().requires_grad_(True)
    W_p = W_cur.clone().requires_grad_(True)

    # Pre-match 1-body Hungarian indices
    with torch.no_grad():
        u_all0 = decode_angles_torch(theta_cur)
        u_1b0 = u_all0[:N]
        u_2b0 = u_all0[N:].reshape(R, B, N)
        P0 = ((u_2b0[:, :, pair_rows] * u_2b0[:, :, pair_cols]) * pair_scale[None, None, :])
        X0 = torch.einsum("rbm,rbc->rcm", P0, w_cur)
        wx0 = torch.einsum("rc,rcm->m", W_cur, X0) / pair_scale
        wxm0 = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wxm0[pair_rows, pair_cols] = wx0
        wxm0[pair_cols, pair_rows] = wx0
        h1p0 = 0.5 * ((h1_base - wxm0) + (h1_base - wxm0).T)
        ev0, evec0 = torch.linalg.eigh(h1p0)
        ov0 = torch.abs(u_1b0 @ evec0).cpu().numpy()
        ri0, ci0 = linear_sum_assignment(-ov0)
        perm_ci = torch.tensor(ci0[np.argsort(ri0)], dtype=torch.long, device=DEVICE)

    for rnd in range(1, n_rounds + 1):
        # Update sensitivity & optimal bank/low patterns for first half of rounds, then freeze patterns!
        sens = compute_angle_sensitivity(theta_p.detach(), w_p.detach(), W_p.detach())
        use_pats = None if rnd <= max(3, n_rounds // 2) else pats
        w_hard, pats = project_full(theta_p.detach(), sens, cached_pats=use_pats)
        theta_hard = torch.tensor(w_hard.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)

        # Annealing schedule: smoothly pull theta toward theta_hard while optimizing STE loss!
        alpha_ste = min(1.0, 0.25 + 0.15 * rnd)  # blend continuous & hard
        gamma_pull = 0.02 * (1.8 ** (rnd - 1))   # gentle -> firm pull toward lattice
        opt = torch.optim.Adam([
            {"params": [theta_p], "lr": lr_theta * (0.75 ** (rnd - 1))},
            {"params": [w_p, W_p], "lr": lr_w * (0.75 ** (rnd - 1))},
        ])

        for st in range(1, adam_steps_per_round + 1):
            opt.zero_grad()
            # Re-project hard target every 30 steps with fixed patterns
            if st % 30 == 0:
                w_hard, _ = project_full(theta_p.detach(), sens, cached_pats=pats)
                theta_hard = torch.tensor(w_hard.astype(np.float64) * (math.pi / 64.0), dtype=torch.float64, device=DEVICE)

            # STE: forward uses blend (1-alpha)*theta + alpha*theta_hard, backward passes through theta_p!
            th_eff = theta_p + alpha_ste * (theta_hard - theta_p).detach()
            u_all = decode_angles_torch(th_eff)
            u_1b = u_all[:N]
            u_2b = u_all[N:].reshape(R, B, N)

            P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :])
            X_rc = torch.einsum("rbm,rbc->rcm", P_all, w_p)
            X_flat = X_rc.reshape(R * C, M)
            e2_sq = X_flat.new_zeros(())
            for start in range(0, M, 512):
                sl = slice(start, min(start + 512, M))
                delta = X_flat[:, sl].T @ X_flat - T_pair[sl]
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

            # Circular distance pull to lattice on trainable columns
            d_circ = torch.sin(0.5 * (theta_p - theta_hard)) * train_col_mask
            pull = gamma_pull * d_circ.square().mean()

            # Objective: drive BOTH e1 and e2 well below 19.8 mHa while controlling lambda_eff!
            loss = (
                1e5 * (e2 - 0.0170).clamp_min(0.0).square()
                + 5e4 * (e1 - 0.0170).clamp_min(0.0).square()
                + 500.0 * e2
                + 250.0 * e1
                + 0.05 * lam_eff
                + 1e4 * torch.relu(3.916 - e_gap).square()
                + pull
            )
            loss.backward()
            if theta_p.grad is not None:
                theta_p.grad *= train_col_mask
            opt.step()

        # Hard-evaluate after round + quick exact weight refit!
        w_hard, _ = project_full(theta_p.detach(), sens, cached_pats=pats)
        m_pre = eval_exact_words(w_hard, w_p.detach(), W_p.detach())
        w_ref, W_ref = refit_weights_on_fixed_words(w_hard, w_p.detach(), W_p.detach(), n_iters=180, e2_target_mha=19.90)
        m_ref = eval_exact_words(w_hard, w_ref, W_ref)
        passed = (
            m_ref["error_1_mha"] <= 20.0
            and m_ref["error_2_mha"] <= 20.0
            and m_ref["E_gap"] > 3.914898
            and math.isfinite(m_ref["lambda_eff"])
        )
        print(
            f"  [{name}] rnd={rnd}/{n_rounds} | pre=(e1:{m_pre['error_1_mha']:.3f} e2:{m_pre['error_2_mha']:.3f} lam:{m_pre['lambda_eff']:.3f}) "
            f"-> refit=(e1:{m_ref['error_1_mha']:.3f} e2:{m_ref['error_2_mha']:.3f} gap:{m_ref['E_gap']:.5f} lam:{m_ref['lambda_eff']:.4f}) PASS={passed}",
            flush=True,
        )
        if m_ref["error_2_mha"] < best_e2_hard:
            best_e2_hard = m_ref["error_2_mha"]
            best_words = w_hard.copy()
            best_w, best_W = w_ref.clone(), W_ref.clone()
        if passed:
            if best_pass is None or m_ref["lambda_eff"] < best_pass["lambda_eff"]:
                best_pass = dict(m_ref)
                best_pass["ranks"] = mixed_rank_report(w_hard)
                # Final tight weight refit!
                w_tight, W_tight = refit_weights_on_fixed_words(w_hard, w_ref, W_ref, n_iters=350, e2_target_mha=19.97)
                m_tight = eval_exact_words(w_hard, w_tight, W_tight)
                if m_tight["error_1_mha"] <= 20.0 and m_tight["error_2_mha"] <= 20.0 and m_tight["E_gap"] > 3.914898 and m_tight["lambda_eff"] < m_ref["lambda_eff"]:
                    w_ref, W_ref, m_ref = w_tight, W_tight, m_tight
                    best_pass = dict(m_ref)
                    best_pass["ranks"] = mixed_rank_report(w_hard)
                u_dec = decode_words_np(w_hard)
                np.savez(
                    OUT_DIR / f"{name}_PASS.npz",
                    U=u_dec[N:].reshape(R, B, N),
                    W=w_ref.cpu().numpy(),
                    H2_I=(W_ref + w_ref.sum(dim=1)).cpu().numpy(),
                    H1_I=H1_I_fixed,
                    Hsym_lower=Hsym_lower_fixed,
                    tree_edges=edges_np,
                    angle_words=w_hard,
                )
                print(f"  *** [{name}] SAVED PASS! lam_eff={best_pass['lambda_eff']:.6f} e1={best_pass['error_1_mha']:.4f} e2={best_pass['error_2_mha']:.4f} ***", flush=True)
        # Warm-start next round's weights from refit
        with torch.no_grad():
            w_p.copy_(w_ref)
            W_p.copy_(W_ref)

    return {
        "name": name,
        "best_pass": best_pass,
        "best_e2_hard": float(best_e2_hard),
        "ranks": mixed_rank_report(best_words),
    }


# ---------------------------------------------------------------------------
# Run Staged Wiring Targets!
# ---------------------------------------------------------------------------
BASE_SPEC = {}
for k in range(15):
    wb0, b1m, _, _ = extract_v91_wiring_spec(k)
    BASE_SPEC[k] = (wb0, b1m)

results = {}

# 1. W1_k11: Surgical test — freeze k=0..10, wire k=11 (24 outputs), keep k=12 (24), k=13,14 (23)
spec_w1 = dict(BASE_SPEC)
spec_w1[11] = (True, [31])
results["W1_k11"] = solve_wired_target("W1_k11", spec_w1, frozen_batches=set(range(11)), n_rounds=8, adam_steps_per_round=120)

# 2. W2_4int: Wire ALL 4 interior unwired k=1,5,7,11 (24 outputs each), freeze k=0 (30 outputs)
spec_w2 = dict(BASE_SPEC)
for k in (1, 5, 7, 11):
    spec_w2[k] = (True, [31])
results["W2_4int"] = solve_wired_target("W2_4int", spec_w2, frozen_batches={0}, n_rounds=10, adam_steps_per_round=140)

# 3. W3_all15: Wire ALL 15 batches (including k=0!) to 24 outputs (k=8,13,14 at 23)
spec_w3 = dict(spec_w2)
spec_w3[0] = (True, [31])
results["W3_all15"] = solve_wired_target("W3_all15", spec_w3, frozen_batches=set(), n_rounds=10, adam_steps_per_round=140)

# 4. W4_all23: Wire ALL 15 batches to 23 outputs (5 bit0 + 2 bit1 parities)
spec_w4 = {k: (True, [14, 21]) for k in range(15)}
results["W4_all23"] = solve_wired_target("W4_all23", spec_w4, frozen_batches=set(), n_rounds=10, adam_steps_per_round=150)

# 5. W5_aggr21: Aggressive 21-22 outputs (3 bit1 parities = [7, 25, 19] -> 22 outputs; 4 parities -> 21 outputs on deep batches!)
spec_w5 = {}
for k in range(15):
    if k in (8, 11, 12, 13, 14):
        spec_w5[k] = (True, [1, 2, 4, 24])  # 4 parities -> 21 active outputs!
    elif k in (3, 4, 6, 9, 10):
        spec_w5[k] = (True, [14, 21, 3])    # 3 parities -> 22 active outputs!
    else:
        spec_w5[k] = (True, [14, 21])       # 2 parities -> 23 active outputs!
results["W5_aggr21"] = solve_wired_target("W5_aggr21", spec_w5, frozen_batches=set(), n_rounds=12, adam_steps_per_round=150)

(OUT_DIR / "wire_summary.json").write_text(json.dumps(results, indent=2))
print("\n================ ALL WIRING TARGETS COMPLETE ================", flush=True)
print(json.dumps(results, indent=2), flush=True)

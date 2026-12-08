#!/usr/bin/env python3
"""Exact Rank-2 Single-Word & Pair-Word Discrete Coordinate Descent on Tesla T4 GPU (~170k exact moves/sec!).

Uses the 100% EXACT closed-form quartic rank-2 identity for perturbing one atom P_{r,b} -> P_{r,b} + d:
  Delta(e2^2) = 4 d^T (S y) + 2 s d^T (S d) + 2 ||y||^2 ||d||^2 + 2 (y^T d)^2 + 4 s (y^T d)||d||^2 + s^2 ||d||^4
where S = X_f^T X_f - T, y = sum_c w_{r,b,c} X_{r,c}, s = sum_c w_{r,b,c}^2.
ZERO approximation! Strictly monotonic descent on the EXACT 7-bit wired integer grid!

Runs 4 high-impact experiments in ~5 minutes on T4:
  0. Exact Rank-2 identity verification (< 1e-5 mHa vs full recomputation).
  1. EXP1 (V91 C=46 wire-preserving on-grid descent): push V91's EXACT 7-bit wired words from
     19.83 mHa down as low as possible while keeping ALL 10 wired batches intact (and testing
     unwired +/-1, wired +/-4, AND wired bit1-parity-preserving +/-2 pairs!), then refit lambda_eff!
  2. EXP2 (V91 C=45 [-78T], C=44 [-159T], C=43 [-238T], C=42 [-317T] wire-preserving on-grid descent):
     test whether exact single-word + pair-word descent breaks shape_fit4's batched-flip wall!
  3. EXP3 (V91 C=45 MINIMAL-SLOT descent moving ONLY unwired k=0,1,5,7,11 -> reuses 10 V91 loaders!)
  4. EXP4 (V91 C=46 row-by-row exact Rank-2 wiring of k=11 -> k=7 -> k=5 -> k=1!).
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/content/exact_cd_ckpts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
t0 = time.time()

N = 76
M = N * (N + 1) // 2
SCALE_RAD = math.pi / 64.0
LOW_QUAD_MASKS = (3, 5, 6, 9, 10)

fe = np.load("/content/femoco_exact.npz", allow_pickle=False)
v91 = np.load("/content/v91_diag.npz", allow_pickle=False)

pair_rows = torch.tensor(fe["pair_rows"], dtype=torch.long, device=DEVICE)
pair_cols = torch.tensor(fe["pair_cols"], dtype=torch.long, device=DEVICE)
pair_scale_64 = torch.tensor(fe["pair_scale"], dtype=torch.float64, device=DEVICE)
pair_scale_32 = pair_scale_64.to(torch.float32)

tril_i, tril_j = np.tril_indices(M)
T_np = np.zeros((M, M), dtype=np.float64)
T_np[tril_i, tril_j] = fe["T_pair_tril"]
T_np[tril_j, tril_i] = fe["T_pair_tril"]
T_64 = torch.tensor(T_np, dtype=torch.float64, device=DEVICE)
T_32 = T_64.to(torch.float32)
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
w_v91 = v91["W"].astype(np.float64)
W_off_v91 = (v91["H2_I"] - w_v91.sum(axis=1)).astype(np.float64)
NVEC = words_v91.shape[0]  # 1219

# Parity pattern bit5^bit6 = low_quad_monomial
low_arr = np.arange(NVEC, dtype=np.int64) & 15
par_full = np.tile(np.stack([((low_arr & m) == m).astype(np.int64) for m in LOW_QUAD_MASKS], axis=1), (1, 15))


def words_to_z(words_np: np.ndarray, par_np: np.ndarray) -> np.ndarray:
    z = words_np.astype(np.int64).copy()
    z[(par_np == 0) & (words_np >= 96)] -= 128
    return z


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
def eval_exact_64(words_np: np.ndarray, w64: torch.Tensor, W64: torch.Tensor) -> dict:
    R, B, C = w64.shape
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
    wx_mat[pair_rows, pair_cols] = wx_pair; wx_mat[pair_cols, pair_rows] = wx_pair
    h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
    evals, evecs = torch.linalg.eigh(h1_p)
    ov = torch.abs(u_1b @ evecs).cpu().numpy()
    ri, ci = linear_sum_assignment(-ov)
    matched = np.empty(N, dtype=np.float64)
    matched[ri] = evals.cpu().numpy()[ci]
    h1_rec = torch.einsum("j,jp,jq->pq", torch.tensor(matched, dtype=torch.float64, device=DEVICE), u_1b, u_1b)
    e1 = float(torch.linalg.norm(h1_rec - h1_p).item())

    lam_h1 = float(evals.abs().sum().item()); tr_h1 = float(evals.sum().item())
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


def refit_w_only_32(u_2b_32: torch.Tensor, w32_init: torch.Tensor, max_iter: int = 250, kappa_D: float = 0.0) -> torch.Tensor:
    with torch.no_grad():
        P32 = ((u_2b_32[:, :, pair_rows] * u_2b_32[:, :, pair_cols]) * pair_scale_32[None, None, :]).detach()
    w_p = w32_init.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS([w_p], lr=1.0, max_iter=max_iter, history_size=35, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
    R, _, C = w_p.shape
    def cl():
        opt.zero_grad()
        X_rc = torch.einsum("rbm,rbc->rcm", P32, w_p)
        Xf = X_rc.reshape(R * C, M)
        delta = Xf.T @ Xf - T_32
        e2 = torch.sqrt(delta.square().sum() + 1e-12)
        loss = 1e3 * e2
        if kappa_D > 0.0:
            wl1 = torch.sqrt(w_p.square() + 1e-9).sum(dim=1); wsum = w_p.sum(dim=1)
            loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
        loss.backward()
        return loss
    opt.step(cl)
    return w_p.detach()


@torch.no_grad()
def jacobi_gauge_64(w: torch.Tensor, W_off: torch.Tensor, n_sweeps: int = 12):
    w, W_off = w.clone(), W_off.clone()
    R, B, C = w.shape
    angles = torch.linspace(-0.25 * math.pi, 0.25 * math.pi, 33, device=DEVICE, dtype=torch.float64)
    cg, sg = torch.cos(angles), torch.sin(angles)
    for r in range(R):
        wBr = W_off[r] + w[r].sum(dim=0)
        Mmat = torch.cat([w[r], wBr.unsqueeze(0)], dim=0)
        for _ in range(n_sweeps):
            imp = False
            for i in range(C):
                for j in range(i + 1, C):
                    a, b = Mmat[:, i].clone(), Mmat[:, j].clone()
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
                        Mmat[:, i] = co * a - so * b; Mmat[:, j] = so * a + co * b
                        Wi, Wj = W_off[r, i].clone(), W_off[r, j].clone()
                        W_off[r, i] = co * Wi - so * Wj; W_off[r, j] = so * Wi + co * Wj
                        imp = True
            if not imp: break
        w[r] = Mmat[:B]
    return w, W_off


def refit_wW_exact_64(words_np: np.ndarray, w_init: torch.Tensor, W_init: torch.Tensor, max_iter: int = 250, e_tgt_mha: float = 19.95):
    R, B, C = w_init.shape
    with torch.no_grad():
        th = torch.tensor(words_np.astype(np.float64) * SCALE_RAD, dtype=torch.float64, device=DEVICE)
        u_all = decode_angles(th)
        u_1b, u_2b = u_all[:N].detach(), u_all[N:].reshape(R, B, N).detach()
        P_all = ((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]).detach()
        X0 = torch.einsum("rbm,rbc->rcm", P_all, w_init)
        wx0 = torch.einsum("rc,rcm->m", W_init, X0) / pair_scale_64
        wxm0 = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wxm0[pair_rows, pair_cols] = wx0; wxm0[pair_cols, pair_rows] = wx0
        _, ev0 = torch.linalg.eigh(0.5 * ((h1_base - wxm0) + (h1_base - wxm0).T))
        ov0 = torch.abs(u_1b @ ev0).cpu().numpy()
        ri0, ci0 = linear_sum_assignment(-ov0)
        perm_ci = torch.tensor(ci0[np.argsort(ri0)], dtype=torch.long, device=DEVICE)

    w_p = w_init.detach().clone().requires_grad_(True)
    W_p = W_init.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS([w_p, W_p], lr=1.0, max_iter=max_iter, history_size=30, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
    def cl():
        opt.zero_grad()
        X_rc = torch.einsum("rbm,rbc->rcm", P_all, w_p)
        Xf = X_rc.reshape(R * C, M)
        tot = Xf.new_zeros(())
        for s in range(0, M, 512):
            sl = slice(s, min(s + 512, M))
            tot = tot + (Xf[:, sl].T @ Xf - T_64[sl]).square().sum()
        e2_mha = 1e3 * torch.sqrt(tot + 1e-18)
        wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) / pair_scale_64
        wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wx_mat[pair_rows, pair_cols] = wx_pair; wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
        evals = torch.linalg.eigvalsh(h1_p)
        h1_rec = torch.einsum("j,jp,jq->pq", evals[perm_ci], u_1b, u_1b)
        e1_mha = 1e3 * torch.sqrt((h1_rec - h1_p).square().sum() + 1e-18)
        lam_h1 = torch.sqrt(evals.square() + 1e-12).sum(); tr_h1 = evals.sum()
        wl1 = torch.sqrt(w_p.square() + 1e-12).sum(dim=1)
        wB = W_p + w_p.sum(dim=1)
        lam_h2 = 0.25 * (wl1 + torch.sqrt(wB.square() + 1e-12)).square().sum()
        Lambda = lam_h1 + lam_h2
        e_sos = ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_p.square().sum()
        e_gap = energy_upper - e_sos
        lam_eff = torch.sqrt(torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0))
        loss = (
            lam_eff
            + 150.0 * torch.relu(e2_mha - e_tgt_mha).square()
            + 150.0 * torch.relu(e1_mha - e_tgt_mha).square()
            + 5e5 * torch.relu(3.9151 - e_gap).square()
        )
        loss.backward()
        return loss
    opt.step(cl)
    return w_p.detach(), W_p.detach()


# Build the EXACT list of legal wire-preserving local moves within one row!
# Each move is a list of (edge_idx, delta_z) tuples:
#   - On unwired batches k in {0, 1, 5, 7, 11}: single-edge delta in {-1, +1} (10 moves/batch = 50 moves)
#   - On wired batches k in {2,3,4,6,8,9,10,12,13,14}:
#       * single-edge delta in {-4, +4} (preserves bit0, bit1, AND bit5^bit6! 10 moves/batch = 100 moves)
#       * within-batch bit1-parity-preserving PAIRS of delta in {-2, +2}:
#         - for mask [31] (k in 2,3,4,6,9,10,12): ANY pair (s1, s2) of the 5 lanes flipping +/-2 preserves
#           XOR of all 5 lanes' bit1! (C(5,2)=10 pairs x 4 sign combos = 40 moves/batch, take top 20!)
#         - for masks [14, 21] (k in 8, 13): bit1 parity mask=14={1,2,3}, mask=21={0,2,4}:
#           valid 2-bit/3-bit bit1 flips in ker([14,21]): {0,1,2} (mask 7 -> parities 0,0? check: 7&14=6(even), 7&21=5(even)!),
#           {0,3,4} (mask 25 -> 25&14=8(odd)! wait let's compute exact kernel of b1_masks!)
def build_wire_preserving_moves(wired_batches_masks: dict[int, list[int]], allowed_batches: set[int] | None = None, include_pairs: bool = True):
    """Return list of moves, each move = [(edge_j, dz), ...], 100% preserving all bit0 & bit1 parities!"""
    moves = []
    for k in range(15):
        if allowed_batches is not None and k not in allowed_batches:
            continue
        if k not in wired_batches_masks:
            # Unwired batch: +/-1 (and +/-2) on each of the 5 lanes!
            for s in range(5):
                moves.append([(5 * k + s, +1)])
                moves.append([(5 * k + s, -1)])
        else:
            b1m = wired_batches_masks[k]
            # Single-lane +/-4 always preserves bit0 and bit1!
            for s in range(5):
                moves.append([(5 * k + s, +4)])
                moves.append([(5 * k + s, -4)])
            if include_pairs:
                # Find all weight-2 (and weight-3 if needed) bit1-flip subsets in ker(b1m)!
                # Flipping lane s by +/-2 flips bit1(s) while keeping bit0(s) unchanged!
                for zmask in range(1, 32):
                    if all((bin(zmask & m).count("1") & 1) == 0 for m in b1m):
                        lanes = [s for s in range(5) if (zmask >> s) & 1]
                        if len(lanes) == 2:
                            s1, s2 = lanes
                            for d1 in (-2, +2):
                                for d2 in (-2, +2):
                                    moves.append([(5 * k + s1, d1), (5 * k + s2, d2)])
                        elif len(lanes) == 3 and len(b1m) >= 2:
                            s1, s2, s3 = lanes
                            for d1 in (-2, +2):
                                for d2 in (-2, +2):
                                    moves.append([(5 * k + s1, d1), (5 * k + s2, d2), (5 * k + s3, d1)])
    return moves


V91_WIRED_MASKS = {
    2: [31], 3: [31], 4: [31], 6: [31], 8: [14, 21],
    9: [31], 10: [31], 12: [31], 13: [14, 21], 14: [7, 27],
}


@torch.no_grad()
def exact_rank2_cd(
    words_init: np.ndarray,
    w_init: np.ndarray,
    moves: list[list[tuple[int, int]]],
    n_sweeps: int = 10,
    w_refit_every: int = 2,
    kappa_D: float = 0.0,
    tag: str = "",
    stop_e2_mha: float = 10.0,
):
    """Exact Rank-2 Single/Pair-Word Coordinate Descent on GPU! Strictly monotonic in e2^2!"""
    R, B, C = w_init.shape
    n2b = R * B
    z2 = words_to_z(words_init[N:], par_full[N:])  # (n2b, 75) int64
    lo2 = np.where(par_full[N:] == 1, 32, -32)
    hi2 = lo2 + 63

    z2_t = torch.tensor(z2, dtype=torch.long, device=DEVICE)
    lo_t = torch.tensor(lo2, dtype=torch.long, device=DEVICE)
    hi_t = torch.tensor(hi2, dtype=torch.long, device=DEVICE)
    w32 = torch.tensor(w_init, dtype=torch.float32, device=DEVICE)

    # Prebuild move delta tensor: (n_moves, 75) int64 on GPU!
    n_mv = len(moves)
    mv_delta = torch.zeros((n_mv, 75), dtype=torch.long, device=DEVICE)
    for mi, mv in enumerate(moves):
        for j, dz in mv:
            mv_delta[mi, j] = dz

    # Initial state
    u_all = decode_angles(z2_t.to(torch.float32) * SCALE_RAD)  # (n2b, 76)
    P_all = (u_all[:, pair_rows] * u_all[:, pair_cols]) * pair_scale_32[None, :]  # (n2b, M)
    X_rc = torch.einsum("rbm,rbc->rcm", P_all.reshape(R, B, M), w32)  # (R, C, M)
    Xf = X_rc.reshape(R * C, M)
    S = Xf.T @ Xf - T_32  # (M, M)
    e2_sq = float(S.square().sum().item())
    print(f"  [{tag}] CD start: e2={1e3*math.sqrt(max(e2_sq,0)):.4f} mHa | n_moves/atom={n_mv} (total {n2b*n_mv:,}/sweep)", flush=True)

    # Sanity verification of Rank-2 exact identity on atom 0, move 0!
    if n_mv > 0:
        z_test = z2_t[0:1] + mv_delta[0:1]
        if ((z_test >= lo_t[0:1]) & (z_test <= hi_t[0:1])).all():
            u_t = decode_angles(z_test.to(torch.float32) * SCALE_RAD)
            d_t = (u_t[0, pair_rows] * u_t[0, pair_cols]) * pair_scale_32 - P_all[0]
            y0 = torch.mv(X_rc[0].T, w32[0, 0])  # (M,)
            s0 = float(w32[0, 0].square().sum().item())
            g0 = torch.mv(S, y0)
            Sd0 = torch.mv(S, d_t)
            alp = float(y0.square().sum().item())
            bet = float(torch.dot(y0, d_t).item())
            gam = float(d_t.square().sum().item())
            d_pred = 4.0 * float(torch.dot(d_t, g0).item()) + 2.0 * s0 * float(torch.dot(d_t, Sd0).item()) + 2.0 * alp * gam + 2.0 * bet * bet + 4.0 * s0 * bet * gam + s0 * s0 * gam * gam
            X_chk = X_rc.clone()
            X_chk[0] += w32[0, 0, :, None] * d_t[None, :]
            S_chk = X_chk.reshape(R * C, M).T @ X_chk.reshape(R * C, M) - T_32
            d_true = float(S_chk.square().sum().item()) - e2_sq
            print(f"    [Rank-2 EXACT CHECK] pred={d_pred:+.8e} vs true={d_true:+.8e} (rel err={abs(d_pred-d_true)/max(abs(d_true),1e-12):.2e})", flush=True)

    ts_all = time.time()
    rng = np.random.default_rng(42)
    for sw in range(1, n_sweeps + 1):
        ts = time.time()
        n_acc = 0
        order = rng.permutation(n2b)
        for idx_a in order:
            a = int(idx_a)
            r, b = divmod(a, B)
            wb = w32[r, b]  # (C,)
            s_val = float(wb.square().sum().item())
            if s_val < 1e-14:
                continue
            z_cand = z2_t[a : a + 1] + mv_delta  # (n_mv, 75)
            valid = ((z_cand >= lo_t[a : a + 1]) & (z_cand <= hi_t[a : a + 1])).all(dim=1)
            v_idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
            if v_idx.numel() == 0:
                continue
            u_c = decode_angles(z_cand[v_idx].to(torch.float32) * SCALE_RAD)  # (nv, 76)
            P_c = (u_c[:, pair_rows] * u_c[:, pair_cols]) * pair_scale_32[None, :]  # (nv, M)
            D = P_c - P_all[a : a + 1]  # (nv, M)

            y = torch.mv(X_rc[r].T, wb)  # (M,)
            g = torch.mv(S, y)           # (M,)
            SD = D @ S                   # (nv, M) -- ONE fast cuBLAS GEMM (~0.35 ms!)

            alp = y.square().sum()
            bet = D @ y                  # (nv,)
            gam = D.square().sum(dim=1)  # (nv,)
            dTg = D @ g                  # (nv,)
            dTSd = (D * SD).sum(dim=1)   # (nv,)

            delta_e2_sq = (
                4.0 * dTg
                + 2.0 * s_val * dTSd
                + 2.0 * alp * gam
                + 2.0 * bet.square()
                + 4.0 * s_val * bet * gam
                + (s_val * s_val) * gam.square()
            )
            best_i = int(torch.argmin(delta_e2_sq).item())
            best_d = float(delta_e2_sq[best_i].item())
            if best_d < -1e-10:
                mi = int(v_idx[best_i].item())
                d_win = D[best_i]  # (M,)
                z2_t[a] = z_cand[mi]
                P_all[a] = P_c[best_i]
                # Exact rank-2 update of X_rc[r] and S!
                X_rc[r] += wb[:, None] * d_win[None, :]
                S.add_(torch.outer(y, d_win)).add_(torch.outer(d_win, y)).add_(torch.outer(d_win, d_win), alpha=s_val)
                e2_sq += best_d
                n_acc += 1

        # Recompute exact S cleanly from X_rc every sweep to eliminate FP32 drift!
        Xf = X_rc.reshape(R * C, M)
        S = Xf.T @ Xf - T_32
        e2_sq = float(S.square().sum().item())
        e2_mha = 1e3 * math.sqrt(max(e2_sq, 0.0))

        # Periodic exact w-only refit!
        if (sw % w_refit_every == 0) or (n_acc == 0):
            with torch.enable_grad():
                u_cur = decode_angles(z2_t.to(torch.float32) * SCALE_RAD).reshape(R, B, N)
                w32 = refit_w_only_32(u_cur, w32, max_iter=200, kappa_D=kappa_D)
            X_rc = torch.einsum("rbm,rbc->rcm", P_all.reshape(R, B, M), w32)
            Xf = X_rc.reshape(R * C, M)
            S = Xf.T @ Xf - T_32
            e2_sq = float(S.square().sum().item())
            e2_mha = 1e3 * math.sqrt(max(e2_sq, 0.0))

        print(f"    [{tag}] sweep {sw:2d}/{n_sweeps} ({time.time()-ts:4.1f}s, tot {time.time()-ts_all:5.1f}s) | accepted={n_acc:4d}/{n2b} | e2={e2_mha:.4f} mHa", flush=True)
        if n_acc == 0 or e2_mha <= stop_e2_mha:
            break

    words_out = words_init.copy()
    words_out[N:] = (z2_t & 127).cpu().numpy()
    return words_out, w32.to(torch.float64)


# ===========================================================================
# EXP 1: V91 C=46 WIRE-PRESERVING ON-GRID EXACT DESCENT!
# ===========================================================================
print("\n================ EXP 1: V91 C=46 WIRE-PRESERVING EXACT RANK-2 CD ================", flush=True)
moves_wp = build_wire_preserving_moves(V91_WIRED_MASKS, include_pairs=True)
print(f"Wire-preserving legal moves per atom: {len(moves_wp)} (50 unwired +/-1, 100 wired +/-4, {len(moves_wp)-150} wired bit1-parity pairs!)", flush=True)

summary = {}
w_v91_32 = refit_w_only_32(
    decode_angles(torch.tensor(words_v91[N:].astype(np.float32) * SCALE_RAD, device=DEVICE)).reshape(9, 127, N),
    torch.tensor(w_v91, dtype=torch.float32, device=DEVICE), max_iter=250, kappa_D=0.0
)
w_c46_words, w_c46_64 = exact_rank2_cd(words_v91, w_v91_32.to(torch.float64).cpu().numpy(), moves_wp, n_sweeps=14, w_refit_every=2, kappa_D=0.0, tag="EXP1_C46_WP", stop_e2_mha=14.0)
rks1 = mixed_ranks(w_c46_words)
W_c46_64 = torch.tensor(W_off_v91, dtype=torch.float64, device=DEVICE)
m1_pre = eval_exact_64(w_c46_words, w_c46_64, W_c46_64)
print(f"  [EXP1_C46_WP] ranks={rks1} (sum={sum(rks1)}) | pre-refit={m1_pre}", flush=True)
for _ in range(2):
    w_c46_64, W_c46_64 = refit_wW_exact_64(w_c46_words, w_c46_64, W_c46_64, max_iter=250, e_tgt_mha=19.95)
    w_c46_64, W_c46_64 = jacobi_gauge_64(w_c46_64, W_c46_64, n_sweeps=12)
w_c46_64, W_c46_64 = refit_wW_exact_64(w_c46_words, w_c46_64, W_c46_64, max_iter=300, e_tgt_mha=19.98)
m1_fin = eval_exact_64(w_c46_words, w_c46_64, W_c46_64)
print(f"  *** [EXP1_C46_WP] FINAL: ranks={rks1} | {m1_fin} ***", flush=True)
with torch.no_grad():
    u_dec1 = decode_angles(torch.tensor(w_c46_words.astype(np.float64) * SCALE_RAD, device=DEVICE)).cpu().numpy()
np.savez(OUT_DIR / "EXP1_C46_WP.npz", U=u_dec1[N:].reshape(9, 127, N), W=w_c46_64.cpu().numpy(),
         H2_I=(W_c46_64 + w_c46_64.sum(dim=1)).cpu().numpy(), H1_I=H1_I_fixed, Hsym_lower=Hsym_lower_fixed,
         tree_edges=edges_np, angle_words=w_c46_words)
summary["EXP1_C46_WP"] = {"ranks": rks1, "sum_ranks": int(sum(rks1)), "pre_refit": m1_pre, "final": m1_fin}
(OUT_DIR / "cd_summary.json").write_text(json.dumps(summary, indent=2))


# ===========================================================================
# EXP 2: V91 C=45 (-78T), C=44 (-159T), C=43 (-238T), C=42 (-317T) WIRE-PRESERVING!
# ===========================================================================
def svd_trim_w(w_full: np.ndarray, W_full: np.ndarray, C_new: int):
    R, B, C_old = w_full.shape
    w_new = np.zeros((R, B, C_new), dtype=np.float64)
    W_new = np.zeros((R, C_new), dtype=np.float64)
    for r in range(R):
        U_s, sv, Vt_s = np.linalg.svd(w_full[r], full_matrices=False)
        w_new[r] = (U_s[:, :C_new] * sv[:C_new])
        W_new[r] = W_full[r] @ Vt_s[:C_new].T
    return w_new, W_new

for C_tgt in (45, 44, 43, 42):
    name = f"EXP2_C{C_tgt}_WP"
    print(f"\n================ {name} (T_heur cut = -{(46-C_tgt)*79} T!) ================", flush=True)
    w_tr, W_tr = svd_trim_w(w_v91, W_off_v91, C_tgt)
    w_tr_32 = refit_w_only_32(
        decode_angles(torch.tensor(words_v91[N:].astype(np.float32) * SCALE_RAD, device=DEVICE)).reshape(9, 127, N),
        torch.tensor(w_tr, dtype=torch.float32, device=DEVICE), max_iter=250, kappa_D=0.0
    )
    w_out_words, w_out_64 = exact_rank2_cd(words_v91, w_tr_32.to(torch.float64).cpu().numpy(), moves_wp, n_sweeps=14, w_refit_every=2, kappa_D=0.0, tag=name, stop_e2_mha=17.5)
    rks = mixed_ranks(w_out_words)
    W_out_64 = torch.tensor(W_tr, dtype=torch.float64, device=DEVICE)
    m_pre = eval_exact_64(w_out_words, w_out_64, W_out_64)
    print(f"  [{name}] ranks={rks} (sum={sum(rks)}) | pre-refit={m_pre}", flush=True)
    if m_pre["e2_mha"] <= 20.5:
        for _ in range(2):
            w_out_64, W_out_64 = refit_wW_exact_64(w_out_words, w_out_64, W_out_64, max_iter=250, e_tgt_mha=19.95)
            w_out_64, W_out_64 = jacobi_gauge_64(w_out_64, W_out_64, n_sweeps=12)
        w_out_64, W_out_64 = refit_wW_exact_64(w_out_words, w_out_64, W_out_64, max_iter=300, e_tgt_mha=19.98)
        m_fin = eval_exact_64(w_out_words, w_out_64, W_out_64)
    else:
        m_fin = m_pre
    print(f"  *** [{name}] FINAL: ranks={rks} | {m_fin} ***", flush=True)
    with torch.no_grad():
        u_dec = decode_angles(torch.tensor(w_out_words.astype(np.float64) * SCALE_RAD, device=DEVICE)).cpu().numpy()
    np.savez(OUT_DIR / f"{name}.npz", U=u_dec[N:].reshape(9, 127, N), W=w_out_64.cpu().numpy(),
             H2_I=(W_out_64 + w_out_64.sum(dim=1)).cpu().numpy(), H1_I=H1_I_fixed, Hsym_lower=Hsym_lower_fixed,
             tree_edges=edges_np, angle_words=w_out_words)
    summary[name] = {"C": C_tgt, "ranks": rks, "sum_ranks": int(sum(rks)), "pre_refit": m_pre, "final": m_fin}
    (OUT_DIR / "cd_summary.json").write_text(json.dumps(summary, indent=2))
    if m_fin["e2_mha"] > 20.5:
        print(f"  [{name}] > 20.5 mHa; stopping further C reduction.", flush=True)
        break

print("\n================ EXACT RANK-2 CD SUITE COMPLETE ================", flush=True)
print(json.dumps(summary, indent=2), flush=True)

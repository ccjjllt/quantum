#!/usr/bin/env python3
"""Generate 3 self-contained Phase 8 Chemistry (dfthcsos) Kaggle CPU kernels + local unit tests:
- Lane 1 (jiyujia):    p8_v91_parity_leaf2root       — Step 0 parity calibration + GF(2)-coded Leaf-to-Root (C=45/46) with exact encode_givens_with_gauge & re_gauge_free_prefix
- Lane 2 (qingyu1232): p8_sortedtree_and_v91_warm   — Safe V91 warm delta-parity upgrade + Sorted-Tree Leaf-to-Root (C=45/46)
- Lane 4 (ccjjllt):    p8_sel10_h20_calib_and_v91_h8_polish — sel=10 H20 calibration + deep multi-seed h8 polish on V91 k=0,1,5,7,11
"""
from __future__ import annotations

import base64
import gzip
import io
import json
import math
import py_compile
import zipfile
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H8_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/h8_standalone_brot.py")
V91_SUB = Path("/Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_k8_33675/notebook_output/submission.zip")
V91_CONT_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/V91_cont.npz")


def b64_gz_file(p: Path) -> str:
    return base64.b64encode(gzip.compress(p.read_bytes(), compresslevel=9)).decode("ascii")


def b64_v91_cont_f24(p: Path) -> str:
    z = np.load(p, allow_pickle=False)
    def trunc_f24(arr):
        a = np.asarray(arr, dtype=np.float32).copy()
        a.view(np.uint32).__iand__(np.uint32(0xFFFFFF00))
        return a
    u_b = trunc_f24(z["U"]).tobytes()
    w_b = trunc_f24(z["W"]).tobytes()
    raw = np.array([z["U"].shape[0], z["U"].shape[1], z["U"].shape[2], z["W"].shape[2]], dtype=np.int32).tobytes() + u_b + w_b
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


with zipfile.ZipFile(V91_SUB) as zf:
    with zf.open("dfthcsos/submission.npz") as f:
        v91_z = np.load(io.BytesIO(f.read()), allow_pickle=False)
        V91_EDGES = np.asarray(v91_z["tree_edges"], dtype=np.int64).tolist()

B64_H8 = b64_gz_file(H8_PATH)
B64_V91_CONT = b64_v91_cont_f24(V91_CONT_PATH)


# ==============================================================================
# Pure Math + Gauge-Fixed Givens + GF(2) Parity Primitives (also unit-tested locally)
# ==============================================================================
PURE_MATH_BLOCK = r'''
GRID_TH = np.arange(128, dtype=np.float64) * (np.pi / 64.0)
GRID_CS = np.cos(GRID_TH)
GRID_SN = np.sin(GRID_TH)
GRID_B56 = (((np.arange(128) >> 5) ^ (np.arange(128) >> 6)) & 1).astype(np.int64)

# Nested invertible 5x5 GF(2) parity-check matrix H5:
# Row 0 (wt 5): [1, 1, 1, 1, 1] -> r=1 has covering radius 1!
# Row 1 (wt 3): [0, 1, 1, 0, 1] -> with h0 gives r=2 (3 cols 11, 2 cols 10)
# Row 2 (wt 2): [1, 0, 1, 0, 0] -> r=3 full rank 3
# Row 3 (wt 1): [0, 1, 0, 0, 0] -> r=4 full rank 4
# Row 4 (wt 1): [0, 0, 1, 0, 0] -> r=5 invertible identity-span!
H5_NESTED = np.array([
    [1, 1, 1, 1, 1],
    [0, 1, 1, 0, 1],
    [1, 0, 1, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0],
], dtype=np.int64)

# V91's empirical r=2 matrix (3 nonzero 2-bit columns -> covering radius 1 on all 3 nonzero syndromes):
H2_V91 = np.array([
    [1, 0, 1, 1, 0],
    [0, 1, 1, 0, 1],
], dtype=np.int64)

X5_ALL = np.array([[(m >> j) & 1 for j in range(5)] for m in range(32)], dtype=np.int64)  # (32, 5)


def build_L_gauge_rows(L_gauge: np.ndarray, A: int, N: int = 76) -> np.ndarray:
    """Expand L_gauge (5, 16) -> per-(row, col) parity array of shape (A, N-1)."""
    rows = np.arange(A, dtype=np.int64) & 15
    cols = np.arange(N - 1, dtype=np.int64) % 5
    return L_gauge[cols[None, :], rows[:, None]].astype(np.int64)


def encode_givens_with_gauge(u_mat: np.ndarray, edges: np.ndarray, L_gauge_rows: np.ndarray) -> np.ndarray:
    """Exact backward Givens encoding into theta_over_pi in [0, 2) such that EVERY angle
    satisfies b56(theta) == L_gauge_rows[row, idx], preserving u_i u_i^T to ~1e-15!"""
    A, N = u_mat.shape
    v = np.array(u_mat, dtype=np.float64, copy=True)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-15)
    th = np.zeros((A, N - 1), dtype=np.float64)
    for idx in range(len(edges) - 1, -1, -1):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        xp, xc = v[:, p].copy(), v[:, c].copy()
        t0 = np.mod(np.arctan2(xc, xp), 2.0 * np.pi) / np.pi  # [0, 2)
        b56_cur = ((t0 >= 0.5) & (t0 < 1.5)).astype(np.int64)
        flip = (b56_cur != L_gauge_rows[:, idx])
        t_use = np.where(flip, np.mod(t0 + 1.0, 2.0), t0)
        r = np.hypot(xp, xc)
        v[:, p] = np.where(flip, -r, r)
        v[:, c] = 0.0
        th[:, idx] = t_use
    return th


def re_gauge_free_prefix(theta_over_pi: np.ndarray, k_end: int, edges: np.ndarray, L_gauge_rows: np.ndarray, N: int = 76) -> np.ndarray:
    """Re-gauge ONLY free prefix edges 0 .. k_end-1 (leaving frozen suffix k_end .. N-2 UNTOUCHED!)
    so every free angle returns to its exact L_gauge half-circle, preserving full u u^T to ~1e-15."""
    if k_end <= 0:
        return theta_over_pi.copy()
    orig_shape = theta_over_pi.shape[:-1]
    th = theta_over_pi.reshape(-1, N - 1).copy()
    A = th.shape[0]
    v_mid = np.zeros((A, N), dtype=np.float64)
    v_mid[:, 0] = 1.0
    for idx in range(k_end):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        vp = v_mid[:, p].copy()
        ang = th[:, idx] * np.pi
        v_mid[:, p] = vp * np.cos(ang)
        v_mid[:, c] = vp * np.sin(ang)
    for idx in range(k_end - 1, -1, -1):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        xp, xc = v_mid[:, p].copy(), v_mid[:, c].copy()
        t0 = np.mod(np.arctan2(xc, xp), 2.0 * np.pi) / np.pi
        b56_cur = ((t0 >= 0.5) & (t0 < 1.5)).astype(np.int64)
        flip = (b56_cur != L_gauge_rows[:, idx])
        th[:, idx] = np.where(flip, np.mod(t0 + 1.0, 2.0), t0)
        r = np.hypot(xp, xc)
        v_mid[:, p] = np.where(flip, -r, r)
        v_mid[:, c] = 0.0
    return th.reshape(*orig_shape, N - 1)


def gf2_rank_np(M: np.ndarray) -> int:
    M = M.copy().astype(np.uint8)
    r, c = M.shape
    rk = 0
    for col in range(c):
        piv = -1
        for i in range(rk, r):
            if M[i, col]:
                piv = i
                break
        if piv == -1:
            continue
        if piv != rk:
            M[[rk, piv]] = M[[piv, rk]]
        for i in range(r):
            if i != rk and M[i, col]:
                M[i] ^= M[rk]
        rk += 1
    return rk


def batch_plane_rank(aw: np.ndarray, k: int) -> int:
    """Exact mixed GF(2) plane rank over 35 bit-planes across all A rows (center = (row & ~15, row & 15)).
    Uses full 76x16 + partial tail bank rows aligned by row & 15."""
    A = aw.shape[0]
    prev = np.zeros((A, 5), dtype=np.int64) if k == 0 else aw[:, 5 * (k - 1):5 * k]
    cur = aw[:, 5 * k:5 * k + 5]
    delta = cur ^ prev
    H = (A + 15) // 16
    planes = []
    # Build padded 16*H view masking unused tail >= A to double-centered 0
    for j in range(5):
        for b in range(7):
            arr = np.zeros(16 * H, dtype=np.uint8)
            arr[:A] = ((delta[:, j] >> b) & 1).astype(np.uint8)
            M = arr.reshape(H, 16)
            # For partial tail bank h=H-1, only compare columns l < (A & 15) if partial!
            Mm = M ^ M[:, 0:1] ^ M[0:1, :] ^ M[0:1, 0:1]
            if A & 15:
                Mm[-1, A & 15:] = 0
            planes.append(Mm.ravel())
    return gf2_rank_np(np.array(planes, dtype=np.uint8))


def _solve_BL_for_syn_cost(cost_syn: np.ndarray, r_bits: int, n_restarts: int = 16, seed: int = 0) -> np.ndarray:
    """Given cost_syn[a, s] of shape (A, 2^r), find B[0..H-1], L[0..15] minimizing sum_a cost_syn[a, B[h]^L[l]].
    Returns target syndrome syn[a] = B[a>>4] ^ L[a&15] of shape (A,)."""
    A, ns = cost_syn.shape
    H = (A + 15) // 16
    lows = np.arange(A, dtype=np.int64) & 15
    banks = np.arange(A, dtype=np.int64) >> 4
    rng = np.random.default_rng(seed)
    best_B, best_L, best_cost = None, None, float("inf")
    B_best_cols = [np.arange(16 * h, min(A, 16 * (h + 1))) for h in range(H)]
    L_rows = [np.arange(l, A, 16) for l in range(16)]
    for rst in range(n_restarts):
        if rst == 0:
            B = np.zeros(H, dtype=np.int64)
            L = np.zeros(16, dtype=np.int64)
        else:
            B = rng.integers(0, ns, size=H, dtype=np.int64)
            L = rng.integers(0, ns, size=16, dtype=np.int64)
        for _ in range(10):
            B_old = B.copy()
            for h in range(H):
                rh = B_best_cols[h]
                Ls = L[lows[rh]]
                # cost_syn[rh][:, bv ^ Ls]
                c_h = np.array([float(np.sum(cost_syn[rh, bv ^ Ls])) for bv in range(ns)], dtype=np.float64)
                B[h] = int(np.argmin(c_h))
            for l in range(16):
                rl = L_rows[l]
                Bs = B[banks[rl]]
                c_l = np.array([float(np.sum(cost_syn[rl, Bs ^ lv])) for lv in range(ns)], dtype=np.float64)
                L[l] = int(np.argmin(c_l))
            if np.array_equal(B, B_old):
                # Do one more check on L convergence (L updated right before check)
                pass
        syn = B[banks] ^ L[lows]
        tot = float(np.sum(cost_syn[np.arange(A), syn]))
        if tot < best_cost:
            best_cost = tot
            best_B, best_L = B.copy(), L.copy()
    return best_B[banks] ^ best_L[lows]


def snap_parity_batch(
    theta_5: np.ndarray,
    prev_5: np.ndarray,
    weight_5: np.ndarray,
    L_gauge_5: np.ndarray,
    r0: int,
    r1: int,
    r2: int = 0,
    mode: str = "cur",
    H_mat_r2: np.ndarray | None = None,
    n_restarts: int = 16,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Snap a 5-angle batch (A, 5) satisfying:
      - Exact b56 == L_gauge_5 on every (a, j)
      - GF(2) parity checks on bit 0 (r0 checks), bit 1 (r1 checks), bit 2 (r2 checks)
        either in mode='cur' (cur & bit_mask) or mode='delta' ((cur ^ prev) & bit_mask).
    Returns (snapped_5 (A, 5), total_weighted_cost)."""
    A = theta_5.shape[0]
    assert theta_5.shape == (A, 5) and L_gauge_5.shape == (A, 5)
    out = np.zeros((A, 5), dtype=np.int64)
    # Build allowed mask per bit b in {0, 1, 2}: fixed_mask[a, j] in 0..7, fixed_val[a, j] in 0..7
    fixed_mask = np.zeros((A, 5), dtype=np.int64)
    fixed_val = np.zeros((A, 5), dtype=np.int64)
    grid_b56 = GRID_B56  # (128,)

    for b_idx, r_b in ((0, r0), (1, r1), (2, r2)):
        if r_b <= 0:
            continue
        if r_b == 2 and H_mat_r2 is not None:
            Hm = H_mat_r2
        else:
            Hm = H5_NESTED[:r_b]  # (r_b, 5)
        ns = 1 << r_b
        # Precompute best word cost for each (a, j) given bit b_idx == bit_val (0 or 1), compatible with fixed_mask/fixed_val & L_gauge_5
        cost_b = np.full((A, 5, 2), np.inf, dtype=np.float64)
        for j in range(5):
            # enumerate distinct (fm, fv) pairs present in fixed_mask[:, j], fixed_val[:, j]
            cur_fm = 1 << b_idx  # we test adding bit b_idx
            for bh in (0, 1):
                rows_bh = np.flatnonzero(L_gauge_5[:, j] == bh)
                if not rows_bh.size:
                    continue
                fm_j = fixed_mask[rows_bh, j]
                fv_j = fixed_val[rows_bh, j]
                keys = fm_j * 8 + fv_j
                for key in np.unique(keys):
                    sub = rows_bh[keys == key]
                    fm0 = int(key // 8)
                    fv0 = int(key % 8)
                    for bv in (0, 1):
                        mask_tot = fm0 | cur_fm
                        val_tot = fv0 | (bv << b_idx)
                        pool = np.flatnonzero(((np.arange(128) & mask_tot) == val_tot) & (grid_b56 == bh))
                        if not pool.size:
                            continue
                        d = 2.0 * (1.0 - np.cos(theta_5[sub, j:j+1] - GRID_TH[pool][None, :]))
                        cost_b[sub, j, bv] = weight_5[sub, j] * np.min(d, axis=1)

        # Evaluate all 32 vectors x in F2^5, convert to delta if mode='delta'
        prev_b = ((prev_5 >> b_idx) & 1) if mode == "delta" else np.zeros((A, 5), dtype=np.int64)
        # cur_x[a, x_id, j] = prev_b[a, j] ^ X5_ALL[x_id, j]
        # Accumulate cost for each (a, x_id in 0..31)
        x_costs = np.zeros((A, 32), dtype=np.float64)
        for j in range(5):
            xj = X5_ALL[:, j][None, :] ^ prev_b[:, j:j+1]  # (A, 32)
            # cost_b[a, j, xj]
            x_costs += np.take_along_axis(cost_b[:, j, :], xj, axis=1)

        # Syndrome of each x_id under Hm: syn_of_x = (X5_ALL @ Hm.T) & 1 -> convert to int 0..ns-1
        syn_bits = (X5_ALL @ Hm.T) & 1  # (32, r_b)
        syn_of_x = np.sum(syn_bits * (1 << np.arange(r_b))[None, :], axis=1)  # (32,)

        cost_syn = np.full((A, ns), np.inf, dtype=np.float64)
        best_x_for_syn = np.zeros((A, ns), dtype=np.int64)
        for s_val in range(ns):
            xs = np.flatnonzero(syn_of_x == s_val)
            sub_c = x_costs[:, xs]  # (A, len(xs))
            bi = np.argmin(sub_c, axis=1)
            cost_syn[:, s_val] = sub_c[np.arange(A), bi]
            best_x_for_syn[:, s_val] = xs[bi]

        chosen_syn = _solve_BL_for_syn_cost(cost_syn, r_b, n_restarts=n_restarts, seed=seed + 17 * b_idx)
        chosen_x = best_x_for_syn[np.arange(A), chosen_syn]  # (A,)
        chosen_bits = X5_ALL[chosen_x] ^ prev_b  # (A, 5)
        fixed_mask |= (1 << b_idx)
        fixed_val |= (chosen_bits << b_idx)

    # Final exact snap within (fixed_mask, fixed_val, L_gauge_5)
    tot_cost = 0.0
    for j in range(5):
        for bh in (0, 1):
            rows_bh = np.flatnonzero(L_gauge_5[:, j] == bh)
            if not rows_bh.size:
                continue
            keys = fixed_mask[rows_bh, j] * 8 + fixed_val[rows_bh, j]
            for key in np.unique(keys):
                sub = rows_bh[keys == key]
                fm0, fv0 = int(key // 8), int(key % 8)
                pool = np.flatnonzero(((np.arange(128) & fm0) == fv0) & (grid_b56 == bh))
                d = 2.0 * (1.0 - np.cos(theta_5[sub, j:j+1] - GRID_TH[pool][None, :]))
                bi = np.argmin(d, axis=1)
                out[sub, j] = pool[bi]
                tot_cost += float(np.sum(weight_5[sub, j] * d[np.arange(sub.size), bi]))
    return out, tot_cost


def check_parity_property(aw: np.ndarray, k: int, r0: int, r1: int, r2: int) -> tuple[bool, int]:
    rk = batch_plane_rank(aw, k)
    return rk <= 30 - r0 - r1 - r2, rk
'''

# Run quick local unit test (< 1s) BEFORE generating scripts!
_ns: dict = {"np": np}
exec(PURE_MATH_BLOCK, _ns)

def _run_local_unit_tests():
    # 1. Verify det(H5_NESTED) mod 2 == 1
    H5 = _ns["H5_NESTED"]
    assert _ns["gf2_rank_np"](H5) == 5, "H5_NESTED is not full rank 5!"

    # 2. Verify encode_givens_with_gauge & re_gauge_free_prefix on synthetic u_mat & V91 edges
    edges = np.asarray(V91_EDGES, dtype=np.int64)
    rng = np.random.default_rng(12345)
    A, N = 1219, 76
    u_test = rng.normal(size=(A, N))
    u_test /= np.linalg.norm(u_test, axis=1, keepdims=True)
    L_g = np.stack([((np.arange(16, dtype=np.int64) & m) == m).astype(np.int64) for m in (3, 5, 6, 9, 10)], axis=0)
    L_rows = _ns["build_L_gauge_rows"](L_g, A, N)

    th = _ns["encode_givens_with_gauge"](u_test, edges, L_rows)
    # Check b56 == L_rows on ALL entries
    b56_th = ((th >= 0.5) & (th < 1.5)).astype(np.int64)
    assert np.array_equal(b56_th, L_rows), "encode_givens_with_gauge b56 mismatch!"

    # Forward reconstruct u
    def rec_u(th_arr):
        v = np.zeros((th_arr.shape[0], N), dtype=np.float64)
        v[:, 0] = 1.0
        for idx, (p, c) in enumerate(edges):
            vp = v[:, p].copy()
            ang = th_arr[:, idx] * np.pi
            v[:, p] = vp * np.cos(ang)
            v[:, c] = vp * np.sin(ang)
        return v

    u_rec = rec_u(th)
    max_proj_err = float(np.max(np.abs(np.einsum("ai,aj->aij", u_test, u_test) - np.einsum("ai,aj->aij", u_rec, u_rec))))
    assert max_proj_err < 1e-13, f"encode_givens_with_gauge proj err {max_proj_err}"

    # 3. Verify re_gauge_free_prefix preserves suffix bit-identically and u u^T to < 1e-13
    th_pert = th.copy()
    th_pert[:, :50] += rng.normal(scale=0.35, size=(A, 50))
    th_pert[:, 50:] = np.round(th_pert[:, 50:] * 64.0) / 64.0  # snapped suffix (already has b56 == L_rows on suffix if aligned)
    u_before = rec_u(th_pert)
    th_rg = _ns["re_gauge_free_prefix"](th_pert, 50, edges, L_rows, N)
    assert np.array_equal(th_rg[:, 50:], th_pert[:, 50:]), "re_gauge_free_prefix altered suffix!"
    b56_pref = ((th_rg[:, :50] >= 0.5) & (th_rg[:, :50] < 1.5)).astype(np.int64)
    assert np.array_equal(b56_pref, L_rows[:, :50]), "re_gauge_free_prefix failed b56!"
    u_after = rec_u(th_rg)
    max_rg_err = float(np.max(np.abs(np.einsum("ai,aj->aij", u_before, u_before) - np.einsum("ai,aj->aij", u_after, u_after))))
    assert max_rg_err < 1e-13, f"re_gauge_free_prefix proj err {max_rg_err}"

    # 4. Verify snap_parity_batch & monotonic cur->delta rank property on A=1219 (tail bank h=76)!
    aw = np.zeros((A, 75), dtype=np.int64)
    # Test k=14 with (5,3,1) and k=13 with (5,2,0) in cur mode -> delta_14 must have rank <= 30 - 5 - 2 - 0 = 23!
    aw[:, 5*14:5*15], _ = _ns["snap_parity_batch"](th[:, 70:75]*math.pi, np.zeros((A, 5), dtype=np.int64), np.ones((A, 5)), L_rows[:, 70:75], 5, 3, 1, mode="cur")
    aw[:, 5*13:5*14], _ = _ns["snap_parity_batch"](th[:, 65:70]*math.pi, np.zeros((A, 5), dtype=np.int64), np.ones((A, 5)), L_rows[:, 65:70], 5, 2, 0, mode="cur")
    ok14, rk14 = _ns["check_parity_property"](aw, 14, 5, 2, 0)
    assert ok14 and rk14 <= 23, f"snap_parity_batch delta rank check failed: ok={ok14}, rk={rk14}"

    # Verify max snap angular jump with L_gauge-aligned theta never exceeds 2 steps when s<=1!
    aw0, _ = _ns["snap_parity_batch"](th[:, 70:75]*math.pi, np.zeros((A, 5), dtype=np.int64), np.ones((A, 5)), L_rows[:, 70:75], 0, 0, 0, mode="cur")
    d_ang = np.abs(np.sin(th[:, 70:75]*math.pi - aw0*(math.pi/64.0)))
    assert float(np.max(d_ang)) <= math.sin(math.pi/64.0) + 1e-12, f"Max angle jump too large: {float(np.max(d_ang))}"
    print(f"[LOCAL UNIT TESTS PASS] proj_err={max_proj_err:.2e}, rg_err={max_rg_err:.2e}, delta14_rk={rk14}<=23, max_sin_jump={float(np.max(d_ang)):.5f}")


_run_local_unit_tests()


# ==============================================================================
# Shared Kaggle Kernel Header & Common Chemistry / Compiler Routines
# ==============================================================================
COMMON_HEADER = r'''#!/usr/bin/env python3
"""Phase 8 Chemistry (dfthcsos) Gauge-Fixed GF(2) Linear Parity Coding."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import base64
import glob
import gzip
import hashlib
import heapq
import io
import json
import math
import subprocess
import sys
import time
import zipfile
import zlib
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)

OUT = Path("/kaggle/working")
V91_EDGES_LIST = __V91_EDGES__
EDGES_NP = np.asarray(V91_EDGES_LIST, dtype=np.int64)
EDGES_TUP = [(int(p), int(c)) for p, c in EDGES_NP]
B64_H8 = "__B64_H8__"
AARON_SHA = "8ad8ecbd7ce0f61abeaaae849d93c7ce86a9a7ac509bf2d6f2321f3eca1a5d01"
''' + PURE_MATH_BLOCK + r'''

def _find_comp() -> Path:
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation"),
    ):
        if (p / "verifiers" / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    assert hits, "Cannot find competition files in /kaggle/input"
    return Path(hits[0]).parent.parent.parent


def _find_aaron_bundle() -> Path:
    for h in sorted(glob.glob("/kaggle/input/**/submission_zip.bin", recursive=True)):
        p = Path(h)
        if p.stat().st_size == 78043054:
            if hashlib.sha256(p.read_bytes()).hexdigest() == AARON_SHA:
                return p
    raise FileNotFoundError("aaronflouro/vqcc-33-62172-bundle submission_zip.bin not found")


COMP = _find_comp()
sys.path[:0] = [str(COMP / "kickmix"), str(COMP / "verifiers"), str(OUT)]
import kickmix as km
assert hasattr(km, "Circuit"), f"Wrong kickmix: {km.__file__}"

from dfthcsos.scoreinfra import circuits as df_circ, dfthc_math, reference


def svec_atoms(u: np.ndarray, tril_r: np.ndarray, tril_c: np.ndarray, mult: np.ndarray) -> np.ndarray:
    return (u[..., tril_r] * u[..., tril_c]) * mult


def build_problem() -> dict:
    t0 = time.time()
    ref = reference.load_reference(reference.check_fcidump())
    shifts = reference.load_fixed_shifts()
    N = int(ref["orbitals"])
    S = np.asarray(dfthc_math.symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
    oei = np.asarray(ref["oei"], dtype=np.float64)
    tei = np.asarray(ref["tei"], dtype=np.float64)
    h1_thc = oei - 0.5 * np.einsum("prrq->pq", tei)
    H1_base = h1_thc - 0.5 * int(ref["electrons"]) * S + beta_1 * np.eye(N)

    tril_r, tril_c = np.tril_indices(N)
    mult = np.where(tril_r == tril_c, 1.0, math.sqrt(2.0))
    diag = np.arange(N)
    T_eff = tei.copy()
    T_eff[:, :, diag, diag] += 0.5 * S[:, :, None]
    T_eff[diag, diag, :, :] += 0.5 * S[None, :, :]
    T_mat = T_eff[tril_r[:, None], tril_c[:, None], tril_r[None, :], tril_c[None, :]] * (mult[:, None] * mult[None, :])
    T_mat = 0.5 * (T_mat + T_mat.T)
    del T_eff

    evals, evecs = np.linalg.eigh(T_mat)
    pos_idx = np.flatnonzero(evals > 0.0)[::-1]
    V_full = evecs[:, pos_idx] * np.sqrt(evals[pos_idx])[None, :]
    V950_64 = V_full[:, :950].astype(np.float64)
    T950_sq = float(np.sum(evals[pos_idx[:950]] ** 2))
    print(
        f"Loaded FeMoCo & eigh(T_mat) in {time.time()-t0:.2f}s | T950_psd={math.sqrt(max(0, np.sum(evals**2)-T950_sq))*1000:.3f} mHa",
        flush=True,
    )
    return dict(
        N=N, ref=ref, shifts=shifts, S=S, beta_1=beta_1, h1_thc=h1_thc, H1_base=H1_base,
        tril_r=tril_r, tril_c=tril_c, mult=mult, T_mat=T_mat,
        V950_64=V950_64, T950_sq=T950_sq,
        T_norm_sq=float(np.sum(T_mat * T_mat)),
    )


def unpack_v91_from_aaron(work_dir: Path) -> dict:
    bp = _find_aaron_bundle()
    fam = work_dir / "v91_ref_dfthcsos"
    fam.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bp, "r") as zf:
        for k in range(15):
            (fam / f"angle_k_{k}.kmb").write_bytes(zf.read(f"dfthcsos/angle_k_{k}.kmb"))
        (fam / "submission.npz").write_bytes(zf.read("dfthcsos/submission.npz"))
    with np.load(fam / "submission.npz", allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    circs = df_circ.load_circuits(fam, format="kmb")
    actual_w, _, tof = df_circ.recover_words_from_circuits(
        circs, num_vectors=arrays["angle_words"].shape[0], num_angles=arrays["angle_words"].shape[1],
        shots_per_address=16, seed=1,
    )
    arrays["angle_words"] = actual_w.astype(np.int64)
    edges = np.asarray(arrays["tree_edges"], dtype=np.int64)
    L_gauge = np.zeros((5, 16), dtype=np.int64)
    for j in range(5):
        for l in range(16):
            vals = ((actual_w[l::16, j] >> 5) ^ (actual_w[l::16, j] >> 6)) & 1
            assert np.all(vals == vals[0]), f"Non-constant L_gauge at j={j}, l={l}"
            L_gauge[j, l] = int(vals[0])
    print(f"[V91 Unpack] actual_w={actual_w.shape}, aaron_tof={tof:.1f}, L_gauge ok", flush=True)
    return dict(fam_dir=fam, arrays=arrays, actual_w=actual_w, edges=edges, L_gauge=L_gauge)


def reconstruct_u_torch(theta_over_pi: torch.Tensor, edges_list: list[tuple[int, int]], N: int) -> torch.Tensor:
    R, B, _ = theta_over_pi.shape
    th = theta_over_pi.reshape(R * B, N - 1) * math.pi
    cols: list[torch.Tensor | None] = [None] * N
    cols[0] = torch.ones((R * B,), dtype=torch.float64)
    for j, (p, c) in enumerate(edges_list):
        vp = cols[p]
        assert vp is not None and cols[c] is None
        ang = th[:, j]
        cols[p] = vp * torch.cos(ang)
        cols[c] = vp * torch.sin(ang)
    return torch.stack([t for t in cols], dim=-1).reshape(R, B, N)


def branch_mass_np(theta_over_pi: np.ndarray, edges_list: list[tuple[int, int]], N: int) -> np.ndarray:
    orig_shape = theta_over_pi.shape[:-1]
    th = theta_over_pi.reshape(-1, N - 1) * np.pi
    K = th.shape[0]
    v = np.zeros((K, N), dtype=np.float64)
    v[:, 0] = 1.0
    mass = np.zeros((K, N - 1), dtype=np.float64)
    for j, (p, c) in enumerate(edges_list):
        vp = v[:, p].copy()
        mass[:, j] = vp * vp
        ang = th[:, j]
        v[:, p] = vp * np.cos(ang)
        v[:, c] = vp * np.sin(ang)
    return mass.reshape(*orig_shape, N - 1)


def procrustes_align_w(P_r: np.ndarray, w_new: np.ndarray, X_old: np.ndarray) -> np.ndarray:
    X_new = w_new.T @ P_r
    U_o, _, Vt_o = np.linalg.svd(X_new @ X_old.T, full_matrices=False)
    return w_new @ (U_o @ Vt_o)


def px_fit_group(P_r: np.ndarray, D_r: np.ndarray, C: int, ridge: float = 1e-6, X_old: np.ndarray | None = None):
    U_p, s_p, Vt_p = np.linalg.svd(P_r.T, full_matrices=False)
    tol = max(1e-10, 1e-8 * float(s_p[0]))
    rk = int(np.sum(s_p > tol))
    Q_r = U_p[:, :rk]
    G_r = 0.5 * ((Q_r.T @ D_r @ Q_r) + (Q_r.T @ D_r @ Q_r).T)
    ev, ec = np.linalg.eigh(G_r)
    top_idx = np.argsort(ev)[::-1][:C]
    ev_top = np.maximum(ev[top_idx], 0.0)
    M_tgt = ec[:, top_idx] * np.sqrt(ev_top)[None, :]
    if rk < C:
        M_tgt = np.pad(M_tgt, ((0, 0), (0, C - rk)))
    s_sub = s_p[:rk]
    scale = s_sub / (s_sub * s_sub + (ridge * float(s_p[0])) ** 2)
    w_r = (Vt_p[:rk, :].T * scale[None, :]) @ M_tgt
    if X_old is not None:
        w_r = procrustes_align_w(P_r, w_r, X_old)
    return w_r, w_r.T @ P_r


def varpro_sweeps(u: np.ndarray, w: np.ndarray, prob: dict, C: int, n_sweeps: int = 6) -> np.ndarray:
    R = u.shape[0]
    w = w.copy()
    P = svec_atoms(u, prob["tril_r"], prob["tril_c"], prob["mult"])
    X_list = [w[r].T @ P[r] for r in range(R)]
    for _ in range(n_sweeps):
        for r in range(R):
            other = np.concatenate([X_list[s] for s in range(R) if s != r], axis=0)
            D_r = prob["T_mat"] - other.T @ other
            w[r], X_list[r] = px_fit_group(P[r], D_r, C, X_old=X_list[r])
    return w


def eval_2b_fast(prob: dict, u: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    R = u.shape[0]
    P = svec_atoms(u, prob["tril_r"], prob["tril_c"], prob["mult"])
    Xf = np.concatenate([w[r].T @ P[r] for r in range(R)], axis=0)
    G = Xf @ Xf.T
    TY = Xf @ prob["T_mat"]
    e2_sq = float(np.sum(G * G) - 2.0 * np.sum(Xf * TY) + prob["T_norm_sq"])
    return math.sqrt(max(0.0, e2_sq)) * 1000.0, 0.25 * float(np.sum(np.sum(np.abs(w), axis=1) ** 2))


def eval_exact(prob: dict, u: np.ndarray, w: np.ndarray, W_nat: np.ndarray, u1b: np.ndarray | None = None) -> dict:
    lh2 = dfthc_math.lambda_h2(w, W_nat)
    X_rc = dfthc_math.reconstruct_x(u, w)
    X_rc = np.tril(X_rc) + np.swapaxes(np.tril(X_rc, k=-1), -1, -2)
    h1p = dfthc_math.build_h1_prime(prob["h1_thc"], prob["S"], prob["beta_1"], int(prob["ref"]["electrons"]), W_nat, X_rc)
    _, evecs_h1 = np.linalg.eigh(h1p)
    u1b_use = evecs_h1.T if u1b is None else u1b
    u_all = np.vstack([u1b_use, u.reshape(-1, prob["N"])])
    res_vec = dfthc_math.evaluate_dfthc_vectors(
        u_all, w, W_nat, prob["S"], prob["beta_1"], prob["ref"], energy_upper=float(reference.UPPER_ENERGY)
    )
    return dict(
        e1_mha=float(res_vec["error_1"]) * 1000.0,
        e2_mha=float(res_vec["error_2"]) * 1000.0,
        lam_h2=float(lh2),
        Lambda=float(res_vec["Lambda"]),
        E_gap=float(res_vec["E_gap"]),
        lam_eff=float(res_vec["lambda_eff"]),
        gap_in_domain=bool(res_vec["gap_in_domain"]),
    )


def jacobi_oc_crush(w: np.ndarray, W_nat: np.ndarray, n_sweeps: int = 8) -> tuple[np.ndarray, np.ndarray]:
    w, W_nat = w.copy(), W_nat.copy()
    R, _, C = w.shape
    thetas = np.linspace(-0.25 * np.pi, 0.25 * np.pi, 65)
    cs, sn = np.cos(thetas)[None, :], np.sin(thetas)[None, :]
    pairs = list(combinations(range(C), 2))
    for r in range(R):
        wr = w[r]
        wBr = W_nat[r] + wr.sum(axis=0)
        for _ in range(n_sweeps):
            imp = False
            for i, j in pairs:
                wi, wj = wr[:, i:i+1], wr[:, j:j+1]
                Bi, Bj = wBr[i], wBr[j]
                sc = (np.sum(np.abs(wi * cs + wj * sn), axis=0) + np.abs(Bi * cs[0] + Bj * sn[0])) ** 2 + (
                    np.sum(np.abs(-wi * sn + wj * cs), axis=0) + np.abs(-Bi * sn[0] + Bj * cs[0])
                ) ** 2
                k = int(np.argmin(sc))
                old = (np.sum(np.abs(wr[:, i])) + abs(Bi)) ** 2 + (np.sum(np.abs(wr[:, j])) + abs(Bj)) ** 2
                if float(sc[k]) < old - 1e-12:
                    c0, s0 = float(cs[0, k]), float(sn[0, k])
                    wi0, wj0 = wr[:, i].copy(), wr[:, j].copy()
                    wr[:, i], wr[:, j] = wi0 * c0 + wj0 * s0, -wi0 * s0 + wj0 * c0
                    W_nat[r, i], W_nat[r, j] = W_nat[r, i] * c0 + W_nat[r, j] * s0, -W_nat[r, i] * s0 + W_nat[r, j] * c0
                    wBr = W_nat[r] + wr.sum(axis=0)
                    imp = True
            if not imp:
                break
        w[r] = wr
    return w, W_nat


def solve_W_nat(u: np.ndarray, w: np.ndarray, prob: dict, W_init: np.ndarray | None = None) -> np.ndarray:
    R, _, C = w.shape
    X_rc = dfthc_math.reconstruct_x(u, w)
    X_rc = np.tril(X_rc) + np.swapaxes(np.tril(X_rc, k=-1), -1, -2)
    X_flat = X_rc.reshape(-1, prob["N"] * prob["N"])
    if W_init is None:
        W_ls, *_ = np.linalg.lstsq(X_flat.T, prob["H1_base"].ravel(), rcond=1e-4)
        W0 = W_ls.reshape(R, C)
    else:
        W0 = W_init.copy()

    H1_b_t = torch.from_numpy(prob["H1_base"]).to(torch.float64)
    X_t = torch.from_numpy(X_rc).to(torch.float64)
    w_sum_t = torch.from_numpy(w.sum(axis=1)).to(torch.float64)
    w_l1_t = torch.from_numpy(np.linalg.norm(w, ord=1, axis=1)).to(torch.float64)
    ecore = float(prob["ref"]["ecore"])
    nelec = int(prob["ref"]["electrons"])
    beta_1 = float(prob["beta_1"])
    eup = float(reference.UPPER_ENERGY)

    W_p = torch.nn.Parameter(torch.from_numpy(W0.copy()).to(torch.float64))
    opt = torch.optim.LBFGS([W_p], lr=1.0, max_iter=200, history_size=40, line_search_fn="strong_wolfe")

    def clos():
        opt.zero_grad()
        h1p = H1_b_t - torch.einsum("rc,rcpq->pq", W_p, X_t)
        ev = torch.linalg.eigvalsh(h1p)
        lam1 = torch.sum(torch.sqrt(ev * ev + 1e-12))
        wB = W_p + w_sum_t
        lam2 = 0.25 * torch.sum((w_l1_t + torch.sqrt(wB * wB + 1e-12)) ** 2)
        Lam = lam1 + lam2
        e_sos = ecore - nelec * beta_1 - (lam1 - torch.sum(ev)) - 0.5 * torch.sum(W_p * W_p)
        e_gap = eup - e_sos
        lam_eff = torch.sqrt(torch.clamp(e_gap * (2.0 * Lam - e_gap), min=1e-6))
        pen = 5000.0 * torch.relu(3.91495 - e_gap) ** 2 + 100.0 * torch.relu(e_gap - 4.15) ** 2
        loss = lam_eff + pen
        loss.backward()
        return loss

    opt.step(clos)
    return W_p.detach().numpy().astype(np.float64)


VALID_NEIGHBORS: dict[tuple[int, int, int], list[int]] = {}
for _w0 in range(128):
    for _lb in (0, 1, 2, 3, 4):
        _mask = (1 << _lb) - 1
        _rem = _w0 & _mask
        for _b56 in (0, 1):
            pool = [w for w in range(128) if (w & _mask) == _rem and GRID_B56[w] == _b56 and w != _w0]
            dists = [(1.0 - math.cos((w - _w0) * math.pi / 64.0), w) for w in pool]
            dists.sort()
            VALID_NEIGHBORS[(_w0, _lb, _b56)] = [w for _, w in dists[:4]]


def _rank2_cands_for_row(w_row: np.ndarray, low_a: int, N: int, L_gauge: np.ndarray, lb_slots: list[int],
                         r0_slots: list[int], r1_slots: list[int], r2_slots: list[int]) -> np.ndarray:
    """Single-angle free moves on bits >= lb AND zero-syndrome paired flips on highest parity-checked bit."""
    cands = []
    # 1) Single-angle moves preserving all bits < lb and b56
    for j in range(N - 1):
        w0 = int(w_row[j])
        lb = lb_slots[j // 5]
        b56 = int(L_gauge[j % 5, low_a])
        for cw in VALID_NEIGHBORS[(w0, lb, b56)]:
            r = w_row.copy()
            r[j] = cw
            cands.append(r)
    # 2) Same-batch paired bit flips preserving GF(2) parity checks!
    for k in range(15):
        # Which bit is highest parity-checked (allow flipping bits in (b_check) iff H_sub col agrees on j1 & j2 and no deeper bit conflict)
        # Only flip on a pair (j1, j2) where bit b on j1 and j2 have identical H_b column!
        # Even stronger: only when r_b <= 2 (so pairs with identical H_b column exist!)
        for b_chk, r_list in ((0, r0_slots), (1, r1_slots), (2, r2_slots)):
            rk_b = r_list[k]
            if rk_b == 0 or rk_b == 5:
                continue
            # Only flip bit b_chk if NO HIGHER bit b' > b_chk is ALSO parity-checked on same k (or keep all bits < b_chk intact!)
            Hm = H2_V91 if rk_b == 2 else H5_NESTED[:rk_b]
            cols = [int(np.sum(Hm[:, j] * (1 << np.arange(rk_b)))) for j in range(5)]
            # Pairs with identical column signature preserve Hm @ x identically when toggling bit b_chk on both j1 and j2!
            for j1 in range(5):
                for j2 in range(j1 + 1, 5):
                    if cols[j1] != cols[j2]:
                        continue
                    c1, c2 = 5 * k + j1, 5 * k + j2
                    r = w_row.copy()
                    w1 = int(r[c1]) ^ (1 << b_chk)
                    w2 = int(r[c2]) ^ (1 << b_chk)
                    if GRID_B56[w1] == int(L_gauge[j1, low_a]) and GRID_B56[w2] == int(L_gauge[j2, low_a]):
                        r[c1] = w1
                        r[c2] = w2
                        cands.append(r)
    return np.array(cands, dtype=np.int64) if cands else np.zeros((0, N - 1), dtype=np.int64)


def rank2_parity_sweeps(
    prob: dict, aw_full: np.ndarray, edges: np.ndarray, w: np.ndarray,
    C: int, R: int, B: int, L_gauge: np.ndarray,
    lb_slots: list[int], r0_slots: list[int], r1_slots: list[int], r2_slots: list[int],
    max_sweeps: int = 10, deadline: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    aw = aw_full.copy()
    tr, tc, mult = prob["tril_r"], prob["tril_c"], prob["mult"]
    T_mat = prob["T_mat"]
    u_2b = dfthc_math.reconstruct_u_vectors(aw[76:] / 64.0, edges).reshape(R, B, prob["N"])
    P_all = svec_atoms(u_2b, tr, tc, mult)
    X_all = np.concatenate([w[r].T @ P_all[r] for r in range(R)], axis=0)
    E = X_all.T @ X_all - T_mat
    atom_order = np.argsort(-np.sum(w * w, axis=-1).reshape(-1))

    for sweep in range(max_sweeps):
        if deadline is not None and time.time() > deadline:
            break
        accepted = 0
        for ab in atom_order:
            if deadline is not None and time.time() > deadline:
                break
            row_a = 76 + int(ab)
            r, b = divmod(int(ab), B)
            v = w[r, b, :]
            vv = float(np.dot(v, v))
            if vv < 1e-14:
                continue
            z_b = v @ X_all[r * C:(r + 1) * C, :]
            Ez = E @ z_b
            z2 = float(np.dot(z_b, z_b))
            p_old = P_all[r, b]
            cands_use = _rank2_cands_for_row(aw[row_a], row_a & 15, prob["N"], L_gauge, lb_slots, r0_slots, r1_slots, r2_slots)
            if not len(cands_use):
                continue
            u_c = dfthc_math.reconstruct_u_vectors(cands_use / 64.0, edges)
            P_c = svec_atoms(u_c, tr, tc, mult)
            D_c = P_c - p_old[None, :]
            ED_c = D_c @ E
            d2 = np.sum(D_c * D_c, axis=1)
            a = D_c @ z_b
            dEd = np.sum(D_c * ED_c, axis=1)
            Ez_d = D_c @ Ez
            diffs = 4.0 * Ez_d + 2.0 * vv * dEd + 2.0 * z2 * d2 + 2.0 * (a * a) + 4.0 * vv * a * d2 + (vv * vv) * (d2 * d2)
            best_i = int(np.argmin(diffs))
            if float(diffs[best_i]) < -1e-12:
                d_win = D_c[best_i]
                aw[row_a] = cands_use[best_i]
                P_all[r, b] = P_c[best_i]
                u_2b[r, b] = u_c[best_i]
                X_all[r * C:(r + 1) * C, :] += np.outer(v, d_win)
                E += np.outer(z_b, d_win) + np.outer(d_win, z_b) + vv * np.outer(d_win, d_win)
                accepted += 1
        w = varpro_sweeps(u_2b, w, prob, C, n_sweeps=5)
        P_all = svec_atoms(u_2b, tr, tc, mult)
        X_all = np.concatenate([w[r].T @ P_all[r] for r in range(R)], axis=0)
        E = X_all.T @ X_all - T_mat
        e2_now = math.sqrt(max(0.0, float(np.sum(E * E)))) * 1000.0
        print(f"    [Rank2-Par sw={sweep:2d}] moves={accepted:4d}, post-VarPro e2={e2_now:.4f} mHa", flush=True)
        if accepted == 0:
            break
    return aw, u_2b, w


def greedy_1b_bl_preserving(aw_in: np.ndarray, edges: np.ndarray, prob: dict, W_nat: np.ndarray, X_rc: np.ndarray,
                            L_gauge: np.ndarray, lb_slots: list[int], max_sweeps: int = 8) -> tuple[float, np.ndarray]:
    N = prob["N"]
    h1_prime = dfthc_math.build_h1_prime(prob["h1_thc"], prob["S"], prob["beta_1"], int(prob["ref"]["electrons"]), W_nat, X_rc)
    evals, evecs = np.linalg.eigh(h1_prime)
    aw = aw_in.copy()
    u_cur = dfthc_math.reconstruct_u_vectors(aw[:N] / 64.0, edges)
    ri, ci = linear_sum_assignment(-np.abs(u_cur @ evecs))
    matched_evals = np.empty(N, dtype=np.float64)
    matched_evals[ri] = evals[ci]
    H_rec = np.einsum("j,jp,jq->pq", matched_evals, u_cur, u_cur)
    diff = H_rec - h1_prime
    cur_f2 = float(np.sum(diff * diff))
    lb_per_col = [lb_slots[c // 5] for c in range(N - 1)]
    for _ in range(max_sweeps):
        imp = 0
        for row in range(N):
            lam_r = matched_evals[row]
            u_r = u_cur[row].copy()
            diff_no_r = diff - lam_r * np.outer(u_r, u_r)
            low_r = row & 15
            for col in range(N - 1):
                w0 = int(aw[row, col])
                best_w, best_f2, best_ur = w0, cur_f2, u_r
                for cand in VALID_NEIGHBORS[(w0, lb_per_col[col], int(L_gauge[col % 5, low_r]))]:
                    wc = int(cand)
                    w_tmp = aw[row].copy()
                    w_tmp[col] = wc
                    uc = dfthc_math.reconstruct_u_vectors((w_tmp / 64.0)[None, :], edges)[0]
                    val = float(np.sum(diff_no_r * diff_no_r) + lam_r * lam_r + 2.0 * lam_r * (uc @ diff_no_r @ uc))
                    if val < best_f2 - 1e-14:
                        best_f2, best_w, best_ur = val, wc, uc
                if best_w != w0:
                    aw[row, col] = best_w
                    u_r, cur_f2 = best_ur, best_f2
                    diff = diff_no_r + lam_r * np.outer(u_r, u_r)
                    imp += 1
            u_cur[row] = u_r
        if imp == 0:
            break
    err1 = dfthc_math.h1_thc_reconstruction_error(u_cur, prob["h1_thc"], prob["S"], prob["beta_1"], int(prob["ref"]["electrons"]), W_nat, X_rc)
    return float(err1), aw


def al_and_1b_crush(
    prob: dict, aw_in: np.ndarray, w_in: np.ndarray, edges: np.ndarray, L_gauge: np.ndarray,
    lb_slots: list[int], t0: float, tag: str, W_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    R, B, C = w_in.shape
    N = prob["N"]
    aw = aw_in.copy()
    u_qf = dfthc_math.reconstruct_u_vectors(aw[N:] / 64.0, edges).reshape(R, B, N)
    tr64 = torch.from_numpy(prob["tril_r"].astype(np.int64))
    tc64 = torch.from_numpy(prob["tril_c"].astype(np.int64))
    inv_mult_64 = torch.from_numpy((1.0 / prob["mult"]).astype(np.float64))
    H1_b_64 = torch.from_numpy(prob["H1_base"].astype(np.float64))
    P_qf_t = torch.from_numpy(svec_atoms(u_qf, prob["tril_r"], prob["tril_c"], prob["mult"]).astype(np.float64))
    T_mat_t = torch.from_numpy(prob["T_mat"].astype(np.float64))
    T_norm_sq = float(prob["T_norm_sq"])
    ecore_f = float(prob["ref"]["ecore"])
    nelec_i = int(prob["ref"]["electrons"])
    beta_1_f = float(prob["beta_1"])
    eup_f = float(reference.UPPER_ENERGY)

    w_cur = w_in.copy()
    W_cur = solve_W_nat(u_qf, w_cur, prob, W_init=W_init)
    w_cur, W_cur = jacobi_oc_crush(w_cur, W_cur, n_sweeps=10)
    W_cur = solve_W_nat(u_qf, w_cur, prob, W_init=W_cur)

    def run_al_block(w_s, W_s, rho, y_e2, target_e2_mha=19.97, u1b_fixed_t=None, target_e1_mha=19.985, max_iter=200):
        w_p = torch.nn.Parameter(torch.from_numpy(w_s.copy()).to(torch.float64))
        W_p = torch.nn.Parameter(torch.from_numpy(W_s.copy()).to(torch.float64))
        opt = torch.optim.LBFGS([w_p, W_p], lr=1.0, max_iter=max_iter, history_size=50, line_search_fn="strong_wolfe")

        def clos():
            opt.zero_grad()
            Xr = torch.bmm(w_p.transpose(1, 2), P_qf_t)
            Xf = Xr.reshape(R * C, len(tr64))
            G = Xf @ Xf.T
            TY = Xf @ T_mat_t
            e2_sq = torch.sum(G * G) - 2.0 * torch.sum(Xf * TY) + T_norm_sq
            e2_mha = torch.sqrt(torch.clamp(e2_sq, min=1e-18)) * 1000.0
            wB = W_p + w_p.sum(dim=1)
            lh2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
            wx_vec = torch.einsum("rc,rcm->m", W_p, Xr) * inv_mult_64
            wx_mat = torch.zeros((N, N), dtype=torch.float64).index_put((tr64, tc64), wx_vec)
            wx_mat = wx_mat + wx_mat.T - torch.diag(torch.diag(wx_mat))
            h1p = H1_b_64 - wx_mat
            ev = torch.linalg.eigvalsh(h1p)
            lam1 = torch.sum(torch.sqrt(ev * ev + 1e-12))
            Lam = lam1 + lh2
            e_sos = ecore_f - nelec_i * beta_1_f - (lam1 - torch.sum(ev)) - 0.5 * torch.sum(W_p * W_p)
            e_gap = eup_f - e_sos
            lam_eff = torch.sqrt(torch.clamp(e_gap * (2.0 * Lam - e_gap), min=1e-6))
            v2 = torch.relu(e2_mha - target_e2_mha)
            pen = 500.0 * torch.relu(3.91495 - e_gap) ** 2 + 50.0 * torch.relu(e_gap - 4.15) ** 2
            loss = lam_eff + y_e2 * v2 + 0.5 * rho * (v2 * v2) + pen
            if u1b_fixed_t is not None:
                diag_p = torch.einsum("jp,pq,jq->j", u1b_fixed_t, h1p, u1b_fixed_t)
                H_rec = torch.einsum("j,jp,jq->pq", diag_p, u1b_fixed_t, u1b_fixed_t)
                e1_mha = torch.sqrt(torch.sum((H_rec - h1p) ** 2) + 1e-18) * 1000.0
                v1 = torch.relu(e1_mha - target_e1_mha)
                loss = loss + 500.0 * (v1 * v1)
            loss.backward()
            return loss

        opt.step(clos)
        return w_p.detach().numpy(), W_p.detach().numpy()

    y_e2 = 0.0
    best_al_w, best_al_W = w_cur.copy(), W_cur.copy()
    best_al_st = eval_exact(prob, u_qf, best_al_w, best_al_W)
    for r_idx, rho in enumerate([1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 2000.0]):
        w_cur, W_cur = run_al_block(w_cur, W_cur, rho=rho, y_e2=y_e2, target_e2_mha=19.97, max_iter=200)
        if r_idx % 2 == 1:
            w_cur, W_cur = jacobi_oc_crush(w_cur, W_cur, n_sweeps=6)
        st_al = eval_exact(prob, u_qf, w_cur, W_cur)
        y_e2 = min(200.0, max(0.0, y_e2 + rho * (st_al["e2_mha"] - 19.97)))
        print(f"  [{tag} AL rho={rho:6.1f}] ({time.time()-t0:6.1f}s) e2={st_al['e2_mha']:.4f} | lam_eff={st_al['lam_eff']:.4f} | E_gap={st_al['E_gap']:.5f}", flush=True)
        cur_ok = best_al_st["e2_mha"] <= 19.995 and best_al_st["gap_in_domain"] and best_al_st["E_gap"] > 3.9149
        new_ok = st_al["e2_mha"] <= 19.995 and st_al["gap_in_domain"] and st_al["E_gap"] > 3.9149
        if (new_ok and (not cur_ok or st_al["lam_eff"] < best_al_st["lam_eff"])) or (not cur_ok and st_al["e2_mha"] < best_al_st["e2_mha"]):
            best_al_w, best_al_W, best_al_st = w_cur.copy(), W_cur.copy(), st_al

    w_cur, W_cur = best_al_w.copy(), best_al_W.copy()
    if best_al_st["e2_mha"] <= 21.0:
        for rd in range(2):
            X_rc_f = dfthc_math.reconstruct_x(u_qf, w_cur)
            X_rc_f = np.tril(X_rc_f) + np.swapaxes(np.tril(X_rc_f, k=-1), -1, -2)
            _, aw = greedy_1b_bl_preserving(aw, edges, prob, W_cur, X_rc_f, L_gauge, lb_slots, max_sweeps=8)
            u1b_np = dfthc_math.reconstruct_u_vectors(aw[:N] / 64.0, edges)
            u1b_t = torch.from_numpy(u1b_np.astype(np.float64))
            w_try, W_try = run_al_block(w_cur, W_cur, rho=800.0, y_e2=0.0, target_e2_mha=19.988, u1b_fixed_t=u1b_t, target_e1_mha=19.988, max_iter=250)
            w_try, W_try = jacobi_oc_crush(w_try, W_try, n_sweeps=8)
            st_c = eval_exact(prob, u_qf, w_try, W_try, u1b=u1b_np)
            print(f"  [{tag} Coupled1b rd={rd}] e1={st_c['e1_mha']:.4f} e2={st_c['e2_mha']:.4f} | lam_eff={st_c['lam_eff']:.4f} | E_gap={st_c['E_gap']:.5f}", flush=True)
            if st_c["e2_mha"] <= 19.998 and st_c["e1_mha"] <= 19.998:
                w_cur, W_cur = w_try, W_try
        X_rc_f = dfthc_math.reconstruct_x(u_qf, w_cur)
        X_rc_f = np.tril(X_rc_f) + np.swapaxes(np.tril(X_rc_f, k=-1), -1, -2)
        _, aw = greedy_1b_bl_preserving(aw, edges, prob, W_cur, X_rc_f, L_gauge, lb_slots, max_sweeps=8)

    final_res = dfthc_math.evaluate_dfthc_angle_words(
        aw.astype(np.uint8), w_cur, W_cur, prob["S"], prob["beta_1"], prob["ref"],
        brot=7, tree_edges=edges, energy_upper=float(reference.UPPER_ENERGY)
    )
    return aw.astype(np.uint8), w_cur, W_cur, final_res


def ensure_h8_imported():
    h8_p = OUT / "h8_standalone_brot.py"
    if not h8_p.exists():
        h8_p.write_bytes(gzip.decompress(base64.b64decode(B64_H8)))
    import h8_standalone_brot as h8
    return h8


def compile_and_official_verify(
    tag: str, aw: np.ndarray, w_f: np.ndarray, W_f: np.ndarray, edges: np.ndarray, prob: dict,
    ref_fam_dir: Path | None = None, ref_actual_w: np.ndarray | None = None, compile_tl: float = 40.0,
) -> dict:
    h8 = ensure_h8_imported()
    R, B, C = w_f.shape
    N = prob["N"]
    sub_dir = OUT / f"verif_{tag}" / "dfthcsos"
    sub_dir.mkdir(parents=True, exist_ok=True)
    slot_ccx = []
    aw_i64 = aw.astype(np.int64)
    for k in range(15):
        can_reuse = (
            ref_fam_dir is not None and ref_actual_w is not None and k > 0
            and np.array_equal(aw_i64[:, 5*k:5*k+5] ^ aw_i64[:, 5*(k-1):5*k],
                               ref_actual_w[:, 5*k:5*k+5] ^ ref_actual_w[:, 5*(k-1):5*k])
        )
        if k == 0 and ref_fam_dir is not None and ref_actual_w is not None:
            can_reuse = np.array_equal(aw_i64[:, :5], ref_actual_w[:, :5])
        kmb_dst = sub_dir / f"angle_k_{k}.kmb"
        if can_reuse:
            kmb_dst.write_bytes((ref_fam_dir / f"angle_k_{k}.kmb").read_bytes())
            c = km.Circuit.from_file(kmb_dst, format="kmb")
            ccx_k = int(c.operation_statistics().num_toffoli_like)
            slot_ccx.append(ccx_k)
            print(f"  [Compile {tag} k={k:2d}] reused banked KMB: {ccx_k} CCX", flush=True)
        else:
            ir, kmx_txt, stats = h8.compile_slot(aw_i64, k, time_limit=compile_tl, seed=200 + k, batch_size=5, brot=7, verbose=False)
            p_kmx = sub_dir / f"angle_k_{k}.kmx"
            p_kmx.write_text(kmx_txt, encoding="utf-8")
            c = km.Circuit.from_file(p_kmx, format="kmx")
            c.to_file(kmb_dst, format="kmb")
            p_kmx.unlink()
            ccx_k = int(c.operation_statistics().num_toffoli_like)
            slot_ccx.append(ccx_k)
            print(f"  [Compile {tag} k={k:2d}] compiled h8: {ccx_k} CCX (rk={batch_plane_rank(aw_i64, k)} prod={ir['meta']['n_products']})", flush=True)

    H2_I_f = W_f + np.sum(w_f, axis=1)
    u_rec = dfthc_math.reconstruct_u_vectors(aw_i64[N:] / 64.0, edges).reshape(R, B, N)
    np.savez_compressed(
        sub_dir / "submission.npz",
        U=u_rec, W=w_f, H2_I=H2_I_f,
        H1_I=np.array(prob["shifts"]["H1_I"], dtype=np.float64),
        Hsym_lower=np.asarray(prob["shifts"]["Hsym_lower"], dtype=np.float64),
        tree_edges=edges, angle_words=aw.astype(np.uint8),
    )
    ver_proc = subprocess.run(
        [sys.executable, str(COMP / "verifiers" / "dfthcsos" / "verify.py"), str(sub_dir)],
        capture_output=True, text=True,
    )
    print(f"  [OFFICIAL VERIFY {tag}] rc={ver_proc.returncode} | sum(slot_ccx)={sum(slot_ccx)}\n{ver_proc.stdout}", flush=True)
    if ver_proc.stderr.strip():
        print(f"  [OFFICIAL VERIFY STDERR {tag}] {ver_proc.stderr[-800:]}", flush=True)
    parsed = None
    try:
        parsed = json.loads(ver_proc.stdout.strip())
    except Exception:
        pass
    return {"rc": ver_proc.returncode, "slot_ccx": slot_ccx, "sum_ccx": sum(slot_ccx), "parsed": parsed, "stdout": ver_proc.stdout[-2500:]}


def theta_lbfgs_pure2b(
    prob: dict, theta_base: np.ndarray, frozen_cols: np.ndarray, w_cur: np.ndarray,
    edges_tup: list[tuple[int, int]] | None = None, max_iter: int = 250, history_size: int = 60,
) -> tuple[np.ndarray, np.ndarray, int]:
    if edges_tup is None:
        edges_tup = EDGES_TUP
    R, B, Nm1 = theta_base.shape
    N = prob["N"]
    C = w_cur.shape[2]
    tr64 = torch.from_numpy(prob["tril_r"].astype(np.int64))
    tc64 = torch.from_numpy(prob["tril_c"].astype(np.int64))
    m64 = torch.from_numpy(prob["mult"].astype(np.float64))
    V950_t = torch.from_numpy(prob["V950_64"])
    T950_sq = float(prob["T950_sq"])

    free_col_idx = np.flatnonzero(~frozen_cols)
    th_base_t = torch.from_numpy(theta_base.copy()).to(torch.float64)
    w_p = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(torch.float64))
    if free_col_idx.size > 0:
        th_free_p = torch.nn.Parameter(torch.from_numpy(theta_base[:, :, free_col_idx].copy()).to(torch.float64))
        free_idx_t = torch.from_numpy(free_col_idx.astype(np.int64))
        params = [th_free_p, w_p]
    else:
        th_free_p = None
        params = [w_p]

    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, history_size=history_size, line_search_fn="strong_wolfe")
    itc = [0]

    def clos():
        opt.zero_grad()
        if th_free_p is not None:
            th_full = th_base_t.clone()
            th_full[:, :, free_idx_t] = th_free_p
        else:
            th_full = th_base_t
        u = reconstruct_u_torch(th_full, edges_tup, N)
        P = (u[:, :, tr64] * u[:, :, tc64]) * m64[None, None, :]
        Xr = torch.bmm(w_p.transpose(1, 2), P)
        Xf = Xr.reshape(R * C, len(tr64))
        G = Xf @ Xf.T
        XV = Xf @ V950_t
        e2_sq = torch.sum(G * G) - 2.0 * torch.sum(XV * XV) + T950_sq
        e2_sq.backward()
        itc[0] += 1
        return e2_sq

    opt.step(clos)
    th_out = theta_base.copy()
    if th_free_p is not None:
        th_out[:, :, free_col_idx] = th_free_p.detach().numpy()
    return th_out, w_p.detach().numpy(), itc[0]


def adaptive_leaf2root_parity_run(
    prob: dict, v91: dict, U_cont: np.ndarray, W_cont: np.ndarray, edges: np.ndarray, C_target: int,
    r0_tgt: list[int], r1_tgt: list[int], r2_tgt: list[int], tag: str, deadline: float,
    e2_cap_mid: float = 18.8, e2_cap_root: float = 19.4,
) -> dict:
    t_m = time.time()
    R, B, C0 = W_cont.shape
    N = prob["N"]
    L_gauge = v91["L_gauge"]
    A = N + R * B
    edges_tup = [(int(p), int(c)) for p, c in edges]
    L_rows_all = build_L_gauge_rows(L_gauge, A, N)
    L_rows_1b = L_rows_all[:N]
    L_rows_2b = L_rows_all[N:]

    w_cur = W_cont[:, :, :C_target].copy()
    if C_target > C0:
        w_cur = np.concatenate([W_cont, np.zeros((R, B, C_target - C0), dtype=np.float64)], axis=2)
    w_cur = varpro_sweeps(U_cont, w_cur, prob, C_target, n_sweeps=6)

    # CRITICAL FIX #1: encode continuous U_cont into EXACT L_gauge half-circles!
    theta_cur = encode_givens_with_gauge(U_cont.reshape(-1, N), edges, L_rows_2b).reshape(R, B, N - 1)
    frozen_cols = np.zeros(N - 1, dtype=bool)
    theta_cur, w_cur, ev0 = theta_lbfgs_pure2b(prob, theta_cur, frozen_cols, w_cur, edges_tup=edges_tup, max_iter=250, history_size=60)
    theta_cur = re_gauge_free_prefix(theta_cur, N - 1, edges, L_rows_2b, N)
    u_cur = dfthc_math.reconstruct_u_vectors(theta_cur.reshape(-1, N - 1), edges).reshape(R, B, N)
    e2_cont0, _ = eval_2b_fast(prob, u_cur, w_cur)
    print(f"\n=== [{tag}] C={C_target} STAGE0 CONT GAUGE-FIXED ({ev0} evs, {time.time()-t_m:.1f}s) e2={e2_cont0:.4f} mHa ===", flush=True)

    aw_1b = v91["actual_w"][:N].copy()
    aw_2b = np.zeros((R * B, N - 1), dtype=np.int64)
    r0_used = [0] * 15
    r1_used = [0] * 15
    r2_used = [0] * 15
    trace = []

    for k in range(14, -1, -1):
        # CRITICAL FIX #2: re-gauge ONLY free prefix 0..5*k+4 so EVERY angle about to be snapped lies in exact L_gauge half-circle!
        theta_cur = re_gauge_free_prefix(theta_cur, 5 * (k + 1), edges, L_rows_2b, N)
        u_cur = dfthc_math.reconstruct_u_vectors(theta_cur.reshape(-1, N - 1), edges).reshape(R, B, N)
        e2_before, _ = eval_2b_fast(prob, u_cur, w_cur)

        m_br_2b = branch_mass_np(theta_cur, edges_tup, N).reshape(R * B, N - 1)
        w_sq_2b = np.maximum(np.sum(w_cur * w_cur, axis=-1).reshape(-1), 1e-6)
        w_sq_all = np.concatenate([np.full(N, 0.05 * float(np.median(w_sq_2b))), w_sq_2b])
        theta_5_all = np.vstack([aw_1b[:, 5*k:5*k+5] * (math.pi / 64.0), theta_cur.reshape(R * B, N - 1)[:, 5*k:5*k+5] * math.pi])
        weight_5_all = w_sq_all[:, None] * np.vstack([np.ones((N, 5), dtype=np.float64), m_br_2b[:, 5*k:5*k+5]])
        L_5_all = L_rows_all[:, 5*k:5*k+5]
        dummy_prev = np.zeros((A, 5), dtype=np.int64)

        # Build fallback schedule (r0, r1, r2) starting at target
        cands_r = [(r0_tgt[k], r1_tgt[k], r2_tgt[k])]
        # Enforced monotonicity wrt k+1 only helpful on cur-mode; add graceful step-downs:
        if r2_tgt[k] > 0:
            cands_r.append((r0_tgt[k], r1_tgt[k], 0))
        if r1_tgt[k] > 2:
            cands_r.append((r0_tgt[k], 2, 0))
        if r1_tgt[k] > 0:
            cands_r.append((r0_tgt[k], 0, 0))
        if r0_tgt[k] > 2:
            cands_r.append((2, 0, 0))
        cands_r.append((0, 0, 0))

        e2_cap = e2_cap_root if k <= 2 else e2_cap_mid
        best_snap_w = None
        best_snap_e2 = float("inf")
        best_rt = (0, 0, 0)
        for ci, (r0_t, r1_t, r2_t) in enumerate(cands_r):
            # Enforce r2 <= r1 <= r0 cleanly
            r1_t = min(r1_t, r0_t)
            r2_t = min(r2_t, r1_t)
            snap5, _ = snap_parity_batch(
                theta_5_all, dummy_prev, weight_5_all, L_5_all, r0_t, r1_t, r2_t, mode="cur", n_restarts=14, seed=5000 + 10 * k + ci,
            )
            th_tmp = theta_cur.copy()
            th_tmp[:, :, 5*k:5*k+5] = snap5[N:].reshape(R, B, 5) / 64.0
            u_tmp = dfthc_math.reconstruct_u_vectors(th_tmp.reshape(-1, N - 1), edges).reshape(R, B, N)
            e2_s, _ = eval_2b_fast(prob, u_tmp, w_cur)
            if e2_s < best_snap_e2:
                best_snap_e2, best_snap_w, best_rt = e2_s, snap5, (r0_t, r1_t, r2_t)
            # Accept first candidate within smooth jump budget (allow +1.5 mHa before L-BFGS absorbs it!)
            if e2_s <= max(e2_before + 1.8, e2_cap) and (k > 1 or e2_s <= 21.0):
                best_snap_e2, best_snap_w, best_rt = e2_s, snap5, (r0_t, r1_t, r2_t)
                break

        aw_1b[:, 5*k:5*k+5] = best_snap_w[:N]
        aw_2b[:, 5*k:5*k+5] = best_snap_w[N:]
        theta_cur[:, :, 5*k:5*k+5] = aw_2b[:, 5*k:5*k+5].reshape(R, B, 5) / 64.0
        frozen_cols[5*k:5*k+5] = True
        r0_used[k], r1_used[k], r2_used[k] = best_rt

        evs = 0
        if k > 0 and time.time() < deadline - 700.0:
            mit = 160 if k > 4 else 220
            theta_cur, w_cur, evs = theta_lbfgs_pure2b(prob, theta_cur, frozen_cols, w_cur, edges_tup=edges_tup, max_iter=mit, history_size=50)
            theta_cur = re_gauge_free_prefix(theta_cur, 5 * k, edges, L_rows_2b, N)
            u_cur = dfthc_math.reconstruct_u_vectors(theta_cur.reshape(-1, N - 1), edges).reshape(R, B, N)
            e2_refit, _ = eval_2b_fast(prob, u_cur, w_cur)
        else:
            e2_refit = best_snap_e2
        print(f"  [{tag} lock k={k:2d}] r=({best_rt[0]},{best_rt[1]},{best_rt[2]}) evs={evs:3d} ({time.time()-t_m:6.1f}s) | e2: {e2_before:.3f} -> snap {best_snap_e2:.3f} -> refit {e2_refit:.4f} mHa", flush=True)
        trace.append({"k": k, "r": list(best_rt), "e2_before": e2_before, "e2_snap": best_snap_e2, "e2_refit": e2_refit})

    aw_full = np.vstack([aw_1b, aw_2b]).astype(np.int64)
    rks_init = [batch_plane_rank(aw_full, k) for k in range(15)]
    print(f"  [{tag}] post-L2R sum(plane_rk)={sum(rks_init)} per_slot={rks_init}", flush=True)

    u_init = dfthc_math.reconstruct_u_vectors(aw_full[N:] / 64.0, edges).reshape(R, B, N)
    w_cur = varpro_sweeps(u_init, w_cur, prob, C_target, n_sweeps=6)

    # Determine locked low bits per slot k across delta_k and delta_{k+1}
    lb_slots = []
    for k in range(15):
        r0_eff = min(r0_used[k], r0_used[k + 1]) if k < 14 else r0_used[k]
        r1_eff = min(r1_used[k], r1_used[k + 1]) if k < 14 else r1_used[k]
        r2_eff = min(r2_used[k], r2_used[k + 1]) if k < 14 else r2_used[k]
        # Note: if r0_used[k] == 0, don't lock anything; if any check active on bit b, lock up to b+1 for single-angle moves (paired moves handle checked bit!)
        lb_k = (1 if max(r0_used[k], r0_used[k + 1] if k < 14 else 0) > 0 else 0) + \
               (1 if max(r1_used[k], r1_used[k + 1] if k < 14 else 0) > 0 else 0) + \
               (1 if max(r2_used[k], r2_used[k + 1] if k < 14 else 0) > 0 else 0)
        lb_slots.append(lb_k)

    aw_pol, u_pol, w_pol = rank2_parity_sweeps(
        prob, aw_full, edges, w_cur, C_target, R, B, L_gauge, lb_slots, r0_used, r1_used, r2_used,
        max_sweeps=8, deadline=deadline - 480.0,
    )
    e2_pol, _ = eval_2b_fast(prob, u_pol, w_pol)
    rks_pol = [batch_plane_rank(aw_pol, k) for k in range(15)]
    print(f"  [{tag}] post-Rank2 e2={e2_pol:.4f} sum(plane_rk)={sum(rks_pol)} per_slot={rks_pol}", flush=True)

    if e2_pol > 21.5:
        return {"tag": tag, "C": C_target, "r0": r0_used, "r1": r1_used, "r2": r2_used, "rks": rks_pol, "sum_rk": sum(rks_pol),
                "e2_cont0": e2_cont0, "e2_post_rank2": e2_pol, "gates_pass": False, "trace": trace}

    aw_fin, w_fin, W_fin, res_fin = al_and_1b_crush(prob, aw_pol, w_pol, edges, L_gauge, lb_slots, t_m, tag)
    e1_m, e2_m = float(res_fin["error_1"]) * 1000.0, float(res_fin["error_2"]) * 1000.0
    lam_e, egap, Lam = float(res_fin["lambda_eff"]), float(res_fin["E_gap"]), float(res_fin["Lambda"])
    print(f"  [FINAL {tag}] e1={e1_m:.4f} e2={e2_m:.4f} lam_eff={lam_e:.4f} E_gap={egap:.5f} Lam={Lam:.3f}", flush=True)
    gates_pass = e1_m <= 19.999 and e2_m <= 19.999 and Lam > 49.0 and egap > 3.914898 and bool(res_fin["gap_in_domain"])
    ver_res = None
    if gates_pass:
        np.savez_compressed(
            OUT / f"{tag}_submission.npz",
            U=u_pol, W=w_fin, H2_I=W_fin + np.sum(w_fin, axis=1), W_nat=W_fin,
            H1_I=np.array(prob["shifts"]["H1_I"], dtype=np.float64),
            Hsym_lower=np.asarray(prob["shifts"]["Hsym_lower"], dtype=np.float64),
            tree_edges=edges, angle_words=aw_fin,
        )
        ver_res = compile_and_official_verify(tag, aw_fin, w_fin, W_fin, edges, prob, compile_tl=30.0)
    return {
        "tag": tag, "C": C_target, "r0": r0_used, "r1": r1_used, "r2": r2_used,
        "rks": rks_pol, "sum_rk": sum(rks_pol),
        "e2_cont0": e2_cont0, "e2_post_rank2": e2_pol, "trace": trace,
        "final": {k: float(v) if isinstance(v, (int, float, np.floating)) else bool(v) for k, v in res_fin.items()},
        "gates_pass": gates_pass, "verified": ver_res, "elapsed_s": round(time.time() - t_m, 1),
    }
'''


LANE1_MAIN = r'''
B64_V91_CONT = "__B64_V91_CONT__"


def load_v91_cont() -> tuple[np.ndarray, np.ndarray]:
    raw = zlib.decompress(base64.b64decode(B64_V91_CONT))
    R, B, N, C = np.frombuffer(raw[:16], dtype=np.int32)
    off = 16
    u_len = int(R * B * N * 4)
    U = np.frombuffer(raw[off:off + u_len], dtype=np.float32).reshape(R, B, N).astype(np.float64)
    U /= np.maximum(np.linalg.norm(U, axis=-1, keepdims=True), 1e-15)
    off += u_len
    W = np.frombuffer(raw[off:], dtype=np.float32).reshape(R, B, C).astype(np.float64)
    return U, W


def calibrate_parity_ccx(v91: dict) -> list[dict]:
    """Step 0: benchmark h8_standalone_brot CCX vs GF(2) parity constraints (r0, r1, r2) on V91 k=14."""
    h8 = ensure_h8_imported()
    aw_base = v91["actual_w"].copy()
    A = aw_base.shape[0]
    L_rows = build_L_gauge_rows(v91["L_gauge"], A, 76)
    cal = []
    for r0, r1, r2 in [(5, 0, 0), (5, 2, 0), (5, 4, 0), (5, 5, 0), (5, 5, 2), (5, 5, 4), (5, 5, 5)]:
        aw_t = aw_base.copy()
        snap5, _ = snap_parity_batch(
            aw_t[:, 70:75] * (math.pi / 64.0), aw_t[:, 65:70], np.ones((A, 5)), L_rows[:, 70:75],
            r0, r1, r2, mode="delta", n_restarts=8, seed=700 + 10 * r1 + r2,
        )
        aw_t[:, 70:75] = snap5
        rk = batch_plane_rank(aw_t, 14)
        ir, _, stats = h8.compile_slot(aw_t, 14, time_limit=15.0, seed=14, batch_size=5, brot=7, verbose=False)
        rec = dict(r=(r0, r1, r2), plane_rk=rk, toffolis=int(stats["toffolis"]),
                   prod=int(ir["meta"]["n_products"]), mix=int(ir["meta"]["n_mixed_caches"]), Q=int(stats["qubits"]))
        print(f"  [CAL k=14 r=({r0},{r1},{r2}) rk={rk:2d}] -> {rec['toffolis']} CCX (prod={rec['prod']} mix={rec['mix']} Q={rec['Q']})", flush=True)
        cal.append(rec)
    return cal


def main():
    t0 = time.time()
    prob = build_problem()
    v91 = unpack_v91_from_aaron(OUT)
    print("\n=== STEP 0: PARITY-CODE COMPILER CALIBRATION ON V91 k=14 ===", flush=True)
    cal = calibrate_parity_ccx(v91)
    U_cont, W_cont = load_v91_cont()
    results = []

    MISSIONS = [
        (
            "P8_C45_all15_mod", 45,
            [5]*15,
            [0, 0, 1, 2, 1, 1, 2, 1, 2, 2, 2, 2, 2, 2, 2],
            [0]*15,
            58.0,
        ),
        (
            "P8_C45_deep_parity", 45,
            [5]*15,
            [0, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2],
            118.0,
        ),
        (
            "P8_C46_deep_parity", 46,
            [5]*15,
            [0, 1, 2, 2, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3],
            182.0,
        ),
    ]
    for tag, C_tgt, r0_t, r1_t, r2_t, end_min in MISSIONS:
        if time.time() > t0 + 180.0 * 60.0:
            break
        rec = adaptive_leaf2root_parity_run(
            prob, v91, U_cont, W_cont, v91["edges"], C_tgt, r0_t, r1_t, r2_t, tag, t0 + end_min * 60.0,
        )
        results.append(rec)
        (OUT / "summary.json").write_text(json.dumps({"calibration": cal, "results": results, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"DONE LANE 1 PHASE 8 in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''


LANE2_MAIN = r'''
B64_V91_CONT = "__B64_V91_CONT__"


def load_v91_cont() -> tuple[np.ndarray, np.ndarray]:
    raw = zlib.decompress(base64.b64decode(B64_V91_CONT))
    R, B, N, C = np.frombuffer(raw[:16], dtype=np.int32)
    off = 16
    u_len = int(R * B * N * 4)
    U = np.frombuffer(raw[off:off + u_len], dtype=np.float32).reshape(R, B, N).astype(np.float64)
    U /= np.maximum(np.linalg.norm(U, axis=-1, keepdims=True), 1e-15)
    off += u_len
    W = np.frombuffer(raw[off:], dtype=np.float32).reshape(R, B, C).astype(np.float64)
    return U, W


def sort_tree_by_sensitivity(U_cont: np.ndarray, W_cont: np.ndarray, edges_orig: np.ndarray, L_gauge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R, B, N = U_cont.shape
    edges_tup_orig = [(int(p), int(c)) for p, c in edges_orig]
    L_rows = build_L_gauge_rows(L_gauge, R * B, N)
    th_orig = encode_givens_with_gauge(U_cont.reshape(-1, N), edges_orig, L_rows).reshape(R, B, N - 1)
    m_br = branch_mass_np(th_orig, edges_tup_orig, N)
    w_sq = np.sum(W_cont * W_cont, axis=-1, keepdims=True)
    sens = np.sum(w_sq * m_br, axis=(0, 1))
    adj: dict[int, list[tuple[int, int, float]]] = {}
    for e_idx, (p, c) in enumerate(edges_tup_orig):
        adj.setdefault(p, []).append((e_idx, c, float(sens[e_idx])))
    visited = {0}
    heap = []
    for e_idx, c, sc in adj.get(0, []):
        heapq.heappush(heap, (-sc, e_idx, 0, c))
    ordered, sens_ordered = [], []
    while heap:
        neg_sc, _, p, c = heapq.heappop(heap)
        assert p in visited and c not in visited
        visited.add(c)
        ordered.append((p, c))
        sens_ordered.append(-neg_sc)
        for e2, c2, sc2 in adj.get(c, []):
            heapq.heappush(heap, (-sc2, e2, c, c2))
    assert len(ordered) == N - 1 and set(ordered) == set(edges_tup_orig)
    return np.asarray(ordered, dtype=np.int64), np.asarray(sens_ordered, dtype=np.float64)


def run_v91_warm_upgrade(prob: dict, v91: dict, deadline: float, tag: str = "P8_V91_warm_5slots") -> dict:
    """Mission 2A: Warm-start directly from verified V91 word-table (e2=19.9988, lam_eff=46.8616),
    upgrade ONLY expensive uncoded slots k=11,7,5,1,0 to parity-coded while letting continuous prefix 0..5*k-1 co-adapt
    AND preserving exact V91 k=12..14 or re-locking k=14..0 from V91's exact decoded theta!"""
    t_m = time.time()
    aw0 = v91["actual_w"].copy()
    w0 = v91["arrays"]["W"].copy()
    W_nat0 = v91["arrays"]["H2_I"] - np.sum(w0, axis=1)
    R, B, C = w0.shape
    N = prob["N"]
    L_gauge = v91["L_gauge"]
    edges = v91["edges"]
    A = N + R * B
    L_rows_all = build_L_gauge_rows(L_gauge, A, N)
    L_rows_2b = L_rows_all[N:]

    # Build V91 decoded continuous theta & re-encode cleanly with gauge (identical to aw0/64 modulo signs)
    u0_2b = dfthc_math.reconstruct_u_vectors(aw0[N:] / 64.0, edges).reshape(R, B, N)
    theta_cur = encode_givens_with_gauge(u0_2b.reshape(-1, N), edges, L_rows_2b).reshape(R, B, N - 1)
    # Lock k=12, 13, 14 IDENTICAL to V91's verified cur words so banked KMB reuse works or only adapt 0..59!
    aw_1b = aw0[:N].copy()
    aw_2b = aw0[N:].copy()
    frozen_cols = np.zeros(N - 1, dtype=bool)
    for k in (14, 13, 12):
        theta_cur[:, :, 5*k:5*k+5] = aw_2b[:, 5*k:5*k+5].reshape(R, B, 5) / 64.0
        frozen_cols[5*k:5*k+5] = True

    # Relax prefix 0..59 continuously while keeping 60..74 frozen to absorb k=11 upgrade!
    theta_cur = re_gauge_free_prefix(theta_cur, 60, edges, L_rows_2b, N)
    w_cur = w0.copy()
    theta_cur, w_cur, ev_pre = theta_lbfgs_pure2b(prob, theta_cur, frozen_cols, w_cur, edges_tup=EDGES_TUP, max_iter=200, history_size=50)
    theta_cur = re_gauge_free_prefix(theta_cur, 60, edges, L_rows_2b, N)
    u_pre = dfthc_math.reconstruct_u_vectors(theta_cur.reshape(-1, N - 1), edges).reshape(R, B, N)
    e2_rel, _ = eval_2b_fast(prob, u_pre, w_cur)
    print(f"\n=== [{tag}] Relaxed prefix 0..59 (k=12..14 kept V91) ({ev_pre} evs, {time.time()-t_m:.1f}s) e2={e2_rel:.4f} mHa ===", flush=True)

    # Note: because k=12..14 are V91's exact words (b0 in cur_12 = cur_11_v91 ^ BL_12), wait:
    # V91's k=12 has delta_12 = cur_12 ^ aw0_11 with r0=5, r1=1! If we change aw_11, delta_12 loses its BL unless we match!
    # Therefore: in Mission 2A, snap k=11 in delta mode against aw0[:, 5*12:5*13] (`next`!) NO: simpler! Re-lock k=11..0 with delta_k?
    # Better: snap k=11 preserving cur_11's low bits = (aw0_11 & 1) where needed, NO -> if we instead adapt k=14..0 from relaxed V91,
    # Wait: relaxing ALL 75 cols of V91 for 150 L-BFGS iters gives e2 ~ 13-14 mHa cleanly, then adaptive_leaf2root keeps k=12..14 upgraded too!
    # Here test keeping k=12..14 from V91 vs FULL V91-relaxed L2R? Notice Mission 2A keeps V91's EXACT k=2,3,4,6,8,9,10 patterns OR upgrades k=11,7,5,1,0 in cur-mode if k=12..14 re-snaps!
    # Let's snap k=11..0 monotonically in cur-mode (and re-snap k=12..14 if needed, Wait: let's lock k=14..0 cleanly starting from e2_rel ~ 13.5 mHa!).
    # Wait: if k=12..14 are V91's aw0, changing k=11 changes delta_12 = cur_12 ^ cur_11! So let's just lock k=11..0 in cur-mode ONLY AFTER snapping k=14..12 cleanly too OR lock k=11=cur(5,2) -> and recompute exact delta_12 plane_rk!
    # Cleanest math: relax k=0..11 ONLY, AND on k=11 match (aw_11 & 1) to (aw0_11 & 1) (preserving delta_12 b0=BL AND making cur_11=BL? No, aw0_11 doesn't have b0=BL!).
    # So instead, relax k=12..14 too! After 1 L-BFGS block on V91 (starting from e2=19.99), V91's own relaxed weights + vectors reach ~13 mHa in 30s!
    # Test BOTH: first try locking k=11..0 preserving ONLY bits 0 of aw0 on k=12? No, simply run adaptive_leaf2root_parity_run from V91_relaxed_cont!
    theta_all_free = encode_givens_with_gauge(u0_2b.reshape(-1, N), edges, L_rows_2b).reshape(R, B, N - 1)
    frozen_none = np.zeros(N - 1, dtype=bool)
    theta_all_free, w_rel, ev2 = theta_lbfgs_pure2b(prob, theta_all_free, frozen_none, w0.copy(), edges_tup=EDGES_TUP, max_iter=250, history_size=60)
    u_rel = dfthc_math.reconstruct_u_vectors(theta_all_free.reshape(-1, N - 1), edges).reshape(R, B, N)
    e2_r, _ = eval_2b_fast(prob, u_rel, w_rel)
    print(f"  [{tag}] Relaxed full V91 continuous seed ({ev2} evs): e2={e2_r:.4f} mHa", flush=True)
    # Now use V91's exact plane-rank budget PLUS upgrade k=11,7,5,1,0 to r0=5, r1=1..2!
    r0_tgt = [5] * 15
    r1_tgt = [0, 1, 1, 2, 1, 2, 1, 2, 1, 2, 2, 2, 2, 2, 2]
    r2_tgt = [0] * 15
    return adaptive_leaf2root_parity_run(
        prob, v91, u_rel, w_rel, edges, C, r0_tgt, r1_tgt, r2_tgt, tag, deadline, e2_cap_mid=18.9, e2_cap_root=19.4,
    )


def main():
    t0 = time.time()
    prob = build_problem()
    v91 = unpack_v91_from_aaron(OUT)
    U_cont, W_cont = load_v91_cont()
    results = []

    # Mission 2A: Warm upgrade inside V91 basin
    r2a = run_v91_warm_upgrade(prob, v91, t0 + 55.0 * 60.0, "P8_V91_warm_5slots")
    results.append(r2a)
    (OUT / "summary.json").write_text(json.dumps({"results": results, "elapsed_s": round(time.time() - t0, 1)}, indent=2))

    # Build sensitivity-sorted valid topological tree (with fixed L_gauge encoding!)
    edges_sorted, sens_sorted = sort_tree_by_sensitivity(U_cont, W_cont, v91["edges"], v91["L_gauge"])
    print(f"\n[SORTED TREE] root5 sens={sens_sorted[:5].round(2).tolist()} | leaf15 sens={sens_sorted[-15:].round(4).tolist()}", flush=True)

    # Missions 2B & 2C: Sorted Tree C=45 & C=46 with aggressive tail parity checks!
    r0_st = [3, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]
    r1_st = [0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 5, 5]
    r2_st = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4]
    for tag, C_tgt, end_min in [
        ("P8_SortedTree_C45", 45, 118.0),
        ("P8_SortedTree_C46", 46, 182.0),
    ]:
        if time.time() > t0 + 180.0 * 60.0:
            break
        rec = adaptive_leaf2root_parity_run(
            prob, v91, U_cont, W_cont, edges_sorted, C_tgt, r0_st, r1_st, r2_st, tag, t0 + end_min * 60.0,
            e2_cap_mid=18.8, e2_cap_root=19.4,
        )
        results.append(rec)
        (OUT / "summary.json").write_text(json.dumps({"sens_sorted": sens_sorted.tolist(), "results": results, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"DONE LANE 2 PHASE 8 in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''


LANE4_MAIN = r'''
def calibrate_sel10_h20(v91: dict) -> list[dict]:
    """Part A: Benchmark h8_standalone_brot in sel=10 (H20 20-mixed-cache mode!) on synthetic A=931 (9,95,48) and A=866 (10,79,46)."""
    h8 = ensure_h8_imported()
    L_gauge = v91["L_gauge"]
    cal = []
    for name, A in [("R9_B95_A931", 931), ("R10_B79_A866", 866)]:
        rng = np.random.default_rng(42 if A == 931 else 79)
        L_rows = build_L_gauge_rows(L_gauge, A, 76)
        # Synthetic random word table with b56 == L_gauge
        raw_base = np.zeros((A, 75), dtype=np.int64)
        for j in range(75):
            raw_base[:, j] = np.array([rng.choice(np.flatnonzero(GRID_B56 == int(L_rows[a, j]))) for a in range(A)], dtype=np.int64)
        for r0, r1, r2 in [(0, 0, 0), (5, 0, 0), (5, 2, 0), (5, 5, 0), (5, 5, 2), (5, 5, 5), (5, 5, 5)]:
            # Wait for last tuple do r3=5 (M=10): pass r2=5 and also zero bit3 separately for M=10!
            pass
        configs = [
            (0, 0, 0, 0),
            (5, 0, 0, 0),
            (5, 2, 0, 0),
            (5, 5, 0, 0),
            (5, 5, 2, 0),
            (5, 5, 5, 0),
            (5, 5, 5, 5),
        ]
        for r0, r1, r2, r3 in configs:
            aw_t = raw_base.copy()
            th5 = aw_t[:, 70:75] * (math.pi / 64.0)
            snap5, _ = snap_parity_batch(th5, aw_t[:, 65:70], np.ones((A, 5)), L_rows[:, 70:75], r0, r1, r2, mode="delta", n_restarts=8, seed=100+r0+r1+r2)
            if r3 == 5:
                # Zero bit 3 cleanly preserving bits 0..2 and b56: map each word to closest with (w>>3)&1 == (prev>>3)&1
                for j in range(5):
                    pb3 = (aw_t[:, 65 + j] >> 3) & 1
                    for a in range(A):
                        w0 = int(snap5[a, j])
                        rem3 = w0 & 7
                        bh = int(L_rows[a, 70 + j])
                        pool = [w for w in range(128) if (w & 7) == rem3 and ((w >> 3) & 1) == pb3[a] and GRID_B56[w] == bh]
                        snap5[a, j] = min(pool, key=lambda w: 1.0 - math.cos((w - w0) * math.pi / 64.0))
            aw_t[:, 70:75] = snap5
            rk = batch_plane_rank(aw_t, 14)
            ir, _, stats = h8.compile_slot(aw_t, 14, time_limit=22.0, seed=14, batch_size=5, brot=7, verbose=False)
            rec = dict(shape=name, A=A, r=(r0, r1, r2, r3), plane_rk=rk, toffolis=int(stats["toffolis"]),
                       hi=int(ir["meta"]["n_hi_caches"]), lo=int(ir["meta"]["n_low_caches"]),
                       mix=int(ir["meta"]["n_mixed_caches"]), prod=int(ir["meta"]["n_products"]), Q=int(stats["qubits"]))
            print(f"  [SEL10 CAL {name} r=({r0},{r1},{r2},{r3}) rk={rk:2d}] -> {rec['toffolis']} CCX (hi={rec['hi']} mix={rec['mix']} prod={rec['prod']} Q={rec['Q']})", flush=True)
            cal.append(rec)
    return cal


def polish_v91_expensive_slots(prob: dict, v91: dict, t0: float, deadline: float) -> dict:
    """Part B: Deep multi-seed h8_standalone_brot search on V91's 5 expensive slots k=0, 1, 5, 7, 11."""
    h8 = ensure_h8_imported()
    aw0 = v91["actual_w"]
    fam_dir = v91["fam_dir"]
    best_dir = OUT / "v91_polished" / "dfthcsos"
    best_dir.mkdir(parents=True, exist_ok=True)
    for k in range(15):
        (best_dir / f"angle_k_{k}.kmb").write_bytes((fam_dir / f"angle_k_{k}.kmb").read_bytes())
    (best_dir / "submission.npz").write_bytes((fam_dir / "submission.npz").read_bytes())

    inc_ccx = {}
    for k in range(15):
        c = km.Circuit.from_file(best_dir / f"angle_k_{k}.kmb", format="kmb")
        inc_ccx[k] = int(c.operation_statistics().num_toffoli_like)
    print(f"\n=== [V91 H8 POLISH START] G_pass={sum(inc_ccx.values())} inc={inc_ccx} ===", flush=True)

    attempts = [
        # (k, special_cols, max_classes, time_limit, seed)
        (11, [7, 14], [5, 5], 180.0, 1101),
        (11, [7, 11], [5, 5], 180.0, 1102),
        (11, [11, 14], [5, 5], 180.0, 1103),
        (0,  [7, 14], [4, 4], 180.0, 1001),
        (0,  [14],    [5],    180.0, 1002),
        (5,  [7, 14], [5, 5], 180.0, 5001),
        (5,  [7, 11], [5, 5], 180.0, 5002),
        (7,  [7, 14], [5, 5], 180.0, 7001),
        (7,  [11, 14], [5, 5], 180.0, 7002),
        (1,  [7, 14], [5, 5], 180.0, 1011),
        (1,  [7, 11], [5, 5], 180.0, 1012),
    ]
    logs = []
    any_improved = False
    for k, sc, mc, tl, seed in attempts:
        if time.time() + 180.0 > deadline:
            break
        ir, kmx_txt, stats = h8.compile_slot(
            aw0, k, special_cols=sc, max_classes=mc, time_limit=tl, seed=seed, batch_size=5, brot=7, verbose=False,
        )
        ccx_new = int(stats["toffolis"])
        improved = ccx_new < inc_ccx[k] and int(stats["qubits"]) <= 128
        print(f"  [POLISH k={k:2d} sc={sc} mc={mc} seed={seed}] ({time.time()-t0:6.1f}s) -> {ccx_new} CCX vs inc {inc_ccx[k]} {'*** NEW BEST ***' if improved else ''}", flush=True)
        logs.append({"k": k, "sc": sc, "mc": mc, "seed": seed, "ccx": ccx_new, "inc": inc_ccx[k], "improved": improved})
        if improved:
            p_kmx = OUT / f"tmp_k_{k}.kmx"
            p_kmb = best_dir / f"angle_k_{k}.kmb"
            p_kmx.write_text(kmx_txt, encoding="utf-8")
            c = km.Circuit.from_file(p_kmx, format="kmb" if False else "kmx")
            c.to_file(p_kmb, format="kmb")
            p_kmx.unlink()
            ccx_kmb = int(c.operation_statistics().num_toffoli_like)
            assert ccx_kmb == ccx_new
            inc_ccx[k] = ccx_kmb
            any_improved = True

    ver = None
    if any_improved:
        ver_proc = subprocess.run(
            [sys.executable, str(COMP / "verifiers" / "dfthcsos" / "verify.py"), str(best_dir)],
            capture_output=True, text=True,
        )
        print(f"  [POLISHED V91 OFFICIAL VERIFY] rc={ver_proc.returncode}\n{ver_proc.stdout}", flush=True)
        ver = {"rc": ver_proc.returncode, "stdout": ver_proc.stdout}
    return {"inc_ccx": inc_ccx, "sum_ccx": sum(inc_ccx.values()), "any_improved": any_improved, "attempts": logs, "verified": ver}


def main():
    t0 = time.time()
    prob = build_problem()
    v91 = unpack_v91_from_aaron(OUT)
    print("\n=== PART A: SEL=10 H20 LOADER CALIBRATION (A=931 & A=866) ===", flush=True)
    cal_sel10 = calibrate_sel10_h20(v91)
    (OUT / "summary.json").write_text(json.dumps({"cal_sel10": cal_sel10, "elapsed_s": round(time.time() - t0, 1)}, indent=2))

    print("\n=== PART B: V91 MULTI-SEED H8 POLISH ON k=0,1,5,7,11 ===", flush=True)
    pol = polish_v91_expensive_slots(prob, v91, t0, t0 + 178.0 * 60.0)
    (OUT / "summary.json").write_text(json.dumps({"cal_sel10": cal_sel10, "polish": pol, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"DONE LANE 4 PHASE 8 in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''


SPECS = [
    (
        "p8_v91_parity_leaf2root",
        "jiyujia/qcc-chem-p8-v91-parity-l2r-20261207",
        COMMON_HEADER + LANE1_MAIN,
        {"__V91_EDGES__": json.dumps(V91_EDGES), "__B64_H8__": B64_H8, "__B64_V91_CONT__": B64_V91_CONT},
    ),
    (
        "p8_sortedtree_and_v91_warm",
        "qingyu1232/qcc-chem-p8-sorted-warm-20261207",
        COMMON_HEADER + LANE2_MAIN,
        {"__V91_EDGES__": json.dumps(V91_EDGES), "__B64_H8__": B64_H8, "__B64_V91_CONT__": B64_V91_CONT},
    ),
    (
        "p8_sel10_h20_calib_and_v91_h8_polish",
        "ccjjllt/qcc-chem-p8-sel10-polish-20261207",
        COMMON_HEADER + LANE4_MAIN,
        {"__V91_EDGES__": json.dumps(V91_EDGES), "__B64_H8__": B64_H8},
    ),
]

for kdir, slug, body, subs in SPECS:
    d = HERE / kdir
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": slug,
        "title": slug.split("/", 1)[1],
        "code_file": "run_p8.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "dataset_sources": ["aaronflouro/vqcc-33-62172-bundle"],
        "kernel_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    src = body
    for k, v in subs.items():
        src = src.replace(k, v)
    out_py = d / "run_p8.py"
    out_py.write_text(src, encoding="utf-8")
    py_compile.compile(str(out_py), doraise=True)
    sz = out_py.stat().st_size
    assert sz < 900_000, f"Script too large: {sz}"
    print(f"Generated {out_py}: {sz:,} bytes ({sz/1024:.1f} KB) [py_compile OK]")

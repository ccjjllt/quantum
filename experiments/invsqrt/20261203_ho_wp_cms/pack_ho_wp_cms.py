#!/usr/bin/env python3
"""Pack and self-check Kaggle CPU 4-core CryptoMiniSat (pycryptosat threads=1) kernel:
   ccjjllt/qcc-inv-ho-wp-cms-20261203

Targets ALL newly discovered HO_Comp algebraic cuts (all exact on 18,137 reachable rows = all 3,133,452 inputs!):
  W0: STEP 6+7+8 out(q5,q6,q7,q24,h2,h3,v2,c2a) [currently 7.25 TE!] K=4,5,6 + STEP 2+6+7+8 [8.25 TE!] K=5,6
  W1: w2 = (~q24)&(q10^q26) (1 CCX, 0 INV!): Q (74 rows) K=1,2; p (311 rows) K=2; c0b (867 rows) K=2,3
  W2: w = 1^q24 (0 CCX, free q23, -0.984 TE v2!): c1a (2,267 rows, CEGAR) K=4,5,6 (free & fixed c0a,c0b0)
  W3: Joint (w, p) 2-output CEGAR (K=2,3) + Direct c2a (4,532 rows, replaces 12.00 TE!) K=5,6,7
"""
import base64
import gzip
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
HO_CARE = ROOT / "artifacts/20261202_joint_row_audit/kaggle_ho_q35_synth_out/ho_care_base.json"
KDIR = ROOT / "artifacts/20261203_ho_wp_cms/kaggle_ho_wp_cms"
ODIR = ROOT / "artifacts/20261203_ho_wp_cms/kaggle_ho_wp_cms_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

# Embed compressed ho_care_base.json (only ~60 KB gzipped!) so kernel is 100% self-contained!
raw_care = HO_CARE.read_bytes()
care_b64 = base64.b64encode(gzip.compress(raw_care, compresslevel=9)).decode("ascii")

KERNEL_SCRIPT = r'''#!/usr/bin/env python3
"""Kaggle CPU 4-core native-XOR CryptoMiniSat (pycryptosat threads=1) HO_Comp breakthrough solver.
Uses CEGAR + strict multiprocessing.Process timeouts + 100% full-18,137-row independent verification.
"""
import base64
import gzip
import json
import multiprocessing as mp
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
CARE_B64 = "__CARE_B64__"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_ho_data():
    d = json.loads(gzip.decompress(base64.b64decode(CARE_B64)).decode("utf-8"))
    wires = d["wires"]  # [2,3,4,5,6,7,8,9,10,11,12,13,14,24,26]
    rows = d["rows"]
    N = len(rows)
    masks = np.array([r[0] for r in rows], dtype=np.uint32)
    J_exp = np.array([r[1] for r in rows], dtype=np.uint8)

    def bit(k): return ((masks >> k) & 1).astype(np.uint8)
    q2=bit(0); q3=bit(1); q4=bit(2); q5=bit(3); q6=bit(4); q7=bit(5)
    q8=bit(6); q9=bit(7); q10=bit(8); q11=bit(9); q12=bit(10); q13=bit(11); q14=bit(12)
    q24=bit(13); q26=bit(14)
    h0=q11^q26; h1=q12^q26; h2=q13^q26; h3=q14^q26
    nq2=1^q2; nq3=1^q3; nq4=1^q4; nq5=1^q5; nq6=1^q6; nq7=1^q7; nq24=1^q24

    def maj(a, b, c): return (a & b) ^ ((a ^ b) & c)
    v2 = h3 & (1 ^ h1 ^ h2)
    v3 = h3 ^ ((1 ^ h2) & v2)
    c0a = maj(nq3, nq2, h0)
    s0 = nq3 ^ nq2 ^ h0
    h13 = h1 ^ h3
    c0b0 = s0 | h13

    def eval_from_c2a(c2a):
        c2b = maj(nq5, v2, nq24)
        s3  = nq6 ^ v3 ^ nq24
        c3a = maj(s3, c2a, c2b)
        c3b = maj(nq6, v3, nq24)
        s4  = nq7 ^ nq24
        return (nq7 & nq24) ^ maj(s4, c3a, c3b) ^ q24 ^ 1

    def eval_from_c1a(w, c1a):
        c1b = maj(nq4, h2, w)
        s2  = nq5 ^ v2 ^ nq24
        c2a = maj(s2, c1a, c1b)
        return eval_from_c2a(c2a)

    def eval_from_c0b(w, c0b):
        s1 = nq4 ^ h2 ^ w
        c1a = maj(s1, c0a, c0b)
        return eval_from_c1a(w, c1a)

    # Sanity check build_miracle_w4
    w4 = (1^q9) & (1^q10) & q26 & nq24
    c0b_w4 = maj(s0, h13, 1 ^ w4 ^ (w4 & (1 ^ q4 ^ q6 ^ h0 ^ h2 ^ v2)))
    c1a_w4 = maj(nq4 ^ h2 ^ w4, c0a, c0b_w4)
    c2a_w4 = maj(nq5 ^ v2 ^ nq24, c1a_w4, maj(nq4, h2, w4))
    assert np.all(eval_from_c2a(c2a_w4) == J_exp)

    # Raw features: [q2..q14, q24, q26] = 15, plus v2 (15), c0a (16), c0b0 (17)
    X_raw = np.column_stack([bit(k) for k in range(15)])  # (N, 15)
    X_17 = np.column_stack([X_raw, v2, c0a])              # (N, 17)
    X_18_w2 = np.column_stack([X_raw, v2, c0a, nq24 & (q10 ^ q26)])
    X_18_c0 = np.column_stack([X_raw, v2, c0a, c0b0])

    # Build datasets!
    ds = {}

    # 1. STEP 6+7+8: out(q5, q6, q7, q24, h2, h3, v2, c2a) — BOTH full 192 algebraic rows AND exact reachable rows!
    s678_full_X, s678_full_y = [], []
    for idx in range(256):
        b_q5, b_q6, b_q7, b_q24, b_h2, b_h3, b_v2, b_c2a = [(idx >> k) & 1 for k in range(8)]
        if b_v2 > b_h3:
            continue  # v2 <= h3 always!
        b_v3 = b_h3 ^ ((1 ^ b_h2) & b_v2)
        b_nq5, b_nq6, b_nq7, b_nq24 = 1^b_q5, 1^b_q6, 1^b_q7, 1^b_q24
        b_c2b = (b_nq5 & b_v2) ^ ((b_nq5 ^ b_v2) & b_nq24)
        b_s3  = b_nq6 ^ b_v3 ^ b_nq24
        b_c3a = (b_s3 & b_c2a) ^ ((b_s3 ^ b_c2a) & b_c2b)
        b_c3b = (b_nq6 & b_v3) ^ ((b_nq6 ^ b_v3) & b_nq24)
        b_s4  = b_nq7 ^ b_nq24
        b_out = (b_nq7 & b_nq24) ^ ((b_s4 & b_c3a) ^ ((b_s4 ^ b_c3a) & b_c3b)) ^ b_q24 ^ 1
        s678_full_X.append([b_q5, b_q6, b_q7, b_q24, b_h2, b_h3, b_v2, b_c2a])
        s678_full_y.append(b_out)
    ds["s678_full192"] = (
        ["q5", "q6", "q7", "q24", "h2", "h3", "v2", "c2a"],
        np.array(s678_full_X, dtype=np.uint8),
        np.array(s678_full_y, dtype=np.uint8),
    )

    # Exact reachable subset of s678 from ho_care_base (with c2a_w4)!
    s678_reach_map = {}
    for i in range(N):
        key = (int(q5[i]), int(q6[i]), int(q7[i]), int(q24[i]), int(h2[i]), int(h3[i]), int(v2[i]), int(c2a_w4[i]))
        if key in s678_reach_map:
            assert s678_reach_map[key] == int(J_exp[i])
        else:
            s678_reach_map[key] = int(J_exp[i])
    ds["s678_reach"] = (
        ["q5", "q6", "q7", "q24", "h2", "h3", "v2", "c2a"],
        np.array(list(s678_reach_map.keys()), dtype=np.uint8),
        np.array(list(s678_reach_map.values()), dtype=np.uint8),
    )

    # 2. STEP 2+6+7+8: out(q5, q6, q7, q24, h1, h2, h3, c2a) — 256 rows (absorbs v2 too! Currently 8.25 TE!)
    s2678_X, s2678_y = [], []
    for idx in range(256):
        b_q5, b_q6, b_q7, b_q24, b_h1, b_h2, b_h3, b_c2a = [(idx >> k) & 1 for k in range(8)]
        b_v2 = b_h3 & (1 ^ b_h1 ^ b_h2)
        b_v3 = b_h3 ^ ((1 ^ b_h2) & b_v2)
        b_nq5, b_nq6, b_nq7, b_nq24 = 1^b_q5, 1^b_q6, 1^b_q7, 1^b_q24
        b_c2b = (b_nq5 & b_v2) ^ ((b_nq5 ^ b_v2) & b_nq24)
        b_s3  = b_nq6 ^ b_v3 ^ b_nq24
        b_c3a = (b_s3 & b_c2a) ^ ((b_s3 ^ b_c2a) & b_c2b)
        b_c3b = (b_nq6 & b_v3) ^ ((b_nq6 ^ b_v3) & b_nq24)
        b_s4  = b_nq7 ^ b_nq24
        b_out = (b_nq7 & b_nq24) ^ ((b_s4 & b_c3a) ^ ((b_s4 ^ b_c3a) & b_c3b)) ^ b_q24 ^ 1
        s2678_X.append([b_q5, b_q6, b_q7, b_q24, b_h1, b_h2, b_h3, b_c2a])
        s2678_y.append(b_out)
    ds["s2678_full256"] = (
        ["q5", "q6", "q7", "q24", "h1", "h2", "h3", "c2a"],
        np.array(s2678_X, dtype=np.uint8),
        np.array(s2678_y, dtype=np.uint8),
    )

    # 3. w2 = (~q24) & (q10 ^ q26): Q (74 rows), p (311 rows), c0b (867 rows)
    w2 = nq24 & (q10 ^ q26)
    j0 = eval_from_c0b(w2, np.zeros(N, dtype=np.uint8))
    j1 = eval_from_c0b(w2, np.ones(N, dtype=np.uint8))
    care_c0b = (j0 != j1)
    req_c0b = np.where(j1 == J_exp, 1, 0).astype(np.uint8)
    assert np.all(np.where(req_c0b, j1, j0) == J_exp)

    # Q on w2==1 & s0!=h13: need1 (6) vs need0 (68)
    idx_q1 = np.where(care_c0b & (w2 == 1) & (s0 != h13) & (req_c0b == 1))[0]
    idx_q0 = np.where(care_c0b & (w2 == 1) & (s0 != h13) & (req_c0b == 0))[0]
    idx_q = np.concatenate([idx_q1, idx_q0])
    y_q = np.concatenate([np.ones(len(idx_q1), dtype=np.uint8), np.zeros(len(idx_q0), dtype=np.uint8)])
    vnames_17 = [f"q{q}" for q in wires] + ["v2", "c0a"]
    vnames_18w = vnames_17 + ["w2"]
    vnames_18c = vnames_17 + ["c0b0"]
    ds["w2_Q"] = (vnames_17, X_17[idx_q], y_q)

    # p unconstrained on s0!=h13: need1 (6) vs need0 (305)
    idx_p0 = np.where(care_c0b & (s0 != h13) & (((w2 == 0) & (req_c0b == 1)) | ((w2 == 1) & (req_c0b == 0))))[0]
    idx_p1 = np.where(care_c0b & (s0 != h13) & (((w2 == 0) & (req_c0b == 0)) | ((w2 == 1) & (req_c0b == 1))))[0]
    idx_p = np.concatenate([idx_p1, idx_p0])
    y_p = np.concatenate([np.ones(len(idx_p1), dtype=np.uint8), np.zeros(len(idx_p0), dtype=np.uint8)])
    ds["w2_p"] = (vnames_18w, X_18_w2[idx_p], y_p)

    # c0b directly on all 867 care rows (with w2)
    idx_c0b = np.where(care_c0b)[0]
    ds["w2_c0b"] = (vnames_18w, X_18_w2[idx_c0b], req_c0b[idx_c0b])

    # 4. w = 1 ^ q24 (0 CCX!): c1a on all 2,267 care rows!
    j0_1a = eval_from_c1a(nq24, np.zeros(N, dtype=np.uint8))
    j1_1a = eval_from_c1a(nq24, np.ones(N, dtype=np.uint8))
    care_1a = (j0_1a != j1_1a)
    req_1a = np.where(j1_1a == J_exp, 1, 0).astype(np.uint8)
    assert np.all(np.where(req_1a, j1_1a, j0_1a) == J_exp)
    idx_1a = np.where(care_1a)[0]
    ds["wnq24_c1a_raw"] = ([f"q{q}" for q in wires] + ["v2"], np.column_stack([X_raw, v2])[idx_1a], req_1a[idx_1a])
    ds["wnq24_c1a_with_c0"] = (vnames_18c, X_18_c0[idx_1a], req_1a[idx_1a])

    # 5. Direct c2a on all 4,532 care rows!
    j0_2a = eval_from_c2a(np.zeros(N, dtype=np.uint8))
    j1_2a = eval_from_c2a(np.ones(N, dtype=np.uint8))
    care_2a = (j0_2a != j1_2a)
    req_2a = np.where(j1_2a == J_exp, 1, 0).astype(np.uint8)
    assert np.all(np.where(req_2a, j1_2a, j0_2a) == J_exp)
    idx_2a = np.where(care_2a)[0]
    ds["direct_c2a"] = ([f"q{q}" for q in wires] + ["v2"], np.column_stack([X_raw, v2])[idx_2a], req_2a[idx_2a])

    # 6. Joint (w, p) 2-output partial spec (ok00, ok01, ok10, ok11)!
    # Output bits (w, p): allow ANY pair (w, p) where ok_{w}{p} == 1!
    A_val = h0.astype(np.int32) + h1 + 2*h2 + 5*h3 + 2*(h3&h1) + 4*(h3&h2) + 4*q24
    R_val = ((masks >> 1) & 31).astype(np.int32)
    q2_val = q2.astype(np.int32)
    ok00 = ((1 ^ (((R_val + q2_val + 34 - A_val) >> 5) & 1)) == J_exp).astype(np.uint8)
    ok01 = ((1 ^ (((R_val + q2_val + 34 - (A_val - 1)) >> 5) & 1)) == J_exp).astype(np.uint8)
    ok10 = ((1 ^ (((R_val + q2_val + 34 - (A_val + 1)) >> 5) & 1)) == J_exp).astype(np.uint8)
    ok11 = ((1 ^ (((R_val + q2_val + 34 - (A_val + 2)) >> 5) & 1)) == J_exp).astype(np.uint8)
    care_wp = np.where((ok00 & ok01 & ok10 & ok11) == 0)[0]
    ok_mat = np.column_stack([ok00[care_wp], ok01[care_wp], ok10[care_wp], ok11[care_wp]])
    ds["joint_wp"] = (vnames_17, X_17[care_wp], ok_mat)

    return ds


def eval_circuit_vec(X, gates, outs):
    """Vectorized evaluation on X (N, n_in) -> (N, n_out)."""
    N, n_in = X.shape
    K = len(gates)
    S = np.zeros((N, n_in + K), dtype=np.uint8)
    S[:, :n_in] = X
    for i, g in enumerate(gates):
        a = np.array(g["a"], dtype=np.uint8)
        b = np.array(g["b"], dtype=np.uint8)
        la = (a[0] ^ ((S[:, :n_in + i] @ a[1:]) & 1)).astype(np.uint8)
        rb = (b[0] ^ ((S[:, :n_in + i] @ b[1:]) & 1)).astype(np.uint8)
        S[:, n_in + i] = la & rb
    Y = np.zeros((N, len(outs)), dtype=np.uint8)
    for m, o in enumerate(outs):
        ov = np.array(o, dtype=np.uint8)
        Y[:, m] = (ov[0] ^ ((S @ ov[1:]) & 1)).astype(np.uint8)
    return Y


def _solve_1out_cegar(var_names, X, y, K, init_rows=128, batch_add=16, seed=42):
    """Exact native-XOR CryptoMiniSat CEGAR solver for 1-output K-AND XOR-AND circuit."""
    import pycryptosat

    t0 = time.time()
    N, n_in = X.shape
    rng = random.Random(seed)
    nv = [0]
    def new_var():
        nv[0] += 1
        return nv[0]

    S = pycryptosat.Solver(threads=1)
    def add_and(out, u, v):
        S.add_clause([-out, u]); S.add_clause([-out, v]); S.add_clause([out, -u, -v])

    a_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    b_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    c_sel = [new_var() for _ in range(1 + n_in + K)]
    for i in range(K):
        S.add_clause(a_sel[i][1:])
        S.add_clause(b_sel[i][1:])

    added = set()
    def add_row(r_idx):
        if r_idx in added: return
        added.add(r_idx)
        xr = X[r_idx]
        g_vars = [new_var() for _ in range(K)]
        for i in range(K):
            lv = new_var(); rv = new_var()
            lu = [lv, a_sel[i][0]]; lr = [rv, b_sel[i][0]]
            for j in range(n_in):
                if xr[j]: lu.append(a_sel[i][1 + j]); lr.append(b_sel[i][1 + j])
            for u in range(i):
                pl = new_var(); add_and(pl, a_sel[i][1 + n_in + u], g_vars[u]); lu.append(pl)
                pr = new_var(); add_and(pr, b_sel[i][1 + n_in + u], g_vars[u]); lr.append(pr)
            S.add_xor_clause(lu, False); S.add_xor_clause(lr, False)
            add_and(g_vars[i], lv, rv)
        lo = [c_sel[0]]
        for j in range(n_in):
            if xr[j]: lo.append(c_sel[1 + j])
        for u in range(K):
            po = new_var(); add_and(po, c_sel[1 + n_in + u], g_vars[u]); lo.append(po)
        S.add_xor_clause(lo, bool(y[r_idx]))

    if N <= init_rows:
        for i in range(N): add_row(i)
    else:
        idx1 = [int(i) for i in np.where(y == 1)[0]]
        idx0 = [int(i) for i in np.where(y == 0)[0]]
        rng.shuffle(idx1); rng.shuffle(idx0)
        n1 = min(len(idx1), init_rows // 2)
        n0 = min(len(idx0), init_rows - n1)
        for i in idx1[:n1] + idx0[:n0]: add_row(i)

    rounds = 0
    while True:
        rounds += 1
        sat, sol = S.solve()
        if not sat:
            return {"status": "UNSAT", "K": K, "seconds": round(time.time() - t0, 2), "rounds": rounds, "rows_used": len(added)}
        gates = [{"a": [1 if sol[v] else 0 for v in a_sel[i]], "b": [1 if sol[v] else 0 for v in b_sel[i]]} for i in range(K)]
        outs = [[1 if sol[v] else 0 for v in c_sel]]
        pred = eval_circuit_vec(X, gates, outs)[:, 0]
        bad = np.where(pred != y)[0]
        if len(bad) == 0:
            return {
                "status": "SAT", "K": K, "seconds": round(time.time() - t0, 2),
                "rounds": rounds, "rows_used": len(added), "var_names": list(var_names),
                "gates": gates, "outs": outs,
            }
        bad_list = [int(i) for i in bad]
        rng.shuffle(bad_list)
        for i in bad_list[:batch_add]: add_row(i)


def _solve_joint_wp_cegar(var_names, X, ok_mat, K, w_max_gate=None, init_rows=120, batch_add=16, seed=42):
    """Exact native-XOR CryptoMiniSat CEGAR solver for 2-output (w, p) partial spec ok_mat=(N,4) [ok00,ok01,ok10,ok11]."""
    import pycryptosat

    t0 = time.time()
    N, n_in = X.shape
    rng = random.Random(seed)
    nv = [0]
    def new_var():
        nv[0] += 1
        return nv[0]

    S = pycryptosat.Solver(threads=1)
    def add_and(out, u, v):
        S.add_clause([-out, u]); S.add_clause([-out, v]); S.add_clause([out, -u, -v])

    a_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    b_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    c_sel = [[new_var() for _ in range(1 + n_in + K)] for _ in range(2)]  # 0=w, 1=p
    for i in range(K):
        S.add_clause(a_sel[i][1:])
        S.add_clause(b_sel[i][1:])
    if w_max_gate is not None:
        for g in range(w_max_gate + 1, K):
            S.add_clause([-c_sel[0][1 + n_in + g]])

    added = set()
    def add_row(r_idx):
        if r_idx in added: return
        added.add(r_idx)
        xr = X[r_idx]
        g_vars = [new_var() for _ in range(K)]
        for i in range(K):
            lv = new_var(); rv = new_var()
            lu = [lv, a_sel[i][0]]; lr = [rv, b_sel[i][0]]
            for j in range(n_in):
                if xr[j]: lu.append(a_sel[i][1 + j]); lr.append(b_sel[i][1 + j])
            for u in range(i):
                pl = new_var(); add_and(pl, a_sel[i][1 + n_in + u], g_vars[u]); lu.append(pl)
                pr = new_var(); add_and(pr, b_sel[i][1 + n_in + u], g_vars[u]); lr.append(pr)
            S.add_xor_clause(lu, False); S.add_xor_clause(lr, False)
            add_and(g_vars[i], lv, rv)
        ow = new_var(); op = new_var()
        for m, ov in ((0, ow), (1, op)):
            lo = [ov, c_sel[m][0]]
            for j in range(n_in):
                if xr[j]: lo.append(c_sel[m][1 + j])
            for u in range(K):
                po = new_var(); add_and(po, c_sel[m][1 + n_in + u], g_vars[u]); lo.append(po)
            S.add_xor_clause(lo, False)
        # Forbid any (w, p) pair with ok == 0!
        ok00, ok01, ok10, ok11 = ok_mat[r_idx]
        if not ok00: S.add_clause([ow, op])
        if not ok01: S.add_clause([ow, -op])
        if not ok10: S.add_clause([-ow, op])
        if not ok11: S.add_clause([-ow, -op])

    # Prioritize rows with only 1 or 2 allowed pairs (like must_w1=25)!
    counts = ok_mat.sum(axis=1)
    order = np.argsort(counts)
    for i in order[:min(init_rows, N)]:
        add_row(int(i))

    rounds = 0
    while True:
        rounds += 1
        sat, sol = S.solve()
        if not sat:
            return {"status": "UNSAT", "K": K, "seconds": round(time.time() - t0, 2), "rounds": rounds, "rows_used": len(added)}
        gates = [{"a": [1 if sol[v] else 0 for v in a_sel[i]], "b": [1 if sol[v] else 0 for v in b_sel[i]]} for i in range(K)]
        outs = [[1 if sol[v] else 0 for v in c_sel[m]] for m in range(2)]
        Y = eval_circuit_vec(X, gates, outs)
        code = (Y[:, 0] << 1) | Y[:, 1]
        valid = ok_mat[np.arange(N), code]
        bad = np.where(valid == 0)[0]
        if len(bad) == 0:
            return {
                "status": "SAT", "K": K, "seconds": round(time.time() - t0, 2),
                "rounds": rounds, "rows_used": len(added), "var_names": list(var_names),
                "gates": gates, "outs": outs,
            }
        bad_list = [int(i) for i in bad]
        rng.shuffle(bad_list)
        for i in bad_list[:batch_add]: add_row(i)


def run_with_timeout(fn, args, timeout_s):
    q = mp.Queue()
    def _wrap():
        try: q.put(("OK", fn(*args)))
        except Exception as exc: q.put(("ERR", repr(exc)))
    p = mp.Process(target=_wrap)
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join(5)
        if p.is_alive(): p.kill(); p.join()
        return {"status": "TIMEOUT", "seconds": float(timeout_s)}
    if not q.empty():
        tag, payload = q.get()
        return payload if tag == "OK" else {"status": "ERR", "error": payload}
    return {"status": "ERR", "error": "empty_queue"}


def worker_main(wid, job_list, ds):
    results = {}
    for job in job_list:
        key, kind, dname, K, timeout_s, extra = job
        vnames, X, y = ds[dname]
        log(f"[W{wid}] START {key} ({dname}, N={len(X)}, in={len(vnames)}, K={K}, to={timeout_s}s)")
        if kind == "1out":
            res = run_with_timeout(_solve_1out_cegar, (vnames, X, y, K, extra.get("init", 128), extra.get("batch", 16), 42 + wid), timeout_s)
        elif kind == "wp":
            res = run_with_timeout(_solve_joint_wp_cegar, (vnames, X, y, K, extra.get("w_max_gate"), extra.get("init", 120), extra.get("batch", 16), 42 + wid), timeout_s)
        else:
            raise ValueError(kind)
        results[key] = res
        (OUT / f"worker_{wid}_results.json").write_text(json.dumps(results, indent=2))
        if res.get("status") == "SAT":
            (OUT / f"HIT_{key}.json").write_text(json.dumps(res, indent=2))
            log(f"[W{wid}] *** SAT VERIFIED {key} K={K} in {res['seconds']}s (rounds={res.get('rounds')}, rows={res.get('rows_used')})! ***")
        else:
            log(f"[W{wid}] {res.get('status')} {key} K={K} in {res.get('seconds')}s")
    return wid, results


def main():
    ds = load_ho_data()
    if "--self-check" in sys.argv:
        for k, (vn, X, y) in ds.items():
            print(f"{k:20s}: N={len(X):5d}, n_in={len(vn):2d}, y_shape={y.shape}")
        return

    log("Installing pycryptosat...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycryptosat"], check=True)
    import pycryptosat
    log(f"pycryptosat OK: {pycryptosat.__file__}")

    plan = {
        0: [
            ("s678_reach_K4",    "1out", "s678_reach",    4,  600, {"init": 256}),
            ("s678_reach_K5",    "1out", "s678_reach",    5, 2400, {"init": 256}),
            ("s678_full192_K5",  "1out", "s678_full192",  5, 2400, {"init": 256}),
            ("s2678_full256_K5", "1out", "s2678_full256", 5, 2400, {"init": 256}),
            ("s2678_full256_K6", "1out", "s2678_full256", 6, 3600, {"init": 256}),
        ],
        1: [
            ("w2_Q_K1",   "1out", "w2_Q",   1,  300, {"init": 128}),
            ("w2_Q_K2",   "1out", "w2_Q",   2,  600, {"init": 128}),
            ("w2_p_K2",   "1out", "w2_p",   2, 1800, {"init": 128, "batch": 16}),
            ("w2_c0b_K2", "1out", "w2_c0b", 2, 1800, {"init": 128, "batch": 16}),
            ("w2_c0b_K3", "1out", "w2_c0b", 3, 3600, {"init": 128, "batch": 16}),
        ],
        2: [
            ("wnq24_c1a_c0_K2",  "1out", "wnq24_c1a_with_c0", 2,  900, {"init": 128, "batch": 16}),
            ("wnq24_c1a_c0_K3",  "1out", "wnq24_c1a_with_c0", 3, 2400, {"init": 128, "batch": 16}),
            ("wnq24_c1a_c0_K4",  "1out", "wnq24_c1a_with_c0", 4, 3600, {"init": 128, "batch": 16}),
            ("wnq24_c1a_raw_K5", "1out", "wnq24_c1a_raw",     5, 3600, {"init": 128, "batch": 16}),
        ],
        3: [
            ("joint_wp_K2",       "wp",   "joint_wp",   2, 1800, {"init": 120, "batch": 16}),
            ("joint_wp_K3_w0",    "wp",   "joint_wp",   3, 2400, {"w_max_gate": 0, "init": 120, "batch": 16}),
            ("joint_wp_K3_w1",    "wp",   "joint_wp",   3, 2400, {"w_max_gate": 1, "init": 120, "batch": 16}),
            ("joint_wp_K3_free",  "wp",   "joint_wp",   3, 2400, {"init": 120, "batch": 16}),
            ("direct_c2a_K5",     "1out", "direct_c2a", 5, 2400, {"init": 128, "batch": 16}),
        ],
    }

    procs = []
    for wid, jobs in plan.items():
        p = mp.Process(target=worker_main, args=(wid, jobs, ds))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()

    summary = {}
    for wid in plan:
        fp = OUT / f"worker_{wid}_results.json"
        if fp.exists():
            summary[f"worker_{wid}"] = json.loads(fp.read_text())
    (OUT / "ho_wp_cms_summary.json").write_text(json.dumps(summary, indent=2))
    log("ALL 4 WORKERS DONE!")


if __name__ == "__main__":
    main()
'''

code = KERNEL_SCRIPT.replace("__CARE_B64__", care_b64)
(KDIR / "run_ho_wp_cms.py").write_text(code)
meta = {
    "id": "ccjjllt/qcc-inv-ho-wp-cms-20261203",
    "title": "qcc-inv-ho-wp-cms-20261203",
    "code_file": "run_ho_wp_cms.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
}
(KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(f"Packed kernel ({len(code)} bytes) to {KDIR}")
subprocess.run([sys.executable, str(KDIR / "run_ho_wp_cms.py"), "--self-check"], check=True)

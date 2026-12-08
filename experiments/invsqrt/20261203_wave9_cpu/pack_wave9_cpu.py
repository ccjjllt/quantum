#!/usr/bin/env python3
"""Pack and self-check Kaggle CPU 4-core CryptoMiniSat (pycryptosat threads=1) Wave-9 kernel:
   ccjjllt/qcc-inv-wave9-cpu-20261203

ZERO OVERLAP with wave8-cpu:
  - Worker 0: s678_reach (142 rows) K=6 sliding-window 3-ancilla (peb_k6_slide3) & K=6 shallow depth-2 (0.00 TE uncompute!)
              + s5678_reach (419 rows, absorbs c2a!) K=6 & K=7
  - Worker 1: s2678_reach (184 rows, absorbs v2!) K=6 with 3-ancilla pebbling constraints
  - Worker 2: 04d_PostPhaser CEGAR (pp1_K4 init=16, pp2_Y3_K4 init=16, pp2_full5_K4/5 init=16, pp2_full6_K5 init=16)
  - Worker 3: High-leverage hext=0 KMX windows (init=16 CEGAR):
              inv_25902_25984 (6->4/5), inv_25908_26002 (6->4/5), inv_25896_25943 (5->4),
              inv_28618_28716 (5->4), fwd_5523_5597 (6->5), fwd_8960_9035 (6->5)
"""
import base64
import gzip
import json
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
HO_CARE = ROOT / "artifacts/20261202_joint_row_audit/kaggle_ho_q35_synth_out/ho_care_base.json"
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
KDIR = ROOT / "artifacts/20261203_wave9_cpu/kaggle_wave9_cpu"
ODIR = ROOT / "artifacts/20261203_wave9_cpu/kaggle_wave9_cpu_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

ho_b64 = base64.b64encode(gzip.compress(HO_CARE.read_bytes(), 9)).decode("ascii")
prefix_text = "\n".join(KMX_PATH.read_text().splitlines()[:28800]) + "\n"
kmx_b64 = base64.b64encode(zlib.compress(prefix_text.encode("ascii"), 9)).decode("ascii")

KERNEL_SCRIPT = r'''#!/usr/bin/env python3
"""Wave-9 4-core CryptoMiniSat (threads=1, native XOR) + Small-Seed CEGAR."""
import base64
import gzip
import json
import multiprocessing as mp
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
HO_B64 = "__HO_B64__"
KMX_B64 = "__KMX_B64__"

PP2_PAIRS = [
    [1, 15], [2, 6], [3, 5], [4, 44], [5, 36], [6, 59], [7, 51], [8, 2],
    [9, 10], [11, 1], [12, 57], [13, 56], [14, 40], [15, 40], [16, 47], [17, 62],
    [18, 45], [20, 4], [21, 19], [22, 19], [23, 26], [24, 42], [26, 33], [29, 24],
    [30, 8], [32, 7], [33, 7], [34, 13], [35, 5], [36, 44], [38, 59], [40, 2],
    [42, 9], [43, 1], [45, 56], [46, 32], [48, 38], [49, 62], [50, 37], [51, 44],
    [53, 19], [55, 26], [56, 42], [57, 33], [58, 33], [61, 16], [62, 8],
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_datasets():
    d = json.loads(gzip.decompress(base64.b64decode(HO_B64)).decode("utf-8"))
    rows = d["rows"]
    N = len(rows)
    masks = np.array([r[0] for r in rows], dtype=np.uint32)
    J_exp = np.array([r[1] for r in rows], dtype=np.uint8)
    def bit(k): return ((masks >> k) & 1).astype(np.uint8)
    q2=bit(0); q3=bit(1); q4=bit(2); q5=bit(3); q6=bit(4); q7=bit(5)
    q9=bit(7); q10=bit(8); q11=bit(9); q12=bit(10); q13=bit(11); q14=bit(12)
    q24=bit(13); q26=bit(14)
    h0=q11^q26; h1=q12^q26; h2=q13^q26; h3=q14^q26
    nq2=1^q2; nq3=1^q3; nq4=1^q4; nq5=1^q5; nq24=1^q24
    def maj(a, b, c): return (a & b) ^ ((a ^ b) & c)
    v2 = h3 & (1 ^ h1 ^ h2)
    c0a = maj(nq3, nq2, h0)
    s0 = nq3 ^ nq2 ^ h0
    h13 = h1 ^ h3
    w4 = (1^q9) & (1^q10) & q26 & nq24
    c0b_w4 = maj(s0, h13, 1 ^ w4 ^ (w4 & (1 ^ q4 ^ q6 ^ h0 ^ h2 ^ v2)))
    c1a_w4 = maj(nq4 ^ h2 ^ w4, c0a, c0b_w4)
    c2a_w4 = maj(nq5 ^ v2 ^ nq24, c1a_w4, maj(nq4, h2, w4))

    m678, m2678, m5678 = {}, {}, {}
    for i in range(N):
        k1 = (int(q5[i]), int(q6[i]), int(q7[i]), int(q24[i]), int(h2[i]), int(h3[i]), int(v2[i]), int(c2a_w4[i]))
        m678[k1] = int(J_exp[i])
        k2 = (int(q5[i]), int(q6[i]), int(q7[i]), int(q24[i]), int(h1[i]), int(h2[i]), int(h3[i]), int(c2a_w4[i]))
        m2678[k2] = int(J_exp[i])
        k3 = (int(q4[i]), int(q5[i]), int(q6[i]), int(q7[i]), int(q24[i]), int(h2[i]), int(h3[i]), int(v2[i]), int(w4[i]), int(c1a_w4[i]))
        if k3 in m5678: assert m5678[k3] == int(J_exp[i])
        else: m5678[k3] = int(J_exp[i])

    # pp1 (64 rows)
    pp1_X, pp1_Y = [], []
    for m in range(64):
        u, a, b, c, d_b, e = [(m >> k) & 1 for k in range(6)]
        G1 = (a ^ d_b ^ 1) & b
        G2 = a & (b ^ c)
        G3 = (G2 ^ u ^ c) & (G1 ^ d_b ^ c)
        G4 = e & (G2 ^ G3 ^ a ^ b)
        G5 = c & (G1 ^ G2 ^ u)
        pp1_X.append([u, a, b, c, d_b, e])
        pp1_Y.append([G1 ^ G3 ^ G4 ^ G5 ^ b ^ e])

    ds = {
        "s678_reach": (["q5", "q6", "q7", "q24", "h2", "h3", "v2", "c2a"], np.array(list(m678.keys()), dtype=np.uint8), np.array([list(m678.values())], dtype=np.uint8).T),
        "s2678_reach": (["q5", "q6", "q7", "q24", "h1", "h2", "h3", "c2a"], np.array(list(m2678.keys()), dtype=np.uint8), np.array([list(m2678.values())], dtype=np.uint8).T),
        "s5678_reach": (["q4", "q5", "q6", "q7", "q24", "h2", "h3", "v2", "w4", "c1a"], np.array(list(m5678.keys()), dtype=np.uint8), np.array([list(m5678.values())], dtype=np.uint8).T),
        "pp1": (["u", "a", "b", "c", "d", "e"], np.array(pp1_X, dtype=np.uint8), np.array(pp1_Y, dtype=np.uint8)),
    }
    for tag, outs in (("pp2_Y3", [0, 1, 2]), ("pp2_full5", [0, 1, 2, 3, 4]), ("pp2_full6", [0, 1, 2, 3, 4, 5])):
        X2 = np.array([[(xm >> b) & 1 for b in range(6)] for xm, _ in PP2_PAIRS], dtype=np.uint8)
        Y2 = np.array([[(ym >> b) & 1 for b in outs] for _, ym in PP2_PAIRS], dtype=np.uint8)
        ds[tag] = (["x0", "x1", "x2", "x3", "x4", "x5"], X2, Y2)
    return ds


def extract_kmx_windows():
    lines = zlib.decompress(base64.b64decode(KMX_B64)).decode("ascii").splitlines()
    N_IN = 3133452
    W = (N_IN + 63) // 64
    xs = np.arange(1, N_IN + 1, dtype=np.uint32)
    xs_pad = np.zeros(W * 64, dtype=np.uint32)
    xs_pad[:N_IN] = xs
    xs_2d = xs_pad.reshape(W, 64)
    bit_shifts = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    valid_mask = np.full(W, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    rem = N_IN % 64
    if rem:
        valid_mask[-1] = (np.uint64(1) << np.uint64(rem)) - np.uint64(1)

    st = [np.zeros(W, dtype=np.uint64) for _ in range(36)]
    for b in range(22):
        bits = ((xs_2d >> np.uint32(b)) & np.uint32(1)).astype(np.uint64)
        st[b] = np.bitwise_or.reduce(bits * bit_shifts, axis=1)

    def unpack(arr):
        return np.unpackbits(arr.view(np.uint8), bitorder="little")[:N_IN]

    WINS = [
        ("inv_25902_25984", 25902, 25984),
        ("inv_25908_26002", 25908, 26002),
        ("inv_25896_25943", 25896, 25943),
        ("inv_28618_28716", 28618, 28716),
        ("fwd_5523_5597",   5523,  5597),
        ("fwd_8960_9035",   8960,  9035),
    ]
    cuts_needed = {a for _, a, _ in WINS} | {b for _, _, b in WINS}
    snaps = {}
    cbit_zero = {}
    cstack = []
    def c_active(toks):
        if any(not v for v in cstack): return False
        if "if" in toks: return bool(cbit_zero.get(toks[toks.index("if") + 1], 0))
        return True

    for pc, raw in enumerate(lines):
        if pc in cuts_needed:
            snaps[pc] = [st[q].copy() for q in range(36)]
        toks = raw.strip().split()
        if not toks: continue
        g = toks[0]
        if g == "PUSH_CONDITION": cstack.append(cbit_zero.get(toks[2], 0))
        elif g == "POP_CONDITION": cstack.pop()
        elif g == "BIT_INVERT":
            if c_active(toks): cbit_zero[toks[1]] = cbit_zero.get(toks[1], 0) ^ 1
        elif g == "HMR":
            if c_active(toks):
                st[int(toks[1][1:])][:] = 0
                cbit_zero[toks[2]] = 0
        elif g == "X":
            if c_active(toks): st[int(toks[1][1:])] ^= valid_mask
        elif g == "CX":
            if c_active(toks): st[int(toks[2][1:])] ^= st[int(toks[1][1:])]
        elif g == "CCX":
            if c_active(toks): st[int(toks[3][1:])] ^= (st[int(toks[1][1:])] & st[int(toks[2][1:])])
        elif g == "SWAP":
            if c_active(toks):
                a, b = int(toks[1][1:]), int(toks[2][1:])
                st[a], st[b] = st[b], st[a]
        elif g == "CSWAP":
            if c_active(toks):
                a, b, c = int(toks[1][1:]), int(toks[2][1:]), int(toks[3][1:])
                d = (st[b] ^ st[c]) & st[a]; st[b] ^= d; st[c] ^= d

    out = {}
    for name, a, b in WINS:
        touched = sorted({int(tok[1:]) for l in lines[a:b] for tok in l.split()[1:] if tok.startswith("q")})
        sa, sb = snaps[a], snaps[b]
        in_mat = np.column_stack([unpack(sa[q]) for q in touched])
        out_mat = np.column_stack([unpack(sb[q]) for q in touched])
        pk = np.zeros(N_IN, dtype=np.uint64)
        for i in range(len(touched)):
            pk |= (in_mat[:, i].astype(np.uint64) << np.uint64(i))
        _, first_idx = np.unique(pk, return_index=True)
        first_idx = np.sort(first_idx)
        X = in_mat[first_idx]
        Y_all = out_mat[first_idx]
        n_r = len(X)
        def pack_r(col):
            w = (n_r + 63) // 64
            p = np.pad(col, (0, w * 64 - n_r))
            return np.packbits(p.reshape(w, 64), axis=1, bitorder="little").view(np.uint64).ravel()
        pivs = []
        for c in [np.ones(n_r, dtype=np.uint8)] + [X[:, i] for i in range(len(touched))]:
            v = pack_r(c)
            for wi, bm, pv in pivs:
                if v[wi] & bm: v ^= pv
            nz = np.flatnonzero(v)
            if len(nz): wi = int(nz[0]); pivs.append((wi, np.uint64(int(v[wi]) & -int(v[wi])), v))
        nl_idx = []
        for i in range(len(touched)):
            v = pack_r(Y_all[:, i])
            for wi, bm, pv in pivs:
                if v[wi] & bm: v ^= pv
            if np.any(v): nl_idx.append(i)
        out[name] = ([f"q{q}" for q in touched], X, Y_all[:, nl_idx])
        log(f"  Window {name}: rows={n_r}, in={len(touched)}, nl_outs={[touched[i] for i in nl_idx]}")
    return out


def eval_circuit_vec(X, gates, outs):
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


def cms_cegar_solve(key, var_names, X, Y, K, zero_constraints=None, init_rows=32, batch_add=16, seed=42):
    import pycryptosat

    t0 = time.time()
    N, n_in = X.shape
    n_out = Y.shape[1]
    rng = random.Random(seed)
    nv = [0]
    def new_var():
        nv[0] += 1
        return nv[0]

    S = pycryptosat.Solver(threads=1)
    def add_and(out, u, v):
        S.add_clause([-out, u]); S.add_clause([-out, v]); S.add_clause([out, -u, -v])
    def fix0(var):
        S.add_clause([-var])

    a_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    b_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    c_sel = [[new_var() for _ in range(1 + n_in + K)] for _ in range(n_out)]
    for i in range(K):
        S.add_clause(a_sel[i][1:])
        S.add_clause(b_sel[i][1:])
    if zero_constraints is not None:
        zero_constraints(a_sel, b_sel, c_sel, n_in, K, fix0)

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
        for m in range(n_out):
            lo = [c_sel[m][0]]
            for j in range(n_in):
                if xr[j]: lo.append(c_sel[m][1 + j])
            for u in range(K):
                po = new_var(); add_and(po, c_sel[m][1 + n_in + u], g_vars[u]); lo.append(po)
            S.add_xor_clause(lo, bool(Y[r_idx, m]))

    if N <= init_rows:
        for i in range(N): add_row(i)
    else:
        for i in rng.sample(range(N), init_rows): add_row(i)

    rnd = 0
    while True:
        rnd += 1
        sat, sol = S.solve()
        if not sat:
            return {"status": "UNSAT", "K": K, "seconds": round(time.time() - t0, 2), "rounds": rnd, "rows_used": len(added)}
        gates = [{"a": [1 if sol[v] else 0 for v in a_sel[i]], "b": [1 if sol[v] else 0 for v in b_sel[i]]} for i in range(K)]
        outs = [[1 if sol[v] else 0 for v in c_sel[m]] for m in range(n_out)]
        Y_pred = eval_circuit_vec(X, gates, outs)
        bad = np.where(np.any(Y_pred != Y, axis=1))[0]
        if len(bad) == 0:
            return {
                "status": "SAT", "K": K, "seconds": round(time.time() - t0, 2),
                "rounds": rnd, "rows_used": len(added), "var_names": list(var_names),
                "gates": gates, "outs": outs,
            }
        pick = bad.tolist() if len(bad) <= batch_add else rng.sample(bad.tolist(), batch_add)
        for idx in pick:
            add_row(int(idx))
        if rnd <= 3 or rnd % 3 == 0:
            log(f"  [CEGAR {key} K={K}] rnd={rnd} bad={len(bad)}/{N} enc={len(added)} ({time.time()-t0:.1f}s)")


def run_with_timeout(key, args, timeout_s):
    q = mp.Queue()
    def _w():
        try:
            q.put(("OK", cms_cegar_solve(key, *args)))
        except Exception as exc:
            q.put(("ERR", repr(exc)))
    p = mp.Process(target=_w)
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join(5)
        if p.is_alive(): p.kill(); p.join()
        return {"status": "TIMEOUT", "K": args[3], "seconds": float(timeout_s)}
    if not q.empty():
        tag, payload = q.get()
        return payload if tag == "OK" else {"status": "ERR", "error": payload}
    return {"status": "ERR", "error": "empty_queue"}


def peb_k6_slide3(a_sel, b_sel, c_sel, n_in, K, fix0):
    """K=6 3-ancilla sliding window: v2 only in g0,g1; g0 not in g3..out; g1 not in g4..out; g2 not in g5..out!"""
    for g in (2, 3, 4, 5):
        fix0(a_sel[g][1 + 6]); fix0(b_sel[g][1 + 6])
    fix0(c_sel[0][1 + 6])
    for g in (3, 4, 5):
        fix0(a_sel[g][1 + n_in + 0]); fix0(b_sel[g][1 + n_in + 0])
    fix0(c_sel[0][1 + n_in + 0])
    for g in (4, 5):
        fix0(a_sel[g][1 + n_in + 1]); fix0(b_sel[g][1 + n_in + 1])
    fix0(c_sel[0][1 + n_in + 1])
    fix0(a_sel[5][1 + n_in + 2]); fix0(b_sel[5][1 + n_in + 2])
    fix0(c_sel[0][1 + n_in + 2])


def peb_k6_depth2_v2(a_sel, b_sel, c_sel, n_in, K, fix0):
    """K=6 depth-2+1: g0,g1,g2 independent (v2 only in g0), g3,g4 read g0..g2 (no v2), g5/out reads g3,g4!"""
    for g in (1, 2, 3, 4, 5):
        fix0(a_sel[g][1 + 6]); fix0(b_sel[g][1 + 6])
    fix0(c_sel[0][1 + 6])
    for g in (1, 2):
        for prev in range(g):
            fix0(a_sel[g][1 + n_in + prev]); fix0(b_sel[g][1 + n_in + prev])
    fix0(a_sel[4][1 + n_in + 3]); fix0(b_sel[4][1 + n_in + 3])
    for prev in (0, 1, 2):
        fix0(a_sel[5][1 + n_in + prev]); fix0(b_sel[5][1 + n_in + prev])
        fix0(c_sel[0][1 + n_in + prev])


def peb_2678_k6_slide3(a_sel, b_sel, c_sel, n_in, K, fix0):
    """s2678_reach (no v2!) K=6 3-ancilla sliding window: g_i only reads g_{i-2}, g_{i-1}!"""
    for g in range(K):
        for prev in range(max(0, g - 2)):
            fix0(a_sel[g][1 + n_in + prev]); fix0(b_sel[g][1 + n_in + prev])
    for prev in range(K - 2):
        fix0(c_sel[0][1 + n_in + prev])


def worker_main(wid, job_list):
    results = {}
    for key, vnames, X, Y, K, constr, init_r, to_s in job_list:
        log(f"[W{wid}] START {key} (rows={len(X)}, in={X.shape[1]}, out={Y.shape[1]}, K={K}, init={init_r}, to={to_s}s)")
        res = run_with_timeout(key, (vnames, X, Y, K, constr, init_r, 16, to_s), to_s)
        results[key] = res
        (OUT / f"worker_{wid}_results.json").write_text(json.dumps(results, indent=2))
        if res.get("status") == "SAT":
            (OUT / f"HIT_{key}.json").write_text(json.dumps(res, indent=2))
            log(f"[W{wid}] *** SAT VERIFIED {key} K={K} in {res['seconds']}s! SAVED HIT_{key}.json ***")
        else:
            log(f"[W{wid}] {res.get('status')} {key} K={K} in {res.get('seconds')}s")


def main():
    ds = build_datasets()
    if "--self-check" in sys.argv:
        for k, (vn, X, Y) in ds.items():
            print(f"{k:14s}: rows={len(X):3d}, in={X.shape[1]}, out={Y.shape[1]} {vn}")
        return

    log("Installing pycryptosat...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycryptosat"], check=True)
    wins = extract_kmx_windows()

    s678_vn, s678_X, s678_Y = ds["s678_reach"]
    s2678_vn, s2678_X, s2678_Y = ds["s2678_reach"]
    s5678_vn, s5678_X, s5678_Y = ds["s5678_reach"]

    plan = {
        0: [
            ("s678_peb_k6_slide3", s678_vn,  s678_X,  s678_Y,  6, peb_k6_slide3,    48, 2400),
            ("s678_peb_k6_d2",     s678_vn,  s678_X,  s678_Y,  6, peb_k6_depth2_v2, 48, 2400),
            ("s5678_reach_K6",     s5678_vn, s5678_X, s5678_Y, 6, None,             48, 2400),
            ("s5678_reach_K7",     s5678_vn, s5678_X, s5678_Y, 7, None,             48, 2400),
        ],
        1: [
            ("s2678_peb_k6_slide3", s2678_vn, s2678_X, s2678_Y, 6, peb_2678_k6_slide3, 48, 4800),
            ("s2678_reach_K6_i24",  s2678_vn, s2678_X, s2678_Y, 6, None,               24, 4800),
        ],
        2: [
            ("pp1_K4_cegar",       ds["pp1"][0],       ds["pp1"][1],       ds["pp1"][2],       4, None, 16, 1200),
            ("pp2_Y3_K4_cegar",    ds["pp2_Y3"][0],    ds["pp2_Y3"][1],    ds["pp2_Y3"][2],    4, None, 16, 1800),
            ("pp2_full5_K4_cegar", ds["pp2_full5"][0], ds["pp2_full5"][1], ds["pp2_full5"][2], 4, None, 16, 1800),
            ("pp2_full5_K5_cegar", ds["pp2_full5"][0], ds["pp2_full5"][1], ds["pp2_full5"][2], 5, None, 16, 2400),
            ("pp2_full6_K5_cegar", ds["pp2_full6"][0], ds["pp2_full6"][1], ds["pp2_full6"][2], 5, None, 16, 2400),
        ],
        3: [
            ("inv_25902_25984_K4", wins["inv_25902_25984"][0], wins["inv_25902_25984"][1], wins["inv_25902_25984"][2], 4, None, 16, 1800),
            ("inv_25902_25984_K5", wins["inv_25902_25984"][0], wins["inv_25902_25984"][1], wins["inv_25902_25984"][2], 5, None, 16, 1800),
            ("inv_25908_26002_K4", wins["inv_25908_26002"][0], wins["inv_25908_26002"][1], wins["inv_25908_26002"][2], 4, None, 16, 1800),
            ("inv_25896_25943_K4", wins["inv_25896_25943"][0], wins["inv_25896_25943"][1], wins["inv_25896_25943"][2], 4, None, 16, 1800),
            ("inv_28618_28716_K4", wins["inv_28618_28716"][0], wins["inv_28618_28716"][1], wins["inv_28618_28716"][2], 4, None, 16, 1800),
            ("fwd_5523_5597_K5",   wins["fwd_5523_5597"][0],   wins["fwd_5523_5597"][1],   wins["fwd_5523_5597"][2],   5, None, 16, 1800),
            ("fwd_8960_9035_K5",   wins["fwd_8960_9035"][0],   wins["fwd_8960_9035"][1],   wins["fwd_8960_9035"][2],   5, None, 16, 1800),
        ],
    }

    procs = [mp.Process(target=worker_main, args=(wid, jobs)) for wid, jobs in plan.items()]
    for p in procs: p.start()
    for p in procs: p.join()
    log("ALL WAVE-9 WORKERS COMPLETE!")


if __name__ == "__main__":
    main()
'''

(KDIR / "run_wave9_cpu.py").write_text(
    KERNEL_SCRIPT.replace("__HO_B64__", ho_b64).replace("__KMX_B64__", kmx_b64)
)
(KDIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ccjjllt/qcc-inv-wave9-cpu-20261203",
    "title": "qcc-inv-wave9-cpu-20261203",
    "code_file": "run_wave9_cpu.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}, indent=2))
print(f"Packed {KDIR / 'run_wave9_cpu.py'} ({(KDIR / 'run_wave9_cpu.py').stat().st_size} bytes)")
subprocess.run([sys.executable, str(KDIR / "run_wave9_cpu.py"), "--self-check"], check=True)

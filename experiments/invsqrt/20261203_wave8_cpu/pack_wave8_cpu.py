#!/usr/bin/env python3
"""Pack and self-check Kaggle CPU 4-core CryptoMiniSat (pycryptosat threads=1) Wave-8 kernel:
   ccjjllt/qcc-inv-wave8-cpu-20261203

Targets:
  - Worker 0: Pebble-constrained s678_reach (142 rows) K=5 & K=6 (guaranteed <=6.50 TE vs 8.1875 TE!)
  - Worker 1: s2678_reach (184 rows, absorbs v2!) K=5 & K=6 (gives 3 free ancillas q22,q27,q30!)
  - Worker 2: q35_care_base (191 rows, 8->1) K=4,5,6 (unlocks q35 wire-parking for 13 rows of 05_InvDiv2!)
              + ho1_W K=7,8 with init_rows=24 CEGAR (pack_ho1_w_cms used all 128 rows without CEGAR!)
  - Worker 3: Small-seed (init_rows=16) CEGAR on ho1_6878_6949 (4->3), uisqrt_904_971 (5->4),
              inv_25908_25956 (3->2), inv_25914_25984 (4->2/3), pp2_Y3 (K=4), pp2_full6 (K=5)!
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
Q35_CARE = ROOT / "artifacts/20261202_joint_row_audit/kaggle_ho_q35_synth_out/q35_care_base.json"
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
KDIR = ROOT / "artifacts/20261203_wave8_cpu/kaggle_wave8_cpu"
ODIR = ROOT / "artifacts/20261203_wave8_cpu/kaggle_wave8_cpu_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

ho_b64 = base64.b64encode(gzip.compress(HO_CARE.read_bytes(), 9)).decode("ascii")
q35_b64 = base64.b64encode(gzip.compress(Q35_CARE.read_bytes(), 9)).decode("ascii")
# Only need prefix [:26100] of KMX for 01b, 02c, and [25908..26002)!
prefix_text = "\n".join(KMX_PATH.read_text().splitlines()[:26100]) + "\n"
kmx_b64 = base64.b64encode(zlib.compress(prefix_text.encode("ascii"), 9)).decode("ascii")

KERNEL_SCRIPT = r'''#!/usr/bin/env python3
"""Wave-8 4-core CryptoMiniSat (threads=1, native XOR) + Pebble-Constrained CEGAR."""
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
Q35_B64 = "__Q35_B64__"
KMX_B64 = "__KMX_B64__"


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

    # s678_reach (142 rows)
    m678 = {}
    for i in range(N):
        k = (int(q5[i]), int(q6[i]), int(q7[i]), int(q24[i]), int(h2[i]), int(h3[i]), int(v2[i]), int(c2a_w4[i]))
        if k in m678: assert m678[k] == int(J_exp[i])
        else: m678[k] = int(J_exp[i])

    # s2678_reach (184 rows, absorbs v2!)
    m2678 = {}
    for i in range(N):
        k = (int(q5[i]), int(q6[i]), int(q7[i]), int(q24[i]), int(h1[i]), int(h2[i]), int(h3[i]), int(c2a_w4[i]))
        if k in m2678: assert m2678[k] == int(J_exp[i])
        else: m2678[k] = int(J_exp[i])

    # q35_care_base (191 rows)
    q35d = json.loads(gzip.decompress(base64.b64decode(Q35_B64)).decode("utf-8"))
    X35 = np.array([[(x >> k) & 1 for k in range(8)] for x, _ in q35d["rows"]], dtype=np.uint8)
    y35 = np.array([yv for _, yv in q35d["rows"]], dtype=np.uint8)

    # ho1_W (128 rows, 6 outs)
    rows_w_X, rows_w_Y = [], []
    for idx in range(128):
        x, y, z, h, g, j, t = [(idx >> k) & 1 for k in range(7)]
        r4 = 3 + 5 * z + (1 + 2 * z) * (x + 2 * y)
        r5 = 12 + (1 - 2 * t) * h * (1 + g + g * j)
        W = r4 + r5
        rows_w_X.append([x, y, z, h, g, j, t])
        rows_w_Y.append([(W >> b) & 1 for b in range(6)])

    return {
        "s678_reach": (["q5", "q6", "q7", "q24", "h2", "h3", "v2", "c2a"], np.array(list(m678.keys()), dtype=np.uint8), np.array([list(m678.values())], dtype=np.uint8).T),
        "s2678_reach": (["q5", "q6", "q7", "q24", "h1", "h2", "h3", "c2a"], np.array(list(m2678.keys()), dtype=np.uint8), np.array([list(m2678.values())], dtype=np.uint8).T),
        "q35_care": ([f"q{q}" for q in q35d["wires"]], X35, y35.reshape(-1, 1)),
        "ho1_W": (["x", "y", "z", "h", "g", "j", "t"], np.array(rows_w_X, dtype=np.uint8), np.array(rows_w_Y, dtype=np.uint8)),
    }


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
        ("ho1_6878_6949", 6878, 6949, 3),
        ("uisqrt_904_971", 904, 971, 4),
        ("inv_25908_25956", 25908, 25956, 2),
        ("inv_25914_25984", 25914, 25984, 3),
    ]
    cuts_needed = {a for _, a, _, _ in WINS} | {b for _, _, b, _ in WINS}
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
    for name, a, b, Kt in WINS:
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
        # Nonlinear outputs only
        n_r = len(X)
        in_cols = [np.ones(n_r, dtype=np.uint8)] + [X[:, i] for i in range(len(touched))]
        def pack_r(col):
            w = (n_r + 63) // 64
            p = np.pad(col, (0, w * 64 - n_r))
            return np.packbits(p.reshape(w, 64), axis=1, bitorder="little").view(np.uint64).ravel()
        pivs = []
        for c in in_cols:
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
        out[name] = ([f"q{q}" for q in touched], X, Y_all[:, nl_idx], Kt, [touched[i] for i in nl_idx])
        log(f"  Window {name}: rows={n_r}, in={len(touched)}, nl_outs={[touched[i] for i in nl_idx]}, K_target={Kt}")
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


def cms_cegar_solve(key, var_names, X, Y, K, zero_constraints=None, init_rows=32, batch_add=16, timeout_s=1800.0, seed=42):
    """
    zero_constraints: optional callable(a_sel, b_sel, c_sel, n_in, K, fix_zero_fn)
    that fixes certain coefficients to 0 to enforce ancilla-pebbling schedules!
    """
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


# Pebble constraints for s678_reach (var 6 = v2!):
def peb_k5_clean_v2(a_sel, b_sel, c_sel, n_in, K, fix0):
    """v2 (idx 6) ONLY in g0, g1; g0 ONLY enters g1, g2 (not g3, g4, out); g1 NOT in g4, out!"""
    for g in (2, 3, 4):
        fix0(a_sel[g][1 + 6]); fix0(b_sel[g][1 + 6])
    fix0(c_sel[0][1 + 6])
    # g0 not in g3, g4, out -> g0 can be freed after g2 or after g1 if not in g2!
    for g in (3, 4):
        fix0(a_sel[g][1 + n_in + 0]); fix0(b_sel[g][1 + n_in + 0])
    fix0(c_sel[0][1 + n_in + 0])
    fix0(a_sel[4][1 + n_in + 1]); fix0(b_sel[4][1 + n_in + 1])
    fix0(c_sel[0][1 + n_in + 1])


def peb_k5_serial_3anc(a_sel, b_sel, c_sel, n_in, K, fix0):
    """g0 NOT using v2 (0 TE uncompute!); v2 ONLY in g1; g0 NOT in g3,g4,out; g1 NOT in g4,out; g2 NOT in out!"""
    fix0(a_sel[0][1 + 6]); fix0(b_sel[0][1 + 6])
    for g in (2, 3, 4):
        fix0(a_sel[g][1 + 6]); fix0(b_sel[g][1 + 6])
    fix0(c_sel[0][1 + 6])
    for g in (3, 4):
        fix0(a_sel[g][1 + n_in + 0]); fix0(b_sel[g][1 + n_in + 0])
    fix0(c_sel[0][1 + n_in + 0])
    fix0(a_sel[4][1 + n_in + 1]); fix0(b_sel[4][1 + n_in + 1])
    fix0(c_sel[0][1 + n_in + 1])
    fix0(c_sel[0][1 + n_in + 2])


def peb_k6_tree(a_sel, b_sel, c_sel, n_in, K, fix0):
    """K=6 shallow tree: g0,g1 independent (no v2 in g0; v2 only in g1); g2,g3 read g0,g1 (no v2);
    g4 reads g2,g3 (no g0,g1,v2); g5/out reads g4 (no g0,g1,g2,v2)!"""
    # No v2 in g0, g2, g3, g4, g5, out
    for g in (0, 2, 3, 4, 5):
        fix0(a_sel[g][1 + 6]); fix0(b_sel[g][1 + 6])
    fix0(c_sel[0][1 + 6])
    # g1 independent of g0
    fix0(a_sel[1][1 + n_in + 0]); fix0(b_sel[1][1 + n_in + 0])
    # g3 independent of g2
    fix0(a_sel[3][1 + n_in + 2]); fix0(b_sel[3][1 + n_in + 2])
    # g4 does not read g0, g1
    for prev in (0, 1):
        fix0(a_sel[4][1 + n_in + prev]); fix0(b_sel[4][1 + n_in + prev])
    # g5 does not read g0, g1, g2
    for prev in (0, 1, 2):
        fix0(a_sel[5][1 + n_in + prev]); fix0(b_sel[5][1 + n_in + prev])
    # out does not read g0, g1, g2, g3
    for prev in (0, 1, 2, 3):
        fix0(c_sel[0][1 + n_in + prev])


def worker_main(wid, job_list):
    results = {}
    for key, vnames, X, Y, K, constr, init_r, to_s in job_list:
        log(f"[W{wid}] START {key} (rows={len(X)}, in={X.shape[1]}, out={Y.shape[1]}, K={K}, init={init_r}, to={to_s}s)")
        res = run_with_timeout(key, (vnames, X, Y, K, constr, init_r, 16, to_s, 20261203 + wid), to_s)
        results[key] = res
        (OUT / f"worker_{wid}_results.json").write_text(json.dumps(results, indent=2))
        if res.get("status") == "SAT":
            (OUT / f"HIT_{key}.json").write_text(json.dumps(res, indent=2))
            log(f"[W{wid}] *** SAT VERIFIED {key} K={K} in {res['seconds']}s! SAVED HIT_{key}.json ***")
        else:
            log(f"[W{wid}] {res.get('status')} {key} K={K} in {res.get('seconds')}s")
    return wid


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
    q35_vn, q35_X, q35_Y = ds["q35_care"]
    w_vn, w_X, w_Y = ds["ho1_W"]

    plan = {
        0: [
            ("s678_peb_k5_serial", s678_vn, s678_X, s678_Y, 5, peb_k5_serial_3anc, 64, 1800),
            ("s678_peb_k5_v2",     s678_vn, s678_X, s678_Y, 5, peb_k5_clean_v2,    64, 1800),
            ("s678_peb_k6_tree",   s678_vn, s678_X, s678_Y, 6, peb_k6_tree,        64, 3600),
        ],
        1: [
            ("s2678_reach_K5",     s2678_vn, s2678_X, s2678_Y, 5, None, 48, 3600),
            ("s2678_reach_K6",     s2678_vn, s2678_X, s2678_Y, 6, None, 48, 5400),
        ],
        2: [
            ("q35_care_K4",        q35_vn, q35_X, q35_Y, 4, None, 32, 600),
            ("q35_care_K5",        q35_vn, q35_X, q35_Y, 5, None, 32, 1800),
            ("q35_care_K6",        q35_vn, q35_X, q35_Y, 6, None, 48, 2400),
            ("ho1_W_K7_cegar",     w_vn,   w_X,   w_Y,   7, None, 24, 3600),
            ("ho1_W_K8_cegar",     w_vn,   w_X,   w_Y,   8, None, 24, 3600),
        ],
        3: [
            ("inv_25908_25956_K2", wins["inv_25908_25956"][0], wins["inv_25908_25956"][1], wins["inv_25908_25956"][2], 2, None, 16, 600),
            ("inv_25914_25984_K2", wins["inv_25914_25984"][0], wins["inv_25914_25984"][1], wins["inv_25914_25984"][2], 2, None, 16, 600),
            ("inv_25914_25984_K3", wins["inv_25914_25984"][0], wins["inv_25914_25984"][1], wins["inv_25914_25984"][2], 3, None, 16, 1800),
            ("ho1_6878_6949_K3",   wins["ho1_6878_6949"][0],   wins["ho1_6878_6949"][1],   wins["ho1_6878_6949"][2],   3, None, 16, 1800),
            ("uisqrt_904_971_K4",  wins["uisqrt_904_971"][0],  wins["uisqrt_904_971"][1],  wins["uisqrt_904_971"][2],  4, None, 16, 2400),
        ],
    }

    procs = [mp.Process(target=worker_main, args=(wid, jobs)) for wid, jobs in plan.items()]
    for p in procs: p.start()
    for p in procs: p.join()
    log("ALL WAVE-8 WORKERS COMPLETE!")


if __name__ == "__main__":
    main()
'''

(KDIR / "run_wave8_cpu.py").write_text(
    KERNEL_SCRIPT.replace("__HO_B64__", ho_b64).replace("__Q35_B64__", q35_b64).replace("__KMX_B64__", kmx_b64)
)
(KDIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ccjjllt/qcc-inv-wave8-cpu-20261203",
    "title": "qcc-inv-wave8-cpu-20261203",
    "code_file": "run_wave8_cpu.py",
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
print(f"Packed {KDIR / 'run_wave8_cpu.py'} ({(KDIR / 'run_wave8_cpu.py').stat().st_size} bytes)")
subprocess.run([sys.executable, str(KDIR / "run_wave8_cpu.py"), "--self-check"], check=True)

#!/usr/bin/env python3
"""Pack SAT Wave 4 for Colab CPU inv_sat1:
  1. PostPhaser Part 1 (6-var f(u,a,b,c,d,e), exact deg-5): ALL 3 exhaustive 4-AND DAGs (DAG1: 2+2->4->5, DAG2: 2->3->4->5, DAG3: 2->3 & 2 -> 5)!
     Each solves in seconds -> either banks -1.0 TE (-36 cost) OR proves MC(PP1)=5!
  2. PostPhaser Part 2 [11917..12089] (P2..P7, 6.25 TE -> 4.0 / 5.0 TE!!):
     Exact 47-state 6-bit target (Y19, Y20, Y21, M534, M535) with M536=q22^q30 linear!
     Wait: check BOTH (a) exact (Y19,Y20,Y21,M534,M535) at K=4, K=5 (keeps L12049..L12088 verbatim!)
     and (b) exact (Y19,Y20,Y21) + deferred D534/D535 up to deg<=2 in Y (also kills L12055 CCZ!).
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
OUT_DIR = ROOT / "artifacts/20261203_postphaser"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REACH_95 = [
    1, 2, 4, 7, 8, 9, 10, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31,
    32, 33, 34, 37, 39, 40, 43, 44, 46, 47, 48, 49, 50, 52, 53, 55, 56, 57, 58, 59, 60, 61, 62,
    64, 65, 67, 68, 69, 70, 73, 75, 77, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91, 92, 93,
    95, 96, 97, 98, 99, 100, 101, 102, 103, 105, 106, 109, 110, 112, 113, 115, 117, 118, 120, 121,
    122, 124, 125, 126,
]


def extract_pp2():
    lines = KMX_PATH.read_text().splitlines()
    in_w = [17, 21, 22, 27, 30, 34, 35]
    all_w = [17, 18, 19, 20, 21, 22, 27, 30, 34, 35]
    p2_in_w = [18, 21, 22, 27, 30, 35]
    sub = lines[11669:12089]
    p2_map = {}
    for st in REACH_95:
        q = {w: 0 for w in all_w}
        for k, w in enumerate(in_w): q[w] = (st >> k) & 1
        m3 = {}
        s_mid = None
        for off, l in enumerate(sub):
            ln = 11670 + off
            if ln == 11917:
                s_mid = sum(q[w] << k for k, w in enumerate(p2_in_w))
            tok = l.split(); op = tok[0]
            if "if" in tok: continue
            if op == "X": q[int(tok[1][1:])] ^= 1
            elif op == "CX": q[int(tok[2][1:])] ^= q[int(tok[1][1:])]
            elif op == "CCX": q[int(tok[3][1:])] ^= q[int(tok[1][1:])] & q[int(tok[2][1:])]
            elif op == "SWAP": u,v=int(tok[1][1:]),int(tok[2][1:]); q[u],q[v]=q[v],q[u]
            elif op == "HMR":
                w = int(tok[1][1:]); b = tok[2]
                if b in ("b534", "b535", "b536"): m3[b] = q[w]
                q[w] = 0
        # Output 6 bits: [Y19, Y20, Y21, M534, M535, M536]
        out_bits = [q[19], q[20], q[21], m3["b534"], m3["b535"], m3["b536"]]
        y_int = sum(b << k for k, b in enumerate(out_bits))
        if s_mid in p2_map:
            assert p2_map[s_mid] == y_int
        p2_map[s_mid] = y_int
    return sorted([[k, v] for k, v in p2_map.items()])


SCRIPT_BODY = r'''#!/usr/bin/env python3
"""SAT Wave 4 on Colab inv_sat1: PP1 exact 3-DAG 4-AND proof/search + PP2 (47-state, 6.25 -> 4/5 TE)!"""
import itertools
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycryptosat", "python-sat"], check=True)
import numpy as np
import pycryptosat

PP2_PAIRS = __PP2_PAIRS__
OUT = Path("/content/sat_wave4_out")
OUT.mkdir(parents=True, exist_ok=True)


def run_with_timeout(fn, args, timeout_s):
    q = mp.Queue()
    def _wrap():
        try: q.put(("OK", fn(*args)))
        except Exception as e: q.put(("ERR", repr(e)))
    p = mp.Process(target=_wrap)
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        return "TIMEOUT", None
    return q.get() if not q.empty() else ("ERR", "empty")


def _solve_pp1_dag(dag_name):
    """Exact 4-AND SAT for 6-var f(u,a,b,c,d,e) (deg 5 = abcde) restricted to one of the 3 EXHAUSTIVE deg-5 4-AND DAGs!
    Every 4-AND circuit producing a deg-5 function MUST be one of:
      DAG1 (Tree 2+2->4->5):
        g0 = L * L (deg 2)
        g1 = L * L (deg 2, independent of g0!)
        g2 = (g0 + L) * (g1 + L) (deg 4)
        g3 = (g2 + a0*g0 + a1*g1 + L) * L (deg 5)
      DAG2 (Chain 2->3->4->5):
        g0 = L * L (deg 2)
        g1 = (g0 + L) * L (deg 3)
        g2 = (g1 + a0*g0 + L) * L (deg 4)
        g3 = (g2 + a0*g0 + a1*g1 + L) * L (deg 5)
      DAG3 (Split 2->3, 2; 3*2->5):
        g0 = L * L (deg 2)
        g1 = (g0 + L) * L (deg 3)
        g2 = L * L (deg 2, independent of g0, g1!)
        g3 = (g1 + a0*g0 + L) * (g2 + b0*g0 + L) (deg 5)
    Notice g3 MUST appear in output C[g3]=1!
    """
    t0 = time.time()
    n_bits = 6; K = 4; N = 64
    X = np.array([[(m >> k) & 1 for k in range(n_bits)] for m in range(N)], dtype=np.uint8)
    Y = np.zeros(N, dtype=np.uint8)
    for m in range(N):
        u,a,b,c,d,e = X[m]
        G1 = (a ^ d ^ 1) & b
        G2 = a & (b ^ c)
        G3 = (G2 ^ u ^ c) & (G1 ^ d ^ c)
        G4 = e & (G2 ^ G3 ^ a ^ b)
        G5 = c & (G1 ^ G2 ^ u)
        Y[m] = G1 ^ G3 ^ G4 ^ G5 ^ b ^ e

    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(out, u, v):
        S.add_clause([-out, u]); S.add_clause([-out, v]); S.add_clause([out, -u, -v])

    A = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    B = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    C = [new_var() for _ in range(1 + n_bits + K)]
    for k in range(K):
        S.add_clause(A[k][1:]); S.add_clause(B[k][1:])
    # g3 must be in output!
    S.add_clause([C[1 + n_bits + 3]])

    # Exact DAG constraints!
    def fix(var, val): S.add_clause([var] if val else [-var])
    if dag_name == "DAG1_tree":
        # g1 indep of g0
        fix(A[1][1+6+0], 0); fix(B[1][1+6+0], 0)
        # g2 = (g0 + L) * (g1 + L)
        fix(A[2][1+6+0], 1); fix(A[2][1+6+1], 0)
        fix(B[2][1+6+0], 0); fix(B[2][1+6+1], 1)
        # g3 = (g2 + ...) * L
        fix(A[3][1+6+2], 1)
        fix(B[3][1+6+0], 0); fix(B[3][1+6+1], 0); fix(B[3][1+6+2], 0)
    elif dag_name == "DAG2_chain":
        # g1 = (g0 + L) * L
        fix(A[1][1+6+0], 1); fix(B[1][1+6+0], 0)
        # g2 = (g1 + ...) * L
        fix(A[2][1+6+1], 1); fix(B[2][1+6+0], 0); fix(B[2][1+6+1], 0)
        # g3 = (g2 + ...) * L
        fix(A[3][1+6+2], 1); fix(B[3][1+6+0], 0); fix(B[3][1+6+1], 0); fix(B[3][1+6+2], 0)
    elif dag_name == "DAG3_split":
        # g1 = (g0 + L) * L
        fix(A[1][1+6+0], 1); fix(B[1][1+6+0], 0)
        # g2 = L * L (indep of g0, g1)
        fix(A[2][1+6+0], 0); fix(A[2][1+6+1], 0); fix(B[2][1+6+0], 0); fix(B[2][1+6+1], 0)
        # g3 = (g1 + a0*g0 + L) * (g2 + b0*g0 + L)
        fix(A[3][1+6+1], 1); fix(A[3][1+6+2], 0)
        fix(B[3][1+6+1], 0); fix(B[3][1+6+2], 1)
    else:
        raise ValueError(dag_name)

    G = [[new_var() for _ in range(K)] for _ in range(N)]
    for s in range(N):
        xr = X[s]
        for k in range(K):
            u = new_var(); v = new_var()
            lu = [u, A[k][0]]; lv = [v, B[k][0]]
            for i in range(n_bits):
                if xr[i]: lu.append(A[k][1+i]); lv.append(B[k][1+i])
            for p in range(k):
                pu = new_var(); add_and(pu, A[k][1+n_bits+p], G[s][p]); lu.append(pu)
                pv = new_var(); add_and(pv, B[k][1+n_bits+p], G[s][p]); lv.append(pv)
            S.add_xor_clause(lu, False); S.add_xor_clause(lv, False)
            add_and(G[s][k], u, v)
        lo = [C[0]]
        for i in range(n_bits):
            if xr[i]: lo.append(C[1+i])
        for p in range(K):
            po = new_var(); add_and(po, C[1+n_bits+p], G[s][p]); lo.append(po)
        S.add_xor_clause(lo, bool(Y[s]))

    sat, sol = S.solve()
    el = round(time.time() - t0, 2)
    if not sat:
        return {"status": "UNSAT", "dag": dag_name, "elapsed_s": el}
    return {
        "status": "SAT", "dag": dag_name, "elapsed_s": el,
        "A": [[1 if sol[v] else 0 for v in row] for row in A],
        "B": [[1 if sol[v] else 0 for v in row] for row in B],
        "C": [1 if sol[v] else 0 for v in C],
    }


def gf2_min_deg(inputs_bits, target_bits, max_deg=3):
    N, m = inputs_bits.shape
    def solv(M, y):
        A = np.hstack([M, y.reshape(-1, 1)]).copy()
        r = 0
        for c in range(A.shape[1] - 1):
            piv = np.where(A[r:, c])[0]
            if not len(piv): continue
            p = r + int(piv[0])
            if p != r: A[[r, p]] = A[[p, r]]
            nz = np.where(A[:, c])[0]; nz = nz[nz != r]
            if len(nz): A[nz] ^= A[r]
            r += 1
        return bool(np.all(A[r:, -1] == 0))
    cols = [np.ones(N, dtype=np.uint8)]
    if solv(np.column_stack(cols), target_bits): return 0
    for i in range(m): cols.append(inputs_bits[:, i])
    if solv(np.column_stack(cols), target_bits): return 1
    if max_deg < 2: return 2
    for i in range(m):
        for j in range(i + 1, m): cols.append(inputs_bits[:, i] & inputs_bits[:, j])
    if solv(np.column_stack(cols), target_bits): return 2
    if max_deg < 3: return 3
    for i in range(m):
        for j in range(i + 1, m):
            ij = inputs_bits[:, i] & inputs_bits[:, j]
            for k in range(j + 1, m): cols.append(ij & inputs_bits[:, k])
    if solv(np.column_stack(cols), target_bits): return 3
    return 4


def _solve_pp2_worker(K, target_outs):
    """Exact K-AND cascade SAT on 47-state 6-bit PostPhaser Part 2 (P2..P7, currently 6 CCX + 1 cond CCZ = 6.25 TE!).
    target_outs: list of indices into [Y19, Y20, Y21, M534, M535, M536].
    """
    t0 = time.time()
    N = len(PP2_PAIRS); n_bits = 6
    X = np.array([[(p[0] >> b) & 1 for b in range(n_bits)] for p in PP2_PAIRS], dtype=np.uint8)
    Y_full = np.array([[(p[1] >> b) & 1 for b in range(6)] for p in PP2_PAIRS], dtype=np.uint8)
    Y = Y_full[:, target_outs]
    n_out = len(target_outs)

    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(out, u, v):
        S.add_clause([-out, u]); S.add_clause([-out, v]); S.add_clause([out, -u, -v])

    A = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    B = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    C = [[new_var() for _ in range(1 + n_bits + K)] for _ in range(n_out)]
    for k in range(K): S.add_clause(A[k][1:]); S.add_clause(B[k][1:])
    G = [[new_var() for _ in range(K)] for _ in range(N)]
    for s in range(N):
        xr = X[s]
        for k in range(K):
            u = new_var(); v = new_var()
            lu = [u, A[k][0]]; lv = [v, B[k][0]]
            for i in range(n_bits):
                if xr[i]: lu.append(A[k][1+i]); lv.append(B[k][1+i])
            for p in range(k):
                pu = new_var(); add_and(pu, A[k][1+n_bits+p], G[s][p]); lu.append(pu)
                pv = new_var(); add_and(pv, B[k][1+n_bits+p], G[s][p]); lv.append(pv)
            S.add_xor_clause(lu, False); S.add_xor_clause(lv, False)
            add_and(G[s][k], u, v)
        for o in range(n_out):
            lo = [C[o][0]]
            for i in range(n_bits):
                if xr[i]: lo.append(C[o][1+i])
            for p in range(K):
                po = new_var(); add_and(po, C[o][1+n_bits+p], G[s][p]); lo.append(po)
            S.add_xor_clause(lo, bool(Y[s, o]))

    sat, sol = S.solve()
    el = round(time.time() - t0, 2)
    if not sat:
        return {"status": "UNSAT", "K": K, "outs": target_outs, "elapsed_s": el}
    # Check reverse-peel uncompute degree of all K ancillas given surviving (q18, Y19, Y20, Y21, q35, M534, M535, M536)!
    Gv = np.array([[1 if sol[G[s][k]] else 0 for k in range(K)] for s in range(N)], dtype=np.uint8)
    surv = np.column_stack([X[:, 0], Y_full[:, 0], Y_full[:, 1], Y_full[:, 2], X[:, 5], Y_full[:, 3], Y_full[:, 4], Y_full[:, 5]])
    # Check each g_k's min_deg in surv (and peeling order!)
    degs_rev = []
    for k in reversed(range(K)):
        rem = list(range(k)) # Wait: forward order uncompute or reverse order!
        degs_rev.append(gf2_min_deg(surv, Gv[:, k], max_deg=3))
    return {
        "status": "SAT", "K": K, "outs": target_outs, "elapsed_s": el,
        "degs_in_surv": degs_rev,
        "A": [[1 if sol[v] else 0 for v in row] for row in A],
        "B": [[1 if sol[v] else 0 for v in row] for row in B],
        "C": [[1 if sol[v] else 0 for v in row] for row in C],
    }


def main():
    t0 = time.time()
    jobs = [
        # 1. Exact 3-DAG 4-AND check for PostPhaser Part 1 (5.0 -> 4.0 TE = -36 cost!)
        ("PP1_DAG1_tree",  _solve_pp1_dag, ("DAG1_tree",), 120),
        ("PP1_DAG2_chain", _solve_pp1_dag, ("DAG2_chain",), 120),
        ("PP1_DAG3_split", _solve_pp1_dag, ("DAG3_split",), 120),
        # 2. PostPhaser Part 2 (47-state, 6.25 -> 4/5 TE = -45..-81 cost!)
        ("PP2_Y3_k3",      _solve_pp2_worker, (3, [0, 1, 2]), 60),
        ("PP2_Y3_k4",      _solve_pp2_worker, (4, [0, 1, 2]), 120),
        ("PP2_full5_k4",   _solve_pp2_worker, (4, [0, 1, 2, 3, 4]), 180),
        ("PP2_full5_k5",   _solve_pp2_worker, (5, [0, 1, 2, 3, 4]), 300),
    ]
    results = {}
    for name, fn, args, to in jobs:
        print(f"[WAVE4] Launching {name} (timeout={to}s)...", flush=True)
        ts = time.time()
        st, res = run_with_timeout(fn, args, to)
        el = round(time.time() - ts, 2)
        if st == "OK":
            results[name] = res
            print(f"[WAVE4] {name:16s} -> {res.get('status')} in {el:.2f}s! {res.get('degs_in_surv','')}", flush=True)
            if res.get("status") == "SAT":
                (OUT / f"hit_{name}.json").write_text(json.dumps(res, indent=2))
                print(f"[WAVE4] *** SAVED HIT: hit_{name}.json ***", flush=True)
        else:
            results[name] = {"status": st, "detail": res, "elapsed_s": el}
            print(f"[WAVE4] {name:16s} -> {st} ({el:.2f}s)", flush=True)
        (OUT / "wave4_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n=== WAVE 4 COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    pp2 = extract_pp2()
    print(f"Extracted PP2 ({len(pp2)} pairs)")
    out_py = OUT_DIR / "run_sat_wave4_invsat1.py"
    out_py.write_text(SCRIPT_BODY.replace("__PP2_PAIRS__", json.dumps(pp2)))
    subprocess.run([sys.executable, "-m", "py_compile", str(out_py)], check=True)
    print(f"Wrote and compiled {out_py} ({out_py.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

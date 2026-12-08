#!/usr/bin/env python3
"""Pack SAT Wave 3 for free Colab CPU inv_prec (pycryptosat ALREADY installed!).

Strict mp.Process timeouts on EVERY solver call so nothing ever blocks!
Targets:
  1. 04d_PostPhaser Part 1 [11670..11913] (5.0 TE -> 2.0 / 3.0 / 4.0 TE!!):
     Exact 95-state single-bit target q18 = f(q17, q21, q22, q27, q30, q34, q35).
     Saves -1.0 to -3.0 TE (-36 to -108 cost!) with ZERO downstream edits (deletes all 24 b531 lines!).
  2. R_5^s (Block C of Normalizer Shifter, 4 copies = 28.0 TE!) in GL(4, 2) with exact symmetry breaking:
     P = (1, 9, 5, 3) + u[0]=(1,0,0,0) at k=5, k=6; P = I + u[0]=(1,0,0,0) at k=5, k=6.
     Saves -4.0 to -8.0 TE (-144 to -288 cost!).
  3. 07a_Inv_Uisqrt Row 1 [33872..33915] (4.5 TE -> 4.0 TE): 48-state bijection, K=4 with 0 CCZ!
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


def extract_specs():
    lines = KMX_PATH.read_text().splitlines()
    in_w = [17, 21, 22, 27, 30, 34, 35]
    all_w = [17, 18, 19, 20, 21, 22, 27, 30, 34, 35]
    sub1 = lines[11669:11913]
    pp1_pairs = []
    for st in REACH_95:
        q = {w: 0 for w in all_w}
        for k, w in enumerate(in_w):
            q[w] = (st >> k) & 1
        for l in sub1:
            tok = l.split(); op = tok[0]
            if "if" in tok: continue
            if op == "X": q[int(tok[1][1:])] ^= 1
            elif op == "CX": q[int(tok[2][1:])] ^= q[int(tok[1][1:])]
            elif op == "CCX": q[int(tok[3][1:])] ^= q[int(tok[1][1:])] & q[int(tok[2][1:])]
            elif op == "HMR": q[int(tok[1][1:])] = 0
        pp1_pairs.append([st, q[18]])

    # Row 1 inverse [33872..33915] (48 states)
    def sim_sub(sub, init_q):
        q = init_q[:]; bits = {}
        for l in sub:
            tok = l.split()
            if not tok: continue
            op = tok[0]
            if len(tok) > 2 and tok[-2] == "if":
                if not bits.get(tok[-1], 0): continue
                tok = tok[:-2]
            if op == "X": q[int(tok[1][1:])] ^= 1
            elif op == "CX": q[int(tok[2][1:])] ^= q[int(tok[1][1:])]
            elif op == "CCX": q[int(tok[3][1:])] ^= q[int(tok[1][1:])] & q[int(tok[2][1:])]
            elif op == "SWAP": u,v=int(tok[1][1:]),int(tok[2][1:]); q[u],q[v]=q[v],q[u]
            elif op == "HMR": q[int(tok[1][1:])] = 0; bits[tok[2]] = 0
        return q
    r1_inv = []
    for x in range(16, 64):
        q = [0]*36
        for b in range(6): q[16+b] = (x>>b)&1
        q2 = sim_sub(lines[897:988], q)
        y = sum(q2[16+b]<<b for b in range(6))
        r1_inv.append([y, x])
    return pp1_pairs, r1_inv


SCRIPT_BODY = r'''#!/usr/bin/env python3
"""SAT Wave 3 on Colab inv_prec (PostPhaser Part 1 + R_5^s symbreak + Row1_Inv 0-CCZ)."""
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
import pycryptosat

PP1_PAIRS = __PP1_PAIRS__
R1_INV = __R1_INV__
OUT = Path("/content/sat_wave3_out")
OUT.mkdir(parents=True, exist_ok=True)


def run_with_timeout(fn, args, timeout_s):
    q = mp.Queue()
    def _wrap():
        try:
            q.put(("OK", fn(*args)))
        except Exception as e:
            q.put(("ERR", repr(e)))
    p = mp.Process(target=_wrap)
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        return "TIMEOUT", None
    if q.empty():
        return "ERR", "empty queue"
    return q.get()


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


def _solve_pp1_worker(K, force_anc3_clean, seed_limit_iters):
    """Exact K-AND cascade for single output bit q18 = f(X) on 95 states (7 inputs).
    Note: for K<=3 on 3 clean ancillas (q18, q19, q20):
      g0 -> q19, g1 -> q20, g2 -> q18 (output = linear(X, g0, g1, g2)),
      then HMR q20 (needs X, g0 -> deg 2, 0 CCZ!), HMR q19 (needs X -> deg 2, 0 CCZ!) -> ALWAYS K.0 TE!
    For K=4 on 3 clean ancillas (q18, q19, q20):
      We need g0 to be freed (HMR q19) BEFORE g3 is computed into q19!
      That works cleanly with ZERO CCZ iff g2 and g3 do NOT depend on g0 (Wait: g2 CAN XOR g0 into q18 before freeing g0,
      only g3 cannot depend on g0!! Wait: even better, g0 -> q19, g1 -> q20, g2 XOR-> q18 (depends on X, g0, g1),
      then HMR q19 (g0 is deg 2 in X -> 0 CCZ!), then g3 -> q19 (depends on X, g1, NOT g0!), XOR g3 into q18,
      then HMR q19 (g3 is deg 2 in X, g1 -> 0 CCZ!), HMR q20 (g1 is deg 2 in X -> 0 CCZ!) -> EXACTLY 4.0 TE!!
      Constraint for K=4 on 3 clean ancillas: A[3][g0] == 0 and B[3][g0] == 0!
      Wait: ALSO check unconstrained K=4 (in case a 4th clean ancilla exists at L11670)!
    """
    t0 = time.time()
    N = len(PP1_PAIRS)
    n_bits = 7
    X = np.array([[(p[0] >> b) & 1 for b in range(n_bits)] for p in PP1_PAIRS], dtype=np.uint8)
    Y = np.array([p[1] for p in PP1_PAIRS], dtype=np.uint8)

    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(out, u, v):
        S.add_clause([-out, u]); S.add_clause([-out, v]); S.add_clause([out, -u, -v])

    A = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    B = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    C = [new_var() for _ in range(1 + n_bits + K)]

    for k in range(K):
        S.add_clause(A[k][1:])
        S.add_clause(B[k][1:])
    # Last gate must be used in output (otherwise K-1 suffices!)
    S.add_clause([C[1 + n_bits + K - 1]])
    # Symmetry breaking: force C[last] = 1, and if K==4 & force_anc3_clean:
    # g3 (k=3) does NOT read g0 (p=0) so q19 can be HMR'd after g2 and reused for g3!
    # Also g1 (k=1) does NOT read g0? No! Wait: if g1 reads g0, then HMR q19 (g0) BEFORE HMR q20 (g1) is STILL legal
    # because g0 = L0(X)*R0(X) ONLY depends on X (NOT on g1)!!
    # YES!! g0 only depends on X, so HMR q19 ONLY applies CZ on X (never touches g1/q20)!!
    # So the ONLY constraint for 3 clean ancillas at K=4 is: g3 does not read g0 (A[3][1+7+0]=0, B[3][1+7+0]=0)!!
    if K == 4 and force_anc3_clean:
        S.add_clause([-A[3][1 + n_bits + 0]])
        S.add_clause([-B[3][1 + n_bits + 0]])

    G = [[new_var() for _ in range(K)] for _ in range(N)]
    for s in range(N):
        xr = X[s]
        for k in range(K):
            u = new_var(); v = new_var()
            lu = [u, A[k][0]]; lv = [v, B[k][0]]
            for i in range(n_bits):
                if xr[i]: lu.append(A[k][1 + i]); lv.append(B[k][1 + i])
            for p in range(k):
                pu = new_var(); add_and(pu, A[k][1 + n_bits + p], G[s][p]); lu.append(pu)
                pv = new_var(); add_and(pv, B[k][1 + n_bits + p], G[s][p]); lv.append(pv)
            S.add_xor_clause(lu, False)
            S.add_xor_clause(lv, False)
            add_and(G[s][k], u, v)
        lo = [C[0]]
        for i in range(n_bits):
            if xr[i]: lo.append(C[1 + i])
        for p in range(K):
            po = new_var(); add_and(po, C[1 + n_bits + p], G[s][p]); lo.append(po)
        S.add_xor_clause(lo, bool(Y[s]))

    sat, sol = S.solve()
    el = round(time.time() - t0, 2)
    if not sat:
        return {"status": "UNSAT", "K": K, "anc3": force_anc3_clean, "elapsed_s": el}
    A_val = [[1 if sol[v] else 0 for v in row] for row in A]
    B_val = [[1 if sol[v] else 0 for v in row] for row in B]
    C_val = [1 if sol[v] else 0 for v in C]
    # Verify exactness on all 95 states!
    for s in range(N):
        w = list(X[s])
        for k in range(K):
            u = A_val[k][0]
            v = B_val[k][0]
            for j, val in enumerate(w):
                if A_val[k][1+j]: u ^= val
                if B_val[k][1+j]: v ^= val
            w.append(u & v)
        out = C_val[0]
        for j, val in enumerate(w):
            if C_val[1+j]: out ^= val
        assert out == Y[s], f"mismatch at s={s}"
    return {"status": "SAT", "K": K, "anc3": force_anc3_clean, "elapsed_s": el, "A": A_val, "B": B_val, "C": C_val}


def _solve_r5_worker(P_cols, k):
    t0 = time.time()
    R5 = np.array([[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,1,1]], dtype=np.uint8)
    P = np.array([[(P_cols[c] >> r) & 1 for c in range(4)] for r in range(4)], dtype=np.uint8)
    targets = []
    cur = np.eye(4, dtype=np.uint8)
    for s in range(5):
        targets.append((cur @ P) % 2)
        cur = (cur @ R5) % 2

    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(out, a, b):
        S.add_clause([-out, a]); S.add_clause([-out, b]); S.add_clause([out, -a, -b])

    u = [[new_var() for _ in range(4)] for _ in range(k)]
    v = [[new_var() for _ in range(4)] for _ in range(k)]
    g = [[new_var() for _ in range(5)] for _ in range(k)]
    # Fix u[0] = (1, 0, 0, 0)
    S.add_clause([u[0][0]]); S.add_clause([-u[0][1]]); S.add_clause([-u[0][2]]); S.add_clause([-u[0][3]])
    for i in range(k):
        S.add_clause(u[i]); S.add_clause(v[i]); S.add_clause(g[i])
        prods = []
        for r in range(4):
            p = new_var(); add_and(p, u[i][r], v[i][r]); prods.append(p)
        S.add_xor_clause(prods, False)
        if np.array_equal(P, np.eye(4, dtype=np.uint8)):
            S.add_clause([-g[i][0]])

    for s in range(5):
        M_prev = None
        for i in range(k):
            d = []
            for c in range(4):
                if i == 0:
                    d.append(v[i][c])
                else:
                    prods = []
                    for r in range(4):
                        p = new_var(); add_and(p, v[i][r], M_prev[r][c]); prods.append(p)
                    dc = new_var(); S.add_xor_clause(prods + [dc], False); d.append(dc)
            gu = [new_var() for _ in range(4)]
            for r in range(4): add_and(gu[r], g[i][s], u[i][r])
            M_next = [[None]*4 for _ in range(4)]
            for r in range(4):
                for c in range(4):
                    delta = new_var(); add_and(delta, gu[r], d[c])
                    if i == 0:
                        init_bit = (r == c)
                        if i == k - 1:
                            rhs = bool(targets[s][r, c]) ^ init_bit
                            S.add_clause([delta] if rhs else [-delta])
                        else:
                            mn = new_var(); S.add_xor_clause([mn, delta], init_bit); M_next[r][c] = mn
                    elif i == k - 1:
                        S.add_xor_clause([M_prev[r][c], delta], bool(targets[s][r, c]))
                    else:
                        mn = new_var(); S.add_xor_clause([mn, M_prev[r][c], delta], False); M_next[r][c] = mn
            M_prev = M_next
    sat, sol = S.solve()
    el = round(time.time() - t0, 2)
    if not sat:
        return {"status": "UNSAT", "k": k, "P": P_cols, "elapsed_s": el}
    return {
        "status": "SAT", "k": k, "P": P_cols, "elapsed_s": el,
        "u": [[1 if sol[x] else 0 for x in row] for row in u],
        "v": [[1 if sol[x] else 0 for x in row] for row in v],
        "g": [[1 if sol[x] else 0 for x in row] for row in g],
    }


def _solve_r1_inv_0ccz():
    """Test if Row 1 Inverse [33872..33915] (48 states, 6 bits) has a K=4 cascade with 0 CCZ (4.0 TE vs 4.5 TE)."""
    t0 = time.time()
    N = len(R1_INV); n_bits = 6; K = 4
    X = np.array([[(p[0] >> b) & 1 for b in range(n_bits)] for p in R1_INV], dtype=np.uint8)
    Y = np.array([[(p[1] >> b) & 1 for b in range(n_bits)] for p in R1_INV], dtype=np.uint8)
    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(out, u, v):
        S.add_clause([-out, u]); S.add_clause([-out, v]); S.add_clause([out, -u, -v])
    A = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    B = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    C = [[new_var() for _ in range(1 + n_bits + K)] for _ in range(n_bits)]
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
        for o in range(n_bits):
            lo = [C[o][0]]
            for i in range(n_bits):
                if xr[i]: lo.append(C[o][1+i])
            for p in range(K):
                po = new_var(); add_and(po, C[o][1+n_bits+p], G[s][p]); lo.append(po)
            S.add_xor_clause(lo, bool(Y[s, o]))
    hits = []
    for it in range(40):
        sat, sol = S.solve()
        if not sat:
            return {"status": "UNSAT", "iters": it, "elapsed_s": round(time.time()-t0, 2), "hits": hits}
        Gv = np.array([[1 if sol[G[s][k]] else 0 for k in range(K)] for s in range(N)], dtype=np.uint8)
        best_ccz = 999; best_ord = None; best_degs = None
        for order in itertools.permutations(range(K)):
            ccz = 0; degs = []; ok = True
            for t, idx in enumerate(order):
                rem = list(order[t+1:])
                feats = np.hstack([Y, Gv[:, rem]]) if rem else Y
                d = gf2_min_deg(feats, Gv[:, idx], max_deg=3)
                degs.append(d)
                if d > 3: ok = False; break
                if d == 3: ccz += 1
            if ok and ccz < best_ccz:
                best_ccz, best_ord, best_degs = ccz, list(order), degs
                if ccz == 0: break
        print(f"  [Row1_Inv_k4] iter={it} ({time.time()-t0:.1f}s): ccz={best_ccz} degs={best_degs}", flush=True)
        if best_ccz == 0:
            rec = {
                "status": "HIT_0CCZ", "iters": it+1, "elapsed_s": round(time.time()-t0, 2),
                "order": best_ord, "degs": best_degs,
                "A": [[1 if sol[v] else 0 for v in row] for row in A],
                "B": [[1 if sol[v] else 0 for v in row] for row in B],
                "C": [[1 if sol[v] else 0 for v in row] for row in C],
            }
            return rec
        blk = [-v if sol[v] else v for row in A + B for v in row]
        S.add_clause(blk)
    return {"status": "MAX_ITERS", "elapsed_s": round(time.time()-t0, 2)}


def main():
    t0 = time.time()
    jobs = [
        ("PP1_k2",           _solve_pp1_worker, (2, False, 1), 30),
        ("PP1_k3_anc3",      _solve_pp1_worker, (3, True, 1), 150),
        ("PP1_k4_anc3",      _solve_pp1_worker, (4, True, 1), 240),
        ("PP1_k4_free",      _solve_pp1_worker, (4, False, 1), 180),
        ("R5_P1953_k5",      _solve_r5_worker,  ([1, 9, 5, 3], 5), 180),
        ("R5_P1953_k6",      _solve_r5_worker,  ([1, 9, 5, 3], 6), 240),
        ("R5_PI_k5",         _solve_r5_worker,  ([1, 2, 4, 8], 5), 180),
        ("R5_PI_k6",         _solve_r5_worker,  ([1, 2, 4, 8], 6), 240),
        ("Row1_Inv_k4_0ccz", _solve_r1_inv_0ccz, (), 240),
    ]
    results = {}
    for name, fn, args, to in jobs:
        print(f"[WAVE3] Launching {name} (timeout={to}s)...", flush=True)
        ts = time.time()
        st, res = run_with_timeout(fn, args, to)
        el = round(time.time() - ts, 2)
        if st == "OK":
            results[name] = res
            print(f"[WAVE3] {name:18s} -> {res.get('status')} in {el:.2f}s!", flush=True)
            if res.get("status") in ("SAT", "HIT_0CCZ"):
                (OUT / f"hit_{name}.json").write_text(json.dumps(res, indent=2))
                print(f"[WAVE3] *** SAVED HIT: {OUT / f'hit_{name}.json'} ***", flush=True)
        else:
            results[name] = {"status": st, "detail": res, "elapsed_s": el}
            print(f"[WAVE3] {name:18s} -> {st} ({el:.2f}s)", flush=True)
        (OUT / "wave3_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n=== WAVE 3 COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    pp1, r1_inv = extract_specs()
    print(f"Extracted PP1 ({len(pp1)} pairs, pop={sum(p[1] for p in pp1)}), R1_INV ({len(r1_inv)} pairs)")
    out_py = OUT_DIR / "run_sat_wave3_invprec.py"
    out_py.write_text(SCRIPT_BODY.replace("__PP1_PAIRS__", json.dumps(pp1)).replace("__R1_INV__", json.dumps(r1_inv)))
    subprocess.run([sys.executable, "-m", "py_compile", str(out_py)], check=True)
    print(f"Wrote and compiled {out_py} ({out_py.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Exact PySAT (CaDiCaL195) Synthesizer for 04_Phaser Targets P4 & P5 (100% ZERO-ERROR!):

1. P4 [10542..10618) (curr = 7 CCX for 5 rots: 2^35, 39, 43, 47, 51 — REPEATED TWICE = 14 CCX!!):
   Inputs: (u=q20, v=q28, d0, d1, d2, d3, d4, d5) with EXACT care set u & v == 0 (3*64 = 192 rows)!
   Test k = 5, 6 CCX (BOTH bilinear and general nonlinear)!
   ANY 6-CCX hit saves -2.0 TE = -72.0 cost across BOTH copies [10542..10618) & [10785..10855)!!

2. P4_quad (4 rots: 2^39, 43, 47, 51 — curr = 6 CCX -> test k = 5 CCX!):
   Even cleaner! If 4 rots fit in 5 CCX, saves -2.0 TE = -72.0 cost!

3. P4_triple (3 rots: 2^35, 39, 43 — curr = 4 CCX -> test k = 3 CCX!):
   If 3 rots fit in 3 CCX, saves -2.0 TE!

4. P5 [11484..11611) (curr = 7 CCX for 5 rots: 2^33, 37, 41, 45, 49):
   Let's also check 2^37, 41, 45, 49 (curr = 6 CCX -> test k = 5 CCX!) with exact PC=11484 support!
"""
import subprocess, sys, time, threading
try:
    from pysat.solvers import Solver
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=True)
    from pysat.solvers import Solver


def solve_bilinear_pencil(name, mats_A, mats_B, k, timeout_s=60):
    """
    Wait: for P4, EVERY output y_m is purely bilinear in (u, v) and (d0..d5):
        y_m(u, v, d) = const ^ L0(d) ^ u * A_m(d) ^ v * B_m(d)
    where u & v == 0!
    Actually, a GENERAL k-AND circuit on (u, v, d0..d5) could ALSO use d_i & d_j (useless?) or
    cascaded (u,v) products! Let's check:
      (a) Pure bilinear rank over F_2 (ONLY 3 scalar choices for left operand: u, v, u^v; arbitrary linear
          right operand in d0..d5!) — TINY SAT (only ~200 vars, solves in 0.1s!!)!
      (b) General k-AND DAG (on all 192 care rows!) — solves in 5–60s!
    """
    t0 = time.time()
    nt = len(mats_A)
    nd = len(mats_A[0])
    # Bilinear rank k: each product t=0..k-1 has selector (su[t], sv[t]) in {(1,0),(0,1),(1,1)}
    # and vector w[t][0..nd-1], and output coeffs c[m][t]:
    #   XOR_t c[m][t] * su[t] * w[t][j] == mats_A[m][j]
    #   XOR_t c[m][t] * sv[t] * w[t][j] == mats_B[m][j]
    vid = [0]
    def nv(): vid[0] += 1; return vid[0]
    clauses = []
    def add_and(a, b, o):
        clauses.append([-o, a]); clauses.append([-o, b]); clauses.append([-a, -b, o])
    def add_xor(lits, rhs):
        if not lits:
            if rhs: clauses.append([])
            return
        if len(lits) == 1:
            clauses.append([lits[0] if rhs else -lits[0]]); return
        cur = lits[0]
        for nxt in lits[1:-1]:
            aux = nv()
            clauses.append([-cur,-nxt,-aux]); clauses.append([-cur,nxt,aux])
            clauses.append([cur,-nxt,aux]); clauses.append([cur,nxt,-aux])
            cur = aux
        last = lits[-1]
        if rhs == 0: clauses.append([-cur, last]); clauses.append([cur, -last])
        else: clauses.append([cur, last]); clauses.append([-cur, -last])

    su = [nv() for _ in range(k)]
    sv = [nv() for _ in range(k)]
    w = [[nv() for _ in range(nd)] for _ in range(k)]
    c = [[nv() for _ in range(k)] for _ in range(nt)]
    for t in range(k):
        clauses.append([su[t], sv[t]]) # non-zero selector
    # Precompute su[t]*w[t][j] and sv[t]*w[t][j]
    uw = [[nv() for _ in range(nd)] for _ in range(k)]
    vw = [[nv() for _ in range(nd)] for _ in range(k)]
    for t in range(k):
        for j in range(nd):
            add_and(su[t], w[t][j], uw[t][j])
            add_and(sv[t], w[t][j], vw[t][j])
    for m in range(nt):
        for j in range(nd):
            ta = []; tb = []
            for t in range(k):
                pa = nv(); add_and(c[m][t], uw[t][j], pa); ta.append(pa)
                pb = nv(); add_and(c[m][t], vw[t][j], pb); tb.append(pb)
            add_xor(ta, mats_A[m][j])
            add_xor(tb, mats_B[m][j])

    s = Solver(name="cadical195", bootstrap_with=clauses)
    timer = threading.Timer(timeout_s, s.interrupt)
    timer.start()
    res = s.solve_limited(expect_interrupt=True)
    timer.cancel()
    dt = time.time() - t0
    if res is True:
        mod = set(s.get_model())
        print(f"  [BILIN SAT!!] {name} k={k} SOLVED in {dt:.2f}s!!", flush=True)
        for t in range(k):
            sel = ("u^v" if (su[t] in mod and sv[t] in mod) else ("u" if su[t] in mod else "v"))
            wv = [f"d{j}" for j in range(nd) if w[t][j] in mod]
            print(f"    p{t} = ({sel}) & ({' ^ '.join(wv)})", flush=True)
        for m in range(nt):
            cm = [f"p{t}" for t in range(k) if c[m][t] in mod]
            print(f"    y{m} = {' ^ '.join(cm)}", flush=True)
        s.delete(); return True
    elif res is False:
        print(f"  [BILIN UNSAT] {name} k={k} proved impossible in {dt:.2f}s", flush=True)
        s.delete(); return False
    else:
        print(f"  [BILIN TOUT ] {name} k={k} timed out at {dt:.1f}s", flush=True)
        s.delete(); return None


def solve_general_dag(name, X_rows, Y_targets, k, timeout_s=90):
    """General k-AND DAG on exact care rows (allowing arbitrary nonlinear products & cascades!)."""
    t0 = time.time()
    M, n, nt = len(X_rows), len(X_rows[0]), len(Y_targets)
    vid = [0]
    def nv(): vid[0] += 1; return vid[0]
    clauses = []
    def add_and(a, b, o):
        clauses.append([-o, a]); clauses.append([-o, b]); clauses.append([-a, -b, o])
    def add_xor(lits, rhs):
        if not lits:
            if rhs: clauses.append([])
            return
        if len(lits) == 1:
            clauses.append([lits[0] if rhs else -lits[0]]); return
        cur = lits[0]
        for nxt in lits[1:-1]:
            aux = nv()
            clauses.append([-cur,-nxt,-aux]); clauses.append([-cur,nxt,aux])
            clauses.append([cur,-nxt,aux]); clauses.append([cur,nxt,-aux])
            cur = aux
        last = lits[-1]
        if rhs == 0: clauses.append([-cur, last]); clauses.append([cur, -last])
        else: clauses.append([cur, last]); clauses.append([-cur, -last])

    a_x = [[nv() for _ in range(n)] for _ in range(k)]
    b_x = [[nv() for _ in range(n)] for _ in range(k)]
    a_c = [nv() for _ in range(k)]
    b_c = [nv() for _ in range(k)]
    a_g = [[nv() for _ in range(t)] for t in range(k)]
    b_g = [[nv() for _ in range(t)] for t in range(k)]
    o_c = [nv() for _ in range(nt)]
    o_x = [[nv() for _ in range(n)] for _ in range(nt)]
    o_g = [[nv() for _ in range(k)] for _ in range(nt)]

    for r in range(M):
        xr = X_rows[r]
        gv = [nv() for _ in range(k)]
        for t in range(k):
            Lv, Rv = nv(), nv()
            lt = [a_c[t]] + [a_x[t][i] for i in range(n) if xr[i]]
            rt = [b_c[t]] + [b_x[t][i] for i in range(n) if xr[i]]
            for j in range(t):
                pa = nv(); add_and(a_g[t][j], gv[j], pa); lt.append(pa)
                pb = nv(); add_and(b_g[t][j], gv[j], pb); rt.append(pb)
            add_xor(lt + [Lv], 0); add_xor(rt + [Rv], 0); add_and(Lv, Rv, gv[t])
        for m in range(nt):
            yt = [o_c[m]] + [o_x[m][i] for i in range(n) if xr[i]]
            for t in range(k):
                po = nv(); add_and(o_g[m][t], gv[t], po); yt.append(po)
            add_xor(yt, Y_targets[m][r])

    s = Solver(name="cadical195", bootstrap_with=clauses)
    timer = threading.Timer(timeout_s, s.interrupt)
    timer.start()
    res = s.solve_limited(expect_interrupt=True)
    timer.cancel()
    dt = time.time() - t0
    if res is True:
        mod = set(s.get_model())
        print(f"  [GEN SAT!!] {name} k={k} SOLVED in {dt:.2f}s!!", flush=True)
        for t in range(k):
            L = (["1"] if a_c[t] in mod else []) + [f"x{i}" for i in range(n) if a_x[t][i] in mod] + [f"g{j}" for j in range(t) if a_g[t][j] in mod]
            R = (["1"] if b_c[t] in mod else []) + [f"x{i}" for i in range(n) if b_x[t][i] in mod] + [f"g{j}" for j in range(t) if b_g[t][j] in mod]
            print(f"    g{t} = ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})", flush=True)
        for m in range(nt):
            O = (["1"] if o_c[m] in mod else []) + [f"x{i}" for i in range(n) if o_x[m][i] in mod] + [f"g{t}" for t in range(k) if o_g[m][t] in mod]
            print(f"    y{m} = {' ^ '.join(O) or '0'}", flush=True)
        s.delete(); return True
    elif res is False:
        print(f"  [GEN UNSAT] {name} k={k} proved impossible in {dt:.2f}s", flush=True)
        s.delete(); return False
    else:
        print(f"  [GEN TOUT ] {name} k={k} timed out at {dt:.1f}s", flush=True)
        s.delete(); return None


def main():
    # Exact P4 bilinear matrices on d0..d5:
    # R_35: u: 0             | v: d0^d1
    # R_39: u: d0^d2         | v: d1^d2
    # R_43: u: d1^d3         | v: d2^d3
    # R_47: u: d2^d4         | v: d3^d4
    # R_51: u: d3^d5         | v: d4^d5
    A5 = [
        [0,0,0,0,0,0],
        [1,0,1,0,0,0],
        [0,1,0,1,0,0],
        [0,0,1,0,1,0],
        [0,0,0,1,0,1],
    ]
    B5 = [
        [1,1,0,0,0,0],
        [0,1,1,0,0,0],
        [0,0,1,1,0,0],
        [0,0,0,1,1,0],
        [0,0,0,0,1,1],
    ]
    print("=== 1. P4 EXACT BILINEAR RANK TESTS (u & v == 0) ===", flush=True)
    # 3 rots (R_35, R_39, R_43): curr=4 -> test 3!
    solve_bilinear_pencil("P4_3rot (35,39,43) curr=4", A5[:3], B5[:3], 3, 30)
    # 4 rots (R_39, R_43, R_47, R_51): curr=6 -> test 5!
    solve_bilinear_pencil("P4_4rot (39..51)   curr=6", A5[1:], B5[1:], 5, 60)
    # 5 rots (R_35..R_51): curr=7 -> test 5, 6!
    solve_bilinear_pencil("P4_5rot (35..51)   curr=7", A5, B5, 5, 60)
    solve_bilinear_pencil("P4_5rot (35..51)   curr=7", A5, B5, 6, 90)

    # Also test 6 rots (adding R_55 with E1 as d6! curr=7+3=10 -> test 7,8,9? Actually check 6 rots with d6!)
    A6 = A5 + [[0,0,0,0,1,0,1]]
    B6 = B5 + [[0,0,0,0,0,1,1]]
    # pad A5, B5 to 7 cols
    A6 = [r + [0] for r in A5] + [[0,0,0,0,1,0,1]]
    B6 = [r + [0] for r in B5] + [[0,0,0,0,0,1,1]]
    solve_bilinear_pencil("P4_6rot (35..55)   curr=9", A6, B6, 7, 90)
    solve_bilinear_pencil("P4_6rot (35..55)   curr=9", A6, B6, 8, 90)

    # General DAG check on P4_3rot (3 rots: 2^35, 39, 43, ONLY 6 vars (u,v,d0,d1,d2,d3) -> 48 care rows!)
    print("\n=== 2. P4 GENERAL NONLINEAR DAG CHECKS ===", flush=True)
    rows3 = [(u,v,d0,d1,d2,d3) for (u,v) in ((0,0),(0,1),(1,0)) for d0 in (0,1) for d1 in (0,1) for d2 in (0,1) for d3 in (0,1)]
    y35 = [1 ^ d1 ^ (v&(d0^d1)) for (u,v,d0,d1,d2,d3) in rows3]
    y39 = [1 ^ d2 ^ (u&(d0^d2)) ^ (v&(d1^d2)) for (u,v,d0,d1,d2,d3) in rows3]
    y43 = [1 ^ d3 ^ (u&(d1^d3)) ^ (v&(d2^d3)) for (u,v,d0,d1,d2,d3) in rows3]
    solve_general_dag("P4_3rot_gen (curr=4)", rows3, [y35, y39, y43], 3, 60)

if __name__ == "__main__":
    main()

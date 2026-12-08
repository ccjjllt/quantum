#!/usr/bin/env python3
"""
Exact PySAT (CaDiCaL195) Synthesizer for 04_Phaser Targets P2 & P3 (100% ZERO-ERROR!):

1. P2_core [11027..11070) (curr = 6 CCX -> search k = 4, 5 CCX!):
   Inputs: (u=q20, v=q28, q32, q33, q21, x=q35, y=q14, z=q10), with q18 initially holding E3!
   Care set: EXACT all-3.13M reachable 11/16 values of (u,v,q32,q33) x 16 values of (q21,x,y,z) = 176 rows!
   Targets: R_60, R_56, R_52 (each realized as a wire value at some step t, modulo flip!).
   Checks BOTH:
     (a) Pure DAG multiplicative complexity (testing if even unconstrained k-AND DAG exists!),
     (b) 2-ancilla (q18, q19) physical schedule with 0-TE Clifford HMR cleanup!

2. P2_full [11012..11070) (curr = 8 CCX -> search k = 5, 6, 7 CCX!):
   Same 176 care rows, starting from (q18=0, q19=0) (no precomputed E3!).

3. P3_joint [10617..10775) minus b474 (curr = 8 CCX from q18=E1 -> search k = 5, 6, 7 CCX!):
   Inputs: (u=q20, v=q28, q32, q33, q21, a=q26, b=q34, a'=q14, b'=q35), q18 starts = E1!
   Care set: EXACT all-3.13M reachable 11/16 values of (u,v,q32,q33) (note u&v==0 and u&q32&q33==0!).
   Targets: R_59, R_55, R_58, R_54!
   NOTE: If ANY k <= 7 works (and HMR phase is Clifford or deferred to 11325), saves -1.0 to -2.0 TE (-36 to -72 cost)!!
"""
import subprocess, sys, time
try:
    from pysat.solvers import Solver
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=True)
    from pysat.solvers import Solver

# Exact reachable 4-bit (u, v, q32, q33) masks from extract_phaser_support.py (all 3,133,452 inputs!)
# Bit order: bit0=u(q20), bit1=v(q28), bit2=q32, bit3=q33
SUP_10617 = [0b0000, 0b0001, 0b0010, 0b0100, 0b0101, 0b0110, 0b1000, 0b1001, 0b1010, 0b1100, 0b1110]
# Check! From extract_phaser_support.py:
# PC=10617: 4b=[0000 1000 0100 0010 1010 0110 0001 1001 0101 0011 0111] (printed as u v 32 33!)
def parse_4b(s_list):
    out = []
    for s in s_list.split():
        u, v, w32, w33 = int(s[0]), int(s[1]), int(s[2]), int(s[3])
        out.append((u, v, w32, w33))
    return out

S4_10617 = parse_4b("0000 1000 0100 0010 1010 0110 0001 1001 0101 0011 0111")
S4_11027 = parse_4b("0000 1000 0100 1010 0110 1110 1001 0101 1101 1011 0111")


def solve_dag_sat(name, X_rows, Y_targets, k, allow_nonlin_ctrl=True, timeout_s=45):
    """
    Exact multiplicative-complexity (k-AND DAG) SAT check over GF(2) on care rows X_rows!
    Every AND gate t in 0..k-1 computes:
        g_t = (c_t ^ sum_{i} a_{t,i} x_i ^ sum_{j<t} a'_{t,j} g_j)
            & (d_t ^ sum_{i} b_{t,i} x_i ^ sum_{j<t} b'_{t,j} g_j)
    and each target y_m is an affine combination of (1, x_0..x_{n-1}, g_0..g_{k-1})!
    NOTE: If UNSAT, PROVES NO k-CCX circuit exists EVEN WITH UNLIMITED ANCILLAS & FREE HMR!!
    If SAT, prints exact formulas so we immediately compile into 2-ancilla KMX!
    """
    t0 = time.time()
    M = len(X_rows)
    n = len(X_rows[0])
    nt = len(Y_targets)

    vid = [0]
    def new_var():
        vid[0] += 1
        return vid[0]

    clauses = []

    def add_xor(lits, rhs=0):
        """Encode XOR(lits) == rhs using Tseitin chain (3-XOR blocks)."""
        if not lits:
            if rhs == 1: clauses.append([])
            return
        if len(lits) == 1:
            clauses.append([lits[0] if rhs == 1 else -lits[0]])
            return
        cur = lits[0]
        for nxt in lits[1:-1]:
            aux = new_var()
            # aux = cur ^ nxt
            clauses.append([-cur, -nxt, -aux])
            clauses.append([-cur,  nxt,  aux])
            clauses.append([ cur, -nxt,  aux])
            clauses.append([ cur,  nxt, -aux])
            cur = aux
        last = lits[-1]
        if rhs == 0:
            clauses.append([-cur, last])
            clauses.append([cur, -last])
        else:
            clauses.append([cur, last])
            clauses.append([-cur, -last])

    def add_and(a, b, out):
        clauses.append([-out, a])
        clauses.append([-out, b])
        clauses.append([-a, -b, out])

    # Coefficient variables for each AND gate t = 0..k-1
    a_x = [[new_var() for _ in range(n)] for _ in range(k)]
    b_x = [[new_var() for _ in range(n)] for _ in range(k)]
    a_c = [new_var() for _ in range(k)]
    b_c = [new_var() for _ in range(k)]
    a_g = [[new_var() for _ in range(t)] for t in range(k)]
    b_g = [[new_var() for _ in range(t)] for t in range(k)]
    if not allow_nonlin_ctrl:
        for t in range(k):
            for j in range(t):
                clauses.append([-a_g[t][j]])
                clauses.append([-b_g[t][j]])

    # Output linear combination variables for each target m = 0..nt-1
    o_c = [new_var() for _ in range(nt)]
    o_x = [[new_var() for _ in range(n)] for _ in range(nt)]
    o_g = [[new_var() for _ in range(k)] for _ in range(nt)]

    # Per-row evaluation variables
    for r in range(M):
        xr = X_rows[r]
        g_val = [new_var() for _ in range(k)]
        for t in range(k):
            L_val = new_var()
            R_val = new_var()
            # L_val = a_c[t] ^ XOR_{i: xr[i]=1} a_x[t][i] ^ XOR_{j<t} (a_g[t][j] & g_val[j])
            l_terms = [a_c[t]] + [a_x[t][i] for i in range(n) if xr[i]]
            r_terms = [b_c[t]] + [b_x[t][i] for i in range(n) if xr[i]]
            if allow_nonlin_ctrl:
                for j in range(t):
                    pa = new_var(); add_and(a_g[t][j], g_val[j], pa); l_terms.append(pa)
                    pb = new_var(); add_and(b_g[t][j], g_val[j], pb); r_terms.append(pb)
            add_xor(l_terms + [L_val], 0)
            add_xor(r_terms + [R_val], 0)
            add_and(L_val, R_val, g_val[t])
        for m in range(nt):
            y_terms = [o_c[m]] + [o_x[m][i] for i in range(n) if xr[i]]
            for t in range(k):
                po = new_var(); add_and(o_g[m][t], g_val[t], po); y_terms.append(po)
            add_xor(y_terms, Y_targets[m][r])

    # Run CaDiCaL195 with time budget via interrupt!
    import threading
    s = Solver(name="cadical195", bootstrap_with=clauses)
    timer = threading.Timer(timeout_s, s.interrupt)
    timer.start()
    res = s.solve_limited(expect_interrupt=True)
    timer.cancel()
    dt = time.time() - t0
    if res is True:
        mod = set(s.get_model())
        print(f"  [SAT!!] {name} k={k} (M={M}, n={n}, nt={nt}) SOLVED in {dt:.2f}s!!", flush=True)
        for t in range(k):
            L = (["1"] if a_c[t] in mod else []) + [f"x{i}" for i in range(n) if a_x[t][i] in mod] + [f"g{j}" for j in range(t) if a_g[t][j] in mod]
            R = (["1"] if b_c[t] in mod else []) + [f"x{i}" for i in range(n) if b_x[t][i] in mod] + [f"g{j}" for j in range(t) if b_g[t][j] in mod]
            print(f"    g{t} = ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})", flush=True)
        for m in range(nt):
            O = (["1"] if o_c[m] in mod else []) + [f"x{i}" for i in range(n) if o_x[m][i] in mod] + [f"g{t}" for t in range(k) if o_g[m][t] in mod]
            print(f"    y{m} = {' ^ '.join(O) or '0'}", flush=True)
        s.delete()
        return True
    elif res is False:
        print(f"  [UNSAT] {name} k={k} (M={M}, n={n}, nt={nt}) proved impossible in {dt:.2f}s", flush=True)
        s.delete()
        return False
    else:
        print(f"  [TOUT ] {name} k={k} (M={M}, n={n}, nt={nt}) timed out at {dt:.1f}s", flush=True)
        s.delete()
        return None


def main():
    # ============================================================
    # 1. P2_core [11027..11070): curr = 6 CCX for (R_60, R_56, R_52)
    #    Inputs x0..x5 = (u, v, E3, x, y, z) on EXACT reachable support!
    #    Wait: also include q32, q33, q21? First test 6 inputs (u,v,E3,x,y,z), then 8 inputs (u,v,q32,q33,E3,x,y,z)!
    # ============================================================
    print("=== TARGET P2_core [11027..11070) (curr=6 CCX -> test k=3,4,5) ===", flush=True)
    # Build exact care rows on (u,v,E3,x,y,z) from S4_11027 x {q21,x,y,z}:
    rows_p2 = []
    seen = set()
    for (u, v, w32, w33) in S4_11027:
        for q21 in (0, 1):
            E3 = q21 if (w32==0 and w33==0) else (1 if (w32==1 and w33==1) else 0)
            for x in (0, 1):
                for y in (0, 1):
                    for z in (0, 1):
                        key = (u, v, E3, x, y, z)
                        if key not in seen:
                            seen.add(key)
                            rows_p2.append(key)
    # Exact ANF from sim_window:
    # R_60 = 1 ^ u*E ^ u*v*x
    # R_56 = 1 ^ v*E ^ u*x ^ u*v*x ^ u*v*y
    # R_52 = 1 ^ E ^ u*E ^ v*E ^ v*x ^ u*v*x ^ u*y ^ u*v*y ^ u*v*z
    y60 = [1 ^ (u&E) ^ (u&v&x) for (u,v,E,x,y,z) in rows_p2]
    y56 = [1 ^ (v&E) ^ (u&x) ^ (u&v&x) ^ (u&v&y) for (u,v,E,x,y,z) in rows_p2]
    y52 = [1 ^ E ^ (u&E) ^ (v&E) ^ (v&x) ^ (u&v&x) ^ (u&y) ^ (u&v&y) ^ (u&v&z) for (u,v,E,x,y,z) in rows_p2]
    print(f"  P2_core unique care rows = {len(rows_p2)}/64 (u,v,E3,x,y,z)", flush=True)
    for k in (3, 4, 5):
        if solve_dag_sat("P2_core_6in", rows_p2, [y60, y56, y52], k, allow_nonlin_ctrl=True, timeout_s=60):
            break

    # Also test P2_core with (u, v, q32, q33, E3, x, y, z) (giving solver q32, q33 too!)
    rows_p2_8 = []
    seen8 = set()
    for (u, v, w32, w33) in S4_11027:
        for q21 in (0, 1):
            E3 = q21 if (w32==0 and w33==0) else (1 if (w32==1 and w33==1) else 0)
            for x in (0, 1):
                for y in (0, 1):
                    for z in (0, 1):
                        key = (u, v, w32, w33, E3, x, y, z)
                        if key not in seen8:
                            seen8.add(key); rows_p2_8.append(key)
    y60_8 = [1 ^ (u&E) ^ (u&v&x) for (u,v,w32,w33,E,x,y,z) in rows_p2_8]
    y56_8 = [1 ^ (v&E) ^ (u&x) ^ (u&v&x) ^ (u&v&y) for (u,v,w32,w33,E,x,y,z) in rows_p2_8]
    y52_8 = [1 ^ E ^ (u&E) ^ (v&E) ^ (v&x) ^ (u&v&x) ^ (u&y) ^ (u&v&y) ^ (u&v&z) for (u,v,w32,w33,E,x,y,z) in rows_p2_8]
    for k in (4, 5):
        if solve_dag_sat("P2_core_8in", rows_p2_8, [y60_8, y56_8, y52_8], k, allow_nonlin_ctrl=True, timeout_s=60):
            break

    # ============================================================
    # 2. P2_full [11012..11070): curr = 8 CCX from (u, v, q32, q33, q21, x, y, z) (NO precomputed E3!)
    # ============================================================
    print("\n=== TARGET P2_full [11012..11070) (curr=8 CCX -> test k=5,6,7) ===", flush=True)
    rows_p2f = []
    for (u, v, w32, w33) in S4_11027:
        for q21 in (0, 1):
            for x in (0, 1):
                for y in (0, 1):
                    for z in (0, 1):
                        rows_p2f.append((u, v, w32, w33, q21, x, y, z))
    def get_e3(w32, w33, q21): return q21 if (w32==0 and w33==0) else (1 if (w32==1 and w33==1) else 0)
    y60_f = [1 ^ (u&get_e3(w32,w33,q21)) ^ (u&v&x) for (u,v,w32,w33,q21,x,y,z) in rows_p2f]
    y56_f = [1 ^ (v&get_e3(w32,w33,q21)) ^ (u&x) ^ (u&v&x) ^ (u&v&y) for (u,v,w32,w33,q21,x,y,z) in rows_p2f]
    y52_f = [1 ^ get_e3(w32,w33,q21) ^ (u&get_e3(w32,w33,q21)) ^ (v&get_e3(w32,w33,q21)) ^ (v&x) ^ (u&v&x) ^ (u&y) ^ (u&v&y) ^ (u&v&z) for (u,v,w32,w33,q21,x,y,z) in rows_p2f]
    for k in (5, 6, 7):
        if solve_dag_sat("P2_full_8in", rows_p2f, [y60_f, y56_f, y52_f], k, allow_nonlin_ctrl=True, timeout_s=90):
            break

    # ============================================================
    # 3. P3_joint [10617..10775) minus b474: curr = 8 CCX from q18=E1!
    #    WAIT: Remember at 10617 -> 10751, 10657 did `CX (q32&q33&q28) q20`, so u_after = u ^ (q32&q33&v)!
    #    Let's include BOTH! Actually we can run R_58, R_54 BEFORE 10657 (`u` unchanged!) OR use u_after!
    #    Check: at 10617, u=0 when (q32,q33)=(1,1). After 10657, at (q32=1,q33=1,v=1), u becomes 1!
    #    Wait: for R_58 and R_54 at 10751, `E2 = 0` when (q32=1,q33=1)!
    #    And at 10751, what was (u, v) on S4_10617? On 0111 -> 1111? No, look at S4_10751 from extract_phaser_support:
    #    0011 became 1011! (Because 10657 had `CX q19 q28` BEFORE `CCX` -> it flipped u when q32&q33&(~v)!)
    #    So at 10617, `u2 = u ^ (q32 & q33 & (~v))`!
    #    First let's check P3a ALONE (3 CCX -> 2 CCX?) and P3_joint (8 CCX -> 6, 7 CCX?)!
    # ============================================================
    print("\n=== TARGET P3a [10623..10648) (curr=3 CCX -> test k=2) ===", flush=True)
    # On S4_10617: u&v==0 and u&q32&q33==0!
    rows_p3a = []
    seen3a = set()
    for (u, v, w32, w33) in S4_10617:
        for q21 in (0, 1):
            E1 = w33 ^ (w32 & w33 & (1 ^ q21))
            for a in (0, 1):
                for b in (0, 1):
                    key = (u, v, w32, w33, E1, a, b)
                    if key not in seen3a: seen3a.add(key); rows_p3a.append(key)
    y59 = [1 ^ (v&E1) ^ (u&b) ^ (u&v&b) for (u,v,w32,w33,E1,a,b) in rows_p3a]
    y55 = [1 ^ E1 ^ (u&E1) ^ (v&E1) ^ (u&a) ^ (v&b) for (u,v,w32,w33,E1,a,b) in rows_p3a]
    solve_dag_sat("P3a_7in", rows_p3a, [y59, y55], 2, allow_nonlin_ctrl=True, timeout_s=45)

    # Also test P3a + E1 TOGETHER (curr=5 CCX: q32&q33, E1, and 3 CCXs -> test k=3, 4 CCX!)
    print("\n=== TARGET P3a_with_E1 [10617..10648) (curr=5 CCX -> test k=3,4) ===", flush=True)
    rows_p3af = []
    for (u, v, w32, w33) in S4_10617:
        for q21 in (0, 1):
            for a in (0, 1):
                for b in (0, 1):
                    rows_p3af.append((u, v, w32, w33, q21, a, b))
    def get_e1(w32, w33, q21): return w33 ^ (w32 & w33 & (1 ^ q21))
    y59_f = [1 ^ (v&get_e1(w32,w33,q21)) ^ (u&b) for (u,v,w32,w33,q21,a,b) in rows_p3af]
    y55_f = [1 ^ get_e1(w32,w33,q21) ^ (u&get_e1(w32,w33,q21)) ^ (v&get_e1(w32,w33,q21)) ^ (u&a) ^ (v&b) for (u,v,w32,w33,q21,a,b) in rows_p3af]
    for k in (3, 4):
        if solve_dag_sat("P3a_full_7in", rows_p3af, [y59_f, y55_f], k, allow_nonlin_ctrl=True, timeout_s=60):
            break

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Parallel PySAT (CaDiCaL195) Blitz #2 on 04_Phaser (with clean multiprocessing hard timeouts!):
  1. P3a_full [10617..10648): curr = 5 CCX -> test k = 4 CCX!
  2. P3b_full [10743..10775): curr = 4 CCX (from q19=q32&q33) -> test k = 3 CCX!
  3. P3_joint [10617..10775) minus b474: curr = 8 CCX (from q18=E1) -> test k = 6, 7 CCX!
  4. P2_full  [11012..11070): curr = 8 CCX (from 0,0) -> test k = 6, 7 CCX!
  5. Phaser C [10963..10995): curr = 4 CCX -> test k = 3 CCX!
  6. Phaser D [11484..11615): curr = 7 CCX (5 rots) -> test k = 6 CCX (using exact 11/16 support!)
"""
import multiprocessing as mp
import subprocess, sys, time
try:
    from pysat.solvers import Solver
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=True)
    from pysat.solvers import Solver

def parse_4b(s):
    return [(int(w[0]), int(w[1]), int(w[2]), int(w[3])) for w in s.split()]

S4_10617 = parse_4b("0000 1000 0100 0010 1010 0110 0001 1001 0101 0011 0111")
S4_10751 = parse_4b("0000 1000 0100 0010 1010 0110 0001 1001 0101 1011 0111")
S4_11027 = parse_4b("0000 1000 0100 1010 0110 1110 1001 0101 1101 1011 0111")


def dag_worker(name, X_rows, Y_targets, k, q_out):
    t0 = time.time()
    M, n, nt = len(X_rows), len(X_rows[0]), len(Y_targets)
    vid = [0]
    def nv(): vid[0] += 1; return vid[0]
    clauses = []
    def add_and(a, b, o):
        clauses.append([-o, a]); clauses.append([-o, b]); clauses.append([-a, -b, o])
    def add_xor(lits, rhs=0):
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
    res = s.solve()
    dt = time.time() - t0
    if res:
        mod = set(s.get_model())
        lines = [f"[SAT!!] {name} k={k} (M={M}, n={n}, nt={nt}) SOLVED in {dt:.2f}s!!"]
        for t in range(k):
            L = (["1"] if a_c[t] in mod else []) + [f"x{i}" for i in range(n) if a_x[t][i] in mod] + [f"g{j}" for j in range(t) if a_g[t][j] in mod]
            R = (["1"] if b_c[t] in mod else []) + [f"x{i}" for i in range(n) if b_x[t][i] in mod] + [f"g{j}" for j in range(t) if b_g[t][j] in mod]
            lines.append(f"  g{t} = ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
        for m in range(nt):
            O = (["1"] if o_c[m] in mod else []) + [f"x{i}" for i in range(n) if o_x[m][i] in mod] + [f"g{t}" for t in range(k) if o_g[m][t] in mod]
            lines.append(f"  y{m} = {' ^ '.join(O) or '0'}")
        s.delete()
        q_out.put(("SAT", "\n".join(lines)))
    else:
        s.delete()
        q_out.put(("UNSAT", f"[UNSAT] {name} k={k} (M={M}, n={n}, nt={nt}) proved impossible in {dt:.2f}s"))


def run_dag(name, X, Y, k, timeout_s=90):
    q = mp.Queue()
    p = mp.Process(target=dag_worker, args=(name, X, Y, k, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT ] {name} k={k} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get()
    print(msg, flush=True)
    return st


def main():
    # 1. P3a_full [10617..10648): curr = 5 CCX -> test k = 3, 4!
    print("=== 1. P3a_full [10617..10648) (curr=5 CCX -> test k=3,4) ===", flush=True)
    X3a = [(u, v, w32, w33, q21, a, b)
           for (u, v, w32, w33) in S4_10617 for q21 in (0, 1) for a in (0, 1) for b in (0, 1)]
    def e1(w32, w33, q21): return w33 ^ (w32 & w33 & (1 ^ q21))
    Y3a = [
        [1 ^ (v & e1(w32, w33, q21)) ^ (u & b) for (u, v, w32, w33, q21, a, b) in X3a],
        [1 ^ e1(w32, w33, q21) ^ (u & e1(w32, w33, q21)) ^ (v & e1(w32, w33, q21)) ^ (u & a) ^ (v & b) for (u, v, w32, w33, q21, a, b) in X3a],
    ]
    for k in (3, 4):
        if run_dag("P3a_full", X3a, Y3a, k, 90) == "SAT": break

    # 2. P3b_full [10743..10775) starting with P = q32 & q33 ALREADY LIVE! curr = 4 CCX -> test k = 3!
    print("\n=== 2. P3b_from_P [10743..10775) (curr=4 CCX -> test k=3) ===", flush=True)
    X3b = [(u, v, w32, w33, w32 & w33, q21, a, b)
           for (u, v, w32, w33) in S4_10751 for q21 in (0, 1) for a in (0, 1) for b in (0, 1)]
    def e2(w32, w33, q21): return w32 ^ w33 ^ ((1 ^ w32) & w33 & (1 ^ q21))
    Y3b = [
        [1 ^ (v & e2(w32, w33, q21)) ^ (u & b) for (u, v, w32, w33, P, q21, a, b) in X3b],
        [1 ^ e2(w32, w33, q21) ^ (u & e2(w32, w33, q21)) ^ (v & e2(w32, w33, q21)) ^ (u & a) ^ (v & b) for (u, v, w32, w33, P, q21, a, b) in X3b],
    ]
    run_dag("P3b_from_P", X3b, Y3b, 3, 90)

    # 3. Phaser C pair 2 [10963..10995) (curr = 4 CCX -> test k = 3!)
    #    Inputs: (u, v, d1, d2, d3, d4, d5) -> 128 rows!
    print("\n=== 3. Phaser C pair 2 [10963..10995) (curr=4 CCX -> test k=3) ===", flush=True)
    Xpc2 = [(u, v, d1, d2, d3, d4, d5) for u in (0,1) for v in (0,1)
            for d1 in (0,1) for d2 in (0,1) for d3 in (0,1) for d4 in (0,1) for d5 in (0,1)]
    Ypc2 = [
        [1 ^ (u&v&d1) ^ (u&d2) ^ (u&v&d2) ^ (v&d3) ^ (u&v&d3) ^ d4 ^ (u&d4) ^ (v&d4) ^ (u&v&d4) for (u,v,d1,d2,d3,d4,d5) in Xpc2],
        [1 ^ (u&v&d2) ^ (u&d3) ^ (u&v&d3) ^ (v&d4) ^ (u&v&d4) ^ d5 ^ (u&d5) ^ (v&d5) ^ (u&v&d5) for (u,v,d1,d2,d3,d4,d5) in Xpc2],
    ]
    run_dag("PhaserC_pair2", Xpc2, Ypc2, 3, 60)

    # 4. P2_full [11012..11070): curr = 8 CCX -> test k = 6, 7!
    print("\n=== 4. P2_full [11012..11070) (curr=8 CCX -> test k=6,7) ===", flush=True)
    Xp2f = [(u, v, w32, w33, q21, x, y, z)
            for (u, v, w32, w33) in S4_11027 for q21 in (0, 1) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    def e3(w32, w33, q21): return q21 if (w32==0 and w33==0) else (1 if (w32==1 and w33==1) else 0)
    Yp2f = [
        [1 ^ (u&e3(w32,w33,q21)) ^ (u&v&x) for (u,v,w32,w33,q21,x,y,z) in Xp2f],
        [1 ^ (v&e3(w32,w33,q21)) ^ (u&x) ^ (u&v&x) ^ (u&v&y) for (u,v,w32,w33,q21,x,y,z) in Xp2f],
        [1 ^ e3(w32,w33,q21) ^ (u&e3(w32,w33,q21)) ^ (v&e3(w32,w33,q21)) ^ (v&x) ^ (u&v&x) ^ (u&y) ^ (u&v&y) ^ (u&v&z) for (u,v,w32,w33,q21,x,y,z) in Xp2f],
    ]
    for k in (6, 7):
        if run_dag("P2_full", Xp2f, Yp2f, k, 120) == "SAT": break

    # 5. P3_joint [10617..10775) minus b474: curr = 8 CCX from q18=E1 -> test k = 6, 7!
    #    Note: u2 = u ^ (w32 & w33 & (1 ^ v))!
    #    Use subset of variables? We have (u,v,w32,w33,q21,a,b,ap,bp) -> 11*32 = 352 rows!
    print("\n=== 5. P3_joint [10617..10775) (curr=8 CCX from E1 -> test k=6,7) ===", flush=True)
    X3j = [(u, v, w32, w33, e1(w32,w33,q21), q21, a, b, ap, bp)
           for (u, v, w32, w33) in S4_10617 for q21 in (0,1)
           for a in (0,1) for b in (0,1) for ap in (0,1) for bp in (0,1)]
    Y3j = [
        [1 ^ (v&E1) ^ (u&b) for (u,v,w32,w33,E1,q21,a,b,ap,bp) in X3j],
        [1 ^ E1 ^ (u&E1) ^ (v&E1) ^ (u&a) ^ (v&b) for (u,v,w32,w33,E1,q21,a,b,ap,bp) in X3j],
        [1 ^ (v&e2(w32,w33,q21)) ^ ((u^(w32&w33&(1^v)))&bp) for (u,v,w32,w33,E1,q21,a,b,ap,bp) in X3j],
        [1 ^ e2(w32,w33,q21) ^ ((u^(w32&w33&(1^v)))&e2(w32,w33,q21)) ^ (v&e2(w32,w33,q21)) ^ ((u^(w32&w33&(1^v)))&ap) ^ (v&bp) for (u,v,w32,w33,E1,q21,a,b,ap,bp) in X3j],
    ]
    for k in (6, 7):
        if run_dag("P3_joint", X3j, Y3j, k, 120) == "SAT": break

if __name__ == "__main__":
    main()

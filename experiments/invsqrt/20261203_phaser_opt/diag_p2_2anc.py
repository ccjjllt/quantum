#!/usr/bin/env python3
"""
Diagnostic + 5.50 TE (-0.50 TE = -18.00 cost) & q32/q33-enabled 5.00 TE (-1.00 TE = -36.00 cost)
compiler for P2_core [11027..11070) on 2 ancillas (q18, q19).

Tests:
  1. 2-ancilla GL2 K=5 with NO exit HMR constraint at all (just 3 rotations on 2 ancillas)
     -> immediately tells us if 2-ancilla width itself allows K=5!
  2. 2-ancilla GL2 K=5 WITH 1 extra cubic CCZ on W1 or W2 (cost = 5.50 TE vs 6.00 TE = -0.50 TE!)
  3. 2-ancilla GL2 K=5 ALLOWING q32, q33 as read-only inputs (M=88 rows on (u,v,q32,q33,q21,x,y,z)?)
     Wait: on (u,v,q32,q33,q21) there are 22 reachable rows, x,y,z = 8 -> M=176 rows!
     Check if knowing q32, q33 separately (instead of only E3) unlocks 0-TE-cleanup 5-CCX!
"""
import multiprocessing as mp
import subprocess, sys, time
try:
    from pysat.solvers import Solver
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=True)
    from pysat.solvers import Solver

S4_11027 = [(int(s[0]), int(s[1]), int(s[2]), int(s[3]))
            for s in "0000 1000 0100 1010 0110 1110 1001 0101 1101 1011 0111".split()]

ROWS = []
_seen = set()
for (u, v, w32, w33) in S4_11027:
    for q21 in (0, 1):
        E3 = q21 if (w32 == 0 and w33 == 0) else (1 if (w32 == 1 and w33 == 1) else 0)
        for x in (0, 1):
            for y in (0, 1):
                for z in (0, 1):
                    k = (u, v, E3, x, y, z)
                    if k not in _seen:
                        _seen.add(k)
                        ROWS.append(k)

Y_TAR = [
    [1 ^ (u & E) ^ (u & v & x) for (u, v, E, x, y, z) in ROWS],
    [1 ^ (v & E) ^ (u & x) ^ (u & v & x) ^ (u & v & y) for (u, v, E, x, y, z) in ROWS],
    [1 ^ E ^ (u & E) ^ (v & E) ^ (v & x) ^ (u & v & x) ^ (u & y) ^ (u & v & y) ^ (u & v & z) for (u, v, E, x, y, z) in ROWS],
]
IN_NAMES = ["u", "v", "x", "y", "z"]
GL2 = [
    (1, 0, 0, 1, "I"),
    (1, 1, 0, 1, "CX_B2A"),
    (1, 0, 1, 1, "CX_A2B"),
    (0, 1, 1, 0, "SWAP"),
    (0, 1, 1, 1, "SWAP+CX_A2B"),
    (1, 1, 1, 0, "SWAP+CX_B2A"),
]


def worker_no_hmr(label, K, allow_1ccz, q_out):
    """
    If allow_1ccz == -1: NO exit HMR constraint at all (pure 2-ancilla reachability of the 3 rotations!).
    If allow_1ccz == 1: W2 = quad(RO) ^ c2_E*E3 ^ c2_D*DEBT ^ (L_c & R_c & S_c)?
      Even simpler: W1 = quad(RO, W2) ^ c1_E*E3 ^ c1_D*DEBT ^ (P_a & P_b & P_c) where P_a,P_b,P_c affine in (RO, W2)!
      Paying W1's single extra cubic term costs 0.50 TE (`CCZ if b_W1`) -> total 5.50 TE (-0.50 TE)!
    """
    t0 = time.time()
    M = len(ROWS)
    RO = [(u, v, x, y, z) for (u, v, E, x, y, z) in ROWS]
    E_COL = [E for (u, v, E, x, y, z) in ROWS]
    DEBT_COL = [(u & v & (x ^ z)) for (u, v, E, x, y, z) in ROWS]

    Q_RO = []
    Q_RO_NAMES = ["1"] + IN_NAMES + [f"{IN_NAMES[i]}*{IN_NAMES[j]}" for i in range(5) for j in range(i + 1, 5)]
    for r in range(M):
        u, v, x, y, z = RO[r]
        vec = [1, u, v, x, y, z] + [RO[r][i] & RO[r][j] for i in range(5) for j in range(i + 1, 5)]
        Q_RO.append(vec)
    NQ = len(Q_RO[0])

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
            clauses.append([-cur, -nxt, -aux]); clauses.append([-cur, nxt, aux])
            clauses.append([cur, -nxt, aux]); clauses.append([cur, nxt, -aux])
            cur = aux
        last = lits[-1]
        if rhs == 0: clauses.append([-cur, last]); clauses.append([cur, -last])
        else: clauses.append([cur, last]); clauses.append([-cur, -last])
    def add_onehot(vs):
        clauses.append(vs[:])
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                clauses.append([-vs[i], -vs[j]])
    def add_gl2_vars():
        vs = [nv() for _ in range(6)]; add_onehot(vs); return vs
    def apply_gl2(vs, A_var, B_var):
        AB = nv(); add_xor([A_var, B_var, AB], 0)
        vals = {(1,0): A_var, (0,1): B_var, (1,1): AB}
        at, bt = [], []
        for k, (aA, aB, bA, bB, _) in enumerate(GL2):
            pa = nv(); add_and(vs[k], vals[(aA, aB)], pa); at.append(pa)
            pb = nv(); add_and(vs[k], vals[(bA, bB)], pb); bt.append(pb)
        Ap, Bp = nv(), nv()
        add_xor(at + [Ap], 0); add_xor(bt + [Bp], 0)
        return Ap, Bp

    gl_pre = [add_gl2_vars() for _ in range(K)]
    for k in (1, 4, 5): clauses.append([-gl_pre[0][k]])
    ac = [nv() for _ in range(K)]; bc = [nv() for _ in range(K)]
    ax = [[nv() for _ in range(5)] for _ in range(K)]
    bx = [[nv() for _ in range(5)] for _ in range(K)]
    ao = [nv() for _ in range(K)]; bo = [nv() for _ in range(K)]

    st_sel = [[nv() for _ in range(K)] for _ in range(3)]
    for m in range(3): add_onehot(st_sel[m])
    oc = [nv() for _ in range(3)]
    ox = [[nv() for _ in range(5)] for _ in range(3)]
    oa = [nv() for _ in range(3)]; ob = [nv() for _ in range(3)]

    if allow_1ccz >= 0:
        gl_end = add_gl2_vars()
        q2 = [nv() for _ in range(NQ)]; c2_E = nv(); c2_D = nv()
        q1 = [nv() for _ in range(NQ)]; r1_c = nv(); r1_x = [nv() for _ in range(5)]; c1_E = nv(); c1_D = nv()
        if allow_1ccz == 1:
            # 1 CCZ term on W1: P1 & P2 & P3 (affine in RO, W2)
            pc = [nv() for _ in range(3)]
            px = [[nv() for _ in range(5)] for _ in range(3)]
            pw = [nv() for _ in range(3)]
        elif allow_1ccz == 2:
            # 1 CCZ term on W2: P1 & P2 & P3 (affine in RO)
            pc = [nv() for _ in range(3)]
            px = [[nv() for _ in range(5)] for _ in range(3)]

    for r in range(M):
        ro = RO[r]
        A_cur, B_cur = nv(), nv()
        clauses.append([A_cur if E_COL[r] else -A_cur])
        clauses.append([-B_cur])
        A_post_list, B_post_list = [], []
        for t in range(K):
            Ap, Bp = apply_gl2(gl_pre[t], A_cur, B_cur)
            Lv, Rv, prod = nv(), nv(), nv()
            pao = nv(); add_and(ao[t], Bp, pao)
            pbo = nv(); add_and(bo[t], Bp, pbo)
            add_xor([ac[t]] + [ax[t][i] for i in range(5) if ro[i]] + [pao, Lv], 0)
            add_xor([bc[t]] + [bx[t][i] for i in range(5) if ro[i]] + [pbo, Rv], 0)
            add_and(Lv, Rv, prod)
            A_post = nv(); add_xor([Ap, prod, A_post], 0)
            A_post_list.append(A_post); B_post_list.append(Bp)
            A_cur, B_cur = A_post, Bp

        for m in range(3):
            at, bt = [], []
            for t in range(K):
                pa = nv(); add_and(st_sel[m][t], A_post_list[t], pa); at.append(pa)
                pb = nv(); add_and(st_sel[m][t], B_post_list[t], pb); bt.append(pb)
            Asel, Bsel = nv(), nv()
            add_xor(at + [Asel], 0); add_xor(bt + [Bsel], 0)
            p_oa = nv(); add_and(oa[m], Asel, p_oa)
            p_ob = nv(); add_and(ob[m], Bsel, p_ob)
            add_xor([oc[m]] + [ox[m][i] for i in range(5) if ro[i]] + [p_oa, p_ob], Y_TAR[m][r])

        if allow_1ccz >= 0:
            W1, W2 = apply_gl2(gl_end, A_cur, B_cur)
            w2_t = [q2[j] for j in range(NQ) if Q_RO[r][j]]
            if E_COL[r]: w2_t.append(c2_E)
            if DEBT_COL[r]: w2_t.append(c2_D)
            if allow_1ccz == 2:
                pv = []
                for k3 in range(3):
                    v = nv()
                    add_xor([pc[k3]] + [px[k3][i] for i in range(5) if ro[i]] + [v], 0)
                    pv.append(v)
                p12 = nv(); add_and(pv[0], pv[1], p12)
                p123 = nv(); add_and(p12, pv[2], p123)
                w2_t.append(p123)
            add_xor(w2_t + [W2], 0)

            r1_lin = nv()
            add_xor([r1_c] + [r1_x[i] for i in range(5) if ro[i]] + [r1_lin], 0)
            w1_cross = nv(); add_and(W2, r1_lin, w1_cross)
            w1_t = [q1[j] for j in range(NQ) if Q_RO[r][j]] + [w1_cross]
            if E_COL[r]: w1_t.append(c1_E)
            if DEBT_COL[r]: w1_t.append(c1_D)
            if allow_1ccz == 1:
                pv = []
                for k3 in range(3):
                    v = nv(); pwv = nv(); add_and(pw[k3], W2, pwv)
                    add_xor([pc[k3]] + [px[k3][i] for i in range(5) if ro[i]] + [pwv, v], 0)
                    pv.append(v)
                p12 = nv(); add_and(pv[0], pv[1], p12)
                p123 = nv(); add_and(p12, pv[2], p123)
                w1_t.append(p123)
            add_xor(w1_t + [W1], 0)

    s = Solver(name="cadical195", bootstrap_with=clauses)
    res = s.solve()
    dt = time.time() - t0
    if res:
        mod = set(s.get_model())
        out = [f"[SAT!!] {label} K={K} SOLVED in {dt:.2f}s!!"]
        for t in range(K):
            gk = [k for k in range(6) if gl_pre[t][k] in mod][0]
            L = (["1"] if ac[t] in mod else []) + [IN_NAMES[i] for i in range(5) if ax[t][i] in mod] + (["B'"] if ao[t] in mod else [])
            R = (["1"] if bc[t] in mod else []) + [IN_NAMES[i] for i in range(5) if bx[t][i] in mod] + (["B'"] if bo[t] in mod else [])
            out.append(f"  Step #{t+1}: GL2={GL2[gk][4]} -> A' ^= ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
        rnames = ["R_60", "R_56", "R_52"]
        for m in range(3):
            st_i = [t + 1 for t in range(K) if st_sel[m][t] in mod][0]
            O = (["1"] if oc[m] in mod else []) + [IN_NAMES[i] for i in range(5) if ox[m][i] in mod]
            if oa[m] in mod: O.append("A_post")
            if ob[m] in mod: O.append("B_post")
            out.append(f"  {rnames[m]} after #{st_i}: {' ^ '.join(O) or '0'}")
        if allow_1ccz >= 0:
            ge = [k for k in range(6) if gl_end[k] in mod][0]
            p1q = [Q_RO_NAMES[j] for j in range(NQ) if q1[j] in mod]
            p1r = (["1"] if r1_c in mod else []) + [IN_NAMES[i] for i in range(5) if r1_x[i] in mod]
            p1e = (["E3"] if c1_E in mod else []) + (["u*v*(x^z)"] if c1_D in mod else [])
            p2q = [Q_RO_NAMES[j] for j in range(NQ) if q2[j] in mod] + (["E3"] if c2_E in mod else []) + (["u*v*(x^z)"] if c2_D in mod else [])
            out.append(f"  Exit GL2={GL2[ge][4]} -> (W1, W2):")
            out.append(f"    W1: ({' ^ '.join(p1q) or '0'}) ^ W2*({' ^ '.join(p1r) or '0'}) ^ ({' ^ '.join(p1e) or '0'})")
            out.append(f"    W2: {' ^ '.join(p2q) or '0'}")
            if allow_1ccz in (1, 2):
                ccz_s = []
                for k3 in range(3):
                    ts = (["1"] if pc[k3] in mod else []) + [IN_NAMES[i] for i in range(5) if px[k3][i] in mod]
                    if allow_1ccz == 1 and pw[k3] in mod: ts.append("W2")
                    ccz_s.append("(" + (" ^ ".join(ts) or "0") + ")")
                out.append(f"    CCZ (on W{allow_1ccz}): {' & '.join(ccz_s)}")
        s.delete()
        q_out.put(("SAT", "\n".join(out)))
    else:
        s.delete()
        q_out.put(("UNSAT", f"[UNSAT] {label} K={K} proved impossible in {dt:.2f}s"))


def run_t(label, K, allow_1ccz, timeout_s=90):
    q = mp.Queue()
    p = mp.Process(target=worker_no_hmr, args=(label, K, allow_1ccz, q))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT ] {label} K={K} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st


if __name__ == "__main__":
    print("=== P2_core 2-ANCILLA DIAGNOSTIC (NO-HMR & 1-CCZ 5.50 TE) ===", flush=True)
    st = run_t("NO_HMR_2anc", 5, -1, 90)
    if st == "SAT":
        run_t("1CCZ_on_W1_5.50TE", 5, 1, 120)
        run_t("1CCZ_on_W2_5.50TE", 5, 2, 120)

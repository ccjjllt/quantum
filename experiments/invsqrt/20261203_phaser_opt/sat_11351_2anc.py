#!/usr/bin/env python3
"""
EXACT 2-ANCILLA GL(2, F_2) SAT COMPILER FOR 04_Phaser BLOCK [11351..11473)!
CURRENT COST IN m8015625: 6.25 TE (5 CCX + 2 T + 0.75 CCZ = 225.00 cost!).
WE JUST PROVED:
  1) The two Z_POW 1.75 gates (L11379, L11431) satisfy f1 & f2 == 0 identically!
     So they collapse to ONE SINGLE Z_POW 1.75 (0.25 TE) on T_61 = f1 ^ f2!!
  2) At PC=11350, across ALL 3,133,452 inputs, u & v & q32 & ~q33 == 0 (so u & v & E4 == 0)!
  3) Thus after 11351 (1 CCX -> q18=0, q19=E4 = q32 & ~q33 & ~q21), we ONLY need 3 targets:
       R_53 (2^53): (u^v) ^ (u&a) ^ (v&b) ^ ((1^u^v)&E4)
       R_57 (2^57): 1 ^ v ^ s ^ (u&(b^s)) ^ (v&E4) ^ (u&v&(a^b^s))
       T_61 (2^61): 1 ^ u ^ (u&(s^E4)) ^ (u&v&b)     [1 single T^dag = 0.25 TE!]
     on the 6 read-only inputs (u, v, a, b, s) + initial scratch (q18=0, q19=E4)!

TARGETS TESTED (starting from q18=0, q19=E4, ALREADY paid 1.00 TE for 11351):
  - K = 3 CCX + 1 T + 0.00 CCZ = 4.25 TE  (SAVES -2.000 TE = -72.00 cost -> 59,798.71!!)
  - K = 3 CCX + 1 T + 0.50 CCZ = 4.75 TE  (SAVES -1.500 TE = -54.00 cost -> 59,816.71!!)
  - K = 4 CCX + 1 T + 0.00 CCZ = 5.25 TE  (SAVES -1.000 TE = -36.00 cost -> 59,834.71!!)
  - K = 4 CCX + 1 T + 0.50 CCZ = 5.75 TE  (SAVES -0.500 TE = -18.00 cost -> 59,852.71!!)

Also note: in exit HMR cleanup:
  - 0.00 CCZ means BOTH W1, W2 have NO E4 cubic term (only quad(u,v,a,b,s) + W2*lin + optional b520/b526 uv debt?).
    First test STRICTLY ZERO uv debt AND ZERO E4 (pure 0-TE immediate Z/CZ!), then allow 1 CCZ (`q32*q33*q21` = E4^quad)
    on W1, W2, or BOTH (if SAME cubic on W1 and W2, XOR their HMR bits into ONE single `CCZ if (b1^b2)` = 0.50 TE!!).
"""
import multiprocessing as mp
import subprocess, sys, time
try:
    from pysat.solvers import Solver
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=True)
    from pysat.solvers import Solver

S4_11350 = [(int(s[0]), int(s[1]), int(s[2]), int(s[3]))
            for s in "0000 1000 0100 0110 0010 1010 1001 0101 1101 1011 0111".split()]

# Build exact unique care rows on (u, v, a, b, s, E4)
ROWS = []
_seen = set()
for u, v, w32, s in S4_11350:
    for q21 in (0, 1):
        E4 = w32 & (1 ^ s) & (1 ^ q21)
        for a in (0, 1):
            for b in (0, 1):
                k = (u, v, a, b, s, E4)
                if k not in _seen:
                    _seen.add(k)
                    ROWS.append(k)

Y_TAR = [
    [(u ^ v) ^ (u & a) ^ (v & b) ^ ((1 ^ u ^ v) & E4) for (u, v, a, b, s, E4) in ROWS],
    [1 ^ v ^ s ^ (u & (b ^ s)) ^ (v & E4) ^ (u & v & (a ^ b ^ s)) for (u, v, a, b, s, E4) in ROWS],
    [1 ^ u ^ (u & (s ^ E4)) ^ (u & v & b) for (u, v, a, b, s, E4) in ROWS],
]
IN_NAMES = ["u", "v", "a", "b", "s"]
GL2 = [
    (1, 0, 0, 1, "I"),
    (1, 1, 0, 1, "CX_B2A"),
    (1, 0, 1, 1, "CX_A2B"),
    (0, 1, 1, 0, "SWAP"),
    (0, 1, 1, 1, "SWAP+CX_A2B"),
    (1, 1, 1, 0, "SWAP+CX_B2A"),
]


def worker_solve(label, K, allow_e4_ccz, allow_uv_debt, q_out):
    """
    allow_e4_ccz:
      0 -> ZERO cubic E4 allowed on W1 or W2 (0.00 TE exit cleanup!)
      1 -> E4 allowed on W1 AND/OR W2 (costs 0.50 TE = ONE `CCZ q32 q33 q21 if (c1*b1 ^ c2*b2)`!)
    allow_uv_debt:
      if True, also allow u*v*b and u*v*(a^b^s) (already paid at 33967..34584 via b520/b526!)
    """
    t0 = time.time()
    M = len(ROWS)
    RO = [(u, v, a, b, s) for (u, v, a, b, s, E4) in ROWS]
    E_COL = [E4 for (u, v, a, b, s, E4) in ROWS]
    # Exact downstream debt available from b520/b526? Wait: let's check pure 0-debt first!
    # In m8015625: b2802 (q19) had u*v*b, b2803 (q18) had u*v*(a^b^s).
    # We keep them optional ONLY when allow_uv_debt=True!
    D_UVB = [u & v & b for (u, v, a, b, s, E4) in ROWS]
    D_UVABS = [u & v & (a ^ b ^ s) for (u, v, a, b, s, E4) in ROWS]

    Q_RO = []
    Q_RO_NAMES = ["1"] + IN_NAMES + [f"{IN_NAMES[i]}*{IN_NAMES[j]}" for i in range(5) for j in range(i + 1, 5)]
    for r in range(M):
        vec = [1] + list(RO[r]) + [RO[r][i] & RO[r][j] for i in range(5) for j in range(i + 1, 5)]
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
    def add_gl2():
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

    gl_pre = [add_gl2() for _ in range(K)]
    # Start: A_0 = E4, B_0 = 0 (symmetry break t=0)
    for k in (1, 4, 5): clauses.append([-gl_pre[0][k]])
    gl_end = add_gl2()

    ac = [nv() for _ in range(K)]; bc = [nv() for _ in range(K)]
    ax = [[nv() for _ in range(5)] for _ in range(K)]
    bx = [[nv() for _ in range(5)] for _ in range(K)]
    ao = [nv() for _ in range(K)]; bo = [nv() for _ in range(K)]

    # Optional 1 mid-HMR after step t=0..K-2 (only if allow_e4_ccz >= 0)
    st_sel = [[nv() for _ in range(K)] for _ in range(3)]
    for m in range(3): add_onehot(st_sel[m])
    oc = [nv() for _ in range(3)]
    ox = [[nv() for _ in range(5)] for _ in range(3)]
    oa = [nv() for _ in range(3)]; ob = [nv() for _ in range(3)]

    q2 = [nv() for _ in range(NQ)]
    c2_E = nv() if allow_e4_ccz else None
    c2_d1 = nv() if allow_uv_debt else None
    c2_d2 = nv() if allow_uv_debt else None

    q1 = [nv() for _ in range(NQ)]
    r1_c = nv(); r1_x = [nv() for _ in range(5)]
    c1_E = nv() if allow_e4_ccz else None
    c1_d1 = nv() if allow_uv_debt else None
    c1_d2 = nv() if allow_uv_debt else None

    for r in range(M):
        ro = RO[r]
        A_cur, B_cur = nv(), nv()
        clauses.append([A_cur if E_COL[r] else -A_cur])
        clauses.append([-B_cur])
        Ap_l, Bp_l = [], []
        for t in range(K):
            Ap, Bp = apply_gl2(gl_pre[t], A_cur, B_cur)
            Lv, Rv, prod = nv(), nv(), nv()
            pao = nv(); add_and(ao[t], Bp, pao)
            pbo = nv(); add_and(bo[t], Bp, pbo)
            add_xor([ac[t]] + [ax[t][i] for i in range(5) if ro[i]] + [pao, Lv], 0)
            add_xor([bc[t]] + [bx[t][i] for i in range(5) if ro[i]] + [pbo, Rv], 0)
            add_and(Lv, Rv, prod)
            A_post = nv(); add_xor([Ap, prod, A_post], 0)
            Ap_l.append(A_post); Bp_l.append(Bp)
            A_cur, B_cur = A_post, Bp

        for m in range(3):
            at, bt = [], []
            for t in range(K):
                pa = nv(); add_and(st_sel[m][t], Ap_l[t], pa); at.append(pa)
                pb = nv(); add_and(st_sel[m][t], Bp_l[t], pb); bt.append(pb)
            Asel, Bsel = nv(), nv()
            add_xor(at + [Asel], 0); add_xor(bt + [Bsel], 0)
            p_oa = nv(); add_and(oa[m], Asel, p_oa)
            p_ob = nv(); add_and(ob[m], Bsel, p_ob)
            add_xor([oc[m]] + [ox[m][i] for i in range(5) if ro[i]] + [p_oa, p_ob], Y_TAR[m][r])

        W1, W2 = apply_gl2(gl_end, A_cur, B_cur)
        w2_t = [q2[j] for j in range(NQ) if Q_RO[r][j]]
        if allow_e4_ccz and E_COL[r]: w2_t.append(c2_E)
        if allow_uv_debt:
            if D_UVB[r]: w2_t.append(c2_d1)
            if D_UVABS[r]: w2_t.append(c2_d2)
        add_xor(w2_t + [W2], 0)

        r1_lin = nv()
        add_xor([r1_c] + [r1_x[i] for i in range(5) if ro[i]] + [r1_lin], 0)
        w1_cross = nv(); add_and(W2, r1_lin, w1_cross)
        w1_t = [q1[j] for j in range(NQ) if Q_RO[r][j]] + [w1_cross]
        if allow_e4_ccz and E_COL[r]: w1_t.append(c1_E)
        if allow_uv_debt:
            if D_UVB[r]: w1_t.append(c1_d1)
            if D_UVABS[r]: w1_t.append(c1_d2)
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
        for m, rnm in enumerate(["R_53 (2^53)", "R_57 (2^57)", "T_61 (1.75)"]):
            st_i = [t + 1 for t in range(K) if st_sel[m][t] in mod][0]
            O = (["1"] if oc[m] in mod else []) + [IN_NAMES[i] for i in range(5) if ox[m][i] in mod]
            if oa[m] in mod: O.append("A_post")
            if ob[m] in mod: O.append("B_post")
            out.append(f"  {rnm} after #{st_i}: {' ^ '.join(O) or '0'}")
        ge = [k for k in range(6) if gl_end[k] in mod][0]
        p1q = [Q_RO_NAMES[j] for j in range(NQ) if q1[j] in mod]
        p1r = (["1"] if r1_c in mod else []) + [IN_NAMES[i] for i in range(5) if r1_x[i] in mod]
        p1e = (["E4"] if allow_e4_ccz and c1_E in mod else [])
        if allow_uv_debt:
            if c1_d1 in mod: p1e.append("uvb")
            if c1_d2 in mod: p1e.append("uv(a^b^s)")
        p2q = [Q_RO_NAMES[j] for j in range(NQ) if q2[j] in mod]
        if allow_e4_ccz and c2_E in mod: p2q.append("E4")
        if allow_uv_debt:
            if c2_d1 in mod: p2q.append("uvb")
            if c2_d2 in mod: p2q.append("uv(a^b^s)")
        out.append(f"  Exit GL2={GL2[ge][4]} -> (W1, W2):")
        out.append(f"    W1: ({' ^ '.join(p1q) or '0'}) ^ W2*({' ^ '.join(p1r) or '0'}) ^ ({' ^ '.join(p1e) or '0'})")
        out.append(f"    W2: {' ^ '.join(p2q) or '0'}")
        s.delete(); q_out.put(("SAT", "\n".join(out)))
    else:
        s.delete(); q_out.put(("UNSAT", f"[UNSAT] {label} K={K} proved impossible in {dt:.2f}s"))


def run_t(label, K, e4, debt, timeout_s=120):
    q = mp.Queue()
    p = mp.Process(target=worker_solve, args=(label, K, e4, debt, q))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT ] {label} K={K} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st


if __name__ == "__main__":
    print(f"=== 11351..11473 2-ANCILLA GL2 SAT COMPILER (M={len(ROWS)}, curr=6.25 TE) ===", flush=True)
    # 1. K=3 (4.25 TE -> -2.00 TE!! / 4.75 TE -> -1.50 TE!!)
    run_t("K3_noE4_noDebt_4.25TE", 3, False, False, 60)
    run_t("K3_E4_noDebt_4.75TE", 3, True, False, 90)
    run_t("K3_E4_uvDebt_4.75TE", 3, True, True, 90)
    # 2. K=4 (5.25 TE -> -1.00 TE!! / 5.75 TE -> -0.50 TE!!)
    st = run_t("K4_noE4_noDebt_5.25TE", 4, False, False, 120)
    if st != "SAT":
        st = run_t("K4_noE4_uvDebt_5.25TE", 4, False, True, 120)
    if st != "SAT":
        st = run_t("K4_E4_noDebt_5.75TE", 4, True, False, 120)
    if st != "SAT":
        run_t("K4_E4_uvDebt_5.75TE", 4, True, True, 120)

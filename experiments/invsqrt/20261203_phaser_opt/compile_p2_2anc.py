#!/usr/bin/env python3
"""
EXACT 2-ANCILLA PHYSICAL 5-CCX COMPILER FOR P2_core [11027..11070) (-1.000 TE = -36.00 COST!!).

Physical interface of [11027..11070):
  - Read-only inputs: u=q20, v=q28, x=q35, y=q14, z=q10 (and q32, q33, q21)
  - Scratch wires at entry (PC=11027): q18 = E3, q19 = 0!
  - Required Z_POW rotations (modulo flip, since X q; Z_POW q; X q is free):
      y0 (2^60): 1 ^ u*E3 ^ u*v*x
      y1 (2^56): 1 ^ v*E3 ^ u*x ^ u*v*x ^ u*v*y
      y2 (2^52): 1 ^ E3 ^ u*E3 ^ v*E3 ^ v*x ^ u*v*x ^ u*y ^ u*v*y ^ u*v*z
    on the EXACT 56 reachable rows of (u, v, E3, x, y, z) across ALL 3,133,452 legal inputs!
  - Required 0-TE HMR cleanup at exit (t = 5):
      1) First HMR wire W1 (either q19 or q18): W1 MUST equal a degree-<=2 function of
         (u, v, x, y, z, W2) (100% payable on the spot by Z/CZ for 0.0 TE!)
         OR optionally also + d_uvx*(u*v*x) + d_uvy*(u*v*y) + d_uvz*(u*v*z) (which 11176..11509 ALREADY pays!)
      2) Second HMR wire W2: W2 MUST equal a degree-<=2 function of (u, v, x, y, z) PLUS c_E * E3
         (100% payable by Z/CZ + existing 11326..11327 `CZ q32 q21; CZ q21 q19 if b515` for 0.0 TE!!).

Tests BOTH:
  - Mode A (ULTRA-CLEAN): ZERO u*v*L debt (W1 pure Z/CZ in {u,v,x,y,z,W2}, W2 pure Z/CZ + c_E*E3!)
  - Mode B (ALLOW EXISTING 11176..11509 DEBT): W1 may also use c_E1*E3 or u*v*(x^y^z) if needed!
  - Also checks 1 intermediate HMR (at t=2 or t=3) if 0-intermediate-HMR is UNSAT!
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

# Build exact 56 care rows on (u, v, E3, x, y, z)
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
IN_NAMES = ["u", "v", "x", "y", "z"]  # 5 read-only wires (indices 0,1,3,4,5 of ROWS; index 2 is E3 on q18!)


def worker_solve(label, K, allow_uv_debt, allow_mid_hmr, hmr_order_19_first, q_out):
    """
    Physical 2-ancilla schedule of K CCXs on (A=q18, B=q19) starting from (A_0=E3, B_0=0).
    At each step t = 1..K:
      - tgt[t] in {0 (A), 1 (B)} selects which ancilla receives the CCX!
      - If tgt[t] == 0: A_t = A_{t-1} ^ (L_t & R_t), B_t = B_{t-1}, where L_t, R_t are affine in (1, u, v, x, y, z, B_{t-1})
      - If tgt[t] == 1: B_t = B_{t-1} ^ (L_t & R_t), A_t = A_{t-1}, where L_t, R_t are affine in (1, u, v, x, y, z, A_{t-1})
      (Optional mid-HMR: if allow_mid_hmr == t, reset B_t -> 0 right after step t if B_t is quad(u,v,x,y,z,A_t)!)
    Each target m in {0,1,2} is matched at some step s_m in {1..K}:
      Y_TAR[m] = oc_m ^ sum_i ox_{m,i} in_i ^ oa_m * A_{s_m} ^ ob_m * B_{s_m}!
      (Note: we can force s_0, s_1, s_2 to be ANY steps in 1..K — even multiple rotations at the same step!)
    Exit cleanup at t = K:
      - W1 = B_K (if hmr_order_19_first) else A_K; W2 = the other wire.
      - W1 = quad(u, v, x, y, z, W2) [+ optional u*v*(x,y,z) debt if allow_uv_debt]!
      - W2 = quad(u, v, x, y, z) ^ c_E * E3!
    """
    t0 = time.time()
    M = len(ROWS)
    # 5 read-only inputs per row:
    RO = [(u, v, x, y, z) for (u, v, E, x, y, z) in ROWS]
    E_COL = [E for (u, v, E, x, y, z) in ROWS]

    # Precompute quadratic basis of RO (1 + 5 + C(5,2) = 16 terms)
    Q_RO = []
    Q_RO_NAMES = ["1"] + IN_NAMES + [f"{IN_NAMES[i]}*{IN_NAMES[j]}" for i in range(5) for j in range(i + 1, 5)]
    for r in range(M):
        u, v, x, y, z = RO[r]
        vec = [1, u, v, x, y, z]
        for i in range(5):
            for j in range(i + 1, 5):
                vec.append(RO[r][i] & RO[r][j])
        Q_RO.append(vec)
    NQ = len(Q_RO[0])  # 16

    # Optional extra debt terms on W1: u*v*x, u*v*y, u*v*z, u*v*E? Only u*v*(x,y,z) and E3!
    UV_EXTRA = [[RO[r][0] & RO[r][1] & RO[r][2],
                 RO[r][0] & RO[r][1] & RO[r][3],
                 RO[r][0] & RO[r][1] & RO[r][4],
                 E_COL[r]] for r in range(M)]
    UV_NAMES = ["u*v*x", "u*v*y", "u*v*z", "E3"]

    vid = [0]
    def nv(): vid[0] += 1; return vid[0]
    clauses = []

    def add_and(a, b, o):
        clauses.append([-o, a]); clauses.append([-o, b]); clauses.append([-a, -b, o])

    def add_ite(sel, t_lit, f_lit, o):
        # o = sel ? t_lit : f_lit
        clauses.append([-sel, -t_lit, o]); clauses.append([-sel, t_lit, -o])
        clauses.append([sel, -f_lit, o]); clauses.append([sel, f_lit, -o])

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

    # Gate parameters for t = 0..K-1
    tgt = [nv() for _ in range(K)]  # 0=q18(A), 1=q19(B)
    ac = [nv() for _ in range(K)]
    bc = [nv() for _ in range(K)]
    ax = [[nv() for _ in range(5)] for _ in range(K)]
    bx = [[nv() for _ in range(5)] for _ in range(K)]
    ao = [nv() for _ in range(K)]  # coeff of OTHER ancilla in L_t
    bo = [nv() for _ in range(K)]  # coeff of OTHER ancilla in R_t

    # Rotation readout parameters for m = 0..2:
    # Choose which step s_m in 1..K (one-hot st_sel[m][t] for t=1..K)
    st_sel = [[nv() for _ in range(K)] for _ in range(3)]
    for m in range(3):
        # Exactly one t in 0..K-1 (representing step t+1)
        clauses.append(st_sel[m][:])
        for i in range(K):
            for j in range(i + 1, K):
                clauses.append([-st_sel[m][i], -st_sel[m][j]])
    oc = [nv() for _ in range(3)]
    ox = [[nv() for _ in range(5)] for _ in range(3)]
    oa = [nv() for _ in range(3)]
    ob = [nv() for _ in range(3)]

    # HMR cleanup coefficients at t = K:
    # W2 = sum q2[j]*Q_RO[j] ^ c2_E * E3
    q2 = [nv() for _ in range(NQ)]
    c2_E = nv()
    # W1 = sum q1[j]*Q_RO[j] ^ W2 * (r1_c ^ sum r1_x[i]*RO[i]) [^ sum d1[j]*UV_EXTRA[j]]
    q1 = [nv() for _ in range(NQ)]
    r1_c = nv()
    r1_x = [nv() for _ in range(5)]
    d1 = [nv() for _ in range(4)] if allow_uv_debt else []

    # Optional mid-HMR on B right after step allow_mid_hmr (1-based)
    if allow_mid_hmr > 0:
        qm = [nv() for _ in range(NQ)]
        rm_c = nv()
        rm_x = [nv() for _ in range(5)]

    # Per-row unrolling
    for r in range(M):
        ro = RO[r]
        # Step 0: A_0 = E_COL[r], B_0 = 0 (encoded via constant vars? Just use literal polarity!)
        # Make explicit vars A[0..K], B[0..K]
        A = [nv() for _ in range(K + 1)]
        B = [nv() for _ in range(K + 1)]
        clauses.append([A[0] if E_COL[r] else -A[0]])
        clauses.append([-B[0]])

        for t in range(K):
            # other = tgt[t] ? A[t] : B[t]
            oth = nv()
            add_ite(tgt[t], A[t], B[t], oth)
            Lv, Rv, prod = nv(), nv(), nv()
            pao = nv(); add_and(ao[t], oth, pao)
            pbo = nv(); add_and(bo[t], oth, pbo)
            lt = [ac[t]] + [ax[t][i] for i in range(5) if ro[i]] + [pao]
            rt = [bc[t]] + [bx[t][i] for i in range(5) if ro[i]] + [pbo]
            add_xor(lt + [Lv], 0)
            add_xor(rt + [Rv], 0)
            add_and(Lv, Rv, prod)
            # If tgt[t]==0: A_next = A[t] ^ prod, B_next = B[t]
            # If tgt[t]==1: A_next = A[t], B_next = B[t] ^ prod
            pA = nv(); add_and(-tgt[t], prod, pA)
            pB = nv(); add_and(tgt[t], prod, pB)
            add_xor([A[t], pA, A[t + 1]], 0)
            if allow_mid_hmr == t + 1:
                B_pre = nv()
                add_xor([B[t], pB, B_pre], 0)
                # Constrain B_pre == quad(ro, A[t+1])
                m_lin = nv()
                add_xor([rm_c] + [rm_x[i] for i in range(5) if ro[i]] + [m_lin], 0)
                m_w = nv(); add_and(A[t + 1], m_lin, m_w)
                q_terms = [qm[j] for j in range(NQ) if Q_RO[r][j]] + [m_w]
                add_xor(q_terms + [B_pre], 0)
                clauses.append([-B[t + 1]])  # HMR resets B to 0!
            else:
                add_xor([B[t], pB, B[t + 1]], 0)

        # Match each target rotation m = 0..2 at its selected step!
        for m in range(3):
            # A_sel = XOR_t (st_sel[m][t] & A[t+1]), B_sel = XOR_t (st_sel[m][t] & B[t+1])
            a_sel_terms, b_sel_terms = [], []
            for t in range(K):
                pa = nv(); add_and(st_sel[m][t], A[t + 1], pa); a_sel_terms.append(pa)
                pb = nv(); add_and(st_sel[m][t], B[t + 1], pb); b_sel_terms.append(pb)
            Asel, Bsel = nv(), nv()
            add_xor(a_sel_terms + [Asel], 0)
            add_xor(b_sel_terms + [Bsel], 0)
            p_oa = nv(); add_and(oa[m], Asel, p_oa)
            p_ob = nv(); add_and(ob[m], Bsel, p_ob)
            yt = [oc[m]] + [ox[m][i] for i in range(5) if ro[i]] + [p_oa, p_ob]
            add_xor(yt, Y_TAR[m][r])

        # Exit HMR cleanup at t = K!
        W1 = B[K] if hmr_order_19_first else A[K]
        W2 = A[K] if hmr_order_19_first else B[K]
        # W2 = sum q2[j]*Q_RO[r][j] ^ c2_E*E_COL[r]
        w2_terms = [q2[j] for j in range(NQ) if Q_RO[r][j]] + ([c2_E] if E_COL[r] else [])
        add_xor(w2_terms + [W2], 0)
        # W1 = sum q1[j]*Q_RO[r][j] ^ W2*(r1_c ^ sum r1_x[i]*ro[i]) [^ debt]
        r1_lin = nv()
        add_xor([r1_c] + [r1_x[i] for i in range(5) if ro[i]] + [r1_lin], 0)
        w1_cross = nv(); add_and(W2, r1_lin, w1_cross)
        w1_terms = [q1[j] for j in range(NQ) if Q_RO[r][j]] + [w1_cross]
        if allow_uv_debt:
            w1_terms += [d1[j] for j in range(4) if UV_EXTRA[r][j]]
        add_xor(w1_terms + [W1], 0)

    s = Solver(name="cadical195", bootstrap_with=clauses)
    res = s.solve()
    dt = time.time() - t0
    if res:
        mod = set(s.get_model())
        out = [f"[SAT!!] {label} K={K} SOLVED in {dt:.2f}s!!"]
        for t in range(K):
            tw = "q19" if tgt[t] in mod else "q18"
            ow = "q18" if tgt[t] in mod else "q19"
            L = (["1"] if ac[t] in mod else []) + [IN_NAMES[i] for i in range(5) if ax[t][i] in mod] + ([ow] if ao[t] in mod else [])
            R = (["1"] if bc[t] in mod else []) + [IN_NAMES[i] for i in range(5) if bx[t][i] in mod] + ([ow] if bo[t] in mod else [])
            out.append(f"  CCX #{t+1} -> {tw} ^= ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
            if allow_mid_hmr == t + 1:
                mq = [Q_RO_NAMES[j] for j in range(NQ) if qm[j] in mod]
                mr = (["1"] if rm_c in mod else []) + [IN_NAMES[i] for i in range(5) if rm_x[i] in mod]
                out.append(f"  MID-HMR q19 -> phase = ({' ^ '.join(mq) or '0'}) ^ q18*({' ^ '.join(mr) or '0'})")
        rnames = ["R_60 (2^60)", "R_56 (2^56)", "R_52 (2^52)"]
        for m in range(3):
            st_i = [t + 1 for t in range(K) if st_sel[m][t] in mod][0]
            O = (["1"] if oc[m] in mod else []) + [IN_NAMES[i] for i in range(5) if ox[m][i] in mod]
            if oa[m] in mod: O.append("q18")
            if ob[m] in mod: O.append("q19")
            out.append(f"  {rnames[m]} at after CCX #{st_i}: {' ^ '.join(O) or '0'}")
        w1n, w2n = ("q19", "q18") if hmr_order_19_first else ("q18", "q19")
        p1q = [Q_RO_NAMES[j] for j in range(NQ) if q1[j] in mod]
        p1r = (["1"] if r1_c in mod else []) + [IN_NAMES[i] for i in range(5) if r1_x[i] in mod]
        p1d = [UV_NAMES[j] for j in range(4) if allow_uv_debt and d1[j] in mod]
        p2q = [Q_RO_NAMES[j] for j in range(NQ) if q2[j] in mod] + (["E3"] if c2_E in mod else [])
        out.append(f"  HMR #1 ({w1n}): phase = ({' ^ '.join(p1q) or '0'}) ^ {w2n}*({' ^ '.join(p1r) or '0'}) ^ DEBT({' ^ '.join(p1d) or '0'})")
        out.append(f"  HMR #2 ({w2n}): phase = {' ^ '.join(p2q) or '0'}")
        s.delete()
        q_out.put(("SAT", "\n".join(out)))
    else:
        s.delete()
        q_out.put(("UNSAT", f"[UNSAT] {label} K={K} proved impossible in {dt:.2f}s"))


def run_with_timeout(label, K, allow_uv_debt, allow_mid_hmr, hmr19, timeout_s=90):
    q = mp.Queue()
    p = mp.Process(target=worker_solve, args=(label, K, allow_uv_debt, allow_mid_hmr, hmr19, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join()
        print(f"  [TOUT ] {label} K={K} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    status, msg = q.get()
    print(msg, flush=True)
    return status


def main():
    print(f"=== 2-ANCILLA PHYSICAL 5-CCX COMPILER FOR P2_core [11027..11070) (M={len(ROWS)}) ===", flush=True)
    # Try ULTRA-CLEAN (ZERO u*v*L debt, ZERO mid-HMR) FIRST!
    for h19, hlbl in [(True, "hmr19_18"), (False, "hmr18_19")]:
        st = run_with_timeout(f"CLEAN_{hlbl}_mid0", 5, False, 0, h19, 90)
        if st == "SAT": return
    # Try WITH EXISTING DEBT (u*v*(x,y,z) or E3 on W1, ZERO mid-HMR)!
    for h19, hlbl in [(True, "hmr19_18"), (False, "hmr18_19")]:
        st = run_with_timeout(f"DEBT_{hlbl}_mid0", 5, True, 0, h19, 120)
        if st == "SAT": return
    # Try WITH 1 MID-HMR on q19 after CCX #2 or #3 (0 extra TE!!)!
    for mid in (2, 3):
        st = run_with_timeout(f"CLEAN_mid{mid}", 5, False, mid, True, 90)
        if st == "SAT": return
        st = run_with_timeout(f"DEBT_mid{mid}", 5, True, mid, True, 90)
        if st == "SAT": return


if __name__ == "__main__":
    main()

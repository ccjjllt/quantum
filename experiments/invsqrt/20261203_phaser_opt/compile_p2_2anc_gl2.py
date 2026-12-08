#!/usr/bin/env python3
"""
EXACT 2-ANCILLA PHYSICAL 5-CCX COMPILER WITH FULL GL(2, F_2) MIXING + FLEXIBLE MID-HMR
FOR P2_core [11027..11070) (-1.000 TE = -36.00 COST!!).

Upgrades over compile_p2_2anc.py:
  1) FULL GL(2, F_2) invertible linear mixing (I, CX B->A, CX A->B, SWAP, SWAP;CX B->A, SWAP;CX A->B)
     on (A=q18, B=q19) BEFORE every CCX step t=0..K-1 AND before exit HMR! (0.0 TE!)
  2) Exact 0-TE cleanup allowed on EVERY HMR (mid-circuit AND exit W1, W2):
       phase = quad(u, v, x, y, z, surviving_wire) ^ c_E * E3 ^ c_debt * (u & v & (x ^ z))
     - c_E * E3 is 0.0 TE via existing 11327..11328 (`CZ q32 q21; CZ q21 q19`)!
     - c_debt * (u & v & (x ^ z)) is 0.0 TE via existing b514 deferred Clifford (11177..11514)!
  3) Mode 1: 0 mid-HMR, NO u*v*(x^z) debt (ultra-clean, b514=0!)
     Mode 2: 0 mid-HMR, WITH u*v*(x^z) debt (0.0 TE via existing b514!)
     Mode 3: Dynamic mid-HMR allowed after ANY step t=1..K-1 (on B_post, A_post, or A_post^B_post!),
             with 0-TE cleanup (both clean and with b514 debt)!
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

# 6 elements of GL(2, F_2): (a_from_A, a_from_B, b_from_A, b_from_B, name)
GL2 = [
    (1, 0, 0, 1, "I"),
    (1, 1, 0, 1, "CX_B2A"),
    (1, 0, 1, 1, "CX_A2B"),
    (0, 1, 1, 0, "SWAP"),
    (0, 1, 1, 1, "SWAP+CX_A2B"),  # A'=B, B'=A^B
    (1, 1, 1, 0, "SWAP+CX_B2A"),  # A'=A^B, B'=A
]


def worker_solve(label, K, allow_debt, allow_mid_hmr, max_mid_hmrs, q_out):
    t0 = time.time()
    M = len(ROWS)
    RO = [(u, v, x, y, z) for (u, v, E, x, y, z) in ROWS]
    E_COL = [E for (u, v, E, x, y, z) in ROWS]
    DEBT_COL = [(u & v & (x ^ z)) for (u, v, E, x, y, z) in ROWS]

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
        vs = [nv() for _ in range(6)]
        add_onehot(vs)
        return vs

    def apply_gl2(vs, A_var, B_var):
        # A' = XOR_k vs[k] & (aA*A ^ aB*B), B' = XOR_k vs[k] & (bA*A ^ bB*B)
        AB = nv(); add_xor([A_var, B_var, AB], 0)
        vals = { (1,0): A_var, (0,1): B_var, (1,1): AB }
        a_terms, b_terms = [], []
        for k, (aA, aB, bA, bB, _) in enumerate(GL2):
            pa = nv(); add_and(vs[k], vals[(aA, aB)], pa); a_terms.append(pa)
            pb = nv(); add_and(vs[k], vals[(bA, bB)], pb); b_terms.append(pb)
        Ap, Bp = nv(), nv()
        add_xor(a_terms + [Ap], 0)
        add_xor(b_terms + [Bp], 0)
        return Ap, Bp

    # GL(2) mixing before each CCX step t=0..K-1, and before exit HMR
    # Symmetry breaking at t=0: (A_0, B_0) = (E3, 0), so only 3 distinct GL(2) outcomes:
    #   I -> (E3, 0), CX_A2B -> (E3, E3), SWAP -> (0, E3)
    gl_pre = [add_gl2_vars() for _ in range(K)]
    for k in (1, 4, 5):  # redundant with (0, 2, 3) when B_0 == 0
        clauses.append([-gl_pre[0][k]])
    gl_end = add_gl2_vars()

    # CCX always targets A' using affine(RO, B') controls!
    ac = [nv() for _ in range(K)]
    bc = [nv() for _ in range(K)]
    ax = [[nv() for _ in range(5)] for _ in range(K)]
    bx = [[nv() for _ in range(5)] for _ in range(K)]
    ao = [nv() for _ in range(K)]
    bo = [nv() for _ in range(K)]

    # Optional mid-HMR after step t = 0..K-2 (1-based steps 1..K-1)
    # 4 modes: 0=none, 1=HMR B, 2=HMR A, 3=HMR A^B (leaving other wire alive, reset wire -> 0)
    if allow_mid_hmr:
        hmr_m = [[nv() for _ in range(4)] for _ in range(K - 1)]
        for t in range(K - 1):
            add_onehot(hmr_m[t])
        # Optional limit on number of mid-HMRs
        if max_mid_hmrs == 1:
            for i in range(K - 1):
                for j in range(i + 1, K - 1):
                    # at least one is mode 0 (none)
                    clauses.append([hmr_m[i][0], hmr_m[j][0]])
        mid_q = [[nv() for _ in range(NQ)] for _ in range(K - 1)]
        mid_rc = [nv() for _ in range(K - 1)]
        mid_rx = [[nv() for _ in range(5)] for _ in range(K - 1)]
        mid_cE = [nv() for _ in range(K - 1)]
        mid_cD = [nv() for _ in range(K - 1)] if allow_debt else [None] * (K - 1)
    else:
        hmr_m = None

    # Rotation readouts: after CCX #t (BEFORE any mid-HMR after step t!)
    st_sel = [[nv() for _ in range(K)] for _ in range(3)]
    for m in range(3):
        add_onehot(st_sel[m])
    oc = [nv() for _ in range(3)]
    ox = [[nv() for _ in range(5)] for _ in range(3)]
    oa = [nv() for _ in range(3)]
    ob = [nv() for _ in range(3)]

    # Exit HMR cleanup on (W1, W2) = GL2_end(A_K, B_K):
    # First HMR W1, then HMR W2!
    # W2 = quad(RO) ^ c2_E * E3 [^ c2_D * DEBT]
    q2 = [nv() for _ in range(NQ)]
    c2_E = nv()
    c2_D = nv() if allow_debt else None
    # W1 = quad(RO) ^ W2 * lin(RO) ^ c1_E * E3 [^ c1_D * DEBT]
    q1 = [nv() for _ in range(NQ)]
    r1_c = nv()
    r1_x = [nv() for _ in range(5)]
    c1_E = nv()
    c1_D = nv() if allow_debt else None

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
            lt = [ac[t]] + [ax[t][i] for i in range(5) if ro[i]] + [pao]
            rt = [bc[t]] + [bx[t][i] for i in range(5) if ro[i]] + [pbo]
            add_xor(lt + [Lv], 0)
            add_xor(rt + [Rv], 0)
            add_and(Lv, Rv, prod)
            A_post = nv()
            add_xor([Ap, prod, A_post], 0)
            B_post = Bp
            A_post_list.append(A_post)
            B_post_list.append(B_post)

            if allow_mid_hmr and t < K - 1:
                AB_post = nv(); add_xor([A_post, B_post, AB_post], 0)
                # Mode 0 (none): A_next=A_post, B_next=B_post
                # Mode 1 (HMR B): W_hmr=B_post, W_keep=A_post, A_next=A_post, B_next=0
                # Mode 2 (HMR A): W_hmr=A_post, W_keep=B_post, A_next=0, B_next=B_post
                # Mode 3 (HMR A^B): W_hmr=AB_post, W_keep=A_post, A_next=A_post, B_next=0
                A_next, B_next = nv(), nv()
                # If m==0: A_next=A_post, B_next=B_post
                # If m==1 or m==3: A_next=A_post, B_next=0
                # If m==2: A_next=0, B_next=B_post
                # Thus A_next = A_post & (-hmr_m[t][2])!
                # And B_next = B_post & (hmr_m[t][0] | hmr_m[t][2])!
                add_and(A_post, -hmr_m[t][2], A_next)
                b_alive = nv()
                # b_alive <-> (hmr_m[t][0] | hmr_m[t][2]) <-> (-hmr_m[t][1] & -hmr_m[t][3])
                add_and(-hmr_m[t][1], -hmr_m[t][3], b_alive)
                add_and(B_post, b_alive, B_next)

                # Constrain W_hmr == quad(RO, W_keep) ^ cE*E3 ^ cD*DEBT whenever not mode 0!
                # W_hmr_sel = m1&B_post ^ m2&A_post ^ m3&AB_post
                # W_keep_sel = m1&A_post ^ m2&B_post ^ m3&A_post
                wh1 = nv(); add_and(hmr_m[t][1], B_post, wh1)
                wh2 = nv(); add_and(hmr_m[t][2], A_post, wh2)
                wh3 = nv(); add_and(hmr_m[t][3], AB_post, wh3)
                W_hmr = nv(); add_xor([wh1, wh2, wh3, W_hmr], 0)

                wk_a = nv(); add_and(-hmr_m[t][0], -hmr_m[t][2], wk_a)  # m1 | m3
                wka_v = nv(); add_and(wk_a, A_post, wka_v)
                wkb_v = nv(); add_and(hmr_m[t][2], B_post, wkb_v)
                W_keep = nv(); add_xor([wka_v, wkb_v, W_keep], 0)

                ml = nv()
                add_xor([mid_rc[t]] + [mid_rx[t][i] for i in range(5) if ro[i]] + [ml], 0)
                mw = nv(); add_and(W_keep, ml, mw)
                m_rhs_terms = [mid_q[t][j] for j in range(NQ) if Q_RO[r][j]] + [mw]
                if E_COL[r]: m_rhs_terms.append(mid_cE[t])
                if allow_debt and DEBT_COL[r]: m_rhs_terms.append(mid_cD[t])
                m_diff = nv()
                add_xor(m_rhs_terms + [W_hmr, m_diff], 0)
                # Enforce m_diff == 0 when NOT mode 0: hmr_m[t][0] | -m_diff
                clauses.append([hmr_m[t][0], -m_diff])

                A_cur, B_cur = A_next, B_next
            else:
                A_cur, B_cur = A_post, B_post

        # Match 3 rotation targets
        for m in range(3):
            a_sel_terms, b_sel_terms = [], []
            for t in range(K):
                pa = nv(); add_and(st_sel[m][t], A_post_list[t], pa); a_sel_terms.append(pa)
                pb = nv(); add_and(st_sel[m][t], B_post_list[t], pb); b_sel_terms.append(pb)
            Asel, Bsel = nv(), nv()
            add_xor(a_sel_terms + [Asel], 0)
            add_xor(b_sel_terms + [Bsel], 0)
            p_oa = nv(); add_and(oa[m], Asel, p_oa)
            p_ob = nv(); add_and(ob[m], Bsel, p_ob)
            yt = [oc[m]] + [ox[m][i] for i in range(5) if ro[i]] + [p_oa, p_ob]
            add_xor(yt, Y_TAR[m][r])

        # Exit HMR cleanup: apply gl_end to (A_cur, B_cur) -> (W1, W2)
        W1, W2 = apply_gl2(gl_end, A_cur, B_cur)
        w2_terms = [q2[j] for j in range(NQ) if Q_RO[r][j]]
        if E_COL[r]: w2_terms.append(c2_E)
        if allow_debt and DEBT_COL[r]: w2_terms.append(c2_D)
        add_xor(w2_terms + [W2], 0)

        r1_lin = nv()
        add_xor([r1_c] + [r1_x[i] for i in range(5) if ro[i]] + [r1_lin], 0)
        w1_cross = nv(); add_and(W2, r1_lin, w1_cross)
        w1_terms = [q1[j] for j in range(NQ) if Q_RO[r][j]] + [w1_cross]
        if E_COL[r]: w1_terms.append(c1_E)
        if allow_debt and DEBT_COL[r]: w1_terms.append(c1_D)
        add_xor(w1_terms + [W1], 0)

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
            if allow_mid_hmr and t < K - 1:
                mm = [k for k in range(4) if hmr_m[t][k] in mod][0]
                if mm > 0:
                    mname = ["none", "HMR B", "HMR A", "HMR A^B"][mm]
                    mq = [Q_RO_NAMES[j] for j in range(NQ) if mid_q[t][j] in mod]
                    mr = (["1"] if mid_rc[t] in mod else []) + [IN_NAMES[i] for i in range(5) if mid_rx[t][i] in mod]
                    ex = (["E3"] if mid_cE[t] in mod else []) + (["u*v*(x^z)"] if allow_debt and mid_cD[t] in mod else [])
                    out.append(f"    -> MID-{mname}: phase = ({' ^ '.join(mq) or '0'}) ^ W_keep*({' ^ '.join(mr) or '0'}) ^ ({' ^ '.join(ex) or '0'})")
        rnames = ["R_60 (2^60)", "R_56 (2^56)", "R_52 (2^52)"]
        for m in range(3):
            st_i = [t + 1 for t in range(K) if st_sel[m][t] in mod][0]
            O = (["1"] if oc[m] in mod else []) + [IN_NAMES[i] for i in range(5) if ox[m][i] in mod]
            if oa[m] in mod: O.append("A_post")
            if ob[m] in mod: O.append("B_post")
            out.append(f"  {rnames[m]} after Step #{st_i}: {' ^ '.join(O) or '0'}")
        ge = [k for k in range(6) if gl_end[k] in mod][0]
        p1q = [Q_RO_NAMES[j] for j in range(NQ) if q1[j] in mod]
        p1r = (["1"] if r1_c in mod else []) + [IN_NAMES[i] for i in range(5) if r1_x[i] in mod]
        p1e = (["E3"] if c1_E in mod else []) + (["u*v*(x^z)"] if allow_debt and c1_D in mod else [])
        p2q = [Q_RO_NAMES[j] for j in range(NQ) if q2[j] in mod] + (["E3"] if c2_E in mod else []) + (["u*v*(x^z)"] if allow_debt and c2_D in mod else [])
        out.append(f"  Exit GL2={GL2[ge][4]} -> (W1, W2):")
        out.append(f"    HMR #1 (W1): ({' ^ '.join(p1q) or '0'}) ^ W2*({' ^ '.join(p1r) or '0'}) ^ ({' ^ '.join(p1e) or '0'})")
        out.append(f"    HMR #2 (W2): {' ^ '.join(p2q) or '0'}")
        s.delete()
        q_out.put(("SAT", "\n".join(out)))
    else:
        s.delete()
        q_out.put(("UNSAT", f"[UNSAT] {label} K={K} proved impossible in {dt:.2f}s"))


def run_with_timeout(label, K, allow_debt, allow_mid_hmr, max_mid_hmrs, timeout_s=120):
    q = mp.Queue()
    p = mp.Process(target=worker_solve, args=(label, K, allow_debt, allow_mid_hmr, max_mid_hmrs, q))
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
    print(f"=== FULL GL(2,F_2) 2-ANCILLA 5-CCX COMPILER FOR P2_core [11027..11070) (M={len(ROWS)}) ===", flush=True)
    # 1. 0 mid-HMR, clean (ZERO debt!)
    if run_with_timeout("GL2_CLEAN_mid0", 5, False, False, 0, 120) == "SAT": return
    # 2. 0 mid-HMR, with existing b514 debt u*v*(x^z)
    if run_with_timeout("GL2_DEBT_mid0", 5, True, False, 0, 120) == "SAT": return
    # 3. Up to 1 mid-HMR, clean
    if run_with_timeout("GL2_CLEAN_mid1", 5, False, True, 1, 150) == "SAT": return
    # 4. Up to 1 mid-HMR, with b514 debt
    if run_with_timeout("GL2_DEBT_mid1", 5, True, True, 1, 150) == "SAT": return
    # 5. Unlimited mid-HMR, with b514 debt
    if run_with_timeout("GL2_DEBT_midANY", 5, True, True, 9, 180) == "SAT": return


if __name__ == "__main__":
    main()

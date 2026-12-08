#!/usr/bin/env python3
"""
EXACT ZERO-ERROR SAT BLITZ ON PHASER D [11484..11620) (curr=7 CCX) AND PHASER C [10907..11005) (curr=8 CCX)
using the EXACT all-3,133,452-input reachable truth tables extracted by extract_phaser_care_tables.py!

  - PhD (PC=11484, 8b): ONLY 195 / 256 reachable (uv==11 occurs on ONLY 3 inputs out of 3,133,452!!)
      * PhD_pair1 (L11535, L11541): curr=3 CCX -> test K=2 (2-ancilla GL2 with 0-TE HMR cleanup!)
      * PhD_pair2 (L11593, L11599): curr=3 CCX -> test K=2 (2-ancilla GL2 with 0-TE HMR cleanup!)
      * PhD_first3 (L11502, L11535, L11541): curr=4 CCX -> test K=3 (2-ancilla GL2 with 0-TE HMR cleanup!)
      * PhD_last4 (L11535, L11541, L11593, L11599): curr=6 CCX -> test K=4, 5 (unconstrained + 2-ancilla!)
      * PhD_all5: curr=7 CCX -> test K=5, 6!
  - PhC (PC=10907): ONLY 109 / 128 reachable on PhC_pair2 (uv==11 on ONLY 15 inputs!)
      * PhC_pair2 (L10986, L10992): curr=4 CCX -> test K=3 (2-ancilla GL2 with 0-TE HMR cleanup!)
"""
import multiprocessing as mp
import subprocess, sys, time
try:
    from pysat.solvers import Solver
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=True)
    from pysat.solvers import Solver

PHD_HEX = "7777777777777777777f777777777777777f777777777777777777777777777f"
PHC_P2_HEX = "fff777f7fff77777f777ff77f7f777f7"

GL2 = [
    (1, 0, 0, 1, "I"),
    (1, 1, 0, 1, "CX_B2A"),
    (1, 0, 1, 1, "CX_A2B"),
    (0, 1, 1, 0, "SWAP"),
    (0, 1, 1, 1, "SWAP+CX_A2B"),
    (1, 1, 1, 0, "SWAP+CX_B2A"),
]


def unpack_bits(hex_s, n):
    bs = bytes.fromhex(hex_s)
    return [i for i in range(n) if (bs[i >> 3] >> (i & 7)) & 1]


def solve_unconstrained(label, rows, y_tars, in_names, K, q_out):
    t0 = time.time()
    M = len(rows); n = len(in_names); nt = len(y_tars)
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

    ac = [nv() for _ in range(K)]; bc = [nv() for _ in range(K)]
    ax = [[nv() for _ in range(n)] for _ in range(K)]
    bx = [[nv() for _ in range(n)] for _ in range(K)]
    ag = [[nv() for _ in range(t)] for t in range(K)]
    bg = [[nv() for _ in range(t)] for t in range(K)]
    oc = [nv() for _ in range(nt)]
    ox = [[nv() for _ in range(n)] for _ in range(nt)]
    og = [[nv() for _ in range(K)] for _ in range(nt)]

    for r in range(M):
        x = rows[r]
        g = []
        for t in range(K):
            Lv, Rv, gv = nv(), nv(), nv()
            lt = [ac[t]] + [ax[t][i] for i in range(n) if x[i]]
            rt = [bc[t]] + [bx[t][i] for i in range(n) if x[i]]
            for j in range(t):
                pa = nv(); add_and(ag[t][j], g[j], pa); lt.append(pa)
                pb = nv(); add_and(bg[t][j], g[j], pb); rt.append(pb)
            add_xor(lt + [Lv], 0); add_xor(rt + [Rv], 0); add_and(Lv, Rv, gv)
            g.append(gv)
        for m in range(nt):
            yt = [oc[m]] + [ox[m][i] for i in range(n) if x[i]]
            for j in range(K):
                po = nv(); add_and(og[m][j], g[j], po); yt.append(po)
            add_xor(yt, y_tars[m][r])

    s = Solver(name="cadical195", bootstrap_with=clauses)
    res = s.solve(); dt = time.time() - t0
    if res:
        mod = set(s.get_model())
        out = [f"[UNCONSTR SAT!!] {label} K={K} (M={M}, n={n}, nt={nt}) SOLVED in {dt:.2f}s!!"]
        for t in range(K):
            L = (["1"] if ac[t] in mod else []) + [in_names[i] for i in range(n) if ax[t][i] in mod] + [f"g{j}" for j in range(t) if ag[t][j] in mod]
            R = (["1"] if bc[t] in mod else []) + [in_names[i] for i in range(n) if bx[t][i] in mod] + [f"g{j}" for j in range(t) if bg[t][j] in mod]
            out.append(f"  g{t} = ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
        for m in range(nt):
            O = (["1"] if oc[m] in mod else []) + [in_names[i] for i in range(n) if ox[m][i] in mod] + [f"g{j}" for j in range(K) if og[m][j] in mod]
            out.append(f"  y{m} = {' ^ '.join(O) or '0'}")
        s.delete(); q_out.put(("SAT", "\n".join(out)))
    else:
        s.delete(); q_out.put(("UNSAT", f"[UNCONSTR UNSAT] {label} K={K} (M={M}) impossible in {dt:.2f}s"))


def solve_2anc_gl2(label, rows, y_tars, in_names, K, allow_mid_hmr, q_out):
    """Exact physical 2-ancilla (q18=0, q19=0) GL(2,F_2) compiler with 0-TE exit HMR cleanup!"""
    t0 = time.time()
    M = len(rows); n = len(in_names); nt = len(y_tars)
    Q_RO_NAMES = ["1"] + in_names + [f"{in_names[i]}*{in_names[j]}" for i in range(n) for j in range(i + 1, n)]
    Q_RO = [[1] + list(r) + [r[i] & r[j] for i in range(n) for j in range(i + 1, n)] for r in rows]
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

    # At t=0: A_0 = 0, B_0 = 0 -> gl_pre[0] is fixed to I!
    gl_pre = [None] + [add_gl2() for _ in range(1, K)]
    gl_end = add_gl2()
    ac = [nv() for _ in range(K)]; bc = [nv() for _ in range(K)]
    ax = [[nv() for _ in range(n)] for _ in range(K)]
    bx = [[nv() for _ in range(n)] for _ in range(K)]
    ao = [nv() for _ in range(K)]; bo = [nv() for _ in range(K)]
    clauses.append([-ao[0]]); clauses.append([-bo[0]])

    if allow_mid_hmr:
        hmr_m = [[nv() for _ in range(4)] for _ in range(K - 1)]
        for t in range(K - 1): add_onehot(hmr_m[t])
        mid_q = [[nv() for _ in range(NQ)] for _ in range(K - 1)]
        mid_rc = [nv() for _ in range(K - 1)]
        mid_rx = [[nv() for _ in range(n)] for _ in range(K - 1)]
    else:
        hmr_m = None

    st_sel = [[nv() for _ in range(K)] for _ in range(nt)]
    for m in range(nt): add_onehot(st_sel[m])
    oc = [nv() for _ in range(nt)]
    ox = [[nv() for _ in range(n)] for _ in range(nt)]
    oa = [nv() for _ in range(nt)]; ob = [nv() for _ in range(nt)]

    q2 = [nv() for _ in range(NQ)]
    q1 = [nv() for _ in range(NQ)]
    r1_c = nv(); r1_x = [nv() for _ in range(n)]

    for r in range(M):
        ro = rows[r]
        A_cur, B_cur = nv(), nv()
        clauses.append([-A_cur]); clauses.append([-B_cur])
        Ap_l, Bp_l = [], []
        for t in range(K):
            if t == 0:
                Ap, Bp = A_cur, B_cur
            else:
                Ap, Bp = apply_gl2(gl_pre[t], A_cur, B_cur)
            Lv, Rv, prod = nv(), nv(), nv()
            pao = nv(); add_and(ao[t], Bp, pao)
            pbo = nv(); add_and(bo[t], Bp, pbo)
            add_xor([ac[t]] + [ax[t][i] for i in range(n) if ro[i]] + [pao, Lv], 0)
            add_xor([bc[t]] + [bx[t][i] for i in range(n) if ro[i]] + [pbo, Rv], 0)
            add_and(Lv, Rv, prod)
            A_post = nv(); add_xor([Ap, prod, A_post], 0)
            Ap_l.append(A_post); Bp_l.append(Bp)
            if allow_mid_hmr and t < K - 1:
                AB_post = nv(); add_xor([A_post, Bp, AB_post], 0)
                A_next, B_next = nv(), nv()
                add_and(A_post, -hmr_m[t][2], A_next)
                b_alive = nv(); add_and(-hmr_m[t][1], -hmr_m[t][3], b_alive)
                add_and(Bp, b_alive, B_next)
                wh1 = nv(); add_and(hmr_m[t][1], Bp, wh1)
                wh2 = nv(); add_and(hmr_m[t][2], A_post, wh2)
                wh3 = nv(); add_and(hmr_m[t][3], AB_post, wh3)
                W_hmr = nv(); add_xor([wh1, wh2, wh3, W_hmr], 0)
                wk_a = nv(); add_and(-hmr_m[t][0], -hmr_m[t][2], wk_a)
                wka_v = nv(); add_and(wk_a, A_post, wka_v)
                wkb_v = nv(); add_and(hmr_m[t][2], Bp, wkb_v)
                W_keep = nv(); add_xor([wka_v, wkb_v, W_keep], 0)
                ml = nv(); add_xor([mid_rc[t]] + [mid_rx[t][i] for i in range(n) if ro[i]] + [ml], 0)
                mw = nv(); add_and(W_keep, ml, mw)
                m_diff = nv()
                add_xor([mid_q[t][j] for j in range(NQ) if Q_RO[r][j]] + [mw, W_hmr, m_diff], 0)
                clauses.append([hmr_m[t][0], -m_diff])
                A_cur, B_cur = A_next, B_next
            else:
                A_cur, B_cur = A_post, Bp

        for m in range(nt):
            at, bt = [], []
            for t in range(K):
                pa = nv(); add_and(st_sel[m][t], Ap_l[t], pa); at.append(pa)
                pb = nv(); add_and(st_sel[m][t], Bp_l[t], pb); bt.append(pb)
            Asel, Bsel = nv(), nv()
            add_xor(at + [Asel], 0); add_xor(bt + [Bsel], 0)
            p_oa = nv(); add_and(oa[m], Asel, p_oa)
            p_ob = nv(); add_and(ob[m], Bsel, p_ob)
            add_xor([oc[m]] + [ox[m][i] for i in range(n) if ro[i]] + [p_oa, p_ob], y_tars[m][r])

        W1, W2 = apply_gl2(gl_end, A_cur, B_cur)
        add_xor([q2[j] for j in range(NQ) if Q_RO[r][j]] + [W2], 0)
        r1_lin = nv(); add_xor([r1_c] + [r1_x[i] for i in range(n) if ro[i]] + [r1_lin], 0)
        w1_cross = nv(); add_and(W2, r1_lin, w1_cross)
        add_xor([q1[j] for j in range(NQ) if Q_RO[r][j]] + [w1_cross, W1], 0)

    s = Solver(name="cadical195", bootstrap_with=clauses)
    res = s.solve(); dt = time.time() - t0
    if res:
        mod = set(s.get_model())
        out = [f"[2ANC-GL2 SAT!!] {label} K={K} (M={M}, n={n}, nt={nt}) SOLVED in {dt:.2f}s!!"]
        for t in range(K):
            gn = "I" if t == 0 else GL2[[k for k in range(6) if gl_pre[t][k] in mod][0]][4]
            L = (["1"] if ac[t] in mod else []) + [in_names[i] for i in range(n) if ax[t][i] in mod] + (["B'"] if ao[t] in mod else [])
            R = (["1"] if bc[t] in mod else []) + [in_names[i] for i in range(n) if bx[t][i] in mod] + (["B'"] if bo[t] in mod else [])
            out.append(f"  Step #{t+1}: GL2={gn} -> A' ^= ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
            if allow_mid_hmr and t < K - 1:
                mm = [k for k in range(4) if hmr_m[t][k] in mod][0]
                if mm > 0:
                    mname = ["none", "HMR B", "HMR A", "HMR A^B"][mm]
                    mq = [Q_RO_NAMES[j] for j in range(NQ) if mid_q[t][j] in mod]
                    mr = (["1"] if mid_rc[t] in mod else []) + [in_names[i] for i in range(n) if mid_rx[t][i] in mod]
                    out.append(f"    -> MID-{mname}: ({' ^ '.join(mq) or '0'}) ^ W_keep*({' ^ '.join(mr) or '0'})")
        for m in range(nt):
            st_i = [t + 1 for t in range(K) if st_sel[m][t] in mod][0]
            O = (["1"] if oc[m] in mod else []) + [in_names[i] for i in range(n) if ox[m][i] in mod]
            if oa[m] in mod: O.append("A_post")
            if ob[m] in mod: O.append("B_post")
            out.append(f"  y{m} after #{st_i}: {' ^ '.join(O) or '0'}")
        ge = [k for k in range(6) if gl_end[k] in mod][0]
        p1q = [Q_RO_NAMES[j] for j in range(NQ) if q1[j] in mod]
        p1r = (["1"] if r1_c in mod else []) + [in_names[i] for i in range(n) if r1_x[i] in mod]
        p2q = [Q_RO_NAMES[j] for j in range(NQ) if q2[j] in mod]
        out.append(f"  Exit GL2={GL2[ge][4]} -> HMR#1(W1)=({' ^ '.join(p1q) or '0'}) ^ W2*({' ^ '.join(p1r) or '0'}) | HMR#2(W2)={' ^ '.join(p2q) or '0'}")
        s.delete(); q_out.put(("SAT", "\n".join(out)))
    else:
        s.delete(); q_out.put(("UNSAT", f"[2ANC-GL2 UNSAT] {label} K={K} (M={M}) impossible in {dt:.2f}s"))


def run_fn(fn, args, timeout_s=90):
    q = mp.Queue()
    p = mp.Process(target=fn, args=args + (q,))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT ] {args[0]} K={args[4]} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st


def main():
    phd_idx = unpack_bits(PHD_HEX, 256)
    # Extract 8-bit rows: (u, v, q31, q3, q7, q11, q26, q34)
    phd_rows_all = [tuple((i >> k) & 1 for k in range(8)) for i in phd_idx]

    # Exact target truth tables on phd_rows_all
    def eval_phd(r):
        u, v, q31, q3, q7, q11, q26, q34 = r
        y_502 = 1 ^ (v & q31) ^ q3 ^ (v & q3)
        y_535 = 1 ^ (u & q31) ^ (v & q3) ^ (u & v & q3) ^ q7 ^ (u & q7) ^ (v & q7) ^ (u & v & q11)
        y_541 = 1 ^ (u & v & q31) ^ (u & q3) ^ (u & v & q3) ^ (v & q7) ^ (u & v & q7) ^ q11 ^ (u & q11) ^ (v & q11) ^ (u & v & q11)
        y_593 = 1 ^ (u & q7) ^ (v & q11) ^ (u & v & q11) ^ q26 ^ (u & q26) ^ (v & q26) ^ (u & v & q34)
        y_599 = 1 ^ (u & v & q7) ^ (u & q11) ^ (u & v & q11) ^ (v & q26) ^ (u & v & q26) ^ q34 ^ (u & q34) ^ (v & q34) ^ (u & v & q34)
        return y_502, y_535, y_541, y_593, y_599

    # 1. PhD_pair1 (u, v, q31, q3, q7, q11) -> deduplicate!
    p1_map = {}
    for r in phd_rows_all:
        k = r[:6]
        _, y535, y541, _, _ = eval_phd(r)
        p1_map[k] = (y535, y541)
    p1_rows = sorted(p1_map.keys())
    p1_ys = [[p1_map[k][0] for k in p1_rows], [p1_map[k][1] for k in p1_rows]]
    print(f"=== 1. PhD_pair1 [11508..11562) (M={len(p1_rows)}, curr=3 CCX -> K=2) ===", flush=True)
    st = run_fn(solve_unconstrained, ("PhD_pair1", p1_rows, p1_ys, ["u","v","q31","q3","q7","q11"], 2), 45)
    if st == "SAT":
        run_fn(solve_2anc_gl2, ("PhD_pair1_2anc", p1_rows, p1_ys, ["u","v","q31","q3","q7","q11"], 2, False), 60)

    # 2. PhD_pair2 (u, v, q7, q11, q26, q34) -> deduplicate!
    p2_map = {}
    for r in phd_rows_all:
        k = (r[0], r[1], r[4], r[5], r[6], r[7])
        _, _, _, y593, y599 = eval_phd(r)
        p2_map[k] = (y593, y599)
    p2_rows = sorted(p2_map.keys())
    p2_ys = [[p2_map[k][0] for k in p2_rows], [p2_map[k][1] for k in p2_rows]]
    print(f"\n=== 2. PhD_pair2 [11566..11620) (M={len(p2_rows)}, curr=3 CCX -> K=2) ===", flush=True)
    st = run_fn(solve_unconstrained, ("PhD_pair2", p2_rows, p2_ys, ["u","v","q7","q11","q26","q34"], 2), 45)
    if st == "SAT":
        run_fn(solve_2anc_gl2, ("PhD_pair2_2anc", p2_rows, p2_ys, ["u","v","q7","q11","q26","q34"], 2, False), 60)

    # 3. PhD_first3 (L11502, L11535, L11541) (curr=4 CCX -> K=3!)
    f3_map = {}
    for r in phd_rows_all:
        k = r[:6]
        y502, y535, y541, _, _ = eval_phd(r)
        f3_map[k] = (y502, y535, y541)
    f3_rows = sorted(f3_map.keys())
    f3_ys = [[f3_map[k][j] for k in f3_rows] for j in range(3)]
    print(f"\n=== 3. PhD_first3 [11487..11562) (M={len(f3_rows)}, curr=4 CCX -> K=3) ===", flush=True)
    st = run_fn(solve_unconstrained, ("PhD_first3", f3_rows, f3_ys, ["u","v","q31","q3","q7","q11"], 3), 60)
    if st == "SAT":
        st2 = run_fn(solve_2anc_gl2, ("PhD_first3_2anc_m0", f3_rows, f3_ys, ["u","v","q31","q3","q7","q11"], 3, False), 90)
        if st2 != "SAT":
            run_fn(solve_2anc_gl2, ("PhD_first3_2anc_m1", f3_rows, f3_ys, ["u","v","q31","q3","q7","q11"], 3, True), 90)

    # 4. PhC_pair2 [10963..11011) (M=109/128, curr=4 CCX -> K=3!)
    phc_idx = unpack_bits(PHC_P2_HEX, 128)
    phc_rows = [tuple((i >> k) & 1 for k in range(7)) for i in phc_idx]
    # (u, v, q2, q6, q10, q14, q35)
    # L10986 & L10992 exact ANFs:
    # From L10963..10995:
    #   10964: q19 = v & (q2^q35)
    #   10969: q18 = u & (q19 ^ q10 ^ q35)
    #   10975: q19 ^= (u^v) & (q14 ^ q6)
    #   10981: q19 ^= v & (q18 ^ q19 ^ q2 ^ q14)
    #   L10986: 1 ^ q19 ^ q14
    #   L10992: 1 ^ q18 ^ q19 ^ q35
    phc_y0, phc_y1 = [], []
    for u, v, q2, q6, q10, q14, q35 in phc_rows:
        q19 = v & (q2 ^ q35)
        q18 = u & (q19 ^ q10 ^ q35)
        q19 ^= (u ^ v) & (q14 ^ q6)
        q19 ^= v & (q18 ^ q19 ^ q2 ^ q14)
        phc_y0.append(1 ^ q19 ^ q14)
        phc_y1.append(1 ^ q18 ^ q19 ^ q35)
    print(f"\n=== 4. PhC_pair2 [10963..11011) (M={len(phc_rows)}, curr=4 CCX -> K=3) ===", flush=True)
    st = run_fn(solve_unconstrained, ("PhC_pair2", phc_rows, [phc_y0, phc_y1], ["u","v","q2","q6","q10","q14","q35"], 3), 90)
    if st == "SAT":
        run_fn(solve_2anc_gl2, ("PhC_pair2_2anc", phc_rows, [phc_y0, phc_y1], ["u","v","q2","q6","q10","q14","q35"], 3, True), 90)

    # 5. PhD_last4 (L11535, L11541, L11593, L11599) (curr=6 CCX -> K=4, 5!)
    l4_ys = [[eval_phd(r)[j] for r in phd_rows_all] for j in (1, 2, 3, 4)]
    print(f"\n=== 5. PhD_last4 [11508..11620) (M={len(phd_rows_all)}, curr=6 CCX -> K=4, 5) ===", flush=True)
    run_fn(solve_unconstrained, ("PhD_last4", phd_rows_all, l4_ys, ["u","v","q31","q3","q7","q11","q26","q34"], 4), 90)
    st = run_fn(solve_unconstrained, ("PhD_last4", phd_rows_all, l4_ys, ["u","v","q31","q3","q7","q11","q26","q34"], 5), 120)
    if st == "SAT":
        run_fn(solve_2anc_gl2, ("PhD_last4_2anc", phd_rows_all, l4_ys, ["u","v","q31","q3","q7","q11","q26","q34"], 5, True), 120)


if __name__ == "__main__":
    main()

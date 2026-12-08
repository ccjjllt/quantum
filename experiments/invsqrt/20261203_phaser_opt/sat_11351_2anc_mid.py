#!/usr/bin/env python3
"""
EXACT 2-ANCILLA GL(2,F_2) + MID-HMR SAT COMPILER FOR:
  1) 11351..11473 (curr=6.25 TE) using EXACT 80-state C2_HEX care table + MID-CIRCUIT HMR!
     Tests K=3 (4.25/4.75 TE) and K=4 (5.25/5.75 TE -> -0.50..-1.00 TE = -18..-36 cost!!).
  2) P3a_full [10617..10648) (curr=5 CCX -> K=4, -1.00 TE = -36.00 cost!) using 2-ancilla GL2!
"""
import multiprocessing as mp
import subprocess, sys, time
try:
    from pysat.solvers import Solver
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=True)
    from pysat.solvers import Solver

C2_HEX = "77667766776e5766776e57665766776e"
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


def build_c2_rows():
    # Bits in C2_HEX: (q20=u, q28=v, q32=w32, q33=s, q21, q26=a, q34=b)
    idxs = unpack_bits(C2_HEX, 128)
    rows = []
    seen = set()
    for m in idxs:
        u, v, w32, s, q21, a, b = [(m >> k) & 1 for k in range(7)]
        E4 = w32 & (1 ^ s) & (1 ^ q21)
        k = (u, v, a, b, s, E4)
        if k not in seen:
            seen.add(k)
            rows.append(k)
    return rows


def worker_11351_mid(label, K, allow_e4_ccz, allow_uv_debt, q_out):
    t0 = time.time()
    ROWS = build_c2_rows()
    M = len(ROWS)
    IN_NAMES = ["u", "v", "a", "b", "s"]
    RO = [(u, v, a, b, s) for (u, v, a, b, s, E4) in ROWS]
    E_COL = [E4 for (u, v, a, b, s, E4) in ROWS]
    D1 = [u & v & b for (u, v, a, b, s, E4) in ROWS]
    D2 = [u & v & (a ^ b ^ s) for (u, v, a, b, s, E4) in ROWS]
    Y_TAR = [
        [(u ^ v) ^ (u & a) ^ (v & b) ^ ((1 ^ u ^ v) & E4) for (u, v, a, b, s, E4) in ROWS],
        [1 ^ v ^ s ^ (u & (b ^ s)) ^ (v & E4) ^ (u & v & (a ^ b ^ s)) for (u, v, a, b, s, E4) in ROWS],
        [1 ^ u ^ (u & (s ^ E4)) ^ (u & v & b) for (u, v, a, b, s, E4) in ROWS],
    ]
    Q_RO_NAMES = ["1"] + IN_NAMES + [f"{IN_NAMES[i]}*{IN_NAMES[j]}" for i in range(5) for j in range(i + 1, 5)]
    Q_RO = [[1] + list(ro) + [ro[i] & ro[j] for i in range(5) for j in range(i + 1, 5)] for ro in RO]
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
    for k in (1, 4, 5): clauses.append([-gl_pre[0][k]])
    gl_end = add_gl2()
    ac = [nv() for _ in range(K)]; bc = [nv() for _ in range(K)]
    ax = [[nv() for _ in range(5)] for _ in range(K)]
    bx = [[nv() for _ in range(5)] for _ in range(K)]
    ao = [nv() for _ in range(K)]; bo = [nv() for _ in range(K)]

    # Flexible mid-HMR after each step t=0..K-2
    hmr_m = [[nv() for _ in range(4)] for _ in range(K - 1)]
    for t in range(K - 1): add_onehot(hmr_m[t])
    mid_q = [[nv() for _ in range(NQ)] for _ in range(K - 1)]
    mid_rc = [nv() for _ in range(K - 1)]
    mid_rx = [[nv() for _ in range(5)] for _ in range(K - 1)]
    mid_cE = [nv() if allow_e4_ccz else None for _ in range(K - 1)]
    mid_d1 = [nv() if allow_uv_debt else None for _ in range(K - 1)]
    mid_d2 = [nv() if allow_uv_debt else None for _ in range(K - 1)]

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

            if t < K - 1:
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
                ml = nv(); add_xor([mid_rc[t]] + [mid_rx[t][i] for i in range(5) if ro[i]] + [ml], 0)
                mw = nv(); add_and(W_keep, ml, mw)
                mt = [mid_q[t][j] for j in range(NQ) if Q_RO[r][j]] + [mw]
                if allow_e4_ccz and E_COL[r]: mt.append(mid_cE[t])
                if allow_uv_debt:
                    if D1[r]: mt.append(mid_d1[t])
                    if D2[r]: mt.append(mid_d2[t])
                md = nv(); add_xor(mt + [W_hmr, md], 0)
                clauses.append([hmr_m[t][0], -md])
                A_cur, B_cur = A_next, B_next
            else:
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
            if D1[r]: w2_t.append(c2_d1)
            if D2[r]: w2_t.append(c2_d2)
        add_xor(w2_t + [W2], 0)
        r1_lin = nv(); add_xor([r1_c] + [r1_x[i] for i in range(5) if ro[i]] + [r1_lin], 0)
        w1_cross = nv(); add_and(W2, r1_lin, w1_cross)
        w1_t = [q1[j] for j in range(NQ) if Q_RO[r][j]] + [w1_cross]
        if allow_e4_ccz and E_COL[r]: w1_t.append(c1_E)
        if allow_uv_debt:
            if D1[r]: w1_t.append(c1_d1)
            if D2[r]: w1_t.append(c1_d2)
        add_xor(w1_t + [W1], 0)

    s = Solver(name="cadical195", bootstrap_with=clauses)
    res = s.solve(); dt = time.time() - t0
    if res:
        mod = set(s.get_model())
        out = [f"[SAT!!] {label} K={K} (M={M}) SOLVED in {dt:.2f}s!!"]
        for t in range(K):
            gk = [k for k in range(6) if gl_pre[t][k] in mod][0]
            L = (["1"] if ac[t] in mod else []) + [IN_NAMES[i] for i in range(5) if ax[t][i] in mod] + (["B'"] if ao[t] in mod else [])
            R = (["1"] if bc[t] in mod else []) + [IN_NAMES[i] for i in range(5) if bx[t][i] in mod] + (["B'"] if bo[t] in mod else [])
            out.append(f"  Step #{t+1}: GL2={GL2[gk][4]} -> A' ^= ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
            if t < K - 1:
                mm = [k for k in range(4) if hmr_m[t][k] in mod][0]
                if mm > 0:
                    mn = ["none", "HMR B", "HMR A", "HMR A^B"][mm]
                    mq = [Q_RO_NAMES[j] for j in range(NQ) if mid_q[t][j] in mod]
                    mr = (["1"] if mid_rc[t] in mod else []) + [IN_NAMES[i] for i in range(5) if mid_rx[t][i] in mod]
                    ex = (["E4"] if allow_e4_ccz and mid_cE[t] in mod else [])
                    if allow_uv_debt:
                        if mid_d1[t] in mod: ex.append("uvb")
                        if mid_d2[t] in mod: ex.append("uv(a^b^s)")
                    out.append(f"    -> MID-{mn}: ({' ^ '.join(mq) or '0'}) ^ W_keep*({' ^ '.join(mr) or '0'}) ^ ({' ^ '.join(ex) or '0'})")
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
        s.delete(); q_out.put(("UNSAT", f"[UNSAT] {label} K={K} (M={M}) impossible in {dt:.2f}s"))


def run_t(label, K, e4, debt, timeout_s=120):
    q = mp.Queue()
    p = mp.Process(target=worker_11351_mid, args=(label, K, e4, debt, q))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT ] {label} K={K} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st


if __name__ == "__main__":
    print(f"=== 11351..11473 2-ANC GL2 + MID-HMR (M={len(build_c2_rows())}, curr=6.25 TE) ===", flush=True)
    run_t("MID_K3_E4_uvDebt_4.75TE", 3, True, True, 90)
    st = run_t("MID_K4_noE4_noDebt_5.25TE", 4, False, False, 120)
    if st != "SAT":
        st = run_t("MID_K4_noE4_uvDebt_5.25TE", 4, False, True, 120)
    if st != "SAT":
        st = run_t("MID_K4_E4_noDebt_5.75TE", 4, True, False, 120)
    if st != "SAT":
        run_t("MID_K4_E4_uvDebt_5.75TE", 4, True, True, 150)

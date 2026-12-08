#!/usr/bin/env python3
"""Pack and push private 4-core Kaggle CPU kernel:
   ccjjllt/qcc-inv-wave12-cpu-20261203

Runs 4 high-leverage CPU campaigns cleanly in parallel (1 worker per core):
  - Worker 0: run_prec_upgrade_v2 (patched stk[16], /tmp/ scratch bins -> tests Div2 k=6 exact carry + R5_1122 + 32-rot p=28 drop)
  - Worker 1: solve_p4_exact (exact bilinear rank k=7,8,9 + 2-ancilla GL2 schedule on physical P4 7-rot Copy1/Copy2 y0..y6, curr=10)
  - Worker 2: sat_11351_2anc + sat_11351_2anc_mid (exact 2-ancilla GL2 & mid-HMR on [11351..11473), curr=6.25 -> K=3,4)
  - Worker 3: sat_phaser_d_c_exact + sat_phaserc_205 (with live 1.2s PhC_ALL8_HEX extractor from m8015625.kmx, curr=7->5,6 & 8->7)
"""
import base64
import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
ARTS = ROOT / "artifacts"
EXPS = ROOT / "experiments/invsqrt"
KDIR = ARTS / "20261203_wave12_cpu/kaggle_wave12_cpu"
ODIR = ARTS / "20261203_wave12_cpu/kaggle_wave12_cpu_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

KMX_PATH = ARTS / "20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
kmx_lines = KMX_PATH.read_text().splitlines()
# Prefix up to PC 10910 (enough to extract exact PhC care table at PC=10907)
phc_prefix_b64 = base64.b64encode(gzip.compress(("\n".join(kmx_lines[:10910]) + "\n").encode("utf-8"), 9)).decode("ascii")

SOLVE_P4_EXACT_SRC = r'''#!/usr/bin/env python3
"""Exact bilinear + 2-ancilla GL2 SAT solver for physical P4 Copy 1 & Copy 2 (7 rots y0..y6, curr=10 CCX)."""
import multiprocessing as mp
import subprocess, sys, time
try:
    from pysat.solvers import Solver
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=True)
    from pysat.solvers import Solver

# Exact physical P4 Copy 1 [10543..10648] y0..y6 in terms of (u, v) and D = [a0, d0, d1, d2, d3, d4, E1]:
#   y0 (L10548): v*(a0 ^ d0)
#   y1 (L10578): u*(a0 ^ d1) ^ v*(d0 ^ d1)
#   y2 (L10565): u*(d0 ^ d2) ^ v*(d1 ^ d2)
#   y3 (L10610): u*(d1 ^ d3) ^ v*(d2 ^ d3)
#   y4 (L10597): u*(d2 ^ d4) ^ v*(d3 ^ d4)
#   y5 (L10639): u*(d3 ^ E1) ^ v*(d4 ^ E1)
#   y6 (L10630): u*(d4)      ^ v*(E1)       (note u&v == 0 identically across all 3.13M inputs!)
# Variables D: 0:a0, 1:d0, 2:d1, 3:d2, 4:d3, 5:d4, 6:E1
D_NAMES = ["a0", "d0", "d1", "d2", "d3", "d4", "E1"]
MATS_A7 = [
    [0, 0, 0, 0, 0, 0, 0],  # y0
    [1, 0, 1, 0, 0, 0, 0],  # y1
    [0, 1, 0, 1, 0, 0, 0],  # y2
    [0, 0, 1, 0, 1, 0, 0],  # y3
    [0, 0, 0, 1, 0, 1, 0],  # y4
    [0, 0, 0, 0, 1, 0, 1],  # y5
    [0, 0, 0, 0, 0, 1, 0],  # y6
]
MATS_B7 = [
    [1, 1, 0, 0, 0, 0, 0],  # y0
    [0, 1, 1, 0, 0, 0, 0],  # y1
    [0, 0, 1, 1, 0, 0, 0],  # y2
    [0, 0, 0, 1, 1, 0, 0],  # y3
    [0, 0, 0, 0, 1, 1, 0],  # y4
    [0, 0, 0, 0, 0, 1, 1],  # y5
    [0, 0, 0, 0, 0, 0, 1],  # y6
]

GL2 = [
    (1, 0, 0, 1, "I"),
    (1, 1, 0, 1, "CX_B2A"),
    (1, 0, 1, 1, "CX_A2B"),
    (0, 1, 1, 0, "SWAP"),
    (0, 1, 1, 1, "SWAP+CX_A2B"),
    (1, 1, 1, 0, "SWAP+CX_B2A"),
]


def _bilin_worker(name, mats_A, mats_B, k, q_out):
    t0 = time.time()
    nt, nd = len(mats_A), len(mats_A[0])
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
        clauses.append([su[t], sv[t]])
    uw = [[nv() for _ in range(nd)] for _ in range(k)]
    vw = [[nv() for _ in range(nd)] for _ in range(k)]
    for t in range(k):
        for j in range(nd):
            add_and(su[t], w[t][j], uw[t][j])
            add_and(sv[t], w[t][j], vw[t][j])
    for m in range(nt):
        for j in range(nd):
            ta, tb = [], []
            for t in range(k):
                pa = nv(); add_and(c[m][t], uw[t][j], pa); ta.append(pa)
                pb = nv(); add_and(c[m][t], vw[t][j], pb); tb.append(pb)
            add_xor(ta, mats_A[m][j])
            add_xor(tb, mats_B[m][j])
    s = Solver(name="cadical195", bootstrap_with=clauses)
    res = s.solve(); dt = time.time() - t0
    if res:
        mod = set(s.get_model())
        lines = [f"[BILIN SAT!!] {name} k={k} SOLVED in {dt:.2f}s!!"]
        for t in range(k):
            sel = "u^v" if (su[t] in mod and sv[t] in mod) else ("u" if su[t] in mod else "v")
            wv = [D_NAMES[j] for j in range(nd) if w[t][j] in mod]
            lines.append(f"  p{t} = ({sel}) & ({' ^ '.join(wv) or '0'})")
        for m in range(nt):
            cm = [f"p{t}" for t in range(k) if c[m][t] in mod]
            lines.append(f"  y{m} = {' ^ '.join(cm) or '0'}")
        s.delete(); q_out.put(("SAT", "\n".join(lines)))
    else:
        s.delete(); q_out.put(("UNSAT", f"[BILIN UNSAT] {name} k={k} impossible in {dt:.2f}s"))


def _2anc_p4_worker(name, mats_A, mats_B, k, start_with_E1, allow_mid_hmr, q_out):
    """Exact 2-ancilla (A=q18, B=q19) GL2 schedule on symbolic care rows (u, v in {00,10,01}) x D_basis (7 unit vectors + 0)."""
    t0 = time.time()
    nt, nd = len(mats_A), len(mats_A[0])  # nd=7: a0,d0,d1,d2,d3,d4,E1
    # Evaluate over symbolic basis rows: (u, v) in {(0,0),(1,0),(0,1)} x e_j (j=0..6) plus (0,0,0) -> sufficient for degree<=1 in D!
    # Wait: if A or B can multiply two D wires or E1^2, restrict step operands to linear combinations of (u, v, a0, d0, d1, d2, d3, d4, E1, B')?
    # Note quadratic in D requires care rows over all D if nonlinear in D, OR forbid D_i*D_j by restricting Left to (u,v,B') and Right to (1, a0..E1, B')!
    # Check FULL bilinear + A/B schedule over 2^9? Even faster: 3 * 128 = 384 rows -> ~1s!
    rows = []
    for u, v in [(0, 0), (1, 0), (0, 1)]:
        for m in range(1 << nd):
            d = [(m >> j) & 1 for j in range(nd)]
            rows.append((u, v, d))
    M = len(rows)
    # Note in D, E1 is degree-3 in (q32,q33,q21) so NO CZ can use D_i*E1; however quadratic in (u,v,a0,d0..d4) IS legal 0-TE Clifford CZ!
    # Here check pure linear-D bilinear steps first (Left in {0,u,v,u^v,B'}, Right in {0..1,D,B'}) OR full all-9-input rows!
    y_tar = []
    for m in range(nt):
        col = []
        for (u, v, d) in rows:
            va = sum(mats_A[m][j] & d[j] for j in range(nd)) & 1
            vb = sum(mats_B[m][j] & d[j] for j in range(nd)) & 1
            col.append((u & va) ^ (v & vb))
        y_tar.append(col)

    in_names = ["u", "v"] + D_NAMES  # 9 inputs; 0..5=u,v,a0,d0..d3, 7=d4, 8=E1
    N_IN = 2 + nd
    # Legal Clifford CZ quadratic pairs at exit/mid HMR: anything in [u, v, a0, d0, d1, d2, d3, d4] (indices 0..7, NOT E1=8!)
    QUAD_PAIRS = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    Q_LEN = 1 + N_IN + len(QUAD_PAIRS)

    vid = [0]
    def nv(): vid[0] += 1; return vid[0]
    s = Solver(name="cadical195")
    def add_and(a, b, o):
        s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([-a, -b, o])
    def add_xor(lits, rhs=0):
        if not lits:
            if rhs: s.add_clause([])
            return
        if len(lits) == 1:
            s.add_clause([lits[0] if rhs else -lits[0]]); return
        cur = lits[0]
        for nxt in lits[1:-1]:
            aux = nv()
            s.add_clause([-cur,-nxt,-aux]); s.add_clause([-cur,nxt,aux])
            s.add_clause([cur,-nxt,aux]); s.add_clause([cur,nxt,-aux])
            cur = aux
        last = lits[-1]
        if rhs == 0: s.add_clause([-cur, last]); s.add_clause([cur, -last])
        else: s.add_clause([cur, last]); s.add_clause([-cur, -last])
    def add_onehot(vs):
        s.add_clause(vs[:])
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                s.add_clause([-vs[i], -vs[j]])
    def add_gl2():
        vs = [nv() for _ in range(6)]; add_onehot(vs); return vs
    def apply_gl2(vs, A_v, B_v):
        AB = nv(); add_xor([A_v, B_v, AB], 0)
        vals = {(1,0): A_v, (0,1): B_v, (1,1): AB}
        at, bt = [], []
        for gi, (aA, aB, bA, bB, _) in enumerate(GL2):
            pa = nv(); add_and(vs[gi], vals[(aA, aB)], pa); at.append(pa)
            pb = nv(); add_and(vs[gi], vals[(bA, bB)], pb); bt.append(pb)
        Ap, Bp = nv(), nv()
        add_xor(at + [Ap], 0); add_xor(bt + [Bp], 0)
        return Ap, Bp

    gl_pre = [add_gl2() for _ in range(k)]
    for gi in (1, 4, 5): s.add_clause([-gl_pre[0][gi]])
    gl_end = add_gl2()

    ac = [nv() for _ in range(k)]; bc = [nv() for _ in range(k)]
    ax = [[nv() for _ in range(N_IN)] for _ in range(k)]
    bx = [[nv() for _ in range(N_IN)] for _ in range(k)]
    ao = [nv() for _ in range(k)]; bo = [nv() for _ in range(k)]

    st_sel = [[nv() for _ in range(k)] for _ in range(nt)]
    for m in range(nt): add_onehot(st_sel[m])
    # Zero linear output terms on y_m (bilinear outputs y_m only depend on ancilla A_post/B_post + linear u,v? No, y_m is pure sum of CCXs!)
    oa = [nv() for _ in range(nt)]; ob = [nv() for _ in range(nt)]

    hmr_m = [[nv() for _ in range(4)] for _ in range(k - 1)]
    if not allow_mid_hmr:
        for t in range(k - 1): s.add_clause([hmr_m[t][0]])
    else:
        for t in range(k - 1): add_onehot(hmr_m[t])
    mid_q = [[nv() for _ in range(Q_LEN)] for _ in range(k - 1)]
    mid_rc = [nv() for _ in range(k - 1)]
    mid_rx = [[nv() for _ in range(8)] for _ in range(k - 1)]

    q2 = [nv() for _ in range(Q_LEN)]
    q1 = [nv() for _ in range(Q_LEN)]
    r1_c = nv(); r1_x = [nv() for _ in range(8)]

    added = set()
    def enc_row(r):
        if r in added: return
        added.add(r)
        u, v, d = rows[r]
        ro = [u, v] + d
        qvec = [1] + ro + [ro[i] & ro[j] for (i, j) in QUAD_PAIRS]
        A_cur, B_cur = nv(), nv()
        s.add_clause([A_cur if (start_with_E1 and d[6]) else -A_cur])
        s.add_clause([-B_cur])
        Ap_l, Bp_l = [], []
        for t in range(k):
            Ap, Bp = apply_gl2(gl_pre[t], A_cur, B_cur)
            Lv, Rv, prod = nv(), nv(), nv()
            pao = nv(); add_and(ao[t], Bp, pao)
            pbo = nv(); add_and(bo[t], Bp, pbo)
            add_xor([ac[t]] + [ax[t][i] for i in range(N_IN) if ro[i]] + [pao, Lv], 0)
            add_xor([bc[t]] + [bx[t][i] for i in range(N_IN) if ro[i]] + [pbo, Rv], 0)
            add_and(Lv, Rv, prod)
            A_post = nv(); add_xor([Ap, prod, A_post], 0)
            Ap_l.append(A_post); Bp_l.append(Bp)
            if allow_mid_hmr and t < k - 1:
                AB_p = nv(); add_xor([A_post, Bp, AB_p], 0)
                An, Bn = nv(), nv()
                add_and(A_post, -hmr_m[t][2], An)
                ba = nv(); add_and(-hmr_m[t][1], -hmr_m[t][3], ba); add_and(Bp, ba, Bn)
                wh1 = nv(); add_and(hmr_m[t][1], Bp, wh1)
                wh2 = nv(); add_and(hmr_m[t][2], A_post, wh2)
                wh3 = nv(); add_and(hmr_m[t][3], AB_p, wh3)
                Wh = nv(); add_xor([wh1, wh2, wh3, Wh], 0)
                wka = nv(); add_and(-hmr_m[t][0], -hmr_m[t][2], wka)
                wkav = nv(); add_and(wka, A_post, wkav)
                wkbv = nv(); add_and(hmr_m[t][2], Bp, wkbv)
                Wk = nv(); add_xor([wkav, wkbv, Wk], 0)
                ml = nv(); add_xor([mid_rc[t]] + [mid_rx[t][i] for i in range(8) if ro[i]] + [ml], 0)
                mw = nv(); add_and(Wk, ml, mw)
                mt = [mid_q[t][j] for j in range(Q_LEN) if qvec[j]] + [mw, Wh]
                md = nv(); add_xor(mt + [md], 0)
                s.add_clause([hmr_m[t][0], -md])
                A_cur, B_cur = An, Bn
            else:
                A_cur, B_cur = A_post, Bp
        for m in range(nt):
            at, bt = [], []
            for t in range(k):
                pa = nv(); add_and(st_sel[m][t], Ap_l[t], pa); at.append(pa)
                pb = nv(); add_and(st_sel[m][t], Bp_l[t], pb); bt.append(pb)
            As, Bs = nv(), nv()
            add_xor(at + [As], 0); add_xor(bt + [Bs], 0)
            poa = nv(); add_and(oa[m], As, poa)
            pob = nv(); add_and(ob[m], Bs, pob)
            add_xor([poa, pob], y_tar[m][r])
        W1, W2 = apply_gl2(gl_end, A_cur, B_cur)
        add_xor([q2[j] for j in range(Q_LEN) if qvec[j]] + [W2], 0)
        r1l = nv(); add_xor([r1_c] + [r1_x[i] for i in range(8) if ro[i]] + [r1l], 0)
        w1c = nv(); add_and(W2, r1l, w1c)
        add_xor([q1[j] for j in range(Q_LEN) if qvec[j]] + [w1c, W1], 0)

    # Seed 64 rows across u,v = 00,10,01
    for idx in range(0, M, 6):
        enc_row(idx)
    rnd = 0
    while True:
        rnd += 1
        if not s.solve():
            dt = time.time() - t0; s.delete()
            q_out.put(("UNSAT", f"[2ANC UNSAT] {name} k={k} impossible (rnd={rnd}, enc={len(added)}/{M}) in {dt:.2f}s"))
            return
        mod = set(s.get_model())
        bad = []
        # Fast verify all M rows
        g_pre = [[gi for gi in range(6) if gl_pre[t][gi] in mod][0] for t in range(k)]
        g_end = [gi for gi in range(6) if gl_end[gi] in mod][0]
        def step_gl(gi, a, b):
            aA, aB, bA, bB, _ = GL2[gi]
            return ((aA & a) ^ (aB & b)), ((bA & a) ^ (bB & b))
        for r in range(M):
            u, v, d = rows[r]; ro = [u, v] + d
            qvec = [1] + ro + [ro[i] & ro[j] for (i, j) in QUAD_PAIRS]
            A = 1 if (start_with_E1 and d[6]) else 0
            B = 0
            Aps, Bps = [], []
            ok = True
            for t in range(k):
                Ap, Bp = step_gl(g_pre[t], A, B)
                Lv = (1 if ac[t] in mod else 0) ^ (Bp if ao[t] in mod else 0)
                Rv = (1 if bc[t] in mod else 0) ^ (Bp if bo[t] in mod else 0)
                for i in range(N_IN):
                    if ro[i]:
                        if ax[t][i] in mod: Lv ^= 1
                        if bx[t][i] in mod: Rv ^= 1
                Ap_post = Ap ^ (Lv & Rv)
                Aps.append(Ap_post); Bps.append(Bp)
                if allow_mid_hmr and t < k - 1:
                    mm = [mi for mi in range(4) if hmr_m[t][mi] in mod][0]
                    if mm == 0:
                        A, B = Ap_post, Bp
                    else:
                        Wh = Bp if mm == 1 else (Ap_post if mm == 2 else (Ap_post ^ Bp))
                        Wk = Ap_post if mm != 2 else Bp
                        ml = (1 if mid_rc[t] in mod else 0) ^ sum(1 for i in range(8) if ro[i] and mid_rx[t][i] in mod)
                        mt = sum(1 for j in range(Q_LEN) if qvec[j] and mid_q[t][j] in mod) ^ (Wk & (ml & 1))
                        if (Wh ^ mt) & 1:
                            ok = False; break
                        A = 0 if mm == 2 else Ap_post
                        B = 0 if mm in (1, 3) else Bp
                else:
                    A, B = Ap_post, Bp
            if ok:
                for m in range(nt):
                    st = [t for t in range(k) if st_sel[m][t] in mod][0]
                    val = ((Aps[st] if oa[m] in mod else 0) ^ (Bps[st] if ob[m] in mod else 0))
                    if val != y_tar[m][r]: ok = False; break
            if ok:
                W1, W2 = step_gl(g_end, A, B)
                if W2 != (sum(1 for j in range(Q_LEN) if qvec[j] and q2[j] in mod) & 1): ok = False
                r1l = (1 if r1_c in mod else 0) ^ sum(1 for i in range(8) if ro[i] and r1_x[i] in mod)
                if ok and W1 != ((sum(1 for j in range(Q_LEN) if qvec[j] and q1[j] in mod) ^ (W2 & r1l)) & 1): ok = False
            if not ok:
                bad.append(r)
        if not bad:
            dt = time.time() - t0
            out = [f"[2ANC SAT!!] {name} k={k} 100% VERIFIED ON ALL {M} ROWS (rnd={rnd}) in {dt:.2f}s!!"]
            for t in range(k):
                L = (["1"] if ac[t] in mod else []) + [in_names[i] for i in range(N_IN) if ax[t][i] in mod] + (["B'"] if ao[t] in mod else [])
                R = (["1"] if bc[t] in mod else []) + [in_names[i] for i in range(N_IN) if bx[t][i] in mod] + (["B'"] if bo[t] in mod else [])
                out.append(f"  Step #{t+1}: GL2={GL2[g_pre[t]][4]} -> A' ^= ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
            for m in range(nt):
                st = [t + 1 for t in range(k) if st_sel[m][t] in mod][0]
                O = (["A_post"] if oa[m] in mod else []) + (["B_post"] if ob[m] in mod else [])
                out.append(f"  y{m} after #{st}: {' ^ '.join(O) or '0'}")
            out.append(f"  Exit GL2={GL2[g_end][4]}")
            s.delete(); q_out.put(("SAT", "\n".join(out)))
            return
        for r in bad[:8]:
            enc_row(r)


def run_job(fn, args, timeout_s):
    q = mp.Queue()
    p = mp.Process(target=fn, args=args + (q,))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT] {args[0]} k={args[3]} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st


if __name__ == "__main__":
    print("=== P4 EXACT 7-ROT (y0..y6, curr=10 CCX) BILINEAR & 2-ANCILLA SOLVER ===", flush=True)
    for k in (7, 8, 9):
        st = run_job(_bilin_worker, ("P4_7rot", MATS_A7, MATS_B7, k), 120)
        if st == "SAT":
            break
    print("\n=== P4 6-ROT (y0..y5, curr=8 CCX) BILINEAR ===", flush=True)
    run_job(_bilin_worker, ("P4_6rot_exact", MATS_A7[:6], MATS_B7[:6], 7), 120)
    print("\n=== P4 7-ROT 2-ANCILLA GL2 SCHEDULE (from A=E1, B=0) ===", flush=True)
    for k in (8, 9):
        st = run_job(_2anc_p4_worker, ("P4_7rot_2anc_noMid", MATS_A7, MATS_B7, k, True, False), 180)
        if st == "SAT":
            break
    for k in (8, 9):
        st = run_job(_2anc_p4_worker, ("P4_7rot_2anc_midHMR", MATS_A7, MATS_B7, k, True, True), 240)
        if st == "SAT":
            break
'''

PHC_EXTRACT_AND_RUN_SRC = r'''#!/usr/bin/env python3
"""Run sat_phaser_d_c_exact AND sat_phaserc_205 with live 1.2s PhC care-table extraction."""
import base64, gzip, multiprocessing as mp, struct, subprocess, sys, time
from pathlib import Path

PREFIX_B64 = "__PHC_PREFIX_B64__"
TMP = Path("/tmp/w3_phc")
TMP.mkdir(parents=True, exist_ok=True)

C_EXTRACTOR = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef struct { int32_t op, a0, a1, a2, g, pad; uint64_t val; } Op;
#define NW 1024
#define CHUNK (NW * 64)
static const int W8[8] = {20, 28, 25, 2, 6, 10, 14, 35};
int main(int argc, char **argv) {
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0; fread(&nops, 4, 1, fi);
    Op *ops = malloc((size_t)nops * sizeof(Op));
    fread(ops, sizeof(Op), (size_t)nops, fi); fclose(fi);
    uint8_t seen[256] = {0};
    for (uint32_t start = 1; start <= 3133452U; start += CHUNK) {
        int n = (int)(3133452U - start + 1U); if (n > CHUNK) n = CHUNK;
        static uint64_t q[36][NW], bits[4096][NW], stk[16][NW], mask[NW];
        int nw = (n + 63) >> 6;
        memset(q, 0, sizeof(q)); memset(bits, 0, sizeof(bits));
        for (int i = 0; i < n; i++) {
            uint32_t x = start + (uint32_t)i; int w = i >> 6, b = i & 63; uint64_t bit = 1ULL << b;
            for (int k = 0; k < 22; k++) if ((x >> k) & 1U) q[k][w] |= bit;
        }
        int sp = 0;
        for (int w = 0; w < nw; w++) stk[0][w] = ~0ULL;
        if (n & 63) stk[0][nw - 1] = (1ULL << (n & 63)) - 1ULL;
        for (int pc = 0; pc < nops; pc++) {
            const Op *o = &ops[pc];
            if (o->g >= 0) { for (int w=0;w<nw;w++) mask[w]=stk[sp][w]&bits[o->g][w]; }
            else memcpy(mask, stk[sp], (size_t)nw*8);
            switch (o->op) {
                case 9: sp++; memcpy(stk[sp], mask, (size_t)nw*8); break;
                case 10: sp--; break;
                case 7: for(int w=0;w<nw;w++) bits[o->a0][w]^=mask[w]; break;
                case 8: for(int w=0;w<nw;w++) bits[o->a0][w]&=~mask[w]; break;
                case 6: for(int w=0;w<nw;w++){uint64_t m=mask[w]; bits[o->a1][w]&=~m; q[o->a0][w]&=~m;} break;
                case 1: for(int w=0;w<nw;w++) q[o->a0][w]^=mask[w]; break;
                case 2: for(int w=0;w<nw;w++) q[o->a1][w]^=q[o->a0][w]&mask[w]; break;
                case 3: for(int w=0;w<nw;w++) q[o->a2][w]^=q[o->a0][w]&q[o->a1][w]&mask[w]; break;
                case 4: for(int w=0;w<nw;w++){uint64_t d=(q[o->a0][w]^q[o->a1][w])&mask[w]; q[o->a0][w]^=d; q[o->a1][w]^=d;} break;
                case 5: for(int w=0;w<nw;w++){uint64_t d=(q[o->a1][w]^q[o->a2][w])&q[o->a0][w]&mask[w]; q[o->a1][w]^=d; q[o->a2][w]^=d;} break;
                default: break;
            }
        }
        for (int i = 0; i < n; i++) {
            int w = i >> 6, b = i & 63, st = 0;
            for (int k = 0; k < 8; k++) if ((q[W8[k]][w] >> b) & 1ULL) st |= (1 << k);
            seen[st] = 1;
        }
    }
    printf("PHC_ALL8_HEX:");
    for (int i = 0; i < 256; i += 8) {
        int b = 0; for (int k = 0; k < 8; k++) if (seen[i+k]) b |= (1 << k);
        printf("%02x", b);
    }
    printf("\n");
    return 0;
}
"""

def extract_phc_hex():
    op_map = {"X":1,"CX":2,"CCX":3,"SWAP":4,"CSWAP":5,"HMR":6,"BIT_INVERT":7,"BIT_STORE0":8,"PUSH_CONDITION":9,"POP_CONDITION":10}
    lines = gzip.decompress(base64.b64decode(PREFIX_B64)).decode("utf-8").splitlines()
    ops = []
    for ln in lines[:10907]:
        tok = ln.split()
        if not tok or tok[0].startswith(("REGISTER","APPEND","#")): continue
        g = -1
        if len(tok) > 2 and tok[-2] == "if":
            g = int(tok[-1][1:]); tok = tok[:-2]
        op = tok[0]
        if op not in op_map: continue
        oc = op_map[op]; a0 = a1 = a2 = 0
        if op in ("X",): a0 = int(tok[1][1:])
        elif op in ("CX","SWAP"): a0, a1 = int(tok[1][1:]), int(tok[2][1:])
        elif op in ("CCX","CSWAP"): a0, a1, a2 = int(tok[1][1:]), int(tok[2][1:]), int(tok[3][1:])
        elif op == "HMR": a0, a1 = int(tok[1][1:]), int(tok[2][1:])
        elif op in ("BIT_INVERT","BIT_STORE0"): a0 = int(tok[1][1:])
        elif op == "PUSH_CONDITION": g = int(tok[1][1:])
        ops.append((oc, a0, a1, a2, g))
    ob = TMP / "phc_ops.bin"
    with open(ob, "wb") as f:
        f.write(struct.pack("<i", len(ops)))
        for o in ops:
            f.write(struct.pack("<6iQ", o[0], o[1], o[2], o[3], o[4], 0, 0))
    cf, bf = TMP / "ext.c", TMP / "ext"
    cf.write_text(C_EXTRACTOR)
    subprocess.run(["gcc", "-O3", "-march=native", str(cf), "-o", str(bf)], check=True)
    out = subprocess.check_output([str(bf), str(ob)], text=True)
    for ln in out.splitlines():
        if ln.startswith("PHC_ALL8_HEX:"):
            return ln.split(":")[1].strip()
    raise RuntimeError("Missing PHC_ALL8_HEX")
'''

def patch_prec_v2(text):
    text = text.replace("static uint64_t stk[8][NW]", "static uint64_t stk[16][NW]")
    text = text.replace('Path("/content/prec_upgrade_v2_out")', 'Path("/tmp/prec_upgrade_v2_out")')
    return text

prec_v2_src = patch_prec_v2((ARTS / "20261203_prec_upgrade/run_prec_upgrade_v2.py").read_text())
sat_11351_src = (EXPS / "20261203_phaser_opt/sat_11351_2anc.py").read_text()
sat_11351_mid_src = (EXPS / "20261203_phaser_opt/sat_11351_2anc_mid.py").read_text()
sat_dc_src = (EXPS / "20261203_phaser_opt/sat_phaser_d_c_exact.py").read_text()
sat_phc205_src = (EXPS / "20261203_phaser_opt/sat_phaserc_205.py").read_text()

# Replace get_phc_rows in sat_phaserc_205.py to use PHC_EXTRACT_AND_RUN_SRC's extract_phc_hex()
phc_helper = PHC_EXTRACT_AND_RUN_SRC.replace("__PHC_PREFIX_B64__", phc_prefix_b64)
sat_phc205_src = sat_phc205_src.replace(
    'OUT = Path("/content/ho1_cubic_out")',
    'from phc_ext import extract_phc_hex'
).replace(
    'def get_phc_rows():',
    'def get_phc_rows():\n    hex8 = extract_phc_hex()\n    bs = bytes.fromhex(hex8)\n    rows = [tuple((i >> k) & 1 for k in range(8)) for i in range(256) if (bs[i >> 3] >> (i & 7)) & 1]\n    print(f"Extracted EXACT Phaser C care table: {len(rows)} / 256 rows (uv=11: {sum(1 for r in rows if r[0]&r[1])})", flush=True)\n    return rows\n\ndef _unused_old():'
)

PAYLOAD = {
    "prec_upgrade_v2": prec_v2_src,
    "solve_p4_exact": SOLVE_P4_EXACT_SRC,
    "sat_11351_2anc": sat_11351_src,
    "sat_11351_2anc_mid": sat_11351_mid_src,
    "sat_phaser_d_c_exact": sat_dc_src,
    "phc_ext": phc_helper,
    "sat_phaserc_205": sat_phc205_src,
}
PAYLOAD_B64 = {k: base64.b64encode(gzip.compress(v.encode("utf-8"), 9)).decode("ascii") for k, v in PAYLOAD.items()}

KERNEL_SCRIPT = '''#!/usr/bin/env python3
"""Wave-12 4-core CPU bundle: prec_upgrade_v2, P4_exact, 11351_2anc+mid, PhD/PhC_exact205."""
import base64, gzip, json, multiprocessing as mp, shutil, subprocess, sys, time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=False)

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
TMP = Path("/tmp/wave12_scripts")
TMP.mkdir(parents=True, exist_ok=True)
PAYLOAD_B64 = __PAYLOAD_JSON__

for name, b64 in PAYLOAD_B64.items():
    p = TMP / f"{name}.py"
    p.write_bytes(gzip.decompress(base64.b64decode(b64)))


def run_seq(wid, label, cmds):
    t0 = time.time()
    log_p = OUT / f"w{wid}_{label}.log"
    print(f"[W{wid}] START {label}", flush=True)
    rcs = []
    with open(log_p, "w") as lf:
        for cmd in cmds:
            lf.write(f"=== CMD: {' '.join(cmd)} ===\\n"); lf.flush()
            env = dict(**__import__("os").environ)
            env["PYTHONPATH"] = str(TMP) + ":" + env.get("PYTHONPATH", "")
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
            rcs.append(proc.wait())
    # Copy prec_upgrade_v2 small json outputs if produced
    for jp in ["/tmp/prec_upgrade_v2_out/prec_upgrade_v2_results.json", "/tmp/prec_upgrade_v2_out/postphaser_spec.json"]:
        p = Path(jp)
        if p.exists():
            shutil.copy2(p, OUT / p.name)
    dt = time.time() - t0
    print(f"[W{wid}] DONE {label} rcs={rcs} wall={dt:.1f}s", flush=True)
    return {"worker": wid, "label": label, "rcs": rcs, "wall": round(dt, 2)}


def main():
    jobs = [
        (0, "prec_upgrade_v2", [[sys.executable, str(TMP / "prec_upgrade_v2.py")]]),
        (1, "solve_p4_exact", [[sys.executable, str(TMP / "solve_p4_exact.py")]]),
        (2, "sat_11351_both", [
            [sys.executable, str(TMP / "sat_11351_2anc.py")],
            [sys.executable, str(TMP / "sat_11351_2anc_mid.py")],
        ]),
        (3, "sat_phd_phc", [
            [sys.executable, str(TMP / "sat_phaser_d_c_exact.py")],
            [sys.executable, str(TMP / "sat_phaserc_205.py")],
        ]),
    ]
    procs = [mp.Process(target=run_seq, args=j) for j in jobs]
    for p in procs: p.start()
    for p in procs: p.join()
    print("[WAVE12] ALL 4 WORKERS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
'''.replace("__PAYLOAD_JSON__", json.dumps(PAYLOAD_B64))

(KDIR / "wave12_cpu.py").write_text(KERNEL_SCRIPT)
(KDIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ccjjllt/qcc-inv-wave12-cpu-20261203",
    "title": "qcc-inv-wave12-cpu-20261203",
    "code_file": "wave12_cpu.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
}, indent=2))
print(f"Packed {KDIR} cleanly ({len(KERNEL_SCRIPT)} bytes)")

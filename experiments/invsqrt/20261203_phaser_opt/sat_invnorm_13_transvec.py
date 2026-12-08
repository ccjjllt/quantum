#!/usr/bin/env python3
"""
EXACT CaDiCaL195 SAT SYNTHESIS OF 13-CCX 07b_InvNorm (14 -> 13 per lane x 2 lanes = -2.000 TE = -72.00 COST -> 59,798.71!!).

Exact mathematical specification verified directly against invsqrt_joint_m8015625.kmx L34021..L34586:
  - 10 data wires: [q0, q2, q4, q6, q8, q10, q12, q14, q16, q18] (identical for odd lane [q1..q19]!)
  - Wrap polynomial: p = 0x58d = t^10 + t^8 + t^7 + t^3 + t^2 + 1
  - For each shift e in 0..10 and each bit j in 0..min(9, 10-e):
      input  x_{e,j} = (t^{e+j}) mod 0x58d   (10-bit vector)
      output y_{e,j} = 1 << j                (10-bit vector)
    (Total 65 basis columns; at e=0, x_{0,j} = y_{0,j} = 1<<j -> M_0 = I_10!)
  - ALREADY-FREE 7D exponent mask span (0 extra CCX!) with mask[0] = 0:
      Basis over e=1..10 (10 bits, bit k = shift e=k+1):
        b0 = 1^q25 : 1111111111  (0x3ff)
        b1 = q26   : 1110000000  (e=8,9,10)
        b2 = q28   : 0001111000  (e=4,5,6,7)
        b3 = q29   : 0000110000  (e=4,5)
        b4 = q31   : 0001010000  (e=4,6)
        b5 = q32   : 0101010101  (e odd)
        b6 = q33   : 1001100110  (e%4 in {2,3})

Part 1: LNS around PARTIAL (63/65 columns in normalizers.py!) fixing the last 2 columns (e=4, j=2,4)
        in general bilinear mode (both arbitrary masks and 7D free masks) -> takes < 15s!
Part 2: Exact IN-PLACE ORTHOGONAL TRANSVECTION K=13 synthesis:
        T_t(e) = I_10 + mask_t(e) * u_t w_t^T  with w_t^T u_t == 0 (0 ancillas, 0 HMRs, 1.00 TE each!):
        - 2a: Full K=13 with 7D free masks (0 extra mask CCX -> -2.000 TE = -72.00 cost!)
        - 2b: Full K=13 with arbitrary masks (checks mathematical existence of 13-transvec!)
        - 2c: 11-wire (10 data + q35=0) K=13 with 7D free masks!
"""
import multiprocessing as mp
import subprocess, sys, time
try:
    from pysat.solvers import Solver
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=True)
    from pysat.solvers import Solver

POLY = 0x58D
# Exact 7 free exponent flag masks on e=0..10 (bit e is shift e):
# q25=1, q26=1792, q28=240, q29=48, q31=80, q32=682, q33=1228
FREE_BASIS_11 = [2047 ^ 1, 1792, 240, 48, 80, 682, 1228]  # all have bit 0 (e=0) == 0!
FREE_BASIS_FULL = [2047, 1, 1792, 240, 48, 80, 682, 1228]  # 8D full span on e=0..10


def rem_poly(v, p=POLY):
    while v.bit_length() >= p.bit_length():
        v ^= p << (v.bit_length() - p.bit_length())
    return v


# Build all 65 columns (e, j, x10, y10) and 55 non-zero-shift columns (e=1..10)
COLS_65 = []
for e in range(11):
    for j in range(min(10, 11 - e)):
        x10 = rem_poly(1 << (e + j))
        y10 = 1 << j
        COLS_65.append((e, j, x10, y10))
COLS_55 = [c for c in COLS_65 if c[0] >= 1]
assert len(COLS_65) == 65 and len(COLS_55) == 55

PARTIAL = [
    (292, 731), (1462, 1901), (1170, 2779), (682, 819), (682, 204),
    (1228, 24917), (1638, 25258), (924, 594), (346, 396), (198, 262441),
    (726, 655459), (396, 1835173), (330, 918296),
]


def worker_lns_partial(label, freeze_idx, free_masks_only, q_out):
    """
    Re-synthesize unfrozen gates of PARTIAL (K=13) + OUTPUT on all 65 columns!
    Model: g_t = mask_t[e] & (op_t^T [x_0..x_9, g_0..g_{t-1}]), y_i = out_i^T [x, g].
    """
    t0 = time.time()
    K = 13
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

    # Mask variables mask[t][e] for t=0..K-1, e=0..10
    mask = [[nv() for _ in range(11)] for _ in range(K)]
    if free_masks_only:
        mc = [[nv() for _ in range(8)] for _ in range(K)]
        for t in range(K):
            for e in range(11):
                ts = [mc[t][b] for b in range(8) if (FREE_BASIS_FULL[b] >> e) & 1]
                add_xor(ts + [mask[t][e]], 0)

    # Operand coefficients: op_x[t][0..9], op_g[t][0..t-1]
    op_x = [[nv() for _ in range(10)] for _ in range(K)]
    op_g = [[nv() for _ in range(t)] for t in range(K)]
    # Output coefficients: out_x[i][0..9], out_g[i][0..K-1]
    out_x = [[nv() for _ in range(10)] for _ in range(10)]
    out_g = [[nv() for _ in range(K)] for _ in range(10)]

    # Freeze specified gates from PARTIAL!
    for t in freeze_idx:
        pm, pop = PARTIAL[t]
        for e in range(11):
            clauses.append([mask[t][e] if ((pm >> e) & 1) else -mask[t][e]])
        for i in range(10):
            clauses.append([op_x[t][i] if ((pop >> i) & 1) else -op_x[t][i]])
        for j in range(t):
            clauses.append([op_g[t][j] if ((pop >> (10 + j)) & 1) else -op_g[t][j]])

    for e, j, x10, y10 in COLS_65:
        gv = []
        for t in range(K):
            lv, g = nv(), nv()
            lt = [op_x[t][i] for i in range(10) if (x10 >> i) & 1]
            for k in range(t):
                p = nv(); add_and(op_g[t][k], gv[k], p); lt.append(p)
            add_xor(lt + [lv], 0)
            add_and(mask[t][e], lv, g)
            gv.append(g)
        for i in range(10):
            yt = [out_x[i][k] for k in range(10) if (x10 >> k) & 1]
            for t in range(K):
                p = nv(); add_and(out_g[i][t], gv[t], p); yt.append(p)
            add_xor(yt, (y10 >> i) & 1)

    s = Solver(name="cadical195", bootstrap_with=clauses)
    res = s.solve(); dt = time.time() - t0
    if res:
        mod = set(s.get_model())
        gates = []
        for t in range(K):
            m = sum((1 << e) for e in range(11) if mask[t][e] in mod)
            op = sum((1 << i) for i in range(10) if op_x[t][i] in mod) | sum((1 << (10 + k)) for k in range(t) if op_g[t][k] in mod)
            gates.append((m, op))
        outs = [sum((1 << k) for k in range(10) if out_x[i][k] in mod) | sum((1 << (10 + t)) for t in range(K) if out_g[i][t] in mod) for i in range(10)]
        s.delete()
        q_out.put(("SAT", f"[LNS SAT!!] {label} 65/65 SOLVED in {dt:.2f}s!!\n  GATES={gates}\n  OUTS={outs}"))
    else:
        s.delete()
        q_out.put(("UNSAT", f"[LNS UNSAT] {label} impossible in {dt:.2f}s"))


def worker_transvec(label, K, n_wires, free_masks_only, q_out):
    """
    EXACT IN-PLACE ORTHOGONAL TRANSVECTION SYNTHESIS ON n_wires (10 or 11)!
      v^{(t+1)} = v^{(t)} ^ (mask_t[e] & (w_t^T v^{(t)})) * u_t,  with w_t^T u_t == 0!
      mask_t[0] == 0 (lossless by pushing T_t(0) to exit and conjugating!).
    Guarantees:
      - ZERO ancillas (or 1 clean ancilla q35 starting/ending at 0 if n_wires==11)
      - ZERO HMRs, ZERO phase debt, 100% 1.00 TE per gate!
    """
    t0 = time.time()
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

    # mask[t][e] for e=1..10 (index e-1 in 0..9)
    mask = [[nv() for _ in range(10)] for _ in range(K)]
    if free_masks_only:
        mc = [[nv() for _ in range(7)] for _ in range(K)]
        for t in range(K):
            for e in range(1, 11):
                ts = [mc[t][b] for b in range(7) if (FREE_BASIS_11[b] >> e) & 1]
                add_xor(ts + [mask[t][e - 1]], 0)

    u = [[nv() for _ in range(n_wires)] for _ in range(K)]
    w = [[nv() for _ in range(n_wires)] for _ in range(K)]
    # Orthogonality: sum_i (u[t][i] & w[t][i]) == 0 (mod 2)
    for t in range(K):
        prods = []
        for i in range(n_wires):
            p = nv(); add_and(u[t][i], w[t][i], p); prods.append(p)
        add_xor(prods, 0)

    # Unroll all 55 non-zero-shift columns (e=1..10)
    for e, j, x10, y10 in COLS_55:
        v = [nv() for _ in range(n_wires)]
        for i in range(n_wires):
            bit = ((x10 >> i) & 1) if i < 10 else 0
            clauses.append([v[i] if bit else -v[i]])
        for t in range(K):
            # dot = w_t^T v
            dots = []
            for i in range(n_wires):
                p = nv(); add_and(w[t][i], v[i], p); dots.append(p)
            dot = nv(); add_xor(dots + [dot], 0)
            fire = nv(); add_and(mask[t][e - 1], dot, fire)
            v_next = [nv() for _ in range(n_wires)]
            for i in range(n_wires):
                du = nv(); add_and(fire, u[t][i], du)
                add_xor([v[i], du, v_next[i]], 0)
            v = v_next
        for i in range(n_wires):
            tbit = ((y10 >> i) & 1) if i < 10 else 0
            clauses.append([v[i] if tbit else -v[i]])

    s = Solver(name="cadical195", bootstrap_with=clauses)
    res = s.solve(); dt = time.time() - t0
    if res:
        mod = set(s.get_model())
        out = [f"[TRANSVEC BREAKTHROUGH SAT!!] {label} K={K} n={n_wires} SOLVED in {dt:.2f}s!!"]
        for t in range(K):
            m = sum((1 << e) for e in range(1, 11) if mask[t][e - 1] in mod)
            uv = sum((1 << i) for i in range(n_wires) if u[t][i] in mod)
            wv = sum((1 << i) for i in range(n_wires) if w[t][i] in mod)
            out.append(f"  T{t:2d}: mask=0x{m:03x} ({m:011b}) u=0x{uv:03x} w=0x{wv:03x}")
        s.delete(); q_out.put(("SAT", "\n".join(out)))
    else:
        s.delete(); q_out.put(("UNSAT", f"[TRANSVEC UNSAT] {label} K={K} n={n_wires} impossible in {dt:.2f}s"))


def run_fn(fn, args, timeout_s=120):
    q = mp.Queue()
    p = mp.Process(target=fn, args=args + (q,))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT ] {args[0]} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st


if __name__ == "__main__":
    print("=== 07b_InvNorm 13-CCX SYNTHESIS (-2.000 TE = -72.00 COST -> 59,798.71!!) ===", flush=True)
    # 1. Fast LNS around PARTIAL (63/65 -> 65/65): freeze first 7, 5, 3 gates!
    for frz, to in [([0,1,2,3,4,5,6], 45), ([0,1,2,3,4], 60), ([0,1,2], 90), ([3,4,5,6,7], 60)]:
        st = run_fn(worker_lns_partial, (f"LNS_arb_frz{len(frz)}_{frz[0]}", frz, False), to)
        if st == "SAT": break
    # 2. Direct in-place K=13 orthogonal transvections with 7D ALREADY-FREE masks!
    st = run_fn(worker_transvec, ("TV_K13_10w_7Dfree", 13, 10, True), 180)
    if st != "SAT":
        st = run_fn(worker_transvec, ("TV_K13_11w_7Dfree", 13, 11, True), 180)
    if st != "SAT":
        run_fn(worker_transvec, ("TV_K13_10w_arbMask", 13, 10, False), 180)

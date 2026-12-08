#!/usr/bin/env python3
"""
postphaser_sat_v3.py — Surgical 6-Variable Factorization SAT Attack on PostPhaser [11714..12132] (12.50 T/shot!):
  HALF 1: f6 = o18 ^ (i17 & i30) on 6 vars (u=i17^i30, i21, i22, i27, i34, i35) (64 rows, baseline = 5 CCX!)
  HALF 2: (o19, o20, o21) <-> (i21, i22, i27) controlled by (i17, o18, i35, d536) (63 rows, baseline = 6.50 T/shot!)
          (and forward (o19, o20) depends only on 6 vars, 47 rows!)
"""
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
from pysat.formula import IDPool
from pysat.solvers import Solver

PP_ROWS = [(1, 31, 0, 0, 1), (2, 10, 0, 0, 1), (4, 24, 1, 0, 1), (7, 7, 0, 0, 1), (8, 18, 0, 0, 0), (9, 19, 0, 0, 0), (10, 4, 1, 1, 0), (12, 14, 0, 1, 0), (14, 2, 1, 1, 0), (15, 1, 1, 1, 0), (16, 62, 1, 1, 1), (17, 63, 0, 0, 1), (18, 42, 0, 0, 1), (19, 41, 1, 1, 1), (20, 56, 1, 0, 1), (21, 55, 0, 1, 1), (22, 38, 1, 0, 1), (23, 39, 0, 0, 1), (24, 50, 0, 0, 0), (25, 49, 1, 0, 0), (26, 36, 1, 1, 0), (27, 35, 0, 0, 0), (28, 46, 0, 1, 0), (29, 45, 1, 0, 0), (31, 33, 1, 1, 0), (32, 28, 0, 0, 0), (33, 27, 1, 1, 0), (34, 8, 0, 1, 0), (37, 21, 1, 1, 0), (39, 5, 1, 0, 0), (40, 16, 0, 0, 1), (43, 3, 0, 0, 1), (44, 12, 0, 0, 1), (46, 0, 0, 1, 1), (47, 1, 0, 1, 1), (48, 58, 1, 0, 0), (49, 59, 1, 1, 0), (50, 40, 0, 1, 0), (52, 52, 0, 1, 0), (53, 53, 1, 1, 0), (55, 37, 1, 0, 0), (56, 48, 0, 0, 1), (57, 47, 0, 1, 1), (58, 34, 0, 0, 1), (59, 35, 0, 0, 1), (60, 44, 0, 0, 1), (61, 43, 0, 0, 1), (62, 32, 0, 1, 1), (64, 94, 1, 1, 1), (65, 93, 1, 0, 1), (67, 73, 1, 1, 1), (68, 86, 1, 1, 1), (69, 87, 0, 1, 1), (70, 70, 1, 0, 1), (73, 81, 1, 0, 0), (75, 67, 0, 0, 0), (77, 77, 1, 0, 0), (79, 65, 1, 1, 0), (80, 124, 0, 1, 1), (81, 125, 1, 0, 1), (82, 104, 1, 0, 1), (83, 105, 1, 1, 1), (84, 118, 1, 1, 1), (85, 117, 1, 1, 1), (86, 102, 1, 0, 1), (87, 101, 1, 0, 1), (88, 112, 1, 0, 0), (89, 113, 1, 0, 0), (91, 99, 0, 0, 0), (92, 108, 0, 1, 0), (93, 109, 1, 0, 0), (95, 97, 1, 1, 0), (96, 90, 1, 0, 0), (97, 89, 0, 0, 0), (98, 72, 0, 1, 0), (99, 71, 0, 0, 0), (100, 84, 0, 1, 0), (101, 83, 1, 0, 0), (102, 68, 0, 0, 0), (103, 69, 1, 0, 0), (105, 79, 0, 1, 1), (106, 66, 0, 0, 1), (109, 75, 0, 0, 1), (110, 64, 0, 1, 1), (112, 120, 1, 1, 0), (113, 121, 0, 0, 0), (115, 103, 0, 0, 0), (117, 115, 1, 0, 0), (118, 100, 0, 0, 0), (120, 110, 0, 0, 1), (121, 111, 0, 1, 1), (122, 98, 0, 0, 1), (124, 106, 0, 1, 1), (125, 107, 0, 0, 1), (126, 96, 0, 1, 1)]


def make_cnf(pool, cls):
    T = pool.id("T"); cls.append([T]); F = -T
    def xor2(a, b):
        if a == F: return b
        if b == F: return a
        if a == T: return -b
        if b == T: return -a
        if a == b: return F
        if a == -b: return T
        c = pool.id()
        cls.extend([[-a, -b, -c], [a, b, -c], [a, -b, c], [-a, b, c]])
        return c
    def and2(a, b):
        if a == F or b == F: return F
        if a == T: return b
        if b == T: return a
        if a == b: return a
        c = pool.id()
        cls.extend([[-c, a], [-c, b], [c, -a, -b]])
        return c
    def xor_list(lits):
        if not lits: return F
        acc = lits[0]
        for x in lits[1:]: acc = xor2(acc, x)
        return acc
    return T, F, xor2, and2, xor_list


def add_pivot_sym(pool, cls, coef, t, al):
    pl = {}
    for j in al:
        v = pool.id()
        pl[j] = v
        cls.append([-v, coef[(t, 0, j)]])
        for h in al:
            if h > j: cls.append([-v, -coef[(t, 0, h)]])
            if h >= j: cls.append([-v, -coef[(t, 1, h)]])
    cls.append([pl[j] for j in al])
    cls.append([coef[(t, 1, j)] for j in al])
    return pl


def add_order_pivots(cls, pivA, pivB, al):
    for i_idx, j in enumerate(al):
        for h in al[:i_idx]:
            cls.append([-pivA[j], -pivB[h]])


def _worker_bp(q_out, X_rows, Y_list, m, allowed_deps, order_pairs, must_use, tag):
    """Boyar-Peralta pure-linear AND synthesis; must_use is list of (gate_g, wire_j) requiring gate_g uses wire_j in L or R."""
    t0 = time.time()
    pool = IDPool(); cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)
    N = len(X_rows); n = len(X_rows[0]); n_T = len(Y_list)

    coef = {}; pivs = []
    for g in range(m):
        al = allowed_deps[g]
        for side in (0, 1):
            for j in al:
                coef[(g, side, j)] = pool.id()
        pivs.append(add_pivot_sym(pool, cls, coef, g, al))
    for g1, g2 in order_pairs:
        add_order_pivots(cls, pivs[g1], pivs[g2], allowed_deps[g1])
    for g, j in must_use:
        cls.append([coef[(g, 0, j)], coef[(g, 1, j)]])

    out_c = [{j: pool.id() for j in [-1] + list(range(n + m))} for _ in range(n_T)]
    for r in range(N):
        xr = X_rows[r]
        w = [T if xr[j] else F for j in range(n)]
        for g in range(m):
            al = allowed_deps[g]
            lv = xor_list([and2(coef[(g, 0, j)], w[j]) for j in al])
            rv = xor_list([and2(coef[(g, 1, j)], w[j]) for j in al])
            w.append(and2(lv, rv))
        for ti in range(n_T):
            ov = xor_list([out_c[ti][-1]] + [and2(out_c[ti][j], w[j]) for j in range(n + m)])
            cls.append([ov if Y_list[ti][r] else -ov])

    with Solver(name="cadical195", bootstrap_with=cls) as s:
        if not s.solve():
            q_out.put({"tag": tag, "status": "UNSAT", "k": m, "time": time.time() - t0})
            return
        mod = set(s.get_model())
        gates = [{"L": [j for j in allowed_deps[g] if coef[(g, 0, j)] in mod],
                  "R": [j for j in allowed_deps[g] if coef[(g, 1, j)] in mod]} for g in range(m)]
        outs = [[j for j in [-1] + list(range(n + m)) if out_c[ti][j] in mod] for ti in range(n_T)]
        for r in range(N):
            w = list(X_rows[r])
            for g in gates:
                lv = 0
                for j in g["L"]: lv ^= w[j]
                rv = 0
                for j in g["R"]: rv ^= w[j]
                w.append(lv & rv)
            for ti in range(n_T):
                ov = 0
                for j in outs[ti]: ov ^= (1 if j == -1 else w[j])
                assert ov == Y_list[ti][r]
        q_out.put({"tag": tag, "status": "SAT", "kind": "bp", "k": m, "time": time.time() - t0,
                   "gates": gates, "outs": outs})


def _worker_rev_inplace_ctrl(q_out, pairs, n_ctrl, n_act, n_anc, k, tag):
    """
    Pure unitary k-CCX controlled reversible circuit!
    Wires: 0..n_ctrl-1 (unchanged controls C), n_ctrl..n_ctrl+n_act-1 (active inputs A),
           n_ctrl+n_act..n_tot-1 (n_anc clean |0> ancillas, MUST return to |0>!).
    Each gate t=0..k-1:
      L_t, R_t affine over ALL n_tot wires (including const -1!).
      Target vector v_t on active+anc wires (n_w = n_act + n_anc bits), nonzero, with L_t . v_t = 0 and R_t . v_t = 0!
      Update: w_active[i] ^= v_t[i] & (L_t & R_t).
    Final invertible linear map on active+anc wires (+ affine of controls C):
      out_act[i] = const[i] ^ sum_{c<n_ctrl} B[i,c]*C[c] ^ sum_{j<n_w} A[i,j]*w_act[j]
      out_anc[a] = 0 = const_anc[a] ^ sum_{c<n_ctrl} B_anc[a,c]*C[c] ^ sum_{j<n_w} A_anc[a,j]*w_act[j]
      with full matrix [A; A_anc] (n_w x n_w) invertible over GF(2)!
    """
    t0 = time.time()
    pool = IDPool(); cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)
    n_w = n_act + n_anc
    n_tot = n_ctrl + n_w

    # Gate vars
    coef = {}
    vec = {}
    for t in range(k):
        al = list(range(n_tot))
        for side in (0, 1):
            coef[(t, side, -1)] = pool.id()
            for j in al:
                coef[(t, side, j)] = pool.id()
        # Break L <-> R symmetry on non-const part!
        add_pivot_sym(pool, cls, coef, t, al)
        for i in range(n_w):
            vec[(t, i)] = pool.id()
        cls.append([vec[(t, i)] for i in range(n_w)])  # nonzero target
        # Orthogonality: sum_{i<n_w} L[n_ctrl+i] * v[i] == 0 and sum_{i<n_w} R[n_ctrl+i] * v[i] == 0
        for side in (0, 1):
            dot = xor_list([and2(coef[(t, side, n_ctrl + i)], vec[(t, i)]) for i in range(n_w)])
            cls.append([-dot])

    # Final invertible n_w x n_w matrix M (with explicit inverse Minv so M * Minv = I!)
    M = [[pool.id() for _ in range(n_w)] for _ in range(n_w)]
    Minv = [[pool.id() for _ in range(n_w)] for _ in range(n_w)]
    for i in range(n_w):
        for j in range(n_w):
            dot = xor_list([and2(M[i][h], Minv[h][j]) for h in range(n_w)])
            cls.append([dot if i == j else -dot])
    B = [[pool.id() for _ in range(n_ctrl)] for _ in range(n_w)]
    c_out = [pool.id() for _ in range(n_w)]

    for ctrl_bits, in_act, out_act in pairs:
        w = [T if ctrl_bits[c] else F for c in range(n_ctrl)]
        w += [T if in_act[i] else F for i in range(n_act)]
        w += [F] * n_anc
        for t in range(k):
            lv = xor_list([coef[(t, 0, -1)]] + [and2(coef[(t, 0, j)], w[j]) for j in range(n_tot)])
            rv = xor_list([coef[(t, 1, -1)]] + [and2(coef[(t, 1, j)], w[j]) for j in range(n_tot)])
            prod = and2(lv, rv)
            w_nxt = list(w)
            for i in range(n_w):
                w_nxt[n_ctrl + i] = xor2(w[n_ctrl + i], and2(vec[(t, i)], prod))
            w = w_nxt
        target = list(out_act) + [0] * n_anc
        for i in range(n_w):
            ov = xor_list(
                [c_out[i]]
                + [and2(B[i][c], w[c]) for c in range(n_ctrl)]
                + [and2(M[i][j], w[n_ctrl + j]) for j in range(n_w)]
            )
            cls.append([ov if target[i] else -ov])

    with Solver(name="cadical195", bootstrap_with=cls) as s:
        if not s.solve():
            q_out.put({"tag": tag, "status": "UNSAT", "k": k, "time": time.time() - t0})
            return
        mod = set(s.get_model())
        gates = []
        for t in range(k):
            gates.append({
                "L": [j for j in [-1] + list(range(n_tot)) if coef[(t, 0, j)] in mod],
                "R": [j for j in [-1] + list(range(n_tot)) if coef[(t, 1, j)] in mod],
                "v": [i for i in range(n_w) if vec[(t, i)] in mod],
            })
        M_val = [[int(M[i][j] in mod) for j in range(n_w)] for i in range(n_w)]
        B_val = [[int(B[i][c] in mod) for c in range(n_ctrl)] for i in range(n_w)]
        c_val = [int(c_out[i] in mod) for i in range(n_w)]
        # Verify!
        for ctrl_bits, in_act, out_act in pairs:
            w = list(ctrl_bits) + list(in_act) + [0] * n_anc
            for g in gates:
                lv = 0
                for j in g["L"]: lv ^= (1 if j == -1 else w[j])
                rv = 0
                for j in g["R"]: rv ^= (1 if j == -1 else w[j])
                p = lv & rv
                # verify orthogonality
                assert sum((1 if (n_ctrl + i) in g["L"] else 0) for i in g["v"]) % 2 == 0
                assert sum((1 if (n_ctrl + i) in g["R"] else 0) for i in g["v"]) % 2 == 0
                for i in g["v"]: w[n_ctrl + i] ^= p
            target = list(out_act) + [0] * n_anc
            for i in range(n_w):
                ov = c_val[i]
                for c in range(n_ctrl): ov ^= (B_val[i][c] & w[c])
                for j in range(n_w): ov ^= (M_val[i][j] & w[n_ctrl + j])
                assert ov == target[i], f"Verify fail {tag}"
        q_out.put({"tag": tag, "status": "SAT", "kind": "rev_inplace_ctrl", "k": k,
                   "n_ctrl": n_ctrl, "n_act": n_act, "n_anc": n_anc,
                   "time": time.time() - t0, "gates": gates, "M": M_val, "B": B_val, "c_out": c_val})


def _worker_rev_hmr_ctrl(q_out, pairs, n_ctrl, n_act, k, tag):
    """
    1-ancilla-HMR controlled reversible circuit!
    Same as rev_inplace_ctrl with n_anc=1 (n_w = n_act + 1), EXCEPT at the end:
      rows 0..n_act-1 of [M, B, c_out] produce out_act[0..n_act-1],
      and row n_act (the ancilla wire to be HMR'd!) ONLY needs to be deg<=2 (Z/CZ!!) in (C, out_act)!!
    Because M is invertible, row n_act is erased by HMR + Z/CZ cleanup for 0 extra CCXs!
    """
    t0 = time.time()
    pool = IDPool(); cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)
    n_anc = 1
    n_w = n_act + 1
    n_tot = n_ctrl + n_w

    coef = {}; vec = {}
    for t in range(k):
        al = list(range(n_tot))
        for side in (0, 1):
            coef[(t, side, -1)] = pool.id()
            for j in al: coef[(t, side, j)] = pool.id()
        add_pivot_sym(pool, cls, coef, t, al)
        for i in range(n_w): vec[(t, i)] = pool.id()
        cls.append([vec[(t, i)] for i in range(n_w)])
        for side in (0, 1):
            dot = xor_list([and2(coef[(t, side, n_ctrl + i)], vec[(t, i)]) for i in range(n_w)])
            cls.append([-dot])

    M = [[pool.id() for _ in range(n_w)] for _ in range(n_w)]
    Minv = [[pool.id() for _ in range(n_w)] for _ in range(n_w)]
    for i in range(n_w):
        for j in range(n_w):
            dot = xor_list([and2(M[i][h], Minv[h][j]) for h in range(n_w)])
            cls.append([dot if i == j else -dot])
    B = [[pool.id() for _ in range(n_ctrl)] for _ in range(n_w)]
    c_out = [pool.id() for _ in range(n_w)]

    # Quadratic repair polynomial for row n_act over (C[0..n_ctrl-1], out_act[0..n_act-1])!
    n_out_all = n_ctrl + n_act
    q0 = pool.id()
    q1 = [pool.id() for _ in range(n_out_all)]
    q2 = {(i, j): pool.id() for i in range(n_out_all) for j in range(i + 1, n_out_all)}

    for ctrl_bits, in_act, out_act in pairs:
        w = [T if ctrl_bits[c] else F for c in range(n_ctrl)]
        w += [T if in_act[i] else F for i in range(n_act)]
        w += [F]
        for t in range(k):
            lv = xor_list([coef[(t, 0, -1)]] + [and2(coef[(t, 0, j)], w[j]) for j in range(n_tot)])
            rv = xor_list([coef[(t, 1, -1)]] + [and2(coef[(t, 1, j)], w[j]) for j in range(n_tot)])
            prod = and2(lv, rv)
            w_nxt = list(w)
            for i in range(n_w):
                w_nxt[n_ctrl + i] = xor2(w[n_ctrl + i], and2(vec[(t, i)], prod))
            w = w_nxt
        for i in range(n_act):
            ov = xor_list([c_out[i]] + [and2(B[i][c], w[c]) for c in range(n_ctrl)] + [and2(M[i][j], w[n_ctrl + j]) for j in range(n_w)])
            cls.append([ov if out_act[i] else -ov])
        # Row n_act must equal quadratic polynomial of (ctrl_bits + out_act)
        ov_anc = xor_list([c_out[n_act]] + [and2(B[n_act][c], w[c]) for c in range(n_ctrl)] + [and2(M[n_act][j], w[n_ctrl + j]) for j in range(n_w)])
        co = list(ctrl_bits) + list(out_act)
        qterms = [q0]
        for i in range(n_out_all):
            if co[i]: qterms.append(q1[i])
        for i in range(n_out_all):
            if not co[i]: continue
            for j in range(i + 1, n_out_all):
                if co[j]: qterms.append(q2[(i, j)])
        qv = xor_list(qterms)
        # ov_anc == qv
        cls.append([-ov_anc, qv])
        cls.append([ov_anc, -qv])

    with Solver(name="cadical195", bootstrap_with=cls) as s:
        if not s.solve():
            q_out.put({"tag": tag, "status": "UNSAT", "k": k, "time": time.time() - t0})
            return
        mod = set(s.get_model())
        gates = [{"L": [j for j in [-1] + list(range(n_tot)) if coef[(t, 0, j)] in mod],
                  "R": [j for j in [-1] + list(range(n_tot)) if coef[(t, 1, j)] in mod],
                  "v": [i for i in range(n_w) if vec[(t, i)] in mod]} for t in range(k)]
        M_val = [[int(M[i][j] in mod) for j in range(n_w)] for i in range(n_w)]
        B_val = [[int(B[i][c] in mod) for c in range(n_ctrl)] for i in range(n_w)]
        c_val = [int(c_out[i] in mod) for i in range(n_w)]
        p0 = int(q0 in mod)
        p1 = [i for i in range(n_out_all) if q1[i] in mod]
        p2 = [[i, j] for (i, j), v in q2.items() if v in mod]
        # Verify!
        for ctrl_bits, in_act, out_act in pairs:
            w = list(ctrl_bits) + list(in_act) + [0]
            for g in gates:
                lv = 0
                for j in g["L"]: lv ^= (1 if j == -1 else w[j])
                rv = 0
                for j in g["R"]: rv ^= (1 if j == -1 else w[j])
                p = lv & rv
                for i in g["v"]: w[n_ctrl + i] ^= p
            for i in range(n_act):
                ov = c_val[i]
                for c in range(n_ctrl): ov ^= (B_val[i][c] & w[c])
                for j in range(n_w): ov ^= (M_val[i][j] & w[n_ctrl + j])
                assert ov == out_act[i]
            ov_a = c_val[n_act]
            for c in range(n_ctrl): ov_a ^= (B_val[n_act][c] & w[c])
            for j in range(n_w): ov_a ^= (M_val[n_act][j] & w[n_ctrl + j])
            co = list(ctrl_bits) + list(out_act)
            qv = p0
            for i in p1: qv ^= co[i]
            for i, j in p2: qv ^= (co[i] & co[j])
            assert ov_a == qv
        q_out.put({"tag": tag, "status": "SAT", "kind": "rev_hmr_ctrl", "k": k,
                   "time": time.time() - t0, "gates": gates, "M": M_val, "B": B_val, "c_out": c_val,
                   "hmr_poly": {"c0": p0, "lin": p1, "quad": p2}})


def run_batch(jobs, max_parallel=4):
    out = []
    pending = list(jobs)
    active = []
    while pending or active:
        while pending and len(active) < max_parallel:
            fn, args, tlim, tag = pending.pop(0)
            q = mp.Queue()
            p = mp.Process(target=fn, args=(q,) + args)
            p.start()
            active.append((p, q, time.time(), tlim, tag))
        time.sleep(0.1)
        nxt = []
        for p, q, ts, tlim, tag in active:
            if not p.is_alive():
                p.join()
                res = q.get() if not q.empty() else {"tag": tag, "status": "CRASH", "time": time.time() - ts}
                log(f"  [{tag:24s}] -> {res['status']:7s} (k={res.get('k')}, {res['time']:.2f}s)")
                out.append(res)
            elif time.time() - ts >= tlim:
                p.terminate()
                p.join(timeout=2)
                if p.is_alive(): p.kill(); p.join()
                res = {"tag": tag, "status": "TIMEOUT", "time": time.time() - ts}
                log(f"  [{tag:24s}] -> TIMEOUT ({res['time']:.1f}s)")
                out.append(res)
            else:
                nxt.append((p, q, ts, tlim, tag))
        active = nxt
    return out


def main():
    # Build HALF 1 (f6 on 6 vars, 64 rows)
    f6_map = {}
    for in7, out7, d4, d5, d6 in PP_ROWS:
        i = [(in7 >> k) & 1 for k in range(7)]
        o = [(out7 >> k) & 1 for k in range(7)]
        u = i[0] ^ i[4]  # i17 ^ i30
        val = o[1] ^ (i[0] & i[4])  # o18 ^ (i17 & i30)
        k6 = (u, i[1], i[2], i[3], i[5], i[6])
        if k6 in f6_map: assert f6_map[k6] == val
        f6_map[k6] = val
    X_f6 = sorted(f6_map.keys())
    y_f6 = [f6_map[k] for k in X_f6]
    log(f"HALF 1 f6: {len(X_f6)} rows on 6 vars")

    # Build HALF 2 forward (o19, o20) on 6 vars (o18, i35, d536, i21, i22, i27) (47 rows!)
    h2_47 = {}
    for in7, out7, d4, d5, d6 in PP_ROWS:
        i = [(in7 >> k) & 1 for k in range(7)]
        o = [(out7 >> k) & 1 for k in range(7)]
        k6 = (o[1], i[6], d6, i[1], i[2], i[3])
        v2 = (o[2], o[3])
        if k6 in h2_47: assert h2_47[k6] == v2
        h2_47[k6] = v2
    X_h2_47 = sorted(h2_47.keys())
    y_o19_47 = [h2_47[k][0] for k in X_h2_47]
    y_o20_47 = [h2_47[k][1] for k in X_h2_47]
    log(f"HALF 2 fwd (o19, o20): {len(X_h2_47)} rows on 6 vars")

    # Build HALF 2 controlled bijection (63 rows!):
    # controls C = (i17, o18, i35, d536), active in = (i21, i22, i27), active out = (o19, o20, o21)
    h2_pairs_dict = {}
    for in7, out7, d4, d5, d6 in PP_ROWS:
        i = [(in7 >> k) & 1 for k in range(7)]
        o = [(out7 >> k) & 1 for k in range(7)]
        C = (i[0], o[1], i[6], d6)
        A = (i[1], i[2], i[3])
        B = (o[2], o[3], o[4])
        if (C, A) in h2_pairs_dict: assert h2_pairs_dict[(C, A)] == B
        h2_pairs_dict[(C, A)] = B
    h2_pairs = [(C, A, B) for (C, A), B in sorted(h2_pairs_dict.items())]
    h2_pairs_inv = [(C, B, A) for (C, A, B) in h2_pairs]
    log(f"HALF 2 controlled bijection: {len(h2_pairs)} pairs (4 ctrl, 3 active)")

    # Positive control: synthetic 2-CCX controlled 3-bit bijection on 20 pairs
    ctrl_pairs = []
    for x in range(20):
        c0 = (x >> 0) & 1; c1 = (x >> 1) & 1
        a0 = (x >> 2) & 1; a1 = (x >> 3) & 1; a2 = (x >> 4) & 1
        b0 = a0 ^ (c0 & a1)
        b1 = a1 ^ (b0 & (c1 ^ a2))
        b2 = a2
        ctrl_pairs.append(((c0, c1), (a0, a1, a2), (b0, b1, b2)))

    jobs = [
        # Control check
        (_worker_rev_inplace_ctrl, (ctrl_pairs, 2, 3, 0, 2, "CTRL_inp3_k2"), 10, "CTRL_inp3_k2"),

        # HALF 1: f6 (6 vars, 64 rows, deg 5, baseline = 5 CCX -> 4 CCX saves -1.00 T/shot = -36 cost!)
        (_worker_bp, (X_f6, [y_f6], 4, [list(range(6)), list(range(7)), list(range(6))+[7], list(range(6))+[7,8]], [], [(1,6),(2,7),(3,8)], "F6_m4_top4B_chain"), 35, "F6_m4_top4B_chain"),
        (_worker_bp, (X_f6, [y_f6], 4, [list(range(6)), list(range(7)), list(range(6))+[7], list(range(6))+[7,8]], [], [], "F6_m4_top4B"), 50, "F6_m4_top4B"),
        (_worker_bp, (X_f6, [y_f6], 4, [list(range(6)), list(range(7)), list(range(8)), list(range(9))], [], [(1,6),(2,7),(3,8)], "F6_m4_gen_chain"), 40, "F6_m4_gen_chain"),
        (_worker_bp, (X_f6, [y_f6], 4, [list(range(6)), list(range(7)), list(range(8)), list(range(9))], [], [], "F6_m4_gen"), 55, "F6_m4_gen"),

        # HALF 2 fwd (o19, o20) on 6 vars, 47 rows!
        (_worker_bp, (X_h2_47, [y_o19_47, y_o20_47], 3, [list(range(6)), list(range(7)), list(range(8))], [], [], "O19_20_47r_m3"), 20, "O19_20_47r_m3"),
        (_worker_bp, (X_h2_47, [y_o19_47, y_o20_47], 4, [list(range(6)), list(range(6)), list(range(8)), list(range(8))], [(0,1),(2,3)], [], "O19_20_47r_m4_22"), 35, "O19_20_47r_m4_22"),
        (_worker_bp, (X_h2_47, [y_o19_47, y_o20_47], 4, [list(range(6)), list(range(7)), list(range(8)), list(range(9))], [], [], "O19_20_47r_m4_gen"), 50, "O19_20_47r_m4_gen"),

        # HALF 2 Pure Unitary 3-active-wire controlled bijection (63 rows, baseline = 6.50 T/shot!)
        (_worker_rev_inplace_ctrl, (h2_pairs,     4, 3, 0, 4, "H2_inp3_k4"),     30, "H2_inp3_k4"),
        (_worker_rev_inplace_ctrl, (h2_pairs_inv, 4, 3, 0, 4, "H2_inp3_inv_k4"), 30, "H2_inp3_inv_k4"),
        (_worker_rev_inplace_ctrl, (h2_pairs,     4, 3, 0, 5, "H2_inp3_k5"),     55, "H2_inp3_k5"),
        (_worker_rev_inplace_ctrl, (h2_pairs_inv, 4, 3, 0, 5, "H2_inp3_inv_k5"), 55, "H2_inp3_inv_k5"),
        (_worker_rev_inplace_ctrl, (h2_pairs,     4, 3, 0, 6, "H2_inp3_k6"),     60, "H2_inp3_k6"),
        (_worker_rev_inplace_ctrl, (h2_pairs_inv, 4, 3, 0, 6, "H2_inp3_inv_k6"), 60, "H2_inp3_inv_k6"),

        # HALF 2 With 1 ancilla (unitary AND 0-cleanup deg<=2 HMR!)
        (_worker_rev_hmr_ctrl,     (h2_pairs,     4, 3,    4, "H2_hmr4_k4"),     45, "H2_hmr4_k4"),
        (_worker_rev_hmr_ctrl,     (h2_pairs,     4, 3,    5, "H2_hmr4_k5"),     60, "H2_hmr4_k5"),
        (_worker_rev_inplace_ctrl, (h2_pairs,     4, 3, 1, 5, "H2_anc4_k5"),     55, "H2_anc4_k5"),
        (_worker_rev_inplace_ctrl, (h2_pairs,     4, 3, 1, 6, "H2_anc4_k6"),     60, "H2_anc4_k6"),
    ]

    log(f"Running {len(jobs)} postphaser_sat_v3 jobs (max_parallel=4)...")
    res = run_batch(jobs, max_parallel=4)
    Path("postphaser_sat_v3_results.json").write_text(json.dumps(res, indent=2))
    hits = [(r["tag"], r.get("k")) for r in res if r.get("status") == "SAT"]
    log(f"\nDONE in {time.time() - T0:.1f}s! SAT hits ({len(hits)}): {hits}")


if __name__ == "__main__":
    main()

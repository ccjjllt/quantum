#!/usr/bin/env python3
"""
postphaser_sat_v1.py (v2) — Hard-Timeout mp.Process + Pivot-Symmetry-Broken CaDiCaL-195 SAT
Attack on PostPhaser [11714..12132] (12.50 T/shot = 450.0 cost!).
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
    """Break L<->R and L<->L^R symmetry: top set bit of L > top set bit of R, and both nonzero."""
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


def _worker_bp(q_out, X_rows, Y_list, m, allowed_deps, order_pairs, tag):
    t0 = time.time()
    pool = IDPool(); cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)
    N = len(X_rows)
    n = len(X_rows[0])
    n_T = len(Y_list)

    coef = {}
    pivs = []
    for g in range(m):
        al = allowed_deps[g]
        for side in (0, 1):
            for j in al:
                coef[(g, side, j)] = pool.id()
        pivs.append(add_pivot_sym(pool, cls, coef, g, al))
    for g1, g2 in order_pairs:
        add_order_pivots(cls, pivs[g1], pivs[g2], allowed_deps[g1])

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
        ok = s.solve()
        if not ok:
            q_out.put({"tag": tag, "status": "UNSAT", "k": m, "time": time.time() - t0})
            return
        mod = set(s.get_model())
        gates = [
            {
                "L": [j for j in allowed_deps[g] if coef[(g, 0, j)] in mod],
                "R": [j for j in allowed_deps[g] if coef[(g, 1, j)] in mod],
            }
            for g in range(m)
        ]
        outs = [[j for j in [-1] + list(range(n + m)) if out_c[ti][j] in mod] for ti in range(n_T)]
        # Verify!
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
                assert ov == Y_list[ti][r], f"Verify fail {tag} r={r} ti={ti}"
        q_out.put({"tag": tag, "status": "SAT", "kind": "bp", "k": m, "time": time.time() - t0,
                   "gates": gates, "outs": outs})


def _worker_deg2(q_out, X_rows, y_vec, m, chained, tag):
    t0 = time.time()
    pool = IDPool(); cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)
    N = len(X_rows)
    n = len(X_rows[0])
    M_tot = n + m

    coef = {}
    pivs = []
    deps = [list(range(n + (g if chained else 0))) for g in range(m)]
    for g in range(m):
        for side in (0, 1):
            for j in deps[g]:
                coef[(g, side, j)] = pool.id()
        pivs.append(add_pivot_sym(pool, cls, coef, g, deps[g]))
    if not chained and m >= 2:
        for g in range(m - 1):
            add_order_pivots(cls, pivs[g], pivs[g + 1], deps[g])

    c0 = pool.id()
    c1 = [pool.id() for _ in range(M_tot)]
    c2 = {(i, j): pool.id() for i in range(M_tot) for j in range(i + 1, M_tot)}

    for r in range(N):
        xr = X_rows[r]
        w = [T if xr[j] else F for j in range(n)]
        for g in range(m):
            lv = xor_list([and2(coef[(g, 0, j)], w[j]) for j in deps[g]])
            rv = xor_list([and2(coef[(g, 1, j)], w[j]) for j in deps[g]])
            w.append(and2(lv, rv))
        terms = [c0]
        for i in range(M_tot):
            terms.append(and2(c1[i], w[i]))
        for i in range(M_tot):
            for j in range(i + 1, M_tot):
                terms.append(and2(c2[(i, j)], and2(w[i], w[j])))
        ov = xor_list(terms)
        cls.append([ov if y_vec[r] else -ov])

    with Solver(name="cadical195", bootstrap_with=cls) as s:
        ok = s.solve()
        if not ok:
            q_out.put({"tag": tag, "status": "UNSAT", "k": m, "time": time.time() - t0})
            return
        mod = set(s.get_model())
        gates = [
            {
                "L": [j for j in deps[g] if coef[(g, 0, j)] in mod],
                "R": [j for j in deps[g] if coef[(g, 1, j)] in mod],
            }
            for g in range(m)
        ]
        p0 = int(c0 in mod)
        p1 = [i for i in range(M_tot) if c1[i] in mod]
        p2 = [[i, j] for (i, j), v in c2.items() if v in mod]
        for r in range(N):
            w = list(X_rows[r])
            for g in gates:
                lv = 0
                for j in g["L"]: lv ^= w[j]
                rv = 0
                for j in g["R"]: rv ^= w[j]
                w.append(lv & rv)
            val = p0
            for i in p1: val ^= w[i]
            for i, j in p2: val ^= (w[i] & w[j])
            assert val == y_vec[r], f"Verify fail {tag} r={r}"
        q_out.put({"tag": tag, "status": "SAT", "kind": "deg2", "k": m, "chained": chained,
                   "time": time.time() - t0, "gates": gates, "poly": {"c0": p0, "lin": p1, "quad": p2}})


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
    X_in7 = [tuple((r[0] >> i) & 1 for i in range(7)) for r in PP_ROWS]
    X_out7 = [tuple((r[1] >> i) & 1 for i in range(7)) for r in PP_ROWS]
    o18 = [(r[1] >> 1) & 1 for r in PP_ROWS]
    o19 = [(r[1] >> 2) & 1 for r in PP_ROWS]
    o20 = [(r[1] >> 3) & 1 for r in PP_ROWS]
    i22 = [(r[0] >> 2) & 1 for r in PP_ROWS]

    seen6 = {}
    X_in6, o20_6 = [], []
    for x7, y20 in zip(X_in7, o20):
        k = (x7[0], x7[1], x7[2], x7[3], x7[5], x7[6])
        if k not in seen6:
            seen6[k] = y20; X_in6.append(k); o20_6.append(y20)

    seen_o7 = {}
    X_o7u, i22_u = [], []
    for xo, y22 in zip(X_out7, i22):
        if xo not in seen_o7:
            seen_o7[xo] = y22; X_o7u.append(xo); i22_u.append(y22)

    X_in7_o18 = [x + (y,) for x, y in zip(X_in7, o18)]
    X_in7_o18_o20 = [x + (y18, y20) for x, y18, y20 in zip(X_in7, o18, o20)]

    jobs = [
        # Track 1: 6-var o20 (63 rows!)
        (_worker_bp, (X_in6, [o20_6], 2, [list(range(6)), list(range(7))], [], "O20_6v_m2"), 15, "O20_6v_m2"),
        (_worker_bp, (X_in6, [o20_6], 3, [list(range(6)), list(range(6)), list(range(8))], [(0,1)], "O20_6v_m3_stg21"), 25, "O20_6v_m3_stg21"),
        (_worker_bp, (X_in6, [o20_6], 3, [list(range(6)), list(range(7)), list(range(8))], [], "O20_6v_m3_gen"), 35, "O20_6v_m3_gen"),

        # Track 2: o18 from IN7 (95 rows, baseline = 6.00 CCX!)
        (_worker_bp, (X_in7, [o18], 3, [list(range(7)), list(range(8)), list(range(9))], [], "O18_m3"), 20, "O18_m3"),
        (_worker_bp, (X_in7, [o18], 4, [list(range(7)), list(range(8)), list(range(9)), list(range(9))], [(2,3)], "O18_m4_top4A"), 45, "O18_m4_top4A"),
        (_worker_bp, (X_in7, [o18], 4, [list(range(7)), list(range(8)), list(range(7))+[8], list(range(7))+[8,9]], [], "O18_m4_top4B"), 45, "O18_m4_top4B"),
        (_worker_bp, (X_in7, [o18], 5, [list(range(7)), list(range(8)), list(range(9)), list(range(9)), list(range(9))], [(2,3),(3,4)], "O18_m5_top5A"), 55, "O18_m5_top5A"),
        (_worker_bp, (X_in7, [o18], 5, [list(range(7)), list(range(8)), list(range(7))+[8], list(range(7))+[8,9], list(range(7))+[8,9]], [(3,4)], "O18_m5_top5B"), 55, "O18_m5_top5B"),
        (_worker_bp, (X_in7, [o18], 5, [list(range(7)), list(range(7)), list(range(9)), list(range(9)), list(range(11))], [(0,1),(2,3)], "O18_m5_stg221"), 50, "O18_m5_stg221"),

        # Track 3: o19 given (IN7, o18, o20), and (o19, o20) given (IN7, o18)
        (_worker_bp, (X_in7_o18_o20, [o19], 2, [list(range(9)), list(range(10))], [], "O19_g18_20_m2"), 20, "O19_g18_20_m2"),
        (_worker_bp, (X_in7_o18_o20, [o19], 3, [list(range(9)), list(range(10)), list(range(11))], [], "O19_g18_20_m3"), 45, "O19_g18_20_m3"),
        (_worker_bp, (X_in7_o18, [o19, o20], 3, [list(range(8)), list(range(9)), list(range(10))], [], "O19_20_g18_m3"), 35, "O19_20_g18_m3"),
        (_worker_bp, (X_in7_o18, [o19, o20], 4, [list(range(8)), list(range(8)), list(range(10)), list(range(10))], [(0,1),(2,3)], "O19_20_g18_m4_22"), 45, "O19_20_g18_m4_22"),
        (_worker_bp, (X_in7_o18, [o19, o20], 4, [list(range(8)), list(range(9)), list(range(10)), list(range(11))], [], "O19_20_g18_m4_gen"), 55, "O19_20_g18_m4_gen"),

        # Track 4: i22 deg<=2 erasure on OUT7 (93 rows) with 2 clean ancillas!
        (_worker_deg2, (X_o7u, i22_u, 2, False, "I22_deg2_m2_ind"), 40, "I22_deg2_m2_ind"),
        (_worker_deg2, (X_o7u, i22_u, 2, True,  "I22_deg2_m2_chn"), 55, "I22_deg2_m2_chn"),

        # Track 5: Joint (o18, o19, o20) from IN7 (95 rows!)
        (_worker_bp, (X_in7, [o18, o19, o20], 5, [list(range(7+g)) for g in range(5)], [], "O18_19_20_m5"), 55, "O18_19_20_m5"),
        (_worker_bp, (X_in7, [o18, o19, o20], 6, [list(range(7+g)) for g in range(6)], [], "O18_19_20_m6"), 60, "O18_19_20_m6"),
    ]

    log(f"Running {len(jobs)} postphaser_sat_v1 (v2) jobs (max_parallel=4)...")
    res = run_batch(jobs, max_parallel=4)
    Path("postphaser_sat_v1_results.json").write_text(json.dumps(res, indent=2))
    hits = [(r["tag"], r.get("k")) for r in res if r.get("status") == "SAT"]
    log(f"\nDONE in {time.time() - T0:.1f}s! SAT hits ({len(hits)}): {hits}")


if __name__ == "__main__":
    main()

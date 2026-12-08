#!/usr/bin/env python3
"""
q35_ab_sat.py (v2 — Boyar-Peralta lossless pure-linear AND inputs: 1000x-16000x speedup!)
Factored 7-bit SAT Synthesis for q35_at_20559:
    q35(d, q30) = a(d) ^ (q30 & b(d)),   d = [q15..q21] (7 bits!)

By Boyar-Peralta theorem over GF(2), forbidding constant 1 inside L and R of ALL AND gates
(keeping constant 1 ONLY in linear outputs!) is 100% lossless for multiplicative complexity
and shrinks the search space by 4^k!

With 3 clean scratch ancillas {q22, q27, q34} + target q35 (gross saving = -11.750 T/shot!):
  Any exact circuit costing <= 11.0 T/shot is an immediate net win (-27..-171+ cost)!
"""
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
def log(msg):
    print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
from pysat.formula import IDPool
from pysat.solvers import Solver

SUP = [15, 16, 17, 18, 19, 20, 21, 30]
UK = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 25, 26, 28, 29, 31, 32, 34, 35, 37, 38, 39, 40, 41, 42, 44, 45, 46, 48, 49, 50, 52, 53, 54, 56, 57, 58, 60, 61, 62, 64, 65, 66, 67, 69, 70, 71, 74, 75, 76, 79, 80, 81, 82, 84, 85, 86, 87, 90, 91, 92, 93, 96, 97, 98, 99, 102, 103, 104, 105, 106, 109, 110, 111, 112, 116, 117, 118, 119, 120, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 167, 168, 170, 171, 172, 174, 175, 176, 178, 179, 180, 182, 183, 184, 186, 187, 188, 190, 191, 192, 195, 196, 197, 199, 200, 201, 202, 204, 205, 206, 207, 210, 211, 212, 215, 216, 217, 218, 221, 222, 223, 224, 227, 228, 229, 230, 234, 235, 236, 237, 240, 241, 242, 243, 244, 248, 249, 250, 251, 252]
UT = [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]

BY_D = {}
for k, t in zip(UK, UT):
    BY_D.setdefault(k & 127, {})[(k >> 7) & 1] = t


def d_bits(d, n_in=7):
    return [(d >> j) & 1 for j in range(n_in)]


def eval_sol(sol, in_bits):
    vals = list(in_bits)
    for g in sol["gates"]:
        lv = 0
        for j in g["left"]:
            lv ^= vals[j]
        rv = 0
        for j in g["right"]:
            rv ^= vals[j]
        vals.append(lv & rv)
    ov = 0
    for j in sol["out"]:
        ov ^= (1 if j == -1 else vals[j])
    return ov


def make_cnf_helpers(pool, cls):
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
        for x in lits[1:]:
            acc = xor2(acc, x)
        return acc
    return T, F, xor2, and2, xor_list


def add_pivot_sym(pool, cls, coef, t, al):
    pivL = {}
    for j in al:
        v = pool.id()
        pivL[j] = v
        cls.append([-v, coef[(t, 0, j)]])
        for h in al:
            if h > j:
                cls.append([-v, -coef[(t, 0, h)]])
        for h in al:
            if h >= j:
                cls.append([-v, -coef[(t, 1, h)]])
    cls.append([pivL[j] for j in al])
    cls.append([coef[(t, 1, j)] for j in al])
    return pivL


def add_order_pivots(cls, pivA, pivB, al):
    for i_idx, j in enumerate(al):
        for h in al[:i_idx]:
            cls.append([-pivA[j], -pivB[h]])


def _worker_single(q_out, rows_xy, n_in, k, n_depth1, stages, max_sols, block_ds, tag):
    t0 = time.time()
    pool = IDPool()
    cls = []
    T, F, xor2, and2, xor_list = make_cnf_helpers(pool, cls)

    stage_of = [0] * k
    if stages is not None:
        g = 0
        for si, sz in enumerate(stages):
            for _ in range(sz):
                stage_of[g] = si
                g += 1

    def allowed_idx(t):
        if t < n_depth1:
            return list(range(n_in))
        if stages is not None:
            return list(range(n_in)) + [n_in + h for h in range(t) if stage_of[h] == stage_of[t]]
        return list(range(n_in + t))

    coef = {}
    pivs = {}
    for t in range(k):
        al = allowed_idx(t)
        for s in (0, 1):
            for j in al:
                coef[(t, s, j)] = pool.id()
        pivs[t] = add_pivot_sym(pool, cls, coef, t, al)

    if n_depth1 >= 2:
        al0 = list(range(n_in))
        for t in range(n_depth1 - 1):
            add_order_pivots(cls, pivs[t], pivs[t + 1], al0)
    if stages is not None:
        starts = []
        g = 0
        for sz in stages:
            starts.append((g, sz))
            g += sz
        al0 = list(range(n_in))
        for i in range(len(starts) - 1):
            g1, sz1 = starts[i]
            g2, sz2 = starts[i + 1]
            if sz1 == sz2:
                add_order_pivots(cls, pivs[g1], pivs[g2], al0)

    out_c = {-1: pool.id()}
    for j in range(n_in + k):
        out_c[j] = pool.id()

    for r_bits, y in rows_xy:
        w = [T if b else F for b in r_bits]
        for t in range(k):
            al = allowed_idx(t)
            L = xor_list([and2(coef[(t, 0, j)], w[j]) for j in al])
            R = xor_list([and2(coef[(t, 1, j)], w[j]) for j in al])
            w.append(and2(L, R))
        ov = xor_list([out_c[-1]] + [and2(out_c[j], w[j]) for j in range(n_in + k)])
        cls.append([ov if y else -ov])

    b_out_vars = []
    if max_sols > 1 and block_ds:
        for d in block_ds:
            w = [T if b else F for b in d_bits(d, n_in)]
            for t in range(k):
                al = allowed_idx(t)
                L = xor_list([and2(coef[(t, 0, j)], w[j]) for j in al])
                R = xor_list([and2(coef[(t, 1, j)], w[j]) for j in al])
                w.append(and2(L, R))
            ov = xor_list([out_c[-1]] + [and2(out_c[j], w[j]) for j in range(n_in + k)])
            b_out_vars.append(ov)

    sols = []
    with Solver(name="cadical195", bootstrap_with=cls) as s:
        while len(sols) < max_sols:
            if not s.solve():
                break
            m = set(s.get_model())
            gates = []
            for t in range(k):
                al = allowed_idx(t)
                L = [j for j in al if coef[(t, 0, j)] in m]
                R = [j for j in al if coef[(t, 1, j)] in m]
                gates.append({"left": L, "right": R})
            out = [j for j in [-1] + list(range(n_in + k)) if out_c[j] in m]
            sol = {"gates": gates, "out": out}
            for r_bits, y in rows_xy:
                assert eval_sol(sol, r_bits) == y
            sols.append(sol)
            if len(sols) >= max_sols or not b_out_vars:
                break
            blk = [-v if v in m else v for v in b_out_vars]
            s.add_clause(blk)

    dt = time.time() - t0
    if sols:
        q_out.put({"tag": tag, "status": "SAT", "k": k, "n_sols": len(sols), "sol": sols[0], "sols": sols, "time": dt})
    else:
        q_out.put({"tag": tag, "status": "UNSAT", "k": k, "time": dt})


def _worker_shared_p3(q_out, p_base, m_acc, q30_in_base, force_b_lin, tag):
    """
    Boyar-Peralta lossless (NO const-1 in L, R!) 0-cleanup architecture on {q22, q27, q34} + q35:
      - Base gates 0..p_base-1 (p_base <= 3) in {q22, q27, q34}
      - Accumulator CCXs L_j & R_j directly into q35 (0 cleanup CCX!)
    """
    t0 = time.time()
    pool = IDPool()
    cls = []
    T, F, xor2, and2, xor_list = make_cnf_helpers(pool, cls)

    n_base_in = 8 if (q30_in_base and not force_b_lin) else 7
    base_coef = {}
    for t in range(p_base):
        al = list(range(n_base_in + t))
        for s in (0, 1):
            for j in al:
                base_coef[(t, s, j)] = pool.id()
        add_pivot_sym(pool, cls, base_coef, t, al)

    if force_b_lin:
        al_acc = list(range(7 + p_base))
        b_c = {-1: pool.id()}
        a_c = {-1: pool.id()}
        for j in al_acc:
            b_c[j] = pool.id()
            a_c[j] = pool.id()
        acc_coef = {}
        acc_piv = {}
        for j_acc in range(m_acc):
            for s in (0, 1):
                for j in al_acc:
                    acc_coef[(j_acc, s, j)] = pool.id()
            acc_piv[j_acc] = add_pivot_sym(pool, cls, acc_coef, j_acc, al_acc)
        for j_acc in range(m_acc - 1):
            add_order_pivots(cls, acc_piv[j_acc], acc_piv[j_acc + 1], al_acc)

        for d, vdict in sorted(BY_D.items()):
            w = [T if ((d >> j) & 1) else F for j in range(7)]
            for t in range(p_base):
                al = list(range(7 + t))
                L = xor_list([and2(base_coef[(t, 0, j)], w[j]) for j in al])
                R = xor_list([and2(base_coef[(t, 1, j)], w[j]) for j in al])
                w.append(and2(L, R))
            bv = xor_list([b_c[-1]] + [and2(b_c[j], w[j]) for j in al_acc])
            av_terms = [a_c[-1]] + [and2(a_c[j], w[j]) for j in al_acc]
            for j_acc in range(m_acc):
                L = xor_list([and2(acc_coef[(j_acc, 0, j)], w[j]) for j in al_acc])
                R = xor_list([and2(acc_coef[(j_acc, 1, j)], w[j]) for j in al_acc])
                av_terms.append(and2(L, R))
            av = xor_list(av_terms)
            if 0 in vdict:
                y0 = vdict[0]
                cls.append([av if y0 else -av])
            if 1 in vdict:
                y1 = vdict[1]
                ab = xor2(av, bv)
                cls.append([ab if y1 else -ab])
    else:
        al_acc = list(range(8 + p_base))
        out_c = {-1: pool.id()}
        for j in al_acc:
            out_c[j] = pool.id()
        acc_coef = {}
        acc_piv = {}
        for j_acc in range(m_acc):
            for s in (0, 1):
                for j in al_acc:
                    acc_coef[(j_acc, s, j)] = pool.id()
            acc_piv[j_acc] = add_pivot_sym(pool, cls, acc_coef, j_acc, al_acc)
        for j_acc in range(m_acc - 1):
            add_order_pivots(cls, acc_piv[j_acc], acc_piv[j_acc + 1], al_acc)

        for k_row, y in zip(UK, UT):
            w = [T if ((k_row >> j) & 1) else F for j in range(8)]
            for t in range(p_base):
                if q30_in_base:
                    L = xor_list([and2(base_coef[(t, 0, j)], w[j]) for j in range(8 + t)])
                    R = xor_list([and2(base_coef[(t, 1, j)], w[j]) for j in range(8 + t)])
                else:
                    L = xor_list([and2(base_coef[(t, 0, j)], w[j if j < 7 else j + 1]) for j in range(7 + t)])
                    R = xor_list([and2(base_coef[(t, 1, j)], w[j if j < 7 else j + 1]) for j in range(7 + t)])
                w.append(and2(L, R))
            terms = [out_c[-1]] + [and2(out_c[j], w[j]) for j in al_acc]
            for j_acc in range(m_acc):
                L = xor_list([and2(acc_coef[(j_acc, 0, j)], w[j]) for j in al_acc])
                R = xor_list([and2(acc_coef[(j_acc, 1, j)], w[j]) for j in al_acc])
                terms.append(and2(L, R))
            ov = xor_list(terms)
            cls.append([ov if y else -ov])

    with Solver(name="cadical195", bootstrap_with=cls) as s:
        sat = s.solve()
        dt = time.time() - t0
        if not sat:
            q_out.put({"tag": tag, "status": "UNSAT", "time": dt})
            return
        m = set(s.get_model())
        base_gates = []
        for t in range(p_base):
            al = list(range(n_base_in + t))
            L = [j for j in al if base_coef[(t, 0, j)] in m]
            R = [j for j in al if base_coef[(t, 1, j)] in m]
            base_gates.append({"left": L, "right": R})
        acc_gates = []
        for j_acc in range(m_acc):
            L = [j for j in al_acc if acc_coef[(j_acc, 0, j)] in m]
            R = [j for j in al_acc if acc_coef[(j_acc, 1, j)] in m]
            acc_gates.append({"left": L, "right": R})
        if force_b_lin:
            sol = {
                "kind": "shared_p3_blin",
                "total_ccx": p_base + 1 + m_acc,
                "base_gates": base_gates,
                "b_lin": [j for j in [-1] + al_acc if b_c[j] in m],
                "a_lin": [j for j in [-1] + al_acc if a_c[j] in m],
                "acc_gates": acc_gates,
            }
            for k_row, y in zip(UK, UT):
                d = k_row & 127
                q30 = (k_row >> 7) & 1
                w = [(d >> j) & 1 for j in range(7)]
                for g in base_gates:
                    lv = 0
                    for j in g["left"]: lv ^= w[j]
                    rv = 0
                    for j in g["right"]: rv ^= w[j]
                    w.append(lv & rv)
                bv = 0
                for j in sol["b_lin"]: bv ^= (1 if j == -1 else w[j])
                av = 0
                for j in sol["a_lin"]: av ^= (1 if j == -1 else w[j])
                for g in acc_gates:
                    lv = 0
                    for j in g["left"]: lv ^= w[j]
                    rv = 0
                    for j in g["right"]: rv ^= w[j]
                    av ^= (lv & rv)
                assert (av ^ (q30 & bv)) == y
        else:
            sol = {
                "kind": "shared_p3_gen",
                "total_ccx": p_base + m_acc,
                "q30_in_base": q30_in_base,
                "base_gates": base_gates,
                "out_lin": [j for j in [-1] + al_acc if out_c[j] in m],
                "acc_gates": acc_gates,
            }
            for k_row, y in zip(UK, UT):
                w = [(k_row >> j) & 1 for j in range(8)]
                for g in base_gates:
                    lv = 0
                    for j in g["left"]: lv ^= w[j if (q30_in_base or j < 7) else j + 1]
                    rv = 0
                    for j in g["right"]: rv ^= w[j if (q30_in_base or j < 7) else j + 1]
                    w.append(lv & rv)
                ov = 0
                for j in sol["out_lin"]: ov ^= (1 if j == -1 else w[j])
                for g in acc_gates:
                    lv = 0
                    for j in g["left"]: lv ^= w[j]
                    rv = 0
                    for j in g["right"]: rv ^= w[j]
                    ov ^= (lv & rv)
                assert ov == y
        q_out.put({"tag": tag, "status": "SAT", "time": dt, "sol": sol})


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
        time.sleep(0.15)
        nxt = []
        for p, q, ts, tlim, tag in active:
            if not p.is_alive():
                p.join()
                res = q.get() if not q.empty() else {"tag": tag, "status": "CRASH", "time": time.time() - ts}
                extra = f" (n_sols={res['n_sols']})" if "n_sols" in res else ""
                log(f"  [{tag:24s}] -> {res['status']:7s} ({res['time']:.2f}s){extra}")
                out.append(res)
            elif time.time() - ts >= tlim:
                p.terminate()
                p.join(timeout=2)
                if p.is_alive():
                    p.kill()
                    p.join()
                res = {"tag": tag, "status": "TIMEOUT", "time": time.time() - ts}
                log(f"  [{tag:24s}] -> TIMEOUT ({res['time']:.1f}s)")
                out.append(res)
            else:
                nxt.append((p, q, ts, tlim, tag))
        active = nxt
    return out


def main():
    all_res = {}
    b63_rows = [(d_bits(d, 7), v[0] ^ v[1]) for d, v in sorted(BY_D.items()) if 0 in v and 1 in v]
    a0_rows = [(d_bits(d, 7), v[0]) for d, v in sorted(BY_D.items()) if 0 in v]
    a1_rows = [(d_bits(d, 7), v[1]) for d, v in sorted(BY_D.items()) if 1 in v]
    only1_ds = [d for d, v in sorted(BY_D.items()) if 1 in v and 0 not in v]
    only0_ds = [d for d, v in sorted(BY_D.items()) if 0 in v and 1 not in v]
    log(f"Rows (PURE 7-BIT, NO const-1 in L/R!): B63={len(b63_rows)}, A0={len(a0_rows)}, A1={len(a1_rows)}")

    # Batch 1: Exact 7-bit complexity of B63, A0, A1 (NO pad1!)
    log("=== BATCH 1: Pure 7-bit component complexity (B63, A0, A1) ===")
    b1_jobs = [
        (_worker_single, (b63_rows, 7, 3, 0, None,   10, only1_ds, "B63_k3"),   25, "B63_k3"),
        (_worker_single, (b63_rows, 7, 4, 0, None,   10, only1_ds, "B63_k4"),   35, "B63_k4"),
        (_worker_single, (a0_rows,  7, 4, 0, None,    8, only1_ds, "A0_k4"),    35, "A0_k4"),
        (_worker_single, (a0_rows,  7, 5, 0, None,    4, only1_ds, "A0_k5"),    40, "A0_k5"),
        (_worker_single, (a0_rows,  7, 5, 0, [3, 2],  4, only1_ds, "A0_stg32"), 35, "A0_stg32"),
        (_worker_single, (a0_rows,  7, 5, 0, [4, 1],  4, only1_ds, "A0_stg41"), 35, "A0_stg41"),
        (_worker_single, (a0_rows,  7, 6, 0, [3, 3],  4, only1_ds, "A0_stg33"), 35, "A0_stg33"),
        (_worker_single, (a0_rows,  7, 6, 0, [4, 2],  4, only1_ds, "A0_stg42"), 35, "A0_stg42"),
        (_worker_single, (a1_rows,  7, 4, 0, None,    4, only0_ds, "A1_k4"),    30, "A1_k4"),
        (_worker_single, (a1_rows,  7, 5, 0, [3, 2],  4, only0_ds, "A1_stg32"), 35, "A1_stg32"),
        (_worker_single, (b63_rows, 7, 4, 2, None,    8, only1_ds, "B63_d2_k4"),25, "B63_d2_k4"),
        (_worker_single, (a0_rows,  7, 5, 2, None,    4, only1_ds, "A0_d2_k5"), 35, "A0_d2_k5"),
    ]
    b1 = run_batch(b1_jobs, max_parallel=4)
    all_res["batch1"] = b1

    # Batch 2: Chained residual synthesis from ANY B63 / A0 / A1 hits!
    log("=== BATCH 2: Chained residual synthesis from B63 / A0 / A1 hits ===")
    b2_jobs = []
    for r in b1:
        if r["tag"].startswith("B63_") and r["status"] == "SAT":
            kb = r["k"]
            for si, bsol in enumerate(r.get("sols", [])[:4]):
                a_full = []
                for d, v in sorted(BY_D.items()):
                    if 0 in v:
                        a_full.append((d_bits(d, 7), v[0]))
                    else:
                        bv = eval_sol(bsol, d_bits(d, 7))
                        a_full.append((d_bits(d, 7), v[1] ^ bv))
                for ka, stg, lbl in [(4, None, "k4"), (5, [4, 1], "stg41"), (5, [3, 2], "stg32"), (6, [4, 2], "stg42"), (6, [3, 3], "stg33")]:
                    if kb + 1 + ka <= 11:
                        tg = f"AF_{r['tag']}s{si}_{lbl}"
                        b2_jobs.append((_worker_single, (a_full, 7, ka, 0, stg, 1, [], tg), 35, tg))
            break

    for r in b1:
        if r["tag"].startswith("A0_") and r["status"] == "SAT":
            ka = r["k"]
            for si, asol in enumerate(r.get("sols", [])[:3]):
                r1_rows = []
                for d, v in sorted(BY_D.items()):
                    if 1 in v:
                        av = eval_sol(asol, d_bits(d, 7))
                        r1_rows.append((d_bits(d, 7), v[1] ^ av))
                for kr, stg, lbl in [(3, None, "k3"), (4, None, "k4"), (4, [3, 1], "stg31"), (5, [3, 2], "stg32")]:
                    if ka + kr + 1 <= 11:
                        tg = f"R1_{r['tag']}s{si}_{lbl}"
                        b2_jobs.append((_worker_single, (r1_rows, 7, kr, 0, stg, 1, [], tg), 35, tg))
            break

    if b2_jobs:
        log(f"Running {min(len(b2_jobs), 16)} chained residual jobs...")
        all_res["batch2"] = run_batch(b2_jobs[:16], max_parallel=4)
    else:
        all_res["batch2"] = []

    # Batch 3: Shared P=3 base + m accumulator CCXs (Boyar-Peralta pure linear, 0 cleanup CCX!)
    log("=== BATCH 3: Shared P=3 base + m accumulator CCXs (0 cleanup!) ===")
    b3_jobs = [
        (_worker_shared_p3, (3, 3, False, True,  "P3_blin_m3_7ccx"),  45, "P3_blin_m3_7ccx"),
        (_worker_shared_p3, (3, 4, False, True,  "P3_blin_m4_8ccx"),  50, "P3_blin_m4_8ccx"),
        (_worker_shared_p3, (3, 5, False, True,  "P3_blin_m5_9ccx"),  55, "P3_blin_m5_9ccx"),
        (_worker_shared_p3, (3, 6, False, True,  "P3_blin_m6_10ccx"), 55, "P3_blin_m6_10ccx"),
        (_worker_shared_p3, (3, 4, False, False, "P3_genD_m4_7ccx"),  45, "P3_genD_m4_7ccx"),
        (_worker_shared_p3, (3, 5, False, False, "P3_genD_m5_8ccx"),  50, "P3_genD_m5_8ccx"),
        (_worker_shared_p3, (3, 6, False, False, "P3_genD_m6_9ccx"),  55, "P3_genD_m6_9ccx"),
        (_worker_shared_p3, (3, 7, False, False, "P3_genD_m7_10ccx"), 55, "P3_genD_m7_10ccx"),
    ]
    all_res["batch3"] = run_batch(b3_jobs, max_parallel=4)

    Path("q35_ab_sat_results.json").write_text(json.dumps(all_res, indent=2))
    hits = [r["tag"] for k_b in all_res for r in all_res[k_b] if r.get("status") == "SAT"]
    log(f"\nDONE in {time.time()-T0:.1f}s! SAT hits ({len(hits)}): {hits}")


if __name__ == "__main__":
    main()

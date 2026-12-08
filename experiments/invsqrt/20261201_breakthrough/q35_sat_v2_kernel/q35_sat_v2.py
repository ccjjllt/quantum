#!/usr/bin/env python3
"""
q35_sat_v2.py — Hard-Timeout Parallel Exact SAT Synthesis for q35_at_20559
(8 inputs [q15,q16,q17,q18,q19,q20,q21,q30], 191 care patterns).

Fixes pysat threading.Timer hang by isolating EVERY SAT call in its own OS
multiprocessing.Process with hard terminate()+kill() timeout!
Pure mathematical Boolean synthesis (zero competition data attached).
"""
import json
import multiprocessing as mp
import os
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


def _sat_worker(q_out, rows_xy, n_in, k, stages, solver_name, tag, allow_const_in_gates=False):
    t0 = time.time()
    pool = IDPool()
    cls = []
    T = pool.id("T")
    cls.append([T])
    F = -T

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

    stage_of = [0] * k
    if stages is not None:
        assert sum(stages) == k
        g = 0
        for si, sz in enumerate(stages):
            for _ in range(sz):
                stage_of[g] = si
                g += 1

    def allowed_idx(t):
        if stages is None:
            return list(range(n_in + t))
        return list(range(n_in)) + [n_in + h for h in range(t) if stage_of[h] == stage_of[t]]

    coef = {}
    for t in range(k):
        al = allowed_idx(t)
        for side in "LR":
            for j in al:
                coef[(t, side, j)] = pool.id(("c", t, side, j))
    cO = [pool.id(("o", j)) for j in range(1 + n_in + k)]

    # Reduced-echelon symmetry breaking for each gate (L, R)
    for t in range(k):
        al = allowed_idx(t)
        piv = {}
        for side in "LR":
            seen = None
            for j in al:
                x = coef[(t, side, j)]
                p = pool.id(("p", t, side, j))
                if seen is None:
                    cls.extend([[-p, x], [p, -x]])
                else:
                    cls.extend([[-p, x], [-p, -seen], [p, -x, seen]])
                ns = pool.id(("s", t, side, j))
                if seen is None:
                    cls.extend([[-ns, x], [ns, -x]])
                else:
                    cls.extend([[-ns, seen, x], [ns, -seen], [ns, -x]])
                seen = ns
                piv[(side, j)] = p
            cls.append([seen])
        sL = None
        for j in al:
            pl, pr = piv[("L", j)], piv[("R", j)]
            if sL is None:
                cls.append([-pr])
            else:
                cls.append([-pr, sL])
            cls.append([-pl, -coef[(t, "R", j)]])
            cls.append([-pr, -coef[(t, "L", j)]])
            ns = pool.id(("sl", t, j))
            if sL is None:
                cls.extend([[-ns, pl], [ns, -pl]])
            else:
                cls.extend([[-ns, sL, pl], [ns, -sL], [ns, -pl]])
            sL = ns

    for in_bits, y in rows_xy:
        gvars = []
        for t in range(k):
            al = allowed_idx(t)
            lt, rt = [], []
            for j in al:
                if j < n_in:
                    if in_bits[j]:
                        lt.append(coef[(t, "L", j)])
                        rt.append(coef[(t, "R", j)])
                else:
                    gv = gvars[j - n_in]
                    lt.append(and2(gv, coef[(t, "L", j)]))
                    rt.append(and2(gv, coef[(t, "R", j)]))
            gvars.append(and2(xor_list(lt), xor_list(rt)))
        ot = [cO[0]]
        for j in range(n_in):
            if in_bits[j]:
                ot.append(cO[1 + j])
        for t in range(k):
            ot.append(and2(gvars[t], cO[1 + n_in + t]))
        ov = xor_list(ot)
        cls.append([ov] if y else [-ov])

    s = Solver(name=solver_name, bootstrap_with=cls)
    sat = s.solve()
    el = time.time() - t0
    if sat is True:
        mod = set(s.get_model())
        gates = []
        for t in range(k):
            al = allowed_idx(t)
            L = [j for j in al if coef[(t, "L", j)] in mod]
            R = [j for j in al if coef[(t, "R", j)] in mod]
            gates.append({"left": L, "right": R})
        out = [j - 1 for j in range(1 + n_in + k) if cO[j] in mod]
        # Self-verify
        errs = 0
        for in_bits, y in rows_xy:
            vals = list(in_bits)
            for g in gates:
                lv = 0
                for j in g["left"]: lv ^= vals[j]
                rv = 0
                for j in g["right"]: rv ^= vals[j]
                vals.append(lv & rv)
            ov = 0
            for j in out:
                ov ^= (1 if j == -1 else vals[j])
            if ov != y: errs += 1
        assert errs == 0
        s.delete()
        q_out.put({"tag": tag, "status": "SAT", "k": k, "stages": stages, "solver": solver_name,
                   "time": el, "gates": gates, "out": out, "n_rows": len(rows_xy)})
    else:
        s.delete()
        q_out.put({"tag": tag, "status": "UNSAT", "k": k, "stages": stages, "solver": solver_name,
                   "time": el, "n_rows": len(rows_xy)})


def run_batch(jobs, max_workers=4):
    """Run list of (rows_xy, n_in, k, stages, solver, timeout_s, tag) with hard OS-level timeouts."""
    pending = list(jobs)
    active = []  # list of (proc, q_out, start_t, timeout_s, meta)
    results = []
    while pending or active:
        while pending and len(active) < max_workers:
            rows_xy, n_in, k, stages, solver_name, timeout_s, tag = pending.pop(0)
            q_out = mp.Queue()
            p = mp.Process(target=_sat_worker, args=(q_out, rows_xy, n_in, k, stages, solver_name, tag))
            p.start()
            active.append((p, q_out, time.time(), timeout_s, (k, stages, solver_name, tag, len(rows_xy))))
        still = []
        now = time.time()
        for p, q_out, st, to, meta in active:
            k, stages, solver_name, tag, nr = meta
            if not p.is_alive():
                p.join()
                if not q_out.empty():
                    res = q_out.get()
                else:
                    res = {"tag": tag, "status": "ERROR", "k": k, "stages": stages, "solver": solver_name,
                           "time": now - st, "n_rows": nr}
                results.append(res)
                log(f"  [{res['tag']:18s}] ({res['solver']:10s}) k={res['k']} stg={res['stages']} -> {res['status']:7s} ({res['time']:.2f}s)")
                if res["status"] == "SAT":
                    log(f"      >>> SAT!! gates={res['gates']} out={res['out']}")
            elif now - st >= to:
                p.terminate()
                p.join(2.0)
                if p.is_alive():
                    p.kill()
                    p.join()
                res = {"tag": tag, "status": "TIMEOUT", "k": k, "stages": stages, "solver": solver_name,
                       "time": now - st, "n_rows": nr}
                results.append(res)
                log(f"  [{res['tag']:18s}] ({res['solver']:10s}) k={res['k']} stg={res['stages']} -> TIMEOUT ({res['time']:.1f}s)")
            else:
                still.append((p, q_out, st, to, meta))
        active = still
        if active:
            time.sleep(0.25)
    return results


def eval_sol(sol, in_bits):
    vals = list(in_bits)
    for g in sol["gates"]:
        lv = 0
        for j in g["left"]: lv ^= vals[j]
        rv = 0
        for j in g["right"]: rv ^= vals[j]
        vals.append(lv & rv)
    ov = 0
    for j in sol["out"]:
        ov ^= (1 if j == -1 else vals[j])
    return ov


def main():
    full_rows = [(tuple((pat >> j) & 1 for j in range(8)), y) for pat, y in zip(UK, UT)]
    log(f"Loaded q35_at_20559: {len(full_rows)} care rows, 8 inputs {SUP}")

    # =========================================================================
    # PHASE 1: Parallel Quarters, q21-Halves, q30-Halves, and q30-DIFF!
    # =========================================================================
    log("\n=== PHASE 1A: Quarters (b6,b5) & Halves (b6 / q30) & DIFF ===")
    p1_jobs = []
    # Quarters (6 inputs: b0..b4, b7)
    for qid in range(4):
        b6, b5 = (qid >> 1) & 1, qid & 1
        sub = [(tuple((pat >> j) & 1 for j in (0, 1, 2, 3, 4, 7)), y)
               for pat, y in zip(UK, UT) if ((pat >> 6) & 1) == b6 and ((pat >> 5) & 1) == b5]
        for k in (2, 3, 4):
            p1_jobs.append((sub, 6, k, None, "cadical195", 10.0, f"Q{b6}{b5}_k{k}"))
    # q21 Halves (7 inputs: b0..b5, b7)
    for b6 in (0, 1):
        sub = [(tuple((pat >> j) & 1 for j in (0, 1, 2, 3, 4, 5, 7)), y)
               for pat, y in zip(UK, UT) if ((pat >> 6) & 1) == b6]
        for k in (3, 4, 5):
            p1_jobs.append((sub, 7, k, None, "cadical195", 15.0, f"H{b6}_k{k}"))
    # q30 Halves (7 inputs: b0..b6) + DIFF (63 overlapping rows!)
    t0 = {p: y for p, y in zip(UK, UT) if p < 128}
    t1 = {p - 128: y for p, y in zip(UK, UT) if p >= 128}
    s0_rows = [(tuple((v >> j) & 1 for j in range(7)), y) for v, y in sorted(t0.items())]
    s1_rows = [(tuple((v >> j) & 1 for j in range(7)), y) for v, y in sorted(t1.items())]
    diff_rows = [(tuple((v >> j) & 1 for j in range(7)), t0[v] ^ t1[v]) for v in sorted(set(t0) & set(t1))]
    for name, sub in [("S0", s0_rows), ("S1", s1_rows), ("DIFF", diff_rows)]:
        for k in (2, 3, 4, 5):
            p1_jobs.append((sub, 7, k, None, "cadical195", 15.0, f"{name}_k{k}"))

    p1_res = run_batch(p1_jobs, max_workers=4)

    # Check if S0 or H0 solved -> immediately solve exact residual on the other half!!
    best_by_prefix = {}
    for r in p1_res:
        if r["status"] == "SAT":
            pref = r["tag"].split("_k")[0]
            if pref not in best_by_prefix or r["k"] < best_by_prefix[pref]["k"]:
                best_by_prefix[pref] = r

    log(f"\nPhase 1A solved prefixes: { {k: v['k'] for k, v in best_by_prefix.items()} }")

    p1b_jobs = []
    if "S0" in best_by_prefix:
        s0_sol = best_by_prefix["S0"]
        resid_s1 = [(in_b, y ^ eval_sol(s0_sol, in_b)) for in_b, y in s1_rows]
        for k in (2, 3, 4, 5):
            p1b_jobs.append((resid_s1, 7, k, None, "cadical195", 20.0, f"RESID_S0_k{k}"))
    if "S1" in best_by_prefix:
        s1_sol = best_by_prefix["S1"]
        resid_s0 = [(in_b, y ^ eval_sol(s1_sol, in_b)) for in_b, y in s0_rows]
        for k in (2, 3, 4, 5):
            p1b_jobs.append((resid_s0, 7, k, None, "cadical195", 20.0, f"RESID_S1_k{k}"))
    if "H0" in best_by_prefix:
        h0_sol = best_by_prefix["H0"]
        h1_sub = [(tuple((pat >> j) & 1 for j in (0, 1, 2, 3, 4, 5, 7)), y)
                  for pat, y in zip(UK, UT) if ((pat >> 6) & 1) == 1]
        resid_h1 = [(in_b, y ^ eval_sol(h0_sol, in_b)) for in_b, y in h1_sub]
        for k in (2, 3, 4, 5):
            p1b_jobs.append((resid_h1, 7, k, None, "cadical195", 20.0, f"RESID_H0_k{k}"))
    if "H1" in best_by_prefix:
        h1_sol = best_by_prefix["H1"]
        h0_sub = [(tuple((pat >> j) & 1 for j in (0, 1, 2, 3, 4, 5, 7)), y)
                  for pat, y in zip(UK, UT) if ((pat >> 6) & 1) == 0]
        resid_h0 = [(in_b, y ^ eval_sol(h1_sol, in_b)) for in_b, y in h0_sub]
        for k in (2, 3, 4, 5):
            p1b_jobs.append((resid_h0, 7, k, None, "cadical195", 20.0, f"RESID_H1_k{k}"))

    p1b_res = []
    if p1b_jobs:
        log(f"\n=== PHASE 1B: Exact Half-Residuals ({len(p1b_jobs)} jobs) ===")
        p1b_res = run_batch(p1b_jobs, max_workers=4)

    # =========================================================================
    # PHASE 2: FULL 191-ROW EXACT SAT (Unstaged & 0-Cleanup Staged, CaDiCaL + Glucose42!)
    # =========================================================================
    log("\n=== PHASE 2: Full 191-row Parallel SAT (CaDiCaL-195 + Glucose42, Hard Timeouts!) ===")
    p2_jobs = [
        (full_rows, 8, 6, [3, 3],     "cadical195", 35.0, "STG_3_3_cad"),
        (full_rows, 8, 7, [4, 3],     "cadical195", 45.0, "STG_4_3_cad"),
        (full_rows, 8, 8, [4, 4],     "cadical195", 50.0, "STG_4_4_cad"),
        (full_rows, 8, 9, [3, 3, 3],  "cadical195", 50.0, "STG_3_3_3_cad"),
        (full_rows, 8, 6, None,       "cadical195", 45.0, "FULL_k6_cad"),
        (full_rows, 8, 7, None,       "cadical195", 50.0, "FULL_k7_cad"),
        (full_rows, 8, 8, None,       "cadical195", 50.0, "FULL_k8_cad"),
        (full_rows, 8, 9, [4, 4, 1],  "cadical195", 50.0, "STG_4_4_1_cad"),
        (full_rows, 8, 8, [4, 4],     "glucose42",  50.0, "STG_4_4_glu"),
        (full_rows, 8, 7, None,       "glucose42",  50.0, "FULL_k7_glu"),
        (full_rows, 8, 9, [4, 3, 2],  "cadical195", 50.0, "STG_4_3_2_cad"),
        (full_rows, 8, 10, [4, 4, 2], "cadical195", 45.0, "STG_4_4_2_cad"),
    ]
    p2_res = run_batch(p2_jobs, max_workers=4)

    out_data = {
        "support": SUP,
        "phase1a": p1_res,
        "phase1b": p1b_res,
        "phase2": p2_res,
    }
    Path("q35_sat_v2_results.json").write_text(json.dumps(out_data, indent=2))
    full_sats = [r for r in p2_res if r["status"] == "SAT"]
    log(f"\nDONE! Total elapsed {time.time()-T0:.1f}s. Full-191 SAT hits: {len(full_sats)}")
    for r in full_sats:
        log(f"  HIT: {r['tag']} k={r['k']} stages={r['stages']} ({r['time']:.2f}s)")


if __name__ == "__main__":
    main()

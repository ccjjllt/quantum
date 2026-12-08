#!/usr/bin/env python3
"""
q35_sat.py — Exact Minimum-AND SAT Synthesis (CaDiCaL-195 + Reduced-Echelon Symmetry Breaking)
for q35_at_20559 (8 inputs [q15,q16,q17,q18,q19,q20,q21,q30], 191 care patterns)!

Pure mathematical Boolean synthesis (zero competition data attached).
Retiring q35 across [12133..20559) saves -11.750 GROSS Toffolis/shot (-423.0 cost!).
Any exact q35 circuit costing <= 9.0 expected T/shot gives a MASSIVE -2.75..-7.75 T/shot (-99..-279 cost!!) win!
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

T0 = time.time()
def log(msg):
    print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

# Install python-sat (CaDiCaL 1.9.5)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
from pysat.formula import IDPool
from pysat.solvers import Solver

SUP = [15, 16, 17, 18, 19, 20, 21, 30]
UK = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 25, 26, 28, 29, 31, 32, 34, 35, 37, 38, 39, 40, 41, 42, 44, 45, 46, 48, 49, 50, 52, 53, 54, 56, 57, 58, 60, 61, 62, 64, 65, 66, 67, 69, 70, 71, 74, 75, 76, 79, 80, 81, 82, 84, 85, 86, 87, 90, 91, 92, 93, 96, 97, 98, 99, 102, 103, 104, 105, 106, 109, 110, 111, 112, 116, 117, 118, 119, 120, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 167, 168, 170, 171, 172, 174, 175, 176, 178, 179, 180, 182, 183, 184, 186, 187, 188, 190, 191, 192, 195, 196, 197, 199, 200, 201, 202, 204, 205, 206, 207, 210, 211, 212, 215, 216, 217, 218, 221, 222, 223, 224, 227, 228, 229, 230, 234, 235, 236, 237, 240, 241, 242, 243, 244, 248, 249, 250, 251, 252]
UT = [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]


def solve_sat(rows_xy, n_in, k, stages=None, solver_name="cadical195", timeout_s=120.0, tag=""):
    """Exact minimum-AND SAT with ThemBones reduced-echelon symmetry breaking!
    rows_xy: list of (in_bits_tuple, y_bit)
    stages: optional list of stage sizes summing to k, e.g. [4, 4] or [3, 3] where gates in stage s
            can ONLY read inputs + earlier gates in the SAME stage s (so each stage uses <= stage_size - 1
            clean ancillas and XORs its final gate directly into target -> 0 EXTRA CLEANUP TOFFOLIS!!)!
    """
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

    # Determine allowed earlier gate indices for each gate t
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
        else:
            # Inputs 0..n_in-1 + earlier gates in SAME stage!
            return list(range(n_in)) + [n_in + h for h in range(t) if stage_of[h] == stage_of[t]]

    coef = {}
    for t in range(k):
        al = allowed_idx(t)
        for side in "LR":
            for j in al:
                coef[(t, side, j)] = pool.id(("c", t, side, j))
    # Output coefficients: const (0), inputs (1..n_in), gates (n_in+1..n_in+k)
    cO = [pool.id(("o", j)) for j in range(1 + n_in + k)]

    # Symmetry breaking: reduced echelon form for each gate (L, R)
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
            cls.append([seen])  # non-zero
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

    # Notice: for staged circuits, every gate except the LAST gate of each stage is internal,
    # and ONLY the final gate of a stage needs to appear in cO? Wait: actually ANY gate in a stage
    # can also be XORed into q35 BEFORE it is HMR-erased (0 extra CCX!!), so ALL gates can appear in cO!!
    # So cO is unrestricted over all k gates!

    # Encode all care rows
    for r, (in_bits, y) in enumerate(rows_xy):
        gvars = []
        for t in range(k):
            al = allowed_idx(t)
            lt = []
            rt = []
            for j in al:
                if j < n_in:
                    if in_bits[j]:
                        lt.append(coef[(t, "L", j)])
                        rt.append(coef[(t, "R", j)])
                else:
                    gv_prev = gvars[j - n_in]
                    lt.append(and2(gv_prev, coef[(t, "L", j)]))
                    rt.append(and2(gv_prev, coef[(t, "R", j)]))
            lv = xor_list(lt)
            rv = xor_list(rt)
            gvars.append(and2(lv, rv))
        # Output
        ot = [cO[0]]
        for j in range(n_in):
            if in_bits[j]:
                ot.append(cO[1 + j])
        for t in range(k):
            ot.append(and2(gvars[t], cO[1 + n_in + t]))
        ov = xor_list(ot)
        cls.append([ov] if y else [-ov])

    # Solve with timeout via interrupt thread
    import threading
    s = Solver(name=solver_name, bootstrap_with=cls)
    timer = threading.Timer(timeout_s, lambda: s.interrupt())
    timer.start()
    try:
        sat = s.solve_limited(expect_interrupt=True)
    finally:
        timer.cancel()
    el = time.time() - t0
    if sat is True:
        mod = set(s.get_model())
        gates = []
        for t in range(k):
            al = allowed_idx(t)
            L = [j for j in al if coef[(t, "L", j)] in mod]
            R = [j for j in al if coef[(t, "R", j)] in mod]
            gates.append({"left": L, "right": R})
        out = [j - 1 for j in range(1 + n_in + k) if cO[j] in mod] # -1=const, 0..n_in-1=in, n_in..=gate
        # Verify!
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
        return {"tag": tag, "status": "SAT", "k": k, "stages": stages, "time": el,
                "gates": gates, "out": out, "n_rows": len(rows_xy)}
    else:
        st_name = "UNSAT" if sat is False else "TIMEOUT"
        s.delete()
        return {"tag": tag, "status": st_name, "k": k, "stages": stages, "time": el, "n_rows": len(rows_xy)}


def main():
    full_rows = [(tuple((pat >> j) & 1 for j in range(8)), y) for pat, y in zip(UK, UT)]
    log(f"Loaded q35_at_20559: {len(full_rows)} care rows, 8 inputs {SUP}")

    # =========================================================================
    # PHASE 1: Quarter & Half exact complexity (fast 1-15s diagnostic + guaranteed upper bound!)
    # =========================================================================
    log("\n=== PHASE 1: Quarter (b6,b5) & Half (b6) Exact SAT Complexity ===")
    # Quarters: fix bits 6 and 5, leaving 6 inputs [0,1,2,3,4,7]
    q_sols = {}
    for qid in range(4):
        b6, b5 = (qid >> 1) & 1, qid & 1
        sub = [(tuple((pat >> j) & 1 for j in (0, 1, 2, 3, 4, 7)), y)
               for pat, y in zip(UK, UT) if ((pat >> 6) & 1) == b6 and ((pat >> 5) & 1) == b5]
        for k in range(1, 6):
            res = solve_sat(sub, 6, k, timeout_s=15.0, tag=f"Q{b6}{b5}_k{k}")
            log(f"  Q{b6}{b5} ({len(sub)} rows) k={k}: {res['status']} ({res['time']:.2f}s)")
            if res["status"] == "SAT":
                q_sols[f"Q{b6}{b5}"] = res
                break

    # Halves: fix bit 6, leaving 7 inputs [0,1,2,3,4,5,7]
    h_sols = {}
    for b6 in (0, 1):
        sub = [(tuple((pat >> j) & 1 for j in (0, 1, 2, 3, 4, 5, 7)), y)
               for pat, y in zip(UK, UT) if ((pat >> 6) & 1) == b6]
        for k in range(2, 7):
            res = solve_sat(sub, 7, k, timeout_s=25.0, tag=f"H{b6}_k{k}")
            log(f"  H{b6} ({len(sub)} rows) k={k}: {res['status']} ({res['time']:.2f}s)")
            if res["status"] == "SAT":
                h_sols[f"H{b6}"] = res
                break

    # =========================================================================
    # PHASE 2: FULL 191-ROW EXACT SAT IN PARALLEL (4 CORES!)
    #   Test BOTH unstaged (k=4,5,6,7,8) AND 0-cleanup STAGED ([4,4]=8, [4,3]=7, [3,3]=6, [4,4,1]=9, [3,3,3]=9)!
    # =========================================================================
    log("\n=== PHASE 2: Full 191-row Parallel CaDiCaL-195 SAT (Unstaged + 0-Cleanup Staged!) ===")
    jobs = [
        # (k, stages, timeout, tag)
        (6, None,    120.0, "FULL_k6"),
        (7, None,    150.0, "FULL_k7"),
        (7, [4, 3],  150.0, "STAGED_4_3"),
        (8, [4, 4],  150.0, "STAGED_4_4"),
        (5, None,    120.0, "FULL_k5"),
        (6, [3, 3],  120.0, "STAGED_3_3"),
        (8, None,    150.0, "FULL_k8"),
        (9, [3, 3, 3], 120.0, "STAGED_3_3_3"),
        (9, [4, 4, 1], 120.0, "STAGED_4_4_1"),
        (10, [4, 4, 2], 90.0, "STAGED_4_4_2"),
    ]
    full_sols = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(solve_sat, full_rows, 8, k, stg, "cadical195", to, tag): (k, stg, tag)
                for (k, stg, to, tag) in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            log(f"  [{res['tag']:14s}] k={res['k']} stages={res['stages']}: {res['status']} ({res['time']:.1f}s)")
            if res["status"] == "SAT":
                full_sols.append(res)
                log(f"    >>> EXACT FULL SOLUTION FOUND!! {res['tag']} k={res['k']} stages={res['stages']}!!")
                log(f"    gates={res['gates']}")
                log(f"    out={res['out']}")

    full_sols.sort(key=lambda x: x["k"])
    Path("q35_sat_results.json").write_text(json.dumps({
        "support": SUP, "quarters": q_sols, "halves": h_sols, "full_solutions": full_sols
    }, indent=2))
    log(f"\nDONE! Found {len(full_sols)} exact full-191-row solutions (best k={full_sols[0]['k'] if full_sols else 'NONE'})!")


if __name__ == "__main__":
    main()

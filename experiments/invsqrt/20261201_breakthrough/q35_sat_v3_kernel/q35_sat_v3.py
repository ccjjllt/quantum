#!/usr/bin/env python3
"""
q35_sat_v3.py — Targeted Structural SAT Synthesis for q35_at_20559
(8 inputs [q15..q21, q30], 191 care patterns).

Exploits the Phase 1 breakthrough from q35_sat_v2:
  Q11 = 2 CCX (0.02s), Q10 = 2 CCX (0.02s), H1 = 4 CCX (9.70s), Q01 = 3 CCX (0.33s)!
Tests 4 structured decompositions in parallel with hard OS-level timeouts:
  1. Octants O000/O001 + Quarter Q00 + fixed-H1_k4 residuals (R01, R00, RESID_H1)
  2. Joint b6-split: f = A(b0..b5,b7) ^ (~b6 & B(b0..b5,b7))  [8..10 CCX, 0 cleanup!]
  3. T34 (v>=32, 134 rows) + (~b6 & ~b5 & R00)                [8..10 CCX, 0 cleanup!]
  4. H0 (v<64, 106 rows) + (b6 & R_H1)                        [8..10 CCX, 0 cleanup!]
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

# Known H1_k4 from v2 (inputs: (b0,b1,b2,b3,b4,b5,b7))
H1_K4_KNOWN = {
    "gates": [
        {"left": [1, 5, 6], "right": [3, 6]},
        {"left": [2, 5, 6, 7], "right": [4, 5, 6, 7]},
        {"left": [1, 7], "right": [4, 5, 8]},
        {"left": [5], "right": [7, 8, 9]},
    ],
    "out": [-1, 2, 3, 4, 5, 6, 7, 10],
}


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


def _add_circuit_vars(pool, cls, n_in, k, stages, prefix):
    """Build coefficient vars + reduced-echelon symmetry breaking for one k-gate subcircuit."""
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
                coef[(t, side, j)] = pool.id((prefix, "c", t, side, j))
    cO = [pool.id((prefix, "o", j)) for j in range(1 + n_in + k)]

    for t in range(k):
        al = allowed_idx(t)
        piv = {}
        for side in "LR":
            seen = None
            for j in al:
                x = coef[(t, side, j)]
                p = pool.id((prefix, "p", t, side, j))
                if seen is None:
                    cls.extend([[-p, x], [p, -x]])
                else:
                    cls.extend([[-p, x], [-p, -seen], [p, -x, seen]])
                ns = pool.id((prefix, "s", t, side, j))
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
            ns = pool.id((prefix, "sl", t, j))
            if sL is None:
                cls.extend([[-ns, pl], [ns, -pl]])
            else:
                cls.extend([[-ns, sL, pl], [ns, -sL], [ns, -pl]])
            sL = ns
    return coef, cO, allowed_idx


def _eval_cnf(pool, cls, T, F, in_bits, n_in, k, coef, cO, allowed_idx):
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
    return xor_list(ot)


def _extract_sol(mod, n_in, k, coef, cO, allowed_idx):
    gates = []
    for t in range(k):
        al = allowed_idx(t)
        L = [j for j in al if coef[(t, "L", j)] in mod]
        R = [j for j in al if coef[(t, "R", j)] in mod]
        gates.append({"left": L, "right": R})
    out = [j - 1 for j in range(1 + n_in + k) if cO[j] in mod]
    return {"gates": gates, "out": out}


def _sat_single(q_out, rows_xy, n_in, k, stages, solver_name, tag):
    t0 = time.time()
    pool = IDPool()
    cls = []
    T = pool.id("T"); cls.append([T]); F = -T
    coef, cO, allowed_idx = _add_circuit_vars(pool, cls, n_in, k, stages, "A")
    for in_bits, y in rows_xy:
        ov = _eval_cnf(pool, cls, T, F, in_bits, n_in, k, coef, cO, allowed_idx)
        cls.append([ov] if y else [-ov])
    s = Solver(name=solver_name, bootstrap_with=cls)
    sat = s.solve()
    el = time.time() - t0
    if sat is True:
        mod = set(s.get_model())
        sol = _extract_sol(mod, n_in, k, coef, cO, allowed_idx)
        for in_bits, y in rows_xy:
            assert eval_sol(sol, in_bits) == y
        s.delete()
        q_out.put({"tag": tag, "kind": "single", "status": "SAT", "k": k, "stages": stages,
                   "solver": solver_name, "time": el, "sol": sol, "n_rows": len(rows_xy)})
    else:
        s.delete()
        q_out.put({"tag": tag, "kind": "single", "status": "UNSAT", "k": k, "stages": stages,
                   "solver": solver_name, "time": el, "n_rows": len(rows_xy)})


def _sat_joint_mux(q_out, rows_a_only, rows_ab, n_in, kA, stgA, kB, stgB, solver_name, tag):
    """Jointly solve:
      on rows_a_only: A(x) = y
      on rows_ab:     A(x) ^ B(x) = y
    (e.g. f = A ^ (~b6 & B), where rows_a_only is b6=1 and rows_ab is b6=0!)"""
    t0 = time.time()
    pool = IDPool()
    cls = []
    T = pool.id("T"); cls.append([T]); F = -T
    cA, oA, alA = _add_circuit_vars(pool, cls, n_in, kA, stgA, "A")
    cB, oB, alB = _add_circuit_vars(pool, cls, n_in, kB, stgB, "B")
    for in_bits, y in rows_a_only:
        va = _eval_cnf(pool, cls, T, F, in_bits, n_in, kA, cA, oA, alA)
        cls.append([va] if y else [-va])
    for in_bits, y in rows_ab:
        va = _eval_cnf(pool, cls, T, F, in_bits, n_in, kA, cA, oA, alA)
        vb = _eval_cnf(pool, cls, T, F, in_bits, n_in, kB, cB, oB, alB)
        if y == 0:
            cls.extend([[-va, vb], [va, -vb]])  # va == vb
        else:
            cls.extend([[va, vb], [-va, -vb]])  # va != vb
    s = Solver(name=solver_name, bootstrap_with=cls)
    sat = s.solve()
    el = time.time() - t0
    if sat is True:
        mod = set(s.get_model())
        solA = _extract_sol(mod, n_in, kA, cA, oA, alA)
        solB = _extract_sol(mod, n_in, kB, cB, oB, alB)
        for in_bits, y in rows_a_only:
            assert eval_sol(solA, in_bits) == y
        for in_bits, y in rows_ab:
            assert (eval_sol(solA, in_bits) ^ eval_sol(solB, in_bits)) == y
        s.delete()
        q_out.put({"tag": tag, "kind": "joint_mux", "status": "SAT",
                   "kA": kA, "stgA": stgA, "kB": kB, "stgB": stgB,
                   "solver": solver_name, "time": el, "solA": solA, "solB": solB})
    else:
        s.delete()
        q_out.put({"tag": tag, "kind": "joint_mux", "status": "UNSAT",
                   "kA": kA, "stgA": stgA, "kB": kB, "stgB": stgB,
                   "solver": solver_name, "time": el})


def run_pool(jobs, max_workers=4):
    """jobs: list of (target_fn, args_without_q, timeout_s, tag)"""
    pending = list(jobs)
    active = []
    results = []
    while pending or active:
        while pending and len(active) < max_workers:
            fn, args, to, tag = pending.pop(0)
            q_out = mp.Queue()
            p = mp.Process(target=fn, args=(q_out,) + args)
            p.start()
            active.append((p, q_out, time.time(), to, tag))
        still = []
        now = time.time()
        for p, q_out, st, to, tag in active:
            if not p.is_alive():
                p.join()
                res = q_out.get() if not q_out.empty() else {"tag": tag, "status": "ERROR", "time": now - st}
                results.append(res)
                log(f"  [{tag:22s}] -> {res['status']:7s} ({res['time']:.2f}s)")
                if res["status"] == "SAT":
                    log(f"      >>> SAT HIT!! {json.dumps(res)[:300]}")
            elif now - st >= to:
                p.terminate()
                p.join(2.0)
                if p.is_alive():
                    p.kill(); p.join()
                res = {"tag": tag, "status": "TIMEOUT", "time": now - st}
                results.append(res)
                log(f"  [{tag:22s}] -> TIMEOUT ({res['time']:.1f}s)")
            else:
                still.append((p, q_out, st, to, tag))
        active = still
        if active:
            time.sleep(0.25)
    return results


def main():
    full_rows = [(tuple((pat >> j) & 1 for j in range(8)), y) for pat, y in zip(UK, UT)]
    # Subsets
    h1_rows = [(tuple((p >> j) & 1 for j in (0,1,2,3,4,5,7)), y) for p, y in zip(UK, UT) if (p >> 6) & 1 == 1]
    h0_rows = [(tuple((p >> j) & 1 for j in (0,1,2,3,4,5,7)), y) for p, y in zip(UK, UT) if (p >> 6) & 1 == 0]
    q00_rows = [(tuple((p >> j) & 1 for j in (0,1,2,3,4,7)), y) for p, y in zip(UK, UT) if (p >> 5) & 3 == 0]
    q01_rows = [(tuple((p >> j) & 1 for j in (0,1,2,3,4,7)), y) for p, y in zip(UK, UT) if (p >> 5) & 3 == 1]
    o000_rows = [(tuple((p >> j) & 1 for j in (0,1,2,3,7)), y) for p, y in zip(UK, UT) if (p >> 4) & 7 == 0]
    o001_rows = [(tuple((p >> j) & 1 for j in (0,1,2,3,7)), y) for p, y in zip(UK, UT) if (p >> 4) & 7 == 1]
    t34_rows = [(tuple((p >> j) & 1 for j in range(8)), y) for p, y in zip(UK, UT) if ((p >> 5) & 3) != 0]

    # Residuals against known H1_K4
    resid_h1_all = [(in_b, y ^ eval_sol(H1_K4_KNOWN, in_b)) for in_b, y in h0_rows]
    resid_h1_q01 = [(tuple(in_b[j] for j in (0,1,2,3,4,6)), y ^ eval_sol(H1_K4_KNOWN, in_b))
                    for in_b, y in h0_rows if in_b[5] == 1]
    resid_h1_q00 = [(tuple(in_b[j] for j in (0,1,2,3,4,6)), y ^ eval_sol(H1_K4_KNOWN, in_b))
                    for in_b, y in h0_rows if in_b[5] == 0]

    # =========================================================================
    # BATCH 1: Fast diagnostics (O000, O001, Q00, R01, R00, RESID_H1 staged/k5/k6)
    # =========================================================================
    log("=== BATCH 1: Fast Diagnostics (Octants, Q00, Fixed-H1_k4 Residuals) ===")
    b1_jobs = [
        (_sat_single, (o000_rows, 5, 2, None, "cadical195", "O000_k2"), 10.0, "O000_k2"),
        (_sat_single, (o000_rows, 5, 3, None, "cadical195", "O000_k3"), 10.0, "O000_k3"),
        (_sat_single, (o001_rows, 5, 2, None, "cadical195", "O001_k2"), 10.0, "O001_k2"),
        (_sat_single, (o001_rows, 5, 3, None, "cadical195", "O001_k3"), 10.0, "O001_k3"),
        (_sat_single, (resid_h1_q01, 6, 2, None, "cadical195", "RH1_Q01_k2"), 15.0, "RH1_Q01_k2"),
        (_sat_single, (resid_h1_q01, 6, 3, None, "cadical195", "RH1_Q01_k3"), 15.0, "RH1_Q01_k3"),
        (_sat_single, (resid_h1_q00, 6, 3, None, "cadical195", "RH1_Q00_k3"), 15.0, "RH1_Q00_k3"),
        (_sat_single, (resid_h1_q00, 6, 4, None, "cadical195", "RH1_Q00_k4"), 25.0, "RH1_Q00_k4"),
        (_sat_single, (q00_rows, 6, 4, None, "cadical195", "Q00_k4"), 35.0, "Q00_k4"),
        (_sat_single, (q00_rows, 6, 5, None, "cadical195", "Q00_k5"), 25.0, "Q00_k5"),
        (_sat_single, (resid_h1_all, 7, 4, [2, 2], "cadical195", "RH1_stg22"), 30.0, "RH1_stg22"),
        (_sat_single, (resid_h1_all, 7, 5, [3, 2], "cadical195", "RH1_stg32"), 35.0, "RH1_stg32"),
        (_sat_single, (resid_h1_all, 7, 6, [3, 3], "cadical195", "RH1_stg33"), 40.0, "RH1_stg33"),
        (_sat_single, (resid_h1_all, 7, 6, None, "cadical195", "RH1_k6"), 40.0, "RH1_k6"),
    ]
    b1_res = run_pool(b1_jobs, max_workers=4)

    # =========================================================================
    # BATCH 2: Joint b6-split f = A(7-in) ^ (~b6 & B(7-in)) & H0 + (b6 & R_H1) & T34!
    # =========================================================================
    log("\n=== BATCH 2: Joint b6-split + T34 (v>=32) + H0 (v<64) ===")
    b2_jobs = [
        # Joint f = A(4) ^ (~b6 & B(3)) => 8.0 CCX, 0 cleanup!!
        (_sat_joint_mux, (h1_rows, h0_rows, 7, 4, None, 3, None, "cadical195", "JMUX_4_3_cad"), 60.0, "JMUX_4_3_cad"),
        (_sat_joint_mux, (h1_rows, h0_rows, 7, 4, None, 3, None, "glucose42",  "JMUX_4_3_glu"), 60.0, "JMUX_4_3_glu"),
        # Joint f = A(4) ^ (~b6 & B(4)) => 9.0..9.5 T/shot!!
        (_sat_joint_mux, (h1_rows, h0_rows, 7, 4, None, 4, None, "cadical195", "JMUX_4_4_cad"), 65.0, "JMUX_4_4_cad"),
        (_sat_joint_mux, (h1_rows, h0_rows, 7, 4, None, 4, [2,2], "cadical195", "JMUX_4_22_cad"), 65.0, "JMUX_4_22_cad"),
        # Joint f = A(4) ^ (~b6 & B([3,2])) => 11.0 CCX, 0 cleanup!
        (_sat_joint_mux, (h1_rows, h0_rows, 7, 4, None, 5, [3,2], "cadical195", "JMUX_4_32_cad"), 65.0, "JMUX_4_32_cad"),
        # Reverse joint: f = H0(kA) ^ (b6 & B(kB)) -> H1 is super easy!
        (_sat_joint_mux, (h0_rows, h1_rows, 7, 5, None, 3, None, "cadical195", "RMUX_5_3_cad"), 65.0, "RMUX_5_3_cad"),
        (_sat_joint_mux, (h0_rows, h1_rows, 7, 6, [3,3], 3, None, "cadical195", "RMUX_33_3_cad"), 65.0, "RMUX_33_3_cad"),
        (_sat_joint_mux, (h0_rows, h1_rows, 7, 5, [3,2], 3, None, "cadical195", "RMUX_32_3_cad"), 65.0, "RMUX_32_3_cad"),
        # T34 (134 rows v>=32)
        (_sat_single, (t34_rows, 8, 5, None, "cadical195", "T34_k5"), 55.0, "T34_k5"),
        (_sat_single, (t34_rows, 8, 6, [3,3], "cadical195", "T34_stg33"), 55.0, "T34_stg33"),
        (_sat_single, (t34_rows, 8, 6, None, "cadical195", "T34_k6"), 55.0, "T34_k6"),
        # H0 (106 rows v<64)
        (_sat_single, (h0_rows, 7, 6, [3,3], "cadical195", "H0_stg33"), 55.0, "H0_stg33"),
        (_sat_single, (h0_rows, 7, 6, None, "cadical195", "H0_k6"), 55.0, "H0_k6"),
        (_sat_single, (h0_rows, 7, 7, [4,3], "cadical195", "H0_stg43"), 55.0, "H0_stg43"),
    ]
    b2_res = run_pool(b2_jobs, max_workers=4)

    # =========================================================================
    # BATCH 3: Follow-up residuals if T34 or H0 solved!
    # =========================================================================
    b3_jobs = []
    t34_hits = [r for r in b2_res if r["tag"].startswith("T34_") and r["status"] == "SAT"]
    if t34_hits:
        t34_hits.sort(key=lambda x: x["k"])
        best_t34 = t34_hits[0]
        q00_full = [(tuple((p >> j) & 1 for j in range(8)), y) for p, y in zip(UK, UT) if (p >> 5) & 3 == 0]
        res_q00 = [(tuple(in_b[j] for j in (0,1,2,3,4,7)), y ^ eval_sol(best_t34["sol"], in_b)) for in_b, y in q00_full]
        for k in (2, 3, 4):
            b3_jobs.append((_sat_single, (res_q00, 6, k, None, "cadical195", f"RES_T34_Q00_k{k}"), 25.0, f"RES_T34_Q00_k{k}"))
    h0_hits = [r for r in b2_res if r["tag"].startswith("H0_") and r["status"] == "SAT"]
    if h0_hits:
        h0_hits.sort(key=lambda x: x["k"])
        best_h0 = h0_hits[0]
        res_h1 = [(in_b, y ^ eval_sol(best_h0["sol"], in_b)) for in_b, y in h1_rows]
        for k in (2, 3, 4):
            b3_jobs.append((_sat_single, (res_h1, 7, k, None, "cadical195", f"RES_H0_H1_k{k}"), 25.0, f"RES_H0_H1_k{k}"))

    b3_res = []
    if b3_jobs:
        log(f"\n=== BATCH 3: Follow-up Residuals ({len(b3_jobs)} jobs) ===")
        b3_res = run_pool(b3_jobs, max_workers=4)

    out = {"support": SUP, "batch1": b1_res, "batch2": b2_res, "batch3": b3_res}
    Path("q35_sat_v3_results.json").write_text(json.dumps(out, indent=2))
    all_sats = [r for r in (b1_res + b2_res + b3_res) if r["status"] == "SAT"]
    log(f"\nDONE in {time.time()-T0:.1f}s! Total SAT hits: {len(all_sats)}")
    for r in all_sats:
        log(f"  HIT: {r['tag']} ({r['time']:.2f}s)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
q35_sat_v4.py — Symmetry-Broken + Structured SAT Synthesis for q35_at_20559
(8 inputs [q15..q21, q30], 191 care patterns).

Gross saving from q35 retirement (ALL 17 S=4 adders already verified 100% exact!) = -11.750 T/shot (-423.0 cost!).
Any exact q35 circuit costing <= 10.5 T/shot is an immediate net win (-45..-171+ cost)!

Key upgrades over v2/v3:
  1. Strong inter-gate pivot-ordering symmetry breaking across depth-1 gates and equal-size stages!
  2. b5-muxed RH1 = A(6-in) ^ (b5 & B(6-in)) with shared depth-1 core (remember H1_k4 = 4 CCX, RH1_Q01 = 3, RH1_Q00 = 4!).
     If RH1 solves in k=4..5 with 0-cleanup or <= 1 cleanup, H1_k4 (4) + (~b6 & RH1) (5..6.5) = 9..10.5 T/shot!!
  3. Full 191-row synthesis with P ordered depth-1 gates + remaining chained/staged gates (k=7, 8, 9)!
  4. Joint b6-split where B has a forced b5-mux gate!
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


def _sat_flex(q_out, rows_xy, n_in, k, n_depth1, stages, force_last_mux_var, solver_name, tag):
    """
    Flexible symmetry-broken SAT encoder:
      - First n_depth1 gates can ONLY read inputs 0..n_in-1 (depth 1 -> 0 uncompute!)
        AND have strict pivot ordering piv(L_0) <= piv(L_1) <= ... (breaks n_depth1! symmetry!)
      - If stages is not None: stage partition of all k gates (with inter-stage pivot order on equal-size stages!).
      - If force_last_mux_var is not None (an input index m):
          gate k-1 has L = [m] (single wire!), R = arbitrary linear comb of inputs\{m} + earlier gates!
          (Just like H1_k4 had g3 = b5 & (g0^g1^g2)!)
          And gates 0..k-2 may optionally avoid m or include m.
    """
    t0 = time.time()
    pool = IDPool()
    cls = []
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

    stage_of = [0] * k
    if stages is not None:
        g = 0
        for si, sz in enumerate(stages):
            for _ in range(sz): stage_of[g] = si; g += 1

    def allowed_idx(t):
        if t < n_depth1:
            return list(range(n_in))
        if stages is not None:
            return list(range(n_in)) + [n_in + h for h in range(t) if stage_of[h] == stage_of[t]]
        return list(range(n_in + t))

    coef = {}
    pivL_vars = {}
    for t in range(k):
        al = allowed_idx(t)
        if force_last_mux_var is not None and t == k - 1:
            # L fixed to [m], R free over al \ {m}
            m = force_last_mux_var
            for j in al:
                coef[(t, "L", j)] = T if j == m else F
                coef[(t, "R", j)] = F if j == m else pool.id(("c", t, "R", j))
            # R non-zero
            cls.append([coef[(t, "R", j)] for j in al if j != m])
            continue

        for side in "LR":
            for j in al:
                coef[(t, side, j)] = pool.id(("c", t, side, j))
        piv = {}
        for side in "LR":
            seen = None
            for j in al:
                x = coef[(t, side, j)]
                p = pool.id(("p", t, side, j))
                if seen is None: cls.extend([[-p, x], [p, -x]])
                else: cls.extend([[-p, x], [-p, -seen], [p, -x, seen]])
                ns = pool.id(("s", t, side, j))
                if seen is None: cls.extend([[-ns, x], [ns, -x]])
                else: cls.extend([[-ns, seen, x], [ns, -seen], [ns, -x]])
                seen = ns
                piv[(side, j)] = p
            cls.append([seen])
        pivL_vars[t] = {j: piv[("L", j)] for j in al}
        sL = None
        for j in al:
            pl, pr = piv[("L", j)], piv[("R", j)]
            if sL is None: cls.append([-pr])
            else: cls.append([-pr, sL])
            cls.append([-pl, -coef[(t, "R", j)]])
            cls.append([-pr, -coef[(t, "L", j)]])
            ns = pool.id(("sl", t, j))
            if sL is None: cls.extend([[-ns, pl], [ns, -pl]])
            else: cls.extend([[-ns, sL, pl], [ns, -sL], [ns, -pl]])
            sL = ns

    # Inter-gate symmetry breaking: for depth-1 gates 0..n_depth1-1, enforce piv(L_t) <= piv(L_{t+1})!
    for t in range(n_depth1 - 1):
        # if pivL[t][j1] and pivL[t+1][j2] with j1 > j2 -> forbid!
        for j1 in range(n_in):
            for j2 in range(j1):
                cls.append([-pivL_vars[t][j1], -pivL_vars[t + 1][j2]])
    # Also for equal-size stages: enforce first gate of stage s has piv(L) <= first gate of stage s+1!
    if stages is not None:
        starts = []
        g = 0
        for sz in stages:
            starts.append((g, sz)); g += sz
        for si in range(len(starts) - 1):
            g1, sz1 = starts[si]; g2, sz2 = starts[si + 1]
            if sz1 == sz2 and g1 in pivL_vars and g2 in pivL_vars:
                for j1 in range(n_in):
                    for j2 in range(j1):
                        cls.append([-pivL_vars[g1][j1], -pivL_vars[g2][j2]])

    cO = [pool.id(("o", j)) for j in range(1 + n_in + k)]
    if force_last_mux_var is not None:
        cls.append([cO[1 + n_in + (k - 1)]])  # last mux gate MUST be used in output!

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
            if in_bits[j]: ot.append(cO[1 + j])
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
            L = [j for j in al if (coef[(t, "L", j)] == T or coef[(t, "L", j)] in mod)]
            R = [j for j in al if (coef[(t, "R", j)] == T or coef[(t, "R", j)] in mod)]
            gates.append({"left": L, "right": R})
        out = [j - 1 for j in range(1 + n_in + k) if cO[j] in mod]
        for in_bits, y in rows_xy:
            assert eval_sol({"gates": gates, "out": out}, in_bits) == y
        s.delete()
        q_out.put({"tag": tag, "status": "SAT", "k": k, "n_depth1": n_depth1, "stages": stages,
                   "mux": force_last_mux_var, "time": el, "gates": gates, "out": out})
    else:
        s.delete()
        q_out.put({"tag": tag, "status": "UNSAT", "k": k, "n_depth1": n_depth1, "stages": stages,
                   "mux": force_last_mux_var, "time": el})


def run_pool(jobs, max_workers=4):
    pending = list(jobs); active = []; results = []
    while pending or active:
        while pending and len(active) < max_workers:
            args, to, tag = pending.pop(0)
            q_out = mp.Queue()
            p = mp.Process(target=_sat_flex, args=(q_out,) + args)
            p.start()
            active.append((p, q_out, time.time(), to, tag))
        still = []; now = time.time()
        for p, q_out, st, to, tag in active:
            if not p.is_alive():
                p.join()
                res = q_out.get() if not q_out.empty() else {"tag": tag, "status": "ERROR", "time": now - st}
                results.append(res)
                log(f"  [{tag:24s}] -> {res['status']:7s} ({res['time']:.2f}s)")
                if res["status"] == "SAT":
                    log(f"      >>> SAT!! gates={res['gates']} out={res['out']}")
            elif now - st >= to:
                p.terminate(); p.join(2.0)
                if p.is_alive(): p.kill(); p.join()
                res = {"tag": tag, "status": "TIMEOUT", "time": now - st}
                results.append(res)
                log(f"  [{tag:24s}] -> TIMEOUT ({res['time']:.1f}s)")
            else:
                still.append((p, q_out, st, to, tag))
        active = still
        if active: time.sleep(0.2)
    return results


def main():
    full_rows = [(tuple((p >> j) & 1 for j in range(8)), y) for p, y in zip(UK, UT)]
    h0_rows = [(tuple((p >> j) & 1 for j in (0,1,2,3,4,5,7)), y) for p, y in zip(UK, UT) if (p >> 6) & 1 == 0]
    resid_h1 = [(in_b, y ^ eval_sol(H1_K4_KNOWN, in_b)) for in_b, y in h0_rows]
    # Note: in h0_rows / resid_h1, input 5 is b5 (q20)! In full_rows, input 6 is b6 (q21)!

    jobs = [
        # === 1. b5-muxed RH1 (106 rows, 7 inputs) — H1_k4 (4 CCX) + (~b6 & RH1)!! ===
        # If RH1 solves at k=4 -> H1(4) + RH1(4) + mux(1) + 0.5 = 9.5 T/shot (-2.25 T/shot = -81 cost!)
        # If RH1 solves at k=5 -> H1(4) + RH1(5) + mux(1) + 0.5 = 10.5 T/shot (-1.25 T/shot = -45 cost!)
        ((resid_h1, 7, 4, 2, None, 5, "cadical195", "RH1_k4_d2_mux5"), 40.0, "RH1_k4_d2_mux5"),
        ((resid_h1, 7, 5, 2, None, 5, "cadical195", "RH1_k5_d2_mux5"), 45.0, "RH1_k5_d2_mux5"),
        ((resid_h1, 7, 5, 3, None, 5, "cadical195", "RH1_k5_d3_mux5"), 45.0, "RH1_k5_d3_mux5"),
        ((resid_h1, 7, 6, 3, None, 5, "cadical195", "RH1_k6_d3_mux5"), 45.0, "RH1_k6_d3_mux5"),
        ((resid_h1, 7, 5, 0, None, 5, "cadical195", "RH1_k5_mux5"),    45.0, "RH1_k5_mux5"),
        ((resid_h1, 7, 6, 0, None, 5, "cadical195", "RH1_k6_mux5"),    45.0, "RH1_k6_mux5"),
        # Also H0 (106 rows) with b5 mux!
        ((h0_rows,  7, 5, 2, None, 5, "cadical195", "H0_k5_d2_mux5"),  45.0, "H0_k5_d2_mux5"),
        ((h0_rows,  7, 6, 3, None, 5, "cadical195", "H0_k6_d3_mux5"),  45.0, "H0_k6_d3_mux5"),
        # === 2. Full 191-row symmetry-broken SAT (with depth-1 ordering & b6 mux!) ===
        ((full_rows, 8, 7, 3, None, 6, "cadical195", "FULL_k7_d3_mux6"), 50.0, "FULL_k7_d3_mux6"),
        ((full_rows, 8, 8, 3, None, 6, "cadical195", "FULL_k8_d3_mux6"), 55.0, "FULL_k8_d3_mux6"),
        ((full_rows, 8, 8, 4, None, 6, "cadical195", "FULL_k8_d4_mux6"), 55.0, "FULL_k8_d4_mux6"),
        ((full_rows, 8, 9, 4, None, 6, "cadical195", "FULL_k9_d4_mux6"), 55.0, "FULL_k9_d4_mux6"),
        ((full_rows, 8, 8, 0, [4, 4], None, "cadical195", "STG44_sym_cad"), 55.0, "STG44_sym_cad"),
        ((full_rows, 8, 9, 0, [3, 3, 3], None, "cadical195", "STG333_sym_cad"), 55.0, "STG333_sym_cad"),
        ((full_rows, 8, 9, 0, [4, 4, 1], 6, "cadical195", "STG441_mux6"), 55.0, "STG441_mux6"),
        ((full_rows, 8, 10, 0, [4, 4, 2], None, "cadical195", "STG442_sym"), 55.0, "STG442_sym"),
    ]
    res = run_pool(jobs, max_workers=4)
    Path("q35_sat_v4_results.json").write_text(json.dumps(res, indent=2))
    sats = [r for r in res if r["status"] == "SAT"]
    log(f"\nDONE in {time.time()-T0:.1f}s! SAT hits: {len(sats)}")
    for r in sats:
        log(f"  HIT: {r['tag']} k={r['k']} ({r['time']:.2f}s)")


if __name__ == "__main__":
    main()

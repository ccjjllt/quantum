#!/usr/bin/env python3
"""
divtrans_sat_v2.py — Shared-Core + Disjoint-Local SAT Synthesis for 5-bit U=(u0..u4)
in [23843..24284), explicitly optimized for ZERO/TINY uncompute cost on 5 clean wires!

Architecture:
  - P shared gates (either all depth-1 pure-input, or depth-2 chained):
      depth-1 shared gates uncompute for 0.000 CCX!
  - Disjoint local gates loc[b] per output bit u_b (b=0..4):
      each local gate only reads inputs + shared P + earlier local gates of SAME bit b!
      So every local gate is freed IMMEDIATELY after its carry bit c_b for 0.000 CCX,
      and recomputing u_b during HMR(c_b) only costs 0.5 * loc[b] T/shot!!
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

TABLE_47 = [
    [[0, 0, 0, 0, 0, 0], 0, 15], [[0, 0, 0, 0, 0, 1], 0, 15], [[0, 0, 0, 0, 1, 0], 16, 17],
    [[0, 0, 0, 1, 0, 0], 18, 19], [[0, 0, 0, 1, 0, 1], 19, 20], [[0, 0, 0, 1, 1, 0], 21, 22],
    [[0, 0, 1, 0, 0, 0], 0, 16], [[0, 0, 1, 0, 0, 1], 16, 17], [[0, 0, 1, 0, 1, 0], 18, 19],
    [[0, 0, 1, 1, 0, 0], 24, 24], [[0, 0, 1, 1, 0, 1], 25, 26], [[0, 0, 1, 1, 1, 0], 27, 28],
    [[0, 1, 0, 0, 0, 0], 0, 15], [[0, 1, 0, 0, 0, 1], 0, 16], [[0, 1, 0, 0, 1, 0], 17, 18],
    [[0, 1, 0, 1, 0, 0], 21, 21], [[0, 1, 0, 1, 0, 1], 22, 23], [[0, 1, 0, 1, 1, 0], 24, 25],
    [[0, 1, 1, 0, 0, 0], 16, 17], [[0, 1, 1, 0, 0, 1], 17, 18], [[0, 1, 1, 0, 1, 0], 19, 20],
    [[0, 1, 1, 1, 0, 0], 27, 27], [[0, 1, 1, 1, 0, 1], 28, 29], [[0, 1, 1, 1, 1, 0], 30, 31],
    [[1, 0, 0, 0, 0, 0], 0, 15], [[1, 0, 0, 0, 0, 1], 0, 15], [[1, 0, 0, 0, 1, 0], 16, 18],
    [[1, 0, 0, 1, 0, 0], 19, 20], [[1, 0, 0, 1, 0, 1], 21, 21], [[1, 0, 0, 1, 1, 0], 22, 23],
    [[1, 0, 1, 0, 0, 0], 16, 17], [[1, 0, 1, 0, 0, 1], 16, 17], [[1, 0, 1, 0, 1, 0], 18, 20],
    [[1, 0, 1, 1, 0, 0], 25, 26], [[1, 0, 1, 1, 0, 1], 27, 27], [[1, 0, 1, 1, 1, 0], 28, 29],
    [[1, 1, 0, 0, 0, 0], 0, 16], [[1, 1, 0, 0, 0, 1], 0, 16], [[1, 1, 0, 0, 1, 0], 17, 19],
    [[1, 1, 0, 1, 0, 0], 22, 23], [[1, 1, 0, 1, 0, 1], 24, 24], [[1, 1, 0, 1, 1, 0], 25, 26],
    [[1, 1, 1, 0, 0, 0], 17, 18], [[1, 1, 1, 0, 0, 1], 18, 19], [[1, 1, 1, 0, 1, 0], 20, 21],
    [[1, 1, 1, 1, 0, 0], 28, 29], [[1, 1, 1, 1, 1, 0], 31, 31],
]


def _sat_worker(q_out, table, n_shared, shared_chained, loc_counts, fixed_u4, solver_name, tag):
    t0 = time.time()
    n_in = 6
    n_out = len(loc_counts)
    assert n_out == (4 if fixed_u4 else 5)
    k = n_shared + sum(loc_counts)

    # Gate index map:
    #   0..n_shared-1: shared gates
    #   for each bit b: local gates [start_b .. start_b + loc_counts[b] - 1]
    loc_ranges = []
    cur_g = n_shared
    for c in loc_counts:
        loc_ranges.append(list(range(cur_g, cur_g + c)))
        cur_g += c

    def allowed_for_gate(t):
        if t < n_shared:
            if shared_chained:
                return list(range(n_in + t))
            else:
                return list(range(n_in))
        # local gate belonging to bit b
        for b, rng in enumerate(loc_ranges):
            if t in rng:
                earlier_loc = [n_in + h for h in rng if h < t]
                return list(range(n_in + n_shared)) + earlier_loc
        raise AssertionError

    def allowed_for_out(b):
        return list(range(n_in + n_shared)) + [n_in + h for h in loc_ranges[b]]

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
        for x in lits[1:]:
            acc = xor2(acc, x)
        return acc

    coef = {}
    for t in range(k):
        al = allowed_for_gate(t)
        for side in "LR":
            for j in al:
                coef[(t, side, j)] = pool.id(("c", t, side, j))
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

    cO = {}
    for b in range(n_out):
        cO[(b, -1)] = pool.id(("o", b, -1))
        for j in allowed_for_out(b):
            cO[(b, j)] = pool.id(("o", b, j))

    n_vals = 1 << n_out
    active_rows = []
    for x, lo, hi in table:
        if fixed_u4:
            if not (x[2] or x[3] or x[4]):
                continue
            rlo, rhi = max(0, lo - 16), min(15, hi - 16)
            active_rows.append((x, rlo, rhi))
        else:
            active_rows.append((x, lo, hi))

    for x, rlo, rhi in active_rows:
        gvars = []
        for t in range(k):
            al = allowed_for_gate(t)
            lt, rt = [], []
            for j in al:
                if j < n_in:
                    if x[j]:
                        lt.append(coef[(t, "L", j)])
                        rt.append(coef[(t, "R", j)])
                else:
                    gv = gvars[j - n_in]
                    lt.append(and2(gv, coef[(t, "L", j)]))
                    rt.append(and2(gv, coef[(t, "R", j)]))
            gvars.append(and2(xor_list(lt), xor_list(rt)))
        ubits = []
        for b in range(n_out):
            ot = [cO[(b, -1)]]
            for j in allowed_for_out(b):
                if j < n_in:
                    if x[j]: ot.append(cO[(b, j)])
                else:
                    ot.append(and2(gvars[j - n_in], cO[(b, j)]))
            ubits.append(xor_list(ot))
        for v in range(n_vals):
            if rlo <= v <= rhi: continue
            cls.append([(-ubits[b] if ((v >> b) & 1) else ubits[b]) for b in range(n_out)])

    s = Solver(name=solver_name, bootstrap_with=cls)
    sat = s.solve()
    el = time.time() - t0
    if sat is True:
        mod = set(s.get_model())
        gates = []
        for t in range(k):
            al = allowed_for_gate(t)
            L = [j for j in al if coef[(t, "L", j)] in mod]
            R = [j for j in al if coef[(t, "R", j)] in mod]
            gates.append({"left": L, "right": R})
        outs = []
        for b in range(n_out):
            ob = ([-1] if cO[(b, -1)] in mod else []) + [j for j in allowed_for_out(b) if cO[(b, j)] in mod]
            outs.append(ob)
        # Verify!
        for x, rlo, rhi in active_rows:
            vals = list(x)
            for g in gates:
                lv = 0
                for j in g["left"]: lv ^= vals[j]
                rv = 0
                for j in g["right"]: rv ^= vals[j]
                vals.append(lv & rv)
            U = 0
            for b in range(n_out):
                ov = 0
                for j in outs[b]: ov ^= (1 if j == -1 else vals[j])
                U |= (ov << b)
            assert rlo <= U <= rhi
        s.delete()
        q_out.put({"tag": tag, "status": "SAT", "k": k, "n_shared": n_shared,
                   "shared_chained": shared_chained, "loc_counts": loc_counts,
                   "fixed_u4": fixed_u4, "time": el, "gates": gates, "outs": outs})
    else:
        s.delete()
        q_out.put({"tag": tag, "status": "UNSAT", "k": k, "n_shared": n_shared,
                   "shared_chained": shared_chained, "loc_counts": loc_counts,
                   "fixed_u4": fixed_u4, "time": el})


def run_pool(jobs, max_workers=4):
    pending = list(jobs)
    active = []
    results = []
    while pending or active:
        while pending and len(active) < max_workers:
            args, to, tag = pending.pop(0)
            q_out = mp.Queue()
            p = mp.Process(target=_sat_worker, args=(q_out,) + args)
            p.start()
            active.append((p, q_out, time.time(), to, tag))
        still = []
        now = time.time()
        for p, q_out, st, to, tag in active:
            if not p.is_alive():
                p.join()
                res = q_out.get() if not q_out.empty() else {"tag": tag, "status": "ERROR", "time": now - st}
                results.append(res)
                log(f"  [{tag:26s}] k={res.get('k','?')} -> {res['status']:7s} ({res['time']:.2f}s)")
                if res["status"] == "SAT":
                    log(f"      >>> SAT!! gates={res['gates']} outs={res['outs']}")
            elif now - st >= to:
                p.terminate(); p.join(2.0)
                if p.is_alive(): p.kill(); p.join()
                res = {"tag": tag, "status": "TIMEOUT", "time": now - st}
                results.append(res)
                log(f"  [{tag:26s}] -> TIMEOUT ({res['time']:.1f}s)")
            else:
                still.append((p, q_out, st, to, tag))
        active = still
        if active:
            time.sleep(0.2)
    return results


def main():
    jobs = [
        # === Full 5-bit U5: depth-1 shared + disjoint local ===
        ((TABLE_47, 2, False, [0, 0, 1, 1, 0], False, "cadical195", "U5_P2d1_00110"), 20.0, "U5_P2d1_00110"),
        ((TABLE_47, 2, False, [0, 0, 1, 1, 1], False, "cadical195", "U5_P2d1_00111"), 25.0, "U5_P2d1_00111"),
        ((TABLE_47, 2, False, [0, 1, 1, 1, 0], False, "cadical195", "U5_P2d1_01110"), 25.0, "U5_P2d1_01110"),
        ((TABLE_47, 2, False, [0, 0, 2, 1, 1], False, "cadical195", "U5_P2d1_00211"), 25.0, "U5_P2d1_00211"),
        ((TABLE_47, 2, False, [0, 0, 1, 2, 1], False, "cadical195", "U5_P2d1_00121"), 25.0, "U5_P2d1_00121"),
        ((TABLE_47, 2, False, [0, 1, 1, 1, 1], False, "cadical195", "U5_P2d1_01111"), 25.0, "U5_P2d1_01111"),
        ((TABLE_47, 2, False, [0, 1, 2, 2, 1], False, "cadical195", "U5_P2d1_01221"), 25.0, "U5_P2d1_01221"),
        ((TABLE_47, 3, False, [0, 0, 1, 1, 0], False, "cadical195", "U5_P3d1_00110"), 25.0, "U5_P3d1_00110"),
        ((TABLE_47, 3, False, [0, 0, 1, 1, 1], False, "cadical195", "U5_P3d1_00111"), 25.0, "U5_P3d1_00111"),
        ((TABLE_47, 3, False, [0, 0, 2, 1, 0], False, "cadical195", "U5_P3d1_00210"), 25.0, "U5_P3d1_00210"),
        ((TABLE_47, 3, False, [0, 0, 1, 2, 0], False, "cadical195", "U5_P3d1_00120"), 25.0, "U5_P3d1_00120"),
        ((TABLE_47, 3, False, [0, 0, 2, 2, 0], False, "cadical195", "U5_P3d1_00220"), 25.0, "U5_P3d1_00220"),
        ((TABLE_47, 3, False, [0, 1, 1, 1, 1], False, "cadical195", "U5_P3d1_01111"), 25.0, "U5_P3d1_01111"),
        ((TABLE_47, 1, False, [0, 1, 2, 2, 1], False, "cadical195", "U5_P1d1_01221"), 25.0, "U5_P1d1_01221"),
        # === Full 5-bit U5: chained shared (P=2 or P=3) + disjoint local ===
        ((TABLE_47, 2, True,  [0, 0, 1, 1, 1], False, "cadical195", "U5_P2d2_00111"), 25.0, "U5_P2d2_00111"),
        ((TABLE_47, 2, True,  [0, 1, 1, 1, 1], False, "cadical195", "U5_P2d2_01111"), 25.0, "U5_P2d2_01111"),
        ((TABLE_47, 3, True,  [0, 0, 1, 1, 0], False, "cadical195", "U5_P3d2_00110"), 25.0, "U5_P3d2_00110"),
        ((TABLE_47, 3, True,  [0, 0, 1, 1, 1], False, "cadical195", "U5_P3d2_00111"), 25.0, "U5_P3d2_00111"),
        ((TABLE_47, 3, True,  [0, 0, 2, 1, 0], False, "cadical195", "U5_P3d2_00210"), 25.0, "U5_P3d2_00210"),
        ((TABLE_47, 3, True,  [0, 0, 1, 2, 0], False, "cadical195", "U5_P3d2_00120"), 25.0, "U5_P3d2_00120"),
        # === Fixed u4=q13|q14|q24 -> 4-bit T4 ===
        ((TABLE_47, 2, False, [0, 0, 1, 1],    True,  "cadical195", "T4_P2d1_0011"),  20.0, "T4_P2d1_0011"),
        ((TABLE_47, 2, False, [0, 1, 1, 1],    True,  "cadical195", "T4_P2d1_0111"),  20.0, "T4_P2d1_0111"),
        ((TABLE_47, 2, False, [0, 0, 2, 1],    True,  "cadical195", "T4_P2d1_0021"),  20.0, "T4_P2d1_0021"),
        ((TABLE_47, 2, False, [0, 0, 1, 2],    True,  "cadical195", "T4_P2d1_0012"),  20.0, "T4_P2d1_0012"),
        ((TABLE_47, 2, False, [0, 0, 2, 2],    True,  "cadical195", "T4_P2d1_0022"),  20.0, "T4_P2d1_0022"),
        ((TABLE_47, 3, False, [0, 0, 1, 1],    True,  "cadical195", "T4_P3d1_0011"),  20.0, "T4_P3d1_0011"),
        ((TABLE_47, 3, False, [0, 0, 1, 2],    True,  "cadical195", "T4_P3d1_0012"),  20.0, "T4_P3d1_0012"),
        ((TABLE_47, 3, False, [0, 0, 2, 1],    True,  "cadical195", "T4_P3d1_0021"),  20.0, "T4_P3d1_0021"),
        ((TABLE_47, 1, False, [0, 1, 2, 2],    True,  "cadical195", "T4_P1d1_0122"),  20.0, "T4_P1d1_0122"),
        ((TABLE_47, 0, False, [0, 2, 2, 2],    True,  "cadical195", "T4_P0_0222"),    20.0, "T4_P0_0222"),
        ((TABLE_47, 0, False, [0, 2, 3, 2],    True,  "cadical195", "T4_P0_0232"),    20.0, "T4_P0_0232"),
        ((TABLE_47, 0, False, [0, 2, 2, 3],    True,  "cadical195", "T4_P0_0223"),    20.0, "T4_P0_0223"),
    ]
    res = run_pool(jobs, max_workers=4)
    Path("divtrans_sat_v2_results.json").write_text(json.dumps(res, indent=2))
    sats = [r for r in res if r["status"] == "SAT"]
    log(f"\nDONE in {time.time()-T0:.1f}s! SAT hits: {len(sats)}")
    for r in sats:
        log(f"  HIT: {r['tag']} k={r['k']} ({r['time']:.2f}s)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
divtrans_sat.py — Exact Minimum-AND Joint Synthesis of 5-bit U = (u0,u1,u2,u3,u4)
for [23843..24284) where O = q7 & u4 & carry4((q3,q4,q5,q6), (u0,u1,u2,u3), q2)!

Inputs (6 bits): [q11, q12, q13, q14, q24, S=q23], 47 reachable keys with exact slack [lo..hi].
Baseline [23843..24284) costs 18.125 T/shot (13 uCCX + 5.125 uncompute).
If (u0..u4) takes k = 4..6 AND gates, total [23843..24284) drops to ~10..13 T/shot (-5..-8 T/shot = -180..-288 cost!!)!
Pure mathematical synthesis (zero competition data attached).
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

# Exact 47 reachable keys ([q11, q12, q13, q14, q24, S], lo, hi) across all 3,133,452 inputs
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


def _sat_worker(q_out, table, k, out_max_gate, fixed_u4, solver_name, tag):
    """
    Solve for k AND gates over 6 inputs [q11, q12, q13, q14, q24, S] producing
    5 output bits (u0, u1, u2, u3, u4) such that for every (x, lo, hi) in table:
        lo <= u0 + 2*u1 + 4*u2 + 8*u3 + 16*u4 <= hi.
    out_max_gate: list of 5 ints [m0,m1,m2,m3,m4] where output bit b may only read
                  inputs + gates 0..m_b-1 (enforces streaming order for 0-cost uncompute!).
    fixed_u4: if True, only encode u0..u3 on rows where (q13|q14|q24)==1 with lo-16..hi-16!
    """
    t0 = time.time()
    n_in = 6
    n_out = 4 if fixed_u4 else 5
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
        al = list(range(n_in + t))
        for side in "LR":
            for j in al:
                coef[(t, side, j)] = pool.id(("c", t, side, j))
        # Reduced-echelon symmetry breaking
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
        mg = out_max_gate[b] if out_max_gate is not None else k
        for j in range(1 + n_in + mg):
            cO[(b, j)] = pool.id(("o", b, j))

    # Encode each row's allowed values via forbidding every forbidden integer val in [0..2^n_out - 1]
    n_vals = 1 << n_out
    active_rows = []
    for x, lo, hi in table:
        if fixed_u4:
            if not (x[2] or x[3] or x[4]):  # q13|q14|q24 == 0
                continue
            rlo = max(0, lo - 16)
            rhi = min(15, hi - 16)
            assert rlo <= rhi
            active_rows.append((x, rlo, rhi))
        else:
            active_rows.append((x, lo, hi))

    for x, rlo, rhi in active_rows:
        gvars = []
        for t in range(k):
            lt, rt = [], []
            for j in range(n_in + t):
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
            mg = out_max_gate[b] if out_max_gate is not None else k
            ot = [cO[(b, 0)]]
            for j in range(n_in):
                if x[j]:
                    ot.append(cO[(b, 1 + j)])
            for t in range(mg):
                ot.append(and2(gvars[t], cO[(b, 1 + n_in + t)]))
            ubits.append(xor_list(ot))

        # Forbid all values v outside [rlo, rhi]! (Wait: also for 5-bit U, ANY v <= 15 is equivalent when rlo==0!)
        for v in range(n_vals):
            if rlo <= v <= rhi:
                continue
            # clause forbidding ubits == v
            cls.append([(-ubits[b] if ((v >> b) & 1) else ubits[b]) for b in range(n_out)])

    s = Solver(name=solver_name, bootstrap_with=cls)
    sat = s.solve()
    el = time.time() - t0
    if sat is True:
        mod = set(s.get_model())
        gates = []
        for t in range(k):
            L = [j for j in range(n_in + t) if coef[(t, "L", j)] in mod]
            R = [j for j in range(n_in + t) if coef[(t, "R", j)] in mod]
            gates.append({"left": L, "right": R})
        outs = []
        for b in range(n_out):
            mg = out_max_gate[b] if out_max_gate is not None else k
            outs.append([j - 1 for j in range(1 + n_in + mg) if cO[(b, j)] in mod])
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
                for j in outs[b]:
                    ov ^= (1 if j == -1 else vals[j])
                U |= (ov << b)
            assert rlo <= U <= rhi, f"Verify failed on {x}: U={U} not in [{rlo},{rhi}]"
        s.delete()
        q_out.put({"tag": tag, "status": "SAT", "k": k, "fixed_u4": fixed_u4, "out_max_gate": out_max_gate,
                   "solver": solver_name, "time": el, "gates": gates, "outs": outs})
    else:
        s.delete()
        q_out.put({"tag": tag, "status": "UNSAT", "k": k, "fixed_u4": fixed_u4, "out_max_gate": out_max_gate,
                   "solver": solver_name, "time": el})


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
                log(f"  [{tag:24s}] -> {res['status']:7s} ({res['time']:.2f}s)")
                if res["status"] == "SAT":
                    log(f"      >>> SAT!! gates={res['gates']} outs={res['outs']}")
            elif now - st >= to:
                p.terminate(); p.join(2.0)
                if p.is_alive(): p.kill(); p.join()
                res = {"tag": tag, "status": "TIMEOUT", "time": now - st}
                results.append(res)
                log(f"  [{tag:24s}] -> TIMEOUT ({res['time']:.1f}s)")
            else:
                still.append((p, q_out, st, to, tag))
        active = still
        if active:
            time.sleep(0.2)
    return results


def main():
    log(f"Solving minimum-AND joint 5-bit U=(u0..u4) for [23843..24284) ({len(TABLE_47)} keys)")
    jobs = [
        # Full 5-bit U (u0..u4) directly on 6 inputs [q11,q12,q13,q14,q24,S]
        ((TABLE_47, 3, None, False, "cadical195", "U5_k3"),            25.0, "U5_k3"),
        ((TABLE_47, 4, None, False, "cadical195", "U5_k4"),            45.0, "U5_k4"),
        ((TABLE_47, 5, None, False, "cadical195", "U5_k5"),            45.0, "U5_k5"),
        ((TABLE_47, 6, None, False, "cadical195", "U5_k6"),            45.0, "U5_k6"),
        # Streaming-ordered 5-bit U: u0 linear (0 gates!), progressive gate budget!
        ((TABLE_47, 4, [0, 2, 3, 4, 4], False, "cadical195", "U5_stream_k4"),    45.0, "U5_stream_k4"),
        ((TABLE_47, 5, [0, 2, 3, 4, 5], False, "cadical195", "U5_stream_k5"),    45.0, "U5_stream_k5"),
        ((TABLE_47, 5, [0, 2, 4, 5, 5], False, "cadical195", "U5_stream_k5b"),   45.0, "U5_stream_k5b"),
        ((TABLE_47, 6, [0, 2, 4, 5, 6], False, "cadical195", "U5_stream_k6"),    45.0, "U5_stream_k6"),
        # Fixed u4 = q13|q14|q24 -> only 4-bit T=(t0..t3) on 35 keys!
        ((TABLE_47, 3, None, True, "cadical195", "T4_k3"),             30.0, "T4_k3"),
        ((TABLE_47, 4, None, True, "cadical195", "T4_k4"),             40.0, "T4_k4"),
        ((TABLE_47, 5, None, True, "cadical195", "T4_k5"),             40.0, "T4_k5"),
        ((TABLE_47, 4, [0, 2, 3, 4], True, "cadical195", "T4_stream_k4"), 40.0, "T4_stream_k4"),
        # Also test glucose42 on U5_k4, U5_k5!
        ((TABLE_47, 4, None, False, "glucose42", "U5_k4_glu"),         45.0, "U5_k4_glu"),
        ((TABLE_47, 5, None, False, "glucose42", "U5_k5_glu"),         45.0, "U5_k5_glu"),
    ]
    res = run_pool(jobs, max_workers=4)
    Path("divtrans_sat_results.json").write_text(json.dumps(res, indent=2))
    sats = [r for r in res if r["status"] == "SAT"]
    log(f"\nDONE in {time.time()-T0:.1f}s! SAT hits: {len(sats)}")
    for r in sats:
        log(f"  HIT: {r['tag']} k={r['k']} fixed_u4={r['fixed_u4']} ({r['time']:.2f}s)")


if __name__ == "__main__":
    main()

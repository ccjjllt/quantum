#!/usr/bin/env python3
"""
divtrans_opt_v1.py — High-Leverage Exact SAT Synthesis for [23843..24284) (baseline = 18.125 T/shot!)
and [23824..24309) (baseline = 23.625 T/shot!).

Key breakthrough insight:
  O = q7 & u4 & carry4((q3,q4,q5,q6), (u0,u1,u2,u3), q2), where u4 = q13 | q14 | q24 = 1 ^ ((~q13)&(~q14)&(~q24)).
  If we precompute ~u4 = ((~q13)&(~q14)) & (~q24) in 2 CCXs (storing ONLY ~u4 on 1 ancilla q35, HMR (~q13)&(~q14) = 0 CCX!):
    1) ~u4 is ALREADY available as an EXTRA FREE INPUT WIRE to (u0, u1, u2, u3)!!
    2) At the end, q7 & u4 & c3 -> q22 takes ONLY 2 CCXs (q30 = q7 & ~q35; CCX q30 c3 q22; HMR q30 = 0 CCX)!!
    3) If (u0..u3) solves with P_extra=1..2 shared depth-1 gates and small loc_counts (especially loc[3]=0 or 1!),
       total expected cost of [23843..24284) drops from 18.125 down to 13.75..16.25 T/shot (-2.0..-4.4 T/shot = -72..-158 cost!!)!

Also tests:
  - Standard T4 with loc[3]=0 or 1 (P=1, 2, 3, including chained shared!)
  - U5 with u4 free and loc[3]=0, loc[4]=0
  - T4 with S_eff = q23 & q14 (as a precomputed 6th input, saving 23843 + 24072!)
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

# Exact 47 reachable keys ([q11, q12, q13, q14, q24, q23], lo, hi) across all 3,133,452 inputs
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


def _sat_divtrans(q_out, mode, n_shared, shared_chained, loc_counts, extra_inputs, tag):
    """
    mode:
      'T4': fixed u4 = q13|q14|q24; only care rows where u4==1 (39 rows!), target in [lo-16..hi-16]
            (Wait: row [0,0,1,0,0,0] has lo=0, hi=16 -> when u4=1, u0..u3 MUST be 0 so U=16 in [0..16]!)
      'U5': free u4; all 47 rows, target in [lo..hi]
    extra_inputs:
      []          -> 6 inputs [q11, q12, q13, q14, q24, q23]
      ['u4bar']   -> 7 inputs [..., ~u4] (note: on T4 rows where u4==1, ~u4==0, so useless for T4 unless U5!)
      ['a1314']   -> 7 inputs [..., (~q13)&(~q14)] (useful for BOTH T4 and U5 if we keep g0=(~q13)&(~q14) alive!)
      ['q13q14']  -> 7 inputs [..., q13&q14]
      ['q23q14']  -> 6 inputs [q11, q12, q13, q14, q24, q23&q14] (replaces q23 with q23&q14!)
      ['q13q24']  -> 7 inputs [..., (~(q13^q14))&q24]
    """
    t0 = time.time()
    n_out = 4 if mode == "T4" else 5
    assert len(loc_counts) == n_out
    k = n_shared + sum(loc_counts)

    # Build rows: (in_bits, lo, hi)
    rows = []
    for xs, lo, hi in TABLE_47:
        q11, q12, q13, q14, q24, q23 = xs
        u4 = 1 if (q13 | q14 | q24) else 0
        if mode == "T4":
            if u4 == 0:
                continue
            lo_t = max(0, lo - 16)
            hi_t = min(15, hi - 16)
            assert lo_t <= hi_t
        else:
            lo_t, hi_t = lo, hi
        if extra_inputs == ["q23q14"]:
            ib = [q11, q12, q13, q14, q24, q23 & q14]
        else:
            ib = list(xs)
            for ex in extra_inputs:
                if ex == "u4bar": ib.append(1 - u4)
                elif ex == "a1314": ib.append((1 - q13) & (1 - q14))
                elif ex == "q13q14": ib.append(q13 & q14)
                elif ex == "q13q24": ib.append((1 ^ q13 ^ q14) & q24)
                else: raise ValueError(ex)
        rows.append((ib, lo_t, hi_t))

    n_in = len(rows[0][0])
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

    # Gate index mapping:
    # 0..n_shared-1: shared gates
    # then for each output b=0..n_out-1: loc_counts[b] local gates (ONLY visible to output b!)
    gate_owner = [-1] * n_shared
    loc_ranges = []
    cur = n_shared
    for b in range(n_out):
        loc_ranges.append(list(range(cur, cur + loc_counts[b])))
        gate_owner.extend([b] * loc_counts[b])
        cur += loc_counts[b]

    def allowed_for_gate(t):
        if t < n_shared:
            return list(range(n_in + (t if shared_chained else 0)))
        b = gate_owner[t]
        prev_loc = [n_in + g for g in loc_ranges[b] if g < t]
        return list(range(n_in + n_shared)) + prev_loc

    def allowed_for_out(b):
        return list(range(n_in + n_shared)) + [n_in + g for g in loc_ranges[b]]

    coef = {}
    pivL = {}
    for t in range(k):
        al = allowed_for_gate(t)
        for s in (0, 1):
            for j in al:
                coef[(t, s, j)] = pool.id()
        # Boyar-Peralta lossless (NO const-1 in L, R!) + strict L>R pivot symmetry break!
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
        pivL[t] = pl

    # Order depth-1 shared gates
    if not shared_chained and n_shared >= 2:
        al0 = list(range(n_in))
        for t in range(n_shared - 1):
            for i_idx, j in enumerate(al0):
                for h in al0[:i_idx]:
                    cls.append([-pivL[t][j], -pivL[t + 1][h]])

    out_c = {}
    for b in range(n_out):
        out_c[(b, -1)] = pool.id()
        for j in allowed_for_out(b):
            out_c[(b, j)] = pool.id()

    # Encode interval constraints for each row
    for ib, lo_t, hi_t in rows:
        w = [T if bit else F for bit in ib]
        for t in range(k):
            al = allowed_for_gate(t)
            L = xor_list([and2(coef[(t, 0, j)], w[j]) for j in al])
            R = xor_list([and2(coef[(t, 1, j)], w[j]) for j in al])
            w.append(and2(L, R))
        obits = []
        for b in range(n_out):
            al = allowed_for_out(b)
            ov = xor_list([out_c[(b, -1)]] + [and2(out_c[(b, j)], w[j]) for j in al])
            obits.append(ov)
        # Forbid every integer val in [0..2^n_out - 1] outside [lo_t..hi_t]
        for val in range(1 << n_out):
            if lo_t <= val <= hi_t:
                continue
            cls.append([(-obits[b] if ((val >> b) & 1) else obits[b]) for b in range(n_out)])

    with Solver(name="cadical195", bootstrap_with=cls) as s:
        sat = s.solve()
        dt = time.time() - t0
        if not sat:
            q_out.put({"tag": tag, "status": "UNSAT", "k": k, "time": dt})
            return
        m = set(s.get_model())
        gates = []
        for t in range(k):
            al = allowed_for_gate(t)
            gates.append({
                "left": [j for j in al if coef[(t, 0, j)] in m],
                "right": [j for j in al if coef[(t, 1, j)] in m],
            })
        outs = []
        for b in range(n_out):
            al = [-1] + allowed_for_out(b)
            outs.append([j for j in al if out_c[(b, j)] in m])
        # Verify on ALL rows!
        for ib, lo_t, hi_t in rows:
            vals = list(ib)
            for g in gates:
                lv = 0
                for j in g["left"]: lv ^= vals[j]
                rv = 0
                for j in g["right"]: rv ^= vals[j]
                vals.append(lv & rv)
            u = 0
            for b in range(n_out):
                ov = 0
                for j in outs[b]: ov ^= (1 if j == -1 else vals[j])
                u |= (ov << b)
            assert lo_t <= u <= hi_t, f"Verify fail: u={u} not in [{lo_t},{hi_t}]"
        q_out.put({
            "tag": tag, "status": "SAT", "mode": mode, "k": k,
            "n_shared": n_shared, "shared_chained": shared_chained,
            "loc_counts": loc_counts, "extra_inputs": extra_inputs,
            "time": dt, "gates": gates, "outs": outs,
        })


def run_batch(jobs, max_parallel=4):
    out = []
    pending = list(jobs)
    active = []
    while pending or active:
        while pending and len(active) < max_parallel:
            args, tlim, tag = pending.pop(0)
            q = mp.Queue()
            p = mp.Process(target=_sat_divtrans, args=(q,) + args)
            p.start()
            active.append((p, q, time.time(), tlim, tag))
        time.sleep(0.1)
        nxt = []
        for p, q, ts, tlim, tag in active:
            if not p.is_alive():
                p.join()
                res = q.get() if not q.empty() else {"tag": tag, "status": "CRASH", "time": time.time() - ts}
                log(f"  [{tag:26s}] -> {res['status']:7s} (k={res.get('k')}, {res['time']:.2f}s)")
                out.append(res)
            elif time.time() - ts >= tlim:
                p.terminate()
                p.join(timeout=2)
                if p.is_alive(): p.kill(); p.join()
                res = {"tag": tag, "status": "TIMEOUT", "time": time.time() - ts}
                log(f"  [{tag:26s}] -> TIMEOUT ({res['time']:.1f}s)")
                out.append(res)
            else:
                nxt.append((p, q, ts, tlim, tag))
        active = nxt
    return out


def main():
    jobs = [
        # 1. T4 with loc[3]=0 or 1 (HUGE win: HMR c3 = 0.0..0.5 T/shot!!)
        (("T4", 2, False, [0, 0, 1, 1], [], "T4_P2d1_0011_k4"),       20, "T4_P2d1_0011_k4"),
        (("T4", 2, False, [0, 1, 1, 0], [], "T4_P2d1_0110_k4"),       20, "T4_P2d1_0110_k4"),
        (("T4", 2, False, [0, 0, 2, 0], [], "T4_P2d1_0020_k4"),       20, "T4_P2d1_0020_k4"),
        (("T4", 2, True,  [0, 0, 1, 1], [], "T4_P2ch_0011_k4"),       20, "T4_P2ch_0011_k4"),
        (("T4", 2, True,  [0, 1, 1, 0], [], "T4_P2ch_0110_k4"),       20, "T4_P2ch_0110_k4"),
        (("T4", 2, False, [0, 1, 1, 1], [], "T4_P2d1_0111_k5"),       25, "T4_P2d1_0111_k5"),
        (("T4", 2, False, [0, 0, 2, 1], [], "T4_P2d1_0021_k5"),       25, "T4_P2d1_0021_k5"),
        (("T4", 2, False, [0, 1, 2, 0], [], "T4_P2d1_0120_k5"),       25, "T4_P2d1_0120_k5"),
        (("T4", 2, False, [0, 2, 1, 0], [], "T4_P2d1_0210_k5"),       25, "T4_P2d1_0210_k5"),
        (("T4", 3, False, [0, 0, 1, 0], [], "T4_P3d1_0010_k4"),       20, "T4_P3d1_0010_k4"),
        (("T4", 3, False, [0, 0, 1, 1], [], "T4_P3d1_0011_k5"),       25, "T4_P3d1_0011_k5"),
        (("T4", 3, False, [0, 0, 2, 0], [], "T4_P3d1_0020_k5"),       25, "T4_P3d1_0020_k5"),
        (("T4", 3, False, [0, 1, 1, 0], [], "T4_P3d1_0110_k5"),       25, "T4_P3d1_0110_k5"),
        # 2. T4 with a1314 = (~q13)&(~q14) ALREADY PRECOMPUTED (for FREE u4 = 1 ^ (a1314 & ~q24)!!)
        (("T4", 1, False, [0, 0, 1, 1], ["a1314"], "T4_a1314_P1_0011_k3"), 20, "T4_a1314_P1_0011_k3"),
        (("T4", 1, False, [0, 1, 1, 1], ["a1314"], "T4_a1314_P1_0111_k4"), 25, "T4_a1314_P1_0111_k4"),
        (("T4", 1, False, [0, 0, 1, 2], ["a1314"], "T4_a1314_P1_0012_k4"), 25, "T4_a1314_P1_0012_k4"),
        (("T4", 1, False, [0, 0, 2, 1], ["a1314"], "T4_a1314_P1_0021_k4"), 25, "T4_a1314_P1_0021_k4"),
        (("T4", 2, False, [0, 0, 1, 0], ["a1314"], "T4_a1314_P2_0010_k3"), 20, "T4_a1314_P2_0010_k3"),
        (("T4", 2, False, [0, 0, 1, 1], ["a1314"], "T4_a1314_P2_0011_k4"), 25, "T4_a1314_P2_0011_k4"),
        (("T4", 2, False, [0, 0, 2, 0], ["a1314"], "T4_a1314_P2_0020_k4"), 25, "T4_a1314_P2_0020_k4"),
        (("T4", 2, False, [0, 1, 1, 0], ["a1314"], "T4_a1314_P2_0110_k4"), 25, "T4_a1314_P2_0110_k4"),
        # 3. T4 with q23&q14 precomputed directly as input 5!
        (("T4", 1, False, [0, 0, 1, 1], ["q23q14"], "T4_S14_P1_0011_k3"),  20, "T4_S14_P1_0011_k3"),
        (("T4", 1, False, [0, 0, 1, 2], ["q23q14"], "T4_S14_P1_0012_k4"),  25, "T4_S14_P1_0012_k4"),
        (("T4", 1, False, [0, 0, 2, 1], ["q23q14"], "T4_S14_P1_0021_k4"),  25, "T4_S14_P1_0021_k4"),
        (("T4", 2, False, [0, 0, 1, 0], ["q23q14"], "T4_S14_P2_0010_k3"),  20, "T4_S14_P2_0010_k3"),
        (("T4", 2, False, [0, 0, 1, 1], ["q23q14"], "T4_S14_P2_0011_k4"),  25, "T4_S14_P2_0011_k4"),
        (("T4", 2, False, [0, 0, 2, 0], ["q23q14"], "T4_S14_P2_0020_k4"),  25, "T4_S14_P2_0020_k4"),
        # 4. U5 with ~u4 or free u4 and loc[3]=0, loc[4]=0 (HMR c3 = 0.0, q7&u4&c3 = ONLY 2 CCX!!)
        (("U5", 2, True,  [0, 0, 1, 1, 0], [], "U5_P2ch_00110_k4"),        25, "U5_P2ch_00110_k4"),
        (("U5", 2, True,  [0, 0, 1, 2, 0], [], "U5_P2ch_00120_k5"),        30, "U5_P2ch_00120_k5"),
        (("U5", 3, True,  [0, 0, 1, 1, 0], [], "U5_P3ch_00110_k5"),        30, "U5_P3ch_00110_k5"),
        (("U5", 3, True,  [0, 0, 2, 1, 0], [], "U5_P3ch_00210_k6"),        35, "U5_P3ch_00210_k6"),
        (("U5", 3, True,  [0, 0, 1, 2, 0], [], "U5_P3ch_00120_k6"),        35, "U5_P3ch_00120_k6"),
        (("U5", 2, False, [0, 0, 1, 1, 0], ["u4bar"], "U5_u4b_P2_00110_k4"), 25, "U5_u4b_P2_00110_k4"),
        (("U5", 2, False, [0, 0, 1, 2, 0], ["u4bar"], "U5_u4b_P2_00120_k5"), 30, "U5_u4b_P2_00120_k5"),
        (("U5", 2, False, [0, 0, 2, 1, 0], ["u4bar"], "U5_u4b_P2_00210_k5"), 30, "U5_u4b_P2_00210_k5"),
        (("U5", 2, False, [0, 1, 1, 1, 0], ["u4bar"], "U5_u4b_P2_01110_k5"), 30, "U5_u4b_P2_01110_k5"),
    ]
    log(f"Running {len(jobs)} divtrans_opt_v1 jobs (max_parallel=4)...")
    res = run_batch(jobs, max_parallel=4)
    Path("divtrans_opt_v1_results.json").write_text(json.dumps(res, indent=2))
    hits = [(r["tag"], r["k"]) for r in res if r.get("status") == "SAT"]
    log(f"\nDONE in {time.time()-T0:.1f}s! SAT hits ({len(hits)}): {hits}")


if __name__ == "__main__":
    main()

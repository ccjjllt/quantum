#!/usr/bin/env python3
"""
phase_sat_v1.py — Exact Minimum-Toffoli Pure-Phase (k CCX + arbitrary Z/CZ) SAT Synthesis for:
  b1380 (q35@23720, 7 wires, 107 rows, baseline = 4 gates = 2.00 T/shot) -> k = 1, 2, 3!
  b1262 (q34@22327, 8 wires, 117 rows, baseline = 3 gates = 1.50 T/shot) -> k = 1, 2!
  b1315 (q35@22952, 8 wires, 111 rows, baseline = 3 gates = 1.50 T/shot) -> k = 1, 2!
  b1354 (q22@23424, 9 wires, 205 rows, baseline = 3 gates = 1.50 T/shot) -> k = 1, 2!

Theorem: Every k-Toffoli pure-phase circuit (including CCZs and arbitrary Z/CZ gates) with <= k clean ancillas
is 100% equivalent to:
  1) Compute k pure-linear AND gates a_t = L_t(x, a_0..a_{t-1}) & R_t(x, a_0..a_{t-1}) (Boyar-Peralta: NO const-1 in L, R!)
  2) Apply arbitrary quadratic phase Q(x, a_0..a_{k-1}) via Z and CZ gates (0 Toffolis!)
  3) Reverse-order HMR a_{k-1}..a_0 with CZ phase repair (0 Toffolis!)
Total cost inside `if b_m` = EXACTLY 0.50 * k T/shot!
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

SPECS = {"b1380": {"min_support": [17, 18, 19, 20, 21, 23, 30], "uk": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23, 25, 26, 27, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 50, 51, 52, 54, 55, 56, 58, 59, 60, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 79, 80, 81, 83, 84, 85, 87, 88, 89, 91, 92, 93, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 108, 109, 110, 112, 113, 114, 116, 117, 118, 120, 121, 122, 124, 125, 126], "ut": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}, "b1262": {"min_support": [16, 17, 18, 19, 20, 21, 30, 35], "uk": [4, 5, 6, 7, 8, 14, 15, 16, 17, 19, 20, 29, 30, 31, 32, 33, 35, 36, 38, 50, 51, 52, 54, 55, 56, 58, 59, 60, 62, 63, 68, 69, 70, 71, 72, 73, 79, 80, 81, 82, 83, 84, 85, 94, 95, 96, 97, 98, 99, 100, 101, 102, 113, 114, 116, 117, 118, 120, 121, 122, 124, 125, 126, 128, 129, 130, 131, 132, 137, 138, 139, 141, 142, 149, 150, 151, 152, 153, 154, 155, 166, 167, 168, 170, 171, 173, 174, 175, 176, 177, 192, 193, 194, 195, 196, 201, 202, 203, 204, 205, 206, 214, 215, 217, 218, 219, 220, 221, 230, 232, 233, 234, 235, 236, 237, 239, 240], "ut": [0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1]}, "b1315": {"min_support": [16, 17, 18, 19, 20, 21, 22, 30], "uk": [9, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 51, 52, 53, 55, 56, 58, 59, 60, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 97, 98, 100, 101, 137, 138, 139, 140, 141, 142, 143, 145, 146, 147, 148, 167, 168, 170, 171, 172, 174, 175, 176, 177, 178, 179, 181, 182, 183, 184, 185, 186, 188, 189, 190, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 213, 215, 216, 218, 219, 221, 222, 224, 225, 226, 227, 228, 229, 230], "ut": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]}, "b1354": {"min_support": [17, 18, 19, 20, 21, 23, 26, 30, 35], "uk": [10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 22, 23, 25, 27, 28, 30, 31, 42, 44, 45, 46, 47, 48, 49, 50, 52, 53, 55, 57, 58, 60, 61, 63, 74, 75, 76, 77, 78, 79, 81, 82, 83, 84, 86, 87, 89, 90, 92, 94, 95, 107, 108, 109, 111, 112, 113, 114, 116, 117, 119, 120, 122, 124, 125, 127, 139, 140, 141, 142, 143, 144, 146, 147, 149, 151, 152, 154, 155, 157, 159, 171, 172, 173, 174, 176, 177, 178, 179, 181, 182, 184, 185, 187, 189, 190, 203, 205, 206, 207, 208, 209, 210, 211, 213, 214, 216, 218, 219, 221, 222, 235, 236, 237, 238, 239, 240, 241, 243, 244, 246, 248, 249, 251, 252, 254, 256, 257, 258, 259, 260, 261, 262, 263, 265, 266, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 320, 321, 322, 323, 324, 325, 326, 327, 328, 330, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 416, 417, 418, 419, 420, 421, 423, 424, 425, 426, 448, 449, 450, 451, 452, 454, 455, 456, 457, 458, 480, 481, 482, 483, 484, 485, 486, 488, 489, 490], "ut": [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]}}


def _phase_sat_worker(q_out, spec, k, depth1_only, tag):
    t0 = time.time()
    sup = spec["min_support"]
    uk = spec["uk"]
    ut = spec["ut"]
    n_in = len(sup)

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

    coef = {}
    pivL = {}
    for t in range(k):
        al = list(range(n_in)) if depth1_only else list(range(n_in + t))
        for s in (0, 1):
            for j in al:
                coef[(t, s, j)] = pool.id()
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

    if depth1_only and k >= 2:
        al0 = list(range(n_in))
        for t in range(k - 1):
            for i_idx, j in enumerate(al0):
                for h in al0[:i_idx]:
                    cls.append([-pivL[t][j], -pivL[t + 1][h]])

    # Quadratic phase output coefficients on all M = n_in + k wires:
    # q_c[()] (const), q_c[(i,)] (Z), q_c[(i,j)] (CZ for i < j)
    M = n_in + k
    q_c = {(): pool.id()}
    for i in range(M):
        q_c[(i,)] = pool.id()
    for i in range(M):
        for j in range(i + 1, M):
            q_c[(i, j)] = pool.id()

    # Encode all care patterns!
    for key, y in zip(uk, ut):
        w = [T if ((key >> j) & 1) else F for j in range(n_in)]
        for t in range(k):
            al = list(range(n_in)) if depth1_only else list(range(n_in + t))
            L = xor_list([and2(coef[(t, 0, j)], w[j]) for j in al])
            R = xor_list([and2(coef[(t, 1, j)], w[j]) for j in al])
            w.append(and2(L, R))
        terms = [q_c[()]]
        for i in range(M):
            if w[i] != F:
                terms.append(and2(q_c[(i,)], w[i]))
        for i in range(M):
            if w[i] == F: continue
            for j in range(i + 1, M):
                if w[j] == F: continue
                wij = and2(w[i], w[j])
                if wij != F:
                    terms.append(and2(q_c[(i, j)], wij))
        ov = xor_list(terms)
        cls.append([ov if y else -ov])

    with Solver(name="cadical195", bootstrap_with=cls) as s:
        sat = s.solve()
        dt = time.time() - t0
        if not sat:
            q_out.put({"tag": tag, "status": "UNSAT", "k": k, "time": dt})
            return
        m = set(s.get_model())
        gates = []
        for t in range(k):
            al = list(range(n_in)) if depth1_only else list(range(n_in + t))
            gates.append({
                "left": [j for j in al if coef[(t, 0, j)] in m],
                "right": [j for j in al if coef[(t, 1, j)] in m],
            })
        q_terms = []
        if q_c[()] in m: q_terms.append([])
        for i in range(M):
            if q_c[(i,)] in m: q_terms.append([i])
        for i in range(M):
            for j in range(i + 1, M):
                if q_c[(i, j)] in m: q_terms.append([i, j])
        # Exact verification on ALL care patterns!
        for key, y in zip(uk, ut):
            vals = [(key >> j) & 1 for j in range(n_in)]
            for g in gates:
                lv = 0
                for j in g["left"]: lv ^= vals[j]
                rv = 0
                for j in g["right"]: rv ^= vals[j]
                vals.append(lv & rv)
            ph = 0
            for tm in q_terms:
                if len(tm) == 0: ph ^= 1
                elif len(tm) == 1: ph ^= vals[tm[0]]
                else: ph ^= (vals[tm[0]] & vals[tm[1]])
            assert ph == y, f"Verify fail on key={key}!"
        q_out.put({
            "tag": tag, "status": "SAT", "k": k, "depth1": depth1_only,
            "support": sup, "time": dt, "gates": gates, "q_terms": q_terms,
        })


def run_batch(jobs, max_parallel=4):
    out = []
    pending = list(jobs)
    active = []
    while pending or active:
        while pending and len(active) < max_parallel:
            args, tlim, tag = pending.pop(0)
            q = mp.Queue()
            p = mp.Process(target=_phase_sat_worker, args=(q,) + args)
            p.start()
            active.append((p, q, time.time(), tlim, tag))
        time.sleep(0.1)
        nxt = []
        for p, q, ts, tlim, tag in active:
            if not p.is_alive():
                p.join()
                res = q.get() if not q.empty() else {"tag": tag, "status": "CRASH", "time": time.time() - ts}
                log(f"  [{tag:22s}] -> {res['status']:7s} (k={res.get('k')}, {res['time']:.2f}s)")
                out.append(res)
            elif time.time() - ts >= tlim:
                p.terminate()
                p.join(timeout=2)
                if p.is_alive(): p.kill(); p.join()
                res = {"tag": tag, "status": "TIMEOUT", "time": time.time() - ts}
                log(f"  [{tag:22s}] -> TIMEOUT ({res['time']:.1f}s)")
                out.append(res)
            else:
                nxt.append((p, q, ts, tlim, tag))
        active = nxt
    return out


def main():
    jobs = [
        # b1380 (baseline = 4 gates = 2.00 T/shot -> k=1,2,3 all win!)
        ((SPECS["b1380"], 1, False, "b1380_k1"),      20, "b1380_k1"),
        ((SPECS["b1380"], 2, True,  "b1380_k2_d1"),   35, "b1380_k2_d1"),
        ((SPECS["b1380"], 2, False, "b1380_k2"),      45, "b1380_k2"),
        ((SPECS["b1380"], 3, True,  "b1380_k3_d1"),   50, "b1380_k3_d1"),
        ((SPECS["b1380"], 3, False, "b1380_k3"),      60, "b1380_k3"),
        # b1262 (baseline = 3 gates = 1.50 T/shot -> k=1,2 win!)
        ((SPECS["b1262"], 1, False, "b1262_k1"),      20, "b1262_k1"),
        ((SPECS["b1262"], 2, True,  "b1262_k2_d1"),   40, "b1262_k2_d1"),
        ((SPECS["b1262"], 2, False, "b1262_k2"),      55, "b1262_k2"),
        # b1315 (baseline = 3 gates = 1.50 T/shot -> k=1,2 win!)
        ((SPECS["b1315"], 1, False, "b1315_k1"),      20, "b1315_k1"),
        ((SPECS["b1315"], 2, True,  "b1315_k2_d1"),   40, "b1315_k2_d1"),
        ((SPECS["b1315"], 2, False, "b1315_k2"),      55, "b1315_k2"),
        # b1354 (baseline = 3 gates = 1.50 T/shot -> k=1,2 win!)
        ((SPECS["b1354"], 1, False, "b1354_k1"),      25, "b1354_k1"),
        ((SPECS["b1354"], 2, True,  "b1354_k2_d1"),   45, "b1354_k2_d1"),
        ((SPECS["b1354"], 2, False, "b1354_k2"),      60, "b1354_k2"),
    ]
    log(f"Running {len(jobs)} pure-phase SAT jobs (max_parallel=4)...")
    res = run_batch(jobs, max_parallel=4)
    Path("phase_sat_v1_results.json").write_text(json.dumps(res, indent=2))
    hits = [(r["tag"], r["k"]) for r in res if r.get("status") == "SAT"]
    log(f"\nDONE in {time.time()-T0:.1f}s! SAT hits ({len(hits)}): {hits}")


if __name__ == "__main__":
    main()

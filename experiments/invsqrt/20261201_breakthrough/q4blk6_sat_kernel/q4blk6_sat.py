#!/usr/bin/env python3
"""Fast CaDiCaL SAT on exact 3.13M care sets: Q4 (47/64, k=3), blk6 (109/128, k=3), s5176_05 (100/128, k=2)."""
import json, multiprocessing as mp, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
from pysat.formula import IDPool
from pysat.solvers import Solver

DATA = {"Q4_care47": {"n": 6, "m": 1, "X": [0, 1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 14, 15, 16, 19, 20, 21, 24, 25, 26, 27, 28, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46, 48, 49, 50, 51, 53, 54, 55, 56, 60, 61, 62, 63], "Y": [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]}, "blk6_care109_2": {"n": 7, "m": 2, "X": [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 22, 23, 24, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 42, 43, 44, 45, 46, 47, 48, 50, 51, 52, 54, 55, 56, 58, 59, 60, 62, 63, 64, 66, 67, 68, 69, 70, 71, 72, 74, 75, 76, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 90, 91, 92, 94, 95, 96, 98, 99, 100, 101, 102, 103, 104, 106, 107, 108, 109, 110, 111, 112, 114, 115, 116, 118, 119, 120, 122, 123, 124, 125, 126, 127], "Y": [3, 3, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 0, 2, 3, 3, 1, 2, 3, 1, 2, 3, 0, 2, 3, 0, 0, 2, 2, 3, 3, 1, 2, 2, 3, 1, 2, 2, 1, 2, 0, 2, 1, 2, 1, 0, 2, 1, 0, 2, 0, 0, 2, 0, 0, 1, 3, 3, 1, 2, 3, 3, 1, 2, 3, 1, 2, 3, 1, 3, 1, 2, 1, 2, 1, 2, 1, 0, 2, 1, 0, 2, 0, 3, 1, 0, 2, 3, 1, 0, 2, 1, 0, 0, 2, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]}, "blk6_care109_3": {"n": 7, "m": 3, "X": [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 22, 23, 24, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 42, 43, 44, 45, 46, 47, 48, 50, 51, 52, 54, 55, 56, 58, 59, 60, 62, 63, 64, 66, 67, 68, 69, 70, 71, 72, 74, 75, 76, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 90, 91, 92, 94, 95, 96, 98, 99, 100, 101, 102, 103, 104, 106, 107, 108, 109, 110, 111, 112, 114, 115, 116, 118, 119, 120, 122, 123, 124, 125, 126, 127], "Y": [3, 3, 3, 3, 3, 6, 3, 3, 3, 2, 3, 3, 4, 2, 3, 3, 5, 6, 3, 5, 6, 3, 4, 6, 3, 4, 4, 6, 2, 3, 3, 1, 2, 6, 3, 1, 2, 2, 1, 2, 4, 2, 1, 2, 5, 4, 2, 5, 4, 2, 4, 4, 2, 4, 4, 1, 7, 7, 1, 2, 7, 7, 1, 6, 7, 1, 6, 7, 1, 7, 1, 2, 1, 2, 1, 2, 1, 0, 2, 1, 0, 2, 0, 7, 5, 0, 2, 7, 5, 0, 6, 5, 0, 0, 6, 5, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]}, "s5176_05_care100": {"n": 7, "m": 1, "X": [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 26, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 62, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127], "Y": [0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]}}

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

def _worker_mc(q_out, key, k, fix_g0, tag):
    t0 = time.time()
    spec = DATA[key]
    X, Y, n, m = spec["X"], spec["Y"], spec["n"], spec["m"]
    N = len(X)
    pool = IDPool(); cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)
    L, R = {}, {}
    for t in range(k):
        L[(t, -1)] = pool.id(); R[(t, -1)] = pool.id()
        for j in range(n + t):
            L[(t, j)] = pool.id(); R[(t, j)] = pool.id()
        if t == 0 and fix_g0 is not None:
            lc, lvs, rc, rvs = fix_g0
            cls.append([L[(0, -1)] if lc else -L[(0, -1)]])
            cls.append([R[(0, -1)] if rc else -R[(0, -1)]])
            for j in range(n):
                cls.append([L[(0, j)] if j in lvs else -L[(0, j)]])
                cls.append([R[(0, j)] if j in rvs else -R[(0, j)]])
        else:
            pl = {}
            for j in range(n + t):
                v = pool.id(); pl[j] = v
                cls.append([-v, L[(t, j)]])
                for h in range(j + 1, n + t): cls.append([-v, -L[(t, h)]])
                for h in range(j, n + t): cls.append([-v, -R[(t, h)]])
            cls.append([pl[j] for j in range(n + t)])
            cls.append([R[(t, j)] for j in range(n + t)])
    O = {}
    for b in range(m):
        O[(b, -1)] = pool.id()
        for j in range(n + k): O[(b, j)] = pool.id()
    for s in range(N):
        w = [T if ((X[s] >> j) & 1) else F for j in range(n)]
        for t in range(k):
            lt = [L[(t, -1)]] + [and2(L[(t, j)], w[j]) for j in range(n + t)]
            rt = [R[(t, -1)]] + [and2(R[(t, j)], w[j]) for j in range(n + t)]
            w.append(and2(xor_list(lt), xor_list(rt)))
        for b in range(m):
            ov = xor_list([O[(b, -1)]] + [and2(O[(b, j)], w[j]) for j in range(n + k)])
            cls.append([ov if ((Y[s] >> b) & 1) else -ov])
    with Solver(name="cadical195", bootstrap_with=cls) as solver:
        sat = solver.solve()
        dt = time.time() - t0
        if not sat:
            q_out.put({"tag": tag, "key": key, "k": k, "status": "UNSAT", "time": dt})
            return
        model = set(solver.get_model())
        gates = []
        for t in range(k):
            gates.append({
                "l_const": int(L[(t,-1)] in model), "r_const": int(R[(t,-1)] in model),
                "l_vars": [j for j in range(n+t) if L[(t,j)] in model],
                "r_vars": [j for j in range(n+t) if R[(t,j)] in model],
            })
        outs = []
        for b in range(m):
            outs.append({"const": int(O[(b,-1)] in model), "vars": [j for j in range(n+k) if O[(b,j)] in model]})
        for s in range(N):
            w = [(X[s] >> j) & 1 for j in range(n)]
            for g in gates:
                lv = g["l_const"]
                for j in g["l_vars"]: lv ^= w[j]
                rv = g["r_const"]
                for j in g["r_vars"]: rv ^= w[j]
                w.append(lv & rv)
            for b, o in enumerate(outs):
                ov = o["const"]
                for j in o["vars"]: ov ^= w[j]
                assert ov == ((Y[s] >> b) & 1)
        q_out.put({"tag": tag, "key": key, "k": k, "status": "SAT", "verified": True, "time": dt, "gates": gates, "outs": outs})

def run_task(task):
    tag, key, k, fix_g0, to = task
    q = mp.Queue()
    p = mp.Process(target=_worker_mc, args=(q, key, k, fix_g0, tag))
    p.start(); p.join(to)
    if p.is_alive():
        p.terminate(); p.join(5)
        res = {"tag": tag, "key": key, "k": k, "status": "TIMEOUT", "time": to}
    else:
        res = q.get(timeout=5)
    log(f"DONE {tag:22s} -> {res['status']:7s} in {res.get('time',0):6.2f}s")
    return res

def main():
    tasks = [
        ("s5176_05_k2", "s5176_05_care100", 2, None, 60),
        ("Q4_care47_k3_free", "Q4_care47", 3, None, 180),
        ("blk6_care109_2_k3", "blk6_care109_2", 3, None, 180),
        ("blk6_care109_3_k3", "blk6_care109_3", 3, None, 180),
        ("blk6_c109_2_g0_sel", "blk6_care109_2", 3, (0, [0], 0, [1]), 90),
        ("Q4_c47_g0_01", "Q4_care47", 3, (0, [0], 0, [1]), 60),
        ("Q4_c47_g0_12", "Q4_care47", 3, (0, [1], 0, [2]), 60),
        ("Q4_c47_g0_23", "Q4_care47", 3, (0, [2], 0, [3]), 60),
        ("Q4_c47_g0_05", "Q4_care47", 3, (0, [0], 0, [5]), 60),
        ("Q4_c47_g0_15", "Q4_care47", 3, (0, [1], 0, [5]), 60),
    ]
    out_path = Path("/kaggle/working/q4blk6_sat_results.json")
    results = [None] * len(tasks)
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_task, t): i for i, t in enumerate(tasks)}
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()
            out_path.write_text(json.dumps([r for r in results if r], indent=2))
    log("ALL DONE!")

if __name__ == "__main__":
    main()

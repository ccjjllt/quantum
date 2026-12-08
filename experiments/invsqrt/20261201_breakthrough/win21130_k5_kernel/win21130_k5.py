#!/usr/bin/env python3
"""CaDiCaL MC-SAT for win_21130 (k=5, 2x saving!), win_22179 (k=3), and win_9037 (k=5)."""
import json, multiprocessing as mp, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
from pysat.formula import IDPool
from pysat.solvers import Solver

DATA = {"win21130_q34":{"n":7,"m":1,"X":[1,3,4,5,6,7,8,9,10,11,12,13,14,16,17,18,19,20,21,22,23,24,26,28,30,32,33,36,37,38,41,42,43,46,47,48,49,50,51,52,53,56,57,60,61,62,63,64,65,66,67,68,69,70,72,73,74,75,76,77,78,79,80,81,83,85,87,88,89,90,91,92,93,94,95,97,98,99,101,102,103,104,105,106,108,109,110,113,114,118,119,122,123,124,127],"Y":[1,0,0,0,1,1,0,1,1,1,1,1,1,1,1,0,0,0,0,1,1,1,0,1,0,1,1,0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1,1,1,0,0,1,1,0,0,1,0,0,0,0,0,1,1,0,0,0,1,0,1,0,1,1,1,0,0,0,0,1,1,0,0,0,0,0,0,1,1,0,0,0,1,1,0,0,0,0,0,1,1]},"win22179_q35":{"n":8,"m":1,"X":[2,4,6,9,14,20,22,23,24,25,26,27,29,36,38,39,40,46,47,48,49,50,51,54,55,56,58,59,62,63,68,73,75,78,81,84,85,86,87,90,91,97,100,101,102,104,105,107,111,112,114,118,122,126,128,129,131,132,133,135,136,138,139,141,142,143,144,145,147,149,158,159,160,161,163,166,170,171,173,180,188,192,193,194,195,196,197,198,199,200,201,202,204,205,207,208,210,211,217,220,221,222,223,224,226,227,230,234,236,237,241,244,245,248,249,252,253],"Y":[1,1,0,1,1,0,1,1,1,1,1,1,0,0,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,1,1,1,1,0,0,0,1,1,1,1,0,0,0,1,1,1,1,1,1,0,0,0,0,1,1,1,0,0,0,0,1,1,1,0,0,0,0,0,1,0,0,0,0,0,0,1,1,1,0,0,1,1,1,1,0,0,0,0,0,0,1,1,1,0,0,0,0,1,1,1,0,0,0,0,0,0,1,1,1,0,0,0,0,0,0,0]},"win9037_3out":{"n":6,"m":3,"X":[1,2,3,4,5,6,7,8,9,10,12,13,14,16,17,18,19,21,22,23,24,28,29,30,31,32,33,34,35,36,37,39,40,42,43,44,46,47,48,51,52,53,56,57,58,59,60],"Y":[7,7,5,5,3,3,3,1,1,1,6,6,6,4,4,4,4,2,2,2,2,0,0,0,0,7,7,5,5,3,3,1,1,6,6,6,4,4,4,2,2,2,0,0,0,0,0]}}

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

def _worker(q_out, key, k, mode, tag):
    t0 = time.time()
    spec = DATA[key]
    X, Y, n, m = spec["X"], spec["Y"], spec["n"], spec["m"]
    N = len(X)
    pool = IDPool(); cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    # Modes:
    # - "free": unconstrained MC <= k
    # - "3anc_0t": 3 clean ancillas (a0, a1, a2 = output q34) with 0-T HMR uncompute!
    #   Specifically:
    #     g0(X) -> a0 (deg2, 0T HMR anytime!)
    #     g1(X, g0) -> a1 (deg2 in (X, g0), 0T HMR while g0 alive!)
    #     g2(X, g0, g1) -> a2 (output q34, deg2 in (X, g0, g1)!)
    #     g3(X, g0, g1) -> XOR onto a2 (STILL deg2 in (X, g0, g1)!)
    #     g4(X, g0, g1) -> XOR onto a2!
    #   Then HMR a1 (0T! CZ in (X, a0)), HMR a0 (0T! CZ in X), leaving a2 = q34 with 0.00 T uncompute!!
    # - "3anc_reuse":
    #     g0(X) -> a0; g1(X, g0) -> a1; HMR a0 (0T, freed!);
    #     g2(X, g1) -> a0; g3(X, g1, g2) -> a2; g4(X, g1, g2) -> XOR onto a2!
    # - "2anc_deg2":
    #     g0(X) -> a0; g1(X) -> a1; g2(X, g0, g1) -> a2; g3(X, g0, g1) -> a2; g4(X, g0, g1) -> a2 (both a0, a1 deg2 -> 0T HMR!)
    L, R = {}, {}
    for t in range(k):
        L[(t, -1)] = pool.id(); R[(t, -1)] = pool.id()
        if mode == "free":
            allowed = list(range(n + t))
        elif mode == "3anc_0t":
            if t == 0: allowed = list(range(n))
            elif t == 1: allowed = list(range(n + 1))
            else: allowed = list(range(n + 2)) # only X, g0, g1!
        elif mode == "2anc_deg2":
            if t <= 1: allowed = list(range(n))
            else: allowed = list(range(n + 2))
        elif mode == "3anc_chain":
            # g0(X), g1(X,g0), g2(X,g0,g1), g3(X,g1,g2), g4(X,g1,g2)
            if t == 0: allowed = list(range(n))
            elif t == 1: allowed = list(range(n + 1))
            elif t == 2: allowed = list(range(n + 2))
            else: allowed = list(range(n)) + [n + 1, n + 2]
        elif mode == "3anc_serial":
            # g0(X), g1(X,g0), HMR g0; g2(X,g1), g3(X,g1,g2), g4(X,g1,g2)
            if t == 0: allowed = list(range(n))
            elif t == 1: allowed = list(range(n + 1))
            elif t == 2: allowed = list(range(n)) + [n + 1]
            else: allowed = list(range(n)) + [n + 1, n + 2]
        else:
            raise ValueError(mode)

        for j in range(n + t):
            if j in allowed:
                L[(t, j)] = pool.id(); R[(t, j)] = pool.id()
            else:
                L[(t, j)] = F; R[(t, j)] = F
        pl = {}
        for ip, j in enumerate(allowed):
            v = pool.id(); pl[j] = v
            cls.append([-v, L[(t, j)]])
            for h in allowed[ip + 1:]: cls.append([-v, -L[(t, h)]])
            for h in allowed[ip:]: cls.append([-v, -R[(t, h)]])
        cls.append([pl[j] for j in allowed])
        cls.append([R[(t, j)] for j in allowed])

    O = {}
    for b in range(m):
        O[(b, -1)] = pool.id()
        for j in range(n + k):
            if mode == "3anc_serial" and j == n:
                O[(b, j)] = F
            else:
                O[(b, j)] = pool.id()

    for s in range(N):
        xval, yval = X[s], Y[s]
        w = [T if ((xval >> j) & 1) else F for j in range(n)]
        for t in range(k):
            lt = [L[(t, -1)]] + [and2(L[(t, j)], w[j]) for j in range(n + t) if L[(t, j)] != F]
            rt = [R[(t, -1)]] + [and2(R[(t, j)], w[j]) for j in range(n + t) if R[(t, j)] != F]
            w.append(and2(xor_list(lt), xor_list(rt)))
        for b in range(m):
            ot = [O[(b, -1)]] + [and2(O[(b, j)], w[j]) for j in range(n + k) if O[(b, j)] != F]
            ov = xor_list(ot)
            cls.append([ov if ((yval >> b) & 1) else -ov])

    with Solver(name="cadical195", bootstrap_with=cls) as solver:
        sat = solver.solve()
        dt = time.time() - t0
        if not sat:
            q_out.put({"tag": tag, "key": key, "k": k, "mode": mode, "status": "UNSAT", "time": dt})
            return
        model = set(solver.get_model())
        gates = []
        for t in range(k):
            lc = int(L[(t, -1)] in model); rc = int(R[(t, -1)] in model)
            lm = [j for j in range(n + t) if L[(t, j)] != F and L[(t, j)] in model]
            rm = [j for j in range(n + t) if R[(t, j)] != F and R[(t, j)] in model]
            gates.append({"l_const": lc, "r_const": rc, "l_vars": lm, "r_vars": rm})
        outs = []
        for b in range(m):
            oc = int(O[(b, -1)] in model)
            om = [j for j in range(n + k) if O[(b, j)] != F and O[(b, j)] in model]
            outs.append({"const": oc, "vars": om})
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
        q_out.put({"tag": tag, "key": key, "k": k, "mode": mode, "status": "SAT", "verified": True, "time": dt, "gates": gates, "outs": outs})

def run_task(task):
    tag, key, k, mode, timeout_s = task
    q = mp.Queue()
    p = mp.Process(target=_worker, args=(q, key, k, mode, tag))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join(5)
        res = {"tag": tag, "key": key, "k": k, "mode": mode, "status": "TIMEOUT", "time": timeout_s}
    else:
        res = q.get() if not q.empty() else {"tag": tag, "key": key, "k": k, "mode": mode, "status": "ERROR"}
    log(f"DONE {tag:24s} -> {res['status']:7s} in {res.get('time',0):6.2f}s")
    return res

def main():
    tasks = [
        # 1. win_22179_q35 (cur=4 -> k=3 = -1.00 T/shot, 3 clean ancillas!)
        ("win22179_k3_free",    "win22179_q35", 3, "free",        120),
        # 2. win_21130_q34 (cur=6 -> k=5 = -2.00 T/shot across win_21130 + win_11690_stage1!!)
        ("win21130_k5_2anc",    "win21130_q34", 5, "2anc_deg2",    90),
        ("win21130_k5_3anc0t",  "win21130_q34", 5, "3anc_0t",     120),
        ("win21130_k5_serial",  "win21130_q34", 5, "3anc_serial", 150),
        ("win21130_k5_chain",   "win21130_q34", 5, "3anc_chain",  150),
        ("win21130_k5_free",    "win21130_q34", 5, "free",        180),
        # 3. win_9037 (cur=6 -> k=5 = -1.00 T/shot!)
        ("win9037_k5_free",     "win9037_3out", 5, "free",        150),
    ]
    log(f"Launching {len(tasks)} MC-SAT tasks across 4 CPU workers...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(run_task, tasks))
    Path("win21130_k5_results.json").write_text(json.dumps(results, indent=2))
    log("=== SUMMARY ===")
    for r in results:
        log(f"  {r['tag']:24s}: {r['status']:7s} ({r.get('time',0):6.2f}s)")

if __name__ == "__main__":
    main()

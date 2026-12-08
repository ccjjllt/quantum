#!/usr/bin/env python3
"""Exhaustive 2-ancilla register-machine CaDiCaL SAT for Din_notq21 (k=5!) and PhaserC_fixM (k=7!)."""
import json, multiprocessing as mp, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
from pysat.formula import IDPool
from pysat.solvers import Solver

DATA = {"Din_notq21":{"n":8,"m":3,"X":[0,16,32,48,64,80,96,112,2,18,34,50,66,82,98,114,10,26,42,58,74,90,106,122,14,30,46,62,78,94,110,126,1,17,33,49,65,81,97,113,9,25,41,57,73,89,105,121,13,29,45,61,77,93,109,125,11,27,43,59,75,91,107,123,132,20,164,52,196,84,228,116,134,22,166,54,198,86,230,118,133,21,165,53,197,85,229,117],"Y":[5,5,5,5,5,5,5,5,3,3,3,3,1,1,1,1,7,7,7,7,5,5,5,5,7,7,7,7,5,5,5,5,6,6,4,4,2,2,0,0,7,7,5,5,3,3,1,1,7,7,5,5,3,3,1,1,5,5,3,3,6,6,0,0,7,5,7,5,7,5,7,5,7,3,7,3,5,1,5,1,7,6,5,4,3,2,1,0]},"Din_not19_q21":{"n":8,"m":3,"X":[0,144,32,176,64,208,96,240,2,146,34,178,66,210,98,242,10,154,42,186,74,218,106,250,14,158,46,190,78,222,110,254,1,145,33,177,65,209,97,241,9,153,41,185,73,217,105,249,13,157,45,189,77,221,109,253,11,155,43,187,75,219,107,251,4,20,36,52,68,84,100,116,6,22,38,54,70,86,102,118,5,21,37,53,69,85,101,117],"Y":[5,5,5,5,5,5,5,5,3,3,3,3,1,1,1,1,7,7,7,7,5,5,5,5,7,7,7,7,5,5,5,5,6,6,4,4,2,2,0,0,7,7,5,5,3,3,1,1,7,7,5,5,3,3,1,1,5,5,3,3,6,6,0,0,7,5,7,5,7,5,7,5,7,3,7,3,5,1,5,1,7,6,5,4,3,2,1,0]},"PhaserC_fixM":{"n":9,"m":3,"X":[11,27,43,59,75,91,107,123,139,155,171,187,203,219,235,251,7,23,39,55,71,87,103,119,135,151,167,183,199,215,231,247,1,17,33,49,321,337,353,369,129,145,161,177,449,465,481,497,269,285,301,317,333,349,365,381,397,413,429,445,461,477,493,509,9,25,41,57,73,89,105,121,137,153,169,185,201,217,233,249,5,21,37,53,69,85,101,117,133,149,165,181,197,213,229,245,2,18,34,50,322,338,354,370,130,146,162,178,450,466,482,498,270,286,302,318,334,350,366,382,398,414,430,446,462,478,494,510,10,26,42,58,74,90,106,122,138,154,170,186,202,218,234,250,6,22,38,54,70,86,102,118,134,150,166,182,198,214,230,246,0,16,32,48,320,336,352,368,128,144,160,176,448,464,480,496],"Y":[7,3,5,1,7,3,5,1,6,2,4,0,6,2,4,0,7,3,5,1,7,3,5,1,6,2,4,0,6,2,4,0,7,7,3,3,6,6,2,2,5,5,1,1,4,4,0,0,6,6,2,2,6,6,2,2,4,4,0,0,4,4,0,0,7,7,3,3,7,7,3,3,5,5,1,1,5,5,1,1,7,7,3,3,7,7,3,3,5,5,1,1,5,5,1,1,7,7,7,7,5,5,5,5,3,3,3,3,1,1,1,1,5,5,5,5,5,5,5,5,1,1,1,1,1,1,1,1,7,7,7,7,7,7,7,7,3,3,3,3,3,3,3,3,7,7,7,7,7,7,7,7,3,3,3,3,3,3,3,3,7,7,7,7,3,3,3,3,7,7,7,7,3,3,3,3]},"PhaserC_fixMnot":{"n":9,"m":3,"X":[11,27,43,59,75,91,107,123,139,155,171,187,203,219,235,251,7,23,39,55,71,87,103,119,135,151,167,183,199,215,231,247,257,273,289,305,65,81,97,113,385,401,417,433,193,209,225,241,269,285,301,317,333,349,365,381,397,413,429,445,461,477,493,509,9,25,41,57,73,89,105,121,137,153,169,185,201,217,233,249,5,21,37,53,69,85,101,117,133,149,165,181,197,213,229,245,258,274,290,306,66,82,98,114,386,402,418,434,194,210,226,242,270,286,302,318,334,350,366,382,398,414,430,446,462,478,494,510,10,26,42,58,74,90,106,122,138,154,170,186,202,218,234,250,6,22,38,54,70,86,102,118,134,150,166,182,198,214,230,246,256,272,288,304,64,80,96,112,384,400,416,432,192,208,224,240],"Y":[7,3,5,1,7,3,5,1,6,2,4,0,6,2,4,0,7,3,5,1,7,3,5,1,6,2,4,0,6,2,4,0,7,7,3,3,6,6,2,2,5,5,1,1,4,4,0,0,6,6,2,2,6,6,2,2,4,4,0,0,4,4,0,0,7,7,3,3,7,7,3,3,5,5,1,1,5,5,1,1,7,7,3,3,7,7,3,3,5,5,1,1,5,5,1,1,7,7,7,7,5,5,5,5,3,3,3,3,1,1,1,1,5,5,5,5,5,5,5,5,1,1,1,1,1,1,1,1,7,7,7,7,7,7,7,7,3,3,3,3,3,3,3,3,7,7,7,7,7,7,7,7,3,3,3,3,3,3,3,3,7,7,7,7,3,3,3,3,7,7,7,7,3,3,3,3]}}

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

def _worker_reg2(q_out, key, sched, tag):
    """Exact 2-ancilla (R0, R1) quantum register-machine SAT.
    Ops:
      - "acc0_X":    R0 ^= L(X) & R(X)
      - "set1_X":    HMR R1; R1 = L(X) & R(X)
      - "set1":      HMR R1; R1 = L(X, R0) & R(X, R0)
      - "acc1":      R1 ^= L(X, R0) & R(X, R0)
      - "acc1_X":    R1 ^= L(X) & R(X)
      - "hmr0_set0": HMR R0; R0 = L(X, R1) & R(X, R1)
      - "set0_R1":   HMR R0; R0 = L(X, R1) & R(X, R1)  (alias)
      - "acc0_R1":   R0 ^= L(X, R1) & R(X, R1)
    Note: Every HMR R1 while R0 persistent is 0-T CZ(X, R0); every HMR R0 after switch while R1 persistent is 0-T CZ(X, R1)!
    """
    t0 = time.time()
    spec = DATA[key]
    X, Y, n, m = spec["X"], spec["Y"], spec["n"], spec["m"]
    n_base = n - 1
    N = len(X)
    K = len(sched)
    pool = IDPool(); cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    L, R = {}, {}
    for t, op in enumerate(sched):
        L[(t, -1)] = pool.id(); R[(t, -1)] = pool.id()
        use_p = op in ("set1", "acc1", "hmr0_set0", "set0_R1", "acc0_R1")
        allowed = list(range(n_base + (1 if use_p else 0)))
        for j in range(n_base + 1):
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

    # Allow each Z_POW output b to be emitted at ANY step t in 0..K-1 (or before step 0? no, step 0..K-1)
    P, O = {}, {}
    for b in range(m):
        for t in range(K): P[(b, t)] = pool.id()
        cls.append([P[(b, t)] for t in range(K)])
        for t1 in range(K):
            for t2 in range(t1 + 1, K):
                cls.append([-P[(b, t1)], -P[(b, t2)]])
        O[(b, -1)] = pool.id()
        for j in range(n_base + 2): O[(b, j)] = pool.id()

    for s in range(N):
        xval, yval = X[s], Y[s]
        x_lits = [T if ((xval >> j) & 1) else F for j in range(n_base)]
        r0 = T if ((xval >> n_base) & 1) else F
        r1 = F
        hist_r0, hist_r1 = [], []
        for t, op in enumerate(sched):
            if op in ("acc0_X", "set1_X", "acc1_X"):
                in_lits = x_lits
            elif op in ("set1", "acc1"):
                in_lits = x_lits + [r0]
            elif op in ("hmr0_set0", "set0_R1", "acc0_R1"):
                in_lits = x_lits + [r1]
            else:
                raise ValueError(op)
            lt = [L[(t, -1)]] + [and2(L[(t, j)], in_lits[j]) for j in range(len(in_lits)) if L[(t, j)] != F]
            rt = [R[(t, -1)]] + [and2(R[(t, j)], in_lits[j]) for j in range(len(in_lits)) if R[(t, j)] != F]
            g = and2(xor_list(lt), xor_list(rt))
            if op == "acc0_X": r0 = xor2(r0, g)
            elif op in ("set1", "set1_X"): r1 = g
            elif op in ("acc1", "acc1_X"): r1 = xor2(r1, g)
            elif op in ("hmr0_set0", "set0_R1"): r0 = g
            elif op == "acc0_R1": r0 = xor2(r0, g)
            hist_r0.append(r0); hist_r1.append(r1)

        for b in range(m):
            want = (yval >> b) & 1
            base_xor = xor_list([O[(b, -1)]] + [and2(O[(b, j)], x_lits[j]) for j in range(n_base)])
            for t in range(K):
                ov_t = xor_list([base_xor, and2(O[(b, n_base)], hist_r0[t]), and2(O[(b, n_base + 1)], hist_r1[t])])
                cls.append([-P[(b, t)], ov_t if want else -ov_t])

    with Solver(name="cadical195", bootstrap_with=cls) as solver:
        sat = solver.solve()
        dt = time.time() - t0
        if not sat:
            q_out.put({"tag": tag, "key": key, "sched": sched, "status": "UNSAT", "time": dt})
            return
        model = set(solver.get_model())
        gates = []
        for t, op in enumerate(sched):
            lc = int(L[(t, -1)] in model); rc = int(R[(t, -1)] in model)
            lm = [j for j in range(n_base + 1) if L[(t, j)] != F and L[(t, j)] in model]
            rm = [j for j in range(n_base + 1) if R[(t, j)] != F and R[(t, j)] in model]
            gates.append({"op": op, "l_const": lc, "r_const": rc, "l_vars": lm, "r_vars": rm})
        outs = []
        for b in range(m):
            step = next(t for t in range(K) if P[(b, t)] in model)
            oc = int(O[(b, -1)] in model)
            om = [j for j in range(n_base + 2) if O[(b, j)] in model]
            outs.append({"step": step, "const": oc, "vars": om})
        # Verify on all N states!
        for s in range(N):
            xv = [(X[s] >> j) & 1 for j in range(n_base)]
            r0 = (X[s] >> n_base) & 1; r1 = 0
            hr0, hr1 = [], []
            for g in gates:
                op = g["op"]
                in_v = xv if op in ("acc0_X", "set1_X", "acc1_X") else (xv + [r0] if op in ("set1", "acc1") else xv + [r1])
                lv = g["l_const"]
                for j in g["l_vars"]: lv ^= in_v[j]
                rv = g["r_const"]
                for j in g["r_vars"]: rv ^= in_v[j]
                gv = lv & rv
                if op == "acc0_X": r0 ^= gv
                elif op in ("set1", "set1_X"): r1 = gv
                elif op in ("acc1", "acc1_X"): r1 ^= gv
                elif op in ("hmr0_set0", "set0_R1"): r0 = gv
                elif op == "acc0_R1": r0 ^= gv
                hr0.append(r0); hr1.append(r1)
            for b, o in enumerate(outs):
                st = o["step"]; vec = xv + [hr0[st], hr1[st]]
                ov = o["const"]
                for j in o["vars"]: ov ^= vec[j]
                assert ov == ((Y[s] >> b) & 1)
        q_out.put({"tag": tag, "key": key, "sched": sched, "status": "SAT", "verified": True, "time": dt, "gates": gates, "outs": outs})

def run_task(task):
    tag, key, sched, timeout_s = task
    q = mp.Queue()
    p = mp.Process(target=_worker_reg2, args=(q, key, sched, tag))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join(5)
        res = {"tag": tag, "key": key, "sched": sched, "status": "TIMEOUT", "time": timeout_s}
    else:
        res = q.get() if not q.empty() else {"tag": tag, "key": key, "sched": sched, "status": "ERROR"}
    log(f"DONE {tag:26s} -> {res['status']:7s} in {res.get('time',0):6.2f}s")
    return res

def main():
    tasks = [
        # === GROUP 1: Din_notq21 (g0 = q19 & ~q21, k=4 remaining -> 5 CCX vs 6 CCX = -1.00 T/shot!!) ===
        # Type A (keep R0 = g0 ^ deg2(X) -> 100% guaranteed 0 extra T via b522!!):
        ("DinNQ_A1_0111", "Din_notq21", ["acc0_X", "set1", "acc1", "acc1"], 45),
        ("DinNQ_A2_01s1", "Din_notq21", ["acc0_X", "set1", "set1", "acc1"], 45),
        ("DinNQ_A3_1011", "Din_notq21", ["set1", "acc0_X", "acc1", "acc1"], 45),
        ("DinNQ_A4_1111", "Din_notq21", ["set1", "acc1", "acc1", "acc1"], 45),
        ("DinNQ_A5_0011", "Din_notq21", ["acc0_X", "acc0_X", "set1", "acc1"], 45),
        ("DinNQ_A6_1s11", "Din_notq21", ["set1", "set1", "set1", "acc1"], 45),
        # Type B (switch persistent R0 -> R1 via hmr0_set0, just like baseline!):
        ("DinNQ_B1_01s00", "Din_notq21", ["acc0_X", "set1", "hmr0_set0", "acc0_R1"], 45),
        ("DinNQ_B2_01s01", "Din_notq21", ["acc0_X", "set1", "hmr0_set0", "acc1_X"],  45),
        ("DinNQ_B3_1s010", "Din_notq21", ["set1", "hmr0_set0", "acc1_X", "acc0_R1"], 45),
        ("DinNQ_B4_11s00", "Din_notq21", ["set1", "acc1", "hmr0_set0", "acc0_R1"],   45),
        ("DinNQ_B5_11s01", "Din_notq21", ["set1", "acc1", "hmr0_set0", "acc1_X"],    45),
        ("DinNQ_B6_1s000", "Din_notq21", ["set1", "hmr0_set0", "set0_R1", "acc0_R1"],45),
        ("DinNQ_B7_1s00a", "Din_notq21", ["set1", "hmr0_set0", "acc0_R1", "acc0_R1"],45),
        # Type C (Din_not19_q21 just in case):
        ("DinN19_B4",     "Din_not19_q21", ["set1", "acc1", "hmr0_set0", "acc0_R1"], 45),
        ("DinN19_B1",     "Din_not19_q21", ["acc0_X", "set1", "hmr0_set0", "acc0_R1"], 45),

        # === GROUP 2: PhaserC_fixM (cur=8 CCX -> 2 + 5 = 7 CCX = -1.00 T/shot!!) ===
        ("PhC_B1", "PhaserC_fixM", ["set1", "acc1", "hmr0_set0", "acc0_R1", "acc0_R1"], 90),
        ("PhC_B2", "PhaserC_fixM", ["set1", "acc1", "hmr0_set0", "set0_R1", "acc0_R1"], 90),
        ("PhC_B3", "PhaserC_fixM", ["set1", "acc1", "hmr0_set0", "acc1_X",  "acc0_R1"], 90),
        ("PhC_B4", "PhaserC_fixM", ["acc0_X", "set1", "hmr0_set0", "acc0_R1", "acc0_R1"], 90),
        ("PhC_B5", "PhaserC_fixM", ["acc0_X", "set1", "hmr0_set0", "acc1_X", "acc0_R1"], 90),
        ("PhC_B6", "PhaserC_fixM", ["acc0_X", "set1", "acc1", "hmr0_set0", "acc0_R1"], 90),
        ("PhC_B7", "PhaserC_fixM", ["set1", "hmr0_set0", "acc0_R1", "set0_R1", "acc0_R1"], 90),
        ("PhC_Mnot_B1", "PhaserC_fixMnot", ["set1", "acc1", "hmr0_set0", "acc0_R1", "acc0_R1"], 90),
        ("PhC_Mnot_B6", "PhaserC_fixMnot", ["acc0_X", "set1", "acc1", "hmr0_set0", "acc0_R1"], 90),
    ]
    log(f"Launching {len(tasks)} exhaustive 2-ancilla reg2 SAT tasks across 4 CPU workers...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(run_task, tasks))
    Path("smasher_reg2_results.json").write_text(json.dumps(results, indent=2))
    log("=== SUMMARY ===")
    for r in results:
        log(f"  {r['tag']:26s}: {r['status']:7s} ({r.get('time',0):6.2f}s)")

if __name__ == "__main__":
    main()

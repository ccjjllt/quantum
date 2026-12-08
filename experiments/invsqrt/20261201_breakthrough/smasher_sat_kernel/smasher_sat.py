#!/usr/bin/env python3
"""Exact CaDiCaL SAT synthesis for <60,000 smasher targets (11-band Phaser A/B/C/D_inner + FwdDiv1_triA)."""
import json, multiprocessing as mp, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
from pysat.formula import IDPool
from pysat.solvers import Solver

DATA = {"Phaser_A_11b":{"n":7,"m":2,"in_ws":[20,28,32,33,21,26,34],"X":[9,25,41,57,73,89,105,121,5,21,37,53,69,85,101,117,1,17,33,49,65,81,97,113,14,30,46,62,78,94,110,126,10,26,42,58,74,90,106,122,6,22,38,54,70,86,102,118,2,18,34,50,66,82,98,114,12,28,44,60,76,92,108,124,8,24,40,56,72,88,104,120,4,20,36,52,68,84,100,116,0,16,32,48,64,80,96,112],"Y":[3,3,1,1,2,2,0,0,3,3,1,1,2,2,0,0,3,3,1,1,2,2,0,0,3,2,3,2,1,0,1,0,2,2,2,2,0,0,0,0,3,3,3,3,1,1,1,1,3,3,3,3,1,1,1,1,3,1,3,1,3,1,3,1,1,1,1,1,1,1,1,1,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]},"Phaser_B_11b":{"n":8,"m":2,"in_ws":[20,28,32,33,14,21,35,19],"X":[0,16,32,48,64,80,96,112,8,24,40,56,72,88,104,120,4,20,36,52,68,84,100,116,2,18,34,50,66,82,98,114,10,26,42,58,74,90,106,122,6,22,38,54,70,86,102,118,142,158,174,190,206,222,238,254,1,17,33,49,65,81,97,113,9,25,41,57,73,89,105,121,5,21,37,53,69,85,101,117,141,157,173,189,205,221,237,253],"Y":[3,3,3,3,3,3,3,3,3,3,1,1,3,3,1,1,1,1,1,1,1,1,1,1,3,3,3,3,1,1,1,1,3,3,2,2,1,1,0,0,2,2,2,2,0,0,0,0,3,3,3,3,1,1,1,1,3,1,3,1,2,0,2,0,3,1,3,1,2,0,2,0,3,1,3,1,2,0,2,0,3,1,3,1,2,0,2,0]},"Phaser_C_11b":{"n":8,"m":3,"in_ws":[20,28,32,33,10,14,21,35],"X":[11,27,43,59,75,91,107,123,139,155,171,187,203,219,235,251,7,23,39,55,71,87,103,119,135,151,167,183,199,215,231,247,1,17,33,49,65,81,97,113,129,145,161,177,193,209,225,241,13,29,45,61,77,93,109,125,141,157,173,189,205,221,237,253,9,25,41,57,73,89,105,121,137,153,169,185,201,217,233,249,5,21,37,53,69,85,101,117,133,149,165,181,197,213,229,245,2,18,34,50,66,82,98,114,130,146,162,178,194,210,226,242,14,30,46,62,78,94,110,126,142,158,174,190,206,222,238,254,10,26,42,58,74,90,106,122,138,154,170,186,202,218,234,250,6,22,38,54,70,86,102,118,134,150,166,182,198,214,230,246,0,16,32,48,64,80,96,112,128,144,160,176,192,208,224,240],"Y":[7,3,5,1,7,3,5,1,6,2,4,0,6,2,4,0,7,3,5,1,7,3,5,1,6,2,4,0,6,2,4,0,7,7,3,3,6,6,2,2,5,5,1,1,4,4,0,0,6,6,2,2,6,6,2,2,4,4,0,0,4,4,0,0,7,7,3,3,7,7,3,3,5,5,1,1,5,5,1,1,7,7,3,3,7,7,3,3,5,5,1,1,5,5,1,1,7,7,7,7,5,5,5,5,3,3,3,3,1,1,1,1,5,5,5,5,5,5,5,5,1,1,1,1,1,1,1,1,7,7,7,7,7,7,7,7,3,3,3,3,3,3,3,3,7,7,7,7,7,7,7,7,3,3,3,3,3,3,3,3,7,7,7,7,3,3,3,3,7,7,7,7,3,3,3,3]},"Phaser_D_11b":{"n":7,"m":3,"in_ws":[20,28,32,33,21,26,34],"X":[10,26,42,58,74,90,106,122,6,22,38,54,70,86,102,118,0,16,32,48,64,80,96,112,12,28,44,60,76,92,108,124,8,24,40,56,72,88,104,120,4,20,36,52,68,84,100,116,3,19,35,51,67,83,99,115,15,31,47,63,79,95,111,127,11,27,43,59,75,91,107,123,7,23,39,55,71,87,103,119,1,17,33,49,65,81,97,113],"Y":[5,5,3,3,6,6,0,0,7,6,5,4,3,2,1,0,6,6,4,4,2,2,0,0,7,7,5,5,3,3,1,1,7,7,5,5,3,3,1,1,7,3,7,3,5,1,5,1,3,3,3,3,1,1,1,1,7,7,7,7,5,5,5,5,7,7,7,7,5,5,5,5,7,5,7,5,7,5,7,5,5,5,5,5,5,5,5,5]},"FwdDiv1_triA":{"n":7,"m":3,"in_ws":[19,20,21,25,27,29,31],"X":[0,32,16,48,112,72,104,88,120,4,36,100,20,84,52,116,12,76,108,28,92,124,2,34,98,18,50,114,10,74,106,90,122,6,70,38,102,22,86,54,118,14,78,46,110,30,94,126,1,33,17,49,113,9,73,105,89,121,5,37,101,21,85,53,117,13,77,45,109,29,93,125,3,35,99,19,51,115,11,75,107,27,91,123,7,71,39,103,23,87,55,119,15,79,47,111,31,95,63,127],"Y":[7,6,1,0,5,7,6,1,0,7,3,7,1,5,6,1,0,3,0,2,6,2,7,4,5,1,6,7,0,1,6,4,0,7,5,3,1,1,7,4,3,6,4,2,0,0,6,2,5,1,7,6,5,0,7,6,1,0,5,1,7,7,5,3,1,6,3,2,0,0,6,2,5,1,5,7,4,7,6,1,6,0,4,0,5,5,1,1,7,7,3,3,4,4,0,0,6,6,2,2]},"Phaser_D_inner_11b":{"n":8,"m":3,"in_ws":[19,20,28,32,33,21,26,34],"X":[0,32,64,96,128,160,192,224,4,36,68,100,132,164,196,228,20,52,84,116,148,180,212,244,28,60,92,124,156,188,220,252,2,34,66,98,130,162,194,226,18,50,82,114,146,178,210,242,26,58,90,122,154,186,218,250,22,54,86,118,150,182,214,246,9,41,73,105,137,169,201,233,13,45,77,109,141,173,205,237,11,43,75,107,139,171,203,235],"Y":[5,5,5,5,5,5,5,5,3,3,3,3,1,1,1,1,7,7,7,7,5,5,5,5,7,7,7,7,5,5,5,5,6,6,4,4,2,2,0,0,7,7,5,5,3,3,1,1,7,7,5,5,3,3,1,1,5,5,3,3,6,6,0,0,7,5,7,5,7,5,7,5,7,3,7,3,5,1,5,1,7,6,5,4,3,2,1,0]}}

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
    pool = IDPool()
    cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    # Determine allowed input indices for each gate t depending on mode:
    # - "free": gate t can read 0..n+t-1
    # - "2anc_a": gate 0 reads 0..n-1 (deg2 -> freed by HMR+CZ); gate 1 reads 0..n (holds persistent q18);
    #             gates t>=2 read 0..n-1 AND gate 1 (index n+1) ONLY! (Every t>=2 uncomputes at 0-T!)
    # - "2anc_pre": input q19 is already at idx pre_idx; gate 0 reads 0..n-1 (writes q18, then HMR q19 frees q19!);
    #               gates t>=1 read {0..n-1}\{pre_idx} AND gate 0 (index n) ONLY!
    # - "deg2_only_plus1": gate 0 reads 0..n-1 (persistent q18); gates t>=1 read 0..n-1 AND gate 0 ONLY!
    pre_idx = None
    if mode.startswith("2anc_pre:"):
        pre_idx = int(mode.split(":")[1])

    L, R = {}, {}
    for t in range(k):
        L[(t, -1)] = pool.id()
        R[(t, -1)] = pool.id()
        if mode == "free":
            allowed = list(range(n + t))
        elif mode == "2anc_a":
            if t == 0: allowed = list(range(n))
            elif t == 1: allowed = list(range(n + 1))
            else: allowed = list(range(n)) + [n + 1]
        elif mode == "deg2_plus1":
            if t == 0: allowed = list(range(n))
            else: allowed = list(range(n)) + [n]
        elif pre_idx is not None:
            if t == 0: allowed = list(range(n))
            else: allowed = [j for j in range(n) if j != pre_idx] + [n]
        else:
            raise ValueError(mode)

        for j in range(n + t):
            if j in allowed:
                L[(t, j)] = pool.id()
                R[(t, j)] = pool.id()
            else:
                L[(t, j)] = F
                R[(t, j)] = F

        # Pivot symmetry breaking over allowed indices
        pl = {}
        for idx_pos, j in enumerate(allowed):
            v = pool.id(); pl[j] = v
            cls.append([-v, L[(t, j)]])
            for h in allowed[idx_pos + 1:]: cls.append([-v, -L[(t, h)]])
            for h in allowed[idx_pos:]: cls.append([-v, -R[(t, h)]])
        cls.append([pl[j] for j in allowed])
        cls.append([R[(t, j)] for j in allowed])

    O = {}
    for b in range(m):
        O[(b, -1)] = pool.id()
        for j in range(n + k):
            if pre_idx is not None and j == pre_idx:
                # Output Z_POW applied after q19 was freed (optional, allow if needed? Actually forbid pre_idx in O so we don't need q19 alive!)
                O[(b, j)] = F
            elif mode == "2anc_a" and j == n:
                # g_0 was freed before Z_POWs
                O[(b, j)] = F
            else:
                O[(b, j)] = pool.id()

    for s in range(N):
        xval = X[s]; yval = Y[s]
        w = [T if ((xval >> j) & 1) else F for j in range(n)]
        for t in range(k):
            l_terms = [L[(t, -1)]] + [and2(L[(t, j)], w[j]) for j in range(n + t) if L[(t, j)] != F]
            r_terms = [R[(t, -1)]] + [and2(R[(t, j)], w[j]) for j in range(n + t) if R[(t, j)] != F]
            w.append(and2(xor_list(l_terms), xor_list(r_terms)))
        for b in range(m):
            o_terms = [O[(b, -1)]] + [and2(O[(b, j)], w[j]) for j in range(n + k) if O[(b, j)] != F]
            ov = xor_list(o_terms)
            want = (yval >> b) & 1
            cls.append([ov if want else -ov])

    with Solver(name="cadical195", bootstrap_with=cls) as solver:
        sat = solver.solve()
        dt = time.time() - t0
        if not sat:
            q_out.put({"tag": tag, "key": key, "k": k, "mode": mode, "status": "UNSAT", "time": dt})
            return
        model = set(solver.get_model())
        gates = []
        for t in range(k):
            lc = int(L[(t, -1)] in model)
            rc = int(R[(t, -1)] in model)
            lm = [j for j in range(n + t) if L[(t, j)] != F and L[(t, j)] in model]
            rm = [j for j in range(n + t) if R[(t, j)] != F and R[(t, j)] in model]
            gates.append({"l_const": lc, "r_const": rc, "l_vars": lm, "r_vars": rm})
        outs = []
        for b in range(m):
            oc = int(O[(b, -1)] in model)
            om = [j for j in range(n + k) if O[(b, j)] != F and O[(b, j)] in model]
            outs.append({"const": oc, "vars": om})
        # Verify on all N states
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
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join(5)
        res = {"tag": tag, "key": key, "k": k, "mode": mode, "status": "TIMEOUT", "time": timeout_s}
    else:
        res = q.get() if not q.empty() else {"tag": tag, "key": key, "k": k, "mode": mode, "status": "ERROR"}
    log(f"DONE {tag:24s} -> {res['status']:7s} in {res.get('time',0):6.2f}s")
    return res

def main():
    # Ordered fastest / highest-leverage first!
    tasks = [
        # 1. Phaser_B_11b (cur=4 CCX, q19=q32&q33 at idx 7!): test k=3 (2anc & free) and k=2 (free)!
        ("PhaserB_k3_2anc",     "Phaser_B_11b",       3, "2anc_pre:7", 90),
        ("PhaserB_k3_free",     "Phaser_B_11b",       3, "free",       90),
        ("PhaserB_k2_free",     "Phaser_B_11b",       2, "free",       60),
        # 2. Phaser_A_11b (cur=5 CCX): test k=4 (2anc & free) and k=3 (free)!
        ("PhaserA_k4_2anc",     "Phaser_A_11b",       4, "2anc_a",     120),
        ("PhaserA_k4_deg2p1",   "Phaser_A_11b",       4, "deg2_plus1", 90),
        ("PhaserA_k4_free",     "Phaser_A_11b",       4, "free",       120),
        ("PhaserA_k3_free",     "Phaser_A_11b",       3, "free",       90),
        # 3. FwdDiv1_triA (cur=5 CCX, 5 clean ancillas!): test k=4 (free)!
        ("FwdDiv1_triA_k4",     "FwdDiv1_triA",       4, "free",       180),
        # 4. Phaser_D_inner_11b (cur=6 CCX, q19=q32&~q33 at idx 0!): test k=5 (2anc & free) and k=4 (free)!
        ("PhaserDin_k5_2anc",   "Phaser_D_inner_11b", 5, "2anc_pre:0", 150),
        ("PhaserDin_k5_free",   "Phaser_D_inner_11b", 5, "free",       150),
        ("PhaserDin_k4_free",   "Phaser_D_inner_11b", 4, "free",       120),
        # 5. Phaser_C_11b (cur=8 CCX): test k=7 (2anc), k=6 (2anc & free)!
        ("PhaserC_k7_2anc",     "Phaser_C_11b",       7, "2anc_a",     180),
        ("PhaserC_k6_2anc",     "Phaser_C_11b",       6, "2anc_a",     180),
        ("PhaserC_k6_free",     "Phaser_C_11b",       6, "free",       180),
    ]
    log(f"Launching {len(tasks)} <60k smasher SAT tasks across 4 CPU workers...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(run_task, tasks))
    Path("smasher_sat_results.json").write_text(json.dumps(results, indent=2))
    log("=== SUMMARY ===")
    for r in results:
        log(f"  {r['tag']:24s}: {r['status']:7s} ({r.get('time',0):6.2f}s)")

if __name__ == "__main__":
    main()

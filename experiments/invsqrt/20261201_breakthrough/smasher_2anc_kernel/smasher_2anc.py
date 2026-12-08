#!/usr/bin/env python3
"""Exact 2-ancilla register-machine + fixed-seed CaDiCaL SAT for <60,000 smasher targets."""
import json, multiprocessing as mp, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
from pysat.formula import IDPool
from pysat.solvers import Solver

DATA = {"Din_full":{"n":8,"m":3,"X":[0,32,64,96,128,160,192,224,4,36,68,100,132,164,196,228,20,52,84,116,148,180,212,244,28,60,92,124,156,188,220,252,2,34,66,98,130,162,194,226,18,50,82,114,146,178,210,242,26,58,90,122,154,186,218,250,22,54,86,118,150,182,214,246,9,41,73,105,137,169,201,233,13,45,77,109,141,173,205,237,11,43,75,107,139,171,203,235],"Y":[5,5,5,5,5,5,5,5,3,3,3,3,1,1,1,1,7,7,7,7,5,5,5,5,7,7,7,7,5,5,5,5,6,6,4,4,2,2,0,0,7,7,5,5,3,3,1,1,7,7,5,5,3,3,1,1,5,5,3,3,6,6,0,0,7,5,7,5,7,5,7,5,7,3,7,3,5,1,5,1,7,6,5,4,3,2,1,0]},"Din_fixg0":{"n":8,"m":3,"X":[0,16,32,48,64,80,96,112,2,18,34,50,66,82,98,114,10,26,42,58,74,90,106,122,14,30,46,62,78,94,110,126,1,17,33,49,65,81,97,113,9,25,41,57,73,89,105,121,13,29,45,61,77,93,109,125,11,27,43,59,75,91,107,123,4,148,36,180,68,212,100,244,6,150,38,182,70,214,102,246,5,149,37,181,69,213,101,245],"Y":[5,5,5,5,5,5,5,5,3,3,3,3,1,1,1,1,7,7,7,7,5,5,5,5,7,7,7,7,5,5,5,5,6,6,4,4,2,2,0,0,7,7,5,5,3,3,1,1,7,7,5,5,3,3,1,1,5,5,3,3,6,6,0,0,7,5,7,5,7,5,7,5,7,3,7,3,5,1,5,1,7,6,5,4,3,2,1,0]},"Din_satg0":{"n":8,"m":3,"X":[128,16,160,48,192,80,224,112,130,18,162,50,194,82,226,114,138,26,170,58,202,90,234,122,142,30,174,62,206,94,238,126,1,145,33,177,65,209,97,241,9,153,41,185,73,217,105,249,13,157,45,189,77,221,109,253,11,155,43,187,75,219,107,251,4,20,36,52,68,84,100,116,6,22,38,54,70,86,102,118,5,21,37,53,69,85,101,117],"Y":[5,5,5,5,5,5,5,5,3,3,3,3,1,1,1,1,7,7,7,7,5,5,5,5,7,7,7,7,5,5,5,5,6,6,4,4,2,2,0,0,7,7,5,5,3,3,1,1,7,7,5,5,3,3,1,1,5,5,3,3,6,6,0,0,7,5,7,5,7,5,7,5,7,3,7,3,5,1,5,1,7,6,5,4,3,2,1,0]},"PhaserC_fixM":{"n":9,"m":3,"X":[11,27,43,59,75,91,107,123,139,155,171,187,203,219,235,251,7,23,39,55,71,87,103,119,135,151,167,183,199,215,231,247,1,17,33,49,321,337,353,369,129,145,161,177,449,465,481,497,269,285,301,317,333,349,365,381,397,413,429,445,461,477,493,509,9,25,41,57,73,89,105,121,137,153,169,185,201,217,233,249,5,21,37,53,69,85,101,117,133,149,165,181,197,213,229,245,2,18,34,50,322,338,354,370,130,146,162,178,450,466,482,498,270,286,302,318,334,350,366,382,398,414,430,446,462,478,494,510,10,26,42,58,74,90,106,122,138,154,170,186,202,218,234,250,6,22,38,54,70,86,102,118,134,150,166,182,198,214,230,246,0,16,32,48,320,336,352,368,128,144,160,176,448,464,480,496],"Y":[7,3,5,1,7,3,5,1,6,2,4,0,6,2,4,0,7,3,5,1,7,3,5,1,6,2,4,0,6,2,4,0,7,7,3,3,6,6,2,2,5,5,1,1,4,4,0,0,6,6,2,2,6,6,2,2,4,4,0,0,4,4,0,0,7,7,3,3,7,7,3,3,5,5,1,1,5,5,1,1,7,7,3,3,7,7,3,3,5,5,1,1,5,5,1,1,7,7,7,7,5,5,5,5,3,3,3,3,1,1,1,1,5,5,5,5,5,5,5,5,1,1,1,1,1,1,1,1,7,7,7,7,7,7,7,7,3,3,3,3,3,3,3,3,7,7,7,7,7,7,7,7,3,3,3,3,3,3,3,3,7,7,7,7,3,3,3,3,7,7,7,7,3,3,3,3]},"PhaserA_full":{"n":7,"m":2,"X":[9,25,41,57,73,89,105,121,5,21,37,53,69,85,101,117,1,17,33,49,65,81,97,113,14,30,46,62,78,94,110,126,10,26,42,58,74,90,106,122,6,22,38,54,70,86,102,118,2,18,34,50,66,82,98,114,12,28,44,60,76,92,108,124,8,24,40,56,72,88,104,120,4,20,36,52,68,84,100,116,0,16,32,48,64,80,96,112],"Y":[3,3,1,1,2,2,0,0,3,3,1,1,2,2,0,0,3,3,1,1,2,2,0,0,3,2,3,2,1,0,1,0,2,2,2,2,0,0,0,0,3,3,3,3,1,1,1,1,3,3,3,3,1,1,1,1,3,1,3,1,3,1,3,1,1,1,1,1,1,1,1,1,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]},"PhaserA_fixM1":{"n":8,"m":2,"X":[137,153,169,185,201,217,233,249,5,21,37,53,69,85,101,117,1,17,33,49,65,81,97,113,14,158,46,190,78,222,110,254,138,154,170,186,202,218,234,250,6,22,38,54,70,86,102,118,2,18,34,50,66,82,98,114,12,156,44,188,76,220,108,252,136,152,168,184,200,216,232,248,4,20,36,52,68,84,100,116,0,16,32,48,64,80,96,112],"Y":[3,3,1,1,2,2,0,0,3,3,1,1,2,2,0,0,3,3,1,1,2,2,0,0,3,2,3,2,1,0,1,0,2,2,2,2,0,0,0,0,3,3,3,3,1,1,1,1,3,3,3,3,1,1,1,1,3,1,3,1,3,1,3,1,1,1,1,1,1,1,1,1,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3]},"triA_full":{"n":7,"m":3,"X":[0,32,16,48,112,72,104,88,120,4,36,100,20,84,52,116,12,76,108,28,92,124,2,34,98,18,50,114,10,74,106,90,122,6,70,38,102,22,86,54,118,14,78,46,110,30,94,126,1,33,17,49,113,9,73,105,89,121,5,37,101,21,85,53,117,13,77,45,109,29,93,125,3,35,99,19,51,115,11,75,107,27,91,123,7,71,39,103,23,87,55,119,15,79,47,111,31,95,63,127],"Y":[7,6,1,0,5,7,6,1,0,7,3,7,1,5,6,1,0,3,0,2,6,2,7,4,5,1,6,7,0,1,6,4,0,7,5,3,1,1,7,4,3,6,4,2,0,0,6,2,5,1,7,6,5,0,7,6,1,0,5,1,7,7,5,3,1,6,3,2,0,0,6,2,5,1,5,7,4,7,6,1,6,0,4,0,5,5,1,1,7,7,3,3,4,4,0,0,6,6,2,2]},"triA_fix1":{"n":8,"m":3,"X":[0,32,16,48,112,72,104,88,120,4,36,100,20,84,52,116,12,76,108,28,92,124,2,34,226,18,50,242,10,202,234,218,250,6,198,38,230,22,214,54,246,14,206,46,238,30,222,254,1,33,17,49,241,9,201,233,217,249,5,37,229,21,213,53,245,13,205,45,237,29,221,253,3,35,99,19,51,115,11,75,107,27,91,123,7,71,39,103,23,87,55,119,15,79,47,111,31,95,63,127],"Y":[7,6,1,0,5,7,6,1,0,7,3,7,1,5,6,1,0,3,0,2,6,2,7,4,5,1,6,7,0,1,6,4,0,7,5,3,1,1,7,4,3,6,4,2,0,0,6,2,5,1,7,6,5,0,7,6,1,0,5,1,7,7,5,3,1,6,3,2,0,0,6,2,5,1,5,7,4,7,6,1,6,0,4,0,5,5,1,1,7,7,3,3,4,4,0,0,6,6,2,2]},"triA_fix4":{"n":8,"m":3,"X":[0,32,16,48,112,72,104,88,120,4,36,100,20,84,52,116,140,204,236,156,220,252,2,34,98,18,50,114,138,202,234,218,250,6,70,38,102,22,86,54,118,14,78,46,110,30,94,126,1,33,17,49,113,9,73,105,89,121,5,37,101,21,85,53,117,141,205,173,237,157,221,253,3,35,99,19,51,115,139,203,235,155,219,251,7,71,39,103,23,87,55,119,15,79,47,111,31,95,63,127],"Y":[7,6,1,0,5,7,6,1,0,7,3,7,1,5,6,1,0,3,0,2,6,2,7,4,5,1,6,7,0,1,6,4,0,7,5,3,1,1,7,4,3,6,4,2,0,0,6,2,5,1,7,6,5,0,7,6,1,0,5,1,7,7,5,3,1,6,3,2,0,0,6,2,5,1,5,7,4,7,6,1,6,0,4,0,5,5,1,1,7,7,3,3,4,4,0,0,6,6,2,2]}}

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

def _worker_free(q_out, key, k, mode, tag):
    """Standard MC-SAT (free DAG or no-q19-after-g0)."""
    t0 = time.time()
    spec = DATA[key]
    X, Y, n, m = spec["X"], spec["Y"], spec["n"], spec["m"]
    N = len(X)
    pool = IDPool(); cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    L, R = {}, {}
    for t in range(k):
        L[(t, -1)] = pool.id(); R[(t, -1)] = pool.id()
        if mode == "free":
            allowed = list(range(n + t))
        elif mode == "no0_after_g0":
            allowed = list(range(n)) if t == 0 else [j for j in range(1, n + t)]
        elif mode == "g0_q19_lin":
            # g0 = (q19 ^ rc) & L0(X_no_q19), then g1..g_{k-1} free without q19!
            if t == 0:
                allowed = list(range(1, n))
                for j in range(n):
                    L[(0, j)] = pool.id() if j >= 1 else F
                    R[(0, j)] = T if j == 0 else F
                cls.append([L[(0, j)] for j in range(1, n)])
                continue
            else:
                allowed = list(range(1, n + t))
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
            if mode in ("no0_after_g0", "g0_q19_lin") and j == 0:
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
            lc = int(L[(t, -1)] in model)
            rc = int(R[(t, -1)] in model)
            lm = [j for j in range(n + t) if L[(t, j)] != F and (L[(t, j)] == T or L[(t, j)] in model)]
            rm = [j for j in range(n + t) if R[(t, j)] != F and (R[(t, j)] == T or R[(t, j)] in model)]
            gates.append({"l_const": lc, "r_const": rc, "l_vars": lm, "r_vars": rm})
        outs = []
        for b in range(m):
            oc = int(O[(b, -1)] in model)
            om = [j for j in range(n + k) if O[(b, j)] != F and O[(b, j)] in model]
            outs.append({"const": oc, "vars": om})
        # Verify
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

def _worker_reg2(q_out, key, sched, tag):
    """Exact 2-ancilla register-machine SAT!
    Inputs: X[0..n_base-1], plus initial R0 = X[n_base] (if has_seed else 0), R1 = 0.
    `sched` is a list of step ops:
      - "acc0_X": R0 ^= L(X) & R(X)              (keeps R0 = seed ^ sum deg2(X)!)
      - "set1":   HMR R1; R1 = L(X, R0) & R(X, R0)
      - "acc1":   R1 ^= L(X, R0) & R(X, R0)      (keeps R1 deg2 in (X, R0)!)
      - "hmr0_set0": HMR R0; R0 = L(X, R1) & R(X, R1)  (switches persistent wire from R0 -> R1!)
      - "acc0_R1":   R0 ^= L(X, R1) & R(X, R1)
      - "acc1_X":    R1 ^= L(X) & R(X)
    Each Z_POW output O[b] can be emitted at ANY step t (after step t completes) as aff(1, X, R0_t, R1_t)!
    """
    t0 = time.time()
    spec = DATA[key]
    X, Y, n, m = spec["X"], spec["Y"], spec["n"], spec["m"]
    # Last input idx (n-1) is seed R0! Base inputs are 0..n-2.
    n_base = n - 1
    N = len(X)
    K = len(sched)
    pool = IDPool(); cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    # Gate vars: each step t has L(t, -1..n_base+1) where idx n_base = live persistent reg (R0 or R1)
    L, R = {}, {}
    uses_other = []
    for t, op in enumerate(sched):
        L[(t, -1)] = pool.id(); R[(t, -1)] = pool.id()
        use_p = op in ("set1", "acc1", "hmr0_set0", "acc0_R1")
        uses_other.append(use_p)
        allowed = list(range(n_base + (1 if use_p else 0)))
        for j in range(n_base + 1):
            if j in allowed:
                L[(t, j)] = pool.id(); R[(t, j)] = pool.id()
            else:
                L[(t, j)] = F; R[(t, j)] = F
        # Symmetry break L > R
        pl = {}
        for ip, j in enumerate(allowed):
            v = pool.id(); pl[j] = v
            cls.append([-v, L[(t, j)]])
            for h in allowed[ip + 1:]: cls.append([-v, -L[(t, h)]])
            for h in allowed[ip:]: cls.append([-v, -R[(t, h)]])
        cls.append([pl[j] for j in allowed])
        cls.append([R[(t, j)] for j in allowed])

    # Output selection: each output b picks ONE step t in 0..K-1 (one-hot P[b, t]) and affine coeffs over (1, X, R0_t, R1_t)
    P = {}
    O = {}
    for b in range(m):
        for t in range(K):
            P[(b, t)] = pool.id()
        # At least one & at most one step
        cls.append([P[(b, t)] for t in range(K)])
        for t1 in range(K):
            for t2 in range(t1 + 1, K):
                cls.append([-P[(b, t1)], -P[(b, t2)]])
        O[(b, -1)] = pool.id()
        for j in range(n_base + 2):  # 0..n_base-1 = X, n_base = R0, n_base+1 = R1
            O[(b, j)] = pool.id()

    for s in range(N):
        xval, yval = X[s], Y[s]
        x_lits = [T if ((xval >> j) & 1) else F for j in range(n_base)]
        r0 = T if ((xval >> n_base) & 1) else F
        r1 = F
        hist_r0, hist_r1 = [], []
        for t, op in enumerate(sched):
            if op == "acc0_X":
                in_lits = x_lits
            elif op in ("set1", "acc1"):
                in_lits = x_lits + [r0]
            elif op in ("hmr0_set0", "acc0_R1"):
                in_lits = x_lits + [r1]
            elif op == "acc1_X":
                in_lits = x_lits
            else:
                raise ValueError(op)
            lt = [L[(t, -1)]] + [and2(L[(t, j)], in_lits[j]) for j in range(len(in_lits)) if L[(t, j)] != F]
            rt = [R[(t, -1)]] + [and2(R[(t, j)], in_lits[j]) for j in range(len(in_lits)) if R[(t, j)] != F]
            g = and2(xor_list(lt), xor_list(rt))
            if op == "acc0_X":
                r0 = xor2(r0, g)
            elif op == "set1":
                r1 = g
            elif op == "acc1":
                r1 = xor2(r1, g)
            elif op == "hmr0_set0":
                r0 = g
            elif op == "acc0_R1":
                r0 = xor2(r0, g)
            elif op == "acc1_X":
                r1 = xor2(r1, g)
            hist_r0.append(r0); hist_r1.append(r1)

        # For each output b, enforce at its chosen step t: aff(1, X, r0_t, r1_t) == want!
        for b in range(m):
            want = (yval >> b) & 1
            base_xor = xor_list([O[(b, -1)]] + [and2(O[(b, j)], x_lits[j]) for j in range(n_base)])
            for t in range(K):
                ov_t = xor_list([base_xor, and2(O[(b, n_base)], hist_r0[t]), and2(O[(b, n_base + 1)], hist_r1[t])])
                # P[b, t] => (ov_t == want)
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
                in_v = xv if op in ("acc0_X", "acc1_X") else (xv + [r0] if op in ("set1", "acc1") else xv + [r1])
                lv = g["l_const"]
                for j in g["l_vars"]: lv ^= in_v[j]
                rv = g["r_const"]
                for j in g["r_vars"]: rv ^= in_v[j]
                gv = lv & rv
                if op == "acc0_X": r0 ^= gv
                elif op == "set1": r1 = gv
                elif op == "acc1": r1 ^= gv
                elif op == "hmr0_set0": r0 = gv
                elif op == "acc0_R1": r0 ^= gv
                elif op == "acc1_X": r1 ^= gv
                hr0.append(r0); hr1.append(r1)
            for b, o in enumerate(outs):
                st = o["step"]
                vec = xv + [hr0[st], hr1[st]]
                ov = o["const"]
                for j in o["vars"]: ov ^= vec[j]
                assert ov == ((Y[s] >> b) & 1)
        q_out.put({"tag": tag, "key": key, "sched": sched, "status": "SAT", "verified": True, "time": dt, "gates": gates, "outs": outs})

def run_task(task):
    kind = task[0]
    tag = task[1]
    timeout_s = task[-1]
    q = mp.Queue()
    if kind == "free":
        _, tag, key, k, mode, timeout_s = task
        p = mp.Process(target=_worker_free, args=(q, key, k, mode, tag))
    else:
        _, tag, key, sched, timeout_s = task
        p = mp.Process(target=_worker_reg2, args=(q, key, sched, tag))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join(5)
        res = {"tag": tag, "status": "TIMEOUT", "time": timeout_s}
    else:
        res = q.get() if not q.empty() else {"tag": tag, "status": "ERROR"}
    log(f"DONE {tag:26s} -> {res['status']:7s} in {res.get('time',0):6.2f}s")
    return res

def main():
    tasks = [
        # --- GROUP 1: Phaser_D_inner (cur=6 CCX -> target 5 CCX = -1.00 T/shot -> 59,969!!) ---
        # 1a. Fix g0 = q19&q21 (0 extra T via b522!), solve k=4 remaining gates!
        ("free", "Din_fixg0_k4_free",     "Din_fixg0",     4, "free",         90),
        ("reg2", "Din_fixg0_k4_regA1",    "Din_fixg0",     ["acc0_X", "set1", "acc1", "acc1"], 90),
        ("reg2", "Din_fixg0_k4_regA2",    "Din_fixg0",     ["acc0_X", "set1", "set1", "acc1"], 90),
        ("reg2", "Din_fixg0_k4_regB1",    "Din_fixg0",     ["acc0_X", "set1", "hmr0_set0", "acc0_R1"], 90),
        ("reg2", "Din_fixg0_k4_regB2",    "Din_fixg0",     ["acc0_X", "set1", "hmr0_set0", "acc1_X"],  90),
        ("reg2", "Din_fixg0_k4_regB3",    "Din_fixg0",     ["set1", "hmr0_set0", "acc1_X", "acc0_R1"], 90),
        # 1b. Fix g0 = (~q19)&(1^q20^q21) (from our SAT hit!), solve k=4 remaining gates WITHOUT q19!
        ("free", "Din_satg0_k4_free",     "Din_satg0",     4, "free",         90),
        ("reg2", "Din_satg0_k4_regB1",    "Din_satg0",     ["acc0_X", "set1", "hmr0_set0", "acc0_R1"], 90),
        ("reg2", "Din_satg0_k4_regB3",    "Din_satg0",     ["set1", "hmr0_set0", "acc1_X", "acc0_R1"], 90),
        # 1c. General g0 = (q19^rc)&L0(X_no_q19), then 4 gates WITHOUT q19!
        ("free", "Din_g0lin_k5_no19",     "Din_full",      5, "g0_q19_lin",  150),
        ("free", "Din_no19_after_g0_k5",  "Din_full",      5, "no0_after_g0",150),

        # --- GROUP 2: Phaser_C_11b (cur=8 CCX -> fix 2-CCX mask M, solve 5 CCX = 7 total -> -1.00 T/shot!) ---
        ("free", "PhaserC_fixM_k5_free",  "PhaserC_fixM",  5, "free",        150),
        ("reg2", "PhaserC_fixM_k5_regA",  "PhaserC_fixM",  ["acc0_X", "set1", "acc1", "set1", "acc1"], 120),
        ("reg2", "PhaserC_fixM_k5_regB",  "PhaserC_fixM",  ["acc0_X", "set1", "acc0_X", "acc1", "acc1"], 120),

        # --- GROUP 3: Phaser_A_11b (cur=5 CCX -> fix 2-CCX M1, solve 2 CCX = 4 total -> -1.00 T/shot!) ---
        ("free", "PhaserA_fixM1_k2_free", "PhaserA_fixM1", 2, "free",         30),

        # --- GROUP 4: FwdDiv1_triA (cur=5 CCX -> fix g0, solve 3 CCX = 4 total -> -0.50..-1.00 T/shot!) ---
        ("free", "triA_fix1_k3_free",     "triA_fix1",     3, "free",         90),
        ("free", "triA_fix4_k3_free",     "triA_fix4",     3, "free",         90),
    ]
    log(f"Launching {len(tasks)} targeted 2-ancilla & fixed-seed SAT tasks across 4 CPU workers...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(run_task, tasks))
    Path("smasher_2anc_results.json").write_text(json.dumps(results, indent=2))
    log("=== SUMMARY ===")
    for r in results:
        log(f"  {r['tag']:26s}: {r['status']:7s} ({r.get('time',0):6.2f}s)")

if __name__ == "__main__":
    main()

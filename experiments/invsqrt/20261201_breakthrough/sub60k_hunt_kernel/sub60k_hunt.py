#!/usr/bin/env python3
"""Sub-60k hunt: exact MC synthesis (Q4_full, s12_fwd slices) + 2-ancilla register-machine
CaDiCaL SAT (Din_notq21, Din_not19_q21, PhaserC_fixM, blk56_w2).

Kaggle CPU kernel: 4 thread workers, one mp.Process per task with a hard wall-clock timeout,
results saved incrementally to /kaggle/working/sub60k_hunt_results.json.
"""
import json, multiprocessing as mp, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
from pysat.formula import IDPool
from pysat.solvers import Solver

DATA = {
    # --- from smasher_reg2.py (2-ancilla register machine) ---
    "Din_notq21": {"n": 8, "m": 3, "X": [0, 16, 32, 48, 64, 80, 96, 112, 2, 18, 34, 50, 66, 82, 98, 114, 10, 26, 42, 58, 74, 90, 106, 122, 14, 30, 46, 62, 78, 94, 110, 126, 1, 17, 33, 49, 65, 81, 97, 113, 9, 25, 41, 57, 73, 89, 105, 121, 13, 29, 45, 61, 77, 93, 109, 125, 11, 27, 43, 59, 75, 91, 107, 123, 132, 20, 164, 52, 196, 84, 228, 116, 134, 22, 166, 54, 198, 86, 230, 118, 133, 21, 165, 53, 197, 85, 229, 117], "Y": [5, 5, 5, 5, 5, 5, 5, 5, 3, 3, 3, 3, 1, 1, 1, 1, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 6, 6, 4, 4, 2, 2, 0, 0, 7, 7, 5, 5, 3, 3, 1, 1, 7, 7, 5, 5, 3, 3, 1, 1, 5, 5, 3, 3, 6, 6, 0, 0, 7, 5, 7, 5, 7, 5, 7, 5, 7, 3, 7, 3, 5, 1, 5, 1, 7, 6, 5, 4, 3, 2, 1, 0]},
    "Din_not19_q21": {"n": 8, "m": 3, "X": [0, 144, 32, 176, 64, 208, 96, 240, 2, 146, 34, 178, 66, 210, 98, 242, 10, 154, 42, 186, 74, 218, 106, 250, 14, 158, 46, 190, 78, 222, 110, 254, 1, 145, 33, 177, 65, 209, 97, 241, 9, 153, 41, 185, 73, 217, 105, 249, 13, 157, 45, 189, 77, 221, 109, 253, 11, 155, 43, 187, 75, 219, 107, 251, 4, 20, 36, 52, 68, 84, 100, 116, 6, 22, 38, 54, 70, 86, 102, 118, 5, 21, 37, 53, 69, 85, 101, 117], "Y": [5, 5, 5, 5, 5, 5, 5, 5, 3, 3, 3, 3, 1, 1, 1, 1, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 6, 6, 4, 4, 2, 2, 0, 0, 7, 7, 5, 5, 3, 3, 1, 1, 7, 7, 5, 5, 3, 3, 1, 1, 5, 5, 3, 3, 6, 6, 0, 0, 7, 5, 7, 5, 7, 5, 7, 5, 7, 3, 7, 3, 5, 1, 5, 1, 7, 6, 5, 4, 3, 2, 1, 0]},
    "PhaserC_fixM": {"n": 9, "m": 3, "X": [11, 27, 43, 59, 75, 91, 107, 123, 139, 155, 171, 187, 203, 219, 235, 251, 7, 23, 39, 55, 71, 87, 103, 119, 135, 151, 167, 183, 199, 215, 231, 247, 1, 17, 33, 49, 321, 337, 353, 369, 129, 145, 161, 177, 449, 465, 481, 497, 269, 285, 301, 317, 333, 349, 365, 381, 397, 413, 429, 445, 461, 477, 493, 509, 9, 25, 41, 57, 73, 89, 105, 121, 137, 153, 169, 185, 201, 217, 233, 249, 5, 21, 37, 53, 69, 85, 101, 117, 133, 149, 165, 181, 197, 213, 229, 245, 2, 18, 34, 50, 322, 338, 354, 370, 130, 146, 162, 178, 450, 466, 482, 498, 270, 286, 302, 318, 334, 350, 366, 382, 398, 414, 430, 446, 462, 478, 494, 510, 10, 26, 42, 58, 74, 90, 106, 122, 138, 154, 170, 186, 202, 218, 234, 250, 6, 22, 38, 54, 70, 86, 102, 118, 134, 150, 166, 182, 198, 214, 230, 246, 0, 16, 32, 48, 320, 336, 352, 368, 128, 144, 160, 176, 448, 464, 480, 496], "Y": [7, 3, 5, 1, 7, 3, 5, 1, 6, 2, 4, 0, 6, 2, 4, 0, 7, 3, 5, 1, 7, 3, 5, 1, 6, 2, 4, 0, 6, 2, 4, 0, 7, 7, 3, 3, 6, 6, 2, 2, 5, 5, 1, 1, 4, 4, 0, 0, 6, 6, 2, 2, 6, 6, 2, 2, 4, 4, 0, 0, 4, 4, 0, 0, 7, 7, 3, 3, 7, 7, 3, 3, 5, 5, 1, 1, 5, 5, 1, 1, 7, 7, 3, 3, 7, 7, 3, 3, 5, 5, 1, 1, 5, 5, 1, 1, 7, 7, 7, 7, 5, 5, 5, 5, 3, 3, 3, 3, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5, 5, 5, 1, 1, 1, 1, 1, 1, 1, 1, 7, 7, 7, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 3, 3, 3, 3, 7, 7, 7, 7, 3, 3, 3, 3]},
    "PhaserC_fixMnot": {"n": 9, "m": 3, "X": [11, 27, 43, 59, 75, 91, 107, 123, 139, 155, 171, 187, 203, 219, 235, 251, 7, 23, 39, 55, 71, 87, 103, 119, 135, 151, 167, 183, 199, 215, 231, 247, 257, 273, 289, 305, 65, 81, 97, 113, 385, 401, 417, 433, 193, 209, 225, 241, 269, 285, 301, 317, 333, 349, 365, 381, 397, 413, 429, 445, 461, 477, 493, 509, 9, 25, 41, 57, 73, 89, 105, 121, 137, 153, 169, 185, 201, 217, 233, 249, 5, 21, 37, 53, 69, 85, 101, 117, 133, 149, 165, 181, 197, 213, 229, 245, 258, 274, 290, 306, 66, 82, 98, 114, 386, 402, 418, 434, 194, 210, 226, 242, 270, 286, 302, 318, 334, 350, 366, 382, 398, 414, 430, 446, 462, 478, 494, 510, 10, 26, 42, 58, 74, 90, 106, 122, 138, 154, 170, 186, 202, 218, 234, 250, 6, 22, 38, 54, 70, 86, 102, 118, 134, 150, 166, 182, 198, 214, 230, 246, 256, 272, 288, 304, 64, 80, 96, 112, 384, 400, 416, 432, 192, 208, 224, 240], "Y": [7, 3, 5, 1, 7, 3, 5, 1, 6, 2, 4, 0, 6, 2, 4, 0, 7, 3, 5, 1, 7, 3, 5, 1, 6, 2, 4, 0, 6, 2, 4, 0, 7, 7, 3, 3, 6, 6, 2, 2, 5, 5, 1, 1, 4, 4, 0, 0, 6, 6, 2, 2, 6, 6, 2, 2, 4, 4, 0, 0, 4, 4, 0, 0, 7, 7, 3, 3, 7, 7, 3, 3, 5, 5, 1, 1, 5, 5, 1, 1, 7, 7, 3, 3, 7, 7, 3, 3, 5, 5, 1, 1, 5, 5, 1, 1, 7, 7, 7, 7, 5, 5, 5, 5, 3, 3, 3, 3, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5, 5, 5, 1, 1, 1, 1, 1, 1, 1, 1, 7, 7, 7, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 3, 3, 3, 3, 7, 7, 7, 7, 3, 3, 3, 3]},
    # --- from sub60k_hunt_data.json (MC targets and blk56) ---
    "s12_fwd": {"n": 6, "m": 4, "X": [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63], "Y": [7, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 9, 10, 10, 10, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 13, 14, 14, 14, 14, 15, 15, 15, 15, 8, 8, 8, 8, 9, 9, 9]},
    "Q4_full": {"n": 6, "m": 1, "X": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63], "Y": [1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0]},
    "blk56_w2": {"n": 8, "m": 5, "X": [0, 4, 8, 16, 32, 64, 128, 12, 20, 36, 68, 132, 24, 40, 72, 136, 48, 80, 144, 96, 160, 192, 1, 5, 9, 17, 33, 65, 129, 13, 21, 37, 69, 133, 25, 41, 73, 137, 49, 81, 145, 97, 161, 193, 2, 6, 10, 18, 34, 66, 130, 14, 22, 38, 70, 134, 26, 42, 74, 138, 50, 82, 146, 98, 162, 194, 3, 7, 11, 19, 35, 67, 131, 15, 23, 39, 71, 135, 27, 43, 75, 139, 51, 83, 147, 99, 163, 195], "Y": [31, 30, 29, 27, 23, 31, 15, 28, 26, 22, 30, 14, 25, 21, 29, 13, 19, 27, 11, 23, 7, 15, 31, 29, 27, 23, 15, 30, 31, 25, 21, 13, 28, 29, 19, 11, 26, 27, 7, 22, 23, 14, 15, 30, 31, 26, 23, 15, 31, 29, 31, 18, 10, 26, 24, 26, 7, 23, 21, 23, 15, 13, 15, 29, 31, 29, 31, 23, 15, 29, 31, 26, 31, 7, 21, 23, 18, 23, 13, 15, 10, 15, 29, 24, 29, 26, 31, 26]},
}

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

REG2_X_OPS = ("acc0_X", "set1_X", "acc1_X", "set0_X")           # gate sees X only
REG2_P_OPS = ("set1", "acc1", "hmr0_set0", "set0_R1", "acc0_R1")  # gate sees X + persistent register

def _worker_reg2(q_out, key, sched, tag, init_r0_zero=False, n_base=None):
    """Exact 2-ancilla (R0, R1) quantum register-machine SAT.
    Ops:
      - "acc0_X":    R0 ^= L(X) & R(X)
      - "set1_X":    HMR R1; R1 = L(X) & R(X)
      - "set1":      HMR R1; R1 = L(X, R0) & R(X, R0)
      - "acc1":      R1 ^= L(X, R0) & R(X, R0)
      - "acc1_X":    R1 ^= L(X) & R(X)
      - "hmr0_set0": HMR R0; R0 = L(X, R1) & R(X, R1)
      - "set0_R1":   HMR R0; R0 = L(X, R1) & R(X, R1)  (alias)
      - "set0_X":    HMR R0; R0 = L(X) & R(X)          (X-only, no persistent R1)
      - "acc0_R1":   R0 ^= L(X, R1) & R(X, R1)
    n_base = number of X wires consumed (default n-1: the top X bit carries the initial R0).
    init_r0_zero=True starts from R0 = R1 = 0 instead of R0 = top X bit (needs n_base = n).
    Note: Every HMR R1 while R0 persistent is 0-T CZ(X, R0); every HMR R0 after switch while R1 persistent is 0-T CZ(X, R1)!
    """
    t0 = time.time()
    spec = DATA[key]
    X, Y, n, m = spec["X"], spec["Y"], spec["n"], spec["m"]
    if n_base is None:
        n_base = n - 1
    N = len(X)
    K = len(sched)
    pool = IDPool(); cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    L, R = {}, {}
    for t, op in enumerate(sched):
        L[(t, -1)] = pool.id(); R[(t, -1)] = pool.id()
        use_p = op in REG2_P_OPS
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
        r0 = F if init_r0_zero else (T if ((xval >> n_base) & 1) else F)
        r1 = F
        hist_r0, hist_r1 = [], []
        for t, op in enumerate(sched):
            if op in REG2_X_OPS:
                in_lits = x_lits
            elif op in ("set1", "acc1"):
                in_lits = x_lits + [r0]
            elif op in REG2_P_OPS:
                in_lits = x_lits + [r1]
            else:
                raise ValueError(op)
            lt = [L[(t, -1)]] + [and2(L[(t, j)], in_lits[j]) for j in range(len(in_lits)) if L[(t, j)] != F]
            rt = [R[(t, -1)]] + [and2(R[(t, j)], in_lits[j]) for j in range(len(in_lits)) if R[(t, j)] != F]
            g = and2(xor_list(lt), xor_list(rt))
            if op == "acc0_X": r0 = xor2(r0, g)
            elif op in ("set1", "set1_X"): r1 = g
            elif op in ("acc1", "acc1_X"): r1 = xor2(r1, g)
            elif op in ("hmr0_set0", "set0_R1", "set0_X"): r0 = g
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
            r0 = 0 if init_r0_zero else (X[s] >> n_base) & 1
            r1 = 0
            hr0, hr1 = [], []
            for g in gates:
                op = g["op"]
                in_v = xv if op in REG2_X_OPS else (xv + [r0] if op in ("set1", "acc1") else xv + [r1])
                lv = g["l_const"]
                for j in g["l_vars"]: lv ^= in_v[j]
                rv = g["r_const"]
                for j in g["r_vars"]: rv ^= in_v[j]
                gv = lv & rv
                if op == "acc0_X": r0 ^= gv
                elif op in ("set1", "set1_X"): r1 = gv
                elif op in ("acc1", "acc1_X"): r1 ^= gv
                elif op in ("hmr0_set0", "set0_R1", "set0_X"): r0 = gv
                elif op == "acc0_R1": r0 ^= gv
                hr0.append(r0); hr1.append(r1)
            for b, o in enumerate(outs):
                st = o["step"]; vec = xv + [hr0[st], hr1[st]]
                ov = o["const"]
                for j in o["vars"]: ov ^= vec[j]
                assert ov == ((Y[s] >> b) & 1)
        q_out.put({"tag": tag, "key": key, "sched": sched, "status": "SAT", "verified": True, "time": dt, "gates": gates, "outs": outs})

def _worker_mc(q_out, key, k, fix_g0, tag):
    """Exact unconstrained Multiplicative Complexity SAT (from uisqrt_mc_sat.py).
    k gates w[j+n+i] = L_i(w) & R_i(w); every output is an XOR of the w's.
    fix_g0 = (l_const, l_vars, r_const, r_vars) pins gate 0 for symmetry breaking, or None.
    In the s12_fwd tables variable j is bit j of X[s], i.e. x16+j (x16 = bit 0 .. x21 = bit 5).
    """
    t0 = time.time()
    spec = DATA[key]
    X, Y, n, m = spec["X"], spec["Y"], spec["n"], spec["m"]
    N = len(X)
    pool = IDPool()
    cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    L, R = {}, {}
    for t in range(k):
        L[(t, -1)] = pool.id()
        R[(t, -1)] = pool.id()
        for j in range(n + t):
            L[(t, j)] = pool.id()
            R[(t, j)] = pool.id()
        if t == 0 and fix_g0 is not None:
            lc, lvars, rc, rvars = fix_g0
            assert all(0 <= j < n for j in lvars + rvars)
            lset, rset = set(lvars), set(rvars)
            cls.append([L[(0, -1)] if lc else -L[(0, -1)]])
            cls.append([R[(0, -1)] if rc else -R[(0, -1)]])
            for j in range(n):
                cls.append([L[(0, j)] if j in lset else -L[(0, j)]])
                cls.append([R[(0, j)] if j in rset else -R[(0, j)]])
        else:
            # Pivot symmetry breaking: max_idx(L_t) > max_idx(R_t), and R_t non-zero on vars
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
        for j in range(n + k):
            O[(b, j)] = pool.id()

    for s in range(N):
        xval = X[s]; yval = Y[s]
        w = [T if ((xval >> j) & 1) else F for j in range(n)]
        for t in range(k):
            l_terms = [L[(t, -1)]] + [and2(L[(t, j)], w[j]) for j in range(n + t)]
            r_terms = [R[(t, -1)]] + [and2(R[(t, j)], w[j]) for j in range(n + t)]
            lv = xor_list(l_terms)
            rv = xor_list(r_terms)
            w.append(and2(lv, rv))
        for b in range(m):
            o_terms = [O[(b, -1)]] + [and2(O[(b, j)], w[j]) for j in range(n + k)]
            ov = xor_list(o_terms)
            want = (yval >> b) & 1
            cls.append([ov if want else -ov])

    with Solver(name="cadical195", bootstrap_with=cls) as solver:
        sat = solver.solve()
        dt = time.time() - t0
        if not sat:
            q_out.put({"tag": tag, "key": key, "k": k, "status": "UNSAT", "time": dt})
            return
        model = set(solver.get_model())
        gates = []
        for t in range(k):
            lc = int(L[(t, -1)] in model)
            rc = int(R[(t, -1)] in model)
            lm = [j for j in range(n + t) if L[(t, j)] in model]
            rm = [j for j in range(n + t) if R[(t, j)] in model]
            gates.append({"l_const": lc, "r_const": rc, "l_vars": lm, "r_vars": rm})
        outs = []
        for b in range(m):
            oc = int(O[(b, -1)] in model)
            om = [j for j in range(n + k) if O[(b, j)] in model]
            outs.append({"const": oc, "vars": om})
        # Exact verification across all N states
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
                assert ov == ((Y[s] >> b) & 1), f"Verify fail at s={s}, b={b}"
        q_out.put({"tag": tag, "key": key, "k": k, "status": "SAT", "verified": True, "time": dt, "gates": gates, "outs": outs})

def _mc(tag, key, k, fix_g0, timeout):
    return {"kind": "mc", "tag": tag, "key": key, "k": k, "fix_g0": fix_g0, "timeout": timeout}

def _reg2(tag, key, sched, timeout, init_r0_zero=False, n_base=None):
    return {"kind": "reg2", "tag": tag, "key": key, "sched": sched, "timeout": timeout,
            "init_r0_zero": init_r0_zero, "n_base": n_base}

def run_task(task):
    tag = task["tag"]
    timeout_s = task["timeout"]
    q = mp.Queue()
    if task["kind"] == "mc":
        p = mp.Process(target=_worker_mc, args=(q, task["key"], task["k"], task["fix_g0"], tag))
        base = {"tag": tag, "key": task["key"], "k": task["k"]}
    else:
        p = mp.Process(target=_worker_reg2, args=(q, task["key"], task["sched"], tag,
                                                  task["init_r0_zero"], task["n_base"]))
        base = {"tag": tag, "key": task["key"], "sched": task["sched"]}
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join(5)
        res = {**base, "status": "TIMEOUT", "time": timeout_s}
    else:
        try:
            res = q.get(timeout=5)
        except Exception:
            res = {**base, "status": "ERROR"}
    log(f"DONE {tag:26s} -> {res['status']:7s} in {res.get('time',0):6.2f}s")
    return res

def main():
    # Tag legend for 2-ancilla schedules: x=acc0_X  1=set1  a=acc1  r=acc0_R1  h=hmr0_set0  Z=set0_X
    tasks = [
        # 1) Q4_full: unconstrained MC, k=3.
        _mc("Q4_k3_free", "Q4_full", 3, None, 60),

        # 2) Din_notq21, k=4: all 10 missing acc0_R1-without-hmr0 schedules.
        _reg2("DinNQ_1rrr", "Din_notq21", ["set1", "acc0_R1", "acc0_R1", "acc0_R1"], 45),
        _reg2("DinNQ_1arr", "Din_notq21", ["set1", "acc1", "acc0_R1", "acc0_R1"], 45),
        _reg2("DinNQ_x1rr", "Din_notq21", ["acc0_X", "set1", "acc0_R1", "acc0_R1"], 45),
        _reg2("DinNQ_1rar", "Din_notq21", ["set1", "acc0_R1", "acc1", "acc0_R1"], 45),
        _reg2("DinNQ_1rra", "Din_notq21", ["set1", "acc0_R1", "acc0_R1", "acc1"], 45),
        _reg2("DinNQ_1r1r", "Din_notq21", ["set1", "acc0_R1", "set1", "acc0_R1"], 45),
        _reg2("DinNQ_1raa", "Din_notq21", ["set1", "acc0_R1", "acc1", "acc1"], 45),
        _reg2("DinNQ_x1ra", "Din_notq21", ["acc0_X", "set1", "acc0_R1", "acc1"], 45),
        _reg2("DinNQ_1rhr", "Din_notq21", ["set1", "acc0_R1", "hmr0_set0", "acc0_R1"], 45),
        _reg2("DinNQ_1rhx", "Din_notq21", ["set1", "acc0_R1", "hmr0_set0", "acc1_X"], 45),

        # 3) Din_not19_q21, k=4: top 4 schedules.
        _reg2("DinN19_1rrr", "Din_not19_q21", ["set1", "acc0_R1", "acc0_R1", "acc0_R1"], 45),
        _reg2("DinN19_1arr", "Din_not19_q21", ["set1", "acc1", "acc0_R1", "acc0_R1"], 45),
        _reg2("DinN19_1rar", "Din_not19_q21", ["set1", "acc0_R1", "acc1", "acc0_R1"], 45),
        _reg2("DinN19_1rra", "Din_not19_q21", ["set1", "acc0_R1", "acc0_R1", "acc1"], 45),

        # 4) PhaserC_fixM, k=5: top 6 missing acc0_R1 schedules.
        _reg2("PhC_1rrrr", "PhaserC_fixM", ["set1", "acc0_R1", "acc0_R1", "acc0_R1", "acc0_R1"], 60),
        _reg2("PhC_1arrr", "PhaserC_fixM", ["set1", "acc1", "acc0_R1", "acc0_R1", "acc0_R1"], 60),
        _reg2("PhC_1arar", "PhaserC_fixM", ["set1", "acc1", "acc0_R1", "acc1", "acc0_R1"], 60),
        _reg2("PhC_1rarr", "PhaserC_fixM", ["set1", "acc0_R1", "acc1", "acc0_R1", "acc0_R1"], 60),
        _reg2("PhC_x1rrr", "PhaserC_fixM", ["acc0_X", "set1", "acc0_R1", "acc0_R1", "acc0_R1"], 60),
        _reg2("PhC_1rhrr", "PhaserC_fixM", ["set1", "acc0_R1", "hmr0_set0", "acc0_R1", "acc0_R1"], 60),

        # 5) s12_fwd, k=4: 12 symmetry-broken fix_g0 slices.
        #    MC variable j is bit j of X[s], i.e. x16+j (x16 = bit 0 ... x21 = bit 5).
        _mc("S12F_k4_notx18_notx19", "s12_fwd", 4, (1, [2], 1, [3]), 45),
        _mc("S12F_k4_x18_x19", "s12_fwd", 4, (0, [2], 0, [3]), 45),
        _mc("S12F_k4_x18_x20", "s12_fwd", 4, (0, [2], 0, [4]), 45),
        _mc("S12F_k4_x19_x20", "s12_fwd", 4, (0, [3], 0, [4]), 45),
        _mc("S12F_k4_x17_x18", "s12_fwd", 4, (0, [1], 0, [2]), 45),
        _mc("S12F_k4_x17_x19", "s12_fwd", 4, (0, [1], 0, [3]), 45),
        _mc("S12F_k4_x17_x20", "s12_fwd", 4, (0, [1], 0, [4]), 45),
        _mc("S12F_k4_x16_x18", "s12_fwd", 4, (0, [0], 0, [2]), 45),
        _mc("S12F_k4_x16_x19", "s12_fwd", 4, (0, [0], 0, [3]), 45),
        _mc("S12F_k4_x16_x20", "s12_fwd", 4, (0, [0], 0, [4]), 45),
        _mc("S12F_k4_x18x19_x20", "s12_fwd", 4, (0, [2, 3], 0, [4]), 45),
        _mc("S12F_k4_x16x18_x19", "s12_fwd", 4, (0, [0, 2], 0, [3]), 45),

        # 6) blk56_w2, k=7, R0=R1=0 start: 4 set0_X (X-only reset) schedules.
        _reg2("B56_Z1ahr1a", "blk56_w2", ["set0_X", "set1", "acc1", "hmr0_set0", "acc0_R1", "set1", "acc1"], 75, init_r0_zero=True, n_base=8),
        _reg2("B56_Z1hr1ar", "blk56_w2", ["set0_X", "set1", "hmr0_set0", "acc0_R1", "set1", "acc1", "acc0_R1"], 75, init_r0_zero=True, n_base=8),
        _reg2("B56_Zx1ahrr", "blk56_w2", ["set0_X", "acc0_X", "set1", "acc1", "hmr0_set0", "acc0_R1", "acc0_R1"], 75, init_r0_zero=True, n_base=8),
        _reg2("B56_Z1r1r1r", "blk56_w2", ["set0_X", "set1", "acc0_R1", "set1", "acc0_R1", "set1", "acc0_R1"], 75, init_r0_zero=True, n_base=8),
    ]
    out_path = Path("/kaggle/working") / "sub60k_hunt_results.json"
    if not Path("/kaggle/working").is_dir():
        out_path = Path("sub60k_hunt_results.json")
    out_path.write_text("[]")
    log(f"Launching {len(tasks)} SAT tasks across 4 CPU workers, saving to {out_path}...")
    results = [None] * len(tasks)
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_task, t): i for i, t in enumerate(tasks)}
        for fut in as_completed(futs):
            i = futs[fut]
            results[i] = fut.result()
            done = [r for r in results if r is not None]
            out_path.write_text(json.dumps(done, indent=2))
            log(f"SAVED {len(done)}/{len(tasks)} -> {out_path}")
    log("=== SUMMARY ===")
    for r in results:
        log(f"  {r['tag']:26s}: {r['status']:7s} ({r.get('time',0):6.2f}s)")
    log(f"SAT results: {sum(1 for r in results if r['status'] == 'SAT')}/{len(results)}")

if __name__ == "__main__":
    main()

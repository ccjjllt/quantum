#!/usr/bin/env python3
"""
multi_sat_v1.py — Dual-Front Exact SAT Synthesis:
  FRONT 1: 2x-Multiplied Reversible Bijections in 02_FwdDiv1 / 06_InvDiv1 isqrt prefix!
    - ISQRT_step1 [897..923) (positive control, 4 wires, 12 states, baseline = 2 CCX)
    - ISQRT_step2 [923..988) (6 wires, 48 states, baseline = 3 CCX -> k=2 saves -2.0 T/shot = -72 cost!)
    - ISQRT_step12 [897..988) (6 wires, 48 states, baseline = 5 CCX -> k=4 saves -2.0 T/shot = -72 cost!)
    - ISQRT_step3 [988..1074) (8 wires, 192 states, baseline = 4 CCX -> k=3 saves -2.0 T/shot = -72 cost!)
  FRONT 2: q34_from_q35 [21145..21347) (7 wires [q16..q21, q35], 95 care patterns, baseline = 6.00 uCCX!)
    - 0-cleanup architectures on {q22, q27} + q34:
      * P=2 base in {q22, q27} + m=2..3 accumulator CCXs directly into q34 (4.00 or 5.00 T/shot!)
      * Staged [3, 1], [3, 2], [2, 2], [2, 2, 1] (4.00 or 5.00 T/shot!)
      * General k=4, k=5 (with d2 / mux6)!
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

DATA = {"step1": [[4, 11], [5, 12], [6, 13], [7, 14], [8, 15], [9, 0], [10, 1], [11, 2], [12, 3], [13, 4], [14, 5], [15, 6]], "step2": [[44, 55], [45, 56], [46, 57], [47, 58], [48, 59], [49, 60], [50, 61], [51, 62], [52, 63], [53, 32], [54, 33], [55, 34], [56, 35], [57, 36], [58, 37], [59, 38], [60, 39], [61, 40], [62, 41], [63, 42], [0, 19], [1, 20], [2, 21], [3, 22], [4, 23], [5, 24], [6, 25], [7, 26], [8, 27], [9, 28], [10, 29], [11, 30], [12, 31], [13, 0], [14, 1], [15, 2], [16, 3], [17, 4], [18, 5], [19, 6], [20, 7], [21, 8], [22, 9], [23, 10], [24, 11], [25, 12], [26, 13], [27, 14]], "step12": [[16, 55], [17, 56], [18, 57], [19, 58], [20, 59], [21, 60], [22, 61], [23, 62], [24, 63], [25, 32], [26, 33], [27, 34], [28, 35], [29, 36], [30, 37], [31, 38], [32, 39], [33, 40], [34, 41], [35, 42], [36, 19], [37, 20], [38, 21], [39, 22], [40, 23], [41, 24], [42, 25], [43, 26], [44, 27], [45, 28], [46, 29], [47, 30], [48, 31], [49, 0], [50, 1], [51, 2], [52, 3], [53, 4], [54, 5], [55, 6], [56, 7], [57, 8], [58, 9], [59, 10], [60, 11], [61, 12], [62, 13], [63, 14]], "step12_inv": [[55, 16], [56, 17], [57, 18], [58, 19], [59, 20], [60, 21], [61, 22], [62, 23], [63, 24], [32, 25], [33, 26], [34, 27], [35, 28], [36, 29], [37, 30], [38, 31], [39, 32], [40, 33], [41, 34], [42, 35], [19, 36], [20, 37], [21, 38], [22, 39], [23, 40], [24, 41], [25, 42], [26, 43], [27, 44], [28, 45], [29, 46], [30, 47], [31, 48], [0, 49], [1, 50], [2, 51], [3, 52], [4, 53], [5, 54], [6, 55], [7, 56], [8, 57], [9, 58], [10, 59], [11, 60], [12, 61], [13, 62], [14, 63]], "step3": [[220, 239], [221, 240], [222, 241], [223, 242], [224, 243], [225, 244], [226, 245], [227, 246], [228, 247], [229, 248], [230, 249], [231, 250], [232, 251], [233, 252], [234, 253], [235, 254], [236, 255], [237, 192], [238, 193], [239, 194], [240, 195], [241, 196], [242, 197], [243, 198], [244, 199], [245, 200], [246, 201], [247, 202], [248, 203], [249, 204], [250, 205], [251, 206], [252, 207], [253, 208], [254, 209], [255, 210], [128, 171], [129, 172], [130, 173], [131, 174], [132, 175], [133, 176], [134, 177], [135, 178], [136, 179], [137, 180], [138, 181], [139, 182], [140, 183], [141, 184], [142, 185], [143, 186], [144, 187], [145, 188], [146, 189], [147, 190], [148, 191], [149, 128], [150, 129], [151, 130], [152, 131], [153, 132], [154, 133], [155, 134], [156, 135], [157, 136], [158, 137], [159, 138], [160, 139], [161, 140], [162, 141], [163, 142], [164, 143], [165, 144], [166, 145], [167, 146], [168, 147], [169, 148], [170, 149], [171, 150], [76, 103], [77, 104], [78, 105], [79, 106], [80, 107], [81, 108], [82, 109], [83, 110], [84, 111], [85, 112], [86, 113], [87, 114], [88, 115], [89, 116], [90, 117], [91, 118], [92, 119], [93, 120], [94, 121], [95, 122], [96, 123], [97, 124], [98, 125], [99, 126], [100, 127], [101, 64], [102, 65], [103, 66], [104, 67], [105, 68], [106, 69], [107, 70], [108, 71], [109, 72], [110, 73], [111, 74], [112, 75], [113, 76], [114, 77], [115, 78], [116, 79], [117, 80], [118, 81], [119, 82], [120, 83], [121, 84], [122, 85], [123, 86], [124, 87], [125, 88], [126, 89], [127, 90], [0, 35], [1, 36], [2, 37], [3, 38], [4, 39], [5, 40], [6, 41], [7, 42], [8, 43], [9, 44], [10, 45], [11, 46], [12, 47], [13, 48], [14, 49], [15, 50], [16, 51], [17, 52], [18, 53], [19, 54], [20, 55], [21, 56], [22, 57], [23, 58], [24, 59], [25, 60], [26, 61], [27, 62], [28, 63], [29, 0], [30, 1], [31, 2], [32, 3], [33, 4], [34, 5], [35, 6], [36, 7], [37, 8], [38, 9], [39, 10], [40, 11], [41, 12], [42, 13], [43, 14], [44, 15], [45, 16], [46, 17], [47, 18], [48, 19], [49, 20], [50, 21], [51, 22], [52, 23], [53, 24], [54, 25], [55, 26], [56, 27], [57, 28], [58, 29], [59, 30]], "q34": [[0, 0], [1, 0], [2, 1], [3, 1], [4, 0], [5, 0], [6, 1], [7, 1], [9, 0], [10, 0], [11, 1], [12, 1], [13, 1], [14, 0], [15, 0], [16, 0], [17, 1], [18, 1], [19, 1], [21, 0], [22, 0], [23, 0], [25, 1], [26, 1], [27, 1], [29, 0], [30, 0], [31, 0], [33, 1], [34, 1], [35, 1], [38, 0], [39, 0], [40, 0], [41, 0], [43, 1], [44, 1], [45, 1], [46, 1], [49, 0], [50, 0], [51, 0], [52, 0], [53, 0], [56, 1], [57, 1], [58, 1], [59, 1], [60, 1], [65, 0], [66, 0], [67, 1], [68, 1], [69, 0], [70, 0], [71, 1], [72, 1], [73, 1], [74, 0], [75, 0], [77, 1], [78, 1], [80, 0], [81, 0], [83, 1], [84, 1], [85, 1], [87, 0], [88, 0], [89, 0], [91, 1], [92, 1], [93, 1], [95, 0], [96, 0], [97, 0], [99, 1], [100, 1], [101, 1], [102, 1], [105, 0], [106, 0], [107, 0], [110, 1], [111, 1], [112, 1], [113, 1], [117, 0], [118, 0], [119, 0], [120, 0], [124, 1], [125, 1], [126, 1], [127, 1]]}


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


def add_pivot_sym(pool, cls, coef, t, al):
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
    return pl


def add_order_pivots(cls, pivA, pivB, al):
    for i_idx, j in enumerate(al):
        for h in al[:i_idx]:
            cls.append([-pivA[j], -pivB[h]])


# ==============================================================================
# FRONT 1: Exact Reversible In-Place + Ancilla-Assisted Bijection Synthesizer!
# ==============================================================================
def _worker_rev_inplace(q_out, pairs, n_bits, k, allow_const_in_lr, tag):
    """
    Model 1 (Pure unitary self-inverse k-CCX reversible circuit on n_bits wires!):
      Start with w^{(0)} = x (n_bits).
      For step t = 0..k-1:
        Pick affine L_t(w^{(t)}), R_t(w^{(t)}), and nonzero target vector v_t in {0,1}^{n_bits}
        such that L_t · v_t = 0 (mod 2) and R_t · v_t = 0 (mod 2) (ensures reversibility AND
        exact 1-CCX compilability via CX basis change -> CCX -> CX^-1!).
        Set w^{(t+1)}_i = w^{(t)}_i ^ (v_{t,i} & L_t & R_t).
      After step k-1: apply arbitrary invertible affine map y = M * w^{(k)} ^ c_out!
        (Note: since pairs is a bijection on the care set, we just require M*w^{(k)}^c_out == y
         on all care pairs AND M invertible over GF(2) — we verify invertibility after solving!)
      ZERO ancillas, ZERO HMRs, 100% unitary (exact reverse gives INV for FREE!!).
    """
    t0 = time.time()
    pool = IDPool()
    cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    # Gate parameters: L[t, j], R[t, j] (j in 0..n_bits-1, plus -1 if allow_const_in_lr), V[t, i] (i in 0..n_bits-1)
    L_c, R_c, V_c = {}, {}, {}
    for t in range(k):
        if allow_const_in_lr:
            L_c[(t, -1)] = pool.id()
            R_c[(t, -1)] = pool.id()
        for j in range(n_bits):
            L_c[(t, j)] = pool.id()
            R_c[(t, j)] = pool.id()
            V_c[(t, j)] = pool.id()
        # Require V_t nonzero
        cls.append([V_c[(t, j)] for j in range(n_bits)])
        # Symmetry break L > R on variable indices 0..n_bits-1
        pl = {}
        for j in range(n_bits):
            v = pool.id(); pl[j] = v
            cls.append([-v, L_c[(t, j)]])
            for h in range(j + 1, n_bits): cls.append([-v, -L_c[(t, h)]])
            for h in range(j, n_bits): cls.append([-v, -R_c[(t, h)]])
        cls.append([pl[j] for j in range(n_bits)])
        cls.append([R_c[(t, j)] for j in range(n_bits)])
        # Reversibility orthogonality: sum_j (L_{t,j} & V_{t,j}) == 0 and sum_j (R_{t,j} & V_{t,j}) == 0 (mod 2)!
        lv_par = xor_list([and2(L_c[(t, j)], V_c[(t, j)]) for j in range(n_bits)])
        rv_par = xor_list([and2(R_c[(t, j)], V_c[(t, j)]) for j in range(n_bits)])
        cls.append([-lv_par])
        cls.append([-rv_par])

    # Final affine map M (n_bits x n_bits) + c_out (n_bits)
    M_c = {(o, i): pool.id() for o in range(n_bits) for i in range(n_bits)}
    C_out = {o: pool.id() for o in range(n_bits)}

    for x_int, y_int in pairs:
        w = [T if ((x_int >> j) & 1) else F for j in range(n_bits)]
        for t in range(k):
            lt_lits = ([L_c[(t, -1)]] if allow_const_in_lr else []) + [and2(L_c[(t, j)], w[j]) for j in range(n_bits)]
            rt_lits = ([R_c[(t, -1)]] if allow_const_in_lr else []) + [and2(R_c[(t, j)], w[j]) for j in range(n_bits)]
            g = and2(xor_list(lt_lits), xor_list(rt_lits))
            w = [xor2(w[j], and2(V_c[(t, j)], g)) for j in range(n_bits)]
        for o in range(n_bits):
            ov = xor_list([C_out[o]] + [and2(M_c[(o, i)], w[i]) for i in range(n_bits)])
            yb = (y_int >> o) & 1
            cls.append([ov if yb else -ov])

    with Solver(name="cadical195", bootstrap_with=cls) as s:
        # Loop in case M is singular on full space (block singular M if needed!)
        for _attempt in range(20):
            if not s.solve():
                q_out.put({"tag": tag, "status": "UNSAT", "k": k, "time": time.time() - t0})
                return
            m = set(s.get_model())
            # Check invertibility of M over GF(2)!
            rows_M = [sum((1 << i) for i in range(n_bits) if M_c[(o, i)] in m) for o in range(n_bits)]
            rk = 0
            tmp = list(rows_M)
            for col in range(n_bits):
                piv = next((r for r in range(rk, n_bits) if (tmp[r] >> col) & 1), None)
                if piv is not None:
                    tmp[rk], tmp[piv] = tmp[piv], tmp[rk]
                    for r in range(n_bits):
                        if r != rk and ((tmp[r] >> col) & 1): tmp[r] ^= tmp[rk]
                    rk += 1
            if rk == n_bits:
                gates = []
                for t in range(k):
                    L = ([-1] if (allow_const_in_lr and L_c[(t, -1)] in m) else []) + [j for j in range(n_bits) if L_c[(t, j)] in m]
                    R = ([-1] if (allow_const_in_lr and R_c[(t, -1)] in m) else []) + [j for j in range(n_bits) if R_c[(t, j)] in m]
                    V = [j for j in range(n_bits) if V_c[(t, j)] in m]
                    gates.append({"left": L, "right": R, "vec": V})
                M_mat = [[1 if M_c[(o, i)] in m else 0 for i in range(n_bits)] for o in range(n_bits)]
                c_vec = [1 if C_out[o] in m else 0 for o in range(n_bits)]
                # Exact verify!
                for x_int, y_int in pairs:
                    w = [(x_int >> j) & 1 for j in range(n_bits)]
                    for g in gates:
                        lv = 0
                        for j in g["left"]: lv ^= (1 if j == -1 else w[j])
                        rv = 0
                        for j in g["right"]: rv ^= (1 if j == -1 else w[j])
                        p = lv & rv
                        for j in g["vec"]: w[j] ^= p
                    out_int = 0
                    for o in range(n_bits):
                        v = c_vec[o]
                        for i in range(n_bits):
                            if M_mat[o][i]: v ^= w[i]
                        out_int |= (v << o)
                    assert out_int == y_int
                q_out.put({
                    "tag": tag, "status": "SAT", "kind": "rev_inplace", "k": k,
                    "n_bits": n_bits, "time": time.time() - t0,
                    "gates": gates, "M": M_mat, "c_out": c_vec,
                })
                return
            # Block this singular M
            blk = [-M_c[(o, i)] if M_c[(o, i)] in m else M_c[(o, i)] for o in range(n_bits) for i in range(n_bits)]
            s.add_clause(blk)
        q_out.put({"tag": tag, "status": "SINGULAR_LIMIT", "k": k, "time": time.time() - t0})


def _worker_rev_hmr(q_out, pairs, n_bits, k, tag):
    """
    Model 2 (0-cleanup Ancilla-Assisted Reversible Bijection — strictly generalizes Model 1 & Gidney adders!):
      Compute k ancillas a_0..a_{k-1} in sequence:
        a_t = L_t(w^{(t)}, a_{<t}) & R_t(w^{(t)}, a_{<t})  (1 CCX)
      Then uncompute a_{k-1}..a_0 in REVERSE order (Gidney style!):
        At uncompute step t = k-1 down to 0:
          Apply w <- w ^ v_t * a_t ONLY along v_t orthogonal to L_0..L_t and R_0..R_t!
          Wait: even more general: BEFORE uncomputing a_t, a_t is XORed into data wires with vector v_t
          orthogonal to ALL still-live controls L_0..L_t, R_0..R_t!
          Note: that means L_0..L_{k-1}, R_0..R_{k-1} ALL read the ORIGINAL inputs x (plus earlier a_{<t}),
          and at the end y = M * x ^ c_out ^ sum_t (v_t * a_t) (with M invertible, and each v_t orthogonal to
          L_0..L_t, R_0..R_t in x-coordinates!!)!
      CHECK THAT!!
        In forward: compute a_0, a_1, ..., a_{k-1} from x and a_{<t} (k CCXs, inputs x UNMODIFIED!).
        Then in reverse t = k-1 down to 0:
          - Apply x <- x ^ v_t * a_t (where L_s · v_t == 0 and R_s · v_t == 0 for ALL s <= t!!).
            Because L_t · v_t == 0 and R_t · v_t == 0, L_t(x) and R_t(x) are UNCHANGED!
            And for all s < t, L_s(x) and R_s(x) are ALSO UNCHANGED!
          - Immediately HMR a_t with CZ(L_t, R_t) -> 0.000 TOFFOLIS!!
        Finally apply invertible affine map y = M * x_final ^ c_out!
      CHECK BASELINE [897..923) (2 CCX):
        a_0 = (~x0)&(~x1) (L_0=x0, R_0=x1), a_1 = (~x2)&a_0 (L_1=x2, R_1=a_0).
        Reverse: t=1: v_1 = e_3 (orth to x0,x1,x2!) -> HMR a_1 (0 CCX)!
                 t=0: v_0 = e_2 (orth to x0,x1!) -> HMR a_0 (0 CCX)!
      WAIT A SECOND! That EXACTLY captures Gidney ripple-adders (and generalizes them to arbitrary affine bases!),
      AND uses ONLY 0-cleanup HMRs (exact cost = k CCX on FWD AND k CCX on INV? Note: on INV we solve the
      inverse bijection pairs_inv = [(y, x)] with the EXACT SAME Model 2, so BOTH FWD and INV cost k CCX!!)!
    """
    t0 = time.time()
    pool = IDPool()
    cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    # Gate t reads x_0..x_{n_bits-1} (indices 0..n_bits-1) + const (-1) + earlier a_0..a_{t-1} (n_bits..n_bits+t-1)
    L_c, R_c, V_c = {}, {}, {}
    for t in range(k):
        al = list(range(n_bits + t))
        L_c[(t, -1)] = pool.id()
        R_c[(t, -1)] = pool.id()
        for j in al:
            L_c[(t, j)] = pool.id()
            R_c[(t, j)] = pool.id()
        for j in range(n_bits):
            V_c[(t, j)] = pool.id()
        # Pivot symmetry on al
        pl = {}
        for j in al:
            v = pool.id(); pl[j] = v
            cls.append([-v, L_c[(t, j)]])
            for h in al:
                if h > j: cls.append([-v, -L_c[(t, h)]])
                if h >= j: cls.append([-v, -R_c[(t, h)]])
        cls.append([pl[j] for j in al])
        cls.append([R_c[(t, j)] for j in al])

    # Orthogonality: for every t in 0..k-1 and EVERY s <= t: L_s(x-part) · V_t == 0 and R_s(x-part) · V_t == 0!
    for t in range(k):
        for s_i in range(t + 1):
            pL = xor_list([and2(L_c[(s_i, j)], V_c[(t, j)]) for j in range(n_bits)])
            pR = xor_list([and2(R_c[(s_i, j)], V_c[(t, j)]) for j in range(n_bits)])
            cls.append([-pL])
            cls.append([-pR])

    M_c = {(o, i): pool.id() for o in range(n_bits) for i in range(n_bits)}
    C_out = {o: pool.id() for o in range(n_bits)}

    for x_int, y_int in pairs:
        w = [T if ((x_int >> j) & 1) else F for j in range(n_bits)]
        for t in range(k):
            al = list(range(n_bits + t))
            L = xor_list([L_c[(t, -1)]] + [and2(L_c[(t, j)], w[j]) for j in al])
            R = xor_list([R_c[(t, -1)]] + [and2(R_c[(t, j)], w[j]) for j in al])
            w.append(and2(L, R))
        # Final x_fin[j] = x[j] ^ XOR_t (V_c[t, j] & a_t)
        x_fin = [xor_list([w[j]] + [and2(V_c[(t, j)], w[n_bits + t]) for t in range(k)]) for j in range(n_bits)]
        for o in range(n_bits):
            ov = xor_list([C_out[o]] + [and2(M_c[(o, i)], x_fin[i]) for i in range(n_bits)])
            yb = (y_int >> o) & 1
            cls.append([ov if yb else -ov])

    with Solver(name="cadical195", bootstrap_with=cls) as s:
        for _attempt in range(20):
            if not s.solve():
                q_out.put({"tag": tag, "status": "UNSAT", "k": k, "time": time.time() - t0})
                return
            m = set(s.get_model())
            rows_M = [sum((1 << i) for i in range(n_bits) if M_c[(o, i)] in m) for o in range(n_bits)]
            rk = 0; tmp = list(rows_M)
            for col in range(n_bits):
                piv = next((r for r in range(rk, n_bits) if (tmp[r] >> col) & 1), None)
                if piv is not None:
                    tmp[rk], tmp[piv] = tmp[piv], tmp[rk]
                    for r in range(n_bits):
                        if r != rk and ((tmp[r] >> col) & 1): tmp[r] ^= tmp[rk]
                    rk += 1
            if rk == n_bits:
                gates = []
                for t in range(k):
                    al = [-1] + list(range(n_bits + t))
                    gates.append({
                        "left": [j for j in al if L_c[(t, j)] in m],
                        "right": [j for j in al if R_c[(t, j)] in m],
                        "vec": [j for j in range(n_bits) if V_c[(t, j)] in m],
                    })
                M_mat = [[1 if M_c[(o, i)] in m else 0 for i in range(n_bits)] for o in range(n_bits)]
                c_vec = [1 if C_out[o] in m else 0 for o in range(n_bits)]
                # Exact verify!
                for x_int, y_int in pairs:
                    w = [(x_int >> j) & 1 for j in range(n_bits)]
                    for g in gates:
                        lv = 0
                        for j in g["left"]: lv ^= (1 if j == -1 else w[j])
                        rv = 0
                        for j in g["right"]: rv ^= (1 if j == -1 else w[j])
                        w.append(lv & rv)
                    xf = list(w[:n_bits])
                    for t, g in enumerate(gates):
                        if w[n_bits + t]:
                            for j in g["vec"]: xf[j] ^= 1
                    out_int = 0
                    for o in range(n_bits):
                        v = c_vec[o]
                        for i in range(n_bits):
                            if M_mat[o][i]: v ^= xf[i]
                        out_int |= (v << o)
                    assert out_int == y_int
                q_out.put({
                    "tag": tag, "status": "SAT", "kind": "rev_hmr", "k": k,
                    "n_bits": n_bits, "time": time.time() - t0,
                    "gates": gates, "M": M_mat, "c_out": c_vec,
                })
                return
            blk = [-M_c[(o, i)] if M_c[(o, i)] in m else M_c[(o, i)] for o in range(n_bits) for i in range(n_bits)]
            s.add_clause(blk)
        q_out.put({"tag": tag, "status": "SINGULAR_LIMIT", "k": k, "time": time.time() - t0})


# ==============================================================================
# FRONT 2: q34_from_q35 [21145..21347) (7 wires, 95 care patterns, baseline = 6.00 uCCX!)
# ==============================================================================
def _worker_q34(q_out, tt, k, n_depth1, stages, p_base_acc, tag):
    """
    Pure Boyar-Peralta (NO const-1 in L, R!) synthesis of 7-bit q34_from_q35!
      - If p_base_acc is not None: (p_base, m_acc) with p_base <= 2 stored in {q22, q27}
        and m_acc accumulator CCXs directly into q34 -> 0 cleanup CCXs!! Total = p_base + m_acc!
      - Else: standard / staged (max stage <= 3 for 0 cleanup CCXs on {q22, q27, q34}!)
    """
    t0 = time.time()
    n_in = 7
    pool = IDPool()
    cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    if p_base_acc is not None:
        p_base, m_acc = p_base_acc
        k_tot = p_base + m_acc
        base_c = {}
        for t in range(p_base):
            al = list(range(n_in + t))
            for s in (0, 1):
                for j in al: base_c[(t, s, j)] = pool.id()
            add_pivot_sym(pool, cls, base_c, t, al)
        al_acc = list(range(n_in + p_base))
        acc_c, acc_piv = {}, {}
        for ja in range(m_acc):
            for s in (0, 1):
                for j in al_acc: acc_c[(ja, s, j)] = pool.id()
            acc_piv[ja] = add_pivot_sym(pool, cls, acc_c, ja, al_acc)
        for ja in range(m_acc - 1):
            add_order_pivots(cls, acc_piv[ja], acc_piv[ja + 1], al_acc)
        out_c = {-1: pool.id()}
        for j in al_acc: out_c[j] = pool.id()
        for key, y in tt:
            w = [T if ((key >> j) & 1) else F for j in range(n_in)]
            for t in range(p_base):
                al = list(range(n_in + t))
                L = xor_list([and2(base_c[(t, 0, j)], w[j]) for j in al])
                R = xor_list([and2(base_c[(t, 1, j)], w[j]) for j in al])
                w.append(and2(L, R))
            terms = [out_c[-1]] + [and2(out_c[j], w[j]) for j in al_acc]
            for ja in range(m_acc):
                L = xor_list([and2(acc_c[(ja, 0, j)], w[j]) for j in al_acc])
                R = xor_list([and2(acc_c[(ja, 1, j)], w[j]) for j in al_acc])
                terms.append(and2(L, R))
            ov = xor_list(terms)
            cls.append([ov if y else -ov])
        with Solver(name="cadical195", bootstrap_with=cls) as s:
            if not s.solve():
                q_out.put({"tag": tag, "status": "UNSAT", "k": k_tot, "time": time.time() - t0})
                return
            m = set(s.get_model())
            bg = [{"left": [j for j in range(n_in+t) if base_c[(t,0,j)] in m],
                   "right": [j for j in range(n_in+t) if base_c[(t,1,j)] in m]} for t in range(p_base)]
            ag = [{"left": [j for j in al_acc if acc_c[(ja,0,j)] in m],
                   "right": [j for j in al_acc if acc_c[(ja,1,j)] in m]} for ja in range(m_acc)]
            ol = [j for j in [-1] + al_acc if out_c[j] in m]
            for key, y in tt:
                w = [(key >> j) & 1 for j in range(n_in)]
                for g in bg:
                    lv = 0
                    for j in g["left"]: lv ^= w[j]
                    rv = 0
                    for j in g["right"]: rv ^= w[j]
                    w.append(lv & rv)
                ov = 0
                for j in ol: ov ^= (1 if j == -1 else w[j])
                for g in ag:
                    lv = 0
                    for j in g["left"]: lv ^= w[j]
                    rv = 0
                    for j in g["right"]: rv ^= w[j]
                    ov ^= (lv & rv)
                assert ov == y
            q_out.put({"tag": tag, "status": "SAT", "kind": "p2_acc", "k": k_tot, "time": time.time() - t0,
                       "base_gates": bg, "acc_gates": ag, "out_lin": ol})
            return

    stage_of = [0] * k
    if stages is not None:
        g = 0
        for si, sz in enumerate(stages):
            for _ in range(sz): stage_of[g] = si; g += 1
    def allowed(t):
        if t < n_depth1: return list(range(n_in))
        if stages is not None: return list(range(n_in)) + [n_in + h for h in range(t) if stage_of[h] == stage_of[t]]
        return list(range(n_in + t))

    coef, pivs = {}, {}
    for t in range(k):
        al = allowed(t)
        for s in (0, 1):
            for j in al: coef[(t, s, j)] = pool.id()
        pivs[t] = add_pivot_sym(pool, cls, coef, t, al)
    if n_depth1 >= 2:
        for t in range(n_depth1 - 1): add_order_pivots(cls, pivs[t], pivs[t + 1], list(range(n_in)))
    if stages is not None:
        g = 0; starts = []
        for sz in stages: starts.append((g, sz)); g += sz
        for i in range(len(starts) - 1):
            if starts[i][1] == starts[i+1][1]: add_order_pivots(cls, pivs[starts[i][0]], pivs[starts[i+1][0]], list(range(n_in)))
    out_c = {-1: pool.id()}
    for j in range(n_in + k): out_c[j] = pool.id()
    for key, y in tt:
        w = [T if ((key >> j) & 1) else F for j in range(n_in)]
        for t in range(k):
            al = allowed(t)
            L = xor_list([and2(coef[(t, 0, j)], w[j]) for j in al])
            R = xor_list([and2(coef[(t, 1, j)], w[j]) for j in al])
            w.append(and2(L, R))
        ov = xor_list([out_c[-1]] + [and2(out_c[j], w[j]) for j in range(n_in + k)])
        cls.append([ov if y else -ov])
    with Solver(name="cadical195", bootstrap_with=cls) as s:
        if not s.solve():
            q_out.put({"tag": tag, "status": "UNSAT", "k": k, "time": time.time() - t0})
            return
        m = set(s.get_model())
        gates = [{"left": [j for j in allowed(t) if coef[(t,0,j)] in m],
                  "right": [j for j in allowed(t) if coef[(t,1,j)] in m]} for t in range(k)]
        out = [j for j in [-1] + list(range(n_in + k)) if out_c[j] in m]
        for key, y in tt:
            w = [(key >> j) & 1 for j in range(n_in)]
            for g in gates:
                lv = 0
                for j in g["left"]: lv ^= w[j]
                rv = 0
                for j in g["right"]: rv ^= w[j]
                w.append(lv & rv)
            ov = 0
            for j in out: ov ^= (1 if j == -1 else w[j])
            assert ov == y
        q_out.put({"tag": tag, "status": "SAT", "kind": "q34_std", "k": k, "stages": stages,
                   "time": time.time() - t0, "gates": gates, "out": out})


def run_batch(jobs, max_parallel=4):
    out = []
    pending = list(jobs)
    active = []
    while pending or active:
        while pending and len(active) < max_parallel:
            fn, args, tlim, tag = pending.pop(0)
            q = mp.Queue()
            p = mp.Process(target=fn, args=(q,) + args)
            p.start()
            active.append((p, q, time.time(), tlim, tag))
        time.sleep(0.1)
        nxt = []
        for p, q, ts, tlim, tag in active:
            if not p.is_alive():
                p.join()
                res = q.get() if not q.empty() else {"tag": tag, "status": "CRASH", "time": time.time() - ts}
                log(f"  [{tag:24s}] -> {res['status']:7s} (k={res.get('k')}, {res['time']:.2f}s)")
                out.append(res)
            elif time.time() - ts >= tlim:
                p.terminate()
                p.join(timeout=2)
                if p.is_alive(): p.kill(); p.join()
                res = {"tag": tag, "status": "TIMEOUT", "time": time.time() - ts}
                log(f"  [{tag:24s}] -> TIMEOUT ({res['time']:.1f}s)")
                out.append(res)
            else:
                nxt.append((p, q, ts, tlim, tag))
        active = nxt
    return out


def main():
    jobs = [
        # Positive controls on step1 (4 bits, 12 pairs, baseline=2 CCX -> MUST be SAT in <1s!)
        (_worker_rev_hmr,     (DATA["step1"],  4, 2, "CTRL_step1_hmr_k2"),       15, "CTRL_step1_hmr_k2"),
        (_worker_rev_inplace, (DATA["step1"],  4, 2, True, "CTRL_step1_inp_k2"), 15, "CTRL_step1_inp_k2"),
        # FRONT 1: ISQRT 2x-multiplied reversible bijections!
        (_worker_rev_hmr,     (DATA["step2"],  6, 2, "ISQRT_s2_hmr_k2"),         30, "ISQRT_s2_hmr_k2"),
        (_worker_rev_inplace, (DATA["step2"],  6, 2, True, "ISQRT_s2_inp_k2"),   30, "ISQRT_s2_inp_k2"),
        (_worker_rev_hmr,     (DATA["step12"], 6, 4, "ISQRT_s12_hmr_k4"),        60, "ISQRT_s12_hmr_k4"),
        (_worker_rev_inplace, (DATA["step12"], 6, 4, True, "ISQRT_s12_inp_k4"),  60, "ISQRT_s12_inp_k4"),
        (_worker_rev_hmr,     (DATA["step12_inv"], 6, 4, "ISQRT_s12inv_hmr_k4"), 55, "ISQRT_s12inv_hmr_k4"),
        (_worker_rev_hmr,     (DATA["step3"],  8, 3, "ISQRT_s3_hmr_k3"),         45, "ISQRT_s3_hmr_k3"),
        # FRONT 2: q34_from_q35 [21145..21347) (7 wires, 95 care patterns, baseline = 6.00 uCCX!)
        (_worker_q34, (DATA["q34"], 4, 0, None,    (2, 2), "Q34_P2_m2_4ccx"),    30, "Q34_P2_m2_4ccx"),
        (_worker_q34, (DATA["q34"], 5, 0, None,    (2, 3), "Q34_P2_m3_5ccx"),    55, "Q34_P2_m3_5ccx"),
        (_worker_q34, (DATA["q34"], 4, 0, [2, 2],  None,   "Q34_stg22_4ccx"),    25, "Q34_stg22_4ccx"),
        (_worker_q34, (DATA["q34"], 4, 0, [3, 1],  None,   "Q34_stg31_4ccx"),    25, "Q34_stg31_4ccx"),
        (_worker_q34, (DATA["q34"], 5, 0, [3, 2],  None,   "Q34_stg32_5ccx"),    55, "Q34_stg32_5ccx"),
        (_worker_q34, (DATA["q34"], 5, 0, [2, 2, 1], None, "Q34_stg221_5ccx"),   50, "Q34_stg221_5ccx"),
        (_worker_q34, (DATA["q34"], 4, 0, None,    None,   "Q34_gen_4ccx"),      40, "Q34_gen_4ccx"),
        (_worker_q34, (DATA["q34"], 5, 2, None,    None,   "Q34_d2_5ccx"),       55, "Q34_d2_5ccx"),
    ]
    log(f"Running {len(jobs)} multi_sat_v1 jobs (max_parallel=4)...")
    res = run_batch(jobs, max_parallel=4)
    Path("multi_sat_v1_results.json").write_text(json.dumps(res, indent=2))
    hits = [(r["tag"], r["k"]) for r in res if r.get("status") == "SAT"]
    log(f"\nDONE in {time.time()-T0:.1f}s! SAT hits ({len(hits)}): {hits}")


if __name__ == "__main__":
    main()

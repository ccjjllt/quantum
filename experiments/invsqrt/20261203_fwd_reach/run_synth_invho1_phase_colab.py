#!/usr/bin/env python3
"""Colab CPU: Test pycryptosat/pysat availability AND run exact phase-polynomial synthesis
on b1262 (cur=3), b1315 (cur=3), b1354 (cur=3), b1380 (cur=4) = 6.50 TE total!

Tests BOTH:
  (A) Model-1: K CCX (chained, t_g = L_g(x, t_<g) & R_g(x, t_<g)) + free quadratic Q(x, t_1..t_K)
  (B) Model-2: (K-1) CCX + 1 CCZ(A(x, t), B(x, t), C(x, t)) + free quadratic Q(x, t_1..t_{K-1})
  (C) Model-3: (K-2) CCX + 2 CCZ (for K=2: 2 independent CCZs!) + free quadratic Q(x, t)
Every SAT solution is immediately verified on 100% of reachable rows!
"""
import json, subprocess, sys, time
from pathlib import Path

# Install pycryptosat + python-sat if missing
for pkg, mod in [("pycryptosat", "pycryptosat"), ("python-sat", "pysat")]:
    try:
        __import__(mod)
    except ImportError:
        print(f"Installing {pkg}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import pycryptosat
from pysat.solvers import Cadical195

TABLES = {"b1262": {"data_qs": [16, 17, 18, 19, 20, 21, 30, 35], "anc_qs": [22, 27, 34], "all_zeros": [22, 27, 34], "s_pc": 22284, "e_pc": 22375, "rows": [[4, 1], [5, 1], [6, 1], [7, 0], [8, 0], [14, 1], [15, 1], [16, 1], [17, 1], [19, 0], [20, 0], [29, 0], [30, 1], [31, 1], [32, 0], [33, 0], [35, 1], [36, 1], [38, 1], [50, 0], [51, 0], [52, 0], [54, 0], [55, 0], [56, 1], [58, 1], [59, 1], [60, 1], [62, 1], [63, 1], [68, 1], [69, 1], [70, 0], [71, 0], [72, 0], [73, 0], [79, 1], [80, 1], [81, 0], [82, 0], [83, 0], [84, 0], [85, 0], [94, 1], [95, 1], [96, 0], [97, 1], [98, 1], [99, 1], [100, 1], [101, 1], [102, 1], [113, 1], [114, 0], [116, 0], [117, 0], [118, 0], [120, 0], [121, 0], [122, 1], [124, 1], [125, 1], [126, 1], [128, 1], [129, 1], [130, 0], [131, 1], [132, 0], [137, 1], [138, 0], [139, 0], [141, 0], [142, 0], [149, 0], [150, 0], [151, 0], [152, 0], [153, 0], [154, 1], [155, 1], [166, 0], [167, 0], [168, 0], [170, 0], [171, 0], [173, 0], [174, 1], [175, 1], [176, 1], [177, 1], [192, 1], [193, 1], [194, 1], [195, 1], [196, 0], [201, 1], [202, 0], [203, 1], [204, 0], [205, 0], [206, 0], [214, 0], [215, 0], [217, 1], [218, 1], [219, 1], [220, 1], [221, 1], [230, 0], [232, 0], [233, 0], [234, 0], [235, 1], [236, 0], [237, 0], [239, 1], [240, 1]]}, "b1315": {"data_qs": [16, 17, 18, 19, 20, 21, 22, 30], "anc_qs": [27, 34, 35], "all_zeros": [27, 34, 35], "s_pc": 22909, "e_pc": 23006, "rows": [[9, 1], [11, 1], [12, 1], [13, 1], [14, 1], [16, 0], [17, 0], [18, 0], [19, 0], [20, 0], [21, 0], [38, 1], [39, 1], [40, 1], [41, 1], [42, 1], [44, 1], [45, 1], [46, 1], [47, 1], [48, 1], [49, 1], [51, 0], [52, 0], [53, 0], [55, 0], [56, 0], [58, 0], [59, 0], [60, 0], [62, 0], [63, 0], [64, 1], [65, 1], [66, 1], [67, 1], [68, 1], [69, 0], [70, 0], [71, 0], [72, 0], [85, 1], [86, 1], [87, 1], [88, 1], [89, 1], [90, 1], [91, 1], [92, 1], [93, 1], [94, 0], [95, 0], [97, 0], [98, 0], [100, 0], [101, 0], [137, 1], [138, 1], [139, 1], [140, 1], [141, 1], [142, 0], [143, 0], [145, 0], [146, 0], [147, 0], [148, 0], [167, 1], [168, 1], [170, 1], [171, 1], [172, 1], [174, 1], [175, 1], [176, 1], [177, 0], [178, 0], [179, 0], [181, 0], [182, 0], [183, 0], [184, 0], [185, 0], [186, 0], [188, 0], [189, 0], [190, 0], [192, 1], [193, 1], [194, 1], [195, 1], [196, 0], [197, 0], [198, 0], [199, 0], [200, 0], [201, 0], [213, 1], [215, 1], [216, 1], [218, 1], [219, 1], [221, 0], [222, 0], [224, 0], [225, 0], [226, 0], [227, 0], [228, 0], [229, 0], [230, 0]]}, "b1354": {"data_qs": [16, 17, 18, 19, 20, 21, 30, 35], "anc_qs": [22, 27, 34], "all_zeros": [22, 27, 34], "s_pc": 23381, "e_pc": 23431, "rows": [[21, 1], [22, 1], [23, 1], [24, 1], [25, 1], [27, 1], [28, 1], [30, 1], [31, 1], [32, 1], [33, 1], [34, 1], [35, 1], [36, 1], [37, 1], [38, 1], [40, 0], [41, 0], [43, 0], [44, 0], [46, 0], [47, 0], [49, 0], [50, 0], [51, 0], [52, 0], [53, 0], [54, 0], [56, 0], [57, 0], [59, 0], [60, 0], [62, 0], [63, 0], [86, 1], [87, 1], [88, 1], [89, 1], [90, 1], [91, 1], [92, 1], [93, 1], [94, 1], [95, 1], [96, 1], [97, 1], [99, 1], [100, 1], [102, 0], [103, 0], [105, 0], [106, 0], [107, 0], [108, 0], [109, 0], [110, 0], [112, 0], [113, 0], [115, 0], [116, 0], [118, 0], [119, 0], [121, 0], [122, 0], [123, 0], [124, 0], [125, 0], [126, 0], [128, 1], [129, 1], [130, 1], [131, 1], [132, 1], [133, 1], [134, 1], [135, 1], [136, 1], [137, 1], [138, 0], [139, 0], [140, 0], [141, 0], [142, 0], [143, 0], [145, 0], [146, 0], [147, 0], [148, 0], [192, 1], [193, 1], [194, 1], [195, 1], [196, 1], [197, 1], [198, 1], [199, 1], [200, 1], [201, 0], [202, 0], [203, 0], [204, 0], [205, 0], [206, 0], [208, 0], [209, 0], [210, 0], [211, 0], [212, 0], [213, 0]]}, "b1380": {"data_qs": [17, 18, 19, 20, 21, 23, 30], "anc_qs": [22, 27, 34, 35], "all_zeros": [22, 27, 34, 35], "s_pc": 23677, "e_pc": 23717, "rows": [[0, 1], [1, 1], [2, 1], [3, 1], [4, 1], [5, 1], [6, 1], [7, 1], [8, 1], [9, 1], [10, 1], [11, 0], [13, 0], [14, 0], [15, 0], [17, 0], [18, 0], [19, 0], [21, 0], [22, 0], [23, 0], [25, 0], [26, 0], [27, 0], [29, 0], [30, 0], [31, 0], [32, 1], [33, 1], [34, 1], [35, 1], [36, 1], [37, 1], [38, 1], [39, 1], [40, 1], [41, 1], [42, 1], [43, 0], [44, 0], [46, 0], [47, 0], [48, 0], [50, 0], [51, 0], [52, 0], [54, 0], [55, 0], [56, 0], [58, 0], [59, 0], [60, 0], [62, 0], [63, 0], [64, 1], [65, 1], [66, 1], [67, 1], [68, 1], [69, 1], [70, 1], [71, 1], [72, 1], [73, 1], [74, 1], [75, 0], [76, 0], [77, 0], [79, 0], [80, 0], [81, 0], [83, 0], [84, 0], [85, 0], [87, 0], [88, 0], [89, 0], [91, 0], [92, 0], [93, 0], [95, 0], [96, 1], [97, 1], [98, 1], [99, 1], [100, 1], [101, 1], [102, 1], [103, 1], [104, 1], [105, 1], [106, 0], [108, 0], [109, 0], [110, 0], [112, 0], [113, 0], [114, 0], [116, 0], [117, 0], [118, 0], [120, 0], [121, 0], [122, 0], [124, 0], [125, 0], [126, 0]]}}

def solve_phase_model(name, data_qs, rows, n_ccx, n_ccz, use_cms=True, max_sec=45.0):
    """Exact synthesis of phase P(x) mod 2 using n_ccx chained CCX ancillas + n_ccz CCZ gates + free Q(x, t).
    Uses pycryptosat native XOR clauses (threads=1)!
    Notice:
      wires = [x_0..x_{m-1}, t_0..t_{n_ccx-1}]  (total W = m + n_ccx wires)
      For each CCX g in 0..n_ccx-1:
        inputs allowed: 1, x_0..x_{m-1}, t_0..t_{g-1}  (size w_g = 1 + m + g)
        L_g(r) = XOR of selected inputs on row r
        R_g(r) = XOR of selected inputs on row r
        t_g(r) = L_g(r) & R_g(r)
      For each CCZ h in 0..n_ccz-1:
        inputs allowed: 1, x_0..x_{m-1}, t_0..t_{n_ccx-1} (size 1 + W)
        A_h(r), B_h(r), C_h(r) are affine functions
        u_h(r) = A_h(r) & B_h(r) & C_h(r)
      Final phase on row r:
        P(r) = c0 ^ XOR_i c_i * wire_i(r) ^ XOR_{i<j} q_{ij} * (wire_i(r) & wire_j(r)) ^ XOR_h u_h(r)
    """
    t0 = time.time()
    m = len(data_qs)
    N = len(rows)
    W = m + n_ccx

    # Build variable allocator
    nxt = [1]
    def nv():
        v = nxt[0]; nxt[0] += 1; return v

    # Note: pycryptosat supports threads=1 and native add_xor_clause!
    # Wait: pycryptosat doesn't have a built-in wallclock timeout parameter in solve()
    # unless we set max_conflicts or run in a child process! Use multiprocessing child with timeout!
    clauses = []
    xors = []

    def add_and(out, a, b):
        # out <=> a & b
        clauses.append([-out, a])
        clauses.append([-out, b])
        clauses.append([out, -a, -b])

    def add_xor(lits, rhs=False):
        # XOR of positive vars in lits == rhs
        xors.append((list(lits), bool(rhs)))

    # Mask variables for CCXs
    ccx_L_coef = []
    ccx_R_coef = []
    # Wire values on each row: row_x[r][i] is constant 0 or 1; row_t[r][g] is SAT var
    row_x = [[(p >> i) & 1 for i in range(m)] for p, _ in rows]
    row_p = [ph for _, ph in rows]

    row_t = [[nv() for _ in range(n_ccx)] for _ in range(N)]

    for g in range(n_ccx):
        # coefs: [const, x_0..x_{m-1}, t_0..t_{g-1}]
        cL = [nv() for _ in range(1 + m + g)]
        cR = [nv() for _ in range(1 + m + g)]
        ccx_L_coef.append(cL)
        ccx_R_coef.append(cR)
        for r in range(N):
            # L_val(r) = cL[0] ^ XOR_{i: x_i=1} cL[1+i] ^ XOR_{k<g} (cL[1+m+k] & row_t[r][k])
            lv = nv()
            rv = nv()
            l_terms = [lv, cL[0]]
            r_terms = [rv, cR[0]]
            for i in range(m):
                if row_x[r][i]:
                    l_terms.append(cL[1 + i])
                    r_terms.append(cR[1 + i])
            for k in range(g):
                pL = nv(); add_and(pL, cL[1 + m + k], row_t[r][k]); l_terms.append(pL)
                pR = nv(); add_and(pR, cR[1 + m + k], row_t[r][k]); r_terms.append(pR)
            add_xor(l_terms, False)
            add_xor(r_terms, False)
            add_and(row_t[r][g], lv, rv)

    # Mask variables for CCZs
    ccz_A_coef, ccz_B_coef, ccz_C_coef = [], [], []
    row_u = [[nv() for _ in range(n_ccz)] for _ in range(N)]
    for h in range(n_ccz):
        cA = [nv() for _ in range(1 + W)]
        cB = [nv() for _ in range(1 + W)]
        cC = [nv() for _ in range(1 + W)]
        ccz_A_coef.append(cA); ccz_B_coef.append(cB); ccz_C_coef.append(cC)
        for r in range(N):
            av, bv, cv = nv(), nv(), nv()
            a_t, b_t, c_t = [av, cA[0]], [bv, cB[0]], [cv, cC[0]]
            for i in range(m):
                if row_x[r][i]:
                    a_t.append(cA[1 + i]); b_t.append(cB[1 + i]); c_t.append(cC[1 + i])
            for k in range(n_ccx):
                pA = nv(); add_and(pA, cA[1 + m + k], row_t[r][k]); a_t.append(pA)
                pB = nv(); add_and(pB, cB[1 + m + k], row_t[r][k]); b_t.append(pB)
                pC = nv(); add_and(pC, cC[1 + m + k], row_t[r][k]); c_t.append(pC)
            add_xor(a_t, False); add_xor(b_t, False); add_xor(c_t, False)
            ab = nv(); add_and(ab, av, bv)
            add_and(row_u[r][h], ab, cv)

    # Quadratic phase coefficients over W = m + n_ccx wires!
    q0 = nv()
    q1 = [nv() for _ in range(W)]
    q2 = {}
    for i in range(W):
        for j in range(i + 1, W):
            q2[(i, j)] = nv()

    # Precompute pair products t_a & t_b on each row
    for r in range(N):
        terms = [q0]
        # Linear x_i
        for i in range(m):
            if row_x[r][i]:
                terms.append(q1[i])
        # Linear t_k
        for k in range(n_ccx):
            p1 = nv(); add_and(p1, q1[m + k], row_t[r][k]); terms.append(p1)
        # Quad x_i & x_j
        for i in range(m):
            if not row_x[r][i]: continue
            for j in range(i + 1, m):
                if row_x[r][j]:
                    terms.append(q2[(i, j)])
        # Quad x_i & t_k
        for i in range(m):
            if not row_x[r][i]: continue
            for k in range(n_ccx):
                pxt = nv(); add_and(pxt, q2[(i, m + k)], row_t[r][k]); terms.append(pxt)
        # Quad t_a & t_b
        for a in range(n_ccx):
            for b in range(a + 1, n_ccx):
                tab = nv(); add_and(tab, row_t[r][a], row_t[r][b])
                ptab = nv(); add_and(ptab, q2[(m + a, m + b)], tab); terms.append(ptab)
        # CCZ terms
        for h in range(n_ccz):
            terms.append(row_u[r][h])
        add_xor(terms, bool(row_p[r]))

    # Run pycryptosat in a subprocess with hard wallclock timeout!
    import multiprocessing as mp
    def _worker(clauses_in, xors_in, q_out):
        s = pycryptosat.Solver(threads=1)
        for c in clauses_in:
            s.add_clause(c)
        for lits, rhs in xors_in:
            s.add_xor_clause(lits, rhs)
        sat, sol = s.solve()
        q_out.put((bool(sat), list(sol) if sat else None))

    q_out = mp.Queue()
    p = mp.Process(target=_worker, args=(clauses, xors, q_out))
    p.start()
    p.join(max_sec)
    if p.is_alive():
        p.terminate(); p.join()
        return "TOUT", time.time() - t0, None
    sat, sol = q_out.get()
    dt = time.time() - t0
    if not sat:
        return "UNSAT", dt, None

    # Decode and verify on 100% of rows!
    def val(v): return 1 if sol[v] else 0
    dec = {
        "n_ccx": n_ccx, "n_ccz": n_ccz, "data_qs": data_qs,
        "ccx": [([val(v) for v in ccx_L_coef[g]], [val(v) for v in ccx_R_coef[g]]) for g in range(n_ccx)],
        "ccz": [([val(v) for v in ccz_A_coef[h]], [val(v) for v in ccz_B_coef[h]], [val(v) for v in ccz_C_coef[h]]) for h in range(n_ccz)],
        "q0": val(q0),
        "q1": [val(v) for v in q1],
        "q2": [[i, j] for (i, j), v in q2.items() if val(v)],
    }
    # Independent replay verification!
    for p_int, ph_exp in rows:
        w = [(p_int >> i) & 1 for i in range(m)]
        for cL, cR in dec["ccx"]:
            lv = cL[0]
            rv = cR[0]
            for idx, bit in enumerate(w):
                if cL[1 + idx]: lv ^= bit
                if cR[1 + idx]: rv ^= bit
            w.append(lv & rv)
        ph = dec["q0"]
        for idx, bit in enumerate(w):
            if dec["q1"][idx] and bit: ph ^= 1
        for i, j in dec["q2"]:
            if w[i] and w[j]: ph ^= 1
        for cA, cB, cC in dec["ccz"]:
            av, bv, cv = cA[0], cB[0], cC[0]
            for idx, bit in enumerate(w):
                if cA[1 + idx]: av ^= bit
                if cB[1 + idx]: bv ^= bit
                if cC[1 + idx]: cv ^= bit
            ph ^= (av & bv & cv)
        assert ph == ph_exp, f"VERIFY FAILED on row {p_int}!"
    return "SAT", dt, dec

# Run fast sweep across ALL 4 blocks!
# Note: cur costs are: b1262=3, b1315=3, b1354=3, b1380=4!
TESTS = [
    # 2-Toffoli models for b1262, b1315, b1354 (saves -0.50 TE EACH!)
    ("b1380", 2, 0, 20.0), ("b1380", 1, 1, 20.0), ("b1380", 0, 2, 15.0),
    ("b1380", 3, 0, 35.0), ("b1380", 2, 1, 35.0), ("b1380", 1, 2, 35.0),
    ("b1354", 2, 0, 25.0), ("b1354", 1, 1, 25.0), ("b1354", 0, 2, 15.0),
    ("b1315", 2, 0, 25.0), ("b1315", 1, 1, 25.0), ("b1315", 0, 2, 15.0),
    ("b1262", 2, 0, 25.0), ("b1262", 1, 1, 25.0), ("b1262", 0, 2, 15.0),
]
hits = {}
for bname, nc, nz, tmax in TESTS:
    tb = TABLES[bname]
    st_res, dt, dec = solve_phase_model(bname, tb["data_qs"], tb["rows"], nc, nz, max_sec=tmax)
    tot = nc + nz
    print(f"  {bname} (cur_T={'4' if bname=='b1380' else '3'}) | {nc} CCX + {nz} CCZ (tot={tot}) -> {st_res:5s} ({dt:5.2f}s)", flush=True)
    if st_res == "SAT":
        hits[f"{bname}_{nc}ccx_{nz}ccz"] = dec
        print(f"    *** VERIFIED HIT FOR {bname} AT {tot} TOFFOLIS!! ***", flush=True)
        print(f"    DEC = {json.dumps(dec)}", flush=True)
print(f"\nDONE! Total hits: {len(hits)}", flush=True)

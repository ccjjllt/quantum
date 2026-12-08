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

TABLES = __TABLES_JSON__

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

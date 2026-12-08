#!/usr/bin/env python3
"""Pack Kernel I: Exact GL(n,2) controlled-transvection SAT synthesis for
invsqrt normalizer shifts (Block C R5^s, Block A R4^s, Block A+B, Block B+C)
using CryptoMiniSat5 (pycryptosat) and CaDiCaL153 on Kaggle CPU.
"""
import json
import os
from pathlib import Path

OUT_DIR = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261203_gl4_shift/kaggle_gl4_shift_sat")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCRIPT = r'''#!/usr/bin/env python3
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

t0 = time.time()
print("=== Kernel I: GL(n,2) Controlled-Transvection SAT Synthesis ===", flush=True)

# Install pycryptosat + python-sat
for pkg in ["pycryptosat", "python-sat"]:
    try:
        __import__("pycryptosat" if pkg == "pycryptosat" else "pysat")
        print(f"{pkg} already installed", flush=True)
    except ImportError:
        print(f"Installing {pkg}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import pycryptosat
from pysat.solvers import Solver as PySatSolver

# 16 reachable control tuples [q25, q26, q28, q29, q31, q32, q33] at L34110 -> k60
CTRL_TUPLES_K60 = [
    ((1, 0, 0, 0, 0, 0, 0), 0),
    ((0, 0, 0, 0, 0, 1, 0), 1),
    ((0, 0, 0, 0, 0, 0, 1), 2),
    ((0, 0, 0, 0, 0, 1, 1), 3),
    ((0, 0, 1, 1, 1, 0, 0), 4),
    ((0, 1, 1, 0, 0, 0, 0), 4),
    ((0, 0, 1, 1, 0, 1, 0), 5),
    ((0, 1, 1, 0, 1, 1, 0), 5),
    ((0, 0, 1, 0, 1, 0, 1), 6),
    ((0, 1, 1, 1, 0, 0, 1), 6),
    ((0, 0, 1, 0, 0, 1, 1), 7),
    ((0, 1, 1, 1, 1, 1, 1), 7),
    ((0, 1, 0, 0, 0, 0, 0), 8),
    ((0, 1, 0, 0, 0, 1, 0), 9),
    ((0, 1, 0, 0, 0, 0, 1), 10),
    ((1, 1, 0, 0, 0, 1, 1), 11),
]

def matmul(A, B, n):
    out = []
    for i in range(n):
        r = 0
        ai = A[i]
        for j in range(n):
            if (ai >> j) & 1:
                r ^= B[j]
        out.append(r)
    return tuple(out)

def mat_powers(R, order, n):
    I = tuple(1 << i for i in range(n))
    ps = [I]
    for _ in range(order - 1):
        ps.append(matmul(ps[-1], R, n))
    assert matmul(ps[-1], R, n) == I
    return ps

def block_diag(A, na, B, nb):
    return tuple(list(A) + [row << na for row in B])

# Standard companion / cyclic shift generators
R3 = (3, 1)                # 2x2 order 3: (q0^q2, q0)
R4 = (2, 4, 8, 1)          # 4x4 order 4: cyclic shift
R5 = (3, 5, 9, 1)          # 4x4 order 5: Block C generator

P_R3 = mat_powers(R3, 3, 2)
P_R4 = mat_powers(R4, 4, 4)
P_R5 = mat_powers(R5, 5, 4)
P_A_B = [block_diag(P_R4[k % 4], 4, P_R3[k % 3], 2) for k in range(12)]
P_B_C = [block_diag(P_R3[k % 3], 2, P_R5[k % 5], 4) for k in range(12)]


class Builder:
    def __init__(self, use_xor=True):
        self.nv = 0
        self.clauses = []
        self.xors = []
        self.use_xor = use_xor

    def var(self):
        self.nv += 1
        return self.nv

    def add_cl(self, cl):
        self.clauses.append(list(cl))

    def add_xor(self, lits, rhs=False):
        # lits: list of positive var ids; sum(lits) % 2 == rhs
        lits = list(lits)
        if not lits:
            if rhs:
                self.clauses.append([])
            return
        if self.use_xor:
            self.xors.append((lits, bool(rhs)))
        else:
            # Chain binary XORs via Tseitin
            cur = lits[0]
            for nxt in lits[1:-1]:
                z = self.var()
                self._xor2(cur, nxt, z)
                cur = z
            if len(lits) == 1:
                self.clauses.append([cur if rhs else -cur])
            else:
                last = lits[-1]
                # cur ^ last == rhs
                if rhs:
                    self.clauses.append([cur, last])
                    self.clauses.append([-cur, -last])
                else:
                    self.clauses.append([cur, -last])
                    self.clauses.append([-cur, last])

    def _xor2(self, a, b, z):
        self.clauses.append([-a, -b, -z])
        self.clauses.append([a, b, -z])
        self.clauses.append([a, -b, z])
        self.clauses.append([-a, b, z])

    def make_and(self, a, b):
        z = self.var()
        self.clauses.append([-z, a])
        self.clauses.append([-z, b])
        self.clauses.append([-a, -b, z])
        return z

    def make_and3(self, a, b, c):
        z = self.var()
        self.clauses.append([-z, a])
        self.clauses.append([-z, b])
        self.clauses.append([-z, c])
        self.clauses.append([-a, -b, -c, z])
        return z


def build_gln_transvection_sat(targets, n, k, use_xor=True, ancilla=0, fix_p0_id=False, linear_ctrl_k60=None):
    """
    Encode existence of k controlled transvections E_t = I + u_t v_t^T in GL(n+ancilla, 2)
    such that for every s in 0..len(targets)-1:
      - If ancilla == 0:
          M_k^{(s)} == targets[s] * M_k^{(0)}   (covers ALL pre/post Cliffords P, Q in GL(n,2)!)
          (If fix_p0_id=True: forces c_{0,t}=0 so M_k^{(0)} == I_n.)
      - If ancilla == 1:
          M_0^{(s)} is (n+1) x n matrix: top n x n is I_n, row n is free 4-bit w_init.
          M_t^{(s)} = E_t^{c_{s,t}} * M_{t-1}^{(s)}  ((n+1) x n matrix).
          At t = k:
            top n x n: M_k^{(s)}[0..n-1] == targets[s] * M_k^{(0)}[0..n-1]
            row n:     M_k^{(s)}[n, j] == XOR_{r=0..n-1} (alpha_r & M_k^{(s)}[r, j])
            for a fixed n-bit vector alpha (so CX by alpha restores ancilla to 0 for ALL s!).
    If linear_ctrl_k60 is provided (list of (ctrl_vec_7, s_idx) pairs):
      constrain c_{s, t} to be an affine function of the 7 control bits!
    """
    m = n + ancilla
    S = len(targets)
    b = Builder(use_xor=use_xor)

    u = [[b.var() for _ in range(m)] for _ in range(k)]
    v = [[b.var() for _ in range(m)] for _ in range(k)]
    c = [[b.var() for _ in range(k)] for _ in range(S)]

    # Each transvection: v_t^T u_t == 0, u_t != 0, v_t != 0
    for t in range(k):
        uv = [b.make_and(u[t][r], v[t][r]) for r in range(m)]
        b.add_xor(uv, rhs=False)
        b.add_cl(u[t])
        b.add_cl(v[t])

    if fix_p0_id:
        for t in range(k):
            b.add_cl([-c[0][t]])

    # Optional linear-control constraint over the 16 reachable 7-bit ctrl tuples
    lin_w = None
    if linear_ctrl_k60 is not None:
        lin_w = [[b.var() for _ in range(8)] for _ in range(k)]  # 7 bits + const
        for cv, s_idx in linear_ctrl_k60:
            for t in range(k):
                lits = [c[s_idx][t], lin_w[t][7]]
                for bi in range(7):
                    if cv[bi]:
                        lits.append(lin_w[t][bi])
                b.add_xor(lits, rhs=False)

    # Initial matrix M_0: m x n
    w_init = [b.var() for _ in range(n)] if ancilla == 1 else None
    alpha = [b.var() for _ in range(n)] if ancilla == 1 else None

    # Create M_step[s][i][j]
    # At t=0: top n x n is I_n (constant); if ancilla==1, row n is w_init[j]
    M_cur = []
    for s in range(S):
        mat = []
        for i in range(n):
            row = []
            for j in range(n):
                vv = b.var()
                b.add_cl([vv if i == j else -vv])
                row.append(vv)
            mat.append(row)
        if ancilla == 1:
            mat.append(list(w_init))
        M_cur.append(mat)

    # Apply k steps
    for t in range(k):
        M_next = []
        for s in range(S):
            # dot_j = XOR_{r=0..m-1} (v[t][r] & M_cur[s][r][j])
            dot = []
            for j in range(n):
                prods = [b.make_and(v[t][r], M_cur[s][r][j]) for r in range(m)]
                dj = b.var()
                b.add_xor(prods + [dj], rhs=False)
                dot.append(dj)
            # active_dot_j = c[s][t] & dot[j]
            adot = [b.make_and(c[s][t], dot[j]) for j in range(n)]
            mat = []
            for i in range(m):
                row = []
                for j in range(n):
                    delta = b.make_and(u[t][i], adot[j])
                    nxt = b.var()
                    b.add_xor([M_cur[s][i][j], delta, nxt], rhs=False)
                    row.append(nxt)
                mat.append(row)
            M_next.append(mat)
        M_cur = M_next

    # Final constraints: for s = 1..S-1, M_cur[s][0..n-1] == targets[s] * M_cur[0][0..n-1]
    for s in range(1, S):
        T = targets[s]
        for i in range(n):
            row_mask = T[i]
            for j in range(n):
                lits = [M_cur[s][i][j]]
                for r in range(n):
                    if (row_mask >> r) & 1:
                        lits.append(M_cur[0][r][j])
                b.add_xor(lits, rhs=False)

    # Ancilla cleanliness constraint: row n == sum_r alpha_r * row r for ALL s=0..S-1
    if ancilla == 1:
        for s in range(S):
            for j in range(n):
                prods = [b.make_and(alpha[r], M_cur[s][r][j]) for r in range(n)]
                b.add_xor(prods + [M_cur[s][n][j]], rhs=False)

    meta = {"u": u, "v": v, "c": c, "M_final": M_cur, "w_init": w_init, "alpha": alpha, "lin_w": lin_w, "m": m, "n": n, "k": k, "S": S}
    return b, meta


def _solve_cms_proc(clauses, xors, q):
    s = pycryptosat.Solver(threads=1)
    for cl in clauses:
        s.add_clause(cl)
    for lits, rhs in xors:
        s.add_xor_clause(lits, rhs)
    sat, sol = s.solve()
    q.put((sat, list(sol) if sat else None))


def _solve_cadical_proc(clauses, q):
    with PySatSolver(name="cadical153", bootstrap_with=clauses) as s:
        sat = s.solve()
        sol = s.get_model() if sat else None
        q.put((sat, sol))


def run_sat_with_timeout(b, solver_kind, timeout_s):
    q = mp.Queue()
    if solver_kind == "cms":
        p = mp.Process(target=_solve_cms_proc, args=(b.clauses, b.xors, q))
    else:
        p = mp.Process(target=_solve_cadical_proc, args=(b.clauses, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(3)
        if p.is_alive():
            p.kill()
            p.join(2)
        return "TIMEOUT", None
    if q.empty():
        return "ERROR", None
    sat, sol = q.get()
    if not sat:
        return "UNSAT", None
    return "SAT", sol


def decode_and_verify(sol, solver_kind, meta, targets):
    if solver_kind == "cms":
        val = lambda vid: 1 if sol[vid] else 0
    else:
        smap = {abs(x): (1 if x > 0 else 0) for x in sol}
        val = lambda vid: smap.get(vid, 0)

    m, n, k, S = meta["m"], meta["n"], meta["k"], meta["S"]
    us = [sum(val(meta["u"][t][i]) << i for i in range(m)) for t in range(k)]
    vs = [sum(val(meta["v"][t][i]) << i for i in range(m)) for t in range(k)]
    cs = [[val(meta["c"][s][t]) for t in range(k)] for s in range(S)]
    w_init = [val(x) for x in meta["w_init"]] if meta["w_init"] else None
    alpha = [val(x) for x in meta["alpha"]] if meta["alpha"] else None
    lin_w = [[val(x) for x in row] for row in meta["lin_w"]] if meta["lin_w"] else None

    # Independently verify!
    for t in range(k):
        assert us[t] != 0 and vs[t] != 0 and ((us[t] & vs[t]).bit_count() % 2 == 0)
    finals = []
    for s in range(S):
        # M is m x n matrix represented as list of m n-bit row ints
        M = [1 << i for i in range(n)]
        if m == n + 1:
            M.append(sum(w_init[j] << j for j in range(n)))
        for t in range(k):
            if cs[s][t]:
                # dot row = XOR of M[r] for r where vs[t] has bit r
                dot = 0
                for r in range(m):
                    if (vs[t] >> r) & 1:
                        dot ^= M[r]
                for i in range(m):
                    if (us[t] >> i) & 1:
                        M[i] ^= dot
        finals.append(M)

    P0 = tuple(finals[0][:n])
    for s in range(S):
        expected = matmul(targets[s], P0, n)
        assert tuple(finals[s][:n]) == expected, f"Mismatch at s={s}"
        if m == n + 1:
            chk = 0
            for r in range(n):
                if alpha[r]:
                    chk ^= finals[s][r]
            assert finals[s][n] == chk, f"Ancilla dirty at s={s}"

    return {
        "u": us,
        "v": vs,
        "c": cs,
        "P0": list(P0),
        "w_init": w_init,
        "alpha": alpha,
        "lin_w": lin_w,
        "verified": True,
    }


def worker_job(worker_id, jobs, out_path):
    results = []
    for job in jobs:
        name = job["name"]
        targets = job["targets"]
        n = job["n"]
        k = job["k"]
        ancilla = job.get("ancilla", 0)
        solver_kind = job["solver"]
        timeout_s = job["timeout_s"]
        fix_p0 = job.get("fix_p0_id", False)
        lin_ctrl = job.get("linear_ctrl_k60", None)

        ts = time.time()
        use_xor = (solver_kind == "cms")
        b, meta = build_gln_transvection_sat(
            targets, n, k, use_xor=use_xor, ancilla=ancilla,
            fix_p0_id=fix_p0, linear_ctrl_k60=lin_ctrl
        )
        print(f"[W{worker_id}] START {name} (n={n}, anc={ancilla}, k={k}, {solver_kind}, nv={b.nv}, cl={len(b.clauses)}, xr={len(b.xors)}, to={timeout_s}s)", flush=True)
        status, sol = run_sat_with_timeout(b, solver_kind, timeout_s)
        dt = round(time.time() - ts, 2)
        rec = {"name": name, "n": n, "ancilla": ancilla, "k": k, "solver": solver_kind, "status": status, "elapsed_s": dt}
        if status == "SAT":
            rec["solution"] = decode_and_verify(sol, solver_kind, meta, targets)
            print(f"[W{worker_id}] *** SAT VERIFIED *** {name} in {dt}s! u={rec['solution']['u']} v={rec['solution']['v']}", flush=True)
        else:
            print(f"[W{worker_id}] {status} {name} in {dt}s", flush=True)
        results.append(rec)
        # Incremental save
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    # Quick 0.1s self-test on R3 (2x2): k=2 must be UNSAT, k=3 must be SAT!
    b2, m2 = build_gln_transvection_sat(P_R3, 2, 2, use_xor=True)
    st2, _ = run_sat_with_timeout(b2, "cms", 10)
    b3, m3 = build_gln_transvection_sat(P_R3, 2, 3, use_xor=True)
    st3, sol3 = run_sat_with_timeout(b3, "cms", 10)
    assert st2 == "UNSAT" and st3 == "SAT", f"Self-test failed: {st2}, {st3}"
    dec3 = decode_and_verify(sol3, "cms", m3, P_R3)
    print(f"Self-test PASS: R3 k=2 UNSAT, k=3 SAT verified (u={dec3['u']}, v={dec3['v']})", flush=True)

    lin_r5 = [(cv, k60 % 5) for cv, k60 in CTRL_TUPLES_K60]
    lin_r4 = [(cv, k60 % 4) for cv, k60 in CTRL_TUPLES_K60]
    lin_12 = [(cv, k60) for cv, k60 in CTRL_TUPLES_K60]

    # 4 parallel non-daemonic workers!
    w1_jobs = [
        {"name": "R4_GL4_k3_cms", "targets": P_R4, "n": 4, "k": 3, "solver": "cms", "timeout_s": 300},
        {"name": "R5_GL4_k4_cms", "targets": P_R5, "n": 4, "k": 4, "solver": "cms", "timeout_s": 300},
        {"name": "R5_GL4_k5_cms", "targets": P_R5, "n": 4, "k": 5, "solver": "cms", "timeout_s": 2400},
        {"name": "R5_GL4_k6_lin_cms", "targets": P_R5, "n": 4, "k": 6, "solver": "cms", "timeout_s": 2400, "linear_ctrl_k60": lin_r5},
        {"name": "R5_GL4_k6_free_cms", "targets": P_R5, "n": 4, "k": 6, "solver": "cms", "timeout_s": 2400},
    ]
    w2_jobs = [
        {"name": "R5_GL4_k5_cadical", "targets": P_R5, "n": 4, "k": 5, "solver": "cadical", "timeout_s": 1800},
        {"name": "R5_GL4_k6_free_cadical", "targets": P_R5, "n": 4, "k": 6, "solver": "cadical", "timeout_s": 1800},
        {"name": "R5_GL4_k6_lin_cadical", "targets": P_R5, "n": 4, "k": 6, "solver": "cadical", "timeout_s": 1800, "linear_ctrl_k60": lin_r5},
        {"name": "R5_GL4_k5_lin_cms", "targets": P_R5, "n": 4, "k": 5, "solver": "cms", "timeout_s": 1800, "linear_ctrl_k60": lin_r5},
    ]
    w3_jobs = [
        {"name": "R5_GL5_anc1_k5_cms", "targets": P_R5, "n": 4, "k": 5, "ancilla": 1, "solver": "cms", "timeout_s": 2400},
        {"name": "R5_GL5_anc1_k6_lin_cms", "targets": P_R5, "n": 4, "k": 6, "ancilla": 1, "solver": "cms", "timeout_s": 2400, "linear_ctrl_k60": lin_r5},
        {"name": "R5_GL5_anc1_k6_free_cms", "targets": P_R5, "n": 4, "k": 6, "ancilla": 1, "solver": "cms", "timeout_s": 2400},
    ]
    w4_jobs = [
        {"name": "AB_GL6_k6_cms", "targets": P_A_B, "n": 6, "k": 6, "solver": "cms", "timeout_s": 2400},
        {"name": "AB_GL6_k6_lin_cms", "targets": P_A_B, "n": 6, "k": 6, "solver": "cms", "timeout_s": 1800, "linear_ctrl_k60": lin_12},
        {"name": "BC_GL6_k9_cms", "targets": P_B_C, "n": 6, "k": 9, "solver": "cms", "timeout_s": 2400},
        {"name": "BC_GL6_k8_cms", "targets": P_B_C, "n": 6, "k": 8, "solver": "cms", "timeout_s": 1800},
    ]

    procs = []
    for wid, jobs in [(1, w1_jobs), (2, w2_jobs), (3, w3_jobs), (4, w4_jobs)]:
        out_p = f"gl4_shift_w{wid}.json"
        p = mp.Process(target=worker_job, args=(wid, jobs, out_p))
        p.start()
        procs.append((wid, p, out_p))

    for wid, p, out_p in procs:
        p.join()

    summary = {}
    for wid, _, out_p in procs:
        if os.path.exists(out_p):
            summary[f"w{wid}"] = json.load(open(out_p))
    with open("gl4_shift_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=== Kernel I DONE in {time.time()-t0:.1f}s ===", flush=True)
'''

(OUT_DIR / "run_gl4_shift_sat.py").write_text(SCRIPT)
meta = {
    "id": "ccjjllt/qcc-inv-gl4-shift-sat-20261203",
    "title": "qcc-inv-gl4-shift-sat-20261203",
    "code_file": "run_gl4_shift_sat.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
}
(OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("Packed Kernel I to:", OUT_DIR)

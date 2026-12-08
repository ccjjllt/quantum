#!/usr/bin/env python3
"""CaDiCaL SAT for 13-gate restricted InvNorm lane (65 legal columns -> -2.00 uncond T/shot = -72 cost!)
and 14-gate FwdNorm even lane (65 legal columns -> -1.00 uncond T/shot = -36 cost!)."""
import json, multiprocessing as mp, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
from pysat.formula import IDPool
from pysat.solvers import Solver

PARTIAL_13 = [
    (292,731),(1462,1901),(1170,2779),(682,819),(682,204),
    (1228,24917),(1638,25258),(924,594),(346,396),(198,262441),
    (726,655459),(396,1835173),(330,918296)
]

ALG_EVEN_15 = [
    (1, 1), (1170, 731), (1462, 2925), (292, 4827),
    (682, 819), (682, 204), (1638, 49493), (1228, 49834),
    (924, 99), (1717, 262309), (1453, 786729),
    (726, 262738), (858, 3670115), (198, 5505189),
    (462, 3146520),
]

def remainder(v, p):
    while v.bit_length() >= p.bit_length():
        v ^= p << (v.bit_length() - p.bit_length())
    return v

def build_invnorm_65(poly):
    """65 legal basis columns for InvNorm with wrap polynomial `poly` (deg 10):
    For e=0..10, j=0..min(9, 10-e): input x = (1<<(j+e)) mod poly (10-bit), target y = 1<<j (10-bit)."""
    cols = []
    for e in range(11):
        for j in range(min(10, 11 - e)):
            x = remainder(1 << (j + e), poly)
            y = 1 << j
            cols.append((e, x, y))
    assert len(cols) == 65
    return cols

def build_fwdnorm_even_65():
    """65 legal basis columns for FwdNorm even (10 inputs -> 11 outputs, shift left by e):
    For e=0..10, j=0..min(9, 10-e): input x = 1<<j (10-bit), target y = 1<<(j+e) (11-bit).
    Note for e=10, j=0: x=1<<0, y=1<<10!"""
    cols = []
    for e in range(11):
        for j in range(min(10, 11 - e)):
            cols.append((e, 1 << j, 1 << (j + e)))
    assert len(cols) == 65
    return cols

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

def _worker_bilinear(q_out, tag, mode, poly, R, fixed_gates, fix_split012, fix_masks):
    """Exact cascaded bilinear SAT for R selector-controlled gates on 65 legal basis columns.
    - mode == 'invnorm': n_in=10, n_out=10, poly=deg-10 wrap poly (e.g. 0x58d, 0x401, etc.)
    - mode == 'fwdeven': n_in=10, n_out=11
    - fixed_gates: list of (mask_11bit, op_mask) for gates 0..len(fixed_gates)-1
    - fix_split012: optional list of length R with entries in {0,1,2} fixing (m[0],m[1],m[2])
      to isolate that shift on {0,1,2} (0 -> (1,0,0), 1 -> (0,1,0), 2 -> (0,0,1))!
    - fix_masks: optional list of R 11-bit masks (fixes ALL masks, searches operands + output!)
    """
    t0 = time.time()
    if mode == "invnorm":
        cols = build_invnorm_65(poly)
        n_in, n_out = 10, 10
    else:
        cols = build_fwdnorm_even_65()
        n_in, n_out = 10, 11

    pool = IDPool(); cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    M = {}  # M[(t, e)] for t=0..R-1, e=0..10
    A = {}  # A[(t, i)] for t=0..R-1, i=0..n_in+t-1
    for t in range(R):
        for e in range(11):
            M[(t, e)] = pool.id()
        for i in range(n_in + t):
            A[(t, i)] = pool.id()
        if t < len(fixed_gates):
            fm, fa = fixed_gates[t]
            for e in range(11):
                cls.append([M[(t, e)] if ((fm >> e) & 1) else -M[(t, e)]])
            for i in range(n_in + t):
                cls.append([A[(t, i)] if ((fa >> i) & 1) else -A[(t, i)]])
        else:
            if fix_masks is not None:
                fm = fix_masks[t]
                for e in range(11):
                    cls.append([M[(t, e)] if ((fm >> e) & 1) else -M[(t, e)]])
            elif fix_split012 is not None:
                s = fix_split012[t]
                # Fix M[t, 0], M[t, 1], M[t, 2] to isolate shift s (up to complement, fix M[t, s]=1, others 0!)
                for e in range(3):
                    cls.append([M[(t, e)] if e == s else -M[(t, e)]])
            else:
                # Symmetry break: M[t, 0] == 0 (complementing M flips gate mod linear!)
                cls.append([-M[(t, 0)]])

    C = {}  # C[(r, i)] for r=0..n_out-1, i=0..n_in+R-1
    for r in range(n_out):
        for i in range(n_in + R):
            C[(r, i)] = pool.id()

    # Evaluate on all 65 legal basis columns!
    for ci, (e, x, y) in enumerate(cols):
        w = [T if ((x >> i) & 1) else F for i in range(n_in)]
        for t in range(R):
            op_val = xor_list([and2(A[(t, i)], w[i]) for i in range(n_in + t)])
            w.append(and2(M[(t, e)], op_val))
        for r in range(n_out):
            out_r = xor_list([and2(C[(r, i)], w[i]) for i in range(n_in + R)])
            cls.append([out_r if ((y >> r) & 1) else -out_r])

    with Solver(name="cadical195", bootstrap_with=cls) as solver:
        sat = solver.solve()
        dt = time.time() - t0
        if not sat:
            q_out.put({"tag": tag, "status": "UNSAT", "time": dt})
            return
        model = set(solver.get_model())
        gates = []
        for t in range(R):
            fm = sum((1 << e) for e in range(11) if M[(t, e)] in model)
            fa = sum((1 << i) for i in range(n_in + t) if A[(t, i)] in model)
            gates.append((fm, fa))
        outs = []
        for r in range(n_out):
            fc = sum((1 << i) for i in range(n_in + R) if C[(r, i)] in model)
            outs.append(fc)
        # Verify on ALL 65 basis columns!
        for e, x, y in cols:
            data = x
            for t, (fm, fa) in enumerate(gates):
                v = ((fm >> e) & 1) & ((data & fa).bit_count() & 1)
                data |= v << (n_in + t)
            got = sum((((data & fc).bit_count() & 1) << r) for r, fc in enumerate(outs))
            assert got == y, f"Verify fail at e={e}, x={x}: got={got} want={y}"
        q_out.put({"tag": tag, "mode": mode, "poly": hex(poly) if poly else None, "R": R,
                   "status": "SAT", "verified": True, "time": dt, "gates": gates, "outs": outs})

def run_task(task):
    tag, mode, poly, R, fg, fs, fm, to = task
    q = mp.Queue()
    p = mp.Process(target=_worker_bilinear, args=(q, tag, mode, poly, R, fg, fs, fm))
    p.start(); p.join(to)
    if p.is_alive():
        p.terminate(); p.join(5)
        res = {"tag": tag, "status": "TIMEOUT", "time": to}
    else:
        res = q.get(timeout=5)
    log(f"DONE {tag:26s} -> {res['status']:7s} in {res.get('time',0):6.2f}s")
    return res

def main():
    p_masks = [m for m, _ in PARTIAL_13]
    # Also check several degree-10 wrap polynomials divisible by (z+1) (even weight, constant term 1):
    # 0x58d (baseline), 0x401 (t^10+1 cyclic!), 0x403 (t^10+t+1? no weight 3 -> odd), 0x407 (weight 4), 0x413 (weight 4), 0x423 (weight 4), 0x443, 0x515 (weight 4), 0x603 (weight 4)
    tasks = [
        # 1) Fix ALL 13 masks of PARTIAL_13, free operands & outputs (very fast!)
        ("inv13_0x58d_fixmasks",   "invnorm", 0x58d, 13, [],               None, p_masks, 90),
        # 2) Fix prefix of PARTIAL_13 (8, 7, 6, 5, 4 gates) with FREE remaining masks & operands!
        ("inv13_0x58d_pref8",      "invnorm", 0x58d, 13, PARTIAL_13[:8],   None, None,    90),
        ("inv13_0x58d_pref7",      "invnorm", 0x58d, 13, PARTIAL_13[:7],   None, None,   120),
        ("inv13_0x58d_pref6",      "invnorm", 0x58d, 13, PARTIAL_13[:6],   None, None,   150),
        ("inv13_0x58d_pref5",      "invnorm", 0x58d, 13, PARTIAL_13[:5],   None, None,   180),
        # 3) Try cyclic t^10+1 (0x401) and other low-weight reciprocal/even-wt polys with 5/4/4 split on {0,1,2}!
        ("inv13_0x401_split544",   "invnorm", 0x401, 13, [], [0]*5+[1]*4+[2]*4, None,    180),
        ("inv13_0x58d_split544",   "invnorm", 0x58d, 13, [], [0]*5+[1]*4+[2]*4, None,    180),
        ("inv13_0x401_interleave", "invnorm", 0x401, 13, [], [0,1,2,0,1,2,0,1,2,0,1,2,0], None, 180),
        ("inv13_0x58d_interleave", "invnorm", 0x58d, 13, [], [0,1,2,0,1,2,0,1,2,0,1,2,0], None, 180),
        ("inv13_0x443_interleave", "invnorm", 0x443, 13, [], [0,1,2,0,1,2,0,1,2,0,1,2,0], None, 150),
        ("inv13_0x515_interleave", "invnorm", 0x515, 13, [], [0,1,2,0,1,2,0,1,2,0,1,2,0], None, 150),
        # 4) FwdNorm even 14-gate with forced 5/5/4 split on {0,1,2} and prefix of ALG_EVEN_15!
        ("fwdeven14_pref7",        "fwdeven", None,  14, ALG_EVEN_15[:7],  None, None,   150),
        ("fwdeven14_pref5",        "fwdeven", None,  14, ALG_EVEN_15[:5],  None, None,   180),
        ("fwdeven14_interleave",   "fwdeven", None,  14, [], [0,1,2,0,1,2,0,1,2,0,1,2,0,1], None, 180),
        ("fwdeven14_block554",     "fwdeven", None,  14, [], [0]*5+[1]*5+[2]*4, None,    180),
        ("inv13_0x401_fixmasks",   "invnorm", 0x401, 13, [],               None, p_masks, 90),
    ]
    out_path = Path("/kaggle/working/norm13_sat_results.json")
    results = [None] * len(tasks)
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_task, t): i for i, t in enumerate(tasks)}
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()
            out_path.write_text(json.dumps([r for r in results if r], indent=2))
    log("ALL DONE! SAT count: " + str(sum(1 for r in results if r and r["status"] == "SAT")))

if __name__ == "__main__":
    main()

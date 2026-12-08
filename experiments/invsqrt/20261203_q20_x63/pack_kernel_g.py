#!/usr/bin/env python3
"""Pack Kernel G (ccjjllt/qcc-inv-q20-x63-pysat-20261203):
Extract exact 255x30 live-wire truth table at PC 9143 of invsqrt_joint_m8015625.kmx
and emit a self-contained 4-core Kaggle CPU SAT script searching for < 5.50 TE circuits
for q20 = (x <= 63) given q19 = (x <= 255).
"""
import json
from pathlib import Path
import numpy as np

KMX = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx")
KDIR = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261203_q20_x63/kaggle_q20_x63_pysat")
KDIR.mkdir(parents=True, exist_ok=True)


def extract_table():
    lines = KMX.read_text().splitlines()
    N = 255
    st = np.zeros((N, 36), dtype=np.uint8)
    for i in range(N):
        x = i + 1
        for b in range(22):
            st[i, b] = (x >> b) & 1
    for raw in lines[:9143]:
        toks = raw.strip().split()
        if not toks or "if" in toks:
            continue
        g = toks[0]
        if g == "X":
            st[:, int(toks[1][1:])] ^= 1
        elif g == "CX":
            st[:, int(toks[2][1:])] ^= st[:, int(toks[1][1:])]
        elif g == "CCX":
            st[:, int(toks[3][1:])] ^= (st[:, int(toks[1][1:])] & st[:, int(toks[2][1:])])
        elif g == "SWAP":
            a, b = int(toks[1][1:]), int(toks[2][1:])
            t = st[:, a].copy(); st[:, a] = st[:, b]; st[:, b] = t
        elif g == "CSWAP":
            a, b, c = int(toks[1][1:]), int(toks[2][1:]), int(toks[3][1:])
            d = (st[:, b] ^ st[:, c]) & st[:, a]; st[:, b] ^= d; st[:, c] ^= d
        elif g == "HMR":
            st[:, int(toks[1][1:])] = 0

    assert st[:, 19].sum() == 255
    assert st[:, 18].sum() == 0 and st[:, 20].sum() == 0
    var_cols = [q for q in range(36) if st[:, q].min() != st[:, q].max()]
    assert len(var_cols) == 30
    rows_int = []
    for i in range(N):
        m = 0
        for j, q in enumerate(var_cols):
            if st[i, q]:
                m |= (1 << j)
        rows_int.append(int(m))
    return var_cols, rows_int


KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""Kernel G: Kaggle CPU 4-core SAT synthesis for [9142..9605) q20 = (x <= 63) on 255 rows.
Current baseline cost in invsqrt_joint_m8015625.kmx: 5 CCX + 0.5 CCZ (b474) = 5.50 TE.

Workers search strictly cheaper (< 5.50 TE) exact structures on all 255 rows (x=1..255):
  W0: deg2_r2 (3.0 TE, 0 CCZ), deg2_r3 (4.0 TE, 0 CCZ), xor_lin_quad (4.0 TE, 0 CCZ)
  W1: factored_1_1 (4.5 TE, 0.5 CCZ) + factored_1_1_seed2
  W2: deg2_r4 (5.0 TE, 0 CCZ) + deg2_r4_seed2
  W3: xor_quad_linquad (5.0 TE, 0 CCZ) + xor_quad_linquad_seed2
"""
import json
import multiprocessing
import subprocess
import sys
import time
from pathlib import Path
from threading import Timer

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
VAR_COLS = __VAR_COLS__
ROWS_INT = __ROWS_INT__
N_ROWS = len(ROWS_INT)
N_VARS = len(VAR_COLS)
Y = [1 if i < 63 else 0 for i in range(N_ROWS)]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def install_solvers():
    has_cms = False
    has_pysat = False
    try:
        import pycryptosat  # noqa: F401
        has_cms = True
    except Exception:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycryptosat"],
                           capture_output=True, text=True)
        try:
            import pycryptosat  # noqa: F401
            has_cms = True
        except Exception:
            log(f"pycryptosat unavailable ({r.returncode}): {r.stderr[-200:]}")
    try:
        from pysat.solvers import Cadical153  # noqa: F401
        has_pysat = True
    except Exception:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"],
                           capture_output=True, text=True)
        try:
            from pysat.solvers import Cadical153  # noqa: F401
            has_pysat = True
        except Exception:
            log(f"python-sat unavailable ({r.returncode}): {r.stderr[-200:]}")
    log(f"Solvers ready: pycryptosat={has_cms}, pysat_cadical={has_pysat}")
    return has_cms, has_pysat


def _cms_child(clauses, xors, q):
    import pycryptosat
    s = pycryptosat.Solver(threads=1)
    for cl in clauses:
        s.add_clause(cl)
    for vs, rhs in xors:
        s.add_xor_clause(vs, rhs)
    sat, sol = s.solve()
    q.put((sat, list(sol) if sol is not None else None))


class CNFBuilder:
    """Supports both native XOR clauses (CryptoMiniSat) and Tseitin XOR chains (Cadical153)."""
    def __init__(self, use_cms=False):
        self.use_cms = use_cms
        self.nxt = 1
        self.clauses = []
        self.xors = []  # (vars_list, rhs_bool)

    def new_var(self):
        v = self.nxt
        self.nxt += 1
        return v

    def add_clause(self, cl):
        self.clauses.append(list(cl))

    def add_and2(self, out, a, b):
        self.clauses.append([-out, a])
        self.clauses.append([-out, b])
        self.clauses.append([out, -a, -b])

    def add_xor2(self, out, a, b):
        self.clauses.append([-out, a, b])
        self.clauses.append([-out, -a, -b])
        self.clauses.append([out, -a, b])
        self.clauses.append([out, a, -b])

    def add_xor_eq(self, lhs_var, terms, rhs_const=False):
        """Assert lhs_var == (XOR(terms) ^ rhs_const)."""
        if self.use_cms:
            # lhs_var ^ XOR(terms) == rhs_const
            vs = [lhs_var] + list(terms)
            self.xors.append((vs, bool(rhs_const)))
        else:
            if not terms:
                self.clauses.append([lhs_var] if rhs_const else [-lhs_var])
                return
            cur = terms[0]
            for t in terms[1:]:
                nv = self.new_var()
                self.add_xor2(nv, cur, t)
                cur = nv
            if rhs_const:
                self.clauses.append([lhs_var, cur])
                self.clauses.append([-lhs_var, -cur])
            else:
                self.clauses.append([-lhs_var, cur])
                self.clauses.append([lhs_var, -cur])

    def add_lin_form(self, row_indices=None, with_const=True):
        """Allocate weight vars w[0..N_VARS-1] (+ optional c) and return (w, c_var_or_None, row_eval_dict)."""
        w = [self.new_var() for _ in range(N_VARS)]
        c = self.new_var() if with_const else None
        if row_indices is None:
            row_indices = range(N_ROWS)
        ev = {}
        for r in row_indices:
            m = ROWS_INT[r]
            terms = [w[j] for j in range(N_VARS) if (m >> j) & 1]
            if c is not None:
                terms.append(c)
            v = self.new_var()
            self.add_xor_eq(v, terms, False)
            ev[r] = v
        return w, c, ev

    def solve(self, timeout_s=900, seed=1):
        t0 = time.time()
        if self.use_cms:
            ctx = multiprocessing.get_context("spawn")
            q = ctx.Queue()
            p = ctx.Process(target=_cms_child, args=(self.clauses, self.xors, q))
            p.start()
            p.join(timeout_s)
            dt = time.time() - t0
            if p.is_alive():
                p.terminate()
                p.join(5)
                if p.is_alive():
                    p.kill()
                    p.join(2)
                return "TIMEOUT", None, dt
            try:
                sat, sol = q.get_nowait()
            except Exception:
                return "ERROR", None, dt
            if sat is None:
                return "TIMEOUT", None, dt
            if not sat:
                return "UNSAT", None, dt
            return "SAT", sol, dt
        else:
            from pysat.solvers import Cadical153
            # If we fell back from CMS, convert any stored xors to Tseitin clauses
            if self.xors:
                for vs, rhs in self.xors:
                    cur = vs[0]
                    for t in vs[1:]:
                        nv = self.new_var()
                        self.add_xor2(nv, cur, t)
                        cur = nv
                    self.clauses.append([cur] if rhs else [-cur])
                self.xors = []
            s = Cadical153(bootstrap_with=self.clauses)
            timed_out = [False]
            def _int():
                timed_out[0] = True
                s.interrupt()
            tm = Timer(timeout_s, _int)
            tm.start()
            try:
                res = s.solve_limited(expect_interrupt=True)
            finally:
                tm.cancel()
            dt = time.time() - t0
            if res is None or timed_out[0]:
                s.delete()
                return "TIMEOUT", None, dt
            if not res:
                s.delete()
                return "UNSAT", None, dt
            model = s.get_model()
            s.delete()
            sol = [False] * self.nxt
            for lit in model:
                v = abs(lit)
                if v < self.nxt:
                    sol[v] = (lit > 0)
            return "SAT", sol, dt


def extract_form(sol, w, c):
    mask = 0
    for j, v in enumerate(w):
        if sol[v]:
            mask |= (1 << j)
    cv = 1 if (c is not None and sol[c]) else 0
    return mask, cv


def eval_form(mask, cv, row_int):
    return (bin(mask & row_int).count("1") & 1) ^ cv


def verify_solution(kind, forms):
    for r in range(N_ROWS):
        m = ROWS_INT[r]
        if kind.startswith("deg2_r"):
            val = eval_form(*forms["L0"], m)
            for a, b in forms["pairs"]:
                val ^= (eval_form(*a, m) & eval_form(*b, m))
        elif kind == "factored_1_1":
            f1 = (eval_form(*forms["A1"], m) & eval_form(*forms["B1"], m)) ^ eval_form(*forms["L1"], m)
            f2 = (eval_form(*forms["A2"], m) & eval_form(*forms["B2"], m)) ^ eval_form(*forms["L2"], m)
            val = f1 & f2
        elif kind == "xor_lin_quad":
            l1 = eval_form(*forms["L1"], m)
            l2 = eval_form(*forms["L2"], m)
            q1 = (eval_form(*forms["A1"], m) & eval_form(*forms["B1"], m)) ^ eval_form(*forms["L3"], m)
            val = l2 ^ (l1 & q1)
        elif kind == "xor_quad_linquad":
            q0 = (eval_form(*forms["A0"], m) & eval_form(*forms["B0"], m)) ^ eval_form(*forms["L2"], m)
            l1 = eval_form(*forms["L1"], m)
            q1 = (eval_form(*forms["A1"], m) & eval_form(*forms["B1"], m)) ^ eval_form(*forms["L3"], m)
            val = q0 ^ (l1 & q1)
        else:
            raise ValueError(kind)
        if val != Y[r]:
            return False, r
    return True, -1


def run_deg2(rank, use_cms, timeout_s, seed=1):
    name = f"deg2_r{rank}"
    b = CNFBuilder(use_cms=use_cms)
    pairs_vars = []
    for _ in range(rank):
        wa, ca, eva = b.add_lin_form(with_const=True)
        wb, cb, evb = b.add_lin_form(with_const=True)
        b.add_clause(wa)
        b.add_clause(wb)
        pairs_vars.append((wa, ca, eva, wb, cb, evb))
    w0, c0, ev0 = b.add_lin_form(with_const=True)
    for r in range(N_ROWS):
        pvars = []
        for wa, ca, eva, wb, cb, evb in pairs_vars:
            p = b.new_var()
            b.add_and2(p, eva[r], evb[r])
            pvars.append(p)
        # ev0[r] ^ XOR(pvars) == Y[r]
        if b.use_cms:
            b.xors.append(([ev0[r]] + pvars, bool(Y[r])))
        else:
            t = b.new_var()
            b.add_xor_eq(t, [ev0[r]] + pvars, False)
            b.add_clause([t] if Y[r] else [-t])
    log(f"[{name}] vars={b.nxt-1} clauses={len(b.clauses)} xors={len(b.xors)} cms={use_cms} timeout={timeout_s}s")
    status, sol, dt = b.solve(timeout_s=timeout_s, seed=seed)
    res = {"name": name, "te_cost": float(rank + 1), "delta_te": float(rank + 1) - 5.5,
           "status": status, "elapsed_s": round(dt, 2), "cms": use_cms}
    if status == "SAT":
        forms = {
            "L0": extract_form(sol, w0, c0),
            "pairs": [(extract_form(sol, wa, ca), extract_form(sol, wb, cb)) for wa, ca, _, wb, cb, _ in pairs_vars],
        }
        ok, bad = verify_solution(name, forms)
        res["verified_255"] = ok
        res["forms"] = forms
        log(f"[{name}] *** SAT *** verified_255={ok} in {dt:.1f}s (TE={rank+1}.0, dTE={rank+1-5.5:+.2f})!")
    else:
        log(f"[{name}] {status} in {dt:.1f}s")
    return res


def run_factored_1_1(use_cms, timeout_s, seed=1):
    name = "factored_1_1"
    b = CNFBuilder(use_cms=use_cms)
    wa1, ca1, eva1 = b.add_lin_form(with_const=True)
    wb1, cb1, evb1 = b.add_lin_form(with_const=True)
    wl1, cl1, evl1 = b.add_lin_form(with_const=True)
    wa2, ca2, eva2 = b.add_lin_form(with_const=True)
    wb2, cb2, evb2 = b.add_lin_form(with_const=True)
    wl2, cl2, evl2 = b.add_lin_form(with_const=True)
    for w in (wa1, wb1, wa2, wb2):
        b.add_clause(w)
    for r in range(N_ROWS):
        p1 = b.new_var(); b.add_and2(p1, eva1[r], evb1[r])
        p2 = b.new_var(); b.add_and2(p2, eva2[r], evb2[r])
        if Y[r] == 1:
            # f1 == 1 AND f2 == 1 -> p1 ^ evl1 == 1, p2 ^ evl2 == 1
            if b.use_cms:
                b.xors.append(([p1, evl1[r]], True))
                b.xors.append(([p2, evl2[r]], True))
            else:
                b.add_clause([p1, evl1[r]])
                b.add_clause([-p1, -evl1[r]])
                b.add_clause([p2, evl2[r]])
                b.add_clause([-p2, -evl2[r]])
        else:
            # f1 == 0 OR f2 == 0
            f1 = b.new_var(); b.add_xor2(f1, p1, evl1[r])
            f2 = b.new_var(); b.add_xor2(f2, p2, evl2[r])
            b.add_clause([-f1, -f2])
    log(f"[{name}] vars={b.nxt-1} clauses={len(b.clauses)} xors={len(b.xors)} cms={use_cms} timeout={timeout_s}s")
    status, sol, dt = b.solve(timeout_s=timeout_s, seed=seed)
    res = {"name": name, "te_cost": 4.5, "delta_te": -1.0,
           "status": status, "elapsed_s": round(dt, 2), "cms": use_cms}
    if status == "SAT":
        forms = {
            "A1": extract_form(sol, wa1, ca1), "B1": extract_form(sol, wb1, cb1), "L1": extract_form(sol, wl1, cl1),
            "A2": extract_form(sol, wa2, ca2), "B2": extract_form(sol, wb2, cb2), "L2": extract_form(sol, wl2, cl2),
        }
        ok, bad = verify_solution(name, forms)
        res["verified_255"] = ok
        res["forms"] = forms
        log(f"[{name}] *** SAT *** verified_255={ok} in {dt:.1f}s (TE=4.5, dTE=-1.00)!")
    else:
        log(f"[{name}] {status} in {dt:.1f}s")
    return res


def run_xor_lin_quad(use_cms, timeout_s, seed=1):
    name = "xor_lin_quad"
    b = CNFBuilder(use_cms=use_cms)
    wl1, cl1, evl1 = b.add_lin_form(with_const=True)
    wl2, cl2, evl2 = b.add_lin_form(with_const=True)
    wa1, ca1, eva1 = b.add_lin_form(with_const=True)
    wb1, cb1, evb1 = b.add_lin_form(with_const=True)
    wl3, cl3, evl3 = b.add_lin_form(with_const=True)
    for w in (wl1, wa1, wb1):
        b.add_clause(w)
    for r in range(N_ROWS):
        p1 = b.new_var(); b.add_and2(p1, eva1[r], evb1[r])
        q1 = b.new_var(); b.add_xor2(q1, p1, evl3[r])
        t = b.new_var(); b.add_and2(t, evl1[r], q1)
        # evl2[r] ^ t == Y[r]
        if Y[r]:
            b.add_clause([evl2[r], t]); b.add_clause([-evl2[r], -t])
        else:
            b.add_clause([-evl2[r], t]); b.add_clause([evl2[r], -t])
    log(f"[{name}] vars={b.nxt-1} clauses={len(b.clauses)} xors={len(b.xors)} cms={use_cms} timeout={timeout_s}s")
    status, sol, dt = b.solve(timeout_s=timeout_s, seed=seed)
    res = {"name": name, "te_cost": 4.0, "delta_te": -1.5,
           "status": status, "elapsed_s": round(dt, 2), "cms": use_cms}
    if status == "SAT":
        forms = {
            "L1": extract_form(sol, wl1, cl1), "L2": extract_form(sol, wl2, cl2),
            "A1": extract_form(sol, wa1, ca1), "B1": extract_form(sol, wb1, cb1), "L3": extract_form(sol, wl3, cl3),
        }
        ok, bad = verify_solution(name, forms)
        res["verified_255"] = ok
        res["forms"] = forms
        log(f"[{name}] *** SAT *** verified_255={ok} in {dt:.1f}s (TE=4.0, dTE=-1.50)!")
    else:
        log(f"[{name}] {status} in {dt:.1f}s")
    return res


def run_xor_quad_linquad(use_cms, timeout_s, seed=1):
    name = "xor_quad_linquad"
    b = CNFBuilder(use_cms=use_cms)
    wa0, ca0, eva0 = b.add_lin_form(with_const=True)
    wb0, cb0, evb0 = b.add_lin_form(with_const=True)
    wl2, cl2, evl2 = b.add_lin_form(with_const=True)
    wl1, cl1, evl1 = b.add_lin_form(with_const=True)
    wa1, ca1, eva1 = b.add_lin_form(with_const=True)
    wb1, cb1, evb1 = b.add_lin_form(with_const=True)
    wl3, cl3, evl3 = b.add_lin_form(with_const=True)
    for w in (wa0, wb0, wl1, wa1, wb1):
        b.add_clause(w)
    for r in range(N_ROWS):
        p0 = b.new_var(); b.add_and2(p0, eva0[r], evb0[r])
        p1 = b.new_var(); b.add_and2(p1, eva1[r], evb1[r])
        q1 = b.new_var(); b.add_xor2(q1, p1, evl3[r])
        t = b.new_var(); b.add_and2(t, evl1[r], q1)
        # p0 ^ evl2[r] ^ t == Y[r]
        if b.use_cms:
            b.xors.append(([p0, evl2[r], t], bool(Y[r])))
        else:
            q0 = b.new_var(); b.add_xor2(q0, p0, evl2[r])
            if Y[r]:
                b.add_clause([q0, t]); b.add_clause([-q0, -t])
            else:
                b.add_clause([-q0, t]); b.add_clause([q0, -t])
    log(f"[{name}] vars={b.nxt-1} clauses={len(b.clauses)} xors={len(b.xors)} cms={use_cms} timeout={timeout_s}s")
    status, sol, dt = b.solve(timeout_s=timeout_s, seed=seed)
    res = {"name": name, "te_cost": 5.0, "delta_te": -0.5,
           "status": status, "elapsed_s": round(dt, 2), "cms": use_cms}
    if status == "SAT":
        forms = {
            "A0": extract_form(sol, wa0, ca0), "B0": extract_form(sol, wb0, cb0), "L2": extract_form(sol, wl2, cl2),
            "L1": extract_form(sol, wl1, cl1),
            "A1": extract_form(sol, wa1, ca1), "B1": extract_form(sol, wb1, cb1), "L3": extract_form(sol, wl3, cl3),
        }
        ok, bad = verify_solution(name, forms)
        res["verified_255"] = ok
        res["forms"] = forms
        log(f"[{name}] *** SAT *** verified_255={ok} in {dt:.1f}s (TE=5.0, dTE=-0.50)!")
    else:
        log(f"[{name}] {status} in {dt:.1f}s")
    return res


def worker_fn(args):
    wid, use_cms, has_pysat = args
    results = []
    if wid == 0:
        results.append(run_deg2(2, use_cms, 180, seed=1))
        results.append(run_deg2(3, use_cms, 600, seed=2))
        results.append(run_xor_lin_quad(use_cms, 600, seed=3))
        if has_pysat and use_cms:
            # Also try Cadical on deg2_r3 if CMS timed out
            if results[1]["status"] == "TIMEOUT":
                results.append(run_deg2(3, False, 600, seed=4))
    elif wid == 1:
        results.append(run_factored_1_1(use_cms, 1200, seed=11))
        if results[-1]["status"] != "SAT" and has_pysat and use_cms:
            results.append(run_factored_1_1(False, 1200, seed=12))
    elif wid == 2:
        results.append(run_deg2(4, use_cms, 1200, seed=21))
        if results[-1]["status"] != "SAT" and has_pysat and use_cms:
            results.append(run_deg2(4, False, 1200, seed=22))
    elif wid == 3:
        results.append(run_xor_quad_linquad(use_cms, 1200, seed=31))
        if results[-1]["status"] != "SAT" and has_pysat and use_cms:
            results.append(run_xor_quad_linquad(False, 1200, seed=32))
    out_p = OUT / f"q20_x63_w{wid}.json"
    out_p.write_text(json.dumps(results, indent=2))
    return results


def _worker_proc(wid, use_cms, has_pysat, out_q):
    res = worker_fn((wid, use_cms, has_pysat))
    out_q.put((wid, res))


def main():
    t0 = time.time()
    has_cms, has_pysat = install_solvers()
    assert has_cms or has_pysat, "Neither pycryptosat nor python-sat available!"
    use_cms = has_cms
    ctx = multiprocessing.get_context("spawn")
    out_q = ctx.Queue()
    procs = [ctx.Process(target=_worker_proc, args=(w, use_cms, has_pysat, out_q)) for w in range(4)]
    for p in procs:
        p.start()
    all_res_map = {}
    for _ in range(4):
        wid, res = out_q.get()
        all_res_map[wid] = res
    for p in procs:
        p.join()
    all_res = [all_res_map[w] for w in range(4)]
    flat = [r for sub in all_res for r in sub]
    summary = {
        "var_cols": VAR_COLS,
        "n_rows": N_ROWS,
        "elapsed_s": round(time.time() - t0, 2),
        "has_cms": has_cms,
        "has_pysat": has_pysat,
        "hits": [r for r in flat if r["status"] == "SAT" and r.get("verified_255")],
        "results": flat,
    }
    (OUT / "q20_x63_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"ALL DONE in {summary['elapsed_s']}s | hits={len(summary['hits'])}")
    for r in flat:
        log(f"  {r['name']:18s} cms={str(r['cms']):5s} TE={r['te_cost']:.1f} dTE={r['delta_te']:+.2f} -> {r['status']} ({r['elapsed_s']}s)")


if __name__ == "__main__":
    main()
'''


def main():
    var_cols, rows_int = extract_table()
    src = KERNEL_TEMPLATE.replace("__VAR_COLS__", repr(var_cols)).replace("__ROWS_INT__", repr(rows_int))
    kscript = KDIR / "run_q20_x63_pysat.py"
    kscript.write_text(src)
    meta = {
        "id": "ccjjllt/qcc-inv-q20-x63-pysat-20261203",
        "title": "qcc-inv-q20-x63-pysat-20261203",
        "code_file": "run_q20_x63_pysat.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Packed {kscript} ({len(src)} bytes), var_cols={len(var_cols)}, rows={len(rows_int)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pack Kernel H (ccjjllt/qcc-inv-q35-cms-cones-20261203):
4-core CryptoMiniSat (pycryptosat native XOR clauses) + Cadical153 fallback synthesis
of <= 11.0 TE zero-undo circuits for q35 at PC 20515 (191 care keys on 8 wires [15..21,30])
using 3 clean ancillas (q22, q27, q34) + dst=q35 (break-even < 11.75 TE -> -27..-171 cost!).
"""
import json
from pathlib import Path

BASE_JSON = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261202_joint_row_audit/kaggle_ho_q35_synth_out/q35_care_base.json")
V2_JSON = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261201_breakthrough/q35_sat_v2/q35_sat_v2_results.json")
KDIR = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261203_q35_cms/kaggle_q35_cms_cones")
KDIR.mkdir(parents=True, exist_ok=True)


def extract_data():
    base = json.loads(BASE_JSON.read_text())
    v2 = json.loads(V2_JSON.read_text())
    h1_sol = None
    for batch in v2.values():
        if isinstance(batch, list):
            for rec in batch:
                if isinstance(rec, dict) and rec.get("tag") == "H1_k4":
                    h1_sol = rec.get("sol", rec)
    assert h1_sol is not None

    def eval_sol(sol, inp_bits):
        vals = list(inp_bits)
        for g in sol["gates"]:
            lv = 0
            for idx in g["left"]:
                lv ^= 1 if idx == -1 else vals[idx]
            rv = 0
            for idx in g["right"]:
                rv ^= 1 if idx == -1 else vals[idx]
            vals.append(lv & rv)
        ov = 0
        for idx in sol["out"]:
            ov ^= 1 if idx == -1 else vals[idx]
        return ov

    rows_191 = base["rows"]
    rh1_rows = []
    for k, y in rows_191:
        bits = [(k >> j) & 1 for j in range(8)]
        h_in = [bits[0], bits[1], bits[2], bits[3], bits[4], bits[5], bits[7]]
        h_out = eval_sol(h1_sol, h_in)
        if bits[6] == 1:
            assert h_out == y
        else:
            km = sum(b << j for j, b in enumerate(h_in))
            rh1_rows.append([km, y ^ h_out])
    assert len(rows_191) == 191 and len(rh1_rows) == 106
    return base["wires"], rows_191, rh1_rows


KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""Kernel H: 4-core CryptoMiniSat (native XOR) + Cadical153 synthesis for q35 at PC 20515.
Break-even for 36Q q35 parking (17 S4 adders in 05_InvDiv2): < 11.75 TE (-423.0 cost ceiling).
Any K <= 11.0 TE zero-undo solution on (q22, q27, q34 -> q35) immediately saves (11.75 - K) * 36 cost!

Workers:
  W0: cones_[4,4] (8.0 TE -> -135 cost), cones_[3,3,3] (9.0 TE -> -99 cost)
  W1: cones_[4,3,3] (10.0 TE -> -63 cost) [CMS then Cadical]
  W2: trunk1_[3,3] (7.0 TE -> -171 cost), trunk1_[3,3,3] (10.0 TE -> -63 cost) [CMS then Cadical]
  W3: rh1_trunk1_[3,2] (10.0 TE -> -63 cost), rh1_cones_[3,2] (11.0 TE -> -27 cost), cones_[4,4,3] (11.0 TE -> -27 cost)
"""
import json
import multiprocessing
import subprocess
import sys
import time
from pathlib import Path
from threading import Timer

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
WIRES_8 = __WIRES_8__
ROWS_191 = __ROWS_191__
RH1_106 = __RH1_106__


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def install_solvers():
    has_cms, has_pysat = False, False
    try:
        import pycryptosat  # noqa: F401
        has_cms = True
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycryptosat"],
                       capture_output=True, text=True)
        try:
            import pycryptosat  # noqa: F401
            has_cms = True
        except Exception:
            pass
    try:
        from pysat.solvers import Cadical153  # noqa: F401
        has_pysat = True
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"],
                       capture_output=True, text=True)
        try:
            from pysat.solvers import Cadical153  # noqa: F401
            has_pysat = True
        except Exception:
            pass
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
    def __init__(self, use_cms=True):
        self.use_cms = use_cms
        self.nxt = 1
        self.clauses = []
        self.xors = []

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
        if self.use_cms:
            self.xors.append(([lhs_var] + list(terms), bool(rhs_const)))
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

    def add_xor_const(self, terms, rhs_const):
        if self.use_cms:
            self.xors.append((list(terms), bool(rhs_const)))
        else:
            if not terms:
                if rhs_const:
                    self.clauses.append([])
                return
            cur = terms[0]
            for t in terms[1:]:
                nv = self.new_var()
                self.add_xor2(nv, cur, t)
                cur = nv
            self.clauses.append([cur] if rhs_const else [-cur])

    def solve(self, timeout_s=900):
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


def add_gated_lin(b, sel_vars, row_mask, dyn_vars, n_in):
    """Build linear form: sel[0] ^ XOR_{j<n_in: bit j} sel[1+j] ^ XOR_{u} (sel[1+n_in+u] & dyn_vars[u])."""
    terms = [sel_vars[0]]
    for j in range(n_in):
        if (row_mask >> j) & 1:
            terms.append(sel_vars[1 + j])
    for u, dv in enumerate(dyn_vars):
        p = b.new_var()
        b.add_and2(p, sel_vars[1 + n_in + u], dv)
        terms.append(p)
    out = b.new_var()
    b.add_xor_eq(out, terms, False)
    return out


def solve_multi_cone(name, rows, n_in, cone_sizes, n_trunk=0, final_linear_only=False, te_cost=0.0, use_cms=True, timeout_s=900):
    """Synthesize:
      - n_trunk shared gates t_0..t_{n_trunk-1} (each L & R over X and previous trunk gates)
      - len(cone_sizes) sequential zero-undo cones; cone m has s_m gates:
          If final_linear_only=False (normal cone targeting q35 directly):
            gates 0..s_m-2 are temps u_0..u_{s_m-2}; gate s_m-1 is g_last = L & R added to q35!
            Also cone contributes linear combo of its temps (and trunk/X for cone 0).
          If final_linear_only=True (for RH1 where final CCX is (~q21) & L_out):
            cone has s_m temp gates u_0..u_{s_m-1} (so s_m + 1 CCX total including (~q21)&L_out!),
            and cone contributes L_out(X, trunk, u_0..u_{s_m-1}) to the XOR sum matching RH1!
    """
    b = CNFBuilder(use_cms=use_cms)
    n_rows = len(rows)

    # Trunk selectors
    tr_a = [[b.new_var() for _ in range(1 + n_in + i)] for i in range(n_trunk)]
    tr_b = [[b.new_var() for _ in range(1 + n_in + i)] for i in range(n_trunk)]
    for i in range(n_trunk):
        b.add_clause(tr_a[i][1:])
        b.add_clause(tr_b[i][1:])

    # Global affine output over (const, X, trunk)
    glob_c = [b.new_var() for _ in range(1 + n_in + n_trunk)]

    # Per-cone selectors
    cones_sel = []
    for m, sz in enumerate(cone_sizes):
        ca = [[b.new_var() for _ in range(1 + n_in + n_trunk + i)] for i in range(sz)]
        cb = [[b.new_var() for _ in range(1 + n_in + n_trunk + i)] for i in range(sz)]
        for i in range(sz):
            b.add_clause(ca[i][1:])
            b.add_clause(cb[i][1:])
        # Output weights on this cone's gates:
        # If not final_linear_only: last gate g_{sz-1} is ALWAYS included (weight 1) in q35;
        # earlier temp gates 0..sz-2 can have optional linear weights co[0..sz-2].
        # If final_linear_only: all sz temp gates have optional linear weights co[0..sz-1] (last gate forced 1 wlog).
        if not final_linear_only:
            co = [b.new_var() for _ in range(sz - 1)]
        else:
            co = [b.new_var() for _ in range(sz - 1)]
        cones_sel.append((ca, cb, co))

    # Row constraints
    for r_idx, (rmask, y) in enumerate(rows):
        tr_vals = []
        for i in range(n_trunk):
            lv = add_gated_lin(b, tr_a[i], rmask, tr_vals, n_in)
            rv = add_gated_lin(b, tr_b[i], rmask, tr_vals, n_in)
            gv = b.new_var()
            b.add_and2(gv, lv, rv)
            tr_vals.append(gv)

        out_terms = [glob_c[0]]
        for j in range(n_in):
            if (rmask >> j) & 1:
                out_terms.append(glob_c[1 + j])
        for u, tv in enumerate(tr_vals):
            p = b.new_var()
            b.add_and2(p, glob_c[1 + n_in + u], tv)
            out_terms.append(p)

        for m, sz in enumerate(cone_sizes):
            ca, cb, co = cones_sel[m]
            cvals = []
            for i in range(sz):
                dyn = tr_vals + cvals
                lv = add_gated_lin(b, ca[i], rmask, dyn, n_in)
                rv = add_gated_lin(b, cb[i], rmask, dyn, n_in)
                gv = b.new_var()
                b.add_and2(gv, lv, rv)
                cvals.append(gv)
            # Always include last gate cvals[sz-1], plus optional co[i] & cvals[i] for i < sz-1
            out_terms.append(cvals[sz - 1])
            for i in range(sz - 1):
                p = b.new_var()
                b.add_and2(p, co[i], cvals[i])
                out_terms.append(p)

        b.add_xor_const(out_terms, bool(y))

    log(f"[{name}] TE={te_cost:.1f} dTE={te_cost-11.75:+.2f} vars={b.nxt-1} clauses={len(b.clauses)} xors={len(b.xors)} cms={use_cms} timeout={timeout_s}s")
    status, sol, dt = b.solve(timeout_s=timeout_s)
    res = {
        "name": name,
        "te_cost": te_cost,
        "delta_te": round(te_cost - 11.75, 4),
        "delta_cost": round((te_cost - 11.75) * 36.0, 2),
        "cone_sizes": cone_sizes,
        "n_trunk": n_trunk,
        "final_linear_only": final_linear_only,
        "status": status,
        "elapsed_s": round(dt, 2),
        "cms": use_cms,
    }
    if status == "SAT":
        def ext_list(vs):
            return [i for i, v in enumerate(vs) if sol[v]]
        extracted = {
            "trunk": [{"left": ext_list(tr_a[i]), "right": ext_list(tr_b[i])} for i in range(n_trunk)],
            "glob_out": ext_list(glob_c),
            "cones": [],
        }
        for m, sz in enumerate(cone_sizes):
            ca, cb, co = cones_sel[m]
            extracted["cones"].append({
                "gates": [{"left": ext_list(ca[i]), "right": ext_list(cb[i])} for i in range(sz)],
                "temp_out": ext_list(co),
            })
        # Independent exact replay on ALL rows!
        ok = True
        for rmask, y in rows:
            in_bits = [1] + [(rmask >> j) & 1 for j in range(n_in)]
            tr_v = []
            for g in extracted["trunk"]:
                vec = in_bits + tr_v
                lv = 0
                for idx in g["left"]: lv ^= vec[idx]
                rv = 0
                for idx in g["right"]: rv ^= vec[idx]
                tr_v.append(lv & rv)
            vec_g = in_bits + tr_v
            ov = 0
            for idx in extracted["glob_out"]: ov ^= vec_g[idx]
            for cobj in extracted["cones"]:
                cv = []
                for g in cobj["gates"]:
                    vec = in_bits + tr_v + cv
                    lv = 0
                    for idx in g["left"]: lv ^= vec[idx]
                    rv = 0
                    for idx in g["right"]: rv ^= vec[idx]
                    cv.append(lv & rv)
                ov ^= cv[-1]
                for idx in cobj["temp_out"]:
                    ov ^= cv[idx]
            if ov != y:
                ok = False
                break
        res["verified"] = ok
        res["solution"] = extracted
        log(f"[{name}] *** SAT *** verified={ok} in {dt:.1f}s -> TE={te_cost:.1f} (SAVES {11.75-te_cost:+.2f} TE = {(11.75-te_cost)*36:+.1f} cost!!)")
    else:
        log(f"[{name}] {status} in {dt:.1f}s")
    return res


def worker_fn(wid, use_cms, has_pysat, out_q):
    results = []
    if wid == 0:
        results.append(solve_multi_cone("cones_4_4", ROWS_191, 8, [4, 4], 0, False, 8.0, use_cms, 900))
        results.append(solve_multi_cone("cones_3_3_3", ROWS_191, 8, [3, 3, 3], 0, False, 9.0, use_cms, 1200))
    elif wid == 1:
        r = solve_multi_cone("cones_4_3_3", ROWS_191, 8, [4, 3, 3], 0, False, 10.0, use_cms, 1500)
        results.append(r)
        if r["status"] != "SAT" and has_pysat and use_cms:
            results.append(solve_multi_cone("cones_4_3_3_cad", ROWS_191, 8, [4, 3, 3], 0, False, 10.0, False, 1200))
    elif wid == 2:
        results.append(solve_multi_cone("trunk1_3_3", ROWS_191, 8, [3, 3], 1, False, 7.0, use_cms, 300))
        r = solve_multi_cone("trunk1_3_3_3", ROWS_191, 8, [3, 3, 3], 1, False, 10.0, use_cms, 1500)
        results.append(r)
        if r["status"] != "SAT" and has_pysat and use_cms:
            results.append(solve_multi_cone("trunk1_3_3_3_cad", ROWS_191, 8, [3, 3, 3], 1, False, 10.0, False, 1200))
    elif wid == 3:
        # RH1 (106 rows, 7 inputs!) with H1_k4 fixed (4 CCX):
        # Note: final_linear_only=True means each cone has s_m temps + 1 CCX for (~q21)&L_out -> s_m+1 CCX per cone!
        # Wait: rh1_trunk1_[2,1] = 4 (H1_k4) + 1 (trunk) + (2+1) + (1+1) = 10.0 TE!
        # rh1_cones_[3,2] = 4 (H1_k4) + (3+1) + (2+1) = 11.0 TE!
        # rh1_trunk1_[2,2] = 4 (H1_k4) + 1 (trunk) + (2+1) + (2+1) = 11.0 TE!
        results.append(solve_multi_cone("rh1_trunk1_2_1", RH1_106, 7, [2, 1], 1, True, 10.0, use_cms, 450))
        results.append(solve_multi_cone("rh1_trunk1_2_2", RH1_106, 7, [2, 2], 1, True, 11.0, use_cms, 600))
        results.append(solve_multi_cone("rh1_cones_3_2", RH1_106, 7, [3, 2], 0, True, 11.0, use_cms, 600))
        results.append(solve_multi_cone("cones_4_4_3", ROWS_191, 8, [4, 4, 3], 0, False, 11.0, use_cms, 1200))
    (OUT / f"q35_cms_w{wid}.json").write_text(json.dumps(results, indent=2))
    out_q.put((wid, results))


def main():
    t0 = time.time()
    has_cms, has_pysat = install_solvers()
    assert has_cms or has_pysat
    use_cms = has_cms
    ctx = multiprocessing.get_context("spawn")
    out_q = ctx.Queue()
    procs = [ctx.Process(target=worker_fn, args=(w, use_cms, has_pysat, out_q)) for w in range(4)]
    for p in procs:
        p.start()
    res_map = {}
    for _ in range(4):
        wid, res = out_q.get()
        res_map[wid] = res
    for p in procs:
        p.join()
    flat = [r for w in range(4) for r in res_map[w]]
    summary = {
        "wires_8": WIRES_8,
        "elapsed_s": round(time.time() - t0, 2),
        "hits": [r for r in flat if r["status"] == "SAT" and r.get("verified")],
        "results": flat,
    }
    (OUT / "q35_cms_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"ALL DONE in {summary['elapsed_s']}s | hits={len(summary['hits'])}")
    for r in flat:
        log(f"  {r['name']:20s} TE={r['te_cost']:4.1f} dCost={r['delta_cost']:+6.1f} cms={str(r['cms']):5s} -> {r['status']} ({r['elapsed_s']}s)")


if __name__ == "__main__":
    main()
'''


def main():
    wires, rows_191, rh1_106 = extract_data()
    src = (
        KERNEL_TEMPLATE
        .replace("__WIRES_8__", repr(wires))
        .replace("__ROWS_191__", repr(rows_191))
        .replace("__RH1_106__", repr(rh1_106))
    )
    kscript = KDIR / "run_q35_cms_cones.py"
    kscript.write_text(src)
    meta = {
        "id": "ccjjllt/qcc-inv-q35-cms-cones-20261203",
        "title": "qcc-inv-q35-cms-cones-20261203",
        "code_file": "run_q35_cms_cones.py",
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
    print(f"Packed {kscript} ({len(src)} bytes), rows_191={len(rows_191)}, rh1_106={len(rh1_106)}")


if __name__ == "__main__":
    main()

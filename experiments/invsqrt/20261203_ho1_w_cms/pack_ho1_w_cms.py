#!/usr/bin/env python3
"""Pack and smoke-test Kaggle CPU 4-core CryptoMiniSat (pycryptosat threads=1) kernel:
   ccjjllt/qcc-inv-ho1-w-cms-20261203

Targets (ZERO overlap with q20-x63, q35-cms, cms-wave6; strict mp.Process hard timeouts):
  W0: HO_1 6-bit W = R4 + R5 - E3 (128 rows) K=8, K=7 (ho1_fixed_uv & triangular/ordered) + W-12 K=7
  W1: HO_1 6-bit W FREE (K=8, K=7) + R4+R5 = W+E3 (256 rows, K=8) + W K=6 lower bound
  W2: HO_Comp 34-S / S+29 (ho_sfull6_p29 48 rows, ho_sfull_p29 64 rows, ho_snow_p29 32 rows) K=6, K=7
  W3: 04d_PostPhaser Part 1 (exact 3-DAG 4-AND) & Part 2 (47-state K=3,4,5 -> 6.25 -> 4/5 TE)
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KDIR = ROOT / "artifacts/20261203_ho1_w_cms/kaggle_ho1_w_cms"
ODIR = ROOT / "artifacts/20261203_ho1_w_cms/kaggle_ho1_w_cms_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

KERNEL_SCRIPT = r'''#!/usr/bin/env python3
"""Kaggle CPU 4-core native-XOR CryptoMiniSat (pycryptosat threads=1) synthesis for:
  W0: HO_1 W = R4+R5-E3 (128 rows, 6 outs) K=8, K=7 (fixed u,v & triangular) + W-12 K=7
  W1: HO_1 W FREE (K=8, K=7) + W+E3 (256 rows, K=8) + W K=6
  W2: HO_Comp S+29 (ho_sfull6_p29, ho_sfull_p29, ho_snow_p29) K=6, K=7
  W3: 04d_PostPhaser Part 1 (exact 3-DAG K=4) + Part 2 (47-state K=3,4,5)

Every timeout uses multiprocessing.Process + terminate() (never Cadical Timer.interrupt).
Every SAT hit is independently verified on 100% of truth-table rows before saving.
"""
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

PP2_PAIRS = [
    [1, 15], [2, 6], [3, 5], [4, 44], [5, 36], [6, 59], [7, 51], [8, 2],
    [9, 10], [11, 1], [12, 57], [13, 56], [14, 40], [15, 40], [16, 47], [17, 62],
    [18, 45], [20, 4], [21, 19], [22, 19], [23, 26], [24, 42], [26, 33], [29, 24],
    [30, 8], [32, 7], [33, 7], [34, 13], [35, 5], [36, 44], [38, 59], [40, 2],
    [42, 9], [43, 1], [45, 56], [46, 32], [48, 38], [49, 62], [50, 37], [51, 44],
    [53, 19], [55, 26], [56, 42], [57, 33], [58, 33], [61, 16], [62, 8],
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_tables():
    tables = {}

    # 1. HO_1 W = R4 + R5 - E3 (128 rows: x,y,z,h,g,j,t -> 12..32, 6 bits), W-12 (5 bits)
    rows_w, rows_wm12 = [], []
    for idx in range(128):
        x, y, z, h, g, j, t = [(idx >> k) & 1 for k in range(7)]
        r4 = 3 + 5 * z + (1 + 2 * z) * (x + 2 * y)
        r5 = 12 + (1 - 2 * t) * h * (1 + g + g * j)
        W = r4 + r5
        inp = (x, y, z, h, g, j, t)
        rows_w.append((inp, tuple((W >> b) & 1 for b in range(6))))
        rows_wm12.append((inp, tuple(((W - 12) >> b) & 1 for b in range(5))))
    tables["ho1_W"] = (["x", "y", "z", "h", "g", "j", "t"], rows_w)
    tables["ho1_W_m12"] = (["x", "y", "z", "h", "g", "j", "t"], rows_wm12)

    # 2. HO_1 W + E3 = R4 + R5 (256 rows: x,y,z,h,g,j,t,E3 -> 12..33, 6 bits)
    rows_we3 = []
    for idx in range(256):
        x, y, z, h, g, j, t, e3 = [(idx >> k) & 1 for k in range(8)]
        r4 = e3 + 3 + 5 * z + (1 + 2 * z) * (x + 2 * y)
        r5 = 12 + (1 - 2 * t) * h * (1 + g + g * j)
        val = r4 + r5
        rows_we3.append(((x, y, z, h, g, j, t, e3), tuple((val >> b) & 1 for b in range(6))))
    tables["ho1_W_p_E3"] = (["x", "y", "z", "h", "g", "j", "t", "E3"], rows_we3)

    # 3. HO_Comp S_full6 + 29 (48 rows: h0,h1,h2,h3,q24,W with W&q24=0)
    rows_s6 = []
    for h in range(16):
        h0, h1, h2, h3 = [(h >> k) & 1 for k in range(4)]
        A = h0 + h1 + 2 * h2 + 5 * h3 + 2 * h3 * h1 + 4 * h3 * h2
        for (q24, W) in ((0, 0), (1, 0), (0, 1)):
            S = A + 4 * q24 + W + h3 * W
            rows_s6.append(((h0, h1, h2, h3, q24, W), tuple(((S + 29) >> b) & 1 for b in range(6))))
    tables["ho_sfull6_p29"] = (["h0", "h1", "h2", "h3", "q24", "W"], rows_s6)

    # 4. HO_Comp S_full + 29 (64 rows: h0,h1,h2,h3,q24,w,p)
    rows_s7 = []
    for h in range(16):
        h0, h1, h2, h3 = [(h >> k) & 1 for k in range(4)]
        A = h0 + h1 + 2 * h2 + 5 * h3 + 2 * h3 * h1 + 4 * h3 * h2
        for (q24, w, p) in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 1, 1)):
            S = A + 4 * q24 + w + p
            rows_s7.append(((h0, h1, h2, h3, q24, w, p), tuple(((S + 29) >> b) & 1 for b in range(6))))
    tables["ho_sfull_p29"] = (["h0", "h1", "h2", "h3", "q24", "w", "p"], rows_s7)

    # 5. HO_Comp S_noW + 29 (32 rows: h0,h1,h2,h3,q24)
    rows_snw = []
    for idx in range(32):
        h0, h1, h2, h3, q24 = [(idx >> k) & 1 for k in range(5)]
        S = h0 + h1 + 2 * h2 + 5 * h3 + 2 * h3 * h1 + 4 * h3 * h2 + 4 * q24
        rows_snw.append(((h0, h1, h2, h3, q24), tuple(((S + 29) >> b) & 1 for b in range(6))))
    tables["ho_snow_p29"] = (["h0", "h1", "h2", "h3", "q24"], rows_snw)

    # 6. PostPhaser Part 1 (64 rows: u,a,b,c,d,e -> 1 out)
    rows_pp1 = []
    for m in range(64):
        u, a, b, c, d, e = [(m >> k) & 1 for k in range(6)]
        G1 = (a ^ d ^ 1) & b
        G2 = a & (b ^ c)
        G3 = (G2 ^ u ^ c) & (G1 ^ d ^ c)
        G4 = e & (G2 ^ G3 ^ a ^ b)
        G5 = c & (G1 ^ G2 ^ u)
        y = G1 ^ G3 ^ G4 ^ G5 ^ b ^ e
        rows_pp1.append(((u, a, b, c, d, e), (y,)))
    tables["pp1"] = (["u", "a", "b", "c", "d", "e"], rows_pp1)

    # 7. PostPhaser Part 2 (47 rows: 6 in -> subsets of 6 outs [Y19,Y20,Y21,M534,M535,M536])
    for tag, outs in (("pp2_Y3", [0, 1, 2]), ("pp2_full5", [0, 1, 2, 3, 4]), ("pp2_full6", [0, 1, 2, 3, 4, 5])):
        rs = []
        for x_m, y_m in PP2_PAIRS:
            inp = tuple((x_m >> b) & 1 for b in range(6))
            out = tuple((y_m >> b) & 1 for b in outs)
            rs.append((inp, out))
        tables[tag] = (["x0", "x1", "x2", "x3", "x4", "x5"], rs)

    return tables


def verify_circuit(rows, gates, outs):
    K = len(gates)
    n_out = len(outs)
    for inp, exp in rows:
        s = list(inp)
        for i in range(K):
            a_bits = gates[i]["a"]
            b_bits = gates[i]["b"]
            la = a_bits[0]
            rb = b_bits[0]
            for j, sv in enumerate(s):
                la ^= a_bits[1 + j] & sv
                rb ^= b_bits[1 + j] & sv
            s.append(la & rb)
        for m in range(n_out):
            ov = outs[m][0]
            for j, sv in enumerate(s):
                ov ^= outs[m][1 + j] & sv
            if ov != exp[m]:
                return False
    return True


def _cms_solve_xor_and(var_names, rows, K, fixed_gates=None, out_max_gate=None, pp1_dag=None):
    import pycryptosat

    t0 = time.time()
    n_in = len(var_names)
    n_out = len(rows[0][1])
    n_rows = len(rows)

    nv = [0]
    def new_var():
        nv[0] += 1
        return nv[0]

    S = pycryptosat.Solver(threads=1)
    def add_and(out, u, v):
        S.add_clause([-out, u])
        S.add_clause([-out, v])
        S.add_clause([out, -u, -v])

    def fix(var, val):
        S.add_clause([var] if val else [-var])

    a_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    b_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    c_sel = [[new_var() for _ in range(1 + n_in + K)] for _ in range(n_out)]

    for i in range(K):
        S.add_clause(a_sel[i][1:])
        S.add_clause(b_sel[i][1:])

    if fixed_gates:
        for i, (am, bm) in enumerate(fixed_gates):
            for idx, v in enumerate(a_sel[i]):
                fix(v, (am >> idx) & 1)
            for idx, v in enumerate(b_sel[i]):
                fix(v, (bm >> idx) & 1)

    if out_max_gate:
        # out_max_gate[m] = max gate index allowed in output m (inclusive, -1 for none)
        for m, gmax in enumerate(out_max_gate):
            for g in range(gmax + 1, K):
                fix(c_sel[m][1 + n_in + g], 0)

    if pp1_dag:
        assert K == 4 and n_in == 6 and n_out == 1
        fix(c_sel[0][1 + 6 + 3], 1)
        if pp1_dag == "DAG1_tree":
            fix(a_sel[1][1 + 6 + 0], 0); fix(b_sel[1][1 + 6 + 0], 0)
            fix(a_sel[2][1 + 6 + 0], 1); fix(a_sel[2][1 + 6 + 1], 0)
            fix(b_sel[2][1 + 6 + 0], 0); fix(b_sel[2][1 + 6 + 1], 1)
            fix(a_sel[3][1 + 6 + 2], 1)
            fix(b_sel[3][1 + 6 + 0], 0); fix(b_sel[3][1 + 6 + 1], 0); fix(b_sel[3][1 + 6 + 2], 0)
        elif pp1_dag == "DAG2_chain":
            fix(a_sel[1][1 + 6 + 0], 1); fix(b_sel[1][1 + 6 + 0], 0)
            fix(a_sel[2][1 + 6 + 1], 1); fix(b_sel[2][1 + 6 + 0], 0); fix(b_sel[2][1 + 6 + 1], 0)
            fix(a_sel[3][1 + 6 + 2], 1); fix(b_sel[3][1 + 6 + 0], 0); fix(b_sel[3][1 + 6 + 1], 0); fix(b_sel[3][1 + 6 + 2], 0)
        elif pp1_dag == "DAG3_split":
            fix(a_sel[1][1 + 6 + 0], 1); fix(b_sel[1][1 + 6 + 0], 0)
            fix(a_sel[2][1 + 6 + 0], 0); fix(a_sel[2][1 + 6 + 1], 0)
            fix(b_sel[2][1 + 6 + 0], 0); fix(b_sel[2][1 + 6 + 1], 0)
            fix(a_sel[3][1 + 6 + 1], 1); fix(a_sel[3][1 + 6 + 2], 0)
            fix(b_sel[3][1 + 6 + 1], 0); fix(b_sel[3][1 + 6 + 2], 1)
        else:
            raise ValueError(pp1_dag)

    for inp, out_bits in rows:
        g_vars = [new_var() for _ in range(K)]
        for i in range(K):
            lv = new_var()
            rv = new_var()
            lu = [lv, a_sel[i][0]]
            lr = [rv, b_sel[i][0]]
            for j in range(n_in):
                if inp[j]:
                    lu.append(a_sel[i][1 + j])
                    lr.append(b_sel[i][1 + j])
            for u in range(i):
                pl = new_var(); add_and(pl, a_sel[i][1 + n_in + u], g_vars[u]); lu.append(pl)
                pr = new_var(); add_and(pr, b_sel[i][1 + n_in + u], g_vars[u]); lr.append(pr)
            S.add_xor_clause(lu, False)
            S.add_xor_clause(lr, False)
            add_and(g_vars[i], lv, rv)

        for m in range(n_out):
            lo = [c_sel[m][0]]
            for j in range(n_in):
                if inp[j]:
                    lo.append(c_sel[m][1 + j])
            for u in range(K):
                po = new_var(); add_and(po, c_sel[m][1 + n_in + u], g_vars[u]); lo.append(po)
            S.add_xor_clause(lo, bool(out_bits[m]))

    sat, sol = S.solve()
    dt = round(time.time() - t0, 2)
    if not sat:
        return {"status": "UNSAT", "K": K, "seconds": dt, "n_vars": nv[0]}

    gates = []
    for i in range(K):
        gates.append({
            "a": [1 if sol[v] else 0 for v in a_sel[i]],
            "b": [1 if sol[v] else 0 for v in b_sel[i]],
        })
    outs = [[1 if sol[v] else 0 for v in c_sel[m]] for m in range(n_out)]
    assert verify_circuit(rows, gates, outs), "VERIFY FAIL!"
    return {
        "status": "SAT",
        "K": K,
        "seconds": dt,
        "n_vars": nv[0],
        "var_names": list(var_names),
        "gates": gates,
        "outs": outs,
    }


def run_job_with_timeout(args, timeout_s):
    q = mp.Queue()
    def _wrap():
        try:
            q.put(("OK", _cms_solve_xor_and(*args)))
        except Exception as exc:
            q.put(("ERR", repr(exc)))
    p = mp.Process(target=_wrap)
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(5)
        if p.is_alive():
            p.kill()
            p.join()
        return {"status": "TIMEOUT", "K": args[2], "seconds": float(timeout_s)}
    if not q.empty():
        tag, payload = q.get()
        if tag == "OK":
            return payload
        return {"status": "ERR", "K": args[2], "error": payload}
    return {"status": "ERR", "K": args[2], "error": "empty_queue"}


def worker_main(wid, job_list, tables):
    results = {}
    for job in job_list:
        key, tname, K, timeout_s, fixed, out_max, pp1_dag = job
        vnames, rows = tables[tname]
        log(f"[W{wid}] START {key} (table={tname}, rows={len(rows)}, in={len(vnames)}, out={len(rows[0][1])}, K={K}, to={timeout_s}s)")
        res = run_job_with_timeout((vnames, rows, K, fixed, out_max, pp1_dag), timeout_s)
        results[key] = res
        (OUT / f"worker_{wid}_results.json").write_text(json.dumps(results, indent=2))
        if res["status"] == "SAT":
            (OUT / f"HIT_{key}.json").write_text(json.dumps(res, indent=2))
            log(f"[W{wid}] *** SAT VERIFIED {key} K={K} in {res['seconds']}s! SAVED HIT_{key}.json ***")
        else:
            log(f"[W{wid}] {res['status']} {key} K={K} in {res.get('seconds')}s")
    return wid, results


def main():
    tables = build_tables()
    if "--self-check" in sys.argv:
        for k, (vn, rs) in tables.items():
            print(f"{k:16s}: {len(rs):3d} rows, {len(vn)} in {vn}, {len(rs[0][1])} out")
        # Quick verify on ho1_W range
        ws = [sum(b << i for i, b in enumerate(o)) for _, o in tables["ho1_W"][1]]
        print(f"ho1_W range: [{min(ws)}..{max(ws)}], count(W==32)={ws.count(32)}")
        s6s = [sum(b << i for i, b in enumerate(o)) for _, o in tables["ho_sfull6_p29"][1]]
        print(f"ho_sfull6_p29 range: [{min(s6s)}..{max(s6s)}]")
        return

    log("Installing pycryptosat...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycryptosat"], check=True)
    import pycryptosat
    log(f"pycryptosat imported OK: {pycryptosat.__file__}")

    # Fixed u = h & g (idx 3 & 4 -> 1+3=4, 1+4=5), v = u & j (idx 7 & 5 -> 1+7=8, 1+5=6) for 7-in ho1_W
    ho1_fixed_7 = [(1 << 4, 1 << 5), (1 << 8, 1 << 6)]
    # Same for 8-in ho1_W_p_E3: u = h & g (1+3=4, 1+4=5), v = u & j (1+8=9, 1+5=6)
    ho1_fixed_8 = [(1 << 4, 1 << 5), (1 << 9, 1 << 6)]

    plan = {
        0: [
            ("ho1_W_K8_fixed",     "ho1_W",     8, 1800, ho1_fixed_7, None, None),
            ("ho1_W_K7_fixed",     "ho1_W",     7, 3600, ho1_fixed_7, None, None),
            ("ho1_W_K8_tri_fixed", "ho1_W",     8, 3600, ho1_fixed_7, [1, 3, 4, 5, 6, 7], None),
            ("ho1_W_K7_tri_fixed", "ho1_W",     7, 3600, ho1_fixed_7, [1, 3, 4, 5, 6, 6], None),
            ("ho1_W_m12_K7_fixed", "ho1_W_m12", 7, 2400, ho1_fixed_7, None, None),
        ],
        1: [
            ("ho1_W_K8_free",      "ho1_W",      8, 3600, None, None, None),
            ("ho1_W_K7_free",      "ho1_W",      7, 5400, None, None, None),
            ("ho1_W_p_E3_K8_fix",  "ho1_W_p_E3", 8, 3600, ho1_fixed_8, None, None),
            ("ho1_W_K6_fixed",     "ho1_W",      6, 1800, ho1_fixed_7, None, None),
        ],
        2: [
            ("ho_sfull6_p29_K6",     "ho_sfull6_p29", 6, 3600, None, None, None),
            ("ho_sfull6_p29_K6_tri", "ho_sfull6_p29", 6, 2400, None, [1, 2, 3, 4, 5, 5], None),
            ("ho_sfull_p29_K6",      "ho_sfull_p29",  6, 3600, None, None, None),
            ("ho_sfull6_p29_K7_tri", "ho_sfull6_p29", 7, 1800, None, [1, 2, 3, 4, 5, 6], None),
            ("ho_snow_p29_K6",       "ho_snow_p29",   6, 1800, None, None, None),
        ],
        3: [
            ("pp1_DAG1_tree",  "pp1",       4,  600, None, None, "DAG1_tree"),
            ("pp1_DAG2_chain", "pp1",       4,  600, None, None, "DAG2_chain"),
            ("pp1_DAG3_split", "pp1",       4,  600, None, None, "DAG3_split"),
            ("pp2_Y3_K3",      "pp2_Y3",    3,  600, None, None, None),
            ("pp2_Y3_K4",      "pp2_Y3",    4, 1200, None, None, None),
            ("pp2_full5_K4",   "pp2_full5", 4, 1800, None, None, None),
            ("pp2_full5_K5",   "pp2_full5", 5, 2400, None, None, None),
            ("pp2_full6_K4",   "pp2_full6", 4, 1800, None, None, None),
            ("pp2_full6_K5",   "pp2_full6", 5, 2400, None, None, None),
        ],
    }

    procs = []
    for wid, jobs in plan.items():
        p = mp.Process(target=worker_main, args=(wid, jobs, tables))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()

    summary = {}
    for wid in plan:
        fp = OUT / f"worker_{wid}_results.json"
        if fp.exists():
            summary[f"worker_{wid}"] = json.loads(fp.read_text())
    (OUT / "ho1_w_cms_summary.json").write_text(json.dumps(summary, indent=2))
    log("ALL 4 WORKERS COMPLETE!")


if __name__ == "__main__":
    main()
'''

(KDIR / "run_ho1_w_cms.py").write_text(KERNEL_SCRIPT)
meta = {
    "id": "ccjjllt/qcc-inv-ho1-w-cms-20261203",
    "title": "qcc-inv-ho1-w-cms-20261203",
    "code_file": "run_ho1_w_cms.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
}
(KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(f"Packed kernel to {KDIR}")
subprocess.run([sys.executable, str(KDIR / "run_ho1_w_cms.py"), "--self-check"], check=True)

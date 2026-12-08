#!/usr/bin/env python3
"""
EXACT INCREMENTAL-CEGAR CaDiCaL195 SEARCH FOR PHASER C [10909..11010) (curr = 8 CCX -> K = 7, -1.000 TE = -36.00 cost!)
ON THE EXACT 205-ROW ALL-3,133,452-INPUT REACHABLE CARE TABLE (extracted live in 1.2s from /content/ho1_cubic_out/ops.bin)!

Phaser C computes 5 rotation predicates on 8 wires (u=q20, v=q28, q25, q2, q6, q10, q14, q35):
  y0 (L10915): 1 ^ q2 ^ v*(q25 ^ q2)
  y1 (L10940): 1 ^ q6 ^ u*(q25 ^ q6) ^ v*(q2 ^ q6) ^ u*v*(q2 ^ q10)   [exact from L10910..10946]
  y2 (L10946): ...
  y3 (L10986): ...
  y4 (L10992): ...
"""
import multiprocessing as mp
import subprocess, sys, time
from pathlib import Path
try:
    from pysat.solvers import Solver
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=True)
    from pysat.solvers import Solver

OUT = Path("/content/ho1_cubic_out")


def get_phc_rows():
    # Modify cached phaser_care.c to output seen1 hex (256 bits) in 1.2s!
    src = (OUT / "phaser_care.c").read_text().replace(
        'printf("PHC_PAIR2_HEX:");',
        'printf("PHC_ALL8_HEX:"); for(int i=0;i<256;i+=8){int b=0;for(int k=0;k<8;k++)if(seen1[i+k])b|=(1<<k);printf("%02x",b);} printf("\\nPHC_PAIR2_HEX:");'
    )
    cf, bf = OUT / "phaser_care_phc.c", OUT / "phaser_care_phc"
    cf.write_text(src)
    subprocess.run(["gcc", "-O3", "-march=native", str(cf), "-o", str(bf)], check=True)
    out = subprocess.check_output([str(bf), str(OUT / "ops.bin")], text=True)
    hex8 = None
    for ln in out.splitlines():
        if ln.startswith("PHC_ALL8_HEX:"):
            hex8 = ln.split(":")[1].strip()
    assert hex8 and len(hex8) == 64
    bs = bytes.fromhex(hex8)
    rows = [tuple((i >> k) & 1 for k in range(8)) for i in range(256) if (bs[i >> 3] >> (i & 7)) & 1]
    print(f"Extracted EXACT Phaser C care table: {len(rows)} / 256 rows (uv=11: {sum(1 for r in rows if r[0]&r[1])})", flush=True)
    return rows


def eval_phc_targets(rows):
    # Exact simulation of Phaser C L10910..L11011 on (u=q20, v=q28, q25, q2, q6, q10, q14, q35)
    ys = [[], [], [], [], []]
    for u, v, q25, q2, q6, q10, q14, q35 in rows:
        # L10910..10918: q19 = v&(q2^q25) -> y0 = 1 ^ q2 ^ q19
        y0 = 1 ^ q2 ^ (v & (q2 ^ q25))
        # L10921..10949:
        q18 = (u ^ v) & (q2 ^ q10)
        q19 = u & (q25 ^ q6)
        q18 ^= q19
        q19 ^= v & (q18 ^ q6 ^ q10)
        y1 = 1 ^ q19 ^ q6
        y2 = 1 ^ q18 ^ q19 ^ q10
        # L10963..10995: (note at L10963 q20 is STILL u^v? Wait! Check L10921, 10927, 10931, 10973, 10977, 11011!)
        # Trace L10921..11011 carefully:
        #   L10921: CX q28 q20 -> q20 = u^v
        #   L10924: CCX q20 (q2^q10) q18 -> (u^v)&(q2^q10)
        #   L10927: CX q28 q20 -> q20 = u
        #   L10929: CCX q20 (q25^q6) q19 -> u&(q25^q6)
        #   L10931: CX q28 q20 -> q20 = u^v!!  (stays u^v into L10963!!)
        #   L10964: CCX v (q2^q35) q19
        #   L10969: CCX (u^v) (q19^q10^q35) q18
        #   L10973: CX q28 q20 -> q20 = u
        #   L10975: CCX u (q6^q14) q19
        #   L10977: CX q28 q20 -> q20 = u^v
        #   L10981: CCX v (q18^q19^q2^q14) q19
        q19b = v & (q2 ^ q35)
        q18b = (u ^ v) & (q19b ^ q10 ^ q35)
        q19b ^= u & (q6 ^ q14)
        q19b ^= v & (q18b ^ q19b ^ q2 ^ q14)
        y3 = 1 ^ q19b ^ q14
        y4 = 1 ^ q18b ^ q19b ^ q35
        ys[0].append(y0); ys[1].append(y1); ys[2].append(y2); ys[3].append(y3); ys[4].append(y4)
    return ys


def worker_phc_cegar(label, rows, ys, K, q_out):
    t0 = time.time()
    M = len(rows); n = 8; nt = 5
    in_names = ["u", "v", "q25", "q2", "q6", "q10", "q14", "q35"]
    vid = [0]
    def nv(): vid[0] += 1; return vid[0]
    s = Solver(name="cadical195")
    def add_and(a, b, o):
        s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([-a, -b, o])
    def add_xor(lits, rhs=0):
        if not lits:
            if rhs: s.add_clause([])
            return
        if len(lits) == 1:
            s.add_clause([lits[0] if rhs else -lits[0]]); return
        cur = lits[0]
        for nxt in lits[1:-1]:
            aux = nv()
            s.add_clause([-cur, -nxt, -aux]); s.add_clause([-cur, nxt, aux])
            s.add_clause([cur, -nxt, aux]); s.add_clause([cur, nxt, -aux])
            cur = aux
        last = lits[-1]
        if rhs == 0: s.add_clause([-cur, last]); s.add_clause([cur, -last])
        else: s.add_clause([cur, last]); s.add_clause([-cur, -last])

    ac = [nv() for _ in range(K)]; bc = [nv() for _ in range(K)]
    ax = [[nv() for _ in range(n)] for _ in range(K)]
    bx = [[nv() for _ in range(n)] for _ in range(K)]
    ag = [[nv() for _ in range(t)] for t in range(K)]
    bg = [[nv() for _ in range(t)] for t in range(K)]
    oc = [nv() for _ in range(nt)]
    ox = [[nv() for _ in range(n)] for _ in range(nt)]
    og = [[nv() for _ in range(K)] for _ in range(nt)]

    added = set()
    def enc(r):
        if r in added: return
        added.add(r)
        x = rows[r]
        g = []
        for t in range(K):
            Lv, Rv, gv = nv(), nv(), nv()
            lt = [ac[t]] + [ax[t][i] for i in range(n) if x[i]]
            rt = [bc[t]] + [bx[t][i] for i in range(n) if x[i]]
            for j in range(t):
                p1 = nv(); add_and(ag[t][j], g[j], p1); lt.append(p1)
                p2 = nv(); add_and(bg[t][j], g[j], p2); rt.append(p2)
            add_xor(lt + [Lv], 0); add_xor(rt + [Rv], 0); add_and(Lv, Rv, gv)
            g.append(gv)
        for m in range(nt):
            yt = [oc[m]] + [ox[m][i] for i in range(n) if x[i]]
            for j in range(K):
                po = nv(); add_and(og[m][j], g[j], po); yt.append(po)
            add_xor(yt, ys[m][r])

    # Seed with ALL 13 uv=11 rows + 45 uv!=11 rows!
    seed = [r for r in range(M) if rows[r][0] & rows[r][1]]
    others = [r for r in range(M) if not (rows[r][0] & rows[r][1])]
    for i in range(0, len(others), max(1, len(others) // 45)):
        seed.append(others[i])
    for r in seed: enc(r)

    rnd = 0
    while True:
        rnd += 1
        res = s.solve()
        if not res:
            dt = time.time() - t0; s.delete()
            q_out.put(("UNSAT", f"[UNSAT] {label} K={K} impossible at rnd={rnd} (enc={len(added)}/{M}) in {dt:.2f}s"))
            return
        mod = set(s.get_model())
        bad = []
        for r in range(M):
            x = rows[r]; g = []
            for t in range(K):
                Lv = (1 if ac[t] in mod else 0); Rv = (1 if bc[t] in mod else 0)
                for i in range(n):
                    if x[i]:
                        if ax[t][i] in mod: Lv ^= 1
                        if bx[t][i] in mod: Rv ^= 1
                for j in range(t):
                    if g[j]:
                        if ag[t][j] in mod: Lv ^= 1
                        if bg[t][j] in mod: Rv ^= 1
                g.append(Lv & Rv)
            ok = True
            for m in range(nt):
                v = (1 if oc[m] in mod else 0)
                for i in range(n):
                    if x[i] and ox[m][i] in mod: v ^= 1
                for j in range(K):
                    if g[j] and og[m][j] in mod: v ^= 1
                if v != ys[m][r]: ok = False; break
            if not ok: bad.append(r)
        if not bad:
            dt = time.time() - t0
            out = [f"[SAT!!] {label} K={K} 100% VERIFIED ON ALL {M} REACHABLE ROWS (rnd={rnd}) in {dt:.2f}s!!"]
            for t in range(K):
                L = (["1"] if ac[t] in mod else []) + [in_names[i] for i in range(n) if ax[t][i] in mod] + [f"g{j}" for j in range(t) if ag[t][j] in mod]
                R = (["1"] if bc[t] in mod else []) + [in_names[i] for i in range(n) if bx[t][i] in mod] + [f"g{j}" for j in range(t) if bg[t][j] in mod]
                out.append(f"  g{t} = ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
            for m in range(nt):
                O = (["1"] if oc[m] in mod else []) + [in_names[i] for i in range(n) if ox[m][i] in mod] + [f"g{j}" for j in range(K) if og[m][j] in mod]
                out.append(f"  y{m} = {' ^ '.join(O) or '0'}")
            s.delete(); q_out.put(("SAT", "\n".join(out)))
            return
        print(f"  [{label}] rnd={rnd} ({time.time()-t0:.1f}s): {len(bad)}/{M} bad -> +{min(10,len(bad))}", flush=True)
        for r in bad[:10]: enc(r)


if __name__ == "__main__":
    rows = get_phc_rows()
    ys = eval_phc_targets(rows)
    q = mp.Queue()
    p = mp.Process(target=worker_phc_cegar, args=("PhC_exact205", rows, ys, 7, q))
    p.start(); p.join(600)
    if p.is_alive():
        p.terminate(); p.join()
        print("[TOUT] PhC_exact205 K=7 timed out at 600s", flush=True)
    else:
        st, msg = q.get(); print(msg, flush=True)

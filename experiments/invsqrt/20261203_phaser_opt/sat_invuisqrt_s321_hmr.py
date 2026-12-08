#!/usr/bin/env python3
"""
EXACT INCREMENTAL-CEGAR CaDiCaL195 SYNTHESIS WITH BUILT-IN REVERSE-QUADRATIC HMR CLEANUP
FOR 07a_InvUisqrt S3+S2+S1 [33785:33915] (curr = 8.50 TE = 306.00 cost!!).

Domain: EXACT 192 reachable rows (orig = 64..255, ALREADY includes exceptional x=2: 135 -> 128!).
Zero external classical bit dependencies; 10 clean ancillas available (q22,23,24,25,27,29,30,31,34,35)!

Model (100% lossless with >= K clean ancillas):
  1) Forward K CCXs into K clean ancillas a_0..a_{K-1}:
       a_t = L_t(1, y, a_{<t}) & R_t(1, y, a_{<t})
  2) Exact outputs:
       orig_i in span(1, y, a_0..a_{K-1})  for all i=0..7
  3) Reverse-quadratic HMR cleanup chain w_0..w_{K-1} (HMR order: w_{K-1}, ..., w_0):
       w_k = deg<=2(orig_0..orig_7, w_0..w_{k-1})  [+ optional 1 CCZ P1&P2&P3(orig) on w_0]
     AND span(1, y, a) == span(1, orig, w):
       - w_k in span(1, y, a)  for k=0..K-1
       - y_j in span(1, orig, w)  for j=0..7
       - a_t in span(1, orig, w)  for t=0..K-1

Targets:
  - K = 7, 0 CCZ -> 7.00 TE  (SAVES -1.500 TE = -54.00 COST -> 59,816.71!!)
  - K = 7, 1 CCZ -> 7.50 TE  (SAVES -1.000 TE = -36.00 COST -> 59,834.71!!)
  - K = 8, 0 CCZ -> 8.00 TE  (SAVES -0.500 TE = -18.00 COST -> 59,852.71!!)
"""
import multiprocessing as mp
import subprocess, sys, time
try:
    from pysat.solvers import Solver
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=True)
    from pysat.solvers import Solver

Y_FOR_ORIG = [
    239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254,
    255, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206,
    207, 208, 209, 210, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182,
    183, 184, 185, 186, 187, 188, 189, 190, 191, 128, 129, 130, 131, 132, 133, 134,
    135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150,
    103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118,
    119, 120, 121, 122, 123, 124, 125, 126, 127,  64,  65,  66,  67,  68,  69,  70,
     71,  72,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,  84,  85,  86,
     87,  88,  89,  90,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,
     47,  48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,
     63,   0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14,
     15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,
]
ALL_PAIRS = [(Y_FOR_ORIG[i], 64 + i) for i in range(192)]
assert (135, 128) in ALL_PAIRS
Y_BITS = [[(yv >> b) & 1 for b in range(8)] for yv, _ in ALL_PAIRS]
O_BITS = [[(ov >> b) & 1 for b in range(8)] for _, ov in ALL_PAIRS]
O_PAIRS = [(i, j) for i in range(8) for j in range(i + 1, 8)]  # 28 pairs


def worker_cegar(label, K, allow_1ccz, simple_hmr_mode, q_out):
    """
    simple_hmr_mode:
      True  -> each w_k is single product (U_k & V_k) ^ affine(orig, w_{<k}) (fast 10x smaller!)
      False -> each w_k is ARBITRARY quad(orig, w_{<k}) (100% general 0-TE Z/CZ cleanup!)
    """
    t0 = time.time()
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

    # 1) Forward K CCXs: a_t = L_t(1, y, a_{<t}) & R_t(1, y, a_{<t})
    ac = [nv() for _ in range(K)]; bc = [nv() for _ in range(K)]
    ay = [[nv() for _ in range(8)] for _ in range(K)]
    by = [[nv() for _ in range(8)] for _ in range(K)]
    aa = [[nv() for _ in range(t)] for t in range(K)]
    ba = [[nv() for _ in range(t)] for t in range(K)]

    # 2) Output orig_i in span(1, y, a)
    oc = [nv() for _ in range(8)]
    oy = [[nv() for _ in range(8)] for _ in range(8)]
    oa = [[nv() for _ in range(K)] for _ in range(8)]

    # 3) Reverse HMR chain w_0..w_{K-1}
    if simple_hmr_mode:
        # w_k = (U_k & V_k) ^ lin(orig, w_{<k})
        uc = [nv() for _ in range(K)]; vc = [nv() for _ in range(K)]
        uo = [[nv() for _ in range(8)] for _ in range(K)]
        vo = [[nv() for _ in range(8)] for _ in range(K)]
        uw = [[nv() for _ in range(k)] for k in range(K)]
        vw = [[nv() for _ in range(k)] for k in range(K)]
        lc = [nv() for _ in range(K)]
        lo = [[nv() for _ in range(8)] for _ in range(K)]
        lw = [[nv() for _ in range(k)] for k in range(K)]
    else:
        # Full general quad(orig, w_{<k})
        qc = [nv() for _ in range(K)]
        qo = [[nv() for _ in range(8)] for _ in range(K)]
        qoo = [[nv() for _ in range(28)] for _ in range(K)]
        qw = [[nv() for _ in range(k)] for k in range(K)]
        qow = [[[nv() for _ in range(k)] for _ in range(8)] for k in range(K)]
        qww = [[{(i, j): nv() for i in range(k) for j in range(i + 1, k)}][0] for k in range(K)]

    if allow_1ccz:
        # 1 cubic CCZ term P0 & P1 & P2 (affine in orig) added to w_0!
        pc = [nv() for _ in range(3)]
        po = [[nv() for _ in range(8)] for _ in range(3)]

    # 4) Span equality:
    #    w_k in span(1, y, a)
    wyc = [nv() for _ in range(K)]
    wyy = [[nv() for _ in range(8)] for _ in range(K)]
    wya = [[nv() for _ in range(K)] for _ in range(K)]
    #    y_j in span(1, orig, w)
    yoc = [nv() for _ in range(8)]
    yoo = [[nv() for _ in range(8)] for _ in range(8)]
    yow = [[nv() for _ in range(K)] for _ in range(8)]
    #    a_t in span(1, orig, w)
    aoc = [nv() for _ in range(K)]
    aoo = [[nv() for _ in range(8)] for _ in range(K)]
    aow = [[nv() for _ in range(K)] for _ in range(K)]

    added_rows = set()

    def encode_row(r):
        if r in added_rows: return
        added_rows.add(r)
        yb = Y_BITS[r]; ob = O_BITS[r]

        # Forward a_0..a_{K-1}
        a_v = []
        for t in range(K):
            Lv, Rv, av = nv(), nv(), nv()
            lt = [ac[t]] + [ay[t][j] for j in range(8) if yb[j]]
            rt = [bc[t]] + [by[t][j] for j in range(8) if yb[j]]
            for j in range(t):
                p1 = nv(); add_and(aa[t][j], a_v[j], p1); lt.append(p1)
                p2 = nv(); add_and(ba[t][j], a_v[j], p2); rt.append(p2)
            add_xor(lt + [Lv], 0); add_xor(rt + [Rv], 0); add_and(Lv, Rv, av)
            a_v.append(av)

        # orig_i in span(1, y, a)
        for i in range(8):
            ts = [oc[i]] + [oy[i][j] for j in range(8) if yb[j]]
            for t in range(K):
                p = nv(); add_and(oa[i][t], a_v[t], p); ts.append(p)
            add_xor(ts, ob[i])

        # Reverse HMR w_0..w_{K-1}
        w_v = []
        ww_prod = {}
        for k in range(K):
            wv = nv()
            if simple_hmr_mode:
                Uv, Vv, uv = nv(), nv(), nv()
                ut = [uc[k]] + [uo[k][i] for i in range(8) if ob[i]]
                vt = [vc[k]] + [vo[k][i] for i in range(8) if ob[i]]
                for j in range(k):
                    p1 = nv(); add_and(uw[k][j], w_v[j], p1); ut.append(p1)
                    p2 = nv(); add_and(vw[k][j], w_v[j], p2); vt.append(p2)
                add_xor(ut + [Uv], 0); add_xor(vt + [Vv], 0); add_and(Uv, Vv, uv)
                ts = [uv, lc[k]] + [lo[k][i] for i in range(8) if ob[i]]
                for j in range(k):
                    p = nv(); add_and(lw[k][j], w_v[j], p); ts.append(p)
            else:
                ts = [qc[k]] + [qo[k][i] for i in range(8) if ob[i]]
                ts += [qoo[k][idx] for idx, (i, j) in enumerate(O_PAIRS) if ob[i] and ob[j]]
                for j in range(k):
                    p = nv(); add_and(qw[k][j], w_v[j], p); ts.append(p)
                    for i in range(8):
                        if ob[i]:
                            p2 = nv(); add_and(qow[k][i][j], w_v[j], p2); ts.append(p2)
                for (i, j), qvar in qww[k].items():
                    if (i, j) not in ww_prod:
                        wp = nv(); add_and(w_v[i], w_v[j], wp); ww_prod[(i, j)] = wp
                    p3 = nv(); add_and(qvar, ww_prod[(i, j)], p3); ts.append(p3)
            if allow_1ccz and k == 0:
                pv = []
                for m3 in range(3):
                    v3 = nv()
                    add_xor([pc[m3]] + [po[m3][i] for i in range(8) if ob[i]] + [v3], 0)
                    pv.append(v3)
                p01 = nv(); add_and(pv[0], pv[1], p01)
                p012 = nv(); add_and(p01, pv[2], p012)
                ts.append(p012)
            add_xor(ts + [wv], 0)
            w_v.append(wv)

        # Span equality: w_k in span(1, y, a)
        for k in range(K):
            ts = [wyc[k]] + [wyy[k][j] for j in range(8) if yb[j]]
            for t in range(K):
                p = nv(); add_and(wya[k][t], a_v[t], p); ts.append(p)
            add_xor(ts + [w_v[k]], 0)

        # y_j in span(1, orig, w)
        for j in range(8):
            ts = [yoc[j]] + [yoo[j][i] for i in range(8) if ob[i]]
            for k in range(K):
                p = nv(); add_and(yow[j][k], w_v[k], p); ts.append(p)
            add_xor(ts, yb[j])

        # a_t in span(1, orig, w)
        for t in range(K):
            ts = [aoc[t]] + [aoo[t][i] for i in range(8) if ob[i]]
            for k in range(K):
                p = nv(); add_and(aow[t][k], w_v[k], p); ts.append(p)
            add_xor(ts + [a_v[t]], 0)

    # Seed CEGAR with 48 diverse rows including all jump boundaries & orig=128 (idx 64)!
    seed = set([0, 1, 2, 16, 17, 18, 35, 36, 37, 56, 57, 58, 64, 79, 80, 81, 104, 105, 106,
                131, 132, 133, 160, 161, 162, 190, 191])
    for i in range(0, 192, 9):
        seed.add(i)
    for r in sorted(seed):
        encode_row(r)

    rnd = 0
    while True:
        rnd += 1
        res = s.solve()
        if not res:
            dt = time.time() - t0
            s.delete()
            q_out.put(("UNSAT", f"[UNSAT] {label} K={K} proved impossible at round {rnd} (rows={len(added_rows)}) in {dt:.2f}s"))
            return
        mod = set(s.get_model())
        # Verify on ALL 192 rows!
        bad = []
        for r in range(192):
            yb = Y_BITS[r]; ob = O_BITS[r]
            av = []
            for t in range(K):
                Lv = (1 if ac[t] in mod else 0)
                Rv = (1 if bc[t] in mod else 0)
                for j in range(8):
                    if yb[j]:
                        if ay[t][j] in mod: Lv ^= 1
                        if by[t][j] in mod: Rv ^= 1
                for j in range(t):
                    if av[j]:
                        if aa[t][j] in mod: Lv ^= 1
                        if ba[t][j] in mod: Rv ^= 1
                av.append(Lv & Rv)
            ok = True
            for i in range(8):
                v = (1 if oc[i] in mod else 0)
                for j in range(8):
                    if yb[j] and oy[i][j] in mod: v ^= 1
                for t in range(K):
                    if av[t] and oa[i][t] in mod: v ^= 1
                if v != ob[i]: ok = False; break
            if not ok: bad.append(r); continue
            wv = []
            for k in range(K):
                if simple_hmr_mode:
                    Uv = (1 if uc[k] in mod else 0); Vv = (1 if vc[k] in mod else 0)
                    for i in range(8):
                        if ob[i]:
                            if uo[k][i] in mod: Uv ^= 1
                            if vo[k][i] in mod: Vv ^= 1
                    for j in range(k):
                        if wv[j]:
                            if uw[k][j] in mod: Uv ^= 1
                            if vw[k][j] in mod: Vv ^= 1
                    v = (Uv & Vv) ^ (1 if lc[k] in mod else 0)
                    for i in range(8):
                        if ob[i] and lo[k][i] in mod: v ^= 1
                    for j in range(k):
                        if wv[j] and lw[k][j] in mod: v ^= 1
                else:
                    v = (1 if qc[k] in mod else 0)
                    for i in range(8):
                        if ob[i] and qo[k][i] in mod: v ^= 1
                    for idx, (i, j) in enumerate(O_PAIRS):
                        if ob[i] and ob[j] and qoo[k][idx] in mod: v ^= 1
                    for j in range(k):
                        if wv[j]:
                            if qw[k][j] in mod: v ^= 1
                            for i in range(8):
                                if ob[i] and qow[k][i][j] in mod: v ^= 1
                    for (i, j), qvar in qww[k].items():
                        if wv[i] and wv[j] and qvar in mod: v ^= 1
                if allow_1ccz and k == 0:
                    c3 = 1
                    for m3 in range(3):
                        vv = (1 if pc[m3] in mod else 0)
                        for i in range(8):
                            if ob[i] and po[m3][i] in mod: vv ^= 1
                        c3 &= vv
                    v ^= c3
                wv.append(v)
            # Check span equalities
            for k in range(K):
                v = (1 if wyc[k] in mod else 0)
                for j in range(8):
                    if yb[j] and wyy[k][j] in mod: v ^= 1
                for t in range(K):
                    if av[t] and wya[k][t] in mod: v ^= 1
                if v != wv[k]: ok = False; break
            if not ok: bad.append(r); continue
            for j in range(8):
                v = (1 if yoc[j] in mod else 0)
                for i in range(8):
                    if ob[i] and yoo[j][i] in mod: v ^= 1
                for k in range(K):
                    if wv[k] and yow[j][k] in mod: v ^= 1
                if v != yb[j]: ok = False; break
            if not ok: bad.append(r); continue
            for t in range(K):
                v = (1 if aoc[t] in mod else 0)
                for i in range(8):
                    if ob[i] and aoo[t][i] in mod: v ^= 1
                for k in range(K):
                    if wv[k] and aow[t][k] in mod: v ^= 1
                if v != av[t]: ok = False; break
            if not ok: bad.append(r); continue

        if not bad:
            dt = time.time() - t0
            out = [f"[BREAKTHROUGH SAT!!] {label} K={K} 100% VERIFIED ON ALL 192 ROWS (rnd={rnd}, enc={len(added_rows)}) in {dt:.2f}s!!"]
            for t in range(K):
                L = (["1"] if ac[t] in mod else []) + [f"y{j}" for j in range(8) if ay[t][j] in mod] + [f"a{j}" for j in range(t) if aa[t][j] in mod]
                R = (["1"] if bc[t] in mod else []) + [f"y{j}" for j in range(8) if by[t][j] in mod] + [f"a{j}" for j in range(t) if ba[t][j] in mod]
                out.append(f"  a{t} = ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
            for i in range(8):
                O = (["1"] if oc[i] in mod else []) + [f"y{j}" for j in range(8) if oy[i][j] in mod] + [f"a{t}" for t in range(K) if oa[i][t] in mod]
                out.append(f"  orig{i} = {' ^ '.join(O) or '0'}")
            for k in range(K):
                W = (["1"] if wyc[k] in mod else []) + [f"y{j}" for j in range(8) if wyy[k][j] in mod] + [f"a{t}" for t in range(K) if wya[k][t] in mod]
                out.append(f"  w{k} (in y,a) = {' ^ '.join(W) or '0'}")
            if allow_1ccz:
                cczs = []
                for m3 in range(3):
                    ts = (["1"] if pc[m3] in mod else []) + [f"o{i}" for i in range(8) if po[m3][i] in mod]
                    cczs.append("(" + (" ^ ".join(ts) or "0") + ")")
                out.append(f"  w0_CCZ = {' & '.join(cczs)}")
            s.delete()
            q_out.put(("SAT", "\n".join(out)))
            return
        print(f"  [{label}] rnd={rnd} ({time.time()-t0:.1f}s): {len(bad)}/192 bad rows -> adding {min(8,len(bad))}", flush=True)
        for r in bad[:8]:
            encode_row(r)


def run_t(label, K, ccz, simple, timeout_s=180):
    q = mp.Queue()
    p = mp.Process(target=worker_cegar, args=(label, K, ccz, simple, q))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT ] {label} K={K} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st


if __name__ == "__main__":
    print("=== 07a_InvUisqrt S3+S2+S1 [33785:33915] HMR-CLEANABLE CEGAR SYNTHESIS (curr=8.50 TE) ===", flush=True)
    # 1. Fast single-product HMR check first (10x smaller CNF!):
    if run_t("S321_K7_0CCZ_simp_7.00TE", 7, False, True, 120) == "SAT": sys.exit(0)
    if run_t("S321_K7_1CCZ_simp_7.50TE", 7, True,  True, 120) == "SAT": sys.exit(0)
    if run_t("S321_K8_0CCZ_simp_8.00TE", 8, False, True, 120) == "SAT": sys.exit(0)
    # 2. Full general quad(orig, w_{<k}) HMR cleanup!
    if run_t("S321_K7_0CCZ_full_7.00TE", 7, False, False, 180) == "SAT": sys.exit(0)
    if run_t("S321_K7_1CCZ_full_7.50TE", 7, True,  False, 180) == "SAT": sys.exit(0)
    run_t("S321_K8_0CCZ_full_8.00TE", 8, False, False, 180)

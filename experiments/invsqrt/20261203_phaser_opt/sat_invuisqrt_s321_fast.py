#!/usr/bin/env python3
"""
FAST CEGAR (24 seed rows + frequent progress) FOR 07a_InvUisqrt S3+S2+S1 [33785:33915] (curr=8.50 TE).
Tests easiest-first:
  1) K = 8, 0 CCZ (8.00 TE -> SAVES -0.500 TE = -18.00 COST -> 59,852.71!!)
  2) K = 7, 1 CCZ (7.50 TE -> SAVES -1.000 TE = -36.00 COST -> 59,834.71!!)
  3) K = 7, 0 CCZ (7.00 TE -> SAVES -1.500 TE = -54.00 COST -> 59,816.71!!)
Also tests FAST VALUE-ONLY + POST-CHECK OF HMR CLOSURE on K=7 (sampling diverse K=7 solutions!)
and K=8 with exact reverse-quadratic HMR!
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
Y_BITS = [[(yv >> b) & 1 for b in range(8)] for yv, _ in ALL_PAIRS]
O_BITS = [[(ov >> b) & 1 for b in range(8)] for _, ov in ALL_PAIRS]
O_COLS = [sum(O_BITS[r][i] << r for r in range(192)) for i in range(8)]
Y_COLS = [sum(Y_BITS[r][i] << r for r in range(192)) for i in range(8)]
ONES = (1 << 192) - 1


def rank_f2(cols):
    piv = {}
    for v in cols:
        while v:
            k = v.bit_length()
            if k not in piv: piv[k] = v; break
            v ^= piv[k]
    return len(piv)


def check_hmr_closure(a_cols):
    """Check if span(1, Y, A) closes completely under reverse-quadratic HMR from (1, ORIG)!"""
    vs = [ONES] + Y_COLS + a_cols
    target_dim = rank_f2(vs)
    cur = [ONES] + O_COLS
    # Greedily add any vector in span(vs) that lies in quad(cur)!
    def extend_deg2(b):
        # Build quad(b) basis
        polys = list(b)
        for i in range(1, len(b)):
            for j in range(i + 1, len(b)):
                polys.append(b[i] & b[j])
        # Represent each col in vs modulo polys: find vectors in span(vs) ^ span(polys)
        d = {}
        for p in polys:
            v = p
            while v:
                k = v.bit_length()
                if k not in d: d[k] = (v, 0); break
                v ^= d[k][0]
        ext = list(b)
        for col in vs:
            v = z = col
            while v:
                k = v.bit_length()
                if k not in d: d[k] = (v, z); break
                rv, rz = d[k]; v ^= rv; z ^= rz
            if v == 0 and z and rank_f2(ext + [z]) > len(ext):
                ext.append(z)
        return ext
    while True:
        nxt = extend_deg2(cur)
        if len(nxt) == len(cur): break
        cur = nxt
    return len(cur), target_dim


def worker_fast_cegar(label, K, allow_1ccz, q_out):
    """
    24-seed-row CEGAR with single-product reverse HMR (w_k = U_k & V_k ^ lin(orig, w_{<k}))
    — Wait: notice that a single-product reverse HMR chain w_0..w_{K-1} IS equivalent to
    requiring a K-CCX FORWARD circuit (orig -> y) sharing the EXACT SAME intermediate span!
    Even better: allow each w_k to be SUM OF TWO PRODUCTS (U1&V1 ^ U2&V2 ^ lin) or 1 product!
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

    # Forward K CCXs (y -> orig): a_0..a_{K-1}
    ac = [nv() for _ in range(K)]; bc = [nv() for _ in range(K)]
    ay = [[nv() for _ in range(8)] for _ in range(K)]
    by = [[nv() for _ in range(8)] for _ in range(K)]
    aa = [[nv() for _ in range(t)] for t in range(K)]
    ba = [[nv() for _ in range(t)] for t in range(K)]
    oc = [nv() for _ in range(8)]
    oy = [[nv() for _ in range(8)] for _ in range(8)]
    oa = [[nv() for _ in range(K)] for _ in range(8)]

    # Reverse K single-product HMRs (orig -> y): w_0..w_{K-1}
    # NOTE: if a_t IS w_{K-1-t} (exact same span!), we can directly require y_j in span(1, orig, w)
    # and w_k in span(1, y, a) and a_t in span(1, orig, w)!
    uc = [nv() for _ in range(K)]; vc = [nv() for _ in range(K)]
    uo = [[nv() for _ in range(8)] for _ in range(K)]
    vo = [[nv() for _ in range(8)] for _ in range(K)]
    uw = [[nv() for _ in range(k)] for k in range(K)]
    vw = [[nv() for _ in range(k)] for k in range(K)]
    if allow_1ccz:
        pc = [nv() for _ in range(3)]; po = [[nv() for _ in range(8)] for _ in range(3)]

    wyc = [nv() for _ in range(K)]; wyy = [[nv() for _ in range(8)] for _ in range(K)]; wya = [[nv() for _ in range(K)] for _ in range(K)]
    yoc = [nv() for _ in range(8)]; yoo = [[nv() for _ in range(8)] for _ in range(8)]; yow = [[nv() for _ in range(K)] for _ in range(8)]
    aoc = [nv() for _ in range(K)]; aoo = [[nv() for _ in range(8)] for _ in range(K)]; aow = [[nv() for _ in range(K)] for _ in range(K)]

    added = set()
    def enc(r):
        if r in added: return
        added.add(r)
        yb, ob = Y_BITS[r], O_BITS[r]
        av = []
        for t in range(K):
            Lv, Rv, a = nv(), nv(), nv()
            lt = [ac[t]] + [ay[t][j] for j in range(8) if yb[j]]
            rt = [bc[t]] + [by[t][j] for j in range(8) if yb[j]]
            for j in range(t):
                p1 = nv(); add_and(aa[t][j], av[j], p1); lt.append(p1)
                p2 = nv(); add_and(ba[t][j], av[j], p2); rt.append(p2)
            add_xor(lt + [Lv], 0); add_xor(rt + [Rv], 0); add_and(Lv, Rv, a)
            av.append(a)
        for i in range(8):
            ts = [oc[i]] + [oy[i][j] for j in range(8) if yb[j]]
            for t in range(K):
                p = nv(); add_and(oa[i][t], av[t], p); ts.append(p)
            add_xor(ts, ob[i])
        wv = []
        for k in range(K):
            Uv, Vv, w = nv(), nv(), nv()
            ut = [uc[k]] + [uo[k][i] for i in range(8) if ob[i]]
            vt = [vc[k]] + [vo[k][i] for i in range(8) if ob[i]]
            for j in range(k):
                p1 = nv(); add_and(uw[k][j], wv[j], p1); ut.append(p1)
                p2 = nv(); add_and(vw[k][j], wv[j], p2); vt.append(p2)
            add_xor(ut + [Uv], 0); add_xor(vt + [Vv], 0)
            if allow_1ccz and k == 0:
                uv = nv(); add_and(Uv, Vv, uv)
                pv = []
                for m3 in range(3):
                    v3 = nv(); add_xor([pc[m3]] + [po[m3][i] for i in range(8) if ob[i]] + [v3], 0); pv.append(v3)
                p01 = nv(); add_and(pv[0], pv[1], p01); p012 = nv(); add_and(p01, pv[2], p012)
                add_xor([uv, p012, w], 0)
            else:
                add_and(Uv, Vv, w)
            wv.append(w)
        for k in range(K):
            ts = [wyc[k]] + [wyy[k][j] for j in range(8) if yb[j]]
            for t in range(K):
                p = nv(); add_and(wya[k][t], av[t], p); ts.append(p)
            add_xor(ts + [wv[k]], 0)
        for j in range(8):
            ts = [yoc[j]] + [yoo[j][i] for i in range(8) if ob[i]]
            for k in range(K):
                p = nv(); add_and(yow[j][k], wv[k], p); ts.append(p)
            add_xor(ts, yb[j])
        for t in range(K):
            ts = [aoc[t]] + [aoo[t][i] for i in range(8) if ob[i]]
            for k in range(K):
                p = nv(); add_and(aow[t][k], wv[k], p); ts.append(p)
            add_xor(ts + [av[t]], 0)

    # Tiny 24-row seed!
    for r in [0, 1, 16, 17, 35, 36, 56, 57, 64, 79, 80, 104, 105, 131, 132, 160, 161, 191, 8, 25, 45, 92, 118, 175]:
        enc(r)

    rnd = 0
    while True:
        rnd += 1
        res = s.solve()
        if not res:
            dt = time.time() - t0; s.delete()
            q_out.put(("UNSAT", f"[UNSAT] {label} K={K} impossible rnd={rnd} (enc={len(added)}) in {dt:.2f}s"))
            return
        mod = set(s.get_model())
        bad = []
        a_cols = [0] * K
        for r in range(192):
            yb, ob = Y_BITS[r], O_BITS[r]
            av = []
            for t in range(K):
                Lv = (1 if ac[t] in mod else 0); Rv = (1 if bc[t] in mod else 0)
                for j in range(8):
                    if yb[j]:
                        if ay[t][j] in mod: Lv ^= 1
                        if by[t][j] in mod: Rv ^= 1
                for j in range(t):
                    if av[j]:
                        if aa[t][j] in mod: Lv ^= 1
                        if ba[t][j] in mod: Rv ^= 1
                av.append(Lv & Rv)
                if av[-1]: a_cols[t] |= (1 << r)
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
                Uv = (1 if uc[k] in mod else 0); Vv = (1 if vc[k] in mod else 0)
                for i in range(8):
                    if ob[i]:
                        if uo[k][i] in mod: Uv ^= 1
                        if vo[k][i] in mod: Vv ^= 1
                for j in range(k):
                    if wv[j]:
                        if uw[k][j] in mod: Uv ^= 1
                        if vw[k][j] in mod: Vv ^= 1
                v = Uv & Vv
                if allow_1ccz and k == 0:
                    c3 = 1
                    for m3 in range(3):
                        vv = (1 if pc[m3] in mod else 0)
                        for i in range(8):
                            if ob[i] and po[m3][i] in mod: vv ^= 1
                        c3 &= vv
                    v ^= c3
                wv.append(v)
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
            cl, td = check_hmr_closure(a_cols)
            out = [f"[BREAKTHROUGH SAT!!] {label} K={K} 192/192 VERIFIED (hmr_closure={cl}/{td}, rnd={rnd}) in {dt:.2f}s!!"]
            for t in range(K):
                L = (["1"] if ac[t] in mod else []) + [f"y{j}" for j in range(8) if ay[t][j] in mod] + [f"a{j}" for j in range(t) if aa[t][j] in mod]
                R = (["1"] if bc[t] in mod else []) + [f"y{j}" for j in range(8) if by[t][j] in mod] + [f"a{j}" for j in range(t) if ba[t][j] in mod]
                out.append(f"  a{t} = ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
            for k in range(K):
                U = (["1"] if uc[k] in mod else []) + [f"o{i}" for i in range(8) if uo[k][i] in mod] + [f"w{j}" for j in range(k) if uw[k][j] in mod]
                V = (["1"] if vc[k] in mod else []) + [f"o{i}" for i in range(8) if vo[k][i] in mod] + [f"w{j}" for j in range(k) if vw[k][j] in mod]
                out.append(f"  w{k} = ({' ^ '.join(U) or '0'}) & ({' ^ '.join(V) or '0'})")
            s.delete(); q_out.put(("SAT", "\n".join(out)))
            return
        print(f"  [{label}] rnd={rnd} ({time.time()-t0:.1f}s): {len(bad)}/192 bad (enc={len(added)})", flush=True)
        for r in bad[:6]: enc(r)


def worker_sample_value_k7(q_out):
    """
    SUPER-FAST: Sample diverse 7-CCX VALUE-ONLY circuits on S3+S2+S1 (takes ~3-5s each!)
    and IMMEDIATELY test each solution's reverse-quadratic HMR closure `check_hmr_closure`!!
    """
    t0 = time.time()
    K = 7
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
    ay = [[nv() for _ in range(8)] for _ in range(K)]
    by = [[nv() for _ in range(8)] for _ in range(K)]
    aa = [[nv() for _ in range(t)] for t in range(K)]
    ba = [[nv() for _ in range(t)] for t in range(K)]
    oc = [nv() for _ in range(8)]
    oy = [[nv() for _ in range(8)] for _ in range(8)]
    oa = [[nv() for _ in range(K)] for _ in range(8)]

    added = set()
    def enc(r):
        if r in added: return
        added.add(r)
        yb, ob = Y_BITS[r], O_BITS[r]
        av = []
        for t in range(K):
            Lv, Rv, a = nv(), nv(), nv()
            lt = [ac[t]] + [ay[t][j] for j in range(8) if yb[j]]
            rt = [bc[t]] + [by[t][j] for j in range(8) if yb[j]]
            for j in range(t):
                p1 = nv(); add_and(aa[t][j], av[j], p1); lt.append(p1)
                p2 = nv(); add_and(ba[t][j], av[j], p2); rt.append(p2)
            add_xor(lt + [Lv], 0); add_xor(rt + [Rv], 0); add_and(Lv, Rv, a)
            av.append(a)
        for i in range(8):
            ts = [oc[i]] + [oy[i][j] for j in range(8) if yb[j]]
            for t in range(K):
                p = nv(); add_and(oa[i][t], av[t], p); ts.append(p)
            add_xor(ts, ob[i])

    for r in [0, 1, 16, 17, 35, 36, 56, 57, 64, 79, 80, 104, 105, 131, 132, 160, 161, 191, 8, 25, 45, 92, 118, 175]:
        enc(r)

    found = 0
    best_cl = 0
    while found < 15 and time.time() - t0 < 240:
        res = s.solve()
        if not res: break
        mod = set(s.get_model())
        bad = []; a_cols = [0] * K
        for r in range(192):
            yb, ob = Y_BITS[r], O_BITS[r]
            av = []
            for t in range(K):
                Lv = (1 if ac[t] in mod else 0); Rv = (1 if bc[t] in mod else 0)
                for j in range(8):
                    if yb[j]:
                        if ay[t][j] in mod: Lv ^= 1
                        if by[t][j] in mod: Rv ^= 1
                for j in range(t):
                    if av[j]:
                        if aa[t][j] in mod: Lv ^= 1
                        if ba[t][j] in mod: Rv ^= 1
                av.append(Lv & Rv)
                if av[-1]: a_cols[t] |= (1 << r)
            ok = True
            for i in range(8):
                v = (1 if oc[i] in mod else 0)
                for j in range(8):
                    if yb[j] and oy[i][j] in mod: v ^= 1
                for t in range(K):
                    if av[t] and oa[i][t] in mod: v ^= 1
                if v != ob[i]: ok = False; break
            if not ok: bad.append(r)
        if bad:
            for r in bad[:8]: enc(r)
            continue
        found += 1
        cl, td = check_hmr_closure(a_cols)
        if cl > best_cl: best_cl = cl
        print(f"  [K7-val #{found:2d} ({time.time()-t0:.1f}s)] 192/192 EXACT!! quad_hmr_closure = {cl} / {td} (best={best_cl})", flush=True)
        if cl == td:
            out = [f"[JACKPOT 7.00 TE!!] S3+S2+S1 K=7 FULL HMR CLOSURE {cl}/{td} in {time.time()-t0:.1f}s!!"]
            for t in range(K):
                L = (["1"] if ac[t] in mod else []) + [f"y{j}" for j in range(8) if ay[t][j] in mod] + [f"a{j}" for j in range(t) if aa[t][j] in mod]
                R = (["1"] if bc[t] in mod else []) + [f"y{j}" for j in range(8) if by[t][j] in mod] + [f"a{j}" for j in range(t) if ba[t][j] in mod]
                out.append(f"  a{t} = ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
            s.delete(); q_out.put(("SAT", "\n".join(out)))
            return
        # Block this exact gate-parameter assignment to sample a DIFFERENT 7-CCX circuit!
        blk = []
        for t in range(K):
            for v in [ac[t], bc[t]] + ay[t] + by[t] + aa[t] + ba[t]:
                blk.append(-v if v in mod else v)
        s.add_clause(blk)
    s.delete()
    q_out.put(("DONE", f"[K7-sample] tested {found} distinct 7-CCX circuits, best quad_hmr_closure={best_cl}"))


def run_fn(fn, args, timeout_s=180):
    q = mp.Queue()
    p = mp.Process(target=fn, args=args + (q,))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT ] {args[0] if args else fn.__name__} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st


if __name__ == "__main__":
    print("=== 07a_InvUisqrt S3+S2+S1 FAST CEGAR + K=7 HMR SAMPLER (curr=8.50 TE) ===", flush=True)
    # 1. Sample distinct 7-CCX value circuits and check exact quad HMR closure!
    if run_fn(worker_sample_value_k7, (), 250) == "SAT": sys.exit(0)
    # 2. Direct coupled forward+reverse CEGAR (24 seed rows!)
    if run_fn(worker_fast_cegar, ("S321_K8_0CCZ_8.00TE", 8, False), 180) == "SAT": sys.exit(0)
    if run_fn(worker_fast_cegar, ("S321_K7_1CCZ_7.50TE", 7, True),  180) == "SAT": sys.exit(0)
    run_fn(worker_fast_cegar, ("S321_K7_0CCZ_7.00TE", 7, False), 180)

#!/usr/bin/env python3
"""Pack Kaggle CPU 4-core CryptoMiniSat (threads=1, native XOR!) Wave-6 Super-Synthesizer:
ccjjllt/qcc-inv-cms-wave6-20261203

ZERO OVERLAP with sfull-ho1, q20-x63, and q35-cms!
4 independent 1-thread pycryptosat workers (full 400% CPU utilization, native Gauss-Jordan XOR!):
  - Worker 0: 07b_InvNorm 13-CCX (-2.00 TE = -72.00 cost!!):
              All 78 2-gate LNS pairs (120s) + 56 3-gate LNS triples (180s) + full 13-CCX transvections (3600s)
  - Worker 1: Phaser C [10909..11010) (8->7 CCX = -1.00 TE = -36.00 cost) on exact 205-row 3.13M care table
              with pycryptosat(threads=1) native XOR + CEGAR!
  - Worker 2: ALL 100% hext==0 Forward Reachability TOUT windows (-1.00 TE = -36.00 cost each!)
              ([6878..6949), [6890..6942), [904..971), [904..1006), [943..1054), [898..1074) full Uisqrt)
              extracted live across all 3,133,452 inputs in C99 (<2s), solved with pycryptosat(threads=1) + CEGAR!
  - Worker 3: 05b_InvHO1 exact phase-polynomial blocks (b1380 3-Toff, b1354/b1315/b1262 2-Toff = -0.50 TE each)
              with symmetry-broken pycryptosat(threads=1) + 07a_InvUisqrt [33821..33907) (6->5 CCX)!
"""
import base64
import json
import pathlib
import zlib

ROOT = pathlib.Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
AUDIT_OUT = pathlib.Path(
    "/Users/zhaohuaxiang/.gemini/antigravity-cli/brain/"
    "41e5c2a1-7575-49a7-b2b3-06bb2f82ac77/.system_generated/steps/7824/output.txt"
)
KDIR = ROOT / "artifacts/20261203_cms_wave6/kaggle_cms_wave6"
KDIR.mkdir(parents=True, exist_ok=True)

# Embed prefix [:11020] (covers 01b_FwdUisqrt, 02c_HO1, Phaser C!) — only ~32 KB compressed!
lines = KMX_PATH.read_text().splitlines()
prefix_text = "\n".join(lines[:11020]) + "\n"
prefix_b64 = base64.b64encode(zlib.compress(prefix_text.encode("ascii"), 9)).decode("ascii")

# Extract the 4 InvHO1 phase tables JSON from step 7824 output!
raw_audit = AUDIT_OUT.read_text()
tables_json = raw_audit.split("JSON_TABLES_BEGIN\n")[1].split("\nJSON_TABLES_END")[0].strip()

KERNEL_SCRIPT = r'''#!/usr/bin/env python3
"""Kaggle CPU 4-core CryptoMiniSat (threads=1, native XOR) Wave-6 Super-Synthesizer."""
import base64, itertools, json, multiprocessing as mp, subprocess, sys, time, zlib
from pathlib import Path
import numpy as np

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

for pkg, mod in [("pycryptosat", "pycryptosat")]:
    try:
        __import__(mod)
    except ImportError:
        log(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import pycryptosat

PREFIX_B64 = "__PREFIX_B64__"
INVHO1_TABLES = json.loads(r"""__TABLES_JSON__""")

# =============================================================================
# SHARED BITPACKED 3.13M-INPUT PREFIX EXTRACTOR (RUNS IN ~3s ON KAGGLE CPU!)
# =============================================================================
def extract_prefix_tables():
    t0 = time.time()
    lines = zlib.decompress(base64.b64decode(PREFIX_B64)).decode("ascii").splitlines()
    N_IN = 3133452
    W = (N_IN + 63) // 64
    xs = np.arange(1, N_IN + 1, dtype=np.uint32)
    xs_pad = np.zeros(W * 64, dtype=np.uint32)
    xs_pad[:N_IN] = xs
    xs_2d = xs_pad.reshape(W, 64)
    bit_shifts = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    valid_mask = np.full(W, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    rem = N_IN % 64
    if rem:
        valid_mask[-1] = (np.uint64(1) << np.uint64(rem)) - np.uint64(1)

    st = [np.zeros(W, dtype=np.uint64) for _ in range(36)]
    for b in range(22):
        bits = ((xs_2d >> np.uint32(b)) & np.uint32(1)).astype(np.uint64)
        st[b] = np.bitwise_or.reduce(bits * bit_shifts, axis=1)

    def unpack(arr):
        return np.unpackbits(arr.view(np.uint8), bitorder="little")[:N_IN]

    # Cuts we need to snapshot (0-indexed PC):
    #   Phaser C: L10909 (0-idx 10908), wires [20, 28, 25, 2, 6, 10, 14, 35] -> 205 rows!
    #   hext=0 forward windows (a, b, wlen_cur):
    #     (897, 1074, 9)   01b_FwdUisqrt full!
    #     (904, 971, 5)    01b_FwdUisqrt S1+S2
    #     (904, 1006, 6)   01b_FwdUisqrt
    #     (943, 1054, 6)   01b_FwdUisqrt
    #     (6878, 6949, 4)  02c_HO1 4->3 (47/64)
    #     (6890, 6942, 4)  02c_HO1 4->3 (94/128)
    FWD_WINS = [
        ("ho1_6878_6949_4to3", 6878, 6949, 4),
        ("ho1_6890_6942_4to3", 6890, 6942, 4),
        ("uisqrt_904_971_5to4", 904, 971, 5),
        ("uisqrt_904_1006_6to5", 904, 1006, 6),
        ("uisqrt_943_1054_6to5", 943, 1054, 6),
        ("uisqrt_897_1074_9to8", 897, 1074, 9),
    ]
    # Pre-analyze R_W and O_W for each window
    win_meta = {}
    needed_cuts = {10908}
    for name, a, b, wlen in FWD_WINS:
        ccx_cnt = sum(1 for l in lines[a:b] if l.startswith("CCX "))
        assert ccx_cnt == wlen, f"{name}: expected {wlen} CCX, got {ccx_cnt}"
        touched = set()
        for l in lines[a:b]:
            for tok in l.split()[1:]:
                if tok.startswith("q"):
                    touched.add(int(tok[1:]))
        win_meta[name] = {"a": a, "b": b, "wlen": wlen, "touched": sorted(touched)}
        needed_cuts.add(a)

    snaps = {}
    for pc, raw in enumerate(lines):
        if pc in needed_cuts:
            snaps[pc] = [arr.copy() for arr in st]
        toks = raw.strip().split()
        if not toks or "if" in toks:
            continue
        g = toks[0]
        if g == "X":
            st[int(toks[1][1:])] ^= valid_mask
        elif g == "CX":
            st[int(toks[2][1:])] ^= st[int(toks[1][1:])]
        elif g == "CCX":
            st[int(toks[3][1:])] ^= (st[int(toks[1][1:])] & st[int(toks[2][1:])])
        elif g == "SWAP":
            x, y = int(toks[1][1:]), int(toks[2][1:])
            st[x], st[y] = st[y], st[x]
        elif g == "CSWAP":
            x, y, z = int(toks[1][1:]), int(toks[2][1:]), int(toks[3][1:])
            d = (st[y] ^ st[z]) & st[x]
            st[y] ^= d; st[z] ^= d
        elif g == "HMR":
            st[int(toks[1][1:])][:] = 0

    # 1. Build Phaser C 205-row exact care table!
    phc_qs = [20, 28, 25, 2, 6, 10, 14, 35]
    s_phc = snaps[10908]
    pat = np.zeros(N_IN, dtype=np.uint16)
    for i, q in enumerate(phc_qs):
        pat |= (unpack(s_phc[q]).astype(np.uint16) << i)
    phc_uniq = sorted(int(x) for x in np.unique(pat))
    phc_rows = [tuple((p >> i) & 1 for i in range(8)) for p in phc_uniq]
    log(f"Extracted Phaser C exact care table: {len(phc_rows)} / 256 rows ({time.time()-t0:.2f}s)")

    # 2. Build exact (R_W, O_W, rows, in_bits, out_bits) for each hext=0 forward window!
    fwd_specs = {}
    for name, a, b, wlen in FWD_WINS:
        s0 = snaps[a]
        touched = win_meta[name]["touched"]
        c0 = [q for q in touched if not np.any(s0[q])]
        c1 = [q for q in touched if np.array_equal(s0[q], valid_mask)]
        R_W = [q for q in touched if q not in c0 and q not in c1]
        # Pack unique patterns on R_W
        pat_w = np.zeros(N_IN, dtype=np.uint32)
        for i, q in enumerate(R_W):
            pat_w |= (unpack(s0[q]).astype(np.uint32) << i)
        uniq = sorted(int(x) for x in np.unique(pat_w))
        # Simulate window [a..b) on `uniq`
        n_r = len(R_W)
        M = len(uniq)
        qvals = {q: np.zeros(M, dtype=np.uint8) for q in touched}
        for i, q in enumerate(R_W):
            qvals[q] = np.array([(u >> i) & 1 for u in uniq], dtype=np.uint8)
        for q in c1:
            qvals[q][:] = 1
        for raw in lines[a:b]:
            toks = raw.strip().split()
            if not toks or "if" in toks: continue
            g = toks[0]
            if g == "X": qvals[int(toks[1][1:])] ^= 1
            elif g == "CX": qvals[int(toks[2][1:])] ^= qvals[int(toks[1][1:])]
            elif g == "CCX": qvals[int(toks[3][1:])] ^= (qvals[int(toks[1][1:])] & qvals[int(toks[2][1:])])
            elif g == "SWAP":
                x, y = int(toks[1][1:]), int(toks[2][1:])
                qvals[x], qvals[y] = qvals[y], qvals[x]
            elif g == "CSWAP":
                x, y, z = int(toks[1][1:]), int(toks[2][1:]), int(toks[3][1:])
                d = (qvals[y] ^ qvals[z]) & qvals[x]; qvals[y] ^= d; qvals[z] ^= d
            elif g == "HMR": qvals[int(toks[1][1:])][:] = 0
        # Keep only outputs that are NONLINEAR over {1} U R_W!
        def col_to_int(arr):
            v = 0
            for idx, bit in enumerate(arr):
                if bit: v |= (1 << idx)
            return v
        ones_i = (1 << M) - 1
        base = [ones_i] + [col_to_int(np.array([(u >> i) & 1 for u in uniq], dtype=np.uint8)) for i in range(n_r)]
        pivs = {}
        for v in base:
            t = v
            for k in sorted(pivs, reverse=True):
                if (t >> (k - 1)) & 1: t ^= pivs[k]
            if t: pivs[t.bit_length()] = t
        nl_outs = []
        for q in touched:
            c_i = col_to_int(qvals[q])
            t = c_i
            for k in sorted(pivs, reverse=True):
                if (t >> (k - 1)) & 1: t ^= pivs[k]
            if t != 0:
                nl_outs.append((q, [int(x) for x in qvals[q]]))
        fwd_specs[name] = {
            "a": a, "b": b, "wlen": wlen, "R_W": R_W, "c0": c0, "c1": c1,
            "rows": [tuple((u >> i) & 1 for i in range(n_r)) for u in uniq],
            "nl_outs": nl_outs,
        }
        log(f"  {name}: |R|={len(R_W)}, reach={M}/{1<<len(R_W)}, nl_outs={[q for q,_ in nl_outs]} (K_target={wlen-1})")
    return phc_rows, fwd_specs

# =============================================================================
# GENERIC CEGAR + pycryptosat(threads=1) NATIVE-XOR MULTI-OUTPUT SYNTHESIZER
# =============================================================================
def cms_cegar_synth(label, rows, target_ys, K, fixed_gates=None, max_sec=1800.0, init_rows=48):
    """Synthesize K-AND circuit over F_2 (linear outputs over inputs + K AND gates)
    using pycryptosat(threads=1) native XOR clauses + CEGAR!
    fixed_gates: list of (left_mask_with_const, right_mask_with_const) for first len(fixed_gates) gates."""
    t0 = time.time()
    n = len(rows[0])
    M = len(rows)
    nt = len(target_ys)
    fixed_gates = fixed_gates or []

    # Start with a diverse subset of rows (all rows if M <= init_rows)
    rng = np.random.default_rng(12345)
    if M <= init_rows:
        active = list(range(M))
    else:
        active = sorted(int(x) for x in rng.choice(M, size=init_rows, replace=False))

    def solve_subset(act_idx, rem_sec):
        def _w(q_out):
            vid = [0]
            def nv(): vid[0] += 1; return vid[0]
            s = pycryptosat.Solver(threads=1)
            def add_and(a, b, o):
                s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([-a, -b, o])
            def add_xor(lits, rhs=False):
                if not lits:
                    if rhs: s.add_clause([1]); s.add_clause([-1])
                    return
                s.add_xor_clause(lits, bool(rhs))

            cL = [[nv() for _ in range(1 + n + g)] for g in range(K)]
            cR = [[nv() for _ in range(1 + n + g)] for g in range(K)]
            oW = [[nv() for _ in range(1 + n + K)] for _ in range(nt)]

            # Fix prefix gates if provided
            for g, (lm, rm) in enumerate(fixed_gates):
                for idx in range(1 + n + g):
                    s.add_clause([cL[g][idx] if ((lm >> idx) & 1) else -cL[g][idx]])
                    s.add_clause([cR[g][idx] if ((rm >> idx) & 1) else -cR[g][idx]])

            # Symmetry breaking on unfixed gates: require at least one non-const bit in L and R
            for g in range(len(fixed_gates), K):
                s.add_clause(cL[g][1:])
                s.add_clause(cR[g][1:])

            for r in act_idx:
                x = rows[r]
                gv = []
                for g in range(K):
                    lv, rv, tv = nv(), nv(), nv()
                    lt = [lv, cL[g][0]]
                    rt = [rv, cR[g][0]]
                    for i in range(n):
                        if x[i]:
                            lt.append(cL[g][1 + i])
                            rt.append(cR[g][1 + i])
                    for k in range(g):
                        pL = nv(); add_and(cL[g][1 + n + k], gv[k], pL); lt.append(pL)
                        pR = nv(); add_and(cR[g][1 + n + k], gv[k], pR); rt.append(pR)
                    add_xor(lt, False)
                    add_xor(rt, False)
                    add_and(lv, rv, tv)
                    gv.append(tv)
                for oi in range(nt):
                    yt = [oW[oi][0]]
                    for i in range(n):
                        if x[i]: yt.append(oW[oi][1 + i])
                    for g in range(K):
                        pO = nv(); add_and(oW[oi][1 + n + g], gv[g], pO); yt.append(pO)
                    add_xor(yt, bool(target_ys[oi][r]))

            sat, sol = s.solve()
            if not sat:
                q_out.put(("UNSAT", None))
                return
            def val(v): return 1 if sol[v] else 0
            gates = []
            for g in range(K):
                lm = sum((1 << idx) for idx in range(1 + n + g) if val(cL[g][idx]))
                rm = sum((1 << idx) for idx in range(1 + n + g) if val(cR[g][idx]))
                gates.append((lm, rm))
            outs = [sum((1 << idx) for idx in range(1 + n + K) if val(oW[oi][idx])) for oi in range(nt)]
            q_out.put(("SAT", (gates, outs)))

        q = mp.Queue()
        p = mp.Process(target=_w, args=(q,))
        p.start()
        p.join(max(1.0, rem_sec))
        if p.is_alive():
            p.terminate(); p.join()
            return "TOUT", None
        return q.get()

    cegar_round = 0
    while True:
        rem = max_sec - (time.time() - t0)
        if rem <= 2.0:
            log(f"  [TOUT ] {label} K={K} after {cegar_round} CEGAR rounds ({len(active)}/{M} rows, {time.time()-t0:.1f}s)")
            return "TOUT", None
        cegar_round += 1
        st, res = solve_subset(active, rem)
        if st == "UNSAT":
            log(f"  [UNSAT] {label} K={K} PROVEN IMPOSSIBLE on {len(active)}/{M} rows ({time.time()-t0:.2f}s)")
            return "UNSAT", None
        if st == "TOUT":
            log(f"  [TOUT ] {label} K={K} round {cegar_round} ({len(active)}/{M} rows, {time.time()-t0:.1f}s)")
            return "TOUT", None
        gates, outs = res
        # Replay on ALL M rows!
        bad = []
        for r in range(M):
            w = [1] + list(rows[r])
            for lm, rm in gates:
                lv = 0; rv = 0
                for idx, bit in enumerate(w):
                    if bit:
                        if (lm >> idx) & 1: lv ^= 1
                        if (rm >> idx) & 1: rv ^= 1
                w.append(lv & rv)
            ok_r = True
            for oi in range(nt):
                ov = 0
                om = outs[oi]
                for idx, bit in enumerate(w):
                    if bit and ((om >> idx) & 1): ov ^= 1
                if ov != target_ys[oi][r]:
                    ok_r = False; break
            if not ok_r:
                bad.append(r)
        if not bad:
            dt = time.time() - t0
            log(f"  [*** VERIFIED SAT JACKPOT!! ***] {label} K={K} ALL {M}/{M} ROWS in {dt:.2f}s (rounds={cegar_round})!!")
            return "SAT", {"label": label, "K": K, "M": M, "gates": gates, "outs": outs, "dt": dt}
        # Add up to 16 counterexamples
        add_n = bad[:16]
        active = sorted(set(active) | set(add_n))
        if cegar_round % 5 == 0 or len(bad) <= 8:
            log(f"    [CEGAR {label} K={K} r={cegar_round}] bad={len(bad)}/{M}, active={len(active)}/{M} ({time.time()-t0:.1f}s)")

# =============================================================================
# WORKER 0: 07b_InvNorm 13-CCX (-2.00 TE = -72.00 cost!!)
# =============================================================================
def worker_0_invnorm(out_q):
    log("[W0] Starting R_5 (4x multiplier -> -4.00 TE = -144 cost!) + 07b_InvNorm 13-CCX (threads=1 native XOR)...")
    POLY = 0x58D
    FREE_BASIS_11 = [2047 ^ 1, 1792, 240, 48, 80, 682, 1228]

    # --- PART 0A: R_5 (cur=7 CSWAPs x 4 copies = 28 TE!) in GL(4,2), GL(5,2), GL(6,2) at K=5, 6 ---
    def mul_x_mod_p(v, p, deg):
        v <<= 1
        if (v >> deg) & 1:
            v ^= p
        return v

    def solve_factor_tv(label, p_poly, deg, nw, K, mode, timeout_s):
        def _wf(q):
            t0 = time.time()
            vid = [0]
            def nv(): vid[0] += 1; return vid[0]
            s = pycryptosat.Solver(threads=1)
            def add_and(a, b, o):
                s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([-a, -b, o])
            def add_xor(lits, rhs=False):
                if not lits:
                    if rhs: s.add_clause([1]); s.add_clause([-1])
                    return
                s.add_xor_clause(lits, bool(rhs))
            es = [1, 2, 3, 4] if mode == "mod5_arb" else list(range(11))
            mask = [[nv() for _ in range(len(es))] for _ in range(K)]
            if mode == "e11_free":
                mc = [[nv() for _ in range(8)] for _ in range(K)]
                for t in range(K):
                    for ei, e in enumerate(es):
                        ts = [mc[t][7]] + [mc[t][b] for b in range(7) if (FREE_BASIS_11[b] >> e) & 1]
                        add_xor(ts + [mask[t][ei]], False)
            u = [[nv() for _ in range(nw)] for _ in range(K)]
            w = [[nv() for _ in range(nw)] for _ in range(K)]
            for t in range(K):
                s.add_clause(u[t]); s.add_clause(w[t])
                ps = []
                for i in range(nw):
                    p = nv(); add_and(u[t][i], w[t][i], p); ps.append(p)
                add_xor(ps, False)
            cols = []
            for ei, e in enumerate(es):
                for j in range(deg):
                    v = 1 << j
                    for _ in range(e): v = mul_x_mod_p(v, p_poly, deg)
                    cols.append((ei, j, 1 << j, v))
            for ei, j, x_in, y_out in cols:
                v = [nv() for _ in range(nw)]
                for i in range(nw):
                    bit = ((x_in >> i) & 1) if i < deg else 0
                    s.add_clause([v[i] if bit else -v[i]])
                for t in range(K):
                    dots = []
                    for i in range(nw):
                        p = nv(); add_and(w[t][i], v[i], p); dots.append(p)
                    dot = nv(); add_xor(dots + [dot], False)
                    fire = nv(); add_and(mask[t][ei], dot, fire)
                    vn = [nv() for _ in range(nw)]
                    for i in range(nw):
                        du = nv(); add_and(fire, u[t][i], du)
                        add_xor([v[i], du, vn[i]], False)
                    v = vn
                for i in range(nw):
                    tbit = ((y_out >> i) & 1) if i < deg else 0
                    s.add_clause([v[i] if tbit else -v[i]])
            sat, sol = s.solve()
            dt = time.time() - t0
            if not sat:
                q.put(("UNSAT", dt, None)); return
            def val(x): return 1 if sol[x] else 0
            tvs = [(sum((val(mask[t][ei]) << es[ei]) for ei in range(len(es))),
                    sum((val(u[t][i]) << i) for i in range(nw)),
                    sum((val(w[t][i]) << i) for i in range(nw))) for t in range(K)]
            for ei, j, x_in, y_out in cols:
                e = es[ei]; state = x_in
                for mv, uv, wv in tvs:
                    assert bin(uv & wv).count("1") % 2 == 0
                    if ((mv >> e) & 1) and (bin(state & wv).count("1") % 2 == 1):
                        state ^= uv
                assert state == y_out
            q.put(("SAT", dt, {"label": label, "nw": nw, "K": K, "mode": mode, "tvs": tvs}))
        q = mp.Queue(); p = mp.Process(target=_wf, args=(q,))
        p.start(); p.join(timeout_s)
        if p.is_alive(): p.terminate(); p.join(); return "TOUT", timeout_s, None
        return q.get()

    for nw in (4, 5, 6):
        for K, tmax in ((5, 60.0), (6, 300.0)):
            st, dt, res = solve_factor_tv(f"R5_nw{nw}_K{K}_m5", 0b11111, 4, nw, K, "mod5_arb", tmax)
            log(f"[W0] R5 nw={nw} K={K} mod5_arb -> {st} ({dt:.2f}s)")
            if st == "SAT":
                out_q.put((f"W0_R5_nw{nw}_K{K}_m5", res))
                st2, dt2, res2 = solve_factor_tv(f"R5_nw{nw}_K{K}_7D", 0b11111, 4, nw, K, "e11_free", 600.0)
                log(f"[W0] R5 nw={nw} K={K} e11_free -> {st2} ({dt2:.2f}s)")
                if st2 == "SAT":
                    out_q.put((f"W0_R5_nw{nw}_K{K}_7D", res2))
    # Also test non-periodic 7D-free R_5 directly at K=6!
    for nw in (4, 5):
        st, dt, res = solve_factor_tv(f"R5_nw{nw}_K6_e11free", 0b11111, 4, nw, 6, "e11_free", 600.0)
        log(f"[W0] R5 nw={nw} K=6 e11_free -> {st} ({dt:.2f}s)")
        if st == "SAT":
            out_q.put((f"W0_R5_nw{nw}_K6_e11free", res))
    # Also test R_6 ((x^2+x+1)^2, 4 bits) at K=6 and R_7 (x^3+x+1, 3 bits) at K=5!
    for name, poly, deg, nw, K in [
        ("R6_nw4_K6", 0b10101, 4, 4, 6), ("R6_nw5_K6", 0b10101, 4, 5, 6),
        ("R7_nw3_K5", 0b1011,  3, 3, 5), ("R7_nw4_K5", 0b1011,  3, 4, 5),
    ]:
        st, dt, res = solve_factor_tv(name, poly, deg, nw, K, "e11_free", 300.0)
        log(f"[W0] {name} -> {st} ({dt:.2f}s)")
        if st == "SAT":
            out_q.put((f"W0_{name}", res))
    def rem_poly(v, p=POLY):
        while v.bit_length() >= p.bit_length():
            v ^= p << (v.bit_length() - p.bit_length())
        return v
    COLS_65 = [(e, j, rem_poly(1 << (e + j)), 1 << j) for e in range(11) for j in range(min(10, 11 - e))]
    COLS_55 = [c for c in COLS_65 if c[0] >= 1]
    PARTIAL = [
        (292, 731), (1462, 1901), (1170, 2779), (682, 819), (682, 204),
        (1228, 24917), (1638, 25258), (924, 594), (346, 396), (198, 262441),
        (726, 655459), (396, 1835173), (330, 918296),
    ]

    def run_lns(unfreeze_set, timeout_s):
        def _w(q):
            t0 = time.time()
            K = 13
            vid = [0]
            def nv(): vid[0] += 1; return vid[0]
            s = pycryptosat.Solver(threads=1)
            def add_and(a, b, o):
                s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([-a, -b, o])
            def add_xor(lits, rhs=False):
                if not lits:
                    if rhs: s.add_clause([1]); s.add_clause([-1])
                    return
                s.add_xor_clause(lits, bool(rhs))
            mask = [[nv() for _ in range(11)] for _ in range(K)]
            op_x = [[nv() for _ in range(10)] for _ in range(K)]
            op_g = [[nv() for _ in range(t)] for t in range(K)]
            out_x = [[nv() for _ in range(10)] for _ in range(10)]
            out_g = [[nv() for _ in range(K)] for _ in range(10)]
            for t in range(K):
                pm, pop = PARTIAL[t]
                if t not in unfreeze_set:
                    for e in range(11):
                        if e != 4:
                            s.add_clause([mask[t][e] if ((pm >> e) & 1) else -mask[t][e]])
                    for i in range(10):
                        s.add_clause([op_x[t][i] if ((pop >> i) & 1) else -op_x[t][i]])
                    for j in range(t):
                        s.add_clause([op_g[t][j] if ((pop >> (10 + j)) & 1) else -op_g[t][j]])
            for e, j, x10, y10 in COLS_65:
                gv = []
                for t in range(K):
                    lv, g = nv(), nv()
                    lt = [op_x[t][i] for i in range(10) if (x10 >> i) & 1]
                    for k in range(t):
                        p = nv(); add_and(op_g[t][k], gv[k], p); lt.append(p)
                    add_xor(lt + [lv], False)
                    add_and(mask[t][e], lv, g)
                    gv.append(g)
                for i in range(10):
                    yt = [out_x[i][k] for k in range(10) if (x10 >> k) & 1]
                    for t in range(K):
                        p = nv(); add_and(out_g[i][t], gv[t], p); yt.append(p)
                    add_xor(yt, bool((y10 >> i) & 1))
            sat, sol = s.solve()
            dt = time.time() - t0
            if sat:
                gates = [(sum((1 << e) for e in range(11) if sol[mask[t][e]]),
                          sum((1 << i) for i in range(10) if sol[op_x[t][i]]) | sum((1 << (10 + k)) for k in range(t) if sol[op_g[t][k]]))
                         for t in range(K)]
                outs = [sum((1 << k) for k in range(10) if sol[out_x[i][k]]) | sum((1 << (10 + t)) for t in range(K) if sol[out_g[i][t]]) for i in range(10)]
                q.put(("SAT", dt, {"gates": gates, "outs": outs}))
            else:
                q.put(("UNSAT", dt, None))
        q = mp.Queue(); p = mp.Process(target=_w, args=(q,))
        p.start(); p.join(timeout_s)
        if p.is_alive(): p.terminate(); p.join(); return "TOUT", timeout_s, None
        return q.get()

    # 1. All 78 2-gate LNS pairs (60s each -> fast UNSAT on most!)
    nu = nt = 0
    for a, b in itertools.combinations(range(13), 2):
        st, dt, res = run_lns({a, b}, 60.0)
        if st == "SAT":
            log(f"[W0] *** 07b_InvNorm 13-CCX LNS-2 JACKPOT!! ({a},{b}) in {dt:.2f}s ***")
            out_q.put(("W0_INVNORM_LNS2", res))
            return
        elif st == "UNSAT": nu += 1
        else: nt += 1
    log(f"[W0] All 78 LNS-2 pairs done: UNSAT={nu}, TOUT={nt}")

    # 2. All 56 3-gate LNS triples in gates 5..12 (120s each)
    nu = nt = 0
    for a, b, c in itertools.combinations(range(5, 13), 3):
        st, dt, res = run_lns({a, b, c}, 120.0)
        if st == "SAT":
            log(f"[W0] *** 07b_InvNorm 13-CCX LNS-3 JACKPOT!! ({a},{b},{c}) in {dt:.2f}s ***")
            out_q.put(("W0_INVNORM_LNS3", res))
            return
        elif st == "UNSAT": nu += 1
        else: nt += 1
        if (nu + nt) % 10 == 0:
            log(f"[W0] LNS-3 progress {nu+nt}/56: UNSAT={nu}, TOUT={nt}")
    log(f"[W0] LNS-3 done: UNSAT={nu}, TOUT={nt}")

    # 3. Direct 13-CCX Orthogonal Transvections (threads=1, 7200s each!)
    for label, free_only in [("TV13_7Dfree", True), ("TV13_arbMask", False)]:
        def _wt(q):
            t0 = time.time()
            K, nw = 13, 10
            vid = [0]
            def nv(): vid[0] += 1; return vid[0]
            s = pycryptosat.Solver(threads=1)
            def add_and(a, b, o):
                s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([-a, -b, o])
            mask = [[nv() for _ in range(10)] for _ in range(K)]
            if free_only:
                mc = [[nv() for _ in range(7)] for _ in range(K)]
                for t in range(K):
                    for e in range(1, 11):
                        ts = [mc[t][b] for b in range(7) if (FREE_BASIS_11[b] >> e) & 1]
                        s.add_xor_clause(ts + [mask[t][e - 1]], False)
            u = [[nv() for _ in range(nw)] for _ in range(K)]
            w = [[nv() for _ in range(nw)] for _ in range(K)]
            for t in range(K):
                ps = []
                for i in range(nw):
                    p = nv(); add_and(u[t][i], w[t][i], p); ps.append(p)
                s.add_xor_clause(ps, False)
            for e, j, x10, y10 in COLS_55:
                v = [nv() for _ in range(nw)]
                for i in range(nw):
                    s.add_clause([v[i] if ((x10 >> i) & 1) else -v[i]])
                for t in range(K):
                    dots = []
                    for i in range(nw):
                        p = nv(); add_and(w[t][i], v[i], p); dots.append(p)
                    dot = nv(); s.add_xor_clause(dots + [dot], False)
                    fire = nv(); add_and(mask[t][e - 1], dot, fire)
                    vn = [nv() for _ in range(nw)]
                    for i in range(nw):
                        du = nv(); add_and(fire, u[t][i], du)
                        s.add_xor_clause([v[i], du, vn[i]], False)
                    v = vn
                for i in range(nw):
                    s.add_clause([v[i] if ((y10 >> i) & 1) else -v[i]])
            sat, sol = s.solve()
            dt = time.time() - t0
            if sat:
                tvs = [(sum((1 << e) for e in range(1, 11) if sol[mask[t][e - 1]]),
                        sum((1 << i) for i in range(nw) if sol[u[t][i]]),
                        sum((1 << i) for i in range(nw) if sol[w[t][i]])) for t in range(K)]
                q.put(("SAT", dt, tvs))
            else:
                q.put(("UNSAT", dt, None))
        q = mp.Queue(); p = mp.Process(target=_wt, args=(q,))
        p.start(); p.join(7200.0)
        if p.is_alive(): p.terminate(); p.join(); log(f"[W0] {label} TOUT 7200s")
        else:
            st, dt, res = q.get()
            log(f"[W0] {label}: {st} ({dt:.2f}s)")
            if st == "SAT":
                out_q.put((f"W0_{label}", res))
                return
    out_q.put(("W0_DONE", None))

# =============================================================================
# WORKER 1: PHASER C [10909..11010) (8->7 CCX = -1.00 TE!) ON EXACT 205 ROWS
# =============================================================================
def worker_1_phaser_c(phc_rows, out_q):
    log(f"[W1] Starting Phaser C (205 rows, 8->7 CCX) on pycryptosat(threads=1)...")
    ys = [[], [], [], [], []]
    for u, v, q25, q2, q6, q10, q14, q35 in phc_rows:
        y0 = 1 ^ q2 ^ (v & (q2 ^ q25))
        q18 = (u ^ v) & (q2 ^ q10)
        q19 = u & (q25 ^ q6)
        q18 ^= q19
        q19 ^= v & (q18 ^ q6 ^ q10)
        y1 = 1 ^ q19 ^ q6
        y2 = 1 ^ q18 ^ q19 ^ q10
        q19b = v & (q2 ^ q35)
        q18b = (u ^ v) & (q19b ^ q10 ^ q35)
        q19b ^= u & (q6 ^ q14)
        q19b ^= v & (q18b ^ q19b ^ q2 ^ q14)
        y3 = 1 ^ q19b ^ q14
        y4 = 1 ^ q18b ^ q19b ^ q35
        ys[0].append(y0); ys[1].append(y1); ys[2].append(y2); ys[3].append(y3); ys[4].append(y4)

    # Bit layout: 0=const, 1=u, 2=v, 3=q25, 4=q2, 5=q6, 6=q10, 7=q14, 8=q35
    g0 = (1 << 2, (1 << 3) | (1 << 4))               # v & (q25 ^ q2)
    g1 = ((1 << 1) | (1 << 2), (1 << 4) | (1 << 6))  # (u^v) & (q2 ^ q10)
    g2 = (1 << 1, (1 << 3) | (1 << 5))               # u & (q25 ^ q6)

    # 1. Try fixing g0 (since y0 = 1^q2^g0!) -> 6 remaining gates (fast!)
    st, res = cms_cegar_synth("PhC_205_fix_g0_K7", phc_rows, ys, 7, fixed_gates=[g0], max_sec=3600.0, init_rows=48)
    if st == "SAT":
        out_q.put(("W1_PHC_K7_G0", res)); return

    # 2. Try fixing g0, g1, g2 (keep first 3 gates, compress last 5->4!)
    st, res = cms_cegar_synth("PhC_205_fix_g012_K7", phc_rows, ys, 7, fixed_gates=[g0, g1, g2], max_sec=1800.0, init_rows=48)
    if st == "SAT":
        out_q.put(("W1_PHC_K7_G012", res)); return

    # 3. Try completely free K=7!
    st, res = cms_cegar_synth("PhC_205_free_K7", phc_rows, ys, 7, fixed_gates=[], max_sec=14400.0, init_rows=44)
    if st == "SAT":
        out_q.put(("W1_PHC_K7_FREE", res)); return
    out_q.put(("W1_DONE", None))

# =============================================================================
# WORKER 2: ALL hext==0 FORWARD REACHABILITY WINDOWS (-1.00 TE EACH!)
# =============================================================================
def worker_2_fwd_hext0(fwd_specs, out_q):
    log("[W2] Starting hext==0 Forward Reachability windows on pycryptosat(threads=1)...")
    order = [
        ("ho1_6878_6949_4to3", 2400.0),
        ("ho1_6890_6942_4to3", 2400.0),
        ("uisqrt_904_971_5to4", 3600.0),
        ("uisqrt_904_1006_6to5", 3600.0),
        ("uisqrt_943_1054_6to5", 3600.0),
        ("uisqrt_897_1074_9to8", 7200.0),
    ]
    for name, tmax in order:
        sp = fwd_specs[name]
        ys = [col for _, col in sp["nl_outs"]]
        K = sp["wlen"] - 1
        st, res = cms_cegar_synth(name, sp["rows"], ys, K, fixed_gates=[], max_sec=tmax, init_rows=min(len(sp["rows"]), 48))
        if st == "SAT":
            res["R_W"] = sp["R_W"]
            res["nl_qs"] = [q for q, _ in sp["nl_outs"]]
            res["a"] = sp["a"]; res["b"] = sp["b"]
            out_q.put((f"W2_{name}", res))
    out_q.put(("W2_DONE", None))

# =============================================================================
# WORKER 3: 05b_InvHO1 PHASE BLOCKS (b1380/b1354/b1315/b1262) WITH SYMMETRY BREAKING
# =============================================================================
def worker_3_invho1_phase(out_q):
    log("[W3] Starting 05b_InvHO1 phase blocks (b1380/b1354/b1315/b1262) on pycryptosat(threads=1)...")
    def solve_phase(bname, data_qs, rows, n_ccx, n_ccz, max_sec):
        t0 = time.time()
        m = len(data_qs)
        N = len(rows)
        W = m + n_ccx
        row_x = [[(p >> i) & 1 for i in range(m)] for p, _ in rows]
        row_p = [ph for _, ph in rows]

        def _w(q):
            nxt = [1]
            def nv(): v = nxt[0]; nxt[0] += 1; return v
            s = pycryptosat.Solver(threads=1)
            def add_and(o, a, b):
                s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([o, -a, -b])
            def add_xor(lits, rhs=False):
                s.add_xor_clause(lits, bool(rhs))

            cL_all, cR_all = [], []
            row_t = [[nv() for _ in range(n_ccx)] for _ in range(N)]
            for g in range(n_ccx):
                cL = [nv() for _ in range(1 + m + g)]
                cR = [nv() for _ in range(1 + m + g)]
                s.add_clause(cL[1:]); s.add_clause(cR[1:])
                cL_all.append(cL); cR_all.append(cR)
                for r in range(N):
                    lv, rv = nv(), nv()
                    lt, rt = [lv, cL[0]], [rv, cR[0]]
                    for i in range(m):
                        if row_x[r][i]: lt.append(cL[1 + i]); rt.append(cR[1 + i])
                    for k in range(g):
                        pL = nv(); add_and(pL, cL[1 + m + k], row_t[r][k]); lt.append(pL)
                        pR = nv(); add_and(pR, cR[1 + m + k], row_t[r][k]); rt.append(pR)
                    add_xor(lt, False); add_xor(rt, False)
                    add_and(row_t[r][g], lv, rv)

            cA_all, cB_all, cC_all = [], [], []
            row_u = [[nv() for _ in range(n_ccz)] for _ in range(N)]
            for h in range(n_ccz):
                cA = [nv() for _ in range(1 + W)]
                cB = [nv() for _ in range(1 + W)]
                cC = [nv() for _ in range(1 + W)]
                s.add_clause(cA[1:]); s.add_clause(cB[1:]); s.add_clause(cC[1:])
                cA_all.append(cA); cB_all.append(cB); cC_all.append(cC)
                for r in range(N):
                    av, bv, cv = nv(), nv(), nv()
                    at, bt, ct = [av, cA[0]], [bv, cB[0]], [cv, cC[0]]
                    for i in range(m):
                        if row_x[r][i]: at.append(cA[1 + i]); bt.append(cB[1 + i]); ct.append(cC[1 + i])
                    for k in range(n_ccx):
                        pA = nv(); add_and(pA, cA[1 + m + k], row_t[r][k]); at.append(pA)
                        pB = nv(); add_and(pB, cB[1 + m + k], row_t[r][k]); bt.append(pB)
                        pC = nv(); add_and(pC, cC[1 + m + k], row_t[r][k]); ct.append(pC)
                    add_xor(at, False); add_xor(bt, False); add_xor(ct, False)
                    ab = nv(); add_and(ab, av, bv)
                    add_and(row_u[r][h], ab, cv)

            q0 = nv()
            q1 = [nv() for _ in range(W)]
            q2 = {(i, j): nv() for i in range(W) for j in range(i + 1, W)}
            for r in range(N):
                terms = [q0]
                for i in range(m):
                    if row_x[r][i]: terms.append(q1[i])
                for k in range(n_ccx):
                    p1 = nv(); add_and(p1, q1[m + k], row_t[r][k]); terms.append(p1)
                for i in range(m):
                    if not row_x[r][i]: continue
                    for j in range(i + 1, m):
                        if row_x[r][j]: terms.append(q2[(i, j)])
                for i in range(m):
                    if not row_x[r][i]: continue
                    for k in range(n_ccx):
                        pxt = nv(); add_and(pxt, q2[(i, m + k)], row_t[r][k]); terms.append(pxt)
                for a in range(n_ccx):
                    for b in range(a + 1, n_ccx):
                        tab = nv(); add_and(tab, row_t[r][a], row_t[r][b])
                        ptab = nv(); add_and(ptab, q2[(m + a, m + b)], tab); terms.append(ptab)
                for h in range(n_ccz):
                    terms.append(row_u[r][h])
                add_xor(terms, bool(row_p[r]))

            sat, sol = s.solve()
            if not sat:
                q.put(("UNSAT", None)); return
            def val(v): return 1 if sol[v] else 0
            dec = {
                "bname": bname, "n_ccx": n_ccx, "n_ccz": n_ccz, "data_qs": data_qs,
                "ccx": [([val(v) for v in cL_all[g]], [val(v) for v in cR_all[g]]) for g in range(n_ccx)],
                "ccz": [([val(v) for v in cA_all[h]], [val(v) for v in cB_all[h]], [val(v) for v in cC_all[h]]) for h in range(n_ccz)],
                "q0": val(q0), "q1": [val(v) for v in q1],
                "q2": [[i, j] for (i, j), v in q2.items() if val(v)],
            }
            # Full replay verification!
            for p_int, ph_exp in rows:
                w = [(p_int >> i) & 1 for i in range(m)]
                for cL, cR in dec["ccx"]:
                    lv, rv = cL[0], cR[0]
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
                assert ph == ph_exp
            q.put(("SAT", dec))

        q = mp.Queue(); p = mp.Process(target=_w, args=(q,))
        p.start(); p.join(max_sec)
        if p.is_alive():
            p.terminate(); p.join()
            return "TOUT", time.time() - t0, None
        st, dec = q.get()
        return st, time.time() - t0, dec

    # Focus on the highest-leverage reductions (-0.50 TE each!):
    #   b1354 (cur=3, 31 half-quad hyperplanes!), b1315 (cur=3, deg<=4!), b1262 (cur=3, deg<=4!), b1380 (cur=4 -> 3!)
    jobs = [
        ("b1354", 1, 1, 1800.0), ("b1354", 2, 0, 1800.0),
        ("b1315", 1, 1, 1800.0), ("b1315", 2, 0, 1800.0),
        ("b1262", 1, 1, 1800.0), ("b1262", 2, 0, 1800.0),
        ("b1380", 2, 1, 3600.0), ("b1380", 3, 0, 3600.0),
    ]
    for bname, nc, nz, tmax in jobs:
        tb = INVHO1_TABLES[bname]
        st, dt, dec = solve_phase(bname, tb["data_qs"], tb["rows"], nc, nz, tmax)
        log(f"[W3] {bname} ({nc} CCX + {nz} CCZ) -> {st} ({dt:.1f}s)")
        if st == "SAT":
            log(f"[W3] *** VERIFIED PHASE HIT {bname} ({nc}+{nz} Toff)!! ***")
            out_q.put((f"W3_{bname}_{nc}_{nz}", dec))
    out_q.put(("W3_DONE", None))

if __name__ == "__main__":
    t_all = time.time()
    phc_rows, fwd_specs = extract_prefix_tables()
    out_q = mp.Queue()
    procs = [
        mp.Process(target=worker_0_invnorm, args=(out_q,)),
        mp.Process(target=worker_1_phaser_c, args=(phc_rows, out_q)),
        mp.Process(target=worker_2_fwd_hext0, args=(fwd_specs, out_q)),
        mp.Process(target=worker_3_invho1_phase, args=(out_q,)),
    ]
    for p in procs:
        p.start()

    results = {}
    done_cnt = 0
    while done_cnt < 4:
        tag, payload = out_q.get()
        if tag.endswith("_DONE"):
            done_cnt += 1
            log(f"[MAIN] {tag} ({done_cnt}/4 workers done, elapsed={time.time()-t_all:.1f}s)")
        else:
            results[tag] = payload
            (OUT / "cms_wave6_hits.json").write_text(json.dumps(results, indent=2))
            log(f"[MAIN] SAVED HIT {tag} to cms_wave6_hits.json! (total hits={len(results)})")

    for p in procs:
        p.join()
    (OUT / "cms_wave6_hits.json").write_text(json.dumps(results, indent=2))
    log(f"ALL 4 WORKERS DONE in {time.time()-t_all:.1f}s! Total verified hits: {len(results)}")
'''

(KDIR / "run_cms_wave6.py").write_text(
    KERNEL_SCRIPT.replace("__PREFIX_B64__", prefix_b64).replace("__TABLES_JSON__", tables_json)
)
(KDIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ccjjllt/qcc-inv-cms-wave6-20261203",
    "title": "qcc-inv-cms-wave6-20261203",
    "code_file": "run_cms_wave6.py",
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
}, indent=2))
print(f"Packed {KDIR / 'run_cms_wave6.py'} ({(KDIR / 'run_cms_wave6.py').stat().st_size} bytes)")

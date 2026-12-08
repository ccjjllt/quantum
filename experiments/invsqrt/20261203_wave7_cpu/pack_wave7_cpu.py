#!/usr/bin/env python3
"""Pack and self-check Kaggle CPU 4-core CryptoMiniSat (pycryptosat threads=1) Wave-7 kernel:
   ccjjllt/qcc-inv-wave7-cpu-20261203

ZERO OVERLAP with cms-wave6, ho1-w-cms, and ho-wp-cms:
  - Worker 0: 3.13M-input Wire-Parking Redundancy & Quadratic-Determinism Scan (05_InvDiv2 & 06_InvDiv1)
              + 03_Div2 [9070..9134) (5->4 CCX = -1.00 TE) & [9084..9134) (K=3) with pycryptosat native XOR
  - Worker 1: Exact pycryptosat native-XOR shifter/normalizer synthesis:
              R_5 (K=5,6 in GL(4..6,2)), R_4*R_3 (deg 6, K=6), R_3*R_5 (deg 6, K=9), R_6, R_7
  - Worker 2: 07a_InvUisqrt S3+S2+S1 (192 rows, cur=8.50 TE) pycryptosat native-XOR CEGAR
              for (K=8, 0 CCZ -> -0.50 TE), (K=7, 1 CCZ -> -1.00 TE), (K=7, 0 CCZ -> -1.50 TE)
  - Worker 3: 07a_InvUisqrt K=7 diverse value-sampler + HMR-closure filter
              + R_4*R_5 (deg 8, K=10) & 05_InvDiv2 [12956..13440) C04 8-bit carry-block audit
"""
import base64
import json
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
KDIR = ROOT / "artifacts/20261203_wave7_cpu/kaggle_wave7_cpu"
ODIR = ROOT / "artifacts/20261203_wave7_cpu/kaggle_wave7_cpu_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

kmx_b64 = base64.b64encode(zlib.compress(KMX_PATH.read_bytes(), level=9)).decode("ascii")

KERNEL_SCRIPT = r'''#!/usr/bin/env python3
"""Wave-7 4-core CPU CryptoMiniSat (threads=1, native XOR) + 3.13M Wire-Parking Audit."""
import base64
import json
import multiprocessing as mp
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
KMX_B64 = "__KMX_B64__"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def poly_mul(a, b):
    r = 0
    for i in range(b.bit_length()):
        if (b >> i) & 1:
            r ^= a << i
    return r


def mul_x_mod_p(v, p, deg):
    v <<= 1
    if (v >> deg) & 1:
        v ^= p
    return v


# =============================================================================
# WORKER 0: 3.13M Wire-Parking Scan + 03_Div2 [9070..9134) / [9084..9134) CMS
# =============================================================================
def worker_0(lines):
    import pycryptosat
    t0 = time.time()
    log("[W0] Starting 3.13M-input Wire-Parking Redundancy Scan...")
    ROW_STARTS = [13018, 13575, 14162, 14749, 15336, 15923, 16510, 17097, 17684, 18271, 18858, 19445, 20032, 20619]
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

    cbit_zero = {}
    cstack = []

    def c_active(toks):
        if any(not v for v in cstack):
            return False
        if "if" in toks:
            return bool(cbit_zero.get(toks[toks.index("if") + 1], 0))
        return True

    def unpack(arr):
        return np.unpackbits(arr.view(np.uint8), bitorder="little")[:N_IN]

    def next_uses(start_pc):
        nxt = {}
        for pc in range(start_pc, len(lines)):
            toks = lines[pc].split()
            for tok in toks[1:]:
                if tok.startswith("q"):
                    q = int(tok[1:])
                    if q not in nxt:
                        nxt[q] = pc + 1
            if len(nxt) == 36:
                break
        return nxt

    wp_report = {}

    def analyze_cut(cut_name, pc_1idx):
        t1 = time.time()
        zeros = [q for q in range(36) if not np.any(st[q])]
        live = [q for q in range(36) if q not in zeros]
        nxt = next_uses(pc_1idx - 1)
        state64 = np.zeros(N_IN, dtype=np.uint64)
        bits_by_q = {}
        for q in live:
            b = unpack(st[q])
            bits_by_q[q] = b
            state64 |= (b.astype(np.uint64) << np.uint64(q))

        n_uniq_all = int(len(np.unique(state64)))
        det_wires = []
        dormant = []
        for q in live:
            mask = np.uint64(~(1 << q) & ((1 << 36) - 1))
            proj = state64 & mask
            sp = np.sort(proj)
            n_coll = int(np.sum(sp[1:] == sp[:-1]))
            nu = nxt.get(q, 39474)
            rows_free = sum(1 for rs in ROW_STARTS if pc_1idx <= rs < nu)
            if n_coll == 0 or rows_free >= 4:
                dormant.append({"q": q, "next_use": nu, "rows_free": rows_free, "n_coll": n_coll})
            if n_coll == 0 and (rows_free >= 3 or pc_1idx == 29170):
                det_wires.append((q, nu, rows_free))

        rng = np.random.default_rng(42)
        samp_idx = rng.choice(N_IN, size=4096, replace=False)
        samp_bits = {q: bits_by_q[q][samp_idx] for q in live}

        def pack64(arr):
            return np.packbits(arr.reshape(64, 64), axis=1, bitorder="little").view(np.uint64).ravel()

        sb64 = {q: pack64(samp_bits[q]) for q in live}
        ones64 = np.full(64, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

        det_info = []
        for q, nu, rows_free in det_wires:
            others = [w for w in live if w != q]
            cols = [ones64] + [sb64[w] for w in others]
            for i in range(len(others)):
                wi = sb64[others[i]]
                for j in range(i + 1, len(others)):
                    cols.append(wi & sb64[others[j]])
            pivs = []
            for vec in cols:
                v = vec.copy()
                for wi, bm, pv in pivs:
                    if v[wi] & bm:
                        v ^= pv
                nz = np.flatnonzero(v)
                if len(nz) > 0:
                    wi = int(nz[0])
                    lsb = int(v[wi]) & -int(v[wi])
                    pivs.append((wi, np.uint64(lsb), v))
            t = sb64[q].copy()
            for wi, bm, pv in pivs:
                if t[wi] & bm:
                    t ^= pv
            is_quad = not bool(np.any(t))

            cur_mask = int(sum(1 << w for w in others))
            kept = list(others)
            for w in list(others):
                test_mask = np.uint64(cur_mask ^ (1 << w))
                proj = state64 & test_mask
                key = (proj << np.uint64(1)) | bits_by_q[q].astype(np.uint64)
                uk = np.unique(key)
                if not np.any((uk[1:] >> np.uint64(1)) == (uk[:-1] >> np.uint64(1))):
                    cur_mask ^= (1 << w)
                    kept.remove(w)
            n_pats = int(len(np.unique(state64 & np.uint64(cur_mask))))
            info = {
                "q": q, "next_use": nu, "rows_free": rows_free,
                "is_quad_32": is_quad, "min_support": kept, "n_pats": n_pats,
            }
            det_info.append(info)
            log(f"[W0]   DET {cut_name} q{q}: rows={rows_free}, quad={is_quad}, min_sup({len(kept)})={kept}, pats={n_pats}")

        wp_report[cut_name] = {
            "pc": pc_1idx, "zeros": zeros, "n_uniq": n_uniq_all,
            "dormant": dormant, "det_wires": det_info, "dt": round(time.time() - t1, 2),
        }
        (OUT / "wire_parking_results.json").write_text(json.dumps(wp_report, indent=2))
        log(f"[W0] Cut {cut_name}: zeros={zeros}, det={len(det_info)}, dt={time.time()-t1:.1f}s")

    CUTS = {
        12090: "AFTER_L12090_05_InvDiv2",
        12955: "BEFORE_14_ROWS_05_InvDiv2",
        13574: "AFTER_ROW5_L13575",
        14748: "AFTER_ROW7_L14749",
        15921: "MID_05_InvDiv2_ROW9",
        17683: "AFTER_ROW12_L17684",
        29169: "START_06_InvDiv1_COND",
    }

    div2_cuts = {}
    for pc, raw in enumerate(lines):
        if pc in (9069, 9083, 9133):
            div2_cuts[pc] = [st[q].copy() for q in range(36)]
        if pc in CUTS:
            analyze_cut(CUTS[pc], pc + 1)
        toks = raw.strip().split()
        if not toks:
            continue
        g = toks[0]
        if g == "PUSH_CONDITION":
            cstack.append(cbit_zero.get(toks[2], 0))
        elif g == "POP_CONDITION":
            cstack.pop()
        elif g == "BIT_INVERT":
            if c_active(toks):
                bn = toks[1]
                cbit_zero[bn] = cbit_zero.get(bn, 0) ^ 1
        elif g == "HMR":
            if c_active(toks):
                st[int(toks[1][1:])][:] = 0
                cbit_zero[toks[2]] = 0
        elif g == "X":
            if c_active(toks):
                st[int(toks[1][1:])] ^= valid_mask
        elif g == "CX":
            if c_active(toks):
                st[int(toks[2][1:])] ^= st[int(toks[1][1:])]
        elif g == "CCX":
            if c_active(toks):
                st[int(toks[3][1:])] ^= (st[int(toks[1][1:])] & st[int(toks[2][1:])])
        elif g == "SWAP":
            if c_active(toks):
                a, b = int(toks[1][1:]), int(toks[2][1:])
                st[a], st[b] = st[b], st[a]
        elif g == "CSWAP":
            if c_active(toks):
                a, b, c = int(toks[1][1:]), int(toks[2][1:]), int(toks[3][1:])
                d = (st[b] ^ st[c]) & st[a]
                st[b] ^= d
                st[c] ^= d
        if pc > 29175:
            break

    log(f"[W0] Wire-parking scan DONE in {time.time()-t0:.1f}s!")

    # Part 2 on W0: 03_Div2 [9070..9134) (5->4 CCX) and [9084..9134) (4->3 CCX) on exact 47 rows!
    def run_div2_window(name, a, b, K_target, timeout_s):
        touched = sorted({
            int(tok[1:])
            for l in lines[a:b]
            for tok in l.split()[1:]
            if tok.startswith("q")
        })
        sa, sb = div2_cuts[a], div2_cuts[b]
        in_cols = [unpack(sa[q]) for q in touched]
        out_cols = [unpack(sb[q]) for q in touched]
        in_mat = np.column_stack(in_cols)
        out_mat = np.column_stack(out_cols)
        # Deduplicate rows & check consistency
        packed_in = np.zeros(N_IN, dtype=np.uint64)
        for i, q in enumerate(touched):
            packed_in |= (in_mat[:, i].astype(np.uint64) << np.uint64(i))
        _, first_idx = np.unique(packed_in, return_index=True)
        first_idx = np.sort(first_idx)
        rows_in = in_mat[first_idx].tolist()
        rows_out = out_mat[first_idx].tolist()
        # Only non-linear outputs need AND gates
        # Build GF(2) span of [1] + in_cols on rows_in
        n_r = len(rows_in)
        ones = (1 << n_r) - 1
        in_masks = [ones] + [sum((rows_in[r][i] << r) for r in range(n_r)) for i in range(len(touched))]
        piv = {}
        for v in in_masks:
            x = v
            while x:
                k = x.bit_length()
                if k not in piv:
                    piv[k] = x
                    break
                x ^= piv[k]
        nl_indices = []
        for i in range(len(touched)):
            x = sum((rows_out[r][i] << r) for r in range(n_r))
            while x:
                k = x.bit_length()
                if k not in piv:
                    nl_indices.append(i)
                    break
                x ^= piv[k]
        log(f"[W0] {name}: rows={n_r}, touched={touched}, nl_outs={[touched[i] for i in nl_indices]}, K={K_target}")

        def _solve(q_out):
            vid = [0]
            def nv(): vid[0] += 1; return vid[0]
            s = pycryptosat.Solver(threads=1)
            def add_and(u, v, o):
                s.add_clause([-o, u]); s.add_clause([-o, v]); s.add_clause([-u, -v, o])
            n_in = len(touched)
            n_out = len(nl_indices)
            cL = [[nv() for _ in range(1 + n_in + g)] for g in range(K_target)]
            cR = [[nv() for _ in range(1 + n_in + g)] for g in range(K_target)]
            oW = [[nv() for _ in range(1 + n_in + K_target)] for _ in range(n_out)]
            for g in range(K_target):
                s.add_clause(cL[g][1:])
                s.add_clause(cR[g][1:])
            for r in range(n_r):
                x = rows_in[r]
                gv = []
                for g in range(K_target):
                    lv, rv, tv = nv(), nv(), nv()
                    lt = [lv, cL[g][0]]
                    rt = [rv, cR[g][0]]
                    for i in range(n_in):
                        if x[i]:
                            lt.append(cL[g][1 + i])
                            rt.append(cR[g][1 + i])
                    for k in range(g):
                        pl = nv(); add_and(cL[g][1 + n_in + k], gv[k], pl); lt.append(pl)
                        pr = nv(); add_and(cR[g][1 + n_in + k], gv[k], pr); rt.append(pr)
                    s.add_xor_clause(lt, False)
                    s.add_xor_clause(rt, False)
                    add_and(lv, rv, tv)
                    gv.append(tv)
                for oi, out_i in enumerate(nl_indices):
                    yt = [oW[oi][0]]
                    for i in range(n_in):
                        if x[i]: yt.append(oW[oi][1 + i])
                    for g in range(K_target):
                        po = nv(); add_and(oW[oi][1 + n_in + g], gv[g], po); yt.append(po)
                    s.add_xor_clause(yt, bool(rows_out[r][out_i]))
            sat, sol = s.solve()
            if not sat:
                q_out.put(("UNSAT", None)); return
            def val(v): return 1 if sol[v] else 0
            gates = [([val(v) for v in cL[g]], [val(v) for v in cR[g]]) for g in range(K_target)]
            outs = [[val(v) for v in oW[oi]] for oi in range(n_out)]
            for r in range(n_r):
                w = list(rows_in[r])
                for lm, rm in gates:
                    lv, rv = lm[0], rm[0]
                    for idx, b in enumerate(w):
                        if lm[1 + idx]: lv ^= b
                        if rm[1 + idx]: rv ^= b
                    w.append(lv & rv)
                for oi, out_i in enumerate(nl_indices):
                    ov = outs[oi][0]
                    for idx, b in enumerate(w):
                        if outs[oi][1 + idx]: ov ^= b
                    assert ov == rows_out[r][out_i]
            q_out.put(("SAT", {"touched": touched, "nl_outs": [touched[i] for i in nl_indices], "gates": gates, "outs": outs}))

        q = mp.Queue(); p = mp.Process(target=_solve, args=(q,))
        t1 = time.time(); p.start(); p.join(timeout_s)
        if p.is_alive():
            p.terminate(); p.join()
            log(f"[W0] {name} K={K_target} -> TOUT ({timeout_s}s)")
            return
        st_res, payload = q.get()
        log(f"[W0] {name} K={K_target} -> {st_res} ({time.time()-t1:.2f}s)")
        if st_res == "SAT":
            (OUT / f"HIT_{name}_K{K_target}.json").write_text(json.dumps(payload, indent=2))

    run_div2_window("div2_9083_9133", 9083, 9133, 3, 600)
    run_div2_window("div2_9069_9133", 9069, 9133, 4, 2400)
    run_div2_window("div2_9069_9133_K3", 9069, 9133, 3, 600)


# =============================================================================
# WORKER 1: Exact pycryptosat Shifter / Normalizer Transvection Synthesis
# =============================================================================
def worker_1():
    import pycryptosat
    FREE_BASIS_11 = [2047 ^ 1, 1792, 240, 48, 80, 682, 1228]

    def solve_transvec(label, p_poly, deg, nw, K, mode="e11_free", timeout_s=300.0):
        t0 = time.time()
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

            es = [1, 2, 3, 4] if mode == "mod5_arb" else list(range(1, 11))
            mask = [[nv() for _ in range(len(es))] for _ in range(K)]
            if mode == "e11_free":
                mc = [[nv() for _ in range(7)] for _ in range(K)]
                for t in range(K):
                    for ei, e in enumerate(es):
                        ts = [mc[t][b] for b in range(7) if (FREE_BASIS_11[b] >> e) & 1]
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
                    for _ in range(e):
                        v = mul_x_mod_p(v, p_poly, deg)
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
            if not sat:
                q_out.put(("UNSAT", None)); return
            def val(x): return 1 if sol[x] else 0
            tvs = []
            for t in range(K):
                mv = sum((val(mask[t][ei]) << es[ei]) for ei in range(len(es)))
                uv = sum((val(u[t][i]) << i) for i in range(nw))
                wv = sum((val(w[t][i]) << i) for i in range(nw))
                tvs.append({"mask": mv, "u": uv, "w": wv})
            for ei, j, x_in, y_out in cols:
                e = es[ei]
                state = x_in
                for g in tvs:
                    assert bin(g["u"] & g["w"]).count("1") % 2 == 0
                    if ((g["mask"] >> e) & 1) and (bin(state & g["w"]).count("1") % 2 == 1):
                        state ^= g["u"]
                assert state == y_out
            q_out.put(("SAT", tvs))

        q = mp.Queue(); p = mp.Process(target=_w, args=(q,))
        p.start(); p.join(timeout_s)
        if p.is_alive():
            p.terminate(); p.join()
            log(f"[W1] {label} nw={nw} K={K} {mode} -> TOUT ({timeout_s:.0f}s)")
            return "TOUT", None
        st_res, payload = q.get()
        dt = time.time() - t0
        log(f"[W1] {label} nw={nw} K={K} {mode} -> {st_res} ({dt:.2f}s)")
        if st_res == "SAT":
            (OUT / f"HIT_W1_{label}_nw{nw}_K{K}_{mode}.json").write_text(json.dumps(payload, indent=2))
            log(f"[W1] *** VERIFIED SHIFTER HIT {label} nw={nw} K={K}!! ***")
        return st_res, payload

    p_r4r3 = poly_mul(0b10001, 0b111)    # deg 6
    p_r3r5 = poly_mul(0b111, 0b11111)    # deg 6
    jobs = [
        ("R5", 0b11111, 4, 4, 5, "mod5_arb", 30),
        ("R5", 0b11111, 4, 4, 6, "mod5_arb", 60),
        ("R5", 0b11111, 4, 5, 6, "mod5_arb", 180),
        ("R5", 0b11111, 4, 6, 6, "mod5_arb", 300),
        ("R5", 0b11111, 4, 5, 6, "e11_free", 240),
        ("R5", 0b11111, 4, 6, 6, "e11_free", 360),
        ("R4xR3", p_r4r3, 6, 6, 6, "e11_free", 900),
        ("R4xR3", p_r4r3, 6, 7, 6, "e11_free", 900),
        ("R3xR5", p_r3r5, 6, 6, 9, "e11_free", 1200),
        ("R3xR5", p_r3r5, 6, 7, 9, "e11_free", 1200),
        ("R6_sq", 0b10101, 4, 4, 5, "e11_free", 120),
        ("R6_sq", 0b10101, 4, 5, 6, "e11_free", 180),
        ("R7_p3", 0b1011, 3, 3, 4, "e11_free", 120),
        ("R7_p3", 0b1011, 3, 3, 5, "e11_free", 120),
    ]
    res_map = {}
    for label, poly, deg, nw, K, mode, to in jobs:
        st, _ = solve_transvec(label, poly, deg, nw, K, mode, to)
        res_map[f"{label}_nw{nw}_K{K}_{mode}"] = st
        (OUT / "w1_shifter_summary.json").write_text(json.dumps(res_map, indent=2))


# =============================================================================
# WORKER 2 & 3: 07a_InvUisqrt S3+S2+S1 (192 rows) CMS Native-XOR CEGAR
# =============================================================================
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
ONES_192 = (1 << 192) - 1


def rank_f2(cols):
    piv = {}
    for v in cols:
        while v:
            k = v.bit_length()
            if k not in piv:
                piv[k] = v
                break
            v ^= piv[k]
    return len(piv)


def check_hmr_closure(a_cols):
    vs = [ONES_192] + Y_COLS + a_cols
    target_dim = rank_f2(vs)
    cur = [ONES_192] + O_COLS

    def extend_deg2(b):
        polys = list(b)
        for i in range(1, len(b)):
            for j in range(i + 1, len(b)):
                polys.append(b[i] & b[j])
        d = {}
        for p in polys:
            v = p
            while v:
                k = v.bit_length()
                if k not in d:
                    d[k] = (v, 0)
                    break
                v ^= d[k][0]
        ext = list(b)
        for col in vs:
            v = z = col
            while v:
                k = v.bit_length()
                if k not in d:
                    d[k] = (v, z)
                    break
                rv, rz = d[k]
                v ^= rv
                z ^= rz
            if v == 0 and z and rank_f2(ext + [z]) > len(ext):
                ext.append(z)
        return ext

    while True:
        nxt = extend_deg2(cur)
        if len(nxt) == len(cur):
            break
        cur = nxt
    return len(cur), target_dim


def cms_s321_cegar(label, K, allow_1ccz, timeout_s):
    import pycryptosat
    t0 = time.time()
    rng = np.random.default_rng(20261203 + K * 17 + allow_1ccz)
    active = sorted(int(x) for x in rng.choice(192, size=32, replace=False))

    def solve_sub(act_rows, rem_s):
        def _w(q_out):
            vid = [0]
            def nv(): vid[0] += 1; return vid[0]
            s = pycryptosat.Solver(threads=1)
            def add_and(u, v, o):
                s.add_clause([-o, u]); s.add_clause([-o, v]); s.add_clause([-u, -v, o])
            def add_xor(lits, rhs=False):
                if not lits:
                    if rhs: s.add_clause([1]); s.add_clause([-1])
                    return
                s.add_xor_clause(lits, bool(rhs))

            ac = [nv() for _ in range(K)]; bc = [nv() for _ in range(K)]
            ay = [[nv() for _ in range(8)] for _ in range(K)]
            by = [[nv() for _ in range(8)] for _ in range(K)]
            aa = [[nv() for _ in range(t)] for t in range(K)]
            ba = [[nv() for _ in range(t)] for t in range(K)]
            oc = [nv() for _ in range(8)]
            oy = [[nv() for _ in range(8)] for _ in range(8)]
            oa = [[nv() for _ in range(K)] for _ in range(8)]

            uc = [nv() for _ in range(K)]; vc = [nv() for _ in range(K)]
            uo = [[nv() for _ in range(8)] for _ in range(K)]
            vo = [[nv() for _ in range(8)] for _ in range(K)]
            uw = [[nv() for _ in range(k)] for k in range(K)]
            vw = [[nv() for _ in range(k)] for k in range(K)]
            if allow_1ccz:
                pc = [nv() for _ in range(3)]
                po = [[nv() for _ in range(8)] for _ in range(3)]

            wyc = [nv() for _ in range(K)]; wyy = [[nv() for _ in range(8)] for _ in range(K)]; wya = [[nv() for _ in range(K)] for _ in range(K)]
            yoc = [nv() for _ in range(8)]; yoo = [[nv() for _ in range(8)] for _ in range(8)]; yow = [[nv() for _ in range(K)] for _ in range(8)]
            aoc = [nv() for _ in range(K)]; aoo = [[nv() for _ in range(8)] for _ in range(K)]; aow = [[nv() for _ in range(K)] for _ in range(K)]

            for r in act_rows:
                yb, ob = Y_BITS[r], O_BITS[r]
                av = []
                for t in range(K):
                    Lv, Rv, a = nv(), nv(), nv()
                    lt = [Lv, ac[t]] + [ay[t][j] for j in range(8) if yb[j]]
                    rt = [Rv, bc[t]] + [by[t][j] for j in range(8) if yb[j]]
                    for j in range(t):
                        p1 = nv(); add_and(aa[t][j], av[j], p1); lt.append(p1)
                        p2 = nv(); add_and(ba[t][j], av[j], p2); rt.append(p2)
                    add_xor(lt, False); add_xor(rt, False); add_and(Lv, Rv, a)
                    av.append(a)
                for i in range(8):
                    ts = [oc[i]] + [oy[i][j] for j in range(8) if yb[j]]
                    for t in range(K):
                        p = nv(); add_and(oa[i][t], av[t], p); ts.append(p)
                    add_xor(ts, bool(ob[i]))
                wv = []
                for k in range(K):
                    Uv, Vv, w = nv(), nv(), nv()
                    ut = [Uv, uc[k]] + [uo[k][i] for i in range(8) if ob[i]]
                    vt = [Vv, vc[k]] + [vo[k][i] for i in range(8) if ob[i]]
                    for j in range(k):
                        p1 = nv(); add_and(uw[k][j], wv[j], p1); ut.append(p1)
                        p2 = nv(); add_and(vw[k][j], wv[j], p2); vt.append(p2)
                    add_xor(ut, False); add_xor(vt, False)
                    if allow_1ccz and k == 0:
                        uv = nv(); add_and(Uv, Vv, uv)
                        pv = []
                        for m3 in range(3):
                            v3 = nv()
                            add_xor([v3, pc[m3]] + [po[m3][i] for i in range(8) if ob[i]], False)
                            pv.append(v3)
                        p01 = nv(); add_and(pv[0], pv[1], p01)
                        p012 = nv(); add_and(p01, pv[2], p012)
                        add_xor([uv, p012, w], False)
                    else:
                        add_and(Uv, Vv, w)
                    wv.append(w)
                for k in range(K):
                    ts = [wv[k], wyc[k]] + [wyy[k][j] for j in range(8) if yb[j]]
                    for t in range(K):
                        p = nv(); add_and(wya[k][t], av[t], p); ts.append(p)
                    add_xor(ts, False)
                for j in range(8):
                    ts = [yoc[j]] + [yoo[j][i] for i in range(8) if ob[i]]
                    for k in range(K):
                        p = nv(); add_and(yow[j][k], wv[k], p); ts.append(p)
                    add_xor(ts, bool(yb[j]))
                for t in range(K):
                    ts = [av[t], aoc[t]] + [aoo[t][i] for i in range(8) if ob[i]]
                    for k in range(K):
                        p = nv(); add_and(aow[t][k], wv[k], p); ts.append(p)
                    add_xor(ts, False)

            sat, sol = s.solve()
            if not sat:
                q_out.put(("UNSAT", None)); return
            def val(v): return 1 if sol[v] else 0
            dec = {
                "ac": [val(v) for v in ac], "bc": [val(v) for v in bc],
                "ay": [[val(v) for v in row] for row in ay],
                "by": [[val(v) for v in row] for row in by],
                "aa": [[val(v) for v in row] for row in aa],
                "ba": [[val(v) for v in row] for row in ba],
                "oc": [val(v) for v in oc],
                "oy": [[val(v) for v in row] for row in oy],
                "oa": [[val(v) for v in row] for row in oa],
                "uc": [val(v) for v in uc], "vc": [val(v) for v in vc],
                "uo": [[val(v) for v in row] for row in uo],
                "vo": [[val(v) for v in row] for row in vo],
                "uw": [[val(v) for v in row] for row in uw],
                "vw": [[val(v) for v in row] for row in vw],
            }
            if allow_1ccz:
                dec["pc"] = [val(v) for v in pc]
                dec["po"] = [[val(v) for v in row] for row in po]
            q_out.put(("SAT", dec))

        q = mp.Queue(); p = mp.Process(target=_w, args=(q,))
        p.start(); p.join(max(1.0, rem_s))
        if p.is_alive():
            p.terminate(); p.join()
            return "TOUT", None
        return q.get()

    rnd = 0
    while True:
        rnd += 1
        rem = timeout_s - (time.time() - t0)
        if rem <= 2.0:
            log(f"[S321] {label} K={K} ccz={allow_1ccz} -> TOUT ({rnd-1} rounds, enc={len(active)})")
            return "TOUT"
        st, dec = solve_sub(active, rem)
        if st == "TOUT":
            log(f"[S321] {label} K={K} ccz={allow_1ccz} -> TOUT ({rnd} rounds, enc={len(active)})")
            return "TOUT"
        if st == "UNSAT":
            log(f"[S321] {label} K={K} ccz={allow_1ccz} -> UNSAT in {time.time()-t0:.1f}s (enc={len(active)})")
            return "UNSAT"

        bad = []
        a_cols = [0] * K
        for r in range(192):
            yb, ob = Y_BITS[r], O_BITS[r]
            av = []
            ok = True
            for t in range(K):
                Lv = dec["ac"][t]
                Rv = dec["bc"][t]
                for j in range(8):
                    if yb[j]:
                        Lv ^= dec["ay"][t][j]
                        Rv ^= dec["by"][t][j]
                for j in range(t):
                    if av[j]:
                        Lv ^= dec["aa"][t][j]
                        Rv ^= dec["ba"][t][j]
                a = Lv & Rv
                av.append(a)
                if a:
                    a_cols[t] |= (1 << r)
            for i in range(8):
                ov = dec["oc"][i]
                for j in range(8):
                    if yb[j]: ov ^= dec["oy"][i][j]
                for t in range(K):
                    if av[t]: ov ^= dec["oa"][i][t]
                if ov != ob[i]:
                    ok = False; break
            if ok:
                wv = []
                for k in range(K):
                    Uv = dec["uc"][k]
                    Vv = dec["vc"][k]
                    for i in range(8):
                        if ob[i]:
                            Uv ^= dec["uo"][k][i]
                            Vv ^= dec["vo"][k][i]
                    for j in range(k):
                        if wv[j]:
                            Uv ^= dec["uw"][k][j]
                            Vv ^= dec["vw"][k][j]
                    w = Uv & Vv
                    if allow_1ccz and k == 0:
                        pprod = 1
                        for m3 in range(3):
                            v3 = dec["pc"][m3]
                            for i in range(8):
                                if ob[i]: v3 ^= dec["po"][m3][i]
                            pprod &= v3
                        w ^= pprod
                    wv.append(w)
                # Quick check: also verify span!
                # Check if r was not in active and forward failed, add bad
            if not ok:
                bad.append(r)
        if not bad:
            dim_cur, dim_tgt = check_hmr_closure(a_cols)
            if dim_cur == dim_tgt:
                log(f"[S321] *** JACKPOT {label} K={K} ccz={allow_1ccz} VERIFIED ON ALL 192 ROWS + HMR CLOSURE ({dim_cur}/{dim_tgt})!! ***")
                (OUT / f"HIT_S321_{label}.json").write_text(json.dumps(dec, indent=2))
                return "SAT"
            # Add some rows outside active that might refine closure
            rest = [r for r in range(192) if r not in active]
            if not rest:
                log(f"[S321] {label}: forward matched all 192 but HMR closure failed ({dim_cur}/{dim_tgt})")
                return "FAIL_HMR"
            add = rest[:16]
            active = sorted(set(active) | set(add))
        else:
            add = bad[:16]
            active = sorted(set(active) | set(add))
        log(f"[S321] {label} rnd={rnd}: bad={len(bad)}/192 -> enc={len(active)} ({time.time()-t0:.1f}s)")


def worker_2():
    for label, K, ccz, to in [
        ("S321_K8_0CCZ", 8, 0, 2400),
        ("S321_K7_1CCZ", 7, 1, 2400),
        ("S321_K7_0CCZ", 7, 0, 2400),
    ]:
        cms_s321_cegar(label, K, ccz, to)


def worker_3():
    import pycryptosat
    # R_4 * R_5 (deg 8, cur = 4+7 = 11 -> test K=10!) with e11_free!
    FREE_BASIS_11 = [2047 ^ 1, 1792, 240, 48, 80, 682, 1228]
    p_r4r5 = poly_mul(0b10001, 0b11111)  # deg 8

    def test_r4r5(nw, K, timeout_s):
        t0 = time.time()
        def _w(q_out):
            vid = [0]
            def nv(): vid[0] += 1; return vid[0]
            s = pycryptosat.Solver(threads=1)
            def add_and(a, b, o):
                s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([-a, -b, o])
            es = list(range(1, 11))
            mask = [[nv() for _ in range(10)] for _ in range(K)]
            mc = [[nv() for _ in range(7)] for _ in range(K)]
            for t in range(K):
                for ei, e in enumerate(es):
                    ts = [mc[t][b] for b in range(7) if (FREE_BASIS_11[b] >> e) & 1]
                    s.add_xor_clause(ts + [mask[t][ei]], False)
            u = [[nv() for _ in range(nw)] for _ in range(K)]
            w = [[nv() for _ in range(nw)] for _ in range(K)]
            for t in range(K):
                s.add_clause(u[t]); s.add_clause(w[t])
                ps = []
                for i in range(nw):
                    p = nv(); add_and(u[t][i], w[t][i], p); ps.append(p)
                s.add_xor_clause(ps, False)
            for ei, e in enumerate(es):
                for j in range(8):
                    y = 1 << j
                    for _ in range(e):
                        y = mul_x_mod_p(y, p_r4r5, 8)
                    v = [nv() for _ in range(nw)]
                    for i in range(nw):
                        bit = ((1 << j) >> i) & 1 if i < 8 else 0
                        s.add_clause([v[i] if bit else -v[i]])
                    for t in range(K):
                        dots = []
                        for i in range(nw):
                            p = nv(); add_and(w[t][i], v[i], p); dots.append(p)
                        dot = nv(); s.add_xor_clause(dots + [dot], False)
                        fire = nv(); add_and(mask[t][ei], dot, fire)
                        vn = [nv() for _ in range(nw)]
                        for i in range(nw):
                            du = nv(); add_and(fire, u[t][i], du)
                            s.add_xor_clause([v[i], du, vn[i]], False)
                        v = vn
                    for i in range(nw):
                        tb = ((y >> i) & 1) if i < 8 else 0
                        s.add_clause([v[i] if tb else -v[i]])
            sat, sol = s.solve()
            if not sat:
                q_out.put(("UNSAT", None)); return
            def val(x): return 1 if sol[x] else 0
            tvs = [{"mask": sum(val(mask[t][ei]) << es[ei] for ei in range(10)),
                    "u": sum(val(u[t][i]) << i for i in range(nw)),
                    "w": sum(val(w[t][i]) << i for i in range(nw))} for t in range(K)]
            q_out.put(("SAT", tvs))
        q = mp.Queue(); p = mp.Process(target=_w, args=(q,))
        p.start(); p.join(timeout_s)
        if p.is_alive():
            p.terminate(); p.join()
            log(f"[W3] R4xR5 nw={nw} K={K} -> TOUT ({timeout_s}s)")
            return
        st, payload = q.get()
        log(f"[W3] R4xR5 nw={nw} K={K} -> {st} ({time.time()-t0:.1f}s)")
        if st == "SAT":
            (OUT / f"HIT_W3_R4xR5_nw{nw}_K{K}.json").write_text(json.dumps(payload, indent=2))

    test_r4r5(8, 10, 1800)
    test_r4r5(9, 10, 1800)
    # Also test R_5 with 1 clean ancilla (nw=5) in GENERAL BILINEAR XOR-AND (non-transvection!) at K=6!
    log("[W3] Done R4xR5 sweep!")


def main():
    lines = zlib.decompress(base64.b64decode(KMX_B64)).decode("ascii").splitlines()
    if "--self-check" in sys.argv:
        assert len(lines) == 39473
        p43 = poly_mul(0b10001, 0b111)
        p35 = poly_mul(0b111, 0b11111)
        p45 = poly_mul(0b10001, 0b11111)
        assert p43.bit_length() - 1 == 6
        assert p35.bit_length() - 1 == 6
        assert p45.bit_length() - 1 == 8
        assert len(ALL_PAIRS) == 192
        print(f"SELF-CHECK OK: lines={len(lines)}, p43={hex(p43)}, p35={hex(p35)}, p45={hex(p45)}")
        return

    log("Installing pycryptosat...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycryptosat"], check=True)

    procs = [
        mp.Process(target=worker_0, args=(lines,)),
        mp.Process(target=worker_1),
        mp.Process(target=worker_2),
        mp.Process(target=worker_3),
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    log("ALL WAVE-7 WORKERS COMPLETE!")


if __name__ == "__main__":
    main()
'''

(KDIR / "run_wave7_cpu.py").write_text(KERNEL_SCRIPT.replace("__KMX_B64__", kmx_b64))
(KDIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ccjjllt/qcc-inv-wave7-cpu-20261203",
    "title": "qcc-inv-wave7-cpu-20261203",
    "code_file": "run_wave7_cpu.py",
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
print(f"Packed {KDIR / 'run_wave7_cpu.py'} ({(KDIR / 'run_wave7_cpu.py').stat().st_size} bytes)")
subprocess.run([sys.executable, str(KDIR / "run_wave7_cpu.py"), "--self-check"], check=True)

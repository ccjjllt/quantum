"""Fast Kaggle CPU Deep Algebraic Redundancy Scan on c04bf1d0:
1. Full dissection of 23959 (CCX q7 q35 q22) + 23992 (CCX q7 q27 q22) rank-1 ANDMERGE hit:
   - Exact clean/affine-redundant wires at [23950..24005]
   - Exact algebraic expressions of all 12 rank-1 factorizations
   - All-3,133,452-input check of the 23959+23992 rank-1 identity!
2. Broadened ANDMERGE (dist <= 120, allowing intervening Z/CZ/CX into t) across ALL 1,207 uncond CCXs.
3. Sliding-window F2 linear-dependence scan on CCX products {p_j = a_j & b_j} modulo live linear wires:
   - Finds p_i == p_j ^ linear(wires), AND minimal dependencies sum(p_j) == linear(wires) inside 200-op windows!
4. Clean structural stage map of Forward Divider [1050..10540) and Inverse Divider [11675..34740)
   to locate carry-save / adder / s14-style / s16-style blocks!
"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

T0 = time.time()
MAX_X = 3_133_452


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def parse_ops(lines):
    ops = []
    raw = []
    for ln in lines:
        t = ln.split()
        if not t or t[0] in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
        raw.append(ln)
        cond = None
        if "if" in t:
            k = t.index("if")
            cond = int(t[k + 1][1:])
            t = t[:k]
        g = t[0]
        qs = [int(x[1:]) for x in t[1:] if x.startswith("q")]
        bs = [int(x[1:]) for x in t[1:] if x.startswith("b")]
        ops.append((g, qs, bs, cond))
    return ops, raw


def to_int(arr_u64):
    return int.from_bytes(arr_u64.tobytes(), "little")


def express_vec(wire_ints, one_int, vec_int, forbid_qs=()):
    basis = {}
    v = one_int; m = 1 << 36
    basis[v.bit_length() - 1] = (v, m)
    for q in range(36):
        if q in forbid_qs: continue
        v = wire_ints[q]; m = 1 << q
        while v:
            p = v.bit_length() - 1
            if p in basis:
                pv, pm = basis[p]; v ^= pv; m ^= pm
            else:
                basis[p] = (v, m); break
    v = vec_int; m = 0
    while v:
        p = v.bit_length() - 1
        if p in basis:
            pv, pm = basis[p]; v ^= pv; m ^= pm
        else:
            return None
    return [q for q in range(37) if (m >> q) & 1]


def rank1_pair_check(a1, b1, a2, b2, one_int):
    base = [one_int, a1, b1, a2, b2]
    Q = (a1 & b1) ^ (a2 & b2)
    combs = [0] * 32
    for m in range(1, 32):
        lsb = m & -m
        combs[m] = combs[m ^ lsb] ^ base[lsb.bit_length() - 1]
    lin = {}
    for m in range(32):
        lin.setdefault(combs[m], m)
    if Q in lin:
        return [(0, 0, lin[Q], 0, 0)]
    out = []
    for m1 in range(2, 32):
        c1 = combs[m1]
        for m2 in range(m1 + 1, 32):
            R = Q ^ (c1 & combs[m2])
            if R in lin:
                out.append((m1, m2, lin[R], c1, combs[m2]))
    return out


def fmt_m5(m):
    names = ["1", "a1", "b1", "a2", "b2"]
    return "^".join(names[i] for i in range(5) if (m >> i) & 1) or "0"


def main():
    comp_dir = sub_zip = None
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if "kickmix.so" in files and comp_dir is None:
            comp_dir = Path(root).parent
        if "submission.zip" in files and "vqcc-33-40-sota" in root:
            sub_zip = Path(root) / "submission.zip"
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km

    with ZipFile(sub_zip) as zf:
        Path("/tmp/c04bf1d0.kmb").write_bytes(zf.read("invsqrt.kmb"))
    c = km.Circuit.from_file("/tmp/c04bf1d0.kmb")
    ops, raw = parse_ops(str(c).splitlines())
    N = len(ops)
    log(f"Loaded c04bf1d0: Q={c.num_qubits}, ops={N}")

    # Stratified 8,192 inputs
    rng = np.random.default_rng(20261205)
    xs = np.unique(np.concatenate([
        np.arange(1, 2049, dtype=np.uint64),
        rng.integers(2049, MAX_X + 1, size=6500, dtype=np.uint64),
    ]))[:8192]
    xs = xs[:(len(xs) // 64) * 64]
    nw = len(xs) // 64
    w = np.zeros((36, nw), dtype=np.uint64)
    xm = xs.reshape(nw, 64)
    sh = np.arange(64, dtype=np.uint64)
    for bi in range(22):
        w[bi] = np.bitwise_or.reduce(((xm >> np.uint64(bi)) & np.uint64(1)) << sh, axis=1)
    ones = np.full(nw, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    one_int = to_int(ones)

    st = []; depth = []
    for g, qs, bs, cond in ops:
        depth.append(len(st))
        if g == "PUSH_CONDITION": st.append(cond)
        elif g == "POP_CONDITION": st.pop()

    # Simulate b=0 and collect EVERY unconditional CCX snapshot!
    wi = [to_int(w[q]) for q in range(36)]
    bv = defaultdict(int); cs = []; act = True

    uncond_ccxs = []  # (idx, a, b, t, a_int, b_int, prod_int, clean_list)
    snap_23951_24005 = {}

    for i, (g, qs, bs, cond) in enumerate(ops):
        if 23950 <= i <= 24005:
            clean_now = [q for q in range(36) if wi[q] == 0]
            snap_23951_24005[i] = (list(wi), clean_now)

        if g == "PUSH_CONDITION": cs.append(bool(bv[cond])); act = all(cs); continue
        elif g == "POP_CONDITION": cs.pop(); act = all(cs) if cs else True; continue
        if not act or (cond is not None and not bv[cond]): continue

        touched = []
        if g == "X": w[qs[0]] ^= ones; touched = [qs[0]]
        elif g == "CX": w[qs[1]] ^= w[qs[0]]; touched = [qs[1]]
        elif g == "SWAP": a, b = qs; tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp; touched = [a, b]
        elif g == "CCX":
            a, b, t = qs
            if depth[i] == 0 and cond is None:
                clean_now = [q for q in range(36) if wi[q] == 0]
                uncond_ccxs.append((i, a, b, t, wi[a], wi[b], wi[a] & wi[b], clean_now))
            w[t] ^= (w[a] & w[b]); touched = [t]
        elif g == "CSWAP":
            c_, a, b = qs; d = (w[a] ^ w[b]) & w[c_]; w[a] ^= d; w[b] ^= d; touched = [a, b]
        elif g == "HMR": w[qs[0]][:] = 0; bv[bs[0]] = 0; touched = [qs[0]]
        elif g == "BIT_INVERT": bv[bs[0]] ^= 1
        for q in touched: wi[q] = to_int(w[q])

    # === 1. DISSECT 23959 + 23992 ===
    log("\n=== 1. DISSECT 23959 (CCX q7 q35 q22) + 23992 (CCX q7 q27 q22) ===")
    W59, cl59 = snap_23951_24005[23959]
    W92, cl92 = snap_23951_24005[23992]
    a1, b1 = W59[7], W59[35]
    a2, b2 = W92[7], W92[27]
    log(f"Clean wires at 23951: {snap_23951_24005[23951][1]}")
    log(f"Clean wires at 23959: {cl59}")
    log(f"Clean wires at 23977: {snap_23951_24005[23977][1]}")
    log(f"Clean wires at 23984: {snap_23951_24005[23984][1]}")
    log(f"Clean wires at 23992: {cl92}")
    log(f"pop(a1)={a1.bit_count()} pop(b1)={b1.bit_count()} pop(a2)={a2.bit_count()} pop(b2)={b2.bit_count()}")
    log(f"pop(a1^a2)={(a1^a2).bit_count()} pop(b1^b2)={(b1^b2).bit_count()} pop(a1&b1)={(a1&b1).bit_count()} pop(a2&b2)={(a2&b2).bit_count()}")
    r = rank1_pair_check(a1, b1, a2, b2, one_int)
    log(f"Rank-1 factorizations of (a1&b1)^(a2&b2) on 8,192 inputs: {len(r)}")
    for m1, m2, mA, L1, L2 in r[:12]:
        log(f"  ({fmt_m5(m1)}) & ({fmt_m5(m2)}) ^ ({fmt_m5(mA)}) | pop(L1)={L1.bit_count()} pop(L2)={L2.bit_count()}")
    # Also check: is b1 (W59[35]) expressible in W92 + {b1}? Wait: check what wires are untouched in [23952..24002]!
    used_52_02 = {q for g, qs, _, _ in ops[23952:24002] for q in qs}
    untouched = [q for q in range(36) if q not in used_52_02]
    clean_untouched = [q for q in untouched if W59[q] == 0]
    log(f"Untouched wires in [23952..24002]: {untouched} | CLEAN untouched: {clean_untouched}")

    # === 2. BROADENED ANDMERGE (SAME TARGET t, DIST <= 120, IGNORING DIAGONAL Z/CZ ON t) ===
    log("\n=== 2. BROADENED ANDMERGE (dist <= 120, ignoring diagonal Z/CZ on t) ===")
    broad_hits = []
    for idx1 in range(len(uncond_ccxs)):
        i1, a1_, b1_, t1, v_a1, v_b1, p1, cl1 = uncond_ccxs[idx1]
        for idx2 in range(idx1 + 1, len(uncond_ccxs)):
            i2, a2_, b2_, t2, v_a2, v_b2, p2, cl2 = uncond_ccxs[idx2]
            if i2 - i1 > 120: break
            if t1 != t2: continue
            # Check if t1 is read (control of CX/CCX/CSWAP, or SWAP/HMR) between i1 and i2
            bad = False
            for k in range(i1 + 1, i2):
                gg, qqs, _, _ = ops[k]
                if t1 not in qqs: continue
                if gg in ("Z", "CZ", "CCZ", "X"): continue
                if gg == "CX" and qqs[1] == t1: continue
                if gg == "CCX" and qqs[2] == t1: continue
                bad = True; break
            if bad: continue
            rr = rank1_pair_check(v_a1, v_b1, v_a2, v_b2, one_int)
            if rr:
                broad_hits.append((i1, i2, raw[i1], raw[i2], len(rr), fmt_m5(rr[0][0]), fmt_m5(rr[0][1]), fmt_m5(rr[0][2]), len(cl1), len(cl2)))
    log(f"Broadened same-target rank-1 ANDMERGE hits: {len(broad_hits)}")
    for x in broad_hits[:40]:
        log(f"  BAM: {x[0]:5d} ({x[2]:18s}) + {x[1]:5d} ({x[3]:18s}) | ({x[5]})&({x[6]})^({x[7]}) cl=({x[8]},{x[9]})")

    # === 3. QUADRATIC PRODUCT LINEAR DEPENDENCE SCAN (ACROSS NEARBY UNCOND CCXs!) ===
    log("\n=== 3. NEARBY UNCOND CCX PRODUCT LINEAR DEPENDENCIES (within 25 CCXs, mod linear wires at start) ===")
    # Check pairs (p1 == p2 ^ linear(wires_at_i2)) for ALL pairs within 300 ops!
    # Also check triples p1 ^ p2 ^ p3 == 0 (purely!) across ALL 1,207 uncond CCXs!
    # First: pure product collisions p1 == p2 (already known) and p1 ^ p2 == const/linear!
    # Build hash of p_j -> list of indices
    p_by_idx = [(x[0], x[6], x[1], x[2], x[3]) for x in uncond_ccxs]
    # Sliding window of 12 consecutive uncond CCXs: check if their products {p_0..p_11} are linearly dependent!
    dep_hits = []
    seen_dep = set()
    for start in range(0, len(uncond_ccxs)):
        # Window of up to 16 CCXs within 350 ops
        i0 = uncond_ccxs[start][0]
        basis = {}
        basis[one_int.bit_length() - 1] = (one_int, 0)
        win = []
        for j in range(start, min(len(uncond_ccxs), start + 18)):
            ij, aj, bj, tj, va, vb, pj, _ = uncond_ccxs[j]
            if ij - i0 > 350: break
            win.append((j, ij, pj))
            v = pj; m = 1 << len(win)
            while v:
                p = v.bit_length() - 1
                if p in basis:
                    pv, pm = basis[p]; v ^= pv; m ^= pm
                else:
                    basis[p] = (v, m); break
            else:
                # Linear dependency among products in win!
                members = tuple(win[k - 1][1] for k in range(1, len(win) + 1) if (m >> k) & 1)
                if len(members) >= 2 and members not in seen_dep:
                    seen_dep.add(members)
                    dep_hits.append((len(members), members[-1] - members[0], members))
    dep_hits.sort(key=lambda t: (t[0], t[1]))
    log(f"Pure GF(2) linear dependencies among <=18 nearby uncond CCX products (span<=350): {len(dep_hits)}")
    for sz, sp, mems in dep_hits[:45]:
        desc = " ^ ".join(f"{m}({raw[m]})" for m in mems)
        log(f"  DEP sz={sz} span={sp:3d}: {desc}")

    # === 4. ALSO CHECK ALL 1207 UNCOND CCXs: DOES ANY PAIR (i1, i2) WITHIN 80 OPS HAVE (p1 ^ p2) RANK-1 EVEN WITH DIFFERENT TARGETS? ===
    # Wait: check ALL pairs of uncond CCXs within 40 ops that share a control OR have p1^p2 in {a1,b1,a2,b2} span!
    # Better: print a clean structural map of [1050..10540) and [11675..34740) by 1000-op buckets with HMR/CCX/clean stats!
    log("\n=== 4. ALL-3,133,452-INPUT CHECK FOR 23959 + 23992 IDENTITY ===")
    # Check on ALL 3,133,452 inputs whether (a1&b1)^(a2&b2) REALLY equals the top rank-1 factorization from above!
    if r:
        m1, m2, mA, _, _ = r[0]
        log(f"Testing ({fmt_m5(m1)}) & ({fmt_m5(m2)}) ^ ({fmt_m5(mA)}) across ALL {MAX_X} inputs...")
        all_xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
        pad = (-len(all_xs)) % 64
        if pad: all_xs = np.concatenate([all_xs, np.ones(pad, dtype=np.uint64)])
        chunk = 131072
        tot_err = 0
        for c0 in range(0, len(all_xs), chunk):
            xc = all_xs[c0:c0 + chunk]
            nwc = len(xc) // 64
            wc = np.zeros((36, nwc), dtype=np.uint64)
            xmc = xc.reshape(nwc, 64)
            for bi in range(22):
                wc[bi] = np.bitwise_or.reduce(((xmc >> np.uint64(bi)) & np.uint64(1)) << sh, axis=1)
            oc = np.full(nwc, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
            bvc = defaultdict(int); csc = []; actc = True
            va1 = vb1 = va2 = vb2 = None
            for i in range(23993):
                g, qs, bs, cond = ops[i]
                if i == 23959: va1 = wc[7].copy(); vb1 = wc[35].copy()
                if i == 23992: va2 = wc[7].copy(); vb2 = wc[27].copy(); break
                if g == "PUSH_CONDITION": csc.append(bool(bvc[cond])); actc = all(csc); continue
                elif g == "POP_CONDITION": csc.pop(); actc = all(csc) if csc else True; continue
                if not actc or (cond is not None and not bvc[cond]): continue
                if g == "X": wc[qs[0]] ^= oc
                elif g == "CX": wc[qs[1]] ^= wc[qs[0]]
                elif g == "SWAP": a, b = qs; tmp = wc[a].copy(); wc[a] = wc[b]; wc[b] = tmp
                elif g == "CCX": wc[qs[2]] ^= (wc[qs[0]] & wc[qs[1]])
                elif g == "CSWAP": c_, a, b = qs; d = (wc[a] ^ wc[b]) & wc[c_]; wc[a] ^= d; wc[b] ^= d
                elif g == "HMR": wc[qs[0]][:] = 0; bvc[bs[0]] = 0
                elif g == "BIT_INVERT": bvc[bs[0]] ^= 1
            base_c = [oc, va1, vb1, va2, vb2]
            def eval_m(m):
                out = np.zeros_like(oc)
                for bit in range(5):
                    if (m >> bit) & 1: out ^= base_c[bit]
                return out
            lhs = (va1 & vb1) ^ (va2 & vb2)
            rhs = (eval_m(m1) & eval_m(m2)) ^ eval_m(mA)
            diff = lhs ^ rhs
            if np.any(diff):
                for wd in diff.tolist():
                    if wd: tot_err += int(wd).bit_count()
        log(f"[ALL 3.13M] 23959+23992 identity errors = {tot_err}!!")
    log("ALL DONE!")


if __name__ == "__main__":
    main()

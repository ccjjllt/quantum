"""Comprehensive Structural Post-Optimization Scan on c04bf1d0 (36Q, 35,471 ops):
Runs generalized versions of ALL Rithvik invsqrt/a/post passes + affine-redundant ancilla slack audit:
1. early_measure: HMR preceded by write-only CCXs -> move HMR earlier, convert CCX to CZ if b!
2. andmerge_scan (uncond + same-cond): pairs of CCXs targeting same wire t with no read of t between,
   checking if (a1&b1)^(a2&b2) = (L1&L2) ^ lin and expressible at some tau in [k1..k2]!
3. retain_fix + AFFINE-REDUNDANT WIRE BORROWING:
   - Compute exact F2 linear rank of all 36 wires (+ const 1) at every op!
   - For EVERY conditional CCX (both PUSH_CONDITION AND inline `if b_m`!) and duplicate uncond CCX,
     check if product a&b appeared earlier on wire w AND there is a clean OR affine-redundant untouched wire h!
4. retain_merge: CCX a b t; CX a b; HMR a m; ... CCX c b t with untouched affine-redundant holder h!
5. Check exact rank-slack (36 - rank(W+[1])) across the entire 35,471 ops, especially:
   - Phaser [10540..11675] (can q32&q33 be parked in an affine-redundant wire?!)
   - Palindromic Divider-1 Undo [29700..31700] (24 duplicate CCX pairs!)
   - 35Q feasibility (how many ops have rank(W+[1]) == 36?!)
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


def f2_rank_and_dep(wire_ints, one_int):
    """Return (rank, list of dependent wire indices with their expressing masks)."""
    basis = {}
    # Put const 1 first (bit 36)
    v = one_int; m = 1 << 36
    p = v.bit_length() - 1
    basis[p] = (v, m)
    deps = []
    for q in range(36):
        v = wire_ints[q]
        m = 1 << q
        while v:
            p = v.bit_length() - 1
            if p in basis:
                pv, pm = basis[p]
                v ^= pv; m ^= pm
            else:
                basis[p] = (v, m)
                break
        else:
            deps.append((q, m ^ (1 << q)))
    return len(basis) - 1, deps  # rank excluding const 1


def express_wire(wire_ints, one_int, target_q):
    """Check if wire target_q is in linear span of {other 35 wires, 1}."""
    basis = {}
    v = one_int; m = 1 << 36
    basis[v.bit_length() - 1] = (v, m)
    for q in range(36):
        if q == target_q:
            continue
        v = wire_ints[q]; m = 1 << q
        while v:
            p = v.bit_length() - 1
            if p in basis:
                pv, pm = basis[p]
                v ^= pv; m ^= pm
            else:
                basis[p] = (v, m)
                break
    v = wire_ints[target_q]; m = 0
    while v:
        p = v.bit_length() - 1
        if p in basis:
            pv, pm = basis[p]
            v ^= pv; m ^= pm
        else:
            return None
    return [q for q in range(37) if (m >> q) & 1]


def express_vec(wire_ints, one_int, vec_int, forbid_q=-1):
    """Check if arbitrary vec_int is in linear span of {wires != forbid_q, 1}."""
    basis = {}
    v = one_int; m = 1 << 36
    basis[v.bit_length() - 1] = (v, m)
    for q in range(36):
        if q == forbid_q:
            continue
        v = wire_ints[q]; m = 1 << q
        while v:
            p = v.bit_length() - 1
            if p in basis:
                pv, pm = basis[p]
                v ^= pv; m ^= pm
            else:
                basis[p] = (v, m)
                break
    v = vec_int; m = 0
    while v:
        p = v.bit_length() - 1
        if p in basis:
            pv, pm = basis[p]
            v ^= pv; m ^= pm
        else:
            return None
    return m


def rank1_pair_check(a1, b1, a2, b2, one_int):
    """Check if (a1&b1)^(a2&b2) = (L1&L2) ^ linear(1, a1, b1, a2, b2)."""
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
        return [(0, 0, lin[Q], 0, 0)]  # Purely linear! (-2 CCX!)
    out = []
    for m1 in range(2, 32):
        c1 = combs[m1]
        for m2 in range(m1 + 1, 32):
            R = Q ^ (c1 & combs[m2])
            if R in lin:
                out.append((m1, m2, lin[R], c1, combs[m2]))
    return out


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

    # Context stack
    st = []
    ctx = []
    depth = []
    for g, qs, bs, cond in ops:
        depth.append(len(st))
        ctx.append((tuple(st), cond))
        if g == "PUSH_CONDITION": st.append(cond)
        elif g == "POP_CONDITION": st.pop()

    # === 1. EARLY_MEASURE SCAN ===
    log("\n=== 1. EARLY_MEASURE SCAN ===")
    touch = defaultdict(list)
    for i, (g, qs, bs, cond) in enumerate(ops):
        for q in set(qs):
            touch[q].append(i)
    em_hits = []
    for M, (g, qs, bs, cond) in enumerate(ops):
        if g != "HMR" or cond is not None or depth[M] != 0:
            continue
        t = qs[0]
        ti = touch[t]
        k = ti.index(M)
        writes = []
        L = None
        for j in range(k - 1, -1, -1):
            idx = ti[j]
            og, oqs, obs, ocond = ops[idx]
            reads = oqs[:1] if og == "CX" else (oqs[:2] if og == "CCX" else ([] if og == "X" else oqs))
            wr = oqs[1:2] if og == "CX" else (oqs[2:3] if og == "CCX" else (oqs if og in ("X", "SWAP", "HMR") else (oqs[1:] if og == "CSWAP" else [])))
            if og in ("CCX", "CX", "X") and t not in reads and t in wr:
                writes.append(idx)
                continue
            L = idx
            break
        ccxs = [idx for idx in writes if ops[idx][0] == "CCX"]
        if ccxs:
            em_hits.append((M, t, L, len(ccxs), [raw[x] for x in ccxs]))
    log(f"early_measure hits: {len(em_hits)} (total CCXs convertible to CZ: {sum(x[3] for x in em_hits)})")
    for h in em_hits[:30]:
        log(f"  EM: HMR@{h[0]} q{h[1]} L={h[2]} n_ccx={h[3]} -> {h[4]}")

    # === 2. SIMULATE 4,096 STRATIFIED INPUTS (BOTH b=0 AND random-b) ===
    rng = np.random.default_rng(20261204)
    xs = np.unique(np.concatenate([
        np.arange(1, 1025, dtype=np.uint64),
        rng.integers(1025, MAX_X + 1, size=3200, dtype=np.uint64),
    ]))[:4096]
    xs = xs[:(len(xs) // 64) * 64]
    nw = len(xs) // 64
    w = np.zeros((36, nw), dtype=np.uint64)
    xm = xs.reshape(nw, 64)
    sh = np.arange(64, dtype=np.uint64)
    for bi in range(22):
        w[bi] = np.bitwise_or.reduce(((xm >> np.uint64(bi)) & np.uint64(1)) << sh, axis=1)
    ones = np.full(nw, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    one_int = to_int(ones)

    # First identify all andmerge candidate pairs (same target t, no intervening read of t, same ctx)
    pend = {}
    am_pairs = []
    for k, (g, qs, bs, cond) in enumerate(ops):
        if g in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        if g == "CCX":
            for u in qs[:2]: pend.pop(u, None)
            t = qs[2]
            for k1 in pend.get(t, []):
                am_pairs.append((k1, k))
            pend.setdefault(t, []).append(k)
        elif g == "CX":
            pend.pop(qs[0], None)
        elif g == "X":
            pass
        else:
            for u in qs: pend.pop(u, None)
    good_am = []
    for k1, k2 in am_pairs:
        if ctx[k1] != ctx[k2]:
            continue
        cb = set(ctx[k1][0]) | ({ctx[k1][1]} if ctx[k1][1] is not None else set())
        written = set()
        for g, qs, bs, cond in ops[k1:k2]:
            if g in ("HMR", "BIT_INVERT"): written.update(bs)
        if cb & written:
            continue
        good_am.append((k1, k2))
    log(f"\n=== 2. ANDMERGE_SCAN: {len(good_am)} same-target CCX pairs ===")

    # Also identify retain_merge patterns (generalized: CCX a b t; CX a b (or CX b a); HMR a m; ... CCX c b t)
    rm_patterns = []
    for k in range(N - 2):
        g, qs, bs, cond = ops[k]
        if g != "CCX" or cond is not None or depth[k] != 0:
            continue
        aa, bb, tt = qs
        for x_wire, y_wire in ((aa, bb), (bb, aa)):
            if ops[k + 1] == ("CX", [x_wire, y_wire], [], None) and ops[k + 2][0] == "HMR" and ops[k + 2][1] == [x_wire] and ops[k + 2][3] is None:
                m = ops[k + 2][2][0]
                for j in range(k + 3, min(k + 800, N)):
                    gg, qq, bbs, cc = ops[j]
                    if m in bbs or cc == m: break
                    if gg == "CCX" and cc is None and depth[j] == 0 and y_wire in qq[:2] and qq[2] == tt:
                        other = qq[0] if qq[1] == y_wire else qq[1]
                        if other != x_wire:
                            rm_patterns.append((k, j, x_wire, y_wire, other, tt, m))
                            break
                    if y_wire in qq: break
                    if tt in qq and not (gg in ("X", "CX") and qq[-1] == tt): break
    log(f"retain_merge raw patterns found: {len(rm_patterns)}")

    # Simulate b=0 pass, recording:
    # - snapshots at all good_am endpoints + rm_patterns endpoints
    # - wire value history (for retain_fix)
    # - affine rank 36 - rank(W+[1]) at every op (sampled every 1 op for CCX/HMR and every 10 ops elsewhere, plus ALL of phaser & 29700..31700!)
    want_am = set(x for p in good_am for x in p)
    want_rm = set(x for p in rm_patterns for x in (p[0], p[1] + 1))

    # For conditional CCXs, we ALSO need wire values INSIDE conditional blocks!
    # Wait: in c04bf1d0, conditional blocks are pure-phase or uncompute, so simulating with all-0 gives entry state at block start,
    # AND for any single-bit guarded block we can simulate with that bit=1 on the fly!
    am_snaps = {}
    rm_snaps = {}
    bv = defaultdict(int)
    cs = []
    act = True

    # Track wire int values incrementally
    wi = [to_int(w[q]) for q in range(36)]
    rank_by_bucket = defaultdict(list)
    full_rank_ops = 0
    phaser_slack = []
    undo_slack = []

    # History of all values ever held on wires (at depth=0) for retain_fix
    val_history = defaultdict(list)  # int_val -> list of (op_idx, wire_q)
    for q in range(36):
        if wi[q]: val_history[wi[q]].append((0, q))

    # Also track all conditional CCXs (depth > 0 or cond is not None)
    cond_ccx_list = []
    uncond_ccx_prods = defaultdict(list)

    # Track per-wire last touch to check untouched wires quickly
    for i, (g, qs, bs, cond) in enumerate(ops):
        if i in want_am:
            if g == "CCX":
                # If guarded, we'll inspect at entry or note ctx; if uncond, exact!
                if depth[i] == 0 and cond is None:
                    am_snaps[i] = (wi[qs[0]], wi[qs[1]], list(wi))
        if i in want_rm:
            rm_snaps[i] = list(wi)

        # Compute affine rank slack at key points
        check_rk = (10540 <= i <= 11675 and g in ("CCX", "CSWAP", "Z_POW")) or \
                   (29700 <= i <= 31700 and g == "CCX") or \
                   (i % 25 == 0)
        if check_rk and depth[i] == 0:
            rk, deps = f2_rank_and_dep(wi, one_int)
            slack = 36 - rk
            rank_by_bucket[(i // 2000) * 2000].append(slack)
            if slack == 0: full_rank_ops += 1
            if 10540 <= i <= 11675 and g in ("CCX", "CSWAP", "Z_POW"):
                phaser_slack.append((i, raw[i], slack, [d[0] for d in deps]))
            if 29700 <= i <= 31700 and g == "CCX":
                undo_slack.append((i, raw[i], slack, [d[0] for d in deps]))

        if g == "PUSH_CONDITION":
            cs.append(bool(bv[cond])); act = all(cs); continue
        elif g == "POP_CONDITION":
            cs.pop(); act = all(cs) if cs else True; continue

        if g == "CCX" and (depth[i] > 0 or cond is not None):
            cond_ccx_list.append(i)

        if not act or (cond is not None and not bv[cond]):
            continue

        touched = []
        if g == "X":
            w[qs[0]] ^= ones; touched = [qs[0]]
        elif g == "CX":
            w[qs[1]] ^= w[qs[0]]; touched = [qs[1]]
        elif g == "SWAP":
            a, b = qs
            tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp
            touched = [a, b]
        elif g == "CCX":
            a, b, t = qs
            p_int = wi[a] & wi[b]
            if depth[i] == 0 and cond is None:
                uncond_ccx_prods[p_int].append((i, a, b, t, list(wi)))
            w[t] ^= (w[a] & w[b]); touched = [t]
        elif g == "CSWAP":
            c_, a, b = qs
            d = (w[a] ^ w[b]) & w[c_]
            w[a] ^= d; w[b] ^= d; touched = [a, b]
        elif g == "HMR":
            w[qs[0]][:] = 0; bv[bs[0]] = 0; touched = [qs[0]]
        elif g == "BIT_INVERT":
            bv[bs[0]] ^= 1

        for q in touched:
            nv = to_int(w[q])
            wi[q] = nv
            if depth[i] == 0 and nv:
                val_history[nv].append((i + 1, q))

    # === CHECK ANDMERGE HITS ===
    am_rank1 = []
    for k1, k2 in good_am:
        if k1 not in am_snaps or k2 not in am_snaps:
            continue
        a1, b1, W1 = am_snaps[k1]
        a2, b2, W2 = am_snaps[k2]
        r = rank1_pair_check(a1, b1, a2, b2, one_int)
        if r:
            # Check if L1, L2 are expressible at k1 or k2 (fast check)
            t = ops[k1][1][2]
            ok_at = []
            for tau_name, W in (("k1", W1), ("k2", W2)):
                for m1, m2, mA, L1, L2 in r:
                    if m1 == 0:
                        ok_at.append((tau_name, "PURE_LINEAR", mA)); break
                    e1 = express_vec(W, one_int, L1, forbid_q=t)
                    e2 = express_vec(W, one_int, L2, forbid_q=t)
                    if e1 is not None and e2 is not None:
                        ok_at.append((tau_name, m1, m2, mA)); break
            am_rank1.append((k1, k2, raw[k1], raw[k2], len(r), ok_at))
    log(f"ANDMERGE unconditional rank-1 hits: {len(am_rank1)}")
    for x in am_rank1[:40]:
        log(f"  AM: {x[0]:5d} ({x[2]:18s}) + {x[1]:5d} ({x[3]:18s}) | n_fac={x[4]} ok_at={x[5]}")

    # === CHECK RETAIN_MERGE HITS ===
    rm_hits = []
    for k, j, xw, yw, cw, tw, m in rm_patterns:
        used = {q for g, qs, _, _ in ops[k:j + 1] for q in qs}
        W_k = rm_snaps[k]; W_j1 = rm_snaps[j + 1]
        for h in range(36):
            if h in used: continue
            bef = express_wire(W_k, one_int, h)
            if bef is None: continue
            aft = express_wire(W_j1, one_int, h)
            if aft is not None:
                rm_hits.append((k, j, xw, yw, cw, tw, m, h, len(bef), len(aft)))
                break
    log(f"\n=== 3. RETAIN_MERGE HITS: {len(rm_hits)} ===")
    for h in rm_hits[:30]:
        log(f"  RM: {h[0]:5d}..{h[1]:5d} A=q{h[2]} B=q{h[3]} C=q{h[4]} T=q{h[5]} m=b{h[6]} holder=q{h[7]} (deg {h[8]}/{h[9]})")

    # === CHECK AFFINE-REDUNDANT WIRE BORROWING FOR UNCONDITIONAL DUPLICATE CCXs ===
    log(f"\n=== 4. AFFINE-REDUNDANT WIRE BORROWING ON DUPLICATE UNCOND CCXs ===")
    dup_cache_hits = []
    for p_int, occs in uncond_ccx_prods.items():
        if len(occs) < 2 or p_int == 0:
            continue
        for idx in range(len(occs) - 1):
            i1, a1, b1, t1, W1 = occs[idx]
            i2, a2, b2, t2, W2 = occs[idx + 1]
            if i2 - i1 > 4000:
                continue
            # Find any wire h untouched in [i1+1 .. i2] (including h != a1,b1,t1,a2,b2,t2)
            # that is expressible (clean OR affine-redundant!) at BOTH i1 and i2!
            used = {q for g, qs, _, _ in ops[i1:i2 + 1] for q in qs}
            for h in range(36):
                if h in used: continue
                bef = express_wire(W1, one_int, h)
                if bef is None: continue
                aft = express_wire(W2, one_int, h)
                if aft is not None:
                    dup_cache_hits.append((i1, i2, raw[i1], raw[i2], h, W1[h] == 0, len(bef), len(aft)))
                    break
    dup_cache_hits.sort(key=lambda x: x[0])
    log(f"Cacheable duplicate uncond CCX pairs via clean/affine-redundant wire: {len(dup_cache_hits)}")
    for x in dup_cache_hits[:40]:
        log(f"  CACHE_UNCOND: {x[0]:5d} ({x[2]:18s}) -> {x[1]:5d} ({x[3]:18s}) | holder=q{x[4]} clean={x[5]} (expr {x[6]}/{x[7]})")

    # === 5. AFFINE RANK SLACK SUMMARY ===
    log("\n=== 5. AFFINE-REDUNDANT SLACK (36 - F2_rank(W+[1])) BY 2000-OP BUCKET ===")
    for b in sorted(rank_by_bucket):
        arr = np.array(rank_by_bucket[b])
        log(f"  [{b:5d}..{b+2000:5d}): min={arr.min():2d}, med={int(np.median(arr)):2d}, max={arr.max():2d}, frac(>=1)={(arr>=1).mean():.2f}, frac(>=2)={(arr>=2).mean():.2f}")

    log("\n=== 5b. PHASER [10540..11675] AFFINE SLACK AT CCX/CSWAP/Z_POW ===")
    ph_slacks = Counter(x[2] for x in phaser_slack)
    log(f"  Phaser slack histogram: {dict(sorted(ph_slacks.items()))}")
    for i, r, sl, deps in phaser_slack:
        if sl >= 1 and ("10654" in str(i) or "10688" in str(i) or "11066" in str(i) or "11304" in str(i) or sl >= 2):
            log(f"  PHASER {i:5d}: {r:22s} | slack={sl} deps={deps}")
    # Also explicitly print slack at 10654..10695!
    log("  Phaser 10650..10700 slack:")
    for i, r, sl, deps in phaser_slack:
        if 10650 <= i <= 10700 or 11060 <= i <= 11380:
            log(f"    {i:5d}: {r:22s} | slack={sl} deps={deps}")

    log("\n=== 5c. PALINDROMIC UNDO [29700..31700] AFFINE SLACK AT CCXs ===")
    un_slacks = Counter(x[2] for x in undo_slack)
    log(f"  [29700..31700] slack histogram: {dict(sorted(un_slacks.items()))}")
    for i, r, sl, deps in undo_slack[:35]:
        log(f"    {i:5d}: {r:22s} | slack={sl} deps={deps}")

    # === 6. CHECK RETAIN_FIX ON CONDITIONAL CCX BLOCKS (b1380..b1615, b530..b1500) ===
    # For every single-bit conditional window [lo..hi) with >= 1 CCX, simulate with bit=1 to grab a&b,
    # and check if a&b was in val_history before lo AND an untouched clean/affine-redundant wire h exists!
    log("\n=== 6. GENERALIZED RETAIN_FIX ON ALL CONDITIONAL CCXs ===")
    # Re-simulate quickly tracking cond blocks
    bit_wlast = {}
    bit_uses = defaultdict(list)
    st_b = []
    for i, (g, qs, bs, cond) in enumerate(ops):
        if g == "PUSH_CONDITION": st_b.append(cond); bit_uses[cond].append(i)
        elif g == "POP_CONDITION": bp = st_b.pop(); bit_uses[bp].append(i)
        else:
            if cond is not None: bit_uses[cond].append(i)
            if g == "HMR": bit_wlast[bs[0]] = i
            elif g == "BIT_INVERT": bit_wlast[bs[0]] = i
    # Group conditional CCXs by their guard bit (single guard only, span <= 400)
    guard_wins = defaultdict(list)
    for i in cond_ccx_list:
        s_t, c_t = ctx[i]
        guards = set(s_t) | ({c_t} if c_t is not None else set())
        if len(guards) == 1:
            gb = next(iter(guards))
            wl = bit_wlast.get(gb, -1)
            uses = [u for u in bit_uses[gb] if u > wl]
            if uses:
                lo, hi = min(uses), max(uses) + 1
                if hi - lo <= 400:
                    guard_wins[(gb, lo, hi)].append(i)
    log(f"Found {len(guard_wins)} single-guard conditional CCX windows (span<=400), total cond CCXs={sum(len(v) for v in guard_wins.values())}")
    # Replay b=0 to grab entry state at each lo, then step [lo..hi) with gb=1!
    lo_map = defaultdict(list)
    for key in guard_wins:
        lo_map[key[1]].append(key)
    w = np.zeros((36, nw), dtype=np.uint64)
    for bi in range(22):
        w[bi] = np.bitwise_or.reduce(((xm >> np.uint64(bi)) & np.uint64(1)) << sh, axis=1)
    wi = [to_int(w[q]) for q in range(36)]
    bv = defaultdict(int); cs = []; act = True
    hist_live = defaultdict(list)  # val -> list of (op_idx, wire_q, W_snap_at_op)
    rf_hits = []
    # Also record touched wires per op for fast interval check
    op_qs = [set(qs) for g, qs, _, _ in ops]
    for i, (g, qs, bs, cond) in enumerate(ops):
        if i in lo_map:
            for (gb, lo, hi) in lo_map[i]:
                # Simulate [lo..hi) with gb=1
                wt = w.copy(); wit = list(wi); bvt = dict(bv); bvt[gb] = 1
                cst = list(cs); actt = act
                for idx in range(lo, hi):
                    gg, qqs, bbs, cc = ops[idx]
                    if gg == "PUSH_CONDITION": cst.append(bool(bvt.get(cc, 0))); actt = all(cst); continue
                    elif gg == "POP_CONDITION": cst.pop(); actt = all(cst) if cst else True; continue
                    if not actt or (cc is not None and not bvt.get(cc, 0)): continue
                    if gg == "CCX":
                        if idx in guard_wins[(gb, lo, hi)]:
                            prod_int = wit[qqs[0]] & wit[qqs[1]]
                            priors = [p for p in hist_live.get(prod_int, ()) if p[0] <= lo and lo - p[0] <= 2000]
                            if priors:
                                cp, src_q, W_cp = priors[-1]
                                # Find untouched wire h in [cp..hi) that is clean or affine-redundant at cp and hi!
                                used_h = set()
                                for u_i in range(cp, hi): used_h |= op_qs[u_i]
                                for h in range(36):
                                    if h in used_h or h == src_q: continue
                                    if W_cp[h] == 0:
                                        rf_hits.append((gb, idx, raw[idx], cp, src_q, h, True))
                                        break
                                    elif express_wire(W_cp, one_int, h) is not None and express_wire(wi, one_int, h) is not None:
                                        rf_hits.append((gb, idx, raw[idx], cp, src_q, h, False))
                                        break
                        wt[qqs[2]] ^= (wt[qqs[0]] & wt[qqs[1]]); wit[qqs[2]] = to_int(wt[qqs[2]])
                    elif gg == "X": wt[qqs[0]] ^= ones; wit[qqs[0]] = to_int(wt[qqs[0]])
                    elif gg == "CX": wt[qqs[1]] ^= wt[qqs[0]]; wit[qqs[1]] = to_int(wt[qqs[1]])
                    elif gg == "SWAP":
                        a, b = qqs; tmp = wt[a].copy(); wt[a] = wt[b]; wt[b] = tmp
                        wit[a], wit[b] = wit[b], wit[a]
                    elif gg == "HMR": wt[qqs[0]][:] = 0; wit[qqs[0]] = 0; bvt[bbs[0]] = 0
                    elif gg == "BIT_INVERT": bvt[bbs[0]] = bvt.get(bbs[0], 0) ^ 1
        if g == "PUSH_CONDITION": cs.append(bool(bv[cond])); act = all(cs); continue
        elif g == "POP_CONDITION": cs.pop(); act = all(cs) if cs else True; continue
        if not act or (cond is not None and not bv[cond]): continue
        touched = []
        if g == "X": w[qs[0]] ^= ones; touched = [qs[0]]
        elif g == "CX": w[qs[1]] ^= w[qs[0]]; touched = [qs[1]]
        elif g == "SWAP": a, b = qs; tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp; touched = [a, b]
        elif g == "CCX": w[qs[2]] ^= (w[qs[0]] & w[qs[1]]); touched = [qs[2]]
        elif g == "CSWAP":
            c_, a, b = qs; d = (w[a] ^ w[b]) & w[c_]; w[a] ^= d; w[b] ^= d; touched = [a, b]
        elif g == "HMR": w[qs[0]][:] = 0; bv[bs[0]] = 0; touched = [qs[0]]
        elif g == "BIT_INVERT": bv[bs[0]] ^= 1
        for q in touched:
            nv = to_int(w[q]); wi[q] = nv
            if depth[i] == 0 and nv and g == "CCX":
                hist_live[nv].append((i + 1, q, list(wi)))
                if len(hist_live[nv]) > 3: hist_live[nv].pop(0)
    log(f"Generalized retain_fix hits (cond CCX whose product existed earlier <=2000 ops + untouched clean/affine holder): {len(rf_hits)}")
    for x in rf_hits[:40]:
        log(f"  RF: b{x[0]:4d} op={x[1]:5d} ({x[2]:24s}) <- cp={x[3]:5d} q{x[4]} holder=q{x[5]} clean={x[6]}")
    log("ALL DONE!")


if __name__ == "__main__":
    main()

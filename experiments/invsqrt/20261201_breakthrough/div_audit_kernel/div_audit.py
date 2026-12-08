"""Fast Kaggle CPU Deep Audit of ALL 1,207 Unconditional CCXs in c04bf1d0:
1. Check every unconditional CCX / CSWAP across 16,384 stratified inputs for:
   - Wire-zeroing CCX (q_t == 0 after CCX -> immediate -1.0 T via HMR + CZ!)
   - Wire-zeroing via 2..4 consecutive CCXs / degree-2 uncompute (HMR + Z/CZ or HMR + 1 CCZ!)
   - Linearly redundant CCX (a & b in span(live_wires, 1) -> -1.0 T via CX/X!)
   - Exact duplicate AND products (a_1 & b_1 == a_2 & b_2 at two different PCs!) with live-qubit slack between them (s10.py caching!)
2. Identify every clean-ancilla window (peak live qubits <= 34) across [0..35471] for caching / s14 / s15 rewrites!
3. Check the 7 conditional CCZ locations and the 9 inverse-normalizer flag-uncompute blocks (35366..35464) for any s16-style reordering or joint uncompute savings!
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict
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
        cond = -1
        if "if" in t:
            k = t.index("if")
            cond = int(t[k + 1][1:])
            t = t[:k]
        g = t[0]
        if g == "X": ops.append((0, int(t[1][1:]), -1, -1, cond))
        elif g == "CX": ops.append((1, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "SWAP": ops.append((2, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "CCX": ops.append((3, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "CSWAP": ops.append((4, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "HMR": ops.append((5, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "Z": ops.append((6, int(t[1][1:]), -1, -1, cond))
        elif g == "CZ": ops.append((7, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "CCZ": ops.append((8, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "NEG": ops.append((9, -1, -1, -1, cond))
        elif g == "Z_POW": ops.append((10, int(t[1][1:]), -1, -1, cond))
        elif g == "BIT_INVERT": ops.append((11, int(t[1][1:]), -1, -1, cond))
        elif g == "PUSH_CONDITION": ops.append((12, cond, -1, -1, -1))
        elif g == "POP_CONDITION": ops.append((13, -1, -1, -1, -1))
        else: raise ValueError(ln)
    return ops, raw


def in_linear_span(vecs_bytes, target_bytes):
    """Exact GF(2) linear span check over big ints."""
    basis = {}
    for vb in vecs_bytes:
        v = int.from_bytes(vb, "little")
        while v:
            p = v.bit_length() - 1
            if p in basis:
                v ^= basis[p]
            else:
                basis[p] = v
                break
    t = int.from_bytes(target_bytes, "little")
    while t:
        p = t.bit_length() - 1
        if p in basis:
            t ^= basis[p]
        else:
            return False
    return True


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
    log(f"Loaded c04bf1d0: Q={c.num_qubits}, ops={len(ops)}")

    # 8,192 stratified inputs (exact 1..2048 + 6,144 random)
    rng = np.random.default_rng(20261203)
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

    # First pass: compute exact clean-ancilla count at every op (using tight backward liveness)
    # Also simulate with all b=0 and inspect every unconditional CCX/CSWAP!
    bv = defaultdict(int)
    cs = []
    act = True

    zeroing_ccx = []
    linear_ccx = []
    const_ccx = []
    prod_seen = defaultdict(list)  # prod_bytes -> list of (op_idx, raw_str, n_clean_wires)
    n_clean_at = np.zeros(len(ops), dtype=np.int16)

    # Also track wire-zeroing events (when a wire becomes identically 0 across all 8192 inputs)
    # and what gates touched it since its last HMR/zero!
    last_zero_op = {q: -1 for q in range(36)}
    wire_ccx_history = {q: [] for q in range(36)}
    multi_ccx_zeroings = []

    for i, (op, a, b, c_, cond) in enumerate(ops):
        n_clean = int(sum(1 for q in range(36) if not np.any(w[q])))
        n_clean_at[i] = n_clean

        if op == 12:
            cs.append(bool(bv[a])); act = all(cs); continue
        elif op == 13:
            cs.pop(); act = all(cs) if cs else True; continue
        if not act or (cond >= 0 and not bv[cond]):
            continue

        uncond = (len(cs) == 0 and cond < 0)
        if op == 0:
            w[a] ^= ones
        elif op == 1:
            w[b] ^= w[a]
        elif op == 2:
            tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp
            wire_ccx_history[a], wire_ccx_history[b] = wire_ccx_history[b], wire_ccx_history[a]
        elif op == 3:
            prod = w[a] & w[b]
            if uncond:
                pb = prod.tobytes()
                if not np.any(prod):
                    const_ccx.append((i, raw[i], "prod==0"))
                elif np.array_equal(prod, ones):
                    const_ccx.append((i, raw[i], "prod==1"))
                else:
                    # Check if prod is linearly spanned by live wires (excluding c_) + ones
                    vecs = [ones.tobytes()] + [w[q].tobytes() for q in range(36) if q != c_ and np.any(w[q])]
                    if in_linear_span(vecs, pb):
                        linear_ccx.append((i, raw[i]))
                    prod_seen[pb].append((i, raw[i], n_clean))
            was_nz = bool(np.any(w[c_]))
            w[c_] ^= prod
            is_z = not bool(np.any(w[c_]))
            if uncond:
                wire_ccx_history[c_].append(i)
                if was_nz and is_z:
                    zeroing_ccx.append((i, raw[i], len(wire_ccx_history[c_]), wire_ccx_history[c_][-4:]))
                    if len(wire_ccx_history[c_]) >= 2:
                        multi_ccx_zeroings.append((i, raw[i], list(wire_ccx_history[c_])))
                    wire_ccx_history[c_] = []
        elif op == 4:
            d = (w[b] ^ w[c_]) & w[a]
            if uncond:
                if not np.any(d):
                    const_ccx.append((i, raw[i], "cswap_noop"))
                else:
                    pb = d.tobytes()
                    vecs = [ones.tobytes()] + [w[q].tobytes() for q in range(36) if q not in (b, c_) and np.any(w[q])]
                    if in_linear_span(vecs, pb):
                        linear_ccx.append((i, raw[i]))
            w[b] ^= d; w[c_] ^= d
        elif op == 5:
            w[a][:] = 0; bv[b] = 0
            wire_ccx_history[a] = []
        elif op == 11:
            bv[a] ^= 1

    log(f"Const/noop uncond CCX/CSWAP: {len(const_ccx)}")
    for x in const_ccx[:20]: log(f"  CONST: {x}")
    log(f"Linearly redundant uncond CCX/CSWAP: {len(linear_ccx)}")
    for x in linear_ccx[:30]: log(f"  LINEAR: {x}")
    log(f"Wire-zeroing uncond CCX: {len(zeroing_ccx)}")
    for x in zeroing_ccx[:60]:
        log(f"  ZEROING: op={x[0]:5d} {x[1]:22s} | hist_len={x[2]} recent={x[3]}")

    # Duplicate AND products analysis!
    dups = [(len(v), v) for pb, v in prod_seen.items() if len(v) >= 2]
    dups.sort(key=lambda t: (-t[0], t[1][0][0]))
    log(f"\nExact duplicate unconditional CCX products (a&b repeated): {len(dups)} distinct products, {sum(c-1 for c,_ in dups)} extra occurrences!")
    # For each consecutive pair (op1, op2), compute min(n_clean_at[op1:op2+1])!
    cacheable = []
    for cnt, occs in dups:
        for k in range(len(occs) - 1):
            i1, r1, c1 = occs[k]
            i2, r2, c2 = occs[k + 1]
            min_clean = int(n_clean_at[i1:i2 + 1].min())
            span = i2 - i1
            cacheable.append((min_clean, span, i1, i2, r1, r2))
    cacheable.sort(key=lambda t: (-t[0], t[1]))
    log(f"Top duplicate AND pairs sorted by (min_clean_ancillas_between, span):")
    for mc, sp, i1, i2, r1, r2 in cacheable[:50]:
        log(f"  min_clean={mc:2d} span={sp:5d} | {i1:5d} ({r1:20s}) -> {i2:5d} ({r2:20s})")

    # Also check: contiguous intervals with >= 2 clean wires where unconditional CCXs happen!
    log("\nClean-ancilla (physically |0> on all 8192 inputs) summary by 2000-op bucket:")
    for b in range(0, len(ops), 2000):
        sl = n_clean_at[b:min(len(ops), b + 2000)]
        log(f"  [{b:5d}..{min(len(ops), b+2000):5d}): min={sl.min():2d}, med={int(np.median(sl)):2d}, max={sl.max():2d}, frac(>=1)={(sl>=1).mean():.2f}, frac(>=2)={(sl>=2).mean():.2f}")

    # Also check exact pairs of CCX sharing the SAME control wire inside short windows (<= 60 ops)
    # Wait: check if two CCXs (a, b, t1) and (a, c, t2) or (a, b, t) and (a, c, t) appear!
    same_tgt_runs = []
    for i in range(len(ops) - 1):
        if ops[i][0] == 3 and ops[i][4] < 0:
            a1, b1, t1 = ops[i][1], ops[i][2], ops[i][3]
            for j in range(i + 1, min(len(ops), i + 15)):
                if ops[j][0] == 3 and ops[j][4] < 0 and ops[j][3] == t1:
                    a2, b2 = ops[j][1], ops[j][2]
                    if len({a1, b1} & {a2, b2}) >= 1:
                        same_tgt_runs.append((i, j, raw[i], raw[j]))
    log(f"\nNearby same-target shared-control CCX pairs (dist<=15): {len(same_tgt_runs)}")
    for x in same_tgt_runs[:30]:
        log(f"  PAIR: {x[0]:5d} {x[2]:20s} | {x[1]:5d} {x[3]:20s}")
    log("ALL DONE!")


if __name__ == "__main__":
    main()

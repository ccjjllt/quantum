#!/usr/bin/env python3
"""
Exact s15-style bilinear shift replacement for 07_InvNorm [34815..35374).
Replaces 28 CSWAPs (14 even + 14 odd) with 26 CCXs (13 even + 13 odd)
using a 3-ancilla topological order of s15_lib's 13-gate bilinear ALG
and the 3 proven-clean ancillas [q23, q34, q35].
Saves -2.00 unconditional Toffolis/shot (-72.00 cost: 60,159.25 -> 60,087.25).
"""
import re
from pathlib import Path
from functools import reduce
from operator import xor
from itertools import combinations
from collections import Counter

BASE_KMX = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261201_breakthrough/exact_window_reductions/baseline_c04bf1d0.kmx")
OUT_DIR = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261201_breakthrough/invnorm_s15_v1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Original 13-gate bilinear shift ALG from s15_lib.py
ORIG_GATES = [
    (1, 1), (3, 5), (5, 8), (146, 438), (170, 102), (292, 877),
    (341, 511), (438, 731), (6, 56420), (14, 51815), (204, 66730),
    (409, 65877), (3, 788487)
]
ORIG_PRODS = [1024, 4194304, 265216, 528384, 7000240, 8337786, 1330244, 2641954, 8098910, 1997325]

# Valid topological order achieving peak extra ancillas = 3 (down from 5!)
ORDER_3ANC = [5, 7, 2, 3, 4, 6, 11, 1, 0, 10, 8, 9, 12]

def reorder_alg(gates, products, order, n=10):
    inv = {old: new for new, old in enumerate(order)}
    def remap(mask):
        res = mask & ((1 << n) - 1)
        for old in range(len(gates)):
            if (mask >> (n + old)) & 1:
                res |= 1 << (n + inv[old])
        return res
    ngates = [(gates[old][0], remap(gates[old][1])) for old in order]
    nprods = [remap(p) for p in products]
    # Verify topological validity
    for j, (_, a) in enumerate(ngates):
        assert a < (1 << (n + j)), f"Invalid topo order at gate {j}"
    return ngates, nprods

def bits(x):
    return [i for i in range(x.bit_length()) if x & (1 << i)]

def xsum(it):
    return reduce(xor, it, 0)

def piv(cols):
    tab = {}
    for i, v in enumerate(cols):
        h = 1 << i
        while v:
            k = v.bit_length()
            if k not in tab:
                tab[k] = (v, h)
                break
            z, b = tab[k]
            v ^= z
            h ^= b
    return tab

def coeff(v, tab):
    h = 0
    while v:
        z, b = tab[v.bit_length()]
        v ^= z
        h ^= b
    return h

def independent(seq):
    r = []
    vv = {}
    for v in seq:
        z = v
        while z:
            k = z.bit_length()
            if k not in vv:
                vv[k] = z
                r.append(v)
                break
            z ^= vv[k]
    return r

def inspan(v, t):
    try:
        coeff(v, t)
        return True
    except KeyError:
        return False

def compile_lane(alg, ins, outs, spare, flags, columns, next_bit_id):
    gates, products = alg
    n = len(ins)
    q = list(ins) + list(spare)
    rows = [1 << i for i in range(n)]
    tables = []
    for e, mask in enumerate(columns):
        vals = [(1 << i) & mask for i in range(n)]
        for m, a in gates:
            vals.append(xsum(vals[i] for i in bits(a)) if (m >> e) & 1 else 0)
        tables.append(vals)

    out = []
    def qop(op, *w):
        out.append(" ".join([op] + [f"q{i}" for i in w]))
    def cx(c, t):
        qop("CX", c, t)
    def cond_coeffs(m):
        return [v for i, v in enumerate(flags) if (m ^ (m >> 1)) >> i & 1]

    def down(want):
        nonlocal rows, next_bit_id
        new = independent(list(want) + rows)
        r = len(rows)
        k = len(want)
        assert len(new) == r and new[:k] == want
        P = piv(rows)
        M = [coeff(z, P) for z in new]
        ops = []
        for i in range(r):
            j = next(j for j in range(i, r) if M[j] >> i & 1)
            if j != i:
                M[i], M[j] = M[j], M[i]
                ops.append(("SWAP", q[i], q[j]))
            for j in range(r):
                if i != j and M[j] >> i & 1:
                    M[j] ^= M[i]
                    ops.append(("CX", q[i], q[j]))
        assert M == [1 << i for i in range(r)]
        slots = list(q)
        site = {p: p for p in q}
        for op, i, j in reversed(ops):
            if op == "SWAP":
                site[i], site[j] = site[j], site[i]
            else:
                qop(op, site[i], site[j])
        q[:] = [site[p] for p in slots]
        for j in range(k, r):
            bid = next_bit_id
            next_bit_id += 1
            out.append(f"HMR q{q[j]} b{bid}")
            uses = {}
            prevcoef = 0
            for e, vals in enumerate(tables):
                def val(row):
                    return xsum(vals[i] for i in bits(row))
                R = [val(x) for x in want]
                d = val(new[j]) ^ xsum(R[b] for b in bits(prevcoef))
                best = None
                for h in range(k + 1):
                    for cc in combinations(range(k), h):
                        if xsum(R[b] for b in cc) == d:
                            best = sum(1 << b for b in cc)
                            break
                    if best is not None:
                        break
                assert best is not None, f"Failed phase solve at e={e}"
                c = prevcoef ^ best
                prevcoef = c
                for b in bits(c):
                    uses[q[b]] = uses.get(q[b], 0) ^ (1 << e)
            for w, m in sorted(uses.items()):
                if m & 1:
                    out.append(f"Z q{w} if b{bid}")
                for f in cond_coeffs(m):
                    out.append(f"CZ q{f} q{w} if b{bid}")
        rows = new[:k]

    peak_rows = n
    for j, (m, a) in enumerate(gates):
        low = (1 << (n + j)) - 1
        g = low + 1
        F = [v & (2 * g - 1) for _, v in gates[j + 1:]] + [z & (2 * g - 1) for z in products]
        y = next(v for v in F if v & g)
        b0 = y ^ g
        K = independent([v ^ y if v & g else v for v in F])
        KT = piv(K)
        AT = piv(K + [a])
        inplace = not inspan(b0, AT)
        if inplace:
            b0 = next((r for r in rows if inspan(r ^ b0, KT)), b0)
            S = independent([r for r in rows if inspan(r, AT)] + K + [a]) + [b0]
            down(S)
            tar = len(rows) - 1
        else:
            span = K + [b0, a]
            T = piv(span)
            down(independent([r for r in rows if inspan(r, T)] + span))
            tar = len(rows)
        oi = bits(coeff(a, piv(rows)))
        assert oi and tar not in oi
        x = q[oi[0]]
        for h in oi[1:]:
            cx(q[h], x)
        ff = cond_coeffs(m)
        assert ff
        f = ff[0]
        for b in ff[1:]:
            cx(b, f)
        if m & 1:
            qop("X", f)
        assert tar < len(q), f"Not enough spare ancillas! tar={tar}, len(q)={len(q)}"
        qop("CCX", f, x, q[tar])
        if m & 1:
            qop("X", f)
        for b in reversed(ff[1:]):
            cx(b, f)
        for h in reversed(oi[1:]):
            cx(q[h], x)
        if inplace:
            rows[tar] ^= g
        else:
            rows.append(g)
        peak_rows = max(peak_rows, len(rows))

    down(products)
    for j, d in enumerate(outs):
        if q[j] != d:
            k = q.index(d)
            qop("SWAP", q[j], d)
            q[j], q[k] = q[k], q[j]
    return out, next_bit_id, peak_rows - n

def exact_verify_lane(ops_lane, ins, outs, spare, flags, columns):
    """
    100% EXACT algebraic+phase verification over ALL 2^(10-e) basis states
    for EVERY e = 0..10, tracking BOTH computational basis state AND exact
    phase kickback polynomial for EVERY classical measurement bit b_k!
    """
    for e, mask in enumerate(columns):
        # Number of free bits = popcount(mask); represent all 2^k states as bit-parallel ints!
        free_idx = [i for i in range(len(ins)) if (mask >> i) & 1]
        k = len(free_idx)
        N = 1 << k
        one = (1 << N) - 1
        q = [0] * 36
        in_vals = [0] * len(ins)
        for pos, i in enumerate(free_idx):
            vec = 0
            for s in range(N):
                if (s >> pos) & 1:
                    vec |= 1 << s
            q[ins[i]] = vec
            in_vals[i] = vec
        # Set thermometer flags: flags[t] = (e >= t+1)
        for t, fw in enumerate(flags):
            q[fw] = one if e >= t + 1 else 0
        # Track phase sign per classical bit id (bit 0 = deterministic phase)
        sign = {}
        for line in ops_lane:
            p = line.split()
            op = p[0]
            ws = [int(t[1:]) for t in p[1:] if re.fullmatch(r"q\d+", t)]
            bs = [int(t[1:]) for t in p[1:] if re.fullmatch(r"b\d+", t)]
            if op == "X":
                q[ws[0]] ^= one
            elif op == "CX":
                q[ws[1]] ^= q[ws[0]]
            elif op == "CCX":
                q[ws[2]] ^= (q[ws[0]] & q[ws[1]])
            elif op == "SWAP":
                q[ws[0]], q[ws[1]] = q[ws[1]], q[ws[0]]
            elif op == "HMR":
                b = bs[0]
                assert b not in sign
                sign[b] = q[ws[0]]
                q[ws[0]] = 0
            elif op == "Z":
                b = bs[0] if bs else 0
                sign[b] = sign.get(b, 0) ^ q[ws[0]]
            elif op == "CZ":
                b = bs[0] if bs else 0
                sign[b] = sign.get(b, 0) ^ (q[ws[0]] & q[ws[1]])
            else:
                raise ValueError(f"Unexpected op: {line}")
        # Verify ALL outputs match exact shift i -> i + e!
        for j in range(len(outs)):
            expected = in_vals[j - e] if (j >= e and ((mask >> (j - e)) & 1)) else 0
            assert q[outs[j]] == expected, f"Value mismatch at e={e}, out[{j}] (q{outs[j]})"
        # Verify ALL spare ancillas are |0>!
        for sp in spare:
            assert q[sp] == 0, f"Dirty spare q{sp} at e={e}"
        # Verify ALL flags are UNCHANGED!
        for t, fw in enumerate(flags):
            exp_f = one if e >= t + 1 else 0
            assert q[fw] == exp_f, f"Flag q{fw} modified at e={e}"
        # Verify ALL measurement phase kickbacks cancelled to 0 across ALL 2^k states!
        for b, vec in sign.items():
            assert vec == 0, f"Uncancelled phase for b{b} at e={e}: {bin(vec)}"
    return True

def main():
    lines = BASE_KMX.read_text().splitlines()
    max_b = max(int(m) for op in lines for m in re.findall(r"\bb(\d+)\b", op))
    print(f"Baseline ops: {len(lines)}, max classical bit: b{max_b}")

    alg3 = reorder_alg(ORIG_GATES, ORIG_PRODS, ORDER_3ANC)
    # 07_InvNorm columns: e=0..9 has bits 0..(9-e), e=10 has 0 bits (all 0)!
    C_inv = [(1 << (10 - e)) - 1 for e in range(10)] + [0]
    FLAGS = [32, 33, 28, 26, 29, 25, 31, 27, 22, 24]
    IN_EVEN = [18, 16, 14, 12, 10, 8, 6, 4, 2, 0]
    IN_ODD  = [19, 17, 15, 13, 11, 9, 7, 5, 3, 1]
    SPARE = [23, 34, 35]

    next_b = max_b + 1
    ev_ops, next_b, ev_anc = compile_lane(alg3, IN_EVEN, IN_EVEN, SPARE, FLAGS, C_inv, next_b)
    od_ops, next_b, od_anc = compile_lane(alg3, IN_ODD,  IN_ODD,  SPARE, FLAGS, C_inv, next_b)
    print(f"Compiled EVEN lane: {len(ev_ops)} ops, peak extra anc={ev_anc}, CCX={sum(o.startswith('CCX ') for o in ev_ops)}")
    print(f"Compiled ODD  lane: {len(od_ops)} ops, peak extra anc={od_anc}, CCX={sum(o.startswith('CCX ') for o in od_ops)}")

    assert exact_verify_lane(ev_ops, IN_EVEN, IN_EVEN, SPARE, FLAGS, C_inv)
    assert exact_verify_lane(od_ops, IN_ODD,  IN_ODD,  SPARE, FLAGS, C_inv)
    print("EXACT algebraic+phase verification PASSED for BOTH lanes across all 11 shift classes (all 2047 basis states)!")

    # Verify old block [34815..35374) matches our assumptions
    old_block = lines[34815:35374]
    assert sum(o.startswith("CSWAP ") for o in old_block) == 28
    assert sum(o.startswith("CCX ") for o in old_block) == 0
    assert lines[35355] == "CX q31 q26" and lines[35373] == "CX q33 q32"
    flag_conv = lines[35355:35374]

    new_lines = lines[:34815] + flag_conv + ev_ops + od_ops + lines[35374:]
    # Compare gate counts
    def count_gates(ls):
        c = Counter(l.split()[0] for l in ls if l.strip())
        c_cond = Counter(l.split()[0] for l in ls if " if " in l)
        return c, c_cond
    old_c, old_cc = count_gates(lines)
    new_c, new_cc = count_gates(new_lines)
    print("Old CSWAP/CCX/CCZ:", old_c["CSWAP"], old_c["CCX"], old_c["CCZ"], "cond:", dict(old_cc))
    print("New CSWAP/CCX/CCZ:", new_c["CSWAP"], new_c["CCX"], new_c["CCZ"], "cond:", dict(new_cc))
    delta_t = (new_c["CCX"] + new_c["CSWAP"] + new_c["CCZ"]) - (old_c["CCX"] + old_c["CSWAP"] + old_c["CCZ"])
    print(f"Net unconditional Toffoli delta: {delta_t} (expected -2 -> -72.00 cost!)")
    assert delta_t == -2

    out_kmx = OUT_DIR / "invsqrt_invnorm_s15_m2.kmx"
    out_kmx.write_text("\n".join(new_lines) + "\n")
    print(f"Wrote {out_kmx} ({len(new_lines)} lines)")

if __name__ == "__main__":
    main()

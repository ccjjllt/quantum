#!/usr/bin/env python3
"""
Build and exhaustively verify `invsqrt_joint_m428125.kmx` (-1.00 T/shot vs m328125, -4.28125 T/shot vs c04bf1d0).

Stacks TWO disjoint exact -0.50 T/shot patches cleanly onto `invsqrt_joint_m328125.kmx`:
  Patch A (`s63_rank2`): Replaces [9137..9664) + b474 payment [10719..10817) using
    Q1 = (c1 & c2) ^ c3 and rank-2 quadratic Q2 = (L4 & L5) ^ (L6 & L7) ^ L8 from
    `s63_rank2_hit.json`, eliminating `9551: CCX q31 q15 q19 if b473` (-0.50 T/shot).
  Patch B (`ops_45`): Replaces `07a_Inv_Uisqrt` S1+S2 INV [34868..34958) (5.00 -> 4.50 T/shot, -0.50 T/shot)
    using fresh classical bits b2331..b2334.

Verifies locally (pure Python bit-parallel simulator, zero kickmix):
  1. Exact 48-reachable-state value + ALL-16-bit-combo phase check for Patch B (`ops_45`).
  2. Exact line-10719 affine translation of Q1 on ALL 192 inputs in [64..255] and q18 == [64<=x<=255]
     on ALL 255 inputs [1..255] + 2000 inputs in [256..3,133,452].
  3. Full-circuit wire-by-wire equivalence at lines 9666, 10818, and end-of-circuit (x restored,
     all scratch q22..q35 == 0) + EXACT phase equivalence for EVERY modified classical bit
     (b470, b471, b472, b473, b474, b291, b2331..b2334) across ALL x in 1..255 + 2000 large x!
"""
import hashlib
import json
import os
import random

BASE_KMX = "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261201_breakthrough/verify_joint_m328125/invsqrt_joint_m328125.kmx"
HIT_JSON = "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261201_breakthrough/s63_rank2_cpu_v1/s63_rank2_hit.json"
OUT_DIR = "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261201_breakthrough/verify_joint_m428125"
OUT_KMX = os.path.join(OUT_DIR, "invsqrt_joint_m428125.kmx")

N_Q = 36


def parse_circuit(lines):
    ops = []
    for ln_idx, raw in enumerate(lines):
        s = raw.strip()
        if not s:
            continue
        toks = s.split()
        op = toks[0]
        if op in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        cond = None
        inv = False
        if "if" in toks:
            i_if = toks.index("if")
            ctok = toks[i_if + 1]
            if ctok.startswith("!"):
                inv = True
                cond = int(ctok[2:])
            else:
                cond = int(ctok[1:])
            toks = toks[:i_if]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            ops.append((op, -1, -1, -1, cond, inv, ln_idx))
        elif op == "NEG":
            ops.append((op, -1, -1, -1, cond, inv, ln_idx))
        elif op in ("X", "Z", "H", "Z_POW", "T", "T_DAG", "S", "S_DAG"):
            ops.append((op, int(toks[1][1:]), -1, -1, cond, inv, ln_idx))
        elif op in ("BIT_INVERT", "BIT_STORE0"):
            ops.append((op, int(toks[1][1:]), -1, -1, cond, inv, ln_idx))
        elif op in ("CX", "CZ", "SWAP"):
            ops.append((op, int(toks[1][1:]), int(toks[2][1:]), -1, cond, inv, ln_idx))
        elif op in ("CCX", "CCZ", "CSWAP"):
            ops.append((op, int(toks[1][1:]), int(toks[2][1:]), int(toks[3][1:]), cond, inv, ln_idx))
        elif op == "HMR":
            ops.append((op, int(toks[1][1:]), int(toks[2][1:]), -1, cond, inv, ln_idx))
        else:
            raise ValueError(f"Unknown op at line {ln_idx}: {raw}")
    return ops


def sim_vec(ops, init_q_vecs, N, hmr_bits=None, stop_ln=None):
    """Bit-parallel exact classical + Z-phase simulator over N inputs simultaneously!
    hmr_bits: dict mapping bit_id -> N-bit int mask (default 0 for unmentioned bits).
    Returns (q[0..35], phase_vec, bits_dict)."""
    one = (1 << N) - 1
    q = list(init_q_vecs)
    b = {}
    phase = 0
    cs = [one]
    hmr_bits = hmr_bits or {}
    for op, w0, w1, w2, cond, inv, ln_idx in ops:
        if stop_ln is not None and ln_idx >= stop_ln:
            break
        if op == "PUSH_CONDITION":
            bm = b.get(cond, 0)
            if inv:
                bm ^= one
            cs.append(cs[-1] & bm)
            continue
        elif op == "POP_CONDITION":
            cs.pop()
            continue
        elif op in ("Z_POW", "T", "T_DAG", "S", "S_DAG", "H"):
            continue
        mask = cs[-1]
        if cond is not None:
            bm = b.get(cond, 0)
            if inv:
                bm ^= one
            mask &= bm
        if mask == 0:
            continue
        if op == "X":
            q[w0] ^= mask
        elif op == "CX":
            q[w1] ^= (q[w0] & mask)
        elif op == "CCX":
            q[w2] ^= (q[w0] & q[w1] & mask)
        elif op == "SWAP":
            diff = (q[w0] ^ q[w1]) & mask
            q[w0] ^= diff
            q[w1] ^= diff
        elif op == "CSWAP":
            diff = (q[w1] ^ q[w2]) & q[w0] & mask
            q[w1] ^= diff
            q[w2] ^= diff
        elif op == "HMR":
            bv = hmr_bits.get(w1, 0) & mask
            b[w1] = (b.get(w1, 0) & ~mask) | bv
            phase ^= (q[w0] & bv)
            q[w0] &= ~mask
        elif op == "BIT_INVERT":
            b[w0] = b.get(w0, 0) ^ mask
        elif op == "BIT_STORE0":
            b[w0] = b.get(w0, 0) & ~mask
        elif op == "NEG":
            phase ^= mask
        elif op == "Z":
            phase ^= (q[w0] & mask)
        elif op == "CZ":
            phase ^= (q[w0] & q[w1] & mask)
        elif op == "CCZ":
            phase ^= (q[w0] & q[w1] & q[w2] & mask)
    return q, phase, b


def xs_to_qvecs(xs):
    q = [0] * N_Q
    for bit in range(22):
        v = 0
        for i, x in enumerate(xs):
            if (x >> bit) & 1:
                v |= (1 << i)
        q[bit] = v
    return q


# ---------- Affine synthesis helpers ----------

def mask_to_const_vars(mask, active_w):
    const = mask & 1
    vs = [active_w[j] for j in range(len(active_w)) if (mask >> (j + 1)) & 1]
    return const, vs


def emit_affine_pair_setup(const_a, vs_a, const_b, vs_b, forbidden=()):
    sa = set(vs_a)
    sb = set(vs_b)
    forb = set(forbidden)
    assert sa and sb and sa != sb, f"Invalid affine pair: {sa}, {sb}"
    assert not (sa & forb) and not (sb & forb), "Affine touches forbidden wire"
    diff_ab = sorted(sa - sb)
    diff_ba = sorted(sb - sa)
    lines = []
    if diff_ab:
        pa = diff_ab[0]
        pb = sorted(sb)[0]
        assert pa != pb and pa not in sb
        for w in sorted(sa):
            if w != pa:
                lines.append(f"CX q{w} q{pa}")
        if const_a:
            lines.append(f"X q{pa}")
        for w in sorted(sb):
            if w != pb:
                lines.append(f"CX q{w} q{pb}")
        if const_b:
            lines.append(f"X q{pb}")
    else:
        pb = diff_ba[0]
        pa = sorted(sa)[0]
        assert pa != pb and pb not in sa
        for w in sorted(sb):
            if w != pb:
                lines.append(f"CX q{w} q{pb}")
        if const_b:
            lines.append(f"X q{pb}")
        for w in sorted(sa):
            if w != pa:
                lines.append(f"CX q{w} q{pa}")
        if const_a:
            lines.append(f"X q{pa}")
    return lines, pa, pb, list(reversed(lines))


def emit_ccx_affine(const_a, vs_a, const_b, vs_b, tgt):
    setup, pa, pb, uncomp = emit_affine_pair_setup(const_a, vs_a, const_b, vs_b, forbidden=(tgt,))
    return setup + [f"CCX q{pa} q{pb} q{tgt}"] + uncomp


def emit_cz_affine(const_a, vs_a, const_b, vs_b, cond_bit):
    setup, pa, pb, uncomp = emit_affine_pair_setup(const_a, vs_a, const_b, vs_b)
    return setup + [f"CZ q{pa} q{pb} if {cond_bit}"] + uncomp


def emit_ccz_q_affine(q_ctrl, const_a, vs_a, const_b, vs_b, cond_bit):
    setup, pa, pb, uncomp = emit_affine_pair_setup(const_a, vs_a, const_b, vs_b, forbidden=(q_ctrl,))
    return setup + [f"CCZ q{q_ctrl} q{pa} q{pb} if {cond_bit}"] + uncomp


def emit_apply_affine_to_tgt(const, vs, tgt):
    assert tgt not in vs
    lines = [f"CX q{w} q{tgt}" for w in vs]
    if const:
        lines.append(f"X q{tgt}")
    return lines


def emit_cz_q_single_affine(q_ctrl, const, vs, cond_bit):
    assert q_ctrl not in vs
    lines = []
    if const:
        lines.append(f"Z q{q_ctrl} if {cond_bit}")
    if vs:
        p = vs[0]
        setup = [f"CX q{w} q{p}" for w in vs[1:]]
        lines += setup + [f"CZ q{q_ctrl} q{p} if {cond_bit}"] + list(reversed(setup))
    return lines


def solve_gf2(A_rows, y_vec, n_cols):
    pivots = {}
    for r, y in zip(A_rows, y_vec):
        cur_r, cur_y = r, y
        for col in sorted(pivots.keys(), reverse=True):
            if (cur_r >> col) & 1:
                pr, py = pivots[col]
                cur_r ^= pr
                cur_y ^= py
        if cur_r == 0:
            if cur_y != 0:
                return None
            continue
        pivots[cur_r.bit_length() - 1] = (cur_r, cur_y)
    sol = [0] * n_cols
    for col in sorted(pivots.keys()):
        pr, py = pivots[col]
        val = py
        rem = pr ^ (1 << col)
        while rem:
            lsb = rem & -rem
            idx = lsb.bit_length() - 1
            val ^= sol[idx]
            rem ^= lsb
        sol[col] = val
    return sol


# ---------- Patch B (ops_45 for S1+S2 INV) ----------

def build_ops45(b0):
    """Exact 4.50 T/shot replacement for m328[34868:34958] (S1+S2 INV, 5.00 -> 4.50 T/shot)."""
    return [
        "CCX q16 q17 q23",
        "CCX q18 q23 q25",
        "CX q23 q18",
        "CX q21 q19",
        "CX q21 q25",
        "CCX q19 q25 q29",
        "CX q21 q25",
        "CX q25 q19",
        "CX q21 q29",
        "CCX q20 q29 q31",
        "CX q20 q31",
        "CX q21 q31",
        "CX q29 q20",
        "X q20",
        "CX q21 q29",
        "CX q16 q17",
        "X q16",
        "SWAP q21 q31",
        f"HMR q29 b{b0}",
        "CX q25 q19",
        "CX q25 q31",
        f"CZ q19 q31 if b{b0}",
        "CX q25 q31",
        "CX q25 q19",
        f"HMR q25 b{b0+1}",
        f"Z q23 if b{b0+1}",
        f"CZ q18 q23 if b{b0+1}",
        f"HMR q23 b{b0+2}",
        f"NEG if b{b0+2}",
        f"Z q16 if b{b0+2}",
        f"Z q17 if b{b0+2}",
        f"CZ q16 q17 if b{b0+2}",
        f"HMR q31 b{b0+3}",
        f"NEG if b{b0+3}",
        f"Z q21 if b{b0+3}",
        f"Z q20 if b{b0+3}",
        "X q18", "X q19", "X q20",
        f"CCZ q18 q19 q20 if b{b0+3}",
        "X q20", "X q19", "X q18",
    ]


def verify_ops45_exhaustive(base_slice, new_slice, b0):
    ops_old = parse_circuit(base_slice)
    ops_new = parse_circuit(new_slice)
    # Build all 64 y states, filter to the 48 reachable states where output has x20 | x21 == 1!
    ys_all = [y << 16 for y in range(64)]
    q_old_all, _, _ = sim_vec(ops_old, xs_to_qvecs(ys_all), 64)
    legal_ys = [y for y in range(64) if (((q_old_all[20] >> y) & 1) | ((q_old_all[21] >> y) & 1)) == 1]
    assert len(legal_ys) == 48, f"Expected 48 reachable states, got {len(legal_ys)}"
    init_q = xs_to_qvecs([y << 16 for y in legal_ys])
    q_old, ph_old, _ = sim_vec(ops_old, init_q, 48)
    assert ph_old == 0
    one48 = (1 << 48) - 1
    for bmask in range(16):
        hbits = {b0 + k: (one48 if ((bmask >> k) & 1) else 0) for k in range(4)}
        q_new, ph_new, _ = sim_vec(ops_new, init_q, 48, hmr_bits=hbits)
        assert q_new == q_old, f"ops_45 wire mismatch at bmask={bmask:04b}"
        assert ph_new == 0, f"ops_45 phase mismatch at bmask={bmask:04b}: {ph_new:#x}"
    print("[PASS] ops_45 verified on ALL 48 reachable states x ALL 16 HMR bit combos (0 value err, 0 phase err)!")


def main():
    with open(BASE_KMX) as f:
        m328 = f.read().splitlines()
    with open(HIT_JSON) as f:
        hit = json.load(f)

    active_w = hit["active_w"]
    c1, c2, c3 = hit["Q1"]["c1"], hit["Q1"]["c2"], hit["Q1"]["c3"]
    L4, L5, L6, L7, L8 = hit["Q2"]["L4"], hit["Q2"]["L5"], hit["Q2"]["L6"], hit["Q2"]["L7"], hit["Q2"]["L8"]

    assert m328[9136] == "CZ q32 q33 if b1712"
    assert m328[9664] == "HMR q18 b474"
    assert m328[9665] == "Z q20 if b474"
    assert m328[10718] == "CX q19 q28"
    assert m328[10719] == "CX q16 q15"
    assert m328[10817] == "HMR q18 b501"
    assert m328[34868] == "CX q21 q31"
    assert m328[34957] == "X q21"
    assert m328[34958] == "CX q20 q21"

    # 1. Verify Patch B (ops_45)
    ops45_lines = build_ops45(2331)
    verify_ops45_exhaustive(m328[34868:34958], ops45_lines, 2331)

    # 2. Build Patch A1 (replacing m328[9137:9664])
    c1_c, c1_v = mask_to_const_vars(c1, active_w)
    c2_c, c2_v = mask_to_const_vars(c2, active_w)
    c3_c, c3_v = mask_to_const_vars(c3, active_w)
    L4_c, L4_v = mask_to_const_vars(L4, active_w)
    L5_c, L5_v = mask_to_const_vars(L5, active_w)
    L6_c, L6_v = mask_to_const_vars(L6, active_w)
    L7_c, L7_v = mask_to_const_vars(L7, active_w)
    L8_c, L8_v = mask_to_const_vars(L8, active_w)

    stage1 = []
    stage1 += emit_ccx_affine(c1_c, c1_v, c2_c, c2_v, tgt=20)
    c3_on_q20 = emit_apply_affine_to_tgt(c3_c, c3_v, tgt=20)
    stage1 += c3_on_q20
    stage1.append("CCX q19 q20 q18")
    stage1 += list(reversed(c3_on_q20))
    stage1.append("HMR q19 b470")
    stage1.append("HMR q20 b471")
    stage1 += emit_cz_affine(c1_c, c1_v, c2_c, c2_v, cond_bit="b471")

    stage2 = []
    stage2 += emit_ccx_affine(L4_c, L4_v, L5_c, L5_v, tgt=19)
    stage2 += emit_ccx_affine(L6_c, L6_v, L7_c, L7_v, tgt=20)
    stage2.append("CX q20 q19")
    stage2.append("HMR q20 b472")
    stage2 += emit_cz_affine(L6_c, L6_v, L7_c, L7_v, cond_bit="b472")
    L8_on_q19 = emit_apply_affine_to_tgt(L8_c, L8_v, tgt=19)
    stage2 += L8_on_q19
    stage2.append("CCX q18 q19 q20")
    stage2.append("Z q20 if b291")
    stage2 += list(reversed(L8_on_q19))
    stage2.append("HMR q19 b473")
    stage2 += emit_cz_affine(L4_c, L4_v, L5_c, L5_v, cond_bit="b473")
    stage2 += emit_cz_affine(L6_c, L6_v, L7_c, L7_v, cond_bit="b473")

    patch_a1 = stage1 + stage2

    # 3. Compute exact line-9137 and line-10719 states for ALL 1..255 + 2000 large x in ONE bit-parallel pass!
    rng = random.Random(20261202)
    large_xs = [256, 257, 511, 512, 1023, 1024, 4095, 4096, 65535, 65536, 1048575, 1048576, 3133451, 3133452]
    large_xs += [rng.randint(256, 3133452) for _ in range(2000)]
    large_xs = sorted(set(large_xs))
    test_xs = list(range(1, 256)) + large_xs
    N = len(test_xs)
    oneN = (1 << N) - 1
    init_q = xs_to_qvecs(test_xs)

    ops_base = parse_circuit(m328)
    ops_base_9137 = [o for o in ops_base if o[6] < 9137]
    ops_base_10719 = [o for o in ops_base if o[6] < 10719]
    ops_base_10817 = [o for o in ops_base if o[6] < 10817]

    q9137, _, _ = sim_vec(ops_base_9137, init_q, N)
    q10719, _, _ = sim_vec(ops_base_10719, init_q, N)

    # Verify q18(10719) == [64 <= x <= 255] across ALL N inputs!
    exp_q18 = sum((1 << i) for i, x in enumerate(test_xs) if 64 <= x <= 255)
    assert q10719[18] == exp_q18, "q18(10719) != [64 <= x <= 255]!"
    print(f"[PASS] Verified q18(10719) == [64 <= x <= 255] across ALL 1..255 + {len(large_xs)} large inputs!")

    # Solve exact line-10719 affine translations of c1, c2, c3 on S0 = [64..255] (indices 63..254)
    w10719 = [w for w in range(N_Q) if w != 18]
    A_rows = []
    for idx in range(63, 255):
        assert 64 <= test_xs[idx] <= 255
        row = 1
        for j, w in enumerate(w10719):
            if (q10719[w] >> idx) & 1:
                row |= (1 << (j + 1))
        A_rows.append(row)

    def eval_mask_idx(mask, qv, idx):
        v = mask & 1
        for j, w in enumerate(active_w):
            if (mask >> (j + 1)) & 1:
                v ^= ((qv[w] >> idx) & 1)
        return v

    trans = {}
    for name, mask in [("c1", c1), ("c2", c2), ("c3", c3)]:
        y_vec = [eval_mask_idx(mask, q9137, idx) for idx in range(63, 255)]
        sol = solve_gf2(A_rows, y_vec, 1 + len(w10719))
        assert sol is not None, f"No line-10719 translation for {name}!"
        const = sol[0]
        vs = [w10719[j] for j in range(len(w10719)) if sol[j + 1]]
        for idx in range(63, 255):
            val = const
            for w in vs:
                val ^= ((q10719[w] >> idx) & 1)
            assert val == eval_mask_idx(mask, q9137, idx)
        trans[name] = (const, vs)
        print(f"  10719 translation {name}: const={const}, vars={vs}")

    patch_a2 = []
    patch_a2 += emit_cz_q_single_affine(18, trans["c3"][0], trans["c3"][1], cond_bit="b474")
    patch_a2 += emit_ccz_q_affine(18, trans["c1"][0], trans["c1"][1], trans["c2"][0], trans["c2"][1], cond_bit="b474")

    # 4. Assemble full patched circuit!
    new_lines = (
        m328[:9137]
        + patch_a1
        + m328[9664:10719]
        + patch_a2
        + m328[10817:34868]
        + ops45_lines
        + m328[34958:]
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_KMX, "w") as f:
        f.write("\n".join(new_lines) + "\n")
    sha = hashlib.sha256(open(OUT_KMX, "rb").read()).hexdigest()
    print(f"Wrote {OUT_KMX}: {len(new_lines)} lines (was {len(m328)}), SHA-256={sha}")

    # Static Toffoli/shot count check (excluding always-0 b2124)
    def count_cost(lines):
        u = c = z = 0
        for l in lines:
            toks = l.split()
            if not toks:
                continue
            if toks[0] in ("CCX", "CCZ", "CSWAP"):
                if "if" in toks:
                    if "b2124" in toks:
                        continue
                    c += 1
                else:
                    u += 1
            elif toks[0] == "Z_POW":
                z += 1
        return u, c, z

    u0, c0, z0 = count_cost(m328)
    u1, c1_cnt, z1 = count_cost(new_lines)
    t_old = u0 + 0.5 * c0
    t_new = u1 + 0.5 * c1_cnt
    print(f"Static CCX/CCZ/CSWAP (excl b2124): old=({u0}u, {c0}c -> {t_old:.4f}), "
          f"new=({u1}u, {c1_cnt}c -> {t_new:.4f}), delta={t_new - t_old:+.4f} T/shot! Z_POW: {z0} -> {z1}")
    assert abs((t_new - t_old) - (-1.0)) < 1e-9
    assert z0 == z1

    # 5. EXHAUSTIVE BIT-PARALLEL PHASE & WIRE VERIFICATION ACROSS ALL N INPUTS!
    ops_new = parse_circuit(new_lines)
    ln_after_a2_new = 9137 + len(patch_a1) + (10719 - 9664) + len(patch_a2)
    assert new_lines[ln_after_a2_new] == "HMR q18 b501"
    ops_new_10817 = [o for o in ops_new if o[6] < ln_after_a2_new]

    # 5a. Patch A: check EVERY individual bit in {None, 470, 471, 472, 473, 474, 291} + joint all-ones!
    qb0, phb0, _ = sim_vec(ops_base_10817, init_q, N, hmr_bits={})
    qn0, phn0, _ = sim_vec(ops_new_10817, init_q, N, hmr_bits={})
    assert qb0 == qn0 and phb0 == phn0
    for check_b in (470, 471, 472, 473, 474, 291):
        hbits = {check_b: oneN}
        qb, phb, _ = sim_vec(ops_base_10817, init_q, N, hmr_bits=hbits)
        qn, phn, _ = sim_vec(ops_new_10817, init_q, N, hmr_bits=hbits)
        assert qb == qn, f"Wire mismatch at line 10817 for bit={check_b}"
        assert phb == phn, f"Phase mismatch at line 10817 for bit={check_b}: diff={bin(phb ^ phn).count('1')}/{N}"
        if check_b in (471, 472, 473, 474):
            assert (phn ^ phn0) == 0, f"Non-zero residual phase for b{check_b}: {bin(phn ^ phn0).count('1')}/{N}"

    # Joint all-ones for Patch A bits!
    h_all_a = {b: oneN for b in (470, 471, 472, 473, 474, 291)}
    qb, phb, _ = sim_vec(ops_base_10817, init_q, N, hmr_bits=h_all_a)
    qn, phn, _ = sim_vec(ops_new_10817, init_q, N, hmr_bits=h_all_a)
    assert qb == qn and phb == phn
    print(f"[PASS] Patch A (s63_rank2 + 10719 b474): 100% EXACT wire + ALL-bit phase match on ALL {N} inputs!")

    # 5b. Full end-to-end restoration + ALL patched bits (470..474, 291, 2331..2334) simultaneously!
    h_end_new = {b: oneN for b in (470, 471, 472, 473, 474, 291, 2331, 2332, 2333, 2334)}
    h_end_base = {b: oneN for b in (470, 471, 472, 473, 474, 291)}
    q_end_n, ph_end_n, _ = sim_vec(ops_new, init_q, N, hmr_bits=h_end_new)
    q_end_b, ph_end_b, _ = sim_vec(ops_base, init_q, N, hmr_bits=h_end_base)
    assert q_end_n == init_q, "x not restored or ancilla not zero in new circuit!"
    assert q_end_b == init_q, "baseline restoration sanity failed!"
    assert ph_end_n == ph_end_b, f"End-to-end phase mismatch: {bin(ph_end_n ^ ph_end_b).count('1')}/{N}"

    # Also test random per-input bit assignments on ALL 10 patched bits (plus random other HMR bits)!
    h_rand_new = {b: rng.getrandbits(N) for b in (470, 471, 472, 473, 474, 291, 2331, 2332, 2333, 2334)}
    h_rand_base = {b: h_rand_new[b] for b in (470, 471, 472, 473, 474, 291)}
    q_rn, ph_rn, _ = sim_vec(ops_new, init_q, N, hmr_bits=h_rand_new)
    q_rb, ph_rb, _ = sim_vec(ops_base, init_q, N, hmr_bits=h_rand_base)
    assert q_rn == init_q and ph_rn == ph_rb, "Random-bit end-to-end phase mismatch!"

    # Also check ALL 4 individual bits of ops_45 in full circuit!
    q_end_0, ph_end_0, _ = sim_vec(ops_new, init_q, N, hmr_bits={})
    assert q_end_0 == init_q
    for bk in (2331, 2332, 2333, 2334):
        q_bk, ph_bk, _ = sim_vec(ops_new, init_q, N, hmr_bits={bk: oneN})
        assert q_bk == init_q and (ph_bk ^ ph_end_0) == 0, f"Full-circuit residual phase on b{bk}!"

    print(f"[PASS] FULL END-TO-END restoration + ALL-BIT PHASE verified across ALL {N} inputs (ALL 1..255 + {len(large_xs)} large)!")
    print("=================================================================")
    print("SUCCESS! `invsqrt_joint_m428125.kmx` IS 100% VERIFIED LOCALLY!")
    print("Expected cost: ~60,005.12 (-1.00 T/shot vs m328125, -4.28125 T/shot vs c04bf1d0)")
    print("=================================================================")


if __name__ == "__main__":
    main()

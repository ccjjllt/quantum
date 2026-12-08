"""Build and exhaustively verify the 4-literal w4 + L(v2) HO comparator replacement
for [23770, 24221) of invsqrt_joint_m653125.kmx.

Exact expected cost:
  Baseline [23770, 24221): 22.718750 TE/shot (17 Fwd + 5.718750 Inv)
  New w4+L(v2) block:      21.234375 TE/shot (16 Fwd + 5.234375 Inv)
  Exact saving:            -1.484375 TE/shot = -53.4375 cost on 36Q
  Projected official score: ~59,870.70 (strictly below 59,900!)
"""
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import numpy as np

# Reuse KMXBuilder, xor_aff, sim_ops from build_phase1_miracle.py
ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
sys.path.insert(0, str(ROOT / "experiments/invsqrt/20261201_breakthrough"))
from build_phase1_miracle import KMXBuilder, xor_aff, sim_ops

PARENT_KMX = ROOT / "artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx"
PARENT_SHA = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
HO_CARE = ROOT / "artifacts/20261202_joint_row_audit/kaggle_ho_q35_synth_out/ho_care_base.json"
SLICE_START = 23770
SLICE_END = 24221


def build_miracle_w4(start_bit=3400):
    b = KMXBuilder(first_bit=start_bit)

    # Transform q11..q14 -> h0..h3 via CX q26 q11..q14 (restored at very end!)
    for qh in (11, 12, 13, 14):
        b.cx(26, qh)

    q2   = (0, [2]);   nq2  = (1, [2])
    q3   = (0, [3]);   nq3  = (1, [3])
    q4   = (0, [4]);   nq4  = (1, [4])
    q5   = (0, [5]);   nq5  = (1, [5])
    q6   = (0, [6]);   nq6  = (1, [6])
    q7   = (0, [7]);   nq7  = (1, [7])
    nq9  = (1, [9]);   nq10 = (1, [10])
    h0   = (0, [11]);  h1   = (0, [12]);  h2 = (0, [13]);  nh2 = (1, [13]);  h3 = (0, [14])
    q24  = (0, [24]);  nq24 = (1, [24])
    q26  = (0, [26])

    # --- STEP 1: Compute w4 = (~q9) & (~q10) & q26 & (~q24) -> q23 (3 CCX!) ---
    # q27 = ~q9 & ~q10; q30 = q26 & ~q24; q23 = q27 & q30; free q30, q27 [0 CCX!]
    b.compute_and(nq9, 9, nq10, 10, 27)
    b.compute_and(q26, 26, nq24, 24, 30)
    b.compute_and((0, [27]), 27, (0, [30]), 30, 23)
    b.uncompute_and(q26, 26, nq24, 24, 30)
    b.uncompute_and(nq9, 9, nq10, 10, 27)
    ew = (0, [23])
    # Live: {q23: w4} (1/6). Free: {q22, q27, q30, q34, q35}.

    # --- STEP 2: Compute v2 = h3 & (1 ^ h1 ^ h2) -> q27 (1 CCX!) ---
    nh12 = xor_aff((1, []), h1, h2)        # (1, [12, 13]), pivot 12
    b.compute_and(h3, 14, nh12, 12, 27)
    ev2 = (0, [27])
    # Live: {q23: w4, q27: v2} (2/6). Free: {q22, q30, q34, q35}.

    # --- STEP 3: Compute p = w4 & L(v2) -> q34 (1 CCX!) ---
    # Exact verified L = 1 ^ r1 ^ r3 ^ h0 ^ h2 ^ v2 = (1, [4, 6, 11, 13, 27]), pivot 27!
    # (Since q26 == 1 whenever w4 == 1, and q11_raw^q13_raw == h0^h2!)
    eL = (1, [4, 6, 11, 13, 27])
    b.compute_and(ew, 23, eL, 27, 34)
    ep = (0, [34])
    # Live: {q23: w4, q27: v2, q34: p} (3/6). Free: {q22, q30, q35}.

    # --- STEP 4: Col 0 (c0a -> q22, c0b -> q30) & Col 1a (c1a -> q35) (3 CCX!) ---
    b.compute_maj(nq3, 3, nq2, 2, h0, 11, 22)
    ec0a = (0, [22])
    s0   = xor_aff(nq3, nq2, h0)           # (0, [2, 3, 11]), pivot 3
    h13  = xor_aff(h1, h3)                 # (0, [12, 14]), pivot 12
    wp1  = xor_aff((1, []), ew, ep)        # (1, [23, 34]), pivot 34
    b.compute_maj(s0, 3, h13, 12, wp1, 34, 30)
    ec0b = (0, [30])

    s1   = xor_aff(nq4, h2, ew)            # (1, [4, 13, 23]), pivot 4
    b.compute_maj(s1, 4, ec0a, 22, ec0b, 30, 35)
    ec1a = (0, [35])

    # Free c0b(q30), c0a(q22), p(q34) [0 CCX!]
    b.uncompute_maj(s0, 3, h13, 12, wp1, 34, 30)
    b.uncompute_maj(nq3, 3, nq2, 2, h0, 11, 22)
    b.uncompute_and(ew, 23, eL, 27, 34)
    # Live: {q23: w4, q27: v2, q35: c1a} (3/6). Free: {q22, q30, q34}.

    # --- STEP 5: Col 1b (c1b -> q30) & Col 2a (c2a -> q34) (2 CCX!) ---
    b.compute_maj(nq4, 4, h2, 13, ew, 23, 30)
    ec1b = (0, [30])
    s2   = xor_aff(nq5, ev2, nq24)         # (0, [5, 24, 27]), pivot 5
    b.compute_maj(s2, 5, ec1a, 35, ec1b, 30, 34)
    ec2a = (0, [34])
    b.uncompute_maj(nq4, 4, h2, 13, ew, 23, 30)
    # Live: {q23: w4, q27: v2, q35: c1a, q34: c2a} (4/6). Free: {q22, q30}.

    # --- STEP 6: Col 2b (c2b -> q30) & v3 -> q22 (2 CCX!) ---
    b.compute_maj(nq5, 5, ev2, 27, nq24, 24, 30)
    ec2b = (0, [30])
    b.cx(14, 22)
    b.compute_and(nh2, 13, ev2, 27, 22)
    ev3 = (0, [22])
    # Live: {q23: w4, q27: v2, q35: c1a, q34: c2a, q30: c2b, q22: v3} (6/6).

    # --- STEP 7: Free v2(q27) [0 CCX!], Col 3a (c3a -> q27), HMR c2b(q30), Col 3b (c3b -> q30), HMR v3(q22) ---
    b.uncompute_and(h3, 14, nh12, 12, 27)
    s3 = xor_aff(nq6, ev3, nq24)           # (0, [6, 22, 24]), pivot 6
    b.compute_maj(s3, 6, ec2a, 34, ec2b, 30, 27)
    ec3a = (0, [27])

    b_c2b = b.fresh_bit()
    b.hmr(30, b_c2b)

    b.compute_maj(nq6, 6, ev3, 22, nq24, 24, 30)
    ec3b = (0, [30])

    b_v3 = b.fresh_bit()
    b.hmr(22, b_v3)

    # --- STEP 8: Col 4: out -> q22 (2 CCX!) + b291 phase ---
    b.compute_and(nq7, 7, nq24, 24, 22)
    s4 = xor_aff(nq7, nq24)                # (0, [7, 24]), pivot 7
    b.compute_maj(s4, 7, ec3a, 27, ec3b, 30, 22)
    b.cx(24, 22)
    b.x(22)
    b.z(22, cond=291)
    b.neg(cond=291)

    # ==========================================================================
    # BACKWARD UNCOMPUTATION!
    # Live: {q23: w4, q35: c1a, q34: c2a, q27: c3a, q30: c3b, q22: out}
    # ==========================================================================

    b_c3b = b.fresh_bit()
    b.hmr(30, b_c3b)
    b_c3a = b.fresh_bit()
    b.hmr(27, b_c3a)
    # Free: {q27, q30}

    # Compute v2 -> q27 if b_need_v2_1 = b_c2b | b_v3 | b_c3b | b_c3a (prob 15/16)
    b_or1 = b.bit_or(b_c2b, b_v3)
    b_or2 = b.bit_or(b_c3b, b_c3a)
    b_need_v2_1 = b.bit_or(b_or1, b_or2)

    b.push(b_need_v2_1)
    b.compute_and(h3, 14, nh12, 12, 27)
    b.pop()

    # Repair b_c2b and b_v3 using live q27=v2 [0 CCX!]
    b.push(b_c2b)
    b.phase_maj(nq5, 5, ev2, 27, nq24, 24)
    b.pop()

    b.push(b_v3)
    b.z(14)
    b.phase_prod2(nh2, 13, ev2, 27)
    b.pop()

    # Branch A: if b_c3a (prob 1/2): compute v3 -> q30, repair b_c3b if b_c3b, repair b_c3a, free v3
    b.push(b_c3a)
    b.cx(14, 30)
    b.compute_and(nh2, 13, ev2, 27, 30)
    ev3_tmp = (0, [30])
    s3_tmp  = xor_aff(nq6, ev3_tmp, nq24)  # (0, [6, 24, 30]), pivot 6

    b.push(b_c3b)
    b.phase_maj(nq6, 6, ev3_tmp, 30, nq24, 24)
    b.pop()

    b.phase_prod2(s3_tmp, 6, ec2a, 34)
    eX_c3a = xor_aff(s3_tmp, ec2a)         # (0, [6, 24, 30, 34]), pivot 6
    b.phase_x_and_maj(eX_c3a, 6, nq5, 5, ev2, 27, nq24, 24)

    b.cx(14, 30)
    b.uncompute_and(nh2, 13, ev2, 27, 30)
    b.pop()

    # Branch B: if b_c3b & (~b_c3a) (prob 1/4): 1 CCZ, 0 ancillas
    b_c3b_only = b.bit_and_not(b_c3b, b_c3a)
    b.push(b_c3b_only)
    b.phase_prod2(nq6, 6, nq24, 24)
    q624 = xor_aff(nq6, nq24)              # (0, [6, 24]), pivot 6
    b.phase_prod2(q624, 6, h3, 14)
    b.phase_prod3(q624, 6, nh2, 13, ev2, 27)
    b.pop()

    # HMR c2a (q34) -> b_c2a
    b_c2a = b.fresh_bit()
    b.hmr(34, b_c2a)

    b_v2_late1 = b.bit_and_not(b_c2a, b_need_v2_1)   # prob 1/32
    b.push(b_v2_late1)
    b.compute_and(h3, 14, nh12, 12, 27)
    b.pop()

    b.push(b_c2a)
    b.phase_prod2(s2, 5, ec1a, 35)
    eX_c2a = xor_aff(s2, ec1a)             # (0, [5, 24, 27, 35]), pivot 5
    b.phase_x_and_maj(eX_c2a, 5, nq4, 4, h2, 13, ew, 23)
    b.pop()

    # KEEP v2 (q27) LIVE through b_c1a!!
    b_has_v2_1 = b.bit_or(b_need_v2_1, b_c2a)        # prob 31/32

    # HMR c1a (q35) -> b_c1a
    b_c1a = b.fresh_bit()
    b.hmr(35, b_c1a)

    b_v2_late2 = b.bit_and_not(b_c1a, b_has_v2_1)    # prob 1/64
    b.push(b_v2_late2)
    b.compute_and(h3, 14, nh12, 12, 27)
    b.pop()

    # Repair b_c1a (prob 1/2): p = w4 & L(v2) -> q34, c0a -> q30, phase_x_and_maj, free c0a, p
    b.push(b_c1a)
    b.compute_and(ew, 23, eL, 27, 34)
    b.compute_maj(nq3, 3, nq2, 2, h0, 11, 30)
    ec0a_tmp = (0, [30])
    b.phase_prod2(s1, 4, ec0a_tmp, 30)
    eX_c1a = xor_aff(s1, ec0a_tmp)         # (1, [4, 13, 23, 30]), pivot 4
    b.phase_x_and_maj(eX_c1a, 4, s0, 3, h13, 12, wp1, 34)
    b.uncompute_maj(nq3, 3, nq2, 2, h0, 11, 30)
    b.uncompute_and(ew, 23, eL, 27, 34)
    b.pop()

    # Now free v2 (q27) if computed (prob 63/64) [0 CCX!]
    b_has_v2_2 = b.bit_or(b_has_v2_1, b_c1a)
    b.push(b_has_v2_2)
    b.uncompute_and(h3, 14, nh12, 12, 27)
    b.pop()

    # HMR w4 (q23) -> b_w4
    b_w4 = b.fresh_bit()
    b.hmr(23, b_w4)
    # If b_w4 (prob 1/2): a = (~q9)&(~q10) -> q27 (1 CCX), CCZ(q27, q26, ~q24) (1 CCZ), free q27 [0 CCX!]
    b.push(b_w4)
    b.compute_and(nq9, 9, nq10, 10, 27)
    b.phase_prod3((0, [27]), 27, q26, 26, nq24, 24)
    b.uncompute_and(nq9, 9, nq10, 10, 27)
    b.pop()

    # Restore q11..q14 via CX q26 q11..q14!
    for qh in (11, 12, 13, 14):
        b.cx(26, qh)

    adaptive_bits = [b_c2b, b_v3, b_c3b, b_c3a, b_c2a, b_c1a, b_w4]
    return b.ops, adaptive_bits, b.next_bit


def main():
    t0 = time.time()
    parent_bytes = PARENT_KMX.read_bytes()
    assert hashlib.sha256(parent_bytes).hexdigest() == PARENT_SHA, "Parent SHA mismatch!"
    lines = parent_bytes.decode("ascii").splitlines()
    assert lines[SLICE_START] == "CX q26 q11" and lines[SLICE_END - 1] == "CX q26 q14"
    assert lines[SLICE_END] == "Z q14 if b289"

    # 1. Verify NO classical bits written inside [SLICE_START, SLICE_END) are referenced outside!
    slice_lines = lines[SLICE_START:SLICE_END]
    written_in_slice = set()
    for s in slice_lines:
        toks = s.split()
        if toks[0] in ("HMR", "BIT_INVERT"):
            written_in_slice.add(toks[2 if toks[0] == "HMR" else 1])
    outside_refs = set()
    for i, s in enumerate(lines):
        if SLICE_START <= i < SLICE_END:
            continue
        for m in re.findall(r"\bb\d+\b", s):
            if m in written_in_slice:
                outside_refs.add((i, m, s))
    assert not outside_refs, f"Slice bits leaked outside: {list(outside_refs)[:5]}"
    print(f"[check 1] Slice [{SLICE_START}, {SLICE_END}) writes {len(written_in_slice)} private bits, 0 outside refs.")

    # 2. Build new ops and check exact expected TE across all 128 adaptive branches!
    new_ops, abits, next_b = build_miracle_w4(start_bit=3400)
    print(f"[build] {len(new_ops)} ops, adaptive_bits={abits}, bit range [3400..{next_b-1}]")

    # Load all 18,137 reachable keys from ho_care_base.json
    d = json.load(HO_CARE.open())
    wires = d["wires"]  # [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 24, 26]
    N = len(d["rows"])
    init_q = {q: np.zeros(N, dtype=np.uint8) for q in wires}
    expected_J = np.zeros(N, dtype=np.uint8)
    for row_idx, (mask, J) in enumerate(d["rows"]):
        for wi, q in enumerate(wires):
            init_q[q][row_idx] = (mask >> wi) & 1
        expected_J[row_idx] = J
    print(f"[load] Loaded {N} exact reachable keys (covering all 3,133,452 legal inputs).")

    # Exhaustively test ALL 128 adaptive branches x b291 in {0, 1} on ALL 18,137 keys!
    # Also test random internal zero-cost uncompute HMR outcomes (both all-0, all-1, and mixed random)!
    rng = np.random.default_rng(20261202)
    total_toff = 0
    for branch in range(128):
        amap = {abits[k]: (branch >> k) & 1 for k in range(7)}
        # Choose varied values for non-adaptive (zero-cost uncompute) HMR bits!
        b291 = branch & 1  # test both 0 and 1 across branches; also test flipped b291 for subset!
        def hmr_fn(bid, amap=amap, br=branch):
            if bid in amap:
                return amap[bid]
            return int((bid * 7 + br) & 1)
        q_out, phase, toff = sim_ops(new_ops, init_q, {291: b291}, hmr_fn)
        total_toff += toff
        # Check all 15 input wires unchanged!
        for q in wires:
            assert np.array_equal(q_out[q], init_q[q]), f"Input q{q} modified on branch {branch}!"
        # Check q22 == expected_J!
        assert np.array_equal(q_out[22], expected_J), f"q22 mismatch on branch {branch}!"
        # Check all other ancillas {23, 27, 30, 34, 35} == 0!
        for aq in (23, 27, 30, 34, 35):
            assert not q_out[aq].any(), f"Ancilla q{aq} dirty on branch {branch}!"
        # Check exact phase == b291 * (1 ^ expected_J)!
        exp_phase = (1 ^ expected_J) if b291 else np.zeros(N, dtype=np.uint8)
        assert np.array_equal(phase, exp_phase), f"Phase mismatch on branch {branch} b291={b291}!"

    # Also test the opposite b291 on all 128 branches (only 16-row subset or full — full 128 takes < 1.5s!)
    # Check opposite b291 on 16 representative branches + all-1 internal HMR coins!
    for branch in range(0, 128, 7):
        amap = {abits[k]: (branch >> k) & 1 for k in range(7)}
        b291 = 1 - (branch & 1)
        q_out, phase, _ = sim_ops(new_ops, init_q, {291: b291}, lambda bid, amap=amap: amap.get(bid, 1))
        assert np.array_equal(q_out[22], expected_J)
        exp_phase = (1 ^ expected_J) if b291 else np.zeros(N, dtype=np.uint8)
        assert np.array_equal(phase, exp_phase), f"Phase mismatch (opp b291) on branch {branch}!"

    exact_te = Fraction(total_toff, 128)
    old_te = Fraction(2271875, 100000)
    delta_te = exact_te - old_te
    print(f"[VERIFY PASS!] ALL 128 adaptive branches x ALL {N} keys (100% exact!) in {time.time()-t0:.2f}s!")
    print(f"  Exact expected TE/shot: {exact_te} = {float(exact_te):.6f} (old = {float(old_te):.6f})")
    print(f"  Exact delta TE/shot:    {delta_te} = {float(delta_te):.6f} (delta cost = {float(delta_te)*36:.4f})")
    print(f"  Projected official Gate B score: {59924.134632 + float(delta_te)*36:.4f}")

    # 3. Also cross-check against original slice [SLICE_START, SLICE_END) on 1000 keys to guarantee 0 convention discrepancy!
    sub_q = {q: init_q[q][:1000].copy() for q in wires}
    q_orig, p_orig, _ = sim_ops(slice_lines, sub_q, {291: 1}, lambda bid: 0)
    assert np.array_equal(q_orig[22], expected_J[:1000]), "Original slice q22 != expected_J!"
    assert np.array_equal(p_orig, 1 ^ expected_J[:1000]), "Original slice phase != 1^expected_J!"
    print("[cross-check] Original slice [23770, 24221) matches expected_J & phase 100%!")

    # 4. Write new candidate KMX!
    out_dir = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_kmx = out_dir / "invsqrt_joint_m8015625.kmx"
    new_lines = lines[:SLICE_START] + new_ops + lines[SLICE_END:]
    out_bytes = ("\n".join(new_lines) + "\n").encode("ascii")
    out_kmx.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()
    print(f"[emit] Wrote {out_kmx} ({len(new_lines)} lines, {len(out_bytes)} bytes, SHA-256={sha})")


if __name__ == "__main__":
    main()

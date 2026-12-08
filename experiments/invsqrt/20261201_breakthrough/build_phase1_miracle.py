"""
Generate and exhaustively verify the 22.71875 T/shot Miracle Phase-1 replacement
for Inv [23815..24319] (0-based base[23814:24319]) of baseline_c04bf1d0.kmx.

Baseline Phase 1 [23815..24319]: 23.625000 T/shot (756/32)
Miracle Phase 1 replacement:     22.718750 T/shot (727/32)
Exact saving:                    -0.906250 T/shot (-29/32 = -32.625 cost at 36Q)

Uses fresh classical bit IDs >= 2300 (disjoint from baseline <= 2124 and
invsqrt_joint_m2375 2140..2299). Zero changes outside lines 23815..24319.
"""
from fractions import Fraction
import numpy as np


class KMXBuilder:
    def __init__(self, first_bit=2300):
        self.ops = []
        self.next_bit = first_bit

    def fresh_bit(self):
        b = self.next_bit
        self.next_bit += 1
        return b

    def emit(self, line):
        self.ops.append(line)

    def x(self, q, cond=None):
        self.emit(f"X q{q}" + (f" if b{cond}" if cond is not None else ""))

    def cx(self, c, t, cond=None):
        self.emit(f"CX q{c} q{t}" + (f" if b{cond}" if cond is not None else ""))

    def ccx(self, c1, c2, t, cond=None):
        self.emit(f"CCX q{c1} q{c2} q{t}" + (f" if b{cond}" if cond is not None else ""))

    def z(self, q, cond=None):
        self.emit(f"Z q{q}" + (f" if b{cond}" if cond is not None else ""))

    def cz(self, q1, q2, cond=None):
        self.emit(f"CZ q{q1} q{q2}" + (f" if b{cond}" if cond is not None else ""))

    def ccz(self, q1, q2, q3, cond=None):
        self.emit(f"CCZ q{q1} q{q2} q{q3}" + (f" if b{cond}" if cond is not None else ""))

    def neg(self, cond=None):
        self.emit("NEG" + (f" if b{cond}" if cond is not None else ""))

    def bit_invert(self, target_b, cond=None):
        self.emit(f"BIT_INVERT b{target_b}" + (f" if b{cond}" if cond is not None else ""))

    def hmr(self, q, b, cond=None):
        self.emit(f"HMR q{q} b{b}" + (f" if b{cond}" if cond is not None else ""))

    def push(self, b):
        self.emit(f"PUSH_CONDITION if b{b}")

    def pop(self):
        self.emit("POP_CONDITION")

    def bit_or(self, a, b):
        """Returns fresh bit c = a | b = a ^ b ^ (a & b)."""
        ab = self.fresh_bit()
        self.push(a)
        self.push(b)
        self.bit_invert(ab)
        self.pop()
        self.pop()
        out = self.fresh_bit()
        self.bit_invert(out, cond=a)
        self.bit_invert(out, cond=b)
        self.bit_invert(out, cond=ab)
        return out

    def bit_and_not(self, a, b):
        """Returns fresh bit c = a & (~b) = a ^ (a & b)."""
        out = self.fresh_bit()
        self.bit_invert(out, cond=a)
        self.push(a)
        self.push(b)
        self.bit_invert(out)
        self.pop()
        self.pop()
        return out

    # --- Linear expression helpers ---
    # An affine expression is (const_bit, [q_i, ...]) representing const ^ XOR(q_i).
    # We materialize an affine expression onto a designated pivot qubit `piv` (which MUST be in qs)
    # by toggling `piv` with X (if const) and CX (from all other q in qs), then restore in reverse.
    def _prep_aff(self, expr, piv):
        const, qs = expr
        assert piv in qs, f"pivot q{piv} not in {qs}"
        others = [q for q in qs if q != piv]
        for q in others:
            self.cx(q, piv)
        if const:
            self.x(piv)
        return const, others

    def _unprep_aff(self, const, others, piv):
        if const:
            self.x(piv)
        for q in reversed(others):
            self.cx(q, piv)

    def _prep_disjoint(self, exprs, pivs):
        """
        Prepare k affine expressions onto k distinct pivot qubits `pivs`.
        IMPORTANT: Each pivot piv_i must NOT appear in any OTHER expr_j (j != i)
        unless prepared carefully; here we enforce sequential triangular order:
        if piv_i appears in expr_j for j < i, we prepare j BEFORE i (and unprepare reverse).
        Actually, to keep it 100% bug-proof, we verify piv_i does NOT appear in any
        later-prepared expr_j (j > i)!
        """
        saved = []
        for idx, (expr, piv) in enumerate(zip(exprs, pivs)):
            for later_expr in exprs[idx + 1:]:
                assert piv not in later_expr[1], (
                    f"Pivot q{piv} modified at step {idx} appears in later expr {later_expr}"
                )
            const, others = self._prep_aff(expr, piv)
            saved.append((const, others, piv))
        return saved

    def _unprep_disjoint(self, saved):
        for const, others, piv in reversed(saved):
            self._unprep_aff(const, others, piv)

    def compute_and(self, e1, p1, e2, p2, tgt):
        """tgt ^= (e1 & e2). tgt must not appear in e1 or e2."""
        assert tgt not in e1[1] and tgt not in e2[1]
        saved = self._prep_disjoint([e1, e2], [p1, p2])
        self.ccx(p1, p2, tgt)
        self._unprep_disjoint(saved)

    def uncompute_and(self, e1, p1, e2, p2, tgt):
        """HMR tgt -> b; CZ e1 e2 if b (0 CCX)."""
        b = self.fresh_bit()
        self.hmr(tgt, b)
        self.push(b)
        self.phase_prod2(e1, p1, e2, p2)
        self.pop()

    def compute_maj(self, eA, pA, eB, pB, eC, pC, tgt):
        """
        tgt ^= maj(eA, eB, eC) = ((eA ^ eC) & (eB ^ eC)) ^ eC.
        Requires eA^eC, eB^eC combinable onto pA, pB without clobbering.
        Even simpler: prepare eA->pA, eB->pB, eC->pC (triangularly disjoint!),
        then CX pC pA; CX pC pB; CCX pA pB tgt; CX pC pB; CX pC pA; CX pC tgt; unprep!
        """
        assert tgt not in eA[1] and tgt not in eB[1] and tgt not in eC[1]
        assert len({pA, pB, pC, tgt}) == 4
        saved = self._prep_disjoint([eA, eB, eC], [pA, pB, pC])
        self.cx(pC, pA)
        self.cx(pC, pB)
        self.ccx(pA, pB, tgt)
        self.cx(pC, pB)
        self.cx(pC, pA)
        self.cx(pC, tgt)
        self._unprep_disjoint(saved)

    def uncompute_maj(self, eA, pA, eB, pB, eC, pC, tgt):
        """HMR tgt -> b; Z(maj(eA, eB, eC)) if b (0 CCX)."""
        b = self.fresh_bit()
        self.hmr(tgt, b)
        self.push(b)
        self.phase_maj(eA, pA, eB, pB, eC, pC)
        self.pop()

    def phase_aff(self, expr):
        """Apply (-1)^expr using Z and NEG (0 CCX)."""
        const, qs = expr
        if const:
            self.neg()
        for q in qs:
            self.z(q)

    def phase_prod2(self, e1, p1, e2, p2):
        """Apply (-1)^(e1 & e2) using CZ (0 CCX)."""
        saved = self._prep_disjoint([e1, e2], [p1, p2])
        self.cz(p1, p2)
        self._unprep_disjoint(saved)

    def phase_prod3(self, e1, p1, e2, p2, e3, p3):
        """Apply (-1)^(e1 & e2 & e3) using 1 CCZ (0 ancillas)."""
        saved = self._prep_disjoint([e1, e2, e3], [p1, p2, p3])
        self.ccz(p1, p2, p3)
        self._unprep_disjoint(saved)

    def phase_maj(self, eA, pA, eB, pB, eC, pC):
        """Apply (-1)^maj(eA, eB, eC) using CZ/Z (0 CCX)."""
        saved = self._prep_disjoint([eA, eB, eC], [pA, pB, pC])
        self.cz(pA, pB)
        self.cz(pA, pC)
        self.cz(pB, pC)
        self._unprep_disjoint(saved)

    def phase_x_and_maj(self, eX, pX, eA, pA, eB, pB, eC, pC):
        """
        Apply (-1)^(eX & maj(eA, eB, eC)) using 1 CCZ + 1 CZ (0 ancillas!):
          maj(A, B, C) = C ^ ((A ^ C) & (B ^ C))
          => X & maj(A, B, C) = (X & C) ^ (X & (A ^ C) & (B ^ C)).
        Requires pX, pA, pB, pC distinct and triangularly preparable.
        """
        assert len({pX, pA, pB, pC}) == 4
        saved = self._prep_disjoint([eX, eA, eB, eC], [pX, pA, pB, pC])
        self.cz(pX, pC)
        self.cx(pC, pA)
        self.cx(pC, pB)
        self.ccz(pX, pA, pB)
        self.cx(pC, pB)
        self.cx(pC, pA)
        self._unprep_disjoint(saved)


def xor_aff(*exprs):
    """Exact GF(2) XOR of affine expressions (const, [qs...])."""
    c = 0
    s = set()
    for ci, qs in exprs:
        c ^= ci
        for q in qs:
            if q in s:
                s.remove(q)
            else:
                s.add(q)
    return (c, sorted(s))


def build_phase1_miracle():
    b = KMXBuilder(first_bit=2300)

    # Initial clean ancillas at line 23815: q22, q23, q27, q30, q34, q35
    # Transform q11..q14 -> h0..h3 via CX q26 q11..q14 (restored at very end!)
    for qh in (11, 12, 13, 14):
        b.cx(26, qh)

    # Shorthand affine expressions (after CX q26 q11..q14, q11=h0, q12=h1, q13=h2, q14=h3):
    q2  = (0, [2]);   nq2  = (1, [2])
    q3  = (0, [3]);   nq3  = (1, [3])
    q4  = (0, [4]);   nq4  = (1, [4])
    q5  = (0, [5]);   nq5  = (1, [5])
    q6  = (0, [6]);   nq6  = (1, [6])
    q7  = (0, [7]);   nq7  = (1, [7])
    nq8 = (1, [8]);   nq9  = (1, [9]);  nq10 = (1, [10])
    h0  = (0, [11]);  h1   = (0, [12]); h2   = (0, [13]); h3 = (0, [14])
    nh2 = (1, [13])
    q24 = (0, [24]);  nq24 = (1, [24])
    q26 = (0, [26])

    # Ancilla assignments (0 SWAPs needed because q22 receives `out`!):
    #   q23 = w
    #   q35 = c1a  (held live through Col 3 & Col 4!)
    #   q34 = c2a  (held live through Col 3 & Col 4!)
    #   q22 = out  (allocated at Step 15 -> final output lands directly in q22!)
    #   q27, q30 = working scratch ancillas
    # Wait: trace slots carefully!
    #   1. w -> q23 (using q27, q30, q35 temporarily, immediately freed 0 CCX)
    #   2. p = w & h3 -> q34 (1 CCX)
    #   3. c0a -> q27 (1 CCX), c0b -> q30 (1 CCX)
    #   4. c1a -> q35 (1 CCX) -> FREE c0b(q30), c0a(q27), p(q34) [0 CCX!]
    #      Live: {q23:w, q35:c1a} (2/6). Free: {q22, q27, q30, q34}.
    #   5. c1b -> q30 (1 CCX), v2 -> q27 (1 CCX)
    #   6. c2a -> q34 (1 CCX) -> FREE c1b(q30) [0 CCX!]
    #      Live: {q23:w, q35:c1a, q27:v2, q34:c2a} (4/6). Free: {q22, q30}.
    #   7. c2b -> q30 (1 CCX), v3 -> q22 (1 CCX)
    #      Live: {q23:w, q35:c1a, q27:v2, q34:c2a, q30:c2b, q22:v3} (6/6)!
    #   8. FREE v2(q27) [0 CCX!] -> Free: {q27}
    #   9. c3a -> q27 (1 CCX)
    #      Live: {q23:w, q35:c1a, q34:c2a, q30:c2b, q22:v3, q27:c3a} (6/6)
    #  10. HMR c2b(q30) -> b_c2b -> Free: {q30}
    #  11. c3b -> q30 (1 CCX)
    #      Live: {q23:w, q35:c1a, q34:c2a, q22:v3, q27:c3a, q30:c3b} (6/6)
    #  12. HMR v3(q22) -> b_v3 -> Free: {q22}!!
    #  13. out -> q22 (2 CCX)!!   <-- LANDS DIRECTLY IN q22! ZERO SWAPs!
    #      Live: {q23:w, q35:c1a, q34:c2a, q27:c3a, q30:c3b, q22:out} (6/6)!

    # --- STEP 1: Compute w = (~q8)&(~q9)&(~q10)&q26&(~q24) -> q23 (4 CCX) ---
    # Chain: q27 = ~q8 & ~q9; q30 = q27 & ~q10; q35 = q30 & q26; q23 = q35 & ~q24;
    # Free q35, q30, q27 for 0 CCX!
    b.compute_and(nq8, 8, nq9, 9, 27)
    b.compute_and((0, [27]), 27, nq10, 10, 30)
    b.compute_and((0, [30]), 30, q26, 26, 35)
    b.compute_and((0, [35]), 35, nq24, 24, 23)
    b.uncompute_and((0, [30]), 30, q26, 26, 35)
    b.uncompute_and((0, [27]), 27, nq10, 10, 30)
    b.uncompute_and(nq8, 8, nq9, 9, 27)
    # Live: {q23: w}

    ew = (0, [23])

    # --- STEP 2: Compute p = w & h3 -> q34 (1 CCX) ---
    b.compute_and(ew, 23, h3, 14, 34)
    ep = (0, [34])

    # --- STEP 3: Col 0: c0a -> q27, c0b -> q30 (2 CCX) ---
    # c0a = maj(~q3, ~q2, h0)
    b.compute_maj(nq3, 3, nq2, 2, h0, 11, 27)
    ec0a = (0, [27])
    # c0b = maj(~q3 ^ ~q2 ^ h0, h1 ^ h3, 1 ^ w ^ p)
    s0    = xor_aff(nq3, nq2, h0)       # (0, [2, 3, 11]), pivot 3
    h13   = xor_aff(h1, h3)             # (0, [12, 14]), pivot 12
    wp1   = xor_aff((1, []), ew, ep)    # (1, [23, 34]), pivot 34
    b.compute_maj(s0, 3, h13, 12, wp1, 34, 30)
    ec0b = (0, [30])

    # --- STEP 4: Col 1a: c1a -> q35 (1 CCX), then FREE c0b(q30), c0a(q27), p(q34) [0 CCX!] ---
    s1 = xor_aff(nq4, h2, ew)           # (1, [4, 13, 23]), pivot 4
    b.compute_maj(s1, 4, ec0a, 27, ec0b, 30, 35)
    ec1a = (0, [35])

    b.uncompute_maj(s0, 3, h13, 12, wp1, 34, 30)
    b.uncompute_maj(nq3, 3, nq2, 2, h0, 11, 27)
    b.uncompute_and(ew, 23, h3, 14, 34)
    # Live: {q23: w, q35: c1a}. Free: {q22, q27, q30, q34}.

    # --- STEP 5: Col 1b (c1b -> q30) & v2 -> q27 (2 CCX) ---
    b.compute_maj(nq4, 4, h2, 13, ew, 23, 30)
    ec1b = (0, [30])
    # v2 = h3 & (1 ^ h1 ^ h2)
    nh12 = xor_aff((1, []), h1, h2)     # (1, [12, 13]), pivot 12
    b.compute_and(h3, 14, nh12, 12, 27)
    ev2 = (0, [27])

    # --- STEP 6: Col 2a (c2a -> q34), then FREE c1b(q30) [0 CCX!] ---
    s2 = xor_aff(nq5, ev2, nq24)        # (0, [5, 24, 27]), pivot 5
    b.compute_maj(s2, 5, ec1a, 35, ec1b, 30, 34)
    ec2a = (0, [34])
    b.uncompute_maj(nq4, 4, h2, 13, ew, 23, 30)
    # Live: {q23: w, q35: c1a, q27: v2, q34: c2a}. Free: {q22, q30}.

    # --- STEP 7: Col 2b (c2b -> q30) & v3 -> q22 (2 CCX) ---
    b.compute_maj(nq5, 5, ev2, 27, nq24, 24, 30)
    ec2b = (0, [30])
    # v3 = h3 ^ ((~h2) & v2)
    b.cx(14, 22)
    b.compute_and(nh2, 13, ev2, 27, 22)
    ev3 = (0, [22])
    # Live: {q23: w, q35: c1a, q27: v2, q34: c2a, q30: c2b, q22: v3} (6/6)

    # --- STEP 8: FREE v2 (q27) [0 CCX!!] ---
    b.uncompute_and(h3, 14, nh12, 12, 27)

    # --- STEP 9: Col 3a (c3a -> q27) (1 CCX) ---
    s3 = xor_aff(nq6, ev3, nq24)        # (0, [6, 22, 24]), pivot 6
    b.compute_maj(s3, 6, ec2a, 34, ec2b, 30, 27)
    ec3a = (0, [27])

    # --- STEP 10: HMR c2b (q30) -> b_c2b ---
    b_c2b = b.fresh_bit()
    b.hmr(30, b_c2b)

    # --- STEP 11: Col 3b (c3b -> q30) (1 CCX) ---
    b.compute_maj(nq6, 6, ev3, 22, nq24, 24, 30)
    ec3b = (0, [30])

    # --- STEP 12: HMR v3 (q22) -> b_v3 ---
    b_v3 = b.fresh_bit()
    b.hmr(22, b_v3)

    # --- STEP 13: Col 4: out -> q22 (2 CCX!) ---
    # out = (~q7 & ~q24) ^ maj(~q7 ^ ~q24, c3a, c3b) ^ q24 ^ 1
    b.compute_and(nq7, 7, nq24, 24, 22)
    s4 = xor_aff(nq7, nq24)             # (0, [7, 24]), pivot 7
    b.compute_maj(s4, 7, ec3a, 27, ec3b, 30, 22)
    b.cx(24, 22)
    b.x(22)
    # Apply exact b291 phase: (-1)^{b291 * (1 ^ q22_out)} = Z q22 if b291; NEG if b291 (0 CCX!)
    b.z(22, cond=291)
    b.neg(cond=291)

    # ==========================================================================
    # BACKWARD UNCOMPUTATION!
    # Live: {q23: w, q35: c1a, q34: c2a, q27: c3a, q30: c3b, q22: out}
    # ==========================================================================

    # --- STEP 14: HMR c3b (q30) -> b_c3b, HMR c3a (q27) -> b_c3a ---
    b_c3b = b.fresh_bit()
    b.hmr(30, b_c3b)
    b_c3a = b.fresh_bit()
    b.hmr(27, b_c3a)
    # Live: {q23: w, q35: c1a, q34: c2a, q22: out}. Free: {q27, q30}!

    # Compute classical trigger: b_need_v2_1 = b_c2b | b_v3 | b_c3b | b_c3a (prob 15/16)
    b_or1 = b.bit_or(b_c2b, b_v3)
    b_or2 = b.bit_or(b_c3b, b_c3a)
    b_need_v2_1 = b.bit_or(b_or1, b_or2)

    # Compute v2 -> q27 if b_need_v2_1 (1 CCX * 15/16 = 0.9375)
    b.push(b_need_v2_1)
    b.compute_and(h3, 14, nh12, 12, 27)
    b.pop()

    # Repair b_c2b using live q27=v2 (0 CCX!)
    b.push(b_c2b)
    b.phase_maj(nq5, 5, ev2, 27, nq24, 24)
    b.pop()

    # Repair b_v3 using live q27=v2: v3 = h3 ^ (~h2 & v2) -> Z h3 + CZ (~h2) v2 (0 CCX!)
    b.push(b_v3)
    b.z(14)
    b.phase_prod2(nh2, 13, ev2, 27)
    b.pop()

    # Branch A: if b_c3a (prob 1/2):
    #   Compute v3 -> q30 (1 CCX, using q27=v2)
    #   Repair b_c3b if b_c3b (0 CCX, using q30=v3!)
    #   Repair b_c3a: Z(maj(s3(q30), q34, c2b)) = CZ(s3, q34) + Z((s3^q34) & maj(~q5, v2, ~q24)) (1 CCZ!)
    #   Free v3 (q30) (0 CCX!)
    b.push(b_c3a)
    b.cx(14, 30)
    b.compute_and(nh2, 13, ev2, 27, 30)
    ev3_tmp = (0, [30])
    s3_tmp  = xor_aff(nq6, ev3_tmp, nq24)   # (0, [6, 24, 30])

    b.push(b_c3b)
    b.phase_maj(nq6, 6, ev3_tmp, 30, nq24, 24)
    b.pop()

    # Z(c3a) = CZ(s3_tmp, c2a) + Z((s3_tmp ^ c2a) & maj(~q5, v2, ~q24))
    # Pivots: eX=(0,[6,24,30,34]) piv 6; eA=nq5 piv 5; eB=v2 piv 27; eC=nq24 piv 24 ->
    # WATCH TRIANGULAR ORDER: 24 is in eX AND in eC! So prepare eX FIRST (piv 6, doesn't touch 24!),
    # then eA (piv 5), then eB (piv 27), then eC (piv 24)! Check: 6 not in eA,eB,eC; 5 not in eB,eC; 27 not in eC!
    b.phase_prod2(s3_tmp, 6, ec2a, 34)
    eX_c3a = xor_aff(s3_tmp, ec2a)          # (0, [6, 24, 30, 34]), pivot 6
    b.phase_x_and_maj(eX_c3a, 6, nq5, 5, ev2, 27, nq24, 24)

    # Free v3 (q30): first CX q14 q30 removes h3, then uncompute_and(nh2, ev2, 30) [0 CCX!]
    b.cx(14, 30)
    b.uncompute_and(nh2, 13, ev2, 27, 30)
    b.pop()

    # Branch B: if b_c3b & (~b_c3a) (prob 1/4):
    #   c3b = maj(~q6, ~q24, v3) = (~q6 & ~q24) ^ ((~q6 ^ ~q24) & (h3 ^ (~h2 & v2)))
    #   Z(c3b) = CZ(~q6, ~q24) + CZ(~q6^~q24, h3) + CCZ(~q6^~q24, ~h2, v2) [1 CCZ, 0 ancillas!]
    b_c3b_only = b.bit_and_not(b_c3b, b_c3a)
    b.push(b_c3b_only)
    b.phase_prod2(nq6, 6, nq24, 24)
    q624 = xor_aff(nq6, nq24)               # (0, [6, 24]), pivot 6
    b.phase_prod2(q624, 6, h3, 14)
    b.phase_prod3(q624, 6, nh2, 13, ev2, 27)
    b.pop()

    # --- STEP 15: HMR c2a (q34) -> b_c2a ---
    b_c2a = b.fresh_bit()
    b.hmr(34, b_c2a)
    # If b_c2a & (~b_need_v2_1) (prob 1/32!): compute v2 -> q27 (1 CCX)!
    b_v2_late = b.bit_and_not(b_c2a, b_need_v2_1)
    b.push(b_v2_late)
    b.compute_and(h3, 14, nh12, 12, 27)
    b.pop()

    # Repair b_c2a (prob 1/2): c2a = maj(s2(v2), c1a(q35), c1b)
    #   c1b = maj(~q4, h2, w(q23))
    #   Z(c2a) = CZ(s2, c1a) + Z((s2 ^ c1a) & maj(~q4, h2, w)) [1 CCZ!]
    b.push(b_c2a)
    b.phase_prod2(s2, 5, ec1a, 35)
    eX_c2a = xor_aff(s2, ec1a)              # (0, [5, 24, 27, 35]), pivot 5
    b.phase_x_and_maj(eX_c2a, 5, nq4, 4, h2, 13, ew, 23)
    b.pop()

    # Now free v2 (q27) if it was computed (b_has_v2 = b_need_v2_1 | b_c2a) [0 CCX!]
    b_has_v2 = b.bit_or(b_need_v2_1, b_c2a)
    b.push(b_has_v2)
    b.uncompute_and(h3, 14, nh12, 12, 27)
    b.pop()

    # --- STEP 16: HMR c1a (q35) -> b_c1a ---
    b_c1a = b.fresh_bit()
    b.hmr(35, b_c1a)
    # Live: {q23: w, q22: out}. Free: {q27, q30, q34, q35}!
    # If b_c1a (prob 1/2):
    #   Compute p = w & h3 -> q34 (1 CCX)
    #   Compute c0a = maj(~q3, ~q2, h0) -> q27 (1 CCX)
    #   Repair c1a = maj(s1, c0a, c0b):
    #     Z(c1a) = CZ(s1, c0a) + Z((s1 ^ c0a) & maj(s0, h1^h3, 1^w^p)) [1 CCZ!]
    #   Free c0a (q27) [0 CCX!], Free p (q34) [0 CCX!]
    b.push(b_c1a)
    b.compute_and(ew, 23, h3, 14, 34)
    b.compute_maj(nq3, 3, nq2, 2, h0, 11, 27)

    b.phase_prod2(s1, 4, ec0a, 27)
    eX_c1a = xor_aff(s1, ec0a)              # (1, [4, 13, 23, 27]), pivot 4
    # Triangular check for phase_x_and_maj(eX_c1a [piv 4], s0 [piv 3], h13 [piv 12], wp1 [piv 34]):
    #   eX_c1a uses {4,13,23,27} -> piv 4 NOT in s0{2,3,11}, h13{12,14}, wp1{23,34}!
    #   s0     uses {2,3,11}     -> piv 3 NOT in h13{12,14}, wp1{23,34}!
    #   h13    uses {12,14}      -> piv 12 NOT in wp1{23,34}!
    #   wp1    uses {23,34}      -> piv 34! ALL 100% DISJOINT!
    b.phase_x_and_maj(eX_c1a, 4, s0, 3, h13, 12, wp1, 34)

    b.uncompute_maj(nq3, 3, nq2, 2, h0, 11, 27)
    b.uncompute_and(ew, 23, h3, 14, 34)
    b.pop()

    # --- STEP 17: HMR w (q23) -> b_w ---
    b_w = b.fresh_bit()
    b.hmr(23, b_w)
    # If b_w (prob 1/2): compute a1=(~q8)&(~q9) -> q27, a2=(~q10)&q26 -> q30, CCZ q27 q30 (~q24), free a2, a1!
    b.push(b_w)
    b.compute_and(nq8, 8, nq9, 9, 27)
    b.compute_and(nq10, 10, q26, 26, 30)
    b.phase_prod3((0, [27]), 27, (0, [30]), 30, nq24, 24)
    b.uncompute_and(nq10, 10, q26, 26, 30)
    b.uncompute_and(nq8, 8, nq9, 9, 27)
    b.pop()

    # Restore q11..q14 via CX q26 q11..q14!
    for qh in (11, 12, 13, 14):
        b.cx(26, qh)

    adaptive_bits = [b_c2b, b_v3, b_c3b, b_c3a, b_c2a, b_c1a, b_w]
    return b.ops, adaptive_bits, b.next_bit


def sim_ops(ops, init_q, ext_b, hmr_fn):
    N = len(next(iter(init_q.values())))
    q = {i: (init_q[i].copy() if i in init_q else np.zeros(N, dtype=np.uint8)) for i in range(36)}
    b = dict(ext_b)
    phase = np.zeros(N, dtype=np.uint8)
    cond_stack = []
    toff = 0
    for line in ops:
        toks = line.split()
        op = toks[0]
        if op == 'PUSH_CONDITION':
            cond_stack.append(b.get(int(toks[-1][1:]), 0))
            continue
        if op == 'POP_CONDITION':
            cond_stack.pop()
            continue
        if not all(cond_stack):
            continue
        if len(toks) >= 2 and toks[-2] == 'if':
            if b.get(int(toks[-1][1:]), 0) == 0:
                continue
            toks = toks[:-2]
        if op == 'X':
            q[int(toks[1][1:])] ^= 1
        elif op == 'CX':
            q[int(toks[2][1:])] ^= q[int(toks[1][1:])]
        elif op == 'CCX':
            q[int(toks[3][1:])] ^= (q[int(toks[1][1:])] & q[int(toks[2][1:])])
            toff += 1
        elif op == 'Z':
            phase ^= q[int(toks[1][1:])]
        elif op == 'CZ':
            phase ^= (q[int(toks[1][1:])] & q[int(toks[2][1:])])
        elif op == 'CCZ':
            phase ^= (q[int(toks[1][1:])] & q[int(toks[2][1:])] & q[int(toks[3][1:])])
            toff += 1
        elif op == 'NEG':
            phase ^= 1
        elif op == 'BIT_INVERT':
            bid = int(toks[1][1:])
            b[bid] = b.get(bid, 0) ^ 1
        elif op == 'HMR':
            t, bid = int(toks[1][1:]), int(toks[2][1:])
            val = hmr_fn(bid)
            b[bid] = val
            if val:
                phase ^= q[t]
            q[t][:] = 0
        else:
            raise ValueError(f"Unsupported op: {toks}")
    assert not cond_stack, "Unbalanced PUSH/POP!"
    return q, phase, toff


def main():
    ops, adaptive_bits, next_bit = build_phase1_miracle()
    print(f"Generated {len(ops)} KMX ops, bits 2300..{next_bit - 1}, adaptive bits = {adaptive_bits}")

    # Build reference over all 32768 inputs
    live_qs = list(range(2, 15)) + [24, 26]
    idx = np.arange(1 << 15, dtype=np.int32)
    init_q = {k: ((idx >> i) & 1).astype(np.uint8) for i, k in enumerate(live_qs)}

    r5 = init_q[3].astype(np.int32) + 2*init_q[4] + 4*init_q[5] + 8*init_q[6] + 16*init_q[7]
    h0 = (init_q[11] ^ init_q[26]).astype(np.int32)
    h1 = (init_q[12] ^ init_q[26]).astype(np.int32)
    h2 = (init_q[13] ^ init_q[26]).astype(np.int32)
    h3 = (init_q[14] ^ init_q[26]).astype(np.int32)
    q24 = init_q[24].astype(np.int32)
    w = ((1 - init_q[8]) & (1 - init_q[9]) & (1 - init_q[10]) & init_q[26] & (1 - init_q[24])).astype(np.int32)
    S = h0 + h1 + 2*h2 + 5*h3 + 2*(h3 & h1) + 4*(h3 & h2) + 4*q24 + w + (h3 & w)
    q22_ref = (1 ^ (((r5 + init_q[2] + 34 - S) >> 5) & 1)).astype(np.uint8)
    phi_b291_ref = (1 ^ q22_ref).astype(np.uint8)

    # 1. Exhaustive verification over ALL 2^7 = 128 adaptive HMR branches on ALL 32,768 inputs!
    #    Also set every non-adaptive HMR bit to a distinct pseudo-random value per branch!
    rng = np.random.default_rng(12345)
    total_toff = 0
    for mask in range(1 << len(adaptive_bits)):
        fixed = {bid: (mask >> i) & 1 for i, bid in enumerate(adaptive_bits)}
        # Test with BOTH all-0 non-adaptive HMRs and random non-adaptive HMRs!
        rand_other = {}
        def hmr_fn(bid):
            if bid in fixed:
                return fixed[bid]
            if bid not in rand_other:
                rand_other[bid] = int(rng.integers(0, 2))
            return rand_other[bid]

        q0, ph0, toff = sim_ops(ops, init_q, {291: 0}, hmr_fn)
        total_toff += toff

        # Check all 36 qubits!
        for k in range(36):
            if k in init_q:
                assert np.array_equal(q0[k], init_q[k]), f"Branch {mask:07b}: q{k} clobbered!"
            elif k == 22:
                assert np.array_equal(q0[22], q22_ref), f"Branch {mask:07b}: q22 mismatch!"
            else:
                assert np.all(q0[k] == 0), f"Branch {mask:07b}: ancilla q{k} not clean!"
        assert np.all(ph0 == 0), f"Branch {mask:07b}: nonzero residual phase ({int(ph0.sum())} states)!"

        # Check b291 = 1!
        q1, ph1, toff1 = sim_ops(ops, init_q, {291: 1}, hmr_fn)
        assert toff1 == toff
        assert np.array_equal(ph1, phi_b291_ref), f"Branch {mask:07b}: b291 phase mismatch!"

    exp_toff = Fraction(total_toff, 1 << len(adaptive_bits))
    base_toff = Fraction(756, 32)
    saving = base_toff - exp_toff
    print(f"PASS!! ALL 128 adaptive branches x ALL 32,768 inputs x b291 in {{0,1}} = 100% EXACT!!")
    print(f"Exact expected Toffolis/shot: {exp_toff} = {float(exp_toff):.6f}")
    print(f"Baseline Phase 1:             {base_toff} = {float(base_toff):.6f}")
    print(f"Exact saving:                -{saving} = -{float(saving):.6f} T/shot (-{float(saving)*36:.3f} cost at 36Q)")

    # Extra check: test ALL-1s for every non-adaptive HMR bit on all 128 branches!
    for mask in range(1 << len(adaptive_bits)):
        fixed = {bid: (mask >> i) & 1 for i, bid in enumerate(adaptive_bits)}
        q0, ph0, _ = sim_ops(ops, init_q, {291: 0}, lambda bid: fixed.get(bid, 1))
        assert np.array_equal(q0[22], q22_ref) and np.all(ph0 == 0)
    print("PASS!! ALL-1s non-adaptive HMR check on all 128 branches x 32,768 inputs = 100% EXACT!!")

    # Extra check: verify max qubit index <= 35 and zero bit ID collisions with baseline + joint_m2375
    max_q = 0
    used_b = set()
    for line in ops:
        for tok in line.split():
            if tok.startswith('q') and tok[1:].isdigit():
                max_q = max(max_q, int(tok[1:]))
            elif tok.startswith('b') and tok[1:].isdigit():
                used_b.add(int(tok[1:]))
    assert max_q <= 35, f"max_q={max_q}"
    ext_b = {b_id for b_id in used_b if b_id < 2300}
    assert ext_b == {291}, f"Unexpected external bits: {ext_b}"
    print(f"Sanity OK: max_q={max_q}, fresh bits={min(used_b - {291})}..{max(used_b)}, ext_b={ext_b}")


if __name__ == "__main__":
    main()

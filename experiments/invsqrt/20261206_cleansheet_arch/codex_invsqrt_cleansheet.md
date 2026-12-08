**I did not establish an end-to-end circuit below 54,000.** The best candidate for Probe 1D is a **7-bit-prefix, Chebyshev-corrected cubic with 32 native dyadic rotations**. Its integer arithmetic has a certified all-input margin of **132,752,551 ticks**. I can price its normalizer and phase readout exactly at **392 Toffoli-like gates combined**. At 33 qubits, the reversible polynomial evaluator has **1,020 gates** left, including coefficient access, carries, and restoration of \(x\). I did not find a wire schedule that meets that allowance.

The literal `b6_integer.py` → `folded_phase_code.py` composition fails **before circuit synthesis**. At \(x=3{,}133{,}384\), the native b6 approximation errs by \(+138{,}939{,}933\) ticks. Folding adds \(+527{,}680{,}310\), giving \(666{,}620{,}243\) ticks of error against a tolerance of \(621{,}145{,}031\). The margin is **−45,475,212 ticks**. The folded alphabet’s ideal-target certificate therefore cannot price this composition. [b6 arithmetic](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/b6_integer.py:27) · [Folded encoder](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/folded_phase_code.py:40)

## Resource ledger

Let \(F\) be the mean executed Toffoli-like count, \(T_0\) the mean literal T count, \(r\) the mean general rotation count, and \(m\) the minimum verifier margin in ticks. The verifier charges

\[
C=F+\frac{T_0}{4}
+r\left[1.325+0.14\log_2\!\left(\frac{2^{64}r}{\pi m}\right)\right].
\]

The JSON field `t_count` is \(T_0\). A quantum control in state zero does not remove a gate from the execution count. The table uses analytically guaranteed margins, so its integer Toffoli ceilings are sufficient for the target. The \(Q\) column is a **design cap** for the entire circuit. The outer kernels fit those caps. [Verifier pricing](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/invsqrt/verify_submission_invsqrt.py:298)

| Scalar design | \(Q\) cap | \(T_0\) | \(r\) | Certified \(m\) floor | Rotation TE | Outer gates | Max total \(F\) for \(QC<54{,}000\) |
|---|---:|---:|---:|---:|---:|---:|---:|
| b6, native even word | 32 | 1 | 33 | 67,753,689 | 234.896 | 396 | 1,452 |
| b6, tilted cubic and coarser dyadic word | 32 | 1 | 32 | 72,172,436 | 227.171 | 394 | 1,460 |
| b5, quartic | 32 | 1 | 33 | 101,000,000 | 232.235 | 396 | 1,455 |
| **7-bit prefix, corrected cubic** | **33** | **1** | **32** | **132,752,551** | **223.232** | **392** | **1,412** |
| 8-bit prefix, corrected quadratic | 33 | 1 | 34 | 93,846,322 | 239.982 | 408 | 1,396 |
| 9-bit prefix, Taylor quadratic | 32 | 1 | 33 | 154,527,820 | 229.401 | 396 | 1,457 |

For the selected cubic, let \(F_{\rm core}\) cover everything between normalization and phase readout, including its inverse. Then \(F=392+F_{\rm core}\) and \(C\le F_{\rm core}+615.483\), rounding the bound up. A deterministic core of **1,020** gates gives \(QC\le53{,}971\). The corresponding core limits for **55,000** and **50,000** are **1,051** and **899** gates.

## Exact outer circuits

**Normalization.** Take \(k=10-\lfloor\log_2(x)/2\rfloor\), \(n=x\,4^k\), and \(h=2^{10}/\sqrt n\). Then \(2^{20}\le n<2^{22}\) and the requested phase is \(2^{k-10}h\) turns. In the 33Q layout, `q0..q21` carry \(x\) and then \(n\), `q25..q28` carry \(k_0,\ldots,k_3\), and `q22..q24,q29..q32` are clean after normalization.

For shifts of \(s=8,4,2,1\) base-four digits, compute the corresponding \(k\) bit by testing whether the top \(2s\) wires are zero. Under that flag, swap digit pairs \((i,i+s)\) in descending order from \(i=10-s\) to \(0\). This costs \(6+14+18+20=58\) CSWAPs per direction. For a \(p\)-input conjunction, a clean prefix chain writes the flag in \(p-1\) CCXs and clears it in \(p-2\) by rebuilding the prefixes and using HMR. The 16-input guard at 33Q first forms the conjunction of six controls, then uses that flag and the remaining ten controls for the final conjunction. Clear the six-input flag before the shift. This uses ten work lanes at peak, including the temporary flag, with the not-yet-written exponent lanes available. The smaller guards take work lanes in ascending index order, skipping the target and live exponent bits.

| Normalizer cap | Forward CCX | Reverse CCX | CSWAP, round trip | HMR, round trip | Total charged |
|---|---:|---:|---:|---:|---:|
| 31Q, first group of 8 | 32 | 28 | 116 | 60 | 176 |
| 32Q, first group of 7 | 31 | 27 | 116 | 58 | 174 |
| 33Q, first group of 6 | 30 | 26 | 116 | 56 | 172 |

**Dyadic readout.** For the selected cubic, the evaluator interface is `q0..q24 = Y`, `q25..q28 = k`, `q29..q30 = clean`, and `q31..q32 = clean`. The readout applies \(Y\,2^{29+k}\) ticks and returns to that interface. Rotate the 25-wire ring left by \(k\), using four controlled permutations. Each permutation costs 24 CSWAPs. At lane \(i\ge10\), apply the angle for position \(i\). At \(i<10\), the position is \(i+25\) exactly when \(g_i=[k>i]\). Compute \(g_i\) into `q29` and \(A=g_iw_i\) into `q30`. Rotate \(A\) at position \(i+25\), XOR \(A\) into \(w_i\), rotate \(w_i\) at position \(i\), and undo the XOR. Clear \(A\) and \(g_i\) and, after all rotations, undo the ring.

Here is the comparator ledger. Set \(h_k=k_3\oplus k_2\). For \(i=0,1\), put \(h_k\) temporarily on \(k_2\) with a CNOT and restore it after using it. These predicates are exact on \(k=0,\ldots,10\).

| \(i\) | \(g_i\) | CCX write / clear |
|---:|---|---:|
| 0 | \(h_k\lor k_1\lor k_0\) | 2 / 1 |
| 1 | \(h_k\lor k_1\) | 1 / 0 |
| 2 | \(k_3\oplus k_2\oplus(\neg k_2\,k_1k_0)\) | 2 / 1 |
| 3 | \(k_3\oplus k_2\) | 0 / 0 |
| 4 | \(k_3\oplus k_2(k_1\lor k_0)\) | 2 / 1 |
| 5 | \(k_3\oplus k_2k_1\) | 1 / 0 |
| 6 | \(k_3\oplus k_2k_1k_0\) | 2 / 1 |
| 7 | \(k_3\) | 0 / 0 |
| 8 | \(k_3(k_1\lor k_0)\) | 2 / 1 |
| 9 | \(k_3k_1\) | 1 / 0 |

The readout costs **192 CSWAP + 28 CCX**, with 28 HMRs, **32 general rotations, one T, and two Clifford rotations**. A ring of width 26 costs 222 Toffoli-like gates, and width 27 costs 236, with the same wrap predicates. A rotation of \(w\) ticks is supplied as \(2w/2^{64}\) half turns. [Verifier angle units](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/invsqrt/verify_submission_invsqrt.py:134)

**Phase debt.** HMR of a qubit carrying \(f\) leaves the sign \((-1)^{bf}\) for outcome \(b\). For a temporary AND of two live controls, apply `CZ` on those controls conditional on \(b\). Clear an AND chain in reverse so both controls survive each measurement. For the comparators, remove the affine part with X/CX before measuring the remaining product. Rebuild the one temporary prefix where the table charges a clearing CCX. These corrections cancel for **every** outcome tape, including constant terms that would otherwise change the tracked absolute phase. A general coefficient word or multiply accumulator has no such free reset. A dirty XOR target also needs care: rotating after `target ^= f` and undoing the XOR gives an incremental angle \(\theta f(1-2\,\text{target}_{\rm old})\) if its old phase contribution is subtracted.

## Where the evaluator budget breaks

**Narrow-root division.** The actual b6 interfaces hold \(6+16+4=26\) wires at root/residual, \(6+22+4=32\) at the first quotient, and \(6+21+4=31\) at the second. Thus 32Q leaves **zero** fresh lanes at the first quotient cut. The documented full row is **17 wires and 14 CCX each direction**, including its one clean temporary. A literal padded schedule with 21 full rows in each correction division and 22 in the generic terminal divider already costs \(64\cdot28=1{,}792\) CCX. That subtotal excludes tapering, signs, rounding, root formation, the cubic, and both outer kernels. At b5 the analogous \(21+22+23\) rows cost \(66\cdot24=1{,}584\) CCX. A b5 quartic can meet the precision target with 31 resident bits at both correction-quotient cuts, but the plain b5 cubic already exceeds tolerance at \(x=2^{20}\). These counts rule out the specified literal schedules. They do not bound a redesigned divider with retired digits and paid HMR recovery. [Full-row contract](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/research.md:80) · [Narrow-root live interfaces](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/architecture.md:13)

There is one exact borrowing opportunity at normalization. At \(k=0\), the top pair is `01` or `10` because \(x_{\max}<3\cdot2^{20}\). At \(k>0\), the two low bits are zero. Under a flag \(z=[k=0]\), XOR the complemented second-highest bit into the highest bit, then swap the highest bit with `q0` under \(z\). This makes `q0` clean on the entire domain, with its old data relocated where needed. It changes the payload representation and needs an inverse. It does not make a carry lane available at the b6 quotient cut. A useful simpler change to b6 is to keep its quotient precisions, add \((35/128)(2^{-12}v_2^2-2^{-24}/8)\) to the cubic before its existing polynomial rounding, and round the final \(Y\) to multiples of four. Here \(v_2\) is the existing rounded square operand in real units. The uniform relative bound is \(5.268\times10^{-8}\), including that coarser output grid. This explains the 32-rotation b6 row in the ledger without relying on folding.

**QROM and polynomial evaluation.** An absolute \(a\)-bit prefix of \(n/2^{22}\) leaves \(22-a\) residue bits. Plain midpoint Taylor quadratic at \(a=8\) errs by about \(1.46\times10^{-7}\) relative at \(x=2^{20}\). Correcting its slope with the leading Chebyshev term makes \(a=8\) viable arithmetically. Plain \(a=9\) also passes the analytic precision bound. At \(a=7\), the corrected cubic uses only **96 bins** and has enough headroom to round to a 25-bit output.

A shared unary QROM traversal of the normalized prefixes costs \(3\cdot2^{a-2}-2\) CCXs and \(a-1\) clean predicate lanes. At each internal node, one CCX forms the first child, a CNOT from the parent switches to the sibling, and HMR with a CZ correction clears the child after returning it to its original predicate. The \(a=7\) load therefore costs **94 CCXs**. A measured word can be erased in **14 CCXs** by expanding its debt in the monomials of three address bits and traversing the remaining four upper bits. That uses four nonlinear monomial flags plus three prefix lanes after the word is measured.

The live-width problem is in the load. Keeping the full \(a=7\) coefficient bank, even with the leading bit of \(A_0\) and coefficient signs implicit, takes \(27+21+15+9=72\) output lanes. That direct loader peaks at **104Q**. At 33Q, the six prefix lanes and the 26 mantissa/exponent lanes leave **one QROM output lane**. Reloading each coefficient bit separately can consume the budget before any multiplication. The hard requirement is a fused coefficient and arithmetic schedule that replaces or streams live data and pays its inverse. HMR only removes the parts of that inverse whose phase debt has an explicit cheap representation.

**Other routes.** A literal per-bin Taylor phase emitter already needs at least 510 general rotations for the constant and lowest-bit terms of the covered \(a=9\), \(k=0\) bins. Even at the largest possible margin, those angles alone cost about 3,684 TE. A phase-gradient accumulator of 25 bits alongside the 22 input bits already needs 47 qubits before exponent and carry lanes. A narrower gradient would need a paid block and wrap schedule, plus a preparation and cleanup that work in kickmix. Newton refinement obeys \(e'=-e^2(3+e)/2\). One step from a piecewise-constant seed over a continuous factor-four range needs at least 1,420 bins even under the weaker seed requirement \(|e|\le2^{-12}\). Interpolated seeds and extra steps exchange table size for multiplications and reversible cleanup. Direct digit recurrence has the same storage issue in a different form. An inverse-root digit test updates a residual by a term \(x(4y+1)\); a viable circuit would need a truncated or packed residual with a proof that its digit decisions and inverse remain correct. [Competing architecture bounds](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_global_arch/research.md:120)

## Probe 1D on `zhuating`

Use 32,768-wide bins for the selected cubic. Let \(R=2^{14}\), \(c\) be the bin midpoint, \(u=(n-c)/c\), and \(a=R/c\le1/65\). Replace the quartic term of the Taylor expansion by \((35/128)(a^2u^2-a^4/8)\). The omitted quartic component is exactly \((35/1024)a^4 T_4(u/a)\). With coefficient precision 28 and output precision 25, the relative error bound is

\[
E\le
\sqrt{1+a}\left(\frac{35a^4}{1024}
+\frac{63a^5}{256(1-a)^{11/2}}\right)
+4\cdot2^{-28}+2^{-25}
<4.686567\times10^{-8}.
\]

The last term includes the clip to the 25-bit range. At the upper endpoint the loss is at most \(2^{-25}\) relative, including at \(x=1\) modulo one turn. With outward-rounded square roots and two ticks reserved for verifier rounding, this gives \(m\ge132{,}752{,}551\) over the entire domain. The script below measures the **actual** integer margin, which is what should be used for rotation pricing. [Verifier reference and error comparison](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/invsqrt/verify_submission_invsqrt.py:117)

```python
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from math import isqrt, log2, pi

N = 3_133_452
U = 1 << 64
MASK = U - 1
R = 1 << 14
MARGIN_FLOOR = 132_752_551


def rn(n, d):
    q, r = divmod(n, d)
    return q + (2*r > d or (2*r == d and q & 1))


def coefficient(weight, center):
    # Round 2^(28+10) * weight / sqrt(center), ties to even.
    n = abs(weight.numerator) << 38
    d = weight.denominator**2 * center
    q = isqrt(n*n // d)
    left, right = 4*n*n, (2*q + 1)**2 * d
    q += left > right or (left == right and q & 1)
    return -q if weight < 0 else q


@lru_cache(None)
def table(center):
    a = Fraction(R, center)
    weights = (
        1 - 35*a**4/1024,
        -a/2,
        3*a*a/8 + 35*a**4/128,
        -5*a**3/16,
    )
    return tuple(coefficient(w, center) for w in weights)


def phase_ticks(x):
    k = 10 - (x.bit_length() - 1)//2
    n = x << (2*k)
    center = (n // (2*R)) * (2*R) + R
    t = n - center
    a0, a1, a2, a3 = table(center)
    num = ((a3*t + a2*R)*t + a1*R**2)*t + a0*R**3
    y = rn(num, R**3 << 3)
    y = min((1 << 25) - 1, max(1 << 24, y))
    return (y << (29 + k)) & MASK


digest = sha256()
min_row = None
worst = (0, 1, 0)  # absolute error, tolerance, x
failures = 0

for x in range(1, N + 1):
    p = phase_ticks(x)
    r = isqrt((1 << 130) // x)
    target = ((r + 1) >> 1) & MASK
    tol = r >> 25
    err = ((p - target + U//2) & MASK) - U//2
    used = abs(err)
    margin = tol - used
    failures += margin <= 0
    if min_row is None or margin < min_row[0]:
        min_row = (margin, x, err, tol)
    if used * worst[1] > worst[0] * tol:
        worst = (used, tol, x)
    digest.update(p.to_bytes(8, "little"))

m = min_row[0]
print(dict(inputs=N, nonpositive_margins=failures,
           min_margin_row=min_row, worst_ratio_row=worst,
           phase_sha256=digest.hexdigest()))
assert failures == 0 and m >= MARGIN_FLOOR
eps = pi*m/(U*32)
print(dict(rotation_eps=eps,
           rotation_TE=32*(0.56*log2(1/eps) + 5.3)/4))
```

I checked the three polynomial arithmetic models on 14 selected inputs each, and checked the normalizer boundaries and phase routing separately. The selected cubic’s smallest margin on those witnesses was **417,342,677 ticks**. The full Kaggle arithmetic scan and official kickmix verification were not run. No workspace files were modified.
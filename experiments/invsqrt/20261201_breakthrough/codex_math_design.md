**Prioritize multi-Toffoli uncompute in the divider transition and the 33→32 phaser search.** I decoded the pinned `c04bf1d0` and propagated its classical guards exactly. Six CCZs execute with probability \(1/2\). The seventh, at op 21302, is guarded by `b2124`, which is always zero. Direct CCZ deletion therefore has a ceiling of **3 Toffolis/shot**, or **108 score points** at 36Q. The exact arithmetic expectation is \(1{,}378\) CCX \(+54\) CSWAP \(+3\) CCZ \(=1{,}435\) Toffolis/shot, consistent with the verifier’s sampled 1,434.999. [Full design, pseudocode, and reproducible guard census](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261201_breakthrough/codex_math_design.md)

## 1. Exhaustive global Z/CZ span

Use rows \(\omega=(x,u)\), where \(u\) is the tape of fresh HMR outcomes relevant to the edit. Reduce rows to \(x\) alone only after proving tape independence. At every legal cut \(t\), generate columns
\[
A_p(\omega)=h_p(\omega)\{1,\ q_a(t,\omega),\ q_a(t,\omega)q_b(t,\omega)\}.
\]
Here \(h_p\) is the actual classical enable and \(1\) emits `NEG`. Evaluate the columns on the **edited circuit**. Obtain the target \(f\) from the phase difference between the original and edited circuits. This captures interactions such as `b513 & b517` and effects caused by classically controlled wire mutations.

Reverse-sweep physical wire-version intervals, adding columns as they become eligible. Query the accumulated suffix at each \(t_{\min}\). An unconditional diagonal deletion can use the entire timeline, including earlier cuts. A guarded repair needs its guard available at the chosen cut. For example, the CCZ at op 11503 uses `b522`, assembled at ops 11500–11502. An earlier match for the quantum cubic still needs a realizable earlier expression for that guard.

```text
E = training rows
repeat:
    solve A[E] s = f[E], optionally minimizing emitted gate count
    if infeasible: return infeasible for this dictionary and gate budget
    check the same s on validation, then on every reachable row
    if a counterexample exists: append its original row to E
    else: return s and its certificate
```

**The guarantee comes from retaining the sampled nullspace.** A failed replay eliminates one coefficient vector. Other combinations of the same columns can still work. Each counterexample increases the rank of the augmented row span \([A\ f]\). A certified sample optimum is therefore a global optimum for the chosen dictionary and objective. To characterize *every* relation, stream a row basis of the full \([A\ F]\), or ask SAT for \((\omega,z)\) satisfying \(Ez=0\) and \([A(\omega)\ F(\omega)]z=1\). UNSAT certifies the entire kernel. Use exhaustive all-\(x\) replay for tape-independent cones and a branch-aware miter elsewhere. Sample hashes may index occurrences but must preserve collisions and distinct legal placements.

There is a useful circuit-specific rank bound. On a fixed outcome tape, affine wire operations preserve the local degree-\(\le2\) space. Across `CCX a b y`, with unchanged \(c\),
\[
abc=y_{\rm before}c\oplus y_{\rm after}c.
\]
This gives an immediate two-CZ repayment and at most 33 new directions per CCX. CSWAP is affine-conjugate to one CCX. Hence the whole single-tape unguarded span on this circuit has rank at most **58,648**, even counting disabled Toffolis. This bound does not extend unchanged to mixed-tape rows.

**T4 budget.** For \(D=S+P+1=262{,}001\), the packed 81,920-row matrix takes **2.683 GB**. One full-\(x\) matrix takes **102.623 GB**. A streamed augmented row basis at worst-case rank takes **8.581 GB**, plus **0.268 GB** for an 8,192-row slab. Use CUDA `uint64` AND/XOR kernels, panelized GF(2) elimination, and pivot metadata with second-pass witness recovery. For \(W=\lceil N/64\rceil\) and rank \(R\), ordinary column elimination costs \(O(DRW)\) word operations. Streamed row elimination costs \(O(NR\lceil(D+1)/64\rceil)\). Full-\(x\), full-rank row elimination can reach \(3.36\times10^{15}\) word XORs. Measure panel rank and throughput before assigning a wall time. Minimum-support recovery also has exponential worst cases. [GF(2) block elimination](https://arxiv.org/abs/1111.6549) · [Minimum-weight decoding complexity](https://authors.library.caltech.edu/records/aw9vs-ann16)

## 2. Raw and CX-conjugated CCZ repayment

Let \(V\) be the legal global Z/CZ span and \(\pi\) an echelon remainder or syndrome with \(\ker\pi=V\). Write \(g=\pi f\). For a common guard, work on its true rows after establishing agreement on its false rows.

**Raw CCZ.** Generate the initial \(\binom{36}{3}=7{,}140\) triples, then at most \(\binom{35}{2}=595\) new triples per single-wire version change. Index each by a *linear* fingerprint \(k_j=L\pi(q_aq_bq_c)\). For one term, look up \(Lg\). For two, look up \(Lg\oplus k_i\) for each \(i\). Retain every collision and solve for the full Z/CZ remainder for each survivor. With \(D_3\) triples, one- and two-term indexing take \(O(D_3)\) work plus collision processing. Balanced exhaustive \(r\)-term search takes \(O(D_3^{\lceil r/2\rceil})\) work and \(O(D_3^{\lfloor r/2\rfloor})\) storage. Greedy search proposes larger supports. For a fresh unconditional HMR, the strict cost limit is \(r\le\lceil2C_{\rm win}\rceil-1\).

**Conjugated CCZ.** There is an exact test that can bypass a \(2^{36}\) mask search. At one cut build
\[
B_t[:,ijk]=\pi(q_iq_jq_k),\qquad B_t p=g.
\]
Assume the same guard permits local NEG/Z/CZ at this cut. In a product of three affine forms, constants and repeated-index terms contribute degree at most two. The remaining cubic coefficients are precisely the \(3\times3\) minors of the three linear-factor rows. Thus one conjugated CCZ exists exactly when the solution fiber contains such a minors vector.

```text
for p in p0 + kernel(B_t):
    choose i,j,k with p_ijk = 1
    M[:,s] = (p_sjk, p_isk, p_ijs) for every s     # repeated index gives zero
    if every 3×3 minor of M matches p:
        extend M's three rows to an invertible wire transformation
        emit CX network, guarded CCZ, inverse CX network
        recover the remaining Z/CZ correction
```

This costs \(O(2^h\binom d3)\) minor tests after projection, with \(h=\dim\ker B_t\) and \(d\le36\) the certified affine dimension. A unique lift needs only 7,140 minor checks. At \(h=12\), all lifts need 29.25 million checks. For large \(h\), fix a pivot triple to the identity and solve the minor equations by XOR/AND SAT, with at most 99 binary matrix entries per chart. Multiple terms use the sum of their minor images across selected cuts. Runtime in seconds depends on the observed fiber or solver behavior.

**The hyperplane trick has a precise limit.** For guessed \(\lambda\), \(f|_{\lambda=0}\in V|_{\lambda=0}\) is a necessary screen. For an exact fixed-\(\lambda\) test, solve \(B_t(\lambda\wedge\omega)=g\) on a complement of \(\lambda\), then seek a rank-two alternating lift of \(\omega\) among at most 595 coefficients. With two factors fixed, the third is an ordinary linear solve using columns \(\pi(\lambda\mu q_j)\).

Multiplication by \(\lambda\) generally depends on the quotient representative. A valid multi-cut annihilator screen uses \(W=V+\sum_j q_j(t)V\) and solves \(\pi_W((1+\lambda)f)=0\), linear in \(\lambda\). It can lose all selectivity when \(W\) saturates. Low-weight factor enumeration and alternating two-fixed-factor solves are useful proposals. Certify each result against the original global \(V\). [Factor-recovery derivation](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261201_breakthrough/codex_math_design.md:67)

## 3. Multi-Toffoli uncompute into HMR

The first pattern to search has a **constructive zero-Toffoli repayment**. Suppose a block clears \(y\) through updates \(y\mathrel{\oplus}=p_j\), each \(p_j\) equal to \(1,a,\) or \(ab\) at its own cut. If retained operations do not observe the changed \(y\) before it realigns, then
\[
y_{\rm entry}=\bigoplus_j p_j.
\]
Emit `HMR y -> u` at entry. Replace each target update by `NEG`, `Z`, or `CZ if u` at its original cut. Controls may change between updates. Two separated updates by \(ab\) and \(cd\) give two conditional CZs and save **two full Toffolis/shot**.

For general blocks, grow a backward slice from a proved zero exit using separate versions for quantum wires, classical bits, stack values, and phases. Close over every use of an intermediate version that disappears. A retained use as a control, phase operand, or HMR input must see the original value or receive an equivalent rewrite. Borrowed dirty wires must recover their entry values. Other scratch wires cleaned by the original block need their own cleanup or HMR debt.

Certify the original block against the retained operations plus resets from the same reachable entry. Check surviving values, classical effects, and phase. For one fresh measurement the new sign is \((-1)^{u y_{\rm entry}}\), giving net saving \(k-r/2\) when the only added charged gates are \(r\) CCZs under \(u\). Enumerate admissible starts and closed slices before declaring a block maximal: a larger slice can restore a borrowed wire even when an intermediate expansion fails. The diagnostic’s final zero-producing CCX identifies an **exit**, while the phase target for the whole saving is the value at the chosen **entry**. [Measurement-based uncompute](https://quantum-journal.org/papers/q-2018-06-18-74/)

## 4. Phaser and 35Q architecture

Let \(U=2^{64}\), \(y_i,\tau_i\) be verifier target and tolerance in ticks, \(m\) the minimum absolute margin, and \(p_{ij}\) a physically available wire parity at a chosen cut. For fixed rotations and windings \(k_i\), solve
\[
\max m,\qquad
-\tau_i+m\le h_i+U\sum_j\theta_jp_{ij}-y_i-Uk_i\le\tau_i-m.
\]
Here \(\theta_j\) is in turns and \(h_i\) includes the actual retained phase. Compute each parity into a participating wire with CX, rotate, and undo. Include a constant phase only when the circuit implements it.

Start with the 33-angle refit, then **33 single deletions and 528 double deletions**. Solve on tight rows with HiGHS, scan the full domain for violated inequalities of both signs, and add them. Reuse compressed pattern bounds only when the chosen features are determined by the stored pattern. New parity columns can split an existing group. Price candidate parities using signed LP dual weights, use L1/OMP for proposals, and certify finite-dictionary support searches with binary activation and branch-and-bound. Large angle changes can change windings. For exact tick-boundary certification use integer windings and the verifier’s rounding interval, then serialize and **round the total shot phase once**. [Official scorer](/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/invsqrt/verify_submission_invsqrt.py:283)

| General rotations | Saving at unchanged margin | Minimum margin to beat baseline, other costs fixed |
|---:|---:|---:|
| 33 | 4.62 per margin doubling | Above baseline |
| 32 | 7.353 per shot | \(>32.06\%\) of baseline |
| 31 | 14.700 per shot | \(>9.56\%\) of baseline |

The rounded 236.09 rotation cost implies \(m_0\approx56.65\) million ticks. Since \(m\le\tau(3{,}133{,}452)=621{,}138{,}291\), even a perfect 33-rotation margin refit saves at most **15.96 per shot**.

**35Q has a strict net budget of +47.74544 per shot**, including lost repairs and repriced rotations.

- **ThemBones \(m=7\to6\).** Regenerate the six-root-wire arithmetic and both divider interfaces. Group inputs by the complete reduced phaser feature tuple. On a fixed winding sheet, with \(d_i=y_i+Uk_i-h_i\), each group requires \(\max_i(d_i-\tau_i)+m\le\min_i(d_i+\tau_i)-m\). An empty interval rejects that group immediately. For rejection across all windings, check circular-arc incompatibility. This gives a precision test before spending time optimizing the arithmetic.
- **Parking and recomputation.** For every genuine 36-live interval, identify a value with a use gap, cost its erasure, phase repair and reconstruction, then cover **all** peaks while enforcing width 35 during reconstruction too. At two additional Toffolis per episode, 23 episodes fit and 24 exceed the budget. Require an emitted physical allocation using `q0..q34`. A nonzero-value histogram on the all-zero outcome tape only nominates candidates.

The diagnostic was updated during review to handle `BIT_INVERT`. Its sampled guard probabilities, zero-tape occupancy, and per-rotation rounding still have different verification scopes from the exact guard census and official scorer. The results above are static circuit findings, algorithms, and calculated break-evens. No T4 timing or new candidate score was measured. [Diagnostic source](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261201_breakthrough/diag_kernel/diag_invsqrt.py)
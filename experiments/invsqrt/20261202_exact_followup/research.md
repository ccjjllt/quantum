# Exact 36-qubit inverse-normalizer follow-up on m615625

**The verified signed change is −3/8 Toffoli-equivalent per shot.** The projected cost is **59,924.15** on the requested 59,937.65 basis. The new KMX has SHA-256 `d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73`. The evidence for this candidate is local algebraic equivalence.

| Expected count per shot | Candidate minus parent |
| --- | ---: |
| Literal CCX | −4.5 |
| CCZ | +4.125 |
| CSWAP | 0 |
| All charged Toffoli-like instructions | −0.375 |
| T and T† | 0 |
| Other rotations | 0 |
| Cost at 36 qubits | −13.50 |

The parent is `artifacts/20261201_breakthrough/verify_joint_m615625/invsqrt_joint_m615625.kmx`, SHA-256 `9fb854f82cf5ac48fa6c10a2db549952501b414092e26446eff9779ca005c07d`. Its existing private-2 receipt reports PASS at 59,937.61214148139 for 36 qubits. All offsets in this document are zero-based physical lines. The parent contains 34,597 lines. The seven inverse decoder/preparation CCXs are at 33870–33875 and 33886.

## Physical construction

Let e be the exponent in 0 through 10 and let Fk be the indicator e ≥ k. Bit e of each eleven-bit mask is its value on class e. At the decoder entrance, the four binary bits of e are on q32, q33, q28 and q26. Three products of affine class functions suffice to supply the controls for both inverse payload lanes. In execution order the products, in decimal mask notation, are

```text
240 AND 828  = 48
361 AND 661  = 1
1371 AND 240 = 80
```

Together with the constant and the four incoming bits, the available functions span an eight-dimensional space. Its parity checks are 0xf0, 0x30c and 0x50a. The generator constructs the two operands of each AND on q23 and q34 by X/CX, performs a CCX into a clean register and undoes the operand preparation. F1 belongs to the space, so the original data-dependent CCX and its two HMR payments can run with identical operands. The physical schedule uses q0 through q35.

The CRT components have 3, 4 and 5 slots. Their switch programs use 3, 4 and 7 Fredkins per lane. The physical coordinate pairs, selector masks and lane wiring are in `BANKS` in [generate.py](generate.py). For every e the executed permutation places old slot (j+e) mod n in slot j. Reversing the original fixed data basis gives precisely the parent lane transfer. This construction retains 14 switches per lane. It saves three unconditional CCXs in the shared decoder.

At the raw-data end the class registers hold F1, F4, F6, F8 and three interval indicators

```text
C2 = F2 XOR F10
C3 = F3 XOR F9
C5 = F5 XOR F7
```

The remaining three former flag registers are zero. An X/CX/SWAP change of basis puts these seven functions on the wires expected by the cleanup.

## Payments at the two ends of the shift

Let n_j denote a low normalized input bit and x_j the recovered raw bit. For j up to 7, n_j is zero for j<2e and otherwise equals x_(j−2e). Define P0, P1 and P3 by the following Boolean equations. Addition denotes XOR and multiplication denotes AND.

```text
Pj = n_j + F1 n_(j+2) + (1+C2) x_j       for j=0,1

P3 = (1+C3) x3 + (1+F1) n3 + (F1+C2) n5 + (C2+C3) n7
```

Substituting the eleven exponent values gives Pj=F10 x_j for j=0,1 and P3=F9 x3. For instance n_j only survives e=0 for j=0,1, and F1 n_(j+2) supplies the e=1 term. The two normalized terms and the raw mask therefore cancel at e=0,1 and leave the e=10 term. The same cancellation by class proves P3. The legacy guards pay P3 under b520, P1 under b526, and P0+P1 under b528. Every term takes only a Z or CZ on a wire or an available class parity. F10 x3 is identically zero because e=10 implies x∈{1,2,3}.

## Adaptive flag erasure

On a basis value f, an HMR with outcome h introduces sign exponent hf and resets the measured wire. A surviving set of flags pays any quadratic function of those flags using Z/CZ. It can recover a missing threshold pair when a product of two available class parities plus an affine term supplies the missing direction. One CCX implements that step. On raw x, adjacent flags obey

```text
Fj = F(j−1) (1+x_(22−2j)) (1+x_(23−2j)),   j=2,…,10 .
```

The branch program uses this recurrence to pay the remaining sign. For two adjacent raw pairs the emitted branch can compute their zero predicates into q34 and q35, apply a CCZ with the surviving class control, and HMR the helpers with the corresponding CZ corrections. The Bellman state records the live class functions and the unpaid sign as eleven class bits. The two children of each flag measurement have equal weight. The literal branch choices and the independent checker are in [the emitter](tail_rank8.py) and [the checker](tail_rank8_verify.py).

The original cleanup executes 2,304 CCXs over its 512 equally weighted tapes. The replacement executes 1,536 CCXs and 2,112 CCZs over the same number of tapes. Thus the extra cleanup charge is (3,648−2,304)/512 = 21/8. Subtracting the three decoder gates gives −3/8. The emitted fresh classical IDs are b3070–b3077, b3100 and b3101. The generator also reserves b3078. Repeated helper measurements overwrite a fresh ID only after the previous sign on that ID has been corrected.

## Exact verification and reproduction

Run the following command from the invsqrt worktree. It constructs candidate bytes in memory and uses Python's standard library and the local pure-Python arithmetic routines. To write a separate KMX, append `--emit artifacts/<new-name>.kmx`. Creation uses exclusive-open mode.

```sh
../../.venv/bin/python -B experiments/invsqrt/20261202_exact_followup/generate.py --physical
```

The command exited successfully. At fixed e the data map is affine and every decoder HMR coefficient is affine in the data. Checking the origin and the 22 independent data columns at all eleven e compared the physical decoder, scratch and HMR signs. The all-input pass used reduced decision diagrams for the prefix's HMR choices and bit-packed leaves for every x from 1 through 3,133,452. It checked clean entry scratch, the exponent encoding, all recovered raw wires, every threshold and all emitted endpoint payment coefficients. This pass includes the exceptional input x=2.

The tail interpreter compared 524,288 raw-pair/parent-flag assignments on each of 512 branch tapes, totaling **268,435,456 comparisons**. It checked all 36 outputs, every legacy classical result and independent coefficients for all incoming and auxiliary measurement signs. Each fresh helper measurement was treated as a new independent symbol. The changed instructions only introduce signs, with exponents 0 or 4 modulo 8. Equality of all sign coefficients proves equality of the full mod-8 phase for every tape. All 33 general rotation predicates and every T gate lie outside the replacement and see identical states. The prefix and suffix are byte-for-byte shared. An independent full-circuit replay on 1,247 input/transcript pairs also matched all 36 final wires, all three mod-8 phase planes, all 33 arbitrary-angle predicates and every legacy classical bit. This latter check is a sample. No official verification was run for the candidate.

## Other requested windows

| Window | Exact result or tested construction |
| --- | --- |
| Forward thermometer | q31 has algebraic degree 19 on the legal 19-dimensional cube with x0=1 and x1=x21=0. A circuit with g ANDs has degree at most g+1. The existing 18 CCXs meet the bound at this interface. |
| 03_FwdDiv2 | On the five fixed row interfaces in [8741,9065), the rank gains on all 36 wires give minima 7, 6, 5, 3 and 1. The last two together still require four. For [9065,9139), replay finds 47 reachable words on q17,q18,q19,q20,q21,q34. A five-product search checks 651 first auxiliary directions and 1,524,950 second extensions; 58 relaxed candidates all fail closure. Six products are necessary in this six-input model. Whole-window fusion with changed intermediate interfaces remains open. |
| 03c_smallx | [9605,10505) requires seven CCXs at its existing value interfaces, even granting all 36 input wires. The six independent new output directions all lie outside the input quadratic span. A six-product circuit would need its first product to lie inside that span and supply one of those directions. |
| b474 | On a fixed active tape the target sign lies outside the span of *all* same-cut diagonal Clifford payments through the end of the parent, including S/S† cancellations. On 32,547 distinct legal inputs, sign rank 20,584 becomes 20,585. The dual witness has weight 10,120 and SHA-256 `92f706d7fb94f339b0e11d2eafce5fb5051be85df367e8be21fff42e83fea6c4`. This excludes a fixed-path pure Clifford substitution. The separate three-T obstruction has the shorter scope [9605,10742]. |
| 04b_postPhaser | The actual core [11669,12088) has 95 reachable local inputs over all legal x and 93 distinct outputs. The folded six-variable stage function has exact multiplicative complexity five. Its separate product and the whole 12.5-equivalent window remain open to a different joint synthesis. On a fixed tape the final b534 sign is outside the full-suffix diagonal Clifford span. |
| Full Uisqrt | A complete radix-4 parallel-trial design used 174 live products including x=2. A carry-save grouped squarer for the inverse used 62. Both value maps matched all 196,608 ordinary words and the exceptional word. These constructions exceed the 44 and 43.5 incumbents before physical cleanup. General radix changes remain open. |

The divider search and the full-suffix b474 witness reproduce with [divider_window.py](divider_window.py) and [divider_flag_phase.py](divider_flag_phase.py). The complete postPhaser table, square-root arithmetic and restricted normalizer search are in [post_research.md](post_research.md), [root_arithmetic.md](root_arithmetic.md) and [shift_research.md](shift_research.md). All costs in the first table are for the single combined candidate.

## Restricted two-product decoder

The restricted-domain search also produced a second physical shifter. It uses two class products instead of six, the original data-dependent CCX and 28 Fredkins. Their truth-table masks are (682 AND 240) and (1638 AND 1530). The 5-slot component uses an invertible circulant change of coordinates; on high exponents, slots with identical legal basis columns may be permuted. This gives a seven-dimensional class space including the constant, with parity checks 0x50a, 0x30c, 0xaa and 0x5a. The complete [restricted generator and phase check](shift_rank7.py) passed all 3,133,452 inputs and all prefix HMR histories.

At its tail entry it exposes F1, F4, F8 and the three parities F2+F6+F10, F3+F6+F9 and F5+F6+F7. Recovering F6 as (240 AND 310) XOR 2032 costs one CCX and then converts the three parities to C2, C3 and C5 by CNOTs. With the verified eight-dimensional tail this spends the extra decoder saving, giving the same −3/8. The two constructions replace the same instructions. An improvement of more than 24.15 cost points is still needed from the delivered file to pass 59,900.

The 13-product restricted inverse lane and 14-product forward even lane remain open. The first-five-class closure search tested 36,000 combinations of three-, four- and seven-switch component signal spaces, each with 31 possible output-containing hyperplanes, per direction and cyclic basis choice. The tested spaces did not admit either reduction. This constrains the enumerated CRT families. A network using genuinely different intermediate signals is outside that result.

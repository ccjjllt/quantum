# InvSqrt at 59,900

The shortest independent shot at the threshold is a seven-CCX realization of five jointly computed Phaser C rotation predicates. A hit saves one full Toffoli per shot. The architectural experiments below separate the arithmetic precision of a phase encoding from the cost of constructing it on the physical wires.

## Baseline and price

Parent KMX SHA-256 is `d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73`. Existing Gate B receipts cover three salts, each with 200,540,928 shots. Scores are 59,924.134632, 59,924.152428 and 59,924.131965. Expected charged gates from the circuit ledger are 1427.34375 Toffoli-like, 5.5 T and 33 general rotations. Put U=2^64, m₀=58,803,256. For positive tick margin m and average general rotation count r, the scorer gives

    eps = π m / (U r)
    R(r,m) = r [0.14 log₂(U r / (π m)) + 1.325]
    C = Toff + T/4 + R(r,m),       score = Q C.

R(0,m)=0. With R(33,m₀)=235.840794416 the static expected score is 59,924.143599. At 36Q the worst existing Gate B receipt needs a saving strictly above 0.670901 TE/shot to project under 59,900. Salt variation for edited bytes is unmeasured. [Scoring implementation](../../../../../data/competition/verifiers/invsqrt/verify_submission_invsqrt.py) · [Gate B empty salt](../../../artifacts/20261201_breakthrough/verify_joint_m653125/s0/verify_joint_m653125_empty.json)

Let k count *all* additional Toffoli-equivalents per shot outside the general rotations, including reversal, HMR phase repair and T/4. The exact delta is k+R(r,m)−R(33,m₀); multiply by 36 for the score delta. The table gives the positive saving before k, and the largest integer k that still projects below 59,900 on all three baseline receipts.

| New margin | 33 rotations, saving / max k | 32 rotations, saving / max k | 31 rotations, saving / max k |
| --- | ---: | ---: | ---: |
| 58,803,256 | 0 / none | 7.345576 / 6 | 14.684840 / 14 |
| 250,000,000 | 9.646376 / 8 | 16.699638 / 16 | 23.746587 / 23 |
| 450,000,000 | 13.564122 / 12 | 20.498664 / 19 | 27.426894 / 26 |

The per-rotation charge at the baseline is 7.14669 TE. Removing one rotation also loosens eps on the remaining 32. At fixed r=33 each doubling of m saves 4.62 TE. At zero incremental gate cost and 33 rotations, m>65.031 million suffices for the threshold. At 33 rotations the absolute ceiling m≤tol(max_x)=621,138,291 gives 15.712373 TE or 565.65 cost points. With 34 rotations the same 250M/450M cases save 2.586992/6.623458 TE before k. With 35 they lose 4.478332/0.323148 TE. At 36 rotations even the theoretical margin ceiling loses 4.931977 TE. Adding a precision digit deserves a different price according to whether it changes an existing predicate, adds a general rotation, or shifts a quotient carry.

## What the pinned phase actually does

The official target uses r=floor(2^65/√x), t=((r+1)≫1) mod U, τ=r≫25. The native phase is accumulated first and rounded once. In the pinned row order the 33 general angles are close to negative powers of two of 2^28 through 2^60 ticks. Keep the fixed Clifford/T signs and substitute these exact negative dyadics, giving a nominal phase p, lifted nearest to t. In the band e=floor((22−bit_length(x))/2), put G=2^(28+e), y*=round(t/G), y=floor(p/G). The following split is an identity in integer ticks. Each row comes from the pinned bytes on the zero measurement tape.

| x | G y*−t | G(y−y*) | p mod G | native angle offsets | actual error | τ−abs(error) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 484 | +7,809,031,447 | −51,539,607,552 | +1,073,741,824 | −7,262,163,693 | −49,918,997,974 | 58,803,288 |
| 1,395 | −1,310,151,168 | −25,769,803,776 | +2,415,919,104 | −4,715,460,630 | −29,379,496,470 | 58,803,256 |
| 1,274,250 | −34,391,487 | −805,306,368 | 0 | −75,529,273 | −915,227,128 | 58,803,258 |

The coarse nominal output on all three witnesses is **three integer bins low**. The native angle fit pushes all three further negative. The ~562M error is characteristic of tight inputs near the top of the domain. At x=484 the absolute error is nearly 50 billion ticks; this x has the worst error/tolerance ratio. At the largest legal x the pinned margin is 388,813,603 ticks. Neither synthesizer precision nor one input at max_x accounts for the 58.8M optimum.

At x=1,274,250 the three lowest sign-coded coarse predicates are already zero. With all higher predicates frozen, setting any of them only moves the nominal phase further down. Thus repairing just those three low output bits toward target **cannot improve this witness**. A change in carry into a higher digit or a different phase feature has a concrete purpose. A further comparison holds the normalized input n=4^e x fixed. At x=484, the exponent-zero run on n=1,982,464 already explains −26,550,706,944 ticks of the nominal error after rescaling. The exponent-dependent path adds −16,106,127,360 ticks and target rounding adds +23. At x=1,395 those terms are −18,490,020,352, −6,174,015,488 and 0. These pairs isolate an exponent-dependent component without assigning it to a particular gate.

An archived full-input refit on the earlier 33 predicates reached about 58,803,292 ticks in its own diagnostic conventions. The gain from repeating such a fit alone is negligible. [Existing fitted result](../../../artifacts/20261201_breakthrough/diag_v5/lp33_delta.json)

### Source of the discrepancy at the terminal divider

The pinned ordinary square-root produces t=511−R with R=floor(√(n≫4)). A formal trace leaving every interior CCX product independent recovers the same seven complemented operand coordinates at all the inspected full divider rows. The physical operand at PC 6979 is d=257+2·LE(q15…q21)=R OR 1 on ordinary inputs. R has eight variable output bits, d has seven. The separately encoded x=2 root is treated by its own path.

The signed numerator U can be recovered **before** the phase readout. The 14 signed row frames expose U mod 2¹⁴ via their consumed digit parity and a second congruence modulo 2d. Odd d makes the latter coprime to the remaining power-of-two modulus after removing its common factor of two; the valid signed interval distinguishes the representative. The low-nine-bit output cone downstream of PC 8415 depends only on this signed row frame, d and two reset wires. The first tapered half-step adds a deterministic 1/2 in its own row units. The physical base terminal quotient is (2³⁵+256U)/(2d) in normalized grid units. With n=4^e x and u=n/(16d²)−1, its ideal numerator is U*=2²⁷[(1+u)^−½−1]. Compare U₂=2²⁷(−u/2+3u²/8) to distinguish the ideal terms beyond quadratic from the remaining integer discrepancy. Displayed numerators are rounded.

| x | d | recovered U | U*−U₂ | U₂−U | total U*−U |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 484 | 353 | 381,297 | +7.633692 | −4.270056 | +3.363636 |
| 1,395 | 299 | 90,916 | +0.104113 | +4.853731 | +4.957844 |
| 1,274,250 | 283 | 377,283 | +7.396026 | +0.770048 | +8.166074 |
| 1,518,773 | 309 | 393,689 | +8.400543 | −1.014430 | +7.386113 |

At 1,274,250 the terminal input predicts 60,876,895.434629 normalized units before native tail rounding. The measured native word resolves that rounding directly. The ideal is 60,876,899.128118 and the nominal phase produces 60,876,896. The physical divider word at PC 9066 is 60,876,895 on the pinned branch. The downstream nominal phase encoding adds one bin. At x=484 and x=1,395 the respective physical words are 48,806,444 and 57,496,676, both one below the floor of the base terminal quotient. For x=1,518,773 and x=3,133,452 those words are 55,761,363 and 38,821,142, which coincide with the base floor; the downstream nominal encoding adds one bin in each case. The discrepancy at 1,274,250 is already present upstream. Its dominant component relative to the exact quadratic is the 7.396026-unit higher-order term, of which the signed cubic alone is 7.359791. At 1,395 the higher-order remainder is only 0.104113 against a 4.957844-unit deficit. The two locations therefore test different repairs. Comparing to the Taylor polynomial quantifies how much a cubic correction could buy; identifying a particular original higher-order source gate requires a stage correspondence. [Source-bound divider trace](actual_divider.py)

The public sources have different coordinate and rounding conventions. The Rithvik m04 file adapts a builder interface and terminal feed, while j13 describes a historical row/junk schedule. The actual archived build selects j03/j11. Even this historical arithmetic model returns a word one unit above the pinned nominal word on x=1,274,250. ThemBones R37 is a separate mathematical family. Attribution of the whole three-bin error to one named public source line would require a correspondence with the actual KMX at that boundary. The physical output split above is exact without that correspondence. [Source and interface analysis](architecture.md)

`eval_margin_tradeoff.py` uses packed pinned-KMX replay, exact target/tolerance integers and cutting planes. It evaluates five precision models in addition to the parent fit.

- Carry taps add one to three rotation predicates at actual divider cuts. They use existing physical wires and add zero Toffolis. The extra angles are charged.
- Live-wire XORs modify one to three existing low-angle predicates with a CNOT sandwich. Each costs zero additional Toffolis, T gates and qubits.
- The oracle repairs selected nominal low-digit values in each exponent band. It measures the value of more accurate quotient information. Its realization cost comes from the supplied complete round-trip budget. Its failure can also identify a carry that must exit the modeled field.

- The signed cubic proxy uses H=n−16d² and d̄=16⌊d/16⌋+8. Its lowest-cost proposal is C=+8 for sufficiently negative H, −8 for sufficiently positive H, and zero otherwise. The threshold is 128|H|≥9d̄². The two- and three-magnitude-bit variants use three and four distinct thresholds, respectively. A sign test, magnitude comparisons, application/reversal and phase repair are chargeable until an implementation proves they are already available.
- `cubic-word` propagates round(128C/d) through the existing sign-coded phase word. `cubic-tail` changes the physical signed remainder frame at PC 8415 by C and replays the native forward rotation controls. Both retain the fixed-phase reference contract. They give separate estimates for phase-word and divider-tail designs. Both bypass the exceptional input x=2 and retain it in every LP. The sign, comparisons, bypass and carry logic all enter the implementation budget. The latter needs a matching repair of the inverse data path and old measurement phases before it can become a KMX patch.

On the fixed witnesses and old angle values, the one-magnitude-bit cubic gives the following integer tick errors.

| x | Baseline | Adjusted phase word | Adjusted divider-tail controls |
| ---: | ---: | ---: | ---: |
| 484 | −49,918,997,974 | +1,636,679,997 | +18,038,881,673 |
| 1,395 | −29,379,496,470 | −29,379,496,470 | −29,379,496,470 |
| 1,274,250 | −915,227,128 | +80,916,495 | +80,916,495 |
| 1,518,773 | −833,378,601 | −207,212 | +242,138,890 |

The unchanged row at 1,395 puts a ceiling of 58,803,256 ticks on either fixed-angle amendment. The full LP refit is essential. Charge the implementation via `--compute-teq k1 k2 k3` for the selected conditional family. For example, at 250M margin and 33 rotations, eight additional TE project to 59,864.88 using the most expensive original receipt; nine project to 59,900.88 and miss the target.

The default deletion pool contains the two lowest nominal powers in tick units. Single and double removals are refitted separately. Repriced T, Clifford and zero angles are counted from the resulting integer angles. The full-domain margin for returned angles uses integer arithmetic. The exact continuous LP certificate applies to its selected support, ±2^45-tick box and fixed winding. Inspect its reported bound or gap when exact recovery fails. The program emits Gate B projections, along with the limiting x and proposed angles. [Margin script](eval_margin_tradeoff.py)

## A priced reversible full-feed row

For a b-bit variable operand v, let d=2^(b+1)+2v+1. Keep w=b+3 signed remainder bits, one feed f and one clean temporary. The complete reversible map is (v,r,f,0) ↦ (v,[2r+(2s−1)d+f] mod 2^w,s,0), where s is the old sign of r. A cyclic permutation of (f,r) supplies the shift. Set σ=1−s. Both choices ±d are odd, so the low output toggles and its old bit supplies the carry into bit 1. The higher effective operand bits are v XOR σ on b lanes, then 1 XOR σ and σ. On the b+1 carry positions use a reversible majority ladder up and an unmajority-and-sum ladder down. Each position costs one CCX in each direction of the ladder. The top bit uses CXs. The row restores v and the clean work bit and retains s in the old feed wire. No HMR phase debt arises. [Explicit gates](divider_row.py)

| b | Physical wires involved | CCX per forward row | Literal inverse CCX | T / general rotations |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 21 | 18 | 18 | 0 / 0 |
| 7 | 19 | 16 | 16 | 0 / 0 |
| 6 | 17 | 14 | 14 | 0 / 0 |

For this full-row kernel and a model with 28−b full rows, the full-row forward-plus-literal-reverse charge is exactly 4(b+1)(28−b), or 720, 672 and 616 gates respectively. The 7→6 saving of 56 is relative to this specific clean reversible schedule. It excludes tapered rows, special feeds and conversion to/from the existing signed quotient, plus any savings already realized by the parent's measured cleanup. A 35Q global schedule must place all the retained numerator/quotient and exponent information alongside these row wires. Seven fixed signed cases at each b checked both directions locally. On Kaggle `python divider_row.py --b 6 --emit forward` prints the gate fragment.

## A 30-rotation non-power-of-two encoding

This construction establishes that 33 general angles are unnecessary for the **target precision**. It specifies 30 Boolean digits and a three-bit offset. Its economic question is the cost of producing those predicates on the divider's actual wires.

Work modulo P=1/8 turn since a three-bit offset c contributes cP with one T and two Cliffords. Set N=2^30, J=N−2^24 and h=1/[4(2J+1)] turns. Use 30 angles 2^j h, j=0…29. A binary word 0≤n<N represents n h mod P, and P=(J+1/2)h. The code therefore has two interleaved grids on the initial interval of length s=(N−1−J−1/2)h=0.0019841268 turns. There the maximum ideal rounding error is h/4. Elsewhere the original grid guarantees h/2. An eighth-turn wrap is absorbed into c. For the overlap, if m=round(2v/h), an even m selects n=m/2; an odd m selects n=J+(m+1)/2 and decrements c. Here v is the residue of the target mod P. Either adjacent representation can be compared at the overlap boundary.

The largest-error unit is U h=2,181,570,688.99975 ticks. For 1/√x below s the worst possible tick margin is at least 621,138,291−Uh/4−15. The 15 ticks cover rounding **each of the 30 basis angles** to a native integer tick. Outside that fine band the tolerance is already at least U(s−1/U)2^−24−1, leaving over 1.09 billion ticks after paying Uh/2. The one-tick allowance deals with the rounded target at the cutoff. Thus an ideal-target encoder with the serialized angles guarantees **m≥75,745,600 ticks**. The explicit six-witness check gave a minimum of 320,011,219 ticks; only the analytic lower bound is used to price this proposal.

At that guaranteed margin R(30,m)≤212.28910. It leaves **22.88 additional nonrotation TE** above baseline at 36Q to beat 59,900. Exchanging the entire 04 Phaser, whose old charge is 99.25 Toffoli-like plus two T, gives a budget of **122.63 TE** for the new phaser including its carry logic, routing, literal T, erasure and all inherited phase debts, assuming the rest of the circuit's gate charge and this margin. Re-encoding a noisy arithmetic approximation can shrink the margin. Use `--feed-u64` on its actual pre-encoder phase. The multiplier implicit in v/h is sparse: 1/h=2^33−2^27+4. Overlap selection and the top-digit carry still need physical implementation.

A lower bound on any fixed set of unconditional general rotations is 22, even allowing arbitrary combinations of eighth-turn phases. Restrict to x≥65. All target acceptance intervals lie in (0,1/8), and they are pairwise disjoint. The adjacent separation is smallest at the largest x: the exact separation after subtracting both tolerances is 420,581,691 ticks. A fixed HMR tape and an r-bit firing pattern determine the phase modulo 1/8, so 2^r≥3,133,388. This leaves room below 30; an actual 24–29 angle basis and cheap predicates remain open. [Existing interval audit](../20261202_35q_audit/research.md)

## Arithmetic budgets and competing designs

The split-root equations, real-function bounds, fixed-point six-bit construction, carry limits and historical terminal row formula are in [architecture.md](architecture.md). The separate [integer prototype](b6_integer.py) implements the certified fixed-point scheme. Its native dyadic exposure guarantees at least 67,753,689 ticks before combining it with a different output encoding. A second precision model in [folded_phase_code.py](folded_phase_code.py) provides individually adjustable division precisions, terminal word precision and quadratic, cubic or tilted rational correction. These are alternative numerical contracts. Passing the native word to the 30-angle encoder needs a fresh margin evaluation.

For unchanged nonrotation work, the present expected C is 1664.559544. The following are strict **total** TE ceilings, including the measured or budgeted general rotations.

| Physical Q | For <59,900 | For <55,000 | For <50,000 | Score at present C |
| ---: | ---: | ---: | ---: | ---: |
| 36 | 1663.8889 | 1527.7778 | 1388.8889 | 59,924.14 |
| 35 | 1711.4286 | 1571.4286 | 1428.5714 | 58,259.58 |
| 34 | 1761.7647 | 1617.6471 | 1470.5882 | 56,595.02 |
| 33 | 1815.1515 | 1666.6667 | 1515.1515 | 54,930.46 |
| 32 | 1871.8750 | 1718.7500 | 1562.5000 | 53,265.91 |
| 30 | 1996.6667 | 1833.3333 | 1666.6667 | 49,936.79 |
| 26 | 2303.8462 | 2115.3846 | 1923.0769 | 43,278.55 |

Three specific architecture checks narrow the alternatives.

1. **Literal streaming lookup.** The folded encoder has a constructive, expensive, 34Q gate-level upper bound. Keep the 22 input wires, nine clean carry wires, two half-address equality flags and one output wire. With 11 controls, an ordinary clean AND chain computes a target in 9+1+9=19 CCXs. For each address on which an output bit is one, compute both half matches, toggle the output with one CCX, and reverse the matches. This uses 77 CCXs. For each output digit run its oracle, rotate, and uncompute. With H the sum of the Hamming weights of all (n,c) codes the exact implementation price is 154H Toffolis, 1 T, 30 general rotations, 34Q. The all-input script counts H. Distinct valid phases imply at most one all-zero code, so H≥3,133,451 for the ideal encoder. This establishes how far a literal table is from the frontier. Reuse or arithmetic structure in its decoder is essential.
2. **Direct piecewise-quadratic phases.** One specific small-error partition uses normalized bins of width 8192, a midpoint and the quadratic Taylor polynomial. At the lowest bin |u|≤1/257 and the exact relative remainder is bounded by √(1+1/257)(5/16)(1/257)^3/(1−1/257)^(7/2)<1.88e−8. Consider only k=0. The physical domain hits 255 bins, each with at least two adjacent integers. In a literal per-bin monomial emitter, even the constant value and the coefficient of the least input bit are nonzero general rotations in each bin. Both magnitudes lie strictly between 2^−64 and 1/8 turns. That gives at least 510 charged rotations. At the theoretical margin ceiling those alone cost ≥3684.01 TE, already >95,784 cost at 26Q. This rules out the literal quantum-selected emitter. A shared coefficient loader plus arithmetic evaluator changes this count and needs a live-wire schedule. A single reusable out-of-place multiplier retaining two 24-bit factors would already need 48 operand wires.
3. **Table seed plus a multiplicative refinement.** One inverse-sqrt Newton step from y=(1+e)/√n gives final relative error −e²(3+e)/2 exactly. A positive seed and a uniformly guaranteed 2^−24 target require |e|≤2^−12. A fixed seed on a continuous bin [a,b] incurs worst error ≥(√b−√a)/(√b+√a). Covering [1,4] therefore requires at least 1420 constant seed bins even before quantization for this one-refinement contract. Interpolated seeds, discrete-only certificates, Padé and streaming multiplication change the problem. The six-bit midpoint-root/cubic construction above gives an explicit alternative to this large table. The available evidence includes no complete 26–35Q non-divider circuit below the target.

## Open physical target and Kaggle use

The priority local target is Phaser C, pinned zero-based physical lines [10909,11010), inside the wider fusion requested. Eight unconditional CCXs, five independent rotation predicates and two scratch wires are costed. A successful mixed-control seven-CCX schedule would project to 59,888.13–59,888.15. The script checks all 256 local rows, exact original angular literals and the coefficients of every independent measurement sign before emitting a window. A budget miss leaves the search open. [Search formulation and scope](phaser_c7.md) · [Search and replay](phaser_c7.py)

The running restricted normalizer searches, if successful at their specified costs, respectively project to about 59,852 and 59,888. This work adds an independent 36-point candidate with a different interface and does not start another normalizer search.

A separate open target is the full 12-CCX postPhaser map on 95 legal input words. Its old cost is 12.5 including one half-active CCZ. A changed intermediate must deliver the seven output values and inherited/created phase debts; an 11-CCX realization with at most the same half-active CCZ would save ≥1 TE. Existing five-AND folded-function and fixed-boundary suffix exclusions prevent simply adding up single-window algebraic savings. Changing the nonlinear trajectory across the middle is the surviving opportunity. The normalizer searches already on Kaggle have their own gates and budget. Published cross-row carry bounds for the old trajectory do not demonstrate a payable multi-row divider replacement. [PostPhaser care map](../20261202_exact_followup/post_research.md) · [Fixed suffix bound](../20261202_phaser_post_fusion/post_suffix_six.py) · [Late divider audit](../20261202_invdiv_late/early.md)

The [seven-input divider trace](actual_divider.py) reproduces the physical numerator and word tables separately from the LP. Copy the scripts and pinned KMX into the Kaggle session. Run the following from the scripts directory, changing the pin path to the mounted file. The commands are independent except for the b6 feed producer and consumer. The phase search uses a single CPU and can wait until the existing four-core normalizer job finishes.

```sh
python eval_margin_tradeoff.py --kmx /kaggle/input/YOUR-DATA/invsqrt_joint_m653125.kmx --full --exact-lp > /kaggle/working/margin.jsonl
python folded_phase_code.py --all
python b6_integer.py --all --feed-u64 /kaggle/working/b6.u64
python folded_phase_code.py --all --feed-u64 /kaggle/working/b6.u64
python phaser_c7.py --seconds 1800 --out /kaggle/working/phaser_c7_window.kmx
```

Local scope of this study is source and receipt inspection, algebra, scalar witnesses and a 256-row fixed-window replay. The new full-domain calculations, LP solves, circuit searches, official verification and leaderboard scoring have no execution result in this experiment.

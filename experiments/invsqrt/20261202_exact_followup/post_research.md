# PostPhaser on joint m615625

The phase and value searches produced **0 verified Toffoli savings**. The immutable parent has SHA-256 `9fb854f82cf5ac48fa6c10a2db549952501b414092e26446eff9779ca005c07d`. Physical lines **11670–12088, one-based and inclusive**, cover the 419-instruction postPhaser core from `CX q27 q21` to `SWAP q27 q34`. The equivalent zero-based interval is `[11669,12088)`. The preceding six-lane swap bank falls partly inside the approximate search interval. The core has 12 unconditional CCXs plus the half-active `CCZ q35 q19 q22 if b534` at line 12055, giving **12.5 Toffolis/shot**. The local core and the full suffix were examined on the pinned bytes. No KMX edits or fresh classical IDs resulted.

## Exact care set and output functions

Bit-parallel evaluation of the prefix covers every legal integer from 1 through 3,133,452. The first nine guarded data sandwiches cancel, a single CCX reads unwritten b2124, and the final guarded CNOT preparation exactly reverses after the intervening phase. This establishes that the basis inputs to the core are the same on every transcript. The three scratch inputs q18, q19, q20 are zero. Seven bits, in little-endian order `[17,21,22,27,30,34,35]`, take **95** distinct values. The output order `[17,18,19,20,21,30,35]` produces **93** distinct values. All 36 physical wires were represented and q22, q27, q34 are clear on exit.

`postphaser.py --table` prints the full 95-row map with each input's multiplicity, output, and the three residual phase coefficients in little-endian b534, b535, b536 order. Each residual is the XOR of the measured Boolean and all local corrections on its outcome. The truth table and multiplicities have SHA-256 `7610497773c6608f099116887195851b42d9417e9e085a89adaefd09e6ff5d13` using the serialized tuple list in the script. The phase coefficients on b530–b533 cancel exactly. For the three incoming signs, b465 multiplies output q18, b468 multiplies output q20, and b469 multiplies output q19 in the specified physical output order.

## Five ANDs are necessary for the folded six-input function

Let a and b be the two input bits q17 and q30. On the 95 reachable rows, q18 immediately before line 11917 is `ab XOR f(a XOR b, q21, q22, q27, q34, q35)`. Every one of the 64 six-bit tuples occurs. The truth table of f is `0x2e2959f50852738e`, with the first argument in the least significant input position. Its Boolean algebraic degree is five.

The first five CCXs give a five-product construction for f. Use the ordered columns `[1, u0, ..., u5]`, appending each product after computation. Each mask denotes an XOR of the selected columns. The five pairs of control masks are `(58,8), (34,74), (320,210), (20,810), (66,386)`, and the final output mask is `3740`. The script checks the construction on all 64 rows.

Suppose a four-AND affine/XOR circuit existed. Fixing a nonconstant control of its first AND to 0 or 1 makes that product affine on both hyperplanes, leaving at most three ANDs. We checked every nonzero linear normal and both sides. Of 126 restrictions, 64 have degree five, which exceeds the degree-four maximum for three ANDs. Fifty further quartic restrictions fail an exhaustive three-AND synthesis check. Five quartics remain possible and seven cubics were conservatively allowed. **Every one of the 63 normals has an impossible side.** The exhaustive quartic check enumerates the first product modulo affine changes. In a degree-four circuit the third AND must use the second. After normalization it multiplies an affine selector in the input and first product by the second product plus an affine term. One selector side must be affine in the first extended basis and the other must fit one more product. These conditions are checked across every permitted first product and selector.

This closes the prior timed-out four-AND searches for f. It leaves open a five-product seven-input design for q18 that combines the ab term and f.

## All 26 spectator wires in the local cleanup calculation

Following the backward-closure method in `20261201_breakthrough/codex_chiprog_synth.md`, the enlarged ambient space S contains the constant, **all 36 entry wires** and all twelve original product values. The starting space C contains the constant and all exit wires. At each step add `S ∩ (quadratics(C) + D)`, with D the span of the three outgoing measurement debts. This grants arbitrary affine combinations of the original functions and arbitrary quadratic cleanup on available wires. On 4,096 seeded physical input draws, the dimension of S is 46 and C grows **34 → 36 → 37 → 38**. The fixed point still excludes the three entry pins q22, q27, q34. A rewrite with this value span, these exit debts and purely quadratic cleanup remains impossible even with all unchanged spectator wires available. A changed nonlinear intermediate or a changed boundary can evade the bound.

## The conditional cubic cannot be paid by diagonal Cliffords anywhere in the original suffix

Starting immediately after `HMR q30 b534` at line 12049, we allowed placement of arbitrarily many diagonal Clifford gates through the circuit's last instruction. The transcript fixes b534 to one and every other HMR outcome to zero. A universally correct fixed-path replacement would have to match this branch on every physical input. The sample has 32,768 deterministic legal draws and 32,606 distinct inputs.

For sign phases, the generators at a cut are the constant, current wire values and all pairwise products. For powers of i, add each wire as a generator over integers modulo four. Affine basis changes preserve this group since S on an XOR is a product of two S gates and a CZ. An HMR can only shrink the surviving wire span. At a CCX, all newly available sign terms contain its changed target. A CSWAP preserves the XOR of its two target wires, so one changed target also spans the new terms in that case. The calculation includes global phases and exact cancellations of odd S exponents at different times.

The low-bit S-exponent space has dimension **644**. The sign subspace has rank **17,948**. Appending the `q35·q19·q22` truth column taken immediately before line 12055 raises the rank to **17,949**. A deterministic dual vector of weight **8,840** has even dot product with each sign pivot and odd dot product with the required cubic. Its packed little-endian SHA-256 is `edc08b9641f19d2a37d0d5254d582a1e4b3e266f6b50a93c71f50999fc9858eb`.

One or two T or T-dagger gates cannot fill the gap on this transcript either. The pointwise parity of their predicate masks must vanish to reach a sign using only even-exponent corrections. With one gate its mask must vanish. With two gates the masks must coincide, so their combined action is an S, S-dagger or the identity, all included in the computed space. Allowing an input-independent phase also allows complementary masks, which reduce to the same cases up to that phase.

This extends the earlier bounded-window certificate in `20261202_norm_phaser/phase_bounds.py` to the complete suffix for diagonal Clifford corrections on the fixed value trajectory. Borrowed nonlinear data, moving the measurement earlier, additional T gates, and changing the value trajectory are outside this certificate.

## Reproduction and scope

From the invsqrt worktree with the repository's Python 3.12:

```sh
../../.venv/bin/python -B experiments/invsqrt/20261202_exact_followup/postphaser.py
../../.venv/bin/python -B experiments/invsqrt/20261202_exact_followup/postphaser.py --table
../../.venv/bin/python -B experiments/invsqrt/20261202_exact_followup/post_suffix.py
```

Both scripts executed successfully with the pinned KMX. All calculations used Python integers in memory. The study used the old `postphaser_probe_v1`, `postphaser_sat_v3`, `codex_chiprog_synth.md` and the prior conditional-phase work for comparison. The care table was regenerated from the current KMX. No official verifier, Kaggle job or leaderboard submission ran.

## Compressed inverse-normalizer phase payments

Three incoming phase products admit data-interface formulas using only Z and CZ. Write addition for XOR, n for the normalized input immediately before one-based line 33887, and x for the raw output immediately before line 34478. Let Fk be the class threshold e≥k, C2=F2+F10 and C3=F3+F9. Both C2 and C3 belong to the eight-dimensional selector space.

```text
F10·xj = nj + F1·n(j+2) + (1+C2)·xj                 (j=0,1)
F9·x3  = (1+C3)·x3 + (1+F1)·n3 + (F1+C2)·n5 + (C2+C3)·n7
```

For e=0,1,2, the corresponding normalized bit n(j+2e) equals xj. Low normalized bits below 2e vanish. For example, splitting F3·x3 over its first three excluded classes gives the terms on n3, n5 and n7. The high threshold components F9 and F10 can replace the missing thresholds in their coefficients since these normalized low bits already vanish on those classes. Each term is an affine class function times one wire, or one wire alone, so its sign is implemented by a sum of Clifford Z/CZ taps.

The source obligations are F9·x3 on b520, F10·x1 on b526+b528, and F10·x0 on b528. F10·x3 vanishes. The formulas use **zero additional T or Toffolis**, require no snapshot register and apply to any shift implementation with the stated interfaces. The raw support sizes are 8, 2 and 2. `post_norm_payments.py` verified the normalized interface by exponent class and the three Boolean identities on all **3,133,452** legal inputs. Applied as part of a compressed-decoder candidate, these are the phase payments enabling the separately costed tail. They have zero independent cost delta on the stock decoder, whose four replaced taps are already Clifford.

On the (0xf0,0x30c,0x50a) rank-eight CRT network, `post_norm_snapshots.py` relaxes the five available snapshot wires to unlimited storage. S is the span of every class indicator, the normalized and raw registers, and every historical intermediate data value. For each live-flag subset in the rank-eight tail scheduler, the initial space C contains raw data and the current surviving flags. Repeatedly adding S∩Q(C), where Q is the Boolean quadratic span, grants every historical form potentially restorable by measurement and free phase corrections. On 2,297 legal witnesses the history has rank 62. In **all 1,000 scheduler states**, the class-only part of the fixed point equals the quadratic span of the currently live flags. Thus this mechanism contributes no new free erasure or class payment within that scheduler. A changed value trajectory or combining stored data with additional charged gates is outside the result.

## Angle offsets and the divider phase word

`post_rotations.py` checks whether quarter-turn offsets on any of the 33 existing arbitrary rotations could replace the two Phaser D T† gates. Modulo two in eighth-turn units, the required exponent is the XOR of their predicate columns. On 2,175 legal draws the 33 rotation predicates, all exponent-class indicators, and the constant have rank 44 and exclude that XOR. Adding the span of every current wire at each of the 3,249 possible affine-register cuts still yields zero fits. This excludes replacement by 0 or 1 T on the pinned basis path, allowing arbitrary quarter-angle offsets and a T on an arbitrary parity at any one cut.

For the seven-T conditional divider word, set only b1408 to one. On x=16…31 its mod-eight exponent has zero low bits and sign sequence `0001000001001011` in increasing x. The five ones yield a fourth finite difference of four modulo eight. Any integer sum of T/S on affine raw parities and Clifford signs is of degree at most three modulo eight in these four changing raw bits. All exponent-class signals are constant on this cube. This excludes a replacement acting only on affine raw bits and exponent flags at the endpoint, with any number of T gates. It leaves changes to intermediate arithmetic available.

```sh
../../.venv/bin/python -B experiments/invsqrt/20261202_exact_followup/post_norm_payments.py
../../.venv/bin/python -B experiments/invsqrt/20261202_exact_followup/post_norm_snapshots.py
../../.venv/bin/python -B experiments/invsqrt/20261202_exact_followup/post_rotations.py
```

All three commands exited 0. No official verifier or remote execution was used.

### Rank-seven normalized/raw endpoint payments

The four selector-space normals are (0x50a, 0x30c, 0xaa, 0x5a), using bit e for class e. In that space let A=F2+F6+F10 (1084), B=F3+F6+F9 (1592), C=F5+F6+F7 (1952), with F4=2032 and F8=1792. At both rank-seven decoder interfaces:

```text
Pj = A·(n[j+4]+x[j]) + B·n[j+6] + F4·n[j+8] + C·n[j+10], j=0,1
F10·x0 = P0
F10·x1 = P1
F9·x3  = P1 + F8·(n17+n19+x1+x3)
```

The factors are available linear class signals. Split each normalized/physical sum across its respective timing cut. This gives only conditional Clifford taps and costs zero new T, Toffoli, qubits or measurement coins. `post_norm_payments.py` checks all five mask orthogonality conditions, the normalized n0…n19 interface on every legal exponent class, and all three identities on 3,133,452 physical inputs. All mismatch counts are zero. The endpoints suffice for any shifter with these canonical datums.

### Two-gate relaxation with historical snapshots, rank eight

`post_norm_quartic.py` extends the one-gate optimistic model from `tail_snapshot_cubic.py` for the rank-eight named-state scheduler. On a 5D raw-input cube where every freely recoverable history signal restricts to an affine function, each quartic in those signals has even parity. Two value products and an arbitrary quadratic sign on their intermediates have degree at most four by backward substitution. The script constructs 1,304 such candidate cubes with 8,790 distinct legal vertices, and checks per state which ones have affine histories. Every class-only phase satisfying all applicable parity checks is granted a cost of two, whether or not an actual two-gate realization exists. Arbitrary sums of historical cubics retain the optimistic price of one. Across all 1,000 named live-flag states with three restorations, this relaxed DP gives **6.5**, the same number as its one-gate-only extension. This is a lower bound within the fixed scheduling and cost model. The physically verified rank-eight tail cost referenced in this study is 7.125.

`../../.venv/bin/python -B experiments/invsqrt/20261202_exact_followup/post_norm_quartic.py` exited 0.

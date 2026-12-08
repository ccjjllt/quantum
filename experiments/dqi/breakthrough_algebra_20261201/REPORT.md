# DQI frontier algebra, 1 December 2026

The physical improvement established here is **B18, −3 static CCXs and −1 expected Toffoli-like gates per shot at 900 qubits**. The two giant forward tensors really are polynomial multipliers. Their exact binary ranks, the global symmetric ranks of the large phase tensors, and the optimal B30 schedule remain unresolved. The proposed reverse interval contains only 14,064 static three-qubit gates in total. It cannot supply the assumed 27,888 reverse CCXs.

Use [the literal B18 replacement](../../../artifacts/breakthrough_algebra_20261201/b18_window.kmx.gz) for the half-open KMX line interval [115989012,115993339), counting register declarations in the original text. The enclosing condition stays in the caller. The replacement costs 6,092 additional CX, 25 additional CZ, two fewer X and the original HMR count in static counts. The decompressed KMX SHA-256 is 49b5bf7fa6af4a5414fde806daec576fe7f069137a6afe17746779e397d2c886. Native Kickmix parsed the saved local stream and counted 132 Toffoli-like instructions, down from 135. The archived reference is 3fb3bafb43fe78f55c2d3f8b8ca996dd20738f177992cef3fca227b481ffcc0f. All measurements and verifications in this study concern extracted data or local windows. No whole-decoder simulation, official verifier run, or leaderboard result was obtained. [Physical generator](p3_b18.py) · [98 projected physical masks](b18_projection_masks.json)

## 1A. One polynomial multiplication

Let n=d+1 be the number of payload words. The output has n+1 words. Denote the **binary separated rank** by P_m(n) for coefficient field GF(2^m), and the binary shared-scalar rank on k payload words by R_m(k). A separated rank-one term is one clean CCX on input parities, conjugated by CNOTs into its accumulator direction when implementing the abstract map with disjoint input and accumulator registers.

| Extracted round | d | Binary rank interval | Lower bound for 5 GF(4) + 3 GF(16) independent coefficient sites | For 5 GF(16) sites | For 3 GF(64) sites |
|---|---:|---:|---:|---:|---:|
| R951_1134T_0 | 25 | **692–1,134** | 1,171 | 1,135 | 1,026 |
| R959_1470T_0 | 33 | **904–1,470** | 1,531 | 1,485 | 1,341 |

The physical certificate checks the whole tensor at each site. Take the first two distinct left lane spaces as the two input axes. In the right slot, express the final lane's twelve covectors across bases of all preceding lanes. Every projection is invertible. Changing these bases gives exactly one word relation, the sum of the lane words is zero. On the output side all lane spaces are independent. Normalize each lane by an invertible slice. Its 24 scalar slices commute with one common irreducible 12-by-12 matrix, and its slices on each input axis are a field multiple of the corresponding reference slices. This identifies the two common field coordinates and distinct projective slopes. Evaluation of a degree at most n−1 polynomial at n+1 distinct projective points has one dual parity check with all weights nonzero. Scaling the right lanes and the output lanes absorbs those weights. The recovered modulus is 0x1c0f for the first window and 0x1897 for the second. The comparisons covered 93,312 and 120,960 binary matrix entries. [Physical tensor certificate](p1_physical.py)

**Exact coefficient-field rank.** Over GF(q) the rank in GF(q) multiplications is n+ceil(n/q). A nonzero scalar pair induces an injective map on n payload coefficients. Each nonzero left functional vanishes on exactly one of the q+1 projective scalar lines. Counting contributions over all lines gives qR ≥ (q+1)n. For the matching construction, split the payload into blocks of at most q coefficients. For a block of w coefficients use w finite evaluation points and infinity, interpolate w+1 coefficients and overlap-add. The finite-point Vandermonde determinant is nonzero. For q=4096 the exact count throughout the requested range is d+2. The binary price 42 per field multiplication is an upper bound. [Coefficient-field constructor and checks](projective_blocks.py)

**Binary lower bounds.** Restrict the inputs to (a0,a1)=s(u,v). Polynomial multiplication by u+vX after the n shared products is injective, hence has a linear left inverse. Every nonzero binary left parity on the two field words vanishes identically on one GF(4096)-line. Summing gives P_m(n) ≥ ceil((2^m+1)R_m(n)/2^m). A stronger argument works with a subfield F=GF(8). Each binary parity is uniquely Tr(ell) for an F-linear functional ell on the eight-dimensional scalar space. The code formed by the list of ell's has dimension eight. Its weight on a vector counts the terms surviving restriction to the F-line it spans. This restriction contains shared multiplication on 4n independent F-words. Its minimum distance is consequently at least R_3(4n). The shared-scalar inverse-triple inequalities and their integer refinements give distances 596 and 780 for the two sites. In the integer refinement, the three slack enumerations had 7, 120 and 3,060 profiles, with zero satisfying all necessary constraints. [Shared-scalar derivation](../shared_scalar_rank/README.md) · [Integer checks](p1_integer.py)

At length 691 and distance 596, the polynomial with factors (r−x) at roots 596, 610, 611, 691 gives code size at most 12,750,358. At length 903 and distance 780 the roots 780, 799, 800 give at most 12,927,727. Both are below the required 8^8=16,777,216. The checker verifies the signs at every admissible integer distance and the nonnegative q-ary Krawtchouk coefficients using integer arithmetic. Zero padding excludes all shorter lengths. The resulting lower bounds for d from 15 through 33 in order are 429, 455, 482, 508, 535, 561, 586, 614, 639, 666, 692, 719, 745, 771, 798, 824, 851, 876, 904. The upper bound at each d is 42(d+2). [Certificate generator](p1_codes.py) · [Delsarte, 1973](https://research.dial.uclouvain.be/entities/publication/7c6fb939-72d8-4dbd-a505-005a43543186)

**What the packing checks cover.** The mixed GF(4)/GF(16) tower, if its eight polynomial products are implemented independently, cannot win at any requested degree. Independent five-point GF(16) interpolation cannot win at either captured size. Three independent GF(64) coefficient sites are still viable on these bounds. For ordinary blocking of B into b parts, the separated evaluations have n+b slots. Below seven blocks no evaluation slope gets the seven-copy discount. At seven or more blocks even the optimistic discount of 9 floor((n+b)/7) fails to pay for the additional slots throughout the requested range. The 372-term GF(64) witness likewise requires one unchanged scalar for its 25 payloads. Both full physical tensors have distinct slopes.

For a direct two-scalar Fourier test, set p_t=Tr(a0 z^(ft)+a1 z^((f+k)t)) and combine payloads with exponents jk. The desired band consists of f+jk. The enumerator checks the other Frobenius exponents for collisions, over every stride up to multiplication by a unit of the cyclic group. In this contiguous-band construction the longest feasible payloads over GF(16) and GF(64) have 3 and 15 words. Over GF(4096) the best support-interpolation costs found for n=26 and 34 were 3,216 and 4,056. These results leave general higher-place CRT, other trace encodings and joint algorithms across coefficient sites open. There is no verified sub-42(d+2) mask table from these searches. [Tower, blocking and Fourier checks](p1_bounds.py)

## 1B. Continuant fusion and the proposed reverse

| Zero-based KMX lines, end excluded | Static three-qubit instructions | Unconditional HMR opcodes |
|---|---:|---:|
| [92170000,93030000) | 27,616 CCX | 808 |
| [92170186,93034873), complete 34 census rounds | 27,726 CCX | 808 |
| [129000000,131000000) | 13,631 CCX, 56 inline-conditional CCX, 377 inline-conditional CCZ | 2,400 |

The last range also contains nested classical conditions, so 14,064 is a static upper bound on executions there. The complete forward span plus this reverse span contains 41,790 static three-qubit gates. The left/right/output ranks of the last two 1,470-gate rounds are (24,408,420) and (24,420,420). Only the former has the dimensions of a complete degree-(1,33) product on independent coefficients. In the DAG all 1,470 right controls of the second depend on the preceding round. The gap has 24 HMRs and 36 resets. The global 2,468×42=103,656 number comes from binning 141 sets of atoms by a left or right span of dimension at most 24. That criterion alone does not identify another 2,468/35 copies of either certified tensor. [Direct counting and symbolic matrices](continuant.py) · [Global census logic](../shared_scalar_audit_20261201/shared_scalar_audit.py)

For the specified shear model two successive steps give U'=U+AV and V'=BU+(1+BA)V. Merely accumulating (BA)V drops BU and must also preserve the live U'. For k=4 through 8 the four dense entries of the transfer matrix contain exactly 4k coefficient slots counting each entry up through its generic degree. Even if the 2k original quotient words are available for destructive reuse, holding all four entries explicitly costs 24k additional qubits, or 96, 120, 144, 168, 192 qubits respectively. Keeping the quotients as well costs 48k additional qubits. A direct construction from identity with ordinary interpolation uses (k+1)^2−6 field multiplications: three for step two and 2i+1 for each step i≥3. At k=4 that alone costs 798 CCXs at 42 per product, before applying the matrix or settling any HMR debt. These figures concern that explicit dense construction. Streaming entries, implicit storage and changing the arithmetic representation have other space costs.

On an HMR outcome m, erasing the 24-bit input A leaves the phase (−1)^(m·A). To reuse a dirty paired construction across the intervening decoder, its value defect must transport correctly through the intervening gates and its phase must match for every applicable outcome. Neither the two isolated forward tensors nor the DAG establishes those identities. I obtained no verified 900-qubit fusion or forward/return cancellation, and no optimality proof for that broader problem.

## 2 and 3. Phase tensors, return arithmetic and physical savings

The remainder gives the verified C25 mask identities, the C198 field intersection, both local flip calculations, the B18 splice and the four return zero tests. The C25 census finds 51 clusters of 25 CCZs. The firing-rate table lists 13 such sites at rate 1 on its sampled runs. The mask archive supplies full shot-zero tables for two of them. An all-history 51-site improvement requires an identity that covers the other sites and their actual guards.


# The measured phase tensors

All counts below are competition Toffoli-like gates. The source is the shot-zero compact tensor archive for frontier `3fb3bafb`. The compact extractor removes affine constants, independently recoordinates the input and W spaces, and records fired gates. Thus a certificate here represents cubic equality, plus the specified lower-degree repair in those compact coordinates. Rewriting conditional physical gate streams would also require the affine offsets, original wire bases, and coverage of the applicable classical histories.

| Tensor | Concise binary dimension | Proved symmetric cubic CCZ-rank interval | Saving certified |
| --- | ---: | ---: | ---: |
| C25_A and C25_B, each | 30 | 16–25 | 0 |
| C198_CCZ with both conditions firing | 120 | 55–198 | 0 |
| C126_MIX with its shot-zero conditions | 72 | 28–99 | 0 |

Here a CCZ on three binary linear parities contributes a decomposable third exterior power modulo degree at most two. This follows by expanding the Boolean product. Repeated indices have degree at most two, while each squarefree cubic coefficient is the binary determinant of its three parity columns. A change of basis in a row's three-plane consequently preserves its top-degree contribution. In any finite linear subspace of contraction directions, a row is active on at most seven eighths of the directions and gives an alternating matrix of rank at most two. The mean contraction rank gives the rigorous lower bound ceil(4 mean / 7). The checker evaluates all 512 elements of a deterministically generated nine-dimensional subspace for each table.

## C25 in field coordinates

The answer to the proposed trace-form question is yes, up to independent linear changes of coordinates on the compact slots and an explicitly computed quadratic phase. The recovered masks in `p2_c25_masks.json` encode five sites. The six input masks at each site evaluate binary bits x,y,u,v,a,b. Four W masks U,V,R,S act as output vectors when considering the cubic as W paired with a quadratic-valued map. Identify the first word's input forms (x,y) with the second's (u,v) across all sites. Identify the first output pair (U,V) with the second pair (R,S) across all sites. The checker proves these assignments extend to linear isomorphisms. The six-dimensional A,X,Y covector spaces form a direct sum of dimension 18, and the two output spaces form a direct sum of dimension 12.

For the first output, the clean mixed part is the sum of U(ax+by)+(U+V)ay+Vbx. On the second it has the identical coefficients after the two isomorphisms. Normalizing the first invertible matrix slice yields a six-dimensional field algebra. It contains a cyclic irreducible generator with minimal polynomial `0x61` at A and `0x49` at B, and all normalized slices commute with it. Thus the mixed parts are the same GF(64) scalar multiplication after identifying coordinates. Under the common output-word coordinates write

    H = sum_g V_g (x_g v_g + y_g u_g).

There is a field element J with J(V_g)=U_g and J(U_g)=U_g+V_g at all five sites. Its linear extension satisfies J²+J+I=0 and commutes with the entire normalized field, so it is multiplication by a primitive GF(4) element. The full defects are ((I+J)H,H). Choose omega=I+J and D=omega² H. Pairing each output with its trace-dual W word gives exactly the requested cubic

    Tr[W1 (A X + omega² D) + W2 (A Y + omega D)].

All 30 direction-contractions match the archive bit for bit. For each x_i the checker also prints the one W-mask of the quadratic Clifford repair x_i w_i, with zero mask for an absent term. These repair masks cover the compact representatives. The target tensor does not supply the affine constants stripped by extraction. We recovered the site coordinates by matching the first five parity-product rows of the pinned Tony Li D16 table modulo GL(2,2) on the two inputs of each row, and retaining embeddings for which the six-dimensional lanes and the field tests hold. The tables are an independently checkable witness.

## What the local searches exclude

For C25 the three basis bivectors from each row plane give 75 linearly independent bivectors. For every subset the kernel of its contraction map therefore equals the annihilator of the sum of its planes. Its concise dimension is exactly the span dimension computed from its masks. For two, three, and four original rows, the minimum dimensions are 6, 7, and 10. Each exceeds three times the proposed smaller row count.

Among the 53,130 five-row subsets, 12 have dimension at most 12. Five of these have dimension ten and no rank-two nonzero contraction. Four terms in ten variables would admit a nonzero direction annihilating the first three row planes, producing a rank-two contraction by conciseness. The other seven subsets have dimension twelve with zero or four rank-two directions. Four terms spanning twelve variables decompose as independent three-planes, so they have exactly 28 rank-two directions. This excludes every replacement of any subset of up to five original rows by fewer arbitrary mixed rows. The five-term individual dirty site has exact rank five.

A second checker enumerates support-preserving rank-three flips. Each five-row group contains one interacting triple, in positions 0,1,4. In its seven-dimensional support there are 11,811 row planes, 48 of which leave residual support of dimension at most six. Exhausting candidate triples gives four rank-three decompositions. Their five independent choices produce 1,024 states. All coexisting pairs have dimension six. Exactly 20 distinct coexisting triples have dimension seven. All of these are the interacting triples. The other 37,980 have dimension nine, so they are three volumes on disjoint three-planes. This latter decomposition is unique because the rank-two contractions recover the three planes. The component contains no pair or triple reduction. General longer moves and rank increases remain open.

## C198 and C126

Each 99-row C198 half is field multiplication up to independent binary basis changes. The halves have U/V/W space ranks 24/24/24 and combined ranks 48/24/48. The two conditions are b49190 and b49247. Nine individual V masks coincide. On the fired combined tensor the complete support-preserving two-row flip component contains 10^9 rank-198 states. Each of the nine overlapping pairs has ten decompositions into two row planes spanning its five-dimensional support. We enumerated all 20 possible planes in each such local pair and included the 180 frozen singleton planes. All 62,910 cross-family plane pairs have trivial intersection. A pair on disjoint planes gives a concise six-dimensional sum with unique two-volume decomposition. Consequently no support-preserving two-row flip leads out of that component or reduces the count.

To test the shared-scalar premise, regard each field tensor as U times W into the dual V slot. Use the same reduced row-echelon basis on V in both halves. In each half form the span of the 24 operators S_i S_0^{-1}, acting on V. This subalgebra is independent of the chosen invertible reference slice for a field isotope. All degrees of freedom on the other two slots have been eliminated. The two packed matrix spans have dimension 24 individually and dimension 36 together. Hence their intersection is the degree-12 subfield. If both halves used one common degree-24 field scalar under a single V identification, with only the U and W bases allowed to vary across lanes, the two dual-slot normalized field algebras would agree. The archived halves fail that stronger condition. The single-field witnesses have irreducible polynomials `0x19ecab9` and `0x10f5449`.

Even an aligned ideal GF(4) phase pair Tr(s(xw+yz)) requires **six** CCZs modulo degree two, allowing arbitrary three-slot mixing. A binary Karatsuba construction gives six. For the lower bound let P be the scalar's two-dimensional dual space. The payload quotient has dimension eight and the full cubic is concise. Every direction with a nonzero scalar component has contraction rank at least eight, since its block on the payload is nonsingular. If five row planes were enough, a direction annihilating any two planes would have contraction rank at most six, so the sum of every pair contains P. Thus the quotient span of every pair has dimension at most four. If one plane projected to a three-plane, each other projection would add at most one dimension outside it. All five together would span at most seven payload coordinates. Each row must therefore have a pure scalar factor. Over the three nonzero scalar assignments, this factor is active in exactly two. The required rank eight of each payload quadratic needs at least four active rows, hence at least twelve incidences. Five rows give at most ten. This excludes implementing the 33 clean phase atoms independently for 165 CCZs. It leaves joint cross-site decompositions open.

C126_MIX comes from 50 fired gates labelled b49482 and 49 labelled b49356. Their combination on this captured shot is one GF(2^24) multiplication isotope with an irreducible degree-24 witness `0x114bdf3`. Neither a physical savings estimate nor an all-branch equivalence proof follows from that shot-specific decomposition.

## Reproduction

Run `../../.venv/bin/python -B experiments/dqi/breakthrough_algebra_20261201/p2_cubic.py` and `../../.venv/bin/python -B experiments/dqi/breakthrough_algebra_20261201/p2_flips.py` from the DQI worktree. The small Python checks completed successfully. The frontier decoder, full official verifier and Kaggle scoring were not run.

# Return phases on the 900-qubit DQI binary

The combined B18 substitution saves **three static CCXs and exactly 1.0 expected Toffoli-like gates per shot**. It fits the original 900 qubits and uses the original classical bits. The counts assume independent fair HMR outcomes, as in the local circuit model. The physical equivalence preserves the original binary's behavior on all inputs. This work does not certify the original binary's success probability.

## B18 physical substitution

Run the following command from the DQI worktree with the shared Python 3.12 environment. With `--kmx` the emitter prints only the replacement instructions for the zero-based, end-exclusive KMX lines [115989012,115993339). Register definitions count as lines. The outer conditional remains in the caller. Without the option, the emitter prints its comparison to the original window.

```sh
../../.venv/bin/python -B experiments/dqi/breakthrough_algebra_20261201/p3_b18.py --kmx
```

The original B18 product has 99 distinct output directions. Its phase test uses 23 coordinate bits. At line 115993199 the root is a CZ, and q163 has only a cancelling pair of X gates before its HMR. The last 99-term layer can therefore carry a one-coordinate defect on q163. The generator selects one original output direction and constructs a field multiplication on the output and the inverse change on one input so the selected direction becomes q163. It checks equality of the resulting 99-term tensor on all 576 independent basis pairs. Dropping that one term gives an error of exactly one product of parities on q163. Its HMR result m changes the phase by m times that product. Expanding the two parities gives 25 classically controlled diagonal Clifford gates that cancel the phase. Both parities are conserved through the interval. All gate synthesis uses the existing physical parity-shear routine.

The two redundant Xs on q163 allow the original HMR of that wire to move to the start of the zero test. This yields a clean temporary wire even for arbitrary dirty block inputs. Use it for the product of the negative literals on q232 and q69. The first occurrence now uses a CCX and a CX, and the conditional second occurrence at 115993284 uses a CX. HMR the temporary, repair its phase by a conditional negative-control CZ and reuse b51113 immediately before the original next HMR overwrites it. The outer flag enables both original and moved q163 measurements. In the combined splice the 25 Clifford repairs follow the moved HMR immediately, before the temporary is used.

| Local instructions | Original | Replacement |
|---|---:|---:|
| CCX | 130 | 127 |
| CCZ | 5 | 5 |
| CX | 3,959 | 10,051 |
| CZ | 27 | 52 |
| X | 146 | 144 |
| HMR | 50 | 50 |

The original tail computes a temporary with CCX, applies CZ on it, erases it and later reconstructs a cubic phase in a conditional block. In lines [115993190,115993214), retain q103, apply CCZ to q210 and the negative literals q83 and q54, HMR q210 and repair using q103 and the negative literal q276, then HMR q103 and repair using q131 and the negative literal q156. HMRs at lines 115993176 and 115993180 give the two original clean targets. This removes an inner conditional CCZ while trading an unconditional CCX for an unconditional CCZ. The generator checks the tail algebra on all 256 control and measurement assignments.

The first CCX is saved when the outer HMR produces one. The second is saved when both the outer HMR and the HMR at 115993280 produce one. The root transition saves one further gate when the outer bit and the HMR at 115993206 produce one. The expected saving is 1/2 + 1/4 + 1/4. The deterministic Python comparison of 1,024 arbitrary dirty local inputs, measurements and outer skips found identical final quantum wires, classical bits and phase signs. That sample saved 1,026 actual executions. The sample supplements the tensor and measurement identities. Only local operations were evaluated.

## 24-bit phase zero test

A degree-n conjunction phase on independent input bits needs at least n−2 Toffoli-like operations per exact measurement branch in this affine/CCX/CCZ/HMR model. Freeze all HMR outcomes and classical conditions. Replace each CCX product by a new formal Boolean variable. An affine network makes each wire affine in the resulting variables and each CZ phase term quadratic. An HMR contributes the product of its fixed outcome and its current wire. A CCZ contributes a cubic. Substituting the CCX products backwards can increase multilinear degree by at most one per substitution since each formal variable occurs at most once per monomial. Any degree-n phase term therefore needs n−2 CCXs or at least n−3 CCXs plus a CCZ. The argument also permits affine conjugations of the gates. A test that produces the conjunction as a value instead requires at least n−1 CCXs by the same substitution proof.

With n−3 simultaneous clean ancillas, compute a partial conjunction using n−3 CCXs, apply a final CCZ to the three remaining factors, then HMR the ancillas in reverse order with conditional CZ phase repair. This costs n−2. For 24 input bits the counts are 21 CCXs, one CCZ, 21 HMRs. The generator checks the complete symbolic phase for all input and HMR labels, with a fresh independent indeterminate for each HMR.

| Site | Control literals in physical phase | Old T per outer firing | Minimum for the independent predicate with enough clean space | Expected saving per shot if that space exists |
|---|---:|---:|---:|---:|
| B18 | 23 | 21 + 15/2 | 21 | 3.75 |
| B23 | 24 | 22 + 15/2 | 22 | 3.75 |
| B30 | 24 | 22 + 14/2 | 22 | 3.50 |
| B32 | 24 | 22 + 15/2 | 22 | 3.75 |

The four hypothetical savings total 14.75 per shot. The combined B18 cache and root gain of 0.5 overlaps this zero-test estimate. The separate projected multiplication gain of 0.5 does not. The numbers in this table count inner HMR firing, so they cannot be obtained by halving the change in static instruction counts. The separate `p3_space.py` check uses 1,408 archived passing inputs, reads their actual pre-HMR states, sets the attainable fair outer HMR result to one, and propagates only the local 12,000–52,000 operations up to each test. The inner outcomes affect only diagonal phases before these cuts. If the rank of all 900 wire rows augmented with the constant one on these samples is r, at most 901−r independent affine constraints hold universally. The resulting upper bounds at the B18/B23/B30/B32 cuts are 6, 6, 7 and 6. At block entry the same calculation gives 58, 59, 59 and 60. Thus a fixed X/CNOT change of coordinates shared across active runs cannot make 21 simultaneous clean ancillas at the original 24-bit cuts. This argument leaves changes depending on prior classical histories and nonlinear rescheduling open. A separate conservative static propagation on the preceding 100,000 instructions proves six specific B32 wires clean, attaining that site's witness bound.

There is a limited optimality statement for the staged prefix method. Fix a schedule that builds a single prefix chain, retains the endpoint of each group until phase application, erases its other nodes, and repairs each held endpoint on its fair HMR result using its previous endpoint and original literals. With n literals the CCZ-root method performs n−3 forward CCXs. If group j contains L_j such CCXs, its independent correction has degree L_j+1 in the input checkpoint and new factors, so costs at least L_j−1 when required. With g retained endpoints the mean is therefore at least n−2+(n−3−g)/2 per firing. For B23/B32, six endpoints attain 29.5. For B30, seven endpoints attain 29. These observations concern this particular independent-repair accounting and do not rule out sharing or changing the arithmetic DAG.

## B30 arithmetic and threshold information

B30 has 495 forward product gates, 288 backward product gates (90, 99, 99), and 36 static zero-test gates. The total is 819. The inner conditional CZs and HMRs cannot be charged as full Toffolis. Exact product placement and other operations can be read from the audited KMB windows and the two supplied layer reports. For five 99-cost forward products, three full reverse products and a 36-gate test the sum would instead be 828.

The 576-shot threshold probe records for each bit the weights on which none of the sampled values was one. Its grouping is a finite sample, and the archived groups truncate long lists at 30 wire IDs. Even if the stated flags and all zero/nonzero threshold descriptions are promoted to hard promises, they do not determine the missing weight-22 flag. In particular, k=22 and k=23 may each have q78=0 and the same nonzero bit strings for every listed threshold word under those promises. An identity on actual decoder states requires further field relations. The literal q78 may carry a quantum superposition and cannot trigger a classical skip solely from its computational-basis zero pattern. No minimum for B30 as a whole or smaller physical multiplier schedule was established here.

The audit inputs are the pinned local submission archive plus `artifacts/b30_b32_exact_20261201/b30_b32_exact_report.json`, `artifacts/shared_scalar_audit_20261201/shared_scalar_audit.json`, and the local HMR dissection. `p3_read.py` streams only selected instructions for decoding. No full DQI simulation, official local verification, candidate packaging or Kaggle submission was performed.

# Projected reverse multipliers

| Block | Inclusive CCX interval in the audited zero-based KMX lines | Existing CCX | Binary dimensions of kernel, GF(16) core and GF(16) closure |
| --- | --- | ---: | --- |
| B18 | 116004487–116008035 | 90 | 4, 4, 4 |
| B23 | 117347720–117351048 | 89 | 5, 4, 8 |
| B30 | 122541510–122545141 | 90 | 4, 4, 4 |
| B32 | 123256957–123260152 | 87 | 6, 4, 8 |

The four consecutive CCX/CX segments achieve the minimum for independent-site evaluation at 11 GF(16) projective points for a degree-six extension. This bound allows arbitrary choices of evaluation points, degree-six generator, field scalar isotope and independent binary bilinear rank decomposition within each site. It does not settle general binary bilinear rank, cross-site algorithms or any workspace/phase tradeoff. The verified additional saving in this family is **zero**.

The physical reader picks out only the four small windows. A fresh formal symbol for each CCX gives the quadratic output directions in the entrance frame. These directions pair to zero against every input control. The nonlinear-layer segments contain no guarded CXs, measurements, phase gates or nested CCXs. This isolates their tensor even though the larger archived ranges include substantial guarded phase repair. The (4,4,4) full-rank chunks per window are 10, 9, 10, 9. B23 has one additional (4,4,3) chunk costing eight CCXs. B32 has one (4,4,2) chunk costing six.

Use each of the p output-coordinate contractions as a map from right inputs to left covectors. Its 24-by-24 matrices normalized by an invertible slice commute with an irreducible degree-24 generator. Its cyclic basis identifies the normalized operators with multiplication by a p-dimensional space S of scalars. The degree-24 field is determined by the centralizer. The kernel K of the output projection is the annihilator of S in its field dual. The checker computes the unique degree-four subfield, its linear action on K, the maximal subfield-invariant space inside K and the minimal invariant space containing K. The irreducible witnesses in table order are 0x1977b19, 0x11df289, 0x15ec907, 0x1b7fa1d.

For eleven projective interpolation sites, write theta for a field generator and f for the product of the linear factors of the finite nodes. The finite output columns span the GF(16) lines of f(theta)/(theta-a). If infinity is present its column spans the line of f(theta). Dividing by a common scale, any three of these lines are independent. Clear the distinct linear denominators and use the independence of polynomials of degree at most two evaluated at theta. Consequently there can be at most two evaluation lines in the two-dimensional GF(16) closure of K and at most one in a one-dimensional closure. One particular GF(16) line L is contained in K. On any other line, projection modulo L is injective, bounding its binary intersection with K by dim(K)−4.

At a site with output projection of dimension four, three, or two, the individual binary bilinear lower bounds are nine, eight, and six. For four use the rank-nine proof and formula in `../shared_scalar_rank/`. For two use the three nonzero contractions, each of rank four, and the fact each tag is active twice. For three, a hypothetical rank seven saturates all seven nonzero contractions at weight four by counting. Inverting the binary incidence matrix, each of seven tags occurs once. The inverse-slice identity in the shared-scalar report excludes such saturation whenever an independent triple of scalars in the three-dimensional subspace has inverses summing to zero. Every GF(16) hyperplane is a scalar translate of the absolute trace-zero hyperplane. In the latter, modulo 0x13, the independent triples (2,3,6) and (4,5,7) satisfy the identity. A site of output dimension zero saves all nine. Thus intersection dimensions zero, one, two and four save at most zero, one, three and nine, respectively. Summing subject to the incidence bound gives maximal savings 9,10,9,12 from a nominal 99, exactly the physical counts.

These bounds are attainable in the interpolation family. For a four-bit kernel align one column with L. For the other kernels choose nonzero c0 in L and c1 in K outside L. Under a nondegenerate binary field pairing the checker verifies c1/c0 has relative degree six, allowing this ratio for theta. Include infinity and zero among the points. The common output scaling is free by input-field compensation, so their lines are c1 GF(16) and c0 GF(16). The former meets K in the other one or two dimensions because K is contained in their plane and contains L. A three-dimensional output projection is scalar-equivalent to the archived eight-term site, or one can rotate any nonzero output vector of the nine-term table into its one-dimensional kernel. For B32, K is invariant under GF(4), and the two-dimensional residual kernel on the former line is a GF(4) line. After quotienting by this line the product is a relative GF(4)-linear pairing of two GF(16) inputs into one GF(4) output. A rank-two basis expansion over GF(4) and two binary Karatsuba multipliers cost six.

Run `../../.venv/bin/python -B experiments/dqi/breakthrough_algebra_20261201/p2_project.py` in the DQI worktree. This reads archive sections and checks binary matrices locally. No whole-circuit simulation or submission was performed.

## Reproduce the local results

Use the DQI worktree as the working directory. These are manual small-tensor, static window, and local phase checks with Python 3.12. The shared-scalar code and archived inputs are read-only dependencies.

~~~sh
D=experiments/dqi/breakthrough_algebra_20261201
P=../../.venv/bin/python
for src in projective_blocks p1_physical p1_bounds p1_integer p1_codes continuant p2_cubic p2_flips p2_project p3_clean p3_space p3_zero p3_project p3_b18
do
    "$P" -B "$D/$src.py"
done
~~~

The baseline mean supplied for the competition circuit is 316,111.13. The expected saving of 1.00 is a local instruction-count identity under fair HMR outcomes. Reordering measurements can change an individual fixed-seed trajectory. The equivalence uses coupled measurement labels and preserves the distribution of observable values and phases.

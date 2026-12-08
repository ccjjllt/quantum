# Restricted normalizer shifts on m615625

The 13-product restricted inverse and the 14-product even forward shift remain open. Their search produces zero savings. The independent decoder and erasure construction below saves 3/16 Toffoli-equivalents per shot on the parent `artifacts/20261201_breakthrough/verify_joint_m615625/invsqrt_joint_m615625.kmx`. Every computation uses linear data transfers with arbitrary exponent-dependent Boolean selector masks, clean scratch allowed. There are 65 legal class-tagged basis columns. Linearity within a class extends an exact tuple on those columns to its 3,070 tagged payloads.

## A six-gate prefix cannot isolate the fifth-root component

Let h=t⁴+t³+t²+t+1. Suppose the first six product gates depend on the input data only through its residue modulo h. They all vanish on multiples of h. The remaining eight (even forward) or seven (inverse) gates may use arbitrary data, earlier products and selector functions.

Restrict to inputs divisible by h in each intersection of the legal class pairs 01, 02 and 12. All target differences are multiples of h. The three ranks are 6,5,5 forward, and 5,4,5 inverse. The inverse statement applies to each of the eight monic degree-ten wraps with constant term one that contain h and (t+1)², including the parent's 0x58d. The forward statement uses ordinary non-wrapped outputs. For a fixed input in this restricted domain the prefix is zero on either class, so the target difference must come from the tail. A tail gate cuts at most two of the three pairs. The sum of the three lower bounds equals twice the tail length. Every gate consequently cuts a pair, and every pair meets its rank bound exactly.

For a tight pair, telescope between its two selector words one gate at a time. The restricted output difference is a sum of as many rank-one terms as its rank, so each term's output direction belongs to the image of that difference, hence to the subspace of multiples of h. Such a direction equals its gate's direct output coefficient plus a combination of later tail coefficients. Reverse induction places every tail output coefficient in that subspace. Projecting the output modulo h therefore removes the entire tail. What remains would have to realize all five class transfers 0 through 4 with six products. Each pair of the five transfers has quotient difference rank four on its legal common inputs. Their ten ranks demand 40 cuts, and six binary selectors contribute at most 6 × 6 = 36. This eliminates the entire prefix family, including nonlinear cascades within the six gates. It permits mixed-component prefixes.

## Rewiring the 13-product inverse near miss

The parent research tuple in `../20261202_norm_phaser/normalizers.py` fails precisely at (e,j)=(4,2),(4,4). At fixed feedback and output directions, its entire transfer is linear in the 130 direct input coefficients, since each fixed-class selector is constant. Class 0 sets the direct input/output bypass to identity. GF(2) elimination first fits every class except 4. For every surviving structure another elimination tries all 8,192 class-4 selector words, with all homogeneous coefficient freedoms retained. A positive control recovers the original word when its two known bad columns are requested.

| Allowed change from the near miss | Modified structures | Fit all other classes | Fit all classes |
| --- | ---: | ---: | ---: |
| Replace one complete feedback row by any different row | 8,178 | 6 | 0 |
| Toggle any two distinct feedback edges | 3,003 | 10 | 0 |
| Replace one gate's direct output vector by any different vector | 13,299 | 1 | 0 |

The three families overlap and their counts should not be added. The unmodified network also has no exact fit with the free input coefficients and class-4 word.

## Simultaneous linear input and output recoding

Allow the entire near-miss data path to be preceded by any fixed input transformation P and followed by any fixed output transformation Q, with an independent fixed linear input/output bypass. Hold the archived selector words outside class 4. The bypass is then determined by class 0. Write D(e) for the archived class map minus its class-0 map, and E(e) for the desired class difference. Across all selector words the image of D lies in the nine-dimensional span of the product output directions. The required E(1) already has rank nine. Any successful Q must be injective on that nine-dimensional span and can thus be extended to an invertible map of all ten output dimensions without changing QD. P may be singular.

Writing B for that extension's inverse gives the homogeneous linear conditions D(e)Px = B E(e)x. Solve for the 200 entries of P and B on every legal basis input outside class 4, then impose each possible class-4 word. For every resulting solution space, either the union of the column spaces of its B matrices spans fewer than ten dimensions or their row spaces do. Both cases exclude an invertible B. Scanned all 128 allowed wraps and all 8,192 words per wrap, excluding 1,048,576 wrap/word pairs. The wrap prefilter (t+1)² was established in the parent research. The non-class-4 solution space dimensions and numbers of wraps were 21 (45), 22 (25), 23 (40), 24 (10), 25 (7), 26 (1).

## Arbitrary gates within the inverse near-miss signal space

On the 65 basis columns let W span the initial and target output signals, and let U also include every near-miss product. Their dimensions are 19 and 24. A 13-product solution inside U must be contained in a dimension-23 hyperplane containing W. For each of the 31 hyperplanes, compute the closure of the ten inputs under all selector masks and data operands with the resulting product still in that hyperplane. Complementary masks give the same new span. The number of still missing independent output directions and the number of hyperplanes attaining it were 2 (2), 4 (8), 6 (14), and 8 (7). Thus even arbitrary feedback, gate order and selector words within U are insufficient.

## Reproduction

From this directory, all four commands exited 0 under Python 3.12. No circuit was emitted. No official verification or leaderboard action was performed.

```sh
python3.12 -B shift_prefix.py
python3.12 -B shift_refit.py
python3.12 -B shift_basis.py
python3.12 -B shift_closure.py
```

## Compressed exponent decoding with all fourteen switches

The physical fourteen-switch CRT transfer admits rank eight including the constant, all four exponent bits and F1. The physical index cycles, in residue order, are (0,2,35) / (1,3,35), (4,6,8,10) / (5,7,9,11), and (12,14,16,18,35) / (13,15,17,19,35). The value at output index j equals the initial value at index (j+e) mod n.

The selector enumerator splits each switch sequence in half and matches prefix and suffix subword permutations for every cyclic rotation. A cyclic relabelling puts the first edge at (0,d), where d is at most half the cycle length. The 3-, 4- and 5-coordinate searches have 4, 6 and 1,872 retained topologies, respectively. A constraint with normal h requires the XOR of the class words selected by h to be zero. Testing all normals orthogonal to the fixed constant, exponent bits and F1 gives 21 feasible hyperplanes, 19 feasible codimension-two spaces, and exactly two feasible codimension-three spaces. Any four-dimensional normal space would contain fifteen three-dimensional normal subspaces. The two that survive give a rank-eight optimum for this switch model.

Each rank-eight witness requires three new selector-only CCXs. In the first, the normal masks are (0xaa,0x30c,0x550) and the three product truth masks are 358 & 1075 = 34, 361 & 1041 = 1, and 1401 & 210 = 80. In the other, the normals are (0xf0,0x30c,0x50a) and the products are 240 & 828 = 48, 361 & 661 = 1, and 1371 & 240 = 80. In the second space the exact register values can be chosen as F1,F4,F6,F8, F2 xor F10, F3 xor F9, and F5 xor F7. The quantum shift and its selector synthesis are established for these two witnesses. A three-CCX decoder needs an end-to-end erasure budget before the full-circuit saving can be determined.

### Nested pair candidate with verified erasure

The complete rank-nine construction uses all even thresholds and F1, plus K39=F3 xor F9 and K57=F5 xor F7. The four new selector-only CCXs replace six. Both nested pairs use F6 to recover their high member as F6(1+K). Restoring that member and XORing it into K also recovers the low member. The presence of F6 throughout both conditional reconstruction cuts is verified.

For a pair (i,j)=(3,9) or (5,7), reconstruct it if the erasure of F(j+1) needs Fj. The outer pair also reconstructs when the incoming b520 correction needs F9. On that branch, subsequent row erasures use the original raw predicates. On the other branch, measure K using the old Fj coin h, immediately pay h Fj using F(j-1), and retain the classical coefficient h of Fi. When F(i+1) is measured with coin g, the combined sign is F(i-1) Zi [h + g Z(i+1)], where Zk indicates an all-zero raw digit pair. If g=0, one CCZ is needed only when h=1. If g=1, compute the two pair products, use one CCZ, then erase the scratch by HMR with the matching conditional Clifford signs. The combined pair costs 7/4 in expectation on that no-reconstruction branch, versus 1 for two ordinary rows. The normal reconstruction branch adds one CCX. The outer pair requires reconstruction with probability 3/4, the inner with probability 1/2. The tail penalty is therefore 15/16 + 7/8. Including the two unconditional decoder savings gives **−3/16 Toffoli-equivalents per shot, unchanged T and 36 qubits**, equivalent to **−6.75 projected cost** on m615625. This candidate supersedes the original zero-savings conclusion only for the exponent decoder and associated flag erasure.

`shift_nested.candidate_bytes(raw)` reconstructs complete candidate bytes in memory. SHA-256 is `afedf37a9d4f5332d3e18815e9189c5050671b5becc1ef9fd8a7841a2ea4601f`. The version with `prepaid=True` omits the single b520 F9 q3 sign, for a separate cross-window payment, and recomputes the reconstruction guard accordingly. Its expected change before that payment is −1/4 and its SHA-256 is `a612d14dbb3cee3aae2ebfc6d024d6d56c5dbfd7fc1f4fb69aadb009603db89a`. Its comparison target explicitly omits that sign. It does not represent a standalone equivalent candidate.

The two decoder checks compare all 22 independent raw payload bits plus zero in each of the eleven exponent classes, including the two HMR phase coefficients. For each tail variant the evaluator also matched 150,994,944 combinations of raw basis conditions, transcript conditions and linear coefficient probes for all wires, legacy classical bits and the Boolean phase. Raw q0–q3 range independently, and q4–q19 enter only through the eight zero-digit predicates after X sandwiches. The incoming F1 is arbitrary. All 1,024 choices of b520 and the nine threshold HMR outcomes were tested, with affine superposition checked on the zero assignment and every single other incoming coefficient or private HMR coin. Only these ten branching bits select the arithmetic path. Other incoming coefficients and auxiliary coins contribute linearly to the sign on a fixed path. The local certificate relies on the previously established m615625 flag-entry preconditions. All comparisons are pure Python and in memory.

```sh
python3.12 -B shift_selector.py
python3.12 -B shift_nested.py
python3.12 -B shift_nested.py --prepaid
```

## Full CRT signal spaces and restricted inverse rotation

For each 3-, 4- and 5-coordinate component, enumerate the 3-, 4- and 7-switch topologies that realize all full rotations, every relevant class word, and every cyclic relabelling of the first edge. Use forward execution for the inverse normalizer and reversed gates for the unwrapped forward shift. The five-coordinate component can additionally be conjugated by any invertible circulant. Modulo rotations its fifteen units have the three representatives 1, 7 and 11. The three-coordinate case only has the cyclic multipliers. In the four-coordinate case the remaining units differ from rotations by the all-ones circulant, which leaves every switched difference unchanged.

The first five exponent classes already give 44 legal basis columns. Let W span the original data signals and the required outputs on those columns, and U include the product signals of a given complete CRT program. Its dimensions are 19/24 inverse at wrap 0x58d, and 20/25 forward. The eleventh unwrapped forward output includes its low boundary coefficient. A proposed 13-product inverse or 14-product forward circuit with all its signals in U must fit in one of 31 hyperplanes H containing W. On a class partition every legal product splits a live signal into two members of H with disjoint class supports. Enumerate every nonzero vector a on the smaller side of the ambient support split. Its possible partners comprise the complete subspace B of H vanishing on the actual support of a. Starting from the input span V, adjoin a whenever a belongs to V+B. This permits exactly the same growth as all masked products. It also includes arbitrary changes of gate order, masks and linear operands.

Per unit representative and direction, 15 distinct three-coordinate component spaces, 4 four-coordinate spaces and 600 five-coordinate spaces give 36,000 combinations. Every hyperplane of every combination was checked. The two entries in each cell are the counts of combinations with a best remaining output deficit of one and two respectively.

| Direction | Unit 1 | Unit 7 | Unit 11 |
| --- | ---: | ---: | ---: |
| Inverse | 72 / 35,928 | 1,612 / 34,388 | 219 / 35,781 |
| Forward even | 156 / 35,844 | 1,628 / 34,372 | 219 / 35,781 |

No closure reached all outputs among the 3,348,000 hyperplane checks per direction. Eight full-eleven-class random programs also matched an independent unsimplified all-mask elimination in every histogram entry. For the original unit and all full-rotation rank-eight selector programs, an additional all-eleven-class scan per direction covered 480 combinations for the first normal space and 960 for the second, with best deficit two in each. These exclusions apply to a circuit contained in an individual tested ambient signal space.

## Two-CCX decoder on the physical domain

On an inverse class-e legal basis column, the cyclic residues contain the unit at position (e+j) modulo n, up to the five- and three-slot common parity encoding. A permutation can move equal slot columns without affecting the physical transfer. The first eight classes still demand full action. Later classes admit extra settings on five slots from e=8, on four slots from e=9, and on three slots from e=10. For a fixed cyclic input basis filter g, directly compare the entire slot fingerprint on each legal column. Choose each gate word from the allowed set while enforcing all parity equations of the proposed common selector space. Gaussian elimination on the class indices fixes pivot words from the free class settings.

With the constant, four raw exponent bits, and F1 included, 18 codimension-three selector spaces admit the restricted transfer. Exactly **one** of the 31 codimension-four spaces works. The three-slot component alone rejects the other 30, which also excludes a rank-six implementation in this model. The successful rank-seven space has normals (0x50a, 0x30c, 0xaa, 0x5a). Starting from the four exponent bits and the constant, add exactly two ANDs, 682 & 240 = 160 and 1638 & 1530 = 1122. This reaches rank seven.

The physical gate lists and the five-slot forward/inverse CNOT changes of basis are literal in `shift_rank7.py`. The five-slot multiplier is 26, giving new coordinate a[i+1] xor a[i+3] xor a[i+4], with indices modulo five. After both lanes, q32/q26/q27 contain F1/F4/F8. q33, q28 and q29 contain A=F2 xor F6 xor F10, B=F3 xor F6 xor F9, and C=F5 xor F6 xor F7 respectively. The other flag slots are zero. The physical decoder window uses three total CCXs including the data correction, 28 CSWAPs and the original two HMRs. The original window uses seven total CCXs with the same switch and HMR counts. The isolated decoder saves four unconditional gates. Final whole-circuit savings depend on the appended flag-erasure tail.

The endpoint code also pays the three incoming b520, b526 and b528 signs using the normalized/raw identities established in `post_norm_payments.py`. For j=0,1 the corrected F10*x[j] equals A*(n[j+4]+x[j])+B*n[j+6]+F4*n[j+8]+C*n[j+10]. For F9*x3 use the j=1 expression plus F8*(n17+n19+x1+x3). All additions within these Boolean identities are XORs.

The zero-based parent region is [33870,34477). First reverse both actual switch windows from all 132 raw basis columns that are legal in the eleven classes, plus their eleven zero vectors. All 36 wires match with the specified control layouts. The complete local forward replay then checked every one of the 3,133,452 legal input integers, with BDD leaves representing values and branches tracking every earlier HMR history. It checks the entry exp bits and clean ancillas, restored raw data, encoded flag values, every other physical wire, both b2113/b2114 phase coefficients and each of the three prepaid phase coefficients. The final `--physical` command exited 0. It did not import kickmix or invoke the official verifier. `build_decoder(lines)` returns the same five groups as the rank-eight generator. `candidate_bytes(raw, tail)` composes a supplied prepaid replacement for [34477,34591).

Manual commands for these results are:

```sh
python3.12 -B shift_crt_closure.py
python3.12 -B shift_crt_closure.py --twist 7
python3.12 -B shift_crt_closure.py --twist 11
python3.12 -B shift_crt_closure.py --rank8
python3.12 -B shift_crt_closure.py --reference
python3.12 -B shift_restricted_selectors.py
python3.12 -B shift_rank7.py --physical
```

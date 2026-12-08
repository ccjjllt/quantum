# Phaser D and restricted normalizer synthesis

**Verified expected saving per shot is 0.50 Toffoli-equivalents on 36 qubits.** The raw CCX delta is −1, the expected CCZ delta is +0.25 and the T delta is +1. Counting all Toffoli-like gates, the signed delta is −0.75 + 1/4 = −0.50. The projected cost improvement is 18.00. The normalizers contribute zero to this total.

The parent is `artifacts/20261201_breakthrough/verify_joint_m565625/invsqrt_joint_m565625.kmx`, SHA-256 `17d8a2a2bcdc72aea7484135645f1961844e4bf85e7c10aee3500bfe3a3d8803`. Replace its zero-based half-open interval `[11320,11451)`. The generated candidate bytes have SHA-256 `9fb854f82cf5ac48fa6c10a2db549952501b414092e26446eff9779ca005c07d`. This is a local equivalence proof. The research run did not write a candidate KMX or run an official verification.

## Reproduction

Run from this experiment directory with Python 3.12. Each command is manual and keeps circuit data in memory.

```sh
python3.12 -B phaser_d.py
python3.12 -B phaser_d.py --emit-block
python3.12 -B phase_bounds.py
python3.12 -B normalizers.py --all-forward
```

`REPLACEMENT` in `phaser_d.py` contains the complete literal KMX. `candidate_bytes(read_parent())` returns the complete candidate in memory. The patch uses fresh classical bits b2800 through b2804.

## Phaser D arithmetic

Use XOR for addition and AND for multiplication in the following Boolean formulas. Write `e,p,r,s,t,j,k` for q20,q28,q32,q33,q21,q26,q34 at entry, and let `h=r(1+s)`. The initial scratch values on (q19,q18) are (h,0). Write the following intermediate values in execution order.

| CCX | New value | Operation using it |
|---|---|---|
| 1 | ht, giving g = h + ht by a CNOT | Retain g, erase h with outcome u0 |
| 2 | U = e(p+j+k) | T† on U+p+j+k |
| 3 | V = U+(e+k+g)(e+p)+p+s | Original rotation 11419 on V+g+s |
| 4 | W = e(k+V) | After erasing g with u1, T† on 1+W+p+j+k |
| 5 | Z = V+W+p(e+k+W) | Original rotation 11427 on 1+Z |

After the final rotation, erase W and Z with outcomes u2 and u3. The two T† predicates have empty intersection. Their union is the old 11382 predicate on every one of the 88 selector/data assignments in the local check. Their exponents therefore sum to the original exponent in Z/8. The arbitrary-angle gates retain their original literal strings and have identical predicates separately.

The output transcript change is invertible. In old-bit order (b1718,b518,b519,b520), the outcomes are (u0,u1,u2,u2+u3). This lets the untouched suffix, including the late uses of b520, receive the original joint data/transcript distribution. The patch rebuilds b521 and b522 with the original bit operations.

For the sign correction, add the old final CCZ exponent rst to each old coefficient of b503,b515,b518,b520. Taps on r·t and h·t at entry pay the b503 and b515 shares, since r+h=rs. For the remaining incoming guards and the four measurement coefficients, solve over GF(2) in the span of 1, live wires and their pair products. For new coins, only include cuts after the corresponding measurement. The solution leaves the single exponent

```text
rt [u1 s + u3(e+p+s)].
```

The literal patch supplies all individual NEG/Z/CZ taps from that solve. After both scratch wires are clear, four classically guarded CXs prepare the bracketed parity in q19. The CCZ on q32,q21,q19 executes if u1 OR u3. The reverse four CXs clear q19. The OR guard fires on 12 of 16 new outcome tuples. The original b522 fires with probability 1/2. The original cut has six unconditional CCXs, one T† and one half-active CCZ. The new cut has five unconditional CCXs, two T† and one three-quarter-active CCZ. Both have two other rotations. These expected rates use uniform independent HMR outcomes.

### Scope of the exact check

The pure-Python prefix replay covers x=1 through 3,133,452 inclusive. Its guarded basis updates before D consist of nine CX/X pairs that undo themselves around diagonal signs, and a CCX guarded by an unwritten zero. The replay checks these facts against the pinned instructions. At the cut it finds 80 distinct seven-wire words, q18=0 and q19=r(1+s). The low four selector bits `e+2p+4r+8s` take values 0,1,2,4,5,6,9,10,11,13,14.

The independent block interpreter extends these words to all 11×8 selector/data assignments. It varies both spectator bits q3 and q7, six incoming classical guards independently, and all 16 measurement tuples. The resulting **360,448** comparisons check all 36 wire outputs, every legacy bit, all three mod-8 phase planes and both arbitrary-angle predicates. Every other spectator is untouched by instruction inspection. The comparison also counts actual gate executions on these transcripts.

## Other Phaser targets

For the five-rotation window `[10909,11010)`, a two-scratch search reached four of five predicates with seven products in the span of the original products enlarged by q20·q28. The eight-product control exposed all five. In Phaser C `[11011,11063)`, seven products exposed at most two of three in the union of the baseline and archived five-product witness spans. The eight-product control exposed all three. These searches admit an affine change of basis of the data and two scratch registers and arbitrary rotation order. They do not exclude synthesis with intermediates outside those spans.

For standalone CCZ substitutions, there are explicit obstructions on the unchanged basis-value path. Let L span the constant and every wire observed at any allowed cut on a fixed transcript. Write Q for the GF(2) span of products of pairs in L, including products between different cuts. A diagonal Clifford and at most three T gates implementing a pure sign must have its sign function in Q. Indeed all odd-coefficient parity predicates must XOR to zero. After absorbing equal terms and S phases, the only additional term with three odd phases is 2AB for A,B in L, in units of π/4. Reducing the exponent modulo four shows AB belongs to L. Replacing AB by its XOR of linear terms and using the integer carry formula for XOR modulo four puts the final sign in Q. One- and two-T cases follow by the same parity cancellation.

| Guard | Allowed zero-based cuts | Fixed active tape and inputs | dim L | dim Q | dim after adding target |
|---|---|---|---:|---:|---:|
| b522 | [11436,12100) | Only b520=1, x=1..16384 | 71 | 2024 | 2025 |
| b534 | [12017,12650) | Only b534=1, x=1..2048 | 58 | 1569 | 1570 |
| b2334 | [33827,end] | Only b2334=1, eight inputs in phase_bounds.py | 4 | 7 | 8 |

On the b2334 witness the eight rows form a three-dimensional affine cube, with target byte 0x40. For each of the seven nonconstant Walsh characters the signed sum of the required phase exponent is 4 modulo 8. An odd T power on a parity of the corresponding slope contributes 4 modulo 8. Odd T powers on other slopes contribute zero. Clifford terms contribute zero since affine half-turn supports and quadratic sign supports give even carries on the cube. Thus this witness requires seven T gates if one uses only diagonal Clifford/T corrections on the unchanged value path. For b474, the exact prefix replay establishes that q18 selects precisely x=64..255, with q18·q3·q0 nonzero on 47 of these 192 inputs. No verified substitution emerged. The basis-changing Phaser D patch above legitimately removes the old b522 instruction.

## Normalizers

Both the all-class 14-gate even FwdNorm and all-class 13-gate InvNorm remain open. The following computations use the 65 legal basis columns.

**Inverse near miss.** The 13-product tuple in `normalizers.py` uses polynomial 0x58d. For desired output y and wrapped input x=t^e y mod p its residual (actual XOR desired) is exactly `0x77 * ([e=4] AND (y_2 XOR y_4))`. It matches 63/65 columns and 3,006/3,070 tagged payloads. The two failing columns are (e,j)=(4,2),(4,4). It is excluded from the saving.

**Variable wrap.** For a fixed injection vector w with low bit 1 write p=t^10+w. On U_f use the basis x=t^(f+k) mod p for 0≤k≤10−f, f≥1. Multiplication by t is invertible. The relative difference of shifts e and f corresponds to multiplication by t^(f−e)+1 on k-polynomials. Its degree is at most 10−e, so for e≥1 the difference rank is 11−f. For e=0 the rank is 11−f minus one precisely when t^f+1 divides p. For 13 selector gates the Hamming perimeter on 0,1,2 is at most 26, requiring (t+1)^2 to divide p. This leaves 128 candidate wraps. The argument uses only required column images, so arbitrary behavior off each legal domain is allowed for these inputs.

For each surviving wrap we tried all three-swap Φ3 programs and four-swap cyclic-4 programs that give their specified rotations on the first five shifts, placed before six arbitrary selector-controlled linear products. There are 12 and 16 valid topologies, and 672 pairs including the different selector settings. For classes i,j, ΔS is the seven-product difference and ΔM the required output difference on their common inputs. The last six selector words must have distance at least rank([ΔS;ΔM])−rank(ΔS), since ΔS vanishes on their common kernel. For every one of the 86,016 cases either the first three classes require perimeter above 12, or the distances summed across all five classes require more than 36 after enforcing parity. One gate can cut at most six of the ten pairs. This excludes this ordering of the two components before a general six-gate tail. Other orders and factorizations are open.

**Even forward lane.** We tested another family besides ALG_EVEN_15. Construct forward CRT signals by reversing the three-, four- and six-switch programs for Φ3, cyclic-4, and Φ5. The six-switch Φ5 permutation misses the full e=4 rotation. Vary its selector words at e=4,8,9,10 over the 256 combinations in the script. For each tuple, adjoin its 13 product signals to the inputs and required outputs. Row reduction gives four distinct ambient spaces, each occurring 64 times. All four differ from the published ALG_EVEN_15 signal span; each intersects it in dimension 21. The resulting ambient space U has dimension 25, and the required space W has dimension 20. A 14-gate design with all intermediate signals in U must lie in one of the 31 hyperplanes containing W. For each hyperplane H compute the exact closure of the inputs by admitting every masked product m·v with v already available and m·v in H. Complementary masks give the same span. In all 256 trials the best closure still missed two independent output directions. This excludes all 14-gate circuits lying in the tested spaces. It does not exclude a circuit using an intermediate outside them.

The work builds on the local `codex_s15_bilinear.md`, `codex_s15_13gate.md`, `codex_fwdnorm_14.md` and `codex_phaser_ccx.md` in `../20261201_breakthrough/`. All line numbers and measured gate changes here refer to the pinned m565625 parent.

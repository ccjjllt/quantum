# HO2, HO2b3, and the inverse carry comparator

The two forward windows cost **55 TE**. Their combined inverse windows cost **63.96875 TE**, of which 54.96875 belongs to HO2b3 and 9 to HO2. The inverse carry comparator alone costs 22.71875 TE. The comparator has degree 14 on its fifteen independent inputs, limiting savings within that interface to 9.71875 TE. Transporting the forward increment control unchanged fails on the legal input x=2. Four independent short-adder replacements and four independent selector replacements can together recover at most one forward TE on unrestricted entries. [Pinned m653125 KMX](../../../artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx)

PCs are zero-based physical lines including register declarations. Intervals exclude their upper bound. TE denotes expected Toffoli-equivalent cost per shot, charging one per executed CCX or CCZ. No other charged gate type appears in these windows.

## The two HO2 additions and their outgoing carry

Use M(c,a,y)=c⊕(a⊕c)(y⊕c), the majority carry. A variable introduced at a PC denotes the value of that wire on entry to that PC.

1. [6279,6312) XORs ¬q12 into q5…11, ¬q13 into q5…12, ¬q14 into q5…13, and q26 into q5…7. The last writes to q22, q23, q27, q34 and q35 were unconditional HMRs at 6265, 6277, 6275, 6264 and 6274, respectively. All five enter clean.
2. At 6312 let a=(q11,q12,q13,q14), y=(q3,q4,q5,q6), c₀=q2 and w=q7. For i=0…3, cᵢ₊₁=M(cᵢ,aᵢ,yᵢ). The four sums go to q3…6. At 6361, q7=w⊕c₄⊕1, q23=w and q22=c₄. The next gates flip q2 and fan out ¬q14 to q8…13.
3. At 6370 let p=q13, E=q24 and F=pE. A second four-bit addition uses addend (q12,¬p,E⊕p,¬F), targets q3…6 and incoming carry d₀=0. Use M for the carries dᵢ₊₁. At 6409, q7 holds Y=w⊕c₄⊕1⊕F⊕d₄.
4. [6409,6424) leaves q23=1⊕w(1⊕Y), q7=Y and q24=E. Immediately before the SWAP at 6417, q23=w⊕Y⊕F⊕d₄⊕c₄⊕1=0, proving q34 clean after the SWAP. q22, q27 and q35 are reset. [6424,6439) fans out ¬q14 to q8…13, then q26 to q8…14.
5. At 6439 q23 becomes **C=w(1⊕Y)**. [6439,6477) increments the little-endian q8…14 word conditionally on C with six CCX. For entry word z, output bit i changes by C times the product of all lower z bits. Bit six therefore has a degree-seven term and requires at least six multiplications on independent inputs. The CX at 6477 adds q30 into q24. PCs 6478 and 6479 measure q30 into b290 and q23 into b291, respectively.

HO2 uses four CCX for the first addition, one for F, four for the second addition and one for the outgoing flag. Outcomes b274…277 measure c₁…c₄ and b279…282 measure d₁…d₄. Two measurements of zero q35 produce b2500 and b2501, XORed into b278 and b283. Both latter outcomes multiply the local phase w⊕c₄⊕wc₄. The b283 coefficient also includes 1⊕C. A CZ on q13,q24 pays the local b1699 sign. HO2 imports no classical bits and exports b274…283. These exports are consumed by the inverse at 24306 onward and 24412 onward. Several also enter intermediate parity bits around 9800.

## Four short rows and four high-bit selectors

[6439,6959) uses 45 unconditional CCX. Six implement the increment. The four short rows use 5+6+7+8 and the four selectors use 3+3+3+4. Each row below writes the sums aᵢ⊕yᵢ⊕cᵢ and generates cᵢ₊₁=M(cᵢ,aᵢ,yᵢ). The intervening q24 mask fanouts cost zero TE and change the algebraic inputs to the next row. [Physical divisor identification](../20261202_global_arch/actual_divider.md)

| PC | c₀ | Operand pairs (a,y) or little-endian wire vectors | Sums and edge actions |
|---|---|---|---|
| [6482,6541) | x13 | (x14,x15), (¬x26,x16), (¬x15,x17), (¬x16,x18), (¬x17,x19) | Sums to q14,q26,q23,q30,q35. q13=¬x13, q34=1⊕c₅⊕x18⊕x20, q24⊕=x26 |
| [6581,6636) | x12 | a=q15…20, y=(q13,q14,q26,q23,q30,q35) | Sums to y. Flip q12, q34⊕=c₆⊕x21 |
| [6687,6751) | x11 | a=q15…21, y=(q12,q13,q14,q26,q23,q30,q35) | Sums to y. Flip q11, q34⊕=1⊕c₇ |
| [6797,6869) | x10 | a=(q15…21,1), y=(q11,q12,q13,q14,q26,q23,q30,q35) | Sums to y. Flip q10, q34⊕=c₈ |

The m-column row has a degree-(m+1) monomial in its final carry. For the first row, it is x13·x14·x26·x17·x18·x19. In rows two and three use c₀ times every y. The constant high addend in the last row still propagates the previous top term through x35. The degree-d lower bound of d−1 AND gates for a Boolean XOR/AND circuit makes all four independent rows tight. Joint intermediate values or reachable-input restrictions can change the bounds.

Each selector XORs Δ into q24. Here xj denotes qj at the start of that selector. Temporary q22 and q27 return to zero. Internal HMR outcomes are corrected by CZs on the corresponding AND inputs.

| PC | Products and output change Δ |
|---|---|
| [6551,6574) | a=x18·x34, b=(x21⊕a)(1⊕x19⊕x21), Δ=1⊕x21⊕(x19⊕b)x20 |
| [6643,6679) | a=(1⊕x18⊕x21)(1⊕x21⊕x34), b=(x19⊕x21)(1⊕a), Δ=b⊕x20(1⊕x21⊕b) |
| [6759,6788) | a=x20·x19, b=(x18⊕x21)(x21⊕x34), Δ=1⊕x20⊕(1⊕x20⊕x21⊕a)(1⊕x19⊕x21⊕b) |
| [6878,6949) | a=(x17⊕x19⊕x21)(x17⊕x34), b=(x18⊕x19⊕x20⊕x21)(x17⊕x18⊕x19⊕x34), c=x20(x17⊕x19⊕x34), Δ=1⊕x17⊕x18⊕x19⊕x20⊕x21⊕x34⊕a⊕(1⊕x18⊕x20⊕x21⊕c)(x21⊕b) |

All four Δ polynomials include x18·x19·x20·x34 and have degree exactly four. The first three already attain the three-AND bound. The fourth has at most one spare AND in its unrestricted local model. Each row produces a new q34 that must be transported in any joint implementation.

The increment carries are measured into b284…289. The old q30 is measured into b290. The basis function measured into b291 is C. PCs 6480 and 6481 add 1⊕q15 to its phase coefficient. The three later short rows export b322…326, b327…332 and b333…339. Selector bits b1701…1708 are locally settled. The whole forward HO2b3 window imports no classical bits and exports exactly b284…291 and b322…339. The first full divider row starts its sign mask at 6959 and its addition at 6979.

## Reverse pairing and external phase

The HO2b3 inverse [22375,24277) contains 85 CCX and 7 CCZ, including 27 unconditional gates. Only four imported independent HMR outcomes, b339, b332, b326 and b1180, enter the gate-activation cost. An exact calculation propagates the Boolean guard polynomials over the independent fair HMR coins. AND is multiplication, XOR is u+v−2uv, and repeated variables satisfy t²=t. Each multilinear degree-k monomial has expectation 2⁻ᵏ. The CCX cost is 1655/32 and the CCZ cost is 13/4.

| Reverse PCs | Expected TE | Operation and pairing |
|---|---:|---|
| [22375,22909) | 37/4 | Fourth short-row branch selected by b339⊕b1180. Includes external sign terms, then measures q35 into b1315 |
| [22909,23381) | 33/4 | Pays b1315 and third-row debts. b332⊕b1180 selects the row branch. Measures q22 into b1354 |
| [23381,23770) | 35/4 | Pays b1354 and second-row debts. b326⊕b1180 selects the branch. Includes b1380 high-bit correction and part of the first short row |
| [23770,24221) | 727/32 | Fifteen-input comparator reconstructing q22. Value costs 17. Adaptive cleanup costs 183/32. Its single external sign is b291 |
| [24221,24277) | 6 | q22-controlled decrement of a seven-bit word. Pays b284…289 and produces b1407 |
| [24277,24518) | 9 | Five unconditional CCX undo the second addition including F. Four undo the first addition. External b1407 signs are paid at 24339,24342,24440,24443 |

The branch bits are b1266=b1180⊕b339, b1318=b1180⊕b332 and b1358=b1180⊕b326. Their complements are b1267, b1319 and b1359. The cost table weights these mutually exclusive alternatives. The first full-row b340 is already read at 21343, outside the HO2b3 inverse window.

| Imported outcome | Physical generation | Direct use within the HO2b3 inverse |
|---|---:|---|
| b1179 | 21237 HMR q22 | 22885 and 22886 contribute q27·(q17⊕q19) |
| b1262 | 22283 HMR q34 | 22890 and 22891 contribute q27·(q17⊕q21), and 23379 contributes q35 |
| b536 | 12080 HMR q20 | 22907 contributes q22. A previous Z q34 is at 22246 |
| b1180 | 21303 HMR q35 | Three row selectors, six nested controls at 22486,22717,23092,23247,23492,23602, and NEG/Z/CZ at 23721…23728 |

The wire values in these products are instantaneous. For [22878,22909), let s=x35 and p=(x20⊕s)(x18⊕x21⊕s), with q27 clean on entry. The b1179 and b1262 coefficients in this subwindow are p(x17⊕x19) and p(x17⊕x21). The q22 change is 1⊕x20⊕s⊕(x19⊕s)(x18⊕x20⊕p), used by b536 and downstream data. Equal exit wire values alone cannot certify those phase terms.

These four labels hold fresh fair HMR outcomes. The measured wire function is the coefficient of the resulting sign. For example, b1180 is sampled after q35 receives q17 and is complemented at PCs 21300–21301. The selection bits for the three short rows are its parities with separate forward coins. Immediately before the b1407 measurement, the X at PC 24275 complements the reconstructed q22.

The HO2b3 inverse imports exactly b284…289, b291, b322…339, b536, b1179, b1180 and b1262. It exports only b1407. b290 is paid elsewhere. The HO2 inverse consumes b274…283 and b1407. The local forward selector phases have already been paid in their own windows. The high-bit inverse phase terms belong to several stages.

## Can the carry comparator be bypassed?

The archived generator specifies [23770,24221) on fifteen independent data bits. Let R=LE(q3…7), hᵢ=q(11+i)⊕q26, and W=(¬q8)(¬q9)(¬q10)q26(¬q24). Use ordinary integer arithmetic for S=h₀+h₁+2h₂+5h₃+2h₃h₁+4h₃h₂+4q24+W+h₃W. The output is **J=1⊕bit₅(R+q2+34−S)**. The exact clean entry wires are q22,q23,q27,q30,q34,q35. The circuit leaves q22=J, resets the other five, preserves all data, and produces external phase exponent b291·(1⊕J). Every internal classical outcome is local. The generator contains its original verification procedure. [Emitter](../20261201_breakthrough/build_phase1_miracle.py#L229) · [Integer reference](../20261201_breakthrough/build_phase1_miracle.py#L573)

A smaller comparator specification follows algebraically. Write s=S−q2−2. Since W·q24=0, S≤19 when q24=1, and S≤17 when q24=0. Thus −3≤s≤17. The result is **J=[R<s]⊕[R≥32+s]**. For q7=0 there is only the four-bit low-word comparison R<s. For q7=1 an underflow requires R=16 and s=17. A positive wrap requires R=29, 30 or 31. For those cases its respective conditions are S=0 and q2=1, S≤q2, and S≤q2+1. This gives a concrete logic objective on every independent input. The arithmetic reduction also gives a lower bound on any reversible implementation that accepts all fifteen independent inputs.

**The unrestricted J has algebraic degree 14 and needs at least 13 data ANDs on every transcript.** Use affine coordinates h₀…h₃,q26 in place of q11…q14,q26. Toggling W adds 1+g to S, where g=h₃. On W=1 we have q24=0, so set B=h₀+h₁+2h₂+5g+2gh₁+4gh₂. In the identity J=J(W=0)⊕W·D, the coefficient D may be evaluated at q24=0 since W annihilates q24. Write δ(R=v) for equality modulo 32. The change across W is D=δ(R=B−q2−2)⊕g·δ(R=B−q2−1). All threshold and gate-cost calculations here use basis functions symbolically.

In the Boolean polynomial δ(R=v)=∏ᵢ(1⊕Rᵢ⊕vᵢ), the coefficient of R₀R₁R₂R₄ is 1⊕v₃. XOR over the two q2 cofactors extracts its q2 coefficient, giving [B≡2 (mod 8)]⊕g[B≡1 (mod 8)]. For g=0, the ordinary-sum multiplicities of B=h₀+h₁+2h₂ at residue 2 are even. The parity generating polynomial is (1+t)²(1+t²)=1+t⁴ in GF(2). For g=1, use t⁵(1+t)(1+t³)(1+t⁶) modulo t⁸−1. The coefficient at residue 2 is zero and that at residue 1 is one. Therefore D has the monomial R₀R₁R₂R₄·q2·h₀h₁h₂h₃. Multiplication by the five-variable leading term of W produces a degree-14 monomial. J(W=0) is independent of q8…10 and cannot cancel it. The coefficient for all five R bits in D is 1⊕g, which excludes the full degree-15 monomial. Affine changes of coordinates preserve degree.

Fix an executable HMR transcript. Its feed-forward branches are then independent of the data. Every such branch must still produce J on all fifteen inputs for this full-interface contract. Degree 14 requires at least 13 ANDs on each branch, before charging any phase-only gates. Consequently direct full-interface synthesis can save at most **727/32−13=9.71875 TE** on this comparator. Reaching 10 TE here requires a reachable-state restriction or outside information, such as a transported flag.

A direct copy of C through the intervening circuit cannot furnish J for every legal input. On a fixed all-zero HMR transcript at **x=2**, q23 at PC6479 gives C=0 and q22 at PC24221 gives J=1. q7 changes from 1 at PC6479 to 0 at PC23770. Among 104 fixed legal examples checked in the companion audit this was the sole mismatch. Its uniqueness over the full domain and over other transcripts remains unproved. Any retained-C construction therefore needs an explicit correction D=J⊕C. Using the predicate [x=2] for D requires a proof on the supported inputs and branch tapes.

A retained-flag design could preserve a coherent copy before PC6479, keep the b291 measurement and existing phase uses, then restore J=C⊕D at 23770 with the b291-controlled Z and NEG. Its total extra cost E includes routing, D, every induced middle-stage edit, and cleanup. To save 10 TE, E must be ≤12.71875. The comparator alone has a gross ceiling of 22.71875 TE. Even removing all adaptive cleanup recovers only 5.71875 TE. A direct re-synthesis on all fifteen free inputs exceeds the 12.71875 TE budget by the degree bound above.

All 36 physical wires receive data-changing writes between the two cuts. q23 is reused at 6492. The other clean carry slots q34,q30,q35,q27,q22 are written at 6485,6511,6521,6551,6555. The HMR outcome b291 is a fair random bit. Retention needs a reversible encoding or a schedule that transports the logical flag across the intervening uses and accounts for the cost.

The segment formulas, symbolic lower bounds, static bit uses and exact activation costs come from short source-level inspections. The physical x=2 counterexample comes from the companion fixed-input trace. No input-domain enumeration, candidate search, official verifier or leaderboard submission was performed for this record.

## Physical bit interfaces and affine fanouts

The qubits touched by each physical region are listed below. A temporary conjugation can write and restore a qubit within a region. The row formulas above specify the data transform. All qubits outside its touched set pass through unchanged. A clean set describes the whole 36-wire machine at the given cut. [All-cut certificates](boundaries.md)

| Region | All touched quantum IDs | Clean at entry | Clean at exit |
|---|---|---|---|
| HO2 forward | 2…14,22,23,24,26,27,34,35 | 22,23,27,34,35 | 22,27,34,35 |
| HO2b3 forward | 8…24,26,27,30,34,35 | 22,27,34,35 | 22,27 |
| HO2b3 inverse | 2…24,26,27,30,34,35 | 22,27,34 | 22,23,27,30,34,35 |
| HO2 inverse | 2…14,22,23,24,26,27,30,35 | 22,23,27,30,34,35 | 22,23,27,30,34,35 |

For an exact forward recipe, let F(j) XOR the current q24 into each of qj through q14, q26, q23, q30 and q35. In execution order, the affine gaps between the four short adders and selectors are [6541,6551) F(9), [6574,6581) F(12), [6636,6643) F(12), [6679,6687) F(11), [6751,6759) F(11), [6788,6797) F(10), [6869,6878) F(10) and [6949,6959) F(9). Use the freshly updated q24 at each call. q15…21 retain their entry values across the four short-row bodies. At ordinary full terminal rows they encode the seven free bits of the odd divisor d = 257 + 2 LE(q15…21) = 2⌊R/2⌋+1, with R the integer root of the normalized radicand shifted right by four. The root interface has a separate x=2 case. This locates the short rows at the transition into terminal division. The preceding two narrow additions and flag finish the preparation of the numerator. [Pinned divisor and normalization](../20261202_global_arch/actual_divider.md)

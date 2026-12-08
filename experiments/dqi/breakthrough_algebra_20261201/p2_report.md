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


# V91 affine Stage B and H9 product deletion

The two entry points are `h9_drop.search` for V91's lifted circuit and `affine_stage_b.stage_b_solve` for a fresh Stage A plan. `affine_stage_b.compile_affine_slot` connects the latter to the existing Stage A and a zero-pfix physical emitter. Costs below count one CCX as one competition Toffoli per forward loader pass. The search target is one saved gate. No new competition score or full-size synthesized witness is recorded in this experiment.

## The emitted four-selector code

Write the address as 16b+l. There are 76 complete banks and three additional addresses at b=76, lows 0,1,2. On the two special lows s, four common selectors per low are c_(74+4t+i)=[l=s_t] g_ti(b). Each bank function is an affine XOR of 1, x4..x10 and the actual 68 high-feature names. The high basis on the complete banks is what allows the synthesis algorithm to encode an arbitrary nibble per bank. The partial bank extension is determined by the high span. Expand the IR's linear_forms before reading either input. In particular, one high feature in k13 is named h6_7.

| k | special lows in c74, c78 order | distinct raw nibbles | absent nibbles in decimal | planes + singles + terminals | rank-zero names |
|---:|---|---|---|---|---|
| 2 | 5,13 | 15,16 | 3 / none | 127+2+2 | p211,p212 |
| 8 | 11,4 | 15,15 | 15 / 9 | 120+2+1 | p204 |
| 12 | 6,8 | 15,14 | 6 / 3,12 | 124+2+1 | p208 |
| 13 | 11,3 | 15,16 | 0 / none | 120+2+2 | p204,p205 |
| 14 | 6,9 | 15,15 | 5 / 6 | 120+2+1 | p204 |

The other rank-zero names are p210,p211 for k3,k9,k10, p211,p212 for k6 and just p211 for k4. The k4 regular split gives 126 planes and three singles. A zero regular rank still allows a nonzero bank-only product at l=0.

The frozen incoming parities o[w,5]+o[w,6], in word order, give x0x1, x0x2, x1x2, x0x3, x1x3. As a concrete example, k14 L0 expands to o2_5 + o2_6 + l0_1_2 + l1_2_3 + l0_1_2_3. This equals x1 x2 (1+x0)(1+x3), the indicator of 6. L1 equals x0 x3 (1+x1)(1+x2), the indicator of 9. The k13 first indicator uses just two existing low features.

All sums below are XOR. For a product j put U_j(b),V_j(b) equal to its two controls at l=0. At special low s the controls are U_j+X_js(z), V_j+Y_js(z), where z is the shared bank nibble and each shift is affine in z with five scalar bits. W_j is the actual physical output mask, recovered by transposing the IR readout rows. For the physical transition delta D (new words XOR old words), the special-column difference is

    D(b,s) + D(b,0)
       = d_s(z) + sum_j W_j [ U_j(b) Y_js(z) + V_j(b) X_js(z) + X_js(z) Y_js(z) ].

Here d_s is the direct low and mixed-cache readout. The incoming-word part of the frozen non-identity old-word matrix contributes only its invariant low parities to the delta. The product's bank-only U_j V_j cancels in this difference and must still be realized at l=0. In the standalone convention U_j=A2_j and V_j=A1_j. The formula also applies to centered T after subtracting the reference bank, absorbed by the constant low readout.

Write X=x0+u.z, Y=y0+v.z for this paragraph. The coefficient of z_i z_h with i<h is sum_j W_j(u_ji v_jh + u_jh v_ji). The diagonal z_i squared equals z_i. The direct affine readout can change constants and linear terms. The six pair coefficients all come from AND gates. For k14 low 6 the four direct cache fanouts are 0x6af5c3e70, 0x7ac19bc0a, 0x0cd82091a, 0x74e030b1e. Product p83 has X=1+z0+z1, Y=1+z0+z3, W=0x1e399bc12 with output bit 7w+t. For the whole column the z0*z1 coefficient is 0x02ed93362. A direct inspection dropping the entire quadratic off-diagonal part misses 24 banks on low 6 and 25 on low 9. The exact model matches both columns.

Equivalently use five affine vertices (1,2,4,8,0). For a nibble take its set bits and include the fifth vertex iff its parity is even. An odd subset I describes every point. The affine shifts and direct readout at I are the XORs of their vertex values. The product value additionally contains the cross-vertex polar terms W_j(X_ji Y_jh + X_jh Y_ji) for all i<h in I. An unobserved vertex is permitted. On the archived columns 15 banks each have codes 1,2,4 and one bank has code 7. The other 30 use mixtures. The counting pattern alone does not recover a generator's search history.

### Constraint counts

For one special low, n planes give 10n affine coefficient bits and four selectors give 304 bank bits. A projected output width d allows 5d direct affine readout bits including the pure low intercept. Free changes along an owned single's mask and each paired terminal mask can be eliminated bank by bank; d=nout-rank(Q) with Q the span of the actually available correction masks. A paired terminal (alpha_b+[l=s1])(beta_b+[l=s0]) gives alpha_b on s0 and beta_b on s1 after subtracting its bank-only part. A single with its free U bank function and Y=1,X=0 on its assigned low buys a further mask direction there. The choice of that free bank function is shared with the other column. The compiler reconstructs those bank functions before accepting a plan.

For k14 a one-single, one-terminal quotient of rank two gives d=21. The raw plane/label/readout counts are 1200+304+105 against 76×21=1596 projected scalar conditions, before counting or fixing the opposite single's remaining shifts. Before this projection there are 76×23=1748 bit entries per low. k12 at d=22 has 1240+304+110 against 1672 conditions. k13 with a rank-three Q has d=20 with 1200+304+100 against 1520. These counts include coordinate gauge freedoms. Double-centering makes the reference bank an anchor. Neither counting unknowns nor matching the regular columns proves a lower-cost completion.

## Algorithm 1 — H9

1. Verify the lifted forward table against the pinned physical NPZ. Intersect the supplied mask with the zero-parent mask reconstructed from tree_edges and angle_words. Delete the named product(s), remap readout column indices and retain the high and low dictionaries. Start with the incumbent bank codes. Later trials choose among the 16 nibble values per bank using the actual live physical residual after deletion, then realize the chosen nibble bits through the high basis.
2. On each selected surviving product hold one operand v fixed and fit the other as u + sum_t a_t D_t. The ten special-column functions D_t are each low indicator and its four mixed caches. Where the opposite regular low profile is constant, high-bank functions can also be varied. The exact product change is v sum_t a_t D_t. Optionally branch over all 32 affine shifts of one operand of one pivot product at one low. The opposite-side solve uses its updated value and therefore includes the full product of both changes. The pivot, low, side, sampled branches and seed are logged.
3. In each physical output q take a canonical GF(2) remainder modulo the safe readout columns restricted to CARE_q. Stack the projected corrections across outputs and solve one binary system for the shared a_t. Then refit over all surviving features with CARE-specific readout bases. The original invertible old-word block stays fixed. Paired corrections to bits 5 and 6 keep their incoming parity invariant even on dead rows. The syndrome solve is exact for the fixed neighborhood. The bank-label proposals, operand orientations and neighborhoods are bounded search choices.
4. Emit KMX and evaluate its two reachable domains. For k<14 first propagate the actual new words. If needed, refit k+1 readout on the stacked forward and reverse domains to recover the frozen next batch. Accept only a strict net family saving with unchanged live words throughout. Every output includes the actual KMXs, NPZ, hashes and a record of both passes, all 1,219 addresses, all HMR phase coefficients, selection, zero workspace, CCXs and qubits. The NPZ alone cannot establish that the circuit loads those words.

For V91 all 2,400 supplied cells are dead. Its own support has one additional dead cell at address 781, physical angle 46, which this implementation keeps pinned. k14 has 285 marked physical words, 22 on each special low. The mask marks whole seven-bit words. In exact rotation arithmetic any new value at a zero-parent edge has zero effect on the reconstructed vector. Induction keeps the entire tree support and final vector fixed. The certificate also checks the numerical float64 deviation, with tolerance 1e-12. The historical batch-12 account in the prior audit describes using dead words during construction. Remaining legal freedom in V91 can be exploited again.

## Algorithm 2 — fresh Stage A plan

Call stage_b_solve with the existing signature. P_stageA uses mask, A1, A2, y1, y2 and optionally grp. The return has ordinary prods, caches, n_stage_a, n_term, n_mixed and special_cols, plus the reproducible affine_witness. Overlapping cache bank lists are legal. Intercepts on a pure low column are consumed by the free low readout. Optional terminal_mask_sets use the current compiler's nout-bit basis. Optional codewords are keyed by actual low, in ascending bank order. x/y control hints encode the constant in bit 0 and selector coefficients in bits 1 through 4.

The first solve builds up to five compatible vertex systems by incremental GF(2) elimination, interpolates affine coefficients, and evaluates all 16 nibbles including the AND term. If required it seeds the packed-bit-vector Z3 solver with that result. Each special column uses four shared 76-bit selector vectors and five-bit coefficients. With the quotient and assigned singles fixed the SMT equations are exact for that column. A timeout advances the bounded search. Every returned plan is reconstructed on all real double-centered entries. One valid assignment in the first column may leave the second unsolved. Multiple seats for the singles, masks and seeds can be tried.

With eight mixed and 74 high/low caches the price is 82 + len(P_stageA) + n_term + any sparse products. Reaching 210 requires at most 128 products all-in. Reaching 204 requires at most 122. A 127-plane, two-single regular cover already costs 211 with 82 caches before any terminal. Output dimension alone cannot imply the target range. Upstream chemistry/word wiring for a previously unwired slot is an input to this compiler.

Zero pfix also imposes a condition absent from the centered table. Put t=76. Let mu_t=1 and require the 77-bit mu to annihilate the constant bank function, all seven address bits and both real centered tail columns. Compute one physical fanout M_j for each product by solving the complete-bank centered table, including mixed-cache and sparse columns. At low zero require, simultaneously for all 35 output coordinates,

    D(t,0) = sum_{b<t} mu_b [ D(b,0) + sum_j M_j U_j(b)V_j(b) ]
             + sum_j M_j [sum_{b<t} mu_b U_j(b)] [sum_{b<t} mu_b V_j(b)].

find_bank_mu imposes this quadratic equation over the linear nullspace in Z3. It then checks all 105 physical tail bits as integers. The compiler tries the resulting hyperplane, with bounded alternative legal hyperplanes if needed, solves the final 35 physical readouts omitting pfix, emits KMX and checks both directions. A failed fixed-fanout probe allows other physical fanouts and hyperplanes. A search miss cannot certify that the slot is irreducible.

## Kaggle CPU cells

Attach the local v91_affine_cpu.zip as a Kaggle input and run this cell in the competition Python environment with numpy and kickmix. z3-solver enables the bit-vector and quadratic backends. The five-template constructor and H9 masked elimination can run without it. The archive contains this code, its research dependencies, the pinned NPZ, all 15 reference KMXs, all 15 lifted IRs and the supplied mask. Nothing is submitted automatically.

```python
from pathlib import Path
from zipfile import ZipFile
import sys
import numpy as np

root = Path("/kaggle/working/v91_affine")
bundle, = Path("/kaggle/input").rglob("v91_affine_cpu.zip")
with ZipFile(bundle) as z:
    z.extractall(root)
sys.path.insert(0, str(root))
from h9_drop import search
from affine_stage_b import compile_affine_slot

record = search(root/"family", root/"ir", root/"qv2_dead_mask.npy",
                14, ["p204"], root/"k14_drop", seed=14,
                trials=48, seconds=1800, paired_branches=32)
print(record)
```

For k13 try the two terminals separately by passing 13 and ["p204"] or ["p205"] with distinct output directories. A list of two or three names asks for a simultaneous deletion. For another slot, look up its actual lifted feature names.

```python
with np.load(root/"family"/"submission.npz", allow_pickle=False) as src:
    W = src["angle_words"]
ir, kmx, stats = compile_affine_slot(W, 12, special_cols=[6,8],
                                    max_toffolis=210, terminal_counts=(1,2),
                                    seed=12, time_limit=600, mu_seconds=30)
(root/"fresh_k12.kmx").write_text(kmx)
print({k:stats[k] for k in ("toffolis","qubits","n_stage_a","n_term","pfix")})
```

Use a rewired word table in the second call for newly wired k11 or k7. A budget miss raises a diagnostic or returns None, depending on the entry point. For a frozen family replacement the independent accept_candidate function can write the integrated artifacts. On a family accepted by that function the official verifier can be invoked explicitly on the output dfthcsos directory with the matching --format kmx or kmb.

## Sources and validation

The baseline is the local V91 family lifted by loader_ir 0.2, derived from the 20261201_public_elias_3340 archive. Its angle_words SHA-256 in little-endian int64 C order is 52fb2fbd1d234cba14e6fe2c94979d6224a02799ef95dc8e92bc65c164f18163. The QV2 mask SHA-256 is 0218f53ffaa81e6001be40c48c9193cc4b5695f9d76115c2fdfd407d87bd74ab. The Barlow h8_loaders loader_lift and loader_emit carry Apache-2.0 notices. The bundled research emitter restores a recycled scratch wire's zero content and preserves the requested constant in the two-domain truth fallback. h8_standalone_brot adds optional compiler hooks and stricter emitted-circuit checks. The official verifier is unchanged. The earlier batch-12 study documents the author's account and fixed-word obstruction. [Prior local study](../20261201_v91_fixed_words/README.md) · [Public author notebook](https://www.kaggle.com/code/goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-40293)

Local checks consisted of small IR and mask inspections, Python parsing, and tiny known-answer checks. Across all ten H8 slots the expanded special-column law and direct IR words agreed on all 1,520 complete-bank special addresses. A hand-constructed 32-address Stage B instance checked joint nonlinear shifts and a paired terminal. Full-size H9 synthesis, fresh-slot synthesis, an official candidate run and a Kaggle score have not been performed. The package contains the baseline KMXs as inputs.

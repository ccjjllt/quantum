# `20261126_dqi_890rev6` — Turn 8: journaled E-line go/no-go

**Verdict: NO-GO. The 16 f84 blocks of `unfinish` are cubic (degree 3), not bilinear field
multiplies; so are the f126 block and 17 of the 147 `other` blocks (16 quartic, one
degree-10). The `uncompute` journal (`bm.reverse`, `omega_restore`, `unmonicize`) only
covers degree-2 products. Even if every bilinear recomputation block were removed, the
`unfinish` floor is 1,752 (mirror) + 1,470 (cubic f84/f126) + 128 (quartic) + 23 (degree-10)
= **3,373 T**, above the 2,500 T target; the maximum unfinish saving is 2,211 T, not 3,084 T.
A realistic unfinish+unsynthesis saving is 4,000–5,000 T, which straddles the 4,668 T
break-even and is not confidently ≤ 323,276 mean T. No candidate was built.**

Verification level: **(a) static polynomial-degree census** of the exact stage tapes. No
simulation was needed; no verifier run.

## 1. Degree census (exact, local on the 5–9 MB stage tapes)

For each maximal pure block, wires read before written are independent variables; wires
written first are |0>; CX/CCX/SWAP propagate the GF(2) polynomial. The maximum degree of a
surviving wire is the block's algebraic degree.

| stage | family | blocks | degree histogram | T by degree |
|---|---|---:|---|---|
| `finish` | dim24 | 16 | 2×16 | 1,584 @2 |
| `finish` | GF12 / f126 | 1 / 1 | 2 | 42 + 126 |
| `unfinish` | dim24 | 16 | 2×16 | 1,584 @2 |
| `unfinish` | **f84** | **16** | **3×16** | **1,344 @3** |
| `unfinish` | GF12 | 17 | 2×17 | 714 @2 |
| `unfinish` | `other` | 147 | **2×130, 4×16, 10×1** | **1,541 @2, 128 @4, 23 @10** |
| `unfinish` | AND | 99 | 1×2, 2×97 | 2 + 97 |
| `unfinish` | f25 | 1 | 2 | 25 @2 |
| `unfinish` | **f126** | **1** | **3** | **126 @3** |

So `unfinish` = **3,961 T bilinear** (degree ≤ 2: dim24 1,584 + GF12 714 + other 1,541 + AND
97 + f25 25) + **1,470 T cubic** (f84 1,344 + f126 126) + **128 T quartic** + **23 T
degree-10**.

The 16 f84 blocks are 60-wire, 84-CCX chains with 29 inputs / 31 first-written scratch wires;
their surviving outputs have 12 degree-3 wires and 12 degree-2 wires. They are the D16 cubic
companion network, not a bilinear GF(2^12) multiply.

## 2. What the journal can and cannot cover

`uncompute`'s `bm.reverse()` / `omega_restore` / `unmonicize` are degree-2 (products of two
words). They cover the **3,961 T bilinear** part of `unfinish`, including the 1,584 T mirror
and the 714 T GF12. They **cannot** cover the **1,621 T** cubic/quartic/degree-10 part:
- 16 f84 (1,344 T) + f126 (126 T) are cubic;
- 16 `other` (128 T) are quartic;
- 1 `other` (23 T) is degree 10.

The cubic f84 block cannot be replaced by a 42-CCX GF12 multiply: the latter is bilinear
(degree 2), and the f84 net function has genuine cubic monomials. The 900Q `13` also carries
14 cubic f84 maps; the 890Q reverse carries 52 (16 unfinish + 34 unsynthesis + 2 unextract).
The extra 38 × 84 = **3,192 T** is cubic arithmetic, not a schedule artifact.

## 3. Grounded T estimate

**Unfinish** (current 5,584):
- mirror 1,752 (1,584 dim24 + 42 GF12 + 126 f126) — degree 2;
- bilinear recomputation 2,209 (714 GF12 + 1,541 other@2 + 97 AND + 25 f25) — potentially
  re-expressible by the journal;
- cubic/quartic/high-degree 1,621 (f84+f126+other) — not covered.

If the journal removed *all* bilinear recomputation, the floor is **1,752 + 1,621 = 3,373 T**
(max saving 2,211 T). A realistic saving is 1,500–2,000 T, leaving 3,600–4,100 T. The
< 2,500 T target is impossible by this route.

**Unsynthesis** (current 37,075): 34 f84 (2,856 T cubic) + 35 GF12 (1,470 T) + 370 `other`
(27,670 T, degree mix not yet censused). If its higher-degree fraction is similar to
unfinish (~29 %), ~10,700 T is cubic/quartic/high-degree (essential) and ~26,300 T is
bilinear; a journal could realistically save 2,500–3,500 T there.

**Total realistic saving:** 4,000–5,500 T → mean T **322,100–323,600**, straddling the
323,276 break-even. It is **not confidently ≤ 323,276**, and the unfinish sub-target is
definitely out of reach. Go/no-go: **NO-GO**.

## 4. Turns needed (if someone continues)

- Turn A: degree census of the 370 unsynthesis `other` blocks (same method, ~1 turn).
- Turn B: map the bilinear blocks to `bm`/`omega`/`sweep` and the cubic f84 to the D16
  companion algebra (2–3 turns).
- Turn C: implement the journaled reverse with the 13 parked wires as scratch and restore
  before `unextract`; verify 1,024 / 102,400 (1–2 turns).
- Total: **4–6 turns**, with an expected gain that only straddles break-even. The cubic
  f84 (3,192 T over the 900Q's 14 maps) is the hard floor; a different cubic decomposition
  or a new generator is the only way past it.

## 5. Files

| file | content |
|---|---|
| `degree_census.py` | exact polynomial-degree census of finish/unfinish |
| `artifacts/degree_census.json` | the table above |

No Kaggle kernel was needed: the work is static parsing of the 5–9 MB stage tapes; no
simulation, no candidate, no verifier. No file > 50 MB was opened.

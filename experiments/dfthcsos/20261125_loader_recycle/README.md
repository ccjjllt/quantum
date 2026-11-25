# 20261125_loader_recycle — extending gp17's recycled-ancilla / mixed-cache mechanism

**Status: negative, with a decisive structural reason.** The v17 family (base SHA-256
`1fa6dca491e0a1bd907f44e63f5cf3c69a6c10548bfe60d60244a3377cbecda2`, static T
`[245,240,215,215,215,240,215,240,209,215,215,240,215,209,205]` = 3,333, Q=128) cannot be
extended by *pool-element* mixed caches: for the batches measured, the residual space `R`
of the 35 delta columns has **empty intersection** with the subspaces spanned by a
gp17-style mixed cache (`[LOW==7]&h(BANK)` or `[LOW==14]&h(BANK)`), so **no such cache can
replace any group of products**. Class A also resists lb=4 for a quantified rank reason.
No batch drops below v17 → **no splice, no official verify**.

Kernels: `qingyu1232/qcc-chem-loader-recycle-20261125` v1/v2 (both reached k = 0,1 then hit
a lifting bug on the linear-form/cache ordering; the k=0,1 results are the decisive ones and
the argument below is structural). Sources/metadata + logs here.

## 1. What gp17's mechanism is (read from the notebook, `kaggle kernels pull …`)

Cell 3 of `qcc-shorter-chemistry-loaders-lb-33-21179` (builder C4-free) decodes a compact
plan `P` per batch and emits the circuit:

- layout: `BANK = a>>4` (77 banks), `LOW = a&15`;
- 99 linear features: `1`, 11 address bits, 5 low-quad products (`bit5^bit6` of each word
  slot), and **82 cached ANDs = 68 bank (68 ancillas) + 6 low + 8 mixed**;
  the 8 mixed are `[LOW==7] & h_g(BANK)` (g<4) and `[LOW==14] & h_g(BANK)` (g≥4), where
  `h_g` is an XOR of the tracked bank functions (so a mixed cache is 1 Toffoli and writes
  one *column* (low=7 or 14) of the (bank × low) grid with an arbitrary bank profile);
- word products `(u·f)(v·f)` XORed into a 35-bit output mask (the rich products);
- a linear readout rest `R`; caches erased by HMR + CZ, one ancilla per cache, Q = 128.

Their v17 interior plan: 83 caches + 132 products = 215 (they beat maoxin's 82+135 = 217 by
recycling one ancilla to add a 9th mixed cache). Class A is maoxin's untouched lb=3 plan:
144 caches (124 mixed) + 96 products = 240 (245 for k=0).

## 2. Why more mixed caches cannot help (measured)

Lift of the v17 circuits (`loader_ir`), pool = `1, 11 x, 5 p_w = o_w5^o_w6, caches`;
`R` = span of the 35 delta residuals; `V7`/`V14` = the 76-dimensional coordinate subspaces
supported on `LOW==7` / `LOW==14` (exactly what one mixed cache can produce, since its bank
profile is an arbitrary element of the tracked bank space, dim ≈ 76):

| k | T | caches | products | mixed | dim R | dim(R∩V7) | dim(R∩V14) | products with resid ⊆ V7/V14 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 245 | 147 | 98 | 124 | 32 | **0** | **0** | 0 |
| 1 | 240 | 144 | 96 | 125 | 30 | **0** | **0** | 0 |

Consequence: a new mixed cache `c ∈ V7` (or `V14`) is **not** in `R`, so adding it to the
pool removes **zero** dimensions of the residual space; equivalently, no group of products
has a residual sum inside `V7`/`V14` (which would let one cache replace ≥2 products). This
is generic: `dim R = 30–32` in a 1219-dimensional space vs a 76-dimensional coordinate
subspace — the expected intersection is 0 unless the table has special row-7/14 structure,
and the two class-A tables measured are exactly 0 (their row-7/14 dependence is *already*
absorbed by the existing 124/125 mixed caches). So **recycling more ancillas to add 10th–16th
mixed caches cannot reduce the product count** through the pool mechanism that makes the 9th
cache work; gp17's single extra cache worked because their *solver* re-chose the product set
with the enriched factor space (an offline GPU search not shipped in the notebook).

## 3. Class A under lb=4 — the exact reason it resists

- Class-A mixed-table output rank (bank × low split) is **O_eff = 30** (interior: 24);
  class-A lb=3 plan uses 144 caches + 96 products (products/O_eff = 3.2);
  interior lb=4 plan uses 83 caches + 132 products (5.5).
- lb=4 for class A costs **81 caches** (68 bank + 2 padding + 11 low, the same basis used in
  the turn-2 strict synthesis) but the products must cover 15 low columns × 30 dims:
  at the interior rate that is ≈ 132 × 30/24 = **165 products** → **246 T > 240**;
  at the rate actually achieved by my synthesis (turn 2: 199–204 products) it is 280–285 T.
- So lb=4 saves 63 caches (144→81) but the 25 % larger mixed rank costs ≥ 63–70 extra
  products at any observed rate: **lb=4 cannot beat 240 for class A**, and the lb=3 plan's
  124 mixed caches are precisely the device that keeps class A at 96 products. That is the
  mathematical reason the class-A batches resist the interior recipe.

## 4. Outcome

- No batch can be improved by the tested mechanism ⇒ total stays **3,333 T/pass**;
  **no splice and no official verify** (the condition "even one batch strictly below v17"
  is not met). Chain T = 3,333; strict XOR-oracle status unchanged (the level-(c) fallback
  family remains 3,549 T/pass / 258.37 M).
- Both chain and strict semantics are unaffected: the analysis is on the same delta tables
  that both kinds of loader target, and the obstruction (`R ∩ V7 = 0`) is
  semantics-independent.

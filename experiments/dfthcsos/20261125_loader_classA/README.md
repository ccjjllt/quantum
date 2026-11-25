# 20261125_loader_classA — class-A cache-set / product-set re-optimisation on the goodpjw2008 base

**Status: kernel running/finished (see §3).** Rebased onto the goodpjw2008 "Shorter
Chemistry Loaders" base (10 interior loaders shorter, class A = k=0,1,5,7,11 = the
unchanged maoxin v4 loaders at 245/240 T), and ran the class-A experiment: *can the
class-A plan be shortened by re-optimising the cache/product set jointly, targeting the
five bit-0 columns that spend ~50 direct CCX per circuit?*

Kernel: `qingyu1232/qcc-chem-loader-classa-20261125` (v2, CPU, private, internet off).
Sources: `main.py`, `kernel-metadata.json`. Base attached as a kernel source:
`goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-21179` (the task's `…lb-33-21011` slug
no longer resolves as a kernel-source reference; the current slug is used and the base's
identity is confirmed in the log by zip SHA-256 + static T).

## 1. Why

The shipped class-A circuits (k=0: 245 T; k=1,5,7,11: 240 T) spend 144–147 caches
(1 low + 124 mixed + 19 high) + 96–98 direct products. The same family's class-B
circuits spend **0** direct products on their bit-0 delta columns (they are XORs of
caches), while class A spends 48/45/56/52/53 = 254 direct CCX there. The earlier audit
priced the reachable excess at ~78 T total (-2.3 %) but noted it needs a *jointly
re-optimised cache set* (the span audit on the shipped pool found no single-AND win).

## 2. Method (one Kaggle CPU script kernel)

1. Recover all 1,219 × 75 angle words from the base's 15 circuits with the official
   simulator; confirm the base's static T per circuit and that the class-A circuits and
   their target words are identical to the aslan/maoxin v4 workload (SHA-256 per file and
   bit-for-bit word comparison).
2. Census the 15 circuits with `loader_ir` (roles, previous-word reads, forward/reverse
   checks) as ground truth for the product accounting.
3. **Class-A re-solve.** For each class-A circuit evaluate every feature on the 1,219
   addresses (11 address bits + the 5 pass-invariant previous-word combinations
   `p_w = o_w5 ^ o_w6` + the 143 caches). Build the GF(2) span of the pool and the
   residual space `R` of the 35 delta columns; then select a *subset of the 96–98 shipped
   products* whose residuals span `R` (greedy add-if-rank-grows, then backward pruning),
   re-solve the readout matrix over `[1, x, o, caches, kept products]`, rebuild the IR
   (identity o token per word bit so the transition is `new = old ^ delta`), emit with
   `loader_emit.emit_auto`, and re-check the emitted `.kmx` (symbolic lift + the official
   simulator on all 1,219 addresses).
4. Report the resulting T for the class-A batch under both semantics (chain: previous
   words allowed; strict: 0 previous words) and the implied whole-family total against
   the base. If (and only if) the total is below the base, build the full 15-loader
   submission on the base's `submission.npz` and run the **full official
   `dfthcsos.verify`**.

## 3. Results

### 3.1 Base confirmed (goodpjw2008, submission.zip SHA-256 `51ed5e50…4374`)

Static T per circuit: **[245, 240, 215, 215, 215, 240, 215, 240, 209, 215, 215, 240, 215, 209, 206]**, sum **3,334**, Q = 128 every circuit; official simulator
`tof(fwd+rev) = 6,668` = 3,334 per pass. The 5 class-A `.kmb` files are byte-identical to
the aslan/maoxin v4 ones; the 10 interior files differ. Recovered words agree with the
aslan workload bit-for-bit for k = 0…12 (k = 13, 14 differ — their targets changed).
Class A therefore is exactly the 245/240 T maoxin v4 loaders, so the class-A findings
below are directly comparable with the earlier audit's numbers.

### 3.2 Class-A re-solve — **negative** (kernel v3, COMPLETE, 46 s)

The kernel rebuilds each class-A circuit's GF(2) pool (`1, x0..x10`, the five
pass-invariant previous-word combinations `p_w = o_w5 ^ o_w6`, and all 143 caches),
computes the residual space `R` of the 35 delta columns, and then selects a subset of the
shipped products whose residuals span `R` (greedy add-if-rank-grows + backward pruning).

| k | shipped T | caches | products | resid dim `R` | **products kept** | bit-0 product terms |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 245 | 147 | 98 | 32 | **98 / 98** | 236 |
| 1 | 240 | 144 | 96 | 30 | **96 / 96** | 242 |
| 5 | 240 | 144 | 96 | 30 | **96 / 96** | 250 |
| 7 | 240 | 144 | 96 | 30 | **96 / 96** | 240 |
| 11 | 240 | 144 | 96 | 30 | **96 / 96** | 241 |

**Result: every shipped product is linearly necessary.** The residual space has dimension
30–32 but no product can be dropped: the 96–98 product residuals are (essentially)
independent, so `R` is *not* inside the span of any proper subset. Hence the
"product-subset + readout re-solve" route — the only route that would let the shipped
caches stay — cannot shorten class A at all. The five bit-0 columns cost 236–250 product
terms in total and cannot be re-covered by keeping fewer products.

Consequently the class-A batch is unchanged and the whole-family total stays
**3,334 T/pass** (interior 2,129 + class A 1,205), i.e. the acceptance condition
(`< 3,334`) is not met and **no official verify was run** (as specified).

Additional measured facts (worth recording):
- Bit-0 direct cost per circuit (sum of product terms on the five bit-0 rows):
  236 / 242 / 250 / 240 / 241 — i.e. ~48–50 per column, matching the earlier audit's
  ~50/column accounting.
- The re-emitted IRs (kept = shipped, so T is unchanged at 245/240) do not reproduce the
  words (`words_ok = False`) and need 191 qubits: the reconstruction of the readout's
  previous-word gauge (`T = I + P` with `p_w` terms) is not yet right in the emitter path.
  This does **not** affect the conclusion (no product was dropped, so no candidate
  existed); it is the one piece of machinery a future *replacement* (not pruning) attempt
  would have to fix.

### 3.3 Strict XOR-oracle numbers for the class-A batch (0 previous-word reads)

The class-A `.kmb` files and their target words are bit-identical to the aslan/maoxin v4
workload, so the previously **officially verified** strict class-A circuits apply
exactly (`20261124_loader_xororacle`, full `dfthcsos.verify` PASS at 267,887,130.52):

| k | chain T (shipped) | strict T (verified) | strict residual dim |
|---:|---:|---:|---:|
| 0 | 245 | 285 | 32 |
| 1 | 240 | 280 | 30 |
| 5 | 240 | 285 | 30 |
| 7 | 240 | 285 | 30 |
| 11 | 240 | 285 | 30 |
| **batch** | **1,205** | **1,420** | |

Strict batch = 1,420 (+17.8 % vs the 1,205 chain batch); with the 10 interior base loaders
(2,129) the strict whole family is **3,549 T/pass** (`T_total = 6,500 + 2×3,549 = 13,598`,
projected cost ≈ 258.4 M, i.e. ≈ −3.2 % GM versus the 3,334 base). Chain stays 3,334.

## 4. Verification level

- Base census / product accounting / residual dimensions: level (a), exact GF(2) on the
  recovered words + `loader_ir` symbolic checks.
- Strict class-A batch: level (c) — the identical circuits passed the full official
  verifier in `20261124_loader_xororacle` (PASS, 267,887,130.52).
- New class-A candidates: none (no product can be dropped; the re-emitted IRs are
  invalid and are not proposed).


## 4. Verification level

- Filled in §3 per circuit: static IR table check + official-simulator word recovery;
  official verify only if a beating total was reached.

# `20261127_sel10_maoxin82_cpu` — the real `maoxin82` layout on `sel=10`: architecture decoded, prototype verified (518 T/loader), **cost prize NOT CONFIRMED**

**Verdict: NO GO on CPU.** The `maoxin123`/`v27` loader layout is now decoded exactly and does apply to the
`sel=10` table (it is parity-coded), and its cache is cheap (63–68 ANDs vs `sel=11`'s 82). But the prize lives
entirely in the **product count**: `T_loader = cache + nP`. A full official prototype with an exact CPU
decomposition measures **518 T/loader (7,839 T/pass)**; calibrating that decomposition against the shipped
`v27` plan (3.18× worse on the same tensor) gives **nP ≈ 151 → T ≈ 214 → T_pass ≈ 3,210**, which after the
`λ_eff` penalty (48.44 vs 46.914, +3.3 %) is a **net +0.3 % cost — i.e. no win**, far from the ≤ 2,865
(`−7.3 %`) target. The CONFIRMED gate (≤ 195/loader) is not met.

- Kaggle CPU `qingyu1232/qcc-chem-sel10-maoxin82-20261127` **v1 COMPLETE** (4 s of work, no GPU, internet off).
  Outputs in `kernel/out/`.

## 1. The `maoxin82` architecture, decoded exactly
Ground truth: `goodpjw2008` v27's emitter (`/tmp/qcc-scout/v27_3325906`, cell 5) applied to the decoded `PACK`.
Each loader is

```
99 features = 1 + the 11 address bits + 5 word helpers (bit5 xor bit6 of each slot)
              + 82 cached ANDs = 68 bank monomials + 6 low monomials + 8 mixed (low==col)&(bank mask)
products    = (xor of features) x (xor of features) toggling an output mask = one Toffoli each
T_loader    = cache ANDs + products            (cache erased with HMR + CZ: 0 Toffolis)
```

`v27`'s interior loaders have 131/130/130/131/123/130/130/127/124/124 products + 82 cache = 205–213 T; the
counts vary per loader, i.e. the plan is the output of an **offline optimisation**, not a formula. The **code
condition** is `bit5 xor bit6` of every word being one fixed address function per word slot (that frees bit 6
as a helper and leaves 30 driven outputs).

## 2. The real `sel=10` table *is* coded
Audited `20261126_sel10_loader_probe/w_sel10.npy`: **0 of 75** batch/word-slot pairs disagree with batch 0 on
`bit5 xor bit6` (it is a function of the low four address bits only). So the `82`-cache architecture applies
without a re-code, and the `30`-output model is the right one.

## 3. Cost arithmetic for `sel=10` (64 banks, 6 high bits, 10 selection qubits)
| item | sel=11 (v27) | sel=10 |
|---|---:|---:|
| bank monomial ANDs | 68 | **57** (all 63 monomials minus 6 address bits) |
| low monomial ANDs | 6 (affine basis) / 11 (AND chain) | 6 / 11 |
| mixed `(low==col)&bank-mask` ANDs | 8 | 8 (optional) |
| **cache** | **82** | **63–71** |
| products (shipped / planned) | 123–131 | **?** (the whole question) |

So the shape hands us ~19–15 free Toffolis — everything else must come from the product count.
**CONFIRMED requires nP ≤ 132** (63 + nP ≤ 195).

## 4. Measured prototype (official, level b)
All 15 loaders synthesised (`sel10_compiler` geometry: 10 selection + 5×7 word qubits, 113 qubits) and run
through the official `recover_words_from_circuits` (1,021 addresses, 8 shots, load **and** unload) +
`angles_costs`:

| quantity | measured |
|---|---:|
| `recovered_words_match` | **True** |
| cache ANDs / products (interior) | 68 / 480 (450 need a CCX) |
| **T_loader** | **518** (k=0: 587) |
| **T/pass** | **7,839** |
| Q | 113 = 10 + 35 + 68 (≤ 128) |
| `T_total` = 6,042 + 2·T/pass | 21,720 |

The products here are an **exact GF(2) rank decomposition per output bit** (bank-monomial × low-monomial, merged
across the 30 driven bits), which is valid but 3.18× larger than the shipped plan.

## 5. Calibration — how far the decomposition, not the architecture, is off
Same synthesizer on the v27 table (`1219×75`, 77 banks, 30 outputs): **413 products** where the shipped plan
uses **130** (k=9). Ratio **3.18×**. Applied to `sel=10` (480 products, 480/413 = 1.16× the sel=11 count):

```
nP(sel=10) ≈ 130 × 1.16 = 151  →  T_loader ≈ 63 + 151 = 214  →  T_pass ≈ 3,210
```

Sensitivity: `nP = 130` (no growth at all despite 5 fewer banks) → T = 193 → T_pass 2,895 (−12 %); `nP = 151`
→ 3,210 (−2.9 %); `nP = 175` → 3,570 (+8 %).

## 6. Gate and score
- CONFIRMED (≤195/loader = T_pass ≤ 2,925): **not met** (calibrated 214 → 3,210).
- Break-even vs v27 at `λ_eff 48.44`: T_pass = 3,327 → the calibrated 3,210 wins 2.9 % on Toffolis but the
  `λ` ratio (+3.3 %) turns it into **+0.3 % net chem cost**. The `−7.3 %` prize needs T_pass ≤ 2,865
  (nP ≤ 128), i.e. **a product count no larger than v27's on a shape with the same 30 outputs and 17 % fewer
  banks** — an optimizer-only outcome, not a structural one.
- The accuracy leg is at 25.6 mHa (`λ_eff 48.44`), not the ≤15 mHa GO line.

## 7. Verification level
**(b)**: official `recover_words_from_circuits` (load + unload over 1,021 addresses, 8 shots) + `angles_costs`
on all 15 synthesised circuits; `recovered_words_match = True`; Q = 113 ≤ 128. No `.kmb` candidate adopted.

## 8. Files / commit (local only)
`sel10_maoxin82_cpu`: `synth.py` (architecture-faithful synthesizer: cell tensor, GF(2) rank products, emitter
with the 30/35-output and helper modes), `greedy_products.py` (coloured-rectangle attempt, negative result),
`build_kernel.py`, `kernel/{main.py,kernel-metadata.json,out/*}` (v1 COMPLETE, summary JSON).

## 9. Recommendation
**Close `sel=10`; do not spend GPU on it.** The layout's cache win is real but small (−19 T), the product count
is the entire prize, the only route to `nP ≈ 130` is the unshipped offline plan optimizer, and even a perfect
reproduction of v27's product count lands at ≈ 2,895–3,210 T/pass against a 2,865 target and a +3.3 % `λ`
penalty. CPU-viable work remains on the `v27`/`sel=11` line.

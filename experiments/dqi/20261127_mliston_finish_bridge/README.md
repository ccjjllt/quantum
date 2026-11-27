# `20261127_mliston_finish_bridge` — Turn 16: mliston finish dissection & `4b572141` boundary bridge

**Verdict: the finish is now decomposed to the function level. `finish_fwd` 43,632 and
`finish_ret` 49,032 are both dominated by `xor_product` 26,544 + `product`
9,108/10,692; the reverse +5,400 is the replacement of the forward
`divide_deferred`/`jet_prefix` (2,760) by `restore_divide`/`restore_shared`/`pay_division`
(4,848) plus +3,312 of product/fwalk/multi_div. The `4b572141` bridge is NO-GO:
on 2,048 valid syndromes, 864 of 900 4b stage-03 bits (and 864 of 889 mliston
key_fwd bits) are **not** affine-linear in the other boundary state (rank 865 both);
there is no 0-Toffoli GF(2)/basis bridge. The hybrid arithmetic is also smaller than
the prompt’s: `04..12` is 118,691 T (includes 05), so the Q900 hybrid is 315,481
static / ~312.7k mean / ~301.7e9 (−1.1 %, not −2.0 %), and Q889/890 is not supported
(the 4b stage-03 peak is 900). No candidate was built; Path B’s ≥10k cut needs a new
interpolation/product schedule, not a knob.**

## 1. Kernel & verification
- `qingyu1232/qcc-dqi-finish-bridge-20261127` v5, CPU, no GPU, no internet; datasets
  `mliston/vqcc-milestone-generators-32-30740`,
  `tonylica/quantum-ai-32-85306-task-generators`, competition data.
- v1–v4 were iteration/debug versions (register_data property, write shape, key-map
  serialisation, `np0` scope). v5 is the complete run.
- Base mliston 889Q rebuilt with nested markers; **official verifier at 4,096 shots:
  PASS, 0 value / 0 phase, mean T 333,238.74, Q 889, static 333,684, cost
  313.737e9**. Verification level **(b)** for the tagged build; the 102,400-shot run
  was not repeated. The boundary probe is a partial 2,048-shot simulation **(b)**.

## 2. Fine-grained finish ledger (`@stage:enter/exit:` around the finish functions)

Exclusive T (gates attributed to the innermost function; sum = segment total):

| function | finish_fwd | finish_ret | Δ |
|---|---:|---:|---:|
| `xor_product` | **26,544** | **26,544** | 0 |
| `product` (`O.A.product`) | 9,108 | 10,692 | +1,584 |
| `multi_div` | 2,880 | 3,072 | +192 |
| `fwalk` (direct body) | 2,208 | 3,624 | +1,416 |
| `divide_deferred` | 1,536 | 0 | −1,536 |
| `jet_prefix` | 1,224 | 0 | −1,224 |
| `restore_divide` | 0 | 2,208 | +2,208 |
| `restore_shared` | 0 | 2,088 | +2,088 |
| `pay_division` | 0 | 552 | +552 |
| `scalar_div` | 132 | 252 | +120 |
| **total** | **43,632** | **49,032** | **+5,400** |

Inclusive highlights (fwd): `fwalk` 38,526, `multi_div` 5,256,
`final_cells` 2,688, `emit_prefix` 2,376, `centre_fused` 2,166, `jet_prefix`
2,016, `top_trace` 672, `mul_keep` 42.

### Why `finish_ret` is +5,400
The reverse replaces the forward’s `divide_deferred` (1,536) + `jet_prefix` (1,224)
= 2,760 T with `restore_divide` (2,208) + `restore_shared` (2,088) +
`pay_division` (552) = 4,848 T (+2,088), and adds `product` +1,584, `fwalk`
+1,416, `multi_div` +192, `scalar_div` +120 = +3,312. Net +5,400. The reverse
does **not** avoid the xor_product work (26,544 both directions); it pays to restore
the forward products/masks.

### Why the pair is +22,001 vs 4b’s 07-field + 09 + 11
The mliston pair is 53,088 `xor_product` (57.3 %), 19,800 `product` (21.4 %), 5,952
`multi_div`, 4,848 restore/pay, 5,832 `fwalk`, 1,536 `divide_deferred`, 1,224
`jet_prefix`, 384 `scalar_div`. 4b’s 70,663 is 42-block GF(2^12) multipliers plus
Forney; the excess is the **8-cell CRT/interpolation product schedule**, not one
redundant step. No single function is ≥10k reclaimable; the largest isolated piece is
the 5,400 reverse excess.

## 3. Boundary probe (`mliston key_fwd` vs `4b 03`)

- 2,048 valid DQI syndromes + MBUC E bits from the official sampler.
- mliston key_fwd cut at `@stage:enter:finish_fwd`: Q **889**, 2,048×889 state (3.8 s).
- 4b stage 03: `registers` + `lambda_selector` + `classical_decoder_entry` +
  `quantum_decoder_to_field_1`: Q **900**, 2,048×900 state (4.7 s).
- Test: is one full boundary state an **affine GF(2) function** of the other?
  Augmented Gaussian elimination on 2,048 samples (constant column included):

| direction | output bits | inconsistent bits | rank |
|---|---:|---:|---:|
| mliston → 4b | 900 | **864** | 865 |
| 4b → mliston | 889 | **864** | 865 |

Only 36/25 bits are affine-linear (a small shared subspace); 864 are not. **No
0-Toffoli Clifford/CX/SWAP/affine basis bridge exists at this boundary.** A word-level
12-bit basis/permutation map is a special case of this test, so it is ruled out too;
the 17-word Bezout/locator decoding is unnecessary for the refutation.

### Path A arithmetic correction
- 4b `04..12` = 318,972 − 90,766 − 109,515 = **118,691** (includes 05 `field_1_to_field_2`
  2,893 and D16 850). The prompt’s 115,798 omits 05.
- Hybrid static = 90,647 + 118,691 + 106,143 = **315,481**; at Q900, mean ~312,672,
  cost **301.70e9** = **−1.09 % vs 4b** (GM +0.36 %, ~33.38), not 298.8e9 / 2.0 % /
  Top 9. Omitting 05 would give 312,588 static / ~299.0e9, but 05 is a required field
  transition.
- Q889/890 is not supported: the 4b stage-03 peak is 900; the 07/09/11 finish uses
  900Q work wires and 10 D16 scratch wires. A basis bridge cannot pack it into 889Q;
  atlas H080/H084 already price Q888/Q889 as structural.

## 4. Path B assessment
The ≥10k lever is the interpolation/product count: `xor_product` 53,088 (57.3 %) +
`product` 19,800 (21.4 %). A 10k cut needs ≥20 % of the xor_product pair or a cheaper
CRT/interpolation schedule (e.g. fewer than 8 cells, shared product banks, a different
terminal). No such source replacement exists in the current builder; the 5,400 reverse
excess is the only isolated, <10k target. No Path B prototype was built this turn.

## 5. Files / commit
`README.md`, `main.py`, `kernel-metadata.json`, `artifacts/results.json`,
`artifacts/kernel/summary.json` (v5). Committed locally on `codex/dqi-research`;
no `.kmb`/`.kmx` downloaded; no GPU.

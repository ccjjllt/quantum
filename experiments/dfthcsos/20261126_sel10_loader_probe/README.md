# `20261126_sel10_loader_probe` — validating the sel=10 loader-T model on a real (9,105,46,7) word table

**Status: model premise validated; real central estimate T ≈ 2,231 T/pass (inside the
2,158–2,603 model range, −32.5% vs v22 3,306).** No gate-list synthesis was produced: the
existing v21/v22 "loader builder" is a *plan decoder* (it needs the offline product plan),
so the products here are the model's mass-scaled count, not a synthesized circuit.

- Compute: **local only, arithmetic** (merge + ANF over 1021 bits, 0.4 s). No GPU, no Kaggle
  kernel (the run is tiny, well under the "1 kernel if heavy" allowance).
- Verification level: (a) exact GF(2) census of the real table + model calibration.

## 1. Realistic sel=10 word table (9,105,46,7)
From v22's (9,127,46) `U,W` (`/tmp/v21_sub.npz`; v22 differs only at dead words):
- SVD-merge `B=127 → 105` (`merge_seed.merge_down`) + exact least-squares re-fit of `W`
  (`ls_weights`); pair-metric damage 877.3 mHa (accuracy irrelevant here, statistics only).
- `signed_words` (official signed-gauge 7-bit encoding, `encode.signed_angles`): two-body
  rows (945) + the 76 one-body rows → table **(1021, 75)**, words 0…127.
- Shape: 1021 rows → **sel=10** (10 address bits, 1024 cube), **64 banks × 16** lows,
  ancilla cap `128 − 10 − 35 = 83` (vs 82 at sel=11) → the 82-cache architecture fits.

## 2. Measured census (the model's premise)
30 alive columns/batch (bit 6 omitted), standard Möbius ANF mass:

| k | mass sel=11 | mass sel=10 | ratio | rank 11→10 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 30,554 | 15,312 | 0.501 | 46→45 |
| 1 | 30,792 | 15,372 | 0.499 | 41→40 |
| 2 | 26,746 | 15,128 | 0.566 | 41→40 |
| 3 | 26,542 | 15,320 | 0.577 | 41→40 |
| 5,7,11 | 30.7k | 15.3k | 0.499–0.500 | 41→40 |
| interior 4,6,8,9,10,12,13,14 | 26.5–26.9k | 15.1–15.3k | 0.562–0.579 | 41→40 |

**Aggregate mass ratio 0.5457** (class-A batches ≈0.50, interior ≈0.57). The function-space
rank barely moves (41→40), so the halving is an address-width (ANF-mass) effect — exactly the
model's mechanism. (The earlier "538,020/525 = 1,025" anchor is the same convention to ±9%.)

## 3. Model T from the measured ratio
Anchors: v22 family **1,763 products + 1,527 caches** (measured), 77 banks.

| quantity | model lo | **measured estimate** | model hi |
| --- | ---: | ---: | ---: |
| products `1763 × ratio` | 890 (×0.5) | **962** (×0.546) | 1,335 (×0.75) |
| caches `1527 × 64/77` | 1,269 | **1,269** | 1,269 |
| **T/pass** | 2,158 | **≈2,231** | 2,603 |

So the sel=10 estimate is **2,231 T/pass** (inside the model band, +3.4% over the lo bound,
**−32.5% vs v22's 3,306**): products −45%, caches −17%, ancilla cap 83. The model's `×0.5`
lo bound is slightly optimistic; `×0.55` is the measured value.

## 4. Caveat — what "real synthesis" would add
The v22 plan builder decodes a PACK (feature parities `U,V`, masks `M`, readout `R`); it does
not synthesize a plan from words. A real gate-list build for the sel=10 table therefore needs
the offline product search (Block-1/2 planted elements) — the same unshipped search that was
the blocker in Turns 6–9. The number above is the model **calibrated by the actual table's ANF
mass**, so it validates the model's premise and range but is not a verified circuit count.
The 83-ancilla cap and 64-bank feature count are exact.

## 5. Files
| file | role |
| --- | --- |
| `sel10_probe.py` | merge seed + `signed_words` + ANF/rank census + model T |
| `w_sel10.npy` | the built (1021,75) 7-bit sel=10 table |
| `README.md` | this record |

Reproduce: `python3 sel10_probe.py` (needs `/tmp/v21_sub.npz`).

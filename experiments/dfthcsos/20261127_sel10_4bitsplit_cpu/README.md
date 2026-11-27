# `20261127_sel10_4bitsplit_cpu` — decisive CPU gate for `sel=10`: the shipped 4-bit-split loader compiler measures **3,924 T/pass** (gate 2,650) → **FAIL**

**Verdict: REFUTED on CPU, no GPU needed to decide.** The shipped `billedenfield/vqcc-generator-line-sources`
4-bit-split all-helper compiler, address-generalised to `sel=10 (1021,75)` / 64 banks, compiles the real word
table to **3,924 T/pass** (`T_total = 6,042 + 2·3,924 = 13,890`), officially verified on all 1,021 addresses
(forward **and** reverse, 8 shots each). Its own `sel=11` table compiles to **4,070 T/pass**, i.e. this compiler
is *not* the 3,305/3,357 lineage, and the analytic floor of its 5×3-block architecture on `sel=10` is
**3,270–3,315 T/pass even with perfect cuts** — above the 2,650 gate by ≥ 23 %.

- Kaggle CPU `qingyu1232/qcc-chem-sel10-4bitsplit-20261127` **v4 COMPLETE** (no GPU, internet off, 15.6 min).
  Outputs in `kernel/out/`.
- Dataset: `billedenfield/vqcc-generator-line-sources` (12.9 MB, Apache-2.0) attached as `dataset_sources`.

## 1. What the shipped compiler is (and is not)
Decoded `dfthcsos_source/{plans,compiler,submission.npz}` (its own submission, `λ_eff = 46.9073`):
`T/pass = 2,945 products + 15·(69 high-cache + 6 low-cache) = **4,070**` (`ANGLE` Toffolis 4,074 incl.
`ANGLE_0`'s window plan). It is an **8-bit-word, coded** compiler: 15 low monomials × 35 output bits
(`5 words × 7 bits`), **5 blocks of 3 low coordinates**, forced payload relations in a *coded* low basis
(`rank74 coded basis`), the 5 helpers `bit6^bit7` made separable by the plan's 12-row literal padding
suffix, and a 69-AND high-address cache. **Its cost law** (exact, verified on all 15 shipped plans):

```
products = (525 − Σ cuts)/2 ,  T_loader = products + (banks−1) − log2(banks) + cache
```
On its own `sel=11` geometry the annihilator bound is `Σ cuts ≤ 150`, and the shipped k=8..14 plans reach 147
(products 189, T 264 — i.e. the search saturates the bound). **It never reaches 3,357** (`maoxin123`'s number,
which uses a different 98-low-coordinate scheme that this dataset does not ship).

## 2. Address generalisation to `sel=10`
`1021 = 76 + 9·105` rows → 63×16 + 13 → **64 banks**, 6 high bits, `ceil(log2 1021) = 10` selection qubits.
`sel10_compiler.py` re-derives `complete_words`, `cross_tensor`, `BlockPlan`, `top_down`, `greedy_add` and the
emitter for that geometry (`NOUT = 35`, `NDIM = 525` unchanged), importing the shipped
`parity_recover / transport_cuts / gauge_plan_fit / extract_matching / helper_coordinates / low_helper_cache`.
The real table is **7-bit** (`max = 127`, no free bit 7) and its `bit6^bit7` helpers are 5/5 non-separable, so
the coded 6-AND helper cache is unavailable: the uncoded path builds the 15 low monomials with **11 ANDs** and
uses 7-qubit word registers (10 selection + 35 word + 57 high + 11 low = **Q = 113 ≤ 128**).

## 3. Measured result — official `dfthcsos` simulator
All 15 `.kmx` compiled and simulated with `recover_words_from_circuits` (1,021 addresses, 8 shots, forward and
reverse) and `angles_costs`:

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| products | – | 194 | 192 | 191 | 193 | 192 | 192 | 191 | 191 | 193 | 190 | 192 | 193 | 194 | 193 |
| **T** | **281** | 262 | 260 | 259 | 261 | 260 | 260 | 259 | 259 | 261 | 258 | 260 | 261 | 262 | 261 |

| quantity | measured |
|---|---:|
| `recovered_words_match` (all 1,021 rows, load **and** unload) | **True** |
| **T/pass** (official `toffoli_per_pass`) | **3,924** (= static sum exactly) |
| Q (selection / persistent / temporary) | **113** = 10 / 35 / 68 (≤ 128) |
| `hT` (9,105,46) | 6,042 |
| **`T_total`** | **13,890** |
| v27 `T_total` (sel=11) | 13,110 → **+780 T, +5.9 % worse** |
| break-even `λ_eff` vs v27 | **44.28** |

`k=0` uses the loxigicck tensor compiler (281 T, 8.5 s, same register layout): the shipped 5×3 planner
**provably stalls on the batch-0 tensor** — on 8 screened partitions the greedy ends at `span = dim − 6`
(70+ drops, 30–60 s each), so no feasible plan exists in that architecture (the shipped design likewise gives
`ANGLE_0` a special 4-window plan).

## 4. This is a floor, not just a measurement
For the shipped architecture on `sel=10` the maximum cut space is the block annihilator:
`Σ cuts ≤ 5·(105 − rows)` = **210** (63 high slices) or **215** (62 slices + padding solve). Hence

```
products ≥ (525 − 210)/2 = 157.5  →  T_loader ≥ 157 + 57 + 6 = 220  →  T/pass ≥ 3,300
(hmax = 63: 155 products → T_loader ≥ 218 → T/pass ≥ 3,270)
```

so **2,650 T/pass is unreachable by ≥ 23 % inside this compiler family, regardless of search quality**; the
measured 3,924 (products ≈ 192, cuts 137–145) is simply what the shipped greedy reaches. Escaping the floor
requires a different low-coordinate system (maoxin's 98 low coordinates), which is not shipped — and even that
scheme, extrapolated at v27's 1.72 products/bank, lands at ≈ 82 + 109 = 191 T/loader ≈ 2,865 T/pass, still
above the gate.

## 5. Score consequence
`score ∝ λ_eff · T_total`. At `T_total = 13,890` the shape needs `λ_eff ≤ 44.28` to match v27; the measured
`(9,105,46)` continuous values are **49.93** (at 37.5 mHa) and **58.65** (`b105-long`, 20.38 mHa). The shape is
a **net loss on both legs**: worse cost (+5.9 %) and a `λ` penalty (+6.4 % at best). No GPU run can change this:
the loader cost is now measured on CPU and the accuracy line is already closed.

## 6. Verification level
**(b)**: all 15 circuits synthesised and checked with the official `recover_words_from_circuits`
(load + unload over 1,021 addresses, 8 shots each) and `angles_costs` (T/pass, qubits). No `.kmb` candidate is
adopted (the shape is rejected), no chemistry `verify` (the table is the 37.5 mHa probe), nothing at (c)/(d).

## 7. Files
| file | role |
|---|---|
| `sel10_compiler.py` | address-generalised planner + emitter (coded/uncoded paths), `greedy_add` fallback |
| `bound_analysis.py` | shipped-plan cost, annihilator floor on sel=11/sel=10, helper-code audit |
| `build_kernel.py`, `build_kernel2.py` | assemble `kernel/main.py` (table + module + loxigicck k=0 source) |
| `kernel/{main.py,kernel-metadata.json,out/*}` | Kaggle v4 COMPLETE log, summary JSON, module snapshot |
| `kernel/out/sel10_4bitsplit_summary.json` | per-loader products/T/Q, official costs, gate flag |

## 8. Recommendation
**Close the `sel=10` shape line. Do not request GPU for it.** The cost prize assumed gp17-style loader
*product halving* (2,231 T/pass); the best shipped architecture gives 3,924 (+76 %), its architectural floor is
3,270, and the chemistry leg needs `λ_eff ≤ 44.3` against measured 49.9–58.7. Remaining CPU-viable work is the
v27/sel=11 line (dead-word + planted-element search, already at its floor).

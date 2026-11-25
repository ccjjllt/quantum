# 20261125_loader_c4 — ThemBones native 7-bit C4 loader compiler swept on the v17 words

**Status: decisive negative.** The ThemBones compiler (`chem/tools/chem_c4_build.py`, dataset
`danishlynxthembones/vqcc-thembones-milestone-generators`) compiles *valid* loaders for the
v17 interior tables (official-simulator chain check PASS) but every one is **7–17 CCX longer**
than the v17 circuit it would replace, and the five class-A tables (k = 0,1,5,7,11) are **not
buildable** by the generic C4 path with any plan/mode/seed we tried. Per-batch splice total =
**3,333 T/pass = the v17 base**, so no official verify was run.

Kernels: `qingyu1232/qcc-chem-loader-c4-20261125` v1 (COMPLETE, 12 min) and v2 (COMPLETE,
51 min). Sources `main.py`, `kernel-metadata.json` (v2 = the last push). Logs/summaries
`run_v1.log`, `c4_summary.json`, `run_v2.log`, `c4b_summary.json`.

## 1. Setup

- Base: v17 `submission.zip` SHA-256 **`1fa6dca491e0a1bd907f44e63f5cf3c69a6c10548bfe60d60244a3377cbecda2`**,
  static T `[245,240,215,215,215,240,215,240,209,215,215,240,215,209,205]` = **3,333**, Q=128.
  Its `submission.npz` carries `angle_words` (1219,75), `W` (9,127,46), `tree_edges` (75,2).
- Both tables (v17's and ThemBones' `chem/table/asm_words.npz`) have the *same* word gauge
  statistics: bit6==bit5 for 75.06 % of words (deltas: 98.3 %), words in [0,127].
- Compiler invocation inside the kernel (dataset mounted, tools copied to /tmp):
  `CHEM_BROT=7 CHEM_HB=77 python -I chem_c4_build.py <v17 submission.npz> --k K --plan P
  --modes M --seed S --emit DIR` (one circuit per run; 2–20 s, one plan times out at 300 s).
- Sweep: 5 configs in v1 (modes `reg,tie3` / `tie3,reg` / `reg,reg` / `tie3,tie3`, seeds 0/1),
  4 configs in v2 (default + plan `5,6,7:…` + plan `…:3:0` + `C4_DROP=1`).
- Semantic check: official simulator, `[v17_0 … v17_{k-1}, candidate]`, compare batch k with
  the v17 words (8 shots/address). Note: the `loader_ir`-based check used in v1 reports
  "words differ" for all c4 circuits — the *official* simulator is the ground truth and it
  says the interior c4 circuits are **correct**; the v1 check was simply the wrong oracle
  for this emitter.

## 2. Results (v17 words)

| k | v17 T | best c4 | config | ≤128 Q | official chain |
|---:|---:|---:|---|---:|---|
| 0 | 245 | — | all plans fail (rc=1) | – | – |
| 1 | 240 | — | all plans fail | – | – |
| 2 | 215 | 229 | A (reg,tie3) | 120 | **correct** |
| 3 | 215 | 232 | A | 120 | **correct** |
| 4 | 215 | 228 | H (C4_DROP=1) | 120 | **correct** |
| 5 | 240 | — | all plans fail | – | – |
| 6 | 215 | 232 | A | 120 | **correct** |
| 7 | 240 | — | all plans fail | – | – |
| 8 | 209 | 222 (v1 static) / 225 (v2 A, checked) | A/B | 120 | **correct** (v2 A) |
| 9 | 215 | 229 | B | 120 | not rechecked (v1) |
| 10 | 215 | 229 | A | 120 | not rechecked (v1) |
| 11 | 240 | — | all plans fail | – | – |
| 12 | 215 | 230 | D | 120 | not rechecked (v1) |
| 13 | 209 | 222 | A/B | 120 | not rechecked (v1) |
| 14 | 205 | 222 | A/B | 120 | not rechecked (v1) |

Every c4 circuit that builds is 7–17 CCX **worse** than the v17 loader for the same batch
(68-AND cache + 154–164 products vs v17's 82–83 caches + 123–132 products), and the class-A
tables cannot be closed by this engine (their own build records use dedicated per-batch
search directories for k=0,1,5,7,11, i.e. the generic C4 closure is known not to close them).
Q = 120 ≤ 128 everywhere (angles temp 74, still below the 287 heuristic budget, so Q_total
stays 405 and cost is T-only).

Their own shipped family in the dataset (`chem/loaders_kmx`, 263/251/223/… = **3,468** CCX)
and their own table (`asm_words.npz`, λ_eff 46.9487, cost 2.55393e8) are both worse than v17.

## 3. Consequence

Per-batch splice (keep v17 unless a *verified* c4 circuit is strictly smaller) gives
**3,333 T/pass**, identical to the base; **no official `dfthcsos.verify` was run**.
The chain/strict split is unchanged: chain = 3,333; the strict XOR-oracle fallback family
(3,549 T/pass class on the 3,334 base, level (c)) is untouched by this experiment.

## 4. What was learned

- The ThemBones C4 compiler is table-agnostic and does compile valid loaders for foreign
  (v17) words — it is a usable tool, but its cost model (one 68-AND cache bank, ~155
  products) is dominated by the gp17 layout (82–83 caches, 123–132 products).
- Class-A (lb=3-style, 144-cache) tables are outside its reach: every plan/mode/seed and
  `C4_DROP=1` failed to close k=0,1,5,7,11.
- No plan/mode/seed tried lowers any batch below the v17 count; the family stays at 3,333.

# `20261127_mliston_synth_closing` — closing dissection + ceiling bound (mliston 889Q `key_ret`)

**Verdict: the `+256 T/node` synthesis-closing premium is real, but it is already the *optimised*
construction and it is measured, for the first time, as an absolute block of `11,220 T` (33 × `340 T`).
`integrated_pipeline` rebinds `Synthesis.Arithmetic = gf24_nested_norm`, and the `npclose` lane
(dqi_close v11) already replaces that module's `emit_closing` with the norm-preserving body — so the
"port npclose to the synthesis closing" idea has no target: the sibling module `gf24_arithmetic` is
off-path (v1 proved it: 0 calls, byte-identical circuit). A stub build pins the ceiling: erasing the
whole block gives `322,464` static ⇒ `303.19e9` (**−0.61 % vs `4b572141`, +0.068 GM pts**), and
erasing it *plus* the `ext_closing` bucket gives `297.59e9` (−2.44 %, +0.275 pts). Those are bounds,
not candidates — the stubbed circuit fails 4096/4096 shots, exactly as it must.**

## 1. Kernels

| slug | ver | status | content |
|---|---|---|---|
| `qingyu1232/qcc-dqi-synth-closing-20261127` | **v1** | COMPLETE (~9 min) | `main_v1.py`: `np24` candidate probe (npclose→`gf24_arithmetic`) + a `tag` build that died on a missing `defaultdict` import |
| same | **v2** | COMPLETE (~11 min) | `main.py`: real-module instrumentation attempt (`tag`, failed) + `stub` ceiling bound (succeeded) |

Verification level **(b)**: official verifier at 4,096 shots. The `np24` build reproduced the adopted
base **byte-identically** (`dqi.kmb` sha `3c03fa53…`, static 333,684, 0/0 PASS) — an independent
confirmation that the pipeline reproduces mliston's circuit exactly. The `stub` build is a *bound* and
deliberately fails. Nothing here is a candidate or level (c). No `.kmb`/`.kmx` downloaded; the kernel
deletes them before exit and only `small/summary.json` was fetched.

## 2. The three facts that settle the turn

1. **The executed closing module is `gf24_nested_norm`, not `gf24_arithmetic`.**
   `integrated_pipeline.configure(..., nested_norm=True)` does `Arithmetic = gf24_nested_norm` and then
   `Synthesis.Arithmetic = Arithmetic`. v1 patched `gf24_arithmetic` (the module `fused_crt_synthesis`
   imports by name) and measured `{"replaced": 0, "kept": 0}` with a byte-identical `dqi.kmb` ⇒ that
   module never runs on this path.
2. **`npclose` is already applied to the synthesis closing.** `npclose.install(V7.P.Arithmetic, …)` with
   `--np 1` replaces `emit_closing` for unguarded records — i.e. exactly the 33 synthesis nodes. Its
   documented body is `99 + 42 + 84 + 36 + 60 + 15 + 6 = 342 T`; my stub measures **340 T/node**.
   ⇒ there is no unused norm-preserving closing to port. The `+256` differential is the *already
   optimised* closing minus the forward prefix's own share.
3. **Absolute size of the block = `11,220 T`** (not `8,616`): `stub` reports `{"stubbed": 33, "kept": 0}`
   and drops static `333,684 → 322,464`. The differential `8,616` is smaller because the *forward*
   prefix pays `2,604 T` that the closing does not (`11,220 − 8,616`).

## 3. Ceiling arithmetic (R = 1.1912605, Q = 889, mean/static = 0.998663)

| scenario | static | mean T | cost | vs `4b572141` | GM pts @33.259 |
|---|---:|---:|---:|---:|---:|
| mliston base (measured) | 333,684 | 333,238 | 313.737e9 | +2.85 % | −0.310 |
| **closing block erased** (bound) | 322,464 | 322,033 | **303.187e9** | **−0.61 %** | **+0.068** |
| closing + `ext_closing` erased (bound) | 316,514 | 316,091 | 297.593e9 | −2.44 % | +0.275 |

Break-even vs `4b572141` at Q889 is mean T ≤ **324,003** (−9,235 T). The closing block (11,220 T) is the
**only single object in `key` that is individually larger than the deficit** — so it is the right target
in principle — but a *perfect* closing still only buys +0.068 pts, and no construction is known that
beats the installed norm-preserving body.

## 4. What was attempted and what failed (honest record)

- `np24` (port the norm-preserving closing to `gf24_arithmetic`): **no-op by construction** — the module
  is off-path (§2.1). Build succeeded, circuit unchanged, 0/0 at 4,096 shots.
- `tag` (sub-stage counters inside the real closing): **build failed twice** — v1 on a missing
  `defaultdict` import in the generated component patch (fixed), v2 at ~7 s inside `rebuild.py`'s
  sandbox with no captured stdout (the driver records only `exit_code`/`argv`). Most plausible cause is
  one of the `tower_inverse.*` helper wraps (they are called with keyword arguments from cached
  helpers). **Not retried** — the composition it would have produced is already documented in
  `npclose.py` (99/42/84/36/60/15/6) and the *total* is measured by the stub, which is the number that
  matters for pricing.

## 5. Files / commit

`main.py` (v2), `main_v1.py` (v1), `kernel-metadata.json`, `artifacts/v1_summary.json`,
`artifacts/v2_summary.json`, `artifacts/v2_tag_build.log`. Committed locally on `codex/dqi-research`
under `experiments/dqi/20261127_mliston_synth_closing/` only. No push, no submission, no dataset/model,
no GPU, no `.kmb` retained. `finish_fwd`/`finish_ret` untouched (owned by `qcc-dqi-890rev`).

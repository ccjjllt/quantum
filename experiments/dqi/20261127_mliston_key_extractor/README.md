# `20261127_mliston_key_extractor` — mliston-889Q `key_fwd`/`key_ret` dissection & flag probes

**Verdict: the `key_ret − key_fwd = +15,496 T` asymmetry is now exactly decomposed and it is
structural, not switchable. It is `synthesis closing +8,616` (a uniform `+256 T` on every one of the
33 synthesis nodes), `ext_closing tail +5,950` (return-only), `end node +1,284` (a `7,580` gross return
guard that already re-finances `6,296` of itself by making the reverse end-node cheaper), and the
extractor node chain is **symmetric to 0.3 %** (`−161`). Turning off either return-side flag is a net
`−425 T` / `+297 T` and **fails the verifier**, so no knob-level cut exists; and because mliston sits
`+2.85 %` above `4b572141`, *partial* cuts are worthless — the lane only pays if ≥9,235 T goes, and the
full 22,146 T premium is worth `292.9e9` (−3.98 % vs 4b, ≈ +0.45 GM pts).**

Owner scope respected: only `key_fwd` + `key_ret` + key-stage width. `finish_fwd`/`finish_ret` were not
analysed (they appear here only as the untagged `92,664 T` bucket, which *confirms* Turn 15's
`43,632 + 49,032` and therefore that this build is the same circuit).

## 1. Kernels

| slug | ver | status | what |
|---|---|---|---|
| `qingyu1232/qcc-dqi-mliston-key-audit-20261127` | **v1** | COMPLETE (~35 min) | `main_v1_ledger.py`: 3 tagged builds + exact tape ledger (`base` reconciles: 333,740 = 333,740) |
| same | **v2** | COMPLETE (~37 min) | `main.py`: source-text flag probes `ripple0` / `carry0` / `combo` + 4,096-shot verifies |

Verification level: **(b)** — official verifier at 4,096 shots on real `dqi.kmb` builds (base reproduced
Turn 15 exactly: Q 889, static 333,684, mean T 333,238.21, 0/0). No 102,400-shot run, so nothing here
is level (c). No `.kmb`/`.kmx` was downloaded; both kernels delete their large artefacts (v2 also
cleans up before exit, and only `small/summary.json` was fetched).

## 2. Exact sub-stage ledger (v1, `full.kmb`, reconciling to the op)

| sub-stage | `key_fwd` | `key_ret` | Δ |
|---|---:|---:|---:|
| extractor / key **node chain** (16 paired nodes, incl. `single_00`) | 56,116 | 55,955 | **−161** |
| **synthesis** (33 nodes: `emit_prefix` vs `emit_closing`) | 27,552 | 36,168 | **+8,616** |
| **end node** (fwd `SE.forward`, ret `SE.reverse` + `ripple`) | 6,764 | 8,048 | **+1,284** |
| **`ext_closing` tail** (return-only: `inverse_closed` + `repay_source_masks` + carry) | 0 | 5,950 | **+5,950** |
| public geometry (`Public.emit` fwd / uncompute) | 192 | 0 | −192 |
| gauge prefix/return | 23 | 22 | −1 |
| **total** | **90,647** | **106,143** | **+15,496** |

**Answer to “WHY +15,496?”** — three named mechanisms, additive to the op:
`+8,616 (synthesis closing) + 5,950 (ext_closing tail) + 1,284 (end node) − 161 (node chain) − 193 (public/gauge) = +15,496`.
The natural hypothesis (“the reverse EEA recomputes more”) is **wrong**: the 120 paired double-nodes are
the *same* arithmetic in both directions (55,955 vs 56,116). The premium is (i) the per-node *closing*
of the synthesis chain, (ii) one tail block that pays node-0's inverse and all outstanding source masks
at the very end, (iii) a return guard.

**Fine structure that makes it actionable**
- Paired double-node schedule: node *a* costs `≈ 1,070 + 362·(a−1) T` (measured ramp 1,436 → 6,054 over
  nodes 2→15). One `old_double` = `2 halves × ~4 GF(2^12) mults × 42 T ≈ 362 T`, i.e. mliston's key
  stage is built from **120 pair-walk doubles + 16 singles**, not from long homogeneous chains.
- Synthesis: `prefix_i = 1,512 − 42·i` and `closing_i = 1,768 − 42·i` T (`i = 0..32`) — the closing is
  **exactly +256 T on every node, independent of node size**, i.e. a fixed per-node phase/pair-record
  payment (6×42 + 4), not a size-dependent recomputation.
- `ripple` is **gross 7,580**, but with `RIPPLE=False` the deferred old-P masks move back into
  `Synthesis.emit_closing`, so the *net* is only **425 T** (v2 measurement). It is not a 7.5k target.

## 3. Flag probes (v2, source-text flips — env vars cannot reach the build: `rebuild.py` runs `env -i`)

| variant | Q | static | Δ static | 4,096-shot verify | mean T |
|---|---:|---:|---:|---|---:|
| base (v1) | 889 | 333,684 | — | **PASS 0/0** | 333,238.21 |
| `RIPPLE = False` | 889 | 333,259 | **−425** | **FAIL** | — |
| `CARRY_ERASE = False` | 889 | 333,981 | **+297** | **FAIL** | — |
| both | 889 | 333,556 | −128 | **FAIL** | — |

⇒ both return-side flags are **correctness-required** (the ripple guard is the mechanism that fixes the
“`t = 17` declared failure”, `FIRST_TEST = 19`; `carry_erase`/`carry_rebuild` is a *saving*, not a cost).
No clean cut ≥2,000 T exists at flag level. (v1 also proved the environment route is dead: all three
env-var “variants” built the byte-identical base — `env -i` in `rebuild.py`.)

## 4. Width (`< 889Q`) — key stages are NOT the constraint; hand off

`num_allocated_qubits` recorded at every tag: **`key_fwd` peak 865** (`sub_confluent_prefix_node_09`),
**`key_ret` peak 866** (`sub_end_node_return`), whole-build peak **866**. The circuit is `Q = 889`, so the
23 qubits above 866 are allocated **outside** `key` (scan/finish). Therefore **no `key`-stage change can
move Q below 889** — key would have to fall to ≤866−23 to matter, which it already satisfies. The
`<889Q`/`877Q` objective is entirely the finish owner's; the useful hand-off number is
**“key needs 840 + 26 = 866, finish must come down to ≤877 with ≤37 transient”**.

## 5. Pricing (R = 1.1912605, 889 Q; 4b reference 305.041647e9)

| scenario | mean T | cost | vs 4b | GM pts @33.259 |
|---|---:|---:|---:|---:|
| mliston base (measured) | 333,238 | 313.737e9 | +2.85 % | −0.310 |
| − ripple only (−425) | 332,813 | 313.337e9 | +2.72 % | −0.296 |
| − synthesis premium only (−8,616) | 324,622 | 305.625e9 | +0.19 % | −0.021 |
| − ext_closing only (−5,950) | 327,288 | 308.135e9 | +1.01 % | −0.112 |
| **− (synthesis premium + ext_closing) = −14,566** | 318,672 | **300.03e9** | **−1.64 %** | **+0.18** |
| − whole 22,146 premium | 311,092 | 292.89e9 | −3.98 % | +0.454 |

Break-even vs 4b at Q889 is **mean T ≤ 324,003 (−9,235 T)**: every partial cut below that line is worth
*nothing* (mliston stays worse than `4b572141`). This is why the lane must be judged on the full 22k.

## 6. Chain / multiplier census (question 2b)

- No homogeneous chain exists to extract: the key stage is `120 doubles + 16 singles` with a triangular
  cost ramp, whereas `4b572141`'s key half was 61 fused `k×42` chains (56,310 T). **H066 double-node
  homogeneous extraction has nothing to fuse here** — the doubles are already the fused unit, and each
  is already a *pair* sharing one hoisted product (`hoist_block`, `J_A`/`J_B` joint kernels).
- Multiplier content of `key_fwd`: node chain 56,116 T ≈ **1,336 GF(2^12)-mult equivalents**, synthesis
  27,552 T ≈ 656, i.e. ~2,000 mult-equivalents for the whole key equation — consistent with a
  half-gcd-class schedule, and no ≥2k T sits in a single multiplier family.

## 7. Files / commit

`main_v1_ledger.py` (v1 driver), `main.py` (v2 driver), `kernel-metadata.json`,
`artifacts/v1_summary.json` (full ledger), `artifacts/v2_summary.json`, `artifacts/v{1,2}_kernel.log`.
Committed locally on `codex/dqi-research` under `experiments/dqi/20261127_mliston_key_extractor/` only.
No push, no submission, no dataset/model, no GPU.

# 2026-11-24/25 invsqrt: ThemBones `src_dq18c` generator — m9dev fix, cap sweep, squeeze

Kernels (all private CPU script kernels):
* `qingyu1232/qcc-invsqrt-src36-20261124` v3 — COMPLETE, 746.7 s: environment fix,
  control pipeline, 9-variant cap sweep.
* `qingyu1232/qcc-invsqrt-src36-squeeze-20261124` v1 — see §6.
Code in this dir: `build_and_sweep.py` (v3 kernel), `squeeze_them.py` (v2 kernel).

## 1. What the generator is, and what the earlier cap probe got wrong

The 37Q public baseline `6b592145` (`d2148a7c` lineage: rithvik → varianceofx →
prvsiyan) is **not** produced by this generator. The ThemBones `src_dq18c` pipeline
(`tools/f9_i1_stack.sh q18`, on `src_s18_srcM` + the staged q18 program
`prog/dq18c.staged.json` + `cfg_M.json` + `data/r59b0/angles.json`) produces their
own milestone file `b196lend` (`c639a045…`), which the team measures at
**39 wires, C = 1,616.80** (mean Toffoli 1,379.374 + 237.42 rotation equivalent)
→ score **63,055**. So `cap=37` in this generator means "plan at cap 37", not
"the public 37Q circuit".

Two concrete blockers found earlier and fixed here:

1. **`s18/cub/m9dev.json` missing.** The cfg key `_fc18m9` points at an optional
   device file that the dataset does not ship. The team T7421 eligibility driver
   (`leotang09/vqcc-t7421-eligible-generators:vqcc_eligible.py`, `build_invsqrt`)
   pops that key ("m9dev device off") and skips the two comparisons against the
   published `.kmx`. Reproduced exactly; the fix costs only **+0.5 C** (see §2).
2. **Wrong entry point.** The earlier probe called `src_dq18c/invsqrt_fc_g8.py`
   directly with a patched `cap`. The real chain is `f9_i1_stack.sh` (cp source →
   `s5_inv_h1end_genpatch.py` → cfg from `cfg_M` + q18 stub + `cfg_b312g`'s
   `r91_splitdebt` → `r64_inv_stack_xcrun.py emit` → xpair → relabel → P1 affine
   pass → post-chain → R91 split-debt carry). Each stage is all-input checked.

Environment that works on Kaggle CPU: python 3.13.18, numpy 2.1.3, scipy 1.16.3,
numba 0.61.2 (preflight `import numba, numpy, scipy, kickmix` OK), one core,
`HOME` remapped, `taskset -c 0`, `PYTHONDONTWRITEBYTECODE=1`.

## 2. Control run: the generator builds and verifies (official, all x)

Full pipeline `bash tools/elig_inv_stack.sh q18 el prog/dq18c.staged.json 0`,
608 s (the record's 1,088 s includes the two published-file comparisons that the
eligibility patch removes):

```
emit            39->40 wires, toffolis_exp 1401.88 (record: 1401.88)
width step      wires before 40, peak busy 39, labels after 39
P1 affine pass  expected Toffoli-class 1430.5 -> 1411.5 (19 sites); fair-coin 1411.5 -> 1408.5 (-3)
                T-type Z_POWs folded: 1 (T -1)
R91 b312 carry  installed: Toffoli-like 1408.5 -> 1379.374 a shot, 39 wires
final           ops 24,894, qubits 39, sha256 e2787831e1d4ce3abe19c4e7e634a7329cbb526244c98bb3cc36748156b20793
```

Official verifier, 1 pass over **all 3,133,452 x**, 65.5 s:

```
PASS  score 63,074.76240947754   toffoli_equivalent 1617.3016002
      toffoli_count 1379.8806782   t_count 3.0   rotation_count 33   eps 2.679e-13
      worst 0.9995545416459666 @ x=89   39 qubits   ops 24,894
```

So the device-off rebuild is **C = 1617.30 vs the team's 1616.80 (+0.5)** and
scores 63,074.76 at 39 wires. It is a *different* file from `b196lend`
(sha differs) because m9dev is off and the published-file proofs are skipped;
its correctness is attested by (a) every pipeline stage's all-input check
(state, Z-phase on 4 transcripts, every Z_POW) and (b) the official 1-pass PASS.

Note: the emit's own `toffolis_exp` and the pipeline's expectation model are the
trustworthy numbers here. A naive `0.5^(PUSH depth)` estimator over-counts by
~28 on this circuit (1408 vs 1379.88) because the nested conditioned blocks are
not independent; use the official or the pipeline's model.

## 3. The width ladder, priced at the measured C

Holding C = 1617.30 (i.e. *free* width reduction):

| wires | score = Q x C | vs baseline 60,927 |
|---|---|---|
| 39 (measured) | 63,074.8 | +3.5 % worse |
| 38 | 61,457.4 | +0.87 % worse |
| **37** | **59,840.1** | **-1.78 % (ratio +1.81 %)** |
| 36 | 58,222.8 | -4.44 % |

Break-even budget against the baseline: at 37 wires `60,927/37 - 1617.3 = +29.4`
toffoli-equivalent may be added; at 36 wires `+75.1`; at 38 wires the budget is
negative (-2.9). So **38 wires is worthless**: this generator needs a 2-wire cut
(39 -> 37) and <= +29 C to win, or a 3-wire cut to win comfortably.

## 4. Cap / scheduling sweep: 9 variants, 8 fail, 0 reach 38

Probe = `r64_inv_stack_xcrun.py emit` with a patched cfg, then `xpair`,
`inv_i39_relabel.py` (all on the patched source and cfg of the control run):

| variant | what changed | result |
|---|---|---|
| control_emit | none | 40 -> **39** wires, toffolis_exp 1437 (naive model) |
| cap38 | cfg `cap=38` | **FAIL** `no schedule within 1 temporaries` (`invsqrt_fw_chiprog.py:499`, `max(1, c.cap-c.live)`) |
| cap38_r23n38 | `cap=38`, `_fc16r23n=38` | same FAIL |
| tags38 | `I39_CAPS=H1,DIV1,DIV2,END=38` | same FAIL |
| tags37 | `I39_CAPS=H1,DIV1,DIV2,END=37` | same FAIL |
| h1_38 | `I39_CAPS=H1=38` | same FAIL |
| end38 | `I39_CAPS=END=38` | **FAIL** `invsqrt_fk_epN.py:121 feature` (`ep.lanes.get()`) |
| main2_38 | `I39_CAPS=MAIN2=38` | **FAIL** `invsqrt_fc2_k4fuse.py:687` -> `invsqrt_fc17_skipe.py:525 r24_block` |
| r23n38 | `_fc16r23n=38` | **FAIL** `invsqrt_fc17_skipe.py:660 chk` assertion |

Interpretation: the emit's own peak is `cap + 1` (the chip-program scheduler is
always handed `max(1, cap - live)` temporaries, so a block that fills its cap
still emits one wire above it: cap 39 -> 40 emitted -> relabel 39). Every block
is planned *exactly* at its cap, so any cap reduction immediately breaks an
assertion (`live <= cap`, or the scheduler's 1-temporary requirement, or the
row-23/24 block's internal check). The 39-wire width is enforced by construction:
**37 wires needs a rewrite of the block planners (more temporaries per site at a
lower cap), not a configuration knob.** This is the quantified closure of the
cap route.

## 5. Why the width cut is worth it at all: the arithmetic is 26 C cheaper

ThemBones mean Toffoli (39 wires) = 1,379.88 vs the public 37Q circuit's 1,406.31:
-26.4. If that arithmetic could be laid out in 37 wires at <= +29 C it would
score 59,840 (-1.78 % cost, ratio +1.8 %, GM +0.6 %). At 36 wires, GM +1.5 %.

## 6. Squeeze attack on the 39-wire generator output: no child

`qcc-invsqrt-src36-squeeze-20261124` v1 (COMPLETE, 1,140.5 s): rebuild the
39-wire output, measure its *true* peak width with the independent P1 tool, then
squeeze 39->38 and 38->37 with `SQ_P1=1` (one-CCX rebuilds). Rationale: two
drops at <=1 CCX each cost <=2 C, deep inside the +29.4 budget, and the
ThemBones tape is 2.4x shorter than the public one.

True peak width (value occupancy + optimal interval colouring, `invsqrt_pp_width.py`):

| circuit | declared | true peak | ops at peak | width >= 38 | width >= 37 |
|---|---|---|---|---|---|
| generator final | 39 | **39** | 2,498 of 24,894 (ops 2,870-22,043) | 6,074 | 10,415 |
| generator emit (pre-relabel) | 40 | 40 | **5** of 26,185 (ops 9,327-10,130) | 6,423 | 10,706 |

So the 40->39 relabel already removes a wire that is live at only 5 ops, and the
true 39 is a genuine 2,498-op plateau, not a relabel artefact.

Squeeze 39->38 (`SQ_P1=1 SQ_MAXCCX=45`, 239.6 s, rc 0):

```
drops found with exact rebuilds all over the tape (e.g. wire 14, 158 ops, relation (0,[5,29],(5,13));
wire 20/32/38, 2-29 op stretches, quadratic relations like (0,[],(32,37)))
uncovered relief ops (first 20): [5344, 5345, ..., 5384]
NO CHILD: the target width needs drops with nonlinear rebuilds
```

i.e. the same wall as the public 37Q circuit: the 39-wide plateau cannot be
covered by affine / one-CCX rebuilds, so 38 (and therefore 37) is not reachable
by the tool. The route is closed for both circuits.

## 7. Verification level

* (a) static analysis of the dataset + the sweep table above;
* (b) full-x (3,133,452-shot) official 1-pass PASS on the device-off 39-wire
  generator output (`e2787831…`, score 63,074.76) and on every squeeze child if
  produced; the pipeline's own all-input equality checks at each stage.
* **No (c)**: nothing here is the 200,540,928-shot benchmark, and no candidate
  beats 60,927 yet.

## 8. Next step

1. If the squeeze yields a 37-wire child with C <= 1646.7, run the full 2-salt
   200,540,928-shot verification (~5.2 h in one kernel) and it is a real
   candidate (-1.8 % C, GM +0.6 %).
2. Otherwise the only route with money on it is the block-planner rewrite:
   make `r24_block` / `chiprog.table` / `block23` accept a lower cap by giving
   them 2-3 temporaries instead of 1 (`max(1, cap-live)`), i.e. re-plan the
   AND chains at cap 36-37. That is generator-algorithm work on exactly the
   files listed in §4, not a knob.
3. Keep the m9dev fix and the 608 s rebuild recipe: it is the only working
   end-to-end generator we have, and a verified 39-wire baseline to diff against.

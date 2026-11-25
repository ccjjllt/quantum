# 2026-11-25 invsqrt: src_dq18c surgical refactor (block23 / END lanes / chip temps)

Kernels (private CPU script kernels, both COMPLETE):
* `qingyu1232/qcc-invsqrt-refactor-20261125` v1 (121 s) — all five guards relaxed
  (scheduler `MT_MIN=2`, block `live<=cap` soft, cub/acc budget floored, END lane
  budget floored + soft assert) and cap swept 39/38/37/36.
* `qingyu1232/qcc-invsqrt-refactor2-20261125` v1 (109 s) — same but the block
  *choosers* keep the true spare (`C = cap - live`, no floor), isolating the
  scheduler and END patches.
Code: `refactor_emit.py`, `refactor_emit2.py`.

## 1. What was patched (the five blockers)

| # | file | patch |
|---|---|---|
| 1 | `invsqrt_fc17_skipe.py:660` `block23_skipe.chk` | `live <= cap` assert behind `MT_NOCAP` (record-only) |
| 2 | `invsqrt_fk_epkit.py:92` `Lanes.get` | assert behind `EP_NOCAP`; `w26` lane budget `cap = max(EP_MIN, min(ep_max, c.cap-c.live))` |
| 3 | `invsqrt_fw_chiprog.py` AND-DAG budgets | every `max(1, cap-live)` -> `max(MT_MIN, ...)` (`MT_MIN=2`) |
| 4 | `emit_cub_auto_prog` (`budget = cap - live`) | same `MT_MIN` floor |
| 5 | `invsqrt_fc_s8m3.py:240` | untouched (only trips at cap 34) |
plus `FC18_C1=1` (the existing row-24 undo `C>=2` switch). Applied to both the
patched source copy and `Quantum/tools`, verified by `ast.parse` before pushing.

## 2. Result: the guards are not the obstacle — removing them *widens* the circuit

| configuration | emit wires / peak | relabel width | mean Toffoli (emit) |
|---|---|---|---|
| clean recipe, cap 39 (2026-11-24 control) | 40 / 40 | **39** | 1,401.9 -> **C 1,617.30, official PASS** |
| exp 1 (all guards relaxed), cap 39 | 42 / 42 | 42 | 1,392.50 |
| exp 1, cap 38 | 42 / 42 | 42 | 1,607.38 |
| exp 1, cap 37 | 42 / 42 | 42 | 1,770.25 |
| exp 1, cap 36 | **emit fails** `no schedule within 2 temporaries` | — | — |
| exp 2 (choosers unfloored), cap 39 / 38 / 37 | 42 / 42 | 42 | 1,392.50 / 1,607.38 / 1,770.25 |

Every relaxed build emits **42 wires** and the relabel cannot compress it. The +2
over the clean 40 comes from the **END stage** (patch 2): giving `emit_ring` its
second/third lane raises the global peak from 40 to 42 — the END stage is
width-critical, not merely under-guarded. The +2 scheduler temporaries (patch 3)
are the other half of the same effect.

## 3. The cost of a cap step in this generator (the decisive number)

Lowering the plan cap by one costs, with every guard removed:

```
cap 39 -> 38 : +214.88 mean Toffoli   (1392.50 -> 1607.38)
cap 38 -> 37 : +162.87 mean Toffoli   (1607.38 -> 1770.25)
```

and buys **zero** width (42 -> 42). The budgets that would make a width cut pay
are **+29.4 C at 37 wires** and **+75.1 C at 36 wires**, so the generator's
narrow-planning price is **2.2x to 7.3x over budget per wire even if the width
followed the cap**, and in fact it does not follow the cap at all once the
asserts are relaxed.

Implied scores (C = texp - 22.5 + 237.42, Q = 42): 67.6k / 76.3k / 84.3k — all far
above the 60,927.56 baseline, so **no candidate was produced and no .kmb saved**,
and the 1-pass verifier was correctly not spent on a 42-wire circuit.

## 4. Interpretation

The five asserts are *invariants of a 39-wire design*, not accidental guards:
each block fills its cap exactly, `emit_ring` needs one lane per live feature and
gets exactly the spare count, and the narrow fallbacks (`cuccaro`) that the cap
would select cost ~160-215 Toffolis per wire. Removing the guards therefore lets
the circuit over-allocate (42 wires) instead of fitting in fewer; keeping them
makes cap 38/37 unbuildable. There is no cap value at which src_dq18c emits
<= 39 wires at a competitive cost. Combined with the earlier turn
(`20261125_src_multitemp`, the same five blockers with per-stage caps) the
generator's width is closed as a knob.

## 5. What would still win (unchanged, now priced)

The 39-wire circuit's C = 1,617.30 is genuinely 29.4 cheaper than the public
37Q tape, so a 36/37-wave *version of that arithmetic* is the prize. To beat
60,927.56 the layout work must cost <= +29.4 C at 37 wires (<= +75.1 at 36), i.e.
the width must come from **not materialising values** (a different schedule of
the same ANDs, free gates only), never from the generator's narrow fallbacks
which cost 5-7x the budget. That is a rewrite of the block schedule, not of the
cap logic; this turn's measurement is the quantitative reason to stop spending
kernels on the cap path.

## 6. Verification level

(a) exact build/analysis of four cap configurations (emit + `xpair` + relabel
width, all COMPLETE). No <=39-wire build with a competitive C was produced, so
no (b)/(c) claim; nothing written to `/kaggle/working` as a candidate. The
verified reference remains the 39-wire control (PASS 63,074.76, C 1,617.30).

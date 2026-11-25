# 2026-11-25 invsqrt: re-plan the ThemBones `src_dq18c` generator at a lower width cap

Kernels (private CPU script kernels):
* `qingyu1232/qcc-invsqrt-multitemp-sweep-20261125` v1 — COMPLETE 57 s: chip-program
  budget floor + 8-variant (cap, MT) sweep.
* `qingyu1232/qcc-invsqrt-multitemp-grid-20261125` v1 — COMPLETE 86 s: every
  `cap - live` budget floored, the three `live <= cap` asserts made optional, 10-variant grid.
* `qingyu1232/qcc-invsqrt-multitemp-ep-20261125` v1 — COMPLETE 71 s: `ep_cap`
  4/5 at cap 37 and 36 (endpoint-lane follow-up).
Code: `patch_and_sweep.py`, `patch_and_grid.py` (the kernel `main.py`s).

## 0. Why do this, and the exact budget

Control (2026-11-24, `20261124_src36`): 39 wires, official 1-pass PASS
**63,074.76**, C = 1,617.30 (mean Toffoli 1,379.88 + 237.42 rotation equivalent).
Score = Q x C, so:

| wires | C needed to beat 60,927 | slack vs 1,617.30 |
|---|---|---|
| 38 | **< 1,603.3** | -14.3 (must also get cheaper) |
| 37 | **< 1,646.6** | **+29.4** |
| 36 | < 1,692.4 | +75.1 |

An emit planned at cap k has live peak k+1 and relabels to busy width k, so
busy 37 needs cap 37. The user hypothesis: give the AND-table schedulers 2-3
temporaries instead of `max(1, cap - live)` so a lower cap can still be
scheduled, and let the block choosers fall back to the narrow (cuccaro) adder.

## 1. Patch sets

Both kernels patch the writable copy of the source (`src_s18_srcM` -> `SRC`,
then `s5_inv_h1end_genpatch.py`, then the MT edits; the dataset is untouched).

**exp 1** (`patch_and_sweep.py`): `max(1, c.cap - c.live)` ->
`max($MT_MIN, c.cap - c.live)` at 4 chip-program call sites plus the
`CHI6_K6` budget (9 substitutions), plus an `MT_TRACE` print of every
chip-program `(budget, live, cap)`.

**exp 2** (`patch_and_grid.py`): additionally floors every budget that was
written as a bare expression — `budget = c.cap - c.live` (the cub / acc table
emitter), `C = c.cap - c.live`, `C = cap - c.live` (all block choosers) — and
puts the three `assert c.live <= cap` (r24n/r23n, `invsqrt_fc16_r24n.py:45,250`,
`invsqrt_fc17_skipe.py:660`) behind `MT_NOCAP=1`. 9 files patched
(`fc2_patch_h1c` 9, `fc2_k4fuse` 5, `fc16_r24n` 4, `fk_w24ret` 4, `fw_chiprog` 4,
`fc17_skipe` 3, `fc2_patch_h1b`, `fc_narrow`, `fw_c1add`), all re-parsed with
`ast.parse` before the push. `FC18_C1=1` is always set (the row-24 skipE undo's
`C >= 2` switch that already exists in the source).

## 2. Results

Control in both kernels (MT_MIN=1, cap 39):
`emit ... toffolis_exp 1403.50 static 1502 wires 40 peak 40` then
`wires before 40, peak busy 39, labels after 39`. (The exp-1 CHI6 floor changes
the baseline emit slightly, 1401.88 -> 1403.50, i.e. `max(1, .)` on a budget
that could be <=0 adds two gates; the emitted control still relabels to 39.)

| variant | result |
|---|---|
| **exp 1** cap38 MT2 (+trace) | FAIL `r23n: live 39 above the cap 38` (`invsqrt_fc17_skipe.py:660`) |
| exp 1 cap37 MT2 / cap37 MT2 no-C1 / cap37 MT3 / cap36 MT3 / cap36 MT4 | FAIL `("table program does not schedule", 0 / -1)` at `invsqrt_fw_chiprog.py:759 emit_cub_auto_prog` |
| **exp 2** cap37 MT2 | gets **furthest**: `FC17 r24 undo: cap 37 live 37 C 2`, `undo kind mixed k=1 C 2`, m3 merges OK, `R55 net: pairs 59, cap 1, cost 119, held -1`, then FAIL **`('endpoint lanes', 2, 1)`** at `invsqrt_fk_epkit.py:92 Lanes.get` (from `invsqrt_fk_epN.py:315 emit_ring`) |
| exp 2 cap36 MT1 | FAIL `no schedule within 1 temporaries` (needs >=2) |
| exp 2 cap36 MT2 / cap35 MT2 / cap36 r23=39 | FAIL `no schedule within 2 temporaries` (needs >=3) |
| exp 2 cap36 MT3 / cap35 MT3 / cap37 r23=39 | FAIL `('endpoint lanes', 1, 0)` |
| exp 2 cap34 MT3 | FAIL `m3: ops between the word block and the rows are not linear` (`invsqrt_fc_s8m3.py:240`) |

No variant produced a relabelled tape, so no busy width other than 39 and no
candidate (the finish/verify stage was correctly skipped: `best = None`).

## 3. What this proves

The 39-wire width is not one tight budget that a knob can relax; it is at least
**five independent mechanisms, each hard-sized to the 39-wire plan**, and a cap
decrement trips a different one:

1. **row-23/24 block live = 39** (exp 1 cap38): the block reaches 39 live even
   with the choosers at C=1 and with 2 temporaries allowed.
2. **chip-program AND DAG needs 3+ temporaries** at cap 36 (exp 2).
3. **cub / accumulator table budget** `cap - live` goes <= 0 at cap <= 37
   (exp 1) — a separate scheduler from (2).
4. **END endpoint lanes** (`ep_cap=3`, from `invsqrt_fk_epkit.Lanes`): at cap 37
   the stage needs 2 live lanes, is given 1 (`('endpoint lanes', 2, 1)`), and
   that is the *first* wall reached at cap 37 once (1)-(3) are patched.
5. **`fc_s8m3` word-block merge linearity** at cap 34.

The independent true-width measurement stays at 39 (2,498 ops, 2026-11-24), and
no gate-level squeeze covers that plateau (39->38 "NO CHILD"). So cap 37/36 is
reachable only by re-engineering (1) and (4) — not by any (MT_MIN, cap, cfg)
combination.

## 3b. `ep_cap` follow-up: the lane budget is the spare-wire count (inert knob)

`multitemp-ep` v1 swept `ep_cap` in {3,4,5} at cap 37 and 36 with the exp-2
patches. All four non-control variants still die at
`('endpoint lanes', 2, 1)` (cap 37) / `('endpoint lanes', 1, 0)` (cap 36) — the
same numbers as with `ep_cap=3`, so `ep_cap` is inert here. Reading
`src_dq18c/invsqrt_fc2_patch_w26.py:58-60`: with `ep_auto=1`,
`cap = min(ep_max=9, c.cap - c.live)` (+ `len(retire)`), i.e. **the END lane
budget *is* the spare-wire count at that point**. At cap 39 that is 1 and the
stage fits in 1 lane; a narrower plan removes exactly the wire the stage needs
for its second lane. This is mechanism (4) from the list, stated exactly: the
END stage's budget is not a configurable cap, it is the slack we are trying to
remove.

## 4. Next step

No knob remains. The chain of hard-wired 39-wire assumptions is now enumerated
(1)-(5) in §3, and each is a *different* mechanism; a 37-wire plan needs all of
them re-engineered, starting with the row-23/24 block (which alone reaches 39
live at `cap 38`) and the END lane (`feature` allocates a lane per active
feature; it needs 2 at cap 37 and can only get 1). Both are days of work, and
the payoff is bounded: 37 wires wins only if C stays under 1,646.6 (+29.4);
38 wires needs C under 1,603.3 (the current plan is 1,617.3, so 38 wires also
needs 14.3 C cheaper), and 36 wires allows +75.1.

## 5. Verification level

(a) static analysis of the two builds only. The last (c)-level fact remains the
2026-11-24 control (39 wires, full-x 1-pass PASS 63,074.76); this dir makes no
new correctness claim because every variant aborted before writing a tape.

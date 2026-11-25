# 2026-11-25 invsqrt: F=28/27/26 word-cut build probe + rotation-drop test (both refuted)

Role `qcc-invsqrt-poly`, dir `experiments/invsqrt/20261125_poly_f28`.  Kernel
`qingyu1232/qcc-invsqrt-poly-f28-20261125` **v1, COMPLETE, 995 s**.  Recipe:
`20261124_src36` (m9dev off, eligibility patch, `tools/elig_inv_stack.sh q18`),
dataset read-only in `/tmp/tbhome`.  Nothing under `20261124_q37_opt`,
`20261124_src36` or `20261125_src_multitemp` was touched.

## 0. What was asked, and what this kernel did

Asked: rebuild the generator with a shorter delivered word (F=28/27/26 -> 29/28/27
rotations instead of 33) and see (a) whether that lowers the peak busy width to 38/37/36
and (b) whether the cost lands under the break-evens (38Q: C<1603.3, 37Q: C<1646.6,
36Q: C<1692.4).

Delivered here, all measured on Kaggle:

1. **control build + official 1-pass verify** (the recipe still works, exact numbers).
2. **word-cut probes** with the generator's own COUNT-ONLY knob `_wstubs` (retire word
   digits 0..25's low rungs: 1, 2, 4, 6 digits) at cap 39, and at caps 38/37/36.
3. **endpoint-lane pricing** (`ep_cap`) - the mechanism that blocked cap 37 in
   `20261125_src_multitemp`.
4. **rotation-drop test** (the real prize): delete the smallest rotation rungs from the
   shipped 37Q baseline and from the fresh 39Q tape, verify each with the official
   verifier.  Includes a **null test** (drop 0) that reproduces both scores exactly, so
   the kmb->kmx->kmb round trip is proven lossless and the negative results are real.

## 1. Control (fresh, official 1-pass over all 3,133,452 x)

```
emit  toffolis_exp 1408.0  static 1500  wires 40 peak 40  (Z_POW: 3 T + 33 rotations)
relabel  wires before 40, peak busy 39, labels after 39
official verify: PASS  score 63,074.76240947754  qubits 39
                 toffoli_count 1,379.8806782  rotation_count 33  eps 2.679e-13
                 worst_error_over_tolerance 0.9995545416459666
sha256 e2787831e1d4ce3abe19c4e7e634a7329cbb526244c98bb3cc36748156b20793
```

Reproduces `20261124_src36` to the digit (63,074.76240947754), so every probe below is
on a live, working pipeline.

## 2. Word cuts do NOT lower the width (H1 refuted)

`_wstubs=[0..k-1]` retires the k lowest word digits (the ring is `[fin] + digits 0..25`,
N = 27, i.e. exactly the "F=28/27/26" cuts asked for: k=4 is a 23-slot word ≈ 29
rotations).

| probe | cap | result |
|---|---|---|
| w1 / w2 / w4 / w6 | 39 | **FAIL** `('endpoint lanes', 3, 2)` (`invsqrt_fk_epkit.py:92 Lanes.get`) |
| w4 / w6 | 38, 37, 36 | **FAIL** `no schedule within 1 temporaries` (`invsqrt_fw_chiprog.py`) |
| ep_cap5 (control word) | 39 | emits, relabels to **peak busy 39**, `toffolis_exp 1437` (+29.0), 33 rotations, C_est 1676 |

Two hard readings:

* A shorter word makes the **endpoint** need one lane MORE (3 vs 2), because a retired
  digit has to be re-created later on the free wire (the knob is documented as "prices
  one more wire in rows b-1..0").  The endpoint was the last blocker at cap 37 in
  `20261125_src_multitemp`; shortening the word pushes it the wrong way.
* The chip-program scheduler still needs 2+ temporaries at cap <= 38, unchanged by the
  word length: that budget is a property of the AND DAG, not of the delivered word.

And the price of relaxing the endpoint, measured: `ep_cap=5` at cap 39 costs **+29.0
mean Toffoli-equivalent** for one extra lane budget.  So even if a cap-37 emit were
forced through with 2 lanes it would land at C ~ 1667-1677, above the 37Q break-even
1646.6 (score 61,700-62,050, worse than the 60,927 baseline).

## 3. No rotation is redundant (H2 refuted, on the shipped tape)

The phase is `sum over rotated tokens of angle x token`, so a rotation-class `Z_POW`
line can be **deleted outright**: legal circuit, one rotation less
(0.56 log2(1/eps)+5.3 T ~ 7.2 mean Toffoli-equivalent), phase off by at most that
angle.  Dropping the k smallest rungs and re-verifying, official verifier, batch 12:

| circuit | dropped | verdict | worst shot |
|---|---|---|---|
| 37Q baseline `6b592145` | **0** (null test) | **PASS 60,927.56295465577** (identical) | 0.9994717987127908 |
| 39Q control `e2787831` | **0** (null test) | **PASS 63,074.76240947754** (identical) | 0.9995545416459666 |
| 37Q baseline | 1 (`2^-33.02` turns) | FAIL | ratio 1.068 at x=17562 (4.802e-10 vs 4.498e-10) |
| 37Q baseline | 2 | FAIL | ratio 1.016 at x=5515 (8.158e-10 vs 8.026e-10) |
| 37Q baseline | 4 | FAIL | ratio 1.004 at x=1 (5.984e-8 vs 5.960e-8) |
| 37Q baseline | 8 | FAIL | ratio 1.004 at x=1 (same shot) |
| 39Q control | 1 (`2^-31.98`) | FAIL | ratio 1.010 at x=3454 (1.024e-9 vs 1.014e-9) |
| 39Q control | 2 | FAIL | ratio 1.005 at x=141 |
| 39Q control | 4 | FAIL | ratio 1.027 at x=89 |

Both ladders, exactly (|angle| in turns), from the tape:

```
37Q baseline (33): 1.12e-10, 2.32e-10, 3.73e-9, then 1.875, 1.9375, 1.96875, ...
                   i.e. the COMPLEMENTED ladder 2-2^-j for j=3..30 (28 rungs), + 3 tail
39Q control  (33): 2.5e-11 ... 1e-9 (5 tail angles), then 2^-30 ... 2^-2 (plain ladder)
```

So the phase word reaches `2^-32` (39Q) / `2^-30` (37Q) and the shipped margin is
**0.99947 / 0.99955 of the tolerance**: every rung is load-bearing, including the
2.5e-11-turn one.  This is the direct measurement of the profile's claim that the
rotation term is structurally fixed; it is now proven on the baseline itself rather
than inferred.

## 4. Why my turn-1 recommendation was wrong (recorded)

Turn 1 (`20261124_poly_design` §4) recommended "F=28 -> 29 rotations, 4 redundant
rotations".  That conflated two different counts:

* my model counted **fractional bits of the answer word** (`F`), which is the precision
  budget, fine;
* the tape spends **one rotation per phase position of the endpoint ring** (N = 27
  slots) **plus 6-7 wrap features**, so `rotations ~ relative bits + 6`.  The tape's
  27 relative bits is already within 1 bit of the mathematical floor (24 tolerance bits
  + the 0.87 of tolerance its arithmetic uses = 25.4 bits), so 29 rotations would need a
  23-bit word, i.e. 2x the tolerance.

The measured drop tests (§3) confirm the same conclusion from the other side: the tape
has 0.05 % of tolerance left, so no rung can go.

## 5. Verification level

* control 39Q: **(b)** - full-domain official 1-pass PASS (3,133,452 shots, all x),
  not the 200M-shot benchmark;
* every drop variant: exact official 1-pass runs, all **FAIL** with the quoted shots;
* no candidate: nothing here scores below 60,927.56, so no `.kmb` was flagged.

## 6. Recommendation

**Close the invsqrt lane.**  Three independent measurements now agree: the tape is at
the precision floor (0.9995 of tolerance, §3), at the width floor (39 tape-level /
37 shipped, and a shorter word makes the endpoint worse, §2), and at the AND floor
(turn 1: the poly family's cheapest passing configuration is the incumbent's own).
The only remaining theoretical headroom is the rotation synthesis term: a tape whose
arithmetic used 0.61 instead of 0.9995 of the tolerance would pay ~27.4 instead of
28.97 T per rotation, i.e. **-13 mean Toffoli-equivalent = -0.79 % of the task =
+0.26 % GM** - and that needs a from-scratch 37-wire rebuild with a minimax core, which
this worktree has now shown cannot gain width or ANDs to pay for itself.

## Files

* `main.py` - this kernel (v1 source).
* `results_v1.json` - the kernel's key numbers (trimmed from `/kaggle/working/summary.json`).
* raw: `.../scratch/opencode/qcc-invsqrt-poly/outputs/f28_v1/{summary.json,*.log}`.

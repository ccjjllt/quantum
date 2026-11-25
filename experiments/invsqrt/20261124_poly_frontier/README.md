# 2026-11-24 invsqrt: poly-frontier sweep (cycle 2 of `20261124_poly_design`)

Companion of `../20261124_poly_design/README.md` (model, hypothesis and the family
argument live there).  This directory holds the second kernel only.

Kernel: `qingyu1232/qcc-invsqrt-poly-frontier-20261124` **v1, ERROR** — the sweep
finished (245.1 s, 88 configurations, 77 passing, `summary.json` and `all.json`
written in full) and then the *console pretty-print* crashed on
`sorted({(r["deg"], r["wh"])})` because `lin+NR` rows carry `deg = "1+NR"` (str) next
to the integer degrees.  No computation was lost and no re-push was made for a
cosmetic print bug; the numbers below are read from the downloaded `all.json`.

## What it adds

Exact full-domain check over `deg in {2,3} x WH0 in {6,7} x F in {26..30} x g in
{0..3}` (80 rows) plus `lin+NR` (`WH0 in {5,6} x F0 in {14,15} x F in {28,30}`, 8
rows).  `ratio = |err| / tol` with `tol = 2^-24/sqrt(x)`; one Toffoli per surviving
(coefficient bit, t bit) pair in a column-truncated product plus a unary-QROM table.

## The frontier (deg 2, WH0 = 6 — the family optimum; ratio / model AND)

| F | rotations | g0 | g1 | g2 | g3 |
|---|---|---|---|---|---|
| 26 | 27 | 1.644 / 1824 | 1.086 / 1906 | **0.917 / 1990** | 0.876 / 2074 |
| 27 | 28 | **0.931 / 1906** | 0.844 / 1990 | 0.771 / 2074 | 0.736 / 2158 |
| 28 | 29 | **0.790 / 1990** | 0.688 / 2074 | 0.676 / 2158 | 0.663 / 2242 |
| 29 | 30 | **0.699 / 2074** | 0.658 / 2158 | 0.649 / 2242 | 0.644 / 2326 |
| 30 | 31 | **0.644 / 2158** | 0.636 / 2242 | 0.625 / 2326 | 0.622 / 2410 |

(and `F=32, g=0`: ratio 0.618, AND 2326, 33 rotations — the width of the incumbent's
phase window.)

Read-out: a guard bit costs ~84 model ANDs and buys ~0.05-0.6 of tolerance; **one
rotation (`F`) costs ~84 model ANDs too and buys more**, so on a tape where a
rotation is worth ~7 mean Toffoli-equivalent and an AND is worth 1, the optimizer
wants **`F` as small as the margin allows: F=28, g=0 (0.790, 29 rotations)**.  F=26
needs 2 guard bits for 8 % margin; F=27/g0 has only 7 %.

## lin+NR (the only cheaper-AND family)

| config | ratio | violates | model AND | live state at the multiply |
|---|---|---|---|---|
| WH0=5, F0=14, F=28 | 1.543 | 976 | 1393 | — |
| WH0=5, F0=15, F=28 | **0.504** | 0 | **1470** | y0 16 + y0^2 28 + z 28 bits |
| WH0=5, F0=15, F=30 | 0.407 | 0 | 1546 | — |
| WH0=6, F0=14, F=28 | 1.198 | 164 | 1585 | — |
| WH0=6, F0=15, F=28 | **0.454** | 0 | **1660** | — |

So NR is ~25 % cheaper in ANDs than the quadratic (1470 vs 1990) but needs ~72 bits
of live scratch at the multiply versus the quadratic's single ~29-bit accumulator,
against a 15-scratch-wire budget at Q=37.  Width kills it before the AND saving can
be banked.

## Verification level

(a) static/count analysis + an exact full-domain arithmetic error check over all
3,133,452 inputs.  No circuit emitted, no simulation, no official verifier run: not
(b), not (c), not (d).

# 2026-11-24 invsqrt: piecewise-polynomial / single-NR design screen (new arithmetic family)

Role: `qcc-invsqrt-poly` (invsqrt new-arithmetic-family lane).  Worktree
`codex/invsqrt-research`, dir `experiments/invsqrt/20261124_poly_design` +
`20261124_poly_frontier`.  Nothing here touches the tapes or the other agents' dirs.

Kernels (private CPU script kernels, `qingyu1232`):

| slug | version | status | wall |
|---|---|---|---|
| `qcc-invsqrt-poly-design-20261124` | v1 | COMPLETE | 183.7 s |
| `qcc-invsqrt-poly-frontier-20261124` | v1 | ERROR (sweep finished, print bug; data complete) | 245.1 s |

Both run preflight (`preflight: verifier … kickmix ok zip sha cd1e720be3b2
expected=True`), then an exact integer model over **all 3,133,452 inputs**.  No
simulation, no circuit, no verifier run.

## 1. What was screened, and the one structural fact that decides it

The task is `phase(x) = 1/sqrt(x)` with a **relative** tolerance `2^-24`
(`tol(x) = 2^-24/sqrt(x)`, `verify_submission_invsqrt.py:117`).  Normalising
`x = 4^q * M`, `M in [1,4)`, `a = (M >= 2)`, `nu = M/2^a in [1,2)`:

    1/sqrt(x) = 2^-q * 2^(-a/2) * g(nu),      phase word = answer word shifted by q

so a design is a table (address = the leading-one parity plus `WH0+a` mantissa
bits under the leading 1) plus a per-address polynomial in the residual `t`.

The incumbent (`6b592145`, 37Q, C = 1646.69 = 1406.31 mean Toffoli-like + 1.38 T/4
+ 239.00 rotation-eq, 33 rotations) is this family with **WH0 = 6, degree 2**:
its address is `xn[14..20]` (7 bits) + parity, i.e. 6 mantissa bits for `a=0` and
7 for `a=1`, `NT = 14` residual bits, 192 used rows of the 256-row table — the
team's own dataset documents the same shape (`invsqrt_gen_model.Params`: `wh=8`
address bits, `nt=14`, C0/C1/C2 tables of 256 rows, A rows over the top t bits).

**Structural point that prices everything.**  The mantissa under the leading 1 has
only 20 bits for `a=0` and 21 for `a=1` (width 22 input).  With `WH0` address bits
the residual is `NT = 20-WH0` bits, so `WH0+NT` exactly covers the input: *t is
exact, no input bit is ever dropped*.  A first version of the screen used the same
`WH0` for both parities, dropped one bit for `a=1`, and reported a spurious
`2.5x`-tolerance error: that is exactly the price of dropping one input bit
(`|g'| 2^-21 / g`).  Any design that bins `t` more coarsely than the input pays
that; the incumbent does not, and neither does this screen.

## 2. Exact full-domain error, per family (model `ratio = |err| / tol`, must be < 1)

Minimax relative-error fits (Lawson IRLS, 200-point Chebyshev grid per segment),
coefficients quantised to `F, F+wh+2, F+2wh+4, …` fractional bits, products
column-truncated with per-row half-up rounding (`invsqrt_sw_model.product` rounds
each row: `(C + 2^(s-1)) >> s`), accumulator with `g` guard bits.

| family | fit error `a=0` | fit error `a=1` | verdict at F=26..32 |
|---|---|---|---|
| `WH0=5`, deg 1 | 2^-14.46 | 2^-16.44 | ratio 745 — **fails** (linear is hopeless) |
| `WH0=6`, deg 1 | 2^-16.44 | 2^-18.43 | ratio 189 — **fails** |
| `WH0=5`, deg 2 | 2^-21.74 | 2^-24.71 | ratio 4.80 — **fails** |
| **`WH0=6`, deg 2** | **2^-24.71** | **2^-27.69** | **ratio 0.917 (F26,g2) → 0.615 (F32,g2)** |
| `WH0=7`, deg 2 | 2^-27.69 | 2^-30.69 | ratio 0.706 (F26,g2) → 0.081 (F32,g2) |
| `WH0=5`, deg 3 | 2^-28.96 | 2^-32.92 | ratio 0.831 (F26,g2) |
| `WH0=6`, deg 3 | 2^-32.92 | 2^-36.89 | ratio 0.783 (F26,g2) |
| `WH0=5/6`, lin + 1 NR | seed 2^-14.5 | — | ratio 4.28 / 3.96 at F26 — **fails**; needs F0=15 |

Degrees 0 and 1 are out; a **quadratic at WH0=6 is the smallest configuration that
meets the tolerance**, and its margin is thin (0.39 of tolerance at F=26 with 2
guard bits), which is exactly why the incumbent's tape sits at `worst/tol =
0.99947`: the family is *designed* to the edge.

## 3. Cost model and the family's AND floor

AND model: one Toffoli per surviving `(coefficient bit, t bit)` pair in a
column-truncated schoolbook product, plus a unary-QROM table of
`(deg+1)·(2^WH0 + 2^(WH0+1))` multi-controlled ANDs.  Both are ESTIMATES; only the
ranking between configurations is used.

Cheapest passing configurations (from `all.json`, ranked by `mult + table`):

| config | multiplier | table | total | ratio | rotations | table rows |
|---|---|---|---|---|---|---|
| **deg2 WH0=6 F26 g2** | 1414 | 576 | **1990** | 0.917 | 27 | 192 |
| deg2 WH0=6 F28 g0 | 1414 | 576 | 1990 | 0.790 | 29 | 192 |
| deg2 WH0=6 F30 g0 | 1582 | 576 | 2158 | 0.644 | 31 | 192 |
| deg2 WH0=6 F32 g0 | 1750 | 576 | 2326 | 0.618 | 33 | 192 |
| deg2 WH0=7 F26 g2 | 1378 | 1152 | 2530 | 0.706 | 27 | 384 |
| deg3 WH0=5 F26 g2 | 2254 | 384 | 2638 | 0.831 | 27 | 96 |
| deg3 WH0=6 F26 g2 | 2226 | 768 | 2994 | 0.783 | 27 | 192 |

Read-out:

1. **The incumbent's (WH0=6, deg2, 192 rows) is the AND-minimum of the family.**
   Halving the table (WH0=5) needs a cubic and costs +650 multiplier ANDs to save
   192 table ANDs; doubling it (WH0=7) buys margin for +576 table ANDs.  So there
   is no address-bit or degree move with money in it.
2. My model's absolute level for the incumbent's own configuration is 2158–2326,
   i.e. **~1.5x the tape's measured 1406 mean Toffoli** (the tape's A-row split,
   fair-coin conditional phases and R91 debt tricks are all cheaper than the plain
   schoolbook model).  The model is therefore a *conservative* upper bound; it can
   rank configurations but must not be read as a prediction.
3. Linear seed + one truncated NR step (`y1 = y0(3-M y0^2)/2`) is the only family
   that beats the quadratic's model AND count: at a 15-bit seed (`F0=15`) it passes
   with `ratio 0.504` / `AND 1470` at `WH0=5, F=28` (and 0.454 / 1660 at `WH0=6`),
   i.e. ~25 % fewer ANDs than the quadratic's 1990.  But the state it needs is
   `y0` (16 bits) + `y0^2` (28) + `3-M y0^2` (28) live at once: ~3x the quadratic's
   single accumulator, and far over the 15 scratch wires the 37Q tape has.  It
   cannot be built at the current width, and at any wider cap the Q term eats the
   AND saving.  (At `F0=14` it fails on the full domain: ratio 1.20-1.54.)

## 4. The one lever this screen does find: the answer word needs 29 bits, not 33

The frontier kernel swept `g` for every `F` at `deg2 WH0=6` (the family optimum) over
all 3,133,452 inputs:

| F | rotations = F+1 | cheapest passing `g` | ratio | model AND | note |
|---|---|---|---|---|---|
| 26 | 27 | 2 | 0.917 | 1990 | margin 8 % — thin |
| 27 | 28 | 0 | 0.931 | 1906 | margin 7 % — thinnest AND |
| **28** | **29** | **0** | **0.790** | **1990** | margin 21 % — sweet spot |
| 29 | 30 | 0 | 0.699 | 2074 | |
| 30 | 31 | 0 | 0.644 | 2158 | |
| 32 (incumbent-shaped) | 33 | 0 | 0.618 | 2326 | the tape's window |

So **F = 28 with no guard bits is provably inside tolerance (0.790) and costs no more
in the AND model than F = 26 with 2 guard bits**, while using **29 rotations where the
tape uses 33**.  Consequences, in decreasing order of confidence:

1. **4 rotations are redundant** on the current tape: at `eps = pi·margin/2^64/n_rot`
   the rotation term is `0.56 log2(1/eps)+5.3 ~ 28-29` T regardless of the margin
   (eps moves by 2.4x, i.e. 1.3 T per rotation), so 4 rotations ~ 29 mean
   Toffoli-equivalent = **1.8 % of the task cost, +0.6 % GM if Q stays 37**.
2. **A 29-bit answer word splits 15+14 instead of 17+16**, and it is the widest
   object in the tape: a rebuild that delivers 29 bits and rotates them in two
   halves has 2 fewer live wires in each half than the 33-bit word.  That is the
   only structural lever the sweep found that could move Q, which is where the
   money is (-1Q = -2.70 % task, +0.9 % GM, break-even +44.5 Toffoli-eq).
3. Caveat, stated plainly: the model does not price the tape's *phase tail* (the
   `HMR + CZ` cascades, ops 57k-60.8k, that repay phase bits below the rotated
   window, plus 10 CCZ / 28 CSWAP).  A 29-bit word shifts work into that tail.
   Clifford is free but CCZ/CSWAP are not, so §4 is a build hypothesis, not a
   priced win.

## 5. Frontier kernel and verification level

`qcc-invsqrt-poly-frontier-20261124` (v1) repeats the exact full-domain check over
`deg in {2,3} × WH0 in {6,7} × F in {26..30} × g in {0..3}` plus `lin+NR` at
`F0 in {14,15}, F in {28,30}`, and prints, for every `F`, the config with the
largest margin.  Status: **v1 ERROR** — the sweep itself ran to completion (245.1 s, 88 rows,
77 passing, `summary.json` + `all.json` written in full) and then crashed in the
final pretty-print loop (`sorted({(r["deg"], r["wh"])})` mixes `int` and the string
`"1+NR"`).  No data was lost; only the console table is missing.  The v1 sources are
kept as-run (no re-push for a cosmetic print bug).

**Verification level reached: (a) static/count analysis plus an exact full-domain
arithmetic error check on 3,133,452 inputs.  Not (b), not (c), not (d):** no
circuit was emitted, nothing was simulated, and no official verifier was run.  No
candidate is adoptable from this directory.

## 6. Recommendation

1. **Do not fund another table/degree/address-bit variant of this family.**  §2–§3
   show the incumbent sits on the family's parameter optimum and that the
   alternatives are >20 % worse in the AND model while gaining nothing in margin.
2. The only remaining move with money in it is **width**, and this screen supplies
   the arithmetic half of it: `WH0=6, deg 2, F=26, g=2` is provably inside
   tolerance (0.917 of tolerance, exact over all inputs) with a 27-bit answer word
   and 27 rotations.  Combine that with a register-lifetime layout (13+13 split,
   HMR-uncompute after each half's rotations) and the target is 36–37 wire at
   <= +45 Toffoli-equivalent over the current arithmetic.
3. If the coordinator prefers a cheaper probe first: rebuild the ThemBones
   generator (`20261124_src36`) with its own table/row parameters unchanged but
   the delivered word at `F=26` instead of 33 — its `Params` (`nt`, `glo`, `gu`,
   `fc2`, `a_lo`) already expose the levers, and its 608 s end-to-end build plus
   the official 1-pass verifier would price the 6-rotation saving directly.

## Files

- `20261124_poly_design/main.py` — model + first sweep (kernel v1 source)
- `20261124_poly_design/smoke_local.py` — 2,048-input local smoke test of the model
  (plumbing only; not a result)
- `20261124_poly_frontier/main.py` — frontier sweep (kernel v1 source)
- outputs: `.../scratch/opencode/qcc-invsqrt-poly/outputs/design_v1/{summary,all}.json`
  and `.../frontier_v1/{summary,all}.json` + both kernel logs

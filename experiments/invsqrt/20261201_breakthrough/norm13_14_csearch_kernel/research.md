# norm13 / 14 C search kernel (2026-12-02)

Hypothesis under test: the **restricted-domain** normalizer lanes can be closed with
**13 gates** (InvNorm, `07b_InvNorm`) and **14 gates** (FwdNorm even, `01a_FwdNorm`),
worth **-2.00 unconditional CCX = -72.0 cost** and **-1.00 unconditional CCX = -36.0
cost** per shot respectively.

Local-only work. No Kaggle kernel was pushed from this session, no official verifier
was executed, no `kickmix` import, no local heavy compute beyond a short smoke test
(see "What was actually run").

## Kernel

`norm13_14_csearch_kernel/`

| file | role |
|---|---|
| `kernel-metadata.json` | private CPU script kernel `ccjjllt/qcc-inv-norm13-14-csearch-20261202`, no internet, no datasets |
| `run_norm13_14_csearch.py` | writes `/tmp/search.c`, compiles `gcc -O3 -march=native -pthread` (fallback without `-march=native`, then `cc`/`clang`), runs 900 s, re-verifies hits in pure Python, writes `norm13_14_results.json` |
| `../../../../tmp/mon_invsqrt_norm13c.py` | self-deleting pusher/monitor (90 min push retry, 45 s poll, download to `artifacts/20261201_breakthrough/norm13_14_csearch_v1/`) |

## Exact problem encoding (55 bits)

Columns `ci = 0..54` for `e = 1..10`, `b = 0..min(9, 10-e)`
(order `e=1 b=0..9`, `e=2 b=0..8`, ..., `e=10 b=0`).

* **A (InvNorm, G=13, 10 in / 10 out)** — `y = 1<<b`, `x = rem(y<<e, w)`; `w` monic degree 10,
  constant term 1, divisible by `(t+1)^2 = 5` (128 such wraps).
  Only the ten columns with `b = 10-e` are affected by the wrap (`x = w & 0x3FF`), because
  `deg(y)+e <= 10` everywhere else; the wrap therefore only matters through its low 10 bits.
* **B (FwdNorm even, G=14, 10 in / 11 out)** — `x = 1<<b`, `y = 1<<(b+e)`.
* Gate `j` has an 11-bit **class mask** `mask[j]` (bit `e`, always even since `e=0` is
  identity/absorbed by the free linear map) and an operand `op[j] < 2^(10+j)` over rows
  `X_0..X_9, v_0..v_{j-1}`; `v_j = expand(mask[j]) & XOR_{k in op[j]} row[k]`.
* Energy `E = 1000*err_rank + 50*bad_cols + bit_errs`, where `err_rank`/`bad_cols`/`bit_errs`
  come from reducing the `T_i` rows (`T_i = y_i xor x_i`) modulo `span(v_0..v_{G-1})`.
  `E == 0` means every output difference is a combination of the products, i.e. the
  outputs are `x_i + combination`, which the free linear output stage realises exactly.

`mask[j]` is expanded as a **class** mask; using the raw 11-bit integer as a column mask
gives nonsense (`v_rank 10, err 9`), which is how the first draft was caught.

## Sanity gate (checked at every start of the C program)

`PARTIAL = [(292,731),(1462,1901),(1170,2779),(682,819),(682,204),(1228,24917),
(1638,25258),(924,594),(346,396),(198,262441),(726,655459),(396,1835173),(330,918296)]`
on `w = 0x58d` must give, and does give, exactly

```
v_rank=13  err_rank=1  bad_cols=2  bit_errs=12   (E = 1112)
```

This reproduces the documented physical near-miss (`(e,j) = (4,2),(4,4)`, residual `0x77`,
3006/3070 payloads) on the 55-column basis. `PARTIAL`'s physical (weak) residual rank is 1.

## Search

4 POSIX threads (Kaggle CPU), 8 replicas each, xoshiro256\*\* per thread,
parallel tempering (`T = 0.05, 0.6, 1.5, 4, 10, 25, 60, 150`) with adjacent replica
exchange, multi-start annealing and stagnation kicks.

* thread 0 — InvNorm `w = 0x58d`, restarting between perturbed `PARTIAL` and random starts.
* thread 1 — InvNorm, wraps divisible by 5 rotated every 60 s (`0x401`, `0x58d`, then the
  remaining 126 ordered by `4*rank(X) + 2*rank(T) + rank(X∪T)`).
* thread 2 — FwdNorm even, `EVEN_14` masks fixed, operands free.
* thread 3 — FwdNorm even, masks and operands fully free.

Moves: 1-bit operand toggle, 2-bit toggle, random operand, 1-bit class-mask toggle,
adjacent swap (with downstream feedback-bit remapping), and a "promote gate to the end"
variant built from repeated adjacent swaps. A coordinate-descent warm start
(single/pair/triple class masks x single-bit operands, greedy) seeds each replica.

Two exact completions run inside the loop:

1. **one gate** — when the `G-1` prefix residual is rank 1 with residual `r`, set
   `mask = classes(r)` and solve `op` from `(M & z) + w = r`, `z ∈ span(X, v_0..v_{G-2})`,
   `w ∈ span(v_0..v_{G-2})` (quotient echelon, no search).
2. **two gates** — when the `G-2` prefix residual space has dimension <= 2, every non-zero
   element of it is solved the same way; at most two of them then close the circuit.

Because a `k`-gate completion needs the `G-k` prefix residual rank <= k and the full-state
rank is <= the prefix rank, the triggers `erank<=1` / `erank<=2` are sound.

## What was actually run (local only)

| check | result |
|---|---|
| `python3 -m py_compile` on both scripts | pass |
| `gcc -O3 -march=native -pthread -Wall -Wextra /tmp/test_norm13c.c` | clean, no warnings |
| `selftest` (PARTIAL assertion + 1000 iterations) | `v_rank=13 err_rank=1 bad_cols=2 bit_errs=12`, `SANITY OK`, 1.3-3.9 M evals/s single thread |
| end-to-end `NORM13_RUN_SECONDS=3` smoke run | pipeline writes `norm13_14_results.json`, near-miss correctly rejected (`T[0] outside span`) |
| 8 s run, 4 threads | 112.3 M evaluations (14.0 M/s aggregate), clean exit, `FINAL` emitted |

Extrapolated throughput at 900 s: **~1.2e10 evaluations** (4 threads x 8 replicas).

**No Kaggle run, no leaderboard score, no official verification.** The smoke runs above are
harness checks, not search results.

## Findings worth carrying forward

1. `E == 0` is the **strong** certificate (`T_i ∈ span(v)`), i.e. the products alone supply
   `y xor x`. The weaker, still physically legal certificate `y_i ∈ span(X, v)` is also
   tracked: it is printed as `WEAK_SOLUTION` and re-verified in Python with output masks over
   all rows. The strong certificate implies the weak one, never the reverse:
   the published 15-gate `ALG_EVEN_15` is weak-exact on the 55-column B basis but has
   strong residual rank 7.
2. `PARTIAL`'s near-miss is a **class-4 deficit**: `dim T_4 = 6`, `dim V_4 = 5`, everything
   else exact. But `span(V) != ⊕_e span(V|_e)` — one shared coefficient vector has to serve
   every class at once. Probed directly: adding class 4 to any single gate's mask
   (8 candidates, both `0x58d` and `0x401`) makes `err_rank` 1 -> 2, never 0. The classical
   per-class rank bound is necessary but not sufficient, so `PARTIAL` is not one mask bit
   away from a solution.
3. Prefix residual ranks along `PARTIAL` are 9,9,9,10,6,5,5,4,4,5,5,**2**,**1** — the last
   gate buys exactly one rank, so a one-gate completion cannot repair `PARTIAL` itself; a
   `G-2` prefix of rank <= 1 is what the completion needs, and that is what the annealer has
   to build.
4. Expected wall-clock behaviour: `err_rank` carries a 1000x weight, so the walk is confined
   to a fixed-rank basin at the lower temperatures and only the two hottest replicas cross
   rank boundaries. If the run ends without `E == 0`, the reported best is a near-miss, not a
   certificate of impossibility.

## Verification scope

* Local: PARTIAL rank certificate, energy arithmetic, C/Python cross-check of the basis and
  the output-mask solve, end-to-end JSON pipeline.
* Not run: official `verify_submission_invsqrt.py`, `kickmix`, Kaggle submission, leaderboard.

# 20261124_shapeB_cont111b — B≤111 capacity test (supersedes cont111 phases C–E)

Worker `qcc-chem-shapeb`. Follow-up to `20261124_shapeB_cont111` (v1), whose phase A/B
are valid but whose phases C–E were invalidated by an indexing bug (see that README).

## Hypothesis

`B=127 → 111` drops one inner-QROAM block (`heurT 6500 → 6054`) and the prior worker
stopped at `36.75 mHa` **while still descending** at 1,800 L-BFGS iterations. If the
limit is optimisation, a better start + longer run reaches `≤ 15 mHa` continuous and the
shape can still quantize under the 20 mHa gate. If it is capacity, the continuous floor
saturates well above 20 and the whole `B ≤ 111` frontier is dead.

## Change vs the prior work

1. **Better warm start**: the continuous `(9,127,46)` solution from kernel v1
   (`cont_9_127_46.npz`, e2 = 14.934 mHa, λ_eff 47.965) with the 16 least-damaging
   vectors removed (`s0`), in addition to the shipped-words subset (`s1`, the prior
   start) and a rank-1 **merge** start (`s2`).
2. **Long runs**: 700 iterations per start + 1,300 more on the best (2,000 total;
   the prior turn used 1,800 total from a 210 mHa start).
3. Same seed recipe one step down the frontier: `(9,105,46)` (the largest `B` with
   `rows ≤ 1024`, i.e. a 10-bit selection register and `Q=404`), 900 iterations from
   the best `B=111` solution.
4. `(9,111,46)` / `(9,105,46)` naive signed 7-bit rounding + `w` refit, to measure the
   quantization wall.

All fits: packed-pair `error_2 = ||A^T A − T||_F` with `A[(r,c),p] = Σ_b w u_i u_j`,
JAX x64 custom-VJP gradient, SciPy L-BFGS-B on `(U, w)`.

## Results (Kaggle `qingyu1232/qcc-chem-shapeb-cont111b-20261124` v1, COMPLETE 3,163 s)

### Continuous e2 vs iterations (mHa), stored in `summary.json:curves`

| start | 100 | 300 | 500 | 700 | +500 | +900 | +1300 |
|---|--:|--:|--:|--:|--:|--:|--:|
| s0 continuous-127 subset (init 715.7) | 82.1 | 61.3 | 53.8 | 48.5 | 42.0 | 36.8 | **34.0** |
| s1 shipped-words subset (init 715.9) | 80.9 | 61.0 | 53.6 | 48.4 | 42.0 | 36.8 | **34.0** |
| s2 merge (init 390,597) | 789.7 | 223.8 | 133.6 | 101.1 | — | — | — |
| (9,105,46) from best-111 (init 43.3) | 61.6 | 52.9 | 48.7 | 45.7 | 44.4 | **43.3** | — |

* The two sane starts give **identical curves** → one flat capacity basin, not an
  optimisation artifact. Still descending ≈ `−0.6 mHa / 100 iters` at 2,000.
* The merge start is far worse (the rank-1 merge of 16 signed-weight vectors cannot be
  represented by one shared direction); it needs >700 iters to reach 101 mHa.
* Reference on the same machinery: the shipped shape `(9,127,46)` free-U reaches
  **14.934 mHa** in 828 evals (v1 kernel), while the shipped 7-bit words already give
  19.9999985 mHa.

### Official metrics (`dfthc_math`, continuous, one-body rows = exact eigenvectors)

| shape | e2 (mHa) | e1 (mHa) | Λ | E_gap | λ_eff | cost fixed | ratio | cost linear | ratio |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| (9,111,46) cont | **34.00** | 9e-12 | 344.09 | 4.0843 | 52.859 | 273.34M | 1.0886 | 256.36M | 1.0210 |
| (9,105,46) cont | **43.27** | 9e-12 | 374.10 | 4.0887 | 55.158 | 284.25M | 1.1321 | 259.95M | 1.0353 |
| (9,111,46) naive 7-bit | **353.35** | — | — | — | 88.37 | 456.97M | 1.8199 | 428.58M | 1.7069 |
| (9,105,46) naive 7-bit | **359.62** | — | — | — | 87.92 | 453.07M | 1.8044 | 414.34M | 1.6502 |
| (9,127,46) shipped (ref) | 20.000 | 20.000 | 283.10 | 3.9149 | 46.918 | 251.09M | 1.0000 | — | — |

`e1` is zero by construction here (the one-body rows are the exact eigenvectors); the
20 mHa in the shipped entry is the 7-bit quantization of those rows, which is not
modelled in these continuous runs.

## Conclusion

`B=127 → 111` costs **+19 mHa of continuous error** (14.9 → 34.0), i.e. a capacity wall,
not an optimiser wall. Since the 7-bit gate needs a continuous floor around 15 mHa, and
naive rounding of a free-U solution costs ~10× in `error_2` (34 → 353 mHa, vs 15 → 20
for the bespoke shipped words), `(9,111,46)` cannot be rescued by more iterations,
better starts, or quantization. `(9,105,46)` is strictly worse. Both also price *above*
the baseline once λ_eff rises to 52.9–55.2.

## Verification level

(b) partial: official `dfthc_math.evaluate_dfthc_vectors` on continuous factorizations,
packed-pair `error_2` cross-checked against it to 1e-9. No quantized candidate, no
official verifier run, no (c) PASS.

## Files

| file | purpose |
|---|---|
| `main.py` | kernel source (v1, COMPLETE) |
| `kernel-metadata.json` | slug `qingyu1232/qcc-chem-shapeb-cont111b-20261124` |
| `out_v1/summary.json`, `out_v1/*.log` | full numbers + log |
| `out_v1/cont_9_111_46_long.npz` | best `(9,111,46)` continuous solution (U, w) |
| `out_v1/cont_9_105_46.npz` | best `(9,105,46)` continuous solution |
| `out_v1/round7_{111,105}.npz` | naive 7-bit words + refit w/W (diagnostic only) |

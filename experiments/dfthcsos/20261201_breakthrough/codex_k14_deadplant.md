**V91 k14 remains at 205 T.** I completed the Kaggle search module and recovered the archived block structure. A ≤203-T circuit has not been certified.

[Full research report, including the complete Python code block](/tmp/v91-k14-deadplant/REPORT.md) · [Runnable k14_deadplant.py](/tmp/v91-k14-deadplant/k14_deadplant.py)

**The literal `0.0` requirement changes the search.** All 285 marked words are geometrically dead, but only **112** have exactly zero incoming amplitude in the float64 reconstruction. The other 173 have amplitudes between approximately `5.48e-33` and `1.74e-16`. The final five rotations act on disjoint pairs, so with slots 0–13 frozen, changes on different words cannot cancel that drift.

| Special lows | Strict regular words | Strict low-0 words | Strict special words | Strict tail words | Fully fixed regular banks |
|---|---:|---:|---:|---:|---:|
| `(6,9)` | 77 | 12 | 22 | 1 | 33 |
| `(4,8)` | 87 | 12 | 12 | 1 | 26 |
| `(5,11)` | 90 | 12 | 9 | 1 | 29 |

For `f=0x1fff`, the fixed banks alone have rank **23** on all three splits. That rules out this functional for the four-dimensional kernel. The module screens all 8,191 functionals on Kaggle before investing in a cover.

**The archived k14 split is 7+8+8, with 39+40+41 planes.** Its second block kills `0x1fe7` and already contains four independent rank-two equations on the common low pair **`(0x00f5, 0x0a3d)`**. Direct substitution gave zero violations across all 324 equation–cell checks. Its third block kills `0x1472`. For comparison, k12 uses 8+8+8 with 43+40+41 planes and kills `0x1aff` and `0x0fa3`. The report gives the output coefficients and physical bases for both circuits.

A concrete **203-T target** for 8+8+7 is **42+39+37 planes, two singles, one terminal and 82 caches**. Its last block permits residual rank 75. The module checks explicit coverage, solves the shared dead-word and prefix equations, relaxes the special columns, and prices the emitted zero-pfix KMX. Acceptance requires exact `0.0` vector drift, unchanged k0–13 loader hashes and words, and both-pass HMR evidence on all 1,219 addresses.

On Kaggle, the first command below identifies which splits can still support the requested four-rank-one construction. The second runs the four-worker search.

```bash
python k14_deadplant.py "$V91_ZIP" /kaggle/working/k14_screen --screen-only
python k14_deadplant.py "$V91_ZIP" /kaggle/working/k14_plant \
  --workers 4 --trials 96 --cap 203 --stop-at 201 --require-four
```

`z3-solver` is optional. The pure-Python fallback is bounded, and its time to a successful completion is unmeasured. Local validation covered syntax, static checks, small algebraic witnesses and the marked tree paths. The worktree was left untouched.
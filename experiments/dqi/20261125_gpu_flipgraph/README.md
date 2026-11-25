# `20261125_gpu_flipgraph` — GPU batched flip-graph rank search for the DQI bilinear blocks

**Status: infrastructure built + throughput benchmarked; no new decomposition.**

- **Task line**: E (DQI exact Toffoli cut), the only "one term = gold" lever from
  `20261124_exact_rewrite` §7 (GF(2^12) mult, ~3,000 CCX instances, 1 term ≈ 3,000 T).
- **Runs**: shared free Colab T4 `qcc_gpu_z1` (`Tesla T4`, torch `2.14.1+cu130`),
  through `gpu_z1_exec.sh qcc-gpu-tensor` in bursts of 180 s / 420 s (serialized lock).
- **Verification level**: (a) exact GF(2) algebra / continuous search only.
  No circuit was rebuilt and no official (102,400-shot) verifier was run — this line
  produces *tensor decompositions*, not circuits, so there is nothing to claim as PASS.

## 0. Inputs (exact, re-extracted and checked)

`extract_tensors.py` rebuilds the depth-1 bilinear block tensors from the exact_rewrite
`artifacts/census.json` in a canonical left/right coordinate basis (`tensors_small.json`,
hex slices + the known term table). Every known term table reproduces its extracted
slices exactly (`known reproduces … True`), so the tensors are exact.

| block | nL×nR×nW | terms | rankL | rankR | stage |
| ---: | --- | ---: | ---: | ---: | --- |
| 42 | 12×12×12 | 42 | 12 | 12 | 13_decoder_return (GF(2^12) mult, modulus `0x1053`) |
| 70 | 35×35×24 | 70 | 35 | 35 | 03_quantum_decoder_to_field_1 |
| 99 | 24×24×24 | 99 | 24 | 24 | 03_quantum_decoder_to_field_1 |
| 25 | 16×16×12 | 25 | 16 | 16 | 03_quantum_decoder_to_field_1 |

The task-brief "26-CCX family" **does not exist**: the census has no 26-CCX depth-1
block (consistent with `20261124_exact_rewrite` §0.3 — the 26 was a gap-50 splitting
artifact; only 15 such blocks exist as isolated terms, 390 T total).

Independent check: the 42-block tensor has `dim(span slices) = 12`, all 12 slice ranks
= 12 (full), and the pure `GF(2^12)` multiplication tensor mod `0x1053` built from
scratch has the identical profile (12 slices, all rank 12) — the extracted 42-block is
the field-mult tensor.

## 1. Solver (`dqi_flipgraph_template.py` → `dqi_flipgraph.py`, `solo42.py`)

Rank ≤ r iff r rank-1 slices `l_t ⊗ r_t` span every output slice `S_k`; score =
`Σ_k |S_k mod span{l_t⊗r_t}|` (0 iff rank ≤ r).  All rows are packed into **63-bit lanes**
inside int64 words (top bit always 0 ⇒ SWAR popcount and arithmetic shifts are exact).
The batched reduction is a **column sweep**: at lane `p` the first unused term row with
bit `p` becomes the pivot and is XORed into every unused row carrying `p`; term rows are
the only pivot candidates, so the surviving slice rows are exactly their residuals.
Fully vectorised over an S-vertex batch; early exit once all r term rows are pivots.

Moves (all exact, tensor fixed): single-term factor flips, full-term replacement,
residual-directed flip (`l_t=e_i`, `r_t=row_i` of the heaviest residual slice), and a
split/collapse phase (`r+1` terms then project down by dropping one term).

Benchmark (T4, batched):

| tensor | batch S | flips/s | note |
| ---: | ---: | ---: | --- |
| 42 (r=42 control) | 2048 | 16,800 | recovers the known 42-term decomposition from `known−1 + random` |
| 42 (r=41 target) | 2048 | **28,400** | best residual **6** in 45 s (1.3 M flips) |
| 70 (r=70 control) | 256 | 1,160 | **control fails** (best 457) |
| 70 (r=69 target) | 256 | 1,360 | best residual 466 |
| 99 (r=99 control) | 128 | 1,050 | **control fails** (best 212, no improvement) |
| 99 (r=98 target) | 128 | 1,120 | best residual 236 |

Dedicated `solo42` run (S=4096, 420 s): SA best **6**, then 1,665 sweeps of exhaustive
single-bit-neighbourhood descent + directed repair + ILS kicks — never below 6.

## 2. Verdict

- **42 → 41: no certificate.** Best residual 6 (the 41-term set leaves 6 coordinate
  entries uncovered). The *sensitivity control passes* (the search recovers the full
  42-term decomposition from a one-term perturbation), so this is a meaningful bounded
  negative, consistent with NR-0021's 100k-transition result (rank 42).
- **70 → 69, 99 → 98: negative is NOT interpretable.** The sensitivity control
  (recover the known 70/99 decomposition from `known−1 + random`) fails at ~20k flips;
  as in the CPU `seeded_rank` controls, random local search has no sensitivity on these
  dense tensors. GPU throughput (1.0–1.4 k flips/s at W=1225/576) is not enough to
  reach the ~300k-transition regime the CPU studies needed.
- The 42 flip rate (28 k/s on T4, 2,048 parallel vertices) is ~3 orders of magnitude
  above the single-core CPU search (`seeded_rank.py` ran 300k steps in minutes), but the
  landscape — not throughput — is the binding constraint at r−1.

## 3. Reproduce

```
# rebuild exact tensors from the census
python extract_tensors.py ../20261124_exact_rewrite/artifacts/census.json tensors_small.json
# build the self-contained GPU script (embeds the compressed tensor payload)
python - <<'PY'
b=open('data_b64.txt').read().strip()
s=open('dqi_flipgraph_template.py').read().replace('___DATA___',b)
open('dqi_flipgraph.py','w').write(s)
PY
# run on the shared T4 (serialized wrapper)
gpu_z1_exec.sh qcc-gpu-tensor dqi_flipgraph.py 420        # all-mode, ~300 s budget
gpu_z1_exec.sh qcc-gpu-tensor solo42.py 600               # dedicated r=41 intensification
```

Artifacts here: `dqi_flipgraph_template.py` (source of record), `dqi_flipgraph.py` /
`solo42.py` (built, tensor payload embedded), `tensors_small.json`, `data_b64.txt`,
`extract_tensors.py`.

## 4. Next step

The only remaining DQI lever is still 42→41; this run confirms it needs *algebraic
structure* (a new identity / a tower rearrangement), not more local search. If pursued,
seed the flip graph from the four known GF(2^12) rank-42 constructions and search for a
3-term flip (KM "cycle") rather than single-term flips.

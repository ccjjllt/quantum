# gpu-turbo-v2 (2026-12-02)

## Hypothesis

v1 continuous points can be pushed closer to the 20 mHa gate by longer FP32 L-BFGS, then quantized without the simultaneous `cos(64*theta)` b0 homotopy. That homotopy snapped to about 925 mHa because every slot was forced at once. Progressive root-to-leaf 7-bit snap, with a separable bank-XOR-low LSB on wired slots and a free-suffix heal after each slot, should keep two-body error near the continuous floor and hold wired-slot mixed rank at or below 25.

## What changed vs `run_gpu_turbo.py`

- Same gzip/base64 embeddings of `dfthc_refit.py`, `gauge.py`, and `h8_standalone.py`. Same `T_64`, `h1_base_64`, `eval_2b_np`, `eval_full_np`, `decode_theta_np`, `decode_theta_torch`, and `encode_with_g56_cont`.
- Resume `S*_cont.npz` by `glob.glob("/kaggle/input/**/" + fname, recursive=True)`. If that file is missing, fall back to `init_v91_pruned` / `init_chol_clustered` plus the v1 Adam warmup, then the specified blocks.
- Missions, in order: S1 `(9,111,46)`, S2 `(9,105,46)`, S6 `(12,95,36)`, S3 `(14,79,31)`, S5 `(18,63,26)`. FP32 block alphas and eval budgets are the ones named in the v2 brief. FP64 polish reuses the last FP32 alpha. `LBFGS(max_iter=max_evals, max_eval=int(max_evals*1.05), history_size=40, strong_wolfe)`.
- Removed `wire_b0_only_gpu`. Added `progressive_quantize_2b_gpu` and `solve_1body_progressive`.
- Candidate modes, only if continued e2 <= 21.5 mHa: `all14_b0`, `top11_b0`, and `unwired_q7` only when `Rt*Bt+76 <= 1024` or `Bt <= 79`. Refit only if pulled e1 and e2 are both <= 20.05 mHa.
- `dfthc_refit.run` arm B (`rounds=10`, `max_evals=1000`, `kick_rounds=3`, `e2t=19.99985`, `gap_margin=1e-7`, `threads=4`, `gauge_procs=4`, `verify_after=False`), then arm A (`rounds=6`, `max_evals=600`) if B passes `e1<=20`, `e2<=20`, `E_gap>3.914898`. Loaders are compiled before `run()` because that entry point recovers words from `angle_k_*.kmb` when kickmix is importable. Unmodified `dfthcsos.verify.verify` runs only after the refit gates pass. A predecessor of a wired slot also uses step 2 during polish/CD so a +/-1 move cannot break `b0_k = b0_(k-1) XOR f XOR g`.

## Resource cost

Not run. Intended host is one private Kaggle Tesla T4 script kernel, internet off. Rough budget from the v1 timing note: about 140 s per 8000 FP32 evals. Five missions are on the order of an hour of continuation, plus quantization, refit, and up to 15x60 s compiles for each candidate that clears 20.05 mHa.

## Verification scope

- Local: `py_compile` of the generated `run_gpu_turbo_v2.py` only.
- Not run: Kaggle, kickmix, official `dfthcsos.verify`, leaderboard.
- This note is not a passing candidate.

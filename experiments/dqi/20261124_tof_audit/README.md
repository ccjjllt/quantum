# `20261124_tof_audit` — Full 102,400-Shot Failure & Structure Audit of `6f78ecdd`

- **Kernel:** `qingyu1232/qcc-dqi-tof-audit-20261124` (v1, COMPLETE in 470.51s on Kaggle CPU)
- **Verification level:** (c) Full official verifier (`102,400` shots, default salt `""`): **PASS**, `score = 309,694,874,626.0435`, `Q = 900`, `toffoli_count = 316,122.9567`, `max_toffoli_count = 318,962`, `value_errors = 4`, `phase_errors = 0`, `repetition_factor = 1.20946405`.

## Key Findings

1. **All 4 default-salt failures diagnosed (`num_nonzero_ancillas = 0`, ~413–441 of 840 syndrome bits corrupted):**
   - Shot `15263` (`batch 59, idx 159`, `error_weight = 31`): 441 syndrome bit diffs, 0 nonzero ancillas.
   - Shot `68057` (`batch 265, idx 217`, `error_weight = 30`): 413 syndrome bit diffs, 0 nonzero ancillas.
   - Shot `68989` (`batch 269, idx 125`, `error_weight = 32`): 429 syndrome bit diffs, 0 nonzero ancillas.
   - Shot `100560` (`batch 392, idx 208`, `error_weight = 17`): 421 syndrome bit diffs, 0 nonzero ancillas.
   - Eliminating these 4 failures (`R: 1.209464 -> 1.191260`) is worth **`-1.505%` DQI cost (`309.69B -> 305.03B`, ~`+0.505%` GM)**!

2. **Bilinear parity-product architecture (`6f78ecdd`):**
   - `CX`s form large parity trees around `CCX`s (e.g. 36+31 CXs around a single `CCX` in `win_08`, and `rank_update`-style parity fan-in/fan-out in `win_26`).
   - `win_21` contains `13` `CCX-CZ-CCX` sandwich candidates (`sandwiches.json`), of which several have classical bit updates (`BIT_STORE1 b49293` / `b49663`) in between (invalidating naive folding), while others (e.g. `52698215..52698235`) have invariant conditions and disjoint qubits.
   - `unread_ccx_before_r = 0`, `ccx_cancel_hits = 0`.

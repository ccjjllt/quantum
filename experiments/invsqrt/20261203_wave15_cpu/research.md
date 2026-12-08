# InvSqrt Waves 10–15 Closing Audit & Locked Champion Summary (2026-12-03 / 2026-12-04)

## Locked 3-Salt Verified Champion (Unchanged & Protected)
- **`.kmb`**: `/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt.kmb` (`326,631` bytes, SHA-256 `d8c12135a671b7a1c3269a71fb85e224e1b2226b88728890beae3cb15dc80424`)
- **`.kmx`**: `/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx` (`39,473` lines, `478,934` bytes, SHA-256 `3eed3bea787d226d897e58d38402129020797ebd3b94f018a0fb9e85572782be`)
- **Builder**: `experiments/invsqrt/20261202_ho_comp_win/build_miracle_w4.py`
- **Verified Official Scores** (`verify_submission_invsqrt.py` across Gate A `12,533,808` shots + 3x Gate B `200,540,928` shots = `614,156,592` total shots, all `PASS`):
  - Gate A (`""`): `59,870.632052`
  - Gate B (`""`): `59,870.711830`
  - Gate B (`"private-1"`): `59,870.723591`
  - Gate B (`"private-2"`): `59,870.684578`
  - Specs: `36` qubits, `39,450` ops, `rotation_count = 33.0`, `rotation_eps = 3.0347127157720326e-13`, `worst_error_over_tolerance = 0.9988234118645649` (`worst_x = 484`), `toffoli_count ~ 1,425.86`, `t_count ~ 5.50`, `reaction_depth = 1,892`.

## Exhaustive Audits & SAT/C99/LP Campaigns Executed (Waves 10–15 + `tightness_lp`/`tightness_v2`)
All heavy C99/LP/SAT jobs ran exclusively on `ccjjllt` private Kaggle CPU (`4` cores/kernel), zero local heavy compute, zero `schedule` polling:

1. **`tightness_lp` & `tightness_v2` (all 3,133,452 inputs)**:
   - `0` active dead/constant/Clifford-reducible `CCX`/`CSWAP`/`CCZ`/`Z`/`CZ`/`Z_POW` gates (`b2124` `L11237` / `L21282` never fire, already `0` TE).
   - `invfit` LP-33 refit improves `min_margin` from `58,803,256` to `58,803,289` (`Δcost = -0.00013`), and all 33 single-rotation drops are infeasible (`p=28` closest at `-38,987,484`).
2. **Wave-10 & Wave-11 (`ccx_prune_v3`, `ho1_cubic_opt`, `deferred_scan_v2`, `error_autopsy`)**:
   - `ccx_prune_v3`: `0` feasible single- or pair-Toffoli prunings (best `NET = +6.030 TE`).
   - `ho1_cubic_opt` & `error_autopsy`: Row-5 cubic tables and `4A`/`4B` error-correlation tweaks all infeasible / net worse.
   - `deferred_scan_v2`: Only causal `mm=0` `HMR` hit (`HMR_b3408_q22` at `L23961`) adds `+0.50 TE` (`CCZ if b3408`) while the 3 shared `CCX`s remain needed by `b3407..b3424` (`net > 0`).
3. **`prec_upgrade_v2` (Wave-12 `W0`)**:
   - `Div2 k=6` exact carry improves margin to `59,588,951` (`+1.912 TE` net worse) and still fails `d=[28]` (`-38,987,483`). All `R5` clean variants infeasible (`-126M` to `-381M`).
   - Extracted `04e_PostPhaser` (`L11670..12088`): `95 / 128` reachable states; coupled externally to `06_HO_mid` (`L22247..22261`) via `b534..b536`.
4. **`04_Phaser` SAT Campaigns (`sat_11351_2anc` / `_mid`, `sat_phaser_d_c_exact`, `sat_phaserc_205`, `P3a/P3b/PhC_pair1`, `P4_6rot`/`P4_7rot`)**:
   - `11351..11473` (`6.25 TE`): All `K=3,4` 2-ancilla + mid-HMR modes proved `UNSAT`.
   - `PhD_pair1` (`K=2`), `PhD_pair2` (`K=2`), `PhD_first3` (`K=3`), `PhC_pair2` (`K=3`), `P3b_full` (`K=3`), `P4_6rot_exact` (`k=7`), `P4_7rot` (`k=7,8`), `P4_y56` (`k=2`), `P4_y456` (`k=4`), `P4_y3..6` (`k=5`) all proved `UNSAT` (`<50s`). `P4_7rot k=9`, `PhD_last4 K=4,5`, `PhC_exact205 K=7` timed out at `300s–600s`.
5. **`06_HO_mid` (`HIT_s678_reach_K5` & `HIT_w2_Q_K2`)**:
   - `HIT_s678_reach_K5` (`K=5` forward) uses a depth-4 chain (`g0->g1->g2->g3->g4`) requiring `>= 3.0 TE` backward recomputation/repair (`>= 8.0 TE` vs current `7.1875 TE`); shallow `s678` variants (`K=5/6` depth<=2/3) timed out (`180s–480s`).
   - `HIT_w2_Q_K2` (`K=2`) saves `-1.00 TE` on `b_w2` but adds `3` vs `1` CCXs in `b_c1a` (`+1.00 TE`, `0.00` net TE); `w2_c0b K=2,3` timed out.
6. **`07_InvNorm` `28-CSWAP` Barrel Uncomputation (`L34024..34505`, Waves 14–15)**:
   - Exact C99 audit (`2.70s`) over all `3,133,452` inputs showed `11 / 256` reachable control states (`s=0..10` cyclic powers of `P`), collapsing `b4` (`4` states), `b02` (`3` distinct `2x2` matrices `{I, R, R^2}`), and `b12` (`5` cyclic `4x4` matrices `{I, P..P^4}`).
   - `b02` (`curr=3 -> K=2`) proved `UNSAT` across all 1- and 2-ancilla clean/dirty linear/arbitrary modes (`0.07s–0.29s`).
   - `b12` (`curr=7 -> K=4,5,6` with linear controls) proved `UNSAT` for both `anc_clean` and `anc_dirty` (`0.50s–3.91s`); arbitrary 5-state controls and joint 10-wire (`K=11..13`) timed out (`240s–480s`).

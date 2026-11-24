# `20261124_tof_bilin` — Failure Stage Trace & Exact GF(2) Bilinear Block Anatomy of `4b572141`

## Kernel
- Slug: `qingyu1232/qcc-dqi-tof-bilin-20261124` (v3 COMPLETE in `428.5 s`; v1/v2 errored on API mismatches `circuit.operations()` and `km.array(int)`).
- Output: `/Users/zhaohuaxiang/.gemini/antigravity-cli/brain/4b39dc77-f69c-4686-b5cd-a03471b8f391/scratch/dqi_tof/bilin_out/{bilin_summary.json,qcc-dqi-tof-bilin-20261124.log}`

## Observed Results

### 1. Failure Trace (`w=17` fail, `w=18` pass, `w=16` fail, `salt-gamma-3 batch 44 idx 107` `w=27` fail)
- `P(w <= 17)` under `optimal_dqi_weights ** 2`: `7.7126e-07` (`0.0790` expected shots per `102,400`).
- `gamma-3` failing indices: `(batch=44, idx=107)`, `(batch=335, idx=66)`, `(batch=393, idx=27)`.
- All 4 traced shots pass `01..02` identically, maintain `nz_anc > 0` through `03..12`, and return **`nz_anc = 0` after `13_decoder_return`**, with `s_diff = [387, 0, 425, 412]` (only `w=18` returns `s_diff = 0`).
- Striking measurement divergence in `09_root_1330_phase_to_field_3` (`3,310` HMRs):
  - `w=17` (fail): `942` ones
  - `w=18` (pass): `2,394` ones
  - `w=16` (fail): `899` ones
  - `gamma-3 b44` (fail, `w=27`): `956` ones
- Also in `07_field_2_to_root_1330_phase` (`43,745` HMRs): `[1514, 1427, 42465, 1289]` ones (`w=16` flipped), and in `11_field_3_to_field_4` (`1,561` HMRs): `[1057, 444, 1095, 447]`.

### 2. Exact Block & Peephole Findings
- **Exact `R1` sandwich in `13_decoder_return`** (1-indexed ops `52791734..52791747`):
  - `PUSH_CONDITION if b49912; CCX q742 q644 q302 if b49140; POP_CONDITION; CZ q315 q302 if b49140; ...; PUSH_CONDITION if b49912; CCX q742 q644 q302 if b49140; POP_CONDITION` -> reducible by 1 Toffoli (`CZ + CCZ`) if condition/control qubits are confirmed unmodified.
- **No trivially dead/linear-degenerate products in pure CX+CCX blocks `>=10`:** `blocks_ge10_cancelled_prods = 0`, `blocks_ge10_linear_degen = 0` across all 6 stages (`03, 05, 07, 09, 11, 13`).
- **`07_field_2_to_root_1330_phase` timeline:**
  - `0..2.7M`: `32,760` CCX + `1` CCZ, `3,495` HMRs (`0` CCX in `3.0M..4.0M`).
  - `4.0M..9.03M`: `4,026` blocks of `10 CCX + 1 CCZ` = `44,286` Toffolis under `PUSH_CONDITION if b51803`, uncomputed via `b54874` + `HMR` + `CZ`.
- **Dominant `pure_cx_ccx` block families (`rL/rR/rA` = GF(2) ranks of left, right, and combined linear forms):**
  - `99`-CCX (`122` in `03`, `4` in `05`, `34` in `07`, `49` in `09`, `124` in `13` = **333 blocks, `32,967` T**, plus `198 = 2*99` and `282 = 2*99+84`): pure depth-1, **`rL=24, rR=24, rA=48, n_out=24`**!
  - `70`-CCX (`109` in `03`, `2` in `05`, `17` in `07`, `21` in `09`, `109` in `13` = **`18,060` T**): depth-1 in `05`/`09` (`rL=35, rR=35, rA=36, n_in=36, n_out=24`), depth-2 (`42+28`) in `03`/`13`.
  - `42`-CCX (`GF(2^12)` multiply, `rL=12, rR=12, rA=24, n_out=12`) and large `k*42` depth-1 blocks with `rL=24` (`1470=35*42`, `1218=29*42`, `1050=25*42`, `714=17*42`, `672=16*42`, `588=14*42`, `504=12*42`), plus progression `1302, 1134, 966, 798` in `09` and mega-blocks `9142` (`03`), `9141` (`13`), `1477` (`05`), `1505/1357` (`07`).

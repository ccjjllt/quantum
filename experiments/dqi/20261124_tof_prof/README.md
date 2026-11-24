# `20261124_tof_prof` — Baseline `6f78ecdd` Stage & Motif Profiling

- **Kernel:** `qingyu1232/qcc-dqi-tof-prof-20261124` (v2, COMPLETE in 386.49s on Kaggle CPU)
- **Target circuit:** `dqi.kmb` from `aslan007x/qcc-v4-portfolio` (`submission.zip` sha256 `cd1e720be3b26f77790aaa95b28a21777126d0494503c52aaf8779e6d27f51e6`)
- **Circuit sha256:** `6f78ecdd636051d4d2dd8f24aaece1d454eb220aaf0df2c1d64c3d96fe22081d`
- **Verification level:** (a) full static kmx parse + (b) 1,024-shot split-chunk dynamic simulation (`4 x 256` batches, 0/0 errors in 4.02s).

## Key Measurements

| Metric | Value |
|---|---:|
| Qubits (`Q`) | `900` |
| Classical bits | `691,866` |
| Registers | `4,165` (`S0..S69` + `E0..E4094`, qubit IDs of `S0..S69` are permuted across `0..899`) |
| Total ops | `69,782,187` (`CX`: `38,856,026`, `BIT_INVERT`: `20,687,847`, `BIT_STORE0`: `5,425,604`, `CZ`: `1,773,985`, `PUSH/POP_CONDITION`: `710,906` each, `SWAP`: `557,467`) |
| Reaction depth | `40,915` |
| Static paid gates | `318,962` (`CCX`: `312,246`, `CCZ`: `6,716`, `CSWAP`: `0`) |
| Unconditional / conditional paid | `267,934` / `51,028` (`44,999 CCX + 6,029 CCZ`, max cond depth `12`) |
| Mean Toffoli (1,024 shots) | `316,131.124` (`0` value / `0` phase errors) |

## Stage Windows (`28` uniform `2.5M`-op windows; no `INFO_TAG`s in `6f78ecdd`)

- `win_00..win_06` (17.5M ops, 25% of tape): `0` Toffolis (classical `E0..E4094` preprocessing).
- `win_07..win_14` (forward decode): `127,061` mean T (peaks: `win_12` `27,113.5`, `win_13` `27,046.0`, `win_11` `23,320.9`).
- `win_15..win_16` (Chien scan): `44,420` mean T (`4,027` instances of `10 CCX + 1 CCZ = 44,297` T).
- `win_17..win_27` (uncompute): `144,650` mean T (peaks: `win_20` `33,180.9`, `win_26` `20,415.0`, `win_21` `16,490.6`, `win_18` `13,846.6`, `win_24` `13,559.7`, `win_17` `13,075.0`).

## Structural Signals

- `ccx_cz_ccx_sandwich`: `8` hits (`CCX a b t; CZ c t; CCX a b t` -> exact `-8` T candidate after context verification).
- Gap-50 paid blocks: `54,766` isolated `1-CCX` (`54,766` T), `14,110` `2-CCX` (`28,220` T), `4,027` `10-CCX+1-CCZ` (`44,297` T), `1,259` `26-CCX` (`32,734` T), `340` `42-CCX` (`14,280` T). High `CX/CCX` ratio (`~124 CX` per `CCX`) splits multiplier blocks at gap=50.

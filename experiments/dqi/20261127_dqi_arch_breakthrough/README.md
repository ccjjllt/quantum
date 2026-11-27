# `20261127_dqi_arch_breakthrough` — Turn 14: Route B (from-source core-block & width)

**Verdict: no working prototype was built. B1 (MBU in `13`) is closed at a ~39 T ceiling;
B2 (Chien scan) is closed at the 11-bit AND lower bound; B4 (`03` EEA + multiplier) is a
theoretical ≤3 % T headroom with no EEA source; B3 (width) is the only lever of the #1
scale, but its exact target is Q=852 = **12 work qubits** (48 fewer), or Q=900 at
T=283,080 (−33,051 T), and every known construction is a loss, structural or absent.
A 3-word EEA only reaches Q=888 (48 work, +0.30 GM points), not #1.**

## 1. Exact verifier legality
`data/competition/verifiers/dqi/verify_submission_dqi.py`:
- Registers: `S0..S69` = **840 qubits**, `E0..E4094` = **49,140 classical bits**; no other
  registers. Input `S_i = sum_j e_j α^{(i+1)j}`, `M_j` classical.
- Contract: `S` restored, every non-register qubit |0>, and global phase
  `(-1)^{sum_j popcount(e_j & M_j)}`. `Z_POW` forbidden.
- Simulator: `HMR` (X-basis measure+reset), `R`, classical bits, `if` conditions, `Z/CZ/CCZ/NEG`
  with classical outcomes are legal. `R(eps_plus)` from failed shots; one failed shot ≈
  0.45–0.46 % of DQI cost (≈0.05 GM).
- **The 840 S ids are contractual; Q floor = 840.** `900 = 840 S + 60 work` (50 held + 10
  scratch). Measuring work qubits and accumulating the phase classically is legal; the
  syndrome must be restored, so the 840 S ids remain.

## 2. Block budget (`4b572141`, static 318,972; `6faebf1c`/`6f78ecdd` same family)
No Dicke/Vandermonde/Gauss/lookup blocks exist in this BM/EEA decoder.

| stage | T | share | CCX | CCZ | HMR | CX | role |
|---|---:|---:|---:|---:|---:|---:|---|
| 03 `quantum_decoder_to_field_1` | 90,766 | 28.5 % | 90,670 | 96 | 12,016 | 11,923,007 | EEA/BM extraction + field 1 |
| 04/06/10/12 D16 | 850 | 0.3 % | 850 | 0 | 60 | — | field products |
| 05 `field_1_to_field_2` | 2,893 | 0.9 % | 2,893 | 0 | 271 | — | field transition |
| 07 `field_2_to_root_1330_phase` | 77,036 | 24.1 % | 73,010 | 4,026 | 43,745 | 6,017,780 | **Chien 44,297** + field→root |
| 09 `root_to_field_3` | 23,844 | 7.5 % | 23,643 | 201 | 3,310 | 3,205,049 | Forney / root→field 3 |
| 11 `field_3_to_field_4` | 14,068 | 4.4 % | 13,766 | 302 | 1,561 | 1,396,566 | field transition |
| 13 `decoder_return` | 109,515 | 34.3 % | 107,422 | 2,093 | 19,645 | 13,929,632 | fused reverse/uncompute |
| **total** | **318,972** | 100 % | 323,830 | 6,718 | 80,608 | 38.8 M | |

Q = 840 S + 60 work; peak 900, 981 width episodes; longest-lived work wires ~12.1 M ops.
qccscope on `6f78ecdd`: static 318,961, executed 316,130.62; A1 (Toffoli-erased AND) 0,
A2 (cancelling pair) 0, A3 (dead write) 8 T, A7+0 (retained repeated products) 31 T,
A4/A6 0. No local motif scale.

## 3. Decision matrix
`R=1.191260465`, base 305.041647e9, mean T 316,131.6.

| lever | legality | ΔT | ΔQ | cost | GM | verdict |
|---|---|---:|---:|---:|---:|---|
| **B1** `13` MBU/HMR | legal | **−39 T** ceiling | 0 | 305.004e9 | +0.004 % | **closed**: 19,645 HMR already capture MBU-able ANDs; 98.9 % of 13 touches syndrome; qccscope A1/A2=0, A3 8, A7+0 31 |
| **B2** Chien scan | legal | **0** | 0 | 305.042e9 | 0 | **closed**: 4,026 points × (10 CCX + 1 CCZ)=44,297; 10 CCX is the 11-bit AND lower bound; multipoint evaluation is linear (CX), the zero test is the cost |
| **B3** width / new EEA | legal | +T within budget | **−12…−48 work** | see below | **up to +3.72 %** | **highest potential, no construction** |
| **B4** `03` EEA + mult | legal | **−5.3k…−11.8k** | 0 | 293.66–299.93e9 | +0.57…+1.28 % | theoretical ≤3 %; no EEA source; all known EEA implementations worse |

### B3 exact Q/work arithmetic (correcting the shorthand)
| Q | work = Q−840 | cost at fixed T | GM | T budget vs base | headroom |
|---:|---:|---:|---:|---:|---:|
| 900 | 60 | 305.042e9 | 0 | 316,131 | — |
| **888** | **48 (−12)** | **296.962e9** | **+0.899 % (+0.30 GM pts)** | 324,733 | **+8,601** |
| **864** | **24 (−36)** | **281.127e9** | **+2.759 %** | 343,024 | **+26,893** |
| **852** | **12 (−48)** | **273.372e9** | **+3.721 %** | 352,755 | **+36,623** |

The #1 target 273.15e9 is **Q=852 at fixed T** (12 work qubits) or **Q=900 at T=283,080**
(−33,051 T). A 3-word EEA saves one 12-bit word = **12 work → Q=888 only** (+0.30 GM points),
not #1. Known Q evidence: 890Q = 50 work, mean T 327,944 (**+11,812**, 1.18k T/work), cost
309.447e9 — the 10-work cut already loses; extrapolated 48 work costs +56.6k > +36.6k budget.
H124 Q≤866 (34-work cut) +59k T (loss); H103 Q888 no construction; H005 scratch plateau
structural. **No Q=852/12-work construction exists.**

## 4. Why no prototype
- B1/B2 are closed by exact counts and the AND lower bound.
- B3 needs a **new 12-work-qubit decoder** (or a 33k T cut), not a schedule tweak. The
  `03`/`13` blocks are frozen native KMX; the atlas Q attempts are losses/structural.
- B4 needs the EEA generator; `03` is native KMX. The `uncompute` discovered-circuit source is
  a different 1,837Q/442k-T family and is not portable. The atlas H045/H046/half-gcd priced
  all known EEA alternatives worse (397k/5.7M).
- No Kaggle kernel was needed; all data are prior verified measurements or static census.

## 5. Next-turn target
Only B3 is #1-scale. Obtain/rebuild the EEA generator (not the frozen KMX) and implement a
**3-word in-place RiBM/EEA + fused reverse** with 48 work ids (Q=888, +0.30 GM points) or, for
#1, 12 work ids at Q=852 (T budget +36,623). B4 is a secondary ≤1.3 % T lever. No GPU needed
for the compiler work.

## 6. Files
`README.md`, `artifacts/decision_matrix.json`.

# `20261126_dqi_141atlas_scan` — Turn 13: full 141-hypothesis audit + block budget

**Verdict: no genuine algorithmic cut ≥ 1 % survives static/math checks on `4b572141` /
`6faebf1c`. The 10.45 % gap to Cat with 2 Qubits (273.15e9 DQI) is −33,051 mean T at
Q=900 (283,080 T) or 48 qubits at fixed T (852Q); the only blocks large enough are the
EEA forward (03, 90.8k), Chien/Forney (07, 77.0k) and the fused reverse (13, 109.5k).
Every open ≥3 % hypothesis is either closed by later work, a model without construction,
or a new-mathematics multiplier-rank question. No Kaggle kernel was needed; no build.**

## Atlas audit (141 rows)
`status`: **79 refuted, 19 confirmed, 35 open, 6 on_hold, 2 superseded**. Full machine-readable
table in `artifacts/atlas141.json` (id, idea, family, status, stage, outcome, lesson).

### H066 vs H171 — different decoder family *and* different implementation stage
- **H066** is a paper/model result on the **SomeJoint homogeneous-node** decoder: "frontier
  281 = 182 + 99 is two one-way chains, 0 mismatches / 28,925 chains, −28k..−46k mean T; not
  built." The "frontier" there is the SomeJoint 900Q/889Q line (mean 408–440k), not tonylica's
  `4b572141` (316k). Our Turn 9 chain census of `4b572141` gives **27/22/10/114** 42-block runs
  for 03/07/09/13 — the 182+99 split does not exist there.
- **H171** is the *own generator with a double-node step*: Q=890, static **374,780**, official
  **+3.66 %** vs the public best; its ≤369,570 target was missed. It did not implement the
  SomeJoint homogeneous-chain extraction; it is the built bound on the double-node idea in a
  different generator.
- So H066 and H171 differ in **both** the chain extraction/decoder family and the stage
  (paper model vs built circuit). H066's gain is not additive to H171; the only built result
  is worse than `4b572141`. Turn 10's cost table: SomeJoint 900Q 393.945e9 (+29.1 %), 889Q
  414.781e9 (+36.0 %), v9 877Q 442.121e9 (+44.9 %); even the full −46k on the 408k frontier
  leaves +14.6 %.

### DQI-relevant high-payoff hypotheses (open/on_hold)
| id | idea | verdict |
|---|---|---|
| H005 | cut DQI scratch 52→15 | open/paper; later width ledgers (H021/H075/H191) call the scratch plateau structural |
| H009 | asymmetric uncompute (unextract 1.77×) | measured; the symmetric original is 3.2× more expensive — closed (loss) |
| H044 | cheaper 12-bit inverse/reverse division | (b) no-go; (a) flip search too weak to certify |
| H045 | decoder architecture at x0.8 | no architecture reaches x0.8; lean in-place Euclid refuted by H046 (3,570 mults) |
| H063 | lean layout Q≤896 | 3/7 steps built (Q 1,016→968, −5k T); remaining not built; <1 % |
| H065 | L inverse 170 vs 192 | 22 T/kernel; small |
| H066 | double-node homogeneous extraction | SomeJoint-only paper model; not `4b572141`; H171 built +3.66 % |
| H067 | convert stage K-level sweeps | ≤60k not reachable by kernel swaps; model only |
| H095 | GF(2²⁴) rank ≤97 | no formula ≤98 found; a new mathematical result, not engineering |
| H096 | GF(4¹²) rank ≤32 (GF2²⁴ ≤96) | no; searches too weak; new math |
| H103 | Q888 rebuild + cheaper norm | 12-bit norm at 36 not excluded but no construction |
| H124 | extractor Q≤866 | best scale-free variant +59k T (x1.099) — loss |
| H139/H158 | scan cell ≤29 ANDs / inverse-value scan | best 34 ANDs (+19,961 T) — loss |
| H171 | own double-node | 374,780 static Q890, +3.66 % — fails |
| H192 | extractor final carry | alone gains 0 qubits |
| H195 | last two words at x=0/∞ | model only; value model/port/build not done |
| H186 | zero-safe in-place inversion | confirmed, −2,509 static = 0.79 % (<1 %), different baseline |
| H187 | residual failures = chain poles/degree drops | error budget, not T |

The 79 refuted + 19 confirmed + 2 superseded rows contain no DQI T cut ≥1 % beyond the
small peepholes already in `6f78ecdd` (11 T) and the 0.79 % H186.

## Block budget of `4b572141` / `6faebf1c`
`4b572141` static 318,972; `6f78ecdd` 318,961; `6faebf1c` mean 316,121.78, Q=900 (same
BM/EEA family). No Dicke / Vandermonde / Gauss / lookup blocks exist in this decoder.

| block | T | share | role |
|---|---:|---:|---|
| 03 `quantum_decoder_to_field_1` | 90,766 | 28.5 % | EEA/BM extraction + field 1 |
| 04/06/10/12 D16 | 850 | 0.3 % | field products |
| 05 `field_1_to_field_2` | 2,893 | 0.9 % | field transition |
| 07 `field_2_to_root_1330_phase` | 77,036 | 24.1 % | **Chien scan 44,297** + field→root |
| 09 `root_to_field_3` | 23,844 | 7.5 % | Forney / root→field 3 |
| 11 `field_3_to_field_4` | 14,068 | 4.4 % | field transition |
| 13 `decoder_return` | **109,515** | **34.3 %** | fused reverse/uncompute |
| **total** | **318,972** | 100 % | |

Q = 840 syndrome + 60 work (50 held + 10 scratch); peak 900, 981 width episodes. qccscope
on `6f78ecdd`: static 318,961, executed 316,130.62; A3 8 T exact, A7+0 31 T sampled,
A1/A2/A4/A6 = 0. No local motif scale.

## The 273.15e9 gap
- Target mean T at Q=900: **283,080** (−33,051 T, −10.45 %).
- Target Q at fixed T=316,132: **852** (−48 work wires; the 900Q has 60, the 890Q 50).
- A 33k cut is 30.2 % of 13, 36.4 % of 03, or 42.9 % of 07. No local/atlas-confirmed lever
  reaches that; the multiplier-rank and EEA-architecture hypotheses (H045/H095/H096) are
  the only ones of that size and are closed or new math. The 852Q width lever is closed by
  Turn 2A (no 12-wire copy/recompute) and H005/H124/H103.

## Decision
No genuine ≥1 % cut survives. No Kaggle kernel, no build, no submission. The Cat's 852Q /
283k circuit is a different decoder architecture (or a much deeper EEA rewrite); it is not
reachable by a motif, a local rewrite, or an atlas-confirmed parameter on this family.

## Files
`audit_atlas.py`, `artifacts/atlas141.json`.

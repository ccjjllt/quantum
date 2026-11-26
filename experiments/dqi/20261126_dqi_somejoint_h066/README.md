# `20261126_dqi_somejoint_h066` — Turn 10: SomeJoint + H066 feasibility

**Verdict: NO-GO. The SomeJoint homogeneous-node lineage is 29–45 % more expensive than
`4b572141`, and the H066 model's −28k..−46k mean-T gain is far too small to close the gap.
The stock 900Q needs **−92,135 T** to reach the 305.04e9 break-even; the model's best
(−46k) leaves +14.59 %. The verified 877Q SomeJoint circuit (442.12e9, 0/0 at 102,400)
needs −149,612 T. The only near-miss is the atlas's own double-node generator H171
(374,780 static, Q=890, +3.66 %), which already contains the double-node step and still
needs −11,832 T; its ≤369,570 static target was missed. No SomeJoint+H066 circuit can
drop below 305.04e9 with passing 4-salt rates on the built evidence.**

## Cost table (R = 1.191260465)
| circuit | Q | verified/measured cost | mean T | break-even T vs 4b572141 | gap |
|---|---:|---:|---:|---:|---:|
| `4b572141` tonylica | 900 | **305.042e9** (default, 0/0) | 316,131.6 | — | — |
| SomeJoint 900Q `38f0ac17` | 900 | 393.945e9 (manifest, official) | 408,266 | 316,131 | **+92,135 T (+29.1 %)** |
| SomeJoint 889Q `6349d2bc` | 889 | 414.781e9 (manifest, official) | 440,564 | 324,003 | **+116,561 T (+36.0 %)** |
| SomeJoint/Özer v9 877Q | 877 | **442.121e9** (official PASS, 102,400, 0/0) | 482,543 | 332,930 | **+149,612 T (+44.9 %)** |
| H171 own double-node | 890 | 316.206e9 (+3.66 %) | 335,107 | 323,275 | **+11,832 T** |

The verified 877Q receipt is the v9-components `dqi_verify.json`: `status PASS`, score
442,121,469,507.48, Q=877, mean 482,542.63, 102,400 shots, 0 value / 0 phase.

## H066 arithmetic

H066 claims a **−28k..−46k mean-T** cut on the frontier (408,266):

| cut | new mean T | cost | vs 4b572141 |
|---:|---:|---:|---:|
| −28,000 | 380,266 | 366.93e9 | **+20.29 %** |
| −46,000 | 362,266 | 349.56e9 | **+14.59 %** |

Even the high end leaves 46,135 T above the 316,131 break-even. On the 889Q (440,564) or
the 877Q (482,543) the gap is larger still. The H066 model is not a lever on this family
unless it is combined with a much larger architecture change.

## H171 already bounds the double-node step

The atlas's H171 is the own double-node generator: static **374,780** at Q=890, official
cost **0.46 % below stock v12 and 3.66 % above the public best**. That is 316.21e9, exactly
the +3.66 % row above. It still needs **11,832 T** to reach 305.04e9, and its stated
≤369,570 static target was missed by 5,210. Since H171 already *is* the double-node step,
the H066 model's −28k..−46k cannot be added on top of it without double-counting the same
optimization. The double-node branch was tested and did not reach the target.

## Conclusion

No SomeJoint + H066 circuit is below 305.04e9. The stock family is 29–45 % above; the
H066 paper gain is at most −46k, leaving +14.6 % on the 900Q; the one built double-node
generator is +3.66 % and already incorporates the step. **The branch is NO-GO.**

No Kaggle kernel was needed: this is exact arithmetic on the scout manifest, the v9
verified `dqi_verify.json`, and the atlas H171 receipt. No candidate, no 102,400-shot run,
no `dqi.kmb`.

## Files

| file | content |
|---|---|
| `artifacts/cost_table.json` | the Q/cost/mean-T/gap table and H066 arithmetic |
| `README.md` | this record |

No file > 50 MB was opened; no simulation or verifier was run.

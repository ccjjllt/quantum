# `20261126_combine3_6faebf1c` — Turn 12: invsqrt 6b592145 + DQI 6faebf1c + v23 chemistry

**Verified candidate `combine-3-20261126`: 78,062,117 bytes, SHA-256
`a595a0c500f982dcc51d830fe7157e66e50c158922e26bba7847ca82ae95861a`. Default-salt GM
`33.257332177`; 4-salt mean GM `33.231909603`. It improves on combine-2 (33.255301 /
33.209366) by +0.002031 / +0.022544. Nothing was submitted.**

## Composition
- **invsqrt** `6b59214530108d8c49c648f96c53b963d9b8477f8813db1edcf478bf45f6cf03` from
  `goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25737`.
- **dqi** `6faebf1cc1f0920ca413b59d484f61d7ef281cde4e4cc135765663842e9d177d` from
  `arsen123/qcc-public-frontier-full-independent-audit`, the exact bytes verified in
  `qingyu1232/qcc-dqi-motif-verify6f-20261126`.
- **dfthcsos** v23 chemistry from `goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25737`:
  15 loaders + `submission.npz` `25cab2c621e78711480aa975f42a8386414f1f2e1466c3d1f01d5be3e31cae20`.

## All 18 member SHA-256
```
invsqrt.kmb      6b59214530108d8c49c648f96c53b963d9b8477f8813db1edcf478bf45f6cf03
dqi.kmb          6faebf1cc1f0920ca413b59d484f61d7ef281cde4e4cc135765663842e9d177d
dfthcsos/angle_k_0.kmb   f2004c1f1d12f4a0028252aa3febd713856d246ff21134ca91a92348c4bf2994
dfthcsos/angle_k_1.kmb   1e2f38e4404337e150fab44dd1cc072b33bb2c3f38d15c361934d3ad1a6c2d89
dfthcsos/angle_k_2.kmb   5481ec32533e7f35d40ee37db5afcf4b78a718b4eb05d2fe7800cdb01ca86615
dfthcsos/angle_k_3.kmb   ab14b799f15e8be5229335e70ea934c829d54cc80fc3c0ae6ab884eb4da05ea0
dfthcsos/angle_k_4.kmb   2bd35bfca13d4a6b2a7f10c1e2a33c3ac88837038623cef0494ef16b313d3ccb
dfthcsos/angle_k_5.kmb   1c629ffbae3562a6c42bf786d91f608958779b40ca7642d5f75f7e54c22f3019
dfthcsos/angle_k_6.kmb   64da73de9dca109b59eb4176ee3d98c7e7a3ad43886a134a6f69539d16cdc393
dfthcsos/angle_k_7.kmb   62e9155e046ee690008bca5e0b4d8895f4955a77614d5a59fe68fb2d27eb13d1
dfthcsos/angle_k_8.kmb   d24ddafdf6ceacf743b3555eea02af6261bdb8e75edabd319bf4a42749c4412e
dfthcsos/angle_k_9.kmb   2f38d7c06cf95b17a47284dd1fe824eaadb0349fb1eb7bf31b41bf9d478d9805
dfthcsos/angle_k_10.kmb  59ee5ed9f0c42a176b3ae2d85aea3fe871473c9d5fecdbc5c15617511fc08bfb
dfthcsos/angle_k_11.kmb  8b5f5c5942d0b4748388cec7ad0135a8668dfe859d179c262a5effd82432b28c
dfthcsos/angle_k_12.kmb  edf8ba4028da728179528ddac5c84823d223f7304069fdad6c07a8eef9138061
dfthcsos/angle_k_13.kmb  7d66ccb79fae746629c432ba4de9bd54161ac68019f26717c2223cde97525aa9
dfthcsos/angle_k_14.kmb  a67a45fa8772da8537e66fdff9ca8667bbed601f2a5dec3494ffe6182e173bc8
dfthcsos/submission.npz  25cab2c621e78711480aa975f42a8386414f1f2e1466c3d1f01d5be3e31cae20
```

## Official verification (`qingyu1232/qcc-combine-3-20261126` v2, COMPLETE, 891.54 s)
| task | level | cost | key metrics |
|---|---|---:|---|
| dfthcsos | **(c) full official PASS** | `249,131,639.60` | T=13,112, Q=405, λ_eff=46.914265624, e1=19.99999996 mHa, e2=19.99999996 mHa, E_gap=3.914898 |
| invsqrt | **(b) 1-pass 3,133,452-shot PASS** | `60,927.562955` | T_eq=1,646.690891, 33 rotations, worst 0.9994718 @ x=252 |
| dqi `""` | **(c) 102,400 PASS** | `305,032,539,778.15` | val 0 / ph 0, R=1.191260, mean T=316,121.783 |
| dqi `salt-alpha-1` | **(c) PASS** | `305,031,629,058.59` | val 0 / ph 0 |
| dqi `salt-beta-2` | **(c) PASS** | `306,433,466,510.24` | val 1 / ph 0 |
| dqi `salt-gamma-3` | **(c) PASS** | `306,434,883,175.40` | val 1 / ph 0 |
| **dqi 4-salt mean** | **(c)** | **`305,733,129,630.59`** | 2 failures over 409,600 shots |

## GM
- Default salt: `33.257332177` (combine-2 `33.255301`, +0.002031).
- DQI 4-salt mean: `33.231909603` (combine-2 `33.209366`, +0.022544).
- DQI default cost is 9.1 M below 4b572141; the DQI 4-salt mean is 576.1 M below combine-2.

## Decision
The package is built and verified; **not submitted**. The default-salt GM is essentially the
public-best level (33.25737); the 4-salt mean improves by 0.0225 (mostly the DQI's lower
failure count on alpha/beta/gamma). If the coordinator wants a submission, this is the
verified candidate.

## Files
`main.py`, `kernel-metadata.json`, `artifacts/receipt.json`, `artifacts/qcc-combine-3-20261126.log`.
No `submission.zip`/`.kmb` is stored locally; only the small receipt and log were fetched.

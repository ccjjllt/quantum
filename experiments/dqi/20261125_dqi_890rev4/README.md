# `20261125_dqi_890rev4` — Turn 5: finish/unfinish decode + exact-implication audit

**Verdict: no candidate ≤ 323,276 mean T at Q=890 (or < 316,131 at Q=900) was produced, so the
102,400-shot multi-salt verifier was not run. The finish/unfinish decode is exact and closes
the arithmetic question: `finish` is 1,752 T = 16 dim24 + 1 GF12 + 1 f126; `unfinish` is
5,584 T and the +3,832 premium decomposes exactly as 16 f84 (1,344) + 15 extra GF12 (630) +
147 fused-other blocks (1,692) + 99 AND + 25 f25. The 16 f84 blocks are 60-wire D16 companion
products, not the field-4 wiring. The dqiscan audit of the full 890Q at 16,384 official +
16,384 stress shots finds 318 sample-exact drop-control CCX over the whole circuit, but
**0 in `unfinish`**; the 4b572141 audit (goodpjw242's own 294,912+262,144-shot scan) finds
only the two public exact cuts (2 T) and the 8 zero-test cuts that fail 4/102,400 — rejected.**

## Kernels (Kaggle CPU `qingyu1232`, private, no internet)
| slug | version | status |
|---|---|---|
| `qcc-dqi-890rev4-extract-20261125` | v1 | **COMPLETE** |
| `qcc-dqi-890rev4-scan-20261125` | v1 | **COMPLETE** |

## 1. Exact finish vs unfinish decode

`extract_stage.py` splits the 890Q `175a61e3` tape at its `@enter` tags and segments each
stage into maximal pure runs. The block families (CCX counts) are:

| stage | T | blocks | composition |
|---|---:|---:|---|
| `finish` | **1,752** | 18 | 16 dim24 (1,584) + 1 GF12 (42) + 1 f126 (126) |
| `unfinish` | **5,584** | 297 | 16 dim24 (1,584) + **16 f84 (1,344)** + 17 GF12 (714) + **147 other (1,692)** + 99 AND + 1 f25 (25) + 1 f126 (126) |
| `synthesis` | 27,846 | 34 | 25 chain42 (25,200) + 8 other (2,520) + 1 f126 (126) |
| `unsynthesis` | 37,075 | 902 | **34 f84 (2,856)** + 35 GF12 (1,470) + **370 other (27,670)** + 456 AND + 1 dim24 (99) + 1 chain99 (1,485) + 4 chain42 (2,688) + 1 f126 (126) |

The **+3,832 T unfinish premium is exactly**:

```
16 f84        1,344
15 extra GF12   630   (714 - 42)
147 other     1,692
99 AND            99
1 f25             25
----------------------
              3,832
```

The 16 f84 blocks are 60-wire blocks of 84 CCX. Their wire sets do **not** match the tonylica
D16 field-4 wiring (best overlap 25 of 93 wires; field-1/2/3 no better); they are the
site-specific 84-term companion formula (`arithmetic.py` `product_term`), not the field-4
input/output map. The 147 `other` blocks are the fused recomputation chain; the 16 dim24 and
the f126 are the mirror of `finish`.

`unsynthesis` carries 34 f84 (2,856 T) + 27,670 T of fused `other`; its premium over
`synthesis` is 9,229 T. The 890Q reverse total has **52 f84 maps** (16 unfinish + 34
unsynthesis + 2 unextract) against the 900Q `13`'s **14**; the extra 38 × 84 = **3,192 T**,
and the fused `other` chain is **120,452 T vs 41,345 T** in the 900Q `13`. The E-line gain is
therefore in the fused `other` chain, not in a multiplication-count knob.

## 2. Uncompute-journaled prototype — why it is not built here

The `uncompute` source (`alexchilton/uncompute-dqi-port`) has the exact template:
`bm.reverse()` replays a `Journal` of conjugates; `emit_free` erases written term lists by
demolition measurement + phase fixups at 0 T; `omega_restore` / `unmonicize` are the reverse
of `omega` / `monicize`. The 890Q `unfinish` is a **fused native-KMX** implementation of the
same algebra, but its 147 `other` blocks and 16 f84 blocks do not expose the journal or the
algebraic operand roles. A local replacement would have to decode those blocks back into
`bm`/`omega`/`sweep` operations and re-emit them; this is the multi-turn E-line port, not a
tape edit. The exact block decomposition above is the prerequisite; no local rewrite of the
f84/gf12/other blocks was found to be algebraically valid (the f84 is not a field-4 map, and
the 147 `other` blocks are not 42-multiple chains).

## 3. dqiscan exact-implication audit

### 890Q `175a61e3`
`dqiscan890.py` runs goodpjw242's bit-parallel `dqiscan.c` on the full 890Q tape at 16,384
official + 16,384 stress shots (32,768 total). The scanner covered **323,830 CCX + 8,188 CCZ**.
Per-signature results (deduplicated):

| candidate | official `c=0` | stress `c=0` | both |
|---|---:|---:|---:|
| drop control b (`a&~b` never 1) | 380 | 377 | **318** |
| drop control a (`~a&b` never 1) | 25 | 25 | **22** |
| delete (`a&b` never 1) | 95 | 22 | **22** |

**In `unfinish`, 0 CCX have a zero-failure implication** (all three modes). The 318 candidates
are elsewhere in the tape (mostly the forward/zero-test chains); 16,384 shots is not a proof —
the goodpjw242 audit shows zero-test cuts that pass 16k but fail 4/102,400. No candidate was
promoted.

### 4b572141
Inspected `goodpjw242` Cell 7/8 and `dqiscan.c`. Its own 294,912 official + 262,144 stress
scan and the official verifier show:
- exact: evgendvorkin's `CCZ q103 q54 q163 -> CZ q103 q54` and ozertuu's deleted
  `CCZ q63 q507 q204 if b49140` — **2 T total**;
- approximate: the eight zero-test `CCX -> CX` positions 17–24, which fail **4 value checks
  in 102,400** at the default salt (`6f78ecdd`, 318,962 T). **Rejected** per the brief.
There is no provable 0-failure rewrite of more than 2 T in the published 4b572141 edits; the
remaining candidates are sample-exact only.

## 4. Gate and verification

No mean T ≤ 323,276 (Q=890) or < 316,131 (Q=900) candidate exists from the local tools.
No 102,400-shot run was made; no `dqi.kmb` was saved. Verification level: **(a) static block
decode + (b) 32,768-shot value scan**; not (c).

## 5. Next-turn target

1. Port the `uncompute` `bm.reverse()`/`omega_restore` journal to the 890Q algebra: decode the
   147 `other` blocks of `unfinish` and the 370 of `unsynthesis` into `bm`/`omega`/`sweep`
   operations, then re-emit with demolition + recompute-only-erased.
2. Use the 13 parked wires as scratch (idle through unfinish/unouter/unsynthesis) and restore
   them before `unextract`.
3. Target the measured +13,163 T idle-window premium; accept only mean T ≤ 323,276, then run
   the official verifier at 102,400 shots × default + 4 salts, 0/0.

## 6. Files

| file | content |
|---|---|
| `extract_stage.py` | finish/unfinish/synthesis/unsynthesis block decode (`…-extract-20261125` v1) |
| `dqiscan890.py`, `scan/` | 32,768-shot dqiscan audit (`…-scan-20261125` v1) |
| `artifacts/stage_blocks.json` | exact block families and f84 wire sets |
| `artifacts/finish.kmx`, `artifacts/unfinish.kmx` | the two stage tapes |
| `artifacts/scan/scan890_official.txt`, `scan890_stress.txt` | per-CCX/CCZ implication counts |

No file > 50 MB was opened locally; the 105 M-op scan and all tape assembly ran on Kaggle CPU.

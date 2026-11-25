# `20261125_dqi_890rev5` — Turn 7: measurement-release prototype on 890Q unfinish/unsynthesis

**Verdict: the T target is reachable in count but not in algebra. Replacing all 7,656 exact
compute/use/uncompute CCX pairs in `unfinish` + `unsynthesis` with the generator's
`HMR + CZ` release gives static T 324,986 and mean T 320,289.2 (< 323,276), but the circuit
fails 1,024/1,024 shots. Even the unfinish-only 1,136-pair subset fails 1,024/1,024. The
CCX targets are not clean temporary ANDs; they are XOR accumulators (the CCX is
`t ^= a&b`, not `t = a&b`), so the X-basis demolition destroys the held value. No candidate
was built; no 102,400-shot verifier was run.**

## Kernels (Kaggle CPU `qingyu1232`, private, no internet)
| slug | version | status |
|---|---|---|
| `qcc-dqi-890rev5-release-20261125` | v1 | **COMPLETE** |
| `qcc-dqi-890rev5-filter-20261125` | v1 | **COMPLETE** |

## 1. Exact finish/unfinish decode (carried from Turn 5)

| stage | T | composition |
|---|---:|---|
| `finish` | **1,752** | 16 dim24 (1,584) + 1 GF12 (42) + 1 f126 (126) |
| `unfinish` | **5,584** | 16 dim24 (1,584) + **16 f84 (1,344)** + 17 GF12 (714) + **147 other (1,692)** + 99 AND + 1 f25 (25) + 1 f126 (126) |
| `synthesis` | 27,846 | 25 chain42 (25,200) + 8 other (2,520) + 1 f126 (126) |
| `unsynthesis` | 37,075 | **34 f84 (2,856)** + 35 GF12 (1,470) + **370 other (27,670)** + 456 AND + 99 dim24 + 1,485 chain99 + 2,688 chain42 + 126 f126 |

The +3,832 T unfinish premium is exactly 16 f84 (1,344) + 15 extra GF12 (630) + 147 other
(1,692) + 99 AND (99) + f25 (25). The 16 f84 blocks are 60-wire D16 companion chains, not the
field-4 wiring; the 147 `other` blocks are the fused recomputation chain.

## 2. What the release prototype did

`journal_release.py` scans the pure blocks of `unfinish` and `unsynthesis` for a repeated
`CCX qa qb qt` where:
- the same `(qa,qb,qt)` occurs again later;
- `qt` is never a target between the two occurrences (value preserved);
- `qt` is used as a control at least once (a compute / use / uncompute pair).

For each such **second** CCX it substitutes the generator's own release idiom:

```
HMR qt b49140
CZ qa qb if b49140
```

The full rewrite replaces **7,656** CCX: **1,136 in `unfinish`**, **6,520 in `unsynthesis`**.
Static T drops **332,642 → 324,986**; the 1,024-shot dynamic mean T is **320,289.2`
(below the 323,276 break-even). But the decode fails **1,024 value errors / 0 phase errors**
on every shot.

`journal_filter.py` tried subsets by the kind of operation consuming the target between
compute and uncompute:

| mode | replacements | new T | mean T (1,024) | value errors |
|---|---:|---:|---:|---:|
| `cx` (target used only as a CX source) | 7,656 | 324,986 | 320,289.2 | **1,024** |
| `cxcz` | 7,656 | 324,986 | 320,289.2 | **1,024** |
| `cz` (CZ/CCZ only) | 0 | 332,642 | 327,943.6 | 0 |
| `unfinish` only (all use kinds) | 1,136 | 331,506 | 326,809.8 | **1,024** |

All 7,656 pairs are `cx`-use; the `cz` mode is a no-op (0/0 baseline). The failure is
structural, not a bad subset: the CCX targets are **XOR accumulators**, not clean temporary
ANDs. The generator's `and_compute` allocates a fresh |0> target; the 890Q's pairs start from
a nonzero target (`t ^= a&b`), so the X-basis demolition `HMR qt` destroys the held value and
the CZ fixup cannot restore it. This is exactly why the 890Q's fused generator did not use the
release idiom for these pairs.

## 3. Could a < 2,500 T unfinish be re-expressed over the 13 zero + 13 parked wires?

No valid local re-expression was found. The 13 zero wires are the unfinish scratch; the 13
parked wires are live state needed in `unextract`. The only cheap rewrite (measurement
release) fails on the nonzero targets. A journaled algebraic reverse would need to reconstruct
the operand roles of the 16 f84 + 147 other blocks and re-emit `bm`/`omega`/`sweep`
operations; that is the multi-turn E-line port, not a tape edit.

## 4. Secondary: 4b572141 exact-implication audit

Inspected goodpjw242 Cell 7/8 and `dqiscan.c`; its 294,912 official + 262,144 stress scan and
the official verifier show:
- exact: evgendvorkin's `CCZ q103 q54 q163 -> CZ q103 q54` and ozertuu's deleted
  `CCZ q63 q507 q204 if b49140` — **2 T total**;
- approximate: the eight zero-test `CCX -> CX` positions 17–24 fail **4/102,400** at the
  default salt (`6f78ecdd`, 318,962 T) — **rejected**.
No provable 0-failure rewrite above 2 T exists in the published 4b572141 edits.

## 5. Gate and verification

No valid candidate reaches mean T ≤ 323,276 (the failing release is not a candidate). No
102,400-shot run was made; no `dqi.kmb` was saved. Verification level: **(a) static decode /
pair census + (b) 1,024-shot simulation**; not (c).

## 6. Next-turn target

The release route is closed. The only remaining DQI path is the journaled algebraic reverse:
decode the 147 `other` blocks of `unfinish` and 370 of `unsynthesis` into `bm`/`omega`/`sweep`,
then re-emit with `emit_free` demolition only where the target is a clean AND (not an XOR
accumulator). The 13 parked wires can supply scratch, with restore before `unextract`.
Accept only 0/0 at 1,024 and then 102,400 × default + 4 salts.

## 7. Files

| file | content |
|---|---|
| `journal_release.py` | full 7,656-pair release prototype (`…-release-20261125` v1) |
| `journal_filter.py`, `filter/` | cx/cz/cxcz/unfinish-only subsets (`…-filter-20261125` v1) |
| `artifacts/release_result.json` | T 324,986, mean 320,289.2, 1,024 value errors |
| `artifacts/filter_result.json` | all modes; `cz` no-op 0/0; others 1,024 errors |
| `artifacts/logs/` | kernel logs |

No file > 50 MB was opened locally; all 105 M-op rewrites/simulations ran on Kaggle CPU.

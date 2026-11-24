# `20261124_width_profile` — Width closure for `4b572141` (900Q → 899Q?)

**Verdict: WIDTH CLOSED.** There is no peak cut that costs < ~700 Toffoli per qubit removed.
`Q_min = 900` for this gate stream; the only remaining Q lever is an algorithmic reschedule of the
5×12-wire private working set (not a peak cut, changes the gate stream, must be re-verified).

- **Verification level:** (a) static full-tape liveness/occupancy proof + (b) sampled state read-outs
  (1,024-shot marginal non-zero counts at 23 checkpoints). **No candidate was built; no verifier run.**
  Nothing here is claimed as PASS.
- **Kernels used (all COMPLETE):**
  - `qingyu1232/qcc-dqi-q900-occupancy-20261124` **v2** (authoritative liveness/colouring proof, 201.8 s)
    → `../20261124_q900_opt/artifacts/kernelA_v2/`
  - `qingyu1232/qcc-dqi-width-anc60-20261124` (15-peak, 70 shortest eager intervals each)
  - `qingyu1232/qcc-dqi-width-truezero-20261124` (state read-outs at 23 timestamps)
  - `qingyu1232/qcc-dqi-width-audit900-20261124` (645 windows at 900 live, min-CCX/min-len histograms)
  - `qingyu1232/qcc-dqi-width-truecurve-20261124` (occupancy curve), `-plateaus-`, `-deepdive-`,
    `-remedy-`, `-wininspect-`, `-windows-`, `-capprobe-`, `-anatomy-`, `-reclaimaudit-`
- Target: `4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52` (900Q, 69,782,188 ops,
  318,972 static / 316,131.6 mean T, 4-salt cost 306,309,219,260.62).
- Reusable evidence: `../20261124_q900_opt/README.md` (Part 1 has the proof; Parts 2–4 the 890Q frame).

## 1. Why width is the binding question

`cost = R(ε+) · Q² · mean_T`. `−1Q = −2/900 = −0.2222 %` of cost ≈ **702 T/shot break-even**.
So a cut is worth doing only if the *paid* Toffoli cost it adds is < 702 T/shot, and it must remove a
wire at **every** 900-live instant.

## 2. Measured occupancy (not an estimate)

| Metric | Value |
|---|---:|
| `Q = 840 syndrome + 60 work` | `900 = (70 + 5) × 12` |
| Peak simultaneous live qubits (reset-split segments) | **900** (naive `[first,last]` also 900) |
| First instant with 900 live (`03_quantum_decoder_to_field_1`) | op **20,136,461** |
| Windows at 900 live (2.5 M-op windows / total) | 645 windows, **12,091,721 ops** |
| Same after eager depth-0 R/HMR hoisting | **10,354,745 ops** still at 900 (peak unchanged) |
| 900-live windows across quantum stages | **227 in all 7 stages** |
| Syndrome-only / work-only peak | 840 / 60 |
| Work-wire conflict graph | **K₆₀** (all 1,770 pairs overlap; DSATUR needs 60 colours) |
| Shortest work segment through the peak | **8,907 ops** (median 1.84 M) — no "constant holder" |
| Hold wires at peak (re-preparable |0>) | **0** |

`validate_registers` requires `S0..S69` to be 12 **distinct, pairwise-disjoint** qubits each, so the
840 syndrome wires can never share an id. With K₆₀ on the 60 work wires, every one of them needs its
own id at the peak → **≥ 900 ids are simultaneously required**.

## 3. The paid-cut budget (the actual question)

15 peaks were sampled (70 shortest eager-live intervals each, `anc60.json`):

| peak | nonzero q | zero q | zero-CCX intervals /70 | min interval (ops) |
|---|---:|---:|---:|---:|
| `b20` (21.06 M) | **900** | **0** | 49 | 1,113,077 |
| `w47_75` (47.76 M) | **900** | **0** | 25 | 180,278 |
| `w48_85` (48.86 M) | **900** | **0** | 21 | 157,167 |
| `w64_00` (64.17 M) | **900** | **0** | 11 | 74,338 |
| `w65_75` (65.81 M) | **900** | **0** | 4 | 163,301 |
| `b68` (68.48 M) | **900** | **0** | 12 | 1,113,257 |
| `scan` (36.99 M) | 890 | 10 | 16 | 1,355,539 |
| `w31_40` (31.41 M) | 840 | 60 | 26 | 104,596 |
| others (7) | 851–888 | 12–49 | 2–41 | 48,196–1,586,888 |

- At **six disjoint instants the true data width is 900** (`nonzero_q = 900`, `zero_q = 0`). A 899Q
  circuit must therefore eliminate one live *value* independently at **each** of the six.
- Budget per elimination: `702 / 6 ≈ 117 T/shot`. The smallest arithmetic unit in the tape is a
  42-T GF(2¹²) multiply — and a recompute also needs its operands to stay live through the peak, so
  it costs a wire instead of freeing one (pebbling: no net reduction).
- No interval anywhere is short: `span_le_5k = 0` at **all 15 peaks**; at `b20`, `scan`, `b61`, `b68`
  even `span_le_1M = 0`. There is no short-lived scratch wire to spill.
- The many `zero_ccx` intervals (up to 295 live at `b20`) are **linear surrogates**: each is read as a
  CCX control later (e.g. 1,264–1,700 `CX` in the 49 zero-CCX `b20` intervals), so it cannot be dropped.
- `scan` is `840 + 50 untouched + 10 zero_hold = 900`; the 10 `zero_hold` wires are re-used later, and
  the 890 non-zero wires are not removable either (all six true-900 peaks are outside `scan`).

## 4. Conclusion

**Width closed.** Any 899Q renumbering is impossible (K₆₀ + 840 contractual syndrome ids + 900 live at
20.136 M). Any *paid* peak cut must be repeated at six disjoint 900-value instants inside a 702 T budget
(≈117 T each), while every candidate value's lifetime is ≥ 74 k ops (≥ 1.1 M at `b20`/`b68`) and its
recompute needs the operands kept alive — i.e. it cannot free a wire. No cut < 700 T exists.

The only surviving Q route is the algorithmic one identified in `20261124_q900_opt` §7: `900 = (70+5)×12`,
so dropping one of the five 12-wire private blocks gives `Q = 888` (`−2.67 %` cost ≈ `+0.9 %` GM), but it
is a reschedule of the EEA working set, not a peak cut; it changes the gate stream and must be re-verified
at 102,400 shots × ≥4 salts.

## 5. Reproduction of the peak table

```python
import json, statistics
d = json.load(open("out_anc60/anc60.json"))
for k, v in d["peak_reports"].items():
    s = v["shortest_70"]
    print(f"{k:8} live={v['eager_live']} zeroq={v['zero_ccx_live_count']} "
          f"minlen={min(x['len'] for x in s)} medlen={int(statistics.median(x['len'] for x in s))} "
          f"zero_ccx={sum(1 for x in s if x['ccx']==0)} span<=5k={v['span_le_5k']}")
```

`nonzero_q / zero_q` come from `out_truezero/truezero.json`; the K₆₀/DSATUR proof from
`../20261124_q900_opt/artifacts/kernelA_v2/ancilla_segments.json`.

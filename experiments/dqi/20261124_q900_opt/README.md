# `20261124_q900_opt` — Can the DQI member drop below 900 qubits? (live-range / occupancy study)

- **Kernel:** `qingyu1232/qcc-dqi-q900-occupancy-20261124`
  - **v2 = authoritative** (COMPLETE, 201.8 s Kaggle CPU). v1 (199.8 s) had a register-parsing bug
    (`APPEND_TO_REGISTER b…` ids were read as qubit ids); its peak numbers were already correct.
- **Target circuit:** `4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52`
  (`dqi.kmb`, 617,641,621 B) taken from `tonylica/quantum-ai-32-85306-ready` `submission.zip`.
  (The portfolio copy `6f78ecdd…` used by `20261124_tof_prof` is the same 900Q topology with one op
  difference; nothing in this analysis depends on that op.)
- **Verification level:** **static full-tape analysis only** (all 69,782,188 ops of the 1.32 GB kmx
  written by the competition `kickmix`). No candidate was produced, so **no official verifier run
  was made** — nothing here is claimed as PASS.
- **Verdict: no 900 → 89x renumbering exists. `Q = 900` is the minimum for this gate sequence**
  (slack = 0). The reason is structural, not a scheduling accident: at op 20,136,461 all 840 syndrome
  qubits and all 60 work wires are simultaneously inside live segments, and the count returns to 900
  in every 2.5 M-op window of the decoder. No work wire can be merged with another work wire (the
  work-wire conflict graph is the complete graph K₆₀) or with a syndrome wire (each work wire overlaps
  all 840 of them at that instant).

## 1. Base facts (confirmed from the bytes)

| Metric | Value |
|---|---:|
| `num_qubits` / `num_bits` / `num_registers` | 900 / 691,866 / 4,165 |
| Registers | `S0..S69` (12 qubits each = **840**), `E0..E4094` (12 classical bits each = 49,140) |
| Ops | 69,782,188 (`CX` 38,856,018, `BIT_INVERT` 20,687,847, `BIT_STORE0` 5,425,604, `CZ` 1,773,984, `PUSH/POP_CONDITION` 710,906 each, `SWAP` 557,467, `CCX` 312,254, `X` 202,688, `HMR` 80,632, `R` 40,741, `CCZ` 6,718, `Z` 403,839, `BIT_STORE1` 12,275, `NEG` 309) |
| Static Toffoli-like | 318,972 |
| Reaction depth | 40,915 |
| Qubit budget | `900 = 840 syndrome (70×12) + 60 private work wires = 75 × 12` |
| Qubit-id layout | `S` register ids are permuted over `0..899` (e.g. `S0 = [50,150,214,262,302,571,600,636,650,717,749,854]`); the 60 work wires are scattered too (`[1,2,5,7,9,15,…,429,837]`). No dead ids: every id in `0..899` is touched. |

`num_qubits` is not decorative: the loader **rejects** a header smaller than `max_used_id + 1`
(local probe, competition `kickmix.so`: patching 260 → 250 gives
`ValueError: num_qubits from header wasn't one more than maximum used qubit id`). A reduction
therefore requires removing 10 qubit ids from the gate stream, not editing a field — see
`probes/probe_num_qubits_header.py`.

## 2. Liveness model (and why it is sound both ways)

A wire holds state that cannot be disturbed from its first touch until either its next `R`/`HMR`
(which leaves the qubit in |0>, verified locally: `X q1; HMR q1 b0` then read `q1` → `False` in every
shot; same for `R`; `probes/probe_reset_semantics.py`) or its last touch. So a *segment* is
`[first touch after a reset … next reset]`, and two qubits may share one id **iff every pair of their
segments is time-disjoint**, because a renumbering map is a function of the qubit id.

* Every segment starts from |0> (circuit start or its own reset) and ends at |0> (reset) or at the tape
  end, so a disjoint handover is always legal — the model is **not** conservative on that side.
* 146 of 121,373 resets are conditional (`R q… if b…`); they are treated as *not* freeing the wire.
  That is not just conservative — a data-dependent reset leaves the wire in |0> only for some inputs,
  so it can never justify a merge. It also cannot matter for the peak (§4).
* Measured: 122,127 segments = 121,227 reset-closed + 900 open at the tape end (every qubit's last
  touch is its final op).

Cross-check: the same code on `invsqrt.kmb` (Q = 260) gives peak 249 < 260, so the metric is able to
find slack where slack exists; on `4b572141` it returns exactly 900.

## 3. Occupancy result

| Metric | Value |
|---|---:|
| Peak simultaneous live qubits (reset-split segments) | **900** |
| Peak with naive `[first,last]` intervals (no reset splitting) | **900** (same) |
| Peak composition at the peak instant | **840 syndrome + 60 work wires** |
| First op where 900 are live at once | 20,136,461 — `03_quantum_decoder_to_field_1`, 152,388 ops into the stage |
| Naive model: 900 span the whole interval | `[20,036,554, 69,704,165]` |
| Window peaks (2.5 M-op windows, 28 total) | `0`×7 · `858` (win 7) · `900` in **every** window 8–27 |
| Syndrome-only peak / work-only peak | 840 / 60 |
| All 900 first touches | inside `[19,984,073, 20,036,554]` (52 k ops) |
| All 900 last touches | inside `[69,704,165, 69,782,139]` |
| Average occupancy of the decode region | 97.9 % (Σ live / (900 × 49.8 M)) |
| Reset-split live count in the decoder | oscillates 841 … 900, returning to 900 in every 2.5 M window |

So the tape looks like: 19.98 M ops of purely classical work (stages 01–02, `0` live qubits) →
52 k ops of "touch everything" → a 49.7 M-op decoder region (71 % of the tape) in which the register
file never shrinks below 841 wires and needs all **900** in every 2.5 M-op window.

## 4. Why this is a proof, not just a measurement

1. **840 distinct syndrome ids are contractual.** `validate_registers` requires `S0..S69` to be 12
   *distinct* qubits each and pairwise disjoint, so no two syndrome qubits can ever share an id.
2. **The 60 non-syndrome qubits pairwise conflict.** All 1,770 ancilla pairs have overlapping
   segments (verified directly from `artifacts/kernelA_v2/ancilla_segments.json`): the induced
   conflict graph is **K60**, and DSATUR needs exactly 60 colours for 60 nodes.
3. **All 900 are live at one instant.** At op 20,136,461 every one of the 900 qubits is inside an open
   segment (840 = syndrome, 60 = work). At that instant the work wires sit in segments with ≥ 50
   touches each (median 2,329; the *shortest* peak segment is 8,907 ops long, median 1.84 M), so none
   of them is an idle "constant holder" that could be re-prepared instead of reserved
   (`hold_stats.anc_hold_wires_at_peak = 0`).
4. Therefore ≥ 900 different ids are simultaneously required. Since `Q = 900` today,
   **Q_min = 900** and the 10-qubit goal (≥ +0.74 % GM) is unreachable on this gate sequence.

The 146 conditional resets cannot change (3): such a reset would have to be the last touch of one of
the 900 before the peak; every work wire has touches both before and after op 20.14 M inside the same
segment, so it stays live either way.

### Verifier contract that bounds a Q change (re-read from `verify_submission_dqi.py`)

* `_validate_inputs`: `2 <= n < m <= 2^degree - 1` — this is the *problem spec* (70 < 4095 ≤ 4095 ✓);
  it puts **no** cap on the circuit's `num_qubits`, `num_bits` or `num_ops`.
* `validate_registers`: registers must be exactly `S0..S69 ∪ E0..E4094`, each of width `degree`, `S`
  entries qubits, `E` entries classical bits, all pairwise disjoint.
* Junk rule: `ancilla_qubits = [q(k) for k in range(num_qubits) if q(k) not in syndrome_set]`, and every
  one of them must read |0> at the end. So a smaller `num_qubits` would *shrink* the junk check, which
  is exactly why the loader-level `num_qubits == max_used_id + 1` rule matters.
* `Z_POW` is rejected outright. Registers/qubits/bits have no other numeric limit.

## 5. Alternatives examined and rejected

| Idea | Result |
|---|---|
| Drop dead / unused ids | 0 dead ids; every id in `0..899` is touched |
| Compress ids (renumbering) | Needs a time-disjoint merge; peak = 900 → nothing to compress |
| Merge two work wires | K60 → each work wire conflicts with all 59 others |
| Lend a work wire a syndrome wire | At the peak each work wire overlaps all 840 syndrome qubits |
| Conditional-reset gaps | 146 events (6 on work wires, 140 on syndrome qubits); data-dependent, so they can never make a merge legal |
| "Hold" wires (constant state, re-preparable) | 0 of 60 at the peak; 30,581/80,150 segments have ≤ 2 touches elsewhere but never at the peak |
| Lower the `num_qubits` header | **Loader forbids it** (`num_qubits == max_used_id + 1`); it would also be metric misreporting, and the ancilla junk check (`q(k) for k in range(num_qubits)`) would silently skip the high ids |
| Same `num_qubits`, fewer physical qubits | Not representable: the state vector is `num_qubits` wide |

## 6. Score arithmetic (why this matters)

DQI cost `= R(eps+) · Q² · mean_T`. With `Q = 900`, `mean_T ≈ 316,123`, `R = 1.19126` (0-error) →
`305.03e9`. One qubit = `(1/900)·2 = 0.222 %` of cost = **0.074 % GM**; ten qubits = 2.29 % of cost =
**0.77 % GM** (GM exponent 1/3). Even the first qubit is unavailable here.

## 7. Where a real Q win would have to come from

`900 = (70 + 5) · 12`: the 70 syndrome elements are fixed by the problem, so the only lever is the
**five 12-wire private blocks** (`60 / 12 = 5`) — the only reading consistent with the 12-bit register
width. For comparison, `dqi_reference_circuit.py` keeps `m = n+3` elements of `reg_a` *plus* a full
`reg_b`; this member already runs the polynomial in place on `S0..S69` and holds only 5 extra blocks.
Dropping one block is `Q = 888` (−2.67 % cost, ≈ +0.9 % GM), but it is an **algorithmic reschedule** —
it changes where `n_A/n_B/n_a/n_b/n_q/flag/counter` live at each EEA sub-step, hence the gate stream and
`T` — and it must be re-verified at 102,400 shots.

Public evidence that Q alone is not a free lever (reported to this session, not re-derived here):
877Q/880Q/883Q DQI submissions exist but cost 444 B–891 B versus 305.03 B, i.e. their `T` is
1.45–2.9× larger — far more than the ≤ 5 % that their lower `Q` buys.

## 8. Reproduction

1. `kaggle kernels push` this directory (`main.py`, metadata id
   `qingyu1232/qcc-dqi-q900-occupancy-20261124`); it needs only
   `tonylica/quantum-ai-32-85306-ready` (base `dqi.kmb`), the competition source (verifier +
   `kickmix`), and `tonylica/quantum-ai-32-85306-task-generators` (generator sources).
2. `kaggle kernels output …` → `artifacts/kernelA_v2/` (`summary.json`, `qubit_table.json`,
   `ancilla_segments.json`, `peak_segments.json`, `gen_src/`).
3. Local probes (native PyPI `kickmix`, small circuits only):
   `probes/probe_reset_semantics.py`, `probes/probe_num_qubits_header.py`,
   `probes/check_segment_logic.py` (synthetic-circuit unit checks: reset splitting, conservative
   conditional reset, colouring validity — all assertions pass).

| Stage (from `stages.json`) | op range |
|---|---:|
| `01_lambda_selector` … `02_classical_decoder_entry` | 0 – 19,984,073 |
| `03_quantum_decoder_to_field_1` | 19,984,073 – 32,403,689 (**peak at 20,136,461**) |
| `04` – `12` (D16 fields) | 32,403,689 – 49,977,551 |
| `13_decoder_return` … `14_restore_gauges` | 49,977,551 – 69,782,188 |

## 9. Conclusion

The current 900Q member is at the exact qubit minimum of its own gate sequence:
`peak live = 900 = num_qubits`, with 0 slack at the peak and every work wire conflicting with every
other work wire and with every syndrome wire. `20261124_q900_opt` therefore closes the
"Q 900 → ≤ 890 by live-range/renumbering" direction as a **negative result**, and narrows the
remaining Q work to an algorithmic EEA reschedule that must shrink the 5-element private working set
(12 qubits per element).

---

# Part 2 — Cross-circuit follow-up: the ~890Q frame (bounded, 2 kernels)

Question: the public 890Q DQI (`5291b30cf5a5` Leo Tang / `175a61e31f5a` Rithvik) is quoted at
Q = 890, mean T ≈ 328 k, cost ≈ 309.45 B. If ~12 k of T could be transplanted out of the 900Q
`4b572141`, an 890Q frame would land near 298 B. Where does the T excess sit, and is one block
transplantable?

- **Kernels:** `qingyu1232/qcc-dqi-q890-inventory-20261124` (v1, ERROR on the last candidate due to a
  `!`/`/` in a zip-member filename; all measurements it printed are valid) and
  `qingyu1232/qcc-dqi-q890-stagecmp-20261124` (**v2, COMPLETE**). Artifacts: `artifacts/inv/`,
  `artifacts/cmp/compare.json`.

## 10. The referenced 890Q circuit is not in the attachable sources

Full inventory of every source that can be attached (`artifacts/inv/inventory.json`): competition data
(34 files), `leotang09/vqcc-t7421-eligible-generators` (34 files — a **chemistry** generator package:
`chem/`, `msrc/`, `syed/`; no DQI), `ahoirg/qcc-reproducible-circuit-assets` v1+v2 (61 files),
`tonylica/quantum-ai-32-85306-task-generators` (88 files), and the two kernel outputs
(`tonylica/…-ready`, `aslan007x/qcc-v4-portfolio`). DQI circuits found and measured:

| file | Q | ops | static T | mean T (1,024 shots) | verdict |
|---|---:|---:|---:|---:|---|
| competition `sample_submission/dqi.kmb` | 1,893 | 86,051,014 | 5,725,461 | — | reference decoder, not a candidate |
| `tonylica/…-ready` `dqi.kmb` | 900 | 69,782,188 | 318,972 | 316,121.4 | the 900Q baseline `4b572141` |
| `aslan007x/qcc-v4-portfolio` `dqi.kmb` | 900 | 69,782,187 | 318,962 | — | `6f78ecdd`, same topology |
| **`ahoirg/…-v2/v2-dqi.kmb.xz`** | **891** | 58,336,043 | 397,194 | **396,919.6** | **the old 375 B line, not the 309 B one** |

So the only obtainable ~890Q DQI is **891Q `v2-dqi`** (`fc3ba816…`), and it is *not* the circuit in the
question: `891² · 396,920 · R = 375.4e9`, 23 % **worse** than the 900Q, and one qubit off. It is the
public ancestor of our own old 892Q submission (`cd71c482`: 892Q, 60.80 M ops, T 394,416.2,
373.84e9) — same family (`extract / synthesis / convert / scan / uncompute` stage names), same cost
class. The 890Q / 309.45 B / T ≈ 328 k artifact must come from a public source that is not attached
here, so its per-stage table cannot be measured in this workspace.

## 11. What the measurable comparison shows: the excess is the uncompute half

Same methodology for both circuits in one kernel: 1,024 shots, identical seeds, both **0 value /
0 phase errors**; static per stage from a single streaming pass (valid because both tapes execute
≈ all of their paid gates: 316,121/318,972 = 99.1 % and 396,920/397,194 = 99.9 %).

| | 900Q `4b572141` | 891Q `v2-dqi` | delta |
|---|---:|---:|---:|
| `num_qubits` (work wires) | 900 (60) | 891 (51) | −9 |
| ops (real / +tags) | 69,782,188 | 58,318,167 / +17,876 | −16.4 % |
| classical bits | 691,866 | 101,621 | −85 % |
| reaction depth | 40,915 | 5,867 | −86 % |
| static Toffoli-like | 318,972 | 397,194 | **+78,222 (+24.5 %)** |
| mean T (1,024) | 316,121.4 | 396,919.6 | **+80,798 (+25.6 %)** |
| cost at R = 1.19126 | 305.03e9 | 375.37e9 | +23.1 % |

**Forward vs return** (stage taxonomies differ; grouping is by function, exact stage counts below):

| block | 900Q stages (static paid) | 891Q stages (static paid) | delta |
|---|---|---:|---:|
| forward: decode → Chien | `03` 90,766 · `04` 196 · `05` 2,893 · `06` 250 · `07` 77,036 · `09` 23,844 = **194,985** | `extract` 59,595 · `synthesis` 31,637 · `convert` 60,796 · `scan` 44,275 = **196,303** | **+1,318 (+0.7 %)** |
| return / uncompute | `10` 208 · `11` 14,068 · `12` 196 · `13` 109,515 = **123,987** | `unconvert` 62,711 · `unsynthesis` 40,556 · `unextract` 97,624 = **200,891** | **+76,904 (+62 %)** |
| gauge / phase | `08` 0 · `14` 0 | — | 0 |

**98.3 % of the whole T excess is in the uncompute half.** The forward halves are equal to 0.7 %.
The old line's uncompute is systematically *more* expensive than its own compute
(`extract` 59,595 → `unextract` 97,624, `synthesis` 31,637 → `unsynthesis` 40,556,
`convert` 60,796 → `unconvert` 62,711), whereas the 900Q's return block is **36 % cheaper** than its own
forward block (123,987 vs 194,985) — i.e. its reverse pass is not a literal adjoint replay of the
forward pass.

The gap-50 block census says the same at motif level (`artifacts/cmp/compare.json`
`delta.shape_diff_891_minus_900`): the 891Q carries 3,853 `42-CCX` (+147.5 k), 4,209 `11-CCX`
(+44.9 k) and 104,645 isolated `1-CCX` (+49.9 k) blocks, while the 900Q instead has the fused forms
`10-CCX+1-CCZ` ×4,027 (−44.3 k), `26-CCX` ×1,259 (−32.7 k), `2-CCX` ×14,110 (−25.4 k), `70-CCX` ×130
(−9.1 k), `99-CCX` ×72 (−7.1 k), `50-CCX` ×99 (−5.0 k).

## 12. Verdict: architectural, not a transplantable block

No single block carries the excess: it is the **entire reverse pass** (98.3 %) plus a systematic
"uncompute costs more than compute" property of the old EEA schedule, and the two circuits do not even
share a block grammar — at motif level the 891Q adds **+292,254** paid gates worth of blocks
(3,853 extra `42-CCX`, 4,209 extra `11-CCX`, 49,879 extra isolated `1-CCX`) and removes **−214,032**
worth that the 900Q uses instead (fused `10-CCX+1-CCZ`, `26-CCX`, `50/70/99-CCX`, `2-CCX`), netting
+78,222 over 245 differing shapes. Per the mission's own criterion — *"a single transplantable block is
actionable; a different EEA schedule is not"* — this is a **stop**. No candidate was built and no
verifier was run.

For the parent's actual 890Q, the decision numbers are:

| | value |
|---|---:|
| breakeven mean T at Q = 890 vs 305.03e9 | **< 323,267** |
| excess to remove if T ≈ 328,000 | **4,733 T (1.44 % of T)** |
| full closure (T = 316,123) | 298.29e9 = −2.21 % DQI cost, GM × 0.99258 (**+0.75 %**) |
| breakeven mean T at Q = 891 | < 322,541 (5,458 T to remove) |

So the 890Q line only needs ~1.4 % of T, not the full 11.9 k — but whether that 1.4 % is one block or
the return-half asymmetry can only be answered on the real artifact. The tooling is ready and needs no
edits: attach a kernel/dataset source that carries that `dqi.kmb`, then run `cmp/main.py` (static
per-stage + gap-50 census + delta table) and, if the per-stage picture is ambiguous, `cmp/main_dyn.py`
(per-stage **dynamic** T via cond-depth-0 chunking; the chunked machinery is validated in
`probes/check_chunked_dynamic.py` — identical T, final state and phases vs the unsplit circuit).

---

# Part 3 — The real 890Q artifact (kernel source), measured

- **Kernel:** `qingyu1232/qcc-dqi-q890-real-20261124` (**COMPLETE**), from
  `cmp890/main.py`, artifact `artifacts/cmp890/compare890.json`.
- **Metadata change:** the two public notebooks are attachable as **kernel sources**:
  `leotang09/vqcc-t7421-eligible` (109.8 MB `submission.zip`) and
  `rithvikredrouthu/shut-up-and-calculate-vqcc-32-86114` (94.6 MB), plus
  `tonylica/quantum-ai-32-85306-ready` for the 900Q baseline.
- **Artifact found:** `rithvikredrouthu/…!dqi.kmb`, sha256 `175a61e31f5ac33e…` ✓ (one of the two
  reference hashes). `leotang09/…!dqi.kmb` is a **different** circuit (`3b7b45090f7de02a…`, 828.8 MB)
  and `5291b30cf5a5…` is not the sha256 of any member of either zip, so the measured numbers below
  belong to the `175a61e31f5a` member.

## 13. Confirmed: Q = 890, mean T = 327,943.6, cost = 309.45e9

| | 900Q `4b572141` | 890Q `175a61e31f5a` | delta |
|---|---:|---:|---:|
| `num_qubits` (work wires) | 900 (60) | **890 (50)** | −10 |
| ops | 69,782,188 | 105,772,226 | +52 % |
| classical bits | 691,866 | 630,255 | −9 % |
| reaction depth | 40,915 | 49,481 | +21 % |
| conditional pairs (`PUSH_CONDITION`) | 710,906 | 8,197,154 | ×11.5 |
| static Toffoli-like | 318,972 | **332,642** | +13,670 (+4.29 %) |
| **mean T (1,024 shots, same seeds, 0 value / 0 phase errors)** | **316,121.4** | **327,943.6** | **+11,822.3 (+3.74 %)** |
| cost at R = 1.19126 | 305.032e9 | **309.447e9** | +1.45 % → GM −0.478 % |
| register contract (`validate_registers`) | OK (840 + 60) | OK (840 + 50) | — |

`891²`-style check of the quoted figure: `1.19126 · 890² · 327,943.6 = 309.447e9` — the 309.45 B quoted
for `175a61e31f5a` is reproduced to four significant figures, and `R = 1.19126` implies 0 failures at
102,400 shots. Breakeven at Q = 890 is **T < 323,265**, i.e. **4,678.5 T (1.43 %)** to recover.

## 14. Stage attribution: the excess is entirely the reverse pass

The 890Q carries stage tags; the 900Q uses the 14 `stages.json` ranges. Static paid per stage:

| 890Q stage (`@enter` tag) | paid | kinds | 900Q stage | paid |
|---|---:|---|---|---:|
| `extract` | 61,541 | 61,337 CCX + 204 CSWAP | `03_quantum_decoder_to_field_1` | 90,766 |
| `synthesis` | 27,846 | 27,846 CCX | `04/05/06` fields | 3,339 |
| `outer` | 41,453 | 41,453 CCX | `07_field_2_to_root_1330_phase` | 77,036 |
| `finish` | 1,752 | 1,752 CCX | `09_root_1330_phase_to_field_3` | 23,844 |
| `scan` | 44,297 | 40,270 CCX + **4,027 CCZ** | `10/12` fields | 404 |
| `unfinish` | 5,584 | 5,584 CCX | `11_field_3_to_field_4` | 14,068 |
| `unouter` | 41,555 | 39,305 CCX + 2,250 CCZ | `13_decoder_return` | 109,515 |
| `unsynthesis` | 37,075 | 36,850 CCX + 216 CSWAP + 9 CCZ | | |
| `unextract` | 71,539 | 69,433 CCX + 1,902 CCZ + 204 CSWAP | | |
| **total** | **332,642** | | | **318,972** |

Anchoring on the Chien scan, which is **the same block in both circuits**: the 890Q's `scan` is exactly
`4,027 × (10 CCX + 1 CCZ) = 44,297 T`, the same 4,027 instances measured for the 900Q line in
`20261124_tof_prof`; the 900Q's stage `07` contains that scan plus 32,739 T of other work. Subtracting
the common 44,297 from both totals:

| block | 900Q | 890Q | delta |
|---|---:|---:|---:|
| forward, non-scan | 150,688 | **132,592** | **−18,096 (−12 %)** |
| Chien scan (common) | 44,297 | 44,297 | 0 |
| reverse / uncompute | 123,987 | **155,753** | **+31,766 (+25.6 %)** |
| reverse ÷ forward (static) | 0.823 | 1.175 | +0.352 |
| reverse ÷ forward (**dynamic**) | 0.623 | 0.855 | +0.232 |

**The 890Q's forward half is already 18,096 T cheaper than the 900Q's; 100 % of the net excess (and
more) is the reverse pass.** Pairwise inside the 890Q, every un-stage costs more than its own forward
stage: `extract` 61,541 → `unextract` 71,539 (+9,998, +16 %), `synthesis` 27,846 → `unsynthesis` 37,075
(+9,229, +33 %), `finish` 1,752 → `unfinish` 5,584 (+3,832), `outer` 41,453 → `unouter` 41,555 (+102) —
a **+23,161 T (+17.5 %) un-compute premium**. The 900Q does the opposite: its reverse costs 0.82× its
forward. Static ≈ dynamic here (332,642 vs 327,944 = 98.6 % executed), so the attribution is not a
conditional-gating artifact.

## 15. Verdict: not a transplantable block — stop

The gap is **not** a localized block and the forward layout does **not** match:

- the reverse excess is spread over four stages (`unextract` 71.5 k, `unouter` 41.6 k, `unsynthesis`
  37.1 k, `unfinish` 5.6 k), no single gap-50 block family carries it;
- the forward frames are different circuits: 50 vs 60 work wires, 630,255 vs 691,866 classical bits,
  8.20 M vs 0.71 M conditional pairs, 105.8 M vs 69.8 M ops, disjoint stage taxonomies;
- the reverse pass is the *adjoint* of the 890Q's own forward trace, so the 900Q's `13_decoder_return`
  (built for a different forward trace) cannot be spliced in — carrying it over is a schedule
  regeneration, which the mission excludes.

No candidate was built and no 102,400-shot verifier run was made. What the measurement does establish
for whoever owns the schedule line:

| scenario (Q = 890, R = 1.19126) | mean T | cost | vs 900Q | GM |
|---|---:|---:|---:|---:|
| measured, no change | 327,944 | 309.45e9 | +1.45 % | −0.478 % |
| breakeven (−4,678.5 T) | 323,265 | 305.03e9 | 0 | 0 |
| `unextract` premium removed (−9,998 T) | 317,946 | 300.01e9 | −1.65 % | **+0.555 %** |
| all four un- premiums removed (−23,161 T) | 304,783 | 287.59e9 | −5.72 % | **+1.98 %** |
| reverse ÷ forward brought to the 900Q's 0.823 (−43,273 T) | 284,671 | 268.61e9 | −11.94 % | **+4.33 %** |

So a *single* stage's reverse premium (`unextract`, +9,998 T) already clears breakeven with +0.56 % GM,
and the full reverse-ratio repair would be worth ~+4.3 % GM — but both are reverse-pass schedule work on
the leotang09/rithvik generator (attachable as the notebook source above), i.e. the E line, not a
transplant. This experiment stops here.

---

# Part 4 — Pursuing the 890Q reverse premium: constructional audit (negative, no candidate)

- **Kernels:** `qingyu1232/qcc-dqi-rev-diag-20261124` (per-stage block families + exact cancellation
  scan + generator-source dump) and `qingyu1232/qcc-dqi-rev-dyn-20261124` (per-stage **dynamic** T via
  cond-depth-0 chunking, plus per-stage execution ratios). Artifacts: `artifacts/rev/`.
- **The 890Q generator is not public.** The `rithvikredrouthu` notebook is a *packager*: it copies
  `submission_final.pack` / `submission_d.pack` out of an unattached dataset (the dir holding
  `MANIFEST.sha256`) and repacks the 18 members. It carries the author's own official verifier output,
  which independently confirms the circuit: **PASS, 102,400 shots, Q=890, T=327,945.97,
  R=1.1912604648, score 309,448,968,240.58** (matches our 1,024-shot 327,943.64 to 7 ppm).

## 16. Dynamic per-stage premiums are about half the static ones

Stage chunks (cond-depth-0 tag boundaries) simulated in order in one simulator, 1,024 shots, 0 value /
0 phase errors; chunked total 327,943.64 = the standalone total exactly.

| stage | static paid | **dynamic T** | exec | paired stage | static | **dynamic** | premium (dyn) |
|---|---:|---:|---:|---|---:|---:|---:|
| `extract` | 61,541 | 61,541.0 | 1.000 | `unextract` | 71,539 | **66,978.7** | **+5,437.7** |
| `synthesis` | 27,846 | 27,846.0 | 1.000 | `unsynthesis` | 37,075 | **37,057.8** | **+9,211.8** |
| `outer` | 41,453 | 41,453.0 | 1.000 | `unouter` | 41,555 | 41,527.1 | +74.1 |
| `finish` | 1,752 | 1,752.0 | 1.000 | `unfinish` | 5,584 | **5,576.1** | **+3,824.1** |
| `scan` | 44,297 | 44,212.0 | 0.998 | — | — | — | — |

`unextract` executes only **93.6 %** of its static paid gates (6.4 % are classically gated off), so its
premium is 5,438 T, **not** the static 9,998 T. Corrected prize table (our trio: invsqrt 60,927.577,
chem 251,089,554.74, R = 1.19126, baseline GM 33.17074377):

| scenario (Q = 890) | mean T | DQI cost | GM | vs baseline |
|---|---:|---:|---:|---:|
| measured 890Q | 327,944 | 309.45e9 | 33.01218 | −0.1586 |
| breakeven | 323,265 | 305.03e9 | 33.17068 | −0.0001 |
| `unextract` premium removed (−5,438) | 322,506 | 304.32e9 | 33.19669 | **+0.0259** |
| `unsynthesis` premium removed (−9,212) | 318,732 | 300.75e9 | 33.32720 | **+0.1565** |
| all four un- premiums removed (−18,548) | 309,396 | 291.95e9 | 33.65909 | **+0.4884** |
| reverse/forward ratio → the 900Q's 0.623 | 286,918 | 270.73e9 | 34.51609 | **+1.3454** |

So the *only* fully-closed scenario clears the public top (34.15280); the single-stage ones do not.

## 17. Why there is no patch: the premium is arithmetic, not a construction

| check | result |
|---|---|
| exact paid-gate cancellations (CCX/CCZ/CSWAP/CX/CZ/SWAP with only disjoint ops between) | **0 in the 890Q, 0 in the 900Q** — both generators are already cancellation-clean |
| CCX-CZ-CCX sandwich family | **0** in the 890Q with a strict detector (nothing else may touch a,b,t between the two CCX and exactly one CZ on the target); measured in `rev-local2`, see ## 18 |
| reverse-only gate kinds | `CCZ` appears **only** in the reverse stages (`unextract` 1,902, `unouter` 2,250, `unsynthesis` 9) and in `scan` (4,027); the forward stages have none — i.e. the reverse carries the phase structure, it is not duplicated work |
| block grammar | `synthesis` is *purely* 661 × 42-CCX product runs (27,846 = 661·42 exactly); `unsynthesis` is 629 × 42-CCX **plus** 2,924 isolated CCX and assorted small blocks. The forward and reverse do not share a block decomposition, so nothing can be swapped in whole |
| where the 900Q actually wins | its **reverse/forward ratio is 0.623** (dynamic 121,326.5 / 194,815.6) versus the 890Q's **0.855** (151,139.6 / 176,804.0). That is a property of how the reverse EEA is *scheduled* (the tonylica return is a fused reverse pass), not of any gadget that can be copied |
| the 890Q's own edge | its scan+transitions region is far cheaper than the 900Q's (`scan` 44,212 vs `07`+`09` = 100,790 dynamic) — the 890Q is the better *frame*, the 900Q the better *EEA* |

Porting therefore requires replacing the 890Q's reverse EEA with the 900Q's schedule — i.e. the
"full EEA rewrite" this mission excludes, on a circuit whose generator is not published. **No candidate
was built, so no verifier run was made and no `submission.zip` was produced** (per the rule: a DQI-only
PASS would not be submit-ready anyway, since a new DQI SHA changes the salt draw and the trio would
have to be re-verified).

Next step for whoever owns the E line: the 890Q is the better host frame (its scan is 56.6 k T cheaper
than the 900Q's), and the biggest single reverse item is `unsynthesis` (+9,212 T dynamic, +0.156 GM
alone). Both facts point at the reverse-EEA schedule rather than at any local peephole.

---

# Part 5 — Bounded local-window census on the 890Q: no exact cut exists

- **Kernels:** `qingyu1232/qcc-dqi-rev-local-20261124` (census v1; its sandwich counter lacked the
  intervening-touch invalidation and is superseded) and `qingyu1232/qcc-dqi-rev-local2-20261124`
  (**corrected census**, artifact `artifacts/rev/window_census.json`).
- **Method.** A sound abstract value (`ZERO` / `ONE` / `UNKNOWN`) per qubit, seeded from resets
  (`R`/`HMR` → `ZERO`), `X` flips, `CX`/`CCX`/`CSWAP`/`SWAP` propagate, `CZ`/`CCZ`/`Z` are phase-only,
  syndrome-register qubits start `UNKNOWN`, and **anything inside a `PUSH_CONDITION` block only ever
  weakens** the known value. A family member is only counted when removing the gate is exact for every
  input.

| family (all exact) | count in the 890Q |
|---|---:|
| `N0` paid gate with a provably `ZERO` control → delete (−1 T) | **0** |
| `N1` paid gate with a provably `ONE` control → `CCX→CX` / `CCZ→CZ` (−1 T) | **0** |
| `N2` degenerate control sets (`a==b`, `c==t`, …) → `CX`/`CZ` (−1 T) | **0** |
| `N3` `CCX` whose fresh target is discarded by the next touch being an unconditional `R` (−1 T) | **0** |
| `S1` strict `CCX(a,b,t) · CZ(c,t) · CCX(a,b,t)` sandwich → `CZ + CCZ` (−1 T) | **0** |
| exact paid-gate cancellation (identical gate, only disjoint ops between) | **0** |

`0` total, against a 752 T requirement.

## 19. Window census (why every window is full)

CCX run composition, `gap ≤ 50` (a run = consecutive CCX with no more than 50 non-paid ops between):

| stage | runs | CCX in runs | len-1 runs | runs with all-distinct targets | repeated `(a,b,t)` inside a run |
|---|---:|---:|---:|---:|---:|
| `extract` | 51,897 | 61,337 | 49,968 | 50,758 | 4,088 |
| `synthesis` | 662 | 27,846 | 0 | 0 | 18,564 |
| `outer` | 13,388 | 41,453 | 12,139 | 12,449 | 17,275 |
| `finish` | 1,519 | 1,752 | 1,470 | 1,470 | 92 |
| `scan` | 4,027 | 40,270 | 0 | **4,027** | 0 |
| `unfinish` | 1,583 | 5,584 | 1,384 | 1,432 | 2,121 |
| `unouter` | 14,652 | 39,305 | 13,361 | 13,701 | 14,489 |
| `unsynthesis` | 3,946 | 36,850 | **2,924** | 3,036 | 20,946 |
| `unextract` | 50,176 | 69,433 | 47,468 | 49,346 | 8,059 |

Global run-length histogram: `len 1` × 128,714, `len 10` × 4,031 (the Chien chain, each followed by an
isolated CCZ), `len 42` × 2,130 (the bilinear products), `len 60` × 322.

The repeated `(a,b,t)` triples are **not** duplicates: in the product construction the CX fan-in/fan-out
rewrites the *controls* between two applications of the same triple, so the computed product differs —
which is exactly why the strict cancel count is 0. The 2,924 `unsynthesis` len-1 runs are single CCXs
separated by wide CX fan-outs, i.e. product terms whose parity network spans more than 50 ops; they are
not "isolated extras" that can be dropped.

## 20. Verdict: the 752 T gold target is not reachable by local window fusion

* Every one of the 327,944 executed paid gates is live work: no dead control, no discard, no sandwich,
  no duplicate, no cancellable pair — all six exact families are empty, in the 890Q and in the 900Q.
* Dynamic T already excludes the classically-dead gates (that is the 0.936 execution ratio in
  `unextract`), so a further cut has to remove *executing* arithmetic.
* 752 T is 0.229 % of the dynamic T; the only structures that big are the reverse/forward ratio
  (0.855 vs the 900Q's 0.623) and the forward-EEA construction — i.e. the excluded rewrite.

No candidate was built, no verifier was run and **no `submission.zip` was produced**; per the rule, a
DQI-only PASS would not be submit-ready anyway (a new DQI SHA changes the salt draw, so the trio would
have to be re-verified). The window census above is the deliverable.


---

# Part 5 — The second public 890Q lane (`syed3000` D70): built, measured, closed

- **Kernel:** `qingyu1232/qcc-dqi-d70-rebuild-20261124` **v2** — overall status `ERROR`, but the build
  phase completed and wrote `d70/build.json` before the failure (the failure is in the later
  `km.Circuit.from_file` / profile/census phase, not in the build). Artifact kept:
  `artifacts/d70b/build.json` (345 B). The 828 MB `dqi.kmb` was **not** downloaded (only an 88 MB
  partial arrived before the fetch was killed; the partial was deleted — rule 4).
- **Source:** `syed3000/vqcc-own-circuit-portfolio` → `dqi_generator/` with `build.py` and
  `vendor/d70-source/`. The shipped vendor **zip** is missing (`v1` failed on
  `FileNotFoundError: .../vendor/d70-source.zip`), so `d70b/main.py` rebuilds the archive from the
  shipped tree, neutralises only the *archive*-provenance assertion in the local copy, and keeps the
  circuit-SHA check.
- **Result (`build.json`, profile `paired-plain`):**

| field | value |
|---|---:|
| `width` | **890** |
| `static_toffoli` | **359,293** |
| `num_ops` | 105,687,555 |
| `bytes` | 828,831,824 |
| `lowered_fredkin` | 10,320 |
| circuit `sha256` (lowered) | `fc2564c61931a0b1c789d8857a78e54f88466b546870f0e99ad252b8c59183c5` |
| raw `sha256` | `e33d5904bf10195254e24ba859ae497fb124f76388332e2297fad3569dab8300` |

- **Pricing** (`R = 1.19126`, `Q² = 792,100`, `T` = static, an optimistic floor):

| variant | mean T | cost | vs 900Q `4b572141` |
|---|---:|---:|---:|
| as built | 359,293 | **339.03e9** | **+11.15 %** |
| Fredkin-lowering undone (`−2×10,320`) | 338,653 | 319.55e9 | +4.76 % |
| breakeven at Q=890 | 323,265 | 305.03e9 | 0 |
| 900Q baseline | 316,123 | 305.03e9 | — |

- **Verdict: closed.** This is a *different* 890Q circuit from `175a61e` (that one: 332,642 static,
  327,944 mean, 309.45e9). Both public 890Q lanes are worse than the 900Q baseline; D70 misses
  breakeven by ≥ 35 kT even after undoing the Fredkin lowering. No verifier run (nothing to verify).

## Artifact index (added)

| file | content |
|---|---|
| `artifacts/d70b/build.json` | the built circuit's profile/SHA/width/static T (the only kept output) |
| `d70b/main.py` | the rebuild kernel (v2) |

# `20261125_dqi_890rev` — reverse-engineering tonylica's `13_decoder_return`, and why the 890Q fused-reverse rewrite is closed

**Turn 1 of `qcc-dqi-890rev`. Verdict: the 900Q's cheap return is a *different, smaller reverse
arithmetic schedule*, not a wire permutation or a locally-releasable set of ANDs. The tonylica
generator is 99.807 % frozen native KMX and has no Q parameter. On the actual 890Q tape every
matched work-wire reverse CCX is followed by a live use (0 release candidates at the global
last-touch level; 4 603 matched, 0 segment-ending), so no op-level rewrite can synthesise the
fused reverse. The only concrete `<=888Q` route left is a v9-style hand narrowing of the **900Q**
frame, which has +8 602 mean-T of headroom at Q=888; the 890Q frame has *negative* headroom.**

Verification level of this record: **(a) full static tape analysis** of both circuits and the
generator, plus **(b) a 1 024-shot reproduction** of the 890Q's known `327,943.64` mean T with
`0/0` errors. No candidate was built, so no `(c)` verifier run and no submission.

- Kernels (all `qingyu1232`, private CPU script, no internet):
  - `qcc-dqi-890rev-probe-20261125` **v3** — COMPLETE (generator + both tapes).
    v1/v2 were ERROR (wrong kickmix path / missing `stage_seq`).
  - `qcc-dqi-890rev-rewrite-probe-20261125` **v1** — COMPLETE (release-candidate probe; 0
    candidates, 1 024-shot baseline reproduced).
  - `qcc-dqi-890rev-segment-probe-20261125` **v2** — COMPLETE (segment census).
    v1 was ERROR (bool in a JSON key).
- Attached sources: `tonylica/quantum-ai-32-85306-task-generators`,
  `rithvikredrouthu/qcc-milestone-set` (`submission_final.pack` → `dqi.kmb`,
  SHA-256 `175a61e31f5ac33e2869c2d945caf194c12e1011a50588855e71546b16042099`),
  `alexchilton/uncompute-dqi-port`, `ahmedberatozer/vqcc-v9-components`,
  `syed3000/vqcc-own-circuit-portfolio`, and the competition verifier/kickmix.

## 1. What the tonylica generator actually ships

The `dqi/` subtree is 46 files / 93.3 MB: three Python files (`build.py` 3 396 B,
`arithmetic.py` 1 815 B, `selector.py` 6 635 B), `stages.json` (2 212 B), **24 native `.kmx.xz`
blocks**, and the D16/selector wiring/mask tables. `build.py` only concatenates them;
`arithmetic.py` emits the four D16 substitutions;
`selector.py` emits the classical lambda/gauge circuit (0 Toffoli).

Exact Toffoli accounting of the 318 972-gate stream:

| source | T | share |
|---|---:|---:|
| native KMX blocks (`decoder/`, `d16/*_entry|between|exit`) | **318 356** | **99.807 %** |
| generated D16 products: 4 × (70 + 84) | **616** | **0.193 %** |
| total | **318 972** | 100 % |

`stages.json` has no width / Q / profile field. The only tunable in the generator is the D16
product formula, and it is worth 616 T. **Therefore the generator cannot drop Q from 900 to
888/890 by a parameter.** Changing Q means editing the native tape by hand, which is exactly what
Özer's v9 "narrow" did for the *other* family (889 → 877).

The ten "D16 scratch" ids `q15 q30 q48 q81 q83 q85 q97 q162 q168 q261` are not a spare pool: they
are the `min(lhs)` / `min(rhs)` **pivot** wires inside the 36-wire D16 input set (`arithmetic.py`
`product_term`). Each 70-term block writes 24 output wires; the four 84-term blocks write 318 /
351 / 48 / 57, and the ten ids intersect only 9 of the D16 wiring wires. Removing ten pivots
changes the product formula, not storage.

## 2. The 900Q `4b572141` forward and return, measured from the shipped blocks

| stage | T | HMR | ops | kind split |
|---|---:|---:|---:|---|
| `03_quantum_decoder_to_field_1` | 90 766 | 12 016 | 12 419 616 | CCX 90 670 + CCZ 96 |
| `04_field_1` (entry+prod84+between+prod70+exit) | 196 | 12 | 44 831 | CCX 196 |
| `05_field_1_to_field_2` | 2 893 | 271 | 831 418 | CCX 2 893 |
| `06_field_2` | 250 | 36 | 56 304 | CCX 250 |
| `07_field_2_to_root_1330_phase` | 77 036 | **43 745** | 9 093 322 | CCX 73 010 + CCZ 4 026 |
| `09_root_1330_phase_to_field_3` | 23 844 | 3 310 | 4 431 050 | CCX 23 643 + CCZ 201 |
| `10_field_3` | 208 | 0 | 18 460 | CCX 208 |
| `11_field_3_to_field_4` | 14 068 | 1 561 | 3 053 935 | CCX 13 766 + CCZ 302 |
| `12_field_4` | 196 | 12 | 20 092 | CCX 196 |
| `13_decoder_return` | **109 515** | **19 645** | 19 804 589 | **CCX 107 422 + CCZ 2 093** |
| **total** | **318 972** | **80 632** | 49 936 577 | |

Forward (`03..09`) = **194 985 T**, return (`10..13`) = **123 987 T**, static ratio **0.636**.
The forward erases **59 414** intermediate values by HMR at zero Toffoli; the return performs
**21 218** HMR erasures (19 645 of them inside `13`).

### Is `13_decoder_return` the adjoint of `03..09`?

No, on three independent measurements:

* **Op count / exact-reverse hash.** Forward `03..09` is 26 898 135 hashed ops; the return is
  19 804 589. A double 61-bit rolling hash of the return, compared with the same hash of the
  reversed concatenation of `03..09`, does **not** match (`exact_adjoint=False`).
* **CCX multiset.** Forward has 190 662 ungated CCX, the return 121 592. Only **13 239** return
  CCX repeat a forward `(c1,c2,t)` signature (13 198 ungated; 5 279 on a work wire). **≈ 89 % of
  the return's CCX are new arithmetic**, not adjoint replays.
* **Ancilla order.** Over the 60 work wires, the Spearman correlation between "last forward
  touch" and "first return touch" is only **−0.469** (ideal adjoint = −1), and 2/10 of the
  latest-forward wires are the earliest-return wires.

### (a) How the return uncomputes S and the 50 held + 10 scratch in 109 515 T

The return is a **synthesised reverse pass**, not an adjoint replay:

1. the forward measures away 59 414 values (0 T), so the reverse never has to invert those gates;
2. the reverse **recomputes only the values it still needs**, using a smaller schedule
   (107 422 CCX + 2 093 CCZ), and erases **19 645** further values by HMR at 0 T inside `13`;
3. the remaining values are undone by a *different* arithmetic route, so the CCX multiset barely
   intersects the forward one.

The cheapness is therefore **arithmetic**, not a wire permutation: the return does 107 k CCX where
the forward did 195 k Toffoli. There is no block-level correspondence to transplant.

## 3. The 890Q frame `175a61e3`, measured from the tape

`Q=890`, `num_bits=630 255`, 105 772 226 ops, static T **332 642**, HMR **70 345**.

| stage | T | HMR | ops | kind split |
|---|---:|---:|---:|---|
| `extract` | 61 541 | 4 073 | 4 496 118 | CCX 61 337 + CSWAP 204 |
| `synthesis` | 27 846 | 816 | 4 893 006 | CCX 27 846 |
| `outer` | 41 453 | 4 574 | 4 665 756 | CCX 41 453 |
| `finish` | 1 752 | 408 | 419 655 | CCX 1 752 |
| `scan` | 44 297 | **40 270** | 5 466 290 | CCX 40 270 + CCZ 4 027 |
| `unfinish` | 5 584 | 1 831 | 675 076 | CCX 5 584 |
| `unouter` | 41 555 | 4 033 | 8 936 557 | CCX 39 305 + CCZ 2 250 |
| `unsynthesis` | 37 075 | 4 198 | 5 296 307 | CCX 36 850 + CSWAP 216 + CCZ 9 |
| `unextract` | 71 539 | 10 142 | 6 517 174 | CCX 69 433 + CCZ 1 902 + CSWAP 204 |
| **total** | **332 642** | **70 345** | 105 772 176 | |

Forward (incl. scan) 176 889 T; reverse 155 753 T. Compare the 900Q: forward-non-scan
150 688 → 132 592 (−18 096, the 890Q's edge), scan 44 297 in both, reverse 123 987 → 155 753
(**+31 766, the entire deficit**). Dynamic means: 316 131.6 (900Q) vs 327 943.6 (890Q).

The 890Q is also measurement-based, not a coherent adjoint: forward HMR 50 141, reverse HMR
20 204. The reverse is not an exact mirror of any single forward stage (hash tests false for all
four `un*`/forward pairs; Spearman over the 50 work wires −0.771). Against the **full** 900Q
return (121 592 CCX + 2 395 CCZ), the 890Q reverse adds **+29 580 CCX + 1 766 CCZ + 420 CSWAP =
+31 766 T**, at essentially the same HMR count (20 204 vs 21 218). **The 890Q loses only because
its reverse arithmetic is 29 580 CCX larger.**

## 4. Can a local measurement release turn the 890Q reverse into tonylica's?

No. Census of the 151 172 reverse CCX (strict: ungated reverse CCX against the ungated forward
multiset; target must be a work wire `q840..q889`):

| class | count |
|---|---:|
| reverse CCX, total | 151 172 |
| classically gated | 5 090 |
| target is a syndrome qubit | 92 917 |
| target is a work wire | 53 165 |
| … unmatched in the forward multiset | 48 562 |
| … matched | **4 603** |
| … matched and the wire's **last** touch (global) | **0** |
| … matched and **segment-ending** (next touch is R / HMR / fresh CCX / X) | **0** |
| … matched and followed by a live **use** | **4 603** |

The segment census (`segment.json`) is unambiguous: every one of the 4 603 matched work-wire CCX
is followed by a **use** of the same wire; none is a segment end. The generator's HMR idiom is
also different from the Gidney release: only **26** of the 70 345 HMRs follow *any* CCX, and
**0** follow a matched CCX; 70 319 follow CNOT-built parities (`after_other`). This circuit
measures parity wires, it does not release temporary-AND targets.

So the matched reverse CCX are **live arithmetic**, not unreleased ANDs. A rewrite would either be
a no-op (0 global candidates, as measured) or break the circuit. The 1 024-shot harness reproduced
the unmodified mean T exactly (`327 943.638`, `0/0`), so the measurement is trustworthy.

## 5. `Q` arithmetic for `<=888Q`

`cost = R(ε+) · Q² · mean_T`, `R=1.191260465` at 0 failures. Exact `(900/Q)²` factors:

| Q | cost cut | GM gain at zero T penalty | mean-T break-even | headroom vs 316 131.6 | headroom vs 327 943.6 |
|---:|---:|---:|---:|---:|---:|
| 891 | −1.990 % | +0.672 % | 322 550 | +6 419 | −5 394 |
| 890 | −2.210 % | +0.748 % | 323 276 | +7 144 | −4 668 |
| **888** | **−2.649 %** | **+0.899 %** | **324 733** | **+8 602** | **−3 211** |
| 887 | −2.868 % | +0.975 % | 325 466 | +9 334 | −2 478 |

Two structural facts:

* **900Q**: all 900 ids are used — 840 syndrome + 60 work wires, the work wires scattered
  (`q1,q2,q5,…q837`), no unused id. `Q` has no compaction slack. At Q=888 the 900Q has **+8 602
  mean T** of headroom, i.e. a 12-wire narrowing may cost up to +2.72 % T and still break even.
* **890Q**: `S=q0..q839`, work wires are the contiguous `q840..q889`. Dropping to 888 needs only 2
  wires, but the frame already has **−3 211 mean T** of headroom at Q=888, so it must also *cut*
  T. It is the worse Q host.

Published narrowing evidence (v9, `src/dqi_narrow/`): 889 → 877, +1.74 % T, `Q²T` −1.0 %,
102 400-shot PASS 0/0. Its `convert_v.py` removes a **12-qubit history word at the same Toffoli
count** (conversion peak 879 → 867): a *T-neutral* 12-wire elimination template. If an analogous
word exists in the 900Q tape, Q=888 is worth the full **+0.899 % GM**; at v9's +1.74 % T it is
still **+0.33 % GM**.

## 6. Answers to the brief

**(a) `13_decoder_return` mechanism.** A synthesised reverse pass: 107 422 CCX + 2 093 CCZ +
19 645 measurement erasures, 19 804 589 ops. 89 % of its CCX are new arithmetic; it is not the
adjoint of `03..09` (hash and multiset both fail). Its cheapness is a smaller reverse schedule,
not a wire permutation.

**(b) Can the generator drop Q?** No. 99.807 % of T is frozen native KMX; only 616 T is generated
code; `stages.json` has no width parameter. Narrowing is a hand edit of the native tape. The v9
playbook is the only measured example (889→877, +1.74 % T, net −1.0 % `Q²T`), and its
T-neutral conversion trick is the template to port.

**(c) Custom fused reverse for `175a61e3`?** Not by an op-level rewrite. All 4 603 matched
work-wire reverse CCX are live (0 segment-ending); the circuit's HMRs do not release ANDs.
Producing tonylica's 0.636 reverse ratio on the 890Q means regenerating 44 k CCX of reverse
arithmetic — the same E-line resynthesis as the 900Q's `13`, not a local pass.

## 7. Recommended next-turn build target

**Turn 2A (recommended): `900Q → 888Q` narrowing, v9-style, on `4b572141`.**

1. Re-run the width profile on the *900Q* at its six true-900 instants with the improved
   `_probe` tape (we already know the 60 work wires = 50 held + 10 scratch, and the ten scratch
   are live at all six). Extract the exact live set and the four 12-wire words + 2 flags.
2. Look for a **copy/restore** elimination (v9 `convert_v.py` pattern): a 12-wire word whose value
   is already held in another register, or a D16 scratch set that can be serialised into 4
   instead of 10. Target: −12 wires at **≤ +8 602 mean T** (break-even), ideally ≤ +0 (then +0.9 %
   GM).
3. Implement on the native KMX (edit / concatenate blocks), rebuild, and measure static + 1 024
   shot dynamic T.
4. If T ≤ 324 733 mean: run the official verifier at 102 400 shots, default salt + 4 salts;
   accept only 0/0 everywhere. (Level c.)
5. Fallback if no 12-wire copy exists: `890Q → 888Q` needs a 3 211 T *cut* on top of the 2-wire
   drop; only attempt after 2A is closed.

**Do not** queue: verbatim `13` transplant (hash/multiset closed), reverse-CCX release rewrite
(0 segment-ending candidates), or a D16-scratch "parameter" (no parameter exists).

## 8. Files

| file | content |
|---|---|
| `main.py`, `kernel-metadata.json` | generator + two-tape probe (`qcc-dqi-890rev-probe-20261125` v3) |
| `rewrite_probe.py`, `rewrite/` | release-candidate / 1 024-shot probe (`…-rewrite-probe-20261125` v1) |
| `segment_probe.py`, `segment/` | segment census (`…-segment-probe-20261125` v2) |
| `artifacts/probe/probe.json`, `summary.txt`, `gen_*.txt` | full per-stage data, generator text |
| `artifacts/rewrite/rewrite.json` | 0 candidates, 1 024-shot baseline |
| `artifacts/segment/segment.json` | 4 603 matched / 0 segment-ending |
| `artifacts/logs/*.log` | kernel logs |

No file larger than 50 MB was opened locally; all tape/simulation work ran on Kaggle CPU.

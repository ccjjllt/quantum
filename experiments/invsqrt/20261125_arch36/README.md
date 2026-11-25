# 2026-11-25 invsqrt: architecture for Q <= 36 — public scan + zero-cost obstruction

Kernels (private CPU script kernels):
* `qingyu1232/qcc-invsqrt-arch36-20261125` v1 — COMPLETE 43 s: scan every
  invsqrt-named `.kmb`/`.kmx` in the two newest public atlases, price and
  officially verify any <=36Q hit.
* `qingyu1232/qcc-invsqrt-arch36-scan2-20261125` v2 — COMPLETE 671 s: same, with
  no name filter — header-read all **7,146** public `.kmb` files (qubit count from
  the 32-byte header, static Toffoli-like from the ops packet), then the official
  1-pass on anything at <=36Q with >=800 Toffoli-like gates and a full classical
  bit count.
Code: `scan_public36.py`, `scan_all36.py`, `drop_scan.py`.

## 0. The target, and why it is credible

LB #3/#4 = 33.51863 / 33.51568 = 33.21179 x (37/36)^(1/3): a 36Q invsqrt at
**C = 1,646.7** (score 59,281). For us the requirement is looser:
`36 x C < 60,927` -> **C < 1,692.4**, i.e. with the 33-rotation charge
(239.0 C) **mean Toffoli-like < 1,453.4** (our 37Q tape: 1,406.3; the 39Q
ThemBones layout: 1,379.9). So a 36Q layout may spend **+46 mean Toffoli
(+3.3 %)** over our tape, or **+73** over the ThemBones arithmetic.
**There is no information-theoretic obstruction to 36Q at this cost** — the
budget is real and in fact generous compared with the peer's apparent 0-cost
result. The problem is purely architectural.

## 1. Exhaustive public scan: no <=36Q invsqrt circuit exists publicly

Mounted: `manwithacat/vqcc-apache-public-circuits` (v 2026-11-25 01:20),
`asteriospanoras/qcc-circuit-atlas` (750 MB research atlas),
`billedenfield/vqcc-generator-line-sources`.

* 228 invsqrt-named files: the whole 37Q family (`6b592145`, `bb676b95`,
  `d2148a7c`, `5cc06c84`, `52e8d4e6`, `a6bd372f`) and the 39Q ThemBones family
  (`68eb8c13`, `b4ba2126`, `0110f36e`) — **all 37 or 39 qubits**.
* No-name-filter sweep of all **7,146** `.kmb`: qubit histogram
  `{19:1, 37:6, 39:13, 42:1, 43:1, 44:23, 46:15, 48:3, 49:3, 61:1, 62:53, 63:10,
  64:1, 66:1, 68:1, ... 890:38, 892:46, 900:10, ...}`. The **only** circuit at
  <=36 qubits is a 19Q / 11-Toffoli *component* from asteriospanoras'
  `narrow/arithmetic_round2/research/product_coefficient/top_transfer_native/`
  tree. Zero candidates at 36Q, so nothing was verified and nothing was saved.
* The atlas also carries a `c10/narrow/arithmetic_round2/research/` tree
  (`product_coefficient`, `root_normalization/native_rn3/root192_forward`,
  39Q/96 tof etc.) — a narrow-arithmetic research line worth watching, but it
  contains no assembled invsqrt.

Conclusion: the peer's 36Q object is **not** in the public atlases; it is a
private generator.

## 2. Zero-cost compaction of 6b592145 is now fully closed (new, exact)

The last untested free mechanism was **HMR measure-and-repay**: drop a live
scratch wire `w` at the peak with `HMR w b` (free), and repay its remaining
uses with `NEG if b` (for `Z w`) / `Z r if b` (for `CZ w r`) — both free gates.
That is exact whenever every remaining use of `w` before its next reset is a
top-level diagonal gate.

`drop_scan.py` evaluates this exactly on the tape (static, all wires, no
simulation). Result at the **11 true value-peak cascades** of `q37_opt`
(`width_census2.txt`: op#40380-40397, 40818-40835, 41263-41275, 41698-41719,
41728-41748, 42145-42161, 42638-42658, 51409-51426, 51434-51451, 51926-51937,
51945-51956):

```
11 / 11 spans: max free-droppable scratch wires = 0
```

i.e. at **every** peak op, every live scratch wire still has a value-type use
(`CX/CCX/SWAP/CSWAP/Z_POW`) before its next reset, so no free repayment exists.

Together with the earlier exact results this closes **all** zero-cost routes
from 37 to 36 on this tape:
| mechanism | result |
|---|---|
| interval colouring / relabel | needs 38 labels for 37 peak (0/583 links keep a free wire) |
| affine / one-CCX idle-stretch squeeze | 53 sites cover 167 of 14,924 peak ops -> NO CHILD |
| degenerate / dead / cancellation / constant-control gates | 0 (q37_opt) |
| recompute-instead-of-store at the peak | parked value not in the GF(2) span of live values (q37_opt) |
| **HMR measure-and-repay free drop** | **0 / 11 peak cascades (this note)** |

## 3. What the peer's result therefore is

A circuit with the *same* C and 36 qubits cannot be a re-scheduling of our tape
(any 1-wire reduction needs a value-type change, i.e. gates). It must be a
generator that **plans 14 scratch from the start**. The measured structure says
where the 15th wire comes from: the 11 peaks are all the same 16-17-partner
fan-out pattern (`X; PUSH if b; CZ q_i q x16-17; POP; CCX recompute q`), i.e. a
single measured value is copied into 16-17 consumers *simultaneously*.

The concrete design change with the best evidence behind it:
**split each 16-way fan-out into two rounds of <= 8 partners separated by an
HMR**, so the peak concurrent scratch drops from 15 to <= 14 while the gate
count changes only by free Clifford gates (`CX` copies, `CZ` repayments,
`NEG if b`). That is the "bounded fan-out <= 13" route (coordinator point b),
and it is consistent with the peer's *zero*-cost 37/36 ratio.
Budget for it: **+46 mean Toffoli over our 1,406.3 (C < 1,692.4)**; a pure
re-ordering + HMR split stays at +0.

## 4. Status / verification level

(a) exact static analysis + exhaustive public inventory. No <=36Q candidate was
found and none was produced this turn, so no (b)/(c) claim: **no .kmb was
saved**. The verified reference remains the 2026-11-24 39Q control
(1-pass PASS 63,074.76) and the 37Q baseline (60,927.56).

## 5. Next step (concrete, 1-2 kernels)

1. Take the generator that produced `6b592145` (public Syed/rithvik line,
   HW-26/HW-27 measure-out; the atlas has its outputs but not the sources —
   `billedenfield/vqcc-generator-line-sources` carries chem only). If the
   sources are not public, work from the tape: locate every `X; PUSH if b;
   CZ x16-17; POP; CCX` cascade (11 sites, op#s above), split the CZ fan-out
   into two conditional rounds with an HMR between them, and re-check the 37
   values stay defined. Each split costs 1 HMR + 1 fresh bit + `NEG if b`
   repayments (free) and must keep every `CZ` partner's value intact.
2. Measure the new busy width (must be 36) and run the official 1-pass
   (`shots_per_x=1`, 145 s, `--max-workers 4`); < 60,927 -> full 2-salt 200M.
   Keep the .kmb.
3. Fallback: the same fan-out split inside `src_dq18c`'s `block23_skipe` /
   `emit_ring` (see `20261125_src_multitemp`), where the 39->37 cap chain has
   five enumerated blockers; its arithmetic is 26 toffoli cheaper, so at 36
   wires it would score 36 x (1,379.9 + 240) = 58,316 — the best possible
   target if the width work is done there instead.

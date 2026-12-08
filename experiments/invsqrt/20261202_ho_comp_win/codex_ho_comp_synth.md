# HO comparator + q35 recovery: PySAT campaign package (2026-12-02)

## Goal

Package a self-contained private Kaggle CPU PySAT kernel that synthesizes:

1. the 6-input `T_le(h0,h1,h2,h3,e,W')` interval function (4-bit `T` + `ok`),
2. the 5-input `T_le0(h0,h1,h2,h3,e)` (4-bit `T` + `ok`, and 5-bit two's complement),
3. q35 recovery networks on the 191-key and 676-key care tables (unconstrained
   K-gate XOR-AND and 2-cone/3-cone grammars),
4. `J_inner` on `q7==0` with `q8` dropped (13 inputs, multi-cone/trunk+branch),
5. the 7-input `T_le_with_q2` and the 6-input `T_le` without `ok` (5-bit unsigned
   `M=T+1` and 5-bit two's complement).

Every SAT model is replayed on all 18,137 `ho_care_base.json` keys (or on all
rows of the q35 table) before the certificate is written.

## Source tables (read-only, not copied into Git)

From `artifacts/20261202_joint_row_audit/kaggle_ho_q35_synth_out/`:

| file | rows | raw bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `ho_care_base.json` | 18,137 | 175,186 | `ce03a9d9...cbece15e` |
| `q35_care_base.json` | 191 | 1,609 | `b795ec68...1159c7903` |
| `q35_care_12_14.json` | 676 | 5,515 | `63990bec...d678b2cfd` |

Full hashes are embedded in the kernel and checked after gzip/base64
decompression. The tables were produced by the pinned m653125 circuit at
`ho` cut 23,770 and `q35` cut 20,515 (`pin` field
`d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73`).

## Semantics used

The HO key packs `wires = [2,3,4,5,6,7,8,9,10,11,12,13,14,24,26]` little-endian.
From the authoritative `ho_reference` in `care.py`:

- `q2 = bit0`, `R4 = bits1..4`, `q7 = bit5`, `q8 = bit6`, `q9,q10 = bits7,8`,
- `h0..h3 = q11..q14 xor f`, `e = bit13 (q24)`, `f = bit14 (q26)`,
- `W' = (1-q9)(1-q10)f` is the prompt's `(1-bit7)(1-bit8)f`. This is *not*
  the reference's internal `w = (1-q8)(1-q9)(1-q10)f(1-e)`, but it is a valid
  free side input on this care set: all 64 `(h,e,W')` contexts are feasible.
- `J = ~q7 & (R4+q2 <= T_le)` with `T_le = h0+h1+2h2+5h3+2h3h1+4h3h2+4e+w+h3w-3`
  exactly; equivalently the 6-input interval problem in the kernel.
- All 9,070 keys with `q7==1` have `J==0`, so `(1-q7)` masking is exact.

Derived care-set facts (local, stdlib only):

- 6-input `(h0..h3,e,W')`: 64/64 contexts seen, 0 infeasible.
- 5-input `(h0..h3,e)` with `val=R4+q2-W'`: 32/32 contexts, 0 infeasible;
  observed bound range is `[-2,15]`, matching the 5-bit two's-complement request.
  One encoding-level exception: context 4 (`h2=1, e=0`) contains a J=1 row at
  `val=-1` and a J=0 row at `val=0`, so no unsigned 4-bit `T` can satisfy both.
  The kernel records the four `t_le0_5in_tok` runs as UNSAT with
  `infeasible_contexts=[4]`; the signed 5-bit `T_le0=-1` is feasible, so the
  signed variant is the working 5-input carrier.
- 7-input `(h0..h3,e,W',q2)` with `val=R4`: 128/128 contexts, 0 infeasible.
- 6-input without `ok`: 64/64 contexts; unsigned `M=T+1 in [0,16]` and signed
  `T in [-1,15]` are both feasible on the observed bounds.
- `J_inner` (q7 filtered, q8 dropped, inputs
  `[q2,q3,q4,q5,q6,q9,q10,h0,h1,h2,h3,e,f]`): 4,777 distinct rows, 0 conflicts.
  The prompt's 4,721 is stale; the kernel records the actual 4,777 and the
  prompt hint in `job3.precheck`.

## Kernel package

`artifacts/20261202_ho_comp_win/kaggle_ho_comp_pysat/`:

- `kernel_src.py` — editable driver source with the payload marker.
- `build_ho_comp_kernel.py` — gzip+base64 payload injection and duplicate-key check.
- `run_ho_comp_pysat.py` — generated self-contained kernel (111,571 bytes;
  63,404 base64 payload bytes).
- `kernel-metadata.json` — exact private CPU metadata for
  `ccjjllt/qcc-inv-ho-comp-pysat-20261202`.

At runtime the parent installs `python-sat`, unpacks the three tables, and
spawns four forked child processes (the `--job 1..4` path is also available for
manual debugging). Each child writes `jobN_result.json`; the parent aggregates
status, gate counts, verification counts, certificate names and SHA-256 into
`/kaggle/working/summary.json`.
Per-configuration timeouts: 240 s (6-input and 7-input T_le), 120 s (5-input
and q35), 180 s (6-input no-ok), 240 s (J_inner). Worst case is under one hour
on four cores.

Search grammars:

- `XorAndCNF`: K AND gates, each `AND(affine, affine)` over inputs and earlier
  gates; outputs are affine forms. Gate L/R swap symmetry is broken; constant
  or duplicate operands are excluded as removable.
- `ConeCNF`: shared trunk plus independent branches; every branch gate is
  `AND(affine, affine)` over inputs, trunk and earlier branch gates; taps choose
  which intermediate results XOR into the output, the last gate of each branch
  is always tapped.
- q35 unconstrained K = 4..8 on both tables; q35 cones `[4,3]`, `[4,4]`,
  `[4,4,1]` labelled for the three scratch wires `[22,27,34]`.
- J_inner cones `[5,5]`, `[6,5]`, `[6,6]`, trunk 2 + `[4,4]`, trunk 2 + `[4,4,4]`;
  records the extra `~q7` gate (`total_gates_with_q7`).
- `T_le` variants as listed above; certificates carry `verified_all_18137`
  only after the full replay.

## Validation performed

- `python3 -m py_compile kernel_src.py build_ho_comp_kernel.py run_ho_comp_pysat.py`
  — all pass.
- Source/generated parity: exactly one line differs, the `PAYLOADS = ...`
  injection; the rest of `run_ho_comp_pysat.py` is byte-identical to
  `kernel_src.py`.
- `run_ho_comp_pysat.py --self-check ho_care_base.json q35_care_base.json q35_care_12_14.json`
  — `rows=18137 q7zero=9067 contexts6=64/64 contexts5=32/32 contexts7=128/128
  jinner=4777 conflicts=0 infeasible=0 tok5_unsat=[4]`, 0.023 s (well under 0.2 s).
- Local brute-force audit of the interval constraint clauses over every observed
  bound (224 `(T,ok)` cases, 96 signed-5 cases, 64 unsigned-5 cases): the
  allowed pattern sets match the exact interval semantics, including the
  J=1-at-val=-1 edge case and the context-4 4-bit UNSAT.
- Tiny evaluator tests of `eval_xor_and`/`eval_cone` on hand-built AND/cone
  certificates pass.

Not performed: no local PySAT install, no local SAT run, no Kaggle push, no
official verifier run. The physical scheduling, CCX-to-TE compilation and
0.000 TE cleanup claims still need a separate end-to-end check.

## Monitor

`/Users/zhaohuaxiang/ccjjllt/quantum/tmp/mon_invsqrt_ho_comp_pysat.py` follows
`mon_invsqrt_ho1_search.py`: token
`~/.kaggle/access_token_ccjjllt_check`, proxy `127.0.0.1:7897`, push retry for
90 minutes requiring rc 0 and `successfully pushed`, 45 s status polling that
ignores transient SSL/nonzero replies, terminal only on
`KernelWorkerStatus.COMPLETE/ERROR/CANCEL`, output to
`artifacts/20261202_ho_comp_win/kaggle_ho_comp_pysat_out/`, and self-delete in
`finally`. It compiles but was not run.

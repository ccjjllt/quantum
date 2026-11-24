# 2026-11-24 invsqrt: exact all-x Toffoli census (null result) + 1-pass timing

Kernel: `qingyu1232/qcc-invsqrt-deadcensus-20261124` v1, COMPLETE, 296.9 s.
Code: `exact_census.py` (this dir) = the kernel `main.py` verbatim.

## Hypothesis

Score charges only (a) Toffoli-like gates actually executed (CCX/CCZ/CSWAP,
85.4 % of C) and (b) T/rotation synthesis (14.5 %). X/CX/SWAP/CZ/Z/NEG/HMR are
free. So every *exact* toffoli deletion is worth -37 score = -0.0607 % cost
(+0.020 % GM), and ~5 deletions would already be a -0.3 % cost cut.

Two exact classes were to be decided over the real benchmark input set
x = 1..3,133,452 (not just symbolic inputs):

* DELETE: an unconditional toffoli-like gate with a control that is 0 for every
  legal x at that point of the tape;
* DOWNGRADE: same with a control that is 1 for every legal x -> CCX->CX,
  CCZ->CZ, CSWAP->SWAP (free, -1 executed toffoli each).

Motivation beyond the existing symbolic census: the legal x range is
`x <= 3(2^10-2)^2 = 3,133,452 < 2^22`, so ~25 % of the 22-bit space is
unreachable (e.g. any term with x21=x20=1). A gate whose firing set lies in the
unreachable region is deletable *for this benchmark* while still being a
non-constant symbolic function, so a GF(2)-fingerprint census cannot see it.

## Method

Bit-sliced Z-basis simulator, one bit per x, 37 wires x 48,961 uint64 words
(14.5 MB), all 3,133,452 inputs in one pass (3.1 s). HMR is modelled as
X-basis measure + reset (wire -> |0>, phase kick P ^= S[q] if b), matching
`invsqrt_pp_sim.py` (public ThemBones tool). Per-wire `known` flag = "value is
a deterministic function of x"; any write under `if b` or inside
`PUSH_CONDITION` clears it, `HMR`/`R` restores it. Only gates whose 3 wires are
all `known` are certified. A certified deletion changes neither the final
wire values nor the accumulated Z-phase for any x, hence for every HMR
transcript.

Checks in the same kernel: (1) an all-x state+phase equality certificate
between patched and parent tapes, (2) the official verifier at
`shots_per_x=1` on both tapes.

## Result

```
nq=37 lines=60789 NX=3133452 W=48961
parent sim 3.1s  tof(total/known)=1553/0  delete=0  downgrade=0
unknown_kinds = {}
certificate: same_all_x_state True, same_all_x_zphase True (no gate patched)
verify1 parent : PASS 60927.56295465577 tof 1406.3121 t 5.4995 rot 33  144.8 s
verify1 patched: PASS 60927.56295465577 (identical tape sha 6b592145...)  144.4 s
NO CANDIDATE
```

**Null, and structurally so:** `tof_known = 0`. Every wire becomes
transcript-dependent under the strict model (the tape does conditional `X`/`CX`
on x wires as part of measurement-based uncomputation, e.g. `X q18` inside a
`PUSH_CONDITION if b1`), so *no* toffoli-like gate can be certified from a
single-transcript value vector. The exact-range question cannot be answered
without branching on the 1,278 HMR bits.

The class is nonetheless already closed, by the complementary (stronger for
this purpose) check in `experiments/invsqrt/20261124_q37_opt` §2: a
GF(2)-fingerprint symbolic census finds **0 constant-control gates** (0 CCX,
0 CCZ, 0 CSWAP), **0 exact CCZ/CSWAP cancellation pairs**, 0 degenerate gates,
0/8 convertible `del_and`, 1 duplicate AND out of 1,274. A gate that is
symbolically non-constant would need a *collision* of its firing set with the
unreachable x region to be deletable; the fingerprint census tests 1,553 gates
and finds none with a constant control, and the product account (1,275
unconditional CCX <-> 1,274 distinct ANDs + 1 repeat) leaves no
recomputation/factoring slack. No second kernel was spent re-deriving that.

## Measured timing (the useful artefact of this kernel)

Official invsqrt verifier, `shots_per_x=1`, `batch_size=12`, 3,133,452 shots,
Kaggle CPU script kernel, 2 cores:

* **144.8 s** (first) / **144.4 s** (second) per full sweep of all x,
* full benchmark = 64 sweeps = **200,540,928 shots ~ 2.57 h** single-stream
  (the verifier chunks across workers, so wall time can be lower),
* i.e. a full 2-salt Level-(c) verification fits in one Kaggle kernel push
  (~5.2 h) — affordable for a future candidate.

Also re-confirmed on a fresh kernel: baseline PASS
`60927.56295465577`, sha `6b592145...`, worst `0.9994717987127908 @ x=252`.

## Relation to prior work (do not redo)

* `20261124_profile/README.md` — width/liveness/cost anatomy, 36Q pricing.
* `20261124_q37_opt/` (parallel line, untracked at the time of writing) —
  exhaustive *symbolic* peephole census (all 0), value-liveness peak (37 in 190
  ops / 11 HMR cascades), phase-margin ablation (deleting any rotation FAILs),
  recompute-instead-of-store infeasible, generator `cap` sweep blocked by an
  incomplete ThemBones environment.
* `squeeze` kernels — 0 free rebuild coverage of the peak (see profile §3).

## Verification level

(a) static/exact analysis + (b) full-x (3,133,452-shot) official verifier on
the **unchanged baseline** as a control. No candidate, no cost change, no (c)
claim.

## Next step (recommended, in order)

1. **Do not** spend more turns on tape-local deletion / width squeezes: two
   independent censuses (symbolic and combinatorial) are at 0 and the value
   model shows no free rebuild exists at the 11 peak cascades.
2. Fund the only two levers with real money on them:
   (i) reproduce the ThemBones `src_dq18c` generator bit-exactly at `cap=37`
      (= `6b592145`) and then `cap=36` -> -2.70 % C (+0.9 % GM), budget
      +44.5 toffoli-eq;
   (ii) a new arithmetic family that needs **fewer distinct ANDs** (1,274 is
      the real cost driver: -45 ANDs = -2.7 % C) and/or a shorter phase
      register (each rotation removed = -0.44 % C, but the x=252 margin test
      forbids deleting any of the 33 at the current truncation error).

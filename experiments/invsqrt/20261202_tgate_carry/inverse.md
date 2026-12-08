# Inverse-divider carry audit

The m565625 parent has 438 classically enabled CCX and 14 classically enabled CCZ instructions in the audited envelope [11635,33838). PC numbers are zero-based physical lines, including declarations. The count includes operations guarded through PUSH_CONDITION. No new positive-cost reduction was certified in this audit. The implementation returns an empty edit set.

## What was checked

On 4,096 legal inputs paired with seeded measurement outcomes, 451 of these 452 physical sites executed on at least one lane. At every such CCX the control product falls outside the affine span of the other 35 wire values and a constant on its enabled shots. At every such CCZ its sign falls outside the span of NEG, Z and CZ at the same cut. Infeasibility on any set of actual input/transcript pairs refutes a universal equality in those dictionaries. PC 21249 is controlled by b2124, which the earlier exact guard census establishes is always zero.

For each of the 17 HMR cleanup blocks b1601 through b1617, 8,192 legal-input witnesses were replayed on the zero transcript. The search allowed sign terms from single wires and pairs and any signs obtainable by combinations of S phases. It included post-gate cuts up to 350 PCs after the measurement, at unguarded HMR, CCX and CSWAP instructions. All 17 measured functions fall outside this dictionary. This search concerns the specified cuts with the repair removed. Longer windows, new data schedules, additional classical branches or T-angle constructions can change the result.

For example, for b1601 the first low carry uses a full-adder column. The two-bit identity gives four odd terms if the prior carry and both before/after sums are accessible. Both sums have already overwritten their original data at the measurement cut. For all 32 assignments the script checks the integer identity including an arbitrary incoming carry. It does not treat unavailable values as physical phase locations.

## Available scratch

The idle q29 wire cannot be cleared by any function of the remaining 35 wires at PC 29832. Inputs 1 and 65536 give exactly the same 35-wire pattern `0x287407ff9` with q29 masked out. q29 is respectively 1 and 0. A measurement-tape decision diagram propagates both inputs from the beginning of the KMX, splits on each enabled HMR and proves the complete computational-basis state at this cut independent of those outcomes. This refutes a clean-scratch optimization even though random samples concentrated on large inputs frequently observe q29 equal to zero.

## Reproduction

Run from the invsqrt worktree with Python 3.12.

```sh
../../.venv/bin/python -B experiments/invsqrt/20261202_tgate_carry/inverse.py
```

The completed run printed 438 CCX, 14 CCZ, the single inactive witness PC 21249, 17 span failures, the all-feedback q29 collision, and no accepted edits. The measured resource reduction for this subsearch is zero by construction because it keeps the parent circuit. This was an in-memory pure-Python study. No official local or leaderboard measurements were made.

## T-count minimum for the five b1408 increments

The existing seven-T payment is optimal in the following reduced arithmetic model. Take seven independent input bits for the initial two-bit word and five incoming carries. Within each increment permit every parity of the two word bits and its current carry before and after either word-bit update. The temporary high bit after its first update differs from the final high bit by the available carry, so its parities are included. The dictionary has 43 nonzero parity columns on the exact 128-row truth table. The model allows arbitrary insertions of S phases, Z, CZ, and constant signs. Since each phase column is available with either T sign modulo S, duplicate T columns can be removed in pairs.

The sign target is the XOR of the five overflow bits. Candidate odd-angle columns must XOR to zero on all 128 inputs. Matching two halves of each subset finds 0, 0, 61, 226, 680, and 3,400 candidate subsets at weights one through six. For each, binary carry-plane arithmetic computes its exact residual in eighth turns, and elimination over the free S/sign phases rejects it. The seven parent columns (five carries and the two endpoint low bits) pass the identical membership check. Run `../../.venv/bin/python -B experiments/invsqrt/20261202_tgate_carry/inverse_increment_bound.py` to reproduce the result. Additional wires or dependencies among actual divider inputs can enlarge the set of valid circuits outside this model.

The same command also checks reachable-input restrictions. It replays 15,278 legal inputs with b1408 enabled and other measurement coins zero, records the actual upper word and the five incoming carries, and runs the synthesis search on the resulting 88 distinct input patterns. All six weight counts and the seven-T minimum persist. Adding q2 and q27 at the phase cuts of the first two increments yields 165 distinct patterns, 111 parity columns, and 0, 0, 579, 8,089, 95,360 and 1,177,816 feasible subsets of weights one through six. Every subset fails the Clifford-membership check, also when arbitrary input-independent phase is free. The parent seven-term construction passes on both restricted domains. A single legal witness subset with this lower bound rules out a six-T solution that is valid for all inputs and transcripts in the specified dictionary. The 88 and 165 are witnessed pattern counts, not claims of complete reachable-state coverage.

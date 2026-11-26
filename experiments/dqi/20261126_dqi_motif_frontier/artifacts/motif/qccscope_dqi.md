# qccscope report: `dqi.kmx` (task dqi)

ops 69,782,187; qubits 900; bits 691866; static Toffoli-like 318,961 (conditional 51,027); analysis 331.5 s

Value scan: 256 sampled inputs; executed Toffoli mean 316,130.62; end state {'inputs_restored': True, 'dirty_ancillas': 0, 'bad_resets': 0}

## Exchange rates (exact, from the verifier formulas)

| task | cost | score | pts_per_toffoli | pts_per_qubit | toffoli_per_qubit |
|---|---|---|---|---|---|
| invsqrt | 78765.5 | 26.3665 | 0.00531 | 0.2007 | 37.8 |
| dqi | 3.6021e+11 | 67.8479 | 2.38e-05 | 0.0205 | 861.5 |
| chem | 2.95359e+08 | 11.3611 | 0.00123 | 0.0213 | 17.3 |

GM now 27.28999; target 27.83 needs a total log-cost cut of 0.0588 (= 5.71 % of one task's cost). Chem Toffoli = loader Toffoli per pass (counted twice).

## Census

| op | total | conditional |
|---|---|---|
| CX | 38856027 | 3994199 |
| CCX | 312245 | 44998 |
| CZ | 1773977 | 1771289 |
| CCZ | 6716 | 6029 |
| X | 202688 | 191772 |
| Z | 403847 | 403847 |
| SWAP | 557467 | 400441 |
| HMR | 80632 | 41465 |
| R | 40741 | 28175 |
| NEG | 309 | 309 |
| BIT_INVERT | 20687847 | 20506191 |
| BIT_STORE0 | 5425604 | 1963986 |
| BIT_STORE1 | 12275 | 7209 |
| PUSH_CONDITION | 710906 | 65166 |
| POP_CONDITION | 710906 | 65166 |

## Toffoli kinds (static)

| kind | count |
|---|---|
| CCX->busy (accumulate) | 265257 |
| CCX conditional | 44901 |
| CCZ | 6716 |
| CCX->fresh (AND compute) | 1981 |
| CCX xor-out (same product, target unchanged) | 106 |

MBU erasures (HMR of a wire last written by an AND): 88; conditional Toffolis 51027

## Timeline (cost attribution by position)

| ops | toffoli | recomputed | z_pow | width_max | width_mean |
|---|---|---|---|---|---|
| 0-5815182 | 0 | 0 | 0 | 840 | 840.0 |
| 5815182-11630364 | 0 | 0 | 0 | 840 | 840.0 |
| 11630364-17445546 | 0 | 0 | 0 | 840 | 840.0 |
| 17445546-23260729 | 20746 | 0 | 0 | 900 | 859.4 |
| 23260729-29075911 | 29209 | 5 | 0 | 900 | 875.9 |
| 29075911-34891093 | 66417 | 125 | 0 | 900 | 876.2 |
| 34891093-40706275 | 39633 | 842 | 0 | 900 | 897.9 |
| 40706275-46521458 | 35984 | 1149 | 0 | 900 | 878.2 |
| 46521458-52336640 | 48236 | 788 | 0 | 900 | 878.5 |
| 52336640-58151822 | 29228 | 368 | 0 | 900 | 886.2 |
| 58151822-63967004 | 18575 | 352 | 0 | 900 | 887.2 |
| 63967004-69782187 | 30933 | 805 | 0 | 900 | 882.9 |

## Gadget census (segments at width valleys; equal up to wire renaming)

1612 segments, 1568 distinct; share of Toffolis in repeated gadgets 1.0 %

| sig | instances | toffoli_each | wires | ops | first | peak |
|---|---|---|---|---|---|---|
| 57127d4c54bc60cff64a | 1 | 44286 | 900 | 6332499 | 36126345 | 900 |
| a0f155d68e3958a694c8 | 1 | 9171 | 900 | 826642 | 22231304 | 888 |
| 3feb22a50e43ab8a984e | 1 | 9128 | 855 | 843194 | 66279322 | 879 |
| 84bdad06fb8f0220a0a5 | 1 | 2971 | 900 | 1621150 | 61882169 | 900 |
| ccf1baa0bf68efc81fea | 1 | 2955 | 900 | 45848 | 29806261 | 900 |
| b074b723db123a2810de | 1 | 2898 | 636 | 1615542 | 25074417 | 889 |
| 99e5aa444a30af329a85 | 1 | 2628 | 889 | 677245 | 30674948 | 877 |
| 3024e0b2beaed8f25ae5 | 1 | 1932 | 900 | 195533 | 26733764 | 900 |
| 51d2e6f6a075da876413 | 1 | 1820 | 567 | 184502 | 61686489 | 879 |
| a3107653233f42cdd3a3 | 1 | 1752 | 876 | 634762 | 31624946 | 900 |
| f29e36f40351533244ac | 1 | 1652 | 534 | 159678 | 61402662 | 879 |
| 873e858c72e81d6de074 | 1 | 1596 | 482 | 107156 | 26967211 | 857 |
| e147b4157bd3596010e5 | 1 | 1573 | 900 | 520757 | 32767309 | 900 |
| 415e220b6283a36ae017 | 1 | 1554 | 900 | 1121128 | 20536588 | 900 |
| 541a45ba77dbd915d7ed | 1 | 1554 | 900 | 1121308 | 67918700 | 900 |

## Width

static peak 900; ops at peak 17,262,689; episodes 981

episode openers: {'CX->fresh (copy/accumulator)': 392, 'SWAP': 319, 'CCX->fresh (AND/carry temp)': 236, 'CX': 33, 'X': 1}

greedy idle cover (wire, episodes covered, ops covered): [(710, 901, 5816182), (63, 33, 2571610), (873, 6, 190798), (81, 16, 174462), (340, 3, 83694), (899, 3, 71197), (159, 1, 32499), (0, 1, 18809), (887, 1, 18635), (379, 1, 2304)]; uncoverable 15

longest-lived non-register wires (wire, open, close, length): [(44, 34345632, 46696930, 12351298), (163, 34511412, 46729219, 12217807), (179, 34540514, 46729342, 12188828), (103, 34550718, 46729207, 12178489), (188, 34613034, 46729271, 12116237), (156, 34612886, 46727441, 12114555)]

## Structure

carry-like ladders (start op, length) top 10: [(55018405, 22), (60927685, 22), (53675029, 21), (60191847, 21), (52749680, 20), (60139933, 16), (52782192, 13), (34428496, 12), (49357642, 12), (52174738, 12)] (total 4429 ladders of length >= 4)

CX fanout runs (length: count), longest 6: [(433, 1), (444, 2), (446, 2), (497, 2), (499, 2), (528, 2)]

multiplicative depth: max 3241

value scan: const0 5324, affine 10335, CSWAP no-op 0, always-swap 0, repeated products 4434 (distinct products 219183), zero gaps 170477

## Findings (estimated saving and leaderboard points)

| id | motif | count | d_toffoli | d_qubits | points | confidence | note |
|---|---|---|---|---|---|---|---|
| E1 | peak width 900: 981 episodes, 17262689 ops | 981 | 0.0 | 1 | +0.0205 | bound | value of removing one qubit (Amdahl ceiling of the width lever) |
| A7+0 | retain repeated products with 0 extra qubit(s) | 4434 | 31.0 | 0 | +0.0007 | sampled | 31 of 4434 repeats fit (earliest-end greedy) |
| A3 | dead write (CCX target only written, then HMR) | 8 | 8.0 | 0 | +0.0002 | exact | drop the CCX; its phase is an if m: CZ on the controls |
| A1 | Toffoli-erased AND (MBU would erase for free) | 0 | 0.0 | 0 | +0.0000 | exact | replace 2nd CCX by HMR + if m: CZ a b |
| A2 | cancelling identical Toffoli pair | 0 | 0.0 | 0 | +0.0000 | exact |  |
| A4s | Toffoli with a statically |0> control | 0 | 0.0 | 0 | +0.0000 | exact |  |
| A4v | Toffoli product 0 on all 256 samples | 5324 | 0.0 | 0 | +0.0000 | sampled | rare-active Toffolis: not removable without proof on all inputs |
| A5 | affine Toffoli (product equals a control) | 10335 | 0.0 | 0 | +0.0000 | sampled |  |
| A6 | CSWAP no-op / always-swap | 0 | 0.0 | 0 | +0.0000 | sampled |  |
| A7+1 | retain repeated products with 1 extra qubit(s) | 4434 | 31.0 | -1 | -0.0197 | bound | 31 of 4434 repeats fit (earliest-end greedy) |
| A7+2 | retain repeated products with 2 extra qubit(s) | 4434 | 31.0 | -2 | -0.0401 | bound | 31 of 4434 repeats fit (earliest-end greedy) |
| A7+3 | retain repeated products with 3 extra qubit(s) | 4434 | 31.0 | -3 | -0.0605 | bound | 31 of 4434 repeats fit (earliest-end greedy) |

Confidence: exact = proven statically or on all inputs; sampled = seen on the samples only (verify before use); bound = ceiling / what-if, not a construction.

## Earlier measured results for this task (not redone)


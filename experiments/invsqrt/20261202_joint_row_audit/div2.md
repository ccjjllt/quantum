# DIV2 forward–inverse row pairs and carry costs

**The 17 arithmetic rows whose forward and inverse bodies both fall inside the requested FWD_DIV2 windows cost 117 forward and 146.25 inverse Toffoli-like gates per shot. The inverse overhead is 29.25.** A separate set of 17 longer inverse bodies spanning FWD_DIV2 and POST3 can save 11.75 gates per shot if a fourth clean carry slot is available. The known 36-qubit method for freeing and restoring q35 costs 22, so combining those two changes would increase the cost by 10.25 per shot.

The parent is m653125, SHA-256 `d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73`. Program counters (PCs) are zero-based physical lines, including register declarations. All intervals are half-open. One executed CCX, CCZ or CSWAP contributes one Toffoli-like gate (TL). Counts below are expectations per shot and include the execution probabilities of classical HMR guards. [Parent KMX](../../../artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx)

## Requested windows and physical stage boundaries

| Requested block | Forward interval and TL | Inverse interval and TL | Physical coverage |
|---|---|---|---|
| HO_2b_3 | [6439,6959), 45 | [22375,24277), 54.96875 | The forward interval includes 6 TL at the end of the preceding divider and 39 TL in FwdDiv2. The inverse interval costs 26.25 TL before InvDiv1 begins at 23769 and 28.71875 TL after that cut. |
| POST3 | [6959,7391), 32 | [21300,22375), 14.375 | There are four complete eight-TL forward rows. The inverse of the b340–346 row falls in POST3. The inverse bodies of the other three fall in the requested FWD_DIV2 inverse window. |
| FWD_DIV2 | [7391,10537), 154 | [12088,21300), 183 | The forward cost is 149 CCX plus five CSWAP, with two free S-class rotations. The inverse cost is 182.5 CCX plus 0.5 CCZ. |

The physical FwdDiv2 stage occupies [6479,9139) and costs 194 TL. InvDiv2 occupies [12088,23769) and costs 223.625 TL. These stages are identical, line for line, to the corresponding m615625 prefix. Within the requested forward window, [7391,9139) costs 123 TL, [9139,9605) and [9605,10505) cost 7 TL each, and the opening of Phaser at [10505,10537) costs 17 TL. The free rotations are Z_POW 1.5 at PC 10114 and Z_POW 0.5 at PC 10305. The 2,469 physical lines from the requested inverse cutoff at 21300 to the end of InvDiv2 cost 40.625 TL. [Stage boundaries and costs](../20261202_35q_audit/research.md) · [Odd divisor and physical remainder rows](../20261202_global_arch/actual_divider.md)

## Row pairs in inverse execution order

The first column identifies the forward HMR outcomes. The inverse row reconstructs the corresponding carries and applies phases controlled by those outcomes. For the shortest row, the same pair of controls updates the same target in both directions. The PC ranges select the arithmetic bodies. Free X and CX instructions between bodies can be grouped with either adjoining row. The five forward intervals nearest the terminal word use the boundaries from the earlier fixed-interface study. Each inverse cost includes the probability-weighted contributions of its alternative branches.

| Forward HMR | Forward PCs | Inverse PCs | Forward TL | Inverse TL |
|---|---|---|---:|---:|
| No HMR, q21·q29 updates q25 | [9020,9065) | [12088,12129) | 1 | 1 |
| b463–464 | [8975,9020) | [12129,12209) | 3 | 3 |
| b460–462 | [8898,8975) | [12209,12304) | 5 | 5.5 |
| b456–459 | [8812,8898) | [12337,12454) | 6 | 7 |
| b451–455 | [8741,8812) | [12493,12647) | 7 | 8.5 |
| b445–450 | [8651,8713) | [12693,12899) | 7 | 8.5 |
| b438–444 | [8545,8616) | [12951,13443) | 8 | 10.25 |
| b431–437 | [8435,8507) | [13501,14027) | 8 | 10.25 |
| b424–430 | [8323,8395) | [14088,14614) | 8 | 10.25 |
| b417–423 | [8211,8283) | [14675,15201) | 8 | 10.25 |
| b410–416 | [8099,8171) | [15262,15788) | 8 | 10.25 |
| b403–409 | [7987,8059) | [15849,16375) | 8 | 10.25 |
| b396–402 | [7875,7947) | [16436,16962) | 8 | 10.25 |
| b389–395 | [7763,7835) | [17023,17549) | 8 | 10.25 |
| b382–388 | [7651,7723) | [17610,18136) | 8 | 10.25 |
| b375–381 | [7539,7611) | [18197,18723) | 8 | 10.25 |
| b368–374 | [7427,7499) | [18784,19310) | 8 | 10.25 |
| b361–367 (POST3 forward) | [7315,7387) | [19371,19897) | 8 | 10.25 |
| b354–360 (POST3 forward) | [7203,7275) | [19958,20484) | 8 | 10.25 |
| b347–353 (POST3 forward) | [7091,7163) | [20545,21071) | 8 | 10.25 |
| b340–346 (POST3 both) | [6979,7051) | [21331,22127) | 8 | 8.875 |
| b333–339 (HO_2b_3 both) | [6797,6869) | [22393,22862) | 8 | 7.25 |
| b327–332 (HO_2b_3 both) | [6687,6751) | [23022,23361) | 7 | 5.75 |
| b322–326 (HO_2b_3 both) | [6581,6636) | [23445,23663) | 6 | 4.25 |

The last four rows select between two schedules using b1180. In table order, the two branches contribute (4.25, 4.625), (3.5, 3.75), (2.75, 3) and (2, 2.25) TL per shot. The inverse circuit combines b339, b332 and b326 into derived classical bits at PCs 22392, 23021 and 23444 respectively, one line before the corresponding bodies. Selector operations and phase repairs also occur outside the rows in the table. For the lower-cost inverse bodies, a standalone row difference therefore cannot be booked as a circuit saving. Including all those operations, the entire InvDiv2 stage costs 223.625 − 194 = 29.625 TL more than FwdDiv2. [Four inverse branch costs](../20261202_invdiv_late/early.md)

The first 17 pairs account for 117 forward and 146.25 inverse TL inside the requested FWD_DIV2 windows. The remaining 37 forward TL comprise the six-TL transform at [9065,9139) and 31 TL after it. The remaining 36.75 inverse TL comprise the three inverses of POST3 forward rows (30.75 TL) plus 6 TL at [21071,21300). The CCZ at PC 21281 has zero charge because its guard b2124 remains clear. Three HMR outcomes from [9065,9139), b465, b468 and b469, are read at postPhaser PCs 12045–12047. POST3 inverse PCs 22224–22239 also read b466 and b467. Assigning the terminal transform wholly to the neighboring inverse arithmetic row would omit those cross-stage phase constraints. [Bounds for the last five row interfaces and the terminal transform](../20261202_exact_followup/research.md)

## Three versus four clean carry slots

For k = 0…12, the repeating forward body is [8435−112k,8507−112k), its inverse is [13501+587k,14027+587k), and their shared guard labels run from b(431−7k) through b(437−7k). Of the 24 physical CCXs in the representative inverse body [13501,14027), five always execute, seven execute with probability 1/2, two with probability 1/4 and ten with probability 1/8. The result is 10.25 TL. Computing seven carries and updating the high bit costs 8 TL forward, giving an inverse overhead of 2.25 per pair. An earlier 840-state Bellman calculation establishes 10.25 as the optimum for ordinary temporary carries in three clean slots, allowing adaptive measurement and delayed phase correction. Its model excludes dirty slots, cross-row reuse, other arithmetic representations and T-phase corrections. [Three-slot model and parent row](../20261202_tgate_carry/midrow_pebble.py)

The existing four-slot construction covers 17 consecutive longer inverse bodies, beginning with b460–462 and ending with b354–360. Their forward partners cost 129 TL in total. The fourth slot must enter clean.

| Carry width | Rows | Three-slot TL per row | Four-slot TL per row | Total saving in TL |
|---:|---:|---:|---:|---:|
| 4 | 1 | 5.5 | 5 | 0.5 |
| 5 | 1 | 7 | 6.5 | 0.5 |
| 6 | 2 | 8.5 | 8 | 1 |
| 7 | 13 | 10.25 | 9.5 | 9.75 |
| All widths | 17 | 162.75 total | 151 total | **11.75** |

The seven-carry construction retains c0, c3, c5 and c6. Its base cost is 8 TL. After measuring c5, half the branches recompute c4 (0.5 expected TL). After measuring c3, half recompute c1 and c2 (1 expected TL). **Within the requested forward and inverse FWD_DIV2 windows, 15 of the longer bodies qualify and the gross saving is 10.25 TL.** The two shorter matched rows already have zero inverse overhead. An eighteenth longer body, b347–353 at [20545,21071), starts after q35 returns to use. Applying the same template there would save another 0.75 TL if an independent clean slot were available. The existing 17-row patch ends before this row. [Four-slot generator and carry schedule](../20261201_breakthrough/build_s4_adders_12133_20559.py) · [Inverse row parameters and boundary row](../20261202_35q_audit/inverse_rows.py)

At fixed 36-qubit width, precision and rotation count, the projected score change for all 17 longer rows is 36(C−11.75). Here C includes the Toffoli-equivalent cost per shot of freeing the fourth slot, restoring its data and paying the resulting phases. The known q35 construction parks the wire over [12089,20516) and restores its value for PC 20515 at C = 22. The combined change therefore costs an extra 10.25 Toffoli-equivalents per shot, or 369 score points. A free fourth slot at 36 qubits would save 423 score points. Adding a 37th physical qubit has a different price. Using the parent empty-salt Gate B charge B = 1664.5592953 per shot, the projected score change is 37(B−11.75)−36B = **+1229.81** points. These are projections for the respective schedules. [q35 recovery construction](../20261202_35q_audit/research.md) · [Parent empty-salt Gate B receipt](../../../artifacts/20261201_breakthrough/verify_joint_m653125/s0/verify_joint_m653125_empty.json)

## Verification scope

A read-only scan matched the b labels in the pinned KMX and computed costs with a small decision diagram for classical guards. Each enabled HMR introduces a fresh fair coin. The scan applies BIT_INVERT, BIT_STORE0 and PUSH/POP_CONDITION under their actual guards and charges each TL by its execution probability. The first 33,870 physical lines of m653125 and m615625 agree. The four-slot generator uses the earlier c04bf1d0 source. All 17 original row bodies and the additional boundary row match that source line for line at a +44 PC offset. The archived generator checks the internal measurement branches on 128 sampled data and external-guard assignments per row. This audit used static inspection only. It produced no candidate and ran no new branch replay, solver, full truth table, official verifier or leaderboard submission.

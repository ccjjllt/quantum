# DIV1 forward and inverse row ledger

The 35 forward rows in physical PCs [1791,5642) cost **272** unconditional CCX. Their matched inverse is [25806,33023), with **315 CCX + 3 CCZ static**, or **301.125 expected** charged gates. Together they cost **573.125** per shot. PCs count zero-based physical lines, including register declarations, in [the m653125 KMX](../../../artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx), SHA-256 `d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73`.

Forward [1791,1819) and [1819,1826) are exact text reversals of [32995,33023) and [32988,32995), respectively. At the other end, [5642,5652) and [25796,25806) have the same ten commuting CNOTs, with q26 controlling q5 through q14. The proposed inverse endpoint 33874 cuts inside an unrelated nonlinear gadget. The extra [33023,33874) has 43 unconditional CCX and the half-rate CCZ at 33865. Thus the literal [25806,33874) totals **358 CCX + 4 CCZ static, 344.625 expected**. The archival 02/06 stage census uses broader divider boundaries and answers a different attribution question. [Stage census](../20261202_35q_audit/research.md)

The two tables follow forward order. A selector names the physical control of the add/subtract fanout, not a stable remainder-bit name across the circuit. A physical row includes its selector setup, additions and cleanup, and any affine glue allocated to that row. A cost in the table belongs to the PC at which the instruction actually appears. Shared carry preparation can execute before the logical row that consumes it. The debt column lists the consecutive original carry HMR IDs whose coefficients are consumed on the inverse. The additional locally corrected q22 HMRs b1674–b1690 are excluded from that column. Several digits share a single inverse interval, as noted below.

## First forward pass, [1791,3945)

The 17 rows cost 150 forward. Their inverse [28521,33023) has 194 CCX + 3 CCZ, 180.125 expected. The first row includes the 28-instruction affine prelude. The final two rows' inverse sign corrections interleave. Their 32.25 expected inverse charge is included once.

| Selector | Forward PCs | Forward CCX | Forward HMR debt IDs | Inverse PCs | Static inverse CCX + CCZ | Expected inverse | Pair total |
|---|---:|---:|---|---:|---:|---:|---:|
| q14 | [1791,1968) | 10 | b19–27 | [32751,33023) | 10 + 0 | 10 | 20 |
| q13 | [1968,2127) | 11 | b28–37 | [32456,32751) | 11 + 0 | 11 | 22 |
| q12 | [2127,2269) | 10 | b38–46 | [32232,32456) | 10 + 0 | 10 | 20 |
| q11 | [2269,2411) | 10 | b47–55 | [32004,32232) | 10 + 0 | 10 | 20 |
| q10 | [2411,2568) | 11 | b56–65 | [31761,32004) | 10 + 0 | 10 | 21 |
| q9 | [2568,2724) | 11 | b66–75 | [31499,31761) | 11 + 0 | 10.5 | 21.5 |
| q8 | [2724,2906) | 13 | b76–86 | [31148,31499) | 14 + 0 | 12 | 25 |
| q7 | [2906,3073) | 12 | b87–96 | [30796,31148) | 18 + 0 | 15 | 27 |
| q6 | [3073,3225) | 11 | b97–105 | [30484,30796) | 16 + 0 | 13.5 | 24.5 |
| q5 | [3225,3362) | 10 | b106–113 | [30211,30484) | 14 + 0 | 12 | 22 |
| q4 | [3362,3484) | 9 | b114–120 | [29978,30211) | 12 + 0 | 10.5 | 19.5 |
| q3 | [3484,3597) | 8 | b121–126 | [29777,29978) | 10 + 0 | 9 | 17 |
| q2 | [3597,3691) | 7 | b127–131 | [29635,29777) | 7 + 1 | 7.5 | 14.5 |
| q1 | [3691,3772) | 6 | b132–135 | [29513,29635) | 4 + 1 | 4.25 | 10.25 |
| q0 | [3772,3840) | 5 | b136–138 | [29370,29513) | 5 + 0 | 2.625 | 7.625 |
| q31 | [3840,3895) | 4 | b139–140 | [28521,29370) | 32 + 1 | 32.25 | 38.25 (q31 + q25) |
| q25 | [3895,3945) | 2 | b141–144 | shared with q31 | shared | shared | included above |

## Second forward pass, [3945,5642)

The 18 rows cost 122 forward. Their inverse [25806,28521) costs 121 unconditional CCX. No charged operation in this inverse pass is classically conditioned.

| Selector | Forward PCs | Forward CCX | Forward HMR debt IDs | Inverse PCs | Static inverse CCX + CCZ | Expected inverse | Pair total |
|---|---:|---:|---|---:|---:|---:|---:|
| q26 | [3945,4076) | 8 | b145–151 | [28346,28521) | 7 + 0 | 7 | 15 |
| q14 | [4076,4188) | 8 | b152–158 | [28158,28346) | 8 + 0 | 8 | 16 |
| q13 | [4188,4300) | 8 | b159–165 | [27970,28158) | 8 + 0 | 8 | 16 |
| q12 | [4300,4412) | 8 | b166–172 | [27782,27970) | 8 + 0 | 8 | 16 |
| q11 | [4412,4524) | 8 | b173–179 | [27594,27782) | 8 + 0 | 8 | 16 |
| q10 | [4524,4636) | 8 | b180–186 | [27406,27594) | 8 + 0 | 8 | 16 |
| q9 | [4636,4748) | 8 | b187–193 | [27218,27406) | 8 + 0 | 8 | 16 |
| q8 | [4748,4860) | 8 | b194–200 | [27030,27218) | 8 + 0 | 8 | 16 |
| q7 | [4860,4972) | 8 | b201–207 | [26842,27030) | 8 + 0 | 8 | 16 |
| q6 | [4972,5079) | 8 | b208–214 | [26668,26842) | 8 + 0 | 8 | 16 |
| q5 | [5079,5175) | 7 | b215–220 | [26516,26668) | 7 + 0 | 7 | 14 |
| q4 | [5175,5278) | 8 | b221–226 | [26348,26516) | 7 + 0 | 7 | 15 |
| q3 | [5278,5368) | 7 | b227–231 | [26213,26348) | 6 + 0 | 6 | 13 |
| q2 | [5368,5445) | 6 | b232–235 | [26100,26213) | 5 + 0 | 5 | 11 |
| q1 | [5445,5509) | 5 | b236–238 | [26009,26100) | 4 + 0 | 4 | 9 |
| q0 | [5509,5560) | 4 | b239–240 | [25940,26009) | 3 + 0 | 3 | 7 |
| q31 | [5560,5598) | 3 | b241 | [25899,25940) | 2 + 0 | 2 | 5 |
| q25 | [5598,5642) | 2 | b242 | [25806,25899) | 8 + 0 | 8 | 10 |

## Which costs come from deferred cleanup

The first q25 inverse row in the second pass carries eight charged instructions. Its own two are at 25869 and 25884. The other six, at 25828, 25839, 25845, 25851, 25857 and 25863, prepare the q4, q3, q2, q1, q0 and q31 row carries. The q4 product is folded into q22 and reset on q23 at 25834. The q3, q2, q1, q0 and q31 preparations remain on q23, q24, q30, q35 and q27 until HMR 26345, 26210, 26097, 26006 and 25937 respectively. q25's own product on q34 is reset at 25896. These placements explain the apparent six-gate q25 premium and the one-gate reduction in each of the six later physical rows. The q26 inverse row uses seven CCX versus eight forward. The second pass saves one on balance.

In the first pass's fused q31/q25 inverse block, b144 comes from the forward HMR on q26 at 3944, while b529 comes from the HMR on q20 at 11666. PCs 28556–28557 combine those coins in b1600, which applies Z to q29 at PC 29290. References to b139 and b140 bracket the references to b141–b143. A replacement consequently needs to preserve the relative phase for the original coefficient of each external coin. Of the block's 32.25 expected gates, 19 are unconditional CCXs in [28521,29110) before the carry-generation sequence starting at 29110. Assigning that whole cost to either digit separately would conceal the shared preparation. The excess over both forward rows is 26.25, out of the first pass's total inverse premium of 30.125.

### Exact branch charges

The matched inverse has 286 unconditional CCXs, plus 25 physical CCXs charged at one half, controlled by b1601–b1617. The remaining four physical CCXs have probabilities 3/4 at PC 29311, 3/8 at 29434 and 1/8 each at 29471 and 29476. Here b2142 initially equals the OR of the independent fair outcomes b1929 and b1930. The branch at 29434 also requires b1934, and the two later sites use the complemented OR with b1934. The three CCZ rates are 1/2 at 29327 (b1929 implies the OR), 1/4 at 29606 (b1939 with complemented b1934), and 1/2 at 29759 (b1945). Totals are 299.875 expected CCX and 1.25 expected CCZ. Arithmetic phases in these two matched spans contain no Z_POWs.

### Eight late rows and the remainder

The physical late window [29649,31728) contains 102 static CCX and one CCZ, **90 expected**. The eight corresponding q9 through q2 forward rows [2568,3691) contain 81 unconditional CCX. The forward/inverse pair therefore costs **171**. Expanding to entire inverse row envelopes [29635,31761) leaves the charged count unchanged. Outside those eight rows, the other matched rows cost 191 forward + 211.125 inverse = **402.125**. If auditing the originally proposed inverse extent, the 43.5 from [33023,33874) are a further, separately attributable amount.

| Forward selector | Carry body in inverse | Expected inverse | Guarded repair |
|---|---:|---:|---|
| q2 | [29649,29763) | 7.5 | b1945 |
| q3 | [29777,29978) | 9 | b1601–1602 |
| q4 | [29978,30211) | 10.5 | b1603–1604 |
| q5 | [30211,30484) | 12 | b1605–1607 |
| q6 | [30484,30796) | 13.5 | b1608–1610 |
| q7 | [30796,31148) | 15 | b1611–1613 |
| q8 | [31185,31439) | 12 | b1614–1616 |
| q9 | [31527,31728) | 10.5 | b1617 |

These eight row bodies reach the earlier fixed-ripple tariff of 90 in its stated node and scratch-position model. Changing the representation, retaining a carry across a row or jointly paying two HMR coefficients changes the model. An existing local proof identifies the *same* Boolean product at PCs 29131 and 29535 over all assignments to the intervening 20 value wires for 32 schedules. In the cited legal-input witness its retention as an extra bit raises affine rank from 37 to 38 at six intermediate cuts. An affine encoding on the same 36 wires cannot keep both the full prior data and that product across those cuts. The alternative would need a changed intermediate representation, a different checkpoint, or an explicit recomputation tariff. [Fixed-ripple bodies](../20261202_invdiv_late/late_bounds.py) · [Product and rank witnesses](../20261202_invdiv_late/early.md)

For a joint forward/inverse change, the concrete interfaces are the q31/q25 transition, the five physically retained q3…q31 preparations of the second pass, and the explicit guarded repair intervals above. A carry that is moved or erased creates a sign coefficient at its HMR. Each bit must still act on the same Boolean function, or the combined replacement must prove cancellation on arbitrary transcripts. The table supplies baseline charges for this comparison. No replacement, achieved reduction, official verifier result or leaderboard measurement was produced in this audit.


## Three checkpoints and the 19-CCX accumulator interface

The archived seven-row carry-save rewrite reproduces the original inverse [29654,30080) accumulator outputs on q26, q22 and q24 and leaves q30 clean for the modified central schedule. Its complete 1,242-line payload matches pinned [28558,29800) byte for byte. The first 552 lines, pinned [28558,29110), have SHA-256 `c0d93004da52a6997bec98565ea0c688a21a32ce2bc1d4be10db20707e5b2618`. They implement 19 unconditional CCXs. At 28558 q22 and q24 are clean by HMR at 28486 and 28476. q26 receives the zero from q14 at SWAP 28520 following HMR 28347. The five temporary wires q23, q27, q30, q34, q35 also have unconditional last resets. At 29110 all five are clean again, the three outputs are **M=q26, H=q22, T=q24**, and each other wire retains its entry value. Thus, input and output cuts for a replacement are 28558 and 29110. [Archived derivation and verified payload](../20261201_breakthrough/codex_late_28ccx.md)

The three discarded forward bits are different physical predicates. Denote the q27 value just before HMR 3924 by G142, q23 before HMR 3925 by G143, and q26 before HMR 3944 by G144. Their corresponding inverse phase coefficients are E142, E143 and E144. The pinned reads give E142 = q26 + q21 + q20 + q25 + 1 and E143 = q22 + q23 + q25 on the unchanged data at 29241–29250. E144 is q29 at 29290, where b1600 equals b144 + b529. Here and below, + means XOR and juxtaposition means AND. These are the precise relative-phase observables to check when connecting a forward checkpoint to the inverse. Neither q27 nor q23 survives directly into the later arithmetic. The first new uses of the erased physical wires are 3986 (q27), 3995 (q23) and 3963 (q26).

### Decoder from the three inverse observables

Let xj denote the unchanged data input qj at 29110, for all xj occurring in the table. Each named product below is one AND. We propagated affine wire expressions through the printed KMX, assigning a new formal variable at each CCX, resetting its measured wire at HMR, and summing the physical Z/NEG coefficients. This is a gate identity for arbitrary input data and arbitrary M,H,T with the five temporary wires initially clean. It gives the following triangular reconstruction, in order.

1. Compute u, v, w. Set **M = E142 + u + v + w + x16 + x17 + x19 + x21**.
2. Compute a, b, c, d using M. Set **H = E143 + 1 + u + a + v + b + w + c + d + x16 + x17 + x18 + x19 + x21**.
3. Compute i, j, k, l using H and the earlier products. Set **T = E144 + i + d + j + k + l + x19 + x20 + H + x25 + x29**.

| Product | Pinned source CCX | First affine factor | Second affine factor |
|---|---:|---|---|
| u | 29112 | x1 + x9 | x16 + x17 |
| v | 29155 | x0 + x9 | x17 + x18 |
| w | 29197 | x9 + x31 | x18 + x19 |
| a | 29125 | 1 + u + M + x1 + x16 | u + x16 + x18 |
| b | 29168 | 1 + u + v + M + x0 + x16 + x17 + x18 | v + x17 + x19 |
| c | 29208 | 1 + u + v + w + M + x16 + x17 + x19 + x31 | w + x18 + x20 |
| d | 29236 | 1 + u + v + w + M + x16 + x17 + x19 + x25 | x20 + x21 |
| i | 29131 | 1 + u + a + H + x1 + x16 | u + a + x16 + x19 |
| j | 29253 | 1 + u + v + w + a + b + c + H + x16 + x17 + x18 + x19 + x20 + x21 + x25 | d + x20 |
| k | 29271 | 1 + u + v + w + a + b + c + H + x16 + x17 + x18 + x19 + x20 + x31 | w + c + x18 + x21 |
| l | 29282 | v + b + x17 + x20 | u + a + H + x0 + x16 + x19 + x20 |

### The raw checkpoint proposal fails on x=2 and x=3

Let Di = Gi XOR Ei. A replay of 104 legal inputs with one mixed tape per input found D142=1 at x=2, D143=1 at x=2 and x=3, and no D144 mismatch on that sample. A separate run of the all-history decision diagram on inputs 1, 2, 3 and 4 gave the exact results below. Every HMR switch is included, including the guarded measurements in the inverse.

| Legal x | (D142,D143,D144) on every tape | Can raw checkpoints supply the three decoder inputs? |
|---:|---|---|
| 1 | (0,0,0) | Yes on this input |
| 2 | (1,1,0) | No |
| 3 | (0,1,0) | No |
| 4 | (0,0,0) | Yes on this input |

The 11-CCX triangular decoder reconstructs M,H,T from the inverse observables **E**. The two counterexamples rule out a direct substitution of raw **G**, including at 39Q. They supply concrete truth conditions for synthesizing correction functions. A complete design must also handle all other legal x and all HMR histories. In particular, a rule restricted to x=2 and x=3 would need full-domain evidence.

### Width and cost of a corrected design

A proposed schedule copies G142, G143 and G144 into three initially clean extra qubits by CX before each original HMR. It keeps the original HMR outcomes, external classical IDs and phase payments. At 28558 it swaps the copies into clean q26, q22 and q24. Before using the triangular equations it must XOR D142,D143,D144 into the corresponding G wires, or achieve the same correction algebraically inside the decoder.

Seven temporary qubits suffice for u,v,w,a,b,c,d. The four remaining products XOR directly into T. Erase the seven temporaries in reverse dependency order by HMR and conditional Clifford phases for their two affine factors. M and H remain available. The five original temporary wires and two of the three newly cleared checkpoint lanes suffice for this portion. The decoder alone costs **11 unconditional CCX** and zero T rotations, against 19 baseline CCX. This leaves a budget of eight gates per shot for **all** correction predicates, their phase-clean erasure, and storage/routing overhead to break even at 36Q. A projection below 59,900 against all three baseline receipts requires that entire overhead to stay below approximately 7.3291 per shot at unchanged rotation count and margin.

Three extra persistent IDs would give **39Q**. With an eight-gate gross decrease, before correction costs, the arithmetic extrapolation is 64,605.82 (baseline static 59,924.14). This extrapolation is not a candidate score. The unchanged circuit promptly reuses q27, q23 and q26 and reaches full-width cuts within the retention interval. A 36Q design needs an explicit encoding or replacement for all three long-lived values and enough temporary space at the decode cut. The certified 36Q saving is zero. [Width evidence](../20261202_35q_audit/research.md)

### Exact residual report on Kaggle CPU

`checkpoints.py` observes G142/G143/G144 immediately before HMRs 3924/3925/3944. On the same symbolic feedback history it observes E142/E143 at PC 29241 and E144 at PC 29290, before those instructions. It reports inclusive raw-input ranges for which at least one tape differs and for which every tape differs, separately for each Di and for their joint OR. Each result gives its input count, SHA and input domain. The report describes any/every-tape disagreement and does not replace a wire-level realization of the residuals. [Verifier entry point](checkpoints.py)

Copy the pinned KMX, `checkpoints.py`, `care.py` and `ledger.py` into the notebook environment and run the full report there.

```sh
python -B checkpoints.py invsqrt_joint_m653125.kmx --output checkpoints.json
```

Only the four-input all-history run with `--sample 1 2 3 4` was executed for this verifier during this audit. Its any-tape and every-tape ranges are identical on that domain. The full-domain job, official verifier and Kaggle score were not run here. The earlier 33,554,432-assignment historical inverse proof is a different check, restricted to the inverse-window endpoints.

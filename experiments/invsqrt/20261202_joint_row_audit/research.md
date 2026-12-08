# Matched arithmetic audit of m653125

The fixed parent has SHA-256 `d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73`. All PCs count physical lines from zero and include the register declarations. Each range is half open. At fixed width, rotation list and precision margin, saving one expected Toffoli-equivalent (TE) per shot projects to 36 cost points. Existing full Gate B receipts for s0, s1 and s2 give 59924.134632, 59924.152428 and 59924.131965 respectively. Theoretical HMR averages can differ slightly from finite-salt measurements. [Parent](../../../artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx) · [s0 receipt](../../../artifacts/20261201_breakthrough/verify_joint_m653125/s0/verify_joint_m653125_empty.json) · [s1](../../../artifacts/20261201_breakthrough/verify_joint_m653125/s1/verify_joint_m653125_private-1.json) · [s2](../../../artifacts/20261201_breakthrough/verify_joint_m653125/s2/verify_joint_m653125_private-2.json)

## Window totals and attribution

| Requested label | Forward TE | Inverse TE | Pair | Inverse less forward |
|---|---:|---:|---:|---:|
| HO_1, measured here only for reconciliation | 40 | 45.375 | 85.375 | +5.375 |
| HO_2 | 10 | 9 | 19 | −1 |
| HO_2b_3 | 45 | 54.96875 | 99.96875 | +9.96875 |
| POST3 | 32 | 14.375 | 46.375 | −17.625 |
| DIV1, original PCs | 272 | 344.625 | 616.625 | +72.625 |
| DIV1, matched to PC 33023 | 272 | 301.125 | 573.125 | +29.125 |
| DIV2, original PCs | 154 | 183 | 337 | +29 |
| DIV2, 17 arithmetic pairs common to both original windows | 117 | 146.25 | 263.25 | +29.25 |

The literal windows can include different operations on their two sides. The HO2b3 increment and its inverse cost six apiece. The inverse spends 26.25 up to PC 23769 against the 39 forward terminal-preparation gates after PC 6479. It then spends another 22.71875 reconstructing a discarded control. These contributions give 26.25 − 39 + 22.71875 = **9.96875**. HO2 proper costs one less in reverse. The four POST3 forward rows cost 32. Their actual inverse adder bodies cost 3×10.25+8.875=39.625 (excess 7.625 before allocating surrounding selector work). The first three encountered in reverse map into the next named inverse window. [HO function and bit ledger](ho.md) · [DIV2 arithmetic and POST3 crossings](div2.md)

| DIV1 matched group | Forward PCs | Inverse PCs | F | I | I − F |
|---|---|---|---:|---:|---:|
| Final forward rows | [3691,5642) | [25806,29649) | 139 | 160.125 | +21.125 |
| Eight ripple-bound rows | [2568,3691) | [29649,31728) | 81 | 90 | +9 |
| Initial forward rows | [1791,2568) | [31728,33023) | 52 | 51 | −1 |
| Unpaired inverse-root work and affine boundary glue | — | [33023,33874) | — | 43.5 | — |

This gives **20.125 TE of matched excess outside the late interval**, and **63.625** in the originally proposed accounting. Of the latter, 43.5 is inverse-root charge. The first forward pass consists of 17 rows and the second of 18. In the second pass all inverse charged gates run unconditionally. The apparent +6 at its q25 row comes from six preparations for other rows. The fused q31/q25 first-pass transition alone costs 32.25 inverse against 6 forward. The seven-row carry-save computation already installed inside it costs 19. Repeating its historical saving would double count it. [Every DIV1 row, carry checkpoints and phase guards](div1.md) · [Exact clean wires at 195 cuts](boundaries.md)

## Five optimization targets

The ranking prioritizes a priced circuit or an explicit arithmetic interface. All prices below are changes relative to m653125. Each target gives the condition needed for the quoted saving. The order reflects maturity and width risk as well as potential size. They are alternatives for investigation. The budgets do not represent measured savings, and overlapping rows cannot be credited twice.

| Priority | Design and scope | Conditional saving per shot | 36Q projected reduction | Width and implementation |
|---|---|---:|---:|---|
| 1 | Replace the HO inverse comparator [23770,24221) by two six-product cones fitted to the reachable physical inputs, including extra data taps if needed. XOR their outputs into q22, erase each cone in reverse, and retain the original b291-controlled Z and NEG. | 22.71875 − 12 = **10.71875** for a successful 12-product fit | **385.875** | Five certified temporaries plus the result already exist. Medium emitter complexity, difficult synthesis. A successful fit directly gives a 36Q KMX. |
| 2 | Use four-slot inverse adders on the first 17 substantial DIV2 bodies. Park q35 at 12089, then recover it using the *four* now-clear slots including q35 at 20515. Restore its HMR sign using a guarded Z. | **11.75 − K** for a K-TE recovery. Two four-product cones would give **3.75** net. | **423 − 36K** (**135** at K=8) | Medium. q22/q27/q34 are existing carry slots. Parking releases q35 as the fourth. q35 becomes the output of the recovery, so three temporaries remain. Known recovery K=22 loses 369 cost. |
| 3 | Trade the three erased DIV1 observables for the triangular accumulator decoder. The mapped 19-product block [28558,29110) can use eleven products given the corrected three bits. | **8 − E**, where E prices transport, exceptional-input correction, and any extra decoder work | **288 − 36E** | High. Straight copies need 39Q. The unmodified late value trajectory can reach width 36, and the decoder schedule with seven temps has five original temporary slots. Both storage and signs need a new encoding. |
| 4 | Hold two more carries per late DIV1 row where possible. Keep alternate carries, erase their neighbors while parents are live, and on reverse unwind reconstruct the needed neighbor only on the enabled HMR branch. | **7 − E₂**, or **4 − E₁** with one extra slot | **252 − 36E₂**, or **144 − 36E₁** | Medium row logic, high allocation risk. Slots must survive from production through the matching erasure. q29 is an invalid zero lender at PC 29832 on the existing layout. |
| 5 | Fuse six disjoint pairs of the thirteen repeated full terminal rows into signed radix-4 updates, keeping the two quotient signs. Use the old source at the pair boundaries to price sign selection, multiple selection and erasures together. | **219 − (6P + E)**, where P is one all-in two-row round trip and E is shared preparation/cleanup. P=34.5 and E=0 would give **12**. | **7,884 − 216P − 36E** (**432** at the stated target) | Very high. Two digit slots already exist. A retained seven-bit multiple 3d has no demonstrated allocation alongside the full-width rows. 34.5 is a design threshold. |

For target 1, the full independent 15-bit comparator has degree 14 and needs at least 13 data products on each fixed transcript. Even free cleanup at that bound saves only 9.71875 TE. The proposed two-cone circuit uses reachable data and enforces each internal HMR sign through Clifford cleanup. It never treats a classical coin as the quantum control it erased. An alternative that transports the actual forward control must correct at least x=2 and price its lifetime across the phase stage. With a 12-TE comparator, a 30-TE claim for HO alone still needs 19.28125 TE from other operations. [Comparator formula, degree proof and C counterexample](ho.md)

For target 2, 17 bodies change from 162.75 to 151 with a fourth clean slot. Thus a 10-TE net win on this design needs a recovery of at most 1.75 TE. The three-slot pebble bound already attains the incumbent price on a representative full row. On the standard eight-coordinate support, even a 10-TE net win is excluded for this direct S4 parking design: a fixed four-dimensional affine cube has odd target parity. Its keys are 1 XOR span{3,5,8,16}, packed little-endian as q15…q21,q30. All sixteen are in the 191-key table. Every cubic or lower Boolean polynomial has even parity on that cube, so each data-correct branch needs at least three nonlinear gates. Thus K≥3 and the saving is at most 8.75 for that support. The extra physical taps in the proposed search change the bound. [191-key source](../../../artifacts/20261201_breakthrough/retire_probe_v1/retire_probe_specs.json) · [Pinned-stage recovery certificate](../20261202_35q_audit/q35_recovery_table.py)

The old 35Q retirement uses 22 CCX to recover q35. The extra physical output slot makes the proposed recovery grammar different, but no cheaper oracle is established here. The S4 adders' fresh measurement IDs must be allocated above every ID in the final parent and the oracle. [S4 prices, exact matching PCs and prior verification scope](div2.md)

For target 3, the forward erasures at PCs 3924/3925/3944 and the corresponding inverse phase coefficients differ at x=2 for the first, and x=2,3 for the second. These are all-history counterexamples. On the four checked inputs the third agrees. The eleven-product decoder wants the *inverse* coefficients. Satisfying that requirement and fitting the memory in 36Q are prerequisites for credit. [Equations for all eleven products and the erasures](div1.md)

For target 4 the established carry-node counts are (6,7,8,9,10,11,9,9) with (5,5,5,5,5,5,5,8) slots. For the proposed increased slot counts s, n−s omitted carries, if positive, can be chosen among early nonadjacent carries. Keep each one's predecessor, compute its successor and erase the omitted carry using its still-live parent. On the way back, after measuring the successor, its sign needs one conditional recomputation at probability 1/2. The temporary can reuse the freed successor slot. All eight increased-slot cases admit this placement. The resulting n+1+max(0,n−s)/2 per row includes the terminal product. The totals are 86 or 83 against 90. For a changed forward schedule the coefficients of the original measured carries must either be preserved or be jointly replaced. A second clear register at a row boundary alone has no such lifetime guarantee. [Late rows and slots](../20261202_invdiv_late/late_bounds.py) · [q29 collision](../20261202_tgate_carry/inverse.md)

For target 5, in the observed full-row frames write r′=2(r−σd)+f with σ the signed digit and f the incoming low bit. Two rows give r″=4r−2(2σ₀+σ₁)d+2f₀+f₁. Thus the pair selects a signed d or 3d and must emit the intermediate sign σ₁. Six current two-row trips cost 6×2×(8+10.25)=219. The threshold formula also charges precomputing 3d, the sign-comparison logic and all phase debts when they are part of P or E. A literal independent seven-bit reversible full row in the archived MAJ/UMA family costs 16 forward and another 16 in reverse, already above the measured 18.25 per pair of forward and inverse single rows. A direct swap to that adder loses. [Terminal recurrence and seven-input checks](../20261202_global_arch/actual_divider.md) · [MAJ/UMA row tariff](../20261202_global_arch/research.md)

## Kaggle CPU reproduction

The inspection, care-table and checkpoint scripts use Python 3.12 and the standard library. Keep the Python files from this directory together. Only the synthesis driver additionally imports `z3-solver`. On Kaggle, set `kmx` to the mounted m653125 file and run from the directory containing the scripts. The HO solver optionally includes q15 and q21 as physical input taps. Those qubits are restored after each affine basis change. Start a separate invocation with different available taps or cone lengths to explore other grammars.

```sh
python ledger.py "$kmx"
python verify_ho.py "$kmx" --full
python care.py "$kmx" --mode ho --extra-wires 15 21 --output ho-care.json --compare-c c-difference.json
python oracle.py "$kmx" ho-care.json --cones 6,6 --seconds 600 --output ho-candidate.kmx
python checkpoints.py "$kmx" --output div1-checkpoints.json
python care.py "$kmx" --mode q35 --extra-wires 12 14 --output q35-care.json
python oracle.py "$kmx" q35-care.json --cones 4,4 --seconds 600 --output q35-recovery.kmx
```

[The exporter](care.py) branches on actual HMRs and keeps the quantum coordinates on the same measurement history. [The solver](oracle.py) extracts a concrete network, emits Clifford-conjugated physical CCXs with private HMR cleanup and checks the emitted value map and each phase coefficient on every supplied care key. A matching HO solution writes a complete KMX. The q35 solution writes only a recovery fragment and still requires the S4 splice, q35 parking HMR and its sign correction. A timeout or failure of the bounded grammar gives no unrestricted lower bound. [Independent pinned-comparator check](verify_ho.py) · [DIV1 checkpoint comparison](checkpoints.py)

## Validation performed here

The static gate and clean-wire ledger covered 195 cuts and used 104 fixed input/tape witnesses to establish nonzero wires. All zero claims came from symbolic identities over arbitrary inputs and histories. The final ledger inspection took 0.056 seconds with 32,309,248 bytes peak RSS on the laptop. A spot replay of the physical comparator, a small all-history care-export check, a four-input all-history DIV1 checkpoint check, and an eight-assignment emitter check were also performed. Existing archived certificates are identified in the sector reports. No local solver, full-domain state scan or new official verification was run. No new score or runnable positive-saving candidate was obtained in this audit.

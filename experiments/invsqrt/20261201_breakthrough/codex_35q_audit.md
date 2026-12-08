**No verified 35Q circuit beats 59,937.65 from this audit. The standard one-carry Cuccaro route exceeds the budget, but the unrestricted 35Q question remains open.** I found three phase-correct wire retirements under budget individually, including a `q35` reconstruction that works on both sides of the phaser.

The existing `s2` receipt now records **PASS at 59,937.61214**. Across the three receipts, the strict break-even allowance is **+47.56953 to +47.56957 Toffoli-equivalents/shot**. I rechecked the protected KMX digest, imported no `kickmix`, and ran no official verifier. [Full audit and reproduction instructions](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_35q_audit/research.md)

### Exact liveness and cost ledger

The existing 140-leaf file was generated from `m565625`. I rebased exactly those leaves onto `m615625` in memory and retained its newer phaser. The expected cost delta is exactly zero.

Over **all 3,133,452 legal inputs and all HMR histories**, the rebased circuit reaches 36 live wires at **4,910 instruction cuts in 366 contiguous runs**. At every such cut, the live set is exactly `q0…q35`. At both 35-wire suffix peaks, it is `q0…q29, q31…q35`. Here a wire is live when its value varies with the input on a common measurement tape. The complete trace includes every cut. The companion table identifies each wire’s last write, last reset, and next use at representative peaks. [Exact cut profile](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261202_35q_audit/exact_liveness.json) · [Wire-by-wire provenance](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261202_35q_audit/wire_versions.tsv)

| Section | Peak | 36Q cuts / runs | Extra Toffoli-eq/shot for the checked construction |
|---|---:|---:|---|
| `01a_FwdNorm` | 36 | 59 / 1 | **+1**, complete |
| `01b_Uisqrt` | 36 | 12 / 2 | **+0**, complete with the parked `q30` encoding |
| `02_FwdDiv1` | 36 | 92 / 14 | **+9**, complete. The whole prefix through PC 6479 fits in 35Q for **+10** |
| `03_FwdDiv2` | 36 | 846 / 130 | **+44**, partial. One selector, three early rows, and a `q35` retirement covering twelve more rows. **15 runs remain** |
| `03b` | 36 | 68 / 3 | **+12**, complete |
| `03c` | 36 | 98 / 3 | **+5.5**, complete. Both tails compose into one 35Q slice for **+17.5** |
| `04_Phaser` | 36 | 396 / 19 | **+12**, partial. **12 runs remain** |
| `04b_postPhaser` | 36 | 200 / 4 | **+18,859**, complete truth-table construction. A competitive minimum is open |
| `05_InvDiv2` | 36 | 2,225 / 132 | **+24**, partial, including the `q35` retirement and one boundary row. **24 runs remain** |
| `06_InvDiv1` | 36 | 914 / 58 | **+11.5**, partial across 18 carry tails and five increment rows. **35 runs remain** |
| `07a_Inv_Uisqrt` | 35 | 0 / 0 | **+0**, complete |
| `07b_InvNorm` | 35 | 0 / 0 | **+0**, complete |

The selected edits sum to **+119** before `04b`, or **+18,978** with its explicit construction. Even then, **86 original full-width runs remain uncovered**. These are costs of concrete choices. Treating their sum as the minimum would give a false impossibility result.

### Route A — reducing carry scratch

**Fifteen forward-divider rows give the strongest lower bound.** Each costs eight CCXs in the parent using `q22,q27` as ping-pong carries. I implemented the one-clean-slot version at **14 CCXs per row**, preserving the original HMR outcomes and phase. At its Cuccaro intermediate state, the entry-to-intermediate affine-rank gain is eight and the intermediate-to-exit gain is six. A value-changing Toffoli can contribute at most one direction. This proves **+6 per row exactly** through that intermediate state. Even granting one arbitrary hidden bit there gives **at least +5 per row**, or **+75** across the fifteen rows. T gates cannot pay a missing Boolean value direction. Changing the quotient representation can bypass this bound. [Row implementation and rank certificates](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_35q_audit/forward_park.py)

For the first 17 inverse-divider rows, the actual three-to-two-slot increments are **+0.75, +1.25, +1.75, +1.75, then +2 on each of thirteen rows**, totaling **+31.5**. The often tempting **+50.21875** lower bound assumes every phase debt requires rematerializing its carry. Allowing the CCZ leaves already reduces that model’s figure to **+38.40625**. The checked in-place arithmetic does better still. [Inverse row prototypes](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_35q_audit/inverse_rows.py) · [Exact pebble-model comparison](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_35q_audit/pebble_cost.py)

### Route B — retiring live state

**`q35` is the same Boolean function at forward PC 9064 and inverse PC 20515.** Eight wires, `q15…q21,q30`, realize exactly 191 distinct input patterns at both cuts. I checked the recovery table over the entire legal domain and every HMR history, then implemented both recoveries in pure Python.

- **Forward `[7182,9065)` costs +24 CCXs.** Two clean slots suffice, including the result. This covers twelve of the expensive forward rows. [Forward prototype](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_35q_audit/forward_mirror.py)
- **Inverse `[12089,20516)` costs +22 CCXs.** Three clean slots suffice, including the result. This covers all seventeen early inverse rows and their intervening gaps. [Inverse prototype](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_35q_audit/park_q35.py)

Together those retirements cost **+46**, leaving only **+1.5695** for the rest of the circuit. Adding the checked **+10** prefix already brings that design to **+56**.

I also ruled out the two simplest permanent-deletion strategies. **Every one of the 36 literal wires** has a cut in `[2200,33800]` and a pair of legal inputs differing only on that wire. The three dormant band wires `q28,q32,q33` attain all eight codes with the other 33 wires identical. For numerical truncation, inputs `35416` and `59691` at PC 10538 differ only on `q35` and have identical incoming phase. Their target phases are **22,518,000,403,108,960 ticks** apart, against combined tolerance of **10,342,858,933 ticks**. A direct drop fails decisively. [Retirement and precision certificates](/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_35q_audit/collisions.py)

The defensible conclusion is **no win for the tested carry schedule, and genuine but insufficient savings from parking**. Proving that *every* 35Q implementation loses would require a lower bound that survives a change of arithmetic representation across section boundaries. The exact liveness trace and the checkpoint bounds do not establish that theorem.
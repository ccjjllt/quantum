# 05/06 guarded carry reuse on m653125

The accepted patch in `early.py` returns the pinned source byte for byte. The verified expected saving is zero. The source SHA-256 is `d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73`. All PCs count physical lines starting at zero. The search used the Python standard library and the existing bit-parallel semantics from `20261202_tgate_carry/semantics.py`.

## Reusing the product at PCs 29131 and 29535

The two CCXs both read the product of q19 and q22, in opposite operand order. Their respective targets are q24 and q23. The intervening circuit changes both controls. Bitplane evaluation proved the product at the two gates equal on **all 1,048,576 assignments** to the 20 quantum wires used by the intervening value operations, in each of **32 schedules**. The other wires are spectators. The five independent raw HMR labels affecting the schedule are b1929, b1930, b1934, b2140 and b2143. The only additional classical data guard is b2142, cleared before its first read. The calculation permits arbitrary entry values on q27 and q34.

On a single legal zero-coin tape the affine rank at each of PCs 29209, 29237, 29253, 29272, 29283 and 29296 is 37 for the 36 physical wires and the constant. Including the saved product raises each rank to 38. Thus a 36Q linear encoding cannot simultaneously recover the existing data and the saved product by affine maps at those cuts. The rank witness uses 9,769 legal input lanes. Alternative intermediate representations remain open.

## Carry signs paid in later rows

The script checks 46 private HMR coefficients on the first 17 row bodies of 05. The search considers the phase from the end of each source row through up to the next three rows. Its dictionary contains arbitrary combinations of NEG, Z and CZ across row boundaries and just before and after each physical CCX having no inline `if` in the selected row bodies. The cuts and source intervals are generated from the pinned text. A change in either wire or time creates a new column whenever its Boolean function changes. This includes arbitrary affine conjugations of individual Z or CZ gates at each cut.

Each measured predicate falls outside its pooled sign span on 9,769 legal input lanes. The script checks each target on both the zero tape and its own one-bit tape, verifies that the measurement was enabled and that data at every proposed phase cut agree on those tapes. The resulting pooled GF(2) ranks range from 817 through 1,327. Reordering the value computation, adding T or S payments, or exposing other cuts changes the dictionary.

## Four b1180 rows

| Physical span | Short-arm contribution | Long-arm contribution | Excess on an enabled long arm |
| --- | ---: | ---: | ---: |
| [21331,22127) | 17/4 | 37/8 | 3/4 |
| [22393,22862) | 7/2 | 15/4 | 1/2 |
| [23022,23361) | 11/4 | 3 | 1/2 |
| [23445,23663) | 2 | 9/4 | 1/2 |

Charges are expected Toffoli-like gates per shot. The two arms are complementary and each has probability 1/2. A three-T way to pay the top overflow matches the excess in the first row and costs more in the other three. For a terminal carry k = c XOR uv, the two top data bits obey y' = y XOR a XOR k. The eighth-turn overflow phase is 2(y+a-y'+k). Expand 2k into 2c + u + v − (u XOR v) + 4cuv modulo eight. The three odd-angle terms are u, v and their parity. The last sign can be paid by CZ on c and the Toffoli target before and after its update by uv. All 32 assignments of a,y,c,u,v check. This is a local terminal identity and tariff comparison. No corresponding KMX replacement enters the patch.

## Reproduction

Run from the InvSqrt worktree.

```sh
../../.venv/bin/python -B -u experiments/invsqrt/20261202_invdiv_late/early.py
```

The command exited zero. The study generated no candidate file and ran no official verifier, kickmix or leaderboard job.

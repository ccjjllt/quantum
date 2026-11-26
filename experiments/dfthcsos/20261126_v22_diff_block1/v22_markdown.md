# QCC | Shorter Chemistry Loaders | LB 33.25733

**Version 22.** Loader 2: 214 → 213 (special columns 5 and 13, and a zero column from four slots of batches 1 and 2). Loaders 3 and 4 were solved again for the new words at the same length; loader 3 needed new special columns (7 and 3). One pass 3,307 → 3,306 Toffolis, T 13,114 → 13,112. λ_eff = 46.914304 as before. Version 21 scored 33.25564.

**What this notebook does.** It takes maoxin123's newest chemistry (version 4: words and 15 angle loaders), replaces most of the
loaders with shorter ones of our own, gives new values to words that do not matter (dead words, see below), and continues
evgendvorkin's public refit of the weights:

| Loaders | Public (maoxin123) | Our previous version | This version | Saved per pass |
|---|---:|---:|---:|---:|
| batch 12 | 217 | 209 | **209** | 8 |
| batches 3, 9 and 10 | 217 each | 212 | **212** | 15 |
| batches 2, 4 and 6 | 217 each | 214 | **213** | 12 |
| batch 8 | 211 | 205 | **205** | 6 |
| batch 13 | 211 | 206 | **206** | 5 |
| batch 14 | 211 | 206 | **206** | 5 |
| one pass (15 loaders) | 3,357 | 3,307 | **3,306** | **51** |

The loaders run twice, so the chemistry T count drops from 13,214 to **13,112**. The weights give λ_eff = **46.914304**. The DQI is the
same file as in our version 12. The invsqrt is prvsiyan's variant `6b592145` of `bb676b95`: two neighbouring SWAPs change places,
the circuit is the same (the verifier draws its inputs from the file bytes, which moves the score by about 0.000006).

**Dead words (since version 18).** Each of the 91,425 words is a rotation angle. 2,400 of them rotate an orbital whose amplitude
is exactly zero, so they may have any value. A word is seen by two loaders (the one that loads it and the one that removes it), so the
loaders of a group must be solved one after the other. Now **2,255** words have new values (against maoxin123's). They help in three ways:

1. **Planted elements.** Each dead word gives four free bits in one bank. Block 1 may skip every direction of the space that is
   orthogonal to all banks, and the search works when that space contains elements of low rank. We plant them: `s ⊗ x1 + s' ⊗ x2`
   of rank two, or `s ⊗ x` of rank one, several with the same x1, x2 or x. The banks without dead words give linear equations, the
   others are satisfied by the free bits.
2. **A zero column in block 2.** Block 1 is chosen among the outputs that do not see two of the five slots. The dead words of these slots
   and the products of block 1 (which may feed the later outputs at no cost) make **one low column of all eight outputs of
   block 2 vanish** (third panel). Block 3 gets its zero column from the products of blocks 1 and 2 alone.
3. **The special columns.** A bank with a dead word in the column has four equations fewer. We choose the two columns with the most
   dead words, so the groups of banks are found in minutes.

**New in this version (one Toffoli per pass):**

- **Loader 2, 214 → 213.** Special columns 5 and 13 instead of 4 and 9, and the zero column of block 2 now comes from four slots of
  batches 1 and 2 (two groups of two): 256 dimensions instead of 258.
- **Loaders 3 and 4 (212 and 213), solved again because batches 2 and 3 changed.** With the old special columns (7 and 14) loader 3 found
  no planted elements at all (45 million subspaces tried) and ended at 255 dimensions. The choice of the two special columns also decides
  which columns are kept: with columns 7 and 3, column 14 returns to the kept part and 240 planted sets appear, so block 1 reaches 88 dimensions
  and the loader 254 again. Columns 0, 1 and 2 must stay kept, because bank 76 has only the addresses 0, 1 and 2.
- **Group-start loaders 1 and 5** were rebuilt for the new words (240 Toffolis each, as before).

**From versions 19 to 21:**

- **Loader 12, 210 → 209.** Two corrections instead of three in *both* special columns. The columns 6 and 8 have 62 dead words, and one bank needs
  only 5 of 22 equations, so the search is possible (188 and 194 bits more equations than unknowns): three lists of groups of 15 banks with fixed
  strong banks, a matching odd bank, and the last two groups (47 and 39 bits), 50 minutes and 80 minutes of GPU time.
- **Loader 10, 213 → 212.** A new division of the dead words: block 2 gets three slots (two groups, one of them with two slots) instead of two, block 1 gets
  none. Block 1 then needs 90 dimensions, but block 2 can hold four rank-two elements next to its zero column (81 instead of 83): 254 instead of 256.
- **Loaders 13 and 14 (206 each, solved again because batch 12 changed).** The same idea with three and four slots: 78 + 81 + 83 = 242 dimensions, found in
  minutes; loader 14 no longer needs the long search of version 20.
- **Loader 12, 212 → 210.** Batch 11 is loaded by a group-start loader that does not need its dead words, so loader 12 uses the dead words of
  batches 11 and 12 together (435). Block 1 gets a *partial* zero column (four rank-one elements on the same x) and two rank-two
  elements, 88 → 86 dimensions. Block 2 keeps its zero column and gets four rank-two elements on top, 83 → 81 (left panel of row four).
- **Loader 13, 207 → 206.** Two rank-two elements in block 2, next to its zero column.
- **Loader 2, 215 → 214.** The 123 dead words of batches 1 and 2 are used for block 1 only (four rank-two elements). Block 2 has no zero column; six
  rank-two elements are made by the products of block 1 alone.
- **Loader 8, 206 → 205.** Two corrections per special column instead of three. The columns 4 and 11 have 28 dead words each.
- **Loader 14, 207 → 206.** Two corrections in column 6 and three in column 9. With two corrections the five groups of banks have 192
  bits more equations than unknowns, against about 130 with three. The search needs 2,901 consistent groups of 15 banks (one hour of GPU
  time), three disjoint ones that leave a matching odd bank, and then the last two groups (44 and 40 bits; another hour).

**How we know what to plant.** With m outputs, g other elements and planted elements, the expected number of useful products is about
`P · 2^(m − 2g) · f`, where P counts the planes of low functions (11.2 million without, 2.8 million with a zero column), and f is a
product of one factor per planted family: `1/4 + 3/4 · 2^-k` for k rank-one elements on one x, `1/16 + 9/16 · 2^-k + 6/16 · 4^-k` for k
rank-two elements on one pair. In all our runs the GPU search succeeds above about ten and fails below. Two more rules: the rank-two
elements on one pair must use 2k independent outputs (so k ≤ 4 for eight outputs), otherwise the remaining rank-one tensors cannot span what is
left; and dropping one whole product in exchange for two rank-one products costs nothing, because the rank-one products are needed for the special columns anyway.

**The loaders at the start of a group** (batches 1, 5, 7 and 11) had to change too, because they see the changed words. They load 30 independent
outputs and need 143 bank functions, more than 82 ancillas can hold. maoxin123's circuits slide through them; we rebuilt the method
from scratch: find the 96 products (beam search), choose a relation that saves one function, order the products, build the first 80
functions with single Toffolis (26 quadratic ones, then 54 that must hit a given 89-dimensional space; a search over a few billion
candidates), and then compute two functions per product while measuring away two that nothing later needs. They still cost 240
Toffolis and 128 qubits, as before.

**What a loader is.** It XORs 35 bits into the word registers, for 1,219 addresses. An address is a *bank* (7 bits, 77
banks) and a *low* part (4 bits, 16 columns). As in maoxin123's loaders, 82 ancillas hold all bank functions, all low
functions and some mixed ones. After that, every Toffoli adds one product `u · v` to a chosen set of outputs (its *mask* c).
On 14 of the 16 low columns, `u = α(bank) + q1(low)` and `v = β(bank) + q2(low)`, so the product contributes
`c ⊗ (α(bank) · q2 + β(bank) · q1)`, which covers two dimensions, `c ⊗ q1` and `c ⊗ q2`. The number of products is therefore half
the number of dimensions that all 76 banks together need. The two special columns cost a few more (see the last panel).

Earlier versions of this notebook explain how a bank may belong to the XOR of three groups, and how one bank function can be replaced
half way through a loader (no loader needs that any more).

**Checks.** The next cells rebuild every file from the public inputs. The new loaders are stored as their products or as a short
program (5 to 20 KB each); the notebook emits the circuits, runs all 15 loaders one after the other on all 1,219 addresses,
checks that every one undoes itself and that only dead words change, and runs the unmodified official verifiers on every file.

The method was found by our own analysis of the public circuits. maoxin123's layout (feature cache, 4-bit low split, special
columns, measured uncomputation) is unchanged, and it is what makes this possible.
**I found no verified saving below 3,304 Toffolis/pass.** The proposed lo=3 shortcut fails for all 384 single-product deletions if the decoder schedule, surviving output masks, and surviving low profiles modulo \(\langle x_0,x_1\rangle\) stay fixed. That check allows both free mixed controls and refits the high factors. A broader redesign using the same 144 cache truth tables remains open.

The closest concrete result is **a 212-Toffoli, 128-qubit KMX for `k=2`**. I built it in memory and checked both directions. It has zero phase debt and cleans its workspace, but misses the frozen words at **52 of 1,219 addresses**. All 52 are on two low-address columns. This gives a substantially smaller exact synthesis problem than searching a whole loader.

I used native macOS `kickmix` and confirmed that all 15 shipped KMBs and the NPZ are byte-identical to the V91 archive used by the audit. The NPZ SHA-256 is `ebad371037aba2ff68f2e3fecd5319feb4ae8e3cb1b379685c46bf6fdb5c2961`. No files were changed and no new official verification was run. [V91 audit](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_v91_fixed_words/audit_v91.py:64>)

## A. What the four unchanged lo=3 decoders can do

Each of `k=1,5,7,11` contains **143 pure bank caches, one pure low cache \(x_0x_1x_2\), and 96 word products**. XORing incoming bits 5 and 6 in each lane gives \(x_0x_1,x_0x_2,x_1x_2,x_3x_0,x_3x_1\) on both traversals. All 192 incumbent product controls have a bank-independent centered low profile.

| Actual KMB diagnostic | k1 | k5 | k7 | k11 |
|---|---:|---:|---:|---:|
| Rank of constant, eight bank bits and 143 bank caches on 153 occupied banks | 152 | 152 | 152 | 152 |
| Weight of the unique bank parity constraint | 74 | 74 | 80 | 82 |
| Original product truths independent modulo inputs and all caches | 96 | 96 | 96 | 96 |
| Smallest number of product output masks XORing to zero | 6 | 5 | 7 | 6 |
| One-product deletions passing the scheduled projected test | **0/96** | **0/96** | **0/96** | **0/96** |

Every bank parity constraint includes the partial bank. Thus the full dictionary can express **any high function on the 152 complete banks**. Its value on bank 152 is then forced. There is also a separate scheduling constraint because the circuit streams those caches through 128 qubits.

For the scheduled test, I traced the available affine high functions at each word CCX, projected the low profiles modulo \(x_0,x_1\), and retained the surviving output masks. For each bank-basis direction I tested whether its required low-by-output contribution lay in the span of the surviving dyads available to carry it. Prefix constraints rejected deletions **27–95** in every loader. Suffix constraints rejected **0–26** as well. This explains why the previously reported leave-one-out rank of 150 passes every deletion when all caches are granted simultaneously.

I also checked a broader local replacement model. On even banks, each allowed product contributes at most two bank vectors after double-centering. The 192 original low-by-output dyads are independent. For **every subset of up to seven products**, its \(2r\) bank vectors are independent even after restricting to 64 nonreference even banks. I checked this by enumerating all 3,899,089 labeled sums on up to three product indices and testing all 269,078,760 four-index sums for collisions, per loader. Quotienting out the untouched dyads therefore leaves rank \(2r\), above the \(2r-2\) capacity of the replacements. This allows the untouched high factors to be refit and the new masks and low pairs to change.

**Practical consequence:** skip every lo=3 two-to-one through seven-to-six neighborhood in this model. For a global 95-product search, the new low-by-output dyads must also leave the original 192-dimensional span on at least one parity. Enumerating the two-dimensional low planes inside that span and checking the residual bank ranks excluded a 95-product cover there in all four slots. A swap that introduces a genuinely new mixed cache can change these bounds.

## B. Results across all 15 files

| Slots | Caches + products | Toffolis/pass per slot |
|---|---:|---:|
| `0` | 147 + 98 | 245 |
| `1,5,7,11` | 144 + 96 | 240 |
| `2,6` | 82 + 131 | 213 |
| `3,4,9,10` | 82 + 130 | 212 |
| `8,14` | 82 + 123 | 205 |
| `12` | 82 + 127 | 209 |
| `13` | 82 + 124 | 206 |

Three screens bear directly on the four-hour budget.

- **Affine peepholes.** None of the 3,304 CCX values is an affine function of the live wires immediately before its gate on the stacked forward and reverse inputs. Within each loader, all its CCX truth columns are independent modulo the initial public-wire columns and the constant. A CNOT basis change alone cannot delete one while reproducing the other original columns.
- **Small word-product substitutions.** `k=0` has no output-mask dependency of weight at most five. Across all ten H8 slots, the regular-column rank and special-column membership checks excluded every two-to-one through **six-to-five** replacement with the static dictionary and the outside product contributions fixed. The six-product screen included 427 cases with bank flattening rank 9, regular output-mask rank 3, and full mask rank 4. Five replacements cannot supply that fourth output direction and still cover the regular tensor. These bounds do not cover jointly changing the mixed dictionary and many product controls.
- **H8 terminal deletion.** Of 16 terminals, **six** can be replaced by direct affine readout on *every regular address, including the three tail addresses*, with the other product truths unchanged. Their zero-based **word-product** indices are `k2:130`, `k3:129`, `k6:130`, `k9:129`, `k10:129`, and `k13:123`. The other ten leave a regular-address rank deficit of one. I would spend the CPU budget on the six that pass.

**Batch 14 has 285 geometrically dead words** across 251 addresses, with lane counts `57,60,65,38,65`. The official verifier reconstructs the words from the circuits and evaluates those recovered words. It does not require equality to the optional NPZ `angle_words` entry. In exact arithmetic a rotation acting on two zero amplitudes leaves the vector and its derived metrics unchanged. In the official float64 reconstruction, changing all 285 words by 17 modulo 128 gave \(\max|\Delta U|=1.41\times10^{-16}\). I did not establish bit-identical `error_1`, `error_2`, or `lambda_eff` for that edit. All 285 stay frozen for this task. [Official word recovery and evaluation](</Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/verify.py:584>) · [Official vector reconstruction](</Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers/dfthcsos/scoreinfra/dfthc_math.py:104>)

## C. Exact solver and KMX recipe for the `k=2` residual

**Start with product 130 of `angle_k_2.kmb`.** Its physical output mask is `0x12204be18`. Number the dictionary columns from zero in this order:

```text
[1, x0, ..., x10, five incoming lane invariants, 82 cache CCX values in gate order]
```

Delete product 130 and XOR the affine function selected by **`0x11552dcd6c2cf66dfbcda2e41`** into that output mask. I emitted this construction. It gives **212 CCXs**, is exact at all **1,067 regular addresses**, and misses 27 banks on low column 5 and 25 on low column 13. On every failing address the discrepancy is exactly `0x12204be18`. The first five failing addresses are `5,13,21,37,45`. This is a reproducible starting circuit for the solver.

**Solve the two special columns independently.** Keep the 68 high caches, six low caches, all 130 surviving product masks, and all regular factor values. On each special column \(s\), keep three of its four selector caches and replace the fourth by \([l=s]h_b\), with one unknown bit \(h_b\) per complete bank. I checked that the existing high dictionary represents every 76-bit choice of \(h\), and the existing low dictionary represents each required indicator. The partial bank has no address on either special column. Each replacement therefore costs exactly one cache CCX and requires no high-decoder search.

For each bank, let \(p_b=(1,r_{b1},r_{b2},r_{b3},h_b)\), where the three \(r\)'s are the retained selectors. Extract \(U_{jb},V_{jb}\) from each surviving control pair with the old special-selector terms cleared. Let \(R_b\) be the frozen output residual after evaluating those base controls and the base direct readout. Solve over GF(2):

\[
R_b = Dp_b \;\oplus\!
\bigoplus_{j=0}^{129} m_j
\left[
 U_{jb}(\beta_j\!\cdot p_b)
 \oplus V_{jb}(\alpha_j\!\cdot p_b)
 \oplus(\alpha_j\!\cdot p_b)(\beta_j\!\cdot p_b)
\right].
\]

Here \(\alpha_j,\beta_j\) are five-bit control-shift coefficients. \(D\) gives direct readout into the 30 mutable word coordinates. This equation is exact for the stated two-cache-swap model.

1. **Use one worker per choice of outgoing selector.** For each column there are four choices. With the constant omitted, \(p_b\) has only 16 possible patterns. Precompute both pattern choices for each bank.
2. **Prune with binary elimination.** Give each pattern a provisional output intercept \(K_p\). Once two banks have the same pattern, XOR their equations. Both \(K_p\) and the quadratic term cancel, giving linear constraints on the 1,300 shared shift bits. Reject a branch as soon as the augmented rank increases. Equivalently, encode the two choices per bank in an XOR-aware SAT solver. As a diagnostic, setting selector bit 1 to its old value XOR the raw terminal residual passed the independent class checks on both k2 columns, but the shared system had coefficient rank **1,300** and augmented rank **1,301** on each. The shared check matters.
3. **Enforce the intercepts before accepting.** For an assignment surviving elimination, require \(K_p=Dp\oplus\bigoplus_jm_j(\alpha_j\cdot p)(\beta_j\cdot p)\) on every used pattern. Preserve the linear nullspace if the shifts are underdetermined. A solution on both columns supplies all new cache and product controls. A four-hour cutoff gives a bounded experiment; I have no witness or measured runtime establishing that it finds a reduction.

**The emission step is verified at incumbent cost.** I independently rebuilt all ten H8 loaders as in-memory KMX with the following recipe. All ten reproduced their original CCX counts at 128 qubits and passed the audit evaluator on every address in both directions, including symbolic HMR phase repayment.

- CNOT bit 5 into bit 6 of each lane to expose five stable invariant wires. Build the 82 caches into `q46..q127`. Materialize each control pair by reversible XOR row operations on the stable wires, apply one CCX, and undo the row operations.
- For a product with several output destinations, choose a mutable destination as pivot. CNOT the pivot into the other destinations, apply the single CCX to the pivot, and undo those CNOTs. Apply the solved direct affine readout.
- Erase caches in reverse order. For each cache, HMR its wire, reconstruct its two parent parities on earlier stable wires, apply `CZ` guarded by that HMR result, and undo the parity construction. Restore the lane encoding. This uses no extra scratch qubit.

For a successful witness, copy the pinned NPZ byte-for-byte, audit the complete candidate family, then run the unmodified official verifier with its default shots:

```sh
../../.venv/bin/python -B experiments/dfthcsos/20261201_v91_fixed_words/audit_v91.py \
  ../../submissions/20261201_public_elias_3340/notebook_output/submission.zip \
  --candidate "$candidate_dir"

../../.venv/bin/python -B ../../data/competition/verifiers/dfthcsos/verify.py \
  "$candidate_dir"
```

At the supplied \(\lambda_{\rm eff}\) and \(Q_{\rm total}=405\), a successful one-gate saving gives \(T_{\rm total}=13{,}106\) and score **248,998,180.52**, a reduction of **37,997.59** using the unrounded inputs. The remaining condition is solving both 76-bank special columns. The 212-CCX near miss does not earn that score.
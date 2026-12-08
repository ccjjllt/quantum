# Shared-scalar field multiplication for DQI

1 December 2026. The reference is the 900-qubit circuit with SHA-256
`3fb3bafb43fe78f55c2d3f8b8ca996dd20738f177992cef3fca227b481ffcc0f`.
All bilinear-product counts are in CCXs. The constructions use binary linear pre- and post-processing. All ranks and identities use exact binary arithmetic.

## Result for the competition circuit

Seven independent GF(4096) words with one common scalar take 285 CCXs. For any \(k\ge1\) the constructed gate count is
\[
U_{12}(k)=285\lfloor k/7\rfloor+42(k\bmod 7)
         =42k-9\lfloor k/7\rfloor .
\]
The limiting rate for complete groups is \(285/7=40.7142857\) CCXs per word. The saving per complete group is \(3.0612\%\). Bit zero is the constant polynomial coefficient. Word \(j\) begins at bit \(12j\) of the right and output masks. A row \((a,b,c)\) adds the output vector \(c\) when the two input parities evaluate to one. The concrete field modulus is `0x1053`. [Generator](fourier.py) · [285 exact triples](../../../artifacts/shared_scalar_rank/gf12_k7_fourier_masks.json)

| Words on one unchanged scalar | Old CCXs | New CCXs | Saved |
| ---: | ---: | ---: | ---: |
| 7 | 294 | 285 | 9 |
| 12 | 504 | 495 | 9 |
| 17 | 714 | 696 | 18 |
| 27 | 1,134 | 1,107 | 27 |
| 31 | 1,302 | 1,266 | 36 |
| 32 | 1,344 | 1,308 | 36 |
| 33 | 1,386 | 1,350 | 36 |
| 34 | 1,428 | 1,392 | 36 |
| 35 | 1,470 | 1,425 | 45 |

The counts in this table apply to the specified mathematical map. In the actual pinned binary, two disjoint windows admit the following unconditional replacements. The operation indices are zero-based and the end is exclusive.

| KMB operation interval | Old → new CCX | Old → new CX | X | Extra qubits |
| --- | ---: | ---: | ---: | ---: |
| [97,596,053, 97,641,069) | 714 → 696 | 44,189 → 314,775 | 113 | 0 |
| [105,070,471, 105,128,533) | 714 → 696 | 57,237 → 347,931 | 111 | 0 |

The read-back from the hashed archive confirms the conditional stack is empty. The linear parts of the input parities have ranks 12 and 204, jointly 216. The output direction space has rank 204. In each of the 17 lanes, normalizing the twelve slices by the inverse of the first produces the same twelve scalar coefficients in a common degree-12 field representation with modulus `0x19b1`. The generator embeds this field in the DQI basis. At the first and second sites, respectively, 360 and 370 original right control parities have an affine constant. Twelve linear updates per site account for these terms. The original X/CX skeleton carries the resulting directions to the window exit. [Physical generator and certificate](physical_sites.py)

For each site, Python compared all \(12\cdot204=2,448\) quadratic coefficients as full 900-bit physical vectors, checked that the output directions preserve every input parity, and checked the physical CNOT conjugations. Native Kickmix compared the two literal gate streams at 256 random 900-bit inputs per site, including arbitrary initial accumulator values. All output wires and signs agreed. These two substitutions save 36 CCXs per shot with 561,280 additional CX gates in this emitter. Relative to the supplied 316,111 mean this is about 0.0114%. The proof and native comparison cover these two local windows. No full official decoder validation or Kaggle score was obtained. The compressed literal KMX files were read back with native Kickmix. [First replacement window](../../../artifacts/shared_scalar_rank/site_1_696.kmx.gz) · [Second replacement window](../../../artifacts/shared_scalar_rank/site_2_696.kmx.gz)

The archived census reports 147 large rounds with 128,438 CCXs and 361 rounds with exactly 99 CCXs. I checked the actual 27- and 35-product example tensors. Each individual chunk is field multiplication up to invertible linear maps. In each round the left coordinate spaces are all different; every two have 24-dimensional union, which is also the dimension of the union of all of them. There are no repeated right spaces and no left/right space matches. This rules out rebatching those chunks using one common scalar, even after exchanging the operands of selected chunks. The extracted 99-gate exemplar does have a degree-24 field multiplication as its bilinear part. Field recognition normalizes by an invertible slice and checks commutation with a generator having degree-\(m\) irreducible minimal polynomial. The centralizer of that generator consists of its field polynomials. [Exact recognizer](recognize.py) · [Extracted masks](../../../artifacts/giant_tensor_20261201/compact_tensors.json) · [Circuit census](../../../artifacts/anatomy_20261201/dqi_3fb3bafb_anatomy.json)

The separate operand-fingerprint scan suggested 72 groups of two and two groups of 17. It used chunking and 128-bit fingerprints. The 36-gate figure above comes from re-extracting those two larger windows exactly. A 24-dimensional pencil or a common 12-dimensional operand *span* alone does not verify that all words use the same field coordinates. If two fixed independent scalars have verified group sizes \(k_1,k_2\), separate blocks save \(9(\lfloor k_1/7\rfloor+\lfloor k_2/7\rfloor)\). A family of distinct linear combinations of the two scalars requires its own tensor decomposition. [Shared-scalar scan](../../../artifacts/shared_scalar_audit_20261201/shared_scalar_audit.json)

## Fourier construction

Use \(K=\mathbb F_{16}=\mathbb F_2[u]/(u^4+u+1)\), primitive \(\zeta=u\), and exponents modulo 15. Choose
\[
X=(0,1,2,3,10,12,13),\qquad
D=(8,9,10,7,12,13,0),\qquad
c=(3,3,3,2,1,0,1).
\]
In the list of 28 sums \(X_j+2^h\), \(0\le h<4\), the exponent \(D_i\) occurs exactly once, as \(X_i+2^{c_i}\). For \(0\le t<15\) form
\[
p_t=\operatorname{Tr}_{K/\mathbb F_2}(a\zeta^t),\qquad
v_t=\sum_j\zeta^{tX_j}b_j^{2^{c_j}},\qquad y_t=p_t v_t .
\]
The \(p_t\) are input parities of the shared word, and each of the four binary coordinates of \(v_t\) is a parity on the batch. The complete product layer therefore costs 60 CCXs. In characteristic two, \(15=1\). Fourier orthogonality gives
\[
\sum_t \zeta^{-tD_j}y_t = (a b_j)^{2^{c_j}} .
\]
Applying the inverse Frobenius gives \(a b_j\). Every transform outside the 60 products is binary linear. Thus \(R_4(7)\le60<7R_4(1)=63\). This proves strict shared-scalar subadditivity. [GF(16) triples](../../../artifacts/shared_scalar_rank/gf4_k7_fourier_masks.json)

For the lift to 12 bits, write GF(4096) as degree six over GF(4). Each operand has polynomial degree at most five. Its unreduced product has degree at most ten. Evaluate at the four finite GF(4) points, infinity (the leading coefficient), and three distinct conjugate pairs in GF(16) of degree two over GF(4). Evaluation is injective on the product polynomials. A polynomial in the kernel has leading coefficient zero, hence degree at most nine, and is divisible by four distinct linear factors and three distinct irreducible quadratics, of total degree ten. Interpolation and reduction to `0x1053` are therefore linear. The resulting reusable inequality is
\[
R_{12}(k)\le 5(3k)+3R_4(k).
\]
At seven targets it gives \(105+180=285\). This same mixed-degree formula would give 81 for two targets if \(R_4(2)=17\), and 120 for three if \(R_4(3)=25\). These two figures are conditional search targets.

For GF(64), the generator lists 25 input frequencies and 25 private output frequencies modulo 63. Among the sums \(X_j+2^h\), \(0\le h<6\), one frequency never occurs. Its zero Fourier coefficient determines the final time sample from the first 62. Sixty-two bit-by-six-bit products cost 372 CCXs. All 900 ordered input basis pairs passed. Since the binary [14,6] maximum distance is five and a single product requires distance six, the usual 15-term cubic-over-GF(4) multiplier is optimal. Thus \(R_6(25)\le372<375\). A quadratic lift to GF(4096) at this batch size would cost 1,116 CCXs. [Generator](fourier64.py) · [372 exact triples](../../../artifacts/shared_scalar_rank/gf6_k25_fourier_masks.json) · [Binary code bound](https://www.codetables.de/BKLC/BKLC.php?q=2&k=6&n=14)

## Lower bounds, including the exact GF(8) cases

Write \(n=mk,\ q=2^m,\ A_a=I_k\otimes M_a\), and \(h_t\) for the number of terms carrying nonzero left mask \(t\). Every nonzero \(a\) has active width \(w_a=\sum_{t:t\cdot a=1}h_t\ge n\). The code of left evaluations has dimension \(m\) and distance at least \(n\). Double counting gives \(\lceil 2(q-1)n/q\rceil\); the binary Griesmer bound gives \(\sum_{i=0}^{m-1}\lceil n/2^i\rceil\). Both are necessary. For example Griesmer alone already excludes 16 for \(m=3,k=3\). [Griesmer](https://doi.org/10.1147/rd.45.0532)

The inverse slices impose an additional constraint. Stack the active output columns in \(G_a\) and active right rows in \(B_a\). A solution requires \(G_aB_a=A_a\). Then
\[
E_a=I_{w_a}+B_a A_{a^{-1}} G_a
\]
is a projection of rank \(d_a=w_a-n\). For three distinct nonzero \(a,b,c\) with \(a^{-1}+b^{-1}+c^{-1}=0\), let \(J\) be all term indices active on all three. On their common principal submatrix,
\[
E_a[J,J]+E_b[J,J]+E_c[J,J]=I_{|J|}.
\]
The nonlinear-looking inverse terms cancel by field-linearity in \(a^{-1}\). Consequently \(\sum_{t:\ t\cdot a=t\cdot b=t\cdot c=1}h_t \le d_a+d_b+d_c\). This argument applies to arbitrary binary right masks spanning multiple words and arbitrary output masks.

For \(m\ge3\) choose an independent inverse-zero triple, for instance \(1,b,b/(1+b)\) with \(b\notin\{0,1\}\) and \(b^2+b+1\ne0\). Sum the inequality over all nonzero multiplicative translates. Every term is active on exactly \(q/8\) common intersections, since the three scalar coordinates are independent. The right hand sum is \(3\sum_{a\ne0}d_a=3(qR/2-(q-1)n)\). It follows that
\[
 R_m(k)\ \ge\ \left\lceil\frac{24(q-1)mk}{11q}\right\rceil .
\]
For GF(8) this gives \(\lceil63k/11\rceil\). For GF(64), restricting the scalar to each of the nine GF(8) lines gives a sharper bound at \(k=2\). Each restriction acts on four GF(8) targets and needs at least 24 terms. Each binary covector vanishes identically on exactly one of the nine lines. Thus \(8R\ge9\cdot24\), or \(R\ge27\). The same line-counting argument for all proper subfields is used in the per-batch table. [Integer bounds and upper witnesses](bounds.py)

For the finite exclusions, enumerate nonnegative integer \(d_a\) with total \(qR/2-(q-1)n\). The parity of \(w_a\) is a linear functional of \(a\). For each tag the incidence counts determine its candidate multiplicity by the identity
\[
(q/4)h_t=\sum_{a:t\cdot a=1}(n+d_a)-(q/4)R.
\]
Discard nonintegral or negative multiplicities, then apply all inverse-triple inequalities. The following are **counts of integral multiplicity vectors** before and after that last step. Zero survivors certifies impossibility even though these constraints are only necessary. [Enumeration](small_bounds.py)

| \(m,k\) | Ranks checked | Integral profiles | Surviving profiles |
| --- | --- | --- | --- |
| 3, 2 | 11 | 7 | 0 |
| 3, 3 | 16, 17 | 0, 49 | 0, 0 |
| 3, 4 | 21, 22, 23 | 1, 35, 406 | 0, 0, 0 |
| 4, 1 | 8 | 15 | 0 |
| 4, 2 | 15, 16 | 1, 240 | 0, 0 |
| 4, 3 | 23, 24 | 15, 2,760 | 0, 0 |

For a single GF(8) product in basis \(1,x,x^2\), use the three diagonal products \(a_i b_i\) and the three products \((a_i+a_j)(b_i+b_j)\). Reducing their outputs modulo \(x^3+x+1\) gives six terms. Independent copies attain 12, 18, and 24. The GF(16) single upper is nine by two Karatsuba levels. The GF(64) pair upper is 30. The currently established intervals in this study are [17,18] and [25,27] for the two GF(16) batches and [27,30] for the GF(64) pair.

A direct sum in the sense of Strassen gives the copies independent **left** variables as well. This problem identifies them by restricting all left arguments to one scalar. The GF(16) and GF(64) witnesses settle the strict inequality for this restriction at the indicated sizes. For degree 12, comparing to seven *optimal* single multipliers also requires enough information about the optimal single rank. [Shitov, Counterexamples to Strassen’s direct sum conjecture](https://arxiv.org/abs/1712.08660)

## Single products and broader gate models

The verified single-product ranges here are \(34\le R_{12}(1)\le42\) and \(72\le R_{24}(1)\le99\). The respective lower bounds follow from the maximum distances of binary codes with parameters [33,12] and [71,24]. For \(k=2\) at degree 12 the [57,12] code bound gives \(R_{12}(2)\ge58\). A shorter code could be padded with zero coordinates, so each length exclusion covers all shorter lengths too. [33,12](https://www.codetables.de/BKLC/BKLC.php?q=2&k=12&n=33) · [71,24](https://www.codetables.de/BKLC/BKLC.php?q=2&k=24&n=71) · [57,12](https://www.codetables.de/BKLC/BKLC.php?q=2&k=12&n=57)

The two explicit generators checked 144 and 576 ordered basis pairs. Degree 24 uses 11 evaluations over GF(16) and two Karatsuba levels per evaluation, in the independent polynomial basis `0x100001b`. Degree 12 has the symmetric upper bound 42 in Table 2 of Ballet et al., with 39 in the preceding degree-11 entry. The published table gives upper bounds. A finite search over the supplied projective-line and elliptic interpolation cost menus yielded minima 42 and 99. A distinct search exhausted all three-orbit rank-39 candidates of the form given by the order-13 simultaneous-scaling action in the script, allowing asymmetric input forms. It checked 1,289,925 representatives with zero solutions. This leaves general ranks 39–41 and sub-99 formulas unresolved. [Single generators](single_product.py) · [Restricted searches and price menu](single_search.py) · [Ballet et al., v2, Table 2](https://arxiv.org/pdf/1906.07456) · [Cenk and Özbudak](https://doi.org/10.1016/j.jco.2009.11.002)

For a mixed parity product \((u(a)+v(B))(u'(a)+v'(B))\), the cross tensor is \(u\otimes v'+u'\otimes v\). In a clean single product layer the sums of all output-weighted \(u\wedge u'\) and \(v\wedge v'\) must separately vanish. Square terms are linear on bits and may be corrected by CNOTs. This yields a finite quadratic search with a necessary bound of \(\lceil R_{\rm sep}/2\rceil\); feeding nonlinear outputs back into later gates defines a broader model. Equality in the separated small-field results does not decide mixed-gate optimality.

The pinned D16 pair supplies an actual mixed example. Its 70-term stage has the desired cross products plus a payload-only determinant defect. The 84-term companion inserts the matching defect. Re-running the archived field-1 check verified 1,792 GF(4) truth-table cases, 288 GF(4096) ordered mixed basis pairs, and transport of all 14 corrections across the intervening circuit. Synthesizing this stage’s defect alone after the 70 products requires at least 22 more parity products by the contraction-rank bound. Paired cancellation has a different input/output contract from a clean independent 70-CCX multiplier. [Proof and cost](../frontier_algebra_20261201/README.md) · [Archive checker](../frontier_algebra_20261201/check_d16.py)

## Exact completion problem for Colab T4

For a fixed ordered list of \(R\) left masks, search the \(Rn\) binary coefficients of \(\beta\). For basis bits \(i,j\) form
\[
H_{(i,j),r}=\alpha_{r,i}\beta_{r,j},\qquad
Y_{(i,j),:}=(I_k\otimes M_{2^i})e_j
\]
with each expected output written as a row. One GF(2) elimination solves \(H\Gamma=Y\) for all \(n\) output coordinates simultaneously. A zero residual gives exact masks and is independently checked on all basis pairs. Full search enumerates the non-excluded histograms and right masks; the supplied population search only samples. A SAT alternative introduces \(u_{rjl}\leftrightarrow\beta_{rj}\wedge\gamma_{rl}\) and asserts the XOR of \(u_{rjl}\) over \(r\) with \(\alpha_{ri}=1\) equals \(Y_{(i,j),l}\).

* GF(16), two words, rank 17: all 15 nonzero masks once, plus a second copy of 12 and 13, in the `0x13` basis. There are 136 searched bits and a \(32\times17\) completion matrix. All 18,510 integral profiles reduce to 15 survivors under the inverse-triple cuts; the 15 are scalar translates of the supplied profile.
* GF(16), three words, rank 25: try the supplied surviving histogram first, also try rank 26 for the first saving. The rank-25 completion has 300 searched bits and a \(48\times25\) matrix.
* GF(64), two words: target 27 first, with 28 costing exactly 42 per word after the three-way lift. The rank-27 matrix has 72 rows and 27 columns. GF(4096), two words directly: rank 83 is the first improvement, with 288 rows and 83 columns. The included one-word packed backend supports up to 63 terms and up to 63 output bits; use two limbs or the stated SAT equations for rank 83.

The NumPy path ran 25,600 GF(16) two-word candidates at rank 17 and 8,192 three-word candidates at rank 25, without a certificate. The separate seeded rank-preserving flip and temporary rank-increasing search ran 232,350 flips and 4,150 plus moves in the two-word case, with minimum attained rank 18. The CuPy route uses the same integer elimination; a physical T4 run was not performed. [CPU/CuPy search](completion.py) · [Flip search](flip_probe.py)

## Reproduction

Run from this worktree with Python 3.12. Mask generation and the small-rank exclusions use Python integer operations. Native compilation and sampling use the existing environment’s macOS Kickmix. The following commands perform the local checks manually.

~~~sh
D=experiments/dqi/shared_scalar_rank
PY=../../.venv/bin/python
REF=../../submissions/20261201_public_elias_3340/notebook_output/submission.zip
$PY -B "$D/small_bounds.py"
$PY -B "$D/bounds.py"
$PY -B "$D/single_product.py"
$PY -B "$D/single_search.py"
$PY -B "$D/single_search.py" --budgets
$PY -B "$D/fourier.py" --all-scalars
$PY -B "$D/fourier64.py"
$PY -B "$D/fourier.py" --masks 12 7
$PY -B "$D/recognize.py"
$PY -B "$D/native_batch.py" --k 7 35 --shots 256
$PY -B "$D/physical_sites.py" "$REF" --native-shots 256
$PY -B "$D/completion.py" --k 2 --batch 512 --steps 50
~~~

On a Colab T4 with the scripts and their repository imports available, the CuPy command is `python completion.py --gpu --k 2 --batch 4096 --steps 1000`. For a literal replacement instruction stream use `physical_sites.py "$REF" --kmx-site 1` or `--kmx-site 2`. The `--emit-site` option emits JSON with all physical masks, affine terms and the trailing linear skeleton.

Checking every ordered scalar/payload basis pair also checks all \(a\), because each side of the claimed matrix identity is linear in \(a\). The independent bit-parallel check explicitly enumerated all 4,096 GF(4096) scalar matrices and all 16 GF(16) scalar matrices at each batch size from 1 through 35. For GF(4096) this compared 30,965,760 complete output columns against carryless multiplication and reduction. Across \(k=1,\ldots,35\) the basis checks cover 90,720 such pairs at degree 12 and 10,080 at degree four, including all zero off-lane blocks. Native standalone runs returned 285 CCX and 31,096 CX on 180 qubits for \(k=7\), and 1,425 CCX and 155,480 CX on 852 qubits for \(k=35\). Both used zero scratch qubits, zero classical bits and 256 shots with zero value or phase errors. The zero-scratch construction uses a reversible parity pivot on each input and propagates the CCX target into the full output mask with CNOT conjugation. [Native emitter](native_batch.py) · [Repository parity implementation](../hw31/multiply.py)

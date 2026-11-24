# 20261124_loader_xororacle — strict XOR-oracle ANGLES loader + product-count landscape

**Status: kernel v2 running/finished (see §3). This turn produced (a) the first working
*strict XOR-oracle* 15-circuit ANGLES family (zero reads of the previous words), with exact
T/pass and a chain simulation check, and (b) a measured product-count landscape that
prices the `L=11 / 117-product` lead and shows it is a net loss.

Kernel: `qingyu1232/qcc-chem-loader-opt4-20261124` (v2, CPU, private, internet off).
Sources: `main.py` (self-contained; embeds the `loader_lift / loader_ir / loader_emit`
toolchain used by the earlier audit) and `kernel-metadata.json`.

## 1. Why

Competition topic 760938: 53–61 % of the ANDs in the shipped 3,357 CCX/pass loader read
the *previous* word registers, so each circuit only implements the verifier's sequential
transition `words[k-1] -> words[k]`, not an arbitrary-`z` XOR oracle
`|a,z> -> |a, z ^ delta_k(a)>`. The hosts have not ruled on whether the chain form is
allowed. This experiment builds the legal fallback (zero previous-word reads) and measures
its exact price, and separately re-tests the "drop low columns to cut product count" lead.

## 2. Method (all in one Kaggle CPU script kernel)

1. Load the shipped family from the baseline ZIP (SHA `cd1e720b…`), recover all 1,219 × 75
   angle words with the official `recover_words_from_circuits`, form
   `delta_k = B[k] ^ B[k-1]` (`B[-1] = 0`).
2. **Census** every shipped circuit with `loader_ir.build_loader` (roles, previous-word
   reads, forward/reverse checks) as ground truth.
3. **Strict synthesis**: write `delta_k(a)` on the `(h,l)` grid `77 × 16` (h = high 7
   address bits, l = low 4; the 77th high row carries the 3 padded addresses), split it as
   `row(h) + col(l) + mixed(h,l)`, take the rank-`O_eff <= 35` pivot basis of `mixed`, then
   decompose each 6–10-bit block of `mixed` into products
   `(u ^ v) & (u' ^ v')` (`u,u'` low forms, `v,v'` high forms) with a GF(2) rank solver
   (`solve_blk_W_fast`: random nullspace conditioning + greedy mask/vector selection +
   exact linear solve for the high/low coordinates). Low basis = 11 caches (all monomials
   of `x0..x3`), high basis = the 68 thembones high caches + linear bits + one padding
   cache (rank 77 on rows 0..76). The IR carries the *identity* on the word registers, so
   the emitted circuit is `z -> z ^ delta_k(a)`; no feature reads `o<w>_<b>`.
4. Each IR is checked to reproduce the target table on the whole 77 × 16 grid *before*
   emission, then emitted with `loader_emit.emit_auto` (HMR cache recycling, CZ
   corrections), then the full 15-circuit family is run through
   `recover_words_from_circuits` (official simulator, 64 shots/address, 1,219 addresses)
   and compared bit for bit with the recovered words; previous-word reads are re-audited
   by lifting the emitted `.kmx`.
5. **Landscape**: for `k = 2` and `k = 8`, solve the mixed table with `L = 15, 13, 11`
   columns × block size 8/6, record the product count, and measure the rank of the
   dropped-column sub-table = the minimum number of extra products needed to repair the
   dropped columns.

## 3. Results

Kernel `qcc-chem-loader-opt4-20261124` **v2: COMPLETE, 796 s**. Outputs:
`opt4v2_summary.json` (30.6 kB) + the full log.

### 3.1 Census of the shipped family (ground truth, matches the earlier audit exactly)

`T = 3,357` CCX/pass: `245` (k=0), `240` ×4 (k=1,5,7,11), `217` ×7 (k=2,3,4,6,9,10,12),
`211` ×3 (k=8,13,14); every circuit `Q = 128` (11 selection + 35 words + 82 ancillae).
Class A (k=0,1,5,7,11): 144–147 caches + 96–98 direct products; class B: 82 caches
(68 high + 6 low + 8 mixed) + 129–135 direct. Previous-word reads per circuit:
`0, 97, 141, 141, 141, 97, 141, 97, 135, 141, 141, 97, 141, 135, 135` = 1,760 of 3,357
ANDs (52 %). All `loader_ir` forward/reverse/feature checks pass.

### 3.2 Strict XOR-oracle family (zero previous-word reads) — WORKS

Every circuit computes `|a,z> -> |a, z XOR delta_k(a)>` from the address alone
(`delta_k = B[k] ^ B[k-1]`). Verified: IR reproduces the target table on the whole
77 × 16 grid for each circuit, the official simulator's 64-shot forward+reverse chain
recovers all 1,219 × 75 words exactly (`words_match = True`), and re-lifting the emitted
`.kmx` gives `prev_reads = 0` and `0` `o`-tokens in every feature for all 15 circuits.

| k | O_eff | products | T | Q |
|---:|---:|---:|---:|---:|
| 0 | 30 | 204 | 285 | 126 |
| 1 | 30 | 199 | 280 | 126 |
| 2,3,4,6,9,10,12 | 24 | 159 | 240 | 126 |
| 5,7,11 | 30 | 204 | 285 | 126 |
| 8,13,14 | 23 | 152 | 233 | 126 |
| **all 15** | | **2,418** | **3,799** | **126** |

Caches per circuit = 68 high + 2 padding + 11 low = 81, products as listed.
`angles_qubits = 126 <= 128` (cap) and `angles_temporary = 80 <= 287`, so `Q_total`
stays 405.

Price of legality: `T_total = 6,500 + 2 × 3,799 = 14,098` (vs 13,214) →
`cost = 267,887,130.52` (+6.69 %), dfthcsos ratio 13.364 → 12.526, i.e. GM ≈ 32.45
instead of 33.17. The strict family is the *fallback*, not a candidate.

### 3.3 Product-count landscape (prices the `L = 11 / 117` lead)

Block decomposition of the mixed table with `L` low columns kept; `repair` = rank of the
dropped-column sub-table, i.e. the minimum number of extra products needed to cover the
4 (L=11) or 2 (L=13) dropped columns; `T_circ = products + 82 caches + repair`.

| circuit | config | products | repair | T_circ | vs shipped |
|---|---|---:|---:|---:|---:|
| k=2 (217) | L=15, 8-bit blocks | 159 | 0 | 241 | +24 |
| k=2 | L=15, 6-bit blocks | 160 | 0 | 242 | +25 |
| k=2 | L=13, 8-bit blocks | 138 | 24 | 244 | +27 |
| k=2 | **L=11, 8-bit blocks** | **117** | **38** | **237** | **+20** |
| k=8 (211) | L=15, 8-bit blocks | 152 | 0 | 234 | +23 |
| k=8 | L=13, 8-bit blocks | 132 | 23 | 237 | +26 |
| k=8 | **L=11, 8-bit blocks** | **116** | **38** | **236** | **+25** |

Whole-family projections of every configuration: **3,426–3,546 T/pass, all worse than
3,357**.

**Verdict on the `L=11 / 117-product` lead: dead.** The 117-product solve only covers 11
of the 15 low columns; the 4 dropped columns form a rank-38 table that needs >= 38 extra
products, so the repair (117 + 38 = 155) is far above the shipped 135. The 18-product
"saving" is an artifact of solving a smaller table. This also explains why the shipped
plan (135 products + 8 mixed caches) is at the algebraic optimum of the product family:
with `L = 15` the minimum is 159–160 products (rank 76 per block forces
`d = L*b - 2P <= L-2`), and the 8 mixed caches buy 24 products; with `L < 15` the repair
term always exceeds the saving (each dropped column costs ~9.5 products).

## 4. Verification level

- Strict family: **level (c) — FULL official `dfthcsos.verify` PASS** on Kaggle
  (`qcc-chem-loader-xorverify-20261124` v1, COMPLETE, 694 s; 78,016 shots):
  `status PASS, score 267,887,130.52282128, toffoli_count 14,098 (= 6,500 heuristic +
  7,598 ANGLES), num_qubits 405, lambda_eff 46.917981628218214`. This is an exact
  match to the static projection (no Q change, +6.69 % on cost).
  - Also level (b) evidence: IR table == target on all 77 × 16 address cells per circuit;
    official simulator chain recovery forward+reverse exact on all 1,219 × 75 words;
    `prev_reads = 0` / `o`-token-free features on all 15 emitted circuits.
- Landscape numbers: level (a) — static GF(2) algebra on the recovered tables.

## 5. Official verify output (strict family)

```
status PASS  score 267,887,130.52282128
toffoli_count 14,098.0 = heuristic 6,500 + angles 7,598 (2 x 3,799)
num_qubits 405 (118 persistent + 287 temporary; angles_qubits 126 <= 128)
lambda_eff 46.917981628218214
verified_shots 78,016
```

Kernel: `qingyu1232/qcc-chem-loader-xorverify-20261124` (v1). It re-runs the deterministic
synthesis (same seeds -> same circuits), writes `subst/angle_k_0..14.kmx` +
the baseline `submission.npz`, and calls `dfthcsos.verify.verify("subst", salt="")`.
Artifacts: `verify_kernel/main.py`, `verify_summary.json`.

## 6. What this means for the competition

- The shipped 3,357 loader (251.09 M) is **not** a strict XOR oracle; 52 % of its ANDs
  read the previous words. If the hosts rule that form illegal, this 3,799 / 267.89 M
  family is the documented, officially-verified replacement (GM 33.17 -> ~32.45,
  i.e. -0.72 GM), at zero risk to the current best submission.
- No beating configuration exists in the product family: `L = 15` needs 159–160 products
  per class-B circuit (vs 135 shipped), the shipped 8 mixed caches are worth 24 products,
  and every `L < 15` trade is negative because the dropped-column repair rank (24 for
  `L = 13`, 38 for `L = 11`) exceeds the product saving. The next loader lever is
  therefore not this decomposition; it is the joint cache-set re-optimisation identified
  by the earlier audit (class-A bit-0 columns, ~78 T reachable, -2.3 %), or the shape /
  factorization line.

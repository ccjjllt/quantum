**A. V91 has 78 active planes out of 79. The B2 single accounts for the difference between 78/79 and 78/80.** A single-functional check of the archived k=14 IR gives the following geometry. The two bits in each column are \(f_3(y_1),f_3(y_2)\).

| Prefix products | `10` | `01` | `11` | `00` |
|---|---:|---:|---:|---:|
| B1, 39 planes | 15 | 12 | 11 | 1, `p96` |
| B2, 40 planes | 19 | 10 | 11 | 0 |
| B2 single `p202` | 0 | 0 | 0 | 1 |

Two implementation details matter. First, B2 kills `f2=0x1fe7`. After deleting pivot bit 12, the correct B2 test covector is **`0x0b95`**, obtained from `0x1472 ^ 0x1fe7`. Simply masking `0x1472` to 12 bits gives the wrong test. Second, each active plane supplies **one** bank column,

\[
C_j(f)=f(y_{j1})A_{j1}\oplus f(y_{j2})A_{j2}.
\]

The archived research record gives rank 75 for the first 79 planes alone. Thus 75 of the 78 active columns can serve as a basis, with three active columns to spare. I checked the activity table above and used the existing record for the rank. [Archived k14 geometry and rank](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/codex_k14_deadplant_full.md:26>)

**Why it happened.** The author's construction explicitly obtains B3's killed column from the B1+B2 prefix. The bundled Stage A algorithm scans low functionals for which the prefix spans all requested right-hand sides. The final `f3` and the retained prefix are therefore a selected pair. A fixed-\(f\), independent-random-plane probability does not estimate the probability for that selection procedure. The IR establishes exactly which planes hit. It cannot distinguish an explicit activity objective from a cover retained because the B3 solve succeeded. Also, changing the two generators *within* one plane, with the inverse change to its bank coefficients, leaves \(C_j(f)\) invariant. That particular move cannot repair the inactive `p96`. [Author's construction notebook](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/artifacts/public_sources/goodpjw_latest/qcc-shorter-chemistry-loaders-lb-33-4029.ipynb>) · [Prefix kill search](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/h8_standalone_brot.py:705>)

**How to guarantee rank at the same plane budget.** The implication “76 active ⇒ rank 75” is false. Even 79 nonzero bank columns can all lie in one 74-dimensional hyperplane. For an incumbent-directed search, there is a stronger, constructive replacement. Pick 75 independent archived contractions and one additional nonzero contraction. Preserve those 76 **bank vectors** while refitting the proposed prefix. For fixed low shapes and fanouts this is linear, including legal dead-word edits. Every successful solve guarantees both rank 75 and at least 76 active products. Start by deleting or replacing a product outside the protected set. `p96` and `p202` are natural first attempts because deleting either costs no contraction rank, although their regular cells still have to be recovered.

Here is the inner solve using the helpers already in `k14_deadplant.py`. `shapes` contains `(y1,y2,s)` in the **lifted 13-low chart**, with `s` restricted to the first 15 outputs. `targets[b]` and each legal `moves[b]` column use output-major 13-bit packing. Keep the physical preimage alongside each move. `anchors` maps distinct proposed product indices to the 76 archived columns.

```python
def guarded_prefix(shapes, targets, moves, anchors, f=0x1472, width=15):
    tags = {j: i for i, (j, _) in enumerate(anchors)}
    refs = [v for _, v in anchors]
    assert len(tags) == len(refs) == 76
    assert all(refs) and len(independent(refs)) == 75
    offset = 13 * width
    atoms, owners = [], []
    for j, (y1, y2, s) in enumerate(shapes):
        for side, y in enumerate((y1, y2)):
            if not y:
                continue
            v = pack(y, s, 13)
            if j in tags and dot(y, f):
                v ^= 1 << (offset + tags[j])
            atoms.append(v)
            owners.append((j, side))

    bank_bits = [[0, 0] for _ in shapes]
    edits = []
    for b in range(76):
        guard = sum(((v >> b) & 1) << i for i, v in enumerate(refs))
        rhs = targets[b] | (guard << offset)
        try:
            sol = representation(atoms + moves[b], rhs)
        except Miss:
            return None
        for i in ids(sol & ((1 << len(atoms)) - 1)):
            j, side = owners[i]
            bank_bits[j][side] |= 1 << b
        edits.append(sol >> len(atoms))
    return bank_bits, edits
```

For fresh SwapSearch proposals, there is also a cheap directional tie-break. For output mask \(s\), let \(U_s\) be its allowed low space before adding the proposed annihilator, \(r\) the annihilator restricted to \(U_s\), and \(d=f_3|_{U_s}\). An active plane survives **exactly when**
\[
\dim U_s-[r\ne0]\ge2,\qquad d\notin\operatorname{span}(r).
\]
Use that to break ties at the existing plane price, then build the explicit cover and measure the actual bank rank. The anchored solve is more restrictive and gives a certificate on success. For an unanchored rank-74 proposal, still try `fit_prefix` on the eight actual B3 right-hand sides. They can all be representable at rank 74. Also recheck any rank certificate after `joint_regular`, which currently clears and refits the bank coefficients. [Final regular refit](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/k14_deadplant.py:871>)

**B. The first Stage B change I would make is to recover the archived witness.** The current Kaggle worker passes `[None] * 76` and `{}` for labels and hints on every probe. It also uses `_mask_order`, which proposes coordinate-unit terminal masks. This discards the 14–16 observed codewords and can miss an archived terminal direction in the worker's mixed-output basis. For k=13, 9, 10, 3, 2, 6, recover the two label tables with `slot_structure`, express the archived product shifts in the worker's operand orientation, and replay both columns at **2t with zero edits**. For k=14, do the same at **1t**. This establishes a usable starting witness and detects a mask-coordinate or operand-swap error before spending the search budget. [Kaggle worker](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/kaggle_jiyujia_v91_k14_als_2t1t/run_kaggle_jiyujia_k14_als_2t1t.py:267>) · [Archived selector recovery](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261203_v91_affine_stage_b/h9_drop.py:135>)

There is an **exact, inexpensive first test for all six 2t slots**. Freeze the archived labels, both nonterminal operands and the shared single bank factors. For each special column \(c\), let \(R_c\) be its bank-by-output residual after evaluating those products. Form \(N_c\), a left-nullspace basis of the 76-by-5 affine tag matrix. Stack \(N_cR_c\) from both special columns. The rank of this stack is **exactly the minimum number of shared terminal masks** with these controls frozen and direct affine readout free. Each terminal supplies one common output direction with an independent bank function on each column. Conversely, a basis of the stacked row space supplies all the masks, and back-substitution gives the readouts and bank functions. Rank one directly returns the winning mask for this subproblem. Rank two tells you to change controls or labels. The two archived masks and their XOR are the first three 1t directions I would try after that test.

**For the 63/76 plateau, use quadratic interpolation as a relaxation with an exact factor repair.** Write \(X_j=x_{j0}+\sum_i x_{ji}z_i\), likewise for \(Y_j\). The constant, linear and square terms of \(X_jY_j\) can all be absorbed into the five free direct readouts. Its six remaining coefficients must satisfy

\[
q_{j,ih}=x_{ji}y_{jh}\oplus x_{jh}y_{ji},\qquad 1\le i<h\le4.
\]

On 14–16 distinct labels the degree-\(\le2\) evaluation matrix has rank 11. A nonzero degree-\(\le2\) Boolean polynomial on four variables is nonzero on at least four points, and at most two points are missing. Eleven vertices such as \(0,e_i,e_i+e_h\) determine a quadratic. **The six identities above are what make that interpolation physically realizable.** Giving each product 11 independent coefficients and emitting the result can produce a false 76/76.

This fixed-label repair fits directly behind `_dp_spaces`. It first treats the six \(q\)'s per product as free. If elimination produces an unrealizable product, it branches on that product's **four \(Y\) slopes**. Each of the 16 branches turns all six identities for that product into linear equations. `pinned` optionally fixes outside-neighborhood \(Y\) slopes, passed as five-bit affine words. Constants stay free. The code uses the repository's packed-row convention and returns the same four witness fields as `_dp_fixed_codes`.

```python
def quadratic_column(P, goals, w, a2, used, spaces, z, pinned, deadline):
    from itertools import combinations
    from time import monotonic
    pairs = list(combinations(range(1, 5), 2))
    F, piv = 1 + 16 * len(P), {}

    def bind(j, y):
        a = 1 + 16 * j
        rows = [(1 << (a + 5 + i)) | ((y >> i) & 1) for i in range(1, 5)]
        for k, (i, h) in enumerate(pairs):
            row = 1 << (a + 10 + k)
            rows.append(row ^ (((y >> h) & 1) << (a+i)) ^ (((y >> i) & 1) << (a+h)))
        return rows

    for b, (code, g, sub) in enumerate(zip(z, goals, spaces)):
        tag = 1 | (code << 1)
        zz = sum(((tag >> i) & (tag >> h) & 1) << k for k, (i,h) in enumerate(pairs))
        rhs = sub["rem"](g)[0]
        for q, dual in enumerate(sub["dual"]):
            if not dual: continue
            row = (rhs >> q) & 1
            for i in ids(tag): row ^= dual << (F + w*i)
            for j, m in enumerate(sub["pm"]):
                if j in used or not ((m >> q) & 1): continue
                a = 1 + 16*j
                if (P[j]["A1"] >> b) & 1: row ^= tag << a
                if j in a2:
                    row ^= zz << (a+10)
                    if (a2[j] >> b) & 1: row ^= tag << (a+5)
            if not _dp_extend(piv, [row]): return None
    for j, y in pinned.items():
        if not _dp_extend(piv, bind(j, y)): return None

    def visit(p):
        if monotonic() >= deadline: raise TimeoutError
        v = _dp_row_solve(p)
        X = [(v >> (1+16*j)) & 31 if j not in used else 0 for j in range(len(P))]
        Y = [1 if j in used else (v >> (6+16*j)) & 31 if j in a2 else 0 for j in range(len(P))]
        for j in a2.keys() - used:
            x, y = X[j], Y[j]
            polar = sum(((((x>>i) & (y>>h)) ^ ((x>>h) & (y>>i))) & 1) << k
                        for k, (i,h) in enumerate(pairs))
            if polar != ((v >> (11+16*j)) & 63):
                for t in sorted(range(16), key=lambda t: (t ^ (y>>1)).bit_count()):
                    child = p.copy()
                    if _dp_extend(child, bind(j, t << 1)):
                        hit = visit(child)
                        if hit is not None: return hit
                return None
        D = [(v >> (F+w*i)) & ((1<<w)-1) for i in range(5)]
        for j, (x, y) in enumerate(zip(X, Y)):
            linear = (x if y & 1 else 0) ^ (y if x & 1 else 0) ^ (x & y)
            for i in ids(linear): D[i] ^= P[j]["mask"]
        return z, X, Y, D
    return visit(piv)
```

I would run this on Kaggle in the following order.

1. **Keep the archived labels first.** Open both operands on products whose masks meet a failing bank's projected residual. Pin the other \(Y\) slopes to V91 and let elimination refit *all* free \(X\)'s and direct readouts. Widen the neighborhood on failure. A complete run with `pinned={}` decides the fixed-label, fixed-`a2`, fixed-ownership column. A timeout leaves it undecided.
2. **Then reopen labels using conflicts.** Give a failing bank its 16 candidate row blocks, one per code. Try each against the existing linear pivots. Discard inconsistent codes, propagate singleton domains, and branch on the bank with the fewest surviving codes. When an XOR of rows gives `0=1`, its bank/code literals form a valid no-good under the current fixed masks and slopes. Reopen previously satisfied banks that occur in that conflict. This directly addresses the weakness of retaining the same 63 good labels at every repair.
3. **Lift both columns together.** Use the existing residual lift to extract terminals, owned singles and physical edit preimages. Both columns must share the resulting single-product `A2` functions. If the second column fails, revisit first-column assignments, including alternative shared `A2` values when a dead direction overlaps an owned-single mask. Count a hit only after `_emit_plan` reconstructs all 1,219 real addresses and the zero-pfix emitter meets the actual CCX cap. [Column lift and reconstruction](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/k14_deadplant.py:1477>)

For **k=14 at 0t**, use `tm=[]` and the bank-specific quotient from `word_moves`. The 44 special dead words on lows 6 and 9 give at most **176 physical edit variables** in the geometric mode, four per word with generators `0x04, 0x08, 0x10, 0x60`. If the acceptance condition is exactly `0.0` float64 reconstruction drift, the archived audit identifies **10+12** strictly zero-incoming words on those lows. Those are different experiments. The 63/76 observation alone gives no feasibility or runtime guarantee for either one. [Physical edit audit](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/codex_k14_deadplant_full.md:7>)

**C. For k=14 at width seven, replace repeated SwapSearch restarts with an exact 38-plane test on each promising fixed B1 tensor.** Let \(W\) be the span of its bank rows in \(\mathbf F_2^{91}\). Measure \(r=\dim W\) after choosing the flag and legal edits. At the archived \(r=75\), a 38p+0s cover spans either \(W\) itself or a 76-dimensional space \(L\supset W\). There are exactly **65,535** such extensions. Better still, the archived 39-plane feature span has dimension 78, so there are only **seven** candidate 76-dimensional spaces inside that incumbent span. Try those first.

A cheap rejection precedes even the seven tests. Compute the span of all rank-one features \(s\otimes y\) **already in \(W\)**. If its rank is below 38, this fixed \(W\) cannot admit 38p. In a 76-dimensional cover the 38 planes are independent and each meets the hyperplane \(W\) in at least a line. If the cover spans only \(W\), its rank-one features span all 75 dimensions. This gives a measurable criterion for choosing between reserve-preserving flags and edits. `e=15` alone only gives the dimension budget \(91-15=76\).

For a proposed \(L\), the following exact cover routine uses the existing `Group` and `Span`. Each local fan supplies its basis pairs. Searching basis pairs suffices for the independent-pair step by multilinearity of the exterior product. If \(N=\dim L\), finding \(N-\text{cap}\) independent pairs is sufficient once all eligible planes together span \(L\). Each subsequent plane can fill at least one missing dimension. It is also necessary because a cap-sized cover reaching dimension \(N\) must contain at least \(N-\text{cap}\) planes that each added two dimensions.

```python
def clean_cover(G, L, cap, deadline):
    from itertools import combinations
    from time import monotonic
    N = len(L)                         # L is an independent basis
    if N > 2 * cap: return None
    fans = G.kernels(H.nullspace(L, G.a * G.b))
    pool, available = [], H.Span()
    for s, K in fans:
        for x, y in combinations(K, 2):
            u, v = G.feat(x, s), G.feat(y, s)
            pool.append((u, v, (x, y, s)))
            available.add(u)
            available.add(v)
    if len(available) != N: return None
    need = max(0, N - cap)

    def search(start, span, chosen):
        if monotonic() >= deadline: raise TimeoutError
        if len(chosen) == need:
            out, S = chosen[:], span.copy()
            for u, v, plane in pool:
                if len(S) == N: break
                before = len(S)
                S.add(u)
                S.add(v)
                if len(S) > before: out.append(plane)
            return out
        for i in range(start, len(pool) - (need - len(chosen)) + 1):
            u, v, plane = pool[i]
            S = span.copy()
            if S.add(u) and S.add(v):
                hit = search(i + 1, S, chosen + [plane])
                if hit is not None: return hit
        return None
    return search(0, H.Span(), [])
```

For the larger 65,535 pass, precompute the quotient maps \(A_s:y\mapsto(s\otimes y)\bmod W\). For extension direction \(g\), the fan is \(A_s^{-1}(\langle g\rangle)\). Its dimension is \(\dim\ker A_s+[g\in\operatorname{im}A_s]\). This lets Kaggle reject extensions with too few plane-capable masks or too little feature rank before invoking the combinatorial search. For width eight, the corresponding tight targets are **`e=18` for 43p** and **`e=20` for 42p**. Use the same certifier on proposed feature spaces there. The 65,535 enumeration is specific to width seven and bank rank 75.

**Preserve B2 by choosing the reserve before the B1 flag.** For lane \(j\) with four-dimensional physical edit space \(D_j\), reserve an explicit subspace \(R_j\subset D_j\) and choose every B1 output form in \((\bigoplus_jR_j)^\perp\). For a 15-bit pool, reserve three dimensions per lane. There are **15** possible three-dimensional kernels in each four-dimensional lane; permuting coordinate bits explores only four. With \(d=23\), this leaves an eight-dimensional space for B1 output forms and exactly **255** width-seven flags for a fixed 15-bit reserve. For `(8,7,8)`, fix the desired 12 B2 directions and any B3 reserve explicitly. Check that the local move images survive `lock_group` at each eligible address, then run the actual B2 `fit_prefix`. A global count of 12 or 15 cannot certify that the needed banks have those moves. [Current reservation logic](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/k14_deadplant.py:236>)

My first Kaggle jobs would be the **six frozen-control terminal-rank tests** and the **seven incumbent-contained k=14 cover tests**. Both give exact answers for small, clearly defined subproblems before committing CPU to quadratic branching or wider flag searches. Local work here was limited to source inspection and the single-`f3` geometry check. No search, official verification, or new score was produced.
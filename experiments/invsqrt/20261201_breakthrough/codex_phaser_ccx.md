**Verified Toffoli saving: 0 per shot.** I found an exact rewrite that removes **three Clifford CZs** and reduces the guard at 11526 from `b503 XOR b515 XOR b518 XOR b520` to `b518 XOR b520`. The remaining guard still fires with probability \(1/2\). The patch below preserves all 36 output wires, every rotation predicate and angle, every classical output, and the complete phase polynomial. It uses no fresh bits.

On the pinned KMX, `[10540,11695)` contains **87 unconditional CCXs, 12 CSWAPs, two live conditional CCZs, one dead conditional CCX, and 34 `Z_POW` instructions**. The 34 include the `1.75` rotation at 11458. All offsets below are zero-based text-line offsets.

## A. Six CCXs are necessary for the isolated three-rotation gadget

Use \(+\) for XOR and multiplication for AND. At 11103, set \(a=q20,\ b=q28,\ c=q14,\ d=q10,\ e=q35\). In particular, \(a\) already includes the CX at 11086. Let \(s\) be `q18` on entry to `[11085,11153)`, and set

\[
F=s+q21(1+q32)(1+q33)+q32q33.
\]

The three original angle literals act on these exact predicates.

| Rotation | Boolean predicate |
|---|---|
| 11107 | \(1+aF+abe\) |
| 11120 | \(1+bF+ae+ab(c+e)\) |
| 11136 | \(1+(1+a+b)F+ac+be+ab(c+d+e)\) |

The complete sign coefficients accumulated in `[11085,11153)` are:

| Bit | Coefficient |
|---|---|
| `b291` | \((a+b+ab)(d+e)\) |
| `b513` | \((a+b)c\) |
| `b514` | \(ab(d+e)\) |
| `b515` | \(s+q32q33q21\) |
| `b1716` | \(0\) |

I checked these identities and all wire outputs on **512/512 assignments** of the nine named inputs, with `q19` clean at entry. Both scratch wires exit zero. `q20` exits with value \(a\). The `b514` coefficient is live at the cut and must pass into the Elias patch.

**Four products are impossible even with unlimited clean storage. Five products suffice algebraically, but six are necessary with the two physical work wires at 11103.** I represented Boolean functions by their exact 64-row truth tables on \(a,b,c,d,e,F\), modulo affine functions. The three rotation predicates generate a three-dimensional nonlinear space. For a four-product realization, its span with the first product must contain the entire program. None of the 651 possible first-product classes could generate that space.

For five products, the physical search allowed arbitrary affine rebasing, arbitrary rotation order, and intermediate HMR disposal. The five unchanged inputs must remain recoverable throughout: losing an input would require a later product dependent modulo the earlier products and affine inputs, which would yield a four-product realization. This leaves at most two live work forms. Of the candidate five-product spaces, 32 survived arithmetic closure. Across those 32, eight could expose zero target predicates on one path, twelve could expose one, and twelve could expose two. None exposed all three. The same allocator recovered a six-product path from the baseline. This resolves the **isolated** six-to-five proposal. Fusion with the preceding mask preparation remains open.

## B, C and the mux banks

| Window | Result |
|---|---|
| B, `[10677,10858)` | With \(r=q32,\ s=q33,\ t=q21,\ j=q28\) at entry, the masks are \(M=s+rs+rst\) and \(N=M+st+s+r\). The carry is \(K=rsj\). Exact replay over 4,096 assignments, including the three independent spectator parities in the long CX sequences, matched all four rotations and all 36 outputs. The only surviving sign coefficients are `b474` \(=K(L_{15}+L_{31}L_{16})\), `b501` \(=K\), and `b503` \(=rst\), where the \(L\)'s are the wire values at the original guarded phase gates. Four abstract products suffice for the masks and counter. I found no physical ten-CCX replacement for the eleven-CCX window. |
| Isolated three-CCX, two-rotation gadgets in B and C | **Three is minimal** for each of the nine pairs checked. With only two ANDs, one of the two predicates or their XOR must equal the first AND modulo an affine function. In these gadgets each such candidate is cubic or has quadratic polar rank four. A product of affine inputs has polar rank at most two. |
| C, `[11038,11086)` | **Four is minimal** for the two predicates even with unlimited workspace. The exact seven-input search excluded all 2,667 first-product classes for a three-product realization. On all 128 inputs, `b512` has zero residual and `b513` carries \(q28\,q20\,(q2+q35)\), with wire values taken at 11038. |
| Adjacent C gadgets | The four rotations in `[10613,10673)` require all six existing products even with unlimited storage. For the five rotations in `[10985,11086)`, seven-product arithmetic expressions exist. None of the 235 seven-product spaces in the search using selector controls `q20`, `q28`, or their XOR admitted a two-scratch schedule. General mixed-control synthesis of that joint window remains open. |
| D mux banks | The entrance and exit banks each attain an 18-gate lower bound in the selector-controlled linear-data model. Each of the six pairs of selector classes has transfer-matrix difference rank 12. One rank-one controlled update can distinguish at most four class pairs, giving \(6\times12/4=18\). The middle bank similarly attains six. |

I also checked every individual deletion of a CCX, CSWAP, or CCZ in the stated section by exact symbolic evaluation. **Only 11312 can be deleted without changing the signature**, and its guard `b2124` already has value zero.

## Exact fold of the 11526 phase

Let \(r,s,t\) be `q32,q33,q21` before the temporary selector complements. Write \(u=b503,\ v=b515,\ m=b518,\ n=b520\). The fold uses three values already available in the baseline:

- At 10979, `q33` holds \(r+s\).
- At 11327, `q33` holds \(1+s\).
- At 11408, `q18` holds \(r(1+s)(1+t)\).

The original sign exponent contributed by the affected instructions is

\[
u(st+r+rs)+v(t+rt+st+rs)+(u+v+m+n)rst.
\]

The replacement contributes

\[
u(r+s)t+v\bigl(r+(1+s)t\bigr)
 +(u+v)r(1+s)(1+t)+(m+n)rst.
\]

These are identical over \(\mathrm{GF}(2)\). I also checked all **128/128 assignments**. The new early value of `b522` is \(u+v\). Line 11524 brings it to its original final value \(u+v+m+n\).

For the enclosing `[10855,11527)` interval, the only surviving transcript coefficients were `b291`, `b503`, `b513`, `b514`, `b519`, and `b520`; **each matched exactly**. The coefficients of `b504`–`b512`, `b515`, `b518`, and `b1716`–`b1718` vanished identically. I then compared the entire `[10540,11695)` signature with **all 36 quantum entry wires independent**. The check compared each original angle string and predicate separately, all output wires and bits, and the sign polynomial in independent HMR outcomes. The suffix receives identical state and transcript, including for the later `b501`, `b520`, `b526`, and `b528` uses.

## Ready-to-paste in-memory patch

Run from the invsqrt worktree in Python with `-B`. `candidate_kmx` holds the patched bytes. The code checks both SHA-256 digests and repeats the full-section symbolic comparison using the repository’s pure-Python Boolean interpreter.

```python
from hashlib import sha256
from itertools import product
from pathlib import Path

source = Path(
    "artifacts/20261201_breakthrough/exact_window_reductions/"
    "baseline_c04bf1d0.kmx"
)
raw = source.read_bytes()
assert sha256(raw).hexdigest() == (
    "90b930f125dc81002ff4aadc5dfd7ffdd39763e3edc319f510265b8f0910800a"
)
lines = raw.decode("ascii").split("\n")
assert len(lines) == 35494

edits = {
    10855: [], 10856: [], 10857: [],
    10979: ["CZ q33 q21 if b503", lines[10979]],
    11149: [], 11150: [], 11151: [],
    11152: ["Z q32 if b515"],
    11327: ["CZ q33 q21 if b515", lines[11327]],
    11408: [lines[11523], lines[11525], "Z q18 if b522", lines[11408]],
    11523: [], 11525: [],
    11526: ["CCZ q32 q33 q21 if b521"],
}

# Keep original offsets as identifiers for the unchanged rotations.
rows = [
    (i, instruction)
    for i, line in enumerate(lines)
    for instruction in edits.get(i, [line])
]
candidate_kmx = "\n".join(instruction for _, instruction in rows).encode("ascii")
assert len(rows) == 35491
assert sha256(candidate_kmx).hexdigest() == (
    "e77bc7cefc64633e9def975442d8ca7ccdb37ac04a7381c245e9065524e3fa08"
)

def references(bit):
    return [i for i, line in enumerate(lines) if bit in line.split()]

assert references("b521") == [11521, 11522, 11524]
assert references("b522") == [11523, 11524, 11525, 11526]

for r, s, t, u, v, m, n in product(range(2), repeat=7):
    k = r & (1 ^ s)
    before = (
        (u & ((s & t) ^ r ^ (r & s)))
        ^ (v & (t ^ (r & t) ^ (s & t) ^ (r & s)))
        ^ ((u ^ v ^ m ^ n) & r & s & t)
    )
    after = (
        (u & (r ^ s) & t)
        ^ (v & (r ^ ((1 ^ s) & t)))
        ^ ((u ^ v) & k & (1 ^ t))
        ^ ((m ^ n) & r & s & t)
    )
    assert before == after

helper = Path(
    "experiments/invsqrt/20261201_breakthrough/"
    "exact_window_reductions/phaser_function.py"
)
ns = {"__name__": "audit_only", "__file__": str(helper.resolve())}
exec(compile(helper.read_text(), str(helper), "exec"), ns)

def signature(indexed_rows):
    ops = ns["parse"]([
        f"{i}: {line}" for i, line in indexed_rows if 10540 <= i < 11695
    ])
    coins = {int(a[1][1:]) for _, g, a, _ in ops if g == "HMR"}
    writes = {int(a[0][1:]) for _, g, a, _ in ops if g == "BIT_INVERT"}
    reads = {b for _, _, _, b in ops if b is not None}
    incoming = (reads - coins - writes - {2124}) | {491, 492}

    def symbol(bit):
        return {1 << (36 + bit)}

    return ns["interpret"](
        ops,
        [{1 << j} for j in range(36)],
        {b: symbol(b) for b in incoming},
        {b: symbol(b) for b in coins},
        {0},
        ns["product"],
    )

assert signature(enumerate(lines)) == signature(rows)
```

The measured instruction-count delta is **−3 CZ, 0 CCX, 0 CSWAP, 0 CCZ, 0 HMR, and 0 `Z_POW`**. All analysis ran in memory. No files were written, `kickmix` was never imported, and the official verifier was never invoked.
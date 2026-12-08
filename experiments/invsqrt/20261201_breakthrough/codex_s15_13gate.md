**The full-domain two-lane inverse requires exactly 28 selector-controlled gates.** I obtained an integer lower-bound certificate that allows arbitrary gate depth, cross-lane mixing, and clean ancillas. The existing pair of 14-gate lanes attains the bound.

**The restricted-domain synthesis remains open.** I found no qualifying 13-gate single-lane or ≤27-gate joint tuple. I did prove that the proposed 13-mask witness cannot work with any gate order or linear operands. There is therefore no verified Toffoli saving, compiled ancilla count, or HMR-phase claim from this search.

| Domain | Arbitrary-depth gate count | Depth-one lower bound |
|---|---:|---:|
| One restricted lane, fixed \(p\), either direction | 13–14 | 15 |
| Two restricted inverse lanes | 26–28 | 28 |
| Two full inverse lanes | **28 exactly** | ≥28 |

### Why the proposed 13 masks fail

Number the masks from 0 in the supplied order. Two class pairs attain their rank bounds exactly.

| Class pair | Restricted difference rank | Gates whose selector differs |
|---|---:|---|
| \((0,4)\) | 6 | 0, 1, 4, 5, 6, 12 |
| \((2,6)\) | 5 | 3, 7, 8, 9, 11 |

Let \(K\) be the span of the two difference images. GF(2) elimination gives \(\dim K=6\). Adding the image of the \((0,1)\) difference raises the dimension to 9.

For a tight pair of rank \(r\), telescoping the circuit between its two selector words expresses the difference as exactly \(r\) rank-one terms. Their output directions must span its image. Each such direction is the gate’s direct output coefficient plus a combination of later gates’ output coefficients.

Now work backwards through the 13 gates modulo \(K\). Each of the 11 gates in the table has an effective direction in \(K\), so its direct coefficient adds no new quotient direction beyond those already supplied by later gates. Only gates 2 and 10 can introduce independent directions modulo \(K\). The \((0,1)\) difference requires **three**. This rules out the witness for arbitrary-depth synthesis.

### One restricted construction would cover all three lanes

Write \(A=M^{-1}\), multiplication by \(z\) modulo `0x58d`. The polynomial is reciprocal, so the fixed linear map \(Jf=z^{10}f(z^{-1})\bmod p\) is an involution. Its columns in ascending input-bit order are

```text
[397, 512, 256, 128, 64, 32, 16, 8, 4, 2]
```

I checked all **65 legal basis cases** in pure Python. For each class, \(J(W_e)=U_e\) and \(M^eJw=JA^ew\). Thus a compiled fixed-\(p\) forward solution would give the inverse solution by applying \(J\) before and after it. These fixed CNOT basis changes require no clean ancillas and introduce no HMR phase.

A qualifying construction must use earlier gate products as data operands. On classes \(0,1,2,3\), the six pair-difference ranks in order \(01,02,12,03,13,23\) are \(9,8,9,7,8,8\). The four-class XOR has rank 7 on \(W_3\). These seven ranks sum to 56. Each depth-one gate contributes to at most four, since its selector parity is a linear functional on the even subsets of four classes. At 14 gates all seven inequalities would have to be tight, but the distances around triangle \(0,2,3\) would sum to \(8+7+8=23\). A binary Hamming triangle has even perimeter. This proves the single-lane depth-one bound of 15. Doubling the rank sum gives the joint depth-one bound of 28.

### Certificate for the full two-lane bound

For a class subset \(S\) and a set \(E\) of pairs in \(S\), let \(K\) span the difference images for \(E\), and let \(T\) span all difference images for \(S\). Give a selector mask one point for every pair of \(E\) it separates. If it separates none but is nonconstant on \(S\), give it one point. Then every circuit has total score at least

\[
\sum_{(i,j)\in E}r_{ij}+\dim T-\dim K.
\]

To see this, eliminate selectors constant on \(S\) by linear substitution. For an edge of rank \(r\) cut by \(d\) gates, its \(d\) telescoping output directions span the difference image. They can therefore supply at most \(d-r\) dimensions modulo \(K\). Working backwards as in the witness proof, all quotient directions come from these allowances or from gates avoiding every edge in \(E\). Their combined number must reach \(\dim T-\dim K\).

I checked the following certificate in pure Python. Its weighted inequalities demand **5,780** points. The maximum contribution of any selector is **214**, and \(27\cdot214=5,778\). All GF(2) rank calculations use ten-bit columns. The factor of two accounts for the two independent full lanes.

```python
from itertools import combinations

def M(v):
    return (v >> 1) ^ (0x2c6 * (v & 1))

def rank(cols):
    piv = {}
    for x in cols:
        while x and x.bit_length() in piv:
            x ^= piv[x.bit_length()]
        if x:
            piv[x.bit_length()] = x
    return len(piv)

A = [[1 << i for i in range(10)]]
for _ in range(10):
    A.append([M(x) for x in A[-1]])
D = {(i, j): [a ^ b for a, b in zip(A[i], A[j])]
     for i, j in combinations(range(11), 2)}

rows = []
for gap, weights in [
    (1, [3, 8, 15, 19, 21, 21, 19, 15, 8, 3]),
    (2, [3, 8, 14, 17, 19, 17, 14, 8, 3]),
    (4, [0, 0, 2, 7, 2, 0, 0]),
    (7, [2, 1, 1, 2]),
]:
    for i, w in enumerate(weights):
        if w:
            j = i + gap
            rows.append((w, (1 << i) | (1 << j), ((i, j),)))

# Each consecutive pair of hex digits encodes one edge.
for w, s, enc in [
    (3, 127, "03142536"), (1, 254, "14172536"),
    (2, 254, "14253647"), (3, 508, "25364758"),
    (1, 563, "041519"),   (3, 817, "044859"),
    (2, 817, "084859"),   (1, 1009, "06475869"),
]:
    E = tuple((int(a, 16), int(b, 16)) for a, b in zip(enc[::2], enc[1::2]))
    sr = sum(1 << (10-i) for i in range(11) if (s >> i) & 1)
    Er = tuple(sorted((10-j, 10-i) for i, j in E))
    rows.append((w, s, E))
    if (sr, Er) != (s, E):
        rows.append((w, sr, Er))

rhs = 0
scores = [0] * 1024  # One representative of each complementary mask pair.
for w, s, E in rows:
    S = [i for i in range(11) if (s >> i) & 1]
    K = [v for p in E for v in D[p]]
    T = [v for p in combinations(S, 2) for v in D[p]]
    rhs += 2 * w * (sum(rank(D[p]) for p in E) + rank(T) - rank(K))
    for m in range(1024):
        h = sum(((m >> i) ^ (m >> j)) & 1 for i, j in E)
        scores[m] += w * (h + int(h == 0 and 0 < (m & s) < s))

assert (rhs, max(scores), rhs - 27 * max(scores)) == (5780, 214, 2)
```

The unresolved opportunity is confined to **cascaded networks exploiting the restricted legal domains**. The full-domain certificate uses full difference images, so it cannot certify 28 on \(U_e\times U_e\).
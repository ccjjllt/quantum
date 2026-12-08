**I derived and checked the exact five-row function. I did not establish a positive Toffoli+T reduction or a minimum-cost circuit.** The emitted 36-qubit replacement settles four forward HMR phases locally and reduces the middle HO₁ parity terms from 37 to 32. Its charged cost is still **40 forward + 45.375 inverse = 85.375 TE/shot**. The projected saving is **0.00**. The 59,924.13 champion remains the scored result. [Generated KMX](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/20261202_ho1/ho1_local_four.kmx>) · [Research record and reproduction](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_ho1/codex_ho1_breakthrough.md>)

### Exact function

Let \(t=q_{26}\) and \(B_i=q_{5+i}\oplus t\) for \(0\le i<10\). To fold a vector, XOR the complement of its highest bit into every lower bit, then take the lower bits. Set \(C=\mathrm{fold}(B)\), \(D=\mathrm{fold}(C)\), \(E=\mathrm{fold}(D)\). The forward source output on q5…q14 is \((E_0,\ldots,E_6,D_7,C_8,B_9)\). This also specifies the source basis change if the additions are generated in the entry basis.

Write \(L\) for little-endian integer decoding and \(M\) for three-bit majority. The slices below exclude their upper endpoint.

```text
a = C0                   b = 1 xor C1 xor C8       c = 1 xor C2 xor C7
d = 1 xor C3 xor C6      e = 1 xor C4 xor C5       p = a xor b xor c
k = M(1 xor C0 xor C8, 1 xor C1 xor C7, 1 xor C2 xor C6)

x,y,z = E4,E5,E6
h,g,j = B9,C8,D7

R1 = L(B[0:6]) + M(a,b,c)
R2 = L(C[1:7]) + M(p,d,e)
R3 = L(D[2:8]) + M(p xor d xor e, k, 1 xor C3 xor C5)
R4 = E3 + 3 + 5*z + (1 + 2*z)*(x + 2*y)
R5 = 12 + (1 - 2*t)*h*(1 + g + g*j)

F = R1 + R2 + R3 + R4 + R5
```

All **2,048** source words agreed between these expressions and an independent implementation of the literal row digits. \(F\) takes **175 distinct values from 30 to 225**. Row one's overflow enters row two at weight 64. The overflows from rows four, three and two enter row five at weights 32, 64 and 128. This accounts for the whole nine-bit result for arbitrary ACC, including q24. [Executable row formulas](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_ho1/generate.py>)

Two identities narrow the synthesis problem:

- **Row four can be written entirely with affine bits** as \(E_3+\operatorname{XNOR}(x,z)+2x+2\operatorname{XNOR}(y,z)+4y+8z\). There are two weight-2 operands. Folding the extra one into a conventional fifth ripple row consumed the two ANDs saved in operand preparation in the construction I examined.
- **The complemented-carry identity holds at every radix boundary.** Let \(m=2^i\) and \(A+T=Y+mc\), with \(A,Y\) the low \(i\) bits. Then \((m-1-Y)+T=(m-1-A)+mc\). This even preserves a multi-bit aggregate carry for an unnormalized sum of rows. The unresolved cost is exposing the required digits and erasing their intermediate values within six forward scratch wires. Counting only the final 8-bit adder omits that cost.

I also obtained a **17-multiplication lower bound for the forward window** on the requested full interface. The carry-out has algebraic degree 18. The coefficient of \(a_0a_1\cdots a_6\), as a function of the source, is \(\binom{F}{129}\bmod2=\operatorname{bit}_7(F)\operatorname{bit}_0(F)\). Exactly **303** source words satisfy it, so its ANF contains the product of all eleven source bits. This gives the degree-18 witness using only the 2,048-entry table. The bound leaves room for a substantial improvement. [Derivation](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_ho1/codex_ho1_breakthrough.md>)

### Small-x phase correction

**All three exceptional inputs change state across the bridge.** These are the packed 36-wire states on the zero-coin transcript, with q0 as the low bit.

| Before PC | x=1 | x=2 | x=3 |
|---:|---|---|---|
| 5642 | `330007f7c` | `3901281ee` | `3940e4803` |
| 6279 | `333007f77` | `39112be02` | `3b60e17f7` |
| 9663 and 9997 | `fdff47ff6` | `b51368171` | `312f605e7` |
| 24518 | `2a0007f9b` | `2801ac6d6` | `2862eadf5` |
| 25806 | `220007f80` | `2801ad6c7` | `2862ee20a` |

The three middle phase gates have supports **{1}, {2,3}, {3}** on these inputs. For a fresh coin with forward-versus-inverse sign discrepancy \((d_1,d_2,d_3)\), the correct `BIT_INVERT` coefficients in `(b475,b476,b477)` are therefore **\((d_1,d_2,d_2\oplus d_3)\)**. In particular, a discrepancy only at x=2 requires toggling **both** `b476` and `b477`. Replaying the original windows independently recovered all **8, 16, 13** original HO₁ terms. [Three-input phase reconstruction](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_ho1/small_x.py>)

The replacement settles old `b243`, `b248`, `b255` and `b260` at their forward HMRs. At each site the digit \(v\), incoming carry \(c\), and output sum \(y=u\oplus v\oplus c\) are still live. The measured outgoing carry is exactly
\[
M(u,v,c)=c\oplus\big((v\oplus c)(y\oplus v)\big).
\]
A coin-controlled Z and CZ in that affine basis cancel the HMR sign for **either** outcome. This removes the corresponding inverse payments and five middle terms. Every other forward coin is renamed consistently. Given the supplied matching property for x≥4, the identity proves the joint rewrite for arbitrary measurement assignments. The changed small-x coefficients were checked separately against the actual middle gates.

**Verification performed.** Both KMX programs were replayed on all 2,048 sources at ACC=0 and again with an independently sampled ACC and HMR outcomes per source. All 36 forward wires matched the arithmetic prediction, the inverse restored the input, and every matched lane had zero residual phase modulo eight. This took **0.036 s and 32.85 MB**. A separate old-versus-new replay tested x=1,2,3 at nine cuts on the zero transcript and all 39 single-forward-coin transcripts in **0.1984 s and 34.21 MB**. The algebra supplies the all-coin proof. No local solver, 524,288-case sweep, official verifier, or Kaggle job was run. [Arithmetic and phase replay](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_ho1/check.py>)

### Kaggle CPU search

I wrote two runnable searches. The first seeks a full 11-input, eight-output XOR–AND circuit and independently checks every proposed certificate on all 2,048 inputs. The second searches a five-bit encoding of the two shortest rows with `E3` supplied separately. A certificate gives an arithmetic circuit. Its physical scratch allocation and phase cleanup still have to be priced before claiming a TE reduction. [Full-F PySAT search](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_ho1/search_f.py>) · [Standard-library fused-row search](</Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/invsqrt/20261202_ho1/search_rows.py>)

```sh
# Kaggle CPU, with python-sat installed for the first command
python search_f.py --gates 24 --seconds 900 --output /kaggle/working/f24.json
python search_rows.py --first-gate all --seconds 1200 --bias -1 -4 -5
```

### Standalone generator and small replay

This emits the **cost-neutral reference** described above. Run `python3.12 -B ho1.py ORIGINAL.kmx NEW.kmx` with a new output filename. The digest pins both the input and the exact emitted artifact.

```python
import hashlib
import random
import re
import sys
from pathlib import Path

src, dst = map(Path, sys.argv[1:])
raw = src.read_bytes()
digest = lambda data: hashlib.sha256(data).hexdigest()
assert digest(raw) == "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
old = raw.decode("ascii").splitlines()

# At each HMR the tuple is (source digit, incoming carry, low output sum).
local = {243: (5, 27, 29), 248: (6, 34, 29),
         255: (7, 23, 29), 260: (9, 8, 29)}
ids = dict(zip([*range(243, 274), *range(1691, 1699)], range(3200, 3239)))
ref = re.compile(r"\bb(\d+)\b")
skip = {i for start in (24753, 25053, 25366, 25601)
        for i in range(start, start + 6)}
settled = {f"b{b}" for b in local}

def rename(match):
    b = int(match[1])
    return f"b{ids[b]}" if b in ids else match[0]

def edit(lo, hi):
    out = []
    for pc in range(lo, hi):
        line = old[pc]
        w = line.split()
        if pc in skip:
            continue
        if 9663 <= pc < 9997 and w[0] == "BIT_INVERT" and w[-1] in settled:
            continue
        out.append(ref.sub(rename, line))
        if 5642 <= pc < 6279 and w[0] == "HMR":
            b = int(w[2][1:])
            if b in local:
                v, c, y = local[b]
                guard = f" if b{ids[b]}"
                basis = [f"CX q{v} q{y}", f"CX q{c} q{v}"]
                out += basis + [f"Z q{c}" + guard, f"CZ q{v} q{y}" + guard] + basis[::-1]
    return out

f, mid, inv = edit(5642, 6279), edit(6279, 24518), edit(24518, 25806)
candidate = ("\n".join(old[:5642] + f + mid + inv + old[25806:]) + "\n").encode()
assert digest(candidate) == "aac69f076241b9536c94f13e8d21e90f505fa7e323d8c408774eafbe8ff4569d"

# Each bit of a Python integer represents one source assignment.
n = 2048
ones = (1 << n) - 1
rng = random.Random(1927)
acc = [29, 25, 31, 0, 1, 2, 3, 4]
f0, i0 = old[5642:6279], old[24518:25806]
coins = {w[2]: rng.getrandbits(n)
         for line in f0 + i0 if (w := line.split())[0] == "HMR"}
for b, new in ids.items():
    coins[f"b{new}"] = coins[f"b{b}"]

def run(code, q, bits, phase):
    stack = [ones]
    for line in code:
        w = line.split()
        op, m = w[0], stack[-1]
        if len(w) > 2 and w[-2] == "if":
            m &= bits.get(w[-1], 0)
            w = w[:-2]
        if op == "PUSH_CONDITION":
            stack.append(m)
        elif op == "POP_CONDITION":
            stack.pop()
        elif op == "BIT_INVERT":
            bits[w[1]] = bits.get(w[1], 0) ^ m
        elif op == "HMR":
            j, b = int(w[1][1:]), w[2]
            toss = m & coins[b]
            bits[b] = (bits.get(b, 0) & ~m) | toss
            phase[2] ^= q[j] & toss
            q[j] &= ~m
        elif op == "Z_POW":
            angle = {"0.25": 1, "0.5": 2, "1.5": 6, "1.75": 7}[w[2]]
            for k in range(3):
                if angle >> k & 1:
                    carry = m & q[int(w[1][1:])]
                    for j in range(k, 3):
                        phase[j], carry = phase[j] ^ carry, phase[j] & carry
        else:
            assert op in ("X", "CX", "CCX", "Z", "CZ")
            wires = [int(s[1:]) for s in w[1:]]
            for j in wires[:-1]:
                m &= q[j]
            if op.endswith("X"):
                q[wires[-1]] ^= m
            else:
                phase[2] ^= m & q[wires[-1]]
    assert stack == [ones]

base = [rng.getrandbits(n) for _ in range(36)]
for j in [22, 23, 24, 27, 30, 34, 35] + acc:
    base[j] = 0
for i, j in enumerate([*range(5, 15), 26]):
    base[j] = sum(((s >> i) & 1) << s for s in range(n))

# Extract the literal parent's F at ACC=0 as the oracle for this small replay.
at_zero = base.copy()
run(f0, at_zero, {}, [0, 0, 0])
for mode in ("zero", "random"):
    start = base.copy()
    if mode == "random":
        for j in acc:
            start[j] = rng.getrandbits(n)
    want, carry = at_zero.copy(), 0
    for j in acc:
        a, t = start[j], at_zero[j]
        want[j] = a ^ t ^ carry
        carry = (a & t) ^ (a & carry) ^ (t & carry)
    want[24] = carry
    for fw, iv in ((f0, i0), (f, inv)):
        q, bits, phase = start.copy(), {}, [0, 0, 0]
        run(fw, q, bits, phase)
        assert q == want
        run(iv, q, bits, phase)
        assert q == start and phase == [0, 0, 0]

with dst.open("xb") as out:
    out.write(candidate)
print(digest(candidate), dst)
```
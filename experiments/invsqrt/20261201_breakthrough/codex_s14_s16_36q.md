**Target 2 reaches 30.5 expected Toffolis/shot.** The replacement removes the `P26@30142` / `P34@30307` recomputation pair. It uses 30 unconditional CCXs and one CCZ controlled by the fresh HMR outcome `b1929`. The two circuits already agree again at original PC `30308`.

| Window | Baseline | Verified replacement | Saving per shot | 36Q cost reduction |
|---|---:|---:|---:|---:|
| Target 1 `[29654,30038)` | 18 | 17 | 1.0 | 36 |
| Target 2 `[30038,30615)` | 31 | 30.5 | 0.5 | 18 |
| Joint `[29654,30615)` | 49 | **47.5** | **1.5** | **54** |

The incremental gain over your existing `rewrite6` candidate is **0.5 Toffoli/shot, or 18 cost**. I did not find a verified 16- or 16.5-Toffoli early replacement.

### Ready-to-paste patch

This builds both candidates in memory. All PCs refer to the original baseline. The SHA-256 assertions cover the generated KMX text, including its final newline.

```python
from hashlib import sha256
from pathlib import Path

root = Path("artifacts/20261201_breakthrough")
base = (root / "exact_window_reductions/baseline_c04bf1d0.kmx").read_text().splitlines()
r6 = (root / "s14_r6_v1/invsqrt_s14_r6_m1.kmx").read_text().splitlines()

def digest(rows):
    return sha256(("\n".join(rows) + "\n").encode("ascii")).hexdigest()

def kmx(s):
    return s.strip().splitlines()

lo, hi = 30038, 30615
late = base[lo:hi]
assert digest(late) == "abd25175da10f6c0dfa83b8e7a1fe16885673a972bd0da0f0997c37bf71863b3"

edits = [
    (30142, 30143, []),

    # Release q34, compute P26 once, and restore both consumers
    # before the original Z q29 if b1600.
    (30244, 30244, kmx("""
HMR q34 b1930
CX q27 q20
CX q22 q0
CX q27 q0
CX q31 q0
X q0
CCX q20 q0 q34
X q0
CX q31 q0
CX q27 q0
CX q22 q0
CX q27 q20
CX q34 q24
CX q34 q29
""")),

    (30253, 30262, kmx("""
HMR q23 b1929
CX q31 q22
X q22
""")),

    # Pay the two HMR phases after the original P33 computation.
    (30268, 30281, kmx("""
Z q23 if b1930
CX q31 q22
X q22
CZ q22 q21 if b1929
CX q22 q21
CZ q21 q23 if b1929
CX q31 q26
CX q20 q26
X q26
CX q23 q20
CZ q26 q20 if b1930
CCZ q21 q26 q20 if b1929
CX q23 q20
X q26
CX q20 q26
CX q31 q26
CX q22 q21
X q22
CX q31 q22
CX q20 q26
CX q23 q26
""")),

    # Deliver the cached P26 to the original P34 destination.
    (30307, 30308, ["SWAP q23 q34"]),
]

for start, stop, rows in reversed(edits):
    late[start - lo : stop - lo] = rows

assert len(late) == 592
assert sum(s.startswith("CCX ") for s in late) == 30
assert [s for s in late if s.startswith("CCZ ")] == [
    "CCZ q21 q26 q20 if b1929"
]
assert digest(late) == "1e42eae2e51d9800d5a0a1451d187866d3dff0d57c459f870387f377877b64ee"

late_only = base[:lo] + late + base[hi:]

r6_cut = len(r6) - (len(base) - lo)
assert r6_cut == 30172
assert r6[:29654] == base[:29654] and r6[r6_cut:] == base[lo:]
joint = r6[:r6_cut] + late + base[hi:]

assert digest(late_only) == "d74a932ee5ab6bc131578287de8d7fb8461956105b97b76c1d6c7b6b307b1c50"
assert digest(joint) == "3db2ad1ac7c64477cf8cba60f18f26f6fc21c2707130b1adb88a31a66e57fdee"
```

### Why one conditional CCZ suffices

At the entry to the replacement for `[30268,30281)`, define the following Boolean forms from the **current** wires.

```text
p = q23
A = q22 XOR q31 XOR 1
B = q21
U = q26 XOR q31 XOR q20 XOR 1
V = q20 XOR p
```

The phase coefficient for `b1930` is `p XOR U·V`. The coefficient for `b1929` is `A·B XOR (A XOR B)·p XOR (A XOR B)·U·V`. The KMX implements both coefficients directly. Only the last monomial is cubic, and `b1929` is a fair HMR outcome, giving exactly **½ CCZ/shot**. The two `CX` gates into `q24` and `q29` at `30244` put the cached product back before the external `b1600` phase samples `q29`.

### Exact verification and search limits

I ran two independent in-memory Python checks on the 592-line replacement. A symbolic Boolean decision-diagram simulation matched all 36 output wires and the phase coefficient of each classical bit. A bit-packed truth table independently matched all **131,072 assignments** to the 17 active non-clean input wires. All 22 internal HMR phase coefficients vanish separately. All 18 external coefficients match individually, covering `b127` through `b143` and `b1600`. I also checked equality at the shorter cuts `30308` and `30380`.

For Target 1, the existing 518-line rewrite matched all **65,536 assignments to physical wires `q3`–`q18`**. I also obtained a restricted lower bound: **with the 11 lower ANDs of `rewrite6` fixed, the top output needs all six parallel ANDs**. The 16,384-row table over the 14 independent arithmetic inputs gives 33 independent quadratic identities. An exact search over their span found minimum polar rank 12; five products of affine forms can supply at most rank 10. A different lower circuit or a serial nonlinear encoding remains open.

I also found a 28-CCX late schedule that reproduces the Boolean outputs, but its `b1929` and `b1933` phases remain unresolved. The reported **47.5** uses only the phase-verified replacement above. All results are local; no files were written, and neither kickmix nor the official verifier was run.
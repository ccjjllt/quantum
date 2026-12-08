**I verified 47.625 expected Toffolis/shot on `[29654,30650)`.** That saves **2.375/shot against baseline** and **0.875/shot against the previous joint patch** on the same window. It misses the requested 47.50 threshold by **0.125/shot**.

The endpoint matters. The previous 47.50 figure ends at PC 30615. Extending it through PC 30650 includes the unconditional `P15@30630`, bringing the previous patch to **48.50**. The new circuit spends **46.625 before P15** and **47.625 including it**. Its verified output boundary is PC 30650.

| Original PCs | Baseline | New expected Toffolis/shot |
|---|---:|---:|
| `[29654,30080)` | 21 | 19 |
| `[30080,30506)` | 22 | 20.125 |
| `[30506,30650)` | 7 | 8.5 |
| **Joint** | **50** | **47.625** |

### What produced the saving

The seven-row carry-save circuit computes the three accumulator outputs in **19 CCXs** and leaves `q30` clean. The baseline carries a value on `q30` that it next reads at PC 30506. Reconstructing that value later lets the central circuit use `q30` to hold the XOR of three products that the baseline recomputes separately.

The central circuit makes a different choice of which product to recompute and retain depending on four HMR outcomes. Write \(a=b1929,\ d=b1930,\ c=b1934,\ b=b1939\), and \(g=a\lor d\). These four raw HMR outcomes are independent and fair. The exact cost of the **whole replacement** is:

| Charged operations | Expected count |
|---|---:|
| 45 unconditional CCXs | 45 |
| One CCX under \(g\) | 3/4 |
| One CCX under \(g\land c\) | 3/8 |
| Two CCXs under \(\neg g\land c\) | 1/4 |
| One CCZ under \(a\) | 1/2 |
| One CCZ under \(b\land\neg c\) | 1/4 |
| One final CCZ under `b1945` | 1/2 |
| **Total** | **381/8 = 47.625** |

This is where conditional reordering paid off. Across the 16 equally likely assignments to \(a,d,c,b\), the central block costs 18 once, 19 twice, 20 seven times, and 21 six times.

### Exact verification

I compared the assembled 1,242-line replacement directly with the baseline on **all 33,554,432 assignments** to the 25 active non-clean joint input wires, `q0..q21`, `q25`, `q29`, and `q31`, for **each of the 16 adaptive branches**.

- All **36 output qubits** matched at PC 30650. The three untouched spectator wires pass through identically for arbitrary values.
- The deterministic phase difference was zero in every branch. Every remaining internal HMR coefficient vanished individually. Symbolically guarded Clifford blocks restored their temporary wire changes.
- All **18 external phase coefficients** matched individually, including `b127..b143` and `b1600`.
- The maximum qubit index is **35**. Fresh classical IDs are `b2140..b2144` and `b2160..b2171`. I checked them against the complete baseline and `rewrite6`, whose maxima are 2124 and 2135. The suffix reads none of the replacement’s internal HMR outcomes.
- Applying the patch to either input produced the same complete KMX SHA-256, **`a0e3b558dae77d5f840341e51095203cf72e4dcf8c2344ccd2a2794ce98672f6`**.

This is an exhaustive local result. I wrote no files, imported no `kickmix`, and ran neither the official verifier nor Kaggle verification.

### What happened to the 28- and 29-CCX schedules

I tested all **21 pairs and 35 triples** of eliminated recomputations in the original seven-pair AND decomposition, allowing topological reordering and checking that both Toffoli controls survive each gate. The feasible pairs were the three pairs from `{30307, 30401, 30517}`. The feasible triple was that set itself. These results apply to that decomposition.

Both reconstructed nested schedules matched all 36 Boolean outputs on all **524,288** extended-window input assignments. The remaining obstruction is stronger than a failed search for a factored CCZ. I pooled **every degree-zero through degree-three monomial** of the current wires at every eligible later cut. This includes CX-conjugated CCZs and payments spread over multiple PCs.

| Schedule before P15 | HMR debt | Pooled rank on 8,192 assignments | Rank with debt |
|---|---|---:|---:|
| 29 CCX | `b1929` | 4,555 | 4,556 |
| 28 CCX | `b1929` | 4,466 | 4,467 |
| 28 CCX | `b1933` | 3,613 | 3,614 |

A rank increase on even this subset certifies nonmembership on the full truth table. Consequently, adding more conditional CCZs to those **fixed** schedules cannot repair them. XOR-sharing a CCZ between two bits also leaves each bit’s coefficient inside the same span. Changing which products survive the measurements is what enabled the verified circuit above.

For the 28-CCX reconstruction, the exact debts can be reproduced compactly. At the cut just before original PC 30268, initialize \(S=q26\). For \(j=3,2,1\), in that order, take \(r_3=q31,\ r_2=q0,\ r_1=q1\) and compute over \(\mathrm{GF}(2)\)

\[
p_j=q_{15+j}+(r_j+q9)(q_{15+j}+q_{16+j}),\qquad
M_j=p_j+(1+r_j+S+q_{17+j})(q_{17+j}+p_j),
\qquad S\leftarrow S+q_{17+j}+p_j.
\]

The `b1930`, `b1934`, and `b1939` coefficients are respectively \(M_3,M_2,M_1\). With \(A=q22+q31+1+M_2+M_1\), the `b1929` coefficient is \(Aq21+(A+q21)M_3\). The cross-product \(M_3(M_2+M_1)\) explains why restoring just the original `b1929` CCZ fails.

The other two debts have the same short form \(q_kY+(1+Y)C\), evaluated on the wires at the indicated cut:

| Debt | Cut before original PC | \(q_k\) | \(Y\) | \(C\) |
|---|---:|---|---|---|
| `b1933` | 30360 | `q20` | \(1+q22+q20+M_1\) | \(q23+q26\,q19\) |
| `b1938` | 30471 | `q19` | \(1+q22+q19\) | \(q23+q26\,q18\) |

I checked these identities on all 524,288 assignments. For the 29-CCX two-drop reconstruction, omit the \(M_1\) masks in \(A\) and \(Y\); its four debts are `b1929`, `b1930`, `b1933`, and `b1934`.

For the boundary pair, appending `P15` increases the exact rank of the constant, the 16 early inputs, and all 17 historical `rewrite6` products from **34 to 35**. A different 17-CCX early schedule can expose `P15`, but I found no phase-verified way to retain it through the central peak. The delivered circuit charges PC 30630 in full.

### Ready-to-paste in-memory patch

`patch()` accepts either the baseline or the existing `rewrite6` KMX. The seven-row rewrite crosses PC 30038, so it **replaces the overlapping early `rewrite6` block** when that file is the input. The payload contains the exact verified KMX rows, compressed using the common original late window as a dictionary. The script returns the complete candidate as `bytes`.

```python
import base64
import hashlib
import zlib
from pathlib import Path

ROOT = Path("artifacts/20261201_breakthrough")
BASE = ROOT / "exact_window_reductions/baseline_c04bf1d0.kmx"
R6 = ROOT / "s14_r6_v1/invsqrt_s14_r6_m1.kmx"

PAYLOAD = """
ePknCuyD7VzdcusoDL7fpzE/BnO5P2dme9N2Tru7mdyc93+LTbBB+oRw4iTttDO+w7YQAqRPgkg5N2i3
ycsaOmsbOoEbS80gfSTdlORvfAcTLHqd6PJpqv2X306mWSbH33PSqaIBXfVmgSONMTunWOhpViTt3Drv
o6mzMwuKhmVCEb4guWnZ1pHO2l9wOuDJOSwW6ZCK2Rx1oF9+2O86Fu/yuWnQatraCqVl87sDX0X0yvUt
wphl5AdkhgPQoKkdhMJNY6WmsKFmpalwYk0Y2AVmfuws6rGuKVKqCyt/AwjkRk49s7udCp/8lODJDPgY
6LHceeaHG7TvWJQPmGzTwAplp/4WpLcoruXiWtUgj4s9ApFilBGUlmz3suEPfMSqP2TWZIMqPtiWlrqb
dhSQuDEut2pcsRIR1MRqDxlz4uXZnfs3xunIOBfhpjI+pxAW5xTuONMDSohS00zq5FSLZWE7g3mn2bF1
0n2rUOizjzw1xtJIpWHqN1M/ZibZsxF6zpHHAUmwG7FKzXied1ykCppK+FWVCJWIHGOoC549ZDV1BW9D
D2+rD+XMcAAaNLWDsN3zm/DWId66B+7csWxc5f3Q3SNM97U11hbdZRr6bEYZ3x6YN5gRNB8pKwB68A35
icDaI7x6Dq/+HtgTKOzvhD48Cjgy5w5Yn+h9Z/PP3WDjChlxU2jbfeRDtNEdvTR0FvQ1GKfWWFqW4vMl
VOfnoCiDeIsHIcG2Nh4U140azowSZ5bvJBbNZ6ygMFaGLbiMPXBhvzbbli0NlVr+DFfGFVzhiDIiooxX
R3DjzRFczhfwhU+AGCg/Gfy4nPPy4w2qBYfFymSbenHIiWeZKrcI4ucn4/Ax0CODnLjZeI+L7QKDjQYs
wUWBkfPUSeu9EIq8SOggSmhpRz4TOQqAizS8VD6ebcFf4dEcxiKeHcQ5xUVnBuN5dsLv++9xa5xFEYpT
IpRAEUrhGUpUxUlE3OGauEN44QbbAiYxyVWm/Yx8cZxYE45trodtDrBNsqWhUss/aYBm4hq2TYht083r
fyzLXzndsQdBi3qcvLxZjXoSQFACCEocZNI9pi3wJt1p3sauHjgZaJOHFH2MRequWTFFIT0hOhYNIANB
TAwS9Hciz1g3JrwgkhJNlaNlvksxJtszJgvGJNlqsl8wpmnFmCJe9cSbVr0EEQqTzSvfmBDZTXtHzown
zrdCVQa8JIr8kigaXTmPRTeBTFPQ1L+TTf0rWSsukdE5UihKuka4TUpnWM6yUW8onXqOHjV3wJSZp7Ff
/vGYJdfvGeLfNkMcd/F7JIvvyeF82/Y88T1PfM8T/7A8cZHMLLDH8qw0ssfyS3iZ4iCSN0zbDVlZyvLg
aeSflLYustKlQf7x9P7r7f3l548cP/r5xdPzvz9+vs8vKNH79Z+3v3/9+fL819P708szZbVfZPHb68sr
ddT4ZKoH4yVbzsTISf86CfrzO8o3dCJ/v0mnPzSIq2XJV378AzfRgTMa1PT9WTLdfFSIfnzCPW5lu9Mr
e8tEZGGWGyj2nw8xJwjT2XQSHUsMpQe7mmMu/lsPrFS9Ksujr6VQ8PU1+vo1C2///f6KQcJesPDlCxaw
bqBniCqIu8sHRedV48vZrPMu5BN6lPF4zsGjyqeS5xfnZi1ugLdIyzgsfNG+OiAydJagk1ANIHLV+QtA
REIMijjbk5sjhxsRdG3jGnn5xg3X4yI7UjqvzlrutGOOiv0mnODtDZsuOGi+wueF8esIX9ZPn80m2BZi
seurR1bd7BUye4XMXiGzrUIGC1V0oEzzBbKMPvN18MSKW+BtS1t+ZJ+BlWNEz+uugHQZtBu89hGJfHZQ
XCL3g2abUHAhmbtfFqyzTh9aBvSZJTsfUhOw8jc3WBggj3QPzr/f65H2eqS9HunL1iNdVxZkIrgmsvlR
R6Z6Q9XSNkAnoOuTS42+a1nQ/wRlZ/4=
"""

def sha(data):
    return hashlib.sha256(data).hexdigest()

def patch(source):
    # The on-disk baseline omits its last LF. Digests below use one final LF.
    if not source.endswith(b"\n"):
        source += b"\n"

    offsets = {
        "f46b1d703738e8dc86f6f5f8ba264d138ff973791f265c2ca319543195dbdc9e": 0,
        "462960bc7e5e35999fd28ab0f5a21efdcb427636538f72c92408b3d88b65a31e": 134,
    }
    offset = offsets[sha(source)]
    rows = source.splitlines(keepends=True)
    end = 30650 + offset
    dictionary = b"".join(rows[30038 + offset:end])
    assert sha(dictionary) == (
        "8e5bbfcb5204fabf69b47a592c4f198e46868cc0e22f883f32a5c8063b0aa1eb"
    )

    packed = base64.b64decode("".join(PAYLOAD.split()), validate=True)
    decoder = zlib.decompressobj(zdict=dictionary)
    window = decoder.decompress(packed) + decoder.flush()
    assert decoder.eof and not decoder.unused_data
    assert len(window.splitlines()) == 1242
    assert sha(window) == (
        "ebd6592b4ceb38e0aa4b245dcca167d81a6315c0f2e1c4d24beefd1bf227c442"
    )

    result = b"".join(rows[:29654]) + window + b"".join(rows[end:])
    assert sha(result) == (
        "a0e3b558dae77d5f840341e51095203cf72e4dcf8c2344ccd2a2794ce98672f6"
    )
    return result

candidate = patch(BASE.read_bytes())
assert patch(R6.read_bytes()) == candidate
```
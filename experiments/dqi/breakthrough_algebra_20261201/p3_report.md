# Return phases on the 900-qubit DQI binary

The combined B18 substitution saves **three static CCXs and exactly 1.0 expected Toffoli-like gates per shot**. It fits the original 900 qubits and uses the original classical bits. The counts assume independent fair HMR outcomes, as in the local circuit model. The physical equivalence preserves the original binary's behavior on all inputs. This work does not certify the original binary's success probability.

## B18 physical substitution

Run the following command from the DQI worktree with the shared Python 3.12 environment. With `--kmx` the emitter prints only the replacement instructions for the zero-based, end-exclusive KMX lines [115989012,115993339). Register definitions count as lines. The outer conditional remains in the caller. Without the option, the emitter prints its comparison to the original window.

```sh
../../.venv/bin/python -B experiments/dqi/breakthrough_algebra_20261201/p3_b18.py --kmx
```

The original B18 product has 99 distinct output directions. Its phase test uses 23 coordinate bits. At line 115993199 the root is a CZ, and q163 has only a cancelling pair of X gates before its HMR. The last 99-term layer can therefore carry a one-coordinate defect on q163. The generator selects one original output direction and constructs a field multiplication on the output and the inverse change on one input so the selected direction becomes q163. It checks equality of the resulting 99-term tensor on all 576 independent basis pairs. Dropping that one term gives an error of exactly one product of parities on q163. Its HMR result m changes the phase by m times that product. Expanding the two parities gives 25 classically controlled diagonal Clifford gates that cancel the phase. Both parities are conserved through the interval. All gate synthesis uses the existing physical parity-shear routine.

The two redundant Xs on q163 allow the original HMR of that wire to move to the start of the zero test. This yields a clean temporary wire even for arbitrary dirty block inputs. Use it for the product of the negative literals on q232 and q69. The first occurrence now uses a CCX and a CX, and the conditional second occurrence at 115993284 uses a CX. HMR the temporary, repair its phase by a conditional negative-control CZ and reuse b51113 immediately before the original next HMR overwrites it. The outer flag enables both original and moved q163 measurements. In the combined splice the 25 Clifford repairs follow the moved HMR immediately, before the temporary is used.

| Local instructions | Original | Replacement |
|---|---:|---:|
| CCX | 130 | 127 |
| CCZ | 5 | 5 |
| CX | 3,959 | 10,051 |
| CZ | 27 | 52 |
| X | 146 | 144 |
| HMR | 50 | 50 |

The original tail computes a temporary with CCX, applies CZ on it, erases it and later reconstructs a cubic phase in a conditional block. In lines [115993190,115993214), retain q103, apply CCZ to q210 and the negative literals q83 and q54, HMR q210 and repair using q103 and the negative literal q276, then HMR q103 and repair using q131 and the negative literal q156. HMRs at lines 115993176 and 115993180 give the two original clean targets. This removes an inner conditional CCZ while trading an unconditional CCX for an unconditional CCZ. The generator checks the tail algebra on all 256 control and measurement assignments.

The first CCX is saved when the outer HMR produces one. The second is saved when both the outer HMR and the HMR at 115993280 produce one. The root transition saves one further gate when the outer bit and the HMR at 115993206 produce one. The expected saving is 1/2 + 1/4 + 1/4. The deterministic Python comparison of 1,024 arbitrary dirty local inputs, measurements and outer skips found identical final quantum wires, classical bits and phase signs. That sample saved 1,026 actual executions. The sample supplements the tensor and measurement identities. Only local operations were evaluated.

## 24-bit phase zero test

A degree-n conjunction phase on independent input bits needs at least n−2 Toffoli-like operations per exact measurement branch in this affine/CCX/CCZ/HMR model. Freeze all HMR outcomes and classical conditions. Replace each CCX product by a new formal Boolean variable. An affine network makes each wire affine in the resulting variables and each CZ phase term quadratic. An HMR contributes the product of its fixed outcome and its current wire. A CCZ contributes a cubic. Substituting the CCX products backwards can increase multilinear degree by at most one per substitution since each formal variable occurs at most once per monomial. Any degree-n phase term therefore needs n−2 CCXs or at least n−3 CCXs plus a CCZ. The argument also permits affine conjugations of the gates. A test that produces the conjunction as a value instead requires at least n−1 CCXs by the same substitution proof.

With n−3 simultaneous clean ancillas, compute a partial conjunction using n−3 CCXs, apply a final CCZ to the three remaining factors, then HMR the ancillas in reverse order with conditional CZ phase repair. This costs n−2. For 24 input bits the counts are 21 CCXs, one CCZ, 21 HMRs. The generator checks the complete symbolic phase for all input and HMR labels, with a fresh independent indeterminate for each HMR.

| Site | Control literals in physical phase | Old T per outer firing | Minimum for the independent predicate with enough clean space | Expected saving per shot if that space exists |
|---|---:|---:|---:|---:|
| B18 | 23 | 21 + 15/2 | 21 | 3.75 |
| B23 | 24 | 22 + 15/2 | 22 | 3.75 |
| B30 | 24 | 22 + 14/2 | 22 | 3.50 |
| B32 | 24 | 22 + 15/2 | 22 | 3.75 |

The four hypothetical savings total 14.75 per shot. The combined B18 cache and root gain of 0.5 overlaps this zero-test estimate. The separate projected multiplication gain of 0.5 does not. The numbers in this table count inner HMR firing, so they cannot be obtained by halving the change in static instruction counts. The separate `p3_space.py` check uses 1,408 archived passing inputs, reads their actual pre-HMR states, sets the attainable fair outer HMR result to one, and propagates only the local 12,000–52,000 operations up to each test. The inner outcomes affect only diagonal phases before these cuts. If the rank of all 900 wire rows augmented with the constant one on these samples is r, at most 901−r independent affine constraints hold universally. The resulting upper bounds at the B18/B23/B30/B32 cuts are 6, 6, 7 and 6. At block entry the same calculation gives 58, 59, 59 and 60. Thus a fixed X/CNOT change of coordinates shared across active runs cannot make 21 simultaneous clean ancillas at the original 24-bit cuts. This argument leaves changes depending on prior classical histories and nonlinear rescheduling open. A separate conservative static propagation on the preceding 100,000 instructions proves six specific B32 wires clean, attaining that site's witness bound.

There is a limited optimality statement for the staged prefix method. Fix a schedule that builds a single prefix chain, retains the endpoint of each group until phase application, erases its other nodes, and repairs each held endpoint on its fair HMR result using its previous endpoint and original literals. With n literals the CCZ-root method performs n−3 forward CCXs. If group j contains L_j such CCXs, its independent correction has degree L_j+1 in the input checkpoint and new factors, so costs at least L_j−1 when required. With g retained endpoints the mean is therefore at least n−2+(n−3−g)/2 per firing. For B23/B32, six endpoints attain 29.5. For B30, seven endpoints attain 29. These observations concern this particular independent-repair accounting and do not rule out sharing or changing the arithmetic DAG.

## B30 arithmetic and threshold information

B30 has 495 forward product gates, 288 backward product gates (90, 99, 99), and 36 static zero-test gates. The total is 819. The inner conditional CZs and HMRs cannot be charged as full Toffolis. Exact product placement and other operations can be read from the audited KMB windows and the two supplied layer reports. For five 99-cost forward products, three full reverse products and a 36-gate test the sum would instead be 828.

The 576-shot threshold probe records for each bit the weights on which none of the sampled values was one. Its grouping is a finite sample, and the archived groups truncate long lists at 30 wire IDs. Even if the stated flags and all zero/nonzero threshold descriptions are promoted to hard promises, they do not determine the missing weight-22 flag. In particular, k=22 and k=23 may each have q78=0 and the same nonzero bit strings for every listed threshold word under those promises. An identity on actual decoder states requires further field relations. The literal q78 may carry a quantum superposition and cannot trigger a classical skip solely from its computational-basis zero pattern. No minimum for B30 as a whole or smaller physical multiplier schedule was established here.

The audit inputs are the pinned local submission archive plus `artifacts/b30_b32_exact_20261201/b30_b32_exact_report.json`, `artifacts/shared_scalar_audit_20261201/shared_scalar_audit.json`, and the local HMR dissection. `p3_read.py` streams only selected instructions for decoding. No full DQI simulation, official local verification, candidate packaging or Kaggle submission was performed.

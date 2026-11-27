# `20261127_mliston_877q_census` — Turn 18: global >877Q census & 12-bit LDU price

**Verdict: the exact >877Q census is global, and the key is not 866Q internally. The
`--cap 877` build dies at 39.5 s in `key`: `emit_key_prefix -> ext.prefix ->
gf24_nested_norm.inverse_deferred -> nested_norm_inverse.inverse_twelve_deferred ->
tower_inverse.init_norm` asks for 6 at live 876 (`876+6=882>877`). In the base build
the key’s own internal live peak is **889** (`gf24_nested_norm.emit_prefix` 24 at
865, `direct_carry_arithmetic` 24 at 865, `npclose` 24/12/6, `tower_inverse.init_norm`
12/6/3/1), so Turn 4’s `865/866` is the exit live count, not the internal peak. The
`>877` sites are 24/12/6/3/1; the 24 temp in `emit_prefix`/`npclose`/`jet_prefix` is
the **old-target 24-bit phase copy**, not product scratch: `product(source,value,temp);
swap(value,temp); hmr(temp,mask)`. A quantum-source LDU is +141 T/site (294 vs 153),
the 3-product Karatsuba is −27 T/site but leaves the 24-bit output; neither reduces
the 24 phase copy. The 12/6/3/1 tower chain also reaches 889. **Single-site `<=12`
product-temp LDU is STOP; `<889Q` needs a phase/measurement or joint key+finish
tower-inverse redesign.** No candidate was built.**

## 1. Kernel & verification
- `qingyu1232/qcc-dqi-877q-census-20261127` v1/v2 **COMPLETE**, CPU, no GPU, no
  internet; mliston + competition data. v1 fixed the caller-frame; v2 is the final
  census + cap877 traceback.
- Verification is **(a)/(b)**: exact static census and a reproduced `--cap 877`
  failure. No `<889Q` candidate was built (gate STOP), so no 4,096-shot run.
- Large `.kmb`/`.kmx` were removed from `/kaggle/working` after the builds; only
  `census_877q.json` (420 KB), the cap census (520 B), `run.stdout`, and the
  traceback were fetched.

## 2. Exact `--cap 877` traceback (key, not finish)
```
component.py:278 V7.emit
fusion_hook.py:55 complete
component.py:267 _g (emit_key_prefix wrapper)
confluent_ext.py:810 emit_key_prefix
<complete original fused raw syndrome>:5 prefix
gf24_nested_norm.py:101 inverse_deferred
reciprocal_scalar_handoffs.py:50 live_inverse
nested_norm_inverse.py:78 inverse_twelve_deferred
tower_inverse.py:174 init_norm
census_alloc.py:43 alloc_qubits
ValueError: allocated: 876, requested: 6, allocated+requested: 882, max: 877
```
The cap877 census max is 876; the failing 6 at 876 is not recorded because
`super().alloc_qubits` raises before the census hook. The failure is in the **key/
extractor** (`emit_key_prefix -> ext.prefix`), i.e. qcc-dqi-algo’s `ext_closing`
territory, not the finish.

## 3. Base889 >877Q census (2349 events, max live 889)
| site | entry | n | peak | count |
|---|---:|---:|---:|---:|
| `nested_norm_inverse.py:33 inverse_six_deferred` | 886 | 3 | 889 | 149 |
| `nested_norm_inverse.py:82 inverse_twelve_deferred` | 883 | 6 | 889 | 116 |
| `gf24_nested_norm.py:103 inverse_deferred` | 877 | 12 | 889 | 22 |
| `gf24_nested_norm.py:269 emit_prefix` | 865 | **24** | **889** | 130 |
| `direct_carry_arithmetic.py:37 _adjoint_consume` | 865 | **24** | **889** | 82 |
| `direct_carry_arithmetic.py:50 _consume_halves` | 877 | 12 | 889 | 82 |
| `rolling_tail.py:45 zero_xor` | 867 | 22 | 889 | 17 |
| `fused_crt_synthesis.py:111 emit_prefix` | 865 | **24** | **889** | 33 |
| `held_phase_splice.py:119 cross` | 865 | **24** | **889** | 28 |
| `terminal_jet_native.py:14 prefix` | 865 | **24** | **889** | 8 |
| `npclose.py:31 _body` | 865 | **24** | **889** | 33 |
| `npclose.py:44 _body` | 877 | 12 | 889 | 33 |
| `npclose.py:57 _body` | 883 | 6 | 889 | 33 |
| `tower_inverse.py:174 init_norm` | 865 | 12 | 877 | 176 |
| `tower_inverse.py:174 init_norm` | 877 | 6 | 883 | 190 |
| `tower_inverse.py:174 init_norm` | 883 | 3 | 886 | 157 |
| `phase_inverse12.py:28 _leaf_phase12` | 888 | 1 | 889 | 32 |

The 24 sites split key/finish: key ≈214 calls (`gf24_nested_norm` 130,
`direct_carry` 82, `confluent_ext` 2); finish ≈102 (`fused_crt` 33,
`held_phase_splice` 28, `npclose` 33, `terminal_jet` 8). The 12/6/3/1
`tower_inverse.init_norm` chain is the second stack: 12+6+3+1 = 22 above 865 → 887,
with the 3/1 reaching 889.

## 4. LDU / 12-bit pricing
- The 24 temp is **not** the product output; the product is written into `value`.
  The temp is the **old value copy** saved for the phase mask:
  `temporary=alloc(24); product(source,value,temp); swap(value,temp); hmr(temp,mask)`.
  A 12-bit temp cannot hold the 24-bit old value; an in-place LDU loses the mask.
- Current 24-bit product: 153 T. 3-product Karatsuba: 126 T (**−27 T**), but the
  24-bit output remains, so no Q drop.
- Quantum-source LDU `x <- M(s)x`: `D^{-1}` plus 6 half-width products ≈ 294 T
  (**+141 T/site**); the prompt’s 2-diagonal 84 T is the **classical**-`s` case, not
  `emit_prefix`/`npclose` where both 24-bit operands are quantum.
- All-sites LDU: 316 × 141 ≈ **+44,556 T**; finish-only 102 × 141 ≈ **+14,382 T**;
  both above the +10k STOP. The Karatsuba is T-negative but does not reduce the
  24-bit phase copy, so the Q877 gate still fails.
- The 12/6/3/1 tower chain could reach 877 with an in-place tower inverse (12 target
  halves used for 6/3/1), but it is a **shared** `tower_inverse` primitive used by the
  key; the key is owned by qcc-dqi-algo.

## 5. Decision
**STOP** for the single-site `<=12` product-temp LDU: the 24 is the old-value phase
copy, the quantum LDU is +141/site, and the 12/6/3/1 chain is separate. Formally close
`<889Q` for the `<=12` product-temp route. The remaining path is a **phase/
measurement redesign** (a product that overwrites the old target while reconstructing
the phase mask without 24 saved bits) or a **joint key+finish in-place tower inverse**;
the key cap877 failure is in `ext.prefix` and belongs to qcc-dqi-algo Turn 5.

## 6. Files / commit
`README.md`, `main.py`, `kernel-metadata.json`, `artifacts/census_877q.json` (420 KB),
`artifacts/census_877q_cap877.json`, `artifacts/cap877_traceback.txt`,
`artifacts/ldu_pricing.json`, `artifacts/kernel_v2.jsonl`. Committed locally on
`codex/dqi-research`; no `.kmb`/`.kmx` in the repo; no GPU.

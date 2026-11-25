# DQI generator for the 32.85306 package

`python build.py OUTPUT_FILE` builds the release DQI from source. Set `PYTHONPATH` to the directory containing the official competition `kickmix.so`. The tested SDK is Kickmix 0.1 on Linux x86-64 with CPython 3.13.6, SHA-256 `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e`.

```sh
export PYTHONPATH=/path/to/competition/kickmix
python build.py /path/to/output/dqi.kmb
python build.py --pa001 /path/to/output/compact-pa001.kmb
```

The second command builds the compact lambda-only PA001 parent from submission 58622653. Both commands resolve sources relative to the script, assemble offline, check the expected digest, and place temporary files beside the output. Allow about 2 GB of free disk and 1.5 GiB of memory for one build.

| Variant | Instructions | Static Toffoli-like gates | SHA-256 |
| --- | ---: | ---: | --- |
| Release | 69,782,188 | 318,972 | `4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52` |
| Compact PA001 | 69,650,533 | 319,028 | `3e07963167749b42bcffe51a6e6a441bdcc0cf1009e1a7439ef189e9a981e730` |

## Source layout

- `selector.py` maps input bits to 4,024 twelve-bit residuals, sorts them with an odd-even sorting network, selects lambda, and clears mu. It also emits the gauge application, root-1330 phase contribution, and final gauge restoration. Each row of `selector/residual_maps.tsv` gives one input word’s twelve GF(2) parity masks for one residual.
- `arithmetic.py` synthesizes the four D16 substitutions. Each row of an input-form table defines two XOR parities. Their product toggles the outputs selected by the matching output mask. All four sites reuse the same 70-term formula. They also share the input forms of an 84-term companion block with site-specific output masks. Each wiring JSON maps mask positions to physical qubits.
- `stages.json` orders the decoder and selects the original or replacement source at each field site. The inherited decoder and the instructions around the generated products, including measurement and phase handling, are recovered native KMX assembly. The upstream optimizer that chose the formulas was not recovered. Use `xz -dc` to read a KMX stage or decompress, edit, and recompress it.

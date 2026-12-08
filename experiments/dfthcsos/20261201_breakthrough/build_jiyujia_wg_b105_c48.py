#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-wg-b105-c48-20261201 (PRIVATE CPU).

High-probability SEL=10 (H=64) Warm-Grid Pruning on (R=9, B=105, C=48) -> (9, 105, 47):
- At H=64 (sel=10), even 100% UNWIRED H8 J=5 compiles to ~220-226 T/slot (~3,300-3,390 T/pass),
  AND T_heur = 6,182 (-318 T vs V91!) at Q5 = 405 (right at the Q5=405 cliff!),
  giving T_total ~ 12,782-12,962 (-146 to -326 T below V91 EVEN UNWIRED, ~229M-238M!).
- C = 48 adds +18 extra continuous rank-1 terms (RC=432 vs 414, ZERO extra angles/T_load!).
- Keeps top Kkeep=57 V91 vectors/r (~86% of total weight!) 100% LOCKED on V91's exact 7-bit
  lattice (gauge-shifted to g_b56_J5 with 2.5e-14 zero quantization loss!).
- Optimizes ONLY the 48 tiny free vectors/r (432 free vecs = 14% weight) + all (w, W), then
  progressively quantizes 18 vectors/batch (~0.5% wt/batch, step=1 everywhere!), Rank-2 CD,
  V91 1-body warmstart (W_v91[:76], 0 edits!), H8 J=5 60s 3-seed, dfthc_refit (B+A), official verify.py!
"""
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
SRC_WG = EXP / "kaggle_jiyujia_warmgrid_j6" / "run_warmgrid_j6.py"


def main():
    txt = SRC_WG.read_text()
    txt = txt.replace('SUMMARY_NAME = "warmgrid_j6_summary.json"', 'SUMMARY_NAME = "wg_b105_c48_summary.json"', 1)
    txt = txt.replace("=== WARM-GRID PRUNING J=6/J=5", "=== WARM-GRID PRUNING SEL=10 (9,105,C=48/47) J=5 UNWIRED", 1)
    # Use native J=5 g_b56_J5 throughout (faster, lower Q5=405, beats J=6 on H=64!)
    txt = txt.replace("W1_v91_J6 = encode_exact_b56_J(u_1b_v91, g_b56_J6, np.arange(N))", "W1_v91_J6 = W_v91[:N].copy()", 1)
    txt = txt.replace("g_b56_J6", "g_b56_J5")
    txt = txt.replace("batch_size=6", "batch_size=5")
    txt = txt.replace("_J6", "_J5")
    # Compile J=5 directly (remove redundant second J=5 compile pass inside refit_and_verify_both_J)
    old_j5_block = "        # Also gauge-transform the EXACT SAME refitted candidate to J=5 (2.5e-14 zero loss!) & verify!"
    idx_cut = txt.index(old_j5_block)
    idx_end = txt.index("    # Missions: B=111", idx_cut)
    txt = txt[:idx_cut] + "\n" + txt[idx_end:]

    # Replace SPECS with (9, 105, 48) FIRST, then (9, 105, 47) SECOND!
    old_specs = """    SPECS = [
        dict(name="WG_R9_B111_C46", Rt=9, Bt=111, Ct=46, Kkeep=71, s1_evals=2400),
        dict(name="WG_R9_B105_C46", Rt=9, Bt=105, Ct=46, Kkeep=61, s1_evals=3000),
    ]"""
    new_specs = """    SPECS = [
        dict(name="WG_R9_B105_C48", Rt=9, Bt=105, Ct=48, Kkeep=57, s1_evals=2800),
        dict(name="WG_R9_B105_C47", Rt=9, Bt=105, Ct=47, Kkeep=57, s1_evals=2800),
    ]"""
    assert old_specs in txt, "old_specs not found"
    txt = txt.replace(old_specs, new_specs, 1)

    # Fix w_cur & W_cur initialization for Ct > 46!
    old_w = "                w_cur[r] = np.linalg.solve(G, Pr @ X_v91[r].T)"
    new_w = (
        "                w_cur[r, :, :46] = np.linalg.solve(G, Pr @ X_v91[r].T)\n"
        "                if Ct > 46:\n"
        "                    w_cur[r, :, 46:] = np.random.default_rng(200 + r).normal(0.0, 2e-2, size=(Bt, Ct - 46))"
    )
    assert old_w in txt, "old_w not found"
    txt = txt.replace(old_w, new_w, 1)

    old_W = "            W_cur = W64_v91.copy()"
    new_W = (
        "            W_cur = np.zeros((Rt, Ct), dtype=np.float64)\n"
        "            W_cur[:, :46] = W64_v91\n"
        "            if Ct > 46:\n"
        "                W_cur[:, 46:] = -0.5 * w_cur[:, :, 46:].sum(axis=1)"
    )
    assert old_W in txt, "old_W not found"
    txt = txt.replace(old_W, new_W, 1)

    # Also use all 3 seeds in compile_loaders (don't break on seed 0!) so H=64 hits ~220T!
    old_brk = 'best_t = int(st_h8["toffolis"]); best_kmx = kmx_txt; break'
    new_brk = 'best_t = int(st_h8["toffolis"]); best_kmx = kmx_txt'
    assert old_brk in txt
    txt = txt.replace(old_brk, new_brk, 1)

    kdir = EXP / "kaggle_jiyujia_wg_b105_c48"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_wg_b105_c48.py"
    kpath.write_text(txt)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-wg-b105-c48-20261201",
        "title": "qcc-chem-wg-b105-c48-20261201",
        "code_file": "run_wg_b105_c48.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "kernel_sources": [
            "jiyujia/qcc-chem-v91-prune-c-20261201",
        ],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {meta['id']}: {kpath.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()

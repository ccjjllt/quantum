#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-bankdrop-b111-c48-20261201 (PRIVATE CPU).

Exact 1-Bank-Drop Warm-Grid Pruning on (R=9, B=111, C=48) — right at the Q5=405 cliff!
- T_heur = 6,194 (-306 T vs V91), Q5 = 405 (unchanged!), H = 68 (v91_10_b0 ~3,230 T/pass
  -> T_total ~ 12,654 = -454 T (-3.46%!) at equal lam_eff, ~228M at lam_eff ~ 44.5!).
- C = 48 gives +18 extra continuous rank-1 components (RC=432 vs 414, ZERO extra angles/T_load!)
  to crush both continuous & quantized e2 well below 19.5 mHa!
- Keeps 711 vectors (79/r, ~78% of weight) + W_v91[:76] 100% LOCKED on V91's exact
  7-bit + b56 + v91_10_b0 lattice (slot_ranks <= 24/23!), unfreezes 18 interior banks
  (2 banks = 32 vecs/r = 288 free vecs), locks 1 bank at a time with exhaustive 2^3=8
  optimal f_k[bank] selection, then Rank-2 CD + V91 1b warmstart + H8 + dfthc_refit + official verify.py!
"""
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
SRC_BUILDER = EXP / "kaggle_jiyujia_bankdrop_b111_w10" / "run_bankdrop_b111_w10.py"


def main():
    txt = SRC_BUILDER.read_text()
    txt = txt.replace('SUMMARY_NAME = "bankdrop_b111_w10_summary.json"', 'SUMMARY_NAME = "bankdrop_b111_c48_summary.json"', 1)
    txt = txt.replace("=== BANK-DROP WARM-GRID B=111 V91-10-WIRED", "=== BANK-DROP WARM-GRID (9,111,C=48) V91-10-WIRED", 1)
    txt = txt.replace("N = 76; Rt, Bt, Ct = 9, 111, 46;", "N = 76; Rt, Bt, Ct = 9, 111, 48;", 1)
    # Use 2 unfrozen interior banks per r (18 banks = 288 free vecs -> 711 locked = ~78% wt!)
    txt = txt.replace(
        "unfreeze_bs = {b_wts[1][0], b_wts[2][0], b_wts[3][0]}  # 3 lowest remaining full banks per r = 48 vecs/r (432 free!)",
        "unfreeze_bs = {b_wts[1][0], b_wts[2][0]}  # 2 lowest remaining full banks per r = 32 vecs/r (288 free!)",
        1,
    )
    # Initialize w_init[:, :, :46] from V91 lstsq and w_init[:, :, 46:48] with tiny random seed + W64_init padded to 48!
    old_winit = "        w_init[r] = np.linalg.solve(Pr @ Pr.T + 1e-8 * np.eye(Bt), Pr @ X_v91[r].T)"
    new_winit = (
        "        w_init[r, :, :46] = np.linalg.solve(Pr @ Pr.T + 1e-8 * np.eye(Bt), Pr @ X_v91[r].T)\n"
        "        rng_c = np.random.default_rng(100 + r)\n"
        "        w_init[r, :, 46:] = rng_c.normal(0.0, 2e-2, size=(Bt, Ct - 46))"
    )
    assert old_winit in txt, "old_winit not found"
    txt = txt.replace(old_winit, new_winit, 1)

    old_Wpad = "    e2_0, lh2_0 = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_init, W64_v91)"
    new_Wpad = (
        "    W64_init = np.zeros((Rt, Ct), dtype=np.float64)\n"
        "    W64_init[:, :46] = W64_v91\n"
        "    W64_init[:, 46:] = -0.5 * w_init[:, :, 46:].sum(axis=1)\n"
        "    e2_0, lh2_0 = eval_2b_np(u_flat.reshape(Rt, Bt, N), w_init, W64_init)"
    )
    assert old_Wpad in txt, "old_Wpad not found"
    txt = txt.replace(old_Wpad, new_Wpad, 1)
    txt = txt.replace("w_cur, W_cur = w_init.copy(), W64_v91.copy()", "w_cur, W_cur = w_init.copy(), W64_init.copy()", 1)
    txt = txt.replace("[bank {b_step:2d}/27", "[bank {b_step:2d}/18", 1)
    txt = txt.replace("cand_bankdrop_b111_w10.npz", "cand_bankdrop_b111_c48.npz", 1)
    txt = txt.replace("bankdrop_b111_w10", "bankdrop_b111_c48")
    txt = txt.replace("b111_w10", "b111_c48")

    kdir = EXP / "kaggle_jiyujia_bankdrop_b111_c48"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_bankdrop_b111_c48.py"
    kpath.write_text(txt)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-bankdrop-b111-c48-20261201",
        "title": "qcc-chem-bankdrop-b111-c48-20261201",
        "code_file": "run_bankdrop_b111_c48.py",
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

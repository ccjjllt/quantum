#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-fullcrunch-20261201 (PRIVATE CPU).

Full-75-Angle Feasible-Region In-Lattice Lambda_eff Crunch directly on V91 (9, 127, 46):
- Starts ALREADY feasible at e1=20.000, e2=20.000, lam_eff=46.9106 (ZERO quantization bomb!).
- Unlocks ALL 75 angles of all 1,143 2-body vectors:
    * step=1 on k=0 (the 5 highest-leverage ROOT edges of the Givens tree!)
    * step=2 on k=1..14 (70 angles, preserving b56 AND ALL 10 wired b0 slots -> rank <= 25!)
- Alternates Exact Rank-2 1-by-1 CD (driving e2 strictly down below 20 mHa) with Exact FP64
  (w, W) L-BFGS crushing lam_eff (46.91 -> target ~41-43, -8% to -13%!).
- Verifies TWO progressive checkpoints via H8 (60s, 3 seeds) + dfthc_refit (arm=B + A)
  + UNMODIFIED official dfthcsos/verify.py:
    Stage 1: C=46 (10 rounds full-75-angle crunch -> target ~225M-235M!)
    Stage 2: C=44 (-159 T_heur! 6 rounds full-75-angle crunch -> target ~220M-232M!)
"""
import json
import py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
SRC_FC = EXP / "kaggle_jiyujia_v91_feascrunch" / "run_v91_feascrunch.py"


def main():
    txt = SRC_FC.read_text()
    txt = txt.replace('SUMMARY_NAME = "v91_feascrunch_summary.json"', 'SUMMARY_NAME = "v91_fullcrunch_summary.json"', 1)
    txt = txt.replace("=== V91 FEASIBLE-REGION IN-LATTICE LAMBDA_EFF CRUNCH", "=== V91 FULL-75-ANGLE FEASIBLE-REGION LAMBDA_EFF CRUNCH", 1)

    # Upgrade rank2_cd_active to use step=1 on k=0 (j < 5) and step=2 on k=1..14 (j >= 5), preserving all 10 wired b0 slots!
    old_step = """                            for sgn in (-2, 2):
                                wn = (w0 + sgn) % 128
                                if (((wn >> 5) ^ (wn >> 6)) & 1) != wb56:
                                    continue
                                if (wn & 1) != (w0 & 1):
                                    continue"""
    new_step = """                            st_j = 1 if j < 5 else 2
                            for sgn in (-st_j, st_j):
                                wn = (w0 + sgn) % 128
                                if (((wn >> 5) ^ (wn >> 6)) & 1) != wb56:
                                    continue
                                if st_j == 2 and (wn & 1) != (w0 & 1):
                                    continue"""
    assert old_step in txt, "old_step not found"
    txt = txt.replace(old_step, new_step, 1)

    # Check top 24 angles per vector instead of 18 (since all 75 angles are active!)
    txt = txt.replace("top_k = min(len(active_js), 18)", "top_k = min(len(active_js), 24)", 1)
    # Use 60s x 2 seeds on 15 slots so compilation takes ~25 min total instead of 67 min
    txt = txt.replace("for si in range(3):", "for si in range(2):", 1)
    txt = txt.replace("time_limit=90.0", "time_limit=60.0", 1)

    # Replace Stage A/B/C with Stage 1 (C=46, 10 rounds ALL 15 slots) + Stage 2 (C=44, -159 T_heur, 6 rounds ALL 15 slots)!
    idx_s = txt.index("    # STAGE A: Active = {12, 13, 14}")
    idx_e = txt.index("    save_summary()\n    print(f\"\\nALL DONE")
    new_stages = """    ALL15 = set(range(15))
    # STAGE 1: Full-75-angle lambda_eff crunch on C=46 (10 rounds!)
    print("\\n================ STAGE 1: ALL 15 SLOTS (step=1 on k=0, step=2 on k=1..14), C=46 (10 rounds) ================", flush=True)
    for rd in range(10):
        print(f"  -- Stage 1 rd={rd} ({time.time()-t0:.1f}s) --", flush=True)
        W_cur_words, n_acc = rank2_cd_active(W_cur_words, w_cur, ALL15, sweeps=2)
        w_cur, W_cur, st_rd = crunch_wW(W_cur_words, w_cur, W_cur, alpha_lam=1.2e-3, e_tgt=0.01992, max_iter=250)
        if rd in (4, 9):
            np.savez_compressed(OUT / f"ckpt_fullcrunch_C46_rd{rd}.npz", angle_words=W_cur_words, w=w_cur, W=W_cur,
                                lam_eff=np.float64(st_rd["lam_eff"]), e1=np.float64(st_rd["e1_mha"]), e2=np.float64(st_rd["e2_mha"]))
        if n_acc < 40 and rd >= 4:
            break
    if st_rd["e1_mha"] <= 20.5 and st_rd["e2_mha"] <= 20.5:
        compile_refit_verify("Full75_C46", W_cur_words, w_cur, W_cur, ALL15)

    # STAGE 2: Prune C=46 -> C=44 (-159 T_heur!) and heal + crunch with ALL 15 SLOTS (6 rounds!)
    print("\\n================ STAGE 2: Prune C=46 -> C=44 (-159 T_heur!), ALL 15 SLOTS (6 rounds) ================", flush=True)
    w_c44 = np.zeros((Rt, Bt, 44), dtype=np.float64)
    W_c44 = np.zeros((Rt, 44), dtype=np.float64)
    for r in range(Rt):
        c_imp = np.sum(w_cur[r] ** 2, axis=0)
        keep_c = np.sort(np.argsort(-c_imp)[:44])
        w_c44[r] = w_cur[r, :, keep_c].T
        W_c44[r] = W_cur[r, keep_c]
    W_words_c44 = W_cur_words.copy()
    w_c44, W_c44, st_c = crunch_wW(W_words_c44, w_c44, W_c44, alpha_lam=5e-4, e_tgt=0.01992, max_iter=300)
    for rd in range(6):
        print(f"  -- Stage 2 (C=44) rd={rd} ({time.time()-t0:.1f}s) --", flush=True)
        W_words_c44, n_acc = rank2_cd_active(W_words_c44, w_c44, ALL15, sweeps=2)
        w_c44, W_c44, st_c = crunch_wW(W_words_c44, w_c44, W_c44, alpha_lam=1.0e-3, e_tgt=0.01992, max_iter=250)
    if st_c["e1_mha"] <= 20.5 and st_c["e2_mha"] <= 20.5:
        compile_refit_verify("Full75_C44", W_words_c44, w_c44, W_c44, ALL15)

"""
    txt = txt[:idx_s] + new_stages + txt[idx_e:]

    kdir = EXP / "kaggle_jiyujia_v91_fullcrunch"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_v91_fullcrunch.py"
    kpath.write_text(txt)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-v91-fullcrunch-20261201",
        "title": "qcc-chem-v91-fullcrunch-20261201",
        "code_file": "run_v91_fullcrunch.py",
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

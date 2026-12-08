#!/usr/bin/env python3
"""Build 2 concurrent PRIVATE Kaggle CPU kernels with C^infty-Smooth FP32->FP64 L-BFGS (ZERO relu/abs kinks!):

1. kaggle_v91_prune_smooth (jiyujia/qcc-chem-v91-prune-smooth-20261201):
     Pruned V91 shapes starting ALREADY inside V91's exact 9-block, lam_h2~277 basin!
       - P1_R9_B111_C46 (A=1075, H=68, T_heur=6054 (-446 T!), sp5=+16 -> -4.8% b0W / -6.9% wired!)
       - P2_R9_B105_C46 (A=1021, SEL=10!, H=64, T_heur=6042 (-458 T!), sp5=+20 -> -2.1% UNW / -8.0% b0W!)
       - P3_R9_B120_C46 (A=1156, H=73, T_heur=6486, sp5=+11, Step-0 e2=273 mHa!)

2. kaggle_smooth_monster (jiyujia/qcc-chem-smooth-monster-20261201):
     Warm-started DIRECTLY from jiyujia/qcc-chem-gpu-monster-20261201 checkpoints (mounted at /kaggle/input/),
     removing the non-smooth abs()/relu(lam_h2-270) wall that choked gpu-monster at 38-43 mHa!
       - SM1_R14_B79_C31 (resumes from G6_R14_B79_C31_cont.npz @ 38.40 mHa -> B=79>76, -2.3% UNW / -8.7% b0W!)
       - SM2_R18_B63_C26 (resumes from G3_R18_B63_C26_cont.npz @ 40.75 mHa -> Q=389, -7.4% UNW / -13.5% b0W!)
       - SM3_R18_B63_C24 (resumes from G1_R18_B63_C24_cont.npz @ 43.03 mHa -> Q=387, -9.2% UNW / -15.3% b0W!)
"""
import json
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
base_src = (EXP / "kaggle_gpu_b79_95" / "run_gpu_b79_95.py").read_text()

# Kernel A: V91-pruned cliff shapes on CPU (2000 FP32 Adam + 2000 FP32 L-BFGS alpha=0 + 1800 FP32 L-BFGS smooth alpha + 450 FP64 L-BFGS)
src_a = base_src.replace("gpu_b79_95_summary.json", "v91_prune_smooth_summary.json")
src_a = src_a.replace("run_lbfgs_phase(u_cur, w_cur, W_cur, 0.0, 4000, False", "run_lbfgs_phase(u_cur, w_cur, W_cur, 0.0, 1800, False")
src_a = src_a.replace("run_lbfgs_phase(u_cur, w_cur, W_cur, alpha_use, 4000, False", "run_lbfgs_phase(u_cur, w_cur, W_cur, alpha_use, 1500, False")
src_a = src_a.replace("run_lbfgs_phase(u_cur, w_cur, W_cur, alpha_fp64, 650, True", "run_lbfgs_phase(u_cur, w_cur, W_cur, alpha_fp64, 450, True")
old_missions = """    MISSIONS = [
        ("S1_R9_B111_C46", 9, 111, 46, "v91_prune"),
        ("S2_R9_B105_C46", 9, 105, 46, "v91_prune"),
        ("S3_R14_B79_C31", 14, 79, 31, "chol"),
        ("S4_R12_B95_C36", 12, 95, 36, "chol"),
        ("S5_R18_B63_C24", 18, 63, 24, "chol"),
        ("S6_R18_B63_C26", 18, 63, 26, "chol"),
    ]"""
new_missions_a = """    MISSIONS = [
        ("P1_R9_B111_C46", 9, 111, 46, "v91_prune"),
        ("P2_R9_B105_C46", 9, 105, 46, "v91_prune"),
        ("P3_R9_B120_C46", 9, 120, 46, "v91_prune"),
    ]"""
assert old_missions in src_a
src_a = src_a.replace(old_missions, new_missions_a, 1)
# On CPU, skip extra 1B2 repeat if >28 only when needed; actually keep 1B2=1200 iters so it converges deep!
# Also for v91_prune, start_pure_adam=1200 is plenty since it starts at 273..857 mHa!
src_a = src_a.replace("adam_n = 2000", "adam_n = 1200")

kdir_a = EXP / "kaggle_v91_prune_smooth"
kdir_a.mkdir(parents=True, exist_ok=True)
(kdir_a / "run_v91_prune_smooth.py").write_text(src_a)
meta_a = {
    "id": "jiyujia/qcc-chem-v91-prune-smooth-20261201",
    "title": "qcc-chem-v91-prune-smooth-20261201",
    "code_file": "run_v91_prune_smooth.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": ["b05204047elias/vqcc-33-40-sota-deferred-phase-repair"],
}
(kdir_a / "kernel-metadata.json").write_text(json.dumps(meta_a, indent=2))
print(f"Wrote {kdir_a / 'run_v91_prune_smooth.py'} ({len(src_a):,} bytes)")

# Kernel B: Resume DIRECTLY from gpu-monster checkpoints (G6, G3, G1) with C^infty-smooth alpha=0 L-BFGS!
src_b = base_src.replace("gpu_b79_95_summary.json", "smooth_monster_summary.json")
src_b = src_b.replace("run_lbfgs_phase(u_cur, w_cur, W_cur, 0.0, 4000, False", "run_lbfgs_phase(u_cur, w_cur, W_cur, 0.0, 2200, False")
src_b = src_b.replace("run_lbfgs_phase(u_cur, w_cur, W_cur, alpha_use, 4000, False", "run_lbfgs_phase(u_cur, w_cur, W_cur, alpha_use, 1500, False")
src_b = src_b.replace("run_lbfgs_phase(u_cur, w_cur, W_cur, alpha_fp64, 650, True", "run_lbfgs_phase(u_cur, w_cur, W_cur, alpha_fp64, 450, True")
new_missions_b = """    MISSIONS = [
        ("SM1_R14_B79_C31", 14, 79, 31, "ckpt:G6_R14_B79_C31_cont.npz"),
        ("SM2_R18_B63_C26", 18, 63, 26, "ckpt:G3_R18_B63_C26_cont.npz"),
        ("SM3_R18_B63_C24", 18, 63, 24, "ckpt:G1_R18_B63_C24_cont.npz"),
    ]"""
src_b = src_b.replace(old_missions, new_missions_b, 1)
old_branch = """        if mode == "v91_prune":
            u_ws, w_ws, W_ws = init_v91_pruned(Bt)
            adam_n = 2000
        else:
            u_ws, w_ws, W_ws = init_chol_clustered(Rt, Bt, Ct, seed=42)
            adam_n = 3000"""
new_branch = """        if mode == "v91_prune":
            u_ws, w_ws, W_ws = init_v91_pruned(Bt)
            adam_n = 1200
        elif mode.startswith("ckpt:"):
            fname = mode.split(":", 1)[1]
            cands = [
                Path("/kaggle/input/qcc-chem-gpu-monster-20261201") / fname,
                Path("/kaggle/input/notebooks/jiyujia/qcc-chem-gpu-monster-20261201") / fname,
            ]
            p_ck = next((p for p in cands if p.exists()), None)
            if p_ck is not None:
                print(f"  Resuming from GPU checkpoint {p_ck}!", flush=True)
                with np.load(p_ck) as d_ck:
                    u_ws = d_ck["u_2b"].astype(np.float64)
                    w_ws = d_ck["w"].astype(np.float64)
                    W_ws = d_ck["W"].astype(np.float64)
                adam_n = 200  # brief smooth warm-up, then straight to C^infty alpha=0 L-BFGS!
            else:
                print(f"  WARN: ckpt {fname} not found; falling back to chol init", flush=True)
                u_ws, w_ws, W_ws = init_chol_clustered(Rt, Bt, Ct, seed=42)
                adam_n = 2500
        else:
            u_ws, w_ws, W_ws = init_chol_clustered(Rt, Bt, Ct, seed=42)
            adam_n = 2500"""
assert old_branch in src_b
src_b = src_b.replace(old_branch, new_branch, 1)

kdir_b = EXP / "kaggle_smooth_monster"
kdir_b.mkdir(parents=True, exist_ok=True)
(kdir_b / "run_smooth_monster.py").write_text(src_b)
meta_b = {
    "id": "jiyujia/qcc-chem-smooth-monster-20261201",
    "title": "qcc-chem-smooth-monster-20261201",
    "code_file": "run_smooth_monster.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": [
        "b05204047elias/vqcc-33-40-sota-deferred-phase-repair",
        "jiyujia/qcc-chem-gpu-monster-20261201",
    ],
}
(kdir_b / "kernel-metadata.json").write_text(json.dumps(meta_b, indent=2))
print(f"Wrote {kdir_b / 'run_smooth_monster.py'} ({len(src_b):,} bytes)")

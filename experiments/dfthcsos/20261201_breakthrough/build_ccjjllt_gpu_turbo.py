#!/usr/bin/env python3
"""Build ccjjllt PRIVATE GPU kernel (Tesla T4 FP32-Turbo C^infty-Smooth L-BFGS, 32x faster than FP64!)

Runs 6 highest-leverage shapes with ZERO abs()/relu() kinks inside L-BFGS:
  1. S1_R9_B111_C46  (V91-pruned! A=1075, H=68, T_heur=6054 (-446 T!), sp5=+16 -> -4.8% b0W!)
  2. S2_R9_B105_C46  (V91-pruned! A=1021, SEL=10!, H=64, T_heur=6042 (-458 T!), sp5=+20 -> -2.1% UNW / -8.0% b0W!)
  3. S3_R14_B79_C31  (Pivoted-Cholesky! B=79>76, A=1182, H=74, T_heur=5278 (-1222 T!) -> -2.3% UNW / -8.7% b0W!)
  4. S4_R18_B63_C24  (Pivoted-Cholesky! A=1210, H=76, T_heur=4777 (-1723 T!), Q=387 (-18 Q!) -> -9.2% UNW / -15.3% b0W!)
  5. S5_R18_B63_C26  (Pivoted-Cholesky! RC=468, A=1210, H=76, T_heur=4962, Q=389 -> -7.4% UNW / -13.5% b0W!)
  6. S6_R12_B95_C36  (Pivoted-Cholesky! B=95>>76, RB=1140=V91, RC=432, T_heur=5730 -> -4.1% b0W!)
"""
import json
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
src = (EXP / "kaggle_gpu_b79_95" / "run_gpu_b79_95.py").read_text()

# Update summary filename, L-BFGS tolerances (prevent early FP32 exit!), and smart Stage 2/3 scheduling
src = src.replace("gpu_b79_95_summary.json", "gpu_turbo_v1_summary.json")
src = src.replace(
    'opt = torch.optim.LBFGS([Up, wp, Wp], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.35),\n                                    history_size=50, line_search_fn="strong_wolfe")',
    'opt = torch.optim.LBFGS([Up, wp, Wp], lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.35),\n                                    tolerance_grad=1e-10, tolerance_change=1e-12, history_size=50, line_search_fn="strong_wolfe")',
)
# Give 1B 5000 iters (and repeat if > 22 mHa!) and 1D 500 iters FP64 exact polish
src = src.replace("run_lbfgs_phase(u_cur, w_cur, W_cur, 0.0, 4000, False, \"1B-FP32-pure\")",
                  "run_lbfgs_phase(u_cur, w_cur, W_cur, 0.0, 5000, False, \"1B-FP32-pure\")")
src = src.replace("if e2_1b > 28.0:", "if e2_1b > 21.0:")
src = src.replace("run_lbfgs_phase(u_cur, w_cur, W_cur, alpha_fp64, 650, True",
                  "run_lbfgs_phase(u_cur, w_cur, W_cur, alpha_fp64, 500, True")
src = src.replace("adam_n = 2000", "adam_n = 1500")

# Reorder MISSIONS so S1 (9,111,46), S2 (9,105,46 sel=10), S3 (14,79,31), S4 (18,63,24), S5 (18,63,26), S6 (12,95,36) run in peak EV order!
old_m = """    MISSIONS = [
        ("S1_R9_B111_C46", 9, 111, 46, "v91_prune"),
        ("S2_R9_B105_C46", 9, 105, 46, "v91_prune"),
        ("S3_R14_B79_C31", 14, 79, 31, "chol"),
        ("S4_R12_B95_C36", 12, 95, 36, "chol"),
        ("S5_R18_B63_C24", 18, 63, 24, "chol"),
        ("S6_R18_B63_C26", 18, 63, 26, "chol"),
    ]"""
new_m = """    MISSIONS = [
        ("S1_R9_B111_C46", 9, 111, 46, "v91_prune", False),
        ("S2_R9_B105_C46", 9, 105, 46, "v91_prune", True),
        ("S3_R14_B79_C31", 14, 79, 31, "chol", True),
        ("S4_R18_B63_C24", 18, 63, 24, "chol", True),
        ("S5_R18_B63_C26", 18, 63, 26, "chol", True),
        ("S6_R12_B95_C36", 12, 95, 36, "chol", False),
    ]"""
assert old_m in src
src = src.replace(old_m, new_m, 1)

old_loop = """    for sname, Rt, Bt, Ct, mode in MISSIONS:"""
new_loop = """    for sname, Rt, Bt, Ct, mode, do_unw in MISSIONS:"""
assert old_loop in src
src = src.replace(old_loop, new_loop, 1)

old_s23 = """        # Stage 2: UNWIRED (b56-only) 7-bit PASS!
        W2_q = encode_with_g56_q7(u_c.reshape(Rt * Bt, N), addr_offset=N)
        W2_p, w_p, W_p = polish_2b_quantized_gpu(W2_q, w_c, W_c, step_lsb=1, rounds=5)
        W1_p = solve_1body(W2_p, w_p, W_p, wire_b0=False, sweeps=80)
        W_all = np.vstack([W1_p, W2_p])
        w_f, W_f, st_f = pull_wW_feasible_gpu(W_all, w_p, W_p, max_iter=350)
        if st_f["e2_mha"] < 21.5:
            best_verified = refit_compile_verify(f"{sname}_unw", W_all, w_f, W_f, best_verified, tried)

        # Stage 3: GPU FP32-Turbo b0-ONLY WIRED PASS (nout=25 via [8,8,9] -> another -6%!)
        if e2_c < 18.8:
            print(f"  [{sname}] Launching Stage 3 GPU-FP32 b0-ONLY wiring (cont e2={e2_c:.3f} mHa)...", flush=True)
            W2_w, w_w, W_w = wire_b0_only_gpu(u_c, w_c, W_c, sname)
            W1_w = solve_1body(W2_w, w_w, W_w, wire_b0=True, sweeps=80)
            W_all_w = np.vstack([W1_w, W2_w])
            w_fw, W_fw, st_fw = pull_wW_feasible_gpu(W_all_w, w_w, W_w, max_iter=350)
            if st_fw["e2_mha"] < 21.5:
                best_verified = refit_compile_verify(f"{sname}_b0w", W_all_w, w_fw, W_fw, best_verified, tried)"""

new_s23 = """        # Stage 2: UNWIRED (b56-only) 7-bit PASS (for shapes where even unwired beats V91!)
        if do_unw:
            W2_q = encode_with_g56_q7(u_c.reshape(Rt * Bt, N), addr_offset=N)
            W2_p, w_p, W_p = polish_2b_quantized_gpu(W2_q, w_c, W_c, step_lsb=1, rounds=5)
            W1_p = solve_1body(W2_p, w_p, W_p, wire_b0=False, sweeps=80)
            W_all = np.vstack([W1_p, W2_p])
            w_f, W_f, st_f = pull_wW_feasible_gpu(W_all, w_p, W_p, max_iter=350)
            if st_f["e2_mha"] < 21.5:
                best_verified = refit_compile_verify(f"{sname}_unw", W_all, w_f, W_f, best_verified, tried)

        # Stage 3: GPU FP32-Turbo b0-ONLY WIRED PASS (nout=25 via [8,8,9] -> -4.8%..-15.3%!)
        if e2_c < 20.0:
            print(f"  [{sname}] Launching Stage 3 GPU-FP32 b0-ONLY wiring (cont e2={e2_c:.3f} mHa)...", flush=True)
            W2_w, w_w, W_w = wire_b0_only_gpu(u_c, w_c, W_c, sname)
            W1_w = solve_1body(W2_w, w_w, W_w, wire_b0=True, sweeps=80)
            W_all_w = np.vstack([W1_w, W2_w])
            w_fw, W_fw, st_fw = pull_wW_feasible_gpu(W_all_w, w_w, W_w, max_iter=350)
            if st_fw["e2_mha"] < 21.5:
                best_verified = refit_compile_verify(f"{sname}_b0w", W_all_w, w_fw, W_fw, best_verified, tried)"""
assert old_s23 in src
src = src.replace(old_s23, new_s23, 1)

kdir = EXP / "kaggle_ccjjllt_gpu_turbo"
kdir.mkdir(parents=True, exist_ok=True)
(kdir / "run_gpu_turbo.py").write_text(src)
meta = {
    "id": "ccjjllt/qcc-chem-gpu-turbo-v1-20261201",
    "title": "qcc-chem-gpu-turbo-v1-20261201",
    "code_file": "run_gpu_turbo.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": ["b05204047elias/vqcc-33-40-sota-deferred-phase-repair"],
}
(kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(f"Wrote {kdir / 'run_gpu_turbo.py'} ({len(src):,} bytes)")

#!/usr/bin/env python3
"""Build Kaggle CPU kernel for Pivoted-Cholesky-Initialized High-RC B=63 Monsters!

Pivoted Cholesky of FeMoCo T_64 yields localized matrices with median 1%-rank = 26 (<< B=63)
and Step-0 clustered e2 = 1417 mHa (4x lower than global eigendecomp)!
Tests:
  - C1_R18_B63_C26 (RB=1134, RC=468, H=76, T_heur=4962, Q5=389 -> -7.4% UNW / -13.5% b0W!)
  - C2_R17_B63_C27 (RB=1071, RC=459, H=72, T_heur=4920, Q5=389 -> -9.9% UNW / -16.0% b0W!)
  - C3_R18_B63_C24 (RB=1134, RC=432, H=76, T_heur=4777, Q5=387 -> -9.2% UNW / -15.3% b0W!)
"""
import json
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
src = (EXP / "kaggle_m1_deep" / "run_monster.py").read_text()

# Swap SHAPES, SUMMARY_NAME, and init_from_v91_clustered -> Pivoted-Cholesky clustered init!
old_hdr_end = src.index("import base64")
hdr = src[:old_hdr_end]
body = src[old_hdr_end:]

hdr = hdr.replace('SUMMARY_NAME = "m1_deep_summary.json"', 'SUMMARY_NAME = "chol_b63_summary.json"')
hdr = hdr.replace(
    "SHAPES = [('M8_R18_B63_C25', 18, 63, 25), ('M6_R19_B63_C22', 19, 63, 22), ('M9_R16_B71_C27', 16, 71, 27)]",
    "SHAPES = [('C1_R18_B63_C26', 18, 63, 26), ('C2_R17_B63_C27', 17, 63, 27), ('C3_R18_B63_C24', 18, 63, 24)]",
)

old_init = """    def init_from_v91_clustered(Rt, Bt, Ct, seed=0):
        rng = np.random.default_rng(seed)
        K = Rt * Ct
        if K <= 414:
            ord_k = np.argsort(-np.sum(X_v91_flat ** 2, axis=1))[:K]
            X_tgt = X_v91_flat[ord_k].copy(); W_tgt = W_v91_flat[ord_k].copy()
        else:
            extra = K - 414
            X_ex = ec_res[:, pos_res[:extra]].T * np.sqrt(ev_res[pos_res[:extra]])[:, None]
            X_tgt = np.vstack([X_v91_flat, X_ex])
            W_tgt = np.concatenate([W_v91_flat, np.zeros(extra, dtype=np.float64)])"""

new_init = """    def _pivoted_chol(A_mat, K_max):
        n = A_mat.shape[0]
        diag = np.diag(A_mat).copy()
        L = np.zeros((K_max, n), dtype=np.float64)
        for k in range(K_max):
            p = int(np.argmax(diag))
            if diag[p] <= 1e-14: break
            v = A_mat[p].copy()
            if k > 0: v -= L[:k, p] @ L[:k]
            L[k] = v / np.sqrt(diag[p])
            diag -= L[k] ** 2
            diag[p] = 0.0
        return L

    L_CHOL_486 = _pivoted_chol(T_64, 486)

    def init_from_v91_clustered(Rt, Bt, Ct, seed=0):
        rng = np.random.default_rng(seed)
        K = Rt * Ct
        X_tgt = L_CHOL_486[:K].copy()
        W_tgt = np.zeros(K, dtype=np.float64)"""

assert old_init in body, "init block not found!"
body = body.replace(old_init, new_init, 1)

# Also set W_init = -0.5 * sum_b w_init (reduces initial lam_h2 cleanly!)
old_wret = "        return u_init, w_init, W_init"
new_wret = "        W_init = -0.5 * np.sum(w_init, axis=1)\n        return u_init, w_init, W_init"
assert old_wret in body, "wret not found!"
body = body.replace(old_wret, new_wret, 1)

kdir = EXP / "kaggle_chol_b63"
kdir.mkdir(parents=True, exist_ok=True)
full = hdr + body
(kdir / "run_chol_b63.py").write_text(full)
meta = {
    "id": "jiyujia/qcc-chem-chol-b63-20261201",
    "title": "qcc-chem-chol-b63-20261201",
    "code_file": "run_chol_b63.py",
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
(kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(f"Wrote {kdir / 'run_chol_b63.py'} ({len(full):,} bytes)")

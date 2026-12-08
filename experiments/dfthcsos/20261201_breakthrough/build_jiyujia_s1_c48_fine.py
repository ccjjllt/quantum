#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-s1-c48-fine-20261201 (PRIVATE CPU).

Fixes ALL 4 bottlenecks discovered from s1-unwired and v91-fullcrunch:
1. Embeds S1_R9_B111_C46_v2_cont.npz (18.2531 mHa, lam_h2=223.18!) and expands C=46 -> C=48
   (Q5=405 unchanged, T_heur=6194 (-306 T!), +18 extra rank-1 components -> cont_e2 ~ 15.5-16.5 mHa!).
2. INVERTED top-small / bottom-large progressive vector quantization schedule:
   - Top 80 heaviest vectors: lock ONLY 8/batch (~4% wt instead of 32.8%!) with 500 FP32 heal evals!
   - Next 120: 15/batch (400 evals), next 300: 30/batch (300 evals), bottom 499: 60/batch (250 evals).
   Prevents the Batch-1 +327 mHa grenade!
3. Uniform-per-slot Rank-2 1-by-1 CD screening (top-2 |grad| per slot across ALL 15 slots = 30 angles,
   so leaf slots k=10..14 are NEVER starved by high-curvature root slots k=0..3!).
4. Fixed KM_DIR sys.path for kickmix.Circuit + V91 1b warmstart + H8 + dfthc_refit (B+A) + official verify.py!
"""
import base64
import gzip
import io
import json
import py_compile
from pathlib import Path
import numpy as np

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
ART = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/gpu_turbo_v2_out")
V3_SCRIPT = EXP / "kaggle_ccjjllt_gpu_turbo_v3" / "run_gpu_turbo_v3.py"


def encode_ckpt_f32(npz_path: Path) -> str:
    z = np.load(npz_path)
    buf = io.BytesIO()
    np.savez(buf, u_2b=z["u_2b"].astype(np.float32), w=z["w"].astype(np.float32), W=z["W"].astype(np.float32))
    return base64.b64encode(gzip.compress(buf.getvalue(), compresslevel=9)).decode("ascii")


def main():
    txt = V3_SCRIPT.read_text()
    ckpt_name = "S1_R9_B111_C46_v2_cont.npz"
    b64_ckpt = encode_ckpt_f32(ART / ckpt_name)

    header = (
        f'CKPT_NAME = "{ckpt_name}"\n'
        f'B64_CKPT = "{b64_ckpt}"\n'
    )
    txt = header + txt
    txt = txt.replace('SUMMARY_NAME = "gpu_turbo_v3_summary.json"', 'SUMMARY_NAME = "s1_c48_fine_summary.json"', 1)
    txt = txt.replace(
        '    OUT.mkdir(parents=True, exist_ok=True)\n',
        '    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / CKPT_NAME).write_bytes(gzip.decompress(base64.b64decode(B64_CKPT)))\n',
        1,
    )

    # Fix 1: KM_DIR for kickmix.Circuit
    old_km = "    sys.path.insert(0, str(VERIF_DIR))\n\n    import kickmix"
    new_km = (
        "    sys.path.insert(0, str(VERIF_DIR))\n"
        "    km_hits = sorted(glob.glob(str(VERIF_DIR.parent) + '/**/kickmix*.so', recursive=True))\n"
        "    KM_DIR = Path(km_hits[0]).parent if km_hits else None\n"
        "    if KM_DIR is not None:\n"
        "        sys.path.insert(0, str(KM_DIR))\n\n"
        "    import kickmix\n"
        "    print(f'  kickmix loaded from: {getattr(kickmix, \"__file__\", KM_DIR)}', flush=True)\n"
        "    assert hasattr(kickmix, 'Circuit'), f'kickmix missing Circuit! KM_DIR={KM_DIR}'"
    )
    assert old_km in txt, "old_km not found"
    txt = txt.replace(old_km, new_km, 1)

    # Fix 2: INVERTED top-small / bottom-large progressive schedule!
    old_sched = """            is_gpu = (DEV.type == "cuda")
            if n_rem > 400:
                k_batch, heal_ev = 60, (450 if is_gpu else 260)
            elif n_rem > 200:
                k_batch, heal_ev = 40, (550 if is_gpu else 320)
            elif n_rem > 80:
                k_batch, heal_ev = 25, (600 if is_gpu else 380)
            elif n_rem > 20:
                k_batch, heal_ev = 15, (650 if is_gpu else 420)
            else:
                k_batch, heal_ev = n_rem, 0"""
    new_sched = """            n_locked = N2 - n_rem
            if n_locked < 80:
                k_batch, heal_ev = min(8, n_rem), 500
            elif n_locked < 200:
                k_batch, heal_ev = min(15, n_rem), 400
            elif n_locked < 500:
                k_batch, heal_ev = min(30, n_rem), 300
            elif n_rem > 45:
                k_batch, heal_ev = min(60, n_rem), 250
            else:
                k_batch, heal_ev = n_rem, 0"""
    assert old_sched in txt, "old_sched not found"
    txt = txt.replace(old_sched, new_sched, 1)

    # Fix 3: Uniform-per-slot Rank-2 CD screening (top-2 per slot across all 15 slots = 30 angles!)
    old_jlist = "                        j_list = range(N - 1) if g_abs is None else np.argsort(-g_abs[idx])[:top_ang_k]"
    new_jlist = (
        "                        if g_abs is None:\n"
        "                            j_list = range(N - 1)\n"
        "                        else:\n"
        "                            j_list = [5 * _k + int(_s) for _k in range(15) for _s in np.argsort(-g_abs[idx, 5*_k:5*_k+5])[:2]]"
    )
    assert old_jlist in txt, "old_jlist not found"
    txt = txt.replace(old_jlist, new_jlist, 1)

    # Fix 4: Load S1 (9, 111, 46) checkpoint and expand C=46 -> C=48 (+18 rank-1 terms, Q5=405 unchanged!)
    old_load = """    def load_cont(path, Rt, Bt, Ct):
        z = np.load(path)
        u = np.ascontiguousarray(z["u_2b"], dtype=np.float64)
        w = np.ascontiguousarray(z["w"], dtype=np.float64)
        W = np.ascontiguousarray(z["W"], dtype=np.float64)
        if u.shape != (Rt, Bt, N) or w.shape != (Rt, Bt, Ct) or W.shape != (Rt, Ct):
            raise ValueError(f"shape mismatch in {path}: u{u.shape} w{w.shape} W{W.shape}")
        u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        return u, w, W"""
    new_load = """    def load_cont(path, Rt, Bt, Ct):
        z = np.load(path)
        u = np.ascontiguousarray(z["u_2b"], dtype=np.float64)
        w_in = np.ascontiguousarray(z["w"], dtype=np.float64)
        W_in = np.ascontiguousarray(z["W"], dtype=np.float64)
        if u.shape != (Rt, Bt, N):
            raise ValueError(f"u shape mismatch in {path}: {u.shape}")
        if w_in.shape[2] < Ct:
            C0 = w_in.shape[2]
            w = np.zeros((Rt, Bt, Ct), dtype=np.float64)
            W = np.zeros((Rt, Ct), dtype=np.float64)
            w[:, :, :C0] = w_in; W[:, :C0] = W_in
            rng_p = np.random.default_rng(42)
            w[:, :, C0:] = rng_p.normal(0.0, 2e-2, size=(Rt, Bt, Ct - C0))
            W[:, C0:] = -0.5 * w[:, :, C0:].sum(axis=1)
        else:
            w, W = w_in, W_in
        u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        return u, w, W"""
    assert old_load in txt, "old_load not found"
    txt = txt.replace(old_load, new_load, 1)

    # Replace MISSIONS with S1_R9_B111_C48 (2200 FP32 L-BFGS warmup -> unwired_q7!)
    idx_m = txt.index("    MISSIONS = [")
    idx_m_end = txt.index("    best_verified = None", idx_m)
    new_missions = """    MISSIONS = [
        dict(
            name="S1_R9_B111_C48", Rt=9, Bt=111, Ct=48,
            ckpt="S1_R9_B111_C46_v2_cont.npz", out="S1_R9_B111_C48_cont.npz",
            cont_blocks=[
                (("c", 3e-8), 2200),
            ],
            fp64_evals=0,
            modes=[
                ("unwired_q7", set(), 5, False),
            ],
            note="S1 expanded C=46->48 (Q5=405, T_heur=6194) + fine top-8 inverted schedule",
        ),
    ]

"""
    txt = txt[:idx_m] + new_missions + txt[idx_m_end:]

    # Also use all 3 seeds in compile_loaders for lowest H8 T on H=68
    txt = txt.replace('best_t = int(st_h8["toffolis"])\n                        best_kmx = kmx_txt\n                        break',
                      'best_t = int(st_h8["toffolis"])\n                        best_kmx = kmx_txt', 1)

    kdir = EXP / "kaggle_jiyujia_s1_c48_fine"
    kdir.mkdir(parents=True, exist_ok=True)
    kpath = kdir / "run_s1_c48_fine.py"
    kpath.write_text(txt)
    py_compile.compile(str(kpath), doraise=True)
    meta = {
        "id": "jiyujia/qcc-chem-s1-c48-fine-20261201",
        "title": "qcc-chem-s1-c48-fine-20261201",
        "code_file": "run_s1_c48_fine.py",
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

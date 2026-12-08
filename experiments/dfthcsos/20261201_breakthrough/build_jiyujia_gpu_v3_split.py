#!/usr/bin/env python3
"""Build split jiyujia PRIVATE GPU kernels (S1, S2, S6) from build_ccjjllt_gpu_turbo_v3.py.

Each kernel embeds its own float32 gzipped checkpoint (< 650 KB) and mounts ONLY
jiyujia/qcc-chem-v91-prune-c-20261201 for v91_base/submission.npz.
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

TARGETS = [
    ("s1", "S1_R9_B111_C46", "S1_R9_B111_C46_v2_cont.npz", "jiyujia/qcc-chem-gpu-s1-v3-20261201"),
    ("s2", "S2_R9_B105_C46", "S2_R9_B105_C46_v2_cont.npz", "jiyujia/qcc-chem-gpu-s2-v3-20261201"),
    ("s6", "S6_R12_B95_C36", "S6_R12_B95_C36_v2_cont.npz", "jiyujia/qcc-chem-gpu-s6-v3-20261201"),
]


def encode_ckpt_f32(npz_path: Path) -> str:
    z = np.load(npz_path)
    buf = io.BytesIO()
    np.savez(
        buf,
        u_2b=z["u_2b"].astype(np.float32),
        w=z["w"].astype(np.float32),
        W=z["W"].astype(np.float32),
    )
    return base64.b64encode(gzip.compress(buf.getvalue(), compresslevel=9)).decode("ascii")


def main():
    base_txt = V3_SCRIPT.read_text()
    marker_out = '    OUT.mkdir(parents=True, exist_ok=True)\n'
    marker_loop = '    for spec in MISSIONS:\n'
    assert marker_out in base_txt, "missing OUT.mkdir marker"
    assert marker_loop in base_txt, "missing MISSIONS loop marker"

    for short, mname, ckpt_name, kid in TARGETS:
        b64_ckpt = encode_ckpt_f32(ART / ckpt_name)
        header = (
            f'CKPT_NAME = "{ckpt_name}"\n'
            f'ONLY_MISSION = "{mname}"\n'
            f'B64_CKPT = "{b64_ckpt}"\n'
        )
        txt = header + base_txt
        txt = txt.replace(
            'SUMMARY_NAME = "gpu_turbo_v3_summary.json"',
            f'SUMMARY_NAME = "gpu_{short}_v3_summary.json"',
            1,
        )
        txt = txt.replace(
            marker_out,
            marker_out + '    (OUT / CKPT_NAME).write_bytes(gzip.decompress(base64.b64decode(B64_CKPT)))\n',
            1,
        )
        txt = txt.replace(
            marker_loop,
            '    MISSIONS = [m for m in MISSIONS if m["name"] == ONLY_MISSION]\n' + marker_loop,
            1,
        )

        kdir = EXP / f"kaggle_jiyujia_gpu_{short}_v3"
        kdir.mkdir(parents=True, exist_ok=True)
        code_file = f"run_gpu_{short}_v3.py"
        kpath = kdir / code_file
        kpath.write_text(txt)
        py_compile.compile(str(kpath), doraise=True)
        meta = {
            "id": kid,
            "title": kid.split("/", 1)[1],
            "code_file": code_file,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": [],
            "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
            "kernel_sources": [
                "jiyujia/qcc-chem-v91-prune-c-20261201",
            ],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"Built {kid}: {kpath.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()

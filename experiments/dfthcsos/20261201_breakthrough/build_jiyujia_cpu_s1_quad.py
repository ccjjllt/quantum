#!/usr/bin/env python3
"""Build 4 parallel jiyujia PRIVATE CPU kernels for S1_R9_B111_C46 (18.2531 mHa, lam_h2=223.18):
  1. jiyujia/qcc-chem-s1-unwired-20261201  (unwired_q7, J=5)
  2. jiyujia/qcc-chem-s1-v91w10-20261201   (v91_10_b0, J=5, 0 edits to W_v91[:76])
  3. jiyujia/qcc-chem-s1-all14-20261201    (all14_b0, J=5)
  4. jiyujia/qcc-chem-s1-j6-20261201       (all11_b0_J6 + unwired_J6 fallback, native J=6)
Each embeds float32 gzipped S1_R9_B111_C46_v2_cont.npz (~617 KB) and mounts ONLY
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

JOBS = [
    ("unwired", ["unwired_q7"], "jiyujia/qcc-chem-s1-unwired-20261201"),
    ("v91w10", ["v91_10_b0"], "jiyujia/qcc-chem-s1-v91w10-20261201"),
    ("all14", ["all14_b0"], "jiyujia/qcc-chem-s1-all14-20261201"),
    ("j6", ["all11_b0_J6", "unwired_J6"], "jiyujia/qcc-chem-s1-j6-20261201"),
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
    ckpt_name = "S1_R9_B111_C46_v2_cont.npz"
    b64_ckpt = encode_ckpt_f32(ART / ckpt_name)
    marker_out = '    OUT.mkdir(parents=True, exist_ok=True)\n'
    marker_loop = '    for spec in MISSIONS:\n'
    assert marker_out in base_txt and marker_loop in base_txt

    for short, keep_modes, kid in JOBS:
        header = (
            f'CKPT_NAME = "{ckpt_name}"\n'
            f'ONLY_MISSION = "S1_R9_B111_C46"\n'
            f'ONLY_MODES = {keep_modes!r}\n'
            f'B64_CKPT = "{b64_ckpt}"\n'
        )
        txt = header + base_txt
        txt = txt.replace(
            'SUMMARY_NAME = "gpu_turbo_v3_summary.json"',
            f'SUMMARY_NAME = "s1_{short}_summary.json"',
            1,
        )
        txt = txt.replace(
            marker_out,
            marker_out + '    (OUT / CKPT_NAME).write_bytes(gzip.decompress(base64.b64decode(B64_CKPT)))\n',
            1,
        )
        filter_code = (
            '    MISSIONS = [m for m in MISSIONS if m["name"] == ONLY_MISSION]\n'
            '    for _m in MISSIONS:\n'
            '        _m["modes"] = [md for md in _m["modes"] if md[0] in ONLY_MODES]\n'
        )
        txt = txt.replace(marker_loop, filter_code + marker_loop, 1)

        kdir = EXP / f"kaggle_jiyujia_s1_{short}"
        kdir.mkdir(parents=True, exist_ok=True)
        code_file = f"run_s1_{short}.py"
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
        print(f"Built {kid}: {kpath.stat().st_size:,} bytes (modes={keep_modes})")


if __name__ == "__main__":
    main()

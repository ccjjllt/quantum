#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-k13-5grp-1t-20261203: C99+OpenMP 5-group 1t solver on k=13 (206->205T)."""
import base64
import io
import json
import lzma
import py_compile
import tarfile
import zipfile
from pathlib import Path

BASE = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
ZIP_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261203_v91_affine_stage_b/v91_affine_cpu.zip")
K14_MOD = BASE / "k14_deadplant.py"
FG_MOD = BASE / "fivegroup_1t_solver.py"

py_compile.compile(str(K14_MOD), doraise=True)
py_compile.compile(str(FG_MOD), doraise=True)

WANT_FROM_ZIP = [
    "affine_stage_b.py",
    "evidence.py",
    "h8_standalone_brot.py",
    "h9_drop.py",
    "loader_emit.py",
    "loader_lift.py",
    "mu_search.py",
    "no_pfix.py",
    "qv2_dead_mask.npy",
    "ir/angle_k_9.ir.json",
    "ir/angle_k_10.ir.json",
    "ir/angle_k_13.ir.json",
    "ir/angle_k_14.ir.json",
]

buf = io.BytesIO()
with zipfile.ZipFile(ZIP_PATH) as z, tarfile.open(fileobj=buf, mode="w") as tf:
    for name in WANT_FROM_ZIP:
        data = z.read(name)
        ti = tarfile.TarInfo(name=name)
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    for mod in (K14_MOD, FG_MOD):
        b = mod.read_bytes()
        ti = tarfile.TarInfo(name=mod.name)
        ti.size = len(b)
        tf.addfile(ti, io.BytesIO(b))

xz_bytes = lzma.compress(buf.getvalue(), preset=6)
b64_str = base64.b64encode(xz_bytes).decode("ascii")
print(f"k13_5grp bundle tar={len(buf.getvalue())/1024:.1f} KB, xz={len(xz_bytes)/1024:.1f} KB, b64={len(b64_str)/1024:.1f} KB")

SCRIPT_TMPL = '''#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-k13-5grp-1t-20261203: C99+OpenMP 5-group 1t Stage-B solver on k=13 (206->205T, -37,998 pts!)."""
import base64
import glob
import io
import json
import lzma
import os
import shutil
import sys
import tarfile
import time
import types
from pathlib import Path

B64_BUNDLE = "__B64_BUNDLE__"


def find_verif_dir() -> Path:
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/verifiers"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation/verifiers"),
    ):
        if (p / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    if hits:
        return Path(hits[0]).parent.parent
    raise FileNotFoundError("verifiers not found")


def find_km_dir(verif_dir: Path) -> Path:
    for d in (
        verif_dir.parent / "kickmix",
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/kickmix"),
    ):
        if d.is_dir():
            return d
    hits = sorted(glob.glob(str(verif_dir.parent) + "/**/kickmix*.so", recursive=True))
    if hits:
        return Path(hits[0]).parent
    raise FileNotFoundError("kickmix not found")


def find_v91_dir() -> Path:
    for pat in (
        "/kaggle/input/notebooks/jiyujia/qcc-chem-v91-prune-c-20261201/v91_base",
        "/kaggle/input/**/v91_base",
    ):
        for h in sorted(glob.glob(pat, recursive=True)):
            hp = Path(h)
            if (hp / "submission.npz").is_file() and (hp / "angle_k_0.kmb").is_file():
                return hp
    raise FileNotFoundError("v91_base not found")


def main():
    t0 = time.time()
    verif_dir = find_verif_dir()
    km_dir = find_km_dir(verif_dir)
    v91_dir = find_v91_dir()
    for p in (str(km_dir), str(verif_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    work_dir = Path("/tmp/v91_fg1t_work")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    raw_tar = lzma.decompress(base64.b64decode(B64_BUNDLE))
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        tf.extractall(work_dir)
    sys.path.insert(0, str(work_dir))

    print(f"CPUs={os.cpu_count()} VERIF={verif_dir} V91={v91_dir} WORK={work_dir}", flush=True)
    import fivegroup_1t_solver as FG

    # 1. Quick 1-second bit-exact selftest on k=14 col=6 + throughput check!
    FG.selftest_k14(work_dir, v91_dir / "submission.npz")

    # 2. Launch full C99+OpenMP 5-group 1t search on k=13 (206 -> 205 T)!
    out_dir = Path("/kaggle/working/k13_5grp_1t_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    res = FG.solve_slot_5group_1t(
        work_dir,
        v91_dir / "submission.npz",
        out_dir,
        k=13,
        tm_list=[[0x1D2F4F], [0x744411], [0x696B5E]],
        time_limit_s=14400.0,
        per_tm_s=3600.0,
        seed=1301,
    )
    summary = dict(k=13, result=res, elapsed_s=round(time.time() - t0, 1))
    (Path("/kaggle/working") / "k13_5grp_1t_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"ALL DONE in {time.time()-t0:.1f}s! result={res is not None}", flush=True)


if __name__ == "__main__":
    main()
'''

kdir = BASE / "kaggle_jiyujia_v91_k13_5grp_1t"
kdir.mkdir(parents=True, exist_ok=True)
script_path = kdir / "run_k13_5grp_1t.py"
script_path.write_text(SCRIPT_TMPL.replace("__B64_BUNDLE__", b64_str))
py_compile.compile(str(script_path), doraise=True)

meta = {
    "id": "jiyujia/qcc-chem-v91-k13-5grp-1t-20261203",
    "title": "qcc-chem-v91-k13-5grp-1t-20261203",
    "code_file": "run_k13_5grp_1t.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": ["jiyujia/qcc-chem-v91-prune-c-20261201"],
    "model_sources": [],
}
(kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print(f"Built {script_path} ({script_path.stat().st_size/1024:.1f} KB)")

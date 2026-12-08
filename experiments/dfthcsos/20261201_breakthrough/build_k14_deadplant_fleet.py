#!/usr/bin/env python3
"""Build jiyujia + ccjjllt Kaggle PRIVATE CPU kernels for k=14 isolated dead-word equation planting."""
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

py_compile.compile(str(K14_MOD), doraise=True)

# Pack all needed python modules + qv2_dead_mask.npy + ir/angle_k_{12,13,14}.ir.json + k14_deadplant.py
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
    "ir/angle_k_12.ir.json",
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
    k14_bytes = K14_MOD.read_bytes()
    ti = tarfile.TarInfo(name="k14_deadplant.py")
    ti.size = len(k14_bytes)
    tf.addfile(ti, io.BytesIO(k14_bytes))

xz_bytes = lzma.compress(buf.getvalue(), preset=6)
b64_str = base64.b64encode(xz_bytes).decode("ascii")
print(f"k14 bundle tar={len(buf.getvalue())/1024:.1f} KB, xz={len(xz_bytes)/1024:.1f} KB, b64={len(b64_str)/1024:.1f} KB")

TEMPLATE = '''#!/usr/bin/env python3
"""{slug}: Zero-Chemistry-Error k=14 Isolated Dead-Word Equation Planting + Affine/Stock Stage B."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import base64
import glob
import io
import json
import lzma
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

MODE = {mode!r}
SUMMARY_NAME = {summary_name!r}
V91_SCORE = 249036178.11
WORK_TMP = Path("/tmp/v91_k14_work")
OUT = Path("/kaggle/working")
B64_BUNDLE = "{b64_str}"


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
    raise FileNotFoundError("verifiers/dfthcsos/verify.py not found")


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
        "/kaggle/input/notebooks/ccjjllt/qcc-chem-gpu-turbo-v2-20261201/v91_base",
        "/kaggle/input/**/v91_base",
    ):
        for h in sorted(glob.glob(pat, recursive=True)):
            hp = Path(h)
            if (hp / "submission.npz").is_file() and (hp / "angle_k_0.kmb").is_file():
                return hp
    raise FileNotFoundError("v91_base with submission.npz + angle_k_0..14.kmb not found")


def extract_bundle(v91_dir: Path):
    if WORK_TMP.exists():
        shutil.rmtree(WORK_TMP)
    WORK_TMP.mkdir(parents=True, exist_ok=True)
    raw = lzma.decompress(base64.b64decode(B64_BUNDLE))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r") as tf:
        tf.extractall(WORK_TMP)
    shutil.copytree(v91_dir, WORK_TMP / "family")


def main():
    t0 = time.time()
    verif_dir = find_verif_dir()
    km_dir = find_km_dir(verif_dir)
    v91_dir = find_v91_dir()
    extract_bundle(v91_dir)
    print(f"MODE={{MODE}}\\nVERIF_DIR={{verif_dir}}\\nKM_DIR={{km_dir}}\\nV91_DIR={{v91_dir}}", flush=True)

    for p in (str(WORK_TMP), str(km_dir), str(verif_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    env = os.environ.copy()
    env["PYTHONPATH"] = ":".join([str(WORK_TMP), str(km_dir), str(verif_dir), env.get("PYTHONPATH", "")])

    import dfthcsos.verify as V

    best_verified = None
    verified_wins = []
    waves = []

    def save_summary():
        (OUT / SUMMARY_NAME).write_text(json.dumps(dict(
            mode=MODE,
            best_verified=best_verified,
            verified_wins=verified_wins,
            waves=waves,
            elapsed_s=round(time.time() - t0, 2),
        ), indent=2, default=str))

    def official_verify(tag, fam_dir):
        nonlocal best_verified
        res = V.verify(str(fam_dir))
        out = {{}}
        for kk, vv in res.items():
            if isinstance(vv, (np.floating, np.integer)):
                out[kk] = vv.item()
            elif isinstance(vv, dict):
                out[kk] = {{k2: (v2.item() if isinstance(v2, (np.floating, np.integer)) else v2) for k2, v2 in vv.items()}}
            else:
                out[kk] = vv
        (OUT / f"official_{{tag}}.json").write_text(json.dumps(out, indent=2, default=str))
        score = out.get("score")
        delta = None if score is None else float(score) - V91_SCORE
        print(f"  *** OFFICIAL VERIFY [{{tag}}]: status={{out.get('status')}} score={{score}} delta={{delta}} lam_eff={{out.get('lambda_eff')}} T={{out.get('toffoli_count')}} Q={{out.get('num_qubits')}} ***", flush=True)
        if out.get("status") == "PASS" and score is not None:
            verified_wins.append(dict(tag=tag, score=score, delta=delta, toffoli_count=out.get("toffoli_count"),
                                      num_qubits=out.get("num_qubits"), lambda_eff=out.get("lambda_eff"),
                                      metrics=out.get("metrics"), resources=out.get("resources")))
            if float(score) < V91_SCORE:
                pdir = OUT / f"pass_{{tag}}"
                if pdir.exists():
                    shutil.rmtree(pdir)
                shutil.copytree(fam_dir, pdir)
            if best_verified is None or float(score) < float(best_verified["score"]):
                best_verified = {{**out, "tag": tag}}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(fam_dir, bdir)
                print(f"  *** NEW BEST VERIFIED {{float(score):,.2f}} -> {{bdir}} ***", flush=True)
        save_summary()
        return out

    def run_wave(tag, extra_args):
        w_out = WORK_TMP / f"wave_{{tag}}"
        if w_out.exists():
            shutil.rmtree(w_out)
        cmd = [sys.executable, str(WORK_TMP / "k14_deadplant.py"), str(WORK_TMP), str(w_out)] + extra_args
        print(f"\\n================ WAVE {{tag}} ================", flush=True)
        print("CMD:", " ".join(cmd), flush=True)
        wt0 = time.time()
        proc = subprocess.run(cmd, env=env)
        dt = round(time.time() - wt0, 1)
        rec = dict(tag=tag, rc=proc.returncode, elapsed_s=dt)
        # Copy small logs/screen/evidence to OUT for inspection
        for fname in ("screen.json", "evidence.json", "plant.json", "trials.jsonl"):
            fp = w_out / fname
            if fp.is_file():
                shutil.copy2(fp, OUT / f"{{tag}}_{{fname}}")
        if (w_out / "screen.json").is_file():
            sc = json.loads((w_out / "screen.json").read_text())
            rec["screen_summary"] = [
                dict(special=r["special"], words=r["strict_words"], frozen=r["frozen_regular_banks"],
                     n_elig4=len(r["eligible_f"]), max_bound=max(map(int, r["fixed_bank_kernel_bound"].keys())))
                for r in sc
            ]
            print("  SCREEN:", json.dumps(rec["screen_summary"]), flush=True)
        if proc.returncode == 0 and (w_out / "dfthcsos").is_dir():
            ev = json.loads((w_out / "evidence.json").read_text()) if (w_out / "evidence.json").is_file() else {{}}
            rec["evidence"] = ev
            print(f"  *** WAVE {{tag}} ACCEPTED! saved={{ev.get('toffolis_saved_per_pass')}} T/pass -> running OFFICIAL verify.py! ***", flush=True)
            rec["official"] = official_verify(tag, w_out / "dfthcsos")
        waves.append(rec)
        save_summary()
        return rec

    def sp_args(pairs):
        out = []
        for s in pairs:
            out.extend(["--special", s])
        return out

    save_summary()
    if MODE == "jiyujia_geo":
        # v6: k=14 standalone with proven v7 bit-slice + full 8191 Gray-code rank-75 B3 scan + multi-restart Stage B!
        run_wave("k14_v7_878_w1", [
            "--geo-mask", "--adaptive-core", "--workers", "4",
            *sp_args(["4,13", "5,13", "8,13", "4,8", "4,5", "5,11", "6,9"]),
            "--sizes", "8,7,8",
            "--cap", "204", "--stop-at", "200", "--trials", "64", "--seed", "114",
            "--cover-seconds", "35", "--affine-seconds", "90", "--probe-seconds", "15", "--mu-seconds", "30",
        ])
        run_wave("k14_v7_887_w2", [
            "--geo-mask", "--adaptive-core", "--workers", "4",
            *sp_args(["4,13", "5,13", "8,13", "4,8", "4,5", "5,11", "6,9"]),
            "--sizes", "8,8,7",
            "--cap", "204", "--stop-at", "200", "--trials", "64", "--seed", "614",
            "--cover-seconds", "35", "--affine-seconds", "90", "--probe-seconds", "15", "--mu-seconds", "30",
        ])
        run_wave("k14_v7_788_w3", [
            "--geo-mask", "--adaptive-core", "--workers", "4",
            *sp_args(["4,13", "5,13", "8,13", "4,8", "4,5", "5,11", "6,9"]),
            "--sizes", "7,8,8",
            "--cap", "204", "--stop-at", "199", "--trials", "64", "--seed", "1114",
            "--cover-seconds", "35", "--affine-seconds", "90", "--probe-seconds", "15", "--mu-seconds", "30",
        ])
    else:
        # jiyujia_w2 v5: deep SwapSearch (50s/block) on (8,8,7) and (8,7,8) to push B1->43p, B2->40p, B3->37..39p!
        run_wave("k14_deep_887_w1", [
            "--geo-mask", "--require-four", "--workers", "4",
            *sp_args(["4,13", "5,13", "8,13", "4,8", "4,5", "5,11", "6,9", "4,11"]),
            "--sizes", "8,8,7", "--codims", "18,16,11",
            "--cap", "204", "--stop-at", "199", "--trials", "64", "--seed", "2114",
            "--cover-seconds", "50", "--affine-seconds", "120", "--probe-seconds", "18", "--mu-seconds", "30",
        ])
        run_wave("k14_deep_878_w2", [
            "--geo-mask", "--require-four", "--workers", "4",
            *sp_args(["4,13", "5,13", "8,13", "4,8", "4,5", "5,11", "6,9", "4,11"]),
            "--sizes", "8,7,8", "--codims", "18,12,18",
            "--cap", "204", "--stop-at", "199", "--trials", "64", "--seed", "3114",
            "--cover-seconds", "50", "--affine-seconds", "120", "--probe-seconds", "18", "--mu-seconds", "30",
        ])
        run_wave("k14_deep_887_w3", [
            "--geo-mask", "--adaptive-core", "--workers", "4",
            *sp_args(["4,13", "5,13", "8,13", "4,8", "4,5", "5,11", "6,9", "4,11"]),
            "--sizes", "8,8,7", "--codims", "19,17,11",
            "--cap", "204", "--stop-at", "199", "--trials", "64", "--seed", "4114",
            "--cover-seconds", "50", "--affine-seconds", "120", "--probe-seconds", "18", "--mu-seconds", "30",
        ])

    save_summary()
    print(f"\\nALL DONE in {{time.time()-t0:.1f}}s! Best verified: {{best_verified['score'] if best_verified else None}}", flush=True)


if __name__ == "__main__":
    main()
'''

SPECS = [
    dict(
        kdir=BASE / "kaggle_jiyujia_v91_k14_deadplant_geo",
        slug="jiyujia/qcc-chem-v91-k14-deadplant-geo-20261203",
        title="qcc-chem-v91-k14-deadplant-geo-20261203",
        code_file="run_kaggle_jiyujia_k14_deadplant.py",
        mode="jiyujia_geo",
        summary_name="v91_k14_deadplant_geo_summary.json",
        kernel_source="jiyujia/qcc-chem-v91-prune-c-20261201",
    ),
    dict(
        kdir=BASE / "kaggle_jiyujia_v91_k14_deadplant_w2",
        slug="jiyujia/qcc-chem-v91-k14-deadplant-w2-20261203",
        title="qcc-chem-v91-k14-deadplant-w2-20261203",
        code_file="run_kaggle_jiyujia_k14_deadplant_w2.py",
        mode="jiyujia_w2",
        summary_name="v91_k14_deadplant_w2_summary.json",
        kernel_source="jiyujia/qcc-chem-v91-prune-c-20261201",
    ),
]

for sp in SPECS:
    kdir = sp["kdir"]
    kdir.mkdir(parents=True, exist_ok=True)
    src = TEMPLATE.format(
        slug=sp["slug"],
        mode=sp["mode"],
        summary_name=sp["summary_name"],
        b64_str=b64_str,
    )
    out_py = kdir / sp["code_file"]
    out_py.write_text(src)
    py_compile.compile(str(out_py), doraise=True)
    meta = {
        "id": sp["slug"],
        "title": sp["title"],
        "code_file": sp["code_file"],
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [
            "google-verifiable-quantum-circuit-compilation"
        ],
        "kernel_sources": [
            sp["kernel_source"]
        ],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {out_py} ({out_py.stat().st_size/1024:.1f} KB) OK!")

#!/usr/bin/env python3
"""Build ccjjllt/qcc-chem-v91-lo3-k15711-20261203 Kaggle PRIVATE CPU kernel."""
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
LO3_MOD = BASE / "lo3_compress.py"
KDIR = BASE / "kaggle_ccjjllt_v91_lo3_k15711"
KDIR.mkdir(parents=True, exist_ok=True)

# Pack evidence.py, qv2_dead_mask.npy, lo3_compress.py, and family/angle_k_0..14.kmx into tar.xz
buf = io.BytesIO()
with zipfile.ZipFile(ZIP_PATH) as z, tarfile.open(fileobj=buf, mode="w") as tf:
    for name in ["evidence.py", "qv2_dead_mask.npy", *(f"family/angle_k_{k}.kmx" for k in range(15))]:
        data = z.read(name)
        ti = tarfile.TarInfo(name=name)
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    lo3_bytes = LO3_MOD.read_bytes()
    ti = tarfile.TarInfo(name="lo3_compress.py")
    ti.size = len(lo3_bytes)
    tf.addfile(ti, io.BytesIO(lo3_bytes))

xz_bytes = lzma.compress(buf.getvalue(), preset=6)
b64_str = base64.b64encode(xz_bytes).decode("ascii")
print(f"Bundle tar={len(buf.getvalue())/1024:.1f} KB, xz={len(xz_bytes)/1024:.1f} KB, b64={len(b64_str)/1024:.1f} KB")

RUNNER = f'''#!/usr/bin/env python3
"""ccjjllt/qcc-chem-v91-lo3-k15711-20261203: Zero-Chemistry-Error lo=3 Group-Start (k=1,5,7,11) Attack."""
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
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SUMMARY_NAME = "v91_lo3_k15711_summary.json"
V91_SCORE = 249036178.11
WORK_TMP = Path("/tmp/v91_lo3_work")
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
        "/kaggle/input/notebooks/ccjjllt/qcc-chem-gpu-turbo-v2-20261201/v91_base",
        "/kaggle/input/qcc-chem-gpu-turbo-v2-20261201/v91_base",
        "/kaggle/input/**/v91_base",
    ):
        for h in sorted(glob.glob(pat, recursive=True)):
            hp = Path(h)
            if (hp / "submission.npz").is_file() and (hp / "angle_k_0.kmb").is_file():
                return hp
    raise FileNotFoundError("v91_base with submission.npz + angle_k_0..14.kmb not found")


def setup_env():
    verif_dir = find_verif_dir()
    km_dir = find_km_dir(verif_dir)
    for p in (str(WORK_TMP), str(km_dir), str(verif_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return verif_dir, km_dir


def extract_bundle(v91_dir: Path):
    if WORK_TMP.exists():
        shutil.rmtree(WORK_TMP)
    WORK_TMP.mkdir(parents=True, exist_ok=True)
    raw = lzma.decompress(base64.b64decode(B64_BUNDLE))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r") as tf:
        tf.extractall(WORK_TMP)
    shutil.copy2(v91_dir / "submission.npz", WORK_TMP / "family" / "submission.npz")


def worker_lo3(job):
    setup_env()
    import lo3_compress
    k = job["k"]
    tag = job["tag"]
    cand_root = WORK_TMP / f"out_{{tag}}"
    if cand_root.exists():
        shutil.rmtree(cand_root)
    cand_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"  [START {{tag}}] k={{k}} mode={{job['mode']}} seed={{job['seed']}} extra={{job['extra']}} sec={{job['seconds']}}", flush=True)
    try:
        ok = lo3_compress.run_slot((
            WORK_TMP, cand_root, k, job["seconds"], job["seed"], job["extra"], job["mode"], None
        ))
        dt = time.time() - t0
        ev_path = cand_root / f"k{{k}}" / "evidence.json"
        if ok and ev_path.is_file():
            ev = json.loads(ev_path.read_text())
            print(f"  *** [SUCCESS {{tag}}] k={{k}} saved={{ev['toffolis_saved_per_pass']}} T/pass in {{dt:.1f}}s ***", flush=True)
            return dict(tag=tag, status="accepted", k=k, cand_dir=str(cand_root / f"k{{k}}"),
                        evidence=ev, elapsed_s=round(dt, 1))
        print(f"  [MISS {{tag}}] k={{k}} exhausted in {{dt:.1f}}s", flush=True)
        return dict(tag=tag, status="miss", k=k, elapsed_s=round(dt, 1))
    except Exception as exc:
        dt = time.time() - t0
        import traceback
        traceback.print_exc()
        print(f"  [ERR {{tag}}] k={{k}} {{type(exc).__name__}}: {{exc}} ({{dt:.1f}}s)", flush=True)
        return dict(tag=tag, status="error", k=k, error=f"{{type(exc).__name__}}: {{exc}}", elapsed_s=round(dt, 1))


def main():
    t0 = time.time()
    v91_dir = find_v91_dir()
    extract_bundle(v91_dir)
    verif_dir, km_dir = setup_env()
    print(f"VERIF_DIR={{verif_dir}}\\nKM_DIR={{km_dir}}\\nV91_DIR={{v91_dir}}", flush=True)

    import dfthcsos.verify as V
    import evidence as EV

    v91_kmb = WORK_TMP / "v91_kmb"
    shutil.copytree(v91_dir, v91_kmb)
    maskfile = str(WORK_TMP / "qv2_dead_mask.npy")

    best_verified = None
    verified_wins = []
    results = []

    def save_summary():
        (OUT / SUMMARY_NAME).write_text(json.dumps(dict(
            best_verified=best_verified,
            verified_wins=verified_wins,
            results=results,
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
            if best_verified is None or float(score) < float(best_verified["score"]):
                best_verified = {{**out, "tag": tag}}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(fam_dir, bdir)
                print(f"  *** NEW BEST VERIFIED {{float(score):,.2f}} -> {{bdir}} ***", flush=True)
        save_summary()
        return out

    def integrate_kmb_and_verify(tag, cand_dir, ev):
        rep_slots = ev["replaced_slots"]
        first_k = rep_slots[0]
        first_txt = (Path(cand_dir) / f"angle_k_{{first_k}}.kmx").read_text()
        comp = {{sk: (Path(cand_dir) / f"angle_k_{{sk}}.kmx").read_text() for sk in rep_slots[1:]}}
        kmb_out = WORK_TMP / f"kmb_{{tag}}"
        if kmb_out.exists():
            shutil.rmtree(kmb_out)
        rec_kmb = EV.accept_candidate(str(v91_kmb), first_k, first_txt, maskfile, str(kmb_out), companions=comp)
        print(f"  KMB INTEGRATED [{{tag}}]: saved={{rec_kmb['toffolis_saved_per_pass']}} T/pass slots={{rec_kmb['replaced_slots']}}", flush=True)
        return official_verify(tag, kmb_out / "dfthcsos")

    save_summary()
    all_wins = []

    # WAVE 1: All 4 group-start lo=3 slots in parallel (mode=both: strict envelope+walk & paired dead-word+successor!)
    jobs_w1 = [
        dict(tag="lo3_k1_both_s91",  k=1,  mode="both",  seed=91,  extra=16, seconds=7200),
        dict(tag="lo3_k5_both_s91",  k=5,  mode="both",  seed=91,  extra=16, seconds=7200),
        dict(tag="lo3_k7_both_s91",  k=7,  mode="both",  seed=91,  extra=16, seconds=7200),
        dict(tag="lo3_k11_both_s91", k=11, mode="both",  seed=91,  extra=16, seconds=7200),
    ]
    print(f"\\n================ WAVE 1: lo=3 k=1,5,7,11 (both fixed+paired, 7200s each) ================", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {{ex.submit(worker_lo3, j): j for j in jobs_w1}}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            save_summary()
            if r.get("status") == "accepted":
                vres = integrate_kmb_and_verify(r["tag"], r["cand_dir"], r["evidence"])
                r["official"] = vres
                all_wins.append(r)
                save_summary()

    # WAVE 2: Strict-only deep pass on slots that missed (fresh seed, larger library extra=24)
    won_slots = {{w["k"] for w in all_wins}}
    rem_slots = [k for k in [11, 5, 7, 1] if k not in won_slots]
    if rem_slots and (time.time() - t0) < 12000:
        jobs_w2 = [
            dict(tag=f"lo3_k{{k}}_fixed_s2026", k=k, mode="fixed", seed=2026 + k, extra=24, seconds=3600)
            for k in rem_slots
        ]
        print(f"\\n================ WAVE 2: strict lo=3 on {{rem_slots}} (3600s each) ================", flush=True)
        with ProcessPoolExecutor(max_workers=min(4, len(jobs_w2))) as ex:
            futs = {{ex.submit(worker_lo3, j): j for j in jobs_w2}}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                save_summary()
                if r.get("status") == "accepted":
                    vres = integrate_kmb_and_verify(r["tag"], r["cand_dir"], r["evidence"])
                    r["official"] = vres
                    all_wins.append(r)
                    save_summary()

    # Merge non-overlapping wins if >= 2 slots won
    chosen, used_slots = [], set()
    for w in sorted(all_wins, key=lambda x: -x["evidence"]["toffolis_saved_per_pass"]):
        rep = set(w["evidence"]["replaced_slots"])
        if rep & used_slots:
            continue
        chosen.append(w)
        used_slots |= rep
    if len(chosen) >= 2:
        print(f"\\n================ MERGING {{len(chosen)}} LO3 WINS (slots={{sorted(used_slots)}}) ================", flush=True)
        comp = {{}}
        first_k, first_txt = None, None
        for w in chosen:
            cd = Path(w["cand_dir"])
            for sk in w["evidence"]["replaced_slots"]:
                txt = (cd / f"angle_k_{{sk}}.kmx").read_text()
                if first_k is None:
                    first_k, first_txt = sk, txt
                else:
                    comp[sk] = txt
        mdir = WORK_TMP / "kmb_merged"
        if mdir.exists():
            shutil.rmtree(mdir)
        rec = EV.accept_candidate(str(v91_kmb), first_k, first_txt, maskfile, str(mdir), companions=comp)
        print(f"  MERGED ACCEPTED: saved={{rec['toffolis_saved_per_pass']}} T/pass slots={{rec['replaced_slots']}}", flush=True)
        official_verify("merged_lo3_wins", mdir / "dfthcsos")

    save_summary()
    print(f"\\nALL DONE in {{time.time()-t0:.1f}}s! Best verified: {{best_verified['score'] if best_verified else None}}", flush=True)


if __name__ == "__main__":
    main()
'''

out_py = KDIR / "run_kaggle_ccjjllt_lo3.py"
out_py.write_text(RUNNER)
py_compile.compile(str(out_py), doraise=True)

meta = {
    "id": "ccjjllt/qcc-chem-v91-lo3-k15711-20261203",
    "title": "qcc-chem-v91-lo3-k15711-20261203",
    "code_file": "run_kaggle_ccjjllt_lo3.py",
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
        "ccjjllt/qcc-chem-gpu-turbo-v2-20261201"
    ],
}
(KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print(f"Built {out_py} ({out_py.stat().st_size/1024:.1f} KB) + kernel-metadata.json OK!")

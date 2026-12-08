#!/usr/bin/env python3
"""Build TWO parallel ZERO-CHEMISTRY-ERROR V91 H9 Dead-Cell + Affine Stage-B Kaggle CPU kernels:
  1) jiyujia/qcc-chem-v91-h9-drop-tail-20261203  (k=14, 13, 12, 8, 4 H9 product drops!)
  2) jiyujia/qcc-chem-v91-h9-drop-mid-20261203   (k=9, 3, 10, 6, 2 H9 product drops + fresh compile_affine_slot!)

Embeds slim lzma-compressed bundle (8 Python modules + qv2_dead_mask.npy + all 15 lifted IRs)
from artifacts/20261203_v91_affine_stage_b/v91_affine_cpu.zip directly inside the script,
mounts jiyujia/qcc-chem-v91-prune-c-20261201/v91_base (submission.npz + angle_k_0..14.kmb),
runs 4-worker ProcessPoolExecutor waves, certifies every accepted drop via evidence.accept_candidate(),
and runs UNMODIFIED official dfthcsos/verify.py!
"""
import base64
import io
import json
import lzma
import py_compile
import tarfile
import zipfile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
ZIP_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261203_v91_affine_stage_b/v91_affine_cpu.zip")


def build_slim_lzma_b64() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(ZIP_PATH, "r") as zf, tarfile.open(fileobj=buf, mode="w") as tf:
        for info in zf.infolist():
            if info.filename.startswith("family/") or info.is_dir():
                continue
            data = zf.read(info.filename)
            ti = tarfile.TarInfo(name=info.filename)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    comp = lzma.compress(buf.getvalue(), preset=9)
    b64 = base64.b64encode(comp).decode("ascii")
    print(f"Slim bundle: tar={len(buf.getvalue()):,} bytes -> lzma={len(comp):,} bytes -> b64={len(b64):,} chars")
    return b64


TEMPLATE = r'''#!/usr/bin/env python3
"""__SLUG__: Zero-Chemistry-Error V91 H9 Dead-Cell Product-Drop & Affine Stage-B Attack."""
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

MODE = "__MODE__"
SUMMARY_NAME = "__SUMMARY_NAME__"
V91_SCORE = 249036178.11
B64_BUNDLE = "__B64_BUNDLE__"

OUT = Path("/kaggle/working")
ROOT = OUT / "v91_affine"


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
    for p in (str(ROOT), str(km_dir), str(verif_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return verif_dir, km_dir


def extract_bundle():
    if (ROOT / "h9_drop.py").is_file():
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    raw = lzma.decompress(base64.b64decode(B64_BUNDLE))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r") as tf:
        tf.extractall(ROOT)


def worker_h9(job):
    """Run one h9_drop.search job in an isolated worker process."""
    setup_env()
    import h9_drop
    tag = job["tag"]
    out_dir = OUT / f"cand_{tag}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    t0 = time.time()
    print(f"  [START {tag}] k={job['k']} drops={job['drops']} seed={job['seed']} trials={job['trials']} sec={job['seconds']}", flush=True)
    try:
        rec = h9_drop.search(
            job["family"],
            str(ROOT / "ir"),
            str(ROOT / "qv2_dead_mask.npy"),
            job["k"],
            job["drops"],
            str(out_dir),
            trials=job["trials"],
            seconds=job["seconds"],
            seed=job["seed"],
            paired_branches=job.get("paired_branches", 32),
        )
        dt = time.time() - t0
        if rec is not None:
            print(f"  *** [SUCCESS {tag}] k={job['k']} saved={rec['toffolis_saved_per_pass']} T/pass in {dt:.1f}s -> {out_dir} ***", flush=True)
            return dict(tag=tag, status="accepted", k=job["k"], drops=job["drops"], out_dir=str(out_dir), evidence=rec, elapsed_s=round(dt, 1))
        print(f"  [MISS {tag}] k={job['k']} drops={job['drops']} exhausted in {dt:.1f}s", flush=True)
        return dict(tag=tag, status="miss", k=job["k"], drops=job["drops"], elapsed_s=round(dt, 1))
    except Exception as exc:
        dt = time.time() - t0
        print(f"  [ERR {tag}] {type(exc).__name__}: {exc} ({dt:.1f}s)", flush=True)
        return dict(tag=tag, status="error", k=job["k"], drops=job["drops"], error=f"{type(exc).__name__}: {exc}", elapsed_s=round(dt, 1))


def worker_fresh_affine(job):
    """Run affine_stage_b.compile_affine_slot targeting strictly fewer Toffolis than V91."""
    setup_env()
    import affine_stage_b as ASB
    import evidence as EV
    tag = job["tag"]
    k = job["k"]
    out_dir = OUT / f"cand_{tag}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    t0 = time.time()
    print(f"  [START FRESH {tag}] k={k} spec={job['special_cols']} max_T={job['max_toffolis']} seed={job['seed']} sec={job['time_limit']}", flush=True)
    try:
        with np.load(Path(job["family"]) / "submission.npz", allow_pickle=False) as src:
            W = src["angle_words"].astype(np.int64)
        ir, kmx, stats = ASB.compile_affine_slot(
            W, k,
            special_cols=job["special_cols"],
            max_toffolis=job["max_toffolis"],
            terminal_counts=(1, 2),
            seed=job["seed"],
            time_limit=job["time_limit"],
            mu_seconds=25,
            verbose=False,
        )
        rec = EV.accept_candidate(job["family"], k, kmx, str(ROOT / "qv2_dead_mask.npy"), str(out_dir))
        dt = time.time() - t0
        print(f"  *** [FRESH SUCCESS {tag}] k={k} T={stats.get('toffolis')} saved={rec['toffolis_saved_per_pass']} T/pass in {dt:.1f}s ***", flush=True)
        return dict(tag=tag, status="accepted", k=k, stats=stats, out_dir=str(out_dir), evidence=rec, elapsed_s=round(dt, 1))
    except Exception as exc:
        dt = time.time() - t0
        print(f"  [FRESH MISS {tag}] k={k} {type(exc).__name__}: {exc} ({dt:.1f}s)", flush=True)
        return dict(tag=tag, status="miss", k=k, error=f"{type(exc).__name__}: {exc}", elapsed_s=round(dt, 1))


def main():
    t0 = time.time()
    extract_bundle()
    verif_dir, km_dir = setup_env()
    v91_dir = find_v91_dir()
    print(f"MODE={MODE}\nVERIF_DIR={verif_dir}\nKM_DIR={km_dir}\nV91_DIR={v91_dir}", flush=True)

    # Check whether z3 is installed on Kaggle CPU
    try:
        import z3
        print(f"z3 available: {z3.get_version_string()}", flush=True)
    except Exception as exc:
        print(f"z3 unavailable ({exc}); running pure-Python GF(2) H9 + 5-vertex affine frame!", flush=True)

    import dfthcsos.verify as V
    import evidence as EV

    # Copy V91 family to writable working dir
    base_fam = OUT / "v91_base_fam"
    if base_fam.exists():
        shutil.rmtree(base_fam)
    shutil.copytree(v91_dir, base_fam)

    best_verified = None
    results = []
    verified_wins = []

    def save_summary():
        (OUT / SUMMARY_NAME).write_text(
            json.dumps(dict(mode=MODE, best_verified=best_verified, verified_wins=verified_wins,
                            results=results, elapsed_s=round(time.time() - t0, 2)), indent=2, default=str)
        )

    def official_verify(tag, fam_dir):
        nonlocal best_verified
        res = V.verify(str(fam_dir))
        out = {}
        for k, v in res.items():
            if isinstance(v, (np.floating, np.integer)):
                out[k] = v.item()
            elif isinstance(v, dict):
                out[k] = {kk: (vv.item() if isinstance(vv, (np.floating, np.integer)) else vv) for kk, vv in v.items()}
            else:
                out[k] = v
        (OUT / f"official_{tag}.json").write_text(json.dumps(out, indent=2, default=str))
        score = out.get("score")
        delta = None if score is None else float(score) - V91_SCORE
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={out.get('status')} score={score} delta={delta} lam_eff={out.get('lambda_eff')} T={out.get('toffoli_count')} Q={out.get('num_qubits')} ***", flush=True)
        if out.get("status") == "PASS" and score is not None:
            verified_wins.append(dict(tag=tag, score=score, delta=delta, toffoli_count=out.get("toffoli_count"),
                                      num_qubits=out.get("num_qubits"), lambda_eff=out.get("lambda_eff"),
                                      metrics=out.get("metrics"), resources=out.get("resources")))
            if float(score) < V91_SCORE:
                pdir = OUT / f"pass_{tag}"
                if pdir.exists():
                    shutil.rmtree(pdir)
                shutil.copytree(fam_dir, pdir)
            if best_verified is None or float(score) < float(best_verified["score"]):
                best_verified = {**out, "tag": tag}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(fam_dir, bdir)
                print(f"  *** NEW BEST VERIFIED {float(score):,.2f} -> {bdir} ***", flush=True)
        save_summary()
        return out

    def run_wave(wave_name, jobs, fn):
        print(f"\n================ {wave_name} ({len(jobs)} parallel jobs) ================", flush=True)
        wave_wins = []
        with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as ex:
            futs = {ex.submit(fn, j): j for j in jobs}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                save_summary()
                if r.get("status") == "accepted":
                    out_dir = Path(r["out_dir"])
                    vres = official_verify(r["tag"], out_dir / "dfthcsos")
                    r["official"] = vres
                    wave_wins.append(r)
                    save_summary()
        return wave_wins

    def try_merge_wins(all_wins):
        """If >=2 distinct slots won independently (non-overlapping replaced_slots), combine them!"""
        # Keep best win per replaced_slots tuple
        chosen = []
        used_slots = set()
        # Sort by toffolis_saved_per_pass descending
        for w in sorted(all_wins, key=lambda x: -x["evidence"]["toffolis_saved_per_pass"]):
            rep = set(w["evidence"]["replaced_slots"])
            if rep & used_slots:
                continue
            chosen.append(w)
            used_slots |= rep
        if len(chosen) < 2:
            return
        print(f"\n================ MERGING {len(chosen)} INDEPENDENT SLOT WINS (slots={sorted(used_slots)}) ================", flush=True)
        comp = {}
        first_k = None
        first_txt = None
        for w in chosen:
            od = Path(w["out_dir"])
            for sk in w["evidence"]["replaced_slots"]:
                txt = (od / f"angle_k_{sk}.kmx").read_text()
                if first_k is None:
                    first_k, first_txt = sk, txt
                else:
                    comp[sk] = txt
        mdir = OUT / "cand_merged_wins"
        if mdir.exists():
            shutil.rmtree(mdir)
        try:
            rec = EV.accept_candidate(str(base_fam), first_k, first_txt, str(ROOT / "qv2_dead_mask.npy"), str(mdir), companions=comp)
            print(f"  MERGED ACCEPTED: saved={rec['toffolis_saved_per_pass']} T/pass across slots {rec['replaced_slots']}!", flush=True)
            official_verify("merged_wins", mdir / "dfthcsos")
        except Exception as exc:
            print(f"  MERGE failed: {exc}", flush=True)

    save_summary()
    all_wins = []
    fam_str = str(base_fam)

    if MODE == "tail":
        # WAVE 1: k=14 (p204, 2 seeds, 285 dead!) + k=13 (p204 & p205, 247 dead!)
        all_wins += run_wave("WAVE 1: k=14 & k=13 H9 Terminal Drops", [
            dict(tag="k14_p204_s14",  family=fam_str, k=14, drops=["p204"], seed=14,  trials=160, seconds=3000, paired_branches=32),
            dict(tag="k14_p204_s114", family=fam_str, k=14, drops=["p204"], seed=114, trials=160, seconds=3000, paired_branches=32),
            dict(tag="k13_p204_s13",  family=fam_str, k=13, drops=["p204"], seed=13,  trials=160, seconds=3000, paired_branches=32),
            dict(tag="k13_p205_s213", family=fam_str, k=13, drops=["p205"], seed=213, trials=160, seconds=3000, paired_branches=32),
        ], worker_h9)

        # WAVE 2: k=12 (p208, 195 dead!) + k=8 (p204, 190 dead!) + k=4 (p211, 191 dead!) + k=14 (p204 seed 314)
        all_wins += run_wave("WAVE 2: k=12, k=8, k=4, k=14 H9 Terminal Drops", [
            dict(tag="k12_p208_s12",  family=fam_str, k=12, drops=["p208"], seed=12,  trials=160, seconds=3000, paired_branches=32),
            dict(tag="k8_p204_s8",    family=fam_str, k=8,  drops=["p204"], seed=8,   trials=160, seconds=3000, paired_branches=32),
            dict(tag="k4_p211_s4",    family=fam_str, k=4,  drops=["p211"], seed=4,   trials=160, seconds=3000, paired_branches=32),
            dict(tag="k14_p204_s314", family=fam_str, k=14, drops=["p204"], seed=314, trials=160, seconds=3000, paired_branches=32),
        ], worker_h9)

        # WAVE 3: Single-product drops (p202/p203 on k=14 and k=13!) + fresh affine k=13 (<=205) & k=12 (<=208)
        all_wins += run_wave("WAVE 3: k=14/13 Singles H9 Drops", [
            dict(tag="k14_p202_s14",  family=fam_str, k=14, drops=["p202"], seed=14,  trials=160, seconds=2400, paired_branches=32),
            dict(tag="k14_p203_s14",  family=fam_str, k=14, drops=["p203"], seed=214, trials=160, seconds=2400, paired_branches=32),
            dict(tag="k13_p202_s13",  family=fam_str, k=13, drops=["p202"], seed=13,  trials=160, seconds=2400, paired_branches=32),
            dict(tag="k13_p203_s13",  family=fam_str, k=13, drops=["p203"], seed=113, trials=160, seconds=2400, paired_branches=32),
        ], worker_h9)

        # WAVE 4: Fresh affine Stage-B re-synthesis on k=13 (206->205) and k=12 (209->208) and k=4 (212->210)
        all_wins += run_wave("WAVE 4: Fresh Affine Stage-B on k=13, k=12, k=4", [
            dict(tag="fresh_k13_s13",  family=fam_str, k=13, special_cols=[11, 3], max_toffolis=205, seed=13,  time_limit=1800),
            dict(tag="fresh_k13_s113", family=fam_str, k=13, special_cols=[7, 14], max_toffolis=205, seed=113, time_limit=1800),
            dict(tag="fresh_k12_s12",  family=fam_str, k=12, special_cols=[6, 8],  max_toffolis=208, seed=12,  time_limit=1800),
            dict(tag="fresh_k4_s4",    family=fam_str, k=4,  special_cols=[3, 7],  max_toffolis=211, seed=4,   time_limit=1800),
        ], worker_fresh_affine)

    else:
        # MODE == "mid": k=9 (222 dead!), k=3 (214 dead!), k=10 (187 dead!), k=6 (110 dead!), k=2 (56 dead!)
        all_wins += run_wave("WAVE 1: k=9 & k=3 H9 Terminal Drops (222 & 214 dead!)", [
            dict(tag="k9_p210_s9",   family=fam_str, k=9, drops=["p210"], seed=9,   trials=160, seconds=3000, paired_branches=32),
            dict(tag="k9_p211_s109", family=fam_str, k=9, drops=["p211"], seed=109, trials=160, seconds=3000, paired_branches=32),
            dict(tag="k3_p210_s3",   family=fam_str, k=3, drops=["p210"], seed=3,   trials=160, seconds=3000, paired_branches=32),
            dict(tag="k3_p211_s103", family=fam_str, k=3, drops=["p211"], seed=103, trials=160, seconds=3000, paired_branches=32),
        ], worker_h9)

        all_wins += run_wave("WAVE 2: k=10, k=6, k=2 H9 Terminal Drops", [
            dict(tag="k10_p210_s10", family=fam_str, k=10, drops=["p210"], seed=10,  trials=160, seconds=3000, paired_branches=32),
            dict(tag="k10_p211_s110",family=fam_str, k=10, drops=["p211"], seed=110, trials=160, seconds=3000, paired_branches=32),
            dict(tag="k6_p211_s6",   family=fam_str, k=6,  drops=["p211"], seed=6,   trials=160, seconds=3000, paired_branches=32),
            dict(tag="k2_p211_s2",   family=fam_str, k=2,  drops=["p211"], seed=2,   trials=160, seconds=3000, paired_branches=32),
        ], worker_h9)

        all_wins += run_wave("WAVE 3: Fresh Affine Stage-B on k=2, k=6, k=3, k=9 (212-213 -> <=211!)", [
            dict(tag="fresh_k2_s2",   family=fam_str, k=2, special_cols=[5, 13], max_toffolis=212, seed=2,   time_limit=2400),
            dict(tag="fresh_k6_s6",   family=fam_str, k=6, special_cols=[4, 11], max_toffolis=212, seed=6,   time_limit=2400),
            dict(tag="fresh_k3_s3",   family=fam_str, k=3, special_cols=[7, 3],  max_toffolis=211, seed=3,   time_limit=2400),
            dict(tag="fresh_k9_s9",   family=fam_str, k=9, special_cols=[13, 7], max_toffolis=211, seed=9,   time_limit=2400),
        ], worker_fresh_affine)

        all_wins += run_wave("WAVE 4: Fresh Affine Stage-B on k=10, k=2, k=6, k=9 (alt seeds!)", [
            dict(tag="fresh_k10_s10", family=fam_str, k=10, special_cols=[7, 6],  max_toffolis=211, seed=10,  time_limit=2400),
            dict(tag="fresh_k2_s102", family=fam_str, k=2,  special_cols=[7, 14], max_toffolis=212, seed=102, time_limit=2400),
            dict(tag="fresh_k6_s106", family=fam_str, k=6,  special_cols=[7, 14], max_toffolis=212, seed=106, time_limit=2400),
            dict(tag="fresh_k9_s109", family=fam_str, k=9,  special_cols=[7, 14], max_toffolis=211, seed=109, time_limit=2400),
        ], worker_fresh_affine)

    try_merge_wins(all_wins)
    save_summary()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified: {best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    b64 = build_slim_lzma_b64()
    for mode, slug, sname, dirname in (
        ("tail", "jiyujia/qcc-chem-v91-h9-drop-tail-20261203", "v91_h9_drop_tail_summary.json", "kaggle_v91_h9_drop_tail"),
        ("mid",  "jiyujia/qcc-chem-v91-h9-drop-mid-20261203",  "v91_h9_drop_mid_summary.json",  "kaggle_v91_h9_drop_mid"),
    ):
        code = (
            TEMPLATE.replace("__MODE__", mode)
            .replace("__SLUG__", slug)
            .replace("__SUMMARY_NAME__", sname)
            .replace("__B64_BUNDLE__", b64)
        )
        kdir = EXP / dirname
        kdir.mkdir(parents=True, exist_ok=True)
        py_path = kdir / f"run_{dirname}.py"
        py_path.write_text(code)
        py_compile.compile(str(py_path), doraise=True)
        meta = {
            "id": slug,
            "title": slug.split("/")[1],
            "code_file": py_path.name,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": [],
            "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
            "kernel_sources": ["jiyujia/qcc-chem-v91-prune-c-20261201"],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"Built {slug} -> {py_path} ({py_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

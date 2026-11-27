"""Turn 15: rebuild mliston 889Q from source, profile its stages, and sweep the
source-level width/T knobs (builder cap and retention max_hops).

Kernel: qingyu1232/qcc-dqi-mliston889-profile-20261127 (CPU, no GPU, no internet).
Datasets: mliston/vqcc-milestone-generators-32-30740 + the competition data.

The kit builds the verified 889Q mliston DQI (dqi.kmb sha 3c03fa53..., cost
313.736e9).  We patch ONLY the working copy: (a) INFO_TAG stage markers in the
component full branch, (b) the frozen-entry argv to pass --cap N, (c) the
extracted run_narrow.py to accept N and to use a chosen retain max_hops.
Nothing large is downloaded; the kernel writes small JSON/log summaries.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
ROOT = WORK / "mliston_t15"
ROOT.mkdir(parents=True, exist_ok=True)
SUMMARY = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "builds": {}, "notes": []}

KIT = None
OFFICIAL = None


def find_inputs():
    global KIT, OFFICIAL
    kits = [p.parent for p in INPUT.rglob("rebuild.py")
            if p.parent.name == "dqi" and (p.parent / "repo").is_dir()
            and "vqcc-milestone-generators" in p.as_posix()]
    if not kits:
        kits = [p.parent for p in INPUT.rglob("rebuild.py")
                if p.parent.name == "dqi" and (p.parent / "repo").is_dir()]
    assert kits, "mliston dqi kit not found"
    KIT = kits[0]
    ver = next(INPUT.rglob("verify_submission_dqi.py"))
    OFFICIAL = ver.parents[2]
    assert (OFFICIAL / "kickmix" / "kickmix.so").is_file(), OFFICIAL
    SUMMARY["kit"] = str(KIT)
    SUMMARY["official"] = str(OFFICIAL)
    SUMMARY["python"] = sys.executable
    SUMMARY["python_version"] = sys.version.split()[0]


COMPONENT_OLD = (
    "elif a.mode == 'full':\n"
    "    E = [b.create_classical_register(12, f\"E{i}\") for i in range(4095)]\n"
    "    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)\n"
    "    assert b.num_allocated_qubits == 840, b.num_allocated_qubits"
)

COMPONENT_NEW = """elif a.mode == 'full':
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]
    import json as _json, time as _time
    _trace = []; _t0 = _time.time()
    def _mark(_n):
        b.info_tag(f'@stage:{_n}')
        _trace.append(dict(event='enter', name=_n, t=round(_time.time()-_t0, 2), alloc=b.num_allocated_qubits))
    def _end(_n):
        b.info_tag('@stage:END')
        _trace.append(dict(event='exit', name=_n, t=round(_time.time()-_t0, 2), alloc=b.num_allocated_qubits))
    def _wrap(_owner, _attr, _n):
        _fn = getattr(_owner, _attr)
        def _g(*_a, **_kw):
            _mark(_n); _r = _fn(*_a, **_kw); _end(_n); return _r
        setattr(_owner, _attr, _g)
    _wrap(V7, 'emit_key_prefix', 'key_fwd')
    _wrap(V7, 'emit_key_closing', 'key_ret')
    _wrap(V7.Adaptive, 'open_gauge', 'gauge_open')
    _wrap(V7.Adaptive, 'close_gauge', 'gauge_close')
    _wrap(V7.Adaptive, 'emit_scan', 'scan')
    _wrap(V7.NewOuter, 'emit_prefix', 'conversion_fwd')
    _wrap(V7.P.Finish, 'emit_prefix', 'finish_fwd')
    _wrap(V7.P.Finish, 'emit_closing_keep_inverse', 'finish_ret')
    _wrap(V7.P.Seam, 'outer_closing_with_inverse', 'conversion_ret')
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)
    assert b.num_allocated_qubits == 840, b.num_allocated_qubits
    (a.out/'stage_trace.json').write_text(_json.dumps(_trace, indent=1))"""


def patch_component(path: Path, tag: str):
    s = path.read_text()
    assert s.count(COMPONENT_OLD) == 1, f"component anchor count {s.count(COMPONENT_OLD)}"
    # Every component build extracts the Syed archive to a fixed /tmp path.  Make
    # it per-variant so parallel builds cannot delete each other's working tree.
    assert s.count("Path('/tmp/conf_build')") == 1, "conf_build anchor"
    s = s.replace("Path('/tmp/conf_build')", f"Path('/tmp/conf_build_{tag}')")
    path.write_text(s.replace(COMPONENT_OLD, COMPONENT_NEW))


def prepare(name: str, cap: int, max_hops: int, first_tail: int = 17, variant: str = "timed-mask") -> Path:
    dst = ROOT / name / "dqi"
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(KIT, dst)

    fe = dst / "repo/runs/20261119T035200Z-dqi-split-finish/jet_terminal17_kit/frozen_entry.py"
    t = fe.read_text()
    anchor = "source=frozen/'runs/20261119T035200Z-dqi-split-finish/terminal_jet_latest.py'"
    assert t.count(anchor) == 1, "frozen_entry source anchor"
    ins = (
        "\n_rn = frozen/'runs/20261117T214100Z-dqi-direct-bezout/run_narrow.py'\n"
        "_t = _rn.read_text()\n"
        "_t = _t.replace('choices=[878,884,888,889]', 'choices=None')\n"
        f"_t = _t.replace('max_hops=8)', 'max_hops={max_hops})')\n"
        "_rn.write_text(_t)\n"
        "_fh = frozen/'runs/20261118T033800Z-dqi-block-source/fusion_hook.py'\n"
        "_t = _fh.read_text()\n"
        "_t = _t.replace(\"data=run(builder,D,N);assert builder.num_allocated_qubits==entry\","
        " \"builder.info_tag('@stage:finish_fwd');data=run(builder,D,N);builder.info_tag('@stage:END');assert builder.num_allocated_qubits==entry\")\n"
        "_t = _t.replace(\"run(builder,D,N,True,data);assert builder.num_allocated_qubits==entry\","
        " \"builder.info_tag('@stage:finish_ret');run(builder,D,N,True,data);builder.info_tag('@stage:END');assert builder.num_allocated_qubits==entry\")\n"
        "_fh.write_text(_t)\n"
    )
    t = t.replace(anchor, ins + anchor)
    assert t.count("--fuse-phase'") == 1, "frozen args anchor"
    t = t.replace("--fuse-phase'", f"--fuse-phase --cap {cap}'")
    if first_tail != 17:
        assert t.count("--first-tail 17") == 1, "first-tail anchor"
        t = t.replace("--first-tail 17", f"--first-tail {first_tail}")
    if variant != "timed-mask":
        assert t.count("--variant timed-mask") == 1, "variant anchor"
        t = t.replace("--variant timed-mask", f"--variant {variant}")
    fe.write_text(t)

    patch_component(dst / "repo/tools/dqi_pair_v12/component.py", name)
    return dst


def tail(path: Path, n: int = 2500) -> str:
    try:
        return path.read_text(errors="replace")[-n:]
    except Exception:
        return ""


def build(name: str, cap: int, max_hops: int, cpu: int,
          first_tail: int = 17, variant: str = "timed-mask") -> dict:
    rec = {"name": name, "cap": cap, "max_hops": max_hops, "cpu": cpu,
           "first_tail": first_tail, "variant": variant,
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.time()
    try:
        kit = prepare(name, cap, max_hops, first_tail, variant)
        out = ROOT / name / "out"
        cmd = [sys.executable, str(kit / "rebuild.py"),
               "--official", str(OFFICIAL), "--python", sys.executable,
               "--out", str(out), "--no-sandbox", "--cpu", str(cpu)]
        rec["cmd"] = cmd
        log = ROOT / name / "build.log"
        with open(log, "w") as fh:
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               timeout=3600, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        rec["rc"] = p.returncode
        rec["log_tail"] = tail(log)
        rb = out / "rebuild.json"
        if rb.is_file():
            rec["rebuild"] = json.loads(rb.read_text())
        rep = out / "build/driver_report.json"
        if rep.is_file():
            rec["driver_report"] = json.loads(rep.read_text())
        st = out / "build/stage_trace.json"
        if st.is_file():
            rec["stage_trace"] = json.loads(st.read_text())
        kmb = out / "build/dqi.kmb"
        rec["dqi_exists"] = kmb.is_file()
        if kmb.is_file():
            rec["dqi_bytes"] = kmb.stat().st_size
        full = out / "build/full.kmb"
        rec["full_exists"] = full.is_file()
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-4000:]
    rec["seconds"] = round(time.time() - t0, 1)
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return rec


PAID = {"CCX", "CCZ", "CSWAP", "CCX_CARRY"}


def stage_profile(name: str) -> dict:
    """Count Toffoli-class lines between @stage markers in the unretained full.kmb."""
    sys.path.insert(0, str(OFFICIAL / "kickmix"))
    import kickmix as km

    out = ROOT / name / "out"
    kmb = out / "build/full.kmb"
    kmx = ROOT / name / "full.kmx"
    res = {"kmb": str(kmb), "kmx_bytes": None}
    t0 = time.time()
    c = km.Circuit.from_file(str(kmb))
    res["num_qubits"] = c.num_qubits
    res["num_bits"] = c.num_bits
    res["static_toffoli_like"] = c.operation_statistics().num_toffoli_like
    res["stats"] = dict(c.operation_statistics())
    c.to_file(str(kmx), format="kmx")
    del c
    res["kmx_bytes"] = kmx.stat().st_size
    counts = {}
    cur = "pre"
    other = {}
    with open(kmx, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("INFO_TAG"):
                i = line.find('"')
                j = line.rfind('"')
                if i >= 0 and j > i:
                    text = line[i + 1:j]
                    if text.startswith("@stage:"):
                        nm = text[len("@stage:"):]
                        if nm == "END":
                            cur = "between"
                        else:
                            cur = nm
                            counts.setdefault(nm, 0)
                continue
            tok = line.split(None, 1)[0] if line.strip() else ""
            if tok in PAID:
                counts[cur] = counts.get(cur, 0) + 1
            elif tok:
                other[tok] = other.get(tok, 0) + 1
    res["stage_counts"] = counts
    res["stage_sum"] = sum(counts.values())
    res["stage_match"] = res["stage_sum"] == res["static_toffoli_like"]
    res["op_hist"] = dict(sorted(other.items(), key=lambda kv: -kv[1])[:30])
    res["seconds"] = round(time.time() - t0, 1)
    try:
        kmx.unlink()
    except Exception:
        pass
    return res


def quick_verify(name: str, shots: int = 4096, workers: int = 4) -> dict:
    kmb = ROOT / name / "out/build/dqi.kmb"
    rec = {"name": name, "shots": shots, "workers": workers}
    if not kmb.is_file():
        rec["error"] = "dqi.kmb missing"
        return rec
    t0 = time.time()
    cmd = [sys.executable, str(OFFICIAL / "verifiers/dqi/verify_submission_dqi.py"),
           str(kmb), "--num-shots", str(shots), "--batch-size", "256",
           "--max-workers", str(workers)]
    env = dict(os.environ, PYTHONPATH=str(OFFICIAL / "kickmix"), PYTHONUNBUFFERED="1")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=env)
        rec["rc"] = p.returncode
        rec["stdout"] = p.stdout[-6000:]
        rec["stderr"] = p.stderr[-3000:]
        try:
            rec["summary"] = json.loads(p.stdout[p.stdout.find("{"):])
        except Exception:
            pass
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def main():
    find_inputs()
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    SUMMARY["cpus"] = cpus
    # v1 (no per-variant /tmp yet): cap889 failed, cap890 built (Q890 333,124.7 T),
    # cap892/896 failed on the shared /tmp/conf_build.  v2: base889, tail15, tail19,
    # retain32.  v3: base889 + tail19 with the fusion_hook finish markers.
    # Re-run any row by replacing this list, e.g.:
    #   ("cap890", 890, 8, 17, "timed-mask")
    #   ("tail15", 889, 8, 15, "timed-mask")
    #   ("retain32", 889, 32, 17, "timed-mask")
    variants = [
        ("base889", 889, 8, 17, "timed-mask"),
        ("tail19", 889, 8, 19, "timed-mask"),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(variants)) as ex:
        futs = {ex.submit(build, n, c, h, cpus[i % len(cpus)], ft, var): n
                for i, (n, c, h, ft, var) in enumerate(variants)}
        for fut in concurrent.futures.as_completed(futs):
            n = futs[fut]
            try:
                SUMMARY["builds"][n] = fut.result()
            except Exception as exc:
                SUMMARY["builds"][n] = {"error": f"{type(exc).__name__}: {exc}"}
            print("BUILT", n, json.dumps({k: SUMMARY["builds"][n].get(k) for k in
                                            ("rc", "seconds", "dqi_exists")}), flush=True)

    # Stage profile of the base build (also proves the tags survive the pipeline).
    try:
        SUMMARY["stage_profile"] = stage_profile("base889")
        print("STAGE_PROFILE", json.dumps(SUMMARY["stage_profile"]["stage_counts"]), flush=True)
    except Exception as exc:
        SUMMARY["stage_profile"] = {"error": f"{type(exc).__name__}: {exc}",
                                    "traceback": traceback.format_exc()[-3000:]}

    # Quick verify the base and any variant whose static T is below 305e9's static
    # analogue.  Estimate the mean/static ratio from the base if available.
    try:
        SUMMARY["verify_base"] = quick_verify("base889")
        print("VERIFY_BASE", json.dumps({k: SUMMARY["verify_base"].get(k) for k in
                                         ("rc", "seconds", "summary")})[:1500], flush=True)
    except Exception as exc:
        SUMMARY["verify_base"] = {"error": f"{type(exc).__name__}: {exc}"}

    # Also quick-verify the lowest-static cap variant (if it is not base).
    try:
        vals = []
        for n, r in SUMMARY["builds"].items():
            dr = r.get("driver_report") or {}
            if dr.get("static_toffoli_like"):
                vals.append((dr["static_toffoli_like"], n))
        vals.sort()
        if vals and vals[0][1] != "base889":
            SUMMARY["verify_best"] = quick_verify(vals[0][1])
            print("VERIFY_BEST", vals[0][1], json.dumps(
                {k: SUMMARY["verify_best"].get(k) for k in ("rc", "seconds", "summary")})[:1500], flush=True)
    except Exception as exc:
        SUMMARY["verify_best"] = {"error": f"{type(exc).__name__}: {exc}"}

    SUMMARY["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (WORK / "summary.json").write_text(json.dumps(SUMMARY, indent=1))
    (ROOT / "summary.json").write_text(json.dumps(SUMMARY, indent=1))
    print("DONE", json.dumps({"builds": {n: {k: r.get(k) for k in
                                             ("rc", "seconds", "dqi_exists", "error")}
                                         for n, r in SUMMARY["builds"].items()},
                              "stage_match": SUMMARY.get("stage_profile", {}).get("stage_match"),
                              "finished": SUMMARY["finished"]}), flush=True)


if __name__ == "__main__":
    main()

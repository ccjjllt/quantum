"""Turn 4 v2 (`qcc-dqi-algo`): source-text flag probes on mliston-889Q `key_ret`.

v1 (`main_v1_ledger.py`) established the exact sub-stage ledger of `key_fwd`/`key_ret`
and proved that `rebuild.py` runs the emitter under `env -i` (so env-var knobs never
reach the build).  v2 therefore flips the flags by EDITING THE SOURCE TEXT of the
working copy, and verifies every variant with the official verifier at 4,096 shots
(17 s each):

  ripple0 : RIPPLE = False          -> drops the return guard (head_ripple + the 8
                                       deferred old-P mask payments) from key_ret
  carry0  : CARRY_ERASE = False     -> drops carry_erase (key_fwd) + carry_rebuild (key_ret)
  combo   : both

Reference (v1, same pipeline): Q 889, static 333,684, mean T 333,238.21, cost 313.737e9.
Nothing large is downloaded; the kernel deletes every .kmb before it exits and writes
only /kaggle/working/small/summary.json.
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
SMALL = WORK / "small"
SMALL.mkdir(parents=True, exist_ok=True)
ROOT = WORK / "mliston_t4v2"
ROOT.mkdir(parents=True, exist_ok=True)
SUMMARY = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "builds": {}}
KIT = None
OFFICIAL = None
R = 1.1912604648115832
BASE = {"Q": 889, "static": 333684, "mean_T": 333238.3017578125,
        "cost": 313736583783.7498, "errors": [0, 0]}

# tag markers (identical to v1)
TAGS = [
    ("        assert len(syndromes) == 70\n        Public.emit(builder, syndromes)",
     "        assert len(syndromes) == 70\n        builder.info_tag('@mk:public_fwd')\n"
     "        Public.emit(builder, syndromes)"),
    ("        mE31 = ext.hmr_flag(extraction.pop('E'))\n        gauge = Tail.gauge_prefix(builder, carry)",
     "        builder.info_tag('@mk:hmr_mE31')\n        mE31 = ext.hmr_flag(extraction.pop('E'))\n"
     "        builder.info_tag('@mk:gauge_prefix')\n        gauge = Tail.gauge_prefix(builder, carry)"),
    ("        N, D, endrec = SE.forward(builder, heads, *syndromes[66:70], carry[:12])",
     "        builder.info_tag('@mk:endnode_fwd')\n"
     "        N, D, endrec = SE.forward(builder, heads, *syndromes[66:70], carry[:12])"),
    ("            Synthesis.emit_closing(builder, old_N, old_D, old_P, rec)",
     "            builder.info_tag('@mk:synth_close_%02d' % int(rec.node_index))\n"
     "            Synthesis.emit_closing(builder, old_N, old_D, old_P, rec)"),
    ("        def ripple(carrier):\n            head_ripple(",
     "        def ripple(carrier):\n            builder.info_tag('@mk:ripple')\n            head_ripple("),
    ("        (_, lam, _), (Ep, mz) = SE.reverse(",
     "        builder.info_tag('@mk:endnode_ret')\n        (_, lam, _), (Ep, mz) = SE.reverse("),
    ("        Tail.gauge_return(builder, carry, gauge)\n        extraction['E'] = Ep; extraction['mz'] = mz\n"
     "        ext.closing(builder, heads, carry, extraction, stage=stage)",
     "        builder.info_tag('@mk:gauge_return')\n        Tail.gauge_return(builder, carry, gauge)\n"
     "        extraction['E'] = Ep; extraction['mz'] = mz\n"
     "        builder.info_tag('@mk:ext_closing')\n"
     "        ext.closing(builder, heads, carry, extraction, stage=stage)"),
    ("        Public.emit(builder, record['syndromes'], True)",
     "        builder.info_tag('@mk:public_ret')\n        Public.emit(builder, record['syndromes'], True)"),
]
FLAG_RIPPLE = ("RIPPLE = True\nRIPPLE_SLOTS", "RIPPLE = False\nRIPPLE_SLOTS")
FLAG_CARRY = ("CARRY_ERASE = True", "CARRY_ERASE = False")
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
        b.info_tag('@mk:' + _n)
        _trace.append(dict(name=_n, alloc=b.num_allocated_qubits, t=round(_time.time() - _t0, 2)))
    def _wrap(_owner, _attr, _n):
        _fn = getattr(_owner, _attr)
        def _g(*_a, **_kw):
            b.info_tag('@stage:' + _n)
            _trace.append(dict(name=_n + '_in', alloc=b.num_allocated_qubits, t=round(_time.time() - _t0, 2)))
            _r = _fn(*_a, **_kw)
            b.info_tag('@stage:END')
            _trace.append(dict(name=_n + '_out', alloc=b.num_allocated_qubits, t=round(_time.time() - _t0, 2)))
            return _r
        setattr(_owner, _attr, _g)
    _wrap(V7, 'emit_key_prefix', 'key_fwd')
    _wrap(V7, 'emit_key_closing', 'key_ret')
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda _m: None)
    assert b.num_allocated_qubits == 840, b.num_allocated_qubits
    (a.out/'stage_trace.json').write_text(_json.dumps(_trace, indent=1))"""


def find_inputs():
    global KIT, OFFICIAL
    kits = [p.parent for p in INPUT.rglob("rebuild.py")
            if p.parent.name == "dqi" and (p.parent / "repo").is_dir()
            and "vqcc-milestone-generators" in p.as_posix()]
    assert kits, "mliston dqi kit not found"
    KIT = kits[0]
    OFFICIAL = next(INPUT.rglob("verify_submission_dqi.py")).parents[2]
    assert (OFFICIAL / "kickmix" / "kickmix.so").is_file()


def patch(path: Path, pairs, must=True):
    s = path.read_text()
    done, failed = 0, []
    for old, new in pairs:
        if s.count(old) == 1:
            s = s.replace(old, new)
            done += 1
        else:
            failed.append({"anchor": old.splitlines()[0][:70], "count": s.count(old)})
    path.write_text(s)
    if must and failed:
        raise RuntimeError(f"anchor failure in {path.name}: {failed}")
    return {"patched": done, "failed": failed}


def prepare(name: str, flags, cap: int = 889) -> dict:
    dst = ROOT / name / "dqi"
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(KIT, dst)
    comp = dst / "repo/tools/dqi_pair_v12/component.py"
    s = comp.read_text()
    assert s.count(COMPONENT_OLD) == 1 and s.count("Path('/tmp/conf_build')") == 1
    comp.write_text(s.replace("Path('/tmp/conf_build')", f"Path('/tmp/conf_build_{name}')")
                     .replace(COMPONENT_OLD, COMPONENT_NEW))
    ce = dst / "repo/tools/dqi_pair_v12/confluent_ext.py"
    s = ce.read_text()
    if "RIPPLE = True" not in s or "CARRY_ERASE = True" not in s:
        raise RuntimeError("pristine flag anchors missing")
    rep = patch(ce, TAGS + list(flags))
    fe = dst / "repo/runs/20261119T035200Z-dqi-split-finish/jet_terminal17_kit/frozen_entry.py"
    t = fe.read_text()
    anchor = "source=frozen/'runs/20261119T035200Z-dqi-split-finish/terminal_jet_latest.py'"
    assert t.count(anchor) == 1
    ins = ("\n_rn = frozen/'runs/20261117T214100Z-dqi-direct-bezout/run_narrow.py'\n"
           "_t = _rn.read_text()\n"
           "_t = _t.replace('choices=[878,884,888,889]', 'choices=None')\n"
           "_rn.write_text(_t)\n")
    t = t.replace(anchor, ins + anchor)
    assert t.count("--fuse-phase'") == 1
    fe.write_text(t.replace("--fuse-phase'", f"--fuse-phase --cap {cap}'"))
    rep["flags"] = [f[0].splitlines()[0] for f in flags]
    rep["cap"] = cap
    return rep


def tail(p: Path, n=1200):
    try:
        return p.read_text(errors="replace")[-n:]
    except Exception:
        return ""


def build(name: str, flags, cpu: int) -> dict:
    rec = {"name": name, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.time()
    try:
        rec["patch"] = prepare(name, flags)
        out = ROOT / name / "out"
        cmd = [sys.executable, str(ROOT / name / "dqi/rebuild.py"),
               "--official", str(OFFICIAL), "--python", sys.executable,
               "--out", str(out), "--no-sandbox", "--cpu", str(cpu)]
        log = ROOT / name / "build.log"
        with open(log, "w") as fh:
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=5400,
                               env=dict(os.environ, PYTHONUNBUFFERED="1"))
        rec["rc"] = p.returncode
        rec["log_tail"] = tail(log)
        rep = out / "build/driver_report.json"
        if rep.is_file():
            rec["driver"] = json.loads(rep.read_text())
        rec["dqi_kmb"] = (out / "build/dqi.kmb").is_file()
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def verify(name: str, shots: int = 4096) -> dict:
    kmb = ROOT / name / "out/build/dqi.kmb"
    rec = {"shots": shots}
    if not kmb.is_file():
        return {"error": "dqi.kmb missing"}
    cmd = [sys.executable, str(OFFICIAL / "verifiers/dqi/verify_submission_dqi.py"),
           str(kmb), "--num-shots", str(shots), "--batch-size", "256", "--max-workers", "4"]
    env = dict(os.environ, PYTHONPATH=str(OFFICIAL / "kickmix"), PYTHONUNBUFFERED="1")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=env)
    rec["rc"] = p.returncode
    try:
        rec["summary"] = json.loads(p.stdout[p.stdout.find("{"):])
    except Exception:
        rec["stdout_tail"] = p.stdout[-1200:]
        rec["stderr_tail"] = p.stderr[-800:]
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def cleanup(name: str):
    """remove every large artefact so `kaggle kernels output` can never pull a .kmb"""
    out = ROOT / name / "out"
    for pat in ("build/*.kmb*", "build/*.kmx", "full.kmx", "*.kmb", "*.kmx"):
        for f in list(out.glob(pat)) if out.is_dir() else []:
            try:
                f.unlink()
            except Exception:
                pass
    for f in list(ROOT.glob(f"{name}/**/*.kmb")) + list(ROOT.glob(f"{name}/**/*.kmx")):
        try:
            f.unlink()
        except Exception:
            pass


def main():
    find_inputs()
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    variants = [("ripple0", [FLAG_RIPPLE]), ("carry0", [FLAG_CARRY]),
                ("combo", [FLAG_RIPPLE, FLAG_CARRY])]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(variants)) as ex:
        futs = {ex.submit(build, n, fl, cpus[i % len(cpus)]): n
                for i, (n, fl) in enumerate(variants)}
        for fut in concurrent.futures.as_completed(futs):
            n = futs[fut]
            try:
                SUMMARY["builds"][n] = fut.result()
            except Exception as exc:
                SUMMARY["builds"][n] = {"error": f"{type(exc).__name__}: {exc}"}
            print("BUILT", n, json.dumps({k: SUMMARY["builds"][n].get(k) for k in
                                          ("rc", "seconds", "dqi_kmb", "error")}), flush=True)
    for n, r in SUMMARY["builds"].items():
        dr = r.get("driver") or {}
        r["Q"] = dr.get("qubits")
        r["static"] = dr.get("static_toffoli_like")
        r["sha"] = dr.get("output_sha256")
    for n, r in SUMMARY["builds"].items():
        if not r.get("dqi_kmb"):
            continue
        try:
            v = verify(n)
        except Exception as exc:
            v = {"error": f"{type(exc).__name__}: {exc}"}
        s = v.get("summary") or {}
        r["verify"] = {k: s.get(k) for k in ("status", "value_errors", "phase_errors",
                                             "toffoli_count", "num_qubits", "score")}
        r["verify"]["rc"] = v.get("rc")
        r["verify"]["seconds"] = v.get("seconds")
        if s.get("toffoli_count"):
            r["mean_T"] = s["toffoli_count"]
            r["cost"] = R * (s["num_qubits"] ** 2) * s["toffoli_count"]
            r["cost_vs_base_pct"] = 100 * (r["cost"] / BASE["cost"] - 1)
        r["delta_static"] = (r["static"] - BASE["static"]) if r.get("static") else None
        print("VERIFIED", n, json.dumps({k: r.get(k) for k in
                                         ("Q", "static", "mean_T", "delta_static", "cost_vs_base_pct")}),
              flush=True)
        cleanup(n)
    SUMMARY["base"] = BASE
    SUMMARY["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (SMALL / "summary.json").write_text(json.dumps(SUMMARY, indent=1))
    print("DONE", json.dumps({n: {k: r.get(k) for k in ("Q", "static", "mean_T", "delta_static",
                                                       "cost_vs_base_pct", "error")}
                              for n, r in SUMMARY["builds"].items()}), flush=True)


if __name__ == "__main__":
    main()

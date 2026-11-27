"""Turn 4 (`qcc-dqi-algo`): exact sub-block dissection of mliston-889Q `key_fwd` (90,647 T)
and `key_ret` (106,143 T) -- ownership: only the two `key` stages + key-stage width.

Kernel: qingyu1232/qcc-dqi-mliston-key-audit-20261127 (CPU, no GPU, no internet)
Datasets: mliston/vqcc-milestone-generators-32-30740 + competition data.

What it does (one build per variant, all from source):
  1. patches the *working copy* of `repo/tools/dqi_pair_v12/confluent_ext.py` with `@mk:` INFO_TAG
     markers at every region boundary of `emit_key_prefix` / `emit_key_closing` (public geometry,
     hmr_flag, gauge prefix/return, end-node fwd/ret, per-synthesis-node closing, ripple, ext.closing,
     public uncompute) and routes the generator's own `stage(...)` callback (per-chained-node
     `confluent_prefix_node_NN` / `confluent_return_node_NN` / `synthesis_prefix`) into tags;
  2. makes the two return-side flags (`DQI_RIPPLE`, `DQI_CARRY_ERASE`) env-switchable so the price
     of the return guard and of erase+rebuild can be measured;
  3. builds `full.kmb` + `dqi.kmb`, streams the full tape once to attribute EVERY Toffoli-like op to
     its innermost tag (last-tag-wins), and records `num_allocated_qubits` at every tag;
  4. quick-verifies (4,096 official shots) any variant that is cheaper than base.
Nothing large is downloaded; only small JSON/log summaries are written.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
ROOT = WORK / "mliston_t4"
ROOT.mkdir(parents=True, exist_ok=True)
SUMMARY = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "builds": {}, "notes": []}
KIT = None
OFFICIAL = None
PAID = {"CCX", "CCZ", "CSWAP", "CCX_CARRY"}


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
    SUMMARY["python_version"] = sys.version.split()[0]


# ---------------------------------------------------------------- component.py patch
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
    _WANT = ('confluent', 'synthesis', 'sync', 'end_node', 'gauge', 'ripple', 'key', 'public')

    def _mark(_n, _alloc=None):
        b.info_tag('@mk:' + _n)
        _trace.append(dict(name=_n, alloc=b.num_allocated_qubits, t=round(_time.time() - _t0, 2)))

    def _sub(_m):
        try:
            if isinstance(_m, dict):
                _n = 'sub_%s_%02d' % (str(_m.get('stage')), int(_m.get('node', -1)))
            else:
                _n = 'sub_' + str(_m)
        except Exception:
            return
        if _n.startswith(tuple('sub_' + w for w in _WANT)):
            _mark(_n)

    def _wrap(_owner, _attr, _n):
        _fn = getattr(_owner, _attr)
        def _g(*_a, **_kw):
            b.info_tag('@stage:' + _n)
            _trace.append(dict(name=_n + '_in', alloc=b.num_allocated_qubits,
                               t=round(_time.time() - _t0, 2)))
            _r = _fn(*_a, **_kw)
            b.info_tag('@stage:END')
            _trace.append(dict(name=_n + '_out', alloc=b.num_allocated_qubits,
                               t=round(_time.time() - _t0, 2)))
            return _r
        setattr(_owner, _attr, _g)

    _wrap(V7, 'emit_key_prefix', 'key_fwd')
    _wrap(V7, 'emit_key_closing', 'key_ret')
    _wrap(V7.Adaptive, 'open_gauge', 'gauge_open')
    _wrap(V7.Adaptive, 'close_gauge', 'gauge_close')
    _wrap(V7.Adaptive, 'emit_scan', 'scan')
    _wrap(V7.P.Finish, 'emit_prefix', 'finish_fwd')
    _wrap(V7.P.Finish, 'emit_closing_keep_inverse', 'finish_ret')
    _wrap(V7.NewOuter, 'emit_prefix', 'conversion_fwd')
    _wrap(V7.P.Seam, 'outer_closing_with_inverse', 'conversion_ret')
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=_sub)
    assert b.num_allocated_qubits == 840, b.num_allocated_qubits
    (a.out/'stage_trace.json').write_text(_json.dumps(_trace, indent=1))"""


# ---------------------------------------------------------------- confluent_ext.py patch
CE = "repo/tools/dqi_pair_v12/confluent_ext.py"
PATCHES = [
    # env-switchable return-side flags
    ("CARRY_ERASE = True",
     "CARRY_ERASE = _os.environ.get('DQI_CARRY_ERASE', '1') == '1'"),
    ("RIPPLE = True\nRIPPLE_SLOTS",
     "RIPPLE = _os.environ.get('DQI_RIPPLE', '1') == '1'\nRIPPLE_SLOTS"),
    # ---- key_fwd regions
    ("        assert len(syndromes) == 70\n        Public.emit(builder, syndromes)",
     "        assert len(syndromes) == 70\n        builder.info_tag('@mk:public_fwd')\n"
     "        Public.emit(builder, syndromes)"),
    ("        mE31 = ext.hmr_flag(extraction.pop('E'))\n        gauge = Tail.gauge_prefix(builder, carry)",
     "        builder.info_tag('@mk:hmr_mE31')\n        mE31 = ext.hmr_flag(extraction.pop('E'))\n"
     "        builder.info_tag('@mk:gauge_prefix')\n        gauge = Tail.gauge_prefix(builder, carry)"),
    ("        N, D, endrec = SE.forward(builder, heads, *syndromes[66:70], carry[:12])",
     "        builder.info_tag('@mk:endnode_fwd')\n"
     "        N, D, endrec = SE.forward(builder, heads, *syndromes[66:70], carry[:12])"),
    # ---- key_ret regions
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


def patch_file(path: Path, pairs, tag: str):
    s = path.read_text()
    done, failed = [], []
    for old, new in pairs:
        if s.count(old) == 1:
            s = s.replace(old, new)
            done.append(old.splitlines()[0][:60])
        else:
            failed.append({"anchor": old.splitlines()[0][:80], "count": s.count(old)})
    for f in failed:                      # flag switches must not fail silently
        if f["anchor"].startswith(("CARRY_ERASE", "RIPPLE")):
            raise RuntimeError(f"critical anchor missing in {path.name}: {f}")
    path.write_text(s)
    return {"patched": len(done), "failed": failed}


def prepare(name: str, cap: int = 889) -> dict:
    dst = ROOT / name / "dqi"
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(KIT, dst)
    rep = {}
    comp = dst / "repo/tools/dqi_pair_v12/component.py"
    s = comp.read_text()
    assert s.count(COMPONENT_OLD) == 1, f"component anchor {s.count(COMPONENT_OLD)}"
    assert s.count("Path('/tmp/conf_build')") == 1, "conf_build anchor"
    s = s.replace("Path('/tmp/conf_build')", f"Path('/tmp/conf_build_{name}')")
    comp.write_text(s.replace(COMPONENT_OLD, COMPONENT_NEW))
    rep["confluent"] = patch_file(dst / CE, PATCHES, name)
    fe = dst / "repo/runs/20261119T035200Z-dqi-split-finish/jet_terminal17_kit/frozen_entry.py"
    t = fe.read_text()
    anchor = "source=frozen/'runs/20261119T035200Z-dqi-split-finish/terminal_jet_latest.py'"
    assert t.count(anchor) == 1, "frozen_entry anchor"
    ins = ("\n_rn = frozen/'runs/20261117T214100Z-dqi-direct-bezout/run_narrow.py'\n"
           "_t = _rn.read_text()\n"
           "_t = _t.replace('choices=[878,884,888,889]', 'choices=None')\n"
           "_rn.write_text(_t)\n")
    t = t.replace(anchor, ins + anchor)
    assert t.count("--fuse-phase'") == 1, "frozen args anchor"
    t = t.replace("--fuse-phase'", f"--fuse-phase --cap {cap}'")
    fe.write_text(t)
    rep["cap"] = cap
    return rep


def tail(path: Path, n: int = 1500) -> str:
    try:
        return path.read_text(errors="replace")[-n:]
    except Exception:
        return ""


def build(name: str, env_extra: dict, cpu: int) -> dict:
    rec = {"name": name, "env": env_extra, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.time()
    try:
        rec["patch"] = prepare(name)
        out = ROOT / name / "out"
        cmd = [sys.executable, str(ROOT / name / "dqi/rebuild.py"),
               "--official", str(OFFICIAL), "--python", sys.executable,
               "--out", str(out), "--no-sandbox", "--cpu", str(cpu)]
        log = ROOT / name / "build.log"
        env = dict(os.environ, PYTHONUNBUFFERED="1", **env_extra)
        with open(log, "w") as fh:
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=5400, env=env)
        rec["rc"] = p.returncode
        rec["log_tail"] = tail(log)
        for key, rel in (("rebuild", "rebuild.json"), ("driver_report", "build/driver_report.json"),
                         ("stage_trace", "build/stage_trace.json")):
            f = out / rel
            if f.is_file():
                rec[key] = json.loads(f.read_text())
        rec["dqi_kmb"] = (out / "build/dqi.kmb").is_file()
        rec["full_kmb"] = (out / "build/full.kmb").is_file()
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-3000:]
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


# ---------------------------------------------------------------- tape ledger
def ledger(name: str) -> dict:
    sys.path.insert(0, str(OFFICIAL / "kickmix"))
    import kickmix as km
    out = ROOT / name / "out"
    kmb = out / "build/full.kmb"
    c = km.Circuit.from_file(str(kmb))
    res = {"num_qubits": c.num_qubits, "num_bits": c.num_bits,
           "static": c.operation_statistics().num_toffoli_like}
    kmx = ROOT / name / "full.kmx"
    c.to_file(str(kmx), format="kmx")
    del c
    counts = defaultdict(int)
    per_top = defaultdict(lambda: defaultdict(int))
    top = None
    stack = []
    cur = "root"
    t0 = time.time()
    with open(kmx, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("INFO_TAG"):
                a = line.find('"'); b = line.rfind('"')
                if a >= 0 and b > a:
                    txt = line[a + 1:b]
                    if txt.startswith("@stage:"):
                        nm = txt[7:]
                        if nm == "END":
                            if stack:
                                stack.pop()
                        else:
                            stack.append(nm)
                        top = stack[-1] if stack else None
                    elif txt.startswith("@mk:"):
                        cur = txt[4:]
                continue
            tok = line.split(None, 1)[0] if line.strip() else ""
            if tok in PAID:
                counts[cur] += 1
                per_top[top][cur] += 1
    res["ledger"] = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
    res["sum"] = sum(counts.values())
    res["reconciles"] = res["sum"] == res["static"]
    res["seconds"] = round(time.time() - t0, 1)
    # normalised rollup (strip trailing node index)
    roll = defaultdict(int)
    roll_top = defaultdict(lambda: defaultdict(int))
    for k, v in counts.items():
        nk = k
        nk = re.sub(r"_(?:node_)?\d+$", "", nk)
        nk = re.sub(r"_\d+$", "", nk)
        nk = nk.replace("_in", "").replace("_out", "")
        roll[nk] += v
    for tp, d in per_top.items():
        for k, v in d.items():
            nk = re.sub(r"_\d+$", "", k).replace("_in", "").replace("_out", "")
            roll_top[tp][nk] += v
    res["rollup"] = dict(sorted(roll.items(), key=lambda kv: -kv[1]))
    res["rollup_by_top"] = {k: dict(sorted(v.items(), key=lambda kv: -kv[1]))
                            for k, v in roll_top.items()}
    try:
        kmx.unlink()
    except Exception:
        pass
    return res


def alloc_profile(trace) -> dict:
    """Peak num_allocated_qubits overall and inside key_fwd / key_ret."""
    if not trace:
        return {}
    peak = max(trace, key=lambda e: e.get("alloc") or 0)
    out = {"peak_alloc": peak.get("alloc"), "peak_at": peak.get("name")}
    seq = [e for e in trace if e.get("name")]
    for region in ("key_fwd", "key_ret"):
        inside, on = [], False
        for e in seq:
            if e["name"] == region + "_in":
                on = True
                continue
            if e["name"] == region + "_out":
                on = False
                continue
            if on:
                inside.append(e)
        if inside:
            m = max(inside, key=lambda e: e.get("alloc") or 0)
            out[region] = {"peak_alloc": m.get("alloc"), "peak_at": m.get("name"),
                           "first_alloc": inside[0].get("alloc"), "n_marks": len(inside)}
    top = sorted(seq, key=lambda e: -(e.get("alloc") or 0))[:12]
    out["top_alloc_marks"] = [{"name": e["name"], "alloc": e.get("alloc")} for e in top]
    return out


def quick_verify(name: str, shots: int = 4096, workers: int = 4) -> dict:
    kmb = ROOT / name / "out/build/dqi.kmb"
    rec = {"name": name, "shots": shots}
    if not kmb.is_file():
        rec["error"] = "dqi.kmb missing"
        return rec
    cmd = [sys.executable, str(OFFICIAL / "verifiers/dqi/verify_submission_dqi.py"),
           str(kmb), "--num-shots", str(shots), "--batch-size", "256",
           "--max-workers", str(workers)]
    env = dict(os.environ, PYTHONPATH=str(OFFICIAL / "kickmix"), PYTHONUNBUFFERED="1")
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=5400, env=env)
        rec["rc"] = p.returncode
        rec["stdout"] = p.stdout[-4000:]
        try:
            rec["summary"] = json.loads(p.stdout[p.stdout.find("{"):])
        except Exception:
            rec["stderr"] = p.stderr[-1500:]
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def main():
    find_inputs()
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    SUMMARY["cpus"] = cpus
    variants = [
        ("base", {}, 889),
        ("ripple0", {"DQI_RIPPLE": "0"}, 889),
        ("carry0", {"DQI_CARRY_ERASE": "0"}, 889),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(variants)) as ex:
        futs = {ex.submit(build, n, e, cpus[i % len(cpus)]): n
                for i, (n, e, cap) in enumerate(variants)}
        for fut in concurrent.futures.as_completed(futs):
            n = futs[fut]
            try:
                SUMMARY["builds"][n] = fut.result()
            except Exception as exc:
                SUMMARY["builds"][n] = {"error": f"{type(exc).__name__}: {exc}"}
            r = SUMMARY["builds"][n]
            print("BUILT", n, json.dumps({"rc": r.get("rc"), "s": r.get("seconds"),
                                          "dqi": r.get("dqi_kmb"), "err": r.get("error")}), flush=True)
    for n in SUMMARY["builds"]:
        r = SUMMARY["builds"][n]
        r["alloc"] = alloc_profile(r.get("stage_trace"))
    try:
        SUMMARY["ledger_base"] = ledger("base")
        print("LEDGER", json.dumps(SUMMARY["ledger_base"]["rollup_by_top"].get("key_fwd", {}),
                                   indent=0)[:1800], flush=True)
        print("LEDGER_RET", json.dumps(SUMMARY["ledger_base"]["rollup_by_top"].get("key_ret", {}),
                                       indent=0)[:1800], flush=True)
    except Exception as exc:
        SUMMARY["ledger_base"] = {"error": f"{type(exc).__name__}: {exc}",
                                  "traceback": traceback.format_exc()[-2500:]}
    # verify anything cheaper than base
    try:
        base_static = (SUMMARY["ledger_base"] or {}).get("static")
        for n, r in SUMMARY["builds"].items():
            dr = r.get("driver_report") or {}
            st = dr.get("static_toffoli_like")
            r["static_report"] = st
            if n != "base" and st and base_static and st < base_static:
                SUMMARY.setdefault("verify", {})[n] = quick_verify(n)
                print("VERIFY", n, json.dumps(SUMMARY["verify"][n].get("summary"))[:900], flush=True)
    except Exception as exc:
        SUMMARY["verify_error"] = f"{type(exc).__name__}: {exc}"
    SUMMARY["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (WORK / "summary.json").write_text(json.dumps(SUMMARY, indent=1))
    print("DONE", json.dumps({"builds": {n: {k: r.get(k) for k in ("rc", "seconds", "dqi_kmb", "error", "static_report")}
                                          for n, r in SUMMARY["builds"].items()},
                              "ledger_ok": (SUMMARY.get("ledger_base") or {}).get("reconciles")}), flush=True)


if __name__ == "__main__":
    main()

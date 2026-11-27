"""Turn 5 v2 (`qcc-dqi-algo`): dissect mliston's `Synthesis.emit_closing` and bound it.

v1 findings that shape v2 (both measured, kept in the record):
  * `fused_crt_synthesis.emit_closing` is NOT the executed closing: `integrated_pipeline`
    rebinds `Synthesis.Arithmetic = gf24_nested_norm` (because options.nested_norm=True), and
    `npclose.install` (lane dqi_close v11) ALREADY replaces `gf24_nested_norm.emit_closing`
    with its norm-preserving body for unguarded records.  Evidence: v1's `np24` build patched
    `gf24_arithmetic` instead and reported `{"replaced": 0, "kept": 0}` with a byte-identical
    `dqi.kmb` (sha `3c03fa53…`, static 333,684, 4,096-shot 0/0 PASS) — i.e. that module is
    off-path, and the closing is already the optimised one.
  * v1's `tag` build died in 5.7 s on a missing `defaultdict` import in the component patch.

v2 therefore does two things:
  `tag`  -- instrument the REAL closing module (`Synthesis.Arithmetic`) plus the helpers that
            npclose._body imports (`tower_inverse.{product,xor_product,init_norm,erase_norm,
            phase_product}`, `nested_norm_inverse.inverse_six_deferred`,
            `scalar_inverse_phase.phase_inverse_six`), with start-of-call markers for every
            synthesis node and start-of-iteration markers inside `Ext.prefix`/`Ext.closing`.
            -> exact composition of the uniform +256 T/node and of the return iterations.
  `stub` -- CEILING bound: replace the closing by a mask-freeing stub on calls coming from
            `fused_crt_synthesis` only (key-side), to measure the total static T that ANY
            closing rewrite could ever recover.  Expected to FAIL verification (it is a bound,
            not a candidate).

Source-text only (`rebuild.py` runs `env -i -I`).  All .kmb/.kmx are deleted inside the kernel.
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
from collections import defaultdict
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
SMALL = WORK / "small"
SMALL.mkdir(parents=True, exist_ok=True)
ROOT = WORK / "mliston_t5v2"
ROOT.mkdir(parents=True, exist_ok=True)
SUMMARY = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "builds": {}}
KIT = None
OFFICIAL = None
R = 1.1912604648115832
BASE = {"Q": 889, "static": 333684, "mean_T": 333238.3017578125,
        "cost": 313736583783.7498, "sha": "3c03fa53dd86be8e2ea3caa5d37597d371bc49426605a57a6ae8d31adc3c2ef3"}

COMPONENT_OLD = (
    "elif a.mode == 'full':\n"
    "    E = [b.create_classical_register(12, f\"E{i}\") for i in range(4095)]\n"
    "    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)\n"
    "    assert b.num_allocated_qubits == 840, b.num_allocated_qubits"
)

COMPONENT_TAG = """elif a.mode == 'full':
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]
    import json as _json, time as _time, traceback as _tb
    _t0 = _time.time(); _MAP = []; _CNT = {}; _CUR = ['root']; _INFO = {}

    def _mark(_n):
        try:
            b.info_tag('@mk:' + _n)
        except Exception:
            _INFO['mark_err'] = _INFO.get('mark_err', 0) + 1
        _CUR[0] = _n
        _MAP.append(dict(name=_n, alloc=b.num_allocated_qubits, t=round(_time.time() - _t0, 2)))

    def _cnt(_name, _fn):
        def _g(*_a, **_k):
            _key = _CUR[0] + '|' + _name
            _CNT[_key] = _CNT.get(_key, 0) + 1
            return _fn(*_a, **_k)
        return _g

    def _wrapmod(_mod, _names, _prefix):
        for _nm in _names:
            if _mod is not None and hasattr(_mod, _nm):
                try:
                    setattr(_mod, _nm, _cnt(_prefix + _nm, getattr(_mod, _nm)))
                except Exception:
                    _INFO.setdefault('wrap_fail', []).append(_prefix + _nm)

    try:
        _SYN = V7.P.Synthesis
        _ARX = getattr(_SYN, 'Arithmetic', None)
        _INFO['synthesis_module'] = getattr(_SYN, '__name__', '?')
        _INFO['synthesis_arith'] = getattr(_ARX, '__name__', '?')
        _p0, _c0 = _SYN.emit_prefix, _SYN.emit_closing
        def _synp(builder, N, D, P, i, *, guarded=False):
            _mark('synth_pre_%02d' % int(i))
            return _p0(builder, N, D, P, i, guarded=guarded)
        def _sync(builder, N, D, P, record):
            _mark('synth_close_%02d' % int(record.node_index))
            return _c0(builder, N, D, P, record)
        _SYN.emit_prefix, _SYN.emit_closing = _synp, _sync
    except Exception:
        _INFO['syn_wrap_err'] = _tb.format_exc()[-500:]
    try:
        _wrapmod(_ARX, ('emit_closing', 'product', 'xor_product', 'init_norm', 'erase_norm',
                        'phase_product', 'inverse_closed', 'repay_source_masks',
                        'free_product_mask'), 'A.')
        import tower_inverse as _TI
        _wrapmod(_TI, ('product', 'xor_product', 'init_norm', 'erase_norm', 'phase_product',
                       'inverse_twelve_deferred'), 'TI.')
        import nested_norm_inverse as _NNI
        _wrapmod(_NNI, ('inverse_six_deferred', 'inverse_twelve_deferred', 'repay_norm_entry'), 'NNI.')
        import scalar_inverse_phase as _SIP
        _wrapmod(_SIP, ('phase_inverse_six', 'phase_inverse_twelve_polynomial'), 'SIP.')
        import phase_inverse12 as _P12
        _wrapmod(_P12, ('phase_inverse_twelve_polynomial',), 'P12.')
    except Exception:
        _INFO['helper_wrap_err'] = _tb.format_exc()[-500:]
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda _m: None)
    assert b.num_allocated_qubits == 840, b.num_allocated_qubits
    (a.out/'stage_trace.json').write_text(_json.dumps(_MAP, indent=1))
    (a.out/'counters.json').write_text(_json.dumps({'info': _INFO, 'cnt': _CNT}, indent=1))"""

COMPONENT_STUB = """elif a.mode == 'full':
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]
    import json as _json, sys as _sys
    _ARX = V7.P.Synthesis.Arithmetic
    _orig = _ARX.emit_closing
    _STAT = {'stubbed': 0, 'kept': 0}

    def _caller(n=4):
        f = _sys._getframe(1)
        out = []
        for _ in range(n):
            f = f.f_back
            if f is None:
                break
            out.append(f.f_code.co_filename.rsplit('/', 1)[-1])
        return out

    def _stub(builder, source, value, record):
        if 'fused_crt_synthesis.py' in _caller():
            _STAT['stubbed'] += 1
            builder.free(record.old_target_mask)
            record.closed = True
            return
        _STAT['kept'] += 1
        return _orig(builder, source, value, record)
    _ARX.emit_closing = _stub
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda _m: None)
    assert b.num_allocated_qubits == 840, b.num_allocated_qubits
    (a.out/'stub.json').write_text(_json.dumps(_STAT, indent=1))"""

PATCH_EXT = [
    ("        for a in range(1, 17):\n            s = 2 * a - 1; W1, W2 = words[s], words[s + 1]",
     "        for a in range(1, 17):\n            builder.info_tag('@mk:fwd_iter_%02d' % a)\n"
     "            s = 2 * a - 1; W1, W2 = words[s], words[s + 1]"),
    ("        for a in reversed(range(1, 17)):\n            s = 2 * a - 1; W1, W2 = words[s], words[s + 1]",
     "        for a in reversed(range(1, 17)):\n            builder.info_tag('@mk:ret_iter_%02d' % a)\n"
     "            s = 2 * a - 1; W1, W2 = words[s], words[s + 1]"),
]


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


def prepare(name: str, kind: str, cap: int = 889) -> dict:
    dst = ROOT / name / "dqi"
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(KIT, dst)
    comp = dst / "repo/tools/dqi_pair_v12/component.py"
    s = comp.read_text()
    assert s.count(COMPONENT_OLD) == 1 and s.count("Path('/tmp/conf_build')") == 1
    new = COMPONENT_TAG if kind == "tag" else COMPONENT_STUB
    comp.write_text(s.replace("Path('/tmp/conf_build')", f"Path('/tmp/conf_build_{name}')")
                     .replace(COMPONENT_OLD, new))
    rep = {}
    if kind == "tag":
        rep["ext"] = patch(dst / "repo/tools/dqi_pair_v12/confluent_ext.py", PATCH_EXT)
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
    rep["cap"] = cap
    return rep


def tail(p: Path, n=1200):
    try:
        return p.read_text(errors="replace")[-n:]
    except Exception:
        return ""


def build(name: str, kind: str, cpu: int) -> dict:
    rec = {"name": name, "kind": kind, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.time()
    try:
        rec["patch"] = prepare(name, kind)
        out = ROOT / name / "out"
        cmd = [sys.executable, str(ROOT / name / "dqi/rebuild.py"),
               "--official", str(OFFICIAL), "--python", sys.executable,
               "--out", str(out), "--no-sandbox", "--cpu", str(cpu)]
        log = ROOT / name / "build.log"
        with open(log, "w") as fh:
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=5400,
                               env=dict(os.environ, PYTHONUNBUFFERED="1"))
        rec["rc"] = p.returncode
        rec["log_tail"] = tail(log, 2500)
        for key, rel in (("driver", "build/driver_report.json"), ("trace", "build/stage_trace.json"),
                         ("counters", "build/counters.json"), ("stub", "build/stub.json")):
            f = out / rel
            if f.is_file():
                rec[key] = json.loads(f.read_text())
        rec["dqi_kmb"] = (out / "build/dqi.kmb").is_file()
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


PAID = {"CCX", "CCZ", "CSWAP", "CCX_CARRY"}


def ledger(name: str) -> dict:
    sys.path.insert(0, str(OFFICIAL / "kickmix"))
    import kickmix as km
    out = ROOT / name / "out"
    c = km.Circuit.from_file(str(out / "build/full.kmb"))
    res = {"num_qubits": c.num_qubits, "static": c.operation_statistics().num_toffoli_like}
    kmx = ROOT / name / "full.kmx"
    c.to_file(str(kmx), format="kmx")
    del c
    counts = defaultdict(int)
    per_top = defaultdict(lambda: defaultdict(int))
    stack, cur, top = [], "root", None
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
    res["by_top"] = {k: dict(sorted(v.items(), key=lambda kv: -kv[1])) for k, v in per_top.items()}
    try:
        kmx.unlink()
    except Exception:
        pass
    return res


def verify(name: str, shots: int = 4096) -> dict:
    kmb = ROOT / name / "out/build/dqi.kmb"
    if not kmb.is_file():
        return {"error": "dqi.kmb missing"}
    cmd = [sys.executable, str(OFFICIAL / "verifiers/dqi/verify_submission_dqi.py"),
           str(kmb), "--num-shots", str(shots), "--batch-size", "256", "--max-workers", "4"]
    env = dict(os.environ, PYTHONPATH=str(OFFICIAL / "kickmix"), PYTHONUNBUFFERED="1")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=env)
    rec = {"rc": p.returncode, "seconds": round(time.time() - t0, 1)}
    try:
        s = json.loads(p.stdout[p.stdout.find("{"):])
        rec.update({k: s.get(k) for k in ("status", "value_errors", "phase_errors",
                                          "toffoli_count", "num_qubits", "score", "error")})
    except Exception:
        rec["stdout_tail"] = p.stdout[-1200:]
    return rec


def cleanup(name: str):
    for pat in ("out/build/*.kmb*", "out/build/*.kmx", "full.kmx"):
        for f in list(ROOT.glob(f"{name}/{pat}")):
            try:
                f.unlink()
            except Exception:
                pass


def main():
    find_inputs()
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    variants = [("tag", "tag"), ("stub", "stub")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(build, n, k, cpus[i % len(cpus)]): n
                for i, (n, k) in enumerate(variants)}
        for fut in concurrent.futures.as_completed(futs):
            n = futs[fut]
            try:
                SUMMARY["builds"][n] = fut.result()
            except Exception as exc:
                SUMMARY["builds"][n] = {"error": f"{type(exc).__name__}: {exc}"}
            r = SUMMARY["builds"][n]
            print("BUILT", n, json.dumps({k: r.get(k) for k in ("rc", "seconds", "dqi_kmb", "error")}),
                  flush=True)
    for n, r in SUMMARY["builds"].items():
        dr = r.get("driver") or {}
        r["Q"] = dr.get("qubits")
        r["static"] = dr.get("static_toffoli_like")
        r["sha"] = dr.get("output_sha256")
        r["delta_static"] = (r["static"] - BASE["static"]) if r.get("static") else None
    try:
        SUMMARY["ledger_tag"] = ledger("tag")
        print("LEDGER_OK", SUMMARY["ledger_tag"]["reconciles"], flush=True)
    except Exception as exc:
        SUMMARY["ledger_tag"] = {"error": f"{type(exc).__name__}: {exc}"}
    for n, r in SUMMARY["builds"].items():
        if not r.get("dqi_kmb"):
            continue
        try:
            v = verify(n)
        except Exception as exc:
            v = {"error": f"{type(exc).__name__}: {exc}"}
        r["verify"] = {k: v.get(k) for k in ("status", "value_errors", "phase_errors",
                                             "toffoli_count", "num_qubits", "rc", "error")}
        if v.get("toffoli_count"):
            r["mean_T"] = v["toffoli_count"]
            r["cost"] = R * (v["num_qubits"] ** 2) * v["toffoli_count"]
        print("VERIFIED", n, json.dumps(r["verify"])[:300], flush=True)
        cleanup(n)
    SUMMARY["base"] = BASE
    SUMMARY["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (SMALL / "summary.json").write_text(json.dumps(SUMMARY, indent=1))
    print("DONE", json.dumps({n: {k: r.get(k) for k in ("Q", "static", "delta_static", "error")}
                              for n, r in SUMMARY["builds"].items()}), flush=True)


if __name__ == "__main__":
    main()

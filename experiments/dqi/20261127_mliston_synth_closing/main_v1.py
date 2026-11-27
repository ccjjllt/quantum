"""Turn 5 (`qcc-dqi-algo`): attack mliston `Synthesis.emit_closing` (+8,616 T) and `ext_closing`.

Two builds, one kernel (CPU, no GPU, no internet):

  `tag`  -- instrumented base (no circuit change; INFO_TAG ops are free).  Adds
            start-of-iteration markers inside `Ext.prefix` / `Ext.closing`, start-of-call
            markers for every `Synthesis.emit_prefix` / `emit_closing` node, and per-tag
            counters on the paid helpers (`accumulate_product`, `gf24_arithmetic.product`,
            `xor_product`, `prior.inverse_twelve_deferred`, `phase_inverse_twelve_polynomial`)
            -> the exact composition of the uniform +256 T/node and of `ext_closing`.

  `np24` -- CANDIDATE.  `npclose.install` (lane dqi_close v11, already used for
            `P.Arithmetic`) is additionally installed on the *synthesis* arithmetic module
            `gf24_arithmetic`, scoped by caller to the key-side files only
            (`fused_crt_synthesis.py`, `direct_carry_*.py`) so `projective_finish` (owned by
            qcc-dqi-890rev) is untouched.  npclose's documented effect on the sibling module
            is 360 -> 342 T per unguarded closing; here the affected module claims 462 T per
            pair, so the upside is up to ~120 T x 33 if the body transfers.

`rebuild.py` runs the emitter under `env -i -I`, so every switch is a *source-text* patch.
All .kmb/.kmx are deleted inside the kernel; only small/summary.json is kept.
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
ROOT = WORK / "mliston_t5"
ROOT.mkdir(parents=True, exist_ok=True)
SUMMARY = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "builds": {}}
KIT = None
OFFICIAL = None
R = 1.1912604648115832
BASE = {"Q": 889, "static": 333684, "mean_T": 333238.3017578125,
        "cost": 313736583783.7498, "unretained": 333740}

COMPONENT_OLD = (
    "elif a.mode == 'full':\n"
    "    E = [b.create_classical_register(12, f\"E{i}\") for i in range(4095)]\n"
    "    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)\n"
    "    assert b.num_allocated_qubits == 840, b.num_allocated_qubits"
)

# ---------------------------------------------------------------- `tag` build
COMPONENT_TAG = """elif a.mode == 'full':
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]
    import json as _json, time as _time
    _t0 = _time.time(); _MAP = []; _CNT = defaultdict(int); _CUR = ['root']
    def _mark(_n):
        b.info_tag('@mk:' + _n); _CUR[0] = _n
        _MAP.append(dict(name=_n, alloc=b.num_allocated_qubits, t=round(_time.time() - _t0, 2)))
    def _cnt(_name, _fn):
        def _g(*_a, **_k):
            _CNT[(_CUR[0], _name)] += 1
            return _fn(*_a, **_k)
        return _g
    import fused_crt_synthesis as _SY
    import gf24_arithmetic as _G24
    _SY.accumulate_product = _cnt('acc_prod', _SY.accumulate_product)
    _SY.add_scaled = _cnt('add_scaled', _SY.add_scaled)
    _SY.apply_inplace_linear = _cnt('linear', _SY.apply_inplace_linear)
    _SY.flat = _cnt('flat', _SY.flat)
    _G24.product = _cnt('g24_product', _G24.product)
    _G24.xor_product = _cnt('g24_xor_product', _G24.xor_product)
    _G24.init_norm = _cnt('g24_init_norm', _G24.init_norm)
    _G24.erase_norm = _cnt('g24_erase_norm', _G24.erase_norm)
    _G24.Prior.inverse_twelve_deferred = _cnt('inv12_deferred', _G24.Prior.inverse_twelve_deferred)
    _G24.Phase12.phase_inverse_twelve_polynomial = _cnt('phase_inv12', _G24.Phase12.phase_inverse_twelve_polynomial)
    _G24._repay_norm_source_masks = _cnt('repay_norm_src', _G24._repay_norm_source_masks)
    _G24.emit_closing = _cnt('g24_emit_closing', _G24.emit_closing)
    def _sub(_m):
        if isinstance(_m, dict):
            _n = 'sub_%s_%02d' % (str(_m.get('stage')), int(_m.get('node', -1)))
        else:
            _n = 'sub_' + str(_m)
        if _n.startswith(('sub_synthesis', 'sub_confluent', 'sub_end_node', 'sub_gauge', 'sub_ripple')):
            _mark(_n)
    # ---- per-synthesis-node regions (start-of-call, unambiguous) ----
    _SYN = V7.P.Synthesis
    _p0, _c0 = _SYN.emit_prefix, _SYN.emit_closing
    def _synp(builder, N, D, P, i, *, guarded=False):
        _mark('synth_pre_%02d' % int(i))
        return _p0(builder, N, D, P, i, guarded=guarded)
    def _sync(builder, N, D, P, record):
        _mark('synth_close_%02d' % int(record.node_index))
        return _c0(builder, N, D, P, record)
    _SYN.emit_prefix, _SYN.emit_closing = _synp, _sync
    # ---- the tail of Ext.closing (node-0 inverse + source-mask repayment) ----
    _AR = V7.P.Arithmetic
    _ic0, _rs0 = _AR.inverse_closed, _AR.repay_source_masks
    def _ic(builder, source, delta=None):
        _mark('tail_inverse_closed')
        return _ic0(builder, source) if delta is None else _ic0(builder, source, delta)
    def _rs(builder, restored, record):
        _mark('tail_repay_source_masks')
        return _rs0(builder, restored, record)
    _AR.inverse_closed, _AR.repay_source_masks = _ic, _rs
    def _wrap(_owner, _attr, _n):
        _fn = getattr(_owner, _attr)
        def _g(*_a, **_k):
            b.info_tag('@stage:' + _n); _MAP.append(dict(name=_n + '_in', alloc=b.num_allocated_qubits,
                                                         t=round(_time.time() - _t0, 2)))
            _r = _fn(*_a, **_k)
            b.info_tag('@stage:END'); _MAP.append(dict(name=_n + '_out', alloc=b.num_allocated_qubits,
                                                       t=round(_time.time() - _t0, 2)))
            return _r
        setattr(_owner, _attr, _g)
    _wrap(V7, 'emit_key_prefix', 'key_fwd')
    _wrap(V7, 'emit_key_closing', 'key_ret')
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=_sub)
    assert b.num_allocated_qubits == 840, b.num_allocated_qubits
    (a.out/'stage_trace.json').write_text(_json.dumps(_MAP, indent=1))
    (a.out/'counters.json').write_text(_json.dumps({'|'.join(k): v for k, v in _CNT.items()}, indent=1))"""

# ---------------------------------------------------------------- `np24` build
COMPONENT_NP24 = """elif a.mode == 'full':
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]
    import sys as _sys, json as _json
    import gf24_arithmetic as _G24
    _KEYCALLERS = ('fused_crt_synthesis.py', 'direct_carry_extractor.py',
                   'direct_carry_first2.py', 'raw_query_extractor_early.py')
    _STAT = {'replaced': 0, 'kept': 0}
    if a.np == 1 and hasattr(_G24, 'phase_product'):
        _orig24 = _G24.emit_closing
        def _emit24(builder, source, value, record):
            fn = _sys._getframe(1).f_code.co_filename.rsplit('/', 1)[-1]
            if fn in _KEYCALLERS and not record.guarded:
                _STAT['replaced'] += 1
                return NPC.emit_closing(_G24, builder, source, value, record)
            _STAT['kept'] += 1
            return _orig24(builder, source, value, record)
        _G24.emit_closing = _emit24
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)
    assert b.num_allocated_qubits == 840, b.num_allocated_qubits
    (a.out/'np24.json').write_text(_json.dumps(_STAT, indent=1))"""

# ---- markers inside the key loops (start-of-iteration, unambiguous) ----
PATCH_EXT = [
    ("        for a in range(1, 17):\n            s = 2 * a - 1; W1, W2 = words[s], words[s + 1]",
     "        for a in range(1, 17):\n            builder.info_tag('@mk:fwd_iter_%02d' % a)\n"
     "            s = 2 * a - 1; W1, W2 = words[s], words[s + 1]"),
    ("        for a in reversed(range(1, 17)):\n            s = 2 * a - 1; W1, W2 = words[s], words[s + 1]",
     "        for a in reversed(range(1, 17)):\n            builder.info_tag('@mk:ret_iter_%02d' % a)\n"
     "            s = 2 * a - 1; W1, W2 = words[s], words[s + 1]"),
]
# ---- markers inside one synthesis closing (gf24_arithmetic.emit_closing steps) ----
def find_inputs():
    global KIT, OFFICIAL
    kits = [p.parent for p in INPUT.rglob("rebuild.py")
            if p.parent.name == "dqi" and (p.parent / "repo").is_dir()
            and "vqcc-milestone-generators" in p.as_posix()]
    assert kits, "mliston dqi kit not found"
    KIT = kits[0]
    OFFICIAL = next(INPUT.rglob("verify_submission_dqi.py")).parents[2]
    assert (OFFICIAL / "kickmix" / "kickmix.so").is_file()


def patch(path: Path, pairs, must=True, label=""):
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
        raise RuntimeError(f"anchor failure in {path.name}{label}: {failed}")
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
    new = COMPONENT_TAG if kind == "tag" else COMPONENT_NP24
    if kind == "np24":
        # `NPC` must be imported before the patch block uses it
        assert s.count("import npclose as NPC") == 1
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
        rec["log_tail"] = tail(log)
        for key, rel in (("driver", "build/driver_report.json"), ("trace", "build/stage_trace.json"),
                         ("counters", "build/counters.json"), ("np24", "build/np24.json")):
            f = out / rel
            if f.is_file():
                rec[key] = json.loads(f.read_text())
        rec["dqi_kmb"] = (out / "build/dqi.kmb").is_file()
        rec["full_kmb"] = (out / "build/full.kmb").is_file()
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-2500:]
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def ledger(name: str) -> dict:
    """exact per-tag tape ledger (last-tag-wins) with region stack"""
    sys.path.insert(0, str(OFFICIAL / "kickmix"))
    import kickmix as km
    out = ROOT / name / "out"
    c = km.Circuit.from_file(str(out / "build/full.kmb"))
    res = {"num_qubits": c.num_qubits, "static": c.operation_statistics().num_toffoli_like}
    kmx = ROOT / name / "full.kmx"
    c.to_file(str(kmx), format="kmx")
    del c
    PAID = {"CCX", "CCZ", "CSWAP", "CCX_CARRY"}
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
                                          "toffoli_count", "num_qubits", "score")})
    except Exception:
        rec["stdout_tail"] = p.stdout[-1500:]
        rec["stderr_tail"] = p.stderr[-800:]
    return rec


def cleanup(name: str):
    for pat in ("out/build/*.kmb*", "out/build/*.kmx", "full.kmx", "*.kmb", "*.kmx"):
        for f in list(ROOT.glob(f"{name}/{pat}")):
            try:
                f.unlink()
            except Exception:
                pass


def main():
    find_inputs()
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    variants = [("tag", "tag"), ("np24", "np24")]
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
        print("LEDGER_OK", SUMMARY["ledger_tag"]["reconciles"], SUMMARY["ledger_tag"]["static"],
              flush=True)
    except Exception as exc:
        SUMMARY["ledger_tag"] = {"error": f"{type(exc).__name__}: {exc}",
                                 "traceback": traceback.format_exc()[-2000:]}
    for n, r in SUMMARY["builds"].items():
        if not r.get("dqi_kmb"):
            continue
        try:
            r["verify"] = verify(n)
        except Exception as exc:
            r["verify"] = {"error": f"{type(exc).__name__}: {exc}"}
        v = r["verify"]
        if v.get("toffoli_count"):
            r["mean_T"] = v["toffoli_count"]
            r["cost"] = R * (v["num_qubits"] ** 2) * v["toffoli_count"]
            r["cost_vs_base_pct"] = 100 * (r["cost"] / BASE["cost"] - 1)
        print("VERIFIED", n, json.dumps({k: r.get(k) for k in
                                         ("Q", "static", "delta_static", "mean_T",
                                          "cost_vs_base_pct")}), json.dumps(v)[:400], flush=True)
        cleanup(n)
    SUMMARY["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (SMALL / "summary.json").write_text(json.dumps(SUMMARY, indent=1))
    print("DONE", json.dumps({n: {k: r.get(k) for k in ("Q", "static", "delta_static", "mean_T",
                                                        "cost_vs_base_pct", "error")}
                              for n, r in SUMMARY["builds"].items()}), flush=True)


if __name__ == "__main__":
    main()

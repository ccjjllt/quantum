"""Turn 16: mliston 889Q finish-block dissection and the 4b572141 boundary bridge probe.

Kernel: qingyu1232/qcc-dqi-finish-bridge-20261127 (CPU, no GPU, no internet).
Datasets: mliston/vqcc-milestone-generators-32-30740,
          tonylica/quantum-ai-32-85306-task-generators, competition data.

Phase 1 builds mliston 889Q with nested @stage markers around the finish
functions and reports the exact finish_fwd / finish_ret sub-ledger.
Phase 2 builds the 4b572141 stage-03 circuit and a truncated mliston key_fwd
circuit, simulates the same valid syndromes on each, and tests whether the two
boundary states are related word-by-word by an exact 12x12 GF(2) map (the
0-Toffoli basis-bridge hypothesis).  Nothing large is downloaded.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import gc
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
ROOT = WORK / "mliston_t18"
ROOT.mkdir(parents=True, exist_ok=True)
SUMMARY = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "notes": []}

KIT = None
OFFICIAL = None
TONY = None


def find_inputs():
    global KIT, OFFICIAL, TONY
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
    tony = [p.parent for p in INPUT.rglob("quantum_decoder_to_field_1.kmx.xz")]
    TONY = tony[0] if tony else None
    SUMMARY.update(kit=str(KIT), official=str(OFFICIAL), tonylica=str(TONY),
                   python=sys.executable, python_version=sys.version.split()[0])


COMPONENT_OLD = (
    "elif a.mode == 'full':\n"
    "    E = [b.create_classical_register(12, f\"E{i}\") for i in range(4095)]\n"
    "    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)\n"
    "    assert b.num_allocated_qubits == 840, b.num_allocated_qubits"
)

COMPONENT_NEW = """elif a.mode == 'full':
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]
    import json as _json, time as _time
    _trace = []; _t0 = _time.time(); _key_sink = []
    def _mark(_n):
        b.info_tag(f'@stage:enter:{_n}')
        b.info_tag(f'@q:{_n}:enter:{b.num_allocated_qubits}')
        _trace.append(dict(event='enter', name=_n, t=round(_time.time()-_t0, 2), alloc=b.num_allocated_qubits))
    def _end(_n):
        b.info_tag(f'@q:{_n}:exit:{b.num_allocated_qubits}')
        b.info_tag(f'@stage:exit:{_n}')
        _trace.append(dict(event='exit', name=_n, t=round(_time.time()-_t0, 2), alloc=b.num_allocated_qubits))
    def _wrap(_owner, _attr, _n):
        _fn = getattr(_owner, _attr)
        def _g(*_a, **_kw):
            _mark(_n); _r = _fn(*_a, **_kw); _end(_n); return _r
        setattr(_owner, _attr, _g)
    def _wrap_key(_owner, _attr, _n):
        _fn = getattr(_owner, _attr)
        def _g(*_a, **_kw):
            _mark(_n); _r = _fn(*_a, **_kw); _end(_n); _key_sink.append(_r); return _r
        setattr(_owner, _attr, _g)
    _wrap_key(V7, 'emit_key_prefix', 'key_fwd')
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
    (a.out/'stage_trace.json').write_text(_json.dumps(_trace, indent=1))
    def _ids(_x):
        if hasattr(_x, 'id'):
            try: return int(_x.id)
            except Exception: return None
        if isinstance(_x, dict):
            return {str(k): _ids(v) for k, v in _x.items()}
        if isinstance(_x, (list, tuple)):
            return [_ids(v) for v in _x]
        if hasattr(_x, '__iter__') and not isinstance(_x, (str, bytes)):
            try:
                return [_ids(v) for v in _x]
            except Exception:
                return None
        return None
    if _key_sink:
        (a.out/'key_map.json').write_text(_json.dumps(_ids(_key_sink[0]), indent=1))
"""


def patch_component(path: Path, tag: str):
    s = path.read_text()
    assert s.count(COMPONENT_OLD) == 1, f"component anchor count {s.count(COMPONENT_OLD)}"
    assert s.count("Path('/tmp/conf_build')") == 1, "conf_build anchor"
    s = s.replace("Path('/tmp/conf_build')", f"Path('/tmp/conf_build_{tag}')")
    old_b = "b = km.CircuitBuilder(); b.set_max_qubits(a.maxq)"
    assert s.count(old_b) == 1, "builder anchor"
    new_b = ("import census_alloc\ncensus_alloc.set_out(a.out)\ncensus_alloc.install(km)\n"
             "b = km.CircuitBuilder(); census_alloc.wrap(b); b.set_max_qubits(a.maxq)")
    s = s.replace(old_b, new_b)
    path.write_text(s.replace(COMPONENT_OLD, COMPONENT_NEW))


TJ_WRAP = '''

def _wrap_finish_scope(f):
    import functools
    def _badge(fn, name):
        @functools.wraps(fn)
        def g(*a, **kw):
            b = a[0]
            b.info_tag(f'@q:{name}:enter:{b.num_allocated_qubits}')
            b.info_tag('@stage:enter:' + name)
            r = fn(*a, **kw)
            b.info_tag('@stage:exit:' + name)
            b.info_tag(f'@q:{name}:exit:{b.num_allocated_qubits}')
            return r
        return g
    for _n in ('finish_map','fwalk','final_cells','scalar_div','multi_div','restore_divide',
               'top_trace','add_pair','transform','xor_product','phase_product','mul_keep',
               'native_place','jet_prefix','pay_division','with_normalized_head',
               'centre_fused','update_residues','qi_component'):
        _fn = f.get(_n)
        if callable(_fn):
            f[_n] = _badge(_fn, _n)
    _O = f.get('O')
    if _O is not None:
        _A = getattr(_O, 'A', None)
        for _owner, _attr, _name in ((_A, 'product', 'product'),
                                     (_A, 'emit_prefix', 'emit_prefix'),
                                     (_O, 'divide_deferred', 'divide_deferred'),
                                     (_O, 'restore_with_shared_norm', 'restore_shared')):
            if _owner is not None and callable(getattr(_owner, _attr, None)):
                try:
                    setattr(_owner, _attr, _badge(getattr(_owner, _attr), _name))
                except Exception:
                    pass
'''


CENSUS_SRC = r'''"""Global alloc_qubits census for the mliston build (Turn 18)."""
import atexit, collections, json, os, sys

OUT = None
RECORDS = []
WARN = []


def set_out(path):
    global OUT
    OUT = str(path)


def _site():
    f = sys._getframe(3)
    return "%s:%d:%s" % (os.path.basename(f.f_code.co_filename), f.f_lineno, f.f_code.co_name)


def _add(builder, n, entry, after):
    peak = entry + int(n)
    if peak > 875:
        try:
            hw = int(builder.num_qubits)
        except Exception:
            hw = None
        try:
            mx = str(builder.max_qubits)
        except Exception:
            mx = None
        RECORDS.append(dict(site=_site(), entry=int(entry), n=int(n), peak=int(peak),
                            num_qubits=hw, max_qubits=mx,
                            live_after=int(builder.num_allocated_qubits)))


def install(km):
    if getattr(km, "_census_installed", False):
        return
    base = km.CircuitBuilder
    try:
        class CensusBuilder(base):
            def alloc_qubits(self, n):
                entry = self.num_allocated_qubits
                r = super().alloc_qubits(n)
                _add(self, n, entry, r)
                return r
        km.CircuitBuilder = CensusBuilder
        km._census_installed = True
    except Exception as exc:
        WARN.append("subclass:" + repr(exc))


def wrap(b):
    if type(b).__name__ == "CensusBuilder" or getattr(b, "_census_wrapped", False):
        return
    try:
        orig = b.alloc_qubits
        def _alloc(n):
            entry = b.num_allocated_qubits
            r = orig(n)
            _add(b, n, entry, r)
            return r
        b.alloc_qubits = _alloc
        b._census_wrapped = True
    except Exception as exc:
        WARN.append("wrap:" + repr(exc))


def _dump():
    if OUT is None:
        return
    agg = collections.Counter()
    for r in RECORDS:
        agg[(r["site"], r["entry"], r["n"], r["peak"], r["num_qubits"], r["live_after"])] += 1
    rows = [dict(site=k[0], entry=k[1], n=k[2], peak=k[3], num_qubits=k[4],
                 live_after=k[5], count=v) for k, v in sorted(agg.items(), key=lambda kv: -kv[0][3])]
    out = dict(max_live_peak=max([r["peak"] for r in RECORDS], default=0),
               max_high_water=max([r["num_qubits"] or 0 for r in RECORDS], default=0),
               records=RECORDS, aggregated=rows, warnings=WARN,
               note="peak=entry+n live; num_qubits=high-water; live_after=builder.num_allocated_qubits")
    try:
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "census_877q.json"), "w") as fh:
            json.dump(out, fh, indent=1)
    except Exception:
        pass


atexit.register(_dump)
'''


def prepare(name: str, cap: int = 889, max_hops: int = 8,
            first_tail: int = 17, variant: str = "timed-mask") -> Path:
    dst = ROOT / name / "dqi"
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(KIT, dst)
    (dst / "repo/tools/dqi_pair_v12/census_alloc.py").write_text(CENSUS_SRC)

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
        " \"builder.info_tag('@stage:enter:finish_fwd');data=run(builder,D,N);builder.info_tag('@stage:exit:finish_fwd');assert builder.num_allocated_qubits==entry\")\n"
        "_t = _t.replace(\"run(builder,D,N,True,data);assert builder.num_allocated_qubits==entry\","
        " \"builder.info_tag('@stage:enter:finish_ret');run(builder,D,N,True,data);builder.info_tag('@stage:exit:finish_ret');assert builder.num_allocated_qubits==entry\")\n"
        "_fh.write_text(_t)\n"
        "_ef = frozen/'runs/20261118T033800Z-dqi-block-source/emit_fusion.py'\n"
        "_t = _ef.read_text()\n"
        "_t = _t.replace(\"sig=[b.alloc_qubits(12) for _ in ds]\", \"sig=[b.alloc_qubits(12) for _ in ds];b.info_tag(f'@q:centre_fused:{b.num_allocated_qubits}')\")\n"
        "_t = _t.replace(\"w=b.alloc_qubits(24)\", \"w=b.alloc_qubits(24);b.info_tag(f'@q:with_normalized_head:{b.num_allocated_qubits}')\")\n"
        "_ef.write_text(_t)\n"
        "_tj = frozen/'runs/20261119T035200Z-dqi-split-finish/terminal_jet_native.py'\n"
        "_t = _tj.read_text()\n"
        "_t = _t.replace(\"temp=b.alloc_qubits(24)\", \"temp=b.alloc_qubits(24);b.info_tag(f'@q:jet_prefix:{b.num_allocated_qubits}')\")\n"
        f"_t = _t.replace('def install_scope(f,negative=False):', {TJ_WRAP!r} + '\\ndef install_scope(f,negative=False):')\n"
        "_t = _t.replace(\"exec(compile(raw,'<native Hermite terminal>', 'exec'),f)\\n    return f['finish_map']\","
        " \"exec(compile(raw,'<native Hermite terminal>', 'exec'),f)\\n    _wrap_finish_scope(f)\\n    return f['finish_map']\")\n"
        "_tj.write_text(_t)\n"
    )
    t = t.replace(anchor, ins + anchor)
    assert t.count("--fuse-phase'") == 1, "frozen args anchor"
    t = t.replace("--fuse-phase'", f"--fuse-phase --cap {cap}'")
    if first_tail != 17:
        t = t.replace("--first-tail 17", f"--first-tail {first_tail}")
    if variant != "timed-mask":
        t = t.replace("--variant timed-mask", f"--variant {variant}")
    fe.write_text(t)

    patch_component(dst / "repo/tools/dqi_pair_v12/component.py", name)
    return dst


def tail(path: Path, n: int = 3000) -> str:
    try:
        return path.read_text(errors="replace")[-n:]
    except Exception:
        return ""


def build(name: str, cap: int = 889, max_hops: int = 8, cpu: int = 0) -> dict:
    rec = {"name": name, "cap": cap, "max_hops": max_hops, "cpu": cpu,
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.time()
    try:
        kit = prepare(name, cap, max_hops)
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
        for rel, key in (("rebuild.json", "rebuild"),
                         ("build/driver_report.json", "driver_report"),
                         ("build/stage_trace.json", "stage_trace"),
                         ("build/key_map.json", "key_map"),
                         ("build/census_877q.json", "census")):
            q = out / rel
            if q.is_file():
                try: rec[key] = json.loads(q.read_text())
                except Exception: rec[key] = q.read_text()[:4000]
        for rel, key in (("build/run.stderr", "stderr_tail"), ("build/run.stdout", "stdout_tail")):
            q = out / rel
            if q.is_file():
                rec[key] = tail(q, 8000)
        kmb = out / "build/dqi.kmb"
        full = out / "build/full.kmb"
        rec["dqi_exists"] = kmb.is_file()
        rec["full_exists"] = full.is_file()
        if full.is_file():
            rec["full_bytes"] = full.stat().st_size
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-4000:]
    rec["seconds"] = round(time.time() - t0, 1)
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return rec


PAID = {"CCX", "CCZ", "CSWAP", "CCX_CARRY"}
TOP = {"key_fwd", "finish_fwd", "finish_ret", "scan", "key_ret", "gauge_open", "gauge_close"}


def parse_full_kmb(name: str) -> dict:
    """Convert full.kmb to kmx; count nested @stage T and record @q live widths."""
    sys.path.insert(0, str(OFFICIAL / "kickmix"))
    import kickmix as km

    out = ROOT / name / "out"
    kmb = out / "build/full.kmb"
    kmx = ROOT / name / "full.kmx"
    res = {}
    t0 = time.time()
    c = km.Circuit.from_file(str(kmb))
    res.update(num_qubits=c.num_qubits, num_bits=c.num_bits,
               static_toffoli_like=c.operation_statistics().num_toffoli_like,
               stats=dict(c.operation_statistics()))
    c.to_file(str(kmx), format="kmx")
    del c

    stack = []
    seg = None
    excl = {}
    incl = {}
    top_tot = {}
    ops = {}
    qmax = {}
    with open(kmx, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("INFO_TAG"):
                i = line.find('"')
                j = line.rfind('"')
                text = line[i + 1:j] if 0 <= i < j else ""
                if text.startswith("@stage:enter:"):
                    n = text[len("@stage:enter:"):]
                    if seg is None and n in TOP:
                        seg = n
                    stack.append(n)
                elif text.startswith("@stage:exit:"):
                    n = text[len("@stage:exit:"):]
                    if stack and stack[-1] == n:
                        stack.pop()
                    if seg == n and n in TOP:
                        seg = None
                elif text.startswith("@q:"):
                    lab, val = text[3:].rsplit(":", 1)
                    try:
                        v = int(val)
                    except Exception:
                        v = None
                    if v is not None:
                        qmax[lab] = max(qmax.get(lab, 0), v)
                continue
            tok = line.split(None, 1)[0] if line.strip() else ""
            if tok in PAID:
                top = seg or (stack[0] if stack else "outside")
                fn = stack[-1] if stack else "outside"
                excl.setdefault(top, {}).setdefault(fn, 0)
                excl[top][fn] += 1
                for x in set(stack):
                    incl.setdefault(top, {}).setdefault(x, 0)
                    incl[top][x] += 1
                top_tot[top] = top_tot.get(top, 0) + 1
            elif tok:
                ops[tok] = ops.get(tok, 0) + 1
    res["qmax"] = qmax
    res["qmax_top"] = sorted(qmax.items(), key=lambda kv: -kv[1])[:40]
    res["exclusive"] = excl
    res["inclusive"] = incl
    res["top_totals"] = top_tot
    res["exclusive_sum"] = sum(sum(v.values()) for v in excl.values())
    res["op_hist"] = dict(sorted(ops.items(), key=lambda kv: -kv[1])[:30])
    res["seconds"] = round(time.time() - t0, 1)
    try: kmx.unlink()
    except Exception: pass
    return res


def nsolve_fit(word_m, word_t):
    """Return (train_exact, test_exact, n_train, n_test) for a 12x12 GF(2) fit."""
    n = len(word_m)
    cut = n // 2
    train_m, train_t = word_m[:cut], word_t[:cut]
    test_m, test_t = word_m[cut:], word_t[cut:]

    def solve(X, y):
        piv = {}
        for x, b in zip(X, y):
            while x:
                p = x.bit_length() - 1
                if p in piv:
                    px, pb = piv[p]; x ^= px; b ^= pb
                else:
                    piv[p] = (x, b); break
            else:
                if b: return None
        mask = 0
        for p in sorted(piv, reverse=True):
            x, b = piv[p]
            val = b
            for q in range(p):
                if ((x >> q) & 1) and ((mask >> q) & 1): val ^= 1
            if val: mask |= 1 << p
        return mask

    def residual(X, y, masks):
        bad = 0
        for x, b, m in zip(X, y, masks):
            if ((x & m).bit_count() & 1) != b: bad += 1
        return bad

    masks = []
    for j in range(12):
        y = [(v >> j) & 1 for v in train_t]
        m = solve(train_m, y)
        if m is None: return (False, False, cut, n - cut)
        masks.append(m)
    tr_bad = sum(residual(train_m, [(v >> j) & 1 for v in train_t], [masks[j]] * cut) for j in range(12))
    te_bad = sum(residual(test_m, [(v >> j) & 1 for v in test_t], [masks[j]] * (n - cut)) for j in range(12))
    return (tr_bad == 0, te_bad == 0, cut, n - cut, masks, tr_bad, te_bad)


def _bits12(a):
    import numpy as np
    out = np.zeros((a.shape[0], a.shape[1] * 12), dtype=bool)
    for j in range(12):
        out[:, j::12] = ((a >> j) & 1).astype(bool)
    return out


def _sim_states(circuit, syn, mbuc, km, np0, batch=256, seed=20261127):
    allq = km.array([km.q(i) for i in range(circuit.num_qubits)])
    regs = circuit.register_data() if callable(circuit.register_data) else circuit.register_data
    out = []
    t0 = time.time()
    for start in range(0, syn.shape[0], batch):
        stop = min(start + batch, syn.shape[0])
        sim = km.Simulator(batch_size=stop - start, counting_operations=False, seed=seed + start)
        sim.use_same_registers_as(circuit)
        for i in range(70):
            r = regs.get(f"S{i}")
            if r is not None:
                sim.write_across_shots(r, _bits12(syn[start:stop, i:i + 1]).T)
        for i in range(4095):
            r = regs.get(f"E{i}")
            if r is not None:
                sim.write_across_shots(r, _bits12(mbuc[start:stop, i:i + 1]).T)
        sim.do(circuit)
        out.append(sim.read_across_shots(allq).T.astype(bool))
        del sim
        gc.collect()
    return np0.concatenate(out, axis=0), round(time.time() - t0, 1)


def _linear_bad(X, Y):
    """Return (#output bits not affine-linear in X, out bits, rank) over GF(2)."""
    import numpy as np
    n, m = X.shape
    p = Y.shape[1]
    Xa = np.concatenate([X, np.ones((n, 1), dtype=bool)], axis=1)
    piv = {}
    bad = 0
    for i in range(n):
        x = int.from_bytes(np.packbits(Xa[i], bitorder="little").tobytes(), "little")
        y = int.from_bytes(np.packbits(Y[i], bitorder="little").tobytes(), "little")
        while x:
            q = x.bit_length() - 1
            if q in piv:
                px, py = piv[q]
                x ^= px; y ^= py
            else:
                piv[q] = (x, y)
                break
        else:
            bad |= y
    return int(bad.bit_count()), p, len(piv)


def boundary_probe(name: str) -> dict:
    """Simulate mliston key_fwd and 4b stage-03 on the same syndromes and test
    whether one full boundary state is an affine GF(2) function of the other."""
    import numpy as np
    sys.path.insert(0, str(OFFICIAL / "kickmix"))
    sys.path.insert(0, str(OFFICIAL / "verifiers/dqi"))
    import kickmix as km
    from verify_submission_dqi import (ProblemSpecDQI, FieldTables, optimal_dqi_weights,
                                       sample_shots, default_num_accepted_values)

    res = {"phase": "started"}
    keykmx = ROOT / name / "key_fwd.kmx"
    if not keykmx.is_file():
        raise FileNotFoundError(str(keykmx))
    shots = 2048
    spec = ProblemSpecDQI(4095, 70, 12, default_num_accepted_values(12), shots)
    tables = FieldTables(km.GF2Field(12))
    w = optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    rng = np.random.default_rng(20261127)
    syn, mbuc, phases = sample_shots(spec, tables, rng, shots, w)
    res.update(shots=shots)

    # --- mliston key_fwd (cut at finish_fwd) ---
    c = km.Circuit.from_file(str(keykmx), format="kmx")
    res["key_Q"] = c.num_qubits
    mstate, sec = _sim_states(c, syn, mbuc, km, np)
    res["m_seconds"] = sec
    res["m_shape"] = list(mstate.shape)
    del c
    gc.collect()

    # --- 4b572141 stage 03 (registers + selector + classical entry + stage 03) ---
    bstate = None
    tony = TONY
    if tony is not None:
        import lzma
        sys.path.insert(0, str(tony.parent))
        import selector
        combo = ROOT / "b4_stage03.kmx"
        with open(combo, "wb") as dst:
            with lzma.open(tony / "registers.kmx.xz", "rb") as src:
                shutil.copyfileobj(src, dst, length=2 ** 20)
            selector.emit_selector(dst)
            for nm in ("classical_decoder_entry.kmx.xz", "quantum_decoder_to_field_1.kmx.xz"):
                with lzma.open(tony / nm, "rb") as src:
                    shutil.copyfileobj(src, dst, length=2 ** 20)
        c4 = km.Circuit.from_file(str(combo), format="kmx")
        res["b4_Q"] = c4.num_qubits
        bstate, sec4 = _sim_states(c4, syn, mbuc, km, np)
        res["b4_seconds"] = sec4
        res["b4_shape"] = list(bstate.shape)
        del c4
        gc.collect()
    else:
        res["b4_error"] = "tonylica stage 03 not found"

    if bstate is not None:
        bad_mb, p_mb, rank_mb = _linear_bad(mstate, bstate)
        bad_bm, p_bm, rank_bm = _linear_bad(bstate, mstate)
        res["m_to_b"] = {"bad_bits": bad_mb, "out_bits": p_mb, "rank": rank_mb}
        res["b_to_m"] = {"bad_bits": bad_bm, "out_bits": p_bm, "rank": rank_bm}
    res["phase"] = "done"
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
        try: rec["summary"] = json.loads(p.stdout[p.stdout.find("{"):])
        except Exception: pass
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def main():
    find_inputs()
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    SUMMARY["cpus"] = cpus
    variants = [("base889", 889), ("cap877", 877)]
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(variants), max(1, len(cpus)))) as ex:
        futs = {ex.submit(build, n, c, 8, cpus[i % len(cpus)]): (n, c)
                for i, (n, c) in enumerate(variants)}
        builds = {}
        for fut in concurrent.futures.as_completed(futs):
            n, c = futs[fut]
            try:
                builds[n] = fut.result()
            except Exception as exc:
                builds[n] = {"name": n, "cap": c, "error": f"{type(exc).__name__}: {exc}"}
            print("BUILT", n, json.dumps({k: builds[n].get(k) for k in
                                           ("rc", "seconds", "dqi_exists", "full_exists", "error")}), flush=True)
    SUMMARY["builds"] = builds
    # exact cap877 traceback
    cap = builds.get("cap877", {})
    SUMMARY["cap877_stderr"] = cap.get("stderr_tail")
    SUMMARY["cap877_stdout"] = cap.get("stdout_tail")
    print("CAP877_STDERR", json.dumps(SUMMARY["cap877_stderr"])[:6000], flush=True)
    SUMMARY["cap877_stdout"] = cap.get("stdout_tail")
    print("CAP877_STDOUT", json.dumps(SUMMARY["cap877_stdout"])[:8000], flush=True)
    # census summaries
    cens = {}
    for n, r in builds.items():
        c = r.get("census")
        if isinstance(c, dict):
            cens[n] = {k: c.get(k) for k in ("max_live_peak", "max_high_water", "warnings")}
            cens[n]["aggregated"] = (c.get("aggregated") or [])[:80]
            cens[n]["records_n"] = len(c.get("records") or [])
    SUMMARY["census"] = cens
    print("CENSUS", json.dumps(cens)[:12000], flush=True)
    # cleanup large build artifacts
    removed = []
    for pat in ("*/out/build/*.kmb", "*/out/build/*.kmx", "*/full.kmx", "*/key_fwd.kmx"):
        for q in ROOT.glob(pat):
            try:
                q.unlink(); removed.append(str(q))
            except Exception:
                pass
    SUMMARY["removed_large"] = removed
    SUMMARY["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (WORK / "summary.json").write_text(json.dumps(SUMMARY, indent=1))
    (ROOT / "summary.json").write_text(json.dumps(SUMMARY, indent=1))
    print("DONE", json.dumps({"finished": SUMMARY["finished"],
                              "builds": {n: {k: r.get(k) for k in ("rc", "seconds", "dqi_exists", "error")}
                                         for n, r in builds.items()},
                              "removed": len(removed)}), flush=True)


if __name__ == "__main__":
    main()

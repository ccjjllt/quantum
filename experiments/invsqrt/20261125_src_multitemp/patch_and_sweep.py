"""invsqrt 20261125_src_multitemp -- re-plan the ThemBones src_dq18c generator at a
lower width cap by giving the chip-program scheduler more temporaries.

Established (2026-11-24/25):
  * the m9dev device is off by popping cfg `_fc18m9`; the real chain is
    `f9_i1_stack.sh q18` on a copy of `src_s18_srcM` + `prog/dq18c.staged.json`;
  * control output: 39 wires, official 1-pass PASS 63,074.76, C = 1617.30;
  * the block choosers already react to the spare-wire budget C = cap - live:
    `game` (needs C) -> `hybrid` -> `cuccaro` (fewest wires, most gates).  So a
    lower cap *should* trade Toffolis for width.  What blocks it is the
    chip-program emitter, which is called with `max(1, cap - live)` temporaries
    and asserts when its AND DAG needs more; and the row-24 skipE undo, whose
    C>=2 requirement is already switchable with FC18_C1=1.
  * an emit at cap k has peak busy width k+1 and relabels to k.  So relabel 37
    needs cap 37, relabel 36 needs cap 36.

This kernel patches the writable source copy with
    max(1, c.cap - c.live)  ->  max(MT_MIN, c.cap - c.live)
    (c.cap - c.live)        ->  max(MT_MIN, c.cap - c.live)
then sweeps (cap, MT_MIN, FC18_C1, _fc16r23n) with emit + xpair + relabel, and
runs the full tail (P1 affine pass + post-chain + R91 carry) + the official
1-pass verifier for the best variant.  A full 200,540,928-shot 2-salt run is
left to a second kernel and only for a candidate that beats 60,927.

Score budget: C = toffoli_exp_final + 237.42 (rotation equivalent).
beat 60,927 at 37 wires  <=>  C < 1646.6  <=>  +29.4 over the measured 1617.30
beat 60,927 at 36 wires  <=>  C < 1692.4  <=>  +75.1
"""

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

T0 = time.time()
input_root = Path("/kaggle/input")
WORK = Path("/kaggle/working")
H = Path("/tmp/tbhome")
S = {}

verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))
import kickmix as km
import invsqrt.verify_submission_invsqrt as vsi

EXPECTED_ZIP_SHA = "cd1e720be3b26f77790aaa95b28a21777126d0494503c52aaf8779e6d27f51e6"
zip_path = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
with zip_path.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED_ZIP_SHA

TB = next(input_root.rglob("f9_i1_stack.sh")).parents[1]
assert (TB / "src_s18_srcM").is_dir()
log0 = print


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def save():
    (WORK / "summary.json").write_text(json.dumps(S, indent=2, default=str))


# ------------------------------------------------------------------ layout
if H.exists():
    shutil.rmtree(H)
tools = H / "Quantum/tools"
tools.mkdir(parents=True)
shutil.copytree(TB / "tools", tools, dirs_exist_ok=True)
ws = H / "qcc/ws/invsqrt_fc"
SRC = H / "qcc/ws/f9_i1/src/el"
SRC.parent.mkdir(parents=True)
shutil.copytree(TB / "src_s18_srcM", SRC)
(ws / "s18/cfg").mkdir(parents=True)
for c in ("cfg_M.json", "cfg_b312g.json"):
    shutil.copy(TB / "cfg" / c, ws / "s18/cfg" / c)
shutil.copytree(TB / "data/r59b0", ws / "best/r59b0")
(H / "qcc/data").mkdir(parents=True)
os.symlink(kickmix_dir, H / "qcc/data/kickmix")
(H / "qcc/.venv/bin").mkdir(parents=True)
PY = H / "qcc/.venv/bin/python"
PY.write_text('#!/bin/sh\nexec %s "$@"\n' % sys.executable)
PY.chmod(0o755)
for f in list(tools.rglob("*")) + list((H / "qcc/ws").rglob("*")):
    if f.is_file() and f.suffix in (".py", ".sh", ".json", ""):
        try:
            t = f.read_text()
        except UnicodeDecodeError:
            continue
        if "<HOME>" in t:
            f.write_text(t.replace("<HOME>", str(H)))

BASEENV = {**os.environ, "HOME": str(H), "PYTHONDONTWRITEBYTECODE": "1"}


def run(cmd, cwd=None, env=None, timeout=2400, label=""):
    t = time.time()
    e = dict(BASEENV)
    if env:
        e.update({k: str(v) for k, v in env.items()})
    try:
        p = subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=e,
                           capture_output=True, text=True, timeout=timeout)
        out = (p.stdout or "") + (("\nSTDERR:\n" + p.stderr) if p.stderr else "")
        rc = p.returncode
    except subprocess.TimeoutExpired as ex:
        out = "TIMEOUT\n"
        rc = -1
    dt = round(time.time() - t, 1)
    log(f"[{label}] rc={rc} {dt}s :: {' '.join(map(str, cmd))[:140]}")
    if label:
        S.setdefault("steps", {})[label] = {"rc": rc, "time_s": dt, "tail": out[-3000:]}
        save()
    return rc, out


# genpatch + cfg, exactly the mkcfg branch of f9_i1_stack.sh (KIND=q18)
rc, out = run([str(PY), "-I", str(tools / "s5_inv_h1end_genpatch.py"), str(SRC)],
              label="genpatch", timeout=600)
CFGP = H / "qcc/ws/f9_i1/cfg/cfg_el.json"
CFGP.parent.mkdir(parents=True, exist_ok=True)
cfg = json.loads((ws / "s18/cfg/cfg_M.json").read_text())
cfg.pop("_fc18m9", None)
prog = json.loads((TB / "prog/dq18c.staged.json").read_text())
assert "stages" in prog
(SRC / "fcsup").mkdir(exist_ok=True)
(SRC / "fcsup/sc8_q18.prog.json").write_text(json.dumps(prog, indent=1))
cfg["fc2_src"] = str(SRC)
cfg["h1c"]["cubprog"] = str(SRC / "cub_rot2e6e_acc.json")
cfg["r91_splitdebt"] = json.loads((ws / "s18/cfg/cfg_b312g.json").read_text())["r91_splitdebt"]
CFGP.write_text(json.dumps(cfg, indent=1))
log("cfg written, cap =", cfg.get("cap"), "q18 ANDs =", sum(len(s["gates"]) for s in prog["stages"]))
S["cfg_base"] = {k: cfg.get(k) for k in ("cap", "_fc16r23n", "ep_cap", "ep_const", "_i39n25")}
save()

# ------------------------------------------------------------------ patch MT_MIN
PATCH_N = 0
for f in SRC.glob("*.py"):
    t = f.read_text()
    o = t
    t = t.replace("max(1, c.cap - c.live)",
                  'max(int(__import__("os").environ.get("MT_MIN", "1")), c.cap - c.live)')
    t = t.replace("CP.emit(c, CP.CHI6_K6, [z[0], z[1], z[2], z[3], l0, l1, c0], [out1, out2], c.cap - c.live)",
                  'CP.emit(c, CP.CHI6_K6, [z[0], z[1], z[2], z[3], l0, l1, c0], [out1, out2], '
                  'max(int(__import__("os").environ.get("MT_MIN", "1")), c.cap - c.live))')
    if t != o:
        f.write_text(t)
        PATCH_N += t.count("MT_MIN") - o.count("MT_MIN")
        log("patched", f.name, "MT_MIN sites:", t.count("MT_MIN") - o.count("MT_MIN"))
# trace every chip-program budget so the tight sites are visible in the log
cpg = SRC / "invsqrt_fw_chiprog.py"
t = cpg.read_text()
if "MT_TRACE" not in t:
    t = t.replace('def emit(c, prog, ins, outs, budget, sched=None):\n    n = len(ins)',
                  'def emit(c, prog, ins, outs, budget, sched=None):\n'
                  '    import os as _os, sys as _sys\n'
                  '    if _os.environ.get("MT_TRACE"):\n'
                  '        print("CHIPROG budget %d live %d cap %d" % (budget, c.live, c.cap), file=_sys.stderr)\n'
                  '    n = len(ins)')
    cpg.write_text(t)
S["patched_sites"] = PATCH_N
save()
log("MT_MIN patch applied, sites:", PATCH_N)

# ------------------------------------------------------------------ emit probe
R59 = ws / "best/r59b0"
EMIT_ENV = {
    "R41_XT": "MAIN", "C1ADD": "1", "C1PRED": "ctop", "C1UNDO": "1", "C1MIX": "1",
    "C1CCZ": "1", "C1MIXBEST": "1", "FCGEN": "7,3,0;9,3,1", "R41_XC": "DIV1",
    "FXACCCAP": "30", "R55_NET": str(R59 / "router.json"),
}


def probe(name, cap, mt, c1, r23=None, trace=False, timeout=1200):
    t = time.time()
    O = H / f"probe/{name}"
    if O.exists():
        shutil.rmtree(O)
    O.mkdir(parents=True)
    c2 = json.loads(CFGP.read_text())
    c2["cap"] = cap
    if r23 is not None:
        c2["_fc16r23n"] = r23
    (O / "cfg.json").write_text(json.dumps(c2, indent=1))
    shutil.copy(R59 / "angles.json", O / "angles.json")
    env = dict(EMIT_ENV)
    env.update({"NUMBA_CACHE_DIR": f"/tmp/nb_{name}", "MT_MIN": mt})
    if c1:
        env["FC18_C1"] = "1"
    if trace:
        env["MT_TRACE"] = "1"
    rc, out = run([str(PY), "-I", str(tools / "r64_inv_stack_xcrun.py"), "emit",
                   str(SRC), str(O), str(O / "angles.json"), str(O / "cfg.json")],
                  cwd="/tmp", env=env, timeout=timeout, label=f"emit_{name}")
    rec = {"cap": cap, "MT_MIN": mt, "FC18_C1": bool(c1), "_fc16r23n": r23,
           "emit_rc": rc, "emit_s": S["steps"][f"emit_{name}"]["time_s"]}
    el = [l for l in out.splitlines() if l.startswith("emit ")]
    rec["emit_line"] = el[-1][:260] if el else ""
    m = re.search(r"toffolis_exp ([\d.]+) static (\d+) wires (\d+) peak (\d+)", rec["emit_line"])
    if m:
        rec.update({"toffolis_exp_emit": float(m.group(1)), "static": int(m.group(2)),
                    "wires_emit": int(m.group(3)), "peak_emit": int(m.group(4))})
    tr = [l for l in out.splitlines() if l.startswith("CHIPROG")]
    if tr:
        rec["chiprog_calls"] = len(tr)
        rec["chiprog_min_budget"] = min(int(l.split()[2]) for l in tr)
        rec["chiprog_tight"] = [l for l in tr if int(l.split()[2]) <= 1][:6]
    if not (O / "invsqrt.kmx").exists():
        rec["ok"] = False
        rec["error"] = [l for l in out.splitlines() if l.strip()][-5:]
        S.setdefault("probes", {})[name] = rec
        save()
        log(f"probe {name}: EMIT FAILED {rec['error']}")
        return rec
    e1, x1, w1 = O / "early.kmx", O / "xpair.kmx", O / "relabelled.kmx"
    run([str(PY), str(tools / "r63_inv_ghost_early.py"), str(O / "invsqrt.kmx"), str(e1),
         "q18,q19,q20,q21"], cwd=tools, timeout=900, label=f"early_{name}")
    run([str(PY), str(tools / "inv_i39_xpair.py"), str(e1), str(x1)], cwd=tools,
        timeout=900, label=f"xpair_{name}")
    rc2, out2 = run([str(PY), str(tools / "inv_i39_relabel.py"), str(x1), str(w1)],
                    cwd=tools, timeout=1200, label=f"relabel_{name}")
    rl = [l for l in out2.splitlines() if "peak busy" in l]
    rec["relabel_line"] = rl[-1][:260] if rl else out2[-300:]
    mm = re.search(r"wires before (\d+), peak busy (\d+), labels after (\d+)", rec["relabel_line"])
    if mm:
        rec.update({"wires_before": int(mm.group(1)), "peak_busy": int(mm.group(2)),
                    "labels_after": int(mm.group(3))})
    rec["ok"] = w1.exists()
    rec["wall_s"] = round(time.time() - t, 1)
    S.setdefault("probes", {})[name] = rec
    save()
    log(f"probe {name}: {rec.get('relabel_line','')[:150]}")
    return rec


variants = [
    ("ctl39", 39, "1", False, 39),
    ("c38_mt2", 38, "2", True, 38),
    ("c37_mt2", 37, "2", True, 37),
    ("c37_mt2_noc1", 37, "2", False, 37),
    ("c37_mt3", 37, "3", True, 37),
    ("c36_mt3", 36, "3", True, 36),
    ("c36_mt4", 36, "4", True, 36),
    ("c38_mt2_trace", 38, "2", True, 38),
]
for name, cap, mt, c1, r23 in variants:
    if time.time() - T0 > 5400:
        log("time budget reached before", name)
        break
    try:
        probe(name, cap, mt, c1, r23, trace=(name == "c38_mt2_trace"))
    except Exception as ex:
        log("probe crashed", name, repr(ex))
        S.setdefault("probes", {})[name] = {"ok": False, "crash": repr(ex)}
        save()

# ------------------------------------------------- pick the best <= 37 wires
best = None
for name, rec in S.get("probes", {}).items():
    q = rec.get("labels_after") or rec.get("wires_before")
    if not rec.get("ok") or not q or q > 37:
        continue
    # final C estimate: emit toffolis_exp - 22.5 (P1 fair-coin + post-chain + R91 on the control) + rotations
    c_est = (rec.get("toffolis_exp_emit", 1e9) - 22.5) + 237.42
    score = q * c_est
    rec["score_est"] = round(score, 1)
    if best is None or score < best[1]:
        best = (name, score, q)
S["best"] = {"name": best[0], "score_est": round(best[1], 1), "wires": best[2]} if best else None
save()
log("best:", S["best"])

# ------------------------------------------------- finish + verify the winner
def finish_and_verify(name, wires):
    O = H / f"probe/{name}"
    w1 = O / "relabelled.kmx"
    wk = O / "relabelled.kmb"
    rcb, outb = run([str(PY), "-c",
                     "import sys; sys.path.insert(0, %r); import invsqrt_fw_rw as R; R.to_kmb(%r, %r)"
                     % (str(tools), str(w1), str(wk))], cwd=tools, timeout=600, label=f"tokmb_{name}")
    if not wk.exists():
        c_ = km.Circuit.from_file(str(w1), format="kmx")
        c_.to_file(str(wk), format="kmb")
    A = wk
    rc2, out2 = run(["bash", str(tools / "sh/invsqrt_fc_s7pubchain.sh"), str(O / "pc"), "0", str(A)],
                    cwd=tools, timeout=2400, label=f"postchain_{name}")
    fin = O / "pc" / A.stem / "final.kmb"
    if not fin.exists():
        cand = sorted((O / "pc").rglob("final.kmb")) if (O / "pc").exists() else []
        fin = cand[0] if cand else A
    rec = {"final": str(fin), "postchain_rc": rc2, "postchain_tail": out2[-1200:]}
    LAST = fin
    if fin.exists():
        rc3, out3 = run([str(PY), str(tools / "invsqrt_fc_s19r91pass.py"), str(fin),
                         str(O / "cfg.json"), str(O / "r91")], cwd=tools, timeout=900,
                        label=f"r91_{name}")
        finx = O / "r91/invsqrt.kmx"
        fink = O / "r91/invsqrt.kmb"
        rec["r91_tail"] = out3[-700:]
        if finx.exists() and fink.exists():
            rc4, out4 = run([str(PY), str(tools / "r63_inv_ghost_chk.py"), "check", str(finx),
                             str(fink), "0"], cwd=tools, timeout=900, label=f"r91chk_{name}")
            rec["r91_check"] = out4[-400:]
            if "CHECK PASS" in out4:
                LAST = fink
    if LAST.exists():
        cc = km.Circuit.from_file(str(LAST), format="kmb")
        rec.update({"num_qubits": int(cc.num_qubits), "num_ops": len(cc),
                    "toffoli_static": int(cc.operation_statistics().num_toffoli_like),
                    "used_r91": LAST == (O / "r91/invsqrt.kmb")})
    S.setdefault("winner", {})[name] = rec
    save()
    r = one_pass(LAST, f"win_{name}")
    if str(r.get("status", "")).endswith("PASS") and float(r.get("score", 1e18)) < 60927.0:
        shutil.copy(LAST, WORK / "invsqrt_multitemp.kmb")
        S["candidate"] = "invsqrt_multitemp.kmb"
        S["candidate_sha"] = hashlib.sha256(LAST.read_bytes()).hexdigest()
        save()
    return r


def one_pass(path, label, salt="", workers=4):
    c = km.Circuit.from_file(str(path), format="kmb")
    spec = vsi.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1, precision_bits=24)
    t = time.time()
    try:
        res = dict(vsi.verify(c, spec, salt=salt, batch_size=12, max_workers=workers))
    except AssertionError as ex:
        res = {"status": "FAIL", "error": str(ex)[:400]}
    except TypeError:
        res = dict(vsi.verify(c, spec, salt=salt, batch_size=12))
    res["time_s"] = round(time.time() - t, 1)
    res["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    log(f"VERIFY [{label}] {json.dumps(res)[:360]}")
    S[f"verify_{label}"] = res
    save()
    return res


if best and time.time() - T0 < 7200:
    try:
        finish_and_verify(best[0], best[2])
    except Exception as ex:
        log("winner crashed", repr(ex))
        S["winner_error"] = repr(ex)
        save()

S["elapsed_s"] = round(time.time() - T0, 1)
save()
log("ALL DONE")

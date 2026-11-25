"""invsqrt 20261125_src_multitemp exp 2 -- price the width floor of the ThemBones
src_dq18c generator.

Exp 1 (qcc-invsqrt-multitemp-sweep-20261125) showed two further walls after the
chip-program budget floor:
  * cap=38, MT_MIN=2 -> `invsqrt_fc17_skipe.py:660 chk: live 39 above the cap 38`
    (the row-23 block intrinsically reaches 39 live);
  * cap=37/36 -> `invsqrt_fw_chiprog.py:759 emit_cub_auto_prog: ("table program
    does not schedule", 0 / -1)` (the *cub* table emitter has its own
    `budget = c.cap - c.live`, unpatchable by the first pass).

This experiment floors every such budget, turns the three `live <= cap` asserts
into record-only (MT_NOCAP=1) and sweeps (cap, MT_MIN).  It then reports, for
each variant, the emitted peak, the *busy* width after the xpair+relabel width
step (the number that decides qubits), the generator's own toffolis_exp, and the
implied score Q x (toffolis_exp - 22.5 + 237.42) (the -22.5 is the measured
P1 fair-coin + post-chain + R91 delta of the control).

Budget: beat 60,927 at 37 wires needs C < 1646.6 (+29.4 over 1617.30), at 36
wires C < 1692.4 (+75.1).

The full tail (P1 + post-chain + R91) and the official 1-pass run only for a
variant whose busy width is <= 37 and whose implied score beats 60,927.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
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

TB = next(input_root.rglob("f9_i1_stack.sh")).parents[1]


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def save():
    (WORK / "summary.json").write_text(json.dumps(S, indent=2, default=str))


# ---------------------------------------------------------------- layout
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
    except subprocess.TimeoutExpired:
        out, rc = "TIMEOUT\n", -1
    dt = round(time.time() - t, 1)
    log(f"[{label}] rc={rc} {dt}s")
    if label:
        S.setdefault("steps", {})[label] = {"rc": rc, "time_s": dt, "tail": out[-3000:]}
        save()
    return rc, out


# ---------------------------------------------------------------- genpatch + cfg
run([str(PY), "-I", str(tools / "s5_inv_h1end_genpatch.py"), str(SRC)], label="genpatch", timeout=600)
CFGP = H / "qcc/ws/f9_i1/cfg/cfg_el.json"
CFGP.parent.mkdir(parents=True, exist_ok=True)
cfg = json.loads((ws / "s18/cfg/cfg_M.json").read_text())
cfg.pop("_fc18m9", None)
prog = json.loads((TB / "prog/dq18c.staged.json").read_text())
(SRC / "fcsup").mkdir(exist_ok=True)
(SRC / "fcsup/sc8_q18.prog.json").write_text(json.dumps(prog, indent=1))
cfg["fc2_src"] = str(SRC)
cfg["h1c"]["cubprog"] = str(SRC / "cub_rot2e6e_acc.json")
cfg["r91_splitdebt"] = json.loads((ws / "s18/cfg/cfg_b312g.json").read_text())["r91_splitdebt"]
CFGP.write_text(json.dumps(cfg, indent=1))
log("cfg ready, cap", cfg.get("cap"), "_fc16r23n", cfg.get("_fc16r23n"))

# ---------------------------------------------------------------- patches
MT = 'int(__import__("os").environ.get("MT_MIN", "1"))'
NOCAP = '__import__("os").environ.get("MT_NOCAP")'
nsub = {}
for f in sorted(SRC.glob("*.py")):
    t0 = t = f.read_text()
    t = t.replace("max(1, c.cap - c.live)", f"max({MT}, c.cap - c.live)")
    t = t.replace("budget = c.cap - c.live", f"budget = max({MT}, c.cap - c.live)")
    t = t.replace("C = c.cap - c.live", f"C = max({MT}, c.cap - c.live)")
    t = t.replace("C = cap - c.live", f"C = max({MT}, cap - c.live)")
    t = t.replace("_bud = max(1, c.cap - c.live)", f"_bud = max({MT}, c.cap - c.live)")
    t = re.sub(r'( *)assert c\.live <= cap, \("(r2[34]n): live %d above the cap %d" % \(c\.live, cap\)\)',
               lambda m: f'{m.group(1)}if not {NOCAP}:\n{m.group(1)}    assert c.live <= cap, '
                         '("' + m.group(2) + ': live %d above the cap %d" % (c.live, cap))', t)
    # trace the cub table budget
    t = t.replace("    budget = max(" + MT + ", c.cap - c.live)\n    sc = _acc_sched",
                  "    budget = max(" + MT + ", c.cap - c.live)\n"
                  '    if __import__("os").environ.get("MT_TRACE"):\n'
                  '        print("CUB budget %d live %d cap %d" % (budget, c.live, c.cap), file=__import__("sys").stderr)\n'
                  "    sc = _acc_sched")
    if t != t0:
        f.write_text(t)
        nsub[f.name] = sum(t.count(x) for x in ("MT_MIN", "MT_NOCAP"))
S["patched"] = nsub
save()
log("patched:", nsub)

R59 = ws / "best/r59b0"
EMIT_ENV = {"R41_XT": "MAIN", "C1ADD": "1", "C1PRED": "ctop", "C1UNDO": "1", "C1MIX": "1",
            "C1CCZ": "1", "C1MIXBEST": "1", "FCGEN": "7,3,0;9,3,1", "R41_XC": "DIV1",
            "FXACCCAP": "30", "R55_NET": str(R59 / "router.json")}


def probe(name, cap, mt, r23=None, nocap=True, trace=False, timeout=1500):
    t = time.time()
    O = H / f"probe/{name}"
    if O.exists():
        shutil.rmtree(O)
    O.mkdir(parents=True)
    c2 = json.loads(CFGP.read_text())
    c2["cap"] = cap
    c2["_fc16r23n"] = cap if r23 is None else r23
    (O / "cfg.json").write_text(json.dumps(c2, indent=1))
    shutil.copy(R59 / "angles.json", O / "angles.json")
    env = dict(EMIT_ENV)
    env.update({"NUMBA_CACHE_DIR": f"/tmp/nb_{name}", "MT_MIN": mt, "FC18_C1": "1"})
    if nocap:
        env["MT_NOCAP"] = "1"
    if trace:
        env["MT_TRACE"] = "1"
    rc, out = run([str(PY), "-I", str(tools / "r64_inv_stack_xcrun.py"), "emit",
                   str(SRC), str(O), str(O / "angles.json"), str(O / "cfg.json")],
                  cwd="/tmp", env=env, timeout=timeout, label=f"emit_{name}")
    rec = {"cap": cap, "MT_MIN": mt, "_fc16r23n": c2["_fc16r23n"], "nocap": bool(nocap),
           "emit_rc": rc, "emit_s": S["steps"][f"emit_{name}"]["time_s"]}
    el = [l for l in out.splitlines() if l.startswith("emit ")]
    rec["emit_line"] = el[-1][:260] if el else ""
    m = re.search(r"toffolis_exp ([\d.]+) static (\d+) wires (\d+) peak (\d+)", rec["emit_line"])
    if m:
        rec.update({"toffolis_exp": float(m.group(1)), "static": int(m.group(2)),
                    "wires_emit": int(m.group(3)), "peak_emit": int(m.group(4))})
    tr = [l for l in out.splitlines() if l.startswith(("CHIPROG", "CUB"))]
    if tr:
        rec["trace_n"] = len(tr)
        rec["trace_min"] = min(int(l.split()[2]) for l in tr)
        rec["trace_tight"] = [l for l in tr if int(l.split()[2]) <= 1][:5]
    if not (O / "invsqrt.kmx").exists():
        rec["ok"] = False
        rec["error"] = [l for l in out.splitlines() if l.strip()][-4:]
        S.setdefault("probes", {})[name] = rec
        save()
        log(f"probe {name}: EMIT FAILED {rec['error']}")
        return rec
    e1, x1, w1 = O / "early.kmx", O / "xpair.kmx", O / "relabelled.kmx"
    run([str(PY), str(tools / "r63_inv_ghost_early.py"), str(O / "invsqrt.kmx"), str(e1),
         "q18,q19,q20,q21"], cwd=tools, timeout=900, label=f"early_{name}")
    run([str(PY), str(tools / "inv_i39_xpair.py"), str(e1), str(x1)], cwd=tools, timeout=900,
        label=f"xpair_{name}")
    rc2, out2 = run([str(PY), str(tools / "inv_i39_relabel.py"), str(x1), str(w1)], cwd=tools,
                    timeout=1200, label=f"relabel_{name}")
    rl = [l for l in out2.splitlines() if "peak busy" in l]
    rec["relabel_line"] = rl[-1][:260] if rl else out2[-300:]
    mm = re.search(r"wires before (\d+), peak busy (\d+), labels after (\d+)", rec["relabel_line"])
    if mm:
        rec.update({"wires_before": int(mm.group(1)), "peak_busy": int(mm.group(2)),
                    "labels_after": int(mm.group(3))})
        if rec.get("toffolis_exp") and rec["peak_busy"] <= 37:
            c_est = rec["toffolis_exp"] - 22.5 + 237.42
            rec["C_est"] = round(c_est, 1)
            rec["score_est"] = round(rec["peak_busy"] * c_est, 1)
    rec["ok"] = w1.exists()
    rec["wall_s"] = round(time.time() - t, 1)
    S.setdefault("probes", {})[name] = rec
    save()
    log(f"probe {name}: {rec.get('relabel_line','')[:150]} toff={rec.get('toffolis_exp')}")
    return rec


variants = [
    ("ctl39", 39, "1"),
    ("c37_mt2", 37, "2"),
    ("c36_mt1", 36, "1"),
    ("c36_mt2", 36, "2"),
    ("c35_mt2", 35, "2"),
    ("c36_mt3", 36, "3"),
    ("c35_mt3", 35, "3"),
    ("c34_mt3", 34, "3"),
    ("c37_r23_39", 37, "2"),
    ("c36_r23_39", 36, "2"),
]
for name, cap, mt in variants:
    if time.time() - T0 > 5400:
        log("time budget reached before", name)
        break
    try:
        r23 = None
        if name.endswith("_r23_39"):
            r23 = 39
        probe(name, cap, mt, r23=r23, trace=(name == "c36_mt2"))
    except Exception as ex:
        log("probe crashed", name, repr(ex))
        S.setdefault("probes", {})[name] = {"ok": False, "crash": repr(ex)}
        save()

# ---------------------------------------------------------------- pick + finish
best = None
for name, rec in S.get("probes", {}).items():
    q = rec.get("peak_busy")
    if not rec.get("ok") or not q or q > 37 or not rec.get("toffolis_exp"):
        continue
    c_est = rec["toffolis_exp"] - 22.5 + 237.42
    sc = q * c_est
    rec["C_est"], rec["score_est"] = round(c_est, 1), round(sc, 1)
    if sc < 60927.0 and (best is None or sc < best[1]):
        best = (name, sc, q)
S["best"] = {"name": best[0], "score_est": round(best[1], 1), "wires": best[2]} if best else None
save()
log("best:", S["best"])


def one_pass(path, label, salt="", workers=4):
    c = km.Circuit.from_file(str(path), format="kmb")
    spec = vsi.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1, precision_bits=24)
    t = time.time()
    try:
        res = dict(vsi.verify(c, spec, salt=salt, batch_size=12, max_workers=workers))
    except AssertionError as ex:
        res = {"status": "FAIL", "error": str(ex)[:400]}
    res["time_s"] = round(time.time() - t, 1)
    res["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    log(f"VERIFY [{label}] {json.dumps(res)[:340]}")
    S[f"verify_{label}"] = res
    save()
    return res


if best and time.time() - T0 < 7200:
    name = best[0]
    O = H / f"probe/{name}"
    w1, wk = O / "relabelled.kmx", O / "relabelled.kmb"
    rcb, _ = run([str(PY), "-c",
                  "import sys; sys.path.insert(0, %r); import invsqrt_fw_rw as R; R.to_kmb(%r, %r)"
                  % (str(tools), str(w1), str(wk))], cwd=tools, timeout=600, label=f"tokmb_{name}")
    if not wk.exists():
        km.Circuit.from_file(str(w1), format="kmx").to_file(str(wk), format="kmb")
    rc2, out2 = run(["bash", str(tools / "sh/invsqrt_fc_s7pubchain.sh"), str(O / "pc"), "0", str(wk)],
                    cwd=tools, timeout=2400, label=f"postchain_{name}")
    fin = O / "pc" / wk.stem / "final.kmb"
    if not fin.exists():
        cand = sorted((O / "pc").rglob("final.kmb")) if (O / "pc").exists() else []
        fin = cand[0] if cand else wk
    LAST = fin
    tail = {"final": str(fin), "postchain_tail": out2[-900:]}
    if fin.exists():
        rc3, out3 = run([str(PY), str(tools / "invsqrt_fc_s19r91pass.py"), str(fin),
                         str(O / "cfg.json"), str(O / "r91")], cwd=tools, timeout=900,
                        label=f"r91_{name}")
        tail["r91_tail"] = out3[-500:]
        if (O / "r91/invsqrt.kmb").exists() and (O / "r91/invsqrt.kmx").exists():
            rc4, out4 = run([str(PY), str(tools / "r63_inv_ghost_chk.py"), "check",
                             str(O / "r91/invsqrt.kmx"), str(O / "r91/invsqrt.kmb"), "0"],
                            cwd=tools, timeout=900, label=f"r91chk_{name}")
            if "CHECK PASS" in out4:
                LAST = O / "r91/invsqrt.kmb"
                tail["used_r91"] = True
    S["winner"] = tail
    save()
    r = one_pass(LAST, f"win_{name}")
    if str(r.get("status", "")).endswith("PASS") and float(r.get("score", 1e18)) < 60927.0:
        shutil.copy(LAST, WORK / "invsqrt_multitemp.kmb")
        S["candidate"] = "invsqrt_multitemp.kmb"
        S["candidate_sha"] = hashlib.sha256(LAST.read_bytes()).hexdigest()
        save()

S["elapsed_s"] = round(time.time() - T0, 1)
save()
log("ALL DONE")

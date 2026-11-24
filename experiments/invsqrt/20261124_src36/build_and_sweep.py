"""invsqrt 20261124_src36 -- run the ThemBones invsqrt generator (m9dev off) and
sweep the width cap.

Facts established from the generator dataset (read-only, locally):
  * `vqcc_eligible.py` (team T7421) rebuilds the ThemBones invsqrt with ONE fix:
    pop cfg key `_fc18m9` (the optional m9dev device is not shipped) and skip
    the two comparisons against the published files.  That is exactly the
    FileNotFoundError that killed the earlier `cap` probe.
  * the real pipeline is `tools/f9_i1_stack.sh q18 <name> <staged q18 program>`
    on a copy of `src_s18_srcM`, NOT a direct call of `invsqrt_fc_g8.py`.
  * its published output is 39 wires, C = 1,616.80 (mean Toffoli 1,379.374 +
    237.42 rotation equivalent) -> score 63,055 at Q=39.  At Q=37 the same C
    would be 59,822 (< 60,927 baseline).  So the whole question is whether the
    generator can be planned 2 wires narrower.
  * the width after emit is the peak busy width of `inv_i39_relabel.py`
    (40 wires at emit -> 39 after the width step).
  * cap knobs: cfg["cap"] (global), cfg["_fc16r23n"] (the row-23/24 block),
    and env I39_CAPS="H1=..,DIV1=..,DIV2=..,END=.." (per-stage planning caps,
    r64_inv_stack_xcrun.py).

This kernel:
  A. builds the tbhome layout, pops _fc18m9, patches the two published-file
     comparisons out, runs the full pipeline once (control) and verifies it;
  B. runs emit+xpair+relabel for a list of cap variants (~1-2 min each) and
     reports width / expected toffolis / estimated score for each;
  C. runs the full pipeline + official 1-pass verification for the best variant
     whose width is <= 37, and keeps the .kmb if it scores < 60,927.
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
from fractions import Fraction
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

TB = next(input_root.rglob("f9_i1_stack.sh")).parents[1]      # .../invsqrt
assert (TB / "src_s18_srcM").is_dir(), TB
print("ThemBones invsqrt source:", TB, flush=True)


def save():
    (WORK / "summary.json").write_text(json.dumps(S, indent=2, default=str))


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- A. layout
if H.exists():
    shutil.rmtree(H)
tools = H / "Quantum/tools"
tools.mkdir(parents=True)
shutil.copytree(TB / "tools", tools, dirs_exist_ok=True)
ws = H / "qcc/ws/invsqrt_fc"
shutil.copytree(TB / "src_s18_srcM", ws / "s18/srcM")
(ws / "s18/cfg").mkdir(parents=True)
for c in ("cfg_M.json", "cfg_b312g.json"):
    shutil.copy(TB / "cfg" / c, ws / "s18/cfg" / c)
shutil.copytree(TB / "data/r59b0", ws / "best/r59b0")
(ws / "s19/q18").mkdir(parents=True)
shutil.copy(TB / "prog/q18_p7.json", ws / "s19/q18/q18_p7.json")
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
for c in ("cfg_M.json", "cfg_b312g.json"):
    p = ws / "s18/cfg" / c
    d = json.loads(p.read_text())
    d.pop("_fc18m9", None)
    p.write_text(json.dumps(d, indent=1))
log("layout ready")

# eligibility patch: never read/compare a published file
src = (tools / "f9_i1_stack.sh").read_text().splitlines()
new = []
for line in src:
    if "r63_inv_ghost_chk.py check $S18/files/M/invsqrt.kmx" in line:
        line = ('  echo "ELIG: comparison with the published fc18_M emit skipped" | tee $C/emit_chk.log; '
                'echo "CHECK PASS (skipped)" >> $C/emit_chk.log')
    elif "r63_inv_ghost_chk.py check $BASE" in line:
        line = 'echo "ELIG: proof against the published base skipped; CHECK PASS (skipped)" | tee $C/proof.log'
    new.append(line)
(tools / "elig_inv_stack.sh").write_text("\n".join(new) + "\n")

PROG = TB / "prog/dq18c.staged.json"
BASE_ENV = {**os.environ, "HOME": str(H), "PYTHONDONTWRITEBYTECODE": "1"}
R59 = ws / "best/r59b0"
EMIT_ENV = {
    "R41_XT": "MAIN", "C1ADD": "1", "C1PRED": "ctop", "C1UNDO": "1", "C1MIX": "1",
    "C1CCZ": "1", "C1MIXBEST": "1", "FCGEN": "7,3,0;9,3,1", "R41_XC": "DIV1",
    "FXACCCAP": "30", "R55_NET": str(R59 / "router.json"),
}


def run(cmd, cwd=None, env=None, timeout=3600, label=""):
    t = time.time()
    e = dict(BASE_ENV)
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=e,
                           capture_output=True, text=True, timeout=timeout)
        out = (p.stdout or "") + (("\nSTDERR:\n" + p.stderr) if p.stderr else "")
        rc = p.returncode
    except subprocess.TimeoutExpired as ex:
        out = "TIMEOUT\n" + (ex.stdout or "" if isinstance(ex.stdout, str) else "")
        rc = -1
    dt = round(time.time() - t, 1)
    log(f"[{label}] rc={rc} {dt}s :: {' '.join(map(str, cmd))[:150]}")
    if label:
        S.setdefault("steps", {})[label] = {"rc": rc, "time_s": dt, "tail": out[-2500:]}
        save()
    return rc, out


# ------------------------------------------------------- stats helpers
TOF = {"CCX", "CCZ", "CSWAP"}


def kmx_stats(path):
    """qubits, ops, static toffoli-like, expected toffoli, Z_POW classes."""
    lines = Path(path).read_text().splitlines()
    wires = set()
    texp = 0.0
    static = 0
    zcls = {"clifford": 0, "t": 0, "rotation": 0}
    depth = 0
    ops = 0
    for ln in lines:
        t = ln.split()
        if not t:
            continue
        k = t[0]
        if k in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        ops += 1
        if k == "PUSH_CONDITION":
            depth += 1
            continue
        if k == "POP_CONDITION":
            depth -= 1
            continue
        qs = []
        for tok in t[1:]:
            if len(tok) > 1 and tok[0] == "q" and tok[1:].isdigit():
                qs.append(int(tok[1:]))
            else:
                break
        wires.update(qs)
        cond = ("if" in t[1:]) or depth > 0
        if k in TOF:
            static += 1
            texp += 0.5 ** (depth + (1 if cond else 0))
        elif k == "Z_POW":
            a = Fraction(t[2])
            if a % Fraction(1, 2) == 0:
                zcls["clifford"] += 1
            elif a % Fraction(1, 4) == 0:
                zcls["t"] += 1
            else:
                zcls["rotation"] += 1
    nrot = zcls["rotation"]
    rot_eq = nrot * 28.97 / 4 if nrot else 0.0
    return {"qubits": (max(wires) + 1) if wires else 0, "ops": ops, "toffoli_static": static,
            "toffoli_exp": round(texp, 3), "zpow": zcls,
            "rot_eq": round(rot_eq, 2), "C_est": round(texp + rot_eq, 2)}


def one_pass(path, label, salt=""):
    c = km.Circuit.from_file(str(path), format="kmb")
    spec = vsi.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1, precision_bits=24)
    t = time.time()
    try:
        res = dict(vsi.verify(c, spec, salt=salt, batch_size=12))
    except AssertionError as ex:
        res = {"status": "FAIL", "error": str(ex)[:400]}
    res["time_s"] = round(time.time() - t, 1)
    res["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    log(f"VERIFY [{label}] {json.dumps(res)[:400]}")
    S[f"verify_{label}"] = res
    save()
    return res



def run_pipeline(label, env=None):
    """elig_inv_stack.sh q18 <label> <prog> CORES; retry with 0-1 if the taskset pin is rejected."""
    for cores in ("0", "0-1"):
        rc, out = run(["bash", str(tools / "elig_inv_stack.sh"), "q18", label, str(PROG), cores],
                      cwd=tools, env=env, timeout=3600, label=f"{label}_cores{cores}")
        if rc == 0:
            return rc, out
        if "affinity" not in out and "Invalid argument" not in out:
            return rc, out
        log("taskset pin rejected, retrying with cores=0-1")
    return rc, out


# ------------------------------------------------- A. full control run
S["control"] = {}
rcp, outp = run([sys.executable, "-c", "import sys,numpy,scipy,numba,kickmix;print(sys.version);print(numpy.__version__, scipy.__version__, numba.__version__)"], label="preflight")
log("preflight ok" if rcp == 0 else "preflight FAILED")
rc, out = run_pipeline("el")
FIN = H / "qcc/ws/f9_i1/best/el/invsqrt.kmb"
CFG = H / "qcc/ws/f9_i1/cfg/cfg_el.json"
SRCE = H / "qcc/ws/f9_i1/src/el"
if FIN.exists():
    S["control"] = {"sha256": hashlib.sha256(FIN.read_bytes()).hexdigest()}
    kmx = FIN.with_suffix(".kmx")
    if kmx.exists():
        S["control"].update(kmx_stats(kmx))
    c = km.Circuit.from_file(str(FIN), format="kmb")
    S["control"]["num_qubits"] = int(c.num_qubits)
    S["control"]["num_ops"] = len(c)
    S["control"]["toffoli_static"] = int(c.operation_statistics().num_toffoli_like)
    log("control final:", json.dumps(S["control"]))
    save()
    one_pass(FIN, "control")
else:
    S["control"] = {"error": "pipeline did not produce a file", "tail": out[-3000:]}
    save()

# ------------------------------------------------- B. cap sweep (emit only)
def probe(name, cfg_patch, env_patch, budget_s=900):
    t = time.time()
    O = H / f"probe/{name}"
    if O.exists():
        shutil.rmtree(O)
    O.mkdir(parents=True)
    cfg = json.loads(CFG.read_text())
    cfg.update(cfg_patch)
    cfgp = O / "cfg.json"
    cfgp.write_text(json.dumps(cfg, indent=1))
    shutil.copy(R59 / "angles.json", O / "angles.json")
    env = dict(EMIT_ENV)
    env["NUMBA_CACHE_DIR"] = f"/tmp/nb_{name}"
    env.update(env_patch)
    rc, out = run([str(PY), "-I", str(tools / "r64_inv_stack_xcrun.py"), "emit",
                   str(SRCE), str(O), str(O / "angles.json"), str(cfgp)],
                  cwd="/tmp", env=env, timeout=budget_s, label=f"emit_{name}")
    rec = {"cfg_patch": cfg_patch, "env_patch": env_patch, "emit_rc": rc,
           "emit_s": S["steps"][f"emit_{name}"]["time_s"]}
    emitline = [l for l in out.splitlines() if l.startswith("emit ")]
    rec["emit_line"] = emitline[-1][:300] if emitline else ""
    if not (O / "invsqrt.kmx").exists():
        rec["ok"] = False
        rec["error"] = out.splitlines()[-6:] if out else []
        S.setdefault("probes", {})[name] = rec
        save()
        log(f"probe {name}: EMIT FAILED")
        return rec
    e1 = O / "early.kmx"
    x1 = O / "xpair.kmx"
    w1 = O / "relabelled.kmx"
    run([str(PY), str(tools / "r63_inv_ghost_early.py"), str(O / "invsqrt.kmx"), str(e1),
         "q18,q19,q20,q21"], cwd=tools, timeout=600, label=f"early_{name}")
    run([str(PY), str(tools / "inv_i39_xpair.py"), str(e1), str(x1)], cwd=tools,
        timeout=600, label=f"xpair_{name}")
    rc2, out2 = run([str(PY), str(tools / "inv_i39_relabel.py"), str(x1), str(w1)],
                    cwd=tools, timeout=900, label=f"relabel_{name}")
    reline = [l for l in out2.splitlines() if "peak busy" in l]
    rec["relabel_line"] = reline[-1][:300] if reline else out2[-300:]
    rec["stats_emit"] = kmx_stats(O / "invsqrt.kmx")
    if w1.exists():
        rec["stats_relabelled"] = kmx_stats(w1)
        rec["ok"] = True
    else:
        rec["ok"] = False
    rec["wall_s"] = round(time.time() - t, 1)
    S.setdefault("probes", {})[name] = rec
    save()
    log(f"probe {name}: {rec.get('relabel_line','')[:160]}")
    return rec


S["probes"] = {}
variants = [
    ("control_emit", {}, {}),
    ("tags38", {}, {"I39_CAPS": "H1=38,DIV1=38,DIV2=38,END=38"}),
    ("tags37", {}, {"I39_CAPS": "H1=37,DIV1=37,DIV2=37,END=37"}),
    ("end38", {}, {"I39_CAPS": "END=38"}),
    ("h1_38", {}, {"I39_CAPS": "H1=38"}),
    ("main2_38", {}, {"I39_CAPS": "MAIN2=38"}),
    ("cap38", {"cap": 38}, {}),
    ("r23n38", {"_fc16r23n": 38}, {}),
    ("cap38_r23n38", {"cap": 38, "_fc16r23n": 38}, {}),
]
for name, cf, ef in variants:
    if time.time() - T0 > 7200:
        log("time budget reached before probe", name)
        break
    try:
        probe(name, cf, ef)
    except Exception as ex:
        log("probe crashed", name, repr(ex))
        S.setdefault("probes", {})[name] = {"ok": False, "crash": repr(ex)}
        save()

# ------------------------------------- C. full pipeline + verify for a winner
best = None
for name, rec in S.get("probes", {}).items():
    st = rec.get("stats_relabelled")
    if not rec.get("ok") or not st:
        continue
    q = st["qubits"]
    score_est = q * st["C_est"]
    rec["score_est"] = round(score_est, 1)
    if q <= 37 and (best is None or score_est < best[1]):
        best = (name, score_est, st)
S["best_probe"] = {"name": best[0], "score_est": round(best[1], 1), "stats": best[2]} if best else None
save()
log("best probe:", S["best_probe"])

if best and time.time() - T0 < 9000:
    name = best[0]
    cf, ef = next((c, e) for n, c, e in variants if n == name)
    # inject the cfg patch into cfg_M so the pipeline's mkcfg picks it up
    cm = ws / "s18/cfg/cfg_M.json"
    d = json.loads(cm.read_text())
    d.update(cf)
    cm.write_text(json.dumps(d, indent=1))
    env = dict(ef)
    rc, out = run_pipeline(name, env)
    FIN2 = H / f"qcc/ws/f9_i1/best/{name}/invsqrt.kmb"
    if FIN2.exists():
        c = km.Circuit.from_file(str(FIN2), format="kmb")
        S["winner"] = {"probe": name, "sha256": hashlib.sha256(FIN2.read_bytes()).hexdigest(),
                       "num_qubits": int(c.num_qubits), "num_ops": len(c),
                       "toffoli_static": int(c.operation_statistics().num_toffoli_like)}
        save()
        r = one_pass(FIN2, f"winner_{name}")
        if str(r.get("status", "")).endswith("PASS") and float(r.get("score", 1e18)) < 60927.0:
            shutil.copy(FIN2, WORK / "invsqrt_src36.kmb")
            S["candidate"] = "invsqrt_src36.kmb"
        save()
    else:
        S["winner"] = {"probe": name, "error": "no final file", "tail": out[-3000:]}
        save()

S["elapsed_s"] = round(time.time() - T0, 1)
save()
log("ALL DONE")

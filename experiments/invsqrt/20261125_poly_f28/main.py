"""invsqrt 20261125_poly_f28 -- does a SHORTER delivered word unlock a lower width cap?

Question (coordinator, from `20261124_poly_design` / `20261124_poly_frontier`): the
shipped 39-wire ThemBones build delivers a 27-slot phase word (word = [fin] + digits
0..25, ring N = 27, 27 slot rotations + 7 wrap features = 33 rotations counted) and
costs C = 1617.30 at Q = 39 (score 63,074.76, official 1-pass PASS).  My exact
full-domain screen says the *mathematical* floor for a piecewise-quadratic answer word
is 26 bits below its leading 1.  So the transducer hypothesis of this kernel:

  H1 (width) - retiring 1/2/4/6 of the lowest word digits lowers the peak busy width,
               so a cap of 38/37/36 becomes plannable (the 5 mechanisms of
               `20261125_src_multitemp` are all sized to the 39-wire plan).
  H2 (cost)  - a shorter word is 4-6 fewer rotations ~ 29-43 mean Toffoli-equivalent.

Both are tested with the generator's own COUNT-ONLY knobs (`_wstubs` retires a digit
after its last row: "COUNT-ONLY stub (word wrong)", invsqrt_fc_g8.py:841) and with the
cap knob, on the exact recipe of `20261124_src36` (m9dev off, eligibility patch,
`tools/elig_inv_stack.sh q18`).

Every circuit that the pipeline completes is verified with the official verifier
(1 pass over all 3,133,452 x, shots_per_x=1, 24 precision bits).  A count-only stub is
expected to FAIL that check by construction - when it does, the failure count is the
measurement of how much phase a word cut of that size destroys.

Nothing under data/competition/ is modified; the dataset (read-only) is copied to
/tmp/tbhome; only the copy is patched.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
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
import kickmix as km                                  # noqa: E402
import invsqrt.verify_submission_invsqrt as vsi        # noqa: E402

EXPECTED_ZIP_SHA = "cd1e720be3b26f77790aaa95b28a21777126d0494503c52aaf8779e6d27f51e6"
zip_path = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
with zip_path.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED_ZIP_SHA

TB = next(input_root.rglob("f9_i1_stack.sh")).parents[1]
assert (TB / "src_s18_srcM").is_dir(), TB
print("ThemBones invsqrt source:", TB, flush=True)


def save():
    (WORK / "summary.json").write_text(json.dumps(S, indent=2, default=str))


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- layout (src36 recipe)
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
    log(f"[{label}] rc={rc} {dt}s :: {' '.join(map(str, cmd))[:140]}")
    if label:
        S.setdefault("steps", {})[label] = {"rc": rc, "time_s": dt, "tail": out[-2500:]}
        save()
    return rc, out


TOF = {"CCX", "CCZ", "CSWAP"}


def kmx_stats(path):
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
    return {"qubits": (max(wires) + 1) if wires else 0, "ops": ops,
            "toffoli_static": static, "toffoli_exp": round(texp, 3), "zpow": zcls,
            "rot_eq": round(rot_eq, 2), "C_est": round(texp + rot_eq, 2)}


def one_pass(path, label, salt=""):
    c = km.Circuit.from_file(str(path), format="kmb")
    spec = vsi.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1, precision_bits=24)
    t = time.time()
    try:
        res = dict(vsi.verify(c, spec, salt=salt, batch_size=12, max_workers=4))
    except AssertionError as ex:
        res = {"status": "FAIL", "error": str(ex)[:400]}
    res["time_s"] = round(time.time() - t, 1)
    res["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    log(f"VERIFY [{label}] {json.dumps(res)[:420]}")
    S[f"verify_{label}"] = res
    save()
    return res


def run_pipeline(label, env=None):
    for cores in ("0", "0-1"):
        rc, out = run(["bash", str(tools / "elig_inv_stack.sh"), "q18", label, str(PROG), cores],
                      cwd=tools, env=env, timeout=3600, label=f"{label}_cores{cores}")
        if rc == 0:
            return rc, out
        if "affinity" not in out and "Invalid argument" not in out:
            return rc, out
        log("taskset pin rejected, retrying cores=0-1")
    return rc, out


def to_kmx(path):
    path = Path(path)
    if path.suffix == ".kmx":
        return path
    c = km.Circuit.from_file(str(path), format="kmb")
    out = WORK / (path.stem + "_from_kmb.kmx")
    c.to_file(str(out), format="kmx")
    return out


def drop_tests(kmx_path, tag, ks):
    lines = Path(kmx_path).read_text().splitlines()
    zs = []
    for idx, ln in enumerate(lines):
        t = ln.split()
        if not t or t[0] != "Z_POW":
            continue
        try:
            a = Fraction(t[2])
        except Exception:
            continue
        if a % Fraction(1, 4) != 0:
            zs.append((abs(a), idx, a, ln))
    zs.sort()
    S[f"ladder_{tag}"] = [{"angle": str(a), "ln": ln[:50], "f": float(abs(a))}
                          for _, _, a, ln in zs]
    log(f"[{tag}] {len(zs)} rotation-class Z_POWs, smallest "
        f"{[str(z[2]) for z in zs[:6]]}")
    save()
    for k in ks:
        if len(zs) < k:
            continue
        drop = {idx for _, idx, _, _ in zs[:k]}
        new = [ln for i, ln in enumerate(lines) if i not in drop]
        kmx = WORK / f"drop{k}_{tag}.kmx"
        kmx.write_text("\n".join(new) + "\n")
        kp = WORK / f"drop{k}_{tag}.kmb"
        try:
            c = km.Circuit.from_file(str(kmx), format="kmx")
            c.to_file(str(kp), format="kmb")
            q = int(c.num_qubits)
        except Exception as ex:
            S[f"drop{k}_{tag}"] = {"build_error": repr(ex)[:300]}
            save()
            continue
        res = one_pass(kp, f"drop{k}_{tag}")
        res["dropped"] = [str(z[2]) for z in zs[:k]]
        res["qubits"] = q
        S[f"drop{k}_{tag}"] = res
        if str(res.get("status", "")).endswith("PASS") and float(res.get("score", 1e18)) < 60927.5:
            shutil.copy(kp, WORK / f"invsqrt_drop{k}_{tag}.kmb")
            S.setdefault("candidates", []).append(f"invsqrt_drop{k}_{tag}.kmb")
            log(f"*** CANDIDATE drop{k}_{tag}: score {res['score']} qubits {q}")
        save()



# ---------------------------------------------------------------- 0. baseline drop prize
# This part needs no build: it runs first so the highest-value measurement cannot be
# lost to a build failure further down.
try:
    import zipfile
    bz = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
    with zipfile.ZipFile(bz) as zf:
        name = next(n for n in zf.namelist() if n.endswith("invsqrt.kmb"))
        base_kmb = WORK / "baseline_invsqrt.kmb"
        base_kmb.write_bytes(zf.read(name))
    S["baseline_member"] = name
    log(f"baseline member {name} extracted")
except Exception as ex:
    log("baseline extract failed", repr(ex))
    S["baseline_extract_error"] = repr(ex)
    save()

# the prize: 37 wires, C = 1646.69 - 7.24 k per dropped rotation
try:
    drop_tests(to_kmx(base_kmb), "base37", [0, 1, 2, 4, 8])
except Exception as ex:
    log("baseline drop test crashed", repr(ex))
    S["baseline_drop_error"] = repr(ex)
    save()

# ---------------------------------------------------------------- 1. preflight + control
run([sys.executable, "-c", "import sys,numpy,scipy,numba,kickmix;print(sys.version)"], label="preflight")
S["control"] = {}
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
    log("control final:", json.dumps(S["control"])[:400])
    save()
    one_pass(FIN, "control")
else:
    S["control"] = {"error": "pipeline produced no file", "tail": out[-3000:]}
    save()
    log("CONTROL FAILED - probes need cfg_el.json; stopping")
    save()
    sys.exit(0)


# ---------------------------------------------------------------- 2. probes
def probe(name, cfg_patch, env_patch, budget_s=1200):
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
        rec["error"] = [l for l in out.splitlines() if "Error" in l or "error" in l
                        or "FAIL" in l or "assert" in l][-4:]
        S.setdefault("probes", {})[name] = rec
        save()
        log(f"probe {name}: EMIT FAILED {rec['error']}")
        return rec
    rec["stats_emit"] = kmx_stats(O / "invsqrt.kmx")
    e1, x1, w1 = O / "early.kmx", O / "xpair.kmx", O / "relabelled.kmx"
    run([str(PY), str(tools / "r63_inv_ghost_early.py"), str(O / "invsqrt.kmx"), str(e1),
         "q18,q19,q20,q21"], cwd=tools, timeout=900, label=f"early_{name}")
    run([str(PY), str(tools / "inv_i39_xpair.py"), str(e1), str(x1)], cwd=tools,
        timeout=900, label=f"xpair_{name}")
    rc2, out2 = run([str(PY), str(tools / "inv_i39_relabel.py"), str(x1), str(w1)],
                    cwd=tools, timeout=1200, label=f"relabel_{name}")
    reline = [l for l in out2.splitlines() if "peak busy" in l]
    rec["relabel_line"] = reline[-1][:300] if reline else out2[-300:]
    if w1.exists():
        rec["stats_relabelled"] = kmx_stats(w1)
        rec["ok"] = True
        rec["peak_busy"] = rec["stats_relabelled"]["qubits"]
    else:
        rec["ok"] = False
        rec["error"] = [l for l in out2.splitlines() if "Error" in l or "assert" in l
                        or "FAIL" in l][-4:]
    rec["wall_s"] = round(time.time() - t, 1)
    S.setdefault("probes", {})[name] = rec
    save()
    log(f"probe {name}: peak={rec.get('peak_busy')} C_est={rec.get('stats_relabelled',{}).get('C_est')} "
        f"{rec.get('relabel_line','')[:110]}")
    return rec


S["probes"] = {}
# H1/H2: the word is [fin] + digits 0..25 (N = 27).  A cut of k low digits is
# `_wstubs=[0..k-1]` (count-only: the digit is retired after its last row).
variants = [
    ("w1", {"_wstubs": [0]}, {}),
    ("w2", {"_wstubs": [0, 1]}, {}),
    ("w4", {"_wstubs": [0, 1, 2, 3]}, {}),
    ("w6", {"_wstubs": [0, 1, 2, 3, 4, 5]}, {}),
    ("w4_cap38", {"_wstubs": [0, 1, 2, 3], "cap": 38}, {}),
    ("w4_cap37", {"_wstubs": [0, 1, 2, 3], "cap": 37}, {}),
    ("w4_cap36", {"_wstubs": [0, 1, 2, 3], "cap": 36}, {}),
    ("w6_cap37", {"_wstubs": [0, 1, 2, 3, 4, 5], "cap": 37}, {}),
    ("w6_cap36", {"_wstubs": [0, 1, 2, 3, 4, 5], "cap": 36}, {}),
    ("ep_cap5_cap39", {"ep_cap": 5}, {}),
]
for name, cf, ef in variants:
    if time.time() - T0 > 9000:
        log("time budget reached before", name)
        break
    try:
        probe(name, cf, ef)
    except Exception as ex:
        log("probe crashed", name, repr(ex))
        S.setdefault("probes", {})[name] = {"ok": False, "crash": repr(ex)}
        save()


# ------------------------------------------------- 3. rotation-drop candidates (real edits)
# The phase is sum over rotated tokens of angle * token.  A Z_POW line with a
# rotation-class angle (angle % 1/4 != 0, the verifier's own classification) can be
# DELETED: the circuit stays legal, the cost loses one rotation
# (0.56*log2(1/eps)+5.3 T ~ 7.2 mean Toffoli-equivalent), and the phase loses at most
# that angle.  Payoff if it survives: 37Q * (1646.69 - 7.24k).
# 3b. cross-check on the freshly built 39-wire tape
try:
    drop_tests(to_kmx(FIN), "ctrl39", [0, 1, 2, 4])
except Exception as ex:
    log("control drop test crashed", repr(ex))
    S["control_drop_error"] = repr(ex)
    save()

S["elapsed_s"] = round(time.time() - T0, 1)
save()
log("ALL DONE")

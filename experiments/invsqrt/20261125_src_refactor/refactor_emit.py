"""invsqrt 20261125_src_refactor -- surgically unblock the ThemBones src_dq18c
emitter at cap 38 / 37 / 36.

Measured baseline (2026-11-24, `20261124_src36`): the device-off pipeline emits a
valid 39-wire circuit, official 1-pass PASS 63,074.76, C = 1,617.30
(mean Toffoli 1,379.88 + 237.42 rotation) -- 29.4 Toffoli-eq cheaper than the
public 37Q tape.  So 37 wires would score 59,840 (-1.78 %) and 36 wires ~58,500.

The five blockers found in `20261125_src_multitemp` and their surgical fixes:

 1. `invsqrt_fc17_skipe.py:660` block23 live assert (`live 39 > cap 38`)
    -> `MT_NOCAP=1`: record-only, the block may use one wire above the cap.
 2. `invsqrt_fk_epkit.py:92` `Lanes.get` assert (`endpoint lanes 2 > 1`)
    -> `EP_NOCAP=1`: soft assert; the END stage allocates one extra lane and
       `w26`'s lane budget is floored at `EP_MIN` (`ep_auto` otherwise gives it
       `c.cap - c.live` = 1 spare).
 3. `invsqrt_fw_chiprog.py` DAG temporaries (`no schedule within 1/2`)
    -> `MT_MIN=2` floors every AND-DAG budget.
 4. cub/acc table budget `cap - live` <= 0 at cap <= 37
    -> the same `MT_MIN` floor on `emit_cub_auto_prog`'s budget.
 5. `invsqrt_fc_s8m3.py:240` only at cap 34 (not touched).

Because the pipeline re-copies `src_s18_srcM` and re-applies genpatch, the
patched tree is used only for the emit probes; the winner's tail is run by hand
(width step -> kmb -> `invsqrt_fc_s7pubchain.sh` -> R91 -> official 1-pass), so
the patches survive.

Budget: beat 60,927.56 at 37 wires needs C < 1,646.6 (+29.4 over 1,617.30);
at 36 wires C < 1,692.4 (+75.1).
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import replace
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
EXPECTED = "cd1e720be3b26f77790aaa95b28a21777126d0494503c52aaf8779e6d27f51e6"
zp = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
with zp.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED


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
    except subprocess.TimeoutExpired:
        out, rc = "TIMEOUT\n", -1
    log(f"[{label}] rc={rc} {round(time.time() - t, 1)}s")
    if label:
        S.setdefault("steps", {})[label] = {"rc": rc, "tail": out[-1800:]}
        save()
    return rc, out


rc, out = run([str(PY), "-I", str(tools / "s5_inv_h1end_genpatch.py"), str(SRC)],
              label="genpatch", timeout=900)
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
log("cfg ready: cap", cfg.get("cap"), "_fc16r23n", cfg.get("_fc16r23n"),
    "ep_auto", cfg.get("ep_auto"), "ep_cap", cfg.get("ep_cap"))

# ------------------------------------------------------------------ patches
MT = 'int(__import__("os").environ.get("MT_MIN", "1"))'
NOCAP = '__import__("os").environ.get("MT_NOCAP")'
EPMIN = 'int(__import__("os").environ.get("EP_MIN", "1"))'
EPCAP = '__import__("os").environ.get("EP_NOCAP")'
nsub = {}
for root in (SRC, tools):
    for f in sorted(root.glob("*.py")):
        t0 = t = f.read_text()
        t = t.replace("max(1, c.cap - c.live)", f"max({MT}, c.cap - c.live)")
        t = t.replace("budget = c.cap - c.live", f"budget = max({MT}, c.cap - c.live)")
        t = t.replace("C = c.cap - c.live", f"C = max({MT}, c.cap - c.live)")
        t = t.replace("C = cap - c.live", f"C = max({MT}, cap - c.live)")
        t = re.sub(r'( *)assert c\.live <= cap, \("(r2[34]n): live %d above the cap %d" % \(c\.live, cap\)\)',
                   lambda m: f'{m.group(1)}if not {NOCAP}:\n{m.group(1)}    assert c.live <= cap, '
                             '("' + m.group(2) + ': live %d above the cap %d" % (c.live, cap))', t)
        # END lane budget: floor it (ep_auto gives it c.cap - c.live, i.e. the spare count)
        t = t.replace('cap = min(int(cfg.get("ep_max", 9)), c.cap - c.live)',
                      f'cap = max({EPMIN}, min(int(cfg.get("ep_max", 9)), c.cap - c.live))')
        # END lane assert: soft under EP_NOCAP (the stage may hold one lane above its budget)
        t = t.replace('        assert self.used <= self.cap, ("endpoint lanes", self.used, self.cap)',
                      f'        if not {EPCAP}:\n'
                      '            assert self.used <= self.cap, ("endpoint lanes", self.used, self.cap)')
        if t != t0:
            f.write_text(t)
            nsub[f.as_posix().replace(str(H), "")] = sum(t.count(x) for x in ("MT_MIN", "MT_NOCAP", "EP_MIN", "EP_NOCAP"))
S["patched"] = nsub
save()
log("patched files:", json.dumps(nsub))

R59 = ws / "best/r59b0"
EMIT_ENV = {"R41_XT": "MAIN", "C1ADD": "1", "C1PRED": "ctop", "C1UNDO": "1", "C1MIX": "1",
            "C1CCZ": "1", "C1MIXBEST": "1", "FCGEN": "7,3,0;9,3,1", "R41_XC": "DIV1",
            "FXACCCAP": "30", "R55_NET": str(R59 / "router.json")}


def to_kmb(kmx_in, kmb_out):
    run([PY, "-c",
         "import sys; sys.path.insert(0, %r); import invsqrt_fw_rw as R; R.to_kmb(%r, %r)"
         % (str(tools), str(kmx_in), str(kmb_out))], cwd=str(tools), timeout=600, label="tokmb")
    if not Path(kmb_out).exists():
        km.Circuit.from_file(str(kmx_in), format="kmx").to_file(str(kmb_out), format="kmb")


def width_step(kmx_in, tag):
    e, x, r = H / f"w/{tag}_early.kmx", H / f"w/{tag}_xpair.kmx", H / f"w/{tag}_rel.kmx"
    e.parent.mkdir(parents=True, exist_ok=True)
    run([PY, str(tools / "r63_inv_ghost_early.py"), str(kmx_in), str(e), "q18,q19,q20,q21"],
        cwd=str(tools), timeout=900, label=f"early_{tag}")
    if not e.exists():
        shutil.copy(kmx_in, e)
    run([PY, str(tools / "inv_i39_xpair.py"), str(e), str(x)], cwd=str(tools), timeout=900,
        label=f"xpair_{tag}")
    if not x.exists():
        shutil.copy(e, x)
    rc, out = run([PY, str(tools / "inv_i39_relabel.py"), str(x), str(r)], cwd=str(tools),
                  timeout=1500, label=f"relabel_{tag}")
    m = re.search(r"wires before (\d+), peak busy (\d+), labels after (\d+)", out)
    return (r if r.exists() else x), (tuple(int(v) for v in m.groups()) if m else None)


def official(path, label, max_x=None, salt="", workers=4, shas=True):
    cc = km.Circuit.from_file(str(path), format="kmb")
    spec = vsi.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1, precision_bits=24)
    if max_x:
        spec = replace(spec, max_x=(max_x // 12) * 12)
    t = time.time()
    try:
        res = dict(vsi.verify(cc, spec, salt=salt, batch_size=12, max_workers=workers))
    except AssertionError as ex:
        res = {"status": "FAIL", "error": str(ex)[:400]}
    except Exception as ex:
        res = {"status": "ERROR", "error": repr(ex)[:400]}
    res["time_s"] = round(time.time() - t, 1)
    res["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    log(f"VERIFY [{label}] {json.dumps(res)[:340]}")
    S[f"verify_{label}"] = res
    save()
    return res


def probe(cap, r23=None, timeout=1800):
    tag = f"cap{cap}"
    O = H / f"probe/{tag}"
    if O.exists():
        shutil.rmtree(O)
    O.mkdir(parents=True)
    c2 = json.loads(CFGP.read_text())
    c2["cap"] = cap
    c2["_fc16r23n"] = cap if r23 is None else r23
    (O / "cfg.json").write_text(json.dumps(c2, indent=1))
    shutil.copy(R59 / "angles.json", O / "angles.json")
    env = dict(EMIT_ENV)
    env.update({"NUMBA_CACHE_DIR": f"/tmp/nb_{tag}", "MT_MIN": "2", "FC18_C1": "1",
                "MT_NOCAP": "1", "EP_NOCAP": "1", "EP_MIN": "2"})
    rc, out = run([str(PY), "-I", str(tools / "r64_inv_stack_xcrun.py"), "emit",
                   str(SRC), str(O), str(O / "angles.json"), str(O / "cfg.json")],
                  cwd="/tmp", env=env, timeout=timeout, label=f"emit_{tag}")
    rec = {"cap": cap, "_fc16r23n": c2["_fc16r23n"], "emit_rc": rc}
    el = [l for l in out.splitlines() if l.startswith("emit ")]
    rec["emit_line"] = el[-1][:240] if el else ""
    m = re.search(r"toffolis_exp ([\d.]+) static (\d+) wires (\d+) peak (\d+)", rec["emit_line"])
    if m:
        rec.update({"toffolis_exp": float(m.group(1)), "static": int(m.group(2)),
                    "wires_emit": int(m.group(3)), "peak_emit": int(m.group(4))})
    if not (O / "invsqrt.kmx").exists():
        rec["ok"] = False
        rec["error"] = [l for l in out.splitlines() if l.strip()][-4:]
        S.setdefault("probes", {})[tag] = rec
        save()
        log(f"probe {tag}: EMIT FAILED {rec['error']}")
        return rec
    rel, grp = width_step(O / "invsqrt.kmx", tag)
    rec["width"] = grp
    rec["ok"] = True
    rec["rel_kmx"] = str(rel)
    S.setdefault("probes", {})[tag] = rec
    save()
    log(f"probe {tag}: {grp} toffolis_exp={rec.get('toffolis_exp')}")
    return rec


probes = {}
for cap in (39, 38, 37, 36):
    if time.time() - T0 > 6000:
        break
    try:
        probes[cap] = probe(cap)
    except Exception as ex:
        log("probe crashed", cap, repr(ex))
        S.setdefault("probes", {})[f"cap{cap}"] = {"crash": repr(ex)}
        save()

# ------------------------------------------------------------------ verify the best <= 37
best = None
for cap, rec in probes.items():
    if rec.get("ok") and rec.get("width") and rec["width"][2] <= 37:
        c_est = (rec.get("toffolis_exp", 1e9)) - 22.5 + 237.42
        score = rec["width"][2] * c_est
        rec["C_est"], rec["score_est"] = round(c_est, 1), round(score, 1)
        if best is None or score < best[0]:
            best = (score, cap, rec)
S["best"] = {"cap": best[1], "score_est": round(best[0], 1)} if best else None
save()
log("best probe:", S["best"])

if best:
    score, cap, rec = best
    rel = Path(rec["rel_kmx"])
    kb = rel.with_suffix(".kmb")
    to_kmb(rel, kb)
    cc = km.Circuit.from_file(str(kb), format="kmb")
    rec["kmb_qubits"] = int(cc.num_qubits)
    rec["kmb_toffoli_static"] = int(cc.operation_statistics().num_toffoli_like)
    save()
    small = official(kb, f"cap{cap}_small", max_x=19992)
    if str(small.get("status", "")).endswith("PASS"):
        # full tail: P1 fixed point + post-chain + R91 carry
        rc, out = run(["bash", str(tools / "sh/invsqrt_fc_s7pubchain.sh"),
                       str(H / f"pc/{cap}"), "0", str(kb)], cwd=str(tools), timeout=2400,
                      label=f"postchain_cap{cap}")
        fin = H / f"pc/{cap}/{kb.stem}/final.kmb"
        if not fin.exists():
            cand = sorted((H / f"pc/{cap}").rglob("final.kmb")) if (H / f"pc/{cap}").exists() else []
            fin = cand[0] if cand else kb
        rec["final"] = str(fin)
        LAST = fin
        rc3, out3 = run([str(PY), str(tools / "invsqrt_fc_s19r91pass.py"), str(fin),
                         str(H / f"probe/cap{cap}/cfg.json"), str(H / f"r91/{cap}")],
                        cwd=str(tools), timeout=900, label=f"r91_cap{cap}")
        r91k = H / f"r91/{cap}/invsqrt.kmb"
        if r91k.exists():
            LAST = r91k
            rec["used_r91"] = True
        cc = km.Circuit.from_file(str(LAST), format="kmb")
        rec["final_qubits"] = int(cc.num_qubits)
        rec["final_toffoli_static"] = int(cc.operation_statistics().num_toffoli_like)
        save()
        full = official(LAST, f"cap{cap}_full")
        if str(full.get("status", "")).endswith("PASS") and float(full.get("score", 1e18)) < 60927.56:
            shutil.copy(LAST, WORK / "invsqrt_refactor.kmb")
            S["candidate"] = {"file": "invsqrt_refactor.kmb", "score": float(full["score"]),
                              "qubits": int(cc.num_qubits), "sha256": full["sha256"], "cap": cap}
            save()
            log("CANDIDATE SAVED", full["score"], int(cc.num_qubits))

S["elapsed_s"] = round(time.time() - T0, 1)
save()
log("ALL DONE")

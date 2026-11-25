"""invsqrt 20261125_arch36_split -- zero-cost ALAP re-scheduling at the 11 value-peak
cascades of 6b592145 (the 'fan-out split' corrected to its exact algebraic form).

Why not literally split the CZ list: the cascade is
    X ...; PUSH if b; CZ q_i Q x16-17; POP; CCX a b Q
`CZ` is diagonal and changes no wire value, and every `q_i` is live for its own
reasons, so re-ordering or splitting the CZ list cannot change the busy width.
What *can* change it for free is the temporary Q and any **parked** value (written
before the peak, first read after it): moving its creation later - up to just
before its first read - shortens its busy interval without touching any gate
count.  That is exact iff every control of the creating gate is not written
between the old and the new position (its value is then identical) and the target
is untouched in between.

Kernel steps:
  1. parse the tape (value vs phase ops, PUSH/if context), build write/read lists;
  2. at each of the 11 peak windows list live scratch wires with creator + next
     read, flag parked ones, and test the exact ALAP move condition;
  3. build the child tapes (one move each, pure reordering, 0 Toffoli), width-step
     them (early -> xpair -> relabel), read the relabelled width;
  4. for a child at <= 36 wires: exact small-range official check
     (x = 1..19,992, batch 12) then the full 1-pass (3,133,452 shots, batch 12,
     --max-workers 4); a PASS below 60,927 is written to /kaggle/working.
"""

import bisect
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

T0 = time.time()
input_root = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/inv36")
TMP.mkdir(parents=True, exist_ok=True)
S = {}

verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))
import kickmix as kmx
import invsqrt.verify_submission_invsqrt as vsi

TOOLS = next(input_root.rglob("invsqrt_pp_width.py")).parent
PY = sys.executable


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def save():
    (WORK / "summary.json").write_text(json.dumps(S, indent=2, default=str))


def run(cmd, cwd=None, timeout=1800, label=""):
    t = time.time()
    try:
        p = subprocess.run([str(x) for x in cmd], cwd=str(cwd) if cwd else None,
                           capture_output=True, text=True, timeout=timeout,
                           env={**__import__("os").environ,
                                "PYTHONDONTWRITEBYTECODE": "1"})
        out = (p.stdout or "") + (("\nSTDERR:\n" + p.stderr) if p.stderr else "")
        rc = p.returncode
    except subprocess.TimeoutExpired:
        out, rc = "TIMEOUT\n", -1
    log(f"[{label}] rc={rc} {round(time.time() - t, 1)}s")
    if label:
        S.setdefault("steps", {})[label] = {"rc": rc, "tail": out[-2000:]}
        save()
    return rc, out


# ------------------------------------------------------------------ baseline
EXPECTED = "cd1e720be3b26f77790aaa95b28a21777126d0494503c52aaf8779e6d27f51e6"
zp = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
with zp.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED
base_kmb = TMP / "base.kmb"
with zipfile.ZipFile(zp) as zf:
    base_kmb.write_bytes(zf.read("invsqrt.kmb"))
assert hashlib.sha256(base_kmb.read_bytes()).hexdigest().startswith("6b592145")
circ = kmx.Circuit.from_file(str(base_kmb), format="kmb")
buf = io.BytesIO()
circ.to_file(buf, format="kmx")
LINES = buf.getvalue().decode("ascii").splitlines()
base_kmx = TMP / "base.kmx"
base_kmx.write_text("\n".join(LINES) + "\n", encoding="ascii")
log(f"base: {int(circ.num_qubits)} qubits, {len(LINES)} kmx lines")
S["base"] = {"qubits": int(circ.num_qubits), "lines": len(LINES),
             "sha256": hashlib.sha256(base_kmb.read_bytes()).hexdigest()}

# ------------------------------------------------------------------ parse
RESET = {"HMR", "R"}


def parse(lines):
    ops, depth = [], 0
    for ln, line in enumerate(lines, 1):
        t = line.split()
        if not t:
            continue
        k = t[0]
        if k in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        if k == "PUSH_CONDITION":
            depth += 1
            continue
        if k == "POP_CONDITION":
            depth -= 1
            continue
        ws = []
        for tok in t[1:]:
            if len(tok) > 1 and tok[0] == "q" and tok[1:].isdigit():
                ws.append(int(tok[1:]))
            else:
                break
        ops.append({"k": k, "w": ws, "cond": ("if" in t[1:]) or depth > 0,
                    "ln": ln, "line": line})
    return ops


ops = parse(LINES)
n = len(ops)
ln_to_i = {o["ln"]: i for i, o in enumerate(ops)}
S["ops"] = n

writes = defaultdict(list)
for i, o in enumerate(ops):
    k, w = o["k"], o["w"]
    if k == "X":
        writes[w[0]].append(i)
    elif k == "CX":
        writes[w[1]].append(i)
    elif k == "CCX":
        writes[w[2]].append(i)
    elif k == "SWAP":
        writes[w[0]].append(i)
        writes[w[1]].append(i)
    elif k == "CSWAP":
        writes[w[1]].append(i)
        writes[w[2]].append(i)
    elif k in RESET:
        writes[w[0]].append(i)


def last_write(w, i):
    a = writes.get(w, [])
    j = bisect.bisect_left(a, i)
    return a[j - 1] if j else None


def first_touch_after(w, i):
    for k in range(i + 1, n):
        if w in ops[k]["w"]:
            return k
    return None


def written_between(w, a, b):
    j0 = bisect.bisect_right(writes.get(w, []), a)
    j1 = bisect.bisect_left(writes.get(w, []), b)
    return j1 > j0


touch = defaultdict(list)
for i, o in enumerate(ops):
    for w in o["w"]:
        touch[w].append(i)

live_at = defaultdict(set)
for w, lst in touch.items():
    start = prev = None
    for i in lst:
        if start is None:
            start = i
        prev = i
        if ops[i]["k"] in RESET:
            for j in range(start, i + 1):
                live_at[j].add(w)
            start = None
    if start is not None:
        for j in range(start, prev + 1):
            live_at[j].add(w)

PEAK_LINES = [(40404, 40421), (40842, 40859), (41287, 41299), (41722, 41743),
              (41752, 41772), (42169, 42185), (42662, 42682), (51433, 51450),
              (51458, 51475), (51950, 51961), (51969, 51980)]

report = []
cands = {}
for (la, lb) in PEAK_LINES:
    idxs = [ln_to_i[x] for x in range(la, lb + 1) if x in ln_to_i]
    i0 = idxs[0]
    live = sorted(w for w in live_at[i0] if w >= 22)
    det = []
    for w in live:
        cw = last_write(w, i0)
        ft = first_touch_after(w, i0)
        parked = cw is not None and ft is not None and not any(
            w in ops[k]["w"] for k in range(cw + 1, ft))
        rec = {"w": w, "create": ops[cw]["line"].strip() if cw is not None else None,
               "create_op": cw, "next_touch": ops[ft]["line"].strip() if ft is not None else None,
               "next_touch_op": ft, "parked": parked}
        if parked:
            o = ops[cw]
            ctrls = o["w"][:-1] if o["k"] in ("CCX", "CX") else []
            ok = o["k"] in ("CCX", "CX") and bool(ctrls)
            why = []
            for q in ctrls:
                if written_between(q, cw, ft):
                    ok = False
                    why.append(f"q{q} written in between")
            rec["alap_ok"] = bool(ok)
            rec["alap_why"] = why
            if ok:
                cands.setdefault(w, []).append({"create_op": cw, "to_op": ft, "peaks": [[la, lb]]})
        det.append(rec)
    report.append({"peak_lines": [la, lb], "n_live_scratch": len(live),
                   "parked": [d for d in det if d["parked"]], "live": det})
    log(f"peak {la}-{lb}: live={len(live)} parked={sum(1 for d in det if d['parked'])} "
        f"alap_ok={sum(1 for d in det if d.get('alap_ok'))}")
S["peaks"] = report
S["cands"] = cands
save()
log("ALAP-movable parked wires:", {w: v for w, v in list(cands.items())[:8]})

# ------------------------------------------------------------------ children
def build_child(moves, out_kmx):
    ins = defaultdict(list)
    drop = set()
    for f, t in moves:
        ins[t].append(f)
        drop.add(f)
    out = []
    for i, o in enumerate(ops):
        for f in ins.get(i, []):
            out.append(ops[f]["line"])
        if i in drop:
            continue
        out.append(o["line"])
    Path(out_kmx).write_text("\n".join(out) + "\n", encoding="ascii")


def width_step(kmx_in, tag):
    e, x, r = TMP / f"{tag}_early.kmx", TMP / f"{tag}_xpair.kmx", TMP / f"{tag}_rel.kmx"
    run([PY, str(TOOLS / "r63_inv_ghost_early.py"), str(kmx_in), str(e), "q18,q19,q20,q21"],
        cwd=str(TOOLS), timeout=900, label=f"early_{tag}")
    if not e.exists():
        shutil.copy(kmx_in, e)
    run([PY, str(TOOLS / "inv_i39_xpair.py"), str(e), str(x)], cwd=str(TOOLS), timeout=900,
        label=f"xpair_{tag}")
    if not x.exists():
        shutil.copy(e, x)
    rc, out = run([PY, str(TOOLS / "inv_i39_relabel.py"), str(x), str(r)], cwd=str(TOOLS),
                  timeout=1200, label=f"relabel_{tag}")
    m = re.search(r"wires before (\d+), peak busy (\d+), labels after (\d+)", out)
    return (r if r.exists() else x), (m.groups() if m else None), out


def to_kmb(kmx_in, kmb_out):
    rc, out = run([PY, "-c",
                   "import sys; sys.path.insert(0, %r); import invsqrt_fw_rw as R; R.to_kmb(%r, %r)"
                   % (str(TOOLS), str(kmx_in), str(kmb_out))], cwd=str(TOOLS), timeout=600,
                  label="tokmb")
    if not Path(kmb_out).exists():
        cc = kmx.Circuit.from_file(str(kmx_in), format="kmx")
        cc.to_file(str(kmb_out), format="kmb")


def official(path, label, max_x=None, salt="", workers=4):
    cc = kmx.Circuit.from_file(str(path), format="kmb")
    spec = vsi.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1, precision_bits=24)
    if max_x:
        mx = (max_x // 12) * 12
        spec = replace(spec, max_x=mx)
    t = time.time()
    try:
        res = dict(vsi.verify(cc, spec, salt=salt, batch_size=12, max_workers=workers))
    except AssertionError as ex:
        res = {"status": "FAIL", "error": str(ex)[:300]}
    except Exception as ex:
        res = {"status": "ERROR", "error": repr(ex)[:300]}
    res["time_s"] = round(time.time() - t, 1)
    res["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    log(f"VERIFY [{label}] {json.dumps(res)[:320]}")
    S[f"verify_{label}"] = res
    save()
    return res


made = []
for k, (w, lst) in enumerate(list(cands.items())[:3]):
    mv = lst[0]
    ck = TMP / f"child{k}.kmx"
    build_child([(mv["create_op"], mv["to_op"])], ck)
    try:
        ch = kmx.Circuit.from_file(str(ck), format="kmx")
    except Exception as ex:
        log("child build failed", k, repr(ex))
        continue
    rec = {"wire": w, "move_op": [mv["create_op"], mv["to_op"]], "qubits": int(ch.num_qubits)}
    rel, grp, out = width_step(ck, f"c{k}")
    rec.update({"width_line": grp, "relabel_out": out[-300:]})
    if grp:
        rec["labels_after"] = int(grp[2])
    made.append(rec)
    S["children"] = made
    save()
    log(f"child{k} wire q{w}: {grp}")
    if grp and int(grp[2]) <= 36:
        kb = TMP / f"child{k}_rel.kmb"
        to_kmb(rel, kb)
        cc = kmx.Circuit.from_file(str(kb), format="kmb")
        rec["kmb_qubits"] = int(cc.num_qubits)
        small = official(kb, f"c{k}_small", max_x=19992)
        rec["small"] = small.get("status"), small.get("score")
        save()
        if str(small.get("status", "")).endswith("PASS"):
            full = official(kb, f"c{k}_full")
            if str(full.get("status", "")).endswith("PASS") and float(full.get("score", 1e18)) < 60927.0:
                shutil.copy(kb, WORK / "invsqrt_36q.kmb")
                S["candidate"] = {"file": "invsqrt_36q.kmb", "score": float(full["score"]),
                                  "sha256": full["sha256"]}
                save()
                log("CANDIDATE SAVED", full["score"])

S["elapsed_s"] = round(time.time() - T0, 1)
save()
log("ALL DONE")

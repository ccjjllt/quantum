"""invsqrt 20261125_arch36_split exp 2 -- eliminate the peak's copy wires by
source substitution (the exact form of the 'fan-out split').

exp 1 measured why splitting the CZ list cannot help (CZ is diagonal, the
partners are live for their own reasons) and showed the peak's structure:

    CX a b            b is a *clean copy* of a (b's previous write is a reset),
    ...               b is parked (untouched) for 10-100 ops,
    CZ r b  (x N)     b is used only as a diagonal phase operand.

So b can be replaced by a at every one of those uses and the creating CX
deleted: `CZ r b` -> `CZ r a` (same phase, since b == a), the CX gone, b dead for
the whole span.  Zero Toffoli, zero T, and the busy width drops wherever b was
one of the 15 live scratch wires (it is, at all 11 peak cascades, 2-7 times).

Exactness conditions enforced here (all tape-local, then machine-checked):
  * b's previous write before the CX is a reset (HMR/R) or none -> b was |0>,
    so after `CX a b` the wire holds exactly a;
  * a is not written anywhere in [CX, last substituted use];
  * every use of b in that span is a *read-only* operand of CZ / Z / Z_POW /
    CX(a-control) / CCX(control), and the gate does not already contain a
    (avoids `CZ a a`, `CX a a` degeneracies);
  * the span ends at b's next write or reset.

Two children are built (all substitutions / only the ones at peak wires), then
width-stepped; a child at <= 36 wires gets the exact small-range official check
(x = 1..19,992) and the full 1-pass; < 60,927 is written to /kaggle/working.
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
TMP = Path("/tmp/inv36b")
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
RESET = {"HMR", "R"}
READ_ONLY_KINDS = {"CZ", "Z", "Z_POW", "CX", "CCX"}


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def save():
    (WORK / "summary.json").write_text(json.dumps(S, indent=2, default=str))


def run(cmd, cwd=None, timeout=1800, label=""):
    import os
    t = time.time()
    try:
        p = subprocess.run([str(x) for x in cmd], cwd=str(cwd) if cwd else None,
                           capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        out = (p.stdout or "") + (("\nSTDERR:\n" + p.stderr) if p.stderr else "")
        rc = p.returncode
    except subprocess.TimeoutExpired:
        out, rc = "TIMEOUT\n", -1
    log(f"[{label}] rc={rc} {round(time.time() - t, 1)}s")
    if label:
        S.setdefault("steps", {})[label] = {"rc": rc, "tail": out[-1500:]}
        save()
    return rc, out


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
log(f"base {int(circ.num_qubits)}Q, {len(LINES)} lines; ops = {sum(1 for l in LINES if l and l.split()[0] not in ('APPEND_TO_REGISTER','REGISTER','PUSH_CONDITION','POP_CONDITION'))}")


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
writes = defaultdict(list)
touch = defaultdict(list)
for i, o in enumerate(ops):
    k, w = o["k"], o["w"]
    for q in w:
        touch[q].append(i)
    if k in ("X",):
        writes[w[0]].append(i)
    elif k in ("CX", "CSWAP"):
        writes[w[1]].append(i)
        if k == "CSWAP":
            writes[w[2]].append(i)
    elif k in ("CCX",):
        writes[w[2]].append(i)
    elif k == "SWAP":
        writes[w[0]].append(i)
        writes[w[1]].append(i)
    elif k in RESET:
        writes[w[0]].append(i)

# ------------------------------------------------------------- find copy wires
# candidate: `CX a b` where b's previous write is a reset or absent, b >= 22
cands = []
for i, o in enumerate(ops):
    if o["k"] != "CX":
        continue
    a, b = o["w"]
    if b < 22:
        continue
    prev = writes[b]
    j = bisect.bisect_left(prev, i)
    before = prev[j - 1] if j else None
    clean = before is None or ops[before]["k"] in RESET
    if not clean:
        continue
    # span: uses of b after i until the next write/reset of b
    nxt = prev[j + 1] if j + 1 < len(prev) else None
    uses = [t for t in touch[b] if i < t and (nxt is None or t <= nxt)]
    tail = [t for t in uses if nxt is not None and t == nxt]
    uses = [t for t in uses if nxt is None or t < nxt]
    if not uses:
        continue
    bad = []
    for t in uses:
        g = ops[t]
        if g["k"] not in READ_ONLY_KINDS:
            bad.append((t, "kind " + g["k"]))
            break
        if a in g["w"]:
            bad.append((t, "already contains q%d" % a))
            break
        if g["k"] in ("CX", "CCX") and g["w"][-1] == b:
            bad.append((t, "b is a target of " + g["k"]))
            break
    if bad:
        continue
    # a must not be written between i and the last use
    last = max(uses)
    wa = writes[a]
    j0 = bisect.bisect_right(wa, i)
    j1 = bisect.bisect_left(wa, last)
    if j1 > j0:
        continue
    cands.append({"cx_op": i, "a": a, "b": b, "uses": uses, "last_use": last,
                  "line": o["line"].strip(), "n_uses": len(uses),
                  "use_lines": [ops[t]["line"].strip() for t in uses[:4]]})

log(f"copy wires found: {len(cands)} (wires {sorted({c['b'] for c in cands})})")
S["cands"] = cands
save()

# ------------------------------------------------------------- build a child
def build(subs, out):
    """subs: [(cx_op, a, b, uses)] -> text with b replaced by a at the uses and the CX removed."""
    cx_drop = {s["cx_op"] for s in subs}
    repl = {}
    for s in subs:
        for t in s["uses"]:
            repl.setdefault(t, []).append((s["b"], s["a"]))
    out_lines = []
    for i, o in enumerate(ops):
        if i in cx_drop:
            continue
        line = o["line"]
        if i in repl:
            toks = line.split()
            for (b, a) in repl[i]:
                toks = [("q%d" % a) if tk == ("q%d" % b) else tk for tk in toks]
            line = " ".join(toks)
        out_lines.append(line)
    Path(out).write_text("\n".join(out_lines) + "\n", encoding="ascii")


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
    return (r if r.exists() else x), (tuple(int(v) for v in m.groups()) if m else None), out


def to_kmb(kmx_in, kmb_out):
    run([PY, "-c",
         "import sys; sys.path.insert(0, %r); import invsqrt_fw_rw as R; R.to_kmb(%r, %r)"
         % (str(TOOLS), str(kmx_in), str(kmb_out))], cwd=str(TOOLS), timeout=600, label="tokmb")
    if not Path(kmb_out).exists():
        kmx.Circuit.from_file(str(kmx_in), format="kmx").to_file(str(kmb_out), format="kmb")


def official(path, label, max_x=None, salt="", workers=4):
    cc = kmx.Circuit.from_file(str(path), format="kmb")
    spec = vsi.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1, precision_bits=24)
    if max_x:
        spec = replace(spec, max_x=(max_x // 12) * 12)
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


PEAK_LINES = [(40404, 40421), (40842, 40859), (41287, 41299), (41722, 41743),
              (41752, 41772), (42169, 42185), (42662, 42682), (51433, 51450),
              (51458, 51475), (51950, 51961), (51969, 51980)]
peak_b = set()
ln_to_i = {o["ln"]: i for i, o in enumerate(ops)}
for la, lb in PEAK_LINES:
    for x in range(la, lb + 1):
        i = ln_to_i.get(x)
        if i is not None:
            for q in ops[i]["w"]:
                if q >= 22:
                    peak_b.add(q)
S["peak_wires"] = sorted(peak_b)

def no_dep(seq):
    """drop candidates whose source wire is itself eliminated by another candidate."""
    kept = []
    killed = set()
    for c in seq:
        if c["a"] in killed or c["b"] in killed:
            continue
        kept.append(c)
        killed.add(c["b"])
    return kept


variants = [("all", no_dep(cands)), ("peak", no_dep([c for c in cands if c["b"] in peak_b]))]
made = []
for tag, subs in variants:
    if not subs:
        continue
    ck = TMP / f"child_{tag}.kmx"
    build(subs, ck)
    try:
        ch = kmx.Circuit.from_file(str(ck), format="kmx")
    except Exception as ex:
        log("child build failed", tag, repr(ex))
        continue
    rec = {"tag": tag, "n_subs": len(subs), "wires": sorted({s["b"] for s in subs}),
           "qubits": int(ch.num_qubits)}
    rel, grp, out = width_step(ck, tag)
    rec.update({"width": grp, "tail": out[-260:]})
    made.append(rec)
    S["children"] = made
    save()
    log(f"child[{tag}] {len(subs)} subs wires {rec['wires']}: {grp}")
    if grp and grp[2] <= 36:
        kb = TMP / f"child_{tag}.kmb"
        to_kmb(rel, kb)
        rec["kmb_qubits"] = int(kmx.Circuit.from_file(str(kb), format="kmb").num_qubits)
        small = official(kb, f"{tag}_small", max_x=19992)
        rec["small"] = [small.get("status"), small.get("score")]
        save()
        if str(small.get("status", "")).endswith("PASS"):
            full = official(kb, f"{tag}_full")
            if str(full.get("status", "")).endswith("PASS") and float(full.get("score", 1e18)) < 60927.0:
                shutil.copy(kb, WORK / "invsqrt_36q.kmb")
                S["candidate"] = {"file": "invsqrt_36q.kmb", "score": float(full["score"]),
                                  "sha256": full["sha256"], "tag": tag}
                save()
                log("CANDIDATE SAVED", full["score"])

S["elapsed_s"] = round(time.time() - T0, 1)
save()
log("ALL DONE")

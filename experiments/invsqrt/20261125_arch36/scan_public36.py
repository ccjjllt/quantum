"""invsqrt 20261125_arch36 exp 1 -- hunt for a public <=36-qubit invsqrt circuit and
measure it, before building one from scratch.

Motivation: LB #3/#4 (33.51863 / 33.51568) = 33.21179 * (37/36)^(1/3), i.e. a 36Q
invsqrt at the same C = 1,646.7 exists (score 59,281).  Our own tape is provably
37-wide (interval and value models agree), so the 36Q object is a *different*
arrangement of the same arithmetic.

This kernel scans the newest public circuit atlases for any invsqrt .kmb/.kmx
with <= 36 qubits, prices it (static toffoli, Z_POW classes, expected toffoli),
and runs the official 1-pass verifier on the best one; it saves the .kmb to
/kaggle/working if it beats 60,927.  It also prints the file list of the
generator-source dataset so a 36Q generator, if published, is identified.
"""

import hashlib
import json
import re
import sys
import time
import zipfile
from fractions import Fraction
from pathlib import Path

T0 = time.time()
input_root = Path("/kaggle/input")
WORK = Path("/kaggle/working")
S = {}

verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))
import kickmix as km
import invsqrt.verify_submission_invsqrt as vsi


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def save():
    (WORK / "summary.json").write_text(json.dumps(S, indent=2, default=str))


TOF = {"CCX", "CCZ", "CSWAP"}


def kmx_stats(text):
    wires, texp, static, depth, ops = set(), 0.0, 0, 0, 0
    zcls = {"clifford": 0, "t": 0, "rotation": 0}
    for ln in text.splitlines():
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
    return {"qubits": (max(wires) + 1) if wires else 0, "ops": ops, "toffoli_static": static,
            "toffoli_exp_naive": round(texp, 2), "zpow": zcls}


def one_pass(path, label, salt="", workers=4):
    c = km.Circuit.from_file(str(path), format="kmb")
    spec = vsi.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1, precision_bits=24)
    t = time.time()
    try:
        res = dict(vsi.verify(c, spec, salt=salt, batch_size=12, max_workers=workers))
    except AssertionError as ex:
        res = {"status": "FAIL", "error": str(ex)[:300]}
    except Exception as ex:
        res = {"status": "ERROR", "error": repr(ex)[:300]}
    res["time_s"] = round(time.time() - t, 1)
    res["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    log(f"VERIFY [{label}] {json.dumps(res)[:340]}")
    S[f"verify_{label}"] = res
    save()
    return res


# ------------------------------------------------------------------ scan
hits = []
seen = 0
kmbs = [p for p in input_root.rglob("*.kmb")]
kmxs = [p for p in input_root.rglob("*.kmx")]
log(f"mounted: {len(kmbs)} .kmb, {len(kmxs)} .kmx")
inv = [p for p in kmbs + kmxs if "invsqrt" in p.as_posix().lower()]
log(f"named invsqrt: {len(inv)}")
S["counts"] = {"kmb": len(kmbs), "kmx": len(kmxs), "named_invsqrt": len(inv)}
save()

for p in inv:
    try:
        if p.suffix == ".kmb":
            c = km.Circuit.from_file(str(p), format="kmb")
            st = {"qubits": int(c.num_qubits), "ops": len(c),
                  "toffoli_static": int(c.operation_statistics().num_toffoli_like)}
            nz = int(c.operation_statistics().num_z_pow(min_clifford_hierarchy_level=4))
            st["rot_like"] = nz
            st["source"] = p.as_posix()
            st["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        else:
            m = km.Circuit.from_file(str(p), format="kmx")
            st = {"qubits": int(m.num_qubits), "ops": len(m), "source": p.as_posix(),
                  "toffoli_static": int(m.operation_statistics().num_toffoli_like)}
        seen += 1
        hits.append(st)
    except Exception as ex:
        pass
S["scanned"] = seen
hits.sort(key=lambda h: (h["qubits"], h.get("toffoli_static", 1 << 30)))
S["hits"] = hits[:60]
save()
log(f"scanned {seen}; qubit histogram:",
    {q: sum(1 for h in hits if h["qubits"] == q) for q in sorted({h["qubits"] for h in hits})})
log("best 8:", json.dumps(hits[:8])[:600])

# ------------------------------------------------------------------ price + verify <= 36
cands = []
for h in hits:
    if h["qubits"] <= 36 and h.get("toffoli_static", 0) > 200:
        cands.append(h)
S["candidates36"] = cands[:20]
save()
log(f"{len(cands)} invsqrt hits at <=36 qubits")

best = None
for h in cands[:6]:
    p = Path(h["source"])
    if p.suffix == ".kmx":
        continue
    # quick price: exact expected toffoli + rotations via the official verifier's own
    # accounting is what the 1-pass gives; run it.
    r = one_pass(p, f"cand_{h['qubits']}q_{h['sha256'][:8]}")
    if str(r.get("status", "")).endswith("PASS"):
        sc = float(r["score"])
        h["score"] = sc
        if sc < 60927.0 and (best is None or sc < best[0]):
            best = (sc, p, h)

if best is not None:
    sc, p, h = best
    import shutil
    shutil.copy(p, WORK / "invsqrt_arch36.kmb")
    S["candidate"] = {"score": sc, "source": h["source"], "sha256": h["sha256"],
                      "file": "invsqrt_arch36.kmb"}
    save()
    log("CANDIDATE SAVED", sc)
else:
    S["candidate"] = None

# ------------------------------------------------------------------ generator sources list
gen = next((p for p in input_root.rglob("*generator-line-sources*")), None)
if gen is not None:
    files = sorted(x.relative_to(gen).as_posix() for x in gen.rglob("*") if x.is_file())
    S["generator_sources"] = files[:200]
    save()
    log("generator-source dataset files:", len(files), json.dumps(files[:20])[:400])

S["elapsed_s"] = round(time.time() - T0, 1)
save()
log("ALL DONE")

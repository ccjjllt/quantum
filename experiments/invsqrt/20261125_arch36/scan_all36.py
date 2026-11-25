"""invsqrt 20261125_arch36 exp 2 -- exhaustive <=36Q circuit hunt in the mounted
public atlas, sized from the .kmb header (no full parse), then official check.

exp 1: the newest public atlases carry the whole 37Q family (6b592145, bb676b95,
d2148a7c, 5cc06c84, 52e8d4e6, a6bd372f), the 39Q ThemBones family
(68eb8c13, b4ba2126, 0110f36e) and a `c10/narrow/arithmetic_round2` research tree,
but *no* invsqrt-named 36Q file.  This kernel drops the name filter: it reads the
32-byte .kmb header (version, num_qubits, num_bits, registers), then mmaps only
the ops packet to count static Toffoli-like gates, and reports EVERY circuit with
num_qubits <= 36.  Anything with >= 800 static toffolis at 22 x wires is a
candidate full invsqrt and gets the official 1-pass verifier; a PASS below
60,927 is saved to /kaggle/working.
"""

import hashlib
import json
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()
input_root = Path("/kaggle/input")
WORK = Path("/kaggle/working")
S = {}
sys.path.insert(0, "/kaggle/input")  # placeholder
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


MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")


def header(p):
    try:
        with open(p, "rb") as f:
            b = f.read(32)
        if len(b) < 32 or b[:16] != MAGIC:
            return None
        ver, nq, nb, nr = struct.unpack("<4I", b[16:32])
        return {"version": ver, "qubits": nq, "bits": nb, "registers": nr}
    except Exception:
        return None


def toffoli_count(p):
    """static Toffoli-like count from the raw .kmb packets (ptype 1 = ops, u8)."""
    try:
        data = Path(p).read_bytes()
        n = len(data)
        pos = 104
        ops = None
        while pos + 16 <= n:
            ptype, plen = struct.unpack("<2Q", data[pos:pos + 16])
            pos += 16
            if ptype == 1:
                ops = np.frombuffer(data, dtype=np.uint8, count=plen, offset=pos)
                break
            pos += plen
        if ops is None:
            return -1
        return int((((ops & 0x7C) == 0x30)).sum())
    except Exception:
        return -1


# ------------------------------------------------------------------ scan all .kmb
kmbs = [p for p in input_root.rglob("*.kmb")]
log(f"{len(kmbs)} .kmb files")
rows = []
for p in kmbs:
    h = header(p)
    if h is None:
        continue
    rows.append({"path": p.as_posix(), "size": p.stat().st_size, **h})
S["kmb_total"] = len(rows)
le36 = [r for r in rows if r["qubits"] <= 36]
S["q_hist"] = {q: sum(1 for r in rows if r["qubits"] == q) for q in
               sorted({r["qubits"] for r in rows})}
log("qubit histogram:", S["q_hist"])
log(f"<=36Q files: {len(le36)}")

for r in le36:
    r["toffoli_static"] = toffoli_count(r["path"])
le36.sort(key=lambda r: -r.get("toffoli_static", -1))
S["le36"] = [{k: v for k, v in r.items()} for r in le36[:80]]
save()
log("largest <=36Q circuits:", [(r["qubits"], r.get("toffoli_static"), r["path"][-70:])
                                for r in le36[:10]])

# ------------------------------------------------------------------ .kmx scan
inv = []
for p in input_root.rglob("*.kmx"):
    try:
        txt = p.read_text(errors="ignore")
        mx = 0
        for m in re.finditer(r"\bq(\d+)\b", txt):
            v = int(m.group(1))
            if v > mx:
                mx = v
        q = mx + 1
        if q <= 36:
            tof = sum(1 for ln in txt.splitlines() if ln[:4] in ("CCX ", "CCZ ", "CSWA"))
            inv.append({"path": p.as_posix(), "qubits": q, "toffoli_static": tof})
    except Exception:
        pass
inv.sort(key=lambda r: -r["toffoli_static"])
S["kmx_le36"] = inv[:40]
save()
log("kmx <=36Q:", [(r["qubits"], r["toffoli_static"], r["path"][-70:]) for r in inv[:8]])

# ------------------------------------------------------------------ atlas index
idx = []
for p in input_root.rglob("*"):
    n = p.name.lower()
    if p.is_file() and (n in ("readme.md", "manifest.json", "index.json", "catalog.json",
                              "catalogue.json", "circuits.csv", "manifest.csv")) and p.stat().st_size < 4_000_000:
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        if "invsqrt" in txt.lower():
            hits = [l for l in txt.splitlines() if "invsqrt" in l.lower()][:20]
            idx.append({"path": p.as_posix(), "hits": hits})
S["indexes"] = idx[:10]
save()
log("indexes mentioning invsqrt:", [i["path"][-60:] for i in idx[:5]])

# ------------------------------------------------------------------ official check
def one_pass(path, label, workers=4):
    c = km.Circuit.from_file(str(path), format="kmb")
    spec = vsi.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1, precision_bits=24)
    t = time.time()
    try:
        res = dict(vsi.verify(c, spec, salt="", batch_size=12, max_workers=workers))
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


best = None
tested = 0
for r in le36:
    if r.get("toffoli_static", 0) < 800:
        continue
    if r["bits"] < 1000:               # a full invsqrt has ~78k classical bits
        continue
    tested += 1
    res = one_pass(r["path"], f"q{r['qubits']}_{Path(r['path']).stem[:10]}")
    if str(res.get("status", "")).endswith("PASS"):
        sc = float(res["score"])
        r["score"] = sc
        if sc < 60927.0 and (best is None or sc < best[0]):
            best = (sc, r)
    if tested >= 8:
        break
S["tested"] = tested
save()

if best is not None:
    import shutil
    sc, r = best
    shutil.copy(r["path"], WORK / "invsqrt_arch36.kmb")
    S["candidate"] = {"score": sc, "path": r["path"], "qubits": r["qubits"],
                      "file": "invsqrt_arch36.kmb"}
    log("CANDIDATE SAVED", sc, r["path"])
else:
    S["candidate"] = None

S["elapsed_s"] = round(time.time() - T0, 1)
save()
log("ALL DONE")

"""Turn 2B step 5 — idle-wire windows in each 890Q reverse stage.

A wire is "idle" in a stage if the stage neither reads nor writes it.  Idle wires are the
only scratch a re-synthesised stage can borrow (their parked value must be restored before
the next stage that reads it).  Counts the idle set per reverse stage and the first/last
touch of each wire, for all 50 work wires.
"""
from __future__ import annotations

import collections
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

T0 = time.time()
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/i890")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
STAGES = ["unfinish", "unouter", "unsynthesis", "unextract"]


def log(m):
    print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)


def main():
    pack = next(iter(INPUT.rglob("submission_final.pack")))
    with zipfile.ZipFile(pack) as z:
        m = next(x for x in z.namelist() if x.endswith("dqi.kmb"))
        dst = TMP / "q890.kmb"
        with z.open(m) as s, dst.open("wb") as d:
            shutil.copyfileobj(s, d, 1 << 22)
    ver = next(iter(INPUT.rglob("verify_submission_dqi.py")))
    sys.path.insert(0, str(ver.parents[2] / "kickmix"))
    import kickmix as km
    c = km.Circuit.from_file(str(dst), format="kmb")
    src = TMP / "q890.kmx"
    c.to_file(str(src), format="kmx")
    log(f"kmx {src.stat().st_size/1e6:.0f}MB")
    del c

    work = set(range(840, 890))
    stats = {w: {s: {"r": 0, "w": 0, "c": 0, "first": None, "last": None}
                 for s in STAGES} for w in work}
    stack = []
    stage = "no_tag"
    op = 0
    for line in src.open("r", errors="replace"):
        s = line.strip()
        if not s or s.startswith(("APPEND_TO_REGISTER ", "REGISTER ", "SEMANTIC", "ANNOTATION")):
            continue
        if s.startswith("INFO_TAG "):
            try:
                tag = s.split('"', 2)[1]
            except IndexError:
                continue
            if tag.startswith("@enter:"):
                stack.append(tag[7:])
            elif tag.startswith("@exit:") and stack:
                stack.pop()
            stage = stack[0] if stack else "no_tag"
            continue
        p = s.split()
        o = p[0]
        if o in ("PUSH_CONDITION", "POP_CONDITION"):
            op += 1
            continue
        qs = [int(x[1:]) for x in p[1:] if x[0] == "q" and x[1:].isdigit()]
        if o == "CCX" and len(qs) >= 3:
            read, write = qs[:2], [qs[2]]
        elif o == "CX" and len(qs) >= 2:
            read, write = [qs[0]], [qs[1]]
        elif o == "SWAP" and len(qs) >= 2:
            read, write = qs[:2], qs[:2]
        elif o == "X" and qs:
            read, write = [], [qs[0]]
        elif o in ("CZ", "CCZ", "Z", "NEG"):
            read, write = qs, []
        elif o in ("R", "HMR"):
            read, write = [], []
            for q in qs:
                if q in work and stage in STAGES:
                    d = stats[q][stage]
                    d["c"] += 1
                    if d["first"] is None:
                        d["first"] = op
                    d["last"] = op
            op += 1
            continue
        else:
            read, write = qs, []
        if stage in STAGES:
            for q in read:
                if q in work:
                    d = stats[q][stage]
                    d["r"] += 1
                    if d["first"] is None:
                        d["first"] = op
                    d["last"] = op
            for q in write:
                if q in work:
                    d = stats[q][stage]
                    d["w"] += 1
                    if d["first"] is None:
                        d["first"] = op
                    d["last"] = op
        op += 1

    out = {"stages": STAGES, "work": sorted(work),
           "stats": {str(w): stats[w] for w in sorted(work)}}
    for s in STAGES:
        idle = [w for w in sorted(work) if stats[w][s]["r"] == 0 and stats[w][s]["w"] == 0 and stats[w][s]["c"] == 0]
        out.setdefault("idle", {})[s] = idle
        print(s, "idle", len(idle), idle, flush=True)
    (OUT / "idle890.json").write_text(json.dumps(out, indent=1))
    log("done")


if __name__ == "__main__":
    main()

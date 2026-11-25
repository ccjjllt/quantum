"""Turn 2B step 4 — wire timeline through the 890Q scan, for the 13 wires that are |0>
at the reverse entry.

Question: can a value needed by `unfinish` be checkpointed in one of the 13 clean wires
instead of recomputed?  A wire is usable only if it is not touched during the Chien scan
(the stage between `finish` and `unfinish`).  This pass records, per work wire:
  * last event before @enter:unfinish (stage, kind, op index),
  * scan read / write / clear counts and first/last touch,
  * unfinish read / write / clear counts.
Static only.
"""
from __future__ import annotations

import collections
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

T0 = time.time()
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/t890")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
CLEAN13 = [841, 844, 856, 864, 871, 872, 876, 877, 879, 881, 883, 885, 886]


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
    # per wire: stage stats
    stats = {w: {"scan_read": 0, "scan_write": 0, "scan_clear": 0,
                 "scan_first": None, "scan_last": None,
                 "pre_unfinish": None, "unfinish_read": 0, "unfinish_write": 0,
                 "unfinish_clear": 0, "unfinish_first_write": None} for w in work}
    stack = []
    stage = "no_tag"
    op_idx = 0
    freeze = False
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
                if tag[7:] == "unfinish":
                    freeze = True
            elif tag.startswith("@exit:") and stack:
                stack.pop()
            stage = stack[0] if stack else "no_tag"
            continue
        p = s.split()
        o = p[0]
        if o in ("PUSH_CONDITION", "POP_CONDITION"):
            op_idx += 1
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
                if q in work:
                    if stage == "scan":
                        stats[q]["scan_clear"] += 1
                    elif stage == "unfinish":
                        stats[q]["unfinish_clear"] += 1
                    if not freeze:
                        stats[q]["pre_unfinish"] = {"op": op_idx, "stage": stage, "kind": "clear"}
            op_idx += 1
            continue
        else:
            read, write = qs, []
        for q in read:
            if q in work:
                if stage == "scan":
                    stats[q]["scan_read"] += 1
                    if stats[q]["scan_first"] is None:
                        stats[q]["scan_first"] = op_idx
                    stats[q]["scan_last"] = op_idx
                elif stage == "unfinish":
                    stats[q]["unfinish_read"] += 1
        for q in write:
            if q in work:
                if stage == "scan":
                    stats[q]["scan_write"] += 1
                    if stats[q]["scan_first"] is None:
                        stats[q]["scan_first"] = op_idx
                    stats[q]["scan_last"] = op_idx
                elif stage == "unfinish":
                    stats[q]["unfinish_write"] += 1
                    if stats[q]["unfinish_first_write"] is None:
                        stats[q]["unfinish_first_write"] = op_idx
                if not freeze:
                    stats[q]["pre_unfinish"] = {"op": op_idx, "stage": stage, "kind": "write"}
        op_idx += 1
    out = {"clean13": CLEAN13, "work": sorted(work),
           "stats": {str(w): stats[w] for w in sorted(work)}}
    (OUT / "timeline890.json").write_text(json.dumps(out, indent=1))
    for w in CLEAN13:
        print(w, stats[w], flush=True)
    log("done")


if __name__ == "__main__":
    main()

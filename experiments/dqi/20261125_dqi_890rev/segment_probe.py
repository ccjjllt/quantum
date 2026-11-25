"""Segment analysis of the 890Q reverse: which coherent CCX uncomputes could be released
by measurement instead of replayed?

The global last-touch rule is too strict: the 50 work wires are reused in thousands of
segments, and each segment's uncompute is a release point.  For every reverse CCX on a
work wire we look at the NEXT operation that touches that wire:

    reset        R or HMR      -> the wire is explicitly cleared: the CCX ended a segment
    ccx_target   CCX ... t     -> the wire is recomputed from a clean state: segment end
    x_target     X t           -> fresh write
    use          anything else -> the value is still live: NOT a release point
    tape_end     no later touch

Counts are split by matched (signature appears in the ungated forward CCX multiset) and
by whether the CCX is inside a classical condition.  Also reports, for the HMRs that the
generator already emits in the reverse, how often the preceding touch was a matched CCX
(this calibrates the idiom).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

T0 = time.time()
OUT = Path("/kaggle/working/segment")
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/seg890")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
SKIP = ("APPEND_TO_REGISTER ", "REGISTER ", "SEMANTIC", "ANNOTATION")
FWD = ("extract", "synthesis", "outer", "finish", "scan")
REV = ("unfinish", "unouter", "unsynthesis", "unextract")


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
    log(f"kmx {src.stat().st_size/1e6:.0f} MB Q={c.num_qubits} T={c.operation_statistics().num_toffoli_like}")
    del c

    fwd = Counter()
    pending = {}          # t -> dict(pos,a,b,stage,gated,sig)
    last = {}             # t -> kind of the previous touch ("ccx"|"other")
    last_was_ccx = {}     # t -> sig if previous touch was a CCX
    stats = Counter()
    hmr_cal = Counter()
    per_stage = Counter()
    stack, gated, op_idx = [], False, 0
    with src.open("r", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith(SKIP):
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
                continue
            parts = s.split()
            op = parts[0]
            if op == "PUSH_CONDITION":
                gated = True
                op_idx += 1
                continue
            if op == "POP_CONDITION":
                gated = False
                op_idx += 1
                continue
            qs = [int(x[1:]) for x in parts[1:] if x.startswith("q") and x[1:].isdigit()]
            stage = stack[0] if stack else "no_tag"
            touched = set(qs)
            # finalize any pending reverse CCX on a wire this op touches
            for q in touched:
                p = pending.pop(q, None)
                if p is None:
                    continue
                if op in ("R", "HMR"):
                    kind = "reset"
                elif op == "CCX":
                    kind = "ccx_target" if q == qs[-1] else "use"
                elif op == "X" and q == qs[0]:
                    kind = "x_target"
                else:
                    kind = "use"
                key = (p["stage"], "matched" if p["matched"] else "unmatched", p["gated"], kind)
                stats[key] += 1
                per_stage[p["stage"]] += 1
            # calibration: HMR whose previous touch was a matched CCX
            if op == "HMR" and qs:
                q = qs[0]
                if last.get(q) == "ccx":
                    hmr_cal["after_ccx"] += 1
                    if last_was_ccx.get(q, (None,))[0] == "matched":
                        hmr_cal["after_matched_ccx"] += 1
                elif last.get(q) == "other":
                    hmr_cal["after_other"] += 1
                else:
                    hmr_cal["after_none"] += 1
                last[q] = "other"
                last_was_ccx.pop(q, None)
                op_idx += 1
                continue
            if op == "CCX" and len(qs) >= 3:
                a, b, t = qs[0], qs[1], qs[2]
                sig = (min(a, b), max(a, b), t)
                if stage in FWD and not gated:
                    fwd[sig] += 1
                    last[t] = "ccx"
                    last_was_ccx[t] = ("fwd",)
                elif stage in REV:
                    matched = sig in fwd
                    if t >= 840 and not gated:
                        pending[t] = {"pos": op_idx, "a": a, "b": b, "t": t,
                                      "stage": stage, "gated": gated, "matched": matched}
                    last[t] = "ccx"
                    last_was_ccx[t] = ("matched",) if matched else ("unmatched",)
                else:
                    for q in touched:
                        last[q] = "other"
                        last_was_ccx.pop(q, None)
            else:
                for q in touched:
                    last[q] = "other"
                    last_was_ccx.pop(q, None)
            op_idx += 1
    for q, p in pending.items():
        key = (p["stage"], "matched" if p["matched"] else "unmatched", p["gated"], "tape_end")
        stats[key] += 1
        per_stage[p["stage"]] += 1

    out = {"fwd_ungated_ccx": sum(fwd.values()), "ops": op_idx,
           "stats": {"|".join(str(x) for x in k): v
                     for k, v in sorted(stats.items(), key=lambda kv: -kv[1])},
           "per_stage_total": dict(per_stage), "hmr_calibration": dict(hmr_cal)}
    (OUT / "segment.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()

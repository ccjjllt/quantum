"""Static 'free drop' scan on a KMX tape (no simulation).

A wire w can be dropped at op i for free and its value restored to |0> with
`HMR w b` if every later use of w before its next reset is a *diagonal* gate
(Z w, CZ w r) at top level: those are repayable as `NEG if b` / `Z r if b`
(free gates).  No CX/CCX/SWAP/CSWAP/Z_POW may touch w in that span.

This file reports, for the peak-width spans of 6b592145, how many live scratch
wires are droppable that way, and how much of the peak a single drop covers.
"""

import json
import sys
from collections import defaultdict

RESET = {"HMR", "R"}
PHASE1 = {"Z"}           # phase on the wire itself -> NEG if b
PHASE2 = {"CZ"}          # two-qubit diagonal -> Z partner if b
VALUE = {"X", "CX", "CCX", "SWAP", "CSWAP", "Z_POW"}


def parse(path):
    ops = []
    depth = 0
    for line in open(path):
        t = line.split()
        if not t:
            continue
        k = t[0]
        if k in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        ws = []
        for tok in t[1:]:
            if len(tok) > 1 and tok[0] == "q" and tok[1:].isdigit():
                ws.append(int(tok[1:]))
            else:
                break
        cond = ("if" in t[1:]) or depth > 0
        if k == "PUSH_CONDITION":
            depth += 1
            continue
        if k == "POP_CONDITION":
            depth -= 1
            continue
        ops.append({"k": k, "w": ws, "cond": cond, "line": line.rstrip()})
    return ops


def main(path, spans, nq=37, nx=22):
    ops = parse(path)
    n = len(ops)
    touch = defaultdict(list)          # wire -> [op index]
    for i, o in enumerate(ops):
        for w in o["w"]:
            touch[w].append(i)

    # next reset at or after i for wire w
    nxt_reset = {}
    for w, lst in touch.items():
        for idx, i in enumerate(lst):
            if ops[i]["k"] in RESET:
                nxt_reset[i] = None
                continue
            # find next reset index in the list
            r = None
            for j in lst[idx + 1:]:
                if ops[j]["k"] in RESET:
                    r = j
                    break
            nxt_reset[i] = r

    # for each (wire, its touch index) precompute: is the rest of the busy segment diagonal-only?
    diag_after = {}
    for w, lst in touch.items():
        ok = True
        for idx in range(len(lst) - 1, -1, -1):
            i = lst[idx]
            o = ops[i]
            k = o["k"]
            if k in RESET:
                ok = True
                diag_after[(w, i)] = None
                continue
            # diag_after[(w,i)] = whether all touches strictly after i (until reset) are PHASE
            diag_after[(w, i)] = (ok, o["cond"])
            if k in PHASE1 or k in PHASE2:
                ok = ok and (not o["cond"])
            elif k in VALUE:
                ok = False
            else:
                ok = ok  # unknown kind: leave as is
        # fix: recompute properly with forward pass
    # simpler forward recompute
    diag_after = {}
    for w, lst in touch.items():
        seg = []
        ok = None
        for idx in range(len(lst) - 1, -1, -1):
            i = lst[idx]
            o = ops[i]
            if o["k"] in RESET:
                ok = True
                diag_after[(w, i)] = True
                continue
            diag_after[(w, i)] = bool(ok)
            if o["k"] in PHASE1 or o["k"] in PHASE2:
                ok = (ok is not False) and (not o["cond"])
            elif o["k"] in VALUE:
                ok = False
            # else: unknown / neutral, keep

    # interval liveness per wire segment
    live_at = [[] for _ in range(n)]
    for w, lst in touch.items():
        seg_start = None
        prev = None
        for i in lst:
            if seg_start is None:
                seg_start = i
            prev = i
            if ops[i]["k"] in RESET:
                for j in range(seg_start, i + 1):
                    live_at[j].append(w)
                seg_start = None
        if seg_start is not None:
            for j in range(seg_start, prev + 1):
                live_at[j].append(w)

    widths = [len(live_at[i]) for i in range(n)]
    print("max width", max(widths))
    res = []
    for (a, b) in spans:
        best = None
        for i in range(a, min(b + 1, n)):
            live = [w for w in live_at[i] if w >= nx]        # scratch only
            drop = [w for w in live if diag_after.get((w, i))]
            # coverage: how far does dropping w keep the width below the peak?
            if drop and (best is None or len(drop) > best[1]):
                best = (i, len(drop), [(w, touch[w][0]) for w in drop][:4])
        if best:
            # measure coverage of one drop: ops from best[0] until the wire's next reset where width stays 1 lower
            i0, nd, ex = best
            w = ex[0][0]
            res.append({"span": [a, b], "ops": b - a + 1, "peak_i": i0, "n_droppable": nd,
                        "example": ex, "width_at_peak": widths[i0]})
        else:
            res.append({"span": [a, b], "ops": b - a + 1, "n_droppable": 0})
    print(json.dumps(res, indent=1)[:3000])
    print("spans with >=1 droppable scratch wire at some peak op:",
          sum(1 for r in res if r["n_droppable"] > 0), "/", len(res))


if __name__ == "__main__":
    path = sys.argv[1]
    prof = json.load(open(sys.argv[2]))
    spans = [tuple(s) for s in prof["peak_spans"]]
    spans = spans[:20]
    main(path, spans)

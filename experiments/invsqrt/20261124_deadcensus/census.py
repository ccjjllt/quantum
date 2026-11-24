"""Static dead-Toffoli census on a KMX tape (no simulation).

Two exact, zero-risk deletion classes are enumerated:

1. ``pair``: two identical toffoli-like gates with the same wires and the same
   classical control context, whose target wire is touched by nothing in
   between (and no PUSH/POP boundary between).  ``U U = I`` on the target when
   the target is not read in between, so removing both is exact.
2. ``single``: a toffoli-like gate whose target wire is provably zero by the
   local tape state, i.e. the gate is a no-op.  Only the trivially decidable
   part is checked here (target last written by ``CCX x x t``-style
   self-controlled patterns is not attempted; this class is reported as 0).

Usage: python census.py circuit.kmx [--json out.json]
"""

import json
import sys
from collections import Counter

TOFFOLI = {"CCX", "CCZ", "CSWAP"}

# wires touched by a gate (quantum only)
def parse(path):
    ops = []
    for lineno, line in enumerate(open(path), 1):
        t = line.split()
        if not t:
            continue
        kind = t[0]
        wires = []
        for tok in t[1:]:
            if tok.startswith("q") and tok[1:].isdigit():
                wires.append(int(tok[1:]))
            else:
                break
        bits = [tok for tok in t if tok.startswith("b") and tok[1:].isdigit()]
        ops.append({
            "line": lineno,
            "kind": kind,
            "wires": wires,
            "bits": bits,
            "text": line.rstrip("\n"),
        })
    return ops


def census(ops):
    # target wire of a toffoli-like gate (last wire for CCX/CSWAP, CCZ has 2)
    def target(op):
        if op["kind"] in ("CCX", "CSWAP"):
            return op["wires"][2] if len(op["wires"]) >= 3 else None
        if op["kind"] == "CCZ":
            return op["wires"][-1] if op["wires"] else None
        return None

    # condition context: PUSH/POP depth string
    depth = 0
    for op in ops:
        if op["kind"] == "PUSH_CONDITION":
            op["ctx"] = depth
            depth += 1
        elif op["kind"] == "POP_CONDITION":
            depth -= 1
            op["ctx"] = depth
        else:
            op["ctx"] = depth

    tof = [i for i, op in enumerate(ops) if op["kind"] in TOFFOLI]
    print(f"ops={len(ops)} toffoli_like={len(tof)}")

    # index positions of every gate by wire for fast interval checks
    by_wire = {}
    for i, op in enumerate(ops):
        for w in op["wires"]:
            by_wire.setdefault(w, []).append(i)

    pairs = []
    used = set()
    for i in tof:
        if i in used:
            continue
        a = ops[i]
        tgt = target(a)
        if tgt is None:
            continue
        # Conservative sufficient condition: none of the gate's wires is touched
        # between the two copies (so both copies act on the same value and the
        # second one undoes the first), same control context, no PUSH/POP between.
        gate_wires = set(a["wires"])
        j = i + 1
        partner = None
        while j < len(ops):
            b = ops[j]
            if b["kind"] in ("PUSH_CONDITION", "POP_CONDITION"):
                break
            if b["kind"] == a["kind"] and b["wires"] == a["wires"] and b["bits"] == a["bits"]:
                partner = j
                break
            if gate_wires & set(b["wires"]):
                break
            j += 1
        if partner is not None:
            pairs.append((i, partner))
            used.add(i)
            used.add(partner)

    # single never-needed gate is not decidable statically; report class
    out = {
        "ops": len(ops),
        "toffoli_like": len(tof),
        "pair_count": len(pairs),
        "pairs": [
            {
                "kind": ops[i]["kind"],
                "wires": ops[i]["wires"],
                "line_a": ops[i]["line"],
                "line_b": ops[j]["line"],
                "span_ops": j - i,
                "ctx": ops[i]["ctx"],
            }
            for i, j in pairs
        ],
    }
    # also: distribution of toffoli-like by condition context depth
    out["toffoli_by_ctx"] = dict(Counter(ops[i]["ctx"] for i in tof))
    out["toffoli_by_kind"] = dict(Counter(ops[i]["kind"] for i in tof))
    return out


if __name__ == "__main__":
    path = sys.argv[1]
    res = census(parse(path))
    text = json.dumps(res, indent=2)
    print(text[:4000])
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        open(out, "w").write(text + "\n")
        print("wrote", out)

"""Static definite-value (constant) propagation on a KMX tape.

Conservative analysis: a wire's computational-basis value is tracked as
0, 1 or UNKNOWN, starting from the x register = UNKNOWN (it depends on x) and
scratch = 0 (the contract guarantees |0...0>).  HMR / R reset a wire to 0.
Any gate with conditioning (``if b`` or inside PUSH_CONDITION) writes UNKNOWN.

If a toffoli-like gate's controls are all definite, the gate is a no-op
(control 0) or a 2-qubit gate (control 1) -> exact, free Toffoli savings.
"""

import json
import sys

TOFFOLI = {"CCX", "CCZ", "CSWAP"}
UNKNOWN = -1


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
        has_cond = "if" in t or kind in ("PUSH_CONDITION", "POP_CONDITION")
        ops.append({"line": lineno, "kind": kind, "wires": wires, "cond": has_cond,
                    "text": line.rstrip("\n")})
    return ops


def main(path, nq=37):
    ops = parse(path)
    val = [UNKNOWN if i < 22 else 0 for i in range(nq)]
    findings = {"delete": [], "downgrade": [], "cond_writes_unknown": 0}
    depth = 0
    for op in ops:
        k, w = op["kind"], op["wires"]
        inside = depth > 0
        cond = op["cond"] or inside
        if k == "PUSH_CONDITION":
            depth += 1
            continue
        if k == "POP_CONDITION":
            depth = max(0, depth - 1)
            continue
        if not w:
            continue
        if k == "X":
            if cond:
                val[w[0]] = UNKNOWN
            elif val[w[0]] != UNKNOWN:
                val[w[0]] ^= 1
            else:
                val[w[0]] = UNKNOWN
            continue
        if k == "CX":
            a, b = w
            if cond:
                val[b] = UNKNOWN
            elif val[a] == UNKNOWN:
                val[b] = UNKNOWN
            elif val[a] == 1:
                val[b] = UNKNOWN if val[b] == UNKNOWN else val[b] ^ 1
            continue
        if k == "SWAP":
            a, b = w
            if cond:
                val[a] = val[b] = UNKNOWN
            else:
                val[a], val[b] = val[b], val[a]
            continue
        if k == "CCX":
            a, b, c = w
            if cond:
                val[c] = UNKNOWN
            elif val[a] == 0 or val[b] == 0:
                findings["delete"].append({"kind": k, "wires": w, "line": op["line"],
                                           "reason": "control=0", "text": op["text"]})
            elif val[a] == 1 or val[b] == 1:
                findings["downgrade"].append({"kind": k, "wires": w, "line": op["line"],
                                              "reason": "control=1 -> CX", "text": op["text"]})
            val[c] = UNKNOWN
            continue
        if k == "CCZ":
            a, b, c = w[:3] if len(w) >= 3 else (w + [None])[:3]
            if cond:
                continue
            if a is None:
                continue
            if val[a] == 0 or val[b] == 0:
                findings["delete"].append({"kind": k, "wires": w, "line": op["line"],
                                           "reason": "control=0", "text": op["text"]})
            elif val[a] == 1 or val[b] == 1:
                findings["downgrade"].append({"kind": k, "wires": w, "line": op["line"],
                                              "reason": "control=1 -> CZ", "text": op["text"]})
            continue
        if k == "CSWAP":
            a, b, c = w
            if cond:
                val[b] = val[c] = UNKNOWN
                continue
            if val[a] == 0:
                findings["delete"].append({"kind": k, "wires": w, "line": op["line"],
                                           "reason": "control=0", "text": op["text"]})
            elif val[a] == 1:
                findings["downgrade"].append({"kind": k, "wires": w, "line": op["line"],
                                              "reason": "control=1 -> SWAP", "text": op["text"]})
            val[b] = val[c] = UNKNOWN
            continue
        if k in ("HMR", "R"):
            val[w[0]] = 0
            continue
        if k == "Z_POW":
            continue
        # target-writing diagonals / unknown ops
        if k in ("CZ", "Z"):
            continue
        if k in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT", "NEG", "REGISTER", "APPEND_TO_REGISTER"):
            continue
        # anything else (unknown op): poison its wires
        for q in w:
            val[q] = UNKNOWN
    out = {
        "nq": nq,
        "delete": findings["delete"],
        "downgrade": findings["downgrade"],
        "counts": {"delete": len(findings["delete"]), "downgrade": len(findings["downgrade"])},
    }
    print(json.dumps(out, indent=2)[:6000])
    return out


if __name__ == "__main__":
    res = main(sys.argv[1])
    if "--json" in sys.argv:
        open(sys.argv[sys.argv.index("--json") + 1], "w").write(json.dumps(res, indent=2) + "\n")

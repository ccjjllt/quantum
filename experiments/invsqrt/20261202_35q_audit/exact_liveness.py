"""Exact simultaneous register liveness in the 140-leaf, m615625-based KMX.

For a fixed HMR tape a wire is live at a cut iff it takes both values on
legal basis inputs. The cut width is the maximum simultaneous live count
over tapes. Each HMR has an independent variable, labelled by its physical
ported KMX PC. Diagonal gates preserve the computational data. JSON records
use exact zero-based, half-open ported-PC intervals, before each instruction.
"""
import argparse
from bisect import bisect_right
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

from audit import CUTS, NAMES, rebase
from inverse_rows import proof

LAST_INPUT = 3133452
DATA_OPS = {"PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT", "BIT_STORE0", "HMR",
            "X", "CX", "CCX", "CSWAP", "SWAP"}
PASSIVE = {"REGISTER", "APPEND_TO_REGISTER", "Z", "CZ", "CCZ", "Z_POW", "NEG"}


class Diagram:
    """Reduced ordered decision diagram, with integer basis-bitplane leaves."""

    def __init__(self, mask):
        self.nodes = []
        self.lookup = {}
        self.operations = {}
        self.zero = self.leaf(0)
        self.one = self.leaf(mask)

    def intern(self, key):
        existing = self.lookup.get(key)
        if existing is None:
            existing = len(self.nodes)
            self.lookup[key] = existing
            self.nodes.append(key)
        return existing

    def leaf(self, value):
        return self.intern((-1, value, value))

    def branch(self, var, low, high):
        return low if low == high else self.intern((var, low, high))

    def apply(self, op, a, b):
        if a > b:
            a, b = b, a
        if a == self.zero:
            return self.zero if op == "&" else b
        if a == b:
            return self.zero if op == "^" else a
        if a == self.one:
            if op == "&":
                return b
            if op == "|":
                return self.one
        key = op, a, b
        found = self.operations.get(key)
        if found is not None:
            return found
        j, x, y = self.nodes[a]
        k, s, t = self.nodes[b]
        var = max(j, k)
        if var < 0:
            value = (x & s) if op == "&" else (x | s) if op == "|" else (x ^ s)
            result = self.leaf(value)
        else:
            if j < var:
                x = y = a
            if k < var:
                s = t = b
            result = self.branch(var, self.apply(op, x, s), self.apply(op, y, t))
        self.operations[key] = result
        return result


def instructions(rows):
    active = []
    versions = list(range(36))
    next_version = 36
    for pc, line in enumerate(rows):
        body, _, when = line.partition(" if ")
        op, *args = body.split()
        if op in PASSIVE:
            continue
        assert op in DATA_OPS
        a = tuple(int(x[1:]) for x in args)
        guard = int(when[1:]) if when else None
        if op in {"X", "CX", "CCX"}:
            targets = a[-1:]
        elif op in {"SWAP", "CSWAP"}:
            targets = a[-2:]
        elif op == "HMR":
            targets = a[:1]
        else:
            targets = ()
        new = []
        for wire in targets:
            versions[wire] = next_version
            new.append((wire, next_version))
            next_version += 1
        active.append((pc, op, a, guard, new))
    return active, next_version


def collect_chunk(code, inputs, mask, truth, exists0, exists1):
    local = Diagram(mask)
    z, one = local.zero, local.one
    def mul(a, b):
        return local.apply("&", a, b)
    def xor(a, b):
        return local.apply("^", a, b)
    memo = {}
    def project(node):
        # Each truth-valued result states whether some input in THIS chunk
        # can yield a zero (or one) on exactly the same fixed global tape.
        if node in memo:
            return memo[node]
        var, a, b = local.nodes[node]
        if var < 0:
            pair = (int(a != mask), int(a != 0))
        else:
            a0, a1 = project(a)
            b0, b1 = project(b)
            pair = truth.branch(var, a0, b0), truth.branch(var, a1, b1)
        memo[node] = pair
        return pair
    def save(v, node):
        if exists0[v] == exists1[v] == truth.one:
            return
        val0, val1 = project(node)
        exists0[v] = truth.apply("|", exists0[v], val0)
        exists1[v] = truth.apply("|", exists1[v], val1)

    q = [local.leaf(v & mask) for v in inputs] + [z]*14
    bits = {}
    stack = [one]
    for i, x in enumerate(q):
        save(i, x)
    for pc, op, a, guard, outputs in code:
        on = stack[-1] if guard is None else mul(stack[-1], bits.get(guard, z))
        if op == "PUSH_CONDITION":
            stack.append(on)
        elif op == "POP_CONDITION":
            stack.pop()
        elif op == "BIT_INVERT":
            bits[a[0]] = xor(bits.get(a[0], z), on)
        elif op == "BIT_STORE0":
            bits[a[0]] = mul(bits.get(a[0], z), xor(one, on))
        elif op == "HMR":
            target, h = a
            off = xor(one, on)
            bits[h] = xor(mul(on, local.branch(pc, z, one)), mul(off, bits.get(h, z)))
            q[target] = mul(off, q[target])
        elif op in {"X", "CX", "CCX"}:
            for w in a[:-1]:
                on = mul(on, q[w])
            q[a[-1]] = xor(q[a[-1]], on)
        elif op in {"SWAP", "CSWAP"}:
            u, v = a[-2:]
            if op == "CSWAP":
                on = mul(on, q[a[0]])
            change = mul(on, xor(q[u], q[v]))
            q[u], q[v] = xor(q[u], change), xor(q[v], change)
        for w, version in outputs:
            save(version, q[w])
    assert stack == [one]


def largest_count(truth):
    @cache
    def maximize(forms):
        fixed = forms.count(truth.one)
        active = [f for f in forms if f not in (truth.zero, truth.one)]
        if not active:
            return fixed
        top = max(truth.nodes[f][0] for f in active)
        branches = [[], []]
        for f in active:
            var, a, b = truth.nodes[f]
            branches[0].append(a if var == top else f)
            branches[1].append(b if var == top else f)
        return fixed + max(maximize(tuple(sorted(branch))) for branch in branches)
    return maximize


def runs(values):
    result = []
    i = 0
    for value, group in groupby(values):
        n = sum(1 for _ in group)
        result.append([i, i+n, value])
        i += n
    return result


def mapped_runs(parent):
    # Each ported PC t in [a,b) maps to original p+(t-a)*step. Edits
    # inserted at one parent PC can contain several differing live cuts.
    intervals = []
    i = 0
    while i < len(parent):
        step = parent[i+1]-parent[i] if i+1<len(parent) else 0
        end = i+1
        if step in (0, 1):
            while end < len(parent) and parent[end]-parent[end-1] == step:
                end += 1
        else:
            step = 0
        intervals.append([i, end, parent[i], step])
        i = end
    return intervals


def exact(chunk_bits=14):
    _, rows, parent = rebase()
    code, count = instructions(rows)
    truth = Diagram(1)
    assert truth.zero == 0 and truth.one == 1
    exists0 = [truth.zero]*count
    exists1 = exists0.copy()
    full, low = proof.basis(chunk_bits)
    total = 0
    for high in range((LAST_INPUT >> chunk_bits)+1):
        mask = full
        if high == 0:
            mask ^= 1
        if high == (LAST_INPUT >> chunk_bits):
            mask &= (1 << ((LAST_INPUT % (1 << chunk_bits))+1))-1
        inputs = low + [full if high >> i & 1 else 0 for i in range(22-chunk_bits)]
        collect_chunk(code, inputs, mask, truth, exists0, exists1)
        total += mask.bit_count()
    assert total == LAST_INPUT
    nonconstant = [truth.apply("&", z, o) for z, o in zip(exists0, exists1)]
    width = []
    versions = list(range(36))
    next_change = 0
    maximize = largest_count(truth)
    for pc in range(len(rows)):
        forms = tuple(sorted(nonconstant[v] for v in versions))
        width.append(maximize(forms))
        if next_change < len(code) and code[next_change][0] == pc:
            for w, v in code[next_change][-1]:
                versions[w] = v
            next_change += 1
    assert next_change == len(code)
    sections = []
    for name, lo, hi in zip(NAMES, CUTS, CUTS[1:]):
        indices = [i for i, p in enumerate(parent) if lo <= p < hi]
        peaks = {parent[i] for i in indices if width[i] == 36}
        section = dict(name=name, parent_span=[lo, hi], ported_span=[indices[0], indices[-1]+1],
                       peak=max(width[i] for i in indices), n_parent_pc_36=len(peaks),
                       n_ported_pc_36=sum(width[i] == 36 for i in indices))
        sections.append(section)
        print(name, section["peak"], section["n_ported_pc_36"], len(peaks), flush=True)
    rle = runs(width)
    return dict(kmx_sha256=sha256(("\n".join(rows)+"\n").encode("ascii")).hexdigest(),
                input_domain=[1, LAST_INPUT], n_qubits=36, n_ported_pcs=len(rows),
                n_versions=count, section_counts=sections, width_rle=rle,
                full_width_ported=[[a,b] for a,b,w in rle if w==36],
                parent_map=mapped_runs(parent))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = exact()
    if args.output is not None:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        encoded = json.dumps(result, separators=(",", ":"))+"\n"
        if args.output.exists():
            assert args.output.read_text() == encoded
        else:
            with args.output.open("x") as out:
                out.write(encoded)

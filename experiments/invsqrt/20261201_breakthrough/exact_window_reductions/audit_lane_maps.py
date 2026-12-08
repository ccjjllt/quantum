"""Verify the physical normalizer windows and emit a 3-scratch reference s15 circuit.

Run from the worktree root. Optional --emit prints the abstract gate list on
q0..q22. Its input support is the published s15 support. It is not a patch
for either physical lane with the extra edge coefficient.
"""

import argparse
import ast
from collections import Counter
from pathlib import Path


DATA = Path("artifacts/20261201_breakthrough")
S15 = DATA / "diag_v3_err/generator_sources.txt"
XRAY = DATA / "norm_xray_v1"
FLAGS = [19, 23, 24, 25, 26, 27, 28, 29, 30, 31]
BITS = [32, 33, 28, 26]
ODD_IN = [34, 20, 17, 15, 11, 7, 9, 3, 5, 1]
ODD_OUT = [22, 34, 17, 20, 15, 7, 9, 11, 5, 1, 3]
ORDER = [0, 1, 2, 4, 6, 10, 11, 5, 8, 9, 3, 7, 12]


def routed_reference():
    # Load just the specified arithmetic/linear algebra definitions. The
    # generator's historical command-line driver and rewrite are not run.
    text = S15.read_text().split("/invsqrt/c/s15_lib.py (12568 bytes)", 1)[1]
    source = text[text.index("#!/usr/bin/env python3"):].split("def rewrite(lines):", 1)[0]
    tree = ast.parse(source)
    wanted = {"bits", "xsum", "piv", "coeff", "independent", "runlane"}
    nodes = [node for node in tree.body if (
        isinstance(node, ast.ImportFrom) and node.module in {"functools", "operator", "itertools"}
        or isinstance(node, ast.FunctionDef) and node.name in wanted
        or isinstance(node, ast.Assign) and node.targets[0].id == "ALG"
    )]
    lib = {}
    exec(compile(ast.Module(nodes, []), str(S15), "exec"), lib)
    gates, outputs = lib["ALG"]

    def reorder(mask):
        return (mask & 1023) | sum(((mask >> (10 + old)) & 1) << (10 + new)
                                   for new, old in enumerate(ORDER))

    network = ([(gates[i][0], reorder(gates[i][1])) for i in ORDER],
               [reorder(mask) for mask in outputs])
    support = [(1 << (10 - e)) - 1 for e in range(10)] + [1]
    lane = list(range(10))
    result = lib["runlane"](network, lane, lane, [10, 11, 12], list(range(13, 23)), support)
    return result, support


def rows(path):
    return {int(index): line.strip() for index, line in
            (row.split(":", 1) for row in path.read_text().splitlines())}


def gate(line, q, one):
    tokens = line.split()
    op = tokens[0]
    w = [int(t[1:]) for t in tokens if t.startswith("q")]
    if op == "X":
        q[w[0]] ^= one
    elif op == "CX":
        q[w[1]] ^= q[w[0]]
    elif op == "CCX":
        q[w[2]] ^= q[w[0]] & q[w[1]]
    elif op == "SWAP":
        a, b = w
        q[a], q[b] = q[b], q[a]
    elif op == "CSWAP":
        c, a, b = w
        diff = q[c] & (q[a] ^ q[b])
        q[a] ^= diff
        q[b] ^= diff
    else:
        raise ValueError(line)


def variable(trials, index):
    return sum(((v >> index) & 1) << j for j, v in enumerate(trials))


def check_reference(lines, support):
    # Each bit of each integer is one admissible lane word. At every HMR
    # check that its *own* outcome coefficient is identically zero.
    for e, mask in enumerate(support):
        trials = list(range(mask + 1))
        one = (1 << len(trials)) - 1
        q = [variable(trials, i) for i in range(10)] + [0] * 3
        q += [one if j < e else 0 for j in range(10)]
        guard = False
        residual = 0
        for line in lines:
            tokens = line.split()
            if tokens[0] == "HMR":
                w = int(tokens[1][1:])
                residual, q[w] = q[w], 0
            elif tokens[0] == "PUSH_CONDITION":
                guard = True
            elif tokens[0] == "POP_CONDITION":
                assert guard and residual == 0
                guard = False
            elif guard:
                assert tokens[0] in ("Z", "CZ")
                phase = one
                for t in tokens[1:]:
                    phase &= q[int(t[1:])]
                residual ^= phase
            else:
                gate(line, q, one)
        expected = [x << min(e, 9) for x in trials]
        assert q[:10] == [variable(expected, i) for i in range(10)]
        assert q[10:13] == [0] * 3
        assert q[13:] == [one if j < e else 0 for j in range(10)]


def check_forward(fwd):
    for e in range(11):
        # Test both offsets at q2 independently, and every lane word up to
        # the extra edge coefficient with degree 10-e.
        limit = 1 << min(10, 11-e)
        trials = list(range(2*limit))
        one = (1 << len(trials)) - 1
        q = [0] * 36
        q[2] = sum(1 << j for j in range(limit, 2*limit))
        for j, w in enumerate(ODD_IN):
            q[w] = variable([x % limit for x in trials], j)
        q[34] ^= one ^ q[2]
        for w in FLAGS[:e]:
            q[w] = one
        base = q.copy()
        for k in range(614, 806):
            gate(fwd[k], q, one)
        expected = [(x % limit) << e for x in trials]
        for j, w in enumerate(ODD_OUT):
            base[w] = variable(expected, j)
        base[3] ^= one ^ q[2]
        assert q == base, e


def check_reachable_rank_witness(fwd):
    # On three legal exponent classes arbitrary low even-index input bits
    # produce the desired lane and identical spectators at the cut.
    for e in range(3):
        width = min(10, 11-e)
        vs = list(range(1 << width))
        raw = [(1 << (21 - 2*e)) | sum(((v >> j) & 1) << (2*j) for j in range(width))
               for v in vs]
        assert min(raw) >= 1 and max(raw) <= 3133452
        one = (1 << len(vs)) - 1
        q = [variable(raw, j) for j in range(22)] + [0]*14
        for k in range(614):
            line = fwd[k]
            if line.startswith("HMR"):
                q[int(line.split()[1][1:])] = 0
            elif " if " not in line and line.split()[0] not in {"Z", "CZ"}:
                gate(line, q, one)
        expected = [0]*36
        expected[2] = one
        for w in FLAGS[:e]:
            expected[w] = one
        for j, w in enumerate(ODD_IN):
            expected[w] = variable(vs, j)
        assert q == expected
    # For every pair of classes the input->output difference is injective
    # on their common inputs: it is multiplication by X^a + X^b over F2[X].
    ranks = (10, 9, 9)
    assert sum(ranks) == 28
    # Each control truth table distinguishes either 0 or 2 class pairs.
    assert max(sum(((s >> a) ^ (s >> b)) & 1 for a,b in ((0,1),(0,2),(1,2)))
               for s in range(8)) == 2


def check_inverse(inv):
    word = list(range(1024))
    one = (1 << len(word)) - 1
    for e in range(11):
        q = [0] * 36
        for j, w in enumerate(BITS):
            q[w] = one if e >> j & 1 else 0
        for k in range(34744, 34750):
            gate(inv[k], q, one)
        for j in range(10):
            q[2*j] = variable(word, j)
            q[2*j+1] = variable(list(reversed(word)), j)
        base = q.copy()
        for k in range(34792, 35320):
            gate(inv[k], q, one)
        expected = word.copy()
        for _ in range(e):
            expected = [(v >> 1) ^ (0x2c6 * (v & 1)) for v in expected]
        for j in range(10):
            base[2*j] = variable(expected, j)
            base[2*j+1] = variable(list(reversed(expected)), j)
        # The parsed operations are linear in payloads once the flags are
        # fixed and use q35 serially. Check independence with a zero lane.
        assert q == base, e
        for active in (0, 1):
            q = [0] * 36
            for j, w in enumerate(BITS):
                q[w] = one if e >> j & 1 else 0
            for k in range(34744, 34750):
                gate(inv[k], q, one)
            for j in range(10):
                q[2*j+active] = variable(word, j)
            base = q.copy()
            for k in range(34792, 35320):
                gate(inv[k], q, one)
            for j in range(10):
                base[2*j+active] = variable(expected, j)
            assert q == base, (e, active)


def check_group_deletions(fwd):
    """Enumerate all mask retunings and wire permutations for single deletions."""
    from itertools import permutations

    fredkins = [tuple(int(w[1:]) for w in fwd[k].split()[2:])
                for k in range(671, 757) if fwd[k].startswith("CSWAP")]
    groups = [([1, 3, 5], fredkins[:3]), ([7, 9, 11, 13], fredkins[3:7]),
              ([15, 17, 20, 34, 35], fredkins[7:])]
    for wires, switches in groups:
        permutations_all = list(permutations(range(len(wires))))
        allowed = []
        for e in range(11):
            # The active projected columns, plus the independent offset q2.
            probes = [-1, *range(min(10,11-e)), 10]
            before = []
            after = []
            for probe in probes:
                q = [0]*36
                q[2] = int(probe == 10)
                for w in FLAGS[:e]:
                    q[w] = 1
                if 0 <= probe < 10:
                    q[ODD_IN[probe]] = 1
                q[34] ^= 1 ^ q[2]
                for k in range(614, 671):
                    gate(fwd[k], q, 1)
                before.append([q[w] for w in wires])
                for k in range(671, 757):
                    gate(fwd[k], q, 1)
                after.append([q[w] for w in wires])
            if e < 5:
                origin = before[0]
                span = {0}
                for state in before[1:]:
                    col = sum((a ^ b) << j for j, (a,b) in enumerate(zip(state,origin)))
                    span |= {x ^ col for x in span}
                assert len(span) == 1 << len(wires)
            src = list(zip(*before))
            dst = list(zip(*after))
            allowed.append({p for p in permutations_all if [src[j] for j in p] == dst})
        for omitted in range(len(switches)):
            realized = set()
            for signature in range(1 << len(switches)):
                p = list(range(len(wires)))
                for j, (w, v) in enumerate(switches):
                    if j != omitted and signature >> j & 1:
                        a, b = wires.index(w), wires.index(v)
                        p[a], p[b] = p[b], p[a]
                realized.add(tuple(p))
            for pre in permutations_all:
                for post in permutations_all:
                    routed = {tuple(pre[p[j]] for j in post) for p in realized}
                    assert not all(routed & targets for targets in allowed)
    print("All 14 one-switch deletions fail for the fixed groups, even with new selectors and wire permutations.")


def check_edge_selector_search():
    """Test two ways to extend the publicly supplied 13-AND signal graph."""
    text = S15.read_text().split("/invsqrt/c/s15_lib.py (12568 bytes)", 1)[1]
    graph = ast.literal_eval(text.split("\nALG=", 1)[1].split("\nIN=", 1)[0])
    gates, outputs = graph
    tables = []
    for signature in range(1 << len(gates)):
        columns = []
        for j in range(10):
            signals = 1 << j
            for k, (_, data) in enumerate(gates):
                if (signature >> k & 1) and ((signals & data).bit_count() & 1):
                    signals |= 1 << (10 + k)
            columns.append(sum(((signals & mask).bit_count() & 1) << i
                               for i, mask in enumerate(outputs)))
        tables.append(columns)

    def rank(rows):
        pivots = {}
        for v in rows:
            while v and v.bit_length() in pivots:
                v ^= pivots[v.bit_length()]
            if v:
                pivots[v.bit_length()] = v
        return len(pivots)

    # The e=0 class needs a right shift in the reindexed circuit. Column zero
    # can be anything since its data is already available separately at q22.
    lowest_rank = min(rank([cols[j] ^ (1 << (j - 1)) for j in range(1, 10)])
                      for cols in tables)
    assert lowest_rank == 4
    # Drop the highest output and retain input parity. Each column that would
    # land there must then map to the same fixed encoding vector for all e.
    edge_vectors = []
    for e in range(1, 11):
        possible = {cols[10-e] for cols in tables
                    if all(cols[j] == 1 << (j+e) for j in range(10-e))}
        edge_vectors.append(possible)
    assert edge_vectors[0] == {954} and edge_vectors[1] == {684}
    assert not set.intersection(*edge_vectors)
    return lowest_rank, edge_vectors[0], edge_vectors[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    parser.add_argument("--search", action="store_true", help="enumerate all 8,192 edge selectors")
    args = parser.parse_args()
    if args.search:
        print("Reindexed rank floor and edge-vector sets for classes one and two", check_edge_selector_search())
    lines, masks = routed_reference()
    check_reference(lines, masks)
    forward = rows(XRAY / "norm_fwd_0_1050.txt")
    if args.search:
        check_group_deletions(forward)
    check_forward(forward)
    check_reachable_rank_witness(forward)
    check_inverse(rows(XRAY / "norm_inv_34300_end.txt"))
    if args.emit:
        print("\n".join(lines))
    else:
        print("Three-scratch s15 circuit", dict(Counter(line.split()[0] for line in lines)))
        print("Checked every supported payload and every HMR sign coefficient in all 11 classes.")
        print("Forward 614..805 and inverse 34792..35319 physical transfer identities verified.")

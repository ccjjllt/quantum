"""Kaggle CPU, standard library. Search m653125 Phaser C; --inspect/--verify do no search."""
import argparse
import hashlib
import itertools
import json
import random
import time
from pathlib import Path

PARENT = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
WINDOW = "62a5b27373233775cab855faf86f7b12e89c66609cee5771041455d1da3393d9"
START, END = 10909, 11010
PINS = (2, 6, 10, 14, 20, 25, 28, 35)
WIRES = (*PINS, 18, 19)
ONE = (1 << 256) - 1
INPUTS = [sum(((x >> i) & 1) << x for x in range(256)) for i in range(8)]
COINS = tuple(range(509, 514))
FRESH = 3102  # parent maximum is b3101
BASELINE = 'CX q25 q2\nCCX q28 q2 q19\nCX q25 q2\nCX q2 q19\nX q19\nZ_POW q19 1.9999999995331778460000000000000000000005949309170769708923449712159298919081375269239837788592950573729467578232288360595703125\nX q19\nCX q2 q19\nHMR q19 b509\nCZ q28 q25 if b509\nCZ q28 q2 if b509\nCX q28 q20\nCX q2 q19\nCX q10 q19\nCCX q20 q19 q18\nCX q10 q19\nCX q2 q19\nCX q28 q20\nCX q6 q25\nCCX q20 q25 q19\nCX q6 q25\nCX q28 q20\nCX q19 q18\nCX q10 q18\nCX q6 q18\nCCX q28 q18 q19\nCX q6 q18\nCX q10 q18\nCX q6 q19\nX q19\nZ_POW q19 1.9999999925495160410000000000000000000009146711358110119453322098451187959414348879077540088733400125420303083956241607666015625\nX q19\nCX q6 q19\nCX q19 q18\nCX q10 q18\nX q18\nZ_POW q18 1.9999998807911448450000000000000000000018903859096087470634670111564212764905711108517384622107471159324632026255130767822265625\nX q18\nCX q10 q18\nCX q19 q18\nHMR q19 b510\nCZ q28 q18 if b510\nCZ q28 q25 if b510\nCZ q28 q10 if b510\nCZ q20 q25 if b510\nCZ q20 q6 if b510\nHMR q18 b511\nCZ q28 q25 if b511\nCZ q28 q6 if b511\nCZ q20 q25 if b511\nCZ q20 q2 if b511\nCZ q20 q10 if b511\nCZ q20 q6 if b511\nCX q35 q2\nCCX q28 q2 q19\nZ q19 if b291\nCX q35 q2\nCX q10 q19\nCX q35 q19\nCCX q20 q19 q18\nZ q18 if b291\nCX q35 q19\nCX q10 q19\nCX q28 q20\nCX q6 q14\nCCX q20 q14 q19\nCX q6 q14\nCX q28 q20\nCX q19 q18\nCX q2 q18\nCX q14 q18\nCCX q28 q18 q19\nCX q14 q18\nCX q2 q18\nCX q14 q19\nX q19\nZ_POW q19 1.9999980926515893919999999999999999999971874171788488767874453969287197659737861821119091210174900652418727986514568328857421875\nX q19\nCX q14 q19\nCX q19 q18\nCX q35 q18\nX q18\nZ_POW q18 1.9999694824213186620000000000000000000010267210328479414581344712564206360486373845034881180371399977957480587065219879150390625\nX q18\nCX q35 q18\nCX q19 q18\nHMR q19 b512\nCZ q28 q18 if b512\nCZ q28 q35 if b512\nCZ q28 q6 if b512\nCZ q20 q6 if b512\nCZ q20 q14 if b512\nHMR q18 b513\nCZ q28 q2 if b513\nCZ q28 q35 if b513\nCZ q28 q14 if b513\nCZ q28 q6 if b513\nCZ q20 q10 if b513\nCZ q20 q35 if b513\nCZ q20 q6 if b513\nCZ q20 q14 if b513\n'


def span(cols):
    out = [0]
    for v in cols:
        out.extend([x ^ v for x in out])
    return out


class Basis:
    def __init__(self, cols=()):
        self.pivots = {}
        for i, col in enumerate(cols):
            self.add(col, 1 << i)

    def add(self, v, tag=0):
        while v:
            key = v.bit_length()
            if key not in self.pivots:
                self.pivots[key] = v, tag
                return True
            u, t = self.pivots[key]
            v ^= u
            tag ^= t
        return False

    def solve(self, v):
        tag = 0
        while v:
            elem = self.pivots.get(v.bit_length())
            if elem is None:
                return None
            v ^= elem[0]
            tag ^= elem[1]
        return tag

    def rem(self, v):
        for k in sorted(self.pivots, reverse=True):
            if v >> (k - 1) & 1:
                v ^= self.pivots[k][0]
        return v


def replay(lines, candidate=False):
    q = dict(zip(WIRES, [*INPUTS, 0, 0]))
    measured, phase, rotations, cuts, products = set(), {}, [], [], []
    for pc, line in enumerate(lines):
        op, *words = line.split()
        guard = None
        if "if" in words:
            assert words[-2] == "if" and words[-1].startswith("b")
            guard = int(words.pop()[1:])
            words.pop()
            assert guard == 291 or guard in measured
        if op in ("Z", "CZ", "NEG"):
            assert guard is not None
        else:
            assert guard is None
        w = [int(s[1:]) for s in words if s.startswith("q")]
        assert all(i in WIRES for i in w) and len(set(w)) == len(w)
        if op in ("HMR", "CCX") or pc == 0:
            cuts.append((pc, q.copy(), measured.copy()))
        if op == "X":
            q[w[0]] ^= ONE
        elif op == "CX":
            q[w[1]] ^= q[w[0]]
        elif op == "SWAP":
            q[w[0]], q[w[1]] = q[w[1]], q[w[0]]
        elif op == "CCX":
            add = q[w[0]] & q[w[1]]
            products.append(add)
            q[w[2]] ^= add
        elif op == "HMR":
            assert words[1].startswith("b")
            b = int(words[1][1:])
            assert b not in measured and (b in COINS or b >= FRESH)
            measured.add(b)
            phase[b] = phase.get(b, 0) ^ q[w[0]]
            q[w[0]] = 0
        elif op == "Z_POW":
            rotations.append((words[1], q[w[0]]))
        elif op == "Z":
            phase[guard] = phase.get(guard, 0) ^ q[w[0]]
        elif op == "CZ":
            phase[guard] = phase.get(guard, 0) ^ (q[w[0]] & q[w[1]])
        elif op == "NEG":
            phase[guard] = phase.get(guard, 0) ^ ONE
        else:
            raise ValueError(line)
        if op in ("HMR", "CCX"):
            cuts.append((pc + 1, q.copy(), measured.copy()))
    cuts.append((len(lines), q.copy(), measured.copy()))
    if candidate:
        assert set(COINS) <= measured
    return q, rotations, phase, products, cuts


def verify(lines):
    q, rot, phase, charges, _ = replay(lines, candidate=True)
    q0, rot0, phase0, _, _ = replay(BASELINE.splitlines())
    assert q == q0 and sorted(rot) == sorted(rot0)
    assert all(phase.get(b, 0) == phase0.get(b, 0) for b in phase.keys() | phase0.keys())
    assert len(charges) <= 7
    return {"rows": 256, "matching_rotation_columns": len(rot),
            "phase_coefficients": len(phase), "ccx": len(charges),
            "TE_saved": 8 - len(charges)}


def linear_map(wires, prefix):
    """Return reversible row operations putting each independent parity on its pin."""
    n = len(wires)
    rows = []
    b = Basis()
    for v in (*prefix, *(1 << i for i in range(n))):
        if b.add(v):
            rows.append(v)
    assert rows[:len(prefix)] == list(prefix) and len(rows) == n
    ops = []
    for j in range(n):
        k = next(k for k in range(j, n) if rows[k] >> j & 1)
        if j != k:
            rows[k], rows[j] = rows[j], rows[k]
            ops.append(f"SWAP q{wires[j]} q{wires[k]}")
        for k in range(n):
            if j != k and rows[k] >> j & 1:
                rows[k] ^= rows[j]
                ops.append(f"CX q{wires[j]} q{wires[k]}")
    return ops[::-1]


def repaired(lines, reference):
    _, _, phase, _, cuts = replay(lines)
    insert = {}
    for b in sorted(phase.keys() | reference.keys()):
        debt = phase.get(b, 0) ^ reference.get(b, 0)
        if not debt:
            continue
        basis, names = Basis(), []
        for pc, q, known in cuts:
            if b != 291 and b not in known:
                continue
            terms = [(ONE, "NEG")]
            terms.extend((q[w], f"Z q{w}") for w in WIRES)
            terms.extend((q[a] & q[c], f"CZ q{a} q{c}") for a, c in itertools.combinations(WIRES, 2))
            for v, op in terms:
                if basis.add(v, 1 << len(names)):
                    names.append((pc, op))
            mask = basis.solve(debt)
            if mask is not None:
                for j, (cut, op) in enumerate(names):
                    if mask >> j & 1:
                        insert.setdefault(cut, []).append(f"{op} if b{b}")
                break
        else:
            return None
    out = []
    for pc in range(len(lines) + 1):
        out.extend(insert.get(pc, []))
        if pc < len(lines):
            out.append(lines[pc])
    return out


def basis2(a, b):
    # Each row is an XOR of the two scratch pins. All six changes are reversible.
    for i, j in itertools.permutations((1, 2, 3), 2):
        x, y = (0, a, b, a ^ b)[i], (0, a, b, a ^ b)[j]
        yield x, y, i, j


class Space:
    def __init__(self, targets, extra):
        self.cols = targets + extra
        self.values = span(self.cols)
        self.affine = [ONE, *INPUTS]
        self.input_forms = span(INPUTS)
        self.cache = {}
        # For each A, row-reduce B -> A*B together with the current ambient.
        # A zero relation containing B gives all homogeneous B choices modulo
        # the ambient, including the affine compensation for physical emission.
        self.factor = []
        n = 9 + len(self.cols)
        for a, ma in enumerate(self.input_forms):
            if not a:
                continue
            base = Basis([*self.affine, *self.cols])
            free = []
            for j, v in enumerate(INPUTS):
                value = ma & v
                tag = base.solve(value)
                idx = 1 << (n + j)
                if tag is None:
                    base.add(value, idx)
                else:
                    free.append(tag ^ idx)
            self.factor.append((a, ma, base, span(free)))

    def moves(self, z):
        if z in self.cache:
            return self.cache[z]
        result = {}
        n = 9 + len(self.cols)
        for a, ma, base, kernel in self.factor:
            for dep in range(1 + bool(z)):
                tag = base.solve((ma & self.values[z]) if dep else 0)
                if tag is None:
                    continue
                for h in kernel:
                    v = tag ^ h
                    p = (v >> 9) & ((1 << len(self.cols)) - 1)
                    if p and p not in result:
                        b = (v >> n) | (dep << 8)
                        result[p] = (a, b, v & 511)
        self.cache[z] = result
        return result


def make_patch(space, steps, rot, reference):
    # Give the original transcript five independent fair outcomes before the
    # first charged gate, so all five old sign coefficients can be paid anywhere.
    lines = [f"HMR q18 b{b}" for b in COINS]
    fresh = FRESH
    exposed = set()
    old_a = old_b = 0
    for i, j, reset_a, reset_b, a, b, fix, target, keep in steps:
        lines.extend(linear_map((18, 19), (i, j)))
        for wire, reset in ((18, reset_a), (19, reset_b)):
            if reset:
                lines.append(f"HMR q{wire} b{fresh}")
                fresh += 1
        controls = linear_map((*PINS, 19), (a, b))
        lines.extend(controls)
        lines.append(f"CCX q{PINS[0]} q{PINS[1]} q18")
        lines.extend(controls[::-1])
        if fix & 1:
            lines.append("X q18")
        for index, w in enumerate(PINS, 1):
            if fix >> index & 1:
                lines.append(f"CX q{w} q18")
        old_a, old_b = target, keep
        pool = Basis([ONE, *INPUTS, space.values[target], space.values[keep]])
        for h, (angle, predicate) in enumerate(rot):
            if h in exposed:
                continue
            mask = pool.solve(predicate)
            if mask is None:
                continue
            change = linear_map(WIRES, (mask >> 1,))
            lines.extend(change)
            if mask & 1:
                lines.append(f"X q{WIRES[0]}")
            lines.append(f"Z_POW q{WIRES[0]} {angle}")
            if mask & 1:
                lines.append(f"X q{WIRES[0]}")
            lines.extend(change[::-1])
            exposed.add(h)
    assert len(exposed) == 5
    # Try both orders. The second erase has one fewer live value for its sign.
    for order in ((18, 19), (19, 18)):
        tail = []
        for wire in order:
            if (old_a if wire == 18 else old_b):
                tail.append(f"HMR q{wire} b{fresh + len(tail)}")
        tail.append("CX q28 q20")
        out = repaired(lines + tail, reference)
        if out:
            verify(out)
            return out
    return None


def visit_space(space, rot, phase, deadline, cap):
    nodes = paths = 0
    targets = (1, 2, 4, 8, 16)
    # Relax storage: allow the kept form z to be any already generated sum.
    # Every physical trajectory remains contained in this forward closure.
    closure, known, scanned = Basis(), [], set()
    while any(closure.solve(v) is None for v in targets):
        todo = set(span(known)) - scanned
        if not todo or time.monotonic() >= deadline:
            return None, 0, 0
        for z in sorted(todo):
            for p in space.moves(z):
                if closure.add(p):
                    known.append(p)
        scanned.update(todo)

    def walk(a, b, seen, generated, steps):
        nonlocal nodes, paths
        if nodes >= cap or time.monotonic() >= deadline:
            return None
        nodes += 1
        if seen == 31:
            paths += 1
            out = make_patch(space, steps, rot, phase)
            if out is not None:
                return out
        if len(steps) == 7:
            return None
        # Explore each ordered kept/overwritten pair once per state. A reset
        # discards an old nonlinear direction, its sign is checked at the leaf.
        options = {}
        for x, y, i, j in basis2(a, b):
            for rx in range(1 + bool(x)):
                for ry in range(1 + bool(y)):
                    t, z = (0 if rx else x), (0 if ry else y)
                    state = (x, y, t, z)
                    if state in options:
                        continue
                    options[state] = i, j, rx, ry
        nxt = []
        for (x, y, t, z), pre in options.items():
            for p, form in space.moves(z).items():
                # This family has seven independent generated directions.
                # Every new charged gate must grow their span.
                if generated >> p & 1:
                    continue
                out = t ^ p
                newly = seen | sum(1 << k for k, v in enumerate(targets) if v in (out, z, out ^ z))
                grown = generated
                rem = generated
                while rem:
                    bit = rem & -rem
                    grown |= 1 << ((bit.bit_length() - 1) ^ p)
                    rem ^= bit
                # The last two bits index the four cosets of the target
                # space. Its dimension after granting the history is 5 plus
                # that coset dimension minus the rank of the history.
                groups = sum(bool((grown >> (32 * c)) & 0xffffffff) for c in range(4))
                missing = 5 + groups.bit_length() - 2 - len(steps)
                nxt.append((-newly.bit_count(), missing, sum(pre[2:]), out, z, newly, grown, (*pre, *form, out, z)))
        for _, _, _, out, z, newly, grown, step in sorted(nxt):
            found = walk(out, z, newly, grown, steps + [step])
            if found:
                return found
            if nodes >= cap or time.monotonic() >= deadline:
                break
        return None
    patch = walk(0, 0, 0, 1, [])
    return patch, nodes, paths


def paired_proposals(targets, old, rng):
    """Two distinct realizable first-level products in the same proposed ambient."""
    raw = span(INPUTS)
    ambient = Basis([ONE, *INPUTS, *targets, *old])
    groups = {}
    for a in range(1, 256):
        for b in range(a + 1, 256):
            # One representative per two-plane modulo raw affine terms.
            if b >= (a ^ b):
                continue
            v = raw[a] & raw[b]
            residue = ambient.rem(v)
            if residue:
                groups.setdefault(residue, []).append((a, b, v))
    candidates = []
    for bucket in groups.values():
        if len(bucket) < 2:
            continue
        rng.shuffle(bucket)
        for i, (a, b, v) in enumerate(bucket):
            # Exclude planes with a nonzero pure q20/q28 selector.
            if any(mask & ~80 == 0 for mask in (a, b, a ^ b)):
                continue
            for _, _, other in bucket[:min(i, 4)]:
                relation = ambient.solve(v ^ other)
                old_direction = relation >> 14
                keep = old_direction or rng.randrange(1, 8)
                candidates.append((keep, a, b, 0))
    rng.shuffle(candidates)
    return candidates


def main():
    if not __debug__:
        raise SystemExit("Run without -O; certificate replay uses assertions.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--verify", type=Path, metavar="WINDOW_KMX")
    ap.add_argument("--parent", type=Path, help="optional pinned parent for an additional byte-for-byte binding check")
    ap.add_argument("--space-count", type=int, default=1000)
    ap.add_argument("--nodes", type=int, default=1500, help="maximum search nodes per ambient")
    ap.add_argument("--seconds", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=653125)
    ap.add_argument("--out", type=Path, default=Path("phaser_c7_window.kmx"))
    args = ap.parse_args()
    assert hashlib.sha256(BASELINE.encode("ascii")).hexdigest() == WINDOW
    if args.parent:
        raw = args.parent.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == PARENT
        assert b"".join(raw.splitlines(keepends=True)[START:END]) == BASELINE.encode("ascii")
    q, rot, phase, products, _ = replay(BASELINE.splitlines())
    rawspace = Basis([ONE, *INPUTS])
    targets = [rawspace.rem(f) for _, f in rot]
    base = Basis([ONE, *INPUTS, *targets])
    assert len(base.pivots) == 14 and len(products) == 8
    old = []
    for f in products:
        v = base.rem(f)
        if base.add(v):
            old.append(v)
    assert len(old) == 3 and all(q[i] == (v ^ (q[28] if i == 20 else 0)) for i, v in zip(PINS, INPUTS))
    assert not q[18] and not q[19]
    if args.verify:
        print(json.dumps(verify(args.verify.read_text().splitlines())))
        return
    print(json.dumps({"source": PARENT, "slice": [START, END], "rows": 256,
                      "extra_old_directions": len(old), "predicate_rank_gain": len(targets),
                      "phase_weights": {k: v.bit_count() for k, v in phase.items()}}), flush=True)
    if args.inspect:
        return
    if args.out.exists():
        raise FileExistsError(args.out)
    if min(args.seconds, args.nodes, args.space_count) < 1:
        ap.error("budgets must be positive")
    rng = random.Random(args.seed)
    old_forms, raw_forms = span(old), span(INPUTS)
    # Each seven-dimensional ambient contains the five mandatory targets,
    # one direction of the incumbent quotient, and a genuinely external
    # mixed product. Its controls may include a mandatory nonlinear target.
    seen = set()
    deadline = time.monotonic() + args.seconds
    paired = paired_proposals(targets, old, rng)
    count = nodes = paths = 0
    while count < args.space_count and time.monotonic() < deadline:
        if paired and count % 4 != 3:
            keep, a, b, idx = paired.pop()
        else:
            keep = rng.randrange(1, 8)
            a, b = (rng.randrange(1, 256) for _ in range(2))
            idx = rng.randrange(6)
        v = raw_forms[a] & (raw_forms[b] ^ (targets[idx-1] if idx else 0))
        if not base.rem(v):
            continue
        chosen = Basis([ONE, *INPUTS, *targets, old_forms[keep]])
        v = chosen.rem(v)
        if (keep, v) in seen:
            continue
        seen.add((keep, v))
        work = Space(targets, [old_forms[keep], v])
        patch, n, m = visit_space(work, rot, phase, deadline, args.nodes)
        count += 1
        nodes += n
        paths += m
        if patch:
            with args.out.open("x") as f:
                f.write("\n".join(patch) + "\n")
            print(json.dumps({"status": "window_certificate", "file": str(args.out),
                              "seed": args.seed, "space": count, "old_mask": keep,
                              "raw_A": a, "raw_B": b, "target_id_or_zero": idx, **verify(patch)}))
            return
        if count % 20 == 0:
            print(json.dumps({"spaces": count, "nodes": nodes, "value_paths": paths}), flush=True)
    print(json.dumps({"status": "budget_no_certificate", "spaces": count, "nodes": nodes, "value_paths": paths}))


if __name__ == "__main__":
    main()

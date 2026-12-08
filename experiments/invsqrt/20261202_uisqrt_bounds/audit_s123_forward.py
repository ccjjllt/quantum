"""Manual S123 forward multiplicative-complexity certificate for joint_m428125.

Run with Python 3.12. Uses integer truth tables and the all-zero HMR branch.
No verifier, external packages, generated circuit or output file is needed.
"""

from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
CIRCUIT = ROOT / "artifacts/20261201_breakthrough/verify_joint_m428125/invsqrt_joint_m428125.kmx"
START, STOP = 898, 1074


def columns(rows, width):
    return [sum(((v >> bit) & 1) << j for j, v in enumerate(rows)) for bit in range(width)]


def run(lines, wires, one):
    """The witness uses the all-zero HMR branch. Diagonal gates preserve values."""
    q = wires.copy()
    for line in lines:
        t = line.split()
        if not t or t[0] in {"APPEND_TO_REGISTER", "REGISTER", "Z", "CZ", "CCZ"}:
            continue
        if "if" in t:
            assert t[-1].startswith("b")
            continue
        ids = [int(s[1:]) for s in t[1:] if s.startswith("q")]
        op = t[0]
        if op == "HMR":
            q[ids[0]] = 0
        elif op == "X":
            q[ids[0]] ^= one
        elif op == "CX":
            a, b = ids
            q[b] ^= q[a]
        elif op == "CCX":
            a, b, c = ids
            q[c] ^= q[a] & q[b]
        elif op == "SWAP":
            a, b = ids
            q[a], q[b] = q[b], q[a]
        elif op == "CSWAP":
            c, a, b = ids
            diff = q[c] & (q[a] ^ q[b])
            q[a] ^= diff
            q[b] ^= diff
        else:
            raise ValueError(line)
    return q


def reduce_by(space, value):
    for pivot in space:
        value = min(value, value ^ pivot)
    return value


def extend(space, value):
    value = reduce_by(space, value)
    if not value:
        return space
    return tuple(sorted([value] + [min(p, p ^ value) for p in space], reverse=True))


def basis(vectors):
    result = ()
    for v in vectors:
        result = extend(result, v)
    return result


def values(generators):
    result = [0]
    for g in generators:
        result += [v ^ g for v in result]
    return result


def product_classes(generators, ambient):
    """Constants in operands change their product by an already available affine term."""
    linear = values(generators[1:])
    representatives = {}
    for i, a in enumerate(linear):
        for b in linear[:i]:
            h = a & b
            cls = reduce_by(ambient, h)
            if cls and cls not in representatives:
                representatives[cls] = h
    return representatives


def grow_exact(generators, ambient):
    """Each extension is a single AND in ambient outside the current span.

    For each affine control a, solve for every b such that a*b lies in ambient.
    A basis of the kernel suffices since multiplication by fixed a is linear.
    """
    g = list(generators)
    while len(g) < len(ambient):
        current = basis(g)
        cols = g[1:]
        products = [[reduce_by(ambient, a & b) for b in cols] for a in cols]
        residues = [0] * len(cols)
        a = 0
        new = None
        for gray_step in range(1, 1 << len(cols)):
            k = (gray_step & -gray_step).bit_length() - 1
            a ^= cols[k]
            residues = [v ^ w for v, w in zip(residues, products[k])]
            pivots = {}
            for j, r in enumerate(residues):
                b = cols[j]
                while r:
                    n = r.bit_length()
                    if n not in pivots:
                        pivots[n] = r, b
                        break
                    u, v = pivots[n]
                    r ^= u
                    b ^= v
                if not r and reduce_by(current, a & b):
                    new = a & b
                    break
            if new is not None:
                break
        if new is None:
            break
        g.append(new)
    return g


def insert_quadratic(pivots, residue, product):
    while residue:
        n = residue.bit_length()
        if n not in pivots:
            pivots[n] = residue, product
            return None
        r, p = pivots[n]
        residue ^= r
        product ^= p
    return product


def quadratic_relations(generators, ambient):
    """Quadratic sums landing inside ambient bound the possible single products."""
    pivots = {}
    space = basis(generators)
    extra = []
    for a, b in combinations(generators, 2):
        p = a & b
        z = insert_quadratic(pivots, reduce_by(ambient, p), p)
        if z is not None and reduce_by(space, z):
            extra.append(z)
            space = extend(space, z)
    return pivots, extra


def relaxed_closure(generators, ambient):
    g = list(generators)
    while len(g) < len(ambient):
        _, more = quadratic_relations(g, ambient)
        if not more:
            break
        g.extend(more)
    return g


def first_relaxed_step(first_span, first_basis, ambient, cached, second):
    """Incremental relaxation when the second auxiliary is a product on first_span.

    Any new quadratic is a sum of old products and terms second*w. The term
    second itself is an old product. Subtracting it if necessary brings every
    new direction into the old ambient. Reuse the elimination of old products.
    """
    pivots = cached.copy()
    space = first_basis
    extra = []
    for w in first_span:
        p = w & second
        z = insert_quadratic(pivots, reduce_by(ambient, p), p)
        if z is not None and reduce_by(space, z):
            extra.append(z)
            space = extend(space, z)
    return extra


def check():
    lines = CIRCUIT.read_text().splitlines()
    block = lines[START:STOP]
    assert block[0] == "X q21" and block[-1] == "CX q20 q31"
    assert sum(line.startswith("CCX ") for line in block) == 9

    # Real inputs attain all 192 top words with every other wire constant.
    rows = list(range(64, 256))
    raw = [v << 10 for v in rows]
    one = (1 << len(rows)) - 1
    before = run(lines[:START], columns(raw, 22) + [0] * 14, one)
    assert all(before[k] in (0, one) for k in range(36) if not 14 <= k < 22)
    tops = [sum(((before[k] >> j) & 1) << (k - 14) for k in range(14, 22))
            for j in range(len(rows))]
    assert set(tops) == set(rows)
    scratch = {int(t[1:]) for line in block for t in line.split() if t.startswith("q")}
    assert all(before[k] == 0 for k in scratch if not 14 <= k < 22)
    wires = [0] * 36
    wires[14:22] = columns(rows, 8)
    out = run(block, wires, one)
    x = [one] + wires[14:22]
    target = basis(x + out[14:22])
    assert len(target) == 15
    h1 = x[1] & x[2]
    h2 = (x[2] ^ x[3]) & (x[1] ^ x[2] ^ h1)
    assert reduce_by(target, h1) == reduce_by(target, h2) == 0
    assert len(basis(x + [h1, h2])) == 11
    print("192 real rows, dimension 9 -> 15, two target-span heads verified", flush=True)

    # Any eight-AND solution may compute h1,h2 first. Both belong to its
    # final span. Replay its original products, skipping dependent heads.
    # At q14=1,q15=0 the first two heads become 0 and q16, leaving six ANDs.
    rows = list(range(65, 256, 4))
    one = (1 << len(rows)) - 1
    wires = [0] * 36
    wires[14:22] = columns(rows, 8)
    out = run(block, wires, one)
    x = [one] + wires[16:22]
    target = basis(x + out[14:22])
    assert len(target) == 11 and len(grow_exact(x, target)) == len(x) == 7

    # Six ANDs allow at most two extra directions modulo target. For each
    # first direction, saturate the allowed span before choosing the second.
    # Monotonicity permits this ordering and makes it exhaustive. Reaching
    # dimension 13 in the final ambient is equivalent to covering the outputs.
    first = product_classes(x, target)
    assert len(first) == 605
    trials = relaxed_hits = 0
    for cls, h in first.items():
        ambient = extend(target, cls)
        reachable = grow_exact(x + [h], ambient)
        assert len(reachable) < len(ambient)
        relaxed = relaxed_closure(reachable, ambient)
        first_basis = basis(relaxed)
        cached, extra = quadratic_relations(relaxed, ambient)
        assert not extra
        for cls2, s in product_classes(reachable, ambient).items():
            trials += 1
            candidate = extend(ambient, cls2)
            w = relaxed + [s]
            if len(w) < len(candidate):
                w.extend(first_relaxed_step(relaxed, first_basis, ambient, cached, s))
                if len(w) == len(relaxed) + 1:
                    continue
                if len(relaxed_closure(w, candidate)) < len(candidate):
                    continue
            relaxed_hits += 1
            exact = grow_exact(reachable + [s], candidate)
            assert len(exact) < len(candidate), "a six-AND restricted circuit exists"
    print(f"{len(first)} first directions, {trials} second extensions, "
          f"{relaxed_hits} relaxed survivors, 0 exact survivors")
    # Counts of second extensions can depend on the chosen basis of a closure.
    assert trials == 1495242 and relaxed_hits == 1091
    print("S123 forward requires exactly 9 value-changing Toffoli-like gates in this model.")


if __name__ == "__main__":
    check()

"""Nonconsecutive two-product search on the forward KMX, zero-based PCs.

Each CCX adds its AND to one wire. A CSWAP adds one AND to both swapped
wires. Propagate a product's output direction through CX, SWAP, and HMR.
For pairing, earlier and later tokens must reach the same eventual value
observations, except that the earlier token may feed the later gate. HMR
phase coefficients are deliberately ignored at this stage. Their restoration
would be an additional requirement. There are no non-Clifford rotations
before the specified forward endpoint.

A second search allows changed controls if the actual intervening AND still
matches on every chosen legal input. It tries delaying the first product to
the second, applying their XOR at the second output port. It accepts when
the leftover direction dies at an HMR without changing any remaining AND.
A witness of a changed product or final port excludes this transport.
The method does not bound rewrites that change additional AND values.

Each surviving pair is given free access to arbitrary affine forms of its
entry wires and every intervening product, including saved or subsequently
erased wires. This also spans every wire at the second cut with product one
omitted. Try representing the pair's required XOR as a product plus an affine
term on the physical witnesses. First solve for *all* quadratic coefficient
vectors that evaluate to the required bit. The off-diagonal coefficients of
one product are x_i y_j XOR x_j y_i. Consequently they obey all four-index
Plücker relations. Substitution of the affine solution space followed by
linearization of the free-parameter products gives necessary equations. The
constant equation 1=0 is a certificate of infeasibility, even in this relaxed
system. Failure to derive a contradiction is recorded as open.
"""
from itertools import combinations
from random import Random
from forward import operations, step, END, parities, span, insert
from semantics import ROOT, source_lines

def suffix_tokens(ops, n):
    """Register a distinct future observation for each gate operand and output port."""
    future = [1 << j for j in range(36)]
    next_label = 36
    products = []
    for pc in reversed(range(n)):
        op, a = ops[pc]
        if op == 'CX':
            future[a[0]] ^= future[a[1]]
        elif op == 'SWAP':
            i, j = a
            future[i], future[j] = (future[j], future[i])
        elif op == 'HMR':
            future[a[0]] = 0
        elif op in ('CCX', 'CSWAP'):
            i, j, k = a
            direction = future[k] if op == 'CCX' else future[j] ^ future[k]
            observe = 3 << next_label
            products.append((pc, direction, observe))
            future[i] ^= 1 << next_label
            future[j] ^= 2 << next_label
            if op == 'CSWAP':
                future[k] ^= 2 << next_label
            next_label += 2
    return list(reversed(products))

def pairs(ops, n):
    tokens = suffix_tokens(ops, n)
    strict = []
    consuming = []
    dead = []
    for index, (pc, direction, _) in enumerate(tokens):
        if not direction:
            dead.append(pc)
        for other_pc, other_direction, observed in tokens[index + 1:]:
            if not other_direction or direction & ~observed != other_direction:
                continue
            (consuming if direction & observed else strict).append((pc, other_pc))
    return (strict, consuming, dead)

def sample(ops, n, xs):
    one = (1 << len(xs)) - 1
    q = [sum(((x >> j & 1) << i for i, x in enumerate(xs))) for j in range(22)] + [0] * 14
    controls = {}
    for i, (op, a) in enumerate(ops[:n]):
        if op in ('CCX', 'CSWAP'):
            left, right, target = a
            controls[i] = (q[left], q[right] if op == 'CCX' else q[right] ^ q[target])
        step(q, op, a, one)
    return controls

def four_truth(ctrl, one):
    care = truth = 0
    for key in range(16):
        m = one
        for j, c in enumerate(ctrl):
            m &= c if key >> j & 1 else one ^ c
        if not m:
            continue
        care |= 1 << key
        if bool(key & 1 and key & 2) ^ bool(key & 4 and key & 8):
            truth |= 1 << key
    return (care, truth)

def one_product(care, t):
    xs = [sum((1 << key for key in range(16) if key >> j & 1)) & care for j in range(4)]
    affine = parities([care] + xs)
    reps = {v: i for i, v in enumerate(affine)}
    if t in reps:
        return (0, 0, reps[t])
    for a, b in combinations(range(2, 32, 2), 2):
        left = t ^ affine[a] & affine[b]
        if left in reps:
            return (a, b, reps[left])
    return None

def direction_step(mask, op, a):
    if op == 'CX':
        i, j = a
        return mask ^ (mask >> i & 1) << j
    if op == 'SWAP':
        i, j = a
        return mask ^ ((mask >> i ^ mask >> j) & 1) * (1 << i | 1 << j)
    if op == 'HMR':
        return mask & ~(1 << a[0])
    return mask

def legs(op, a):
    i, j, k = a
    return (1 << i, 1 << j, 1 << k) if op == 'CCX' else (1 << i, 1 << j | 1 << k, 1 << j | 1 << k)

def sensitized(mask, product, op, w, controls):
    c1, c2, _ = legs(op, w)
    u, v = controls
    du = product if (mask & c1).bit_count() & 1 else 0
    dv = product if (mask & c2).bit_count() & 1 else 0
    return u & v ^ (u ^ du) & (v ^ dv)

def broad_pairs(ops, n, controls):
    hits = []
    for first in controls:
        first_direction = legs(*ops[first])[2]
        first_product = controls[first][0] & controls[first][1]
        for second in range(first + 1, n):
            name, args = ops[second]
            if second not in controls:
                first_direction = direction_step(first_direction, name, args)
                if not first_direction:
                    break
                continue
            second_direction = legs(name, args)[2]
            remaining = first_direction ^ second_direction
            for after in range(second + 1, n + 1):
                if not remaining:
                    hits.append((first, second, after, first_direction))
                    break
                if after == n:
                    break
                next_op, next_args = ops[after]
                if after in controls and sensitized(remaining, first_product, next_op, next_args, controls[after]):
                    break
                remaining = direction_step(remaining, next_op, next_args)
            if sensitized(first_direction, first_product, name, args, controls[second]):
                break
    return hits

def gf_solution(cols, t):
    """Solve columns*coeff=t; return one solution and nullspace generators."""
    pivots = {}
    nullspace = []
    for j, v in enumerate(cols):
        coefficients = 1 << j
        while v:
            index = v.bit_length()
            if index not in pivots:
                pivots[index] = (v, coefficients)
                break
            pivot, other_coefficients = pivots[index]
            coefficients ^= other_coefficients
            v ^= pivot
        if not v:
            nullspace.append(coefficients)
    coefficients = 0
    while t:
        index = t.bit_length()
        if index not in pivots:
            return (None, [])
        pivot, other_coefficients = pivots[index]
        coefficients ^= other_coefficients
        t ^= pivot
    return (coefficients, nullspace)

def plucker(xs, t, one):
    basis = span([one])
    signals = []
    for v in xs:
        if insert(basis, v):
            signals.append(v)
    pairs = list(combinations(range(len(signals)), 2))
    columns = [one] + signals + [signals[i] & signals[j] for i, j in pairs]
    particular, nullspace = gf_solution(columns, t)
    if particular is None:
        return (len(signals), None, 'nonquadratic', 0)
    dimension = len(signals)
    free_count = len(nullspace)
    shift = dimension + 1
    # Parameterize each off-diagonal coefficient by the nullspace coordinates.
    coefficients = {pivot_key: particular >> j + shift & 1 | sum(((v >> j + shift & 1) << u + 1 for u, v in enumerate(nullspace))) for j, pivot_key in enumerate(pairs)}
    from functools import lru_cache

    @lru_cache(None)
    def prod(a, b):
        """Multiply two affine parameter forms in the square-free Boolean basis."""
        product = a & b & 1 ^ (b & ~1 if a & 1 else 0) ^ (a & ~1 if b & 1 else 0)
        left_vars = a >> 1
        right_vars = b >> 1
        product ^= (left_vars & right_vars) << 1
        while left_vars:
            bit = left_vars & -left_vars
            i = bit.bit_length() - 1
            left_vars -= bit
            below = b >> 1 & bit - 1
            above = b >> 1 >> i + 1
            product ^= below << 1 + free_count + i * (i - 1) // 2
            while above:
                v = above & -above
                j = i + v.bit_length()
                above -= v
                product ^= 1 << 1 + free_count + j * (j - 1) // 2 + i
        return product
    # Linearize all quadratic parameter monomials. A residual 1 is a contradiction.
    equations = {}
    count = 0
    for i, j, k, l in combinations(range(dimension), 4):
        v = prod(coefficients[i, j], coefficients[k, l]) ^ prod(coefficients[i, k], coefficients[j, l]) ^ prod(coefficients[i, l], coefficients[j, k])
        count += 1
        while v:
            pivot_key = v.bit_length()
            if pivot_key == 1:
                return (dimension, free_count, 'Plucker contradiction', count)
            if pivot_key not in equations:
                equations[pivot_key] = v
                break
            v ^= equations[pivot_key]
    return (dimension, free_count, 'open', count)

def physical_witnesses():
    rng = Random(824)
    return list(range(1, 257)) + [rng.randint(1 << 2 * band, min(3133452, (4 << 2 * band) - 1)) for band in range(4, 11) for _ in range(700)]

def scan(lines, previous=False):
    ops = operations(lines)
    xs = physical_witnesses()
    one = (1 << len(xs)) - 1
    controls = sample(ops, END, xs)
    strict, consuming, dead = pairs(ops, END)
    hits = broad_pairs(ops, END, controls)
    assert not dead
    assert set(strict + consuming) == {(i, j) for i, j, _, _ in hits}
    print(f'{len(controls)} forward products, {len(strict)} strictly matching pairs, {len(consuming)} more when the prior AND feeds the later gate. {len(xs)} legal witness lanes, {len(set(xs))} distinct inputs.')
    needed = {i for i, j, end, mask in hits}
    snapshots = {}
    q = [sum(((x >> j & 1) << i for i, x in enumerate(xs))) for j in range(22)] + [0] * 14
    for pc, (op, args) in enumerate(ops):
        if pc in needed:
            snapshots[pc] = q.copy()
        step(q, op, args, one)
    evidence = {}
    for first, second, end, mask in hits:
        u, v = controls[first]
        a, b = controls[second]
        target = u & v ^ a & b
        available = snapshots[first] + [c & d for pc, (c, d) in controls.items() if first < pc < second]
        n, k, result, equations = plucker(available, target, one)
        care, truth = four_truth((u, v, a, b), one)
        compact = one_product(care, truth)
        evidence[first, second] = result
        print(f'[{first},{second}] directions coalesce by {end}. {care.bit_count()} four-control tuples, {n} independent inputs, quadratic kernel {k}, {result} at {equations} relations, four-control synthesis {compact}.')
        if previous and first == 6349:
            assert compact is not None and care.bit_count() == 12
        else:
            assert compact is None
    if previous:
        assert evidence[6349, 6406] == 'open'
    else:
        assert evidence == {(3903, 3911): 'nonquadratic', (5599, 5608): 'nonquadratic', (6340, 6398): 'Plucker contradiction', (6654, 6660): 'nonquadratic', (6890, 6921): 'Plucker contradiction'}

def edits(lines):
    return {}
if __name__ == '__main__':
    scan(source_lines())
    old = ROOT / 'artifacts/20261201_breakthrough/verify_joint_m428125/invsqrt_joint_m428125.kmx'
    scan(old.read_text().splitlines(), previous=True)

"""Manually audit the m428125 square-root windows, using Python integer truth tables."""
import hashlib
import itertools
import sys
from pathlib import Path

SOURCE_SHA = "10279a33f611b2c99bb6c6a2a2d09b6f60c9cdb137df3339388cdea06e0cc413"
MAX_X = 3_133_452


def simulate(lines, initial, ones, outcomes=()):
    q = initial.copy()
    phase = 0
    for line in lines:
        op, *args = line.split()
        if op in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        if "if" in args:
            if args[-1] not in outcomes:
                continue
            args = args[:-2]
        w = [int(word[1:]) for word in args if word.startswith("q")]
        if op == "X":
            q[w[0]] ^= ones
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
        elif op == "HMR":
            if args[1] in outcomes:
                phase ^= q[w[0]]
            q[w[0]] = 0
        elif op in ("NEG", "Z", "CZ", "CCZ"):
            phase ^= product((q[j] for j in w), ones)
        else:
            raise ValueError(line)
    return q, phase


def product(columns, ones):
    result = ones
    for v in columns:
        result &= v
    return result


def closure_basis(columns):
    pivots = {}
    for v in columns:
        while v:
            k = v.bit_length()
            if k not in pivots:
                pivots[k] = v
                break
            v ^= pivots[k]
    return pivots


def remainder(v, pivots):
    for k in sorted(pivots, reverse=True):
        if (v >> (k - 1)) & 1:
            v ^= pivots[k]
    return v


def combinations_of(columns):
    values = [0]
    for col in columns:
        values += [v ^ col for v in values]
    return values


def linear(mask, columns):
    val = 0
    for j, col in enumerate(columns):
        if mask >> j & 1:
            val ^= col
    return val


def packed(rows, shift):
    return [sum(((v << shift) >> j & 1) << i for i, v in enumerate(rows)) for j in range(36)]


def blocks():
    width = 15
    n = 1 << width
    full = (1 << n) - 1
    low = [full ^ (full // ((1 << (1 << j)) + 1)) for j in range(width)]
    for start in range(0, MAX_X + 1, n):
        count = min(n, MAX_X + 1 - start)
        ones = (1 << count) - 1
        q = [(low[j] & ones if j < width else ones * ((start >> j) & 1)) for j in range(22)]
        yield start, ones, q + [0] * 14


def prefix_and_forward(lines, local_map):
    reached, scratch, exceptional = set(), set(), []
    bands = set()
    for start, ones, q in blocks():
        q, _ = simulate(lines[:898], q, ones)
        valid = ones ^ int(start == 0)
        state_masks = {0: valid}
        for j in range(16, 22):
            state_masks = {v | (bit << (j - 16)): mask & (q[j] if bit else ones ^ q[j])
                           for v, mask in state_masks.items() for bit in (0, 1)}
        reached.update(v for v, mask in state_masks.items() if mask)
        scratch.update(j for j in range(22, 36) if q[j] & valid)
        bad = valid & ~(q[20] | q[21])
        while bad:
            low = bad & -bad
            exceptional.append(start + low.bit_length() - 1)
            bad ^= low
        for k in range(11):
            if start <= 4**k < start + ones.bit_length():
                bands.add(k)
        # Compare the unmodified prefix+window against the complete local table.
        end, phase = simulate(lines[898:988], q, ones)
        assert not (phase & valid)
        for j in range(36):
            if j not in range(16, 22):
                assert not ((end[j] ^ q[j]) & valid)
        for v, mask in state_masks.items():
            if mask:
                exp = local_map[v]
                for j in range(16, 22):
                    assert not ((end[j] ^ (ones * (exp >> (j-16) & 1))) & mask)
    assert reached == {8, *range(16, 64)} and exceptional == [2] and len(bands) == 11
    assert scratch == {26, 28, 30, 32, 33}
    print("prefix:", MAX_X, "inputs, 11 bands, exceptional x =", exceptional, "live scratch", sorted(scratch))

    # The only outcome-controlled value operations before 898 are nine affine
    # sandwiches. Each pair of repeated toggles is separated solely by signs.
    value = {"X", "CX", "CCX", "CSWAP", "SWAP"}
    for bit in {line.split()[-1] for line in lines[:898] if " if " in line}:
        ops = [(j, line) for j, line in enumerate(lines[:898])
               if line.endswith(" if " + bit) and line.split()[0] in value]
        if ops:
            assert len(ops) == 4 and [l for _, l in ops[:2]] == [l for _, l in ops[2:]]
            assert [l.split()[0] for _, l in ops[:2]] == ["CX", "X"]
            assert ops[0][1].split()[2] == ops[1][1].split()[1]
            assert all(l.split()[0] in {"CZ", "Z"} or (j, l) in ops
                       for j, l in enumerate(lines[ops[0][0]:ops[-1][0]+1], ops[0][0]))
    bits = ["b" + str(k) for k in range(1630, 1635)]
    rows = sorted(reached)
    ones = (1 << len(rows)) - 1
    qi = packed(rows, 16)
    base = simulate(lines[898:988], qi, ones)[0]
    for flags in itertools.product((0, 1), repeat=5):
        active = {b for b, flag in zip(bits, flags) if flag}
        out, phase = simulate(lines[898:988], qi, ones, active)
        assert out == base and phase == 0
    print("original FWD block:", len(rows), "rows x 32 transcripts, zero phase/wire differences")


def four_gate_certificate(lines):
    rows = [t << 10 for t in range(16, 64)]
    ones = (1 << len(rows)) - 1
    q, _ = simulate(lines[:898], packed(rows, 0), ones)
    assert all(q[j] in (0, ones) for j in range(36) if not 16 <= j < 22)
    order = [sum((q[j] >> i & 1) << (j-16) for j in range(16, 22)) for i in range(48)]
    assert sorted(order) == list(range(16, 64))
    out, _ = simulate(lines[898:988], q, ones)
    cols = [ones] + q[16:22]
    target = closure_basis(cols + out[16:22])
    assert len(target) == 11
    counts = []
    while True:
        current = closure_basis(cols)
        forms = combinations_of(cols)
        cosets = {}
        pairs = 0
        for i, a in enumerate(forms):
            for b in forms[i+1:]:
                ab = a & b
                rem = remainder(ab, current)
                if rem and not remainder(ab, target):
                    pairs += 1
                    cosets[rem] = ab
        counts.append((len(current), pairs, len(cosets)))
        if not cosets:
            break
        assert len(cosets) == 1
        cols.append(next(iter(cosets.values())))
    assert counts == [(7,12,1),(8,48,1),(9,0,0)]
    print("A: (rank, qualifying pairs, distinct extensions)", counts)


# The entries are clean-boundary start, first product, last reset/correction
# boundary, clean-boundary end, input width, two control masks, quotient outputs.
CASES = [
 (919,937,1074,1074,8,270,776,[17,18,19]),
 (988,1005,1158,1181,10,526,2568,[12,16,17,18]),
 (1074,1094,1283,1309,12,1038,9224,[10,14,15,16,17]),
 (1181,1204,1429,1458,14,2062,34824,[8,12,13,14,15,16]),
 (1309,1335,1596,1628,16,4110,135176,[6,10,11,12,13,14,15]),
 (1458,1487,1786,1791,18,8206,532488,[4,8,9,10,11,12,13,14]),
]
CUBES = {
 14:[([0,3,4,5,6,7,8],[512,1540,3588,5636,11780]),([2,3,4,5,6,7,8],[513])],
 16:[([0,3,4,5,6,7,8,9],[1024,3076,7172,11268,23556]),([0,3,4,5,6,7,8,14],[33792]),([2,3,4,5,6,7,8,9],[1025])],
 18:[([0,3,4,5,6,7,8,9,10],[2048,6148,14340,22532,47108]),([0,3,4,5,6,7,8,9,14],[71684]),([0,3,4,5,6,7,8,10,14],[71684]),([2,3,4,5,6,7,8,9,10],[2049])],
}


def labels(cols, n):
    bs = [v.to_bytes((n+7)//8, "little") for v in cols]
    return [sum((t[i>>3] >> (i&7) & 1) << j for j,t in enumerate(bs)) for i in range(n)]


def rank(cols):
    return len(closure_basis(cols))


def adjacent_certificates(lines):
    for left, a, e, right, n, m, h, yw in CASES:
        assert all(l.split()[0] in ("X","CX") and " if " not in l for l in lines[left:a]+lines[e:right])
        assert sum(l.startswith("CCX ") for l in lines[left:right]) == n-1
        count = 3 << (n-2)
        ones = (1 << count)-1
        full = (1 << (1 << n))-1
        raw = [((full ^ (full // ((1 << (1 << j))+1))) >> (1 << (n-2))) & ones for j in range(n)]
        initial = [0]*(20-n) + raw + [0]*16
        q0, _ = simulate(lines[:a], initial, ones)
        q, _ = simulate(lines[a:e], q0, ones)
        inp = [ones] + q0[22-n:22]
        w = inp + [inp[1] & inp[2]]
        w.append(linear(m,w) & linear(h,w))
        y = [q[i] for i in yw]
        r = len(y)+2
        assert rank([ones]+q0) == rank(inp) == len(inp)
        assert rank(inp+q) == rank(w+q) == len(inp)+r
        assert rank(w) == len(w) and rank(w+y) == len(w)+len(y)
        if n <= 12:
            deg = {8:2,10:4,12:5}[n]
            mon = [product(c,ones) for j in range(deg+1) for c in itertools.combinations(w[1:],j)]
            assert rank(mon+y) == rank(mon)+len(y)
            if n == 8:
                for mask in range(1,1 << (len(w)-1)):
                    b = linear(mask,w[1:])
                    for f in (b,ones^b):
                        vs = w + [f&v for v in mon]
                        assert rank(vs+y) == rank(vs)+len(y)
        else:
            table = dict(zip(labels(w[1:],count),labels(y,count)))
            derivatives = []
            for axes, anchors in CUBES[n]:
                assert len(axes) == n//2
                offsets = [0]
                for axis in axes:
                    offsets += [v | (1 << axis) for v in offsets]
                for start in anchors:
                    assert all(not (start >> j & 1) for j in axes)
                    v = 0
                    for off in offsets:
                        v ^= table[start|off]
                    derivatives.append(v)
            assert rank(derivatives) == len(y)
        print("FWD pair", (left,right), "minimum", n-1, "witness inputs", count)


def check_digit_function(lines):
    import math
    for k, end in enumerate([919,988,1074,1181,1309,1458,1628,1819], 1):
        width = 2*k+2
        low = 1 << (2*k)
        count = 3*low
        ones = (1 << count)-1
        full = (1 << (1 << width))-1
        raw = [((full ^ (full // ((1 << (1 << j))+1))) >> low) & ones for j in range(width)]
        qin = [0]*(22-width) + raw + [0]*14
        q, _ = simulate(lines[898:end], qin, ones)
        values = labels(q[22-width:22], count)
        for x, got in enumerate(values, low):
            n = x ^ ((x & low) << 1)
            r = math.isqrt(n)
            t = (1 << (k+1))-1-r
            b = t & 1
            m = n - (r+b)**2 + (b << (k+2))
            expected = (t << (k+2)) | m
            if k == 1:
                expected ^= 15
            assert 0 <= m < (1 << (k+2)) and got == expected
        print("S1..S" + str(k), "encoded root/remainder", count, "rows")
    assert all(s.split()[0] in ("CX","X") for s in lines[1791:1819])


def sign_closures(w, vs, ones):
    # Find the intersection of span(vs) with available sign polynomials. Each
    # row records its original candidate so elimination returns representatives.
    def extend(b, degree):
        polys = [product(t,ones) for n in range(degree+1) for t in itertools.combinations(b[1:],n)]
        d = {k:(v,0) for k,v in closure_basis(polys).items()}
        ext = list(b)
        for col in vs:
            v = z = col
            while v:
                k = v.bit_length()
                if k not in d:
                    d[k] = (v,z)
                    break
                r,c = d[k]
                v ^= r
                z ^= c
            if not v and z and rank(ext+[z]) > len(ext):
                ext.append(z)
        return ext
    def saturate(b):
        while True:
            more = extend(b,2)
            if len(more) == len(b):
                return b
            b = more
    w = saturate(w)
    c = saturate(extend(w,3))
    assert len(extend(c,3)) == len(c)
    return w, c


def check_inverse_seven(lines):
    # The synthetic reachable words come from the unmodified forward KMX.
    rows = list(range(64,256))
    ones = (1 << len(rows))-1
    orig = packed(rows,14)
    y, _ = simulate(lines[898:1074], orig, ones)
    back, _ = simulate(lines[34700:34829], y, ones)
    assert back == orig
    vs = [ones]+y[14:22]
    for a,b in [(2,4),(8,512),(400,1040),(2512,97),(6320,384),(6288,2097),(24576,8512)]:
        vs.append(linear(a,vs) & linear(b,vs))
    output_terms = [[0,1],[1,2],[3,9],[4,7,8,10],[4,5,8,11],[0,6,13,14],[0,7,8,14,15],[7,13]]
    out = [linear(sum(1 << i for i in terms), vs) for terms in output_terms]
    assert out == orig[14:22]
    w = [ones] + out
    dim = rank(vs)
    from audit_s123_forward import basis as span_basis, grow_exact
    incoming = [ones] + y[14:22]
    joint = span_basis(incoming + out)
    assert len(joint) == 15 and len(grow_exact(incoming,joint)) == 12
    w, c = sign_closures(w, vs, ones)
    assert dim == 16 and len(w) == 11 and len(c) == 12
    print("inverse triple:", len(rows), "rows, 7 value products; span", dim,
          "quadratic cleanup closure", len(w), "cubic then quadratic", len(c))


def check_inverse_eight(lines):
    rows = list(range(256,1024))
    ones = (1 << len(rows))-1
    orig = packed(rows,12)
    q, _ = simulate(lines[898:1181], orig, ones)
    q, _ = simulate(lines[34593:34616], q, ones)
    vs = [ones]+q[12:22]
    assert q[31] == linear(259,vs)
    for l,r in [(258,4),(14,2312),(528,4864),(1280,768),(1824,9472),(16896,1024),(42336,17984),(131264,83328)]:
        vs.append(linear(l,vs) & linear(r,vs))
    q, _ = simulate(lines[34616:34786], q, ones)
    masks = [258,262,2063,4624,9249,57952,214208,345857,513,1025]
    assert q[12:22] == [linear(m,vs) for m in masks]
    inputs = vs[:11]
    granted = vs[:14]
    target = inputs+q[12:22]
    assert rank(granted) == 14 and rank(target) == rank(target+granted) == 17
    degree_five = [product(c,ones) for j in range(6) for c in itertools.combinations(granted[1:],j)]
    assert rank(degree_five) == 715 and rank(degree_five+q[12:22]) == 716
    w,c = sign_closures([ones]+q[12:22],vs,ones)
    assert rank(vs) == 19 and len(w) == len(c) == 13
    print("inverse S4+S3:", len(rows), "rows, 8 value products; span 19, quadratic/cubic closure 13")


if __name__ == "__main__":
    source = Path(sys.argv[1])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SOURCE_SHA
    lines = source.read_text().splitlines()
    cols, _ = simulate(lines[898:988], packed(range(64),16), (1 << 64)-1)
    local_map = [sum((cols[j] >> i & 1) << (j-16) for j in range(16,22)) for i in range(64)]
    for i,y in enumerate(local_map):
        assert (i >> 3 & 1) == ((y >> 3 ^ y >> 5 ^ ((y & 7) == 7)) & 1)
    prefix_and_forward(lines, local_map)
    four_gate_certificate(lines)
    adjacent_certificates(lines)
    check_digit_function(lines)
    check_inverse_seven(lines)
    check_inverse_eight(lines)

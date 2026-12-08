"""Price precision changes on the pinned m653125 KMX. Python 3.12, NumPy, SciPy.

Default: small, exact witness decomposition with Python integers, no LP.
Kaggle CPU: python eval_margin_tradeoff.py --kmx /kaggle/input/.../invsqrt_joint_m653125.kmx --full
Each JSON line is a result. Redirect stdout to a JSONL file on Kaggle to retain intermediate rows.
"""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path


MAX_X = 3_133_452
U64 = 1 << 64
MASK = U64 - 1
PIN = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
KM = "artifacts/20261201_breakthrough/verify_joint_m653125/invsqrt_joint_m653125.kmx"
M0 = 58_803_256
GATE_B_EMPTY = 59924.13463163861
# Physical PCs before the instruction, including register declarations. Divider
# carry c at the first upper carry and p,d before the next upper carry.
TAPS = ((6347, 34), (6407, 35), (6407, 27))
WITNESSES = (484, 1395, 1274250, 1518773, 3133452)
# Ordered by rising nominal weight. Current low-digit ports and nearby live probes.
# Pre/post CX at a Z_POW on q applies the rotation to q XOR probe and restores q.
PROBES = {28: 31, 29: 25, 30: 19}


# d is the odd root center and n is the normalized integer radicand.
# r is the magnitude of u=n/(16 d^2)-1, measured on a 1/1024 grid using
# the midpoint of the 16-wide d bucket in the denominator. The lists encode
# nearest, clipped magnitudes for |−5 r^3 / 128|, in steps 8,4,2 U units.
CUBIC_THRESHOLDS = {1: (5,), 2: (4,6,7), 3: (3,5,6,6,7,7,7)}
R8_WIRES = (24,29,25,31,0,1,2,3,4,5,6)
R8_PC = 8415


def cubic_correction(x, n, d, depth):
    """Scalar integers or int64 arrays; symmetric rounding, away from zero at ties.

    One comparator per distinct a is sufficient for the magnitude class:
    128*abs(H) >= (2*a-1)*dbar**2. The H sign is a separate control.
    Returns C in upper-numerator units and the nominal 26-bit readout-bin shift.
    The pinned root has an exceptional representation at x=2. Bypass its added
    correction; the later joint angle refit still includes this input.
    """
    H = n-16*d*d
    dbar = (d//16)*16+8
    magnitude_class = sum(1*(128*abs(H) >= (2*a-1)*dbar*dbar) for a in CUBIC_THRESHOLDS[depth])
    sign = 1*(H<0) - 1*(H>0)
    magnitude = magnitude_class * (1 << (4-depth)) * (x!=2)
    return sign*magnitude, sign*((256*magnitude + d)//(2*d))


def add_tail_probe(q, delta, one):
    """Ripple add the signed lane displacement to the specified 11-bit frame."""
    carry = 0
    old_sign = q[R8_WIRES[-1]]
    for wire, addend in zip(R8_WIRES, delta):
        saved = q[wire]
        p = saved ^ addend
        q[wire] = p ^ carry
        carry = (saved & addend) ^ (p & carry)
    return (old_sign ^ q[R8_WIRES[-1]]) & (one ^ (old_sign ^ delta[-1]))


def emit(**record):
    print(json.dumps(record), flush=True)


def parse(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError("Expected m653125 KMX " + PIN)
    ops, angles, pcs = [], {}, {}
    for pc, line in enumerate(data.decode("ascii").splitlines()):
        tok = line.split()
        gate = tok[0]
        guard = None
        if "if" in tok:
            guard = int(tok[-1][1:])
            tok = tok[:-2]
        wires = tuple(int(w[1:]) for w in tok[1:] if w.startswith("q"))
        cb = next((int(w[1:]) for w in tok[1:] if w.startswith("b")), None)
        if gate == "Z_POW":
            theta = Fraction(tok[2]) / 2 % 1
            units = theta * U64**2
            if units.denominator != 1:
                raise ValueError("Expected dyadic native angle on 128-bit turns")
            cb = int(units)
            if (theta * 8).denominator != 1:
                power = round(math.log2((1 - theta) * U64))
                if power in angles:
                    raise ValueError("Unexpected duplicate nominal weight")
                angles[power] = cb
                pcs[power] = pc
        ops.append((gate, wires, cb, guard))
    assert sorted(angles) == list(range(28, 61))
    return ops, angles, pcs


def check_control_independence(ops, pcs):
    """Structural proof for original/added controls through the last rotation.

    All HMRs in this prefix unconditionally reset their quantum target. The
    only outcome-dependent basis gates are a never-enabled CCX and commuting
    XOR updates that undo one another before any selected control is read.
    """
    data = {"X", "CX", "CCX", "CSWAP", "SWAP", "HMR"}
    paired = set()
    sample = set(pcs.values()) | {pc for pc, _ in TAPS}
    for a,b in [(44+22*i,50+22*i) for i in range(9)]+[(11459,11473)]:
        assert not any(a<=pc<b for pc in sample)
        block = ops[a:b]
        flips = [(g,w,cb,guard) for g,w,cb,guard in block if g in data]
        assert flips and all(g in {"X","CX"} and guard is not None for g,w,cb,guard in flips)
        assert len({w[-1] for g,w,cb,guard in flips})==1
        assert all(flips.count(f)%2==0 for f in flips)
        guards = {guard for _,_,_,guard in flips}
        assert all(cb not in guards for g,w,cb,_ in block if g in {"BIT_INVERT","BIT_STORE0","HMR"})
        paired.update(i for i in range(a,b) if ops[i][0] in data)
    stack = []
    for pc,(gate,w,cb,guard) in enumerate(ops[:max(pcs.values())+1]):
        if gate in {"HMR","BIT_STORE0","BIT_INVERT"}:
            assert cb != 2124  # initialized to zero and never written before this point
        if pc in sample:
            assert not stack and guard is None
        if gate=="PUSH_CONDITION":
            stack.append(guard)
        elif gate=="POP_CONDITION":
            stack.pop()
        elif gate in data:
            if pc in paired:
                assert not stack
            elif pc==11236:
                assert (gate,w,guard)==("CCX",(28,20,19),2124) and not stack
            else:
                assert not stack and guard is None


def transfers(ops, pcs, xbits, count, residual_delta=None, stats=None):
    """Exact all-zero HMR transcript on packed Python integer lanes."""
    one = (1 << count) - 1
    q = list(xbits) + [0] * 14
    cbits, stack = {}, [True]
    half, fixed, fired, probes = 0, [], {}, {}
    taps = {}
    by_pc = {p: w for w, p in pcs.items()}
    last_read = max(pcs.values())
    for pc, (gate, w, v, guard) in enumerate(ops):
        if residual_delta is not None and pc == R8_PC:
            assert stack == [True]
            overflow = add_tail_probe(q, residual_delta, one)
            stats["signed_r8_overflow"] += overflow.bit_count()
        if residual_delta is not None and pc>last_read:
            break
        if pc == TAPS[0][0] or pc == TAPS[1][0]:
            assert stack == [True]
            for j, (cut, wire) in enumerate(TAPS):
                if cut == pc:
                    taps[j] = q[wire]
        on = stack[-1] and (guard is None or cbits.get(guard, 0))
        if gate == "PUSH_CONDITION":
            stack.append(on)
        elif gate == "POP_CONDITION":
            stack.pop()
        elif not on:
            if pc in by_pc:
                raise ValueError("Expected unconditionally enabled general rotation")
        elif gate in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
        elif gate == "X":
            q[w[0]] ^= one
        elif gate == "CX":
            q[w[1]] ^= q[w[0]]
        elif gate == "CCX":
            q[w[2]] ^= q[w[0]] & q[w[1]]
        elif gate in ("CSWAP", "SWAP"):
            a, b = w[-2:]
            d = (q[a] ^ q[b]) & (q[w[0]] if gate == "CSWAP" else one)
            q[a] ^= d
            q[b] ^= d
        elif gate == "HMR":
            q[w[0]], cbits[v] = 0, 0
        elif gate == "BIT_INVERT":
            cbits[v] = 1 ^ cbits.get(v, 0)
        elif gate == "BIT_STORE0":
            cbits[v] = 0
        elif gate == "Z":
            half ^= q[w[0]]
        elif gate == "CZ":
            half ^= q[w[0]] & q[w[1]]
        elif gate == "CCZ":
            half ^= q[w[0]] & q[w[1]] & q[w[2]]
        elif gate == "NEG":
            half ^= one
        elif gate == "Z_POW":
            if pc in by_pc:
                p = by_pc[pc]
                fired[p] = q[w[0]]
                if p in PROBES:
                    assert PROBES[p] != w[0]
                    probes[p] = q[PROBES[p]]
            else:
                assert v % U64 == 0
                fixed.append((v // U64, q[w[0]]))
        else:
            raise ValueError(gate)
    assert len(stack) == 1 and len(fired) == 33
    if residual_delta is None:
        assert q[:22] == list(xbits) and all(z == 0 for z in q[22:])
    return fixed + [(1 << 63, half)], fired, probes, taps


def target_tol(x):
    r = math.isqrt((1 << 130) // int(x))
    return ((r + 1) >> 1) & MASK, r >> 25


def signed(v):
    return (v + (1 << 63)) % U64 - (1 << 63)


def witnesses(ops, angles, pcs):
    paired = {x: x << (2*((22-x.bit_length())//2)) for x in WITNESSES}
    xs = tuple(dict.fromkeys([*WITNESSES, *(n for n in paired.values() if n<=MAX_X), 2]))
    rows = {}
    bits = [sum(((x >> j) & 1) << i for i, x in enumerate(xs)) for j in range(22)]
    fixed, fired, _, _ = transfers(ops, pcs, bits, len(xs))
    tail_fire = {}
    for depth in (1,2,3):
        C = []
        for x in xs:
            n = x << (2*((22-x.bit_length())//2))
            C.append(cubic_correction(x,n,math.isqrt(n>>4)|1,depth)[0])
        disp = [sum(((c>>j)&1)<<i for i,c in enumerate(C)) for j in range(11)]
        stats = {"signed_r8_overflow":0}
        _, tail_fire[depth], _, _ = transfers(ops,pcs,bits,len(xs),disp,stats)
        emit(kind="cubic_sample_scope", bits=depth, lanes=len(xs), native_tail_overflows=stats["signed_r8_overflow"])
    for i, x in enumerate(xs):
        target, tol = target_tol(x)
        fix = sum(v for v, b in fixed if (b >> i) & 1)
        hits = [p for p, b in fired.items() if (b >> i) & 1]
        raw = ((fix * U64 + sum(angles[p] for p in hits) + U64 // 2) // U64) & MASK
        nom = (fix - sum(1 << p for p in hits)) & MASK
        error = signed(raw - target)
        lifted = target + signed(nom - target)
        e = (22 - x.bit_length()) // 2
        G = 1 << (28 + e)
        ideal, coarse = (target + G // 2) // G, lifted // G
        parts = [G * ideal - target, G * (coarse - ideal), lifted % G, signed(raw - nom)]
        assert sum(parts) == error
        rows[x] = (lifted, target)
        if x==2:
            assert all(tuple((tail_fire[k][p]>>i)&1 for p in angles)==tuple((fired[p]>>i)&1 for p in angles)
                       for k in (1,2,3))
            emit(kind="cubic_exception", x=2, added_correction=0, paid_predicates_unchanged=True)
        if x not in WITNESSES:
            continue
        emit(kind="witness", x=x, exponent=e, grid_ticks=G, nearest_word=ideal,
             nominal_word=coarse, grid_rounding=parts[0], coarse_word_error=parts[1],
             nominal_low_bits=parts[2], angle_offsets=parts[3], error=error,
             tol=tol, margin=tol-abs(error), error_over_tol=abs(error)/tol)
        norm = x << (2*e)
        d = math.isqrt(norm>>4)|1
        for depth in (1,2,3):
            C,dw = cubic_correction(x,norm,d,depth)
            P = sum(1<<(p-28) for p in hits)
            code = max(0,min((1<<33)-1,P-(dw<<e)))
            shift = (P-code)<<28
            new_hits = [p for p in angles if code>>(p-28)&1]
            recalculated = (fix*U64+sum(angles[p] for p in new_hits)+U64//2)//U64
            tail_hits = [p for p,b in tail_fire[depth].items() if b>>i&1]
            tail_phase = (fix*U64+sum(angles[p] for p in tail_hits)+U64//2)//U64
            emit(kind="cubic_witness", x=x, magnitude_bits=depth, C=C, nominal_delta_bins=dw,
                 word_delta_ticks=shift, word_error_at_old_angles=signed(recalculated-target),
                 tail_error_at_old_angles=signed(tail_phase-target))
    for x, n in paired.items():
        if x==n or n not in rows:
            continue
        e = (22-x.bit_length())//2
        p, t = rows[x]
        pn, tn = rows[n]
        emit(kind="matched_scale", x=x, normalized_input=n,
             scaled_nominal_error=(pn-tn)<<e, exponent_dependent_ticks=p-(pn<<e),
             target_rounding_ticks=(tn<<e)-t)


def collect(ops, angles, pcs):
    import numpy as np
    B = np.empty((36, MAX_X), dtype=np.uint8)
    probes = np.empty((3, MAX_X), dtype=np.uint8)
    exact = np.empty(MAX_X, dtype=np.int64)
    nominal = np.empty_like(exact)
    tol = np.empty_like(exact)
    for start in range(0, MAX_X, 65536):
        stop = min(MAX_X, start + 65536)
        xs = np.arange(start+1, stop+1, dtype=np.uint32)
        n = len(xs)
        def unpack(mask):
            buf = mask.to_bytes((n+7)//8, "little")
            return np.unpackbits(np.frombuffer(buf, np.uint8), bitorder="little", count=n)
        xbits = [int.from_bytes(np.packbits(((xs >> j) & 1).astype(np.uint8),
                                            bitorder="little").tobytes(), "little") for j in range(22)]
        fixed, fire, pr, tapped = transfers(ops, pcs, xbits, n)
        high = np.zeros(n, dtype=np.uint64)
        for v, mask in fixed:
            high += unpack(mask).astype(np.uint64) * np.uint64(v)
        nom = high.copy()
        low = np.full(n, U64//2, dtype=np.uint64)
        for p in range(28, 61):
            b = B[p-28, start:stop] = unpack(fire[p])
            if p in pr:
                probes[p-28, start:stop] = unpack(pr[p])
            bb = b.astype(np.uint64)
            v = angles[p]
            old = low
            low = old + bb * np.uint64(v & MASK)
            high += bb * np.uint64(v >> 64) + (low < old)
            nom -= bb * np.uint64(1 << p)
        for j, mask in tapped.items():
            B[33+j, start:stop] = unpack(mask)
        tar = np.fromiter((target_tol(x)[0] for x in xs), np.uint64, count=n)
        tol[start:stop] = np.fromiter((target_tol(x)[1] for x in xs), np.int64, count=n)
        exact[start:stop] = (high - tar).view(np.int64)
        nominal[start:stop] = (nom - tar).view(np.int64)
    margin = tol - np.abs(exact)
    i = int(np.argmin(margin))
    emit(kind="baseline", inputs=MAX_X, margin=int(margin[i]), x=i+1,
         max_ratio_x=int(np.argmax(np.abs(exact)/tol))+1, transcript="zero")
    if int(margin[i]) != M0:
        raise ValueError("Zero-tape m653125 calibration disagrees with official eps")
    return B, probes, nominal, tol


def cubic_inputs(start, stop):
    import numpy as np
    xs = np.arange(start+1, stop+1, dtype=np.int64)
    e = 10 - (np.searchsorted([4**j for j in range(1,11)], xs, side="right"))
    n = xs << (2*e)
    d = (np.searchsorted(np.arange(513, dtype=np.int64)**2, n>>4, side="right")-1) | 1
    return xs,e,n,d


def packed_bits(values, width):
    import numpy as np
    return [int.from_bytes(np.packbits(((values >> j)&1).astype(np.uint8),
                                       bitorder="little").tobytes(), "little") for j in range(width)]


def cubic_columns(family, depth, B, ops, pcs):
    """Two distinct transfer contracts, both leave the original fixed phases intact.

    cubic-word: new paid readout predicates represent P'=clip(P−2^e round(128 C/d)).
    cubic-tail: modify r8 by C modulo 2048, retain earlier history, replay through
    the last physical paid rotation, and use those 33 controls in the readout.
    Both require a reversible phase-oracle implementation and a width/cost audit.
    """
    import numpy as np
    cols = {j: np.empty(MAX_X, dtype=np.uint8) for j in range(33)}
    stats = dict(readout_saturations=0, signed_r8_overflow=0, numerator_nonzero=0,
                 nominal_bin_shift_nonzero=0)
    for start in range(0, MAX_X, 65536):
        stop = min(start+65536, MAX_X)
        xs,e,n,d = cubic_inputs(start,stop)
        C, dw = cubic_correction(xs,n,d,depth)
        stats["numerator_nonzero"] += int(np.count_nonzero(C))
        stats["nominal_bin_shift_nonzero"] += int(np.count_nonzero(dw))
        if family=="cubic-word":
            P = np.zeros(stop-start, dtype=np.int64)
            for j in range(33):
                P += B[j,start:stop].astype(np.int64)<<j
            raw = P-(dw<<e)
            clipped = np.clip(raw,0,(1<<33)-1)
            stats["readout_saturations"] += int(np.count_nonzero(raw!=clipped))
            for j in range(33):
                cols[j][start:stop] = (clipped>>j)&1
        else:
            _, fire, _, _ = transfers(ops,pcs,packed_bits(xs,22),len(xs),packed_bits(C,11),stats)
            for j in range(33):
                buf = fire[28+j].to_bytes((len(xs)+7)//8,"little")
                cols[j][start:stop] = np.unpackbits(np.frombuffer(buf,np.uint8),bitorder="little",count=len(xs))
    emit(kind="cubic_contract", family=family, magnitude_bits=depth, sign_predicate="n<16d^2",
         distinct_magnitude_comparators=len(set(CUBIC_THRESHOLDS[depth])),
         numerator_step=1<<(4-depth), exceptional_x2="no arithmetic correction", **stats)
    return cols


def changes(family, bits, B, probes, nominal):
    """Return changed columns only. No 3M-row simulator is repeated across fits."""
    import numpy as np
    if bits == 0 or family == "carry":
        return {}
    if family == "live":
        return {i: B[i] ^ probes[i] for i in range(bits)}
    # Optimistic upstream bound: keep every unaffected physical nominal bit fixed.
    # As nominal coefficients are negative, the field's signed contribution is
    # -G * sum(2^j b[e+j]); clipping chooses its nearest reachable value exactly.
    updates = {}
    for e in range(11):
        lo = (1 << (2*(10-e))) - 1
        hi = min(MAX_X, (1 << (2*(11-e))) - 1)
        window = slice(lo, hi)
        G = 1 << (28+e)
        old = sum(B[e+j, window].astype(np.int64) << j for j in range(bits))
        best = np.clip(old + (nominal[window]+G//2)//G, 0, (1<<bits)-1)
        for j in range(bits):
            i = e+j
            if i not in updates:
                updates[i] = B[i].copy()
            updates[i][window] = (best >> j) & 1
    return updates


def rprice(m, count):
    if count == 0:
        return 0.
    if m <= 0:
        return None
    return count * (0.56*math.log2(count*2**64/(math.pi*m)) + 5.3)/4


def rational_solution(rows, rhs, hints):
    """Consistent exact linear system. Non-pivot coordinates use the supplied hints."""
    width = len(hints)
    equations = [[Fraction(int(a)) for a in row]+[Fraction(int(b))] for row,b in zip(rows,rhs)]
    row = 0
    pivots = []
    for j in range(width):
        pivot = next((i for i in range(row,len(equations)) if equations[i][j]), None)
        if pivot is None:
            continue
        equations[row], equations[pivot] = equations[pivot], equations[row]
        divisor = equations[row][j]
        equations[row] = [v/divisor for v in equations[row]]
        for i, line in enumerate(equations):
            if i != row and line[j]:
                factor = line[j]
                equations[i] = [a-factor*b for a,b in zip(line,equations[row])]
        pivots.append(j)
        row += 1
    if any(not any(line[:-1]) and line[-1] for line in equations):
        return None
    answer = list(hints)
    for i, j in enumerate(pivots):
        answer[j] = equations[i][-1] - sum(v*a for h,(v,a) in enumerate(zip(equations[i][:-1],answer)) if h!=j)
    return answer


def certify(B, keep, initial, tol, idx, vals, result, cap, scale):
    """Exact dual upper bound and exact cost of a rational primal over ALL rows.

    A rounded integer perturbation screens rows via the triangle inequality.
    All rows within twice the bound of its integer minimum are checked in exact
    rational arithmetic. The others cannot improve on its worst witness.
    """
    import numpy as np
    k, n = len(keep), len(idx)
    lower = result.lower
    upper = result.upper
    sysrows = []
    for h, sign in ((0,1), (n,-1)):
        for i in np.flatnonzero(result.ineqlin.residual[h:h+n] * scale <= 2):
            x = idx[i]
            coeff = [int(sign*v) for v in vals[i]]+[1]
            sysrows.append((coeff, int(tol[x]-sign*initial[x]),
                            -result.ineqlin.marginals[h+i],
                            abs(result.ineqlin.residual[h+i])*scale, ["input",int(x)+1,sign]))
    for j in range(k):
        for sign, item in ((-1, lower), (1, upper)):
            if item.residual[j]*scale <= 2:
                coeff = [0]*(k+1)
                coeff[j] = sign
                sysrows.append((coeff, cap, -sign*item.marginals[j], abs(item.residual[j])*scale, ["box",int(keep[j]),sign]))
    dual = None
    selected = []
    for threshold in (1e-8,1e-11,0.):
        selected = [row for row in sysrows if row[2]>threshold]
        if not selected:
            continue
        dual = rational_solution(zip(*(r[0] for r in selected)),[0]*k+[1],
                                 [Fraction(float(r[2])).limit_denominator(10**7) for r in selected])
        if dual is not None and all(v>=0 for v in dual):
            break
        dual = None
    dual_bound = None if dual is None else sum(y*r[1] for y,r in zip(dual,selected))
    ordered = sorted(sysrows, key=lambda r:(-int(r[2]>1e-11),r[3]))
    hints = [Fraction(float(v*scale)).limit_denominator(10**6) for v in result.x]
    # A nearly tight row can be a slack inequality. Progressively remove those
    # rows if the numerically active system is inconsistent over the rationals.
    primal = None
    for max_slack in (1e-4, 1e-6, 0.):
        active = [r for r in ordered if r[3]<=max_slack or r[2]>1e-11]
        primal = rational_solution([r[0] for r in active],[r[1] for r in active],hints)
        if primal is not None and all(abs(v)<=cap for v in primal[:-1]):
            break
        primal = None
    record = {"exact_dual_upper_ticks":None if dual_bound is None else str(dual_bound),
              "exact_continuous_optimum":False}
    if dual is not None:
        record["dual_support"] = [[row[4],str(y)] for row,y in zip(selected,dual) if y]
    if primal is None:
        return record, []
    delta = primal[:-1]
    nearest = [round(v) for v in delta]
    diffs = [v-w for v,w in zip(delta,nearest)]
    radius = sum(abs(v) for v in diffs)
    err = initial.copy()
    for j, v in zip(keep,nearest):
        if v:
            err += B[j].astype(np.int64)*v
    approx_margin = tol - np.abs(err)
    limit = int(approx_margin.min()) + math.ceil(2*radius)
    near = np.flatnonzero(approx_margin <= limit)
    den = math.lcm(*(v.denominator for v in diffs))
    nums = [int(v*den) for v in diffs]
    lo = None
    worst = []
    for i in near:
        diff = sum(v for j,v in zip(keep,nums) if B[j,i])
        m = int(tol[i])*den - abs(int(err[i])*den + diff)
        if lo is None or m<lo:
            lo = m
            worst = [int(i)]
        elif m==lo and len(worst)<64:
            worst.append(int(i))
    lb = Fraction(lo,den)
    if dual_bound is not None and lb>dual_bound:
        raise ArithmeticError("Invalid LP bounds")
    record.update(exact_primal_full_margin_ticks=str(lb), exact_continuous_optimum=(lb==dual_bound),
                  rational_full_worst_x=worst[0]+1, rational_tight_rows=len(near),
                  rational_corrections_ticks=[str(v) for v in delta])
    return record, worst


def fit(B, initial, tol, keep, max_rounds, rational):
    """Cutting planes. All-input integer replay prices the returned dyadic angles.

    The LP at fixed winding uses a bounded +/-2^45 tick trust region for each
    correction. Its active-set optimum upper-bounds the continuous full LP in
    this same box. Report the numerical LP gap separately from exact integer margin.
    """
    import numpy as np
    from scipy.optimize import linprog
    scale = 2.0**28
    cap = 1 << 45
    k = len(keep)
    def minima(a, count):
        return np.argpartition(a, count-1)[:count]
    active = np.unique(np.r_[minima(tol-abs(initial), 256), np.array(WITNESSES)-1,
                             np.linspace(0, MAX_X-1, 512, dtype=np.int64)])
    best, best_delta, best_x, upper = -2**62, None, None, float("inf")
    certificate = {}
    for step in range(1, max_rounds+1):
        vals = B[np.ix_(keep, active)].T.astype(np.float64)
        n = len(active)
        A = np.column_stack((np.vstack((vals, -vals)), np.ones(2*n)))
        rhs = np.r_[tol[active]-initial[active], tol[active]+initial[active]]/scale
        res = linprog([0]*k+[-1], A_ub=A, b_ub=rhs,
                      bounds=[(-cap/scale, cap/scale)]*k+[(None, None)], method="highs",
                      options={"primal_feasibility_tolerance": 1e-9,
                               "dual_feasibility_tolerance": 1e-9})
        if not res.success:
            raise RuntimeError(res.message)
        upper = min(upper, float(res.x[-1]*scale))
        delta = np.rint(res.x[:k]*scale).astype(np.int64)
        err = initial.copy()
        for j, v in zip(keep, delta):
            if v:
                err += B[j].astype(np.int64) * v
        margin = tol - np.abs(err)
        ix = int(np.argmin(margin))
        if int(margin[ix]) > best:
            best, best_x, best_delta = int(margin[ix]), ix+1, delta.copy()
        extra = []
        if rational and (upper-best<=k+2 or step==max_rounds):
            certificate, extra = certify(B, keep, initial, tol, active, vals, res, cap, scale)
            if certificate["exact_continuous_optimum"]:
                break
        if upper-best<=k+2 and not rational:
            break
        nxt = np.unique(np.concatenate([active, minima(margin,384), np.asarray(extra,dtype=np.int64)]))
        if len(nxt) == len(active):
            break
        active = nxt
    return dict(margin=best, worst_x=best_x, delta=[int(v) for v in best_delta],
                rounds=step, active_rows=len(active), lp_upper_ticks_numerical=upper,
                upper_minus_integer_ticks=upper-best, near_optimal_within_ticks=k+2,
                near_optimal=(upper-best<=k+2), **certificate)


def search(args, ops, angles, pcs):
    import numpy as np
    B, probes, nominal, tol = collect(ops, angles, pcs)
    # Refit on integer ticks, starting at the exactly representable nominal powers.
    # Use the small pre-existing offsets as the center for the trust region.
    center = np.array([signed((angles[p]+U64//2)//U64)+(1<<p) for p in range(28,61)], np.int64)
    base_cost = rprice(M0, 33)
    drop_p = sorted(set(int(v) for v in args.drop_powers.split(",")))
    if not drop_p or min(drop_p)<28 or max(drop_p)>43:
        raise ValueError("Select candidate dropped powers between 28 and 43 (low-digit fixed winding)")
    for family, depth in [("base", 0)]+[(f, d) for f in args.families.split(",") for d in (1,2,3)]:
        if family not in {"base", "live", "oracle", "carry", "cubic-word", "cubic-tail"}:
            raise ValueError(family)
        conditional = family in {"oracle","cubic-word","cubic-tail"}
        mods = (cubic_columns(family, depth, B, ops, pcs) if family.startswith("cubic-")
                else changes(family, depth, B, probes, nominal))
        initial = nominal.copy()
        original = {j: B[j].copy() for j in mods}
        for j, col in mods.items():
            initial -= (col.astype(np.int64)-B[j]) * (1<<(28+j))
            B[j] = col
        for j, off in enumerate(center):
            initial += B[j].astype(np.int64)*off
        for ndrop in (0, 1, 2):
            for drop in combinations(drop_p, ndrop):
                err = initial.copy()
                for p in drop:
                    j = p-28
                    err += B[j].astype(np.int64)*((1<<p)-center[j])
                keep = [j for j in range(33) if 28+j not in drop]
                if family=="carry":
                    keep.extend(range(33,33+depth))
                # Quickly certify failure on the bounded fixed sheet even when
                # a carry changes a high phase digit in the native-tail transplant.
                upper = int((tol-np.abs(err)).min()) + len(keep)*(1<<45)
                if upper<=0:
                    emit(kind="box_infeasible", family=family, bits=depth, drops=list(drop),
                         full_input_upper_ticks=upper, applied_to="fixed-winding correction box")
                    continue
                result = fit(B, err, tol, keep, args.rounds, args.exact_lp)
                ticks = [int((-2**(28+j)+center[j] if j<33 else 0)+v) for j,v in zip(keep,result.pop("delta"))]
                # Correct pricing if the LP also chose an exact T/Clifford/identity.
                nrot = sum(t % (1<<61) != 0 for t in ticks)
                extra_t = sum(t % (1<<61)==0 and t % (1<<62)!=0 for t in ticks)
                rot = rprice(result["margin"], nrot) if nrot else 0.
                budget = None if rot is None or result["margin"]<=0 else base_cost - rot - extra_t/4
                arithmetic = args.compute_teq[depth-1] if conditional and args.compute_teq else (
                    None if conditional else 0.)
                net = None if budget is None or arithmetic is None else budget-arithmetic
                emit(kind="full_fit", family=family, bits=depth, drops=list(drop),
                     rotation_count=nrot, added_exact_T=extra_t,
                     integer_angle_ticks_by_pc={pcs[j+28]:t for j,t in zip(keep,ticks) if j<33},
                     inserted_carry_rotations=[dict(pc=TAPS[j-33][0], wire=TAPS[j-33][1], ticks=t)
                                               for j,t in zip(keep,ticks) if j>=33],
                     full_input_zero_tape=True, physical_control_independence_proven=(not conditional),
                     official_verification=False,
                     width_assumption=36, baseline_rotation_teq=base_cost, rotation_teq=rot,
                     break_even_incremental_arithmetic_teq=budget, incremental_arithmetic_teq=arithmetic,
                     projected_saving_teq=net, projected_saving_score=None if net is None else 36*net,
                     projected_absolute_gate_b_empty=None if net is None else GATE_B_EMPTY-36*net,
                     cost_basis=("conditional reversible precision logic, including x=2 bypass, comparisons, carry propagation, scratch, and inverse/phase repair; synthesis unpriced unless supplied" if conditional
                                 else "existing divider carry controls, 0 added Toffolis, extra phases priced above"
                                 if family=="carry" else "same wires and two CX per surviving live XOR, zero added Toffolis"),
                     **result)
        for j, col in original.items():
            B[j] = col


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kmx", type=Path)
    ap.add_argument("--full", action="store_true", help="perform Kaggle CPU full-domain fits")
    ap.add_argument("--families", default="carry,live,oracle,cubic-word,cubic-tail")
    ap.add_argument("--drop-powers", default="28,29", help="candidate low powers; all single/pair subsets")
    ap.add_argument("--exact-lp", action="store_true", help="recover exact rational bounds and continuous optima when their certificates agree")
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--compute-teq", type=float, nargs=3,
                    help="conditional compute+reverse+repair costs per shot for 1,2,3 magnitude bits in a conditional family at 36Q (select that family in isolation)")
    a = ap.parse_args()
    if a.rounds < 1:
        ap.error("--rounds must be positive")
    path = a.kmx
    if path is None:
        path = next((p/KM for p in Path(__file__).resolve().parents if (p/KM).is_file()),None)
    if path is None:
        ap.error("--kmx must point to the pinned KMX")
    ops, angles, pcs = parse(path)
    check_control_independence(ops, pcs)
    witnesses(ops, angles, pcs)
    if a.full:
        search(a, ops, angles, pcs)


if __name__ == "__main__":
    main()

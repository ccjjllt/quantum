"""Audit the archived fixed-word chemistry loader family. Python 3.12, numpy, native kickmix."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from io import BytesIO

import kickmix as km
import numpy as np


def table(x):
    return int.from_bytes(np.packbits(x, bitorder="little").tobytes(), "little")


def insert(basis, v):
    while v:
        h = v.bit_length() - 1
        if h not in basis:
            basis[h] = v
            return True
        v ^= basis[h]
    return False


def rank(vs):
    basis = {}
    return sum(insert(basis, v) for v in vs)


def independent_ids(vs):
    basis = {}
    return [i for i, v in enumerate(vs) if insert(basis, v)]


def xor_selected(vs, mask):
    r = 0
    while mask:
        b = mask & -mask
        r ^= vs[b.bit_length() - 1]
        mask ^= b
    return r


def gates(path):
    c = km.Circuit.from_file(path, format="kmb")
    if c.num_qubits > 128:
        raise ValueError("loader exceeds the qubit cap")
    qregs, names, ops = {}, {}, []
    for line in str(c).splitlines():
        t = line.split()
        if t[0] == "REGISTER":
            names[t[1]] = t[2].strip('"')
        elif t[0] == "APPEND_TO_REGISTER":
            qregs.setdefault(t[2], []).append(int(t[1][1:]))
        else:
            ops.append(t)
    regs = {names[name]: ids for name, ids in qregs.items()}
    return c.num_qubits, regs["selection"], sum((regs[f"word_{j}"] for j in range(5)), []), ops


def evaluate(program, old, expected, addresses, ones):
    # Each bit represents one reachable address. Every fresh HMR outcome is an
    # independent variable. Only Z and CZ may be classically controlled here.
    n, sel, words, ops = program
    vals, symbols = [0] * n, [0] * n
    for a, q in enumerate(sel):
        vals[q] = table((addresses >> a) & 1)
    for q, col in zip(words, old, strict=True):
        vals[q] = col
    controls, values, types = [], [], []
    debt = {}
    for t in ops:
        op = t[0]
        qs = [int(s[1:]) for s in t[1:] if s.startswith("q")]
        if "if" in t and op not in ("Z", "CZ"):
            raise ValueError(f"unsupported conditioned operation {op}")
        if op == "HMR":
            q, = qs
            assert debt.get(t[2], 0) == 0, "unpaid phase at measurement-bit overwrite"
            debt[t[2]] = vals[q]
            vals[q] = symbols[q] = 0
        elif op in ("Z", "CZ"):
            bit = t[-1] if "if" in t else None
            if bit is not None and bit not in debt:
                raise ValueError("phase controlled by unassigned bit")
            phase = vals[qs[0]] if op == "Z" else vals[qs[0]] & vals[qs[1]]
            debt[bit] = debt.get(bit, 0) ^ phase
        elif op == "CCX":
            a, b, c = qs
            controls.append((vals[a], vals[b]))
            values.append(vals[a] & vals[b])
            types.append(c in words)
            vals[c] ^= values[-1]
            symbols[c] ^= 1 << (len(values) - 1)
        elif op == "CX":
            a, b = qs
            vals[b] ^= vals[a]
            symbols[b] ^= symbols[a]
        elif op == "X":
            q, = qs
            vals[q] ^= ones
        elif op == "SWAP":
            a, b = qs
            vals[a], vals[b] = vals[b], vals[a]
            symbols[a], symbols[b] = symbols[b], symbols[a]
        else:
            raise ValueError(f"unsupported opcode {op}")
    assert not any(debt.values()), "unpaid final phase"
    assert all(vals[q] == table((addresses >> i) & 1) for i, q in enumerate(sel))
    assert not any(vals[q] for q in set(range(n)) - set(words) - set(sel))
    assert [vals[q] for q in words] == expected
    masks = [sum(((symbols[q] >> j) & 1) << i for i, q in enumerate(words))
             for j in range(len(values))]
    return controls, values, types, masks


def cross_columns(t, regs):
    # Double-centered column, as a bitset on banks 1..75 (bank 0 is the anchor).
    return [sum((((t >> (16*b+l)) ^ (t >> (16*b)) ^ (t >> l) ^ t) & 1) << (b-1)
                for b in range(1, 76)) for l in regs]


def pack_cols(cols):
    return sum(v << (75*i) for i, v in enumerate(cols))


def relations(vs):
    piv = {}
    out = []
    for j, v in enumerate(vs):
        label = 1 << j
        while v:
            h = v.bit_length() - 1
            if h not in piv:
                piv[h] = v, label
                break
            row, support = piv[h]
            v ^= row
            label ^= support
        if not v:
            out.append(label)
    return out


def quotient_profile(p):
    # x0 and x1 restricted to nonzero 3-bit low addresses, in 1..7 order.
    for row in (0x55, 0x55 ^ 0x66):
        if p & (1 << (row.bit_length()-1)):
            p ^= row
    return p


def projected_deletions(controls, tags, masks):
    planes = []
    for cs, tag, mask in zip(controls, tags, masks):
        if not tag:
            continue
        vv = []
        for col in cs:
            low = col & 255
            y = quotient_profile((low ^ (255 if low & 1 else 0)) >> 1)
            vv.append(sum(mask << (35*i) for i in range(7) if y >> i & 1))
        planes.append(vv)
    counts = Counter(rank(v for j, vs in enumerate(planes) if j != drop for v in vs)
                     for drop in range(len(planes)))
    print("lo3 leave-one-out ranks modulo x0,x1", dict(counts))


def dead_slots(w, edges):
    # Tree order introduces one fresh orbital per rotation, amplitude initially
    # supported on orbital zero. Sine and cosine zeros are exact modulo 64.
    alive = np.zeros((len(w), 76), dtype=bool)
    alive[:, 0] = True
    dead = np.zeros_like(w, dtype=bool)
    for i, (p, c) in enumerate(edges):
        assert not np.any(alive[:, c])
        parent = alive[:, p].copy()
        dead[:, i] = ~parent
        alive[:, c] = parent & (w[:, i] % 64 != 0)
        alive[:, p] = parent & (w[:, i] % 64 != 32)
    return dead


def class_checks(controls, masks, tags, vals, deltas, dead):
    pfs = [cs for cs, tag in zip(controls, tags) if tag]
    ms = [m for m, tag in zip(masks, tags) if tag]
    O = [ms[i] for i in independent_ids(ms)]
    assert len(O) == 24
    width = 35
    for l, start, home, other in ((6,74,124,125), (8,78,125,124)):
        groups = [sum(((vals[start+i] >> (16*b+l)) & 1) << i for i in range(4))
                  for b in range(76)]
        vertices = (1,2,4,8,0)
        def observed(b):
            return sum((((v >> (16*b+l)) ^ (v >> (16*b))) & 1) << i
                       for i,v in enumerate(deltas))
        shifts = []
        for v in vertices:
            a = groups.index(v) * 16
            shifts.append([(((u >> a) ^ (u >> (a+l))) & 1,
                            ((w >> a) ^ (w >> (a+l))) & 1) for u,w in pfs])
        def linear(i,b):
            z = 0
            for ((u,w), (dx,dy), mask) in zip(pfs, shifts[i], ms):
                if (((u >> (16*b)) & dy) ^ ((w >> (16*b)) & dx)) & 1:
                    z ^= mask
            return z
        intercepts = [observed(groups.index(v)) ^ linear(i,groups.index(v))
                      for i,v in enumerate(vertices)]
        polar = {}
        for i in range(5):
            for j in range(i):
                polar[j,i] = 0
                for ((x,y),(u,v),mask) in zip(shifts[i],shifts[j],ms):
                    if (x & v) ^ (y & u):
                        polar[j,i] ^= mask
        affine_errors = polar_errors = 0
        for b,p in enumerate(groups):
            subset = [i for i in range(4) if p >> i & 1]
            if not (len(subset) & 1):
                subset.append(4)
            guess = 0
            for i in subset:
                guess ^= intercepts[i] ^ linear(i,b)
            affine_errors += guess != observed(b)
            for i in subset:
                for j in subset:
                    if j < i:
                        guess ^= polar[j,i]
            polar_errors += guess != observed(b)
        assert not polar_errors
        print("low, errors without/with polar correction",l,affine_errors,polar_errors)
        for pattern in (1,2,4):
            banks = [b for b in range(76) if groups[b] == pattern]
            def pack(rows):
                return sum(v << (i*width) for i,v in enumerate(rows))
            ys = [sum((((v >> (16*b+l)) ^ (v >> (16*b))) & 1) << i
                      for i,v in enumerate(deltas)) for b in banks]
            rhs = pack([y ^ ys[0] for y in ys])
            results = []
            for n, native in ((43,False), (83,False), (124,False), (124,True)):
                quot = [ms[home],ms[126]] if native else ms[n:]
                piv = {}
                for i in range(len(banks)):
                    for q in quot:
                        insert(piv, q << (width*i))
                for q in O:
                    insert(piv, pack([q] * len(banks)))
                def col(g, ctrl):
                    return pack([ms[g] if (ctrl >> (16*b)) & 1 else 0 for b in banks])
                for j in range(n):
                    for ctrl in pfs[j]:
                        insert(piv, col(j, ctrl))
                if native:
                    insert(piv, col(other,pfs[other][0]))
                assert not insert(piv,rhs)
                dim = len(O)*len(banks)
                hard = dim - len(piv)
                for i,b in enumerate(banks):
                    a = 16*b+l
                    for s in range(5):
                        if dead[a,55+s] or dead[a,60+s]:
                            for h in (0x04,0x08,0x10,0x60):
                                insert(piv, h << (width*i+7*s))
                results.append((hard,dim-len(piv)))
            print("low, pattern, fixed/free-word syndrome dimensions (7,14,21,22)",
                  l,pattern,results)


def batch12(deltas, vals, word_target, masks):
    regs = [l for l in range(1, 16) if l not in (6, 8)]
    raw = [cross_columns(v, regs) for v in deltas]
    selected = independent_ids(map(pack_cols, raw))
    T = [raw[i] for i in selected]
    products = [cross_columns(v, regs) for v, is_prod in zip(vals, word_target) if is_prod]
    # Increment each contraction using the unique low bit flipped in Gray order.
    rows = T + products[:43]
    transposed = list(zip(*rows))
    running = [0] * len(rows)
    old_f = 0
    drops, extensions = [], []
    for n in range(1, 1 << len(regs)):
        f = n ^ (n >> 1)
        i = (old_f ^ f).bit_length() - 1
        running = [v ^ w for v, w in zip(running, transposed[i])]
        old_f = f
        tf, pf = running[:len(T)], running[len(T):]
        rt, rf = rank(tf), rank(pf)
        dim_k = len(T) + rf - rank(running)
        if rt < len(T):
            drops.append((hex(f), rt))
        if dim_k > 8:
            extensions.append((hex(f), rf, pf.count(0), dim_k))
    print("batch 12 rank drops, block-1 extensions", drops, extensions)
    for f in (0x69f, 0x9fe, 0x1aff, 0xfa3):
        d = [xor_selected(p, f) for p in products]
        print(hex(f), "prefix ranks (43,83)", rank(d[:43]), rank(d[:83]),
              "block2/3 annihilated", not any(d[43:83]), not any(d[83:124]))
    paired = [xor_selected(row, f) for f in (0x69f, 0x9fe) for row in T]
    rels = relations(paired)
    q = 0x165f
    first_flag = relations([xor_selected(row, q) for row in T])
    m = len(T)
    first_flag += [part for r in rels for part in (r & ((1 << m)-1), r >> m)]
    plane_masks = [sum(((mask >> bit) & 1) << i for i, bit in enumerate(selected))
                   for mask, is_prod in zip(masks, word_target) if is_prod]
    tail = plane_masks[43:124]
    assert rank(first_flag) == 8 and rank(tail) == 16
    assert all((r & mask).bit_count() % 2 == 0 for r in first_flag for mask in tail)
    print("paired low relation dimension, recovered first flag dimension", len(rels), rank(first_flag))
    for off, l in ((74, 6), (78, 8)):
        p = [sum(((vals[off+i] >> (16*b+l)) & 1) << i for i in range(4))
             for b in range(76)]
        print("low", l, "histogram", [p.count(i) for i in range(16)],
              "odd bank", [b for b, v in enumerate(p) if v == 7])


SPECIAL = {2:(5,13), 3:(7,3), 4:(3,7), 6:(4,11), 8:(11,4),
           9:(13,7), 10:(7,6), 12:(6,8), 13:(11,3), 14:(6,9)}


def terminal_screen(cols, controls, vals, tags, masks, deltas):
    regular = [l for l in range(1,16) if l not in cols]
    pc = [pair for pair,tag in zip(controls,tags) if tag]
    z = [v for v,tag in zip(vals,tags) if tag]
    s = [m for m,tag in zip(masks,tags) if tag]
    kinds = [rank(cross_columns(v,regular)) for v in z]
    O = [s[i] for i in independent_ids(s)]
    totals = {}
    for drop in (i for i,r in enumerate(kinds) if r==0):
        quot = [s[i] for i,r in enumerate(kinds) if r<2 and i!=drop]
        feasible = 0
        for t,l in enumerate(cols):
            patterns = [sum(((vals[74+4*t+i] >> (16*b+l)) & 1) << i for i in range(4))
                        for b in range(76)]
            for pat in (1,2,4):
                banks = [b for b in range(76) if patterns[b] == pat]
                ys = [sum((((v >> (16*b+l)) ^ (v >> (16*b))) & 1) << i
                          for i,v in enumerate(deltas)) for b in banks]
                rhs = sum((y ^ ys[0]) << (35*i) for i,y in enumerate(ys))
                piv = {}
                for i,b in enumerate(banks):
                    for m in quot:
                        insert(piv,m << (35*i))
                for m in O:
                    insert(piv, sum(m << (35*i) for i in range(len(banks))))
                for j,r in enumerate(kinds):
                    if r != 2:
                        continue
                    for u in pc[j]:
                        insert(piv, sum(s[j] << (35*i) for i,b in enumerate(banks)
                                        if (u >> (16*b)) & 1))
                feasible += not insert(piv,rhs)
        totals[drop] = feasible
    return totals


def block_bounds(deltas, vals, masks, tags, controls, old, x, ones):
    regs = [l for l in range(1,16) if l not in (6,8)]
    prods = [(cross_columns(v,regs),m,cs) for v,m,tag,cs in zip(vals,masks,tags,controls)
             if tag]
    for start,end in ((0,43),(43,83),(83,124)):
        bank, cells = [], []
        for cols, m, _ in prods[start:end]:
            a,b = [cols[i] for i in independent_ids(cols)]
            bank.extend((a,b))
            lf = (0,a,b,a^b)
            bits = [lf.index(v) for v in cols]
            for k in (1,2):
                cells.append(sum(m << (35*i) for i,c in enumerate(bits) if c & k))
        assert rank(cells) == 2*(end-start)
        kernel = relations(bank)
        vectors = [0]
        for g in kernel:
            vectors += [v ^ g for v in vectors]
        pair_bits = sum(1 << (2*i) for i in range(end-start))
        supports = [(v|(v>>1)) & pair_bits for v in vectors[1:]]
        distance = min((s|t).bit_count() for i,s in enumerate(supports) for t in supports[:i])
        print("block, minimum touched planes with outside fixed", (start,end),distance)
    free = [ones] + x + [xor_selected(old,c) for c in relations(deltas)]
    for cut in (83,86,87,88):
        remaining = [v for _,_,cs in prods[cut:] for v in cs]
        print("cut, suffix control dimension modulo free",cut,rank(free+remaining)-rank(free))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--candidate", type=Path,
                        help="check a directory of replacement KMBs against these frozen words")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run without Python's -O option so certificate assertions are active")
    with ZipFile(args.archive) as z, TemporaryDirectory() as tmp:
        with np.load(BytesIO(z.read("dfthcsos/submission.npz"))) as fac:
            w = fac["angle_words"]
            dead = dead_slots(w, fac["tree_edges"])
        assert w.shape == (1219, 75)
        print("angle words SHA-256 (int64 LE)", sha256(w.astype("<i8").tobytes()).hexdigest())
        address = np.arange(len(w))
        ones = (1 << len(w)) - 1
        x = [table((address >> i) & 1) for i in range(11)]
        old = [0] * 35
        total = 0
        layout = None
        for k in range(15):
            name = f"angle_k_{k}.kmb"
            if args.candidate:
                path = args.candidate / name
            else:
                path = Path(tmp) / name
                path.write_bytes(z.read(f"dfthcsos/{name}"))
            program = gates(path)
            if layout is None:
                layout = program[1:3]
                assert len(layout[0]) == 11 and len(layout[1]) == 35
                assert len(set(layout[0] + layout[1])) == 46
            assert program[1:3] == layout
            new = [table((w[:,5*k+j] >> i) & 1) for j in range(5) for i in range(7)]
            controls, vals, tags, masks = evaluate(program, old, new, address, ones)
            evaluate(program, new, old, address, ones)
            if args.candidate:
                print(k, "Toffolis", len(vals), "qubits", program[0])
                total += len(vals)
                old = new
                continue
            free = [ones] + x + old + [v for v, tag in zip(vals, tags) if not tag]
            prod = [v for v, tag in zip(vals, tags) if tag]
            readout = [v for v, tag in zip(masks, tags) if tag]
            print(k, "CCX, products, independent mod free, distinct nonzero masks",
                  len(vals), len(prod), rank(free+prod)-rank(free), len(set(readout)-{0}))
            if k in (1,5,7,11):
                inv = [old[j+5] ^ old[j+6] for j in range(0,35,7)]
                assert inv == [new[j+5] ^ new[j+6] for j in range(0,35,7)]
                print("low4 invariants", [hex(v & 65535) for v in inv])
                assert all(v == sum((v & 65535) << i for i in range(0,len(w),16)) & ones
                           for v in inv)
                # Each low-3 profile is the low truth byte up to a bank constant.
                cnt = Counter()
                for pair, tag in zip(controls, tags):
                    if tag:
                        for v in pair:
                            profiles = {(u ^ (255 if u & 1 else 0))
                                        for b in range(len(w)//8) for u in [(v >> (8*b)) & 255]}
                            cnt[len(profiles)] += 1
                print("number of centered low profiles per product control", dict(cnt))
                projected_deletions(controls, tags, masks)
            deltas = [a ^ b for a,b in zip(old,new)]
            if k in SPECIAL:
                print('frozen class terminal deletion: passed out of six per terminal',
                      terminal_screen(SPECIAL[k], controls, vals, tags, masks, deltas))
            if k == 12:
                batch12(deltas, vals, tags, masks)
                class_checks(controls, masks, tags, vals, deltas, dead)
                block_bounds(deltas, vals, masks, tags, controls, old, x, ones)
            total += len(vals)
            old = new
        print("Toffolis/pass", total, "both directions/all HMR outcomes checked")


if __name__ == "__main__":
    main()

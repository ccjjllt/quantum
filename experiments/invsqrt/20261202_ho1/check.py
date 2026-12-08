"""Small bit-sliced replay, with an explicit Kaggle-only all-ACC option."""
import argparse
import random
from hashlib import sha256
from pathlib import Path
from generate import ACC, FWD, INV, PIN, fresh, patch, rows

N = 2048
ONE = (1 << N) - 1
SRC = tuple(range(5, 15)) + (26,)
CLEAN = (22, 23, 24, 27, 34, 35)
ANGLES = {"0.25": 1, "0.5": 2, "1.5": 6, "1.75": 7}

def pack(values, nbits):
    # int.from_bytes avoids a long sequence of shifts on growing integers.
    planes = [bytearray(N // 8) for _ in range(nbits)]
    for lane, val in enumerate(values):
        for k, buf in enumerate(planes):
            buf[lane // 8] |= (val >> k & 1) << (lane % 8)
    return [int.from_bytes(v, "little") for v in planes]

def run(lines, q, b, phase, coins):
    stack = [ONE]
    def add(mask, angle):
        for k in range(3):
            if angle >> k & 1:
                c = mask
                for j in range(k, 3):
                    phase[j], c = phase[j] ^ c, phase[j] & c
    for line in lines:
        w = line.split()
        op, mask = w[0], stack[-1]
        if len(w) > 2 and w[-2] == "if":
            mask &= b.get(int(w[-1][1:]), 0)
            w = w[:-2]
        if op == "PUSH_CONDITION":
            stack.append(mask)
        elif op == "POP_CONDITION":
            stack.pop()
        elif op == "BIT_INVERT":
            bit = int(w[1][1:])
            b[bit] = b.get(bit, 0) ^ mask
        elif op == "HMR":
            j, bit = [int(s[1:]) for s in w[1:]]
            coin = coins[bit] & mask
            phase[2] ^= q[j] & coin
            b[bit] = (b.get(bit, 0) & ~mask) | coin
            q[j] &= ~mask
        elif op == "Z_POW":
            add(q[int(w[1][1:])] & mask, ANGLES[w[2]])
        else:
            wires = [int(s[1:]) for s in w[1:]]
            if op in ("X", "CX", "CCX"):
                for j in wires[:-1]:
                    mask &= q[j]
                q[wires[-1]] ^= mask
            elif op in ("Z", "CZ", "CCZ"):
                for j in wires:
                    mask &= q[j]
                phase[2] ^= mask
            else:
                raise ValueError(line)
    assert len(stack) == 1

def main(path, exhaustive):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == PIN
    old = raw.decode("ascii").splitlines()
    new = patch(raw).decode("ascii").splitlines()
    # Four insertions of six gates, a variable number of midsection deletions,
    # and four six-line inverse deletions. Use the pinned suffix to find cuts.
    mid_drop = sum(line.startswith("BIT_INVERT b47") and
                   line.split()[-1] in {"b243", "b248", "b255", "b260"}
                   for line in old[9663:9997])
    offset = 24 - mid_drop
    pairs = [(old[s:e] for s, e in (FWD, INV)),
             (new[FWD[0]:FWD[1]+24], new[INV[0]+offset:INV[1]+offset-24])]
    pairs[0] = tuple(pairs[0])
    rng = random.Random(190207)
    src = pack(range(N), 11)
    values = [sum(rows(s)) for s in range(N)]
    print("F range / distinct", min(values), max(values), len(set(values)))
    assert (min(values), max(values), len(set(values))) == (30, 225, 175)
    # Expected affine exit expressed directly in the initial source bits.
    folded = [ONE ^ src[i] ^ src[7] for i in range(7)]
    folded += [ONE ^ src[7] ^ src[8], ONE ^ src[8] ^ src[9], src[9] ^ src[10], src[10]]
    for acc in ([None, *range(256)] if exhaustive else [None, 0]):
        words = [rng.randrange(256) if acc is None else acc for _ in range(N)]
        reg = [rng.getrandbits(N) for _ in range(36)]
        for j in (*CLEAN, 30):
            reg[j] = 0
        for j, v in zip(SRC + ACC, src + pack(words, 8)):
            reg[j] = v
        forward = reg.copy()
        for j, v in zip(SRC + ACC + (24,), folded + pack([a+v for a,v in zip(words, values)], 9)):
            forward[j] = v
        coins = {int(l.split()[2][1:]): rng.getrandbits(N)
                 for body in pairs[0] for l in body if l.startswith("HMR ")}
        for b in [*range(243,274), *range(1691,1699)]:
            coins[fresh(b)] = coins[b]
        for f, inv in pairs:
            q, bits, phase = reg.copy(), {}, [0, 0, 0]
            run(f, q, bits, phase, coins)
            assert q == forward, "forward basis map"
            run(inv, q, bits, phase, coins)
            assert q == reg, "inverse basis map"
            assert not any(phase), "uncancelled matched phase"
    print("Passed", 257 if exhaustive else 2, "batches of 2048 lanes with independent HMR coins.")
    print("Replacement SHA-256", sha256(patch(raw)).hexdigest())

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--kaggle-all-acc", action="store_true")
    args = p.parse_args()
    main(args.source, args.kaggle_all_acc)

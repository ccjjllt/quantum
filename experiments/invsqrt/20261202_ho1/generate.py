from pathlib import Path
from hashlib import sha256
import re
import sys

PIN = "d4da52f7c7c6828693a46a36a802ac061a919356c61fbcf62165a8ed171dab73"
FWD, INV = (5642, 6279), (24518, 25806)
ACC = (29, 25, 31, 0, 1, 2, 3, 4)
# At each HMR, (source digit v, incoming c, output low sum y).
LOCAL = {243: (5, 27, 29), 248: (6, 34, 29),
         255: (7, 23, 29), 260: (9, 8, 29)}
BIT = re.compile(r"\bb(\d+)\b")
def fresh(b):
    return 3200 + b - 243 if b < 274 else 3231 + b - 1691

def rows(src):
    t = src >> 10
    B = [(src >> i & 1) ^ t for i in range(10)]
    def fold(v):
        k = len(v) - 1
        return [x ^ (1 ^ v[k]) for x in v[:k]]
    C, D = fold(B), fold(fold(B))
    E = fold(D)
    def le(v):
        return sum(x << i for i, x in enumerate(v))
    def maj(a, b, c):
        return c ^ ((a ^ c) & (b ^ c))
    a, b, c = C[0], 1 ^ C[1] ^ C[8], 1 ^ C[2] ^ C[7]
    d, e = 1 ^ C[3] ^ C[6], 1 ^ C[4] ^ C[5]
    k = maj(1 ^ C[0] ^ C[8], 1 ^ C[1] ^ C[7], 1 ^ C[2] ^ C[6])
    x, y, z = E[4:7]
    h, g, j = B[9], C[8], D[7]
    return (le(B[:6]) + maj(a, b, c),
            le(C[1:7]) + maj(a ^ b ^ c, d, e),
            le(D[2:8]) + maj(a ^ b ^ c ^ d ^ e, k, 1 ^ C[3] ^ C[5]),
            E[3] + 3 + 5*z + (1 + 2*z)*(x + 2*y),
            12 + (1 - 2*t)*h*(1 + g + g*j))

def patch(raw):
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("expected the pinned m653125 KMX")
    lines = raw.decode("ascii").splitlines()
    coins = set(range(243, 274)) | set(range(1691, 1699))
    def rename(line):
        def sub(m):
            b = int(m[1])
            return "b" + str(fresh(b)) if b in coins else m[0]
        return BIT.sub(sub, line)
    out, dropped, i = [], [], 0
    while i < len(lines):
        line = lines[i]
        if FWD[0] <= i < FWD[1]:
            out.append(rename(line))
            if line.startswith("HMR"):
                b = int(line.split()[2][1:])
                if b in LOCAL:
                    v, c, y = LOCAL[b]
                    # maj = c xor (v xor c)*(y xor v)
                    guard = f" if b{fresh(b)}"
                    tmp = [f"CX q{v} q{y}", f"CX q{c} q{v}"]
                    out += tmp + [f"Z q{c}" + guard, f"CZ q{v} q{y}" + guard] + tmp[::-1]
        elif INV[0] <= i < INV[1]:
            # Each settled coin guarded precisely one six-line sign payment.
            if (line.startswith("PUSH_CONDITION") and
                lines[i+1].startswith("PUSH_CONDITION if b") and
                int(lines[i+1].split()[-1][1:]) in LOCAL):
                b = int(lines[i+1].split()[-1][1:])
                dest = lines[i+2].split()[-1]
                assert lines[i+2] == "BIT_INVERT " + dest
                assert lines[i+3:i+5] == ["POP_CONDITION"]*2
                assert lines[i+5].startswith("Z q") and lines[i+5].endswith(" if " + dest)
                dropped.append(b)
                i += 6
                continue
            out.append(rename(line))
        elif 9663 <= i < 9997 and re.fullmatch(r"BIT_INVERT b47[567] if b\d+", line):
            b = int(line.split()[-1][1:])
            if b not in LOCAL:
                out.append(rename(line))
        else:
            out.append(line)
        i += 1
    assert sorted(dropped) == sorted(LOCAL)
    return ("\n".join(out) + "\n").encode("ascii")

if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:])
    result = patch(src.read_bytes())
    with dst.open("xb") as f:
        f.write(result)
    print(sha256(result).hexdigest(), dst)

from functools import lru_cache
import numpy as np

def bits(v):
    while v:
        low = v & -v
        yield low.bit_length() - 1
        v ^= low

@lru_cache(maxsize=32768)
def mobius(table, size):
    """ANF on a contiguous prefix; higher, unreachable monomials are omitted."""
    vals = [table >> i & 1 for i in range(size)]
    for k in range((size - 1).bit_length()):
        for i in range(size):
            if i >> k & 1:
                vals[i] ^= vals[i ^ (1 << k)]
    return tuple(i for i, b in enumerate(vals) if b)

def packed(x):
    return int.from_bytes(np.packbits(x, bitorder="little").tobytes(), "little")

class Basis:
    def __init__(self):
        self.rows = {}

    def reduce(self, v):
        mask = 0
        while v and v.bit_length() in self.rows:
            r, m = self.rows[v.bit_length()]
            v ^= r
            mask ^= m
        return v, mask

    def add(self, v, i):
        v, m = self.reduce(v)
        if v:
            self.rows[v.bit_length()] = v, m ^ (1 << i)
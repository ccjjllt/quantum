"""Audit the 7-bit, 5-word V91 transition table from v91_diag.npz."""
import argparse

import numpy as np


def parity(words):
    return ((words >> 5) ^ (words >> 6)) & 1


def mixed(bits):
    """Eliminate arbitrary pure bank and pure low functions on real addresses."""
    address = np.arange(len(bits))
    return bits ^ bits[address & ~15] ^ bits[address & 15] ^ bits[0]


def rank(columns):
    pivots = {}
    for column in columns.T:
        value = int.from_bytes(np.packbits(column).tobytes(), "big")
        while value and value.bit_length() in pivots:
            value ^= pivots[value.bit_length()]
        if value:
            pivots[value.bit_length()] = value
    return len(pivots)


def affine_lsb_distance(delta):
    """Independent lane votes for bank bit XOR one shared affine low slope."""
    address = np.arange(len(delta))
    bank, low = address >> 4, address & 15
    totals = np.bincount(bank)
    best = np.full(5, len(delta))
    for mask in range(16):
        low_table = np.array([(mask & l).bit_count() % 2 for l in range(16)])
        residual = (delta & 1) ^ low_table[low, None]
        for lane in range(5):
            ones = np.bincount(bank, weights=residual[:, lane]).astype(int)
            best[lane] = min(best[lane], np.minimum(ones, totals - ones).sum())
    return best.sum()


def report(words):
    previous = np.zeros((len(words), 5), dtype=int)
    print("slot  mixed_rank  separable_bit0_lanes  separable_bit1_masks  min_LSB_edits")
    for slot, batch in enumerate(np.split(words, words.shape[1] // 5, axis=1)):
        delta = previous ^ batch
        bits = mixed((delta[:, :, None] >> np.arange(7)) & 1)
        checks = [mask for mask in range(1, 32)
                  if not np.bitwise_xor.reduce(bits[:, [j for j in range(5)
                                                       if mask >> j & 1], 1], axis=1).any()]
        lanes = np.flatnonzero(~bits[:, :, 0].any(axis=0)).tolist()
        print(slot, rank(bits.reshape(len(words), 35)), lanes, checks, affine_lsb_distance(delta))
        previous = batch


def constant_gauge(words, edges, *, parity_target=0):
    """Set bit5 XOR bit6 by signed splits. Targets broadcast over rows and edges."""
    target = np.broadcast_to(np.asarray(parity_target), words.shape)
    if target.dtype.kind not in "biu" or np.any((target != 0) & (target != 1)):
        raise ValueError("parity_target must contain binary integers")
    sign = np.zeros((len(words), len(edges) + 1), dtype=int)
    new = np.empty_like(words)
    for j in reversed(range(len(edges))):
        p, c = edges[j]
        # With incoming sign equal to the outgoing parent's, unequal output
        # signs require negating theta. Adding pi toggles the incoming sign.
        theta = np.where(sign[:, p] ^ sign[:, c], -words[:, j], words[:, j]) % 128
        flip = parity(theta) ^ target[:, j].astype(int, copy=False)
        new[:, j] = theta ^ (flip << 6)
        sign[:, p] ^= flip
    return new, 1 - 2 * sign[:, 0]


def decode(words, edges):
    u = np.zeros((len(words), len(edges) + 1))
    u[:, 0] = 1
    seen = {0}
    for j, (p, c) in enumerate(edges):
        if p not in seen or c in seen:
            raise ValueError("Tree edge must split a reached parent into a fresh child")
        seen.add(c)
        before = u[:, p].copy()
        theta = words[:, j] * (np.pi / 64)
        u[:, p] = before * np.cos(theta)
        u[:, c] = before * np.sin(theta)
    return u


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", help="v91_diag.npz or V91 submission.npz with angle_words")
    args = parser.parse_args()
    with np.load(args.npz, allow_pickle=False) as data:
        words = data["angle_words"].astype(int)
        edges = data["tree_edges"]
    if words.shape != (1219, 75) or edges.shape != (75, 2) or np.any((words < 0) | (words >= 128)):
        raise ValueError("Expected 1219 real rows, 75 edges, and 7-bit unsigned words")
    patterns = parity(words)
    low = np.arange(len(words)) & 15
    invariant = np.array_equal(patterns, np.tile(patterns[low, :5], (1, 15)))
    print("shared low-address parity patterns across all slots:", invariant)
    print("low addresses with odd parity by lane:", [np.flatnonzero(patterns[:16, j]).tolist()
                                                    for j in range(5)])
    print("distinct nonzero raw LSB mixed signatures:",
          len({np.packbits(v).tobytes() for v in mixed(words & 1).T if v.any()}))
    print("Original words")
    report(words)
    new, root = constant_gauge(words, edges)
    u, v = decode(words, edges), decode(new, edges)
    assert not parity(new).any() and not ((words ^ new) & 1).any()
    np.testing.assert_allclose(v, root[:, None] * u, rtol=0, atol=1e-13)
    projector_error = max(np.abs(np.outer(x, x) - np.outer(y, y)).max() for x, y in zip(u, v))
    print("Zero raw parity, changed words, maximum projector change:", (new != words).sum(), projector_error)
    report(new)


if __name__ == "__main__":
    main()

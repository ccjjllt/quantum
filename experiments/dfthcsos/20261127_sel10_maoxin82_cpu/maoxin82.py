"""Turn 14 — `maoxin82` architecture prototype on the sel=10 (1021,75) table.

Reconstructed architecture (from the v27 emitter, `qcc-scout/v27_3325906` cell 5):

  * address = bank (high bits, bits 4..) x low part (bits 0-3);
  * 99-signature feature basis: 1, the address bits, 5 word features (bit5 xor bit6 per slot, only for
    a *coded* table), and 82 = 68 bank ANDs + 6 low ANDs + 8 mixed `(low==col) & bank-mask` ANDs;
  * products: one Toffoli per (sum of features) x (sum of features), toggling a 30-bit output mask;
  * linear rest R;
  * T_loader = cache ANDs + products.

This module computes the exact cell tensor of a loader (high-monomial x low-monomial x 35 output bits),
covers it with monomial rectangles, and emits the plan in the same format as the v27 emitter.
"""
import numpy as np

NV_SEL10 = 1021


# --------------------------------------------------------------------------- table / tensor

def load_words(path):
    return np.asarray(np.load(path), np.int64)


def diff_bits(words, k, pad_rows=1024):
    """35-bit difference words_k xor words_{k-1}, zero-padded to a full bank grid."""
    d = np.asarray(words[:, 5 * k:5 * k + 5], np.int64).copy()
    if k:
        d ^= np.asarray(words[:, 5 * k - 5:5 * k], np.int64)
    n = len(d)
    out = np.zeros((pad_rows, 35), np.uint8)
    out[:n] = np.stack([((d[:, j] >> b) & 1) for j in range(5) for b in range(7)], axis=1)
    return out, n


def cell_tensor(bits, banks):
    """ANF coefficients over (bank monomial, low monomial) as 35-bit masks: shape (banks,16)."""
    hb = (banks - 1).bit_length()
    rows = banks * 16
    assert len(bits) == rows
    cell = np.zeros((banks, 16), dtype=np.uint64)
    for o in range(35):
        v = bits[:, o].astype(np.uint64).reshape(banks, 16)
        f = v.copy()
        for b in range(4):
            for l in range(16):
                if l >> b & 1:
                    f[:, l] ^= f[:, l ^ (1 << b)]
        for b in range(hb):
            for h in range(banks):
                if h >> b & 1:
                    f[h] ^= f[h ^ (1 << b)]
        cell |= f << np.uint64(o)
    return cell


# --------------------------------------------------------------------------- greedy rectangle cover

def _bits_of(mask, width):
    return [i for i in range(width) if mask >> i & 1]


def cover_bit(colsets, nrows):
    """Greedy biclique cover of the support {(h,l) : l in colsets[h]}.

    Candidate column sets are the single-row sets and all pairwise intersections; each is scored by
    |rows containing it| x |cols|, the winner is tightened to the common intersection of its rows and
    removed.  Returns a list of (rows_bitmask, cols_bitmask)."""
    cols = np.asarray(colsets, dtype=np.uint32)
    rects = []
    while True:
        nz = np.nonzero(cols)[0]
        if not len(nz):
            break
        sub = cols[nz]
        cand = set(int(c) for c in sub)
        for i in range(len(sub)):
            inter = sub[i] & sub[i + 1:]
            for c in np.unique(inter):
                if c:
                    cand.add(int(c))
        cand = np.asarray(sorted(cand), dtype=np.uint32)
        hit = (sub[None, :] & cand[:, None]) == cand[:, None]      # (n_cand, n_nz)
        cnt = hit.sum(axis=1)
        width = np.array([bin(int(c)).count('1') for c in cand])
        score = cnt * width
        b = int(np.argmax(score))
        rows = nz[hit[b]]
        common = np.uint32(0xFFFF)
        for h in rows:
            common &= cols[h]
        c = int(common)
        if c == 0:
            break
        rects.append((int(sum(1 << int(h) for h in rows)), c))
        cols[rows] &= np.uint32(~c & 0xFFFF)
    return rects


def synthesize(cell, banks, outs=range(35)):
    """Cover the tensor with products (rows, cols, out_mask); merge equal (rows, cols) across outputs."""
    nrows = banks
    masks = {}
    for o in outs:
        colsets = [int(sum((1 << l) for l in range(16) if (int(cell[h, l]) >> o) & 1))
                   for h in range(banks)]
        if not any(colsets):
            continue
        for rows, cols in cover_bit(colsets, nrows):
            masks[(rows, cols)] = masks.get((rows, cols), 0) | (1 << o)
    prods = [(rows, cols, m) for (rows, cols), m in masks.items()]
    return prods


# --------------------------------------------------------------------------- statistics

def stats(words, k, banks):
    bits, real = diff_bits(words, k, banks * 16)
    cell = cell_tensor(bits, banks)
    nz = int(np.count_nonzero(cell))
    total_cells = int(np.count_nonzero(np.bitwise_or.reduce(
        [cell] , axis=0))) if cell.ndim == 2 else 0
    per_bit = [int(np.count_nonzero(cell & np.uint64(1 << o))) for o in range(35)]
    return dict(k=k, real=real, nonzero_cells=nz, per_bit=per_bit, cell=cell)

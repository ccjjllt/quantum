"""Stage C: exact-isometry (rho, b) permutation packing of dead words.

Permuting b inside each rho (and relabelling rho) is an exact invariance of the objective:
X = sum_rho sum_c (sum_b w_b u_b u_b^T),  Lambda_h2 = 0.25 sum_{rho,c} (sum_b|w| + |H2_I|)^2,
and error_1 does not see the two-body block.  So the official metrics are bit-identical;
only the *address* of each row changes, which is what the loader sees.

The packer sorts each rho's rows by their dead-word signature so that identical patterns
become adjacent (homogeneous 16-blocks = whole-bank dead sets), and orders the rhos by
dead weight so the heavy blocks sit in the low banks.
"""
import numpy as np

NA, N, J = 1219, 76, 5
RHO, B = 9, 127


def address_of(row):
    return row


def dead_mask_of(words, edges):
    """(1219, 75) bool: exact dead words (pre-rotation amplitude == 0)."""
    from analyze_dead import decode_with_amp
    _, A = decode_with_amp(words, edges)
    return A == 0


def alignment_score(dead, rows):
    """rows: permutation of the 1143 two-body row indices (into 0..1142).

    Counts, per word column, the 16-address blocks that are entirely dead (whole-bank free)
    and the number of dead entries that sit in a block whose rows are >=75% dead."""
    d = dead[np.asarray(rows) + N]                    # (1143, 75) dead mask in the new order
    addr = np.arange(N, N + len(rows))
    blk = addr // 16
    full_bank = 0
    for c in range(d.shape[1]):
        col = d[:, c]
        for b in np.unique(blk):
            m = blk == b
            if m.sum() >= 8 and col[m].all():
                full_bank += 1
    return full_bank, int(d.sum())


def pack(dead, rhos_first=True):
    """Return a new row order (1143,) = permutation of rho*127+b."""
    d2 = dead[N:]                                     # (1143, 75)
    sig = np.array([int("".join(str(int(x)) for x in d2[i][::-1]), 2) for i in range(d2.shape[0])])
    weight = d2.sum(1)
    order = np.zeros((RHO, B), np.int64)
    rhos = []
    for r in range(RHO):
        rows = np.arange(r * B, (r + 1) * B)
        # dead-heavy first, then identical signatures adjacent
        rows = rows[np.lexsort((sig[rows], -weight[rows]))]
        order[r] = rows
        rhos.append((int(d2[rows].sum()), r))
    if rhos_first:
        rhos.sort(reverse=True)
    new = np.concatenate([order[r] for _, r in rhos])
    return new, rhos

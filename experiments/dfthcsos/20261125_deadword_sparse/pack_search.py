"""Hill-climb the (rho,b) permutation to concentrate dead words into 16-address bank cells.

Objective: sum over (column, bank-cell) of n^2 (n = number of dead words of that column in
that bank cell).  Concentrating dead entries makes whole bank cells free for a column, which
is exactly the freedom the loader synthesis consumes (v18 markdown: "four free bits in one
bank").  The permutation is an exact isometry of the score (X, Lambda, error_1 unchanged).
"""
import numpy as np

N, RHO, B, J = 76, 9, 127, 5


def cells_of(order):
    addr = N + np.arange(len(order))
    return addr // 16


def score_dead(d, blk):
    """d: (nrow, 75) dead in the current order; sum of n^2 over (column, cell)."""
    nc = blk.max() + 1
    M = np.zeros((nc, d.shape[1]), np.int64)
    np.add.at(M, blk, d)
    return int((M * M).sum()), M


def hill_climb(d0, order, swaps=4000, seed=0, block_swap=True):
    rng = np.random.default_rng(seed)
    order = order.copy()
    d = d0[order]
    s, M = score_dead(d, cells_of(order))
    best = (s, order.copy())
    for it in range(swaps):
        rho = rng.integers(0, RHO)
        i = rho * B + rng.integers(0, B)
        j = rho * B + rng.integers(0, B)
        if i == j:
            continue
        bi, bj = cells_of(order + 0)[i], cells_of(order)[j]
        d_i, d_j = d[i].copy(), d[j].copy()
        # new score for the two affected cells only
        delta = 0
        for c in range(d.shape[1]):
            a, b = M[bi, c], M[bj, c]
            if bi == bj:
                na = a - d_i[c] - d_j[c] + d_j[c] + d_i[c]   # same cell: unchanged
                delta += na * na - a * a
            else:
                na, nb = a - d_i[c] + d_j[c], b - d_j[c] + d_i[c]
                delta += na * na - a * a + nb * nb - b * b
        if delta > 0:
            M[bi] -= d_i; M[bj] -= d_j
            M[bi] += d_j; M[bj] += d_i
            d[i], d[j] = d_j, d_i
            order[[i, j]] = order[[j, i]]
            s += delta
            if s > best[0]:
                best = (s, order.copy())
        if block_swap and it % 7 == 0:
            r1, r2 = rng.integers(0, RHO, 2)
            if r1 == r2:
                continue
            o2 = order.copy()
            m1 = slice(r1 * B, (r1 + 1) * B); m2 = slice(r2 * B, (r2 + 1) * B)
            o2[m1], o2[m2] = order[m2], order[m1]
            s2, M2 = score_dead(d0[o2], cells_of(o2))
            if s2 > s:
                order, d, s, M = o2, d0[o2], s2, M2
                if s > best[0]:
                    best = (s, order.copy())
    return best

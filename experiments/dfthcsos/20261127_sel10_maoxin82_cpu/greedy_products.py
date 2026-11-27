"""Greedy coloured-rectangle decomposition for the `maoxin82` loader architecture.

The cell tensor is C[h,l] = 35-bit ANF mask (h = bank monomial, l = low monomial).  A product is
(linear form over bank monomials) x (linear form over low monomials) toggling mask m on A x B, so
T = XOR of coloured rectangles.  nP = number of rectangles; T_loader = cache ANDs + nP.
"""
import numpy as np

M35 = (1 << 35) - 1


def weights(R, m):
    """W[h,l] = |m| - 2|m & R[h,l]|  (sum over a rectangle = its weight reduction)."""
    pc = np.zeros(R.shape, np.int32)
    mm = m
    while mm:
        b = mm & -mm
        pc += (R & b) != 0
        mm ^= b
    return int(bin(m).count('1')) - 2 * pc


def best_rect(W, seeds=24, iters=6, rng=None):
    """Fixed-point max-weight rectangle: B = {l : colsum>0}, A = {h : rowsum>0}, repeat."""
    rng = rng or np.random.default_rng(0)
    banks, low = W.shape
    best = None
    starts = [np.ones(low, bool)]
    for l in range(low):
        b = np.zeros(low, bool); b[l] = True; starts.append(b)
    for _ in range(seeds):
        starts.append(rng.random(low) < 0.5)
    for B in starts:
        for _ in range(iters):
            colsum = W[:, B].sum(1) if B.any() else np.zeros(banks)
            A = colsum > 0
            if not A.any():
                break
            rowsum = W[A].sum(0)
            Bn = rowsum > 0
            if np.array_equal(Bn, B):
                break
            B = Bn
        if not B.any():
            continue
        colsum = W[:, B].sum(1)
        A = colsum > 0
        if not A.any():
            continue
        score = int(colsum[A].sum())
        if best is None or score > best[0]:
            best = (score, A.copy(), B.copy())
    return best


def decompose(cell, max_steps=2000, rng=None, verbose=False):
    rng = rng or np.random.default_rng(12345)
    R = np.asarray(cell, dtype=np.int64).copy()
    banks, low = R.shape
    terms = []
    for step in range(max_steps):
        nz = np.argwhere(R != 0)
        if not len(nz):
            break
        pcs = np.array([bin(int(R[h, l])).count('1') for h, l in nz])
        heavy = [int(R[h, l]) for h, l in nz[np.argsort(-pcs)[:10]]]
        cands = sorted(set([1 << o for o in range(35)] + heavy))
        best = None
        for m in cands:
            W = weights(R, m)
            br = best_rect(W, rng=rng)
            if br is None:
                continue
            score, A, B = br
            if best is None or score > best[0]:
                best = (score, m, A, B)
        if best is None or best[0] <= 0:
            h, l = nz[0]
            m = int(R[h, l])
            A = np.zeros(banks, bool); A[h] = True
            B = np.zeros(low, bool); B[l] = True
        else:
            _, m, A, B = best
        R[np.ix_(A, B)] ^= m
        terms.append((int(sum(1 << i for i in np.nonzero(A)[0])),
                      int(sum(1 << l for l in np.nonzero(B)[0])), int(m)))
        if verbose and step % 25 == 0:
            print('  step', step, 'rect', int(A.sum()), 'x', int(B.sum()), 'mask', bin(m).count('1'),
                  'residual cells', int((R != 0).sum()), flush=True)
    assert not R.any(), 'decomposition left a residual'
    return terms

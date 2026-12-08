"""Certificates for placing a six-gate Phi_5 stage before an arbitrary normalizer tail."""
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261202_norm_phaser"))
from normalizers import dependencies, rank, remainder

PHI5 = 0b11111
FIRST_EDGES = ((0, 1), (0, 2), (1, 2))


def residual_images(e, f, p):
    """Target difference images on shared inputs divisible by Phi_5.

    With p=None the shared input is an ordinary polynomial of degree <11-f.
    Otherwise it is x=t^f*y mod p. The class-f output is y.
    """
    if p is None:
        xs = [1 << j for j in range(11 - f)]
        delta = [(x << e) ^ (x << f) for x in xs]
    else:
        xs = [remainder(1 << (f+j), p) for j in range(11-f)]
        delta = [remainder(1 << (f-e+j), p) ^ (1 << j) for j in range(11-f)]
    return list(dependencies(zip((remainder(x, PHI5) for x in xs), delta)))


def audit():
    wraps = [p for p in range(1025, 2048, 2)
             if remainder(p, 5) == remainder(p, PHI5) == 0]
    assert len(wraps) == 8
    for p in [None, *wraps]:
        images = [residual_images(e, f, p) for e, f in FIRST_EDGES]
        ranks = tuple(map(rank, images))
        assert ranks == ((6, 5, 5) if p is None else (5, 4, 5))
        assert all(remainder(v, PHI5) == 0 for group in images for v in group)
        quotient_ranks = []
        for e, f in combinations(range(5), 2):
            if p is None:
                vectors = [(1 << (e+j)) ^ (1 << (f+j)) for j in range(11-f)]
            else:
                vectors = [remainder(1 << (f-e+j), p) ^ (1 << j)
                           for j in range(11-f)]
            quotient_ranks.append(rank(remainder(v, PHI5) for v in vectors))
        assert quotient_ranks == [4] * 10
    print("Forward residual ranks (6,5,5); inverse (5,4,5) on",
          len(wraps), "wraps. Each of ten quotient differences has rank 4.")


if __name__ == "__main__":
    audit()

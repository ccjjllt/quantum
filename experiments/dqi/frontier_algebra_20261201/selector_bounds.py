"""Bounds and a classical surrogate for the DQI mask selector. Run with --shots 6000.

No circuit is built or verified. The surrogate uses the official field but generic
distinct slopes. K counts mu-line trials, in addition to the retained mu=0 line.
"""
import argparse
import math

import numpy as np

Q = 4096
ROOTS = 4024
T_PER_ROOT = 11


def binomial_log_tails(n):
    """Entry t-1 is log P[Bin(n,1/Q) >= t]. Keep the full tail for Q**70."""
    k = np.arange(1, n + 1)
    log_ratios = np.log(n - k + 1) - np.log(k) - math.log(Q - 1)
    log_pmf = n * math.log1p(-1 / Q) + np.cumsum(log_ratios)
    return np.logaddexp.accumulate(log_pmf[::-1])[::-1]


def union_mean(n, candidates):
    return np.exp(np.minimum(0, math.log(candidates) + binomial_log_tails(n))).sum()


def bounds():
    # Multinomial occupancies are negatively associated, including lower-tail
    # events. Thus P(all Q occupancies < t) <= (1 - p_t)**Q.
    probs = np.exp(binomial_log_tails(ROOTS))
    mean_mode_lower = -np.expm1(Q * np.log1p(-probs)).sum()
    retained_lower = mean_mode_lower - 1  # at most one newly active special pivot
    print(f"Single-line mean mode >= {mean_mode_lower:.6f}")
    for k in (7, 8, 12, 16):
        # A trial first fits its own predetermined anchor. All other ordinary
        # coordinates remain uniform conditional on that anchor and the pivots.
        ordinary_upper = 1 + union_mean(ROOTS - 1, (k + 1) * Q)
        print(f"K={k:2d} improvement over retained line <= "
              f"{T_PER_ROOT * (ordinary_upper - retained_lower):.4f} T")
    two = union_mean(ROOTS, Q**2)
    print(f"All two-parameter ordinary matches <= {two:.6f}, net improvement "
          f"over retained line <= {T_PER_ROOT * (two - retained_lower):.4f} T")
    full = union_mean(Q - 1, Q**70)
    print(f"Full dual mean agreements <= {full:.6f}")
    # For equal-cost scans of the full block, 4026 guarded tests means the
    # incumbent already avoids at least 69 tests. Independently, matching
    # 70 chosen coordinates is feasible by Reed-Solomon interpolation.
    for skips, label in ((69, "4026-guard baseline"), (70, "interpolation baseline")):
        print(f"Full-dual improvement over {label} <= "
              f"{T_PER_ROOT * (full - skips):.4f} T")


def surrogate(shots):
    import kickmix

    field = kickmix.GF2Field(12)
    exps = np.array([field.pow(field.primitive_element, i) for i in range(Q - 1)],
                    dtype=np.uint16)
    logs = np.zeros(Q, dtype=np.uint16)
    logs[exps] = np.arange(Q - 1, dtype=np.uint16)
    exps = np.tile(exps, 2)
    slopes = np.arange(1, ROOTS + 1, dtype=np.uint16)
    anchors = [None, *np.random.default_rng(1729).choice(ROOTS, 15, replace=False)]
    inverse_logs = [Q - 1 - logs[slopes if a is None else slopes ^ slopes[a]]
                    for a in anchors]
    rng = np.random.default_rng(916)
    results = np.empty((shots, len(anchors) + 1), dtype=np.int16)
    for row in results:
        r = rng.integers(0, Q, size=ROOTS, dtype=np.uint16)
        votes = np.bincount(r, minlength=Q)
        votes[0] += 1
        row[0] = votes.max() - 1  # mu=0, ordinary agreements minus [lambda != 0]
        for k, (a, scale) in enumerate(zip(anchors, inverse_logs), 1):
            # First trial sets lambda=0. Other trials set lambda=r[a]+s[a]*mu.
            delta = r if a is None else r ^ r[a]
            mu = exps[logs[delta] + scale]
            mu[delta == 0] = 0
            votes = np.bincount(mu, minlength=Q)
            if a is None:
                votes[0] += 1
            else:
                # Remove the sentinel 0/0 vote. The anchor itself always fits.
                # Together its guaranteed +1 and two pivot penalties give -1,
                # plus one bonus for mu=0 and one for lambda=0.
                # The sentinel removal and mu=0 bonus cancel at bin zero.
                zero_lambda = (exps[int(logs[r[a]]) + int(Q - 1 - logs[slopes[a]])]
                               if r[a] else 0)
                votes[zero_lambda] += 1
            row[k] = max(row[k - 1], votes.max() - 1)
    print(f"Surrogate, {shots} shots, savings relative to six anchors (T ± SE)")
    for k in (0, 1, 3, 6, 7, 8, 12, 16):
        delta = T_PER_ROOT * (results[:, k] - results[:, 6])
        print(f"K={k:2d} {delta.mean():8.4f} ± {delta.std(ddof=1)/math.sqrt(shots):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=0)
    args = parser.parse_args()
    if args.shots < 0 or args.shots == 1:
        parser.error("--shots must be 0 or at least 2")
    bounds()
    if args.shots:
        surrogate(args.shots)

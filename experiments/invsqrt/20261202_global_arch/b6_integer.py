"""Scalar b=6 arithmetic reference and rational error certificate.

Default: 13 selected witnesses. Kaggle: --all [--feed-u64 FILE] processes every
legal x and optionally writes one little-endian phase tick word per x, for
folded_phase_code.py --all --feed-u64 FILE. Python standard library only.
"""
import argparse
from contextlib import nullcontext
from fractions import Fraction
from hashlib import sha256
import json
from math import isqrt, log2, pi
from pathlib import Path

TURN = 1 << 64
MAX_X = 3 * 1022**2
SAMPLE = (1, 2, 3, 4, 15, 16, 63, 64, 484, 1048575, 1048576, 1081599, MAX_X)
F = Fraction


def nearest(num, den):
    """Round a signed rational to the nearest integer, breaking ties to even."""
    q, r = divmod(num, den)
    return q + int(2 * r > den or (2 * r == den and q % 2 == 1))


def split(x):
    k = (21 - (x.bit_length() - 1)) // 2
    n = x << (2 * k)
    q = isqrt(n >> 8)
    d = 2 * q + 1
    c = 8 * d
    h = n - c * c
    t = nearest(h << 13, d)
    u26 = nearest(t << 13, 64 * d)
    v20 = nearest(u26, 1 << 6)
    v15 = nearest(u26, 1 << 11)
    # Combine terms in one numerator so the polynomial is rounded just once.
    corr27 = nearest(-(u26 << 22) + (3 * v20**2 << 6) - 5 * v15**3, 1 << 22)
    y = 2 * nearest(((1 << 27) + corr27) << 9, c)
    y = min((1 << 27) - 2, max(1 << 26, y))
    phase = (y << (27 + k)) % TURN
    return t, u26, y, phase


def sqrt_upper(z):
    """Rational upper bound, rounded up on a 10^-14 grid using integer sqrt."""
    z = F(z)
    scale = 10**14
    rad = z.numerator * scale**2
    root = isqrt(rad // z.denominator)
    return F(root + int(root**2 * z.denominator < rad), scale)


def certificate():
    a = F(1, 64)
    g = a + F(1, 2**25)
    s = sqrt_upper(1 + a)
    quotient = F(1, 2**27) + F(1, 2**14 * 64 * 129)
    assert quotient < g - a
    terms = {
        "cubic_Taylor": F(35, 128) * a**4 * sqrt_upper((1 + a)/(1 - a)) / (1 - a)**4,
        "two_divisions": s * (F(1, 2) + 3*g/4 + 15*g*g/16) * quotient,
        "square_operand": s * F(3, 4) * (g + F(1, 2**21)) / 2**21,
        "cube_operand": s * F(15, 16) * (g + F(1, 2**16))**2 / 2**16,
        "polynomial_rounding": s / 2**28,
        "even_word_rounding": F(1, 2**26),
    }
    total = sum(terms.values())
    reserve = F(1, 2**24) - total
    assert total < F(5311, 10**11) and reserve >= F(65, 10**10)
    # Floor for the absolute guarantee, also allowing two ticks for verifier rounding.
    minimum_ticks = int(reserve * TURN / sqrt_upper(MAX_X) - 2)
    assert minimum_ticks >= 67_730_000
    return {
        "relative_terms_upper": {name: float(val) for name, val in terms.items()},
        "relative_error_upper": float(total),
        "relative_reserve_lower": float(reserve),
        "all_x_analytic_margin_lower_ticks": minimum_ticks,
        "direct_dyadic_cost_at_analytic_bound": angle_cost(minimum_ticks),
    }


def angle_cost(margin):
    rot = 33
    eps = pi * margin / (TURN * rot)
    synth = rot * (0.56 * log2(1 / eps) + 5.3) / 4
    return dict(general_angles=rot, fixed_T=1, synthesized_TE=synth,
                phase_gates_TE_including_fixed_T=synth + 0.25)


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--all", action="store_true", help="all 3,133,452 inputs on Kaggle")
    grp.add_argument("--x", type=int, nargs="+", help="explicit legal input values")
    ap.add_argument("--feed-u64", type=Path, help="create a headerless raw phase file with --all")
    args = ap.parse_args()
    if args.feed_u64 and not args.all:
        ap.error("--feed-u64 requires --all")
    xs = range(1, MAX_X + 1) if args.all else args.x or SAMPLE
    if args.x and any(x < 1 or x > MAX_X for x in xs):
        ap.error("each input must be between 1 and 3,133,452")
    proof = certificate()
    report = dict(scope="full arithmetic domain" if args.all else "selected arithmetic witnesses",
                  count=len(xs), certificate=proof)
    if not args.all:
        report["witnesses"] = []
    worst = None
    digest = sha256()
    out = args.feed_u64.open("xb") if args.feed_u64 else nullcontext(None)
    with out as feed:
        for x in xs:
            t, u26, y, phase = split(x)
            r = isqrt((1 << 130) // x)
            target = ((r + 1) // 2) % TURN
            tolerance = r >> 25
            error = (phase - target + TURN // 2) % TURN - TURN // 2
            margin = tolerance - abs(error)
            if margin < proof["all_x_analytic_margin_lower_ticks"]:
                raise ArithmeticError(f"certificate mismatch at x={x}")
            if worst is None or margin < worst["margin"]:
                worst = dict(x=x, error=error, margin=margin, tolerance=tolerance)
            raw = phase.to_bytes(8, "little")
            digest.update(raw)
            if feed is not None:
                feed.write(raw)
            if not args.all:
                report["witnesses"].append(dict(x=x, T=t, u26=u26, even_Y=y, error=error,
                                                tolerance=tolerance, margin=margin))
    report.update(minimum_margin_row=worst, phase_feed_sha256=digest.hexdigest())
    if args.all:
        report["direct_dyadic_cost_at_full_arithmetic_margin"] = angle_cost(worst["margin"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()

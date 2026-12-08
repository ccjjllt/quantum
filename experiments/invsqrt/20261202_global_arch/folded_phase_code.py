"""Kaggle CPU prototype of a 30-rotation folded fixed-point phase alphabet.

With --all evaluate EVERY verifier x, with exactly rounded reference ticks.
The default checks only the named witnesses. The encoder takes an ideal target
or a proposed arithmetic output. Its truth table is not a cheap KMX encoder.
Stdlib only. A candidate feed (optional) is little-endian uint64, the unshifted
phase in ticks mod 2^64 for x=1,2,... in order. --all is required with a feed.
"""
import argparse
from array import array
import hashlib
import json
from math import isqrt, log2, pi
from pathlib import Path
import sys

TURN = 1 << 64
PERIOD = TURN >> 3
MAX_X = 3 * 1022**2
NBITS = 30
COUNT = 1 << NBITS
J = COUNT - (1 << 24)
DEN = 4 * (2 * J + 1)  # h=1/DEN turns, PERIOD/h=J+1/2 in turn units
WEIGHTS = [((TURN << j) + DEN // 2) // DEN for j in range(NBITS)]
# Byte tables accelerate exact sums of integer KMX rotation angles.
BYTE_SUMS = [[sum(WEIGHTS[j] for j in range(start, min(start + 8, NBITS))
                  if byte >> (j - start) & 1) for byte in range(256)]
             for start in range(0, NBITS, 8)]


def reference(x):
    r = isqrt((1 << 130) // x)
    return ((r + 1) >> 1) % TURN, r >> 25


def residue(t):
    return (t + TURN // 2) % TURN - TURN // 2


def encode(t):
    """Nearest emitted code among the two grid branches around the input t."""
    c, v = divmod(t, PERIOD)
    best = None
    for wrap in (0, 1):
        raw = (v + wrap * PERIOD) * DEN
        floor_n = raw // TURN
        coarse = (c - wrap) % 8
        for n in (floor_n, floor_n + 1):
            n = min(COUNT - 1, max(0, n))
            fine = (BYTE_SUMS[0][n & 255] + BYTE_SUMS[1][n >> 8 & 255]
                    + BYTE_SUMS[2][n >> 16 & 255] + BYTE_SUMS[3][n >> 24])
            phase = (coarse * PERIOD + fine) % TURN
            key = (abs(residue(phase - t)), n.bit_count() + coarse.bit_count(), n, coarse, phase)
            if best is None or key < best:
                best = key
    return best[2:]


def nearest(num, den):
    # Nearest integer, ties to +infinity, including negative numerators.
    return (2 * num + den) // (2 * den)


def split_feed(x, bits, p1, p2, word, ho):
    """Alternative normalized fixed-point design. Each named division rounds once."""
    k = 10 - (x.bit_length() - 1) // 2
    normalized = x << (2 * k)
    scale = 1 << (9 - bits)
    q = isqrt(normalized) // (2 * scale)
    g = scale * (2 * q + 1)
    residual = normalized - g * g
    a = nearest(residual << p1, g)
    b = nearest(a << (p2 - p1), g)
    v = 1 << p2
    if ho == "cubic":
        # P3(b/v) = 1-u/2+3u^2/8-5u^3/16.
        num = 16 * v**3 - 8 * b * v**2 + 6 * b**2 * v - 5 * b**3
        den = 16 * v**3
    elif ho == "quadratic":
        num = 8 * v**2 - 4 * b * v + 3 * b**2
        den = 8 * v**2
    else:
        # [1+(1/4-3/(128*4^bits))u] / [1+3u/4]
        d = 128 << (2 * bits)
        num = v * d + b * (d // 4 - 3)
        den = v * d + 3 * b * (d // 4)
    normalized_word = nearest(num << (10 + word), den * g)
    return (normalized_word << (64 - 10 + k - word)) % TURN


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true", help="Kaggle full-domain evaluation")
    ap.add_argument("--x", type=int, nargs="+", help="explicit witness inputs")
    ap.add_argument("--feed-u64", type=Path, help="candidate arithmetic output (headerless)")
    ap.add_argument("--angles", action="store_true", help="print exact rational half-turns")
    ap.add_argument("--split", type=int, choices=[6, 7, 8],
                    help="feed a new midpoint-root / fixed-point architecture")
    ap.add_argument("--p1", type=int, default=20, help="fractional bits after H/g")
    ap.add_argument("--p2", type=int, default=29, help="fractional bits after second divide")
    ap.add_argument("--word", type=int, default=28, help="normalized word fraction bits")
    ap.add_argument("--ho", choices=["quadratic", "cubic", "tilted"], default="cubic")
    args = ap.parse_args()
    if not (0 <= args.p1 <= args.p2 <= 52 and 1 <= args.word <= 54):
        ap.error("require 0 <= p1 <= p2 <= 52 and 1 <= word <= 54")
    if args.split and args.feed_u64:
        ap.error("choose either a split model or a supplied feed")
    if args.all and args.x:
        ap.error("choose --all or --x")
    if args.feed_u64 and not args.all:
        ap.error("--feed-u64 requires --all")
    feed = None
    if args.feed_u64:
        if args.feed_u64.stat().st_size != 8 * MAX_X:
            ap.error("expected exactly one little-endian uint64 per legal x")
        feed = array("Q")
        with args.feed_u64.open("rb") as stream:
            feed.fromfile(stream, MAX_X)
        if sys.byteorder != "little":
            feed.byteswap()
    xs = range(1, MAX_X + 1) if args.all else args.x or [1, 484, 1395, 1274250, 3118445, MAX_X]
    worst = None
    ones = 0
    digest = hashlib.sha256()
    failures = 0
    feed_worst = None
    for x in xs:
        if not 1 <= x <= MAX_X:
            ap.error("x outside legal domain")
        target, tol = reference(x)
        if args.split:
            approx = split_feed(x, args.split, args.p1, args.p2, args.word, args.ho)
        else:
            approx = target if feed is None else feed[x - 1]
        feed_error = residue(approx - target)
        feed_margin = tol - abs(feed_error)
        if feed_worst is None or feed_margin < feed_worst["margin"]:
            feed_worst = dict(x=x, error=feed_error, margin=feed_margin)
        n, c, phase = encode(approx)
        err = residue(phase - target)
        margin = tol - abs(err)
        failures += margin <= 0
        ones += n.bit_count() + c.bit_count()
        digest.update(((c << NBITS) | n).to_bytes(5, "little"))
        if worst is None or margin < worst["margin"]:
            worst = dict(x=x, err=err, margin=margin, tol=tol, n=n, eighths=c)
    report = dict(scope="all legal x" if args.all else "explicit witnesses", inputs=len(xs),
                  feed=(dict(split=args.split, p1=args.p1, p2=args.p2, word=args.word, ho=args.ho)
                        if args.split else str(args.feed_u64) if feed is not None else "ideal reference"),
                  pre_encoder_worst=feed_worst,
                  code_sha256=digest.hexdigest(), worst=worst, nonpositive_margins=failures,
                  charged_angles=dict(general=30, T=1), truth_table_ones=ones)
    if worst["margin"] > 0:
        eps = pi * worst["margin"] / (TURN * NBITS)
        report.update(eps=eps, rotation_TE=NBITS * (0.56 * log2(1 / eps) + 5.3) / 4)
    if args.all:
        # Explicit dirty-free minterm loader in research.md. All gates execute
        # on every shot, including when the particular quantum predicate is 0.
        report["literal_lookup"] = dict(Q=34, Toff=154 * ones, T=1, rotations=30)
        if worst["margin"] > 0:
            report["literal_lookup"]["model_cost"] = 34 * (154 * ones + .25 + report["rotation_TE"])
    if args.angles:
        from fractions import Fraction
        report["half_turn_angles"] = [str(Fraction(2 * a, TURN)) for a in WEIGHTS]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()

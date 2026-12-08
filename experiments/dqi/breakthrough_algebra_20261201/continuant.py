"""Local accounting for the proposed alternating shear fusion. Run from any directory."""
import json
import struct
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
ZIP = ROOT / "../../submissions/20261201_public_elias_3340/notebook_output/submission.zip"
HEADER_LINES = 54145
TYPES = (48, 49, 50, 176, 177, 178)


def count_windows():
    census = json.loads((ROOT / "artifacts/all_rounds_census_20261201/all_rounds_census.json").read_text())
    dag = json.loads((ROOT / "artifacts/poly_chain_gf24_20261201/poly_chain_gf24_report.json").read_text())
    forward = [r for r in census["giant_all"] if 92_170_000 <= r["sL"] < 93_035_000]
    windows = [(92_170_000, 93_030_000), (forward[0]["sL"], forward[-1]["eL"] + 1),
               (129_000_000, 131_000_000)]
    with ZipFile(ZIP) as archive, archive.open("dqi.kmb") as member:
        member.seek(104)
        while True:
            kind, size = struct.unpack("<QQ", member.read(16))
            if kind == 1:
                break
            member.seek(size, 1)
        assert size == 132_046_043
        packet = member.tell()
        for lo, hi in windows:
            member.seek(packet + lo - HEADER_LINES)
            data = member.read(hi-lo)
            counts = Counter(data)
            if (lo, hi) == windows[1]:
                assert data[0] == data[-1] == 49
                for r in forward:
                    s, e = r["sL"] - lo, r["eL"] - lo
                    assert data[s:e+1].count(49) == r["ccx"]
            print("KMX half-open range", lo, hi, "three-qubit total", sum(counts[t] for t in TYPES),
                  "opcodes", {t: counts[t] for t in TYPES}, "unconditional HMR", counts[80])
    print("forward >=84 rounds", len(forward), "sizes", [r["ccx"] for r in forward])
    last_two = forward[-2:]
    print("last two (r_L,r_R,r_O)", [(r["rkL"], r["rkR"], r["rkO"]) for r in last_two])
    r16 = dag["dag_A_poly_chain"]["rounds"][16]
    assert int(r16["R_from_rounds"]["15"]) == 1470
    print("round 16 uses round 15 in right controls", r16["R_from_rounds"]["15"],
          "times; intervening gap", r16["gap_before_ops"])
    print("DAG first/last classified forward round", dag["dag_A_poly_chain"]["rounds"][0]["start"],
          dag["dag_A_poly_chain"]["rounds"][-1]["end"])


def xor(a, b):
    return frozenset(a ^ b)


def mul_variable(poly, j):
    # Squarefree monomials in independent formal coefficient bits, with X exponents.
    return frozenset((degree + h, mask | 1 << (2*j+h)) for degree, mask in poly for h in (0, 1))


def degree(poly):
    return max((e for e, _ in poly), default=-1)


def matrix_counts():
    # Symbolic independent binary coefficients suffice for these degrees and to
    # distinguish the first continuants. Each distinct quotient occurs once.
    zero, one = frozenset(), frozenset({(0, 0)})
    m = [[one, zero], [zero, one]]
    for k in range(1, 9):
        i = (k-1) % 2
        m[i] = [xor(v, mul_variable(w, k-1)) for v, w in zip(m[i], m[1-i])]
        degs = [degree(p) for row in m for p in row]
        if k == 2:
            # Nonzero initial U gives V'' = B U + (1+BA)V.
            assert m[1][0] == mul_variable(one, 1)
            assert m[1][1] == xor(one, mul_variable(mul_variable(one, 0), 1))
        if k < 4:
            continue
        slots = sum(d+1 for d in degs)
        assert slots == 4*k
        print("k", k, "matrix entry degrees", degs, "dense temporary Q if originals kept", 12*slots,
              "net extra Q if originals reused", 12*(slots-2*k),
              "direct build (42-cost field products)", 42*((k+1)**2-6))


if __name__ == "__main__":
    count_windows()
    matrix_counts()

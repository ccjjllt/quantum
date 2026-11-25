"""qcc-dqi-algo-khattar: price the arXiv:2510.10967 dialog / synchronized reversible
polynomial EEA for RS(4095,4025) over GF(2^12), and the width ladder.

Prototype (pure Python/numpy, no circuit simulation):
  * GF(2^12) with the competition modulus 0x1053 and kickmix-style exp/log tables.
  * Realistic DQI syndromes S_i = sum_j e_j alpha^{(i+1)j} for <=35 errors.
  * Alg A: classic degree-reducing polynomial EEA on (x^70, S(x)) with one scalar
    division per step  -> counts iterations / divisions / variable-variable mults.
    Bezout identity is verified, so the counts belong to a correct decoder.
  * Alg B: constant-time (synchronized / dialog) model: a FIXED 2n iterations, each
    doing one field division plus a 2x2 transition-matrix composition, i.e. k
    variable mults per iteration; k is reported for k=1..4 so the reader can price
    any assumption.  A division is priced at 4 quantum-quantum mults (paper: an
    inversion costs O(log2 b) mults; b=12 -> 4).
  * Width: 4nb (explicit Bezout) vs 2nb (dialog, len(poly)+len(dialog)=2n), for
    n=70, b=12.
  * Cost ladder: DQI cost = R * Q^2 * T with R = 1.19126 (0 failures).
"""
from __future__ import annotations

import json
import random

WORK = "/kaggle/working"
MOD = 0x1053          # x^12 + x^6 + x^4 + x + 1
B, N, T_ERR, M = 12, 70, 35, 4095
Q = 1 << B
ORD = Q - 1


def gf_mul_raw(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & Q:
            a ^= MOD
    return r


EXP = [0] * (2 * ORD)
LOG = [0] * Q
x = 1
for i in range(ORD):
    EXP[i] = x
    LOG[x] = i
    x = gf_mul_raw(x, 2)
for i in range(ORD, 2 * ORD):
    EXP[i] = EXP[i - ORD]


def mul(a, b):
    return 0 if (a == 0 or b == 0) else EXP[LOG[a] + LOG[b]]


def inv(a):
    return EXP[ORD - LOG[a]]


def div(a, b):
    return 0 if a == 0 else EXP[LOG[a] - LOG[b] + ORD]


def poly_deg(p):
    d = len(p) - 1
    while d > 0 and p[d] == 0:
        d -= 1
    return d if any(p) else -1


class Count:
    def __init__(self):
        self.vmul = 0     # variable x variable  -> Toffoli-priced
        self.smul = 0     # variable x constant  -> Clifford, free
        self.inv = 0
        self.steps = 0


def eea_classic(S, cnt: Count):
    """Classic EEA on (x^2t, S) with a scalar division per step. Verifies Bezout."""
    r0 = [0] * (2 * T_ERR + 1)
    r0[2 * T_ERR] = 1
    r1 = list(S) + [0] * (2 * T_ERR + 1 - len(S))
    t0 = [0] * (2 * T_ERR + 1)          # r0 = x^2t  =>  t0 = 0
    t1 = [1] + [0] * (2 * T_ERR)        # r1 = S(x)  =>  t1 = 1
    while poly_deg(r1) >= T_ERR:
        d0, d1 = poly_deg(r0), poly_deg(r1)
        lead = div(r0[d0], r1[d1])
        cnt.inv += 1
        cnt.vmul += 1                      # r0[d0] * inv(r1[d1])
        sh = d0 - d1
        dt = poly_deg(t1)
        for i in range(d1 + 1):
            r0[i + sh] ^= mul(lead, r1[i])      # lead is a *variable* field element
        for i in range(dt + 1):
            t0[i + sh] ^= mul(lead, t1[i])
        cnt.vmul += (d1 + 1) + (dt + 1)         # variable x variable, Toffoli-priced
        cnt.smul += 0
        r0, r1 = r1, r0
        t0, t1 = t1, t0
        cnt.steps += 1
    # sigma = t1 (mod-scaled), identity check: t1*S = r1 mod x^2t
    prod = [0] * (2 * (2 * T_ERR) + 1)
    for i, a in enumerate(t1):
        if a:
            for j, b in enumerate(S):
                if b:
                    prod[i + j] ^= mul(a, b)
    ok = all(prod[i] == r1[i] for i in range(2 * T_ERR))
    return ok, poly_deg(r1)


def syndrome(rng, w):
    pos = rng.sample(range(M), w)
    vals = [rng.randrange(1, Q) for _ in range(w)]
    S = [0] * N
    for p, v in zip(pos, vals):
        lp = LOG[v]
        for i in range(N):                      # exponent (i+1)*p
            S[i] ^= EXP[(lp + (i + 1) * p) % ORD]
    return S, pos, vals


def main():
    rng = random.Random(20261125)
    out = {"n": N, "b": B, "t": T_ERR, "m": M}
    stats = []
    for w in (35, 30, 25, 18):
        cnt = Count()
        oks = 0
        for _ in range(32):
            S, _, _ = syndrome(rng, w)
            ok, deg = eea_classic(S, cnt)
            oks += int(ok)
        stats.append({"weight": w, "trials": 32, "bezout_ok": oks,
                      "steps": cnt.steps / 32, "inversions": cnt.inv / 32,
                      "vmul": cnt.vmul / 32, "smul_free": cnt.smul / 32})
    out["algA_classic"] = stats

    # Alg B: constant-time synchronized/dialog model
    INV_COST = 4        # paper: inversion = O(log2 b) quantum-quantum mults
    model = {}
    for k in (1, 2, 3, 4):
        mults = 2 * N * (INV_COST + k)
        model[f"k={k}_mults_per_iter"] = {"iterations": 2 * N,
                                          "vmults": mults,
                                          "T_at42": mults * 42,
                                          "T_at51_paper_mul": mults * 51}
    out["algB_constant_time_model"] = model
    out["measured_4b572141_stage03"] = {"gf12_mults": 738, "dim24_mults": 154,
                                        "mult_T": 46242, "stage_T": 90670}
    out["width"] = {"2nb_dialog": 2 * N * B, "4nb_explicit": 4 * N * B,
                    "paper_table6_qubits_4095_70_12": 1885,
                    "paper_table6_toffoli_4095_70_12": 5717729,
                    "baseline_4b572141": {"Q": 900, "T": 316131.6}}

    # cost ladder
    R = 1.191260
    base = R * 900 ** 2 * 316131.6
    ladder = {}
    for qb in (900, 889, 888, 876, 864, 852, 840):
        c = R * qb ** 2 * 316131.6
        ladder[qb] = {"cost_e9": c / 1e9, "vs_305.03_pct": 100 * (c / (R * 810000 * 316131.6) - 1),
                      "T_for_297.98e9": 297.98e9 / (R * qb ** 2),
                      "T_for_277.9e9": 277.9e9 / (R * qb ** 2)}
    out["cost_ladder"] = ladder
    out["paper_cost_e12"] = R * 1885 ** 2 * 5717729 / 1e12
    out["baseline_cost_e9"] = base / 1e9
    print(json.dumps(out, indent=1))
    with open(f"{WORK}/khattar_model.json", "w") as f:
        json.dump(out, f, indent=1)
    print("DONE")


if __name__ == "__main__":
    main()

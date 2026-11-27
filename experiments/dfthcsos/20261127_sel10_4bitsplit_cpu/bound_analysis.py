"""Analytic floor of the shipped billedenfield/vqcc 4-bit-split all-helper loader compiler.

The compiler is an *exact product plan* over a 15 x 35 tensor (15 low monomials of the 4 low address
bits x 35 output bits = 5 words x 7 bits) with 5 blocks of 3 low coordinates:

    products = (NOUT*15 - sum_cuts) / 2          # NDIM = 525
    T_loader = products + high_cache + low_cache
             = products + (banks - 1 - log2(banks)) + 6 (coded) | + 11 (uncoded)

Every cut must annihilate the target on every used high slice, so `sum_cuts` is at most the
annihilator dimension of the 5 blocks.  With hmax rows the per-block bound is 105 - rank(rows),
and the shipped sel=11 plans show the search reaches ~98% of it.

Usage:
  python3 bound_analysis.py --compiler <dfthcsos_source/compiler> --submission <dfthcsos_source/submission.npz> \
      --sel10 <w_sel10.npy>
"""
import argparse, json, random, sys
import numpy as np

NOUT, NDIM = 35, 525


def load(compiler):
    sys.path.insert(0, compiler)
    import parity_recover as pr
    return pr


def mobius_low_high(a, banks, nbits):
    if a.ndim == 1:
        f = a.reshape(banks, 16).copy()
    else:
        f = a.reshape(banks, 16, a.shape[-1]).copy()
    for b in range(4):
        for l in range(16):
            if l & (1 << b):
                f[:, l] ^= f[:, l ^ (1 << b)]
    for b in range(nbits):
        for h in range(banks):
            if h & (1 << b):
                f[h] ^= f[h ^ (1 << b)]
    return f


def complete_words(words, banks, nbits):
    real = len(words)
    a = np.zeros((banks * 16, words.shape[1]), np.uint8)
    a[:real] = words
    f = mobius_low_high(a, banks, nbits)
    last, keep = divmod(real, 16)
    f[last, keep:] = 0
    for b in range(nbits):
        for h in range(banks):
            if h & (1 << b):
                f[h] ^= f[h ^ (1 << b)]
    for b in range(4):
        for l in range(16):
            if l & (1 << b):
                f[:, l] ^= f[:, l ^ (1 << b)]
    assert np.array_equal(a[:real], words)
    return a


def cross_tensor(words, k, banks, nbits):
    n = len(words)
    d = np.asarray(words[:, 5 * k:5 * k + 5], np.int64).copy()
    if k:
        d ^= np.asarray(words[:, 5 * k - 5:5 * k], np.int64)
    packed = np.zeros(banks * 16, dtype=np.uint64)
    for j in range(5):
        packed[:n] |= (d[:, j].astype(np.uint64) & 127) << (7 * j)
    f = mobius_low_high(packed, banks, nbits)
    return [sum(int(f[h, l]) << ((l - 1) * NOUT) for l in range(1, 16)) for h in range(banks)]


def params(banks):
    return banks, (banks - 1).bit_length()


def parts_samples(n=20, seed=11):
    LIN = [0, 1, 3, 7]
    NL = [i for i in range(15) if i not in LIN]
    rng = random.Random(seed)
    for _ in range(n):
        nl = NL[:]
        rng.shuffle(nl)
        yield [[LIN[i], nl[2 * i], nl[2 * i + 1]] for i in range(4)] + [nl[8:11]]


def annihilator_bound(pr, target, banks, hmax, nparts=20, seed=11):
    """max sum_i dim(full_i) over sampled 5x3 part decompositions, and its T/pass floor."""
    best = None
    for pts in parts_samples(nparts, seed):
        dims = []
        for part in pts:
            loc = [sum(((x >> (NOUT * i)) & ((1 << NOUT) - 1)) << (NOUT * j)
                       for j, i in enumerate(part)) for x in target[1:hmax]]
            dims.append(len(pr.nullspace(loc, len(part) * NOUT)))
        s = sum(dims)
        if best is None or s > best[0]:
            best = (s, dims)
    cuts = best[0]
    dim = NDIM - cuts
    products = dim // 2 if dim % 2 == 0 else (dim - 1) // 2
    high = (banks - 1) - (banks - 1).bit_length()
    return dict(sum_cuts=cuts, per_block=best[1], dim=dim, products=products,
                high_cache=high, low_cache_coded=6, low_cache_uncoded=11,
                T_loader_coded=products + high + 6, T_loader_uncoded=products + high + 11,
                T_pass_coded=15 * (products + high + 6), T_pass_uncoded=15 * (products + high + 11))


def shipped_plan_cost(submission_npz, plans_dir):
    import glob
    tot = 0
    rows = []
    for f in sorted(glob.glob(str(plans_dir) + "/angle_k_*.json"), key=lambda s: int(s.split("_k_")[1].split(".")[0])):
        s = json.load(open(f))
        n = len(s["explicit_products"])
        rows.append((s["k"], n, n + 69 + 6))
        tot += n
    return dict(per_loader=rows, products=tot, T_pass=tot + 15 * 75)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compiler", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--plans", required=True)
    ap.add_argument("--sel10", required=True)
    args = ap.parse_args()
    pr = load(args.compiler)

    # --- shipped sel=11 compiler: its own report and the analytic floor at the same geometry ---
    W11 = np.asarray(np.load(args.submission)["angle_words"], np.uint8)
    s11 = shipped_plan_cost(args.submission, args.plans)
    B, nb = params(77)
    W11c = complete_words(W11, B, nb)
    t11 = cross_tensor(W11c, 9, B, nb)
    b11 = annihilator_bound(pr, t11, B, hmax=76)
    print("== sel=11, shipped plans ==")
    print("shipped products", s11["products"], "T/pass", s11["T_pass"])
    print("analytic floor (hmax=76)", b11)

    # --- sel=10 ---
    W10 = np.asarray(np.load(args.sel10), np.uint8)
    B, nb = params(64)
    W10c = complete_words(W10, B, nb)
    print("\n== sel=10 (1021,75), 64 banks, 6 high bits ==")
    for k in (0, 4, 9, 14):
        t = cross_tensor(W10c, k, B, nb)
        for hmax in (B, B - 1):
            b = annihilator_bound(pr, t, B, hmax=hmax)
            print("k=%2d hmax=%d -> sum_cuts %d products %d T_coded %d T_uncoded %d T/pass %.1f"
                  % (k, hmax, b["sum_cuts"], b["products"], b["T_loader_coded"],
                     b["T_loader_uncoded"], b["T_pass_coded"]))

    # --- helper-code audit ---
    import json as _json
    def helper_audit(Wc, banks):
        sep = 0
        for j in range(5):
            t = (((Wc[:, j] >> 7) ^ (Wc[:, j] >> 6)) & 1).reshape(banks, 16)
            low = t[0].copy()
            high = t[:, 0] ^ t[0, 0]
            if not np.array_equal(t, high[:, None] ^ low[None, :]):
                sep += 1
        return dict(word_max=int(Wc.max()), uses_bit7=bool(Wc.max() > 127),
                    nonseparable_helpers=sep)
    comp = _json.load(open(str(args.plans) + "/angle_k_9.json"))["padding_completion"]
    W11p = complete_words(W11, 77, 7)
    W11p[1220:] = np.asarray(comp["words"], np.uint8)
    print("\n== helper code audit (h_j = bit6^bit7 must be separable low x high) ==")
    print("shipped sel=11 + plan suffix:", helper_audit(W11p, 77))
    print("real sel=10 (7-bit, no suffix):", helper_audit(W10c, 64))


if __name__ == "__main__":
    main()

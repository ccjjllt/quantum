"""Local structural check of a candidate word table (pure GF(2)/numpy, no chemistry).

    python check_candidate.py CAND.npz [BASE.npz]

Reports, per batch k (5 columns per batch), whether bit 0 of the loaded word column is
identically 0, which makes bit 0 of the DELTA column of a loader whose two batches are
both zero free -> 0 CCX.  Also prints the ANF monomial mass of each bit-0 column.
"""
import sys
import numpy as np

NA = 1219
NQ = 2048
J = 5


def load(p):
    z = np.load(p, allow_pickle=False)
    edges = np.asarray(z["tree_edges"], np.int64) if "tree_edges" in z.files else None
    return np.asarray(z["angle_words"], np.int64), edges


def anf_mass(bits):
    v = np.zeros(NQ, np.uint8)
    v[:NA] = bits
    c = v.copy()
    for i in range(11):
        lo = np.arange(NQ)[((np.arange(NQ) >> i) & 1) == 0]
        c[lo | (1 << i)] ^= c[lo]
    return int(c.sum())


def report(tag, words, base=None):
    print(f"== {tag}: words {words.shape}")
    zero_batches, per_batch = [], []
    for k in range(15):
        cols = range(J * k, J * k + J)
        b0 = words[76:, list(cols)] & 1          # two-body rows only
        b0_all = words[:, list(cols)] & 1        # whole column
        z2 = bool(b0.sum() == 0)
        za = bool(b0_all.sum() == 0)
        mass = sum(anf_mass(words[:, c] & 1) for c in cols)
        per_batch.append({"k": k, "bit0_2body_zero": z2, "bit0_column_zero": za,
                          "bit0_ones_2body": int(b0.sum()), "anf_mass_bit0": mass})
        if za:
            zero_batches.append(k)
        print(f"  batch {k:2d}: bit0 ones(2-body)={b0.sum():4d}  whole-column-zero={za!s:5s}  "
              f"ANF mass(bit0, 5 cols)={mass}")
    saved = [k for k in range(15) if (k == 0 and 0 in zero_batches) or (k > 0 and k in zero_batches and k - 1 in zero_batches)]
    print(f"  batches with bit0 == 0 : {zero_batches}")
    print(f"  loader circuits whose bit0 delta is identically 0: {saved}")
    if base is not None:
        bb = [sum(anf_mass(base[:, c] & 1) for c in range(J * k, J * k + J)) for k in range(15)]
        print(f"  base ANF mass per batch (bit0): {bb}")
    return per_batch, saved


if __name__ == "__main__":
    w, _ = load(sys.argv[1])
    b = load(sys.argv[2])[0] if len(sys.argv) > 2 else None
    report(sys.argv[1].split("/")[-1], w, b)

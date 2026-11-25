import base64
"""Part C - exact gate-level construction + GF(2) check for dfthcsos loaders k=1,2.

Strategy: take the free output-basis mixing found in Part B (CX-only, zero Toffoli),
expand the 35 mixed delta columns in ANF over the 11 address bits (829 don't-cares
zero-padded), build every distinct monomial once as a shared cache (AND tree, HMR-free
uncompute, ancillas reused) and XOR it into every output column that needs it (CX, free).
Then undo the mixing with the inverse CX network so the word register holds the true delta.

Cost model = Toffoli-only (CX/X/HMR/CZ free), exactly the loader convention:
a cache monomial of degree d costs d-1 CCX and is shared across all 35 columns.
The emitted plan is symbolically simulated on all 1219 addresses and compared bit for bit.
"""
import json
import os

import numpy as np

EMBED_B64 = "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"
NA = 1219
NPTS = 2048
OUT = "/content/qcc_runs/qcc-gpu-tensor"
os.makedirs(OUT, exist_ok=True)


def build_delta(aw):
    st = aw.reshape(NA, 15, 5)
    delta = np.zeros((15, 35, NA), dtype=np.uint8)
    for k in range(15):
        for j in range(5):
            for b in range(7):
                v = (st[:, k, j] >> b) & 1
                if k > 0:
                    v ^= (st[:, k - 1, j] >> b) & 1
                delta[k, j * 7 + b] = v
    return delta, st


def mobius_batch(v):
    v = v.copy()
    B = v.shape[0]
    for i in range(11):
        stp = 1 << i
        vv = v.reshape(B, -1, 2, stp)
        vv[:, :, 1, :] ^= vv[:, :, 0, :]
    return v


def mobius_prior(v):
    """Prior-audit convention (v[clear] ^= v[set]); equals ANF of the bit-reversed
    function, i.e. a free GL(11,2) relabelling, and is the convention in which the
    shipped 87.4 monomials/CCX rate was measured."""
    v = v.copy()
    B = v.shape[0]
    for i in range(11):
        stp = 1 << i
        vv = v.reshape(B, -1, 2, stp)
        vv[:, :, 0, :] ^= vv[:, :, 1, :]
    return v


def outmix(cols):
    cols = cols.copy()
    ops = []
    while True:
        pairs = [(i, j) for i in range(35) for j in range(35) if i != j]
        cands = np.stack([cols[j] ^ cols[i] for i, j in pairs])
        masses = mobius_batch(cands).sum(1).astype(np.int64)
        colmass = mobius_batch(cols).sum(1).astype(np.int64)
        gain = masses - colmass[[j for _, j in pairs]]
        k = int(gain.argmin())
        if int(gain[k]) < 0:
            i, j = pairs[k]
            cols[j] ^= cols[i]
            ops.append((i, j))
        else:
            break
    return cols, ops, int(mobius_batch(cols).sum())


def run(k, delta):
    cols = np.zeros((35, NPTS), dtype=np.uint8)
    cols[:, :NA] = delta[k]
    mass0 = int(mobius_batch(cols).sum())
    mass0_prior = int(mobius_prior(cols).sum())
    mixed, ops, mass = outmix(cols)
    mass_prior = int(mobius_prior(mixed).sum())
    anf = mobius_batch(mixed)
    per_col = [np.nonzero(anf[c])[0].tolist() for c in range(35)]
    allmon = sorted({int(m) for ms in per_col for m in ms})
    degrees = {m: bin(m).count("1") for m in allmon}
    cols_of = {m: [] for m in allmon}
    for c in range(35):
        for m in per_col[c]:
            cols_of[int(m)].append(c)
    cost_shared = sum(max(0, degrees[m] - 1) for m in allmon)
    cost_naive = sum(max(0, degrees[m] - 1) for ms in per_col for m in ms)

    # ---- emit + exact symbolic simulation over the 1219 addresses ----
    ADDR = []
    for i in range(11):
        v = 0
        for a in range(NA):
            if (a >> i) & 1:
                v |= (1 << a)
        ADDR.append(v)
    QADDR, QOUT, QANC = 0, 11, 46
    val = [0] * (QANC + 20)
    for i in range(11):
        val[i] = ADDR[i]
    nccx = 0
    max_anc = 0
    for m in allmon:
        d = degrees[m]
        bits = [i for i in range(11) if (m >> i) & 1]
        if d == 0:
            for c in cols_of[m]:
                val[QOUT + c] = ~val[QOUT + c] & ((1 << NA) - 1)   # free X
            continue
        if d == 1:
            for c in cols_of[m]:
                val[QOUT + c] ^= val[QADDR + bits[0]]              # free CX
            continue
        acc = QANC
        val[acc] = ADDR[bits[0]]
        used = [acc]
        for b in bits[1:]:
            nxt = QANC + len(used)
            used.append(nxt)
            val[nxt] = val[acc] & ADDR[b]
            nccx += 1
            acc = nxt
        for c in cols_of[m]:
            val[QOUT + c] ^= val[acc]                              # free CX
        for q in used:                                             # free HMR
            val[q] = 0
        max_anc = max(max_anc, len(used))
    for i, j in reversed(ops):                                     # inverse mixing, free
        val[QOUT + j] ^= val[QOUT + i]
    ok = 0
    for c in range(35):
        want = sum(int(delta[k, c, a]) << a for a in range(NA))
        if val[QOUT + c] == want:
            ok += 1
    Q = 11 + 35 + max_anc
    rec = dict(k=int(k), anf_mass_identity=mass0, anf_mass_mixed=int(mass),
               anf_prior_identity=mass0_prior, anf_prior_mixed=mass_prior,
               distinct_monomials=len(allmon), cost_shared_cache=cost_shared,
               cost_naive_no_share=cost_naive, ccx_emitted=nccx, qubits=Q,
               columns_exact=ok, n_columns=35,
               proj_ccx_at_87_4=round(mass / 87.4, 1))
    print(f"k={k}: mass id={mass0} mixed={mass} mon={len(allmon)} "
          f"cost_shared={cost_shared} naive={cost_naive} emitted_ccx={nccx} Q={Q} "
          f"exact={ok}/35 prior: {mass0_prior}->{mass_prior} "
          f"proj@87.4={rec['proj_ccx_at_87_4']}", flush=True)
    return rec


def main():
    raw = np.frombuffer(base64.b64decode(EMBED_B64), dtype=np.uint8).reshape(2, 35, 153)
    bits = np.unpackbits(raw, axis=-1)[:, :, :NA]
    delta = np.zeros((3, 35, NA), dtype=np.uint8)
    delta[1] = bits[0]
    delta[2] = bits[1]
    res = {}
    for k in (1, 2):
        res[int(k)] = run(k, delta)
    json.dump(res, open(f"{OUT}/chem_partc.json", "w"))
    print("WROTE chem_partc.json", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

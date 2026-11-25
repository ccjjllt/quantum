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


def outmix(cols):
    cols = cols.copy()
    ops = []
    while True:
        pairs = [(i, j) for i in range(35) for j in range(35) if i != j]
        cands = np.stack([cols[j] ^ cols[i] for i, j in pairs])
        masses = mobius_batch(cands).sum(1)
        colmass = mobius_batch(cols).sum(1)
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
    mixed, ops, mass = outmix(cols)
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
               distinct_monomials=len(allmon), cost_shared_cache=cost_shared,
               cost_naive_no_share=cost_naive, ccx_emitted=nccx, qubits=Q,
               columns_exact=ok, n_columns=35,
               proj_ccx_at_87_4=round(mass / 87.4, 1))
    print(f"k={k}: mass id={mass0} mixed={mass} mon={len(allmon)} "
          f"cost_shared={cost_shared} naive={cost_naive} emitted_ccx={nccx} Q={Q} "
          f"exact={ok}/35 proj@87.4={rec['proj_ccx_at_87_4']}", flush=True)
    return rec


def main():
    npz = np.load("/content/qcc_data/dfthcsos/submission.npz", allow_pickle=False)
    aw = np.asarray(npz["angle_words"], np.int64)
    delta, _ = build_delta(aw)
    res = {}
    for k in (1, 2):
        res[int(k)] = run(k, delta)
    json.dump(res, open(f"{OUT}/chem_partc.json", "w"))
    print("WROTE chem_partc.json", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

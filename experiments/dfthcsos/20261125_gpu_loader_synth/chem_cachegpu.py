"""GPU delta-table + GL(11,2) address-basis search for the dfthcsos chemistry loaders.

Part A - exact delta extraction (1219 x 35) from /content/qcc_data/dfthcsos/submission.npz
         angle_words (1219,75 = 15 loaders x 5 words x 7 bits), plus the GF(2) rank census
         that prior CPU work reported (column rank 30/35, bit5==bit6, residual dim R).
Part B - GL(11,2) address-basis search.  CX is free, so every loader may apply its own
         invertible linear address transform (and its inverse) at zero Toffoli cost; the
         same holds for an invertible linear mixing of the 35 output word bits.  We
         minimise the total ANF monomial mass of the 35 delta columns over both groups.
         Lower ANF mass is the direct cost driver (shipped rate ~87 ANF monomials/CCX).

All arithmetic is exact GF(2); the search is over 2048-point truth tables with the 829
don't-care addresses of the 11-bit selection space zero-padded (the canonical extension).
"""
import json
import os
import sys
import time

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = "/content/qcc_runs/qcc-gpu-tensor"
os.makedirs(CKPT, exist_ok=True)
NA = 1219
NPTS = 2048


# ----------------------------------------------------------------- Part A
def build_delta(aw):
    """aw (1219,75) -> delta[k] (35,1219) uint8 and the raw state tensors."""
    st = aw.reshape(NA, 15, 5)            # (addr, k, word j)
    delta = np.zeros((15, 35, NA), dtype=np.uint8)
    for k in range(15):
        for j in range(5):
            for b in range(7):
                v = (st[:, k, j] >> b) & 1
                if k > 0:
                    v = v ^ ((st[:, k - 1, j] >> b) & 1)
                delta[k, j * 7 + b] = v
    return delta, st


def gf2_rank(masks):
    basis = {}
    r = 0
    for v in masks:
        w = v
        while w:
            p = w.bit_length() - 1
            if p in basis:
                w ^= basis[p]
            else:
                basis[p] = w
                r += 1
                break
    return r


def reduce_by(masks, basis):
    out = []
    for v in masks:
        w = v
        while w:
            p = w.bit_length() - 1
            if p in basis:
                w ^= basis[p]
            else:
                break
        out.append(w)
    return out


def part_a(delta, st, aw):
    res = {}
    ADDR = [int("".join(str((a >> i) & 1) for a in range(NA))[::-1], 2) for i in range(11)]
    # MSB-first packing above is just a 1219-bit mask; rebuild cleanly:
    ADDR = []
    for i in range(11):
        m = 0
        for a in range(NA):
            if (a >> i) & 1:
                m |= (1 << a)
        ADDR.append(m)
    print("k  colrank  bit5==bit6  dimR(mod 1,x,pw)  R  anf_mass(zero-pad)")
    for k in range(15):
        cols = [sum(int(delta[k, c, a]) << a for a in range(NA)) for c in range(35)]
        cr = gf2_rank(cols)
        b56 = all(((delta[k, j * 7 + 5] ^ delta[k, j * 7 + 6]).sum() == 0) for j in range(5))
        feats = [((1 << NA) - 1)] + ADDR
        if k > 0:
            for j in range(5):
                pw = 0
                for a in range(NA):
                    if ((st[a, k - 1, j] >> 5) ^ (st[a, k - 1, j] >> 6)) & 1:
                        pw |= (1 << a)
                feats.append(pw)
        basis = {}
        for v in feats:
            w = v
            while w:
                p = w.bit_length() - 1
                if p in basis:
                    w ^= basis[p]
                else:
                    basis[p] = w
                    break
        resid = reduce_by(cols, basis)
        dimR = gf2_rank([r for r in resid if r])
        # zero-padded ANF mass
        mass = 0
        for c in range(35):
            v = np.zeros(NPTS, dtype=np.uint8)
            v[:NA] = delta[k, c]
            for i in range(11):
                stp = 1 << i
                vv = v.reshape(-1, 2, stp)
                vv[:, 0, :] ^= vv[:, 1, :]
            mass += int(v.sum())
        res[k] = dict(colrank=cr, bit5eq6=bool(b56), dimR=dimR, anf_mass=mass)
        print(f"{k:2d} {cr:6d} {str(bool(b56)):>10s} {dimR:15d} {mass:12d}")
    return res


# ----------------------------------------------------------------- Part B
def mobius_mass_batch(cols):
    """cols (B,C,2048) uint8 -> (B,) total ANF mass."""
    B, C, N = cols.shape
    v = cols.clone().reshape(B * C, N)
    for i in range(11):
        stp = 1 << i
        v = v.reshape(-1, 2, stp)
        v[:, 1, :] ^= v[:, 0, :]
        v = v.reshape(B * C, N)
    return v.reshape(B, C, N).sum(dim=-1).long()


def transform_cols_batch(cols1, Ms):
    """cols1 (C,2048); Ms (B,11,11) row-basis matrices -> (B,C,2048)."""
    B = Ms.shape[0]
    C = cols1.shape[0]
    y = torch.arange(NPTS, device=DEV)
    Mc = Ms.detach().cpu().numpy().astype(np.int64)
    addr = torch.zeros(B, NPTS, dtype=torch.long, device=DEV)
    for i in range(11):
        colint = torch.tensor((Mc[:, :, i] * (1 << np.arange(11))[None, :]).sum(1),
                              dtype=torch.long, device=DEV)
        addr ^= ((y >> i) & 1).long()[None, :] * colint[:, None]
    idx = addr[:, None, :].expand(B, C, NPTS)
    return torch.gather(cols1.unsqueeze(0).expand(B, C, NPTS), 2, idx)


def rand_inv(gen):
    M = torch.eye(11, dtype=torch.long, device=DEV)
    n = int(torch.randint(20, 60, (1,), generator=gen, device=DEV))
    for _ in range(n):
        i = int(torch.randint(0, 11, (1,), generator=gen, device=DEV))
        j = int(torch.randint(0, 11, (1,), generator=gen, device=DEV))
        if i != j:
            M[j] ^= M[i]
    return M


def outmix_mass(cols):
    """Greedy free output-basis mixing (CX only): col_j ^= col_i if mass drops."""
    cols = cols.clone()
    rounds = 0
    while rounds < 300:
        rounds += 1
        C = cols.shape[0]
        old = mobius_mass_batch(cols.unsqueeze(0))[0]  # (C,)
        pairs = [(i, j) for i in range(C) for j in range(C) if i != j]
        cands = torch.stack([cols[j] ^ cols[i] for i, j in pairs])
        masses = mobius_mass_batch(cands.unsqueeze(1))[:, 0]
        gain = masses - old[[j for _, j in pairs]]
        k = int(gain.argmin())
        if int(gain[k]) < 0:
            i, j = pairs[k]
            cols[j] ^= cols[i]
        else:
            break
    return cols, int(mobius_mass_batch(cols.unsqueeze(0)).sum().item())


def part_b(delta, budget):
    out = {}
    gen = torch.Generator(device=DEV).manual_seed(7)
    ks = (0, 1, 2, 5, 7, 11)
    per = budget / len(ks)
    for k in ks:
        cols = torch.zeros((35, NPTS), dtype=torch.uint8, device=DEV)
        for c in range(35):
            cols[c, :NA] = torch.tensor(delta[k, c], device=DEV)
        base = int(mobius_mass_batch(cols.unsqueeze(0)).sum().item())
        cols_m, mixed = outmix_mass(cols)
        bestM = torch.eye(11, dtype=torch.long, device=DEV)
        best = int(mixed)
        t0 = time.time()
        it = 0
        while time.time() - t0 < per * 0.9:
            it += 1
            Ms = [rand_inv(gen) for _ in range(64)] + [bestM]
            masses = mobius_mass_batch(transform_cols_batch(cols_m, torch.stack(Ms))).sum(1)
            mi = int(masses.argmin())
            if int(masses[mi]) < best:
                best = int(masses[mi]); bestM = Ms[mi].clone()
            neigh = []
            for i in range(11):
                for j in range(11):
                    if i != j:
                        Mn = bestM.clone(); Mn[j] ^= Mn[i]
                        neigh.append(Mn)
            masses = mobius_mass_batch(transform_cols_batch(cols_m, torch.stack(neigh))).sum(1)
            mi = int(masses.argmin())
            if int(masses[mi]) < best:
                best = int(masses[mi]); bestM = neigh[mi].clone()
            if it % 8 == 0:
                print(f"[gl k={k}] it={it} best={best} base={base} mixed={int(mixed)} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        out[k] = dict(base_mass=base, mixed_mass=int(mixed), gl_mass=int(best),
                      reduction_pct=round(100 * (1 - best / base), 2),
                      M=[[int(x) for x in row] for row in bestM.cpu()])
        print(f"[gl k={k}] base={base} outmix={int(mixed)} gl={best} "
              f"reduction={out[k]['reduction_pct']}%", flush=True)
    torch.save(dict(part_b=out), f"{CKPT}/chem_gl.pt")
    return out


def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 240.0
    print("torch", torch.__version__, "dev", DEV, flush=True)
    npz = np.load("/content/qcc_data/dfthcsos/submission.npz", allow_pickle=False)
    aw = np.asarray(npz["angle_words"], np.int64)
    print("angle_words", aw.shape, "min/max", int(aw.min()), int(aw.max()), flush=True)
    delta, st = build_delta(aw)
    a = part_a(delta, st, aw)
    b = part_b(delta, budget)
    json.dump(dict(part_a=a, part_b=b), open("/content/qcc_runs/qcc-gpu-tensor/chem_gl.json", "w"))
    print("WROTE chem_gl.json", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

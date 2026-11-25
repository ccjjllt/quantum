"""GPU Kauers-Moosbauer-style Flip-Graph rank search for GF(2) bilinear tensors.

Representation
--------------
A tensor T with nW output slices S_k in GF(2)^(nL*nR) has rank <= r iff there are r
rank-1 slices B_t = l_t (x) r_t whose span contains every S_k.  A *vertex* of the flip
graph is an r-term generating set {(l_t, r_t)}; the score is the residual weight
    score(D) = sum_k | S_k mod span{B_t} |,
which is 0 exactly when rank(T) <= r (the output masks m_{t,k} are then solvable and
every term is a real CCX of the block, cost 1 per term).

Moves (all exact, all keep the tensor fixed):
  * single-term flip   : replace (l_t, r_t) by (l_t', r_t')   [basis-change flip]
  * directed flip      : from the heaviest residual slice, propose l_t = e_i, r_t = row_i
  * split / collapse   : r -> r+1 terms (split a term into two), optimise, then project
                         back by dropping each term; a drop that keeps score 0 is a real
                         rank-r decomposition (the KM rank-reduction move).
Search: batched simulated annealing over S vertices at once on the T4.

Batched GF(2) reduction
-----------------------
All rows are packed into 63-bit lanes inside int64 words (top bit always 0 so the SWAR
popcount and arithmetic shifts are exact).  We run a *column sweep* (lane position
p = 0..W-1): the first unused term row with bit p becomes the pivot and is XORed into
every unused row carrying bit p.  Term rows are the only pivot candidates, so the
surviving slice rows are exactly their residuals modulo the term span.  Fully
vectorised over the S-vertex batch.
"""
import base64
import json
import os
import sys
import time
import zlib

import torch

DATA_B64 = "___DATA___"
DATA = json.loads(zlib.decompress(base64.b64decode(DATA_B64)).decode())

CKPT_DIR = "/content/qcc_runs/qcc-gpu-tensor"
os.makedirs(CKPT_DIR, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
RUN_BUDGET = float(os.environ.get("QCC_GPU_BUDGET", "300"))
MODE = "all"

LANE = 63
POP1 = 0x5555555555555555
POP2 = 0x3333333333333333
POP4 = 0x0F0F0F0F0F0F0F0F
POP8 = 0x0101010101010101
LMASK = (1 << LANE) - 1


def popcount(x):
    x = x - ((x >> 1) & POP1)
    x = (x & POP2) + ((x >> 2) & POP2)
    x = (x + (x >> 4)) & POP4
    return (x * POP8) >> 56


def pack_rows(vecs, W):
    words = (W + LANE - 1) // LANE
    out = torch.zeros((len(vecs), words), dtype=torch.long, device=DEV)
    for w in range(words):
        out[:, w] = torch.tensor([(int(v) >> (LANE * w)) & LMASK for v in vecs],
                                 dtype=torch.long, device=DEV)
    return out


def build_term_words(L, R, nL, nR, W):
    S, r = L.shape
    words = (W + LANE - 1) // LANE
    Lb = ((L.unsqueeze(-1) >> torch.arange(nL, device=DEV)) & 1)
    Rb = ((R.unsqueeze(-1) >> torch.arange(nR, device=DEV)) & 1)
    outer = (Lb.unsqueeze(-1) & Rb.unsqueeze(-2)).reshape(S, r, nL * nR)
    pad = words * LANE - nL * nR
    if pad > 0:
        outer = torch.cat([outer, torch.zeros(S, r, pad, dtype=torch.long, device=DEV)], -1)
    outer = outer.reshape(S, r, words, LANE)
    weights = (1 << torch.arange(LANE, device=DEV)).to(torch.long)
    return (outer * weights).sum(-1)


def reduce_scores(term_words, slice_words, nterms):
    S = term_words.shape[0]
    Rrows = nterms + slice_words.shape[0]
    words = term_words.shape[2]
    rows = torch.cat([term_words, slice_words.expand(S, -1, -1)], dim=1).clone()
    used = torch.zeros(S, Rrows, dtype=torch.bool, device=DEV)
    ar = torch.arange(S, device=DEV)
    eligible = (torch.arange(Rrows, device=DEV) < nterms).view(1, Rrows)
    for p in range(words * LANE):
        wp, bp = divmod(p, LANE)
        bit = ((rows[:, :, wp] >> bp) & 1).bool()
        cand = bit & (~used) & eligible
        has = cand.any(1)
        if not has.any():
            continue
        idx = cand.to(torch.int8).argmax(1)
        pivot = rows[ar, idx]
        sel = bit & (~used) & has.unsqueeze(1)
        rows ^= (pivot.unsqueeze(1) * sel.unsqueeze(-1).to(torch.long))
        used[ar[has], idx[has]] = True
        # early exit: once every term row is a pivot, the term span is fully processed
        if bool((used.sum(1) >= nterms).all()):
            break
    resid = rows[:, nterms:, :]
    score = popcount(resid).sum(dim=(1, 2))
    return score, resid


def tensor_to_gpu(e):
    nL, nR, nW = e["nL"], e["nR"], e["nW"]
    W = nL * nR
    slices = [int(x, 16) for x in e["slices"]]
    sw = pack_rows(slices, W)
    known = e["known"]
    L0 = torch.tensor([k[0] for k in known], dtype=torch.long, device=DEV)
    R0 = torch.tensor([k[1] for k in known], dtype=torch.long, device=DEV)
    return dict(nL=nL, nR=nR, nW=nW, W=W, slices=sw, L0=L0, R0=R0,
                nterms=e["nterms"], stage=e["stage"],
                rankL=e.get("rankL"), rankR=e.get("rankR"))


def random_terms(nL, nR, r, S, gen):
    L = torch.randint(1, 1 << nL, (S, r), generator=gen, device=DEV, dtype=torch.long)
    R = torch.randint(1, 1 << nR, (S, r), generator=gen, device=DEV, dtype=torch.long)
    return L, R


def mutate(L, R, resid, nL, nR, r, gen):
    S = L.shape[0]
    ar = torch.arange(S, device=DEV)
    t = torch.randint(0, r, (S,), generator=gen, device=DEV)
    kind = torch.randint(0, 6, (S,), generator=gen, device=DEV)
    bitL = torch.randint(0, nL, (S,), generator=gen, device=DEV)
    bitR = torch.randint(0, nR, (S,), generator=gen, device=DEV)
    L2, R2 = L.clone(), R.clone()
    curL = L[ar, t]
    curR = R[ar, t]
    m = kind == 0
    L2[ar[m], t[m]] = curL[m] ^ (1 << bitL[m])
    m = kind == 1
    R2[ar[m], t[m]] = curR[m] ^ (1 << bitR[m])
    m = kind == 2
    L2[ar[m], t[m]] = curL[m] ^ (1 << bitL[m])
    R2[ar[m], t[m]] = curR[m] ^ (1 << bitR[m])
    m = kind == 3
    L2[ar[m], t[m]] = torch.randint(1, 1 << nL, (int(m.sum()),), generator=gen,
                                    device=DEV, dtype=torch.long)
    m = kind == 4
    R2[ar[m], t[m]] = torch.randint(1, 1 << nR, (int(m.sum()),), generator=gen,
                                    device=DEV, dtype=torch.long)
    m5 = kind == 5
    if m5.any():
        sub = resid[m5]
        pc = popcount(sub).sum(-1)
        k = pc.argmax(1)
        row_words = sub[torch.arange(sub.shape[0], device=DEV), k]
        unpacked = ((row_words.unsqueeze(-1) >> torch.arange(LANE, device=DEV)) & 1)
        unpacked = unpacked.reshape(sub.shape[0], -1)[:, : nL * nR]
        mat = unpacked.reshape(-1, nL, nR)
        i = mat.sum(-1).argmax(1)
        pick = mat[torch.arange(mat.shape[0], device=DEV), i]
        ii = torch.where(m5)[0]
        L2[ii, t[ii]] = (1 << i).to(torch.long)
        nz = pick.sum(-1) > 0
        R2[ii[nz], t[ii[nz]]] = (pick[nz] * (1 << torch.arange(nR, device=DEV))).sum(-1)
    L2.clamp_(min=1)
    R2.clamp_(min=1)
    return L2, R2


def anneal(L, R, scores, resid, e, budget, gen, tag, ckpt):
    nL, nR, W = e["nL"], e["nR"], e["W"]
    r = L.shape[1]
    S = L.shape[0]
    cur = scores.clone()
    best_score = int(cur.min())
    bi = int(cur.argmin())
    best = (L[bi].clone(), R[bi].clone())
    t0 = time.time()
    flips = 0
    it = 0
    last_ck = t0
    trail = [(0.0, best_score)]
    while time.time() - t0 < budget:
        it += 1
        L2, R2 = mutate(L, R, resid, nL, nR, r, gen)
        sc2, resid2 = reduce_scores(build_term_words(L2, R2, nL, nR, W), e["slices"], r)
        flips += S
        Tcur = max(0.12, 1.2 * (0.02 / 1.2) ** ((time.time() - t0) / max(budget, 1e-9)))
        delta = sc2.to(torch.float64) - cur.to(torch.float64)
        acc = (delta <= 0) | (torch.rand(S, generator=gen, device=DEV) < torch.exp(-delta / Tcur))
        L = torch.where(acc.unsqueeze(1), L2, L)
        R = torch.where(acc.unsqueeze(1), R2, R)
        resid = torch.where(acc.view(S, 1, 1), resid2, resid)
        cur = torch.where(acc, sc2, cur)
        m = int(cur.min())
        if m < best_score:
            best_score = m
            bi = int(cur.argmin())
            best = (L[bi].clone(), R[bi].clone())
            trail.append((round(time.time() - t0, 1), best_score))
        if m == 0:
            break
        if it % 250 == 0:
            k = max(1, S // 4)
            worst = cur.topk(k).indices
            L[worst], R[worst] = random_terms(nL, nR, r, k, gen)
            scores, resid = reduce_scores(build_term_words(L, R, nL, nR, W), e["slices"], r)
            cur = scores.clone()
        if time.time() - last_ck > 40:
            torch.save(dict(tag=tag, r=r, it=it, best=best_score, L=best[0].cpu(),
                            R=best[1].cpu(), flips=flips, sec=time.time() - t0),
                       f"{CKPT_DIR}/{ckpt}")
            last_ck = time.time()
    dt = time.time() - t0
    return dict(tag=tag, r=r, best=best_score, L=best[0], R=best[1],
                iters=it, flips=flips, sec=dt, flip_s=flips / max(dt, 1e-9), trail=trail)


def run_tensor(name, e, budget, S, seed0=0):
    e = tensor_to_gpu(e)
    nL, nR, W, base = e["nL"], e["nR"], e["W"], e["nterms"]
    gen = torch.Generator(device=DEV).manual_seed(seed0)
    print(f"\n=== {name}: nL={nL} nR={nR} nW={e['nW']} terms={base} "
          f"rankL={e['rankL']} rankR={e['rankR']} S={S}", flush=True)
    out = dict(name=name, nterms=base)

    # sensitivity control: r = base, start = known minus one + random
    r = base
    L, R = random_terms(nL, nR, r, S, gen)
    L[:, : r - 1] = e["L0"][: r - 1]
    R[:, : r - 1] = e["R0"][: r - 1]
    sc, resid = reduce_scores(build_term_words(L, R, nL, nR, W), e["slices"], r)
    print(f"  control r={r}: init best={int(sc.min())}", flush=True)
    c = anneal(L, R, sc, resid, e, budget * 0.35, gen, f"{name}_ctrl", f"ckpt_{name}_ctrl.pt")
    print(f"  control r={r}: best={c['best']} ({c['sec']:.0f}s {c['flip_s']:.0f} flips/s) "
          f"RECOVERED={c['best']==0}", flush=True)
    out["control"] = dict(r=r, best=c["best"], flip_s=round(c["flip_s"]), sec=round(c["sec"], 1))

    # target: r = base - 1
    r = base - 1
    L, R = random_terms(nL, nR, r, S, gen)
    L[:, :r] = e["L0"][:r]
    R[:, :r] = e["R0"][:r]
    sc, resid = reduce_scores(build_term_words(L, R, nL, nR, W), e["slices"], r)
    print(f"  target r={r}: init best={int(sc.min())}", flush=True)
    t = anneal(L, R, sc, resid, e, budget * 0.50, gen, f"{name}_tgt", f"ckpt_{name}_tgt.pt")
    print(f"  target r={r}: best={t['best']} ({t['sec']:.0f}s {t['flip_s']:.0f} flips/s) "
          f"trail={t['trail'][-5:]}", flush=True)

    # split/collapse: r+1 terms, then project down by dropping each term
    rs = base
    Ls, Rs = random_terms(nL, nR, rs, max(8, S // 4), gen)
    Ls[:, : r] = t["L"]
    Rs[:, : r] = t["R"]
    sc, resid = reduce_scores(build_term_words(Ls, Rs, nL, nR, W), e["slices"], rs)
    s = anneal(Ls, Rs, sc, resid, e, budget * 0.15, gen, f"{name}_split", f"ckpt_{name}_split.pt")
    # project: drop each of the rs terms, evaluate r-term sets in one batch
    Lp = torch.stack([s["L"][torch.arange(r, device=DEV)] for _ in range(rs)])  # placeholder
    drop_sets_L, drop_sets_R = [], []
    for j in range(rs):
        keep = torch.cat([torch.arange(0, j, device=DEV), torch.arange(j + 1, rs, device=DEV)])
        drop_sets_L.append(s["L"][keep])
        drop_sets_R.append(s["R"][keep])
    Lp = torch.stack(drop_sets_L)
    Rp = torch.stack(drop_sets_R)
    psc, _ = reduce_scores(build_term_words(Lp, Rp, nL, nR, W), e["slices"], base - 1)
    proj_best = int(psc.min())
    print(f"  split r={rs} best={s['best']} -> drop projection r={rs-1} best={proj_best}",
          flush=True)
    out["target"] = dict(r=base - 1, best=t["best"], flip_s=round(t["flip_s"]),
                         sec=round(t["sec"], 1), trail=t["trail"][-8:])
    out["split"] = dict(r=rs, best=s["best"], proj_best=proj_best,
                        flip_s=round(s["flip_s"]))
    out["best_overall"] = min(t["best"], proj_best, s["best"])
    torch.save(dict(name=name, control=c["best"], target=t["best"], split=s["best"],
                    proj=proj_best, r=base - 1, L=t["L"].cpu(), R=t["R"].cpu()),
               f"{CKPT_DIR}/result_{name}.pt")
    return out


def solo42(budget):
    """Dedicated r=41 intensification on the GF(2^12) multiplication block."""
    e = tensor_to_gpu(DATA["42"])
    nL, nR, W, base = e["nL"], e["nR"], e["W"], e["nterms"]
    r = base - 1
    gen = torch.Generator(device=DEV).manual_seed(12345)
    S = 4096
    L, R = random_terms(nL, nR, r, S, gen)
    L[:, :r] = e["L0"][:r]
    R[:, :r] = e["R0"][:r]
    sc, resid = reduce_scores(build_term_words(L, R, nL, nR, W), e["slices"], r)
    print(f"[solo42] r={r} S={S} init best={int(sc.min())}", flush=True)
    a = anneal(L, R, sc, resid, e, budget * 0.45, gen, "solo42", "ckpt_solo42.pt")
    print(f"[solo42] SA best={a['best']} flips/s={a['flip_s']:.0f}", flush=True)
    bL, bR, bsc = a["L"].clone(), a["R"].clone(), a["best"]
    gL, gR, gsc = bL.clone(), bR.clone(), bsc
    t0 = time.time()
    sweeps = 0
    improved = []
    while time.time() - t0 < budget * 0.55 and gsc > 0:
        sweeps += 1
        candL, candR = [], []
        # exhaustive single-bit flips of every factor of every term
        for t in range(r):
            for i in range(nL):
                L2 = bL.clone(); L2[t] ^= (1 << i)
                if int(L2[t]) != 0:
                    candL.append(L2); candR.append(bR.clone())
            for j in range(nR):
                R2 = bR.clone(); R2[t] ^= (1 << j)
                if int(R2[t]) != 0:
                    candL.append(bL.clone()); candR.append(R2)
        CL = torch.stack(candL); CR = torch.stack(candR)
        cs, _ = reduce_scores(build_term_words(CL, CR, nL, nR, W), e["slices"], r)
        m = int(cs.min())
        if m < bsc:
            k = int(cs.argmin())
            bL, bR, bsc = CL[k].clone(), CR[k].clone(), m
            if bsc < gsc:
                gL, gR, gsc = bL.clone(), bR.clone(), bsc
                improved.append((round(time.time() - t0, 1), bsc))
            print(f"[solo42] sweep {sweeps}: single-bit descent -> {bsc}", flush=True)
            continue
        # directed: heaviest residual slice -> new term (e_i, row_i) or (col_j, e_j)
        scb, resb = reduce_scores(build_term_words(bL[None], bR[None], nL, nR, W),
                                  e["slices"], r)
        mat = ((resb[0, :, :].unsqueeze(-1) >> torch.arange(LANE, device=DEV)) & 1)
        mat = mat.reshape(e["nW"], -1)[:, : nL * nR].reshape(e["nW"], nL, nR)
        w = mat.reshape(e["nW"], -1).sum(-1)
        order = w.argsort(descending=True)[:3]
        dL, dR = [], []
        for kk in order.tolist():
            M = mat[kk]
            for i in range(nL):
                row = M[i]
                if int(row.sum()) > 0:
                    rv = int((row * (1 << torch.arange(nR, device=DEV))).sum())
                    for t in range(r):
                        L2 = bL.clone(); R2 = bR.clone()
                        L2[t] = 1 << i; R2[t] = rv
                        dL.append(L2); dR.append(R2)
            for j in range(nR):
                col = M[:, j]
                if int(col.sum()) > 0:
                    cv = int((col * (1 << torch.arange(nL, device=DEV))).sum())
                    for t in range(r):
                        L2 = bL.clone(); R2 = bR.clone()
                        L2[t] = cv; R2[t] = 1 << j
                        dL.append(L2); dR.append(R2)
        if dL:
            DL = torch.stack(dL); DR = torch.stack(dR)
            ds, _ = reduce_scores(build_term_words(DL, DR, nL, nR, W), e["slices"], r)
            dm = int(ds.min())
            if dm < bsc:
                k = int(ds.argmin())
                bL, bR, bsc = DL[k].clone(), DR[k].clone(), dm
                if bsc < gsc:
                    gL, gR, gsc = bL.clone(), bR.clone(), bsc
                    improved.append((round(time.time() - t0, 1), bsc))
                print(f"[solo42] sweep {sweeps}: directed descent -> {bsc}", flush=True)
                continue
        # ILS kick: perturb the best vertex on 3 random terms, then single-bit descent
        kickL = bL.clone(); kickR = bR.clone()
        for _ in range(3):
            t = int(torch.randint(0, r, (1,), generator=gen, device=DEV))
            kickL[t] ^= (1 << int(torch.randint(0, nL, (1,), generator=gen, device=DEV)))
            kickR[t] ^= (1 << int(torch.randint(0, nR, (1,), generator=gen, device=DEV)))
            kickL[t] = torch.clamp(kickL[t], min=1)
            kickR[t] = torch.clamp(kickR[t], min=1)
        bL, bR = kickL, kickR
        ks, _ = reduce_scores(build_term_words(bL[None], bR[None], nL, nR, W),
                              e["slices"], r)
        bsc = int(ks[0])
        if bsc == 0:
            gL, gR, gsc = bL.clone(), bR.clone(), 0
            print("[solo42] FOUND rank-41 decomposition!", flush=True)
            break
    print(f"[solo42] final best={gsc} sweeps={sweeps} trail={improved[-8:]}", flush=True)
    torch.save(dict(name="solo42", r=r, best=gsc, L=gL.cpu(), R=gR.cpu()),
               f"{CKPT_DIR}/result_solo42.pt")
    return dict(best=gsc, sweeps=sweeps, trail=improved[-8:])


def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else RUN_BUDGET
    if MODE == "solo42":
        print("[solo42]", json.dumps(solo42(budget)), flush=True)
        print("DONE", flush=True)
        return
    print("torch", torch.__version__, "dev", DEV, flush=True)
    test = torch.tensor([0, 1, 3, 255, (1 << 40) + 7, (1 << 62) + 1],
                        dtype=torch.long, device=DEV)
    print("popcount test", popcount(test).tolist(), "expect [0,1,2,8,4,2]", flush=True)
    order = [("42", 2048), ("70", 256), ("99", 128)]
    parts = [0.50, 0.28, 0.22]
    results = []
    for (key, S), frac in zip(order, parts):
        results.append(run_tensor("t" + key, DATA[key], budget * frac, S))
    print("\nSUMMARY " + json.dumps(results), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

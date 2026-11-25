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

DATA_B64 = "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"
DATA = json.loads(zlib.decompress(base64.b64decode(DATA_B64)).decode())

CKPT_DIR = "/content/qcc_runs/qcc-gpu-tensor"
os.makedirs(CKPT_DIR, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
RUN_BUDGET = float(os.environ.get("QCC_GPU_BUDGET", "420"))
MODE = "solo42"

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

"""Census 2: rank anatomy of ALL depth-1 pure blocks including the large k*42 chains,
plus layer histograms for multi-depth chains.

For every maximal pure CX/X/SWAP/CCX run with >= 6 CCX:
  n_ccx, is_depth1, layer_hist, n_out_nonlin, rank_L, rank_R, rank_all,
  n_distinct_pairs, incidence, out_mask_hist
Aggregated per (stage, n_ccx); up to 2 full term dumps for the largest depth-1 families.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import lzma
from pathlib import Path
import shutil
import sys
import time

WORK = Path("/kaggle/working")
input_root = Path("/kaggle/input")
META_OPS = ("APPEND_TO_REGISTER", "REGISTER", "INFO_TAG", "SEMANTIC", "ANNOTATION")
PURE = {"X": 0, "CX": 1, "SWAP": 2, "CCX": 3}
CONST_BIT = 1 << 900
PROD_BASE = 901
DUMP_SIZES = {504, 588, 624, 630, 672, 714, 798, 966, 1050, 1134, 1218, 1302, 1470}


def find_dqi_dir() -> Path:
    return next(p for p in input_root.rglob("dqi") if p.is_dir() and "quantum-ai-32-85306-task-generators" in p.as_posix())


def build_stage_files(dqi_dir: Path) -> list[dict]:
    sys.path.insert(0, str(dqi_dir))
    from arithmetic import emit_product
    out_dir = Path("/tmp/census2_stages")
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for idx, st in enumerate(json.loads((dqi_dir / "stages.json").read_text())):
        if "kmx" not in st and "field" not in st:
            continue
        sname = f"{idx:02d}_field_{st['field']}" if "field" in st else f"{idx:02d}_" + Path(st["kmx"]).name.replace(".kmx.xz", "")
        dst = out_dir / f"{sname}.kmx"
        with dst.open("wb") as sout:
            if "field" in st:
                for part in st["d16"]:
                    if "product" in part:
                        emit_product(sout, dqi_dir / part["product"])
                    else:
                        with lzma.open(dqi_dir / part["kmx"], "rb") as src:
                            shutil.copyfileobj(src, sout, length=1 << 20)
            else:
                with lzma.open(dqi_dir / st["kmx"], "rb") as src:
                    shutil.copyfileobj(src, sout, length=1 << 20)
        files.append({"idx": idx, "name": sname, "path": str(dst)})
    return files


def parse_line(line: str):
    parts = line.split()
    if not parts or parts[0] in META_OPS:
        return None
    op = parts[0]
    cond = None
    args = parts[1:]
    if "if" in args:
        ci = args.index("if")
        cond = int(args[ci + 1][1:])
        args = args[:ci]
    qs = [int(a[1:]) for a in args if a.startswith("q") and a[1:].isdigit()]
    bs = [int(a[1:]) for a in args if a.startswith("b") and a[1:].isdigit()]
    return op, qs, bs, cond


def basis_of(vecs):
    b = {}
    for v in vecs:
        w = v
        while w:
            lsb = w & -w
            if lsb in b:
                w ^= b[lsb]
            else:
                b[lsb] = w
                break
    return b


def rank(vecs):
    return len(basis_of(vecs))


def analyze(ops):
    state = {}
    prods = []
    touched = set()

    def get(q):
        s = state.get(q)
        if s is None:
            s = 1 << q
            state[q] = s
        return s

    for k, a, b, c in ops:
        if k == 0:
            touched.add(a)
            state[a] = get(a) ^ CONST_BIT
        elif k == 1:
            touched.update((a, b))
            state[b] = get(b) ^ get(a)
        elif k == 2:
            touched.update((a, b))
            state[a], state[b] = get(b), get(a)
        else:
            touched.update((a, b, c))
            m1, m2 = get(a), get(b)
            prods.append((m1, m2, c))
            state[c] = get(c) ^ (1 << (PROD_BASE + len(prods) - 1))
    n = len(prods)
    allp = ((1 << n) - 1) << PROD_BASE
    d1 = sum(1 for m1, m2, _ in prods if ((m1 | m2) & allp) == 0)
    live = 0
    outs = []
    for q in sorted(touched):
        s = state.get(q, 1 << q)
        pm = s & allp
        if pm:
            live |= pm
            outs.append((q, pm))
    res = {"n_ccx": n, "depth1": d1, "is_depth1": d1 == n, "n_out": len(outs)}
    if d1 != n:
        pd = [0] * n
        layers = Counter()
        for i, (m1, m2, _) in enumerate(prods):
            pm = (m1 | m2) >> PROD_BASE
            d = 1
            while pm:
                lsb = pm & -pm
                d = max(d, pd[lsb.bit_length() - 1] + 1)
                pm ^= lsb
            pd[i] = d
            layers[d] += 1
        res["layers"] = dict(sorted(layers.items()))
        return res
    live_idx = [i for i in range(n) if (live >> (PROD_BASE + i)) & 1]
    L = [prods[i][0] for i in live_idx]
    R = [prods[i][1] for i in live_idx]
    term_out = defaultdict(int)
    for j, (q, pm) in enumerate(outs):
        m = pm >> PROD_BASE
        while m:
            lsb = m & -m
            term_out[lsb.bit_length() - 1] |= 1 << j
            m ^= lsb
    pairset = {(min(a, b), max(a, b)) for a, b in zip(L, R)}
    res.update({
        "n_live": len(live_idx),
        "rank_L": rank(L),
        "rank_R": rank(R),
        "rank_all": rank(L + R),
        "distinct_pairs": len(pairset),
        "incidence": sum(v.bit_count() for v in term_out.values()),
        "out_hist": dict(sorted(Counter(v.bit_count() for v in term_out.values()).items())),
    })
    return res


def main():
    t0 = time.time()
    dqi_dir = find_dqi_dir()
    stages = build_stage_files(dqi_dir)
    print("built", round(time.time() - t0, 1), flush=True)
    out = {"stages": {}}
    for st in stages:
        sname = st["name"]
        fam = defaultdict(lambda: {"count": 0, "T": 0, "shapes": Counter(), "layers": Counter(), "reps": []})
        cur, cur_start, cur_n, cur_ops = [], 0, 0, 0
        opidx = 0
        with open(st["path"], "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                p = parse_line(raw.strip())
                if p is None:
                    continue
                op, qs, bs, cond = p
                code = PURE.get(op)
                if code is not None and cond is None and not bs:
                    if not cur:
                        cur_start = opidx
                    cur.append((code, qs[0] if qs else 0, qs[1] if len(qs) > 1 else 0, qs[2] if len(qs) > 2 else 0))
                    if op == "CCX":
                        cur_n += 1
                else:
                    if cur and cur_n >= 6:
                        a = analyze(cur)
                        f = fam[cur_n]
                        f["count"] += 1
                        f["T"] += cur_n
                        key = (a["is_depth1"], a["n_out"], a.get("rank_L"), a.get("rank_R"), a.get("rank_all"),
                               a.get("distinct_pairs"), a.get("incidence"))
                        f["shapes"][key] += 1
                        if "layers" in a:
                            f["layers"][json.dumps(a["layers"])] += 1
                        if a["is_depth1"] and cur_n in DUMP_SIZES and len(f["reps"]) < 2:
                            a["stage"] = sname
                            a["op_range"] = [cur_start, opidx]
                            a["terms"] = [[prods_l, prods_r, term_out_om] for prods_l, prods_r, term_out_om in dump_terms(cur)]
                            f["reps"].append(a)
                    cur, cur_n = [], 0
                opidx += 1
            if cur and cur_n >= 6:
                a = analyze(cur)
                f = fam[cur_n]
                f["count"] += 1
                f["T"] += cur_n
                key = (a["is_depth1"], a["n_out"], a.get("rank_L"), a.get("rank_R"), a.get("rank_all"),
                       a.get("distinct_pairs"), a.get("incidence"))
                f["shapes"][key] += 1
        out["stages"][sname] = {
            n: {"count": v["count"], "T": v["T"],
                "shapes": [[list(k), c] for k, c in v["shapes"].items()],
                "layers": v["layers"].most_common(4),
                "reps": v["reps"]}
            for n, v in sorted(fam.items(), key=lambda kv: -kv[1]["T"])[:16]
        }
        print(f"{sname} done {time.time()-t0:.0f}s", flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    (WORK / "census2.json").write_text(json.dumps(out, indent=1))
    print("DONE", out["elapsed_s"], flush=True)


def dump_terms(ops):
    """Re-simulate a depth-1 block and return [l, r, out_mask] over local coordinates."""
    state = {}
    prods = []
    touched = set()

    def get(q):
        s = state.get(q)
        if s is None:
            s = 1 << q
            state[q] = s
        return s

    for k, a, b, c in ops:
        if k == 0:
            touched.add(a)
            state[a] = get(a) ^ CONST_BIT
        elif k == 1:
            touched.update((a, b))
            state[b] = get(b) ^ get(a)
        elif k == 2:
            touched.update((a, b))
            state[a], state[b] = get(b), get(a)
        else:
            touched.update((a, b, c))
            m1, m2 = get(a), get(b)
            prods.append((m1, m2, c))
            state[c] = get(c) ^ (1 << (PROD_BASE + len(prods) - 1))
    n = len(prods)
    allp = ((1 << n) - 1) << PROD_BASE
    live = 0
    outs = []
    for q in sorted(touched):
        s = state.get(q, 1 << q)
        pm = s & allp
        if pm:
            live |= pm
            outs.append((q, pm))
    live_idx = [i for i in range(n) if (live >> (PROD_BASE + i)) & 1]
    L = [prods[i][0] for i in live_idx]
    R = [prods[i][1] for i in live_idx]
    # combined coordinate basis
    basis = basis_of(L + R)
    order = sorted(basis)
    idx = {p: i for i, p in enumerate(order)}

    def co(v):
        row = 0
        w = v
        while w:
            lsb = w & -w
            w ^= basis[lsb]
            row ^= 1 << idx[lsb]
        return row

    lco = [co(v) for v in L]
    rco = [co(v) for v in R]
    term_out = defaultdict(int)
    for j, (q, pm) in enumerate(outs):
        m = pm >> PROD_BASE
        while m:
            lsb = m & -m
            term_out[lsb.bit_length() - 1] |= 1 << j
            m ^= lsb
    return [(lco[k], rco[k], term_out.get(ti, 0)) for k, ti in enumerate(live_idx)]


if __name__ == "__main__":
    main()

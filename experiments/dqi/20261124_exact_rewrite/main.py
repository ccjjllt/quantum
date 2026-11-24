"""Exact block census of 4b572141: GF(2) bilinear tensors for repeated pure CX+CCX
block families, isolated 1/2-CCX inventory, and conditional-gate breakdown.

No simulation, no kickmix: only the tonylica generator KMX text is parsed.
Outputs (in /kaggle/working): census.json, census_samples.txt
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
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

DUMP_SIZES = {6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 20, 24, 25, 26, 28, 30, 35,
              36, 42, 48, 49, 70, 73, 84, 96, 99, 126, 140, 198}
SAMPLE_SIZES = {26, 42, 70, 84, 99}
MAX_FULL = 260      # only fully tensor-analyze blocks up to this many CCX
MAX_OUT = 80


def find_dqi_dir() -> Path:
    return next(p for p in input_root.rglob("dqi") if p.is_dir() and "quantum-ai-32-85306-task-generators" in p.as_posix())


def build_stage_files(dqi_dir: Path) -> list[dict]:
    sys.path.insert(0, str(dqi_dir))
    from arithmetic import emit_product

    out_dir = Path("/tmp/census_stages")
    out_dir.mkdir(parents=True, exist_ok=True)
    stages_cfg = json.loads((dqi_dir / "stages.json").read_text())
    files = []
    for idx, st in enumerate(stages_cfg):
        if "kmx" not in st and "field" not in st:
            continue
        if "field" in st:
            sname = f"{idx:02d}_field_{st['field']}"
        else:
            sname = f"{idx:02d}_" + Path(st["kmx"]).name.replace(".kmx.xz", "")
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


def gf2_basis(vecs):
    basis = {}
    for v in vecs:
        w = v
        while w:
            lsb = w & -w
            if lsb in basis:
                w ^= basis[lsb]
            else:
                basis[lsb] = w
                break
    return basis


def rank(vecs) -> int:
    return len(gf2_basis(vecs))


def to_coords(vecs):
    basis = gf2_basis(vecs)
    order = sorted(basis)
    idx = {lsb: i for i, lsb in enumerate(order)}
    out = []
    for v in vecs:
        row = 0
        w = v
        while w:
            lsb = w & -w
            w ^= basis[lsb]
            row ^= 1 << idx[lsb]
        out.append(row)
    return out, len(order)


def analyze_block(ops, full: bool) -> dict:
    state: dict[int, int] = {}
    prods = []
    touched = set()

    def get(q):
        s = state.get(q)
        if s is None:
            s = 1 << q
            state[q] = s
        return s

    for i, (k, a, b, c) in enumerate(ops):
        if k == 0:
            touched.add(a)
            state[a] = get(a) ^ CONST_BIT
        elif k == 1:
            touched.update((a, b))
            state[b] = get(b) ^ get(a)
        elif k == 2:
            touched.update((a, b))
            sa, sb = get(a), get(b)
            state[a], state[b] = sb, sa
        else:
            touched.update((a, b, c))
            m1, m2 = get(a), get(b)
            prods.append((m1, m2, c))
            state[c] = get(c) ^ (1 << (PROD_BASE + len(prods) - 1))

    n_ccx = len(prods)
    all_prod_mask = ((1 << n_ccx) - 1) << PROD_BASE
    depth1 = sum(1 for m1, m2, _ in prods if ((m1 | m2) & all_prod_mask) == 0)
    live_mask = 0
    outs = []
    for q in sorted(touched):
        s = state.get(q, 1 << q)
        pm = s & all_prod_mask
        if pm:
            live_mask |= pm
            outs.append((q, pm, s ^ pm))
    in_mask = 0
    for m1, m2, _ in prods:
        in_mask |= (m1 | m2) & ((1 << 900) - 1)

    res = {
        "n_ops": len(ops),
        "n_ccx": n_ccx,
        "depth1_ccx": depth1,
        "is_depth1": depth1 == n_ccx,
        "n_live_prods": live_mask.bit_count(),
        "n_out_nonlin": len(outs),
        "n_in_qubits": in_mask.bit_count(),
    }
    if depth1 != n_ccx:
        p_depth = [0] * n_ccx
        layers = Counter()
        for i, (m1, m2, _) in enumerate(prods):
            pm = (m1 | m2) >> PROD_BASE
            d = 1
            while pm:
                lsb = pm & -pm
                d = max(d, p_depth[lsb.bit_length() - 1] + 1)
                pm ^= lsb
            p_depth[i] = d
            layers[d] += 1
        res["layer_sizes"] = dict(sorted(layers.items())[:12])
        return res
    if not full:
        return res

    live_idx = [i for i in range(n_ccx) if (live_mask >> (PROD_BASE + i)) & 1]
    lmasks = [prods[i][0] for i in live_idx]
    rmasks = [prods[i][1] for i in live_idx]
    allrows, nall = to_coords(lmasks + rmasks)
    lco = allrows[:len(lmasks)]
    rco = allrows[len(lmasks):]

    term_out = defaultdict(int)
    for j, (q, pm, lin) in enumerate(outs):
        m = pm >> PROD_BASE
        while m:
            lsb = m & -m
            term_out[lsb.bit_length() - 1] |= 1 << j
            m ^= lsb
    terms = [(lco[k], rco[k], term_out.get(ti, 0)) for k, ti in enumerate(live_idx)]

    lin_rows, _ = to_coords([lin for _, _, lin in outs])

    def slice_matrix_rank(j: int) -> int:
        rows = [0] * nall
        for l, r, om in terms:
            if (om >> j) & 1:
                m = l
                while m:
                    lsb = m & -m
                    rows[lsb.bit_length() - 1] ^= r
                    m ^= lsb
        return rank(rows)

    slice_ranks = [slice_matrix_rank(j) for j in range(len(outs))]

    pair_set = {(min(l, r), max(l, r)) for l, r, _ in terms}
    phys = []
    for k, ti in enumerate(live_idx):
        tgt = []
        m = term_out.get(ti, 0)
        while m:
            lsb = m & -m
            tgt.append(outs[lsb.bit_length() - 1][0])
            m ^= lsb
        phys.append((prods[ti][0], prods[ti][1], tuple(tgt)))
    res.update({
        "rank_L": rank(lco),
        "rank_R": rank(rco),
        "rank_all": nall,
        "n_distinct_pairs": len(pair_set),
        "symmetric_terms": all((min(l, r), max(l, r)) in pair_set for l, r, _ in terms),
        "incidence_total": sum(om.bit_count() for _, _, om in terms),
        "out_mask_hist": dict(sorted(Counter(om.bit_count() for _, _, om in terms).items())),
        "slice_ranks": slice_ranks,
        "slice_rank_max": max(slice_ranks) if slice_ranks else 0,
        "out_wires": [q for q, _, _ in outs],
        "terms": [[l, r, om] for l, r, om in terms],
        "out_linear": lin_rows,
        "physical_fp": hashlib.sha256(json.dumps(sorted(phys)).encode()).hexdigest()[:16],
        "phys_terms": [[hex(a), hex(b), list(t)] for a, b, t in phys[:160]],
    })
    return res


def main() -> None:
    t0 = time.time()
    dqi_dir = find_dqi_dir()
    stage_files = build_stage_files(dqi_dir)
    sha = {}
    for st in stage_files:
        with open(st["path"], "rb") as f:
            sha[st["name"]] = hashlib.file_digest(f, "sha256").hexdigest()
    print("stages built", round(time.time() - t0, 1), flush=True)

    census = {"stage_sha256": sha, "stages": {}}
    samples = []

    for st in stage_files:
        sname = st["name"]
        hist = Counter()
        fam = defaultdict(lambda: {"count": 0, "total_ccx": 0, "fps": Counter(), "reps": [], "sample": []})
        iso = Counter()
        iso_samples = []
        cond_paid = Counter()
        cond_bits = Counter()
        n_ccx_total = 0
        n_ccz_total = 0
        total_ops = 0
        opidx = 0
        cur, cur_start, cur_nccx, buf = [], 0, 0, []
        recent = deque(maxlen=8)

        def flush(end_idx):
            nonlocal cur, cur_nccx
            if cur and cur_nccx > 0:
                hist[cur_nccx] += 1
                if cur_nccx <= 2:
                    iso[cur_nccx] += 1
                    if len(iso_samples) < 10:
                        iso_samples.append({"op_range": [cur_start, end_idx],
                                            "before": list(recent), "text": buf[:40]})
                elif cur_nccx >= 6:
                    a = analyze_block(cur, full=(cur_nccx <= MAX_FULL))
                    key = (cur_nccx, a["is_depth1"], a.get("n_out_nonlin"), a.get("rank_L"), a.get("rank_R"))
                    f = fam[key]
                    f["count"] += 1
                    f["total_ccx"] += cur_nccx
                    if a["is_depth1"] and "physical_fp" in a:
                        f["fps"][a["physical_fp"]] += 1
                        if cur_nccx in DUMP_SIZES and len(f["reps"]) < 2:
                            a["stage"] = sname
                            a["op_range"] = [cur_start, end_idx]
                            if len(f["reps"]) > 0 or cur_nccx > 99:
                                a.pop("phys_terms", None)
                            f["reps"].append(a)
                        if cur_nccx in SAMPLE_SIZES and len(f["sample"]) < 2:
                            f["sample"].append({"op_range": [cur_start, end_idx],
                                                "out_wires": a["out_wires"], "text": buf})
            cur, cur_nccx = [], 0

        with open(st["path"], "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = raw.strip()
                p = parse_line(s)
                if p is None:
                    continue
                op, qs, bs, cond = p
                total_ops += 1
                if op == "CCX":
                    n_ccx_total += 1
                elif op == "CCZ":
                    n_ccz_total += 1
                if op in ("CCX", "CCZ", "CSWAP") and cond is not None:
                    cond_paid[op] += 1
                    cond_bits[cond] += 1
                code = PURE.get(op)
                if code is not None and cond is None and not bs:
                    if not cur:
                        cur_start = opidx
                    cur.append((code, qs[0] if qs else 0, qs[1] if len(qs) > 1 else 0, qs[2] if len(qs) > 2 else 0))
                    if op == "CCX":
                        cur_nccx += 1
                    if cur_nccx in SAMPLE_SIZES and len(buf) < 60000:
                        buf.append(s)
                else:
                    if cur:
                        buf.append(s)
                        flush(opidx)
                    buf = []
                recent.append(f"{opidx}: {s}")
                opidx += 1
            if cur:
                flush(opidx)

        census["stages"][sname] = {
            "n_ops": total_ops,
            "ccx": n_ccx_total,
            "ccz": n_ccz_total,
            "conditional_paid": dict(cond_paid),
            "n_condition_bits": len(cond_bits),
            "block_hist": dict(sorted(hist.items())),
            "isolated_1_or_2": dict(iso),
            "iso_samples": iso_samples,
            "families": [
                {
                    "key": list(k),
                    "count": v["count"],
                    "total_ccx": v["total_ccx"],
                    "distinct_physical": len(v["fps"]),
                    "fp_top": v["fps"].most_common(5),
                    "reps": v["reps"],
                }
                for k, v in sorted(fam.items(), key=lambda kv: -kv[1]["total_ccx"])[:12]
            ],
            "sample_blocks": [s for f in fam.values() for s in f["sample"]],
        }
        print(f"{sname}: ops={total_ops} ccx={n_ccx_total} ccz={n_ccz_total} "
              f"cond={dict(cond_paid)} t={time.time()-t0:.0f}s", flush=True)

    census["elapsed_s"] = round(time.time() - t0, 1)
    (WORK / "census.json").write_text(json.dumps(census, indent=1))
    with (WORK / "census_samples.txt").open("w") as f:
        for sname, info in census["stages"].items():
            for s in info["sample_blocks"]:
                f.write(f"### {sname} range={s['op_range']} out={s['out_wires'][:24]}\n")
                f.write("\n".join(s["text"]))
                f.write("\n\n")
            for s in info["iso_samples"][:4]:
                f.write(f"### iso {sname} range={s['op_range']}\n")
                f.write("\n".join(s["before"] + s["text"]))
                f.write("\n\n")
    print("DONE", census["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()

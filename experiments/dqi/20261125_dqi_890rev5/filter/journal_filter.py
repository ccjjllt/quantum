"""Turn 7b — filtered measurement-release subsets.

The full release (all 7,656 compute/use/uncompute pairs) fails 1,024/1,024 shots: the CZ
correction is only valid for certain use kinds.  This kernel tries subsets by the kind of
operation that consumes the AND target between compute and uncompute:

  mode=cx    : target used only as the source of CX gates
  mode=cz    : target used only as a control of CZ / CCZ phase gates
  mode=cxcz  : CX or CZ/CCZ only
  mode=finish: only the unfinish stage (all use kinds)

For each mode: rewrite, load, 1,024-shot decode, report T and errors.  Verify only if 0/0
and mean T <= 323,276.
"""
from __future__ import annotations

import bisect
import json
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

T0 = time.time()
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/jf890")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
PURE = {"X", "CX", "SWAP", "CCX"}
HMR_BIT = 49140
MODES = {
    "cx": ({"cx"}, {"unfinish", "unsynthesis"}),
    "cz": ({"cz", "ccz"}, {"unfinish", "unsynthesis"}),
    "cxcz": ({"cx", "cz", "ccz"}, {"unfinish", "unsynthesis"}),
    "unfinish": ({"cx", "cz", "ccz", "ccx"}, {"unfinish"}),
}


def log(m):
    print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)


def parse(line):
    p = line.split()
    if not p:
        return None
    o = p[0]
    qs = [int(x[1:]) for x in p[1:] if x[0] == "q" and x[1:].isdigit()]
    cond = None
    if "if" in p:
        try:
            cond = int(p[p.index("if") + 1][1:])
        except Exception:  # noqa: BLE001
            cond = -1
    return o, qs, cond


def rewrite_stage(lines, allowed):
    op_line, ops = [], []
    for li, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith(("APPEND_TO_REGISTER ", "REGISTER ", "SEMANTIC", "ANNOTATION", "INFO_TAG ")):
            continue
        o, qs, cond = parse(s)
        if o is None:
            continue
        op_line.append(li)
        ops.append([len(ops), o, qs, cond])
    blocks, cur = [], []
    for op in ops:
        _, o, qs, cond = op
        if o not in PURE or cond is not None:
            if cur:
                blocks.append(cur)
                cur = []
            continue
        cur.append(op)
    if cur:
        blocks.append(cur)

    replace = set()
    stats = defaultdict(int)
    for blk in blocks:
        ccx = [(oi, q[0], q[1], q[2]) for oi, o, q, _ in blk if o == "CCX" and len(q) >= 3]
        if not ccx:
            continue
        ev = defaultdict(list)
        for oi, o, q, _ in blk:
            if o == "CCX" and len(q) >= 3:
                ev[q[0]].append((oi, "ccx")); ev[q[1]].append((oi, "ccx")); ev[q[2]].append((oi, "t"))
            elif o == "CX" and len(q) >= 2:
                ev[q[0]].append((oi, "cx")); ev[q[1]].append((oi, "t"))
            elif o == "CZ" and len(q) >= 2:
                ev[q[0]].append((oi, "cz")); ev[q[1]].append((oi, "cz"))
            elif o == "CCZ" and len(q) >= 3:
                for qq in q:
                    ev[qq].append((oi, "ccz"))
            elif o == "SWAP" and len(q) >= 2:
                ev[q[0]].append((oi, "t")); ev[q[1]].append((oi, "t"))
            elif o == "CSWAP" and len(q) >= 3:
                for qq in q:
                    ev[qq].append((oi, "t"))
            elif o == "X" and q:
                ev[q[0]].append((oi, "t"))
        occ = defaultdict(list)
        for oi, a, b, t in ccx:
            occ[(a, b, t)].append(oi)
        for sig, lst in occ.items():
            for i in range(len(lst) - 1):
                oi, oj = lst[i], lst[i + 1]
                t = sig[2]
                events = ev[t]
                pos = bisect.bisect_right(events, (oi, "z"))
                kinds = set()
                bad = False
                for k in range(pos, len(events)):
                    oo, kind = events[k]
                    if oo >= oj:
                        break
                    if kind == "t":
                        bad = True
                        break
                    kinds.add(kind)
                if bad or not kinds:
                    continue
                if kinds <= allowed:
                    replace.add(oj)
                    stats["|".join(sorted(kinds))] += 1
    new = list(lines)
    for oi in replace:
        li = op_line[oi]
        _, qs, _ = parse(lines[li].strip())
        a, b, t = qs[0], qs[1], qs[2]
        new[li] = f"HMR q{t} b{HMR_BIT}\nCZ q{a} q{b} if b{HMR_BIT}\n"
    return new, len(replace), dict(stats)


def dynamic(circuit, km, vdqi, batches=4, batch_size=256):
    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=batches * batch_size)
    synd, mbuc, anc = vdqi.validate_registers(circuit, spec)
    synd_a, mbuc_a = km.array(synd), km.array(mbuc)
    w = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    seeds = np.random.SeedSequence(0x5170_2026, pool_size=8).generate_state(8 * batches, dtype=np.uint64).reshape(-1, 2, 4)
    tot = val = ph = 0
    for b in range(batches):
        rng = np.random.default_rng(int.from_bytes(seeds[b, 0], "little"))
        syndromes, mbucv, phases = vdqi.sample_shots(spec, tables, rng, batch_size, w)
        sim = km.Simulator(batch_size=batch_size, debug_print=False, counting_operations=True,
                           seed=int.from_bytes(seeds[b, 1], "little"))
        sim.use_same_registers_as(circuit)
        inp = vdqi.to_bits(syndromes, spec.degree)
        sim.write_across_shots(synd_a, inp)
        sim.write_across_shots(mbuc_a, vdqi.to_bits(mbucv, spec.degree))
        sim.do(circuit)
        pf = sim.read_phase_flipped_across_shots()
        diff = sim.read_across_shots(synd_a) ^ inp
        junk = sim.read_across_shots(anc) if len(anc) else np.zeros((0, batch_size), dtype=bool)
        ve = diff.any(axis=0) | junk.any(axis=0)
        val += int(ve.sum())
        ph += int(((pf ^ phases) & ~ve).sum())
        tot += int(sim.operation_statistics().num_toffoli_like)
    return {"shots": batches * batch_size, "mean_toffoli": tot / (batches * batch_size),
            "value_errors": val, "phase_errors": ph}


def main():
    pack = next(iter(INPUT.rglob("submission_final.pack")))
    with zipfile.ZipFile(pack) as z:
        m = next(x for x in z.namelist() if x.endswith("dqi.kmb"))
        dst = TMP / "q890.kmb"
        with z.open(m) as s, dst.open("wb") as d:
            shutil.copyfileobj(s, d, 1 << 22)
    ver = next(iter(INPUT.rglob("verify_submission_dqi.py")))
    sys.path.insert(0, str(ver.parents[2] / "kickmix"))
    sys.path.insert(1, str(ver.parents[1]))
    import kickmix as km
    from dqi import verify_submission_dqi as vdqi
    c = km.Circuit.from_file(str(dst), format="kmb")
    baseT = int(c.operation_statistics().num_toffoli_like)
    src = TMP / "q890.kmx"
    c.to_file(str(src), format="kmx")
    log(f"base T={baseT}")
    del c

    # cache the stage sections once
    sections = {}
    for stage in ("unfinish", "unsynthesis"):
        buf, inside = [], False
        with src.open("r", errors="replace") as f:
            for line in f:
                s = line.strip()
                if s.startswith("INFO_TAG "):
                    try:
                        tag = s.split('"', 2)[1]
                    except IndexError:
                        continue
                    if tag == f"@enter:{stage}":
                        inside = True
                        continue
                    if tag == f"@exit:{stage}" and inside:
                        inside = False
                        break
                if inside:
                    buf.append(line)
        sections[stage] = buf
        log(f"cached {stage} lines={len(buf)}")

    results = {}
    for mode, (allowed, stages) in MODES.items():
        log(f"=== mode {mode} allowed={allowed} stages={stages}")
        mod = TMP / f"q890_{mode}.kmx"
        counts = {}
        stats = {}
        # stream base kmx and replace the selected sections
        cur = None
        with src.open("r", errors="replace") as f, mod.open("w") as g:
            for line in f:
                s = line.strip()
                if s.startswith("INFO_TAG "):
                    try:
                        tag = s.split('"', 2)[1]
                    except IndexError:
                        tag = ""
                    if tag.startswith("@enter:"):
                        name = tag[7:]
                        if name in stages:
                            cur = name
                            continue
                    elif tag.startswith("@exit:") and cur is not None:
                        new, n, st = rewrite_stage(sections[cur], allowed)
                        counts[cur] = n
                        stats[cur] = st
                        g.writelines(new)
                        cur = None
                        g.write(line)
                        continue
                if cur is None:
                    g.write(line)
        c2 = km.Circuit.from_file(str(mod), format="kmx")
        newT = int(c2.operation_statistics().num_toffoli_like)
        spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=1024)
        vdqi.validate_registers(c2, spec)
        rep = dynamic(c2, km, vdqi)
        log(f"mode {mode}: T={newT} saved={baseT-newT} counts={counts} stats={stats} dyn={rep}")
        results[mode] = {"T": newT, "saved": baseT - newT, "counts": counts, "stats": stats, "dynamic": rep}
        del c2
        mod.unlink(missing_ok=True)
    (OUT / "filter_result.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

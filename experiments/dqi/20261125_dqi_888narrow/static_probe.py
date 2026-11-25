"""Turn 2A step 1 — is there a v9-style redundant 12-wire word in 4b572141?

Extends the 20261125_algo_wordmap scan:
  * dump the 12-wire operand tuples (the candidate physical words);
  * per wire: CX write-source set, CCX-target / X-target / SWAP / clear counts;
  * at the true binding instant (generator op 44,000,000 = kmb 43,945,928) record the
    live/read set and the ten scratch wires;
  * flag any 12-wire tuple whose wires are written only by CX from a fixed 12-wire
    source set (a v9 `convert_v.py`-style copy), or by CX from <=2 sources (affine).
No simulation.
"""
from __future__ import annotations

import collections
import io
import json
import lzma
import sys
from pathlib import Path

WORK = Path("/kaggle/working/out")
WORK.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
META = {b"APPEND_TO_REGISTER", b"REGISTER", b"SEMANTIC", b"ANNOTATION", b"INFO_TAG"}
SHIFT = 54072
BIND_GEN = 44_000_000
PURE = {b"X", b"CX", b"SWAP", b"CCX"}
READ_ONLY = {b"CCX", b"CZ", b"CCZ", b"Z"}
CLEAR = {b"R", b"HMR"}
NAMES = ["00_registers", "01_lambda_selector", "02_classical_decoder_entry",
         "03_quantum_decoder_to_field_1", "04_field_1", "05_field_1_to_field_2", "06_field_2",
         "07_field_2_to_root_1330_phase", "08_lambda_phase", "09_root_1330_phase_to_field_3",
         "10_field_3", "11_field_3_to_field_4", "12_field_4", "13_decoder_return",
         "14_restore_gauges"]
GEN_LEN = {"01_lambda_selector": 19845490}
SCRATCH = {15, 30, 48, 81, 83, 85, 97, 162, 168, 261}


def find_dqi():
    return next(p for p in INPUT.rglob("dqi") if p.is_dir()
                and "quantum-ai-32-85306-task-generators" in p.as_posix())


def read_registers(path):
    regs = collections.defaultdict(list)
    cur = {}
    with lzma.open(path, "rb") as fh:
        for raw in fh:
            p = raw.split()
            if not p:
                continue
            if p[0] == b"APPEND_TO_REGISTER":
                cur.setdefault(p[2], []).append(int(p[1][1:]))
            elif p[0] == b"REGISTER":
                regs[p[2].decode().strip('"')] = cur.pop(p[1], [])
    syn = set()
    for i in range(70):
        syn.update(regs[f"S{i}"])
    return regs, syn


def main():
    dqi = find_dqi()
    regs, syn = read_registers(dqi / "decoder" / "registers.kmx.xz")
    stages = json.loads((dqi / "stages.json").read_text())
    work = set(range(900)) - syn
    sys.path.insert(0, str(dqi))
    from arithmetic import emit_product

    cx_src = {w: collections.Counter() for w in work}
    ccx_t = collections.Counter()
    x_t = collections.Counter()
    sw = collections.Counter()
    clears = collections.Counter()
    groups = collections.Counter()
    occ = dict.fromkeys(range(900), False)
    occupied = 0
    op = 54144
    arm = None
    pending = {w: False for w in work}
    nxt = {}
    dead = set()

    tgt_src = collections.defaultdict(set)
    blk_ccx = 0

    def close_block():
        nonlocal blk_ccx
        if blk_ccx >= 25:
            for t, srcs in tgt_src.items():
                g = set(srcs)
                g.add(t)
                if len(g) == 12 and g <= work:
                    groups[tuple(sorted(g))] += 1
        tgt_src.clear()
        blk_ccx = 0

    def feed(stage, line):
        nonlocal op, blk_ccx, arm, occupied
        op += 1
        p = line.split()
        if not p or p[0] in META:
            return
        o = p[0]
        if o not in PURE:
            close_block()
        cond = b"if" in p
        args = p[1:]
        if cond:
            args = args[:args.index(b"if")]
        qs = [int(a[1:]) for a in args if a[:1] == b"q" and a[1:].isdigit()]
        if not qs:
            return
        read = []
        write = []
        if o == b"CX":
            a, b = qs[0], qs[1]
            tgt_src[b].add(a)
            read = [a]
            write = [b]
            if b in work:
                cx_src[b][a] += 1
        elif o == b"CCX":
            blk_ccx += 1
            a, b, c = qs[0], qs[1], qs[2]
            read = [a, b]
            write = [c]
            if c in work:
                ccx_t[c] += 1
        elif o == b"SWAP":
            a, b = qs[0], qs[1]
            read = [a, b]
            write = [a, b]
            for q in (a, b):
                if q in work:
                    sw[q] += 1
        elif o == b"X":
            write = [qs[0]]
            if qs[0] in work:
                x_t[qs[0]] += 1
        elif o in READ_ONLY:
            read = qs
        elif o in CLEAR:
            read = []
            write = []
            for q in qs:
                if q in work:
                    clears[q] += 1
                if occ[q]:
                    occ[q] = False
                    occupied -= 1
            return
        for q in read:
            if q in work and pending[q] and arm is not None:
                nxt[(arm, q)] = op - arm
                pending[q] = False
        for q in write:
            if q in work:
                if pending[q] and arm is not None:
                    dead.add((arm, q))
                    pending[q] = False
                if not occ[q]:
                    occ[q] = True
                    occupied += 1
        if arm is None and op >= BIND_GEN:
            arm = op
            for w in work:
                pending[w] = True

    for idx, st in enumerate(stages):
        nm = NAMES[idx]
        if nm == "00_registers":
            continue
        if nm in GEN_LEN:
            op += GEN_LEN[nm]
            continue
        if "kmx" not in st and "field" not in st:
            op += 48 if nm == "14_restore_gauges" else 0
            continue
        if "kmx" in st:
            with lzma.open(dqi / st["kmx"], "rb") as fh:
                for line in fh:
                    feed(nm, line)
        elif "field" in st:
            for part in st["d16"]:
                if "product" in part:
                    buf = io.BytesIO()
                    emit_product(buf, dqi / part["product"])
                    for line in buf.getvalue().splitlines(keepends=True):
                        feed(nm, line)
                else:
                    with lzma.open(dqi / part["kmx"], "rb") as fh:
                        for line in fh:
                            feed(nm, line)
    close_block()

    # candidate copy analysis per 12-tuple
    rows = []
    for g, c in groups.most_common():
        srcs = set()
        cx_only = 0
        for w in g:
            s = set(cx_src[w])
            srcs |= s
            if len(s) == 1 and ccx_t[w] == 0 and x_t[w] == 0:
                cx_only += 1
        rows.append({"tuple": list(g), "count": c, "n_cx_only": cx_only,
                     "source_set": sorted(srcs), "n_sources": len(srcs),
                     "ccx_targets": sum(ccx_t[w] for w in g),
                     "x_targets": sum(x_t[w] for w in g)})
    # exact 1:1 copy candidates: a 12-tuple B whose 12 wires each have one CX source,
    # the map B->A is bijective, no CCX/X writes
    copies = []
    for r in rows:
        if r["n_cx_only"] != 12:
            continue
        srcmap = {}
        for w in r["tuple"]:
            s = list(cx_src[w])
            if len(s) == 1:
                srcmap[w] = s[0]
        if len(set(srcmap.values())) == 12:
            copies.append({"tuple": r["tuple"], "sources": sorted(srcmap.values()),
                           "map": srcmap})
    bind = {"gen_op": arm, "kmb_op": (arm - SHIFT) if arm else None,
            "occupied": occupied,
            "n_read": len(nxt), "n_dead": len(dead),
            "read_wires": sorted(nxt), "dead_wires": sorted(dead),
            "scratch_read": sorted(SCRATCH & set(nxt)),
            "scratch_dead": sorted(SCRATCH & dead),
            "scratch_occupied": sorted(w for w in SCRATCH if occ[w])}
    out = {"gen_total_ops": op + 1, "kmb_total_ops": op + 1 - SHIFT,
           "n_work": len(work), "n_groups": len(groups),
           "groups": rows[:40], "copy_candidates": copies, "bind": bind,
           "per_wire": {str(w): {"cx_src_n": len(cx_src[w]), "cx_src_top": cx_src[w].most_common(4),
                                 "ccx_t": ccx_t[w], "x_t": x_t[w], "swap": sw[w],
                                 "clears": clears[w]} for w in sorted(work)}}
    (WORK / "static.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("groups", "per_wire")}, indent=1)[:4000])
    print("TOP GROUPS", json.dumps(rows[:12], indent=1)[:4000])


if __name__ == "__main__":
    main()

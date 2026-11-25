"""qcc-dqi-algo-wordmap: word-level live/read map of the 60 work wires of 4b572141.

Question: can ANY 12-qubit held word (or any 11-wire slice of the 50 held wires) be made
de-resident at the seven 900Q instants, within the Q=888 budget (+8,602 T of mean T)?

Method (one streaming pass over the generator stream -- the same tape the .kmb encodes):
  * a wire is "occupied" from its first touch until an op that clears it to |0>
    (R / HMR) -- this reproduces the .kmb state read-out used by the width kernels;
  * count900 = number of occupied work wires; a "900-run" is a maximal interval with 900;
  * at the start of every 900-run, arm a per-wire query; the first later op that
    CONSUMES the wire (CX source, CCX/CZ/CCZ/Z control, SWAP) answers it with the
    distance; if instead the wire is overwritten or cleared first, the held value was
    dead and the wire could have been dropped for FREE.  That distinction is the whole
    question: a wire that is dead at a 900-instant is a free qubit, a wire that is
    consumed in d ops needs its value back within d ops;
  * per wire: reads / writes / clears / CCX-target count (size of its definition cone);
  * operand-word clustering: inside every pure X/CX/SWAP/CCX block, the wires that are
    CX'd into a common target form a 12-wire operand word; 12-tuples seen >= 3 times are
    unioned -> the 4 field words + 2 flags.
No simulation, no verifier: static + op-stream counting only.
"""
from __future__ import annotations

import collections
import io
import json
import lzma
import sys
from pathlib import Path

WORK = Path("/kaggle/working")
input_root = Path("/kaggle/input")
META = {b"APPEND_TO_REGISTER", b"REGISTER", b"SEMANTIC", b"ANNOTATION", b"INFO_TAG"}
SHIFT = 54072                      # gen-stream index -> .kmb index (registers meta ops)
GEN_TOTAL = 69836260               # sum of the assembled part lengths
KNOWN_KM8 = 69782188
KNOWN_INSTANTS = [21060000, 47760000, 48860000, 64170000, 65810000, 68480000, 20136461]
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


def find_dqi() -> Path:
    return next(p for p in input_root.rglob("dqi") if p.is_dir()
                and "quantum-ai-32-85306-task-generators" in p.as_posix())


def read_registers(path: Path):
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

    stat = {w: collections.Counter() for w in work}
    nz = dict.fromkeys(range(900), False)
    occupied = 0
    op = 54144          # registers part occupies ops 0..54144 (meta)
    armed = []                      # [(start_op, label)]
    for t in KNOWN_INSTANTS:
        armed.append((t + SHIFT, f"instant_{t}"))
    for k in range(1, 50):
        armed.append((k * 1_000_000, f"sample_{k}M"))
    armed.sort()
    arm_i = 0
    pending = {w: [] for w in work}  # wire -> [query ids]
    nxt = {}                        # (run, wire) -> delta
    dead = set()                    # (run, wire) cleared/overwritten before any read
    groups = collections.Counter()
    stage_ccx = collections.Counter()
    occ = {}                        # query id -> occupied count at that op
    # block state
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

    def touch_read(w, i):
        nonlocal occupied
        if w in pending:
            r = pending[w]
            if r:
                for qid in r:
                    nxt[(qid, w)] = i - armed[qid][0]
                pending[w] = []
            stat[w]["reads"] += 1
        if not nz[w]:
            nz[w] = True
            occupied += 1

    def touch_write(w):
        nonlocal occupied
        if w in pending:
            r = pending[w]
            if r:
                for qid in r:
                    dead.add((qid, w))
                pending[w] = []
            stat[w]["writes"] += 1
        if not nz[w]:
            nz[w] = True
            occupied += 1

    def clear(w):
        nonlocal occupied
        if w in pending:
            r = pending[w]
            if r:
                for qid in r:
                    dead.add((qid, w))
                pending[w] = []
            stat[w]["clears"] += 1
        if nz[w]:
            nz[w] = False
            occupied -= 1

    def run_check(i):
        nonlocal arm_i
        while arm_i < len(armed) and armed[arm_i][0] <= i:
            if armed[arm_i][0] == i:
                occ[arm_i] = occupied
                occ[arm_i] = (occupied,
                              sum(1 for w in work if nz[w]),
                              sum(1 for w in SCRATCH if nz[w]))
                for w in work:
                    pending[w].append(arm_i)
            arm_i += 1

    def feed(stage, line):
        nonlocal op, blk_ccx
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
        qs = []
        for a in args:
            if a[:1] == b"q":
                q = a[1:]
                if q.isdigit():
                    qs.append(int(q))
        if not qs:
            return
        if o == b"CX":
            a, b = qs[0], qs[1]
            tgt_src[b].add(a)
            if a in work:
                touch_read(a, op)
            if b in work:
                touch_write(b)
        elif o == b"CCX":
            blk_ccx += 1
            stage_ccx[stage] += 1
            a, b, c = qs[0], qs[1], qs[2]
            if a in work:
                touch_read(a, op)
            if b in work:
                touch_read(b, op)
            if c in work:
                touch_write(c)
        elif o == b"SWAP":
            a, b = qs[0], qs[1]
            if a in work:
                touch_read(a, op)
            if b in work:
                touch_read(b, op)
        elif o == b"X":
            if qs[0] in work:
                touch_write(qs[0])
        elif o in READ_ONLY:
            for w in qs:
                if w in work:
                    touch_read(w, op)
        elif o in CLEAR:
            for w in qs:
                if w in work:
                    clear(w)
        run_check(op)

    for idx, st in enumerate(stages):
        nm = NAMES[idx]
        if nm == "00_registers":
            continue
        if nm in GEN_LEN:
            op += GEN_LEN[nm]
            continue
        if "kmx" not in st and "field" not in st:
            op += (48 if nm == "14_restore_gauges" else 0)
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

    # ---------- cluster words ----------
    UF = {}

    def find(x):
        r = x
        while UF.get(r, r) != r:
            r = UF[r]
        while UF.get(x, x) != x:
            UF[x], x = r, UF[x]
        return r

    for g, c in groups.items():
        if c >= 3:
            for i in range(1, 12):
                ra, rb = find(g[0]), find(g[i])
                if ra != rb:
                    UF[ra] = rb
    comp = collections.defaultdict(list)
    for w in sorted(work):
        comp[find(w)].append(w)
    words = sorted(comp.values(), key=len, reverse=True)

    out = {"gen_total_ops": op + 1, "kmb_total_ops": op + 1 - SHIFT,
           "known_kmb_total": KNOWN_KM8, "shift": SHIFT,
           "n_work": len(work), "n_queries": len(armed),
           "stage_ccx": dict(stage_ccx),
           "words": [{"n": len(w), "wires": w} for w in words],
           "n_word_groups_ge3": sum(1 for c in groups.values() if c >= 3),
           "queries": [],
           "wire_stat": {str(w): dict(stat[w]) for w in sorted(work)}}

    for qid, (start, label) in enumerate(armed):
        d = {w: nxt[(qid, w)] for w in work if (qid, w) in nxt}
        vals = sorted(d.values())
        row = {"qid": qid, "label": label, "gen_op": start, "kmb_op": start - SHIFT,
               "occupied_at": occ.get(qid), "n_read": len(vals),
               "n_dead": sum(1 for w in work if (qid, w) in dead),
               "n_unread_forever": len(work) - len(vals)
                                   - sum(1 for w in work if (qid, w) in dead)}
        if vals:
            row.update({"min": vals[0], "p11": vals[min(10, len(vals) - 1)],
                        "p12": vals[min(11, len(vals) - 1)], "median": vals[len(vals) // 2],
                        "max": vals[-1], "n_gt_1k": sum(v > 1000 for v in vals),
                        "n_gt_10k": sum(v > 10000 for v in vals),
                        "n_gt_100k": sum(v > 100000 for v in vals),
                        "n_gt_1M": sum(v > 1000000 for v in vals)})
            # which wires are the 12 "coldest" (largest next-read distance)
            row["coldest12"] = sorted(d, key=lambda w: -d[w])[:12]
            row["coldest12_d"] = [d[w] for w in row["coldest12"]]
        out["queries"].append(row)
    (WORK / "wordmap.json").write_text(json.dumps(out, indent=1))
    print("gen_total", out["gen_total_ops"], "shifted", out["kmb_total_ops"],
          "expected", KNOWN_KM8, "match", out["kmb_total_ops"] == KNOWN_KM8, flush=True)
    print("work", len(work), "queries", len(armed), "words", [len(w) for w in words][:10],
          "groups>=3", out["n_word_groups_ge3"], flush=True)
    for row in out["queries"][:12]:
        print(row, flush=True)
    print("DONE")


if __name__ == "__main__":
    main()

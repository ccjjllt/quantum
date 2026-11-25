"""Turn 5 track 1a — exact block structure of 890Q finish / unfinish / synthesis / unsynthesis.

Splits the 890Q kmx at the @enter tags, extracts the four small stages, and segments each
into maximal pure runs (X/CX/SWAP/CCX).  For every block it records the CCX count, the
operand/target wire sets, syndrome vs work membership, and the block family.  The f84
blocks are matched against the tonylica D16 field-4 wiring JSONs (input/output wire sets).

No simulation.
"""
from __future__ import annotations

import collections
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

T0 = time.time()
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/ex890")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
STAGES = ["finish", "scan", "unfinish", "unouter", "synthesis", "unsynthesis", "extract", "unextract"]
PURE = {"X", "CX", "SWAP", "CCX"}


def log(m):
    print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)


def find_dqi():
    return next(p for p in INPUT.rglob("dqi") if p.is_dir()
                and "quantum-ai-32-85306-task-generators" in p.as_posix())


def family(n):
    if n == 1:
        return "and1"
    if n == 25:
        return "f25"
    if n == 42:
        return "gf12"
    if n == 70:
        return "f70"
    if n == 84:
        return "f84"
    if n == 99:
        return "dim24"
    if n == 126:
        return "f126"
    if n == 198:
        return "f198"
    if n % 42 == 0 and n >= 504:
        return "chain42"
    if n % 99 == 0 and n >= 396:
        return "chain99"
    return "other"


def main():
    pack = next(iter(INPUT.rglob("submission_final.pack")))
    with zipfile.ZipFile(pack) as z:
        m = next(x for x in z.namelist() if x.endswith("dqi.kmb"))
        dst = TMP / "q890.kmb"
        with z.open(m) as s, dst.open("wb") as d:
            shutil.copyfileobj(s, d, 1 << 22)
    ver = next(iter(INPUT.rglob("verify_submission_dqi.py")))
    sys.path.insert(0, str(ver.parents[2] / "kickmix"))
    import kickmix as km
    c = km.Circuit.from_file(str(dst), format="kmb")
    src = TMP / "q890.kmx"
    c.to_file(str(src), format="kmx")
    log(f"kmx {src.stat().st_size/1e6:.0f}MB")
    del c

    # write each stage tape and block census
    tapes = {}
    cur = None
    out_fh = None
    stack = []
    for line in src.open("r", errors="replace"):
        s = line.strip()
        if s.startswith("INFO_TAG "):
            try:
                tag = s.split('"', 2)[1]
            except IndexError:
                continue
            if tag.startswith("@enter:"):
                name = tag[7:]
                if out_fh is not None:
                    out_fh.close()
                out_fh = (TMP / f"{name}.kmx").open("w")
                tapes[name] = out_fh
                stack.append(name)
            elif tag.startswith("@exit:") and stack:
                if out_fh is not None:
                    out_fh.close()
                    out_fh = None
                stack.pop()
            continue
        if out_fh is not None:
            out_fh.write(line)
    if out_fh is not None:
        out_fh.close()
    log(f"tapes {sorted(tapes)}")

    # D16 field-4 wiring sets
    dqi = find_dqi()
    wiring = {}
    for w in (70, 84):
        p = dqi / "d16" / f"field_4_wiring_{w}.json"
        if p.exists():
            wr = json.loads(p.read_text())
            wiring[f"f{w}"] = (set(wr["input_wires"]), set(wr["output_wires"]),
                               wr["input_forms"], wr["output_forms"])

    def parse_stage(name):
        path = TMP / f"{name}.kmx"
        if not path.exists():
            return None
        blocks = []
        b_ccx = 0
        b_wires = set()
        b_ctl = set()
        b_tgt = set()
        op = 0
        first = None
        def close():
            nonlocal b_ccx, b_wires, b_ctl, b_tgt, first
            if b_ccx:
                blocks.append({"n": b_ccx, "wires": sorted(b_wires),
                               "ctl_n": len(b_ctl), "tgt_n": len(b_tgt),
                               "fam": family(b_ccx), "op": first})
            b_ccx = 0
            b_wires = set()
            b_ctl = set()
            b_tgt = set()
            first = None
        with path.open("r", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith(("APPEND_TO_REGISTER ", "REGISTER ", "SEMANTIC", "ANNOTATION")):
                    continue
                p = s.split()
                o = p[0]
                if o not in PURE or "if" in p:
                    close()
                    op += 1
                    continue
                qs = [int(x[1:]) for x in p[1:] if x[0] == "q" and x[1:].isdigit()]
                if first is None:
                    first = op
                if o == "CCX" and len(qs) >= 3:
                    b_ccx += 1
                    b_wires.update(qs[:3])
                    b_ctl.update(qs[:2])
                    b_tgt.add(qs[2])
                elif o == "CX" and len(qs) >= 2:
                    b_wires.update(qs[:2])
                    b_ctl.add(qs[0])
                    b_tgt.add(qs[1])
                elif o == "SWAP" and len(qs) >= 2:
                    b_wires.update(qs[:2])
                elif o == "X" and qs:
                    b_wires.add(qs[0])
                    b_tgt.add(qs[0])
                op += 1
        close()
        return blocks

    out = {"stages": {}}
    for name in STAGES:
        blocks = parse_stage(name)
        if blocks is None:
            continue
        fam = collections.Counter(b["fam"] for b in blocks)
        fam_t = collections.Counter()
        for b in blocks:
            fam_t[b["fam"]] += b["n"]
        # f84 blocks: match against field-4 wiring
        f84 = [b for b in blocks if b["fam"] == "f84"]
        matches = []
        for b in f84[:40]:
            ws = set(b["wires"])
            best = None
            for k, (iw, ow, inf, outf) in wiring.items():
                inter = len(ws & (iw | ow))
                if best is None or inter > best[1]:
                    best = (k, inter, len(iw | ow))
            matches.append({"wires": b["wires"], "best": best})
        out["stages"][name] = {
            "n_blocks": len(blocks), "fam": dict(fam), "fam_t": dict(fam_t),
            "f84_matches": matches,
            "top_blocks": [{"n": b["n"], "fam": b["fam"], "wires": b["wires"]} for b in blocks[:300]],
        }
        log(f"{name}: blocks={len(blocks)} fam={dict(fam)} famT={dict(fam_t)} f84={len(f84)}")
    (OUT / "stage_blocks.json").write_text(json.dumps(out, indent=1))
    # copy the small tapes for local inspection
    for name in ("finish", "unfinish", "synthesis", "unsynthesis"):
        p = TMP / f"{name}.kmx"
        if p.exists() and p.stat().st_size < 40_000_000:
            shutil.copy(p, OUT / f"{name}.kmx")
            log(f"copied {name}.kmx {p.stat().st_size/1e6:.1f}MB")


if __name__ == "__main__":
    main()

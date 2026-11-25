"""Turn 2B step 1 — Toffoli-family census of the 890Q `175a61e3` reverse stages.

Same maximal-pure-run census used for the 900Q (`20261125_algo_census`), applied to the
890Q tape with its @enter stage tags.  Goal: is the +31,766 T reverse premium a *bigger
multiplication schedule* (more 42-CCX GF(2^12) blocks) than the 900Q's 13, and how much
of it touches the 840 syndrome wires (the HMR-release no-go test)?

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
TMP = Path("/tmp/c890")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
META = ("APPEND_TO_REGISTER ", "REGISTER ", "SEMANTIC", "ANNOTATION", "INFO_TAG ")
PURE = {"X", "CX", "SWAP", "CCX"}


def log(m):
    print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)


def main():
    pack = next(iter(INPUT.rglob("submission_final.pack")))
    with zipfile.ZipFile(pack) as z:
        member = next(m for m in z.namelist() if m.endswith("dqi.kmb"))
        dst = TMP / "q890.kmb"
        with z.open(member) as s, dst.open("wb") as d:
            shutil.copyfileobj(s, d, 1 << 22)
    h = hashlib.sha256()
    with dst.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    sha = h.hexdigest()
    log(f"sha={sha[:16]} bytes={dst.stat().st_size}")
    ver = next(iter(INPUT.rglob("verify_submission_dqi.py")))
    sys.path.insert(0, str(ver.parents[2] / "kickmix"))
    import kickmix as km
    c = km.Circuit.from_file(str(dst), format="kmb")
    src = TMP / "q890.kmx"
    c.to_file(str(src), format="kmx")
    log(f"kmx {src.stat().st_size/1e6:.0f} MB Q={c.num_qubits} T={c.operation_statistics().num_toffoli_like}")
    del c

    # registers: S0..S69 qubit ids, E classical bits
    regs = collections.defaultdict(list)
    cur = {}
    with src.open("r", errors="replace") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == "APPEND_TO_REGISTER":
                cur.setdefault(p[2], []).append(int(p[1][1:]) if p[1][0] == "q" else None)
            elif p[0] == "REGISTER":
                regs[p[2].strip('"')] = [x for x in cur.pop(p[1], []) if x is not None]
            elif p[0] not in ("INFO_TAG",):
                # register header ends at the first real op
                if "INFO_TAG" not in line and p[0] in PURE | {"CZ", "CCZ", "HMR", "R", "Z", "NEG"}:
                    break
    syn = set()
    for i in range(70):
        syn.update(regs.get(f"S{i}", []))
    work = set(range(840, 840 + (int(src.name and 0) or 50)))  # q840..q889 for this frame
    log(f"syn={len(syn)} work={len(work)} regs={len(regs)}")

    hist = collections.defaultdict(collections.Counter)
    syn_t = collections.defaultdict(collections.Counter)
    ops = collections.defaultdict(collections.Counter)
    ccx_syn = collections.Counter()
    ccx_work = collections.Counter()
    stage_ops = collections.Counter()
    stage_hmr = collections.Counter()
    stage_ccz = collections.Counter()
    stage_cswap = collections.Counter()

    b_ccx = 0
    b_wires = set()
    b_tgts = set()
    b_ctl = set()
    cur_stage = "no_tag"
    stack = []

    def close():
        nonlocal b_ccx, b_wires, b_tgts, b_ctl
        if b_ccx:
            hist[cur_stage][b_ccx] += 1
            nsyn_t = len(b_tgts & syn)
            nsyn_c = len(b_ctl & syn)
            if nsyn_t or nsyn_c:
                syn_t[cur_stage][b_ccx] += b_ccx
        b_ccx = 0
        b_wires = set()
        b_tgts = set()
        b_ctl = set()

    with src.open("r", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(("APPEND_TO_REGISTER ", "REGISTER ", "SEMANTIC", "ANNOTATION")):
                continue
            if s.startswith("INFO_TAG "):
                try:
                    tag = s.split('"', 2)[1]
                except IndexError:
                    continue
                close()
                if tag.startswith("@enter:"):
                    stack.append(tag[7:])
                    cur_stage = stack[0]
                elif tag.startswith("@exit:") and stack:
                    stack.pop()
                    cur_stage = stack[0] if stack else "no_tag"
                continue
            p = s.split()
            o = p[0]
            stage_ops[cur_stage] += 1
            if o == "HMR":
                stage_hmr[cur_stage] += 1
            elif o == "CCZ":
                stage_ccz[cur_stage] += 1
            elif o == "CSWAP":
                stage_cswap[cur_stage] += 1
            if o not in PURE or "if" in p:
                close()
                ops[cur_stage][o] += 1
                continue
            qs = [int(x[1:]) for x in p[1:] if x[0] == "q" and x[1:].isdigit()]
            if o == "CCX" and len(qs) >= 3:
                a, b2, t = qs[0], qs[1], qs[2]
                b_ccx += 1
                b_wires.update((a, b2, t))
                b_ctl.update((a, b2))
                b_tgts.add(t)
                if (a in syn) or (b2 in syn) or (t in syn):
                    ccx_syn[cur_stage] += 1
                if a in work and b2 in work and t in work:
                    ccx_work[cur_stage] += 1
            elif o == "CX" and len(qs) >= 2:
                b_wires.update(qs[:2])
                b_ctl.add(qs[0])
                b_tgts.add(qs[1])
            elif o == "SWAP" and len(qs) >= 2:
                b_wires.update(qs[:2])
            elif o == "X" and qs:
                b_wires.add(qs[0])
                b_tgts.add(qs[0])
            ops[cur_stage][o] += 1
    close()

    def family(histc):
        fam = collections.Counter()
        t = collections.Counter()
        nb = collections.Counter()
        for n, cnt in histc.items():
            if n == 1:
                fam["and_gadget"] += cnt; t["and_gadget"] += cnt; nb["and_gadget"] += cnt
            elif n == 42:
                fam["gf12_mult"] += cnt; t["gf12_mult"] += 42 * cnt; nb["gf12_mult"] += cnt
            elif n == 99:
                fam["dim24_mult"] += cnt; t["dim24_mult"] += 99 * cnt; nb["dim24_mult"] += cnt
            elif n == 126:
                fam["f126_3x42"] += cnt; t["f126_3x42"] += 126 * cnt; nb["f126_3x42"] += cnt * 3
            elif n == 198:
                fam["f198_2x99"] += cnt; t["f198_2x99"] += 198 * cnt; nb["f198_2x99"] += cnt * 2
            elif n == 70:
                fam["f70_map"] += cnt; t["f70_map"] += 70 * cnt; nb["f70_map"] += cnt
            elif n == 25:
                fam["f25_map"] += cnt; t["f25_map"] += 25 * cnt; nb["f25_map"] += cnt
            elif n == 84:
                fam["f84_map"] += cnt; t["f84_map"] += 84 * cnt; nb["f84_map"] += cnt
            elif n % 42 == 0 and n >= 504:
                fam["chain42"] += n // 42 * cnt; t["chain42"] += n * cnt; nb["chain42"] += n // 42 * cnt
            elif n % 99 == 0 and n >= 396:
                fam["chain99"] += n // 99 * cnt; t["chain99"] += n * cnt; nb["chain99"] += n // 99 * cnt
            else:
                fam["other"] += cnt; t["other"] += n * cnt; nb["other"] += cnt
        return fam, t, nb

    out = {"sha256": sha, "Q": 890, "stages": {}}
    for stage in hist:
        fam, t, nb = family(hist[stage])
        out["stages"][stage] = {
            "ops": dict(ops[stage]), "n_ops": stage_ops[stage],
            "hist": dict(sorted(hist[stage].items())),
            "ccx_total": sum(n * c for n, c in hist[stage].items()),
            "ccx_touch_syn": ccx_syn[stage], "ccx_all_work": ccx_work[stage],
            "syn_t": sum(syn_t[stage].values()),
            "family_t": dict(t), "family_blocks": dict(fam), "gf12_equiv_blocks": dict(nb),
            "hmr": stage_hmr[stage], "ccz": stage_ccz[stage], "cswap": stage_cswap[stage],
        }
        print(f"{stage:12s} ccx={out['stages'][stage]['ccx_total']:7d} "
              f"gf12eq={sum(v for k,v in nb.items() if k in ('gf12_mult','f126_3x42','chain42')):5d} "
              f"dim24eq={sum(v for k,v in nb.items() if k in ('dim24_mult','f198_2x99','chain99')):5d} "
              f"synT={out['stages'][stage]['syn_t']:7d}/{out['stages'][stage]['ccx_total']:7d} "
              f"hmr={stage_hmr[stage]:6d} fam={dict((k,v) for k,v in t.items() if v)}", flush=True)
    (OUT / "census890.json").write_text(json.dumps(out, indent=1))
    log("done")


if __name__ == "__main__":
    main()

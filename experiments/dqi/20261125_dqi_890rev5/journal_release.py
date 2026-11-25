"""Turn 7 — measurement-release prototype on 890Q `unfinish` + `unsynthesis`.

For every exact compute / use / uncompute CCX pair inside a pure block of those two stages,
replace the *uncompute* CCX

    CCX qa qb qt

with the generator's own release idiom

    HMR qt b49140
    CZ qa qb if b49140

The pair condition is: same (a,b,t) occurs again later; between the two occurrences qt is
never a target (so the value is preserved) and is used as a control at least once.  Each
replacement removes one executed Toffoli.

The modified full 890Q circuit is simulated at 1,024 shots; if 0/0 and mean T <= 323,276 the
official verifier is run at 102,400 shots for the default and four salts.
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
TMP = Path("/tmp/jr890")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
PURE = {"X", "CX", "SWAP", "CCX"}
STAGES = {"unfinish", "unsynthesis"}
HMR_BIT = 49140
SALTS = ["", "salt-alpha-1", "salt-beta-2", "salt-gamma-3"]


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


def rewrite_stage(lines):
    """Return (new_lines, n_replaced)."""
    # op index -> line index; op index counts non-meta lines
    op_line = []
    ops = []  # (op_idx, kind, qs)
    for li, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith(("APPEND_TO_REGISTER ", "REGISTER ", "SEMANTIC", "ANNOTATION", "INFO_TAG ")):
            continue
        o, qs, cond = parse(s)
        if o is None:
            continue
        op_line.append(li)
        ops.append([len(ops), o, qs, cond])

    # blocks of pure ops (no if)
    blocks = []
    cur = []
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
    for blk in blocks:
        ccx = [(oi, q[0], q[1], q[2]) for oi, o, q, _ in blk if o == "CCX" and len(q) >= 3]
        if not ccx:
            continue
        # events per wire within the block: (op_idx, kind) kind 't' target, 'c' control
        ev = defaultdict(list)
        for oi, o, q, _ in blk:
            if o == "CCX" and len(q) >= 3:
                ev[q[0]].append((oi, "c")); ev[q[1]].append((oi, "c")); ev[q[2]].append((oi, "t"))
            elif o == "CX" and len(q) >= 2:
                ev[q[0]].append((oi, "c")); ev[q[1]].append((oi, "t"))
            elif o == "SWAP" and len(q) >= 2:
                ev[q[0]].append((oi, "t")); ev[q[1]].append((oi, "t"))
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
                used = False
                bad = False
                for k in range(pos, len(events)):
                    oo, kind = events[k]
                    if oo >= oj:
                        break
                    if kind == "t":
                        bad = True
                        break
                    used = True
                if used and not bad:
                    replace.add(oj)

    new_lines = list(lines)
    for oi in replace:
        li = op_line[oi]
        s = lines[li].strip()
        _, qs, _ = parse(s)
        a, b, t = qs[0], qs[1], qs[2]
        new_lines[li] = f"HMR q{t} b{HMR_BIT}\nCZ q{a} q{b} if b{HMR_BIT}\n"
    return new_lines, len(replace)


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
    log(f"base Q={c.num_qubits} T={baseT} ops={len(c)}")
    del c

    # stream and rewrite the two stages
    mod = TMP / "q890_rel.kmx"
    buf = []
    in_stage = None
    counts = {}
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
                    if name in STAGES:
                        in_stage = name
                        buf = []
                        continue
                elif tag.startswith("@exit:") and in_stage is not None:
                    new, n = rewrite_stage(buf)
                    counts[in_stage] = n
                    log(f"{in_stage}: replaced {n} uncompute CCX")
                    g.writelines(new)
                    in_stage = None
                    g.write(line)
                    continue
            if in_stage is not None:
                buf.append(line)
            else:
                g.write(line)
    log(f"rewritten file {mod.stat().st_size/1e6:.0f}MB counts={counts}")

    c2 = km.Circuit.from_file(str(mod), format="kmx")
    st2 = int(c2.operation_statistics().num_toffoli_like)
    log(f"rewritten Q={c2.num_qubits} T={st2} ops={len(c2)} saved={baseT-st2}")
    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=1024)
    vdqi.validate_registers(c2, spec)
    rep = dynamic(c2, km, vdqi)
    log(f"dynamic {rep}")
    out = {"baseT": baseT, "newT": st2, "saved": baseT - st2, "counts": counts, "dynamic1024": rep}
    (OUT / "release_result.json").write_text(json.dumps(out, indent=1))

    meanT = rep["mean_toffoli"]
    if rep["value_errors"] == 0 and rep["phase_errors"] == 0 and meanT <= 323276:
        kmb = OUT / "dqi_candidate.kmb"
        c2.to_file(str(kmb), format="kmb")
        log(f"saved candidate {kmb.stat().st_size/1e6:.0f}MB meanT={meanT}")
        env = dict(__import__("os").environ, PYTHONPATH=str(ver.parents[2]) + ":" + str(ver.parents[1]))
        results = {}
        for salt in SALTS:
            cmd = [sys.executable, str(ver), str(kmb), "--max-workers", "4"]
            if salt:
                cmd += ["--salt", salt]
            log(f"verify salt={salt or '<default>'}")
            import subprocess
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            try:
                body = r.stdout[r.stdout.index("{"): r.stdout.rindex("}") + 1]
                results[salt or "default"] = json.loads(body)
            except Exception:  # noqa: BLE001
                results[salt or "default"] = {"status": "NO_JSON", "tail": (r.stdout + r.stderr)[-1000:]}
            log(f"  {results[salt or 'default'].get('status')} "
                f"score={results[salt or 'default'].get('score')} "
                f"err={results[salt or 'default'].get('value_errors')}/{results[salt or 'default'].get('phase_errors')}")
        out["verifier"] = results
        (OUT / "release_result.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

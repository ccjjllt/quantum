"""Turn-1 sampled proof of concept: release the 890Q reverse's last-touch ANDs by measurement.

For every reverse CCX whose (controls, target) exactly repeats an ungated forward CCX, whose
target is one of the 50 work wires (q840..q889), and which is the *last* touch of that wire in
the whole tape (so it is the uncompute, not a recompute), replace

    CCX qa qb qt

with the generator's own measurement-release idiom (seen in tonylica's field_3_to_field_4):

    HMR qt b49140
    CZ qa qb if b49140

This removes one executed Toffoli per converted gate.  The rewritten circuit is loaded and
checked at 1,024 shots with the official DQI verifier machinery (level b), reporting the
dynamic mean T and value/phase errors.  Full 102,400-shot x 4-salt verification is Turn 2.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
OUT = WORK / "rewrite"
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/rw890")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
PAID = frozenset(("CCX", "CCZ", "CSWAP", "CCX_CARRY"))
SKIP = ("APPEND_TO_REGISTER ", "REGISTER ", "SEMANTIC", "ANNOTATION")
FWD_STAGES = ("extract", "synthesis", "outer", "finish", "scan")
REV_STAGES = ("unfinish", "unouter", "unsynthesis", "unextract")


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def find_first(pat):
    hits = sorted(INPUT.rglob(pat))
    return hits[0] if hits else None


def main():
    ver = find_first("verify_submission_dqi.py")
    comp = ver.parents[2]
    sys.path.insert(0, str(comp / "kickmix"))
    sys.path.insert(1, str(comp / "verifiers"))
    import kickmix as km
    from dqi import verify_submission_dqi as vdqi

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
    log(f"loaded {member} sha={sha[:16]} bytes={dst.stat().st_size}")
    c = km.Circuit.from_file(str(dst), format="kmb")
    baseT = int(c.operation_statistics().num_toffoli_like)
    Q = int(c.num_qubits)
    log(f"Q={Q} staticT={baseT} ops={len(c)}")
    src = TMP / "q890.kmx"
    c.to_file(str(src), format="kmx")
    del c
    log(f"kmx {src.stat().st_size/1e6:.0f} MB")

    # pass 1: forward ungated CCX multiset, reverse CCX list, global last touch
    fwd = Counter()
    rev = []  # (op_idx, stage, a, b, t, gated)
    last_touch = {}
    stack, gated, op_idx = [], False, 0
    stage_of = {}
    with src.open("r", errors="replace") as f:
        for raw in f:
            l = raw.strip()
            if not l or l.startswith(SKIP):
                continue
            if l.startswith("INFO_TAG "):
                try:
                    tag = l.split('"', 2)[1]
                except IndexError:
                    continue
                if tag.startswith("@enter:"):
                    stack.append(tag[7:])
                elif tag.startswith("@exit:") and stack:
                    stack.pop()
                continue
            parts = l.split()
            op = parts[0]
            if op == "PUSH_CONDITION":
                gated = True
                op_idx += 1
                continue
            if op == "POP_CONDITION":
                gated = False
                op_idx += 1
                continue
            qs = [int(t[1:]) for t in parts[1:] if t.startswith("q") and t[1:].isdigit()]
            stage = stack[0] if stack else "no_tag"
            stage_of[op_idx] = stage
            for q in qs:
                last_touch[q] = op_idx
            if op == "CCX" and len(qs) >= 3:
                a, b, t = qs[0], qs[1], qs[2]
                sig = (min(a, b), max(a, b), t)
                if stage in FWD_STAGES and not gated:
                    fwd[sig] += 1
                elif stage in REV_STAGES:
                    rev.append((op_idx, stage, a, b, t, gated))
            op_idx += 1
    log(f"scan: fwd_ungated_ccx={sum(fwd.values())} rev_ccx={len(rev)} ops={op_idx}")

    avail = Counter(fwd)
    cand = []
    stats = Counter()
    for (pos, stage, a, b, t, gated) in rev:
        sig = (a, b, t)
        matched = avail[sig] > 0
        if matched:
            avail[sig] -= 1
        if gated:
            stats["gated"] += 1
            continue
        if t < 840:
            stats["target_syndrome"] += 1
            continue
        stats["target_ancilla"] += 1
        if not matched:
            stats["anc_unmatched"] += 1
            continue
        stats["anc_matched"] += 1
        if last_touch.get(t) != pos:
            stats["anc_matched_not_last"] += 1
            continue
        stats["candidate"] += 1
        cand.append((pos, stage, a, b, t))
    cand_set = {c[0] for c in cand}
    per_stage = Counter(c[1] for c in cand)
    log(f"stats {dict(stats)} per_stage {dict(per_stage)}")

    # pass 2: rewrite
    rel = TMP / "q890_rel.kmx"
    stack, op_idx, written = [], 0, 0
    with src.open("r", errors="replace") as f, rel.open("w") as g:
        for raw in f:
            l = raw.rstrip("\n")
            s = l.strip()
            if not s or s.startswith(SKIP):
                g.write(l + "\n")
                continue
            if s.startswith("INFO_TAG "):
                try:
                    tag = s.split('"', 2)[1]
                except IndexError:
                    g.write(l + "\n")
                    continue
                if tag.startswith("@enter:"):
                    stack.append(tag[7:])
                elif tag.startswith("@exit:") and stack:
                    stack.pop()
                g.write(l + "\n")
                continue
            parts = s.split()
            op = parts[0]
            if op in ("PUSH_CONDITION", "POP_CONDITION"):
                op_idx += 1
                g.write(l + "\n")
                continue
            if op_idx in cand_set:
                qs = [x for x in parts[1:] if x.startswith("q")]
                qa, qb, qt = qs[0], qs[1], qs[2]
                g.write(f"HMR {qt} b49140\nCZ {qa} {qb} if b49140\n")
                written += 1
            else:
                g.write(l + "\n")
            op_idx += 1
    log(f"rewrote {written} gates -> {rel} {rel.stat().st_size/1e6:.0f} MB")

    c2 = km.Circuit.from_file(str(rel), format="kmx")
    st2 = c2.operation_statistics()
    log(f"rewritten Q={c2.num_qubits} staticT={int(st2.num_toffoli_like)} ops={len(c2)}")

    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=1024)
    vdqi.validate_registers(c2, spec)
    rep = dynamic(c2, km, vdqi, batches=4, batch_size=256)
    log(f"dynamic {rep}")

    out = {"sha_src": sha, "Q": Q, "staticT_src": baseT, "staticT_rewritten": int(st2.num_toffoli_like),
           "rewritten_gates": written, "candidate_stats": dict(stats), "per_stage": dict(per_stage),
           "dynamic_1024": rep, "num_bits": int(c2.num_bits), "ops": len(c2)}
    (OUT / "rewrite.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


def dynamic(circuit, km, vdqi, batches=4, batch_size=256):
    import numpy as np
    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=batches * batch_size)
    synd, mbuc, anc = vdqi.validate_registers(circuit, spec)
    synd_a, mbuc_a = km.array(synd), km.array(mbuc)
    w = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    seeds = np.random.SeedSequence(0x5170_2026, pool_size=8).generate_state(8 * batches, dtype=np.uint64).reshape(-1, 2, 4)
    tot = val = ph = 0
    per = []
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
        n = int(sim.operation_statistics().num_toffoli_like)
        per.append(n)
        tot += n
    return {"shots": batches * batch_size, "mean_toffoli": tot / (batches * batch_size),
            "value_errors": val, "phase_errors": ph, "per_batch": per}


if __name__ == "__main__":
    main()

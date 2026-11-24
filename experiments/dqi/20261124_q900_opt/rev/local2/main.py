"""890Q reverse window census (corrected): strict sandwich fusion + run composition + exact families.

Corrections vs the first census: a CCX/CZ/CCX sandwich is only counted when nothing else touches the
three qubits between the two CCXs and exactly one CZ on the target sits between them; run composition
distinguishes duplicated (a,b,t) triples inside a run that are NOT cancellable because other gates touch
the controls in between.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
TMP = Path("/tmp/cen2")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km  # noqa: E402

PAID = frozenset(("CCX", "CCZ", "CSWAP", "CCX_CARRY"))
ZERO, ONE, UNK = 0, 1, 2
GAP = 50


def fetch_890() -> Path:
    z = next(p for p in input_root.rglob("submission.zip") if "shut-up-and-calculate" in p.as_posix())
    out = TMP / "q890.kmb"
    with zipfile.ZipFile(z) as zf:
        m = next(n for n in zf.namelist() if n.endswith("dqi.kmb"))
        with zf.open(m) as s, out.open("wb") as d:
            shutil.copyfileobj(s, d, length=1 << 20)
    return out


def main() -> None:
    t0 = time.time()
    kmb = fetch_890()
    c = km.Circuit.from_file(str(kmb), format="kmb")
    nq = int(c.num_qubits)
    kmx = TMP / "q890.kmx"
    c.to_file(str(kmx), format="kmx")
    print(f"Q={nq} ops={len(c):,} T={int(c.operation_statistics().num_toffoli_like):,}", flush=True)
    del c

    syndrome: set[int] = set()
    reg_append: dict[str, list[int]] = {}
    reg_name: dict[str, str] = {}
    with kmx.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("APPEND_TO_REGISTER "):
                p = line.split()
                if p[1][0] == "q":
                    reg_append.setdefault(p[2], []).append(int(p[1][1:]))
                continue
            if line.startswith("REGISTER "):
                p = line.split()
                reg_name[p[1]] = p[2].strip('"')
                continue
            break
    for rid, name in reg_name.items():
        if name.startswith("S"):
            syndrome.update(reg_append.get(rid, []))

    val = [ZERO] * nq
    for q in syndrome:
        val[q] = UNK

    fam: Counter = Counter()
    fam_stage: dict[str, Counter] = defaultdict(Counter)
    win: dict[str, Counter] = defaultdict(Counter)   # per stage window stats
    samples: dict[str, list] = defaultdict(list)
    cond = 0
    stack: list[str] = []
    op_idx = 0
    pending_discard: dict[int, tuple[int, str, bool]] = {}
    # strict sandwich state: key (a,b,t) -> {"idx","stage","cz":bool,"stage_cz":str|None}
    sand: dict[tuple[int, int, int], dict] = {}
    # run composition
    run: dict | None = None
    last_paid_op = -10**9

    def note(name: str, stage: str, line: str, idx: int) -> None:
        fam[name] += 1
        fam_stage[stage][name] += 1
        if len(samples[name]) < 20:
            samples[name].append({"op_idx": idx, "stage": stage, "line": line})

    def close_run(stage: str) -> None:
        nonlocal run
        if run is None:
            return
        n = run["n"]
        tgts = run["targets"]
        trip = run["triples"]
        dup_triples = sum(v - 1 for v in trip.values() if v > 1)
        win[stage]["runs"] += 1
        win[stage][f"run_len_{min(n, 60)}"] += 1
        win[stage]["ccx_in_runs"] += n
        win[stage]["dup_triples_in_run"] += dup_triples
        if len(set(tgts)) == len(tgts):
            win[stage]["runs_all_distinct_target"] += 1
        if n == 1:
            win[stage]["runs_len1"] += 1
        run = None

    with kmx.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            l = raw.rstrip("\n")
            if not l or l.startswith(("APPEND_TO_REGISTER ", "REGISTER ", "SEMANTIC", "ANNOTATION")):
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
            p = l.split(" ")
            op = p[0]
            stage = stack[0] if stack else "-"
            if op in ("PUSH_CONDITION", "POP_CONDITION"):
                cond += 1 if op == "PUSH_CONDITION" else -1
                cond = max(0, cond)
                op_idx += 1
                continue
            qs = [int(t[1:]) for t in p[1:] if t[:1] == "q" and t[1:].isdigit()]
            qset = set(qs)
            cond_here = cond > 0

            # ---- strict sandwich invalidation / detection
            for k in list(sand):
                if qset & set(k):
                    if op == "CCX" and tuple(qs) == k and sand[k]["cz"]:
                        note("S1_strict_sandwich", sand[k]["stage"], l, sand[k]["idx"])
                        del sand[k]
                    elif (op == "CZ" and len(qs) == 2 and k[2] in qs and not sand[k]["cz"]
                          and len(qset & set(k)) == 1):
                        sand[k]["cz"] = True
                    else:
                        del sand[k]

            # ---- discard bookkeeping
            for q in qs:
                if q in pending_discard:
                    idx0, st0, fresh = pending_discard.pop(q)
                    if op == "R" and not cond_here and fresh:
                        note("N3_ccx_discarded_by_reset", st0, l, idx0)

            if op in PAID:
                if op == "CCX" and len(qs) == 3:
                    a, b, t = qs
                    if a == b or a == t or b == t:
                        note("N2_degenerate", stage, l, op_idx)
                    elif val[a] == ZERO or val[b] == ZERO:
                        note("N0_zero_control", stage, l, op_idx)
                    elif val[a] == ONE or val[b] == ONE:
                        note("N1_one_control", stage, l, op_idx)
                    else:
                        pending_discard[t] = (op_idx, stage, val[t] == ZERO)
                        sand.setdefault((a, b, t), {"idx": op_idx, "stage": stage, "cz": False})
                elif op == "CCZ" and len(qs) == 3:
                    a, b, t = qs
                    if a == b or a == t or b == t:
                        note("N2_degenerate", stage, l, op_idx)
                    elif ZERO in (val[a], val[b], val[t]):
                        note("N0_zero_control", stage, l, op_idx)
                    elif ONE in (val[a], val[b], val[t]):
                        note("N1_one_control", stage, l, op_idx)
                elif op == "CSWAP" and len(qs) == 3:
                    if qs[0] in qs[1:]:
                        note("N2_degenerate", stage, l, op_idx)
                    elif val[qs[0]] == ZERO:
                        note("N0_zero_control", stage, l, op_idx)

                # ---- run composition (paid runs with gap <= GAP)
                if op == "CCX":
                    if run is None or stage != run["stage"] or op_idx - last_paid_op > GAP:
                        close_run(run["stage"] if run else stage)
                        run = {"stage": stage, "n": 0, "targets": [], "triples": Counter()}
                    run["n"] += 1
                    run["targets"].append(qs[2])
                    run["triples"][tuple(qs)] += 1
                else:
                    close_run(run["stage"] if run else stage)
                last_paid_op = op_idx

                # ---- value propagation
                if op == "CCX" and len(qs) == 3:
                    a, b, t = qs
                    if cond_here:
                        val[t] = UNK
                    elif val[a] == ZERO or val[b] == ZERO:
                        pass
                    elif val[a] == ONE and val[b] == ONE:
                        val[t] = ZERO if val[t] == ONE else ONE if val[t] == ZERO else UNK
                    else:
                        val[t] = UNK
                elif op == "CSWAP" and len(qs) == 3:
                    ctrl, a, b = qs
                    if not cond_here and val[ctrl] == ONE:
                        val[a], val[b] = val[b], val[a]
                    elif not cond_here and val[ctrl] == ZERO:
                        pass
                    else:
                        val[a] = val[b] = UNK
            elif op == "CX" and len(qs) == 2:
                cq, t = qs
                if cond_here:
                    val[t] = UNK
                elif val[cq] == ONE:
                    val[t] = ZERO if val[t] == ONE else ONE if val[t] == ZERO else UNK
                elif val[cq] == UNK:
                    val[t] = UNK
            elif op == "SWAP" and len(qs) == 2:
                a, b = qs
                val[a], val[b] = val[b], val[a]
            elif op == "X" and len(qs) == 1:
                q = qs[0]
                val[q] = (ZERO if val[q] == ONE else ONE if val[q] == ZERO else UNK) if not cond_here else UNK
            elif op in ("R", "HMR") and qs:
                val[qs[0]] = ZERO if not cond_here else UNK
            op_idx += 1
    close_run(run["stage"] if run else "-")
    print(f"parsed {op_idx:,} ops in {time.time()-t0:.0f}s", flush=True)

    out = {
        "num_qubits": nq, "ops": op_idx, "syndrome_qubits": len(syndrome),
        "exact_families": dict(fam),
        "exact_families_by_stage": {k: dict(v) for k, v in fam_stage.items()},
        "window_by_stage": {k: dict(v) for k, v in win.items()},
        "samples": samples,
    }
    (WORK / "window_census.json").write_text(json.dumps(out, indent=1))
    print("CENSUS", json.dumps({"exact": dict(fam)}), flush=True)
    for k, v in win.items():
        print(f"  {k:<12} runs={v.get('runs',0):>6} ccx_in_runs={v.get('ccx_in_runs',0):>7} "
              f"len1={v.get('runs_len1',0):>6} all_distinct={v.get('runs_all_distinct_target',0):>6} "
              f"dup_triples={v.get('dup_triples_in_run',0):>5}", flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()

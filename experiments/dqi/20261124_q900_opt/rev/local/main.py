"""890Q local-window census: every EXACT paid-gate reduction family, with witnesses.

Tracks a sound abstract value (ZERO / ONE / UNKNOWN) per qubit through the tape:
  * reset (R / HMR) -> ZERO;  X -> flip;  CX / CCX / CSWAP / SWAP propagate;  CZ / CCZ / Z phase only,
  * anything inside a PUSH_CONDITION block only ever weakens the known value (never strengthens it),
  * at tape start the syndrome-register qubits are UNKNOWN and every other qubit is ZERO.

Families counted (all exact, i.e. the gate's removal/conversion preserves the unitary for every input):
  N0  paid gate with a control that is provably ZERO        -> delete              (-1 T)
  N1  paid gate with a control that is provably ONE         -> CCX->CX, CCZ->CZ    (-1 T)
  N2  degenerate control sets (a==b for CCX/CCZ)            -> CX / CZ             (-1 T)
  N3  CCX whose fresh target is discarded by the next touch being an unconditional R (-1 T)
  S1  CCX(a,b,t) + CZ(c,t) + CCX(a,b,t) sandwich            -> CZ + CCZ            (-1 T)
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
TMP = Path("/tmp/loc")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km  # noqa: E402

PAID = frozenset(("CCX", "CCZ", "CSWAP", "CCX_CARRY"))
ZERO, ONE, UNK = 0, 1, 2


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

    # pass 1: registers (top of file) to seed the syndrome set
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
            if not line.startswith(("APPEND", "REGISTER")):
                break
    for rid, name in reg_name.items():
        if name.startswith("S"):
            syndrome.update(reg_append.get(rid, []))
    print(f"syndrome qubits: {len(syndrome)}", flush=True)

    val = [ZERO] * nq
    for q in syndrome:
        val[q] = UNK

    fam: Counter = Counter()
    fam_stage: dict[str, Counter] = defaultdict(Counter)
    samples: dict[str, list] = defaultdict(list)
    total_cut = 0
    pending: dict[int, tuple[int, str, bool]] = {}  # target -> (op_idx, stage, fresh)
    cond = 0
    stack: list[str] = []
    op_idx = 0
    paid_seen = 0
    open_ccx: dict[tuple[int, ...], tuple[int, str, bool]] = {}
    last_touch: dict[int, tuple[int, tuple]] = {}

    def note(name: str, stage: str, line: str, idx: int) -> None:
        nonlocal total_cut
        fam[name] += 1
        fam_stage[stage][name] += 1
        total_cut += 1
        if len(samples[name]) < 25:
            samples[name].append({"op_idx": idx, "stage": stage, "line": line})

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
            cond_here = cond > 0 and "if" in p
            unknown_ctx = cond > 0

            # resolve pending "fresh target then R" bookkeeping
            for q in qs:
                if q in pending:
                    idx0, st0, fresh = pending.pop(q)
                    if op == "R" and not cond_here and fresh:
                        note("N3_ccx_discarded_by_reset", st0, l, idx0)
            for q in qs:
                open_ccx.pop(("q", q), None)

            if op in PAID:
                paid_seen += 1
                cut = None
                if op == "CCX" and len(qs) == 3:
                    a, b, t = qs
                    if a == b or a == t or b == t:
                        cut = "N2_degenerate"
                    elif val[a] == ZERO or val[b] == ZERO:
                        cut = "N0_zero_control"
                    elif val[a] == ONE or val[b] == ONE:
                        cut = "N1_one_control"
                    else:
                        key = (a, b, t)
                        if key in open_ccx and open_ccx[key][2]:
                            cut = "S1_sandwich"
                        else:
                            pending[t] = (op_idx, stage, val[t] == ZERO)
                            open_ccx[key] = (op_idx, stage, True)
                elif op == "CCZ" and len(qs) == 3:
                    a, b, t = qs
                    if a == b or a == t or b == t:
                        cut = "N2_degenerate"
                    elif ZERO in (val[a], val[b], val[t]):
                        cut = "N0_zero_control"
                    elif ONE in (val[a], val[b], val[t]):
                        cut = "N1_one_control"
                elif op == "CSWAP" and len(qs) == 3:
                    ctrl = qs[0]
                    if ctrl in qs[1:]:
                        cut = "N2_degenerate"
                    elif val[ctrl] == ZERO:
                        cut = "N0_zero_control"
                if cut:
                    note(cut, stage, l, op_idx)

                # value propagation (conservative under conditionals)
                if op == "CCX" and len(qs) == 3:
                    a, b, t = qs
                    if not unknown_ctx:
                        if val[a] == ZERO or val[b] == ZERO:
                            pass
                        elif val[a] == ONE and val[b] == ONE:
                            val[t] = ONE if val[t] == ZERO else ZERO if val[t] == ONE else UNK
                        else:
                            val[t] = UNK
                    else:
                        val[t] = UNK
                elif op == "CCZ":
                    pass
                elif op == "CSWAP" and len(qs) == 3:
                    ctrl, a, b = qs
                    if not unknown_ctx and val[ctrl] == ZERO:
                        pass
                    elif not unknown_ctx and val[ctrl] == ONE:
                        val[a], val[b] = val[b], val[a]
                    else:
                        val[a] = val[b] = UNK
            elif op == "CX" and len(qs) == 2:
                cq, t = qs
                if not unknown_ctx:
                    if val[cq] == ONE:
                        val[t] = ONE if val[t] == ZERO else ZERO if val[t] == ONE else UNK
                    elif val[cq] == UNK:
                        val[t] = UNK
                else:
                    val[t] = UNK
            elif op == "SWAP" and len(qs) == 2:
                a, b = qs
                val[a], val[b] = val[b], val[a]
            elif op == "X" and len(qs) == 1:
                q = qs[0]
                if not unknown_ctx:
                    val[q] = ONE if val[q] == ZERO else ZERO if val[q] == ONE else UNK
                else:
                    val[q] = UNK
            elif op in ("R", "HMR") and len(qs) >= 1:
                q = qs[0]
                val[q] = ZERO if not unknown_ctx else UNK
            elif op == "Z":
                pass
            op_idx += 1
    print(f"parsed {op_idx:,} ops ({paid_seen:,} paid) in {time.time()-t0:.0f}s", flush=True)

    out = {
        "num_qubits": nq,
        "ops": op_idx,
        "paid": paid_seen,
        "syndrome_qubits": len(syndrome),
        "cut_total": total_cut,
        "families": dict(fam),
        "families_by_stage": {k: dict(v) for k, v in fam_stage.items()},
        "samples": samples,
    }
    (WORK / "local_census.json").write_text(json.dumps(out, indent=1))
    print("CENSUS", json.dumps({"cuts": total_cut, "families": dict(fam),
                                "by_stage": {k: dict(v) for k, v in fam_stage.items()}}), flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()

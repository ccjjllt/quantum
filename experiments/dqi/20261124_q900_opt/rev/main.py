"""Diagnose the 890Q reverse-pass T premium: generator source + fine-grained per-stage profiles.

Outputs (all under /kaggle/working):
  * notebook sources for both 890Q authors (`__notebook__.ipynb` -> extracted code cells as .py),
  * per-stage block families with the CX fan-in/fan-out signature of every CCX, so a forward block can
    be compared with its own reverse block (an exact adjoint must mirror the signature),
  * exact cancellation scan (CCX/CCZ/CSWAP/CX/CZ/SWAP pairs that cancel with only disjoint ops between),
  * per-stage HMR / R / BIT_STORE / PUSH_CONDITION counts.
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
TMP = Path("/tmp/rev")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km  # noqa: E402

PAID = frozenset(("CCX", "CCZ", "CSWAP", "CCX_CARRY"))
SELFINV = frozenset(("CCX", "CCZ", "CSWAP", "CX", "CZ", "SWAP", "X", "Z"))
GAP = 50
STAGES_900 = [
    ("01_lambda_selector", 19_845_490), ("02_classical_decoder_entry", 138_583),
    ("03_quantum_decoder_to_field_1", 12_419_616), ("04_field_1", 52_915),
    ("05_field_1_to_field_2", 831_418), ("06_field_2", 69_814),
    ("07_field_2_to_root_1330_phase", 9_093_322), ("08_lambda_phase", 73),
    ("09_root_1330_phase_to_field_3", 4_431_050), ("10_field_3", 19_925),
    ("11_field_3_to_field_4", 3_053_935), ("12_field_4", 21_410),
    ("13_decoder_return", 19_804_589), ("14_restore_gauges", 48),
]


# ------------------------------------------------------------------ sources
def dump_notebook_sources() -> dict:
    out = {}
    for nb in sorted(input_root.rglob("__notebook__.ipynb")):
        tag = nb.parts[-2] if len(nb.parts) > 1 else "nb"
        if not any(t in nb.as_posix() for t in ("vqcc-t7421-eligible", "shut-up-and-calculate")):
            continue
        try:
            cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
        except Exception as exc:  # noqa: BLE001
            out[tag] = {"error": str(exc)}
            continue
        code = []
        for c in cells:
            if c.get("cell_type") == "code":
                src = c.get("source", "")
                code.append("".join(src) if isinstance(src, list) else src)
        text = "\n\n# " + "-" * 70 + "\n\n".join(code)
        dst = WORK / f"src_{tag}.py"
        dst.write_text(text, encoding="utf-8")
        out[tag] = {"cells": len(cells), "code_chars": len(text), "file": dst.name}
        print(f"notebook {tag}: {len(cells)} cells, {len(text)} chars -> {dst.name}", flush=True)
    # any loose .py / .json in those notebook dirs
    loose = []
    for p in sorted(input_root.rglob("*")):
        if p.is_file() and any(t in p.as_posix() for t in ("vqcc-t7421-eligible", "shut-up-and-calculate")):
            if p.suffix in (".py", ".json", ".txt", ".md") and p.stat().st_size < 2_000_000:
                loose.append({"path": str(p), "size": p.stat().st_size})
    out["loose"] = loose
    return out


# ------------------------------------------------------------------ profile
def profile(kmx: Path, stage_ranges, label: str) -> dict:
    hist: Counter = Counter()
    stage_ops: Counter = Counter()
    stage_paid: Counter = Counter()
    stage_kind: dict[str, Counter] = defaultdict(Counter)
    stage_other: dict[str, Counter] = defaultdict(Counter)
    blocks: dict[str, Counter] = defaultdict(Counter)
    ccx_fan: dict[str, Counter] = defaultdict(Counter)  # stage -> (cx_before, cx_after) -> n
    cancels: Counter = Counter()
    cancel_samples: list[dict] = []
    stack: list[str] = []
    cond = 0
    op_idx = 0
    last_touch: dict[int, tuple[int, tuple]] = {}
    cx_run = 0
    pending: list[tuple[str, int, int, tuple]] = []  # (stage, cx_before, cond, key)
    bounds, b_i = [], 0
    if stage_ranges:
        acc = 0
        for _n, cnt in stage_ranges:
            acc += cnt
            bounds.append(acc)
    t0 = time.time()

    def flush_pending(after: int) -> None:
        for stage, before, _c, _k in pending:
            ccx_fan[stage][(min(before, 20), min(after, 20))] += 1
        pending.clear()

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
            if op in ("PUSH_CONDITION", "POP_CONDITION"):
                cond += 1 if op == "PUSH_CONDITION" else -1
                cond = max(0, cond)
                hist[op] += 1
                op_idx += 1
                continue
            qubits = tuple(int(t[1:]) for t in p[1:] if t[:1] == "q" and t[1:].isdigit())
            if stack:
                stage = stack[0]
            elif stage_ranges:
                while b_i < len(bounds) - 1 and op_idx >= bounds[b_i]:
                    b_i += 1
                stage = stage_ranges[b_i][0]
            else:
                stage = "no_tag"
            hist[op] += 1
            stage_ops[stage] += 1
            if op not in ("CX", "BIT_INVERT", "BIT_STORE0", "BIT_STORE1", "PUSH_CONDITION", "POP_CONDITION"):
                stage_other[stage][op] += 1
            if op == "CX":
                cx_run += 1
            else:
                if op in PAID or op in SELFINV or len(qubits) >= 1:
                    flush_pending(cx_run)
                cx_run = 0

            if op in PAID:
                stage_paid[stage] += 1
                stage_kind[stage][op] += 1
                key = (op, qubits, cond > 0)
                # exact cancellation: previous op touching every one of these qubits is this same op
                if op in SELFINV and len(qubits) >= 2:
                    prev = [last_touch.get(q) for q in qubits]
                    if all(pp is not None and pp[1] == key for pp in prev) and len({pp[0] for pp in prev}) == 1:
                        cancels[f"{stage}:{op}"] += 1
                        if len(cancel_samples) < 40:
                            cancel_samples.append({"stage": stage, "op": op, "qubits": list(qubits),
                                                   "op_idx": op_idx, "first_at": prev[0][0]})
                if op == "CCX":
                    pending.append((stage, cx_run, cond, key))
                blocks[stage][(op == "CCX", op == "CCZ", op == "CSWAP")] += 1
            if len(qubits) >= 2 and op in SELFINV:
                for q in qubits:
                    last_touch[q] = (op_idx, (op, qubits, cond > 0))
            elif qubits:
                for q in qubits:
                    last_touch[q] = (op_idx, (op, qubits, cond > 0))
            op_idx += 1
    flush_pending(cx_run)

    print(f"  [{label}] {op_idx:,} ops, {sum(stage_paid.values()):,} paid, {time.time()-t0:.0f}s", flush=True)
    return {
        "ops": op_idx,
        "paid_total": sum(stage_paid.values()),
        "op_hist": dict(hist),
        "stage_ops": dict(stage_ops),
        "stage_paid": dict(stage_paid),
        "stage_kind": {k: dict(v) for k, v in stage_kind.items()},
        "stage_other": {k: dict(v) for k, v in stage_other.items()},
        "ccx_fan_hist": {k: {f"{a}/{b}": n for (a, b), n in v.most_common(25)} for k, v in ccx_fan.items()},
        "cancels": dict(cancels),
        "cancel_samples": cancel_samples,
    }


def fetch_890() -> Path:
    z = next(p for p in input_root.rglob("submission.zip") if "shut-up-and-calculate" in p.as_posix())
    out = TMP / "q890.kmb"
    with zipfile.ZipFile(z) as zf:
        m = next(n for n in zf.namelist() if n.endswith("dqi.kmb"))
        with zf.open(m) as s, out.open("wb") as d:
            shutil.copyfileobj(s, d, length=1 << 20)
    return out


def fetch_900() -> Path:
    z = next(p for p in input_root.rglob("submission.zip") if "quantum-ai-32-85306-ready" in p.as_posix())
    out = TMP / "q900.kmb"
    with zipfile.ZipFile(z) as zf:
        m = next(n for n in zf.namelist() if n.endswith("dqi.kmb"))
        with zf.open(m) as s, out.open("wb") as d:
            shutil.copyfileobj(s, d, length=1 << 20)
    return out


def main() -> None:
    t0 = time.time()
    out = {"sources": dump_notebook_sources()}
    for label, kmb, ranges in (("q890", fetch_890(), None), ("q900", fetch_900(), STAGES_900)):
        c = km.Circuit.from_file(str(kmb), format="kmb")
        kmx = TMP / f"{label}.kmx"
        c.to_file(str(kmx), format="kmx")
        print(f"{label}: Q={int(c.num_qubits)} ops={len(c):,} T={int(c.operation_statistics().num_toffoli_like):,}", flush=True)
        del c
        out[label] = profile(kmx, ranges, label)
        kmx.unlink(missing_ok=True)
    (WORK / "rev_profile.json").write_text(json.dumps(out, indent=1))
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE", json.dumps({"elapsed": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()

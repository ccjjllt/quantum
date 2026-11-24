"""Q900 occupancy / live-range / renumbering feasibility analysis for the DQI base circuit 4b572141.

Runs on Kaggle CPU. Produces:
  - summary.json        : circuit facts, peaks, dead qubits, verdict numbers
  - qubit_table.json    : per-qubit role / touches / first / last / segments / live length
  - segments_top.json   : the busiest segments and the live set at the global peak
  - gen_sources.json    : generator-source inventory + allocation-pattern lines (tonylica dataset)

Liveness model
--------------
A qubit's "segment" starts at its first touch after a reset and ends at the next reset on it
(`R` / `HMR` both leave the qubit in |0>, verified locally against kickmix), or at its last touch.
Two qubits may share one physical wire iff *every* pair of their segments is time-disjoint, because a
renumbering map is a function of the qubit id (all segments of a qubit land on the same wire).
Conditional resets are treated as NOT freeing the wire (conservative).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import shutil
import struct
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

WORK = Path("/kaggle/working")
TMP = Path("/tmp/q900")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km  # noqa: E402
from dqi import verify_submission_dqi as vdqi  # noqa: E402

BASE_SHA = "4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52"
WINDOW = 2_500_000
PREFIX_LINES = ("APPEND_TO_REGISTER", "REGISTER", "INFO_TAG", "SEMANTIC", "ANNOTATION")
RESET_OPS = frozenset(("R", "HMR"))


def extract_base() -> Path:
    zip_path = next(
        p for p in input_root.rglob("submission.zip") if "quantum-ai-32-85306-ready" in p.as_posix()
    )
    out = TMP / "dqi.kmb"
    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith("dqi.kmb"))
        with zf.open(member) as src, out.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
    with out.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    print(f"base kmb: {out} size={out.stat().st_size} sha256={sha}", flush=True)
    return out, sha


def probe_binary(path: Path, op_sizes: Counter) -> dict:
    """Reads the KMB head/tail and tests whether the op stream is fixed-width per op kind."""
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(256)
        f.seek(max(0, size - 256))
        tail = f.read(256)
    head_u32 = list(struct.unpack("<64I", head))
    tail_off = max(0, size - 256)
    tail_u32 = list(struct.unpack("<64I", tail))
    predicted = int(sum(op_sizes.values()))
    return {
        "file_size": size,
        "head_hex": head[:96].hex(),
        "head_u32": head_u32,
        "tail_offset": tail_off,
        "tail_hex": tail.hex(),
        "tail_u32": tail_u32,
        "predicted_op_stream_bytes": predicted,
        "implied_fixed_overhead": size - predicted,
    }


def stream_analyze(kmx_path: Path, nq: int) -> dict:
    """Single pass: per-qubit touches / first / last / reset-terminated segments, register map."""
    first = [-1] * nq
    last = [-1] * nq
    cnt = [0] * nq
    nres = [0] * nq
    ncond_res = [0] * nq
    cur_start = [-1] * nq
    cur_n = [0] * nq
    seg_s: list[int] = []
    seg_e: list[int] = []
    seg_n: list[int] = []
    seg_q: list[int] = []
    reg_append: dict[str, list[int]] = {}
    reg_append_bits: dict[str, list[int]] = {}
    reg_name: dict[str, str] = {}
    hist: Counter = Counter()
    op_bytes: Counter = Counter()

    cond_depth = 0
    op_idx = 0
    t0 = time.time()

    with kmx_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            l = raw.rstrip("\n")
            if not l:
                continue
            if l.startswith("APPEND_TO_REGISTER "):
                p = l.split()
                tok = p[1]
                if tok[0] == "q":
                    reg_append.setdefault(p[2], []).append(int(tok[1:]))
                elif tok[0] == "b":
                    reg_append_bits.setdefault(p[2], []).append(int(tok[1:]))
                continue
            if l.startswith("REGISTER "):
                p = l.split()
                reg_name[p[1]] = p[2].strip('"')
                continue
            if l.startswith(("INFO_TAG ", "SEMANTIC", "ANNOTATION")):
                continue
            p = l.split()
            op = p[0]
            if op == "PUSH_CONDITION":
                cond_depth += 1
                hist[op] += 1
                op_idx += 1
                continue
            if op == "POP_CONDITION":
                cond_depth = max(0, cond_depth - 1)
                hist[op] += 1
                op_idx += 1
                continue

            is_reset = op in RESET_OPS
            cond = "if" in p  # conditions are always classical bit tests
            nq_op = 0
            nb_op = 0
            for tok in p[1:]:
                t0c = tok[0]
                if t0c == "q":
                    q = int(tok[1:])
                    nq_op += 1
                    if first[q] < 0:
                        first[q] = op_idx
                    last[q] = op_idx
                    cnt[q] += 1
                    if cur_start[q] < 0:
                        cur_start[q] = op_idx
                        cur_n[q] = 0
                    cur_n[q] += 1
                    if is_reset and nq_op == 1 and q == int(p[1][1:]):
                        if cond:
                            ncond_res[q] += 1  # conservative: wire stays reserved
                        else:
                            seg_s.append(cur_start[q])
                            seg_e.append(op_idx)
                            seg_n.append(cur_n[q])
                            seg_q.append(q)
                            cur_start[q] = -1
                            cur_n[q] = 0
                            nres[q] += 1
                elif t0c == "b":
                    nb_op += 1
            hist[op] += 1
            op_bytes[op] += 1 + 4 * (nq_op + nb_op)
            op_idx += 1
            if op_idx % 10_000_000 == 0:
                print(f"  {op_idx:,} ops  {time.time()-t0:.0f}s", flush=True)

    for q in range(nq):
        if cur_start[q] >= 0:
            seg_s.append(cur_start[q])
            seg_e.append(last[q] if last[q] >= 0 else cur_start[q])
            seg_n.append(cur_n[q])
            seg_q.append(q)
            cur_start[q] = -1

    print(f"parsed {op_idx:,} ops in {time.time()-t0:.1f}s; segments={len(seg_s):,}", flush=True)
    return {
        "ops": op_idx,
        "hist": dict(hist),
        "op_bytes": dict(op_bytes),
        "first": first,
        "last": last,
        "cnt": cnt,
        "nres": nres,
        "ncond_res": ncond_res,
        "seg_s": np.asarray(seg_s, dtype=np.int64),
        "seg_e": np.asarray(seg_e, dtype=np.int64),
        "seg_q": np.asarray(seg_q, dtype=np.int64),
        "seg_n": np.asarray(seg_n, dtype=np.int64),
        "reg_append": reg_append,
        "reg_append_bits": reg_append_bits,
        "reg_name": reg_name,
    }


def sweep_peak(seg_s: np.ndarray, seg_e: np.ndarray, total_ops: int) -> dict:
    """Concurrency of inclusive intervals [s, e]; a wire freed at e is reusable at e+1."""
    if len(seg_s) == 0:
        return {"peak": 0, "peak_op": -1, "window_peak": [], "nwin": 0}
    times = np.concatenate([seg_s, seg_e + 1])
    deltas = np.concatenate([np.ones_like(seg_s), -np.ones_like(seg_e)])
    order = np.lexsort((deltas, times))
    t = times[order]
    live = np.cumsum(deltas[order])
    ipk = int(np.argmax(live))
    nwin = total_ops // WINDOW + 1
    win = (t // WINDOW).astype(np.int64)
    win_peak = np.zeros(nwin, dtype=np.int64)
    np.maximum.at(win_peak, win, live)
    carry = 0
    for i in range(nwin):
        if win_peak[i] < carry:
            win_peak[i] = carry
        else:
            carry = win_peak[i]
    return {
        "peak": int(live[ipk]),
        "peak_op": int(t[ipk]),
        "window_peak": win_peak.tolist(),
        "nwin": nwin,
    }


def build_conflict_graph(seg_by_q: dict[int, list[tuple[int, int]]], qids: list[int]) -> dict[int, set[int]]:
    """Edge (a,b) iff some segment of a overlaps some segment of b."""
    adj: dict[int, set[int]] = {q: set() for q in qids}
    nbr = {q: seg_by_q[q] for q in qids}
    for i, a in enumerate(qids):
        for b in qids[i + 1:]:
            sa = nbr[a]
            sb = nbr[b]
            hit = False
            j = 0
            for s1, e1 in sa:
                while j < len(sb) and sb[j][1] < s1:
                    j += 1
                k = j
                while k < len(sb) and sb[k][0] <= e1:
                    hit = True
                    break
                if hit:
                    break
            if hit:
                adj[a].add(b)
                adj[b].add(a)
    return adj


def greedy_color(adj: dict[int, set[int]]) -> dict[int, int]:
    """DSATUR-style greedy coloring; returns qid -> color."""
    color: dict[int, int] = {}
    uncolored = set(adj)
    while uncolored:
        best = None
        best_key = None
        for q in uncolored:
            sat = len({color[n] for n in adj[q] if n in color})
            key = (sat, len(adj[q]))
            if best_key is None or key > best_key:
                best_key = key
                best = q
        banned = {color[n] for n in adj[best] if n in color}
        c = 0
        while c in banned:
            c += 1
        color[best] = c
        uncolored.discard(best)
    return color


def scan_generator_sources() -> dict:
    """Inventory tonylica's DQI generator sources and surface qubit-allocation patterns."""
    try:
        dqi_dir = next(
            p
            for p in input_root.rglob("dqi")
            if p.is_dir() and "quantum-ai-32-85306-task-generators" in p.as_posix()
        )
    except StopIteration:
        return {"found": False}
    out: dict = {"found": True, "dir": str(dqi_dir), "files": [], "alloc_lines": [], "stages_json": None}
    pats = ("alloc_qubits", "free(", "CircuitBuilder", "num_qubits", "perm", "gauge", "offset")
    for p in sorted(dqi_dir.rglob("*")):
        if not p.is_file():
            continue
        out["files"].append({"name": str(p.relative_to(dqi_dir)), "size": p.stat().st_size})
        if p.suffix == ".py" and p.stat().st_size < 2_000_000:
            dest = WORK / "gen_src" / p.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if any(pat in line for pat in pats):
                    out["alloc_lines"].append(f"{p.name}:{i}: {line.strip()[:200]}")
        if p.name == "stages.json":
            out["stages_json"] = json.loads(p.read_text(encoding="utf-8"))
    out["alloc_lines"] = out["alloc_lines"][:400]
    return out


def main() -> None:
    t0 = time.time()
    kmb_path, kmb_sha = extract_base()
    assert kmb_sha == BASE_SHA, f"base sha mismatch: {kmb_sha}"

    t_load = time.time()
    circuit = km.Circuit.from_file(str(kmb_path), format="kmb")
    nq = int(circuit.num_qubits)
    print(f"loaded in {time.time()-t_load:.1f}s: Q={nq} B={circuit.num_bits} R={circuit.num_registers} ops={len(circuit)}", flush=True)
    static_stats = circuit.operation_statistics()

    kmx_path = TMP / "dqi.kmx"
    t_kmx = time.time()
    circuit.to_file(str(kmx_path), format="kmx")
    print(f"wrote kmx {kmx_path.stat().st_size/1e6:.0f}MB in {time.time()-t_kmx:.1f}s", flush=True)

    prof = stream_analyze(kmx_path, nq)
    total_ops = prof["ops"]

    reg_role: dict[int, str] = {}
    for rid, name in prof["reg_name"].items():
        if not name.startswith("S"):
            continue
        for q in prof["reg_append"].get(rid, []):
            reg_role[q] = name
    s_qubits = sorted(reg_role)
    anc = [q for q in range(nq) if q not in reg_role]
    dead = [q for q in range(nq) if prof["cnt"][q] == 0]
    dead_anc = [q for q in dead if q in set(anc)]
    e_regs = {rid: bits for rid, bits in prof["reg_append_bits"].items()}
    e_names = {prof["reg_name"].get(rid, rid) for rid in e_regs}
    s_reg_map = {}
    for rid, name in prof["reg_name"].items():
        if name.startswith("S") and rid in prof["reg_append"]:
            s_reg_map[name] = sorted(prof["reg_append"][rid])

    # segments grouped per qubit
    seg_by_q: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for s, e, q in zip(prof["seg_s"].tolist(), prof["seg_e"].tolist(), prof["seg_q"].tolist()):
        seg_by_q[q].append((s, e))
    for q in seg_by_q:
        seg_by_q[q].sort()

    def maskset(qs):
        return np.isin(prof["seg_q"], np.asarray(qs, dtype=np.int64)) if qs else np.zeros(len(prof["seg_q"]), bool)

    all_sweep = sweep_peak(prof["seg_s"], prof["seg_e"], total_ops)
    s_mask = maskset(s_qubits)
    a_mask = maskset(anc)
    s_sweep = sweep_peak(prof["seg_s"][s_mask], prof["seg_e"][s_mask], total_ops)
    a_sweep = sweep_peak(prof["seg_s"][a_mask], prof["seg_e"][a_mask], total_ops)
    print(f"peaks: total={all_sweep['peak']} S={s_sweep['peak']} anc={a_sweep['peak']}", flush=True)

    # live count at an arbitrary op index (segments are inclusive)
    starts_sorted = np.sort(prof["seg_s"])
    ends_sorted = np.sort(prof["seg_e"] + 1)

    def live_at(t: int) -> int:
        return int(np.searchsorted(starts_sorted, t, "right") - np.searchsorted(ends_sorted, t, "right"))

    def live_set_at(t: int) -> list[int]:
        return sorted(q for q, segs in seg_by_q.items() if any(s <= t <= e for s, e in segs))

    # naive [first, last] intervals (no reset splitting) for comparison
    naive = [(prof["first"][q], prof["last"][q]) for q in range(nq) if prof["cnt"][q] > 0]
    ns = np.asarray([p[0] for p in naive], dtype=np.int64)
    ne = np.asarray([p[1] for p in naive], dtype=np.int64)
    naive_sweep = sweep_peak(ns, ne, total_ops)

    # conflict graph + greedy coloring (upper bound on needed wires)
    used = [q for q in range(nq) if prof["cnt"][q] > 0]
    adj = build_conflict_graph(seg_by_q, used)
    color = greedy_color(adj)
    n_colors = len(set(color.values()))
    anc_colors = greedy_color({q: adj[q] & set(anc) for q in anc if prof["cnt"][q] > 0}) if anc else {}
    n_anc_colors = len(set(anc_colors.values())) if anc_colors else 0
    print(f"greedy colors: all={n_colors} anc={n_anc_colors}", flush=True)

    # live set at the global peak op
    tpk = all_sweep["peak_op"]
    live_at_peak = live_set_at(tpk)
    role_counter = Counter(reg_role.get(q, "anc") for q in live_at_peak)
    n_s_live_peak = sum(1 for q in live_at_peak if q in reg_role)
    n_anc_live_peak = len(live_at_peak) - n_s_live_peak
    curve = {str(t): live_at(t) for t in range(0, total_ops + 1, max(1, total_ops // 60))}
    curve[f"{tpk}"] = all_sweep["peak"]
    print(f"peak composition: S={n_s_live_peak} anc={n_anc_live_peak} (at op {tpk})", flush=True)

    qubit_table = []
    for q in range(nq):
        segs = seg_by_q.get(q, [])
        qubit_table.append({
            "q": q,
            "role": reg_role.get(q, "anc"),
            "touches": int(prof["cnt"][q]),
            "first": int(prof["first"][q]),
            "last": int(prof["last"][q]),
            "segments": len(segs),
            "live": int(sum(e - s + 1 for s, e in segs)),
            "resets": int(prof["nres"][q]),
            "cond_resets": int(prof["ncond_res"][q]),
        })

    anc_detail = sorted(
        (row for row in qubit_table if row["role"] == "anc"),
        key=lambda r: -r["live"],
    )

    # per-qubit segment containing the global peak instant, and per-ancilla segment lists
    seg_by_q_n: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for s, e, n, q in zip(
        prof["seg_s"].tolist(), prof["seg_e"].tolist(), prof["seg_n"].tolist(), prof["seg_q"].tolist()
    ):
        seg_by_q_n[q].append((s, e, n))
    for q in seg_by_q_n:
        seg_by_q_n[q].sort()

    def seg_at(q: int, t: int):
        for s, e, n in seg_by_q_n.get(q, []):
            if s <= t <= e:
                return [s, e, n]
        return None

    peak_seg_profile = [
        {"q": q, "role": reg_role.get(q, "anc"), "peak_segment": seg_at(q, tpk)} for q in range(nq)
    ]
    anc_segments = {str(q): [list(x) for x in seg_by_q_n.get(q, [])] for q in anc}
    hold_stats = {
        "anc_segments_n_le_2": int(sum(1 for v in anc_segments.values() for x in v if x[2] <= 2)),
        "anc_segments_n_le_4": int(sum(1 for v in anc_segments.values() for x in v if x[2] <= 4)),
        "anc_segment_total": int(sum(len(v) for v in anc_segments.values())),
        "anc_longest_hold": max(
            ([x[1] - x[0] + 1 for v in anc_segments.values() for x in v if x[2] <= 2] or [0])
        ),
        "anc_hold_wires_at_peak": sum(
            1 for x in peak_seg_profile if x["role"] == "anc" and x["peak_segment"] and x["peak_segment"][2] <= 2
        ),
    }

    summary = {
        "base_sha256": kmb_sha,
        "num_qubits": nq,
        "num_bits": int(circuit.num_bits),
        "num_registers": int(circuit.num_registers),
        "num_ops": int(len(circuit)),
        "parsed_ops": total_ops,
        "reaction_depth": int(circuit.reaction_depth()),
        "static_toffoli_like": int(static_stats.num_toffoli_like),
        "op_hist": prof["hist"],
        "register_count": len(prof["reg_name"]),
        "s_qubits": len(s_qubits),
        "e_registers_with_bits": len(e_regs),
        "e_register_bit_total": int(sum(len(v) for v in e_regs.values())),
        "e_register_names_sample": sorted(e_names)[:8],
        "s_register_map": s_reg_map,
        "ancilla_qubits": len(anc),
        "ancilla_ids": anc,
        "dead_qubits": dead,
        "dead_ancillas": dead_anc,
        "peak_total_segment": all_sweep["peak"],
        "peak_syndrome_segment": s_sweep["peak"],
        "peak_ancilla_segment": a_sweep["peak"],
        "peak_total_naive_firstlast": naive_sweep["peak"],
        "peak_op_total": all_sweep["peak_op"],
        "peak_composition_s": n_s_live_peak,
        "peak_composition_anc": n_anc_live_peak,
        "live_curve_sampled": curve,
        "greedy_colors_all": n_colors,
        "greedy_colors_ancilla": n_anc_colors,
        "live_at_global_peak": len(live_at_peak),
        "live_at_global_peak_roles": dict(role_counter),
        "anc_first_touch_range": [min(prof["first"][q] for q in anc), max(prof["first"][q] for q in anc)] if anc else [],
        "anc_last_touch_range": [min(prof["last"][q] for q in anc), max(prof["last"][q] for q in anc)] if anc else [],
        "s_first_touch_range": [min(prof["first"][q] for q in s_qubits), max(prof["first"][q] for q in s_qubits)] if s_qubits else [],
        "s_last_touch_range": [min(prof["last"][q] for q in s_qubits), max(prof["last"][q] for q in s_qubits)] if s_qubits else [],
        "mandatory_s_ids": 70 * 12,
        "q_lower_bound": max(all_sweep["peak"], 70 * 12),
        "hold_stats": hold_stats,
        "window": WINDOW,
        "window_peak_total": all_sweep["window_peak"],
        "window_peak_syndrome": s_sweep["window_peak"],
        "window_peak_ancilla": a_sweep["window_peak"],
        "single_segment_s_qubits": sum(1 for q in s_qubits if len(seg_by_q.get(q, [])) == 1),
        "s_qubits_with_gaps": sum(1 for q in s_qubits if len(seg_by_q.get(q, [])) > 1),
        "ancillas_with_gaps": sum(1 for q in anc if len(seg_by_q.get(q, [])) > 1),
        "ancilla_segments_total": int(sum(len(seg_by_q.get(q, [])) for q in anc)),
        "kmx_bytes": kmx_path.stat().st_size,
        "binary_probe": probe_binary(kmb_path, Counter(prof["op_bytes"])),
        "verifier_limits": {
            "n_m_constraint": "2 <= n < m <= 2^degree - 1 (problem spec, not circuit)",
            "register_rule": "registers must be exactly S0..S(n-1) and E0..E(m-1), width=degree, pairwise disjoint",
            "ancilla_rule": "every qubit id not in an S register is checked to be |0> at the end",
            "max_workers_ram": "~6 GB/worker for the reference decoder",
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    (WORK / "summary.json").write_text(json.dumps(summary, indent=2))
    (WORK / "qubit_table.json").write_text(json.dumps(qubit_table, indent=0))
    (WORK / "ancilla_detail.json").write_text(json.dumps(anc_detail, indent=1))
    (WORK / "ancilla_segments.json").write_text(json.dumps(anc_segments, indent=0))
    (WORK / "peak_segments.json").write_text(json.dumps(peak_seg_profile, indent=0))
    (WORK / "gen_sources.json").write_text(json.dumps(scan_generator_sources(), indent=1))

    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE", json.dumps({
        "peak_total": all_sweep["peak"],
        "peak_S": s_sweep["peak"],
        "peak_anc": a_sweep["peak"],
        "peak_comp_s": n_s_live_peak,
        "peak_comp_anc": n_anc_live_peak,
        "colors_all": n_colors,
        "colors_anc": n_anc_colors,
        "dead_anc": len(dead_anc),
        "elapsed": summary["elapsed_seconds"],
    }), flush=True)


if __name__ == "__main__":
    main()

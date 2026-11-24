"""890Q artifact vs 900Q `4b572141`: structure, dynamic T, per-stage / positional T attribution.

The 890Q member is expected in the OUTPUT of the two public notebooks
`leotang09/vqcc-t7421-eligible` and `rithvikredrouthu/shut-up-and-calculate-vqcc-32-86114`
(`submission.zip` -> `dqi.kmb`, SHA prefixes `5291b30cf5a5` / `175a61e31f5a`).

Everything is measured with one shared streaming parser + the official verifier machinery:
  * structure (Q / bits / registers / ops / static Toffoli / depth) and register-contract check,
  * 1,024-shot dynamic mean Toffoli with fixed external seeds (identical for both circuits),
  * per-stage static paid + CCX/CCZ/CSWAP split (INFO_TAG stages when present, else 2.5 M-op windows),
  * gap-50 paid-block shape census and the multiset difference against the 900Q,
  * paid density per relative tape position (tag-free fallback), so a gap can still be located when
    the 890Q carries no stage tags.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import lzma
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

WORK = Path("/kaggle/working")
TMP = Path("/tmp/c890")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km  # noqa: E402
from dqi import verify_submission_dqi as vdqi  # noqa: E402

PAID = frozenset(("CCX", "CCZ", "CSWAP", "CCX_CARRY"))
GAP = 50
WINDOW = 2_500_000
TARGET_SHA_PREFIXES = ("5291b30cf5a5", "175a61e31f5a")
NOTEBOOK_TOKENS = ("vqcc-t7421-eligible", "shut-up-and-calculate-vqcc-32-86114")

STAGES_900 = [
    ("01_lambda_selector", 19_845_490), ("02_classical_decoder_entry", 138_583),
    ("03_quantum_decoder_to_field_1", 12_419_616), ("04_field_1", 52_915),
    ("05_field_1_to_field_2", 831_418), ("06_field_2", 69_814),
    ("07_field_2_to_root_1330_phase", 9_093_322), ("08_lambda_phase", 73),
    ("09_root_1330_phase_to_field_3", 4_431_050), ("10_field_3", 19_925),
    ("11_field_3_to_field_4", 3_053_935), ("12_field_4", 21_410),
    ("13_decoder_return", 19_804_589), ("14_restore_gauges", 48),
]


def sha_of(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def inventory_notebooks() -> list[dict]:
    rows = []
    for p in sorted(input_root.rglob("*.zip")):
        tok = [t for t in NOTEBOOK_TOKENS if t in p.as_posix()]
        rows.append({"path": str(p), "size": p.stat().st_size, "notebook": tok[0] if tok else None})
    return rows


def extract_dqi_members(zips: list[dict]) -> list[dict]:
    out = []
    for row in zips:
        p = Path(row["path"])
        try:
            with zipfile.ZipFile(p) as zf:
                members = [(m, zf.getinfo(m).file_size) for m in zf.namelist()
                           if m.lower().endswith(".kmb") and "dqi" in m.lower()]
                print(f"  {row['notebook'] or '?'} {p.name}: {len(zf.namelist())} members, "
                      f"dqi kmb={members}", flush=True)
                for m, _sz in members:
                    dst = TMP / f"{(row['notebook'] or 'other')[:28]}__{Path(m).name}"
                    with zf.open(m) as s, dst.open("wb") as d:
                        shutil.copyfileobj(s, d, length=1 << 20)
                    out.append({"label": f"{row['notebook'] or p.name}!{m}", "path": dst,
                                "sha": sha_prefix(dst)})
        except zipfile.BadZipFile:
            print("  bad zip:", p, flush=True)
    return out


def fetch_900() -> Path:
    z = next(p for p in input_root.rglob("submission.zip") if "quantum-ai-32-85306-ready" in p.as_posix())
    out = TMP / "q900.kmb"
    with zipfile.ZipFile(z) as zf:
        m = next(n for n in zf.namelist() if n.endswith("dqi.kmb"))
        with zf.open(m) as s, out.open("wb") as d:
            shutil.copyfileobj(s, d, length=1 << 20)
    return out


def profile(kmx_path: Path, stage_ranges) -> dict:
    hist: Counter = Counter()
    stage_ops: Counter = Counter()
    stage_paid: Counter = Counter()
    stage_kind: dict[str, Counter] = defaultdict(Counter)
    blocks: dict[str, Counter] = defaultdict(Counter)
    win_paid: Counter = Counter()
    win_ops: Counter = Counter()
    deep: Counter = Counter()
    stack: list[str] = []
    cur = None
    op_idx = 0
    paid_total = 0
    last_paid_op = -10**9
    bounds, b_i = [], 0
    if stage_ranges:
        acc = 0
        for _n, cnt in stage_ranges:
            acc += cnt
            bounds.append(acc)
    t0 = time.time()
    with kmx_path.open("r", encoding="utf-8", errors="replace") as f:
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
            op = l.split(" ", 1)[0]
            if op in ("PUSH_CONDITION", "POP_CONDITION"):
                hist[op] += 1
                op_idx += 1
                continue
            if stack:
                stage = stack[0]
                if len(stack) > 1:
                    deep["/".join(stack)] += 1
            elif stage_ranges:
                while b_i < len(bounds) - 1 and op_idx >= bounds[b_i]:
                    b_i += 1
                stage = stage_ranges[b_i][0]
            else:
                stage = "no_tag"
            hist[op] += 1
            stage_ops[stage] += 1
            win_ops[op_idx // WINDOW] += 1
            if op in PAID:
                paid_total += 1
                stage_paid[stage] += 1
                stage_kind[stage][op] += 1
                win_paid[op_idx // WINDOW] += 1
                if cur is None or stage != cur["stage"] or op_idx - last_paid_op > GAP:
                    if cur is not None:
                        blocks[cur["stage"]][tuple(cur["shape"])] += 1
                    cur = {"stage": stage, "shape": [0, 0, 0, 0]}
                cur["shape"][{"CCX": 0, "CCZ": 1, "CSWAP": 2}.get(op, 3)] += 1
                last_paid_op = op_idx
            op_idx += 1
    if cur is not None:
        blocks[cur["stage"]][tuple(cur["shape"])] += 1

    nwin = op_idx // WINDOW + 1
    # 20 relative-position buckets (paid density independent of tape length)
    rel = defaultdict(int)
    for w, cnt in win_paid.items():
        rel[min(19, int(20 * w / max(1, nwin)))] += cnt
    rel_ops = defaultdict(int)
    for w, cnt in win_ops.items():
        rel_ops[min(19, int(20 * w / max(1, nwin)))] += cnt

    print(f"  parsed {op_idx:,} ops, {paid_total:,} paid in {time.time()-t0:.0f}s", flush=True)
    return {
        "ops": op_idx,
        "paid_total": paid_total,
        "op_hist": dict(hist),
        "stage_ops": dict(stage_ops),
        "stage_paid": dict(stage_paid),
        "stage_kind": {k: dict(v) for k, v in stage_kind.items()},
        "blocks": {k: {f"{s[0]}-{s[1]}-{s[2]}-{s[3]}": v for s, v in c.most_common(300)} for k, c in blocks.items()},
        "window_paid": {str(k): v for k, v in sorted(win_paid.items())},
        "rel20_paid": {str(k): rel.get(k, 0) for k in range(20)},
        "rel20_ops": {str(k): rel_ops.get(k, 0) for k in range(20)},
        "deep_tag_paths_top": deep.most_common(30),
    }


def dynamic_mean_t(circuit: km.Circuit, batches: int = 4, batch_size: int = 256) -> dict:
    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=batches * batch_size)
    synd, mbuc, anc = vdqi.validate_registers(circuit, spec)
    synd_a, mbuc_a = km.array(synd), km.array(mbuc)
    w = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    seeds = np.random.SeedSequence(0x5170_2026, pool_size=8).generate_state(
        8 * batches, dtype=np.uint64
    ).reshape(-1, 2, 4)
    tot = val = ph = 0
    per_batch = []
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
        junk = (sim.read_across_shots(anc) if len(anc) else np.zeros((0, batch_size), dtype=bool))
        ve = diff.any(axis=0) | junk.any(axis=0)
        val += int(ve.sum())
        ph += int(((pf ^ phases) & ~ve).sum())
        n = int(sim.operation_statistics().num_toffoli_like)
        per_batch.append(n)
        tot += n
    return {"shots": batches * batch_size, "mean_toffoli": tot / (batches * batch_size),
            "value_errors": val, "phase_errors": ph, "per_batch": per_batch,
            "syndrome_qubits": len(synd), "ancilla_qubits": len(anc)}


def run(label: str, kmb: Path, stage_ranges) -> dict:
    t0 = time.time()
    c = km.Circuit.from_file(str(kmb), format="kmb")
    st = c.operation_statistics()
    base = {
        "label": label, "kmb_sha256": sha_of(kmb), "bytes": kmb.stat().st_size,
        "num_qubits": int(c.num_qubits), "num_bits": int(c.num_bits),
        "num_registers": int(c.num_registers), "num_ops": int(len(c)),
        "static_toffoli_like": int(st.num_toffoli_like), "reaction_depth": int(c.reaction_depth()),
        "op_hist_stats": dict(st),
    }
    print(f"{label}: Q={base['num_qubits']} B={base['num_bits']} ops={base['num_ops']:,} "
          f"T={base['static_toffoli_like']:,} depth={base['reaction_depth']:,} sha={base['kmb_sha256'][:12]}", flush=True)
    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=256)
    vdqi.validate_registers(c, spec)
    base["validate_registers"] = "OK"
    base["dynamic_1024"] = dynamic_mean_t(c)
    print("  dynamic:", json.dumps({k: v for k, v in base["dynamic_1024"].items() if k != "per_batch"}), flush=True)
    kmx = TMP / f"{label}.kmx"
    c.to_file(str(kmx), format="kmx")
    base["kmx_bytes"] = kmx.stat().st_size
    del c
    base["profile"] = profile(kmx, stage_ranges)
    kmx.unlink(missing_ok=True)
    base["elapsed"] = round(time.time() - t0, 1)
    return base


def main() -> None:
    t0 = time.time()
    zips = inventory_notebooks()
    for z in zips:
        print("zip:", z["notebook"], z["path"], f"{z['size']/1e6:.1f}MB", flush=True)
    cands = extract_dqi_members(zips)
    for cand in cands:
        print("candidate:", cand["label"], cand["sha"][:16], flush=True)

    out = {"notebook_zips": zips, "candidates": [{"label": c["label"], "sha": c["sha"]} for c in cands]}
    q890 = [c for c in cands if c["sha"].startswith(TARGET_SHA_PREFIXES)]
    if not q890:
        # fall back: any candidate whose circuit has 890 qubits
        for cand in cands:
            try:
                cc = km.Circuit.from_file(str(cand["path"]), format="kmb")
                if int(cc.num_qubits) == 890:
                    q890 = [cand]
                    del cc
                    break
                del cc
            except Exception as exc:  # noqa: BLE001
                print("load fail", cand["label"], exc, flush=True)
    if not q890:
        out["status"] = "NO_890Q_FOUND"
        (WORK / "compare890.json").write_text(json.dumps(out, indent=1))
        print("NO 890Q CANDIDATE FOUND", json.dumps(out["candidates"]), flush=True)
        shutil.rmtree(TMP, ignore_errors=True)
        return

    out["status"] = "OK"
    out["q900"] = run("q900", fetch_900(), STAGES_900)
    pick = q890[0]
    out["q890_label"] = pick["label"]
    out["q890"] = run("q890", pick["path"], None)

    a, b = out["q900"]["profile"], out["q890"]["profile"]
    M900 = out["q900"]["dynamic_1024"]["mean_toffoli"]
    M890 = out["q890"]["dynamic_1024"]["mean_toffoli"]
    st900, st890 = a["stage_paid"], b["stage_paid"]

    ca, cb = Counter(), Counter()
    for s in a["blocks"].values():
        ca.update(s)
    for s in b["blocks"].values():
        cb.update(s)
    diff = []
    for shape in set(ca) | set(cb):
        per = sum(int(x) for x in shape.split("-"))
        n = cb[shape] - ca[shape]
        if n:
            diff.append({"shape": shape, "count_900": ca[shape], "count_890": cb[shape],
                         "delta_blocks": n, "paid_per_block": per, "delta_paid": n * per})
    diff.sort(key=lambda r: -abs(r["delta_paid"]))
    pos = sum(d["delta_paid"] for d in diff if d["delta_paid"] > 0)
    neg = sum(d["delta_paid"] for d in diff if d["delta_paid"] < 0)

    be890 = M900 * (900 / out["q890"]["num_qubits"]) ** 2
    out["delta"] = {
        "q_900": out["q900"]["num_qubits"], "q_890": out["q890"]["num_qubits"],
        "work_wires_900": out["q900"]["num_qubits"] - 840,
        "work_wires_890": out["q890"]["num_qubits"] - 840,
        "meanT_900": M900, "meanT_890": M890, "delta_meanT": M890 - M900,
        "staticT_900": out["q900"]["static_toffoli_like"],
        "staticT_890": out["q890"]["static_toffoli_like"],
        "delta_staticT": out["q890"]["static_toffoli_like"] - out["q900"]["static_toffoli_like"],
        "stage_paid_900": st900, "stage_paid_890": st890,
        "stage_ops_900": a["stage_ops"], "stage_ops_890": b["stage_ops"],
        "stage_kind_890": b["stage_kind"],
        "rel20_paid_900": a["rel20_paid"], "rel20_paid_890": b["rel20_paid"],
        "rel20_ops_900": a["rel20_ops"], "rel20_ops_890": b["rel20_ops"],
        "shape_diff_890_minus_900": diff[:60],
        "n_shapes_differ": len(diff), "positive_side": pos, "negative_side": neg,
        "breakeven_meanT_at_q890": be890,
        "excess_over_breakeven": M890 - be890,
        "cost_900_at_R1.19126": 1.19126 * out["q900"]["num_qubits"] ** 2 * M900,
        "cost_890_at_R1.19126": 1.19126 * out["q890"]["num_qubits"] ** 2 * M890,
        "cost_890_if_T_equals_900": 1.19126 * out["q890"]["num_qubits"] ** 2 * M900,
    }
    print("DELTA", json.dumps({k: v for k, v in out["delta"].items() if not isinstance(v, dict)}), flush=True)
    (WORK / "compare890.json").write_text(json.dumps(out, indent=1))
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE", json.dumps({"status": out["status"], "q890": out["q890"]["num_qubits"],
                              "meanT_890": M890, "elapsed": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()

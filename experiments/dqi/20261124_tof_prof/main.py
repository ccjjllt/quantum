"""Stage and motif profiler for baseline dqi.kmb (6f78ecdd) on Kaggle CPU."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

import numpy as np

WORK = Path("/kaggle/working")
TMP = Path("/tmp/dqi_prof")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km
from dqi import verify_submission_dqi as vdqi

EXPECTED_ZIP_SHA = "cd1e720be3b26f77790aaa95b28a21777126d0494503c52aaf8779e6d27f51e6"
PAID_OPS = ("CCX", "CCZ", "CSWAP", "CCX_CARRY")
SKIP_PREFIX = ("APPEND", "REGISTER", "INFO_TAG", "SEMANTIC", "ANNOTATION")


def inventory_inputs() -> dict:
    inv = {}
    ref_dir = WORK / "ref_sources"
    ref_dir.mkdir(parents=True, exist_ok=True)
    copied_bytes = 0
    for top in sorted(input_root.iterdir()):
        files = []
        for p in sorted(top.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(top))
                sz = p.stat().st_size
                files.append({"path": rel, "size": sz})
                if any(tok in top.name for tok in ("reproducible", "eligible", "dqi", "qcc-repro")):
                    if sz <= 200_000 and p.suffix in (".py", ".md", ".txt", ".json", ".sh", ".ipynb"):
                        if copied_bytes + sz <= 4_000_000:
                            dst = ref_dir / top.name / rel
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(p, dst)
                            copied_bytes += sz
        inv[top.name] = {"count": len(files), "files": files[:300]}
    (WORK / "input_inventory.json").write_text(json.dumps(inv, indent=2))
    return inv


def extract_dqi_kmb() -> tuple[Path, str]:
    zip_path = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
    with zip_path.open("rb") as f:
        zip_sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert zip_sha == EXPECTED_ZIP_SHA, f"zip sha mismatch: {zip_sha}"

    kmb_path = TMP / "dqi.kmb"
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        print("zip members:", names, flush=True)
        member = next(n for n in names if n.endswith("dqi.kmb"))
        with zf.open(member) as src, kmb_path.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
    with kmb_path.open("rb") as f:
        kmb_sha = hashlib.file_digest(f, "sha256").hexdigest()
    print(f"extracted {kmb_path} size={kmb_path.stat().st_size} sha256={kmb_sha}", flush=True)
    return kmb_path, kmb_sha


def q_indices(parts: list[str]) -> list[int]:
    out = []
    for tok in parts[1:]:
        if tok.startswith("q") and tok[1:].isdigit():
            out.append(int(tok[1:]))
    return out


def analyze_and_split_kmx(kmx_path: Path) -> dict:
    stages_dir = TMP / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)

    stack: list[str] = []
    cond_depth = 0
    stage_stats: dict[str, dict] = {}
    stage_order: list[str] = []
    tag_tree: Counter = Counter()
    tag_paid: dict[str, Counter] = defaultdict(Counter)
    tag_cond_paid: dict[str, Counter] = defaultdict(Counter)

    # Gap-based block shapes per stage (gap = 50 non-paid ops)
    block_shapes: dict[str, Counter] = defaultdict(Counter)
    cur_block: dict | None = None

    # Pattern checks
    unread_ccx_hmr = 0
    recent_window: deque[str] = deque(maxlen=61)
    cswap_hmr_hits: Counter = Counter()
    sandwich_hits: Counter = Counter()
    pending_csw: list[dict] = []
    pending_ccx: list[dict] = []

    # Chunk splitting for dynamic simulation (split at top-level stage boundaries when cond_depth == 0)
    chunks: list[dict] = []
    cur_chunk_idx = 0
    cur_stage_name = "header"
    cur_chunk_path = stages_dir / f"chunk_{cur_chunk_idx:03d}_{cur_stage_name}.kmx"
    cur_chunk_file = cur_chunk_path.open("w", encoding="utf-8")
    cur_chunk_ops = 0

    def switch_chunk(new_stage: str, lineno: int) -> None:
        nonlocal cur_chunk_idx, cur_stage_name, cur_chunk_path, cur_chunk_file, cur_chunk_ops
        if new_stage == cur_stage_name:
            return
        if cond_depth != 0:
            print(f"WARN: stage boundary {cur_stage_name}->{new_stage} at line {lineno} has cond_depth={cond_depth}", flush=True)
            return
        cur_chunk_file.close()
        chunks.append({
            "idx": cur_chunk_idx,
            "stage": cur_stage_name,
            "path": str(cur_chunk_path),
            "ops": cur_chunk_ops,
        })
        cur_chunk_idx += 1
        cur_stage_name = new_stage
        safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in new_stage)[:40]
        cur_chunk_path = stages_dir / f"chunk_{cur_chunk_idx:03d}_{safe}.kmx"
        cur_chunk_file = cur_chunk_path.open("w", encoding="utf-8")
        cur_chunk_ops = 0

    def ensure_stage(name: str) -> dict:
        if name not in stage_stats:
            stage_order.append(name)
            stage_stats[name] = {
                "ops": 0,
                "paid": 0,
                "cond_ops": 0,
                "cond_paid": 0,
                "uncond_paid": 0,
                "op_counts": Counter(),
                "cond_op_counts": Counter(),
                "qubits_touched_min": 10**9,
                "qubits_touched_max": -1,
                "ancilla_touches": 0,
                "ccx_target_s": 0,
                "ccx_target_anc": 0,
                "cswap_ctrl_s": 0,
                "cswap_ctrl_anc": 0,
                "max_cond_depth": 0,
                "first_line": None,
                "last_line": None,
            }
        return stage_stats[name]

    samples: list[str] = []
    stage_sampled: set[str] = set()
    stage_sample_lines: dict[str, list[str]] = defaultdict(list)

    lineno = 0
    total_ops = 0
    info_tag_seen = 0
    semantic_seen = 0

    with kmx_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            lineno += 1
            l = raw.rstrip("\r\n")
            if lineno <= 80:
                samples.append(f"L{lineno}: {l}")

            if l.startswith("INFO_TAG "):
                info_tag_seen += 1
                try:
                    tag = l.strip().split('"', 2)[1]
                except IndexError:
                    tag = l
                if tag.startswith("@enter:"):
                    name = tag[7:]
                    stack.append(name)
                    tag_tree["/".join(stack)] += 1
                    if len(stack) == 1:
                        switch_chunk(name, lineno)
                elif tag.startswith("@exit:") and stack:
                    stack.pop()
                    if not stack:
                        switch_chunk("between_stages", lineno)
                recent_window.append(l)
                continue

            if l.startswith("SEMANTIC"):
                semantic_seen += 1
                if len(samples) < 200:
                    samples.append(f"L{lineno}: {l}")
                continue

            if not l or l.startswith(SKIP_PREFIX):
                continue

            stage = stack[0] if stack else "no_tag"
            if not stack and cur_stage_name != "no_tag" and cur_stage_name != "between_stages" and cond_depth == 0:
                pass
            st = ensure_stage(stage)
            if st["first_line"] is None:
                st["first_line"] = lineno
            st["last_line"] = lineno

            if len(stage_sample_lines[stage]) < 25:
                stage_sample_lines[stage].append(f"L{lineno}: {l}")

            # Write op to current stage chunk
            cur_chunk_file.write(l + "\n")
            cur_chunk_ops += 1
            total_ops += 1

            parts = l.split()
            op = parts[0]
            if op == "PUSH_CONDITION":
                cond_depth += 1
                if cond_depth > st["max_cond_depth"]:
                    st["max_cond_depth"] = cond_depth
            elif op == "POP_CONDITION":
                cond_depth = max(0, cond_depth - 1)

            is_cond = cond_depth > 0 or (" if " in l)
            st["ops"] += 1
            st["op_counts"][op] += 1
            if is_cond:
                st["cond_ops"] += 1
                st["cond_op_counts"][op] += 1

            qs = q_indices(parts)
            for qi in qs:
                if qi < st["qubits_touched_min"]:
                    st["qubits_touched_min"] = qi
                if qi > st["qubits_touched_max"]:
                    st["qubits_touched_max"] = qi
                if qi >= 840:
                    st["ancilla_touches"] += 1

            is_paid = op in PAID_OPS
            if is_paid:
                st["paid"] += 1
                if is_cond:
                    st["cond_paid"] += 1
                else:
                    st["uncond_paid"] += 1
                full_tag = "/".join(stack) if stack else "no_tag"
                tag_paid[full_tag][op] += 1
                if is_cond:
                    tag_cond_paid[full_tag][op] += 1

                if op == "CCX" and len(qs) >= 3:
                    if qs[2] < 840:
                        st["ccx_target_s"] += 1
                    else:
                        st["ccx_target_anc"] += 1
                elif op == "CSWAP" and len(qs) >= 3:
                    if qs[0] < 840:
                        st["cswap_ctrl_s"] += 1
                    else:
                        st["cswap_ctrl_anc"] += 1

                if cur_block is not None and (cur_block["stage"] != stage or total_ops - cur_block["last_paid_op"] > 50):
                    sig = (cur_block["CCX"], cur_block["CSWAP"], cur_block["CCZ"], cur_block["CCX_CARRY"])
                    block_shapes[cur_block["stage"]][sig] += 1
                    cur_block = None
                if cur_block is None:
                    cur_block = {"stage": stage, "CCX": 0, "CSWAP": 0, "CCZ": 0, "CCX_CARRY": 0, "last_paid_op": total_ops}
                cur_block[op] += 1
                cur_block["last_paid_op"] = total_ops

            # Pattern checks (unread CCX before HMR)
            if op in ("HMR", "R") and len(parts) > 1:
                qt = parts[1]
                for past in reversed(list(recent_window)[-60:]):
                    p2 = past.split()
                    if not p2 or p2[0] in ("PUSH_CONDITION", "POP_CONDITION"):
                        continue
                    if qt not in p2:
                        continue
                    if p2[0] == "CCX" and len(p2) > 3 and p2[3] == qt and (" if " not in past):
                        unread_ccx_hmr += 1
                    break

            # CSWAP-HMR-HMR pattern
            qset = set(tok for tok in parts[1:] if tok.startswith("q") and tok[1:].isdigit())
            still_sw = []
            for p in pending_csw:
                if total_ops - p["opidx"] > 80:
                    continue
                if p["x"] in qset or p["y"] in qset:
                    if op == "HMR" and len(parts) > 1:
                        if parts[1] == p["x"]:
                            p["hx"] = True
                        if parts[1] == p["y"]:
                            p["hy"] = True
                    else:
                        if not (p["hx"] and p["hy"]):
                            p["dead"] = True
                if p["hx"] and p["hy"] and not p.get("dead"):
                    cswap_hmr_hits[p["stage"]] += 1
                    continue
                if not p.get("dead"):
                    still_sw.append(p)
            pending_csw = still_sw
            if op == "CSWAP" and len(parts) >= 4 and len(pending_csw) < 2000:
                pending_csw.append({"stage": stage, "opidx": total_ops, "x": parts[2], "y": parts[3], "hx": False, "hy": False})

            # CCX-CZ-CCX sandwich
            still_cx = []
            for p in pending_ccx:
                if total_ops - p["opidx"] > 15:
                    continue
                if p["t"] in qset:
                    if op == "CZ" and len(parts) >= 3 and p["t"] in (parts[1], parts[2]):
                        if p["cz"]:
                            p["dead"] = True
                        else:
                            p["cz"] = True
                    elif op == "CCX" and len(parts) >= 4:
                        if parts[3] == p["t"] and {parts[1], parts[2]} == {p["a"], p["b"]} and p["cz"]:
                            sandwich_hits[p["stage"]] += 1
                            p["dead"] = True
                        else:
                            p["dead"] = True
                    else:
                        p["dead"] = True
                if not p.get("dead"):
                    still_cx.append(p)
            pending_ccx = still_cx
            if op == "CCX" and len(parts) >= 4 and len(pending_ccx) < 2000:
                pending_ccx.append({"stage": stage, "opidx": total_ops, "a": parts[1], "b": parts[2], "t": parts[3], "cz": False})

            recent_window.append(l)

    if cur_block is not None:
        sig = (cur_block["CCX"], cur_block["CSWAP"], cur_block["CCZ"], cur_block["CCX_CARRY"])
        block_shapes[cur_block["stage"]][sig] += 1

    cur_chunk_file.close()
    chunks.append({
        "idx": cur_chunk_idx,
        "stage": cur_stage_name,
        "path": str(cur_chunk_path),
        "ops": cur_chunk_ops,
    })
    chunks = [c for c in chunks if c["ops"] > 0]

    with (WORK / "kmx_samples.txt").open("w", encoding="utf-8") as sf:
        sf.write("=== HEADER / FIRST 80 LINES ===\n")
        sf.write("\n".join(samples) + "\n\n")
        for st_name in stage_order:
            sf.write(f"=== STAGE {st_name} ===\n")
            sf.write("\n".join(stage_sample_lines[st_name]) + "\n\n")

    # Serialize block shapes top-15 per stage
    shapes_out = {}
    for st_name, cnt in block_shapes.items():
        top = []
        for sig, n in cnt.most_common(20):
            tot = sum(sig)
            top.append({"CCX": sig[0], "CSWAP": sig[1], "CCZ": sig[2], "CARRY": sig[3], "paid_each": tot, "count": n, "paid_total": tot * n})
        shapes_out[st_name] = top

    stages_serializable = {}
    for st_name in stage_order:
        s = stage_stats[st_name]
        stages_serializable[st_name] = {
            **{k: v for k, v in s.items() if k not in ("op_counts", "cond_op_counts")},
            "op_counts": dict(s["op_counts"]),
            "cond_op_counts": dict(s["cond_op_counts"]),
        }

    tag_top = []
    for tname, cnt in sorted(tag_paid.items(), key=lambda kv: -sum(kv[1].values()))[:60]:
        tag_top.append({
            "tag": tname,
            "instances": tag_tree.get(tname, 0),
            "paid_total": sum(cnt.values()),
            "paid": dict(cnt),
            "cond_paid": dict(tag_cond_paid.get(tname, {})),
        })

    return {
        "total_lines": lineno,
        "total_ops": total_ops,
        "info_tag_seen": info_tag_seen,
        "semantic_seen": semantic_seen,
        "final_cond_depth": cond_depth,
        "stage_order": stage_order,
        "stages": stages_serializable,
        "top_tags": tag_top,
        "block_shapes_gap50": shapes_out,
        "patterns": {
            "unread_ccx_before_hmr": unread_ccx_hmr,
            "cswap_hmr_hmr": dict(cswap_hmr_hits),
            "ccx_cz_ccx_sandwich": dict(sandwich_hits),
        },
        "chunks": chunks,
    }


def dynamic_stage_profile(full_circuit: km.Circuit, kmb_sha: str, chunks: list[dict], num_batches: int = 4, batch_size: int = 256) -> dict:
    t0 = time.time()
    stage_circuits = []
    for ch in chunks:
        sc = km.Circuit.from_file(ch["path"], format="kmx")
        stage_circuits.append((ch["idx"], ch["stage"], ch["ops"], sc))
    print(f"loaded {len(stage_circuits)} stage chunks in {time.time() - t0:.2f}s", flush=True)

    spec = vdqi.ProblemSpecDQI.benchmark_instance(num_shots=num_batches * batch_size)
    syndrome_qubits, mbuc_bits, ancilla_qubits = vdqi.validate_registers(full_circuit, spec)
    syndrome_array = km.array(syndrome_qubits)
    mbuc_array = km.array(mbuc_bits)
    weight_probs = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    base_seed = vdqi._initial_seed(kmb_sha, "")
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * num_batches, dtype=np.uint64).reshape(-1, 2, 4)

    per_chunk_toffoli = [0] * len(stage_circuits)
    per_chunk_ops: list[Counter] = [Counter() for _ in stage_circuits]
    total_val_err = 0
    total_phase_err = 0
    total_toff = 0

    t_sim = time.time()
    for b_idx in range(num_batches):
        tb = time.time()
        rng_seed = int.from_bytes(seeds[b_idx, 0], "little")
        sim_seed = int.from_bytes(seeds[b_idx, 1], "little")
        rng = np.random.default_rng(rng_seed)
        syndromes, mbuc, phases = vdqi.sample_shots(spec, tables, rng, batch_size, weight_probs)

        sim = km.Simulator(batch_size=batch_size, debug_print=False, counting_operations=True, seed=sim_seed)
        sim.use_same_registers_as(full_circuit)
        input_syndromes = vdqi.to_bits(syndromes, spec.degree)
        sim.write_across_shots(syndrome_array, input_syndromes)
        sim.write_across_shots(mbuc_array, vdqi.to_bits(mbuc, spec.degree))

        batch_toff = 0
        for ci, (_, st_name, _, sc) in enumerate(stage_circuits):
            sim.clear_operation_statistics()
            sim.do(sc)
            st = sim.operation_statistics()
            nt = int(st.num_toffoli_like)
            per_chunk_toffoli[ci] += nt
            per_chunk_ops[ci].update(dict(st))
            batch_toff += nt

        phase_flipped = sim.read_phase_flipped_across_shots()
        reg_diff = sim.read_across_shots(syndrome_array) ^ input_syndromes
        junk = sim.read_across_shots(ancilla_qubits) if len(ancilla_qubits) else np.zeros((0, batch_size), dtype=bool)
        val_err = reg_diff.any(axis=0) | junk.any(axis=0)
        phase_err = (phase_flipped ^ phases) & ~val_err
        total_val_err += int(val_err.sum())
        total_phase_err += int(phase_err.sum())
        total_toff += batch_toff
        print(f"batch {b_idx+1}/{num_batches}: {time.time()-tb:.2f}s mean_T={batch_toff/batch_size:.3f} val_err={int(val_err.sum())} phase_err={int(phase_err.sum())}", flush=True)

    num_shots = num_batches * batch_size
    by_stage: dict[str, dict] = {}
    for ci, (idx, st_name, ops, sc) in enumerate(stage_circuits):
        entry = by_stage.setdefault(st_name, {"mean_toffoli": 0.0, "static_toffoli": 0, "chunks": 0, "mean_ops": Counter()})
        entry["mean_toffoli"] += per_chunk_toffoli[ci] / num_shots
        entry["static_toffoli"] += int(sc.operation_statistics().num_toffoli_like)
        entry["chunks"] += 1
        for k, v in per_chunk_ops[ci].items():
            entry["mean_ops"][k] += v / num_shots

    for v in by_stage.values():
        v["mean_ops"] = {k: round(val, 4) for k, val in v["mean_ops"].items()}

    return {
        "num_shots": num_shots,
        "sim_seconds": round(time.time() - t_sim, 2),
        "mean_toffoli_total": total_toff / num_shots,
        "value_errors": total_val_err,
        "phase_errors": total_phase_err,
        "by_stage": by_stage,
    }


def main() -> None:
    t0 = time.time()
    inv = inventory_inputs()
    print("inventory keys:", {k: v["count"] for k, v in inv.items()}, flush=True)

    kmb_path, kmb_sha = extract_dqi_kmb()
    with kmb_path.open("rb") as f:
        header_hex = f.read(256).hex()

    t_load = time.time()
    circuit = km.Circuit.from_file(str(kmb_path), format="kmb")
    print(f"loaded circuit in {time.time()-t_load:.2f}s: Q={circuit.num_qubits} B={circuit.num_bits} R={circuit.num_registers} ops={len(circuit)}", flush=True)

    static_stats = circuit.operation_statistics()
    t_kmx = time.time()
    kmx_path = TMP / "dqi.kmx"
    circuit.to_file(str(kmx_path), format="kmx")
    kmx_size = kmx_path.stat().st_size
    print(f"wrote kmx ({kmx_size} bytes) in {time.time()-t_kmx:.2f}s", flush=True)

    t_parse = time.time()
    static_prof = analyze_and_split_kmx(kmx_path)
    print(f"parsed kmx in {time.time()-t_parse:.2f}s: ops={static_prof['total_ops']} stages={static_prof['stage_order']} chunks={len(static_prof['chunks'])}", flush=True)

    # Remove kmx/kmb before running simulation to save tmp space if needed, keep chunks
    kmx_path.unlink(missing_ok=True)
    kmb_path.unlink(missing_ok=True)

    # If there are no INFO_TAG splits (1 giant chunk), split by cond_depth==0 every ~2.5M ops
    chunks = static_prof["chunks"]
    if len(chunks) == 1 and chunks[0]["ops"] > 5_000_000:
        src_p = Path(chunks[0]["path"])
        win_chunks = []
        cd = 0
        w_idx = 0
        w_ops = 0
        w_path = src_p.parent / f"win_{w_idx:03d}.kmx"
        wf = w_path.open("w", encoding="utf-8")
        with src_p.open("r", encoding="utf-8") as sf:
            for line in sf:
                wf.write(line)
                w_ops += 1
                tok0 = line.split(None, 1)[0]
                if tok0 == "PUSH_CONDITION":
                    cd += 1
                elif tok0 == "POP_CONDITION":
                    cd = max(0, cd - 1)
                if cd == 0 and w_ops >= 2_500_000:
                    wf.close()
                    win_chunks.append({"idx": w_idx, "stage": f"win_{w_idx:02d}", "path": str(w_path), "ops": w_ops})
                    w_idx += 1
                    w_ops = 0
                    w_path = src_p.parent / f"win_{w_idx:03d}.kmx"
                    wf = w_path.open("w", encoding="utf-8")
        wf.close()
        if w_ops > 0:
            win_chunks.append({"idx": w_idx, "stage": f"win_{w_idx:02d}", "path": str(w_path), "ops": w_ops})
        else:
            w_path.unlink(missing_ok=True)
        src_p.unlink(missing_ok=True)
        chunks = win_chunks
        static_prof["chunks"] = chunks

    # If too many tiny chunks, coalesce small adjacent chunks (< 250k ops)
    if len(chunks) > 40:
        merged = []
        acc_paths = []
        acc_ops = 0
        acc_stages = []
        for ch in chunks:
            acc_paths.append(ch["path"])
            acc_ops += ch["ops"]
            if ch["stage"] not in acc_stages:
                acc_stages.append(ch["stage"])
            if acc_ops >= 1_500_000 or len(merged) + (len(chunks) - len(acc_paths)) <= 20:
                if len(acc_paths) == 1:
                    merged.append(ch)
                else:
                    m_path = TMP / "stages" / f"merged_{len(merged):03d}.kmx"
                    with m_path.open("w", encoding="utf-8") as mf:
                        for ap in acc_paths:
                            mf.write(Path(ap).read_text(encoding="utf-8"))
                            Path(ap).unlink(missing_ok=True)
                    merged.append({"idx": len(merged), "stage": "+".join(acc_stages[:3]), "path": str(m_path), "ops": acc_ops})
                acc_paths, acc_ops, acc_stages = [], 0, []
        if acc_paths:
            m_path = TMP / "stages" / f"merged_{len(merged):03d}.kmx"
            with m_path.open("w", encoding="utf-8") as mf:
                for ap in acc_paths:
                    mf.write(Path(ap).read_text(encoding="utf-8"))
                    Path(ap).unlink(missing_ok=True)
            merged.append({"idx": len(merged), "stage": "+".join(acc_stages[:3]), "path": str(m_path), "ops": acc_ops})
        chunks = merged
        print(f"coalesced into {len(chunks)} chunks", flush=True)

    dyn_prof = dynamic_stage_profile(circuit, kmb_sha, chunks, num_batches=4, batch_size=256)

    summary = {
        "kmb_sha256": kmb_sha,
        "kmb_header_hex": header_hex[:128],
        "kmx_bytes": kmx_size,
        "num_qubits": int(circuit.num_qubits),
        "num_bits": int(circuit.num_bits),
        "num_registers": int(circuit.num_registers),
        "len_ops": int(len(circuit)),
        "reaction_depth": int(circuit.reaction_depth()),
        "static_toffoli_like": int(static_stats.num_toffoli_like),
        "static_op_stats": dict(static_stats),
        "dynamic_profile_1024": dyn_prof,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    (WORK / "summary.json").write_text(json.dumps(summary, indent=2))
    (WORK / "stage_profile.json").write_text(json.dumps(static_prof, indent=2))
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE:", json.dumps({
        "static_toffoli_like": summary["static_toffoli_like"],
        "mean_toffoli_1024": dyn_prof["mean_toffoli_total"],
        "val_err": dyn_prof["value_errors"],
        "phase_err": dyn_prof["phase_errors"],
        "elapsed": summary["elapsed_seconds"],
    }), flush=True)


if __name__ == "__main__":
    main()

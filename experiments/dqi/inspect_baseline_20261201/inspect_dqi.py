"""Deep X-ray inspection of DQI 3fb3bafb, 6f292c66, and tonylica 4b572141 on Kaggle CPU."""
import collections
import glob
import hashlib
import json
import lzma
import os
import re
import shutil
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/dqi_inspect")
TMP.mkdir(parents=True, exist_ok=True)


def log(*args):
    print(f"[{time.time() - T0:6.1f}s]", *args, flush=True)


def find_dir(marker: str, substr: str = "") -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{marker}", recursive=True))
    if substr:
        hits = [h for h in hits if substr in h]
    assert hits, f"Could not find {marker} (substr={substr!r}) under {INPUT}"
    return Path(hits[0]).parent


COMP = find_dir("verifiers/dqi/verify_submission_dqi.py").parent.parent
TONY_DQI = find_dir("dqi/selector.py", "tony") if glob.glob(f"{INPUT}/**/*tony*/**/dqi/selector.py", recursive=True) else find_dir("dqi/selector.py")
KONRAD = find_dir("dqi_3fb3bafb.kmb.xz")
MLISTON_DQI = find_dir("rebuild_dqi_repo.py")

log("COMP:", COMP)
log("TONY_DQI:", TONY_DQI)
log("KONRAD:", KONRAD)
log("MLISTON_DQI:", MLISTON_DQI)

sys.path.insert(0, str(COMP / "kickmix"))
sys.path.insert(0, str(COMP / "verifiers"))
import kickmix as km
import numpy as np
from dqi import verify_submission_dqi as dqi_ver

TOFF_OPS = {"CCX", "CCZ", "CSWAP"}
QUANTUM_OPS = {"X", "Y", "Z", "H", "S", "CX", "CY", "CZ", "SWAP", "CCX", "CCZ", "CSWAP", "HMR", "R", "NEG", "Z_POW"}


def parse_bit_idx(tok: str) -> int | None:
    if tok.startswith("b") and tok[1:].isdigit():
        return int(tok[1:])
    return None


def analyze_kmx_stream(line_iter, stage_boundaries=None):
    """Stream-analyze a KMX instruction sequence."""
    # Track current origin of every classical bit: 'mbuc' (initial E0..E4094), 'classical', 'hmr', 'mixed'
    # E0..E4094 are b0..b49139
    bit_origin = {}
    for b in range(4095 * 12):
        bit_origin[b] = "mbuc"

    cond_stack = []  # list of (bit_idx, origin, start_op_idx)
    op_counts = collections.Counter()
    toff_by_class = collections.Counter()
    toff_by_depth = collections.Counter()
    toff_by_mbuc_bit = collections.Counter()
    toff_by_hmr_block = []  # (start_op, end_op, depth, cond_bits, toff_counts_dict, non_phase_ops, total_ops)
    hmr_block_stack = []  # tracks open PUSH_CONDITION blocks with hmr origin

    info_tags = []
    first_quantum_op = None
    last_quantum_op = None
    max_qubit = -1
    max_bit = -1
    total_lines = 0

    # Per-stage counters if stage_boundaries is None we return single summary
    stage_stats = collections.defaultdict(lambda: {
        "lines": 0,
        "ops": collections.Counter(),
        "toff_class": collections.Counter(),
        "hmr_count": 0,
        "hmr_cond_blocks_with_toff": 0,
        "hmr_cond_toff_total": 0,
        "mbuc_cond_toff_total": 0,
        "uncond_toff_total": 0,
        "cond_depth_hist": collections.Counter(),
    })

    for stage_name, raw_line in line_iter:
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("QUBIT_REG") or line.startswith("BIT_REG") or line.startswith("REGISTER"):
            continue
        idx = total_lines
        total_lines += 1
        st = stage_stats[stage_name]
        st["lines"] += 1

        parts = line.split()
        op = parts[0]
        op_counts[op] += 1
        st["ops"][op] += 1

        if op in ("INFO_TAG", "MARK"):
            if len(info_tags) < 500:
                info_tags.append((idx, stage_name, line[:120]))
            continue

        # Parse inline condition "if bNNN" or "if !bNNN"
        inline_conds = []
        if "if" in parts:
            if_pos = parts.index("if")
            arg_parts = parts[1:if_pos]
            for tok in parts[if_pos + 1:]:
                t = tok.lstrip("!")
                bi = parse_bit_idx(t)
                if bi is not None:
                    inline_conds.append(bi)
                    if bi > max_bit:
                        max_bit = bi
        else:
            arg_parts = parts[1:]

        # Track max qubit / bit
        for tok in arg_parts:
            if tok.startswith("q") and tok[1:].isdigit():
                qi = int(tok[1:])
                if qi > max_qubit:
                    max_qubit = qi
            elif tok.startswith("b") and tok[1:].isdigit():
                bi = int(tok[1:])
                if bi > max_bit:
                    max_bit = bi

        if op in QUANTUM_OPS:
            if first_quantum_op is None:
                first_quantum_op = (idx, stage_name, line)
            last_quantum_op = (idx, stage_name, line)

        if op == "PUSH_CONDITION":
            bi = inline_conds[0] if inline_conds else parse_bit_idx(arg_parts[0].lstrip("!"))
            orig = bit_origin.get(bi, "zero")
            cond_stack.append((bi, orig, idx))
            if orig in ("hmr", "mixed"):
                hmr_block_stack.append({
                    "start_op": idx,
                    "stage": stage_name,
                    "bit": bi,
                    "orig": orig,
                    "depth": len(cond_stack),
                    "toff_ops": collections.Counter(),
                    "all_ops": collections.Counter(),
                    "non_phase_quantum": 0,
                    "phase_quantum": 0,
                    "total_ops": 0,
                })
            continue

        if op == "POP_CONDITION":
            if cond_stack:
                bi, orig, _ = cond_stack.pop()
                if orig in ("hmr", "mixed") and hmr_block_stack:
                    blk = hmr_block_stack.pop()
                    blk["end_op"] = idx
                    t_sum = sum(blk["toff_ops"].values())
                    if t_sum > 0:
                        st["hmr_cond_blocks_with_toff"] += 1
                        blk["toff_total"] = t_sum
                        blk["toff_ops"] = dict(blk["toff_ops"])
                        blk["all_ops"] = dict(blk["all_ops"])
                        toff_by_hmr_block.append(blk)
            continue

        # Update classical bit origins
        if op == "HMR":
            st["hmr_count"] += 1
            for tok in arg_parts:
                bi = parse_bit_idx(tok)
                if bi is not None:
                    bit_origin[bi] = "hmr"
        elif op == "BIT_STORE0" or op == "BIT_STORE1":
            dst = parse_bit_idx(arg_parts[0])
            if dst is not None:
                cond_origs = {o for _, o, _ in cond_stack} | {bit_origin.get(c, "zero") for c in inline_conds}
                if not cond_origs:
                    bit_origin[dst] = "zero"
                elif "hmr" in cond_origs or "mixed" in cond_origs:
                    bit_origin[dst] = "mixed" if ("mbuc" in cond_origs or bit_origin.get(dst) == "mbuc") else "hmr"
                elif "mbuc" in cond_origs:
                    bit_origin[dst] = "mbuc"
        elif op == "BIT_INVERT":
            dst = parse_bit_idx(arg_parts[0])
            if dst is not None:
                cond_origs = {o for _, o, _ in cond_stack} | {bit_origin.get(c, "zero") for c in inline_conds}
                cur = bit_origin.get(dst, "zero")
                all_o = cond_origs | {cur}
                if "mixed" in all_o or ("hmr" in all_o and "mbuc" in all_o):
                    bit_origin[dst] = "mixed"
                elif "hmr" in all_o:
                    bit_origin[dst] = "hmr"
                elif "mbuc" in all_o:
                    bit_origin[dst] = "mbuc"
                else:
                    bit_origin[dst] = "const"

        # Record inside active HMR blocks
        if hmr_block_stack:
            blk = hmr_block_stack[-1]
            blk["total_ops"] += 1
            blk["all_ops"][op] += 1
            if op in TOFF_OPS:
                blk["toff_ops"][op] += 1
            if op in ("Z", "CZ", "CCZ", "NEG", "Z_POW"):
                blk["phase_quantum"] += 1
            elif op in QUANTUM_OPS:
                blk["non_phase_quantum"] += 1

        # Classify Toffoli-like ops
        if op in TOFF_OPS:
            all_conds = [(b, o) for b, o, _ in cond_stack] + [(c, bit_origin.get(c, "zero")) for c in inline_conds]
            depth = len(all_conds)
            toff_by_depth[depth] += 1
            st["cond_depth_hist"][depth] += 1
            if depth == 0:
                cls = "uncond"
                st["uncond_toff_total"] += 1
            else:
                origs = {o for _, o in all_conds}
                if "mixed" in origs or ("hmr" in origs and "mbuc" in origs):
                    cls = "cond_mixed"
                    st["hmr_cond_toff_total"] += 1
                elif "hmr" in origs:
                    cls = "cond_hmr"
                    st["hmr_cond_toff_total"] += 1
                elif "mbuc" in origs:
                    cls = "cond_mbuc"
                    st["mbuc_cond_toff_total"] += 1
                    key = tuple(b for b, _ in all_conds)
                    toff_by_mbuc_bit[key] += 1
                else:
                    cls = f"cond_other_{sorted(origs)}"
            toff_by_class[cls] += 1
            st["toff_class"][cls] += 1

    # Convert counters for JSON
    stage_out = {}
    for k, v in stage_stats.items():
        stage_out[k] = {
            "lines": v["lines"],
            "ops": dict(v["ops"]),
            "toff_class": dict(v["toff_class"]),
            "hmr_count": v["hmr_count"],
            "hmr_cond_blocks_with_toff": v["hmr_cond_blocks_with_toff"],
            "hmr_cond_toff_total": v["hmr_cond_toff_total"],
            "mbuc_cond_toff_total": v["mbuc_cond_toff_total"],
            "uncond_toff_total": v["uncond_toff_total"],
            "cond_depth_hist": {str(dk): dv for dk, dv in sorted(v["cond_depth_hist"].items())},
        }

    return {
        "total_lines": total_lines,
        "max_qubit": max_qubit,
        "max_bit": max_bit,
        "first_quantum_op": first_quantum_op,
        "last_quantum_op": last_quantum_op,
        "op_counts": dict(op_counts),
        "toff_by_class": dict(toff_by_class),
        "toff_by_depth": {str(k): v for k, v in sorted(toff_by_depth.items())},
        "num_unique_mbuc_cond_keys": len(toff_by_mbuc_bit),
        "mbuc_cond_top50": [(list(k), v) for k, v in toff_by_mbuc_bit.most_common(50)],
        "mbuc_cond_hist_counts": dict(collections.Counter(toff_by_mbuc_bit.values()).most_common(30)),
        "mbuc_cond_all_bits_summary": {
            "min_bit": min((b for k in toff_by_mbuc_bit for b in k), default=None),
            "max_bit": max((b for k in toff_by_mbuc_bit for b in k), default=None),
            "total_toff": sum(toff_by_mbuc_bit.values()),
        },
        "hmr_blocks_total": len(toff_by_hmr_block),
        "hmr_blocks_pure_phase": sum(1 for b in toff_by_hmr_block if b["non_phase_quantum"] == 0),
        "hmr_blocks_pure_phase_toff": sum(b["toff_total"] for b in toff_by_hmr_block if b["non_phase_quantum"] == 0),
        "hmr_blocks_with_non_phase": sum(1 for b in toff_by_hmr_block if b["non_phase_quantum"] > 0),
        "hmr_blocks_with_non_phase_toff": sum(b["toff_total"] for b in toff_by_hmr_block if b["non_phase_quantum"] > 0),
        "hmr_blocks_top60": sorted(toff_by_hmr_block, key=lambda x: -x["toff_total"])[:60],
        "hmr_blocks_size_hist": dict(collections.Counter(b["toff_total"] for b in toff_by_hmr_block).most_common(40)),
        "info_tags_count": len(info_tags),
        "info_tags_sample": info_tags[:100],
        "stages": stage_out,
    }


# ==============================================================================
# 1. Analyze tonylica 4b572141 stage-by-stage directly from its generator
# ==============================================================================
log("=== STEP 1: Analyzing tonylica 4b572141 stage-by-stage ===")
sys.path.insert(0, str(TONY_DQI))
import arithmetic as tony_arith
import selector as tony_sel
import io


def tony_stage_lines(pa001=False):
    stages = json.loads((TONY_DQI / "stages.json").read_text())
    for idx, st in enumerate(stages):
        if "field" in st:
            fnum = st["field"]
            if pa001:
                sname = f"{idx:02d}_pa001_field_{fnum}"
                with lzma.open(TONY_DQI / st["pa001"], "rt", encoding="ascii") as f:
                    for line in f:
                        yield sname, line
            else:
                for p_i, part in enumerate(st["d16"]):
                    if "product" in part:
                        pname = Path(part["product"]).stem
                        sname = f"{idx:02d}_field_{fnum}_{p_i}_{pname}"
                        buf = io.BytesIO()
                        tony_arith.emit_product(buf, TONY_DQI / part["product"])
                        for line in buf.getvalue().decode("ascii").splitlines():
                            yield sname, line
                    else:
                        kname = Path(part["kmx"]).stem.replace(".kmx", "")
                        sname = f"{idx:02d}_field_{fnum}_{p_i}_{kname}"
                        with lzma.open(TONY_DQI / part["kmx"], "rt", encoding="ascii") as f:
                            for line in f:
                                yield sname, line
        elif "kmx" in st:
            kname = Path(st["kmx"]).stem.replace(".kmx", "")
            sname = f"{idx:02d}_{kname}"
            with lzma.open(TONY_DQI / st["kmx"], "rt", encoding="ascii") as f:
                for line in f:
                    yield sname, line
        elif st["generate"] == "lambda_selector":
            sname = f"{idx:02d}_lambda_selector"
            sel_tmp = TMP / "tony_selector.kmx"
            if not sel_tmp.exists():
                with sel_tmp.open("wb") as f:
                    tony_sel.emit_selector(f)
            with sel_tmp.open("r", encoding="ascii") as f:
                for line in f:
                    yield sname, line
        elif st["generate"] == "lambda_phase":
            sname = f"{idx:02d}_lambda_phase"
            buf = io.BytesIO()
            tony_sel.emit_lambda_phase(buf)
            for line in buf.getvalue().decode("ascii").splitlines():
                yield sname, line
        elif st["generate"] == "restore_gauges":
            sname = f"{idx:02d}_restore_gauges"
            buf = io.BytesIO()
            tony_sel.gauges(tony_sel.Classical(buf), restore=True)
            for line in buf.getvalue().decode("ascii").splitlines():
                yield sname, line


tony_report = analyze_kmx_stream(tony_stage_lines(pa001=False))
log("tonylica total_lines:", tony_report["total_lines"], "toff_by_class:", tony_report["toff_by_class"])
log("tonylica hmr_blocks:", tony_report["hmr_blocks_total"],
    "pure_phase_toff:", tony_report["hmr_blocks_pure_phase_toff"],
    "non_phase_toff:", tony_report["hmr_blocks_with_non_phase_toff"])
log("tonylica mbuc_cond_keys:", tony_report["num_unique_mbuc_cond_keys"],
    "mbuc_toff:", tony_report["mbuc_cond_all_bits_summary"])

# Export classical_decoder_entry sample & structure
cde_lines = []
with lzma.open(TONY_DQI / "decoder/classical_decoder_entry.kmx.xz", "rt", encoding="ascii") as f:
    for line in f:
        cde_lines.append(line.rstrip("\n"))
log("classical_decoder_entry lines:", len(cde_lines))
(WORK / "classical_decoder_entry_sample.txt").write_text(
    f"# total lines: {len(cde_lines)}\n"
    + "\n".join(cde_lines[:150])
    + "\n... [MIDDLE SKIPPED] ...\n"
    + "\n".join(cde_lines[-150:])
)

# Export d16 json/tsv metadata
d16_meta = {}
for p in sorted((TONY_DQI / "d16").glob("*.json")):
    d16_meta[p.name] = json.loads(p.read_text())
(WORK / "tony_d16_wiring.json").write_text(json.dumps(d16_meta, indent=2))

# Also inspect all 4 pa001 vs d16 Toffoli counts
pa001_counts = {}
for fnum in range(1, 5):
    c = collections.Counter()
    with lzma.open(TONY_DQI / f"decoder/pa001_field_{fnum}.kmx.xz", "rt", encoding="ascii") as f:
        for line in f:
            tok = line.strip().split()[0] if line.strip() else ""
            if tok:
                c[tok] += 1
    pa001_counts[f"pa001_field_{fnum}"] = dict(c)
tony_report["pa001_field_counts"] = pa001_counts

(WORK / "tony_4b572141_report.json").write_text(json.dumps(tony_report, indent=2))
log("Saved tony_4b572141_report.json")


# ==============================================================================
# 2. Decompress & analyze 3fb3bafb and 6f292c66, AND diff quantum body vs 4b572141
# ==============================================================================
def load_kmb_xz(path: Path, out_kmb: Path):
    log(f"Decompressing {path.name} ...")
    with lzma.open(path, "rb") as src, out_kmb.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
    h = hashlib.sha256()
    with out_kmb.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    sha = h.hexdigest()
    log(f"Decompressed {out_kmb.name}: {out_kmb.stat().st_size:,} bytes, sha256={sha}")
    circ = km.Circuit.from_file(str(out_kmb), format="kmb")
    log(f"Loaded {path.name}: Q={circ.num_qubits}, B={circ.num_bits}, len={len(circ):,}, stats={dict(circ.operation_statistics())}")
    return circ, sha


def inspect_konrad_kmb(name: str, xz_path: Path, run_diff_with_tony: bool = False):
    kmb_path = TMP / f"{name}.kmb"
    kmx_path = TMP / f"{name}.kmx"
    circ, sha = load_kmb_xz(xz_path, kmb_path)
    stats = dict(circ.operation_statistics())
    meta = {
        "name": name,
        "sha256": sha,
        "num_qubits": circ.num_qubits,
        "num_bits": circ.num_bits,
        "num_ops": len(circ),
        "reaction_depth": circ.reaction_depth(),
        "stats": stats,
        "max_toffoli": circ.operation_statistics().num_toffoli_like,
    }

    # Quick 2048-shot paired verification (seed=42)
    spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=2048)
    log(f"Running 2048-shot paired verify (seed=42) on {name} ...")
    vres = dqi_ver.verify(circ, spec, seed=42, max_workers=4)
    log(f"{name} 2048-shot verify: status={vres['status']}, mean_T={vres['toffoli_count']:.4f}, "
        f"val_err={vres['value_errors']}, phase_err={vres['phase_errors']}")
    meta["verify_2048_seed42"] = {
        "status": vres["status"],
        "toffoli_count": vres["toffoli_count"],
        "max_toffoli_count": vres["max_toffoli_count"],
        "value_errors": vres["value_errors"],
        "phase_errors": vres["phase_errors"],
        "shot_operation_counts": vres["shot_operation_counts"],
    }

    # Dump KMX to /tmp and stream-analyze
    log(f"Writing KMX for {name} ...")
    circ.to_file(str(kmx_path), format="kmx")
    del circ  # free RAM before streaming

    def iter_file():
        with kmx_path.open("r", encoding="ascii") as f:
            for line in f:
                yield name, line

    rep = analyze_kmx_stream(iter_file())
    meta["stream_analysis"] = rep
    log(f"{name} stream: toff_by_class={rep['toff_by_class']}, mbuc_keys={rep['num_unique_mbuc_cond_keys']}")

    # Inspect selector prefix (all ops before first quantum op)
    first_q = rep["first_quantum_op"][0]
    sel_ops = collections.Counter()
    sel_written_bits = set()
    sel_read_bits = set()
    sel_sample_head = []
    sel_sample_tail = []
    q_line_idx = 0
    with kmx_path.open("r", encoding="ascii") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("QUBIT_REG") or s.startswith("BIT_REG") or s.startswith("REGISTER"):
                continue
            if q_line_idx < first_q:
                if q_line_idx < 100:
                    sel_sample_head.append(s)
                if q_line_idx >= first_q - 150:
                    sel_sample_tail.append(s)
                parts = s.split()
                sel_ops[parts[0]] += 1
                if parts[0] in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT"):
                    bi = parse_bit_idx(parts[1])
                    if bi is not None:
                        sel_written_bits.add(bi)
                if "if" in parts:
                    for t in parts[parts.index("if") + 1:]:
                        bi = parse_bit_idx(t.lstrip("!"))
                        if bi is not None:
                            sel_read_bits.add(bi)
            else:
                break
            q_line_idx += 1

    meta["selector_prefix"] = {
        "num_ops": first_q,
        "op_counts": dict(sel_ops),
        "written_bits_count": len(sel_written_bits),
        "written_bits_min": min(sel_written_bits) if sel_written_bits else None,
        "written_bits_max": max(sel_written_bits) if sel_written_bits else None,
        "written_in_E_range": sorted(b for b in sel_written_bits if b < 49140)[:50],
        "written_in_E_count": sum(1 for b in sel_written_bits if b < 49140),
        "written_in_E_words": sorted({b // 12 for b in sel_written_bits if b < 49140}),
        "sample_head": sel_sample_head[:40],
        "sample_tail": sel_sample_tail[-80:],
    }
    log(f"{name} selector prefix: {first_q:,} ops, E-words modified={meta['selector_prefix']['written_in_E_words']}")

    # Quantum-body diff against tonylica 4b572141 (line-by-line from first quantum op)
    if run_diff_with_tony:
        log("Diffing quantum body of 3fb3bafb vs tonylica 4b572141 ...")
        # Build list of quantum-body instructions for tonylica (from first quantum op onward)
        tony_first_q = tony_report["first_quantum_op"][0]
        # Stream both simultaneously from their respective first quantum ops!
        # Since 10 rewrites may delete/replace a few ops, use a simple resync window matcher!
        def quantum_iter_tony():
            idx = 0
            for sname, raw in tony_stage_lines(pa001=False):
                s = raw.strip()
                if not s or s.startswith("#") or s.startswith("QUBIT_REG") or s.startswith("BIT_REG") or s.startswith("REGISTER"):
                    continue
                if idx >= tony_first_q:
                    yield idx, sname, s
                idx += 1

        def quantum_iter_cand():
            idx = 0
            with kmx_path.open("r", encoding="ascii") as f:
                for raw in f:
                    s = raw.strip()
                    if not s or s.startswith("#") or s.startswith("QUBIT_REG") or s.startswith("BIT_REG") or s.startswith("REGISTER"):
                        continue
                    if idx >= first_q:
                        yield idx, s
                    idx += 1

        it_t = quantum_iter_tony()
        it_c = quantum_iter_cand()
        buf_t = collections.deque()
        buf_c = collections.deque()

        def fill(deq, it, n=250):
            while len(deq) < n:
                try:
                    deq.append(next(it))
                except StopIteration:
                    break

        diffs = []
        matched = 0
        while True:
            fill(buf_t, it_t, 300)
            fill(buf_c, it_c, 300)
            if not buf_t and not buf_c:
                break
            if buf_t and buf_c and buf_t[0][2] == buf_c[0][1]:
                buf_t.popleft()
                buf_c.popleft()
                matched += 1
                continue
            # Mismatch! Find smallest (dt, dc) where 8 consecutive ops match
            found_sync = None
            for dist in range(1, 220):
                for dt in range(0, min(dist + 1, len(buf_t))):
                    dc = dist - dt
                    if dc >= len(buf_c):
                        continue
                    # check 8-op anchor
                    ok = True
                    for k in range(8):
                        if dt + k >= len(buf_t) or dc + k >= len(buf_c):
                            ok = False
                            break
                        if buf_t[dt + k][2] != buf_c[dc + k][1]:
                            ok = False
                            break
                    if ok:
                        found_sync = (dt, dc)
                        break
                if found_sync:
                    break
            if found_sync is None:
                # End-of-stream or large classical block (e.g., lambda_phase / restore_gauges)
                # Try larger buffer up to 5000 lines for tail/middle classical blocks
                fill(buf_t, it_t, 5000)
                fill(buf_c, it_c, 5000)
                for dt in range(0, min(4000, len(buf_t))):
                    tline = buf_t[dt][2]
                    # quick probe
                    for dc in range(0, min(4000, len(buf_c))):
                        if buf_c[dc][1] == tline:
                            if all(
                                dt + k < len(buf_t) and dc + k < len(buf_c) and buf_t[dt + k][2] == buf_c[dc + k][1]
                                for k in range(1, 10)
                            ):
                                found_sync = (dt, dc)
                                break
                    if found_sync:
                        break
            if found_sync is None:
                diffs.append({
                    "type": "tail_or_unsynced",
                    "tony_rem_head": [(x[0], x[1], x[2]) for x in list(buf_t)[:40]],
                    "cand_rem_head": [(x[0], x[1]) for x in list(buf_c)[:40]],
                    "tony_rem_len": len(buf_t),
                    "cand_rem_len": len(buf_c),
                })
                break
            dt, dc = found_sync
            t_chunk = [buf_t.popleft() for _ in range(dt)]
            c_chunk = [buf_c.popleft() for _ in range(dc)]
            diffs.append({
                "tony_start": t_chunk[0][0] if t_chunk else (buf_t[0][0] if buf_t else -1),
                "stage": t_chunk[0][1] if t_chunk else (buf_t[0][1] if buf_t else "?"),
                "cand_start": c_chunk[0][0] if c_chunk else (buf_c[0][0] if buf_c else -1),
                "tony_len": len(t_chunk),
                "cand_len": len(c_chunk),
                "tony_ops": [x[2] for x in t_chunk[:60]],
                "cand_ops": [x[1] for x in c_chunk[:60]],
                "context_after": [buf_t[k][2] for k in range(min(5, len(buf_t)))],
            })
            if len(diffs) > 100:
                log("Too many diffs (>100), stopping diff")
                break
        log(f"Quantum-body diff complete: matched={matched:,}, num_diff_hunks={len(diffs)}")
        meta["diff_vs_tonylica"] = {"matched": matched, "num_hunks": len(diffs), "hunks": diffs}

    # Clean up /tmp files to save disk
    kmx_path.unlink(missing_ok=True)
    kmb_path.unlink(missing_ok=True)
    return meta


meta_3fb = inspect_konrad_kmb("3fb3bafb", KONRAD / "dqi_3fb3bafb.kmb.xz", run_diff_with_tony=True)
(WORK / "konrad_3fb3bafb_report.json").write_text(json.dumps(meta_3fb, indent=2))
log("Saved konrad_3fb3bafb_report.json")

meta_6f2 = inspect_konrad_kmb("6f292c66", KONRAD / "dqi_6f292c66.kmb.xz", run_diff_with_tony=False)
(WORK / "konrad_6f292c66_report.json").write_text(json.dumps(meta_6f2, indent=2))
log("Saved konrad_6f292c66_report.json")


# ==============================================================================
# 3. Inspect EVERY MBUC-conditioned Toffoli cluster in tonylica & measure firing rate!
# ==============================================================================
log("=== STEP 3: Inspecting exact MBUC-conditioned Toffoli locations & classical entry ===")
# List where in tonylica's quantum body MBUC-conditioned Toffolis live!
mbuc_bit_origin = {b: "mbuc" for b in range(4095 * 12)}
cond_stack = []
mbuc_clusters = []
cur_cluster = None
line_no = 0
for sname, raw in tony_stage_lines(pa001=False):
    s = raw.strip()
    if not s or s.startswith("#") or s.startswith("QUBIT_REG") or s.startswith("BIT_REG") or s.startswith("REGISTER"):
        continue
    parts = s.split()
    op = parts[0]
    inline_conds = []
    if "if" in parts:
        for tok in parts[parts.index("if") + 1:]:
            bi = parse_bit_idx(tok.lstrip("!"))
            if bi is not None:
                inline_conds.append(bi)
    if op == "PUSH_CONDITION":
        bi = inline_conds[0] if inline_conds else parse_bit_idx(parts[1].lstrip("!"))
        cond_stack.append((bi, mbuc_bit_origin.get(bi, "zero")))
    elif op == "POP_CONDITION":
        if cond_stack:
            cond_stack.pop()
    elif op == "HMR":
        for tok in parts[1:]:
            bi = parse_bit_idx(tok)
            if bi is not None:
                mbuc_bit_origin[bi] = "hmr"
    elif op in ("BIT_STORE0", "BIT_STORE1"):
        bi = parse_bit_idx(parts[1])
        if bi is not None:
            origs = {o for _, o in cond_stack} | {mbuc_bit_origin.get(c, "zero") for c in inline_conds}
            if not origs:
                mbuc_bit_origin[bi] = "zero"
            elif "hmr" in origs or "mixed" in origs:
                mbuc_bit_origin[bi] = "hmr"
            elif "mbuc" in origs:
                mbuc_bit_origin[bi] = "mbuc"
    elif op == "BIT_INVERT":
        bi = parse_bit_idx(parts[1])
        if bi is not None:
            origs = {o for _, o in cond_stack} | {mbuc_bit_origin.get(c, "zero") for c in inline_conds} | {mbuc_bit_origin.get(bi, "zero")}
            if "hmr" in origs or "mixed" in origs:
                mbuc_bit_origin[bi] = "mixed" if "mbuc" in origs else "hmr"
            elif "mbuc" in origs:
                mbuc_bit_origin[bi] = "mbuc"
    elif op in TOFF_OPS:
        all_c = list(cond_stack) + [(c, mbuc_bit_origin.get(c, "zero")) for c in inline_conds]
        if all_c and all(o == "mbuc" for _, o in all_c):
            key = [b for b, _ in all_c]
            if cur_cluster and cur_cluster["stage"] == sname and line_no - cur_cluster["end_op"] <= 50:
                cur_cluster["end_op"] = line_no
                cur_cluster["count"] += 1
                cur_cluster["bits"].update(key)
                if len(cur_cluster["samples"]) < 10:
                    cur_cluster["samples"].append((line_no, s, key))
            else:
                if cur_cluster:
                    cur_cluster["bits"] = sorted(cur_cluster["bits"])
                    mbuc_clusters.append(cur_cluster)
                cur_cluster = {
                    "stage": sname,
                    "start_op": line_no,
                    "end_op": line_no,
                    "count": 1,
                    "bits": set(key),
                    "samples": [(line_no, s, key)],
                }
    line_no += 1

if cur_cluster:
    cur_cluster["bits"] = sorted(cur_cluster["bits"])
    mbuc_clusters.append(cur_cluster)

log(f"Found {len(mbuc_clusters)} MBUC-conditioned Toffoli clusters in tonylica")
(WORK / "mbuc_toff_clusters.json").write_text(json.dumps(mbuc_clusters, indent=2))

# ==============================================================================
# 4. Also sample top HMR-conditioned Toffoli blocks in tonylica (actual KMX ops!)
# ==============================================================================
top_hmr = tony_report["hmr_blocks_top60"][:20]
target_ranges = [(b["start_op"], b["end_op"], b["stage"], b["toff_total"]) for b in top_hmr]
captured_blocks = {i: [] for i in range(len(target_ranges))}
line_no = 0
for sname, raw in tony_stage_lines(pa001=False):
    s = raw.strip()
    if not s or s.startswith("#") or s.startswith("QUBIT_REG") or s.startswith("BIT_REG") or s.startswith("REGISTER"):
        continue
    for bi, (st_op, en_op, _, _) in enumerate(target_ranges):
        if st_op - 2 <= line_no <= en_op + 2:
            if len(captured_blocks[bi]) < 150:
                captured_blocks[bi].append(f"{line_no}: {s}")
    line_no += 1

hmr_dump = []
for bi, (st_op, en_op, stg, ttot) in enumerate(target_ranges):
    hmr_dump.append(f"=== TOP HMR BLOCK #{bi}: stage={stg} ops={st_op}..{en_op} toff={ttot} ===")
    hmr_dump.extend(captured_blocks[bi])
(WORK / "top_hmr_blocks_sample.txt").write_text("\n".join(hmr_dump))

# ==============================================================================
# 5. Print concise executive summary to stdout
# ==============================================================================
print("\n" + "=" * 80)
print("EXECUTIVE SUMMARY")
print("=" * 80)
print("TONYLICA 4b572141 toff_by_class:", tony_report["toff_by_class"])
print("3fb3bafb         toff_by_class:", meta_3fb["stream_analysis"]["toff_by_class"])
print("6f292c66         toff_by_class:", meta_6f2["stream_analysis"]["toff_by_class"])
print(f"3fb3bafb 2048-shot mean_T: {meta_3fb['verify_2048_seed42']['toffoli_count']:.4f}")
print(f"6f292c66 2048-shot mean_T: {meta_6f2['verify_2048_seed42']['toffoli_count']:.4f}")
print("\nSTAGE TABLE (TONYLICA 4b572141):")
for sname, st in tony_report["stages"].items():
    tot_t = st["uncond_toff_total"] + st["mbuc_cond_toff_total"] + st["hmr_cond_toff_total"]
    if tot_t > 0 or st["hmr_count"] > 0 or st["lines"] > 10000:
        print(f"  {sname:42s} | ops={st['lines']:10,d} | T_tot={tot_t:7,d} "
              f"(uncond={st['uncond_toff_total']:7,d}, mbuc={st['mbuc_cond_toff_total']:6,d}, "
              f"hmr={st['hmr_cond_toff_total']:6,d}) | HMR={st['hmr_count']:6,d}")
print("\nDIFF HUNKS (3fb3bafb vs 4b572141):", meta_3fb["diff_vs_tonylica"]["num_hunks"])
for i, h in enumerate(meta_3fb["diff_vs_tonylica"]["hunks"][:30]):
    if h.get("type") == "tail_or_unsynced":
        print(f"  Hunk {i}: TAIL/UNSYNCED tony_rem={h['tony_rem_len']} cand_rem={h['cand_rem_len']}")
    else:
        print(f"  Hunk {i}: stage={h['stage']} tony={h['tony_start']}(+{h['tony_len']}) cand={h['cand_start']}(+{h['cand_len']})")
        print(f"     TONY: {h['tony_ops'][:6]}")
        print(f"     CAND: {h['cand_ops'][:6]}")
log("ALL DONE!")

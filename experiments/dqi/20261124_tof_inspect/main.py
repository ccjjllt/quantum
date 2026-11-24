"""Inspect register names, info tags, bilinear tensor semantics (99/70/126/25/9142/1218), and 07 Chien scan in 4b572141."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import lzma
from pathlib import Path
import shutil
import sys
import time

WORK = Path("/kaggle/working")
TMP = Path("/tmp/dqi_inspect")
TMP.mkdir(parents=True, exist_ok=True)
input_root = Path("/kaggle/input")


def find_tonylica_dqi_dir() -> Path:
    return next(p for p in input_root.rglob("dqi") if p.is_dir() and "quantum-ai-32-85306-task-generators" in p.as_posix())


def load_register_map(dqi_dir: Path) -> tuple[dict[int, str], dict[int, str], list[str]]:
    """Parse REGISTER / APPEND_TO_REGISTER from decoder/registers.kmx.xz."""
    q_map: dict[int, str] = {}
    b_map: dict[int, str] = {}
    raw_headers = []
    with lzma.open(dqi_dir / "decoder/registers.kmx.xz", "rt", encoding="utf-8", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            raw_headers.append(s)
            parts = s.split()
            cmd = parts[0]
            # Format could be: REGISTER name q0 q1 ... or APPEND_TO_REGISTER name q0 ...
            if cmd in ("REGISTER", "APPEND_TO_REGISTER") and len(parts) >= 3:
                rname = parts[1]
                for idx, tok in enumerate(parts[2:]):
                    if tok.startswith("q") and tok[1:].isdigit():
                        q_map[int(tok[1:])] = f"{rname}[{idx}]" if len(parts) > 3 else rname
                    elif tok.startswith("b") and tok[1:].isdigit():
                        b_map[int(tok[1:])] = f"{rname}[{idx}]" if len(parts) > 3 else rname
    return q_map, b_map, raw_headers[:60]


def parse_kmx_line(line: str):
    parts = line.split()
    if not parts:
        return None
    op = parts[0]
    if op in ("APPEND_TO_REGISTER", "REGISTER", "INFO_TAG", "SEMANTIC", "ANNOTATION"):
        return ("META", op, line)
    cond = None
    args = parts[1:]
    if "if" in args:
        ci = args.index("if")
        cond = int(args[ci + 1][1:])
        args = args[:ci]
    qs = tuple(int(a[1:]) for a in args if a.startswith("q") and a[1:].isdigit())
    bs = tuple(int(a[1:]) for a in args if a.startswith("b") and a[1:].isdigit())
    return ("OP", op, qs, bs, cond)


def mask_to_regs(mask: int, q_map: dict[int, str], limit: int = 12) -> list[str]:
    regs = Counter()
    bits = []
    for q in range(900):
        if (mask >> q) & 1:
            bits.append(q)
            r = q_map.get(q, f"q{q}").split("[")[0]
            regs[r] += 1
    if (mask >> 900) & 1:
        regs["CONST1"] += 1
    return [f"{r}:{c}" for r, c in regs.most_common(limit)]


def inspect_pure_block(parsed_ops: list[tuple[str, tuple[int, ...]]], q_map: dict[int, str]) -> dict:
    CONST_BIT = 1 << 900
    state: dict[int, int] = {}
    prods: list[tuple[int, int, int]] = []
    touched = set()

    def get_s(q: int) -> int:
        if q not in state:
            state[q] = 1 << q
        return state[q]

    for k, qs in parsed_ops:
        for q in qs:
            touched.add(q)
        if k == "X":
            state[qs[0]] = get_s(qs[0]) ^ CONST_BIT
        elif k == "CX":
            state[qs[1]] = get_s(qs[1]) ^ get_s(qs[0])
        elif k == "SWAP":
            a, b = get_s(qs[0]), get_s(qs[1])
            state[qs[0]], state[qs[1]] = b, a
        elif k == "CCX":
            m1, m2 = get_s(qs[0]), get_s(qs[1])
            p_bit = 1 << (901 + len(prods))
            prods.append((m1, m2, qs[2]))
            state[qs[2]] = get_s(qs[2]) ^ p_bit

    n_ccx = len(prods)
    prod_mask_all = ((1 << n_ccx) - 1) << 901
    depth1 = sum(1 for m1, m2, _ in prods if ((m1 | m2) & prod_mask_all) == 0)

    in_mask = 0
    out_regs = Counter()
    out_qubits = []
    for q in sorted(touched):
        s = state.get(q, 1 << q)
        if s & prod_mask_all:
            out_qubits.append(q)
            out_regs[q_map.get(q, f"q{q}").split("[")[0]] += 1
    for m1, m2, _ in prods:
        in_mask |= (m1 | m2) & ((1 << 900) - 1)

    in_regs = mask_to_regs(in_mask, q_map, 20)

    # Check if purely depth1: decompose output polynomials over products!
    # Also check how many outputs have linear-independent product combinations, and check if Left forms or Right forms split into 12-bit words!
    left_reg_sets = Counter()
    right_reg_sets = Counter()
    tgt_regs = Counter()
    if depth1 == n_ccx:
        for m1, m2, tq in prods:
            lr = tuple(sorted(mask_to_regs(m1, q_map, 10)))
            rr = tuple(sorted(mask_to_regs(m2, q_map, 10)))
            left_reg_sets[lr] += 1
            right_reg_sets[rr] += 1
            tgt_regs[q_map.get(tq, f"q{tq}").split("[")[0]] += 1

    # For multi-depth blocks (like 70 in 03, 9142 in 03), compute depth layers of CCXs!
    layer_sizes = Counter()
    if depth1 < n_ccx:
        # Depth of each prod
        p_depth = [0] * n_ccx
        for i, (m1, m2, _) in enumerate(prods):
            pm = (m1 | m2) >> 901
            d = 1
            while pm:
                lsb = pm & -pm
                j = lsb.bit_length() - 1
                if p_depth[j] + 1 > d:
                    d = p_depth[j] + 1
                pm ^= lsb
            p_depth[i] = d
            layer_sizes[d] += 1

    # Check if two distinct CCXs write to the SAME final linear output or how outputs relate to prods
    return {
        "n_ccx": n_ccx,
        "is_depth1": (depth1 == n_ccx),
        "depth1_cnt": depth1,
        "layer_sizes": dict(sorted(layer_sizes.items())[:15]) if layer_sizes else None,
        "in_regs": in_regs,
        "out_regs": dict(out_regs),
        "out_qubits": [q_map.get(q, f"q{q}") for q in out_qubits[:40]],
        "tgt_regs": dict(tgt_regs) if tgt_regs else None,
        "top_left_reg_patterns": [(list(k), v) for k, v in left_reg_sets.most_common(6)],
        "top_right_reg_patterns": [(list(k), v) for k, v in right_reg_sets.most_common(6)],
    }


def main():
    t0 = time.time()
    dqi_dir = find_tonylica_dqi_dir()
    q_map, b_map, reg_headers = load_register_map(dqi_dir)
    print(f"Loaded register map: {len(q_map)} qubits, {len(b_map)} bits", flush=True)

    # Check ALL INFO_TAG / SEMANTIC / ANNOTATION lines across all stages!
    stages_cfg = json.loads((dqi_dir / "stages.json").read_text())
    stage_meta_tags = {}
    stage_summaries = {}

    for idx, st in enumerate(stages_cfg):
        if "kmx" not in st:
            continue
        sname = f"{idx:02d}_" + Path(st["kmx"]).name.replace(".kmx.xz", "")
        meta_tags = []
        blocks = []
        run_ops = []
        run_ccx = 0
        run_start = 0
        local_idx = 0

        # Also inspect context lines right before/after first 99-CCX and first 70-CCX in 03
        pre_post_99 = []
        pre_post_70 = []
        recent = []

        with lzma.open(dqi_dir / st["kmx"], "rt", encoding="utf-8", errors="replace") as f:
            for raw in f:
                s = raw.strip()
                p = parse_kmx_line(s)
                if p is None:
                    continue
                if p[0] == "META":
                    if p[1] not in ("REGISTER", "APPEND_TO_REGISTER"):
                        meta_tags.append((local_idx, s))
                    continue
                _, op, qs, bs, cond = p
                if op in ("CX", "X", "SWAP", "CCX") and cond is None and not bs:
                    if not run_ops:
                        run_start = local_idx
                    run_ops.append((op, qs))
                    if op == "CCX":
                        run_ccx += 1
                else:
                    if run_ccx > 0:
                        blocks.append((run_start, local_idx, run_ccx, run_ops))
                    run_ops = []
                    run_ccx = 0
                recent.append(f"{local_idx}: {s}")
                if len(recent) > 40:
                    recent.pop(0)
                local_idx += 1
        if run_ccx > 0:
            blocks.append((run_start, local_idx, run_ccx, run_ops))

        stage_meta_tags[sname] = {
            "count": len(meta_tags),
            "first_40": meta_tags[:40],
        }

        if idx in (3, 5, 7, 9, 11, 13):
            target_sizes = set()
            if idx == 3:
                target_sizes = {99, 70, 42, 25, 198, 1470, 1695, 2883, 2955, 9142}
            elif idx == 5:
                target_sizes = {70, 96, 652, 1477}
            elif idx == 7:
                target_sizes = {99, 70, 282, 714, 1505}
            elif idx == 9:
                target_sizes = {99, 70, 672, 798, 1302}
            elif idx == 11:
                target_sizes = {466, 672, 588, 504, 481, 415, 195}
            elif idx == 13:
                target_sizes = {99, 70, 42, 126, 25, 1218, 9141}

            inspected = {}
            for b0, b1, nccx, pops in blocks:
                if nccx in target_sizes and nccx not in inspected:
                    inspected[str(nccx)] = {
                        "range": [b0, b1],
                        "info": inspect_pure_block(pops, q_map),
                    }
            stage_summaries[sname] = inspected

    # Also translate the named registers of the key qubits in 07 Chien scan!
    chien_qubits = [571, 883, 559, 59, 587, 391, 897, 250, 501, 370, 584, 891, 98, 628, 5, 108, 330, 389, 63, 78, 438, 179, 115, 359, 738]
    chien_reg_names = {f"q{q}": q_map.get(q, f"q{q}") for q in chien_qubits}
    chien_bits = {f"b{b}": b_map.get(b, f"b{b}") for b in (51803, 54874, 54732, 49140, 49912)}

    # Check 07's 4,026 Chien iterations: inspect the first 3 iterations' BIT_INVERT / HMR / BIT_STORE0 / linear update matrices!
    # Also check how many 07 iterations share b51803 vs use separate bits!
    s07_path = dqi_dir / "decoder/field_2_to_root_1330_phase.kmx.xz"
    s07_cond_bits = Counter()
    s07_hmr_targets = Counter()
    s07_ccz_details = []
    with lzma.open(s07_path, "rt", encoding="utf-8", errors="replace") as f:
        for i, raw in enumerate(f):
            s = raw.strip()
            p = parse_kmx_line(s)
            if p is None or p[0] == "META":
                continue
            _, op, qs, bs, cond = p
            if cond is not None:
                s07_cond_bits[cond] += 1
            elif op == "PUSH_CONDITION" and bs:
                s07_cond_bits[bs[0]] += 1
            if op == "CCZ" and len(s07_ccz_details) < 15:
                s07_ccz_details.append((i, s, [q_map.get(q, f"q{q}") for q in qs], b_map.get(cond, f"b{cond}") if cond is not None else None))

    out = {
        "register_headers_sample": reg_headers,
        "n_mapped_qubits": len(q_map),
        "n_mapped_bits": len(b_map),
        "chien_reg_names": chien_reg_names,
        "chien_bit_names": chien_bits,
        "s07_top_cond_bits": [(b, b_map.get(b, f"b{b}"), cnt) for b, cnt in s07_cond_bits.most_common(15)],
        "s07_first_15_ccz": s07_ccz_details,
        "stage_meta_tags": stage_meta_tags,
        "stage_block_registers": stage_summaries,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (WORK / "inspect_summary.json").write_text(json.dumps(out, indent=2))
    print("DONE in", out["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    main()

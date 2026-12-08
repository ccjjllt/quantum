"""Comprehensive diagnostic + bit-packed trace extractor for c04bf1d0 (36Q invsqrt SOTA)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np

T0 = time.time()
INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
SOTA_SHA = "c04bf1d09ff7e51bede10680cdeef79e87781dfa5c179fa2bea34f28a4cafa87"
MAX_X = 3_133_452
WIDTH = 22


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_comp_dir() -> Path:
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        if "kickmix.so" in files:
            return Path(root).parent
    raise FileNotFoundError("kickmix.so not found under /kaggle/input")


def find_sota_invsqrt() -> Path:
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        if "invsqrt.kmb" in files:
            p = Path(root) / "invsqrt.kmb"
            if file_sha256(p) == SOTA_SHA:
                return p
        if "submission.zip" in files:
            zp = Path(root) / "submission.zip"
            try:
                with ZipFile(zp) as zf:
                    if "invsqrt.kmb" in zf.namelist():
                        data = zf.read("invsqrt.kmb")
                        if hashlib.sha256(data).hexdigest() == SOTA_SHA:
                            out = Path(tempfile.mkdtemp(prefix="sota_")) / "invsqrt.kmb"
                            out.write_bytes(data)
                            return out
            except Exception:
                pass
    raise FileNotFoundError(f"Could not locate invsqrt.kmb with sha {SOTA_SHA}")


def inspect_attached_generators() -> dict:
    info = {}
    for top in sorted(INPUT_ROOT.iterdir()):
        inv_files = []
        for root, _, files in os.walk(top, followlinks=True):
            for fn in files:
                full = Path(root) / fn
                rel = str(full.relative_to(top))
                if any(k in rel.lower() for k in ("invsqrt", "inv_sqrt", "thembones", "divider", "phaser", "newton")):
                    inv_files.append((rel, full.stat().st_size))
        if inv_files:
            info[top.name] = sorted(inv_files)
    return info


# ---------------------------------------------------------------------------
# Circuit parser
# ---------------------------------------------------------------------------

def parse_cond_expr(expr: str) -> tuple[tuple[int, bool], ...]:
    """Parse condition clause after 'if '. Returns tuple of (bit_id, inverted)."""
    expr = expr.strip()
    # Support single 'b123', '!b123', '~b123', or space/'&'-separated terms if any
    parts = [p.strip() for p in re.split(r"[&\s]+", expr) if p.strip()]
    out = []
    for p in parts:
        inv = False
        if p.startswith(("!", "~")):
            inv = True
            p = p[1:]
        assert p.startswith("b"), f"Unexpected condition token: {expr!r}"
        out.append((int(p[1:]), inv))
    return tuple(out)


def parse_circuit_lines(circuit) -> tuple[list[str], list[dict]]:
    regs = []
    ops = []
    cond_stack: list[tuple[tuple[int, bool], ...]] = []
    for raw in str(circuit).splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("REGISTER", "APPEND_TO_REGISTER")):
            regs.append(line)
            continue

        # Split inline ' if '
        inline_cond: tuple[tuple[int, bool], ...] = ()
        body = line
        if " if " in line:
            body, cstr = line.split(" if ", 1)
            inline_cond = parse_cond_expr(cstr)

        tokens = body.split()
        opcode = tokens[0]
        args = tokens[1:]

        if opcode == "PUSH_CONDITION":
            cond_stack.append(inline_cond)
            ops.append({
                "idx": len(ops),
                "raw": line,
                "op": opcode,
                "args": args,
                "inline_cond": inline_cond,
                "cond": tuple(c for frame in cond_stack for c in frame),
                "depth": len(cond_stack),
            })
            continue
        if opcode == "POP_CONDITION":
            cond_stack.pop()
            ops.append({
                "idx": len(ops),
                "raw": line,
                "op": opcode,
                "args": args,
                "inline_cond": (),
                "cond": tuple(c for frame in cond_stack for c in frame),
                "depth": len(cond_stack),
            })
            continue

        full_cond = tuple(c for frame in cond_stack for c in frame) + inline_cond
        # Deduplicate condition literals while preserving order
        seen_c = []
        for c in full_cond:
            if c not in seen_c:
                seen_c.append(c)
        ops.append({
            "idx": len(ops),
            "raw": line,
            "op": opcode,
            "args": args,
            "inline_cond": inline_cond,
            "cond": tuple(seen_c),
            "depth": len(cond_stack),
        })
    assert len(cond_stack) == 0, f"Unclosed PUSH_CONDITION: {cond_stack}"
    return regs, ops


def parse_q(tok: str) -> int:
    assert tok.startswith("q"), f"Expected qubit token, got {tok!r}"
    return int(tok[1:])


def parse_b(tok: str) -> int:
    assert tok.startswith("b"), f"Expected bit token, got {tok!r}"
    return int(tok[1:])


def parse_angle(tok: str) -> Fraction:
    # Handle Z_POW angle token (e.g., 0.25, 1/4, -3/8, decimal)
    return Fraction(tok)


def is_toffoli_like(op: str) -> bool:
    return op in ("CCX", "CCZ", "CSWAP")


def cond_prob(cond: tuple[tuple[int, bool], ...], bit_sources: dict[int, str]) -> float:
    """Exact execution probability assuming independent uniform HMR/R bits (or checks contradictions)."""
    if not cond:
        return 1.0
    by_b: dict[int, set[bool]] = defaultdict(set)
    for b, inv in cond:
        by_b[b].add(inv)
    for b, vals in by_b.items():
        if len(vals) > 1:
            return 0.0
    return 0.5 ** len(by_b)


# ---------------------------------------------------------------------------
# Bit-packed vectorized simulator (64 inputs per uint64 word)
# ---------------------------------------------------------------------------

def pack_xs(xs: np.ndarray, n_qubits: int, x_qubits: list[int]) -> np.ndarray:
    """Pack N inputs (N multiple of 64) into (n_qubits, N//64) uint64 array."""
    n = len(xs)
    assert n % 64 == 0
    w = n // 64
    xs_2d = xs.astype(np.uint64).reshape(w, 64)
    shifts = np.arange(64, dtype=np.uint64)
    q = np.zeros((n_qubits, w), dtype=np.uint64)
    for bit_i, qid in enumerate(x_qubits):
        bits = (xs_2d >> np.uint64(bit_i)) & np.uint64(1)
        q[qid] = (bits << shifts).sum(axis=1, dtype=np.uint64)
    return q


def unpack_bits(words: np.ndarray) -> np.ndarray:
    """Unpack (W,) uint64 into (W*64,) uint8."""
    shifts = np.arange(64, dtype=np.uint64)
    return ((words[:, None] >> shifts[None, :]) & np.uint64(1)).reshape(-1).astype(np.uint8)


def unpack_int(q: np.ndarray, reg_qubits: list[int]) -> np.ndarray:
    """Unpack integer register from bit-packed q."""
    n = q.shape[1] * 64
    out = np.zeros(n, dtype=np.uint64)
    for bit_i, qid in enumerate(reg_qubits):
        out |= unpack_bits(q[qid]).astype(np.uint64) << np.uint64(bit_i)
    return out


def eval_cond_scalar(cond: tuple[tuple[int, bool], ...], bvals: dict[int, int]) -> bool:
    for b, inv in cond:
        v = bvals.get(b, 0)
        if inv:
            v ^= 1
        if v == 0:
            return False
    return True


def run_bitpacked(
    ops: list[dict],
    q_init: np.ndarray,
    bvals: dict[int, int],
    *,
    start: int = 0,
    stop: int | None = None,
    track_phase_half: bool = True,
    record_zpow: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, Fraction, np.ndarray]]]:
    """
    Execute ops[start:stop] on bit-packed state q (copied from q_init) with fixed classical bits bvals.
    Note: HMR q b applies phase (-1)^(bvals[b] * q) and resets q=0 (assuming uniform bvals for classical trajectory).
    Also tracks any classical bit ops (CX/XOR/NOT on b) if present!
    """
    q = q_init.copy()
    w = q.shape[1]
    all_ones = np.full(w, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    phase_half = np.zeros(w, dtype=np.uint64)  # mod-2 half-turn phase (Z/CZ/CCZ/NEG/HMR)
    zpow_events = []
    if stop is None:
        stop = len(ops)

    # Local classical bit register starts at all 0; HMR sets bv[bid] = bvals.get(bid, 0)
    bv: dict[int, int] = {}

    for i in range(start, stop):
        rec = ops[i]
        op = rec["op"]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        cond = rec["cond"]
        if cond and not eval_cond_scalar(cond, bv):
            continue
        args = rec["args"]

        if op == "X":
            t = parse_q(args[0])
            q[t] ^= all_ones
        elif op == "CX":
            if args[0].startswith("q"):
                c, t = parse_q(args[0]), parse_q(args[1])
                q[t] ^= q[c]
            else:
                # Classical XOR/CX on b bits
                cb, tb = parse_b(args[0]), parse_b(args[1])
                bv[tb] = bv.get(tb, 0) ^ bv.get(cb, 0)
        elif op == "CCX":
            c1, c2, t = parse_q(args[0]), parse_q(args[1]), parse_q(args[2])
            q[t] ^= (q[c1] & q[c2])
        elif op == "SWAP":
            a, b = parse_q(args[0]), parse_q(args[1])
            tmp = q[a].copy()
            q[a] = q[b]
            q[b] = tmp
        elif op == "CSWAP":
            c, a, b = parse_q(args[0]), parse_q(args[1]), parse_q(args[2])
            diff = (q[a] ^ q[b]) & q[c]
            q[a] ^= diff
            q[b] ^= diff
        elif op == "NEG":
            if track_phase_half:
                phase_half ^= all_ones
        elif op == "Z":
            if track_phase_half:
                phase_half ^= q[parse_q(args[0])]
        elif op == "CZ":
            if track_phase_half:
                phase_half ^= (q[parse_q(args[0])] & q[parse_q(args[1])])
        elif op == "CCZ":
            if track_phase_half:
                phase_half ^= (q[parse_q(args[0])] & q[parse_q(args[1])] & q[parse_q(args[2])])
        elif op == "HMR":
            qa = parse_q(args[0])
            bid = parse_b(args[1])
            v = bvals.get(bid, 0)
            bv[bid] = v
            if track_phase_half and v:
                phase_half ^= q[qa]
            q[qa] = 0
        elif op == "R":
            qa = parse_q(args[0])
            q[qa] = 0
        elif op == "Z_POW":
            # kickmix syntax: Z_POW <exponent> q<id> OR Z_POW q<id> <exponent>
            if args[0].startswith("q"):
                qa = parse_q(args[0])
                ang = parse_angle(args[1])
            else:
                ang = parse_angle(args[0])
                qa = parse_q(args[1])
            if record_zpow:
                zpow_events.append((i, qa, ang, q[qa].copy()))
            # If Clifford Z_POW(1) = Z (avoid double-counting when record_zpow is True)
            if track_phase_half and (not record_zpow) and ang % 2 == 1:
                phase_half ^= q[qa]
        elif op in ("T", "T_DAG", "S", "S_DAG"):
            qa = parse_q(args[0])
            ang_map = {"T": Fraction(1, 4), "T_DAG": Fraction(-1, 4), "S": Fraction(1, 2), "S_DAG": Fraction(-1, 2)}
            if record_zpow:
                zpow_events.append((i, qa, ang_map[op], q[qa].copy()))
        elif op == "BIT_INVERT":
            tb = parse_b(args[0])
            bv[tb] = bv.get(tb, 0) ^ 1
        elif op == "C_XOR" or op == "XOR":
            # handle if classical op exists
            tb = parse_b(args[-1])
            val = 0
            for tok in args[:-1]:
                val ^= bv.get(parse_b(tok), 0)
            bv[tb] = val
        else:
            raise ValueError(f"Unhandled opcode at op {i}: {rec['raw']!r}")

    return q, phase_half, zpow_events


def build_stratified_inputs(n_train: int = 65536, n_val: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified sample of x in [1, MAX_X] covering all critical regimes."""
    rng = np.random.default_rng(20261201)
    chosen = set()
    # 1. All small x = 1..4096
    for x in range(1, 4097):
        chosen.add(x)
    # 2. Powers of 2 and +/- 32 neighbors, plus MAX_X - 0..255
    for k in range(12, 23):
        base = 1 << k
        for d in range(-32, 33):
            v = base + d
            if 1 <= v <= MAX_X:
                chosen.add(v)
    for v in range(MAX_X - 255, MAX_X + 1):
        chosen.add(v)
    # 3. Squares and square roots boundaries (where sqrt transitions)
    for s in range(64, 1771):
        sq = s * s
        for d in (-1, 0, 1):
            v = sq + d
            if 1 <= v <= MAX_X:
                chosen.add(v)
    # 4. Fill remaining n_train stratified across octaves
    need = n_train - len(chosen)
    assert need > 0
    octaves = []
    lo = 4097
    while lo <= MAX_X:
        hi = min(MAX_X, (lo << 1) - 1)
        octaves.append((lo, hi))
        lo = hi + 1
    per_oct = need // len(octaves)
    for lo, hi in octaves:
        pool = rng.integers(lo, hi + 1, size=per_oct * 3)
        added = 0
        for v in pool.tolist():
            if v not in chosen:
                chosen.add(v)
                added += 1
                if added >= per_oct:
                    break
    while len(chosen) < n_train:
        v = int(rng.integers(1, MAX_X + 1))
        chosen.add(v)
    xs_train = np.array(sorted(chosen), dtype=np.uint64)

    # Validation set disjoint from train
    val_set = set()
    while len(val_set) < n_val:
        batch = rng.integers(1, MAX_X + 1, size=(n_val - len(val_set)) * 2)
        for v in batch.tolist():
            if v not in chosen and v not in val_set:
                val_set.add(v)
                if len(val_set) >= n_val:
                    break
    xs_val = np.array(sorted(val_set), dtype=np.uint64)
    return xs_train, xs_val


def main() -> None:
    log("Locating competition kickmix and SOTA invsqrt.kmb...")
    comp_dir = find_comp_dir()
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km
    import importlib.util
    ver_path = None
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        if "verify_submission_invsqrt.py" in files:
            ver_path = Path(root) / "verify_submission_invsqrt.py"
            break
    assert ver_path is not None, "verify_submission_invsqrt.py not found under /kaggle/input"
    spec_mod = importlib.util.spec_from_file_location("verify_submission_invsqrt", str(ver_path))
    inv_ver = importlib.util.module_from_spec(spec_mod)
    sys.modules[spec_mod.name] = inv_ver
    spec_mod.loader.exec_module(inv_ver)
    log(f"Loaded verifier from {ver_path}")

    # 1. Generator sources already dumped in v3; just list quick counts
    gen_info = {}

    # 2. Load c04bf1d0
    kmb_path = find_sota_invsqrt()
    c = km.Circuit.from_file(str(kmb_path))
    x_reg_arr, scratch_arr = inv_ver.validate_registers(c, inv_ver.ProblemSpecInvSqrt.for_n_p(10))
    x_qubits = [int(str(q)[1:]) for q in x_reg_arr]
    n_qubits = c.num_qubits
    log(f"Loaded c04bf1d0: Q={n_qubits}, ops={len(c)}, x_qubits={x_qubits}")

    regs, ops = parse_circuit_lines(c)
    op_counts = Counter(r["op"] for r in ops)
    log(f"Op counts: {dict(op_counts)}")
    # Print sample lines for each opcode
    samples = {}
    for r in ops:
        if r["op"] not in samples:
            samples[r["op"]] = r["raw"]
    log(f"Sample op lines: {json.dumps(samples, indent=2)}")

    # Check all classical bit writers and readers
    hmr_sites = []  # (op_idx, qubit, bit_id, cond)
    bit_writers = defaultdict(list)
    bit_readers = defaultdict(list)
    for r in ops:
        op = r["op"]
        if op == "HMR":
            qa = parse_q(r["args"][0])
            bid = parse_b(r["args"][1])
            hmr_sites.append((r["idx"], qa, bid, r["cond"]))
            bit_writers[bid].append((r["idx"], op, r["raw"]))
        elif op == "BIT_INVERT":
            tb = parse_b(r["args"][0])
            bit_writers[tb].append((r["idx"], op, r["raw"]))
        elif op in ("C_XOR", "XOR") or (op == "CX" and r["args"][0].startswith("b")):
            tb = parse_b(r["args"][-1])
            bit_writers[tb].append((r["idx"], op, r["raw"]))
        for b, inv in r["cond"]:
            bit_readers[b].append((r["idx"], op, inv))

    # Print any non-HMR bit writers
    non_hmr_writers = {b: ws for b, ws in bit_writers.items() if any(w[1] != "HMR" for w in ws)}
    multi_writers = {b: ws for b, ws in bit_writers.items() if len(ws) > 1}
    unwritten_readers = sorted(set(bit_readers.keys()) - set(bit_writers.keys()))
    log(f"HMR count: {len(hmr_sites)}, distinct bits written: {len(bit_writers)}, "
        f"distinct bits read in conds: {len(bit_readers)}, "
        f"BIT_INVERT/non-HMR written bits: {len(non_hmr_writers)}, multi-writers: {len(multi_writers)}, "
        f"unwritten readers: {unwritten_readers[:20]}")
    for b in sorted(non_hmr_writers)[:10]:
        log(f"  derived bit b{b}: {non_hmr_writers[b][:4]}")

    # 3. Validate bit-packed simulator against official km.Simulator on 64 inputs
    log("Cross-checking bit-packed simulator vs official km.Simulator (both hmr=0 and random HMR)...")
    xs_chk = np.arange(1, 65, dtype=np.uint64)
    q_chk_init = pack_xs(xs_chk, n_qubits, x_qubits)
    q_chk_out, ph_half_0, zpow_chk = run_bitpacked(ops, q_chk_init, {}, record_zpow=True)
    x_restored = unpack_int(q_chk_out, x_qubits)
    assert np.array_equal(x_restored, xs_chk), "b=0 skeleton failed to restore x!"
    scratch_qubits = [q for q in range(n_qubits) if q not in set(x_qubits)]
    for sq in scratch_qubits:
        assert int(q_chk_out[sq].any()) == 0, f"b=0 skeleton left scratch q{sq} dirty!"
    # Also test random HMR transcript!
    rng_chk = np.random.default_rng(777)
    rand_hmr = {bid: int(rng_chk.integers(0, 2)) for _, _, bid, _ in hmr_sites}
    q_chk_r, ph_half_r, zpow_r = run_bitpacked(ops, q_chk_init, rand_hmr, record_zpow=True)
    assert np.array_equal(q_chk_r, q_chk_out), "Random HMR transcript did not preserve output state!"
    assert np.array_equal(ph_half_r, ph_half_0), "Random HMR transcript did not cancel half-turn phase!"
    assert all(np.array_equal(a[3], b[3]) for a, b in zip(zpow_chk, zpow_r)), "Random HMR altered Z_POW wire bits!"
    log("b=0 AND random-HMR transcripts both preserve x, scratch=|0>, Z_POW bits, and exact half-turn phase!")

    # Compare full phase (Z_POW + phase_half) on x=1..64 against km.Simulator!
    sim = km.Simulator(batch_size=64, debug_print=False, counting_operations=True, seed=12345)
    sim.clear_for_shot()
    sim.write_across_shots(x_reg_arr, inv_ver.to_bits(xs_chk, WIDTH))
    sim.do(c)
    MASK64 = (1 << 64) - 1
    our_phase_u64 = (unpack_bits(ph_half_0).astype(np.uint64) << np.uint64(63))
    for _, _, ang, bits_w in zpow_chk:
        u = np.uint64(inv_ver.half_turns_to_units(ang))
        our_phase_u64 = (our_phase_u64 + unpack_bits(bits_w).astype(np.uint64) * u) & np.uint64(MASK64)
    km_phase_u64 = np.array([inv_ver.half_turns_to_units(sim.read_shot_phase(i)) for i in range(64)], dtype=np.uint64)
    diff = (our_phase_u64 - km_phase_u64).view(np.int64)
    max_ulp = int(np.abs(diff).max())
    log(f"Bit-packed b=0 phase vs km.Simulator (random HMR) max diff: {max_ulp} units of 2^-64 turns")
    assert max_ulp <= 32, f"Phase mismatch vs km.Simulator! max_ulp={max_ulp}"
    log("Bit-packed simulator VERIFIED exact against official km.Simulator!")

    # 4. Exact classical DAG audit over 16,384 bit-packed random HMR transcripts!
    log("Simulating classical HMR + BIT_INVERT DAG on 16,384 transcripts...")
    n_mc_w = 256  # 16,384 transcripts
    n_mc = n_mc_w * 64
    rng_mc = np.random.default_rng(20261201)
    max_bit_id = max(max(bit_writers.keys(), default=0), max(bit_readers.keys(), default=0)) + 1
    hmr_bits_set = {bid for _, _, bid, _ in hmr_sites}
    # Pre-generate random uint64 words for each HMR bit
    hmr_rand_words = {bid: rng_mc.integers(0, 1 << 64, size=n_mc_w, dtype=np.uint64) for bid in hmr_bits_set}
    all_mc_ones = np.full(n_mc_w, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    cb_state = np.zeros((max_bit_id, n_mc_w), dtype=np.uint64)
    # Also track dependency sets: which primitive HMR bits each classical bit depends on!
    bit_deps: list[set[int]] = [set() for _ in range(max_bit_id)]
    op_prob = np.ones(len(ops), dtype=np.float64)
    op_hmr_deps: list[set[int]] = [set() for _ in range(len(ops))]

    def popcount_u64(arr: np.ndarray) -> int:
        # fast vectorized popcount via byte lookup
        return int(np.unpackbits(arr.view(np.uint8)).sum())

    for r in ops:
        i = r["idx"]
        op = r["op"]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        cond = r["cond"]
        if cond:
            mask = all_mc_ones.copy()
            deps = set()
            for cb, inv in cond:
                wvec = cb_state[cb]
                mask &= (~wvec) if inv else wvec
                deps |= bit_deps[cb]
            op_prob[i] = popcount_u64(mask) / n_mc
            op_hmr_deps[i] = deps
        else:
            mask = all_mc_ones
            op_prob[i] = 1.0
        if op == "HMR":
            bid = parse_b(r["args"][1])
            # If HMR is conditional, only overwrites on mask; usually unconditional
            if cond:
                cb_state[bid] = (cb_state[bid] & (~mask)) | (hmr_rand_words[bid] & mask)
                bit_deps[bid] = bit_deps[bid] | op_hmr_deps[i] | {bid}
            else:
                cb_state[bid] = hmr_rand_words[bid]
                bit_deps[bid] = {bid}
        elif op == "BIT_INVERT":
            tb = parse_b(r["args"][0])
            cb_state[tb] ^= mask
            if cond:
                bit_deps[tb] = bit_deps[tb] | op_hmr_deps[i]

    # Now summarize Toffoli costs BOTH by raw condition bit AND by primitive HMR bit!
    uncond_toff = []
    uncond_ccz = []
    cond_ccz = []
    bit_toff_cost = defaultdict(float)      # direct condition bit -> sum op_prob
    bit_ops_map = defaultdict(list)
    hmr_toff_cost = defaultdict(float)      # primitive HMR bit -> sum op_prob of all Toffolis depending on it
    hmr_toff_ops = defaultdict(list)
    total_exp_toff = 0.0
    always_on_toff = 0.0

    for r in ops:
        i = r["idx"]
        for b, _ in r["cond"]:
            bit_ops_map[b].append(i)
        if is_toffoli_like(r["op"]):
            p = float(op_prob[i])
            total_exp_toff += p
            if not r["cond"] or (len(op_hmr_deps[i]) == 0 and p == 1.0):
                always_on_toff += p
                if not r["cond"]:
                    uncond_toff.append(r)
                    if r["op"] == "CCZ":
                        uncond_ccz.append(r)
            else:
                if r["op"] == "CCZ":
                    cond_ccz.append(r)
                for b, _ in r["cond"]:
                    bit_toff_cost[b] += p
                for h in op_hmr_deps[i]:
                    hmr_toff_cost[h] += p
                    hmr_toff_ops[h].append(i)

    # Compute exact marginal saving when each primitive HMR bit h is forced to 0 (holding others random)!
    # Fast: for top primitive HMR bits with hmr_toff_cost > 0, check delta!
    hmr_to_idx = {bid: idx for idx, _, bid, _ in hmr_sites}
    hmr_to_q = {bid: qa for _, qa, bid, _ in hmr_sites}
    log(f"MC-verified expected Toffolis/shot (16,384 transcripts): {total_exp_toff:.4f} (expected ~1435.00)")
    log(f"  Unconditional (no cond) Toffolis: {len(uncond_toff)} (CCZ: {len(uncond_ccz)}, CCX: {sum(1 for r in uncond_toff if r['op']=='CCX')}, CSWAP: {sum(1 for r in uncond_toff if r['op']=='CSWAP')})")
    log(f"  Always-on (incl. const BIT_INVERT) Toffolis: {always_on_toff:.1f}")
    log(f"  Conditional (depends on >=1 HMR) Toffolis/shot: {total_exp_toff - always_on_toff:.4f}")
    log(f"  Conditional CCZ ops: {len(cond_ccz)} (exp T/shot: {sum(float(op_prob[r['idx']]) for r in cond_ccz):.4f})")
    log(f"  Distinct primitive HMR bits driving >=1 Toffoli: {len(hmr_toff_cost)}")
    log(f"  Distinct raw cond bits driving >=1 Toffoli: {len(bit_toff_cost)}")

    # Build primitive HMR summary sorted by total downstream Toffoli cost
    hmr_summary = []
    for h, cost in sorted(hmr_toff_cost.items(), key=lambda kv: -kv[1]):
        t_idxs = hmr_toff_ops[h]
        # Which other primitive HMR bits share Toffoli ops with h?
        co_h = sorted({oh for idx in t_idxs for oh in op_hmr_deps[idx] if oh != h})
        # Count exclusive Toffolis (only depend on h!)
        excl_cost = sum(float(op_prob[idx]) for idx in t_idxs if op_hmr_deps[idx] == {h})
        hmr_summary.append({
            "hmr_bit": h,
            "hmr_idx": hmr_to_idx.get(h, -1),
            "hmr_q": hmr_to_q.get(h, -1),
            "downstream_toff": round(cost, 4),
            "exclusive_toff": round(excl_cost, 4),
            "n_toff_ops": len(t_idxs),
            "first_toff": min(t_idxs),
            "last_toff": max(t_idxs),
            "co_hmr": co_h,
            "toff_breakdown": dict(Counter(ops[idx]["op"] for idx in t_idxs)),
        })

    log("Top 50 PRIMITIVE HMR bits by downstream Toffoli cost:")
    for item in hmr_summary[:50]:
        log(f"  HMR b{item['hmr_bit']:4d} @{item['hmr_idx']:5d}(q{item['hmr_q']:2d}): "
            f"down={item['downstream_toff']:7.3f} excl={item['exclusive_toff']:7.3f} T/shot | "
            f"ops={item['n_toff_ops']:3d} [{item['first_toff']:5d}..{item['last_toff']:5d}] "
            f"co_hmr={len(item['co_hmr']):2d} {item['co_hmr'][:5]} {item['toff_breakdown']}")

    # Also summarize direct condition bits (like b517 or b2124)
    bit_summary = []
    for b, cost in sorted(bit_toff_cost.items(), key=lambda kv: -kv[1]):
        op_idxs = bit_ops_map[b]
        t_ops = [r for r in ops if any(cb == b for cb, _ in r["cond"]) and is_toffoli_like(r["op"])]
        hmr_idx = bit_writers[b][0][0] if b in bit_writers else -1
        is_hmr = b in hmr_bits_set
        hmr_q = hmr_to_q.get(b, -1)
        co_bits = sorted({cb for r in ops if any(x == b for x, _ in r["cond"]) for cb, _ in r["cond"] if cb != b})
        mut_ops = [r["idx"] for r in ops if any(cb == b for cb, _ in r["cond"]) and r["op"] in ("X", "CX", "CCX", "SWAP", "CSWAP", "HMR", "R")]
        bit_summary.append({
            "bit": b,
            "is_hmr": is_hmr,
            "hmr_deps": sorted(bit_deps[b]),
            "exp_toff": round(cost, 4),
            "n_toff_ops": len(t_ops),
            "n_total_ops": len(op_idxs),
            "n_mut_ops": len(mut_ops),
            "first_write": hmr_idx,
            "hmr_q": hmr_q,
            "first_use": min(op_idxs),
            "last_use": max(op_idxs),
            "span": max(op_idxs) - min(op_idxs) + 1,
            "co_bits": co_bits,
            "toff_breakdown": dict(Counter(r["op"] for r in t_ops)),
        })

    log("Top 30 DIRECT condition bits (HMR or BIT_INVERT) by exp Toffoli cost:")
    for item in bit_summary[:30]:
        log(f"  b{item['bit']:4d} ({'HMR' if item['is_hmr'] else 'DER'}): {item['exp_toff']:7.3f} T/shot | "
            f"toff={item['n_toff_ops']:3d} mut={item['n_mut_ops']:3d} write@{item['first_write']:5d} "
            f"use=[{item['first_use']:5d}..{item['last_use']:5d}] deps={item['hmr_deps'][:5]} {item['toff_breakdown']}")

    # Regional Toffoli histogram (every 1000 ops)
    log("Regional Toffoli profile (bins of 1000 ops):")
    bins = defaultdict(lambda: [0.0, 0.0, 0])  # [always_on_T, cond_T, zpow_cnt]
    for r in ops:
        bk = (r["idx"] // 1000) * 1000
        if is_toffoli_like(r["op"]):
            p = float(op_prob[r["idx"]])
            if len(op_hmr_deps[r["idx"]]) == 0:
                bins[bk][0] += p
            else:
                bins[bk][1] += p
        elif r["op"] == "Z_POW":
            bins[bk][2] += 1
    for bk in sorted(bins):
        u, cd, zp = bins[bk]
        if u + cd + zp > 0:
            log(f"  ops {bk:5d}..{bk+999:5d}: uncond={u:6.1f}  cond={cd:7.3f}  tot={u+cd:7.3f}  zpow={zp}")

    # 5. Audit Z_POW rotations and FULL-DOMAIN exact phase margin (all 3,133,452 inputs!)
    log("Auditing Z_POW rotations and exact 3,133,452-input phase margin...")
    zpow_ops_meta = []
    for r in ops:
        if r["op"] == "Z_POW":
            if r["args"][0].startswith("q"):
                qa, ang = parse_q(r["args"][0]), parse_angle(r["args"][1])
            else:
                ang, qa = parse_angle(r["args"][0]), parse_q(r["args"][1])
            cls = inv_ver.z_pow_class(ang)
            zpow_ops_meta.append({
                "idx": r["idx"],
                "op": r["op"],
                "q": qa,
                "angle_str": str(ang),
                "angle_float": float(ang),
                "class": cls,
                "cond": r["cond"],
            })
        elif r["op"] in ("T", "T_DAG", "S", "S_DAG"):
            ang_map = {"T": Fraction(1, 4), "T_DAG": Fraction(-1, 4), "S": Fraction(1, 2), "S_DAG": Fraction(-1, 2)}
            qa = parse_q(r["args"][0])
            ang = ang_map[r["op"]]
            zpow_ops_meta.append({
                "idx": r["idx"],
                "op": r["op"],
                "q": qa,
                "angle_str": str(ang),
                "angle_float": float(ang),
                "class": inv_ver.z_pow_class(ang),
                "cond": r["cond"],
            })
    log(f"Total Z_POW ops: {len(zpow_ops_meta)} | by class: {dict(Counter(z['class'] for z in zpow_ops_meta))}")
    for zm in zpow_ops_meta:
        log(f"  op {zm['idx']:5d}: q{zm['q']:2d} ang={zm['angle_str']} ({zm['angle_float']:+.12f}) [{zm['class']}] cond={zm['cond']}")

    # Run b=0 skeleton on ALL 3,133,452 inputs in chunks of 65,536 to inspect exact error vs tol(x)!
    all_xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
    target_all, tol_all = inv_ver.reference_values(inv_ver.ProblemSpecInvSqrt.for_n_p(10), all_xs)
    # Pad to multiple of 64
    pad = (-len(all_xs)) % 64
    xs_padded = np.concatenate([all_xs, np.ones(pad, dtype=np.uint64)])
    n_rot = sum(1 for z in zpow_ops_meta if z["class"] == "rotation")
    rot_indices = [k for k, z in enumerate(zpow_ops_meta) if z["class"] == "rotation"]
    log(f"Simulating ALL {MAX_X:,} inputs (b=0 skeleton) in bit-packed chunks...")
    # Pre-split ops at last Z_POW + 1? Wait: we can stop right after last Z_POW if no phase gates after it,
    # NO — run full ops to be 100% sure all NEG/Z/CZ/CCZ phase gates are included!
    err_all = np.zeros(MAX_X, dtype=np.int64)
    rot_mask_all = np.zeros(MAX_X, dtype=np.uint64)  # pack 33 rotation bits per x!
    chunk_sz = 65536
    for s in range(0, len(xs_padded), chunk_sz):
        e = min(s + chunk_sz, len(xs_padded))
        real_e = min(e, MAX_X)
        cnt = real_e - s
        q0 = pack_xs(xs_padded[s:e], n_qubits, x_qubits)
        _, ph0, zevs = run_bitpacked(ops, q0, {}, record_zpow=True)
        ph_u64 = (unpack_bits(ph0)[:cnt].astype(np.uint64) << np.uint64(63))
        rmask = np.zeros(cnt, dtype=np.uint64)
        rot_bit = 0
        for z_i, (_, _, ang, bw) in enumerate(zevs):
            bvec = unpack_bits(bw)[:cnt].astype(np.uint64)
            u = np.uint64(inv_ver.half_turns_to_units(ang))
            ph_u64 = (ph_u64 + bvec * u) & np.uint64(MASK64)
            if zpow_ops_meta[z_i]["class"] == "rotation":
                rmask |= (bvec << np.uint64(rot_bit))
                rot_bit += 1
        err = (ph_u64 - target_all[s:real_e]).view(np.int64)
        err_all[s:real_e] = err
        rot_mask_all[s:real_e] = rmask

    used_all = np.abs(err_all).view(np.uint64)
    margin_all = tol_all.astype(np.int64) - used_all.astype(np.int64)
    ratios_all = used_all / tol_all.astype(np.float64)
    min_margin = int(margin_all.min())
    min_margin_x = int(np.argmin(margin_all)) + 1
    worst_ratio_idx = int(np.argmax(ratios_all))
    worst_ratio = float(ratios_all[worst_ratio_idx])
    worst_ratio_x = worst_ratio_idx + 1
    eps = math.pi * min_margin / (2**64) / n_rot
    rot_t_eq = n_rot * inv_ver.rotation_t_count(eps) / 4.0
    log(f"FULL-DOMAIN PHASE CHECK (3,133,452 inputs):")
    log(f"  min_margin       = {min_margin} (units of 2^-64 turns) at x={min_margin_x} (tol={int(tol_all[min_margin_x-1])}, |err|={int(used_all[min_margin_x-1])}, ratio={ratios_all[min_margin_x-1]:.6f})")
    log(f"  worst_ratio      = {worst_ratio:.8f} at x={worst_ratio_x} (tol={int(tol_all[worst_ratio_x-1])}, margin={int(margin_all[worst_ratio_x-1])})")
    log(f"  tol(max_x)       = {int(tol_all[-1])} (upper bound on min_margin!)")
    log(f"  ratio min_margin / tol(max_x) = {min_margin / float(tol_all[-1]):.6f} (bits lost = {math.log2(float(tol_all[-1]) / max(min_margin, 1)):.3f})")
    log(f"  eps = {eps:.6e}, n_rot={n_rot}, rot_t_eq={rot_t_eq:.6f} Toffoli-eq/shot")
    # Print top 15 tightest margins (by absolute margin) and top 15 by ratio
    tight_abs = np.argsort(margin_all)[:15]
    log("  Top 15 tightest ABSOLUTE margins (tol - |err|):")
    for idx in tight_abs:
        x = int(idx) + 1
        log(f"    x={x:7d}: margin={int(margin_all[idx]):10d} tol={int(tol_all[idx]):10d} err={int(err_all[idx]):+11d} ratio={ratios_all[idx]:.6f}")
    # Count unique 33-bit rotation patterns!
    uniq_masks = np.unique(rot_mask_all)
    log(f"  Distinct 33-bit rotation wire patterns across 3,133,452 inputs: {len(uniq_masks):,}")

    # 6. Build stratified 65,536 train + 16,384 val inputs & trace ALL distinct wire states + 36Q occupancy!
    log("Building stratified 65,536 train + 16,384 val inputs...")
    xs_train, xs_val = build_stratified_inputs(65536, 16384)
    xs_both = np.concatenate([xs_train, xs_val])  # 81,920 inputs = 1,280 uint64 words
    n_train_w = len(xs_train) // 64  # 1024
    n_val_w = len(xs_val) // 64      # 256
    n_both_w = n_train_w + n_val_w   # 1280

    q_state = pack_xs(xs_both, n_qubits, x_qubits)
    all_ones = np.full(n_both_w, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    # Deduplicate wire states by exact sha256 of the 81,920-bit vector (10 KB each)
    # state_id 0 = constant 0, state_id 1 = constant 1
    state_hash_to_id: dict[bytes, int] = {}
    state_vecs: list[np.ndarray] = []

    def intern_state(vec: np.ndarray) -> int:
        key = hashlib.blake2b(vec.tobytes(), digest_size=16).digest()
        sid = state_hash_to_id.get(key)
        if sid is None:
            sid = len(state_vecs)
            state_hash_to_id[key] = sid
            state_vecs.append(vec.copy())
        return sid

    zero_vec = np.zeros(n_both_w, dtype=np.uint64)
    SID_ZERO = intern_state(zero_vec)
    SID_ONE = intern_state(all_ones)
    assert SID_ZERO == 0 and SID_ONE == 1

    cur_sids = [intern_state(q_state[qi]) for qi in range(n_qubits)]
    init_sids = list(cur_sids)

    # Record event stream: (op_idx_after, qubit, new_sid)
    events = []  # (cut_idx, qubit, new_sid) where cut_idx = op_idx + 1
    # Also track live occupancy (qubit != constant-0)
    live_count = np.zeros(len(ops) + 1, dtype=np.int32)
    live_count[0] = sum(1 for sid in cur_sids if sid != SID_ZERO)

    # Also track unconditional CCX uncompute candidates (wire becomes SID_ZERO after unconditional CCX/CX/X)
    # and unconditional CCZ / conditional CCZ targets!
    uncond_ccz_targets = []  # (op_idx, qa, qb, qc, sid_a, sid_b, sid_c)
    cond_ccz_targets = []    # (op_idx, qa, qb, qc, sid_a, sid_b, sid_c, cond_bits)
    zero_reset_events = []   # (op_idx, op, q_target, prev_sid)

    # Also track wire states at the exact moment of every HMR (before reset!)
    hmr_wire_sids = {}  # bit_id -> (op_idx, q, sid_before_hmr)

    log("Tracing b=0 skeleton across all 35,471 ops to intern distinct wire states...")
    bv_skel: dict[int, int] = {}
    for i, r in enumerate(ops):
        op = r["op"]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            live_count[i + 1] = live_count[i]
            continue
        cond = r["cond"]
        args = r["args"]

        # Record conditional CCZ state IDs on b=0 skeleton
        if op == "CCZ" and cond and len(op_hmr_deps[i]) > 0:
            qa, qb, qc = parse_q(args[0]), parse_q(args[1]), parse_q(args[2])
            cond_ccz_targets.append((i, qa, qb, qc, cur_sids[qa], cur_sids[qb], cur_sids[qc], sorted(op_hmr_deps[i])))

        if cond and not eval_cond_scalar(cond, bv_skel):
            live_count[i + 1] = live_count[i]
            continue

        if op == "BIT_INVERT":
            tb = parse_b(args[0])
            bv_skel[tb] = bv_skel.get(tb, 0) ^ 1
        elif op == "X":
            t = parse_q(args[0])
            prev = cur_sids[t]
            q_state[t] ^= all_ones
            ns = intern_state(q_state[t])
            if ns != prev:
                cur_sids[t] = ns
                events.append((i + 1, t, ns))
                if ns == SID_ZERO:
                    zero_reset_events.append((i, op, t, prev))
        elif op == "CX":
            if args[0].startswith("q"):
                c_, t = parse_q(args[0]), parse_q(args[1])
                prev = cur_sids[t]
                q_state[t] ^= q_state[c_]
                ns = intern_state(q_state[t])
                if ns != prev:
                    cur_sids[t] = ns
                    events.append((i + 1, t, ns))
                    if ns == SID_ZERO:
                        zero_reset_events.append((i, op, t, prev))
        elif op == "CCX":
            c1, c2, t = parse_q(args[0]), parse_q(args[1]), parse_q(args[2])
            prev = cur_sids[t]
            q_state[t] ^= (q_state[c1] & q_state[c2])
            ns = intern_state(q_state[t])
            if ns != prev:
                cur_sids[t] = ns
                events.append((i + 1, t, ns))
                if ns == SID_ZERO:
                    zero_reset_events.append((i, op, t, prev))
        elif op == "SWAP":
            a, b = parse_q(args[0]), parse_q(args[1])
            q_state[a], q_state[b] = q_state[b].copy(), q_state[a].copy()
            cur_sids[a], cur_sids[b] = cur_sids[b], cur_sids[a]
            events.append((i + 1, a, cur_sids[a]))
            events.append((i + 1, b, cur_sids[b]))
        elif op == "CSWAP":
            c_, a, b = parse_q(args[0]), parse_q(args[1]), parse_q(args[2])
            diff = (q_state[a] ^ q_state[b]) & q_state[c_]
            q_state[a] ^= diff
            q_state[b] ^= diff
            for t in (a, b):
                ns = intern_state(q_state[t])
                if ns != cur_sids[t]:
                    cur_sids[t] = ns
                    events.append((i + 1, t, ns))
        elif op == "CCZ":
            qa, qb, qc = parse_q(args[0]), parse_q(args[1]), parse_q(args[2])
            uncond_ccz_targets.append((i, qa, qb, qc, cur_sids[qa], cur_sids[qb], cur_sids[qc]))
        elif op == "HMR":
            qa = parse_q(args[0])
            bid = parse_b(args[1])
            bv_skel[bid] = 0
            hmr_wire_sids[bid] = (i, qa, cur_sids[qa])
            if cur_sids[qa] != SID_ZERO:
                q_state[qa] = 0
                cur_sids[qa] = SID_ZERO
                events.append((i + 1, qa, SID_ZERO))
        elif op == "R":
            qa = parse_q(args[0])
            if cur_sids[qa] != SID_ZERO:
                q_state[qa] = 0
                cur_sids[qa] = SID_ZERO
                events.append((i + 1, qa, SID_ZERO))
        live_count[i + 1] = sum(1 for sid in cur_sids if sid != SID_ZERO)

    log(f"Distinct non-trivial wire states across 35,471 ops: {len(state_vecs):,} (events: {len(events):,})")
    log(f"Unconditional CCX/CX/X zero-reset events: {len(zero_reset_events)} "
        f"(by op: {dict(Counter(e[1] for e in zero_reset_events))})")

    # 7. Occupancy profile analysis (36Q -> 35Q)
    occ_hist = Counter(live_count.tolist())
    log(f"36Q live occupancy histogram: {dict(sorted(occ_hist.items()))}")
    # Find contiguous intervals where live_count == 36
    peaks36 = []
    in_pk = False
    pk_s = 0
    for idx in range(len(live_count)):
        if live_count[idx] == 36 and not in_pk:
            in_pk = True
            pk_s = idx
        elif live_count[idx] < 36 and in_pk:
            in_pk = False
            peaks36.append((pk_s, idx))
    if in_pk:
        peaks36.append((pk_s, len(live_count)))
    log(f"Number of 36-qubit peak intervals: {len(peaks36)}, total ops at 36Q: {sum(e-s for s,e in peaks36)}")
    for k, (ps, pe) in enumerate(peaks36[:30]):
        t_in = sum(float(op_prob[j]) for j in range(ps, min(pe, len(ops))) if is_toffoli_like(ops[j]["op"]))
        ent = ops[ps - 1]["raw"] if ps > 0 else "START"
        ex = ops[pe - 1]["raw"] if pe - 1 < len(ops) else "END"
        log(f"  Peak {k:2d}: ops [{ps:5d}, {pe:5d}) len={pe-ps:5d} exp_T={t_in:7.2f} | enter={ent} | exit={ex}")

    # 8. Extract exact phase-repair truth vectors f_h(x) for ALL primitive HMR bits driving >=1 Toffoli!
    log(f"Extracting exact phase-repair truth vectors for {len(hmr_summary)} primitive HMR bits...")
    q_init_both = pack_xs(xs_both, n_qubits, x_qubits)
    q_base, ph_base, _ = run_bitpacked(ops, q_init_both, {}, record_zpow=False)

    target_names = []
    target_meta = []
    target_vecs = []

    for item in hmr_summary:
        h = item["hmr_bit"]
        q1, ph1, _ = run_bitpacked(ops, q_init_both, {h: 1}, record_zpow=False)
        val_same = bool(np.array_equal(q1, q_base))
        ph_diff_total = ph1 ^ ph_base
        total_cancelled = not bool(ph_diff_total.any())

        hmr_info = hmr_wire_sids.get(h)
        if hmr_info is not None:
            hmr_op, hmr_q, hmr_sid = hmr_info
            f_vec = ph_diff_total ^ state_vecs[hmr_sid]
        else:
            f_vec = ph_diff_total.copy()

        f_nonzero = bool(f_vec.any())
        item["val_invariant_h1"] = val_same
        item["total_phase_cancelled_h1"] = total_cancelled
        item["f_nonzero_h1"] = f_nonzero

        if f_nonzero:
            target_names.append(f"hmr_b{h}")
            target_meta.append({
                "kind": "hmr_repair",
                "bit": h,
                "exp_toff": item["downstream_toff"],
                "excl_toff": item["exclusive_toff"],
                "hmr_idx": item["hmr_idx"],
                "first_use": item["first_toff"],
                "last_use": item["last_toff"],
                "co_bits": item["co_hmr"],
                "val_invariant": val_same,
                "total_cancelled": total_cancelled,
            })
            target_vecs.append(f_vec)

    log(f"Extracted {len(target_vecs)} primitive HMR phase targets.")
    for item in hmr_summary[:40]:
        log(f"  HMR STATUS b{item['hmr_bit']:4d} (down={item['downstream_toff']:6.3f}, excl={item['exclusive_toff']:6.3f}): "
            f"val_inv={item.get('val_invariant_h1')} cancelled={item.get('total_phase_cancelled_h1')} "
            f"f_nz={item.get('f_nonzero_h1')} co={item['co_hmr'][:5]}")

    # Also add ALL unconditional CCZ targets and ALL conditional CCZ targets!
    for op_idx, qa, qb, qc, sa, sb, sc in uncond_ccz_targets:
        f_vec = state_vecs[sa] & state_vecs[sb] & state_vecs[sc]
        if f_vec.any():
            target_names.append(f"uccz_{op_idx}")
            target_meta.append({
                "kind": "uncond_ccz",
                "op_idx": op_idx,
                "qs": [qa, qb, qc],
                "exp_toff": 1.0,
                "hmr_idx": -1,  # unconditional: can repay at ANY cut 0..N!
            })
            target_vecs.append(f_vec)

    for op_idx, qa, qb, qc, sa, sb, sc, cbits in cond_ccz_targets:
        f_vec = state_vecs[sa] & state_vecs[sb] & state_vecs[sc]
        if f_vec.any():
            p = 0.5 ** len(set(cbits))
            max_hmr = max((bit_writers[cb][0][0] if cb in bit_writers else -1) for cb in cbits)
            target_names.append(f"cccz_{op_idx}")
            target_meta.append({
                "kind": "cond_ccz",
                "op_idx": op_idx,
                "qs": [qa, qb, qc],
                "bits": cbits,
                "exp_toff": p,
                "hmr_idx": max_hmr,
            })
            target_vecs.append(f_vec)

    # Also identify multi-Toffoli unconditional uncompute chains returning scratch wires to |0>
    # Group consecutive unconditional ops / backwards dependencies? Even simpler:
    # Record every wire state right BEFORE an unconditional CCX that reduces its live state to SID_ZERO
    # AND check if it's part of a CCX chain!
    ccx_zero_resets = [e for e in zero_reset_events if e[1] == "CCX"]
    log(f"Unconditional CCX zero-reset events: {len(ccx_zero_resets)}")
    for op_idx, op, qt, prev_sid in ccx_zero_resets:
        target_names.append(f"uzero_{op_idx}_q{qt}")
        target_meta.append({
            "kind": "uncond_ccx_zero",
            "op_idx": op_idx,
            "q": qt,
            "prev_sid": prev_sid,
            "hmr_idx": op_idx,
        })
        target_vecs.append(state_vecs[prev_sid])

    # 9. Quick check: how many co-existing pairs (sid_a, sid_b) exist across ALL cuts?
    log("Counting unique co-existing (sid_a, sid_b) pairs across all 35,471 cuts...")
    cur = list(init_sids)
    ev_by_cut = defaultdict(list)
    for cut, qi, ns in events:
        ev_by_cut[cut].append((qi, ns))
    # Track earliest cut each state and each pair appears, AND latest cut!
    state_first_cut = {}
    state_last_cut = {}
    pair_first_cut = {}  # (min_sid, max_sid) -> (first_cut, qa, qb)
    pair_last_cut = {}

    for qi, sid in enumerate(cur):
        if sid > 1:
            state_first_cut[sid] = (0, qi)
            state_last_cut[sid] = (0, qi)
    for i1 in range(n_qubits):
        s1 = cur[i1]
        if s1 <= 1:
            continue
        for i2 in range(i1 + 1, n_qubits):
            s2 = cur[i2]
            if s2 <= 1 or s1 == s2:
                continue
            pk = (s1, s2) if s1 < s2 else (s2, s1)
            if pk not in pair_first_cut:
                pair_first_cut[pk] = (0, i1, i2)
            pair_last_cut[pk] = (0, i1, i2)

    for cut in sorted(ev_by_cut):
        changed = []
        for qi, ns in ev_by_cut[cut]:
            cur[qi] = ns
            changed.append((qi, ns))
            if ns > 1:
                if ns not in state_first_cut:
                    state_first_cut[ns] = (cut, qi)
                state_last_cut[ns] = (cut, qi)
        for qi, ns in changed:
            if ns <= 1:
                continue
            for qj in range(n_qubits):
                if qj == qi:
                    continue
                sj = cur[qj]
                if sj <= 1 or sj == ns:
                    continue
                pk = (ns, sj) if ns < sj else (sj, ns)
                if pk not in pair_first_cut:
                    pair_first_cut[pk] = (cut, qi, qj)
                pair_last_cut[pk] = (cut, qi, qj)

    log(f"Unique non-trivial single wire states: {len(state_first_cut):,}")
    log(f"Unique co-existing wire state pairs:   {len(pair_first_cut):,}")

    # 10. Save compact diagnostic JSON and bit-packed .npz for Colab T4 GPU!
    report = {
        "sota_sha256": SOTA_SHA,
        "num_qubits": n_qubits,
        "num_ops": len(ops),
        "x_qubits": x_qubits,
        "op_counts": dict(op_counts),
        "expected_toffolis_analytical": total_exp_toff,
        "uncond_toffoli_count": len(uncond_toff),
        "cond_toffoli_exp": total_exp_toff - len(uncond_toff),
        "uncond_ccz_count": len(uncond_ccz),
        "cond_ccz_count": len(cond_ccz),
        "num_distinct_wire_states": len(state_vecs),
        "num_unique_coexisting_pairs": len(pair_first_cut),
        "phase_audit": {
            "n_rot": n_rot,
            "min_margin": min_margin,
            "min_margin_x": min_margin_x,
            "worst_ratio": worst_ratio,
            "worst_ratio_x": worst_ratio_x,
            "tol_max_x": int(tol_all[-1]),
            "eps": eps,
            "rot_t_eq": rot_t_eq,
            "unique_rot_patterns": int(len(uniq_masks)),
        },
        "zpow_ops": zpow_ops_meta,
        "occupancy_hist": {str(k): int(v) for k, v in sorted(occ_hist.items())},
        "peaks36": [{"start": s, "end": e, "len": e - s} for s, e in peaks36],
        "hmr_summary": hmr_summary,
        "bit_summary": bit_summary,
        "target_meta": target_meta,
        "target_names": target_names,
        "attached_generators": gen_info,
    }
    (WORK_DIR / "diag_report.json").write_text(json.dumps(report, indent=2))
    log(f"Saved diag_report.json ({(WORK_DIR / 'diag_report.json').stat().st_size:,} bytes)")

    # Save bit-packed trace .npz (compressed! Keep size small for fast download to Colab)
    # Note: 1280 uint64 words = 10 KB per state. If ~8000 states -> ~80 MB uncompressed (~30-50 MB compressed).
    # Let's check size and save train (1024 words = 65536 inputs) + val (256 words = 16384 inputs) cleanly.
    state_mat = np.stack(state_vecs, axis=0)  # (S, 1280) uint64
    target_mat = np.stack(target_vecs, axis=0) if target_vecs else np.zeros((0, n_both_w), dtype=np.uint64)
    ev_arr = np.array(events, dtype=np.int32)  # (E, 3)

    # Also save compact pair table: (P, 5) int32 = [s1, s2, first_cut, last_cut, (qa<<6)|qb_first]
    pair_keys = sorted(pair_first_cut.keys())
    pair_arr = np.zeros((len(pair_keys), 7), dtype=np.int32)
    for idx_p, (s1, s2) in enumerate(pair_keys):
        fc, fqa, fqb = pair_first_cut[(s1, s2)]
        lc, lqa, lqb = pair_last_cut[(s1, s2)]
        pair_arr[idx_p] = [s1, s2, fc, fqa, fqb, lc, (lqa << 8) | lqb]

    # Also save state first/last cut table
    st_cuts = np.full((len(state_vecs), 4), -1, dtype=np.int32)  # [first_cut, first_q, last_cut, last_q]
    for sid, (fc, fq) in state_first_cut.items():
        lc, lq = state_last_cut[sid]
        st_cuts[sid] = [fc, fq, lc, lq]

    npz_path = WORK_DIR / "invsqrt_trace_65536.npz"
    np.savez_compressed(
        npz_path,
        xs_train=xs_train,
        xs_val=xs_val,
        n_train_w=np.int32(n_train_w),
        n_val_w=np.int32(n_val_w),
        init_sids=np.array(init_sids, dtype=np.int32),
        events=ev_arr,
        state_vecs=state_mat,
        state_cuts=st_cuts,
        pairs=pair_arr,
        target_vecs=target_mat,
    )
    log(f"Saved {npz_path.name} ({npz_path.stat().st_size / 1e6:.2f} MB) | "
        f"states={state_mat.shape}, targets={target_mat.shape}, pairs={pair_arr.shape}")

    # Also save full-domain Z_POW rotation patterns + errors for instant phaser LP optimization!
    # Check unique (rot_mask, sign/err) or save compressed rot_mask_all (uint64) + err_all (int64)
    # Wait: 3.13M * 8 bytes * 2 = 50 MB raw; even better, save unique masks + tightest x per mask!
    log("Computing compressed per-pattern bounds for phaser LP...")
    # Wait: for any angle perturbation delta_theta (33 reals), the new phase is:
    #   err_new(x) = err_old(x) + sum_k b_k(x) * delta_theta_k  (mod 1 turn)
    # For fixed b(x) = mask, the constraint |err_old(x) + delta(mask)| + M <= tol(x)
    # holds for ALL x sharing that mask iff:
    #   delta(mask) + M <= min_{x in mask} (tol(x) - err_old(x))  = U(mask)
    #  -delta(mask) + M <= min_{x in mask} (tol(x) + err_old(x))  = L(mask)
    # THAT REDUCES 3,133,452 CONSTRAINTS TO AT MOST 2 * |unique_masks| EXACT CONSTRAINTS!
    order = np.argsort(rot_mask_all, kind="mergesort")
    smasks = rot_mask_all[order]
    serr = err_all[order]
    stol = tol_all[order].astype(np.int64)
    u_diff = stol - serr  # delta + M <= u_diff
    l_diff = stol + serr  # -delta + M <= l_diff
    change = np.flatnonzero(np.concatenate(([True], smasks[1:] != smasks[:-1])))
    uniq_m = smasks[change]
    min_u = np.minimum.reduceat(u_diff, change)
    min_l = np.minimum.reduceat(l_diff, change)
    log(f"Exact phaser LP reduction: {MAX_X:,} inputs -> {len(uniq_m):,} unique 33-bit patterns!")

    # Quick baseline check: can we ALREADY improve min_margin on the EXISTING 33 rotations using scipy HiGHS LP?!
    try:
        from scipy.optimize import linprog
        # Check LP feasibility / optimal M on existing 33 rotations!
        # Wait: if len(uniq_m) is small (< 200,000), solve directly; if larger, use cutting-plane LP!
        # Variables: [delta_0..delta_32, M] (in units of 2^-64 turns, scaled by 1e-9 for numerical stability)
        scale = float(tol_all[-1])  # ~ 2^29.2 ~ 6e8
        U_s = min_u.astype(np.float64) / scale
        L_s = min_l.astype(np.float64) / scale
        # Build cutting plane loop starting with 4096 tightest patterns
        tight_idx = np.argsort(np.minimum(U_s, L_s))[:4096]
        active = set(tight_idx.tolist())
        # Add some spread across masks
        step = max(1, len(uniq_m) // 4096)
        active.update(range(0, len(uniq_m), step))
        active_arr = np.array(sorted(active), dtype=np.int64)
        shifts = np.arange(n_rot, dtype=np.uint64)

        def build_bits(idxs):
            return ((uniq_m[idxs, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float64)

        c_obj = np.zeros(n_rot + 1, dtype=np.float64)  # [delta_0..32, M] (no free global phase!)
        c_obj[-1] = -1.0  # maximize M
        bounds = [(-1e6, 1e6)] * n_rot + [(0.0, 2.0)]

        for it in range(15):
            B = build_bits(active_arr)
            ones = np.ones((len(active_arr), 1), dtype=np.float64)
            #  B @ d + M <= U_s
            # -B @ d + M <= L_s
            A_ub = np.vstack([
                np.hstack([B, ones]),
                np.hstack([-B, ones]),
            ])
            b_ub = np.concatenate([U_s[active_arr], L_s[active_arr]])
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            if not res.success:
                log(f"  LP iter {it} failed: {res.message}")
                break
            sol = res.x
            d_vec = sol[:n_rot]
            M_lp = sol[-1]
            # Evaluate exact violation on ALL uniq_m in chunks
            worst_viol = -1e18
            new_idx = []
            min_m_all = 1e18
            for cs in range(0, len(uniq_m), 100000):
                ce = min(cs + 100000, len(uniq_m))
                Bc = ((uniq_m[cs:ce, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float64)
                delta = Bc @ d_vec
                m_u = U_s[cs:ce] - delta
                m_l = L_s[cs:ce] + delta
                m_both = np.minimum(m_u, m_l)
                cur_min = float(m_both.min())
                if cur_min < min_m_all:
                    min_m_all = cur_min
                viol = M_lp - m_both
                bad = np.flatnonzero(viol > 1e-7)
                if len(bad):
                    top_bad = bad[np.argsort(-viol[bad])[:512]]
                    new_idx.extend((cs + top_bad).tolist())
                    worst_viol = max(worst_viol, float(viol[top_bad[0]]))
            log(f"  33-rot absolute-margin LP (c=0) iter {it}: active={len(active_arr)} M_lp={M_lp*scale:.1f} "
                f"true_min_margin={min_m_all*scale:.1f} (baseline={min_margin}) viol={worst_viol:.3e}")
            if not new_idx:
                eps_new = math.pi * (min_m_all * scale) / (2**64) / n_rot
                rot_t_new = n_rot * inv_ver.rotation_t_count(eps_new) / 4.0
                log(f"  >>> CONVERGED 33-ROT LP (c=0)! min_margin: {min_margin} -> {min_m_all*scale:.1f} "
                    f"({(min_m_all*scale)/max(min_margin,1):.3f}x) | rot_t_eq: {rot_t_eq:.4f} -> {rot_t_new:.4f} "
                    f"(delta = {rot_t_new - rot_t_eq:+.4f} T-eq/shot, cost delta = {36*(rot_t_new - rot_t_eq):+.2f})!")
                (WORK_DIR / "lp33_delta.json").write_text(json.dumps({
                    "d_units_2m64": (d_vec * scale).tolist(),
                    "min_margin_new": float(min_m_all * scale),
                    "min_margin_old": int(min_margin),
                    "rot_t_new": float(rot_t_new),
                    "rot_t_old": float(rot_t_eq),
                }, indent=2))
                break
            active.update(new_idx)
            active_arr = np.array(sorted(active), dtype=np.int64)
    except Exception as ex:
        log(f"  LP check exception: {ex}")

    np.savez_compressed(
        WORK_DIR / "phaser_patterns.npz",
        uniq_m=uniq_m,
        min_u=min_u,
        min_l=min_l,
        tol_max_x=np.int64(tol_all[-1]),
    )
    log(f"Saved phaser_patterns.npz ({(WORK_DIR / 'phaser_patterns.npz').stat().st_size / 1e6:.2f} MB)")
    log("ALL DIAGNOSTICS COMPLETE!")


if __name__ == "__main__":
    main()

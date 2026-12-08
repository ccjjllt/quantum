"""Deep X-ray of c04bf1d0:
1. Exact gate listings of b548, b1262, b1403, b1613, b1615, b520, b1315, b1354.
2. Scan ALL 1,207 unconditional CCX and 54 CSWAP gates for:
   - Instantaneous GF(2)-affine redundancy (a & b in span(1, q_0..q_35) at that cut -> 0 Toffolis!!)
   - Same-target shared-control CCX factoring (CCX a b t + CCX a c t -> 1 CCX!)
   - Duplicate/recomputed AND products (a & b already live on another wire q_d -> 0 Toffolis!)
   - Compute-only-for-phase / dead-uncompute patterns in ops 27,000..35,471!
3. Group all 303 36Q-occupancy peaks by region & inspect exact 35Q feasibility.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

T0 = time.time()
INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
SOTA_SHA = "c04bf1d09ff7e51bede10680cdeef79e87781dfa5c179fa2bea34f28a4cafa87"
MAX_X = 3_133_452


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_comp_and_sota():
    comp_dir = ver_path = sota_path = None
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        if "kickmix.so" in files:
            comp_dir = Path(root).parent
        if "verify_submission_invsqrt.py" in files:
            ver_path = Path(root) / "verify_submission_invsqrt.py"
        if sota_path is None and "invsqrt.kmb" in files:
            p = Path(root) / "invsqrt.kmb"
            if file_sha256(p) == SOTA_SHA:
                sota_path = p
        if sota_path is None and "submission.zip" in files:
            zp = Path(root) / "submission.zip"
            try:
                with ZipFile(zp) as zf:
                    if "invsqrt.kmb" in zf.namelist():
                        data = zf.read("invsqrt.kmb")
                        if hashlib.sha256(data).hexdigest() == SOTA_SHA:
                            out = Path(tempfile.mkdtemp(prefix="sota_")) / "invsqrt.kmb"
                            out.write_bytes(data)
                            sota_path = out
            except Exception:
                pass
    assert comp_dir and ver_path and sota_path
    return comp_dir, ver_path, sota_path


def parse_cond(expr: str):
    out = []
    for p in re.split(r"[&\s]+", expr.strip()):
        if not p:
            continue
        inv = p.startswith(("!", "~"))
        if inv:
            p = p[1:]
        out.append((int(p[1:]), inv))
    return tuple(out)


def parse_circuit(circuit):
    regs, ops = [], []
    stack = []
    for raw in str(circuit).splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("REGISTER", "APPEND_TO_REGISTER")):
            regs.append(line)
            continue
        ic = ()
        body = line
        if " if " in line:
            body, cstr = line.split(" if ", 1)
            ic = parse_cond(cstr)
        toks = body.split()
        op, args = toks[0], toks[1:]
        if op == "PUSH_CONDITION":
            stack.append(ic)
            ops.append({"idx": len(ops), "raw": line, "op": op, "args": args, "cond": tuple(c for f in stack for c in f)})
            continue
        if op == "POP_CONDITION":
            stack.pop()
            ops.append({"idx": len(ops), "raw": line, "op": op, "args": args, "cond": tuple(c for f in stack for c in f)})
            continue
        fc = tuple(c for f in stack for c in f) + ic
        ops.append({"idx": len(ops), "raw": line, "op": op, "args": args, "cond": fc})
    return regs, ops


def pq(t: str) -> int:
    return int(t[1:])


def pb(t: str) -> int:
    return int(t[1:])


def eval_cond(cond, bv) -> bool:
    for b, inv in cond:
        v = bv.get(b, 0) ^ (1 if inv else 0)
        if v == 0:
            return False
    return True


def pack_xs(xs: np.ndarray, n_q: int, x_qs: list[int]) -> np.ndarray:
    w = len(xs) // 64
    xs_2d = xs.astype(np.uint64).reshape(w, 64)
    sh = np.arange(64, dtype=np.uint64)
    q = np.zeros((n_q, w), dtype=np.uint64)
    for bi, qid in enumerate(x_qs):
        q[qid] = (((xs_2d >> np.uint64(bi)) & np.uint64(1)) << sh).sum(axis=1, dtype=np.uint64)
    return q


def in_gf2_span(basis_rows: list[np.ndarray], target: np.ndarray) -> tuple[bool, list[int]]:
    """Exact GF(2) span test over 37 vectors (1 + 36 wires) on W uint64 words (fast: ~0.05ms!)."""
    # Build small echelon basis of basis_rows (<= 37 rows)
    pivs = []  # (pw, pb, vec, mask_int)
    for idx, row in enumerate(basis_rows):
        v = row.copy()
        m = 1 << idx
        for pw, pb_, bv, bm in pivs:
            if (int(v[pw]) >> pb_) & 1:
                v ^= bv
                m ^= bm
        nz = np.flatnonzero(v)
        if len(nz):
            pw = int(nz[0])
            pb_ = int((int(v[pw]) & -int(v[pw])).bit_length() - 1)
            pivs.append((pw, pb_, v, m))
    t = target.copy()
    tm = 0
    for pw, pb_, bv, bm in pivs:
        if (int(t[pw]) >> pb_) & 1:
            t ^= bv
            tm ^= bm
    if not t.any():
        return True, [i for i in range(len(basis_rows)) if (tm >> i) & 1]
    return False, []


def main():
    comp_dir, ver_path, sota_path = find_comp_and_sota()
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km
    spec_mod = importlib.util.spec_from_file_location("verify_submission_invsqrt", str(ver_path))
    inv_ver = importlib.util.module_from_spec(spec_mod)
    sys.modules[spec_mod.name] = inv_ver
    spec_mod.loader.exec_module(inv_ver)

    c = km.Circuit.from_file(str(sota_path))
    x_reg_arr, _ = inv_ver.validate_registers(c, inv_ver.ProblemSpecInvSqrt.for_n_p(10))
    x_qs = [int(str(q)[1:]) for q in x_reg_arr]
    n_q = c.num_qubits
    regs, ops = parse_circuit(c)
    log(f"Loaded c04bf1d0: Q={n_q}, ops={len(ops)}")

    # 1. Exact full gate listings of key micro-blocks!
    windows = [
        ("b548_div2_nested", 13095, 13160),
        ("b568_div2_nested", 13312, 13380),
        ("b520_cccz11503", 11480, 11510),
        ("b1262", 22303, 22360),
        ("b1403", 24260, 24295),
        ("b1613", 31875, 31925),
        ("b1615", 32177, 32215),
    ]
    for label, s, e in windows:
        log(f"\n=== WINDOW {label} [{s}..{e}] ===")
        for i in range(s, min(e, len(ops))):
            log(f"  {i:5d}: {ops[i]['raw']}")

    # 2. Scan ALL 1,207 unconditional CCX and 54 CSWAP gates on 8,192 diverse inputs (128 uint64 words)!
    log("\n=== Scanning ALL 1,207 unconditional CCX + 54 CSWAP for instantaneous GF(2)-affine redundancy ===")
    rng = np.random.default_rng(20261201)
    xs = np.unique(np.concatenate([
        np.arange(1, 2049, dtype=np.uint64),
        rng.integers(1, MAX_X + 1, size=8192, dtype=np.uint64),
    ]))[:8192]
    q = pack_xs(xs, n_q, x_qs)
    ones = np.full(q.shape[1], np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    bv = {}

    affine_ccx_hits = []
    affine_cswap_hits = []
    # Track linear-equivalence of live wires + check if ANY CCX product a & b is in instantaneous affine span!
    # Also check consecutive/nearby CCXs with same target & shared control (ignoring CX/X on other wires)!
    cswap_regions = []
    uncond_ccx_by_target = defaultdict(list)

    # Also build global map of ALL wire states seen so far (hash -> (cut, q)) to check duplicate ANDs!
    seen_and_prods = defaultdict(list)  # blake2b(a&b) -> list of (op_idx, a, b, t)

    for i, r in enumerate(ops):
        op = r["op"]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        cond = r["cond"]
        if cond and not eval_cond(cond, bv):
            continue
        args = r["args"]
        if op == "BIT_INVERT":
            bv[pb(args[0])] = bv.get(pb(args[0]), 0) ^ 1
        elif op == "X":
            q[pq(args[0])] ^= ones
        elif op == "CX":
            q[pq(args[1])] ^= q[pq(args[0])]
        elif op == "CCX":
            a, b, t = pq(args[0]), pq(args[1]), pq(args[2])
            prod = q[a] & q[b]
            if not cond:
                # Check instantaneous affine span of (1, q[0..35] excluding t)!
                # Note: excluding t so we can implement t ^= lin(other_wires) with 0-Toffoli CX/X!
                basis = [ones] + [q[qi] for qi in range(n_q) if qi != t]
                q_map = [-1] + [qi for qi in range(n_q) if qi != t]
                ok, idxs = in_gf2_span(basis, prod)
                if ok:
                    affine_ccx_hits.append((i, r["raw"], [q_map[k] for k in idxs]))
                h = hashlib.blake2b(prod.tobytes(), digest_size=12).digest()
                seen_and_prods[h].append((i, a, b, t))
                uncond_ccx_by_target[t].append((i, a, b))
            q[t] ^= prod
        elif op == "SWAP":
            a, b = pq(args[0]), pq(args[1])
            q[a], q[b] = q[b].copy(), q[a].copy()
        elif op == "CSWAP":
            c_, a, b = pq(args[0]), pq(args[1]), pq(args[2])
            diff = (q[a] ^ q[b]) & q[c_]
            if not cond:
                cswap_regions.append((i, r["raw"], bool(diff.any()), bool(q[c_].any()), bool((q[a] ^ q[b]).any())))
                basis = [ones] + [q[qi] for qi in range(n_q) if qi not in (a, b)]
                ok, idxs = in_gf2_span(basis, diff)
                if ok:
                    affine_cswap_hits.append((i, r["raw"], idxs))
            q[a] ^= diff
            q[b] ^= diff
        elif op == "HMR":
            qa, bid = pq(args[0]), pb(args[1])
            bv[bid] = 0
            q[qa] = 0

    log(f"Instantaneous affine-redundant unconditional CCXs: {len(affine_ccx_hits)}!!")
    for hit in affine_ccx_hits[:30]:
        log(f"  AFFINE CCX HIT: {hit}")
    log(f"Instantaneous affine-redundant unconditional CSWAPs: {len(affine_cswap_hits)}!!")
    for hit in affine_cswap_hits[:10]:
        log(f"  AFFINE CSWAP HIT: {hit}")

    # Check duplicate AND products (same exact Boolean function computed >= 2 times by unconditional CCX!)
    dup_prods = [v for v in seen_and_prods.values() if len(v) >= 2]
    log(f"Unconditional CCX identical AND products computed >=2 times: {len(dup_prods)} groups "
        f"(total redundant occurrences: {sum(len(v)-1 for v in dup_prods)}, "
        f"max group size: {max((len(v) for v in dup_prods), default=0)})")
    # Check how many are forward vs backward (symmetric compute/uncompute) vs SAME half!
    same_half_dups = [v for v in dup_prods if (v[-1][0] < 12000) or (v[0][0] > 12000 and v[-1][0] - v[0][0] < 5000)]
    log(f"  Same-half/nearby duplicate ANDs (<5000 ops apart): {len(same_half_dups)} groups!")
    for grp in same_half_dups[:20]:
        log(f"    DUP AND: {grp}")

    # Summarize CSWAP locations!
    log(f"\nCSWAP locations ({len(cswap_regions)} total):")
    cswap_bins = Counter((x[0] // 500) * 500 for x in cswap_regions)
    for bk, cnt in sorted(cswap_bins.items()):
        log(f"  ops {bk:5d}..{bk+499:5d}: {cnt} CSWAPs")

    # 3. Inspect Peak-36Q regions: bin the 3,834 ops at live_count == 36 by 1000-op region!
    log("\n=== 36-Qubit Occupancy Peak Breakdown (where do all 303 peaks live?) ===")
    q2 = pack_xs(xs[:256], n_q, x_qs)
    ones2 = np.full(q2.shape[1], np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    bv2 = {}
    pk_by_bin = Counter()
    pk_len_hist = Counter()
    in_pk = False
    pk_s = 0
    for i, r in enumerate(ops):
        op = r["op"]
        if op not in ("PUSH_CONDITION", "POP_CONDITION"):
            cond = r["cond"]
            if not (cond and not eval_cond(cond, bv2)):
                args = r["args"]
                if op == "BIT_INVERT":
                    bv2[pb(args[0])] = bv2.get(pb(args[0]), 0) ^ 1
                elif op == "X":
                    q2[pq(args[0])] ^= ones2
                elif op == "CX":
                    q2[pq(args[1])] ^= q2[pq(args[0])]
                elif op == "CCX":
                    q2[pq(args[2])] ^= (q2[pq(args[0])] & q2[pq(args[1])])
                elif op == "SWAP":
                    a, b = pq(args[0]), pq(args[1])
                    q2[a], q2[b] = q2[b].copy(), q2[a].copy()
                elif op == "CSWAP":
                    c_, a, b = pq(args[0]), pq(args[1]), pq(args[2])
                    d = (q2[a] ^ q2[b]) & q2[c_]
                    q2[a] ^= d
                    q2[b] ^= d
                elif op == "HMR":
                    qa, bid = pq(args[0]), pb(args[1])
                    bv2[bid] = 0
                    q2[qa] = 0
        lc = sum(1 for qi in range(n_q) if q2[qi].any())
        if lc == 36:
            pk_by_bin[(i // 1000) * 1000] += 1
            if not in_pk:
                in_pk = True
                pk_s = i
        else:
            if in_pk:
                in_pk = False
                pk_len_hist[i - pk_s] += 1
    for bk, cnt in sorted(pk_by_bin.items()):
        log(f"  ops {bk:5d}..{bk+999:5d}: {cnt:4d} ops at 36Q")
    log(f"Top peak durations (len: count): {sorted(pk_len_hist.items(), key=lambda x: -x[1])[:15]}")
    log(f"Longest peaks (len: count): {sorted(pk_len_hist.items(), key=lambda x: -x[0])[:10]}")
    log("XRAY DONE!")


if __name__ == "__main__":
    main()

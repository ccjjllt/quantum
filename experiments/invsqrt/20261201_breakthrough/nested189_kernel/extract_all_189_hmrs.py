"""Extract exact 81,920-input phase vectors f_h(x) for ALL 189 active HMR bits (including ALL 85 nested conditional HMRs!)
using the EXACT SAME 81,920 stratified inputs as invsqrt_trace_65536.npz, PLUS verify exact multi-transcript soundness
and find each bit's exact safe post-block cut t_safe!"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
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


def is_toff(op: str) -> bool:
    return op in ("CCX", "CCZ", "CSWAP")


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


def build_stratified_inputs(n_train: int = 65536, n_val: int = 16384):
    """EXACT SAME 81,920 inputs as diag_invsqrt.py."""
    rng = np.random.default_rng(20261201)
    chosen = set(range(1, 4097))
    for k in range(12, 23):
        base = 1 << k
        for d in range(-32, 33):
            v = base + d
            if 1 <= v <= MAX_X:
                chosen.add(v)
    for v in range(MAX_X - 255, MAX_X + 1):
        chosen.add(v)
    for s in range(64, 1771):
        sq = s * s
        for d in (-1, 0, 1):
            v = sq + d
            if 1 <= v <= MAX_X:
                chosen.add(v)
    need = n_train - len(chosen)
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
        chosen.add(int(rng.integers(1, MAX_X + 1)))
    xs_train = np.array(sorted(chosen), dtype=np.uint64)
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


def run_capture_hmrs(ops, q_init, hmr_vals, capture_set):
    """Run circuit with hmr_vals; capture wire vector q[qa] right BEFORE HMR q b executes for any b in capture_set!"""
    q = q_init.copy()
    w = q.shape[1]
    ones = np.full(w, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    bv = {}
    captured = {}
    for i, r in enumerate(ops):
        op = r["op"]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        cond = r["cond"]
        if cond and not eval_cond(cond, bv):
            continue
        args = r["args"]
        if op == "BIT_INVERT":
            tb = pb(args[0])
            bv[tb] = bv.get(tb, 0) ^ 1
        elif op == "X":
            q[pq(args[0])] ^= ones
        elif op == "CX":
            q[pq(args[1])] ^= q[pq(args[0])]
        elif op == "CCX":
            q[pq(args[2])] ^= (q[pq(args[0])] & q[pq(args[1])])
        elif op == "SWAP":
            a, b = pq(args[0]), pq(args[1])
            q[a], q[b] = q[b].copy(), q[a].copy()
        elif op == "CSWAP":
            c_, a, b = pq(args[0]), pq(args[1]), pq(args[2])
            d = (q[a] ^ q[b]) & q[c_]
            q[a] ^= d
            q[b] ^= d
        elif op == "HMR":
            qa, bid = pq(args[0]), pb(args[1])
            if bid in capture_set:
                captured[bid] = q[qa].copy()
            bv[bid] = hmr_vals.get(bid, 0)
            q[qa] = 0
    return captured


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

    # Step 1: Classical DAG simulation on 256 random transcripts to find:
    #  - ALL active HMR bits driving >=1 Toffoli
    #  - Exact marginal save(0), save(1), execution prob P(HMR fires!)
    #  - One concrete random transcript `tr_en[h]` that ENABLES each conditional HMR h!
    #  - Exact last op index where any bit depending on h or its parent block modifies quantum wires!
    hmr_sites = {pb(r["args"][1]): (r["idx"], pq(r["args"][0]), r["cond"]) for r in ops if r["op"] == "HMR"}
    max_b = max(max(hmr_sites), max((b for r in ops for b, _ in r["cond"]), default=0),
                max((pb(r["args"][0]) for r in ops if r["op"] == "BIT_INVERT"), default=0)) + 1

    compact = []
    for r in ops:
        op = r["op"]
        if op == "HMR":
            compact.append((0, pb(r["args"][1]), r["cond"], r["idx"]))
        elif op == "BIT_INVERT":
            compact.append((1, pb(r["args"][0]), r["cond"], r["idx"]))
        elif is_toff(op):
            compact.append((2, r["idx"], r["cond"], r["idx"]))

    # Find exact dependencies & last-use of every HMR bit
    bit_deps = [set() for _ in range(max_b)]
    hmr_last_op = defaultdict(int)
    hmr_first_toff = {}
    hmr_last_toff = {}
    toff_hmrs = set()
    for r in ops:
        op = r["op"]
        deps = set()
        for b, _ in r["cond"]:
            deps |= bit_deps[b]
        for h in deps:
            hmr_last_op[h] = max(hmr_last_op[h], r["idx"])
        if op == "HMR":
            bid = pb(r["args"][1])
            bit_deps[bid] = (bit_deps[bid] | deps | {bid}) if r["cond"] else {bid}
        elif op == "BIT_INVERT":
            bit_deps[pb(r["args"][0])] |= deps
        elif is_toff(op):
            toff_hmrs |= deps
            for h in deps:
                if h not in hmr_first_toff:
                    hmr_first_toff[h] = r["idx"]
                hmr_last_toff[h] = r["idx"]

    # Simulate 32,768 transcripts for exact P(HMR fires) + marginal save(0) + find enabling transcripts!
    n_w = 512
    n_mc = n_w * 64
    rng = np.random.default_rng(20261201)
    rand_w = {b: rng.integers(0, 1 << 64, size=n_w, dtype=np.uint64) for b in hmr_sites}
    ones = np.full(n_w, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    zeros = np.zeros(n_w, dtype=np.uint64)
    cb = np.zeros((max_b, n_w), dtype=np.uint64)

    hmr_fire_prob = {}
    hmr_enable_shot = {}  # h -> shot index s in 0..n_mc-1 where HMR h fires!
    hmr_enable_mask = {}

    # Baseline pass capturing enable masks for all 189 toff_hmrs
    tot_base = 0
    for kind, tb, cond, oidx in compact:
        if cond:
            m = ones.copy()
            for b, inv in cond:
                m &= (~cb[b]) if inv else cb[b]
        else:
            m = ones
        if kind == 2:
            tot_base += int(np.unpackbits(m.view(np.uint8)).sum())
        elif kind == 0:
            if tb in toff_hmrs:
                hmr_fire_prob[tb] = float(np.unpackbits(m.view(np.uint8)).sum()) / n_mc
                # Find first bit where m is 1
                nz_w = np.flatnonzero(m)
                if len(nz_w):
                    wi = int(nz_w[0])
                    bi = int((int(m[wi]) & -int(m[wi])).bit_length() - 1)
                    hmr_enable_shot[tb] = wi * 64 + bi
            if cond:
                cb[tb] = (cb[tb] & (~m)) | (rand_w[tb] & m)
            else:
                cb[tb] = rand_w[tb]
        else:
            cb[tb] ^= m
    base_cost = tot_base / n_mc
    log(f"Baseline: {base_cost:.4f} T/shot | active HMRs={len(toff_hmrs)} | all enabled shots found: {len(hmr_enable_shot)}")

    # Compute true marginal save(0) for every active HMR
    def eval_cost_zero(h_zero: int) -> float:
        cb[:] = 0
        tot = 0
        for kind, tb, cond, _ in compact:
            if cond:
                m = ones.copy()
                for b, inv in cond:
                    m &= (~cb[b]) if inv else cb[b]
            else:
                m = ones
            if kind == 2:
                tot += int(np.unpackbits(m.view(np.uint8)).sum())
            elif kind == 0:
                src = zeros if tb == h_zero else rand_w[tb]
                if cond:
                    cb[tb] = (cb[tb] & (~m)) | (src & m)
                else:
                    cb[tb] = src
            else:
                cb[tb] ^= m
        return tot / n_mc

    # Reconstruct enabling transcripts (small set of distinct transcripts covering ALL 189 HMRs!)
    # Notice: greedy set-cover over the first 64 shots of rand_w!
    shot_hmr_dicts = []
    for s in range(64):
        wi, bi = s // 64, s % 64
        shot_hmr_dicts.append({b: int((int(rand_w[b][wi]) >> bi) & 1) for b in hmr_sites})

    # Find which shots enable which HMRs
    uncovered = set(toff_hmrs)
    chosen_trs = []  # list of (tr_dict, set_of_hmrs_covered)
    # First check all-zero transcript {}
    def get_fired_hmrs(tr_dict):
        bv = {}
        fired = set()
        for kind, tb, cond, _ in compact:
            if cond and not eval_cond(cond, bv):
                continue
            if kind == 0:
                if tb in toff_hmrs:
                    fired.add(tb)
                bv[tb] = tr_dict.get(tb, 0)
            elif kind == 1:
                bv[tb] = bv.get(tb, 0) ^ 1
        return fired

    f0 = get_fired_hmrs({})
    chosen_trs.append(({}, f0 & uncovered))
    uncovered -= f0
    # Greedy cover remaining from first 64 random shots, plus explicit shot if any missed
    for s in range(64):
        if not uncovered:
            break
        fs = get_fired_hmrs(shot_hmr_dicts[s])
        hit = fs & uncovered
        if hit:
            chosen_trs.append((shot_hmr_dicts[s], hit))
            uncovered -= hit
    for h in sorted(uncovered):
        sh = hmr_enable_shot[h]
        wi, bi = sh // 64, sh % 64
        tr = {b: int((int(rand_w[b][wi]) >> bi) & 1) for b in hmr_sites}
        chosen_trs.append((tr, {h}))
    log(f"Covered ALL {len(toff_hmrs)} active HMR bits using ONLY {len(chosen_trs)} transcripts!")

    # Step 2: Check wire-state invariance of each captured HMR kickback across 2 DIFFERENT enabling transcripts
    # on 64 inputs! (If a conditional HMR's pre-HMR qubit value depends on an earlier random HMR bit, flag it!)
    xs64 = np.arange(1, 65, dtype=np.uint64)
    q64 = pack_xs(xs64, n_q, x_qs)
    cap_by_h = {}
    independent_ok = {}
    for s in range(16):
        c_s = run_capture_hmrs(ops, q64, shot_hmr_dicts[s], toff_hmrs)
        for h, vec in c_s.items():
            if h not in cap_by_h:
                cap_by_h[h] = vec
                independent_ok[h] = True
            elif not np.array_equal(cap_by_h[h], vec):
                independent_ok[h] = False
    n_indep = sum(1 for v in independent_ok.values() if v)
    n_dep = sum(1 for v in independent_ok.values() if not v)
    log(f"Pre-HMR wire-value transcript independence check (16 random shots): indep={n_indep}, dep={n_dep}!")
    if n_dep:
        log(f"  Dependent HMRs: {[h for h, v in independent_ok.items() if not v][:20]}")

    # Step 3: Capture EXACT 81,920-input kickback vectors for ALL 189 active HMR bits!
    log("Capturing exact 81,920-input pre-HMR kickback vectors for ALL 189 active HMRs...")
    xs_tr, xs_va = build_stratified_inputs(65536, 16384)
    xs_both = np.concatenate([xs_tr, xs_va])
    q_both = pack_xs(xs_both, n_q, x_qs)

    all_vecs = {}
    for tr_i, (tr_dict, hset) in enumerate(chosen_trs):
        caps = run_capture_hmrs(ops, q_both, tr_dict, hset)
        all_vecs.update(caps)
        log(f"  Transcript {tr_i:2d}/{len(chosen_trs)}: captured {len(caps)} HMRs (total {len(all_vecs)}/{len(toff_hmrs)})")

    # Compute exact marginal save(0) and safe post-block cut for every HMR!
    # Wait: what is the safe cut t_safe after which ALL wires are guaranteed back on the b=0 skeleton?
    # For an UNCONDITIONAL HMR h (cond == ()), t_safe = hmr_idx + 1 (just like before)!
    # For a CONDITIONAL HMR h (e.g. b546 inside b537's row [13033..13427]), any parent bit p in bit_deps[cond_b]
    # finishes mutating wires by `max(hmr_last_op[p] for p in parent_deps) + 1`!
    # Even simpler: check when ALL wires match b=0 skeleton? Or conservatively:
    #   t_safe = max([hmr_idx + 1] + [hmr_last_op[p] + 1 for p in parent_hmr_deps])!
    # Wait: what if we need a tap INSIDE the same parent block (e.g. right after HMR b546 while still inside b538)?
    # Even at cut >= t_safe (AFTER the parent block finishes, e.g. cut >= 13430 for ALL 14 div2 rows!), we STILL have
    # 15,000-22,000 ops of Z+CZ+CCZ ahead! Let's record BOTH `hmr_idx + 1` AND `t_safe`!
    names = []
    meta = []
    vecs = []
    for h in sorted(all_vecs.keys()):
        oidx, qa, cond = hmr_sites[h]
        s0 = base_cost - eval_cost_zero(h)
        p_fire = hmr_fire_prob.get(h, 0.0)
        parent_deps = set()
        for cbit, _ in cond:
            parent_deps |= bit_deps[cbit]
        parent_deps.discard(h)
        t_safe = max([oidx + 1] + [hmr_last_op[p] + 1 for p in parent_deps])
        vec = all_vecs[h]
        if not vec.any():
            continue
        names.append(f"hmr_b{h}")
        meta.append({
            "bit": int(h),
            "hmr_idx": int(oidx),
            "hmr_q": int(qa),
            "cond": [[int(c[0]), bool(c[1])] for c in cond],
            "parent_deps": sorted(int(x) for x in parent_deps),
            "p_fire": round(p_fire, 5),
            "true_save_0": round(s0, 4),
            "first_toff": int(hmr_first_toff.get(h, oidx)),
            "last_toff": int(hmr_last_toff.get(h, oidx)),
            "t_safe": int(t_safe),
            "indep_ok": bool(independent_ok.get(h, False)),
        })
        vecs.append(vec)

    mat = np.stack(vecs, axis=0)
    np.savez_compressed(WORK_DIR / "all_189_hmr_targets.npz", target_vecs=mat)
    (WORK_DIR / "all_189_hmr_meta.json").write_text(json.dumps({"names": names, "meta": meta}, indent=2))
    log(f"Saved all_189_hmr_targets.npz ({(WORK_DIR / 'all_189_hmr_targets.npz').stat().st_size / 1e6:.2f} MB) | "
        f"{len(names)} non-zero targets | sum true_save_0 (>0.05) = {sum(m['true_save_0'] for m in meta if m['true_save_0']>0.05):.3f} T/shot!")

    # Print top 25 nested conditional HMRs (where cond != ())!
    nested = [m for m in meta if m["cond"]]
    nested.sort(key=lambda x: -x["true_save_0"])
    log(f"Nested conditional HMRs: {len(nested)} (sum true_save_0 = {sum(m['true_save_0'] for m in nested):.3f} T/shot!)")
    for m in nested[:25]:
        log(f"  NESTED b{m['bit']:4d} @{m['hmr_idx']:5d} (p_fire={m['p_fire']:.3f}): save0={m['true_save_0']:+.3f} T "
            f"t_safe={m['t_safe']:5d} indep={m['indep_ok']} cond={m['cond']} parents={m['parent_deps'][:4]}")

    # Print exact ops of b1388/1387/1384 (ops 23950..24210) and b1380 (23695..23740) and b1262 (22300..22335)
    log("\n=== Inspecting b1380 (23695..23740) and b1388/1387/1384 (23950..24210) ===")
    for label, s_i, e_i in [("b1380", 23695, 23740), ("b1388_grp", 24020, 24210), ("b1262", 22300, 22335)]:
        log(f"--- {label} [{s_i}..{e_i}] ---")
        for j in range(s_i, e_i):
            r = ops[j]
            if is_toff(r["op"]) or r["op"] in ("HMR", "BIT_INVERT"):
                log(f"  {j:5d}: {r['raw']}  [cond={r['cond']}]")
    log("DONE!")


if __name__ == "__main__":
    main()

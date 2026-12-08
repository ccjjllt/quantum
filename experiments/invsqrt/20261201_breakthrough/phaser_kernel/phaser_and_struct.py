"""Attack 4 (Z_POW 33->32 drop + 0T CX dual-weighted parity search) + Attack 1/3 structural checks on c04bf1d0."""
from __future__ import annotations

import hashlib
import importlib.util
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
from scipy.optimize import linprog

T0 = time.time()
INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")
SOTA_SHA = "c04bf1d09ff7e51bede10680cdeef79e87781dfa5c179fa2bea34f28a4cafa87"
MAX_X = 3_133_452
WIDTH = 22
MASK64 = (1 << 64) - 1


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_comp_and_sota():
    comp_dir = None
    ver_path = None
    sota_path = None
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


def parse_cond(expr: str) -> tuple[tuple[int, bool], ...]:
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


def unpack_bits(words: np.ndarray) -> np.ndarray:
    sh = np.arange(64, dtype=np.uint64)
    return ((words[:, None] >> sh[None, :]) & np.uint64(1)).reshape(-1).astype(np.uint8)


def run_bp(ops, q_init, hmr_vals, *, zero_hmr_set=frozenset(), snapshot_cuts=frozenset(), record_zpow=False):
    """Run circuit bit-packed. For any h in zero_hmr_set, HMR q h writes 0 to classical b_h (disabling downstream repair)
    while STILL returning its raw kickback vector separately!"""
    q = q_init.copy()
    w = q.shape[1]
    ones = np.full(w, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    ph = np.zeros(w, dtype=np.uint64)
    bv = {}
    snaps = {}
    zpows = []
    zero_kickbacks = {}

    for i, r in enumerate(ops):
        if i in snapshot_cuts:
            snaps[i] = q.copy()
        op = r["op"]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        cond = r["cond"]
        if cond and not eval_cond(cond, bv):
            continue
        args = r["args"]
        if op == "X":
            q[pq(args[0])] ^= ones
        elif op == "CX":
            q[pq(args[1])] ^= q[pq(args[0])]
        elif op == "CCX":
            q[pq(args[2])] ^= (q[pq(args[0])] & q[pq(args[1])])
        elif op == "SWAP":
            a, b = pq(args[0]), pq(args[1])
            q[a], q[b] = q[b].copy(), q[a].copy()
        elif op == "CSWAP":
            c, a, b = pq(args[0]), pq(args[1]), pq(args[2])
            d = (q[a] ^ q[b]) & q[c]
            q[a] ^= d
            q[b] ^= d
        elif op == "NEG":
            ph ^= ones
        elif op == "Z":
            ph ^= q[pq(args[0])]
        elif op == "CZ":
            ph ^= (q[pq(args[0])] & q[pq(args[1])])
        elif op == "CCZ":
            ph ^= (q[pq(args[0])] & q[pq(args[1])] & q[pq(args[2])])
        elif op == "HMR":
            qa, bid = pq(args[0]), pb(args[1])
            v = hmr_vals.get(bid, 0)
            if bid in zero_hmr_set:
                bv[bid] = 0  # rename HMR destination -> old bit stays 0!
                zero_kickbacks[bid] = q[qa].copy()
                if v:
                    ph ^= q[qa]
            else:
                bv[bid] = v
                if v:
                    ph ^= q[qa]
            q[qa] = 0
        elif op == "BIT_INVERT":
            tb = pb(args[0])
            bv[tb] = bv.get(tb, 0) ^ 1
        elif op == "Z_POW":
            qa, ang = (pq(args[0]), Fraction(args[1])) if args[0].startswith("q") else (pq(args[1]), Fraction(args[0]))
            if record_zpow:
                zpows.append((i, qa, ang, q[qa].copy()))
    return q, ph, zpows, snaps, zero_kickbacks


def solve_margin_lp(B_fn, U_s, L_s, n_vars, n_total, init_active, *, bounds=None, max_iter=20):
    """Exact cutting-plane HiGHS LP maximizing absolute margin M on all n_total inputs."""
    active = set(init_active)
    active_arr = np.array(sorted(active), dtype=np.int64)
    c_obj = np.zeros(n_vars + 1, dtype=np.float64)
    c_obj[-1] = -1.0
    if bounds is None:
        bounds = [(-1e6, 1e6)] * n_vars + [(0.0, 2.0)]
    last_res = None
    for it in range(max_iter):
        B = B_fn(active_arr)
        ones = np.ones((len(active_arr), 1), dtype=np.float64)
        A_ub = np.vstack([np.hstack([B, ones]), np.hstack([-B, ones])])
        b_ub = np.concatenate([U_s[active_arr], L_s[active_arr]])
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return None, None, None, None
        last_res = res
        d_vec = res.x[:n_vars]
        M_lp = res.x[-1]
        min_m_all = 1e18
        new_idx = []
        for cs in range(0, n_total, 200000):
            ce = min(cs + 200000, n_total)
            Bc = B_fn(np.arange(cs, ce, dtype=np.int64))
            delta = Bc @ d_vec
            mb = np.minimum(U_s[cs:ce] - delta, L_s[cs:ce] + delta)
            cm = float(mb.min())
            if cm < min_m_all:
                min_m_all = cm
            viol = M_lp - mb
            bad = np.flatnonzero(viol > 1e-7)
            if len(bad):
                top = bad[np.argsort(-viol[bad])[:512]]
                new_idx.extend((cs + top).tolist())
        if not new_idx:
            return M_lp, min_m_all, d_vec, (active_arr, res)
        active.update(new_idx)
        active_arr = np.array(sorted(active), dtype=np.int64)
    return M_lp, min_m_all, d_vec, (active_arr, last_res)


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

    # -------------------------------------------------------------------------
    # PART A: Exact Soundness Check for Renaming/Zeroing Top HMR Bits (incl. b1408, b1180, 14 div2 rows!)
    # -------------------------------------------------------------------------
    log("=== PART A: Testing exact multi-transcript soundness of HMR bit zeroing ===")
    xs64 = np.arange(1, 65, dtype=np.uint64)
    q64 = pack_xs(xs64, n_q, x_qs)
    hmr_bits = [pb(r["args"][1]) for r in ops if r["op"] == "HMR"]
    rng = np.random.default_rng(20261201)
    # 8 independent random full transcripts over all 1609 HMR bits!
    transcripts = [{b: int(rng.integers(0, 2)) for b in hmr_bits} for _ in range(8)]
    # Reference phase at b=0
    q_ref, ph_ref, zp_ref, _, _ = run_bp(ops, q64, {}, record_zpow=True)

    test_groups = [
        ("b1408", {1408}),
        ("b1180", {1180}),
        ("b1180+339+332+326", {1180, 339, 332, 326}),
        ("b537", {537}),
        ("div2_all_14", {537, 1134, 1090, 1046, 1002, 958, 914, 870, 826, 782, 738, 694, 650, 606}),
        ("b1388", {1388}),
        ("b1388+1384+1387", {1388, 1384, 1387}),
        ("b1380", {1380}),
        ("b1262", {1262}),
        ("b1315", {1315}),
        ("b1354", {1354}),
        ("b1403", {1403}),
        ("b1613", {1613}),
        ("b1609+1610+1612+1615", {1609, 1610, 1612, 1615}),
    ]
    soundness_results = {}
    for gname, gset in test_groups:
        ok_val = True
        ok_zpow = True
        ok_phase_exact = True
        for ti, tr in enumerate(transcripts):
            # Force all bits in gset to 1 on half the transcripts, 0 on others, and verify delta phase == XOR_{h in gset} tr[h]*kickback[h]!
            tr_use = dict(tr)
            for h in gset:
                tr_use[h] = 1 if (ti % 2 == 1) else 0
            q_out, ph_out, zp_out, _, kbs = run_bp(ops, q64, tr_use, zero_hmr_set=gset, record_zpow=True)
            if not np.array_equal(q_out, q_ref):
                ok_val = False
            if not all(np.array_equal(a[3], b[3]) for a, b in zip(zp_out, zp_ref)):
                ok_zpow = False
            expected_ph = ph_ref.copy()
            for h in gset:
                if tr_use[h] and h in kbs:
                    expected_ph ^= kbs[h]
            if not np.array_equal(ph_out, expected_ph):
                ok_phase_exact = False
        soundness_results[gname] = {
            "val_ok": ok_val,
            "zpow_ok": ok_zpow,
            "exact_linear_phase_ok": ok_phase_exact,
        }
        log(f"  Soundness [{gname:22s}]: val_ok={ok_val} zpow_ok={ok_zpow} exact_linear_phase_ok={ok_phase_exact}")

    # Also dump compact structural listing of b1408, b1180, b537 (how BIT_INVERT feeds them!)
    for target_b in (1408, 1180, 537):
        rel = [r for r in ops if (r["op"] == "HMR" and pb(r["args"][1]) == target_b)
               or any(cb == target_b for cb, _ in r["cond"])]
        log(f"  Direct mentions of b{target_b}: {len(rel)} ops | first 12:")
        for r in rel[:12]:
            log(f"    op {r['idx']:5d}: {r['raw']}  (cond={r['cond']})")

    # -------------------------------------------------------------------------
    # PART B: Scan Unconditional Multi-CCX Chains (Codex Section 3!)
    # -------------------------------------------------------------------------
    log("=== PART B: Scanning unconditional multi-CCX chains ending in HMR or zero ===")
    # Group consecutive updates to a wire y between its birth (or last reader!) and its HMR/zero!
    # For each wire y, walk ops on b=0 skeleton: track writes (CCX/CX/X) to y and reads of y (as control, Z/CZ/CCZ/Z_POW, SWAP/CSWAP)!
    # A clean constructive chain (Codex Sec 3): sequence of >= 2 unconditional CCX targeting y (possibly interspersed with CX/X targeting y)
    # with ZERO reads of y between the first update and an HMR y -> u (or reset to 0)!
    # Wait: if y ends in HMR y -> u with k >= 2 CCXs since last read of y, can we move HMR BEFORE those k CCXs?
    # YES!! If y is ONLY targeted by k CCXs (y ^= a_j b_j) between cut s (right after last read of y) and HMR y -> u at e:
    # Then y_e = y_s ^ XOR_{j=1}^k a_j b_j!
    # WAIT A SECOND!! Moving HMR y -> u backwards across k CCXs to cut s saves k FULL TOFFOLIS/SHOT if y_s == 0 (or swaps HMR to y_s + k CZ if u)!!
    # EVEN BETTER: if y_s == 0, then y_e = XOR a_j b_j -> HMR at s does NOTHING (y_s = 0!) -> wait: you wouldn't even need HMR at all if y is NEVER read after cut s!!
    # What if y IS nonzero at s, then k CCXs uncompute y to 0 (or to some value before HMR)?
    # Let's scan ALL chains of >= 2 unconditional CCX targeting the same qubit y with NO reads of y between them!
    last_read = [-1] * n_q
    ccx_chain = [[] for _ in range(n_q)]
    uncomp_chains = []
    bv0 = {}
    for i, r in enumerate(ops):
        op = r["op"]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        cond = r["cond"]
        if cond and not eval_cond(cond, bv0):
            # Conditional op might still read a qubit when cond=1! Mark any qubit appearing in args as read!
            for a in r["args"]:
                if a.startswith("q"):
                    q_id = pq(a)
                    last_read[q_id] = i
                    ccx_chain[q_id] = []
            continue
        args = r["args"]
        if op == "BIT_INVERT":
            bv0[pb(args[0])] = bv0.get(pb(args[0]), 0) ^ 1
        elif op == "CCX" and not cond:
            c1, c2, t = pq(args[0]), pq(args[1]), pq(args[2])
            for c_ in (c1, c2):
                last_read[c_] = i
                ccx_chain[c_] = []
            ccx_chain[t].append((i, c1, c2))
        elif op == "CX" and not cond:
            c_, t = pq(args[0]), pq(args[1])
            last_read[c_] = i
            ccx_chain[c_] = []
            # CX targeting t doesn't break chain!
        elif op == "X" and not cond:
            pass  # X targeting t doesn't break chain!
        elif op == "HMR" and not cond:
            qa = pq(args[0])
            if len(ccx_chain[qa]) >= 2:
                uncomp_chains.append((qa, i, "HMR", list(ccx_chain[qa])))
            ccx_chain[qa] = []
        else:
            # Any other op reads all its qubits
            for a in args:
                if a.startswith("q"):
                    q_id = pq(a)
                    last_read[q_id] = i
                    ccx_chain[q_id] = []

    log(f"Found {len(uncomp_chains)} clean unconditional multi-CCX chains (>=2 CCX with no intervening reads before HMR)!")
    for qa, end_i, kind, ch in uncomp_chains[:20]:
        log(f"  q{qa:2d} -> {kind}@{end_i}: {len(ch)} CCXs at ops {[c[0] for c in ch]}")

    # Also check: chains ending in CX/X zero-reset or ANY unread CCX targeting y right before HMR (even 1 CCX before HMR!)
    # Wait: if 1 unconditional CCX a b y is followed immediately by HMR y -> b_k (with no reads of y in between),
    # moving HMR before CCX replaces (CCX a b y; HMR y b_k) [1.0 T/shot] with (HMR y b_k; CZ a b if b_k) [0.0 T/shot]!!
    # Let's check for len(ch) >= 1!!
    single_ccx_before_hmr = []
    ccx_chain = [[] for _ in range(n_q)]
    bv0 = {}
    for i, r in enumerate(ops):
        op = r["op"]
        if op in ("PUSH_CONDITION", "POP_CONDITION"):
            continue
        cond = r["cond"]
        if cond:
            for a in r["args"]:
                if a.startswith("q"):
                    ccx_chain[pq(a)] = []
            if not eval_cond(cond, bv0):
                continue
        args = r["args"]
        if op == "BIT_INVERT":
            bv0[pb(args[0])] = bv0.get(pb(args[0]), 0) ^ 1
        elif op == "CCX" and not cond:
            c1, c2, t = pq(args[0]), pq(args[1]), pq(args[2])
            ccx_chain[c1] = []
            ccx_chain[c2] = []
            ccx_chain[t].append((i, c1, c2))
        elif op == "CX" and not cond:
            ccx_chain[pq(args[0])] = []
        elif op == "X" and not cond:
            pass
        elif op == "HMR" and not cond:
            qa = pq(args[0])
            if len(ccx_chain[qa]) >= 1:
                single_ccx_before_hmr.append((qa, i, pb(args[1]), list(ccx_chain[qa])))
            ccx_chain[qa] = []
        else:
            for a in args:
                if a.startswith("q"):
                    ccx_chain[pq(a)] = []
    log(f"Found {len(single_ccx_before_hmr)} unconditional CCX(>=1)->HMR foldings (total CCXs={sum(len(x[3]) for x in single_ccx_before_hmr)})!")
    for qa, end_i, bid, ch in single_ccx_before_hmr[:15]:
        log(f"  q{qa:2d} -> HMR b{bid}@{end_i}: {len(ch)} CCXs {[c[0] for c in ch]}")

    # -------------------------------------------------------------------------
    # PART C: Phaser 33->32 Deletions + 0T CX Dual-Weighted Parity Pricing!
    # -------------------------------------------------------------------------
    log("=== PART C: Phaser 33->32 Deletion LPs & 0T CX Dual-Weighted Parity Search ===")
    zpow_meta = []
    for r in ops:
        if r["op"] == "Z_POW":
            qa, ang = (pq(r["args"][0]), Fraction(r["args"][1])) if r["args"][0].startswith("q") else (pq(r["args"][1]), Fraction(r["args"][0]))
            zpow_meta.append((r["idx"], qa, ang, inv_ver.z_pow_class(ang)))
    rot_meta = [z for z in zpow_meta if z[3] == "rotation"]
    n_rot = len(rot_meta)
    rot_angles_ticks = np.array([inv_ver.half_turns_to_units(z[2]) for z in rot_meta], dtype=np.uint64)
    # Signed half-turn distance to 0 mod 1 turn (in ticks)
    rot_signed_ticks = rot_angles_ticks.view(np.int64)
    log(f"33 rotations sorted by |angle| (smallest 10):")
    for k in np.argsort(np.abs(rot_signed_ticks))[:10]:
        idx, qa, ang, _ = rot_meta[k]
        log(f"  rot[{k:2d}] op {idx:5d} q{qa:2d}: signed_ticks={int(rot_signed_ticks[k]):+15d} ({rot_signed_ticks[k]/2**64:+.3e} turns)")

    # Run ALL 3,133,452 inputs once to get exact err_all, tol_all, rot_mask_all!
    all_xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
    target_all, tol_all = inv_ver.reference_values(inv_ver.ProblemSpecInvSqrt.for_n_p(10), all_xs)
    pad = (-MAX_X) % 64
    xs_pad = np.concatenate([all_xs, np.ones(pad, dtype=np.uint64)])
    err_all = np.zeros(MAX_X, dtype=np.int64)
    rot_mask_all = np.zeros(MAX_X, dtype=np.uint64)
    scale = float(tol_all[-1])

    # Snapshot cuts right inside the phaser window (every 4th rotation cut -> 9 distinct cuts covering all wire states!)
    snap_cuts_list = sorted({rot_meta[k][0] for k in range(0, n_rot, 4)} | {rot_meta[-1][0]})
    log(f"Simulating ALL {MAX_X:,} inputs (capturing rot_mask_all + exact error)...")
    for s in range(0, len(xs_pad), 65536):
        e = min(s + 65536, len(xs_pad))
        re_ = min(e, MAX_X)
        cnt = re_ - s
        q0 = pack_xs(xs_pad[s:e], n_q, x_qs)
        _, ph0, zevs, _, _ = run_bp(ops, q0, {}, record_zpow=True)
        ph_u64 = unpack_bits(ph0)[:cnt].astype(np.uint64) << np.uint64(63)
        rm = np.zeros(cnt, dtype=np.uint64)
        rb = 0
        for zi, (_, _, ang, bw) in enumerate(zevs):
            bv_ = unpack_bits(bw)[:cnt].astype(np.uint64)
            ph_u64 = (ph_u64 + bv_ * np.uint64(inv_ver.half_turns_to_units(ang))) & np.uint64(MASK64)
            if zpow_meta[zi][3] == "rotation":
                rm |= (bv_ << np.uint64(rb))
                rb += 1
        err_all[s:re_] = (ph_u64 - target_all[s:re_]).view(np.int64)
        rot_mask_all[s:re_] = rm

    U_s = (tol_all.astype(np.int64) - err_all).astype(np.float64) / scale
    L_s = (tol_all.astype(np.int64) + err_all).astype(np.float64) / scale
    shifts33 = np.arange(n_rot, dtype=np.uint64)

    def B33(idxs):
        return ((rot_mask_all[idxs, None] >> shifts33[None, :]) & np.uint64(1)).astype(np.float64)

    base_margin = float(np.minimum(tol_all.astype(np.int64) - np.abs(err_all), tol_all.astype(np.int64)).min())
    init_act = set(np.argsort(np.minimum(U_s, L_s))[:4096].tolist())
    init_act.update(range(0, MAX_X, MAX_X // 4096))

    # Solve baseline 33-rot LP and extract duals!
    M33, m33_true, d33, (act33, res33) = solve_margin_lp(B33, U_s, L_s, n_rot, MAX_X, init_act)
    log(f"33-rot baseline LP: M={m33_true*scale:.1f} ticks (base={base_margin:.1f})")

    # Test ALL 33 single-rotation deletions (fix d_k = -rot_signed_ticks[k] / scale so new angle == 0!)
    # AND test fixing d_k to snap to Clifford/T!
    log("Testing ALL 33 single-rotation deletions (33 -> 32)...")
    drop_results = []
    # Check 10 smallest-angle rotations first (and all 33 since each LP takes ~1.5s!)
    for drop_k in np.argsort(np.abs(rot_signed_ticks)):
        dk = int(drop_k)
        # Fixing theta_dk = 0 means delta_dk = -rot_signed_ticks[dk] / scale (in ticks/scale)
        # Wait: if |rot_signed_ticks[dk]| is huge (like 1/8 turn = 2^60 ticks), fixing delta_dk to -2^60/scale is exact!
        target_delta = -float(rot_signed_ticks[dk]) / scale
        bnds = [(-1e12, 1e12)] * n_rot + [(0.0, 2.0)]
        bnds[dk] = (target_delta, target_delta)
        M_d, m_true, _, _ = solve_margin_lp(B33, U_s, L_s, n_rot, MAX_X, act33, bounds=bnds, max_iter=10)
        if M_d is not None and m_true > 0:
            eps_d = math.pi * (m_true * scale) / (2**64) / 32
            cost_d = 32 * inv_ver.rotation_t_count(eps_d) / 4.0
            eps_b = math.pi * base_margin / (2**64) / 33
            cost_b = 33 * inv_ver.rotation_t_count(eps_b) / 4.0
            log(f"  >>> FEASIBLE 32-ROT DROP rot[{dk:2d}] (op {rot_meta[dk][0]}): m={m_true*scale:.1f} "
                f"({m_true*scale/base_margin:.4f}x) | rot_t_eq: {cost_b:.4f} -> {cost_d:.4f} (DELTA={cost_d-cost_b:+.4f} T-eq = {36*(cost_d-cost_b):+.2f} cost!!)")
            drop_results.append((dk, float(m_true * scale), float(cost_d - cost_b)))
        else:
            if abs(rot_signed_ticks[dk]) < 1e12:
                log(f"  drop rot[{dk:2d}] (op {rot_meta[dk][0]}, ang={rot_signed_ticks[dk]:+d} ticks): INFEASIBLE")

    # Now extract DUAL WEIGHTS from res33!
    # In scipy linprog: res.ineqlin.marginals <= 0 for A_ub x <= b_ub when minimizing -M!
    # Active constraint rows: first len(act33) are +B@d + M <= U_s (weight u_i >= 0),
    # next len(act33) are -B@d + M <= L_s (weight l_i >= 0).
    # Signed dual weight on input i: w_i = u_i - l_i!
    # Adding a new parity feature p(x) in {0, 1} with angle delta_p improves M iff |sum_i w_i p(x_i)| > 0!!
    # Specifically, the directional derivative dM / d|delta_p| = |sum_i w_i p(x_i)|!!
    marg = -res33.ineqlin.marginals  # >= 0
    n_act = len(act33)
    w_dual = marg[:n_act] - marg[n_act:]
    nz_mask = np.abs(w_dual) > 1e-9
    dual_xs_idx = act33[nz_mask]
    dual_w = w_dual[nz_mask]
    log(f"Active LP dual support: {len(dual_xs_idx)} inputs (sum |w| = {np.abs(dual_w).sum():.6f}, sum w = {dual_w.sum():+.6f})")

    # Snapshot all 36 live wires at the 9 phaser cuts on ONLY the tight/dual inputs (padded to multiple of 64!)
    # That takes < 0.05 seconds!!
    # Pick dual inputs + top 2048 tightest inputs to evaluate candidate 0T CX parities accurately!
    top_tight = np.argsort(np.minimum(U_s, L_s))[:2048]
    probe_idx = np.unique(np.concatenate([dual_xs_idx, top_tight]))
    pad_p = (-len(probe_idx)) % 64
    probe_xs = np.concatenate([probe_idx.astype(np.uint64) + np.uint64(1), np.ones(pad_p, dtype=np.uint64)])
    q_pr = pack_xs(probe_xs, n_q, x_qs)
    _, _, _, snaps_pr, _ = run_bp(ops, q_pr, {}, snapshot_cuts=set(snap_cuts_list))

    # Map dual_xs_idx into positions inside probe_idx
    pos_map = {int(x): idx for idx, x in enumerate(probe_idx)}
    dual_pos = np.array([pos_map[int(x)] for x in dual_xs_idx], dtype=np.int64)

    # Price EVERY 1-wire (36), 2-wire CX parity q_a ^ q_b (630), and 3-wire CX parity q_a ^ q_b ^ q_c (7140)
    # across ALL 9 phaser cuts!!
    log(f"Pricing 1-wire, 2-wire, and 3-wire 0T CX parities across {len(snap_cuts_list)} phaser cuts against exact LP dual...")
    best_parities = []  # (score, cut, qs_tuple)
    seen_sigs = set()
    for cut in snap_cuts_list:
        Q_bits = np.stack([unpack_bits(snaps_pr[cut][qi])[:len(probe_idx)] for qi in range(n_q)], axis=0)  # (36, N_p)
        Qd = Q_bits[:, dual_pos]  # (36, N_d)
        # 1-wire
        scores1 = np.abs(Qd.astype(np.float64) @ dual_w)
        for a in range(n_q):
            sc = float(scores1[a])
            if sc > 1e-4:
                sig = Q_bits[a].tobytes()
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    best_parities.append((sc, cut, (a,)))
        # 2-wire
        for a in range(n_q):
            qa = Qd[a]
            xor2 = (qa[None, :] ^ Qd[a + 1:]).astype(np.float64)
            sc2 = np.abs(xor2 @ dual_w)
            for off in np.flatnonzero(sc2 > 1e-4):
                b = a + 1 + int(off)
                sig = (Q_bits[a] ^ Q_bits[b]).tobytes()
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    best_parities.append((float(sc2[off]), cut, (a, b)))
        # 3-wire (vectorized over c for each a, b)
        for a in range(n_q):
            qa = Qd[a]
            for b in range(a + 1, n_q):
                qab = qa ^ Qd[b]
                if b + 1 >= n_q:
                    continue
                xor3 = (qab[None, :] ^ Qd[b + 1:]).astype(np.float64)
                sc3 = np.abs(xor3 @ dual_w)
                top3 = np.flatnonzero(sc3 > 0.05)  # only keep strong dual scores
                for off in top3:
                    c_ = b + 1 + int(off)
                    best_parities.append((float(sc3[off]), cut, (a, b, c_)))

    best_parities.sort(key=lambda x: -x[0])
    log(f"Top 20 dual-priced 0T CX parities (max possible dual sum = {np.abs(dual_w).sum():.4f}):")
    for sc, cut, qs in best_parities[:20]:
        log(f"  score={sc:.6f} | cut={cut:5d} | parity q{qs}")

    # Test top 8 distinct 0T CX parities by:
    # (1) Adding as 34th rotation (just to see upper-bound margin gain!) AND
    # (2) Swapping with the smallest-angle rotations (keeping n_rot = 33 -> ZERO extra rotations, pure margin boost!!)
    if best_parities:
        top_cands = []
        seen_q = set()
        for sc, cut, qs in best_parities:
            if (cut, qs) not in seen_q:
                seen_q.add((cut, qs))
                top_cands.append((sc, cut, qs))
            if len(top_cands) >= 8:
                break
        needed_cuts = sorted({c for _, c, _ in top_cands})
        log(f"Evaluating top {len(top_cands)} 0T CX parities on ALL {MAX_X:,} inputs (cuts={needed_cuts})...")
        cand_bits_all = np.zeros((len(top_cands), MAX_X), dtype=np.uint8)
        for s in range(0, len(xs_pad), 65536):
            e = min(s + 65536, len(xs_pad))
            re_ = min(e, MAX_X)
            cnt = re_ - s
            q0 = pack_xs(xs_pad[s:e], n_q, x_qs)
            _, _, _, snaps_c, _ = run_bp(ops, q0, {}, snapshot_cuts=set(needed_cuts))
            for ci, (_, cut, qs) in enumerate(top_cands):
                acc = snaps_c[cut][qs[0]].copy()
                for qid in qs[1:]:
                    acc ^= snaps_c[cut][qid]
                cand_bits_all[ci, s:re_] = unpack_bits(acc)[:cnt]

        # Test 1: swap each top candidate with the 3 smallest-angle rotations (keeping n_rot = 33!)
        # AND test adding 1 candidate (n_rot = 34) to see if margin jump > 1 rotation cost!
        smallest3 = np.argsort(np.abs(rot_signed_ticks))[:3].tolist()
        eps_b = math.pi * base_margin / (2**64) / 33
        cost_b = 33 * inv_ver.rotation_t_count(eps_b) / 4.0

        for ci, (sc, cut, qs) in enumerate(top_cands[:6]):
            cb = cand_bits_all[ci]
            def B34(idxs, _cb=cb):
                return np.hstack([B33(idxs), _cb[idxs, None].astype(np.float64)])
            # 34-rot check
            M34, m34, _, _ = solve_margin_lp(B34, U_s, L_s, n_rot + 1, MAX_X, act33, max_iter=12)
            if m34 and m34 > 0:
                eps34 = math.pi * (m34 * scale) / (2**64) / 34
                cost34 = 34 * inv_ver.rotation_t_count(eps34) / 4.0
                log(f"  [34-rot +q{qs}@{cut}] m={m34*scale:.1f} ({m34*scale/base_margin:.3f}x) | "
                    f"rot_t_eq={cost34:.4f} (DELTA={cost34-cost_b:+.4f} T-eq = {36*(cost34-cost_b):+.2f} cost)")
            # 33-rot SWAP with smallest 3 rotations!
            for dk in smallest3:
                target_delta = -float(rot_signed_ticks[dk]) / scale
                bnds = [(-1e12, 1e12)] * (n_rot + 1) + [(0.0, 2.0)]
                bnds[dk] = (target_delta, target_delta)
                Msw, msw, _, _ = solve_margin_lp(B34, U_s, L_s, n_rot + 1, MAX_X, act33, bounds=bnds, max_iter=12)
                if msw and msw > 0:
                    eps_sw = math.pi * (msw * scale) / (2**64) / 33
                    cost_sw = 33 * inv_ver.rotation_t_count(eps_sw) / 4.0
                    log(f"  [33-rot SWAP rot[{dk}]->q{qs}@{cut}] m={msw*scale:.1f} ({msw*scale/base_margin:.3f}x) | "
                        f"rot_t_eq={cost_sw:.4f} (DELTA={cost_sw-cost_b:+.4f} T-eq = {36*(cost_sw-cost_b):+.2f} cost!!)")

    # Save summary
    out = {
        "soundness_results": soundness_results,
        "uncomp_chains_ge2": len(uncomp_chains),
        "ccx_before_hmr_ge1": len(single_ccx_before_hmr),
        "drop_results_32": drop_results,
        "top_parities": [(sc, cut, list(qs)) for sc, cut, qs in best_parities[:30]],
    }
    (WORK_DIR / "phaser_struct_results.json").write_text(json.dumps(out, indent=2))
    log("DONE!")


if __name__ == "__main__":
    main()

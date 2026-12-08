#!/usr/bin/env python3
"""CUDA sm_75 (Tesla T4) GPU-accelerated 5-group 1t Stage-B solver!
Uses two-kernel zero-idle CUDA architecture + 1-cycle zero-copy backtracking RRef64
+ blazing-fast C Phase-2 odd-bank filter, with 100% bit-exact CPU RRef5 verification!
"""
import argparse
import ctypes
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

sys.modules.setdefault("kickmix", types.SimpleNamespace())

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fivegroup_1t_solver as FG

_CUDA_LIB = None


def load_cuda_lib(cu_path: Path = None):
    global _CUDA_LIB
    if _CUDA_LIB is not None:
        return _CUDA_LIB
    if cu_path is None:
        for cand in (
            SCRIPT_DIR / "cuda_5grp_1t.cu",
            Path("/content/cuda_5grp_1t.cu"),
            Path("/content/v91_z3_work/cuda_5grp_1t.cu"),
        ):
            if cand.is_file():
                cu_path = cand
                break
    assert cu_path is not None and cu_path.is_file(), "cuda_5grp_1t.cu not found!"
    tmpd = Path(tempfile.gettempdir()) / "fg1t_cuda"
    tmpd.mkdir(parents=True, exist_ok=True)
    sopath = tmpd / "libfg1t_cuda.so"
    cmd = [
        "nvcc", "-O3", "-arch=sm_75", "--shared", "-Xcompiler", "-fPIC,-O3",
        str(cu_path), "-o", str(sopath),
    ]
    print(f"[CUDA] Compiling {' '.join(cmd)} ...", flush=True)
    t0 = time.time()
    subprocess.check_call(cmd)
    print(f"[CUDA] Compiled {sopath} in {time.time()-t0:.1f}s!", flush=True)

    lib = ctypes.CDLL(str(sopath))
    u64p = ctypes.POINTER(ctypes.c_uint64)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)

    lib.gpu_mine_groups_15.argtypes = [
        u64p, i32p, ctypes.c_int32,
        i32p, ctypes.c_int32,
        i32p, ctypes.c_int32, ctypes.c_int32,
        i32p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
        i32p, u64p, u64p,
    ]
    lib.gpu_mine_groups_15.restype = ctypes.c_int32

    lib.gpu_solve_group4.argtypes = [
        u64p, i32p, i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
        i32p, i32p, u64p, u64p,
    ]
    lib.gpu_solve_group4.restype = ctypes.c_int32

    lib.gpu_solve_group5.argtypes = [
        u64p, i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
        i32p, u64p, u64p,
    ]
    lib.gpu_solve_group5.restype = ctypes.c_int32

    lib.host_find_odd_triples.argtypes = [
        ctypes.c_int32, u64p, u64p, u64p, u64p, u32p,
        ctypes.c_int32, u64p, u64p, u64p, u64p, u32p,
        ctypes.c_int32, u64p, u64p, u64p, u64p, u32p,
        i32p, ctypes.c_int32,
        u64p, u64p, u64p, u32p, u8p, i32p,
        ctypes.c_int32, i32p, u64p,
    ]
    lib.host_find_odd_triples.restype = ctypes.c_int32

    _CUDA_LIB = lib
    return lib


def build_odd_check_tables(model: FG.ColumnModel):
    """Precompute compact bit-parallel tables for host_find_odd_triples (< 1ms!)."""
    assert model.n <= 192, f"model.n={model.n} > 192"
    a1_bits3 = np.zeros((76, 3), dtype=np.uint64)
    a2_bits3 = np.zeros((76, 3), dtype=np.uint64)
    pm_bits3 = np.zeros((76, 25, 3), dtype=np.uint64)
    dual_masks = np.zeros((76, 25), dtype=np.uint32)
    goal_bits = np.zeros((76, 25), dtype=np.uint8)
    nrows = np.zeros(76, dtype=np.int32)

    for b in range(76):
        sub = model.spaces[b]
        rhs = sub["rem"](model.goals[b])[0]
        for j, p in enumerate(model.P):
            if (p["A1"] >> b) & 1:
                a1_bits3[b, j >> 6] |= np.uint64(1 << (j & 63))
            if (model.a2.get(j, 0) >> b) & 1:
                a2_bits3[b, j >> 6] |= np.uint64(1 << (j & 63))
        ri = 0
        for q, dual in enumerate(sub["dual"]):
            if not dual:
                continue
            dual_masks[b, ri] = np.uint32(dual)
            goal_bits[b, ri] = np.uint8((rhs >> q) & 1)
            for j, mask in enumerate(sub["pm"]):
                if (mask >> q) & 1:
                    pm_bits3[b, ri, j >> 6] |= np.uint64(1 << (j & 63))
            ri += 1
        nrows[b] = ri
        assert ri == int(model.nrows[b])
    return a1_bits3, a2_bits3, pm_bits3, dual_masks, goal_bits, nrows


def pack_list_arrays(lst):
    """Pack Python list of (msk, grp, (x, y, d)) into contiguous C arrays."""
    n = len(lst)
    lo = np.zeros(n, dtype=np.uint64)
    hi = np.zeros(n, dtype=np.uint64)
    x3 = np.zeros((n, 3), dtype=np.uint64)
    y3 = np.zeros((n, 3), dtype=np.uint64)
    d = np.zeros(n, dtype=np.uint32)
    mask64 = (1 << 64) - 1
    for i, (msk, _, (xv, yv, dv)) in enumerate(lst):
        lo[i] = np.uint64(msk & mask64)
        hi[i] = np.uint64((msk >> 64) & mask64)
        d[i] = np.uint32(dv)
        for j, bit in enumerate(xv):
            if bit:
                x3[i, j >> 6] |= np.uint64(1 << (j & 63))
        for j, bit in enumerate(yv):
            if bit:
                y3[i, j >> 6] |= np.uint64(1 << (j & 63))
    return lo, hi, x3, y3, d


def selftest_cuda_k14(work_dir: Path, v91_npz: Path):
    """Bit-exact verification + Tesla T4 throughput benchmark on ground-truth k=14 col=6!"""
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))
    import k14_deadplant as KD
    from h9_drop import planes, ro_masks, expand, values, ev, slot_structure
    from evidence import _geometry

    lib = load_cuda_lib()
    KD.worker_init(str(work_dir))
    with np.load(v91_npz, allow_pickle=False) as z:
        words, edges = z["angle_words"].copy(), z["tree_edges"].copy()
    dead, _ = _geometry(words, edges)
    qv2 = np.load(work_dir / "qv2_dead_mask.npy", allow_pickle=False)

    k, col, tm = 14, 6, [0x20B661]
    sp = (6, 9)
    reg = [l for l in range(1, 16) if l not in sp]
    grid, codec = KD.make_grid(words, k)
    d = codec.n
    ir = json.loads((work_dir / "ir" / f"angle_k_{k}.ir.json").read_text())
    tt = values(ir, planes(words, k - 1))[0]
    rm = ro_masks(ir)
    st = slot_structure(ir, planes(words, k - 1))
    lb = dict(zip(st[-2], st[-1]))[col][:76]
    P = []
    for f in ir["features"]:
        if f["kind"] != "product":
            continue
        u_tt = ev(expand(ir, f["inputs"][0]), tt)
        v_tt = ev(expand(ir, f["inputs"][1]), tt)
        u0, v0 = u_tt & 1, v_tt & 1
        y1 = sum((((u_tt >> l) & 1) ^ u0) << i for i, l in enumerate(reg))
        y2 = sum((((v_tt >> l) & 1) ^ v0) << i for i, l in enumerate(reg))
        if not y1 and not y2:
            continue
        A1 = sum((((u_tt >> (16 * b)) & 1) ^ u0) << b for b in range(77))
        A2 = sum((((v_tt >> (16 * b)) & 1) ^ v0) << b for b in range(77))
        _, c_m = codec.reduce(rm.get(f["name"], 0))
        if y1 and y2 and y1 != y2:
            A1, A2 = A2, A1
        elif not y1:
            y1, y2, A1, A2 = y2, 0, A1, 0
        elif not y2:
            y1, y2, A1, A2 = y1, 0, A2, 0
        elif y1 == y2:
            y2, A1, A2 = 0, A1 ^ A2, 0
        P.append(dict(y1=y1, y2=y2, A1=A1, A2=A2, mask=c_m))
    singles = [j for j, p in enumerate(P) if not p["y2"]]
    a2 = {j: int(p["A2"]) for j, p in enumerate(P) if p["y2"]}
    m_k = (dead & qv2)[:, 5 * k : 5 * k + 5]
    dirs = [()] + [tuple(x for x, _ in KD.word_moves(m_k, codec, b, col)) for b in range(1, 76)]
    spaces, used_ord, gm = KD._dp_spaces(P, d, tm, singles[:1], dirs)
    goals = [grid[b][col] for b in range(76)]
    model = FG.ColumnModel(P, goals, d, a2, spaces, used_ord)

    # 1. Verify host_find_odd_triples against ground-truth k=14 col=6!
    def solve_py(rows_list):
        piv = {}
        for rw in rows_list:
            v = 0
            for wi in range(5):
                v |= int(rw[wi]) << (64 * wi)
            while v > 1:
                h = v.bit_length() - 1
                if h not in piv:
                    piv[h] = v; break
                v ^= piv[h]
            if v == 1:
                return None
        ans = 1
        for h in sorted(piv):
            if (piv[h] & ans).bit_count() & 1:
                ans |= 1 << h
        u = np.array([(ans >> (64 * wi)) & ((1 << 64) - 1) for wi in range(5)], dtype=np.uint64)
        return model.decode_vertex(u)

    g1 = [b for b in range(76) if lb[b] == 1]
    g2 = [b for b in range(76) if lb[b] == 2]
    g3 = [b for b in range(76) if lb[b] == 4]
    godd = [b for b in range(76) if lb[b] == 7]
    vA = solve_py([model.base_rows[b, r] for b in g1 for r in range(model.nrows[b])])
    vB = solve_py([model.base_rows[b, r] for b in g2 for r in range(model.nrows[b])])
    vC = solve_py([model.base_rows[b, r] for b in g3 for r in range(model.nrows[b])])
    mA = sum(1 << b for b in g1)
    mB = sum(1 << b for b in g2)
    mC = sum(1 << b for b in g3)
    LA = [(mA, g1, vA)]
    LB = [(mB, g2, vB)]
    LC = [(mC, g3, vC)]
    a1_b, a2_b, pm_b, dm_b, gb_b, nr_b = build_odd_check_tables(model)
    order = np.array(sorted(range(76), key=lambda b: (int(model.nrows[b]), b)), dtype=np.int32)
    A_p, B_p, C_p = pack_list_arrays(LA), pack_list_arrays(LB), pack_list_arrays(LC)
    out_m = np.zeros((16, 4), dtype=np.int32)
    n_disj = ctypes.c_uint64(0)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    nm = lib.host_find_odd_triples(
        1, A_p[0].ctypes.data_as(u64p), A_p[1].ctypes.data_as(u64p), A_p[2].ctypes.data_as(u64p), A_p[3].ctypes.data_as(u64p), A_p[4].ctypes.data_as(u32p),
        1, B_p[0].ctypes.data_as(u64p), B_p[1].ctypes.data_as(u64p), B_p[2].ctypes.data_as(u64p), B_p[3].ctypes.data_as(u64p), B_p[4].ctypes.data_as(u32p),
        1, C_p[0].ctypes.data_as(u64p), C_p[1].ctypes.data_as(u64p), C_p[2].ctypes.data_as(u64p), C_p[3].ctypes.data_as(u64p), C_p[4].ctypes.data_as(u32p),
        order.ctypes.data_as(i32p), 76,
        a1_b.ctypes.data_as(u64p), a2_b.ctypes.data_as(u64p), pm_b.ctypes.data_as(u64p),
        dm_b.ctypes.data_as(u32p), gb_b.ctypes.data_as(u8p), nr_b.ctypes.data_as(i32p),
        16, out_m.ctypes.data_as(i32p), ctypes.byref(n_disj),
    )
    assert nm == 1 and int(out_m[0, 3]) == godd[0], f"host_find_odd_triples failed! nm={nm}, b_odd={out_m[0,3]} vs {godd[0]}"
    print(f"  [CUDA SELFTEST OK] host_find_odd_triples matched exact ground-truth odd bank {godd[0]}!", flush=True)

    # 2. Benchmark BOTH 3-tuple and 4-tuple CUDA mine_groups_15 on Tesla T4!
    easy = [b for b in range(76) if model.nrows[b] < 21]
    hard = [b for b in range(76) if model.nrows[b] == 21]
    empty_i32 = np.zeros(1, dtype=np.int32)
    for tk, fx_list, n_seeds in [(3, easy[:5], 4096), (4, easy[:4], 2048)]:
        fx = np.array(fx_list, dtype=np.int32)
        pl = np.array(hard, dtype=np.int32)
        out_g = np.zeros((256, 15), dtype=np.int32)
        out_s = np.zeros((256, 5), dtype=np.uint64)
        nt = ctypes.c_uint64(0)
        t_b0 = time.time()
        nh = lib.gpu_mine_groups_15(
            model.base_rows.ctypes.data_as(u64p),
            model.nrows.ctypes.data_as(i32p),
            model.nvars,
            fx.ctypes.data_as(i32p), len(fx),
            empty_i32.ctypes.data_as(i32p), 0, 0,
            pl.ctypes.data_as(i32p), len(pl),
            15, tk, 256, n_seeds, ctypes.c_uint64(42 + tk),
            out_g.ctypes.data_as(i32p), out_s.ctypes.data_as(u64p), ctypes.byref(nt),
        )
        dt = time.time() - t_b0
        # Bit-exact verify every hit!
        for hi in range(nh):
            v = model.decode_vertex(out_s[hi])
            for b in out_g[hi]:
                assert model.check_bank_vertex(int(b), *v), f"Hit {hi} failed bank {b}!"
        print(
            f"  [CUDA BENCH {tk}-tuple] {nt.value/1e6:.1f}M 15-bank subsets in {dt:.3f}s "
            f"= {(nt.value/max(dt,1e-6))/1e9:.3f} BILLION/sec!! hits={nh} (100% bit-exact verified!)",
            flush=True,
        )


def solve_column_5group_cuda(
    model: FG.ColumnModel,
    *,
    time_budget_s=1800.0,
    seed=1,
    verbose=True,
    ckpt_path=None,
):
    """Full Tesla T4 CUDA 3-list + odd-bank + Group-4 + Group-5 solver for one special column!"""
    lib = load_cuda_lib()
    t0 = time.time()
    deadline = t0 + time_budget_s

    u64p = ctypes.POINTER(ctypes.c_uint64)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)

    order = sorted(range(76), key=lambda b: (int(model.nrows[b]), b))
    order_arr = np.array(order, dtype=np.int32)
    max_eq = int(model.nrows.max())
    easy = [b for b in order if int(model.nrows[b]) < max_eq]
    hard = [b for b in order if int(model.nrows[b]) == max_eq]
    if verbose:
        hist = {}
        for r in model.nrows:
            hist[int(r)] = hist.get(int(r), 0) + 1
        print(f"  [5grp-CUDA] nvars={model.nvars} easy={len(easy)} hard={len(hard)} hist={dict(sorted(hist.items()))}", flush=True)

    # ZERO-SATURATION RANDOMIZED EASY-POOL ALLOCATOR!
    # Never fix all 4-5 easy banks (fixing 5 easy banks caps total solutions at ~6-97 in the universe!).
    # Instead, fix ONLY 0-2 super-easy banks and sample n_pick_easy random regular-easy banks per GPU seed!
    super_easy = [b for b in easy if int(model.nrows[b]) <= max_eq - 8]
    reg_easy = [b for b in easy if int(model.nrows[b]) > max_eq - 8]
    pool_hard = np.array(hard, dtype=np.int32)
    share_BC = False

    if len(super_easy) >= 4 and len(reg_easy) >= 12:
        # e.g. k=13 c=11 (4 x 13-eq + 14 x 17-eq + 58 x 21-eq):
        # Reserve super_easy[3] (13-eq!) + 3 leftover 17-eq for ODD+G4+G5 (G4<=+43, G5<=+43!).
        # A: 2x13 + rand 2/14 x 17 (+27 -> 109K unique!), B: 1x13 + rand 4/14 x 17 (+27 -> 97K unique!),
        # C: 0x13 + rand 5/14 x 17 (+31 -> 12K unique!). ALL 3 run 4-tuple CUDA & NEVER saturate!
        reserved = [super_easy[3]]
        raw_cfgs = [
            ("A", [super_easy[0], super_easy[1]], reg_easy, 2),
            ("B", [super_easy[2]], reg_easy, 4),
            ("C", [], reg_easy, 5),
        ]
    elif len(super_easy) >= 2 and len(reg_easy) >= 12:
        # e.g. k=13 c=3 (2 x 13-eq + 14 x 17-eq + 60 x 21-eq, nvars=265 when solved 2nd!):
        # Reserve super_easy[1] (13-eq!) + 3 leftover 17-eq for ODD+G4+G5 (G4<=+42, G5<=+42!).
        # A: 1x13 + rand 3/14 x 17 (+30 -> 19K unique!), B=C (shared!): rand 4/14 x 17 (+34 -> 1.8K unique!).
        reserved = [super_easy[1]]
        share_BC = True
        raw_cfgs = [
            ("A", [super_easy[0]], reg_easy, 3),
            ("B", [], reg_easy, 4),
            ("C", [], reg_easy, 4),
        ]
    else:
        # General fallback: reserve easy[0], randomly pick 4 or 5 from easy[1:]
        reserved = easy[:1]
        ep = easy[1:]
        npk = min(5, max(2, len(ep) // 3))
        share_BC = True
        raw_cfgs = [
            ("A", [], ep, npk),
            ("B", [], ep, npk),
            ("C", [], ep, npk),
        ]

    list_cfg = {}
    for nm, fx, ep, npk in raw_cfgs:
        eq_f = sum(int(model.nrows[b]) for b in fx)
        avg_ep = int(round(np.mean([int(model.nrows[b]) for b in ep]))) if (ep and npk > 0) else max_eq
        eq_est = eq_f + npk * avg_ep
        n_hard_tot = 15 - len(fx) - npk
        tot_e = eq_est + n_hard_tot * max_eq
        ex = tot_e - model.nvars
        n_rand4 = n_hard_tot - 4
        est_free4 = model.nvars - (eq_est + n_rand4 * max_eq)
        tk = 4 if (n_rand4 >= 1 and 15 <= est_free4 <= 59) else 3
        cap = 4000 if ex <= 28 else (2500 if ex <= 31 else 1000)
        list_cfg[nm] = (fx, ep, npk, tk, ex, cap)
        if verbose:
            print(
                f"  [5grp-CUDA] List {nm}: fix={fx} + rand {npk}/{len(ep)} easy + {n_hard_tot} hard "
                f"-> excess=+{ex}, tuple_k={tk} (est_free4={est_free4}), cap={cap}{' [SHARED B=C]' if (share_BC and nm in ('B','C')) else ''}",
                flush=True,
            )
    if verbose:
        print(f"  [5grp-CUDA] Strictly reserved super-easy for ODD/G4/G5: {reserved} (eq={[int(model.nrows[b]) for b in reserved]})", flush=True)

    a1_b, a2_b, pm_b, dm_b, gb_b, nr_b = build_odd_check_tables(model)

    lists = {"A": [], "B": [], "C": []}
    seen_masks = {"A": set(), "B": set(), "C": set()}
    sol_u64_store = {"A": [], "B": [], "C": []}
    if ckpt_path is not None and Path(ckpt_path).is_file():
        try:
            ck = json.loads(Path(ckpt_path).read_text())
            for nm in ("A", "B", "C"):
                for grp, s5 in ck.get(nm, []):
                    msk = 0
                    for b in grp:
                        msk |= 1 << int(b)
                    if msk not in seen_masks[nm]:
                        seen_masks[nm].add(msk)
                        u5 = np.array(s5, dtype=np.uint64)
                        lists[nm].append((msk, [int(b) for b in grp], model.decode_vertex(u5)))
                        sol_u64_store[nm].append(([int(b) for b in grp], [int(x) for x in s5]))
            if verbose:
                print(f"  [5grp-CUDA] Loaded checkpoint {ckpt_path}: A={len(lists['A'])}, B={len(lists['B'])}, C={len(lists['C'])}", flush=True)
        except Exception as e:
            if verbose:
                print(f"  [5grp-CUDA] Checkpoint load skipped: {e}", flush=True)

    tested_triples_set = set()
    round_idx = 0

    while time.time() < deadline:
        round_idx += 1
        # Phase 1: GPU-mine consistent 15-bank groups for A, B, C (or shared A, B when B=C!)
        mine_names = ("A", "B") if share_BC else ("A", "B", "C")
        for nm in mine_names:
            if time.time() >= deadline:
                break
            fx, ep, npk, tk, ex, cap_nm = list_cfg[nm]
            if len(lists[nm]) >= cap_nm:
                continue
            need = min(500, cap_nm - len(lists[nm]))
            out_g = np.zeros((need, 15), dtype=np.int32)
            out_s = np.zeros((need, 5), dtype=np.uint64)
            fx_arr = np.array(fx, dtype=np.int32) if fx else np.zeros(1, dtype=np.int32)
            ep_arr = np.array(ep, dtype=np.int32) if ep else np.zeros(1, dtype=np.int32)
            t_m0 = time.time()
            tot_tested = 0
            seeds_per_call = 4096 if tk == 4 else 16384
            # Give slow lists (+31..+34) 30s/round and fast lists (+27) 20s/round!
            round_sec = 30.0 if ex >= 30 else 20.0
            for chunk in range(40):
                if time.time() >= deadline or time.time() - t_m0 > round_sec or len(lists[nm]) >= cap_nm:
                    break
                n_tested = ctypes.c_uint64(0)
                nh = lib.gpu_mine_groups_15(
                    model.base_rows.ctypes.data_as(u64p),
                    model.nrows.ctypes.data_as(i32p),
                    model.nvars,
                    fx_arr.ctypes.data_as(i32p), len(fx),
                    ep_arr.ctypes.data_as(i32p), len(ep), npk,
                    pool_hard.ctypes.data_as(i32p), len(pool_hard),
                    15, tk, need, seeds_per_call,
                    ctypes.c_uint64((seed * 1000003 + round_idx * 9176 + ord(nm) * 131 + chunk * 997) & ((1 << 64) - 1)),
                    out_g.ctypes.data_as(i32p), out_s.ctypes.data_as(u64p), ctypes.byref(n_tested),
                )
                tot_tested += int(n_tested.value)
                for hi in range(nh):
                    grp = sorted(int(x) for x in out_g[hi])
                    msk = 0
                    for b in grp:
                        msk |= 1 << b
                    if msk not in seen_masks[nm]:
                        seen_masks[nm].add(msk)
                        v = model.decode_vertex(out_s[hi])
                        lists[nm].append((msk, grp, v))
                        sol_u64_store[nm].append((grp, [int(x) for x in out_s[hi]]))
            if share_BC and nm == "B":
                lists["C"] = lists["B"]
                sol_u64_store["C"] = sol_u64_store["B"]
            if ckpt_path is not None and len(lists[nm]) > 0:
                Path(ckpt_path).write_text(json.dumps(sol_u64_store))
            if verbose:
                dt_m = max(time.time() - t_m0, 1e-6)
                print(
                    f"  [5grp-CUDA r{round_idx}] List {nm} ({tk}t): total={len(lists[nm])}/{cap_nm} "
                    f"(+{dt_m:.1f}s, {tot_tested/1e9:.2f}B @ {(tot_tested/dt_m)/1e9:.2f}B/s)",
                    flush=True,
                )

        if not (lists["A"] and lists["B"] and lists["C"]):
            continue

        # Optional live hot-reload from multi-GPU cubic pool sync file (<ckpt>.sync.json)!
        if ckpt_path is not None:
            sync_p = Path(str(ckpt_path) + ".sync")
            if sync_p.is_file():
                try:
                    ck_s = json.loads(sync_p.read_text())
                    added_s = 0
                    for nm in ("A", "B", "C"):
                        if share_BC and nm == "C":
                            continue
                        for grp, s5 in ck_s.get(nm, []):
                            msk = 0
                            for b in grp:
                                msk |= 1 << int(b)
                            if msk not in seen_masks[nm]:
                                seen_masks[nm].add(msk)
                                u5 = np.array(s5, dtype=np.uint64)
                                lists[nm].append((msk, [int(b) for b in grp], model.decode_vertex(u5)))
                                sol_u64_store[nm].append(([int(b) for b in grp], [int(x) for x in s5]))
                                added_s += 1
                    if share_BC:
                        lists["C"] = lists["B"]
                        sol_u64_store["C"] = sol_u64_store["B"]
                    sync_p.unlink()
                    if added_s > 0:
                        Path(ckpt_path).write_text(json.dumps(sol_u64_store))
                        if verbose:
                            print(f"  [5grp-CUDA POOL SYNC] +{added_s} groups merged! Now ({len(lists['A'])},{len(lists['B'])},{len(lists['C'])})", flush=True)
                except Exception as exc:
                    if verbose:
                        print(f"  [5grp-CUDA POOL SYNC] skipped: {exc}", flush=True)

        # Phase 2: Blazing-fast C disjoint-triple + odd-bank filter!
        LA, LB, LC = lists["A"], lists["B"], lists["C"]
        t_p2 = time.time()
        A_p, B_p, C_p = pack_list_arrays(LA), pack_list_arrays(LB), pack_list_arrays(LC)
        max_m = 4096
        out_m = np.zeros((max_m, 4), dtype=np.int32)
        n_disj = ctypes.c_uint64(0)
        nm_raw = lib.host_find_odd_triples(
            len(LA), A_p[0].ctypes.data_as(u64p), A_p[1].ctypes.data_as(u64p), A_p[2].ctypes.data_as(u64p), A_p[3].ctypes.data_as(u64p), A_p[4].ctypes.data_as(u32p),
            len(LB), B_p[0].ctypes.data_as(u64p), B_p[1].ctypes.data_as(u64p), B_p[2].ctypes.data_as(u64p), B_p[3].ctypes.data_as(u64p), B_p[4].ctypes.data_as(u32p),
            len(LC), C_p[0].ctypes.data_as(u64p), C_p[1].ctypes.data_as(u64p), C_p[2].ctypes.data_as(u64p), C_p[3].ctypes.data_as(u64p), C_p[4].ctypes.data_as(u32p),
            order_arr.ctypes.data_as(i32p), 76,
            a1_b.ctypes.data_as(u64p), a2_b.ctypes.data_as(u64p), pm_b.ctypes.data_as(u64p),
            dm_b.ctypes.data_as(u32p), gb_b.ctypes.data_as(u8p), nr_b.ctypes.data_as(i32p),
            max_m, out_m.ctypes.data_as(i32p), ctypes.byref(n_disj),
        )
        matched_triples = []
        for mi in range(nm_raw):
            ia, ib, ic, b_odd = int(out_m[mi, 0]), int(out_m[mi, 1]), int(out_m[mi, 2]), int(out_m[mi, 3])
            tkey = (ia, min(ib, ic), max(ib, ic)) if share_BC else (ia, ib, ic)
            if tkey in tested_triples_set:
                continue
            tested_triples_set.add(tkey)
            mABC = LA[ia][0] | LB[ib][0] | LC[ic][0]
            rem30 = [b for b in range(76) if not ((mABC >> b) & 1) and b != b_odd]
            rem_eq = sum(int(model.nrows[b]) for b in rem30)
            matched_triples.append((rem_eq, ia, ib, ic, b_odd, rem30))
        matched_triples.sort(key=lambda t: t[0])
        if verbose:
            print(
                f"  [5grp-CUDA r{round_idx}] Phase2 ({time.time()-t_p2:.2f}s): Lists=({len(LA)},{len(LB)},{len(LC)}) "
                f"disjoint={n_disj.value:,} NEW odd_matches={len(matched_triples)} "
                f"(best rem30_eq={matched_triples[0][0] if matched_triples else None})",
                flush=True,
            )

        # Phase 3 & 4: GPU Group-4 & GPU Group-5 on best matched triples!
        for rem_eq, ia, ib, ic, b_odd, rem30 in matched_triples[:25]:
            if time.time() >= deadline:
                break
            _, gA, vA = LA[ia]
            _, gB, vB = LB[ib]
            _, gC, vC = LC[ic]
            exc45 = rem_eq - 2 * model.nvars
            if verbose:
                print(
                    f"  [5grp-CUDA G4] triple ({ia},{ib},{ic}) odd={b_odd}(eq={model.nrows[b_odd]}) "
                    f"rem30_eq={rem_eq} exc45=+{exc45} (avg +{exc45/2:.1f}/grp)...",
                    flush=True,
                )
            c4_codes = [8, 11, 13, 14]
            c4_shifts = [
                (None, None, 0),
                ([a ^ b for a, b in zip(vA[0], vB[0])], [a ^ b for a, b in zip(vA[1], vB[1])], vA[2] ^ vB[2]),
                ([a ^ c for a, c in zip(vA[0], vC[0])], [a ^ c for a, c in zip(vA[1], vC[1])], vA[2] ^ vC[2]),
                ([b ^ c for b, c in zip(vB[0], vC[0])], [b ^ c for b, c in zip(vB[1], vC[1])], vB[2] ^ vC[2]),
            ]
            eq4 = np.zeros((30, 4, 25, 5), dtype=np.uint64)
            nr4 = np.array([model.nrows[b] for b in rem30], dtype=np.int32)
            for mi, b in enumerate(rem30):
                for ci, (dx, dy, dd) in enumerate(c4_shifts):
                    rows = model.build_bank_rows(b, dx, dy, dd)
                    for ri, r in enumerate(rows):
                        eq4[mi, ci, ri] = r

            rem_easy_idx = sorted(range(30), key=lambda m: int(nr4[m]))
            allow_variants = [np.ones(30, dtype=np.int32)]
            if nr4[rem_easy_idx[0]] < max_eq:
                al2 = np.ones(30, dtype=np.int32)
                for ri in rem_easy_idx[: min(2, len(rem_easy_idx))]:
                    if nr4[ri] < max_eq:
                        al2[ri] = 0
                if al2.sum() >= 18:
                    allow_variants.insert(0, al2)

            g4_budget_end = min(deadline, time.time() + 300.0)
            g4_trial = 0
            g4_tot_combos = 0
            t_g4_start = time.time()
            while time.time() < g4_budget_end:
                g4_trial += 1
                al = allow_variants[g4_trial % len(allow_variants)]
                out_idx15 = np.zeros(15, dtype=np.int32)
                out_c15 = np.zeros(15, dtype=np.int32)
                out_sol4 = np.zeros(5, dtype=np.uint64)
                combos4 = ctypes.c_uint64(0)
                t_g4 = time.time()
                ok4 = lib.gpu_solve_group4(
                    eq4.ctypes.data_as(u64p),
                    nr4.ctypes.data_as(i32p),
                    al.ctypes.data_as(i32p),
                    model.nvars,
                    16384,
                    ctypes.c_uint64((seed * 65537 + ia * 131 + ib * 17 + ic * 3 + g4_trial * 99991) & ((1 << 64) - 1)),
                    out_idx15.ctypes.data_as(i32p),
                    out_c15.ctypes.data_as(i32p),
                    out_sol4.ctypes.data_as(u64p),
                    ctypes.byref(combos4),
                )
                g4_tot_combos += int(combos4.value)
                if not ok4:
                    if verbose and g4_trial % 25 == 0:
                        dt4 = max(time.time() - t_g4_start, 1e-6)
                        print(f"    [5grp-CUDA G4] {dt4:.1f}s: {g4_tot_combos/1e9:.2f}B combos @ {(g4_tot_combos/dt4)/1e9:.2f}B/s...", flush=True)
                    continue
                v8 = model.decode_vertex(out_sol4)
                g4_set = set(int(m) for m in out_idx15)
                rem15 = [rem30[m] for m in range(30) if m not in g4_set]
                g5_eq = sum(int(model.nrows[b]) for b in rem15)
                if verbose:
                    dt4 = max(time.time() - t_g4_start, 1e-6)
                    print(
                        f"    [5grp-CUDA G4 HIT!! {dt4:.1f}s ({g4_tot_combos/1e9:.2f}B @ {(g4_tot_combos/dt4)/1e9:.2f}B/s)] "
                        f"-> launching GPU G5 on 15 banks (g5_eq={g5_eq}, excess=+{g5_eq-model.nvars})!",
                        flush=True,
                    )
                rem15.sort(key=lambda b: int(model.nrows[b]))
                split_k = 11
                for sk in (10, 11, 12):
                    head_eq = sum(int(model.nrows[b]) for b in rem15[:sk])
                    if 10 <= model.nvars - head_eq <= 60:
                        split_k = sk
                        break
                c5_codes = [0, 3, 5, 6, 9, 10, 12, 15]
                def xor_v(vs):
                    if not vs:
                        return None, None, 0
                    xx = [0] * model.n
                    yy = [0] * model.n
                    dd = 0
                    for v in vs:
                        for j in range(model.n):
                            xx[j] ^= v[0][j]
                            yy[j] ^= v[1][j]
                        dd ^= v[2]
                    return xx, yy, dd

                c5_shifts = [
                    xor_v([]), xor_v([vA, vB]), xor_v([vA, vC]), xor_v([vB, vC]),
                    xor_v([vA, v8]), xor_v([vB, v8]), xor_v([vC, v8]), xor_v([vA, vB, vC, v8]),
                ]
                eq5 = np.zeros((15, 8, 25, 5), dtype=np.uint64)
                nr5 = np.array([model.nrows[b] for b in rem15], dtype=np.int32)
                for mi, b in enumerate(rem15):
                    for ci, (dx, dy, dd) in enumerate(c5_shifts):
                        rows = model.build_bank_rows(b, dx, dy, dd)
                        for ri, r in enumerate(rows):
                            eq5[mi, ci, ri] = r

                g5_end = min(deadline, time.time() + 180.0)
                g5_chunk = 0
                g5_tot = 0
                t_g5_start = time.time()
                while time.time() < g5_end:
                    g5_chunk += 1
                    out_c5 = np.zeros(15, dtype=np.int32)
                    out_sol5 = np.zeros(5, dtype=np.uint64)
                    combos5 = ctypes.c_uint64(0)
                    ok5 = lib.gpu_solve_group5(
                        eq5.ctypes.data_as(u64p),
                        nr5.ctypes.data_as(i32p),
                        model.nvars,
                        split_k,
                        32768,
                        ctypes.c_uint64((seed * 131071 + g4_trial * 1009 + g5_chunk * 31337) & ((1 << 64) - 1)),
                        out_c5.ctypes.data_as(i32p),
                        out_sol5.ctypes.data_as(u64p),
                        ctypes.byref(combos5),
                    )
                    g5_tot += int(combos5.value)
                    if not ok5 and verbose and g5_chunk % 20 == 0:
                        dt5 = max(time.time() - t_g5_start, 1e-6)
                        print(f"      [5grp-CUDA G5] {dt5:.1f}s: {g5_tot/1e9:.2f}B combos @ {(g5_tot/dt5)/1e9:.2f}B/s...", flush=True)
                    if ok5:
                        v0 = model.decode_vertex(out_sol5)
                        codes = [-1] * 76
                        for b in gA: codes[b] = 1
                        for b in gB: codes[b] = 2
                        for b in gC: codes[b] = 4
                        codes[b_odd] = 7
                        for q in range(15):
                            codes[rem30[int(out_idx15[q])]] = c4_codes[int(out_c15[q])]
                        for q in range(15):
                            codes[rem15[q]] = c5_codes[int(out_c5[q])]
                        assert all(c >= 0 for c in codes)
                        sol_tuple = model.assemble_solution(v0, vA, vB, vC, v8, codes)
                        if verbose:
                            print(f"    *** [5grp-CUDA G5 SOLVED!!] Full 76-bank column solved in {time.time()-t0:.1f}s!! ***", flush=True)
                        return sol_tuple
    return None


def solve_slot_cuda(
    work_dir: Path,
    v91_npz: Path,
    out_dir: Path,
    k: int,
    *,
    tm_list=None,
    time_limit_s=14400.0,
    per_tm_s=3600.0,
    seed=1301,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))
    import k14_deadplant as KD
    from h9_drop import planes, ro_masks, expand, values, ev
    from evidence import _geometry
    from affine_stage_b import _emit_plan

    t0 = time.time()
    deadline = t0 + time_limit_s
    KD.worker_init(str(work_dir))
    sp = FG.DEFAULT_PAIRS[k]
    reg = [l for l in range(1, 16) if l not in sp]
    with np.load(v91_npz, allow_pickle=False) as z:
        words, edges = z["angle_words"].copy(), z["tree_edges"].copy()
    dead, _ = _geometry(words, edges)
    qv2 = np.load(work_dir / "qv2_dead_mask.npy", allow_pickle=False)
    grid, codec = KD.make_grid(words, k)
    d = codec.n
    ir = json.loads((work_dir / "ir" / f"angle_k_{k}.ir.json").read_text())
    tt = values(ir, planes(words, k - 1))[0]
    rm = ro_masks(ir)
    P = []
    for f in ir["features"]:
        if f["kind"] != "product":
            continue
        u_tt = ev(expand(ir, f["inputs"][0]), tt)
        v_tt = ev(expand(ir, f["inputs"][1]), tt)
        u0, v0 = u_tt & 1, v_tt & 1
        y1 = sum((((u_tt >> l) & 1) ^ u0) << i for i, l in enumerate(reg))
        y2 = sum((((v_tt >> l) & 1) ^ v0) << i for i, l in enumerate(reg))
        if not y1 and not y2:
            continue
        A1 = sum((((u_tt >> (16 * b)) & 1) ^ u0) << b for b in range(77))
        A2 = sum((((v_tt >> (16 * b)) & 1) ^ v0) << b for b in range(77))
        _, c_m = codec.reduce(rm.get(f["name"], 0))
        if y1 and y2 and y1 != y2:
            A1, A2 = A2, A1
        elif not y1:
            y1, y2, A1, A2 = y2, 0, A1, 0
        elif not y2:
            y1, y2, A1, A2 = y1, 0, A2, 0
        elif y1 == y2:
            y2, A1, A2 = 0, A1 ^ A2, 0
        P.append(dict(y1=y1, y2=y2, A1=A1, A2=A2, mask=c_m))

    singles = [j for j, p in enumerate(P) if not p["y2"]]
    base_a2 = {j: int(p["A2"]) for j, p in enumerate(P) if p["y2"]}
    m_k = (dead & qv2)[:, 5 * k : 5 * k + 5]
    special_moves = {}
    dirs = {}
    for c in sp:
        lst = [()]
        for b in range(1, 76):
            mv = [(x, w) for x, w in KD.word_moves(m_k, codec, b, c)]
            special_moves[(b, c)] = mv
            lst.append(tuple(x for x, _ in mv))
        dirs[c] = lst

    # Order EASIER column FIRST (more dead words first -> solves fast in ~20-40 min AND gives the harder
    # second column +1 extra free variable via a2[single0], cutting col 1 excess by -5 bits = 32x easier!!)
    col_order = sorted(list(sp), key=lambda c: -sum(len(x) for x in dirs[c]))
    print(f"=== 5-GROUP CUDA sm_75 1t SOLVER: k={k} (V91={FG.V91_COSTS[k]}T -> target {FG.V91_COSTS[k]-1}T) ===", flush=True)
    print(f"  sp={sp}, solve order={col_order}, d={d}, n_P={len(P)}, singles={singles}", flush=True)

    rng = random.Random(seed)
    if tm_list is None:
        tm_list = list(FG.WARM_TMS.get(k, []))
        for _ in range(16):
            tm_list.append([rng.randrange(1, 1 << d)])

    for ti, tm in enumerate(tm_list):
        if time.time() >= deadline:
            break
        for swap_s in range(2):
            if time.time() >= deadline:
                break
            pairs = singles[:] if swap_s == 0 else list(reversed(singles))
            print(f"\n--- CUDA Attempt tm={[hex(x) for x in tm]} swap_s={swap_s} ({time.time()-t0:.1f}s elapsed) ---", flush=True)
            sols, edits, a2 = {}, {}, dict(base_a2)
            for ci, col in enumerate(col_order):
                rem_s = deadline - time.time()
                if rem_s <= 10.0:
                    break
                col_budget = min(rem_s, per_tm_s * (2.0 if ci == 1 else 1.0))
                owned = pairs[ci::2]
                spaces, used_ord, gm = KD._dp_spaces(P, d, tm, owned, dirs[col])
                goals = [grid[b][col] for b in range(76)]
                model = FG.ColumnModel(P, goals, d, a2, spaces, used_ord)
                print(f"  [col {ci}: c={col} own={owned} budget={col_budget:.0f}s]", flush=True)
                res = solve_column_5group_cuda(
                    model,
                    time_budget_s=col_budget,
                    seed=seed + ti * 101 + swap_s * 37 + ci * 13,
                    verbose=True,
                    ckpt_path=out_dir / f"lists_k{k}_c{col}_tm{tm[0]:x}_s{swap_s}.json",
                )
                if res is None:
                    print(f"  [col {ci}: c={col}] MISS within {col_budget:.0f}s", flush=True)
                    break
                labels, x5, y5, d5 = res
                sol, de = FG.lift_5grp_solution(P, goals, col, tm, used_ord, gm, spaces, a2, labels, x5, y5, d5)
                sols[col] = sol
                edits.update(de)
                a2.update(sol["assigned"])
                print(f"  *** [COL {ci} SOLVED ON T4!!] k={k} col={col} edits={len(de)} ({time.time()-t0:.1f}s) ***", flush=True)
                (out_dir / f"col0_k{k}_c{col}_tm{tm[0]:x}.json").write_text(
                    json.dumps(dict(k=k, col=col, tm=tm, sol=sol, edits={f"{b},{c}": int(v) for (b, c), v in de.items()}))
                )
            if len(sols) == 2:
                print(f"\n*** BOTH COLUMNS SOLVED ON T4 FOR k={k} (tm={[hex(x) for x in tm]})!! SAVING WITNESS!! ***", flush=True)
                final = [list(row) for row in grid]
                changed = words.copy()
                for (b, c), delta in edits.items():
                    final[b][c] ^= delta
                    mv = special_moves[(b, c)]
                    w = KD.combo(KD.representation([x for x, _ in mv], delta), [y for _, y in mv])
                    for j in range(5):
                        changed[16 * b + c, 5 * k + j] ^= (w >> (7 * j)) & 127
                plan = _emit_plan(P, final, 77, 1219, list(sp), tm, sols, a2)
                np.save(out_dir / f"changed_words_k{k}.npy", changed)
                (out_dir / f"both_cols_k{k}_tm{tm[0]:x}.json").write_text(
                    json.dumps(dict(
                        k=k, sp=list(sp), tm=tm, sols=sols,
                        edits={f"{b},{c}": int(v) for (b, c), v in edits.items()},
                        elapsed_s=round(time.time() - t0, 1),
                    ), indent=2, default=str)
                )
                (out_dir / f"win_k{k}.json").write_text(json.dumps(dict(
                    status="WITNESS_READY", k=k, tm=[hex(x) for x in tm],
                    n_edits=len(edits), elapsed_s=round(time.time() - t0, 1),
                ), indent=2))
                print(f"*** SAVED FULL 2-COL WITNESS + changed_words_k{k}.npy -> {out_dir} ***", flush=True)
                return dict(status="WITNESS_READY", k=k, tm=tm, n_edits=len(edits))
    print(f"DONE CUDA k={k} in {time.time()-t0:.1f}s (no 2-col win yet)", flush=True)
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--slot", type=int, default=13)
    ap.add_argument("--tm-hex", type=str, default="")
    ap.add_argument("--time-limit", type=float, default=14400.0)
    ap.add_argument("--per-tm", type=float, default=3600.0)
    ap.add_argument("--seed", type=int, default=1301)
    ap.add_argument("--work-dir", default="/content/v91_z3_work")
    ap.add_argument("--v91-npz", default="/content/v91_z3_work/family/submission.npz")
    ap.add_argument("--out-dir", default="/content/fg1t_cuda_wins")
    args = ap.parse_args()
    if args.selftest:
        selftest_cuda_k14(Path(args.work_dir), Path(args.v91_npz))
    else:
        tm_list = [[int(x, 16)] for x in args.tm_hex.split(",") if x.strip()] if args.tm_hex else None
        solve_slot_cuda(
            Path(args.work_dir), Path(args.v91_npz), Path(args.out_dir), args.slot,
            tm_list=tm_list, time_limit_s=args.time_limit, per_tm_s=args.per_tm, seed=args.seed,
        )

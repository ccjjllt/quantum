#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-k13-c-boost-20261203:
Resumes k=13 col=11 tm=0x1D2F4F from banked pooled_lists (A=1524, B=1470, C=146),
uses C99+OpenMP 4-tuple kernel mine_groups_15_4t + random 5/14 reg_easy sampling to grow List C
AND C99 host_find_odd_triples + solve_group4/5!
"""
import base64
import io
import json
import lzma
import py_compile
import tarfile
import zipfile
from pathlib import Path

BASE = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
ZIP_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261203_v91_affine_stage_b/v91_affine_cpu.zip")
POOL_FILE = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/colab_t4_k13_pool/pooled_lists_k13_c11_tm1d2f4f_s0.json")
K14_MOD = BASE / "k14_deadplant.py"
FG_MOD = BASE / "fivegroup_1t_solver.py"

WANT_FROM_ZIP = [
    "affine_stage_b.py",
    "evidence.py",
    "h8_standalone_brot.py",
    "h9_drop.py",
    "loader_emit.py",
    "loader_lift.py",
    "mu_search.py",
    "no_pfix.py",
    "qv2_dead_mask.npy",
    "ir/angle_k_13.ir.json",
    "ir/angle_k_14.ir.json",
]

buf = io.BytesIO()
with zipfile.ZipFile(ZIP_PATH) as z, tarfile.open(fileobj=buf, mode="w") as tf:
    for name in WANT_FROM_ZIP:
        data = z.read(name)
        ti = tarfile.TarInfo(name=name)
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    for mod in (K14_MOD, FG_MOD):
        b = mod.read_bytes()
        ti = tarfile.TarInfo(name=mod.name)
        ti.size = len(b)
        tf.addfile(ti, io.BytesIO(b))
    pb = POOL_FILE.read_bytes()
    ti = tarfile.TarInfo(name="pooled_lists_k13_c11_tm1d2f4f_s0.json")
    ti.size = len(pb)
    tf.addfile(ti, io.BytesIO(pb))

xz_bytes = lzma.compress(buf.getvalue(), preset=6)
b64_str = base64.b64encode(xz_bytes).decode("ascii")
print(f"k13_c_boost bundle tar={len(buf.getvalue())/1024:.1f} KB, xz={len(xz_bytes)/1024:.1f} KB, b64={len(b64_str)/1024:.1f} KB")

SCRIPT_TMPL = r'''#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-k13-c-boost-20261203: C99+OpenMP 4t List-C Booster + Odd/G4/G5 for k=13."""
import base64
import ctypes
import glob
import io
import json
import lzma
import os
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np

B64_BUNDLE = "__B64_BUNDLE__"
OUT = Path("/kaggle/working")

ODD_C = r"""
#include <stdint.h>
#include <stddef.h>
#define MAXR 25
int host_find_odd_triples(
    int nA, const uint64_t *mA_lo, const uint64_t *mA_hi, const uint64_t *xA3, const uint64_t *yA3, const uint32_t *dA,
    int nB, const uint64_t *mB_lo, const uint64_t *mB_hi, const uint64_t *xB3, const uint64_t *yB3, const uint32_t *dB,
    int nC, const uint64_t *mC_lo, const uint64_t *mC_hi, const uint64_t *xC3, const uint64_t *yC3, const uint32_t *dC,
    const int *bank_order, int n_order,
    const uint64_t *a1_bits3, const uint64_t *a2_bits3, const uint64_t *pm_bits3,
    const uint32_t *dual_masks, const uint8_t *goal_bits, const int *bank_nrows,
    int max_matches, int *out_matches, uint64_t *out_disjoint
) {
    int n_match = 0;
    uint64_t n_disj = 0;
    for (int ia = 0; ia < nA && n_match < max_matches; ++ia) {
        uint64_t alo = mA_lo[ia], ahi = mA_hi[ia];
        uint64_t xa0 = xA3[ia * 3 + 0], xa1 = xA3[ia * 3 + 1], xa2 = xA3[ia * 3 + 2];
        uint64_t ya0 = yA3[ia * 3 + 0], ya1 = yA3[ia * 3 + 1], ya2 = yA3[ia * 3 + 2];
        uint32_t da = dA[ia];
        for (int ib = 0; ib < nB && n_match < max_matches; ++ib) {
            if ((alo & mB_lo[ib]) | (ahi & mB_hi[ib])) continue;
            uint64_t ablo = alo | mB_lo[ib], abhi = ahi | mB_hi[ib];
            uint64_t xab0 = xa0 ^ xB3[ib * 3 + 0], xab1 = xa1 ^ xB3[ib * 3 + 1], xab2 = xa2 ^ xB3[ib * 3 + 2];
            uint64_t yab0 = ya0 ^ yB3[ib * 3 + 0], yab1 = ya1 ^ yB3[ib * 3 + 1], yab2 = ya2 ^ yB3[ib * 3 + 2];
            uint32_t dab = da ^ dB[ib];
            for (int ic = 0; ic < nC; ++ic) {
                if ((ablo & mC_lo[ic]) | (abhi & mC_hi[ic])) continue;
                n_disj++;
                uint64_t abclo = ablo | mC_lo[ic], abchi = abhi | mC_hi[ic];
                uint64_t x0 = xab0 ^ xC3[ic * 3 + 0], x1 = xab1 ^ xC3[ic * 3 + 1], x2 = xab2 ^ xC3[ic * 3 + 2];
                uint64_t y0 = yab0 ^ yC3[ic * 3 + 0], y1 = yab1 ^ yC3[ic * 3 + 1], y2 = yab2 ^ yC3[ic * 3 + 2];
                uint32_t d7 = dab ^ dC[ic];
                uint64_t xy0 = x0 & y0, xy1 = x1 & y1, xy2 = x2 & y2;
                for (int oi = 0; oi < n_order; ++oi) {
                    int b = bank_order[oi];
                    int used_b = (b < 64) ? (int)((abclo >> b) & 1ULL) : (int)((abchi >> (b - 64)) & 1ULL);
                    if (used_b) continue;
                    uint64_t act0 = (a1_bits3[b * 3 + 0] & x0) ^ (a2_bits3[b * 3 + 0] & y0) ^ xy0;
                    uint64_t act1 = (a1_bits3[b * 3 + 1] & x1) ^ (a2_bits3[b * 3 + 1] & y1) ^ xy1;
                    uint64_t act2 = (a1_bits3[b * 3 + 2] & x2) ^ (a2_bits3[b * 3 + 2] & y2) ^ xy2;
                    int nr = bank_nrows[b];
                    const uint64_t *pm = &pm_bits3[(size_t)b * MAXR * 3];
                    const uint32_t *dm = &dual_masks[(size_t)b * MAXR];
                    const uint8_t *gb = &goal_bits[(size_t)b * MAXR];
                    int ok = 1;
                    for (int r = 0; r < nr; ++r) {
                        uint64_t p = (pm[r * 3 + 0] & act0) ^ (pm[r * 3 + 1] & act1) ^ (pm[r * 3 + 2] & act2);
                        int par = (__builtin_parityll(p) ^ __builtin_parity(dm[r] & d7) ^ (int)gb[r]) & 1;
                        if (par) { ok = 0; break; }
                    }
                    if (ok) {
                        if (n_match < max_matches) {
                            out_matches[n_match * 4 + 0] = ia;
                            out_matches[n_match * 4 + 1] = ib;
                            out_matches[n_match * 4 + 2] = ic;
                            out_matches[n_match * 4 + 3] = b;
                            n_match++;
                        }
                        break;
                    }
                }
            }
        }
    }
    *out_disjoint = n_disj;
    return n_match;
}
"""


def load_odd_lib():
    tmpd = Path(tempfile.gettempdir()) / "odd_c_lib"
    tmpd.mkdir(parents=True, exist_ok=True)
    cp = tmpd / "odd.c"
    so = tmpd / "libodd.so"
    cp.write_text(ODD_C)
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(cp), "-o", str(so)])
    lib = ctypes.CDLL(str(so))
    u64p = ctypes.POINTER(ctypes.c_uint64)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    lib.host_find_odd_triples.argtypes = [
        ctypes.c_int32, u64p, u64p, u64p, u64p, u32p,
        ctypes.c_int32, u64p, u64p, u64p, u64p, u32p,
        ctypes.c_int32, u64p, u64p, u64p, u64p, u32p,
        i32p, ctypes.c_int32, u64p, u64p, u64p, u32p, u8p, i32p,
        ctypes.c_int32, i32p, u64p,
    ]
    lib.host_find_odd_triples.restype = ctypes.c_int32
    return lib


def build_odd_check_tables(model):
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
    return a1_bits3, a2_bits3, pm_bits3, dual_masks, goal_bits, nrows


def pack_list_arrays(lst):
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


def find_verif_dir():
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    return Path(hits[0]).parent.parent


def find_km_dir(verif_dir):
    hits = sorted(glob.glob(str(verif_dir.parent) + "/**/kickmix*.so", recursive=True))
    return Path(hits[0]).parent


def find_v91_dir():
    for pat in ("/kaggle/input/**/v91_base", "/kaggle/input/**/best_verified_dfthcsos"):
        for h in sorted(glob.glob(pat, recursive=True)):
            hp = Path(h)
            if (hp / "submission.npz").is_file():
                return hp
    raise FileNotFoundError("v91_base not found")


def main():
    t0 = time.time()
    verif_dir = find_verif_dir()
    km_dir = find_km_dir(verif_dir)
    v91_dir = find_v91_dir()
    for p in (str(km_dir), str(verif_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    work_dir = Path("/tmp/v91_k13_boost")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    raw_tar = lzma.decompress(base64.b64decode(B64_BUNDLE))
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        tf.extractall(work_dir)
    sys.path.insert(0, str(work_dir))

    import k14_deadplant as KD
    import fivegroup_1t_solver as FG
    from h9_drop import planes, ro_masks, expand, values, ev
    from evidence import _geometry
    from affine_stage_b import _emit_plan

    KD.worker_init(str(work_dir))
    lib = FG.load_lib()
    odd_lib = load_odd_lib()
    u64p = ctypes.POINTER(ctypes.c_uint64)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)

    k, col, tm = 13, 11, [0x1D2F4F]
    sp = FG.DEFAULT_PAIRS[k]
    reg = [l for l in range(1, 16) if l not in sp]
    with np.load(v91_dir / "submission.npz", allow_pickle=False) as z:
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
        u_tt, v_tt = ev(expand(ir, f["inputs"][0]), tt), ev(expand(ir, f["inputs"][1]), tt)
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
    special_moves, dirs = {}, {}
    for c in sp:
        lst = [()]
        for b in range(1, 76):
            mv = [(x, w) for x, w in KD.word_moves(m_k, codec, b, c)]
            special_moves[(b, c)] = mv
            lst.append(tuple(x for x, _ in mv))
        dirs[c] = lst

    owned0 = singles[0::2]
    spaces, used_ord, gm = KD._dp_spaces(P, d, tm, owned0, dirs[col])
    goals = [grid[b][col] for b in range(76)]
    model = FG.ColumnModel(P, goals, d, base_a2, spaces, used_ord)

    order = sorted(range(76), key=lambda b: (int(model.nrows[b]), b))
    order_arr = np.array(order, dtype=np.int32)
    max_eq = int(model.nrows.max())
    easy = [b for b in order if int(model.nrows[b]) < max_eq]
    hard = [b for b in order if int(model.nrows[b]) == max_eq]
    reg_easy = [b for b in easy if int(model.nrows[b]) > max_eq - 8]
    pool_hard = np.array(hard, dtype=np.int32)

    a1_b, a2_b, pm_b, dm_b, gb_b, nr_b = build_odd_check_tables(model)

    ck_init = json.loads((work_dir / "pooled_lists_k13_c11_tm1d2f4f_s0.json").read_text())
    lists = {"A": [], "B": [], "C": []}
    seen_masks = {"A": set(), "B": set(), "C": set()}
    sol_u64_store = {"A": [], "B": [], "C": []}
    for nm in ("A", "B", "C"):
        for grp, s5 in ck_init.get(nm, []):
            msk = sum(1 << int(b) for b in grp)
            if msk not in seen_masks[nm]:
                seen_masks[nm].add(msk)
                u5 = np.array(s5, dtype=np.uint64)
                lists[nm].append((msk, [int(b) for b in grp], model.decode_vertex(u5)))
                sol_u64_store[nm].append(([int(b) for b in grp], [int(x) for x in s5]))
    print(f"Loaded banked pool: A={len(lists['A'])}, B={len(lists['B'])}, C={len(lists['C'])} (CPUs={os.cpu_count()})", flush=True)

    rng = random.Random(20261203)
    tested_triples = set()
    out_ckpt = OUT / "lists_k13_c11_tm1d2f4f_s0.json"
    out_ckpt.write_text(json.dumps(sol_u64_store))

    deadline = t0 + 12600.0  # 3.5 hours
    rd = 0
    while time.time() < deadline:
        rd += 1
        t_m0 = time.time()
        tot_tested = 0
        # Mine List C using 4-tuple C99+OpenMP with random 5/14 reg_easy subsets (zero saturation!)
        for sub in range(25):
            if time.time() >= deadline:
                break
            fx = rng.sample(reg_easy, 5)
            fx_arr = np.array(fx, dtype=np.int32)
            out_g = np.zeros((64, 15), dtype=np.int32)
            out_s = np.zeros((64, 5), dtype=np.uint64)
            nt = ctypes.c_uint64(0)
            nh = lib.mine_groups_15_4t(
                model.base_rows.ctypes.data_as(u64p),
                model.nrows.ctypes.data_as(i32p),
                model.nvars,
                fx_arr.ctypes.data_as(i32p), len(fx_arr),
                pool_hard.ctypes.data_as(i32p), len(pool_hard),
                15, 64, 800,
                ctypes.c_uint64((20261203 * 1000003 + rd * 9176 + sub * 131) & ((1 << 64) - 1)),
                out_g.ctypes.data_as(i32p), out_s.ctypes.data_as(u64p), ctypes.byref(nt),
            )
            tot_tested += int(nt.value)
            for hi in range(nh):
                grp = sorted(int(x) for x in out_g[hi])
                msk = sum(1 << b for b in grp)
                if msk not in seen_masks["C"]:
                    seen_masks["C"].add(msk)
                    lists["C"].append((msk, grp, model.decode_vertex(out_s[hi])))
                    sol_u64_store["C"].append((grp, [int(x) for x in out_s[hi]]))
        out_ckpt.write_text(json.dumps(sol_u64_store))
        dt_m = max(time.time() - t_m0, 1e-6)

        LA, LB, LC = lists["A"], lists["B"], lists["C"]
        A_p, B_p, C_p = pack_list_arrays(LA), pack_list_arrays(LB), pack_list_arrays(LC)
        out_m = np.zeros((4096, 4), dtype=np.int32)
        n_disj = ctypes.c_uint64(0)
        nm_raw = odd_lib.host_find_odd_triples(
            len(LA), A_p[0].ctypes.data_as(u64p), A_p[1].ctypes.data_as(u64p), A_p[2].ctypes.data_as(u64p), A_p[3].ctypes.data_as(u64p), A_p[4].ctypes.data_as(u32p),
            len(LB), B_p[0].ctypes.data_as(u64p), B_p[1].ctypes.data_as(u64p), B_p[2].ctypes.data_as(u64p), B_p[3].ctypes.data_as(u64p), B_p[4].ctypes.data_as(u32p),
            len(LC), C_p[0].ctypes.data_as(u64p), C_p[1].ctypes.data_as(u64p), C_p[2].ctypes.data_as(u64p), C_p[3].ctypes.data_as(u64p), C_p[4].ctypes.data_as(u32p),
            order_arr.ctypes.data_as(i32p), 76,
            a1_b.ctypes.data_as(u64p), a2_b.ctypes.data_as(u64p), pm_b.ctypes.data_as(u64p),
            dm_b.ctypes.data_as(u32p), gb_b.ctypes.data_as(u8p), nr_b.ctypes.data_as(i32p),
            4096, out_m.ctypes.data_as(i32p), ctypes.byref(n_disj),
        )
        matched = []
        for mi in range(nm_raw):
            ia, ib, ic, b_odd = int(out_m[mi, 0]), int(out_m[mi, 1]), int(out_m[mi, 2]), int(out_m[mi, 3])
            tk = (ia, ib, ic)
            if tk in tested_triples:
                continue
            tested_triples.add(tk)
            mABC = LA[ia][0] | LB[ib][0] | LC[ic][0]
            rem30 = [b for b in range(76) if not ((mABC >> b) & 1) and b != b_odd]
            rem_eq = sum(int(model.nrows[b]) for b in rem30)
            matched.append((rem_eq, ia, ib, ic, b_odd, rem30))
        matched.sort(key=lambda t: t[0])
        print(
            f"[r{rd} {time.time()-t0:.0f}s] C={len(LC)} (+{dt_m:.1f}s, {tot_tested/1e9:.2f}B @ {(tot_tested/dt_m)/1e9:.2f}B/s) "
            f"disj={n_disj.value:,} NEW_odd={len(matched)}",
            flush=True,
        )

        for rem_eq, ia, ib, ic, b_odd, rem30 in matched[:10]:
            if time.time() >= deadline:
                break
            _, gA, vA = LA[ia]
            _, gB, vB = LB[ib]
            _, gC, vC = LC[ic]
            print(f"  [G4] ({ia},{ib},{ic}) odd={b_odd} rem30_eq={rem_eq} exc45=+{rem_eq-2*model.nvars}", flush=True)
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
                    for ri, r in enumerate(model.build_bank_rows(b, dx, dy, dd)):
                        eq4[mi, ci, ri] = r
            al = np.ones(30, dtype=np.int32)
            g4_end = min(deadline, time.time() + 180.0)
            gt = 0
            while time.time() < g4_end:
                gt += 1
                out_idx15 = np.zeros(15, dtype=np.int32)
                out_c15 = np.zeros(15, dtype=np.int32)
                out_sol4 = np.zeros(5, dtype=np.uint64)
                combos4 = ctypes.c_uint64(0)
                ok4 = lib.solve_group4(
                    eq4.ctypes.data_as(u64p), nr4.ctypes.data_as(i32p), al.ctypes.data_as(i32p),
                    model.nvars, 15000, ctypes.c_uint64(1337 + ia * 131 + ib * 17 + ic * 3 + gt * 99991),
                    out_idx15.ctypes.data_as(i32p), out_c15.ctypes.data_as(i32p),
                    out_sol4.ctypes.data_as(u64p), ctypes.byref(combos4),
                )
                if not ok4:
                    continue
                v8 = model.decode_vertex(out_sol4)
                g4_set = set(int(m) for m in out_idx15)
                rem15 = sorted([rem30[m] for m in range(30) if m not in g4_set], key=lambda b: int(model.nrows[b]))
                split_k = 11
                for sk in (10, 11, 12):
                    if 10 <= model.nvars - sum(int(model.nrows[b]) for b in rem15[:sk]) <= 60:
                        split_k = sk
                        break
                c5_codes = [0, 3, 5, 6, 9, 10, 12, 15]
                def xv(vs):
                    if not vs: return None, None, 0
                    xx = [0]*model.n; yy = [0]*model.n; dd = 0
                    for v in vs:
                        for j in range(model.n): xx[j] ^= v[0][j]; yy[j] ^= v[1][j]
                        dd ^= v[2]
                    return xx, yy, dd
                c5_shifts = [xv([]), xv([vA, vB]), xv([vA, vC]), xv([vB, vC]), xv([vA, v8]), xv([vB, v8]), xv([vC, v8]), xv([vA, vB, vC, v8])]
                eq5 = np.zeros((15, 8, 25, 5), dtype=np.uint64)
                nr5 = np.array([model.nrows[b] for b in rem15], dtype=np.int32)
                for mi, b in enumerate(rem15):
                    for ci, (dx, dy, dd) in enumerate(c5_shifts):
                        for ri, r in enumerate(model.build_bank_rows(b, dx, dy, dd)):
                            eq5[mi, ci, ri] = r
                g5_end = min(deadline, time.time() + 180.0)
                gc = 0
                while time.time() < g5_end:
                    gc += 1
                    out_c5 = np.zeros(15, dtype=np.int32)
                    out_sol5 = np.zeros(5, dtype=np.uint64)
                    combos5 = ctypes.c_uint64(0)
                    if lib.solve_group5(
                        eq5.ctypes.data_as(u64p), nr5.ctypes.data_as(i32p), model.nvars, split_k, 25000,
                        ctypes.c_uint64(77777 + gt * 1009 + gc * 31337),
                        out_c5.ctypes.data_as(i32p), out_sol5.ctypes.data_as(u64p), ctypes.byref(combos5),
                    ):
                        v0 = model.decode_vertex(out_sol5)
                        codes = [-1] * 76
                        for b in gA: codes[b] = 1
                        for b in gB: codes[b] = 2
                        for b in gC: codes[b] = 4
                        codes[b_odd] = 7
                        for q in range(15): codes[rem30[int(out_idx15[q])]] = c4_codes[int(out_c15[q])]
                        for q in range(15): codes[rem15[q]] = c5_codes[int(out_c5[q])]
                        labels, x5, y5, d5 = model.assemble_solution(v0, vA, vB, vC, v8, codes)
                        sol, de = FG.lift_5grp_solution(P, goals, col, tm, used_ord, gm, spaces, base_a2, labels, x5, y5, d5)
                        (OUT / "col0_k13_c11_tm1d2f4f.json").write_text(json.dumps(dict(col=col, tm=tm, sol=sol, edits={f"{b},{c}": int(v) for (b, c), v in de.items()})))
                        print(f"*** COL 11 SOLVED ON CPU!! edits={len(de)} ***", flush=True)
                        return

    print(f"DONE in {time.time()-t0:.1f}s! Final pool: A={len(lists['A'])} B={len(lists['B'])} C={len(lists['C'])}", flush=True)


if __name__ == "__main__":
    main()
'''

kdir = BASE / "kaggle_jiyujia_v91_k13_c_boost"
kdir.mkdir(parents=True, exist_ok=True)
sp_path = kdir / "run_k13_c_boost.py"
sp_path.write_text(SCRIPT_TMPL.replace("__B64_BUNDLE__", b64_str))
py_compile.compile(str(sp_path), doraise=True)
meta = {
    "id": "jiyujia/qcc-chem-v91-k13-c-boost-20261203",
    "title": "qcc-chem-v91-k13-c-boost-20261203",
    "code_file": "run_k13_c_boost.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": ["jiyujia/qcc-chem-v91-prune-c-20261201"],
    "model_sources": [],
}
(kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("Built", kdir)

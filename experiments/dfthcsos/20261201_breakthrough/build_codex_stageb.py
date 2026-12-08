#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-codex-stageb-20261203:
Exact Archived-Witness Replay + Quadratic Interpolation (with Y-slope opening & dead-word edits)
+ Conflict-Directed Label Reopening across all 6 2t->1t slots (k=13, 9, 10, 3, 2, 6)!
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
    "ir/angle_k_2.ir.json",
    "ir/angle_k_3.ir.json",
    "ir/angle_k_6.ir.json",
    "ir/angle_k_9.ir.json",
    "ir/angle_k_10.ir.json",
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

xz_bytes = lzma.compress(buf.getvalue(), preset=6)
b64_str = base64.b64encode(xz_bytes).decode("ascii")
print(f"codex_stageb bundle tar={len(buf.getvalue())/1024:.1f} KB, xz={len(xz_bytes)/1024:.1f} KB, b64={len(b64_str)/1024:.1f} KB")

SCRIPT_TMPL = r'''#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-codex-stageb-20261203:
Quadratic Interpolation + Y-slope opening + Conflict-Directed Label Reopening for 2t->1t!
"""
import base64
import glob
import io
import json
import lzma
import os
import random
import shutil
import sys
import tarfile
import time
from itertools import combinations
from pathlib import Path

import numpy as np

B64_BUNDLE = "__B64_BUNDLE__"
OUT = Path("/kaggle/working")


def find_verif_dir() -> Path:
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/verifiers"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation/verifiers"),
    ):
        if (p / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    if hits:
        return Path(hits[0]).parent.parent
    raise FileNotFoundError("verifiers not found")


def find_km_dir(verif_dir: Path) -> Path:
    for d in (
        verif_dir.parent / "kickmix",
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/kickmix"),
    ):
        if d.is_dir():
            return d
    hits = sorted(glob.glob(str(verif_dir.parent) + "/**/kickmix*.so", recursive=True))
    if hits:
        return Path(hits[0]).parent
    raise FileNotFoundError("kickmix not found")


def find_v91_dir() -> Path:
    for pat in (
        "/kaggle/input/notebooks/jiyujia/qcc-chem-v91-sqp-split-20261203/best_verified_dfthcsos",
        "/kaggle/input/**/best_verified_dfthcsos",
        "/kaggle/input/**/v91_base",
    ):
        for h in sorted(glob.glob(pat, recursive=True)):
            hp = Path(h)
            if (hp / "submission.npz").is_file() and (hp / "angle_k_0.kmb").is_file():
                return hp
    raise FileNotFoundError("v91_base not found")


def ids(x):
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x ^= b


def extract_archived_slot(work_dir: Path, words: np.ndarray, k: int):
    import k14_deadplant as KD
    from h9_drop import planes, ro_masks, expand, values, ev, slot_structure

    ir = json.loads((work_dir / "ir" / f"angle_k_{k}.ir.json").read_text())
    prev = planes(words, k - 1)
    tt, _ = values(ir, prev)
    rm = ro_masks(ir)
    _, _, names, _, _, specials, codes = slot_structure(ir, prev)
    reg = [l for l in range(1, 16) if l not in specials]
    grid, codec = KD.make_grid(words, k)
    tt_nomix = dict(tt)
    for nm in names:
        tt_nomix[nm] = 0

    P = []
    x_arch, y_arch = {0: [], 1: []}, {0: [], 1: []}
    a2_arch = {}
    term_masks = []
    for f in ir["features"]:
        if f["kind"] != "product":
            continue
        t0, t1 = expand(ir, f["inputs"][0]), expand(ir, f["inputs"][1])
        u_tt, v_tt = ev(t0, tt), ev(t1, tt)
        u0, v0 = u_tt & 1, v_tt & 1
        y1 = sum((((u_tt >> l) & 1) ^ u0) << i for i, l in enumerate(reg))
        y2 = sum((((v_tt >> l) & 1) ^ v0) << i for i, l in enumerate(reg))
        _, c_m = codec.reduce(rm.get(f["name"], 0))
        if not y1 and not y2:
            if c_m and c_m not in term_masks:
                term_masks.append(c_m)
            continue
        u_nm, v_nm = ev(t0, tt_nomix), ev(t1, tt_nomix)

        def coeff_col(t_set, nm_val, c, ci):
            c0 = ((nm_val >> c) ^ nm_val) & 1
            bits_z = sum((1 << (1 + i)) for i in range(4) if names[4 * ci + i] in t_set)
            return c0 | bits_z

        A1 = sum((((u_tt >> (16 * b)) & 1) ^ u0) << b for b in range(77))
        A2 = sum((((v_tt >> (16 * b)) & 1) ^ v0) << b for b in range(77))
        cx0 = [coeff_col(t0, u_nm, specials[ci], ci) for ci in (0, 1)]
        cy0 = [coeff_col(t1, v_nm, specials[ci], ci) for ci in (0, 1)]
        j_idx = len(P)
        if y1 and y2 and y1 != y2:
            A1, A2 = A2, A1
            xs_c, ys_c = cx0, cy0
            a2_arch[j_idx] = A2
        elif not y1:
            a2_arch[j_idx] = A2
            y1, y2, A1, A2 = y2, 0, A1, 0
            xs_c, ys_c = cy0, cx0
        elif not y2:
            a2_arch[j_idx] = A1
            y1, y2, A1, A2 = y1, 0, A2, 0
            xs_c, ys_c = cx0, cy0
        else:
            y2, A1, A2 = 0, A1 ^ A2, 0
            xs_c, ys_c = [cx0[0] ^ cy0[0], cx0[1] ^ cy0[1]], [0, 0]
        P.append(dict(y1=y1, y2=y2, A1=A1, A2=A2, mask=c_m))
        for ci in (0, 1):
            x_arch[ci].append(xs_c[ci])
            y_arch[ci].append(ys_c[ci])
    return specials, codes, P, grid, codec, x_arch, y_arch, a2_arch, term_masks


def quadratic_column_with_conflicts(P, goals, w, a2, used, spaces, z, pinned, deadline):
    """Exact codex_b3_stageb_math.quadratic_column + conflict bank reporting on failure."""
    import k14_deadplant as KD

    pairs = list(combinations(range(1, 5), 2))
    F, piv = 1 + 16 * len(P), {}

    def bind(j, y):
        a = 1 + 16 * j
        rows = [(1 << (a + 5 + i)) | ((y >> i) & 1) for i in range(1, 5)]
        for k, (i, h) in enumerate(pairs):
            row = 1 << (a + 10 + k)
            rows.append(row ^ (((y >> h) & 1) << (a + i)) ^ (((y >> i) & 1) << (a + h)))
        return rows

    bank_rows = []
    for b, (code, g, sub) in enumerate(zip(z, goals, spaces)):
        tag = 1 | (code << 1)
        zz = sum(((tag >> i) & (tag >> h) & 1) << k for k, (i, h) in enumerate(pairs))
        rhs = sub["rem"](g)[0]
        b_list = []
        for q, dual in enumerate(sub["dual"]):
            if not dual:
                continue
            row = (rhs >> q) & 1
            for i in ids(tag):
                row ^= dual << (F + w * i)
            for j, m in enumerate(sub["pm"]):
                if j in used or not ((m >> q) & 1):
                    continue
                a = 1 + 16 * j
                if (P[j]["A1"] >> b) & 1:
                    row ^= tag << a
                if j in a2:
                    row ^= zz << (a + 10)
                    if (a2[j] >> b) & 1:
                        row ^= tag << (a + 5)
            b_list.append(row)
        bank_rows.append(b_list)

    for j, y in pinned.items():
        if j in used or j not in a2:
            continue
        if not KD._dp_extend(piv, bind(j, y)):
            return None, [j]

    conflicts = []
    for b, b_list in enumerate(bank_rows):
        if not KD._dp_extend(piv, b_list):
            conflicts.append(b)
    if conflicts:
        return None, conflicts

    nodes = [0]

    def visit(p):
        nodes[0] += 1
        if time.monotonic() >= deadline:
            raise TimeoutError
        v = KD._dp_row_solve(p)
        X = [(v >> (1 + 16 * j)) & 31 if j not in used else 0 for j in range(len(P))]
        Y = [1 if j in used else (v >> (6 + 16 * j)) & 31 if j in a2 else 0 for j in range(len(P))]
        for j in a2.keys() - used:
            x, y = X[j], Y[j]
            polar = sum(((((x >> i) & (y >> h)) ^ ((x >> h) & (y >> i))) & 1) << k for k, (i, h) in enumerate(pairs))
            if polar != ((v >> (11 + 16 * j)) & 63):
                for t in sorted(range(16), key=lambda t: (t ^ (y >> 1)).bit_count()):
                    child = p.copy()
                    if KD._dp_extend(child, bind(j, t << 1)):
                        hit = visit(child)
                        if hit is not None:
                            return hit
                return None
        D = [(v >> (F + w * i)) & ((1 << w) - 1) for i in range(5)]
        for j, (x, y) in enumerate(zip(X, Y)):
            linear = (x if y & 1 else 0) ^ (y if x & 1 else 0) ^ (x & y)
            for i in ids(linear):
                D[i] ^= P[j]["mask"]
        return z, X, Y, D

    res = visit(piv)
    return res, conflicts


def solve_col_with_reopening(P, goals, d, tm, owned, a2, dirs, z_arch, y_arch, rng, deadline):
    import k14_deadplant as KD
    import fivegroup_1t_solver as FG

    spaces, used_ord, gm = KD._dp_spaces(P, d, tm, owned, dirs)
    used = set(used_ord)
    pair_js = [j for j in a2 if j not in used]
    y_pin_all = {j: y_arch[j] for j in pair_js}

    # 1. Exact fixed-label + all-Y-pinned test (< 5 ms!)
    res, conf = quadratic_column_with_conflicts(P, goals, d, a2, used, spaces, z_arch, y_pin_all, deadline)
    if res is not None:
        return res, used_ord, gm, spaces, "pinned_all"

    # 2. If few conflict banks, try conflict-directed single/pair label reopening with all Y pinned!
    if len(conf) <= 6:
        z_cur = list(z_arch)
        for b in conf:
            best_c = None
            for code in range(16):
                if code == z_cur[b]:
                    continue
                zt = list(z_cur)
                zt[b] = code
                r2, c2 = quadratic_column_with_conflicts(P, goals, d, a2, used, spaces, zt, y_pin_all, deadline)
                if r2 is not None:
                    return r2, used_ord, gm, spaces, f"reopen_b{b}"
                if len(c2) < len(conf):
                    best_c = (len(c2), zt, c2)
            if best_c is not None:
                z_cur = best_c[1]

    # 3. Open 1..3 Y slopes whose masks overlap the conflict banks!
    if conf:
        conf_rem = 0
        for b in conf:
            conf_rem |= spaces[b]["rem"](goals[b])[0]
        scored = sorted(
            pair_js,
            key=lambda j: (-(spaces[conf[0]]["pm"][j] & conf_rem).bit_count(), -(P[j]["mask"] & conf_rem).bit_count()),
        )
    else:
        scored = pair_js[:]

    for k_open in (1, 2, 3):
        if time.monotonic() >= deadline:
            break
        if k_open == 1:
            combos = [(j,) for j in scored[:min(24, len(scored))]]
        elif k_open == 2:
            top = scored[:12]
            combos = [(top[a], top[b]) for a in range(len(top)) for b in range(a + 1, len(top))][:36]
        else:
            top = scored[:9]
            combos = [tuple(rng.sample(top, 3)) for _ in range(16)]
        for open_set in combos:
            if time.monotonic() >= deadline:
                break
            pinned = {j: y_arch[j] for j in pair_js if j not in open_set}
            try:
                res, _ = quadratic_column_with_conflicts(
                    P, goals, d, a2, used, spaces, z_arch, pinned, min(deadline, time.monotonic() + 2.5)
                )
            except TimeoutError:
                res = None
            if res is not None:
                return res, used_ord, gm, spaces, f"openY_{k_open}"

    # 4. Random 1..2 bank label flips + open 2 Y slopes
    for _ in range(24):
        if time.monotonic() >= deadline:
            break
        zt = list(z_arch)
        nflip = 1 if rng.random() < 0.5 else 2
        pool_b = conf if conf else list(range(76))
        for b in rng.sample(pool_b, min(nflip, len(pool_b))):
            zt[b] = rng.randrange(16)
        open_set = set(rng.sample(scored[:min(16, len(scored))], min(2, len(scored))))
        pinned = {j: y_arch[j] for j in pair_js if j not in open_set}
        try:
            res, _ = quadratic_column_with_conflicts(
                P, goals, d, a2, used, spaces, zt, pinned, min(deadline, time.monotonic() + 2.0)
            )
        except TimeoutError:
            res = None
        if res is not None:
            return res, used_ord, gm, spaces, "rand_reopen_openY2"

    return None, used_ord, gm, spaces, f"miss(conf={len(conf)})"


def main():
    t0 = time.time()
    verif_dir = find_verif_dir()
    km_dir = find_km_dir(verif_dir)
    v91_dir = find_v91_dir()
    for p in (str(km_dir), str(verif_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    work_dir = Path("/tmp/v91_codex_stageb")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    raw_tar = lzma.decompress(base64.b64decode(B64_BUNDLE))
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        tf.extractall(work_dir)
    sys.path.insert(0, str(work_dir))

    import k14_deadplant as KD
    import fivegroup_1t_solver as FG
    from evidence import _geometry
    from affine_stage_b import _emit_plan

    KD.worker_init(str(work_dir))
    with np.load(v91_dir / "submission.npz", allow_pickle=False) as z:
        words, edges = z["angle_words"].copy(), z["tree_edges"].copy()
    dead, _ = _geometry(words, edges)
    qv2 = np.load(work_dir / "qv2_dead_mask.npy", allow_pickle=False)

    slots = [13, 9, 10, 3, 2, 6]
    rng = random.Random(20261203)
    summary = {}

    for k in slots:
        t_k = time.time()
        specials, codes, P, grid, codec, x_arch, y_arch, a2_arch, term_masks = extract_archived_slot(work_dir, words, k)
        d = codec.n
        singles = [j for j, p in enumerate(P) if not p["y2"]]
        base_a2 = {j: int(p["A2"]) for j, p in enumerate(P) if p["y2"]}
        m_k = (dead & qv2)[:, 5 * k : 5 * k + 5]
        special_moves, dirs = {}, {}
        for c in specials:
            lst = [()]
            for b in range(1, 76):
                mv = [(x, w) for x, w in KD.word_moves(m_k, codec, b, c)]
                special_moves[(b, c)] = mv
                lst.append(tuple(x for x, _ in mv))
            dirs[c] = lst

        # Candidate 1t terminal masks: archived t0, t1, t0^t1 + WARM_TMS + random masks
        tm_cands = []
        if len(term_masks) >= 1:
            tm_cands.append([term_masks[0]])
        if len(term_masks) >= 2:
            tm_cands.append([term_masks[1]])
            if term_masks[0] ^ term_masks[1]:
                tm_cands.append([term_masks[0] ^ term_masks[1]])
        for tm in FG.WARM_TMS.get(k, []):
            if tm not in tm_cands:
                tm_cands.append(tm)
        for _ in range(12):
            tm_cands.append([rng.randrange(1, 1 << d)])

        col_order = sorted([0, 1], key=lambda ci: -sum(len(x) for x in dirs[specials[ci]]))
        print(f"\n=== SLOT k={k} sp={specials} d={d} singles={singles} term_masks={[hex(x) for x in term_masks]} ===", flush=True)

        slot_res = {"sp": specials, "col0_hits": [], "winner": None}
        slot_deadline = time.monotonic() + 1800.0  # 30 min per slot

        for tm in tm_cands:
            if time.monotonic() >= slot_deadline or slot_res["winner"] is not None:
                break
            for swap_s in range(2):
                if time.monotonic() >= slot_deadline or slot_res["winner"] is not None:
                    break
                pairs = singles[:] if swap_s == 0 else list(reversed(singles))
                sols, edits, a2 = {}, {}, dict(base_a2)
                for step_i, ci in enumerate(col_order):
                    col = specials[ci]
                    owned = pairs[step_i::2]
                    goals = [grid[b][col] for b in range(76)]
                    col_dl = min(slot_deadline, time.monotonic() + (90.0 if step_i == 0 else 180.0))
                    res, used_ord, gm, spaces, tag = solve_col_with_reopening(
                        P, goals, d, tm, owned, a2, dirs[col], codes[ci], y_arch[ci], rng, col_dl
                    )
                    if res is None:
                        if step_i == 1:
                            print(f"  [k={k} tm={hex(tm[0])} swap={swap_s}] col0 OK, col1({col}) {tag}", flush=True)
                        break
                    labels, x5, y5, d5 = res
                    sol, de = FG.lift_5grp_solution(P, goals, col, tm, used_ord, gm, spaces, a2, labels, x5, y5, d5)
                    sols[col] = sol
                    edits.update(de)
                    a2.update(sol["assigned"])
                    if step_i == 0:
                        slot_res["col0_hits"].append(dict(col=col, tm=hex(tm[0]), swap=swap_s, tag=tag, edits=len(de)))
                        print(f"  ** [k={k} COL0 HIT!] col={col} tm={hex(tm[0])} swap={swap_s} tag={tag} edits={len(de)}", flush=True)
                if len(sols) == 2:
                    print(f"  *** [k={k} BOTH COLS SOLVED AT 1t!!] tm={hex(tm[0])} edits={len(edits)} ***", flush=True)
                    final = [list(row) for row in grid]
                    changed = words.copy()
                    for (b, c), delta in edits.items():
                        final[b][c] ^= delta
                        mv = special_moves[(b, c)]
                        w = KD.combo(KD.representation([x for x, _ in mv], delta), [y for _, y in mv])
                        for j in range(5):
                            changed[16 * b + c, 5 * k + j] ^= (w >> (7 * j)) & 127
                    plan = _emit_plan(P, final, 77, 1219, list(specials), tm, sols, a2)
                    target_T = FG.V91_COSTS[k] - 1
                    _, kmx, stats = KD.deadplant_zero_pfix(changed, k, plan, seed=1333 + k, seconds=180, max_toffolis=target_T)
                    (OUT / f"angle_k_{k}_{target_T}T.kmx").write_text(kmx)
                    np.save(OUT / f"changed_words_k{k}.npy", changed)
                    slot_res["winner"] = dict(tm=hex(tm[0]), swap=swap_s, n_edits=len(edits), stats=stats)
                    break

        summary[str(k)] = slot_res
        (OUT / "codex_stageb_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        print(f"  Slot k={k} done in {time.time()-t_k:.1f}s | col0_hits={len(slot_res['col0_hits'])} winner={slot_res['winner'] is not None}", flush=True)

    print(f"\nALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
'''

kdir = BASE / "kaggle_jiyujia_v91_codex_stageb"
kdir.mkdir(parents=True, exist_ok=True)
script_path = kdir / "run_codex_stageb.py"
script_path.write_text(SCRIPT_TMPL.replace("__B64_BUNDLE__", b64_str))
py_compile.compile(str(script_path), doraise=True)

meta = {
    "id": "jiyujia/qcc-chem-v91-codex-stageb-20261203",
    "title": "qcc-chem-v91-codex-stageb-20261203",
    "code_file": "run_codex_stageb.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": [
        "jiyujia/qcc-chem-v91-prune-c-20261201",
        "jiyujia/qcc-chem-v91-sqp-split-20261203",
    ],
    "model_sources": [],
}
(kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("Built", kdir)

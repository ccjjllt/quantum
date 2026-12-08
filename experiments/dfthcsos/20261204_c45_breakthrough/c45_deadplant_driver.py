#!/usr/bin/env python3
"""C=45 (c2b92683) Deadplant + C99-OpenMP 5-Group (0t/1t) Loader Compression Driver.
Runs on Kaggle 4-core CPU against aaronflouro/vqcc-33-62172-bundle.
"""
import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import combinations
from pathlib import Path

import numpy as np

BUNDLE_SHA = "8ad8ecbd7ce0f61abeaaae849d93c7ce86a9a7ac509bf2d6f2321f3eca1a5d01"

AARON_COSTS = {
    0: 245, 1: 240, 2: 205, 3: 200, 4: 205,
    5: 240, 6: 205, 7: 240, 8: 205, 9: 199,
    10: 199, 11: 239, 12: 205, 13: 199, 14: 199,
}


def find_comp_dir() -> Path:
    import glob
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation"),
    ):
        if (p / "verifiers" / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    if hits:
        return Path(hits[0]).parent.parent.parent
    raise FileNotFoundError("competition dir not found")


def find_aaron_bundle() -> Path:
    import glob
    for h in sorted(glob.glob("/kaggle/input/**/submission_zip.bin", recursive=True)):
        p = Path(h)
        if p.stat().st_size == 78043054:
            if hashlib.sha256(p.read_bytes()).hexdigest() == BUNDLE_SHA:
                return p
    raise FileNotFoundError("aaronflouro/vqcc-33-62172-bundle submission_zip.bin not found")


def prepare_c45_workspace(bundle_path: Path, work_dir: Path, tools_dir: Path) -> tuple[Path, Path, np.ndarray]:
    """Unpack c2b92683, reconstruct exact actual_w on the 15-loader chain, and save strict dead mask."""
    sys.path.insert(0, str(tools_dir))
    import evidence as EV
    import h9_drop as H9
    import kickmix as km
    import k14_deadplant as KD

    fam_dir = work_dir / "c45_family" / "dfthcsos"
    fam_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path, "r") as zf:
        for k in range(15):
            (fam_dir / f"angle_k_{k}.kmb").write_bytes(zf.read(f"dfthcsos/angle_k_{k}.kmb"))
        (fam_dir / "submission.npz").write_bytes(zf.read("dfthcsos/submission.npz"))

    with np.load(fam_dir / "submission.npz", allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    w_npz = arrays["angle_words"]
    edges = arrays["tree_edges"]
    geom0, u0 = EV._geometry(w_npz, edges)

    addrs = tuple(EV._bits((np.arange(1219) >> i) & 1) for i in range(11))
    cur = (0,) * 35
    actual_w = np.zeros_like(w_npz)
    for k in range(15):
        c = km.Circuit.from_file(str(fam_dir / f"angle_k_{k}.kmb"), format="kmb")
        prog = EV._program(c)
        nxt = EV._run(prog, cur, addrs, H9.DOMAIN)
        inv = EV._run(prog, nxt, addrs, H9.DOMAIN)
        assert inv == cur, f"base inverse failed at k={k}"
        actual_w[:, 5 * k : 5 * k + 5] = EV._unpack(nxt, 1219)
        cur = nxt

    diff_live = int(((actual_w != w_npz) & ~geom0).sum())
    assert diff_live == 0, f"actual_w differs from npz on {diff_live} live words!"
    _, u_act = EV._geometry(actual_w, edges)
    u_diff = float(np.max(np.abs(u_act - u0)))
    assert u_diff <= 1e-12, f"actual_w u_diff={u_diff} > 1e-12"

    arrays["angle_words"] = actual_w
    np.savez(fam_dir / "submission.npz", **arrays)

    geom_act, _ = EV._geometry(actual_w, edges)
    num_ok = KD.numeric_mask(actual_w, edges)
    strict = geom_act & num_ok
    mask_path = work_dir / "c45_strict_mask.npy"
    np.save(mask_path, strict)
    print(
        f"[PREP] c2b92683 unpacked: actual_w diffs vs npz={int((actual_w!=w_npz).sum())} (0 live, u_diff={u_diff:.2e}), "
        f"geom_dead={int(geom_act.sum())}, strict_dead={int(strict.sum())}",
        flush=True,
    )
    return fam_dir, mask_path, actual_w


def kmb_to_ir(kmb_path: Path) -> dict:
    import kickmix as km
    import loader_lift as LL

    with tempfile.TemporaryDirectory() as td:
        c = km.Circuit.from_file(str(kmb_path), format="kmb")
        p = Path(td) / "x.kmx"
        p.write_text(str(c), encoding="utf8")
        _, _, atoms, defs, out_masks = LL.lift(p, old_words=True)
    atom_names = ["1" if a == "one" else a for a in atoms]
    feats = []
    for idx, (kind, a, b) in sorted(defs.items()):
        nm = atom_names[idx]
        sa = " ^ ".join(atom_names[i] for i in range(a.bit_length()) if (a >> i) & 1) or "0"
        sb = " ^ ".join(atom_names[i] for i in range(b.bit_length()) if (b >> i) & 1) or "0"
        role = "cache" if kind == "cache" else "product"
        feats.append(dict(
            name=nm, kind=kind, role=role,
            **({"erased_after": len(defs) - 1} if kind == "cache" else {}),
            inputs=[sa, sb],
        ))
    cols = ["1"] + [f"x{i}" for i in range(11)] + [f"o{wi}_{bi}" for wi in range(5) for bi in range(7)] + [f["name"] for f in feats]
    col_idx = {c: i for i, c in enumerate(cols)}
    a2c = {i: col_idx[nm] for i, nm in enumerate(atom_names)}
    rows = [
        dict(word=wi, bit=bi, terms=sorted(a2c[i] for i in range(m.bit_length()) if (m >> i) & 1))
        for wi, wrd in enumerate(out_masks)
        for bi, m in enumerate(wrd)
    ]
    return dict(schema="vqcc.loader_ir/0.2", linear_forms=[], features=feats, carriers=[], readout=dict(columns=cols, rows=rows))


def c45_certify_and_save(
    family_dir: Path,
    mask_path: Path,
    out_dir: Path,
    k: int,
    kmx_text: str,
    intended_words: np.ndarray,
    *,
    max_toffolis: int,
    max_drift: float = 0.0,
) -> dict:
    import evidence as EV
    import h9_drop as H9
    import kickmix as km

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"angle_k_{k}.kmx").write_text(kmx_text, encoding="utf8")
    np.save(out_dir / f"changed_words_k{k}.npy", intended_words)

    with np.load(family_dir / "submission.npz", allow_pickle=False) as z:
        frozen = z["angle_words"].copy()
        edges = z["tree_edges"].copy()

    geom, u0 = EV._geometry(frozen, edges)
    mask_arr = np.load(mask_path, allow_pickle=False)
    changed = intended_words != frozen
    assert not np.any(changed & ~(geom & mask_arr)), "changed outside allowed dead mask!"
    new_geom, u1 = EV._geometry(intended_words, edges)
    assert np.array_equal(geom, new_geom), "geometric support changed!"
    drift = float(np.max(np.abs(u1 - u0)))
    assert drift <= max_drift, f"drift {drift} > {max_drift}"

    prim = EV._program(km.Circuit(kmx_text))
    ccx = int(prim[3]["CCX"])
    assert ccx <= max_toffolis, f"ccx {ccx} > {max_toffolis}"

    # Always attempt local slot verification first!
    addrs = tuple(EV._bits((np.arange(1219) >> i) & 1) for i in range(11))
    old_k = H9.planes(frozen, k - 1)
    want_k = H9.planes(intended_words, k)
    got_k = list(EV._run(prim, old_k, addrs, H9.DOMAIN))
    assert got_k == want_k, f"k={k} forward output mismatch!"
    inv_k = list(EV._run(prim, got_k, addrs, H9.DOMAIN))
    assert inv_k == old_k, f"k={k} inverse mismatch!"

    companions = {}
    integrated_ok = False
    rep = None
    if k < 14:
        # Attempt refit_neighbor on k+1
        try:
            ir_next = kmb_to_ir(family_dir / f"angle_k_{k+1}.kmb")
            txt_next = H9.refit_neighbor(
                ir_next,
                H9.planes(intended_words, k),
                H9.planes(frozen, k + 1),
                family_dir / f"angle_k_{k+1}.kmb",
            )
            if txt_next is not None:
                companions[k + 1] = txt_next
                (out_dir / f"angle_k_{k+1}.kmx").write_text(txt_next, encoding="utf8")
        except Exception as exc:
            print(f"  [k={k} refit_neighbor k+1 note]: {exc}", flush=True)

    if k == 14 or companions:
        try:
            stage = out_dir / "integrated_family"
            if stage.exists():
                shutil.rmtree(stage)
            rep = EV.accept_candidate(family_dir, k, kmx_text, mask_path, stage, companions=companions)
            integrated_ok = True
        except Exception as exc:
            print(f"  [k={k} accept_candidate note]: {exc}", flush=True)

    res = dict(
        status="WIN_INTEGRATED" if integrated_ok else "WIN_SLOT_LOCAL",
        k=k,
        aaron_ccx=AARON_COSTS[k],
        new_ccx=ccx,
        saved_per_pass=AARON_COSTS[k] - ccx,
        n_changed_words=int(changed.sum()),
        drift=drift,
        companions=list(companions.keys()),
        report=rep,
    )
    (out_dir / f"win_k{k}.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def run_stage_a_worker(args):
    """Run one k14_deadplant Stage-A trial and return (P, target_grids, flag, changed, sp, info) or None."""
    tools_dir, fam_dir, mask_path, k, trial, seed, cfg = args
    sys.path.insert(0, str(tools_dir))
    import k14_deadplant as KD
    import evidence as EV
    import affine_stage_b as ASB

    KD.worker_init(str(tools_dir))
    with np.load(fam_dir / "submission.npz", allow_pickle=False) as z:
        words = z["angle_words"].copy()
        edges = z["tree_edges"].copy()
    raw_geom = EV._geometry(words, edges)[0] & np.load(mask_path, allow_pickle=False)
    num_ok = np.ones_like(raw_geom, dtype=bool) if cfg["geo_mask"] else KD.numeric_mask(words, edges)
    mask = (raw_geom & num_ok)[:, 5 * k : 5 * k + 5]
    grid, codec = KD.make_grid(words, k)
    d = codec.n
    rng = random.Random(seed)
    splits = KD.split_order(mask, cfg["special"])
    special = splits[trial % len(splits)]
    reg = [c for c in range(1, 16) if c not in special]

    if cfg["sizes"]:
        sizes = cfg["sizes"]
    elif d == 23:
        sizes = [(8, 7, 8), (8, 8, 7), (7, 8, 8)][(trial // len(splits)) % 3]
    elif d == 24:
        sizes = (8, 8, 8)
    else:
        groups = (d + 7) // 8
        sizes = tuple([8] * (groups - 1) + [d - 8 * (groups - 1)])

    profiles = {
        (8, 7, 8): [(18, 12, 18), (16, 12, 18), (20, 14, 18), (18, 11, 16), (16, 11, 16), (20, 12, 16)],
        (8, 8, 7): [(18, 16, 12), (16, 16, 12), (20, 16, 14), (18, 15, 11), (16, 15, 11), (20, 16, 11)],
        (7, 8, 8): [(15, 16, 16), (17, 16, 16), (13, 16, 16), (15, 15, 16), (17, 17, 16), (13, 15, 16)],
        (8, 8, 8): [(20, 16, 16), (18, 16, 16), (22, 16, 16), (16, 16, 16), (18, 15, 16), (20, 16, 15)],
    }
    shapes = profiles.get(tuple(sizes), [[18] + [16] * (len(sizes) - 1)])
    es = shapes[(trial // (len(splits) * (1 if d != 23 else 3))) % len(shapes)]

    banks = KD.make_banks(grid, codec, mask, reg)
    lane_codes = [
        [codec.reduce(w_ << (7 * j))[1] for w_ in (4, 8, 16, 96) if codec.reduce(w_ << (7 * j))[0] == 0]
        for j in range(5)
    ]
    screen = KD.first_screen(banks, d, special, k)
    flag, P, blocks, reserved_lanes = [], [], [], []
    try:
        for gi, width in enumerate(sizes):
            if not gi:
                us, core, plant, reserved_lanes = KD.first_block(
                    banks, d, width, sizes, lane_codes, rng, cfg["draws"],
                    screen, cfg["require_four"], trial,
                )
                killed, keep = [], list(range(13))
            else:
                nrel = min(4, width // 2)
                us, killed, keep, core = KD.solve_later(
                    banks, d, flag, width, P, rng, cfg["draws"], nrel, gi, k, special,
                    reserved_lanes=reserved_lanes, lane_codes=lane_codes,
                )
            rows = KD.cells_of_group(banks, us, P, len(flag), d, keep)
            info = KD.do_cover(rows, keep, killed, core, gi + 1, len(flag), P, rng, cfg["cover_seconds"], es[gi])
            blocks.append(info)
            KD.lock_group(banks, us, d)
            flag += us

        n_stage_a = len(P)
        if n_stage_a + 82 > cfg["cap"]:
            return dict(status="overcap_stageA", trial=trial, sp=special, sizes=sizes, es=es, n_P=n_stage_a)

        changed = KD.joint_regular(grid, codec, mask, reg, flag, P, words, k, rng)
        exact, _ = KD.make_grid(changed, k, codec)
        target = [[KD.project(v, flag) for v in row] for row in exact]
        # Verify regular reconstruction
        for a in range(len(words)):
            b, l = divmod(a, 16)
            if l in reg:
                i = reg.index(l)
                chk = 0
                for p in P:
                    if (KD.H._prod_cvec(p, b) >> i) & 1:
                        chk ^= p["mask"]
                assert chk == target[b][l], f"reg recon mismatch a={a}"

        special_moves = {
            (b, c): [(KD.project(x, flag), w_) for x, w_ in KD.word_moves(mask, codec, b, c)]
            for b in range(1, 76) for c in special
        }
        dirs = {key: [x for x, _ in moves] for key, moves in special_moves.items()}

        # Try fast Python Stage B first (0t, 1t, 2t within cap)
        counts = [t for t in (0, 1, 2) if n_stage_a + 82 + t <= cfg["cap"]]
        try:
            plan, edits = KD.deadplant_stage_b(
                P, target, 77, 1219, d, special, allowed=dirs,
                seed=seed, seconds=cfg["affine_seconds"],
                terminal_counts=counts, attempt_seconds=cfg["probe_seconds"],
            )
            changed_b = changed.copy()
            for (b, l), delta in edits.items():
                mv = special_moves[b, l]
                w_ = KD.combo(KD.representation([x for x, _ in mv], delta), [y for _, y in mv])
                for j in range(5):
                    changed_b[16 * b + l, 5 * k + j] ^= (w_ >> (7 * j)) & 127
            _, kmx, stats = KD.deadplant_zero_pfix(changed_b, k, plan, seed=seed, seconds=cfg["mu_seconds"], max_toffolis=cfg["cap"])
            return dict(
                status="SOLVED_PY", trial=trial, sp=special, sizes=sizes, es=es,
                n_P=n_stage_a, n_term=plan["n_term"], ccx=int(stats["toffolis"]),
                kmx=kmx, changed=changed_b, plan=plan,
            )
        except Exception as exc:
            # Return Stage-A witness for C99+OpenMP 5-group 0t/1t!
            values_c, tags_c = zip(*codec.piv.values())
            basis = [KD.combo(KD.representation(tags_c, 1 << q), values_c) for q in range(d)]
            return dict(
                status="STAGE_A_OK", trial=trial, sp=special, sizes=sizes, es=es,
                n_P=n_stage_a, d=d, reg=reg, flag=flag, P=P, target=target,
                changed=changed, special_moves=special_moves, dirs=dirs, basis=basis,
                py_reason=str(exc),
            )
    except Exception as exc:
        return dict(status="miss_stageA", trial=trial, sp=special, sizes=sizes, es=es, reason=str(exc))


def solve_stage_a_with_5group(tools_dir: Path, st_a: dict, k: int, cap: int, budget_s: float, seed: int):
    """Run C99+OpenMP 5-group (0t if feasible else 1t) on a Stage-A witness."""
    sys.path.insert(0, str(tools_dir))
    import k14_deadplant as KD
    import fivegroup_1t_solver as FG
    from affine_stage_b import _emit_plan

    KD.worker_init(str(tools_dir))
    P = st_a["P"]
    n_P = len(P)
    d = st_a["d"]
    sp = tuple(st_a["sp"])
    target = st_a["target"]
    dirs = st_a["dirs"]
    special_moves = st_a["special_moves"]
    changed = st_a["changed"].copy()

    # Check which terminal counts fit cap: prefer 0t if n_P+82 <= cap, and 1t if n_P+83 <= cap!
    tm_modes = []
    if n_P + 82 + 1 <= cap:
        rng = random.Random(seed)
        for _ in range(4):
            tm_modes.append(("1t", [rng.randrange(1, 1 << d)]))
    if n_P + 82 <= cap:
        tm_modes.insert(0, ("0t", []))

    singles = [j for j, p in enumerate(P) if not p["y2"]]
    base_a2 = {j: int(p["A2"]) for j, p in enumerate(P) if p["y2"]}
    col_order = sorted(list(sp), key=lambda c: sum(len(x) for x in dirs[c]))

    t_end = time.time() + budget_s
    for mode_idx, (mode_name, tm) in enumerate(tm_modes):
        if time.time() >= t_end:
            break
        for swap_s in range(2):
            if time.time() >= t_end:
                break
            pairs = singles[:] if swap_s == 0 else list(reversed(singles))
            sols, edits, a2 = {}, {}, dict(base_a2)
            for ci, col in enumerate(col_order):
                rem = t_end - time.time()
                if rem <= 15.0:
                    break
                owned = pairs[ci::2]
                spaces, used_ord, gm = KD._dp_spaces(P, d, tm, owned, dirs[col])
                goals = [target[b][col] for b in range(76)]
                mdl = FG.ColumnModel(P, goals, d, a2, spaces, used_ord)
                if mdl.nvars > 319:
                    print(f"    [5grp] skip nvars={mdl.nvars} > 319", flush=True)
                    break
                col_b = min(rem, budget_s * (0.45 if ci == 0 else 0.9))
                print(f"    [5grp k={k} {mode_name} col={col} ({ci})] n_P={n_P} d={d} nvars={mdl.nvars} budget={col_b:.0f}s", flush=True)
                res = FG.solve_column_5group(
                    mdl, time_budget_s=col_b, target_per_list=600,
                    seed=seed + mode_idx * 101 + swap_s * 37 + ci * 13,
                    verbose=True,
                )
                if res is None:
                    break
                labels, x5, y5, d5 = res
                sol, de = FG.lift_5grp_solution(P, goals, col, tm, used_ord, gm, spaces, a2, labels, x5, y5, d5)
                sols[col] = sol
                edits.update(de)
                a2.update(sol["assigned"])
            if len(sols) == 2:
                final = [list(row) for row in target]
                for (b, c), delta in edits.items():
                    final[b][c] ^= delta
                    mv = special_moves[(b, c)]
                    w_ = KD.combo(KD.representation([x for x, _ in mv], delta), [y for _, y in mv])
                    for j in range(5):
                        changed[16 * b + c, 5 * k + j] ^= (w_ >> (7 * j)) & 127
                plan = _emit_plan(P, final, 77, 1219, list(sp), tm, sols, a2)
                _, kmx, stats = KD.deadplant_zero_pfix(changed, k, plan, seed=seed, seconds=90, max_toffolis=cap)
                return dict(
                    status="SOLVED_5GRP", n_P=n_P, n_term=len(tm), ccx=int(stats["toffolis"]),
                    kmx=kmx, changed=changed, plan=plan, mode=mode_name,
                )
    return None


def attack_slot(
    tools_dir: Path,
    fam_dir: Path,
    mask_path: Path,
    out_dir: Path,
    comp_dir: Path,
    k: int,
    *,
    specials: list[tuple[int, int]],
    cap: int,
    stop_at: int,
    time_budget_s: float,
    geo_mask: bool = False,
    seed: int = 20261204,
):
    t_start = time.time()
    deadline = t_start + time_budget_s
    slot_out = out_dir / f"slot_k{k}"
    slot_out.mkdir(parents=True, exist_ok=True)
    print(f"\n================ ATTACK k={k} (Aaron={AARON_COSTS[k]}T, cap={cap}T, stop_at={stop_at}T, budget={time_budget_s:.0f}s) ================", flush=True)

    cfg = dict(
        special=specials,
        sizes=None,
        draws=120,
        cover_seconds=45.0,
        affine_seconds=35.0,
        probe_seconds=12.0,
        mu_seconds=60.0,
        require_four=False,
        geo_mask=geo_mask,
        cap=cap,
    )

    stage_a_pool = []
    best_ccx = AARON_COSTS[k]
    best_res = None
    best_win_dir = None

    # Phase 1: Parallel Stage-A discovery (reserve 55% of time for Stage-A + fast Stage-B, 45% for C99 5-group!)
    p1_end = t_start + 0.55 * time_budget_s
    trials = 72
    jobs = [(tools_dir, fam_dir, mask_path, k, tr, seed + tr * 17, cfg) for tr in range(trials)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {}
        idx = 0
        for _ in range(min(4, len(jobs))):
            futs[ex.submit(run_stage_a_worker, jobs[idx])] = idx
            idx += 1
        while futs and time.time() < p1_end:
            done, _ = wait(futs, timeout=5.0, return_when=FIRST_COMPLETED)
            for fut in done:
                futs.pop(fut)
                res = fut.result()
                if res["status"] == "SOLVED_PY":
                    ccx = res["ccx"]
                    print(f"  [k={k} tr={res['trial']}] PY SOLVED!! ccx={ccx}T (sp={res['sp']}, n_P={res['n_P']}, t={res['n_term']})", flush=True)
                    wdir = slot_out / f"win_py_{ccx}_tr{res['trial']}"
                    cert = c45_certify_and_save(
                        fam_dir, mask_path, wdir,
                        k, res["kmx"], res["changed"], max_toffolis=cap,
                        max_drift=1e-12 if geo_mask else 0.0,
                    )
                    if ccx < best_ccx:
                        best_ccx = ccx
                        best_res = cert
                        best_win_dir = wdir
                elif res["status"] == "STAGE_A_OK":
                    stage_a_pool.append(res)
                    print(f"  [k={k} tr={res['trial']}] STAGE_A_OK: n_P={res['n_P']} sp={res['sp']} sizes={res['sizes']} ({len(stage_a_pool)} pooled)", flush=True)
                elif res["status"] == "overcap_stageA":
                    print(f"  [k={k} tr={res['trial']}] overcap n_P={res['n_P']} sp={res['sp']} es={res['es']}", flush=True)
                if best_ccx <= stop_at:
                    break
                if idx < len(jobs) and time.time() < p1_end:
                    futs[ex.submit(run_stage_a_worker, jobs[idx])] = idx
                    idx += 1
            if best_ccx <= stop_at:
                break

    # Phase 2: Run C99+OpenMP 5-group (0t / 1t) on best Stage-A witnesses!
    stage_a_pool.sort(key=lambda r: (r["n_P"], -sum(len(v) for v in r["dirs"].values())))
    for si, st_a in enumerate(stage_a_pool):
        if best_ccx <= stop_at or time.time() >= deadline - 30.0:
            break
        rem = deadline - time.time() - 20.0
        b_s = min(rem, max(300.0, rem / max(1, min(4, len(stage_a_pool) - si))))
        print(f"  [k={k} 5grp #{si}] Running C99+OpenMP 5-group on n_P={st_a['n_P']} sp={st_a['sp']} ({b_s:.0f}s)...", flush=True)
        res5 = solve_stage_a_with_5group(tools_dir, st_a, k, min(cap, best_ccx - 1) if best_ccx <= cap else cap, b_s, seed + 5000 + si * 97)
        if res5 is not None:
            ccx = res5["ccx"]
            print(f"  *** [k={k} 5grp SOLVED!!] ccx={ccx}T (mode={res5['mode']}, n_P={res5['n_P']}, t={res5['n_term']}) ***", flush=True)
            wdir = slot_out / f"win_5grp_{ccx}_si{si}"
            cert = c45_certify_and_save(
                fam_dir, mask_path, wdir,
                k, res5["kmx"], res5["changed"], max_toffolis=cap,
                max_drift=1e-12 if geo_mask else 0.0,
            )
            if ccx < best_ccx:
                best_ccx = ccx
                best_res = cert
                best_win_dir = wdir

    # If integrated win, immediately run unmodified dfthcsos/verify.py!
    if best_res is not None and best_res.get("status") == "WIN_INTEGRATED" and best_win_dir is not None:
        cand_df = best_win_dir / "integrated_family" / "dfthcsos"
        if cand_df.is_dir():
            print(f"[OFFICIAL VERIFY] Running dfthcsos/verify.py on {cand_df} ...", flush=True)
            proc = subprocess.run(
                [sys.executable, str(comp_dir / "verifiers" / "dfthcsos" / "verify.py"), str(cand_df)],
                cwd=str(comp_dir / "verifiers"),
                capture_output=True, text=True, timeout=600,
            )
            print(proc.stdout[-800:], flush=True)
            (slot_out / "official_verify.log").write_text(proc.stdout + "\n" + proc.stderr)

    return dict(k=k, aaron_ccx=AARON_COSTS[k], best_ccx=best_ccx, saved=AARON_COSTS[k] - best_ccx, best_res=best_res, n_stage_a=len(stage_a_pool))

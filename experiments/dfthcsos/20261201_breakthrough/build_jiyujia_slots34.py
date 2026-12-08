#!/usr/bin/env python3
"""Build jiyujia Slots 3 & 4:
  Slot 3: jiyujia/qcc-chem-v91-k13k14-joint-20261203  (Joint k=13 -> k=14 dead-word planting, 411T -> <=410T!)
  Slot 4: jiyujia/qcc-chem-v91-k14-als-2t1t-20261203  (Pure-Python ALS-GF(2) 2t->1t / 1t->0t Stage-B + k=14 standalone!)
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

py_compile.compile(str(K14_MOD), doraise=True)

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
    "ir/angle_k_4.ir.json",
    "ir/angle_k_6.ir.json",
    "ir/angle_k_8.ir.json",
    "ir/angle_k_9.ir.json",
    "ir/angle_k_10.ir.json",
    "ir/angle_k_12.ir.json",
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
    k14_bytes = K14_MOD.read_bytes()
    ti = tarfile.TarInfo(name="k14_deadplant.py")
    ti.size = len(k14_bytes)
    tf.addfile(ti, io.BytesIO(k14_bytes))

xz_bytes = lzma.compress(buf.getvalue(), preset=6)
b64_str = base64.b64encode(xz_bytes).decode("ascii")
print(f"slots34 bundle tar={len(buf.getvalue())/1024:.1f} KB, xz={len(xz_bytes)/1024:.1f} KB, b64={len(b64_str)/1024:.1f} KB")

SLOT3_SCRIPT = '''#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-k13k14-joint-20261203: Joint k=13 -> k=14 Dead-Word Planting (411T -> <=410T, 0 chem error)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import base64
import glob
import io
import json
import lzma
import multiprocessing
import random
import shutil
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from functools import reduce
from operator import xor
from pathlib import Path

import numpy as np

V91_SCORE = 249036178.11
WORK_TMP = Path("/tmp/v91_k13k14_work")
OUT = Path("/kaggle/working")
SUMMARY_NAME = "v91_k13k14_joint_summary.json"
B64_BUNDLE = "__B64_BUNDLE__"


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
    raise FileNotFoundError("verifiers/dfthcsos/verify.py not found")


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
        "/kaggle/input/notebooks/jiyujia/qcc-chem-v91-prune-c-20261201/v91_base",
        "/kaggle/input/notebooks/ccjjllt/qcc-chem-gpu-turbo-v2-20261201/v91_base",
        "/kaggle/input/**/v91_base",
    ):
        for h in sorted(glob.glob(pat, recursive=True)):
            hp = Path(h)
            if (hp / "submission.npz").is_file() and (hp / "angle_k_0.kmb").is_file():
                return hp
    raise FileNotFoundError("v91_base not found")


def extract_bundle(v91_dir: Path):
    if WORK_TMP.exists():
        shutil.rmtree(WORK_TMP)
    WORK_TMP.mkdir(parents=True, exist_ok=True)
    raw = lzma.decompress(base64.b64decode(B64_BUNDLE))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r") as tf:
        tf.extractall(WORK_TMP)
    shutil.copytree(v91_dir, WORK_TMP / "family")


def _worker_init(work_tmp, km_dir):
    for p in (work_tmp, km_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    import k14_deadplant as KD
    KD.worker_init(work_tmp)


def _solve_one_slot_trial(args):
    work_tmp, words_bytes, words_shape, words_dtype, edges_bytes, edges_shape, edges_dtype, k, trial, seed, cap, sizes_opt, cover_s, affine_s, mu_s, specials = args
    import kickmix as km
    import k14_deadplant as KD
    from evidence import _geometry, _program

    root = Path(work_tmp)
    words = np.frombuffer(words_bytes, dtype=np.dtype(words_dtype)).reshape(words_shape).copy()
    edges = np.frombuffer(edges_bytes, dtype=np.dtype(edges_dtype)).reshape(edges_shape).copy()
    dead, _ = _geometry(words, edges)
    qv2 = np.load(root / "qv2_dead_mask.npy", allow_pickle=False)
    mask = (dead & qv2)[:, 5 * k : 5 * k + 5]
    grid, codec = KD.make_grid(words, k)
    d = codec.n
    splits = KD.split_order(mask, specials)
    special = splits[trial % len(splits)]
    reg = [c for c in range(1, 16) if c not in special]
    rng = random.Random(seed)
    if sizes_opt:
        sizes = tuple(sizes_opt)
    else:
        sizes = [(8, 8, 7), (8, 7, 8), (7, 8, 8)][(trial // len(splits)) % 3]
    profiles = {
        (8, 8, 7): [(18, 16, 12), (16, 16, 12), (18, 15, 11), (16, 15, 11)],
        (8, 7, 8): [(18, 12, 18), (16, 12, 18), (18, 11, 16), (16, 11, 16)],
        (7, 8, 8): [(15, 16, 16), (13, 16, 16), (15, 15, 16), (13, 15, 16)],
    }
    shapes = profiles[sizes]
    es = shapes[(trial // (len(splits) * (1 if sizes_opt else 3))) % len(shapes)]
    banks = KD.make_banks(grid, codec, mask, reg)
    lane_codes = [
        [codec.reduce(w << (7 * j))[1] for w in (4, 8, 16, 96) if codec.reduce(w << (7 * j))[0] == 0]
        for j in range(5)
    ]
    screen = KD.first_screen(banks, d, special, k)
    flag, P, blocks = [], [], []
    rec = dict(k=k, trial=trial, seed=seed, special=special, sizes=sizes, es=es, cap=cap)
    try:
        reserved_lanes = []
        for gi, width in enumerate(sizes):
            if gi == 0:
                us, core, plant, reserved_lanes = KD.first_block(
                    banks, d, width, sizes, lane_codes, rng, 100, screen, (trial % 2 == 0), trial
                )
                killed, keep = [], list(range(13))
            else:
                nrel = min(4, width // 2)
                us, killed, keep, core = KD.solve_later(
                    banks, d, flag, width, P, rng, 100, nrel, gi, k, special,
                    reserved_lanes=reserved_lanes, lane_codes=lane_codes,
                )
            rows = KD.cells_of_group(banks, us, P, len(flag), d, keep)
            info = KD.do_cover(rows, keep, killed, core, gi + 1, len(flag), P, rng, cover_s, es[gi])
            blocks.append(dict(planes=info["planes"], singles=info["singles"], e=info["e"], core=len(core), nk=len(killed)))
            KD.lock_group(banks, us, d)
            flag += us
        rec["blocks"] = blocks
        rec["stage_a_P"] = len(P)
        counts = [t for t in (1, 0, 2) if len(P) + 82 + t <= cap]
        if not counts:
            raise KD.Miss(f"Stage A {len(P)} prods exceed cap {cap}")
        changed = KD.joint_regular(grid, codec, mask, reg, flag, P, words, k, rng)
        exact, _ = KD.make_grid(changed, k, codec)
        target = [[KD.project(v, flag) for v in row] for row in exact]
        special_moves = {
            (b, c): [(KD.project(x, flag), w) for x, w in KD.word_moves(mask, codec, b, c)]
            for b in range(1, 76) for c in special
        }
        dirs = {key: [x for x, _ in moves] for key, moves in special_moves.items()}
        plan, edits = KD.deadplant_stage_b(
            P, target, 77, 1219, d, special,
            allowed=dirs, codewords={}, seed=seed,
            seconds=affine_s, terminal_counts=counts, attempt_seconds=18,
        )
        for (b, l), delta in edits.items():
            mv = special_moves[b, l]
            w = KD.combo(KD.representation([x for x, _ in mv], delta), [y for _, y in mv])
            for j in range(5):
                changed[16 * b + l, 5 * k + j] ^= (w >> (7 * j)) & 127
        _, kmx, stats = KD.deadplant_zero_pfix(
            changed, k, plan, seed=seed, seconds=mu_s, max_toffolis=cap
        )
        ccx = _program(km.Circuit(kmx))[3]["CCX"]
        if ccx > cap:
            raise KD.Miss(f"actual CCX {ccx} > cap {cap}")
        rec.update(status="accepted", ccx=int(ccx), n_term=int(plan["n_term"]), stats=stats,
                   kmx=kmx, changed_bytes=changed.tobytes())
        return rec
    except Exception as exc:
        rec.update(status="miss", reason=str(exc))
        return rec


def run_slot_pool(pool, work_tmp, km_dir, words, edges, k, cap, stop_at, n_trials, base_seed, specials, sizes_opt=None, cover_s=35.0, affine_s=95.0, mu_s=30.0, max_hits=3):
    w_bytes, e_bytes = words.tobytes(), edges.tobytes()
    w_shape, w_dtype = words.shape, str(words.dtype)
    e_shape, e_dtype = edges.shape, str(edges.dtype)
    pending = set()
    next_i = 0
    hits = []
    log_rows = []
    stop = False
    while pending or (not stop and next_i < n_trials):
        while not stop and len(pending) < 4 and next_i < n_trials:
            t_args = (str(work_tmp), w_bytes, w_shape, w_dtype, e_bytes, e_shape, e_dtype,
                      k, next_i, base_seed + next_i, cap, sizes_opt, cover_s, affine_s, mu_s, specials)
            pending.add(pool.submit(_solve_one_slot_trial, t_args))
            next_i += 1
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for fut in done:
            r = fut.result()
            slim = {kk: vv for kk, vv in r.items() if kk not in ("kmx", "changed_bytes")}
            log_rows.append(slim)
            print(f"  [k={k} tr={r['trial']:3d}] {r['status']} P={r.get('stage_a_P')} ccx={r.get('ccx')} blocks={r.get('blocks')} reason={r.get('reason')}", flush=True)
            if r["status"] == "accepted":
                hits.append(r)
                hits.sort(key=lambda x: x["ccx"])
                if len(hits) >= max_hits or hits[0]["ccx"] <= stop_at:
                    stop = True
    return hits, log_rows


def main():
    t0 = time.time()
    verif_dir = find_verif_dir()
    km_dir = find_km_dir(verif_dir)
    v91_dir = find_v91_dir()
    extract_bundle(v91_dir)
    for p in (str(WORK_TMP), str(km_dir), str(verif_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import dfthcsos.verify as V
    from evidence import accept_candidate

    family = WORK_TMP / "family"
    maskpath = WORK_TMP / "qv2_dead_mask.npy"
    with np.load(family / "submission.npz", allow_pickle=False) as z:
        base_words = z["angle_words"].copy()
        edges = z["tree_edges"].copy()

    best_verified = None
    verified_wins = []
    history = []

    def save_summary():
        (OUT / SUMMARY_NAME).write_text(json.dumps(dict(
            best_verified=best_verified,
            verified_wins=verified_wins,
            history=history,
            elapsed_s=round(time.time() - t0, 2),
        ), indent=2, default=str))

    def official_verify(tag, fam_dir):
        nonlocal best_verified
        res = V.verify(str(fam_dir))
        out = {}
        for kk, vv in res.items():
            if isinstance(vv, (np.floating, np.integer)):
                out[kk] = vv.item()
            elif isinstance(vv, dict):
                out[kk] = {k2: (v2.item() if isinstance(v2, (np.floating, np.integer)) else v2) for k2, v2 in vv.items()}
            else:
                out[kk] = vv
        (OUT / f"official_{tag}.json").write_text(json.dumps(out, indent=2, default=str))
        score = out.get("score")
        delta = None if score is None else float(score) - V91_SCORE
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={out.get('status')} score={score} delta={delta} lam_eff={out.get('lambda_eff')} T={out.get('toffoli_count')} Q={out.get('num_qubits')} ***", flush=True)
        if out.get("status") == "PASS" and score is not None:
            verified_wins.append(dict(tag=tag, score=score, delta=delta, toffoli_count=out.get("toffoli_count"),
                                      num_qubits=out.get("num_qubits"), lambda_eff=out.get("lambda_eff"),
                                      metrics=out.get("metrics"), resources=out.get("resources")))
            if float(score) < V91_SCORE:
                pdir = OUT / f"pass_{tag}"
                if pdir.exists(): shutil.rmtree(pdir)
                shutil.copytree(fam_dir, pdir)
            if best_verified is None or float(score) < float(best_verified["score"]):
                best_verified = {**out, "tag": tag}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists(): shutil.rmtree(bdir)
                shutil.copytree(fam_dir, bdir)
                print(f"  *** NEW BEST VERIFIED {float(score):,.2f} -> {bdir} ***", flush=True)
        save_summary()
        return out

    sp13 = [(11, 3), (4, 13), (5, 13), (8, 13), (4, 8), (6, 9)]
    sp14 = [(4, 13), (5, 13), (8, 13), (4, 8), (6, 9), (5, 11)]

    with ProcessPoolExecutor(
        max_workers=4,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_worker_init,
        initargs=(str(WORK_TMP), str(km_dir)),
    ) as pool:
        # STAGE 1: Find k=13 winners <= 205 T (V91 k=13 is 206 T!)
        print("=== STAGE 1: k=13 dead-word planting (cap <= 205 T vs V91=206 T!) ===", flush=True)
        hits13, logs13 = run_slot_pool(
            pool, WORK_TMP, km_dir, base_words, edges, k=13, cap=205, stop_at=202,
            n_trials=96, base_seed=1300, specials=sp13, cover_s=38.0, affine_s=95.0, mu_s=30.0, max_hits=4
        )
        (OUT / "k13_trials.json").write_text(json.dumps(logs13, indent=2, default=str))
        history.append(dict(stage="k13_wave1", n_trials=len(logs13), n_hits=len(hits13), best_ccx=hits13[0]["ccx"] if hits13 else None))
        save_summary()

        # STAGE 2: For each k=13 winner (T13 <= 205), re-compile k=14 on changed_words_13 with cap = 410 - T13!
        for hi, h13 in enumerate(hits13):
            t13 = h13["ccx"]
            cap14 = 410 - t13  # e.g., T13=205 -> cap14=205; T13=204 -> cap14=206!!
            print(f"\\n=== STAGE 2 [{hi}]: k=13 hit {t13}T -> compiling k=14 with cap={cap14}T (target T13+T14 <= 410 < 411!) ===", flush=True)
            w13 = np.frombuffer(h13["changed_bytes"], dtype=base_words.dtype).reshape(base_words.shape).copy()
            hits14, logs14 = run_slot_pool(
                pool, WORK_TMP, km_dir, w13, edges, k=14, cap=cap14, stop_at=cap14 - 3,
                n_trials=80, base_seed=1400 + 200 * hi, specials=sp14, cover_s=38.0, affine_s=100.0, mu_s=30.0, max_hits=2
            )
            (OUT / f"k14_after_h13_{hi}_trials.json").write_text(json.dumps(logs14, indent=2, default=str))
            history.append(dict(stage=f"k14_after_h13_{hi}", t13=t13, cap14=cap14, n_hits=len(hits14), best_ccx=hits14[0]["ccx"] if hits14 else None))
            save_summary()
            for hj, h14 in enumerate(hits14):
                tag = f"joint_k13_{t13}_k14_{h14['ccx']}_{hi}_{hj}"
                dest = WORK_TMP / f"cand_{tag}"
                if dest.exists(): shutil.rmtree(dest)
                try:
                    ev = accept_candidate(family, 13, h13["kmx"], maskpath, dest, companions={14: h14["kmx"]})
                    (OUT / f"evidence_{tag}.json").write_text(json.dumps(ev, indent=2, default=str))
                    print(f"  *** ACCEPT_CANDIDATE OK [{tag}]: saved={ev['toffolis_saved_per_pass']} T/pass, max_u_diff={ev['max_abs_float64_u_difference']} ***", flush=True)
                    official_verify(tag, dest / "dfthcsos")
                except Exception as exc:
                    print(f"  [{tag}] accept_candidate failed: {exc}", flush=True)
                    history.append(dict(stage=tag, error=str(exc)))
                    save_summary()

        # FALLBACK STAGE 3: If time < 7200s, also run k=13 with cap=204 deeper search (50s cover) + k=14!
        if time.time() - t0 < 5400 and best_verified is None:
            print("\\n=== STAGE 3: Deep k=13 (50s cover, cap=205) -> k=14 ===", flush=True)
            hits13b, logs13b = run_slot_pool(
                pool, WORK_TMP, km_dir, base_words, edges, k=13, cap=205, stop_at=201,
                n_trials=80, base_seed=5300, specials=sp13, cover_s=50.0, affine_s=120.0, mu_s=30.0, max_hits=3
            )
            (OUT / "k13_deep_trials.json").write_text(json.dumps(logs13b, indent=2, default=str))
            for hi, h13 in enumerate(hits13b):
                t13 = h13["ccx"]
                cap14 = 410 - t13
                w13 = np.frombuffer(h13["changed_bytes"], dtype=base_words.dtype).reshape(base_words.shape).copy()
                hits14, logs14 = run_slot_pool(
                    pool, WORK_TMP, km_dir, w13, edges, k=14, cap=cap14, stop_at=cap14 - 3,
                    n_trials=80, base_seed=6400 + 200 * hi, specials=sp14, cover_s=50.0, affine_s=120.0, mu_s=30.0, max_hits=2
                )
                for hj, h14 in enumerate(hits14):
                    tag = f"deep_k13_{t13}_k14_{h14['ccx']}_{hi}_{hj}"
                    dest = WORK_TMP / f"cand_{tag}"
                    if dest.exists(): shutil.rmtree(dest)
                    try:
                        ev = accept_candidate(family, 13, h13["kmx"], maskpath, dest, companions={14: h14["kmx"]})
                        (OUT / f"evidence_{tag}.json").write_text(json.dumps(ev, indent=2, default=str))
                        official_verify(tag, dest / "dfthcsos")
                    except Exception as exc:
                        print(f"  [{tag}] accept_candidate failed: {exc}", flush=True)

    save_summary()
    print(f"\\nALL DONE in {time.time()-t0:.1f}s! Best verified: {best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()
'''

SLOT4_SCRIPT = '''#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-k14-als-2t1t-20261203:
  Phase A: Pure-Python multi-probe + ALS-GF(2) Stage-B 2t->1t crusher on V91 k=13,9,10,3,2,6 (0 word edits!) & k=14 (1t->0t, 44 special dead words!)
  Phase B: Deep k=14 standalone dead-word planting (ALS-boosted Stage B + v7 bit-slice + fresh seeds 5014..8014!)
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import base64
import glob
import io
import json
import lzma
import multiprocessing
import random
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import numpy as np

V91_SCORE = 249036178.11
WORK_TMP = Path("/tmp/v91_als_work")
OUT = Path("/kaggle/working")
SUMMARY_NAME = "v91_k14_als_2t1t_summary.json"
B64_BUNDLE = "__B64_BUNDLE__"
DEFAULT_PAIRS = {2: (5, 13), 3: (7, 3), 4: (3, 7), 6: (4, 11), 8: (11, 4), 9: (13, 7), 10: (7, 6), 12: (6, 8), 13: (11, 3), 14: (6, 9)}
V91_COSTS = {2: 213, 3: 212, 4: 212, 6: 213, 8: 205, 9: 212, 10: 212, 12: 209, 13: 206, 14: 205}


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
    raise FileNotFoundError("verifiers/dfthcsos/verify.py not found")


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
        "/kaggle/input/notebooks/jiyujia/qcc-chem-v91-prune-c-20261201/v91_base",
        "/kaggle/input/notebooks/ccjjllt/qcc-chem-gpu-turbo-v2-20261201/v91_base",
        "/kaggle/input/**/v91_base",
    ):
        for h in sorted(glob.glob(pat, recursive=True)):
            hp = Path(h)
            if (hp / "submission.npz").is_file() and (hp / "angle_k_0.kmb").is_file():
                return hp
    raise FileNotFoundError("v91_base not found")


def extract_bundle(v91_dir: Path):
    if WORK_TMP.exists():
        shutil.rmtree(WORK_TMP)
    WORK_TMP.mkdir(parents=True, exist_ok=True)
    raw = lzma.decompress(base64.b64decode(B64_BUNDLE))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r") as tf:
        tf.extractall(WORK_TMP)
    shutil.copytree(v91_dir, WORK_TMP / "family")


def _worker_init(work_tmp, km_dir):
    for p in (work_tmp, km_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    import k14_deadplant as KD
    KD.worker_init(work_tmp)


def _als_dp_column(P, target, col, width, tm, owned, a2, dirs, warm, pin, hints, rng, deadline):
    import k14_deadplant as KD
    from affine_stage_b import _eval, _xor, _remaining
    nb = len(dirs)
    goals = [target[b][col] for b in range(nb)]
    spaces, used_order, gm = KD._dp_spaces(P, width, tm, owned, dirs)
    used = set(used_order)
    found = None
    best_zero = 0
    d_offset = 1 + 5 * len(P)
    # Try multiple frame seeds + ALS-GF(2) polish!
    for restart in range(6):
        if time.monotonic() >= deadline:
            break
        frame = KD._dp_frames(P, goals, width, a2, used, spaces, warm, False, rng, deadline)
        if frame[4]:
            found = frame[:4]
            break
        labels, x, y, dvec = list(frame[0]), list(frame[1]), list(frame[2]), list(frame[3])
        for it in range(10):
            if time.monotonic() >= deadline:
                break
            errs = []
            for b in range(nb):
                code = labels[b]; tag = 1 | (code << 1)
                direct = _xor(w for i, w in enumerate(dvec) if (tag >> i) & 1)
                r = goals[b] ^ direct ^ KD._dp_control_value(P, a2, b, code, x, y)
                errs.append((spaces[b]["rem"](r)[0].bit_count(), b))
            n_zero = sum(1 for e, _ in errs if e == 0)
            if n_zero > best_zero:
                best_zero = n_zero
            if n_zero == nb:
                found = (labels, x, y, dvec)
                break
            side = [None if j in used else ((it + restart) & 1 if j in a2 else 0) for j in range(len(P))]
            if it % 3 == 2:
                side = [None if j in used else (rng.randrange(2) if j in a2 else 0) for j in range(len(P))]
            z_b = [b for e, b in errs if e == 0]; rng.shuffle(z_b)
            nz_b = [b for e, b in errs if e > 0]; rng.shuffle(nz_b)
            # Occasionally put a few failing banks FIRST to escape local plateaus!
            order = (nz_b[:4] + z_b + nz_b[4:]) if (it >= 3 and it % 2 == 1) else (z_b + nz_b)
            pf = {}
            for b in order:
                code = labels[b]; tag = 1 | (code << 1); sub = spaces[b]
                residual = goals[b] ^ KD._dp_control_value(P, a2, b, code, x, y)
                rhs = sub["rem"](residual)[0]
                eq = [((rhs >> q) & 1) for q in range(width)]
                for q, dual in enumerate(sub["dual"]):
                    if dual:
                        for i in range(5):
                            if (tag >> i) & 1:
                                eq[q] ^= dual << (d_offset + width * i)
                for j, mask in enumerate(sub["pm"]):
                    if side[j] is None:
                        continue
                    opp = (((P[j]["A1"] >> b) ^ _eval(y[j], code)) if side[j] == 0 else ((a2[j] >> b) ^ _eval(x[j], code)))
                    if opp & 1:
                        term = tag << (1 + 5 * j)
                        while mask:
                            bit = mask & -mask
                            eq[bit.bit_length() - 1] ^= term
                            mask ^= bit
                KD._dp_extend(pf, eq)
            sol = KD._dp_row_solve(pf)
            for j, ori in enumerate(side):
                if ori is not None:
                    (x if ori == 0 else y)[j] ^= (sol >> (1 + 5 * j)) & 31
            dvec = [(sol >> (d_offset + width * i)) & ((1 << width) - 1) for i in range(5)]
            n_zero2 = 0
            for b in range(nb):
                best_c, best_e = labels[b], width + 1
                for code in range(16):
                    tag = 1 | (code << 1)
                    direct = _xor(w for i, w in enumerate(dvec) if (tag >> i) & 1)
                    r = goals[b] ^ direct ^ KD._dp_control_value(P, a2, b, code, x, y)
                    e = spaces[b]["rem"](r)[0].bit_count()
                    if e < best_e:
                        best_e, best_c = e, code
                        if e == 0:
                            break
                labels[b] = best_c
                if best_e == 0:
                    n_zero2 += 1
            if n_zero2 > best_zero:
                best_zero = n_zero2
            if n_zero2 == nb:
                found = (labels, x, y, dvec)
                break
        if found is not None:
            break
    if found is None:
        return None, {}, f"ALS max_zero={best_zero}/{nb}"
    labels, x, y, readout = found
    coeffs = [0] * len(gm)
    edits = {}
    for b, code in enumerate(labels):
        tag = 1 | (code << 1)
        direct = _xor(m for i, m in enumerate(readout) if (tag >> i) & 1)
        residual = goals[b] ^ direct ^ KD._dp_control_value(P, a2, b, code, x, y)
        outside, coeff = spaces[b]["rem"](residual)
        if outside:
            return None, {}, "inadmissible residual"
        for i in range(len(gm)):
            coeffs[i] |= ((coeff >> i) & 1) << b
        delta = _xor(w for i, w in enumerate(spaces[b]["extra"], len(gm)) if (coeff >> i) & 1)
        if delta:
            edits[(b, col)] = delta
    s = dict(codes=labels, x=x, y=y, readout=readout, terminals=coeffs[:len(tm)], assigned=dict(zip(used_order, coeffs[len(tm):])))
    return s, edits, "ALS-GF2"


def _stageb_worker(args):
    work_tmp, k, nt, seed, budget_s, use_dead = args
    import kickmix as km
    import k14_deadplant as KD
    from evidence import _geometry, _program
    from h9_drop import planes, ro_masks, expand, values, ev
    from affine_stage_b import _emit_plan, _mask_order

    root = Path(work_tmp)
    sp = DEFAULT_PAIRS[k]
    reg = [l for l in range(1, 16) if l not in sp]
    with np.load(root / "family" / "submission.npz", allow_pickle=False) as z:
        words, edges = z["angle_words"].copy(), z["tree_edges"]
    grid, codec = KD.make_grid(words, k)
    d = codec.n
    ir = json.loads((root / "ir" / f"angle_k_{k}.ir.json").read_text())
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

    special_moves = {}
    dirs = {c: [()] * 76 for c in sp}
    if use_dead:
        dead, _ = _geometry(words, edges)
        qv2 = np.load(root / "qv2_dead_mask.npy", allow_pickle=False)
        mask = (dead & qv2)[:, 5 * k : 5 * k + 5]
        for c in sp:
            lst = [()]
            for b in range(1, 76):
                mv = [(x, w) for x, w in KD.word_moves(mask, codec, b, c)]
                special_moves[(b, c)] = mv
                lst.append(tuple(x for x, _ in mv))
            dirs[c] = lst

    singles = [j for j, p in enumerate(P) if not p["y2"]]
    base_a2 = {j: int(p["A2"]) for j, p in enumerate(P) if p["y2"]}
    rng = random.Random(seed)
    end = time.monotonic() + budget_s
    attempts = 0
    best_msg = ""
    while time.monotonic() < end:
        attempts += 1
        tm = _mask_order(P, d, rng)[:nt] if nt else []
        order = list(sp); rng.shuffle(order)
        pairs = singles[:]; rng.shuffle(pairs)
        sols, edits, a2 = {}, {}, dict(base_a2)
        for idx, col in enumerate(order):
            lim = min(end, time.monotonic() + 3.5)
            try:
                s, de, msg = _als_dp_column(P, grid, col, d, tm, pairs[idx::2], a2, dirs[col], [None] * 76, False, {}, rng, lim)
            except TimeoutError:
                s, de, msg = None, {}, "probe timeout"
            best_msg = msg
            if s is None:
                break
            sols[col] = s
            edits.update(de)
            a2.update(s["assigned"])
        if len(sols) == 2:
            final = [list(row) for row in grid]
            changed = words.copy()
            for (b, c), delta in edits.items():
                final[b][c] ^= delta
                mv = special_moves[(b, c)]
                w = KD.combo(KD.representation([x for x, _ in mv], delta), [y for _, y in mv])
                for j in range(5):
                    changed[16 * b + c, 5 * k + j] ^= (w >> (7 * j)) & 127
            plan = _emit_plan(P, final, 77, 1219, list(sp), tm, sols, a2)
            cap = V91_COSTS[k] - 1
            try:
                _, kmx, stats = KD.deadplant_zero_pfix(changed, k, plan, seed=seed, seconds=30, max_toffolis=cap)
                ccx = _program(km.Circuit(kmx))[3]["CCX"]
                if ccx <= cap:
                    return dict(status="accepted", k=k, nt=nt, ccx=int(ccx), attempts=attempts, kmx=kmx, edits=len(edits))
            except Exception as exc:
                best_msg = f"zero_pfix: {exc}"
    return dict(status="miss", k=k, nt=nt, attempts=attempts, last=best_msg)


def main():
    t0 = time.time()
    verif_dir = find_verif_dir()
    km_dir = find_km_dir(verif_dir)
    v91_dir = find_v91_dir()
    extract_bundle(v91_dir)
    for p in (str(WORK_TMP), str(km_dir), str(verif_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import dfthcsos.verify as V
    from evidence import accept_candidate

    family = WORK_TMP / "family"
    maskpath = WORK_TMP / "qv2_dead_mask.npy"
    best_verified = None
    verified_wins = []
    results = []

    def save_summary():
        (OUT / SUMMARY_NAME).write_text(json.dumps(dict(
            best_verified=best_verified,
            verified_wins=verified_wins,
            results=results,
            elapsed_s=round(time.time() - t0, 2),
        ), indent=2, default=str))

    def official_verify(tag, fam_dir):
        nonlocal best_verified
        res = V.verify(str(fam_dir))
        out = {}
        for kk, vv in res.items():
            if isinstance(vv, (np.floating, np.integer)):
                out[kk] = vv.item()
            elif isinstance(vv, dict):
                out[kk] = {k2: (v2.item() if isinstance(v2, (np.floating, np.integer)) else v2) for k2, v2 in vv.items()}
            else:
                out[kk] = vv
        (OUT / f"official_{tag}.json").write_text(json.dumps(out, indent=2, default=str))
        score = out.get("score")
        delta = None if score is None else float(score) - V91_SCORE
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={out.get('status')} score={score} delta={delta} T={out.get('toffoli_count')} ***", flush=True)
        if out.get("status") == "PASS" and score is not None:
            verified_wins.append(dict(tag=tag, score=score, delta=delta, toffoli_count=out.get("toffoli_count"),
                                      num_qubits=out.get("num_qubits"), lambda_eff=out.get("lambda_eff")))
            if float(score) < V91_SCORE:
                pdir = OUT / f"pass_{tag}"
                if pdir.exists(): shutil.rmtree(pdir)
                shutil.copytree(fam_dir, pdir)
            if best_verified is None or float(score) < float(best_verified["score"]):
                best_verified = {**out, "tag": tag}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists(): shutil.rmtree(bdir)
                shutil.copytree(fam_dir, bdir)
        save_summary()
        return out

    # PHASE A: Pure-Python ALS-GF(2) Stage-B 2t->1t / 1t->0t sweep (~20 min across 7 slots!)
    print("=== PHASE A: ALS-GF(2) Stage-B 2t->1t (k=13,9,10,3,2,6) & 1t->0t (k=14) ===", flush=True)
    jobs = [
        (14, 0, True, 180.0),
        (13, 1, False, 160.0),
        (9, 1, False, 150.0),
        (10, 1, False, 150.0),
        (3, 1, False, 150.0),
        (2, 1, False, 140.0),
        (6, 1, False, 140.0),
    ]
    with ProcessPoolExecutor(
        max_workers=4,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_worker_init,
        initargs=(str(WORK_TMP), str(km_dir)),
    ) as pool:
        stacked_comp = {}
        for k, nt, use_dead, sec in jobs:
            futs = [pool.submit(_stageb_worker, (str(WORK_TMP), k, nt, 7000 + 100 * k + w, sec, use_dead)) for w in range(4)]
            hit = None
            for f in futs:
                r = f.result()
                slim = {kk: vv for kk, vv in r.items() if kk != "kmx"}
                print(f"  [Phase A k={k} nt={nt}] {slim}", flush=True)
                results.append(slim)
                if r["status"] == "accepted" and hit is None:
                    hit = r
            save_summary()
            if hit is not None:
                tag = f"stageb_k{k}_nt{nt}_{hit['ccx']}T"
                dest = WORK_TMP / f"cand_{tag}"
                if dest.exists(): shutil.rmtree(dest)
                ev = accept_candidate(family, k, hit["kmx"], maskpath, dest)
                (OUT / f"evidence_{tag}.json").write_text(json.dumps(ev, indent=2, default=str))
                official_verify(tag, dest / "dfthcsos")
                stacked_comp[k] = hit["kmx"]
        if len(stacked_comp) >= 2:
            ks = sorted(stacked_comp)
            k0 = ks[0]
            comps = {kk: stacked_comp[kk] for kk in ks[1:]}
            dest = WORK_TMP / "cand_stacked_stageb"
            if dest.exists(): shutil.rmtree(dest)
            ev = accept_candidate(family, k0, stacked_comp[k0], maskpath, dest, companions=comps)
            official_verify("stacked_stageb", dest / "dfthcsos")

    # PHASE B: Fresh-seed k=14 standalone v7 (8,7,8 + 8,8,7 + 7,8,8, 45s cover)
    print("\\n=== PHASE B: Deep k=14 standalone v7 (fresh seeds 5014..7014) ===", flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = ":".join([str(WORK_TMP), str(km_dir), str(verif_dir), env.get("PYTHONPATH", "")])
    for tag, extra in [
        ("k14_s4_878", ["--geo-mask", "--adaptive-core", "--workers", "4",
                        "--special", "4,13", "--special", "5,13", "--special", "8,13", "--special", "4,8", "--special", "6,9",
                        "--sizes", "8,7,8", "--cap", "204", "--stop-at", "199", "--trials", "64", "--seed", "5014",
                        "--cover-seconds", "45", "--affine-seconds", "105", "--probe-seconds", "16", "--mu-seconds", "30"]),
        ("k14_s4_887", ["--geo-mask", "--adaptive-core", "--workers", "4",
                        "--special", "4,13", "--special", "5,13", "--special", "8,13", "--special", "4,8", "--special", "6,9",
                        "--sizes", "8,8,7", "--cap", "204", "--stop-at", "199", "--trials", "64", "--seed", "6014",
                        "--cover-seconds", "45", "--affine-seconds", "105", "--probe-seconds", "16", "--mu-seconds", "30"]),
        ("k14_s4_788", ["--geo-mask", "--adaptive-core", "--workers", "4",
                        "--special", "4,13", "--special", "5,13", "--special", "8,13", "--special", "4,8", "--special", "6,9",
                        "--sizes", "7,8,8", "--cap", "204", "--stop-at", "199", "--trials", "64", "--seed", "7014",
                        "--cover-seconds", "45", "--affine-seconds", "105", "--probe-seconds", "16", "--mu-seconds", "30"]),
    ]:
        w_out = WORK_TMP / f"wave_{tag}"
        if w_out.exists(): shutil.rmtree(w_out)
        cmd = [sys.executable, str(WORK_TMP / "k14_deadplant.py"), str(WORK_TMP), str(w_out)] + extra
        print(f"\\n--- WAVE {tag} ---", flush=True)
        proc = subprocess.run(cmd, env=env)
        for fn in ("trials.jsonl", "evidence.json", "plant.json"):
            fp = w_out / fn
            if fp.is_file():
                shutil.copy2(fp, OUT / f"{tag}_{fn}")
        if proc.returncode == 0 and (w_out / "dfthcsos").is_dir():
            official_verify(tag, w_out / "dfthcsos")
        results.append(dict(wave=tag, rc=proc.returncode))
        save_summary()

    save_summary()
    print(f"\\nALL DONE in {time.time()-t0:.1f}s! Best verified: {best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()
'''

SPECS = [
    dict(
        kdir=BASE / "kaggle_jiyujia_v91_k13k14_joint",
        slug="jiyujia/qcc-chem-v91-k13k14-joint-20261203",
        title="qcc-chem-v91-k13k14-joint-20261203",
        code_file="run_kaggle_jiyujia_k13k14_joint.py",
        src=SLOT3_SCRIPT.replace("__B64_BUNDLE__", b64_str),
    ),
    dict(
        kdir=BASE / "kaggle_jiyujia_v91_k14_als_2t1t",
        slug="jiyujia/qcc-chem-v91-k14-als-2t1t-20261203",
        title="qcc-chem-v91-k14-als-2t1t-20261203",
        code_file="run_kaggle_jiyujia_k14_als_2t1t.py",
        src=SLOT4_SCRIPT.replace("__B64_BUNDLE__", b64_str),
    ),
]

for sp in SPECS:
    kdir = sp["kdir"]
    kdir.mkdir(parents=True, exist_ok=True)
    out_py = kdir / sp["code_file"]
    out_py.write_text(sp["src"])
    py_compile.compile(str(out_py), doraise=True)
    meta = {
        "id": sp["slug"],
        "title": sp["title"],
        "code_file": sp["code_file"],
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [
            "google-verifiable-quantum-circuit-compilation"
        ],
        "kernel_sources": [
            "jiyujia/qcc-chem-v91-prune-c-20261201"
        ],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {out_py} ({out_py.stat().st_size/1024:.1f} KB) OK!")

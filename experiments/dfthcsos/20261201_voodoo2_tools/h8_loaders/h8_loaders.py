# Copyright 2026 James Barlow
# SPDX-License-Identifier: Apache-2.0
# Part of h8-loaders (QV2 chemistry loader rebuild). Written with AI assistance (Claude, Fable; Anthropic) under the owner's direction.
"""h8_loaders: rebuild the ten "wired" chemistry angle loaders of a dfthcsos family with mixed caches (H8).

    python3 h8_loaders.py replay FAMILY_DIR OUT_DIR [--plans DIR] [--loaders 2,3,4,6,9,10,12,8,13,14]
    python3 h8_loaders.py search FAMILY_DIR OUT_DIR --kit THEMBONES_CHEM_TOOLS [--loaders ...] [--b-seconds 600]

FAMILY_DIR holds angle_k_0.kmx .. angle_k_14.kmx and submission.npz (the family to improve; QV2's comes from team
ThemBones' generator run inside the QV2 notebook, then our weights refit). The steps:

  lift     loader_ir.py: every loader becomes an IR (cached ANDs, products, readout), checked forward and in reverse
           on all 2,048 addresses.
  search   (search mode only) per loader: ThemBones' unchanged chem_c4_dump.py writes the loader's target in the cell
           basis (banks x low columns x output bits); stage A covers the 13 regular low columns with products in three
           output groups (g1, g2, g3: Fable's swap search in the Grassmann graph, using the kit's exact pricer read-only);
           stage B adds 8 mixed caches [low = 7 or 14]·g(bank) and a few terminal products for the two special columns;
           verify.py and verifyB.py re-check each plan from the dump alone. Writes plans/k<K>.json.
  stage C  stage_c.py: plan -> loader IR. Keeps the loader's own 68 high + 6 low caches, adds the plan's mixed caches
           and products; every factor is solved as an exact linear form over the wires live at that point, plus one
           correction product where the bank-only remainder leaves the 68-cache span; the readout is solved against the
           real new words and asserted on all 1,219 table addresses.
  emit     loader_emit.py --check: IR -> .kmx, then simulates the whole chain forward and in reverse.
  assemble FAMILY_DIR with the rebuilt loaders swapped in -> OUT_DIR/dfthcsos (verify it with the official verifier).

replay uses the pinned plans in plans/ (outputs of the search above on QV2's own target, listed with hashes in
plans/MANIFEST.json) and is deterministic. search reruns the planning; it is randomized and time-budgeted, so its plans
(and Toffoli counts) can differ run to run.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = [2, 3, 4, 6, 9, 10, 12, 8, 13, 14]


def run(cmd, cwd=None, env=None, log=None):
    t = time.time()
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, capture_output=True, text=True)
    if log:
        Path(log).write_text(r.stdout + r.stderr)
    if r.returncode:
        raise SystemExit(f"FAILED ({r.returncode}) {' '.join(map(str, cmd))}\n{(r.stdout + r.stderr)[-3000:]}")
    return r.stdout, time.time() - t


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def search_one(K, family, kit, work, b_seconds):
    w = Path(work).resolve() / f"k{K}"; (w / "a3").mkdir(parents=True, exist_ok=True); (w / "b").mkdir(exist_ok=True)
    env = dict(os.environ, CHEM_BROT="7", H8_KIT=str(kit))
    dump = w / "dump.json"
    code = (f"import sys, runpy; sys.path.insert(0, {str(kit)!r}); sys.argv = ['chem_c4_dump.py'] + sys.argv[1:]; "
            f"runpy.run_path({str(Path(kit) / 'chem_c4_dump.py')!r}, run_name='__main__')")
    run([sys.executable, "-c", code, Path(family) / "submission.npz", "--k", K, "--plan", "6,6,6:1:0:0,6:1:2:1",
         "--stop", "153", "--seeds", "0-3", "--out", dump], env=env, log=w / "dump.log")
    env["H8_DUMP"] = str(dump)
    nb = json.load(open(dump))["nb"]
    e3, t3 = (13, 42) if nb >= 24 else (9, 37)
    S = HERE / "search"; best = None
    for s in (2, 3, 4):
        try:
            run([sys.executable, S / "g1.py", s], cwd=w / "a3", env=env, log=w / f"a3/g1_s{s}.log")
            run([sys.executable, S / "g2.py", s, 16, 200, 44, f"g1_s{s}.json"], cwd=w / "a3", env=env, log=w / f"a3/g2_s{s}.log")
            out = f"all_s{s}.json"
            run([sys.executable, S / "g3.py", s, e3, 150, t3, f"g12_s{s}_e16.json", 3], cwd=w / "a3",
                env=dict(env, G3_OUT=out), log=w / f"a3/g3_s{s}.log")
            v, _ = run([sys.executable, S / "verify.py", out], cwd=w / "a3", env=env, log=w / f"a3/verify_s{s}.log")
            n = int(re.search(r"products (\d+)", v).group(1))
            if best is None or n < best[0]: best = (n, w / "a3" / out)
        except SystemExit as e:
            (w / f"a3/fail_s{s}.txt").write_text(str(e))
    if best is None:
        raise SystemExit(f"k{K}: no stage-A plan")
    run([sys.executable, S / "b2.py", best[1], "0,1,8,9,16", 1, "plan.json", b_seconds], cwd=w / "b", env=env, log=w / "b/b2.log")
    v, _ = run([sys.executable, S / "verifyB.py", "plan.json"], cwd=w / "b", env=env, log=w / "b/verifyB.log")
    return w / "b/plan.json", dict(outputs=nb, stage_a_products=best[0], verifyB=v.strip().splitlines()[-1])


def as_kmx(family, out, kickmix_dir=None):
    """The lifter reads .kmx text. A family written as .kmb (as the kit writes it) is converted with kickmix."""
    family = Path(family)
    if all((family / f"angle_k_{k}.kmx").is_file() for k in range(15)):
        return family
    if kickmix_dir:
        sys.path.insert(0, str(kickmix_dir))
    import kickmix as km
    dst = Path(out) / "family-kmx"; dst.mkdir(parents=True, exist_ok=True)
    for f in family.iterdir():
        if f.suffix == ".kmb" and f.name.startswith("angle_k_"):
            km.Circuit.from_file(str(f), format="kmb").to_file(str(dst / (f.stem + ".kmx")), format="kmx")
        elif f.suffix not in (".kmb", ".kmx"):
            shutil.copy(f, dst / f.name)
    return dst


def replay(family, out, plans, loaders, kickmix_dir=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    family = as_kmx(family, out, kickmix_dir)
    res = dict(loaders={}, plans={}, family_in=str(family))
    run([sys.executable, HERE / "loader_ir.py", family, out / "ir-0"], log=out / "lift.log")
    prev = out / "ir-0"
    # H9 (P, 1 Dec): plans/H9.json maps a loader to a dead-word plan; its unused angle words (dead cells, never read by
    # the official reconstruction) become don't-cares and the table takes whatever that loader writes there.
    h9f = Path(plans) / "H9.json"
    h9 = {int(k): v for k, v in json.load(open(h9f)).items()} if h9f.is_file() else {}
    words = None
    if h9:
        import numpy as np
        npz_in = family / "submission.npz"
        words = out / "words-0.npy"; np.save(words, np.load(npz_in)["angle_words"])
    for K in loaders:
        p = Path(plans) / (h9[K]["plan"] if K in h9 else f"k{K}.json"); res["plans"][K] = sha(p)
        nxt = out / f"ir-{K}"
        env = None
        if K in h9:
            w_out = out / f"words-{K}.npy"
            env = dict(os.environ, H9_WORDS=str(words), H9_CHECK_NPZ=str(npz_in),
                       H9_DEAD=str(Path(plans) / h9[K]["dead"]), H9_WORDS_OUT=str(w_out))
            res.setdefault("h9", {})[K] = dict(plan=h9[K]["plan"], dead_sha256=sha(Path(plans) / h9[K]["dead"]))
        o, _ = run([sys.executable, HERE / "stage_c.py", p, prev, nxt, K], log=out / f"stage_c_k{K}.log", env=env)
        if K in h9:
            words = w_out
        res["loaders"][K] = dict(stage_c=o.strip().splitlines()[-1])
        prev = nxt
    o, _ = run([sys.executable, HERE / "loader_emit.py", prev, out / "emit", "--check"], log=out / "emit.log")
    rows = {}
    for line in o.splitlines():
        try:
            r = json.loads(line); rows[r["loader"]] = r
        except (ValueError, KeyError):
            pass
    dst = out / "dfthcsos"; shutil.copytree(family, dst, dirs_exist_ok=True)
    for K in loaders:
        r = rows[f"angle_k_{K}.kmx"]
        assert r.get("clean") and r.get("reverse_ok") and r["qubits"] <= 128, (K, r)
        shutil.copy(out / "emit" / f"angle_k_{K}.kmx", dst / f"angle_k_{K}.kmx")
        res["loaders"][K].update(toffolis=r["toffolis"], qubits=r["qubits"], kmx_sha256=sha(dst / f"angle_k_{K}.kmx"))
    if h9:                                           # write the table with the H9 loaders' actual words
        import numpy as np
        z = dict(np.load(npz_in)); W = np.load(words)
        assert W.shape == z["angle_words"].shape
        res["h9_words_changed"] = int((W != z["angle_words"]).sum())
        z["angle_words"] = W.astype(z["angle_words"].dtype)
        np.savez(dst / "submission.npz", **z)
        res["npz_sha256"] = sha(dst / "submission.npz")
    res["total_loader_toffolis_per_pass"] = sum(rows[f"angle_k_{k}.kmx"]["toffolis"] for k in range(15))
    json.dump(res, open(out / "h8_result.json", "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["replay", "search"])
    ap.add_argument("family"); ap.add_argument("out")
    ap.add_argument("--plans", default=str(HERE / "plans"))
    ap.add_argument("--loaders", default=",".join(map(str, ORDER)))
    ap.add_argument("--kit", help="team ThemBones' chem/tools directory (search mode)")
    ap.add_argument("--b-seconds", type=int, default=600)
    ap.add_argument("--kickmix-dir", help="directory holding the kickmix module (only for a .kmb family)")
    a = ap.parse_args()
    loaders = [int(x) for x in a.loaders.split(",")]
    plans = a.plans
    if a.mode == "search":
        if not a.kit: ap.error("search needs --kit")
        plans = Path(a.out) / "plans"; plans.mkdir(parents=True, exist_ok=True); info = {}
        for K in loaders:
            p, info[K] = search_one(K, a.family, a.kit, Path(a.out) / "search", a.b_seconds)
            shutil.copy(p, plans / f"k{K}.json"); print(f"k{K}", info[K], flush=True)
        json.dump(info, open(Path(a.out) / "search_result.json", "w"), indent=1)
    res = replay(a.family, Path(a.out) / "replay", plans, loaders, a.kickmix_dir)
    for K, r in res["loaders"].items():
        print(f"k{K}: {r['toffolis']} Toffolis, {r['qubits']} qubits  ({r['stage_c']})")
    print("loader Toffolis per pass (all 15):", res["total_loader_toffolis_per_pass"])


if __name__ == "__main__":
    main()

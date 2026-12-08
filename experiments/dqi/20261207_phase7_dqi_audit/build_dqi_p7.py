#!/usr/bin/env python3
"""Generate Phase 7 Lane 3 DQI kernel (zhuating/qcc-dqi-p7-audit-and-kbracket-20261207)."""
from __future__ import annotations

import json
import py_compile
from pathlib import Path

SRC = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/wave3_k13_k8_verify_20261201/build_and_verify.py")
OUT_DIR = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/20261207_phase7_dqi_audit")

src_lines = SRC.read_text(encoding="utf-8").splitlines()
# Prefix up to just before line 414 ("# Run paired 2048-shot baseline ONCE")
idx_main = next(i for i, l in enumerate(src_lines) if "# Run paired 2048-shot baseline ONCE" in l)
prefix = "\n".join(src_lines[:idx_main])

P7_MAIN = r'''
import csv

def dump_negative_results_atlas():
    log("=" * 72)
    log("STEP 1: MANWITHACAT VQCC-NEGATIVE-RESULTS INTELLIGENCE DUMP")
    nr_roots = sorted(glob.glob(f"{INPUT}/**/premises.csv", recursive=True))
    if not nr_roots:
        log("WARNING: manwithacat/vqcc-chemistry-negative-results not found in /kaggle/input")
        return None
    nr_dir = Path(nr_roots[0]).parent
    log(f"Found negative-results dataset at {nr_dir}")
    out_dump = {"nr_dir": str(nr_dir)}
    for fn in ("README.md", "observations/README.md", "observations/dqi-failure-atlas.csv", "premises.csv"):
        p = nr_dir / fn
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="replace")
            log(f"\n--- {fn} ({len(txt)} chars) ---")
            log(txt[:4500])
            out_dump[fn] = txt[:10000]
    lp = nr_dir / "ledger.csv"
    if lp.exists():
        rows = list(csv.DictReader(lp.open("r", encoding="utf-8", errors="replace")))
        log(f"\n--- ledger.csv: {len(rows)} rows, cols={list(rows[0].keys()) if rows else []} ---")
        out_dump["ledger_rows"] = len(rows)
        out_dump["ledger_cols"] = list(rows[0].keys()) if rows else []
        # Print summary of best rows / unique outcomes
        for r in rows[:25]:
            log("  ROW:", json.dumps({k: v for k, v in r.items() if v not in ("", None)}))
        out_dump["ledger_head25"] = rows[:25]
    (WORK / "negative_results_digest.json").write_text(json.dumps(out_dump, indent=2))
    return nr_dir


def build_candidate_kmx_to_kmb(cand_name: str, anchors: list[int]) -> tuple[Path, str, dict]:
    kmx_new = TMP / f"{cand_name}.kmx"
    kmb_new = TMP / f"{cand_name}.kmb"
    s1, e1, old1, new1 = replacements[1]
    s2, e2, old2, new2 = replacements[2]
    B18_L0, B18_L1 = 115989012, 115993339
    ANCHOR_INSERT_L = 82065720
    matched_1 = matched_2 = mismatches = 0
    inserted_anchor_ops = 0
    with kmx_base.open("r") as fin, kmx_new.open("w", buffering=8 * 1024 * 1024) as fout:
        for _ in range(hdr_count):
            fout.write(fin.readline())
        op_idx = 0
        L = hdr_count
        for raw in fin:
            s = raw.strip()
            if not s or s.startswith("#"):
                fout.write(raw)
                L += 1
                continue
            if L == ANCHOR_INSERT_L and anchors:
                inserted_anchor_ops = emit_extra_anchor_passes(fout, mu_masks, anchors)
                log(f"Inserted {len(anchors)} anchor passes ({inserted_anchor_ops:,} ops) for {cand_name}")
            if s1 <= op_idx < e1:
                if s != old1[op_idx - s1]:
                    mismatches += 1
                else:
                    matched_1 += 1
                if op_idx == s1:
                    for nl in new1:
                        fout.write(nl + "\n")
            elif s2 <= op_idx < e2:
                if s != old2[op_idx - s2]:
                    mismatches += 1
                else:
                    matched_2 += 1
                if op_idx == s2:
                    for nl in new2:
                        fout.write(nl + "\n")
            elif B18_L0 <= L < B18_L1:
                if L == B18_L0:
                    for nl in b18_new_lines:
                        fout.write(nl + "\n")
            else:
                fout.write(raw)
            op_idx += 1
            L += 1
    assert mismatches == 0 and matched_1 == len(old1) and matched_2 == len(old2)
    t_c = time.time()
    compile_code = f"""
import json, kickmix as km
c = km.Circuit.from_file({str(kmx_new)!r}, format="kmx")
st = c.operation_statistics()
c.to_file({str(kmb_new)!r}, format="kmb")
hwm = [l.strip() for l in open("/proc/self/status") if l.startswith("VmHWM:")]
print(json.dumps({{"nq": c.num_qubits, "nb": c.num_bits, "len": len(c), "static_t": int(st.num_toffoli_like), "vm_hwm": hwm[0] if hwm else ""}}))
"""
    cproc = subprocess.run([sys.executable, "-c", compile_code], env=env, capture_output=True, text=True, check=True)
    cmeta = json.loads(cproc.stdout.strip().splitlines()[-1])
    kmx_new.unlink()
    cmeta["kmb_bytes"] = kmb_new.stat().st_size
    cmeta["sha256"] = sha256_file(kmb_new)
    cmeta["compile_s"] = round(time.time() - t_c, 1)
    log(f"Compiled {cand_name}: Q={cmeta['nq']} len={cmeta['len']:,} static_T={cmeta['static_t']} bytes={cmeta['kmb_bytes']/1e9:.3f} GB ({cmeta['vm_hwm']}) in {cmeta['compile_s']}s")
    return kmb_new, cmeta["sha256"], cmeta


def autopsy_k8_failing_shots(kmb_path: Path, circ_sha: str, salts: list[str]) -> list[dict]:
    """Replay official SeedSequence batches in parallel to extract EXACT failing shot error words & locations."""
    log("=" * 72)
    log(f"STEP 2: FORENSIC AUTOPSY OF dqi_wave3_k8 FAILING SHOTS ON SALTS {salts}")
    autopsy_script = TMP / "autopsy_worker.py"
    autopsy_script.write_text(r"""
import concurrent.futures as cf, hashlib, json, multiprocessing as mp, sys, time
import numpy as np, kickmix as km
sys.path[:0] = sys.argv[1:3]
from dqi import verify_submission_dqi as V

kmb_p, sha, salt = sys.argv[3], sys.argv[4], sys.argv[5]
c = km.Circuit.from_file(kmb_p, format="kmb")
spec = V.ProblemSpecDQI(m=4095, n=70, degree=12, r=V.default_num_accepted_values(12), num_shots=102400)
tables = V.FieldTables(km.GF2Field(12))
wprobs = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
sq, mb, anc = V.validate_registers(c, spec)
sa, ma = km.array(sq), km.array(mb)
base_seed = V._initial_seed(sha, salt)
starts = list(range(0, 102400, 1024))
seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * len(starts), dtype=np.uint64).reshape(-1, 2, 4)

def run_b(idx):
    s = starts[idx]
    rs = int.from_bytes(seeds[idx, 0], "little")
    ss = int.from_bytes(seeds[idx, 1], "little")
    rng = np.random.default_rng(rs)
    syn, mbuc, ph = V.sample_shots(spec, tables, rng, 1024, wprobs)
    sim = km.Simulator(batch_size=1024, debug_print=False, counting_operations=False, seed=ss)
    sim.use_same_registers_as(c)
    in_s = V.to_bits(syn, 12)
    sim.write_across_shots(sa, in_s)
    sim.write_across_shots(ma, V.to_bits(mbuc, 12))
    sim.do(c)
    pf = sim.read_phase_flipped_across_shots()
    rd = sim.read_across_shots(sa) ^ in_s
    jk = sim.read_across_shots(anc) if len(anc) else np.zeros((0, 1024), dtype=bool)
    ve = rd.any(axis=0) | jk.any(axis=0)
    pe = (pf ^ ph) & ~ve
    fails = []
    if np.any(ve) or np.any(pe):
        rng2 = np.random.default_rng(rs)
        w2 = rng2.choice(len(wprobs), size=1024, p=wprobs)
        _ = rng2.integers(0, 4095, size=(1024, spec.m), endpoint=True, dtype=np.int64)
        for sh in range(1024):
            k = int(w2[sh])
            pos = rng2.choice(spec.m, size=k, replace=False) if k else np.array([], dtype=np.int64)
            vals = rng2.integers(1, 4095, size=k, endpoint=True, dtype=np.int64) if k else np.array([], dtype=np.int64)
            if ve[sh] or pe[sh]:
                rd_bits = np.flatnonzero(rd[:, sh]).tolist()
                jk_cnt = int(jk[:, sh].sum())
                fails.append({
                    "salt": salt, "shot": int(s + sh), "val_err": bool(ve[sh]), "ph_err": bool(pe[sh]),
                    "weight": k, "pos": sorted(pos.tolist()), "vals": vals.tolist(),
                    "n_reg_diff_bits": len(rd_bits), "reg_diff_words": sorted({b // 12 for b in rd_bits}),
                    "junk_bits_nonzero": jk_cnt, "syndrome_nz": int(np.count_nonzero(syn[sh])),
                })
    return fails

with cf.ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("fork")) as pool:
    all_fails = [item for sub in pool.map(run_b, range(len(starts))) for item in sub]
print(json.dumps(all_fails))
""")
    all_records = []
    for salt in salts:
        t_a = time.time()
        p = subprocess.run(
            [sys.executable, str(autopsy_script), str(COMP / "kickmix"), str(COMP / "verifiers"), str(kmb_path), circ_sha, salt],
            env=env, capture_output=True, text=True, check=True,
        )
        recs = json.loads(p.stdout.strip().splitlines()[-1])
        log(f"  [Autopsy salt={salt!r} {time.time()-t_a:.1f}s] found {len(recs)} failing shots: {recs}")
        all_records.extend(recs)
    return all_records


def run_verify_with_rss(args_list: list[str]) -> tuple[int, str, str, str]:
    """Run verify_submission_dqi.py and capture child peak RSS via /usr/bin/time -v or python resource."""
    wrap = [
        sys.executable, "-c",
        (
            "import json, resource, subprocess, sys; "
            "p = subprocess.run(sys.argv[1:], capture_output=True, text=True); "
            "ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss; "
            "print('__META__' + json.dumps({'rc': p.returncode, 'child_maxrss_kb': ru})); "
            "print('__STDOUT__' + p.stdout); "
            "print('__STDERR__' + p.stderr)"
        ),
        sys.executable, str(VER_PY), *args_list,
    ]
    p = subprocess.run(wrap, env=env, capture_output=True, text=True)
    txt = p.stdout
    rc, maxrss, out_s, err_s = -99, 0, "", ""
    if "__META__" in txt and "__STDOUT__" in txt and "__STDERR__" in txt:
        m_part = txt.split("__META__", 1)[1].split("__STDOUT__", 1)
        s_part = m_part[1].split("__STDERR__", 1)
        meta = json.loads(m_part[0].strip())
        rc, maxrss = int(meta["rc"]), int(meta["child_maxrss_kb"])
        out_s, err_s = s_part[0].strip(), s_part[1].strip()
    return rc, maxrss, out_s, err_s


all_summary = {
    "base_sha256": base_sha,
    "static_toffoli_base": old_t,
    "autopsy_k8": [],
    "bracket": [],
}

dump_negative_results_atlas()

# Step 2: Build dqi_wave3_k8 and autopsy its failing shots on "", "draw-03", "draw-04"
k8_anchors = [200, 600, 1000, 1400, 1800, 2000, 2200, 2400]
kmb_k8, sha_k8, meta_k8 = build_candidate_kmx_to_kmb("dqi_wave3_k8", k8_anchors)
all_summary["k8_meta"] = meta_k8
autopsy = autopsy_k8_failing_shots(kmb_k8, sha_k8, ["", "draw-03", "draw-04"])
all_summary["autopsy_k8"] = autopsy
(WORK / "summary.json").write_text(json.dumps(all_summary, indent=2))
kmb_k8.unlink()

# Step 3: Bracket K_extra = 12, 11, 10, 9 cleanly (stop once highest passing K_extra > 8 gets full 5-salt!)
log("=" * 72)
log("STEP 3: BRACKET K_EXTRA = 12, 11, 10, 9 WITH RSS MEASUREMENT & 5-SALT ON WINNER")
CAND_ANCHORS = {
    12: [200, 600, 1000, 1400, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 3200],
    11: [200, 600, 1000, 1400, 1800, 2000, 2200, 2400, 2600, 2800, 3000],
    10: [200, 600, 1000, 1400, 1800, 2000, 2200, 2400, 2600, 2800],
    9:  [200, 600, 1000, 1400, 1800, 2000, 2200, 2400, 2600],
}
SALTS5 = ["", "draw-01", "draw-02", "draw-03", "draw-04"]

for K_ex in (12, 11, 10, 9):
    cname = f"dqi_wave3_k{K_ex}"
    kmb_c, sha_c, meta_c = build_candidate_kmx_to_kmb(cname, CAND_ANCHORS[K_ex])
    t_p = time.time()
    rc2, rss2, out2, err2 = run_verify_with_rss([str(kmb_c), "--num-shots", "2048", "--seed", "42"])
    b_rec = {"K_extra": K_ex, "name": cname, "meta": meta_c, "paired_rc": rc2, "paired_rss_kb": rss2, "paired_s": round(time.time() - t_p, 1)}
    log(f"  [{cname} 2048-shot] rc={rc2} rss={rss2/1e6:.2f} GB ({b_rec['paired_s']}s) out={out2[:300]}")
    if rc2 != 0:
        b_rec["paired_err"] = err2[:500]
        all_summary["bracket"].append(b_rec)
        (WORK / "summary.json").write_text(json.dumps(all_summary, indent=2))
        kmb_c.unlink()
        continue

    b_rec["paired_parsed"] = json.loads(out2)
    # Try full 102,400-shot default salt (4 workers)
    t_s0 = time.time()
    rc_s0, rss_s0, out_s0, err_s0 = run_verify_with_rss([str(kmb_c)])
    b_rec["salt0_rc"] = rc_s0
    b_rec["salt0_rss_kb"] = rss_s0
    b_rec["salt0_s"] = round(time.time() - t_s0, 1)
    log(f"  [{cname} default-salt] rc={rc_s0} rss={rss_s0/1e6:.2f} GB ({b_rec['salt0_s']}s) out={out_s0[:350]}")
    if rc_s0 != 0:
        b_rec["salt0_err"] = err_s0[:500]
        all_summary["bracket"].append(b_rec)
        (WORK / "summary.json").write_text(json.dumps(all_summary, indent=2))
        kmb_c.unlink()
        continue

    # WINNER! Save .kmb.xz and finish remaining 4 salts!
    b_rec["salt0_parsed"] = json.loads(out_s0)
    res5 = [{"salt": "", "elapsed_s": b_rec["salt0_s"], "rss_kb": rss_s0, "parsed": b_rec["salt0_parsed"]}]
    out_xz = WORK / f"{cname}.kmb.xz"
    t_x = time.time()
    with kmb_c.open("rb") as sf, lzma.open(out_xz, "wb", preset=1) as df:
        shutil.copyfileobj(sf, df, 4 * 1024 * 1024)
    b_rec["xz_bytes"] = out_xz.stat().st_size
    log(f"  Saved {out_xz} ({b_rec['xz_bytes']/1e6:.2f} MB) in {time.time()-t_x:.1f}s")

    for salt in SALTS5[1:]:
        t_s = time.time()
        rc_s, rss_s, out_s, err_s = run_verify_with_rss([str(kmb_c), "--salt", salt])
        dt = round(time.time() - t_s, 1)
        log(f"  [{cname} salt={salt!r} {dt}s rc={rc_s} rss={rss_s/1e6:.2f}GB] {out_s[:300]}")
        rec_s = {"salt": salt, "rc": rc_s, "rss_kb": rss_s, "elapsed_s": dt}
        if rc_s == 0:
            rec_s["parsed"] = json.loads(out_s)
        else:
            rec_s["err"] = err_s[:400]
        res5.append(rec_s)
    b_rec["official_5salt"] = res5
    all_summary["bracket"].append(b_rec)
    (WORK / "summary.json").write_text(json.dumps(all_summary, indent=2))
    kmb_c.unlink()
    break

(WORK / "summary.json").write_text(json.dumps(all_summary, indent=2))
log("DONE LANE 3 IN", f"{time.time()-T0:.1f}s")
'''

OUT_DIR.mkdir(parents=True, exist_ok=True)
meta = {
    "id": "zhuating/qcc-dqi-p7-audit-and-kbracket-20261207",
    "title": "qcc-dqi-p7-audit-and-kbracket-20261207",
    "code_file": "run_dqi_p7.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "dataset_sources": [
        "konradbhopenottaken/qcc-light-mu-selector-dqi",
        "tonylica/quantum-ai-32-85306-task-generators",
        "manwithacat/vqcc-chemistry-negative-results",
    ],
    "kernel_sources": [],
}
(OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
out_py = OUT_DIR / "run_dqi_p7.py"
out_py.write_text(prefix + "\n" + P7_MAIN, encoding="utf-8")
py_compile.compile(str(out_py), doraise=True)
sz = out_py.stat().st_size
assert sz < 900_000, f"DQI script too large: {sz}"
print(f"Generated {out_py}: {sz:,} bytes ({sz/1024:.1f} KB) [py_compile OK]")

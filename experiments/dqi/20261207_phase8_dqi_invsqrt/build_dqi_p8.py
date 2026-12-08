#!/usr/bin/env python3
"""Generate Phase 8 Lane 3 kernel (zhuating/qcc-dqi-p8-width-invsqrt-20261207):
- Part A: InvSqrt Probe 1D full 3,133,452-input exact margin & SHA-256 scan
- Part B1: Fast C99 liveness & gate-profile scan of 3fb3bafb.kmx (q840..q899 peak audit)
- Part B2: Python decoder forensic check on Phase 7's 4 failing shots
- Part B3: 5-salt official verify on dqi_wave3_k10 and dqi_wave3_k11
"""
from __future__ import annotations

import json
import py_compile
from pathlib import Path

SRC = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/wave3_k13_k8_verify_20261201/build_and_verify.py")
OUT_DIR = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/20261207_phase8_dqi_invsqrt")

src_lines = SRC.read_text(encoding="utf-8").splitlines()
idx_main = next(i for i, l in enumerate(src_lines) if "# Run paired 2048-shot baseline ONCE" in l)
prefix = "\n".join(src_lines[:idx_main])

P8_MAIN = r'''
def run_invsqrt_probe1d() -> dict:
    log("=" * 72)
    log("PART A: INVSQRT PROBE 1D FULL 3,133,452-INPUT ARITHMETIC SCAN")
    from fractions import Fraction
    from functools import lru_cache
    from math import isqrt, log2, pi

    N = 3_133_452
    U = 1 << 64
    MASK = U - 1
    R = 1 << 14
    MARGIN_FLOOR = 132_752_551

    def rn(n, d):
        q, r = divmod(n, d)
        return q + (2 * r > d or (2 * r == d and q & 1))

    def coefficient(weight, center):
        n = abs(weight.numerator) << 38
        d = weight.denominator ** 2 * center
        q = isqrt(n * n // d)
        left, right = 4 * n * n, (2 * q + 1) ** 2 * d
        q += left > right or (left == right and q & 1)
        return -q if weight < 0 else q

    @lru_cache(None)
    def table(center):
        a = Fraction(R, center)
        weights = (
            1 - 35 * a ** 4 / 1024,
            -a / 2,
            3 * a * a / 8 + 35 * a ** 4 / 128,
            -5 * a ** 3 / 16,
        )
        return tuple(coefficient(w, center) for w in weights)

    def phase_ticks(x):
        k = 10 - (x.bit_length() - 1) // 2
        n = x << (2 * k)
        center = (n // (2 * R)) * (2 * R) + R
        t = n - center
        a0, a1, a2, a3 = table(center)
        num = ((a3 * t + a2 * R) * t + a1 * R ** 2) * t + a0 * R ** 3
        y = rn(num, R ** 3 << 3)
        y = min((1 << 25) - 1, max(1 << 24, y))
        return (y << (29 + k)) & MASK

    t_p1 = time.time()
    digest = hashlib.sha256()
    min_row = None
    worst = (0, 1, 0)
    failures = 0
    for x in range(1, N + 1):
        p = phase_ticks(x)
        r = isqrt((1 << 130) // x)
        target = ((r + 1) >> 1) & MASK
        tol = r >> 25
        err = ((p - target + U // 2) & MASK) - U // 2
        used = abs(err)
        margin = tol - used
        failures += margin <= 0
        if min_row is None or margin < min_row[0]:
            min_row = (margin, x, err, tol)
        if used * worst[1] > worst[0] * tol:
            worst = (used, tol, x)
        digest.update(p.to_bytes(8, "little"))

    m = min_row[0]
    eps = pi * m / (U * 32)
    rot_te = 32 * (0.56 * log2(1 / eps) + 5.3) / 4
    rec = dict(
        inputs=N,
        nonpositive_margins=failures,
        min_margin_row=list(min_row),
        worst_ratio_row=list(worst),
        rotation_eps=eps,
        rotation_TE=rot_te,
        phase_sha256=digest.hexdigest(),
        elapsed_s=round(time.time() - t_p1, 1),
    )
    log(f"Probe 1D DONE ({rec['elapsed_s']}s): fails={failures}, min_margin={m:,} (@x={min_row[1]}), rot_TE={rot_te:.4f}")
    return rec


def audit_3fb3bafb_liveness_c() -> dict:
    log("=" * 72)
    log("PART B1: FAST C99 QUBIT LIVENESS & STAGE GATE AUDIT OF 3fb3bafb.kmx")
    c_src = TMP / "audit_liveness.c"
    bin_p = TMP / "audit_liveness"
    c_src.write_text(r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXQ 900
#define WIN 5000000L

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    FILE *f = fopen(argv[1], "r");
    if (!f) return 2;
    long first_op[MAXQ], last_op[MAXQ], use_cnt[MAXQ], rst_cnt[MAXQ];
    for (int q = 0; q < MAXQ; q++) {
        first_op[q] = -1; last_op[q] = -1; use_cnt[q] = 0; rst_cnt[q] = 0;
    }
    char line[4096];
    long op_idx = 0;
    long total_ccx = 0, total_ccz = 0, total_cswap = 0, total_hmr = 0, total_mr = 0, total_m = 0;
    long win_ccx[40] = {0};
    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0' || *p == '\n' || *p == '#') continue;
        int is_q = 0, is_rst = 0;
        long wt = 0;
        if (strncmp(p, "CCX ", 4) == 0) { wt = 1; total_ccx++; is_q = 1; }
        else if (strncmp(p, "CCZ ", 4) == 0) { wt = 1; total_ccz++; is_q = 1; }
        else if (strncmp(p, "CSWAP ", 6) == 0) { wt = 1; total_cswap++; is_q = 1; }
        else if (strncmp(p, "HMR ", 4) == 0) { total_hmr++; is_q = 1; is_rst = 1; }
        else if (strncmp(p, "MR ", 3) == 0) { total_mr++; is_q = 1; is_rst = 1; }
        else if (strncmp(p, "M ", 2) == 0) { total_m++; is_q = 1; }
        else if (strncmp(p, "CX ", 3) == 0 || strncmp(p, "CZ ", 3) == 0 || strncmp(p, "SWAP ", 5) == 0 ||
                 strncmp(p, "X ", 2) == 0 || strncmp(p, "Z ", 2) == 0 || strncmp(p, "H ", 2) == 0 || strncmp(p, "S ", 2) == 0) {
            is_q = 1;
        }
        if (wt) {
            long w = op_idx / WIN;
            if (w < 40) win_ccx[w] += wt;
        }
        if (is_q) {
            char *s = p;
            int qidx_in_op = 0;
            while (*s) {
                if (*s == 'q' && (s == p || s[-1] == ' ')) {
                    char *e;
                    long q = strtol(s + 1, &e, 10);
                    if (e > s + 1 && q >= 0 && q < MAXQ) {
                        if (first_op[q] < 0) first_op[q] = op_idx;
                        last_op[q] = op_idx;
                        use_cnt[q]++;
                        if (is_rst && qidx_in_op == 0) rst_cnt[q]++;
                    }
                    qidx_in_op++;
                    s = e;
                } else {
                    s++;
                }
            }
        }
        op_idx++;
    }
    fclose(f);
    printf("{\"total_ops\": %ld, \"ccx\": %ld, \"ccz\": %ld, \"cswap\": %ld, \"hmr\": %ld, \"mr\": %ld, \"m\": %ld, \"high_qubits\": [",
           op_idx, total_ccx, total_ccz, total_cswap, total_hmr, total_mr, total_m);
    for (int q = 840; q < MAXQ; q++) {
        printf("{\"q\": %d, \"first\": %ld, \"last\": %ld, \"uses\": %ld, \"rsts\": %ld}%s",
               q, first_op[q], last_op[q], use_cnt[q], rst_cnt[q], (q + 1 < MAXQ) ? "," : "");
    }
    printf("], \"win5m_toffoli\": [");
    for (int w = 0; w < 30; w++) printf("%ld%s", win_ccx[w], w < 29 ? "," : "");
    printf("]}\n");
    return 0;
}
""", encoding="utf-8")
    subprocess.run(["gcc", "-O3", str(c_src), "-o", str(bin_p)], check=True)
    t_c = time.time()
    p = subprocess.run([str(bin_p), str(kmx_base)], capture_output=True, text=True, check=True)
    data = json.loads(p.stdout.strip())
    data["scan_s"] = round(time.time() - t_c, 1)
    log(f"Liveness C scan ({data['scan_s']}s): ccx={data['ccx']} ccz={data['ccz']} cswap={data['cswap']} hmr={data['hmr']} mr={data['mr']}")
    for hq in data["high_qubits"][-15:]:
        log(f"  q{hq['q']}: first={hq['first']:,} last={hq['last']:,} uses={hq['uses']:,} rsts={hq['rsts']:,}")
    return data


def diagnose_4_failing_shots() -> list[dict]:
    log("=" * 72)
    log("PART B2: PYTHON FIELD DIAGNOSIS OF PHASE 7 k8 4 FAILING SHOTS")
    import numpy as np
    from dqi import verify_submission_dqi as V
    spec = V.ProblemSpecDQI(m=4095, n=70, degree=12, r=V.default_num_accepted_values(12), num_shots=102400)
    tables = V.FieldTables(km.GF2Field(12))
    wprobs = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    sha_k8 = "a20780b4f8c6666424f84bf665b6c00383a5fb5356fb0a214a9b6fb17ef711a8"
    targets = [("", 20035), ("draw-03", 3970), ("draw-03", 39438), ("draw-04", 48004)]
    diags = []
    field = tables.gf if hasattr(tables, "gf") else km.GF2Field(12)
    for salt, target_shot in targets:
        base_seed = V._initial_seed(sha_k8, salt)
        starts = list(range(0, 102400, 1024))
        seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * len(starts), dtype=np.uint64).reshape(-1, 2, 4)
        bidx = target_shot // 1024
        sh = target_shot % 1024
        rs = int.from_bytes(seeds[bidx, 0], "little")
        rng = np.random.default_rng(rs)
        syn, mbuc, ph = V.sample_shots(spec, tables, rng, 1024, wprobs)
        rng2 = np.random.default_rng(rs)
        w2 = rng2.choice(len(wprobs), size=1024, p=wprobs)
        _ = rng2.integers(0, 4095, size=(1024, spec.m), endpoint=True, dtype=np.int64)
        pos_f, val_f = None, None
        for i in range(sh + 1):
            k = int(w2[i])
            pos = rng2.choice(spec.m, size=k, replace=False) if k else np.array([], dtype=np.int64)
            vals = rng2.integers(1, 4095, size=k, endpoint=True, dtype=np.int64) if k else np.array([], dtype=np.int64)
            if i == sh:
                pos_f, val_f = pos.tolist(), vals.tolist()
        # Locate field elements r_i = alpha^{pos_i} and inspect whether any mu in {0,400,800,1200,1600} + k8 overlaps or has degree drop!
        s_vec = syn[sh].tolist()
        zeros_s = [idx for idx, sv in enumerate(s_vec) if sv == 0]
        rec = {
            "salt": salt, "shot": target_shot, "weight": int(w2[sh]),
            "n_zeros_in_syndrome": len(zeros_s), "first_5_zeros_idx": zeros_s[:5],
            "last_syndrome_vals": s_vec[-6:],
            "has_x0_pos": (0 in pos_f),
            "n_mu_hits_all13": sum(1 for mu in [0, 400, 800, 1200, 1600, 200, 600, 1000, 1400, 1800, 2000, 2200, 2400] if mu in pos_f),
        }
        log(f"  [Shot {salt!r}:{target_shot}] k={rec['weight']} has_pos0={rec['has_x0_pos']} mu_hits={rec['n_mu_hits_all13']} zero_syns={rec['n_zeros_in_syndrome']}")
        diags.append(rec)
    return diags


def build_candidate_kmx_to_kmb(cand_name: str, anchors: list[int]) -> tuple[Path, str, dict]:
    kmx_new = TMP / f"{cand_name}.kmx"
    kmb_new = TMP / f"{cand_name}.kmb"
    s1, e1, old1, new1 = replacements[1]
    s2, e2, old2, new2 = replacements[2]
    B18_L0, B18_L1 = 115989012, 115993339
    ANCHOR_INSERT_L = 82065720
    matched_1 = matched_2 = mismatches = 0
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
                _ = emit_extra_anchor_passes(fout, mu_masks, anchors)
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
    log(f"Compiled {cand_name}: Q={cmeta['nq']} len={cmeta['len']:,} static_T={cmeta['static_t']} bytes={cmeta['kmb_bytes']/1e9:.3f} GB")
    return kmb_new, cmeta["sha256"], cmeta


def run_verify_with_rss(args_list: list[str]) -> tuple[int, int, str, str]:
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


all_summary = {"base_sha256": base_sha, "static_toffoli_base": old_t}
all_summary["invsqrt_probe1d"] = run_invsqrt_probe1d()
all_summary["liveness_audit"] = audit_3fb3bafb_liveness_c()
all_summary["failing_shot_diag"] = diagnose_4_failing_shots()
(WORK / "summary.json").write_text(json.dumps(all_summary, indent=2))

CAND_ANCHORS = {
    10: [200, 600, 1000, 1400, 1800, 2000, 2200, 2400, 2600, 2800],
    11: [200, 600, 1000, 1400, 1800, 2000, 2200, 2400, 2600, 2800, 3000],
}
SALTS5 = ["", "draw-01", "draw-02", "draw-03", "draw-04"]
all_summary["candidates"] = []

for K_ex in (10, 11):
    if time.time() - T0 > 170.0 * 60.0:
        break
    cname = f"dqi_wave3_k{K_ex}"
    kmb_c, sha_c, meta_c = build_candidate_kmx_to_kmb(cname, CAND_ANCHORS[K_ex])
    res5 = []
    ok_all = True
    for salt in SALTS5:
        cmd = [str(kmb_c)] + (["--salt", salt] if salt else [])
        t_s = time.time()
        rc_s, rss_s, out_s, err_s = run_verify_with_rss(cmd)
        dt = round(time.time() - t_s, 1)
        rec_s = {"salt": salt, "rc": rc_s, "rss_kb": rss_s, "elapsed_s": dt}
        if rc_s == 0:
            rec_s["parsed"] = json.loads(out_s)
        else:
            ok_all = False
            rec_s["err"] = err_s[:400]
        log(f"  [{cname} salt={salt!r} {dt}s rc={rc_s} rss={rss_s/1e6:.2f}GB] {out_s[:280]}")
        res5.append(rec_s)
    xz_bytes = None
    if ok_all:
        out_xz = WORK / f"{cname}.kmb.xz"
        with kmb_c.open("rb") as sf, lzma.open(out_xz, "wb", preset=1) as df:
            shutil.copyfileobj(sf, df, 4 * 1024 * 1024)
        xz_bytes = out_xz.stat().st_size
        log(f"  Saved {out_xz} ({xz_bytes/1e6:.2f} MB)")
    kmb_c.unlink()
    c_rec = {"K_extra": K_ex, "name": cname, "meta": meta_c, "xz_bytes": xz_bytes, "official_5salt": res5}
    all_summary["candidates"].append(c_rec)
    (WORK / "summary.json").write_text(json.dumps(all_summary, indent=2))

kmx_base.unlink()
log("DONE LANE 3 PHASE 8 IN", f"{time.time()-T0:.1f}s")
'''

OUT_DIR.mkdir(parents=True, exist_ok=True)
meta = {
    "id": "zhuating/qcc-dqi-p8-width-invsqrt-20261207",
    "title": "qcc-dqi-p8-width-invsqrt-20261207",
    "code_file": "run_dqi_p8.py",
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
    ],
    "kernel_sources": [],
}
(OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
out_py = OUT_DIR / "run_dqi_p8.py"
out_py.write_text(prefix + "\n" + P8_MAIN, encoding="utf-8")
py_compile.compile(str(out_py), doraise=True)
sz = out_py.stat().st_size
assert sz < 900_000, f"DQI script too large: {sz}"
print(f"Generated {out_py}: {sz:,} bytes ({sz/1024:.1f} KB) [py_compile OK]")

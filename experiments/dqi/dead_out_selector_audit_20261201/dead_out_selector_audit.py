"""Fast 2-minute audit on 3fb3bafb for TWO immediately-implementable Wave-2 patch families:
1. GLOBAL DEAD / HMR-ONLY OUTPUT BIT SCAN (generalizing codex's p3_project.py field-scaling projection!):
   - Using a 1-second C backward nonlinear-consumer pass over all 132M ops, find EVERY CCX (and every
     42-T / 99-T / 70-T / 25-T / 15-T field multiply!) in 3fb3bafb whose output hits HMR/R WITHOUT ever
     being consumed by a future CCX/CCZ/CSWAP control or final syndrome output!
   - Specifically locates goodpjw2008's 8 zero-test cuts, evgendvorkin's cut, ozertuu's cut, and ALL
     other dead/HMR-only output directions across the entire 318,962-Toffoli circuit!
2. EXACT KONRAD SELECTOR BOUNDARY & CONTRACT AUDIT ([0 .. 82,302,074) and tail):
   - Finds the exact line where Konrad's 6-anchor selector ends (where LAMBDA/MU are XORed into E_1330/E_0)
     and classical_decoder_entry begins, checks exact LAMBDA & MU bit indices, checks restore_gauges at tail,
     and checks where LAMBDA/MU are read in the quantum body so we can drop in a K=16..24 anchor selector!
"""
import collections
import gc
import glob
import json
import lzma
import shutil
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/dead_sel")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def find_file(name: str) -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert hits, f"Missing {name}"
    return Path(hits[0])


COMP = find_file("verify_submission_dqi.py").parent.parent.parent
KONRAD_3FB = find_file("dqi_3fb3bafb.kmb.xz")
sys.path[:0] = [str(COMP / "kickmix"), str(COMP / "verifiers")]
import kickmix as km
from dqi import verify_submission_dqi as dqi_ver

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
NQ, NB = circ.num_qubits, circ.num_bits
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=16)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
syn_ids = sorted(int(str(q)[1:]) for q in syndrome_qubits)
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Exported 3fb3bafb.kmx (Q={NQ}, B={NB})")

# ==============================================================================
# PART 1: C-ACCELERATED BACKWARD NONLINEAR-USE SCAN ACROSS ALL 132M OPS!
# ==============================================================================
# For every CCX at line L with target t:
#   Is t EVER needed by a future CCX/CCZ/CSWAP (control or target? Wait: target of CCX only needs parity if
#   that target is later read by CCX/CCZ/output; if target only goes to HMR/Z/CZ/R, then dropping a CCX
#   only changes HMR phase -> repayable by CZ on its controls a,b!! Wait: what if t is used in a future CZ?!
#   If t is used in a future CZ(t, u), dropping CCX(a,b,t) leaves a CUBIC phase (-1)^{a*b*u} = CCZ, NOT CZ!
#   So a wire t is "purely HMR/Z-repayable" iff before its next uncond HMR/R, t NEVER touches a future
#   CCX control, CCZ, CSWAP, CZ, or final syndrome output (only CX/SWAP/X/Z/HMR/R)!
#   Wait: even better, let's track TWO backward flags per qubit q:
#     need_nl_or_cz[q]: q reaches future CCX-ctrl, CCZ, CSWAP, CZ, or output S0..S69 before uncond HMR/R!
#     need_nl_only[q]:  q reaches future CCX-ctrl, CCZ, CSWAP, or output S0..S69 before uncond HMR/R!
#   Wait: on uncond CX c t, backward:
#     need[c] |= need[t];  (t still has need[t]!)
#   On cond CX c t, backward (conservative!):
#     need[c] |= need[t];
#   On uncond SWAP a b, backward:
#     swap(need[a], need[b]);
#   On cond SWAP a b, backward:
#     need[a] = need[b] = need[a] | need[b];
#   On uncond HMR q or R q, backward:
#     need[q] = 0;  (because q is reset after HMR/R, and HMR only reads q linearly -> Z/CZ repayable!)
#   On cond HMR q or cond R q, backward:
#     do NOT zero need[q] (conservative, since on the other branch q survives!)
#   On CCX a b t, backward:
#     FIRST record whether need_nl_or_cz[t] == 0 (DEAD/HMR-ONLY CCX TARGET!!)!
#     ALSO record if need_nl_or_cz[t] == 1, mark need_nl_or_cz[a] = 1, need_nl_or_cz[b] = 1!
#     (Even if need[t] == 0, wait: if it's conditional/inside block, record!)
#   On CCZ a b c / CSWAP a b c: mark all 3 = 1!
#   On CZ a b: mark need_nl_or_cz[a] = need_nl_or_cz[b] = 1!
#   Wait: what if a multi-CCX field multiply computes 24 output qubits q_0..q_23, and ONE of those 24 output
#   qubits (like q163 in B18!) has need_nl_or_cz[q163] == 0 right AFTER the 99-CCX round (while internal CXs
#   inside the 99-CCX round mixed q163 with other targets before unmixing)?!
#   AHA!! GREAT CATCH!!
#   If we check `need_nl_or_cz[q]` RIGHT AFTER EVERY `HMR` (or RIGHT AT EVERY `HMR`, trace backwards ONLY through
#   pure CX/SWAP/X until hitting a CCX!), OR even better: check `need_nl_or_cz[q]` AT EVERY `HMR` AND AT THE END
#   OF EVERY `CCX` ROUND! Specifically, a qubit `q` that has `need_nl_or_cz[q] == 0` right BEFORE `HMR q` ONLY
#   tells us it's HMR'd; we want to know whether at the END of a 42-T / 99-T / 70-T / 25-T round (after all
#   its CCXs finish!), ANY of its 24 (or 12) output wires `q` has `need_nl_or_cz[q] == 0`!!
#   AND THAT'S EXACTLY WHAT THE BACKWARD PASS GIVES US AT THE EXACT `end_line` OF EVERY ROUND!!

c_src = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define MAXQ 1024
#define MAXOPS 140000000

// tag:
//  0 = ignore (classical/X/Z/PUSH/POP)
//  1 = uncond R/HMR (q0)
//  2 = cond R/HMR (q0)
//  3 = uncond SWAP (q0, q1)
//  4 = cond SWAP (q0, q1)
//  5 = CX (q0->q1)
//  6 = CZ (q0, q1)
//  7 = CCX (q0, q1 -> q2)
//  8 = CCZ/CSWAP (q0, q1, q2)
//  9 = other Q1 (H/S/M)
typedef struct {
    uint8_t tag;
    uint8_t flags; // bit0: cond or depth>0
    uint16_t q0, q1, q2;
} Op;

static inline int parse_q(const char **pp) {
    const char *p = *pp;
    while (*p == ' ') p++;
    if (*p != 'q') return -1;
    p++;
    int v = 0;
    while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); p++; }
    *pp = p;
    return v;
}

int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "r");
    FILE *fsyn = fopen(argv[2], "r");
    FILE *fout = fopen(argv[3], "w");
    uint8_t is_syn[MAXQ];
    memset(is_syn, 0, sizeof(is_syn));
    int sq;
    while (fscanf(fsyn, "%d", &sq) == 1) if (sq >= 0 && sq < MAXQ) is_syn[sq] = 1;
    fclose(fsyn);

    Op *ops = (Op*)malloc((size_t)MAXOPS * sizeof(Op));
    char buf[256];
    size_t n = 0;
    int depth = 0;
    while (fgets(buf, sizeof(buf), f)) {
        Op o = {0, 0, 0, 0, 0};
        char *p = buf;
        while (*p == ' ') p++;
        if (strncmp(p, "PUSH_CONDITION", 14) == 0) { depth++; ops[n++] = o; continue; }
        if (strncmp(p, "POP_CONDITION", 13) == 0) { if (depth > 0) depth--; ops[n++] = o; continue; }
        int has_if = (strstr(p, " if ") != NULL);
        o.flags = (depth > 0 || has_if) ? 1 : 0;
        if (p[0] == 'C' && p[1] == 'X' && p[2] == ' ') {
            const char *s = p + 3; int a = parse_q(&s), b = parse_q(&s);
            if (a >= 0 && b >= 0) { o.tag = 5; o.q0 = a; o.q1 = b; }
        } else if (p[0] == 'C' && p[1] == 'Z' && p[2] == ' ') {
            const char *s = p + 3; int a = parse_q(&s), b = parse_q(&s);
            if (a >= 0 && b >= 0) { o.tag = 6; o.q0 = a; o.q1 = b; }
        } else if (p[0] == 'C' && p[1] == 'C' && p[2] == 'X' && p[3] == ' ') {
            const char *s = p + 4; int a = parse_q(&s), b = parse_q(&s), c = parse_q(&s);
            if (a >= 0 && b >= 0 && c >= 0) { o.tag = 7; o.q0 = a; o.q1 = b; o.q2 = c; }
        } else if ((p[0] == 'C' && p[1] == 'C' && p[2] == 'Z' && p[3] == ' ') ||
                   (strncmp(p, "CSWAP ", 6) == 0)) {
            const char *s = (p[2] == 'Z') ? p + 4 : p + 6;
            int a = parse_q(&s), b = parse_q(&s), c = parse_q(&s);
            if (a >= 0 && b >= 0 && c >= 0) { o.tag = 8; o.q0 = a; o.q1 = b; o.q2 = c; }
        } else if (strncmp(p, "SWAP ", 5) == 0) {
            const char *s = p + 5; int a = parse_q(&s), b = parse_q(&s);
            if (a >= 0 && b >= 0) { o.tag = o.flags ? 4 : 3; o.q0 = a; o.q1 = b; }
        } else if (strncmp(p, "HMR ", 4) == 0) {
            const char *s = p + 4; int a = parse_q(&s);
            if (a >= 0) { o.tag = o.flags ? 2 : 1; o.q0 = a; }
        } else if (p[0] == 'R' && p[1] == ' ') {
            const char *s = p + 2; int a = parse_q(&s);
            if (a >= 0) { o.tag = o.flags ? 2 : 1; o.q0 = a; }
        } else if ((p[0] == 'H' || p[0] == 'S' || p[0] == 'M') && p[1] == ' ') {
            const char *s = p + 2; int a = parse_q(&s);
            if (a >= 0) { o.tag = 9; o.q0 = a; }
        }
        ops[n++] = o;
    }
    fclose(f);

    // Backward pass!
    uint8_t need_strict[MAXQ]; // hits CCX-ctrl, CCZ, CSWAP, CZ, H/S/M, or final syndrome!
    uint8_t need_nl[MAXQ];     // hits CCX-ctrl, CCZ, CSWAP, H/S/M, or final syndrome (allows CZ)!
    memcpy(need_strict, is_syn, sizeof(need_strict));
    memcpy(need_nl, is_syn, sizeof(need_nl));

    long long total_ccx = 0, dead_strict = 0, dead_nl = 0;
    // Also detect "dead-wire clusters" where a CCX target has need_strict == 0!
    // Emit up to 5000 dead_strict CCX lines to fout!
    int emitted = 0;
    for (size_t i = n; i-- > 0; ) {
        Op o = ops[i];
        if (o.tag == 1) { // uncond HMR or R
            need_strict[o.q0] = 0;
            need_nl[o.q0] = 0;
        } else if (o.tag == 2) {
            // cond HMR/R: leave need unchanged (conservative)
        } else if (o.tag == 3) { // uncond SWAP
            uint8_t t = need_strict[o.q0]; need_strict[o.q0] = need_strict[o.q1]; need_strict[o.q1] = t;
            t = need_nl[o.q0]; need_nl[o.q0] = need_nl[o.q1]; need_nl[o.q1] = t;
        } else if (o.tag == 4) { // cond SWAP
            uint8_t u = need_strict[o.q0] | need_strict[o.q1]; need_strict[o.q0] = need_strict[o.q1] = u;
            u = need_nl[o.q0] | need_nl[o.q1]; need_nl[o.q0] = need_nl[o.q1] = u;
        } else if (o.tag == 5) { // CX q0 -> q1
            need_strict[o.q0] |= need_strict[o.q1];
            need_nl[o.q0] |= need_nl[o.q1];
        } else if (o.tag == 6) { // CZ q0, q1
            need_strict[o.q0] = 1; need_strict[o.q1] = 1;
        } else if (o.tag == 7) { // CCX q0, q1 -> q2
            total_ccx++;
            if (!need_strict[o.q2]) {
                dead_strict++;
                if (emitted < 5000) {
                    fprintf(fout, "S %zu %u %u %u %u\n", i, o.q0, o.q1, o.q2, o.flags);
                    emitted++;
                }
            } else if (!need_nl[o.q2]) {
                dead_nl++;
                if (emitted < 5000) {
                    fprintf(fout, "N %zu %u %u %u %u\n", i, o.q0, o.q1, o.q2, o.flags);
                    emitted++;
                }
            }
            if (need_strict[o.q2]) { need_strict[o.q0] = 1; need_strict[o.q1] = 1; }
            if (need_nl[o.q2]) { need_nl[o.q0] = 1; need_nl[o.q1] = 1; }
        } else if (o.tag == 8) { // CCZ / CSWAP
            need_strict[o.q0] = need_strict[o.q1] = need_strict[o.q2] = 1;
            need_nl[o.q0] = need_nl[o.q1] = need_nl[o.q2] = 1;
        } else if (o.tag == 9) {
            need_strict[o.q0] = 1; need_nl[o.q0] = 1;
        }
    }
    fclose(fout);
    printf("{\"total_ccx\": %lld, \"dead_strict_ccx\": %lld, \"dead_nl_only_ccx\": %lld}\n",
           total_ccx, dead_strict, dead_nl);
    free(ops);
    return 0;
}
"""
c_path = TMP / "dead_scan.c"
c_bin = TMP / "dead_scan"
syn_file = TMP / "syn_ids.txt"
dead_file = TMP / "dead_ccx.txt"
syn_file.write_text("\n".join(map(str, syn_ids)) + "\n")
c_path.write_text(c_src)
subprocess.run(["gcc", "-O3", str(c_path), "-o", str(c_bin)], check=True)
res = subprocess.run([str(c_bin), str(kmx_3fb), str(syn_file), str(dead_file)], capture_output=True, text=True, check=True)
dead_summary = json.loads(res.stdout)
log("C dead-output scan result:", dead_summary)

# Group dead_strict CCX hits into clusters (gap <= 10,000 lines) to see EVERY candidate site!
dead_lines = [ln.split() for ln in dead_file.read_text().splitlines()]
strict_hits = [(int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5])) for p in dead_lines if p[0] == "S"]
strict_hits.sort()
dead_clusters = []
for L, a, b, t, fl in strict_hits:
    if not dead_clusters or L - dead_clusters[-1]["end"] > 10000:
        dead_clusters.append({"start": L, "end": L, "count": 1, "cond_cnt": fl, "targets": collections.Counter([t])})
    else:
        c = dead_clusters[-1]
        c["end"] = L; c["count"] += 1; c["cond_cnt"] += fl; c["targets"][t] += 1
log(f"Found {len(dead_clusters)} dead_strict CCX clusters (total={len(strict_hits)}):")
for c in sorted(dead_clusters, key=lambda x: -x["count"])[:25]:
    log(f"  [{c['start']}..{c['end']}] cnt={c['count']} cond={c['cond_cnt']} targets={dict(c['targets'].most_common(5))}")

# ==============================================================================
# PART 2: EXACT KONRAD SELECTOR BOUNDARY & GAUGE CONTRACT AUDIT!
# ==============================================================================
# Scan [0 .. 82,302,074) for ALL writes to E_0 (b0..b11) and E_1330 (b15960..b15971),
# AND ALL reads/writes of LAMBDA (b154911..b154922) and MU (b154923..b154934) across ENTIRE file!
e0_writes = []
e1330_writes = []
lambda_refs = []
mu_refs = []
tail_lines = []
total_lines = 0
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        total_lines = L + 1
        if L > 132099000:
            tail_lines.append((L, raw.strip()))
        # Fast substring filter before splitting!
        if "b15491" in raw or "b15492" in raw or "b15493" in raw or (L < 82302074 and (" b0" in raw or " b15960" in raw)):
            p = raw.split()
            if len(p) >= 2:
                op, tgt = p[0], p[1]
                if tgt == "b0" and L < 82302074:
                    e0_writes.append((L, raw.strip()))
                if tgt == "b15960" and L < 82302074:
                    e1330_writes.append((L, raw.strip()))
                for tok in p[1:]:
                    if tok.startswith("b") and tok[1:].isdigit():
                        bi = int(tok[1:])
                        if 154911 <= bi <= 154922:
                            if len(lambda_refs) < 50 or L > 82302074:
                                lambda_refs.append((L, raw.strip()))
                        elif 154923 <= bi <= 154934:
                            if len(mu_refs) < 50 or L > 82302074:
                                mu_refs.append((L, raw.strip()))

log(f"Total lines={total_lines}, e0_writes={len(e0_writes)}, e1330_writes={len(e1330_writes)}")
log("e0_writes:", e0_writes[:10])
log("e1330_writes:", e1330_writes[:10])
log(f"lambda_refs (>82.3M): {[x for x in lambda_refs if x[0] > 82302074][:20]}")
log(f"mu_refs (>82.3M): {[x for x in mu_refs if x[0] > 82302074][:20]}")
log(f"tail_lines[-30:]: {tail_lines[-30:]}")

out = {
    "dead_summary": dead_summary,
    "dead_clusters_top40": [
        {"start": c["start"], "end": c["end"], "count": c["count"], "cond_cnt": c["cond_cnt"],
         "targets": dict(c["targets"].most_common(10))}
        for c in sorted(dead_clusters, key=lambda x: -x["count"])[:40]
    ],
    "e0_writes": e0_writes[:20],
    "e1330_writes": e1330_writes[:20],
    "lambda_refs_sample": lambda_refs[:30] + [x for x in lambda_refs if x[0] > 82302074][:30],
    "mu_refs_sample": mu_refs[:30] + [x for x in mu_refs if x[0] > 82302074][:30],
    "tail_last_40": tail_lines[-40:],
}
(WORK / "dead_out_and_selector_report.json").write_text(json.dumps(out, indent=2))
log("DONE! Wrote dead_out_and_selector_report.json")

"""Mega Audit on 3fb3bafb (900Q):
1. TRUE Q^2 Exact Live-Interval & Clean-|0> Audit across all 132M ops (C 2-pass exact interval sweep +
   512-shot dynamic non-zero qubit count across checkpoints & peak 900-live islands!).
2. FULL Dissection & 512-shot Live Firing Rate of all 7 dead_strict_ccx clusters (368 CCX at [114.71M..115.11M])
   + top 15 dead_nl_only_ccx clusters (2,095 CCX).
3. EXACT Diff of 3fb3bafb vs Tony Li 4b572141 (all 10 public gate rewrites: goodpjw's 8 zero-test cuts,
   evgendvorkin's CCZ->CZ, ozertuu's deleted CCZ) -> check p3_b18-style dead-wire + early-HMR gains on ALL 10!
4. Konrad 6-anchor selector layout + exact SCORE vs Toffoli correlation + r5..r10 186-T block anatomy.
"""
import collections
import gc
import glob
import json
import lzma
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/mega_audit")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def find_file(name: str) -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert hits, f"Missing {name}"
    return Path(hits[0])


COMP = find_file("verify_submission_dqi.py").parent.parent.parent
KONRAD_3FB = find_file("dqi_3fb3bafb.kmb.xz")
TONY_STAGES = find_file("stages.json")
TONY_ROOT = TONY_STAGES.parent
sys.path[:0] = [str(COMP / "kickmix"), str(COMP / "verifiers"), str(TONY_ROOT)]
import kickmix as km
import numpy as np
from dqi import verify_submission_dqi as dqi_ver

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
NQ, NB = circ.num_qubits, circ.num_bits
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=16)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
all_q_arr = km.array([km.q(k) for k in range(NQ)])
syn_ids = sorted(int(str(q)[1:]) for q in syndrome_qubits)
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Exported 3fb3bafb.kmx (Q={NQ}, B={NB}, n_syn={len(syn_ids)})")

syn_file = TMP / "syn_ids.txt"
syn_file.write_text("\n".join(str(x) for x in syn_ids) + "\n")

# ==============================================================================
# PART 1: EXACT C 2-PASS Q^2 LIVE-INTERVAL AUDIT + DEPTH-0 PEAK PICKER
# ==============================================================================
c_live_src = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define MAXQ 1024
#define MAXOPS 140000000

// tag:
//  0 = none
//  1 = uncond R/HMR (q0) -> resets q0 to |0> (note HMR reads q0 BEFORE resetting, R does not read)
//  2 = uncond HMR (q0)   -> reads q0 then resets q0 to |0>
//  3 = cond R/HMR (q0)   -> reads/touches q0, does NOT reset conservatively
//  4 = uncond SWAP (q0, q1)
//  5 = cond SWAP (q0, q1)
//  6 = X (q0)            -> writes q0
//  7 = Z/S (q0)          -> reads q0 (phase only, does not flip |0>)
//  8 = H/M (q0)          -> reads & writes q0
//  9 = CX (q0 -> q1)     -> reads q0, writes q1
// 10 = CZ (q0, q1)       -> reads q0, q1 (phase only)
// 11 = CCX (q0,q1 -> q2) -> reads q0, q1, writes q2
// 12 = CCZ (q0,q1,q2)    -> reads q0, q1, q2 (phase only)
// 13 = CSWAP (q0,q1,q2)  -> reads q0, writes q1, q2
typedef struct {
    uint8_t tag;
    uint8_t cond;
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
    uint8_t *depth0 = (uint8_t*)malloc((size_t)MAXOPS);
    char buf[256];
    size_t n = 0, first_q = 0;
    int seen_q = 0, depth = 0;
    while (fgets(buf, sizeof(buf), f)) {
        Op o = {0, 0, 0, 0, 0};
        char *p = buf;
        while (*p == ' ') p++;
        depth0[n] = (depth == 0) ? 1 : 0;
        if (strncmp(p, "PUSH_CONDITION", 14) == 0) { depth++; ops[n++] = o; continue; }
        if (strncmp(p, "POP_CONDITION", 13) == 0) { if (depth > 0) depth--; ops[n++] = o; continue; }
        int has_if = (strstr(p, " if ") != NULL);
        o.cond = (depth > 0 || has_if) ? 1 : 0;

        if (p[0] == 'C' && p[1] == 'X' && p[2] == ' ') {
            const char *s = p + 3; int a = parse_q(&s), b = parse_q(&s);
            if (a >= 0 && b >= 0) { o.tag = 9; o.q0 = a; o.q1 = b; }
        } else if (p[0] == 'C' && p[1] == 'Z' && p[2] == ' ') {
            const char *s = p + 3; int a = parse_q(&s), b = parse_q(&s);
            if (a >= 0 && b >= 0) { o.tag = 10; o.q0 = a; o.q1 = b; }
        } else if (p[0] == 'C' && p[1] == 'C' && p[2] == 'X' && p[3] == ' ') {
            const char *s = p + 4; int a = parse_q(&s), b = parse_q(&s), c = parse_q(&s);
            if (a >= 0 && b >= 0 && c >= 0) { o.tag = 11; o.q0 = a; o.q1 = b; o.q2 = c; }
        } else if (p[0] == 'C' && p[1] == 'C' && p[2] == 'Z' && p[3] == ' ') {
            const char *s = p + 4; int a = parse_q(&s), b = parse_q(&s), c = parse_q(&s);
            if (a >= 0 && b >= 0 && c >= 0) { o.tag = 12; o.q0 = a; o.q1 = b; o.q2 = c; }
        } else if (strncmp(p, "CSWAP ", 6) == 0) {
            const char *s = p + 6; int a = parse_q(&s), b = parse_q(&s), c = parse_q(&s);
            if (a >= 0 && b >= 0 && c >= 0) { o.tag = 13; o.q0 = a; o.q1 = b; o.q2 = c; }
        } else if (strncmp(p, "SWAP ", 5) == 0) {
            const char *s = p + 5; int a = parse_q(&s), b = parse_q(&s);
            if (a >= 0 && b >= 0) { o.tag = o.cond ? 5 : 4; o.q0 = a; o.q1 = b; }
        } else if (strncmp(p, "HMR ", 4) == 0) {
            const char *s = p + 4; int a = parse_q(&s);
            if (a >= 0) { o.tag = o.cond ? 3 : 2; o.q0 = a; }
        } else if (p[0] == 'R' && p[1] == ' ') {
            const char *s = p + 2; int a = parse_q(&s);
            if (a >= 0) { o.tag = o.cond ? 3 : 1; o.q0 = a; }
        } else if (p[0] == 'X' && p[1] == ' ') {
            const char *s = p + 2; int a = parse_q(&s);
            if (a >= 0) { o.tag = 6; o.q0 = a; }
        } else if ((p[0] == 'Z' || p[0] == 'S') && p[1] == ' ') {
            const char *s = p + 2; int a = parse_q(&s);
            if (a >= 0) { o.tag = 7; o.q0 = a; }
        } else if ((p[0] == 'H' || p[0] == 'M') && p[1] == ' ') {
            const char *s = p + 2; int a = parse_q(&s);
            if (a >= 0) { o.tag = 8; o.q0 = a; }
        }
        if (o.tag != 0 && !seen_q) { seen_q = 1; first_q = n; }
        ops[n++] = o;
    }
    fclose(f);

    // Exact Sweep-Line Live Intervals!
    // Each physical wire q has intervals [birth, last_use] between unconditional R/HMR resets.
    // Specifically:
    //  - Forward pass maintains:
    //      state[q] = 0 (clean |0>), 1 (non-zero / live)
    //      birth[q] = line where state[q] became 1 (first_q for syndrome qubits)
    //      last_touch[q] = last line where q was touched while live
    //  - Note: on uncond SWAP(a,b): logical values swap wires! For qubit-count lower bound (independent of physical
    //    wire naming), we can simply swap (state, birth, last_touch) OR even simpler: track live count directly!
    //    Wait: swapping (state, birth, last_touch) tracks TRUE LOGICAL LIFETIMES across SWAPs!
    //    And when state[q]==1 meets uncond R(q): interval is [birth[q], last_touch[q]] (R doesn't read q!).
    //    When state[q]==1 meets uncond HMR(q): HMR reads q at line i, so interval is [birth[q], i]!
    //    At end of circuit (n-1): for every wire with state[q]==1 (or is_syn[q]): interval is [birth[q], n-1]!
    //  - Also compute fwd_holds(t) = exact count of wires with state[q]==1 (properly handling CX/CCX ctrl vs tgt & CZ/Z!).
    int32_t *diff_iv = (int32_t*)calloc(n + 2, sizeof(int32_t));
    uint8_t state[MAXQ];
    size_t birth[MAXQ], last_use[MAXQ];
    memset(state, 0, sizeof(state));
    for (int q = 0; q < 900; q++) {
        if (is_syn[q]) { state[q] = 1; birth[q] = first_q; last_use[q] = first_q; }
    }

    int cur_holds = 840, max_holds = 840;
    long long hist_holds[905];
    memset(hist_holds, 0, sizeof(hist_holds));

    #define WRITE_Q(q, idx) do { if (!state[q]) { state[q] = 1; birth[q] = (idx); cur_holds++; } last_use[q] = (idx); } while(0)
    #define READ_Q(q, idx) do { if (state[q]) { last_use[q] = (idx); } } while(0)
    #define CLOSE_Q(q, end_idx) do { \
        if (state[q]) { \
            size_t b_ = birth[q], e_ = (end_idx); \
            if (e_ >= b_) { diff_iv[b_] += 1; diff_iv[e_ + 1] -= 1; } \
            state[q] = 0; cur_holds--; \
        } \
    } while(0)

    for (size_t i = 0; i < n; i++) {
        Op o = ops[i];
        if (i >= first_q) {
            if (cur_holds > max_holds) max_holds = cur_holds;
            if (cur_holds >= 0 && cur_holds <= 900) hist_holds[cur_holds]++;
        }
        switch (o.tag) {
            case 1: // uncond R
                CLOSE_Q(o.q0, last_use[o.q0]);
                break;
            case 2: // uncond HMR (reads q0 at i, then resets)
                if (state[o.q0]) { last_use[o.q0] = i; CLOSE_Q(o.q0, i); }
                break;
            case 3: // cond R/HMR (touches q0 conservatively)
                READ_Q(o.q0, i);
                break;
            case 4: { // uncond SWAP
                uint8_t ts = state[o.q0]; state[o.q0] = state[o.q1]; state[o.q1] = ts;
                size_t tb = birth[o.q0]; birth[o.q0] = birth[o.q1]; birth[o.q1] = tb;
                size_t tl = last_use[o.q0]; last_use[o.q0] = last_use[o.q1]; last_use[o.q1] = tl;
                READ_Q(o.q0, i); READ_Q(o.q1, i);
                break;
            }
            case 5: // cond SWAP
                if (state[o.q0] || state[o.q1]) { WRITE_Q(o.q0, i); WRITE_Q(o.q1, i); }
                break;
            case 6: // X
                WRITE_Q(o.q0, i);
                break;
            case 7: // Z/S
                READ_Q(o.q0, i);
                break;
            case 8: // H/M
                WRITE_Q(o.q0, i);
                break;
            case 9: // CX q0 -> q1
                if (state[o.q0]) { READ_Q(o.q0, i); WRITE_Q(o.q1, i); }
                else { READ_Q(o.q1, i); }
                break;
            case 10: // CZ q0, q1
                READ_Q(o.q0, i); READ_Q(o.q1, i);
                break;
            case 11: // CCX q0, q1 -> q2
                if (state[o.q0] && state[o.q1]) { READ_Q(o.q0, i); READ_Q(o.q1, i); WRITE_Q(o.q2, i); }
                else { READ_Q(o.q0, i); READ_Q(o.q1, i); READ_Q(o.q2, i); }
                break;
            case 12: // CCZ
                READ_Q(o.q0, i); READ_Q(o.q1, i); READ_Q(o.q2, i);
                break;
            case 13: // CSWAP
                if (state[o.q0] && (state[o.q1] || state[o.q2])) { READ_Q(o.q0, i); WRITE_Q(o.q1, i); WRITE_Q(o.q2, i); }
                else { READ_Q(o.q0, i); READ_Q(o.q1, i); READ_Q(o.q2, i); }
                break;
            default: break;
        }
    }
    for (int q = 0; q < 900; q++) {
        if (state[q]) CLOSE_Q(q, n - 1);
    }

    // Prefix sum diff_iv to get exact true_interval_live(i)!
    int cur_iv = 0, max_iv = 0;
    long long hist_iv[905];
    memset(hist_iv, 0, sizeof(hist_iv));

    // Per-1M-op bucket profile from 82M to 133M (52 buckets)
    int b_max[60], b_min[60];
    long long b_at900[60], b_ge895[60], b_ge890[60], b_ccx[60], b_ccz[60], b_hmr[60], b_r[60];
    size_t b_peak_d0[60];
    int b_peak_d0_val[60];
    for (int b = 0; b < 60; b++) {
        b_max[b] = 0; b_min[b] = 9999;
        b_at900[b] = b_ge895[b] = b_ge890[b] = b_ccx[b] = b_ccz[b] = b_hmr[b] = b_r[b] = 0;
        b_peak_d0[b] = 0; b_peak_d0_val[b] = -1;
    }

    // Track islands where cur_iv >= 899 and == 900
    int in900 = 0, n_is900 = 0, in895 = 0, n_is895 = 0;
    size_t s900 = 0, s895 = 0;
    typedef struct { size_t s, e, d0; int peak; } Span;
    Span top900[20000];
    Span top895[20000];
    int nt900 = 0, nt895 = 0;

    for (size_t i = 0; i < n; i++) {
        cur_iv += diff_iv[i];
        if (i >= first_q) {
            if (cur_iv > max_iv) max_iv = cur_iv;
            if (cur_iv >= 0 && cur_iv <= 900) hist_iv[cur_iv]++;
            int bk = (int)(i / 1000000) - 82;
            if (bk >= 0 && bk < 52) {
                if (cur_iv > b_max[bk]) b_max[bk] = cur_iv;
                if (cur_iv < b_min[bk]) b_min[bk] = cur_iv;
                if (cur_iv >= 900) b_at900[bk]++;
                if (cur_iv >= 895) b_ge895[bk]++;
                if (cur_iv >= 890) b_ge890[bk]++;
                if (depth0[i] && cur_iv > b_peak_d0_val[bk]) {
                    b_peak_d0_val[bk] = cur_iv;
                    b_peak_d0[bk] = i;
                }
                if (ops[i].tag == 11) b_ccx[bk]++;
                else if (ops[i].tag == 12) b_ccz[bk]++;
                else if (ops[i].tag == 2) b_hmr[bk]++;
                else if (ops[i].tag == 1) b_r[bk]++;
            }
            if (cur_iv >= 900) {
                if (!in900) { in900 = 1; s900 = i; n_is900++; }
            } else if (in900) {
                in900 = 0;
                if (nt900 < 20000) {
                    size_t d0 = 0;
                    for (size_t j = s900; j < i; j++) if (depth0[j]) { d0 = j; break; }
                    top900[nt900++] = (Span){s900, i - 1, d0, 900};
                }
            }
            if (cur_iv >= 895) {
                if (!in895) { in895 = 1; s895 = i; n_is895++; }
            } else if (in895) {
                in895 = 0;
                if (nt895 < 20000) {
                    size_t d0 = 0;
                    for (size_t j = s895; j < i; j++) if (depth0[j]) { d0 = j; break; }
                    top895[nt895++] = (Span){s895, i - 1, d0, 895};
                }
            }
        }
    }

    // Write JSON summary to fout
    fprintf(fout, "{\n");
    fprintf(fout, "  \"n_lines\": %zu, \"first_q\": %zu,\n", n, first_q);
    fprintf(fout, "  \"max_holds\": %d, \"max_interval_live\": %d,\n", max_holds, max_iv);
    fprintf(fout, "  \"n_islands_iv900\": %d, \"n_islands_iv895\": %d,\n", n_is900, n_is895);
    fprintf(fout, "  \"hist_holds_880_900\": {");
    for (int k = 880; k <= 900; k++) fprintf(fout, "%s\"%d\": %lld", (k>880?", ":""), k, hist_holds[k]);
    fprintf(fout, "},\n  \"hist_iv_880_900\": {");
    for (int k = 880; k <= 900; k++) fprintf(fout, "%s\"%d\": %lld", (k>880?", ":""), k, hist_iv[k]);
    fprintf(fout, "},\n  \"buckets\": [\n");
    for (int b = 0; b < 51; b++) {
        fprintf(fout, "    {\"m\": %d, \"min\": %d, \"max\": %d, \"at900\": %lld, \"ge895\": %lld, \"ge890\": %lld, \"ccx\": %lld, \"ccz\": %lld, \"hmr\": %lld, \"r\": %lld, \"peak_d0\": %zu, \"peak_d0_val\": %d}%s\n",
                82 + b, b_min[b], b_max[b], b_at900[b], b_ge895[b], b_ge890[b], b_ccx[b], b_ccz[b], b_hmr[b], b_r[b],
                b_peak_d0[b], b_peak_d0_val[b], (b < 50 ? "," : ""));
    }
    fprintf(fout, "  ],\n  \"widest_iv900\": [\n");
    // Sort top900 by length desc (simple selection of top 25)
    int shown = 0;
    for (int k = 0; k < 25 && k < nt900; k++) {
        int best = k;
        for (int j = k + 1; j < nt900; j++) {
            if ((top900[j].e - top900[j].s) > (top900[best].e - top900[best].s)) best = j;
        }
        Span tmp = top900[k]; top900[k] = top900[best]; top900[best] = tmp;
        fprintf(fout, "    [%zu, %zu, %zu, %zu]%s\n",
                top900[k].s, top900[k].e, top900[k].e - top900[k].s + 1, top900[k].d0,
                (k + 1 < 25 && k + 1 < nt900) ? "," : "");
        shown++;
    }
    fprintf(fout, "  ]\n}\n");
    fclose(fout);
    free(ops); free(depth0); free(diff_iv);
    return 0;
}
"""
c_live_path = TMP / "live_audit.c"
c_live_bin = TMP / "live_audit"
c_live_json = TMP / "live_audit.json"
c_live_path.write_text(c_live_src)
subprocess.run(["gcc", "-O3", str(c_live_path), "-o", str(c_live_bin)], check=True)
subprocess.run([str(c_live_bin), str(kmx_3fb), str(syn_file), str(c_live_json)], check=True)
live_res = json.loads(c_live_json.read_text())
log(f"C EXACT LIVENESS: max_holds={live_res['max_holds']}, max_interval_live={live_res['max_interval_live']}, "
    f"iv900_islands={live_res['n_islands_iv900']}, iv895_islands={live_res['n_islands_iv895']}")
log(f"  hist_iv_880_900: {live_res['hist_iv_880_900']}")
log(f"  top 10 widest iv900 spans: {live_res['widest_iv900'][:10]}")
for b in live_res["buckets"]:
    if b["max"] >= 895 or b["ccx"] >= 5000:
        log(f"  [{b['m']:3d}M..{b['m']+1:3d}M] min={b['min']} max={b['max']} at900={b['at900']:7d} ge895={b['ge895']:7d} "
            f"ccx={b['ccx']:6d} ccz={b['ccz']:4d} hmr={b['hmr']:5d} r={b['r']:4d} peak_d0={b['peak_d0']}({b['peak_d0_val']})")

# ==============================================================================
# PART 2: DISSECT ALL 7 dead_strict_ccx CLUSTERS + KONRAD SELECTOR + r5..r10
# ==============================================================================
dead_clusters = [
    ("D0_18", 114717701, 114718261, [552]),
    ("D1_54", 114769780, 114770931, [557, 86]),
    ("D2_54", 114864008, 114865479, [376, 557]),
    ("D3_68", 114948278, 114949064, [315, 400]),
    ("D4_54", 115016772, 115017683, [332, 86]),
    ("D5_54", 115070253, 115071244, [491, 302]),
    ("D6_66", 115110923, 115111575, [445, 302]),
]
# Stream kmx_3fb once to grab:
#  - Konrad selector windows: [54145..54200], [12992265..12992320], [24465955..24466010], [82163440..82163505]
#  - Exact PUSH_CONDITION stacks & surrounding ops for all 7 dead_strict_ccx clusters + forward trace of their targets!
#  - Also locate the EXACT start of quantum_decoder_to_field_1 (first quantum op) for diff vs 4b572141!
#  - Also grab ONE full r5..r10 window inside [89.9M..90.35M] to inspect the 186-T blocks!
konrad_snips = {
    "head": (54145, 54210, []),
    "anc1_end": (12992265, 12992325, []),
    "anc2_end": (24465955, 24466015, []),
    "sel_end": (82163440, 82163510, []),
}
dead_info = {name: {"start": s, "end": e, "targets": tgts, "cond_stack": None, "pre_ops": [],
                    "cluster_ccx": [], "post_ops": [], "target_trace": {q: [] for q in tgts},
                    "push_line": None, "pop_line": None}
             for name, s, e, tgts in dead_clusters}
active_traces = {}  # (name, q) -> active bool

cond_stack = []  # list of (push_line, cond_str)
r89_blocks = []  # summarize CCX/CCZ/HMR/R/PUSH blocks in [89900000..90350000]
cur_r89 = None

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        s = raw.strip()
        for k, (lo, hi, arr) in konrad_snips.items():
            if lo <= L < hi:
                arr.append((L, s))
        if s.startswith("PUSH_CONDITION"):
            cond_stack.append((L, s))
        elif s.startswith("POP_CONDITION"):
            popped = cond_stack.pop() if cond_stack else None
            # Check if any dead cluster was inside this block and just closed
            for name, d in dead_info.items():
                if d["push_line"] is not None and d["pop_line"] is None and popped and popped[0] == d["push_line"]:
                    d["pop_line"] = L

        # r89..90.35M anatomy
        if 89900000 <= L < 90350000:
            op = s.split()[0] if s else ""
            if op in ("CCX", "CCZ", "HMR", "R", "PUSH_CONDITION", "POP_CONDITION"):
                if op in ("CCX", "CCZ"):
                    if cur_r89 is None or cur_r89["kind"] != op or L - cur_r89["end"] > 500:
                        if cur_r89:
                            r89_blocks.append(cur_r89)
                        cur_r89 = {"kind": op, "start": L, "end": L, "cnt": 1, "depth": len(cond_stack)}
                    else:
                        cur_r89["end"] = L
                        cur_r89["cnt"] += 1
                else:
                    if cur_r89 and L - cur_r89["end"] > 100:
                        r89_blocks.append(cur_r89)
                        cur_r89 = None
                    if op in ("HMR", "R"):
                        if r89_blocks and r89_blocks[-1]["kind"] == op and L - r89_blocks[-1]["end"] <= 50:
                            r89_blocks[-1]["end"] = L
                            r89_blocks[-1]["cnt"] += 1
                        else:
                            r89_blocks.append({"kind": op, "start": L, "end": L, "cnt": 1, "depth": len(cond_stack)})

        # Dead clusters [114.70M .. 115.60M]
        if 114717000 <= L <= 115600000:
            for name, d in dead_info.items():
                if d["start"] - 25 <= L < d["start"]:
                    d["pre_ops"].append((L, s))
                if L == d["start"]:
                    d["cond_stack"] = list(cond_stack)
                    if cond_stack:
                        d["push_line"] = cond_stack[0][0]
                    for q in d["targets"]:
                        active_traces[(name, q)] = True
                if d["start"] <= L <= d["end"]:
                    if s.startswith("CCX ") or s.startswith("CCZ ") or s.startswith("HMR ") or s.startswith("R ") or s.startswith("PUSH") or s.startswith("POP"):
                        if len(d["cluster_ccx"]) < 30:
                            d["cluster_ccx"].append((L, s))
                if d["end"] < L <= d["end"] + 45:
                    d["post_ops"].append((L, s))

            # Forward trace of target qubits until unconditional HMR or R!
            if active_traces:
                toks = s.split()
                op = toks[0] if toks else ""
                if op in ("CX", "CZ", "CCX", "CCZ", "SWAP", "CSWAP", "HMR", "R", "X", "Z", "H", "S", "M"):
                    qset = [int(t[1:]) for t in toks[1:] if t.startswith("q") and t[1:].isdigit()]
                    is_cond = (len(cond_stack) > 0) or (" if " in s)
                    for key in list(active_traces.keys()):
                        name, q = key
                        if q in qset:
                            tr = dead_info[name]["target_trace"][q]
                            if len(tr) < 40:
                                tr.append((L, len(cond_stack), s))
                            if op in ("HMR", "R") and not is_cond and q == qset[0]:
                                del active_traces[key]

if cur_r89:
    r89_blocks.append(cur_r89)

log("=== DEAD_STRICT_CCX 7 CLUSTERS DISSECTION ===")
for name, d in dead_info.items():
    log(f"  {name} [{d['start']}..{d['end']}] targets={d['targets']} push={d['push_line']} pop={d['pop_line']} stack={d['cond_stack']}")
    for q in d["targets"]:
        tr = d["target_trace"][q]
        log(f"    target q{q} trace ({len(tr)} hits shown, last={tr[-1] if tr else None}):")
        for item in tr[:6]:
            log(f"      {item}")
        if len(tr) > 6:
            log(f"      ... last 4: {tr[-4:]}")

# ==============================================================================
# PART 3: EXACT DIFF OF 3fb3bafb vs TONY LI 4b572141 (QUANTUM BODY!)
# ==============================================================================
log("=== DIFFING 3fb3bafb VS TONY LI 4b572141 QUANTUM BODY ===")
from arithmetic import emit_product
from selector import Classical, emit_lambda_phase, gauges

tony_q_kmx = TMP / "tony_q.kmx"
stages = json.loads(TONY_STAGES.read_text())
# Emit from quantum_decoder_to_field_1 onward (skip registers, lambda_selector, classical_decoder_entry)
emitting = False
stage_offsets = []
with tony_q_kmx.open("wb") as out:
    for st in stages:
        if st.get("kmx") == "decoder/quantum_decoder_to_field_1.kmx.xz":
            emitting = True
        if not emitting:
            continue
        pos_b = out.tell()
        label = st.get("kmx") or st.get("generate") or f"field_{st.get('field')}"
        stage_offsets.append((label, pos_b))
        if "field" in st:
            for part in st["d16"]:
                if "product" in part:
                    emit_product(out, TONY_ROOT / part["product"])
                else:
                    with lzma.open(TONY_ROOT / part["kmx"], "rb") as src:
                        shutil.copyfileobj(src, out, 2**20)
        elif "kmx" in st:
            with lzma.open(TONY_ROOT / st["kmx"], "rb") as src:
                shutil.copyfileobj(src, out, 2**20)
        elif st.get("generate") == "lambda_phase":
            emit_lambda_phase(out)
        elif st.get("generate") == "restore_gauges":
            gauges(Classical(out), restore=True)

# Find exact alignment line in 3fb3bafb matching first 5 lines of tony_q.kmx!
with tony_q_kmx.open("r") as ft:
    tony_first = [ft.readline().strip() for _ in range(8)]
log(f"Tony quantum_decoder_to_field_1 first 5 lines: {tony_first[:5]}")

# Stream-align 3fb3bafb starting at first line matching tony_first[0..4]!
align_L = None
win = collections.deque(maxlen=5)
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 82000000:
            continue
        win.append((L, raw.strip()))
        if len(win) == 5 and [x[1] for x in win] == tony_first[:5]:
            align_L = win[0][0]
            break
log(f"Aligned 3fb3bafb with tony_q.kmx at line {align_L}!")

# Fast streaming resync diff between 3fb3bafb[align_L:] and tony_q.kmx!
diffs = []
if align_L is not None:
    with open(kmx_3fb) as f3, tony_q_kmx.open("r") as ft:
        for _ in range(align_L):
            f3.readline()
        l3 = align_L
        lt = 0
        # Buffered lookahead for resync
        buf3 = collections.deque()
        buft = collections.deque()
        def get3(k):
            while len(buf3) <= k:
                x = f3.readline()
                if not x:
                    return None
                buf3.append(x.strip())
            return buf3[k]
        def gett(k):
            while len(buft) <= k:
                x = ft.readline()
                if not x:
                    return None
                buft.append(x.strip())
            return buft[k]

        while True:
            s3 = get3(0)
            st = gett(0)
            if s3 is None and st is None:
                break
            if s3 == st:
                buf3.popleft(); buft.popleft(); l3 += 1; lt += 1
                continue
            # Mismatch! Find smallest (d3, dt) <= 80 where 5 consecutive lines match!
            found = None
            for tot in range(1, 160):
                for d3 in range(max(0, tot - 80), min(tot, 80) + 1):
                    dt = tot - d3
                    ok = True
                    for m in range(5):
                        a = get3(d3 + m)
                        b = gett(dt + m)
                        if a != b or a is None:
                            ok = False
                            break
                    if ok:
                        found = (d3, dt)
                        break
                if found:
                    break
            if found is None:
                # Try end-of-file or larger window
                diffs.append({"l3": l3, "lt": lt, "del_tony": [gett(k) for k in range(min(15, 20))],
                              "ins_3fb": [get3(k) for k in range(min(15, 20))], "resync": False})
                break
            d3, dt = found
            del_t = [buft.popleft() for _ in range(dt)]
            ins_3 = [buf3.popleft() for _ in range(d3)]
            diffs.append({"l3": l3, "lt": lt, "del_tony": del_t, "ins_3fb": ins_3, "resync": True})
            l3 += d3
            lt += dt

log(f"Found {len(diffs)} diff hunks between 3fb3bafb and Tony 4b572141:")
for idx, df in enumerate(diffs):
    log(f"  DIFF #{idx:2d} @ 3fb={df['l3']} (tony={df['lt']}): -tony({len(df['del_tony'])})={df['del_tony'][:6]}  +3fb({len(df['ins_3fb'])})={df['ins_3fb'][:6]}")

# Grab 40 lines BEFORE and AFTER each diff hunk in 3fb3bafb to inspect surrounding multipliers / HMRs!
diff_ctx = {i: {"before": [], "after": []} for i in range(len(diffs))}
diff_ranges = [(i, df["l3"] - 40, df["l3"] + len(df["ins_3fb"]) + 40) for i, df in enumerate(diffs)]
if diff_ranges:
    min_d = min(r[1] for r in diff_ranges)
    max_d = max(r[2] for r in diff_ranges)
    with open(kmx_3fb) as f:
        for L, raw in enumerate(f):
            if L < min_d:
                continue
            if L > max_d:
                break
            for i, lo, hi in diff_ranges:
                if lo <= L < diffs[i]["l3"]:
                    diff_ctx[i]["before"].append((L, raw.strip()))
                elif diffs[i]["l3"] <= L < hi:
                    diff_ctx[i]["after"].append((L, raw.strip()))

# ==============================================================================
# PART 4: 512-SHOT LIVE STREAMING EXECUTION!
# Measures:
#  A. Exact dynamic non-zero qubit count across 512 shots at peak iv900 & 1M checkpoints!
#  B. Exact 512-shot firing rates & executed Toffolis of all 7 dead_strict_ccx clusters!
#  C. Exact 512-shot firing rates of all 10 diff hunks!
#  D. Exact SCORE (zero count), LAMBDA, MU vs shot Toffoli count!
# ==============================================================================
N_SHOTS = 512
cut_tags = collections.defaultdict(list)
# Selector end cut (just before LAMBDA/MU XOR into E_1330/E_0)
cut_tags[82163466].append(("selector_end", 0))

# Pick top 12 depth-0 peak_iv900 checkpoints + 25 evenly spaced 2M depth-0 checkpoints
picked_ckpts = set()
for b in live_res["buckets"]:
    if b["peak_d0"] > 0 and (b["max"] >= 896 or b["m"] % 2 == 0):
        picked_ckpts.add(b["peak_d0"])
for span in live_res["widest_iv900"][:10]:
    if span[3] > 0:
        picked_ckpts.add(span[3])
for c in sorted(picked_ckpts):
    cut_tags[c].append(("q_ckpt", c))

# Dead cluster pre-push & post-pop cuts (ONLY at depth 0: push_line and pop_line+1!)
for name, d in dead_info.items():
    if d["push_line"] is not None and d["pop_line"] is not None:
        cut_tags[d["push_line"]].append(("dead_pre", name))
        cut_tags[d["pop_line"] + 1].append(("dead_post", name))

cuts = sorted(cut_tags.keys())
log(f"Streaming 512-shot simulation across {len(cuts)} exact depth-0 cuts ...")

weight_probs = dqi_ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
rng = np.random.default_rng(20261201)
syndromes, mbuc, phases = dqi_ver.sample_shots(spec, tables, rng, N_SHOTS, weight_probs)
input_syndromes = dqi_ver.to_bits(syndromes, spec.degree)
input_mbuc = dqi_ver.to_bits(mbuc, spec.degree)
# Compute error weights k for each shot? No need if we have syndrome_bits; actually sample_shots uses weights!

reg_lines = []
with open(kmx_3fb) as f:
    for line in f:
        if line.startswith("APPEND_TO_REGISTER") or line.startswith("REGISTER"):
            reg_lines.append(line)
        elif reg_lines:
            break
reg_kmx = TMP / "regs.kmx"
reg_kmx.write_text("".join(reg_lines))
reg_circ = km.Circuit.from_file(str(reg_kmx), format="kmx")

sim = km.Simulator(batch_size=N_SHOTS, debug_print=False, counting_operations=True, seed=20261201)
sim.use_same_registers_as(reg_circ)
sim.write_across_shots(syndrome_array, input_syndromes)
sim.write_across_shots(mbuc_array, input_mbuc)
del reg_circ
gc.collect()

seg_path = TMP / "seg.kmx"
cut_ptr = 0
next_cut = cuts[0]

def run_seg(sf: Path):
    if sf.stat().st_size == 0:
        return
    c = km.Circuit.from_file(str(sf), format="kmx")
    sim.do(c)
    del c
    gc.collect()

ckpt_stats = []
dead_live_stats = {}
dead_pre_T = {}
selector_scores = None
selector_lambda = None
selector_mu = None

out_f = seg_path.open("w")
with open(kmx_3fb) as f:
    for L, line in enumerate(f):
        if L == next_cut:
            out_f.close()
            run_seg(seg_path)
            cur_T = int(sim.operation_statistics().num_toffoli_like)
            tags = cut_tags[L]
            if any(t[0] == "q_ckpt" for t in tags):
                cur_q = sim.read_across_shots(all_q_arr)  # (900, N_SHOTS) bool
                ever_one = cur_q.any(axis=1)
                always_zero = (~ever_one)
                # Also compute per-shot Hamming weight? No, per-shot active qubits isn't enough; ever_one is global!
                # Also check max over shots of number of qubits == 1
                max_ones_shot = int(cur_q.sum(axis=0).max())
                ckpt_stats.append({
                    "line": L,
                    "n_ever_one": int(ever_one.sum()),
                    "n_always_zero": int(always_zero.sum()),
                    "always_zero_qs": [int(i) for i in np.where(always_zero)[0][:30]],
                    "max_ones_shot": max_ones_shot,
                    "cum_T_per_shot": cur_T / N_SHOTS,
                })
            for kind, arg in tags:
                if kind == "selector_end":
                    # Read SCORE (b154947..154958), LAMBDA (b154923..154934), MU (b154935..154946)
                    lam_bits = sim.read_across_shots(km.array([km.b(154923 + k) for k in range(12)]))
                    mu_bits = sim.read_across_shots(km.array([km.b(154935 + k) for k in range(12)]))
                    sc_bits = sim.read_across_shots(km.array([km.b(154947 + k) for k in range(12)]))
                    selector_lambda = np.sum(lam_bits.astype(np.int32) << np.arange(12)[:, None], axis=0)
                    selector_mu = np.sum(mu_bits.astype(np.int32) << np.arange(12)[:, None], axis=0)
                    selector_scores = np.sum(sc_bits.astype(np.int32) << np.arange(12)[:, None], axis=0)
                elif kind == "dead_pre":
                    dead_pre_T[arg] = cur_T
                    d = dead_info[arg]
                    cond_bit_str = d["cond_stack"][0][1].split()[-1].lstrip("!")
                    cb = int(cond_bit_str[1:])
                    cvals = sim.read_across_shots(km.array([km.b(cb)]))[0]
                    # Also check ALL bits in cond_stack!
                    stack_rates = []
                    for pl, ps in d["cond_stack"]:
                        bs = ps.split()[-1]
                        neg = bs.startswith("!")
                        bi = int(bs.lstrip("!")[1:])
                        v = sim.read_across_shots(km.array([km.b(bi)]))[0]
                        if neg:
                            v = ~v
                        stack_rates.append((ps, float(v.mean())))
                    dead_live_stats[arg] = {"stack_rates": stack_rates, "pre_T": cur_T}
                elif kind == "dead_post":
                    dt = cur_T - dead_pre_T[arg]
                    dead_live_stats[arg]["exec_T_total"] = dt
                    dead_live_stats[arg]["exec_T_per_shot"] = dt / N_SHOTS
            cut_ptr += 1
            next_cut = cuts[cut_ptr] if cut_ptr < len(cuts) else (1 << 60)
            out_f = seg_path.open("w")
        out_f.write(line)
out_f.close()
run_seg(seg_path)
final_T = int(sim.operation_statistics().num_toffoli_like)
log(f"512-shot streaming complete! mean_T = {final_T / N_SHOTS:.4f}")

log("=== DYNAMIC NON-ZERO QUBIT CHECKPOINTS (512 SHOTS) ===")
for c in ckpt_stats:
    if c["n_ever_one"] >= 885 or c["line"] < 90000000:
        log(f"  L={c['line']:9d}: ever_one={c['n_ever_one']:3d}, always_zero={c['n_always_zero']:3d}, "
            f"max_ones_shot={c['max_ones_shot']:3d}, cum_T={c['cum_T_per_shot']:9.1f}")
max_ever_one = max(c["n_ever_one"] for c in ckpt_stats) if ckpt_stats else -1
log(f"MAX n_ever_one across all {len(ckpt_stats)} checkpoints = {max_ever_one}!")

log("=== DEAD_STRICT_CCX 512-SHOT FIRING RATES & EXECUTED T/SHOT ===")
tot_dead_exec = 0.0
for name in [x[0] for x in dead_clusters]:
    st = dead_live_stats.get(name, {})
    tot_dead_exec += st.get("exec_T_per_shot", 0.0)
    log(f"  {name}: exec_T/shot={st.get('exec_T_per_shot', -1):.4f}  stack_rates={st.get('stack_rates')}")
log(f"TOTAL executed T/shot across all 7 dead_strict_ccx enclosing blocks = {tot_dead_exec:.4f}!")

if selector_scores is not None:
    log(f"Selector stats (512 shots): SCORE mean={selector_scores.mean():.3f}, min={selector_scores.min()}, "
        f"max={selector_scores.max()}, frac(MU!=0)={(selector_mu != 0).mean():.3f}, "
        f"frac(LAMBDA!=0)={(selector_lambda != 0).mean():.3f}")

report = {
    "live_exact": live_res,
    "ckpt_512shots": ckpt_stats,
    "max_ever_one_ckpt": max_ever_one,
    "dead_clusters": dead_info,
    "dead_live_512shots": dead_live_stats,
    "diffs_vs_tony": diffs,
    "diff_ctx": diff_ctx,
    "konrad_snips": {k: v[2] for k, v in konrad_snips.items()},
    "r89_blocks_first60": r89_blocks[:60],
    "selector_summary": {
        "score_mean": float(selector_scores.mean()) if selector_scores is not None else None,
        "score_hist": dict(collections.Counter(int(x) for x in selector_scores)) if selector_scores is not None else None,
        "mu_nonzero_frac": float((selector_mu != 0).mean()) if selector_mu is not None else None,
        "final_mean_T_512": final_T / N_SHOTS,
    },
}
out_path = WORK / "mega_audit_report.json"
out_path.write_text(json.dumps(report, indent=2))
log(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")

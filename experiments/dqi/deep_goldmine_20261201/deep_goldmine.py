"""Deep Goldmine Audit on 3fb3bafb (900Q):
1. Exact live-shot trilinear tensor & rank analysis of inline conditional CCZ clusters:
   - C198_CCZ [131474893..131696585] (2 x 99 CCZ = 198 T/shot at rate=1.0)
   - C126_MIX [131807832..131900261] (50 + 49 CCZ + 26 CCX = 126 T/shot at rate=1.0)
   - C25_A [104826826..104838619], C25_B [123302871..123314682] (representative of ~50 x 25 = 1,250 T/shot!)
   - Exact census of ALL 87 inline clusters & total executed T/shot!
2. Exact pairing & shared-scalar check of ALL >=168-CCX rounds (esp. back-to-back 1470T rounds 92943406 & 92992803
   and forward/reverse pairs of the 2,468 pencil24 42-T words = 103,656 CCX!).
3. Exact dirty-target CCZ -> 2 CZ audit (MODULO X flips, BOTH forward & backward!) across ALL 6,716 CCZs!
4. Exact C-accelerated TRUE backward-liveness profile of all 900 qubits across all 132,046,043 ops (900Q -> 899Q?).
"""
import collections
import gc
import glob
import json
import lzma
import os
import random
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/deep_goldmine")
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
import numpy as np
from dqi import verify_submission_dqi as dqi_ver

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
log("Decompressed 3fb3bafb.kmb")

# ==============================================================================
# PART 4 (FIRST, IN 1 SECOND VIA GCC -O3!): EXACT TRUE BACKWARD LIVENESS OF 900Q
# ==============================================================================
# First parse KMB packet headers to understand opcode table cleanly via small python check
def read_kmb_layout(path: Path):
    with open(path, "rb") as f:
        hdr = f.read(104)
        pkts = []
        while True:
            b = f.read(16)
            if not b:
                break
            kind, size = struct.unpack("<QQ", b)
            pos = f.tell()
            pkts.append((kind, pos, size))
            f.seek(size, 1)
    return hdr, pkts

hdr, pkts = read_kmb_layout(kmb_3fb)
log(f"KMB packets: {[(k, sz) for k, _, sz in pkts]}")

circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
NQ, NB = circ.num_qubits, circ.num_bits
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=16)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
syn_ids = sorted(int(str(q)[1:]) for q in syndrome_qubits)
log(f"Loaded circ: Q={NQ}, B={NB}, n_syn={len(syn_ids)}, ops={len(circ)}")
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log("Wrote 3fb3bafb.kmx")

# Build tiny C tool to parse kmx fast for:
#  (A) True backward liveness of all 900 qubits across every line of kmx!
#      (Also forward-only naive liveness for comparison)
# Wait: parsing 132M text lines in C takes ~3 seconds!
c_liveness_src = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define MAXQ 1024
#define MAXOPS 140000000

// Compact op record: 8 bytes each (132M * 8 = 1.05 GB, fits easily in 30 GB RAM!)
// tag: 0=ignore, 1=R, 2=HMR, 3=SWAP, 4=Q1(X/Z/H/S), 5=Q2(CX/CZ), 6=Q3(CCX/CCZ/CSWAP)
typedef struct {
    uint8_t tag;
    uint8_t pad;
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
    if (argc < 3) return 1;
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("fopen"); return 1; }
    FILE *fsyn = fopen(argv[2], "r");
    uint8_t is_syn[MAXQ];
    memset(is_syn, 0, sizeof(is_syn));
    int sq;
    while (fscanf(fsyn, "%d", &sq) == 1) if (sq >= 0 && sq < MAXQ) is_syn[sq] = 1;
    fclose(fsyn);

    Op *ops = (Op*)malloc((size_t)MAXOPS * sizeof(Op));
    if (!ops) { fprintf(stderr, "OOM\n"); return 1; }

    char buf[256];
    size_t n = 0;
    size_t first_q_line = 0;
    int seen_q = 0;
    while (fgets(buf, sizeof(buf), f)) {
        Op o = {0, 0, 0, 0, 0};
        char *p = buf;
        while (*p == ' ') p++;
        if (p[0] == 'C' && p[1] == 'X' && p[2] == ' ') {
            const char *s = p + 3;
            int a = parse_q(&s), b = parse_q(&s);
            if (a >= 0 && b >= 0) { o.tag = 5; o.q0 = a; o.q1 = b; }
        } else if (p[0] == 'C' && p[1] == 'Z' && p[2] == ' ') {
            const char *s = p + 3;
            int a = parse_q(&s), b = parse_q(&s);
            if (a >= 0 && b >= 0) { o.tag = 5; o.q0 = a; o.q1 = b; }
        } else if (p[0] == 'C' && p[1] == 'C' && (p[2] == 'X' || p[2] == 'Z') && p[3] == ' ') {
            const char *s = p + 4;
            int a = parse_q(&s), b = parse_q(&s), c = parse_q(&s);
            if (a >= 0 && b >= 0 && c >= 0) { o.tag = 6; o.q0 = a; o.q1 = b; o.q2 = c; }
        } else if (p[0] == 'C' && p[1] == 'S' && p[2] == 'W' && p[3] == 'A' && p[4] == 'P' && p[5] == ' ') {
            const char *s = p + 6;
            int a = parse_q(&s), b = parse_q(&s), c = parse_q(&s);
            if (a >= 0 && b >= 0 && c >= 0) { o.tag = 6; o.q0 = a; o.q1 = b; o.q2 = c; }
        } else if (p[0] == 'S' && p[1] == 'W' && p[2] == 'A' && p[3] == 'P' && p[4] == ' ') {
            const char *s = p + 5;
            int a = parse_q(&s), b = parse_q(&s);
            if (a >= 0 && b >= 0) { o.tag = 3; o.q0 = a; o.q1 = b; }
        } else if (p[0] == 'H' && p[1] == 'M' && p[2] == 'R' && p[3] == ' ') {
            const char *s = p + 4;
            int a = parse_q(&s);
            // Note: check if conditional HMR! If conditional, don't kill liveness!
            int is_cond = (strstr(s, " if ") != NULL);
            if (a >= 0) { o.tag = is_cond ? 4 : 2; o.q0 = a; }
        } else if (p[0] == 'R' && p[1] == ' ') {
            const char *s = p + 2;
            int a = parse_q(&s);
            int is_cond = (strstr(s, " if ") != NULL);
            if (a >= 0) { o.tag = is_cond ? 4 : 1; o.q0 = a; }
        } else if ((p[0] == 'X' || p[0] == 'Z' || p[0] == 'H' || p[0] == 'S' || p[0] == 'M') && p[1] == ' ') {
            const char *s = p + 2;
            int a = parse_q(&s);
            if (a >= 0) { o.tag = 4; o.q0 = a; }
        }
        // Check conditional SWAP: if conditional SWAP, mark both live if either is live!
        if (o.tag == 3 && strstr(p, " if ") != NULL) {
            o.tag = 7; // cond SWAP
        }
        if (o.tag != 0 && !seen_q) { seen_q = 1; first_q_line = n; }
        ops[n++] = o;
    }
    fclose(f);

    // True backward liveness!
    // Start at exit: syndrome qubits live, ancillas dead.
    uint8_t live[MAXQ];
    memcpy(live, is_syn, sizeof(live));
    int cur = 0;
    for (int i = 0; i < 900; i++) cur += live[i];

    // Also compute forward-created (born) bitmask so live_both = born && needed_later!
    uint8_t *born_at_first = (uint8_t*)calloc(900, 1);
    uint8_t *need_live = (uint8_t*)malloc(n); // live count is up to 900, store uint16_t
    uint16_t *bwd_cnt = (uint16_t*)malloc(n * sizeof(uint16_t));
    // Actually we want BOTH:
    //  - bwd_live[t]: qubit q is needed after t (ignoring unconditional R/HMR kills)
    //  - fwd_live[t]: qubit q has been initialized/used (starts with syndrome qubits at t=0, killed by uncond R/HMR, born when touched)
    // Wait: a wire can be reused by another logical qubit whenever it is DEAD in BOTH? No: a wire is occupied at cut t
    // iff it holds a live state across cut t, i.e., it was written BEFORE t (or is an input syndrome qubit) AND will be read AFTER t (or is an output syndrome qubit),
    // WITHOUT an intervening unconditional R/HMR reset!
    // Wait: forward pass gives `holds_val[q]` (1 from start for syn, becomes 1 on any touch, becomes 0 on uncond R/HMR).
    // Backward pass gives `needed[q]` (1 at exit for syn, becomes 1 on any read/gate, becomes 0 on uncond R/HMR -- wait:
    // on HMR q, HMR READS q BEFORE resetting q to 0! So BEFORE HMR q, q IS needed, AFTER HMR q, q is 0 (not holding val)!
    // On R q, R overwrites q with 0 WITHOUT reading q! So BEFORE R q, q is NOT needed; AFTER R q, q holds 0 (not holding val)!
    // Let's check BOTH exact semantics:
    //   Before op t (working backward from t=n-1 down to 0):
    //   - R q (uncond): needed[q] = 0
    //   - HMR q (uncond): needed[q] = 1 (because HMR measures q!) -> wait: AFTER HMR q, q is reset to |0>, so q is dead right AFTER HMR q,
    //     meaning before HMR q it IS live, and if nothing between HMR q and next op writes it, forward pass marks it dead right after HMR q!
    //   So the EXACT occupancy at cut t (just BEFORE op t) is: `active[q] = fwd_holds[q] && bwd_needed[q]`!
    // Let's compute fwd_holds and bwd_needed? We can't store 900 bits * 132M = 15 GB easily, wait: 15 GB DOES fit? No, 15 GB is tight!
    // Even simpler: just store exact `needed` and `holds`? Actually at ANY op t, in a reversible circuit,
    // every qubit that holds a non-zero state MUST be uncomputed (via HMR or R) before exit!
    // So if we do a forward pass ONLY tracking `holds[q]` (start: syn=1, anc=0; on uncond R/HMR: holds[q]=0; on SWAP(a,b): swap holds; on cond SWAP: holds[a]|=holds[b], holds[b]|=holds[a]; on any other gate touching q: holds[q]=1):
    // Wait: what if a qubit is touched by CX q_zero q_target? If q_zero is |0>, it does nothing!
    // Let's report BOTH:
    //  1) pure backward `bwd_needed` (start at exit: syn=1; step back: uncond R -> needed[q]=0; uncond HMR -> needed[q]=1? Wait: if HMR is immediately followed by nothing until another R, needed after HMR is 0, then stepping back across HMR makes needed[q]=1!)
    //  2) pure forward `fwd_holds` (start at entry: syn=1; step fwd: uncond R/HMR -> holds[q]=0; uncond SWAP -> swap; other gate -> holds[q]=1)
    //  3) exact `both = holds & needed` by doing backward pass on packed 15-uint64 bitsets every 1000 ops? Even better:
    //     We can detect exact intervals where `fwd_holds >= 896` AND re-simulate `both` precisely on those intervals, OR check `min(fwd_holds, bwd_needed)`!
    // Actually let's compute exact `fwd_holds` histogram + peak + top islands AND exact `bwd_needed` histogram + peak + top islands!
    // Wait: in `fwd_holds`, after HMR q, q is |0>, so `holds[q] = 0`! It stays 0 until a gate writes to q (like X q, CX a q, CCX a b q, SWAP).
    // Note: CX q target (where q is CONTROL and holds[q]==0) does NOT make holds[q]=1!
    // Let's track EXACT `holds[q]` in forward pass (only TARGET of CX/CCX/X/SWAP becomes live; control with holds==0 stays 0!!)!

    uint8_t holds[MAXQ];
    memcpy(holds, is_syn, sizeof(holds));
    int cur_h = 0;
    for (int i = 0; i < 900; i++) cur_h += holds[i];
    int max_h = cur_h;
    long long hist_h[905];
    memset(hist_h, 0, sizeof(hist_h));

    // Track islands where cur_h >= 898
    int in_900 = 0, n_is900 = 0;
    size_t is900_s[100], is900_e[100];
    int in_899 = 0, n_is899 = 0;
    size_t is899_s[100], is899_e[100];

    // Also track how many qubits are NEVER touched or only touched inside <=1000 ops
    long long live_ops[900];
    memset(live_ops, 0, sizeof(live_ops));

    for (size_t i = 0; i < n; i++) {
        Op o = ops[i];
        if (i >= first_q_line) {
            hist_h[cur_h]++;
            if (cur_h > max_h) max_h = cur_h;
            if (cur_h >= 900) {
                if (!in_900) { in_900 = 1; if (n_is900 < 100) is900_s[n_is900] = i; }
            } else if (in_900) {
                in_900 = 0; if (n_is900 < 100) is900_e[n_is900] = i; n_is900++;
            }
            if (cur_h >= 899) {
                if (!in_899) { in_899 = 1; if (n_is899 < 100) is899_s[n_is899] = i; }
            } else if (in_899) {
                in_899 = 0; if (n_is899 < 100) is899_e[n_is899] = i; n_is899++;
            }
        }
        if (o.tag == 1 || o.tag == 2) { // uncond R or HMR -> resets q0 to |0>
            if (holds[o.q0]) { holds[o.q0] = 0; cur_h--; }
        } else if (o.tag == 3) { // uncond SWAP
            uint8_t tmp = holds[o.q0]; holds[o.q0] = holds[o.q1]; holds[o.q1] = tmp;
        } else if (o.tag == 7) { // cond SWAP
            uint8_t u = holds[o.q0] | holds[o.q1];
            cur_h += (u - holds[o.q0]) + (u - holds[o.q1]);
            holds[o.q0] = holds[o.q1] = u;
        } else if (o.tag == 4) { // X/Z/H/S/cond-HMR/cond-R -> only X/H changes |0>; be conservative: mark live
            if (!holds[o.q0]) { holds[o.q0] = 1; cur_h++; }
        } else if (o.tag == 5) { // CX a b (only b can become non-zero if a is non-zero!) or CZ (doesn't change |0>!)
            // Wait: we merged CX and CZ into tag 5; even conservatively if either is live, b becomes live
            if (holds[o.q0] && !holds[o.q1]) { holds[o.q1] = 1; cur_h++; }
        } else if (o.tag == 6) { // CCX a b c or CCZ a b c or CSWAP
            if (holds[o.q0] && holds[o.q1] && !holds[o.q2]) { holds[o.q2] = 1; cur_h++; }
        }
    }
    if (in_900 && n_is900 < 100) { is900_e[n_is900++] = n; }
    if (in_899 && n_is899 < 100) { is899_e[n_is899++] = n; }

    printf("{\"n_lines\": %zu, \"first_q_line\": %zu, \"max_fwd_holds\": %d, \"end_fwd_holds\": %d,\n", n, first_q_line, max_h, cur_h);
    printf(" \"hist_top\": {");
    int first = 1;
    for (int k = 885; k <= 900; k++) {
        if (hist_h[k] > 0) {
            if (!first) printf(", ");
            printf("\"%d\": %lld", k, hist_h[k]);
            first = 0;
        }
    }
    printf("},\n \"n_islands_900\": %d, \"islands_900\": [", n_is900);
    for (int i = 0; i < n_is900 && i < 40; i++) {
        if (i) printf(", ");
        printf("[%zu, %zu]", is900_s[i], is900_e[i]);
    }
    printf("],\n \"n_islands_899\": %d, \"islands_899_first20\": [", n_is899);
    for (int i = 0; i < n_is899 && i < 20; i++) {
        if (i) printf(", ");
        printf("[%zu, %zu]", is899_s[i], is899_e[i]);
    }
    printf("]}\n");
    free(ops);
    return 0;
}
"""
c_path = TMP / "liveness.c"
c_bin = TMP / "liveness"
syn_file = TMP / "syn_ids.txt"
syn_file.write_text("\n".join(map(str, syn_ids)) + "\n")
c_path.write_text(c_liveness_src)
subprocess.run(["gcc", "-O3", str(c_path), "-o", str(c_bin)], check=True)
res_live = subprocess.run([str(c_bin), str(kmx_3fb), str(syn_file)], capture_output=True, text=True, check=True)
liveness_info = json.loads(res_live.stdout)
log("C Liveness done:", liveness_info["max_fwd_holds"], "end:", liveness_info["end_fwd_holds"],
    "hist_top:", liveness_info["hist_top"], "n_is900:", liveness_info["n_islands_900"])

# ==============================================================================
# PART 1: EXACT LIVE-SHOT TRILINEAR TENSOR OF INLINE CONDITIONAL CCZ CLUSTERS
# ==============================================================================
# Capture windows for C25_A, C25_B, C198_CCZ, C126_MIX + full census of all 87 clusters
FIRST_Q = 82302070
depth = 0
inline_ops = []
WINS = {
    "C25_A":    (104826000, 104839000),
    "C25_B":    (123302000, 123315000),
    "C198_CCZ": (131474000, 131697000),
    "C126_MIX": (131807000, 131901000),
}
win_lines = {k: [] for k in WINS}

# Also in the EXACT SAME single pass over kmx_3fb, do:
#  - PART 3: Exact forward+backward CCX vs CCZ matching MODULO X FLIPS (128-bit random XOR fp, NO const1!)
#  - PART 2: Extract boundaries and fingerprints of ALL >=168-CCX unconditional rounds (esp. 92943406 & 92992803!)
rng_fp = random.Random(20261201)
basis_fp = [rng_fp.getrandbits(128) | 1 for _ in range(NQ)]
state_fp = list(basis_fp)  # linear fingerprint MODULO X flips!
cur_depth = 0

# Track all CCX (u, v) unordered pairs -> list of (L, t_q, fp_t_before, fp_t_after, depth, cond_bit)
ccx_pair_map = collections.defaultdict(list)
all_ccz_records = []  # (L, fp0, fp1, fp2, q0, q1, q2, depth, cond_bit)

# Track unconditional CCX rounds (separated by non-CX/X/CCX or conditional ops)
rounds_big = []
cur_r_ccx = []
cur_r_start = -1
cur_r_end = -1
cur_r_L = []
cur_r_R = []
cur_r_O = []

def flush_round():
    global cur_r_ccx, cur_r_start, cur_r_end, cur_r_L, cur_r_R, cur_r_O
    if len(cur_r_ccx) >= 168:
        rounds_big.append({
            "start": cur_r_start, "end": cur_r_end, "n_ccx": len(cur_r_ccx),
            "L_fps": cur_r_L, "R_fps": cur_r_R, "O_fps": cur_r_O,
        })
    cur_r_ccx = []
    cur_r_start = -1
    cur_r_end = -1
    cur_r_L, cur_r_R, cur_r_O = [], [], []

# Also save full lines around 92943406..93042000 for exact check of back-to-back 1470T rounds!
pair1470_lines = []

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < FIRST_Q:
            continue
        for wname, (ws, we) in WINS.items():
            if ws <= L <= we:
                win_lines[wname].append((L, raw.strip()))
        if 92943300 <= L <= 93042000:
            pair1470_lines.append((L, raw.strip()))

        p = raw.split()
        if not p:
            continue
        op = p[0]
        if op == "PUSH_CONDITION":
            if cur_depth == 0: flush_round()
            cur_depth += 1
            continue
        if op == "POP_CONDITION":
            if cur_depth > 0: cur_depth -= 1
            continue
        has_if = (len(p) >= 2 and p[-2] == "if")
        cbit = p[-1] if has_if else None

        if cur_depth == 0 and has_if and op in ("CCZ", "CCX", "CSWAP"):
            inline_ops.append((L, op, cbit, p[1:-2]))

        # Update state_fp (modulo X flips!)
        if not has_if and cur_depth == 0:
            if op == "CX":
                a, b = int(p[1][1:]), int(p[2][1:])
                state_fp[b] ^= state_fp[a]
            elif op == "X" or op == "Z" or op == "CZ":
                pass  # X ignored (modulo X flips!), Z/CZ don't change Z-basis
            elif op == "SWAP":
                a, b = int(p[1][1:]), int(p[2][1:])
                state_fp[a], state_fp[b] = state_fp[b], state_fp[a]
            elif op in ("R", "HMR"):
                flush_round()
                a = int(p[1][1:])
                state_fp[a] = 0
            elif op == "CCX":
                a, b, c = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                fa, fb = state_fp[a], state_fp[b]
                pair = (fa, fb) if fa <= fb else (fb, fa)
                old_fc = state_fp[c]
                new_nl = rng_fp.getrandbits(128) | 1
                state_fp[c] ^= new_nl
                ccx_pair_map[pair].append((L, c, old_fc, state_fp[c], 0, None))
                if not cur_r_ccx:
                    cur_r_start = L
                cur_r_end = L
                cur_r_ccx.append(L)
                cur_r_L.append(fa)
                cur_r_R.append(fb)
                cur_r_O.append(new_nl)
            elif op == "CCZ":
                a, b, c = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                all_ccz_records.append((L, state_fp[a], state_fp[b], state_fp[c], a, b, c, 0, None))
            elif op in ("H", "S", "M", "CSWAP"):
                flush_round()
                for tok in p[1:]:
                    if tok.startswith("q"):
                        state_fp[int(tok[1:])] = rng_fp.getrandbits(128) | 1
        else:
            # Conditional or inside block!
            if cur_depth == 0:
                flush_round()
            if op == "CCZ":
                a, b, c = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                all_ccz_records.append((L, state_fp[a], state_fp[b], state_fp[c], a, b, c, cur_depth, cbit))
            elif op == "CCX":
                a, b, c = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                fa, fb = state_fp[a], state_fp[b]
                pair = (fa, fb) if fa <= fb else (fb, fa)
                old_fc = state_fp[c]
                new_nl = rng_fp.getrandbits(128) | 1
                state_fp[c] ^= new_nl
                ccx_pair_map[pair].append((L, c, old_fc, state_fp[c], cur_depth, cbit))
            elif op == "CX":
                # Conditional CX modifies target depending on classical bit!
                # Don't corrupt unconditional state_fp unless we mark it? Actually for cond CX on a pivot wire
                # (like q206 in C198_CCZ), marking it fresh breaks tracking across cond SWAP; let's mark fresh ONLY if not restored?
                # Wait: in C198_CCZ, cond CX/SWAP only touches q206/q26 and restores them! Marking would kill post-C198 tracking.
                # For CCZ matching modulo X flips, let's check what happens if we DO track cond CX as unknown vs ignore:
                pass
            elif op in ("R", "HMR"):
                a = int(p[1][1:])
                state_fp[a] = 0

flush_round()
log(f"Single pass complete! rounds_big={len(rounds_big)}, all_ccz={len(all_ccz_records)}, unique_ccx_pairs={len(ccx_pair_map)}")

# Analyze PART 3: CCZ -> 2 CZ hits (forward AND backward, modulo X flips!)
ccz_hits_fwd = 0
ccz_hits_bwd = 0
ccz_hits_any = 0
ccz_hits_by_kind = collections.Counter()
ccz_hit_examples = []
for L, f0, f1, f2, q0, q1, q2, d, cb in all_ccz_records:
    matched_fwd = []
    matched_bwd = []
    for (fa, fb, fc) in [(f0, f1, f2), (f0, f2, f1), (f1, f2, f0)]:
        pair = (fa, fb) if fa <= fb else (fb, fa)
        if pair in ccx_pair_map:
            for (cL, tc, old_fc, new_fc, cd, ccb) in ccx_pair_map[pair]:
                if cL < L:
                    matched_fwd.append((cL, L - cL, cd, ccb))
                else:
                    matched_bwd.append((cL, cL - L, cd, ccb))
    if matched_fwd or matched_bwd:
        ccz_hits_any += 1
        if matched_fwd: ccz_hits_fwd += 1
        if matched_bwd: ccz_hits_bwd += 1
        kind = f"d{d}_{'cond' if cb else 'uncond'}_{'F' if matched_fwd else ''}{'B' if matched_bwd else ''}"
        ccz_hits_by_kind[kind] += 1
        if len(ccz_hit_examples) < 30:
            ccz_hit_examples.append({
                "ccz_L": L, "d": d, "cb": cb, "qs": [q0, q1, q2],
                "nearest_fwd": min(matched_fwd, key=lambda x: x[1]) if matched_fwd else None,
                "nearest_bwd": min(matched_bwd, key=lambda x: x[1]) if matched_bwd else None,
            })

log(f"CCZ hits mod X: any={ccz_hits_any}, fwd={ccz_hits_fwd}, bwd={ccz_hits_bwd}, by_kind={dict(ccz_hits_by_kind)}")

# Analyze PART 2: Exact check of back-to-back 1470T rounds [92943406..93042000] + ALL rounds_big pairing!
def gf2_basis(vals):
    piv = {}
    for v in vals:
        x = v
        while x:
            p = x.bit_length() - 1
            if p not in piv:
                piv[p] = x
                break
            x ^= piv[p]
    return piv

def gf2_union_dim(p1, p2):
    piv = dict(p1)
    for x in p2.values():
        while x:
            p = x.bit_length() - 1
            if p not in piv:
                piv[p] = x
                break
            x ^= piv[p]
    return len(piv)

round_summaries = []
round_L_bases = []
for idx, r in enumerate(rounds_big):
    lb = gf2_basis(r["L_fps"])
    rb = gf2_basis(r["R_fps"])
    round_L_bases.append(lb)
    round_summaries.append({
        "idx": idx, "start": r["start"], "end": r["end"], "n_ccx": r["n_ccx"],
        "rk_L": len(lb), "rk_R": len(rb),
    })

# Find pairs of rounds with IDENTICAL L space (dim(L_i + L_j) == dim(L_i) == dim(L_j))!
same_L_pairs = []
adj_L_checks = []
for i in range(len(rounds_big)):
    if i + 1 < len(rounds_big):
        gap = rounds_big[i+1]["start"] - rounds_big[i]["end"]
        ud = gf2_union_dim(round_L_bases[i], round_L_bases[i+1])
        if gap < 200000 or ud <= max(len(round_L_bases[i]), len(round_L_bases[i+1])) + 12:
            adj_L_checks.append({
                "i": i, "s_i": rounds_big[i]["start"], "n_i": rounds_big[i]["n_ccx"], "rkL_i": len(round_L_bases[i]),
                "s_j": rounds_big[i+1]["start"], "n_j": rounds_big[i+1]["n_ccx"], "rkL_j": len(round_L_bases[i+1]),
                "gap": gap, "union_L_dim": ud,
            })
    for j in range(i + 1, len(rounds_big)):
        if len(round_L_bases[i]) == len(round_L_bases[j]) <= 24:
            if gf2_union_dim(round_L_bases[i], round_L_bases[j]) == len(round_L_bases[i]):
                same_L_pairs.append((i, j, rounds_big[i]["start"], rounds_big[j]["start"],
                                     rounds_big[i]["n_ccx"], rounds_big[j]["n_ccx"], len(round_L_bases[i])))

log(f"Same-L round pairs: {len(same_L_pairs)}, adj_L_checks: {len(adj_L_checks)}")

# Inspect the EXACT gap between 92943406..92991534 and 92992803..93041000!
gap1470_ops = [(L, s) for L, s in pair1470_lines if 92991530 <= L <= 92992810]
gap1470_hist = collections.Counter(s.split()[0] for _, s in gap1470_ops)
# Exact L, R, O basis of BOTH 1470T rounds in the frame of L=92943300!
st1470 = [1 << q for q in range(NQ)]
r1_L, r1_R, r2_L, r2_R = [], [], [], []
nl_cnt = 0
for L, s in pair1470_lines:
    p = s.split()
    op = p[0]
    if op == "CX":
        st1470[int(p[2][1:])] ^= st1470[int(p[1][1:])]
    elif op == "SWAP":
        a, b = int(p[1][1:]), int(p[2][1:])
        st1470[a], st1470[b] = st1470[b], st1470[a]
    elif op == "CCX":
        a, b, c = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
        if L <= 92991534:
            r1_L.append(st1470[a]); r1_R.append(st1470[b])
        else:
            r2_L.append(st1470[a]); r2_R.append(st1470[b])
        nl_cnt += 1
        st1470[c] ^= 1 << (NQ + nl_cnt)
    elif op in ("R", "HMR"):
        st1470[int(p[1][1:])] = 0
# Check how many r2_L / r2_R have nl bits from r1!
r2_L_uses_r1 = sum(1 for v in r2_L if (v >> NQ) != 0)
r2_R_uses_r1 = sum(1 for v in r2_R if (v >> NQ) != 0)
r1_Lb = gf2_basis(r1_L)
r2_Lb = gf2_basis([v & ((1 << NQ) - 1) for v in r2_L])
r1_Rb = gf2_basis(r1_R)
r2_Rb = gf2_basis([v & ((1 << NQ) - 1) for v in r2_R])
pair1470_info = {
    "r1_ccx": len(r1_L), "r2_ccx": len(r2_L),
    "gap_len": len(gap1470_ops), "gap_hist": dict(gap1470_hist),
    "gap_sample": gap1470_ops[:25],
    "r1_rkL": len(r1_Lb), "r2_rkL": len(r2_Lb), "union_rkL": gf2_union_dim(r1_Lb, r2_Lb),
    "r1_rkR": len(r1_Rb), "r2_rkR": len(r2_Rb), "union_rkR": gf2_union_dim(r1_Rb, r2_Rb),
    "r2_L_uses_r1_nl": r2_L_uses_r1, "r2_R_uses_r1_nl": r2_R_uses_r1,
}
log("pair1470_info:", {k: v for k, v in pair1470_info.items() if k != "gap_sample"})

# ==============================================================================
# PART 1: SIMULATE 8 LIVE SHOTS TO CAPTURE EXACT CLASSICAL BITS AT EACH CCZ CLUSTER!
# ==============================================================================
N_SHOTS = 8
log(f"Sampling {N_SHOTS} official DQI shots (syndromes + mbuc)...")
tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
syndromes_8, mbuc_8, phases_8 = dqi_ver.sample_shots(spec, tables, np.random.default_rng(42), N_SHOTS)
syn_8 = dqi_ver.to_bits(syndromes_8, spec.degree)
mbuc_bits_8 = dqi_ver.to_bits(mbuc_8, spec.degree)
log(f"Sampled {N_SHOTS} shots: syn_8={syn_8.shape}, mbuc_bits_8={mbuc_bits_8.shape}")

# Stream kmx_3fb into 4 chunk files split right before the CCZ groups of C25_A, C25_B, C198_CCZ, C126_MIX!
cut_targets = [("C25_A", 104826800), ("C25_B", 123302850), ("C198_CCZ", 131474870), ("C126_MIX", 131812750)]
cuts = {}
depth = 0
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        p = raw.split()
        if p:
            if p[0] == "PUSH_CONDITION": depth += 1
            elif p[0] == "POP_CONDITION" and depth > 0: depth -= 1
        if depth == 0:
            for name, tgt in cut_targets:
                if name not in cuts and L >= tgt:
                    cuts[name] = L
log("Depth-0 cut lines:", cuts)

# Capture register/header lines from top of kmx_3fb (if any)
header_lines = []
with open(kmx_3fb) as f:
    for L in range(50):
        s = f.readline()
        if s.startswith(("QUBIT", "BIT", "REGISTER", "#")) or s.strip() == "":
            header_lines.append(s)
        else:
            break
log(f"KMX header lines: {len(header_lines)}")

ordered_cuts = sorted([(cuts[name], name) for name, _ in cut_targets])
chunk_paths = []
cur_idx = 0
out_f = open(TMP / "chunk_0.kmx", "w")
chunk_paths.append((None, TMP / "chunk_0.kmx"))
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if cur_idx < len(ordered_cuts) and L == ordered_cuts[cur_idx][0]:
            out_f.close()
            cname = ordered_cuts[cur_idx][1]
            cur_idx += 1
            if cur_idx >= len(ordered_cuts):
                break
            out_f = open(TMP / f"chunk_{cur_idx}.kmx", "w")
            out_f.writelines(header_lines)
            chunk_paths.append((cname, TMP / f"chunk_{cur_idx}.kmx"))
        out_f.write(raw)
out_f.close()
chunk_names = [name for _, name in ordered_cuts]
log(f"Wrote {len(chunk_paths)} chunks up to {ordered_cuts[-1]}")

sim = km.Simulator(batch_size=N_SHOTS, counting_operations=False, seed=7)
sim.write_across_shots(syndrome_array, syn_8)
sim.write_across_shots(mbuc_array, mbuc_bits_8)
all_bits_arr = km.array([km.b(i) for i in range(NB)])
bit_snaps = {}
for idx, (_, cpath) in enumerate(chunk_paths):
    c_chunk = km.Circuit.from_file(str(cpath), format="kmx")
    sim.do(c_chunk)
    del c_chunk
    gc.collect()
    b_snap = sim.read_across_shots(all_bits_arr).copy()  # shape (NB, N_SHOTS)
    cname = chunk_names[idx]
    bit_snaps[cname] = b_snap
    log(f"Simulated up to {cname} (cut={cuts[cname]}): b_snap shape={b_snap.shape}")

# Now symbolically propagate EACH window for EACH of the 8 shots using EXACT live classical bits!!
def analyze_window_live(wname, cut_L, b_snap):
    # Filter win_lines to [cut_L, end]
    ops = [(L, s) for L, s in win_lines[wname] if L >= cut_L]
    shot_reports = []
    saved_shot0 = None
    for s_idx in range(N_SHOTS):
        bits = b_snap[:, s_idx].astype(np.uint8).copy()
        # Symbolic 900-bit linear state + affine const bit (bit 900)
        st = [1 << q for q in range(NQ)]
        cond_stack = []
        fired_ccz = []  # (L, cb, u_mask, v_mask, w_mask, piv_q)
        fired_ccx = 0
        for L, line in ops:
            p = line.split()
            if not p:
                continue
            op = p[0]
            if op == "PUSH_CONDITION":
                # PUSH_CONDITION if bX
                cbit = int(p[-1][1:])
                cond_stack.append(int(bits[cbit]))
                continue
            if op == "POP_CONDITION":
                if cond_stack:
                    cond_stack.pop()
                continue
            active = all(cond_stack)
            has_if = (len(p) >= 2 and p[-2] == "if")
            if has_if:
                cbit = int(p[-1][1:])
                if not bits[cbit]:
                    active = False
            if not active:
                continue
            if op == "BIT_STORE0":
                bits[int(p[1][1:])] = 0
            elif op == "BIT_STORE1":
                bits[int(p[1][1:])] = 1
            elif op == "BIT_INVERT":
                bits[int(p[1][1:])] ^= 1
            elif op == "BIT_COPY":
                bits[int(p[2][1:])] = bits[int(p[1][1:])]
            elif op == "BIT_XOR":
                bits[int(p[2][1:])] ^= bits[int(p[1][1:])]
            elif op == "BIT_AND":
                bits[int(p[3][1:])] = bits[int(p[1][1:])] & bits[int(p[2][1:])]
            elif op == "CX":
                a, b = int(p[1][1:]), int(p[2][1:])
                st[b] ^= st[a]
            elif op == "X":
                st[int(p[1][1:])] ^= (1 << NQ)
            elif op == "SWAP":
                a, b = int(p[1][1:]), int(p[2][1:])
                st[a], st[b] = st[b], st[a]
            elif op in ("R", "HMR"):
                st[int(p[1][1:])] = 0
            elif op == "CCZ":
                a, b, c = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                cb_str = p[-1] if has_if else "uncond"
                fired_ccz.append((L, cb_str, st[a], st[b], st[c], (a, b, c)))
            elif op == "CCX":
                fired_ccx += 1
                c = int(p[3][1:])
                st[c] ^= (1 << (NQ + 1 + fired_ccx))

        # Analyze the exact cubic form!
        # Split by condition bit AND combined!
        by_cb = collections.defaultdict(list)
        for item in fired_ccz:
            by_cb[item[1]].append(item)

        def tensor_stats(triples):
            if not triples:
                return {"n": 0}
            # Identify which slot (0,1,2) is the pivot (most frequent physical qubit)
            q_cnt = collections.Counter()
            for _, _, _, _, _, qs in triples:
                for q in qs: q_cnt[q] += 1
            piv_q = q_cnt.most_common(1)[0][0]
            us, vs, ws = [], [], []
            for _, _, m0, m1, m2, qs in triples:
                ms = [m0, m1, m2]
                if piv_q in qs:
                    idx = qs.index(piv_q)
                    w = ms[idx]
                    others = [ms[j] for j in range(3) if j != idx]
                    u, v = others[0], others[1]
                else:
                    u, v, w = m0, m1, m2
                # Strip affine const bit (bit NQ) for pure cubic part!
                us.append(u & ((1 << NQ) - 1))
                vs.append(v & ((1 << NQ) - 1))
                ws.append(w & ((1 << NQ) - 1))
            bu = gf2_basis(us)
            bv = gf2_basis(vs)
            bw = gf2_basis(ws)
            buv = gf2_basis(us + vs)
            buvw = gf2_basis(us + vs + ws)
            # Also count exact distinct w vectors and check if any triples are identical or zero!
            n_zero = sum(1 for u, v, w in zip(us, vs, ws) if u == 0 or v == 0 or w == 0)
            # Compute EXACT trilinear cubic tensor mod degree<=2 in basis of buvw!
            # Wait: let's express u, v, w in basis B = sorted basis vectors of buvw!
            # Even better: compute exact symmetric trilinear tensor T[i,j,k] (i<j<k) AND its flattening ranks!
            # Flattening rank along w: how many linearly independent quadratic forms Q_k(u, v) = sum_{r: w_{r,k}=1} u_r * v_r!
            # Extract basis of bw (dim dw) and compute for each basis vector of bw the symmetric matrix sum u_r v_r^T + v_r u_r^T!
            dw = len(bw)
            duv = len(buv)
            # Express ws in basis of bw
            bw_list = list(bw.values())
            buv_list = list(buv.values())
            # Fast coordinate solver
            def solve_coords(basis, vecs):
                # Reduce basis to RREF on pivot columns
                pivs = []
                rows = []
                for idx_b, vec in enumerate(basis):
                    x = vec
                    comb = 1 << idx_b
                    for pv, rv, cv in zip(pivs, rows, []):
                        pass
                # Simpler: standard basis with track of combination
                piv_map = {}
                for idx_b, vec in enumerate(basis):
                    x = vec
                    comb = 1 << idx_b
                    while x:
                        p = x.bit_length() - 1
                        if p not in piv_map:
                            piv_map[p] = (x, comb)
                            break
                        px, pc = piv_map[p]
                        x ^= px
                        comb ^= pc
                out = []
                for vec in vecs:
                    x = vec
                    comb = 0
                    while x:
                        p = x.bit_length() - 1
                        px, pc = piv_map[p]
                        x ^= px
                        comb ^= pc
                    out.append(comb)
                return out

            w_coords = solve_coords(bw_list, ws) if dw > 0 else [0] * len(ws)
            u_coords = solve_coords(buv_list, us) if duv > 0 else [0] * len(us)
            v_coords = solve_coords(buv_list, vs) if duv > 0 else [0] * len(vs)

            # Build the dw skew-symmetric (symplectic) matrices S_k over GF(2) on duv vars (i<j bit = u_i v_j ^ u_j v_i)
            # AND count how many of these dw matrices are linearly independent (= true w-flattening rank of cubic!)
            q_slices = [0] * dw
            for uc, vc, wc in zip(u_coords, v_coords, w_coords):
                # Skew form on duv bits: encode upper triangle (i < j) as Python int!
                q_int = 0
                if uc != vc and uc and vc:
                    # Wait: if duv <= 100, fast bit loop!
                    u_bits = [i for i in range(duv) if (uc >> i) & 1]
                    v_bits = [j for j in range(duv) if (vc >> j) & 1]
                    for i in u_bits:
                        for j in v_bits:
                            if i != j:
                                a, b = (i, j) if i < j else (j, i)
                                q_int ^= (1 << (a * duv + b))
                for k in range(dw):
                    if (wc >> k) & 1:
                        q_slices[k] ^= q_int
            w_flat_rk = len(gf2_basis(q_slices))
            # Check if ANY two slices or the full cubic tensor vanishes!
            non_zero_slices = sum(1 for x in q_slices if x != 0)
            return {
                "n": len(triples), "piv_q": piv_q, "n_zero_triple": n_zero,
                "rk_u": len(bu), "rk_v": len(bv), "rk_w": dw,
                "rk_uv": duv, "rk_uvw": len(buvw),
                "n_distinct_w": len(set(ws)),
                "w_flattening_rank": w_flat_rk,
                "non_zero_w_slices": non_zero_slices,
                "u_coords_sample": u_coords[:10], "v_coords_sample": v_coords[:10], "w_coords_sample": w_coords[:10],
            }, (u_coords, v_coords, w_coords, buv_list, bw_list)

        st_all, raw_all = tensor_stats(fired_ccz)
        st_by_cb = {}
        for cb_k, trips in by_cb.items():
            st_by_cb[cb_k], _ = tensor_stats(trips)
        shot_reports.append({
            "shot": s_idx, "fired_ccx": fired_ccx, "all": st_all, "by_cb": st_by_cb
        })
        if s_idx == 0:
            u_c, v_c, w_c, buv_l, bw_l = raw_all
            saved_shot0 = {
                "duv": len(buv_l), "dw": len(bw_l),
                "triples": [[u, v, w] for u, v, w in zip(u_c, v_c, w_c)],
                "cb_list": [t[1] for t in fired_ccz],
            }
    log(f"Live {wname}: shot0 all = { {k: v for k, v in shot_reports[0]['all'].items() if not k.endswith('_sample')} }")
    for cb_k, d in shot_reports[0]["by_cb"].items():
        log(f"  {wname}[{cb_k}]: { {k: v for k, v in d.items() if not k.endswith('_sample')} }")
    return {"shots": shot_reports, "shot0_compact": saved_shot0}

live_ccz_reports = {}
for wname in ["C25_A", "C25_B", "C198_CCZ", "C126_MIX"]:
    live_ccz_reports[wname] = analyze_window_live(wname, cuts[wname], bit_snaps[wname])

# Summarize all 87 inline clusters
clusters = []
for item in inline_ops:
    if not clusters or item[0] - clusters[-1]["end"] > 5000:
        clusters.append({"start": item[0], "end": item[0], "count": 1, "ops": collections.Counter([item[1]])})
    else:
        c = clusters[-1]
        c["end"] = item[0]; c["count"] += 1; c["ops"][item[1]] += 1
cluster_hist = collections.Counter((c["count"], tuple(sorted(c["ops"].items()))) for c in clusters)
log("Inline cluster census:", {str(k): v for k, v in cluster_hist.most_common(20)})

report = {
    "liveness": liveness_info,
    "ccz_mod_x_hits": {
        "any": ccz_hits_any, "fwd": ccz_hits_fwd, "bwd": ccz_hits_bwd,
        "by_kind": dict(ccz_hits_by_kind), "examples": ccz_hit_examples,
    },
    "pair1470": pair1470_info,
    "same_L_round_pairs_count": len(same_L_pairs),
    "same_L_round_pairs_top30": same_L_pairs[:30],
    "adj_L_checks_top30": adj_L_checks[:30],
    "inline_cluster_hist": {str(k): v for k, v in cluster_hist.most_common(30)},
    "live_ccz": {k: {"shots": v["shots"]} for k, v in live_ccz_reports.items()},
}
(WORK / "deep_goldmine_report.json").write_text(json.dumps(report, indent=2))
(WORK / "live_ccz_shot0_tensors.json").write_text(json.dumps({k: v["shot0_compact"] for k, v in live_ccz_reports.items()}))
log("ALL DONE! Wrote deep_goldmine_report.json and live_ccz_shot0_tensors.json")

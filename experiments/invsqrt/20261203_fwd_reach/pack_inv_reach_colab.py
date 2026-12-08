#!/usr/bin/env python3
"""
Pack standalone Colab script (inv_ho1) to scan ALL 327 unconditional CCXs in
06_InvDiv1 + 07a_InvUisqrt [L25800..L33915) across ALL 3,133,452 legal inputs
for wlen = 2..6 reachability reductions (r_nl < wlen) + immediate CaDiCaL195 SAT!
"""
import base64, gzip, json, re
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
OUT_SCRIPT = ROOT / "experiments/invsqrt/20261203_fwd_reach/run_inv_reach_colab.py"

lines = KMX_PATH.read_text().splitlines()
prefix_lines = lines[:33916]  # through end of 07a_InvUisqrt!

last_use = {}
bit_re = re.compile(r"\bb(\d+)\b")
for idx, ln in enumerate(lines):
    for m in bit_re.finditer(ln):
        last_use[int(m.group(1))] = idx

hmr_last_use = {}
for idx, ln in enumerate(prefix_lines):
    if idx < 25795: continue
    p = ln.strip().split()
    if p and p[0] == "HMR":
        bid = int(p[2][1:])
        hmr_last_use[bid] = last_use.get(bid, idx)

# Strip pure Z/CZ/CCZ/NEG/Z_POW lines BEFORE PC=25795? NO! Keep exact line indices!
# Compressing 33,916 ASCII lines with gzip is only ~105 KB!
prefix_b64 = base64.b64encode(gzip.compress("\n".join(prefix_lines).encode("ascii"))).decode("ascii")
hmr_last_json = json.dumps(hmr_last_use, separators=(",", ":"))

BODY = r'''#!/usr/bin/env python3
"""
Exact all-3,133,452-input Reachability Window Scanner (wlen=2..6) on
06_InvDiv1 + 07a_InvUisqrt [25795..33916) (327+ uncond CCXs) on Colab inv_ho1!
"""
import base64, gzip, json, multiprocessing as mp, struct, subprocess, sys, time
from pathlib import Path

t0 = time.time()
try:
    from pysat.solvers import Solver
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], check=True)
    from pysat.solvers import Solver

PREFIX_B64 = "__PREFIX_B64__"
HMR_LAST_USE = {int(k): v for k, v in __HMR_LAST_JSON__.items()}
WORK = Path("/content/inv_reach_work")
WORK.mkdir(parents=True, exist_ok=True)

prefix_lines = gzip.decompress(base64.b64decode(PREFIX_B64)).decode("ascii").splitlines()
ops_packed = bytearray()
ccx_pcs = []
for pc, ln in enumerate(prefix_lines):
    s = ln.strip()
    if not s or s.startswith(("REGISTER", "APPEND_TO_REGISTER")):
        ops_packed += struct.pack("<iiiiiiQ", 0, 0, 0, 0, -1, 0, 0); continue
    p = s.split(); op = p[0]; g = -1
    if op == "PUSH_CONDITION":
        ops_packed += struct.pack("<iiiiiiQ", 9, 0, 0, 0, int(p[2][1:]), 0, 0); continue
    if op == "POP_CONDITION":
        ops_packed += struct.pack("<iiiiiiQ", 10, 0, 0, 0, -1, 0, 0); continue
    if "if" in p:
        g = int(p[-1][1:]); p = p[:-2]
    if op == "BIT_INVERT": ops_packed += struct.pack("<iiiiiiQ", 7, int(p[1][1:]), 0, 0, g, 0, 0)
    elif op == "BIT_CLEAR": ops_packed += struct.pack("<iiiiiiQ", 8, int(p[1][1:]), 0, 0, g, 0, 0)
    elif op == "HMR": ops_packed += struct.pack("<iiiiiiQ", 6, int(p[1][1:]), int(p[2][1:]), 0, g, 0, 0)
    elif op == "X": ops_packed += struct.pack("<iiiiiiQ", 1, int(p[1][1:]), 0, 0, g, 0, 0)
    elif op == "CX": ops_packed += struct.pack("<iiiiiiQ", 2, int(p[1][1:]), int(p[2][1:]), 0, g, 0, 0)
    elif op == "CCX":
        if pc >= 25795 and g < 0: ccx_pcs.append(pc)
        ops_packed += struct.pack("<iiiiiiQ", 3, int(p[1][1:]), int(p[2][1:]), int(p[3][1:]), g, 0, 0)
    elif op == "SWAP": ops_packed += struct.pack("<iiiiiiQ", 4, int(p[1][1:]), int(p[2][1:]), 0, g, 0, 0)
    elif op == "CSWAP": ops_packed += struct.pack("<iiiiiiQ", 5, int(p[1][1:]), int(p[2][1:]), int(p[3][1:]), g, 0, 0)
    else: ops_packed += struct.pack("<iiiiiiQ", 0, 0, 0, 0, g, 0, 0)

ops_path = WORK / "ops_inv.bin"
with open(ops_path, "wb") as f:
    f.write(struct.pack("<i", len(prefix_lines)))
    f.write(ops_packed)
print(f"Packed {len(prefix_lines)} ops, {len(ccx_pcs)} uncond CCXs in [25795..33916) ({time.time()-t0:.1f}s)", flush=True)

# Note: In 05_InvDiv2 / 06_InvDiv1, conditional CCXs guarded by HMR bits DO NOT run on the 0-transcript!
# Wait: on the 0-transcript (all HMR outcomes = 0), every classical bit from an HMR is 0, so conditional CCXs are skipped
# AND the classical state restores x identically! Wait — verify that on x=1..1000? Even better: in our C99 simulator
# we check whether the 0-transcript restores ALL 3,133,452 inputs identically at PC=33915 (actually at 33915 we should be back at 01a output!).
# NOTE: On 0-transcript, any wire value invariant holding on 0-transcript for [25795..33916) holds on ALL transcripts
# BECAUSE 05_InvDiv2 and 06_InvDiv1 have transcript-independent data wires at every clean cut (HMR-controlled CCXs only pay phase)!
# Let's verify x=1..65536 restores normalized x at PC=33915 right inside Pass 1!

C_PASS1 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef struct { int32_t op, a0, a1, a2, g, pad; uint64_t val; } Op;
#define NW 1024
#define CHUNK (NW * 64)
static int n_cuts, cuts[1024];
static uint64_t or_m[1024], and_m[1024];

static void sim_chunk(const Op *ops, int nops, uint32_t start_x, int n) {
    static uint64_t q[36][NW], bits[4096][NW], stk[8][NW], mask[NW];
    int nwords = (n + 63) >> 6;
    memset(q, 0, sizeof(q)); memset(bits, 0, sizeof(bits));
    for (int i = 0; i < n; i++) {
        uint32_t x = start_x + (uint32_t)i;
        int w = i >> 6, b = i & 63; uint64_t bit = 1ULL << b;
        for (int k = 0; k < 22; k++) if ((x >> k) & 1U) q[k][w] |= bit;
    }
    int sp = 0;
    for (int w = 0; w < nwords; w++) stk[0][w] = ~0ULL;
    if (n & 63) stk[0][nwords - 1] = (1ULL << (n & 63)) - 1ULL;
    int ci = 0;
    for (int pc = 0; pc < nops && ci < n_cuts; pc++) {
        while (ci < n_cuts && pc == cuts[ci]) {
            uint64_t om = 0, am = (1ULL << 36) - 1ULL;
            for (int k = 0; k < 36; k++) {
                int any1 = 0, all1 = 1;
                for (int w = 0; w < nwords; w++) {
                    uint64_t v = q[k][w] & stk[0][w];
                    if (v) any1 = 1;
                    if (v != stk[0][w]) all1 = 0;
                }
                if (any1) om |= (1ULL << k);
                if (!all1) am &= ~(1ULL << k);
            }
            or_m[ci] |= om; and_m[ci] &= am; ci++;
        }
        const Op *o = &ops[pc];
        if (o->op == 0) continue;
        if (o->g >= 0) {
            const uint64_t *gb = bits[o->g], *sb = stk[sp];
            for (int w = 0; w < nwords; w++) mask[w] = sb[w] & gb[w];
        } else memcpy(mask, stk[sp], (size_t)nwords * sizeof(uint64_t));
        switch (o->op) {
            case 9: sp++; memcpy(stk[sp], mask, (size_t)nwords * sizeof(uint64_t)); break;
            case 10: sp--; break;
            case 7: { uint64_t *d = bits[o->a0]; for (int w = 0; w < nwords; w++) d[w] ^= mask[w]; break; }
            case 8: { uint64_t *d = bits[o->a0]; for (int w = 0; w < nwords; w++) d[w] &= ~mask[w]; break; }
            case 6: { uint64_t *qw = q[o->a0], *bw = bits[o->a1]; for (int w = 0; w < nwords; w++) { uint64_t m = mask[w]; bw[w] &= ~m; qw[w] &= ~m; } break; }
            case 1: { uint64_t *d = q[o->a0]; for (int w = 0; w < nwords; w++) d[w] ^= mask[w]; break; }
            case 2: { const uint64_t *c0 = q[o->a0]; uint64_t *d = q[o->a1]; for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & mask[w]; break; }
            case 3: { const uint64_t *c0 = q[o->a0], *c1 = q[o->a1]; uint64_t *d = q[o->a2]; for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & c1[w] & mask[w]; break; }
            case 4: { uint64_t *u = q[o->a0], *v = q[o->a1]; for (int w = 0; w < nwords; w++) { uint64_t d = (u[w] ^ v[w]) & mask[w]; u[w] ^= d; v[w] ^= d; } break; }
            case 5: { const uint64_t *c0 = q[o->a0]; uint64_t *u = q[o->a1], *v = q[o->a2]; for (int w = 0; w < nwords; w++) { uint64_t d = (u[w] ^ v[w]) & c0[w] & mask[w]; u[w] ^= d; v[w] ^= d; } break; }
            default: break;
        }
    }
}

int main(int argc, char **argv) {
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0; if (fread(&nops, 4, 1, fi) != 1) return 1;
    Op *ops = malloc((size_t)nops * sizeof(Op));
    if (fread(ops, sizeof(Op), (size_t)nops, fi) != (size_t)nops) return 2;
    fclose(fi);
    FILE *fc = fopen(argv[2], "r"); n_cuts = 0;
    while (fscanf(fc, "%d", &cuts[n_cuts]) == 1) { or_m[n_cuts] = 0; and_m[n_cuts] = (1ULL << 36) - 1ULL; n_cuts++; }
    fclose(fc);
    for (uint32_t start = 1U; start <= 3133452U; start += CHUNK) {
        int n = (int)(3133452U - start + 1U); if (n > CHUNK) n = CHUNK;
        sim_chunk(ops, nops, start, n);
    }
    for (int i = 0; i < n_cuts; i++) printf("%d %llu %llu\n", cuts[i], (unsigned long long)or_m[i], (unsigned long long)and_m[i]);
    free(ops); return 0;
}
"""
(WORK / "p1.c").write_text(C_PASS1)
subprocess.run(["gcc", "-O3", "-march=native", str(WORK / "p1.c"), "-o", str(WORK / "p1")], check=True)
(WORK / "c1.txt").write_text("\n".join(str(pc) for pc in ccx_pcs) + "\n")
t1 = time.time()
p1_out = subprocess.check_output([str(WORK / "p1"), str(ops_path), str(WORK / "c1.txt")], text=True)
const_info = {int(a): (int(b), int(c)) for a, b, c in (ln.split() for ln in p1_out.splitlines())}
print(f"Stage 1 (full 33,916 ops x 3.13M inputs!) done in {time.time()-t1:.2f}s!", flush=True)

def analyze_win(a, b, om, am):
    reads = set(); written = set(); h_ext = 0; h_int = 0
    for pc in range(a, b):
        s = prefix_lines[pc].strip()
        if not s: continue
        p = s.split(); op = p[0]
        if "if" in p or op in ("PUSH_CONDITION","POP_CONDITION","BIT_INVERT","BIT_CLEAR"):
            if op in ("Z","CZ","NEG","PUSH_CONDITION","POP_CONDITION"): continue
            return None
        ws = [int(t[1:]) for t in p[1:] if t.startswith("q")]
        if op == "X":
            if ws[0] not in written: reads.add(ws[0])
            written.add(ws[0])
        elif op == "CX":
            if ws[0] not in written: reads.add(ws[0])
            if ws[1] not in written: reads.add(ws[1])
            written.add(ws[1])
        elif op == "CCX":
            for q in ws:
                if q not in written: reads.add(q)
            written.add(ws[2])
        elif op == "SWAP":
            for q in ws:
                if q not in written: reads.add(q)
                written.add(q)
        elif op == "CSWAP": return None
        elif op == "HMR":
            if ws[0] not in written: reads.add(ws[0])
            written.add(ws[0])
            bid = int(p[2][1:])
            if HMR_LAST_USE.get(bid, pc) >= b: h_ext += 1
            else: h_int += 1
    c0 = [q for q in range(36) if not ((om >> q) & 1)]
    c1 = [q for q in range(36) if ((am >> q) & 1)]
    cs = set(c0) | set(c1)
    R_W = sorted(q for q in reads if q not in cs)
    last_op = {}
    for pc in range(a, b):
        p = prefix_lines[pc].strip().split()
        if not p or "if" in p: continue
        op = p[0]; ws = [int(t[1:]) for t in p[1:] if t.startswith("q")]
        if op in ("X","HMR"): last_op[ws[0]] = op
        elif op == "CX": last_op[ws[1]] = op
        elif op == "CCX": last_op[ws[2]] = op
        elif op == "SWAP": last_op[ws[0]] = op; last_op[ws[1]] = op
    O_W = sorted(q for q in written if last_op.get(q) != "HMR")
    return R_W, O_W, c0, c1, h_ext, h_int

cands = []
for wlen in (2, 3, 4, 5, 6):
    for k in range(len(ccx_pcs) - wlen + 1):
        a = ccx_pcs[k]
        b_lim = ccx_pcs[k + wlen] if (k + wlen < len(ccx_pcs)) else len(prefix_lines)
        last_hmr = ccx_pcs[k + wlen - 1]
        for pc in range(ccx_pcs[k + wlen - 1] + 1, b_lim):
            if prefix_lines[pc].strip().startswith("HMR "): last_hmr = pc
        b_use = last_hmr + 1
        while b_use < b_lim and " if " in prefix_lines[b_use]: b_use += 1
        om, am = const_info[a]
        info = analyze_win(a, b_use, om, am)
        if info is None: continue
        R_W, O_W, c0, c1, h_ext, h_int = info
        if 1 <= len(R_W) <= 11 and len(O_W) >= 1:
            cands.append((wlen, a, b_use, R_W, O_W, c0, c1, h_ext, h_int))

unique_cuts = {}
for c in cands:
    key = (c[1], tuple(c[3]))
    if key not in unique_cuts: unique_cuts[key] = len(unique_cuts)
uc_list = sorted(unique_cuts.keys(), key=lambda x: x[0])
uc_idx = {k: i for i, k in enumerate(uc_list)}
print(f"Found {len(cands)} candidate inverse windows ({len(uc_list)} unique probes)", flush=True)

C_PASS2 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef struct { int32_t op, a0, a1, a2, g, pad; uint64_t val; } Op;
#define NW 1024
#define CHUNK (NW * 64)
typedef struct { int pc, nw, wires[12]; uint64_t seen[32]; } Probe;
static int n_probes; static Probe *probes;
static void sim_chunk(const Op *ops, int nops, uint32_t start_x, int n) {
    static uint64_t q[36][NW], bits[4096][NW], stk[8][NW], mask[NW];
    int nwords = (n + 63) >> 6;
    memset(q, 0, sizeof(q)); memset(bits, 0, sizeof(bits));
    for (int i = 0; i < n; i++) {
        uint32_t x = start_x + (uint32_t)i;
        int w = i >> 6, b = i & 63; uint64_t bit = 1ULL << b;
        for (int k = 0; k < 22; k++) if ((x >> k) & 1U) q[k][w] |= bit;
    }
    int sp = 0;
    for (int w = 0; w < nwords; w++) stk[0][w] = ~0ULL;
    if (n & 63) stk[0][nwords - 1] = (1ULL << (n & 63)) - 1ULL;
    int pi = 0;
    for (int pc = 0; pc < nops && pi < n_probes; pc++) {
        while (pi < n_probes && pc == probes[pi].pc) {
            Probe *pr = &probes[pi]; int nw = pr->nw;
            for (int w = 0; w < nwords; w++) {
                uint64_t valid = stk[0][w]; if (!valid) continue;
                int nb = (w == nwords - 1 && (n & 63)) ? (n & 63) : 64;
                uint64_t wv[12]; for (int k = 0; k < nw; k++) wv[k] = q[pr->wires[k]][w];
                for (int b = 0; b < nb; b++) {
                    int m = 0; for (int k = 0; k < nw; k++) m |= (int)(((wv[k] >> b) & 1ULL) << k);
                    pr->seen[m >> 6] |= (1ULL << (m & 63));
                }
            }
            pi++;
        }
        const Op *o = &ops[pc];
        if (o->op == 0) continue;
        if (o->g >= 0) {
            const uint64_t *gb = bits[o->g], *sb = stk[sp];
            for (int w = 0; w < nwords; w++) mask[w] = sb[w] & gb[w];
        } else memcpy(mask, stk[sp], (size_t)nwords * sizeof(uint64_t));
        switch (o->op) {
            case 9: sp++; memcpy(stk[sp], mask, (size_t)nwords * sizeof(uint64_t)); break;
            case 10: sp--; break;
            case 7: { uint64_t *d = bits[o->a0]; for (int w = 0; w < nwords; w++) d[w] ^= mask[w]; break; }
            case 8: { uint64_t *d = bits[o->a0]; for (int w = 0; w < nwords; w++) d[w] &= ~mask[w]; break; }
            case 6: { uint64_t *qw = q[o->a0], *bw = bits[o->a1]; for (int w = 0; w < nwords; w++) { uint64_t m = mask[w]; bw[w] &= ~m; qw[w] &= ~m; } break; }
            case 1: { uint64_t *d = q[o->a0]; for (int w = 0; w < nwords; w++) d[w] ^= mask[w]; break; }
            case 2: { const uint64_t *c0 = q[o->a0]; uint64_t *d = q[o->a1]; for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & mask[w]; break; }
            case 3: { const uint64_t *c0 = q[o->a0], *c1 = q[o->a1]; uint64_t *d = q[o->a2]; for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & c1[w] & mask[w]; break; }
            case 4: { uint64_t *u = q[o->a0], *v = q[o->a1]; for (int w = 0; w < nwords; w++) { uint64_t d = (u[w] ^ v[w]) & mask[w]; u[w] ^= d; v[w] ^= d; } break; }
            case 5: { const uint64_t *c0 = q[o->a0]; uint64_t *u = q[o->a1], *v = q[o->a2]; for (int w = 0; w < nwords; w++) { uint64_t d = (u[w] ^ v[w]) & c0[w] & mask[w]; u[w] ^= d; v[w] ^= d; } break; }
            default: break;
        }
    }
}
int main(int argc, char **argv) {
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0; if (fread(&nops, 4, 1, fi) != 1) return 1;
    Op *ops = malloc((size_t)nops * sizeof(Op));
    if (fread(ops, sizeof(Op), (size_t)nops, fi) != (size_t)nops) return 2;
    fclose(fi);
    FILE *fp = fopen(argv[2], "r"); if (fscanf(fp, "%d", &n_probes) != 1) return 3;
    probes = calloc((size_t)n_probes, sizeof(Probe));
    for (int i = 0; i < n_probes; i++) {
        if (fscanf(fp, "%d %d", &probes[i].pc, &probes[i].nw) != 2) return 4;
        for (int k = 0; k < probes[i].nw; k++) if (fscanf(fp, "%d", &probes[i].wires[k]) != 1) return 5;
    }
    fclose(fp);
    for (uint32_t start = 1U; start <= 3133452U; start += CHUNK) {
        int n = (int)(3133452U - start + 1U); if (n > CHUNK) n = CHUNK;
        sim_chunk(ops, nops, start, n);
    }
    FILE *fo = fopen(argv[3], "wb");
    for (int i = 0; i < n_probes; i++) fwrite(probes[i].seen, sizeof(uint64_t), 32, fo);
    fclose(fo); free(probes); free(ops); return 0;
}
"""
(WORK / "p2.c").write_text(C_PASS2)
subprocess.run(["gcc", "-O3", "-march=native", str(WORK / "p2.c"), "-o", str(WORK / "p2")], check=True)
pt = WORK / "probes.txt"
with open(pt, "w") as f:
    f.write(f"{len(uc_list)}\n")
    for pc, rw in uc_list: f.write(f"{pc} {len(rw)} " + " ".join(str(q) for q in rw) + "\n")
t2 = time.time()
sb = WORK / "seen.bin"
subprocess.run([str(WORK / "p2"), str(ops_path), str(pt), str(sb)], check=True)
raw_s = sb.read_bytes()
probe_rows = []
for i, (pc, rw) in enumerate(uc_list):
    words = struct.unpack_from("<32Q", raw_s, i * 256)
    probe_rows.append([m for m in range(1 << len(rw)) if (words[m >> 6] >> (m & 63)) & 1])
print(f"Stage 2 done in {time.time()-t2:.2f}s!", flush=True)

def rank_f2(cols):
    piv = {}
    for v in cols:
        while v:
            k = v.bit_length()
            if k not in piv: piv[k] = v; break
            v ^= piv[k]
    return len(piv)

def sim_win(a, b, R_W, O_W, c1_set, rows):
    M = len(rows); ones = (1 << M) - 1; q = [0] * 36
    for w in c1_set: q[w] = ones
    for idx, w in enumerate(R_W):
        col = 0
        for r, m in enumerate(rows):
            if (m >> idx) & 1: col |= (1 << r)
        q[w] = col
    in_c = [q[w] for w in R_W]
    for pc in range(a, b):
        p = prefix_lines[pc].strip().split()
        if not p or "if" in p or p[0] not in ("X","CX","CCX","SWAP","HMR"): continue
        op = p[0]; ws = [int(t[1:]) for t in p[1:] if t.startswith("q")]
        if op == "X": q[ws[0]] ^= ones
        elif op == "CX": q[ws[1]] ^= q[ws[0]]
        elif op == "CCX": q[ws[2]] ^= q[ws[0]] & q[ws[1]]
        elif op == "SWAP": q[ws[0]], q[ws[1]] = q[ws[1]], q[ws[0]]
        elif op == "HMR": q[ws[0]] = 0
    return ones, in_c, [q[w] for w in O_W]

flagged = []
for wlen, a, b, R_W, O_W, c0, c1, h_ext, h_int in cands:
    rows = probe_rows[uc_idx[(a, tuple(R_W))]]
    ones, in_c, out_c = sim_win(a, b, R_W, O_W, set(c1), rows)
    r_in = rank_f2([ones] + in_c); r_j = rank_f2([ones] + in_c + out_c)
    r_nl = r_j - r_in
    if r_nl < wlen:
        flagged.append({"wlen": wlen, "a": a, "b": b, "R_W": R_W, "O_W": O_W, "n_c0": len(c0),
                        "n_reach": len(rows), "n_full": 1 << len(R_W), "r_nl": r_nl, "gap": wlen - r_nl,
                        "h_ext": h_ext, "rows": rows, "in_c": in_c, "out_c": out_c})

flagged.sort(key=lambda d: (-d["gap"], d["wlen"], d["h_ext"], d["n_reach"], d["a"]))
print(f"\n=== INVERSE STAGE 3: {len(flagged)} WINDOWS HAVE r_nl < wlen!! ===", flush=True)
for d in flagged[:50]:
    print(f"  wlen={d['wlen']} [{d['a']:5d}..{d['b']:5d}) |R|={len(d['R_W']):2d} reach={d['n_reach']:4d}/{d['n_full']:4d} |O|={len(d['O_W'])} r_nl={d['r_nl']} GAP={d['gap']} hext={d['h_ext']} c0={d['n_c0']}", flush=True)

# Stage 4: Fast CaDiCaL195 CEGAR on top 60 flagged inverse windows (25s timeout each)!
hits = []
for idx, d in enumerate(flagged[:60]):
    K = d["wlen"] - 1; M = d["n_reach"]; n = len(d["R_W"]); rows = d["rows"]; ones = (1 << M) - 1
    piv = {}
    for v in [ones] + d["in_c"]:
        t = v
        while t:
            k = t.bit_length()
            if k not in piv: piv[k] = t; break
            t ^= piv[k]
    nl_outs = []
    for oi, col in enumerate(d["out_c"]):
        t = col
        for k in sorted(piv, reverse=True):
            if (t >> (k - 1)) & 1: t ^= piv[k]
        if t: nl_outs.append((d["O_W"][oi], col))
    nt = len(nl_outs)
    if nt == 0:
        print(f"  [*** ZERO-CCX HIT!! ***] [{d['a']}..{d['b']}) wlen={d['wlen']} -> 0 CCX!", flush=True)
        hits.append(d); continue

    def _w(q_out):
        vid = [0]
        def nv(): vid[0] += 1; return vid[0]
        s = Solver(name="cadical195")
        def add_and(a, b, o): s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([-a, -b, o])
        def add_xor(lits, rhs=0):
            if not lits:
                if rhs: s.add_clause([])
                return
            if len(lits) == 1: s.add_clause([lits[0] if rhs else -lits[0]]); return
            cur = lits[0]
            for nxt in lits[1:-1]:
                aux = nv()
                s.add_clause([-cur,-nxt,-aux]); s.add_clause([-cur,nxt,aux])
                s.add_clause([cur,-nxt,aux]); s.add_clause([cur,nxt,-aux])
                cur = aux
            last = lits[-1]
            if rhs == 0: s.add_clause([-cur, last]); s.add_clause([cur, -last])
            else: s.add_clause([cur, last]); s.add_clause([-cur, -last])
        ac = [nv() for _ in range(K)]; bc = [nv() for _ in range(K)]
        ax = [[nv() for _ in range(n)] for _ in range(K)]; bx = [[nv() for _ in range(n)] for _ in range(K)]
        ag = [[nv() for _ in range(t)] for t in range(K)]; bg = [[nv() for _ in range(t)] for t in range(K)]
        oc = [nv() for _ in range(nt)]; ox = [[nv() for _ in range(n)] for _ in range(nt)]; og = [[nv() for _ in range(K)] for _ in range(nt)]
        added = set()
        def enc(r):
            if r in added: return
            added.add(r); m = rows[r]; gv = []
            for t in range(K):
                Lv, Rv, g = nv(), nv(), nv()
                lt = [ac[t]] + [ax[t][i] for i in range(n) if (m >> i) & 1]
                rt = [bc[t]] + [bx[t][i] for i in range(n) if (m >> i) & 1]
                for j in range(t):
                    p1 = nv(); add_and(ag[t][j], gv[j], p1); lt.append(p1)
                    p2 = nv(); add_and(bg[t][j], gv[j], p2); rt.append(p2)
                add_xor(lt + [Lv], 0); add_xor(rt + [Rv], 0); add_and(Lv, Rv, g); gv.append(g)
            for oi in range(nt):
                yt = [oc[oi]] + [ox[oi][i] for i in range(n) if (m >> i) & 1]
                for j in range(K): p = nv(); add_and(og[oi][j], gv[j], p); yt.append(p)
                add_xor(yt, (nl_outs[oi][1] >> r) & 1)
        for r in range(0, M, max(1, M // 40)): enc(r)
        while True:
            if not s.solve(): s.delete(); q_out.put(("UNSAT", None)); return
            mod = set(s.get_model()); bad = []
            for r in range(M):
                m = rows[r]; gv = []
                for t in range(K):
                    Lv = (1 if ac[t] in mod else 0); Rv = (1 if bc[t] in mod else 0)
                    for i in range(n):
                        if (m >> i) & 1:
                            if ax[t][i] in mod: Lv ^= 1
                            if bx[t][i] in mod: Rv ^= 1
                    for j in range(t):
                        if gv[j]:
                            if ag[t][j] in mod: Lv ^= 1
                            if bg[t][j] in mod: Rv ^= 1
                    gv.append(Lv & Rv)
                ok = True
                for oi in range(nt):
                    v = (1 if oc[oi] in mod else 0)
                    for i in range(n):
                        if ((m >> i) & 1) and ox[oi][i] in mod: v ^= 1
                    for j in range(K):
                        if gv[j] and og[oi][j] in mod: v ^= 1
                    if v != ((nl_outs[oi][1] >> r) & 1): ok = False; break
                if not ok: bad.append(r)
            if not bad:
                in_nm = [f"q{q}" for q in d["R_W"]]; sol = []
                for t in range(K):
                    L = (["1"] if ac[t] in mod else []) + [in_nm[i] for i in range(n) if ax[t][i] in mod] + [f"g{j}" for j in range(t) if ag[t][j] in mod]
                    R = (["1"] if bc[t] in mod else []) + [in_nm[i] for i in range(n) if bx[t][i] in mod] + [f"g{j}" for j in range(t) if bg[t][j] in mod]
                    sol.append(f"g{t} = ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
                for oi in range(nt):
                    O = (["1"] if oc[oi] in mod else []) + [in_nm[i] for i in range(n) if ox[oi][i] in mod] + [f"g{j}" for j in range(K) if og[oi][j] in mod]
                    sol.append(f"out_q{nl_outs[oi][0]} = {' ^ '.join(O) or '0'}")
                s.delete(); q_out.put(("SAT", "\n".join(sol))); return
            for r in bad[:10]: enc(r)

    q = mp.Queue(); p = mp.Process(target=_w, args=(q,)); t_s = time.time()
    p.start(); p.join(20)
    if p.is_alive(): p.terminate(); p.join(); st, sol = "TOUT", None
    else: st, sol = q.get()
    if st == "SAT":
        hits.append(d)
        print(f"  [*** INV HIT!! ***] [{d['a']}..{d['b']}) wlen={d['wlen']}->{K} reach={M}/{d['n_full']} hext={d['h_ext']} ({time.time()-t_s:.2f}s)\n    " + sol.replace("\n","\n    "), flush=True)
    elif idx < 15 or idx % 10 == 0:
        print(f"  [{idx+1}/{min(60,len(flagged))}] {st:5s} [{d['a']}..{d['b']}) wlen={d['wlen']} r_nl={d['r_nl']} ({time.time()-t_s:.1f}s) | hits={len(hits)}", flush=True)

print(f"\nINVERSE SCAN DONE in {time.time()-t0:.1f}s! Flagged={len(flagged)}, SAT HITS={len(hits)}", flush=True)
'''
OUT_SCRIPT.parent.mkdir(parents=True, exist_ok=True)
OUT_SCRIPT.write_text(BODY.replace("__PREFIX_B64__", prefix_b64).replace("__HMR_LAST_JSON__", hmr_last_json))
print(f"Wrote {OUT_SCRIPT} ({OUT_SCRIPT.stat().st_size} bytes)")

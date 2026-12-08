#!/usr/bin/env python3
"""
Pack 4-core Kaggle CPU Kernel: Exhaustive Forward Reachability Window Scanner (wlen=2..6 CCX)
across ALL 580 unconditional CCXs in m8015625.kmx [897..10505) across ALL 3,133,452 legal inputs!

Zero local heavy compute: only parses KMX text (<0.5s), compresses prefix [0..10505) + last_use bit map,
and writes artifacts/20261203_fwd_reach/kaggle_fwd_reach_scan/{kernel-metadata.json, fwd_reach_scan.py}.
"""
import base64, gzip, json, re
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
OUT_DIR = ROOT / "artifacts/20261203_fwd_reach/kaggle_fwd_reach_scan"
OUT_DIR.mkdir(parents=True, exist_ok=True)

lines = KMX_PATH.read_text().splitlines()
prefix_lines = lines[:10505]

# Compute exact last_use line (0-based) in FULL 39,473-line KMX for every classical bit b_k!
last_use = {}
bit_re = re.compile(r"\bb(\d+)\b")
for idx, ln in enumerate(lines):
    for m in bit_re.finditer(ln):
        last_use[int(m.group(1))] = idx

prefix_b64 = base64.b64encode(gzip.compress("\n".join(prefix_lines).encode("ascii"))).decode("ascii")
# Only need last_use for bits written by HMR in prefix_lines
hmr_last_use = {}
for idx, ln in enumerate(prefix_lines):
    p = ln.strip().split()
    if p and p[0] == "HMR":
        bid = int(p[2][1:])
        hmr_last_use[bid] = last_use.get(bid, idx)

hmr_last_json = json.dumps(hmr_last_use, separators=(",", ":"))

KERNEL_SRC = r'''#!/usr/bin/env python3
"""
4-Core Kaggle CPU Exhaustive Forward Reachability Window Scanner + CaDiCaL195 SAT Synthesizer
on m8015625.kmx [897..10505) across ALL 3,133,452 legal inputs!

Stage 1 (~2s C99): Exact all-3.13M-input constant-wire map (or_mask, and_mask) at all 580 forward CCXs.
Stage 2 (~6s C99): Exact all-3.13M-input reachable truth tables for EVERY wlen=2..6 CCX window
                   whose non-constant read-before-write inputs satisfy |R_W| <= 11!
Stage 3 (~2s Py):  Exact F_2 nonlinear output rank r_nl = rank(1, R_W, O_W) - rank(1, R_W) on seen_W!
                   Flags EVERY window where r_nl < wlen (strict necessary condition for K <= wlen-1!).
Stage 4 (4-core):  CaDiCaL195 CEGAR SAT synthesis for K = wlen - 1 (value-only -> exact 0-TE HMR cleanup!)
                   on ALL flagged windows!
"""
import base64, gzip, json, multiprocessing as mp, os, struct, subprocess, sys, time
from pathlib import Path

t_global = time.time()
try:
    from pysat.solvers import Solver
except ImportError:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-sat"], capture_output=True, text=True)
    print(f"pip python-sat rc={r.returncode} ({time.time()-t_global:.1f}s)", flush=True)
    from pysat.solvers import Solver

PREFIX_B64 = "__PREFIX_B64__"
HMR_LAST_USE = __HMR_LAST_JSON__
HMR_LAST_USE = {int(k): v for k, v in HMR_LAST_USE.items()}

WORK = Path("/kaggle/working/fwd_reach_work") if Path("/kaggle/working").exists() else Path("/tmp/fwd_reach_work")
WORK.mkdir(parents=True, exist_ok=True)
OUT_JSON = (Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp")) / "fwd_reach_results.json"

prefix_lines = gzip.decompress(base64.b64decode(PREFIX_B64)).decode("ascii").splitlines()
print(f"Loaded prefix: {len(prefix_lines)} lines", flush=True)

# Encode prefix into binary ops.bin matching fast bit-parallel C99 simulator
# op: 0=noop/phase, 1=X, 2=CX, 3=CCX, 4=SWAP, 5=CSWAP, 6=HMR, 7=BIT_INVERT, 8=BIT_CLEAR, 9=PUSH_COND, 10=POP_COND
ops_packed = bytearray()
ccx_pcs = []
for pc, ln in enumerate(prefix_lines):
    s = ln.strip()
    if not s or s.startswith(("REGISTER", "APPEND_TO_REGISTER")):
        ops_packed += struct.pack("<iiiiiiQ", 0, 0, 0, 0, -1, 0, 0)
        continue
    p = s.split()
    op = p[0]
    g = -1
    if op == "PUSH_CONDITION":
        g = int(p[2][1:])
        ops_packed += struct.pack("<iiiiiiQ", 9, 0, 0, 0, g, 0, 0)
        continue
    if op == "POP_CONDITION":
        ops_packed += struct.pack("<iiiiiiQ", 10, 0, 0, 0, -1, 0, 0)
        continue
    if "if" in p:
        g = int(p[-1][1:])
        p = p[:-2]
    if op == "BIT_INVERT":
        ops_packed += struct.pack("<iiiiiiQ", 7, int(p[1][1:]), 0, 0, g, 0, 0)
    elif op == "BIT_CLEAR":
        ops_packed += struct.pack("<iiiiiiQ", 8, int(p[1][1:]), 0, 0, g, 0, 0)
    elif op == "HMR":
        ops_packed += struct.pack("<iiiiiiQ", 6, int(p[1][1:]), int(p[2][1:]), 0, g, 0, 0)
    elif op == "X":
        ops_packed += struct.pack("<iiiiiiQ", 1, int(p[1][1:]), 0, 0, g, 0, 0)
    elif op == "CX":
        ops_packed += struct.pack("<iiiiiiQ", 2, int(p[1][1:]), int(p[2][1:]), 0, g, 0, 0)
    elif op == "CCX":
        if pc >= 897 and g < 0:
            ccx_pcs.append(pc)
        ops_packed += struct.pack("<iiiiiiQ", 3, int(p[1][1:]), int(p[2][1:]), int(p[3][1:]), g, 0, 0)
    elif op == "SWAP":
        ops_packed += struct.pack("<iiiiiiQ", 4, int(p[1][1:]), int(p[2][1:]), 0, g, 0, 0)
    elif op == "CSWAP":
        ops_packed += struct.pack("<iiiiiiQ", 5, int(p[1][1:]), int(p[2][1:]), int(p[3][1:]), g, 0, 0)
    else:
        ops_packed += struct.pack("<iiiiiiQ", 0, 0, 0, 0, g, 0, 0)

ops_path = WORK / "ops.bin"
with open(ops_path, "wb") as f:
    f.write(struct.pack("<i", len(prefix_lines)))
    f.write(ops_packed)
print(f"Wrote ops.bin ({len(prefix_lines)} ops, {len(ccx_pcs)} uncond forward CCXs in [897..10505))", flush=True)

# STAGE 1: C99 exact constant-wire map (or_mask, and_mask) at every CCX pc!
C_PASS1 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct { int32_t op, a0, a1, a2, g, pad; uint64_t val; } Op;
#define NW 1024
#define CHUNK (NW * 64)

static int n_cuts;
static int cuts[1024];
static uint64_t or_m[1024], and_m[1024];

static void sim_chunk(const Op *ops, int nops, uint32_t start_x, int n) {
    static uint64_t q[36][NW], bits[4096][NW], stk[8][NW], mask[NW];
    int nwords = (n + 63) >> 6;
    memset(q, 0, sizeof(q));
    memset(bits, 0, sizeof(bits));
    for (int i = 0; i < n; i++) {
        uint32_t x = start_x + (uint32_t)i;
        int w = i >> 6, b = i & 63;
        uint64_t bit = 1ULL << b;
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
            or_m[ci] |= om;
            and_m[ci] &= am;
            ci++;
        }
        const Op *o = &ops[pc];
        if (o->op == 0) continue;
        if (o->g >= 0) {
            const uint64_t *gb = bits[o->g], *sb = stk[sp];
            for (int w = 0; w < nwords; w++) mask[w] = sb[w] & gb[w];
        } else {
            memcpy(mask, stk[sp], (size_t)nwords * sizeof(uint64_t));
        }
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
    FILE *fc = fopen(argv[2], "r");
    n_cuts = 0;
    while (fscanf(fc, "%d", &cuts[n_cuts]) == 1) {
        or_m[n_cuts] = 0;
        and_m[n_cuts] = (1ULL << 36) - 1ULL;
        n_cuts++;
    }
    fclose(fc);
    uint32_t total_N = 3133452U;
    for (uint32_t start = 1U; start <= total_N; start += CHUNK) {
        int n = (int)(total_N - start + 1U); if (n > CHUNK) n = CHUNK;
        sim_chunk(ops, nops, start, n);
    }
    for (int i = 0; i < n_cuts; i++) printf("%d %llu %llu\n", cuts[i], (unsigned long long)or_m[i], (unsigned long long)and_m[i]);
    free(ops);
    return 0;
}
"""
(WORK / "pass1.c").write_text(C_PASS1)
subprocess.run(["gcc", "-O3", "-march=native", str(WORK / "pass1.c"), "-o", str(WORK / "pass1")], check=True)
(WORK / "cuts1.txt").write_text("\n".join(str(pc) for pc in ccx_pcs) + "\n")
t1 = time.time()
p1_out = subprocess.check_output([str(WORK / "pass1"), str(ops_path), str(WORK / "cuts1.txt")], text=True)
const_info = {}
for ln in p1_out.splitlines():
    pc_s, om_s, am_s = ln.split()
    const_info[int(pc_s)] = (int(om_s), int(am_s))
print(f"Stage 1 done in {time.time()-t1:.2f}s ({len(const_info)} cuts)", flush=True)

# Enumerate candidate windows [a..b) for wlen in 2..6 where non-constant inputs |R_W| <= 11!
def analyze_window_syntax(a, b, om, am):
    reads = set(); written = set(); hmr_ext = []; hmr_int = []; bad = False
    for pc in range(a, b):
        s = prefix_lines[pc].strip()
        if not s or s.startswith(("REGISTER", "APPEND_TO_REGISTER")): continue
        p = s.split()
        op = p[0]
        if "if" in p or op in ("PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT", "BIT_CLEAR"):
            # Allow conditional Z/CZ/NEG if the classical bit is NOT inside our window (only phase!)
            if op in ("Z", "CZ", "NEG"): continue
            if op == "PUSH_CONDITION" or op == "POP_CONDITION": continue
            bad = True; break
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
        elif op == "CSWAP":
            bad = True; break
        elif op == "HMR":
            if ws[0] not in written: reads.add(ws[0])
            written.add(ws[0])
            bid = int(p[2][1:])
            if HMR_LAST_USE.get(bid, pc) >= b: hmr_ext.append((pc, ws[0], bid))
            else: hmr_int.append((pc, ws[0], bid))
    if bad: return None
    # Non-constant inputs at entry pc=a: wire q is constant 0 if ((om>>q)&1)==0, constant 1 if ((am>>q)&1)==1
    const0 = [q for q in range(36) if not ((om >> q) & 1)]
    const1 = [q for q in range(36) if ((am >> q) & 1)]
    const_set = set(const0) | set(const1)
    R_W = sorted(q for q in reads if q not in const_set)
    # Which written wires are NOT cleanly zeroed by an HMR at exit (with no later write)?
    last_op = {}
    for pc in range(a, b):
        s = prefix_lines[pc].strip()
        p = s.split()
        if not p or "if" in p: continue
        op = p[0]
        ws = [int(t[1:]) for t in p[1:] if t.startswith("q")]
        if op in ("X", "HMR"): last_op[ws[0]] = op
        elif op == "CX": last_op[ws[1]] = op
        elif op == "CCX": last_op[ws[2]] = op
        elif op == "SWAP": last_op[ws[0]] = op; last_op[ws[1]] = op
    O_W = sorted(q for q in written if last_op.get(q) != "HMR")
    return R_W, O_W, const0, const1, hmr_ext, hmr_int

cands = []
for wlen in (2, 3, 4, 5, 6):
    for k in range(len(ccx_pcs) - wlen + 1):
        a = ccx_pcs[k]
        # Extend b right up to the next CCX (or end of prefix), so dead carries get HMR'd inside W!
        b = ccx_pcs[k + wlen] if (k + wlen < len(ccx_pcs)) else len(prefix_lines)
        # Also trim trailing pure-Clifford lines that don't touch written wires? Better: stop right after last HMR before next CCX,
        # OR test both tight (just after last HMR touching written wires) and full!
        # Let's include up to the last HMR or CX touching any wire written in [a..ccx_pcs[k+wlen-1]+1] before next CCX!
        # Simpler: scan forward from ccx_pcs[k+wlen-1]+1 while line is Clifford/HMR touching wires already in window,
        # stopping at first next CCX! Actually extending to next CCX might drag in setup CXs for next CCX;
        # so extend ONLY up to the last HMR before next CCX (or +1 if no HMR)!
        last_hmr = ccx_pcs[k + wlen - 1]
        for pc in range(ccx_pcs[k + wlen - 1] + 1, b):
            if prefix_lines[pc].strip().startswith("HMR "):
                last_hmr = pc
        b_use = last_hmr + 1
        # Include immediate CZs right after last_hmr if conditioned on that HMR
        while b_use < b and " if " in prefix_lines[b_use]:
            b_use += 1
        om, am = const_info[a]
        info = analyze_window_syntax(a, b_use, om, am)
        if info is None: continue
        R_W, O_W, c0, c1, h_ext, h_int = info
        if 1 <= len(R_W) <= 11 and len(O_W) >= 1:
            cands.append((wlen, a, b_use, R_W, O_W, c0, c1, len(h_ext), len(h_int)))

print(f"Found {len(cands)} candidate windows (wlen=2..6, |R_W|<=11)", flush=True)

# STAGE 2: Single C99 pass collecting EXACT reachable input bitmask seen_W[2^|R_W|] at every unique entry (a, R_W)!
# Group candidates by unique (a, tuple(R_W)) to minimize C99 work!
unique_cuts = {}
for idx, c in enumerate(cands):
    key = (c[1], tuple(c[3]))
    if key not in unique_cuts:
        unique_cuts[key] = len(unique_cuts)
uc_list = [None] * len(unique_cuts)
for key, uid in unique_cuts.items():
    uc_list[uid] = key
# Sort unique_cuts by pc a!
order = sorted(range(len(uc_list)), key=lambda i: uc_list[i][0])
remap = {old: new for new, old in enumerate(order)}
uc_sorted = [uc_list[old] for old in order]
print(f"Unique (entry_pc, R_W) probes to extract in C99: {len(uc_sorted)}", flush=True)

# Write probe spec file
probe_txt = WORK / "probes.txt"
with open(probe_txt, "w") as f:
    f.write(f"{len(uc_sorted)}\n")
    for pc, rw in uc_sorted:
        f.write(f"{pc} {len(rw)} " + " ".join(str(q) for q in rw) + "\n")

C_PASS2 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct { int32_t op, a0, a1, a2, g, pad; uint64_t val; } Op;
#define NW 1024
#define CHUNK (NW * 64)

typedef struct {
    int pc;
    int nw;
    int wires[12];
    uint64_t seen[32]; // up to 2^11 = 2048 bits = 32 uint64_t!
} Probe;

static int n_probes;
static Probe *probes;

static void sim_chunk(const Op *ops, int nops, uint32_t start_x, int n) {
    static uint64_t q[36][NW], bits[4096][NW], stk[8][NW], mask[NW];
    int nwords = (n + 63) >> 6;
    memset(q, 0, sizeof(q));
    memset(bits, 0, sizeof(bits));
    for (int i = 0; i < n; i++) {
        uint32_t x = start_x + (uint32_t)i;
        int w = i >> 6, b = i & 63;
        uint64_t bit = 1ULL << b;
        for (int k = 0; k < 22; k++) if ((x >> k) & 1U) q[k][w] |= bit;
    }
    int sp = 0;
    for (int w = 0; w < nwords; w++) stk[0][w] = ~0ULL;
    if (n & 63) stk[0][nwords - 1] = (1ULL << (n & 63)) - 1ULL;
    int pi = 0;
    for (int pc = 0; pc < nops && pi < n_probes; pc++) {
        while (pi < n_probes && pc == probes[pi].pc) {
            Probe *pr = &probes[pi];
            int nw = pr->nw;
            for (int w = 0; w < nwords; w++) {
                uint64_t valid = stk[0][w];
                if (!valid) continue;
                int nb = (w == nwords - 1 && (n & 63)) ? (n & 63) : 64;
                uint64_t wv[12];
                for (int k = 0; k < nw; k++) wv[k] = q[pr->wires[k]][w];
                for (int b = 0; b < nb; b++) {
                    int m = 0;
                    for (int k = 0; k < nw; k++) m |= (int)(((wv[k] >> b) & 1ULL) << k);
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
        } else {
            memcpy(mask, stk[sp], (size_t)nwords * sizeof(uint64_t));
        }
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
    FILE *fp = fopen(argv[2], "r");
    if (fscanf(fp, "%d", &n_probes) != 1) return 3;
    probes = calloc((size_t)n_probes, sizeof(Probe));
    for (int i = 0; i < n_probes; i++) {
        if (fscanf(fp, "%d %d", &probes[i].pc, &probes[i].nw) != 2) return 4;
        for (int k = 0; k < probes[i].nw; k++) if (fscanf(fp, "%d", &probes[i].wires[k]) != 1) return 5;
    }
    fclose(fp);
    uint32_t total_N = 3133452U;
    for (uint32_t start = 1U; start <= total_N; start += CHUNK) {
        int n = (int)(total_N - start + 1U); if (n > CHUNK) n = CHUNK;
        sim_chunk(ops, nops, start, n);
    }
    FILE *fo = fopen(argv[3], "wb");
    for (int i = 0; i < n_probes; i++) fwrite(probes[i].seen, sizeof(uint64_t), 32, fo);
    fclose(fo);
    free(probes); free(ops);
    return 0;
}
"""
(WORK / "pass2.c").write_text(C_PASS2)
subprocess.run(["gcc", "-O3", "-march=native", str(WORK / "pass2.c"), "-o", str(WORK / "pass2")], check=True)
t2 = time.time()
seen_bin = WORK / "seen.bin"
subprocess.run([str(WORK / "pass2"), str(ops_path), str(probe_txt), str(seen_bin)], check=True)
raw_seen = seen_bin.read_bytes()
probe_rows = []
for i, (pc, rw) in enumerate(uc_sorted):
    words = struct.unpack_from("<32Q", raw_seen, i * 256)
    rows = []
    for m in range(1 << len(rw)):
        if (words[m >> 6] >> (m & 63)) & 1:
            rows.append(m)
    probe_rows.append(rows)
print(f"Stage 2 done in {time.time()-t2:.2f}s!", flush=True)

# STAGE 3: Exact F_2 nonlinear output rank r_nl for EVERY candidate window!
def rank_f2(cols):
    piv = {}
    for v in cols:
        while v:
            k = v.bit_length()
            if k not in piv: piv[k] = v; break
            v ^= piv[k]
    return len(piv)

def sim_window_packed(a, b, R_W, O_W, c1_set, rows):
    M = len(rows)
    ones = (1 << M) - 1
    q = [0] * 36
    for w in c1_set: q[w] = ones
    for idx, w in enumerate(R_W):
        col = 0
        for r, m in enumerate(rows):
            if (m >> idx) & 1: col |= (1 << r)
        q[w] = col
    in_cols = [q[w] for w in R_W]
    for pc in range(a, b):
        s = prefix_lines[pc].strip()
        p = s.split()
        if not p or "if" in p or p[0] in ("REGISTER","APPEND_TO_REGISTER","PUSH_CONDITION","POP_CONDITION","BIT_INVERT","BIT_CLEAR","Z","CZ","CCZ","NEG","Z_POW"):
            continue
        op = p[0]
        ws = [int(t[1:]) for t in p[1:] if t.startswith("q")]
        if op == "X": q[ws[0]] ^= ones
        elif op == "CX": q[ws[1]] ^= q[ws[0]]
        elif op == "CCX": q[ws[2]] ^= q[ws[0]] & q[ws[1]]
        elif op == "SWAP": q[ws[0]], q[ws[1]] = q[ws[1]], q[ws[0]]
        elif op == "HMR": q[ws[0]] = 0
    out_cols = [q[w] for w in O_W]
    return ones, in_cols, out_cols

flagged = []
for idx, (wlen, a, b, R_W, O_W, c0, c1, n_hext, n_hint) in enumerate(cands):
    uid = remap[unique_cuts[(a, tuple(R_W))]]
    rows = probe_rows[uid]
    ones, in_cols, out_cols = sim_window_packed(a, b, R_W, O_W, set(c1), rows)
    r_in = rank_f2([ones] + in_cols)
    r_joint = rank_f2([ones] + in_cols + out_cols)
    r_nl = r_joint - r_in
    if r_nl < wlen:
        flagged.append({
            "wlen": wlen, "a": a, "b": b, "R_W": R_W, "O_W": O_W, "n_c0": len(c0),
            "n_reach": len(rows), "n_full": 1 << len(R_W),
            "r_in": r_in, "r_nl": r_nl, "gap": wlen - r_nl,
            "n_hext": n_hext, "n_hint": n_hint,
            "rows": rows, "in_cols": in_cols, "out_cols": out_cols,
        })

# Deduplicate overlapping windows with identical (a, b) and sort by best opportunity!
flagged.sort(key=lambda d: (-d["gap"], d["wlen"], d["n_hext"], d["n_reach"], d["a"]))
print(f"\n=== STAGE 3 COMPLETE: {len(flagged)} WINDOWS HAVE r_nl < wlen (POTENTIAL REDUCTIONS!!) ===", flush=True)
for d in flagged[:40]:
    print(f"  wlen={d['wlen']} [{d['a']:5d}..{d['b']:5d}) |R|={len(d['R_W']):2d} reach={d['n_reach']:4d}/{d['n_full']:4d} |O|={len(d['O_W'])} r_nl={d['r_nl']} (GAP={d['gap']}) hext={d['n_hext']} c0={d['n_c0']}", flush=True)

# STAGE 4: Parallel 4-core CaDiCaL195 CEGAR check on flagged windows (testing K = wlen - 1)!
def solve_window_task(task_item):
    d, timeout_s = task_item
    t0 = time.time()
    K = d["wlen"] - 1
    M = d["n_reach"]
    n = len(d["R_W"])
    rows = d["rows"]
    # Only keep outputs NOT already in span(1, in_cols)!!
    ones = (1 << M) - 1
    base_piv = {}
    for v in [ones] + d["in_cols"]:
        t = v
        while t:
            k = t.bit_length()
            if k not in base_piv: base_piv[k] = t; break
            t ^= base_piv[k]
    nl_outs = []
    for oi, col in enumerate(d["out_cols"]):
        t = col
        for k in sorted(base_piv, reverse=True):
            if (t >> (k - 1)) & 1: t ^= base_piv[k]
        if t != 0:
            nl_outs.append((d["O_W"][oi], col))
    nt = len(nl_outs)
    if nt == 0:
        return {**{k: d[k] for k in ("wlen","a","b","R_W","O_W","n_reach","n_full","r_nl","gap","n_hext")},
                "status": "SAT_ZERO_CCX", "K": 0, "dt": 0.0, "sol": "ALL OUTPUTS PURELY AFFINE!!"}

    def _run_sat(q_out):
        vid = [0]
        def nv(): vid[0] += 1; return vid[0]
        s = Solver(name="cadical195")
        def add_and(a, b, o):
            s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([-a, -b, o])
        def add_xor(lits, rhs=0):
            if not lits:
                if rhs: s.add_clause([])
                return
            if len(lits) == 1:
                s.add_clause([lits[0] if rhs else -lits[0]]); return
            cur = lits[0]
            for nxt in lits[1:-1]:
                aux = nv()
                s.add_clause([-cur, -nxt, -aux]); s.add_clause([-cur, nxt, aux])
                s.add_clause([cur, -nxt, aux]); s.add_clause([cur, nxt, -aux])
                cur = aux
            last = lits[-1]
            if rhs == 0: s.add_clause([-cur, last]); s.add_clause([cur, -last])
            else: s.add_clause([cur, last]); s.add_clause([-cur, -last])

        ac = [nv() for _ in range(K)]; bc = [nv() for _ in range(K)]
        ax = [[nv() for _ in range(n)] for _ in range(K)]
        bx = [[nv() for _ in range(n)] for _ in range(K)]
        ag = [[nv() for _ in range(t)] for t in range(K)]
        bg = [[nv() for _ in range(t)] for t in range(K)]
        oc = [nv() for _ in range(nt)]
        ox = [[nv() for _ in range(n)] for _ in range(nt)]
        og = [[nv() for _ in range(K)] for _ in range(nt)]

        added = set()
        def enc(r):
            if r in added: return
            added.add(r)
            m = rows[r]
            gv = []
            for t in range(K):
                Lv, Rv, g = nv(), nv(), nv()
                lt = [ac[t]] + [ax[t][i] for i in range(n) if (m >> i) & 1]
                rt = [bc[t]] + [bx[t][i] for i in range(n) if (m >> i) & 1]
                for j in range(t):
                    p1 = nv(); add_and(ag[t][j], gv[j], p1); lt.append(p1)
                    p2 = nv(); add_and(bg[t][j], gv[j], p2); rt.append(p2)
                add_xor(lt + [Lv], 0); add_xor(rt + [Rv], 0); add_and(Lv, Rv, g)
                gv.append(g)
            for oi in range(nt):
                yt = [oc[oi]] + [ox[oi][i] for i in range(n) if (m >> i) & 1]
                for j in range(K):
                    po = nv(); add_and(og[oi][j], gv[j], po); yt.append(po)
                add_xor(yt, (nl_outs[oi][1] >> r) & 1)

        step = max(1, M // 48)
        for r in range(0, M, step): enc(r)
        while True:
            if not s.solve():
                s.delete(); q_out.put(("UNSAT", None)); return
            mod = set(s.get_model())
            bad = []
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
                lines_sol = []
                in_nm = [f"q{q}" for q in d["R_W"]]
                for t in range(K):
                    L = (["1"] if ac[t] in mod else []) + [in_nm[i] for i in range(n) if ax[t][i] in mod] + [f"g{j}" for j in range(t) if ag[t][j] in mod]
                    R = (["1"] if bc[t] in mod else []) + [in_nm[i] for i in range(n) if bx[t][i] in mod] + [f"g{j}" for j in range(t) if bg[t][j] in mod]
                    lines_sol.append(f"g{t} = ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
                for oi in range(nt):
                    O = (["1"] if oc[oi] in mod else []) + [in_nm[i] for i in range(n) if ox[oi][i] in mod] + [f"g{j}" for j in range(K) if og[oi][j] in mod]
                    lines_sol.append(f"out_q{nl_outs[oi][0]} = {' ^ '.join(O) or '0'}")
                s.delete(); q_out.put(("SAT", "\n".join(lines_sol))); return
            for r in bad[:10]: enc(r)

    q = mp.Queue()
    p = mp.Process(target=_run_sat, args=(q,))
    p.start(); p.join(timeout_s)
    dt = time.time() - t0
    meta = {k: d[k] for k in ("wlen","a","b","R_W","O_W","n_reach","n_full","r_nl","gap","n_hext","n_c0")}
    if p.is_alive():
        p.terminate(); p.join()
        return {**meta, "status": "TOUT", "K": K, "dt": round(dt, 2), "sol": None}
    st, sol = q.get()
    return {**meta, "status": st, "K": K, "dt": round(dt, 2), "sol": sol}

# Solve top 200 flagged windows in parallel across 4 workers (45s timeout each -> max ~40 min)!
# Note: use ThreadPoolExecutor since each solve spawns its own multiprocessing.Process for clean timeout!
from concurrent.futures import ThreadPoolExecutor, as_completed
to_solve = flagged[:240]
results = []
hits = []
print(f"\n=== STAGE 4: LAUNCHING 4-CORE PARALLEL SAT ON {len(to_solve)} FLAGGED WINDOWS ===", flush=True)
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(solve_window_task, (d, 45 if d["wlen"] <= 3 else 75)) for d in to_solve]
    for fut in as_completed(futs):
        r = fut.result()
        results.append(r)
        if r["status"].startswith("SAT"):
            hits.append(r)
            print(f"  [*** HIT!! ***] wlen={r['wlen']}->{r['K']} [{r['a']}..{r['b']}) |R|={len(r['R_W'])} reach={r['n_reach']}/{r['n_full']} hext={r['n_hext']} ({r['dt']}s)\n    " + r["sol"].replace("\n", "\n    "), flush=True)
        elif len(results) % 20 == 0 or r["status"] == "TOUT":
            print(f"  [prog {len(results)}/{len(to_solve)}] {r['status']} wlen={r['wlen']} [{r['a']}..{r['b']}) r_nl={r['r_nl']} ({r['dt']}s) | hits={len(hits)}", flush=True)
        if len(results) % 25 == 0:
            OUT_JSON.write_text(json.dumps({"total_flagged": len(flagged), "done": len(results), "hits": hits, "results": results}, indent=2))

OUT_JSON.write_text(json.dumps({"total_flagged": len(flagged), "done": len(results), "hits": hits, "results": results}, indent=2))
print(f"\nALL DONE in {time.time()-t_global:.1f}s! Flagged={len(flagged)}, Checked={len(results)}, SAT HITS={len(hits)}", flush=True)
'''

KERNEL_SRC = KERNEL_SRC.replace("__PREFIX_B64__", prefix_b64).replace("__HMR_LAST_JSON__", hmr_last_json)
(OUT_DIR / "fwd_reach_scan.py").write_text(KERNEL_SRC)
meta = {
    "id": "ccjjllt/qcc-inv-fwd-reach-scan-20261203",
    "title": "qcc-inv-fwd-reach-scan-20261203",
    "code_file": "fwd_reach_scan.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": []
}
(OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print(f"Packed Kaggle kernel in {OUT_DIR} ({(OUT_DIR / 'fwd_reach_scan.py').stat().st_size} bytes)")

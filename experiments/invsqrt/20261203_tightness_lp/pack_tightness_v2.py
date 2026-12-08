#!/usr/bin/env python3
"""Pack and self-check Kaggle CPU kernel:
   ccjjllt/qcc-inv-tightness-v2-20261203

Runs full 3,133,452-input x 8-transcript 8-bit truth-table tightness scan on
invsqrt_joint_m8015625.kmx (d8c12135, 39,473 lines):
  - Tracks exact seen3 (8-bit truth table of (a0, a1, a2)) & ever_active for EVERY op
  - Detects:
      * CCX where a0&a1==0 (dead!), or a0&a1 == affine(a0,a1) (Clifford X/CX!), or constant
      * CCZ where a0&a1&a2==0 (dead!), or reduces to CZ / linear Z/CZ (Clifford!)
      * CSWAP where a0&(a1^a2)==0 (dead!), or reduces to unconditional SWAP (Clifford!)
      * CZ / CX / Z / X / Z_POW / HMR constant or degenerate controls
  - Stores temporary binaries in /tmp/work_tight2 so /kaggle/working only has small JSON.
"""
import base64
import gzip
import hashlib
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
KDIR = ROOT / "artifacts/20261203_tightness_lp/kaggle_tightness_v2"
ODIR = ROOT / "artifacts/20261203_tightness_lp/kaggle_tightness_v2_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

kmx_bytes = KMX_PATH.read_bytes()
kmx_sha = hashlib.sha256(kmx_bytes).hexdigest()
kmx_b64 = base64.b64encode(gzip.compress(kmx_bytes, 9)).decode("ascii")

KERNEL_SCRIPT = r'''#!/usr/bin/env python3
"""Full 3.13M x 8-transcript truth-table tightness audit on d8c12135."""
import base64
import gzip
import hashlib
import json
import math
import struct
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

KMX_B64 = "__KMX_B64__"
KMX_SHA = "__KMX_SHA__"
MAX_X = 3_133_452
U64 = 1 << 64
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

C_AUDIT = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int32_t op;    /* 0=noop,1=X,2=CX,3=CCX,4=SWAP,5=CSWAP,6=HMR,7=BI,8=BS0,9=PUSH,10=POP,11=Z,12=CZ,13=CCZ,14=NEG,15=ZPOW */
    int32_t a0, a1, a2;
    int32_t g, pad;
    uint64_t val;
} Op;

typedef struct {
    uint8_t ever_active;
    uint8_t seen3; /* bit (4*v0 + 2*v1 + v2) observed when active */
} TightStat;

#define NW 1024
#define CHUNK (NW * 64)

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void sim_chunk(
    const Op *ops, int nops,
    uint32_t start_x, int n,
    int tr_mode, uint64_t seed_base,
    TightStat *stats
) {
    static uint64_t q[36][NW];
    static uint64_t bits[4096][NW];
    static uint64_t stk[16][NW];
    static uint64_t mask[NW];

    int nwords = (n + 63) >> 6;
    memset(q, 0, sizeof(q));
    memset(bits, 0, sizeof(bits));

    for (int i = 0; i < n; i++) {
        uint32_t x = start_x + (uint32_t)i;
        int w = i >> 6, b = i & 63;
        uint64_t bit = 1ULL << b;
        for (int k = 0; k < 22; k++) {
            if ((x >> k) & 1U) q[k][w] |= bit;
        }
    }

    int sp = 0;
    for (int w = 0; w < nwords; w++) stk[0][w] = ~0ULL;
    if (n & 63) stk[0][nwords - 1] = (1ULL << (n & 63)) - 1ULL;
    uint64_t rng = seed_base ^ ((uint64_t)start_x * 0x9e3779b97f4a7c15ULL);

    for (int pc = 0; pc < nops; pc++) {
        const Op *o = &ops[pc];
        int op = o->op;
        if (op == 0) continue;
        if (o->g >= 0) {
            const uint64_t *gb = bits[o->g];
            const uint64_t *sb = stk[sp];
            for (int w = 0; w < nwords; w++) mask[w] = sb[w] & gb[w];
        } else {
            memcpy(mask, stk[sp], (size_t)nwords * sizeof(uint64_t));
        }

        if (op != 9 && op != 10 && op != 7 && op != 8 && op != 14) {
            TightStat *st = &stats[pc];
            uint64_t any_m = 0;
            for (int w = 0; w < nwords; w++) any_m |= mask[w];
            if (any_m) {
                st->ever_active = 1;
                const uint64_t *p0 = q[o->a0];
                int n_args = 1;
                if (op == 2 || op == 4 || op == 12) n_args = 2;
                else if (op == 3 || op == 5 || op == 13) n_args = 3;

                if (n_args == 1) {
                    uint64_t s0 = 0, s1 = 0;
                    for (int w = 0; w < nwords; w++) {
                        s0 |= (mask[w] & ~p0[w]);
                        s1 |= (mask[w] & p0[w]);
                    }
                    if (s0) st->seen3 |= (1U << 0);
                    if (s1) st->seen3 |= (1U << 4);
                } else if (n_args == 2) {
                    const uint64_t *p1 = q[o->a1];
                    uint64_t b00 = 0, b01 = 0, b10 = 0, b11 = 0;
                    for (int w = 0; w < nwords; w++) {
                        uint64_t m = mask[w], v0 = p0[w], v1 = p1[w];
                        b00 |= m & ~v0 & ~v1;
                        b01 |= m & ~v0 &  v1;
                        b10 |= m &  v0 & ~v1;
                        b11 |= m &  v0 &  v1;
                    }
                    if (b00) st->seen3 |= (1U << 0);
                    if (b01) st->seen3 |= (1U << 2);
                    if (b10) st->seen3 |= (1U << 4);
                    if (b11) st->seen3 |= (1U << 6);
                } else {
                    const uint64_t *p1 = q[o->a1];
                    const uint64_t *p2 = q[o->a2];
                    uint64_t b[8] = {0};
                    for (int w = 0; w < nwords; w++) {
                        uint64_t m = mask[w], v0 = p0[w], v1 = p1[w], v2 = p2[w];
                        uint64_t nv0 = ~v0, nv1 = ~v1, nv2 = ~v2;
                        b[0] |= m & nv0 & nv1 & nv2;
                        b[1] |= m & nv0 & nv1 &  v2;
                        b[2] |= m & nv0 &  v1 & nv2;
                        b[3] |= m & nv0 &  v1 &  v2;
                        b[4] |= m &  v0 & nv1 & nv2;
                        b[5] |= m &  v0 & nv1 &  v2;
                        b[6] |= m &  v0 &  v1 & nv2;
                        b[7] |= m &  v0 &  v1 &  v2;
                    }
                    for (int k = 0; k < 8; k++) if (b[k]) st->seen3 |= (uint8_t)(1U << k);
                }
            }
        } else if (op == 14) {
            uint64_t any_m = 0;
            for (int w = 0; w < nwords; w++) any_m |= mask[w];
            if (any_m) stats[pc].ever_active = 1;
        }

        switch (op) {
            case 9:
                sp++;
                if (sp >= 16) { fprintf(stderr, "sp overflow: %d\n", sp); exit(4); }
                memcpy(stk[sp], mask, (size_t)nwords * sizeof(uint64_t));
                break;
            case 10:
                if (sp <= 0) { fprintf(stderr, "sp underflow\n"); exit(5); }
                sp--;
                break;
            case 7: {
                uint64_t *d = bits[o->a0];
                for (int w = 0; w < nwords; w++) d[w] ^= mask[w];
                break;
            }
            case 8: {
                uint64_t *d = bits[o->a0];
                for (int w = 0; w < nwords; w++) d[w] &= ~mask[w];
                break;
            }
            case 6: {
                uint64_t *qw = q[o->a0];
                uint64_t *bw = bits[o->a1];
                for (int w = 0; w < nwords; w++) {
                    uint64_t m = mask[w];
                    uint64_t coin = 0;
                    if (tr_mode == 1) coin = ~0ULL;
                    else if (tr_mode >= 2) coin = splitmix64(&rng);
                    bw[w] = (bw[w] & ~m) | (m & coin);
                    qw[w] &= ~m;
                }
                break;
            }
            case 1: {
                uint64_t *d = q[o->a0];
                for (int w = 0; w < nwords; w++) d[w] ^= mask[w];
                break;
            }
            case 2: {
                const uint64_t *c0 = q[o->a0];
                uint64_t *d = q[o->a1];
                for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & mask[w];
                break;
            }
            case 3: {
                const uint64_t *c0 = q[o->a0], *c1 = q[o->a1];
                uint64_t *d = q[o->a2];
                for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & c1[w] & mask[w];
                break;
            }
            case 4: {
                uint64_t *u = q[o->a0], *v = q[o->a1];
                for (int w = 0; w < nwords; w++) {
                    uint64_t d = (u[w] ^ v[w]) & mask[w];
                    u[w] ^= d; v[w] ^= d;
                }
                break;
            }
            case 5: {
                const uint64_t *c0 = q[o->a0];
                uint64_t *u = q[o->a1], *v = q[o->a2];
                for (int w = 0; w < nwords; w++) {
                    uint64_t d = (u[w] ^ v[w]) & c0[w] & mask[w];
                    u[w] ^= d; v[w] ^= d;
                }
                break;
            }
            default: break;
        }
    }
}

int main(int argc, char **argv) {
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0;
    if (fread(&nops, 4, 1, fi) != 1) return 1;
    Op *ops = malloc((size_t)nops * sizeof(Op));
    if (fread(ops, sizeof(Op), (size_t)nops, fi) != (size_t)nops) return 2;
    fclose(fi);

    uint32_t total_N = (uint32_t)strtoul(argv[2], NULL, 10);
    int n_rand = atoi(argv[3]);
    TightStat *stats = calloc((size_t)nops, sizeof(TightStat));
    if (!stats) return 3;

    for (int t = 0; t <= 1 + n_rand; t++) {
        int mode = (t == 0) ? 0 : ((t == 1) ? 1 : 2);
        uint64_t sb = (t <= 1) ? 0ULL : (0x123456789ABCDEF0ULL + (uint64_t)t * 1000003ULL);
        for (uint32_t start = 1; start <= total_N; start += CHUNK) {
            int n = (int)(total_N - start + 1U);
            if (n > CHUNK) n = CHUNK;
            sim_chunk(ops, nops, start, n, mode, sb, stats);
        }
    }

    FILE *fs = fopen(argv[4], "wb");
    fwrite(stats, sizeof(TightStat), (size_t)nops, fs);
    fclose(fs);
    free(ops);
    free(stats);
    return 0;
}
"""


def parse_ops(lines):
    op_map = {
        "X": 1, "CX": 2, "CCX": 3, "SWAP": 4, "CSWAP": 5,
        "HMR": 6, "BIT_INVERT": 7, "BIT_STORE0": 8,
        "PUSH_CONDITION": 9, "POP_CONDITION": 10,
        "Z": 11, "CZ": 12, "CCZ": 13, "NEG": 14, "Z_POW": 15,
    }
    ops = []
    for line in lines:
        tok = line.split()
        if not tok:
            ops.append((0, 0, 0, 0, -1, 0))
            continue
        op = tok[0]
        g = -1
        if len(tok) > 2 and tok[-2] == "if":
            g = int(tok[-1][1:])
            tok = tok[:-2]
        if op == "Z_POW":
            ops.append((15, int(tok[1][1:]), 0, 0, g, 0))
        elif op in op_map:
            code = op_map[op]
            args = [0, 0, 0]
            for idx, t in enumerate(tok[1:4]):
                args[idx] = int(t[1:])
            ops.append((code, args[0], args[1], args[2], g, 0))
        else:
            ops.append((0, 0, 0, 0, -1, 0))
    return ops


def analyze_gate(op, seen3):
    pts2 = [i for i in range(4) if ((seen3 >> (2 * i)) & 1) or ((seen3 >> (2 * i + 1)) & 1)]
    pts3 = [i for i in range(8) if (seen3 >> i) & 1]
    notes = []

    if op in ("Z", "X", "HMR", "Z_POW"):
        has0 = bool(seen3 & 1)
        has1 = bool(seen3 & 16)
        if not has1:
            notes.append("a0_ALWAYS_0")
        elif not has0:
            notes.append("a0_ALWAYS_1")
    elif op in ("CX", "CZ", "SWAP"):
        # pts2: 00=0, 01=1, 10=2, 11=3
        if all((i >> 1) == 0 for i in pts2): notes.append("a0_ALWAYS_0")
        elif all((i >> 1) == 1 for i in pts2): notes.append("a0_ALWAYS_1")
        if all((i & 1) == 0 for i in pts2): notes.append("a1_ALWAYS_0")
        elif all((i & 1) == 1 for i in pts2): notes.append("a1_ALWAYS_1")
        if all(((i >> 1) ^ (i & 1)) == 0 for i in pts2): notes.append("a0_EQ_a1")
        elif all(((i >> 1) ^ (i & 1)) == 1 for i in pts2): notes.append("a0_NEQ_a1")
        if op == "CZ" and 3 not in pts2:
            notes.append("CZ_NEVER_FIRES")
    elif op == "CCX":
        # flip = v0 & v1, check all 8 affine fns c ^ u0*v0 ^ u1*v1 on observed pts2
        matches = []
        for c in (0, 1):
            for u0 in (0, 1):
                for u1 in (0, 1):
                    if all((((i >> 1) & (i & 1)) == (c ^ (u0 & (i >> 1)) ^ (u1 & (i & 1)))) for i in pts2):
                        terms = []
                        if c: terms.append("1")
                        if u0: terms.append("a0")
                        if u1: terms.append("a1")
                        matches.append("^".join(terms) if terms else "0")
        if matches:
            notes.append("CCX_CLIFFORD:" + "|".join(matches))
    elif op == "CSWAP":
        # swaps iff v0==1 and (v1 != v2)
        if all(not ((i >> 2) == 1 and (((i >> 1) & 1) != (i & 1))) for i in pts3):
            notes.append("CSWAP_NEVER_SWAPS")
        elif all((((i >> 1) & 1) == (i & 1)) or ((i >> 2) == 1) for i in pts3):
            notes.append("CSWAP_UNCOND_SWAP")
        # check if v0 & (v1^v2) == affine(v1^v2) on observed pts3 -> Clifford/SWAP
    elif op == "CCZ":
        # check if v0*v1*v2 == any degree<=2 polynomial on pts3
        if all(((i >> 2) & ((i >> 1) & 1) & (i & 1)) == 0 for i in pts3):
            notes.append("CCZ_NEVER_FIRES")
        else:
            # test all 128 degree<=2 Boolean fns in (v0,v1,v2): c ^ u0*v0 ^ u1*v1 ^ u2*v2 ^ q01*v0v1 ^ q02*v0v2 ^ q12*v1v2
            best = None
            for mask in range(128):
                ok = True
                for i in pts3:
                    v0, v1, v2 = (i >> 2) & 1, (i >> 1) & 1, i & 1
                    lhs = v0 & v1 & v2
                    rhs = ((mask >> 0) & 1) ^ (((mask >> 1) & 1) & v0) ^ (((mask >> 2) & 1) & v1) ^ (((mask >> 3) & 1) & v2) ^ (((mask >> 4) & 1) & v0 & v1) ^ (((mask >> 5) & 1) & v0 & v2) ^ (((mask >> 6) & 1) & v1 & v2)
                    if lhs != rhs:
                        ok = False
                        break
                if ok:
                    best = mask
                    break
            if best is not None:
                notes.append(f"CCZ_DEG2_MASK:{best}")
    return notes


def main():
    t0 = time.time()
    raw = gzip.decompress(base64.b64decode(KMX_B64))
    assert hashlib.sha256(raw).hexdigest() == KMX_SHA
    lines = raw.decode("ascii").splitlines()
    ops = parse_ops(lines)
    if "--self-check" in sys.argv:
        print(f"SELF-CHECK OK: lines={len(lines)}, sha={KMX_SHA[:12]}")
        return

    work = Path("/tmp/work_tight2")
    work.mkdir(parents=True, exist_ok=True)
    c_src = work / "audit2.c"
    exe = work / "audit2"
    c_src.write_text(C_AUDIT)
    subprocess.run(["gcc", "-O3", "-march=native", str(c_src), "-o", str(exe)], check=True)

    ops_bin = work / "ops.bin"
    with ops_bin.open("wb") as f:
        f.write(struct.pack("<i", len(ops)))
        for o in ops:
            f.write(struct.pack("<5i4xQ", *o))

    s_bin = work / "stats.bin"
    subprocess.run([str(exe), str(ops_bin), str(MAX_X), "6", str(s_bin)], check=True)
    print(f"Simulated 8 x 3,133,452 full-circuit shots in {time.time()-t0:.2f}s!", flush=True)

    stat_dt = np.dtype([("ever_active", np.uint8), ("seen3", np.uint8)])
    stats = np.fromfile(s_bin, dtype=stat_dt)

    tof_hits = []
    other_hits = []
    for pc, line in enumerate(lines):
        toks = line.split()
        if not toks:
            continue
        op = toks[0]
        if op in ("APPEND_TO_REGISTER", "REGISTER", "PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT", "BIT_STORE0"):
            continue
        ever = int(stats[pc]["ever_active"])
        seen3 = int(stats[pc]["seen3"])
        notes = []
        if not ever:
            notes.append("NEVER_ACTIVE")
        elif op == "NEG":
            pass
        else:
            notes = analyze_gate(op, seen3)
        if notes:
            rec = {"pc": pc, "line": line, "op": op, "seen3": seen3, "notes": notes}
            if op in ("CCX", "CSWAP", "CCZ"):
                tof_hits.append(rec)
            else:
                other_hits.append(rec)

    print(f"Toffoli-like reducible/dead hits: {len(tof_hits)}", flush=True)
    for r in tof_hits[:100]:
        print(f"  [TOF] L{r['pc']+1}: {r['line']} seen3=0x{r['seen3']:02x} -> {r['notes']}", flush=True)
    non_hmr_other = [r for r in other_hits if r["op"] != "HMR"]
    print(f"Other non-HMR hits: {len(non_hmr_other)}", flush=True)
    for r in non_hmr_other[:100]:
        print(f"  [OTH] L{r['pc']+1}: {r['line']} seen3=0x{r['seen3']:02x} -> {r['notes']}", flush=True)

    out_json = {
        "kmx_sha": KMX_SHA,
        "tof_hits": tof_hits,
        "non_hmr_other_count": len(non_hmr_other),
        "non_hmr_other_hits": non_hmr_other[:500],
        "hmr_non_zero_or_never": [r for r in other_hits if r["op"] == "HMR" and r["notes"] != ["a0_ALWAYS_0"]],
    }
    (OUT / "tightness_v2_report.json").write_text(json.dumps(out_json, indent=2))
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
'''

script_text = KERNEL_SCRIPT.replace("__KMX_B64__", kmx_b64).replace("__KMX_SHA__", kmx_sha)
script_path = KDIR / "run_tightness_v2.py"
script_path.write_text(script_text)

meta = {
    "id": "ccjjllt/qcc-inv-tightness-v2-20261203",
    "title": "qcc-inv-tightness-v2-20261203",
    "code_file": "run_tightness_v2.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "competition_sources": [],
    "dataset_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}
(KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(f"Packed {script_path} ({len(script_text)} bytes)")
subprocess.run([sys.executable, str(script_path), "--self-check"], check=True)

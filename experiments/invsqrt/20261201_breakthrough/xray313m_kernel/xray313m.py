#!/usr/bin/env python3
"""xray313m -- exhaustive 3,133,452-input X-ray of `invsqrt_joint_m428125.kmx` on Kaggle CPU.

One bit-parallel C pass (uint64_t q[36], 64 inputs per word) drives all three parts:

PART 1  Global degenerate-Toffoli scan over EVERY unconditional CCX (1212) and
        CSWAP (54) in [0..35557]:
          CCX a b t   -> is a&b always 0 / 1 / a / b / ~a / ~b / a^b / ~(a^b)?
          CSWAP c a b -> is c always 0 / 1, or a==b / a==~b?
        plus a 2-stage GF(2) affine-collapse check for EVERY unconditional CCX in
        [0..12043]: stage 1 solves a&b == affine(1, q0..q35) on 128 diverse inputs,
        stage 2 re-verifies every candidate on ALL 3,133,452 inputs in C.

PART 2  Exact reachable input-pattern care sets + exact output truth tables for
        Q1..Q4, FwdDiv1_5900/6115/6187, blk6 (+ its derived q18 companion), the
        selectors blk56_sel / ccz_b522 / ccz_b534, and every auto-detected
        FwdDiv1 stage in [2726..3864] and [5176..5580] whose active input
        support is <= 10 wires.

PART 3  CaDiCaL195 exact care-set MC SAT (Q4 k=3; Q1/Q2/Q3 k=2; FwdDiv1_6187 k=2)
        and longer-timeout 2-ancilla register-machine SAT on the four unresolved
        acc0_R1 schedules (DinNQ_1rrr, DinNQ_1rar, DinNQ_x1rr, PhC_1rrrr).

Deterministic basis-simulator convention (no phase tracking):
  * a conditional op is SKIPPED (equivalently b_all = 0; the .kmx has no negated
    conditions, so every PUSH_CONDITION block is inactive),
  * every unconditional HMR resets its wire to 0,
  * Z / CZ / CCZ / Z_POW / NEG / BIT_INVERT / BIT_STORE0 do not move
    computational-basis values and are ignored,
  * q0..q21 = bits 0..21 of x, q22..q35 = 0 at entry, x = 1..3,133,452.
  Scope of that reduction (recorded research claim, not re-proved here): exact for
  all computational-basis wire values in [0..12043] and for every unconditional
  wire trajectory in [0..35557].  Every Part-2 window reports M_ambig (patterns
  observed with both output values); M_ambig == 0 is the evidence that the
  extracted table really is a function of the listed wires.
"""
import base64
import bisect
import ctypes
import gzip
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


MAX_X = 3_133_452
NCHUNK = (MAX_X + 63) // 64
NQ = 36
MAXWIRES = 10
MAXOUT = 4

WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(".")
OUT_JSON = WORK / "xray313m_results.json"
C_PATH = Path("/tmp/sim313m.c")
SO_PATH = Path("/tmp/sim313m.so")
SCAN_TXT = Path("/tmp/xray313m_scan.txt")
SAMPLE_TXT = Path("/tmp/xray313m_samples.txt")
AFF_TXT = Path("/tmp/xray313m_affine.txt")

# gzip.compress(<invsqrt_joint_m428125.kmx bytes>, 9) -> base64 (86,864 chars).
KMX_GZ_B64 = (
    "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"
    "SGjQAtc6Ytg1zWKcha8qxTAVeUKvParwcFFRpMAb8xYexrQheRH5IqOgM8fybTyMWYuHMW/hYcxaPIwZ4WHMWjyMWYuHy7bL45CR"
    "MAquqvjSVRXzDh5GeDyuS4KrKr1zVcW8I5VItUyCqyqpXFU/Y/fJmw0ff83NK+AAaXCixPHn2PrTdpWyfXMVZZ+F/IB/admFVdO3"
    "EoF9q+24pnbw0v/XTxOrINTdt0gZIc2StB+857miP4WG0a8Qt4gDNw9wx/h5lAJ4bbm3br3X1439f8I2uypthTtlobBFeWNHdbti"
    "CQbie4dlkkb2nYabnXegaT+o/uVO68c9j1RkMjoVnIwilBMfhU2bYMtd5LJDPxsKR8Hb5B1sWLeNQzqVmbbntD8V9FThU9vj156a"
    "97X/JpeSUSlZ0Sk9dfpe3NzJ12YTIJdeaP8Vv0NLWvXO/JzooYYXPXTFxy6HefRaBKLZPholVf4iTroWf7Kktu2y19/bFnj9V9Il"
    "5zgpsqRLoFnS+LzfBL7J2rldzwqOn7vSfhfOVoAPz7EPc4aEXnW4hftxDsovMnXAd5Qcm+Zp7oEs8896/Tm2txugdIBChDcTKgQc"
    "QQCdj1k8dyNx9TK37dwZ1w1UEvAmKA/ufC1IjQJNhqs6eN3e9E38y7rhplpQ3lUL6vUJS+OxoEdn0ONQrdK0Wp0laWDHNEyT8rHy"
    "Kq5y0LflafRdeJ7ASHNzvz5KyzyN1euE8oTvOCEhCWmZp7HvcESIPuigoSnUSgkRNdvk0MTzwzE7W+0f9Os7gXo5kW6bepkk/aLn"
    "DJsa7pu6Ne+UeHPf1MtqmZdTDhe4eNPyDjz5iI8qsvBcI3DmETgPCZyVBM5RwmcsbRkl2C2Q0iqU0H7xHvigWtdeVw+R7Jkl9F5L"
    "YgHQOw8N+67rGGyHzTdZzgQM3JTZquojTR5wOYDDotpJv6YP3FgM7XXoxEAAIZ94KfgagAY43Agpsw3d299Kff+pqhf5proeEjbW"
    "q0aBGZeBH72jqnht80I0Mva7QP+O503sefib7GMK8AnCEQsv+5y65rJVy1cGak6QL0EKkGzk25DYSdnzWyvwvCZ2R8/+t1L3pvpG"
    "6DPrckjYWGvkCywi79NlfS00q+jqmmkbA5c4CuaDXgN+Yn5o9hwdA6KdSQjm7/Y5RWL1DdFXVn1VAmvkqFvc7Z82FC+/jgYQc9J/"
    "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"
)

KMX_TEXT = gzip.decompress(base64.b64decode(KMX_GZ_B64)).decode()
KMX_SHA256 = hashlib.sha256(KMX_TEXT.encode()).hexdigest()

# ---------------------------------------------------------------------------
# .kmx parsing.  Line indices are 0-based indices into the decompressed text,
# so they match the "line 6545" style references in the experiment notes.
# ---------------------------------------------------------------------------
GATE_KIND = {"X": 0, "CX": 1, "SWAP": 2, "CCX": 3, "CSWAP": 4, "HMR": 5}


def parse_ops(text):
    ops = []
    for ln, raw in enumerate(text.split("\n")):
        s = raw.strip()
        if not s:
            ops.append({"line": ln, "op": "", "w": [], "cond": False})
            continue
        cond = " if " in s
        tok = s.split(" if ")[0].split()
        w = [int(t[1:]) for t in tok[1:] if t.startswith("q")]
        ops.append({"line": ln, "op": tok[0], "w": w, "cond": cond})
    return ops


OPS = parse_ops(KMX_TEXT)


def const_scan(ops):
    """3-valued (unknown / 0 / 1) constant propagation on the reduced circuit.

    Cheap (35.5k gates, one 36-int vector).  Used only to tell a live data wire
    from a known-zero scratch ancilla when naming a window's active inputs.
    """
    val = [-1] * NQ
    for i in range(22, NQ):
        val[i] = 0
    states = []
    for r in ops:
        states.append(tuple(val))
        if r["cond"] or not r["w"]:
            continue
        op, w = r["op"], r["w"]
        if op == "X":
            b = val[w[0]]
            val[w[0]] = -1 if b < 0 else 1 - b
        elif op == "CX":
            a, b = w[0], w[1]
            va, vb = val[a], val[b]
            val[b] = vb if va == 0 else (-1 if (vb < 0 or va < 0) else 1 - vb)
        elif op == "SWAP":
            val[w[0]], val[w[1]] = val[w[1]], val[w[0]]
        elif op == "CCX":
            a, b, t = w[0], w[1], w[2]
            va, vb, vt = val[a], val[b], val[t]
            p = 0 if (va == 0 or vb == 0) else (1 if (va == 1 and vb == 1) else -1)
            if p == 1:
                val[t] = -1 if vt < 0 else 1 - vt
            elif p < 0:
                val[t] = -1
        elif op == "CSWAP":
            c, a, b = w[0], w[1], w[2]
            vc, va, vb = val[c], val[a], val[b]
            if vc == 1:
                val[a], val[b] = vb, va
            elif vc < 0:
                nv = va if (va >= 0 and va == vb) else -1
                val[a] = nv
                val[b] = nv
        elif op == "HMR":
            val[w[0]] = 0
    return states


ENTRY = const_scan(OPS)


def backward_slice(s, e, out_wire):
    """Wires whose value at line `s` the value of `out_wire` at line `e` depends on."""
    need = {out_wire}
    for i in range(e, s - 1, -1):
        r = OPS[i]
        if r["cond"] or not r["w"]:
            continue
        op, w = r["op"], r["w"]
        if op == "CX":
            if w[1] in need:
                need.add(w[0])
        elif op == "CCX":
            if w[2] in need:
                need.update((w[0], w[1]))
        elif op == "SWAP":
            a, b = w
            ia, ib = a in need, b in need
            if ia and not ib:
                need.discard(a)
                need.add(b)
            elif ib and not ia:
                need.discard(b)
                need.add(a)
        elif op == "CSWAP":
            c, a, b = w
            if a in need or b in need:
                need.update((c, a, b))
        elif op == "HMR":
            need.discard(w[0])
    return need


def active_inputs(s, e, out_wire):
    """(unknown entry wires the output depends on, entry-constant wires it depends on)."""
    need = backward_slice(s, e, out_wire)
    st = ENTRY[s]
    return (sorted(q for q in need if st[q] < 0), sorted(q for q in need if st[q] >= 0))


def ccx_records():
    return [r for r in OPS if r["op"] == "CCX" and not r["cond"]]


def last_ccx_line(s, e):
    ln = None
    for i in range(s, e + 1):
        r = OPS[i]
        if r["op"] == "CCX" and not r["cond"]:
            ln = r["line"]
    return ln


def last_ccx_target(s, e):
    tgt = None
    for i in range(s, e + 1):
        r = OPS[i]
        if r["op"] == "CCX" and not r["cond"]:
            tgt = r["w"][2]
    return tgt


# ---------------------------------------------------------------------------
# Window definitions
# ---------------------------------------------------------------------------
# (name, start line, end line, input wires as given, primary output wire or None)
NAMED = [
    ("Q1", 6545, 6568, [18, 19, 20, 21, 34], 24),
    ("Q2", 6637, 6673, [18, 19, 20, 21, 34], 24),
    ("Q3", 6753, 6782, [18, 19, 20, 21, 34], 24),
    ("Q4", 6872, 6943, [17, 18, 19, 20, 21, 34], 24),
    ("FwdDiv1_5900", 5900, 5935, [5, 6, 7, 8, 10, 11, 12, 13, 22], None),
    ("FwdDiv1_6115", 6115, 6127, [9, 10, 11], None),
    ("FwdDiv1_6187", 6187, 6208, [12, 13, 14, 26, 29], None),
    # out q19 is captured at its last Z_POW use (line 10979).  The block runs on
    # to 11004 and HMRs q19 at 10989, so a 11004 capture would be the reset value.
    ("blk6", 10956, 10980, [28, 20, 2, 6, 10, 14, 35], 19),
]
SELECTORS = [
    ("blk56_sel", 10903, [28, 20, 32, 33]),
    ("ccz_b522", 11444, [32, 33, 21]),
    ("ccz_b534", 12016, [35, 19, 22]),
]
STAGE_REGIONS = [(2726, 3864), (5176, 5580)]
SPLIT_TARGET = 22   # a FwdDiv1 stage opens with CCX a b q22 (the divisor AND)


def detect_stages():
    """Split each FwdDiv1 region at unconditional CCX whose target is q22.

    This reproduces the 10 stages of [2726..3864] and the 6 stages of
    [5176..5580]; their CCX counts descend 13,12,11,10,9,8,7,6,5,3 and
    8,7,6,5,4,3, i.e. the div1 stage ladder.
    """
    ccx = ccx_records()
    out = {}
    for lo, hi in STAGE_REGIONS:
        starts = [r["line"] for r in ccx
                  if lo <= r["line"] <= hi and r["w"][2] == SPLIT_TARGET]
        stages = []
        for k, s in enumerate(starts):
            stop = (starts[k + 1] - 1) if k + 1 < len(starts) else hi
            e = last_ccx_line(s, stop)
            stages.append((s, e, stop))
        out[(lo, hi)] = stages
    return out


STAGES = detect_stages()


def build_windows():
    wins = []
    for name, s, e, wires, out in NAMED:
        if out is None:
            out = last_ccx_target(s, e)
        wins.append({"name": name, "kind": "named", "start": s, "end": e,
                     "wires": list(wires), "outs": [out]})
    # Derived companion of blk6: the q18 product of its first two CCX, captured
    # right after CCX q20 q19 q18 (line 10962), before its own HMR (line 10995).
    u18, c18 = active_inputs(10957, 10963, 18)
    wins.append({"name": "blk6_q18", "kind": "derived", "start": 10957, "end": 10963,
                 "wires": u18, "outs": [18], "active_const": c18})
    for name, ln, wires in SELECTORS:
        wins.append({"name": name, "kind": "selector", "start": ln, "end": ln,
                     "wires": list(wires), "outs": []})
    stage_json = []
    for (lo, hi), stages in STAGES.items():
        for k, (s, e, stop) in enumerate(stages):
            out = last_ccx_target(s, e)
            u, c = active_inputs(s, e, out)
            item = {"name": f"stage_{lo}_{k:02d}", "region": [lo, hi],
                    "line_start": s, "line_last_ccx": e, "region_stop": stop,
                    "n_ccx": sum(1 for i in range(s, stop + 1)
                                 if OPS[i]["op"] == "CCX" and not OPS[i]["cond"]),
                    "out": out, "n_active": len(u), "active_wires": u,
                    "active_const": c}
            if len(u) <= MAXWIRES:
                wins.append({"name": item["name"], "kind": "stage", "start": s, "end": e,
                             "wires": u, "outs": [out], "active_const": c,
                             "region": [lo, hi], "n_active": len(u)})
                item["kept"] = True
            else:
                item["kept"] = False
                item["reason"] = f"{len(u)} active wires > {MAXWIRES}"
            stage_json.append(item)
    return wins, stage_json


def check_named_wire_lists():
    """Record (not enforce) whether the given wire lists match the slice analysis."""
    rep = {}
    for name, s, e, wires, out in NAMED:
        if out is None:
            out = last_ccx_target(s, e)
        u, c = active_inputs(s, e, out)
        rep[name] = {"out": out, "slice_unknown": u, "slice_const": c,
                     "given": sorted(wires), "agrees": sorted(wires) == u}
    return rep


WINS, STAGE_JSON = build_windows()
NAMED_CHECK = check_named_wire_lists()

# ---------------------------------------------------------------------------
# C simulator
# ---------------------------------------------------------------------------
C_SRC = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NQ 36
#define MAXWIN 64
#define MAXOUT 4
#define MAXWIRES 10
#define MAXPATW 16

typedef struct { int kind, a, b, c, ev, slot, line; } Op;

static Op *OPS = 0;
static int NOPS = 0;
static int WN[MAXWIN], WNW[MAXWIN], WNOUT[MAXWIN];
static int WIRES[MAXWIN][MAXWIRES];
static int WOUT[MAXWIN * MAXOUT];
static uint64_t WONE[MAXWIN][MAXOUT][MAXPATW];
static uint64_t WZERO[MAXWIN][MAXOUT][MAXPATW];
static uint64_t WOCC[MAXWIN][MAXPATW];
static int WIDXB[MAXWIN][64];

static int load_ops(const int32_t *prog, int nops) {
    OPS = (Op *)malloc(sizeof(Op) * (size_t)(nops > 0 ? nops : 1));
    if (!OPS) return -1;
    NOPS = nops;
    for (int i = 0; i < nops; i++) {
        const int32_t *p = prog + 7 * i;
        OPS[i].kind = p[0]; OPS[i].a = p[1]; OPS[i].b = p[2];
        OPS[i].c = p[3]; OPS[i].ev = p[4]; OPS[i].slot = p[5]; OPS[i].line = p[6];
    }
    return 0;
}

static void init_chunk(uint64_t *q, int base, int maxx, uint64_t *valid) {
    memset(q, 0, sizeof(uint64_t) * NQ);
    int nv = maxx - base;
    if (nv > 64) nv = 64;
    if (nv <= 0) { *valid = 0; return; }
    *valid = (nv >= 64) ? ~(uint64_t)0 : ((((uint64_t)1) << nv) - 1);
    for (int l = 0; l < nv; l++) {
        int x = base + l + 1;
        for (int j = 0; j < 22; j++) if ((x >> j) & 1) q[j] |= ((uint64_t)1) << l;
    }
}

int run_scan(const int32_t *prog, int nops, const int32_t *wmeta, int nwin,
             int nccx, int ncsw, int nchunk, int maxx, const char *outpath) {
    if (nwin > MAXWIN) return -1;
    if (load_ops(prog, nops)) return -2;
    memset(WOCC, 0, sizeof(WOCC));
    memset(WONE, 0, sizeof(WONE));
    memset(WZERO, 0, sizeof(WZERO));
    for (int i = 0; i < nwin; i++) {
        const int32_t *m = wmeta + 1 + i * 17;
        WN[i] = m[0]; WNW[i] = m[1]; WNOUT[i] = m[2];
        for (int j = 0; j < m[0] && j < MAXWIRES; j++) WIRES[i][j] = m[3 + j];
        for (int k = 0; k < m[2] && k < MAXOUT; k++) WOUT[i * MAXOUT + k] = m[13 + k];
    }
    unsigned char *cf = (unsigned char *)malloc((size_t)(nccx > 0 ? nccx : 1));
    unsigned char *sf = (unsigned char *)malloc((size_t)(ncsw > 0 ? ncsw : 1));
    for (int i = 0; i < nccx; i++) cf[i] = 0xFF;
    for (int i = 0; i < ncsw; i++) sf[i] = 0x0F;
    uint64_t q[NQ];
    for (int ch = 0; ch < nchunk; ch++) {
        uint64_t valid;
        init_chunk(q, ch * 64, maxx, &valid);
        if (!valid) break;
        for (int o = 0; o < nops; o++) {
            int ev = OPS[o].ev;
            if (ev > 0) {
                int wi = ev - 1, n = WN[wi];
                const int *w = WIRES[wi];
                int *idx = WIDXB[wi];
                for (int l = 0; l < 64; l++) {
                    int p = 0;
                    for (int j = 0; j < n; j++) p |= (int)((q[w[j]] >> l) & 1ULL) << j;
                    idx[l] = p;
                }
                if (WNOUT[wi] == 0) {   /* selector window: pattern set only */
                    for (int l = 0; l < 64; l++) {
                        if (!((valid >> l) & 1ULL)) continue;
                        int p = idx[l];
                        WOCC[wi][p >> 6] |= ((uint64_t)1) << (p & 63);
                    }
                }
            }
            int kind = OPS[o].kind;
            int a = OPS[o].a, b = OPS[o].b, c = OPS[o].c;
            if (kind == 3) {
                uint64_t p = q[a] & q[b];
                int sl = OPS[o].slot;
                if (sl >= 0 && cf[sl]) {
                    unsigned char fl = cf[sl];
                    uint64_t va = q[a], vb = q[b];
                    uint64_t pm = p & valid;
                    if ((fl & 1) && pm) fl &= (unsigned char)~1;
                    if ((fl & 2) && (pm != valid)) fl &= (unsigned char)~2;
                    if ((fl & 4) && (pm != (va & valid))) fl &= (unsigned char)~4;
                    if ((fl & 8) && (pm != (vb & valid))) fl &= (unsigned char)~8;
                    if ((fl & 16) && (pm != ((~va) & valid))) fl &= (unsigned char)~16;
                    if ((fl & 32) && (pm != ((~vb) & valid))) fl &= (unsigned char)~32;
                    if ((fl & 64) && (pm != ((va ^ vb) & valid))) fl &= (unsigned char)~64;
                    if ((fl & 128) && (pm != ((~(va ^ vb)) & valid))) fl &= (unsigned char)~128;
                    cf[sl] = fl;
                }
                q[c] ^= p;
            } else if (kind == 4) {
                int sl = OPS[o].slot;
                if (sl >= 0 && sf[sl]) {
                    unsigned char fl = sf[sl];
                    uint64_t dv = (q[b] ^ q[c]) & valid;
                    if ((fl & 1) && (q[a] & valid)) fl &= (unsigned char)~1;
                    if ((fl & 2) && ((q[a] & valid) != valid)) fl &= (unsigned char)~2;
                    if ((fl & 4) && dv) fl &= (unsigned char)~4;
                    if ((fl & 8) && (dv != valid)) fl &= (unsigned char)~8;
                    sf[sl] = fl;
                }
                uint64_t d = (q[b] ^ q[c]) & q[a];
                q[b] ^= d;
                q[c] ^= d;
            } else if (kind == 0) {
                q[a] ^= valid;
            } else if (kind == 1) {
                q[b] ^= q[a] & valid;
            } else if (kind == 2) {
                uint64_t t = q[a]; q[a] = q[b]; q[b] = t;
            } else if (kind == 5) {
                q[a] = 0;
            }
            if (ev < 0) {
                int wi = -ev - 1, no = WNOUT[wi];
                const int *idx = WIDXB[wi];
                for (int l = 0; l < 64; l++) {
                    if (!((valid >> l) & 1ULL)) continue;
                    int p = idx[l];
                    int wd = p >> 6;
                    uint64_t bit = ((uint64_t)1) << (p & 63);
                    WOCC[wi][wd] |= bit;
                    for (int k = 0; k < no; k++) {
                        if ((q[WOUT[wi * MAXOUT + k]] >> l) & 1ULL) WONE[wi][k][wd] |= bit;
                        else WZERO[wi][k][wd] |= bit;
                    }
                }
            }
        }
    }
    FILE *fp = fopen(outpath, "w");
    if (!fp) return -3;
    for (int i = 0; i < nwin; i++) {
        fprintf(fp, "WIN %d %d %d %d\n", i, WN[i], WNW[i], WNOUT[i]);
        fprintf(fp, "OCC %d", i);
        for (int w = 0; w < WNW[i]; w++)
            fprintf(fp, " %016llx", (unsigned long long)WOCC[i][w]);
        fprintf(fp, "\n");
        for (int k = 0; k < WNOUT[i]; k++) {
            fprintf(fp, "OUT %d %d %d", i, k, WOUT[i * MAXOUT + k]);
            for (int w = 0; w < WNW[i]; w++)
                fprintf(fp, " %016llx", (unsigned long long)WONE[i][k][w]);
            for (int w = 0; w < WNW[i]; w++)
                fprintf(fp, " %016llx", (unsigned long long)WZERO[i][k][w]);
            fprintf(fp, "\n");
        }
    }
    for (int o = 0; o < nops; o++) {
        int kind = OPS[o].kind, sl = OPS[o].slot;
        if (kind == 3 && sl >= 0 && cf[sl])
            fprintf(fp, "CCX %d %d %d %d %d\n", OPS[o].line, OPS[o].a, OPS[o].b,
                    OPS[o].c, (int)cf[sl]);
        if (kind == 4 && sl >= 0 && sf[sl])
            fprintf(fp, "CSWAP %d %d %d %d %d\n", OPS[o].line, OPS[o].a, OPS[o].b,
                    OPS[o].c, (int)sf[sl]);
    }
    fclose(fp);
    free(cf); free(sf); free(OPS); OPS = 0;
    return 0;
}

int collect_samples(const int32_t *prog, int nops, int maxline, const int32_t *xs,
                    int ns, const char *outpath) {
    if (load_ops(prog, nops)) return -2;
    FILE *fp = fopen(outpath, "w");
    if (!fp) return -3;
    int nch = (ns + 63) / 64;
    uint64_t q[NQ];
    for (int ch = 0; ch < nch; ch++) {
        int base = ch * 64;
        int nv = ns - base;
        if (nv > 64) nv = 64;
        uint64_t valid = (nv >= 64) ? ~(uint64_t)0 : ((((uint64_t)1) << nv) - 1);
        memset(q, 0, sizeof(q));
        for (int l = 0; l < nv; l++) {
            int x = xs[base + l];
            for (int j = 0; j < 22; j++) if ((x >> j) & 1) q[j] |= ((uint64_t)1) << l;
        }
        for (int o = 0; o < nops; o++) {
            int kind = OPS[o].kind;
            int a = OPS[o].a, b = OPS[o].b, c = OPS[o].c;
            if (kind == 3) {
                uint64_t p = q[a] & q[b];
                if (OPS[o].line <= maxline) {
                    for (int l = 0; l < nv; l++) {
                        fprintf(fp, "S %d %d %d", OPS[o].line, base + l,
                                (int)((p >> l) & 1ULL));
                        for (int j = 0; j < NQ; j++)
                            fprintf(fp, " %d", (int)((q[j] >> l) & 1ULL));
                        fprintf(fp, "\n");
                    }
                }
                q[c] ^= p;
            } else if (kind == 4) {
                uint64_t d = (q[b] ^ q[c]) & q[a];
                q[b] ^= d; q[c] ^= d;
            } else if (kind == 0) {
                q[a] ^= valid;
            } else if (kind == 1) {
                q[b] ^= q[a] & valid;
            } else if (kind == 2) {
                uint64_t t = q[a]; q[a] = q[b]; q[b] = t;
            } else if (kind == 5) {
                q[a] = 0;
            }
        }
    }
    fclose(fp);
    free(OPS); OPS = 0;
    return 0;
}

int verify_affine(const int32_t *prog, int nops, int ncand, const int32_t *coef,
                  int nchunk, int maxx, const char *outpath) {
    if (load_ops(prog, nops)) return -2;
    uint64_t *mis = (uint64_t *)calloc((size_t)(ncand > 0 ? ncand : 1), sizeof(uint64_t));
    if (!mis) return -4;
    uint64_t q[NQ];
    for (int ch = 0; ch < nchunk; ch++) {
        uint64_t valid;
        init_chunk(q, ch * 64, maxx, &valid);
        if (!valid) break;
        for (int o = 0; o < nops; o++) {
            int kind = OPS[o].kind;
            int a = OPS[o].a, b = OPS[o].b, c = OPS[o].c, sl = OPS[o].slot;
            if (kind == 3) {
                uint64_t p = q[a] & q[b];
                if (sl >= 0 && sl < ncand) {
                    const int32_t *cf = coef + sl * 37;
                    uint64_t acc = cf[0] ? ~(uint64_t)0 : (uint64_t)0;
                    for (int j = 0; j < NQ; j++) if (cf[1 + j] & 1) acc ^= q[j];
                    mis[sl] |= (acc ^ p) & valid;
                }
                q[c] ^= p;
            } else if (kind == 4) {
                uint64_t d = (q[b] ^ q[c]) & q[a];
                q[b] ^= d; q[c] ^= d;
            } else if (kind == 0) {
                q[a] ^= valid;
            } else if (kind == 1) {
                q[b] ^= q[a] & valid;
            } else if (kind == 2) {
                uint64_t t = q[a]; q[a] = q[b]; q[b] = t;
            } else if (kind == 5) {
                q[a] = 0;
            }
        }
    }
    FILE *fp = fopen(outpath, "w");
    if (!fp) return -3;
    for (int i = 0; i < ncand; i++)
        fprintf(fp, "AFF %d %016llx\n", i, (unsigned long long)mis[i]);
    fclose(fp);
    free(mis); free(OPS); OPS = 0;
    return 0;
}
'''


def build_prog(anchor_lines):
    """Compact basis-gate program: 7 int32 per op, [kind, a, b, c, ev, slot, line].

    kind: 0 X, 1 CX, 2 SWAP, 3 CCX, 4 CSWAP, 5 HMR, 6 NOP (anchor only).
    A line that is not itself a basis gate (a conditional CCZ selector, a Z_POW,
    the last op of a stage) gets a synthetic NOP inserted immediately before the
    next basis gate, so an event can be anchored exactly at that point.
    """
    basis = []
    for r in OPS:
        if r["cond"] or r["op"] not in GATE_KIND:
            continue
        w = r["w"]
        basis.append((r["line"], GATE_KIND[r["op"]],
                      w[0] if len(w) > 0 else -1,
                      w[1] if len(w) > 1 else -1,
                      w[2] if len(w) > 2 else -1))
    blines = [b[0] for b in basis]
    bset = set(blines)
    inserts = {}
    for a in sorted(anchor_lines):
        if a in bset:
            continue
        pos = bisect.bisect_right(blines, a)
        inserts.setdefault(pos, []).append(a)
    prog, line2ci = [], {}
    nccx = ncs = 0
    for i, (ln, kind, a, b, c) in enumerate(basis):
        for extra in inserts.get(i, []):
            line2ci[extra] = len(prog) // 7
            prog.extend([6, -1, -1, -1, 0, -1, extra])
        slot = -1
        if kind == 3:
            slot = nccx
            nccx += 1
        elif kind == 4:
            slot = ncs
            ncs += 1
        line2ci[ln] = len(prog) // 7
        prog.extend([kind, a, b, c, 0, slot, ln])
    for extra in inserts.get(len(basis), []):
        line2ci[extra] = len(prog) // 7
        prog.extend([6, -1, -1, -1, 0, -1, extra])
    return prog, line2ci, nccx, ncs


ANCHORS = set()
for _w in WINS:
    ANCHORS.add(_w["start"])
    if _w["outs"]:
        ANCHORS.add(_w["end"])

PROG, LINE2CI, NCCX, NCSW = build_prog(set())
PROG_SCAN, LINE2CI_SCAN, NCCX2, NCSW2 = build_prog(ANCHORS)
assert (NCCX, NCSW) == (NCCX2, NCSW2)


def attach_events(prog, line2ci, wins):
    prog = list(prog)
    used = {}
    for wi, w in enumerate(wins):
        s_ci = line2ci[w["start"]]
        if s_ci in used:
            raise SystemExit(f"window start collision at line {w['start']}")
        used[s_ci] = wi
        prog[s_ci * 7 + 4] = wi + 1
        if w["outs"]:
            e_ci = line2ci[w["end"]]
            if e_ci in used:
                raise SystemExit(f"window end collision at line {w['end']}")
            used[e_ci] = wi
            prog[e_ci * 7 + 4] = -(wi + 1)
    return prog


def window_meta(wins):
    meta = [len(wins)]
    for w in wins:
        n = len(w["wires"])
        nw = max(1, (1 << n) // 64)
        outs = list(w["outs"])[:MAXOUT]
        row = [n, nw, len(outs)] + list(w["wires"]) + [-1] * (MAXWIRES - n)
        row += outs + [-1] * (MAXOUT - len(outs))
        assert len(row) == 17, row
        meta.extend(row)
    return meta


def c_array(vals):
    return (ctypes.c_int32 * len(vals))(*vals)


def compile_lib():
    C_PATH.write_text(C_SRC)
    cmd = ["gcc", "-O3", "-shared", "-fPIC", str(C_PATH), "-o", str(SO_PATH)]
    log("gcc: " + " ".join(cmd))
    subprocess.check_call(cmd)
    lib = ctypes.CDLL(str(SO_PATH))
    P = ctypes.POINTER(ctypes.c_int32)
    lib.run_scan.argtypes = [P, ctypes.c_int, P, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
    lib.run_scan.restype = ctypes.c_int
    lib.collect_samples.argtypes = [P, ctypes.c_int, ctypes.c_int, P, ctypes.c_int,
                                    ctypes.c_char_p]
    lib.collect_samples.restype = ctypes.c_int
    lib.verify_affine.argtypes = [P, ctypes.c_int, ctypes.c_int, P, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_char_p]
    lib.verify_affine.restype = ctypes.c_int
    return lib


def decode_words(tokens):
    v = 0
    for i, t in enumerate(tokens):
        v |= int(t, 16) << (64 * i)
    return v


def parse_scan(txt):
    win_rows, occ, outs, ccx, csw = {}, {}, {}, [], []
    for line in txt.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "WIN":
            win_rows[int(t[1])] = (int(t[2]), int(t[3]), int(t[4]))
        elif t[0] == "OCC":
            i = int(t[1])
            nw = win_rows[i][1]
            occ[i] = decode_words(t[2:2 + nw])
        elif t[0] == "OUT":
            i, k, wire = int(t[1]), int(t[2]), int(t[3])
            nw = win_rows[i][1]
            one = decode_words(t[4:4 + nw])
            zero = decode_words(t[4 + nw:4 + 2 * nw])
            outs[(i, k)] = (wire, one, zero)
        elif t[0] == "CCX":
            ccx.append({"line": int(t[1]), "a": int(t[2]), "b": int(t[3]),
                        "t": int(t[4]), "flags": int(t[5])})
        elif t[0] == "CSWAP":
            csw.append({"line": int(t[1]), "c": int(t[2]), "a": int(t[3]),
                        "b": int(t[4]), "flags": int(t[5])})
    return win_rows, occ, outs, ccx, csw


CCX_ALWAYS = ["always0", "always1", "always_a", "always_b",
              "always_not_a", "always_not_b", "always_xor", "always_not_xor"]
CSW_ALWAYS = ["ctrl_always0", "ctrl_always1", "a_eq_b", "a_eq_not_b"]


def bit_names(flags, names):
    return [names[i] for i in range(len(names)) if (flags >> i) & 1]


# ---------------------------------------------------------------------------
# GF(2) affine stage 1 (128 diverse inputs) + stage 2 (all 3,133,452 in C)
# ---------------------------------------------------------------------------
def gf2_solve(rows, rhs, nvar):
    piv = {}
    for mask, val in zip(rows, rhs):
        for k in range(nvar):
            if (mask >> k) & 1:
                if k in piv:
                    pm, pv = piv[k]
                    mask ^= pm
                    val ^= pv
                else:
                    piv[k] = (mask, val)
                    break
        if mask == 0 and val:
            return None
    x = 0
    for k in sorted(piv, reverse=True):
        mask, val = piv[k]
        v = val ^ ((mask & x).bit_count() & 1)
        if v:
            x |= 1 << k
    return x


def affine_stage1(sample_x):
    xs = c_array([int(v) for v in sample_x])
    rc = LIB.collect_samples(c_array(PROG), len(PROG) // 7, 12043, xs, len(sample_x),
                             str(SAMPLE_TXT).encode())
    log(f"collect_samples rc={rc} -> {SAMPLE_TXT} "
        f"({SAMPLE_TXT.stat().st_size if SAMPLE_TXT.exists() else -1} bytes)")
    assert rc == 0
    rows = {}
    for line in SAMPLE_TXT.read_text().splitlines():
        t = line.split()
        if not t:
            continue
        ln = int(t[1])
        av = int(t[3])
        mask = 1  # constant term
        for j, b in enumerate(t[4:4 + NQ]):
            if int(b):
                mask |= 1 << (j + 1)
        rows.setdefault(ln, []).append((mask, av))
    cands, incon = [], 0
    for ln, lst in sorted(rows.items()):
        if len(lst) < 40:
            continue
        sol = gf2_solve([m for m, _ in lst], [a for _, a in lst], NQ + 1)
        if sol is None:
            incon += 1
            continue
        r = OPS[ln]
        cands.append({"line": ln, "a": r["w"][0], "b": r["w"][1], "t": r["w"][2],
                      "c0": sol & 1,
                      "vars": [j for j in range(NQ) if (sol >> (j + 1)) & 1],
                      "n_samples": len(lst)})
    log(f"affine stage1: {len(rows)} CCX sampled, {len(cands)} candidate affine forms, "
        f"{incon} inconsistent on the sample")
    return cands


def affine_stage2(cands):
    if not cands:
        return []
    prog = list(PROG)
    by_line = {c["line"]: ci for ci, c in enumerate(cands)}
    for ln, ci in LINE2CI.items():
        prog[ci * 7 + 5] = by_line.get(ln, -1)
    coef = []
    for c in cands:
        vs = set(c["vars"])
        coef.extend([c["c0"]] + [1 if j in vs else 0 for j in range(NQ)])
    rc = LIB.verify_affine(c_array(prog), len(prog) // 7, len(cands), c_array(coef),
                           NCHUNK, MAX_X, str(AFF_TXT).encode())
    log(f"verify_affine rc={rc}")
    assert rc == 0
    bad = {}
    for line in AFF_TXT.read_text().splitlines():
        t = line.split()
        if t and t[0] == "AFF":
            bad[int(t[1])] = int(t[2], 16)
    for ci, c in enumerate(cands):
        c["mismatch_mask"] = bad.get(ci, -1)
        c["verified_all"] = bad.get(ci, 1) == 0
    return cands


# ---------------------------------------------------------------------------
# Part 3: exact care-set MC SAT + 2-ancilla register-machine SAT
# ---------------------------------------------------------------------------
def make_cnf(pool, cls):
    T = pool.id("T"); cls.append([T]); F = -T

    def xor2(a, b):
        if a == F: return b
        if b == F: return a
        if a == T: return -b
        if b == T: return -a
        if a == b: return F
        if a == -b: return T
        c = pool.id()
        cls.extend([[-a, -b, -c], [a, b, -c], [a, -b, c], [-a, b, c]])
        return c

    def and2(a, b):
        if a == F or b == F: return F
        if a == T: return b
        if b == T: return a
        if a == b: return a
        c = pool.id()
        cls.extend([[-c, a], [-c, b], [c, -a, -b]])
        return c

    def xor_list(lits):
        if not lits: return F
        acc = lits[0]
        for x in lits[1:]:
            acc = xor2(acc, x)
        return acc

    return T, F, xor2, and2, xor_list


MC_SPECS = {}


def _worker_mc(q_out, key, k, tag):
    """Exact unconstrained MC SAT on a sparse care set (X = care patterns)."""
    t0 = time.time()
    spec = MC_SPECS[key]
    X, Y, n, m = spec["X"], spec["Y"], spec["n"], spec["m"]
    N = len(X)
    pool = IDPool()
    cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    L, R = {}, {}
    for t in range(k):
        L[(t, -1)] = pool.id()
        R[(t, -1)] = pool.id()
        for j in range(n + t):
            L[(t, j)] = pool.id()
            R[(t, j)] = pool.id()
        pl = {}
        for j in range(n + t):
            v = pool.id(); pl[j] = v
            cls.append([-v, L[(t, j)]])
            for h in range(j + 1, n + t): cls.append([-v, -L[(t, h)]])
            for h in range(j, n + t): cls.append([-v, -R[(t, h)]])
        cls.append([pl[j] for j in range(n + t)])
        cls.append([R[(t, j)] for j in range(n + t)])

    O = {}
    for b in range(m):
        O[(b, -1)] = pool.id()
        for j in range(n + k):
            O[(b, j)] = pool.id()

    for s in range(N):
        xval, yval = X[s], Y[s]
        w = [T if ((xval >> j) & 1) else F for j in range(n)]
        for t in range(k):
            lt = [L[(t, -1)]] + [and2(L[(t, j)], w[j]) for j in range(n + t)]
            rt = [R[(t, -1)]] + [and2(R[(t, j)], w[j]) for j in range(n + t)]
            w.append(and2(xor_list(lt), xor_list(rt)))
        for b in range(m):
            ot = [O[(b, -1)]] + [and2(O[(b, j)], w[j]) for j in range(n + k)]
            ov = xor_list(ot)
            want = (yval >> b) & 1
            cls.append([ov if want else -ov])

    with Solver(name="cadical195", bootstrap_with=cls) as solver:
        sat = solver.solve()
        dt = time.time() - t0
        if not sat:
            q_out.put({"tag": tag, "key": key, "k": k, "n": n, "N": N,
                       "status": "UNSAT", "time": dt})
            return
        model = set(solver.get_model())
        gates = []
        for t in range(k):
            lc = int(L[(t, -1)] in model); rc = int(R[(t, -1)] in model)
            lm = [j for j in range(n + t) if L[(t, j)] in model]
            rm = [j for j in range(n + t) if R[(t, j)] in model]
            gates.append({"l_const": lc, "r_const": rc, "l_vars": lm, "r_vars": rm})
        outs = []
        for b in range(m):
            oc = int(O[(b, -1)] in model)
            om = [j for j in range(n + k) if O[(b, j)] in model]
            outs.append({"const": oc, "vars": om})
        for s in range(N):
            w = [(X[s] >> j) & 1 for j in range(n)]
            for g in gates:
                lv = g["l_const"]
                for j in g["l_vars"]: lv ^= w[j]
                rv = g["r_const"]
                for j in g["r_vars"]: rv ^= w[j]
                w.append(lv & rv)
            for b, o in enumerate(outs):
                ov = o["const"]
                for j in o["vars"]: ov ^= w[j]
                assert ov == ((Y[s] >> b) & 1), f"verify fail s={s} b={b}"
        q_out.put({"tag": tag, "key": key, "k": k, "n": n, "N": N, "status": "SAT",
                   "verified": True, "time": dt, "gates": gates, "outs": outs})


REG2_DATA = {
    # 2-ancilla register machine targets (verbatim from sub60k_hunt.py)
    "Din_notq21": {"n": 8, "m": 3, "X": [0, 16, 32, 48, 64, 80, 96, 112, 2, 18, 34, 50, 66, 82, 98, 114, 10, 26, 42, 58, 74, 90, 106, 122, 14, 30, 46, 62, 78, 94, 110, 126, 1, 17, 33, 49, 65, 81, 97, 113, 9, 25, 41, 57, 73, 89, 105, 121, 13, 29, 45, 61, 77, 93, 109, 125, 11, 27, 43, 59, 75, 91, 107, 123, 132, 20, 164, 52, 196, 84, 228, 116, 134, 22, 166, 54, 198, 86, 230, 118, 133, 21, 165, 53, 197, 85, 229, 117], "Y": [5, 5, 5, 5, 5, 5, 5, 5, 3, 3, 3, 3, 1, 1, 1, 1, 7, 7, 7, 7, 5, 5, 5, 5, 7, 7, 7, 7, 5, 5, 5, 5, 6, 6, 4, 4, 2, 2, 0, 0, 7, 7, 5, 5, 3, 3, 1, 1, 7, 7, 5, 5, 3, 3, 1, 1, 5, 5, 3, 3, 6, 6, 0, 0, 7, 5, 7, 5, 7, 5, 7, 5, 7, 3, 7, 3, 5, 1, 5, 1, 7, 6, 5, 4, 3, 2, 1, 0]},
    "PhaserC_fixM": {"n": 9, "m": 3, "X": [11, 27, 43, 59, 75, 91, 107, 123, 139, 155, 171, 187, 203, 219, 235, 251, 7, 23, 39, 55, 71, 87, 103, 119, 135, 151, 167, 183, 199, 215, 231, 247, 1, 17, 33, 49, 321, 337, 353, 369, 129, 145, 161, 177, 449, 465, 481, 497, 269, 285, 301, 317, 333, 349, 365, 381, 397, 413, 429, 445, 461, 477, 493, 509, 9, 25, 41, 57, 73, 89, 105, 121, 137, 153, 169, 185, 201, 217, 233, 249, 5, 21, 37, 53, 69, 85, 101, 117, 133, 149, 165, 181, 197, 213, 229, 245, 2, 18, 34, 50, 322, 338, 354, 370, 130, 146, 162, 178, 450, 466, 482, 498, 270, 286, 302, 318, 334, 350, 366, 382, 398, 414, 430, 446, 462, 478, 494, 510, 10, 26, 42, 58, 74, 90, 106, 122, 138, 154, 170, 186, 202, 218, 234, 250, 6, 22, 38, 54, 70, 86, 102, 118, 134, 150, 166, 182, 198, 214, 230, 246, 0, 16, 32, 48, 320, 336, 352, 368, 128, 144, 160, 176, 448, 464, 480, 496], "Y": [7, 3, 5, 1, 7, 3, 5, 1, 6, 2, 4, 0, 6, 2, 4, 0, 7, 3, 5, 1, 7, 3, 5, 1, 6, 2, 4, 0, 6, 2, 4, 0, 7, 7, 3, 3, 6, 6, 2, 2, 5, 5, 1, 1, 4, 4, 0, 0, 6, 6, 2, 2, 6, 6, 2, 2, 4, 4, 0, 0, 4, 4, 0, 0, 7, 7, 3, 3, 7, 7, 3, 3, 5, 5, 1, 1, 5, 5, 1, 1, 7, 7, 3, 3, 7, 7, 3, 3, 5, 5, 1, 1, 5, 5, 1, 1, 7, 7, 7, 7, 5, 5, 5, 5, 3, 3, 3, 3, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5, 5, 5, 1, 1, 1, 1, 1, 1, 1, 1, 7, 7, 7, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 7, 7, 7, 7, 3, 3, 3, 3, 3, 3, 3, 3, 7, 7, 7, 7, 3, 3, 3, 3, 7, 7, 7, 7, 3, 3, 3, 3]},
}

REG2_X_OPS = ("acc0_X", "set1_X", "acc1_X", "set0_X")
REG2_P_OPS = ("set1", "acc1", "hmr0_set0", "set0_R1", "acc0_R1")


def _worker_reg2(q_out, key, sched, tag, init_r0_zero=False, n_base=None):
    t0 = time.time()
    spec = REG2_DATA[key]
    X, Y, n, m = spec["X"], spec["Y"], spec["n"], spec["m"]
    if n_base is None:
        n_base = n - 1
    N = len(X)
    K = len(sched)
    pool = IDPool()
    cls = []
    T, F, xor2, and2, xor_list = make_cnf(pool, cls)

    L, R = {}, {}
    for t, op in enumerate(sched):
        L[(t, -1)] = pool.id(); R[(t, -1)] = pool.id()
        use_p = op in REG2_P_OPS
        allowed = list(range(n_base + (1 if use_p else 0)))
        for j in range(n_base + 1):
            if j in allowed:
                L[(t, j)] = pool.id(); R[(t, j)] = pool.id()
            else:
                L[(t, j)] = F; R[(t, j)] = F
        pl = {}
        for ip, j in enumerate(allowed):
            v = pool.id(); pl[j] = v
            cls.append([-v, L[(t, j)]])
            for h in allowed[ip + 1:]: cls.append([-v, -L[(t, h)]])
            for h in allowed[ip:]: cls.append([-v, -R[(t, h)]])
        cls.append([pl[j] for j in allowed])
        cls.append([R[(t, j)] for j in allowed])

    P, O = {}, {}
    for b in range(m):
        for t in range(K): P[(b, t)] = pool.id()
        cls.append([P[(b, t)] for t in range(K)])
        for t1 in range(K):
            for t2 in range(t1 + 1, K): cls.append([-P[(b, t1)], -P[(b, t2)]])
        O[(b, -1)] = pool.id()
        for j in range(n_base + 2): O[(b, j)] = pool.id()

    for s in range(N):
        xval, yval = X[s], Y[s]
        x_lits = [T if ((xval >> j) & 1) else F for j in range(n_base)]
        r0 = F if init_r0_zero else (T if ((xval >> n_base) & 1) else F)
        r1 = F
        hist_r0, hist_r1 = [], []
        for t, op in enumerate(sched):
            if op in REG2_X_OPS:
                in_lits = x_lits
            elif op in ("set1", "acc1"):
                in_lits = x_lits + [r0]
            elif op in REG2_P_OPS:
                in_lits = x_lits + [r1]
            else:
                raise ValueError(op)
            lt = [L[(t, -1)]] + [and2(L[(t, j)], in_lits[j])
                                 for j in range(len(in_lits)) if L[(t, j)] != F]
            rt = [R[(t, -1)]] + [and2(R[(t, j)], in_lits[j])
                                 for j in range(len(in_lits)) if R[(t, j)] != F]
            g = and2(xor_list(lt), xor_list(rt))
            if op == "acc0_X": r0 = xor2(r0, g)
            elif op in ("set1", "set1_X"): r1 = g
            elif op in ("acc1", "acc1_X"): r1 = xor2(r1, g)
            elif op in ("hmr0_set0", "set0_R1", "set0_X"): r0 = g
            elif op == "acc0_R1": r0 = xor2(r0, g)
            hist_r0.append(r0); hist_r1.append(r1)

        for b in range(m):
            want = (yval >> b) & 1
            base_xor = xor_list([O[(b, -1)]] + [and2(O[(b, j)], x_lits[j])
                                                for j in range(n_base)])
            for t in range(K):
                ov_t = xor_list([base_xor, and2(O[(b, n_base)], hist_r0[t]),
                                 and2(O[(b, n_base + 1)], hist_r1[t])])
                cls.append([-P[(b, t)], ov_t if want else -ov_t])

    with Solver(name="cadical195", bootstrap_with=cls) as solver:
        sat = solver.solve()
        dt = time.time() - t0
        if not sat:
            q_out.put({"tag": tag, "key": key, "sched": sched, "status": "UNSAT", "time": dt})
            return
        model = set(solver.get_model())
        gates = []
        for t, op in enumerate(sched):
            lc = int(L[(t, -1)] in model); rc = int(R[(t, -1)] in model)
            lm = [j for j in range(n_base + 1) if L[(t, j)] != F and L[(t, j)] in model]
            rm = [j for j in range(n_base + 1) if R[(t, j)] != F and R[(t, j)] in model]
            gates.append({"op": op, "l_const": lc, "r_const": rc,
                          "l_vars": lm, "r_vars": rm})
        outs = []
        for b in range(m):
            step = next(t for t in range(K) if P[(b, t)] in model)
            oc = int(O[(b, -1)] in model)
            om = [j for j in range(n_base + 2) if O[(b, j)] in model]
            outs.append({"step": step, "const": oc, "vars": om})
        for s in range(N):
            xv = [(X[s] >> j) & 1 for j in range(n_base)]
            r0 = 0 if init_r0_zero else (X[s] >> n_base) & 1
            r1 = 0
            hr0, hr1 = [], []
            for g in gates:
                op = g["op"]
                in_v = (xv if op in REG2_X_OPS
                        else (xv + [r0] if op in ("set1", "acc1") else xv + [r1]))
                lv = g["l_const"]
                for j in g["l_vars"]: lv ^= in_v[j]
                rv = g["r_const"]
                for j in g["r_vars"]: rv ^= in_v[j]
                gv = lv & rv
                if op == "acc0_X": r0 ^= gv
                elif op in ("set1", "set1_X"): r1 = gv
                elif op in ("acc1", "acc1_X"): r1 ^= gv
                elif op in ("hmr0_set0", "set0_R1", "set0_X"): r0 = gv
                elif op == "acc0_R1": r0 ^= gv
                hr0.append(r0); hr1.append(r1)
            for b, o in enumerate(outs):
                st = o["step"]
                vec = xv + [hr0[st], hr1[st]]
                ov = o["const"]
                for j in o["vars"]: ov ^= vec[j]
                assert ov == ((Y[s] >> b) & 1)
        q_out.put({"tag": tag, "key": key, "sched": sched, "status": "SAT",
                   "verified": True, "time": dt, "gates": gates, "outs": outs})


def run_task(task):
    tag = task["tag"]
    timeout_s = task["timeout"]
    q = mp.Queue()
    if task["kind"] == "mc":
        p = mp.Process(target=_worker_mc, args=(q, task["key"], task["k"], tag))
        base = {"tag": tag, "key": task["key"], "k": task["k"]}
    else:
        p = mp.Process(target=_worker_reg2, args=(q, task["key"], task["sched"], tag,
                                                  task.get("init_r0_zero", False),
                                                  task.get("n_base")))
        base = {"tag": tag, "key": task["key"], "sched": task["sched"]}
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join(5)
        res = {**base, "status": "TIMEOUT", "time": timeout_s}
    else:
        try:
            res = q.get(timeout=5)
        except Exception:
            res = {**base, "status": "ERROR"}
    log(f"DONE {tag:22s} -> {res['status']:7s} in {res.get('time', 0):6.2f}s")
    return res


# ---------------------------------------------------------------------------
def main():
    log(f"kmx sha256={KMX_SHA256[:16]} lines={len(OPS)} "
        f"uncond CCX={NCCX} CSWAP={NCSW} basis ops={len(PROG) // 7} "
        f"inputs=1..{MAX_X} ({NCHUNK} chunks)")

    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
    global IDPool, Solver
    from pysat.formula import IDPool
    from pysat.solvers import Solver

    global LIB
    LIB = compile_lib()

    wins = WINS
    prog = attach_events(PROG_SCAN, LINE2CI_SCAN, wins)
    meta = window_meta(wins)
    log(f"windows={len(wins)} events on {len(ANCHORS)} anchors")
    t_scan = time.time()
    rc = LIB.run_scan(c_array(prog), len(prog) // 7, c_array(meta), len(wins),
                      NCCX, NCSW, NCHUNK, MAX_X, str(SCAN_TXT).encode())
    assert rc == 0, rc
    scan_s = time.time() - t_scan
    log(f"run_scan rc={rc} in {scan_s:.2f}s -> {SCAN_TXT} "
        f"({SCAN_TXT.stat().st_size} bytes)")

    win_rows, win_occ, out_tabs, ccx_hits_raw, csw_hits_raw = parse_scan(
        SCAN_TXT.read_text())

    results = {
        "meta": {
            "kernel": "xray313m",
            "kmx_sha256": KMX_SHA256,
            "kmx_gz_b64_chars": len(KMX_GZ_B64),
            "kmx_lines": len(OPS),
            "max_x": MAX_X,
            "nchunk": NCHUNK,
            "n_uncond_ccx": NCCX,
            "n_uncond_cswap": NCSW,
            "n_basis_ops": len(PROG) // 7,
            "sim_convention": {
                "conditional_ops": "skipped (b_all = 0; no negated conditions in the .kmx)",
                "hmr": "unconditional HMR resets wire to 0",
                "phase_ops": "Z/CZ/CCZ/Z_POW/NEG/BIT_* ignored (basis values unchanged)",
                "init": "q0..q21 = bits 0..21 of x, q22..q35 = 0, x = 1..%d" % MAX_X,
            },
            "part1_affine_sample_inputs": None,  # filled below
            "scan_seconds": round(scan_s, 3),
            "named_window_wire_check": NAMED_CHECK,
        },
        "part1": {},
        "part2": {"windows": [], "stages": STAGE_JSON},
        "part3": {"sat": []},
    }

    # ---------------- PART 1 ----------------
    ccx_hits = []
    for h in ccx_hits_raw:
        kinds = bit_names(h["flags"], CCX_ALWAYS)
        if kinds:
            ccx_hits.append({"line": h["line"], "a": h["a"], "b": h["b"], "t": h["t"],
                             "kinds": kinds, "flags": h["flags"]})
    csw_hits = []
    for h in csw_hits_raw:
        kinds = bit_names(h["flags"], CSW_ALWAYS)
        if kinds:
            csw_hits.append({"line": h["line"], "ctrl": h["c"], "a": h["a"], "b": h["b"],
                             "kinds": kinds, "flags": h["flags"]})
    log(f"PART1 degenerate: {len(ccx_hits)} unconditional CCX, {len(csw_hits)} CSWAP "
        f"with a global identity")
    for h in ccx_hits:
        log(f"  CCX   {h['line']:5d} q{h['a']} q{h['b']} -> q{h['t']}  "
            f"{','.join(h['kinds'])}")
    for h in csw_hits:
        log(f"  CSWAP {h['line']:5d} c=q{h['ctrl']} q{h['a']} q{h['b']}  "
            f"{','.join(h['kinds'])}")

    results["part1"]["ccx_degenerate"] = ccx_hits
    results["part1"]["cswap_degenerate"] = csw_hits

    sample_x = sorted(set(
        [1 + s for s in range(64)] +
        [1 + (s * (MAX_X - 1)) // 63 for s in range(64)]
    ))
    results["meta"]["part1_affine_sample_inputs"] = len(sample_x)
    log(f"affine stage1 on {len(sample_x)} diverse inputs")
    cands = affine_stage1(sample_x)
    cands = affine_stage2(cands)
    ver = [c for c in cands if c.get("verified_all")]
    log(f"PART1 affine: {len(cands)} candidates, {len(ver)} verified on all {MAX_X} inputs")
    for c in ver:
        log(f"  AFFINE CCX line {c['line']}: q{c['a']}&q{c['b']} == {c['c0']} ^ "
            + " ^ ".join(f"q{j}" for j in c["vars"]))
    results["part1"]["affine_ccx"] = {
        "n_ccx_scanned": sum(1 for r in OPS
                             if r["op"] == "CCX" and not r["cond"] and r["line"] <= 12043),
        "n_candidates": len(cands),
        "verified": ver,
        "candidates": cands,
    }

    # ---------------- PART 2 ----------------
    win_json = []
    for wi, w in enumerate(wins):
        n, nw, nouts = win_rows[wi]
        occ = win_occ.get(wi, 0)
        entry = {"name": w["name"], "kind": w["kind"],
                 "line_start": w["start"], "line_end": w["end"],
                 "n": n, "wires": w["wires"], "two_pow_n": 1 << n,
                 "primary_out": w["outs"][0] if w["outs"] else None,
                 "M_care": occ.bit_count(), "outs": []}
        if w["kind"] == "stage":
            entry["region"] = w["region"]
            entry["n_active"] = w["n_active"]
            entry["active_const"] = w["active_const"]
        if w["kind"] == "derived":
            entry["active_const"] = w.get("active_const")
        for k in range(nouts):
            wire, one, zero = out_tabs[(wi, k)]
            entry["outs"].append({
                "wire": wire,
                "M_one": one.bit_count(),
                "M_zero": zero.bit_count(),
                "M_ambig": (one & zero).bit_count(),
                "one_mask": one,
                "zero_mask": zero,
            })
        if nouts:
            entry["occ_mask"] = occ
            entry["M_ambig"] = entry["outs"][0]["M_ambig"]
        care = [p for p in range(1 << n) if (occ >> p) & 1]
        entry["care_set"] = care
        if nouts and n <= 6:
            po = entry["outs"][0]
            entry["table"] = [(po["one_mask"] >> p) & 1 for p in care]
        win_json.append(entry)

    results["part2"]["windows"] = win_json
    for e in win_json:
        extra = (f" M_ambig={e['M_ambig']}" if e.get("M_ambig") is not None else "")
        log(f"  WIN {e['name']:16s} n={e['n']:2d} M_care={e['M_care']:4d}/{e['two_pow_n']}"
            f"{extra} wires={e['wires']} out={e['primary_out']}")

    # ---------------- PART 3 ----------------
    MC_SPECS.clear()
    tasks = []
    care_tasks = [
        ("Q4", "Q4_k3_care", 3, 120),
        ("Q1", "Q1_k2_care", 2, 30),
        ("Q2", "Q2_k2_care", 2, 30),
        ("Q3", "Q3_k2_care", 2, 30),
        ("FwdDiv1_6187", "F6187_k2_care", 2, 45),
    ]
    by_name = {e["name"]: e for e in win_json}
    for name, tag, k, tmo in care_tasks:
        e = by_name.get(name)
        if e is None or not e.get("outs"):
            log(f"skip {tag}: window missing or no output")
            continue
        if e.get("M_ambig"):
            log(f"skip {tag}: care set ambiguous on {e['M_ambig']} patterns")
            continue
        po = e["outs"][0]
        n = e["n"]
        care = e["care_set"]
        ys = [(po["one_mask"] >> p) & 1 for p in care]
        if name == "FwdDiv1_6187":
            log(f"{tag}: care set {len(care)}/{e['two_pow_n']}")
        MC_SPECS[tag] = {"n": n, "m": 1, "X": care, "Y": ys}
        tasks.append({"kind": "mc", "tag": tag, "key": tag, "k": k, "timeout": tmo})

    for tag, key, sched in [
        ("DinNQ_1rrr", "Din_notq21", ["set1", "acc0_R1", "acc0_R1", "acc0_R1"]),
        ("DinNQ_1rar", "Din_notq21", ["set1", "acc0_R1", "acc1", "acc0_R1"]),
        ("DinNQ_x1rr", "Din_notq21", ["acc0_X", "set1", "acc0_R1", "acc0_R1"]),
        ("PhC_1rrrr", "PhaserC_fixM", ["set1", "acc0_R1", "acc0_R1", "acc0_R1", "acc0_R1"]),
    ]:
        tasks.append({"kind": "reg2", "tag": tag, "key": key, "sched": sched,
                      "timeout": 180})

    log(f"PART3 launching {len(tasks)} SAT tasks on 4 workers")
    results["part3"]["tasks"] = [{k: v for k, v in t.items() if k != "kind"} for t in tasks]
    Path(OUT_JSON).write_text(json.dumps(results, indent=1))
    sat_out = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_task, t): i for i, t in enumerate(tasks)}
        for fut in as_completed(futs):
            sat_out.append(fut.result())
            results["part3"]["sat"] = sat_out
            Path(OUT_JSON).write_text(json.dumps(results, indent=1))
            log(f"SAVED {len(sat_out)}/{len(tasks)} SAT -> {OUT_JSON}")

    results["part3"]["sat"] = sat_out
    Path(OUT_JSON).write_text(json.dumps(results, indent=1))
    log("=== SUMMARY ===")
    log(f"  part1: ccx hits={len(ccx_hits)} cswap hits={len(csw_hits)} "
        f"affine verified={len(ver)}")
    for e in win_json:
        extra = (f" M_ambig={e['M_ambig']}" if e.get("M_ambig") is not None else "")
        log(f"  {e['name']:16s} n={e['n']:2d} M_care={e['M_care']:4d}/{e['two_pow_n']}{extra}")
    for r in sat_out:
        log(f"  SAT {r['tag']:22s} {r['status']:7s} {r.get('time', 0):7.2f}s")
    log(f"results -> {OUT_JSON}")
    log("XRAY313M DONE")


if __name__ == "__main__":
    main()

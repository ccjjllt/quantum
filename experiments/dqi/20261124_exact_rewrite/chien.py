"""Chien block exact factor census (stage 07).

Finds the PUSH_CONDITION..next PUSH_CONDITION iteration window that contains the 10-CCX chain,
dumps its text, and does an exact GF(2) *linear* simulation (900-bit masks + constant bit) of
the window to recover every CCX's control forms and the target, then counts:
  - chain CCX count, CCZ/CZ count, HMR count, conditional ops,
  - number of distinct affine factors (m1 ^ c1, m2 ^ c2) among the chain's AND gates,
  - whether the chain is depth-1 (all controls product-free).
This decides the product degree of the phase and hence the minimum gate count under the
contest cost model (CCX/CCZ = 1; CX/X/CZ/HMR free).
"""
from __future__ import annotations

from collections import Counter
import json
import lzma
from pathlib import Path
import shutil
import sys
import time

WORK = Path("/kaggle/working")
input_root = Path("/kaggle/input")
META_OPS = ("APPEND_TO_REGISTER", "REGISTER", "INFO_TAG", "SEMANTIC", "ANNOTATION")
CONST_BIT = 1 << 900


def find_dqi_dir() -> Path:
    return next(p for p in input_root.rglob("dqi") if p.is_dir() and "quantum-ai-32-85306-task-generators" in p.as_posix())


def parse_line(line: str):
    parts = line.split()
    if not parts or parts[0] in META_OPS:
        return None
    op = parts[0]
    cond = None
    args = parts[1:]
    if "if" in args:
        ci = args.index("if")
        cond = int(args[ci + 1][1:])
        args = args[:ci]
    qs = [int(a[1:]) for a in args if a.startswith("q") and a[1:].isdigit()]
    bs = [int(a[1:]) for a in args if a.startswith("b") and a[1:].isdigit()]
    return op, qs, bs, cond


def main():
    t0 = time.time()
    dqi_dir = find_dqi_dir()
    stage = dqi_dir / "decoder/field_2_to_root_1330_phase.kmx.xz"
    lines = []
    with lzma.open(stage, "rt", encoding="utf-8", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            p = parse_line(s)
            if p is None:
                continue
            lines.append((s,) + p)
    print(f"stage 07 ops parsed: {len(lines)} in {time.time()-t0:.0f}s", flush=True)

    # locate PUSH … next PUSH windows; pick the first window that has >=10 CCX
    pushes = [i for i, (s, op, qs, bs, cond) in enumerate(lines) if op == "PUSH_CONDITION"]
    print(f"PUSH_CONDITION count: {len(pushes)}", flush=True)
    win = None
    for a, b in zip(pushes, pushes[1:]):
        nccx = sum(1 for i in range(a, b) if lines[i][1] == "CCX")
        if nccx >= 10:
            win = (a, b, nccx)
            break
    if win is None:
        print("no 10-CCX window found")
        return
    a, b, nccx = win
    print(f"first 10-CCX window: ops [{a},{b}) ccx={nccx}", flush=True)
    ops = lines[a:b]
    # dump text
    with (WORK / "chien_window.txt").open("w") as f:
        for k, entry in enumerate(ops):
            f.write(f"{a+k}: {entry[0]}\n")
    # exact linear simulation
    state = {}
    nconst = 0
    ccx_forms = []
    phase_gates = []
    n_hmr = n_paid = 0
    for i, (s, op, qs, bs, cond) in enumerate(ops):
        if op == "X":
            state[qs[0]] = state.get(qs[0], 1 << qs[0]) ^ CONST_BIT
        elif op == "CX":
            state[qs[1]] = state.get(qs[1], 1 << qs[1]) ^ state.get(qs[0], 1 << qs[0])
        elif op == "SWAP":
            x, y = state.get(qs[0], 1 << qs[0]), state.get(qs[1], 1 << qs[1])
            state[qs[0]], state[qs[1]] = y, x
        elif op == "CCX":
            m1 = state.get(qs[0], 1 << qs[0])
            m2 = state.get(qs[1], 1 << qs[1])
            state[qs[2]] = state.get(qs[2], 1 << qs[2]) ^ (1 << (900 + i))
            ccx_forms.append((m1, m2, qs[2]))
            n_paid += 1
        elif op in ("CZ", "CCZ"):
            phase_gates.append((op, tuple(qs), cond, i))
            if op == "CCZ":
                n_paid += 1
        elif op == "HMR":
            n_hmr += 1
            state[qs[0]] = 0
    print(f"window: ccx={len(ccx_forms)} ccz={sum(1 for g in phase_gates if g[0]=='CCZ')} "
          f"cz={sum(1 for g in phase_gates if g[0]=='CZ')} hmr={n_hmr} paid={n_paid}", flush=True)
    # depth-1 check: controls must be product-free
    prod_bits = ((1 << len(ccx_forms)) - 1) << 900
    depth1 = sum(1 for m1, m2, _ in ccx_forms if ((m1 | m2) & prod_bits) == 0)
    print(f"depth-1 CCX: {depth1}/{len(ccx_forms)}", flush=True)
    # distinct affine factors (mask over qubits only; constant folded in)
    qubit_mask = (1 << 900) - 1
    factors = []
    for m1, m2, tgt in ccx_forms:
        for m in (m1, m2):
            c = 1 if (m & CONST_BIT) else 0
            factors.append((m & qubit_mask, c))
    distinct = list(dict.fromkeys(factors))
    print(f"total factor occurrences: {len(factors)}  distinct affine factors: {len(distinct)}", flush=True)
    print("factor popcount histogram:", dict(sorted(Counter(bin(m).count('1') for m, c in distinct).items())), flush=True)
    print("constants among factors:", sum(1 for m, c in distinct if c), flush=True)
    # phase gate conditions
    print("phase gates:", [(g[0], g[1], ('cond' if g[2] is not None else 'uncond')) for g in phase_gates], flush=True)
    out = {
        "window": [a, b],
        "n_ops": len(ops),
        "ccx": len(ccx_forms),
        "ccz": sum(1 for g in phase_gates if g[0] == "CCZ"),
        "cz": sum(1 for g in phase_gates if g[0] == "CZ"),
        "hmr": n_hmr,
        "paid": n_paid,
        "depth1": depth1,
        "factor_occurrences": len(factors),
        "distinct_factors": len(distinct),
        "factors": [[hex(m), c] for m, c in distinct],
        "chain": [[hex(m1 & qubit_mask), 1 if (m1 & CONST_BIT) else 0,
                   hex(m2 & qubit_mask), 1 if (m2 & CONST_BIT) else 0, t] for m1, m2, t in ccx_forms],
        "phase_gates": [[g[0], list(g[1]), g[2], g[3]] for g in phase_gates],
    }
    (WORK / "chien_factors.json").write_text(json.dumps(out, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

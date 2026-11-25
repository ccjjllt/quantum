"""qcc-dqi-890rev / turn 1 — reverse-engineer tonylica's 13_decoder_return and price a
fused reverse for the 890Q frame (175a61e3).

Everything heavy runs here (Kaggle CPU).  Local work is limited to reading the small
JSON/README outputs this kernel writes.

What is measured
----------------
A. The 900Q generator (tonylica, 4b572141), stage by stage, straight from the shipped
   native KMX blocks (no 617 MB assembly needed):
     * per-stage op histogram / paid T / HMR / conditional-gate counts,
     * per-stage touched-qubit sets and target sets,
     * the exact CCX multiset of the forward half (03..09, including the generated D16
       products) versus the return half (10..13), i.e. how much of `decoder_return` is
       an adjoint replay and how much is different arithmetic,
     * the first/last 40 lines of `decoder_return` (structure),
     * the 60 ancilla wires: syndrome set, all-stage touch matrix, D16 touch sets,
     * generated-vs-frozen Toffoli fraction of the whole 318,972 gate stream.
B. The 890Q frame (rithvik 175a61e3), from `qcc-milestone-set/submission_final.pack`:
     * structure / static T / histogram / per-@enter-stage paid + HMR + kind split,
     * the same forward-vs-reverse CCX multiset match, which bounds how many reverse
       Toffolis can become HMR releases,
     * per-ancilla lifetime ordering (does the reverse walk the wires backwards?).
C. Q arithmetic for the <=888Q target, printed so the report can quote it.
"""
from __future__ import annotations

import hashlib
import io
import json
import lzma
import os
import re
import shutil
import sys
import time
import zipfile
import zlib

P1, M1 = 1_000_003, (1 << 61) - 1
P2, M2 = 1_000_033, 1_000_000_007
from collections import Counter, defaultdict
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working")
OUT = WORK / "probe"
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/probe890")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
PAID = frozenset(("CCX", "CCZ", "CSWAP", "CCX_CARRY"))
SKIP_PREFIX = ("APPEND_TO_REGISTER ", "REGISTER ", "SEMANTIC", "ANNOTATION")
ANC_SCRATCH10 = {15, 30, 48, 81, 83, 85, 97, 162, 168, 261}


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def parse_line(l: str):
    """Return (op, qubits, bits, gated, tag) for one KMX text line, or None."""
    l = l.strip()
    if not l:
        return None
    if l.startswith("INFO_TAG "):
        try:
            tag = l.split('"', 2)[1]
        except IndexError:
            return ("INFO_TAG", [], [], False, None)
        return ("INFO_TAG", [], [], False, tag)
    if l.startswith(SKIP_PREFIX):
        return None
    parts = l.split()
    op = parts[0]
    qs = [int(t[1:]) for t in parts[1:] if t.startswith("q") and t[1:].isdigit()]
    bs = [int(t[1:]) for t in parts[1:] if t.startswith("b") and t[1:].isdigit()]
    return (op, qs, bs, False, None)


class Scan:
    """One streaming pass over a KMX text tape, optionally split by INFO_TAG stages."""

    def __init__(self, name: str):
        self.name = name
        self.hist = Counter()
        self.stage_hist = defaultdict(Counter)
        self.stage_paid = Counter()
        self.stage_kind = defaultdict(Counter)
        self.stage_ops = Counter()
        self.stage_q = defaultdict(set)
        self.stage_first = {}
        self.stage_last = {}
        self.stage_ccx = defaultdict(list)      # (a,b,t,gated)
        self.stage_targets = defaultdict(Counter)
        self.stage_q_first = defaultdict(dict)
        self.stage_q_last = defaultdict(dict)
        # per-stage sequence fingerprints: forward Horner hash and reverse-order hash
        self.stage_hf = defaultdict(int)
        self.stage_hf2 = defaultdict(int)
        self.stage_hr = defaultdict(int)
        self.stage_hr2 = defaultdict(int)
        self.stage_pw = defaultdict(lambda: 1)
        self.stage_pw2 = defaultdict(lambda: 1)
        self.stage_nops = Counter()
        self.stage_hmr = Counter()
        self.op_idx = 0
        self.paid_total = 0
        self.stack = []
        self.gated = 0
        self.hmr = 0
        self.anc_touch = Counter()
        self.qubits = set()
        self.first_lines = defaultdict(list)
        self.last_lines = defaultdict(list)
        self._tail = defaultdict(list)
        self.stack_gate = False

    def feed(self, fh, label=None):
        for raw in fh:
            r = parse_line(raw if isinstance(raw, str) else raw.decode("utf-8", "replace"))
            if r is None:
                continue
            op, qs, bs, _g, tag = r
            if op == "INFO_TAG":
                if tag is None:
                    continue
                if tag.startswith("@enter:"):
                    self.stack.append(tag[7:])
                elif tag.startswith("@exit:") and self.stack:
                    self.stack.pop()
                continue
            if op == "PUSH_CONDITION":
                self.gated += 1
                self.stack_gate = True
            elif op == "POP_CONDITION":
                self.stack_gate = False
            stage = label if label is not None else (self.stack[0] if self.stack else "no_tag")
            self.hist[op] += 1
            self.stage_ops[stage] += 1
            self.stage_hist[stage][op] += 1
            self.stage_first.setdefault(stage, self.op_idx)
            self.stage_last[stage] = self.op_idx
            code = zlib.crc32((raw if isinstance(raw, bytes) else raw.encode("utf-8", "replace")))
            self.stage_hf[stage] = (self.stage_hf[stage] * P1 + code) % M1
            self.stage_hf2[stage] = (self.stage_hf2[stage] * P2 + code) % M2
            self.stage_hr[stage] = (self.stage_hr[stage] + code * self.stage_pw[stage]) % M1
            self.stage_hr2[stage] = (self.stage_hr2[stage] + code * self.stage_pw2[stage]) % M2
            self.stage_pw[stage] = (self.stage_pw[stage] * P1) % M1
            self.stage_pw2[stage] = (self.stage_pw2[stage] * P2) % M2
            self.stage_nops[stage] += 1
            for q in qs:
                self.stage_q[stage].add(q)
                self.qubits.add(q)
                self.stage_q_first[stage].setdefault(q, self.op_idx)
                self.stage_q_last[stage][q] = self.op_idx
                self.anc_touch[q] += 1
            if op == "HMR":
                self.hmr += 1
                self.stage_hmr[stage] += 1
            if op in PAID:
                self.paid_total += 1
                self.stage_paid[stage] += 1
                self.stage_kind[stage][op] += 1
                tgt = qs[-1] if qs else None
                if tgt is not None:
                    self.stage_targets[stage][tgt] += 1
                if op == "CCX" and len(qs) >= 3:
                    a, b, t = qs[0], qs[1], qs[2]
                    self.stage_ccx[stage].append((min(a, b), max(a, b), t, self.stack_gate))
            # keep first/last sample lines for interesting stages
            if op in PAID or op == "HMR":
                self.first_lines[stage].append(raw.strip() if isinstance(raw, str) else raw.decode("utf-8", "replace").strip())
                self._tail[stage].append(raw.strip() if isinstance(raw, str) else raw.decode("utf-8", "replace").strip())
                if len(self.first_lines[stage]) > 40:
                    self.first_lines[stage].pop()
                if len(self._tail[stage]) > 40:
                    self._tail[stage].pop(0)
            self.op_idx += 1

    @property
    def stage_seq(self):
        return {k: {"n": self.stage_nops[k], "hf": self.stage_hf[k], "hf2": self.stage_hf2[k],
                    "hr": self.stage_hr[k], "hr2": self.stage_hr2[k]} for k in self.stage_nops}

    def dump(self) -> dict:
        return {
            "name": self.name,
            "ops": self.op_idx,
            "paid_total": self.paid_total,
            "hmr": self.hmr,
            "gated_push": self.gated,
            "op_hist": dict(self.hist),
            "stage_paid": dict(self.stage_paid),
            "stage_kind": {k: dict(v) for k, v in self.stage_kind.items()},
            "stage_ops": dict(self.stage_ops),
            "stage_nq": {k: len(v) for k, v in self.stage_q.items()},
            "stage_q": {k: sorted(v) for k, v in self.stage_q.items()},
            "stage_first": dict(self.stage_first),
            "stage_last": dict(self.stage_last),
            "stage_hmr": dict(self.stage_hmr),
            "stage_seq": self.stage_seq,
            "stage_first_lines": dict(self.first_lines),
            "stage_last_lines": dict(self._tail),
            "n_qubits_touched": len(self.qubits),
        }


def collect_ccx(scan: Scan, stages) -> Counter:
    c = Counter()
    for s in stages:
        for a, b, t, gated in scan.stage_ccx.get(s, []):
            c[(a, b, t)] += 1
    return c


def _spearman(xs, ys) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        for pos, i in enumerate(order):
            r[i] = float(pos)
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy) if dx and dy else 0.0


def order_report(scan: Scan, fwd_stages, rev_stages, ancilla: set) -> dict:
    """Does the return walk the work wires in reverse lifetime order?"""
    last_f = {}
    for s in fwd_stages:
        for q, t in scan.stage_q_last.get(s, {}).items():
            last_f[q] = max(last_f.get(q, -1), t)
    first_r = {}
    for s in rev_stages:
        for q, t in scan.stage_q_first.get(s, {}).items():
            first_r[q] = min(first_r.get(q, 1 << 62), t)
    common = sorted((q for q in ancilla if q in last_f and q in first_r), key=lambda q: last_f[q])
    if not common:
        return {"n": 0}
    xs = [last_f[q] for q in common]
    ys = [first_r[q] for q in common]
    # ideal reverse: latest forward last-touch is earliest return first-touch
    latest_f = sorted(common, key=lambda q: -last_f[q])
    earliest_r = sorted(common, key=lambda q: first_r[q])
    k = min(10, len(common))
    return {"n": len(common), "spearman": round(_spearman(xs, ys), 4),
            "top10_reverse_matches": sum(1 for i in range(k) if latest_f[i] == earliest_r[i]),
            "top10_k": k,
            "latest_forward": latest_f[:10],
            "earliest_return": earliest_r[:10],
            "first_return_stage": {str(q): next((s for s in rev_stages if q in scan.stage_q_first.get(s, {})), None)
                                   for q in earliest_r[:15]}}


def combine_forward(scan: Scan, stages) -> tuple[int, int, int]:
    """Hash of the concatenation of stages, in the same convention as Scan.stage_hf."""
    h = h2 = 0
    n = 0
    for s in stages:
        d = scan.stage_seq[s]
        h = (h * pow(P1, d["n"], M1) + d["hf"]) % M1
        h2 = (h2 * pow(P2, d["n"], M2) + d["hf2"]) % M2
        n += d["n"]
    return h, h2, n


def adjoint_report(scan: Scan, pairs) -> dict:
    out = {}
    for rev, fwdlist in pairs:
        fwdlist = [s for s in fwdlist if s in scan.stage_seq]
        if not fwdlist or rev not in scan.stage_seq:
            out[rev] = {"status": "missing", "fwd": fwdlist}
            continue
        h, h2, n = combine_forward(scan, fwdlist)
        r = scan.stage_seq[rev]
        out[rev] = {
            "fwd": fwdlist, "n_fwd": n, "n_rev": r["n"],
            "exact_adjoint": bool(n == r["n"] and r["hr"] == h and r["hr2"] == h2),
            "hash_fwd": h, "hash_rev_order": r["hr"],
        }
    return out


def match_report(scan: Scan, fwd_stages, rev_stages, ancilla: set) -> dict:
    fwd = collect_ccx(scan, fwd_stages)
    out = {"forward_ccx": sum(fwd.values()), "reverse_ccx": 0, "matched_pairs": 0,
           "matched_ungated": 0, "matched_target_ancilla": 0,
           "per_rev_stage": {}, "reverse_kinds": {}, "reverse_hmr": {}}
    for s in rev_stages:
        lst = scan.stage_ccx.get(s, [])
        rc = Counter((a, b, t) for a, b, t, _ in lst)
        matched = sum(min(fwd[k], v) for k, v in rc.items())
        ung = 0
        ancm = 0
        # ungated match: count only ungated reverse entries against the forward multiset
        avail = Counter(fwd)
        for a, b, t, gated in lst:
            k = (a, b, t)
            if avail[k] > 0:
                avail[k] -= 1
                if not gated:
                    ung += 1
                    if t in ancilla:
                        ancm += 1
        out["per_rev_stage"][s] = {
            "ccx": len(lst), "matched_gt": matched, "matched_ungated": ung,
            "matched_ungated_target_ancilla": ancm,
            "paid": scan.stage_paid.get(s, 0),
            "hmr": scan.stage_kind.get(s, {}).get("HMR", 0),
            "kinds": dict(scan.stage_kind.get(s, {})),
        }
        out["reverse_ccx"] += len(lst)
        out["matched_pairs"] += matched
        out["matched_ungated"] += ung
        out["matched_target_ancilla"] += ancm
    return out


# ---------------------------------------------------------------- generator source

def find_first(pattern: str, root: Path = INPUT) -> Path | None:
    hits = sorted(root.rglob(pattern))
    return hits[0] if hits else None


def dump_text(src: Path, dst_name: str, limit=200_000) -> dict:
    txt = src.read_text(errors="replace")
    (OUT / dst_name).write_text(txt[:limit])
    return {"path": str(src), "chars": len(txt), "written": min(len(txt), limit)}


def analyse_generator(gen_dir: Path) -> dict:
    info = {"dir": str(gen_dir), "files": []}
    for p in sorted(gen_dir.rglob("*")):
        if p.is_file():
            info["files"].append({"rel": str(p.relative_to(gen_dir)), "size": p.stat().st_size})
    info["tree_files"] = len(info["files"])
    info["tree_bytes"] = sum(f["size"] for f in info["files"])
    for name in ("README.md", "build.py", "arithmetic.py", "selector.py", "stages.json"):
        p = gen_dir / name
        if p.is_file():
            info[name] = dump_text(p, f"gen_{name.replace('.', '_')}.txt")
    stages = json.loads((gen_dir / "stages.json").read_text())
    info["stages"] = stages
    # generated D16 product terms: one CCX per (input_form, output_form) row
    prod = {}
    for field in range(1, 5):
        row = {}
        for w in (70, 84):
            wf = gen_dir / "d16" / f"field_{field}_wiring_{w}.json"
            if not wf.exists():
                continue
            wiring = json.loads(wf.read_text())
            inp = gen_dir / "d16" / wiring["input_forms"]
            n_in = sum(1 for l in inp.read_text().splitlines() if l.strip() and not l.startswith("#"))
            row[w] = {"input_forms": n_in, "input_wires": len(wiring["input_wires"]),
                      "output_wires": len(wiring["output_wires"])}
        prod[f"field_{field}"] = row
    info["d16"] = prod
    info["generated_product_ccx"] = sum(v["input_forms"] for f in prod.values() for v in f.values())
    # which qubits are the D16 scratch: union of output_wires minus inputs
    outs, ins = set(), set()
    for f in range(1, 5):
        for w in (70, 84):
            wf = gen_dir / "d16" / f"field_{f}_wiring_{w}.json"
            if not wf.exists():
                continue
            wr = json.loads(wf.read_text())
            ins |= set(wr["input_wires"])
            outs |= set(wr["output_wires"])
    info["d16_output_wires_union"] = sorted(outs)
    info["d16_output_only"] = sorted(outs - ins)
    info["d16_scratch10_intersect"] = sorted((outs | ins) & ANC_SCRATCH10)
    return info


# ---------------------------------------------------------------- 900Q stage tape

def emit_products(gen_dir: Path, field: int, wiring_rel: str) -> bytes:
    sys.path.insert(0, str(gen_dir))
    import arithmetic  # noqa: E402
    buf = io.BytesIO()
    arithmetic.emit_product(buf, gen_dir / wiring_rel)
    return buf.getvalue()


def scan_900(gen_dir: Path) -> dict:
    scan = Scan("q900_4b572141_blocks")
    # The 60 ancillas and 840 syndromes are defined by registers.kmx.xz.
    reg = gen_dir / "decoder" / "registers.kmx.xz"
    syn = set()
    with lzma.open(reg, "rt") as fh:
        for line in fh:
            m = re.match(r"APPEND_TO_REGISTER q(\d+) r(\d+)", line)
            if m:
                syn.add(int(m.group(1)))
    anc = set(range(900)) - syn
    # stage order from stages.json, with the generated D16 products inlined
    def block(rel):
        return lzma.open(gen_dir / rel, "rt")
    stage_plan = []
    stages = json.loads((gen_dir / "stages.json").read_text())
    for i, st in enumerate(stages):
        if "field" in st:
            f = st["field"]
            stage_plan.append((f"{i:02d}_field_{f}_entry", ("kmx", st["d16"][0]["kmx"])))
            stage_plan.append((f"{i:02d}_field_{f}_prod84", ("prod", f, "d16/field_%d_wiring_84.json" % f)))
            stage_plan.append((f"{i:02d}_field_{f}_between", ("kmx", st["d16"][2]["kmx"])))
            stage_plan.append((f"{i:02d}_field_{f}_prod70", ("prod", f, "d16/field_%d_wiring_70.json" % f)))
            stage_plan.append((f"{i:02d}_field_{f}_exit", ("kmx", st["d16"][4]["kmx"])))
        elif "kmx" in st:
            stage_plan.append((f"{i:02d}_{Path(st['kmx']).stem.split('.')[0]}", ("kmx", st["kmx"])))
        elif st["generate"] in ("lambda_selector", "lambda_phase", "restore_gauges"):
            # generated stages are classical / CX only: zero Toffoli, not needed here
            continue
    for name, spec in stage_plan:
        try:
            if spec[0] == "kmx":
                with block(spec[1]) as fh:
                    scan.feed(fh, label=name)
            elif spec[0] == "prod":
                data = emit_products(gen_dir, spec[1], spec[2])
                scan.feed(io.StringIO(data.decode()), label=name)
            else:
                # generated selector/gauges: only classical + CX here; no CCX expected
                sys.path.insert(0, str(gen_dir))
                import selector  # noqa: E402
                buf = io.BytesIO()
                if spec[1] == "lambda_phase":
                    selector.emit_lambda_phase(buf)
                elif spec[1] == "lambda_selector":
                    selector.emit_selector(buf)
                elif spec[1] == "restore_gauges":
                    selector.gauges(selector.Classical(buf), restore=True)
                scan.feed(io.StringIO(buf.getvalue().decode()), label=name)
        except Exception as exc:  # noqa: BLE001
            log(f"  stage {name} failed: {exc!r}")
            scan.stage_ops[name] += 0
    # map the 14 stage labels used by prior workers onto this finer tree
    coarse = defaultdict(Counter)
    for name, h in scan.stage_hist.items():
        if name.startswith("03"):
            coarse["03_quantum_decoder_to_field_1"].update(h)
        elif name.startswith("04"):
            coarse["04_field_1"].update(h)
        elif name.startswith("05"):
            coarse["05_field_1_to_field_2"].update(h)
        elif name.startswith("06"):
            coarse["06_field_2"].update(h)
        elif name.startswith("07"):
            coarse["07_field_2_to_root_1330_phase"].update(h)
        elif name.startswith("08"):
            coarse["08_lambda_phase"].update(h)
        elif name.startswith("09"):
            coarse["09_root_1330_phase_to_field_3"].update(h)
        elif name.startswith("10"):
            coarse["10_field_3"].update(h)
        elif name.startswith("11"):
            coarse["11_field_3_to_field_4"].update(h)
        elif name.startswith("12"):
            coarse["12_field_4"].update(h)
        elif name.startswith("13"):
            coarse["13_decoder_return"].update(h)
        elif name.startswith("14"):
            coarse["14_restore_gauges"].update(h)
        elif name.startswith("01"):
            coarse["01_lambda_selector"].update(h)
        elif name.startswith("02"):
            coarse["02_classical_decoder_entry"].update(h)
    info = scan.dump()
    info["syndrome_n"] = len(syn)
    info["ancilla_n"] = len(anc)
    info["ancilla_ids"] = sorted(anc)
    info["scratch10_ids"] = sorted(anc & ANC_SCRATCH10)
    info["coarse_paid"] = {k: sum(v.get(o, 0) for o in PAID) for k, v in coarse.items()}
    info["coarse_kind"] = {k: dict(v) for k, v in coarse.items()}
    info["anc_touch"] = {str(q): scan.anc_touch.get(q, 0) for q in sorted(anc)}
    # per-ancilla stage membership
    mem = defaultdict(list)
    for stage, qs in scan.stage_q.items():
        for q in qs:
            if q in anc:
                mem[q].append(stage)
    info["anc_stage_membership"] = {str(q): v for q, v in sorted(mem.items())}
    # D16 stage touch sets
    info["d16_stage_ancillas"] = {
        name: sorted(set(qs) & anc) for name, qs in scan.stage_q.items() if "field_" in name
    }
    # CCX match: forward 03..09 vs return 10..13
    fwd = [s for s in scan.stage_paid if s.startswith(("03", "04", "05", "06", "07", "08", "09"))]
    rev = [s for s in scan.stage_paid if s.startswith(("10", "11", "12", "13"))]
    info["ccx_match"] = match_report(scan, fwd, rev, anc)
    info["order"] = order_report(scan, fwd, rev, anc)
    fwd_0309 = [s for s in sorted(scan.stage_seq) if s.startswith(("03", "04", "05", "06", "07", "08", "09"))]
    info["adjoint_all_fwd_vs_return"] = adjoint_report(
        scan, [("13_decoder_return", fwd_0309), ("11_field_3_to_field_4", ["03_quantum_decoder_to_field_1"])])
    info["forward_stages"] = sorted(fwd)
    info["reverse_stages"] = sorted(rev)
    return info


# ---------------------------------------------------------------- 890Q circuit

def find_milestone_pack() -> tuple[Path, str] | None:
    for p in sorted(INPUT.rglob("submission_final.pack")):
        return p, "submission_final.pack"
    for p in sorted(INPUT.rglob("*.pack")):
        return p, p.name
    return None


def analyse_890(km, pack: Path, member: str) -> dict:
    z = zipfile.ZipFile(pack)
    cands = [m for m in z.namelist() if m.lower().endswith(".kmb") and "dqi" in m.lower()]
    log(f"890 pack {pack.name}: members={z.namelist()[:8]} dqi={cands}")
    if not cands:
        return {"status": "NO_DQI_MEMBER", "members": z.namelist()}
    m = cands[0]
    dst = TMP / "q890.kmb"
    with z.open(m) as s, dst.open("wb") as d:
        shutil.copyfileobj(s, d, 1 << 22)
    sha = sha256_file(dst)
    c = km.Circuit.from_file(str(dst), format="kmb")
    st = c.operation_statistics()
    base = {"member": m, "sha256": sha, "bytes": dst.stat().st_size,
            "num_qubits": int(c.num_qubits), "num_bits": int(c.num_bits),
            "num_ops": int(len(c)), "static_toffoli": int(st.num_toffoli_like),
            "depth": int(c.reaction_depth()), "op_hist_stats": dict(st)}
    try:
        base["register_data"] = {k: len(v) for k, v in c.register_data.items()}
    except Exception:  # noqa: BLE001
        base["register_data"] = "unavailable"
    kmx = TMP / "q890.kmx"
    c.to_file(str(kmx), format="kmx")
    del c
    base["kmx_bytes"] = kmx.stat().st_size
    scan = Scan("q890_175a61e3")
    with kmx.open("r", errors="replace") as fh:
        scan.feed(fh)
    kmx.unlink(missing_ok=True)
    info = scan.dump()
    info.update(base)
    # 840 syndrome + 50 ancilla for this frame
    anc = set(range(int(base["num_qubits"]))) - set(range(840))
    info["ancilla_ids"] = sorted(anc)
    fwd_names = [s for s in scan.stage_paid if not s.startswith("un") and s not in ("no_tag",)]
    rev_names = [s for s in scan.stage_paid if s.startswith("un")]
    info["forward_stage_names"] = sorted(fwd_names)
    info["reverse_stage_names"] = sorted(rev_names)
    info["ccx_match"] = match_report(scan, fwd_names, rev_names, anc)
    info["order"] = order_report(scan, fwd_names, rev_names, anc)
    pairs = []
    for r in rev_names:
        if r.startswith("un") and r[2:] in fwd_names:
            pairs.append((r, [r[2:]]))
    info["adjoint_pairs"] = adjoint_report(scan, pairs)
    info["paired_match"] = {r: match_report(scan, [r[2:]], [r], anc)["per_rev_stage"].get(r, {})
                            for r, _ in pairs}
    return info


# ---------------------------------------------------------------- attached-source inventory

def inventory() -> dict:
    inv = {}
    specs = {
        "uncompute": "uncompute-dqi-port",
        "v9": "vqcc-v9-components",
        "syed": "vqcc-own-circuit-portfolio",
        "taskgen": "quantum-ai-32-85306-task-generators",
    }
    for key, token in specs.items():
        dirs = [d for d in INPUT.iterdir() if token in d.name] or \
               [p for p in INPUT.rglob(token) if p.is_dir()]
        d = dirs[0] if dirs else None
        if d is None:
            inv[key] = {"status": "absent"}
            continue
        files = [p for p in d.rglob("*") if p.is_file() and not p.name.startswith("._")]
        inv[key] = {"dir": str(d), "n_files": len(files),
                    "bytes": sum(p.stat().st_size for p in files)}
        if key == "uncompute":
            for name in ("external/uncompute/README.md",
                         "external/uncompute/uncompute/bennett.py",
                         "external/uncompute/uncompute/builder.py",
                         "src/dqi_port/build_gadgets.py", "src/dqi_port/make_dyn.py"):
                p = d / name
                inv[key][name] = {"exists": p.is_file(),
                                  "chars": len(p.read_text(errors="replace")) if p.is_file() else 0}
        if key == "v9":
            p = d / "dqi_verify.json"
            if p.is_file():
                inv[key]["dqi_verify"] = json.loads(p.read_text())
            p = d / "DQI_NOTICE.md"
            if p.is_file():
                inv[key]["notice_head"] = p.read_text(errors="replace")[:3000]
        if key == "syed":
            p = next(iter(d.rglob("dqi_generator/build.py")), None)
            if p is not None:
                txt = p.read_text(errors="replace")
                inv[key]["build_py_head"] = txt[:4000]
                inv[key]["profiles"] = [l.strip() for l in txt.splitlines() if "PROFILE" in l or "profile" in l][:20]
    return inv


# ---------------------------------------------------------------- Q arithmetic

def q_table() -> list[dict]:
    rows = []
    base_cost = 1.19126 * 900 ** 2 * 316131.6
    for q in (900, 891, 890, 888, 887, 885):
        factor = (q / 900) ** 2
        gm = (900 / q) ** (2 / 3) - 1
        t_match_900 = 316131.6 * (900 / q) ** 2
        rows.append({"Q": q, "cost_factor": factor, "cost_cut_pct": 100 * (factor - 1),
                     "gm_gain_pct": 100 * gm,
                     "t_to_match_900_meanT": t_match_900,
                     "t_headroom_vs_316131": t_match_900 - 316131.6,
                     "t_headroom_vs_890_327944": t_match_900 - 327944.0})
    return rows


def main() -> None:
    log("start")
    out = {"q_table": q_table()}
    out["inventory"] = inventory()
    # tonylica's generator only: <input>/<owner>/quantum-ai-32-85306-task-generators/dqi/stages.json
    gens = [p for p in INPUT.rglob("dqi/stages.json") if "task-generators" in p.as_posix()]
    gen = gens[0] if gens else find_first("stages.json")
    gen_dir = gen.parent if gen else None
    if gen_dir is None or not (gen_dir / "build.py").exists():
        out["generator"] = {"status": "not found"}
    else:
        log(f"generator: {gen_dir}")
        out["generator"] = analyse_generator(gen_dir)
    # 900Q stage tape
    if gen_dir is not None and (gen_dir / "decoder" / "decoder_return.kmx.xz").exists():
        log("scanning 900Q native blocks")
        try:
            out["q900"] = scan_900(gen_dir)
            log(f"900Q: ops={out['q900']['ops']:,} T={out['q900']['paid_total']:,} "
                f"hmr={out['q900']['hmr']:,}")
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            out["q900"] = {"status": "ERROR", "error": repr(exc)}
        (OUT / "probe.json").write_text(json.dumps(out, indent=1, default=str))
    else:
        out["q900"] = {"status": "no decoder_return block"}
    # 890Q circuit
    ver = find_first("verify_submission_dqi.py")
    if ver is not None:
        kick = ver.parents[2] / "kickmix"
        log(f"kickmix dir {kick} exists={kick.is_dir()} so={ (kick/'kickmix.so').is_file() }")
        sys.path.insert(0, str(kick))
        try:
            import kickmix as km  # noqa: E402
            pk = find_milestone_pack()
            if pk is None:
                out["q890"] = {"status": "no pack"}
            else:
                log(f"scanning 890Q from {pk[0]}")
                out["q890"] = analyse_890(km, pk[0], pk[1])
                log(f"890Q: Q={out['q890'].get('num_qubits')} "
                    f"T={out['q890'].get('static_toffoli')} ops={out['q890'].get('num_ops')}")
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            out["q890"] = {"status": "ERROR", "error": repr(exc)}
    (OUT / "probe.json").write_text(json.dumps(out, indent=1, default=str))
    log(f"wrote {OUT/'probe.json'} ({ (OUT/'probe.json').stat().st_size } bytes)")
    # a short human summary
    lines = []
    for k in ("q900", "q890"):
        v = out.get(k, {})
        lines.append(f"{k}: status={v.get('status','ok')} Q={v.get('num_qubits')} "
                     f"T={v.get('paid_total') or v.get('static_toffoli')} "
                     f"hmr={v.get('hmr')} ops={v.get('ops') or v.get('num_ops')}")
        if "ccx_match" in v:
            m = v["ccx_match"]
            lines.append(f"  ccx fwd={m['forward_ccx']} rev={m['reverse_ccx']} "
                         f"matched={m['matched_pairs']} ungated={m['matched_ungated']} "
                         f"ungated_target_anc={m['matched_target_ancilla']}")
            for s, d in m["per_rev_stage"].items():
                lines.append(f"    {s}: ccx={d['ccx']} matched={d['matched_gt']} "
                             f"ung={d['matched_ungated']} hmr={d['hmr']} paid={d['paid']} "
                             f"kinds={d['kinds']}")
        if v.get("stage_hmr"):
            lines.append("  stage_hmr " + json.dumps(dict(sorted(v["stage_hmr"].items(), key=lambda kv: -kv[1]))))
        for key in ("adjoint_pairs", "adjoint_all_fwd_vs_return"):
            if v.get(key):
                for s, d in v[key].items():
                    lines.append(f"  {key} {s}: exact={d.get('exact_adjoint')} "
                                 f"n={d.get('n_fwd')}/{d.get('n_rev')} fwd={d.get('fwd')}")
        if v.get("paired_match"):
            lines.append("  paired_match " + json.dumps(v["paired_match"]))
    (OUT / "summary.txt").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)
    log("done")


if __name__ == "__main__":
    main()

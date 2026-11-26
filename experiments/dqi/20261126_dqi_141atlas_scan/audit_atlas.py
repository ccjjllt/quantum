"""Parse kadirov0's 141-hypothesis atlas into a machine-readable audit.

Source: /tmp/qcc-scout/t4/kadirov0_the-atlas-of-dead-ends-141-hypotheses-we-tested/
        the-atlas-of-dead-ends-141-hypotheses-we-tested.txt
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

SRC = Path("/tmp/qcc-scout/t4/kadirov0_the-atlas-of-dead-ends-141-hypotheses-we-tested/"
           "the-atlas-of-dead-ends-141-hypotheses-we-tested.txt")
OUT = Path(__file__).resolve().parent / "artifacts"
OUT.mkdir(exist_ok=True)


def main():
    rows = {}
    for line in SRC.read_text(errors="replace").splitlines():
        if not line.startswith("| H"):
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) < 7:
            continue
        hid, idea, family, status, stage, outcome, lesson = parts[:7]
        if not re.fullmatch(r"H\d+", hid):
            continue
        rows[hid] = {"id": hid, "idea": idea, "family": family, "status": status,
                     "stage": stage, "outcome": outcome, "lesson": lesson}
    status = collections.Counter(r["status"] for r in rows.values())
    family = collections.Counter(r["family"] for r in rows.values())
    # high-payoff candidates: open/on_hold and an outcome that mentions a large
    # Toffoli/qubit/percent claim, or a known architecture/rank/width family.
    high = []
    for r in rows.values():
        if r["status"] not in ("open", "on_hold"):
            continue
        text = (r["idea"] + " " + r["outcome"]).lower()
        score = 0
        if any(k in text for k in ("x0.", "0.8", "0.9", "-2", "-3", "-4", "46", "59k", "q <=", "q<=", "qubit")):
            score += 1
        if any(k in text for k in ("architecture", "multiplier rank", "qubit reduction", "decoder architecture")):
            score += 1
        if any(k in text for k in ("%", "toffoli", "mean t", "scratch", "chain", "rank")):
            score += 1
        if score >= 2:
            high.append(r)
    high.sort(key=lambda r: r["id"])
    out = {"n": len(rows), "status": dict(status), "family": dict(family),
           "high_payoff_open": high, "all": rows}
    (OUT / "atlas141.json").write_text(json.dumps(out, indent=1))
    print("n", len(rows), "status", dict(status))
    print("high payoff open/on_hold", len(high))
    for r in high:
        print(f"{r['id']} | {r['idea']} | {r['status']} | {r['family']} | {r['outcome'][:180]}")


if __name__ == "__main__":
    main()

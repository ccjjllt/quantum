#!/usr/bin/env python3
"""Four-seed phaser_c7 window search, first verified certificate wins."""
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

T0 = time.time()
START_UTC = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
OUT = Path("/kaggle/working")
SCRIPT = Path("/tmp/phaser_c7.py")
EXPECTED_SHA256 = "6ebd2c6be21c92db1c207440b6e240a543d302307a47d280a2dd9b6c065c80ff"
SEEDS = (653125, 653126, 653127, 653128)
SECONDS = 1500
SPACES = 50000
NODES = 3000
BLOB = (
        "eNqtXHuT28aR/38/xRxdlwAKlwH4BDdeV8mKnLhykVWSclGZoVkgOdyFlgQgAFzuStF99vt1zwwweHDlc926ZILz6Onpd/cM2Ov1"
        "/hbe3OylePH6H32RF2G8DbOt2EfrLMweB+KtDLPNrThMJyN/OBGvb8NcZuLFn8TlZRTnqdwUf7y8vJdZtHsU20TEich5xqDX611E"
        "hzTJChFmN2mY5dJ8B4xbLGC+RoXMiiTZ56bhQ57E5jkDQsnBfCuig7zYZclBpGFBMITueI2vFxevn795+eqduBa97XgbToa72Wa2"
        "mQbDYDofheNpOJqGgTcMN97UD+f+fDSZbqb+br3ZTYf+dBIGcuvP/G24no16F//88dWff/onwZoOw8l6OBvNRsPRaDabbMJ1MJns"
        "wl0w3c3W/lAG8810OvXmGykns5nvjf3xZLIFoNFoPtrOexdv3z1/864vXr76M+D53tyb94Xve7538frHV2/R5gz7Yoo2D//GfTHE"
        "53CCf0FfjCYucHnzkoc9o/EYg3Z/7l789Ooltfri228xfuqKS+Ff/Pjq9T/e0ehFfjw4jvMgvvtORK74nfBdGvggdkmG/0cxEfdG"
        "OjTT5caoagzc5cWLnxR2xTHdS0e1Twj3iT923YsfgNRf0T3yvaEQ34AlmYwLcQgfosPxIKJcrNHlX3z//O3L//qRUf39i/fiI8To"
        "4/Bf8Qt+DvBPfPTn+G51vS9b36uPn1evwQw8Cn8wN3+T0cifzYLx1Ov6m8zH85E392febDqfecF8OBqP5zN/6E/mw3kA/nuBP5pN"
        "hlP0zANwNgioZ+JNwOvhfDydTWbBcDQcBsFoCnCTmUc6UOJkYfnXv79h5NYgDzp+1hubiGjXbLOazP69Gix69D39zO38Bf+CRmd9"
        "jg1qSotb04muZpzpa0xprRCUw/nRjPeDGqhzU55m3XAynk/8KTSlk3VzH8T3/dEkIC3x52Nwejj05sF44vvBbA7W+uPROMCjB4Uc"
        "ex4eRyN8gj/joTfCf8FoPpkOx1hkRsrp40uddVOL3B17f68+DPZBiX0QeLO574/HwKYLeT+YeyNIkjefesFsPPOmI+wG2wAK46E/"
        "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"
)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tail_text(path, limit=1500):
    try:
        return path.read_bytes()[-limit:].decode("utf-8", "replace")
    except OSError as exc:
        return f"<unreadable: {exc}>"


def verify_window(path):
    try:
        proc = subprocess.run([sys.executable, str(SCRIPT), "--verify", str(path)],
                              capture_output=True, text=True, timeout=300)
    except BaseException as exc:
        return False, {"rc": None, "error": f"{type(exc).__name__}: {exc}"}
    info = {"rc": proc.returncode,
            "stdout": proc.stdout.strip()[:2000],
            "stderr": proc.stderr.strip()[-1000:]}
    if proc.returncode == 0:
        try:
            info["report"] = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            info["json_error"] = f"{type(exc).__name__}: {exc}"
    return proc.returncode == 0, info


def stop_workers(workers):
    for worker in workers:
        if worker["rc"] is None and worker["proc"].poll() is None:
            try:
                worker["proc"].terminate()
            except OSError:
                pass
    for worker in workers:
        if worker["rc"] is None:
            try:
                worker["rc"] = worker["proc"].wait(timeout=15)
            except subprocess.TimeoutExpired:
                worker["proc"].kill()
                worker["rc"] = worker["proc"].wait()
        worker["elapsed_s"] = worker.get("elapsed_s") or round(time.time() - worker["start"], 1)
        if not worker["fh"].closed:
            worker["fh"].close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = zlib.decompress(base64.b64decode(BLOB))
    SCRIPT.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"phaser_c7.py sha256 mismatch: {digest} != {EXPECTED_SHA256}")
    print(f"[unpack] {SCRIPT} bytes={len(raw)} sha256={digest}", flush=True)

    workers = []
    for index, seed in enumerate(SEEDS):
        out = Path(f"/tmp/win_s{index}.kmx")
        log = Path(f"/tmp/phaser_s{index}.log")
        out.unlink(missing_ok=True)
        cmd = [sys.executable, "-u", str(SCRIPT),
               "--seconds", str(SECONDS), "--seed", str(seed),
               "--space-count", str(SPACES), "--nodes", str(NODES),
               "--out", str(out)]
        fh = log.open("w")
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        workers.append({"index": index, "seed": seed, "out": out, "log": log,
                        "proc": proc, "fh": fh, "cmd": cmd,
                        "start": time.time(), "rc": None, "elapsed_s": None,
                        "verify": None})
        print(f"[spawn] seed={seed} pid={proc.pid} log={log}", flush=True)

    hit = None
    deadline = T0 + SECONDS + 300
    while True:
        for worker in workers:
            if worker["rc"] is None:
                rc = worker["proc"].poll()
                if rc is not None:
                    worker["rc"] = rc
                    worker["elapsed_s"] = round(time.time() - worker["start"], 1)
            if worker["rc"] == 0 and worker["out"].exists() and worker["verify"] is None:
                ok, info = verify_window(worker["out"])
                worker["verify"] = info
                print(f"[verify] seed={worker['seed']} ok={ok} "
                      f"report={info.get('report')}", flush=True)
                if ok and hit is None:
                    hit = worker
        if hit is not None:
            break
        if all(worker["rc"] is not None for worker in workers):
            break
        if time.time() > deadline:
            print("[poll] overall deadline reached; stopping workers", flush=True)
            break
        print("[poll] " + " ".join(
            f"s{worker['seed']}={'run' if worker['rc'] is None else worker['rc']}"
            for worker in workers), flush=True)
        time.sleep(10)

    results = {
        "kernel": "qcc-inv-phaser-c7-20261202",
        "status": "no_certificate",
        "started_utc": START_UTC,
        "elapsed_s": None,
        "seconds_budget": SECONDS,
        "max_spaces": SPACES,
        "max_nodes": NODES,
        "seeds": list(SEEDS),
        "cpu_count": os.cpu_count(),
        "script_sha256": EXPECTED_SHA256,
        "hit_seed": None,
        "window": None,
        "workers": [],
    }
    if hit is not None:
        dest = OUT / "phaser_c7_window.kmx"
        shutil.copyfile(hit["out"], dest)
        copied_sha = sha256_file(dest)
        ok_copy, copy_info = verify_window(dest)
        results["status"] = "hit" if ok_copy else "error"
        results["hit_seed"] = hit["seed"]
        results["window"] = {
            "file": str(dest),
            "source": str(hit["out"]),
            "bytes": dest.stat().st_size,
            "sha256": copied_sha,
            "copy_verified": ok_copy,
            "verify": copy_info,
        }
        print(f"[hit] seed={hit['seed']} -> {dest} bytes={dest.stat().st_size} "
              f"sha256={copied_sha}", flush=True)
    stop_workers(workers)
    for worker in workers:
        item = {
            "seed": worker["seed"],
            "cmd": worker["cmd"],
            "rc": worker["rc"],
            "elapsed_s": worker["elapsed_s"],
            "output_exists": worker["out"].exists(),
            "output_bytes": worker["out"].stat().st_size if worker["out"].exists() else 0,
            "verified": bool(worker["verify"] and worker["verify"].get("rc") == 0),
            "verify_report": (worker["verify"] or {}).get("report"),
            "log_tail": tail_text(worker["log"]),
        }
        results["workers"].append(item)
    results["elapsed_s"] = round(time.time() - T0, 1)
    (OUT / "phaser_c7_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({key: results[key] for key in
                      ("kernel", "status", "elapsed_s", "hit_seed", "window")}, indent=2), flush=True)
    print(f"[done] {OUT / 'phaser_c7_results.json'}", flush=True)
    return 0 if results["status"] in ("hit", "no_certificate") else 1


if __name__ == "__main__":
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
        try:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "phaser_c7_results.json").write_text(json.dumps(
                {"kernel": "qcc-inv-phaser-c7-20261202", "status": "error",
                 "traceback": traceback.format_exc()}, indent=2))
        except BaseException:
            pass
        code = 1
    sys.exit(code)

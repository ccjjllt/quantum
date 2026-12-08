#!/usr/bin/env python3
"""Stream-logged runner for /content/cuda_invnorm/pt_invnorm on Colab z1738597 free T4 GPU.
Streams C++ printf output line-by-line to Python stdout + /content/cuda_invnorm/pt_stream.log!
"""
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/content/cuda_invnorm")
EXE = WORK / "pt_invnorm"
LOGF = WORK / "pt_stream.log"

assert EXE.exists(), f"Missing {EXE} — run cuda_invnorm13_pt.py first!"

CONFIGS = [
    ("R5_nw4_K6_free",   ("0", "4", "6", "1", "80")),
    ("R5_nw5_K6_free",   ("0", "5", "6", "1", "100")),
    ("R5_nw6_K6_free",   ("0", "6", "6", "1", "100")),
    ("R5_nw4_K6_allm",   ("0", "4", "6", "0", "80")),
    ("R5_nw5_K6_allm",   ("0", "5", "6", "0", "80")),
    ("FULL_nw10_K13",    ("1", "10", "13", "1", "200")),
    ("FULL_nw11_K13",    ("1", "11", "13", "1", "200")),
    ("FULL_nw12_K13",    ("1", "12", "13", "1", "200")),
]

with LOGF.open("a") as lf:
    for label, args in CONFIGS:
        t0 = time.time()
        hdr = f"\n=== [{time.strftime('%H:%M:%S')}] START {label} args={args} ==="
        print(hdr, flush=True)
        lf.write(hdr + "\n"); lf.flush()
        proc = subprocess.Popen(
            [str(EXE), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line); lf.flush()
        rc = proc.wait()
        ftr = f"=== [{time.strftime('%H:%M:%S')}] DONE {label} rc={rc} dt={time.time()-t0:.1f}s ==="
        print(ftr, flush=True)
        lf.write(ftr + "\n"); lf.flush()

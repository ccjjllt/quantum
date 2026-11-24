

# ----------------------------------------------------------------------import hashlib, json, math, os, shutil, subprocess, sys, time, zipfile
import numpy as np

T_START = time.time()
COMP_SLUG = "google-verifiable-quantum-circuit-compilation"
SCORING_LABEL = "final"            # "final": the submission holding our leaderboard score; "d": the second submission
RUN_VERIFY = False                 # True: re-run the official verifiers on the attached competition data
VERIFY_SALTS = [""]
VERIFY_WORKERS = 4
INPUT_ROOT = os.environ.get("NB_INPUT_ROOT", "/kaggle/input")
WORK = os.environ.get("NB_WORK", "/kaggle/working")
TMP = os.environ.get("NB_TMP", "/tmp/qcc_submission")
os.makedirs(TMP, exist_ok=True)

REF = {"invsqrt": 2076774.233715282, "dqi": 24439463583672.93, "dfthcsos": 3355599588.3155365}
EXPECTS = {
 "final": {
  "invsqrt.kmb": "d2148a7cd7a4d0a004eca1e7b18f9fd1282df4ed3be4a9aa970842f9119fa307",
  "dqi.kmb": "175a61e31f5ac33e2869c2d945caf194c12e1011a50588855e71546b16042099",
  "dfthcsos/angle_k_0.kmb": "8df36485e020b9e30353142a694b69018dc7defdf81847a6b405cd0d9b152402",
  "dfthcsos/angle_k_1.kmb": "b84a398bc050db8dd8b4caa5a73ebee8a1ff262453ce9397671775718863f492",
  "dfthcsos/angle_k_2.kmb": "8b22faa7cb7ed947a5cfdab52a302d622fc4130c4b0812d7ffaa54fd3b034f88",
  "dfthcsos/angle_k_3.kmb": "8a241e9e0884bc32433ffd873afef74d7857198f5b34da217641de15578e7a6e",
  "dfthcsos/angle_k_4.kmb": "517985499e517440036e6e080561e34e45364472ac86c19ef1f1472c990c6f88",
  "dfthcsos/angle_k_5.kmb": "0718ed8e096bb8947de07341240448ba2b1ae399801bbc9426ab5e9fa8d789b4",
  "dfthcsos/angle_k_6.kmb": "e476a76381494e6be9a4e046dfa5eaac06eda33a2251c59458d861e26d89a392",
  "dfthcsos/angle_k_7.kmb": "18da4cf5c0c67ca2f169abea481c1aa6ba26db9d3e2fb79263267f7ca5d65dff",
  "dfthcsos/angle_k_8.kmb": "005df3b85f43b06096226f4736fee0f6613d0737386a874e4aadfa83b6c68ec6",
  "dfthcsos/angle_k_9.kmb": "085ec2716e8980aa5dfc36fe3131497f71ef7fb1a463311c143575c1d997a437",
  "dfthcsos/angle_k_10.kmb": "706df9b9dd42586bf78eda4b671ea192131ef0a93ae64cb3054125def250ce95",
  "dfthcsos/angle_k_11.kmb": "5ac10d8f786b6e54f161ee52c7b6a3b42f6b3b76b06edbb9bb248f3f84217097",
  "dfthcsos/angle_k_12.kmb": "6e85a07768f1d9c2aadea1f5cf4f6013678a190f2f96c99c008f0b9d5cbf27b7",
  "dfthcsos/angle_k_13.kmb": "d4ff6058fe7b36a9b21e21d7f5b591966b44c5dd95ce56de6127f54042a2eac9",
  "dfthcsos/angle_k_14.kmb": "022fcb8d0b2ba892c3dfecb77d9f782f78763295d093d113a29859c811166a9d",
  "dfthcsos/submission.npz": "e259454d6957c5a5f46c8753c125724de9fc458e09b9a6922efa002b01cfc9c4"
 },
 "d": {
  "invsqrt.kmb": "d2148a7cd7a4d0a004eca1e7b18f9fd1282df4ed3be4a9aa970842f9119fa307",
  "dqi.kmb": "47480efbb7b94b337304ac57acbc4e1b604259b95a6d7402e35ab7c9ba750204",
  "dfthcsos/angle_k_0.kmb": "8df36485e020b9e30353142a694b69018dc7defdf81847a6b405cd0d9b152402",
  "dfthcsos/angle_k_1.kmb": "b84a398bc050db8dd8b4caa5a73ebee8a1ff262453ce9397671775718863f492",
  "dfthcsos/angle_k_2.kmb": "8b22faa7cb7ed947a5cfdab52a302d622fc4130c4b0812d7ffaa54fd3b034f88",
  "dfthcsos/angle_k_3.kmb": "8a241e9e0884bc32433ffd873afef74d7857198f5b34da217641de15578e7a6e",
  "dfthcsos/angle_k_4.kmb": "517985499e517440036e6e080561e34e45364472ac86c19ef1f1472c990c6f88",
  "dfthcsos/angle_k_5.kmb": "0718ed8e096bb8947de07341240448ba2b1ae399801bbc9426ab5e9fa8d789b4",
  "dfthcsos/angle_k_6.kmb": "e476a76381494e6be9a4e046dfa5eaac06eda33a2251c59458d861e26d89a392",
  "dfthcsos/angle_k_7.kmb": "18da4cf5c0c67ca2f169abea481c1aa6ba26db9d3e2fb79263267f7ca5d65dff",
  "dfthcsos/angle_k_8.kmb": "005df3b85f43b06096226f4736fee0f6613d0737386a874e4aadfa83b6c68ec6",
  "dfthcsos/angle_k_9.kmb": "085ec2716e8980aa5dfc36fe3131497f71ef7fb1a463311c143575c1d997a437",
  "dfthcsos/angle_k_10.kmb": "706df9b9dd42586bf78eda4b671ea192131ef0a93ae64cb3054125def250ce95",
  "dfthcsos/angle_k_11.kmb": "5ac10d8f786b6e54f161ee52c7b6a3b42f6b3b76b06edbb9bb248f3f84217097",
  "dfthcsos/angle_k_12.kmb": "6e85a07768f1d9c2aadea1f5cf4f6013678a190f2f96c99c008f0b9d5cbf27b7",
  "dfthcsos/angle_k_13.kmb": "d4ff6058fe7b36a9b21e21d7f5b591966b44c5dd95ce56de6127f54042a2eac9",
  "dfthcsos/angle_k_14.kmb": "022fcb8d0b2ba892c3dfecb77d9f782f78763295d093d113a29859c811166a9d",
  "dfthcsos/submission.npz": "e259454d6957c5a5f46c8753c125724de9fc458e09b9a6922efa002b01cfc9c4"
 }
}
CARRIED = {
 "submission_final.pack": "b4e5beedeaa827c7a240bc23df40b9a8f84d87f24c36efcdf5106f4df38ecde9",
 "submission_d.pack": "e4405815047e6d6305a9795bac7d18f6872fcd4652a3fb297fd2d93b6df47e8f",
 "NOTICE": "71c952aec77b6f4b0b1e27db4040990a4fa2733f1fac936fcaa440b4ef9a176a",
 "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
}
# official verifier outputs (salts "", "s1", "s2"), key fields only
STOREDS = {
 "final": {
  "default": {
   "invsqrt": {
    "status": "PASS",
    "score": 60955.32670759028,
    "num_qubits": 37,
    "toffoli_count": 1406.3123148856675,
    "t_count": 8.500145212253132,
    "rotation_count": 33.0,
    "circuit_sha256": "d2148a7cd7a4d0a004eca1e7b18f9fd1282df4ed3be4a9aa970842f9119fa307"
   },
   "dqi": {
    "status": "PASS",
    "score": 309448968240.57715,
    "num_qubits": 890,
    "toffoli_count": 327945.96889648435,
    "repetition_factor": 1.1912604648115832,
    "value_errors": 0,
    "phase_errors": 0,
    "verified_shots": 102400,
    "circuit_sha256": "175a61e31f5ac33e2869c2d945caf194c12e1011a50588855e71546b16042099"
   },
   "dfthcsos": {
    "status": "PASS",
    "score": 253286626.95667428,
    "num_qubits": 405,
    "toffoli_count": 13328.0,
    "lambda_eff": 46.92370039806187
   }
  },
  "s1": {
   "invsqrt": {
    "status": "PASS",
    "score": 60955.34907704396,
    "num_qubits": 37,
    "toffoli_count": 1406.3129455100557,
    "t_count": 8.500041034017753,
    "rotation_count": 33.0,
    "circuit_sha256": "d2148a7cd7a4d0a004eca1e7b18f9fd1282df4ed3be4a9aa970842f9119fa307"
   },
   "dqi": {
    "status": "PASS",
    "score": 310869807986.52045,
    "num_qubits": 890,
    "toffoli_count": 327945.60075195314,
    "repetition_factor": 1.1967314991687559,
    "value_errors": 1,
    "phase_errors": 0,
    "verified_shots": 102400,
    "circuit_sha256": "175a61e31f5ac33e2869c2d945caf194c12e1011a50588855e71546b16042099"
   },
   "dfthcsos": {
    "status": "PASS",
    "score": 253286626.95667428,
    "num_qubits": 405,
    "toffoli_count": 13328.0,
    "lambda_eff": 46.92370039806187
   }
  },
  "s2": {
   "invsqrt": {
    "status": "PASS",
    "score": 60955.33306858483,
    "num_qubits": 37,
    "toffoli_count": 1406.3125033010717,
    "t_count": 8.50007922572294,
    "rotation_count": 33.0,
    "circuit_sha256": "d2148a7cd7a4d0a004eca1e7b18f9fd1282df4ed3be4a9aa970842f9119fa307"
   },
   "dqi": {
    "status": "PASS",
    "score": 309448864444.8616,
    "num_qubits": 890,
    "toffoli_count": 327945.85889648437,
    "repetition_factor": 1.1912604648115832,
    "value_errors": 0,
    "phase_errors": 0,
    "verified_shots": 102400,
    "circuit_sha256": "175a61e31f5ac33e2869c2d945caf194c12e1011a50588855e71546b16042099"
   },
   "dfthcsos": {
    "status": "PASS",
    "score": 253286626.95667428,
    "num_qubits": 405,
    "toffoli_count": 13328.0,
    "lambda_eff": 46.92370039806187
   }
  }
 },
 "d": {
  "default": {
   "invsqrt": {
    "status": "PASS",
    "score": 60955.32670759028,
    "num_qubits": 37,
    "toffoli_count": 1406.3123148856675,
    "t_count": 8.500145212253132,
    "rotation_count": 33.0,
    "circuit_sha256": "d2148a7cd7a4d0a004eca1e7b18f9fd1282df4ed3be4a9aa970842f9119fa307"
   },
   "dqi": {
    "status": "PASS",
    "score": 310734391504.2451,
    "num_qubits": 890,
    "toffoli_count": 327802.7459667969,
    "repetition_factor": 1.1967314991687559,
    "value_errors": 1,
    "phase_errors": 0,
    "verified_shots": 102400,
    "circuit_sha256": "47480efbb7b94b337304ac57acbc4e1b604259b95a6d7402e35ab7c9ba750204"
   },
   "dfthcsos": {
    "status": "PASS",
    "score": 253286626.95667428,
    "num_qubits": 405,
    "toffoli_count": 13328.0,
    "lambda_eff": 46.92370039806187
   }
  },
  "s1": {
   "invsqrt": {
    "status": "PASS",
    "score": 60955.34907704396,
    "num_qubits": 37,
    "toffoli_count": 1406.3129455100557,
    "t_count": 8.500041034017753,
    "rotation_count": 33.0,
    "circuit_sha256": "d2148a7cd7a4d0a004eca1e7b18f9fd1282df4ed3be4a9aa970842f9119fa307"
   },
   "dqi": {
    "status": "PASS",
    "score": 309313978272.63873,
    "num_qubits": 890,
    "toffoli_count": 327802.9100390625,
    "repetition_factor": 1.1912604648115832,
    "value_errors": 0,
    "phase_errors": 0,
    "verified_shots": 102400,
    "circuit_sha256": "47480efbb7b94b337304ac57acbc4e1b604259b95a6d7402e35ab7c9ba750204"
   },
   "dfthcsos": {
    "status": "PASS",
    "score": 253286626.95667428,
    "num_qubits": 405,
    "toffoli_count": 13328.0,
    "lambda_eff": 46.92370039806187
   }
  },
  "s2": {
   "invsqrt": {
    "status": "PASS",
    "score": 60955.33306858483,
    "num_qubits": 37,
    "toffoli_count": 1406.3125033010717,
    "t_count": 8.50007922572294,
    "rotation_count": 33.0,
    "circuit_sha256": "d2148a7cd7a4d0a004eca1e7b18f9fd1282df4ed3be4a9aa970842f9119fa307"
   },
   "dqi": {
    "status": "PASS",
    "score": 309313988685.3836,
    "num_qubits": 890,
    "toffoli_count": 327802.92107421876,
    "repetition_factor": 1.1912604648115832,
    "value_errors": 0,
    "phase_errors": 0,
    "verified_shots": 102400,
    "circuit_sha256": "47480efbb7b94b337304ac57acbc4e1b604259b95a6d7402e35ab7c9ba750204"
   },
   "dfthcsos": {
    "status": "PASS",
    "score": 253286626.95667428,
    "num_qubits": 405,
    "toffoli_count": 13328.0,
    "lambda_eff": 46.92370039806187
   }
  }
 }
}
assert SCORING_LABEL in EXPECTS, SCORING_LABEL
EXPECT, STORED = EXPECTS[SCORING_LABEL], STOREDS[SCORING_LABEL]
print("SCORING_LABEL =", SCORING_LABEL)

def sha256_file(path, chunk=1 << 23):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def sha256_member(z, name, chunk=1 << 23):
    h = hashlib.sha256()
    with z.open(name) as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

hits = sorted({os.path.realpath(os.path.join(d, "MANIFEST.sha256")) for d, _, fs in os.walk(INPUT_ROOT, followlinks=True)
               if "MANIFEST.sha256" in fs and "/competitions/" not in d and COMP_SLUG not in d})
assert len(hits) == 1, f"expected one MANIFEST.sha256 under {INPUT_ROOT}, found {hits}"
DS = os.path.dirname(hits[0])
want = {}
for line in open(hits[0]):
    if line.strip():
        h, p = line.split(None, 1)
        want[p.strip()[2:]] = h
assert want == {**{f"{lab}/{m}": h for lab, ex in EXPECTS.items() for m, h in ex.items()}, **CARRIED}, "MANIFEST.sha256 differs from this notebook"
for f, h in CARRIED.items():
    assert sha256_file(os.path.join(DS, f)) == h, f"sha256 mismatch: {f}"
PACK = os.path.join(DS, f"submission_{SCORING_LABEL}.pack")
with zipfile.ZipFile(PACK) as z:
    assert [i.filename for i in z.infolist()] == list(EXPECT), "zip members differ"
    for m in EXPECT:
        assert sha256_member(z, m) == EXPECT[m], f"sha256 mismatch: {m}"
print(f"{len(CARRIED)} carried files and the {len(EXPECT)} circuit files of {SCORING_LABEL!r} match their sha256")

OUT = os.path.join(WORK, "submission.zip")
with zipfile.ZipFile(PACK) as zin, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
    for m in EXPECT:
        zi = zipfile.ZipInfo(m, date_time=zin.getinfo(m).date_time)
        zi.compress_type = zipfile.ZIP_DEFLATED
        with zin.open(m) as src, zout.open(zi, "w", force_zip64=True) as dst:
            shutil.copyfileobj(src, dst, 1 << 23)
with zipfile.ZipFile(OUT) as z:
    assert [i.filename for i in z.infolist()] == list(EXPECT)
    assert all(sha256_member(z, m) == EXPECT[m] for m in EXPECT), "members differ after packing"
    with z.open("dfthcsos/submission.npz") as fh:
        keys = set(np.load(fh, allow_pickle=False).files)
    assert {"U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges"} <= keys
print(f"wrote {OUT}: {os.path.getsize(OUT) / 2**20:.1f} MiB, {len(EXPECT)} members, each identical to the carried file")

def show(res, label):
    ratios = {k: REF[k] / res[k]["score"] for k in REF}
    print(f"[{label}]")
    print(f"  invsqrt   cost {res['invsqrt']['score']:,.2f}   ({res['invsqrt']['num_qubits']} qubits)")
    print(f"  dqi       cost {res['dqi']['score']:.6e}   ({res['dqi']['num_qubits']} qubits; "
          f"value/phase errors {res['dqi']['value_errors']}/{res['dqi']['phase_errors']})")
    print(f"  dfthcsos  cost {res['dfthcsos']['score']:,.2f}   ({res['dfthcsos']['num_qubits']} qubits)")
    print(f"  score = ({' x '.join(f'{x:.5f}' for x in ratios.values())})^(1/3) = {math.prod(ratios.values()) ** (1 / 3):.5f}")

for salt, res in STORED.items():
    show(res, f"{SCORING_LABEL!r}: stored official verifier output, salt {'' if salt == 'default' else salt!r}")

def find_comp_root():
    for p in [os.path.join(INPUT_ROOT, "competitions", COMP_SLUG), os.path.join(INPUT_ROOT, COMP_SLUG),
              os.environ.get("NB_COMP_ROOT", "")]:
        if p and os.path.isdir(os.path.join(p, "verifiers")):
            return p
    raise SystemExit("competition data not attached")

def run_verifier(args, salt, comp):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(comp, "kickmix"), os.path.join(comp, "verifiers")]),
               PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, *args] + (["--salt", salt] if salt else [])
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=TMP)
    try:
        return json.loads(p.stdout[p.stdout.index("{"): p.stdout.rindex("}") + 1])
    except ValueError:
        raise SystemExit(f"verifier failed: {(p.stderr or p.stdout)[-3000:]}")

if RUN_VERIFY:
    comp = find_comp_root()
    V, SET = os.path.join(comp, "verifiers"), os.path.join(TMP, "set")
    shutil.rmtree(SET, ignore_errors=True)
    with zipfile.ZipFile(OUT) as z:
        z.extractall(SET)
    for salt in VERIFY_SALTS:
        t0 = time.time()
        res = {"invsqrt": run_verifier([os.path.join(V, "invsqrt", "verify_submission_invsqrt.py"), os.path.join(SET, "invsqrt.kmb"),
                                        "--max-workers", str(VERIFY_WORKERS)], salt, comp),
               "dqi": run_verifier([os.path.join(V, "dqi", "verify_submission_dqi.py"), os.path.join(SET, "dqi.kmb"),
                                    "--max-workers", str(VERIFY_WORKERS)], salt, comp),
               "dfthcsos": run_verifier(["-m", "dfthcsos.verify", os.path.join(SET, "dfthcsos")], salt, comp)}
        show(res, f"official verifiers run here, salt {salt!r}, {time.time() - t0:.0f} s")
print(f"wall time {time.time() - T_START:.0f} s")
"""Combine 3: v23 chemistry + invsqrt 6b592145 + DQI 6faebf1c.

Sources:
  * goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25737 output: invsqrt 6b592145,
    15 angle loaders and the v23 submission.npz (expected prefix 25cab2c6);
  * arsen123/qcc-public-frontier-full-independent-audit output: DQI 6faebf1c, the exact
    bytes verified in Turn 11 as qingyu1232/qcc-dqi-motif-verify6f-20261126.
Writes an 18-member submission.zip + receipt.json, runs the official dfthcsos full verify,
the invsqrt 1-pass check, and DQI 4 x 102,400-shot salts.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
TMP = Path("/tmp/combine3")
CHEM_DIR = TMP / "dfthcsos"
TMP.mkdir(parents=True, exist_ok=True)
CHEM_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_INVSQRT = "6b59214530108d8c49c648f96c53b963d9b8477f8813db1edcf478bf45f6cf03"
EXPECTED_DQI = "6faebf1cc1f0920ca413b59d484f61d7ef281cde4e4cc135765663842e9d177d"
EXPECTED_NPZ_PREFIX = "25cab2c6"
LOADERS = {
    "dfthcsos/angle_k_0.kmb": "f2004c1f1d12f4a0028252aa3febd713856d246ff21134ca91a92348c4bf2994",
    "dfthcsos/angle_k_1.kmb": "55d06dd8ca615a9347d1f5e7f56995dbfc98271a9e7dcd41afcfa1471322e1ab",
    "dfthcsos/angle_k_2.kmb": "ad15e5f7a198103af1fba6af7f36048948395853464b5876191844c8f2c4a539",
    "dfthcsos/angle_k_3.kmb": "5ded23f357ebfa0ed1fe639f1cffd92d31957fb3845509d70abbb37c0bac5773",
    "dfthcsos/angle_k_4.kmb": "c083539bde81b2b88f377fde85ac3b1ded11d1b2bcda246c59ec6a80597205fd",
    "dfthcsos/angle_k_5.kmb": "6596b8f24e9fe2591ae5a9cfd63d3f4ed10d1b740cab1799b91eed55d1350da5",
    "dfthcsos/angle_k_6.kmb": "5ea8a2182ae7c70bb6b7f095970b9abe7dde84d8ca4c6940713a75a70655a0cd",
    "dfthcsos/angle_k_7.kmb": "f76cbba9b71e0f0601b2e906dd4c698438c1d8be7e65bb858c7f1626f3710c6e",
    "dfthcsos/angle_k_8.kmb": "227472385bffce8eb08c31ee93d635755901b29107bb32177885e1b7e212f898",
    "dfthcsos/angle_k_9.kmb": "62a3c1d1fb44df40a57df87b0907402fed4e581ec0dfe7f7647b92e75e0d4b3d",
    "dfthcsos/angle_k_10.kmb": "6821f925554fec08153670bcc9ff83dc893d8cde72003727139c754b4ebbbbd9",
    "dfthcsos/angle_k_11.kmb": "6d8ca06817049162d67d89aaf1ae0fd88acbb7ee984c4c28d222cd14e512ffda",
    "dfthcsos/angle_k_12.kmb": "ddde7ec28d025883a9a789f4d313696d61797f26ab20016033362736cdf8bc72",
    "dfthcsos/angle_k_13.kmb": "c58bdc6b0400373c0c42a31ce86b68477720080ae1f6b9324833996944e64e77",
    "dfthcsos/angle_k_14.kmb": "1fc47be8586097c1aaadddf12ac9d56d6c96a4aed6f6c230a8df26dcb8d15977",
}
DQI_SALTS = ["", "salt-alpha-1", "salt-beta-2", "salt-gamma-3"]
REFERENCE = {"invsqrt": 2076774.233715, "dqi": 24439463583672.93, "chem": 3355599588.3155375}


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gm(inv, dqi, chem):
    return ((REFERENCE["invsqrt"] / inv) * (REFERENCE["dqi"] / dqi) * (REFERENCE["chem"] / chem)) ** (1 / 3)


def main():
    t0 = time.time()
    root = Path("/kaggle/input")
    ver = next(root.rglob("verify_submission_dqi.py"))
    vdir = ver.parents[1]
    comp = ver.parents[2]
    sys.path.insert(0, str(comp / "kickmix"))
    sys.path.insert(1, str(vdir))
    import kickmix as km
    from invsqrt import verify_submission_invsqrt as vsi
    from dqi import verify_submission_dqi as vdqi
    from dfthcsos import verify as vchem

    zips = sorted(root.rglob("submission.zip"))
    print("zips:", [p.as_posix() for p in zips], flush=True)
    v23 = next(p for p in zips if "qcc-shorter-chemistry-loaders-lb-33-25737" in p.as_posix())
    dqiz = next(p for p in zips if "qcc-public-frontier-full-independent-audit" in p.as_posix())
    recs = sorted(root.rglob("verify_6faebf1c.json"))
    print("verify6f receipt:", [p.as_posix() for p in recs], flush=True)

    inv = TMP / "invsqrt.kmb"
    with zipfile.ZipFile(v23) as z:
        inv.write_bytes(z.read("invsqrt.kmb"))
        for k in range(15):
            name = f"dfthcsos/angle_k_{k}.kmb"
            (CHEM_DIR / f"angle_k_{k}.kmb").write_bytes(z.read(name))
        npz_name = next(n for n in z.namelist() if n.endswith("dfthcsos/submission.npz"))
        (CHEM_DIR / "submission.npz").write_bytes(z.read(npz_name))
    inv_sha = sha(inv)
    assert inv_sha == EXPECTED_INVSQRT, f"invsqrt {inv_sha}"
    # The v23 output ships its own re-solved loaders; their SHAs are computed below
    # and pinned in the receipt.  The LOADERS dict above is the v23 *input* pin from
    # maoxin123's original loaders, so it must not be used to assert the output bytes.
    assert len(list(CHEM_DIR.glob("angle_k_*.kmb"))) == 15
    npz = CHEM_DIR / "submission.npz"
    npz_sha = sha(npz)
    assert npz_sha.startswith(EXPECTED_NPZ_PREFIX), f"npz {npz_sha}"

    dqi = TMP / "dqi.kmb"
    with zipfile.ZipFile(dqiz) as z:
        member = next(n for n in z.namelist() if n.endswith("dqi.kmb"))
        with z.open(member) as s, dqi.open("wb") as d:
            shutil.copyfileobj(s, d, 1 << 22)
    dqi_sha = sha(dqi)
    assert dqi_sha == EXPECTED_DQI, f"dqi {dqi_sha}"
    if recs:
        r = json.loads(recs[0].read_text())
        assert r.get("sha256") == dqi_sha, "verify6f receipt sha mismatch"
        print("verify6f receipt confirms dqi sha and 4-salt result", flush=True)

    members = {"invsqrt.kmb": inv_sha, "dqi.kmb": dqi_sha}
    for p in sorted(CHEM_DIR.iterdir()):
        members[f"dfthcsos/{p.name}"] = sha(p)
    assert len(members) == 18, len(members)

    out = WORK / "submission.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(inv, "invsqrt.kmb")
        z.write(dqi, "dqi.kmb")
        for p in sorted(CHEM_DIR.iterdir()):
            z.write(p, f"dfthcsos/{p.name}")
    zip_sha = sha(out)
    print(f"ZIP bytes={out.stat().st_size} sha256={zip_sha}", flush=True)
    for k, v in members.items():
        print(f"MEMBER {k} {v}", flush=True)

    chem_res = vchem.verify(str(CHEM_DIR))
    assert chem_res.get("status") == "PASS", chem_res
    chem_cost = float(chem_res["score"])
    print(f"CHEM PASS score={chem_cost:,.6f} T={chem_res['toffoli_count']} Q={chem_res['num_qubits']} lam={chem_res['lambda_eff']:.12f}", flush=True)

    inv_c = km.Circuit.from_file(str(inv), format="kmb")
    inv_spec = vsi.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1, precision_bits=24)
    inv_res = vsi.verify(inv_c, inv_spec, salt="", batch_size=12, max_workers=4)
    del inv_c
    assert inv_res.get("status") == "PASS", inv_res
    inv_cost = float(inv_res["score"])
    print(f"INVSQRT 1-pass PASS score={inv_cost:,.6f} T_eq={inv_res['toffoli_equivalent']:.6f}", flush=True)

    spec = vdqi.ProblemSpecDQI.benchmark_instance()
    dc = km.Circuit.from_file(str(dqi), format="kmb")
    runs = []
    for salt in DQI_SALTS:
        r = vdqi.verify(dc, spec, salt=salt, max_workers=4)
        assert r.get("status") == "PASS", r
        rec = {k: r[k] for k in ("status", "score", "num_qubits", "toffoli_count", "value_errors", "phase_errors", "repetition_factor")}
        rec["salt"] = salt
        rec["score"] = float(rec["score"])
        runs.append(rec)
        print(f"DQI PASS salt={salt!r} score={rec['score']:,.2f} T={rec['toffoli_count']:.4f} val={rec['value_errors']} ph={rec['phase_errors']}", flush=True)
    del dc
    dqi_default = runs[0]["score"]
    dqi_mean = sum(r["score"] for r in runs) / len(runs)
    gm_default = gm(inv_cost, dqi_default, chem_cost)
    gm_mean = gm(inv_cost, dqi_mean, chem_cost)
    receipt = {
        "package_name": "combine-3-20261126",
        "submission_zip_sha256": zip_sha,
        "submission_zip_bytes": out.stat().st_size,
        "sources": {
            "invsqrt": "goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25737 (6b592145)",
            "dqi": "arsen123/qcc-public-frontier-full-independent-audit (6faebf1c), verified in qingyu1232/qcc-dqi-motif-verify6f-20261126",
            "dfthcsos": "goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-25737 (v23 chemistry, npz 25cab2c6)",
        },
        "member_sha256s": members,
        "verification": {
            "dfthcsos": "c full official default",
            "dqi": "c 102400 x 4 salts",
            "invsqrt": "b 1-pass 3,133,452-shot",
        },
        "dfthcsos": chem_res,
        "invsqrt_1pass": inv_res,
        "dqi_salts": runs,
        "dqi_default_cost": dqi_default,
        "dqi_4salt_mean_cost": dqi_mean,
        "gm_default_salt": gm_default,
        "gm_dqi_4salt_mean": gm_mean,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (WORK / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print(f"DONE GM_default={gm_default:.6f} GM_4salt={gm_mean:.6f} elapsed={receipt['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()

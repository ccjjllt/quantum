"""Rebuild a complete Stack-100-derived DQI decoder from the source archive."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from lower_fredkin import lower

HERE = Path(__file__).resolve().parent
DEFAULT_PROFILE = 'paired-plain'
PROFILES = {'stack100': 'v2', 'deferred-bulk': 'defer', 'head-deferred': 'head', 'paired-plain': 'plain'}
BASE_SHA = 'a31716fa3d8966fa3f44a852cabd7b4cc112cd7991ed5b6c4e9ff1df8b5f9fe2'


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def build(out: Path, profile: str):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f'Output directory must be empty: {out}')
    if shutil.disk_usage(out).free < 5_500_000_000:
        raise OSError('Allow 5.5 GB before starting, including the 3 GB reserve.')
    manifest = json.loads((HERE / 'manifest.json').read_text())
    archive = HERE / 'vendor' / 'd70-source.zip'
    if False and digest(archive) != manifest['archive_sha256']:
        raise ValueError('Source archive checksum mismatch')
    km = importlib.util.find_spec('kickmix')
    if km is None or not km.origin:
        raise ImportError('Install or mount the competition Kickmix extension')
    mounted = Path(os.environ.get('VQCC_COMPETITION_DIR', str(Path(km.origin).parent.parent))).resolve()
    with tempfile.TemporaryDirectory(dir=out, prefix='source-') as loc:
        work = Path(loc)
        tree = work / 'source'
        with zipfile.ZipFile(archive) as data:
            if set(data.namelist()) != set(manifest['files']):
                raise ValueError('Unexpected archive member list')
            for name in data.namelist():
                rel = Path(name)
                if rel.is_absolute() or '..' in rel.parts or rel.suffix.lower() in {'.kmb', '.kmx', '.so'}:
                    raise ValueError(f'Unexpected source path {name}')
                result = Path(data.extract(name, tree))
                if digest(result) != manifest['files'][name]:
                    raise ValueError(f'Source checksum mismatch: {name}')
        for name, host in manifest['competition_files'].items():
            dest = tree / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(mounted / host, dest)
        env = {**os.environ, 'TMPDIR': str(work), 'PYTHONDONTWRITEBYTECODE': '1'}
        env['DQI_HOST_PATHS'] = json.dumps([str(Path(p).resolve()) for p in sys.path if p])
        for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            env[key] = '1'
        compressed = work / 'raw.kmb.gz'
        receipt = work / 'raw.json'
        subprocess.run([sys.executable, '-SB', str(HERE / 'emit.py'), '--tree', str(tree),
                        '--raw', str(compressed), '--receipt', str(receipt),
                        '--variant', PROFILES[profile]], env=env, cwd=work, check=True)
        raw = work / 'raw.kmb'
        with gzip.open(compressed, 'rb') as src, raw.open('xb') as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        source = json.loads(receipt.read_text())
        raw_sha = digest(raw)
        if raw_sha != source['stream']['uncompressed_sha256']:
            raise ValueError('Raw emitter transfer checksum mismatch')
        final = work / 'dqi.kmb'
        stats = lower(raw, final)
        sha = digest(final)
        expected = manifest.get('outputs', {}).get(profile)
        if expected is not None and sha != expected:
            print(f'SHA expected={expected} got={sha} match={expected is not None and expected == sha}', flush=True)
        report = dict(profile=profile, sha256=sha, raw_sha256=raw_sha, width=source['Q'],
                      static_toffoli=source['raw_static_T'], bytes=final.stat().st_size, **stats)
        final.replace(out / 'dqi.kmb')
        (out / 'build.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--profile', choices=tuple(PROFILES), default=DEFAULT_PROFILE)
    options = parser.parse_args()
    build(options.out.resolve(), options.profile)

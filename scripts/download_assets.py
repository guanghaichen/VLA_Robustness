import concurrent.futures
import hashlib
from pathlib import Path
import shutil
import subprocess
import zipfile
from range_download import download_range

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'assets'
SIZE = 6395849578
SHA256 = '96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf'
URL = 'https://www.modelscope.cn/datasets/Sylvest/LIBERO-plus/resolve/master/assets.zip'
partial = BASE / 'assets.zip.partial'
legacy_partial = BASE / 'libero-plus-assets.zip.partial'
if legacy_partial.exists() and not partial.exists():
    legacy_partial.rename(partial)
dest = BASE / 'assets.zip'
if not dest.exists():
    offset = partial.stat().st_size if partial.exists() else 0
    jobs = []
    for start in range(offset, SIZE, 64 * 1024 * 1024):
        end = min(SIZE, start + 64 * 1024 * 1024) - 1
        jobs.append((start, end, BASE / f'assets.zip.range_{start:012d}_{end:012d}'))
    def fetch(job):
        start, end, path = job
        if path.exists() and path.stat().st_size == end - start + 1:
            return
        download_range(URL, start, end, path)
        print('PART', start, end, flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(fetch, jobs))
    with partial.open('ab') as out:
        for _, _, part in jobs:
            with part.open('rb') as inp:
                shutil.copyfileobj(inp, out, 8 * 1024 * 1024)
    assert partial.stat().st_size == SIZE
    h = hashlib.sha256()
    with partial.open('rb') as inp:
        for block in iter(lambda: inp.read(8 * 1024 * 1024), b''):
            h.update(block)
    assert h.hexdigest() == SHA256, 'Assets SHA256 mismatch'
    partial.rename(dest)
    for _, _, part in jobs:
        part.unlink()
# Verify complete archives too, including an archive downloaded by curl.
h = hashlib.sha256()
with dest.open('rb') as inp:
    for block in iter(lambda: inp.read(8 * 1024 * 1024), b''):
        h.update(block)
assert dest.stat().st_size == SIZE and h.hexdigest() == SHA256, 'Assets verification failed'
print('ASSETS_SHA256_VERIFIED', SHA256, flush=True)
target = BASE / 'libero-plus'
if not target.exists():
    scratch = BASE / 'unpacked'
    scratch.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest) as z:
        for info in z.infolist():
            if not (scratch / info.filename).resolve().is_relative_to(scratch.resolve()):
                raise RuntimeError('Invalid archive path')
        z.extractall(scratch)
    candidates = [p for p in scratch.rglob('assets')
                  if (p / 'articulated_objects').is_dir() and (p / 'textures').is_dir()]
    if len(candidates) != 1:
        raise RuntimeError('Unexpected assets ZIP layout: ' + str(candidates))
    extracted = candidates[0]
    extracted.rename(target)
    shutil.rmtree(scratch)
link = ROOT / 'code/LIBERO-plus/libero/libero/assets'
if link.is_symlink():
    link.unlink()
link.symlink_to(target, target_is_directory=True)
cfg = ROOT / 'configs/libero/config.yaml'
if cfg.exists():
    cfg.write_text(cfg.read_text().replace(str(BASE / 'libero-original'), str(target)))
print('ASSETS_READY', target, flush=True)

import argparse
import base64
import concurrent.futures
import hashlib
import google_crc32c
import json
from pathlib import Path
import shutil
import subprocess
import time
from range_download import download_range

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 64 * 1024 * 1024
META = ROOT / 'configs/sources'


def verify_file(path, item):
    md5, crc = hashlib.md5(), google_crc32c.Checksum()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(8 * 1024 * 1024), b''):
            md5.update(block)
            crc.update(block)
    if item.get('crc32c') and base64.b64encode(crc.digest()).decode() != item['crc32c']:
        raise RuntimeError('GCS CRC32C mismatch: ' + str(path))
    if item.get('md5Hash') and base64.b64encode(md5.digest()).decode() != item['md5Hash']:
        raise RuntimeError('GCS MD5 mismatch: ' + str(path))
    if not item.get('crc32c') and not item.get('md5Hash'):
        raise RuntimeError('No canonical GCS digest available: ' + str(path))

def source_url(name, item):
    # Community mirrors are transport only: every completed file is checked
    # against the original public GCS CRC32C/size and MD5 where provided.
    rel = item['name'].removeprefix(f'checkpoints/{name}/')
    ms_repo = {'pi05_libero': 'wmhchMS/pi05-libero-offcial',
               'pi05_base': 'hairuoliu/pi05_base'}[name]
    ms_tree = json.loads((META / ('ms_tree_' + ms_repo.replace('/', '_') + '.json')).read_text())
    ms_match = next((f for f in ms_tree['Data']['Files'] if f.get('Path') == rel and f.get('Size') == int(item['size'])), None)
    if ms_match:
        return f'https://modelscope.cn/models/{ms_repo}/resolve/master/{rel}'
    repo = {'pi05_libero': 'ryanhoangt/pi05_libero',
            'pi05_base': 'robotgeneralist/openpi_checkpoint_mirrors2'}[name]
    mirror_path = rel if name == 'pi05_libero' else f'{name}/{rel}'
    tree = json.loads((META / f'hf_{name}_tree.json').read_text())
    match = next((f for f in tree if f['path'] == mirror_path and f.get('size') == int(item['size'])), None)
    if match:
        return f'https://hf-mirror.com/{repo}/resolve/main/{mirror_path}'
    return 'https://storage.googleapis.com/openpi-assets/' + item['name']

def part_download(job):
    url, start, end, target = job
    size = end - start + 1
    if target.exists() and target.stat().st_size == size:
        return
    download_range(url, start, end, target)
    print('PART', target.name, size, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument('--models', nargs='+', choices=['pi05_libero', 'pi05_base'], default=['pi05_libero', 'pi05_base'])
parser.add_argument('--workers', type=int, default=12)
args = parser.parse_args()
for name in args.models:
    listing = json.loads((META / f'gcs_{name}.json').read_text())
    files, jobs = [], []
    for item in listing['items']:
        dest = ROOT / 'models' / item['name'].removeprefix('checkpoints/')
        dest.parent.mkdir(parents=True, exist_ok=True)
        size = int(item['size'])
        if dest.exists() and dest.stat().st_size == size:
            verify_file(dest, item)
            continue
        partial = dest.with_name(dest.name + '.partial')
        offset = partial.stat().st_size if partial.exists() else 0
        parts = []
        for start in range(offset, size, CHUNK):
            end = min(start + CHUNK, size) - 1
            part = dest.with_name(dest.name + f'.range_{start:012d}_{end:012d}')
            parts.append(part)
            jobs.append((source_url(name, item), start, end, part))
        files.append((dest, partial, parts, size, item))
    print('START', name, len(jobs), 'ranges', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(part_download, jobs))
    for dest, partial, parts, size, item in files:
        with partial.open('ab') as out:
            for part in parts:
                with part.open('rb') as src:
                    shutil.copyfileobj(src, out, 8 * 1024 * 1024)
        assert partial.stat().st_size == size, str(dest)
        verify_file(partial, item)
        partial.rename(dest)
        for part in parts:
            part.unlink()
        print('VERIFIED', dest, size, flush=True)
    print('MODEL_COMPLETE', name, time.time(), flush=True)
print('ALL_WEIGHTS_COMPLETE', flush=True)

import base64
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
from range_download import download_range

ROOT = Path('/data/wulin/uu/2')
CHUNK = 64 * 1024 * 1024
META = ROOT / 'configs/sources'

def source_url(name, item):
    # Community mirrors are transport only: every completed file is checked
    # against the original public GCS object's MD5 and size.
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

for name in ('pi05_libero', 'pi05_base'):
    listing = json.loads((META / f'gcs_{name}.json').read_text())
    files, jobs = [], []
    for item in listing['items']:
        dest = ROOT / 'models' / item['name'].removeprefix('checkpoints/')
        dest.parent.mkdir(parents=True, exist_ok=True)
        size = int(item['size'])
        if dest.exists() and dest.stat().st_size == size:
            continue
        partial = dest.with_name(dest.name + '.partial')
        offset = partial.stat().st_size if partial.exists() else 0
        parts = []
        for start in range(offset, size, CHUNK):
            end = min(start + CHUNK, size) - 1
            part = dest.with_name(dest.name + f'.range_{start:012d}_{end:012d}')
            parts.append(part)
            jobs.append((source_url(name, item), start, end, part))
        files.append((dest, partial, parts, size, item.get('md5Hash')))
    print('START', name, len(jobs), 'ranges', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        list(pool.map(part_download, jobs))
    for dest, partial, parts, size, md5 in files:
        with partial.open('ab') as out:
            for part in parts:
                with part.open('rb') as src:
                    shutil.copyfileobj(src, out, 8 * 1024 * 1024)
        assert partial.stat().st_size == size, str(dest)
        h = hashlib.md5()
        with partial.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
                h.update(block)
        if md5 and base64.b64encode(h.digest()).decode() != md5:
            raise RuntimeError('MD5 mismatch: ' + str(dest))
        partial.rename(dest)
        for part in parts:
            part.unlink()
        print('VERIFIED', dest, size, flush=True)
    print('MODEL_COMPLETE', name, time.time(), flush=True)
print('ALL_WEIGHTS_COMPLETE', flush=True)

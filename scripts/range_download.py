"""Resumable ranged transfers; retain bytes when slow connections drop."""
from pathlib import Path
import time
import urllib.error
import urllib.request

REQUEST_BYTES = 8 * 1024 * 1024

def download_range(url, start, end, target):
    target = Path(target)
    size = end - start + 1
    if target.exists() and target.stat().st_size == size:
        return
    tmp = target.with_name(target.name + '.tmp')
    if tmp.exists() and tmp.stat().st_size > size:
        tmp.unlink()
    failures = 0
    while not tmp.exists() or tmp.stat().st_size < size:
        offset = tmp.stat().st_size if tmp.exists() else 0
        first = start + offset
        last = min(end, first + REQUEST_BYTES - 1)
        request = urllib.request.Request(url, headers={
            'Range': f'bytes={first}-{last}', 'User-Agent': 'uu-research-resource-setup/1.0'})
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                if response.status == 200 and first == 0 and last == end:
                    # Git-backed small files can ignore Range and return the
                    # complete object with HTTP 200. Accept only exact EOF.
                    body = response.read(size + 1)
                    if len(body) != size:
                        raise RuntimeError(f'Unexpected full-object size for {url}')
                    tmp.write_bytes(body)
                    continue
                if response.status != 206:
                    raise RuntimeError(f'Expected HTTP 206, got {response.status}: {url} range {first}-{last}')
                content_range = response.headers.get('Content-Range', '')
                if not content_range.startswith(f'bytes {first}-'):
                    raise RuntimeError(f'Wrong Content-Range: {content_range}')
                left = last - first + 1
                with tmp.open('ab') as out:
                    while left:
                        block = response.read(min(left, 256 * 1024))
                        if not block:
                            raise OSError('Interrupted response')
                        out.write(block)
                        left -= len(block)
            failures = 0
        except (OSError, urllib.error.URLError) as exc:
            failures += 1
            if failures >= 20:
                raise RuntimeError(f'Transfer failed: {target}: {exc}') from exc
            time.sleep(min(failures, 5))
    assert tmp.stat().st_size == size, str(target)
    tmp.rename(target)

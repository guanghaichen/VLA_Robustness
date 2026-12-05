"""Cache only the source arrays needed to match and render official LIBERO replays."""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import io
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from threading import Lock
import time
from urllib.parse import quote

import requests
from urllib3.exceptions import HTTPError

from v32.official_libero import DATASET, EPISODES, METADATA_SHA256, REVISION, SUITE_FOLDERS, OfficialLibero
from v32.shards import sha256


RAW_DATASET = "yifengzhu-hf/LIBERO-datasets"
RAW_REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
ACTION_COLUMNS = ("episode_index", "task_index", "frame_index", "actions")


class RangePacer:
    """Pause all download workers when the mirror limits requests."""

    def __init__(self):
        self.lock = Lock()
        self.resume_at = self.pace_until = self.next_request = 0.0

    def wait(self):
        while True:
            with self.lock:
                now = time.monotonic()
                available_at = max(self.resume_at, self.next_request)
                if now >= available_at:
                    self.next_request = now + (0.2 if now < self.pace_until else 0.0)
                    return
            time.sleep(available_at - now)

    def pause(self, delay):
        with self.lock:
            now = time.monotonic()
            if now >= self.resume_at:
                print("SOURCE_RATE_LIMIT waiting", round(delay), "seconds", flush=True)
            self.resume_at = max(self.resume_at, now + delay)
            self.pace_until = self.resume_at + 120


RANGE_PACER = RangePacer()


def retry_delay(value, attempt):
    if value:
        try:
            return max(1, int(value))
        except ValueError:
            try:
                return max(1, parsedate_to_datetime(value).timestamp() - time.time())
            except (TypeError, ValueError):
                pass
    return min(180, 15 * 2**attempt)


@dataclass(frozen=True)
class Source:
    repository: str
    revision: str
    path: str
    length: int
    checksum: str

    def url(self, endpoint):
        return f"{endpoint}/datasets/{self.repository}/resolve/{self.revision}/{quote(self.path)}"


def list_sources(endpoint, repository, revision):
    url = f"{endpoint}/api/datasets/{repository}/revision/{revision}?blobs=true"
    response = requests.get(url, timeout=(10, 30))
    response.raise_for_status()
    metadata = response.json()
    if metadata["sha"] != revision:
        raise ValueError(f"Unexpected Hugging Face revision for {repository}")
    sources = {}
    for entry in metadata["siblings"]:
        path = entry["rfilename"]
        parts = PurePosixPath(path)
        if parts.is_absolute() or ".." in parts.parts:
            raise ValueError(f"Invalid source path: {path}")
        lfs = entry.get("lfs", {})
        sources[path] = Source(repository, revision, path, entry["size"], lfs.get("sha256", entry["blobId"]))
    return sources


class RangeFile(io.RawIOBase):
    """Read a bounded set of validated byte ranges from a pinned source file."""

    def __init__(self, endpoint, source, *, block_size, max_bytes):
        self.url = source.url(endpoint)
        self.size = source.length
        self.block_size = block_size
        self.max_bytes = max_bytes
        self.position = self.bytes_received = self.requests = 0
        self.cache = OrderedDict()
        self.session = requests.Session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = (0, self.position, self.size)[whence] + offset
        if position < 0:
            raise ValueError("Negative source seek")
        self.position = position
        return position

    def close(self):
        self.session.close()
        super().close()

    def readinto(self, buffer):
        view = memoryview(buffer).cast("B")
        count = min(len(view), max(self.size - self.position, 0))
        offset = 0
        while offset < count:
            start = self.position // self.block_size * self.block_size
            block = self._block(start)
            index = self.position - start
            size = min(count - offset, len(block) - index)
            view[offset:offset + size] = block[index:index + size]
            self.position += size
            offset += size
        return count

    def _block(self, start):
        if start in self.cache:
            self.cache.move_to_end(start)
            return self.cache[start]
        stop = min(start + self.block_size, self.size) - 1
        size = stop - start + 1
        if self.bytes_received + size > self.max_bytes:
            raise OSError("Source exceeded its partial-read budget")
        for attempt in range(8):
            try:
                RANGE_PACER.wait()
                headers = {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}
                with self.session.get(self.url, headers=headers, stream=True, timeout=(10, 30)) as response:
                    if response.status_code == 429:
                        RANGE_PACER.pause(retry_delay(response.headers.get("Retry-After"), attempt))
                        if attempt < 7:
                            continue
                    content_range = response.headers.get("Content-Range")
                    if response.status_code != 206 or content_range != f"bytes {start}-{stop}/{self.size}":
                        raise OSError(f"Unexpected partial response {response.status_code} {content_range}")
                    block = response.raw.read(size + 1)
                    if len(block) != size:
                        raise OSError(f"Partial response returned {len(block)} bytes; expected {size}")
                break
            except (requests.RequestException, HTTPError, OSError) as error:
                if attempt == 7:
                    raise OSError(f"Cannot read {start}-{stop} from {self.url}") from error
                time.sleep(min(30, 2**attempt))
        self.requests += 1
        self.bytes_received += len(block)
        self.cache[start] = block
        if len(self.cache) > 64:
            self.cache.popitem(last=False)
        return block


def temporary_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent)
    os.close(fd)
    return Path(filename)


def save_json(path, data):
    temporary = temporary_file(path)
    try:
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def cache_metadata(endpoint, sources, downloaded, destination):
    for name, digest in METADATA_SHA256.items():
        relative = f"meta/{name}"
        output = destination / relative
        if output.is_file() and sha256(output) == digest:
            continue
        local = downloaded / relative
        if local.is_file():
            raw = local.read_bytes()
        else:
            response = requests.get(sources[relative].url(endpoint), timeout=(10, 30))
            response.raise_for_status()
            raw = response.content
        temporary = temporary_file(output)
        try:
            temporary.write_bytes(raw)
            if sha256(temporary) != digest:
                raise ValueError(f"Pinned LIBERO metadata checksum differs: {relative}")
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def cache_actions(endpoint, source, local_root, destination):
    import pyarrow.parquet as pq

    output = destination / source.path
    checksum = {b"opoa_source_revision": source.revision.encode(), b"opoa_source_checksum": source.checksum.encode()}
    if output.is_file():
        schema = pq.ParquetFile(output).schema_arrow
        if schema.names == list(ACTION_COLUMNS) and schema.metadata == checksum:
            return 0, 0, False
    local = local_root / source.path
    network_bytes = requests_count = 0
    if local.is_file():
        if local.stat().st_size != source.length or sha256(local) != source.checksum:
            raise ValueError(f"Local official source does not match the pinned file: {local}")
        data = pq.ParquetFile(local).read(columns=ACTION_COLUMNS, use_threads=False)
    else:
        with RangeFile(endpoint, source, block_size=64*1024, max_bytes=4*1024**2) as reader:
            data = pq.ParquetFile(reader).read(columns=ACTION_COLUMNS, use_threads=False)
            network_bytes, requests_count = reader.bytes_received, reader.requests
    data = data.select(ACTION_COLUMNS).replace_schema_metadata(checksum)
    temporary = temporary_file(output)
    try:
        pq.write_table(data, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return network_bytes, requests_count, True


def cache_states(endpoint, source, destination):
    import h5py

    output = destination / source.path
    if output.is_file():
        with h5py.File(output) as existing:
            if existing.attrs.get("opoa_source_checksum") == source.checksum:
                return 0, 0, False
    temporary = temporary_file(output)
    try:
        with RangeFile(endpoint, source, block_size=128*1024, max_bytes=128*1024**2) as reader:
            with h5py.File(reader, "r") as original, h5py.File(temporary, "w") as copy:
                group = copy.create_group("data")
                for name, demo in original["data"].items():
                    sample = group.create_group(name)
                    for field in ("actions", "states"):
                        sample.create_dataset(field, data=demo[field][()], compression="gzip")
                copy.attrs["opoa_source_revision"] = source.revision
                copy.attrs["opoa_source_checksum"] = source.checksum
            totals = reader.bytes_received, reader.requests, True
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return totals


def run_phase(name, sources, workers, operation):
    total_bytes = total_requests = written = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(operation, source): source.path for source in sources}
        for index, future in enumerate(as_completed(jobs), 1):
            try:
                network_bytes, requests_count, created = future.result()
            except Exception as error:
                for job in jobs:
                    job.cancel()
                raise RuntimeError(f"Source cache failed at {jobs[future]}") from error
            total_bytes += network_bytes
            total_requests += requests_count
            written += created
            if index == 1 or index % 50 == 0 or index == len(sources):
                print("SOURCE_CACHE", name, f"{index}/{len(sources)}", f"{total_bytes / 2**20:.1f} MiB", flush=True)
    return dict(files=len(sources), created=written, network_bytes=total_bytes, requests=total_requests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloaded", type=Path, required=True, help="Existing full LeRobot dataset, if available.")
    parser.add_argument("--official-out", type=Path, required=True)
    parser.add_argument("--raw-out", type=Path, required=True)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument("--metadata-endpoint", help="Optional endpoint used only for repository metadata.")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if len({p.resolve() for p in (args.downloaded, args.official_out, args.raw_out)}) != 3:
        parser.error("Use dedicated paths for the original data and each cache")
    endpoint = args.endpoint.rstrip("/")
    metadata_endpoint = (args.metadata_endpoint or endpoint).rstrip("/")
    official_files = list_sources(metadata_endpoint, DATASET, REVISION)
    raw_files = list_sources(metadata_endpoint, RAW_DATASET, RAW_REVISION)
    cache_metadata(endpoint, official_files, args.downloaded, args.official_out)
    official = OfficialLibero(args.official_out)
    parquet = [official_files[official.parquet(episode).relative_to(official.root).as_posix()]
               for episode in range(EPISODES)]
    raw = [source for path, source in sorted(raw_files.items())
           if PurePosixPath(path).parent.as_posix() in SUITE_FOLDERS.values() and path.endswith("_demo.hdf5")]
    if len(raw) != 40:
        raise ValueError(f"Expected 40 pinned raw task files, received {len(raw)}")
    results = dict(
        official_dataset=DATASET, official_revision=REVISION, raw_dataset=RAW_DATASET, raw_revision=RAW_REVISION,
        official=run_phase("official-actions", parquet, args.workers,
                           lambda source: cache_actions(endpoint, source, args.downloaded, args.official_out)),
        raw=run_phase("original-states-actions", raw, min(args.workers, 8),
                      lambda source: cache_states(endpoint, source, args.raw_out)),
    )
    save_json(args.official_out / "source_cache.json", results)
    print("SOURCE_CACHE_READY", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()

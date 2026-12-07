"""Verify the transferred official LIBERO split and its locked assets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from v32.official_libero import check_official_coverage
from v32.shards import load_fields, sha256, shard_file_state
from v32.train_runtime import write_json


def verify(root, reference=None):
    data = root / "data/opoa_v32/official_mix"
    source = reference or root / "configs/source_sha256.json"
    expected = json.loads(source.read_text())
    manifest_path = data / "manifest.json"
    raw = manifest_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected["manifest_sha256"]:
        raise ValueError(f"Official manifest digest differs at {manifest_path}")
    manifest = json.loads(raw)
    if not manifest.get("official_coverage"):
        raise ValueError("Expected the official mixed train split")
    check_official_coverage(manifest)
    for name, checksum in expected["assets"].items():
        if sha256(root / name) != checksum:
            raise ValueError(f"Asset checksum differs: {name}")

    def verify_shard(record):
        path = data / record["path"]
        state = shard_file_state(path)
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Training shard checksum differs: {path}")
        fields = load_fields(path)
        if any(len(value) != record["rows"] for value in fields.values()):
            raise ValueError(f"Inconsistent row count: {path}")
        if state != shard_file_state(path):
            raise RuntimeError(f"Training shard changed during verification: {path}")
        return record["rows"], (record["path"], state)

    rows = 0
    file_states = {}
    with ThreadPoolExecutor(max_workers=4) as threads:
        for idx, (count, receipt) in enumerate(threads.map(verify_shard, manifest["shards"]), 1):
            rows += count
            path, state = receipt
            file_states[path] = state
            if idx % 512 == 0:
                print(f"A100_DATA_VERIFIED_SHARDS {idx}", flush=True)
    if rows != len(manifest["samples"]):
        raise ValueError(f"Training shards contain {rows} rows, expected {len(manifest['samples'])}")
    result = dict(manifest_sha256=digest, frames=rows, shards=len(manifest["shards"]), scales=manifest["scales"])
    pending = data / ".a100_verified.partial"
    pending.write_text(json.dumps(result, indent=2) + "\n")
    pending.replace(data / "a100_verified.json")
    write_json(data / "a100_verified_file_states.json", dict(manifest_sha256=digest, file_states=file_states))
    print("A100_DATA_VERIFIED", json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    verify(args.root.resolve(), args.reference)

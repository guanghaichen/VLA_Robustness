"""Read V3.2 row-addressable arrays and compatible pilot archives."""

import hashlib

import numpy as np


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_fields(path):
    if path.suffix == ".npy":
        rows = np.load(path, mmap_mode="r", allow_pickle=False)
        if rows.ndim != 1 or rows.dtype.names is None:
            raise ValueError(f"Expected V3.2 structured rows in {path}")
        return {name: rows[name] for name in rows.dtype.names}
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as rows:
            return {name: rows[name] for name in rows.files}
    raise ValueError(f"Unsupported V3.2 shard format: {path}")

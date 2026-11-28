"""Transfer only changed BF16 inference parameters; verify every reconstructed leaf."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import pyarrow  # noqa: F401; must precede Orbax/OpenPI native imports
from flax import traverse_util
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import orbax.checkpoint as ocp
from openpi.models import model

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=['export', 'import'])
parser.add_argument('--base', type=Path, default=ROOT/'models/pi05_libero')
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--bundle', type=Path, required=True)
args = parser.parse_args()
base_path = args.base.resolve()
checkpoint = args.checkpoint.resolve()
bundle = args.bundle.resolve()

def load(path):
    tree = model.restore_params(path/'params', restore_type=np.ndarray, dtype=jnp.bfloat16)
    return traverse_util.flatten_dict(tree)

def bits(array):
    value = np.asarray(array)
    assert str(value.dtype) == 'bfloat16', value.dtype
    return np.ascontiguousarray(value).view(np.uint16)

def digest(array):
    return hashlib.sha256(bits(array).tobytes()).hexdigest()

print('LOADING_BASE', base_path, flush=True)
base = load(base_path)
if args.mode == 'export':
    if bundle.exists():
        raise SystemExit('Choose a new bundle directory')
    bundle.mkdir(parents=True)
    print('LOADING_SOURCE', checkpoint, flush=True)
    source = load(checkpoint)
    updates, entries = {}, []
    for n, (path, array) in enumerate(sorted(source.items())):
        changed = path not in base or not np.array_equal(bits(array), bits(base[path]))
        entry = dict(path=list(path), shape=list(array.shape), sha256=digest(array))
        if changed:
            key = f'leaf_{n:05d}'
            updates[key] = bits(array)
            entry['update'] = key
        entries.append(entry)
    np.savez_compressed(bundle/'updates.npz', **updates)
    shutil.copytree(checkpoint/'assets', bundle/'assets')
    assets = {str(f.relative_to(bundle/'assets')): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in sorted((bundle/'assets').rglob('*')) if f.is_file()}
    manifest = dict(format='openpi-bf16-inference-delta-v1', source_checkpoint=str(checkpoint),
                    base_name=base_path.name, precision='bfloat16', optimizer_state=False,
                    entries=entries, assets_sha256=assets,
                    updates_sha256=hashlib.sha256((bundle/'updates.npz').read_bytes()).hexdigest(),
                    changed_leaves=len(updates), total_leaves=len(entries))
    (bundle/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('DELTA_EXPORTED', len(updates), len(entries), (bundle/'updates.npz').stat().st_size, flush=True)
else:
    if checkpoint.exists():
        raise SystemExit('Choose a new destination checkpoint directory')
    manifest = json.loads((bundle/'manifest.json').read_text())
    assert manifest['format'] == 'openpi-bf16-inference-delta-v1'
    assert manifest['base_name'] == base_path.name
    assert hashlib.sha256((bundle/'updates.npz').read_bytes()).hexdigest() == manifest['updates_sha256']
    for name, sha in manifest['assets_sha256'].items():
        file = (bundle/'assets'/name).resolve()
        assert file.is_relative_to(bundle/'assets')
        assert hashlib.sha256(file.read_bytes()).hexdigest() == sha
    restored = {}
    with np.load(bundle/'updates.npz', allow_pickle=False) as updates:
        for entry in manifest['entries']:
            path = tuple(entry['path'])
            array = updates[entry['update']].view(ml_dtypes.bfloat16).reshape(entry['shape']) if 'update' in entry else base[path]
            assert list(array.shape) == entry['shape'] and digest(array) == entry['sha256'], path
            restored[path] = array
    checkpoint.mkdir(parents=True)
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(checkpoint/'params', {'params': traverse_util.unflatten_dict(restored)})
    shutil.copytree(bundle/'assets', checkpoint/'assets')
    # Read the saved Orbax artifact back: prove inference parameters survived serialization.
    saved = load(checkpoint)
    assert set(saved) == set(restored)
    for entry in manifest['entries']:
        path = tuple(entry['path'])
        assert digest(saved[path]) == entry['sha256'], path
    report = dict(source_checkpoint=manifest['source_checkpoint'], checkpoint=str(checkpoint),
                  all_inference_parameters_equal=True, verified_leaves=len(saved),
                  precision='bfloat16', optimizer_state=False,
                  note='Inference-only reconstruction; retain the 3090 original for training resume.')
    (checkpoint/'IMPORT_PROVENANCE.json').write_text(json.dumps(report, indent=2)+'\n')
    print('DELTA_IMPORTED_ALL_PARAMETERS_VERIFIED', json.dumps(report), flush=True)

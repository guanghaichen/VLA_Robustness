"""Generate host-local LIBERO paths and apply documented upstream fixes."""
import hashlib
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for name in ('data', 'logs', 'results', 'tmp', 'configs/local'):
    (ROOT / name).mkdir(parents=True, exist_ok=True)
for repo, cfg, assets in [('LIBERO', 'libero_original', ROOT / 'code/LIBERO/libero/libero/assets'),
                          ('LIBERO-plus', 'libero', ROOT / 'assets/libero-plus')]:
    base = ROOT / 'code' / repo / 'libero/libero'
    if not base.is_dir():
        continue
    folder = ROOT / 'configs' / cfg
    folder.mkdir(exist_ok=True)
    values = dict(benchmark_root=base, bddl_files=base/'bddl_files', init_states=base/'init_files',
                  datasets=ROOT/'data', assets=assets)
    # JSON-quoted scalars are valid YAML and handle paths with spaces.
    (folder/'config.yaml').write_text(''.join(k+': '+json.dumps(str(v))+'\n' for k,v in values.items()))
    file = base / 'benchmark/__init__.py'
    text = file.read_text()
    text = text.replace('torch.load(init_states_path)', 'torch.load(init_states_path, weights_only=False)')
    file.write_text(text)
    if repo == 'LIBERO-plus' and assets.is_dir():
        link = base/'assets'
        if link.is_symlink():
            link.unlink()
        if not link.exists():
            link.symlink_to(assets, target_is_directory=True)
train = ROOT/'code/openpi/scripts/train.py'
if train.exists():
    text = train.read_text()
    if '\nimport os\n' not in text:
        text = text.replace('import logging\n', 'import logging\nimport os\n', 1)
    old = 'jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))'
    new = 'jax.config.update("jax_compilation_cache_dir", os.environ.get("JAX_COMPILATION_CACHE_DIR", str(epath.Path("~/.cache/jax").expanduser())))'
    train.write_text(text.replace(old,new))
# Wand expects MAGICK_HOME/lib and a .so link on Ubuntu 24.04 (ABI .so.7).
system = ROOT/'assets/system'
lib = system/'usr/lib/x86_64-linux-gnu'
if lib.is_dir():
    if not (system/'lib').exists():
        (system/'lib').symlink_to('usr/lib/x86_64-linux-gnu',target_is_directory=True)
    for stem in ('libMagickWand-6.Q16', 'libMagickCore-6.Q16'):
        versions = sorted(lib.glob(stem+'.so.*.*.*'))
        if versions and not (lib/(stem+'.so')).exists():
            (lib/(stem+'.so')).symlink_to(versions[-1].name)
# Finish the tokenizer download only after checking the canonical manifest.
partial = ROOT/'cache/openpi/big_vision/paligemma_tokenizer.model.partial'
meta = ROOT/'configs/sources/tokenizer_metadata.json'
if partial.exists() and meta.exists():
    info = json.loads(meta.read_text())
    assert partial.stat().st_size == int(info['size'])
    assert base64.b64encode(hashlib.md5(partial.read_bytes()).digest()).decode() == info['md5Hash']
    partial.rename(partial.with_suffix(''))
print('HOST_CONFIGURED', ROOT)

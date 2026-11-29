import importlib.metadata as md
import json
import os
import platform
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import torch
from wand.image import Image
import openpi
import libero
import libero.libero as libero_core

root = Path(os.environ.get('UU_ROOT', Path(__file__).resolve().parents[1]))
packages = ['openpi', 'libero', 'lerobot', 'jax', 'jaxlib', 'torch', 'numpy', 'mujoco', 'robosuite', 'wand', 'scikit-image']
def package_version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        if name == 'libero':
            repo = Path(libero_core.__file__).resolve().parents[2]
            return 'source@' + __import__('subprocess').check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        raise

result = {'python': sys.version, 'executable': sys.executable, 'host': platform.node(),
          'packages': {name: package_version(name) for name in packages},
          'jax_devices': [str(x) for x in jax.devices()],
          'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
          'libero_import': libero_core.__file__, 'openpi_import': openpi.__file__}
pins = json.loads((root / 'configs/simulation_versions.json').read_text())['packages']
for name, version in pins.items():
    assert md.version(name) == version, (name, md.version(name), version)
result['simulation_version_policy'] = pins
assert any(x.platform == 'gpu' for x in jax.devices()), 'JAX GPU backend unavailable'
a = jnp.ones((128, 128), dtype=jnp.bfloat16)
b = jax.jit(lambda x: x @ x)(a)
assert np.isfinite(np.asarray(b)).all()
with Image(width=2, height=2) as im:
    assert im.width == 2
result['jax_bfloat16_matmul_ok'] = True
result['wand_native_library_ok'] = True
(root / 'results/environment.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))

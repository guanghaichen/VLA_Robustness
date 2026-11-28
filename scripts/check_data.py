import json
import jax
import numpy as np
from openpi.training import data_loader
from uu_config import ROOT, get_config, use_subset

use_subset()
cfg = get_config()
loader = data_loader.create_data_loader(cfg, shuffle=True)
obs, actions = next(iter(loader))
shapes = {'images': {k: list(v.shape) for k, v in obs.images.items()},
          'state': list(obs.state.shape), 'tokens': list(obs.tokenized_prompt.shape),
          'actions': list(actions.shape)}
assert tuple(actions.shape) == (1, 10, 32)
assert np.isfinite(np.asarray(actions)).all()
result = {'real_data_batch_ok': True, 'shapes': shapes,
          'selected_episodes': json.loads((ROOT / 'configs/train_episodes.json').read_text())}
(ROOT / 'results/data_check.json').write_text(json.dumps(result, indent=2) + '\n')
print('UU_DATA_CHECK_OK', json.dumps(result), flush=True)

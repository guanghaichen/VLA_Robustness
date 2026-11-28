import json
from pathlib import Path
import time

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from uu_config import ROOT

dataset = LeRobotDataset('physical-intelligence/libero',
    root=ROOT / 'data/lerobot/physical-intelligence/libero', episodes=[0])
sample = dataset[0]
request = {'observation/image': sample['image'].numpy(),
           'observation/wrist_image': sample['wrist_image'].numpy(),
           'observation/state': sample['state'].numpy(),
           'prompt': str(sample['task'])}
client = WebsocketClientPolicy('127.0.0.1', 8002)
start = time.perf_counter()
actions = np.asarray(client.infer(request)['actions'])
assert actions.shape == (10, 7) and np.isfinite(actions).all()
result = {'websocket_ok': True, 'action_shape': list(actions.shape),
          'seconds': time.perf_counter() - start,
          'source': 'real LIBERO demonstration episode 0', 'actions': actions.tolist()}
(ROOT / 'results/websocket_check.json').write_text(json.dumps(result, indent=2) + '\n')
print('UU_WEBSOCKET_OK', json.dumps({k: v for k, v in result.items() if k != 'actions'}))

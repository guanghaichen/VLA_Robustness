import argparse
import dataclasses
import json
import logging
from pathlib import Path

import jax
from scripts import train
from uu_config import ROOT, get_config, use_subset

parser = argparse.ArgumentParser()
parser.add_argument('--steps', type=int, default=20)
parser.add_argument('--exp-name', default='smoke')
parser.add_argument('--init', choices=['pi05_base', 'pi05_libero'], default='pi05_base')
parser.add_argument('--resume', action='store_true')
parser.add_argument('--batch-size', type=int, default=1)
parser.add_argument('--warmup-steps', type=int, default=5)
parser.add_argument('--learning-rate', type=float, default=1e-4)
parser.add_argument('--save-interval', type=int, default=None)
args = parser.parse_args()
logging.basicConfig(level=logging.INFO)
config = get_config(steps=args.steps, exp_name=args.exp_name, init=args.init,
                    resume=args.resume, batch_size=args.batch_size,
                    warmup_steps=args.warmup_steps, learning_rate=args.learning_rate,
                    save_interval=args.save_interval)
use_subset()
print('UU_JAX_DEVICES', jax.devices(), flush=True)
assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU is required'
(ROOT / 'logs' / f'train_{args.exp_name}_args.json').write_text(json.dumps(vars(args), indent=2) + '\n')
train.main(config)
print('UU_TRAIN_COMPLETE', config.checkpoint_dir, flush=True)

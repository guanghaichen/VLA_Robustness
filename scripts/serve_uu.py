import argparse
import logging

# Load Arrow before Orbax/OpenPI native modules on this host.
import pyarrow  # noqa: F401

from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config
from uu_config import ROOT, get_config

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', default=str(ROOT / 'models/pi05_libero'))
parser.add_argument('--lora', action='store_true')
parser.add_argument('--host', default='127.0.0.1')
parser.add_argument('--port', type=int, default=8002)
args = parser.parse_args()
logging.basicConfig(level=logging.INFO)
cfg = get_config() if args.lora else config.get_config('pi05_libero')
policy = policy_config.create_trained_policy(cfg, args.checkpoint)
websocket_policy_server.WebsocketPolicyServer(policy=policy, host=args.host,
    port=args.port, metadata=policy.metadata).serve_forever()

import concurrent.futures
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--full', action='store_true', help='Download every episode, retaining the smoke selection.')
args = parser.parse_args()
DEST = ROOT / 'data/lerobot/physical-intelligence/libero'
BASE = 'https://hf-mirror.com/datasets/physical-intelligence/libero/resolve/main/'

def fetch(rel):
    out = DEST / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size:
        return out
    temp = out.with_name(out.name + '.partial')
    subprocess.run(['curl', '-fL', '--silent', '--show-error', '--connect-timeout', '20', '--retry', '5', '-C', '-', BASE + rel, '-o', str(temp)], check=True)
    temp.rename(out)
    print('DOWNLOADED', rel, out.stat().st_size, flush=True)
    return out

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(fetch, ['meta/info.json', 'meta/tasks.jsonl', 'meta/episodes.jsonl', 'meta/stats.json']))
episodes = [json.loads(s) for s in (DEST / 'meta/episodes.jsonl').read_text().splitlines()]
selected = {}
for ep in episodes:
    for task in ep['tasks']:
        selected.setdefault(task, ep['episode_index'])
ids = sorted(set(selected.values()))
(ROOT / 'configs/train_episodes.json').write_text(json.dumps(ids, indent=2) + '\n')
(ROOT / 'data/README-subset.txt').write_text('Source: physical-intelligence/libero (LeRobot v2.0), one genuine demonstration per task.\nThis subset is for pipeline validation, not a converged model or benchmark claim.\nEpisodes: ' + json.dumps(ids) + '\n')
print('SELECTED', len(ids), ids, flush=True)
info = json.loads((DEST / 'meta/info.json').read_text())
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    download_ids = [ep['episode_index'] for ep in episodes] if args.full else ids
    list(pool.map(fetch, [info['data_path'].format(episode_chunk=i // info['chunks_size'], episode_index=i) for i in download_ids]))
print('DATASET_COMPLETE', flush=True)

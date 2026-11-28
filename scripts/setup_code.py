"""Fetch or check pinned upstream repositories without overwriting local edits."""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--repos', nargs='+', choices=['openpi','LIBERO','LIBERO-plus'],
                    default=['openpi','LIBERO','LIBERO-plus'])
parser.add_argument('--check-only', action='store_true')
args = parser.parse_args()
pins = json.loads((ROOT/'configs/upstream.json').read_text())
for name in args.repos:
    pin, folder = pins[name], ROOT/'code'/name
    if not (folder/'.git').exists():
        if args.check_only:
            raise SystemExit(f'Missing source repository: {folder}')
        folder.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git','clone','--no-checkout',pin['url'],str(folder)],check=True,
                       env=dict(os.environ,GIT_LFS_SKIP_SMUDGE='1'))
        subprocess.run(['git','-C',str(folder),'checkout','--detach',pin['commit']],check=True)
    head = subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True).strip()
    if head != pin['commit']:
        raise SystemExit(f'{name}: expected {pin["commit"]}, found {head}; inspect local changes before switching versions.')
    print('UPSTREAM_PIN_OK',name,head,flush=True)

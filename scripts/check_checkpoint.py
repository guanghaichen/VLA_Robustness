"""Create or verify an inference checkpoint file manifest (params + assets)."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('checkpoint', type=Path)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--expected', type=Path)
args = parser.parse_args()
root = args.checkpoint.resolve()
assert (root/'params/_METADATA').is_file(), 'Missing Orbax parameters'
assert any((root/'assets').rglob('norm_stats.json')), 'Missing normalization statistics'
files = {}
for folder in ('params', 'assets'):
    for file in sorted((root/folder).rglob('*')):
        if file.is_file():
            with file.open('rb') as src:
                sha = hashlib.file_digest(src, 'sha256').hexdigest()
            files[str(file.relative_to(root))] = dict(size=file.stat().st_size, sha256=sha)
result = dict(checkpoint=str(root), files=files, total_bytes=sum(v['size'] for v in files.values()),
              has_optimizer_state=(root/'train_state').is_dir())
if args.expected:
    expected = json.loads(args.expected.read_text())
    assert files == expected['files'], 'Checkpoint files differ from source manifest'
    result['source_manifest_verified'] = True
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(result, indent=2)+'\n')
print('CHECKPOINT_VERIFIED', len(files), result['total_bytes'], root, flush=True)

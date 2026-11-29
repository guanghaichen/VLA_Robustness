"""Run the full LIBERO-Plus benchmark after an original LIBERO run finishes."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')


def verify_original(out):
    summary = json.loads((out / 'summary.json').read_text())
    if not (summary['complete'] and summary['full_libero_2000']
            and summary['total'] == 2000 and summary['errors'] == 0):
        raise ValueError('Original LIBERO has no complete and valid 2,000-episode summary')
    expected = {(suite, task, trial) for suite in ORIGINAL_SUITES
                for task in range(10) for trial in range(50)}
    successes = 0
    with (out / 'episodes.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            key = (row['suite'], row['task_index'], row['trial_index'])
            if key not in expected or row['error'] is not None or row['initial_state_index'] != row['trial_index']:
                raise ValueError(f'Duplicate, unexpected or invalid original LIBERO rollout: {key}')
            expected.remove(key)
            successes += row['success']
    if expected or summary['successes'] != successes:
        raise ValueError('Original LIBERO journal and summary are inconsistent')
    return successes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    original, out = args.after.resolve(), args.out.resolve()
    local = ROOT / 'configs/local'
    with (local / 'libero_plus_queue.lock').open('a') as queue_lock:
        fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(parents=True, exist_ok=True)
        state_path = out / 'queue.json'
        command = ['bash', str(ROOT / 'scripts/eval_libero_plus_benchmark.sh'), '--out', str(out), '--resume']
        state = {'pid': os.getpid(), 'after': str(original), 'out': str(out), 'command': command,
                 'created_at': datetime.now().astimezone().isoformat()}

        def update(status, **fields):
            state.update(status=status, updated_at=datetime.now().astimezone().isoformat(), **fields)
            tmp = state_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(state, indent=2) + '\n')
            tmp.replace(state_path)
            print('PLUS_QUEUE', json.dumps(state), flush=True)

        update('waiting_for_original_libero')
        # The existing original runner holds this lock through its final write.
        with (local / 'libero_benchmark.lock').open('a') as original_lock:
            fcntl.flock(original_lock, fcntl.LOCK_EX)
            try:
                successes = verify_original(original)
            except (OSError, ValueError, KeyError) as exc:
                update('blocked_by_original_libero', error=str(exc))
                raise
            with subprocess.Popen(command, cwd=ROOT) as child:
                update('running', original_libero_successes=successes, eval_pid=child.pid)
                exit_code = child.wait()
            update('complete' if not exit_code else 'plus_interrupted', eval_exit_code=exit_code)
            if exit_code:
                raise SystemExit(exit_code)


if __name__ == '__main__':
    main()

"""Run one LIBERO-Plus rollout per published selected variant."""
import argparse
from collections import Counter
import contextlib
import fcntl
import hashlib
from importlib import metadata
import io
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

import pyarrow  # noqa: F401: load before Orbax native libraries
import jax
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi.policies import policy_config
from openpi.training import config as openpi_config
from eval_libero_benchmark import ROOT, SUITES, atomic_json, model_observation, verified_weights

SUITE_COUNTS = dict(zip(SUITES, (2402, 2518, 2591, 2519), strict=True))
CATEGORIES = (
    'Background Textures', 'Camera Viewpoints', 'Language Instructions', 'Light Conditions',
    'Objects Layout', 'Robot Initial States', 'Sensor Noise',
)
TOTAL = sum(SUITE_COUNTS.values())
SETTLE = 10
REPLAN = 5
DENOISE = 10


def published_cases(classification):
    suites, cases = {}, []
    for suite_name, count in SUITE_COUNTS.items():
        with contextlib.redirect_stdout(io.StringIO()):
            suite = benchmark.get_benchmark(suite_name)(task_order_index=0)
        entries = classification[suite_name]
        by_name = {entry['name']: entry for entry in entries}
        assert len(suite.tasks) == len(entries) == len(by_name) == count, suite_name
        suites[suite_name] = suite
        for index, task in enumerate(suite.tasks):
            item = by_name[task.name]
            assert item['id'] == index + 1 and item['category'] in CATEGORIES, (suite_name, item)
            cases.append(dict(item, suite=suite_name, task_index=index))
    assert len(cases) == TOTAL and sum(c['category'] == 'Camera Viewpoints' for c in cases) == 1599
    return suites, cases


def read_journal(path, cases):
    if not path.exists():
        return []
    with path.open('rb+') as stream:
        rows = []
        while raw := stream.readline():
            if not raw.endswith(b'\n'):
                pending = path.with_name(f'interrupted_line_{time.time_ns()}.json')
                pending.write_bytes(raw)
                stream.truncate(stream.tell() - len(raw))
                break
            row = json.loads(raw)
            case = cases[len(rows)]
            assert all(row[key] == value for key, value in case.items()), row
            assert row['error'] is None and row['trial_index'] == 0
            assert row['action_shape'] == [10, 7] and 1 <= row['steps'] <= SUITES[row['suite']]
            assert row['policy_calls'] == math.ceil(row['steps'] / REPLAN)
            assert isinstance(row['success'], bool)
            rows.append(row)
    return rows


def rollout(case, suite, policy, seed, check_stop, attach_geometry=None):
    # Each variant is an independent published case. Seed any stochastic
    # reset and sensor augmentation before construction of its environment.
    random.seed(seed)
    np.random.seed(seed)
    index = case['task_index']
    initial = np.asarray(suite.get_task_init_states(index)[0])
    assert initial.ndim == 1 and np.isfinite(initial).all(), case
    camera_options = {'camera_depths': True} if attach_geometry is not None else {}
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(index),
                             camera_heights=256, camera_widths=256, **camera_options)
    try:
        env.seed(seed)
        env.reset()
        obs = env.set_init_state(initial)
        for _ in range(SETTLE):
            obs, _, _, _ = env.step([0.] * 6 + [-1.])
        # The selected BDDL includes the published rewrite for Language cases.
        # Task.language in this fork can append camera/robot metadata.
        prompt = env.language_instruction
        assert isinstance(prompt, str) and prompt.strip(), case
        plan, timings, geometry_stats = [], [], []
        for step in range(1, SUITES[case['suite']] + 1):
            check_stop()
            if not plan:
                element = model_observation(obs, prompt)
                tick = time.monotonic()
                if attach_geometry is not None:
                    geometry_stats.append(attach_geometry(element, env, obs))
                actions = np.asarray(policy.infer(element)['actions'])
                timings.append(time.monotonic() - tick)
                assert actions.shape == (10, 7) and np.isfinite(actions).all(), case
                plan = actions[:REPLAN].tolist()
            obs, _, done, _ = env.step(plan.pop(0))
            if done:
                break
        result = dict(case, prompt=prompt, trial_index=0, initial_state_index=0, success=bool(done),
                      steps=step, action_shape=[10, 7], policy_calls=len(timings),
                      inference_seconds=timings, error=None,
                      initial_state_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
                      policy_rng_after=np.asarray(jax.random.key_data(policy._rng)).tolist())
        if attach_geometry is not None:
            result['geometry_per_policy_call'] = geometry_stats
        return result
    finally:
        env.close()


def metrics(rows, cases, split):
    expected = Counter(split(c) for c in cases)
    completed = Counter(split(r) for r in rows)
    successes = Counter(split(r) for r in rows if r['success'])
    return {key: {'planned': count, 'completed': completed[key], 'successes': successes[key],
                  'success_rate': successes[key] / completed[key] if completed[key] else None}
            for key, count in sorted(expected.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--policy', choices=('official', 'F', 'G'), default='official')
    parser.add_argument('--checkpoint', type=Path, help='Required for F and G. Defaults to the official checkpoint.')
    parser.add_argument('--category', choices=('all', 'camera'), default='all',
                        help='All 10,030 variants, or the 1,599 published Camera Viewpoints variants.')
    parser.add_argument('--max-cases', type=int, help='Evaluate a prefix of the selected cases for a smoke run.')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    use_geometry = args.policy in ('F', 'G')
    if use_geometry and args.checkpoint is None:
        parser.error('--policy F and G require --checkpoint')
    if use_geometry:
        from v32 import inference as f_policy
    assert os.environ.get('UU_BENCHMARK') == 'libero_plus', 'Use the Plus shell entry point'
    plus = ROOT / 'code/LIBERO-plus/libero/libero'
    assert Path(benchmark.__file__).resolve().parent == (plus / 'benchmark').resolve()
    classification_path = plus / 'benchmark/task_classification.json'
    classification_bytes = classification_path.read_bytes()
    suites, cases = published_cases(json.loads(classification_bytes))
    if args.category == 'camera':
        cases = [case for case in cases if case['category'] == 'Camera Viewpoints']
    if args.max_cases is not None:
        if not 1 <= args.max_cases <= len(cases):
            parser.error('--max-cases must fit within the selected cases')
        cases = cases[:args.max_cases]
    planned = len(cases)
    pins = json.loads((ROOT / 'configs/simulation_versions.json').read_text())['packages']
    versions = {name: metadata.version(name) for name in [*pins, 'jax', 'jaxlib', 'torch', 'pillow',
                                                          'scikit-image', 'wand', 'opencv-python']}
    for name, version in pins.items():
        assert versions[name] == version, (name, versions[name], version)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / 'configs/local/libero_plus_eval.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    checkpoint = (args.checkpoint or ROOT / 'models/pi05_libero').resolve()
    source_paths = [Path(__file__), ROOT / 'scripts/eval_libero_benchmark.py',
                    plus / 'benchmark/__init__.py', plus / 'envs/env_wrapper.py']
    protocol = {
        'packages': versions, 'python': sys.version, 'seed_each_environment': args.seed,
        'policy_rng': 'JAX key 0 at suite start, then continuous within suite; restored on resume',
        'trials_per_variant': 1, 'initial_state_index': 0, 'task_order_index': 0,
        'settle_steps': SETTLE, 'replan_steps': REPLAN, 'denoise_steps': DENOISE,
        'step_limits': SUITES, 'render_resolution': 256, 'policy_resolution': 224,
        'image_rotation_degrees': 180, 'resize': 'OpenPI PIL bilinear resize_with_pad',
        'prompt': 'language_instruction from the BDDL actually loaded, including Language rewrites',
        'policy_config': 'pi05_libero', 'checkpoint': str(checkpoint), 'videos': False,
        'classification_sha256': hashlib.sha256(classification_bytes).hexdigest(),
        'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in source_paths},
        'upstream_commits': {name: subprocess.check_output(
            ['git', '-C', str(ROOT / 'code' / name), 'rev-parse', 'HEAD'], text=True).strip()
            for name in ('openpi', 'LIBERO-plus')},
    }
    if args.category != 'all':
        protocol['category_filter'] = args.category
        protocol['policy_rng'] = 'JAX key 0 at suite start, then continuous across selected camera cases; restored on resume'
    if args.max_cases is not None:
        protocol['max_cases'] = args.max_cases
    if use_geometry:
        run, model_protocol, _ = f_policy.checkpoint_protocol(checkpoint, expected_group=args.policy)
        protocol.update(policy_config=run['format'], v32_checkpoint=model_protocol,
                        depth='same simulator observation as RGB')
        for name in ('pointmap.py', 'inference.py', 'full_model.py', 'model.py'):
            rel = f'scripts/v32/{name}'
            protocol['code_sha256'][rel] = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if args.policy == 'G':
            for name in ('attention.py', 'parameters.py'):
                rel = f'scripts/v4/{name}'
                protocol['code_sha256'][rel] = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    config = out / 'run_config.json'
    if config.exists():
        assert args.resume, 'Use --resume for an existing output directory'
        assert json.loads(config.read_text())['protocol'] == protocol, 'Resume protocol mismatch'
        assert json.loads((out / 'selected_tasks.json').read_text()) == cases
    else:
        atomic_json(out / 'selected_tasks.json', cases)
        atomic_json(config, {'protocol': protocol, 'project_commit': subprocess.check_output(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()})
    journal = out / 'episodes.jsonl'
    rows = read_journal(journal, cases)
    previous = len(rows)
    started = time.monotonic()
    case = None

    def progress(status):
        elapsed = time.monotonic() - started
        remaining = (planned-len(rows))*elapsed/(len(rows)-previous) if len(rows) > previous else None
        state = {'status': status, 'completed_episodes': len(rows), 'planned_episodes': planned,
                 'successes': sum(row['success'] for row in rows),
                 'estimated_remaining_seconds': remaining, 'elapsed_session_seconds': elapsed,
                 'per_suite': metrics(rows, cases, lambda c: c['suite']),
                 'per_category': metrics(rows, cases, lambda c: c['category'])}
        atomic_json(out / 'progress.json', state)
        print('PLUS_PROGRESS', json.dumps(state, ensure_ascii=False), flush=True)
        return state

    stop = False

    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True

    def check_stop():
        if stop:
            raise KeyboardInterrupt('Stop requested; resume reruns the uncommitted case')

    signal.signal(signal.SIGTERM, request_stop)
    try:
        if previous < planned:
            progress('verifying_weights')
            if not use_geometry:
                verified_weights(checkpoint, out)
            assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU required'
            atomic_json(out / 'environment.json', {'python': sys.version, 'packages': {
                d.metadata['Name']: d.version for d in metadata.distributions() if d.metadata['Name']},
                'gpu': subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                                '--format=csv,noheader'], text=True).strip()})
            if use_geometry:
                policy = f_policy.create_policy(ROOT, checkpoint, num_steps=DENOISE)
            else:
                policy = policy_config.create_trained_policy(openpi_config.get_config('pi05_libero'),
                                                              checkpoint, sample_kwargs={'num_steps': DENOISE})
            attach_geometry = f_policy.attach_geometry if use_geometry else None
            last_suite = rows[-1]['suite'] if rows else None
            if rows:
                policy._rng = jax.random.wrap_key_data(np.array(rows[-1]['policy_rng_after'], dtype=np.uint32))
            progress('running')
            with journal.open('a', encoding='utf-8') as stream:
                for case in cases[previous:]:
                    check_stop()
                    suite = case['suite']
                    if suite != last_suite:
                        policy._rng = jax.random.key(0)
                        last_suite = suite
                    tick = time.monotonic()
                    row = rollout(case, suites[suite], policy, args.seed, check_stop, attach_geometry)
                    row['wall_seconds'] = time.monotonic() - tick
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                    rows.append(row)
                    if len(rows) == previous + 1 or len(rows) % 25 == 0:
                        progress('running')
        assert len(read_journal(journal, cases)) == planned
        summary = progress('complete')
        summary.update(complete=True, errors=0, total=planned, full_libero_plus_10030=planned == TOTAL,
                       full_camera_benchmark=args.category == 'camera' and planned == 1599,
                       success_rate=summary['successes'] / planned,
                       macro_category_success_rate=np.mean(
                           [row['success_rate'] for row in summary['per_category'].values()]).item(),
                       per_difficulty=metrics(rows, cases, lambda c: str(c['difficulty_level'])),
                       per_category_difficulty=metrics(
                           rows, cases, lambda c: f"{c['category']}/{c['difficulty_level']}"),
                       per_suite_category=metrics(rows, cases, lambda c: f"{c['suite']}/{c['category']}"))
        atomic_json(out / 'summary.json', summary)
    except BaseException as exc:
        atomic_json(out / 'interruption.json', {'error': repr(exc), 'case': case, 'completed': len(rows)})
        progress('interrupted')
        raise


if __name__ == '__main__':
    main()

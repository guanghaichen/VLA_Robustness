"""Original LIBERO evaluation with 50 initial states per task and task-boundary resume.

Control and preprocessing follow the pinned OpenPI examples/libero/main.py.
The policy is loaded once and a fresh policy RNG stream is used per suite.
"""
import argparse
import base64
import fcntl
import hashlib
import importlib.metadata as metadata
import json
import logging
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

import pyarrow  # noqa: F401: load before Orbax native libraries
import imageio.v2 as imageio
import google_crc32c
import jax
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi.policies import policy_config
from openpi.training import config as openpi_config
from openpi_client import image_tools

ROOT = Path(__file__).resolve().parents[1]
SUITES = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def append_json(path, data):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(data, ensure_ascii=False) + '\n')
        stream.flush()


def random_states(policy):
    state = np.random.get_state()
    return {'numpy': [state[0], state[1].tolist(), state[2], state[3], state[4]],
            'python': random.getstate(),
            'policy': np.asarray(jax.random.key_data(policy._rng)).tolist()}


def restore_states(policy, data):
    state = data['numpy']
    np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), state[2], state[3], state[4]))
    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, list) else value
    random.setstate(tuples(data['python']))
    policy._rng = jax.random.wrap_key_data(np.asarray(data['policy'], dtype=np.uint32))


def model_observation(obs, prompt):
    def image(key):
        im = np.ascontiguousarray(obs[key][::-1, ::-1])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(im, 224, 224))
    quat = np.asarray(obs['robot0_eef_quat']).copy()
    quat[3] = np.clip(quat[3], -1., 1.)
    den = np.sqrt(1. - quat[3] * quat[3])
    axis = np.zeros(3) if math.isclose(den, 0.) else quat[:3] * (2. * math.acos(quat[3])) / den
    return {'observation/image': image('agentview_image'),
            'observation/wrist_image': image('robot0_eye_in_hand_image'),
            'observation/state': np.concatenate((obs['robot0_eef_pos'], axis, obs['robot0_gripper_qpos'])),
            'prompt': str(prompt)}


def verified_weights(checkpoint, out):
    manifest = ROOT / 'configs/sources/gcs_pi05_libero.json'
    items = json.loads(manifest.read_text())['items']
    verified = []
    for item in items:
        relative = item['name'].removeprefix('checkpoints/pi05_libero/')
        file = checkpoint / relative
        assert file.stat().st_size == int(item['size']), file
        md5, crc = hashlib.md5(), google_crc32c.Checksum()
        with file.open('rb') as source:
            for block in iter(lambda: source.read(8*1024*1024), b''):
                md5.update(block)
                crc.update(block)
        digest = base64.b64encode(md5.digest()).decode()
        crc_digest = base64.b64encode(crc.digest()).decode()
        # GCS composite objects expose CRC32C but have no canonical MD5.
        assert crc_digest == item['crc32c'], file
        if item.get('md5Hash'):
            assert digest == item['md5Hash'], file
        verified.append({'file': relative, 'size': file.stat().st_size, 'computed_md5': digest,
                         'md5_verified': bool(item.get('md5Hash')), 'crc32c': crc_digest, 'crc32c_verified': True})
    atomic_json(out / 'weights_verification.json', {'source': 'gs://openpi-assets/checkpoints/pi05_libero',
        'all_verified': True, 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(), 'files': verified})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--policy', choices=('official', 'F', 'G'), default='official')
    parser.add_argument('--checkpoint', type=Path, help='Required for F and G. Defaults to the official checkpoint.')
    parser.add_argument('--suites', default=','.join(SUITES))
    parser.add_argument('--trials-per-task', type=int, default=50)
    parser.add_argument('--max-tasks', type=int, default=10)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--video-mode', choices=['all', 'failure-and-first', 'none'], default='none')
    args = parser.parse_args()
    use_geometry = args.policy in ('F', 'G')
    if use_geometry and args.checkpoint is None:
        parser.error('--policy F and G require --checkpoint')
    if use_geometry:
        from v32 import inference as f_policy
    suites = args.suites.split(',')
    if len(set(suites)) != len(suites) or any(s not in SUITES for s in suites):
        parser.error('Select unique suites from ' + ','.join(SUITES))
    if not 1 <= args.trials_per_task <= 50 or not 1 <= args.max_tasks <= 10:
        parser.error('Trials must be 1..50 and tasks must be 1..10')
    if os.environ.get('UU_BENCHMARK') != 'libero':
        parser.error('Use eval_libero_benchmark.sh to select original LIBERO')
    import libero.libero as imported_libero
    assert Path(imported_libero.__file__).resolve().parent == (ROOT/'code/LIBERO/libero/libero').resolve()
    versions = {n: metadata.version(n) for n in ['mujoco', 'robosuite', 'numpy', 'jax', 'jaxlib', 'torch', 'pillow']}
    pins = json.loads((ROOT/'configs/simulation_versions.json').read_text())['packages']
    for name, version in pins.items():
        assert metadata.version(name) == version, (name, metadata.version(name), version)
    out, checkpoint = args.out.resolve(), (args.checkpoint or ROOT / 'models/pi05_libero').resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / '.lock').open('w')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    global_lock = (ROOT/'configs/local/libero_benchmark.lock').open('w')
    fcntl.flock(global_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = {'checkpoint': str(checkpoint), 'policy_config': 'pi05_libero', 'suites': suites,
        'trials_per_task': args.trials_per_task, 'max_tasks': args.max_tasks, 'numpy_seed_per_suite': args.seed,
        'python_seed_per_suite': args.seed, 'environment_seed_per_task': args.seed,
        'policy_rng_seed_per_suite': 0, 'policy_rng_continues_between_episodes': True,
        'settle_steps': 10, 'replan_steps': 5, 'denoise_steps': 10, 'action_horizon': 10,
        'action_dimension': 7, 'step_limits': {s: SUITES[s] for s in suites},
        'render_resolution': 256, 'policy_resolution': 224, 'image_rotation_degrees': 180,
        'resize': 'OpenPI PIL bilinear resize_with_pad', 'prompt': 'original LIBERO Task.language',
        'initial_states': 'first N supplied states, indexed 0..N-1', 'task_order_index': 0,
        'video_mode': args.video_mode, 'packages': versions,
        'resume_unit': 'whole task; partial attempts are retained but excluded from final results'}
    source_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if use_geometry:
        run, model_protocol, _ = f_policy.checkpoint_protocol(checkpoint, expected_group=args.policy)
        protocol.update(policy_config=run['format'], v32_checkpoint=model_protocol,
                        depth='same simulator observation as RGB',
                        v32_code_sha256={name: hashlib.sha256((ROOT / 'scripts/v32' / name).read_bytes()).hexdigest()
                                         for name in ('pointmap.py', 'inference.py', 'full_model.py', 'model.py')})
        if args.policy == 'G':
            protocol['v4_code_sha256'] = {name: hashlib.sha256((ROOT / 'scripts/v4' / name).read_bytes()).hexdigest()
                                          for name in ('attention.py', 'parameters.py')}
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode() + source_digest.encode()).hexdigest()
    config_file = out / 'run_config.json'
    if config_file.exists():
        if not args.resume:
            raise SystemExit('Output exists; use a fresh directory or explicit --resume')
        original = json.loads(config_file.read_text())
        assert original['protocol_signature'] == signature, 'Resume protocol/code/package mismatch'
        if (out/'summary.json').exists():
            summary = json.loads((out/'summary.json').read_text())
            if summary['complete']:
                print('BENCHMARK_ALREADY_COMPLETE', json.dumps(summary), flush=True)
                return
    else:
        if args.resume:
            raise SystemExit('No run_config.json found to resume')
        commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
        upstream = {name: subprocess.check_output(['git','-C',str(ROOT/'code'/name),'rev-parse','HEAD'], text=True).strip()
                    for name in ['openpi', 'LIBERO']}
        atomic_json(config_file, {'protocol': protocol, 'protocol_signature': signature,
            'script_sha256': source_digest, 'project_commit': commit, 'upstream_commits': upstream,
            'python': sys.version, 'executable': sys.executable, 'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'reference': 'OpenPI 215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/main.py'})
    completed = {}
    for suite_name in suites:
        for task_index in range(args.max_tasks):
            done = out / suite_name / f'task_{task_index:02d}' / 'complete.json'
            if done.exists():
                task_result = json.loads(done.read_text())
                assert len(task_result['episodes']) == args.trials_per_task
                assert [r['trial_index'] for r in task_result['episodes']] == list(range(args.trials_per_task))
                completed[(suite_name, task_index)] = task_result
    rows = [r for task in completed.values() for r in task['episodes']]
    journal = out / 'episodes.jsonl'
    if journal.exists():
        history = out/'history'
        history.mkdir(exist_ok=True)
        journal.rename(history/f'episodes_before_resume_{time.time_ns()}.jsonl')
    journal.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    planned = len(suites) * args.max_tasks * args.trials_per_task
    baseline_count, started = len(rows), time.monotonic()

    def progress(status='running'):
        elapsed = time.monotonic() - started
        result = {'status': status, 'completed_episodes': len(rows), 'planned_episodes': planned,
            'successes': sum(r['success'] for r in rows), 'elapsed_session_seconds': elapsed,
            'completed_tasks': len(completed), 'planned_tasks': len(suites)*args.max_tasks,
            'per_suite': {s: {'completed': sum(r['suite']==s for r in rows),
                             'successes': sum(r['suite']==s and r['success'] for r in rows)} for s in suites}}
        newly_done = len(rows) - baseline_count
        result['estimated_remaining_seconds'] = elapsed / newly_done * (planned-len(rows)) if newly_done else None
        atomic_json(out/'progress.json', result)
        return result

    try:
        progress('verifying_weights')
        if not use_geometry:
            verified_weights(checkpoint, out)
            print('OFFICIAL_WEIGHTS_VERIFIED', flush=True)
        assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU required'
        atomic_json(out/'environment.json', {'python': sys.version, 'packages':
            {d.metadata['Name']: d.version for d in metadata.distributions() if d.metadata['Name']},
            'gpu': subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total',
                                           '--format=csv,noheader'],text=True).strip()})
        print('LOADING_POLICY', args.policy, jax.devices(), flush=True)
        if use_geometry:
            policy = f_policy.create_policy(ROOT, checkpoint, num_steps=10)
        else:
            policy = policy_config.create_trained_policy(openpi_config.get_config('pi05_libero'), checkpoint,
                                                          sample_kwargs={'num_steps': 10})
    except BaseException as exc:
        progress('interrupted')
        atomic_json(out/'interruption.json', {'error': repr(exc), 'stage': 'startup'})
        raise
    print('POLICY_LOADED', args.policy, flush=True)
    stop_requested = False
    def interrupt(signum, frame):
        # Raising inside a JAX GC callback can be swallowed by the callback.
        # Exit only from explicit Python checkpoints in the rollout loop.
        nonlocal stop_requested
        stop_requested = True
    def check_stop():
        if stop_requested:
            raise KeyboardInterrupt('Stop requested; partial task retained for replay')
    signal.signal(signal.SIGTERM, interrupt)
    try:
        for suite_name in suites:
            check_stop()
            np.random.seed(args.seed)
            random.seed(args.seed)
            policy._rng = jax.random.key(0)
            suite = benchmark.get_benchmark_dict()[suite_name](task_order_index=0)
            assert suite.n_tasks == 10
            previous_state = None
            missing_seen = False
            for task_index in range(args.max_tasks):
                check_stop()
                key = (suite_name, task_index)
                if key in completed:
                    assert not missing_seen, 'Non-prefix completed tasks cannot preserve reference RNG order'
                    previous_state = completed[key]['random_states_after_task']
                    continue
                missing_seen = True
                if previous_state is not None:
                    restore_states(policy, previous_state)
                task = suite.get_task(task_index)
                states = suite.get_task_init_states(task_index)
                assert len(states) >= args.trials_per_task, (suite_name, task_index, len(states))
                task_dir = out / suite_name / f'task_{task_index:02d}'
                task_dir.mkdir(parents=True, exist_ok=True)
                attempts = list(task_dir.glob('attempt_*'))
                attempt_dir = task_dir/f'attempt_{len(attempts):03d}'
                attempt_dir.mkdir()
                atomic_json(attempt_dir/'task_config.json', {'suite': suite_name, 'task_index': task_index,
                    'name': task.name, 'prompt': task.language, 'states_available': len(states),
                    'selected_initial_states_sha256': hashlib.sha256(np.asarray(states[:args.trials_per_task]).tobytes()).hexdigest(),
                    'random_states_before_environment': random_states(policy)})
                bddl = Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
                camera_options = {'camera_depths': True} if use_geometry else {}
                env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256,
                                         **camera_options)
                task_rows = []
                try:
                    env.seed(args.seed)
                    for trial in range(args.trials_per_task):
                        check_stop()
                        episode_start = time.monotonic()
                        env.reset()
                        obs = env.set_init_state(states[trial])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.] * 6 + [-1.])
                        plan, latencies, frames, geometry_stats = [], [], [], []
                        success, first_actions = False, None
                        for step in range(1, SUITES[suite_name] + 1):
                            check_stop()
                            if args.video_mode != 'none':
                                frames.append(np.ascontiguousarray(obs['agentview_image'][::-1, ::-1]))
                            if not plan:
                                element = model_observation(obs, task.language)
                                tick = time.perf_counter()
                                if use_geometry:
                                    geometry_stats.append(f_policy.attach_geometry(element, env, obs))
                                actions = np.asarray(policy.infer(element)['actions'])
                                latencies.append(time.perf_counter()-tick)
                                assert actions.shape == (10,7) and np.isfinite(actions).all(), actions
                                if first_actions is None:
                                    first_actions = actions.tolist()
                                plan = list(actions[:5])
                            obs, _, done, _ = env.step(plan.pop(0).tolist())
                            if done:
                                success = True
                                break
                        video = None
                        if frames and (args.video_mode == 'all' or not success or trial == 0):
                            folder = attempt_dir/'videos'
                            folder.mkdir(exist_ok=True)
                            target = folder/f'trial_{trial:02d}_{"success" if success else "failure"}.mp4'
                            imageio.mimwrite(target, frames, fps=10)
                            video = str(target.relative_to(out))
                        row = {'suite': suite_name, 'task_index': task_index, 'task_name': task.name,
                            'trial_index': trial, 'initial_state_index': trial, 'prompt': task.language,
                            'success': success, 'steps': step, 'max_steps': SUITES[suite_name],
                            'policy_calls': len(latencies), 'inference_seconds': latencies,
                            'action_shape': [10,7], 'first_actions': first_actions,
                            'wall_seconds': time.monotonic()-episode_start, 'error': None,
                            'video': video, 'attempt': str(attempt_dir.relative_to(out))}
                        if use_geometry:
                            row['geometry_per_policy_call'] = geometry_stats
                        task_rows.append(row)
                        rows.append(row)
                        append_json(attempt_dir/'episodes.jsonl', row)
                        append_json(journal, row)
                        state = progress()
                        if len(rows) % 10 == 0:
                            print('BENCHMARK_PROGRESS', json.dumps(state), flush=True)
                except BaseException as exc:
                    atomic_json(attempt_dir/'interruption.json', {'error': repr(exc), 'completed_trials': len(task_rows)})
                    raise
                finally:
                    env.close()
                previous_state = random_states(policy)
                task_result = {'suite': suite_name, 'task_index': task_index,
                    'episodes': task_rows, 'random_states_after_task': previous_state,
                    'successes': sum(r['success'] for r in task_rows)}
                atomic_json(task_dir/'complete.json', task_result)
                completed[key] = task_result
                print('TASK_COMPLETE', suite_name, task_index, task_result['successes'], len(task_rows), flush=True)
        expected = {(s,t,e) for s in suites for t in range(args.max_tasks) for e in range(args.trials_per_task)}
        observed = [(r['suite'],r['task_index'],r['trial_index']) for r in rows]
        assert len(observed) == len(set(observed)) == len(expected) and set(observed) == expected
        summary = progress('complete')
        summary.update(complete=True, total=len(rows), errors=0, pipeline_ok=True,
            success_rate=sum(r['success'] for r in rows)/len(rows),
            full_libero_2000=(set(suites)==set(SUITES) and args.max_tasks==10 and args.trials_per_task==50),
            official_reference_rates={'libero_spatial':98.8,'libero_object':98.2,'libero_goal':98.,'libero_10':92.4,'average':96.85})
        for value in summary['per_suite'].values():
            value['success_rate'] = value['successes']/value['completed']
        atomic_json(out/'summary.json', summary)
        print('BENCHMARK_COMPLETE', json.dumps(summary), flush=True)
    except BaseException as exc:
        progress('interrupted')
        atomic_json(out/'interruption.json', {'error': repr(exc), 'resume': 'Run the same command with --resume; the partial task is replayed.'})
        raise


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    main()

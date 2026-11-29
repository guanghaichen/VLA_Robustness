"""Evaluate pi0.5 in original LIBERO or LIBERO-Plus camera environments."""
import argparse
import collections
import contextlib
import io
import json
import logging
import os
import subprocess
from pathlib import Path
import random
import time

# Load Arrow before OpenPI/Orbax native modules on these hosts.
import pyarrow  # noqa: F401
import imageio.v2 as imageio
import jax
import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi.policies import policy_config
from openpi.training import config as openpi_config
from openpi_client import image_tools
from uu_config import ROOT, get_config

def axis_angle(quat):
    quat = np.asarray(quat).copy()
    quat[3] = np.clip(quat[3], -1., 1.)
    den = np.sqrt(1. - quat[3] ** 2)
    return np.zeros(3) if den < 1e-8 else quat[:3] * (2. * np.arccos(quat[3]) / den)

def observation(obs, language):
    def image(key):
        im = np.ascontiguousarray(obs[key][::-1, ::-1])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(im, 224, 224))
    return {'observation/image': image('agentview_image'),
            'observation/wrist_image': image('robot0_eye_in_hand_image'),
            'observation/state': np.concatenate([obs['robot0_eef_pos'], axis_angle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos']]),
            'prompt': str(language)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=str(ROOT / 'models/pi05_libero'))
    parser.add_argument('--lora', action='store_true', help='Use the local LoRA architecture for a training checkpoint.')
    parser.add_argument('--all', action='store_true', help='Evaluate all selected suite tasks, one trial each.')
    parser.add_argument('--suites', default='libero_spatial,libero_object,libero_goal,libero_10')
    parser.add_argument('--max-tasks', type=int, default=4)
    parser.add_argument('--trial-index', type=int, default=0, help='Initial-state index; Plus camera tasks usually have only index 0.')
    parser.add_argument('--max-steps', type=int, default=None, help='Override only for a shorter smoke check.')
    variant = os.environ.get('UU_BENCHMARK', 'libero_plus')
    if variant not in ('libero', 'libero_plus'):
        raise ValueError(variant)
    plus = variant == 'libero_plus'
    parser.add_argument('--seed', type=int, default=10000 if plus else 7)
    parser.add_argument('--settle-steps', type=int, default=30 if plus else 10)
    parser.add_argument('--replan-steps', type=int, default=5)
    parser.add_argument('--denoise-steps', type=int, default=10)
    parser.add_argument('--out', default=str(ROOT / 'results' / (variant + '_' + time.strftime('%Y%m%d_%H%M%S'))))
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--save-video', action='store_true', help='Explicit opt-in; videos are disabled by default.')
    args = parser.parse_args()
    if not 1 <= args.replan_steps <= 10:
        parser.error('--replan-steps must be between 1 and 10')
    import libero.libero as imported_libero
    expected = ROOT / 'code' / ('LIBERO-plus' if plus else 'LIBERO') / 'libero/libero'
    assert Path(imported_libero.__file__).resolve().parent == expected.resolve(), imported_libero.__file__
    args.env_seed = None if plus else args.seed
    args.benchmark = variant
    args.libero_module = str(imported_libero.__file__)
    args.project_commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'episodes.jsonl').exists():
        raise SystemExit('This output already has episode records; choose a new --out directory.')
    (out / 'videos').mkdir(exist_ok=True)
    (out / 'run_config.json').write_text(json.dumps(vars(args), indent=2) + '\n')
    classification = json.loads((ROOT / 'code/LIBERO-plus/libero/libero/benchmark/task_classification.json').read_text()) if plus else None
    suites, candidates, counts = {}, [], {}
    for n, name in enumerate(args.suites.split(',')):
        with contextlib.redirect_stdout(io.StringIO()):
            suite = benchmark.get_benchmark_dict()[name](task_order_index=0)
        suites[name] = suite
        if plus:
            names = {task.name: i for i, task in enumerate(suite.tasks)}
            tasks = [dict(item, suite=name, task_index=names[item['name']])
                     for item in classification[name] if item['category'] == 'Camera Viewpoints']
        else:
            tasks = [dict(suite=name, task_index=i, id=i, name=task.name,
                          category='Original', difficulty_level=None)
                     for i, task in enumerate(suite.tasks)]
        counts[name] = len(tasks)
        if args.all:
            candidates.extend(tasks)
        elif plus:
            level = (n % 3) + 1
            candidates.append(next(item for item in tasks if item['difficulty_level'] == level))
        else:
            candidates.append(tasks[0])
    if not args.all:
        candidates = candidates[:args.max_tasks]
    (out / 'selected_tasks.json').write_text(json.dumps(candidates, indent=2) + '\n')
    print('UU_CAMERA_TASK_COUNTS', counts, 'selected', len(candidates), flush=True)
    # One rollout per task: seed global RNGs once; preserve default env seeding.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy = None
    if not args.render_only:
        print('UU_JAX_DEVICES', jax.devices(), flush=True)
        assert any(d.platform == 'gpu' for d in jax.devices()), 'GPU is required'
        cfg = get_config() if args.lora else openpi_config.get_config('pi05_libero')
        policy = policy_config.create_trained_policy(cfg, args.checkpoint,
            sample_kwargs={'num_steps': args.denoise_steps})
    rows = []
    for number, item in enumerate(candidates):
        task = suites[item['suite']].get_task(item['task_index'])
        initial_states = suites[item['suite']].get_task_init_states(item['task_index'])
        bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        # LIBERO-Plus Task.language can contain the filename's view/initstate
        # suffix. Camera-only evaluation must use the scene's original text.
        task_prompt = str(env.language_instruction)
        frames, latencies, action_plan = [], [], collections.deque()
        success, steps, error, first_actions = False, 0, None, None
        started = time.time()
        standard_limits = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300, 'libero_10': 520, 'libero_90': 400}
        default_limit = (700 if item['suite'] == 'libero_10' else 600) if plus else standard_limits[item['suite']]
        limit = args.max_steps if args.max_steps is not None else default_limit
        try:
            if not plus:
                env.seed(args.seed)
            env.reset()
            if not 0 <= args.trial_index < len(initial_states):
                raise ValueError(f'Trial index {args.trial_index} is unavailable; task has {len(initial_states)} initial states')
            obs = env.set_init_state(initial_states[args.trial_index])
            for _ in range(args.settle_steps):
                obs, _, _, _ = env.step([0.] * 6 + [-1.])
            element = observation(obs, task_prompt)
            imageio.imwrite(out / f'camera_{item["suite"]}_{item["id"]}_initial.png', element['observation/image'])
            if args.render_only:
                print('UU_RENDER_OK', item['suite'], item['id'], flush=True)
            else:
                policy.reset()
                for steps in range(1, limit + 1):
                    element = observation(obs, task_prompt)
                    if args.save_video:
                        frames.append(np.concatenate([element['observation/image'], element['observation/wrist_image']], axis=1))
                    if not action_plan:
                        t = time.perf_counter()
                        actions = np.asarray(policy.infer(element)['actions'])
                        latencies.append(time.perf_counter() - t)
                        assert actions.shape == (10, 7), f'Unexpected action shape: {actions.shape}'
                        assert np.isfinite(actions).all(), 'Nonfinite model action'
                        if first_actions is None:
                            first_actions = actions.tolist()
                        action_plan.extend(actions[:args.replan_steps])
                    obs, _, done, _ = env.step(action_plan.popleft().tolist())
                    if done:
                        success = True
                        break
        except Exception as exc:
            error = repr(exc)
            logging.exception('Camera rollout failed')
        finally:
            env.close()
        video = None
        if frames:
            video = out / 'videos' / f'{number:04d}_{item["suite"]}_{item["id"]}_{"success" if success else "failure"}.mp4'
            imageio.mimwrite(video, frames, fps=10)
        row = dict(item, prompt=task_prompt, trial_index=args.trial_index, checkpoint=args.checkpoint, success=success, steps=steps,
                   policy_calls=len(latencies), action_shape=[10, 7] if first_actions else None,
                   inference_seconds=latencies, wall_seconds=time.time() - started,
                   first_actions=first_actions, error=error, video=str(video) if video else None)
        rows.append(row)
        with (out / 'episodes.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        print('UU_EPISODE_RESULT', json.dumps({k: row[k] for k in ('suite', 'id', 'difficulty_level', 'success', 'steps', 'policy_calls', 'error')}), flush=True)
        if error:
            raise RuntimeError(error)
    summary = {'pipeline_ok': all(r['error'] is None for r in rows),
               'checkpoint': args.checkpoint, 'total': len(rows),
               'successes': sum(r['success'] for r in rows),
               'success_rate': sum(r['success'] for r in rows) / len(rows) if rows else None,
               'benchmark': variant, 'trial_index': args.trial_index,
               'full_camera_benchmark': plus and args.all and len(rows) == 1599 and args.max_steps is None,
               'all_selected_tasks': args.all and args.max_steps is None,
               'render_only': args.render_only, 'camera_task_counts': counts,
               'seed': args.seed, 'settle_steps': args.settle_steps,
               'note': 'Representative pipeline validation; not a full benchmark score.' if not args.all else 'One initial state per task; not a multi-trial benchmark score.'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('UU_EVAL_COMPLETE', json.dumps(summary), flush=True)

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()

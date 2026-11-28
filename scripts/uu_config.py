"""Project configuration: genuine LIBERO subset, JAX LoRA, local resources."""
import dataclasses
import json
import os
from pathlib import Path

import flax.nnx as nnx
from openpi.models.pi0_config import Pi0Config
from openpi.shared.nnx_utils import PathRegex
from openpi.training import config as configs
from openpi.training import data_loader
from openpi.training import optimizer
from openpi.training.weight_loaders import CheckpointWeightLoader

ROOT = Path(os.environ.get('UU_ROOT', Path(__file__).resolve().parents[1]))
NAME = 'pi05_libero_lora_uu'

def get_config(*, steps=20, exp_name='smoke', init='pi05_base', resume=False, batch_size=1,
               warmup_steps=5, learning_rate=1e-4, save_interval=None):
    model = Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False,
                      max_token_len=64, paligemma_variant='gemma_2b_lora',
                      action_expert_variant='gemma_300m_lora')
    # Freeze the vision encoder as well as the base language/action weights.
    # Train LoRA adapters and the small action/time projection layers on 24GB GPUs.
    freeze = nnx.Any(model.get_freeze_filter(), PathRegex('.*img.*'))
    return configs.TrainConfig(
        name=NAME, project_name='uu_pi05_libero', exp_name=exp_name,
        model=model, freeze_filter=freeze, ema_decay=None,
        data=configs.LeRobotLiberoDataConfig(
            repo_id='physical-intelligence/libero',
            base_config=configs.DataConfig(prompt_from_task=True),
            assets=configs.AssetsConfig(
                assets_dir=str(ROOT / 'models/pi05_libero/assets'),
                asset_id='physical-intelligence/libero'),
            extra_delta_transform=False),
        weight_loader=CheckpointWeightLoader(str(ROOT / 'models' / init / 'params')),
        assets_base_dir=str(ROOT / 'assets/train'),
        checkpoint_base_dir=str(ROOT / 'checkpoints'),
        batch_size=batch_size, num_workers=0, num_train_steps=steps,
        log_interval=1, save_interval=save_interval or (10 if steps <= 100 else 1000), keep_period=5000,
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=warmup_steps, peak_lr=learning_rate,
                                                decay_steps=30000, decay_lr=1e-5),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        wandb_enabled=False, resume=resume, overwrite=False, fsdp_devices=1,
    )

def use_subset():
    """Use the official LeRobot loader with an explicit, reproducible episode list."""
    original = data_loader.create_torch_dataset
    def create(data_config, action_horizon, model_config):
        if data_config.repo_id != 'physical-intelligence/libero':
            return original(data_config, action_horizon, model_config)
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
        from openpi import transforms
        episode_file = ROOT / 'configs/train_episodes.json'
        episodes = None if os.environ.get('UU_FULL_DATASET') == '1' else json.loads(episode_file.read_text())
        root = ROOT / 'data/lerobot' / data_config.repo_id
        meta = LeRobotDatasetMetadata(data_config.repo_id, root=root)
        class SubsetLeRobotDataset(LeRobotDataset):
            def _get_query_indices(self, idx, ep_idx):
                # This pinned LeRobot version packs selected episode boundaries,
                # but indexes them with the original episode ID. Map only this
                # boundary lookup; preserve original IDs and trajectory data.
                position = self.episodes.index(ep_idx) if self.episodes is not None else ep_idx
                return super()._get_query_indices(idx, position)
        dataset = SubsetLeRobotDataset(data_config.repo_id, root=root, episodes=episodes,
            delta_timestamps={key: [t / meta.fps for t in range(action_horizon)]
                              for key in data_config.action_sequence_keys})
        print(f'UU_DATASET episodes={dataset.num_episodes} frames={len(dataset)}', flush=True)
        if data_config.prompt_from_task:
            dataset = data_loader.TransformedDataset(dataset, [transforms.PromptFromLeRobotTask(meta.tasks)])
        return dataset
    data_loader.create_torch_dataset = create

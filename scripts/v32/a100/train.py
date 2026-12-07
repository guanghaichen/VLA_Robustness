"""F or G fine-tuning on one Donau CUDA 11 node."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
import fcntl
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import pyarrow  # Import before JAX and the ARM GPU runtime.
from flax import nnx
import jax
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from openpi.models import model as openpi_model
from openpi.shared import normalize
from openpi.training import config, optimizer
from v32.a100.model import JointBlock, Policy, SHARD_UNITS, VisionBlock, geometry_masks, group_sums
from v32.data import Collator, TrainingSplit
from v32.full_model import make_model, new_parameters
from v32.model import preprocess_rgbd_observation
from v32.train_runtime import stop_after_update, track_experiment, write_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mode", choices=("probe", "train"), default="probe")
    parser.add_argument("--group", choices=("F", "G"), default="F")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=64)
    parser.add_argument("--probe-micros", type=int, default=2)
    parser.add_argument("--probe-updates", type=int, default=2)
    parser.add_argument("--probe-training-inputs", action="store_true",
                        help="Use the training augmentations and noise schedule in a short probe.")
    parser.add_argument("--tf32", action="store_true",
                        help="Allow Tensor Cores for the FP32 matrix products.")
    parser.add_argument("--checkpoint-blocks", choices=("all", "joint", "vision", "none"), default="all")
    parser.add_argument("--fast-kernels", action="store_true",
                        help="Pack frozen projections and use fused SigLIP attention.")
    parser.add_argument("--fused-joint-attention", action="store_true",
                        help="Use fused attention in G layers that do not expose action logits.")
    parser.add_argument("--keep-joint-activations", type=int, default=0,
                        help="Retain activations for this many final joint blocks.")
    parser.add_argument("--profile-step", type=int, default=0,
                        help="Print the CUDA operator timings for this probe step.")
    parser.add_argument("--synthetic-base", action="store_true", help="Use the exact parameter shapes for a memory probe.")
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--warmup", type=int, default=10_000)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--ema", type=float, default=.999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--save-every-minutes", type=float, default=60.)
    parser.add_argument("--swanlab-project")
    parser.add_argument("--swanlab-require-cloud", action="store_true")
    args = parser.parse_args()
    if min(args.micro_batch_size, args.accumulation_steps, args.probe_micros, args.probe_updates, args.save_every) < 1:
        parser.error("Batch sizes, accumulation, probe microbatches and save interval must be positive")
    if not 0 <= args.warmup < args.steps or not 0 < args.ema < 1:
        parser.error("Check warmup, update count and EMA decay")
    if not math.isfinite(args.save_every_minutes) or args.save_every_minutes < 0:
        parser.error("The timed save interval must be finite and nonnegative")
    if ((args.mode == "train") != (args.output is not None)) or (args.resume and args.mode != "train"):
        parser.error("Training requires an output directory. A probe cannot create a training run.")
    if args.swanlab_require_cloud and not args.swanlab_project:
        parser.error("Provide a SwanLab project when cloud logging is required")
    if args.synthetic_base and args.mode != "probe":
        parser.error("Synthetic weights are restricted to probes")
    if args.probe_training_inputs and args.mode != "probe":
        parser.error("Training already uses augmented inputs")
    if args.profile_step and (args.mode != "probe" or not 1 <= args.profile_step <= args.probe_updates):
        parser.error("A profiler step must be inside a probe")
    if args.fused_joint_attention and args.group != "G":
        parser.error("The fused joint path requires G")
    if args.keep_joint_activations < 0:
        parser.error("The number of retained layers cannot be negative")
    return args


@partial(jax.jit, static_argnums=(2, 3))
def _preprocess(rng, obs, global_size, start):
    return preprocess_rgbd_observation(rng, obs, train=True, global_size=global_size, start=start)


def prepare_batch(split, collate, indices, rng, *, probe, global_size=None, start=0):
    observation, actions, geometry = collate([split.example(int(i)) for i in indices], geometry=True, host=True)
    augment_key, noise_key, time_key = jax.random.split(rng, 3)
    global_size = global_size or len(actions)
    sample_slice = slice(start, start + len(actions))
    obs = (preprocess_rgbd_observation(None, observation, train=False) if probe else
           _preprocess(augment_key, observation, global_size, start))
    noise = np.asarray(jax.random.normal(noise_key, (global_size, *actions.shape[1:]))[sample_slice])
    tau = (np.full(len(actions), .55, dtype=np.float32) if probe else
           np.asarray((jax.random.beta(time_key, 1.5, 1., (global_size,)) * .999 + .001)[sample_slice]))

    def host(x):
        return torch.from_numpy(np.array(x, copy=True))

    images = {name: host(image) for name, image in obs.images.items()}
    masks = {name: host(mask) for name, mask in obs.image_masks.items()}
    geometry = {name: host(value) for name, value in geometry.items()}
    batch = (images, masks, host(obs.tokenized_prompt), host(obs.tokenized_prompt_mask),
             host(actions), host(noise), host(tau), geometry)
    active = geometry_masks(masks, geometry, batch[-2])[-1]
    counts = group_sums(active[..., None]) * geometry["drf_target_m"].shape[-1]
    return batch, counts


def snapshot_shapes(policy):
    return [(name, tuple(param.shape)) for name, param in policy.named_parameters() if param.requires_grad]


def trainable_parameters(policy):
    return [param for param in policy.parameters() if param.requires_grad]


def copy_shards(tensors, device):
    return [tensor.detach().to(device=device, copy=True) for tensor in tensors]


@torch.no_grad()
def update_ema(ema, parameters, decay):
    for avg, param in zip(ema, parameters, strict=True):
        avg.lerp_(param.detach(), 1. - decay)


def checkpoint_step(output):
    committed = [int(path.name) for path in output.iterdir()
                 if path.name.isdecimal() and (path / "complete.json").is_file()]
    return max(committed, default=0)


def restore_training(output, step, rank, policy, opt):
    source = output / str(step) / f"rank-{rank}.pt"
    state = torch.load(source, map_location="cpu", weights_only=True)
    layout = snapshot_shapes(policy)
    if state["step"] != step or state["layout"] != layout:
        raise ValueError(f"Cannot restore sharding layout from {source}")
    with torch.no_grad():
        for param, saved in zip(trainable_parameters(policy), state["parameters"], strict=True):
            param.copy_(saved)
    opt.load_state_dict(state["optimizer"])
    return copy_shards(state["ema"], next(policy.parameters()).device)


def save_training(output, step, rank, world, policy, opt, ema, *, event="A100_F_CHECKPOINT"):
    pending = output / f".{step}.partial"
    if rank == 0:
        pending.mkdir(exist_ok=True)
    if world > 1:
        dist.barrier()
    # Save FP32 rank-local shards on the host for compatibility with existing checkpoints.
    torch.save({"step": step, "layout": snapshot_shapes(policy),
                "parameters": copy_shards(trainable_parameters(policy), "cpu"),
                "optimizer": opt.state_dict(), "ema": copy_shards(ema, "cpu")}, pending / f"rank-{rank}.pt")
    if world > 1:
        dist.barrier()
    if rank == 0:
        write_json(pending / "complete.json", {"step": step, "world_size": world})
        pending.rename(output / str(step))
        for old in output.iterdir():
            if old.name.isdecimal() and int(old.name) < step and (old / "complete.json").is_file():
                shutil.rmtree(old)
        print(f"{event} {step}", flush=True)
    if world > 1:
        dist.barrier()


def registered_policy(root, spec, scales, args, device, world):
    seed, synthetic, group = args.seed, args.synthetic_base, args.group
    init_key, train_key = jax.random.split(jax.random.key(seed))
    if synthetic:
        skeleton = nnx.eval_shape(lambda key: make_model(spec, key, scales["xyz_rms_m"], scales["drf_s0_m"],
                                                         group=group), init_key)
        _, params = nnx.split(skeleton, nnx.Param)
        base = jax.tree.map(lambda x: np.broadcast_to(np.float32(0.), x.shape), params.to_pure_dict())
    else:
        base = openpi_model.restore_params(root / "models/pi05_base/params", restore_type=np.ndarray)
    extra = jax.device_get(new_parameters(spec, jax.random.fold_in(init_key, 1), group=group))
    model = Policy({**base, **extra}, scales, fast_kernels=args.fast_kernels,
                   fused_joint=args.fused_joint_attention)
    trainable = sum(p.numel() for p in trainable_parameters(model))
    frozen = sum(value.numel() for name, value in model.named_buffers() if name.split(".")[-1].startswith("frozen__"))
    expected = (845_027_892, 2_508_531_712) if group == "G" else (3_353_542_452, 0)
    if (trainable, frozen) != expected or any(not param.requires_grad for param in model.parameters()):
        raise ValueError(f"Unexpected π0.5 {group} parameter layout: trainable={trainable}, frozen={frozen}")
    del base, extra
    if args.keep_joint_activations > len(model.joint):
        raise ValueError("Cannot retain more joint blocks than the model has")
    retained = set(list(model.joint)[len(model.joint) - args.keep_joint_activations:])
    if world == 1:
        model.to(device)
    else:
        model = FSDP(model, device_id=device, limit_all_gathers=True,
                     auto_wrap_policy=lambda module, recurse, nonwrapped_numel:
                     recurse or (nonwrapped_numel > 0 and isinstance(module, SHARD_UNITS)))
    checkpoint_types = {"all": (JointBlock, VisionBlock), "joint": (JointBlock,),
                        "vision": (VisionBlock,), "none": ()}[args.checkpoint_blocks]
    if checkpoint_types:
        apply_activation_checkpointing(model, checkpoint_wrapper_fn=lambda block: checkpoint_wrapper(
            block, checkpoint_impl=CheckpointImpl.NO_REENTRANT, preserve_rng_state=False),
            check_fn=lambda block: isinstance(block, checkpoint_types) and block not in retained)
    return model, train_key, trainable


def main():
    args = parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if jax.default_backend() != "cpu" or not torch.version.cuda or not torch.version.cuda.startswith("11."):
        raise RuntimeError("The A100 recipe uses CPU JAX and a CUDA 11 PyTorch build")
    if (world not in (1, 2) or torch.cuda.device_count() != world or not torch.cuda.is_bf16_supported()
            or args.micro_batch_size % world):
        raise ValueError("Request one or two A100 devices with BF16 and evenly divisible microbatches")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=12))
    try:
        run(args, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


def run(args, rank, world, device):
    probe = args.mode == "probe"
    root = args.root.resolve()
    receipts = args.manifest.resolve().parent / "a100_verified_file_states.json"
    data = TrainingSplit(args.manifest, audited_shards=json.loads(receipts.read_text()) if receipts.is_file() else None)
    if not probe or args.probe_training_inputs:
        report = json.loads((data.path.parent / "a100_verified.json").read_text())
        if not data.manifest.get("official_coverage") or report["manifest_sha256"] != data.digest:
            raise ValueError("Formal training requires the completed checksum audit of the official train split")
    spec = config.get_config("pi05_libero").model
    collate = Collator(root, spec)
    micros = args.probe_micros if probe else args.accumulation_steps
    effective = micros * args.micro_batch_size
    per_rank = args.micro_batch_size // world
    norm_path = root / "models/pi05_libero/assets/physical-intelligence/libero"
    norm_json = normalize.serialize_json(normalize.load(norm_path)).encode()
    checkpoint_format = "opoa-v4-g-torch-fsdp-v2" if args.group == "G" else "opoa-v32-f-torch-fsdp-v1"
    if world == 1:
        checkpoint_format = f"{checkpoint_format}-single"
    event = f"A100_{args.group}"
    metadata = dict(format=checkpoint_format, group=args.group, manifest_sha256=data.digest, scales=data.scales,
                    norm_stats_sha256=hashlib.sha256(norm_json).hexdigest(), world_size=world,
                    micro_batch_size=args.micro_batch_size, accumulation_steps=args.accumulation_steps,
                    effective_batch_size=args.micro_batch_size * args.accumulation_steps, steps=args.steps,
                    warmup_steps=args.warmup, peak_lr=args.lr, ema_decay=args.ema, seed=args.seed)
    if args.tf32 or args.checkpoint_blocks != "all":
        metadata.update(tf32=args.tf32, checkpoint_blocks=args.checkpoint_blocks)
    if args.fast_kernels:
        metadata["fast_kernels"] = True
    if args.fused_joint_attention:
        metadata["fused_joint_attention"] = True
    if args.keep_joint_activations:
        metadata["keep_joint_activations"] = args.keep_joint_activations
    if args.group == "G" and not args.synthetic_base:
        metadata["base_metadata_sha256"] = hashlib.sha256(
            (root / "models/pi05_base/params/_METADATA").read_bytes()).hexdigest()
    if rank == 0:
        print(f"{event}_PLAN", json.dumps({**metadata, "mode": args.mode, "frames": len(data.samples),
                                       "synthetic_base": args.synthetic_base, "tf32": args.tf32,
                                       "probe_training_inputs": args.probe_training_inputs,
                                       "checkpoint_blocks": args.checkpoint_blocks, "probe_micros": micros}), flush=True)
    policy, train_key, num_params = registered_policy(root, spec, data.scales, args, device, world)
    trained = trainable_parameters(policy)
    # Keep the accumulation, Adam moments and rank-local EMA in FP32.
    opt = torch.optim.AdamW(trained, lr=args.lr, betas=(.9, .95), eps=1e-8,
                            weight_decay=1e-10, fused=world == 1, foreach=False)
    schedule = optimizer.CosineDecaySchedule(warmup_steps=args.warmup, peak_lr=args.lr,
                                              decay_steps=args.steps, decay_lr=args.lr).create()
    timesteps = args.probe_updates if probe else args.steps
    output = None if probe else args.output.resolve()
    lock = nullcontext()
    if output is not None and rank == 0:
        output.mkdir(parents=True, exist_ok=args.resume)
        lock = (output / ".train.lock").open("a")
    with lock as handle:
        if output is not None and rank == 0:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.resume:
                if json.loads((output / "run.json").read_text()) != metadata:
                    raise ValueError("Resume requires the original training configuration")
            else:
                write_json(output / "run.json", metadata)
        if world > 1:
            dist.barrier()
        start = checkpoint_step(output) if args.resume else 0
        ema = restore_training(output, start, rank, policy, opt) if start else copy_shards(trained, device)
        end = last_saved = start
        last_save = time.monotonic()
        monitor = nullcontext() if probe or rank != 0 else track_experiment(
            root, output, metadata, project=args.swanlab_project, require_cloud=args.swanlab_require_cloud)

        def load_step(step):
            started = time.monotonic()
            counts = torch.zeros((2, 2), dtype=torch.int64)
            step_key = jax.random.fold_in(train_key, step)
            indices = data.batch_indices(step, effective, args.seed)
            batches = []
            for i in range(micros):
                offset = i * args.micro_batch_size + rank * per_rank
                key = jax.random.fold_in(step_key, i)
                batch, valid = prepare_batch(data, collate, indices[offset:offset + per_rank], key,
                                             probe=probe and not args.probe_training_inputs,
                                             global_size=args.micro_batch_size, start=rank * per_rank)
                batches.append(batch)
                counts += valid
            return batches, counts, time.monotonic() - started

        with monitor as swanlab, stop_after_update() as stop, ThreadPoolExecutor(max_workers=1) as reader:
            if world > 1:
                dist.barrier()
            pending = reader.submit(load_step, start) if start < timesteps else None
            for step in range(start, timesteps):
                t0 = time.monotonic()
                batches, counts, input_prepare_sec = pending.result()
                loaded_at = time.monotonic()
                if step + 1 < timesteps:
                    pending = reader.submit(load_step, step + 1)
                counts = counts.to(device)
                if world > 1:
                    dist.all_reduce(counts)
                metrics = torch.zeros(3, device=device)
                opt.zero_grad(set_to_none=True)
                capture = step + 1 == args.profile_step
                profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                             torch.profiler.ProfilerActivity.CUDA]) if capture else nullcontext()
                interrupted = False
                with profile:
                    for batch in batches:
                        interrupted = stop() is not None
                        if world > 1:
                            flag = torch.tensor(int(interrupted), device=device)
                            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                            interrupted = bool(flag.item())
                        if interrupted:
                            break
                        inputs = jax.tree.map(lambda x: x.to(device), batch)
                        fm, drf, pairs, _ = policy(*inputs, counts)
                        # FSDP averages rank gradients. DRF uses full-update denominators.
                        loss = fm / micros + .1 * world * drf
                        loss.backward()
                        metrics += torch.stack((fm.detach() / micros, drf.detach(), pairs.detach().float()))
                if capture and rank == 0:
                    print(profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=20), flush=True)
                if not interrupted:
                    grad_norm = float(policy.clip_grad_norm_(1.0) if world > 1 else
                                      torch.nn.utils.clip_grad_norm_(trained, 1.0, foreach=True))
                    gradients_at = time.monotonic()
                    if not math.isfinite(grad_norm) or grad_norm == 0:
                        raise FloatingPointError(f"Invalid full-model gradient norm: {grad_norm}")
                    lr = float(schedule(step))
                    for group in opt.param_groups:
                        group["lr"] = lr
                    opt.step()
                    update_ema(ema, trained, args.ema)
                    if world > 1:
                        dist.all_reduce(metrics)
                    fm, drf, pairs = (float(value) for value in metrics)
                    fm /= world
                    if not all(math.isfinite(value) for value in (fm, drf)):
                        raise FloatingPointError("Nonfinite F loss")
                    end = step + 1
                    memory = torch.tensor((torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()),
                                          dtype=torch.int64, device=device)
                    by_rank = [memory]
                    if world > 1:
                        by_rank = [torch.empty_like(memory) for _ in range(world)]
                        dist.all_gather(by_rank, memory)
                    card_memory = (torch.stack(by_rank).cpu() / 2**30).tolist()
                    updated_at = time.monotonic()
                    log = dict(step=end, loss=fm + .1 * drf, fm=fm, drf=drf, pairs=int(pairs),
                               grad_norm=grad_norm, learning_rate=lr, samples=end*effective,
                               samples_per_second=effective / (updated_at - t0),
                               peak_gib=max(allocated for allocated, _ in card_memory),
                               input_prepare_sec=input_prepare_sec, input_wait_sec=loaded_at - t0,
                               gradients_sec=gradients_at - loaded_at,
                               optimizer_ema_sec=updated_at - gradients_at, trainable=num_params)
                    for card, (allocated, reserved) in enumerate(card_memory):
                        log[f"card{card}_peak_allocated_gib"] = allocated
                        log[f"card{card}_peak_reserved_gib"] = reserved
                    if rank == 0:
                        print(f"{event}_PROBE_OK" if probe else f"{event}_STEP", json.dumps(log), flush=True)
                        if swanlab is not None:
                            swanlab.log({f"train/{k}": v for k, v in log.items() if k != "step"}, step=end)
                    timed = args.save_every_minutes > 0 and time.monotonic() - last_save >= 60 * args.save_every_minutes
                    if not probe and ((end == 1 and args.group == "F") or end == args.steps
                                      or end % args.save_every == 0 or timed):
                        save_training(output, end, rank, world, policy, opt, ema, event=f"{event}_CHECKPOINT")
                        last_saved = end
                        last_save = time.monotonic()
                    continue
                break
        if not probe and end > last_saved:
            save_training(output, end, rank, world, policy, opt, ema, event=f"{event}_CHECKPOINT")


if __name__ == "__main__":
    main()

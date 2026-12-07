"""Train OPOA-VLA F or G on mixed LIBERO."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import pyarrow  # noqa: F401  # Import before JAX on the pinned Linux environment.
from flax import nnx, traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax
from openpi.models import model as openpi_model
from openpi.shared import normalize
from openpi.training import config, optimizer, sharding, utils

from v32.adapters import (LORA_CHECKPOINT_FORMAT, adapter_factor, allow_adapter, lora_spec,
                          new_f_parameter, trainable_f_parameter)
from v32.data import Collator, TrainingSplit
from v32.full_model import drf_counts, loss_terms, make_model
from v32.train_runtime import open_checkpoint_run, restore_checkpoint, save_checkpoint, stop_after_update, track_experiment
from v4.parameters import CHECKPOINT_FORMAT as V4_CHECKPOINT_FORMAT
from v4.parameters import parameter_group, trainable_parameter


ASSET_ID = "physical-intelligence/libero"
CHECKPOINT_FORMAT = "opoa-v32-f-full-v1"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--group", choices=("F", "G"), default="F")
    parser.add_argument("--mode", choices=("plan", "backward-check", "update-check", "train"), default="plan")
    parser.add_argument("--fine-tune", choices=("full", "lora"), default="full")
    parser.add_argument("--probe-repeats", type=int, default=1, help="Repeat the no-update backward check.")
    parser.add_argument("--probe-objective", choices=("joint", "drf"), default="joint")
    parser.add_argument("--prompt-slots", type=int, help="Keep this many token slots, rejecting any lost live token.")
    parser.add_argument("--micro-batch-size", type=int, default=4, help="Global samples per forward on all devices.")
    parser.add_argument("--accumulation-steps", type=int, default=64)
    parser.add_argument("--fsdp-devices", type=int, default=None, help="Defaults to all visible JAX devices.")
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--end-lr", type=float, default=None, help="Defaults to --lr.")
    parser.add_argument("--warmup", type=int, default=10_000)
    parser.add_argument("--ema-decay", type=float, default=.999, help="0 disables EMA to save memory.")
    parser.add_argument("--save-every", type=int, default=100, help="Checkpoint every N optimizer updates.")
    parser.add_argument("--save-every-minutes", type=float, default=60.,
                        help="Also save after this many minutes at an update boundary; 0 disables the timer.")
    parser.add_argument("--keep-period", type=int, default=0, help="0 retains only the latest checkpoint.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--swanlab-project", help="Enable SwanLab in this project.")
    parser.add_argument("--swanlab-workspace", help="Defaults to the account's personal workspace.")
    parser.add_argument("--swanlab-mode", choices=("cloud", "offline"),
                        help="Defaults to cloud when creating a tracked run.")
    parser.add_argument("--swanlab-run-id", help="Use a specific SwanLab cloud experiment ID.")
    parser.add_argument("--swanlab-require-cloud", action="store_true",
                        help="Require the cloud experiment before beginning optimizer updates.")
    args = parser.parse_args()
    for name in ("micro_batch_size", "accumulation_steps", "steps", "save_every"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 0 <= args.warmup < args.steps or args.keep_period < 0:
        parser.error("Require 0 <= --warmup < --steps and --keep-period >= 0")
    if not math.isfinite(args.save_every_minutes) or args.save_every_minutes < 0:
        parser.error("--save-every-minutes must be finite and nonnegative")
    args.end_lr = args.lr if args.end_lr is None else args.end_lr
    if any(not math.isfinite(rate) or rate <= 0 for rate in (args.lr, args.end_lr)):
        parser.error("Learning rates must be finite and positive")
    if not 0 <= args.ema_decay < 1:
        parser.error("--ema-decay must be in [0, 1)")
    if args.mode == "train" and args.output is None:
        parser.error("Training requires --output")
    if args.mode != "train" and (args.output is not None or args.resume):
        parser.error("--output and --resume require --mode train")
    if args.probe_repeats < 1 or (args.mode != "backward-check" and args.probe_repeats != 1):
        parser.error("--probe-repeats is for --mode backward-check")
    if args.probe_objective != "joint" and args.mode != "backward-check":
        parser.error("--probe-objective is for --mode backward-check")
    if args.group == "G" and (args.fine_tune != "full" or args.prompt_slots is not None):
        parser.error("V4 G uses frozen Gemma, full SigLIP/AE tuning and official language padding")
    if (args.swanlab_require_cloud or args.swanlab_run_id) and args.swanlab_mode == "offline":
        parser.error("--swanlab-require-cloud and --swanlab-run-id need cloud mode")
    return args


def make_initializer(spec, scales, tx, ema_decay, *, group, lora):
    def initialize(key, base_params=None):
        model = make_model(spec, key, scales["xyz_rms_m"], scales["drf_s0_m"], group=group)
        graph, params = nnx.split(model, nnx.Param)
        if base_params is not None:
            params.replace_by_pure_dict(base_params)
        frozen = nnx.State({})
        if lora:
            params, frozen = params.split(trainable_f_parameter, ...)
            # Start from the base model's behavior, with zero LoRA residuals.
            params = params.map(lambda path, leaf: leaf.replace(jnp.zeros_like(leaf.value))
                                if allow_adapter(path, leaf) and adapter_factor(path, "b") else leaf)
        if group == "G":
            params, frozen = params.split(trainable_parameter, ...)
        if lora or group == "G":
            frozen = jax.tree.map(lambda value: value.astype(jnp.bfloat16), frozen)
        return utils.TrainState(
            step=jnp.int32(0), params=params, model_def=graph, tx=tx, opt_state=tx.init(params),
            ema_decay=ema_decay, ema_params=params if ema_decay is not None else None,
        ), frozen
    return initialize


def load_base(checkpoint, params_shape, mesh, *, frozen_only=False):
    """Read to host, validate every official leaf, then place it directly on its shards."""
    base = traverse_util.flatten_dict(openpi_model.restore_params(checkpoint, restore_type=np.ndarray))
    expected = traverse_util.flatten_dict(params_shape.to_pure_dict())
    expected = {path: shape for path, shape in expected.items()
                if not (new_f_parameter(path, shape) or path[0].startswith("v4_"))}
    compatible = expected.keys() <= base.keys() if frozen_only else base.keys() == expected.keys()
    if not compatible:
        missing = sorted(map(str, expected.keys() - base.keys()))
        extra = sorted(map(str, base.keys() - expected.keys()))
        raise ValueError(f"π0.5 base checkpoint keys differ. Missing: {missing[:8]}. Extra: {extra[:8]}.")
    for path, shape in expected.items():
        if base[path].shape != shape.shape:
            raise ValueError(f"π0.5 base checkpoint shape differs at {path}")
    placement = sharding.fsdp_sharding(expected, mesh)
    placed = {path: jax.device_put(np.asarray(base[path], dtype=shape.dtype), placement[path])
              for path, shape in expected.items()}
    return traverse_util.unflatten_dict(placed)


def initialize_from_base(checkpoint, state_shape, frozen_shape, placements, initialize, init_key, mesh, replicated):
    base = load_base(checkpoint, nnx.State.merge(state_shape.params, frozen_shape), mesh)
    base_sharding = jax.tree.map(lambda value: value.sharding, base)
    with sharding.set_mesh(mesh):
        restore = jax.jit(initialize, donate_argnums=(1,), in_shardings=(replicated, base_sharding),
                          out_shardings=placements)
        return restore(jax.device_put(init_key, replicated), base)


def gradient_functions(state_sharding, frozen_sharding, batch_sharding, replicated, accumulation_steps,
                       *, objective="joint"):
    scale = 0. if objective == "drf" else 1. / accumulation_steps

    def empty_gradients(params):
        return jax.tree.map(jnp.zeros_like, params)

    def count_batch(key, batch, probe_tau):
        return drf_counts(key, batch, probe_tau=probe_tau)

    def accumulate(state, frozen, accumulated, key, batch, denominators, probe_tau):
        def objective(params):
            policy = nnx.merge(state.model_def, params, frozen)
            policy.train()
            return loss_terms(policy, key, batch, probe_tau=probe_tau,
                              drf_denominators=denominators, fm_weight=scale)

        (loss, info), grads = jax.value_and_grad(objective, has_aux=True)(state.params)
        return jax.tree.map(jnp.add, accumulated, grads), {**info, "loss": loss}

    def apply_gradient(state, gradients):
        updates, opt_state = state.tx.update(gradients, state.opt_state, state.params)
        params = optax.apply_updates(state.params, updates)
        ema = state.ema_params
        if ema is not None:
            ema = jax.tree.map(lambda old, new: old + (1. - state.ema_decay) * (new - old), ema, params)
        return state.replace(step=state.step + 1, params=params, opt_state=opt_state, ema_params=ema)

    # zeros_like can be constant-folded, so JAX cannot infer its output
    # placement from the parameters. Allocate zeros directly on the shards.
    empty_gradients = jax.jit(empty_gradients, in_shardings=(state_sharding.params,),
                              out_shardings=state_sharding.params)
    count_batch = jax.jit(count_batch, static_argnums=(2,), in_shardings=(replicated, batch_sharding),
                          out_shardings=replicated)
    accumulate = jax.jit(accumulate, static_argnums=(6,), donate_argnums=(2,),
                         in_shardings=(state_sharding, frozen_sharding, state_sharding.params,
                                       replicated, batch_sharding, replicated),
                         out_shardings=(state_sharding.params, replicated))
    apply_gradient = jax.jit(apply_gradient, donate_argnums=(0, 1),
                             in_shardings=(state_sharding, state_sharding.params), out_shardings=state_sharding)
    return count_batch, empty_gradients, accumulate, apply_gradient


def batch_reader(data, collate, indices, micro_size):
    for offset in range(0, len(indices), micro_size):
        rows = [data.example(int(i)) for i in indices[offset:offset + micro_size]]
        yield collate(rows, geometry=True, host=True)


def checkpoint_assets(project):
    data_config = SimpleNamespace(
        asset_id=ASSET_ID,
        norm_stats=normalize.load(project / "models/pi05_libero/assets" / ASSET_ID),
    )
    return SimpleNamespace(data_config=lambda: data_config)


def memory_gib(tree, placement):
    """Count persistent array bytes on one device using the actual layout."""
    sizes = jax.tree.map(lambda value, place: math.prod(place.shard_shape(value.shape)) * np.dtype(value.dtype).itemsize,
                         tree, placement)
    return sum(jax.tree.leaves(sizes)) / 2**30


def device_peaks():
    peaks = {}
    for device in jax.devices():
        stats = device.memory_stats() or {}
        if "peak_bytes_in_use" in stats:
            peaks[str(device.id)] = round(stats["peak_bytes_in_use"] / 2**30, 3)
    return peaks


def parameter_counts(state):
    counts = {}
    for path, param in state.flat_state().items():
        group = parameter_group(path)
        counts[group] = counts.get(group, 0) + math.prod(param.value.shape)
    return counts


@jax.jit
def v4_gradient_norms(gradients):
    groups = ("siglip", "action_expert", "sq", "sq_projection", "key_projection", "drf")
    return {
        f"gradient_norm_{group}": optax.global_norm(gradients.filter(
            lambda path, value: parameter_group(path) == group))
        for group in groups
    }


def run_update(state, frozen, host_batches, key, micro_count, functions, layout, *, probe_tau=None, stop=None,
               report_v4_gradients=False):
    count_batch, empty_gradients, accumulate, apply_gradient = functions
    batch_sharding, replicated = layout
    keys = [jax.device_put(jax.random.fold_in(key, i), replicated) for i in range(micro_count)]
    denominators = jax.device_put(np.zeros((2, 2), dtype=np.int32), replicated)
    for rng, batch in zip(keys, host_batches, strict=True):
        if stop is not None and stop() is not None:
            return state, None
        denominators += count_batch(rng, jax.device_put(batch, batch_sharding), probe_tau)

    grads = empty_gradients(state.params)
    metrics = {}
    for rng, batch in zip(keys, host_batches, strict=True):
        if stop is not None and stop() is not None:
            return state, None
        grads, info = accumulate(state, frozen, grads, rng, jax.device_put(batch, batch_sharding),
                                 denominators, probe_tau)
        for name, value in info.items():
            metrics[name] = metrics.get(name, 0.) + float(value)
    metrics["fm"] /= micro_count
    metrics["gradient_norm"] = float(gradient_norm(grads))
    if report_v4_gradients:
        metrics.update({key: float(value) for key, value in v4_gradient_norms(grads).items()})
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError(f"Non-finite metrics at optimizer update {int(state.step) + 1}: {metrics}")
    if stop is not None and stop() is not None:
        return state, None
    if probe_tau is None:
        state = apply_gradient(state, grads)
    elif metrics["gradient_norm"] <= 0:
        raise FloatingPointError("Backward check returned a zero full-model gradient")
    return state, metrics


gradient_norm = jax.jit(optax.global_norm)


def main():
    args = parse_args()
    project = args.project.resolve()
    data = TrainingSplit(args.manifest)
    if args.mode in ("train", "update-check") and not data.manifest.get("official_coverage"):
        raise ValueError("Formal training requires the verified full official LIBERO manifest")
    spec = config.get_config("pi05_libero").model
    lora = args.fine_tune == "lora"
    v4 = args.group == "G"
    event = "V4_G" if v4 else "V32_LORA" if lora else "V32_FULL"
    if lora:
        spec = lora_spec(spec)
    if args.prompt_slots is not None and not 0 < args.prompt_slots <= spec.max_token_len:
        raise ValueError(f"--prompt-slots must be between 1 and {spec.max_token_len}")
    device_count = jax.device_count()
    fsdp_devices = device_count if args.fsdp_devices is None else args.fsdp_devices
    if not 1 <= device_count <= 4 or fsdp_devices < 1 or device_count % fsdp_devices:
        raise ValueError("Expose one to four devices and set --fsdp-devices to a divisor of the device count")
    if args.micro_batch_size % device_count:
        raise ValueError("--micro-batch-size is global and must be divisible by the visible device count")
    effective_batch = args.micro_batch_size * args.accumulation_steps
    if args.mode in ("train", "update-check") and effective_batch > len(data.samples):
        raise ValueError("Effective batch cannot exceed the verified manifest length")

    mesh = sharding.make_mesh(fsdp_devices)
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    batch_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    schedule = optimizer.CosineDecaySchedule(
        warmup_steps=args.warmup, peak_lr=args.lr, decay_steps=args.steps, decay_lr=args.end_lr)
    tx = optimizer.create_optimizer(optimizer.AdamW(clip_gradient_norm=1.), schedule)
    ema_decay = args.ema_decay or None
    initialize = make_initializer(spec, data.scales, tx, ema_decay, group=args.group, lora=lora)
    init_key, train_key = jax.random.split(jax.random.key(args.seed))
    with sharding.set_mesh(mesh):
        state_shape, frozen_shape = jax.eval_shape(initialize, init_key)
    state_sharding = sharding.fsdp_sharding(state_shape, mesh)
    frozen_sharding = sharding.fsdp_sharding(frozen_shape, mesh)
    placements = state_sharding, frozen_sharding
    if v4:
        counts = parameter_counts(nnx.State.merge(state_shape.params, frozen_shape))
        print("V4_G_PARAMETERS", json.dumps(counts), flush=True)
    print(f"{event}_PLAN", json.dumps({
        "devices": device_count, "backend": jax.default_backend(), "fsdp_devices": fsdp_devices,
        "micro_batch_size": args.micro_batch_size, "accumulation_steps": args.accumulation_steps,
        "effective_batch_size": effective_batch, "trainable_parameters": sum(
            math.prod(x.shape) for x in jax.tree.leaves(state_shape.params)),
        "frozen_parameters": sum(math.prod(x.shape) for x in jax.tree.leaves(frozen_shape)),
        "persistent_gib_per_device": round(memory_gib(state_shape, state_sharding)
                                           + memory_gib(frozen_shape, frozen_sharding), 3),
        "gradient_buffer_gib_per_device": round(memory_gib(state_shape.params, state_sharding.params), 3),
        "official_coverage": bool(data.manifest.get("official_coverage")), "manifest_rows": len(data.samples),
        "planned_optimizer_updates": args.steps, "optimizer_updates": 0,
    }), flush=True)
    if args.mode == "plan":
        return

    collate = Collator(project, spec, prompt_slots=args.prompt_slots)
    checkpoint = project / "models/pi05_base/params"
    backward_check = args.mode == "backward-check"
    micro_count = 1 if backward_check else args.accumulation_steps
    functions = gradient_functions(state_sharding, frozen_sharding, batch_sharding, replicated, micro_count,
                                   objective=args.probe_objective)
    batch_layout = (batch_sharding, replicated)
    if backward_check or args.mode == "update-check":
        state, frozen = initialize_from_base(checkpoint, state_shape, frozen_shape, placements,
                                             initialize, init_key, mesh, replicated)
        indices = data.batch_indices(0, micro_count * args.micro_batch_size, args.seed)
        batches = list(batch_reader(data, collate, indices, args.micro_batch_size))
        for trial in range(args.probe_repeats):
            start_time = time.monotonic()
            key = train_key if backward_check else jax.random.fold_in(train_key, 0)
            with sharding.set_mesh(mesh):
                state, metrics = run_update(state, frozen, batches, key, micro_count, functions, batch_layout,
                                            probe_tau=.55 if backward_check else None,
                                            report_v4_gradients=v4)
            jax.block_until_ready(state)
            elapsed = time.monotonic() - start_time
            check = "BACKWARD" if backward_check else "UPDATE_CHECK"
            print(f"{event}_{check}", json.dumps({"optimizer_updates": int(state.step), "samples": len(indices),
                  "trial": trial + 1, "elapsed_sec": round(elapsed, 3),
                  "samples_per_second": len(indices) / max(elapsed, 1e-9),
                  "device_peak_gib": device_peaks(), **metrics}), flush=True)
        return

    output = args.output.resolve()
    assets = checkpoint_assets(project)
    norm_json = normalize.serialize_json(assets.data_config().norm_stats).encode()
    checkpoint_format = V4_CHECKPOINT_FORMAT if v4 else LORA_CHECKPOINT_FORMAT if lora else CHECKPOINT_FORMAT
    run = dict(format=checkpoint_format, group=args.group,
               manifest_sha256=data.digest, scales=data.scales,
               norm_stats_sha256=hashlib.sha256(norm_json).hexdigest(),
               base_metadata_sha256=hashlib.sha256((checkpoint / "_METADATA").read_bytes()).hexdigest(),
               device_count=device_count, fsdp_devices=fsdp_devices, micro_batch_size=args.micro_batch_size,
               accumulation_steps=micro_count, effective_batch_size=effective_batch, seed=args.seed, steps=args.steps,
               peak_lr=args.lr, end_lr=args.end_lr, warmup_steps=args.warmup, ema_decay=ema_decay,
               save_every=args.save_every, save_every_minutes=args.save_every_minutes, keep_period=args.keep_period)
    if lora:
        run.update(paligemma_variant=spec.paligemma_variant, action_expert_variant=spec.action_expert_variant,
                   frozen_parameter_dtype="bfloat16", trainable_parameters="lora_v32_action_time")
    if v4:
        run.update(frozen_parameter_dtype="bfloat16", trainable_parameters="siglip_sq_key_action_expert_drf")
    if args.prompt_slots is not None:
        run["prompt_slots"] = args.prompt_slots
    with open_checkpoint_run(output, run, resume=args.resume, keep_period=args.keep_period) as manager:
        latest = manager.latest_step()
        if latest is None:
            state, frozen = initialize_from_base(checkpoint, state_shape, frozen_shape, placements,
                                                 initialize, init_key, mesh, replicated)
        else:
            target = jax.tree.map(lambda value, place: jax.ShapeDtypeStruct(value.shape, value.dtype, sharding=place),
                                  state_shape, state_sharding)
            state = restore_checkpoint(manager, target, latest)
            frozen = frozen_shape
            if lora or v4:
                frozen.replace_by_pure_dict(load_base(checkpoint, frozen_shape, mesh, frozen_only=True))
            if int(state.step) != latest:
                raise ValueError(f"Checkpoint folder step {latest} differs from its training state")

        start = int(state.step)
        if args.resume:
            print(f"{event}_RESUME", json.dumps({"last_completed_step": start, "checkpoint_step": latest}),
                  flush=True)
        if start == args.steps:
            return
        interval_sec = 60 * args.save_every_minutes
        last_saved = start
        last_save = time.monotonic()
        learning_rate = schedule.create()
        def load_batches(step):
            indices = data.batch_indices(step, effective_batch, args.seed)
            return list(batch_reader(data, collate, indices, args.micro_batch_size))

        with (track_experiment(project, output, run, project=args.swanlab_project, workspace=args.swanlab_workspace,
                               mode=args.swanlab_mode, run_id=args.swanlab_run_id,
                               require_cloud=args.swanlab_require_cloud) as tracker,
              stop_after_update() as stop, ThreadPoolExecutor(max_workers=1) as reader):
            if args.swanlab_require_cloud:
                tracker.log({"train/samples": start * effective_batch}, step=start)
            pending = reader.submit(load_batches, start)
            for step in range(start, args.steps):
                if stop() is not None:
                    break
                t0 = time.monotonic()
                batches = pending.result()
                if step + 1 < args.steps:
                    pending = reader.submit(load_batches, step + 1)
                with sharding.set_mesh(mesh):
                    state, metrics = run_update(state, frozen, batches, jax.random.fold_in(train_key, step), micro_count,
                                                functions, batch_layout, stop=stop)
                if metrics is None:
                    break
                jax.block_until_ready(state)
                completed = step + 1
                elapsed = time.monotonic() - t0
                record = dict(step=completed, samples=completed * effective_batch, elapsed_sec=round(elapsed, 3),
                              samples_per_second=effective_batch / max(elapsed, 1e-9),
                              learning_rate=float(learning_rate(step)), **metrics)
                timed_save = interval_sec > 0 and time.monotonic() - last_save >= interval_sec
                if ((completed == 1 and not (lora or v4)) or completed == args.steps
                        or completed % args.save_every == 0 or timed_save
                        or stop() is not None):
                    save_checkpoint(manager, state, assets, completed, event=f"{event}_CHECKPOINT")
                    last_saved = completed
                    last_save = time.monotonic()
                print(f"{event}_STEP", json.dumps(record), flush=True)
                if tracker is not None:
                    tracker.log({f"train/{name}": value for name, value in record.items() if name != "step"},
                                step=completed)

            completed = int(state.step)
            if completed > last_saved:
                save_checkpoint(manager, state, assets, completed, event=f"{event}_CHECKPOINT")
            if stop() is not None and completed < args.steps:
                print(f"{event}_STOPPED", json.dumps({"step": completed, "signal": stop()}), flush=True)
                raise SystemExit(128 + stop())
            print(f"{event}_DONE", completed, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

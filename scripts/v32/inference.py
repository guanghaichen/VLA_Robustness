"""Load paired V3.2 checkpoints and run the LIBERO policy input/output path."""

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import time

import flax.nnx as nnx
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi import transforms
from openpi.models import model as openpi_model
from openpi.policies import libero_policy
from openpi.shared import nnx_utils, normalize
from openpi.training import config

from .adapters import LORA_CHECKPOINT_FORMAT, lora_spec, trainable_f_parameter
from .full_model import create_full_model
from .pointmap import PATCHES, prepare_geometry, read_rgbd


GEOMETRY_KEY = "v32_geometry"
GEOMETRY_FIELDS = {
    "patch_xyz_m": (np.float32, (2, PATCHES, 3)),
    "patch_valid": (np.bool_, (2, PATCHES)),
    "pair_left": (np.int32, (PATCHES,)),
    "pair_right": (np.int32, (PATCHES,)),
    "pair_valid": (np.bool_, (PATCHES,)),
}


def attach_geometry(element, env, observation):
    """Attach only live RGB-D input fields, and report geometry availability."""
    geometry, _, _, _ = prepare_geometry(read_rgbd(env, observation, allow_missing_depth=True))
    element[GEOMETRY_KEY] = geometry
    return {
        "external_valid_patches": int(geometry["patch_valid"][0].sum()),
        "wrist_valid_patches": int(geometry["patch_valid"][1].sum()),
        "pairs": int(geometry["pair_valid"].sum()),
    }


def checkpoint_protocol(checkpoint):
    """Read the persisted training configuration for this finalized checkpoint."""
    checkpoint = Path(checkpoint).resolve()
    manifest = checkpoint.parent / "run.json"
    data = manifest.read_bytes()
    run = json.loads(data)
    if run.get("format") not in ("opoa-v32-f-full-v1", LORA_CHECKPOINT_FORMAT) or run.get("group") != "F":
        raise ValueError(f"{checkpoint}: expected a finalized V3.2 F checkpoint")
    params = checkpoint / "params"
    if not (params / "_METADATA").is_file():
        raise FileNotFoundError(f"Missing Orbax parameter metadata in {params}")
    stats_path = checkpoint / "assets/physical-intelligence/libero/norm_stats.json"
    norm_digest = hashlib.sha256(stats_path.read_bytes()).hexdigest()
    if run.get("norm_stats_sha256") != norm_digest:
        raise ValueError(f"{stats_path}: statistics differ from the training configuration")
    protocol = {
        "group": "F",
        "run_sha256": hashlib.sha256(data).hexdigest(),
        "params_metadata_sha256": hashlib.sha256((params / "_METADATA").read_bytes()).hexdigest(),
        "norm_stats_sha256": norm_digest,
        "inference_parameter_dtype": "bfloat16",
    }
    return run, protocol, stats_path.parent


def restore_lora_policy_params(project, run, tuned):
    base_dir = project / "models/pi05_base/params"
    digest = hashlib.sha256((base_dir / "_METADATA").read_bytes()).hexdigest()
    if digest != run.get("base_metadata_sha256"):
        raise ValueError(f"{base_dir}: π0.5 base differs from the LoRA training run")
    tree = openpi_model.restore_params(base_dir, restore_type=np.ndarray, dtype=jnp.bfloat16)
    base = traverse_util.flatten_dict(tree)
    changes = traverse_util.flatten_dict(tuned)
    expected = {path for path, value in base.items() if trainable_f_parameter(path, value)}
    if expected != base.keys() & changes.keys() or any(
        not trainable_f_parameter(path, value) for path, value in changes.items()
    ):
        raise ValueError("The LoRA checkpoint has missing or unexpected trainable parameters")
    return traverse_util.unflatten_dict({**base, **changes})


def _batch_geometry(payload):
    if not isinstance(payload, Mapping) or payload.keys() != GEOMETRY_FIELDS.keys():
        raise ValueError("F requires the five V3.2 geometry fields from synchronized RGB-D")
    batch = {}
    for key, (dtype, shape) in GEOMETRY_FIELDS.items():
        arr = np.asarray(payload[key])
        if arr.dtype != np.dtype(dtype) or arr.shape != shape:
            raise ValueError(f"Invalid {key} dtype/shape {arr.dtype} {arr.shape}, expected {dtype} {shape}")
        batch[key] = jnp.asarray(arr)[None, ...]
    return batch


class V32Policy:
    def __init__(self, model, spec, norm_stats, num_steps, metadata):
        model_transforms = config.ModelTransformFactory()(spec)
        self._input_transform = transforms.compose([
            libero_policy.LiberoInputs(model_type=spec.model_type),
            transforms.Normalize(norm_stats, use_quantiles=True),
            *model_transforms.inputs,
        ])
        self._output_transform = transforms.compose([
            *model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=True),
            libero_policy.LiberoOutputs(),
        ])
        self._sample_actions = nnx_utils.module_jit(model.sample_actions)
        self._rng = jax.random.key(0)
        self.num_steps = num_steps
        self.metadata = metadata

    def infer(self, observation, *, noise=None):
        inputs = dict(observation)
        geometry = _batch_geometry(inputs.pop(GEOMETRY_KEY, None))
        batch = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], self._input_transform(inputs))
        rng, sample_rng = jax.random.split(self._rng)
        if noise is not None:
            noise = jnp.asarray(noise)
            if noise.ndim == 2:
                noise = noise[None, ...]
        start = time.monotonic()
        actions = self._sample_actions(sample_rng, openpi_model.Observation.from_dict(batch),
                                       geometry=geometry, num_steps=self.num_steps, noise=noise)
        outputs = self._output_transform({"state": np.asarray(batch["state"][0]),
                                          "actions": np.asarray(actions[0])})
        if outputs["actions"].shape != (10, 7) or not np.isfinite(outputs["actions"]).all():
            raise FloatingPointError("Policy returned invalid LIBERO actions")
        outputs["policy_timing"] = {"infer_ms": (time.monotonic() - start) * 1000}
        self._rng = rng
        return outputs


def create_policy(project, checkpoint, *, num_steps=10):
    """Load F with its fixed training scales and checkpoint normalization."""
    if num_steps < 1:
        raise ValueError("Denoising requires at least one Euler step")
    checkpoint = Path(checkpoint).resolve()
    run, protocol, stats_path = checkpoint_protocol(checkpoint)
    spec = config.get_config("pi05_libero").model
    # Match the pinned OpenPI deployment dtype and avoid a device FP32 master copy.
    params = openpi_model.restore_params(checkpoint / "params", restore_type=np.ndarray, dtype=jnp.bfloat16)
    if run["format"] == LORA_CHECKPOINT_FORMAT:
        spec = lora_spec(spec)
        if (run["paligemma_variant"], run["action_expert_variant"]) != (
            spec.paligemma_variant, spec.action_expert_variant,
        ):
            raise ValueError("The LoRA variants differ from the supported training configuration")
        params = restore_lora_policy_params(Path(project), run, params)
        protocol["base_metadata_sha256"] = run["base_metadata_sha256"]
    graph, state = create_full_model(project, spec, "F", 0, run["scales"],
                                     checkpoint_params=params, include_drf=False)
    model = nnx.merge(graph, state)
    model.eval()
    return V32Policy(model, spec, normalize.load(stats_path), num_steps, protocol)

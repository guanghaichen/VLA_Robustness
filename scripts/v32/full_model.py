"""π0.5 runtime for the matched baseline, V3.2 F and V4.0 G."""

from functools import cache
import math

import flax.nnx as nnx
from flax import traverse_util
from flax.nnx.bridge import variables as bridge_variables
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import gemma, model as openpi_model
from openpi.models.pi0 import Pi0, make_attn_mask

from v32.model import (GRID, gather_tokens, normalize_patch_xyz, pair_mask, prefix_geometry,
                       preprocess_rgbd_observation, v32_gemma, value_gate)
from v4.attention import SceneGeometry, append_scene
from v4.parameters import SCENE_QUERIES


def new_parameters(spec, rng, *, group="F", include_drf=True):
    """Initialize the added leaves without materializing baseline weights."""
    vision = gemma.get_config(spec.paligemma_variant)
    if group == "G":
        extra = dict(
            v4_sq=.01 * jax.random.normal(jax.random.fold_in(rng, 7), (SCENE_QUERIES, vision.width)),
            v4_sq_projection=jnp.zeros((3, vision.width), jnp.float32),
            v4_key_projection=jnp.zeros((3, vision.num_kv_heads * vision.head_dim), jnp.float32),
        )
    else:
        extra = {"v32_geometry_projection": jnp.zeros((3, vision.width), jnp.float32)}
    if include_drf:
        action = gemma.get_config(spec.action_expert_variant)
        shapes = dict(readout=(vision.num_heads, 4), mean_key=(vision.width, 16),
                      mean_query=(action.width, 4, 16), mean_bias=(action.width, 4))
        keys = jax.random.split(rng, len(shapes))
        extra["v32_drf_head"] = {
            name: .01 * jax.random.normal(key, shape, dtype=jnp.float32)
            for (name, shape), key in zip(shapes.items(), keys, strict=True)
        }
        extra["v32_drf_head"]["mean_bias_offset"] = jnp.zeros(4, jnp.float32)
    return extra


@cache
def fused_llm(vision_variant, action_variant, dtype):
    implementation, _ = v32_gemma()
    return implementation.Module(
        configs=[implementation.get_config(name) for name in (vision_variant, action_variant)],
        embed_dtype=dtype, adarms=True,
    )


class FullPi05(Pi0):
    def __init__(self, spec, rng, xyz_rms_m, drf_s0_m, *, group, include_drf):
        super().__init__(spec, nnx.Rngs(rng))
        # These are static inputs, not optimizer leaves.
        self.group = group
        self.xyz_rms_m = xyz_rms_m
        self.drf_s0_m = drf_s0_m
        self.variants = spec.paligemma_variant, spec.action_expert_variant, spec.dtype
        self.libero_lora = group == "F" and spec.paligemma_variant == "gemma_2b_lora"
        if group in ("F", "G"):
            extra = new_parameters(spec, jax.random.fold_in(rng, 1), group=group, include_drf=include_drf)
            head = extra.pop("v32_drf_head", None)
            for name, value in extra.items():
                setattr(self, name, nnx.Param(value))
            if head is not None:
                self.v32_drf_head = nnx.Dict({key: nnx.Param(value) for key, value in head.items()})

    def _variables(self):
        bridge = self.PaliGemma.llm
        return bridge_variables.nnx_attrs_to_linen_vars(
            {key: getattr(bridge, key) for key in bridge.linen_attributes}
        )

    def _prefix(self, observation, geometry):
        if self.group == "G" or (self.libero_lora and geometry is not None):
            # LIBERO provides two cameras. The masked placeholder has no live keys.
            keys = ("base_0_rgb", "left_wrist_0_rgb")
            observation = observation.replace(
                images={key: observation.images[key] for key in keys},
                image_masks={key: observation.image_masks[key] for key in keys},
            )
        prefix, mask, ar = self.embed_prefix(observation)
        if self.group == "pi05" or geometry is None:
            return prefix, mask, ar, None, None
        batch = prefix.shape[0]
        cells = GRID**2
        xyz = geometry["patch_xyz_m"].reshape(batch, 2*cells, 3)
        valid = geometry["patch_valid"].reshape(batch, 2*cells)
        if self.group == "G":
            cameras = mask[:, :2*cells].reshape(batch, 2, cells).all(axis=-1)
            _, live = normalize_patch_xyz(xyz.reshape(batch, 2, cells, 3), valid.reshape(batch, 2, cells),
                                          cameras, self.xyz_rms_m)
            prefix, mask, ar = append_scene(prefix, mask, ar, self.v4_sq.value)
        else:
            prefix, live = prefix_geometry(prefix, mask, xyz, valid, self.v32_geometry_projection.value,
                                           self.xyz_rms_m)
        pairs = pair_mask(geometry["pair_left"], geometry["pair_right"], geometry["pair_valid"], live)
        return prefix, mask, ar, live, pairs

    def _scene_geometry(self, geometry, live):
        if self.group != "G":
            return None
        xyz = jnp.where(live[..., None], geometry["patch_xyz_m"], 0.).reshape(live.shape[0], -1, 3)
        return SceneGeometry(xyz / self.xyz_rms_m, live.reshape(live.shape[0], -1),
                             self.v4_sq_projection.value, self.v4_key_projection.value)

    def compute_loss(self, rng, observation, actions, *, train=False, geometry=None):
        """Compute the scalar training loss through the standard model method."""
        return loss_terms(self, rng, (observation, actions, geometry), train=train)[0]

    def sample_actions(self, rng, observation, *, geometry=None, num_steps=10, noise=None):
        """Sample normalized actions with the pinned native π0.5 Euler loop."""
        if self.group == "pi05" or (self.group == "F" and geometry is None):
            return super().sample_actions(rng, observation, num_steps=num_steps, noise=noise)
        obs = preprocess_rgbd_observation(None, observation, train=False)
        if geometry is None:
            batch, cells = obs.state.shape[0], GRID**2
            geometry = dict(patch_xyz_m=jnp.zeros((batch, 2, cells, 3), jnp.float32),
                            patch_valid=jnp.zeros((batch, 2, cells), bool),
                            pair_left=jnp.zeros((batch, cells), jnp.int32),
                            pair_right=jnp.zeros((batch, cells), jnp.int32),
                            pair_valid=jnp.zeros((batch, cells), bool))
        prefix, pm, pa, live, pairs = self._prefix(obs, geometry)
        llm = fused_llm(*self.variants)
        variables = self._variables()
        _, kv_cache = llm.apply(variables, [prefix, None], jnp.cumsum(pm, axis=1)-1,
                                make_attn_mask(pm, pa), scene=self._scene_geometry(geometry, live))
        alpha = value_gate(kv_cache[1][-1], pairs)
        dt = -1.0 / num_steps
        if noise is None:
            noise = jax.random.normal(rng, (prefix.shape[0], self.action_horizon, self.action_dim))

        def step(carry):
            xt, time = carry
            suffix, sm, sa, condition = self.embed_suffix(obs, xt, jnp.broadcast_to(time, prefix.shape[:1]))
            attention = jnp.concatenate((
                jnp.broadcast_to(pm[:, None, :], (pm.shape[0], suffix.shape[1], pm.shape[1])),
                make_attn_mask(sm, sa),
            ), axis=-1)
            positions = pm.sum(axis=-1, keepdims=True) + jnp.cumsum(sm, axis=-1) - 1
            (_, hidden), _ = llm.apply(variables, [None, suffix], positions, attention, [None, condition],
                                        kv_cache=kv_cache, pairs=pairs, cached_alpha=alpha)
            return xt + dt*self.action_out_proj(hidden[:, -self.action_horizon:]), time + dt

        output, _ = jax.lax.while_loop(lambda carry: carry[1] >= -dt/2, step, (noise, 1.0))
        return output


def make_model(spec, rng, xyz_rms_m, drf_s0_m, *, group="F", include_drf=True):
    """Construct an unsharded model or an abstract skeleton inside JAX tracing."""
    if group not in ("pi05", "F", "G") or not spec.pi05 or spec.discrete_state_input:
        raise ValueError("Expected the matched pi05_libero baseline or a geometry model")
    if group == "G" and (spec.paligemma_variant, spec.action_expert_variant) != ("gemma_2b", "gemma_300m"):
        raise ValueError("V4 G uses the original π0.5 VLM and action expert")
    if not all(math.isfinite(scale) and scale >= 1e-6 for scale in (xyz_rms_m, drf_s0_m)):
        raise ValueError("Use fixed positive train-split scales in meters")
    return FullPi05(spec, rng, float(xyz_rms_m), float(drf_s0_m), group=group, include_drf=include_drf)


def create_full_model(project, spec, group, seed, scales, *, checkpoint_params=None, include_drf=True):
    """Restore the full tree for a single-device caller, optionally dropping the DRF head."""
    key = jax.random.key(seed)
    model = nnx.eval_shape(lambda rng: make_model(spec, rng, scales["xyz_rms_m"], scales["drf_s0_m"],
                                                group=group, include_drf=include_drf), key)
    graph, expected = nnx.split(model, nnx.Param)
    if checkpoint_params is None:
        checkpoint = project/"models/pi05_base/params"
        params = openpi_model.restore_params(checkpoint, restore_type=np.ndarray)
        if group in ("F", "G"):
            params = {**params, **new_parameters(spec, jax.random.fold_in(key, 1),
                                                group=group, include_drf=include_drf)}
    else:
        params = dict(checkpoint_params)
        if not include_drf and group in ("F", "G"):
            params.pop("v32_drf_head", None)
    target = traverse_util.flatten_dict(expected.to_pure_dict())
    loaded = traverse_util.flatten_dict(params)
    if target.keys() != loaded.keys():
        missing, unexpected = target.keys() - loaded.keys(), loaded.keys() - target.keys()
        raise ValueError(f"Checkpoint layout differs: missing {sorted(missing)}, unexpected {sorted(unexpected)}")
    values = {}
    for path, shape in target.items():
        if loaded[path].shape != shape.shape:
            raise ValueError(f"Wrong shape for {path}: {loaded[path].shape}, expected {shape.shape}")
        # Keep the checkpoint's storage dtype for deployment. The trainer
        # explicitly restores its chosen master precision with sharding.
        values[path] = jnp.asarray(loaded[path])
    expected.replace_by_pure_dict(traverse_util.unflatten_dict(values))
    return graph, expected


def _sample_tau(rng, batch_size, probe_tau):
    if probe_tau is not None:
        return jnp.full((batch_size,), probe_tau, dtype=jnp.float32)
    return jax.random.beta(rng, 1.5, 1., (batch_size,))*.999+.001


def _label_mask(geometry, valid, tau):
    cells = GRID**2
    keys = geometry["drf_keys"]
    offsets = jnp.arange(valid.shape[1])[None, :, None] * cells
    in_camera = (keys >= offsets) & (keys < offsets+cells)
    safe = jnp.where(in_camera, keys, offsets)
    usable = gather_tokens(valid.reshape(valid.shape[0], -1), safe)
    points = geometry["drf_point_valid"] & in_camera & usable
    timing = (tau >= .3) & (tau <= .8)
    active = points[:, :, None, :] & geometry["action_mask"][:, None, :, None] & timing[:, None, None, None]
    return safe, points, active


def _drf_stats(active, keypoints, huber=None):
    def by_group(values):
        # B, cam, action, (near/FPS), slot, keypoint
        shaped = values.reshape(*values.shape[:3], 2, 32, values.shape[-1])
        return shaped.sum(axis=(0, 2, 4, 5)).T

    counts = by_group(active[..., None]) * keypoints
    return counts if huber is None else (counts, by_group(huber))


def drf_counts(rng, batch, *, probe_tau=None):
    """Return valid Huber scalar counts ordered by local/FPS group, then camera."""
    obs, actions, geometry = batch
    _, _, time_key = jax.random.split(rng, 3)
    tau = _sample_tau(time_key, actions.shape[0], probe_tau)
    camera_valid = jnp.stack((obs.image_masks["base_0_rgb"], obs.image_masks["left_wrist_0_rgb"]), axis=-1)
    _, live = normalize_patch_xyz(geometry["patch_xyz_m"], geometry["patch_valid"], camera_valid, 1.)
    _, _, active = _label_mask(geometry, live, tau)
    return _drf_stats(active, geometry["drf_target_m"].shape[-1])


def _drf_objective(selected, prefix, suffix, keys, valid, active, target, scale, head, denominators):
    batch, kv, groups, horizon, cameras, points = selected.shape
    scores = selected.transpose(0, 4, 3, 5, 1, 2).reshape(batch, cameras, horizon, points, kv*groups)
    valid = valid[:, :, None, :, None]
    count = jnp.maximum(valid.sum(axis=3, keepdims=True), 1)
    centered = jnp.where(valid, scores - jnp.where(valid, scores, 0.).sum(axis=3, keepdims=True)/count, 0.)
    relative = centered @ head["readout"].value

    projected_key = gather_tokens(prefix, keys) @ head["mean_key"].value
    projected_query = jnp.einsum("bhd,dkj->bhkj", suffix, head["mean_query"].value)
    bias = suffix @ head["mean_bias"].value + head["mean_bias_offset"].value
    cue = jnp.einsum("bvpr,bhkr->bvhpk", projected_key, projected_query) / math.sqrt(projected_key.shape[-1])
    cue = cue + bias[:, None, :, None, :]
    mean = jnp.where(valid, cue, 0.).sum(axis=3, keepdims=True)/count
    mask = active[..., None]
    residual = jnp.where(mask, relative + mean, 0.) - jnp.where(mask, target, 0.) / scale
    absolute = jnp.abs(residual)
    huber = jnp.where(absolute <= 1., .5*residual**2, absolute-.5)
    counts, numerators = _drf_stats(active, target.shape[-1], huber)
    denom = counts if denominators is None else denominators
    groups_per_camera = (denom > 0).sum(axis=0)
    camera_losses = (numerators / jnp.maximum(denom, 1)).sum(axis=0) / jnp.maximum(groups_per_camera, 1)
    return camera_losses.sum() / jnp.maximum((groups_per_camera > 0).sum(), 1)


def loss_terms(model, rng, batch, *, train=True, probe_tau=None, drf_denominators=None, fm_weight=1.):
    """Differentiate the complete image-to-action path and share its final scores with DRF."""
    observation, actions, geometry = batch
    preprocess_key, noise_key, time_key = jax.random.split(rng, 3)
    obs = preprocess_rgbd_observation(preprocess_key, observation, train=train)
    noise = jax.random.normal(noise_key, actions.shape)
    tau = _sample_tau(time_key, actions.shape[0], probe_tau)
    t = tau[:, None, None]
    prefix, pm, pa, live, pairs = model._prefix(obs, geometry)
    suffix, sm, sa, condition = model.embed_suffix(obs, t*noise + (1-t)*actions, tau)
    input_mask = jnp.concatenate((pm, sm), axis=1)
    attention = make_attn_mask(input_mask, jnp.concatenate((pa, sa)))
    positions = jnp.cumsum(input_mask, axis=1)-1
    if model.group in ("F", "G"):
        if geometry is None or not hasattr(model, "v32_drf_head"):
            raise ValueError("The geometry loss requires a training model and aligned DRF labels")
        keys, usable, active = _label_mask(geometry, live, tau)
        llm = fused_llm(*model.variants)
        result, capture = llm.apply(model._variables(), [prefix, suffix], positions, attention, [None, condition],
                                    pairs=pairs, readout_keys=keys, scene=model._scene_geometry(geometry, live),
                                    mutable=["v32"])
        (prefix_out, suffix_out), _ = result
        selected = capture["v32"]["layers"]["attn"]["selected"][0][-1]
        drf = _drf_objective(selected, prefix_out, suffix_out, keys, usable, active,
                             geometry["drf_target_m"], model.drf_s0_m, model.v32_drf_head, drf_denominators)
        pairs_count = pairs[-1].sum()
    else:
        (_, suffix_out), _ = model.PaliGemma.llm([prefix, suffix], positions=positions, mask=attention,
                                                 adarms_cond=[None, condition])
        drf, pairs_count = jnp.float32(0.), jnp.int32(0)
    velocity = model.action_out_proj(suffix_out[:, -model.action_horizon:])
    fm = jnp.mean(jnp.square(velocity - (noise-actions)))
    return fm_weight*fm + .1*drf, dict(fm=fm, drf=drf, pairs=pairs_count,
                                        active_tau=((tau >= .3) & (tau <= .8)).sum())

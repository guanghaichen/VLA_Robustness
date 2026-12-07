"""V3.2 geometry, attention and loss path for the pinned OpenPI checkout."""

import hashlib
import inspect
from pathlib import Path
import sys
import types

import augmax
import jax
import jax.numpy as jnp
from openpi.models import gemma, model

from v4.attention import adjust_attention
from v4.parameters import SCENE_QUERIES

GRID = 16
PINNED_GEMMA_SHA256 = "7e42ada4ae7e9995f0ef3e33a0c224758323c2015e2d9d72ec15726a8a001d2a"


def preprocess_rgbd_observation(rng, observation, *, train, global_size=None, start=0):
    """Use the native resize and masks once, with photometric augmentation only."""
    prepared = model.preprocess_observation(None, observation, train=False)
    if not train:
        return prepared

    jitter = augmax.Chain(augmax.ColorJitter(brightness=.3, contrast=.4, saturation=.5))
    images = {}
    for view_id, (name, image) in enumerate(prepared.images.items()):
        keys = jax.random.split(jax.random.fold_in(rng, view_id), global_size or image.shape[0])
        keys = keys[start:start + image.shape[0]]
        colored = 2 * jax.vmap(jitter)(keys, (image + 1) / 2) - 1
        images[name] = jnp.where(prepared.image_masks[name][:, None, None, None], colored, image)
    return prepared.replace(images=images)


def normalize_patch_xyz(xyz, patch_depth_valid, rgb_camera_valid, xyz_rms_m):
    """Mask depth separately so a good RGB camera remains enabled."""
    valid = patch_depth_valid & rgb_camera_valid[..., None] & jnp.isfinite(xyz).all(axis=-1)
    safe = jnp.where(valid[..., None], xyz, 0.)
    return safe / jnp.maximum(xyz_rms_m, 1e-6), valid


def eligible_pairs(external, wrist, pair_valid, geometry_valid):
    """Apply endpoint validity to batched full-prefix token indices."""
    per_view = GRID**2
    external_ok = (0 <= external) & (external < per_view)
    wrist_ok = (per_view <= wrist) & (wrist < 2 * per_view)
    ext_valid = jnp.take_along_axis(geometry_valid[:, 0], jnp.where(external_ok, external, 0), axis=1)
    wrist_valid = jnp.take_along_axis(
        geometry_valid[:, 1], jnp.where(wrist_ok, wrist - per_view, 0), axis=1
    )
    return pair_valid & external_ok & wrist_ok & ext_valid & wrist_valid


def prefix_geometry(visual, mask, xyz, valid, weight, scale):
    # Mask before the projection: NaN * 0 still produces NaN.
    n, cells = xyz.shape[1], GRID**2
    camera_mask = mask[:,:n].reshape(-1,2,cells).all(axis=-1)
    normalized, live = normalize_patch_xyz(xyz.reshape(-1,2,cells,3),valid.reshape(-1,2,cells),
                                           camera_mask,scale)
    shift = (normalized.reshape(-1,n,3) @ weight).astype(visual.dtype)
    return visual.at[:, :n, :].add(shift), live


def pair_mask(left, right, selected, live):
    keep = eligible_pairs(left,right,selected,live)
    return jnp.where(keep,left,0),jnp.where(keep,right,0),keep


def gather_last(array, indices):
    return jax.vmap(lambda x, i: jnp.take(x, i, axis=-1))(array, indices)


def gather_tokens(array, indices):
    return jax.vmap(lambda x, i: x[i])(array, indices)


def value_gate(values, pairs):
    external, wrist, valid = pairs
    x, y = (gather_tokens(values, i).astype(jnp.float32) for i in (external, wrist))
    norms = jnp.sum(x*x + y*y, axis=-1)
    score = jnp.sum(2*x*y, axis=-1) / (norms + 1e-8)
    usable = valid[..., None] & (norms > 1e-8) & jnp.isfinite(norms) & jnp.isfinite(score)
    alpha = jnp.where(usable, 0.5*jnp.clip(score, 0., 1.), 0.)
    return jax.lax.stop_gradient(alpha)


def writeback(logits, values, pairs, action_count, cached_alpha=None):
    external, wrist, valid = pairs
    a = value_gate(values, pairs) if cached_alpha is None else cached_alpha
    action_scores = logits[..., -action_count:, :]
    external_scores, wrist_scores = (gather_last(action_scores, i) for i in (external, wrist))
    valid_columns = valid[:, None, None, None, :]
    count = jnp.maximum(valid_columns.sum(axis=-1, keepdims=True), 1)
    diff = jnp.where(valid_columns, wrist_scores - external_scores, 0.)
    centered = diff - (diff.sum(axis=-1, keepdims=True) / count)
    delta = jnp.where(valid_columns, centered * a.transpose(0, 2, 1)[:, :, None, None, :], 0.)
    revised = jax.vmap(lambda scores, indices, d: scores.at[..., indices].add(d))(
        action_scores, external, delta
    )
    return logits.at[..., -action_count:, :].set(revised), a


def v32_gemma():
    path = Path(inspect.getfile(gemma))
    source = path.read_text()
    if hashlib.sha256(source.encode()).hexdigest() != PINNED_GEMMA_SHA256:
        raise RuntimeError("OpenPI gemma.py differs from the version validated for V3.2")
    edited = source

    def edit(old, new):
        nonlocal edited
        if edited.count(old) != 1:
            raise ValueError(f"Unexpected pinned Gemma source near {old[:64]}")
        edited = edited.replace(old, new)

    attention_args = "final_layer, pairs, cached_alpha, readout_keys, scene"
    edit("def __call__(self, xs, positions, attn_mask, kv_cache):",
         f"def __call__(self, xs, positions, attn_mask, kv_cache, {attention_args}):")
    edit("        k = _apply_rope(k, positions=positions)",
         "        raw_keys = k\n        k = _apply_rope(k, positions=positions)")
    marker = "        masked_logits = jnp.where"
    edit(marker, """        cache_keys = k
        sq_shift = None
        if scene is not None and xs[0] is not None:
            logits, cache_keys, sq_shift = adjust_attention(
                logits, q, k, raw_keys, positions, xs, scene, final_layer, _apply_rope
            )
        if pairs is not None and xs[1] is not None:
            logits = jax.lax.cond(
                final_layer, lambda: writeback(logits, v, pairs, xs[1].shape[1], cached_alpha)[0],
                lambda: logits,
            )
        if readout_keys is not None and xs[1] is not None:
            selected = jax.lax.cond(
                final_layer,
                lambda: gather_last(logits[..., -xs[1].shape[1]:, :], readout_keys),
                lambda: jnp.zeros((*logits.shape[:3], xs[1].shape[1], *readout_keys.shape[1:]), logits.dtype),
            )
            self.sow("v32", "selected", selected)
""" + marker)
    edit("        return out, (k, v)", "        return out, (cache_keys, v), sq_shift")
    edit("adarms_cond, deterministic=True):  # noqa: FBT002",
         f"adarms_cond, deterministic, {attention_args}):  # noqa: FBT002")
    edit("post_attn, kv_cache = attn(pre_attn, positions, attn_mask, kv_cache)",
         f"post_attn, kv_cache, sq_shift = attn(pre_attn, positions, attn_mask, kv_cache, {attention_args})")
    edit("        return xs, kv_cache\n",
         "        if sq_shift is not None:\n"
         "            xs[0] = xs[0].at[:, -SCENE_QUERIES:, :].add(sq_shift)\n"
         "        return xs, kv_cache\n")
    edit('variable_axes={"params": 0},', 'variable_axes={"params": 0, "v32": 0},')
    edit("            ),  # 0=kv_cache, 1=positions, 2=mask, 3=adarms_cond, 4=deterministic",
         "                0,\n" + "                nn.broadcast,\n" * 4 + "            ),")
    edit("        deterministic: bool = True,\n    ) -> tuple[Sequence",
         "        deterministic: bool = True,\n        pairs=None,\n        cached_alpha=None,\n"
         "        readout_keys=None,\n        scene=None,\n    ) -> tuple[Sequence")
    edit("self.layers(embedded, kv_cache, positions, mask, adarms_cond, deterministic)",
         "self.layers(embedded, kv_cache, positions, mask, adarms_cond, deterministic, "
         "jnp.arange(self.configs[0].depth) == self.configs[0].depth - 1, pairs, cached_alpha, readout_keys, scene)")
    module = types.ModuleType("_opoa_v32_gemma")
    module.__file__ = str(path)
    module.writeback = writeback
    module.gather_last = gather_last
    module.adjust_attention = adjust_attention
    module.SCENE_QUERIES = SCENE_QUERIES
    sys.modules[module.__name__] = module
    exec(compile(edited, str(path), "exec"), module.__dict__)
    return module, hashlib.sha256(source.encode()).hexdigest()


def drf_loss_from_selected(selected, prefix, suffix, keys, valid, step_valid, target, tau, scale, head):
    b, kv, groups, h, cameras, points = selected.shape
    selected = selected.transpose(0, 4, 3, 5, 1, 2).reshape(b, cameras, h, points, kv*groups)
    point_mask = valid[:, :, None, :, None]
    valid_count = jnp.maximum(point_mask.sum(axis=3, keepdims=True), 1)
    centered = jnp.where(point_mask, selected - jnp.where(point_mask, selected, 0.).sum(
        axis=3, keepdims=True) / valid_count, 0.)
    centered_d = jnp.einsum("bvhpj,jk->bvhpk", centered, head["readout"])

    k = gather_tokens(prefix, keys) @ head["mean_key"]
    q = jnp.einsum("bhd,dkj->bhkj", suffix, head["mean_query"])
    bias = suffix @ head["mean_bias"]
    if "mean_bias_offset" in head:
        bias = bias + head["mean_bias_offset"]
    mean_features = jnp.einsum("bvpr,bhkr->bvhpk", k, q) / jnp.sqrt(k.shape[-1])
    mean_features = mean_features + bias[:, None, :, None, :]
    mu = jnp.where(point_mask, mean_features, 0.).sum(axis=3, keepdims=True) / valid_count
    pred = scale * (centered_d + mu)
    active = point_mask & step_valid[:, None, :, None, None]
    active &= ((tau >= .3) & (tau <= .8))[:, None, None, None, None]
    error = jnp.where(active, pred - jnp.where(active, target, 0.), 0.) / scale
    abs_error = jnp.abs(error)
    huber = jnp.where(abs_error <= 1., 0.5*error**2, abs_error - .5)

    losses, groups_valid = [], []
    for group in (slice(0, 32), slice(32, 64)):
        count = active[:, :, :, group, :].sum(axis=(0, 2, 3, 4)) * target.shape[-1]
        losses.append(huber[:, :, :, group, :].sum(axis=(0, 2, 3, 4)) / jnp.maximum(count, 1))
        groups_valid.append(count > 0)
    valid_groups = jnp.sum(jnp.stack(groups_valid), axis=0)
    camera_losses = sum(losses) / jnp.maximum(valid_groups, 1)
    return camera_losses.sum() / jnp.maximum((valid_groups > 0).sum(), 1)

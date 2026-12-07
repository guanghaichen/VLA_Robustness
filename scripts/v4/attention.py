"""Scene-query aggregation and final-layer geometric keys in the native attention."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from v4.parameters import SCENE_QUERIES


class SceneGeometry(NamedTuple):
    xyz: jax.Array
    valid: jax.Array
    sq_projection: jax.Array
    key_projection: jax.Array


def append_scene(tokens, mask, boundaries, queries):
    queries = jnp.broadcast_to(queries.astype(tokens.dtype), (tokens.shape[0], *queries.shape))
    live = jnp.ones(queries.shape[:2], dtype=bool)
    scene_boundary = jnp.arange(queries.shape[1]) == 0
    return (jnp.concatenate((tokens, queries), axis=1), jnp.concatenate((mask, live), axis=1),
            jnp.concatenate((boundaries, scene_boundary)))


def scene_shift(logits, observation_length, geometry, dtype):
    """Renormalize the existing SQ scores over live visual keys for XYZ pooling."""
    start = observation_length - SCENE_QUERIES
    scores = logits[..., start:observation_length, :geometry.xyz.shape[1]].astype(jnp.float32)
    valid = geometry.valid[:, None, None, None, :]
    probability = jax.nn.softmax(jnp.where(valid, scores, jnp.finfo(jnp.float32).min), axis=-1)
    probability = jnp.where(valid, probability, 0.)
    centers = jnp.einsum("bkgsi,bid->bkgsd", probability, geometry.xyz).mean(axis=(1, 2))
    return (centers @ geometry.sq_projection).astype(dtype)


def geometric_keys(raw_keys, positions, geometry, rope):
    count = geometry.xyz.shape[1]
    raw = raw_keys[:, :count].astype(jnp.float32)
    delta = (geometry.xyz @ geometry.key_projection).reshape(raw.shape)
    delta = jnp.where(geometry.valid[..., None, None], delta, 0.)
    return rope(raw + delta, positions=positions[:, :count]).astype(raw_keys.dtype)


def adjust_attention(logits, queries, keys, raw_keys, positions, xs, geometry, final_layer, rope):
    """The prefix caches the adapted keys for later AE reads. Joint training changes AE logits only."""
    shift = jax.lax.cond(
        final_layer,
        lambda: jnp.zeros((xs[0].shape[0], SCENE_QUERIES, xs[0].shape[-1]), dtype=xs[0].dtype),
        lambda: scene_shift(logits, xs[0].shape[1], geometry, xs[0].dtype),
    )
    count = geometry.xyz.shape[1]
    if xs[1] is None:
        keys = jax.lax.cond(final_layer,
                            lambda: keys.at[:, :count].set(geometric_keys(raw_keys, positions, geometry, rope)),
                            lambda: keys)
    else:
        actions = xs[1].shape[1]

        def adapt_actions():
            adapted = geometric_keys(raw_keys, positions, geometry, rope)
            scores = jnp.einsum("BTKGH,BSKH->BKGTS", queries[:, -actions:], adapted,
                                preferred_element_type=jnp.float32)
            return logits.at[..., -actions:, :count].set(scores)

        logits = jax.lax.cond(final_layer, adapt_actions, lambda: logits)
    return logits, keys, shift

"""Explicit LoRA whitelist and fresh-checkpoint adapter initialization."""

import re

from flax import nnx, traverse_util
import jax
import jax.numpy as jnp

ATTENTION_LORA = re.compile(r"PaliGemma/llm/layers/attn/(?:q_einsum|kv_einsum|attn_vec_einsum)(_1)?/lora_[ab]")
FEEDFORWARD_LORA = re.compile(r"PaliGemma/llm/layers/mlp(_1)?/(?:gating_einsum|linear)_lora_[ab]")


def allow_adapter(path, _):
    name = "/".join(map(str, path))
    return bool(ATTENTION_LORA.fullmatch(name) or FEEDFORWARD_LORA.fullmatch(name))


def adapter_factor(path, factor):
    name = path[-1]
    return name == f"lora_{factor}" or name.endswith(f"_lora_{factor}")


def adapter_parameters(spec, rng):
    def shape_state(key):
        return nnx.state(spec.create(key), nnx.Param).filter(allow_adapter)

    shaped = jax.eval_shape(shape_state, rng)
    selected = dict(shaped.flat_state())
    assert len(selected) == 20 and all(path[:2] == ("PaliGemma","llm") for path in selected)
    flat = {}
    for index, (path, value) in enumerate(selected.items()):
        shape = value.value.shape
        flat[path[2:]] = (jnp.zeros(shape,jnp.float32) if adapter_factor(path,"b")
                          else .01*jax.random.normal(jax.random.fold_in(rng,index),shape,dtype=jnp.float32))
    return traverse_util.unflatten_dict(flat)

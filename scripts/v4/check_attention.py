"""Deterministic CPU checks of V4's attention and KV-cache contract."""

import argparse

from flax import linen
from flax.core import unfreeze
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import gemma
from openpi.models.pi0 import make_attn_mask

from v32.model import value_gate, v32_gemma, writeback
from v4.attention import SceneGeometry, append_scene, scene_shift
from v4.parameters import SCENE_QUERIES


def joint_mask(pm, sm, pa, sa):
    live = jnp.concatenate((pm, sm), axis=1)
    return jnp.cumsum(live, axis=1) - 1, make_attn_mask(live, jnp.concatenate((pa, sa)))


def check_torch(params, prefix, actions, positions, mask, condition, scene, pairs, expected):
    import torch

    from v32.a100.model import JointBlock, SceneGeometry as TorchScene, Weights, split_layers

    def tensor(array):
        return torch.from_numpy(np.array(array, copy=True))

    prefix, actions, positions, mask, condition = map(tensor, (prefix, actions, positions, mask, condition))
    scene = TorchScene(*map(tensor, scene))
    pairs = (tensor(pairs[0]).long(), tensor(pairs[1]).long(), tensor(pairs[2]))
    keys = pairs[0][:, None, :].expand(-1, 2, -1)
    layers = split_layers(params["layers"])
    with torch.no_grad():
        for i, weights in enumerate(layers):
            block = JointBlock(weights)
            prefix, actions, _ = block(prefix, actions, positions, mask, condition, pairs,
                                       keys if i == len(layers)-1 else None, scene)
        final = Weights({name: params[name] for name in ("final_norm", "final_norm_1")})
        actions = final.rms(actions, "final_norm_1", condition)[0]
    np.testing.assert_allclose(actions.numpy(), expected, atol=2e-5, rtol=2e-5)
    print("V4_TORCH_ATTENTION_OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch", action="store_true", help="Also verify the A100 PyTorch path.")
    args = parser.parse_args()
    native_cfg = gemma.get_config("dummy")
    native = gemma.Module(configs=[native_cfg, native_cfg], embed_dtype="float32", adarms=True)
    patched, _ = v32_gemma()
    patched_cfg = patched.get_config("dummy")
    model = patched.Module(configs=[patched_cfg, patched_cfg], embed_dtype="float32", adarms=True)
    rng = iter(jax.random.split(jax.random.key(37), 9))
    variables = unfreeze(linen.Module.init(native, next(rng), [False, True], method="init"))
    # A trained AE has nonzero residual gates. Exercise those paths in the cache check.
    for name in ("pre_attention_norm_1", "pre_ffw_norm_1"):
        dense = variables["params"]["layers"][name]["Dense_0"]
        dense["bias"] = dense["bias"].at[:, 2*native_cfg.width:].set(.4)

    batch, visual, observation, horizon, width = 2, 12, 17, 4, native_cfg.width
    obs = .2 * jax.random.normal(next(rng), (batch, observation, width))
    acts = .2 * jax.random.normal(next(rng), (batch, horizon, width))
    cond = .2 * jax.random.normal(next(rng), (batch, width))
    sq = .3 * jax.random.normal(next(rng), (SCENE_QUERIES, width))
    pm = jnp.ones(obs.shape[:2], bool).at[:, observation-2:].set(False)
    pa = jnp.zeros(observation, bool)
    sm = jnp.ones(acts.shape[:2], bool)
    sa = jnp.arange(horizon) == 0
    original_pos, original_mask = joint_mask(pm, sm, pa, sa)
    expected, _ = native.apply(variables, [obs, acts], original_pos, original_mask, [None, cond])
    disabled, _ = model.apply(variables, [obs, acts], original_pos, original_mask, [None, cond])
    for left, right in zip(expected, disabled, strict=True):
        np.testing.assert_array_equal(left, right)

    prefix, pm, pa = append_scene(obs, pm, pa, sq)
    pos, mask = joint_mask(pm, sm, pa, sa)
    assert not bool(mask[:, :observation, observation:].any())
    assert not bool(mask[:, observation:-horizon, -horizon:].any())
    assert bool(mask[:, observation:-horizon, :visual].all())
    assert bool(mask[:, -horizon:, observation:-horizon].all())
    live = jnp.ones((batch, visual), bool).at[1].set(False)
    xyz = jnp.where(live[..., None], jax.random.normal(next(rng), (batch, visual, 3)), 0.)
    scene = SceneGeometry(xyz, live, .1*jax.random.normal(next(rng), (3, width)),
                          .2*jax.random.normal(next(rng), (3, native_cfg.head_dim)))
    pair_left = jnp.tile(jnp.arange(3), (batch, 1))
    pair_right = pair_left + visual//2
    pairs = (pair_left, pair_right, jnp.ones_like(pair_left, dtype=bool).at[1].set(False))

    joint, _ = model.apply(variables, [prefix, acts], pos, mask, [None, cond], scene=scene, pairs=pairs)
    valid_obs = np.asarray(pm[:, :observation])
    np.testing.assert_allclose(joint[0][:, :observation][valid_obs], expected[0][valid_obs], atol=2e-6, rtol=2e-6)
    assert float(jnp.max(jnp.abs(joint[1] - expected[1]))) > 1e-5
    _, cache = model.apply(variables, [prefix, None], pos[:, :-horizon], make_attn_mask(pm, pa), scene=scene)
    alpha = value_gate(cache[1][-1], pairs)
    assert bool(jnp.all((alpha >= 0) & (alpha <= .5)))
    single = tuple(x[:, :1] for x in pairs)
    dummy_logits = jax.random.normal(next(rng), (batch, 1, native_cfg.num_heads, horizon, prefix.shape[1]))
    unchanged, _ = writeback(dummy_logits, cache[1][-1], single, horizon)
    np.testing.assert_array_equal(unchanged, dummy_logits)
    degrees = jnp.zeros((batch, 1, native_cfg.num_heads, prefix.shape[1], prefix.shape[1]), dtype=jnp.float32)
    np.testing.assert_array_equal(scene_shift(degrees, prefix.shape[1], scene, jnp.float32)[1], 0.)

    cached, _ = model.apply(variables, [None, acts], pos[:, -horizon:], mask[:, -horizon:], [None, cond],
                            kv_cache=cache, pairs=pairs, cached_alpha=alpha)
    np.testing.assert_allclose(joint[1], cached[1], atol=3e-6, rtol=3e-6)
    print("V4_ATTENTION_OK native_disabled read_direction observations_unchanged empty_geometry single_pair cache_parity")
    if args.torch:
        check_torch(variables["params"], prefix, acts, pos, mask, cond, scene, pairs, joint[1])


if __name__ == "__main__":
    main()


"""Compare PyTorch against the pinned JAX F operations on identical inputs."""

import json
from types import SimpleNamespace

import pyarrow  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import torch

from openpi.models import siglip
from openpi.models.gemma import get_config
from openpi.models.model import IMAGE_KEYS
from openpi.models.pi0 import make_attn_mask, posemb_sincos
from v32.a100.model import Policy, geometry_masks, group_sums
from v32.full_model import _drf_objective, _drf_stats, _label_mask, new_parameters
from v32.model import GRID, pair_mask, prefix_geometry, v32_gemma


def parity(dtype, gemma):
    width = get_config("dummy").width
    source = np.random.default_rng(36)
    vision = siglip._Module(num_classes=width, scan=True, patch_size=(14, 14), width=32,
                           depth=2, mlp_dim=64, num_heads=4, pool_type="none", dtype_mm=dtype, head_zeroinit=False)
    llm = gemma.Module(configs=[gemma.get_config("dummy")] * 2, embed_dtype=dtype, adarms=True)
    keys = jax.random.split(jax.random.key(13), 3)
    observation = {name: source.normal(0., .3, (1, 224, 224, 3)).astype("float32") for name in IMAGE_KEYS}
    masks = dict(zip(IMAGE_KEYS, map(np.asarray, ([True], [True], [False])), strict=True))
    tokens = np.array([[2, 17, 6, 0]], np.int32)
    token_mask = np.array([[True, True, True, False]])
    actions = source.normal(0., .4, (1, 3, 8)).astype("float32")
    noise = source.normal(0., 1., actions.shape).astype("float32")
    tau = np.array([.55], np.float32)

    image_weights = vision.init(keys[0], observation[IMAGE_KEYS[0]])["params"]
    _, variables = llm.init_with_output(keys[1], [False, True], method=llm.init)
    llm_weights = variables["params"]
    v32 = new_parameters(SimpleNamespace(paligemma_variant="dummy", action_expert_variant="dummy"), keys[2])
    # Exercise the nonzero geometry shift and adaptive transformer residuals.
    v32["v32_geometry_projection"] = source.normal(0, .01, (3, width)).astype("float32")
    for name in ("pre_attention_norm_1", "pre_ffw_norm_1"):
        layer = llm_weights["layers"][name]["Dense_0"]
        layer["kernel"] = source.normal(0, .05, layer["kernel"].shape).astype("float32")
    dense = {name: dict(kernel=source.normal(0, .1, shape).astype("float32"),
                        bias=source.normal(0, .02, shape[-1]).astype("float32"))
             for name, shape in (("action_in_proj", (8, width)), ("action_out_proj", (width, 8)),
                                 ("time_mlp_in", (width, width)), ("time_mlp_out", (width, width)))}
    weights = {"PaliGemma": {"img": image_weights, "llm": llm_weights}, **dense, **v32}
    cells = GRID ** 2
    geometry = dict(
        patch_xyz_m=source.normal(0, .2, (1, 2, cells, 3)).astype("float32"),
        patch_valid=np.ones((1, 2, cells), bool),
        pair_left=np.array([[0, 1, -1, 28, 4]]), pair_right=np.array([[cells + 1, cells + 2, 2, cells + 3, cells + 4]]),
        pair_valid=np.ones((1, 5), bool),
        drf_keys=np.stack((np.arange(64), cells + np.arange(64)))[None],
        drf_point_valid=np.ones((1, 2, 64), bool),
        action_mask=np.array([[True, True, False]]),
        drf_target_m=source.normal(0, .16, (1, 2, 3, 64, 4)).astype("float32"),
    )
    geometry["patch_xyz_m"][0, 0, 28] = np.nan
    geometry["patch_valid"][0, 1, 4] = False
    xyz_scale, drf_scale = .75, .15

    def jax_forward(params):
        visual = jnp.concatenate([vision.apply({"params": params["PaliGemma"]["img"]}, observation[name])[0]
                                  for name in IMAGE_KEYS], axis=1)
        llm_variables = {"params": params["PaliGemma"]["llm"]}
        prefix = jnp.concatenate((visual, llm.apply(llm_variables, jnp.asarray(tokens), method="embed")), axis=1)
        pm = jnp.concatenate([jnp.broadcast_to(masks[name][:, None], (1, cells)) for name in IMAGE_KEYS]
                             + [token_mask], axis=1)
        prefix, live = prefix_geometry(prefix, pm, geometry["patch_xyz_m"].reshape(1, 2*cells, 3),
                                       geometry["patch_valid"].reshape(1, 2*cells),
                                       params["v32_geometry_projection"], xyz_scale)
        pairs = pair_mask(geometry["pair_left"], geometry["pair_right"], geometry["pair_valid"], live)
        kt, usable, active = _label_mask(geometry, live, tau)
        dense_op = lambda x, k: x @ params[k]["kernel"] + params[k]["bias"]
        suffix = dense_op(tau[:, None, None] * noise + (1 - tau[:, None, None]) * actions, "action_in_proj")
        time = posemb_sincos(jnp.asarray(tau), width, .004, 4.)
        time = jax.nn.silu(dense_op(jax.nn.silu(dense_op(time, "time_mlp_in")), "time_mlp_out"))
        sm = jnp.ones((1, actions.shape[1]), bool)
        ar = jnp.arange(pm.shape[1] + sm.shape[1]) == pm.shape[1]
        mask = jnp.concatenate((pm, sm), axis=-1)
        result, capture = llm.apply(llm_variables, [prefix, suffix], jnp.cumsum(mask, axis=1) - 1,
                                    make_attn_mask(mask, ar), [None, time], pairs=pairs, readout_keys=kt,
                                    mutable=["v32"])
        (prefix_out, suffix_out), _ = result
        selected = capture["v32"]["layers"]["attn"]["selected"][0][-1]
        head = {key: SimpleNamespace(value=weight) for key, weight in params["v32_drf_head"].items()}
        drf = _drf_objective(selected, prefix_out, suffix_out, kt, usable, active, geometry["drf_target_m"],
                             drf_scale, head, _drf_stats(active, 4))
        velocity = dense_op(suffix_out, "action_out_proj")
        fm = jnp.mean((velocity - (noise - actions)) ** 2)
        return fm + .1 * drf, (fm, drf, velocity, pairs[-1].sum())

    (_, reference), grad = jax.jit(jax.value_and_grad(jax_forward, has_aux=True))(weights)
    policy = Policy(weights, dict(xyz_rms_m=xyz_scale, drf_s0_m=drf_scale),
                    dtype=torch.float32 if dtype == "float32" else torch.bfloat16)
    inputs = jax.tree.map(torch.from_numpy, (observation, masks, tokens, token_mask, actions, noise, tau, geometry))
    active = geometry_masks(inputs[1], inputs[-1], inputs[-2])[-1]
    counts = group_sums(active[..., None]) * 4
    fm, drf, pairs, velocity = policy(*inputs, counts)
    (fm + .1 * drf).backward()
    if dtype == "float32":
        tol_loss, tol_velocity, tol_grad = (3e-5, 5e-5, 1e-4)
    else:
        tol_loss, tol_velocity, tol_grad = (.015, .04, .04)
    assert int(pairs) == int(reference[3]) == 2
    loss_error = max(abs(float(fm) - float(reference[0])), abs(float(drf) - float(reference[1])))
    velocity_error = np.max(np.abs(velocity.detach().numpy() - np.asarray(reference[2])))
    projected = policy.w("v32_geometry_projection").grad.detach().numpy()
    gradient_error = np.max(np.abs(projected - np.asarray(grad["v32_geometry_projection"])))
    assert loss_error < tol_loss and velocity_error < tol_velocity and gradient_error < tol_grad, (
        dtype, loss_error, float(velocity_error), float(gradient_error))
    assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in policy.parameters())
    print("A100_F_PARITY", json.dumps({"dtype": dtype, "loss_max_abs": loss_error,
                                      "velocity_max_abs": float(velocity_error),
                                      "geometry_gradient_max_abs": float(gradient_error),
                                      "pairs": int(pairs)}), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    gemma, _ = v32_gemma()
    parity("float32", gemma)
    parity("bfloat16", gemma)

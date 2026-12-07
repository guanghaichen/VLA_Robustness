"""CUDA 11 implementation of the joint geometry policies."""

import math
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from openpi.models.model import IMAGE_KEYS
from v32.model import GRID
from v4.parameters import SCENE_QUERIES, parameter_group


def flatten(tree, prefix=""):
    out = {}
    for k, value in tree.items():
        key = f"{prefix}/{k}" if prefix else k
        if isinstance(value, dict):
            out.update(flatten(value, key))
        else:
            out[key] = value
    return out


def unflatten(flat):
    out = {}
    for key, value in flat.items():
        parts = key.split("/")
        parent = out
        for segment in parts[:-1]:
            parent = parent.setdefault(segment, {})
        parent[parts[-1]] = value
    return out


class Weights(nn.Module):
    """Store FP32 master weights in their original OpenPI layouts."""

    def __init__(self, values):
        super().__init__()
        self.values = nn.ParameterDict({
            k.replace("/", "__"): nn.Parameter(torch.from_numpy(np.array(v, dtype=np.float32, copy=True)))
            for k, v in flatten(values).items()
        })

    def w(self, key, dtype=None):
        name = key.replace("/", "__")
        value = self.values[name] if name in self.values else self.get_buffer(f"frozen__{name}")
        return value if dtype is None else value.to(dtype)

    def freeze_weights(self, select, *, matrix_dtype=None):
        """Keep immutable weights outside the old FSDP parameter flattening path."""
        for name in list(self.values):
            path = tuple(name.split("__"))
            if not select(path):
                continue
            value = self.values.pop(name).detach()
            if matrix_dtype is not None and path[-1] in ("w", "gating_einsum", "linear"):
                # These projections already cast their weights to the compute dtype on every call.
                value = value.to(matrix_dtype)
            self.register_buffer(f"frozen__{name}", value, persistent=False)

    def linear(self, x, key, bias=True):
        weight = self.w(f"{key}/kernel", x.dtype).T
        offset = self.w(f"{key}/bias", x.dtype) if bias else None
        return F.linear(x, weight, offset)

    def norm(self, x, key):
        scale, bias = (self.w(f"{key}/{field}") for field in ("scale", "bias"))
        x32 = x.float()
        mean = x32.mean(dim=-1, keepdim=True)
        variance = (x32.square().mean(dim=-1, keepdim=True) - mean.square()).clamp_min(0)
        return (((x32 - mean) * torch.rsqrt(variance + 1e-6)) * scale + bias).to(x.dtype)

    def rms(self, x, key, condition=None):
        x32 = x.float()
        normalized = x32 * torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + 1e-6)
        if condition is None:
            return (normalized * (1 + self.w(f"{key}/scale"))).to(x.dtype), None
        scale, shift, gate = self.linear(condition.to(x.dtype), f"{key}/Dense_0")[:, None].chunk(3, dim=-1)
        return (normalized * (1 + scale) + shift).to(x.dtype), gate


class ImageStem(Weights):
    def forward(self, x, dtype):
        kernel = self.w("embedding/kernel")
        ph, pw, channels, _ = kernel.shape
        batch, height, width, _ = x.shape
        # SigLIP uses a stride equal to the kernel size. The nonoverlapping
        # patches can use the same FP32 weights through a linear projection.
        patches = x.reshape(batch, height // ph, ph, width // pw, pw, channels)
        patches = patches.permute(0, 1, 3, 2, 4, 5).reshape(batch, -1, ph * pw * channels)
        projected = F.linear(patches, kernel.flatten(0, 2).T, self.w("embedding/bias"))
        return (projected + self.w("pos_embedding")).to(dtype)


class VisionBlock(Weights):
    use_sdpa = False

    def forward(self, x):
        original = x
        x = self.norm(x, "LayerNorm_0")
        attention = "MultiHeadDotProductAttention_0"
        qkv = []
        for name in ("query", "key", "value"):
            kernel = self.w(f"{attention}/{name}/kernel", x.dtype)
            bias = self.w(f"{attention}/{name}/bias", x.dtype)
            projected = F.linear(x, kernel.flatten(1).T, bias.flatten())
            qkv.append(projected.unflatten(-1, kernel.shape[1:]).transpose(1, 2))
        q, k, v = qkv
        if self.use_sdpa:
            with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=False):
                encoded = F.scaled_dot_product_attention(q, k, v)
        else:
            weights = ((q * q.shape[-1] ** -0.5) @ k.transpose(-1, -2)).softmax(dim=-1)
            encoded = weights @ v
        encoded = encoded.transpose(1, 2).flatten(-2)
        weight = self.w(f"{attention}/out/kernel", x.dtype).flatten(0, 1).T
        x = original + F.linear(encoded, weight, self.w(f"{attention}/out/bias", x.dtype))
        hidden = self.norm(x, "LayerNorm_1")
        hidden = F.gelu(self.linear(hidden, "MlpBlock_0/Dense_0"), approximate="tanh")
        return x + self.linear(hidden, "MlpBlock_0/Dense_1")


class TextEmbedding(Weights):
    def forward(self, tokens, dtype):
        table = self.w("input_embedding")
        return (F.embedding(tokens, table) * math.sqrt(table.shape[-1])).to(dtype)


class SceneGeometry(NamedTuple):
    xyz: torch.Tensor
    valid: torch.Tensor
    sq_projection: torch.Tensor
    key_projection: torch.Tensor


def tokens_at(x, indices):
    batch = torch.arange(len(x), device=x.device).view(-1, *([1] * (indices.ndim - 1)))
    return x[batch, indices]


def logits_at(scores, indices):
    flat = indices.reshape(len(scores), -1)
    index = flat[:, None, None, None].expand(*scores.shape[:-1], flat.shape[-1])
    return scores.gather(-1, index).reshape(*scores.shape[:-1], *indices.shape[1:])


def rotary_factors(pos, head_dim):
    exponents = torch.arange(head_dim // 2, dtype=torch.float32, device=pos.device) * (2. / head_dim)
    phase = pos[:, :, None, None] / (10_000. ** exponents)
    return phase.sin(), phase.cos()


def apply_rope(x, rotary):
    x1, x2 = x.float().chunk(2, dim=-1)
    sine, cosine = rotary
    return torch.cat((x1 * cosine - x2 * sine, x2 * cosine + x1 * sine), dim=-1).to(x.dtype)


def writeback(logits, values, pairs, action_count):
    external, wrist, valid = pairs
    with torch.no_grad():
        x, y = tokens_at(values, external).float(), tokens_at(values, wrist).float()
        norms = (x.square() + y.square()).sum(dim=-1)
        score = (2 * x * y).sum(dim=-1) / (norms + 1e-8)
        usable = valid[..., None] & (norms > 1e-8) & norms.isfinite() & score.isfinite()
        alpha = torch.where(usable, .5 * score.clamp(0, 1), 0.).transpose(1, 2)
    action = logits[..., -action_count:, :]
    external_scores, wrist_scores = logits_at(action, external), logits_at(action, wrist)
    mask = valid[:, None, None, None]
    delta = torch.where(mask, wrist_scores - external_scores, 0.)
    centered = delta - delta.sum(dim=-1, keepdim=True) / mask.sum(dim=-1, keepdim=True).clamp_min(1)
    delta = torch.where(mask, centered * alpha[:, :, None, None], 0.)
    index = external[:, None, None, None].expand_as(delta)
    return torch.cat((logits[..., :-action_count, :], action.scatter_add(-1, index, delta)), dim=-2)


def scene_shift(scores, scene):
    live = scene.valid[:, None, None, None]
    weights = scores.masked_fill(~live, torch.finfo(torch.float32).min).softmax(dim=-1)
    weights = torch.where(live, weights, 0.)
    centers = torch.einsum("bkgsi,bid->bkgsd", weights, scene.xyz).mean(dim=(1, 2))
    return centers @ scene.sq_projection


def adjust_action_logits(logits, queries, raw_keys, rotary, action_len, scene):
    points = scene.xyz.shape[1]
    raw = raw_keys[:, :points].float()
    delta = (scene.xyz @ scene.key_projection).reshape_as(raw)
    delta = torch.where(scene.valid[..., None, None], delta, 0.)
    keys = apply_rope(raw + delta, tuple(factor[:, :points] for factor in rotary)).to(raw_keys.dtype)
    action_logits = torch.einsum("btkgh,bskh->bkgts", queries[:, -action_len:].float(), keys.float())
    action_logits = torch.cat((action_logits, logits[..., -action_len:, points:]), dim=-1)
    return torch.cat((logits[..., :-action_len, :], action_logits), dim=-2)


def aligned_attention_bias(mask, dtype):
    keys = mask.shape[-1]
    padded = F.pad(mask[:, None], (0, -keys % 8), value=False)
    return (padded.logical_not().to(dtype) * -2.3819763e38)[..., :keys]


class JointBlock(Weights):
    packed_frozen = False

    def pack_frozen_projections(self):
        layout = {
            "attn/q_einsum/w": lambda weight: weight.transpose(-1, -2).flatten(0, 1),
            "attn/kv_einsum/w": lambda weight: weight.transpose(-1, -2).flatten(0, 2),
            "mlp/gating_einsum": lambda weight: weight.transpose(-1, -2).flatten(0, 1),
        }
        for path, pack in layout.items():
            name = f"frozen__{path.replace('/', '__')}"
            setattr(self, name, pack(self.get_buffer(name)).contiguous())
        self.packed_frozen = True

    def forward(self, prefix, suffix, rotary, mask, condition, pairs, readout_keys, scene=None, attention_bias=None):
        normalized, gates = zip(self.rms(prefix, "pre_attention_norm"),
                                self.rms(suffix, "pre_attention_norm_1", condition), strict=True)
        projected = []
        for x, expert in zip(normalized, ("", "_1"), strict=True):
            q_weight = self.w(f"attn/q_einsum{expert}/w", x.dtype)
            kv_weight = self.w(f"attn/kv_einsum{expert}/w", x.dtype)
            if expert or not self.packed_frozen:
                q_weight = q_weight.transpose(-1, -2).flatten(0, 1)
                kv_weight = kv_weight.transpose(-1, -2).flatten(0, 2)
            head_dim = 2 * rotary[0].shape[-1]
            query = F.linear(x, q_weight).unflatten(-1, (-1, head_dim))
            kv = F.linear(x, kv_weight).unflatten(-1, (2, -1, head_dim))
            k, v = kv.unbind(dim=-3)
            projected.append((query, k, v))
        q, k, v = (torch.cat(experts, dim=1) for experts in zip(*projected, strict=True))
        rotated_queries = apply_rope(q, rotary)
        raw_keys = k
        k = apply_rope(k, rotary)
        q = (rotated_queries * (rotated_queries.shape[-1] ** -0.5)).unflatten(-2, (k.shape[-2], -1))
        shift = None
        selected = None
        if attention_bias is not None and readout_keys is None:
            groups = q.shape[-2]
            keys = k.repeat_interleave(groups, dim=2).transpose(1, 2)
            values = v.repeat_interleave(groups, dim=2).transpose(1, 2)
            with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=False):
                encoded = F.scaled_dot_product_attention(rotated_queries.transpose(1, 2), keys, values,
                                                         attn_mask=attention_bias)
            encoded = encoded.transpose(1, 2).flatten(-2)
            sq = q[:, prefix.shape[1] - SCENE_QUERIES:prefix.shape[1]]
            points = k[:, :scene.xyz.shape[1]]
            shift = scene_shift(torch.einsum("btkgh,bskh->bkgts", sq.float(), points.float()), scene)
        else:
            logits = torch.einsum("btkgh,bskh->bkgts", q.float(), k.float())
            if scene is not None:
                if readout_keys is not None:
                    logits = adjust_action_logits(logits, q, raw_keys, rotary, suffix.shape[1], scene)
                else:
                    sq_logits = logits[..., prefix.shape[1] - SCENE_QUERIES:prefix.shape[1], :scene.xyz.shape[1]]
                    shift = scene_shift(sq_logits, scene)
            if readout_keys is not None:
                logits = writeback(logits, v, pairs, suffix.shape[1])
                selected = logits_at(logits[..., -suffix.shape[1]:, :], readout_keys)
            probability = logits.masked_fill(~mask[:, None, None], -2.3819763e38).softmax(dim=-1).to(v.dtype)
            encoded = torch.einsum("bkgts,bskh->btkgh", probability, v).flatten(-3)
        chunks = encoded.split((prefix.shape[1], suffix.shape[1]), dim=1)
        outputs = []
        for x, a, gate, expert, cond in zip((prefix, suffix), chunks, gates, ("", "_1"),
                                           (None, condition), strict=True):
            a = F.linear(a, self.w(f"attn/attn_vec_einsum{expert}/w", x.dtype).flatten(0, 1).T)
            x = x + (a if gate is None else a * gate)
            norm, gate = self.rms(x, f"pre_ffw_norm{expert}", cond)
            ff = f"mlp{expert}"
            gate_up = self.w(f"{ff}/gating_einsum", x.dtype)
            if self.packed_frozen and not expert:
                gate_value, up_value = F.linear(norm, gate_up).chunk(2, dim=-1)
            else:
                gate_weight, up_weight = gate_up.unbind()
                gate_value, up_value = F.linear(norm, gate_weight.T), F.linear(norm, up_weight.T)
            activations = F.gelu(gate_value, approximate="tanh") * up_value
            y = F.linear(activations, self.w(f"{ff}/linear", x.dtype).T)
            outputs.append(x + (y if gate is None else y * gate))
        if shift is not None:
            obs, sq = outputs[0][:, :-SCENE_QUERIES], outputs[0][:, -SCENE_QUERIES:]
            outputs[0] = torch.cat((obs, sq + shift.to(sq.dtype)), dim=1)
        return outputs[0], outputs[1], selected


def geometry_masks(camera_masks, geometry, tau):
    cells = GRID ** 2
    xyz = geometry["patch_xyz_m"]
    camera_valid = torch.stack((camera_masks[IMAGE_KEYS[0]], camera_masks[IMAGE_KEYS[1]]), dim=-1)
    live = geometry["patch_valid"] & camera_valid[..., None] & xyz.isfinite().all(dim=-1)
    left, right = geometry["pair_left"].long(), geometry["pair_right"].long()
    left_ok, right_ok = (left >= 0) & (left < cells), (right >= cells) & (right < 2 * cells)
    pair_ok = (geometry["pair_valid"] & left_ok & right_ok
               & live[:, 0].gather(1, torch.where(left_ok, left, 0))
               & live[:, 1].gather(1, torch.where(right_ok, right - cells, 0)))
    pairs = torch.where(pair_ok, left, 0), torch.where(pair_ok, right, 0), pair_ok
    keys = geometry["drf_keys"].long()
    offsets = torch.arange(2, device=keys.device)[None, :, None] * cells
    in_camera = (keys >= offsets) & (keys < offsets + cells)
    keys = torch.where(in_camera, keys, offsets)
    valid = geometry["drf_point_valid"] & in_camera & tokens_at(live.flatten(1), keys)
    timing = (tau >= .3) & (tau <= .8)
    active = valid[:, :, None, :] & geometry["action_mask"][:, None, :, None] & timing[:, None, None, None]
    return live, pairs, keys, valid, active


def group_sums(values):
    return values.unflatten(-2, (2, 32)).sum(dim=(0, 2, 4, 5)).T


def angular_time(tau, width):
    fraction = torch.linspace(0, 1, width // 2, dtype=torch.float32, device=tau.device)
    phase = tau[:, None] * (2 * math.pi / (.004 * 1000. ** fraction))
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


def split_layers(tree):
    flat = flatten(tree)
    depth = next(iter(flat.values())).shape[0]
    if any(value.shape[0] != depth for value in flat.values()):
        raise ValueError("Inconsistent scan depth in the checkpoint")
    return [unflatten({key: value[i] for key, value in flat.items()}) for i in range(depth)]


class Policy(Weights):
    def __init__(self, params, scales, *, dtype=torch.bfloat16, fast_kernels=False, fused_joint=False):
        llm = params["PaliGemma"]["llm"]
        img = params["PaliGemma"]["img"]
        root = {key: value for key, value in params.items() if key != "PaliGemma"}
        root["final_norms"] = {key: llm[key] for key in ("final_norm", "final_norm_1")}
        root["vision_head"] = {"norm": img["Transformer"]["encoder_norm"], "projection": img["head"]}
        if set(img) != {"Transformer", "embedding", "pos_embedding", "head"} or set(llm) != {
                "layers", "embedder", "final_norm", "final_norm_1"}:
            raise ValueError("Unexpected π0.5 checkpoint sections")
        super().__init__(root)
        self.image_stem = ImageStem({key: img[key] for key in ("embedding", "pos_embedding")})
        self.vision = nn.ModuleList(VisionBlock(tree) for tree in split_layers(img["Transformer"]["encoderblock"]))
        self.embedding = TextEmbedding(llm["embedder"])
        self.joint = nn.ModuleList(JointBlock(tree) for tree in split_layers(llm["layers"]))
        self.head_dim = self.joint[0].w("attn/q_einsum/w").shape[-1]
        self.compute_dtype = dtype
        self.xyz_scale = float(scales["xyz_rms_m"])
        self.drf_scale = float(scales["drf_s0_m"])
        self.scene_queries = "v4_sq" in root
        self.fused_joint = fused_joint
        if self.scene_queries:
            self.embedding.freeze_weights(lambda _: True)
            self.freeze_weights(lambda path: path[:2] == ("final_norms", "final_norm"))
            for block in self.joint:
                block.freeze_weights(
                    lambda path: parameter_group(("PaliGemma", "llm", "layers", *path)) == "gemma",
                    matrix_dtype=dtype,
                )
                if fast_kernels:
                    block.pack_frozen_projections()
        if fast_kernels:
            for block in self.vision:
                block.use_sdpa = True

    def forward(self, images, image_masks, tokens, token_mask, actions, noise, tau, geometry, counts):
        live, pairs, keys, valid, active = geometry_masks(image_masks, geometry, tau)
        dtype = self.compute_dtype
        camera_keys = IMAGE_KEYS[:2] if self.scene_queries else IMAGE_KEYS
        vision = self.image_stem(torch.cat([images[key] for key in camera_keys]), dtype)
        for block in self.vision:
            vision = block(vision)
        vision = self.linear(self.norm(vision, "vision_head/norm"), "vision_head/projection")
        vision = torch.cat(vision.chunk(len(camera_keys)), dim=1)
        camera_tokens = vision.shape[1] // len(camera_keys)
        xyz = torch.where(live[..., None], geometry["patch_xyz_m"], 0.).flatten(1, 2) / self.xyz_scale
        scene = None
        prefix_text = self.embedding(tokens.long(), dtype)
        pm = torch.cat([image_masks[key][:, None].expand(-1, camera_tokens) for key in camera_keys] + [token_mask], dim=1)
        if self.scene_queries:
            queries = self.w("v4_sq", dtype).unsqueeze(0).expand(vision.shape[0], -1, -1)
            prefix = torch.cat((vision, prefix_text, queries), dim=1)
            boundary = pm.shape[1]
            pm = F.pad(pm, (0, SCENE_QUERIES), value=True)
            scene = SceneGeometry(xyz, live.flatten(1), self.w("v4_sq_projection"), self.w("v4_key_projection"))
        else:
            shift = (xyz @ self.w("v32_geometry_projection")).to(dtype)
            prefix = torch.cat((vision[:, :shift.shape[1]] + shift, vision[:, shift.shape[1]:], prefix_text), dim=1)
            boundary = pm.shape[1]
        mixture = tau[:, None, None] * noise + (1 - tau[:, None, None]) * actions
        suffix = self.linear(mixture, "action_in_proj").to(dtype)
        time = F.silu(self.linear(angular_time(tau, suffix.shape[-1]), "time_mlp_in"))
        time = F.silu(self.linear(time, "time_mlp_out"))
        all_valid = F.pad(pm, (0, suffix.shape[1]), value=True)
        indices = torch.arange(all_valid.shape[1], device=prefix.device)
        order = (indices >= boundary).int() + (indices >= pm.shape[1]).int()
        allowed = all_valid[:, :, None] & all_valid[:, None, :]
        attention = allowed & (order[None, None, :] <= order[None, :, None])
        positions = all_valid.long().cumsum(dim=-1) - 1
        rotary = rotary_factors(positions, self.head_dim)
        bias = aligned_attention_bias(attention, dtype) if self.fused_joint else None
        for i, block in enumerate(self.joint):
            readout = keys if i == len(self.joint) - 1 else None
            prefix, suffix, selected = block(prefix, suffix, rotary, attention, time, pairs, readout, scene, bias)
        prefix = self.rms(prefix, "final_norms/final_norm")[0]
        suffix = self.rms(suffix, "final_norms/final_norm_1", time)[0]
        drf = self.drf(selected, prefix, suffix, keys, valid, active, geometry["drf_target_m"], counts)
        velocity = self.linear(suffix.float(), "action_out_proj")
        fm = (velocity - (noise - actions)).square().mean()
        return fm, drf, pairs[-1].sum(), velocity

    def drf(self, selected, prefix, suffix, keys, valid, active, target, counts):
        scores = selected.permute(0, 4, 3, 5, 1, 2).flatten(-2)
        valid = valid[:, :, None, :, None]
        n = valid.sum(dim=3, keepdim=True).clamp_min(1)
        centered = torch.where(valid, scores - torch.where(valid, scores, 0.).sum(dim=3, keepdim=True) / n, 0.)
        drf = "v32_drf_head"
        relative = centered @ self.w(f"{drf}/readout")
        k = tokens_at(prefix, keys).float() @ self.w(f"{drf}/mean_key")
        q = torch.einsum("bhd,dkj->bhkj", suffix.float(), self.w(f"{drf}/mean_query"))
        bias = suffix.float() @ self.w(f"{drf}/mean_bias") + self.w(f"{drf}/mean_bias_offset")
        cue = torch.einsum("bvpr,bhkr->bvhpk", k, q) / math.sqrt(k.shape[-1])
        cue = cue + bias[:, None, :, None, :]
        mean = torch.where(valid, cue, 0.).sum(dim=3, keepdim=True) / n
        mask = active[..., None]
        residual = torch.where(mask, relative + mean, 0.) - torch.where(mask, target, 0.) / self.drf_scale
        absolute = residual.abs()
        huber = torch.where(absolute <= 1., .5 * residual.square(), absolute - .5)
        groups = (counts > 0).sum(dim=0)
        per_camera = (group_sums(huber) / counts.clamp_min(1)).sum(dim=0) / groups.clamp_min(1)
        return per_camera.sum() / (groups > 0).sum().clamp_min(1)


SHARD_UNITS = (ImageStem, TextEmbedding, VisionBlock, JointBlock)

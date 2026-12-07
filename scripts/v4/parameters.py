"""Parameter groups for the V4.0 G model."""

CHECKPOINT_FORMAT = "opoa-v4-g-v1"
SCENE_QUERIES = 8


def parameter_group(path):
    if path[:2] == ("PaliGemma", "img"):
        return "siglip"
    if path[:2] == ("PaliGemma", "llm"):
        return "action_expert" if any(part.endswith("_1") for part in path[2:-1]) else "gemma"
    if path[0] in ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"):
        return "action_expert"
    if path[0] in ("v4_sq", "v4_sq_projection", "v4_key_projection"):
        return path[0][3:]
    if path[0] == "v32_drf_head":
        return "drf"
    raise ValueError(f"Unexpected V4 parameter {'/'.join(map(str, path))}")


def trainable_parameter(path, _):
    return parameter_group(path) != "gemma"

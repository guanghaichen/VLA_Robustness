"""Shared V3.2 RGB-D patch geometry for training and live policy evaluation."""

import numpy as np


CAMERAS = ("agentview", "robot0_eye_in_hand")
RAW_SIZE, MODEL_SIZE, PATCH = 256, 224, 14
GRID = MODEL_SIZE // PATCH
PATCHES = GRID**2
LAYER_WIDTH_M = .025
PAIR_DISTANCE_M = .005
MODEL_TO_RAW = ((np.arange(MODEL_SIZE) + .5) * RAW_SIZE / MODEL_SIZE).astype(int)
# Depth/calibration arrays are top-left. OpenPI's two-axis flip from OpenGL
# adds a horizontal flip relative to these top-left geometry arrays.
RAW_U, RAW_V = np.meshgrid(RAW_SIZE - 1 - MODEL_TO_RAW, MODEL_TO_RAW)



def patch_id(u, v):
    scale = MODEL_SIZE / RAW_SIZE
    x = ((RAW_SIZE - 1 - u + .5) * scale).astype(int)
    y = ((v + .5) * scale).astype(int)
    return (y // PATCH) * GRID + x // PATCH


def pointmap(fixture, camera):
    depth = fixture[f"{camera}_depth_m"].astype(float)
    extr = fixture[f"{camera}_calibration_base"]
    focal = fixture[f"{camera}_intrinsics_px"]
    rotation, origin = extr[:, :3], extr[:, 3]
    u, v = np.meshgrid(np.arange(RAW_SIZE), np.arange(RAW_SIZE))
    rays = np.stack(((u-focal[2])/focal[0], (v-focal[3])/focal[1], np.ones_like(u)), axis=-1)
    xyz = (rays * depth[..., None]) @ rotation.T + origin
    # Use the fixed workspace from the earlier diagnostics. No geom IDs or robot mask.
    valid = np.isfinite(depth) & (depth > .05)
    valid &= (-.15 <= xyz[..., 0]) & (xyz[..., 0] <= 1.10)
    valid &= (np.abs(xyz[..., 1]) <= .75) & (-.03 <= xyz[..., 2]) & (xyz[..., 2] <= .90)
    neighborhood = np.lib.stride_tricks.sliding_window_view(depth, (3, 3))
    valid_neighbors = np.lib.stride_tricks.sliding_window_view(valid, (3, 3))
    stable = np.zeros_like(valid)
    stable[1:-1, 1:-1] = valid_neighbors.all(axis=(-2, -1)) & (np.ptp(neighborhood, axis=(-2, -1)) <= .020)
    return dict(depth=depth, xyz=xyz, valid=valid, stable=stable,
                focal=focal, rotation=rotation, origin=origin)


def leading_layer(view, window_m):
    centers = np.full((GRID**2, 3), np.nan)
    low = np.full(GRID**2, np.inf)
    for key in range(GRID**2):
        row, col = divmod(key, GRID)
        sl = np.s_[row*PATCH:(row+1)*PATCH, col*PATCH:(col+1)*PATCH]
        v, u = RAW_V[sl], RAW_U[sl]
        good = view["valid"][v, u]
        z = view["depth"][v, u][good]
        if len(z) < 8:
            continue
        order = np.argsort(z, kind="stable")
        ordered = z[order]
        end = np.searchsorted(ordered, ordered + window_m, side="right")
        counts = end - np.arange(len(z))
        start = counts.argmax()
        if counts[start] >= max(8, .70 * len(z)):
            centers[key] = view["xyz"][v, u][good][order[start:end[start]]].mean(axis=0)
            low[key] = ordered[start]
    return centers, low


def project(points, view):
    local = np.einsum("nd,dc->nc", points-view["origin"], view["rotation"])
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = local[:, :2] / local[:, 2:] * view["focal"][:2] + view["focal"][2:]
    return uv, local[:, 2]


def visible_patch_pairs(source, target):
    v, u = np.where(source["stable"])
    points = source["xyz"][v, u]
    uv, depth = project(points, target)
    pixels = np.rint(np.nan_to_num(uv, nan=-1., posinf=-1., neginf=-1.)).astype(int)
    inside = (depth > 0) & ((pixels >= 0) & (pixels < RAW_SIZE)).all(axis=1)
    u2, v2 = np.clip(pixels, 0, RAW_SIZE-1).T
    p2 = target["xyz"][v2, u2]
    back, back_depth = project(p2, source)
    ok = inside & target["stable"][v2, u2]
    ok &= np.linalg.norm(uv - pixels, axis=1) <= 1.5
    ok &= np.linalg.norm(back - np.column_stack((u, v)), axis=1) <= 1.5
    ok &= np.abs(depth - target["depth"][v2, u2]) <= .010
    ok &= (back_depth > 0) & (np.abs(back_depth - source["depth"][v, u]) <= .010)
    ok &= np.linalg.norm(points-p2, axis=1) <= .010
    return (patch_id(u[ok], v[ok]), patch_id(u2[ok], v2[ok]),
            source["depth"][v[ok], u[ok]], target["depth"][v2[ok], u2[ok]],
            v[ok], u[ok], v2[ok], u2[ok])


def collect_evidence(pixel_pairs, low_a, low_b, width, reverse):
    x, y, za, zb, v, u, v2, u2 = pixel_pairs
    lower_a, lower_b = low_a[x], low_b[y]
    ok = (lower_a <= za) & (za <= lower_a + width) & (lower_b <= zb) & (zb <= lower_b + width)
    key = (y * GRID**2 + x if reverse else x * GRID**2 + y)[ok]
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    first = np.r_[0, 1+np.flatnonzero(np.diff(sorted_key))]
    a, b = ((v2, u2), (v, u)) if reverse else ((v, u), (v2, u2))
    pixels = np.column_stack(a+b)[ok][order]
    return {int(sorted_key[i]): pixels[i:j] for i, j in zip(first, np.r_[first[1:], len(key)]) if i < j}


def choose(candidates, sort_key):
    chosen, left, right = [], set(), set()
    for i, j, center, n in sorted(candidates, key=sort_key):
        if i not in left and j not in right:
            chosen.append((i, j, center, n))
            left.add(i)
            right.add(j)
    return chosen


def pair_data(rendered):
    result = {}
    for camera, view in zip(CAMERAS, rendered, strict=True):
        result[f"{camera}_depth_m"] = view["z"]
        result[f"{camera}_intrinsics_px"] = np.array([view["focal"]]*2+[view["center"]]*2)
        result[f"{camera}_calibration_base"] = np.column_stack((view["rot"], view["origin"]))
    return result


def prepare_geometry(views):
    """Use mutually visible 25 mm layers, one-to-one cap of 5 mm, wrist offset 256."""
    rgbd = pair_data(views)
    scenes = tuple(pointmap(rgbd, camera) for camera in CAMERAS)
    (left_xyz, left_low), (right_xyz, right_low) = (
        leading_layer(scene, LAYER_WIDTH_M) for scene in scenes
    )
    forward = collect_evidence(visible_patch_pairs(*scenes), left_low, right_low, LAYER_WIDTH_M, False)
    reverse = collect_evidence(visible_patch_pairs(*reversed(scenes)), right_low, left_low, LAYER_WIDTH_M, True)
    common = {key: (forward[key], reverse[key]) for key in forward.keys() & reverse.keys()}
    candidates = []
    for key in common:
        left, right = divmod(key, PATCHES)
        distance = float(np.linalg.norm(left_xyz[left] - right_xyz[right]))
        if distance <= PAIR_DISTANCE_M:
            candidates.append((left, right, distance, 0))
    pairs = choose(candidates, lambda candidate: (candidate[2], candidate[0], candidate[1]))
    xyz = np.stack((left_xyz, right_xyz))
    valid = np.isfinite(xyz).all(axis=-1)
    left = np.zeros(PATCHES, dtype=np.int32)
    right = np.zeros(PATCHES, dtype=np.int32)
    for idx, (first, second, _, _) in enumerate(pairs):
        left[idx], right[idx] = first, second + PATCHES
    inputs = dict(patch_xyz_m=np.where(valid[..., None], xyz, 0.).astype(np.float32),
                  patch_valid=valid, pair_left=left, pair_right=right,
                  pair_valid=np.arange(PATCHES) < len(pairs))
    return inputs, scenes, (left_low, right_low), common


def read_rgbd(env, observation, *, allow_missing_depth=False):
    """Use depth and RGB from one observation and calibration of that same sim state."""
    from robosuite import macros
    from robosuite.utils.camera_utils import get_real_depth_map

    if macros.IMAGE_CONVENTION != "opengl":
        raise ValueError("V3.2 geometry and original OpenPI RGB input require OpenGL image orientation")
    sim = env.sim
    robot = env.robots[0]
    base_id = sim.model.body_name2id(robot.robot_model.root_body)
    base_origin = sim.data.body_xpos[base_id]
    base_rotation = sim.data.body_xmat[base_id].reshape(3, 3)
    views = []
    for camera in CAMERAS:
        depth_key = f"{camera}_depth"
        if allow_missing_depth and observation.get(depth_key) is None:
            meters = np.full((RAW_SIZE, RAW_SIZE), np.nan, dtype=np.float64)
        else:
            depth = np.asarray(observation[depth_key])
            if depth.shape == (RAW_SIZE, RAW_SIZE, 1):
                depth = depth[..., 0]
            if depth.shape != (RAW_SIZE, RAW_SIZE):
                raise ValueError(f"{camera} depth has unexpected shape {depth.shape}")
            if not np.isfinite(depth).all() or np.any((depth < 0) | (depth > 1)):
                raise ValueError(f"{camera} depth is not a finite OpenGL z-buffer")
            meters = get_real_depth_map(sim, depth)[::-1].astype(np.float64)
        camera_id = sim.model.camera_name2id(camera)
        camera_rotation = sim.data.cam_xmat[camera_id].reshape(3, 3) @ np.diag([1., -1., -1.])
        camera_origin = sim.data.cam_xpos[camera_id]
        focal = RAW_SIZE / (2 * np.tan(np.deg2rad(sim.model.cam_fovy[camera_id]) / 2))
        views.append(dict(z=meters, focal=focal, center=(RAW_SIZE - 1) / 2,
                          origin=(camera_origin - base_origin) @ base_rotation,
                          rot=base_rotation.T @ camera_rotation))
    return views

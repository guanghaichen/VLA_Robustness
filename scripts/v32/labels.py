"""DRF labels from original LIBERO controller commands and current RGB-D geometry."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation

from v32.pointmap import CAMERAS, GRID, LAYER_WIDTH_M, PATCH, PATCHES, RAW_SIZE, RAW_U, RAW_V, choose


@dataclass(frozen=True)
class OscDelta:
    input_min: np.ndarray
    input_max: np.ndarray
    output_min: np.ndarray
    output_max: np.ndarray

    @classmethod
    def from_controller(cls, controller):
        if not (controller.name == "OSC_POSE" and controller.control_dim == 6
                and controller.use_delta and controller.use_ori
                and controller.impedance_mode == "fixed"
                and controller.position_limits is None and controller.orientation_limits is None
                and controller.interpolator_pos is None and controller.interpolator_ori is None):
            raise ValueError("Expected the validated fixed, unclamped-pose OSC_POSE delta controller")
        names = ("input_min", "input_max", "output_min", "output_max")
        return cls(*(np.asarray(getattr(controller, name), dtype=np.float64).copy() for name in names))

    def scale_arm(self, actions):
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[-1] != 7 or not np.isfinite(actions[..., :6]).all():
            raise ValueError("Expected raw denormalized seven-dimensional policy actions")
        arm = np.clip(actions[..., :6], self.input_min, self.input_max)
        return self.output_min + (arm - self.input_min) * (
            (self.output_max - self.output_min) / (self.input_max - self.input_min)
        )


def command_trajectory(actions, action_valid, t0, r0, r_world_from_base, spec):
    """Integrate world-axis virtual commands starting from the observed hand pose."""
    actions = np.asarray(actions)
    valid = np.asarray(action_valid, dtype=bool)
    if actions.ndim != 2 or valid.shape != (len(actions),) or np.any(valid[1:] & ~valid[:-1]):
        raise ValueError("Valid steps must be a prefix of the action chunk")
    delta = spec.scale_arm(np.where(valid[:, None], actions, 0.))
    target_t = np.asarray(t0) + np.cumsum(delta[:, :3] @ r_world_from_base, axis=0)
    target_r = []
    rotation = np.asarray(r0)
    for step in Rotation.from_rotvec(delta[:, 3:] @ r_world_from_base).as_matrix():
        rotation = step @ rotation
        target_r.append(rotation)
    return target_t, np.stack(target_r)


def robot_depth_mask(sim, camera, scene, robot_ids):
    """Render robot depth at the current state and exclude visible robot support."""
    from robosuite.utils.camera_utils import get_real_depth_map

    options = sim._render_context_offscreen.vopt
    groups = sim.model.geom_group
    original_groups = groups.copy()
    geom_visible = options.geomgroup.copy()
    site_visible = options.sitegroup.copy()
    visible_robot_ids = robot_ids[geom_visible[original_groups[robot_ids]].astype(bool)]
    try:
        groups[:] = 5
        groups[visible_robot_ids] = 0
        options.geomgroup[:] = 0
        options.geomgroup[0] = 1
        options.sitegroup[:] = 0
        _, z_buffer = sim.render(width=RAW_SIZE, height=RAW_SIZE, camera_name=camera, depth=True)
    finally:
        groups[:] = original_groups
        options.geomgroup[:] = geom_visible
        options.sitegroup[:] = site_visible
    robot_depth = get_real_depth_map(sim, z_buffer)[::-1]
    self_pixels = scene["valid"] & (z_buffer[::-1] < 1.) & (robot_depth <= scene["depth"] + .003)
    return binary_dilation(self_pixels, structure=np.ones((3, 3), dtype=bool), iterations=2)


def label_patches(centers, low, scene, robot_mask, tool):
    keep = []
    rejected = 0
    for key in np.flatnonzero(np.isfinite(low)):
        row, col = divmod(key, GRID)
        block = np.s_[row * PATCH:(row + 1) * PATCH, col * PATCH:(col + 1) * PATCH]
        v, u = RAW_V[block], RAW_U[block]
        depth = scene["depth"][v, u]
        support = scene["valid"][v, u] & (low[key] <= depth) & (depth <= low[key] + LAYER_WIDTH_M)
        if (robot_mask[v, u] & support).any():
            rejected += 1
        else:
            keep.append(key)
    keys = np.asarray(keep, dtype=np.int32)
    points = centers[keys]
    chosen = np.argsort(np.linalg.norm(points - tool, axis=-1), kind="stable")[:32].tolist()
    if chosen:
        gap = np.min(np.linalg.norm(points[:, None] - points[chosen][None], axis=-1), axis=1)
        while len(chosen) < min(64, len(keys)):
            gap[chosen] = -1
            index = int(np.argmax(gap))
            chosen.append(index)
            gap = np.minimum(gap, np.linalg.norm(points - points[index], axis=-1))
    count = len(chosen)
    selected = np.zeros(64, dtype=np.int32)
    xyz = np.zeros((64, 3), dtype=np.float32)
    selected[:count] = keys[chosen]
    xyz[:count] = points[chosen]
    return selected, xyz, np.arange(64) < count, dict(candidates=len(keys), robot_depth_excluded=rejected)


def make_drf(env, scenes, lows, common, buffers, actions, action_mask, base_origin, base_r, controller):
    robot, sim = env.robots[0], env.sim
    site = robot.eef_site_id
    position = base_r.T @ (sim.data.site_xpos[site] - base_origin)
    rotation = base_r.T @ sim.data.site_xmat[site].reshape(3, 3)
    robot_ids = np.asarray([i for i in range(sim.model.ngeom)
                            if (sim.model.geom_id2name(i) or "").startswith(("robot0_", "gripper0_"))])
    if not robot_ids.size:
        raise ValueError("Could not identify the LIBERO robot geometry")
    chosen = [label_patches(centers, low, scene, robot_depth_mask(sim, camera, scene, robot_ids), position)
              for centers, low, scene, camera in zip(buffers["patch_xyz_m"], lows, scenes, CAMERAS, strict=True)]
    (i, points_external, valid_external, _), (j, points_wrist, valid_wrist, _) = chosen
    candidates = []
    for a in np.flatnonzero(valid_external):
        for b in np.flatnonzero(valid_wrist):
            if int(i[a]) * PATCHES + int(j[b]) in common:
                distance = float(np.linalg.norm(points_external[a] - points_wrist[b]))
                if distance <= .005:
                    candidates.append((int(a), int(b), distance, 0))
    shared = choose(candidates, lambda p: (p[2], p[0], p[1]))
    for a, b, _, _ in shared:
        points_external[a] = points_wrist[b] = (points_external[a] + points_wrist[b]) * .5

    t, r = command_trajectory(actions, action_mask, position, rotation, base_r, controller)
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    vertices = signs * .05 / (2 * np.sqrt(2))
    q0 = vertices @ rotation.T + position
    qh = np.einsum("hcd,kd->hkc", r, vertices) + t[:, None, :]
    gripper = np.concatenate([q0[None], qh], axis=0)
    bound = np.linalg.norm(qh - q0, axis=-1)
    keys, masks, coords, targets = [], [], [], []
    for camera, (patches, points, valid, _) in enumerate(chosen):
        distance = np.linalg.norm(points[None, :, None, :] - gripper[:, None, :, :], axis=-1)
        drf = distance[1:] - distance[0]
        mask = np.asarray(action_mask)[:, None, None] & valid[None, :, None]
        if np.any(mask & (np.abs(drf) > bound[:, None, :] + 1e-12)):
            raise ValueError("DRF exceeds the displacement bound")
        targets.append(np.where(mask, drf, 0.).astype(np.float32))
        keys.append(np.where(valid, patches + camera * PATCHES, 0).astype(np.int32))
        masks.append(valid)
        coords.append(points)
    return dict(drf_keys=np.stack(keys), drf_point_valid=np.stack(masks),
                drf_target_m=np.stack(targets), drf_point_xyz_m=np.stack(coords),
                training_t0_site=position, training_r0_site=rotation), shared, [row[-1] for row in chosen]

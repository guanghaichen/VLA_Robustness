"""Prepare and verify V3.2 training NPZ shards from action-aligned LIBERO replays.

Run with the project's uu environment and EGL settings. Each trajectory in an
external source manifest uses a replay NPZ and the episode metadata JSON beside
it. A source entry can select specific retained frame indices with "frames", or
use "all". The default is all retained frames.
"""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from v32.official_libero import OfficialLibero, check_official_coverage
from v32.pointmap import CAMERAS, prepare_geometry, read_rgbd
from v32.shards import load_fields, sha256
SCHEMA = {
    "agentview_rgb": ("uint8", (256, 256, 3)),
    "robot0_eye_in_hand_rgb": ("uint8", (256, 256, 3)),
    "policy_state": ("float32", (8,)),
    "prompt": ("str", ()),
    "actions": ("float32", (10, 7)),
    "action_mask": ("bool", (10,)),
    "patch_xyz_m": ("float32", (2, 256, 3)),
    "patch_valid": ("bool", (2, 256)),
    "pair_left": ("int32", (256,)),
    "pair_right": ("int32", (256,)),
    "pair_valid": ("bool", (256,)),
    "drf_keys": ("int32", (2, 64)),
    "drf_point_valid": ("bool", (2, 64)),
    "drf_target_m": ("float32", (2, 10, 64, 4)),
    "drf_point_xyz_m": ("float32", (2, 64, 3)),
    "training_t0_site": ("float64", (3,)),
    "training_r0_site": ("float64", (3, 3)),
}
SCALE_FLOOR_M = 1e-6


def get_fields():
    return {name: dict(dtype=dtype, shape_without_batch=list(shape))
            for name, (dtype, shape) in SCHEMA.items()}


def source_entries(args):
    if args.sources is not None:
        manifest = json.loads(args.sources.read_text())
        if manifest["schema_version"] != 1 or manifest["split"] != "train":
            raise ValueError("Only a schema-1 training source manifest may fit scales")
        def resolve_archive(entry):
            return {**entry, "archive": (args.sources.parent / entry["archive"]).resolve()}
        return [resolve_archive(entry) for entry in manifest["trajectories"]]

    diagnostic = args.project / "results/diagnostics"
    early = diagnostic / "opoa_e_preflight_20261130/replay"
    later = diagnostic / "opoa_view_preflight_20261130/additional_replays"
    return [
        dict(suite=tag, archive=directory / f"{tag}_original_fixture.npz")
        for tag, directory in (("spatial", early), ("goal", early), ("object", later), ("long", later))
    ]


def selected_frames(entry, count, frames_per_episode):
    frames = entry.get("frames")
    if frames is None:
        if frames_per_episode is None:
            frames = "all"
        else:
            # Include the final retained frame to exercise masked action padding.
            frames = np.rint(np.linspace(0, count-1, min(count, frames_per_episode))).astype(int).tolist()
    if frames == "all":
        return range(count)
    if (not isinstance(frames, list) or not frames
            or any(type(i) is not int or not 0 <= i < count for i in frames)
            or len(set(frames)) != len(frames)):
        raise ValueError("frames must be 'all' or unique in-range integer indices")
    return sorted(frames)


def prepare_sample(env, controller, state, actions, action_mask):
    from scipy.spatial.transform import Rotation
    from v32.labels import make_drf

    sim, robot = env.sim, env.robots[0]
    obs = env.set_init_state(state)
    sim.forward()
    base = sim.model.body_name2id(robot.robot_model.root_body)
    origin = sim.data.body_xpos[base].copy()
    rotation = sim.data.body_xmat[base].reshape(3, 3).copy()
    views = read_rgbd(env, obs)
    sample, scenes, lows, common = prepare_geometry(views)
    for name in CAMERAS:
        sample[f"{name}_rgb"] = np.ascontiguousarray(obs[f"{name}_image"][::-1, ::-1])
    sample["policy_state"] = np.concatenate((
        sim.data.site_xpos[robot.eef_site_id],
        Rotation.from_matrix(sim.data.get_body_xmat(robot.robot_model.eef_name)).as_rotvec(),
        sim.data.qpos[robot._ref_gripper_joint_pos_indexes],
    )).astype(np.float32)
    sample["actions"], sample["action_mask"] = actions, action_mask
    drf, shared, filtering = make_drf(env, scenes, lows, common, sample, actions, action_mask,
                                      origin, rotation, controller)
    sample.update(drf)
    shared_slots = [[a,b] for a,b,_,_ in shared]
    return sample, shared_slots, filtering


def validate_row(sample, shared_slots):
    if set(sample) != set(SCHEMA):
        raise ValueError("Shard row fields differ from the V3.2 schema")
    for name, (dtype, shape) in SCHEMA.items():
        arr = np.asarray(sample[name])
        dtype_matches = arr.dtype.kind == "U" if dtype == "str" else arr.dtype == np.dtype(dtype)
        if not dtype_matches or arr.shape != shape:
            raise ValueError(f"Unexpected {name} type/shape: {arr.dtype} {arr.shape}")
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite {name}")

    steps = sample["action_mask"]
    live_steps = int(steps.sum())
    if not live_steps or not np.array_equal(steps, np.arange(10)<live_steps):
        raise ValueError("Action mask must be a nonempty valid prefix")
    np.testing.assert_array_equal(
        sample["actions"][~steps], np.repeat(sample["actions"][[live_steps-1]], 10-live_steps, axis=0)
    )
    points = sample["drf_point_valid"]
    labels = sample["drf_target_m"]
    valid_labels = points[:,None,:,None] & steps[None,:,None,None]
    if np.any(np.where(valid_labels, 0., labels)) or np.any(sample["patch_xyz_m"][~sample["patch_valid"]]):
        raise ValueError("Invalid entries must have zero fill")
    if np.any(sample["drf_point_xyz_m"][~points]) or np.any(sample["drf_keys"][~points]):
        raise ValueError("Invalid DRF points/keys must have zero fill")
    coordinates, geometry_valid = sample["patch_xyz_m"], sample["patch_valid"]
    pair_mask = sample["pair_valid"]
    n = int(pair_mask.sum())
    if not np.array_equal(pair_mask, np.arange(256)<n):
        raise ValueError("Pair mask must form a valid prefix")
    for camera, name in enumerate(("pair_left", "pair_right")):
        lower = camera*256
        raw_pair = sample[name]
        partner = raw_pair[pair_mask] - lower
        label_keys = sample["drf_keys"][camera, points[camera]] - lower
        for keys in (partner, label_keys):
            if (np.any(keys < 0) or np.any(keys >= 256) or len(np.unique(keys)) != len(keys)
                    or not geometry_valid[camera, keys].all()):
                raise ValueError("A live pair or DRF key is duplicated or points outside valid geometry")
        if np.any(raw_pair[~pair_mask]):
            raise ValueError("Invalid pair indices must have zero fill")

    # Shared DRF labels are intentionally computed at the mean of two input
    # representatives. All other supervised coordinates equal the input point.
    expected = np.zeros_like(sample["drf_point_xyz_m"])
    for camera in range(2):
        expected[camera,points[camera]] = coordinates[
            camera, sample["drf_keys"][camera,points[camera]]-camera*256
        ]
    used = (set(),set())
    for left,right in shared_slots:
        for camera,slot in enumerate((left,right)):
            if not 0 <= slot < 64 or not points[camera,slot] or slot in used[camera]:
                raise ValueError("DRF shared labels require unique, valid slots")
            used[camera].add(slot)
        if np.linalg.norm(expected[0,left]-expected[1,right]) > .0050001:
            raise ValueError("DRF shared labels exceed the 5 mm representative cutoff")
        expected[0,left] = expected[1,right] = (expected[0,left]+expected[1,right])*.5
        np.testing.assert_array_equal(labels[0,:,left],labels[1,:,right])
    np.testing.assert_array_equal(sample["drf_point_xyz_m"],expected)


def moment_sums(shard):
    xyz = np.asarray(shard["patch_xyz_m"],dtype=np.float64)
    drf = np.asarray(shard["drf_target_m"],dtype=np.float64)
    xyz_mask = shard["patch_valid"]
    drf_mask = shard["drf_point_valid"][:,:,None,:,None] & shard["action_mask"][:,None,:,None,None]
    return (float(np.square(xyz[xyz_mask]).sum(dtype=np.float64)), int(xyz_mask.sum())*3,
            float(np.sum(np.square(drf),where=drf_mask,dtype=np.float64)), int(drf_mask.sum())*4)


def finalize_scales(moments):
    xyz_sums, xyz_counts, drf_sums, drf_counts = zip(*moments,strict=True)
    xyz_n, drf_n = sum(xyz_counts), sum(drf_counts)
    if not xyz_n or not drf_n:
        raise ValueError("Cannot fit scales without valid training geometry and DRF labels")
    xyz_sse, drf_sse = sum(xyz_sums), sum(drf_sums)
    return dict(xyz_rms_m=max(float(np.sqrt(xyz_sse/xyz_n)),SCALE_FLOOR_M),
                drf_s0_m=max(float(np.sqrt(drf_sse/drf_n)),SCALE_FLOOR_M),
                xyz_valid_scalar_count=xyz_n, drf_valid_scalar_count=drf_n,
                xyz_sum_squares_m2=xyz_sse, drf_sum_squares_m2=drf_sse,
                fitted_split="train", floor_m=SCALE_FLOOR_M,
                aggregation="sqrt(sum of squared valid scalar values / valid scalar count)")


class ShardWriter:
    def __init__(self, directory, rows, *, mapped=False):
        self.directory = directory
        self.rows = rows
        self.suffix = ".npy" if mapped else ".npz"
        self.shards, self.samples, self.pending, self.moments = [], [], [], []

    def add(self, sample, meta):
        validate_row(sample, meta["shared_drf_slots"])
        identity = dict(meta, sample_index=len(self.samples), row=len(self.pending),
                        shard=f"shard_{len(self.shards):05d}{self.suffix}")
        self.pending.append(sample)
        self.samples.append(identity)
        if len(self.pending) == self.rows:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        shard = {name: np.stack([row[name] for row in self.pending]) for name in SCHEMA}
        filename = self.samples[-1]["shard"]
        path = self.directory / filename
        if self.suffix == ".npy":
            dtype = [(name, field.dtype, field.shape[1:]) for name, field in shard.items()]
            rows = np.empty(len(self.pending), dtype=dtype)
            for name, field in shard.items():
                rows[name] = field
            np.save(path, rows, allow_pickle=False)
        else:
            np.savez_compressed(path, **shard)
        self.shards.append(dict(path=filename,rows=len(self.pending),sha256=sha256(path),
                                first_sample_index=len(self.samples)-len(self.pending)))
        self.moments.append(moment_sums(shard))
        self.pending.clear()


def replay_one(entry, args, writer, seen, get_libero_path, env_class, official):
    from v32.labels import OscDelta

    archive = Path(entry["archive"])
    meta_file = archive.with_suffix(".json")
    metadata = json.loads(meta_file.read_text())
    if metadata.get("split","train") != "train":
        raise ValueError(f"Refusing a replay marked outside training: {archive}")
    episode = int(metadata["openpi_episode"])
    bddl = metadata["bddl"]
    if "_view_" in Path(bddl).stem:
        raise ValueError(f"Refusing a shifted viewpoint in the training replay: {bddl}")
    key = episode
    if key in seen:
        raise ValueError(f"Duplicate replay episode {episode}")
    seen.add(key)
    source = dict(suite=entry["suite"],episode=episode,path=str(archive), sha256=sha256(archive),
                  metadata_path=str(meta_file),metadata_sha256=sha256(meta_file),bddl=bddl)
    with np.load(archive, allow_pickle=False) as replay:
        retained, states, raw = (replay[name] for name in ("retained","states","actions"))
        actions = replay["openpi_actions"]
        if (retained.ndim != 1 or not np.issubdtype(retained.dtype,np.integer)
                or not len(retained) or np.any(np.diff(retained)<=0)
                or retained[0]<0 or retained[-1]>=len(states) or retained[-1]>=len(raw)
                or actions.shape != (len(retained),7) or not np.isfinite(actions).all()):
            raise ValueError(f"Invalid actions/retained rows in {archive}")
        np.testing.assert_allclose(actions,raw[retained],atol=1e-6,rtol=0)
        if official is not None:
            official.verify_identity(entry, metadata)
            original_actions = official.actions(episode)
            np.testing.assert_array_equal(actions.astype(np.float32), original_actions)
            source["official_actions_sha256"] = hashlib.sha256(original_actions.tobytes()).hexdigest()
        frames = selected_frames(entry,len(retained),args.frames_per_episode)
        source.update(selection="all" if isinstance(frames,range) else list(frames),rows=len(frames))
        env = env_class(bddl_file_name=str(Path(get_libero_path("bddl_files")) / bddl),hard_reset=False,
                        camera_widths=256,camera_heights=256,camera_depths=True,
                        render_gpu_device_id=args.egl_device)
        try:
            env.seed(7)
            env.reset()
            controller = OscDelta.from_controller(env.robots[0].controller)
            for frame in frames:
                rows = frame+np.arange(10)
                mask = rows<len(retained)
                command = actions[np.minimum(rows,len(retained)-1)].astype(np.float32)
                raw_row = int(retained[frame])
                sample, shared_slots, filtering = prepare_sample(env,controller,states[raw_row],command,mask)
                sample["prompt"] = np.asarray(metadata["prompt"])
                writer.add(sample,dict(suite=entry["suite"],episode=episode,frame=int(frame),raw_hdf5_row=raw_row,
                                       pair_count=int(sample["pair_valid"].sum()),valid_steps=int(mask.sum()),
                                       valid_xyz=sample["patch_valid"].sum(axis=1).tolist(),
                                       valid_drf=sample["drf_point_valid"].sum(axis=1).tolist(),
                                       shared_drf_slots=shared_slots,self_filter_audit=filtering))
        finally:
            env.close()
    print("REPLAY_READY",entry["suite"],episode,source["rows"],flush=True)
    return source


def build(args):
    project = args.project.resolve()
    args.project = project
    if args.out.exists():
        raise FileExistsError(f"Dataset already exists: {args.out}. Pick a new output path.")
    entries = source_entries(args)
    if not entries:
        raise ValueError("No training replay sources")
    official = None
    if args.official_root is not None:
        if args.pilot or args.frames_per_episode is not None:
            raise ValueError("Official preparation requires --sources and every retained frame")
        official = OfficialLibero(args.official_root)
        official.verify_sources(entries)
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    args.out.parent.mkdir(parents=True,exist_ok=True)
    inputs = dict(
        source_manifest_sha256=sha256(args.sources) if args.sources is not None else None,
        renderer_sha256={name: sha256(Path(__file__).with_name(name + ".py"))
                        for name in ("prepare_data", "pointmap", "labels")},
        shard_rows=args.shard_rows,
        official_dataset=official.coverage() if official is not None else None,
    )
    if official is None:
        if args.resume:
            raise ValueError("Only full official preparation supports --resume")
        with tempfile.TemporaryDirectory(prefix=f".{args.out.name}.", dir=args.out.parent) as folder:
            stage = Path(folder)
            result = render_dataset(stage, args, entries, inputs, get_libero_path, OffScreenRenderEnv, official)
            stage.rename(args.out)
    else:
        stage = args.out.with_name(f".{args.out.name}.building")
        stage.mkdir(exist_ok=True)
        with (stage/"build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            progress = stage/"episodes"
            signature = stage/"build_inputs.json"
            if signature.is_file():
                if not args.resume:
                    raise FileExistsError(f"Preparation exists at {stage}. Add --resume to continue.")
                if json.loads(signature.read_text()) != inputs:
                    raise ValueError(f"Preparation inputs changed since {stage} was created")
            else:
                write_json(signature, inputs)
            progress.mkdir(exist_ok=True)
            result = render_dataset(stage, args, entries, inputs, get_libero_path, OffScreenRenderEnv, official,
                                    progress=progress)
            stage.rename(args.out)
            shutil.rmtree(args.out/"episodes")
    print("DATA_READY",str(args.out),json.dumps(result),flush=True)


def write_json(path, contents):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(contents, indent=2) + "\n")
    temporary.replace(path)


def render_dataset(stage, args, entries, inputs, get_libero_path, env_class, official, *, progress=None):
    writer = ShardWriter(stage, args.shard_rows, mapped=official is not None)
    sources, seen = [], set()
    for index, entry in enumerate(entries):
        journal = progress / f"{index:05d}.json" if progress is not None else None
        if journal is not None and journal.is_file():
            saved = json.loads(journal.read_text())
            source = saved["source"]
            if source["path"] != str(entry["archive"]) or source["episode"] in seen:
                raise ValueError(f"Saved episode does not match {entry['archive']}")
            for shard in saved["shards"]:
                filename = shard["path"]
                if Path(filename).name != filename or not (stage/filename).is_file():
                    raise FileNotFoundError(f"Missing recorded shard {filename} in {stage}")
            writer.shards.extend(saved["shards"])
            writer.samples.extend(saved["samples"])
            writer.moments.extend(saved["moments"])
            seen.add(source["episode"])
        else:
            previous = (len(writer.shards), len(writer.samples), len(writer.moments))
            source = replay_one(entry, args, writer, seen, get_libero_path, env_class, official)
            if journal is not None:
                writer.flush()
                shard_start, sample_start, moments_start = previous
                write_json(journal, dict(source=source, shards=writer.shards[shard_start:],
                                         samples=writer.samples[sample_start:], moments=writer.moments[moments_start:]))
        sources.append(source)
    writer.flush()
    report = dict(
        schema_version=1, split="train", pilot=bool(args.pilot),
        sample_count=len(writer.samples), fields=get_fields(), scales=finalize_scales(writer.moments),
        shards=writer.shards, samples=writer.samples, sources=sources,
        pair_rule="center5", camera_order=list(CAMERAS), xyz_unit="meter", drf_unit="meter",
        raw_replay_source_manifest_sha256=inputs["source_manifest_sha256"],
        renderer_support_sha256=inputs["renderer_sha256"], optimizer_updates=0,
    )
    if official is not None:
        report["official_coverage"] = inputs["official_dataset"]
    write_json(stage/"manifest.json", report)
    result = verify(stage)
    write_json(stage/"verification.json", result)
    return result


def verify(directory):
    manifest = json.loads((directory/"manifest.json").read_text())
    if manifest["schema_version"] != 1 or manifest["split"] != "train" or manifest["fields"] != get_fields():
        raise ValueError("Unexpected manifest version, schema or split")
    check_official_coverage(manifest)
    samples, count, moments, identities = manifest["samples"], 0, [], set()
    for shard in manifest["shards"]:
        filename = shard["path"]
        if Path(filename).name != filename or shard["first_sample_index"] != count:
            raise ValueError("Shard path or index is invalid")
        path = directory/filename
        if sha256(path) != shard["sha256"]:
            raise ValueError(f"Checksum mismatch in {filename}")
        values = load_fields(path)
        if values.keys() != SCHEMA.keys():
            raise ValueError(f"Unexpected fields in {filename}")
        if not all(len(array) == shard["rows"] for array in values.values()):
            raise ValueError(f"Unexpected row count in {filename}")
        moments.append(moment_sums(values))
        for row in range(shard["rows"]):
            meta = samples[count]
            if (meta["sample_index"],meta["shard"],meta["row"]) != (count,filename,row):
                raise ValueError("Manifest sample index is inconsistent")
            identity = (meta["episode"],meta["frame"])
            if identity in identities:
                raise ValueError("Duplicate sample across shards")
            identities.add(identity)
            sample = {name: array[row] for name,array in values.items()}
            validate_row(sample,meta["shared_drf_slots"])
            if (meta["pair_count"] != int(sample["pair_valid"].sum())
                    or meta["valid_steps"] != int(sample["action_mask"].sum())
                    or meta["valid_xyz"] != sample["patch_valid"].sum(axis=1).tolist()
                    or meta["valid_drf"] != sample["drf_point_valid"].sum(axis=1).tolist()):
                raise ValueError("Per-sample counts differ from manifest")
            count += 1
    if count != len(samples) or count != manifest["sample_count"]:
        raise ValueError("Sample count differs from shard totals")
    if finalize_scales(moments) != manifest["scales"]:
        raise ValueError("Training scales differ when recomputed from verified shards")
    return dict(sample_count=count,shard_count=len(manifest["shards"]),
                checksums_verified=True,shard_rows_verified=True,deduplicated=True,
                scales_recomputed=True,scales=manifest["scales"])


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Use an integer greater than zero")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command",required=True)
    create = command.add_parser("build",help="Render original replays, fit training scales and write sharded data")
    group = create.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot",action="store_true",help="Use the four already aligned training-source replays")
    group.add_argument("--sources",type=Path,help="JSON schema-1 training manifest of source trajectories")
    create.add_argument("--project",type=Path,required=True)
    create.add_argument("--official-root",type=Path,help="Verify the full pinned physical-intelligence/libero train split")
    create.add_argument("--out",type=Path,required=True)
    create.add_argument("--frames-per-episode",type=positive_int,help="Evenly sample up to N frames unless source specifies frames")
    create.add_argument("--shard-rows",type=positive_int,default=64)
    create.add_argument("--egl-device",type=int,default=3)
    create.add_argument("--resume", action="store_true", help="Continue an incomplete official build by episode")
    check = command.add_parser("verify",help="Re-open shards and recompute masks, counts and scales without EGL")
    check.add_argument("--data",type=Path,required=True)
    args = parser.parse_args()
    if args.command == "build":
        build(args)
    else:
        print(json.dumps(verify(args.data),indent=2),flush=True)


if __name__ == "__main__":
    main()

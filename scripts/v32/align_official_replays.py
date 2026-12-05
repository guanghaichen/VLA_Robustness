"""Align original LIBERO HDF5 states to every official OpenPI training episode."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from v32.official_libero import EPISODES, OfficialLibero, SUITE_FOLDERS, task_from_bddl


def retained_rows(actions):
    """Drop no-op arm commands unless they change the last retained gripper."""
    keep = []
    for index, action in enumerate(actions):
        still = np.linalg.norm(action[:6]) < 1e-4
        same_grip = not keep or action[6] == actions[keep[-1], 6]
        if not (still and same_grip):
            keep.append(index)
    return np.asarray(keep, dtype=np.int64)


def locate_sources(official, raw_root):
    groups = defaultdict(list)
    for episode, row in official.episodes.items():
        groups[row["suite"], row["prompt"].lower()].append(episode)
    files = {}
    for suite, folder in SUITE_FOLDERS.items():
        for path in sorted((raw_root / folder).glob("*_demo.hdf5")):
            stem = path.name.removesuffix("_demo.hdf5")
            name = (suite, task_from_bddl(stem, suite))
            if name not in groups:
                continue
            if name in files:
                raise ValueError(f"Two raw HDF5 files match official task: {name}")
            files[name] = path
    missing = sorted(groups.keys() - files.keys())
    parquet_count = sum(official.parquet(episode).is_file() for episode in official.episodes)
    if missing or parquet_count != EPISODES:
        raise ValueError(
            f"Missing full source corpus: {len(files)}/{len(groups)} raw task HDF5 files, "
            f"{parquet_count}/{EPISODES} official Parquet files. First missing raw tasks: {missing[:4]}"
        )
    return [(files[task], task[0], episodes) for task, episodes in groups.items()]


def match_task(official, raw_root, path, suite, episodes, out):
    import h5py

    entries = []
    relative_path = path.relative_to(raw_root).as_posix()
    with h5py.File(path, "r") as archive:
        demos = archive["data"]
        candidates = defaultdict(list)
        for name, demo in demos.items():
            actions = demo["actions"][()]
            if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
                raise ValueError(f"Invalid original actions: {path} {name}")
            rows = retained_rows(actions)
            candidates[len(rows)].append((name, actions, rows, actions[rows].astype(np.float32)))
        used = set()
        for episode in episodes:
            expected = official.actions(episode)
            matches = [row for row in candidates[len(expected)]
                       if np.allclose(row[3], expected, atol=1e-6, rtol=0)]
            names = [row[0] for row in matches]
            if len(matches) != 1 or names[0] in used:
                raise ValueError(f"Expected a unique unused original replay for episode {episode}: {names}")
            name, actions, rows, _ = matches[0]
            used.add(name)
            states = demos[name]["states"][()]
            if states.ndim != 2 or len(states) != len(actions) or not np.isfinite(states).all():
                raise ValueError(f"Invalid original states: {path} {name}")
            stem = f"episode_{episode:06d}"
            np.savez_compressed(out / f"{stem}.npz", states=states, actions=actions,
                                retained=rows, openpi_actions=expected)
            metadata = dict(split="train", openpi_episode=episode, prompt=official.episodes[episode]["prompt"],
                            raw_demo=name, original_file=relative_path,
                            bddl=relative_path.removesuffix("_demo.hdf5") + ".bddl",
                            raw_frames=len(actions), kept_frames=len(rows),
                            max_absolute_action_error=float(np.max(np.abs(actions[rows] - expected))))
            entry = dict(suite=suite, archive=f"{stem}.npz", frames="all")
            official.verify_identity(entry, metadata)
            (out / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n")
            entries.append(entry)
    print("ALIGNED", suite, path.name, len(entries), flush=True)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    official = OfficialLibero(args.official_root)
    tasks = locate_sources(official, args.raw_root)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{args.out.name}.", dir=args.out.parent))
    try:
        entries = [entry for path, suite, episodes in tasks
                   for entry in match_task(official, args.raw_root, path, suite, episodes, stage)]
        official.verify_sources([{**entry, "archive": stage / entry["archive"]} for entry in entries])
        index = dict(schema_version=1, split="train", trajectories=entries,
                     official=official.coverage())
        (stage / "sources.json").write_text(json.dumps(index, indent=2) + "\n")
        stage.rename(args.out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print("OFFICIAL_REPLAYS_READY", str(args.out / "sources.json"), EPISODES, flush=True)


if __name__ == "__main__":
    main()

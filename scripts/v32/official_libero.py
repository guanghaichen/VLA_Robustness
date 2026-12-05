"""Identity and coverage checks for the official OpenPI LIBERO train split."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


DATASET = "physical-intelligence/libero"
REVISION = "a4336d589d589045d1c56423ffdf3b88a0e19b1f"
EPISODES = 1693
FRAMES = 273465
SUITES = ("long", "goal", "object", "spatial")
SUITE_FOLDERS = dict(zip(SUITES, ("libero_10", "libero_goal", "libero_object", "libero_spatial"), strict=True))
SUITE_TOTALS = {
    "long": {"episodes": 379, "frames": 101469},
    "goal": {"episodes": 428, "frames": 52042},
    "object": {"episodes": 454, "frames": 66984},
    "spatial": {"episodes": 432, "frames": 52970},
}
METADATA_SHA256 = {
    "info.json": "77c0da93c67960bac803a8ea25dabf380d752c26c1d91c54151121dd10e7d82f",
    "episodes.jsonl": "0479a2ced6117700e4638a1da54dccd9f60ae5f47485ea6d91390c869befcf08",
    "tasks.jsonl": "e72ef3cf7ca7a3abe70b3e142a0d1acf2719d2a3f27598869092cc4f1762bb99",
}


def read_jsonl(raw):
    return [json.loads(line) for line in raw.splitlines()]


def task_from_bddl(stem, suite):
    name = stem.lower()
    if suite == "long":
        # LIBERO-10 BDDLs prefix task descriptions with the original scene.
        _, separator, name = name.partition("_scene")
        if not separator:
            return ""
        name = name.split("_", 1)[-1]
    return name.replace("_", " ")


class OfficialLibero:
    def __init__(self, root):
        self.root = Path(root).resolve()
        verified = {}
        for name, expected in METADATA_SHA256.items():
            raw = (self.root / "meta" / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Official LIBERO metadata differs from the pinned snapshot: {name}")
            verified[name] = raw
        self.info = json.loads(verified["info.json"])
        task_indices = {row["task"]: row["task_index"] for row in read_jsonl(verified["tasks.jsonl"])}
        self.episodes = {}
        for row in read_jsonl(verified["episodes.jsonl"]):
            prompt, = row["tasks"]
            task = task_indices[prompt]
            self.episodes[row["episode_index"]] = dict(
                task=task, prompt=prompt, length=row["length"], suite=SUITES[task // 10]
            )

    def parquet(self, episode):
        path = self.info["data_path"].format(
            episode_chunk=episode // self.info["chunks_size"], episode_index=episode
        )
        return self.root / path

    def verify_sources(self, entries):
        ids = set()
        for entry in entries:
            archive = Path(entry["archive"])
            metadata = json.loads(archive.with_suffix(".json").read_text())
            episode = metadata["openpi_episode"]
            expected = self.episodes.get(episode)
            if type(episode) is not int or expected is None or episode in ids:
                raise ValueError(f"Unexpected or duplicate official episode in {archive}: {episode}")
            self.verify_identity(entry, metadata)
            if entry.get("frames", "all") not in (None, "all"):
                raise ValueError(f"Formal preparation uses every retained frame: {archive}")
            if not archive.is_file():
                raise FileNotFoundError(archive)
            ids.add(episode)
        missing = sorted(self.episodes.keys() - ids)
        parquet_count = sum(self.parquet(episode).is_file() for episode in self.episodes)
        if missing or parquet_count != EPISODES:
            raise ValueError(
                f"Official train split is incomplete: {len(ids)}/{EPISODES} aligned replays, "
                f"{parquet_count}/{EPISODES} Parquet files. First missing replay IDs: {missing[:8]}"
            )

    def verify_identity(self, entry, metadata):
        episode = metadata["openpi_episode"]
        expected = self.episodes[episode]
        suite = expected["suite"]
        bddl = Path(metadata["bddl"])
        if (entry["suite"] != suite or metadata["prompt"] != expected["prompt"]
                or bddl.parent.as_posix() != SUITE_FOLDERS[suite]
                or metadata.get("split", "train") != "train"):
            raise ValueError(f"Source suite/prompt/split differs from official episode {episode}")
        if bddl.suffix != ".bddl" or task_from_bddl(bddl.stem, suite) != expected["prompt"].lower():
            raise ValueError(f"BDDL name differs from official episode {episode}: {bddl}")

    def actions(self, episode):
        import pyarrow.parquet as pq

        expected = self.episodes[episode]
        columns = ["episode_index", "task_index", "frame_index", "actions"]
        table = pq.read_table(self.parquet(episode), columns=columns)
        n = expected["length"]
        for key, identity in zip(columns[:3], (np.full(n, episode), np.full(n, expected["task"]), np.arange(n)),
                                 strict=True):
            if not np.array_equal(np.asarray(table[key]), identity):
                raise ValueError(f"Unaligned official {key} for episode {episode}")
        actions = np.asarray(table["actions"].to_pylist(), dtype="<f4")
        if actions.shape != (n, 7) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid official action shape or values for episode {episode}: {actions.shape}")
        return actions

    def coverage(self):
        by_suite = {}
        for suite in SUITES:
            lengths = [entry["length"] for entry in self.episodes.values() if entry["suite"] == suite]
            by_suite[suite] = dict(episodes=len(lengths), frames=sum(lengths))
        return dict(dataset=DATASET, revision=REVISION, metadata_sha256=METADATA_SHA256, episodes=EPISODES,
                    frames=FRAMES, by_suite=by_suite,
                    episode_lengths=[self.episodes[i]["length"] for i in range(EPISODES)])


def check_official_coverage(manifest):
    """Detect missing or repeated official frames before a formal run."""
    coverage = manifest.get("official_coverage")
    if coverage is None:
        return
    lengths = coverage["episode_lengths"]
    if (manifest["split"] != "train" or manifest["pilot"] or coverage["dataset"] != DATASET
            or coverage["revision"] != REVISION
            or coverage["metadata_sha256"] != METADATA_SHA256
            or coverage["episodes"] != EPISODES or coverage["frames"] != FRAMES
            or coverage["by_suite"] != SUITE_TOTALS
            or len(lengths) != EPISODES or any(type(n) is not int or n <= 0 for n in lengths)
            or sum(lengths) != FRAMES or manifest["sample_count"] != FRAMES):
        raise ValueError("Invalid official LIBERO coverage record")
    expected_rows = {episode: n for episode, n in enumerate(lengths)}
    sources = {}
    source_episodes, source_frames = Counter(), Counter()
    for row in manifest["sources"]:
        episode = row["episode"]
        if (episode in sources or row["selection"] != "all" or row["rows"] != expected_rows.get(episode)
                or len(row.get("official_actions_sha256", "")) != 64):
            raise ValueError(f"Unverified or incomplete official source episode {episode}")
        sources[episode] = row["suite"]
        source_episodes[row["suite"]] += 1
        source_frames[row["suite"]] += row["rows"]
    if (set(sources) != set(expected_rows)
            or source_episodes != {k: v["episodes"] for k, v in SUITE_TOTALS.items()}
            or source_frames != {k: v["frames"] for k, v in SUITE_TOTALS.items()}):
        raise ValueError("Missing official source episodes or suites")
    next_frame = Counter()
    for row in manifest["samples"]:
        episode = row["episode"]
        expected = next_frame[episode]
        if (row["suite"] != sources.get(episode) or row["frame"] != expected
                or expected >= expected_rows.get(episode, 0)):
            raise ValueError(f"Unexpected official episode/frame order: {episode}/{row['frame']}")
        next_frame[episode] += 1
    if next_frame != expected_rows:
        raise ValueError("Prepared shards omit retained official frames")

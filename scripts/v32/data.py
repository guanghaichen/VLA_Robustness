"""Read prepared V3.2 train-only shards for either side of the comparison."""

from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from openpi import transforms
from openpi.models import model
from openpi.policies import libero_policy
from openpi.shared import normalize
from openpi.training import config

from v32.official_libero import check_official_coverage
from v32.shards import load_fields, sha256, shard_file_state

CAMERAS = ("agentview", "robot0_eye_in_hand")
GEOMETRY_FIELDS = ("patch_xyz_m", "patch_valid", "pair_left", "pair_right", "pair_valid",
                   "drf_keys", "drf_point_valid", "action_mask", "drf_target_m")


class TrainingSplit:
    def __init__(self, path, *, audited_shards=None):
        self.path = Path(path).resolve()
        raw = self.path.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        self.manifest = json.loads(raw)
        if self.manifest["schema_version"] != 1 or self.manifest["split"] != "train":
            raise ValueError("Expected a version 1 train-only manifest")
        check_official_coverage(self.manifest)
        self.samples = self.manifest["samples"]
        if not self.samples:
            raise ValueError("The training manifest contains no samples")
        if any(row["sample_index"] != i for i,row in enumerate(self.samples)):
            raise ValueError("Manifest sample indices must be contiguous and ordered")
        ids = {(row["suite"],row["episode"],row["raw_hdf5_row"]) for row in self.samples}
        if len(ids) != len(self.samples):
            raise ValueError("Duplicate source frames in the training manifest")
        self.shards = {row["path"]:row for row in self.manifest["shards"]}
        self.scales = self.manifest["scales"]
        for field, scale_field in (("xyz", "xyz_rms_m"),("drf","drf_s0_m")):
            value=self.scales[scale_field]
            n=self.scales[f"{field}_valid_scalar_count"]
            if n <= 0:
                raise ValueError(f"No valid {field} scalars in the training split")
            expected=max(math.sqrt(self.scales[f"{field}_sum_squares_m2"]/n),1e-6)
            if not math.isfinite(value) or not math.isclose(value,expected,rel_tol=1e-6):
                raise ValueError(f"Invalid locked {field} scale")
        self.cached = OrderedDict()
        self.checked_files = set()
        self.audited_shards = {}
        if audited_shards is not None and audited_shards["manifest_sha256"] == self.digest:
            self.audited_shards = audited_shards["file_states"]
        self.cached_order = None
        self.order_key = None

    def example(self, index):
        sample = self.samples[index]
        reference = sample["shard"]
        rel = self.manifest["shards"][reference]["path"] if isinstance(reference,int) else reference
        if rel not in self.cached:
            path = (self.path.parent / rel).resolve()
            if not path.is_relative_to(self.path.parent):
                raise ValueError(f"Shard must be inside the data directory: {path}")
            if rel not in self.checked_files:
                verified_state = self.audited_shards.get(rel)
                unchanged = verified_state is not None and verified_state == shard_file_state(path)
                if not unchanged and sha256(path) != self.shards[rel]["sha256"]:
                    raise ValueError(f"Incorrect shard checksum: {path}")
                self.checked_files.add(rel)
            data = load_fields(path)
            if any(len(value) != self.shards[rel]["rows"] for value in data.values()):
                raise ValueError(f"Inconsistent shard row count: {path}")
            self.cached[rel] = data
            limit = 64 if path.suffix == ".npy" else 2
            if len(self.cached) > limit:
                self.cached.popitem(last=False)
        self.cached.move_to_end(rel)
        return {key:value[sample["row"]] for key,value in self.cached[rel].items()}

    def batch_indices(self, step, batch_size, seed):
        if not 0 < batch_size <= len(self.samples):
            raise ValueError("Batch size must fit inside the training split")
        count = len(self.samples)//batch_size
        epoch, index = divmod(step,count)
        if self.order_key != (seed, epoch):
            self.cached_order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(self.samples))
            self.order_key = (seed, epoch)
        return self.cached_order[index*batch_size:(index+1)*batch_size]


class Collator:
    def __init__(self, project, spec, *, prompt_slots=None):
        asset = project/"models/pi05_libero/assets/physical-intelligence/libero"
        self.to_libero = libero_policy.LiberoInputs(model_type=spec.model_type)
        self.normalization = transforms.Normalize(normalize.load(asset),use_quantiles=True)
        self.transforms = config.ModelTransformFactory()(spec).inputs
        self.prompt_slots = prompt_slots

    def __call__(self, rows, *, geometry, host=False):
        prepared = []
        for sample in rows:
            data = self.to_libero({
                "observation/state":sample["policy_state"],
                "observation/image":sample["agentview_rgb"],
                "observation/wrist_image":sample["robot0_eye_in_hand_rgb"],
                "actions":sample["actions"], "prompt":str(sample["prompt"]),
            })
            data = self.normalization(data)
            for apply in self.transforms:
                data = apply(data)
            if self.prompt_slots is not None:
                limit = self.prompt_slots
                if np.any(data["tokenized_prompt_mask"][limit:]):
                    raise ValueError(f"Prompt exceeds the configured {limit} language slots: {sample['prompt']}")
                data["tokenized_prompt"] = data["tokenized_prompt"][:limit]
                data["tokenized_prompt_mask"] = data["tokenized_prompt_mask"][:limit]
            prepared.append(data)
        asarray = np.asarray if host else jnp.asarray
        batch = jax.tree.map(lambda *x: asarray(np.stack(x)), *prepared)
        payload = {}
        if geometry:
            payload = {k: asarray(np.stack([row[k] for row in rows])) for k in GEOMETRY_FIELDS}
        return model.Observation.from_dict(batch), batch["actions"], payload

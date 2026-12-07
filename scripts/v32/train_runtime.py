"""Checkpoint ownership, stop handling and SwanLab for V3.2 training."""

from contextlib import contextmanager
import fcntl
import json
import os
import signal

from openpi.shared import array_typing as at
import orbax.checkpoint as ocp


SAVE_POLICY_FIELDS = {"save_every", "save_every_minutes", "keep_period"}


def write_json(path, value):
    temp = path.with_suffix(".partial")
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temp.replace(path)


@contextmanager
def open_checkpoint_run(output, run, *, resume, keep_period):
    """Keep a single writer for a run and leave the last committed save restorable."""
    from openpi.training import checkpoints

    if resume and not (output / "run.json").is_file():
        raise FileNotFoundError(f"No training run to resume in {output}")
    output.mkdir(parents=True, exist_ok=resume)
    with (output / ".train.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is training in {output}") from exc
        metadata = output / "run.json"
        if resume:
            previous = json.loads(metadata.read_text())
            changed = sorted(k for k in (previous.keys() | run.keys()) - SAVE_POLICY_FIELDS
                             if previous.get(k) != run.get(k))
            if changed:
                raise ValueError(f"Cannot resume with changed training settings: {', '.join(changed)}")
        else:
            write_json(metadata, run)

        handlers = {
            "assets": checkpoints.CallbackHandler(),
            "train_state": ocp.PyTreeCheckpointHandler(),
            "params": ocp.PyTreeCheckpointHandler(),
        }
        options = ocp.CheckpointManagerOptions(
            max_to_keep=1,
            keep_period=keep_period or None,
            create=False,
            cleanup_tmp_directories=True,
            async_options=ocp.AsyncOptions(timeout_secs=7200),
        )
        with ocp.CheckpointManager(output, item_handlers=handlers, options=options) as manager:
            yield manager


def save_checkpoint(manager, state, assets, step, *, event="V32_FULL_CHECKPOINT"):
    from openpi.training import checkpoints

    checkpoints.save_state(manager, state, assets, step)
    manager.wait_until_finished()
    if manager.latest_step() != step:
        raise RuntimeError(f"Checkpoint step {step} was not committed")
    print(event, step, flush=True)


def restore_checkpoint(manager, target, step):
    """Read OpenPI's checkpoint items onto the current process's FSDP shards."""
    from openpi.training import checkpoints

    with at.disable_typechecking():
        train_state, params = checkpoints._split_params(target)
        items = {"train_state": train_state, "params": {"params": params}}
        args = ocp.args.Composite(**{
            name: ocp.args.PyTreeRestore(item=item, restore_args=ocp.checkpoint_utils.construct_restore_args(item))
            for name, item in items.items()
        })
        restored = manager.restore(step, args=args)
    return checkpoints._merge_params(restored["train_state"], restored["params"])


@contextmanager
def stop_after_update():
    requested = None

    def request_stop(signum, _frame):
        nonlocal requested
        requested = signum

    previous = {signum: signal.signal(signum, request_stop) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield lambda: requested
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


@contextmanager
def track_experiment(project_root, output, run, *, project=None, workspace=None, mode=None,
                     run_id=None, require_cloud=False):
    """Keep a stable cloud experiment ID over restarts of the same checkpoint run."""
    identity_file = output / "swanlab.json"
    if identity_file.is_file():
        identity = json.loads(identity_file.read_text())
        if ((project is not None and project != identity["project"])
                or (workspace is not None and workspace != identity["workspace"])
                or (run_id is not None and run_id != identity["id"])):
            raise ValueError("SwanLab project, workspace and run ID must match the existing run")
    elif project is None:
        if require_cloud or run_id is not None:
            raise ValueError("Set --swanlab-project for the SwanLab run")
        yield None
        return
    else:
        identity = dict(project=project, workspace=workspace, mode=mode or "cloud", id=run_id)

    try:
        import swanlab
        from swanlab.data.run import SwanLabRunState
        from swanlab.error import NetworkError
        from requests.exceptions import ConnectionError, Timeout
    except ImportError as exc:
        raise RuntimeError("Install configs/requirements-swanlab.txt to enable SwanLab") from exc

    mode = mode or identity["mode"]
    if (require_cloud or run_id is not None) and mode != "cloud":
        raise ValueError("The training run requires SwanLab cloud mode")
    settings = swanlab.Settings(collect_runtime=False, requirements_collect=False, log_proxy_type="none",
                                disk_io_dir=str(output))
    init = dict(project=identity["project"], workspace=identity["workspace"], experiment_name=output.name,
                config=run, logdir=str(output / "swanlab"), public=False, settings=settings)
    if mode == "cloud":
        api_key = os.environ.get("SWANLAB_API_KEY")
        if not api_key:
            key_path = project_root / "configs/local/swanlab_api_key"
            if not key_path.is_file():
                raise FileNotFoundError("Set SWANLAB_API_KEY or configure the project SwanLab key")
            api_key = key_path.read_text().strip()
        try:
            swanlab.login(api_key=api_key, save=False)
            expected_id = identity["id"]
            if expected_id is None:
                tracker = swanlab.init(mode="cloud", **init)
            else:
                resume = "must" if require_cloud or run_id is not None else "allow"
                tracker = swanlab.init(mode="cloud", id=expected_id, resume=resume, **init)
        except (ConnectionError, NetworkError, Timeout) as exc:
            if require_cloud:
                print("V32_SWANLAB_CLOUD_UNAVAILABLE", type(exc).__name__, flush=True)
                raise
            print("V32_SWANLAB_OFFLINE", type(exc).__name__, flush=True)
            tracker = swanlab.init(mode="offline", **init)
    else:
        tracker = swanlab.init(mode="offline", **init)
    try:
        if require_cloud:
            url = swanlab.get_url() if tracker.mode == "cloud" else None
            if not url or not tracker.id or (identity["id"] is not None and tracker.id != identity["id"]):
                raise RuntimeError("SwanLab did not open the expected cloud experiment")
            print("V32_SWANLAB_READY", json.dumps({"id": tracker.id, "url": url}), flush=True)
        if tracker.mode == "cloud":
            identity["id"] = tracker.id
        write_json(identity_file, identity)
        yield tracker
    except (KeyboardInterrupt, SystemExit):
        tracker.finish(interrupt=True)
        raise
    except Exception as exc:
        tracker.finish(state=SwanLabRunState.CRASHED, error=type(exc).__name__)
        raise
    else:
        tracker.finish()

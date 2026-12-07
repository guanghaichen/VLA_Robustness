"""Check assigned-device occupancy and measure the two largest kernel paths."""

import argparse
import json
import os
import subprocess

import torch
from torch.nn import functional as F


def smi(fields, scope):
    return subprocess.check_output(
        ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
         f"--query-{scope}={fields}", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).strip()


def milliseconds(fn):
    for _ in range(4):
        fn()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(12):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 12


def device_status():
    fields = "name,uuid,driver_version,memory.total,memory.used,utilization.gpu,power.limit,clocks.current.sm,clocks.max.sm,compute_mode"
    print("A100_GPU_STATUS", smi(fields, "gpu"), flush=True)
    own, others = {}, {}
    processes = smi("pid,used_gpu_memory", "compute-apps")
    for row in processes.splitlines():
        pid, _, memory = row.partition(",")
        if pid.strip().isdigit():
            (own if int(pid) == os.getpid() else others)[int(pid)] = int(memory.strip())
    free, total = torch.cuda.mem_get_info()
    print("A100_GPU_MEMORY", json.dumps(dict(own_mib=own, others_mib=others, free_gib=free / 2**30,
                                           total_gib=total / 2**30)), flush=True)
    if os.getpid() not in own:
        raise RuntimeError("NVML could not match the current CUDA process to the allocation")
    return others


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--require-idle", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The diagnostic requires a single allocated A100")
    a = torch.ones(1, device="cuda")
    torch.cuda.synchronize()
    contenders = device_status()
    if args.require_idle and contenders:
        raise SystemExit("A100_GPU_BUSY: pre-existing CUDA context on the allocated device")
    del a
    rows = args.micro_batch * (512 + 200 + 8)
    shape = (rows, 2048, 16384)
    x = torch.randn(rows, shape[1], device="cuda", dtype=torch.bfloat16)
    w = torch.randn(shape[1], shape[2], device="cuda", dtype=torch.bfloat16)
    ms = milliseconds(lambda: x @ w)
    ops = 2 * shape[0] * shape[1] * shape[2]
    print("A100_BF16_LINEAR", json.dumps(dict(shape=shape, ms=ms, tflops=ops / ms / 1e9)), flush=True)
    del x, w
    q = torch.randn(args.micro_batch, 770, 1, 8, 256, device="cuda", dtype=torch.bfloat16).float()
    k = torch.randn(args.micro_batch, 770, 1, 256, device="cuda", dtype=torch.bfloat16).float()
    for tf32 in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        fn = lambda: torch.einsum("btkgh,bskh->bkgts", q, k)
        print("A100_GEMMA_QK", json.dumps(dict(tf32=tf32, ms=milliseconds(fn))), flush=True)
    del q, k

    vision_shape = (2 * args.micro_batch, 16, 256, 72)
    q, k, v = (torch.randn(vision_shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    reference = (((q * q.shape[-1] ** -0.5) @ k.transpose(-1, -2)).softmax(dim=-1) @ v).float()
    for flash, efficient in ((True, False), (False, True)):
        try:
            with torch.backends.cuda.sdp_kernel(enable_math=False, enable_flash=flash,
                                                enable_mem_efficient=efficient):
                fn = lambda: F.scaled_dot_product_attention(q, k, v)
                delta = fn().float() - reference
                print("A100_SIGLIP_SDPA", json.dumps(dict(flash=flash, ms=milliseconds(fn),
                                                        rms_error=delta.square().mean().sqrt().item())), flush=True)
        except RuntimeError as exc:
            print("A100_SIGLIP_SDPA_UNAVAILABLE", flash, str(exc).splitlines()[0], flush=True)


if __name__ == "__main__":
    main()

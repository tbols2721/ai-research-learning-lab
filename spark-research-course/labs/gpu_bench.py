"""Check accuracy, then measure square matrix multiplications on CPU or one GPU."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import statistics
import time

import torch


DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def settings():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--smoke", action="store_true", help="Short run to check the setup")
    parser.add_argument("--out", type=Path, default=Path("runs/gpu"))
    parser.add_argument("--trace", action="store_true", help="Profile final case separately")
    parser.add_argument("--sizes", type=int, nargs="+", help="Square sizes from 16 to 4096")
    parser.add_argument("--dtypes", choices=DTYPES, nargs="+", help="Operand and output types")
    parser.add_argument("--precision", choices=["highest", "high"], default="highest",
                        help="Request a PyTorch float32 matrix multiply precision policy")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2, help="CPU intra-op thread count")
    parser.add_argument("--repeats", type=int, help="Number of timed groups per case")
    parser.add_argument("--inner", type=int, help="Matrix products per timed group")
    args = parser.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("No CUDA device visible. Check the runtime, or select --device cpu.")
    if args.dtypes is None:
        args.dtypes = ["float32"]
        if args.device == "cuda" and torch.cuda.is_bf16_supported():
            args.dtypes.append("bfloat16")
    if args.device == "cuda" and "bfloat16" in args.dtypes and not torch.cuda.is_bf16_supported():
        parser.error("This CUDA runtime does not report bfloat16 support. Use --dtypes float32.")
    if args.sizes is None:
        args.sizes = [256, 1024, 2048] if args.device == "cuda" else [128, 512, 1024]
        if args.smoke:
            args.sizes = [64, 128]
    if not all(16 <= n <= 4096 for n in args.sizes):
        parser.error("Choose sizes in [16, 4096].")
    if args.repeats is None:
        args.repeats = 5 if args.smoke else 25
    if args.inner is None:
        args.inner = 2 if args.smoke else 10
    if args.repeats < 5 or args.inner < 1 or args.threads < 1:
        parser.error("Use at least 5 repeats, 1 product per group and 1 CPU thread.")
    args.warmup = 3 if args.smoke else 10
    return args


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def environment(args):
    data = dict(vars(args), out=str(args.out))
    data.update(python=platform.python_version(), machine=platform.machine(),
                torch_version=str(torch.__version__), torch_cuda_build=torch.version.cuda,
                cpu_threads=torch.get_num_threads(),
                float32_matmul_policy=torch.get_float32_matmul_precision(),
                nvidia_tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
                torch_tf32_override=os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"))
    if args.device == "cuda":
        data.update(gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability())
    return data


def accuracy(a, b, result, name, precision):
    """Check 256 entries spanning the matrix against original FP32 inputs in FP64."""
    indices = torch.linspace(0, a.shape[0] - 1, 16).round().long()
    ref = a[indices, :].double() @ b[:, indices].double()
    i = indices.to(result.device)
    observed = result[i[:, None], i[None, :]].cpu().double()
    delta = observed - ref
    relative = (delta.norm() / ref.norm().clamp_min(1e-12)).item()
    maximum = delta.abs().max().item()
    # Teaching thresholds for these scaled random matrices, not library guarantees.
    tolerance = {"float32": 1e-4 if precision == "highest" else 5e-3,
                 "float16": 5e-3, "bfloat16": 3e-2}[name]
    if not relative <= tolerance:
        raise RuntimeError(f"{name} relative error {relative:.4g} exceeded {tolerance:g}. "
                           "Inspect inputs and precision settings before timing.")
    return {"relative_l2": relative, "max_abs": maximum, "limit": tolerance}


def measure(a, b, c, args):
    """Return wall-clock milliseconds per product, one number for each group."""
    for _ in range(args.warmup):
        torch.mm(a, b, out=c)
    samples = []
    for _ in range(args.repeats):
        synchronize(args.device)
        start = time.perf_counter_ns()
        for _ in range(args.inner):
            torch.mm(a, b, out=c)
        synchronize(args.device)
        elapsed_ns = time.perf_counter_ns() - start
        samples.append(elapsed_ns / (1e6 * args.inner))
    return samples


def trace_case(a, b, c, args, path):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if args.device == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities, record_shapes=True) as profile:
        for _ in range(3):
            torch.mm(a, b, out=c)
        synchronize(args.device)
    profile.export_chrome_trace(str(path))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    args = settings()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision(args.precision)
    directory = args.out / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory.mkdir(parents=True)
    info = environment(args)
    (directory / "environment.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Device {args.device}  |  {info.get('gpu', info['machine'])}  |  PyTorch {torch.__version__}")
    print(f"Results in {directory}")
    print("    n     dtype    p10 ms   median ms   p90 ms    TFLOP/s   relative L2")
    summary, raw = [], []
    for n in args.sizes:
        # Reset per size so changing the sweep order preserves the inputs.
        rng = torch.Generator().manual_seed(args.seed + n)
        left = torch.randn(n, n, generator=rng) / (n ** 0.5)
        right = torch.randn(n, n, generator=rng)
        for name in args.dtypes:
            a = left.to(args.device, DTYPES[name])
            b = right.to(args.device, DTYPES[name])
            c = torch.empty_like(a)
            torch.mm(a, b, out=c)
            errors = accuracy(left, right, c, name, args.precision)
            samples = measure(a, b, c, args)
            median = statistics.median(samples)
            deciles = statistics.quantiles(samples, n=10, method="inclusive")
            p10, p90 = deciles[0], deciles[-1]
            tflops = (2 * n**3) / (median * 1e9)
            case = {"n": n, "dtype": name, "device": args.device, "precision": args.precision}
            summary.append(dict(case, p10_ms=p10, median_ms=median, p90_ms=p90,
                                tflops=tflops, **errors))
            for group, ms in enumerate(samples, start=1):
                raw.append(dict(case, group=group, ms_per_product=ms))
            print(f"{n:5} {name:>9} {p10:9.5f} {median:11.5f} {p90:9.5f} "
                  f"{tflops:10.4f} {errors['relative_l2']:13.3e}")

    write_csv(directory / "summary.csv", summary)
    write_csv(directory / "samples.csv", raw)
    if args.trace:
        print(f"Profiling last case separately at n={n} with {name}")
        trace_case(a, b, c, args, directory / "trace.json")


if __name__ == "__main__":
    main()

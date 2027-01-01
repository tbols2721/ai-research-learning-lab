# Does lower precision help this workload?

**Goal.** Compare a dense matrix product at different sizes and precisions. Report the speed change, numerical error and limits of your evidence. Budget two sessions of 60–90 minutes. Use the kit root as the working directory in a Python environment with PyTorch 2.6 or later.

## Before you read the implementation

1. On paper, multiply `[[1, 2], [3, 4]]` by `[[2, 0], [1, -1]]`. Check one output with a dot product.
2. Write three nested loops in plain Python to compute a matrix product. Add a dimension check. Verify your result against `torch.mm`. The expected rows are `[4, -2]` and `[10, -4]`.
3. For an n by n input, count n multiplications and n − 1 additions per entry. By convention, a benchmark counts about 2n³ floating-point operations per product. Predict the effect of doubling n on the operation count and on the bytes needed to store the two inputs and output.
4. Write a timer with warm-up runs and a preallocated result. For CUDA, call `torch.cuda.synchronize()` just before starting the timer and again before stopping it. Explain why timing Python dispatch alone can hide GPU work.
5. Write down your predictions. Will a smaller data type help more at n = 256 or n = 2048? What measurement would change your mind?

**AI boundary.** Do steps 1–5 yourself. Afterward, ask an assistant to find one source of bias in your timer. Have it propose a test before it edits your code. Keep your original timer for comparison.

## Establish a baseline

Run a short setup check first. The CPU path tests the mechanics. For Spark performance data, request CUDA explicitly and verify the printed device name. The script creates a fresh UTC timestamped folder inside the output directory for each invocation.

```bash
python labs/gpu_bench.py --device cpu --smoke
python labs/gpu_bench.py --device cuda --smoke
python labs/gpu_bench.py --device cuda --out runs/gpu --trace
```

The default CUDA sweep tests 256, 1024 and 2048. It adds BF16 if PyTorch reports support. No models, downloads or administrator privileges are required by this script. Leave other heavy jobs idle if practical. Record competing workloads, software versions and any changes to power settings. Leave system settings unchanged during a comparison.

- `environment.json` records the arguments, device, CPU thread count, PyTorch build, CUDA build and requested precision settings. Record the driver version separately if you are comparing machines.
- `summary.csv` contains the 10th, 50th and 90th percentiles of the group averages, effective TFLOP/s, error and tolerance.
- `samples.csv` contains all group averages in milliseconds per product. Use these to find time trends or unusual delays.
- `trace.json` is optional. It profiles three products from the **last** case after the main timings. Inspect the trace in a local viewer. Look for the CPU call to `aten::mm` and, if GPU tracing is available, its associated device activity. If the profiler is unavailable, omit `--trace`. The CSV files are written before profiling.

## Understand the measurement

The script generates fixed FP32 inputs on the CPU. For every data type, it checks 16 selected rows by 16 selected columns against a CPU FP64 calculation from those original FP32 values. The relative L2 error is the norm of the difference divided by the norm of the reference. This includes input rounding, computation and output rounding. A passing slice cannot establish accuracy on every entry or input. The thresholds are classroom checks for these scaled random inputs.

After validation, the timer excludes input creation, data transfer, allocation and profiling. Each group includes Python dispatch, matrix products that reuse the same buffers, and the final synchronization on CUDA. The default uses 10 warm-ups, then 25 groups of 10 products. Each sample is a **group average**, so its 90th percentile is different from the tail latency of individual requests. Smoke settings use fewer samples and smaller inputs.

For n = 1024 and a hypothetical median of 0.20 ms, the effective rate is approximately 10.74 TFLOP/s. Recalculate it as `2 * 1024**3 / (0.20 * 1e9)`. The factor of one billion converts milliseconds and operations to seconds and trillions of operations.

## Challenge your result

Repeat each condition three times from fresh processes. Reverse the order on alternate runs to expose warm-up and thermal effects. If BF16 is unavailable, compare FP32 at different sizes and document why the precision comparison is missing.

```bash
python labs/gpu_bench.py --device cuda --dtypes float32 bfloat16
python labs/gpu_bench.py --device cuda --dtypes bfloat16 float32
python labs/gpu_bench.py --device cuda --dtypes float32 bfloat16
```

1. Use Python's `csv` module and Matplotlib to plot median time against n. Add vertical intervals from p10 to p90. In a second chart, plot relative L2 error. Label each data type and include units. Recompute one rate manually.
2. For each run and size, divide the FP32 median time by the BF16 median time. A ratio above 1 favors BF16. Report all three ratios and their median. If the direction changes between runs, state the uncertainty.
3. Fix the size and data type. Compare `--inner 1` with `--inner 50`. Explain how frequently waiting for the GPU changes your measurement.
4. In a scratch copy, replace the computed output with zeros before the accuracy check. Verify the script rejects it. Restore the original and explain why a speedup for incorrect output is useless.
5. Optionally compare `--precision highest` with `--precision high` for `--dtypes float32`. These are requests to the backend. A policy alone does not establish which instructions ran.

## Pass criteria

Submit the prediction, hand calculation, timer, environment records, CSVs, two labeled charts and a one-page report. State the fastest numerically acceptable condition for each size. Explain the effect of grouping and one limit of the accuracy check. Give one reason the result could change under a real model workload. Finish with a follow-up test using an actual layer shape from your model. A kernel timing alone cannot establish an improvement in end-to-end token generation.

**Reference after the exercise.** The PyTorch [benchmarking tutorial](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html) and [profiler guide](https://docs.pytorch.org/docs/stable/profiler.html) give additional measurement techniques.

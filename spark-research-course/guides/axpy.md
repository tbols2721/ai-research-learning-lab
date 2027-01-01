# Write and test a CUDA kernel

**Weeks 49–56 · C++17 and CUDA · Two practice sessions**

AXPY combines a scalar and two vectors. Each output is `out[i] = a * x[i] + y[i]`. This exercise keeps the inputs unchanged so you can check each answer. The goal is to identify exactly which memory each thread may read and write.

## 1. Predict the result on paper

For `a = -1.5`, `x = [2, -1, 0.5]` and `y = [0.25, 2, -1]`, calculate all three outputs. Check against `[-2.75, 3.5, -1.75]`.

A thread block contains 256 threads. Blocks and threads both use zero-based indices. For block 1 and thread 0, the element index is `1 * 256 + 0 = 256`. Count the blocks and inactive threads you need for 0, 1, 255, 256 and 257 elements. Explain why the program skips the launch when the input is empty.

## 2. Write the CPU version yourself

Use a new scratch file. Start with a simple loop over two `std::vector<float>` inputs. Calculate a reference answer for each element using double precision. Replace your simple loop with two loops that simulate blocks and threads. Use `i = block * block_size + thread`. Check the boundary before every access.

**AI boundary.** Write both loops and your first tests independently. Then let AI review your index arithmetic. Have it identify the smallest failing length for a proposed bug. Work through that case yourself before accepting any changes.

Run the supplied version from the kit root. It uses the same file for both builds. The `-x c++` option tells g++ how to read the `.cu` file.

```bash
mkdir -p runs
g++ -x c++ -std=c++17 -O2 labs/axpy.cu -o runs/axpy_cpu
./runs/axpy_cpu
```

Expect a serial CPU simulation and nine passing cases, including 0 and 10003. The test fills the output with NaN markers first. Any missing write leaves a detectable marker. The combined absolute and relative tolerance allows small floating-point rounding differences.

## 3. Build for the Spark GPU

Use a shell on your DGX Spark with a CUDA development toolkit, a compatible C++ compiler and a visible GPU. A Python installation with working GPU operations can still lack the CUDA compiler. Check the tools first.

```bash
nvidia-smi
nvcc --version
nvcc --list-gpu-code | grep -w sm_121
```

The GB10 has compute capability 12.1. When the toolkit supports the visible GPU, `-arch=native` selects that GPU at build time. If the compiler lists `sm_121`, you may explicitly replace `-arch=native` with `-arch=sm_121`. If no compatible toolkit is available, complete the CPU experiment and mark the GPU check pending.

```bash
mkdir -p runs
nvcc -std=c++17 -O2 -arch=native labs/axpy.cu -o runs/axpy_gpu
./runs/axpy_gpu
```

Expect the heading **CUDA kernel** and nine passes. If NVIDIA Compute Sanitizer is installed, check for invalid memory accesses.

```bash
compute-sanitizer --tool memcheck --error-exitcode 1 ./runs/axpy_gpu
```

Read the source in this order.

1. Find `reference`. Why convert the operands to double before multiplication?
2. Find the CUDA branch selected by `__CUDACC__`. Identify the three allocations, host-to-device copies, kernel launch, result copy and releases.
3. Find the kernel. Identify the one output element owned by each active thread. Explain why no two threads write to the same address.
4. Compare `cudaGetLastError()` with `cudaDeviceSynchronize()`. The first checks for a launch error. Waiting for completion can reveal failures during execution.
5. Explain why the maximum error can differ slightly between the two programs. A fused multiply-add can round once where separate operations round twice.

## 4. Break one assumption at a time

- In a scratch copy, change only the CPU block count to `n / block_size`. Predict the first failing length, compile the CPU copy and inspect the first missing output. Restore the correct formula.
- Set the block size to 128. Add 127, 128 and 129 to the test set. Check both builds. Keep the bounds check.
- Change the scalar to zero and then to one. State an independent property for each case. For zero, the output should equal y. For one, the output should equal the elementwise sum.

## Pass criteria

Submit both build commands, the compiler versions, test logs and a short explanation of why length 257 uses two blocks and leaves 255 threads inactive. Include the failing CPU example and the correction. If GPU execution is unavailable, clearly identify the results that remain untested. These checks establish correctness on the tested inputs. The program includes setup and transfers, so its total runtime does not measure isolated kernel speed.

[GPU compute capabilities](https://developer.nvidia.com/cuda/gpus) · [NVIDIA CUDA compiler options](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/) · [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)

// Compute out[i] = a * x[i] + y[i]. See guides/axpy.md for build commands.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

using Size = std::size_t;
using Vector = std::vector<float>;
constexpr Size block_size = 256;

// The reference uses the actual float inputs and computes each answer in double.
double reference(float a, float x, float y) {
    return static_cast<double>(a) * static_cast<double>(x) + static_cast<double>(y);
}

#ifdef __CUDACC__
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::cerr << operation << " failed. " << cudaGetErrorString(status) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

__global__ void axpy_kernel(Size n, float a, const float* x, const float* y, float* out) {
    const Size i = static_cast<Size>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a * x[i] + y[i];
    }
}

void compute(float a, const Vector& x, const Vector& y, Vector& out) {
    const Size n = x.size();
    if (n == 0) return;  // No allocation and no zero-block kernel launch.
    const Size bytes = n * sizeof(float);
    float *dx = nullptr, *dy = nullptr, *dout = nullptr;
    check(cudaMalloc(&dx, bytes), "Allocate x");
    check(cudaMalloc(&dy, bytes), "Allocate y");
    check(cudaMalloc(&dout, bytes), "Allocate output");
    check(cudaMemcpy(dx, x.data(), bytes, cudaMemcpyHostToDevice), "Copy x");
    check(cudaMemcpy(dy, y.data(), bytes, cudaMemcpyHostToDevice), "Copy y");
    // Carry the NaN marker to the device to detect any unwritten result.
    check(cudaMemcpy(dout, out.data(), bytes, cudaMemcpyHostToDevice), "Copy markers");

    const unsigned blocks = static_cast<unsigned>(1 + (n - 1) / block_size);
    axpy_kernel<<<blocks, block_size>>>(n, a, dx, dy, dout);
    check(cudaGetLastError(), "Launch kernel");
    check(cudaDeviceSynchronize(), "Execute kernel");
    check(cudaMemcpy(out.data(), dout, bytes, cudaMemcpyDeviceToHost), "Read output");
    check(cudaFree(dout), "Free output");
    check(cudaFree(dy), "Free y");
    check(cudaFree(dx), "Free x");
}
#else
void compute(float a, const Vector& x, const Vector& y, Vector& out) {
    // Simulate block indexing on the CPU. This loop executes serially.
    const Size n = x.size();
    if (n == 0) return;
    const Size blocks = 1 + (n - 1) / block_size;
    for (Size block = 0; block < blocks; ++block) {
        for (Size lane = 0; lane < block_size; ++lane) {
            const Size i = block * block_size + lane;
            if (i < n) {
                out[i] = a * x[i] + y[i];
            }
        }
    }
}
#endif

bool test_case(Size n) {
    constexpr float a = -1.3f;
    Vector x(n), y(n), out(n, std::numeric_limits<float>::quiet_NaN());
    for (Size i = 0; i < n; ++i) {
        // Convert before subtracting to avoid unsigned wraparound.
        x[i] = (static_cast<int>(i % 31) - 15) / 7.0f;
        y[i] = (static_cast<int>(i % 13) - 6) / 11.0f;
    }
    compute(a, x, y, out);
    double max_error = 0.0;
    for (Size i = 0; i < n; ++i) {
        const double expected = reference(a, x[i], y[i]);
        const double error = std::abs(out[i] - expected);
        const double limit = 1e-6 + 1e-6 * std::abs(expected);
        if (!std::isfinite(out[i]) || error > limit) {
            std::cerr << "FAIL n=" << n << " i=" << i << " expected=" << expected
                      << " observed=" << out[i] << " allowed_error=" << limit << '\n';
            return false;
        }
        max_error = std::max(max_error, error);
    }
    std::cout << "PASS n=" << std::setw(5) << n << " max_abs_error=" << max_error << '\n';
    return true;
}

int main() {
#ifdef __CUDACC__
    std::cout << "CUDA kernel\n";
#else
    std::cout << "Serial CPU simulation\n";
#endif
    for (Size n : {0, 1, 255, 256, 257, 511, 512, 513, 10003}) {
        if (!test_case(n)) return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

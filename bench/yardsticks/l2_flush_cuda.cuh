// SPDX-License-Identifier: AGPL-3.0-only
//
// GB10 (SM121a) L2-Flushed CUDA Yardstick Timing Harness (`bench/yardsticks/l2_flush_cuda.cuh`)
//
// NVIDIA GB10 has a 32 MiB L2 cache (~2,188 GB/s) sitting in front of 273 GB/s
// LPDDR5X unified memory. Standalone kernel microbenchmarks that reuse small
// buffers across timed iterations stay L2-resident and over-report speedups
// ("lying yardsticks" / Goodhart's law) that vanish or regress inside a full
// 40-layer model pass.
//
// `FluxYardstickTimer` allocates a 64 MiB (2x GB10 L2) streaming buffer pair and
// executes a device-to-device thrash copy before EVERY timed kernel launch so
// every timed iteration reflects true cold-L2 / DRAM roofline behavior.

#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define FLUX_YARDSTICK_CUDA_CHECK(expr)                                        \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(                                                      \
                stderr,                                                        \
                "[yardstick] CUDA error at %s:%d: %s\n",                       \
                __FILE__,                                                      \
                __LINE__,                                                      \
                cudaGetErrorString(_err));                                     \
            std::exit(2);                                                      \
        }                                                                      \
    } while (0)

struct YardstickStats {
    double median_us;
    double p10_us;
    double p90_us;
    double iqr_us;
    double gbps;
};

class FluxYardstickTimer {
public:
    explicit FluxYardstickTimer(size_t flush_bytes = 64ull * 1024ull * 1024ull)
        : flush_bytes_(flush_bytes), flush_src_(nullptr), flush_dst_(nullptr) {
        if (flush_bytes_ > 0) {
            FLUX_YARDSTICK_CUDA_CHECK(cudaMalloc(&flush_src_, flush_bytes_));
            FLUX_YARDSTICK_CUDA_CHECK(cudaMalloc(&flush_dst_, flush_bytes_));
            FLUX_YARDSTICK_CUDA_CHECK(cudaMemset(flush_src_, 0xA5, flush_bytes_));
            FLUX_YARDSTICK_CUDA_CHECK(cudaMemset(flush_dst_, 0x5A, flush_bytes_));
        }
        FLUX_YARDSTICK_CUDA_CHECK(cudaEventCreate(&ev_start_));
        FLUX_YARDSTICK_CUDA_CHECK(cudaEventCreate(&ev_stop_));
        FLUX_YARDSTICK_CUDA_CHECK(cudaDeviceSynchronize());
    }

    ~FluxYardstickTimer() {
        cudaEventDestroy(ev_start_);
        cudaEventDestroy(ev_stop_);
        if (flush_src_) cudaFree(flush_src_);
        if (flush_dst_) cudaFree(flush_dst_);
    }

    FluxYardstickTimer(const FluxYardstickTimer&) = delete;
    FluxYardstickTimer& operator=(const FluxYardstickTimer&) = delete;

    void flush_l2(cudaStream_t stream = 0) {
        if (flush_bytes_ > 0) {
            FLUX_YARDSTICK_CUDA_CHECK(cudaMemcpyAsync(
                flush_dst_, flush_src_, flush_bytes_, cudaMemcpyDeviceToDevice, stream));
        }
    }

    template <typename LaunchFn>
    YardstickStats measure(
        LaunchFn&& launch_fn,
        double logical_bytes_transferred,
        int warmup_iters = 5,
        int timed_iters = 25,
        bool cold_l2 = true,
        cudaStream_t stream = 0
    ) {
        for (int i = 0; i < warmup_iters; ++i) {
            if (cold_l2) flush_l2(stream);
            launch_fn(stream);
        }
        FLUX_YARDSTICK_CUDA_CHECK(cudaStreamSynchronize(stream));
        FLUX_YARDSTICK_CUDA_CHECK(cudaGetLastError());

        std::vector<double> samples_us;
        samples_us.reserve(static_cast<size_t>(timed_iters));

        for (int i = 0; i < timed_iters; ++i) {
            if (cold_l2) {
                flush_l2(stream);
            }
            FLUX_YARDSTICK_CUDA_CHECK(cudaEventRecord(ev_start_, stream));
            launch_fn(stream);
            FLUX_YARDSTICK_CUDA_CHECK(cudaEventRecord(ev_stop_, stream));
            FLUX_YARDSTICK_CUDA_CHECK(cudaEventSynchronize(ev_stop_));
            float ms = 0.0f;
            FLUX_YARDSTICK_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start_, ev_stop_));
            samples_us.push_back(static_cast<double>(ms) * 1000.0);
        }

        std::sort(samples_us.begin(), samples_us.end());
        const size_t n = samples_us.size();
        const double median = (n % 2 == 1)
            ? samples_us[n / 2]
            : 0.5 * (samples_us[n / 2 - 1] + samples_us[n / 2]);
        const double p10 = samples_us[(n * 10) / 100];
        const double p90 = samples_us[((n - 1) * 90) / 100];
        const double p25 = samples_us[(n * 25) / 100];
        const double p75 = samples_us[((n - 1) * 75) / 100];
        const double gbps = (median > 0.0 && logical_bytes_transferred > 0.0)
            ? (logical_bytes_transferred / (median * 1e-6)) / 1e9
            : 0.0;

        return YardstickStats{median, p10, p90, p75 - p25, gbps};
    }

private:
    size_t flush_bytes_;
    void* flush_src_;
    void* flush_dst_;
    cudaEvent_t ev_start_;
    cudaEvent_t ev_stop_;
};

// Task (c): GPU-side microbenchmarks for the G4 (hardware OPT) evidence pack.
//   mode=roundtrip <n_iters>   GPU (1 thread) posts a lookup request into
//     host-mapped pinned memory; a CPU loop (main thread, busy-spinning)
//     performs a hash-map lookup and posts the reply; GPU spins on the
//     reply. Round-trip time is measured on the CPU side as the interval
//     between "CPU posts reply N" and "CPU observes request N+1", which is
//     exactly one full GPU-write -> PCIe -> CPU-read -> CPU-write -> PCIe ->
//     GPU-read hop. Bounded spin counters avoid an unkillable hang if the
//     handshake assumption (cache-coherent pinned/mapped memory over PCIe,
//     standard for cudaHostAlloc(..., cudaHostAllocMapped)) does not hold.
//   mode=memcpy   host(pinned)->device cudaMemcpyAsync latency/BW sweep over
//     4 KiB / 64 KiB / 2.5 MiB / 40 MiB.
// GPU footprint is tiny: one persistent 1-thread kernel plus a few MB of
// pinned/device buffers; finishes in well under a minute.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <vector>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <random>

#include <cuda_runtime.h>

using Clock = std::chrono::steady_clock;

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

struct Channel {
    volatile uint64_t key_lo;
    volatile uint64_t key_hi;
    volatile uint32_t result;
    volatile int req_flag;   // GPU sets 1 = new request posted; CPU clears to 0 once consumed
    volatile int rsp_flag;   // CPU sets 1 = response posted; GPU clears to 0 once consumed
    volatile int kernel_done;
    volatile int spin_timeout;  // set to 1 by GPU if it gave up waiting (handshake failure)
};

__global__ void roundtrip_kernel(Channel* ch, int n_iters, uint64_t key_base, long long max_spins) {
    for (int i = 0; i < n_iters; ++i) {
        ch->key_lo = key_base + (uint64_t)i;
        ch->key_hi = (key_base + (uint64_t)i) ^ 0xA5A5A5A5A5A5A5A5ULL;
        __threadfence_system();
        ch->req_flag = 1;
        long long spins = 0;
        while (ch->req_flag != 0) {          // wait for CPU to consume the request
            if (++spins > max_spins) { ch->spin_timeout = 1; ch->kernel_done = 1; return; }
        }
        spins = 0;
        while (ch->rsp_flag == 0) {           // wait for CPU's reply
            if (++spins > max_spins) { ch->spin_timeout = 1; ch->kernel_done = 1; return; }
        }
        ch->rsp_flag = 0;
        __threadfence_system();
    }
    __threadfence_system();
    ch->kernel_done = 1;
}

struct Key128 { uint64_t lo, hi; bool operator==(const Key128& o) const { return lo==o.lo && hi==o.hi; } };
struct Key128Hash {
    size_t operator()(const Key128& k) const {
        uint64_t x = k.lo ^ (k.hi + 0x9e3779b97f4a7c15ULL + (k.lo << 6) + (k.lo >> 2));
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
        return (size_t)x;
    }
};
static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static void run_roundtrip(int n_iters) {
    Channel* ch = nullptr;
    CUDA_CHECK(cudaHostAlloc((void**)&ch, sizeof(Channel), cudaHostAllocMapped));
    memset((void*)ch, 0, sizeof(Channel));
    Channel* ch_dev = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&ch_dev, (void*)ch, 0));

    // Directory the CPU consults on every request: 100k entries, same key/hash
    // convention as g4_bench_cpu.cpp's hashmap mode and sw_exact_runtime.cpp.
    const int64_t n_entries = 100000;
    std::mt19937_64 rng(777);
    std::unordered_map<Key128, uint32_t, Key128Hash> table;
    table.reserve(n_entries * 2);
    uint64_t key_base = 0x1000;
    for (int64_t i = 0; i < n_entries; ++i) {
        uint64_t base = key_base + (uint64_t)i;  // matches the GPU's request-generation sequence
        Key128 k{base, base ^ 0xA5A5A5A5A5A5A5A5ULL};
        table.emplace(k, (uint32_t)i);
    }
    // pad table with unrelated random entries so the map isn't trivially 1:1 sequential-only
    for (int64_t i = 0; i < n_entries; ++i) {
        Key128 k{splitmix64(rng()), splitmix64(rng())};
        table.emplace(k, (uint32_t)(0x80000000u | i));
    }

    const long long max_spins = 2000000000LL;  // ~ a few seconds of spinning before giving up
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    roundtrip_kernel<<<1, 1, 0, stream>>>(ch_dev, n_iters, key_base, max_spins);
    CUDA_CHECK(cudaGetLastError());

    std::vector<double> samples;
    samples.reserve(n_iters);
    int64_t hits = 0, misses = 0;
    auto t_prev = Clock::now();
    bool first = true;
    auto t_deadline = Clock::now() + std::chrono::seconds(30);
    while (!ch->kernel_done) {
        if (ch->req_flag == 1) {
            auto t_recv = Clock::now();
            if (!first) samples.push_back(std::chrono::duration<double, std::nano>(t_recv - t_prev).count());
            first = false;
            Key128 k{ch->key_lo, ch->key_hi};
            auto it = table.find(k);
            if (it != table.end()) { ch->result = it->second; ++hits; }
            else { ch->result = 0xFFFFFFFFu; ++misses; }
            ch->req_flag = 0;
            ch->rsp_flag = 1;
            t_prev = Clock::now();
        }
        if (Clock::now() > t_deadline) {
            std::fprintf(stderr, "roundtrip: CPU-side wait deadline exceeded, aborting\n");
            break;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (ch->spin_timeout) {
        std::printf("roundtrip,FAILED_TIMEOUT,%d,0,0,0,0,0\n", n_iters);
        std::fprintf(stderr, "GPU kernel hit its spin timeout -- handshake did not complete; do not trust roundtrip numbers.\n");
    } else {
        std::sort(samples.begin(), samples.end());
        size_t n = samples.size();
        double sum = 0; for (double v : samples) sum += v;
        auto pick = [&](double f){ size_t idx = std::min(n-1, (size_t)(f*(n-1)+0.5)); return samples[idx]; };
        double mean = n ? sum / n : 0.0;
        double p50 = n ? pick(0.50) : 0.0;
        double p99 = n ? pick(0.99) : 0.0;
        std::printf("roundtrip,OK,%d,%zu,%.1f,%.1f,%.1f,%lld,%lld\n", n_iters, n, mean, p50, p99, (long long)hits, (long long)misses);
    }
    cudaFreeHost((void*)ch);
    cudaStreamDestroy(stream);
}

static void run_memcpy() {
    const size_t sizes[] = { 4ull*1024, 64ull*1024, size_t(2.5*1024*1024), 40ull*1024*1024 };
    const char* labels[] = { "4KB", "64KB", "2.5MB", "40MB" };
    void* h_pinned;
    CUDA_CHECK(cudaHostAlloc(&h_pinned, sizes[3], cudaHostAllocDefault));
    memset(h_pinned, 0xAB, sizes[3]);
    void* d_buf;
    CUDA_CHECK(cudaMalloc(&d_buf, sizes[3]));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    for (int s = 0; s < 4; ++s) {
        size_t sz = sizes[s];
        const int warmup = 5, reps = (sz < 1024*1024) ? 200 : 30;
        for (int i = 0; i < warmup; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(d_buf, h_pinned, sz, cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<double> launch_ns, total_ns;
        for (int i = 0; i < reps; ++i) {
            auto t0 = Clock::now();
            CUDA_CHECK(cudaMemcpyAsync(d_buf, h_pinned, sz, cudaMemcpyHostToDevice, stream));
            auto t1 = Clock::now();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            auto t2 = Clock::now();
            launch_ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
            total_ns.push_back(std::chrono::duration<double, std::nano>(t2 - t0).count());
        }
        std::sort(total_ns.begin(), total_ns.end());
        std::sort(launch_ns.begin(), launch_ns.end());
        double sum_total = 0; for (double v : total_ns) sum_total += v;
        double sum_launch = 0; for (double v : launch_ns) sum_launch += v;
        double mean_total = sum_total / reps;
        double mean_launch = sum_launch / reps;
        double p50_total = total_ns[reps/2];
        double p99_total = total_ns[std::min(reps-1, (int)(0.99*(reps-1)))];
        double gbps = (double)sz / (mean_total / 1.0e9) / 1.0e9;
        std::printf("memcpy_h2d,%s,%zu,%d,%.1f,%.1f,%.1f,%.1f,%.3f\n",
                    labels[s], sz, reps, mean_launch, mean_total, p50_total, p99_total, gbps);
    }
    cudaFreeHost(h_pinned);
    cudaFree(d_buf);
    cudaStreamDestroy(stream);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s roundtrip <n_iters> | memcpy\n", argv[0]); return 1; }
    std::string mode = argv[1];
    if (mode == "roundtrip") {
        int n = argc > 2 ? std::atoi(argv[2]) : 10000;
        run_roundtrip(n);
    } else if (mode == "memcpy") {
        run_memcpy();
    } else {
        std::fprintf(stderr, "unknown mode\n");
        return 1;
    }
    return 0;
}

// g4_gpu_bench_v1.cu
//
// NOTE (provenance): byte-for-byte restore of the CUDA program that actually
// produced raw/gpu_visibility.txt, raw/gpu_bandwidth.csv and
// raw/gpu_host_roundtrip.txt in this session (built with:
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -gencode arch=compute_90,code=sm_90 \
//       g4_gpu_bench_v1.cu -o g4_gpu_bench_v1
// then `./g4_gpu_bench_v1 visibility`, `./g4_gpu_bench_v1 bandwidth`,
// `timeout 90 ./g4_gpu_bench_v1 roundtrip 20000`).
//
// g4_gpu_bench.cu is a later implementation with different modes and CSV
// columns. This version is kept because some recorded outputs came from it.
//
// Task (a) GPU visibility audit + task (c) GPU microbenchmarks.
//
// Subcommands: visibility | roundtrip <iters> | bandwidth

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                                \
    do {                                                                                \
        cudaError_t _e = (call);                                                        \
        if (_e != cudaSuccess) {                                                        \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__,  \
                    cudaGetErrorString(_e));                                            \
            exit(1);                                                                    \
        }                                                                                \
    } while (0)

using Clock = std::chrono::steady_clock;

static double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    long long idx = std::min<long long>((long long)v.size() - 1,
                                         std::max<long long>(0, (long long)llround(p * (v.size() - 1))));
    return v[idx];
}

// ---------------------------------------------------------------------
// visibility
// ---------------------------------------------------------------------
static int cmd_visibility() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    printf("device_name,%s\n", prop.name);
    printf("device_id,%d\n", device);

    const size_t size = 4096; // one KV-token page, arbitrary for this test
    void *ptr = nullptr;
    CUDA_CHECK(cudaMallocManaged(&ptr, size));
    uint64_t ptr_before = (uint64_t)ptr;
    printf("managed_ptr_virtual_hex,0x%lx\n", (unsigned long)ptr_before);

    memset(ptr, 0x42, size); // host touches it directly (managed memory is host+device visible)

    // CUDA 13 changed cudaMemPrefetchAsync's 3rd arg from a plain device int
    // to a struct cudaMemLocation (adds host-NUMA-node targeting).
    cudaMemLocation gpu_loc;
    gpu_loc.type = cudaMemLocationTypeDevice;
    gpu_loc.id = device;
    CUDA_CHECK(cudaMemPrefetchAsync(ptr, size, gpu_loc, 0, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    int loc_after_gpu_prefetch = -99;
    CUDA_CHECK(cudaMemRangeGetAttribute(&loc_after_gpu_prefetch, sizeof(loc_after_gpu_prefetch),
                                        cudaMemRangeAttributeLastPrefetchLocation, ptr, size));
    printf("last_prefetch_location_after_gpu_prefetch,%d\n", loc_after_gpu_prefetch);

    cudaPointerAttributes attr_gpu;
    CUDA_CHECK(cudaPointerGetAttributes(&attr_gpu, ptr));
    printf("pointer_attributes_after_gpu_prefetch,type=%d,device=%d,devicePointer=0x%lx,hostPointer=0x%lx\n",
           (int)attr_gpu.type, attr_gpu.device, (unsigned long)attr_gpu.devicePointer,
           (unsigned long)attr_gpu.hostPointer);

    cudaMemLocation cpu_loc;
    cpu_loc.type = cudaMemLocationTypeHost;
    cpu_loc.id = 0;
    CUDA_CHECK(cudaMemPrefetchAsync(ptr, size, cpu_loc, 0, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    int loc_after_cpu_prefetch = -99;
    CUDA_CHECK(cudaMemRangeGetAttribute(&loc_after_cpu_prefetch, sizeof(loc_after_cpu_prefetch),
                                        cudaMemRangeAttributeLastPrefetchLocation, ptr, size));
    printf("last_prefetch_location_after_cpu_prefetch,%d (cudaCpuDeviceId=%d)\n", loc_after_cpu_prefetch,
           cudaCpuDeviceId);

    cudaPointerAttributes attr_cpu;
    CUDA_CHECK(cudaPointerGetAttributes(&attr_cpu, ptr));
    printf("pointer_attributes_after_cpu_prefetch,type=%d,device=%d,devicePointer=0x%lx,hostPointer=0x%lx\n",
           (int)attr_cpu.type, attr_cpu.device, (unsigned long)attr_cpu.devicePointer,
           (unsigned long)attr_cpu.hostPointer);

    uint64_t ptr_after = (uint64_t)ptr;
    printf("managed_ptr_virtual_unchanged,%d\n", ptr_before == ptr_after ? 1 : 0);
    printf("managed_ptr_virtual_hex_after,0x%lx\n", (unsigned long)ptr_after);

    // Plain device allocation for contrast: still just a virtual handle.
    void *dptr = nullptr;
    CUDA_CHECK(cudaMalloc(&dptr, size));
    cudaPointerAttributes attr_dev;
    CUDA_CHECK(cudaPointerGetAttributes(&attr_dev, dptr));
    printf("plain_cudaMalloc_pointer_attributes,type=%d,device=%d,devicePointer=0x%lx,hostPointer=0x%lx\n",
           (int)attr_dev.type, attr_dev.device, (unsigned long)attr_dev.devicePointer,
           (unsigned long)attr_dev.hostPointer);

    printf("note,no field above is a physical/DRAM address; devicePointer/hostPointer are process-virtual handles valid only for CUDA API calls in this process\n");
    printf("note,physical GPU memory pages are named only by kernel-mode driver structures (e.g. nvidia_p2p_get_pages() for RDMA/GPUDirect, exported by nvidia-p2p.ko, callable only from another kernel module, never from user space)\n");

    CUDA_CHECK(cudaFree(dptr));
    CUDA_CHECK(cudaFree(ptr));
    return 0;
}

// ---------------------------------------------------------------------
// roundtrip: GPU-initiated lookup through a host CPU thread
// ---------------------------------------------------------------------
struct Mailbox {
    volatile uint32_t req_ready;
    volatile uint32_t reply_ready;
    volatile uint64_t req_key;
    volatile uint64_t reply_val;
};

__global__ void gpu_roundtrip_kernel(Mailbox *mb, const uint64_t *keys, int n, int *timeout_flag) {
    for (int i = 0; i < n; ++i) {
        mb->req_key = keys[i];
        __threadfence_system();
        mb->req_ready = 1;
        __threadfence_system();
        long long spins = 0;
        while (mb->reply_ready == 0) {
            ++spins;
            if (spins > 2000000000LL) { *timeout_flag = 1; return; }
        }
        __threadfence_system();
        volatile uint64_t v = mb->reply_val;
        (void)v;
        mb->reply_ready = 0;
        __threadfence_system();
    }
}

static int cmd_roundtrip(int n) {
    Mailbox *mb = nullptr;
    CUDA_CHECK(cudaHostAlloc((void **)&mb, sizeof(Mailbox), cudaHostAllocMapped));
    mb->req_ready = 0;
    mb->reply_ready = 0;
    mb->req_key = 0;
    mb->reply_val = 0;
    Mailbox *mb_dev = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer((void **)&mb_dev, mb, 0));

    int *timeout_flag_host = nullptr;
    CUDA_CHECK(cudaHostAlloc((void **)&timeout_flag_host, sizeof(int), cudaHostAllocMapped));
    *timeout_flag_host = 0;
    int *timeout_flag_dev = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer((void **)&timeout_flag_dev, timeout_flag_host, 0));

    // Build n request keys and an identical host-side lookup table so every
    // request is guaranteed a hit.
    std::mt19937_64 rng(1234);
    std::vector<uint64_t> keys(n);
    std::unordered_map<uint64_t, uint64_t> table;
    table.reserve(n * 2);
    for (int i = 0; i < n; ++i) {
        uint64_t k = rng();
        keys[i] = k;
        table[k] = k ^ 0x9e3779b97f4a7c15ULL;
    }
    uint64_t *keys_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&keys_dev, n * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(keys_dev, keys.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    gpu_roundtrip_kernel<<<1, 1, 0, stream>>>(mb_dev, keys_dev, n, timeout_flag_dev);

    std::vector<double> rtt_us;
    rtt_us.reserve(n);
    uint64_t checksum = 0;
    auto t_prev = Clock::now();
    const int warmup = std::min(1000, n / 10);
    auto deadline = Clock::now() + std::chrono::seconds(60);
    for (int i = 0; i < n; ++i) {
        while (mb->req_ready == 0) {
            if (Clock::now() > deadline) {
                fprintf(stderr, "TIMEOUT waiting for GPU request at iter %d\n", i);
                CUDA_CHECK(cudaStreamDestroy(stream));
                return 1;
            }
        }
        auto t_now = Clock::now();
        uint64_t key = mb->req_key;
        auto it = table.find(key);
        uint64_t val = (it != table.end()) ? it->second : 0xFFFFFFFFFFFFFFFFULL;
        checksum ^= val;
        mb->reply_val = val;
        mb->req_ready = 0;
        __sync_synchronize();
        mb->reply_ready = 1;
        if (i >= warmup) {
            double us = std::chrono::duration<double, std::micro>(t_now - t_prev).count();
            rtt_us.push_back(us);
        }
        t_prev = t_now;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));

    if (*timeout_flag_host) {
        fprintf(stderr, "GPU-side spin timeout triggered\n");
        return 1;
    }

    double sum = 0;
    for (double v : rtt_us) sum += v;
    double mean = sum / rtt_us.size();
    printf("bench,gpu_host_roundtrip_mailbox\n");
    printf("iterations,%zu\n", rtt_us.size());
    printf("mean_us,%.4f\n", mean);
    printf("p50_us,%.4f\n", pct(rtt_us, 0.50));
    printf("p99_us,%.4f\n", pct(rtt_us, 0.99));
    printf("min_us,%.4f\n", pct(rtt_us, 0.0));
    printf("max_us,%.4f\n", pct(rtt_us, 1.0));
    printf("checksum,%llu\n", (unsigned long long)checksum);

    CUDA_CHECK(cudaFree(keys_dev));
    CUDA_CHECK(cudaFreeHost(timeout_flag_host));
    CUDA_CHECK(cudaFreeHost(mb));
    return 0;
}

// ---------------------------------------------------------------------
// bandwidth: host-initiated cudaMemcpyAsync pinned->device
// ---------------------------------------------------------------------
static void bench_one_size(size_t bytes, int iters, const char *label) {
    void *h = nullptr, *d = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h, bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&d, bytes));
    memset(h, 0x7a, bytes);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    for (int i = 0; i < 5; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::vector<double> us(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        CUDA_CHECK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t1 = Clock::now();
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    double sum = 0;
    for (double v : us) sum += v;
    double mean_us = sum / iters;
    double p50 = pct(us, 0.50), p99 = pct(us, 0.99);
    double gbps_mean = (bytes / 1.0e9) / (mean_us / 1.0e6);
    double gbps_p50 = (bytes / 1.0e9) / (p50 / 1.0e6);
    printf("%s,%zu,%d,%.4f,%.4f,%.4f,%.4f,%.4f\n", label, bytes, iters, mean_us, p50, p99, gbps_mean, gbps_p50);

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFreeHost(h));
    CUDA_CHECK(cudaFree(d));
}

static int cmd_bandwidth() {
    printf("label,bytes,iters,mean_us,p50_us,p99_us,gbps_mean,gbps_p50\n");
    bench_one_size(4096, 3000, "kv_token_per_layer_4KiB");
    bench_one_size(65536, 2000, "kv_page16tok_per_layer_64KiB");
    bench_one_size(2621440, 500, "kv_page16tok_40layers_2p5MiB");
    bench_one_size(41943040, 100, "kv_chunk256tok_40layers_40MiB");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <visibility|roundtrip|bandwidth> [args]\n", argv[0]);
        return 2;
    }
    std::string mode = argv[1];
    if (mode == "visibility") return cmd_visibility();
    if (mode == "roundtrip") return cmd_roundtrip(argc > 2 ? atoi(argv[2]) : 20000);
    if (mode == "bandwidth") return cmd_bandwidth();
    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}

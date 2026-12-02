#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

namespace {

__device__ __forceinline__ unsigned long long crc64_update_byte(
    unsigned long long crc,
    unsigned char byte) {
    constexpr unsigned long long poly = 0x42f0e1eba9ea3693ULL;
    crc ^= static_cast<unsigned long long>(byte) << 56;
    #pragma unroll
    for (int bit = 0; bit < 8; ++bit) {
        const bool carry = (crc & 0x8000000000000000ULL) != 0;
        crc <<= 1;
        if (carry) {
            crc ^= poly;
        }
    }
    return crc;
}

__global__ void crc64_digest_kernel(
    const unsigned char* __restrict__ input,
    int64_t* __restrict__ output,
    int64_t segments,
    int64_t segment_bytes) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= segments) {
        return;
    }
    const unsigned char* ptr = input + idx * segment_bytes;
    unsigned long long crc = 0xffffffffffffffffULL;
    for (int64_t i = 0; i < segment_bytes; ++i) {
        crc = crc64_update_byte(crc, ptr[i]);
    }
    output[idx] = static_cast<int64_t>(crc ^ 0xffffffffffffffffULL);
}

}  // namespace

torch::Tensor cuda_crc64_digest(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(input.scalar_type() == torch::kUInt8, "input must be uint8");
    TORCH_CHECK(input.dim() == 2, "input must be [segments, bytes]");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");

    const int64_t segments = input.size(0);
    const int64_t segment_bytes = input.size(1);
    auto output = torch::empty({segments}, input.options().dtype(torch::kInt64));

    constexpr int threads = 128;
    const int blocks = static_cast<int>((segments + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    crc64_digest_kernel<<<blocks, threads, 0, stream>>>(
        input.data_ptr<unsigned char>(),
        output.data_ptr<int64_t>(),
        segments,
        segment_bytes);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

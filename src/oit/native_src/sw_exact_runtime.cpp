#include <torch/extension.h>

#include <chrono>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime_api.h>

namespace py = pybind11;

torch::Tensor cuda_crc64_digest(torch::Tensor input);

namespace {

struct ObjectKey {
    uint64_t lo;
    uint64_t hi;

    bool operator==(const ObjectKey& other) const {
        return lo == other.lo && hi == other.hi;
    }
};

struct ObjectKeyHash {
    std::size_t operator()(const ObjectKey& key) const {
        uint64_t x = key.lo ^ (key.hi + 0x9e3779b97f4a7c15ULL + (key.lo << 6) + (key.lo >> 2));
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<std::size_t>(x);
    }
};

struct Placement {
    uint32_t tier;
    uint64_t base;
    uint32_t bytes;
};

uint64_t splitmix64(uint64_t x) {
    x = (x + 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

uint64_t pick_obj(const std::string& pattern, uint64_t working_set, uint64_t i) {
    if (pattern == "trace3") {
        return i % 3;
    }
    const uint64_t r = splitmix64(i * 0xd6e8feb86659fd93ULL);
    if (pattern == "hot80") {
        const uint64_t hot = std::min<uint64_t>(std::max<uint64_t>(1, working_set / 64), 512);
        if (r % 100 < 80) {
            return (r >> 8) % hot;
        }
        return hot + ((r >> 17) % std::max<uint64_t>(1, working_set - hot));
    }
    return r % working_set;
}

}  // namespace

class ExactRuntimeState {
public:
    explicit ExactRuntimeState(int64_t lid_capacity) : lid_map_(static_cast<size_t>(lid_capacity), UINT32_MAX) {
        TORCH_CHECK(lid_capacity > 0, "lid_capacity must be positive");
        directory_.reserve(8192);
        placement_table_.reserve(8192);
    }

    py::tuple process_one(
        int64_t key_lo,
        int64_t key_hi,
        int64_t object_id,
        bool logical_handle,
        bool placement) {
        const ObjectKey key{
            static_cast<uint64_t>(key_lo),
            static_cast<uint64_t>(key_hi),
        };
        const auto it = directory_.find(key);
        const bool hit = it != directory_.end();
        uint32_t slot = 0;
        if (hit) {
            slot = it->second;
        } else {
            slot = next_slot_++;
            directory_.emplace(key, slot);
            if (placement) {
                placement_table_.push_back(Placement{
                    static_cast<uint32_t>(slot & 3U),
                    0x100000000ULL + static_cast<uint64_t>(slot) * 4096ULL,
                    4096U,
                });
            }
        }
        if (logical_handle) {
            const size_t idx = static_cast<size_t>(
                static_cast<uint64_t>(object_id) % static_cast<uint64_t>(lid_map_.size()));
            lid_map_[idx] = slot;
        }
        return py::make_tuple(hit, slot, static_cast<int64_t>(directory_.size()));
    }

    py::dict process(torch::Tensor key_lo, torch::Tensor key_hi, torch::Tensor object_id, bool logical_handle, bool placement) {
        TORCH_CHECK(key_lo.device().is_cpu(), "key_lo must be CPU");
        TORCH_CHECK(key_hi.device().is_cpu(), "key_hi must be CPU");
        TORCH_CHECK(object_id.device().is_cpu(), "object_id must be CPU");
        TORCH_CHECK(key_lo.scalar_type() == torch::kInt64, "key_lo must be int64");
        TORCH_CHECK(key_hi.scalar_type() == torch::kInt64, "key_hi must be int64");
        TORCH_CHECK(object_id.scalar_type() == torch::kInt64, "object_id must be int64");
        TORCH_CHECK(key_lo.numel() == key_hi.numel(), "key tensors must have same length");
        TORCH_CHECK(key_lo.numel() == object_id.numel(), "object_id must have same length");
        key_lo = key_lo.contiguous();
        key_hi = key_hi.contiguous();
        object_id = object_id.contiguous();

        const auto* lo_ptr = key_lo.data_ptr<int64_t>();
        const auto* hi_ptr = key_hi.data_ptr<int64_t>();
        const auto* obj_ptr = object_id.data_ptr<int64_t>();
        const int64_t n = key_lo.numel();
        int64_t hits = 0;
        int64_t misses = 0;
        uint64_t checksum = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int64_t i = 0; i < n; ++i) {
            const ObjectKey key{static_cast<uint64_t>(lo_ptr[i]), static_cast<uint64_t>(hi_ptr[i])};
            auto it = directory_.find(key);
            uint32_t slot = 0;
            if (it == directory_.end()) {
                slot = next_slot_++;
                directory_.emplace(key, slot);
                ++misses;
                if (placement) {
                    placement_table_.push_back(Placement{
                        static_cast<uint32_t>(slot & 3U),
                        0x100000000ULL + static_cast<uint64_t>(slot) * 4096ULL,
                        4096U,
                    });
                }
            } else {
                slot = it->second;
                ++hits;
            }
            checksum ^= slot;
            if (logical_handle) {
                const uint64_t obj = static_cast<uint64_t>(obj_ptr[i]);
                const size_t idx = static_cast<size_t>(obj % static_cast<uint64_t>(lid_map_.size()));
                lid_map_[idx] = slot;
                checksum ^= static_cast<uint64_t>(lid_map_[idx]) << 17;
            }
            if (placement && slot < placement_table_.size()) {
                checksum ^= placement_table_[slot].base;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_ns = static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

        py::dict out;
        out["ops"] = n;
        out["hits"] = hits;
        out["misses"] = misses;
        out["unique_entries"] = static_cast<int64_t>(directory_.size());
        out["elapsed_ns"] = elapsed_ns;
        out["ns_per_op"] = n == 0 ? 0.0 : elapsed_ns / static_cast<double>(n);
        out["checksum"] = checksum;
        return out;
    }

    bool erase(int64_t key_lo, int64_t key_hi) {
        const ObjectKey key{
            static_cast<uint64_t>(key_lo),
            static_cast<uint64_t>(key_hi),
        };
        return directory_.erase(key) > 0;
    }

    int64_t size() const {
        return static_cast<int64_t>(directory_.size());
    }

private:
    std::unordered_map<ObjectKey, uint32_t, ObjectKeyHash> directory_;
    std::vector<uint32_t> lid_map_;
    std::vector<Placement> placement_table_;
    // Monotonically increasing; used for new slot ids instead of
    // directory_.size() so an erase()d slot id is never reissued. Identical
    // behavior to before when erase() is never called (it then always equals
    // directory_.size() at every insert, since neither ever decreases).
    uint32_t next_slot_ = 0;
};

py::dict bench_cpu_exact_runtime(
    int64_t ops,
    int64_t working_set,
    const std::string& pattern,
    bool logical_handle,
    bool placement) {
    TORCH_CHECK(ops > 0, "ops must be positive");
    TORCH_CHECK(working_set > 0, "working_set must be positive");

    std::unordered_map<ObjectKey, uint32_t, ObjectKeyHash> directory;
    directory.reserve(static_cast<size_t>(std::min<int64_t>(working_set * 2, 1 << 22)));
    std::vector<uint32_t> lid_map(static_cast<size_t>(working_set), UINT32_MAX);
    std::vector<Placement> placement_table;
    placement_table.reserve(static_cast<size_t>(std::min<int64_t>(working_set, 1 << 22)));

    uint64_t checksum = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < ops; ++i) {
        const uint64_t obj = pick_obj(pattern, static_cast<uint64_t>(working_set), static_cast<uint64_t>(i));
        const ObjectKey key{splitmix64(obj), splitmix64(obj ^ 0xa5a5a5a5ULL)};

        auto it = directory.find(key);
        uint32_t slot = 0;
        if (it == directory.end()) {
            slot = static_cast<uint32_t>(directory.size());
            directory.emplace(key, slot);
            if (placement) {
                placement_table.push_back(Placement{
                    static_cast<uint32_t>(slot & 3U),
                    0x100000000ULL + static_cast<uint64_t>(slot) * 4096ULL,
                    4096U,
                });
            }
        } else {
            slot = it->second;
        }

        checksum ^= slot;
        if (logical_handle) {
            lid_map[static_cast<size_t>(obj)] = slot;
            checksum ^= static_cast<uint64_t>(lid_map[static_cast<size_t>(obj)]) << 17;
        }
        if (placement && slot < placement_table.size()) {
            checksum ^= placement_table[slot].base;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

    py::dict out;
    out["ops"] = ops;
    out["working_set"] = working_set;
    out["pattern"] = pattern;
    out["logical_handle"] = logical_handle;
    out["placement"] = placement;
    out["unique_entries"] = static_cast<int64_t>(directory.size());
    out["ns_per_op"] = elapsed_ns / static_cast<double>(ops);
    out["estimated_cycles_per_op_2p4ghz"] = elapsed_ns / static_cast<double>(ops) * 2.4;
    out["checksum"] = checksum;
    return out;
}

py::dict bench_cuda_crc64_digest(int64_t segments, int64_t segment_bytes, int64_t repeats) {
    TORCH_CHECK(segments > 0, "segments must be positive");
    TORCH_CHECK(segment_bytes > 0, "segment_bytes must be positive");
    TORCH_CHECK(repeats > 0, "repeats must be positive");

    auto options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8);
    auto input = torch::randint(0, 256, {segments, segment_bytes}, options);

    torch::Tensor digest;
    for (int i = 0; i < 5; ++i) {
        digest = cuda_crc64_digest(input);
    }
    cudaDeviceSynchronize();

    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < repeats; ++i) {
        digest = cuda_crc64_digest(input);
    }
    cudaDeviceSynchronize();
    const auto t1 = std::chrono::steady_clock::now();

    const double elapsed_ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    const double total_segments = static_cast<double>(segments) * static_cast<double>(repeats);
    const double total_bytes = total_segments * static_cast<double>(segment_bytes);
    const auto digest_cpu = digest.cpu();

    py::dict out;
    out["segments"] = segments;
    out["segment_bytes"] = segment_bytes;
    out["repeats"] = repeats;
    out["ns_per_segment"] = elapsed_ns / total_segments;
    out["effective_gib_per_s"] = total_bytes / (elapsed_ns / 1.0e9) / (1024.0 * 1024.0 * 1024.0);
    out["checksum"] = static_cast<uint64_t>(digest_cpu.data_ptr<int64_t>()[0]);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<ExactRuntimeState>(m, "ExactRuntimeState")
        .def(py::init<int64_t>())
        .def("process_one", &ExactRuntimeState::process_one,
             "Process one exact-object key without tensor construction")
        .def("process", &ExactRuntimeState::process,
             "Process exact-object keys through a stateful software object directory")
        .def("erase", &ExactRuntimeState::erase,
             "Erase one exact-object key; returns true if it was present")
        .def("size", &ExactRuntimeState::size,
             "Number of live entries in the object directory");
    m.def("cuda_crc64_digest", &cuda_crc64_digest,
          "Compute CUDA CRC64 digest over [segments, bytes] uint8 tensor");
    m.def("bench_cpu_exact_runtime", &bench_cpu_exact_runtime,
          "Benchmark native exact-object metadata runtime");
    m.def("bench_cuda_crc64_digest", &bench_cuda_crc64_digest,
          "Benchmark CUDA CRC64 digest pass over segment bytes");
}

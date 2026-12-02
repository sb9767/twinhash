// Task (c): CPU-side microbenchmarks for the G4 (hardware OPT) evidence pack.
//   mode=hashmap  <n_entries> <n_lookups>   native C++ hash-map lookup, 16B keys
//   mode=syscall  <n_iters>                 raw syscall (getppid) round trip
//   mode=eventfd  <n_iters>                 eventfd write+read round trip
//   mode=ioctl    <n_iters>                 ioctl(FIONREAD) on an eventfd
// Each mode prints one CSV line to stdout:
//   mode,param,iters,mean_ns,p50_ns,p99_ns
// Key/hash types mirror src/oit/native_src/sw_exact_runtime.cpp's ObjectKey /
// ObjectKeyHash (splitmix-style 128-bit key, folded to a 64-bit hash) so the
// lookup cost is directly comparable to the native directory call used
// elsewhere in this repo.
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

#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;

struct Key128 {
    uint64_t lo, hi;
    bool operator==(const Key128& o) const { return lo == o.lo && hi == o.hi; }
};
struct Key128Hash {
    size_t operator()(const Key128& k) const {
        uint64_t x = k.lo ^ (k.hi + 0x9e3779b97f4a7c15ULL + (k.lo << 6) + (k.lo >> 2));
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }
};

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Stats {
    double mean_ns, p50_ns, p99_ns;
};

static Stats summarize(std::vector<double>& samples_ns) {
    std::sort(samples_ns.begin(), samples_ns.end());
    double sum = 0.0;
    for (double v : samples_ns) sum += v;
    size_t n = samples_ns.size();
    auto pick = [&](double frac) {
        size_t idx = std::min(n - 1, static_cast<size_t>(frac * (n - 1) + 0.5));
        return samples_ns[idx];
    };
    return Stats{sum / static_cast<double>(n), pick(0.50), pick(0.99)};
}

static void emit(const char* mode, long param, size_t iters, const Stats& s) {
    std::printf("%s,%ld,%zu,%.3f,%.3f,%.3f\n", mode, param, iters, s.mean_ns, s.p50_ns, s.p99_ns);
}

// ---- hashmap ----
static void bench_hashmap(int64_t n_entries, int64_t n_lookups) {
    std::mt19937_64 rng(12345);
    std::unordered_map<Key128, uint32_t, Key128Hash> table;
    table.reserve(static_cast<size_t>(n_entries * 2));
    std::vector<Key128> keys;
    keys.reserve(static_cast<size_t>(n_entries));
    for (int64_t i = 0; i < n_entries; ++i) {
        uint64_t base = static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL + rng();
        Key128 k{splitmix64(base), splitmix64(base ^ 0xa5a5a5a5a5a5a5a5ULL)};
        table.emplace(k, static_cast<uint32_t>(i));
        keys.push_back(k);
    }
    std::uniform_int_distribution<int64_t> pick(0, n_entries - 1);

    const int batch = 200;
    int64_t n_batches = n_lookups / batch;
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(n_batches));
    volatile uint64_t sink = 0;
    // warmup
    for (int64_t i = 0; i < 10000 && i < n_lookups; ++i) {
        auto it = table.find(keys[pick(rng)]);
        sink ^= it->second;
    }
    for (int64_t b = 0; b < n_batches; ++b) {
        auto t0 = Clock::now();
        for (int j = 0; j < batch; ++j) {
            auto it = table.find(keys[pick(rng)]);
            sink ^= it->second;
        }
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / batch;
        samples.push_back(ns);
    }
    Stats s = summarize(samples);
    emit("hashmap", static_cast<long>(n_entries), static_cast<size_t>(n_lookups), s);
    if (sink == 0xdeadbeefULL) std::fprintf(stderr, "unreachable\n");  // keep sink live
}

// ---- raw syscall (getppid) ----
static void bench_syscall(int64_t n_iters) {
    const int batch = 50;
    int64_t n_batches = n_iters / batch;
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(n_batches));
    for (int64_t i = 0; i < 1000; ++i) syscall(SYS_getppid);  // warmup
    for (int64_t b = 0; b < n_batches; ++b) {
        auto t0 = Clock::now();
        for (int j = 0; j < batch; ++j) syscall(SYS_getppid);
        auto t1 = Clock::now();
        samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / batch);
    }
    Stats s = summarize(samples);
    emit("syscall_getppid", 0, static_cast<size_t>(n_iters), s);
}

// ---- eventfd write+read round trip ----
static void bench_eventfd(int64_t n_iters) {
    int fd = eventfd(0, EFD_NONBLOCK);
    if (fd < 0) { std::perror("eventfd"); std::exit(1); }
    const int batch = 50;
    int64_t n_batches = n_iters / batch;
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(n_batches));
    uint64_t one = 1, val;
    for (int64_t i = 0; i < 1000; ++i) { (void)!write(fd, &one, 8); (void)!read(fd, &val, 8); }  // warmup
    for (int64_t b = 0; b < n_batches; ++b) {
        auto t0 = Clock::now();
        for (int j = 0; j < batch; ++j) {
            (void)!write(fd, &one, 8);
            (void)!read(fd, &val, 8);
        }
        auto t1 = Clock::now();
        samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / batch);
    }
    Stats s = summarize(samples);
    emit("eventfd_write_read", 0, static_cast<size_t>(n_iters), s);
    close(fd);
}

// ---- ioctl(FIONREAD) ----
static void bench_ioctl(int64_t n_iters) {
    int fd = eventfd(0, EFD_NONBLOCK);
    if (fd < 0) { std::perror("eventfd"); std::exit(1); }
    uint64_t one = 1, val;
    (void)!write(fd, &one, 8);  // keep it readable so FIONREAD returns a stable non-zero size
    const int batch = 50;
    int64_t n_batches = n_iters / batch;
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(n_batches));
    int navail = 0;
    for (int64_t i = 0; i < 1000; ++i) ioctl(fd, FIONREAD, &navail);  // warmup
    for (int64_t b = 0; b < n_batches; ++b) {
        auto t0 = Clock::now();
        for (int j = 0; j < batch; ++j) ioctl(fd, FIONREAD, &navail);
        auto t1 = Clock::now();
        samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / batch);
    }
    Stats s = summarize(samples);
    emit("ioctl_fionread", 0, static_cast<size_t>(n_iters), s);
    (void)!read(fd, &val, 8);
    close(fd);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s hashmap <n_entries> <n_lookups> | syscall <n> | eventfd <n> | ioctl <n>\n", argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "hashmap") {
        if (argc < 4) { std::fprintf(stderr, "hashmap needs n_entries n_lookups\n"); return 1; }
        bench_hashmap(std::atoll(argv[2]), std::atoll(argv[3]));
    } else if (mode == "syscall") {
        bench_syscall(argc > 2 ? std::atoll(argv[2]) : 1000000);
    } else if (mode == "eventfd") {
        bench_eventfd(argc > 2 ? std::atoll(argv[2]) : 1000000);
    } else if (mode == "ioctl") {
        bench_ioctl(argc > 2 ? std::atoll(argv[2]) : 1000000);
    } else {
        std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 1;
    }
    return 0;
}

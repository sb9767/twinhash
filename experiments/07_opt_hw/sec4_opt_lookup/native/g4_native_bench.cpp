// g4_native_bench.cpp
//
// Task (c) microbenchmarks, host-only pieces:
//   hashmap  <entries> <total_ops> [tag]   -- 16-byte-key unordered_map lookup, ns/op
//   syscall  <total_ops> [tag]             -- raw syscall(SYS_getppid), ns/op
//   ioctl    <total_ops> [tag]             -- ioctl(FIONREAD) on a pipe, ns/op
//   eventfd  <total_ops> [tag]             -- eventfd write(8B)+read(8B) round trip, ns/op
//
// Methodology: operations are timed in fixed-size batches (clock_gettime is
// itself tens of ns on this host, which would dominate a truly per-op
// timestamp for these sub-100ns operations), then mean/p50/p99 are computed
// over the per-batch ns/op samples. One CSV row is printed to stdout per
// invocation:
//   bench,params,tag,iterations,batches,mean_ns,p50_ns,p99_ns,min_ns,max_ns,checksum
//
// Build: g++ -O3 -std=c++17 -pthread g4_native_bench.cpp -o g4_native_bench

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

#include <fcntl.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;

struct Key128 {
    uint64_t lo, hi;
    bool operator==(const Key128 &o) const { return lo == o.lo && hi == o.hi; }
};
struct Key128Hash {
    size_t operator()(const Key128 &k) const {
        uint64_t x = k.lo ^ (k.hi + 0x9e3779b97f4a7c15ULL + (k.lo << 6) + (k.lo >> 2));
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }
};

static uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct Stats {
    long long iterations;
    long long batches;
    double mean_ns, p50_ns, p99_ns, min_ns, max_ns;
};

static Stats summarize(std::vector<double> &per_batch_ns_per_op, long long ops_per_batch) {
    std::sort(per_batch_ns_per_op.begin(), per_batch_ns_per_op.end());
    long long n = static_cast<long long>(per_batch_ns_per_op.size());
    double sum = 0;
    for (double v : per_batch_ns_per_op) sum += v;
    auto pct = [&](double p) {
        long long idx = std::min<long long>(n - 1, std::max<long long>(0, (long long)llround(p * (n - 1))));
        return per_batch_ns_per_op[idx];
    };
    Stats s;
    s.iterations = n * ops_per_batch;
    s.batches = n;
    s.mean_ns = sum / n;
    s.p50_ns = pct(0.50);
    s.p99_ns = pct(0.99);
    s.min_ns = per_batch_ns_per_op.front();
    s.max_ns = per_batch_ns_per_op.back();
    return s;
}

static void print_csv_header_if_needed(bool header) {
    if (header) {
        printf("bench,params,tag,iterations,batches,mean_ns,p50_ns,p99_ns,min_ns,max_ns,checksum\n");
    }
}

static void print_row(const char *bench, const std::string &params, const std::string &tag,
                       const Stats &s, uint64_t checksum) {
    printf("%s,%s,%s,%lld,%lld,%.3f,%.3f,%.3f,%.3f,%.3f,%llu\n", bench, params.c_str(), tag.c_str(),
           s.iterations, s.batches, s.mean_ns, s.p50_ns, s.p99_ns, s.min_ns, s.max_ns,
           (unsigned long long)checksum);
}

static int bench_hashmap(long long entries, long long total_ops, const std::string &tag, bool header) {
    std::unordered_map<Key128, uint32_t, Key128Hash> table;
    table.reserve(static_cast<size_t>(entries * 2));
    std::vector<Key128> keys;
    keys.reserve(entries);
    uint64_t state = 0x1234567890abcdefULL ^ (uint64_t)entries;
    for (long long i = 0; i < entries; ++i) {
        Key128 k{splitmix64(state), splitmix64(state)};
        table.emplace(k, static_cast<uint32_t>(i));
        keys.push_back(k);
    }
    // Lookup order: shuffled copy of inserted keys so every lookup is a hit,
    // and access order isn't the same as insertion/bucket order.
    std::mt19937_64 rng(42);
    std::vector<Key128> lookup_keys = keys;
    std::shuffle(lookup_keys.begin(), lookup_keys.end(), rng);

    const long long ops_per_batch = 200;
    long long batches = std::max<long long>(1, total_ops / ops_per_batch);
    std::vector<double> per_batch_ns(batches);
    uint64_t checksum = 0;
    size_t idx = 0;
    // warmup
    for (long long i = 0; i < ops_per_batch * 5; ++i) {
        auto it = table.find(lookup_keys[idx % lookup_keys.size()]);
        checksum ^= it->second;
        ++idx;
    }
    for (long long b = 0; b < batches; ++b) {
        auto t0 = Clock::now();
        for (long long i = 0; i < ops_per_batch; ++i) {
            auto it = table.find(lookup_keys[idx % lookup_keys.size()]);
            checksum ^= it->second;
            ++idx;
        }
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        per_batch_ns[b] = ns / ops_per_batch;
    }
    Stats s = summarize(per_batch_ns, ops_per_batch);
    print_csv_header_if_needed(header);
    print_row("hashmap_lookup_16B_key", "entries=" + std::to_string(entries), tag, s, checksum);
    return 0;
}

static int bench_syscall(long long total_ops, const std::string &tag, bool header) {
    const long long ops_per_batch = 500;
    long long batches = std::max<long long>(1, total_ops / ops_per_batch);
    std::vector<double> per_batch_ns(batches);
    uint64_t checksum = 0;
    for (long long i = 0; i < ops_per_batch * 5; ++i) checksum += syscall(SYS_getppid);
    for (long long b = 0; b < batches; ++b) {
        auto t0 = Clock::now();
        for (long long i = 0; i < ops_per_batch; ++i) {
            checksum += syscall(SYS_getppid);
        }
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        per_batch_ns[b] = ns / ops_per_batch;
    }
    Stats s = summarize(per_batch_ns, ops_per_batch);
    print_csv_header_if_needed(header);
    print_row("raw_syscall_getppid", "-", tag, s, checksum);
    return 0;
}

static int bench_ioctl(long long total_ops, const std::string &tag, bool header) {
    int fds[2];
    if (pipe(fds) != 0) { perror("pipe"); return 1; }
    const long long ops_per_batch = 500;
    long long batches = std::max<long long>(1, total_ops / ops_per_batch);
    std::vector<double> per_batch_ns(batches);
    uint64_t checksum = 0;
    int avail = 0;
    for (long long i = 0; i < ops_per_batch * 5; ++i) { ioctl(fds[0], FIONREAD, &avail); checksum += avail; }
    for (long long b = 0; b < batches; ++b) {
        auto t0 = Clock::now();
        for (long long i = 0; i < ops_per_batch; ++i) {
            ioctl(fds[0], FIONREAD, &avail);
            checksum += avail;
        }
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        per_batch_ns[b] = ns / ops_per_batch;
    }
    Stats s = summarize(per_batch_ns, ops_per_batch);
    print_csv_header_if_needed(header);
    print_row("ioctl_fionread_pipe", "-", tag, s, checksum);
    close(fds[0]); close(fds[1]);
    return 0;
}

static int bench_eventfd(long long total_ops, const std::string &tag, bool header) {
    int fd = eventfd(0, EFD_NONBLOCK);
    if (fd < 0) { perror("eventfd"); return 1; }
    const long long ops_per_batch = 500;
    long long batches = std::max<long long>(1, total_ops / ops_per_batch);
    std::vector<double> per_batch_ns(batches);
    uint64_t checksum = 0;
    uint64_t one = 1, val = 0;
    auto round_trip = [&]() {
        ssize_t w = write(fd, &one, sizeof(one));
        ssize_t r = read(fd, &val, sizeof(val));
        checksum += (uint64_t)w + (uint64_t)r + val;
    };
    for (long long i = 0; i < ops_per_batch * 5; ++i) round_trip();
    for (long long b = 0; b < batches; ++b) {
        auto t0 = Clock::now();
        for (long long i = 0; i < ops_per_batch; ++i) round_trip();
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        per_batch_ns[b] = ns / ops_per_batch;
    }
    Stats s = summarize(per_batch_ns, ops_per_batch);
    print_csv_header_if_needed(header);
    print_row("eventfd_write_read_roundtrip", "-", tag, s, checksum);
    close(fd);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
                "usage: %s <hashmap|syscall|ioctl|eventfd> <entries|total_ops> [total_ops] [tag] "
                "[--no-header]\n",
                argv[0]);
        return 2;
    }
    std::string mode = argv[1];
    bool header = true;
    std::vector<std::string> args;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--no-header") header = false; else args.push_back(a);
    }
    if (mode == "hashmap") {
        if (args.size() < 2) { fprintf(stderr, "hashmap needs <entries> <total_ops> [tag]\n"); return 2; }
        long long entries = atoll(args[0].c_str());
        long long total_ops = atoll(args[1].c_str());
        std::string tag = args.size() > 2 ? args[2] : "baseline";
        return bench_hashmap(entries, total_ops, tag, header);
    } else if (mode == "syscall") {
        long long total_ops = atoll(args[0].c_str());
        std::string tag = args.size() > 1 ? args[1] : "baseline";
        return bench_syscall(total_ops, tag, header);
    } else if (mode == "ioctl") {
        long long total_ops = atoll(args[0].c_str());
        std::string tag = args.size() > 1 ? args[1] : "baseline";
        return bench_ioctl(total_ops, tag, header);
    } else if (mode == "eventfd") {
        long long total_ops = atoll(args[0].c_str());
        std::string tag = args.size() > 1 ? args[1] : "baseline";
        return bench_eventfd(total_ops, tag, header);
    }
    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}

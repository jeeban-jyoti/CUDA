// stats_reduce.cu - per-segment statistics: for each of nseg segments of len
// floats compute {mean, variance (unbiased), min, max} in one pass.  Each
// segment is split over C blocks (grid C x nseg); every block reduces its chunk
// to a partial {sum(x-K), sum((x-K)^2), min, max} (K = first value of the
// segment, a shift that keeps the variance accurate), and the C partials are
// merged in block order (both versions give bit-identical results):
//   baseline_non_dsm_kernel  "last block done" (CUDA threadFenceReduction):
//                            every block writes its partial to global memory,
//                            fences and takes a ticket from a per-segment
//                            counter; the last block of the segment reads all
//                            partials back and writes the result
//   dsm_implemented_kernel   clusters of C blocks (one per segment): partials
//                            go into the shared memory of cluster rank 0, which
//                            merges them after one cluster.sync - no global
//                            round trip, no counters, no fences
// One launch each.
//
//   ./stats_reduce.bin nseg=4096 len=16384 cluster=4
// Build: nvcc -O3 -std=c++17 -arch=sm_120 -o stats_reduce.bin stats_reduce.cu
#define APP_NAME "stats_reduce"
#define APP_DESC "segmented mean/variance/min/max (one pass, cross-block merge)"
#define APP_PARAMS(X)                                                              \
    X(nseg, 4096, "number of segments")                                            \
    X(len, 16384, "floats per segment")                                            \
    X(bx, 256, "threads per block (multiple of 32)")                              \
    X(cluster, 4, "blocks per segment = blocks per cluster (1, 2, 4, 8, 16)")

// ===== BEGIN COMMON HARNESS =====
// Shared by every real_apps/*.cu file (edit tools/harness.inc, then run
// tools/sync_harness.py to update all files).  Argument parsing, launches
// with and without clusters, timing, result checks and the report.
#ifdef DSM_EMU
#include "emu/dsm_emu.h"
#else
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace cg = cooperative_groups;
#if defined(__CUDACC__)
#pragma nv_diag_suppress 177  // unused helper functions of the harness
#endif

// Dynamic shared memory of the current block (the only kind the kernels use).
#ifdef DSM_EMU
#define SMEM (emu_smem())
#else
extern __shared__ __align__(16) unsigned char dsm_smem_raw[];
#define SMEM (dsm_smem_raw)
#endif

// Defaults can be changed at compile time without editing the file:
//   nvcc ... -DAPP_DEFAULT_ARGS='"n=8192 cluster=8"'
// or at run time through the environment: DSM_ARGS="n=8192 cluster=8" ./app.bin
// (command-line key=value arguments win over both).
#ifndef APP_DEFAULT_ARGS
#define APP_DEFAULT_ARGS ""
#endif

enum { EXIT_RAN = 0, EXIT_BADARGS = 1, EXIT_CUDA = 2, EXIT_DSM_SKIPPED = 3, EXIT_NOFIT = 4, EXIT_BADRESULT = 5 };

#define CK(call)                                                                           \
    do {                                                                                   \
        cudaError_t e_ = (call);                                                           \
        if (e_ != cudaSuccess) {                                                           \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_), __FILE__, \
                    __LINE__, cudaGetErrorString(e_));                                     \
            exit(EXIT_CUDA);                                                               \
        }                                                                                  \
    } while (0)

#define COMMON_PARAMS(X)                                                                         \
    X(reps, 1, "timed runs of each version (the median time is reported)")                       \
    X(warmup, 0, "untimed runs of each version before the timed ones")                          \
    X(check, 1, "0 compare baseline and DSM only, 1 also CPU reference (sampled if big), 2 full CPU reference") \
    X(run, 0, "0 both versions, 1 baseline only, 2 DSM only")                                    \
    X(seed, 1, "seed of the generated input data")

struct Cfg {
#define CFG_FIELD_(name, def, help) long long name = (def);
    APP_PARAMS(CFG_FIELD_)
    COMMON_PARAMS(CFG_FIELD_)
#undef CFG_FIELD_
};
struct KnobInfo {
    const char* name;
    long long Cfg::*field;
    long long def;
    const char* help;
};
static const KnobInfo KNOBS[] = {
#define CFG_INFO_(name, def, help) {#name, &Cfg::name, (long long)(def), help},
    APP_PARAMS(CFG_INFO_)
    COMMON_PARAMS(CFG_INFO_)
#undef CFG_INFO_
};

// ---- argument parsing --------------------------------------------------------
static inline bool parse_ll(const char* s, long long& out) {
    char* end = nullptr;
    double v = strtod(s, &end);
    if (end == s) return false;
    double mul = 1;
    if (*end == 'k' || *end == 'K') { mul = 1024.0; ++end; }
    else if (*end == 'm' || *end == 'M') { mul = 1048576.0; ++end; }
    else if (*end == 'g' || *end == 'G') { mul = 1073741824.0; ++end; }
    if (*end) return false;
    v *= mul;
    if (v != std::floor(v) || std::fabs(v) > 9.0e18) return false;
    out = (long long)v;
    return true;
}
static inline std::vector<std::string> split_ws(const char* s) {
    std::vector<std::string> r;
    if (!s) return r;
    std::string cur;
    for (const char* p = s;; ++p) {
        if (*p == 0 || *p == ' ' || *p == '\t' || *p == '\n') {
            if (!cur.empty()) r.push_back(cur);
            cur.clear();
            if (*p == 0) break;
        } else {
            cur += *p;
        }
    }
    return r;
}
static inline void usage() {
    printf("%s: %s\n", APP_NAME, APP_DESC);
    printf("usage: ./%s.bin key=value ...   (also --key=value; 64k = 65536, 1e6 = 1000000)\n", APP_NAME);
    printf("kernels: baseline_non_dsm_kernel (no clusters) and dsm_implemented_kernel (clusters + DSM)\n");
    Cfg d;
    for (const KnobInfo& k : KNOBS) printf("  %-10s default %-10lld %s\n", k.name, d.*(k.field), k.help);
    printf("exit codes: 0 ran, 1 invalid arguments, 2 CUDA error, 3 DSM version cannot run with this cluster,\n"
           "            4 configuration does not fit the GPU, 5 a result did not match\n");
}
// returns 0 ok, 1 error, -1 help
static inline int apply_tokens(Cfg& c, const std::vector<std::string>& toks, const char* src) {
    for (std::string t : toks) {
        while (!t.empty() && t[0] == '-') t.erase(0, 1);
        if (t == "help" || t == "h") return -1;
        const size_t eq = t.find('=');
        if (eq == std::string::npos) {
            fprintf(stderr, "INVALID argument '%s' (%s): expected key=value\n", t.c_str(), src);
            return 1;
        }
        const std::string key = t.substr(0, eq), val = t.substr(eq + 1);
        bool found = false;
        for (const KnobInfo& k : KNOBS)
            if (key == k.name) {
                long long v;
                if (!parse_ll(val.c_str(), v)) {
                    fprintf(stderr, "INVALID value '%s' for %s (%s): expected an integer\n", val.c_str(), key.c_str(), src);
                    return 1;
                }
                c.*(k.field) = v;
                found = true;
            }
        if (!found) {
            fprintf(stderr, "INVALID argument: unknown key '%s' (%s); run with help to list the keys\n", key.c_str(), src);
            return 1;
        }
    }
    return 0;
}
static inline std::string config_string(const Cfg& c) {
    std::string s;
    for (const KnobInfo& k : KNOBS) {
        if (!s.empty()) s += ' ';
        s += std::string(k.name) + "=" + std::to_string(c.*(k.field));
    }
    return s;
}
static inline int bad_config(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("INVALID configuration: ");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    printf("RESULT app=%s status=INVALID\n", APP_NAME);
    return EXIT_BADARGS;
}

// ---- device, clusters, launches ----------------------------------------------
struct Dev {
    cudaDeviceProp prop;
    size_t optin = 0;
    int sms = 0;
};
static inline bool valid_cluster(long long c) { return c == 1 || c == 2 || c == 4 || c == 8 || c == 16; }
// cshape 0: as square as possible in x/y (1 1x1, 2 2x1, 4 2x2, 8 4x2, 16 4x4)
// cshape 1: all along x (c x 1), cshape 2: all along y (1 x c),
// cshape 3: 3-D (1 1x1x1, 2 2x1x1, 4 2x2x1, 8 2x2x2, 16 4x2x2)
static inline dim3 cluster_dims(long long c, long long cshape) {
    unsigned x = 1, y = 1, z = 1;
    if (cshape == 1) return dim3((unsigned)c, 1, 1);
    if (cshape == 2) return dim3(1, (unsigned)c, 1);
    if (cshape == 3) {
        while ((long long)x * y * z < c) {
            if (x <= y && x <= z) x *= 2;
            else if (y <= z) y *= 2;
            else z *= 2;
        }
        return dim3(x, y, z);
    }
    while ((long long)x * y < c) {
        if (x <= y) x *= 2;
        else y *= 2;
    }
    return dim3(x, y, 1);
}
static inline unsigned round_up(unsigned a, unsigned m) { return (a + m - 1) / m * m; }
static inline long long cdiv(long long a, long long b) { return (a + b - 1) / b; }

struct Launch {
    dim3 grid, block;
    size_t smem = 0;
    dim3 cluster = dim3(1, 1, 1);
    bool use_cluster = false;
};
template <typename... ExpT, typename... ActT>
static void launch(const Launch& L, void (*kern)(ExpT...), ActT&&... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = L.grid;
    cfg.blockDim = L.block;
    cfg.dynamicSmemBytes = L.smem;
    cudaLaunchAttribute attr[1];
    cfg.attrs = attr;
    cfg.numAttrs = 0;
    if (L.use_cluster) {
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = L.cluster.x;
        attr[0].val.clusterDim.y = L.cluster.y;
        attr[0].val.clusterDim.z = L.cluster.z;
        cfg.numAttrs = 1;
    }
    CK(cudaLaunchKernelEx(&cfg, kern, std::forward<ActT>(args)...));
}

// One version (baseline or DSM) of the app.
struct Ver {
    const char* kname;
    bool want = true, ran = false, skipped = false, bad = false;
    std::string why;  // reason it could not run
    Launch L;         // main launch shape (reported)
    int launches = 0, occ = 0;
    double ms = -1, ms_min = -1;
    std::string cpu = "n/a", pair = "n/a";
    explicit Ver(const char* n) : kname(n) {}
};

// Sets the kernel attributes for launch shape L and checks that it can run.
// Baseline: occ = resident blocks per SM.  DSM: occ = max active clusters.
template <typename... ExpT>
static bool prep(Ver& v, void (*kern)(ExpT...), const Launch& L, const Dev& d) {
    v.L = L;
    const size_t tpb = (size_t)L.block.x * L.block.y * L.block.z;
    if (tpb == 0 || tpb > 1024) {
        v.why = "block of " + std::to_string(tpb) + " threads (limit 1024)";
        return false;
    }
    if (L.smem > d.optin) {
        v.why = "needs " + std::to_string(L.smem) + " B shared memory per block, the GPU allows " + std::to_string(d.optin) + " B";
        return false;
    }
    CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)std::max<size_t>(L.smem, 1)));
    if (!L.use_cluster) {
        int occ = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, (int)tpb, L.smem));
        v.occ = occ;
        if (occ < 1) {
            v.why = "a block cannot be resident on an SM (registers or shared memory)";
            return false;
        }
        return true;
    }
    const unsigned cs = L.cluster.x * L.cluster.y * L.cluster.z;
    if (L.grid.x % L.cluster.x || L.grid.y % L.cluster.y || L.grid.z % L.cluster.z) {
        v.why = "grid does not divide into whole clusters";
        return false;
    }
    if (cs > 8) {
        cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (e != cudaSuccess) {
            cudaGetLastError();
            v.why = std::string("non-portable cluster size not supported (") + cudaGetErrorString(e) + ")";
            return false;
        }
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = L.grid;
    cfg.blockDim = L.block;
    cfg.dynamicSmemBytes = L.smem;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = L.cluster.x;
    attr[0].val.clusterDim.y = L.cluster.y;
    attr[0].val.clusterDim.z = L.cluster.z;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int mc = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&mc, kern, &cfg);
    if (e != cudaSuccess || mc < 1) {
        cudaGetLastError();
        v.why = "a " + std::to_string(L.cluster.x) + "x" + std::to_string(L.cluster.y) + "x" + std::to_string(L.cluster.z) +
                " cluster cannot be scheduled (" + (e == cudaSuccess ? std::string("max active clusters 0") : std::string(cudaGetErrorString(e))) + ")";
        return false;
    }
    v.occ = mc;
    return true;
}

// Times reset() (untimed) + run() (timed, returns the number of launches).
template <class R, class F>
static void time_version(Ver& v, const Cfg& c, R reset, F run) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    std::vector<float> t;
    const long long total = std::max(0LL, c.warmup) + std::max(1LL, c.reps);
    for (long long i = 0; i < total; ++i) {
        reset();
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(a));
        v.launches = run();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        CK(cudaGetLastError());
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        if (i >= std::max(0LL, c.warmup)) t.push_back(ms);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    std::sort(t.begin(), t.end());
    v.ms = t[t.size() / 2];
    v.ms_min = t[0];
    v.ran = true;
}

// prep + time + after() (fetch the output, set v.cpu / v.pair) for one version.
template <typename... ExpT, class R, class F, class A>
static bool run_version(Ver& v, const Cfg& c, const Dev& d, void (*kern)(ExpT...), const Launch& L, R reset, F run, A after) {
    v.L = L;
    if (!v.want) return false;
    if (!prep(v, kern, L, d)) {
        v.skipped = true;
        return false;
    }
    time_version(v, c, reset, run);
    after();
    return true;
}
#define NO_CPU_REF "skipped (check=0, or too big for check=1; check=2 forces it)"

// ---- result comparison ---------------------------------------------------------
struct Cmp {
    bool ok = true;
    long long n = 0, nbad = 0, first = -1;
    double max_abs = 0;
};
// |got - ref| <= atol + rtol*|ref| (rtol = atol = 0: exact); NaN never passes.
template <class TG, class TR>
static Cmp compare(const TG* got, const TR* ref, long long n, double rtol, double atol, const long long* idx = nullptr) {
    Cmp m;
    m.n = n;
    for (long long q = 0; q < n; ++q) {
        const long long i = idx ? idx[q] : q;
        const double g = (double)got[i], r = (double)ref[idx ? q : i];
        const double dlt = std::fabs(g - r);
        const bool good = dlt <= atol + rtol * std::fabs(r);
        if (!good) {
            if (m.first < 0) m.first = i;
            m.nbad++;
            m.ok = false;
        }
        if (dlt > m.max_abs || dlt != dlt) m.max_abs = dlt;
    }
    return m;
}
static inline std::string cmp_text(const Cmp& m) {
    char b[256];
    if (m.ok)
        snprintf(b, sizeof b, "\xE2\x9C\x93 OK (%lld values, max abs diff %.3g)", m.n, m.max_abs);
    else
        snprintf(b, sizeof b, "\xE2\x9C\x97 WRONG RESULT (%lld of %lld values off, first at index %lld, max abs diff %.3g)",
                 m.nbad, m.n, m.first, m.max_abs);
    return b;
}
static inline void set_check(Ver& v, std::string& slot, const Cmp& m) {
    slot = cmp_text(m);
    if (!m.ok) v.bad = true;
}
// n sample indices in [0, total) (all of them if total <= n), sorted
static inline std::vector<long long> sample_indices(long long total, long long n, uint64_t seed) {
    std::vector<long long> r;
    if (total <= n) {
        for (long long i = 0; i < total; ++i) r.push_back(i);
        return r;
    }
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 12345;
    for (long long i = 0; i < n; ++i) {
        s ^= s >> 33; s *= 0xff51afd7ed558ccdull; s ^= s >> 33; s *= 0xc4ceb9fe1a85ec53ull; s ^= s >> 33;
        r.push_back((long long)(s % (uint64_t)total));
    }
    std::sort(r.begin(), r.end());
    r.erase(std::unique(r.begin(), r.end()), r.end());
    return r;
}

// ---- deterministic input data ----------------------------------------------------
static inline uint64_t hmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static inline uint64_t hsh(uint64_t seed, uint64_t stream, uint64_t i) { return hmix(hmix(seed * 1000003ull + stream) ^ i); }
static inline float hfloat(uint64_t seed, uint64_t stream, uint64_t i) {  // [0, 1)
    return (float)(hsh(seed, stream, i) >> 40) * (1.0f / 16777216.0f);
}

// ---- device memory ------------------------------------------------------------
template <class T>
struct DBuf {
    T* p = nullptr;
    size_t n = 0;
    DBuf() = default;
    explicit DBuf(size_t count) { alloc(count); }
    void alloc(size_t count) {
        n = count;
        CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    }
    ~DBuf() { if (p) cudaFree(p); }
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    void up(const std::vector<T>& h) { CK(cudaMemcpy(p, h.data(), std::min(n, h.size()) * sizeof(T), cudaMemcpyHostToDevice)); }
    void up(const T* h, size_t count) { CK(cudaMemcpy(p, h, count * sizeof(T), cudaMemcpyHostToDevice)); }
    void zero() { CK(cudaMemset(p, 0, n * sizeof(T))); }
    void fill_bytes(int v) { CK(cudaMemset(p, v, n * sizeof(T))); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
    void copy_from(const DBuf& o) { CK(cudaMemcpy(p, o.p, std::min(n, o.n) * sizeof(T), cudaMemcpyDeviceToDevice)); }
};
// Fails with exit code 4 when the inputs do not fit in device memory.
static inline bool fits_device(double bytes) {
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    return bytes < 0.92 * (double)fr;
}
static inline int no_fit(const char* what, double bytes) {
    printf("NO_FIT: %s needs %.2f GB of device memory\n", what, bytes / 1e9);
    printf("RESULT app=%s status=NO_FIT\n", APP_NAME);
    return EXIT_NOFIT;
}

// ---- report ---------------------------------------------------------------------
static inline void print_ver(const Ver& v) {
    const Launch& L = v.L;
    printf("%-24s grid %ux%ux%u  block %ux%ux%u", v.kname, L.grid.x, L.grid.y, L.grid.z, L.block.x, L.block.y, L.block.z);
    if (L.use_cluster) printf("  cluster %ux%ux%u", L.cluster.x, L.cluster.y, L.cluster.z);
    printf("  smem %zu B\n", L.smem);
    if (!v.want) { printf("    not run (run= option)\n"); return; }
    if (v.skipped) { printf("    SKIPPED: %s\n", v.why.c_str()); return; }
    if (!v.ran) { printf("    not run\n"); return; }
    printf("    %d launches  %s %d  time %.4f ms (min %.4f ms)\n", v.launches,
           L.use_cluster ? "max active clusters" : "blocks/SM", v.occ, v.ms, v.ms_min);
    printf("    check vs CPU reference: %s\n", v.cpu.c_str());
    if (L.use_cluster) printf("    check vs baseline:      %s\n", v.pair.c_str());
}
// Prints both versions and the RESULT line; returns the exit code.
static inline int report(const Cfg& c, const Ver& b, const Ver& d) {
    printf("\n");
    print_ver(b);
    print_ver(d);
    std::string status = "OK";
    int rc = EXIT_RAN;
    if (b.bad || d.bad) { status = "WRONG"; rc = EXIT_BADRESULT; }
    else if (b.want && b.skipped) { status = "NO_FIT"; rc = EXIT_NOFIT; }
    else if (d.want && d.skipped) { status = "DSM_SKIPPED"; rc = EXIT_DSM_SKIPPED; }
    double sp = (b.ran && d.ran && d.ms > 0) ? b.ms / d.ms : -1;
    if (sp > 0) printf("speedup (baseline time / DSM time): %.4f\n", sp);
    const Launch& L = d.L;
    printf("RESULT app=%s status=%s base_ms=%.5f dsm_ms=%.5f speedup=%.5f base_launches=%d dsm_launches=%d "
           "base_smem=%zu dsm_smem=%zu cluster_dims=%ux%ux%u max_active_clusters=%d base_blocks_per_sm=%d %s\n",
           APP_NAME, status.c_str(), b.ms, d.ms, sp, b.launches, d.launches, b.L.smem, d.L.smem,
           L.cluster.x, L.cluster.y, L.cluster.z, d.occ, b.occ, config_string(c).c_str());
    if (status == "WRONG") printf("\xE2\x9C\x97 %s: a result did not match the reference\n", APP_NAME);
    return rc;
}

static int app_run(const Cfg& c, const Dev& d);  // defined by the app, below the harness

int main(int argc, char** argv) {
    Cfg c;
    int r = apply_tokens(c, split_ws(APP_DEFAULT_ARGS), "APP_DEFAULT_ARGS");
    if (r == 0) r = apply_tokens(c, split_ws(getenv("DSM_ARGS")), "DSM_ARGS");
    if (r == 0) r = apply_tokens(c, std::vector<std::string>(argv + 1, argv + argc), "command line");
    if (r < 0) { usage(); return 0; }
    if (r > 0) return EXIT_BADARGS;
    if (c.run < 0 || c.run > 2 || c.reps < 1 || c.warmup < 0 || c.check < 0 || c.check > 2)
        return bad_config("run must be 0..2, reps >= 1, warmup >= 0, check 0..2");
    Dev d;
    CK(cudaGetDeviceProperties(&d.prop, 0));
    d.optin = (size_t)d.prop.sharedMemPerBlockOptin;
    d.sms = d.prop.multiProcessorCount;
    printf("app: %s - %s\n", APP_NAME, APP_DESC);
    printf("gpu: %s (sm_%d%d, %d SMs, %zu B opt-in shared memory per block)\n", d.prop.name, d.prop.major,
           d.prop.minor, d.sms, d.optin);
    printf("config: %s\n", config_string(c).c_str());
    fflush(stdout);
    return app_run(c, d);
}
// ===== END COMMON HARNESS =====

struct Part {
    double s1, s2;
    float mn, mx;
};
struct KP {
    const float* x;
    float4* out;      // {mean, var, min, max} per segment
    Part* part;       // baseline: C partials per segment
    unsigned* count;  // baseline: tickets per segment
    long long len, chunk;
};

// this block's partial (valid in thread 0)
__device__ __forceinline__ Part sr_block(const KP& p, Part* ws) {
    const long long seg = blockIdx.y, lo = blockIdx.x * p.chunk, hi = min(p.len, lo + p.chunk);
    const float* x = p.x + seg * p.len;
    const float K = __ldg(x);
    float s1 = 0.f, s2 = 0.f, mn = INFINITY, mx = -INFINITY;
    if ((p.len & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (long long i = lo / 4 + threadIdx.x; i < hi / 4; i += blockDim.x) {
            const float4 v = __ldg(x4 + i);
            const float a = v.x - K, b = v.y - K, c = v.z - K, d = v.w - K;
            s1 += (a + b) + (c + d);
            s2 += (a * a + b * b) + (c * c + d * d);
            mn = fminf(mn, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    } else {
        for (long long i = lo + threadIdx.x; i < hi; i += blockDim.x) {
            const float v = __ldg(x + i), a = v - K;
            s1 += a;
            s2 += a * a;
            mn = fminf(mn, v);
            mx = fmaxf(mx, v);
        }
    }
    Part r{s1, s2, mn, mx};
    for (int o = 16; o; o >>= 1) {
        r.s1 += __shfl_xor_sync(0xffffffffu, r.s1, o);
        r.s2 += __shfl_xor_sync(0xffffffffu, r.s2, o);
        r.mn = fminf(r.mn, __shfl_xor_sync(0xffffffffu, r.mn, o));
        r.mx = fmaxf(r.mx, __shfl_xor_sync(0xffffffffu, r.mx, o));
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) ws[w] = r;
    __syncthreads();
    if (w == 0) {
        r = lane < nw ? ws[lane] : Part{0.0, 0.0, INFINITY, -INFINITY};
        for (int o = 16; o; o >>= 1) {
            r.s1 += __shfl_xor_sync(0xffffffffu, r.s1, o);
            r.s2 += __shfl_xor_sync(0xffffffffu, r.s2, o);
            r.mn = fminf(r.mn, __shfl_xor_sync(0xffffffffu, r.mn, o));
            r.mx = fmaxf(r.mx, __shfl_xor_sync(0xffffffffu, r.mx, o));
        }
    }
    return r;
}
// merges C partials (q(b) returns partial b) in order and writes the segment's result
template <class Q>
__device__ __forceinline__ void sr_finish(const KP& p, Q q, int C, long long seg) {
    double s1 = 0, s2 = 0;
    float mn = INFINITY, mx = -INFINITY;
    for (int b = 0; b < C; ++b) {
        const Part t = q(b);
        s1 += t.s1;
        s2 += t.s2;
        mn = fminf(mn, t.mn);
        mx = fmaxf(mx, t.mx);
    }
    const double n = (double)p.len, K = __ldg(p.x + seg * p.len);
    const double var = p.len > 1 ? (s2 - s1 * s1 / n) / (n - 1) : 0.0;
    p.out[seg] = make_float4((float)(K + s1 / n), (float)var, mn, mx);
}

__global__ void __launch_bounds__(1024) baseline_non_dsm_kernel(const KP p) {
    Part* ws = reinterpret_cast<Part*>(SMEM);
    unsigned* ticket = reinterpret_cast<unsigned*>(ws + 32);
    const int C = gridDim.x;
    const long long seg = blockIdx.y;
    const Part r = sr_block(p, ws);
    if (C == 1) {
        if (threadIdx.x == 0) sr_finish(p, [&](int) { return r; }, 1, seg);
        return;
    }
    if (threadIdx.x == 0) {
        p.part[seg * C + blockIdx.x] = r;
        __threadfence();  // partial visible before the ticket
        *ticket = atomicAdd(&p.count[seg], 1u);
    }
    __syncthreads();
    if (*ticket != (unsigned)C - 1) return;
    if (threadIdx.x == 0) {  // last block of the segment: read the partials from L2
        __threadfence();
        const Part* g = p.part + seg * C;
        sr_finish(p, [&](int b) { return Part{__ldcg(&g[b].s1), __ldcg(&g[b].s2), __ldcg(&g[b].mn), __ldcg(&g[b].mx)}; }, C, seg);
        p.count[seg] = 0;  // ready for the next launch
    }
}

__global__ void __launch_bounds__(1024) dsm_implemented_kernel(const KP p) {
    cg::cluster_group cl = cg::this_cluster();
    Part* ws = reinterpret_cast<Part*>(SMEM);
    Part* q = ws + 32;  // rank 0: one partial per rank
    const int C = cl.num_blocks(), me = cl.block_rank();
    const Part r = sr_block(p, ws);
    cl.sync();  // all blocks running before DSM is written
    if (threadIdx.x == 0) *cl.map_shared_rank(&q[me], 0) = r;
    cl.sync();  // partials are in rank 0 (no DSM access after this)
    if (me == 0 && threadIdx.x == 0) sr_finish(p, [&](int b) { return q[b]; }, C, blockIdx.y);
}

static int app_run(const Cfg& c, const Dev& d) {
    if (c.nseg < 1 || c.nseg > 65535 || c.len < 1) return bad_config("1 <= nseg <= 65535, len >= 1");
    if (c.bx < 32 || c.bx > 1024 || c.bx % 32) return bad_config("bx must be a multiple of 32, <= 1024");
    if (!valid_cluster(c.cluster)) return bad_config("cluster 1/2/4/8/16");
    const long long S = c.nseg, L = c.len, C = c.cluster, N = S * L;
    const double bytes = 4.0 * N + 16.0 * S + 24.0 * S * C;
    if (!fits_device(bytes)) return no_fit("data", bytes);
    // segment s: offset in [-10, 10), noise amplitude in [0.1, 2.1)
    std::vector<float> x(N);
    for (long long s = 0; s < S; ++s) {
        const float off = 20.0f * hfloat(c.seed, 1, s) - 10.0f, amp = 0.1f + 2.0f * hfloat(c.seed, 2, s);
        for (long long i = 0; i < L; ++i) x[s * L + i] = off + amp * (2.0f * hfloat(c.seed, 3, s * L + i) - 1.0f);
    }
    const long long chunk = round_up(cdiv(L, C), 4LL);
    printf("stats: %lld segments of %lld floats, %lld blocks per segment (%lld values each)\n", S, L, C, chunk);
    DBuf<float> dx(N);
    DBuf<float4> dout(S);
    DBuf<Part> dpart(S * C);
    DBuf<unsigned> dcount(S);
    dx.up(x);
    dcount.zero();
    KP p{dx.p, dout.p, dpart.p, dcount.p, L, chunk};
    Launch Lb, Ld;
    Lb.grid = Ld.grid = dim3((unsigned)C, (unsigned)S);
    Lb.block = Ld.block = dim3((unsigned)c.bx);
    Lb.smem = 32 * sizeof(Part) + 16;
    Ld.smem = 48 * sizeof(Part);
    Ld.cluster = dim3((unsigned)C);
    Ld.use_cluster = true;
    std::vector<float> ref;
    if (c.check) {
        ref.resize(4 * S);
        for (long long s = 0; s < S; ++s) {
            double m = 0, v = 0;
            float mn = INFINITY, mx = -INFINITY;
            for (long long i = 0; i < L; ++i) m += x[s * L + i];
            m /= L;
            for (long long i = 0; i < L; ++i) {
                const double t = x[s * L + i] - m;
                v += t * t;
                mn = std::min(mn, x[s * L + i]);
                mx = std::max(mx, x[s * L + i]);
            }
            ref[4 * s] = (float)m;
            ref[4 * s + 1] = L > 1 ? (float)(v / (L - 1)) : 0.f;
            ref[4 * s + 2] = mn;
            ref[4 * s + 3] = mx;
        }
    }
    auto reset = [&] { dout.zero(); };
    Ver vb("baseline_non_dsm_kernel"), vd("dsm_implemented_kernel");
    vb.want = c.run != 2;
    vd.want = c.run != 1;
    std::vector<float4> ob;
    auto cpu = [&](Ver& v, const std::vector<float4>& o) {
        if (!c.check) { v.cpu = "skipped (check=0)"; return; }
        set_check(v, v.cpu, compare(reinterpret_cast<const float*>(o.data()), ref.data(), 4 * S, 1e-4, 1e-5));
    };
    run_version(vb, c, d, baseline_non_dsm_kernel, Lb, reset, [&] { launch(Lb, baseline_non_dsm_kernel, p); return 1; },
                [&] { ob = dout.down(); cpu(vb, ob); });
    run_version(vd, c, d, dsm_implemented_kernel, Ld, reset, [&] { launch(Ld, dsm_implemented_kernel, p); return 1; },
                [&] {
                    std::vector<float4> od = dout.down();
                    cpu(vd, od);
                    if (!ob.empty())
                        set_check(vd, vd.pair, compare(reinterpret_cast<const float*>(od.data()), reinterpret_cast<const float*>(ob.data()), 4 * S, 1e-6, 0.0));
                });
    return report(c, vb, vd);
}

// kmeans.cu - Lloyd k-means (Rodinia kmeans), iters iterations of
//   phase 0  assign every point to its nearest centroid (centroids in shared
//            memory) and add the point to that centroid's running sums
//   phase 1  new centroid = rounded mean of its points (old one if empty)
// Points have d integer-valued features in [0, 255] stored feature-major
// (coalesced), centroids are kept integer-valued, so every distance and sum
// is exact in float/uint arithmetic: both versions and the CPU agree bit for
// bit, whatever the order of the atomics.
//   baseline_non_dsm_kernel  each block privatises the k x (d+1) sums and
//                            counts in its shared memory (shared atomics), then
//                            adds them to global memory (k*(d+1) global atomics
//                            per block).  If they do not fit next to the
//                            centroids it falls back to global atomics.
//   dsm_implemented_kernel   the sums are distributed over the cluster:
//                            centroid c lives in the shared memory of rank
//                            c % C, points add to it with DSM atomics, and every
//                            block flushes only its k/C centroids (C times fewer
//                            global atomics, C times less shared memory each)
// 2 launches per iteration for both (phase 1 is tiny).
//
//   ./kmeans.bin n=1m d=34 k=16 iters=10 cluster=4
// Build: nvcc -O3 -std=c++17 -arch=sm_120 -o kmeans.bin kmeans.cu
#define APP_NAME "kmeans"
#define APP_DESC "k-means clustering (Lloyd, privatised centroid sums)"
#define APP_PARAMS(X)                                                              \
    X(n, 1048576, "number of points")                                              \
    X(d, 34, "features per point (1..256)")                                        \
    X(k, 16, "number of clusters (1..1024)")                                       \
    X(iters, 10, "k-means iterations")                                             \
    X(bx, 256, "threads per block (multiple of 32)")                              \
    X(grid, 0, "blocks for the assign phase (0 = fill the GPU; rounded up to cluster)") \
    X(cluster, 4, "blocks per cluster for the DSM kernel (1, 2, 4, 8, 16)")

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

struct KP {
    const float* feat;  // d x n (feature-major)
    const float* cin;   // k x d centroids of this iteration
    float* cout;        // k x d centroids of the next iteration (phase 1)
    int* member;        // n
    unsigned long long* gsum;  // k x d
    unsigned long long* gcnt;  // k
    long long n;
    int d, k, phase, gacc;
};

// nearest centroid (lowest index on ties); distances are exact in float
__device__ __forceinline__ int km_nearest(const KP& p, long long i, const float* cs) {
    float best = INFINITY;
    int bi = 0;
    for (int c = 0; c < p.k; ++c) {
        float s = 0.f;
        for (int f = 0; f < p.d; ++f) {
            const float t = __ldg(p.feat + (size_t)f * p.n + i) - cs[c * p.d + f];
            s += t * t;
        }
        if (s < best) { best = s; bi = c; }
    }
    return bi;
}
__device__ __forceinline__ void km_load_centroids(const KP& p, float* cs) {
    for (int i = threadIdx.x; i < p.k * p.d; i += blockDim.x) cs[i] = p.cin[i];
}
// phase 1: one thread per centroid
__device__ __forceinline__ void km_update(const KP& p) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.k) return;
    const unsigned long long cnt = p.gcnt[c];
    for (int f = 0; f < p.d; ++f) {
        const unsigned long long s = p.gsum[(size_t)c * p.d + f];
        p.cout[c * p.d + f] = cnt ? (float)((2 * s + cnt) / (2 * cnt)) : p.cin[c * p.d + f];
        p.gsum[(size_t)c * p.d + f] = 0;
    }
    p.gcnt[c] = 0;
}

__global__ void __launch_bounds__(1024) baseline_non_dsm_kernel(const KP p) {
    if (p.phase == 1) { km_update(p); return; }
    const int d = p.d, k = p.k, D1 = d + 1;
    float* cs = reinterpret_cast<float*>(SMEM);
    unsigned* acc = reinterpret_cast<unsigned*>(cs + k * d);  // k x (d+1): sums, count
    km_load_centroids(p, cs);
    if (!p.gacc)
        for (int i = threadIdx.x; i < k * D1; i += blockDim.x) acc[i] = 0;
    __syncthreads();
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += (long long)gridDim.x * blockDim.x) {
        const int b = km_nearest(p, i, cs);
        p.member[i] = b;
        if (p.gacc) {
            for (int f = 0; f < d; ++f) atomicAdd(&p.gsum[(size_t)b * d + f], (unsigned long long)__ldg(p.feat + (size_t)f * p.n + i));
            atomicAdd(&p.gcnt[b], 1ull);
        } else {
            unsigned* a = acc + b * D1;
            for (int f = 0; f < d; ++f) atomicAdd(&a[f], (unsigned)__ldg(p.feat + (size_t)f * p.n + i));
            atomicAdd(&a[d], 1u);
        }
    }
    if (p.gacc) return;
    __syncthreads();
    for (int i = threadIdx.x; i < k * D1; i += blockDim.x) {
        const unsigned v = acc[i];
        if (!v) continue;
        const int c = i / D1, f = i % D1;
        if (f < d) atomicAdd(&p.gsum[(size_t)c * d + f], (unsigned long long)v);
        else atomicAdd(&p.gcnt[c], (unsigned long long)v);
    }
}

__global__ void __launch_bounds__(1024) dsm_implemented_kernel(const KP p) {
    if (p.phase == 1) { km_update(p); return; }
    cg::cluster_group cl = cg::this_cluster();
    const int d = p.d, k = p.k, D1 = d + 1, C = cl.num_blocks(), me = cl.block_rank();
    const int rows = (k + C - 1) / C;  // centroids owned by each rank: c = r*C + rank
    float* cs = reinterpret_cast<float*>(SMEM);
    unsigned* acc = reinterpret_cast<unsigned*>(cs + k * d);  // rows x (d+1)
    km_load_centroids(p, cs);
    for (int i = threadIdx.x; i < rows * D1; i += blockDim.x) acc[i] = 0;
    cl.sync();  // every rank's sums are zeroed
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += (long long)gridDim.x * blockDim.x) {
        const int b = km_nearest(p, i, cs);
        p.member[i] = b;
        unsigned* a = cl.map_shared_rank(acc, b % C) + (b / C) * D1;
        for (int f = 0; f < d; ++f) atomicAdd(&a[f], (unsigned)__ldg(p.feat + (size_t)f * p.n + i));
        atomicAdd(&a[d], 1u);
    }
    cl.sync();  // all DSM atomics have landed (no DSM access after this)
    for (int i = threadIdx.x; i < rows * D1; i += blockDim.x) {
        const unsigned v = acc[i];
        const int c = (i / D1) * C + me, f = i % D1;
        if (!v || c >= k) continue;
        if (f < d) atomicAdd(&p.gsum[(size_t)c * d + f], (unsigned long long)v);
        else atomicAdd(&p.gcnt[c], (unsigned long long)v);
    }
}

// CPU: one iteration (assign + update) on the given centroids
static void km_cpu_assign(const std::vector<float>& feat, long long n, int d, int k, const float* cen, long long i, int& best) {
    float bd = INFINITY;
    best = 0;
    for (int c = 0; c < k; ++c) {
        float s = 0.f;
        for (int f = 0; f < d; ++f) {
            const float t = feat[(size_t)f * n + i] - cen[c * d + f];
            s += t * t;
        }
        if (s < bd) { bd = s; best = c; }
    }
}
static void km_cpu_update(const std::vector<float>& feat, long long n, int d, int k, const int* mem, const float* cin, float* cout) {
    std::vector<unsigned long long> sum((size_t)k * d, 0), cnt(k, 0);
    for (long long i = 0; i < n; ++i) {
        cnt[mem[i]]++;
        for (int f = 0; f < d; ++f) sum[(size_t)mem[i] * d + f] += (unsigned long long)feat[(size_t)f * n + i];
    }
    for (int c = 0; c < k; ++c)
        for (int f = 0; f < d; ++f)
            cout[c * d + f] = cnt[c] ? (float)((2 * sum[(size_t)c * d + f] + cnt[c]) / (2 * cnt[c])) : cin[c * d + f];
}
static void km_merge(Cmp& a, const Cmp& b, long long off) {
    if (!b.ok && a.first < 0) a.first = b.first + off;
    a.ok = a.ok && b.ok;
    a.n += b.n;
    a.nbad += b.nbad;
    a.max_abs = std::max(a.max_abs, b.max_abs);
}

static int app_run(const Cfg& c, const Dev& d) {
    if (c.n < 1 || c.n > (1LL << 31)) return bad_config("1 <= n <= 2^31");
    if (c.d < 1 || c.d > 256 || c.k < 1 || c.k > 1024 || c.k > c.n) return bad_config("1 <= d <= 256, 1 <= k <= min(1024, n)");
    if (c.iters < 1) return bad_config("iters >= 1");
    if (c.bx < 32 || c.bx > 1024 || c.bx % 32) return bad_config("bx must be a multiple of 32, <= 1024");
    if (!valid_cluster(c.cluster) || c.grid < 0) return bad_config("cluster 1/2/4/8/16, grid >= 0");
    const long long n = c.n, C = c.cluster;
    const int D = (int)c.d, K = (int)c.k;
    const size_t cent_b = (size_t)K * D * 4;
    const size_t base_smem = cent_b + (size_t)K * (D + 1) * 4, dsm_smem = cent_b + (size_t)cdiv(K, (int)C) * (D + 1) * 4;
    if (cent_b > d.optin) return bad_config("k*d*4 = %zu B of centroids must fit in shared memory (%zu B)", cent_b, d.optin);
    const int gacc = base_smem > d.optin;
    long long grid = c.grid;
    if (!grid) {
        int occ = 0;
        CK(cudaFuncSetAttribute(baseline_non_dsm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)std::min(base_smem, d.optin)));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, baseline_non_dsm_kernel, (int)c.bx, gacc ? cent_b : base_smem));
        grid = std::min<long long>((long long)d.sms * std::max(occ, 1), cdiv(n, c.bx));
    }
    grid = round_up(grid, C);
    if ((double)(C * cdiv(n, grid * c.bx) * c.bx) * 255.0 >= 4294967296.0) return bad_config("too many points per block for 32-bit shared sums: raise grid");
    printf("kmeans: %lld points x %d features, k=%d, %lld iterations, %lld blocks; baseline sums %s\n", n, D, K, c.iters, grid,
           gacc ? "in global memory (shared copy does not fit)" : "privatised in shared memory");
    const double bytes = 4.0 * n * D + 4.0 * n + 16.0 * K * D;
    if (!fits_device(bytes)) return no_fit("points", bytes);
    // points around k true centres, integer features in [0, 255]
    std::vector<float> feat((size_t)D * n), cen0((size_t)K * D);
    for (long long i = 0; i < n; ++i) {
        const int t = (int)(hsh(c.seed, 1, i) % K);
        for (int f = 0; f < D; ++f) {
            const int ctr = 32 + (int)(hsh(c.seed, 2, (uint64_t)t * D + f) % 193);
            const int v = ctr + (int)(hsh(c.seed, 3, (uint64_t)i * D + f) % 49) - 24;
            feat[(size_t)f * n + i] = (float)std::min(255, std::max(0, v));
        }
    }
    for (int q = 0; q < K; ++q) {
        const long long i = (long long)(hsh(c.seed, 4, q) % n);
        for (int f = 0; f < D; ++f) cen0[q * D + f] = feat[(size_t)f * n + i];
    }
    DBuf<float> dfeat(feat.size()), dcen(2 * cen0.size());
    DBuf<int> dmem(n);
    DBuf<unsigned long long> dsum((size_t)K * D), dcnt(K);
    dfeat.up(feat);
    Launch Lb, Ld;
    Lb.grid = Ld.grid = dim3((unsigned)grid);
    Lb.block = Ld.block = dim3((unsigned)c.bx);
    Lb.smem = gacc ? cent_b : base_smem;
    Ld.smem = dsm_smem;
    Ld.cluster = dim3((unsigned)C);
    Ld.use_cluster = true;
    auto run = [&](void (*kern)(const KP), const Launch& L0) {
        Launch L1 = L0;
        L1.grid = dim3((unsigned)cdiv(K, (int)c.bx));
        L1.cluster = dim3(1);
        for (long long it = 0; it < c.iters; ++it) {
            float* cin = dcen.p + (it & 1) * K * D;
            float* cout = dcen.p + ((it + 1) & 1) * K * D;
            KP p{dfeat.p, cin, cout, dmem.p, dsum.p, dcnt.p, n, D, K, 0, L0.use_cluster ? 0 : gacc};
            launch(L0, kern, p);
            p.phase = 1;
            launch(L1, kern, p);
        }
        return (int)(2 * c.iters);
    };
    auto reset = [&] {
        dcen.up(cen0);
        dsum.zero();
        dcnt.zero();
        dmem.fill_bytes(0xFF);
    };
    // check: full CPU run when it is cheap (or check=2), else the last
    // iteration: sampled assignments against the previous centroids, and all
    // final centroids recomputed from the GPU's assignment
    const bool full = c.check == 2 || (c.check == 1 && (double)n * K * D * c.iters <= 4e8);
    std::vector<int> rmem;
    std::vector<float> rcen;
    if (full) {
        rmem.resize(n);
        std::vector<float> a(cen0), b(cen0.size());
        for (long long it = 0; it < c.iters; ++it) {
            for (long long i = 0; i < n; ++i) km_cpu_assign(feat, n, D, K, a.data(), i, rmem[i]);
            km_cpu_update(feat, n, D, K, rmem.data(), a.data(), b.data());
            std::swap(a, b);
        }
        rcen = a;
    }
    struct Out { std::vector<int> mem; std::vector<float> cen; };
    auto fetch = [&]() {
        Out o;
        o.mem = dmem.down();
        std::vector<float> all = dcen.down();
        o.cen.assign(all.begin(), all.end());  // both buffers: [prev | final] in iteration parity
        return o;
    };
    auto cpu = [&](Ver& v, const Out& o) {
        if (!c.check) { v.cpu = "skipped (check=0)"; return; }
        const float* fin = o.cen.data() + (c.iters & 1) * K * D;
        const float* prev = o.cen.data() + ((c.iters - 1) & 1) * K * D;
        Cmp m;
        if (full) {
            km_merge(m, compare(o.mem.data(), rmem.data(), n, 0, 0), 0);
            km_merge(m, compare(fin, rcen.data(), (long long)K * D, 0, 0), n);
            set_check(v, v.cpu, m);
            v.cpu += " [assignments + centroids, all iterations]";
            return;
        }
        const std::vector<long long> idx = sample_indices(n, 65536, (uint64_t)c.seed);
        std::vector<int> got, want;
        for (long long i : idx) {
            int b;
            km_cpu_assign(feat, n, D, K, prev, i, b);
            want.push_back(b);
            got.push_back(o.mem[i]);
        }
        km_merge(m, compare(got.data(), want.data(), (long long)got.size(), 0, 0), 0);
        std::vector<float> rc((size_t)K * D);
        km_cpu_update(feat, n, D, K, o.mem.data(), prev, rc.data());
        km_merge(m, compare(fin, rc.data(), (long long)K * D, 0, 0), n);
        set_check(v, v.cpu, m);
        v.cpu += " [last iteration: sampled assignments + all centroids]";
    };
    Ver vb("baseline_non_dsm_kernel"), vd("dsm_implemented_kernel");
    vb.want = c.run != 2;
    vd.want = c.run != 1;
    Out ob;
    run_version(vb, c, d, baseline_non_dsm_kernel, Lb, reset, [&] { return run(baseline_non_dsm_kernel, Lb); },
                [&] { ob = fetch(); cpu(vb, ob); });
    run_version(vd, c, d, dsm_implemented_kernel, Ld, reset, [&] { return run(dsm_implemented_kernel, Ld); },
                [&] {
                    const Out od = fetch();
                    cpu(vd, od);
                    if (!ob.mem.empty()) {
                        Cmp m;
                        km_merge(m, compare(od.mem.data(), ob.mem.data(), n, 0, 0), 0);
                        km_merge(m, compare(od.cen.data(), ob.cen.data(), (long long)od.cen.size(), 0, 0), n);
                        set_check(vd, vd.pair, m);
                    }
                });
    return report(c, vb, vd);
}

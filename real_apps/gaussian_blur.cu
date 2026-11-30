// gaussian_blur.cu - Gaussian blur of an RGBA8 image (OpenCV GaussianBlur /
// NPP style): separable filter of radius R (sigma = R/2), computed as a
// horizontal then a vertical pass inside shared memory, clamped edges.
//
//   baseline_non_dsm_kernel  each block loads its tile plus an R-pixel halo
//                            from global memory
//   dsm_implemented_kernel   each block loads only its tile; the halo pixels
//                            owned by other blocks of the cluster are copied
//                            from their shared memory
//
//   ./gaussian_blur.bin nx=7680 ny=4320 radius=8 tile_x=32 tile_y=16 cluster=4
// Build: nvcc -O3 -std=c++17 -arch=sm_120 -o gaussian_blur.bin gaussian_blur.cu
#define APP_NAME "gaussian_blur"
#define APP_DESC "separable Gaussian blur of an RGBA8 image"
#define APP_PARAMS(X)                                                              \
    X(nx, 7680, "image width")                                                     \
    X(ny, 4320, "image height")                                                    \
    X(radius, 8, "filter radius 1..16 (sigma = radius/2)")                         \
    X(tile_x, 32, "pixels per block in x")                                         \
    X(tile_y, 16, "pixels per block in y")                                         \
    X(bx, 32, "threads per block in x")                                            \
    X(by, 8, "threads per block in y")                                             \
    X(cluster, 4, "blocks per cluster for the DSM kernel (1, 2, 4, 8, 16)")       \
    X(cshape, 0, "cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y")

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

typedef uchar4 InT;
typedef uchar4 OutT;
typedef unsigned char OutS;
#define OUT_K 4
#define FBC 1
#define GMAX 16

__host__ __device__ __forceinline__ unsigned char g_quant(float v) {
    v = v + 0.5f;
    return (unsigned char)(v < 0.f ? 0.f : (v > 255.f ? 255.f : v));
}
struct FCtx;
struct Op {
    int R;
    float w[2 * GMAX + 1];
    __host__ __device__ size_t scratch_bytes(int tx, int ty) const { return (size_t)(ty + 2 * R) * tx * sizeof(float4); }
    __device__ void tile(const FCtx& t) const;
    OutT ref(const InT* img, int nx, int ny, int y, int x) const;
};

// ===== BEGIN FILTER2D FRAMEWORK =====
// Single-pass 2-D image filter with a halo, shared by the image apps
// (edit tools/filter2d.inc, then run tools/sync_harness.py).
// The app defines before this block: InT (input pixel), OutT (output pixel),
// OutS and OUT_K (OutT is OUT_K scalars of type OutS, for the checks), FBC
// (0: zero outside the image, 1: clamp to the edge), and
//   struct Op { int R;                                         // halo radius
//               size_t scratch_bytes(int tx, int ty) const;    // extra smem
//               __device__ void tile(const FCtx& t) const;     // all threads
//               OutT ref(const InT* img, int nx, int ny, int y, int x) const; };
// tile() computes the tile's outputs from t.at(ly, lx) (ly in [-R, ty+R),
// lx in [-R, tx+R)) and writes them with t.put(); it may use t.scratch and
// __syncthreads().
//
// Baseline (no clusters): each block loads its tile plus an R-wide halo from
// global memory (neighbouring blocks load the same halo pixels again).
// DSM: each block loads only its own tile; halo pixels that belong to another
// block of the cluster are copied from that block's shared memory
// (cluster.map_shared_rank).  Only the halo at the cluster edge comes from
// global memory.
struct FCtx;

struct FKP {
    const InT* in;
    OutT* out;
    int nx, ny, tx, ty;
    Op op;
};

__host__ __device__ __forceinline__ InT fget(const InT* img, int nx, int ny, int y, int x) {
    if (FBC == 1) {
        y = y < 0 ? 0 : (y >= ny ? ny - 1 : y);
        x = x < 0 ? 0 : (x >= nx ? nx - 1 : x);
    } else if (y < 0 || y >= ny || x < 0 || x >= nx) {
        return InT{};
    }
    return img[(size_t)y * nx + x];
}

struct FCtx {
    const InT* s;  // tile with halo: pixel (by0+ly, bx0+lx) at s[(ly+R)*W + lx+R]
    int W;
    unsigned char* scratch;
    int bx0, by0, tx, ty, nx, ny, R;
    OutT* out;
    __device__ __forceinline__ InT at(int ly, int lx) const { return s[(ly + R) * W + lx + R]; }
    __device__ __forceinline__ void put(int ly, int lx, OutT v) const {
        const int gy = by0 + ly, gx = bx0 + lx;
        if (gy < ny && gx < nx) out[(size_t)gy * nx + gx] = v;
    }
};

__host__ __device__ __forceinline__ size_t f_align16(size_t b) { return (b + 15) & ~(size_t)15; }
__host__ __device__ __forceinline__ size_t f_tile_bytes(int tx, int ty, int R) {
    return f_align16((size_t)(tx + 2 * R) * (ty + 2 * R) * sizeof(InT));
}

// (ly, lx) of ring cell i around a tx x ty tile (local coords, -R based)
__device__ __forceinline__ void f_ring(int i, int tx, int ty, int R, int& ly, int& lx) {
    const int W = tx + 2 * R, nTop = R * W;
    if (i < nTop) { ly = i / W - R; lx = i % W - R; }
    else if (i < 2 * nTop) { const int j = i - nTop; ly = ty + j / W; lx = j % W - R; }
    else {
        const int j = i - 2 * nTop, nSide = ty * R, side = j / nSide, k = j % nSide;
        ly = k / R;
        lx = side == 0 ? k % R - R : tx + k % R;
    }
}

__device__ __forceinline__ void filter_base(const FKP& p) {
    const int R = p.op.R, W = p.tx + 2 * R, H = p.ty + 2 * R;
    InT* s = reinterpret_cast<InT*>(SMEM);
    const int bx0 = blockIdx.x * p.tx, by0 = blockIdx.y * p.ty;
    for (int ly = threadIdx.y; ly < H; ly += blockDim.y)
        for (int lx = threadIdx.x; lx < W; lx += blockDim.x)
            s[ly * W + lx] = fget(p.in, p.nx, p.ny, by0 + ly - R, bx0 + lx - R);
    __syncthreads();
    FCtx t{s, W, SMEM + f_tile_bytes(p.tx, p.ty, R), bx0, by0, p.tx, p.ty, p.nx, p.ny, R, p.out};
    p.op.tile(t);
}

__device__ __forceinline__ void filter_dsm(const FKP& p) {
    cg::cluster_group cl = cg::this_cluster();
    const dim3 cd = cl.dim_blocks(), ci = cl.block_index();
    const int R = p.op.R, W = p.tx + 2 * R;
    InT* s = reinterpret_cast<InT*>(SMEM);
    const int bx0 = blockIdx.x * p.tx, by0 = blockIdx.y * p.ty;
    const int cx0 = (blockIdx.x - ci.x) * p.tx, cy0 = (blockIdx.y - ci.y) * p.ty;
    const int cw = cd.x * p.tx, ch = cd.y * p.ty;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x, nthr = blockDim.x * blockDim.y;
    const int nring = 2 * R * W + 2 * p.ty * R;
    // own tile from global memory
    for (int ly = threadIdx.y; ly < p.ty; ly += blockDim.y)
        for (int lx = threadIdx.x; lx < p.tx; lx += blockDim.x)
            s[(ly + R) * W + lx + R] = fget(p.in, p.nx, p.ny, by0 + ly, bx0 + lx);
    // halo pixels outside the cluster's tiles (or outside the image) from global memory
    for (int i = tid; i < nring; i += nthr) {
        int ly, lx;
        f_ring(i, p.tx, p.ty, R, ly, lx);
        const int gy = by0 + ly, gx = bx0 + lx;
        const bool in_cluster = gx >= cx0 && gx < cx0 + cw && gy >= cy0 && gy < cy0 + ch && gx < p.nx && gy < p.ny;
        if (!in_cluster) s[(ly + R) * W + lx + R] = fget(p.in, p.nx, p.ny, gy, gx);
    }
    cl.sync();  // every block's tile is in its shared memory
    for (int i = tid; i < nring; i += nthr) {
        int ly, lx;
        f_ring(i, p.tx, p.ty, R, ly, lx);
        const int gy = by0 + ly, gx = bx0 + lx;
        const bool in_cluster = gx >= cx0 && gx < cx0 + cw && gy >= cy0 && gy < cy0 + ch && gx < p.nx && gy < p.ny;
        if (in_cluster) {
            const int ix = (gx - cx0) / p.tx, iy = (gy - cy0) / p.ty;
            const int rly = gy - (cy0 + iy * p.ty), rlx = gx - (cx0 + ix * p.tx);
            const InT* rs = cl.map_shared_rank(s, ix + iy * cd.x);
            s[(ly + R) * W + lx + R] = rs[(rly + R) * W + rlx + R];
        }
    }
    __syncthreads();
    FCtx t{s, W, SMEM + f_tile_bytes(p.tx, p.ty, R), bx0, by0, p.tx, p.ty, p.nx, p.ny, R, p.out};
    p.op.tile(t);
    cl.sync();  // neighbours may still be copying from our tile
}

struct FilterProblem {
    std::vector<InT> img;
    double rtol = 0, atol = 0;  // CPU reference tolerance per output scalar (0, 0 = exact)
    double pair_rtol = 1e-6;     // baseline vs DSM (same arithmetic, so near-exact)
};

static int filter_main(const Cfg& c, const Dev& d, const Op& op, const FilterProblem& pr,
                       void (*kbase)(const FKP), void (*kdsm)(const FKP)) {
    if (c.nx < 1 || c.ny < 1 || c.nx * c.ny > (1LL << 31)) return bad_config("nx, ny >= 1 and nx*ny <= 2^31");
    if (c.tile_x < 1 || c.tile_y < 1) return bad_config("tile_x, tile_y >= 1");
    if (c.tile_x < op.R || c.tile_y < op.R) return bad_config("tile_x and tile_y must be >= the radius (%d)", op.R);
    if (c.bx < 1 || c.by < 1 || c.bx * c.by > 1024 || (c.bx * c.by) % 32) return bad_config("bx*by must be a multiple of 32 and <= 1024");
    if (!valid_cluster(c.cluster) || c.cshape < 0 || c.cshape > 2) return bad_config("cluster 1/2/4/8/16, cshape 0..2");
    const int nx = (int)c.nx, ny = (int)c.ny, tx = (int)c.tile_x, ty = (int)c.tile_y, R = op.R;
    const size_t N = (size_t)nx * ny;
    const dim3 cd = cluster_dims(c.cluster, c.cshape);
    Launch Lb, Ld;
    Lb.block = Ld.block = dim3((unsigned)c.bx, (unsigned)c.by);
    Lb.grid = dim3((unsigned)cdiv(nx, tx), (unsigned)cdiv(ny, ty));
    Ld.grid = dim3(round_up(Lb.grid.x, cd.x), round_up(Lb.grid.y, cd.y));
    Ld.cluster = cd;
    Ld.use_cluster = true;
    Lb.smem = Ld.smem = f_tile_bytes(tx, ty, R) + op.scratch_bytes(tx, ty);
    printf("filter: radius %d, tile %dx%d (+halo %dx%d), cluster %ux%u covers %ux%u pixels\n", R, tx, ty, tx + 2 * R,
           ty + 2 * R, cd.x, cd.y, cd.x * tx, cd.y * ty);
    const double bytes = (double)N * (sizeof(InT) + sizeof(OutT));
    if (!fits_device(bytes)) return no_fit("image", bytes);
    // CPU reference: all pixels, or a sample of 65536 for big images with check=1
    const double cost = (double)N * (2 * R + 1) * (2 * R + 1);
    std::vector<long long> pix;
    if (c.check == 2 || (c.check == 1 && cost <= 1.5e9)) pix = sample_indices((long long)N, (long long)N, 1);
    else if (c.check == 1) pix = sample_indices((long long)N, 65536, (uint64_t)c.seed);
    std::vector<OutS> refs;
    std::vector<long long> sidx;
    for (long long q : pix) {
        const OutT v = op.ref(pr.img.data(), nx, ny, (int)(q / nx), (int)(q % nx));
        const OutS* vs = reinterpret_cast<const OutS*>(&v);
        for (int k = 0; k < OUT_K; ++k) {
            refs.push_back(vs[k]);
            sidx.push_back(q * OUT_K + k);
        }
    }
    DBuf<InT> din(N);
    DBuf<OutT> dout(N);
    din.up(pr.img);
    auto reset = [&] { dout.zero(); };
    auto runner = [&](void (*k)(const FKP), const Launch& L) {
        return [&, k, L] {
            FKP p{din.p, dout.p, nx, ny, tx, ty, op};
            launch(L, k, p);
            return 1;
        };
    };
    Ver vb("baseline_non_dsm_kernel"), vd("dsm_implemented_kernel");
    vb.want = c.run != 2;
    vd.want = c.run != 1;
    vb.L = Lb;
    vd.L = Ld;
    std::vector<OutT> ob;
    auto cpu_check = [&](Ver& v, const std::vector<OutT>& o) {
        if (pix.empty()) { v.cpu = "skipped (check=0)"; return; }
        const OutS* os = reinterpret_cast<const OutS*>(o.data());
        set_check(v, v.cpu, compare(os, refs.data(), (long long)refs.size(), pr.rtol, pr.atol, sidx.data()));
        if (pix.size() < N) v.cpu += " [sampled pixels]";
    };
    if (vb.want) {
        if (!prep(vb, kbase, Lb, d)) vb.skipped = true;
        else {
            time_version(vb, c, reset, runner(kbase, Lb));
            ob = dout.down();
            cpu_check(vb, ob);
        }
    }
    if (vd.want) {
        if (!prep(vd, kdsm, Ld, d)) vd.skipped = true;
        else {
            time_version(vd, c, reset, runner(kdsm, Ld));
            std::vector<OutT> od = dout.down();
            cpu_check(vd, od);
            if (!ob.empty())
                set_check(vd, vd.pair, compare(reinterpret_cast<const OutS*>(od.data()), reinterpret_cast<const OutS*>(ob.data()),
                                               (long long)(N * OUT_K), pr.pair_rtol, 0.0));
        }
    }
    return report(c, vb, vd);
}
// ===== END FILTER2D FRAMEWORK =====

__device__ void Op::tile(const FCtx& t) const {
    float4* h = reinterpret_cast<float4*>(t.scratch);  // horizontally filtered rows -R .. ty+R-1
    for (int ly = (int)threadIdx.y - R; ly < t.ty + R; ly += blockDim.y)
        for (int lx = threadIdx.x; lx < t.tx; lx += blockDim.x) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = -R; k <= R; ++k) {
                const uchar4 v = t.at(ly, lx + k);
                const float wk = w[k + R];
                a.x += wk * v.x; a.y += wk * v.y; a.z += wk * v.z; a.w += wk * v.w;
            }
            h[(ly + R) * t.tx + lx] = a;
        }
    __syncthreads();
    for (int ly = threadIdx.y; ly < t.ty; ly += blockDim.y)
        for (int lx = threadIdx.x; lx < t.tx; lx += blockDim.x) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = -R; k <= R; ++k) {
                const float4 v = h[(ly + k + R) * t.tx + lx];
                const float wk = w[k + R];
                a.x += wk * v.x; a.y += wk * v.y; a.z += wk * v.z; a.w += wk * v.w;
            }
            t.put(ly, lx, make_uchar4(g_quant(a.x), g_quant(a.y), g_quant(a.z), g_quant(a.w)));
        }
}

OutT Op::ref(const InT* img, int nx, int ny, int y, int x) const {
    float acc[4] = {0, 0, 0, 0};
    for (int i = -R; i <= R; ++i) {
        float hr[4] = {0, 0, 0, 0};
        for (int k = -R; k <= R; ++k) {
            const uchar4 v = fget(img, nx, ny, y + i, x + k);
            hr[0] += w[k + R] * v.x; hr[1] += w[k + R] * v.y; hr[2] += w[k + R] * v.z; hr[3] += w[k + R] * v.w;
        }
        for (int q = 0; q < 4; ++q) acc[q] += w[i + R] * hr[q];
    }
    return make_uchar4(g_quant(acc[0]), g_quant(acc[1]), g_quant(acc[2]), g_quant(acc[3]));
}

__global__ void __launch_bounds__(1024) baseline_non_dsm_kernel(const FKP p) { filter_base(p); }
__global__ void __launch_bounds__(1024) dsm_implemented_kernel(const FKP p) { filter_dsm(p); }

static int app_run(const Cfg& c, const Dev& d) {
    if (c.radius < 1 || c.radius > GMAX) return bad_config("radius must be 1..%d", GMAX);
    Op op;
    op.R = (int)c.radius;
    const double sigma = std::max(0.5, c.radius / 2.0);
    double sum = 0;
    for (int k = -op.R; k <= op.R; ++k) sum += std::exp(-0.5 * k * k / (sigma * sigma));
    for (int k = -op.R; k <= op.R; ++k) op.w[k + op.R] = (float)(std::exp(-0.5 * k * k / (sigma * sigma)) / sum);
    FilterProblem pr;
    const size_t N = (size_t)std::max(1LL, c.nx) * std::max(1LL, c.ny);
    pr.img.resize(N);
    for (size_t i = 0; i < N; ++i) {
        const uint64_t r = hsh(c.seed, 1, i);
        const size_t x = i % (size_t)std::max(1LL, c.nx), y = i / (size_t)std::max(1LL, c.nx);
        pr.img[i] = make_uchar4((unsigned char)((x * 7 + (r & 63)) & 255), (unsigned char)((y * 5 + ((r >> 8) & 63)) & 255),
                                (unsigned char)((r >> 16) & 255), 255);
    }
    pr.rtol = 0; pr.atol = 1;  // float rounding may move a value across .5
    return filter_main(c, d, op, pr, baseline_non_dsm_kernel, dsm_implemented_kernel);
}

// dot_product.cu - batched dot products out[b] = sum_i x[b][i] * y[b][i]
// (float, batch vectors of length n).  Each vector is split over `split`
// blocks (grid split x batch); each block reduces its chunk (float4 loads,
// warp shuffles), then the partial sums are combined:
//   baseline_non_dsm_kernel  every block adds its partial to out[b] with a
//                            global atomicAdd (split atomics per vector; out is
//                            zeroed before the launch)
//   dsm_implemented_kernel   clusters of C blocks along the split dimension:
//                            every block writes its partial into the shared
//                            memory of cluster rank 0, which adds them up in
//                            rank order after one cluster.sync and stores the
//                            result (a plain store when split == C, else one
//                            atomic per cluster: split/C atomics per vector)
// One launch each.
//
//   ./dot_product.bin n=1m batch=64 cluster=4
// Build: nvcc -O3 -std=c++17 -arch=sm_120 -o dot_product.bin dot_product.cu
#define APP_NAME "dot_product"
#define APP_DESC "batched dot products (block reduction + cross-block combine)"
#define APP_PARAMS(X)                                                              \
    X(n, 1048576, "length of every vector")                                        \
    X(batch, 64, "number of independent dot products")                            \
    X(bx, 256, "threads per block (multiple of 32)")                              \
    X(split, 0, "blocks per vector (0 = cluster); a multiple of cluster")         \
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
    const float* x;
    const float* y;
    float* out;
    long long n, chunk;  // chunk = elements per block (a multiple of 4)
    int split;
};

// partial dot product of this block's chunk, valid in thread 0
__device__ __forceinline__ float dp_block(const KP& p, float* wsum) {
    const long long row = blockIdx.y, lo = blockIdx.x * p.chunk, hi = min(p.n, lo + p.chunk);
    const float* x = p.x + row * p.n;
    const float* y = p.y + row * p.n;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    if ((p.n & 3) == 0) {  // rows are 16-byte aligned: float4 loads
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* y4 = reinterpret_cast<const float4*>(y);
        for (long long i = lo / 4 + threadIdx.x; i < hi / 4; i += blockDim.x) {
            const float4 u = __ldg(x4 + i), v = __ldg(y4 + i);
            a0 += u.x * v.x;
            a1 += u.y * v.y;
            a2 += u.z * v.z;
            a3 += u.w * v.w;
        }
    } else {
        for (long long i = lo + threadIdx.x; i < hi; i += blockDim.x) a0 += __ldg(x + i) * __ldg(y + i);
    }
    float s = (a0 + a1) + (a2 + a3);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) wsum[w] = s;
    __syncthreads();
    if (w == 0) {
        s = lane < nw ? wsum[lane] : 0.f;
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    return s;
}

__global__ void __launch_bounds__(1024) baseline_non_dsm_kernel(const KP p) {
    float* wsum = reinterpret_cast<float*>(SMEM);
    const float s = dp_block(p, wsum);
    if (threadIdx.x == 0) {
        if (p.split == 1) p.out[blockIdx.y] = s;
        else atomicAdd(&p.out[blockIdx.y], s);
    }
}

__global__ void __launch_bounds__(1024) dsm_implemented_kernel(const KP p) {
    cg::cluster_group cl = cg::this_cluster();
    float* wsum = reinterpret_cast<float*>(SMEM);
    float* part = wsum + 32;  // rank 0: one partial per cluster rank
    const int C = cl.num_blocks(), me = cl.block_rank();
    const float s = dp_block(p, wsum);
    cl.sync();  // every block of the cluster is running before DSM is written
    if (threadIdx.x == 0) *cl.map_shared_rank(&part[me], 0) = s;
    cl.sync();  // partials are in rank 0 (no DSM access after this)
    if (me == 0 && threadIdx.x == 0) {
        float t = 0.f;
        for (int q = 0; q < C; ++q) t += part[q];
        if (p.split == C) p.out[blockIdx.y] = t;
        else atomicAdd(&p.out[blockIdx.y], t);
    }
}

// |got - ref| <= rel * sum|x*y| + 1e-6 (float sums in a different order)
static Cmp dp_cmp(const float* got, const double* ref, const double* bound, long long n, double rel) {
    Cmp m;
    m.n = n;
    for (long long i = 0; i < n; ++i) {
        const double e = std::fabs((double)got[i] - ref[i]);
        if (!(e <= rel * bound[i] + 1e-6)) {
            if (m.first < 0) m.first = i;
            m.nbad++;
            m.ok = false;
        }
        m.max_abs = std::max(m.max_abs, e);
    }
    return m;
}

static int app_run(const Cfg& c, const Dev& d) {
    const long long split = c.split ? c.split : c.cluster;
    if (c.n < 1 || c.batch < 1 || c.batch > 65535) return bad_config("n >= 1, 1 <= batch <= 65535");
    if (c.bx < 32 || c.bx > 1024 || c.bx % 32) return bad_config("bx must be a multiple of 32, <= 1024");
    if (!valid_cluster(c.cluster)) return bad_config("cluster 1/2/4/8/16");
    if (split < 1 || split > 65535 || split % c.cluster) return bad_config("split must be a multiple of cluster");
    const long long n = c.n, B = c.batch, N = n * B;
    const double bytes = 8.0 * N + 4.0 * B;
    if (!fits_device(bytes)) return no_fit("vectors", bytes);
    std::vector<float> x(N), y(N);
    for (long long i = 0; i < N; ++i) {
        x[i] = 2.0f * hfloat(c.seed, 1, i) - 1.0f;
        y[i] = 2.0f * hfloat(c.seed, 2, i) - 1.0f;
    }
    const long long chunk = round_up(cdiv(n, split), 4LL);
    printf("dot: %lld vectors of %lld floats, %lld blocks per vector (%lld elements each)\n", B, n, split, chunk);
    DBuf<float> dx(N), dy(N), dout(B);
    dx.up(x);
    dy.up(y);
    KP p{dx.p, dy.p, dout.p, n, chunk, (int)split};
    Launch Lb, Ld;
    Lb.grid = Ld.grid = dim3((unsigned)split, (unsigned)B);
    Lb.block = Ld.block = dim3((unsigned)c.bx);
    Lb.smem = 32 * sizeof(float);
    Ld.smem = (32 + 16) * sizeof(float);
    Ld.cluster = dim3((unsigned)c.cluster);
    Ld.use_cluster = true;
    std::vector<double> ref, bound;
    if (c.check) {
        ref.assign(B, 0.0);
        bound.assign(B, 0.0);
        for (long long b = 0; b < B; ++b)
            for (long long i = 0; i < n; ++i) {
                const double t = (double)x[b * n + i] * y[b * n + i];
                ref[b] += t;
                bound[b] += std::fabs(t);
            }
    }
    const double rel = 1e-4;
    auto reset = [&] { dout.zero(); };
    Ver vb("baseline_non_dsm_kernel"), vd("dsm_implemented_kernel");
    vb.want = c.run != 2;
    vd.want = c.run != 1;
    std::vector<float> ob;
    run_version(vb, c, d, baseline_non_dsm_kernel, Lb, reset, [&] { launch(Lb, baseline_non_dsm_kernel, p); return 1; },
                [&] {
                    ob = dout.down();
                    if (c.check) set_check(vb, vb.cpu, dp_cmp(ob.data(), ref.data(), bound.data(), B, rel));
                    else vb.cpu = "skipped (check=0)";
                });
    run_version(vd, c, d, dsm_implemented_kernel, Ld, reset, [&] { launch(Ld, dsm_implemented_kernel, p); return 1; },
                [&] {
                    std::vector<float> od = dout.down();
                    if (c.check) set_check(vd, vd.cpu, dp_cmp(od.data(), ref.data(), bound.data(), B, rel));
                    else vd.cpu = "skipped (check=0)";
                    if (!ob.empty()) {
                        std::vector<double> obd(ob.begin(), ob.end()), bb(bound);
                        if (bb.empty()) bb.assign(B, (double)n);
                        set_check(vd, vd.pair, dp_cmp(od.data(), obd.data(), bb.data(), B, rel));
                    }
                });
    return report(c, vb, vd);
}

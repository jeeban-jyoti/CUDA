// srad.cu - Rodinia SRAD (speckle reducing anisotropic diffusion, ultrasound
// image denoising).  Every iteration:
//   1. q0^2 = var/mean^2 of the whole image (a global reduction),
//   2. diffusion coefficient c from the 4-neighbour derivatives of J,
//   3. J += lambda/4 * div(c grad J), using c of the cell and its S/E neighbours.
//
//   baseline_non_dsm_kernel  phase 0: per-block partial sums -> global atomics;
//                            phase 1: per-block tile + 2-cell ghost zone, steps
//                            2 and 3 in shared memory (ghost cells recomputed)
//   dsm_implemented_kernel   phase 0: the blocks of a cluster add their partial
//                            sums through DSM, one global atomic per cluster;
//                            phase 1: cluster-level tile, the halos of J (before
//                            step 2) and of c (before step 3) between blocks are
//                            read from the neighbours' shared memory
// Each iteration is two launches (phase 0, then phase 1) of the same kernel.
//
//   ./srad.bin nx=4096 ny=4096 iters=20 tile_x=64 tile_y=32 cluster=4
// Build: nvcc -O3 -std=c++17 -arch=sm_120 -o srad.bin srad.cu
#define APP_NAME "srad"
#define APP_DESC "Rodinia SRAD v2 anisotropic diffusion (reduction + 2-stage stencil per iteration)"
#define APP_PARAMS(X)                                                              \
    X(nx, 4096, "image width")                                                     \
    X(ny, 4096, "image height")                                                    \
    X(iters, 20, "SRAD iterations")                                                \
    X(steps, 1, "iterations per launch: must be 1 (every iteration needs a global reduction)") \
    X(tile_x, 64, "pixels per block in x")                                         \
    X(tile_y, 32, "pixels per block in y")                                         \
    X(bx, 32, "threads per block in x")                                            \
    X(by, 8, "threads per block in y")                                             \
    X(lambda, 500, "diffusion rate x1000 (500 = 0.5, as in Rodinia)")              \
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

typedef float CellT;
#define NF 2  // J (image), c (diffusion coefficient)
#define NA 0
#define BCMODE BC_CLAMP

struct Op {
    float lambda, q0;   // q0 = q0^2 of the current iteration
    double* stats;      // [2*iters]: sum and sum of squares of J per iteration
    double ncells;
    int it, phase, host;
    __device__ void prologue() {  // q0^2 from the reduction of this iteration
        if (!host) {
            const double mean = stats[2 * it] / ncells;
            const double var = stats[2 * it + 1] / ncells - mean * mean;
            q0 = (float)(var / (mean * mean));
        }
    }
    __host__ __device__ CellT bc(int) const { return 0.0f; }
    template <class A>
    __host__ __device__ void update(const A& a, int t, CellT* o) const {
        const float J = a(0, 0, 0);
        const float dN = a(0, -1, 0) - J, dS = a(0, 1, 0) - J, dW = a(0, 0, -1) - J, dE = a(0, 0, 1) - J;
        if ((t & 1) == 0) {  // diffusion coefficient
            const float G2 = (dN * dN + dS * dS + dW * dW + dE * dE) / (J * J);
            const float L = (dN + dS + dW + dE) / J;
            const float num = 0.5f * G2 - (1.0f / 16.0f) * (L * L);
            float den = 1.0f + 0.25f * L;
            const float qsqr = num / (den * den);
            den = (qsqr - q0) / (q0 * (1.0f + q0));
            float cc = 1.0f / (1.0f + den);
            cc = cc < 0.0f ? 0.0f : (cc > 1.0f ? 1.0f : cc);
            o[0] = J;
            o[1] = cc;
        } else {  // image update
            const float cN = a(1, 0, 0), cS = a(1, 1, 0), cE = a(1, 0, 1);
            const float D = cN * dN + cS * dS + cN * dW + cE * dE;
            o[0] = J + 0.25f * lambda * D;
            o[1] = cN;
        }
    }
};

// ===== BEGIN STENCIL2D FRAMEWORK =====
// 2-D iterative stencil with temporal blocking, shared by the stencil apps
// (edit tools/stencil2d.inc, then run tools/sync_harness.py).
// The app defines before this block: CellT (cell type), NF (fields per cell),
// NA (read-only aux fields), BCMODE (BC_CONST / BC_CLAMP / BC_PERIODIC) and
// struct Op { CellT bc(int f) const; template <class A> void update(const A& a, int t, CellT* out) const; }.
// update() computes the NF new values of one cell from a(f, dy, dx) (field f of
// the neighbour at dy, dx, |dy|,|dx| <= radius) and a.aux(k); t is the global
// time step.
//
// Baseline (no clusters): every block owns a tile of tx x ty cells and loads it
// with a ghost zone of G = radius*S cells on every side (S = time steps per
// launch).  It then runs S steps in shared memory on a shrinking region, the
// trapezoid of Rodinia hotspot/pathfinder.  The ghost cells are recomputed
// redundantly by the neighbouring blocks.
// DSM: the cluster (CX x CY blocks) acts like one large tile.  Only the
// cluster's outer edge has a ghost zone of G cells; it is owned by the edge
// blocks.  After every step each block copies the radius-wide ring around its
// own region from its neighbours' shared memory (cluster.map_shared_rank), so
// the blocks inside a cluster never load or recompute each other's cells.
// Optional hooks of Op: `__device__ void prologue()` runs once per thread at
// the start of each launch (on a private copy of Op), and the host-side
// StencilProblem hooks below let an app add launches (e.g. a reduction)
// before every stencil launch.
#include <functional>
#include <type_traits>
enum { BC_CONST = 0, BC_CLAMP = 1, BC_PERIODIC = 2 };
#define NA_ARR (NA > 0 ? NA : 1)
template <class T, class = void>
struct st_has_prologue : std::false_type {};
template <class T>
struct st_has_prologue<T, decltype(std::declval<T&>().prologue(), void())> : std::true_type {};
template <class T>
__device__ __forceinline__ void st_prologue(T& o) {
    if constexpr (st_has_prologue<T>::value) o.prologue();
}

struct KP {
    const CellT* in[NF];
    CellT* out[NF];
    const CellT* aux[NA_ARR];
    int nx, ny, tx, ty;  // domain and tile size (cells)
    int R, S, t0;        // radius, steps in this launch, first global step
    Op op;
};

__host__ __device__ __forceinline__ int st_wrap(int v, int n) {
    v %= n;
    return v < 0 ? v + n : v;
}
__host__ __device__ __forceinline__ int st_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Neighbour access for one cell held in shared memory.
struct DevNb {
    const CellT* buf;   // field 0 of the current buffer set
    const CellT* auxb;  // aux field 0
    int fsz, idx, stride, gy, gx, nx, ny;
    bool edge;          // within radius of the domain edge: reads are redirected
    const Op& op;
    __device__ __forceinline__ CellT operator()(int f, int dy, int dx) const {
        if (BCMODE != BC_PERIODIC && edge) {
            int y = gy + dy, x = gx + dx;
            if (BCMODE == BC_CONST) {
                if (y < 0 || y >= ny || x < 0 || x >= nx) return op.bc(f);
            } else {
                y = st_clampi(y, 0, ny - 1);
                x = st_clampi(x, 0, nx - 1);
            }
            return buf[f * fsz + idx + (y - gy) * stride + (x - gx)];
        }
        return buf[f * fsz + idx + dy * stride + dx];
    }
    __device__ __forceinline__ CellT aux(int k) const { return auxb[k * fsz + idx]; }
};

__device__ __forceinline__ void st_load_cell(const KP& p, CellT* buf, CellT* aux, int fsz, int li, int gy, int gx) {
    if (BCMODE == BC_PERIODIC) {
        gy = st_wrap(gy, p.ny);
        gx = st_wrap(gx, p.nx);
    } else if (gy < 0 || gy >= p.ny || gx < 0 || gx >= p.nx) {
        return;  // outside the domain: never read (reads are redirected)
    }
    const size_t g = (size_t)gy * p.nx + gx;
#pragma unroll
    for (int f = 0; f < NF; ++f) buf[f * fsz + li] = p.in[f][g];
#pragma unroll
    for (int k = 0; k < NA; ++k) aux[k * fsz + li] = p.aux[k][g];
}

// ---------------------------------------------------------------------------
// Baseline body: per-block trapezoid with a ghost zone of G = R*S cells.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void stencil_base(const KP& p) {
    Op op = p.op;
    st_prologue(op);
    const int G = p.R * p.S;
    const int W = p.tx + 2 * G, H = p.ty + 2 * G, fsz = W * H;
    CellT* bufA = reinterpret_cast<CellT*>(SMEM);
    CellT* bufB = bufA + NF * fsz;
    CellT* aux = bufB + NF * fsz;
    const int x0 = blockIdx.x * p.tx - G, y0 = blockIdx.y * p.ty - G;  // global coords of local (0,0)
    for (int ly = threadIdx.y; ly < H; ly += blockDim.y)
        for (int lx = threadIdx.x; lx < W; lx += blockDim.x) st_load_cell(p, bufA, aux, fsz, ly * W + lx, y0 + ly, x0 + lx);
    __syncthreads();
    CellT* cur = bufA;
    CellT* nxt = bufB;
    for (int s = 0; s < p.S; ++s) {
        const int lo = p.R * (s + 1);
        for (int ly = lo + threadIdx.y; ly < H - lo; ly += blockDim.y) {
            const int gy = y0 + ly;
            for (int lx = lo + threadIdx.x; lx < W - lo; lx += blockDim.x) {
                const int gx = x0 + lx;
                if (BCMODE != BC_PERIODIC && (gy < 0 || gy >= p.ny || gx < 0 || gx >= p.nx)) continue;
                const int li = ly * W + lx;
                const bool edge = BCMODE != BC_PERIODIC && (gy < p.R || gy >= p.ny - p.R || gx < p.R || gx >= p.nx - p.R);
                DevNb a{cur, aux, fsz, li, W, gy, gx, p.nx, p.ny, edge, op};
                CellT o[NF];
                op.update(a, p.t0 + s, o);
#pragma unroll
                for (int f = 0; f < NF; ++f) nxt[f * fsz + li] = o[f];
            }
        }
        __syncthreads();
        CellT* t = cur;
        cur = nxt;
        nxt = t;
    }
    for (int ly = G + threadIdx.y; ly < G + p.ty; ly += blockDim.y) {
        const int gy = y0 + ly;
        if (gy >= p.ny) continue;
        for (int lx = G + threadIdx.x; lx < G + p.tx; lx += blockDim.x) {
            const int gx = x0 + lx;
            if (gx >= p.nx) continue;
            const size_t g = (size_t)gy * p.nx + gx;
#pragma unroll
            for (int f = 0; f < NF; ++f) p.out[f][g] = cur[f * fsz + ly * W + lx];
        }
    }
}

// ---------------------------------------------------------------------------
// DSM body: cluster-level trapezoid, ring exchange through DSM every step.
// ---------------------------------------------------------------------------
struct StGeo {  // geometry of one block inside its cluster
    int CX, CY, R, G, WB, HB, fsz;
    int cx0, cy0, cw, ch;   // cluster tile origin and size (global cells)
    int ox0, oy0, OW, OH;   // own region origin and size
};
__device__ __forceinline__ StGeo st_geo(const KP& p, const dim3& cd, const dim3& ci) {
    StGeo g;
    g.CX = cd.x; g.CY = cd.y; g.R = p.R; g.G = p.R * p.S;
    g.WB = p.tx + (g.CX == 1 ? 2 * g.G : g.G) + 2 * g.R;
    g.HB = p.ty + (g.CY == 1 ? 2 * g.G : g.G) + 2 * g.R;
    g.fsz = g.WB * g.HB;
    g.cx0 = (blockIdx.x - ci.x) * p.tx;
    g.cy0 = (blockIdx.y - ci.y) * p.ty;
    g.cw = g.CX * p.tx;
    g.ch = g.CY * p.ty;
    const int bx0 = blockIdx.x * p.tx, by0 = blockIdx.y * p.ty;
    g.ox0 = bx0 - (ci.x == 0 ? g.G : 0);
    g.oy0 = by0 - (ci.y == 0 ? g.G : 0);
    g.OW = p.tx + (ci.x == 0 ? g.G : 0) + ((int)ci.x == g.CX - 1 ? g.G : 0);
    g.OH = p.ty + (ci.y == 0 ? g.G : 0) + ((int)ci.y == g.CY - 1 ? g.G : 0);
    return g;
}
// Copies the R-wide ring around the own region of `local` from the owners'
// buffers at the same offset (remote shared memory).
__device__ __forceinline__ void st_fill_ring(const KP& p, const StGeo& g, CellT* local, cg::cluster_group& cl) {
    const int R = g.R, RW = g.OW + 2 * R;
    const int nTop = R * RW, nSide = g.OH * R, total = 2 * nTop + 2 * nSide;
    const int nthr = blockDim.x * blockDim.y, tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (int i = tid; i < total; i += nthr) {
        int ly, lx;
        if (i < nTop) { ly = i / RW; lx = i % RW; }
        else if (i < 2 * nTop) { const int j = i - nTop; ly = R + g.OH + j / RW; lx = j % RW; }
        else {
            const int j = i - 2 * nTop, side = j / nSide, k = j % nSide;
            ly = R + k / R;
            lx = side == 0 ? k % R : R + g.OW + k % R;
        }
        const int gy = g.oy0 - R + ly, gx = g.ox0 - R + lx;
        if (gx < g.cx0 - g.G || gx >= g.cx0 + g.cw + g.G || gy < g.cy0 - g.G || gy >= g.cy0 + g.ch + g.G) continue;
        if (BCMODE != BC_PERIODIC && (gy < 0 || gy >= p.ny || gx < 0 || gx >= p.nx)) continue;
        const int dx = gx - g.cx0, dy = gy - g.cy0;
        const int ix = dx < 0 ? 0 : min(dx / p.tx, g.CX - 1);
        const int iy = dy < 0 ? 0 : min(dy / p.ty, g.CY - 1);
        const int oox0 = g.cx0 + ix * p.tx - (ix == 0 ? g.G : 0);
        const int ooy0 = g.cy0 + iy * p.ty - (iy == 0 ? g.G : 0);
        const int ridx = (gy - ooy0 + R) * g.WB + (gx - oox0 + R);
        const CellT* rb = cl.map_shared_rank(local, ix + iy * g.CX);
        const int li = ly * g.WB + lx;
#pragma unroll
        for (int f = 0; f < NF; ++f) local[f * g.fsz + li] = rb[f * g.fsz + ridx];
    }
}

__device__ __forceinline__ void stencil_dsm(const KP& p) {
    Op op = p.op;
    st_prologue(op);
    cg::cluster_group cl = cg::this_cluster();
    const StGeo g = st_geo(p, cl.dim_blocks(), cl.block_index());
    const int R = g.R, fsz = g.fsz;
    CellT* bufA = reinterpret_cast<CellT*>(SMEM);
    CellT* bufB = bufA + NF * fsz;
    CellT* aux = bufB + NF * fsz;
    // own region (tile + the cluster ghost zone on outer sides) from global memory
    for (int ly = threadIdx.y; ly < g.OH; ly += blockDim.y)
        for (int lx = threadIdx.x; lx < g.OW; lx += blockDim.x)
            st_load_cell(p, bufA, aux, fsz, (ly + R) * g.WB + lx + R, g.oy0 + ly, g.ox0 + lx);
    cl.sync();
    st_fill_ring(p, g, bufA, cl);
    __syncthreads();
    CellT* cur = bufA;
    CellT* nxt = bufB;
    for (int s = 0; s < p.S; ++s) {
        const int e = g.G - R * (s + 1);  // cells still valid after this step: within e of the cluster tile
        const int xa = max(g.ox0, g.cx0 - e), xb = min(g.ox0 + g.OW, g.cx0 + g.cw + e);
        const int ya = max(g.oy0, g.cy0 - e), yb = min(g.oy0 + g.OH, g.cy0 + g.ch + e);
        for (int gy = ya + threadIdx.y; gy < yb; gy += blockDim.y) {
            for (int gx = xa + threadIdx.x; gx < xb; gx += blockDim.x) {
                if (BCMODE != BC_PERIODIC && (gy < 0 || gy >= p.ny || gx < 0 || gx >= p.nx)) continue;
                const int li = (gy - g.oy0 + R) * g.WB + (gx - g.ox0 + R);
                const bool edge = BCMODE != BC_PERIODIC && (gy < p.R || gy >= p.ny - p.R || gx < p.R || gx >= p.nx - p.R);
                DevNb a{cur, aux, fsz, li, g.WB, gy, gx, p.nx, p.ny, edge, op};
                CellT o[NF];
                op.update(a, p.t0 + s, o);
#pragma unroll
                for (int f = 0; f < NF; ++f) nxt[f * fsz + li] = o[f];
            }
        }
        cl.sync();  // every block finished step s (and its reads of the ring)
        if (s + 1 < p.S) {
            st_fill_ring(p, g, nxt, cl);
            __syncthreads();
        }
        CellT* t = cur;
        cur = nxt;
        nxt = t;
    }
    // No remote access after the last cl.sync(), so blocks may exit freely.
    const int bx0 = blockIdx.x * p.tx, by0 = blockIdx.y * p.ty;
    for (int y = threadIdx.y; y < p.ty; y += blockDim.y) {
        const int gy = by0 + y;
        if (gy >= p.ny) continue;
        for (int x = threadIdx.x; x < p.tx; x += blockDim.x) {
            const int gx = bx0 + x;
            if (gx >= p.nx) continue;
            const int li = (gy - g.oy0 + R) * g.WB + (gx - g.ox0 + R);
            const size_t gi = (size_t)gy * p.nx + gx;
#pragma unroll
            for (int f = 0; f < NF; ++f) p.out[f][gi] = cur[f * fsz + li];
        }
    }
}

// ---------------------------------------------------------------------------
// Host side: CPU reference and the driver that runs and checks both versions.
// ---------------------------------------------------------------------------
struct HostNb {
    const CellT* const* f;    // NF fields (full grid)
    const CellT* const* auxf; // NA aux fields
    int y, x, nx, ny;
    const Op& op;
    __host__ __device__ CellT operator()(int fi, int dy, int dx) const {
        int yy = y + dy, xx = x + dx;
        if (BCMODE == BC_PERIODIC) {
            yy = st_wrap(yy, ny);
            xx = st_wrap(xx, nx);
        } else if (BCMODE == BC_CLAMP) {
            yy = st_clampi(yy, 0, ny - 1);
            xx = st_clampi(xx, 0, nx - 1);
        } else if (yy < 0 || yy >= ny || xx < 0 || xx >= nx) {
            return op.bc(fi);
        }
        return f[fi][(size_t)yy * nx + xx];
    }
    __host__ __device__ CellT aux(int k) const { return auxf[k][(size_t)y * nx + x]; }
};

struct StencilProblem {
    std::vector<std::vector<CellT>> f;    // NF initial fields, nx*ny each
    std::vector<std::vector<CellT>> aux;  // NA read-only fields
    int R = 1;                            // stencil radius
    double rtol = 1e-4, atol = 1e-5;      // CPU reference tolerance (0, 0 = exact)
    double pair_rtol = 1e-5, pair_atol = 1e-6;
    int sub = 1;  // stencil steps per app iteration (iters and steps count app iterations)
    // before every stencil launch (it = app iteration of its first step): may
    // change p and launch more kernels; returns the number of extra launches
    std::function<int(KP& p, const Launch& L, void (*k)(const KP), long long it)> before_launch;
    std::function<void()> on_reset;  // extra (untimed) reset before each run
    // CPU reference: called at the start of every app iteration
    std::function<void(long long it, const std::vector<std::vector<CellT>>& f, Op& op)> cpu_iteration;
};

static void stencil_cpu(const Cfg& c, const Op& op0, const StencilProblem& pr, std::vector<std::vector<CellT>>& out) {
    const int nx = (int)c.nx, ny = (int)c.ny;
    Op op = op0;
    std::vector<std::vector<CellT>> a = pr.f, b = pr.f;
    const CellT* auxp[NA_ARR] = {nullptr};
    for (int k = 0; k < NA; ++k) auxp[k] = pr.aux[k].data();
    for (long long t = 0; t < c.iters * pr.sub; ++t) {
        if (pr.cpu_iteration && t % pr.sub == 0) pr.cpu_iteration(t / pr.sub, a, op);
        const CellT* fp[NF];
        for (int f = 0; f < NF; ++f) fp[f] = a[f].data();
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                HostNb nb{fp, auxp, y, x, nx, ny, op};
                CellT o[NF];
                op.update(nb, (int)t, o);
                for (int f = 0; f < NF; ++f) b[f][(size_t)y * nx + x] = o[f];
            }
        std::swap(a, b);
    }
    out = a;
}

static int stencil_main(const Cfg& c, const Dev& d, const Op& op, const StencilProblem& pr,
                        void (*kbase)(const KP), void (*kdsm)(const KP)) {
    if (c.nx < 1 || c.ny < 1 || c.nx * c.ny > (1LL << 31)) return bad_config("nx, ny >= 1 and nx*ny <= 2^31");
    if (c.iters < 1 || c.steps < 1) return bad_config("iters and steps must be >= 1");
    if (c.tile_x < pr.R || c.tile_y < pr.R) return bad_config("tile_x and tile_y must be >= the radius (%d)", pr.R);
    if (c.bx < 1 || c.by < 1 || c.bx * c.by > 1024 || (c.bx * c.by) % 32) return bad_config("bx*by must be a multiple of 32 and <= 1024");
    if (!valid_cluster(c.cluster)) return bad_config("cluster must be 1, 2, 4, 8 or 16");
    if (c.cshape < 0 || c.cshape > 2) return bad_config("cshape must be 0, 1 or 2");
    const int nx = (int)c.nx, ny = (int)c.ny, tx = (int)c.tile_x, ty = (int)c.tile_y, R = pr.R;
    const long long total_steps = c.iters * pr.sub;
    const int S = (int)std::min(c.steps, c.iters) * pr.sub, G = R * S;
    const size_t N = (size_t)nx * ny;
    const dim3 cd = cluster_dims(c.cluster, c.cshape);
    const dim3 blk((unsigned)c.bx, (unsigned)c.by);
    Launch Lb, Ld;
    Lb.grid = dim3((unsigned)cdiv(nx, tx), (unsigned)cdiv(ny, ty));
    Lb.block = blk;
    Lb.smem = (size_t)(2 * NF + NA) * (tx + 2 * G) * (ty + 2 * G) * sizeof(CellT);
    Ld.grid = dim3(round_up(Lb.grid.x, cd.x), round_up(Lb.grid.y, cd.y));
    Ld.block = blk;
    Ld.cluster = cd;
    Ld.use_cluster = true;
    const int WB = tx + (cd.x == 1 ? 2 * G : G) + 2 * R, HB = ty + (cd.y == 1 ? 2 * G : G) + 2 * R;
    Ld.smem = (size_t)(2 * NF + NA) * WB * HB * sizeof(CellT);
    printf("stencil: radius %d, %d steps per launch (ghost zone %d), %lld launches; cluster %ux%u covers %ux%u cells\n",
           R, S, G, cdiv(total_steps, S), cd.x, cd.y, cd.x * tx, cd.y * ty);
    const double bytes = (double)(2 * NF + NA) * N * sizeof(CellT);
    if (!fits_device(bytes)) return no_fit("fields", bytes);

    // CPU reference
    std::vector<std::vector<CellT>> ref;
    const double cost = (double)N * total_steps * NF;
    const bool do_ref = c.check == 2 || (c.check == 1 && cost <= 2.5e9);
    if (do_ref) stencil_cpu(c, op, pr, ref);

    DBuf<CellT> A(NF * N), B(NF * N), X(std::max<size_t>(NA * N, 1));
    for (int k = 0; k < NA; ++k) CK(cudaMemcpy(X.p + k * N, pr.aux[k].data(), N * sizeof(CellT), cudaMemcpyHostToDevice));
    std::vector<CellT> init(NF * N);
    for (int f = 0; f < NF; ++f) std::copy(pr.f[f].begin(), pr.f[f].end(), init.begin() + f * N);
    CellT* result = nullptr;
    auto reset = [&] {
        A.up(init);
        if (pr.on_reset) pr.on_reset();
    };
    auto make_run = [&](void (*k)(const KP), const Launch& L) {
        return [&, k, L] {
            CellT* cur = A.p;
            CellT* oth = B.p;
            int nl = 0;
            for (long long t0 = 0; t0 < total_steps; t0 += S) {
                KP p;
                for (int f = 0; f < NF; ++f) {
                    p.in[f] = cur + f * N;
                    p.out[f] = oth + f * N;
                }
                for (int a = 0; a < NA_ARR; ++a) p.aux[a] = X.p + (NA > 0 ? a * N : 0);
                p.nx = nx; p.ny = ny; p.tx = tx; p.ty = ty;
                p.R = R; p.S = (int)std::min<long long>(S, total_steps - t0); p.t0 = (int)t0;
                p.op = op;
                if (pr.before_launch) nl += pr.before_launch(p, L, k, t0 / pr.sub);
                launch(L, k, p);
                std::swap(cur, oth);
                ++nl;
            }
            result = cur;
            return nl;
        };
    };
    auto fetch = [&] {
        std::vector<CellT> h(NF * N);
        CK(cudaMemcpy(h.data(), result, NF * N * sizeof(CellT), cudaMemcpyDeviceToHost));
        return h;
    };
    std::vector<CellT> refflat;
    if (do_ref) {
        refflat.resize(NF * N);
        for (int f = 0; f < NF; ++f) std::copy(ref[f].begin(), ref[f].end(), refflat.begin() + f * N);
    }
    Ver vb("baseline_non_dsm_kernel"), vd("dsm_implemented_kernel");
    vb.want = c.run != 2;
    vd.want = c.run != 1;
    vb.L = Lb;
    vd.L = Ld;
    std::vector<CellT> outb;
    if (vb.want) {
        if (!prep(vb, kbase, Lb, d)) vb.skipped = true;
        else {
            time_version(vb, c, reset, make_run(kbase, Lb));
            outb = fetch();
            if (do_ref) set_check(vb, vb.cpu, compare(outb.data(), refflat.data(), (long long)(NF * N), pr.rtol, pr.atol));
            else vb.cpu = "skipped (check=0, or too big for check=1; check=2 forces it)";
        }
    }
    if (vd.want) {
        if (!prep(vd, kdsm, Ld, d)) vd.skipped = true;
        else {
            time_version(vd, c, reset, make_run(kdsm, Ld));
            std::vector<CellT> outd = fetch();
            if (do_ref) set_check(vd, vd.cpu, compare(outd.data(), refflat.data(), (long long)(NF * N), pr.rtol, pr.atol));
            else vd.cpu = "skipped (check=0, or too big for check=1; check=2 forces it)";
            if (!outb.empty()) set_check(vd, vd.pair, compare(outd.data(), outb.data(), (long long)(NF * N), pr.pair_rtol, pr.pair_atol));
        }
    }
    return report(c, vb, vd);
}
// ===== END STENCIL2D FRAMEWORK =====

// Partial sums of J over this block's tile; thread 0 gets the block totals.
__device__ __forceinline__ void srad_block_sums(const KP& p, double* ws, double& s, double& s2) {
    float a = 0.f, a2 = 0.f;
    const int y0 = blockIdx.y * p.ty, x0 = blockIdx.x * p.tx;
    for (int y = threadIdx.y; y < p.ty; y += blockDim.y) {
        const int gy = y0 + y;
        if (gy >= p.ny) break;
        for (int x = threadIdx.x; x < p.tx; x += blockDim.x) {
            const int gx = x0 + x;
            if (gx >= p.nx) break;
            const float v = p.in[0][(size_t)gy * p.nx + gx];
            a += v;
            a2 += v * v;
        }
    }
    double d = a, d2 = a2;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        d += __shfl_down_sync(0xffffffffu, d, o);
        d2 += __shfl_down_sync(0xffffffffu, d2, o);
    }
    const int tid = threadIdx.y * blockDim.x + threadIdx.x, nw = (blockDim.x * blockDim.y) / 32;
    if ((tid & 31) == 0) {
        ws[2 * (tid >> 5)] = d;
        ws[2 * (tid >> 5) + 1] = d2;
    }
    __syncthreads();
    s = s2 = 0;
    if (tid == 0)
        for (int w = 0; w < nw; ++w) {
            s += ws[2 * w];
            s2 += ws[2 * w + 1];
        }
}

__global__ void __launch_bounds__(1024) baseline_non_dsm_kernel(const KP p) {
    if (p.op.phase == 0) {
        double* ws = reinterpret_cast<double*>(SMEM);
        double s, s2;
        srad_block_sums(p, ws, s, s2);
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            atomicAdd(&p.op.stats[2 * p.op.it], s);
            atomicAdd(&p.op.stats[2 * p.op.it + 1], s2);
        }
        return;
    }
    stencil_base(p);
}

__global__ void __launch_bounds__(1024) dsm_implemented_kernel(const KP p) {
    if (p.op.phase == 0) {
        cg::cluster_group cl = cg::this_cluster();
        double* ws = reinterpret_cast<double*>(SMEM);
        const int slot = 2 * 32;  // after the per-warp partials
        double s, s2;
        srad_block_sums(p, ws, s, s2);
        const bool t0 = threadIdx.x == 0 && threadIdx.y == 0;
        if (t0) {
            ws[slot] = s;
            ws[slot + 1] = s2;
        }
        cl.sync();
        if (t0 && cl.block_rank() == 0) {  // one atomic per cluster
            double cs = 0, cs2 = 0;
            for (unsigned r = 0; r < cl.num_blocks(); ++r) {
                const double* rs = cl.map_shared_rank(ws, r);
                cs += rs[slot];
                cs2 += rs[slot + 1];
            }
            atomicAdd(&p.op.stats[2 * p.op.it], cs);
            atomicAdd(&p.op.stats[2 * p.op.it + 1], cs2);
        }
        cl.sync();  // keep every block's partial alive until rank 0 has read it
        return;
    }
    stencil_dsm(p);
}

static int app_run(const Cfg& c, const Dev& d) {
    if (c.steps != 1) return bad_config("steps must be 1 for srad (each iteration needs the global q0 reduction)");
    if (c.iters < 1) return bad_config("iters must be >= 1");
    const long long nx = std::max(1LL, c.nx), ny = std::max(1LL, c.ny);
    const size_t N = (size_t)nx * ny;
    Op op;
    op.lambda = (float)c.lambda / 1000.0f;
    op.q0 = 0;
    op.ncells = (double)N;
    op.it = 0;
    op.phase = 1;
    op.host = 0;
    DBuf<double> stats(2 * (size_t)c.iters);
    op.stats = stats.p;
    StencilProblem pr;
    pr.R = 1;
    pr.sub = 2;
    pr.f.assign(NF, std::vector<CellT>(N, 0.0f));
    for (long long y = 0; y < ny; ++y)
        for (long long x = 0; x < nx; ++x) {
            const float I = 128.0f + 60.0f * std::sin(x / 17.0f) * std::cos(y / 23.0f) + 60.0f * (hfloat(c.seed, 1, y * nx + x) - 0.5f);
            pr.f[0][(size_t)y * nx + x] = std::exp(I / 255.0f);
        }
    pr.before_launch = [&](KP& p, const Launch& L, void (*k)(const KP), long long it) {
        p.op.it = (int)it;
        KP q = p;
        q.op.phase = 0;
        launch(L, k, q);
        p.op.phase = 1;
        return 1;
    };
    pr.on_reset = [&] { stats.zero(); };
    pr.cpu_iteration = [&](long long, const std::vector<std::vector<CellT>>& f, Op& o) {
        double s = 0, s2 = 0;
        for (float v : f[0]) {
            s += v;
            s2 += (double)v * v;
        }
        const double mean = s / (double)N, var = s2 / (double)N - mean * mean;
        o.q0 = (float)(var / (mean * mean));
        o.host = 1;
    };
    pr.rtol = 1e-4; pr.atol = 1e-5;
    pr.pair_rtol = 1e-5; pr.pair_atol = 1e-6;
    return stencil_main(c, d, op, pr, baseline_non_dsm_kernel, dsm_implemented_kernel);
}

// lavamd.cu - Rodinia lavaMD: particles in a boxes^3 grid of boxes, every
// particle interacts with all particles of its own box and the (up to) 26
// neighbouring boxes:
//   r2 = rA.v + rB.v - rA.r . rB.r,  vij = exp(-a2 r2),  fs = 2 vij
//   fA.v += qB vij,  fA.xyz += qB fs (rA.r - rB.r)
// One block per home box (3-D grid): the home box sits in shared memory, the
// 27 boxes are staged one after another into a shared buffer.
//   baseline_non_dsm_kernel  every neighbour box is read from global memory
//                            (each box is loaded by 27 blocks)
//   dsm_implemented_kernel   3-D clusters of boxes (cshape=3: 2x2x2 for
//                            cluster=8): a neighbour box that belongs to the
//                            cluster is copied from that block's shared memory,
//                            only the others come from global memory
// Same arithmetic order in both (bit-identical); one launch.
//
//   ./lavamd.bin boxes=16 ppb=100 cluster=8 cshape=3
// Build: nvcc -O3 -std=c++17 -arch=sm_120 -o lavamd.bin lavamd.cu
#define APP_NAME "lavamd"
#define APP_DESC "Rodinia lavaMD particle potential (27-box neighbourhoods)"
#define APP_PARAMS(X)                                                              \
    X(boxes, 16, "boxes per dimension (boxes^3 boxes)")                            \
    X(ppb, 100, "particles per box (Rodinia: 100)")                                \
    X(bx, 128, "threads per block (multiple of 32)")                              \
    X(alpha, 500, "alpha of the potential x1000 (500 = 0.5, as in Rodinia)")     \
    X(cluster, 8, "blocks (boxes) per cluster for the DSM kernel (1, 2, 4, 8, 16)") \
    X(cshape, 3, "cluster shape: 3 3-D (2x1x1, 2x2x1, 2x2x2, 4x2x2), 0 2-D, 1 x, 2 y")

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
    const float4* rv;  // v, x, y, z per particle (box-major)
    const float* qv;
    float4* fv;
    int nb, ppb;  // boxes per dimension, particles per box
    float a2;
};
// shared memory: home box r, q | staging r, q
static size_t lv_smem(int ppb) { return (size_t)ppb * 2 * (sizeof(float4) + sizeof(float)) + 16; }
struct LvS {
    float4 *hr, *sr;
    float *hq, *sq;
};
__device__ __forceinline__ LvS lv_ptrs(int ppb) {
    LvS s;
    s.hr = reinterpret_cast<float4*>(SMEM);
    s.sr = s.hr + ppb;
    s.hq = reinterpret_cast<float*>(s.sr + ppb);
    s.sq = s.hq + ppb;
    return s;
}
__device__ __forceinline__ void lv_load(const KP& p, int box, float4* r, float* q) {
    for (int k = threadIdx.x; k < p.ppb; k += blockDim.x) {
        r[k] = __ldg(p.rv + (size_t)box * p.ppb + k);
        q[k] = __ldg(p.qv + (size_t)box * p.ppb + k);
    }
}
// adds the interactions of the home particles with the staged box to f (one
// accumulator per home particle a thread owns: k = threadIdx.x + m*blockDim.x)
#define LV_MAXP 8
__device__ __forceinline__ void lv_interact(const KP& p, const LvS& s, float4* f) {
#pragma unroll
    for (int m = 0; m < LV_MAXP; ++m) {
        const int k = threadIdx.x + m * blockDim.x;
        if (k >= p.ppb) break;
        const float4 a = s.hr[k];
        float4 acc = f[m];
        for (int j = 0; j < p.ppb; ++j) {
            const float4 b = s.sr[j];
            const float r2 = a.x + b.x - (a.y * b.y + a.z * b.z + a.w * b.w);
            const float vij = expf(-p.a2 * r2), fs = 2.f * vij, qb = s.sq[j];
            acc.x += qb * vij;
            acc.y += qb * (fs * (a.y - b.y));
            acc.z += qb * (fs * (a.z - b.z));
            acc.w += qb * (fs * (a.w - b.w));
        }
        f[m] = acc;
    }
}
__device__ __forceinline__ void lv_store(const KP& p, int box, const float4* f) {
#pragma unroll
    for (int m = 0; m < LV_MAXP; ++m) {
        const int k = threadIdx.x + m * blockDim.x;
        if (k < p.ppb) p.fv[(size_t)box * p.ppb + k] = f[m];
    }
}

__global__ void __launch_bounds__(1024) baseline_non_dsm_kernel(const KP p) {
    const LvS s = lv_ptrs(p.ppb);
    const int x = blockIdx.x, y = blockIdx.y, z = blockIdx.z, nb = p.nb, home = (z * nb + y) * nb + x;
    float4 f[LV_MAXP];
#pragma unroll
    for (int m = 0; m < LV_MAXP; ++m) f[m] = make_float4(0.f, 0.f, 0.f, 0.f);
    lv_load(p, home, s.hr, s.hq);
    for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const int X = x + dx, Y = y + dy, Z = z + dz;
                if (X < 0 || Y < 0 || Z < 0 || X >= nb || Y >= nb || Z >= nb) continue;
                __syncthreads();
                lv_load(p, (Z * nb + Y) * nb + X, s.sr, s.sq);
                __syncthreads();
                lv_interact(p, s, f);
            }
    lv_store(p, home, f);
}

__global__ void __launch_bounds__(1024) dsm_implemented_kernel(const KP p) {
    cg::cluster_group cl = cg::this_cluster();
    const dim3 cd = cl.dim_blocks(), ci = cl.block_index();
    const LvS s = lv_ptrs(p.ppb);
    const int x = blockIdx.x, y = blockIdx.y, z = blockIdx.z, nb = p.nb;
    const bool valid = x < nb && y < nb && z < nb;  // padding blocks only join the syncs
    const int x0 = x - ci.x, y0 = y - ci.y, z0 = z - ci.z;  // cluster origin
    float4 f[LV_MAXP];
#pragma unroll
    for (int m = 0; m < LV_MAXP; ++m) f[m] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (valid) lv_load(p, (z * nb + y) * nb + x, s.hr, s.hq);
    cl.sync();  // every home box of the cluster is in shared memory
    if (valid) {
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int X = x + dx, Y = y + dy, Z = z + dz;
                    if (X < 0 || Y < 0 || Z < 0 || X >= nb || Y >= nb || Z >= nb) continue;
                    __syncthreads();
                    const int ix = X - x0, iy = Y - y0, iz = Z - z0;
                    if (ix >= 0 && iy >= 0 && iz >= 0 && ix < (int)cd.x && iy < (int)cd.y && iz < (int)cd.z) {
                        const int rk = (iz * cd.y + iy) * cd.x + ix;  // peer (or me) holds this box
                        const float4* rr = cl.map_shared_rank(s.hr, rk);
                        const float* rq = cl.map_shared_rank(s.hq, rk);
                        for (int k = threadIdx.x; k < p.ppb; k += blockDim.x) {
                            s.sr[k] = rr[k];
                            s.sq[k] = rq[k];
                        }
                    } else {
                        lv_load(p, (Z * nb + Y) * nb + X, s.sr, s.sq);
                    }
                    __syncthreads();
                    lv_interact(p, s, f);
                }
    }
    cl.sync();  // peers may still copy my home box
    if (valid) lv_store(p, (z * nb + y) * nb + x, f);
}

static int app_run(const Cfg& c, const Dev& d) {
    if (c.boxes < 1 || c.boxes > 128 || c.alpha < 0) return bad_config("1 <= boxes <= 128, alpha >= 0");
    if (c.bx < 32 || c.bx > 1024 || c.bx % 32) return bad_config("bx must be a multiple of 32, <= 1024");
    if (c.ppb < 1 || c.ppb > LV_MAXP * c.bx) return bad_config("1 <= ppb <= %d*bx", LV_MAXP);
    if (!valid_cluster(c.cluster) || c.cshape < 0 || c.cshape > 3) return bad_config("cluster 1/2/4/8/16, cshape 0..3");
    const int nb = (int)c.boxes, P = (int)c.ppb, NB = nb * nb * nb;
    const size_t NP = (size_t)NB * P;
    const dim3 cd = cluster_dims(c.cluster, c.cshape);
    const double bytes = 36.0 * NP;
    if (!fits_device(bytes)) return no_fit("particles", bytes);
    // Rodinia's inputs: v, x, y, z and q in [0.1, 1.0]
    std::vector<float4> rv(NP);
    std::vector<float> qv(NP);
    for (size_t i = 0; i < NP; ++i) {
        rv[i] = make_float4(0.1f + 0.9f * hfloat(c.seed, 1, i), 0.1f + 0.9f * hfloat(c.seed, 2, i), 0.1f + 0.9f * hfloat(c.seed, 3, i),
                            0.1f + 0.9f * hfloat(c.seed, 4, i));
        qv[i] = 0.1f + 0.9f * hfloat(c.seed, 5, i);
    }
    const double al = c.alpha / 1000.0;
    const float a2 = (float)(2.0 * al * al);
    DBuf<float4> drv(NP), dfv(NP);
    DBuf<float> dqv(NP);
    drv.up(rv);
    dqv.up(qv);
    KP p{drv.p, dqv.p, dfv.p, nb, P, a2};
    Launch Lb, Ld;
    Lb.grid = dim3((unsigned)nb, (unsigned)nb, (unsigned)nb);
    Ld.grid = dim3(round_up((unsigned)nb, cd.x), round_up((unsigned)nb, cd.y), round_up((unsigned)nb, cd.z));
    Lb.block = Ld.block = dim3((unsigned)c.bx);
    Lb.smem = Ld.smem = lv_smem(P);
    Ld.cluster = cd;
    Ld.use_cluster = true;
    printf("lavamd: %d^3 boxes x %d particles, cluster %ux%ux%u boxes\n", nb, P, cd.x, cd.y, cd.z);
    // check: sampled home boxes, all their particles (double)
    const std::vector<long long> boxes = sample_indices(NB, c.check == 2 ? NB : 64, (uint64_t)c.seed);
    std::vector<float> ref;
    std::vector<long long> ridx;
    if (c.check) {
        for (long long hb : boxes) {
            const int x = (int)(hb % nb), y = (int)(hb / nb % nb), z = (int)(hb / ((long long)nb * nb));
            for (int k = 0; k < P; ++k) {
                const float4 a = rv[(size_t)hb * P + k];
                double fvv = 0, fx = 0, fy = 0, fz = 0;
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int X = x + dx, Y = y + dy, Z = z + dz;
                            if (X < 0 || Y < 0 || Z < 0 || X >= nb || Y >= nb || Z >= nb) continue;
                            const size_t nbx = (size_t)(Z * nb + Y) * nb + X;
                            for (int j = 0; j < P; ++j) {
                                const float4 b = rv[nbx * P + j];
                                const double r2 = (double)a.x + b.x - ((double)a.y * b.y + (double)a.z * b.z + (double)a.w * b.w);
                                const double vij = std::exp(-(double)a2 * r2), fs = 2 * vij, qb = qv[nbx * P + j];
                                fvv += qb * vij;
                                fx += qb * fs * ((double)a.y - b.y);
                                fy += qb * fs * ((double)a.z - b.z);
                                fz += qb * fs * ((double)a.w - b.w);
                            }
                        }
                const double r4[4] = {fvv, fx, fy, fz};
                for (int q = 0; q < 4; ++q) {
                    ref.push_back((float)r4[q]);
                    ridx.push_back((long long)(((size_t)hb * P + k) * 4 + q));
                }
            }
        }
    }
    auto cpu = [&](Ver& v, const std::vector<float4>& o) {
        if (!c.check) { v.cpu = "skipped (check=0)"; return; }
        set_check(v, v.cpu, compare(reinterpret_cast<const float*>(o.data()), ref.data(), (long long)ref.size(), 1e-4, 1e-3, ridx.data()));
        if ((long long)boxes.size() < NB) v.cpu += " [sampled boxes]";
    };
    auto reset = [&] { dfv.zero(); };
    Ver vb("baseline_non_dsm_kernel"), vd("dsm_implemented_kernel");
    vb.want = c.run != 2;
    vd.want = c.run != 1;
    std::vector<float4> ob;
    run_version(vb, c, d, baseline_non_dsm_kernel, Lb, reset, [&] { launch(Lb, baseline_non_dsm_kernel, p); return 1; },
                [&] { ob = dfv.down(); cpu(vb, ob); });
    run_version(vd, c, d, dsm_implemented_kernel, Ld, reset, [&] { launch(Ld, dsm_implemented_kernel, p); return 1; },
                [&] {
                    std::vector<float4> od = dfv.down();
                    cpu(vd, od);
                    if (!ob.empty())
                        set_check(vd, vd.pair, compare(reinterpret_cast<const float*>(od.data()), reinterpret_cast<const float*>(ob.data()), (long long)NP * 4, 1e-6, 1e-6));
                });
    return report(c, vb, vd);
}

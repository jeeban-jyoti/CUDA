// smith_waterman.cu - local sequence alignment with affine gaps (Gotoh):
//   E[i][j] = max(E[i][j-1] - ext, H[i][j-1] - open)        gap in sequence a
//   F[i][j] = max(F[i-1][j] - ext, H[i-1][j] - open)        gap in sequence b
//   H[i][j] = max(0, H[i-1][j-1] + blosum62(a_i, b_j), E[i][j], F[i][j])
// plus the best local score max H, for two random protein sequences of length
// n.  The (n+1) x (n+1) matrix H is computed in tile x tile tiles (one block of
// tile threads sweeps a tile along its anti-diagonals in shared memory) and
// written out whole (for the traceback); E and F only cross tile edges.
//   baseline_non_dsm_kernel  one launch per anti-diagonal of tiles (2*nt-1
//                            launches); every tile reads the H and F row above
//                            and the H and E column to its left from global
//                            memory and writes its own edges back
//   dsm_implemented_kernel   one launch per anti-diagonal of C x C super-tiles
//                            (2*ceil(nt/C)-1 launches); the cluster runs a
//                            wavefront over its super-tile: rank r does tile
//                            row r and gets the H/F row above from rank r-1's
//                            shared memory (one cluster.sync per step), keeps
//                            the H/E column on chip, and only super-tile edges
//                            go through global memory
//
//   ./smith_waterman.bin n=8192 tile=32 cluster=4
// Build: nvcc -O3 -std=c++17 -arch=sm_120 -o smith_waterman.bin smith_waterman.cu
#define APP_NAME "smith_waterman"
#define APP_DESC "Smith-Waterman local alignment, affine gaps (tiled wavefront)"
#define APP_PARAMS(X)                                                              \
    X(n, 8192, "sequence length (multiple of tile)")                               \
    X(tile, 32, "tile size = threads per block (16, 32 or 64)")                    \
    X(open, 11, "gap open penalty (first gap position)")                           \
    X(ext, 1, "gap extension penalty")                                             \
    X(cluster, 4, "blocks per cluster = super-tile size in tiles (1, 2, 4, 8, 16)")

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

static const int BLOSUM62[24][24] = {
    {4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0, -2, -1, 0, -4},
    {-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3, -1, 0, -1, -4},
    {-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3, 3, 0, -1, -4},
    {-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3, 4, 1, -1, -4},
    {0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1, -3, -3, -2, -4},
    {-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2, 0, 3, -1, -4},
    {-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2, 1, 4, -1, -4},
    {0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3, -1, -2, -1, -4},
    {-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3, 0, 0, -1, -4},
    {-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3, -3, -3, -1, -4},
    {-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1, -4, -3, -1, -4},
    {-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2, 0, 1, -1, -4},
    {-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1, -3, -1, -1, -4},
    {-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1, -3, -3, -1, -4},
    {-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2, -2, -1, -2, -4},
    {1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2, 0, 0, 0, -4},
    {0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0, -1, -1, 0, -4},
    {-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3, -4, -3, -2, -4},
    {-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1, -3, -2, -1, -4},
    {0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4, -3, -2, -1, -4},
    {-2, -1, 3, 4, -3, 0, 1, -1, 0, -3, -4, 0, -3, -3, -2, 0, -1, -4, -3, -3, 4, 1, -1, -4},
    {-1, 0, 0, 1, -3, 3, 4, -2, 0, -3, -3, 1, -1, -3, -1, 0, -1, -3, -2, -2, 1, 4, -1, -4},
    {0, -1, -1, -1, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2, 0, 0, -2, -1, -1, -1, -1, -1, -4},
    {-4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, 1}};

#define SW_NEG (-(1 << 28))
struct KP {
    int* H;                  // (n+1) x (n+1)
    int* Frow;               // nt x (n+1): F of the bottom row of tile row ti
    int* Ecol;               // nt x (n+1): E of the right column of tile column tj
    int* best;
    const unsigned char* a;  // a[1..n]
    const unsigned char* b;  // b[1..n]
    const int* sub;          // 24 x 24
    int n, B, open, ext;
    int diag, lo;            // this launch: anti-diagonal and its first (super-)tile row
};
// shared memory: H, E, F tiles (B+1) x S each (S = B+2: conflict-free sweep) |
// 576 scores | a, b residues | best | DSM: 2 x (H row, F row) for rank r+1
__host__ __device__ __forceinline__ int sw_stride(int B) { return B + 2; }
static size_t sw_smem(int B, bool dsm) { return (size_t)(3 * (B + 1) * sw_stride(B) + 576 + 2 * B + 1 + (dsm ? 4 * B : 0)) * 4; }
struct SwS {
    int *h, *e, *f, *sub, *qa, *qb, *mx, *bot;
};
__device__ __forceinline__ SwS sw_smem_ptrs(int B) {
    const int T = (B + 1) * sw_stride(B);
    SwS s;
    s.h = reinterpret_cast<int*>(SMEM);
    s.e = s.h + T;
    s.f = s.e + T;
    s.sub = s.f + T;
    s.qa = s.sub + 576;
    s.qb = s.qa + B;
    s.mx = s.qb + B;
    s.bot = s.mx + 1;
    return s;
}

// fills rows/cols 1..B of the H, E, F tiles from their halos; returns this
// thread's largest H.  Ends with __syncthreads.
__device__ __forceinline__ int sw_tile(const SwS& s, int B, int open, int ext) {
    const int S = sw_stride(B), tx = threadIdx.x, mb = s.qb[tx];
    int best = 0;
    for (int m = 0; m < 2 * B - 1; ++m) {
        const int i = m - tx;
        if (i >= 0 && i < B) {
            const int L = (i + 1) * S + tx, U = i * S + tx + 1, X = (i + 1) * S + tx + 1;
            const int e = max(s.e[L] - ext, s.h[L] - open);
            const int f = max(s.f[U] - ext, s.h[U] - open);
            const int h = max(max(0, s.h[i * S + tx] + s.sub[s.qa[i] * 24 + mb]), max(e, f));
            s.e[X] = e;
            s.f[X] = f;
            s.h[X] = h;
            best = max(best, h);
        }
        __syncthreads();
    }
    return best;
}
__device__ __forceinline__ void sw_store(const KP& p, const SwS& s, int i0, int j0) {
    const int S = sw_stride(p.B), W = p.n + 1;
    for (int i = 0; i < p.B; ++i) p.H[(size_t)(i0 + i) * W + j0 + threadIdx.x] = s.h[(i + 1) * S + threadIdx.x + 1];
}

__global__ void __launch_bounds__(64) baseline_non_dsm_kernel(const KP p) {
    const int B = p.B, S = sw_stride(B), W = p.n + 1, tx = threadIdx.x;
    const SwS s = sw_smem_ptrs(B);
    const int ti = p.lo + blockIdx.x, tj = p.diag - ti;
    const int i0 = ti * B + 1, j0 = tj * B + 1;  // first interior cell
    for (int i = tx; i < 576; i += B) s.sub[i] = p.sub[i];
    if (tx == 0) *s.mx = 0;
    s.qa[tx] = p.a[i0 + tx];
    s.qb[tx] = p.b[j0 + tx];
    s.h[tx + 1] = p.H[(size_t)(i0 - 1) * W + j0 + tx];
    s.f[tx + 1] = ti ? p.Frow[(size_t)(ti - 1) * W + j0 + tx] : SW_NEG;
    s.h[(tx + 1) * S] = p.H[(size_t)(i0 + tx) * W + j0 - 1];
    s.e[(tx + 1) * S] = tj ? p.Ecol[(size_t)(tj - 1) * W + i0 + tx] : SW_NEG;
    if (tx == 0) s.h[0] = p.H[(size_t)(i0 - 1) * W + j0 - 1];
    __syncthreads();
    const int best = sw_tile(s, B, p.open, p.ext);
    sw_store(p, s, i0, j0);
    p.Frow[(size_t)ti * W + j0 + tx] = s.f[B * S + tx + 1];
    p.Ecol[(size_t)tj * W + i0 + tx] = s.e[(tx + 1) * S + B];
    atomicMax(s.mx, best);
    __syncthreads();
    if (tx == 0) atomicMax(p.best, *s.mx);
}

__global__ void __launch_bounds__(64) dsm_implemented_kernel(const KP p) {
    cg::cluster_group cl = cg::this_cluster();
    const int B = p.B, S = sw_stride(B), W = p.n + 1, tx = threadIdx.x, nt = p.n / B;
    const int C = cl.num_blocks(), r = cl.block_rank();
    const SwS s = sw_smem_ptrs(B);
    const int si = p.lo + blockIdx.x / C, sj = p.diag - si;
    const int ti = si * C + r, i0 = ti * B + 1;
    for (int i = tx; i < 576; i += B) s.sub[i] = p.sub[i];
    if (tx == 0) *s.mx = 0;
    if (ti < nt) s.qa[tx] = p.a[i0 + tx];
    int best = 0;
    for (int st = 0; st < 2 * C - 1; ++st) {
        const int c = st - r, tj = sj * C + c, j0 = tj * B + 1;
        if (c >= 0 && c < C && ti < nt && tj < nt) {
            s.qb[tx] = p.b[j0 + tx];
            if (c == 0) {  // left column from the super-tile to the left
                s.h[(tx + 1) * S] = p.H[(size_t)(i0 + tx) * W + j0 - 1];
                s.e[(tx + 1) * S] = tj ? p.Ecol[(size_t)(tj - 1) * W + i0 + tx] : SW_NEG;
                if (tx == 0) s.h[0] = p.H[(size_t)(i0 - 1) * W + j0 - 1];
            } else {  // my previous tile's right column; its top-right cell is the corner
                s.h[(tx + 1) * S] = s.h[(tx + 1) * S + B];
                s.e[(tx + 1) * S] = s.e[(tx + 1) * S + B];
                if (tx == 0) s.h[0] = s.h[B];
            }
            __syncthreads();
            if (r == 0) {  // row above from the super-tile above
                s.h[tx + 1] = p.H[(size_t)(i0 - 1) * W + j0 + tx];
                s.f[tx + 1] = ti ? p.Frow[(size_t)(ti - 1) * W + j0 + tx] : SW_NEG;
            } else {
                const int* rb = cl.map_shared_rank(s.bot, r - 1) + ((st - 1) & 1) * 2 * B;
                s.h[tx + 1] = rb[tx];
                s.f[tx + 1] = rb[B + tx];
            }
            __syncthreads();
            best = max(best, sw_tile(s, B, p.open, p.ext));
            sw_store(p, s, i0, j0);
            int* mb = s.bot + (st & 1) * 2 * B;
            mb[tx] = s.h[B * S + tx + 1];
            mb[B + tx] = s.f[B * S + tx + 1];
            if (r == C - 1) p.Frow[(size_t)ti * W + j0 + tx] = s.f[B * S + tx + 1];  // super-tile bottom edge
            if (c == C - 1) p.Ecol[(size_t)tj * W + i0 + tx] = s.e[(tx + 1) * S + B];  // super-tile right edge
        }
        cl.sync();  // step done: bottom rows are ready (the last one ends all DSM access)
    }
    atomicMax(s.mx, best);
    __syncthreads();
    if (tx == 0) atomicMax(p.best, *s.mx);
}

static int app_run(const Cfg& c, const Dev& d) {
    if (c.tile != 16 && c.tile != 32 && c.tile != 64) return bad_config("tile must be 16, 32 or 64");
    if (c.n < c.tile || c.n % c.tile || c.n > 46000) return bad_config("n must be a multiple of tile, <= 46000");
    if (c.open < 0 || c.open > 1000 || c.ext < 0 || c.ext > 1000) return bad_config("0 <= open, ext <= 1000");
    if (!valid_cluster(c.cluster)) return bad_config("cluster 1/2/4/8/16");
    const int n = (int)c.n, B = (int)c.tile, C = (int)c.cluster, W = n + 1, nt = n / B, ns = cdiv(nt, C);
    const int op = (int)c.open, ex = (int)c.ext;
    const size_t M = (size_t)W * W;
    const double bytes = 4.0 * M + 8.0 * nt * W;
    if (!fits_device(bytes)) return no_fit("score matrix", bytes);
    // two related sequences: b is a with ~25% of the residues mutated
    std::vector<unsigned char> a(W), b(W);
    for (int i = 1; i <= n; ++i) {
        a[i] = (unsigned char)(hsh(c.seed, 1, i) % 24);
        b[i] = hsh(c.seed, 3, i) % 4 ? a[i] : (unsigned char)(hsh(c.seed, 2, i) % 24);
    }
    std::vector<int> sub(576);
    for (int i = 0; i < 576; ++i) sub[i] = BLOSUM62[i / 24][i % 24];
    DBuf<int> dH(M), dF((size_t)nt * W), dE((size_t)nt * W), dbest(1), dsub(576);
    DBuf<unsigned char> da(W), db(W);
    da.up(a);
    db.up(b);
    dsub.up(sub);
    Launch Lb, Ld;  // reported shape: the longest anti-diagonal
    Lb.block = Ld.block = dim3((unsigned)B);
    Lb.grid = dim3((unsigned)nt);
    Ld.grid = dim3((unsigned)(ns * C));
    Lb.smem = sw_smem(B, false);
    Ld.smem = sw_smem(B, true);
    Ld.cluster = dim3((unsigned)C);
    Ld.use_cluster = true;
    auto run = [&](void (*kern)(const KP), bool dsm) {
        const int m = dsm ? ns : nt;
        KP p{dH.p, dF.p, dE.p, dbest.p, da.p, db.p, dsub.p, n, B, op, ex, 0, 0};
        for (int dg = 0; dg < 2 * m - 1; ++dg) {
            p.diag = dg;
            p.lo = std::max(0, dg - m + 1);
            const int cnt = std::min(dg, m - 1) - p.lo + 1;
            Launch L = dsm ? Ld : Lb;
            L.grid = dim3((unsigned)(cnt * (dsm ? C : 1)));
            launch(L, kern, p);
        }
        return 2 * m - 1;
    };
    auto reset = [&] {
        dH.zero();  // row 0 and column 0 stay 0
        dF.fill_bytes(0x80);
        dE.fill_bytes(0x80);
        dbest.zero();
    };
    // check: the CPU computes H row by row (exact integers) and the best score
    int ref_best = -1;
    auto cpu = [&](Ver& v, const std::vector<int>& g, int gbest) {
        if (!c.check) { v.cpu = "skipped (check=0)"; return; }
        std::vector<int> hp(W, 0), hc(W, 0), fp(W, SW_NEG), fc(W);
        Cmp m;
        m.n = (long long)M + 1;
        auto chk = [&](long long q, double got, double want) {
            const double e = std::fabs(got - want);
            if (e > 0) {
                if (m.first < 0) m.first = q;
                m.nbad++;
                m.ok = false;
            }
            m.max_abs = std::max(m.max_abs, e);
        };
        int best = 0;
        for (int j = 0; j < W; ++j) chk(j, g[j], 0);
        for (int i = 1; i <= n; ++i) {
            int e = SW_NEG;
            hc[0] = 0;
            chk((long long)i * W, g[(size_t)i * W], 0);
            for (int j = 1; j <= n; ++j) {
                e = std::max(e - ex, hc[j - 1] - op);
                fc[j] = std::max(fp[j] - ex, hp[j] - op);
                hc[j] = std::max(std::max(0, hp[j - 1] + BLOSUM62[a[i]][b[j]]), std::max(e, fc[j]));
                best = std::max(best, hc[j]);
                chk((long long)i * W + j, g[(size_t)i * W + j], hc[j]);
            }
            std::swap(hp, hc);
            std::swap(fp, fc);
        }
        ref_best = best;
        chk((long long)M, gbest, best);
        set_check(v, v.cpu, m);
        v.cpu += " [H matrix + best score " + std::to_string(best) + "]";
    };
    Ver vb("baseline_non_dsm_kernel"), vd("dsm_implemented_kernel");
    vb.want = c.run != 2;
    vd.want = c.run != 1;
    std::vector<int> ob;
    int bb = 0;
    run_version(vb, c, d, baseline_non_dsm_kernel, Lb, reset, [&] { return run(baseline_non_dsm_kernel, false); },
                [&] {
                    ob = dH.down();
                    bb = dbest.down()[0];
                    cpu(vb, ob, bb);
                });
    run_version(vd, c, d, dsm_implemented_kernel, Ld, reset, [&] { return run(dsm_implemented_kernel, true); },
                [&] {
                    std::vector<int> od = dH.down();
                    const int db_ = dbest.down()[0];
                    cpu(vd, od, db_);
                    if (!ob.empty()) {
                        od.push_back(db_);
                        ob.push_back(bb);
                        set_check(vd, vd.pair, compare(od.data(), ob.data(), (long long)M + 1, 0, 0));
                    }
                });
    (void)ref_best;
    return report(c, vb, vd);
}

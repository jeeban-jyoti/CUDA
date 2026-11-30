// dsm_emu.h - CPU emulation of the CUDA features used by the real_apps/*.cu
// files, so that both kernels of every app can be checked for correctness on a
// machine without a GPU.  The GPU build never includes this file.
//
//   g++ -std=c++17 -O2 -x c++ -DDSM_EMU -I.. jacobi2d.cu -o jacobi2d_emu
//   (tools/emu_test.sh builds and runs every app this way)
//
// How it works
//   * Every GPU thread is a fiber (a user-space coroutine with its own stack).
//     A kernel launch runs one cluster at a time (one block at a time for a
//     launch without clusters), in launch order.  All threads of all blocks of
//     one cluster are alive together, so __syncthreads(), cluster.sync() and
//     distributed shared memory behave as on the GPU.
//   * The scheduler runs a fiber until it reaches a barrier, then picks another
//     runnable one at random (seed DSM_EMU_SEED, default 1).  DSM_EMU_ORDER=2/3
//     always prefers the lowest/highest block rank of the cluster, so one block
//     runs far ahead of the others.  A missing __syncthreads()/cluster.sync()
//     then shows up as a wrong result.
//   * Shared memory starts as 0xFF bytes (NaN / -1), and is overwritten with
//     0xFF when a block exits, so reading a neighbour's shared memory after it
//     exited (missing final cluster.sync()) also gives a wrong result.
//   * map_shared_rank() aborts if the pointer is not in shared memory, the rank
//     is out of range, or the target block has already exited.
//   * A barrier that can never complete (e.g. a cluster.sync() inside an if)
//     is reported as a deadlock.
//   * Warp intrinsics (__shfl_*_sync, __ballot_sync, ...) assume that the whole
//     warp takes part, which is how the real_apps kernels use them.
//   * Atomics are plain read-modify-writes: fibers never interleave inside one.
// Timing numbers from the emulator are meaningless; only results matter.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include <sys/mman.h>
#if !defined(__x86_64__)
#include <ucontext.h>
#endif

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __restrict__ __restrict
#define __launch_bounds__(...)
#define __align__(x) alignas(x)
#define __constant__

// ---------------------------------------------------------------------------
// Vector types
// ---------------------------------------------------------------------------
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) int2 { int x, y; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(4) uchar4 { unsigned char x, y, z, w; };
struct alignas(16) double2 { double x, y; };
inline float2 make_float2(float a, float b) { return {a, b}; }
inline float3 make_float3(float a, float b, float c) { return {a, b, c}; }
inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
inline int2 make_int2(int a, int b) { return {a, b}; }
inline int4 make_int4(int a, int b, int c, int d) { return {a, b, c, d}; }
inline uint2 make_uint2(unsigned a, unsigned b) { return {a, b}; }
inline uchar4 make_uchar4(unsigned char a, unsigned char b, unsigned char c, unsigned char d) { return {a, b, c, d}; }
inline double2 make_double2(double a, double b) { return {a, b}; }

// ---------------------------------------------------------------------------
// Device math / bit intrinsics
// ---------------------------------------------------------------------------
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
inline unsigned min(int a, unsigned b) { return min((unsigned)a, b); }
inline unsigned min(unsigned a, int b) { return min(a, (unsigned)b); }
inline unsigned max(int a, unsigned b) { return max((unsigned)a, b); }
inline unsigned max(unsigned a, int b) { return max(a, (unsigned)b); }
inline long long min(long long a, long long b) { return a < b ? a : b; }
inline long long max(long long a, long long b) { return a > b ? a : b; }
inline unsigned long long min(unsigned long long a, unsigned long long b) { return a < b ? a : b; }
inline unsigned long long max(unsigned long long a, unsigned long long b) { return a > b ? a : b; }
inline float min(float a, float b) { return std::fmin(a, b); }
inline float max(float a, float b) { return std::fmax(a, b); }
inline double min(double a, double b) { return std::fmin(a, b); }
inline double max(double a, double b) { return std::fmax(a, b); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline double rsqrt(double x) { return 1.0 / std::sqrt(x); }
inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float __sinf(float x) { return std::sin(x); }
inline float __cosf(float x) { return std::cos(x); }
inline float __powf(float a, float b) { return std::pow(a, b); }
inline float __fdividef(float a, float b) { return a / b; }
inline float __frcp_rn(float a) { return 1.0f / a; }
inline float __fsqrt_rn(float a) { return std::sqrt(a); }
inline float __saturatef(float a) { return a < 0.f ? 0.f : (a > 1.f ? 1.f : a); }
inline void sincosf(float a, float* s, float* c) { *s = std::sin(a); *c = std::cos(a); }
inline void __sincosf(float a, float* s, float* c) { *s = std::sin(a); *c = std::cos(a); }
inline void sincospif(float a, float* s, float* c) {
    const double x = (double)a * 3.14159265358979323846;
    *s = (float)std::sin(x);
    *c = (float)std::cos(x);
}
inline void sincospi(double a, double* s, double* c) {
    *s = std::sin(a * 3.14159265358979323846);
    *c = std::cos(a * 3.14159265358979323846);
}
inline int __float2int_rn(float a) { return (int)std::nearbyint(a); }
inline int __float2int_rz(float a) { return (int)a; }
inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
inline int __clz(unsigned x) { return x ? __builtin_clz(x) : 32; }
inline int __clzll(unsigned long long x) { return x ? __builtin_clzll(x) : 64; }
inline int __ffs(unsigned x) { return __builtin_ffs((int)x); }
inline int __ffsll(unsigned long long x) { return __builtin_ffsll((long long)x); }
inline unsigned __brev(unsigned x) {
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
    x = ((x >> 8) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8);
    return (x >> 16) | (x << 16);
}
inline unsigned __umulhi(unsigned a, unsigned b) { return (unsigned)(((unsigned long long)a * b) >> 32); }
inline int __mul24(int a, int b) { return a * b; }
inline unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
inline float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
inline int __float_as_int(float f) { int u; memcpy(&u, &f, 4); return u; }
inline float __int_as_float(int u) { float f; memcpy(&f, &u, 4); return f; }
template <typename T> inline T __ldg(const T* p) { return *p; }
template <typename T> inline T __ldcg(const T* p) { return *p; }
template <typename T> inline T __ldcs(const T* p) { return *p; }
template <typename T> inline void __stcg(T* p, T v) { *p = v; }
template <typename T> inline void __stcs(T* p, T v) { *p = v; }
inline void __threadfence() {}
inline void __threadfence_block() {}
inline long long clock64() { static long long c = 0; return c += 1000; }

// ---------------------------------------------------------------------------
// Fibers
// ---------------------------------------------------------------------------
namespace emu {
struct Fiber;
struct Block;
struct Cluster;

struct Barrier {
    int expected = 0, arrived = 0;
    std::vector<Fiber*> waiters;
};

struct Warp {
    Barrier bar;
    unsigned long long slot[32];
    int nlanes = 32;
};

struct Block {
    dim3 bid;
    int rank = 0;
    unsigned char* smem = nullptr;
    size_t smem_bytes = 0;
    Barrier bar;
    std::vector<Warp> warps;
    int live = 0;
    bool exited = false;
    Cluster* cl = nullptr;
    long long red = 0;  // __syncthreads_count/and/or
};

struct Cluster {
    dim3 dim;
    std::vector<Block*> blocks;
    Barrier bar;
};

struct Fiber {
    void* sp = nullptr;
#if !defined(__x86_64__)
    ucontext_t uc;
#endif
    char* stack = nullptr;
    dim3 tid;
    int linear = 0, lane = 0, warp = 0;
    Block* blk = nullptr;
    bool done = false, blocked = false;
};

inline int fiber_block_rank(const Fiber* f) { return f->blk->rank; }
inline Fiber* cur = nullptr;
inline void* sched_sp = nullptr;
#if !defined(__x86_64__)
inline ucontext_t sched_uc;
#endif
inline std::function<void()>* body = nullptr;
inline unsigned char* cur_smem = nullptr;
constexpr size_t STACK_BYTES = 128 * 1024;
inline std::vector<char*> stack_pool;

#if defined(__x86_64__)
extern "C" void emu_switch_ctx(void** save_sp, void* new_sp);
asm(R"(
.text
.globl emu_switch_ctx
.type emu_switch_ctx,@function
emu_switch_ctx:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
.size emu_switch_ctx, .-emu_switch_ctx
)");
#endif

inline void yield() {
#if defined(__x86_64__)
    emu_switch_ctx(&cur->sp, sched_sp);
#else
    swapcontext(&cur->uc, &sched_uc);
#endif
}

inline std::vector<std::vector<Fiber*>>* runq = nullptr;  // runnable fibers per block rank
inline int fiber_block_rank(const Fiber* f);
inline void release(Barrier& b) {
    b.arrived = 0;
    for (Fiber* f : b.waiters) {
        f->blocked = false;
        (*runq)[fiber_block_rank(f)].push_back(f);
    }
    b.waiters.clear();
}

inline void barrier_wait(Barrier& b) {
    b.arrived++;
    if (b.arrived >= b.expected) {
        release(b);
        yield();  // let others run first: more interleavings
        return;
    }
    cur->blocked = true;
    b.waiters.push_back(cur);
    yield();
}

inline void leave(Barrier& b) {
    b.expected--;
    if (b.arrived > 0 && b.arrived >= b.expected) release(b);
}

[[noreturn]] inline void fiber_exit() {
    Fiber* f = cur;
    f->done = true;
    Block* blk = f->blk;
    leave(blk->bar);
    leave(blk->warps[f->warp].bar);
    if (blk->cl) leave(blk->cl->bar);
    if (--blk->live == 0) {
        blk->exited = true;
        memset(blk->smem, 0xFF, blk->smem_bytes);  // poison: reads after exit are caught
    }
    yield();
    fprintf(stderr, "EMU: finished fiber resumed\n");
    abort();
}

inline void trampoline() {
    (*body)();
    fiber_exit();
}
#if !defined(__x86_64__)
inline void trampoline_uc() { trampoline(); }
#endif

inline char* get_stack() {
    if (!stack_pool.empty()) {
        char* s = stack_pool.back();
        stack_pool.pop_back();
        return s;
    }
    void* p = mmap(nullptr, STACK_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) { fprintf(stderr, "EMU: out of memory for fiber stacks\n"); abort(); }
    return (char*)p;
}

inline void init_fiber(Fiber* f) {
    f->stack = get_stack();
#if defined(__x86_64__)
    uintptr_t top = ((uintptr_t)(f->stack + STACK_BYTES)) & ~(uintptr_t)15;
    void** sp = (void**)top;
    *--sp = nullptr;                    // fake return address of trampoline (alignment)
    *--sp = (void*)&trampoline;         // emu_switch_ctx "returns" here
    for (int i = 0; i < 6; ++i) *--sp = nullptr;  // rbp rbx r12-r15
    f->sp = sp;
#else
    getcontext(&f->uc);
    f->uc.uc_stack.ss_sp = f->stack;
    f->uc.uc_stack.ss_size = STACK_BYTES;
    f->uc.uc_link = nullptr;
    makecontext(&f->uc, (void (*)())trampoline_uc, 0);
#endif
}

inline unsigned rng_seed() {
    const char* s = getenv("DSM_EMU_SEED");
    return s ? (unsigned)atoi(s) : 1u;
}
inline std::mt19937& rng() {
    static std::mt19937 r(rng_seed());
    return r;
}

inline dim3 g_blockDim, g_gridDim;
}  // namespace emu

// CUDA built-in variables: set by the scheduler before a fiber runs.
inline dim3 threadIdx, blockIdx, blockDim, gridDim;
inline unsigned char* emu_smem() { return emu::cur_smem; }

inline void __syncthreads() { emu::barrier_wait(emu::cur->blk->bar); }
inline int __syncthreads_count(int pred) {
    emu::Block* b = emu::cur->blk;
    __syncthreads();
    if (emu::cur->linear == 0) b->red = 0;
    __syncthreads();
    b->red += pred ? 1 : 0;
    __syncthreads();
    int r = (int)b->red;
    __syncthreads();
    return r;
}
inline int __syncthreads_or(int pred) { return __syncthreads_count(pred) > 0; }
inline int __syncthreads_and(int pred) {
    return __syncthreads_count(pred) == (int)(blockDim.x * blockDim.y * blockDim.z);
}
inline void __nanosleep(unsigned) { emu::yield(); }

// ---- warp intrinsics (whole warp must participate) ----
inline void __syncwarp(unsigned = 0xffffffffu) { emu::barrier_wait(emu::cur->blk->warps[emu::cur->warp].bar); }
namespace emu {
template <typename T>
inline T shfl_from(T v, int src) {
    static_assert(sizeof(T) <= 8, "shfl of >8-byte type");
    Warp& w = cur->blk->warps[cur->warp];
    unsigned long long u = 0;
    memcpy(&u, &v, sizeof(T));
    w.slot[cur->lane] = u;
    barrier_wait(w.bar);
    T r = v;
    if (src >= 0 && src < w.nlanes) memcpy(&r, &w.slot[src], sizeof(T));
    barrier_wait(w.bar);
    return r;
}
}  // namespace emu
template <typename T> inline T __shfl_sync(unsigned, T v, int src, int width = 32) {
    const int lane = emu::cur->lane;
    return emu::shfl_from(v, (lane & ~(width - 1)) + (src & (width - 1)));
}
template <typename T> inline T __shfl_up_sync(unsigned, T v, unsigned d, int width = 32) {
    const int lane = emu::cur->lane;
    const int src = ((lane & (width - 1)) >= (int)d) ? lane - (int)d : lane;
    return emu::shfl_from(v, src);
}
template <typename T> inline T __shfl_down_sync(unsigned, T v, unsigned d, int width = 32) {
    const int lane = emu::cur->lane;
    const int src = ((lane & (width - 1)) + (int)d < width) ? lane + (int)d : lane;
    return emu::shfl_from(v, src);
}
template <typename T> inline T __shfl_xor_sync(unsigned, T v, int m, int width = 32) {
    const int lane = emu::cur->lane;
    int src = lane ^ m;
    if ((src & ~(width - 1)) != (lane & ~(width - 1))) src = lane;
    return emu::shfl_from(v, src);
}
inline unsigned __ballot_sync(unsigned, int pred) {
    emu::Warp& w = emu::cur->blk->warps[emu::cur->warp];
    w.slot[emu::cur->lane] = pred ? 1 : 0;
    emu::barrier_wait(w.bar);
    unsigned r = 0;
    for (int i = 0; i < w.nlanes; ++i) r |= (unsigned)w.slot[i] << i;
    emu::barrier_wait(w.bar);
    return r;
}
inline int __any_sync(unsigned m, int pred) { return __ballot_sync(m, pred) != 0; }
inline int __all_sync(unsigned m, int pred) {
    const int n = emu::cur->blk->warps[emu::cur->warp].nlanes;
    const unsigned full = n == 32 ? 0xffffffffu : ((1u << n) - 1);
    return __ballot_sync(m, pred) == full;
}
inline unsigned __activemask() {
    const int n = emu::cur->blk->warps[emu::cur->warp].nlanes;
    return n == 32 ? 0xffffffffu : ((1u << n) - 1);
}
inline unsigned __match_any_sync(unsigned, unsigned v) {
    emu::Warp& w = emu::cur->blk->warps[emu::cur->warp];
    w.slot[emu::cur->lane] = v;
    emu::barrier_wait(w.bar);
    unsigned r = 0;
    for (int i = 0; i < w.nlanes; ++i) r |= (unsigned)((unsigned)w.slot[i] == v) << i;
    emu::barrier_wait(w.bar);
    return r;
}
inline unsigned __reduce_add_sync(unsigned, unsigned v) {
    emu::Warp& w = emu::cur->blk->warps[emu::cur->warp];
    w.slot[emu::cur->lane] = v;
    emu::barrier_wait(w.bar);
    unsigned r = 0;
    for (int i = 0; i < w.nlanes; ++i) r += (unsigned)w.slot[i];
    emu::barrier_wait(w.bar);
    return r;
}
inline int __reduce_add_sync(unsigned m, int v) { return (int)__reduce_add_sync(m, (unsigned)v); }
inline unsigned __reduce_max_sync(unsigned, unsigned v) {
    emu::Warp& w = emu::cur->blk->warps[emu::cur->warp];
    w.slot[emu::cur->lane] = v;
    emu::barrier_wait(w.bar);
    unsigned r = 0;
    for (int i = 0; i < w.nlanes; ++i) r = std::max(r, (unsigned)w.slot[i]);
    emu::barrier_wait(w.bar);
    return r;
}

// ---- atomics (fibers never interleave inside one) ----
template <typename T> inline T atomicAdd(T* p, T v) { T o = *p; *p = o + v; return o; }
template <typename T> inline T atomicSub(T* p, T v) { T o = *p; *p = o - v; return o; }
template <typename T> inline T atomicExch(T* p, T v) { T o = *p; *p = v; return o; }
template <typename T> inline T atomicMin(T* p, T v) { T o = *p; if (v < o) *p = v; return o; }
template <typename T> inline T atomicMax(T* p, T v) { T o = *p; if (v > o) *p = v; return o; }
template <typename T> inline T atomicAnd(T* p, T v) { T o = *p; *p = o & v; return o; }
template <typename T> inline T atomicOr(T* p, T v) { T o = *p; *p = o | v; return o; }
template <typename T> inline T atomicXor(T* p, T v) { T o = *p; *p = o ^ v; return o; }
template <typename T> inline T atomicCAS(T* p, T cmp, T v) { T o = *p; if (o == cmp) *p = v; return o; }
inline unsigned atomicInc(unsigned* p, unsigned lim) { unsigned o = *p; *p = (o >= lim) ? 0 : o + 1; return o; }

// ---------------------------------------------------------------------------
// cooperative_groups
// ---------------------------------------------------------------------------
namespace cooperative_groups {
struct thread_block {
    void sync() const { __syncthreads(); }
    unsigned thread_rank() const { return (unsigned)emu::cur->linear; }
    unsigned size() const { return blockDim.x * blockDim.y * blockDim.z; }
    unsigned num_threads() const { return size(); }
    dim3 group_index() const { return blockIdx; }
    dim3 thread_index() const { return threadIdx; }
};
inline thread_block this_thread_block() { return {}; }

struct cluster_group {
    void sync() const { emu::barrier_wait(emu::cur->blk->cl->bar); }
    unsigned num_blocks() const { return (unsigned)emu::cur->blk->cl->blocks.size(); }
    unsigned block_rank() const { return (unsigned)emu::cur->blk->rank; }
    unsigned size() const { return num_threads(); }
    unsigned num_threads() const { return num_blocks() * blockDim.x * blockDim.y * blockDim.z; }
    unsigned thread_rank() const {
        return block_rank() * blockDim.x * blockDim.y * blockDim.z + (unsigned)emu::cur->linear;
    }
    dim3 dim_blocks() const { return emu::cur->blk->cl->dim; }
    dim3 block_index() const {
        const dim3 d = dim_blocks();
        const unsigned r = block_rank();
        return dim3(r % d.x, (r / d.x) % d.y, r / (d.x * d.y));
    }
    bool is_valid() const { return true; }
    template <typename T>
    T* map_shared_rank(T* p, unsigned rank) const {
        emu::Block* me = emu::cur->blk;
        emu::Cluster* cl = me->cl;
        const unsigned char* b = reinterpret_cast<const unsigned char*>(p);
        if (b < me->smem || b > me->smem + me->smem_bytes) {
            fprintf(stderr, "EMU: map_shared_rank on a pointer that is not in shared memory\n");
            abort();
        }
        if (rank >= cl->blocks.size()) {
            fprintf(stderr, "EMU: map_shared_rank to rank %u of a %zu-block cluster\n", rank, cl->blocks.size());
            abort();
        }
        emu::Block* t = cl->blocks[rank];
        if (t->exited) {
            fprintf(stderr, "EMU: map_shared_rank to block rank %u that has already exited\n", rank);
            abort();
        }
        return reinterpret_cast<T*>(t->smem + (b - me->smem));
    }
    template <typename T>
    T& map_shared_rank(T& r, unsigned rank) const { return *map_shared_rank(&r, rank); }
};
inline cluster_group this_cluster() { return {}; }
}  // namespace cooperative_groups

// ---------------------------------------------------------------------------
// Runtime API
// ---------------------------------------------------------------------------
typedef int cudaError_t;
enum : int { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorMemoryAllocation = 2,
             cudaErrorInvalidConfiguration = 9, cudaErrorClusterOutOfResources = 10 };
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost,
                      cudaMemcpyDeviceToDevice, cudaMemcpyDefault };
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize, cudaFuncAttributeNonPortableClusterSizeAllowed };
enum cudaLaunchAttributeID { cudaLaunchAttributeClusterDimension = 4 };
struct cudaLaunchAttributeValue { struct { unsigned x, y, z; } clusterDim; };
struct cudaLaunchAttribute {
    cudaLaunchAttributeID id;
    cudaLaunchAttributeValue val;
};
struct cudaLaunchConfig_t {
    dim3 gridDim, blockDim;
    size_t dynamicSmemBytes = 0;
    void* stream = nullptr;
    cudaLaunchAttribute* attrs = nullptr;
    unsigned numAttrs = 0;
};
struct cudaDeviceProp {
    char name[256];
    int major, minor, multiProcessorCount, maxThreadsPerBlock, maxThreadsPerMultiProcessor, warpSize;
    size_t sharedMemPerBlockOptin, sharedMemPerMultiprocessor, sharedMemPerBlock, totalGlobalMem;
    int l2CacheSize;
};
typedef std::chrono::steady_clock::time_point* cudaEvent_t;
constexpr size_t EMU_OPTIN = 101376, EMU_SMEM_SM = 102400;

namespace emu {
inline std::map<const void*, int>& nonportable() { static std::map<const void*, int> m; return m; }
inline std::map<const void*, int>& maxdyn() { static std::map<const void*, int> m; return m; }
inline cudaError_t& last_error() { static cudaError_t e = cudaSuccess; return e; }
}  // namespace emu

inline const char* cudaGetErrorName(cudaError_t e) {
    switch (e) {
        case 0: return "cudaSuccess";
        case 1: return "cudaErrorInvalidValue";
        case 2: return "cudaErrorMemoryAllocation";
        case 9: return "cudaErrorInvalidConfiguration";
        case 10: return "cudaErrorClusterOutOfResources";
    }
    return "cudaErrorUnknown";
}
inline const char* cudaGetErrorString(cudaError_t e) { return cudaGetErrorName(e); }
inline cudaError_t cudaGetLastError() { cudaError_t e = emu::last_error(); emu::last_error() = cudaSuccess; return e; }
inline cudaError_t cudaPeekAtLastError() { return emu::last_error(); }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaDeviceReset() { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    memset(p, 0, sizeof *p);
    strcpy(p->name, "CPU emulation");
    p->major = 12; p->minor = 0; p->multiProcessorCount = 4;
    p->maxThreadsPerBlock = 1024; p->maxThreadsPerMultiProcessor = 1536; p->warpSize = 32;
    p->sharedMemPerBlockOptin = EMU_OPTIN; p->sharedMemPerMultiprocessor = EMU_SMEM_SM;
    p->sharedMemPerBlock = 48 * 1024; p->totalGlobalMem = 8ull << 30; p->l2CacheSize = 48 << 20;
    return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = 6ull << 30; *t = 8ull << 30; return cudaSuccess; }
template <typename T> inline cudaError_t cudaMalloc(T** p, size_t n) {
    void* q = malloc(n ? n : 1);
    if (!q) return cudaErrorMemoryAllocation;
    memset(q, 0xFF, n);  // uninitialised device memory
    *p = (T*)q;
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) { free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { memmove(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemset(void* d, int v, size_t n) { memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new std::chrono::steady_clock::time_point(); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, void* = nullptr) { *e = std::chrono::steady_clock::now(); return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(*b - *a).count();
    return cudaSuccess;
}
template <typename K> inline cudaError_t cudaFuncSetAttribute(K k, cudaFuncAttribute a, int v) {
    if (a == cudaFuncAttributeNonPortableClusterSizeAllowed) emu::nonportable()[(const void*)k] = v;
    if (a == cudaFuncAttributeMaxDynamicSharedMemorySize) {
        if (v > (int)EMU_OPTIN) return cudaErrorInvalidValue;
        emu::maxdyn()[(const void*)k] = v;
    }
    return cudaSuccess;
}
template <typename K> inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, K, int tpb, size_t smem) {
    int by_threads = 1536 / std::max(tpb, 1);
    int by_smem = smem ? (int)(EMU_SMEM_SM / (smem + 1024)) : 32;
    *n = std::max(0, std::min(std::min(by_threads, by_smem), 32));
    return cudaSuccess;
}
template <typename K> inline cudaError_t cudaOccupancyMaxActiveClusters(int* n, K k, const cudaLaunchConfig_t* cfg) {
    int c = 1;
    for (unsigned i = 0; i < cfg->numAttrs; ++i)
        if (cfg->attrs[i].id == cudaLaunchAttributeClusterDimension)
            c = cfg->attrs[i].val.clusterDim.x * cfg->attrs[i].val.clusterDim.y * cfg->attrs[i].val.clusterDim.z;
    if (c > 16 || (c > 8 && !emu::nonportable()[(const void*)k])) return cudaErrorInvalidValue;
    *n = (cfg->dynamicSmemBytes + 1024 <= EMU_SMEM_SM) ? 4 : 0;
    return cudaSuccess;
}

namespace emu {
// Runs one group of blocks (a cluster, or a single block) to completion.
inline void run_group(Cluster& cl, size_t smem_bytes, const dim3& bdim) {
    const int tpb = (int)(bdim.x * bdim.y * bdim.z);
    const int nb = (int)cl.blocks.size();
    std::vector<Fiber> fibers((size_t)nb * tpb);
    std::vector<Fiber*> order;
    order.reserve(fibers.size());
    cl.bar.expected = nb * tpb;
    cl.bar.arrived = 0;
    for (int b = 0; b < nb; ++b) {
        Block* blk = cl.blocks[b];
        blk->smem_bytes = smem_bytes;
        blk->smem = (unsigned char*)aligned_alloc(256, ((smem_bytes + 16 + 255) / 256) * 256);
        memset(blk->smem, 0xFF, smem_bytes + 16);
        blk->bar.expected = tpb;
        blk->live = tpb;
        const int nw = (tpb + 31) / 32;
        blk->warps.assign(nw, Warp());
        for (int w = 0; w < nw; ++w) {
            blk->warps[w].nlanes = std::min(32, tpb - 32 * w);
            blk->warps[w].bar.expected = blk->warps[w].nlanes;
        }
        for (int t = 0; t < tpb; ++t) {
            Fiber& f = fibers[(size_t)b * tpb + t];
            f.linear = t;
            f.tid = dim3(t % bdim.x, (t / bdim.x) % bdim.y, t / (bdim.x * bdim.y));
            f.lane = t % 32;
            f.warp = t / 32;
            f.blk = blk;
            init_fiber(&f);
            order.push_back(&f);
        }
    }
    // DSM_EMU_ORDER: 1 (default) random thread of a random block, 2 lowest block
    // rank first, 3 highest block rank first.  2 and 3 let one block run far
    // ahead of the others, which exposes a missing cluster.sync().
    const int mode = getenv("DSM_EMU_ORDER") ? atoi(getenv("DSM_EMU_ORDER")) : 1;
    std::vector<std::vector<Fiber*>> rq(nb);
    for (Fiber* f : order) rq[f->blk->rank].push_back(f);
    runq = &rq;
    size_t live = fibers.size();
    std::vector<int> nonempty;
    while (live > 0) {
        int b = -1;
        if (mode == 2) {
            for (int i = 0; i < nb && b < 0; ++i) if (!rq[i].empty()) b = i;
        } else if (mode == 3) {
            for (int i = nb - 1; i >= 0 && b < 0; --i) if (!rq[i].empty()) b = i;
        } else {
            nonempty.clear();
            for (int i = 0; i < nb; ++i) if (!rq[i].empty()) nonempty.push_back(i);
            if (!nonempty.empty()) b = nonempty[rng()() % nonempty.size()];
        }
        if (b < 0) {
            fprintf(stderr, "EMU: DEADLOCK - %zu threads wait at barriers that can never complete "
                            "(block (%u,%u,%u) of the stuck group)\n",
                    live, cl.blocks[0]->bid.x, cl.blocks[0]->bid.y, cl.blocks[0]->bid.z);
            abort();
        }
        std::vector<Fiber*>& q = rq[b];
        const size_t k = mode == 0 ? 0 : rng()() % q.size();
        Fiber* f = q[k];
        cur = f;
        threadIdx = f->tid;
        blockIdx = f->blk->bid;
        cur_smem = f->blk->smem;
#if defined(__x86_64__)
        emu_switch_ctx(&sched_sp, f->sp);
#else
        swapcontext(&sched_uc, &f->uc);
#endif
        if (f->done || f->blocked) {
            q[k] = q.back();
            q.pop_back();
        }
        if (f->done) --live;
    }
    runq = nullptr;
    for (Fiber& f : fibers) stack_pool.push_back(f.stack);
    for (Block* blk : cl.blocks) free(blk->smem);
}
}  // namespace emu

template <typename... ExpT, typename... ActT>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* cfg, void (*kern)(ExpT...), ActT&&... args) {
    dim3 cd(1, 1, 1);
    bool cluster = false;
    for (unsigned i = 0; i < cfg->numAttrs; ++i)
        if (cfg->attrs[i].id == cudaLaunchAttributeClusterDimension) {
            cd = dim3(cfg->attrs[i].val.clusterDim.x, cfg->attrs[i].val.clusterDim.y, cfg->attrs[i].val.clusterDim.z);
            cluster = true;
        }
    const dim3 g = cfg->gridDim, b = cfg->blockDim;
    const unsigned tpb = b.x * b.y * b.z;
    const unsigned csize = cd.x * cd.y * cd.z;
    auto fail = [](cudaError_t e, const char* why) {
        fprintf(stderr, "EMU: launch rejected: %s\n", why);
        emu::last_error() = e;
        return e;
    };
    if (tpb == 0 || tpb > 1024) return fail(cudaErrorInvalidConfiguration, "block size");
    if (g.x == 0 || g.y == 0 || g.z == 0 || g.y > 65535 || g.z > 65535) return fail(cudaErrorInvalidConfiguration, "grid size");
    if (cfg->dynamicSmemBytes > 48 * 1024 && (int)cfg->dynamicSmemBytes > emu::maxdyn()[(const void*)kern])
        return fail(cudaErrorInvalidValue, "dynamic shared memory above the kernel's attribute");
    if (cfg->dynamicSmemBytes > EMU_OPTIN) return fail(cudaErrorInvalidValue, "dynamic shared memory above opt-in limit");
    if (cluster) {
        if (csize > 16 || (csize > 8 && !emu::nonportable()[(const void*)kern])) return fail(cudaErrorInvalidValue, "cluster size");
        if (g.x % cd.x || g.y % cd.y || g.z % cd.z) return fail(cudaErrorInvalidConfiguration, "grid not divisible by cluster");
    }
    std::tuple<std::decay_t<ExpT>...> params(std::forward<ActT>(args)...);
    std::function<void()> body = [&]() { std::apply([&](auto&... a) { kern(a...); }, params); };
    emu::body = &body;
    blockDim = b;
    gridDim = g;
    for (unsigned cz = 0; cz < g.z; cz += cd.z)
        for (unsigned cy = 0; cy < g.y; cy += cd.y)
            for (unsigned cx = 0; cx < g.x; cx += cd.x) {
                emu::Cluster cl;
                cl.dim = cd;
                std::vector<emu::Block> blocks(csize);
                for (unsigned r = 0; r < csize; ++r) {
                    const unsigned ix = r % cd.x, iy = (r / cd.x) % cd.y, iz = r / (cd.x * cd.y);
                    blocks[r].bid = dim3(cx + ix, cy + iy, cz + iz);
                    blocks[r].rank = (int)r;
                    blocks[r].cl = &cl;
                    cl.blocks.push_back(&blocks[r]);
                }
                emu::run_group(cl, cfg->dynamicSmemBytes, b);
            }
    emu::body = nullptr;
    return cudaSuccess;
}

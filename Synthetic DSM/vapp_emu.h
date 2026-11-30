// vapp_emu.h - tiny CPU emulation of the CUDA features vapp.cu uses, so that the
// kernels' indexing and barrier structure can be tested on a machine without a
// GPU:   g++ -std=c++20 -O1 -pthread -x c++ -DVAPP_EMU vapp.cu -o vapp_emu
// Every thread of a block (of a whole cluster for cluster launches) is a real
// std::thread; __syncthreads / cluster.sync are std::barrier; shared memory is
// a heap buffer per block; map_shared_rank translates offsets between blocks.
// Blocks (clusters) run one after another, in launch order.  Timing numbers are
// meaningless; only results and deadlocks matter.
#pragma once
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __align__(x) alignas(x)

struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};

struct EmuCluster;
struct EmuThread {
    unsigned char* smem = nullptr;
    std::barrier<>* block_bar = nullptr;
    EmuCluster* cl = nullptr;
    int rank = 0;
};
inline thread_local EmuThread emu_t;
struct EmuCluster {
    int nblocks = 1;
    std::vector<unsigned char*> smem;
    std::barrier<>* bar = nullptr;
};

inline thread_local dim3 threadIdx, blockIdx, blockDim, gridDim;
inline unsigned char* vapp_emu_smem() { return emu_t.smem; }

inline void __syncthreads() { emu_t.block_bar->arrive_and_wait(); }

namespace cooperative_groups {
struct cluster_group {
    unsigned num_blocks() const { return emu_t.cl ? emu_t.cl->nblocks : 1; }
    unsigned block_rank() const { return emu_t.rank; }
    void sync() const {
        if (emu_t.cl && emu_t.cl->bar) emu_t.cl->bar->arrive_and_wait();
        else __syncthreads();
    }
    template <typename T>
    T* map_shared_rank(T* p, int rank) const {
        if (!emu_t.cl) return p;
        if (rank < 0 || rank >= emu_t.cl->nblocks) { fprintf(stderr, "EMU: bad rank %d\n", rank); abort(); }
        const std::ptrdiff_t off = reinterpret_cast<unsigned char*>(p) - emu_t.smem;
        return reinterpret_cast<T*>(emu_t.cl->smem[rank] + off);
    }
};
inline cluster_group this_cluster() { return {}; }
}  // namespace cooperative_groups

template <typename T> inline T __ldg(const T* p) { return *p; }
template <typename T> inline T atomicAdd(T* p, T v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
template <typename T> inline T atomicExch(T* p, T v) { return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST); }
template <typename T> inline T atomicCAS(T* p, T cmp, T v) {
    __atomic_compare_exchange_n(p, &cmp, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return cmp;
}

// ---- runtime API -------------------------------------------------------------
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize, cudaFuncAttributeNonPortableClusterSizeAllowed };
enum cudaLaunchAttributeID { cudaLaunchAttributeClusterDimension = 4 };
struct cudaLaunchAttribute {
    cudaLaunchAttributeID id;
    struct { struct { unsigned x, y, z; } clusterDim; } val;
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
    int major, minor, multiProcessorCount;
    size_t sharedMemPerBlockOptin;
};
typedef std::chrono::steady_clock::time_point* cudaEvent_t;

inline const char* cudaGetErrorName(cudaError_t) { return "emuError"; }
inline const char* cudaGetErrorString(cudaError_t) { return "emulation error"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaDeviceReset() { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    strcpy(p->name, "CPU emulation");
    p->major = 12; p->minor = 0; p->multiProcessorCount = 4;
    p->sharedMemPerBlockOptin = 101376;
    return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = 4ull << 30; *t = 8ull << 30; return cudaSuccess; }
template <typename T> inline cudaError_t cudaMalloc(T** p, size_t n) { *p = (T*)calloc(1, n); return *p ? cudaSuccess : 2; }
inline cudaError_t cudaFree(void* p) { free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemset(void* d, int v, size_t n) { memset(d, v, n); return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new std::chrono::steady_clock::time_point(); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e) { *e = std::chrono::steady_clock::now(); return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(*b - *a).count(); return cudaSuccess;
}
template <typename K> inline cudaError_t cudaFuncSetAttribute(K, cudaFuncAttribute, int) { return cudaSuccess; }
template <typename K> inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, K, int, size_t) { *n = 1; return cudaSuccess; }
template <typename K> inline cudaError_t cudaOccupancyMaxActiveClusters(int* n, K, const cudaLaunchConfig_t*) { *n = 1; return cudaSuccess; }

// Runs the grid: one group (a block, or a cluster of blocks) at a time.
template <typename... ExpT, typename... ActT>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* cfg, void (*kern)(ExpT...), ActT&&... args) {
    auto call = [&](ExpT... a) {
        int cx = 0;
        for (unsigned i = 0; i < cfg->numAttrs; ++i)
            if (cfg->attrs[i].id == cudaLaunchAttributeClusterDimension) cx = cfg->attrs[i].val.clusterDim.x;
        const int group = cx > 0 ? cx : 1;
        const unsigned tpb = cfg->blockDim.x * cfg->blockDim.y * cfg->blockDim.z;
        const size_t smem = cfg->dynamicSmemBytes + 64;
        if (cfg->gridDim.x % group) { fprintf(stderr, "EMU: grid not divisible by cluster\n"); abort(); }
        for (unsigned gy = 0; gy < cfg->gridDim.y; ++gy)
            for (unsigned gx0 = 0; gx0 < cfg->gridDim.x; gx0 += group) {
                EmuCluster cl;
                cl.nblocks = group;
                std::vector<std::unique_ptr<unsigned char[]>> mem;
                std::vector<std::unique_ptr<std::barrier<>>> bars;
                for (int b = 0; b < group; ++b) {
                    mem.emplace_back(new unsigned char[smem]);
                    memset(mem.back().get(), 0xA5, smem);  // garbage, like real smem
                    cl.smem.push_back(mem.back().get());
                    bars.emplace_back(new std::barrier<>(tpb));
                }
                std::barrier<> cbar(group * tpb);
                cl.bar = cx > 0 ? &cbar : nullptr;
                std::vector<std::thread> th;
                th.reserve(group * tpb);
                for (int b = 0; b < group; ++b)
                    for (unsigned t = 0; t < tpb; ++t)
                        th.emplace_back([&, b, t] {
                            threadIdx = dim3(t % cfg->blockDim.x, t / cfg->blockDim.x);
                            blockIdx = dim3(gx0 + b, gy);
                            blockDim = cfg->blockDim;
                            gridDim = cfg->gridDim;
                            emu_t.smem = cl.smem[b];
                            emu_t.block_bar = bars[b].get();
                            emu_t.cl = cx > 0 ? &cl : nullptr;
                            emu_t.rank = b;
                            kern(a...);
                            bars[b]->arrive_and_drop();  // exited threads leave the barriers
                            if (cx > 0) cbar.arrive_and_drop();
                        });
                for (auto& x : th) x.join();
            }
    };
    call(std::forward<ActT>(args)...);
    return cudaSuccess;
}

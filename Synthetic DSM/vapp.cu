// vapp.cu - synthetic "virtual application" generator for DSM / thread block
// cluster studies.
//
// One parameterised program that can behave like many different GPU
// applications.  Every configuration (a "virtual app") runs TWO kernels on the
// same input:
//
//     vapp_base_<pattern>   the non-DSM version: blocks exchange data through
//                           global memory / L2 (or recompute it), exactly the
//                           way a normal CUDA program does it
//     vapp_dsm_<pattern>    the DSM version: blocks of one thread block cluster
//                           exchange the same data through distributed shared
//                           memory (cluster.map_shared_rank) and cluster.sync()
//
// Both results are checked against a CPU reference and against each other.
//
// Communication patterns (what decides whether DSM helps) and the real codes
// they stand for:
//
//   indep      no inter-block communication (control group; cluster launch
//              overhead only)                 SHOC triad, BlackScholes, MRI-Q
//   stencil    iterative halo exchange, ghost-zone baseline
//                                             pathfinder, hotspot, srad, jacobi,
//                                             heat-3d, fdtd-2d, LBM, stencil2d
//   tile       shared operand reuse (GEMM-like: blocks of one cluster row read the
//              same A panel)                  mm, sgemm, 2mm/3mm, syrk, lud,
//                                             gemv/atax/bicg (BM small), attention
//   hist       scatter reduction into a table (privatised in smem / split over
//              the cluster)                   histogram, Parboil histo, tpacf,
//                                             kmeans accumulation, radix counting
//   rmw        random read-modify-write transactions on shared state
//              (atomicAdd or CAS loops)       atm, hash tables, graph updates
//   butterfly  log2(N) all-to-all exchange stages, relaunch for far stages
//                                             fft, Walsh-Hadamard, bitonic sort
//   gather     irregular reads of a vector owned by other blocks (ELL SpMV)
//                                             spmv, bfs, md neighbour lists, b+tree
//   scan       block-to-block chained handoff (decoupled look-back)
//                                             scan, stream compaction, nw, radix sort
//
// Usage
//   vapp.bin key=value ...              one virtual app (both kernels), e.g.
//   vapp.bin pattern=stencil tpb=256 cluster=4 blocks=512 tile=1024 radius=1 steps=8
//   vapp.bin batch=configs.txt reps=5   many virtual apps from a file (one
//                                       "key=value ..." line each), CSV to stdout
//   vapp.bin help                       all knobs with their defaults
//
// Exit codes (single run): 0 ran (check the "✗ ERROR" lines for wrong results;
// "status: DSM_SKIPPED" = the DSM kernel cannot run with this cluster on this
// GPU, only the baseline ran), 1 bad arguments, 2 CUDA error, 4 the
// configuration does not fit (shared memory or device memory).
//
// Build (RTX PRO 4000 Blackwell = sm_120, H100 = sm_90):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_120 -o vapp.bin vapp.cu
#ifdef VAPP_EMU  // CPU emulation for testing without a GPU (see vapp_emu.h)
#include "vapp_emu.h"
#define VSM (vapp_emu_smem())
#else
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#define VSM vsm_raw
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cg = cooperative_groups;

struct CudaError : std::runtime_error {
    explicit CudaError(const std::string& s) : std::runtime_error(s) {}
};
struct ConfigError : std::runtime_error {  // configuration cannot run (exit code 4)
    explicit ConfigError(const std::string& s) : std::runtime_error(s) {}
};

#define CK(call)                                                                       \
    do {                                                                               \
        cudaError_t e_ = (call);                                                       \
        if (e_ != cudaSuccess) {                                                       \
            char b_[512];                                                              \
            snprintf(b_, sizeof b_, "CUDA error %s at line %d: %s", cudaGetErrorName(e_), \
                     __LINE__, cudaGetErrorString(e_));                                \
            throw CudaError(b_);                                                       \
        }                                                                              \
    } while (0)

enum { P_INDEP, P_STENCIL, P_TILE, P_HIST, P_RMW, P_BUTTERFLY, P_GATHER, P_SCAN, P_COUNT };
static const char* PNAME[P_COUNT] = {"indep", "stencil", "tile",   "hist",
                                     "rmw",   "butterfly", "gather", "scan"};

// --------------------------------------------------------------------------- //
// Knobs.  Every field can be set as key=value on the command line.
// --------------------------------------------------------------------------- //
struct VP {
    int pattern = P_STENCIL;
    // common
    int tpb = 256;         // threads per block (power of two, 32..1024)
    int cluster = 4;       // blocks per cluster for the DSM kernel (1, 2, 4, 8, 16)
    int blocks = 256;      // grid size (1-D patterns); multiple of cluster
    int ept = 4;           // elements per thread (power of two); tile = tpb*ept elements
    int intensity = 0;     // extra dependent FMAs per element (arithmetic intensity)
    int smem_extra = 0;    // extra unused shared memory per block in bytes (occupancy pressure)
    int access = 0;        // indep: 0 coalesced, 1 strided, 2 scattered
    int style = 0;         // stencil/tile DSM style: 0 pull (remote reads), 1 push (remote writes)
    int base_impl = 0;     // tile: 0 smem-tiled baseline, 1 global-memory baseline (like matmul_global)
                           // hist: 0 auto, 1 global atomics, 2 smem-privatised (must fit)
    int seed = 1;
    // indep
    int syncs = 1;         // sync points (rounds - 1)
    // stencil
    int tile = 1024;       // cells per block
    int radius = 1;        // stencil radius
    int steps = 8;         // time steps per launch (pyramid height / temporal blocking)
    int epochs = 4;        // launches (total time steps = steps*epochs)
    int depth = 1;         // values per cell (power of two): halo volume of a 2-D/3-D tile edge
    int op = 0;            // stencil: 0 average (jacobi/hotspot), 1 min + wall (pathfinder)
                           // butterfly: 0 Walsh-Hadamard (FFT-like), 1 min/max (sorting network)
    // tile (GEMM-like)
    int bn = 64;           // block tile columns (divides tpb)
    int bk = 32;           // K panel depth
    int gx = 32;           // grid x (the cluster runs along x and shares the A rows)
    int gy = 32;           // grid y
    int kdim = 1024;       // K
    // hist
    long long n = 1 << 22; // input elements
    int bins = 4096;
    int skew = 0;          // % of elements that fall into 32 hot bins (contention)
    // rmw
    int table = 4096;      // entries per table instance (<= 65536)
    int tx = 65536;        // transactions per instance
    int rmw_op = 0;        // 0 atomicAdd, 1 atomicCAS retry loop (lock-free, like atm's CAS)
    // gather
    int deg = 8;           // nonzeros per row
    int p_local = 50;      // % of reads inside the own block's slice
    int p_near = 30;       // % of reads inside +-near_w neighbouring blocks
    int near_w = 2;        // neighbourhood width in blocks
    // run control (not part of the virtual app)
    int reps = 1;          // timed repetitions per kernel
    int warmup = 0;        // untimed repetitions first
    int check = 1;         // 0 none, 1 CPU reference (sampled where expensive) + base-vs-DSM
    // derived
    int E = 0, LE = 0, clog = 0, dshift = 0, bm = 0;
    long long N = 0;
    float invw = 1.f;
};

static std::string g_id;  // optional id=... echoed in the output

// --------------------------------------------------------------------------- //
// Device helpers
// --------------------------------------------------------------------------- //
#define WA1 1.00010f
#define WB1 1.0e-5f
#define WA2 0.99990f
#define WB2 -1.0e-5f
#define HSQ 0.70710678f

// `k` dependent FMAs (k is even).  Values stay close to x, so wrong data still
// shows up in the checks.  The host reference uses the same float FMAs.
__host__ __device__ __forceinline__ float vwork(float x, int k) {
    for (int i = 0; i < k; i += 2) {
        x = fmaf(x, WA1, WB1);
        x = fmaf(x, WA2, WB2);
    }
    return x;
}

__host__ __device__ __forceinline__ unsigned vperm(unsigned j, unsigned mask, int access) {
    if (access == 1) return (j * 33u) & mask;                          // strided
    if (access == 2) return (j * 0x9E3779B1u + 0x7F4A7C15u) & mask;    // scattered
    return j;                                                          // coalesced
}

#ifndef VAPP_EMU
extern __shared__ __align__(16) unsigned char vsm_raw[];
#endif

// =========================================================================== //
// 0. indep: no communication
// =========================================================================== //
__global__ void vapp_base_indep(const float* __restrict__ in, float* __restrict__ out, VP p) {
    float* s = reinterpret_cast<float*>(VSM);
    const int E = p.E;
    const unsigned mask = E - 1;
    for (int t = 0; t <= p.syncs; ++t) {
        const long long base = ((long long)t * gridDim.x + blockIdx.x) * E;
        for (int j = threadIdx.x; j < E; j += blockDim.x) s[j] = in[base + vperm(j, mask, p.access)];
        __syncthreads();
        for (int j = threadIdx.x; j < E; j += blockDim.x)
            out[base + j] = vwork(s[j] + s[j ^ 1], p.intensity);
        __syncthreads();
    }
}

__global__ void vapp_dsm_indep(const float* __restrict__ in, float* __restrict__ out, VP p) {
    cg::cluster_group cl = cg::this_cluster();
    float* s = reinterpret_cast<float*>(VSM);
    const int E = p.E;
    const unsigned mask = E - 1;
    for (int t = 0; t <= p.syncs; ++t) {
        const long long base = ((long long)t * gridDim.x + blockIdx.x) * E;
        for (int j = threadIdx.x; j < E; j += blockDim.x) s[j] = in[base + vperm(j, mask, p.access)];
        cl.sync();  // the sync points are cluster barriers in the DSM version
        for (int j = threadIdx.x; j < E; j += blockDim.x)
            out[base + j] = vwork(s[j] + s[j ^ 1], p.intensity);
        __syncthreads();
    }
}

// =========================================================================== //
// 1. stencil: iterative halo exchange
//    cells x depth values, periodic domain, `steps` time steps per launch.
//    base: ghost zones of radius*steps cells on both sides, recomputed
//          (pyramid / temporal blocking, like pathfinder.cu and hotspot)
//    dsm : ghost zones only at the cluster edges; inside the cluster every step
//          exchanges a halo of `radius` cells with the neighbour blocks through
//          DSM (pull: read the neighbour's edge, push: write into its halo)
// =========================================================================== //
__host__ __device__ __forceinline__ long long wrapc(long long c, long long N) {
    c %= N;
    return c < 0 ? c + N : c;
}

__device__ __forceinline__ float st_update(const float* A, int q, const VP& p,
                                           const float* __restrict__ wall, long long widx) {
    const int D = p.depth, R = p.radius;
    float v;
    if (p.op == 0) {
        float acc = 0.f;
        for (int j = -R; j <= R; ++j) acc += A[q + j * D];
        v = acc * p.invw;
    } else {
        float m = A[q - R * D];
        for (int j = -R + 1; j <= R; ++j) m = fminf(m, A[q + j * D]);
        v = m + __ldg(&wall[widx]);
    }
    return vwork(v, p.intensity);
}

__global__ void vapp_base_stencil(const float* __restrict__ in, float* __restrict__ out,
                                  const float* __restrict__ wall, VP p, int epoch) {
    const int R = p.radius, T = p.steps, D = p.depth, TILE = p.tile, G = R * T;
    const int W = TILE + 2 * G;  // cells held by the block
    const long long N = p.N;     // cells in the domain
    float* A = reinterpret_cast<float*>(VSM);
    float* B = A + W * D;
    const long long start = (long long)blockIdx.x * TILE - G;
    for (int q = threadIdx.x; q < W * D; q += blockDim.x) {
        const int c = q >> p.dshift, d = q & (D - 1);
        A[q] = in[wrapc(start + c, N) * D + d];
    }
    __syncthreads();
    for (int s = 0; s < T; ++s) {
        const int lo = R * (s + 1), hi = W - R * (s + 1);
        const long long t = (long long)epoch * T + s;
        for (int q = lo * D + threadIdx.x; q < hi * D; q += blockDim.x) {
            const int c = q >> p.dshift, d = q & (D - 1);
            B[q] = st_update(A, q, p, wall, (t * N + wrapc(start + c, N)) * D + d);
        }
        __syncthreads();
        float* tmp = A; A = B; B = tmp;
    }
    for (int q = threadIdx.x; q < TILE * D; q += blockDim.x)
        out[(long long)blockIdx.x * TILE * D + q] = A[G * D + q];
}

__global__ void vapp_dsm_stencil(const float* __restrict__ in, float* __restrict__ out,
                                 const float* __restrict__ wall, VP p, int epoch) {
    cg::cluster_group cl = cg::this_cluster();
    const int C = (int)cl.num_blocks(), r = (int)cl.block_rank();
    const int R = p.radius, T = p.steps, D = p.depth, TILE = p.tile, G = R * T;
    const long long N = p.N;
    const int lext = (r == 0) ? G : R;          // ghost zone at the cluster's left edge
    const int rext = (r == C - 1) ? G : R;      // ghost zone at the cluster's right edge
    const int W = TILE + lext + rext;
    const int BUF = (C == 1) ? TILE + 2 * G : TILE + G + R;  // same layout in every block
    float* buf0 = reinterpret_cast<float*>(VSM);
    float* buf1 = buf0 + BUF * D;
    const long long start = (long long)blockIdx.x * TILE - lext;
    for (int q = threadIdx.x; q < W * D; q += blockDim.x) {
        const int c = q >> p.dshift, d = q & (D - 1);
        buf0[q] = in[wrapc(start + c, N) * D + d];
    }
    cl.sync();  // every block of the cluster is running and loaded
    const int lext_left = (r - 1 == 0) ? G : R;  // left neighbour's left extension
    for (int s = 0; s < T; ++s) {
        float* A = (s & 1) ? buf1 : buf0;
        float* B = (s & 1) ? buf0 : buf1;
        if (p.style == 0 && s > 0) {  // pull the halos of step s from the neighbours
            if (r > 0) {
                const float* nb = cl.map_shared_rank(A, r - 1);
                for (int q = threadIdx.x; q < R * D; q += blockDim.x)
                    A[q] = nb[(lext_left + TILE - R) * D + q];
            }
            if (r < C - 1) {
                const float* nb = cl.map_shared_rank(A, r + 1);
                for (int q = threadIdx.x; q < R * D; q += blockDim.x)
                    A[(lext + TILE) * D + q] = nb[R * D + q];
            }
            __syncthreads();
        }
        const int lo = (r == 0) ? R * (s + 1) : lext;
        const int hi = (r == C - 1) ? W - R * (s + 1) : lext + TILE;
        const long long t = (long long)epoch * T + s;
        for (int q = lo * D + threadIdx.x; q < hi * D; q += blockDim.x) {
            const int c = q >> p.dshift, d = q & (D - 1);
            B[q] = st_update(A, q, p, wall, (t * N + wrapc(start + c, N)) * D + d);
        }
        if (p.style == 1 && s < T - 1) {  // push my new edge cells into the neighbours' halos
            __syncthreads();
            if (r > 0) {
                float* nb = cl.map_shared_rank(B, r - 1);
                for (int q = threadIdx.x; q < R * D; q += blockDim.x)
                    nb[(lext_left + TILE) * D + q] = B[lext * D + q];
            }
            if (r < C - 1) {
                float* nb = cl.map_shared_rank(B, r + 1);
                for (int q = threadIdx.x; q < R * D; q += blockDim.x)
                    nb[q] = B[(lext + TILE - R) * D + q];
            }
        }
        cl.sync();
    }
    const float* A = (T & 1) ? buf1 : buf0;
    for (int q = threadIdx.x; q < TILE * D; q += blockDim.x)
        out[(long long)blockIdx.x * TILE * D + q] = A[lext * D + q];
}

// =========================================================================== //
// 2. tile: GEMM-like shared operand reuse.  C[M][Nc] = A[M][K] * B[K][Nc]
//    Block tile BM x BN (BM = tpb/BN*EPT).  Blocks with the same blockIdx.y
//    need the same A rows; the cluster runs along x, so the A panel is the
//    data the cluster can share (share fraction = BM / (BM + BN)).
//    base 0: smem tiles, every block loads its own A and B panels
//    base 1: global-memory baseline (like matmul_global, no smem)
//    dsm pull: each block loads 1 of C A panels, the others are read remotely
//    dsm push: multicast, each block loads 1/C of the A panel rows and writes
//              them into all C blocks (TMA-multicast style)
// =========================================================================== //
template <int EPT>
__device__ __forceinline__ void tile_fma(float (&acc)[EPT], const float* As, const float* Bs,
                                         int BK, int BN, int RG, int rg, int col) {
    for (int kk = 0; kk < BK; ++kk) {
        const float b = Bs[kk * BN + col];
#pragma unroll
        for (int i = 0; i < EPT; ++i) acc[i] = fmaf(As[(rg + i * RG) * BK + kk], b, acc[i]);
    }
}

template <int EPT>
__global__ void vapp_base_tile(const float* __restrict__ A, const float* __restrict__ B,
                               float* __restrict__ Cm, VP p) {
    const int BN = p.bn, BK = p.bk, RG = blockDim.x / BN, BM = RG * EPT, K = p.kdim;
    const long long NC = (long long)gridDim.x * BN;
    const int col = threadIdx.x % BN, rg = threadIdx.x / BN;
    const long long row0 = (long long)blockIdx.y * BM, col0 = (long long)blockIdx.x * BN;
    float acc[EPT];
#pragma unroll
    for (int i = 0; i < EPT; ++i) acc[i] = 0.f;
    if (p.base_impl == 1) {
        for (int k = 0; k < K; ++k) {
            const float b = B[(long long)k * NC + col0 + col];
#pragma unroll
            for (int i = 0; i < EPT; ++i)
                acc[i] = fmaf(A[(row0 + rg + i * RG) * K + k], b, acc[i]);
        }
    } else {
        float* As = reinterpret_cast<float*>(VSM);
        float* Bs = As + BM * BK;
        for (int kp = 0; kp < K; kp += BK) {
            for (int q = threadIdx.x; q < BM * BK; q += blockDim.x)
                As[q] = A[(row0 + q / BK) * K + kp + q % BK];
            for (int q = threadIdx.x; q < BK * BN; q += blockDim.x)
                Bs[q] = B[(long long)(kp + q / BN) * NC + col0 + q % BN];
            __syncthreads();
            tile_fma<EPT>(acc, As, Bs, BK, BN, RG, rg, col);
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < EPT; ++i)
        Cm[(row0 + rg + i * RG) * NC + col0 + col] = vwork(acc[i], p.intensity);
}

template <int EPT>
__global__ void vapp_dsm_tile(const float* __restrict__ A, const float* __restrict__ B,
                              float* __restrict__ Cm, VP p) {
    cg::cluster_group cl = cg::this_cluster();
    const int C = (int)cl.num_blocks(), r = (int)cl.block_rank();
    const int BN = p.bn, BK = p.bk, RG = blockDim.x / BN, BM = RG * EPT, K = p.kdim;
    const int np = K / BK;
    const long long NC = (long long)gridDim.x * BN;
    const int col = threadIdx.x % BN, rg = threadIdx.x / BN;
    const long long row0 = (long long)blockIdx.y * BM, col0 = (long long)blockIdx.x * BN;
    float acc[EPT];
#pragma unroll
    for (int i = 0; i < EPT; ++i) acc[i] = 0.f;
    if (p.style == 0) {  // pull
        float* As = reinterpret_cast<float*>(VSM);
        float* Bs = As + BM * BK;
        for (int ph = 0; ph < np; ph += C) {
            const int own = ph + r;
            if (own < np)
                for (int q = threadIdx.x; q < BM * BK; q += blockDim.x)
                    As[q] = A[(row0 + q / BK) * K + (long long)own * BK + q % BK];
            cl.sync();
            for (int i = 0; i < C && ph + i < np; ++i) {
                const int kp = (ph + i) * BK;
                for (int q = threadIdx.x; q < BK * BN; q += blockDim.x)
                    Bs[q] = B[(long long)(kp + q / BN) * NC + col0 + q % BN];
                __syncthreads();
                const float* Ar = (i == r) ? As : cl.map_shared_rank(As, i);
                tile_fma<EPT>(acc, Ar, Bs, BK, BN, RG, rg, col);
                __syncthreads();
            }
            cl.sync();
        }
    } else {  // push / multicast
        float* As0 = reinterpret_cast<float*>(VSM);
        float* As1 = As0 + BM * BK;
        float* Bs = As1 + BM * BK;
        const int my_rows = (BM - r + C - 1) / C;  // rows r, r+C, r+2C, ...
        cl.sync();
        for (int pi = 0; pi < np; ++pi) {
            float* Ab = (pi & 1) ? As1 : As0;
            const long long kp = (long long)pi * BK;
            for (int q = threadIdx.x; q < my_rows * BK; q += blockDim.x) {
                const int row = r + (q / BK) * C, kk = q % BK;
                const float v = A[(row0 + row) * K + kp + kk];
                for (int dst = 0; dst < C; ++dst) {
                    float* d = (dst == r) ? Ab : cl.map_shared_rank(Ab, dst);
                    d[row * BK + kk] = v;
                }
            }
            for (int q = threadIdx.x; q < BK * BN; q += blockDim.x)
                Bs[q] = B[(kp + q / BN) * NC + col0 + q % BN];
            cl.sync();
            tile_fma<EPT>(acc, Ab, Bs, BK, BN, RG, rg, col);
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < EPT; ++i)
        Cm[(row0 + rg + i * RG) * NC + col0 + col] = vwork(acc[i], p.intensity);
}

// =========================================================================== //
// 3. hist: scatter reduction (like histogram.cu / histogram-cluster.cu)
//    base: every block keeps all bins in its smem (or global atomics when the
//          table does not fit), then adds them to the global table
//    dsm : the bins are split over the cluster; updates go to the owner block
// =========================================================================== //
__global__ void vapp_base_hist(const int* __restrict__ in, int* __restrict__ bins,
                               float* __restrict__ sink, VP p) {
    const long long gtid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long gstride = (long long)gridDim.x * blockDim.x;
    float dummy = 0.f;
    if (p.base_impl == 1) {
        for (long long i = gtid; i < p.n; i += gstride) {
            const int v = in[i];
            if (p.intensity) dummy += vwork((float)v, p.intensity);
            atomicAdd(&bins[v], 1);
        }
    } else {
        int* s = reinterpret_cast<int*>(VSM);
        for (int b = threadIdx.x; b < p.bins; b += blockDim.x) s[b] = 0;
        __syncthreads();
        for (long long i = gtid; i < p.n; i += gstride) {
            const int v = in[i];
            if (p.intensity) dummy += vwork((float)v, p.intensity);
            atomicAdd(&s[v], 1);
        }
        __syncthreads();
        for (int b = threadIdx.x; b < p.bins; b += blockDim.x) atomicAdd(&bins[b], s[b]);
    }
    if (p.intensity) sink[gtid] = dummy;
}

__global__ void vapp_dsm_hist(const int* __restrict__ in, int* __restrict__ bins,
                              float* __restrict__ sink, VP p) {
    cg::cluster_group cl = cg::this_cluster();
    const int C = (int)cl.num_blocks(), r = (int)cl.block_rank();
    const int bpb = (p.bins + C - 1) / C;
    const long long gtid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long gstride = (long long)gridDim.x * blockDim.x;
    int* s = reinterpret_cast<int*>(VSM);
    for (int b = threadIdx.x; b < bpb; b += blockDim.x) s[b] = 0;
    cl.sync();
    float dummy = 0.f;
    for (long long i = gtid; i < p.n; i += gstride) {
        const int v = in[i];
        if (p.intensity) dummy += vwork((float)v, p.intensity);
        const int dst = v / bpb, off = v - dst * bpb;
        int* ds = (dst == r) ? s : cl.map_shared_rank(s, dst);
        atomicAdd(ds + off, 1);
    }
    cl.sync();
    for (int b = threadIdx.x; b < bpb; b += blockDim.x) {
        const int gb = r * bpb + b;
        if (gb < p.bins) atomicAdd(&bins[gb], s[b]);
    }
    if (p.intensity) sink[gtid] = dummy;
}

// =========================================================================== //
// 4. rmw: random read-modify-write transactions (like atm.cu, lock-free)
//    Every group of `cluster` blocks works on its own table instance.
//    base: the instance lives in global memory
//    dsm : the instance is split over the cluster's shared memories (entry e in
//          block e % C, slot e / C, exactly like atmKernel_clusterDistributed)
// =========================================================================== //
struct VTx {
    unsigned short from, to;
    int amt;
};

__device__ __forceinline__ void rmw_apply(int* a, int v, int op) {
    if (op == 0) {
        atomicAdd(a, v);
    } else {
        int old = *((volatile int*)a), assumed;
        do {
            assumed = old;
            old = atomicCAS(a, assumed, assumed + v);
        } while (old != assumed);
    }
}

__global__ void vapp_base_rmw(int* __restrict__ table, const VTx* __restrict__ txs,
                              float* __restrict__ sink, VP p) {
    const int C = p.cluster;
    const int g = blockIdx.x >> p.clog, r = blockIdx.x & (C - 1);
    int* T = table + (long long)g * p.table;
    const VTx* X = txs + (long long)g * p.tx;
    float dummy = 0.f;
    for (int i = r * blockDim.x + threadIdx.x; i < p.tx; i += C * blockDim.x) {
        const VTx t = X[i];
        if (p.intensity) dummy += vwork((float)t.amt, p.intensity);
        if (t.from == t.to) continue;
        rmw_apply(&T[t.from], -t.amt, p.rmw_op);
        rmw_apply(&T[t.to], t.amt, p.rmw_op);
    }
    if (p.intensity) sink[(long long)blockIdx.x * blockDim.x + threadIdx.x] = dummy;
}

__global__ void vapp_dsm_rmw(int* __restrict__ table, const VTx* __restrict__ txs,
                             float* __restrict__ sink, VP p) {
    cg::cluster_group cl = cg::this_cluster();
    const int C = (int)cl.num_blocks(), r = (int)cl.block_rank();
    const int g = blockIdx.x >> p.clog;
    int* T = table + (long long)g * p.table;
    const VTx* X = txs + (long long)g * p.tx;
    const int per = (p.table + C - 1) >> p.clog;
    int* s = reinterpret_cast<int*>(VSM);
    for (int o = threadIdx.x; o < per; o += blockDim.x) {
        const int e = (o << p.clog) + r;
        s[o] = e < p.table ? T[e] : 0;
    }
    cl.sync();
    float dummy = 0.f;
    for (int i = r * blockDim.x + threadIdx.x; i < p.tx; i += C * blockDim.x) {
        const VTx t = X[i];
        if (p.intensity) dummy += vwork((float)t.amt, p.intensity);
        if (t.from == t.to) continue;
        const int rf = t.from & (C - 1), rt = t.to & (C - 1);
        int* fa = ((rf == r) ? s : cl.map_shared_rank(s, rf)) + (t.from >> p.clog);
        int* ta = ((rt == r) ? s : cl.map_shared_rank(s, rt)) + (t.to >> p.clog);
        rmw_apply(fa, -t.amt, p.rmw_op);
        rmw_apply(ta, t.amt, p.rmw_op);
    }
    cl.sync();
    for (int o = threadIdx.x; o < per; o += blockDim.x) {
        const int e = (o << p.clog) + r;
        if (e < p.table) T[e] = s[o];
    }
    if (p.intensity) sink[(long long)blockIdx.x * blockDim.x + threadIdx.x] = dummy;
}

// =========================================================================== //
// 5. butterfly: log2(N) exchange stages, partner = i ^ 2^s (like fft-gpu.cu)
//    base: the first log2(E) stages in smem, then one relaunch per far stage
//          through global memory (DIT_FFT_MULTIPLE_KERNEL_RELAUNCH)
//    dsm : the first log2(E*C) stages in cluster DSM (cluster.sync per far
//          stage, like KERNAL_CLUSTER), the rest relaunched as in the base
// =========================================================================== //
__device__ __forceinline__ float bfly(float self, float other, bool upper, const VP& p) {
    float v;
    if (p.op == 0) v = upper ? (other - self) * HSQ : (self + other) * HSQ;
    else v = upper ? fmaxf(self, other) : fminf(self, other);
    return vwork(v, p.intensity);
}

__device__ __forceinline__ void bfly_global_stage(const float* __restrict__ in,
                                                  float* __restrict__ out, int s, const VP& p) {
    const long long half = p.N >> 1, m = 1LL << s;
    for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; q < half;
         q += (long long)gridDim.x * blockDim.x) {
        const long long lo = ((q >> s) << (s + 1)) | (q & (m - 1)), hi = lo | m;
        const float a = in[lo], b = in[hi];
        out[lo] = bfly(a, b, false, p);
        out[hi] = bfly(b, a, true, p);
    }
}

__global__ void vapp_base_butterfly(const float* __restrict__ in, float* __restrict__ out, VP p,
                                    int mode, int stage) {
    if (mode == 1) {
        bfly_global_stage(in, out, stage, p);
        return;
    }
    const int E = p.E;
    float* A = reinterpret_cast<float*>(VSM);
    float* B = A + E;
    const long long off = (long long)blockIdx.x * E;
    for (int j = threadIdx.x; j < E; j += blockDim.x) A[j] = in[off + j];
    __syncthreads();
    for (int s = 0; s < p.LE; ++s) {
        const int m = 1 << s;
        for (int j = threadIdx.x; j < E; j += blockDim.x) B[j] = bfly(A[j], A[j ^ m], (j & m) != 0, p);
        __syncthreads();
        float* t = A; A = B; B = t;
    }
    for (int j = threadIdx.x; j < E; j += blockDim.x) out[off + j] = A[j];
}

__global__ void vapp_dsm_butterfly(const float* __restrict__ in, float* __restrict__ out, VP p,
                                   int mode, int stage) {
    if (mode == 1) {
        bfly_global_stage(in, out, stage, p);
        return;
    }
    cg::cluster_group cl = cg::this_cluster();
    const int r = (int)cl.block_rank();
    const int E = p.E;
    float* A = reinterpret_cast<float*>(VSM);
    float* B = A + E;
    const long long off = (long long)blockIdx.x * E;
    for (int j = threadIdx.x; j < E; j += blockDim.x) A[j] = in[off + j];
    __syncthreads();
    const int ls = p.LE + p.clog;
    for (int s = 0; s < ls; ++s) {
        const bool cross = s >= p.LE;
        if (cross && s == p.LE) cl.sync();  // all blocks finished their local stages
        if (!cross) {
            const int m = 1 << s;
            for (int j = threadIdx.x; j < E; j += blockDim.x) B[j] = bfly(A[j], A[j ^ m], (j & m) != 0, p);
            __syncthreads();
        } else {
            const int rb = 1 << (s - p.LE);
            const float* src = cl.map_shared_rank(A, r ^ rb);
            const bool upper = (r & rb) != 0;
            for (int j = threadIdx.x; j < E; j += blockDim.x) B[j] = bfly(A[j], src[j], upper, p);
            cl.sync();
        }
        float* t = A; A = B; B = t;
    }
    for (int j = threadIdx.x; j < E; j += blockDim.x) out[off + j] = A[j];
}

// =========================================================================== //
// 6. gather: irregular reads (ELL SpMV y = M x, x sliced over the blocks)
//    base: own slice of x in smem, every other x element from global / L2
//    dsm : the cluster's x slices in DSM, only reads outside the cluster go to
//          global memory
// =========================================================================== //
__global__ void vapp_base_gather(const float* __restrict__ x, const int* __restrict__ col,
                                 const float* __restrict__ val, float* __restrict__ y, VP p) {
    const int E = p.E;
    float* xs = reinterpret_cast<float*>(VSM);
    const long long off = (long long)blockIdx.x * E, N = p.N;
    for (int j = threadIdx.x; j < E; j += blockDim.x) xs[j] = x[off + j];
    __syncthreads();
    for (int il = threadIdx.x; il < E; il += blockDim.x) {
        const long long i = off + il;
        float acc = 0.f;
        for (int d = 0; d < p.deg; ++d) {
            const int c = col[d * N + i];
            const float w = val[d * N + i];
            const float v = ((c >> p.LE) == (int)blockIdx.x) ? xs[c & (E - 1)] : __ldg(&x[c]);
            acc = fmaf(w, v, acc);
        }
        y[i] = vwork(acc, p.intensity);
    }
}

__global__ void vapp_dsm_gather(const float* __restrict__ x, const int* __restrict__ col,
                                const float* __restrict__ val, float* __restrict__ y, VP p) {
    cg::cluster_group cl = cg::this_cluster();
    const int C = (int)cl.num_blocks(), r = (int)cl.block_rank();
    const int E = p.E;
    float* xs = reinterpret_cast<float*>(VSM);
    const long long off = (long long)blockIdx.x * E, N = p.N;
    const int cb = blockIdx.x >> p.clog;
    for (int j = threadIdx.x; j < E; j += blockDim.x) xs[j] = x[off + j];
    cl.sync();
    for (int il = threadIdx.x; il < E; il += blockDim.x) {
        const long long i = off + il;
        float acc = 0.f;
        for (int d = 0; d < p.deg; ++d) {
            const int c = col[d * N + i];
            const float w = val[d * N + i];
            const int ob = c >> p.LE;
            float v;
            if ((ob >> p.clog) == cb) {
                const int rk = ob & (C - 1);
                const float* src = (rk == r) ? xs : cl.map_shared_rank(xs, rk);
                v = src[c & (E - 1)];
            } else {
                v = __ldg(&x[c]);
            }
            acc = fmaf(w, v, acc);
        }
        y[i] = vwork(acc, p.intensity);
    }
    cl.sync();
}

// =========================================================================== //
// 7. scan: chained block-to-block handoff (single-pass decoupled look-back)
//    base: every block looks back over its predecessors through global flags
//    dsm : prefixes inside the cluster through DSM, look-back only between
//          clusters (C times shorter chain)
// =========================================================================== //
__device__ __forceinline__ void publish(unsigned long long* st, long long i, unsigned flag, unsigned v) {
    atomicExch(st + i, ((unsigned long long)flag << 32) | v);
}

__device__ unsigned lookback(unsigned long long* st, long long id, unsigned agg) {
    if (id == 0) {
        publish(st, 0, 2, agg);
        return 0;
    }
    publish(st, id, 1, agg);
    unsigned excl = 0;
    long long j = id - 1;
    while (true) {
        unsigned long long v;
        do { v = *((volatile unsigned long long*)(st + j)); } while ((v >> 32) == 0);
        excl += (unsigned)v;
        if ((v >> 32) == 2) break;
        --j;
    }
    publish(st, id, 2, excl + agg);
    return excl;
}

// tile scan in smem: s[E] tile, ts[tpb] thread sums; returns the tile total
__device__ unsigned tile_scan(unsigned* s, unsigned* ts, const VP& p) {
    const int tid = threadIdx.x, T = blockDim.x, ept = p.ept;
    unsigned run = 0;
    for (int e = 0; e < ept; ++e) {
        run += s[tid * ept + e];
        s[tid * ept + e] = run;
    }
    ts[tid] = run;
    __syncthreads();
    for (int o = 1; o < T; o <<= 1) {
        const unsigned v = tid >= o ? ts[tid - o] : 0u;
        __syncthreads();
        ts[tid] += v;
        __syncthreads();
    }
    const unsigned ex = tid ? ts[tid - 1] : 0u;
    for (int e = 0; e < ept; ++e) s[tid * ept + e] += ex;
    const unsigned total = ts[T - 1];
    __syncthreads();
    return total;
}

__global__ void vapp_base_scan(const unsigned* __restrict__ in, unsigned* __restrict__ out,
                               unsigned long long* st, unsigned* ticket, float* __restrict__ sink, VP p) {
    const int E = p.E;
    unsigned* s = reinterpret_cast<unsigned*>(VSM);
    unsigned* ts = s + E;
    unsigned* misc = ts + blockDim.x;
    if (threadIdx.x == 0) misc[0] = atomicAdd(ticket, 1u);  // dynamic block id: safe look-back
    __syncthreads();
    const long long id = misc[0], off = id * E;
    float dummy = 0.f;
    for (int j = threadIdx.x; j < E; j += blockDim.x) {
        s[j] = in[off + j];
        if (p.intensity) dummy += vwork((float)s[j], p.intensity);
    }
    __syncthreads();
    const unsigned agg = tile_scan(s, ts, p);
    if (threadIdx.x == 0) misc[1] = lookback(st, id, agg);
    __syncthreads();
    for (int j = threadIdx.x; j < E; j += blockDim.x) out[off + j] = s[j] + misc[1];
    if (p.intensity) sink[(long long)blockIdx.x * blockDim.x + threadIdx.x] = dummy;
}

__global__ void vapp_dsm_scan(const unsigned* __restrict__ in, unsigned* __restrict__ out,
                              unsigned long long* st, unsigned* ticket, float* __restrict__ sink, VP p) {
    cg::cluster_group cl = cg::this_cluster();
    const int C = (int)cl.num_blocks(), r = (int)cl.block_rank();
    const int E = p.E;
    unsigned* s = reinterpret_cast<unsigned*>(VSM);
    unsigned* ts = s + E;
    unsigned* misc = ts + blockDim.x;  // [0] cluster id, [1] block total, [2] cluster prefix, [3] block prefix
    if (r == 0 && threadIdx.x == 0) misc[0] = atomicAdd(ticket, 1u);
    cl.sync();
    if (threadIdx.x == 0 && r != 0) misc[0] = *cl.map_shared_rank(&misc[0], 0);
    __syncthreads();
    const long long id = (long long)misc[0] * C + r, off = id * E;
    float dummy = 0.f;
    for (int j = threadIdx.x; j < E; j += blockDim.x) {
        s[j] = in[off + j];
        if (p.intensity) dummy += vwork((float)s[j], p.intensity);
    }
    __syncthreads();
    const unsigned agg = tile_scan(s, ts, p);
    if (threadIdx.x == 0) misc[1] = agg;
    cl.sync();
    if (threadIdx.x == 0) {
        unsigned before = 0, total = 0;
        for (int q = 0; q < C; ++q) {
            const unsigned a = (q == r) ? misc[1] : *cl.map_shared_rank(&misc[1], q);
            if (q < r) before += a;
            total += a;
        }
        if (r == 0) misc[2] = lookback(st, misc[0], total);
        misc[3] = before;
    }
    cl.sync();
    if (threadIdx.x == 0) misc[3] += (r == 0) ? misc[2] : *cl.map_shared_rank(&misc[2], 0);
    __syncthreads();
    for (int j = threadIdx.x; j < E; j += blockDim.x) out[off + j] = s[j] + misc[3];
    if (p.intensity) sink[(long long)blockIdx.x * blockDim.x + threadIdx.x] = dummy;
    cl.sync();  // rank 0's smem must outlive the remote reads
}

// =========================================================================== //
// Host side
// =========================================================================== //
static inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static inline uint64_t hsh(uint64_t seed, uint64_t stream, uint64_t i) {
    return mix64(mix64(seed * 0x100000001B3ull + stream) ^ i);
}
static inline float hfloat(uint64_t h) { return (float)(h >> 40) * (1.0f / 16777216.0f) - 0.5f; }

static bool is_pow2(long long v) { return v > 0 && (v & (v - 1)) == 0; }
static int ilog2(long long v) { int l = 0; while ((1LL << l) < v) ++l; return l; }

struct DevInfo {
    cudaDeviceProp prop;
    size_t optin = 0;
};

struct KRes {
    bool ran = false;
    double ms = -1, ms_min = -1;
    int launches = 0;
    size_t smem = 0;
    int occ = 0;           // base: blocks/SM; dsm: max active clusters
    std::string check = "n/a";
    double err = 0;
};

struct Result {
    std::string status = "OK";  // OK, WRONG, DSM_SKIPPED, INVALID, ERROR
    std::string note;
    KRes base, dsm;
    std::string pair_check = "n/a";
};

// ---- launching --------------------------------------------------------------
template <typename... ExpT, typename... ActT>
static void launch_k(void (*kern)(ExpT...), dim3 grid, dim3 block, size_t smem, int cluster,
                     ActT&&... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute attr[1];
    cfg.attrs = attr;
    cfg.numAttrs = 0;
    if (cluster > 0) {
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = cluster;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.numAttrs = 1;
    }
    CK(cudaLaunchKernelEx(&cfg, kern, std::forward<ActT>(args)...));
}

template <typename... ExpT>
static int prep_base(void (*kern)(ExpT...), int tpb, size_t smem, const DevInfo& di) {
    if (smem > di.optin)
        throw ConfigError("base kernel needs " + std::to_string(smem) + " B shared memory per block, GPU allows " +
                          std::to_string(di.optin));
    CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    int occ = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, tpb, smem));
    if (occ < 1) throw ConfigError("base kernel cannot be resident on an SM");
    return occ;
}

// returns max active clusters, 0 when the cluster cannot be scheduled
template <typename... ExpT>
static int prep_dsm(void (*kern)(ExpT...), dim3 grid, int tpb, size_t smem, int cluster,
                    const DevInfo& di, std::string& why) {
    if (smem > di.optin) {
        why = "DSM kernel needs " + std::to_string(smem) + " B shared memory per block, GPU allows " +
              std::to_string(di.optin);
        return 0;
    }
    CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    if (cluster > 8) {
        cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (e != cudaSuccess) {
            cudaGetLastError();
            why = std::string("non-portable cluster size not supported: ") + cudaGetErrorString(e);
            return 0;
        }
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(tpb);
    cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = cluster;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int mc = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&mc, kern, &cfg);
    if (e != cudaSuccess || mc < 1) {
        cudaGetLastError();
        why = "a " + std::to_string(cluster) + "-block cluster cannot be scheduled (" +
              (e == cudaSuccess ? std::string("max active clusters 0") : std::string(cudaGetErrorString(e))) + ")";
        return 0;
    }
    return mc;
}

// time reset+launch sequences: reset() is untimed, run() is timed
template <typename R, typename F>
static void time_runs(KRes& k, const VP& p, R reset, F run) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    std::vector<float> t;
    for (int i = 0; i < p.warmup + p.reps; ++i) {
        reset();
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(a));
        k.launches = run();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        CK(cudaGetLastError());
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        if (i >= p.warmup) t.push_back(ms);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    std::sort(t.begin(), t.end());
    k.ms = t[t.size() / 2];
    k.ms_min = t[0];
    k.ran = true;
}

// ---- comparison helpers ---------------------------------------------------
static void cmp_float(KRes& k, const std::vector<float>& got, const std::vector<float>& ref,
                      const std::vector<long long>& idx, double rel, double abs_tol) {
    double worst = 0;
    bool ok = true;
    for (size_t q = 0; q < idx.size(); ++q) {
        const double g = got[idx[q]], r = ref[q];
        const double d = std::fabs(g - r);
        const double lim = abs_tol + rel * std::fabs(r);
        if (!(d <= lim)) ok = false;  // also catches NaN
        worst = std::max(worst, d);
    }
    k.err = worst;
    k.check = ok ? "OK" : "ERROR";
}

static std::string pair_float(const std::vector<float>& a, const std::vector<float>& b, double rel) {
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double)a[i] - b[i]);
        const double lim = 1e-6 + rel * std::fabs((double)a[i]);
        if (!(d <= lim)) return "ERROR";
        worst = std::max(worst, d);
    }
    return "OK";
}

template <typename T>
static std::string exact_cmp(const std::vector<T>& a, const std::vector<T>& b) {
    return a == b ? "OK" : "ERROR";
}

template <typename T>
struct DBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DBuf(size_t count) : n(count) { CK(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T))); }
    ~DBuf() { if (p) cudaFree(p); }
    DBuf(const DBuf&) = delete;
    DBuf& operator=(const DBuf&) = delete;
    void up(const std::vector<T>& h) { CK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
    void zero() { CK(cudaMemset(p, 0, std::max<size_t>(1, n) * sizeof(T))); }
};

static void need_mem(double bytes) {
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    if (bytes > 0.85 * (double)fr)
        throw ConfigError("needs " + std::to_string((long long)(bytes / 1e6)) + " MB of device memory, " +
                          std::to_string((long long)(fr / 1e6)) + " MB free");
}

static std::vector<long long> sample_idx(long long n, int count, uint64_t seed) {
    std::vector<long long> v;
    if (n <= count) {
        for (long long i = 0; i < n; ++i) v.push_back(i);
    } else {
        for (int i = 0; i < count; ++i) v.push_back((long long)(hsh(seed, 99, i) % (uint64_t)n));
    }
    return v;
}

// Runs the DSM part when it can be scheduled; marks the result otherwise.
#define DSM_OR_SKIP(mc, why)                    \
    if ((mc) == 0) {                            \
        res.status = "DSM_SKIPPED";             \
        res.note = (why);                       \
        return;                                 \
    }

// =========================================================================== //
// Per-pattern runners
// =========================================================================== //
static void run_indep(const VP& p, const DevInfo& di, Result& res) {
    const long long N = (long long)p.blocks * p.E * (p.syncs + 1);
    need_mem(2.0 * N * 4);
    std::vector<float> h(N);
    for (long long i = 0; i < N; ++i) h[i] = hfloat(hsh(p.seed, 1, i));
    DBuf<float> din(N), dout(N);
    din.up(h);
    const size_t smem = (size_t)p.E * 4 + p.smem_extra;
    const dim3 grid(p.blocks), blk(p.tpb);
    res.base.smem = res.dsm.smem = smem;
    res.base.occ = prep_base(vapp_base_indep, p.tpb, smem, di);
    std::vector<float> ref;
    std::vector<long long> idx;
    if (p.check) {
        idx = sample_idx(N, 1 << 16, p.seed);
        const unsigned mask = p.E - 1;
        for (long long i : idx) {
            const long long base = i / p.E * p.E;
            const unsigned j = (unsigned)(i - base);
            ref.push_back(vwork(h[base + vperm(j, mask, p.access)] + h[base + vperm(j ^ 1, mask, p.access)], p.intensity));
        }
    }
    time_runs(res.base, p, [&] { dout.zero(); }, [&] { launch_k(vapp_base_indep, grid, blk, smem, 0, din.p, dout.p, p); return 1; });
    std::vector<float> ob = dout.down();
    if (p.check) cmp_float(res.base, ob, ref, idx, 1e-6, 1e-7);
    std::string why;
    res.dsm.occ = prep_dsm(vapp_dsm_indep, grid, p.tpb, smem, p.cluster, di, why);
    DSM_OR_SKIP(res.dsm.occ, why);
    time_runs(res.dsm, p, [&] { dout.zero(); }, [&] { launch_k(vapp_dsm_indep, grid, blk, smem, p.cluster, din.p, dout.p, p); return 1; });
    std::vector<float> od = dout.down();
    if (p.check) cmp_float(res.dsm, od, ref, idx, 1e-6, 1e-7);
    res.pair_check = pair_float(ob, od, 1e-6);
}

// CPU value of cell x (all depth values) after S steps from u0, using only the
// dependency cone of x.
static void stencil_cone(const VP& p, const std::vector<float>& u0, const std::vector<float>& wall,
                         long long x, int S, std::vector<float>& outv) {
    const int R = p.radius, D = p.depth;
    const long long N = p.N;
    int w = 2 * R * S + 1;
    std::vector<float> a((size_t)w * D), b((size_t)w * D);
    long long lo = x - (long long)R * S;
    for (int c = 0; c < w; ++c)
        for (int d = 0; d < D; ++d) a[(size_t)c * D + d] = u0[wrapc(lo + c, N) * D + d];
    for (int t = 0; t < S; ++t) {
        const int nw = w - 2 * R;
        for (int c = 0; c < nw; ++c) {
            const long long cell = wrapc(lo + R + c, N);
            for (int d = 0; d < D; ++d) {
                const float* A = &a[(size_t)(c + R) * D + d];
                float v;
                if (p.op == 0) {
                    float acc = 0.f;
                    for (int j = -R; j <= R; ++j) acc += A[j * D];
                    v = acc * p.invw;
                } else {
                    float m = A[-R * D];
                    for (int j = -R + 1; j <= R; ++j) m = std::fmin(m, A[j * D]);
                    v = m + wall[((long long)t * N + cell) * D + d];
                }
                b[(size_t)c * D + d] = vwork(v, p.intensity);
            }
        }
        std::swap(a, b);
        w = nw;
        lo += R;
    }
    outv.assign(a.begin(), a.begin() + D);
}

static void run_stencil(const VP& p, const DevInfo& di, Result& res) {
    const long long N = p.N, D = p.depth, ND = N * D;
    const long long S = (long long)p.steps * p.epochs;
    const long long wall_n = p.op == 1 ? S * ND : 1;
    need_mem(3.0 * ND * 4 + wall_n * 4.0);
    std::vector<float> u0(ND), wall(wall_n, 0.f);
    for (long long i = 0; i < ND; ++i) u0[i] = hfloat(hsh(p.seed, 2, i)) + 0.5f;
    if (p.op == 1)
        for (long long i = 0; i < wall_n; ++i) wall[i] = (float)(hsh(p.seed, 3, i) % 10) * 0.1f;
    DBuf<float> d0(ND), d1(ND), dw(wall_n), dsrc(ND);
    dsrc.up(u0);
    dw.up(wall);
    const int G = p.radius * p.steps;
    const size_t smem_b = (size_t)2 * (p.tile + 2 * G) * D * 4 + p.smem_extra;
    const size_t smem_d = (size_t)2 * (p.cluster == 1 ? p.tile + 2 * G : p.tile + G + p.radius) * D * 4 + p.smem_extra;
    res.base.smem = smem_b;
    res.dsm.smem = smem_d;
    const dim3 grid(p.blocks), blk(p.tpb);
    res.base.occ = prep_base(vapp_base_stencil, p.tpb, smem_b, di);
    float* fin = nullptr;
    auto reset = [&] { CK(cudaMemcpy(d0.p, dsrc.p, ND * 4, cudaMemcpyDeviceToDevice)); };
    auto run_with = [&](auto kern, size_t smem, int cl) {
        float* a = d0.p;
        float* b = d1.p;
        for (int e = 0; e < p.epochs; ++e) {
            launch_k(kern, grid, blk, smem, cl, a, b, dw.p, p, e);
            std::swap(a, b);
        }
        fin = a;
        return p.epochs;
    };
    time_runs(res.base, p, reset, [&] { return run_with(vapp_base_stencil, smem_b, 0); });
    std::vector<float> ob(ND);
    CK(cudaMemcpy(ob.data(), fin, ND * 4, cudaMemcpyDeviceToHost));
    std::vector<float> ref;
    std::vector<long long> idx;
    const double cone_cost = (double)p.radius * S * S * D * (2 * p.radius + 1 + p.intensity);
    if (p.check && cone_cost * 32 < 4e9) {
        const int ns = (int)std::max(1.0, std::min(64.0, 4e9 / std::max(1.0, cone_cost)));
        std::vector<float> v;
        for (long long x : sample_idx(N, ns, p.seed)) {
            stencil_cone(p, u0, wall, x, (int)S, v);
            for (int d = 0; d < D; ++d) {
                idx.push_back(x * D + d);
                ref.push_back(v[d]);
            }
        }
        cmp_float(res.base, ob, ref, idx, 1e-4, 1e-5);
    } else if (p.check) {
        res.base.check = "skipped";
    }
    std::string why;
    res.dsm.occ = prep_dsm(vapp_dsm_stencil, grid, p.tpb, smem_d, p.cluster, di, why);
    DSM_OR_SKIP(res.dsm.occ, why);
    time_runs(res.dsm, p, reset, [&] { return run_with(vapp_dsm_stencil, smem_d, p.cluster); });
    std::vector<float> od(ND);
    CK(cudaMemcpy(od.data(), fin, ND * 4, cudaMemcpyDeviceToHost));
    if (!idx.empty()) cmp_float(res.dsm, od, ref, idx, 1e-4, 1e-5);
    else if (p.check) res.dsm.check = "skipped";
    res.pair_check = pair_float(ob, od, 1e-5);
}

template <int EPT>
static void run_tile_t(const VP& p, const DevInfo& di, Result& res) {
    const int BN = p.bn, BK = p.bk, BM = p.bm, K = p.kdim;
    const long long M = (long long)p.gy * BM, NC = (long long)p.gx * BN;
    need_mem(4.0 * (M * K + (long long)K * NC + M * NC));
    std::vector<float> hA(M * K), hB((long long)K * NC);
    for (long long i = 0; i < M * K; ++i) hA[i] = hfloat(hsh(p.seed, 4, i));
    for (long long i = 0; i < (long long)K * NC; ++i) hB[i] = hfloat(hsh(p.seed, 5, i));
    DBuf<float> dA(M * K), dB((long long)K * NC), dC(M * NC);
    dA.up(hA);
    dB.up(hB);
    const dim3 grid(p.gx, p.gy), blk(p.tpb);
    const size_t smem_b = (p.base_impl == 1 ? 0 : (size_t)(BM * BK + BK * BN) * 4) + p.smem_extra;
    const size_t smem_d = (size_t)((p.style == 0 ? 1 : 2) * BM * BK + BK * BN) * 4 + p.smem_extra;
    res.base.smem = smem_b;
    res.dsm.smem = smem_d;
    res.base.occ = prep_base(vapp_base_tile<EPT>, p.tpb, smem_b, di);
    std::vector<float> ref;
    std::vector<long long> idx;
    std::vector<double> mag;
    if (p.check) {
        idx = sample_idx(M * NC, 2048, p.seed);
        for (long long o : idx) {
            const long long row = o / NC, c = o % NC;
            double s = 0, sa = 0;
            for (int k = 0; k < K; ++k) {
                const double t = (double)hA[row * K + k] * hB[(long long)k * NC + c];
                s += t;
                sa += std::fabs(t);
            }
            ref.push_back(vwork((float)s, p.intensity));
            mag.push_back(sa);
        }
    }
    auto check_tile = [&](KRes& k, const std::vector<float>& got) {
        bool ok = true;
        double worst = 0;
        for (size_t q = 0; q < idx.size(); ++q) {
            const double d = std::fabs((double)got[idx[q]] - ref[q]);
            if (!(d <= 1e-4 * mag[q] + 1e-4)) ok = false;
            worst = std::max(worst, d);
        }
        k.err = worst;
        k.check = ok ? "OK" : "ERROR";
    };
    time_runs(res.base, p, [&] { dC.zero(); }, [&] { launch_k(vapp_base_tile<EPT>, grid, blk, smem_b, 0, dA.p, dB.p, dC.p, p); return 1; });
    std::vector<float> ob = dC.down();
    if (p.check) check_tile(res.base, ob);
    std::string why;
    res.dsm.occ = prep_dsm(vapp_dsm_tile<EPT>, grid, p.tpb, smem_d, p.cluster, di, why);
    DSM_OR_SKIP(res.dsm.occ, why);
    time_runs(res.dsm, p, [&] { dC.zero(); }, [&] { launch_k(vapp_dsm_tile<EPT>, grid, blk, smem_d, p.cluster, dA.p, dB.p, dC.p, p); return 1; });
    std::vector<float> od = dC.down();
    if (p.check) check_tile(res.dsm, od);
    res.pair_check = pair_float(ob, od, 1e-5);
}

static void run_tile(const VP& p, const DevInfo& di, Result& res) {
    switch (p.ept) {
        case 1: run_tile_t<1>(p, di, res); break;
        case 2: run_tile_t<2>(p, di, res); break;
        case 4: run_tile_t<4>(p, di, res); break;
        case 8: run_tile_t<8>(p, di, res); break;
        default: throw ConfigError("tile: ept must be 1, 2, 4 or 8");
    }
}

static void run_hist(VP p, const DevInfo& di, Result& res) {
    need_mem(p.n * 4.0 + p.bins * 4.0 + (double)p.blocks * p.tpb * 4);
    std::vector<int> h(p.n);
    std::vector<int> ref(p.bins, 0);
    const int hot = std::min(32, p.bins), stride = std::max(1, p.bins / hot);
    for (long long i = 0; i < p.n; ++i) {
        const uint64_t a = hsh(p.seed, 6, i);
        int v = ((int)(a % 100) < p.skew) ? (int)((a >> 8) % hot) * stride : (int)((a >> 8) % p.bins);
        h[i] = v;
        ref[v]++;
    }
    DBuf<int> din(p.n), dbins(p.bins);
    DBuf<float> sink((size_t)p.blocks * p.tpb);
    din.up(h);
    const size_t smem_priv = (size_t)p.bins * 4 + p.smem_extra;
    if (p.base_impl == 0) p.base_impl = smem_priv <= di.optin ? 2 : 1;  // auto
    if (p.base_impl == 2 && smem_priv > di.optin) throw ConfigError("hist: the bins do not fit in one block's shared memory");
    const size_t smem_b = (p.base_impl == 2 ? (size_t)p.bins * 4 : 0) + p.smem_extra;
    const int bpb = (p.bins + p.cluster - 1) / p.cluster;
    const size_t smem_d = (size_t)bpb * 4 + p.smem_extra;
    res.base.smem = smem_b;
    res.dsm.smem = smem_d;
    res.note = p.base_impl == 2 ? "base=smem-privatised" : "base=global-atomics";
    const dim3 grid(p.blocks), blk(p.tpb);
    res.base.occ = prep_base(vapp_base_hist, p.tpb, smem_b, di);
    time_runs(res.base, p, [&] { dbins.zero(); }, [&] { launch_k(vapp_base_hist, grid, blk, smem_b, 0, din.p, dbins.p, sink.p, p); return 1; });
    std::vector<int> ob = dbins.down();
    if (p.check) res.base.check = exact_cmp(ob, ref);
    std::string why;
    res.dsm.occ = prep_dsm(vapp_dsm_hist, grid, p.tpb, smem_d, p.cluster, di, why);
    DSM_OR_SKIP(res.dsm.occ, why);
    time_runs(res.dsm, p, [&] { dbins.zero(); }, [&] { launch_k(vapp_dsm_hist, grid, blk, smem_d, p.cluster, din.p, dbins.p, sink.p, p); return 1; });
    std::vector<int> od = dbins.down();
    if (p.check) res.dsm.check = exact_cmp(od, ref);
    res.pair_check = exact_cmp(ob, od);
}

static void run_rmw(const VP& p, const DevInfo& di, Result& res) {
    const long long inst = p.blocks / p.cluster;
    need_mem(inst * (p.table * 8.0 + p.tx * 8.0));
    std::vector<int> t0(inst * p.table);
    std::vector<VTx> tx(inst * p.tx);
    for (size_t i = 0; i < t0.size(); ++i) t0[i] = (int)(hsh(p.seed, 7, i) % 100000);
    const int hot = std::min(32, p.table);
    for (size_t i = 0; i < tx.size(); ++i) {
        const uint64_t a = hsh(p.seed, 8, i), b = hsh(p.seed, 9, i);
        auto pick = [&](uint64_t h) {
            return (int)(h % 100) < p.skew ? (unsigned short)((h >> 8) % hot) : (unsigned short)((h >> 8) % p.table);
        };
        tx[i].from = pick(a);
        tx[i].to = pick(b);
        tx[i].amt = 1 + (int)((a >> 40) % 10000);
    }
    std::vector<int> ref = t0;
    for (long long g = 0; g < inst; ++g)
        for (int i = 0; i < p.tx; ++i) {
            const VTx& t = tx[g * p.tx + i];
            if (t.from == t.to) continue;
            int* T = &ref[g * p.table];
            T[t.from] = (int)((unsigned)T[t.from] - (unsigned)t.amt);
            T[t.to] = (int)((unsigned)T[t.to] + (unsigned)t.amt);
        }
    DBuf<int> dt(t0.size()), dt0(t0.size());
    DBuf<VTx> dx(tx.size());
    DBuf<float> sink((size_t)p.blocks * p.tpb);
    dt0.up(t0);
    dx.up(tx);
    const size_t smem_b = p.smem_extra;
    const size_t smem_d = (size_t)((p.table + p.cluster - 1) / p.cluster) * 4 + p.smem_extra;
    res.base.smem = smem_b;
    res.dsm.smem = smem_d;
    const dim3 grid(p.blocks), blk(p.tpb);
    auto reset = [&] { CK(cudaMemcpy(dt.p, dt0.p, t0.size() * 4, cudaMemcpyDeviceToDevice)); };
    res.base.occ = prep_base(vapp_base_rmw, p.tpb, smem_b, di);
    time_runs(res.base, p, reset, [&] { launch_k(vapp_base_rmw, grid, blk, smem_b, 0, dt.p, dx.p, sink.p, p); return 1; });
    std::vector<int> ob = dt.down();
    if (p.check) res.base.check = exact_cmp(ob, ref);
    std::string why;
    res.dsm.occ = prep_dsm(vapp_dsm_rmw, grid, p.tpb, smem_d, p.cluster, di, why);
    DSM_OR_SKIP(res.dsm.occ, why);
    time_runs(res.dsm, p, reset, [&] { launch_k(vapp_dsm_rmw, grid, blk, smem_d, p.cluster, dt.p, dx.p, sink.p, p); return 1; });
    std::vector<int> od = dt.down();
    if (p.check) res.dsm.check = exact_cmp(od, ref);
    res.pair_check = exact_cmp(ob, od);
}

static void run_butterfly(const VP& p, const DevInfo& di, Result& res) {
    const long long N = p.N;
    const int LN = ilog2(N);
    need_mem(3.0 * N * 4);
    std::vector<float> h(N);
    for (long long i = 0; i < N; ++i) h[i] = hfloat(hsh(p.seed, 10, i));
    DBuf<float> src(N), b0(N), b1(N);
    src.up(h);
    const size_t smem = (size_t)2 * p.E * 4 + p.smem_extra;
    res.base.smem = res.dsm.smem = smem;
    const dim3 grid(p.blocks), blk(p.tpb);
    res.base.occ = prep_base(vapp_base_butterfly, p.tpb, smem, di);
    float* fin = nullptr;
    auto run_with = [&](auto kern, int cl, int first_global) {
        launch_k(kern, grid, blk, smem, cl, src.p, b0.p, p, 0, 0);
        float* a = b0.p;
        float* b = b1.p;
        int n = 1;
        for (int s = first_global; s < LN; ++s, ++n) {
            launch_k(kern, grid, blk, smem, cl, (const float*)a, b, p, 1, s);
            std::swap(a, b);
        }
        fin = a;
        return n;
    };
    std::vector<float> ref;
    std::vector<long long> idx;
    const double cost = (double)N * LN * (2 + p.intensity);
    if (p.check && cost < 3e9) {
        std::vector<float> a = h, b(N);
        for (int s = 0; s < LN; ++s) {
            const long long m = 1LL << s;
            for (long long i = 0; i < N; ++i) {
                const bool up = (i & m) != 0;
                const float self = a[i], other = a[i ^ m];
                float v;
                if (p.op == 0) v = up ? (other - self) * HSQ : (self + other) * HSQ;
                else v = up ? std::fmax(self, other) : std::fmin(self, other);
                b[i] = vwork(v, p.intensity);
            }
            std::swap(a, b);
        }
        idx.resize(N);
        for (long long i = 0; i < N; ++i) idx[i] = i;
        ref.swap(a);
    }
    time_runs(res.base, p, [] {}, [&] { return run_with(vapp_base_butterfly, 0, p.LE); });
    std::vector<float> ob(N);
    CK(cudaMemcpy(ob.data(), fin, N * 4, cudaMemcpyDeviceToHost));
    if (!idx.empty()) cmp_float(res.base, ob, ref, idx, 1e-4, 1e-5);
    else if (p.check) res.base.check = "skipped";
    std::string why;
    res.dsm.occ = prep_dsm(vapp_dsm_butterfly, grid, p.tpb, smem, p.cluster, di, why);
    DSM_OR_SKIP(res.dsm.occ, why);
    time_runs(res.dsm, p, [] {}, [&] { return run_with(vapp_dsm_butterfly, p.cluster, p.LE + p.clog); });
    std::vector<float> od(N);
    CK(cudaMemcpy(od.data(), fin, N * 4, cudaMemcpyDeviceToHost));
    if (!idx.empty()) cmp_float(res.dsm, od, ref, idx, 1e-4, 1e-5);
    else if (p.check) res.dsm.check = "skipped";
    res.pair_check = pair_float(ob, od, 1e-5);
}

static void run_gather(const VP& p, const DevInfo& di, Result& res) {
    const long long N = p.N, NZ = N * p.deg;
    need_mem(N * 8.0 + NZ * 8.0);
    std::vector<float> x(N), val(NZ);
    std::vector<int> col(NZ);
    for (long long i = 0; i < N; ++i) x[i] = hfloat(hsh(p.seed, 11, i));
    const long long E = p.E;
    for (long long i = 0; i < N; ++i) {
        const long long b = i / E;
        for (int d = 0; d < p.deg; ++d) {
            const uint64_t a = hsh(p.seed, 12, i * p.deg + d);
            const int u = (int)(a % 100);
            const long long within = (long long)((a >> 8) % (uint64_t)E);
            long long c;
            if (u < p.p_local) {
                c = b * E + within;
            } else if (u < p.p_local + p.p_near) {
                const long long w = p.near_w;
                long long off = (long long)((a >> 40) % (uint64_t)(2 * w + 1)) - w;
                if (off == 0) off = ((a >> 50) & 1) ? 1 : -1;
                c = wrapc(b + off, p.blocks) * E + within;
            } else {
                c = (long long)((a >> 20) % (uint64_t)N);
            }
            col[d * N + i] = (int)c;
            val[d * N + i] = hfloat(hsh(p.seed, 13, i * p.deg + d));
        }
    }
    DBuf<float> dx(N), dval(NZ), dy(N);
    DBuf<int> dcol(NZ);
    dx.up(x);
    dval.up(val);
    dcol.up(col);
    const size_t smem = (size_t)p.E * 4 + p.smem_extra;
    res.base.smem = res.dsm.smem = smem;
    const dim3 grid(p.blocks), blk(p.tpb);
    res.base.occ = prep_base(vapp_base_gather, p.tpb, smem, di);
    std::vector<float> ref;
    std::vector<long long> idx;
    if (p.check) {
        idx = sample_idx(N, 1 << 16, p.seed);
        for (long long i : idx) {
            float acc = 0.f;
            for (int d = 0; d < p.deg; ++d) acc = std::fma(val[d * N + i], x[col[d * N + i]], acc);
            ref.push_back(vwork(acc, p.intensity));
        }
    }
    time_runs(res.base, p, [&] { dy.zero(); }, [&] { launch_k(vapp_base_gather, grid, blk, smem, 0, dx.p, dcol.p, dval.p, dy.p, p); return 1; });
    std::vector<float> ob = dy.down();
    if (p.check) cmp_float(res.base, ob, ref, idx, 1e-6, 1e-7);
    std::string why;
    res.dsm.occ = prep_dsm(vapp_dsm_gather, grid, p.tpb, smem, p.cluster, di, why);
    DSM_OR_SKIP(res.dsm.occ, why);
    time_runs(res.dsm, p, [&] { dy.zero(); }, [&] { launch_k(vapp_dsm_gather, grid, blk, smem, p.cluster, dx.p, dcol.p, dval.p, dy.p, p); return 1; });
    std::vector<float> od = dy.down();
    if (p.check) cmp_float(res.dsm, od, ref, idx, 1e-6, 1e-7);
    res.pair_check = pair_float(ob, od, 1e-6);
}

static void run_scan(const VP& p, const DevInfo& di, Result& res) {
    const long long N = p.N;
    need_mem(N * 8.0 + p.blocks * 8.0);
    std::vector<unsigned> h(N), ref(N);
    unsigned run = 0;
    for (long long i = 0; i < N; ++i) {
        h[i] = (unsigned)(hsh(p.seed, 14, i) % 1000);
        run += h[i];
        ref[i] = run;
    }
    DBuf<unsigned> din(N), dout(N), ticket(1);
    DBuf<unsigned long long> st(p.blocks + 1);
    DBuf<float> sink((size_t)p.blocks * p.tpb);
    din.up(h);
    const size_t smem = (size_t)(p.E + p.tpb + 4) * 4 + p.smem_extra;
    res.base.smem = res.dsm.smem = smem;
    const dim3 grid(p.blocks), blk(p.tpb);
    auto reset = [&] { st.zero(); ticket.zero(); dout.zero(); };
    res.base.occ = prep_base(vapp_base_scan, p.tpb, smem, di);
    time_runs(res.base, p, reset, [&] { launch_k(vapp_base_scan, grid, blk, smem, 0, din.p, dout.p, st.p, ticket.p, sink.p, p); return 1; });
    std::vector<unsigned> ob = dout.down();
    if (p.check) res.base.check = exact_cmp(ob, ref);
    std::string why;
    res.dsm.occ = prep_dsm(vapp_dsm_scan, grid, p.tpb, smem, p.cluster, di, why);
    DSM_OR_SKIP(res.dsm.occ, why);
    time_runs(res.dsm, p, reset, [&] { launch_k(vapp_dsm_scan, grid, blk, smem, p.cluster, din.p, dout.p, st.p, ticket.p, sink.p, p); return 1; });
    std::vector<unsigned> od = dout.down();
    if (p.check) res.dsm.check = exact_cmp(od, ref);
    res.pair_check = exact_cmp(ob, od);
}

// =========================================================================== //
// Arguments
// =========================================================================== //
struct Knob {
    const char* name;
    int VP::*i;
    long long VP::*l;
    const char* help;
};

#define KI(f, h) {#f, &VP::f, nullptr, h}
#define KL(f, h) {#f, nullptr, &VP::f, h}
static const Knob KNOBS[] = {
    KI(tpb, "threads per block (power of two 32..1024)"),
    KI(cluster, "blocks per cluster of the DSM kernel (1,2,4,8,16)"),
    KI(blocks, "grid size for 1-D patterns (multiple of cluster)"),
    KI(ept, "elements per thread (power of two); tile = tpb*ept"),
    KI(intensity, "extra dependent FMAs per element (even)"),
    KI(smem_extra, "extra shared memory per block in bytes (occupancy pressure)"),
    KI(access, "indep: 0 coalesced, 1 strided, 2 scattered"),
    KI(style, "stencil/tile DSM style: 0 pull (remote reads), 1 push (remote writes)"),
    KI(base_impl, "tile: 0 smem baseline, 1 global baseline; hist: 0 auto, 1 global atomics, 2 smem"),
    KI(seed, "input seed"),
    KI(syncs, "indep: sync points"),
    KI(tile, "stencil: cells per block"),
    KI(radius, "stencil: radius"),
    KI(steps, "stencil: time steps per launch (ghost zone = radius*steps)"),
    KI(epochs, "stencil: launches"),
    KI(depth, "stencil: values per cell (power of two, halo volume)"),
    KI(op, "stencil: 0 average, 1 min+wall; butterfly: 0 Walsh-Hadamard, 1 min/max"),
    KI(bn, "tile: block tile columns (divides tpb)"),
    KI(bk, "tile: K panel depth"),
    KI(gx, "tile: grid x (multiple of cluster)"),
    KI(gy, "tile: grid y"),
    KI(kdim, "tile: K (multiple of bk)"),
    KL(n, "hist: input elements"),
    KI(bins, "hist: bins"),
    KI(skew, "hist/rmw: % of updates that hit 32 hot entries"),
    KI(table, "rmw: entries per table instance (<= 65536)"),
    KI(tx, "rmw: transactions per instance"),
    KI(rmw_op, "rmw: 0 atomicAdd, 1 atomicCAS loop"),
    KI(deg, "gather: nonzeros per row"),
    KI(p_local, "gather: % of reads in the own block's slice"),
    KI(p_near, "gather: % of reads in the +-near_w neighbouring blocks"),
    KI(near_w, "gather: neighbourhood width in blocks"),
    KI(reps, "timed repetitions (median is reported)"),
    KI(warmup, "untimed repetitions before timing"),
    KI(check, "0 no checks, 1 CPU reference + base-vs-DSM comparison"),
};

static void usage() {
    printf("vapp.bin key=value ...   (pattern=");
    for (int i = 0; i < P_COUNT; ++i) printf("%s%s", PNAME[i], i + 1 < P_COUNT ? "|" : ")\n");
    printf("vapp.bin batch=<file> [reps=5 warmup=1 ...]   one 'key=value ...' line per virtual app, CSV to stdout\n");
    printf("  id=<text>  label echoed in the output\n");
    VP d;
    for (const Knob& k : KNOBS)
        printf("  %-11s default %-9lld %s\n", k.name, k.i ? (long long)(d.*(k.i)) : d.*(k.l), k.help);
}

static void set_kv(VP& p, const std::string& key, const std::string& val) {
    if (key == "pattern") {
        for (int i = 0; i < P_COUNT; ++i)
            if (val == PNAME[i]) { p.pattern = i; return; }
        throw std::invalid_argument("unknown pattern '" + val + "'");
    }
    if (key == "id") { g_id = val; return; }
    for (const Knob& k : KNOBS) {
        if (key != k.name) continue;
        char* end = nullptr;
        const long long v = strtoll(val.c_str(), &end, 10);
        if (!end || *end) throw std::invalid_argument("bad value for " + key + ": '" + val + "'");
        if (k.i) p.*(k.i) = (int)v;
        else p.*(k.l) = v;
        return;
    }
    throw std::invalid_argument("unknown knob '" + key + "' (run with 'help')");
}

static void parse_tokens(VP& p, const std::vector<std::string>& toks) {
    for (const std::string& t : toks) {
        if (t.empty()) continue;
        const size_t eq = t.find('=');
        if (eq == std::string::npos) throw std::invalid_argument("expected key=value, got '" + t + "'");
        std::string k = t.substr(0, eq);
        while (!k.empty() && k[0] == '-') k.erase(0, 1);  // accept --key=value too
        set_kv(p, k, t.substr(eq + 1));
    }
}

// validation + derived values; throws invalid_argument (bad knob) or ConfigError (does not fit)
static void derive(VP& p) {
    auto req = [](bool c, const std::string& m) { if (!c) throw std::invalid_argument(m); };
    req(is_pow2(p.tpb) && p.tpb >= 32 && p.tpb <= 1024, "tpb must be a power of two 32..1024");
    req(is_pow2(p.cluster) && p.cluster <= 16, "cluster must be 1, 2, 4, 8 or 16");
    req(is_pow2(p.ept) && p.ept <= 64, "ept must be a power of two <= 64");
    req(p.intensity >= 0 && p.intensity <= 4096, "intensity must be 0..4096");
    if (p.intensity & 1) p.intensity += 1;
    req(p.smem_extra >= 0, "smem_extra must be >= 0");
    req(p.reps >= 1 && p.warmup >= 0, "reps >= 1, warmup >= 0");
    p.clog = ilog2(p.cluster);
    p.E = p.tpb * p.ept;
    p.LE = ilog2(p.E);
    if (p.pattern != P_TILE) {
        req(p.blocks >= p.cluster && p.blocks % p.cluster == 0, "blocks must be a multiple of cluster");
        req((long long)p.blocks * p.tpb < (1LL << 31), "too many threads");
    }
    switch (p.pattern) {
        case P_INDEP:
            req(p.syncs >= 0 && p.syncs <= 64, "syncs must be 0..64");
            req(p.access >= 0 && p.access <= 2, "access must be 0, 1 or 2");
            p.N = (long long)p.blocks * p.E;
            break;
        case P_STENCIL:
            req(p.radius >= 1 && p.radius <= 16, "radius must be 1..16");
            req(p.steps >= 1 && p.epochs >= 1, "steps, epochs >= 1");
            req(is_pow2(p.depth) && p.depth <= 64, "depth must be a power of two <= 64");
            req(p.tile >= 2 * p.radius, "tile must be >= 2*radius");
            req(p.op == 0 || p.op == 1, "stencil op must be 0 or 1");
            req(p.style == 0 || p.style == 1, "style must be 0 or 1");
            p.dshift = ilog2(p.depth);
            p.N = (long long)p.blocks * p.tile;
            p.invw = 1.0f / (float)(2 * p.radius + 1);
            break;
        case P_TILE:
            req(p.bn >= 1 && p.bn <= p.tpb && p.tpb % p.bn == 0, "bn must divide tpb");
            req(p.ept <= 8, "tile: ept must be 1, 2, 4 or 8");
            req(p.bk >= 1 && p.kdim % p.bk == 0, "kdim must be a multiple of bk");
            req(p.gx >= p.cluster && p.gx % p.cluster == 0, "gx must be a multiple of cluster");
            req(p.gy >= 1 && p.gy <= 65535, "gy must be 1..65535");
            req(p.base_impl == 0 || p.base_impl == 1, "tile base_impl must be 0 or 1");
            req(p.style == 0 || p.style == 1, "style must be 0 or 1");
            p.bm = p.tpb / p.bn * p.ept;
            p.blocks = p.gx * p.gy;
            break;
        case P_HIST:
            req(p.n >= 1 && p.n < (1LL << 31), "n must be 1..2^31");
            req(p.bins >= p.cluster, "bins must be >= cluster");
            req(p.skew >= 0 && p.skew <= 100, "skew must be 0..100");
            req(p.base_impl >= 0 && p.base_impl <= 2, "hist base_impl must be 0, 1 or 2");
            break;
        case P_RMW:
            req(p.table >= p.cluster && p.table <= 65536, "table must be cluster..65536");
            req(p.tx >= 1, "tx >= 1");
            req(p.skew >= 0 && p.skew <= 100, "skew must be 0..100");
            req(p.rmw_op == 0 || p.rmw_op == 1, "rmw_op must be 0 or 1");
            break;
        case P_BUTTERFLY:
            req(is_pow2(p.blocks), "butterfly: blocks must be a power of two");
            req(p.E >= 2, "butterfly: tpb*ept must be >= 2");
            req(p.op == 0 || p.op == 1, "butterfly op must be 0 or 1");
            p.N = (long long)p.blocks * p.E;
            break;
        case P_GATHER:
            req(p.deg >= 1 && p.deg <= 256, "deg must be 1..256");
            req(p.p_local >= 0 && p.p_near >= 0 && p.p_local + p.p_near <= 100, "p_local + p_near <= 100");
            req(p.near_w >= 1, "near_w >= 1");
            p.N = (long long)p.blocks * p.E;
            req(p.N < (1LL << 31), "gather: blocks*tpb*ept must be < 2^31");
            break;
        case P_SCAN:
            p.N = (long long)p.blocks * p.E;
            break;
    }
}

static Result run_one(VP p, const DevInfo& di) {
    Result res;
    try {
        derive(p);
        switch (p.pattern) {
            case P_INDEP: run_indep(p, di, res); break;
            case P_STENCIL: run_stencil(p, di, res); break;
            case P_TILE: run_tile(p, di, res); break;
            case P_HIST: run_hist(p, di, res); break;
            case P_RMW: run_rmw(p, di, res); break;
            case P_BUTTERFLY: run_butterfly(p, di, res); break;
            case P_GATHER: run_gather(p, di, res); break;
            case P_SCAN: run_scan(p, di, res); break;
        }
        if (res.status == "OK" &&
            (res.base.check == "ERROR" || res.dsm.check == "ERROR" || res.pair_check == "ERROR"))
            res.status = "WRONG";
    } catch (const ConfigError& e) {
        res.status = "INVALID";
        res.note = e.what();
    } catch (const std::invalid_argument& e) {
        res.status = "BAD_ARGS";
        res.note = e.what();
    } catch (const CudaError& e) {
        res.status = "ERROR";
        res.note = e.what();
        cudaGetLastError();
        if (cudaDeviceSynchronize() != cudaSuccess) {  // sticky error: start a fresh context
            cudaDeviceReset();
            res.note += " (device reset)";
        }
    } catch (const std::bad_alloc&) {
        res.status = "INVALID";
        res.note = "host memory exhausted";
    }
    return res;
}

static std::string csv_safe(std::string s) {
    for (char& c : s)
        if (c == ',' || c == '\n' || c == '"') c = ';';
    return s;
}

static void print_single(const VP& p, const Result& r, const DevInfo& di) {
    const char* pn = PNAME[p.pattern];
    printf("virtual app %s  pattern=%s  GPU %s (SM %d.%d, %d SMs, %zu B opt-in smem/block)\n",
           g_id.empty() ? "-" : g_id.c_str(), pn, di.prop.name, di.prop.major, di.prop.minor,
           di.prop.multiProcessorCount, di.optin);
    if (!r.note.empty()) printf("note: %s\n", r.note.c_str());
    auto line = [&](const char* role, const KRes& k, const char* occ_name) {
        if (!k.ran) { printf("%-4s vapp_%s_%s  not run\n", role, role[0] == 'B' ? "base" : "dsm", pn); return; }
        printf("%-4s vapp_%s_%s  %.6f ms (min %.6f, %d launch%s)  smem/block %zu B  %s %d  check: %s\n",
               role, role[0] == 'B' ? "base" : "dsm", pn, k.ms, k.ms_min, k.launches,
               k.launches == 1 ? "" : "es", k.smem, occ_name, k.occ,
               k.check == "ERROR" ? "✗ ERROR" : k.check.c_str());
    };
    line("BASE", r.base, "blocks/SM");
    line("DSM", r.dsm, "max active clusters");
    if (r.base.ran && r.dsm.ran) {
        printf("base vs DSM output: %s\n", r.pair_check == "ERROR" ? "✗ ERROR (outputs differ)" : r.pair_check.c_str());
        printf("speedup (base/DSM): %.4f\n", r.base.ms / r.dsm.ms);
    }
    printf("status: %s\n", r.status.c_str());
}

static const char* CSV_HEAD =
    "id,pattern,status,base_ms,dsm_ms,speedup,base_ms_min,dsm_ms_min,base_launches,dsm_launches,"
    "smem_base,smem_dsm,base_blocks_per_sm,dsm_max_active_clusters,check_base,check_dsm,check_pair,note,config";

static void print_csv(const VP& p, const Result& r, const std::string& cfg) {
    auto num = [](double v) { char b[64]; if (v < 0) return std::string(); snprintf(b, sizeof b, "%.6g", v); return std::string(b); };
    const double sp = (r.base.ran && r.dsm.ran && r.dsm.ms > 0) ? r.base.ms / r.dsm.ms : -1;
    printf("%s,%s,%s,%s,%s,%s,%s,%s,%d,%d,%zu,%zu,%d,%d,%s,%s,%s,%s,%s\n", csv_safe(g_id).c_str(),
           PNAME[p.pattern], r.status.c_str(), num(r.base.ms).c_str(), num(r.dsm.ms).c_str(), num(sp).c_str(),
           num(r.base.ms_min).c_str(), num(r.dsm.ms_min).c_str(), r.base.launches, r.dsm.launches,
           r.base.smem, r.dsm.smem, r.base.occ, r.dsm.occ, r.base.check.c_str(), r.dsm.check.c_str(),
           r.pair_check.c_str(), csv_safe(r.note).c_str(), csv_safe(cfg).c_str());
    fflush(stdout);
}

static std::vector<std::string> split_ws(const std::string& s) {
    std::istringstream is(s);
    std::vector<std::string> v;
    std::string t;
    while (is >> t) v.push_back(t);
    return v;
}

int main(int argc, char** argv) {
    std::vector<std::string> toks(argv + 1, argv + argc);
    if (toks.empty() || toks[0] == "help" || toks[0] == "--help" || toks[0] == "-h") {
        usage();
        return toks.empty() ? 1 : 0;
    }
    std::string batch;
    std::vector<std::string> rest;
    for (const std::string& t : toks) {
        if (t.rfind("batch=", 0) == 0 || t.rfind("--batch=", 0) == 0) batch = t.substr(t.find('=') + 1);
        else rest.push_back(t);
    }
    DevInfo di;
    CK(cudaGetDeviceProperties(&di.prop, 0));
    di.optin = (size_t)di.prop.sharedMemPerBlockOptin;
    if (di.prop.major < 9) {
        fprintf(stderr, "Compute capability %d.%d: thread block clusters need 9.0 or newer\n", di.prop.major, di.prop.minor);
        return 1;
    }

    if (batch.empty()) {
        VP p;
        try {
            parse_tokens(p, rest);
        } catch (const std::exception& e) {
            fprintf(stderr, "Error: %s\n", e.what());
            return 1;
        }
        Result r = run_one(p, di);
        print_single(p, r, di);
        if (r.status == "BAD_ARGS") return 1;
        if (r.status == "INVALID") return 4;
        if (r.status == "ERROR") return 2;
        return 0;
    }

    // batch mode: defaults on the command line, one config per line
    VP defaults;
    defaults.reps = 5;
    defaults.warmup = 1;
    try {
        parse_tokens(defaults, rest);
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    const std::string default_id = g_id;
    std::ifstream f(batch);
    if (!f) {
        fprintf(stderr, "Error: cannot read %s\n", batch.c_str());
        return 1;
    }
    printf("%s\n", CSV_HEAD);
    std::string line;
    long long lineno = 0;
    while (std::getline(f, line)) {
        ++lineno;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        std::vector<std::string> lt = split_ws(line);
        if (lt.empty()) continue;
        VP p = defaults;
        g_id = default_id.empty() ? "line" + std::to_string(lineno) : default_id;
        Result r;
        try {
            parse_tokens(p, lt);
            r = run_one(p, di);
        } catch (const std::exception& e) {
            r.status = "BAD_ARGS";
            r.note = e.what();
        }
        std::string cfg;
        for (const std::string& t : lt) cfg += (cfg.empty() ? "" : " ") + t;
        print_csv(p, r, cfg);
    }
    return 0;
}

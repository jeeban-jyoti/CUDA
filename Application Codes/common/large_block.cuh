// large_block.cuh
//
// "AutoTBC" (automatic Thread Block Cluster) support used by the
// *-generic-cluster.cu sources.
//
// IDEA
//   A generic-cluster kernel is written as if one thread block could be
//   arbitrarily large: more than 1024 threads and more shared memory than a
//   single SM has. At launch, each such "large block" is split into a
//   thread block cluster of `cluster_size` ordinary blocks:
//
//     large block  <->  one cluster
//     large-block threadIdx  =  cluster.block_index() * blockDim + threadIdx
//     large-block blockDim   =  cluster.dim_threads()
//     large-block blockIdx   =  grid.cluster_index()
//     large-block gridDim    =  grid.dim_clusters()
//     large-block __syncthreads()  ->  cluster.sync()
//
//   The large block's shared memory is spread evenly across the blocks of
//   the cluster and accessed through `cluster_shmem<T>`. That class turns a
//   logical index into (owner block rank, offset) and uses distributed
//   shared memory (DSM) to reach the owner's memory.
//
// KERNEL CONTRACT
//   The kernel's FIRST parameter must be `int smem_size`. The launcher
//   fills it in with the number of dynamic shared-memory BYTES each block
//   (cluster member) received. The kernel passes it straight to
//   cluster_shmem:
//
//     __global__ void k(int smem_size, float *in, ...) {
//       extern __shared__ float smem_p[];
//       cluster_shmem<float> smem(smem_p, smem_size);
//       smem[i] = ...;              // i may be any index < total elements
//       cooperative_groups::this_cluster().sync();
//     }
//
// HOST API
//   launch_cluster(kernel, num_large_blocks, threads_per_large_block,
//                  smem_bytes_per_large_block, args...);
//   launch_cluster_with_max_thread(kernel, num_large_blocks,
//                  threads_per_large_block, smem_bytes_per_large_block,
//                  max_threads_per_block, args...);
//
//   `args...` are the kernel arguments AFTER `smem_size`. Both functions
//   return the cudaError_t of the launch and print a message on failure.
//   They do not synchronise. Use cudaDeviceSynchronize() (or a blocking
//   cudaMemcpy) before reading results.
//
// REQUIREMENTS
//   - Compute capability 9.0+ (Hopper or newer). Compile with -arch=sm_90.
//   - The cluster size = ceil(threads_per_large_block / max_threads_per_block)
//     must be <= 8 (portable), or <= 16 on H100 (the non-portable size is
//     enabled automatically).
//   - threads_per_large_block must divide evenly across the cluster.

#ifndef BTP_LARGE_BLOCK_CUH
#define BTP_LARGE_BLOCK_CUH

#ifndef _CG_HAS_CLUSTER_GROUP
#define _CG_HAS_CLUSTER_GROUP
#endif
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <utility>

// ---------------------------------------------------------------------------
// Element-wise dim3 arithmetic. The generic-cluster kernels build the
// large-block thread index as
//   cluster.block_index() * this_thread_block().dim_threads()
//     + this_thread_block().thread_index()
// so dim3 needs +, -, * (component-wise, and with a scalar).
// ---------------------------------------------------------------------------
__host__ __device__ inline dim3 operator+(const dim3 &a, const dim3 &b) {
  return dim3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__host__ __device__ inline dim3 operator-(const dim3 &a, const dim3 &b) {
  return dim3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__host__ __device__ inline dim3 operator*(const dim3 &a, const dim3 &b) {
  return dim3(a.x * b.x, a.y * b.y, a.z * b.z);
}
__host__ __device__ inline dim3 operator*(const dim3 &a, unsigned int s) {
  return dim3(a.x * s, a.y * s, a.z * s);
}
__host__ __device__ inline dim3 operator*(unsigned int s, const dim3 &a) {
  return a * s;
}

// ---------------------------------------------------------------------------
// Device side: a logical shared-memory array distributed over the cluster.
// ---------------------------------------------------------------------------
template <typename T>
class cluster_shmem {
 public:
  // local_smem : this block's `extern __shared__` buffer
  // smem_bytes : bytes of dynamic shared memory each block received
  //              (the `smem_size` kernel argument supplied by the launcher)
  __device__ cluster_shmem(T *local_smem, int smem_bytes)
      : local_(local_smem),
        per_block_(smem_bytes > 0 ? smem_bytes / (int)sizeof(T) : 1),
        my_rank_(cooperative_groups::this_cluster().block_rank()) {}

  // Reference to logical element i. It may live in this block's shared
  // memory or in another block's, reached through DSM. The reference can be
  // read, written, or used with atomics (atomicAdd(&smem[i], v)).
  template <typename Index>
  __device__ T &operator[](Index i) const {
    const unsigned int rank = static_cast<unsigned int>(i / per_block_);
    const int offset = static_cast<int>(i % per_block_);
    if (rank == my_rank_) return local_[offset];  // fast path: local SMEM
    return *cooperative_groups::this_cluster().map_shared_rank(local_ + offset,
                                                                rank);
  }

  // Number of elements stored in each block of the cluster.
  __device__ int elements_per_block() const { return per_block_; }

 private:
  T *local_;
  int per_block_;
  unsigned int my_rank_;
};

// ---------------------------------------------------------------------------
// Host side: launch "large blocks" as thread block clusters.
// ---------------------------------------------------------------------------
template <typename... KernelParams, typename... Args>
cudaError_t launch_cluster_with_max_thread(void (*kernel)(int, KernelParams...),
                                           unsigned int num_large_blocks,
                                           unsigned int threads_per_large_block,
                                           size_t smem_bytes_per_large_block,
                                           unsigned int max_threads_per_block,
                                           Args &&...args) {
  if (num_large_blocks == 0 || threads_per_large_block == 0 ||
      max_threads_per_block == 0) {
    std::fprintf(stderr, "launch_cluster: zero-sized launch requested\n");
    return cudaErrorInvalidValue;
  }

  // 1) How many blocks per cluster are needed to hold the threads?
  unsigned int cluster_size =
      (threads_per_large_block + max_threads_per_block - 1) /
      max_threads_per_block;
  if (threads_per_large_block % cluster_size != 0) {
    std::fprintf(stderr,
                 "launch_cluster: %u threads cannot be split evenly over a "
                 "cluster of %u blocks\n",
                 threads_per_large_block, cluster_size);
    return cudaErrorInvalidValue;
  }
  const unsigned int threads_per_block = threads_per_large_block / cluster_size;

  // 2) Split shared memory evenly; round up to 16 bytes for alignment.
  size_t smem_per_block =
      (smem_bytes_per_large_block + cluster_size - 1) / cluster_size;
  smem_per_block = (smem_per_block + 15) & ~static_cast<size_t>(15);

  // 3) Function attributes for big clusters / big shared memory.
  cudaError_t err;
  if (cluster_size > 8) {
    err = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (err != cudaSuccess) {
      std::fprintf(stderr,
                   "launch_cluster: cluster size %u needs non-portable "
                   "clusters: %s\n",
                   cluster_size, cudaGetErrorString(err));
      return err;
    }
  }
  if (smem_per_block > 48 * 1024) {
    err = cudaFuncSetAttribute(kernel,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(smem_per_block));
    if (err != cudaSuccess) {
      std::fprintf(stderr,
                   "launch_cluster: cannot reserve %zu B shared memory per "
                   "block: %s\n",
                   smem_per_block, cudaGetErrorString(err));
      return err;
    }
  }

  // 4) Launch: grid = large blocks * cluster_size, clustered along x.
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(num_large_blocks * cluster_size, 1, 1);
  config.blockDim = dim3(threads_per_block, 1, 1);
  config.dynamicSmemBytes = smem_per_block;

  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = cluster_size;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  config.attrs = attr;
  config.numAttrs = 1;

  err = cudaLaunchKernelEx(&config, kernel, static_cast<int>(smem_per_block),
                           std::forward<Args>(args)...);
  if (err != cudaSuccess) {
    std::fprintf(stderr,
                 "launch_cluster: launch failed (grid=%u, block=%u, "
                 "cluster=%u, smem/block=%zu B): %s\n",
                 num_large_blocks * cluster_size, threads_per_block,
                 cluster_size, smem_per_block, cudaGetErrorString(err));
  }
  return err;
}

// Same as above, with the block-size cap taken from the current device
// (1024 on all recent GPUs).
template <typename... KernelParams, typename... Args>
cudaError_t launch_cluster(void (*kernel)(int, KernelParams...),
                           unsigned int num_large_blocks,
                           unsigned int threads_per_large_block,
                           size_t smem_bytes_per_large_block, Args &&...args) {
  int device = 0, max_threads = 1024;
  if (cudaGetDevice(&device) == cudaSuccess) {
    cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerBlock, device);
  }
  return launch_cluster_with_max_thread(
      kernel, num_large_blocks, threads_per_large_block,
      smem_bytes_per_large_block, static_cast<unsigned int>(max_threads),
      std::forward<Args>(args)...);
}

#endif  // BTP_LARGE_BLOCK_CUH

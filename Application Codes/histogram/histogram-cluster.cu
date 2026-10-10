#include "histogram.h"
#define _CG_HAS_CLUSTER_GROUP
#include <cooperative_groups.h>

// Distributed Shared memory histogram kernel
__global__ void clusterHistkernel(int *bins,
                                  const int nbins,
                                  const int bins_per_block,
                                  const int *__restrict__ input,
                                  size_t array_size) {
  extern __shared__ int smem[];
  namespace cg = cooperative_groups;
  int tid = cg::this_grid().thread_rank();

  // Cluster initialization, size and calculating local bin offsets.
  cg::cluster_group cluster = cg::this_cluster();
  unsigned int clusterBlockRank = cluster.block_rank();
  int cluster_size = cluster.dim_blocks().x;

  for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x) {
    smem[i] = 0;  // Initialize shared memory histogram to zeros
  }

  // cluster synchronization ensures that shared memory is initialized to zero
  // in all thread blocks in the cluster. It also ensures that all thread
  // blocks have started executing and they exist concurrently.
  cluster.sync();

  for (int i = tid; i < array_size; i += blockDim.x * gridDim.x) {
    int ldata = input[i];

    // Find the right histogram bin.
    int binid = ldata;
    if (ldata < 0)
      binid = 0;
    else if (ldata >= nbins)
      binid = nbins - 1;

    // Find destination block rank and offset for computing
    // distributed shared memory histogram
    int dst_block_rank = (int)(binid / bins_per_block);
    int dst_offset = binid % bins_per_block;

    // Pointer to target block shared memory
    int *dst_smem = cluster.map_shared_rank(smem, dst_block_rank);

    // Perform atomic update of the histogram bin
    atomicAdd(dst_smem + dst_offset, 1);
  }

  // cluster synchronization is required to ensure all distributed shared
  // memory operations are completed and no thread block exits while
  // other thread blocks are still accessing distributed shared memory
  cluster.sync();

  // Perform global memory histogram, using the local distributed memory
  // histogram
  int *lbins = bins + cluster.block_rank() * bins_per_block;
  for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x) {
    atomicAdd(&lbins[i], smem[i]);
  }
}

int main(int argc, char *argv[]) {
  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, 0);
  if (deviceProp.major < 9) {
    std::cout << "Compute Capability " << deviceProp.major << "."
              << deviceProp.minor
              << " of the Device is smaller then the minimum 9.0\n";
    exit(EXIT_FAILURE);
  }

  if (checkCmdLineFlag(argc, (const char **)argv, "help")) {
    std::cout << "histogram: \n"
              << "--Number_of_Blocks\n"
              << "--Array_Size\n"
              << "--Number_of_Bins\n"
              << "--Blocks_per_Cluster\n"
              << "--Threads_per_Block\n";
    exit(0);
  }

  int blocks = 64;
  int ArraySize = 100000;
  int Number_of_bins = 6400;
  int Threads_per_block = 1024;
  int ClusterSize = 2;

  if (checkCmdLineFlag(argc, (const char **)argv, "Number_of_Blocks")) {
    blocks =
        getCmdLineArgumentInt(argc, (const char **)argv, "Number_of_Blocks");
  }
  if (checkCmdLineFlag(argc, (const char **)argv, "Array_Size")) {
    ArraySize = getCmdLineArgumentInt(argc, (const char **)argv, "Array_Size");
  }
  if (checkCmdLineFlag(argc, (const char **)argv, "Number_of_Bins")) {
    Number_of_bins =
        getCmdLineArgumentInt(argc, (const char **)argv, "Number_of_Bins");
  }
  if (checkCmdLineFlag(argc, (const char **)argv, "Threads_per_Block")) {
    Threads_per_block =
        getCmdLineArgumentInt(argc, (const char **)argv, "Threads_per_Block");
  }
  if (checkCmdLineFlag(argc, (const char **)argv, "Blocks_per_Cluster")) {
    ClusterSize =
        getCmdLineArgumentInt(argc, (const char **)argv, "Blocks_per_Cluster");
  }

  int nbins_per_block = Number_of_bins / ClusterSize;

  if (blocks % ClusterSize) {
    printf("Error: The number of blocks needs to be a multiple of %d",
           ClusterSize);
    exit(EXIT_FAILURE);
  }

  int *input = (int *)malloc(sizeof(int) * ArraySize);
  int *bins = (int *)malloc(sizeof(int) * Number_of_bins);
  int *gpu_bins = (int *)malloc(sizeof(int) * Number_of_bins);
  int *d_input, *d_bins;

  init_array(input, ArraySize, Number_of_bins);
  histogram_cpu(input, ArraySize, Number_of_bins, bins);

  cudaMalloc(&d_bins, Number_of_bins * sizeof(int));
  cudaMalloc(&d_input, ArraySize * sizeof(int));
  cudaMemcpy(d_input, input, ArraySize * sizeof(int), cudaMemcpyHostToDevice);

  // Launch the kernel
  cudaLaunchConfig_t config = {0};
  config.gridDim = blocks;
  config.blockDim = Threads_per_block;
  config.dynamicSmemBytes = nbins_per_block * sizeof(int);

  cudaLaunchAttribute attribute[1];
  attribute[0].id = cudaLaunchAttributeClusterDimension;
  attribute[0].val.clusterDim.x = ClusterSize;  // Cluster size in X-dimension
  attribute[0].val.clusterDim.y = 1;
  attribute[0].val.clusterDim.z = 1;
  config.attrs = attribute;
  config.numAttrs = 1;

  cudaLaunchKernelEx(&config,
                     clusterHistkernel,
                     d_bins,
                     Number_of_bins,
                     nbins_per_block,
                     d_input,
                     ArraySize);

  cudaMemcpy(
      gpu_bins, d_bins, Number_of_bins * sizeof(int), cudaMemcpyDeviceToHost);

  cmp_results(bins, gpu_bins, Number_of_bins);

  free(input);
  free(bins);
  free(gpu_bins);
  cudaFree(d_input);
  cudaFree(d_bins);
}
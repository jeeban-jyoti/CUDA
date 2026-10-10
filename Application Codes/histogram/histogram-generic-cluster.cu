#include "large_block.cuh"
#include "histogram.h"

__global__ void Hist_kernel(int smem_size,
                            int *bins,
                            const int nbins,
                            const int bins_per_block,
                            const int *__restrict__ input,
                            size_t array_size) {
  const dim3 autoTBC_blockIdx = cooperative_groups::this_grid().cluster_index();
  const dim3 autoTBC_threadIdx = cooperative_groups::this_cluster().block_index() * cooperative_groups::this_thread_block().dim_threads() + cooperative_groups::this_thread_block().thread_index();
  const dim3 autoTBC_blockDim = cooperative_groups::this_cluster().dim_threads();
  const dim3 autoTBC_gridDim = cooperative_groups::this_grid().dim_clusters();
  extern __shared__ int smem_p[];
  cluster_shmem<int> smem(smem_p, smem_size);

  unsigned tid = autoTBC_blockDim.x * autoTBC_blockIdx.x + autoTBC_threadIdx.x;

  for (int i = autoTBC_threadIdx.x; i < bins_per_block; i += autoTBC_blockDim.x) {
    smem[i] = 0;  // Initialize shared memory histogram to zeros
  }
  cooperative_groups::this_cluster().sync();

  for (int i = tid; i < array_size; i += autoTBC_blockDim.x * autoTBC_gridDim.x) {
    // Perform atomic update of the histogram bin
    atomicAdd(&smem[input[i]], 1);
  }
  cooperative_groups::this_cluster().sync();

  // Perform global memory histogram, using the local distributed memory
  // histogram
  for (int i = autoTBC_threadIdx.x; i < bins_per_block; i += autoTBC_blockDim.x) {
    atomicAdd(&bins[i], smem[i]);
  }
  cooperative_groups::this_cluster().sync();
}

int main(int argc, char *argv[]) {
  if (checkCmdLineFlag(argc, (const char **)argv, "help")) {
    std::cout << "histogram: \n"
              << "--Number_of_Blocks\n"
              << "--Array_Size\n"
              << "--Number_of_Bins\n"
              << "--Threads_per_Block\n";
    exit(0);
  }

  int blocks = 64;
  int ArraySize = 100000;
  int Number_of_bins = 6400;
  int Threads_per_block = 1024;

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

  int *input = (int *)malloc(sizeof(int) * ArraySize);
  int *bins = (int *)malloc(sizeof(int) * Number_of_bins);
  int *gpu_bins = (int *)malloc(sizeof(int) * Number_of_bins);
  int *d_input, *d_bins;

  init_array(input, ArraySize, Number_of_bins);

  histogram_cpu(input, ArraySize, Number_of_bins, bins);

  cudaMalloc(&d_bins, Number_of_bins * sizeof(int));
  cudaMalloc(&d_input, ArraySize * sizeof(int));
  cudaMemcpy(d_input, input, ArraySize * sizeof(int), cudaMemcpyHostToDevice);

  launch_cluster_with_max_thread(Hist_kernel, blocks, Threads_per_block, Number_of_bins * sizeof(int), 1024,
      d_bins, Number_of_bins, Number_of_bins, d_input, ArraySize);
  cudaMemcpy(
      gpu_bins, d_bins, Number_of_bins * sizeof(int), cudaMemcpyDeviceToHost);

  cmp_results(bins, gpu_bins, Number_of_bins);

  free(input);
  free(bins);
  free(gpu_bins);
  cudaFree(d_input);
  cudaFree(d_bins);
}
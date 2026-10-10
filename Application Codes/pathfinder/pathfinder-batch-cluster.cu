#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <iostream>

#include <helper_functions.h>

#ifdef TIMING
#include "timing.h"

struct timeval tv;
struct timeval tv_total_start, tv_total_end;
struct timeval tv_h2d_start, tv_h2d_end;
struct timeval tv_d2h_start, tv_d2h_end;
struct timeval tv_kernel_start, tv_kernel_end;
struct timeval tv_mem_alloc_start, tv_mem_alloc_end;
struct timeval tv_close_start, tv_close_end;
float init_time = 0, mem_alloc_time = 0, h2d_time = 0, kernel_time = 0,
      d2h_time = 0, close_time = 0, total_time = 0;
#endif

#define _CG_HAS_CLUSTER_GROUP
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

// #define BLOCK_SIZE 18
#define STR_SIZE 256
#define DEVICE 0
#define HALO \
  1  // halo width along one direction when advancing to the next iteration

//#define BENCH_PRINT

void run(int argc, char **argv);

int num_grids;
int rows, cols;
int blockSize, clusterSize;
int *data;
int **wall;
int *result, *cpu_result;
;
#define M_SEED 9
int pyramid_height;

#define MIN(a, b) ((a) <= (b) ? (a) : (b))

void pathfinder_cpu() {
  int *src, *dst, *temp;
  int min;

  // dst = cpu_result;
  // src = new int[cols];

  for (int g = 0; g < num_grids; g++) {
    //	printf ("G =%d \n", g);
    dst = cpu_result;
    src = new int[cols];

    for (int t = 0; t < rows - 1; t++) {
      temp = src;
      src = dst;
      dst = temp;

      // printf("Src = \n ");
      for (int n = (0 + g * cols / num_grids);
           n < (cols / num_grids + g * cols / num_grids);
           n++) {
        // printf(" %d ", src[n]);
        // printf (" %p ", src + n*4);
        min = src[n];
        if (n > 0 + g * cols / num_grids) {
          min = MIN(min, src[n - 1]);
          //  printf(" x %d ", min);
        }
        if (n < g * cols / num_grids + cols / num_grids - 1) {
          min = MIN(min, src[n + 1]);
          // printf(" y %d ", min);
        }

        // printf(" %d ", wall[t+1][n]);
        // printf(" %d ", min);
        dst[n] = wall[t + 1][n] + min;
        // printf(" %d ", dst[n]);
        // printf (" %p ", dst + n*4);

        // printf("\n");
      }
    }

    for (int r = 0; r < cols / num_grids; r++)
      cpu_result[g * cols / num_grids + r] = dst[g * cols / num_grids + r];
  }
  // delete[] src;
}

void print_results() {
  printf("Cpu Results: \n");
  for (int i = 0; i < cols; i++) {
    printf("%d ", cpu_result[i]);
  }
  printf("\nGPU Results: \n");
  for (int i = 0; i < cols; i++) {
    printf("%d ", result[i]);
  }
  printf("\n");
}

void compare_results() {
  for (int i = 0; i < cols; i++) {
    if (cpu_result[i] != result[i]) {
      printf("Result is wrong\n");
      exit(EXIT_FAILURE);
    }
  }
  printf("Result is Correct\n");
}

void init(int argc, char **argv) {
  if (checkCmdLineFlag(argc, (const char **)argv, "help")) {
    std::cout << "Pathfinder-Cluster: \n"
              << "--cols\n"
              << "--rows\n"
              << "--pyramid_height\n"
              << "--blockSize\n"
              << "--ClusterSize\n"
              << "--num_grids\n";
    exit(0);
  }

  num_grids = 4;
  cols = 1024 * num_grids;  // 16352
  rows = 8;
  pyramid_height = 1;
  blockSize = 66;
  clusterSize = 16;

  if (checkCmdLineFlag(argc, (const char **)argv, "cols")) {
    cols = getCmdLineArgumentInt(argc, (const char **)argv, "cols");
  }
  if (checkCmdLineFlag(argc, (const char **)argv, "rows")) {
    rows = getCmdLineArgumentInt(argc, (const char **)argv, "rows");
  }
  if (checkCmdLineFlag(argc, (const char **)argv, "pyramid_height")) {
    pyramid_height =
        getCmdLineArgumentInt(argc, (const char **)argv, "pyramid_height");
  }
  if (checkCmdLineFlag(argc, (const char **)argv, "blockSize")) {
    blockSize = getCmdLineArgumentInt(argc, (const char **)argv, "blockSize");
  }
  if (checkCmdLineFlag(argc, (const char **)argv, "ClusterSize")) {
    clusterSize =
        getCmdLineArgumentInt(argc, (const char **)argv, "ClusterSize");
  }

  if (checkCmdLineFlag(argc, (const char **)argv, "num_grids")) {
    num_grids = getCmdLineArgumentInt(argc, (const char **)argv, "num_grids");
  }
  cols *= num_grids;
  // Set always to 1
  pyramid_height = 1;

  data = new int[rows * cols];
  wall = new int *[rows];
  for (int n = 0; n < rows; n++) wall[n] = data + cols * n;
  result = new int[cols];
  cpu_result = new int[cols];

  int seed = M_SEED;
  srand(seed);

  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
      wall[i][j] = 1;  // rand() % 5;
    }
  }
  for (int j = 0; j < cols; j++) cpu_result[j] = wall[0][j];
#ifdef BENCH_PRINT
  printf("Wall[][] =\n");
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
      printf("%d ", wall[i][j]);
    }
    printf("\n");
  }
#endif
}

void fatal(char *s) { fprintf(stderr, "error: %s\n", s); }

#define IN_RANGE(x, min, max) ((x) >= (min) && (x) <= (max))
#define CLAMP_RANGE(x, min, max) x = (x < (min)) ? min : ((x > (max)) ? max : x)

__global__ void dynproc_kernel(int iteration,
                               int *gpuWall,
                               int *gpuSrc,
                               int *gpuResults,
                               int cols,
                               int rows,
                               int start,
                               int border) {
  // Handle to thread block group
  cg::thread_block block = cg::this_thread_block();
  cg::grid_group grid = cg::this_grid();

  // Cluster initialization, size and calculating local offsets.
  cg::cluster_group cluster = cg::this_cluster();
  unsigned int blockRank = cluster.block_rank();
  int clusterSize = cluster.dim_blocks().x;
  unsigned int blockSize = block.num_threads();

  extern __shared__ int prev[];
  extern __shared__ int current[];

  int bx = blockIdx.x;
  int tx = threadIdx.x;

  // each block finally computes result for a small block
  // after N iterations.
  // it is the non-overlapping small blocks that cover
  // all the input data

  // calculate the small block size
  int small_block_cols = blockSize - iteration * HALO * 2;

  // calculate the boundary for the block according to
  // the boundary of its small block
  int blkX = small_block_cols * cluster.block_rank() - border;
  int blkXmax = blkX + blockSize - 1;

  // calculate the global thread coordination
  int xidx =
      blkX + tx + grid.cluster_rank() * cluster.num_blocks() * small_block_cols;

  // effective range within this block that falls within
  // the valid range of the input data
  // used to rule out computation outside the boundary.
  int validXmin = (blkX < 0) ? -blkX : 0;
  int validXmax =
      (blkXmax > cols / grid.num_clusters() - 1)
          ? blockSize - 1 - (blkXmax - cols / grid.num_clusters() + 1)
          : blockSize - 1;

  int W = tx - 1;
  int E = tx + 1;

  W = (W < validXmin) ? validXmin : W;
  E = (E > validXmax) ? validXmax : E;

  bool isValid = IN_RANGE(tx, validXmin, validXmax);

  if (IN_RANGE(xidx, 0, cols - 1)) {
    prev[tx] = gpuSrc[xidx];
  }
  __syncthreads();  // [Ronny] Added sync to avoid race on prev Aug. 14 2012

  // Mover it later

  int startStep = start;

  bool computed;

  while (startStep < rows - 1) {
    for (int i = 0; i < iteration; i++) {
      computed = false;

      if (IN_RANGE(tx, i + 1, blockSize - i - 2) && isValid) {
        computed = true;
        int left = prev[W];
        int up = prev[tx];
        int right = prev[E];
        int shortest = MIN(left, up);
        shortest = MIN(shortest, right);
        int index = cols * (startStep + i) + xidx;
        current[tx] = shortest + gpuWall[index];
      }
      __syncthreads();

      if (i == iteration - 1)  // is this needed?
        break;

      if (computed)  // Assign the computation range
        prev[tx] = current[tx];

      __syncthreads();  // [Ronny] Added sync to avoid race on prev Aug.
                        // 14 2012

    }  // for

    cg::sync(cluster);

    // if (startStep == rows - 2)  // The last row has been computed. The
    //  cluster communication is not required.
    //    break;

    int *dst_smem;

    // Get E for the boundary for block 0 from block 1
    if (cluster.block_rank() == 0) {
      if (block.thread_rank() == small_block_cols) {
        dst_smem = cluster.map_shared_rank(&current[1], 1);
        prev[small_block_cols + 1] = *dst_smem;
      }
    }

    if (cluster.block_rank() ==
        cluster.dim_blocks().x - 1)  // Get W for the boundary for block
                                     // clusterSize -1 from clustrSize -2
    {
      if (block.thread_rank() == 1) {
        dst_smem = cluster.map_shared_rank(&current[small_block_cols],
                                           cluster.block_rank() - 1);
        prev[0] = *dst_smem;
      }
    }

    if (cluster.block_rank() > 0 && cluster.block_rank() < clusterSize - 1) {
      // Get W for blocks with rank =1 to rank < clusterSize-2
      if (block.thread_rank() == 1) {
        dst_smem = cluster.map_shared_rank(&current[small_block_cols],
                                           cluster.block_rank() - 1);
        prev[0] = *dst_smem;
      }

      // Get E for blocks with rank = 1 to rank < clusterSize-2;

      if (block.thread_rank() == small_block_cols) {
        dst_smem =
            cluster.map_shared_rank(&current[1], cluster.block_rank() + 1);
        prev[small_block_cols + 1] = *dst_smem;
      }
    }
    startStep++;

  }  // while

  // update the global memory
  // after the last iteration, only threads coordinated within the
  // small block perform the calculation and switch on ``computed''
  if (computed) {
    gpuResults[xidx] = current[tx];
    // gpuResults[blockRank]= blockRank;
  }
  // cg::sync(grid); // Is this needed?
}

/*
   compute N time steps
*/
int calc_path(int *gpuWall,
              int *gpuResult[2],
              int rows,
              int cols,
              int pyramid_height,
              int blockCols,
              int borderCols,
              int clusterSize) {
  dim3 dimBlock(blockSize);
  dim3 dimGrid(blockCols);

  // Launch the kernel
  cudaLaunchConfig_t config = {0};
  config.gridDim = blockCols;
  config.blockDim = blockSize;
  config.dynamicSmemBytes = blockSize * sizeof(int);
  cudaLaunchAttribute attribute[1];
  attribute[0].id = cudaLaunchAttributeClusterDimension;
  attribute[0].val.clusterDim.x = clusterSize;  // Cluster size in X-dimension
  attribute[0].val.clusterDim.y = 1;
  attribute[0].val.clusterDim.z = 1;
  config.attrs = attribute;
  config.numAttrs = 1;

  int t = 0;
  int src = 1;
  int dst = 0;
  // for (int t = 0; t < rows-1; t+=pyramid_height) { // Hybrid is also
  // possible where pyramid_height is used for redudant computation and
  // cluster afterwards
  int temp = src;
  src = dst;
  dst = temp;
  
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start, 0);
  cudaLaunchKernelEx(&config,
                     dynproc_kernel,
                     MIN(pyramid_height, rows - t - 1),
                     gpuWall,
                     gpuResult[src],
                     gpuResult[dst],
                     cols,
                     rows,
                     t,
                     borderCols);
  // for the measurement fairness
  cudaDeviceSynchronize();
  //}

    cudaEventRecord(stop, 0);

    cudaEventSynchronize(stop);  // Wait for kernel to finish

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Kernel execution time: %.3f ms\n", milliseconds);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  return dst;
}

int main(int argc, char **argv) {
  int num_devices;
  cudaGetDeviceCount(&num_devices);
  if (num_devices > 1) cudaSetDevice(DEVICE);

  cudaDeviceProp deviceProp = {DEVICE};
  cudaGetDeviceProperties(&deviceProp, DEVICE);

  if (deviceProp.major < 9) {
    std::cout << "Compute Capability " << deviceProp.major << "."
              << deviceProp.minor
              << " of the Device is smaller then the minimum 9.0\n";
    exit(EXIT_FAILURE);
  }

  run(argc, argv);

  return EXIT_SUCCESS;
}

void run(int argc, char **argv) {
  init(argc, argv);

  /* --------------- pyramid parameters --------------- */
  int borderCols = (pyramid_height)*HALO;
  int smallBlockCol = blockSize - (pyramid_height)*HALO * 2;
  int blockCols = cols / smallBlockCol + ((cols % smallBlockCol == 0) ? 0 : 1);

  printf(
      "pyramidHeight: %d\ngridSize: [%d]\nborder:[%d]\nblockSize: "
      "%d\nblockGrid:[%d]\ntargetBlock:[%d]\n",
      pyramid_height,
      cols,
      borderCols,
      blockSize,
      blockCols,
      smallBlockCol);

  int *gpuWall, *gpuResult[2];
  int size = rows * cols;

  cudaMalloc((void **)&gpuResult[0], sizeof(int) * cols);
  cudaMalloc((void **)&gpuResult[1], sizeof(int) * cols);
  cudaMemcpy(gpuResult[0], data, sizeof(int) * cols, cudaMemcpyHostToDevice);
  cudaMalloc((void **)&gpuWall, sizeof(int) * (size - cols));
  cudaMemcpy(gpuWall,
             data + cols,
             sizeof(int) * (size - cols),
             cudaMemcpyHostToDevice);

#ifdef TIMING
  gettimeofday(&tv_kernel_start, NULL);
#endif
  pathfinder_cpu();
  printf("After pathfinder\n");
  int final_ret = calc_path(gpuWall,
                            gpuResult,
                            rows,
                            cols,
                            pyramid_height,
                            blockCols,
                            borderCols,
                            clusterSize);

#ifdef TIMING
  gettimeofday(&tv_kernel_end, NULL);
  tvsub(&tv_kernel_end, &tv_kernel_start, &tv);
  kernel_time += tv.tv_sec * 1000.0 + (float)tv.tv_usec / 1000.0;
#endif

  cudaMemcpy(
      result, gpuResult[final_ret], sizeof(int) * cols, cudaMemcpyDeviceToHost);

#ifdef BENCH_PRINT
  printf("data[]=\n");

  for (int i = 0; i < num_grids; i++) {
    printf("Grid Number = %d \n", i);
    for (int j = 0; j < cols / num_grids; j++)
      printf("%d ", data[i * cols / num_grids + j]);
    printf("\n");
  }

  printf("result[]=\n");

  for (int i = 0; i < num_grids; i++) {
    printf("Grid Number = %d \n", i);
    for (int j = 0; j < cols / num_grids; j++)
      printf("%d ", result[i * cols / num_grids + j]);
    printf("\n");
  }
  print_results();
#endif

  compare_results();
  cudaFree(gpuWall);
  cudaFree(gpuResult[0]);
  cudaFree(gpuResult[1]);

  delete[] data;
  delete[] wall;
  delete[] result;

#ifdef TIMING
  printf("Exec: %f\n", kernel_time);
#endif
}

// mm_cluster.cu - matrix multiplication with a run-time thread block cluster size.
//
// Same kernels as mm/mm_annotated.cu (global coarsened, shared-memory
// baseline, DSM pull, DSM push), but the DSM kernels take their cluster shape
// from the launch instead of a hard-coded __cluster_dims__(2, 2, 1):
//
//     ./mm_cluster.bin <N> <TILE_SIZE> <BLOCK_SIZE> [CLUSTER_SIZE=4]
//
// N: any multiple of 512 from 1024 to 16384 (the original allowed 1024/2048/4096/8192).
//
// CLUSTER_SIZE (blocks per cluster) -> shape: 1 -> 1x1, 2 -> 2x1, 4 -> 2x2,
// 8 -> 4x2, 16 -> 4x4.  CLUSTER_SIZE 4 reproduces the original program.
// The naive kernel is only the correctness reference; it is renamed
// naive_reference_mm so that an ncu filter "regex:matmul_" skips it.
//
// Build (Blackwell RTX PRO 4000 = sm_120):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_120 -o mm_cluster.bin mm_cluster.cu
#include <stdio.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <sys/time.h>
#include <math.h>
#include <stdlib.h>

// Numerical tolerance 
#define THRESHOLD 1e-2

//CUDA error-checking macro.

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)


namespace cg = cooperative_groups;



// naive global-memory matrix multiplication.
// Each thread computes exactly one C[row, col].
// No shared memory.

template<int BLOCK_SIZE>
__global__ void naive_reference_mm(float *A, float *B, float *C, int n) {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    
    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; k++) {
            sum += A[row * n + k] * B[k * n + col];
        }

       C[row * n + col] = sum;
    }
}



//global-memory coarsened version.
// reads from global memory directly.
// But each thread computes multiple output elements.

//COARSEN = TILE_SIZE / BLOCK_SIZE shows how many outputs per thread per axis.

template<int TILE_SIZE, int BLOCK_SIZE>
__global__ void matmul_global(float *A, float *B, float *C, int n) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    
    int tile_row_base = blockIdx.y * TILE_SIZE;
    int tile_col_base = blockIdx.x * TILE_SIZE;

   
    const int COARSEN = TILE_SIZE / BLOCK_SIZE;

   
    float acc[TILE_SIZE/BLOCK_SIZE][TILE_SIZE/BLOCK_SIZE];
    
  
    #pragma unroll
    for (int m = 0; m < COARSEN; m++)
        #pragma unroll
        for (int nn = 0; nn < COARSEN; nn++)
            acc[m][nn] = 0.0f;

   
    for (int k = 0; k < n; k++) {
     
        float a_vals[TILE_SIZE/BLOCK_SIZE];
        #pragma unroll
        for (int m = 0; m < COARSEN; m++) {
            int row = tile_row_base + ty + m * BLOCK_SIZE;
            a_vals[m] = (row < n) ? A[row * n + k] : 0.0f;
        }

        
        float b_vals[TILE_SIZE/BLOCK_SIZE];
        #pragma unroll
        for (int nn = 0; nn < COARSEN; nn++) {
            int col = tile_col_base + tx + nn * BLOCK_SIZE;
            b_vals[nn] = (col < n) ? B[k * n + col] : 0.0f;
        }

       
        #pragma unroll
        for (int m = 0; m < COARSEN; m++) {
            #pragma unroll
            for (int nn = 0; nn < COARSEN; nn++) {
                acc[m][nn] += a_vals[m] * b_vals[nn];
            }
        }
    }

    
    #pragma unroll
    for (int m = 0; m < COARSEN; m++) {
        #pragma unroll
        for (int nn = 0; nn < COARSEN; nn++) {
            int row = tile_row_base + ty + m * BLOCK_SIZE;
            int col = tile_col_base + tx + nn * BLOCK_SIZE;
            if (row < n && col < n)
                C[row * n + col] = acc[m][nn];
        }
    }
}



// shared-memory version

template<int TILE_SIZE, int BLOCK_SIZE, int TILE_K>
__global__ void __launch_bounds__(1024, 1)
matmul_baseline(float *A, float *B, float *C, int n) {
   
    extern __shared__ float shared_mem[];
    float* tileA = shared_mem;                       
    float* tileB = shared_mem + TILE_SIZE * TILE_K; 

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    
    int tid = ty * BLOCK_SIZE + tx;
    int num_threads = BLOCK_SIZE * BLOCK_SIZE;

    const int COARSEN = TILE_SIZE / BLOCK_SIZE;
    float acc[TILE_SIZE/BLOCK_SIZE][TILE_SIZE/BLOCK_SIZE];
    
   
    #pragma unroll
    for (int i = 0; i < COARSEN; i++)
        #pragma unroll
        for (int j = 0; j < COARSEN; j++)
            acc[i][j] = 0.0f;

    // Number of K-panels needed to cover the full matrix width.
    int num_tiles = (n + TILE_K - 1) / TILE_K;

    // Process one K-panel at a time.
    for (int k_tile = 0; k_tile < num_tiles; k_tile++) {
      
        // Load tileA[TILE_SIZE][TILE_K]
       
        int num_elements_A = TILE_SIZE * TILE_K;
        int loads_per_thread_A = (num_elements_A + num_threads - 1) / num_threads;
        
        for (int load = 0; load < loads_per_thread_A; load++) {
            int idx = tid + load * num_threads;
            if (idx < num_elements_A) {
                int local_row = idx / TILE_K;
                int local_col = idx % TILE_K;

                int global_row = blockIdx.y * TILE_SIZE + local_row;
                int global_col = k_tile * TILE_K + local_col;
                
               
                tileA[local_row * TILE_K + local_col] = 
                    (global_row < n && global_col < n) ? A[global_row * n + global_col] : 0.0f;
            }
        }

        
        // Load tileB[TILE_K][TILE_SIZE]
       
        int num_elements_B = TILE_K * TILE_SIZE;
        int loads_per_thread_B = (num_elements_B + num_threads - 1) / num_threads;
        
        for (int load = 0; load < loads_per_thread_B; load++) {
            int idx = tid + load * num_threads;
            if (idx < num_elements_B) {
                int local_row = idx / TILE_SIZE;
                int local_col = idx % TILE_SIZE;

                int global_row = k_tile * TILE_K + local_row;
                int global_col = blockIdx.x * TILE_SIZE + local_col;
                
                tileB[local_row * TILE_SIZE + local_col] = 
                    (global_row < n && global_col < n) ? B[global_row * n + global_col] : 0.0f;
            }
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_K; k++) {
            #pragma unroll
            for (int m = 0; m < COARSEN; m++) {
                #pragma unroll
                for (int nn = 0; nn < COARSEN; nn++) {
                    acc[m][nn] += tileA[(ty + m * BLOCK_SIZE) * TILE_K + k] * 
                                  tileB[k * TILE_SIZE + (tx + nn * BLOCK_SIZE)];
                }
            }
        }
        __syncthreads();
    }

    
    #pragma unroll
    for (int m = 0; m < COARSEN; m++) {
        #pragma unroll
        for (int nn = 0; nn < COARSEN; nn++) {
            int row = blockIdx.y * TILE_SIZE + ty + m * BLOCK_SIZE;
            int col = blockIdx.x * TILE_SIZE + tx + nn * BLOCK_SIZE;
            if (row < n && col < n)
                C[row * n + col] = acc[m][nn];
        }
    }
}



// ---------------------------------------------------------------------------
// Cluster shape used for a requested cluster size (number of blocks).
//   1 -> 1x1, 2 -> 2x1, 4 -> 2x2, 8 -> 4x2, 16 -> 4x4
// The original mm program always used 2x2 (cluster size 4).
// ---------------------------------------------------------------------------
static void cluster_shape(int cluster, int *cx, int *cy) {
    int x = 1, y = 1;
    while (x * y < cluster) {
        if (x <= y) x *= 2; else y *= 2;
    }
    *cx = x;
    *cy = y;
}


//  DSM pull version, any cluster shape CX x CY (set at launch time).
//
//  Blocks in one cluster row share the same rows of A, blocks in one cluster
//  column share the same columns of B.  One phase covers P = max(CX, CY)
//  K-panels: every block loads P/CX panels of A and P/CY panels of B into its
//  own shared memory, then reads the panels it needs directly from the shared
//  memory of the owner blocks (distributed shared memory).
//  With CX = CY = 2 this is exactly the original 2x2 kernel.

template<int TILE_SIZE, int BLOCK_SIZE, int TILE_K>
__global__ void __launch_bounds__(1024)
matmul_dsm_pull(float *A, float *B, float *C, int n) {
    cg::cluster_group cluster = cg::this_cluster();
    const dim3 cdim = cluster.dim_blocks();
    const int CX = cdim.x, CY = cdim.y;
    const int P = CX > CY ? CX : CY;          // K-panels per phase
    const int SA = P / CX, SB = P / CY;       // A / B panels held per block
    const int TA = TILE_SIZE * TILE_K, TB = TILE_K * TILE_SIZE;

    extern __shared__ float shared_mem[];
    float* tileA = shared_mem;                // SA slots of TILE_SIZE x TILE_K
    float* tileB = shared_mem + SA * TA;      // SB slots of TILE_K x TILE_SIZE

    dim3 block_index = cluster.block_index();
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BLOCK_SIZE + tx;
    int num_threads = BLOCK_SIZE * BLOCK_SIZE;

    const int COARSEN = TILE_SIZE / BLOCK_SIZE;
    float acc[TILE_SIZE/BLOCK_SIZE][TILE_SIZE/BLOCK_SIZE];
    #pragma unroll
    for (int i = 0; i < COARSEN; i++)
        #pragma unroll
        for (int j = 0; j < COARSEN; j++)
            acc[i][j] = 0.0f;

    int num_tiles = (n + TILE_K - 1) / TILE_K;
    int loads_per_thread_A = (TA + num_threads - 1) / num_threads;
    int loads_per_thread_B = (TB + num_threads - 1) / num_threads;

    for (int ph = 0; ph < num_tiles; ph += P) {
        // A panels owned by this block: ph + block_index.x + s*CX
        for (int s = 0; s < SA; s++) {
            int panel = ph + block_index.x + s * CX;
            float* dst = tileA + s * TA;
            for (int load = 0; load < loads_per_thread_A; load++) {
                int idx = tid + load * num_threads;
                if (idx < TA) {
                    int local_row = idx / TILE_K;
                    int local_col = idx % TILE_K;
                    int global_row = blockIdx.y * TILE_SIZE + local_row;
                    int global_col = panel * TILE_K + local_col;
                    dst[idx] = (panel < num_tiles && global_row < n && global_col < n)
                                   ? A[global_row * n + global_col] : 0.0f;
                }
            }
        }
        // B panels owned by this block: ph + block_index.y + s*CY
        for (int s = 0; s < SB; s++) {
            int panel = ph + block_index.y + s * CY;
            float* dst = tileB + s * TB;
            for (int load = 0; load < loads_per_thread_B; load++) {
                int idx = tid + load * num_threads;
                if (idx < TB) {
                    int local_row = idx / TILE_SIZE;
                    int local_col = idx % TILE_SIZE;
                    int global_row = panel * TILE_K + local_row;
                    int global_col = blockIdx.x * TILE_SIZE + local_col;
                    dst[idx] = (panel < num_tiles && global_row < n && global_col < n)
                                   ? B[global_row * n + global_col] : 0.0f;
                }
            }
        }

        cluster.sync();

        for (int i = 0; i < P; i++) {
            if (ph + i < num_tiles) {
                // owner of A panel i in this cluster row, and of B panel i in this column
                int rank_a = (i % CX) + block_index.y * CX;
                int rank_b = block_index.x + (i % CY) * CX;
                float* remote_tileA = (float*)cluster.map_shared_rank(tileA, rank_a) + (i / CX) * TA;
                float* remote_tileB = (float*)cluster.map_shared_rank(tileB, rank_b) + (i / CY) * TB;

                #pragma unroll
                for (int k = 0; k < TILE_K; k++) {
                    #pragma unroll
                    for (int m = 0; m < COARSEN; m++) {
                        #pragma unroll
                        for (int nn = 0; nn < COARSEN; nn++) {
                            acc[m][nn] += remote_tileA[(ty + m * BLOCK_SIZE) * TILE_K + k] *
                                          remote_tileB[k * TILE_SIZE + tx + nn * BLOCK_SIZE];
                        }
                    }
                }
            }
        }

        cluster.sync();
    }

    #pragma unroll
    for (int m = 0; m < COARSEN; m++) {
        #pragma unroll
        for (int nn = 0; nn < COARSEN; nn++) {
            int row = blockIdx.y * TILE_SIZE + ty + m * BLOCK_SIZE;
            int col = blockIdx.x * TILE_SIZE + tx + nn * BLOCK_SIZE;
            if (row < n && col < n)
                C[row * n + col] = acc[m][nn];
        }
    }
}


//  DSM push version, any cluster shape CX x CY.
//
//  Same panel ownership as the pull version, but for every K-panel the owner
//  block copies (pushes) its tile into the recv_tileA / recv_tileB buffers of
//  all blocks that need it, and every block then computes from its own
//  receive buffers.  With CX = CY = 2 this is exactly the original 2x2 kernel.

template<int TILE_SIZE, int BLOCK_SIZE, int TILE_K>
__global__ void __launch_bounds__(1024)
matmul_dsm_push(float *A, float *B, float *C, int n) {
    cg::cluster_group cluster = cg::this_cluster();
    const dim3 cdim = cluster.dim_blocks();
    const int CX = cdim.x, CY = cdim.y;
    const int P = CX > CY ? CX : CY;
    const int SA = P / CX, SB = P / CY;
    const int TA = TILE_SIZE * TILE_K, TB = TILE_K * TILE_SIZE;

    extern __shared__ float shared_mem[];
    float* tileA      = shared_mem;                    // SA slots
    float* tileB      = tileA + SA * TA;               // SB slots
    float* recv_tileA = tileB + SB * TB;               // 1 slot
    float* recv_tileB = recv_tileA + TA;               // 1 slot

    dim3 block_index = cluster.block_index();
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BLOCK_SIZE + tx;
    int num_threads = BLOCK_SIZE * BLOCK_SIZE;

    const int COARSEN = TILE_SIZE / BLOCK_SIZE;
    float acc[TILE_SIZE/BLOCK_SIZE][TILE_SIZE/BLOCK_SIZE];
    #pragma unroll
    for (int i = 0; i < COARSEN; i++)
        #pragma unroll
        for (int j = 0; j < COARSEN; j++)
            acc[i][j] = 0.0f;

    int num_tiles = (n + TILE_K - 1) / TILE_K;
    int loads_per_thread_A = (TA + num_threads - 1) / num_threads;
    int loads_per_thread_B = (TB + num_threads - 1) / num_threads;

    for (int ph = 0; ph < num_tiles; ph += P) {
        for (int s = 0; s < SA; s++) {
            int panel = ph + block_index.x + s * CX;
            float* dst = tileA + s * TA;
            for (int load = 0; load < loads_per_thread_A; load++) {
                int idx = tid + load * num_threads;
                if (idx < TA) {
                    int local_row = idx / TILE_K;
                    int local_col = idx % TILE_K;
                    int global_row = blockIdx.y * TILE_SIZE + local_row;
                    int global_col = panel * TILE_K + local_col;
                    dst[idx] = (panel < num_tiles && global_row < n && global_col < n)
                                   ? A[global_row * n + global_col] : 0.0f;
                }
            }
        }
        for (int s = 0; s < SB; s++) {
            int panel = ph + block_index.y + s * CY;
            float* dst = tileB + s * TB;
            for (int load = 0; load < loads_per_thread_B; load++) {
                int idx = tid + load * num_threads;
                if (idx < TB) {
                    int local_row = idx / TILE_SIZE;
                    int local_col = idx % TILE_SIZE;
                    int global_row = panel * TILE_K + local_row;
                    int global_col = blockIdx.x * TILE_SIZE + local_col;
                    dst[idx] = (panel < num_tiles && global_row < n && global_col < n)
                                   ? B[global_row * n + global_col] : 0.0f;
                }
            }
        }

        __syncthreads();
        cluster.sync();

        for (int i = 0; i < P; i++) {
            int source_tile = ph + i;
            if (source_tile < num_tiles) {
                // This block owns A panel i of its cluster row: push it along the row.
                if ((int)block_index.x == i % CX) {
                    const float* src = tileA + (i / CX) * TA;
                    for (int target_x = 0; target_x < CX; target_x++) {
                        int target_rank = target_x + block_index.y * CX;
                        float* target_recv_A =
                            (float*)cluster.map_shared_rank(recv_tileA, target_rank);
                        for (int load = 0; load < loads_per_thread_A; load++) {
                            int idx = tid + load * num_threads;
                            if (idx < TA) target_recv_A[idx] = src[idx];
                        }
                    }
                }
                // This block owns B panel i of its cluster column: push it down the column.
                if ((int)block_index.y == i % CY) {
                    const float* src = tileB + (i / CY) * TB;
                    for (int target_y = 0; target_y < CY; target_y++) {
                        int target_rank = block_index.x + target_y * CX;
                        float* target_recv_B =
                            (float*)cluster.map_shared_rank(recv_tileB, target_rank);
                        for (int load = 0; load < loads_per_thread_B; load++) {
                            int idx = tid + load * num_threads;
                            if (idx < TB) target_recv_B[idx] = src[idx];
                        }
                    }
                }
            }

            __syncthreads();
            cluster.sync();

            if (source_tile < num_tiles) {
                #pragma unroll
                for (int k = 0; k < TILE_K; k++) {
                    #pragma unroll
                    for (int m = 0; m < COARSEN; m++) {
                        #pragma unroll
                        for (int nn = 0; nn < COARSEN; nn++) {
                            acc[m][nn] += recv_tileA[(ty + m * BLOCK_SIZE) * TILE_K + k] *
                                          recv_tileB[k * TILE_SIZE + tx + nn * BLOCK_SIZE];
                        }
                    }
                }
            }

            __syncthreads();
            cluster.sync();
        }
    }

    #pragma unroll
    for (int m = 0; m < COARSEN; m++) {
        #pragma unroll
        for (int nn = 0; nn < COARSEN; nn++) {
            int row = blockIdx.y * TILE_SIZE + ty + m * BLOCK_SIZE;
            int col = blockIdx.x * TILE_SIZE + tx + nn * BLOCK_SIZE;
            if (row < n && col < n)
                C[row * n + col] = acc[m][nn];
        }
    }
}



void verify_and_print(const char* label, float *ref, float *res, int n) {
    double max_diff = 0, mean_diff = 0;
    int samples = 10000;
    srand(42);

    for (int i = 0; i < samples; i++) {
        int idx = rand() % (n * n);
        double diff = fabs((double)ref[idx] - (double)res[idx]);
        if (diff > max_diff) max_diff = diff;
        mean_diff += diff;
    }
    mean_diff /= samples;

    printf("%s\tmax_diff: %.6g  mean_diff: %.3g  %s\n",
           label, max_diff, mean_diff, (max_diff < THRESHOLD ? "✓ OK" : "✗ ERROR"));
}


// Launches one DSM kernel with a CX x CY cluster.  Returns false (and prints
// "SKIPPED") when this GPU cannot run that cluster, so the other kernels of
// the run are still measured.
template<typename Kernel>
static bool launch_dsm(const char* name, Kernel kernel, dim3 grid, dim3 block,
                       size_t smem, int cx, int cy, int N,
                       float *d_A, float *d_B, float *d_C,
                       float *h_C_ref, float *h_C_test, size_t smem_optin) {
    printf("\nRunning %s (%dx%d cluster = %d blocks, %zu B shared/block)...\n",
           name, cx, cy, cx * cy, smem);
    if (smem > smem_optin) {
        printf("  SKIPPED %s: needs %zu B shared memory per block, GPU allows %zu B\n",
               name, smem, smem_optin);
        return false;
    }
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    if (cx * cy > 8) {
        cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        if (e != cudaSuccess) {
            cudaGetLastError();
            printf("  SKIPPED %s: non-portable cluster size %d not supported (%s)\n",
                   name, cx * cy, cudaGetErrorString(e));
            return false;
        }
    }

    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = cx;
    attr[0].val.clusterDim.y = cy;
    attr[0].val.clusterDim.z = 1;
    config.attrs = attr;
    config.numAttrs = 1;

    int max_clusters = 0;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&max_clusters, kernel, &config);
    if (e != cudaSuccess || max_clusters < 1) {
        cudaGetLastError();
        printf("  SKIPPED %s: a %dx%d cluster cannot be scheduled on this GPU (%s, max active clusters %d)\n",
               name, cx, cy, e == cudaSuccess ? "no error" : cudaGetErrorString(e), max_clusters);
        return false;
    }
    printf("  max active clusters: %d\n", max_clusters);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float ms;
    CUDA_CHECK(cudaMemset(d_C, 0, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, d_A, d_B, d_C, N));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double gflops = (2.0 * N * N * N) / (ms * 1e6);
    CUDA_CHECK(cudaMemcpy(h_C_test, d_C, (size_t)N * N * sizeof(float), cudaMemcpyDeviceToHost));
    printf("  %.4f ms, %.2f GFLOPS\t", ms, gflops);
    verify_and_print("vs. GLOBAL NAIVE", h_C_ref, h_C_test, N);
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return true;
}


template<int TILE_SIZE, int BLOCK_SIZE, int TILE_K>
int run_benchmark(int N, int cluster, float *d_A, float *d_B, float *d_C,
                  float *h_C_ref, float *h_C_test, size_t smem_optin) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float ms;

    int cx, cy;
    cluster_shape(cluster, &cx, &cy);
    printf("  N=%d, TILE_SIZE=%d, BLOCK_SIZE=%d, TILE_K=%d, CLUSTER=%d (%dx%d)\n",
           N, TILE_SIZE, BLOCK_SIZE, TILE_K, cluster, cx, cy);

    // Reference result (not a matmul_* kernel, so the sweep never profiles it).
    printf("Running naive reference (1x1/thread)\n");
    dim3 block_naive(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid_naive((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    CUDA_CHECK(cudaMemset(d_C, 0, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaEventRecord(start));
    naive_reference_mm<BLOCK_SIZE><<<grid_naive, block_naive>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaMemcpy(h_C_ref, d_C, (size_t)N * N * sizeof(float), cudaMemcpyDeviceToHost));
    printf("  %.4f ms, %.2f GFLOPS\n", ms, (2.0 * N * N * N) / (ms * 1e6));

    printf("\nRunning Global coarsened (%dx%d tiles, %dx%d/thread)\n",
           TILE_SIZE, TILE_SIZE, TILE_SIZE/BLOCK_SIZE, TILE_SIZE/BLOCK_SIZE);
    dim3 block_global(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid_global((N + TILE_SIZE - 1) / TILE_SIZE, (N + TILE_SIZE - 1) / TILE_SIZE);
    CUDA_CHECK(cudaMemset(d_C, 0, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaEventRecord(start));
    matmul_global<TILE_SIZE, BLOCK_SIZE><<<grid_global, block_global>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaMemcpy(h_C_test, d_C, (size_t)N * N * sizeof(float), cudaMemcpyDeviceToHost));
    printf("  %.4f ms, %.2f GFLOPS\t", ms, (2.0 * N * N * N) / (ms * 1e6));
    verify_and_print("vs. GLOBAL NAIVE", h_C_ref, h_C_test, N);

    printf("\nRunning BASELINE (shared memory, %dx%d tiles, %dx%d/thread)\n",
           TILE_SIZE, TILE_SIZE, TILE_SIZE/BLOCK_SIZE, TILE_SIZE/BLOCK_SIZE);
    dim3 block_base(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid_base((N + TILE_SIZE - 1) / TILE_SIZE, (N + TILE_SIZE - 1) / TILE_SIZE);
    size_t sharedMemSize_baseline = (TILE_SIZE * TILE_K + TILE_K * TILE_SIZE) * sizeof(float);
    CUDA_CHECK(cudaFuncSetAttribute(matmul_baseline<TILE_SIZE, BLOCK_SIZE, TILE_K>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)sharedMemSize_baseline));
    CUDA_CHECK(cudaMemset(d_C, 0, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaEventRecord(start));
    matmul_baseline<TILE_SIZE, BLOCK_SIZE, TILE_K><<<grid_base, block_base, sharedMemSize_baseline>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaMemcpy(h_C_test, d_C, (size_t)N * N * sizeof(float), cudaMemcpyDeviceToHost));
    printf("  %.4f ms, %.2f GFLOPS\t", ms, (2.0 * N * N * N) / (ms * 1e6));
    verify_and_print("vs. GLOBAL NAIVE", h_C_ref, h_C_test, N);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    // The grid must split into whole clusters.
    if (grid_base.x % cx != 0 || grid_base.y % cy != 0) {
        printf("\nSKIPPED DSM kernels: grid %dx%d does not divide into %dx%d clusters\n",
               grid_base.x, grid_base.y, cx, cy);
        return 3;
    }

    int P = cx > cy ? cx : cy;
    size_t tile_bytes = (size_t)TILE_SIZE * TILE_K * sizeof(float);
    size_t smem_pull = (size_t)(P / cx + P / cy) * tile_bytes;
    size_t smem_push = smem_pull + 2 * tile_bytes;

    int ran = 0;
    ran += launch_dsm("DSM PULL", matmul_dsm_pull<TILE_SIZE, BLOCK_SIZE, TILE_K>, grid_base,
                      block_base, smem_pull, cx, cy, N, d_A, d_B, d_C, h_C_ref, h_C_test,
                      smem_optin);
    ran += launch_dsm("DSM PUSH", matmul_dsm_push<TILE_SIZE, BLOCK_SIZE, TILE_K>, grid_base,
                      block_base, smem_push, cx, cy, N, d_A, d_B, d_C, h_C_ref, h_C_test,
                      smem_optin);
    // Exit code 3 = no DSM kernel could run with this cluster size.
    return ran > 0 ? 0 : 3;
}



int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        printf("Usage: %s <N> <TILE_SIZE> <BLOCK_SIZE> [CLUSTER_SIZE=4]\n", argv[0]);
        printf("  CLUSTER_SIZE = blocks per cluster: 1, 2, 4, 8 or 16 (16 needs non-portable support)\n");
        return 1;
    }

    int N = atoi(argv[1]);
    int TILE_SIZE = atoi(argv[2]);
    int BLOCK_SIZE = atoi(argv[3]);
    int CLUSTER = argc == 5 ? atoi(argv[4]) : 4;
    const int TILE_K = 32;

    // N must split into 128-wide tiles that group into 4x2 clusters: N % 512 == 0.
    if (N < 1024 || N > 16384 || N % 512 != 0) {
        fprintf(stderr, "Error: N must be a multiple of 512 between 1024 and 16384\n");
        return 1;
    }
    if (TILE_SIZE != 32 && TILE_SIZE != 64 && TILE_SIZE != 128) {
        fprintf(stderr, "Error: TILE_SIZE must be 32, 64, or 128\n");
        return 1;
    }
    if (BLOCK_SIZE != 16 && BLOCK_SIZE != 32) {
        fprintf(stderr, "Error: BLOCK_SIZE must be 16 or 32\n");
        return 1;
    }
    if (TILE_SIZE % BLOCK_SIZE != 0) {
        fprintf(stderr, "Error: TILE_SIZE must be divisible by BLOCK_SIZE\n");
        return 1;
    }
    if (BLOCK_SIZE * BLOCK_SIZE > 1024) {
        fprintf(stderr, "Error: BLOCK_SIZE x BLOCK_SIZE must not exceed 1024 threads\n");
        return 1;
    }
    if (CLUSTER != 1 && CLUSTER != 2 && CLUSTER != 4 && CLUSTER != 8 && CLUSTER != 16) {
        fprintf(stderr, "Error: CLUSTER_SIZE must be 1, 2, 4, 8 or 16\n");
        return 1;
    }

    printf("Configuration: N=%d, TILE_SIZE=%d, BLOCK_SIZE=%dx%d, TILE_K=%d, CLUSTER=%d\n",
           N, TILE_SIZE, BLOCK_SIZE, BLOCK_SIZE, TILE_K, CLUSTER);
    printf("Memory: %.2f GB\n", 3.0 * N * N * sizeof(float) / (1024.0*1024.0*1024.0));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d), %zu B opt-in shared memory per block\n",
           prop.name, prop.major, prop.minor, (size_t)prop.sharedMemPerBlockOptin);

    float *h_A = (float*)malloc((size_t)N * N * sizeof(float));
    float *h_B = (float*)malloc((size_t)N * N * sizeof(float));
    float *h_C_ref = (float*)malloc((size_t)N * N * sizeof(float));
    float *h_C_test = (float*)malloc((size_t)N * N * sizeof(float));

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, (size_t)N * N * sizeof(float)));

    srand(42);
    for (size_t i = 0; i < (size_t)N * N; i++) {
        h_A[i] = ((float)rand() / RAND_MAX) - 0.5f;
        h_B[i] = ((float)rand() / RAND_MAX) - 0.5f;
    }
    CUDA_CHECK(cudaMemcpy(d_A, h_A, (size_t)N * N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, (size_t)N * N * sizeof(float), cudaMemcpyHostToDevice));

    size_t optin = (size_t)prop.sharedMemPerBlockOptin;
    int rc = 1;
    if (TILE_SIZE == 32 && BLOCK_SIZE == 16) {
        rc = run_benchmark<32, 16, 32>(N, CLUSTER, d_A, d_B, d_C, h_C_ref, h_C_test, optin);
    } else if (TILE_SIZE == 32 && BLOCK_SIZE == 32) {
        rc = run_benchmark<32, 32, 32>(N, CLUSTER, d_A, d_B, d_C, h_C_ref, h_C_test, optin);
    } else if (TILE_SIZE == 64 && BLOCK_SIZE == 16) {
        rc = run_benchmark<64, 16, 32>(N, CLUSTER, d_A, d_B, d_C, h_C_ref, h_C_test, optin);
    } else if (TILE_SIZE == 64 && BLOCK_SIZE == 32) {
        rc = run_benchmark<64, 32, 32>(N, CLUSTER, d_A, d_B, d_C, h_C_ref, h_C_test, optin);
    } else if (TILE_SIZE == 128 && BLOCK_SIZE == 16) {
        rc = run_benchmark<128, 16, 32>(N, CLUSTER, d_A, d_B, d_C, h_C_ref, h_C_test, optin);
    } else if (TILE_SIZE == 128 && BLOCK_SIZE == 32) {
        rc = run_benchmark<128, 32, 32>(N, CLUSTER, d_A, d_B, d_C, h_C_ref, h_C_test, optin);
    }

    free(h_A);
    free(h_B);
    free(h_C_ref);
    free(h_C_test);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return rc;
}

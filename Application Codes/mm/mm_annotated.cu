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
__global__ void matmul_global_naive(float *A, float *B, float *C, int n) {
    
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



//  DSM pull version.

template<int TILE_SIZE, int BLOCK_SIZE, int TILE_K>
__global__ void __launch_bounds__(1024) __cluster_dims__(2, 2, 1)
matmul_dsm_pull(float *A, float *B, float *C, int n) {
    
    cg::cluster_group cluster = cg::this_cluster();

    // Since cluster_dims is 2x2x1, cluster.dim_blocks().x = 2.
   
    const int cluster_size = cluster.dim_blocks().x;

    extern __shared__ float shared_mem[];
    float* tileA = shared_mem;
    float* tileB = shared_mem + TILE_SIZE * TILE_K;

    // Block coordinates inside the cluster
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

    
    // In each phase different blocks in the cluster load different K-panels.
    for (int ph = 0; ph < num_tiles; ph += cluster_size) {
        
        // Each block loads one A tile into its own shared memory.
      
        int num_elements_A = TILE_SIZE * TILE_K;
        int loads_per_thread_A = (num_elements_A + num_threads - 1) / num_threads;
        
        for (int load = 0; load < loads_per_thread_A; load++) {
            int idx = tid + load * num_threads;
            if (idx < num_elements_A) {
                int local_row = idx / TILE_K;
                int local_col = idx % TILE_K;

                int global_row = blockIdx.y * TILE_SIZE + local_row;
                int global_col = (block_index.x + ph) * TILE_K + local_col;
                
                tileA[local_row * TILE_K + local_col] = 
                    (global_row < n && global_col < n) ? A[global_row * n + global_col] : 0.0f;
            }
        }

        
        // Each block also loads one B tile into its own shared memory.
       
        int num_elements_B = TILE_K * TILE_SIZE;
        int loads_per_thread_B = (num_elements_B + num_threads - 1) / num_threads;
        
        for (int load = 0; load < loads_per_thread_B; load++) {
            int idx = tid + load * num_threads;
            if (idx < num_elements_B) {
                int local_row = idx / TILE_SIZE;
                int local_col = idx % TILE_SIZE;

                int global_row = (block_index.y + ph) * TILE_K + local_row;
                int global_col = blockIdx.x * TILE_SIZE + local_col;
                
                tileB[local_row * TILE_SIZE + local_col] = 
                    (global_row < n && global_col < n) ? B[global_row * n + global_col] : 0.0f;
            }
        }

        
        __syncthreads();

        
        cluster.sync();

        
        for (int i = 0; i < cluster_size; i++) {
            int source_tile = ph + i;
            if (source_tile < num_tiles) {
                // rank_a says which block in this cluster row has the needed A tile.
                // rank_b says which block in this cluster column has the needed B tile.
                int rank_a = i + block_index.y * cluster_size;
                int rank_b = block_index.x + i * cluster_size;

                // Pull remote shared-memory pointers from the owner blocks.
                float* remote_tileA = (float*)cluster.map_shared_rank(tileA, rank_a);
                float* remote_tileB = (float*)cluster.map_shared_rank(tileB, rank_b);

                // Compute using the remote tiles.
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



//  DSM push version.

// instead of each block directly pulling remote data at compute time,
// the owner block  copies  its tile into receivers' buffers.
// Each block has extra shared-memory buffers recv_tileA and recv_tileB.
// After push  every block computes from its local receive buffers.

template<int TILE_SIZE, int BLOCK_SIZE, int TILE_K>
__global__ void __launch_bounds__(1024) __cluster_dims__(2, 2, 1)
matmul_dsm_push(float *A, float *B, float *C, int n) {
    cg::cluster_group cluster = cg::this_cluster();
    const int cluster_size = cluster.dim_blocks().x;

    
    // tileA/tileB , the data this block loads from global memory.
    // recv_tileA/recv_tileB , the incoming tiles pushed from the owner blocks.
    extern __shared__ float shared_mem[];
    float* tileA      = shared_mem;
    float* tileB      = shared_mem + TILE_SIZE * TILE_K;
    float* recv_tileA = shared_mem + 2 * TILE_SIZE * TILE_K;
    float* recv_tileB = shared_mem + 2 * TILE_SIZE * TILE_K + TILE_SIZE * TILE_K;

    dim3 block_index = cluster.block_index();

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BLOCK_SIZE + tx;
    int num_threads = BLOCK_SIZE * BLOCK_SIZE;

    
    int my_rank = block_index.y * cluster_size + block_index.x;

    const int COARSEN = TILE_SIZE / BLOCK_SIZE;
    float acc[TILE_SIZE/BLOCK_SIZE][TILE_SIZE/BLOCK_SIZE];
    
   
    #pragma unroll
    for (int i = 0; i < COARSEN; i++)
        #pragma unroll
        for (int j = 0; j < COARSEN; j++)
            acc[i][j] = 0.0f;

    int num_tiles = (n + TILE_K - 1) / TILE_K;

    for (int ph = 0; ph < num_tiles; ph += cluster_size) {
      
        
        // Load this block's A tile from global memory.
      
        int num_elements_A = TILE_SIZE * TILE_K;
        int loads_per_thread_A = (num_elements_A + num_threads - 1) / num_threads;
        
        for (int load = 0; load < loads_per_thread_A; load++) {
            int idx = tid + load * num_threads;
            if (idx < num_elements_A) {
                int local_row = idx / TILE_K;
                int local_col = idx % TILE_K;
                int global_row = blockIdx.y * TILE_SIZE + local_row;
                int global_col = (block_index.x + ph) * TILE_K + local_col;
                
                tileA[local_row * TILE_K + local_col] = 
                    (global_row < n && global_col < n) ? A[global_row * n + global_col] : 0.0f;
            }
        }

       
        // Load this block's B tile from global memory.
        
        int num_elements_B = TILE_K * TILE_SIZE;
        int loads_per_thread_B = (num_elements_B + num_threads - 1) / num_threads;
        
        for (int load = 0; load < loads_per_thread_B; load++) {
            int idx = tid + load * num_threads;
            if (idx < num_elements_B) {
                int local_row = idx / TILE_SIZE;
                int local_col = idx % TILE_SIZE;
                int global_row = (block_index.y + ph) * TILE_K + local_row;
                int global_col = blockIdx.x * TILE_SIZE + local_col;
                
                tileB[local_row * TILE_SIZE + local_col] = 
                    (global_row < n && global_col < n) ? B[global_row * n + global_col] : 0.0f;
            }
        }

        __syncthreads();
        cluster.sync();

        
        for (int i = 0; i < cluster_size; i++) {
            int source_tile = ph + i;
            if (source_tile < num_tiles) {
                int rank_a = i + block_index.y * cluster_size;
                int rank_b = block_index.x + i * cluster_size;

                // If this block has the A tile needed by others in the same cluster row then 
                // push it into every target block's recv_tileA buffer.
                if (my_rank == rank_a) {
                    for (int target_x = 0; target_x < cluster_size; target_x++) {
                        int target_rank = block_index.y * cluster_size + target_x;
                        float* target_recv_A =
                            (float*)cluster.map_shared_rank(recv_tileA, target_rank);

                        for (int load = 0; load < loads_per_thread_A; load++) {
                            int idx = tid + load * num_threads;
                            if (idx < num_elements_A) {
                                target_recv_A[idx] = tileA[idx];
                            }
                        }
                    }
                }

                // If this block owns the B tile needed by others in the same cluster column,
                // push it into every target block's recv_tileB buffer.
                if (my_rank == rank_b) {
                    for (int target_y = 0; target_y < cluster_size; target_y++) {
                        int target_rank = target_y * cluster_size + block_index.x;
                        float* target_recv_B =
                            (float*)cluster.map_shared_rank(recv_tileB, target_rank);

                        for (int load = 0; load < loads_per_thread_B; load++) {
                            int idx = tid + load * num_threads;
                            if (idx < num_elements_B) {
                                target_recv_B[idx] = tileB[idx];
                            }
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



template<int TILE_SIZE, int BLOCK_SIZE, int TILE_K>
void run_benchmark(int N, float *d_A, float *d_B, float *d_C, 
                   float *h_C_ref, float *h_C_test) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float ms;

    printf("  N=%d, TILE_SIZE=%d, BLOCK_SIZE=%d, TILE_K=%d\n", N, TILE_SIZE, BLOCK_SIZE, TILE_K);
    
  
    printf("Running Global naive (1×1/thread)\n");
    dim3 block_naive(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid_naive((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (N + BLOCK_SIZE - 1) / BLOCK_SIZE);

    CUDA_CHECK(cudaMemset(d_C, 0, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaEventRecord(start));
    matmul_global_naive<BLOCK_SIZE><<<grid_naive, block_naive>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double gflops_global_naive = (2.0 * N * N * N) / (ms * 1e6);

    
    CUDA_CHECK(cudaMemcpy(h_C_ref, d_C, (size_t)N * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    printf("  %.4f ms, %.2f GFLOPS\n", ms, gflops_global_naive);

    
    printf("\nRunning Global coarsened (%d×%d tiles, %d×%d/thread)\n", 
           TILE_SIZE, TILE_SIZE, TILE_SIZE/BLOCK_SIZE, TILE_SIZE/BLOCK_SIZE);

    dim3 block_global(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid_global((N + TILE_SIZE - 1) / TILE_SIZE,
                     (N + TILE_SIZE - 1) / TILE_SIZE);

    CUDA_CHECK(cudaMemset(d_C, 0, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaEventRecord(start));
    matmul_global<TILE_SIZE, BLOCK_SIZE><<<grid_global, block_global>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double gflops_global = (2.0 * N * N * N) / (ms * 1e6);
    CUDA_CHECK(cudaMemcpy(h_C_test, d_C, (size_t)N * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    printf("  %.4f ms, %.2f GFLOPS\t", ms, gflops_global);
    verify_and_print("vs. GLOBAL NAIVE", h_C_ref, h_C_test, N);

   
    printf("\nRunning BASELINE (shared memory, %d×%d tiles, %d×%d/thread)\n",
           TILE_SIZE, TILE_SIZE, TILE_SIZE/BLOCK_SIZE, TILE_SIZE/BLOCK_SIZE);

    dim3 block_base(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid_base((N + TILE_SIZE - 1) / TILE_SIZE,
                   (N + TILE_SIZE - 1) / TILE_SIZE);

    
    size_t sharedMemSize_baseline = (TILE_SIZE * TILE_K + TILE_K * TILE_SIZE) * sizeof(float);

    
    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_baseline<TILE_SIZE, BLOCK_SIZE, TILE_K>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)sharedMemSize_baseline));

    CUDA_CHECK(cudaMemset(d_C, 0, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaEventRecord(start));

    matmul_baseline<TILE_SIZE, BLOCK_SIZE, TILE_K><<<grid_base, block_base, sharedMemSize_baseline>>>(d_A, d_B, d_C, N);

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double gflops_base = (2.0 * N * N * N) / (ms * 1e6);
    CUDA_CHECK(cudaMemcpy(h_C_test, d_C, (size_t)N * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    printf("  %.4f ms, %.2f GFLOPS\t", ms, gflops_base);
    verify_and_print("vs. GLOBAL NAIVE", h_C_ref, h_C_test, N);

    
    printf("\nRunning DSM PULL (%d×%d tiles, 2×2 cluster)...\n", TILE_SIZE, TILE_SIZE);

    
    size_t sharedMemSize_pull = TILE_SIZE * TILE_K * 2 * sizeof(float);

    cudaLaunchConfig_t config_pull = {};
    config_pull.gridDim = grid_base;
    config_pull.blockDim = block_base;
    config_pull.dynamicSmemBytes = sharedMemSize_pull;

    
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 2;
    attr[0].val.clusterDim.z = 1;
    config_pull.attrs = attr;
    config_pull.numAttrs = 1;

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_dsm_pull<TILE_SIZE, BLOCK_SIZE, TILE_K>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)sharedMemSize_pull));

    CUDA_CHECK(cudaMemset(d_C, 0, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaLaunchKernelEx(&config_pull, matmul_dsm_pull<TILE_SIZE, BLOCK_SIZE, TILE_K>,
                                  d_A, d_B, d_C, N));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double gflops_pull = (2.0 * N * N * N) / (ms * 1e6);
    CUDA_CHECK(cudaMemcpy(h_C_test, d_C, (size_t)N * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    printf("  %.4f ms, %.2f GFLOPS\t", ms, gflops_pull);
    verify_and_print("vs. GLOBAL NAIVE", h_C_ref, h_C_test, N);

    
    printf("\nRunning DSM PUSH (%d×%d tiles, 2×2 cluster)...\n", TILE_SIZE, TILE_SIZE);

    // Shared memory = tileA + tileB + recv_tileA + recv_tileB.
    size_t sharedMemSize_push = TILE_SIZE * TILE_K * 4 * sizeof(float);

    cudaLaunchConfig_t config_push = {};
    config_push.gridDim = grid_base;
    config_push.blockDim = block_base;
    config_push.dynamicSmemBytes = sharedMemSize_push;
    config_push.attrs = attr;
    config_push.numAttrs = 1;

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_dsm_push<TILE_SIZE, BLOCK_SIZE, TILE_K>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)sharedMemSize_push));

    CUDA_CHECK(cudaMemset(d_C, 0, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaLaunchKernelEx(&config_push, matmul_dsm_push<TILE_SIZE, BLOCK_SIZE, TILE_K>,
                                  d_A, d_B, d_C, N));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double gflops_push = (2.0 * N * N * N) / (ms * 1e6);
    CUDA_CHECK(cudaMemcpy(h_C_test, d_C, (size_t)N * N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    printf("  %.4f ms, %.2f GFLOPS\t", ms, gflops_push);
    verify_and_print("vs. GLOBAL NAIVE", h_C_ref, h_C_test, N);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}



int main(int argc, char **argv) {
    if (argc != 4) {
        printf("Usage: %s <N> <TILE_SIZE> <BLOCK_SIZE>\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    int TILE_SIZE = atoi(argv[2]);
    int BLOCK_SIZE = atoi(argv[3]);

    
    const int TILE_K = 32;

    
    if (N != 1024 && N != 2048 && N != 4096 && N != 8192) {
        fprintf(stderr, "Error: N must be 1024, 2048, 4096, or 8192\n");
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
        fprintf(stderr, "Error: BLOCK_SIZE × BLOCK_SIZE must not exceed 1024 threads\n");
        return 1;
    }

    printf("Configuration: N=%d, TILE_SIZE=%d, BLOCK_SIZE=%dx%d, TILE_K=%d\n",
           N, TILE_SIZE, BLOCK_SIZE, BLOCK_SIZE, TILE_K);
    printf("Memory: %.2f GB\n",
           3.0 * N * N * sizeof(float) / (1024.0*1024.0*1024.0));

    
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);

   
    float *h_A = (float*)malloc(N * N * sizeof(float));
    float *h_B = (float*)malloc(N * N * sizeof(float));
    float *h_C_ref = (float*)malloc(N * N * sizeof(float));
    float *h_C_test = (float*)malloc(N * N * sizeof(float));

   
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)N * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, (size_t)N * N * sizeof(float)));

    
    srand(42);
    for (size_t i = 0; i < (size_t)N * N; i++) {
        h_A[i] = ((float)rand() / RAND_MAX) - 0.5f;
        h_B[i] = ((float)rand() / RAND_MAX) - 0.5f;
    }

   
    CUDA_CHECK(cudaMemcpy(d_A, h_A, (size_t)N * N * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, (size_t)N * N * sizeof(float),
                          cudaMemcpyHostToDevice));

    
    if (TILE_SIZE == 32 && BLOCK_SIZE == 16) {
        run_benchmark<32, 16, 32>(N, d_A, d_B, d_C, h_C_ref, h_C_test);
    } else if (TILE_SIZE == 32 && BLOCK_SIZE == 32) {
        run_benchmark<32, 32, 32>(N, d_A, d_B, d_C, h_C_ref, h_C_test);
    } else if (TILE_SIZE == 64 && BLOCK_SIZE == 16) {
        run_benchmark<64, 16, 32>(N, d_A, d_B, d_C, h_C_ref, h_C_test);
    } else if (TILE_SIZE == 64 && BLOCK_SIZE == 32) {
        run_benchmark<64, 32, 32>(N, d_A, d_B, d_C, h_C_ref, h_C_test);
    } else if (TILE_SIZE == 128 && BLOCK_SIZE == 16) {
        run_benchmark<128, 16, 32>(N, d_A, d_B, d_C, h_C_ref, h_C_test);
    } else if (TILE_SIZE == 128 && BLOCK_SIZE == 32) {
        run_benchmark<128, 32, 32>(N, d_A, d_B, d_C, h_C_ref, h_C_test);
    }

    
    free(h_A);
    free(h_B);
    free(h_C_ref);
    free(h_C_test);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}

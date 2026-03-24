#include <iostream>
#include <cuda_runtime.h>

#define TILE_SIZE 16

__global__ void matmul_tiled(const float *A, const float *B, float *C, int M, int K, int N) {
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    float value = 0.0f;
    for(int k = 0; k < (K + TILE_SIZE - 1)/TILE_SIZE; k++) {
        int A_col = k * TILE_SIZE + threadIdx.x;
        if(row < M && A_col < K) tileA[threadIdx.y][threadIdx.x] = A[row * K + A_col];
        else tileA[threadIdx.y][threadIdx.x] = 0.0f;

        int B_row = k * TILE_SIZE + threadIdx.y;
        if(col < N && B_row < K) tileB[threadIdx.y][threadIdx.x] = B[B_row * N + col];
        else tileB[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for(int i = 0; i < TILE_SIZE; i++) value += tileA[threadIdx.y][i] * tileB[i][threadIdx.x];
        __syncthreads();
    }

    if(row < M && col < N) C[row * N + col] = value;
}

void fill_random(float *mat, int size) {
    for (int i = 0; i < size; i++)
        mat[i] = (float)rand() / RAND_MAX;
}

void matmul_cpu(const float *A, const float *B, float *C, int M, int K, int N) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++)
                sum += A[i * K + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
}

bool verify(float* h_c_ref, float* h_c, int size, float tolerance) {
    for(int i = 0; i < size; i++) {
        if(fabsf(*(h_c_ref + i) - *(h_c + i)) > tolerance) return false;
    }
    return true;
}

int main() {
    const int M = 512;
    const int N = 256;
    const int K = 512;

    const int bytesA = M * K * sizeof(float);
    const int bytesB = K * N * sizeof(float);
    const int bytesC = M * N * sizeof(float);

    float* h_a = (float*)malloc(bytesA);
    float* h_b = (float*)malloc(bytesB);
    float* h_c = (float*)malloc(bytesC);
    float* h_c_ref = (float*)malloc(bytesC);

    fill_random(h_a, M*K);
    fill_random(h_b, K*N);

    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytesA);
    cudaMalloc(&d_b, bytesB);
    cudaMalloc(&d_c, bytesC);

    cudaMemcpy(d_a, h_a, bytesA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytesB, cudaMemcpyHostToDevice);

    dim3 blockDim(16, 16);
    dim3 gridDim((N + blockDim.x - 1) / blockDim.x,
                 (M + blockDim.y - 1) / blockDim.y);

    matmul_tiled<<<gridDim, blockDim>>>(d_a, d_b, d_c, M, K, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matmul_tiled<<<gridDim, blockDim>>>(d_a, d_b, d_c, M, K, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaMemcpy(h_c, d_c, bytesC, cudaMemcpyDeviceToHost);

    matmul_cpu(h_a, h_b, h_c_ref, M, K, N);
    bool ok = verify(h_c_ref, h_c, M*N, 1e-3f);

    printf("Matrix sizes: A(%d x %d)  B(%d x %d)  C(%d x %d)\n", M, K, K, N, M, N);
    printf("Block dim   : (%d, %d)\n", blockDim.x, blockDim.y);
    printf("Grid dim    : (%d, %d)\n", gridDim.x, gridDim.y);
    printf("Kernel time : %.3f ms\n", ms);
    printf("Verification: %s\n", ok ? "PASSED" : "FAILED");

    // cudaError_t status = cudaDeviceSynchronize();
    // if (status != cudaSuccess) {
    //     std::cerr << "error\n";
    // }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);
    free(h_c_ref);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;

}
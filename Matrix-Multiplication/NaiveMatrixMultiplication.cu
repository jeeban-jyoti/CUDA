%%writefile naive_mat_mul.cu
#include <iostream>
#include <cuda_runtime.h>

__global__ void mat_mul(const float* a, const float* b, float* c, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if(row < M && col < N) {
        float sum = 0.0f;
        for(int k = 0; k < K; k++) {
            sum += a[row * K + k] * b[k * N + col];
        }
        c[row * N + col] = sum;
    }
}

__global__ void matmul_tiled(const float *A, const float *B, float *C, int M, int N, int K) {
    //TODO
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
    d_a = cudaMalloc(&d_a, bytesA);
    d_b = cudaMalloc(&d_b, bytesB);
    d_c = cudaMalloc(&d_c, bytesC);

    cudaMemcpy(d_a, h_a, bytesA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytesB, cudaMemcpyHostToDevice);

    dim3 blockDim(16, 16);
    dim3 gridDim(()/blockDim.x, ()/blockDim.y)

    mat_mul<<<gridDim, blockDim>>>(d_a, d_b, d_c, M, K, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    mat_mul<<<gridDim, blockDim>>>(d_a, d_b, d_c, M, K, N);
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
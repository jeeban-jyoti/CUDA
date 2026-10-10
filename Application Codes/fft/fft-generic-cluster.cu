#include "large_block.cuh"

#include <cooperative_groups.h>
#include <math.h>
#include <iostream>

__device__ float2 FFT_W(int m, int N) {
  float2 res;
  res.x = 0;
  res.y = 0;
  sincosf(-2 * M_PI * fdividef((float)m, (float)N),
          &res.y,
          &res.x);  // sin and cos simultaniously
  return res;
}

__device__ float2 comp_add(float2 a, float2 b) {
  float2 res;
  res.x = a.x + b.x;
  res.y = a.y + b.y;
  return res;
}

__device__ float2 comp_mul(float2 a, float2 b) {
  float2 res;
  res.x = a.x * b.x - a.y * b.y;
  res.y = a.x * b.y + a.y * b.x;
  return res;
}

__global__ void FFT_Kernal_shared_mem_2(
    const int smem_size, float2* input, float2* output, int n, int logN) {
  int idx = (cooperative_groups::this_cluster().block_index() *
                 cooperative_groups::this_thread_block().dim_threads() +
             cooperative_groups::this_thread_block().thread_index())
                .x;  // idx
  extern __shared__ float2 share_in_p[];
  cluster_shmem<float2> share_in(share_in_p, smem_size);

  // load the input data into shared, but with the reorder
  // now every thread loads 2 elements
  if (idx < (n / 2)) {
    unsigned int reverse_num = 0;
    int i;
    for (i = 0; i < logN; i++) {
      if ((idx & (1 << i))) reverse_num |= 1 << ((logN - 1) - i);
    }
    share_in[idx] = input[reverse_num];

    // and the secound shifted
    reverse_num = 0;
    for (i = 0; i < logN; i++) {
      if ((idx + (n / 2) & (1 << i))) reverse_num |= 1 << ((logN - 1) - i);
    }
    share_in[idx + (n / 2)] = input[reverse_num];
  }
  cooperative_groups::this_cluster().sync();

  // phases
  for (int i = 1; i <= logN; i++) {
    int mh = 1 << ((i)-1);  // 2 ** (i - 1)
    int j = idx % (mh << 1);

    if (!(idx & mh)) {
      float2 in_val_1 = share_in[idx];
      float2 in_val_2 = share_in[idx + mh];
      float2 res_1, res_2;

      res_1 = comp_add(in_val_1, comp_mul(in_val_2, FFT_W(j, mh << 1)));
      j = idx + mh % (mh << 1);
      res_2 = comp_add(comp_mul(in_val_2, FFT_W(j, mh << 1)), in_val_1);
      share_in[idx] = res_1;
      share_in[idx + mh] = res_2;
    } else {
      int idx_shift = (idx - mh) + (n / 2);
      float2 in_val_1 = share_in[idx_shift];
      float2 in_val_2 = share_in[idx_shift + mh];
      float2 res_1, res_2;
      j = idx_shift % (mh << 1);
      res_1 = comp_add(in_val_1, comp_mul(in_val_2, FFT_W(j, mh << 1)));
      j = idx_shift + mh % (mh << 1);
      res_2 = comp_add(comp_mul(in_val_2, FFT_W(j, mh << 1)), in_val_1);
      share_in[idx_shift] = res_1;
      share_in[idx_shift + mh] = res_2;
    }
    cooperative_groups::this_cluster().sync();
  }
  // load back
  output[idx] = share_in[idx];
  output[idx + (n / 2)] = share_in[idx + (n / 2)];
}

// Cluster Size parameter should be ignored here
void gpu_fft(float2* input, float2* output, int FFT_size, int cluster_size) {
  /*
  This function calculates the dit fft with gpu
  */

  // depending on size there are different ways to calc the dit fft

  // first check if the FFT_size is a power of two, otherwise return
  printf("\nstart fft on gpu for size %d\n", FFT_size);
  if ((FFT_size & (FFT_size - 1)) != 0) {
    printf("please input a power of two");
    return;
  }
  // allocate the space in dram for in and output
  int size = FFT_size * sizeof(float2);
  float2 *i_d, *o_d;
  cudaMalloc((void**)&i_d, size);
  cudaMalloc((void**)&o_d, size);

  // input the input
  cudaMemcpy(i_d, input, size, cudaMemcpyHostToDevice);

  // needed vars multiple times
  int logN = (int)log2f((float)FFT_size);

  // look at device and invoke correct kernal
  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, 0);  // 0-th device

  // if the shared mem is the limitation, how many blocks do we need then?
  int num_blocks = 1;

  // CASE 1: just one block -> can be calculated in shared mem completly
  if (num_blocks == 1) {
    printf("CASE 1\n");

    launch_cluster(FFT_Kernal_shared_mem_2,
                   1,
                   FFT_size / 2,
                   FFT_size * 2 * sizeof(float),
                   i_d,
                   o_d,
                   FFT_size,
                   (int)log2f((float)FFT_size));
    // copy result back
    cudaMemcpy(output, o_d, size, cudaMemcpyDeviceToHost);
  }

  // free the space created by malloc
  cudaFree(i_d);
  cudaFree(o_d);
}
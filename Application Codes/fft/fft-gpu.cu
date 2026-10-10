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

__global__ void FFT_Kernal_shared_mem_2(float2* input,
                                        float2* output,
                                        int n,
                                        int logN) {
  int idx = threadIdx.x;  // idx
  extern __shared__ float2 share_in[];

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
  __syncthreads();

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
    __syncthreads();
  }
  // load back
  output[idx] = share_in[idx];
  output[idx + (n / 2)] = share_in[idx + (n / 2)];
}

__global__ void DIT_FFT_MULTIPLE_BLOCK(float2* input,
                                       float2* output,
                                       int n,
                                       int logN) {
  int idx = threadIdx.x + blockIdx.x * blockDim.x;  // idx
  cooperative_groups::grid_group g = cooperative_groups::this_grid();
  extern __shared__ float2 share_in[];

  if (idx < n) {
    // calc in shared as long as possible, therefor load in shared first
    unsigned int reverse_num = 0;
    int i;
    for (i = 0; i < logN; i++) {
      if ((idx & (1 << i))) reverse_num |= 1 << ((logN - 1) - i);
    }
    share_in[threadIdx.x] = input[reverse_num];
    g.sync();

    // load permutated back
    input[idx] = share_in[threadIdx.x];

    g.sync();

    // phases
    for (int i = 1; i <= logN; i++) {
      int mh = 1 << (i - 1);  // 2 ** (i - 1)
      int j = idx % (mh << 1);
      float2 res;

      if (!(idx & mh)) {
        float2 in_val;
        // if in shared
        if (idx + mh < (blockDim.x) * (blockIdx.x + 1))
          in_val = share_in[(idx + mh) % blockDim.x];
        // if not
        else
          in_val = input[idx + mh];
        // calc
        res = comp_add(share_in[threadIdx.x],
                       comp_mul(in_val, FFT_W(j, mh << 1)));
      } else {
        float2 in_val;
        // if in shared
        if (idx - mh >= (blockDim.x) * blockIdx.x)
          in_val = share_in[(idx - mh) % blockDim.x];
        // if not
        else
          in_val = input[idx - mh];
        // calc
        res = comp_add(comp_mul(share_in[threadIdx.x], FFT_W(j, mh << 1)),
                       in_val);
      }

      g.sync();
      share_in[threadIdx.x] = res;
      input[idx] = res;
      g.sync();
    }
  }
}

__global__ void DIT_FFT_MULTIPLE_KERNEL_RELAUNCH(
    float2* input, float2* output, int n, int logN, int cyc) {
  // if cyc == 0 -> beginning, calc in shared as long as possible
  extern __shared__ float2 share_in[];
  int idx = threadIdx.x + blockDim.x * blockIdx.x;  // idx
  // the first launch clcs in shared and writes back
  if (cyc == 0) {
    int cyc_in_shared_possible = (int)log2f((float)blockDim.x);
    if (cyc_in_shared_possible > logN) cyc_in_shared_possible = logN;
    // load the input data into shared
    if (idx < n) {
      unsigned int reverse_num = 0;
      int i;
      for (i = 0; i < logN; i++) {
        if ((idx & (1 << i))) reverse_num |= 1 << ((logN - 1) - i);
      }
      share_in[threadIdx.x] = input[reverse_num];
      __syncthreads();
      // phases
      for (int i = 1; i <= cyc_in_shared_possible; i++) {
        int mh = 1 << (i - 1);  // 2 ** (i - 1)
        int j = idx % (mh << 1);
        float2 res;
        if (!(idx & mh)) {
          // load
          float2 in_val;
          in_val = share_in[(idx + mh) % blockDim.x];
          // calc
          res = comp_add(share_in[threadIdx.x],
                         comp_mul(in_val, FFT_W(j, mh << 1)));
        } else {
          // load
          float2 in_val;
          in_val = share_in[(idx - mh) % blockDim.x];
          // calc
          res = comp_add(comp_mul(share_in[threadIdx.x], FFT_W(j, mh << 1)),
                         in_val);
        }
        __syncthreads();
        share_in[threadIdx.x] = res;
        __syncthreads();
      }
      // write the result back
      output[idx] = share_in[threadIdx.x];
      return;
    }
  } else {
    // the next calls pull data from dram, calc and write back
    // because of no sync in grid -> every thread calcs two values and
    // traffic reduction need just half the threads because the first phases
    // are over, there are big block going in the same direction in
    // increasing order -> a warp is unlikly to split, which is nice
    int mh = 1 << ((cyc)-1);  // 2 ** (i - 1)
    int j = idx % (mh << 1);

    if (!(idx & mh)) {
      float2 in_val_1 = input[idx];
      float2 in_val_2 = input[idx + mh];
      float2 res_1, res_2;

      res_1 = comp_add(in_val_1, comp_mul(in_val_2, FFT_W(j, mh << 1)));
      j = idx + mh % (mh << 1);
      res_2 = comp_add(comp_mul(in_val_2, FFT_W(j, mh << 1)), in_val_1);
      output[idx] = res_1;
      output[idx + mh] = res_2;
    } else {
      int idx_shift = (idx - mh) + (n / 2);
      float2 in_val_1 = input[idx_shift];
      float2 in_val_2 = input[idx_shift + mh];
      float2 res_1, res_2;
      j = idx_shift % (mh << 1);
      res_1 = comp_add(in_val_1, comp_mul(in_val_2, FFT_W(j, mh << 1)));
      j = idx_shift + mh % (mh << 1);
      res_2 = comp_add(comp_mul(in_val_2, FFT_W(j, mh << 1)), in_val_1);
      output[idx_shift] = res_1;
      output[idx_shift + mh] = res_2;
    }
  }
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
  int num_blocks = ceil((float)size / (float)deviceProp.sharedMemPerBlock);

  // if the threads per block are the limit, how many
  int threads_block = ceil(FFT_size / num_blocks);
  if (threads_block > deviceProp.maxThreadsPerBlock) {
    threads_block = deviceProp.maxThreadsPerBlock;
    num_blocks = ceil(FFT_size / deviceProp.maxThreadsPerBlock);
  }

  // CASE 1: just one block -> can be calculated in shared mem completly
  if (num_blocks == 1 && false) {
    printf("CASE 1\n");
    // FFT_Kernal_shared_mem<<<1, FFT_size,FFT_size*2*sizeof(float)>>> (i_d,
    // o_d, FFT_size, (int) log2f((float) FFT_size));
    FFT_Kernal_shared_mem_2<<<1, FFT_size / 2, FFT_size * 2 * sizeof(float)>>>(
        i_d, o_d, FFT_size, (int)log2f((float)FFT_size));
    // copy result back
    cudaMemcpy(output, o_d, size, cudaMemcpyDeviceToHost);
  }
  // CASE 2: all blocks can run in parallel -> run first part in shared mem,
  // dann leave half of it in shared mem and pull the other half from d ram
  else if (num_blocks <= deviceProp.multiProcessorCount && false) {
    printf("CASE 2\n");
    void* kernelArgs[] = {&i_d, &o_d, (void*)&FFT_size, (void*)&logN};
    dim3 dimBlock(threads_block, 1, 1);
    dim3 dimGrid(num_blocks, 1, 1);
    // initialize, then launch
    printf("ready to launch\n");
    cudaLaunchCooperativeKernel((void*)DIT_FFT_MULTIPLE_BLOCK,
                                dimGrid,
                                dimBlock,
                                kernelArgs,
                                threads_block * 2 * sizeof(float));
    cudaMemcpy(output, i_d, size, cudaMemcpyDeviceToHost);
  }
  // CASE 3 the blocks cant run parallel -> first run in shared mem and then
  // relaunch kernal
  else {
    printf("CASE 3\n");
    dim3 dimBlock(threads_block, 1, 1);
    dim3 dimGrid(num_blocks, 1, 1);
    // keep track of the cyc we are in
    int cyc = 0;
    // the first start is the shared mem part
    DIT_FFT_MULTIPLE_KERNEL_RELAUNCH<<<dimGrid,
                                       dimBlock,
                                       1024 * 2 * sizeof(float)>>>(
        i_d, o_d, FFT_size, (int)log2f((float)FFT_size), cyc);
    cyc = (int)log2f((float)threads_block);
    // can the current ycle
    // we need to toggle the the two arrays to not need to remalloc or
    // recopy stuff the var c stores which way is to go now half the threads
    // per block, because one thread calcs two values for less traffic and
    // easier sync, also no shared mem
    int c = 0;
    dim3 dimBlock_new(threads_block / 2, 1, 1);
    while (cyc < ((int)log2f((float)FFT_size))) {
      cyc++;
      if (c % 2 == 0) {
        // printf("start the kernal switched\n");
        DIT_FFT_MULTIPLE_KERNEL_RELAUNCH<<<dimGrid, dimBlock_new>>>(
            o_d, i_d, FFT_size, (int)log2f((float)FFT_size), cyc);
      } else {
        DIT_FFT_MULTIPLE_KERNEL_RELAUNCH<<<dimGrid, dimBlock_new>>>(
            i_d, o_d, FFT_size, (int)log2f((float)FFT_size), cyc);
      }
      c++;
    }
    // copy result back
    if (c % 2 == 0) {
      cudaMemcpy(output, o_d, size, cudaMemcpyDeviceToHost);
    } else {
      cudaMemcpy(output, i_d, size, cudaMemcpyDeviceToHost);
    }
  }

  // free the space created by malloc
  cudaFree(i_d);
  cudaFree(o_d);
}
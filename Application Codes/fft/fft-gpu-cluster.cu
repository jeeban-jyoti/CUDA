#define _CG_HAS_CLUSTER_GROUP
#include <cooperative_groups.h>
#include <iostream>

#include <cooperative_groups/memcpy_async.h>
// Optionally include for reduce() collective
#include <cooperative_groups/reduce.h>
// Optionally include for inclusive_scan() and exclusive_scan()
#include <cooperative_groups/scan.h>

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

__global__ void FFT_Kernal_shared_mem(float2 *input,
                                      float2 *output,
                                      int n,
                                      int logN) {
  int idx = threadIdx.x;  // idx
  extern __shared__ float2 share_in[];

  // load the input data into shared, but with the reorder
  if (idx < n) {
    unsigned int reverse_num = 0;
    int i;
    for (i = 0; i < logN; i++) {
      if ((idx & (1 << i))) reverse_num |= 1 << ((logN - 1) - i);
    }
    share_in[idx] = input[reverse_num];

    __syncthreads();
  }

  // phases
  for (int i = 1; i <= logN; i++) {
    int mh = 1 << (i - 1);  // 2 ** (i - 1)
    int j = idx % (mh << 1);
    float2 res;

    if (!(idx & mh)) {
      res = comp_add(share_in[idx],
                     comp_mul(share_in[idx + mh], FFT_W(j, mh << 1)));
    } else {
      res = comp_add(comp_mul(share_in[idx], FFT_W(j, mh << 1)),
                     share_in[idx - mh]);
    }
    __syncthreads();
    share_in[idx] = res;
    __syncthreads();
  }
  // load back
  output[idx] = share_in[idx];
}

// Write this function
__global__ void KERNAL_CLUSTER(float2 *input,
                               float2 *output,
                               int data_points_per_thread,
                               int logN,
                               int *debug_vals,
                               int cyc,
                               int cyc_in_shared_possible,
                               int fft_size,
                               int offset) {
  /*
      @param  *input the input array pointer
      @param  *output the output array pointer
      @param  data_points_per_thread how many data_points one thread must
     handle, determind with maximum threads per block
      @param  logN log2 of FFT_size
      @param  cyc cycle to calculate, starts with zero and is non zero fore
     relaunching
      @param  cyc_in_shared_possible the number of cycles which can be
     calculated in the shared memory in the cluster
      @param  fft_size size of the FFT
      @param  offset the id offset, if we want to calculate in cluster, but
     they cant run concurrently, relaunch with the maximum number of clusters
     and set the offset

      first the cyc is zero, there the clusters intern calculates as long as
     possible and write them to output later the cyc is not zero, then only
     one cycle is calculated and reads from the output array and writes back
     to output array repeat until finished
  */

  // the number of threads per block should be a power of two, FFT Size is a
  // power of two, if also the number of blocks is choosen as a power of two,
  // everything fits perfelcty

  // Accessing the current cluster
  int idx = threadIdx.x + blockIdx.x * blockDim.x + offset;  // idx
  extern __shared__ float2 share_in[];
  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();

  // calc in shared as long as possible, therefore load in shared first
  // every threads loads coaleced values
  if (cyc == 0) {
    for (int delta = 0; delta < data_points_per_thread; delta++) {
      unsigned int reverse_num = 0;
      int i;
      for (i = 0; i < logN; i++) {
        if (((idx * data_points_per_thread + delta) & (1 << i)))
          reverse_num |= 1 << ((logN - 1) - i);
      }
      share_in[threadIdx.x * data_points_per_thread + delta] =
          input[reverse_num];
    }
    cluster.sync();  // Sync to ensure
    // phases of the main calculation
    if (cyc_in_shared_possible > logN) cyc_in_shared_possible = logN;
    for (int i = 1; i <= cyc_in_shared_possible; i++) {
      // if there is one data point per thread, one thread calculated half
      // of a butterfly
      if (data_points_per_thread == 1) {
        float2 res;
        int mh = 1 << (i - 1);  // 2 ** (i - 1)
        int j = idx % (mh << 1);

        // top part of butterfly
        if (!(idx & mh)) {
          float2 in_val;
          // get shift
          int dest = (int)((idx + mh) / blockDim.x);
          float2 *remote_share_in = cluster.map_shared_rank(share_in, dest);
          in_val = remote_share_in[(idx + mh) % blockDim.x];
          res = comp_add(share_in[threadIdx.x],
                         comp_mul(in_val, FFT_W(j, mh << 1)));
        } else {
          float2 in_val;
          // get shift
          int dest = (int)((idx - mh) / blockDim.x);
          float2 *remote_share_in = cluster.map_shared_rank(share_in, dest);
          in_val = remote_share_in[(idx - mh) % blockDim.x];
          res = comp_add(comp_mul(share_in[threadIdx.x], FFT_W(j, mh << 1)),
                         in_val);
        }
        cluster.sync();

        share_in[threadIdx.x] = res;

        cluster.sync();
      } else {
        // we need to calculate FFT_size/2 butterflys

        for (int delta = 0; delta < (data_points_per_thread / 2); delta++) {
          // if one thread is mapped to multiple butterflies this is
          // in use to determine the butterfly number to execute
          int idx_butterfly = idx * (data_points_per_thread / 2) + delta;
          // the next mapping is the mapping the the top value of the
          // butterfly is depends on the id of the butterfly and the
          // stage eg in the first stage the butterflys top branch is
          // at id 0,2,4,6,... and at stage 2 at 0,1,4,5,8,9,12,13,...
          // the formular is s^(stage+1) * (id_butterfly / s^(stage))
          // + id % s^(stage). the first part is the increasing gap
          // size between the starts of the butterflies the next
          // determines the block in which the butterfly is in. The
          // butterflies which are direct neighbors are a block. and
          // the last is the number in the block
          int idx_shifted = (1 << (i)) * (idx_butterfly / (1 << (i - 1))) +
                            (idx_butterfly % (1 << (i - 1)));
          // the length of the butterfly
          int mh = 1 << (i - 1);  // 2 ** (i - 1)
          int j = idx_shifted % (mh << 1);
          // load the first value from the shared memory
          int dest_1 =
              (int)((idx_shifted) / (blockDim.x * data_points_per_thread));
          dest_1 = dest_1 % cluster.num_blocks();
          float2 *remote_share_in_1 = cluster.map_shared_rank(share_in, dest_1);
          float2 in_val_1 =
              remote_share_in_1[idx_shifted %
                                (blockDim.x * data_points_per_thread)];
          // load the second value from the shared memory
          int dest_2 =
              (int)((idx_shifted + mh) / (blockDim.x * data_points_per_thread));
          dest_2 = dest_2 % cluster.num_blocks();
          float2 *remote_share_in_2 = cluster.map_shared_rank(share_in, dest_2);
          float2 in_val_2 =
              remote_share_in_2[(idx_shifted + mh) %
                                (blockDim.x * data_points_per_thread)];

          float2 res_1, res_2;
          // do the calculation
          res_1 = comp_add(in_val_1, comp_mul(in_val_2, FFT_W(j, mh << 1)));
          j = idx_shifted + mh % (mh << 1);
          res_2 = comp_add(comp_mul(in_val_2, FFT_W(j, mh << 1)), in_val_1);
          // write back the result
          remote_share_in_1[idx_shifted %
                            (blockDim.x * data_points_per_thread)] = res_1;
          remote_share_in_2[(idx_shifted + mh) %
                            (blockDim.x * data_points_per_thread)] = res_2;
        }
        // sync between the steps
        cluster.sync();
        if (threadIdx.x == 0 && blockIdx.x == 0) printf("checkpoint2");
      }
    }
    // write back the results to global memory
    for (int delta = 0; delta < data_points_per_thread; delta++) {
      output[idx * data_points_per_thread + delta] =
          share_in[threadIdx.x * data_points_per_thread + delta];
    }
    cluster.sync();
  }
  // if the calculation does not fit anymore in the clusters there is one
  // calculation step, read and write from output array
  else {
    for (int delta = 0; delta < (data_points_per_thread / 2); delta++) {
      // if one thread is mapped to multiple butterflies this is in use to
      // determine the butterfly number to execute
      int idx_butterfly = idx * (data_points_per_thread / 2) + delta;
      // the next mapping is the mapping the the top value of the
      // butterfly is depends on the id of the butterfly and the stage eg
      // in the first stage the butterflys top branch is at id 0,2,4,6,...
      // and at stage 2 at 0,1,4,5,8,9,12,13,... the formular is
      // s^(stage+1) * (id_butterfly / s^(stage)) + id % s^(stage). the
      // first part is the increasing gap size between the starts of the
      // butterflies the next determines the block in which the butterfly
      // is in. The butterflies which are direct neighbors are a block.
      // and the last is the number in the block
      int idx_shifted = (1 << (cyc)) * (idx_butterfly / (1 << (cyc - 1))) +
                        (idx_butterfly % (1 << (cyc - 1)));
      // the length of the butterfly
      int mh = 1 << (cyc - 1);  // 2 ** (i - 1)
      int j = idx_shifted % (mh << 1);
      // load the first value from the output memory
      float2 in_val_1 = output[idx_shifted];
      // load the second value from the output memory
      float2 in_val_2 = output[idx_shifted + mh];

      float2 res_1, res_2;
      // do the calculation
      res_1 = comp_add(in_val_1, comp_mul(in_val_2, FFT_W(j, mh << 1)));
      j = idx_shifted + mh % (mh << 1);
      res_2 = comp_add(comp_mul(in_val_2, FFT_W(j, mh << 1)), in_val_1);
      // write back the result
      output[idx_shifted] = res_1;
      output[idx_shifted + mh] = res_2;
    }
  }
}

void gpu_fft(float2 *input, float2 *output, int FFT_size, int cluster_size) {
  if ((FFT_size & (FFT_size - 1)) != 0) {
    printf("please input a power of two");
    return;
  }
  // allocate the space in dram for in and output
  int size = FFT_size * sizeof(float2);
  float2 *i_d, *o_d;

  // for debugging values can be written to the array and will be printed on
  // return
  int *debug_vals;
  int *debug_vals_ret;
  debug_vals_ret = (int *)malloc(sizeof(int) * 50);
  cudaMalloc((void **)&debug_vals, sizeof(int) * 50);

  // malloc in output on gpu
  cudaMalloc((void **)&i_d, size);
  cudaMalloc((void **)&o_d, size);

  // input the input
  cudaMemcpy(i_d, input, size, cudaMemcpyHostToDevice);

  // needed vars multiple times
  int logN = (int)log2f((float)FFT_size);

  // get device properties
  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, 0);  // 0-th device
  int shared_mem_per_block = deviceProp.sharedMemPerBlock;
  int shared_mem_per_sm = deviceProp.sharedMemPerMultiprocessor;
  int max_threads_per_block = deviceProp.maxThreadsPerBlock;
  int max_threads_per_sm = deviceProp.maxThreadsPerMultiProcessor;
  long max_DRAM_mem = deviceProp.totalGlobalMem;
  int number_sms = deviceProp.multiProcessorCount;
  printf("FFTsize %d, dataSize %d\n", FFT_size, size);
  printf(
      "hwinfos sms %d maxmem %ld shared_mem_pb %d, shared_mem_psm %d maxtpb "
      "%d, maxtpsm %d\n",
      number_sms,
      max_DRAM_mem,
      shared_mem_per_block,
      shared_mem_per_sm,
      max_threads_per_block,
      max_threads_per_sm);

  if ((size * 2) >= max_DRAM_mem) {
    printf("device memory cant load all data - aborted");
    return;
  }

  // get the number of blocks needed for the whole calculation
  int num_blocks_used = 1 + (size / shared_mem_per_block);
  // element number in a cluster must be power of two
  // cluster size must be power of two, so that in a cluster there are power
  // of two elements, otherwise it does not yeald a use and can be ommitted
  // the reason can be seen in the butterfly, they must fit in a cluster and
  // are always doubling there size
  if ((cluster_size & (cluster_size - 1)) != 0) {
    int k = 1;
    while (cluster_size >> 1 > 0) {
      k++;
      cluster_size = cluster_size >> 1;
    }
    cluster_size = (1 << k);
  }

  // num blocks used must also be a power of two, so that the result of
  // num_blocks_used / cluster size is also a power of two (because cluster
  // size is a power of two) and a power of two devided by a power of two is a
  // power of two
  if ((num_blocks_used & (num_blocks_used - 1)) != 0) {
    int k = 1;
    while (num_blocks_used >> 1 > 0) {
      k++;
      num_blocks_used = num_blocks_used >> 1;
    }
    num_blocks_used = (1 << k);
  }
  // if we dont need as many blocks as the cluster size is, we stretch the
  // blocks out for performance increase evenly over the cluster
  if (num_blocks_used < cluster_size) num_blocks_used = cluster_size;
  // to get the number of threads per block, start with the ideal one thread
  // per value (a power of two) and devide by two to get a power of two until
  // it fits into one block
  int thread_p_block = FFT_size / num_blocks_used;
  while (thread_p_block > max_threads_per_block) thread_p_block /= 2;
  // the number of blocks which can run in parallel is set to the number of
  // sms, this is the most that fits, because of register useage a calculation
  // is omitted
  int max_blocks_parallel = number_sms;
  // there is no way to start half a cluster, so the prallel blocks must be a
  // multiple of cluster size
  while (max_blocks_parallel % cluster_size != 0) max_blocks_parallel--;

  cudaLaunchConfig_t config = {0};
  cudaLaunchAttribute attribute[1];
  // the number of calulation steps possible in the given cluster,
  // start with everything fits, check if thats true and if not, devide by two
  // (same as bit shift to the right) and decrease the possible calculation
  // steps by one
  int possible_in_cluster = logN;
  int num_blocks_used_copy = num_blocks_used;
  while (num_blocks_used_copy > cluster_size) {
    num_blocks_used_copy = num_blocks_used_copy >> 1;
    possible_in_cluster--;
  }
  // the number of elements one thread has to calculate, needed for the params
  // of the kernal, has to be a multiple of two because power of two times
  // power of two is a multiple of two, FFT_size(power of two) devided by
  // multiple of two, fullfills this or is one in special case which in
  // handeld seperatly in the kernal
  int elems_p_thread = FFT_size / (num_blocks_used * thread_p_block);
  // if the clusters cant run simultaniously, run as many as possible and
  // repeat with an offset for the id
  for (int start_var = 0;
       start_var <
       int(ceil(float(num_blocks_used) / float(max_blocks_parallel)));
       start_var++) {
    int blocks_this_round = (num_blocks_used - start_var * max_blocks_parallel);
    if (blocks_this_round > max_blocks_parallel)
      blocks_this_round = max_blocks_parallel;
    // how many floats in a blocks
    // ToDo shift correct
    printf("blocks_this_round %d num_blocks_used %d\n",
           blocks_this_round,
           num_blocks_used);
    config.gridDim.x = blocks_this_round;
    config.gridDim.y = 1;
    config.gridDim.z = 1;
    config.blockDim = thread_p_block;
    config.dynamicSmemBytes = (FFT_size / num_blocks_used) * sizeof(float2);

    attribute[0].id = cudaLaunchAttributeClusterDimension;
    attribute[0].val.clusterDim.x =
        cluster_size;  // Cluster size in X-dimension
    attribute[0].val.clusterDim.y = 1;
    attribute[0].val.clusterDim.z = 1;
    config.attrs = attribute;
    config.numAttrs = 1;

    int offset = max_blocks_parallel * start_var * thread_p_block;
    cudaLaunchKernelEx(&config,
                       KERNAL_CLUSTER,
                       i_d,
                       o_d,
                       elems_p_thread,
                       logN,
                       debug_vals,
                       0,
                       possible_in_cluster,
                       FFT_size,
                       offset);
  }
  // after the in cluster memory part, go on to the relaunch part
  config.dynamicSmemBytes = 0;
  attribute[0].val.clusterDim.x = 1;
  config.gridDim.x = num_blocks_used;
  for (int cyc = possible_in_cluster + 1; cyc <= logN; cyc++) {
    cudaLaunchKernelEx(&config,
                       KERNAL_CLUSTER,
                       i_d,
                       o_d,
                       elems_p_thread,
                       logN,
                       debug_vals,
                       cyc,
                       possible_in_cluster,
                       FFT_size,
                       0);
  }

  // get result back
  cudaMemcpy(output, o_d, size, cudaMemcpyDeviceToHost);

  // for debugging values can be written to the array and will be printed on
  // return
  cudaMemcpy(
      debug_vals_ret, debug_vals, sizeof(int) * 50, cudaMemcpyDeviceToHost);
  for (int i = 0; i < 50; i++) {
    printf("%d ", debug_vals_ret[i]);
  }
  printf("\n");

  cudaFree(o_d);
  cudaFree(i_d);
  cudaFree(debug_vals);
  cudaFree(debug_vals);
  free(debug_vals_ret);
}
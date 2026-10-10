// cuda_error_handling.h
//
// Error-checking helpers for CUDA runtime calls (used by atm/atm.cu).
//
//   CUDA_CHECK(cudaMalloc(...));   // aborts with file:line + message on error
//   CUDA_CHECK_LAST();             // checks cudaGetLastError() after a launch
//   getLastCudaError("msg");       // same, CUDA Samples-style name

#ifndef BTP_CUDA_ERROR_HANDLING_H
#define BTP_CUDA_ERROR_HANDLING_H

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

inline void btp_cuda_check(cudaError_t err, const char *expr, const char *file,
                           int line) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at %s:%d\n  %s\n  -> %s (%s)\n", file,
                 line, expr, cudaGetErrorString(err), cudaGetErrorName(err));
    std::exit(EXIT_FAILURE);
  }
}

#ifndef CUDA_CHECK
#define CUDA_CHECK(call) btp_cuda_check((call), #call, __FILE__, __LINE__)
#endif

#ifndef CUDA_CHECK_LAST
#define CUDA_CHECK_LAST() \
  btp_cuda_check(cudaGetLastError(), "cudaGetLastError()", __FILE__, __LINE__)
#endif

#ifndef getLastCudaError
#define getLastCudaError(msg) \
  btp_cuda_check(cudaGetLastError(), (msg), __FILE__, __LINE__)
#endif

#endif  // BTP_CUDA_ERROR_HANDLING_H

# FFT: main.cc (CPU reference via FFTW + comparison) is linked with one of
# three GPU implementations, each providing gpu_fft():
#   fft.bin                  <- fft-gpu.cu              (baseline)
#   fft-cluster.bin          <- fft-gpu-cluster.cu      (thread block clusters)
#   fft-generic-cluster.bin  <- fft-generic-cluster.cu  (AutoTBC / large_block.cuh)
#
# Usage: ./fft-cluster.bin --FFT_size=4096 --ClusterSize=2
#
# Requires single-precision FFTW (libfftw3f), e.g.
#   sudo apt install libfftw3-dev
# or point CMake at a local install:  cmake -B build -DFFTW_ROOT=$HOME/fftw

find_path(FFTW_INCLUDE_DIR fftw3.h HINTS ${FFTW_ROOT} ENV FFTW_ROOT PATH_SUFFIXES include)
find_library(FFTWF_LIBRARY NAMES fftw3f HINTS ${FFTW_ROOT} ENV FFTW_ROOT PATH_SUFFIXES lib lib64)

if(NOT FFTW_INCLUDE_DIR OR NOT FFTWF_LIBRARY)
  message(WARNING "FFTW (single precision, libfftw3f) not found - skipping FFT targets. "
                  "Install libfftw3-dev or pass -DFFTW_ROOT=<prefix>.")
  return()
endif()

foreach(variant IN ITEMS "fft:fft-gpu.cu" "fft-cluster:fft-gpu-cluster.cu" "fft-generic-cluster:fft-generic-cluster.cu")
  string(REPLACE ":" ";" parts ${variant})
  list(GET parts 0 name)
  list(GET parts 1 src)
  add_executable(${name}.bin main.cc ${src})
  target_include_directories(${name}.bin PRIVATE ${FFTW_INCLUDE_DIR})
  target_link_libraries(${name}.bin PRIVATE ${FFTWF_LIBRARY})
  set_target_properties(${name}.bin PROPERTIES CUDA_ARCHITECTURES "90")
endforeach()

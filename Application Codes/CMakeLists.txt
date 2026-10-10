# Top-level build for the BTP CUDA application codes.
#
#   cd "Application Codes"
#   cmake -B build                        # auto-detects the GPU on this machine
#   cmake --build build -j
#
# Binaries land in build/<app>/ (e.g. build/histogram/histogram-cluster.bin).
#
# Choose the GPU architecture explicitly with BTP_CUDA_ARCH, e.g.
#   cmake -B build -DBTP_CUDA_ARCH=90     # H100 / Hopper
#   cmake -B build -DBTP_CUDA_ARCH=120    # RTX 50xx / Blackwell
# Thread block clusters need compute capability 9.0 or newer.

cmake_minimum_required(VERSION 3.18)
project(BTP_CUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# --- GPU architecture -------------------------------------------------------
if(NOT DEFINED BTP_CUDA_ARCH)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(BTP_CUDA_ARCH native)   # whatever GPU is in this machine
  else()
    set(BTP_CUDA_ARCH 90)
  endif()
endif()
set(BTP_CUDA_ARCH "${BTP_CUDA_ARCH}" CACHE STRING "CUDA architecture(s) to build for")
message(STATUS "BTP: building for CUDA architecture(s): ${BTP_CUDA_ARCH}")

# Shared headers: helper_functions.h, timing.h, large_block.cuh,
# cuda_error_handling.h, CLI11/CLI11.hpp
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/common)

find_package(CUDAToolkit REQUIRED)
link_libraries(CUDA::cudart)

# --- Applications -----------------------------------------------------------
add_subdirectory(mm)
add_subdirectory(atm)
add_subdirectory(histogram)
add_subdirectory(pathfinder)
add_subdirectory(fft)

# The per-app CMakeLists hard-code CUDA_ARCHITECTURES (90 or 120) on some
# targets. Apply BTP_CUDA_ARCH to every target so all binaries match the GPU
# you are building for.
foreach(dir mm atm histogram pathfinder fft)
  get_property(_targets DIRECTORY ${dir} PROPERTY BUILDSYSTEM_TARGETS)
  foreach(t ${_targets})
    set_target_properties(${t} PROPERTIES CUDA_ARCHITECTURES "${BTP_CUDA_ARCH}")
  endforeach()
endforeach()

# Compute 9.0 for H100 with Clustering enabled in the benchmark
add_executable(atm-90.bin atm.cu)
set_target_properties(atm-90.bin PROPERTIES CUDA_ARCHITECTURES "90")
target_compile_definitions(atm-90.bin PRIVATE TM_INCLUDE_CLUSTERING)

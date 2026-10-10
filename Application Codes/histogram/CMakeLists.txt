#Baseline
set(PROGRAM_NAME histogram.bin)
set(SOURCES histogram.cu)
add_executable(${PROGRAM_NAME} ${SOURCES})


# Cluster Verison
set(PROGRAM_NAME histogram-cluster.bin)
set(SOURCES histogram-cluster.cu)
add_executable(${PROGRAM_NAME} ${SOURCES})
set_target_properties(${PROGRAM_NAME} PROPERTIES CUDA_ARCHITECTURES "90")

# AutoTBC Verison
set(PROGRAM_NAME histogram-generic-cluster.bin)
set(SOURCES histogram-generic-cluster.cu)
add_executable(${PROGRAM_NAME} ${SOURCES})
set_target_properties(${PROGRAM_NAME} PROPERTIES CUDA_ARCHITECTURES "90")

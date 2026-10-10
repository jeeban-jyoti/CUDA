
# Baseline
set(PROGRAM_NAME pathfinder.bin)
set(SOURCES pathfinder.cu)
add_executable(${PROGRAM_NAME} ${SOURCES})

set(PROGRAM_NAME pathfinder-batch.bin)
set(SOURCES pathfinder-batch.cu)
add_executable(${PROGRAM_NAME} ${SOURCES})

# Grid Version
set(PROGRAM_NAME pathfinder-grid.bin)
set(SOURCES pathfinder-grid.cu)
add_executable(${PROGRAM_NAME} ${SOURCES})

# Cluster Verison
set(PROGRAM_NAME pathfinder-cluster.bin)
set(SOURCES pathfinder-cluster.cu)
add_executable(${PROGRAM_NAME} ${SOURCES})
set_target_properties(${PROGRAM_NAME} PROPERTIES CUDA_ARCHITECTURES "120")

set(PROGRAM_NAME pathfinder-batch-cluster.bin)
set(SOURCES pathfinder-batch-cluster.cu)
add_executable(${PROGRAM_NAME} ${SOURCES})
set_target_properties(${PROGRAM_NAME} PROPERTIES CUDA_ARCHITECTURES "120")

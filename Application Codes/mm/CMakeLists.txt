# Matrix multiplication: naive, coarsened, shared-memory baseline,
# DSM pull and DSM push (2x2 thread block clusters). Needs sm_90+.
# Usage: ./mm.bin <N> <TILE_SIZE> <BLOCK_SIZE>   e.g. ./mm.bin 4096 64 16
add_executable(mm.bin mm_annotated.cu)
set_target_properties(mm.bin PROPERTIES CUDA_ARCHITECTURES "90")

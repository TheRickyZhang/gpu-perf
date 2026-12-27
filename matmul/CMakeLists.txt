cmake_minimum_required(VERSION 3.30.4)

if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project(matmul LANGUAGES CXX CUDA)

include(FetchContent)
FetchContent_Declare(nvbench
  GIT_REPOSITORY https://github.com/NVIDIA/nvbench.git
  GIT_TAG 7ec2272b9199647f82f5021d74d545b2244678b9
)
FetchContent_MakeAvailable(nvbench)

# One binary: every variant in kernels/, plus the one benchmark that runs them all.
file(GLOB kernels CONFIGURE_DEPENDS kernels/*.cu)
add_executable(matmul ${kernels} harness/benchmark.cu)
target_include_directories(matmul PRIVATE kernels)
target_link_libraries(matmul PRIVATE nvbench::main)

# Records which source line each GPU instruction came from, so the profiler's
# Source page can show the kernels' C++ beside the assembly. It does not change
# the generated code.
target_compile_options(matmul PRIVATE -lineinfo)

# Variant 4 is variant 3's kernel with a limit on registers per thread, so that
# two blocks fit on an SM. The limit is a build setting, so it lives here.
set_source_files_properties(kernels/04_deadend_register_cap.cu PROPERTIES
  COMPILE_OPTIONS "--maxrregcount=40"
)

# From variant 5 on a block is 32 warps, which fits the register pool only at 64
# registers per thread or fewer. One more and the kernel cannot launch, so the
# limit is set here instead of left to the compiler.
set_source_files_properties(
  kernels/05_deadend_overlap.cu
  kernels/06_full_block.cu
  kernels/07_batched_load.cu
  kernels/08_wide_store.cu
  PROPERTIES
  COMPILE_OPTIONS "--maxrregcount=64"
)

add_custom_target(benchmarks
  COMMAND ${CMAKE_COMMAND} -E make_directory results/benchmarks
  COMMAND matmul --csv results/benchmarks/matmul.csv
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  USES_TERMINAL
)

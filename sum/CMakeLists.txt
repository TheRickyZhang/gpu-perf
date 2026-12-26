cmake_minimum_required(VERSION 3.30.4)

if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project(sum LANGUAGES CXX CUDA)

include(FetchContent)
FetchContent_Declare(nvbench
  GIT_REPOSITORY https://github.com/NVIDIA/nvbench.git
  GIT_TAG 7ec2272b9199647f82f5021d74d545b2244678b9
)
FetchContent_MakeAvailable(nvbench)

# One binary: every variant in kernels/, plus the one benchmark that runs them all.
file(GLOB kernels CONFIGURE_DEPENDS kernels/*.cu)
add_executable(sum ${kernels} harness/benchmark.cu)
target_include_directories(sum PRIVATE kernels)
target_link_libraries(sum PRIVATE nvbench::main)

add_custom_target(benchmarks
  COMMAND ${CMAKE_COMMAND} -E make_directory results/benchmarks
  COMMAND sum --csv results/benchmarks/sum.csv
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  USES_TERMINAL
)
